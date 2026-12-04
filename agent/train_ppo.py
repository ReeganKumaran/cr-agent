"""Stage 2b: PPO with action masking, KL-anchored to the BC policy.

Phase 1 (--bot-epochs): all envs vs the built-in bot.
Phase 2 (--selfplay-epochs): half the envs vs the bot, half vs a frozen past checkpoint
(sampled each iteration from the pool of earlier PPO epochs + the BC model).

Loss = PPO-clip + vf_coef * value - ent_coef * entropy + kl_coef * KL(pi || pi_bc)
Every epoch: checkpoint, 200-game eval vs bot, metrics row in runs/metrics.jsonl.

    python -m agent.train_ppo --bc checkpoints/bc/final.pt --bot-epochs 15 --selfplay-epochs 15
"""
from __future__ import annotations

import argparse
import copy
import random
import time

import numpy as np
import torch

from agent.common import CKPT, ROOT, evaluate, load_policy, log_metrics, save_ckpt
from agent.model import device
from sim.env import CREnv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bc", default="checkpoints/bc/final.pt")
    ap.add_argument("--run", default="ppo")
    ap.add_argument("--bot-epochs", type=int, default=15)
    ap.add_argument("--selfplay-epochs", type=int, default=15)
    ap.add_argument("--iters-per-epoch", type=int, default=8)
    ap.add_argument("--envs", type=int, default=128)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--horizon", type=int, default=128)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--gamma", type=float, default=0.995)
    ap.add_argument("--lam", type=float, default=0.95)
    ap.add_argument("--clip", type=float, default=0.1)
    ap.add_argument("--ppo-epochs", type=int, default=3)
    ap.add_argument("--minibatch", type=int, default=1024)
    ap.add_argument("--vf-coef", type=float, default=0.5)
    ap.add_argument("--ent-coef", type=float, default=0.002)
    ap.add_argument("--kl-coef", type=float, default=0.05)
    ap.add_argument("--wait-temp", type=float, default=0.3, help="play/wait temperature while training")
    ap.add_argument("--card-temp", type=float, default=1.0)
    ap.add_argument("--tile-temp", type=float, default=1.0)
    ap.add_argument("--enemy-deck", default="default")
    ap.add_argument("--eval-games", type=int, default=200)
    ap.add_argument("--value-warmup-iters", type=int, default=4)
    ap.add_argument("--device", default=None, help="mps|cuda|cpu (default: best available)")
    a = ap.parse_args()

    torch.manual_seed(0); random.seed(0); np.random.seed(0)
    dev = torch.device(a.device) if a.device else device()
    policy, _ = load_policy(ROOT / a.bc, dev)
    policy.train()
    ref, _ = load_policy(ROOT / a.bc, dev)  # frozen BC anchor
    for p in ref.parameters():
        p.requires_grad_(False)
    opponent = copy.deepcopy(ref).eval()
    pool = [str(ROOT / a.bc)]
    temps = dict(wait_temp=a.wait_temp, card_temp=a.card_temp, tile_temp=a.tile_temp)
    opt = torch.optim.Adam(policy.parameters(), lr=a.lr, eps=1e-5)

    n_sp = a.envs // 2
    env_bot = CREnv(a.envs, a.workers, enemy_deck=a.enemy_deck, enemy="bot")
    env_sp = None
    seed_base = 20_000_000

    def start(env, n, base):
        return env.reset(seeds=[base + i for i in range(n)])

    obs_b, mask_b = start(env_bot, a.envs, seed_base)
    obs_s = mask_s = None

    ev = evaluate(policy, a.eval_games, workers=a.workers)
    print(f"start (BC init): eval win {ev['win_rate']:.1%}", flush=True)
    total_epochs = a.bot_epochs + a.selfplay_epochs
    it_global = 0
    for epoch in range(1, total_epochs + 1):
        selfplay = epoch > a.bot_epochs
        if selfplay and env_sp is None:
            # switch to 50/50: shrink the bot group, add a self-play group
            env_bot.close()
            env_bot = CREnv(a.envs - n_sp, a.workers // 2, enemy_deck=a.enemy_deck, enemy="bot")
            env_sp = CREnv(n_sp, a.workers // 2, enemy_deck="default", enemy="policy")
            obs_b, mask_b = start(env_bot, a.envs - n_sp, seed_base + 1_000_000 * epoch)
            obs_s, mask_s = start(env_sp, n_sp, seed_base + 1_000_000 * epoch + 500_000)
        t0 = time.time()
        ep_stats = {k: [] for k in ("pg", "vf", "ent", "kl_bc", "clipfrac", "loss")}
        train_results = {"bot": [], "selfplay": []}
        for it in range(a.iters_per_epoch):
            it_global += 1
            if selfplay:
                opp_path = random.choice(pool[-5:] + [pool[0]])
                opponent.load_state_dict(torch.load(opp_path, map_location="cpu", weights_only=False)["model"])
            groups = [("bot", env_bot)] + ([("selfplay", env_sp)] if selfplay else [])
            buf = {k: [] for k in ("obs", "mask", "act", "logp", "val", "rew", "done")}
            state = {"bot": (obs_b, mask_b), "selfplay": (obs_s, mask_s)}
            for _ in range(a.horizon):
                step_obs, step_mask, step_act, step_logp, step_val, step_rew, step_done = [], [], [], [], [], [], []
                for name, env in groups:
                    o, m = state[name]
                    ot, mt = torch.from_numpy(o).to(dev), torch.from_numpy(m).to(dev)
                    with torch.no_grad():
                        act, _, _ = policy.act(ot, mt, **temps)
                        logp, _, val, _, _, _ = policy.evaluate(ot, mt, act, **temps)
                    ea = None
                    if name == "selfplay":
                        with torch.no_grad():
                            ea, _, _ = opponent.act(torch.from_numpy(env.enemy_obs).to(dev), torch.from_numpy(env.enemy_mask).to(dev), **temps)
                        ea = ea.cpu().numpy()
                    o2, m2, r, d, infos = env.step(act.cpu().numpy(), ea)
                    train_results[name] += [x for x in infos if x]
                    step_obs.append(o); step_mask.append(m); step_act.append(act.cpu().numpy())
                    step_logp.append(logp.cpu().numpy()); step_val.append(val.cpu().numpy())
                    step_rew.append(r); step_done.append(d)
                    state[name] = (o2, m2)
                buf["obs"].append(np.concatenate(step_obs)); buf["mask"].append(np.concatenate(step_mask))
                buf["act"].append(np.concatenate(step_act)); buf["logp"].append(np.concatenate(step_logp))
                buf["val"].append(np.concatenate(step_val)); buf["rew"].append(np.concatenate(step_rew))
                buf["done"].append(np.concatenate(step_done))
            obs_b, mask_b = state["bot"]
            obs_s, mask_s = state["selfplay"]
            # bootstrap value
            last_vals = []
            for name, _ in groups:
                o, m = state[name]
                with torch.no_grad():
                    _, v, _ = policy(torch.from_numpy(o).to(dev), torch.from_numpy(m).to(dev))
                last_vals.append(v.cpu().numpy())
            last_val = np.concatenate(last_vals)
            T = a.horizon
            rew = np.stack(buf["rew"]); val = np.stack(buf["val"]); done = np.stack(buf["done"]).astype(np.float32)
            adv = np.zeros_like(rew); gae = 0
            for t in reversed(range(T)):
                nv = last_val if t == T - 1 else val[t + 1]
                nonterm = 1.0 - done[t]
                delta = rew[t] + a.gamma * nv * nonterm - val[t]
                gae = delta + a.gamma * a.lam * nonterm * gae
                adv[t] = gae
            ret = adv + val
            flat = lambda x: np.concatenate(x) if isinstance(x, list) else x.reshape(-1)
            D = {
                "obs": torch.from_numpy(np.concatenate(buf["obs"])).to(dev),
                "mask": torch.from_numpy(np.concatenate(buf["mask"])).to(dev),
                "act": torch.from_numpy(np.concatenate(buf["act"])).to(dev),
                "logp": torch.from_numpy(np.concatenate(buf["logp"])).to(dev),
                "adv": torch.from_numpy(adv.reshape(-1)).to(dev),
                "ret": torch.from_numpy(ret.reshape(-1)).to(dev),
            }
            N = len(D["act"])
            value_only = it_global <= a.value_warmup_iters
            for _ in range(a.ppo_epochs):
                perm = torch.randperm(N, device=dev)
                for s in range(0, N, a.minibatch):
                    idx = perm[s : s + a.minibatch]
                    logp, ent, v, lq, lt, play = policy.evaluate(D["obs"][idx], D["mask"][idx], D["act"][idx], **temps)
                    vf = 0.5 * ((v - D["ret"][idx]) ** 2).mean()
                    if value_only:
                        loss = a.vf_coef * vf
                        pg = kl = torch.zeros((), device=dev); clipfrac = 0.0
                    else:
                        adv_mb = D["adv"][idx]
                        adv_mb = (adv_mb - adv_mb.mean()) / (adv_mb.std() + 1e-8)
                        ratio = (logp - D["logp"][idx]).exp()
                        pg = -torch.min(ratio * adv_mb, ratio.clamp(1 - a.clip, 1 + a.clip) * adv_mb).mean()
                        with torch.no_grad():
                            _, _, _, lq_ref, lt_ref, _ = ref.evaluate(D["obs"][idx], D["mask"][idx], D["act"][idx], **temps)
                        kl_g = (lq.exp() * (lq - lq_ref)).sum(1)
                        kl = kl_g.mean()
                        if lt is not None:  # tile KL only exists on the rows that played a card
                            kl = kl + (lt.exp() * (lt - lt_ref.clamp(min=-30))).sum() / len(kl_g)
                        loss = pg + a.vf_coef * vf - a.ent_coef * ent.mean() + a.kl_coef * kl
                        clipfrac = ((ratio - 1).abs() > a.clip).float().mean().item()
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(policy.parameters(), 0.5)
                    opt.step()
                    ep_stats["pg"].append(float(pg.detach())); ep_stats["vf"].append(vf.item()); ep_stats["ent"].append(ent.mean().item())
                    ep_stats["kl_bc"].append(float(kl.detach())); ep_stats["clipfrac"].append(clipfrac); ep_stats["loss"].append(loss.item())
        train_sec = time.time() - t0
        ckpt = CKPT / a.run / f"epoch{epoch:02d}.pt"
        save_ckpt(policy, ckpt, {"phase": "ppo-selfplay" if selfplay else "ppo-bot", "epoch": epoch})
        pool.append(str(ckpt))
        ev = evaluate(policy, a.eval_games, workers=a.workers)
        tw = lambda rs: (sum(r["winner"] == "player" for r in rs) / len(rs)) if rs else None
        row = {
            "run": a.run, "phase": "ppo-selfplay" if selfplay else "ppo-bot", "epoch": epoch,
            **{k: float(np.mean(v)) if v else None for k, v in ep_stats.items()},
            "train_win_vs_bot": tw(train_results["bot"]), "train_win_vs_self": tw(train_results["selfplay"]),
            "train_games": len(train_results["bot"]) + len(train_results["selfplay"]),
            "train_sec": train_sec, "ckpt": str(ckpt.relative_to(ROOT)), **ev,
        }
        log_metrics(row)
        pct = lambda v: "n/a" if v is None else f"{v:.1%}"
        sp = f" vs-self {pct(row['train_win_vs_self'])}" if selfplay else ""
        print(
            f"epoch {epoch} [{row['phase']}] loss {row['loss']:.3f} pg {row['pg']:.4f} vf {row['vf']:.4f} ent {row['ent']:.3f} "
            f"kl_bc {row['kl_bc']:.4f} clip {row['clipfrac']:.3f} | train vs-bot {pct(row['train_win_vs_bot'])}{sp} "
            f"| EVAL win {ev['win_rate']:.1%} draw {ev['draw_rate']:.1%} crowns {ev['crowns_for']:.2f}-{ev['crowns_against']:.2f} "
            f"cards {ev['cards_per_game']:.1f} | {train_sec:.0f}s",
            flush=True,
        )
    save_ckpt(policy, CKPT / a.run / "final.pt", {"phase": "ppo", "epoch": total_epochs})
    env_bot.close()
    if env_sp:
        env_sp.close()


if __name__ == "__main__":
    main()
