"""Stage 2a: behaviour cloning of the built-in bot (mirrored onto the player side).

1. Generate: play --games games where the player side is driven by the mirrored built-in
   bot ("teacher"); log (obs, legal mask, teacher action). All play steps are kept; wait
   steps are subsampled (--keep-wait) and re-weighted so the loss stays unbiased.
2. Train the randomly initialised Policy to copy the teacher (cross-entropy on the gate
   [wait, slot0..3] and on the 576-tile head for play steps).
3. Every epoch: checkpoint, eval 200 games vs bot, append to runs/metrics.jsonl.

    python -m agent.train_bc --games 20000 --epochs 8
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from agent.common import CKPT, ROOT, evaluate, log_metrics, save_ckpt
from agent.model import N_ACTIONS, TILES, Policy, device, param_count, split_mask
from sim.env import CREnv

DATA = ROOT / "data"


def generate(games: int, keep_wait: float, envs: int, workers: int, out: Path):
    rng = np.random.default_rng(0)
    obs_l, mask_l, act_l, w_l = [], [], [], []
    done_games, t0 = 0, time.time()
    for deck, g in (("default", games // 2), ("random", games - games // 2)):
        n = min(envs, g)
        with CREnv(n, workers, enemy_deck=deck, teacher=True) as env:
            obs, mask = env.reset(seeds=[(1 if deck == "default" else 2) * 50_000_000 + i for i in range(n)])
            finished = 0
            while finished < g:
                t = env.teacher.copy()
                keep = (t > 0) | (rng.random(n) < keep_wait)
                if keep.any():
                    obs_l.append(obs[keep].astype(np.float16))
                    mask_l.append(np.packbits(mask[keep], axis=1))
                    act_l.append(t[keep])
                    w_l.append(np.where(t[keep] > 0, 1.0, 1.0 / keep_wait).astype(np.float32))
                obs, mask, _, done, _ = env.step(t)
                finished += int(done.sum())
            done_games += finished
            print(f"  [{deck}] {finished} games, {time.time()-t0:.0f}s", flush=True)
    data = dict(
        obs=np.concatenate(obs_l), mask=np.concatenate(mask_l), act=np.concatenate(act_l), w=np.concatenate(w_l)
    )
    out.parent.mkdir(exist_ok=True)
    np.savez(out, **data)
    print(f"dataset: {len(data['act']):,} samples ({(data['act']>0).sum():,} plays) from {done_games} games -> {out}")
    return data


def bc_loss(policy, obs, mask, act, w):
    gate, _, ctx = policy(obs, mask)
    play = act > 0
    slot = torch.where(play, (act - 1) // TILES, torch.zeros_like(act))
    tile = torch.where(play, (act - 1) % TILES, torch.zeros_like(act))
    gate_t = torch.where(play, slot + 1, torch.zeros_like(act))
    lg = F.log_softmax(gate.float(), 1)
    gate_nll = -lg.gather(1, gate_t[:, None])[:, 0]
    loss_gate = (gate_nll * w).sum() / w.sum()
    stats = {"gate_acc": ((gate.argmax(1) == gate_t).float() * w).sum().item() / w.sum().item()}
    if play.any():
        tl = policy.tile_logits({k: (v[play] if torch.is_tensor(v) else v) for k, v in ctx.items()}, slot[play])
        tile_t = tile[play]
        loss_tile = F.cross_entropy(tl.float(), tile_t)
        pred = tl.argmax(1)
        near = ((pred % 18 - tile_t % 18).abs() <= 1) & ((pred // 18 - tile_t // 18).abs() <= 1)
        stats.update(tile_acc=(pred == tile_t).float().mean().item(), tile_within1=near.float().mean().item())
    else:
        loss_tile = torch.zeros((), device=obs.device)
    return loss_gate + loss_tile, loss_gate.item(), loss_tile.item(), stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", type=int, default=20000)
    ap.add_argument("--keep-wait", type=float, default=0.1)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--envs", type=int, default=200)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--eval-games", type=int, default=200)
    ap.add_argument("--regen", action="store_true")
    ap.add_argument("--run", default="bc")
    a = ap.parse_args()

    torch.manual_seed(0)
    path = DATA / f"bc_{a.games}.npz"
    if path.exists() and not a.regen:
        d = np.load(path)
        data = {k: d[k] for k in d.files}
        print(f"loaded {path}: {len(data['act']):,} samples")
    else:
        print(f"generating BC data from {a.games} teacher games…")
        data = generate(a.games, a.keep_wait, a.envs, a.workers, path)

    dev = device()
    n = len(data["act"])
    perm = np.random.default_rng(0).permutation(n)
    n_val = min(20000, n // 20)
    val_idx, tr_idx = perm[:n_val], perm[n_val:]

    def batch(idx):
        obs = torch.from_numpy(data["obs"][idx].astype(np.float32)).to(dev)
        mask = torch.from_numpy(np.unpackbits(data["mask"][idx], axis=1, count=N_ACTIONS).astype(bool)).to(dev)
        return obs, mask, torch.from_numpy(data["act"][idx]).to(dev), torch.from_numpy(data["w"][idx]).to(dev)

    policy = Policy().to(dev)
    print(f"Policy params: {param_count(policy):,} (random init), device={dev}")
    opt = torch.optim.AdamW(policy.parameters(), lr=a.lr, weight_decay=0.01)
    steps_per_epoch = len(tr_idx) // a.batch
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.epochs * steps_per_epoch, pct_start=0.05)

    ev = evaluate(policy, a.eval_games, workers=a.workers)
    log_metrics({"run": a.run, "phase": "bc", "epoch": 0, "loss": None, **ev})
    print(f"epoch 0 (random init): win {ev['win_rate']:.1%}  cards/game {ev['cards_per_game']:.1f}")

    rng = np.random.default_rng(1)
    for ep in range(1, a.epochs + 1):
        policy.train()
        t0 = time.time()
        order = rng.permutation(tr_idx)
        tot = gl = tl = 0.0
        for s in range(steps_per_epoch):
            idx = np.sort(order[s * a.batch : (s + 1) * a.batch])
            loss, lg_, lt_, _ = bc_loss(policy, *batch(idx))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
            opt.step()
            sched.step()
            tot += loss.item(); gl += lg_; tl += lt_
        policy.eval()
        with torch.no_grad():
            vs = [bc_loss(policy, *batch(np.sort(val_idx[i : i + 4096]))) for i in range(0, n_val, 4096)]
        val_loss = float(np.mean([v[0].item() for v in vs]))
        vstats = {k: float(np.mean([v[3][k] for v in vs if k in v[3]])) for k in ("gate_acc", "tile_acc", "tile_within1")}
        train_time = time.time() - t0
        ckpt = CKPT / a.run / f"epoch{ep:02d}.pt"
        save_ckpt(policy, ckpt, {"phase": "bc", "epoch": ep})
        ev = evaluate(policy, a.eval_games, workers=a.workers)
        row = {
            "run": a.run, "phase": "bc", "epoch": ep, "loss": tot / steps_per_epoch,
            "loss_gate": gl / steps_per_epoch, "loss_tile": tl / steps_per_epoch, "val_loss": val_loss,
            **{f"val_{k}": v for k, v in vstats.items()}, "train_sec": train_time, "ckpt": str(ckpt.relative_to(ROOT)), **ev,
        }
        log_metrics(row)
        print(
            f"epoch {ep}: loss {row['loss']:.3f} (gate {row['loss_gate']:.3f} tile {row['loss_tile']:.3f}) val {val_loss:.3f} "
            f"gate_acc {vstats['gate_acc']:.3f} tile_acc {vstats['tile_acc']:.3f} within1 {vstats['tile_within1']:.3f} | "
            f"win {ev['win_rate']:.1%} draw {ev['draw_rate']:.1%} cards/game {ev['cards_per_game']:.1f} | {train_time:.0f}s",
            flush=True,
        )
    save_ckpt(policy, CKPT / a.run / "final.pt", {"phase": "bc", "epoch": a.epochs})


if __name__ == "__main__":
    main()
