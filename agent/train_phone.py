"""Stage 6: offline fine-tune on real phone matches recorded by live/recorder.py.

Data: data/phone/**/<match>.npz + .json. Matches with an unknown result, or with no taps sent
(dry runs: the policy did not control the game), are skipped.
Return per step: terminal reward +1 win / -1 loss / 0 draw, discounted by --gamma per 0.1 s of
battle time (default 0.999 = the sim's 0.995 per 0.5 s step, so the value head keeps its scale).
Rows trained on: every tapped play + --keep-wait of the waits (reweighted by 1/keep-wait).
Plays the policy chose but that were never tapped (min-interval, reserve guard) are dropped.

Loss = AWR  -w * log pi(a|s),  w = clip(exp((G - V(s)) / beta), max-weight)
     + vf_coef * (V(s) - G)^2                (value head sees a detached trunk: policy-neutral)
     + kl_coef * KL(pi || pi_init)           (frozen starting policy: a few noisy games can't wreck it)
Log-probs use EVAL_TEMPS, the distribution live/play.py samples from. Training stops early
once a minibatch's KL to the starting policy passes --max-kl.

Safety gate: the starting policy and the candidate play the same --eval-games sim games; the
candidate is always saved to <out>/candidate.pt and copied to <out>/final.pt only if its sim win
rate is at most --max-drop below the start's. checkpoints/ppo/ is never written.

    python -m agent.train_phone --dry-run
    python -m agent.train_phone --init checkpoints/ppo/final.pt --epochs 3
"""
from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path

import numpy as np
import torch

from agent.common import CKPT, EVAL_TEMPS, ROOT, evaluate, load_policy, log_metrics, save_ckpt
from agent.model import N_ACTIONS

REWARD = {"win": 1.0, "loss": -1.0, "draw": 0.0}
STEP_S = 0.1  # --gamma is per this many seconds of battle time


def match_returns(t: np.ndarray, reward: float, gamma: float) -> np.ndarray:
    """Discounted Monte-Carlo return of a terminal-only reward, by battle time when the clock is
    monotonic (the live loop is not exactly 10 Hz), else by step index."""
    n = len(t)
    t = np.asarray(t, np.float64)
    if n > 1 and np.all(np.diff(t) >= -1e-3) and t[-1] - t[0] > 0:
        k = (t[-1] - t) / STEP_S
    else:
        k = np.arange(n - 1, -1, -1, dtype=np.float64)
    return (reward * gamma ** k).astype(np.float32)


def load_dataset(root: Path, gamma: float = 0.999, keep_wait: float = 0.1, seed: int = 0) -> tuple[dict, dict]:
    """All usable recorded matches under `root` -> training rows + stats."""
    rng = np.random.default_rng(seed)
    st = {"files": 0, "unknown_result": 0, "no_taps": 0, "unreadable": 0, "matches": 0, "win": 0, "loss": 0, "draw": 0,
          "steps_total": 0, "taps": 0, "untapped_plays_dropped": 0, "illegal_dropped": 0, "waits_total": 0}
    cols = {k: [] for k in ("obs", "mask", "act", "w", "ret", "match")}
    for npz in sorted(Path(root).rglob("*.npz")):
        st["files"] += 1
        try:
            info = json.loads(npz.with_suffix(".json").read_text())
            with np.load(npz) as d:
                obs, mask, act, tap, t = d["obs"], d["mask"], d["actions"].astype(np.int64), d["tapped"].astype(bool), d["t"]
        except Exception:
            st["unreadable"] += 1
            continue
        if info.get("result") not in REWARD:
            st["unknown_result"] += 1
            continue
        if not tap.any():
            st["no_taps"] += 1
            continue
        mid = st["matches"]
        st["matches"] += 1
        st[info["result"]] += 1
        st["steps_total"] += len(act)
        ret = match_returns(t, REWARD[info["result"]], gamma)
        play, wait = (act > 0) & tap, act == 0
        st["taps"] += int(play.sum())
        st["untapped_plays_dropped"] += int(((act > 0) & ~tap).sum())
        st["waits_total"] += int(wait.sum())
        keep = play | (wait & (rng.random(len(act)) < keep_wait))
        # the recorded mask must allow the recorded action, else its log-prob is -inf
        legal = np.unpackbits(mask, axis=1, count=N_ACTIONS)[np.arange(len(act)), np.clip(act, 0, N_ACTIONS - 1)] > 0
        st["illegal_dropped"] += int((keep & ~legal).sum())
        keep &= legal & (act >= 0) & (act < N_ACTIONS)
        cols["obs"].append(obs[keep].astype(np.float32))
        cols["mask"].append(mask[keep])
        cols["act"].append(act[keep])
        cols["w"].append(np.where(act[keep] > 0, 1.0, 1.0 / keep_wait).astype(np.float32))
        cols["ret"].append(ret[keep])
        cols["match"].append(np.full(int(keep.sum()), mid, np.int32))
    if not cols["act"]:
        data = {"obs": np.zeros((0, 399), np.float32), "mask": np.zeros((0, (N_ACTIONS + 7) // 8), np.uint8),
                "act": np.zeros(0, np.int64), "w": np.zeros(0, np.float32), "ret": np.zeros(0, np.float32), "match": np.zeros(0, np.int32)}
    else:
        data = {k: np.concatenate(v) for k, v in cols.items()}
    st["rows"] = len(data["act"])
    st["rows_play"] = int((data["act"] > 0).sum())
    st["rows_wait"] = st["rows"] - st["rows_play"]
    return data, st


def _batch(data, idx, dev):
    obs = torch.from_numpy(data["obs"][idx]).to(dev)
    mask = torch.from_numpy(np.unpackbits(data["mask"][idx], axis=1, count=N_ACTIONS).astype(bool)).to(dev)
    return obs, mask, torch.from_numpy(data["act"][idx]).to(dev), torch.from_numpy(data["w"][idx]).to(dev), torch.from_numpy(data["ret"][idx]).to(dev)


@torch.no_grad()
def values(policy, data, dev, chunk=1024) -> np.ndarray:
    out = []
    for s in range(0, len(data["act"]), chunk):
        obs, mask, *_ = _batch(data, np.arange(s, min(s + chunk, len(data["act"]))), dev)
        out.append(policy(obs, mask)[1].float().cpu().numpy())
    return np.concatenate(out) if out else np.zeros(0, np.float32)


def kl_rows(lq, lt, play, lq_ref, lt_ref):
    """Per-row KL(pi || ref) over the decision head, plus the tile head on rows that played."""
    kl = (lq.exp() * (lq - lq_ref)).sum(1)
    if lt is not None:
        pi = play.nonzero(as_tuple=True)[0]
        kl = kl + torch.zeros_like(kl).scatter(0, pi, (lt.exp() * (lt - lt_ref.clamp(min=-30))).sum(1))
    return kl


def finetune(policy, ref, data, epochs=3, lr=1e-5, beta=1.0, max_weight=20.0, kl_coef=0.2, vf_coef=0.5,
             batch=256, dev=torch.device("cpu"), seed=0, max_kl=0.1, log=print) -> list[dict]:
    """AWR + value fit + KL-to-ref on recorded rows. Advantages are refreshed every epoch.
    Stops early (before stepping) once a minibatch's KL to ref exceeds max_kl."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    opt = torch.optim.Adam(policy.parameters(), lr=lr, eps=1e-5)
    n, hist, stop = len(data["act"]), [], False
    for ep in range(1, epochs + 1):
        policy.eval()  # no dropout in this model; eval() just keeps behaviour identical to play
        adv = data["ret"] - values(policy, data, dev)
        awr = np.minimum(np.exp(adv / beta), max_weight).astype(np.float32)
        s = {k: [] for k in ("loss", "pi", "vf", "kl")}
        order = rng.permutation(n)
        for b in range(0, n, batch):
            idx = np.sort(order[b: b + batch])
            obs, mask, act, w, ret = _batch(data, idx, dev)
            aw = torch.from_numpy(awr[idx]).to(dev)
            logp, _, v, lq, lt, play = policy.evaluate(obs, mask, act, **EVAL_TEMPS)
            with torch.no_grad():
                _, _, _, lq_ref, lt_ref, _ = ref.evaluate(obs, mask, act, **EVAL_TEMPS)
            wsum = w.sum()
            pi_loss = -(w * aw * logp).sum() / wsum
            vf = (w * 0.5 * (v - ret) ** 2).sum() / wsum
            kl = (w * kl_rows(lq, lt, play, lq_ref, lt_ref)).sum() / wsum
            loss = pi_loss + vf_coef * vf + kl_coef * kl
            if max_kl and float(kl.detach()) > max_kl:
                log(f"  early stop: minibatch KL to the starting policy {float(kl.detach()):.4f} > --max-kl {max_kl:g}")
                stop = True
                break
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 0.5)
            opt.step()
            for k, x in (("loss", loss), ("pi", pi_loss), ("vf", vf), ("kl", kl)):
                s[k].append(float(x.detach()))
        row = {"epoch": ep, "early_stop": stop, **{k: float(np.mean(v)) if v else None for k, v in s.items()}, "adv_mean": float(adv.mean()),
               "adv_std": float(adv.std()), "awr_w_mean": float(awr.mean()), "awr_clipped": float((awr >= max_weight).mean())}
        hist.append(row)
        if s["loss"]:
            log(f"  epoch {ep}: loss {row['loss']:.4f} pi {row['pi']:.4f} vf {row['vf']:.4f} kl {row['kl']:.5f} | "
                f"A {row['adv_mean']:+.3f}±{row['adv_std']:.3f} w {row['awr_w_mean']:.2f} clipped {row['awr_clipped']:.1%}")
        if stop:
            break
    policy.eval()
    return hist


def describe(st: dict, gamma: float, keep_wait: float) -> str:
    return (f"files {st['files']} | usable matches {st['matches']} (win {st['win']}, loss {st['loss']}, draw {st['draw']}) | "
            f"skipped: unknown result {st['unknown_result']}, no taps {st['no_taps']}, unreadable {st['unreadable']}\n"
            f"steps {st['steps_total']} | taps {st['taps']} | waits {st['waits_total']} -> kept {st['rows_wait']} at {keep_wait:g} | "
            f"untapped plays dropped {st['untapped_plays_dropped']} | illegal dropped {st['illegal_dropped']} | "
            f"training rows {st['rows']} ({st['rows_play']} plays) | gamma {gamma:g} per {STEP_S:g}s")


def main(argv: list[str] | None = None) -> dict:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/phone")
    ap.add_argument("--init", default="checkpoints/ppo/final.pt", help="starting policy, also the frozen KL anchor")
    ap.add_argument("--out", default="checkpoints/phone", help="candidate.pt always, final.pt only if it passes the gate")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--beta", type=float, default=1.0, help="AWR temperature on the advantage")
    ap.add_argument("--max-weight", type=float, default=20.0)
    ap.add_argument("--kl-coef", type=float, default=0.2)
    ap.add_argument("--max-kl", type=float, default=0.1, help="stop training once a minibatch's KL to --init exceeds this (0 = off)")
    ap.add_argument("--vf-coef", type=float, default=0.5)
    ap.add_argument("--gamma", type=float, default=0.999, help="discount per 0.1 s of battle time")
    ap.add_argument("--keep-wait", type=float, default=0.1)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--eval-games", type=int, default=200, help="sim games for the safety gate (0 = skip, never promote)")
    ap.add_argument("--max-drop", type=float, default=0.02, help="largest allowed sim win-rate drop to promote")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dry-run", action="store_true", help="load + report dataset stats only")
    a = ap.parse_args(argv)

    data_dir = (ROOT / a.data).resolve()
    data, st = load_dataset(data_dir, a.gamma, a.keep_wait, a.seed)
    print(f"data: {data_dir}\n{describe(st, a.gamma, a.keep_wait)}")
    if len(data["ret"]):
        print(f"returns: mean {data['ret'].mean():+.3f}  min {data['ret'].min():+.3f}  max {data['ret'].max():+.3f}")
    if a.dry_run:
        return {"stats": st}
    if st["rows_play"] == 0:
        print("nothing to train on (need recorded matches with a known result and at least one tap); stopping.")
        return {"stats": st}

    out = (ROOT / a.out).resolve()
    if out == (CKPT / "ppo").resolve() or (CKPT / "ppo").resolve() in out.parents:
        raise SystemExit("refusing to write under checkpoints/ppo/")
    dev = torch.device(a.device)
    policy, init_meta = load_policy(ROOT / a.init, dev)
    ref, _ = load_policy(ROOT / a.init, dev)
    for p in ref.parameters():
        p.requires_grad_(False)

    print(f"fine-tuning {a.init} on {st['rows']} rows: epochs {a.epochs} lr {a.lr:g} beta {a.beta:g} kl {a.kl_coef:g}")
    t0 = time.time()
    hist = finetune(policy, ref, data, a.epochs, a.lr, a.beta, a.max_weight, a.kl_coef, a.vf_coef, a.batch, dev, a.seed, a.max_kl)
    train_sec = time.time() - t0

    ev0 = ev1 = None
    if a.eval_games > 0:
        print(f"safety gate: {a.eval_games} sim games each (same seeds)…", flush=True)
        ev0 = evaluate(ref, a.eval_games, workers=a.workers)
        ev1 = evaluate(policy, a.eval_games, workers=a.workers)
    wr0, wr1 = (ev0 or {}).get("win_rate"), (ev1 or {}).get("win_rate")
    promoted = wr0 is not None and wr1 >= wr0 - a.max_drop - 1e-9

    meta = {"phase": "phone", "init": a.init, "init_meta": init_meta, "epochs": a.epochs, "matches": st["matches"],
            "wins": st["win"], "losses": st["loss"], "draws": st["draw"], "rows": st["rows"],
            "sim_win_init": wr0, "sim_win": wr1, "promoted": promoted}
    cand = out / "candidate.pt"
    save_ckpt(policy, cand, meta)
    if promoted:
        shutil.copyfile(cand, out / "final.pt")
    row = {"run": "phone", "phase": "phone", "epoch": a.epochs, "init": a.init, "data": a.data,
           **{k: st[k] for k in ("matches", "win", "loss", "draw", "rows", "rows_play", "steps_total")},
           "lr": a.lr, "beta": a.beta, "kl_coef": a.kl_coef, "max_kl": a.max_kl, "gamma": a.gamma,
           **({k: hist[-1][k] for k in ("loss", "pi", "vf", "kl", "early_stop")} if hist else {}),
           "win_rate_init": wr0, "promoted": promoted, "train_sec": train_sec,
           "ckpt": str(cand.relative_to(ROOT)) if ROOT in cand.parents else str(cand),
           **(ev1 or {"win_rate": None})}
    log_metrics(row)

    pct = lambda v: "n/a" if v is None else f"{v:.1%}"
    print("\n=== summary ===")
    print(f"matches {st['matches']} (win {st['win']} / loss {st['loss']} / draw {st['draw']}), rows used {st['rows']} "
          f"({st['rows_play']} taps, {st['rows_wait']} sampled waits), {train_sec:.0f}s training"
          + (f", stopped early in epoch {hist[-1]['epoch']} (KL > {a.max_kl:g})" if hist and hist[-1]["early_stop"] else ""))
    print(f"sim win rate: start {pct(wr0)} -> candidate {pct(wr1)} over {a.eval_games} games"
          + ("" if wr0 is None else f" ({(wr1 - wr0) * 100:+.1f} pts)"))
    if promoted:
        print(f"PROMOTED: {cand} -> {out / 'final.pt'}")
    else:
        why = "sim eval skipped" if wr0 is None else f"dropped more than {a.max_drop * 100:g} pts"
        print(f"not promoted ({why}); candidate kept at {cand}")
    if st["matches"] < 20:
        print(f"note: {st['matches']} real matches is very little signal; the sim gate mostly checks nothing broke.")
    return {"stats": st, "hist": hist, "win_init": wr0, "win_cand": wr1, "promoted": promoted, "candidate": str(cand)}


if __name__ == "__main__":
    main()
