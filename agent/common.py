"""Shared eval + logging helpers."""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch

from sim.env import CREnv, COLS, ROWS, TILES

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "runs"
CKPT = ROOT / "checkpoints"
METRICS = RUNS / "metrics.jsonl"
EVAL_SEED0 = 10_000_000  # eval seeds never used in training

# Eval decoding: near-greedy play/wait (temperature 0.1) as specified; card/tile sharpened too.
EVAL_TEMPS = dict(wait_temp=0.1, card_temp=0.3, tile_temp=0.3)


def log_metrics(row: dict):
    RUNS.mkdir(exist_ok=True)
    row = {"ts": time.time(), **row}
    with open(METRICS, "a") as f:
        f.write(json.dumps(row) + "\n")


def save_ckpt(policy, path: Path, meta: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": policy.state_dict(), "config": {"d": 128, "layers": 3, "heads": 4}, "meta": meta}, path)


def load_policy(path, dev=None):
    from agent.model import Policy, device

    dev = dev or device()
    ck = torch.load(path, map_location="cpu", weights_only=False)
    p = Policy(**ck.get("config", {}))
    p.load_state_dict(ck["model"])
    return p.to(dev).eval(), ck.get("meta", {})


@torch.no_grad()
def evaluate(policy, n_games=200, enemy_deck="default", workers=8, temps=None, seed0=EVAL_SEED0, opponent=None):
    """Play n_games (one per env, fixed seeds) vs the built-in bot (or `opponent` policy).
    Returns dict with win_rate, loss_rate, draw_rate, avg_crowns, cards/game, heatmap [32][18]."""
    temps = temps or EVAL_TEMPS
    dev = next(policy.parameters()).device
    was_training = policy.training
    policy.eval()
    enemy = "policy" if opponent is not None else "bot"
    heat = np.zeros((ROWS, COLS), dtype=np.int64)
    results = [None] * n_games
    with CREnv(n_games, workers, enemy_deck=enemy_deck, enemy=enemy) as env:
        obs, mask = env.reset(seeds=[seed0 + i for i in range(n_games)])
        active = np.ones(n_games, dtype=bool)
        while active.any():
            a, _, _ = policy.act(torch.from_numpy(obs).to(dev), torch.from_numpy(mask).to(dev), **temps)
            a = a.cpu().numpy()
            ea = None
            if opponent is not None:
                ea, _, _ = opponent.act(torch.from_numpy(env.enemy_obs).to(dev), torch.from_numpy(env.enemy_mask).to(dev), **temps)
                ea = ea.cpu().numpy()
            obs, mask, _, done, infos = env.step(a, ea)
            for i in np.flatnonzero(active & env.played):
                t = (a[i] - 1) % TILES
                heat[t // COLS, t % COLS] += 1
            for i in np.flatnonzero(active & done):
                results[i] = infos[i]
                active[i] = False
    if was_training:
        policy.train()
    w = sum(r["winner"] == "player" for r in results)
    l = sum(r["winner"] == "enemy" for r in results)
    return {
        "win_rate": w / n_games,
        "loss_rate": l / n_games,
        "draw_rate": (n_games - w - l) / n_games,
        "crowns_for": float(np.mean([r["crowns"][0] for r in results])),
        "crowns_against": float(np.mean([r["crowns"][1] for r in results])),
        "cards_per_game": float(np.mean([r["cards_played"] for r in results])),
        "heatmap": heat.tolist(),
    }
