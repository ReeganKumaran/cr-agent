"""Vectorized Python wrapper around sim/server.ts (Node subprocesses, JSON lines).

    env = CREnv(num_envs=64, num_workers=8)
    obs, mask = env.reset(seeds=range(64))
    obs, mask, rew, done, infos = env.step(actions)

`obs` is float32 [N, OBS_DIM]; `mask` is bool [N, N_ACTIONS]. Envs auto-reset when done
(the returned obs is then the first obs of the next game; `infos[i]` holds the result).
With enemy="policy" the enemy's (mirrored) obs/mask are in `env.enemy_obs` / `env.enemy_mask`
and `step()` takes `enemy_actions`. With teacher=True, `env.teacher` holds the built-in
bot's action for the player side (used for behaviour cloning).
"""
from __future__ import annotations

import base64
import json
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SERVER = ROOT / "sim" / "server.ts"
TSX = ROOT / "node_modules" / ".bin" / "tsx"

OBS_DIM = 399
N_ACTIONS = 2305
MAX_ENTITIES = 64
ENT_FEATS = 6
GLOBAL_FEATS = 15
COLS, ROWS, TILES, SLOTS = 18, 32, 576, 4


def decode_action(a: int):
    """0 -> None, else (slot, col, row)."""
    if a <= 0:
        return None
    k = a - 1
    return k // TILES, (k % TILES) % COLS, (k % TILES) // COLS


def encode_action(slot: int, col: int, row: int) -> int:
    return 1 + slot * TILES + row * COLS + col


class _Worker:
    def __init__(self):
        node_bin = shutil.which("node")
        env = dict(os.environ)
        if node_bin:
            env["PATH"] = str(Path(node_bin).parent) + os.pathsep + env.get("PATH", "")
        self.p = subprocess.Popen(
            [str(TSX), str(SERVER)],
            cwd=ROOT,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
            env=env,
        )

    def send(self, msg: dict):
        self.p.stdin.write(json.dumps(msg) + "\n")
        self.p.stdin.flush()

    def recv(self) -> dict:
        line = self.p.stdout.readline()
        if not line:
            raise RuntimeError("sim server died:\n" + self.p.stderr.read())
        r = json.loads(line)
        if not r.get("ok"):
            raise RuntimeError("sim server error: " + str(r.get("error")))
        return r

    def close(self):
        try:
            self.send({"cmd": "close"})
        except Exception:
            pass
        try:
            self.p.wait(timeout=2)
        except Exception:
            self.p.kill()


def _f32(s: str, n: int) -> np.ndarray:
    return np.frombuffer(base64.b64decode(s), dtype=np.float32).reshape(n, OBS_DIM)


def _mask(s: str, n: int) -> np.ndarray:
    return np.frombuffer(base64.b64decode(s), dtype=np.uint8).reshape(n, N_ACTIONS).astype(bool)


class CREnv:
    def __init__(
        self,
        num_envs: int = 8,
        num_workers: int = 1,
        player_deck="default",
        enemy_deck="default",
        enemy: str = "bot",
        teacher: bool = False,
        shaping: float = 0.5,
    ):
        num_workers = max(1, min(num_workers, num_envs))
        self.num_envs = num_envs
        self.enemy = enemy
        self.teacher_on = teacher
        base, extra = divmod(num_envs, num_workers)
        self.sizes = [base + (1 if i < extra else 0) for i in range(num_workers)]
        self.workers = [_Worker() for _ in range(num_workers)]
        for w, n in zip(self.workers, self.sizes):
            w.send(
                {
                    "cmd": "init",
                    "n": n,
                    "player_deck": player_deck,
                    "enemy_deck": enemy_deck,
                    "enemy": enemy,
                    "teacher": teacher,
                    "shaping": shaping,
                }
            )
        infos = [w.recv() for w in self.workers]
        self.card_ids = infos[0]["card_ids"]
        self.vocab = infos[0]["vocab"]
        assert infos[0]["obs_dim"] == OBS_DIM and infos[0]["n_actions"] == N_ACTIONS
        self.enemy_obs = self.enemy_mask = self.teacher = None

    def _split(self, xs):
        out, i = [], 0
        for n in self.sizes:
            out.append(list(xs[i : i + n]))
            i += n
        return out

    def _gather(self, replies):
        obs = np.concatenate([_f32(r["obs"], n) for r, n in zip(replies, self.sizes)])
        mask = np.concatenate([_mask(r["mask"], n) for r, n in zip(replies, self.sizes)])
        if self.enemy == "policy":
            self.enemy_obs = np.concatenate([_f32(r["enemy_obs"], n) for r, n in zip(replies, self.sizes)])
            self.enemy_mask = np.concatenate([_mask(r["enemy_mask"], n) for r, n in zip(replies, self.sizes)])
        if self.teacher_on:
            self.teacher = np.array(sum((r["teacher"] for r in replies), []), dtype=np.int64)
        return obs, mask

    def reset(self, seeds=None):
        seeds = list(range(self.num_envs)) if seeds is None else [int(s) for s in seeds]
        assert len(seeds) == self.num_envs
        for w, s in zip(self.workers, self._split(seeds)):
            w.send({"cmd": "reset", "seeds": s})
        return self._gather([w.recv() for w in self.workers])

    def step(self, actions, enemy_actions=None):
        actions = [int(a) for a in actions]
        ea = self._split([int(a) for a in enemy_actions]) if enemy_actions is not None else [None] * len(self.workers)
        for w, a, e in zip(self.workers, self._split(actions), ea):
            msg = {"cmd": "step", "actions": a}
            if e is not None:
                msg["enemy_actions"] = e
            w.send(msg)
        replies = [w.recv() for w in self.workers]
        obs, mask = self._gather(replies)
        rew = np.array(sum((r["rewards"] for r in replies), []), dtype=np.float32)
        done = np.array(sum((r["dones"] for r in replies), []), dtype=bool)
        infos = sum((r["infos"] for r in replies), [])
        self.played = np.array(sum((r["played"] for r in replies), []), dtype=bool)
        return obs, mask, rew, done, infos

    def close(self):
        for w in self.workers:
            w.close()

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()


def random_masked_actions(mask: np.ndarray, rng: np.random.Generator, p_wait: float = 0.0) -> np.ndarray:
    """Uniform over legal actions (optionally forcing wait with prob p_wait)."""
    acts = np.zeros(len(mask), dtype=np.int64)
    for i, m in enumerate(mask):
        if rng.random() < p_wait:
            continue
        legal = np.flatnonzero(m)
        acts[i] = rng.choice(legal)
    return acts
