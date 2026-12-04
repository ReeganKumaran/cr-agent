"""Record real phone matches for offline fine-tuning (agent/train_phone.py).

One MatchRecorder per live/play.py process (one per phone):

    rec = MatchRecorder(serial, ckpt)
    rec.step(obs, mask, action, tapped, battle_t)      # every decision, ~10 Hz
    rec.end("win", 3, 1)                               # on the result screen

Each match -> data/phone/<serial>/<UTC timestamp>.npz (obs, packed mask, actions, tapped, t)
plus a sibling .json (serial, ckpt, result, crowns, n_steps, n_taps, duration).

detect_result(img) reads the end-of-match screen (the two name banners and the 3+3 crown
slots above them) with plain colour thresholds; ResultWatcher only reports a reading once it
has been stable for a few frames, because the crowns pop in one by one.
"""
from __future__ import annotations

import json
import os
import re
import time
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
OBS_DIM, N_ACTIONS = 399, 2305
MIN_STEPS = 20
RESULTS = ("win", "loss", "draw")


def _utc_stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


class MatchRecorder:
    """Buffers (obs, mask, action, tapped, t) per decision and writes one file per match."""

    def __init__(self, serial: str, ckpt: str, root: Path | str = ROOT / "data" / "phone", meta: dict | None = None):
        self.serial, self.ckpt, self.meta = str(serial), str(ckpt), dict(meta or {})
        self.dir = Path(root) / re.sub(r"[^A-Za-z0-9._-]", "_", self.serial)  # wifi serials contain ':'
        self._reset()

    def _reset(self):
        self._obs, self._mask, self._act, self._tap, self._t, self._extra = [], [], [], [], [], []
        self._wall0 = self._wall1 = None
        self._started = None

    @property
    def active(self) -> bool:
        return bool(self._obs)

    @property
    def n_steps(self) -> int:
        return len(self._obs)

    def start(self):
        """Begin a fresh match (drops anything buffered). step() also starts implicitly."""
        self._reset()
        self._started = _utc_stamp()

    def step(self, obs: np.ndarray, mask: np.ndarray, action: int, tapped: bool, battle_t: float, extra: dict | None = None):
        if not self._obs:
            self._started = self._started or _utc_stamp()
            self._wall0 = time.time()
        self._wall1 = time.time()
        self._obs.append(np.asarray(obs, np.float32).reshape(OBS_DIM))
        self._mask.append(np.packbits(np.asarray(mask, bool).reshape(N_ACTIONS)))
        self._act.append(int(action))
        self._tap.append(bool(tapped))
        self._t.append(float(battle_t))
        if extra:
            self._extra.append({"i": len(self._obs) - 1, **extra})

    def end(self, result: str | None, crowns_my: int | None = None, crowns_enemy: int | None = None) -> Path | None:
        """Write the match (if >= MIN_STEPS steps) and reset. Returns the .npz path or None."""
        if result is not None and result not in RESULTS:
            raise ValueError(f"result must be one of {RESULTS} or None, got {result!r}")
        n = len(self._obs)
        if n < MIN_STEPS:
            self._reset()
            return None
        self.dir.mkdir(parents=True, exist_ok=True)
        stamp = self._started or _utc_stamp()
        path, k = self.dir / f"{stamp}.npz", 1
        while path.exists() or path.with_suffix(".json").exists():
            path, k = self.dir / f"{stamp}_{k}.npz", k + 1
        act = np.array(self._act, np.int16)
        tap = np.array(self._tap, bool)
        tmp = path.with_suffix(".tmp")
        with open(tmp, "wb") as f:  # write-then-rename so a trainer never reads half a file
            np.savez_compressed(f, obs=np.stack(self._obs), mask=np.stack(self._mask), actions=act,
                                tapped=tap, t=np.array(self._t, np.float32))
        os.replace(tmp, path)
        info = {
            "version": 1, "serial": self.serial, "ckpt": self.ckpt, "result": result,
            "crowns_my": crowns_my, "crowns_enemy": crowns_enemy, "n_steps": n,
            "n_taps": int(tap.sum()), "n_play_decisions": int((act > 0).sum()),
            "duration": round((self._wall1 or 0) - (self._wall0 or 0), 2),
            "battle_t": [round(self._t[0], 2), round(self._t[-1], 2)],
            "started_utc": stamp, "ended_utc": _utc_stamp(), "file": path.name, **self.meta,
        }
        if self._extra:
            info["extra"] = self._extra
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(info, indent=1))
        os.replace(tmp, path.with_suffix(".json"))
        self._reset()
        return path


def load_match(path: Path | str) -> tuple[dict, dict]:
    """(arrays, info) for one recorded match; mask unpacked to bool [T, 2305]."""
    path = Path(path)
    with np.load(path) as d:
        arr = {k: d[k] for k in d.files}
    arr["mask"] = np.unpackbits(arr["mask"], axis=1, count=N_ACTIONS).astype(bool)
    info = json.loads(path.with_suffix(".json").read_text())
    return arr, info


# ------------------------------------------------------------------ result screen
# Everything is relative: y as a fraction of height for the search ranges, sizes in units of
# the screen width (the game UI scales with width; measured on 1080x2412 and 1080x2460).
_STRIP = (0.78, 0.90)            # x range used to find the name banners (right of the name text)
_SLOTS = (0.265, 0.50, 0.735)    # crown slot centres (x / W), half-width 0.07 W
_CROWN_BAND = (0.24, 0.04)       # crowns sit between banner_top - 0.24 W and banner_top - 0.04 W
_LIT = 0.12                      # gold fraction of a slot box: lit crowns ~0.28, cushions ~0.00


def _masks(img_bgr):
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    sat = (s > 120) & (v > 90)
    red = ((h >= 165) | (h <= 5)) & sat
    blue = (h >= 100) & (h <= 120) & sat
    gold = (h >= 12) & (h <= 30) & (s > 110) & (v > 170)
    return red, blue, gold


def _banner_top(m, y0: float, y1: float, W: int, H: int):
    """Top row of the longest run of rows that are >80% banner colour in the side strip."""
    a, b = int(y0 * H), int(y1 * H)
    frac = m[a:b, int(_STRIP[0] * W): int(_STRIP[1] * W)].mean(1) > 0.8
    best, start = (0, None), None
    for i, on in enumerate(np.append(frac, False)):
        if on and start is None:
            start = i
        elif not on and start is not None:
            if i - start > best[0]:
                best = (i - start, start)
            start = None
    length, top = best
    if top is None or not (0.07 * W <= length <= 0.2 * W):
        return None
    return a + top, length


def _crowns(gold, top: int, W: int):
    y0, y1 = max(0, top - int(_CROWN_BAND[0] * W)), top - int(_CROWN_BAND[1] * W)
    fr = [float(gold[y0:y1, int((cx - 0.07) * W): int((cx + 0.07) * W)].mean()) for cx in _SLOTS]
    return sum(f > _LIT for f in fr), fr


_WINNER = 0.08  # fraction of bright "Winner!" text pixels in the band; measured 0.22-0.24 vs 0.00


def _winner_text(img_bgr, top: int, W: int) -> float:
    y0, y1 = max(0, top - int(0.30 * W)), max(0, top - int(0.23 * W))
    r = cv2.cvtColor(img_bgr[y0:y1, int(0.3 * W): int(0.7 * W)], cv2.COLOR_BGR2HSV)
    if r.size == 0:
        return 0.0
    pink = (r[..., 2] > 215) & (r[..., 1] < 120)
    cyan = (r[..., 0] >= 80) & (r[..., 0] <= 100) & (r[..., 1] > 80) & (r[..., 2] > 200)
    return float((pink | cyan).mean())


def detect_result(img_bgr: np.ndarray, debug: bool = False) -> dict | None:
    """End-of-match screen -> {"result": "win"|"loss"|"draw", "crowns_my", "crowns_enemy"};
    None if this is not a result screen. Our side is the blue banner at the bottom."""
    if img_bgr is None or img_bgr.ndim != 3:
        return None
    H, W = img_bgr.shape[:2]
    red, blue, gold = _masks(img_bgr)
    rb = _banner_top(red, 0.20, 0.50, W, H)
    bb = _banner_top(blue, 0.45, 0.80, W, H)
    if rb is None or bb is None:
        return None
    gap = (bb[0] - rb[0]) / W  # ~0.51 W on both phones
    if not 0.35 <= gap <= 0.70:
        return None
    ce, fe = _crowns(gold, rb[0], W)
    cm, fm = _crowns(gold, bb[0], W)
    # The game's own verdict: the "Winner!" text sits above the winner's crowns (cyan for us, pink for
    # them). It decides tiebreaks (equal crowns, decided on tower health), which crowns alone call a draw.
    wt, wb = _winner_text(img_bgr, rb[0], W), _winner_text(img_bgr, bb[0], W)
    if wb > _WINNER and wb > wt:
        res = "win"
    elif wt > _WINNER and wt > wb:
        res = "loss"
    else:
        # No "Winner!" text yet: the result animation is still running (banners sliding in, crowns
        # not popped). Reading crowns now gives 0-0 "draws", so wait for the final screen.
        return None
    out = {"result": res, "crowns_my": cm, "crowns_enemy": ce}
    if cm == ce and res != "draw":
        out["tiebreak"] = True
    if debug:
        out.update(winner_top=wt, winner_bottom=wb, red_top=rb[0] / H, blue_top=bb[0] / H, gap_w=gap, gold_enemy=fe, gold_my=fm)
    return out


class ResultWatcher:
    """Feed every frame; returns the reading once it has been identical for `stable` frames
    in a row (the crowns are animated in), then stays quiet until the screen goes away."""

    def __init__(self, stable: int = 3):
        self.stable, self._last, self._n, self._fired = stable, None, 0, False

    def update(self, img_bgr: np.ndarray) -> dict | None:
        r = detect_result(img_bgr)
        if r is None:
            self._last, self._n, self._fired = None, 0, False
            return None
        self._n = self._n + 1 if r == self._last else 1
        self._last = r
        if self._n >= self.stable and not self._fired:
            self._fired = True
            return r
        return None
