"""Calibrate a new phone from one battle screenshot.

    python -m live.autocal --serial SERIAL            # grabs a frame (a battle must be on screen)
    python -m live.autocal --image shot.png --serial SERIAL

Matches a reference battle frame (training_evidence/images/calibration/phone_battle.png, whose
calibration was measured by hand on a 1080x2460 phone) against the new frame at several scales:
the arena is located by template matching the river and towers, and the card bar / elixir bar are
anchored to the bottom edge (that is how the game lays them out on taller or shorter screens).
Writes config/calibration/<serial>.json and checks the result by reading the hand and elixir.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
REF_IMG = ROOT / "training_evidence" / "images" / "calibration" / "phone_battle.png"
REF_CAL = ROOT / "config" / "calibration" / "reference_1080x2460.json"  # never written by tools
OUT_DIR = ROOT / "config" / "calibration"


def solve(img: np.ndarray, ref: np.ndarray | None = None, ref_cal: dict | None = None) -> tuple[dict, float]:
    ref = cv2.imread(str(REF_IMG)) if ref is None else ref
    rc = json.loads(REF_CAL.read_text()) if ref_cal is None else ref_cal
    h, w = img.shape[:2]
    rh, rw = ref.shape[:2]
    s0 = w / rw
    best = None
    for s in np.arange(s0 * 0.94, s0 * 1.06, s0 * 0.005):
        r = cv2.resize(ref, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        y0, y1, x0, x1 = int(1000 * s), int(1180 * s), int(100 * s), int(980 * s)  # river band
        res = cv2.matchTemplate(img, r[y0:y1, x0:x1], cv2.TM_CCOEFF_NORMED)
        _, mx, _, loc = cv2.minMaxLoc(res)
        if best is None or mx > best[0]:
            best = (mx, s, loc[0] - x0, loc[1] - y0)
    score, s, dx, dy = best
    arena = [[round(x * s + dx, 1), round(y * s + dy, 1)] for x, y in rc["arena_corners"]]
    bottom = lambda y: round(h - (rh - y) * s)  # card bar and elixir bar hug the bottom edge
    hand = [[round(x * s + dx), bottom(y)] for x, y in rc["hand_slots"]]
    elixir = [[round(x * s + dx), bottom(y)] for x, y in rc["elixir_bar"]]
    cal = {"arena_corners": arena, "hand_slots": hand, "elixir_bar": elixir, "image_size": [w, h], "device_size": [w, h],
           "note": f"auto-calibrated from the reference phone: scale {s:.3f}, arena offset ({dx},{dy}), match {score:.3f}"}
    return cal, float(score)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--serial", required=True)
    ap.add_argument("--image")
    ap.add_argument("--min-score", type=float, default=0.8)
    a = ap.parse_args()
    if a.image:
        img = cv2.imread(a.image)
    else:
        from live.device import ScreencapCapture
        img = ScreencapCapture(a.serial).grab()
    cal, score = solve(img)
    print(json.dumps(cal, indent=1))
    if score < a.min_score:
        raise SystemExit(f"match score {score:.2f} < {a.min_score}: is a battle on screen (river and towers visible)?")
    from live.calibrate import Calibration
    from live.perception import HandMatcher, read_elixir, screen_state
    c = Calibration(cal)
    hm = HandMatcher(None)
    print("screen:", screen_state(img, c, None))
    print("hand:", [hm.match(c.hand_crop(img, k)) for k in range(4)])
    out = OUT_DIR / f"{a.serial}.json"
    out.write_text(json.dumps(cal, indent=1))
    print(f"wrote {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
