"""Learn from the phones while they play: whenever enough new real matches (with a result) have been
recorded in data/phone/, fine-tune with agent/train_phone.py (advantage-weighted, KL-anchored, with
the simulator safety gate). A promoted model lands in checkpoints/phone/final.pt, and the watchdog
switches each phone to it between matches.

    python -m agent.learn_loop [--every-matches 2] [--eval-games 200]
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "phone"
PHONE_FINAL = ROOT / "checkpoints" / "phone" / "final.pt"


def finished_matches() -> list[Path]:
    out = []
    for j in sorted(DATA.glob("*/*.json")):
        try:
            info = json.loads(j.read_text())
        except Exception:
            continue
        if info.get("result") in ("win", "loss", "draw") and info.get("n_taps", 0) > 0:
            out.append(j)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--every-matches", type=int, default=2)
    ap.add_argument("--eval-games", type=int, default=200)
    ap.add_argument("--poll", type=float, default=15)
    ap.add_argument("--max-drop", type=float, default=0.0,
                    help="promote only if the sim win rate is at least the current model's minus this (0 = no drop "
                         "allowed: rounds chain off each other, so allowed drops would add up)")
    a = ap.parse_args()
    trained_on = len(finished_matches())
    print(f"[learn] {trained_on} real matches recorded so far; training after every {a.every_matches} new ones", flush=True)
    while True:
        n = len(finished_matches())
        if n - trained_on >= a.every_matches or (trained_on == 0 and n >= a.every_matches):
            init = PHONE_FINAL if PHONE_FINAL.exists() else ROOT / "checkpoints" / "ppo" / "final.pt"
            print(f"[learn] {n} real matches: fine-tuning from {init.relative_to(ROOT)}", flush=True)
            r = subprocess.run([sys.executable, "-u", "-m", "agent.train_phone", "--init", str(init.relative_to(ROOT)),
                                "--eval-games", str(a.eval_games), "--max-drop", str(a.max_drop)], cwd=ROOT)
            print(f"[learn] train_phone exit {r.returncode}", flush=True)
            trained_on = n
        time.sleep(a.poll)


if __name__ == "__main__":
    main()
