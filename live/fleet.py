"""Run the agent on every connected phone at once (one live.play process per phone).

    python -m live.fleet status
    python -m live.fleet start [--serials A,B] [--ckpt checkpoints/ppo/final.pt] [--dry-run]
    python -m live.fleet stop  [--serials A,B]

Each phone gets its own calibration (config/calibration/<serial>.json, make one with
`python -m live.autocal --serial S` while a battle is on screen), its own output folder
runs/devices/<serial>/, its own dashboard stream port (8510, 8511, ...) and scrcpy port.
Optional per-phone deck/name in config/devices.json (default deck: auto).
The agents only tap during a battle; starting a Training Camp match on each phone is up to the
person (or the launcher). Training Camp / Friendly Battles only, each phone on a secondary account.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

from live.device import adb, list_devices

ROOT = Path(__file__).resolve().parent.parent
DEV_RUNS = ROOT / "runs" / "devices"
CAL_DIR = ROOT / "config" / "calibration"
DEVICES = ROOT / "config" / "devices.json"


def _cfg() -> dict:
    try:
        return json.loads(DEVICES.read_text())
    except Exception:
        return {}


def _alive(pidfile: Path) -> int | None:
    try:
        pid = int(pidfile.read_text())
        os.kill(pid, 0)
        return pid
    except (OSError, ValueError):
        return None


def slots(serials: list[str]) -> dict[str, int]:
    """Stable port slot per phone: known phones keep their index in devices.json."""
    order = list(_cfg()) + sorted(s for s in serials if s not in _cfg())
    return {s: order.index(s) for s in serials}


def status(serials):
    cfg = _cfg()
    for s in serials:
        rd = DEV_RUNS / s
        pid = _alive(rd / "live.pid")
        st = {}
        try:
            st = json.loads((rd / "live_state.json").read_text())
        except Exception:
            pass
        cal = "yes" if (CAL_DIR / f"{s}.json").exists() else "NO (run live.autocal)"
        print(f"{s:14s} {cfg.get(s, {}).get('name', adb('shell', 'getprop', 'ro.product.model', serial=s).strip()):18s} "
              f"calibrated: {cal:22s} agent: {'pid ' + str(pid) if pid else 'stopped':10s} "
              f"screen: {st.get('screen', '-')}, t={st.get('battle_t', '-')}, hand={st.get('hand', '-')}")


def start(serials, ckpt, dry_run):
    cfg, idx = _cfg(), slots(serials)
    (ROOT / "logs").mkdir(exist_ok=True)
    for s in serials:
        rd = DEV_RUNS / s
        if _alive(rd / "live.pid"):
            print(f"{s}: already running")
            continue
        cal = CAL_DIR / f"{s}.json"
        if not cal.exists():
            print(f"{s}: no calibration yet. Open a Training Camp battle on it and run: python -m live.autocal --serial {s}")
            continue
        i = idx[s]
        cmd = [sys.executable, "-u", "-m", "live.play", "--ckpt", ckpt, "--no-window", "--serial", s,
               "--deck", cfg.get(s, {}).get("deck", "auto"), "--dismiss-tutorial", "--reserve", "0",
               "--run-dir", str(rd.relative_to(ROOT)), "--calibration", str(cal.relative_to(ROOT)),
               "--stream-port", str(8510 + i), "--scrcpy-port", str(27210 + i)] + (["--dry-run"] if dry_run else [])
        if cfg.get(s, {}).get("baseline") == "random":  # control experiment, never recorded for training
            cmd += ["--baseline", "random", "--no-record"]
        rd.mkdir(parents=True, exist_ok=True)
        log = open(ROOT / "logs" / f"live_{s}.log", "a")
        p = subprocess.Popen(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        (rd / "live.pid").write_text(str(p.pid))
        print(f"{s}: started pid {p.pid}, stream http://127.0.0.1:{8510 + i}/phone, log logs/live_{s}.log")


def stop(serials):
    for s in serials:
        rd = DEV_RUNS / s
        if _alive(rd / "live.pid"):
            (rd / "live.stop").touch()
            print(f"{s}: stop requested")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["status", "start", "stop"])
    ap.add_argument("--serials", help="comma list (default: every connected phone)")
    ap.add_argument("--ckpt", default="checkpoints/ppo/final.pt")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    serials = a.serials.split(",") if a.serials else [d["serial"] for d in list_devices() if d["state"] == "device"]
    if not serials:
        raise SystemExit("no phones connected (adb devices is empty)")
    {"status": lambda: status(serials), "start": lambda: start(serials, a.ckpt, a.dry_run), "stop": lambda: stop(serials)}[a.cmd]()


if __name__ == "__main__":
    main()
