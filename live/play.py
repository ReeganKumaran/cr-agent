"""Stage 5: live play on the phone/emulator.

    python -m live.play --ckpt checkpoints/ppo/final.pt --dry-run     # draw intent, never tap
    python -m live.play --ckpt checkpoints/ppo/final.pt               # tap for real

ONLY use Training Camp or Friendly Battles, on a secondary account.
Loop: capture -> perceive -> obs/mask (same encoding as the sim) -> policy -> (re-check elixir) ->
tap card slot, then tile. At most one action every --min-interval seconds (0.5 s).
Keys in the window: q quit, c reset battle clock (press at battle start), p pause/unpause tapping.
Every decision is logged to runs/live.jsonl (action, confidence, latency) for the dashboard.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from agent.common import EVAL_TEMPS, load_policy
from live.calibrate import Calibration
from live.device import Tapper, open_capture, pick_serial
from live.obs_builder import CARD_META, build_mask, build_obs
from live.perception import Perceiver, draw_perception, read_elixir

ROOT = Path(__file__).resolve().parent.parent
LIVE_LOG = ROOT / "runs" / "live.jsonl"
LIVE_FRAME = ROOT / "runs" / "live_frame.jpg"   # latest annotated phone frame, for the dashboard
LIVE_STATE = ROOT / "runs" / "live_state.json"  # latest perception + model output, for the dashboard
LIVE_STOP = ROOT / "runs" / "live.stop"         # touch this file to stop a --no-window run
DEFAULT_DECK = "knight,archers,giant,fireball,musketeer,mini-pekka,baby-dragon,arrows"
TILES, COLS = 576, 18


def draw_intent(img, cal, action, p, card, conf, lat_ms, dry):
    out = img
    if action > 0:
        slot, t = (action - 1) // TILES, (action - 1) % TILES
        col, row = t % COLS, t // COLS
        sx, sy = map(int, cal.hand[slot])
        cv2.rectangle(out, (int(sx - cal.card_w / 2), int(sy - cal.card_h / 2)), (int(sx + cal.card_w / 2), int(sy + cal.card_h / 2)), (0, 255, 255), 4)
        corners = [cal.tile_to_px(col + dx, row + dy) for dx, dy in ((0, 0), (1, 0), (1, 1), (0, 1))]
        cv2.polylines(out, [np.int32(corners)], True, (0, 255, 255), 3)
        tx, ty = map(int, cal.tile_center_px(col, row))
        cv2.arrowedLine(out, (sx, int(sy - cal.card_h / 2)), (tx, ty), (0, 255, 255), 2, tipLength=0.04)
        label = f"{card} -> ({col},{row})  p_play {1 - p[0]:.2f} tile {conf:.2f}"
    else:
        label = f"wait  p_wait {p[0]:.2f}"
    label += f"  |  {lat_ms:.0f} ms  {'DRY-RUN' if dry else 'LIVE'}"
    y = out.shape[0] - 20
    cv2.putText(out, label, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 5)
    cv2.putText(out, label, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
    return out


def publish(view, state):
    """Atomically write the annotated frame + model state for dashboard/app.py."""
    sc = min(1.0, 900 / view.shape[0])
    tmp = LIVE_FRAME.with_suffix(".tmp.jpg")
    cv2.imwrite(str(tmp), cv2.resize(view, None, fx=sc, fy=sc), [cv2.IMWRITE_JPEG_QUALITY, 80])
    os.replace(tmp, LIVE_FRAME)
    tmp = LIVE_STATE.with_suffix(".tmp.json")
    tmp.write_text(json.dumps(state))
    os.replace(tmp, LIVE_STATE)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--no-window", action="store_true", help="headless: watch it in the dashboard instead; stop with `touch runs/live.stop`")
    ap.add_argument("--publish-hz", type=float, default=4.0, help="how often the dashboard frame/state is refreshed")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--deck", default=DEFAULT_DECK, help="comma list, or 'auto' = every card that has templates")
    ap.add_argument("--serial")
    ap.add_argument("--capture", default="auto")
    ap.add_argument("--min-interval", type=float, default=0.5)
    ap.add_argument("--tap-gap", type=float, default=0.08, help="seconds between the card tap and the tile tap")
    a = ap.parse_args()

    print("REMINDER: Training Camp / Friendly Battles only, on a secondary account. Automation can break Supercell's ToS.")
    dev = torch.device("cpu")  # batch of 1: CPU is lower latency than MPS round-trips
    policy, meta = load_policy(ROOT / a.ckpt, dev)
    serial = pick_serial(a.serial)
    cap = open_capture(serial, a.capture)
    tapper = None if a.dry_run else Tapper(serial)
    cal0 = Calibration.load()
    from live.perception import TEMPLATES
    deck = sorted(d.name for d in TEMPLATES.iterdir() if d.is_dir()) if a.deck == "auto" else a.deck.split(",")
    per = Perceiver(cal0, deck)
    LIVE_LOG.parent.mkdir(exist_ok=True)
    log = open(LIVE_LOG, "a")
    paused, last_action_t, fps, last = False, 0.0, 0.0, time.time()
    last_frame_t, last_pub = 0.0, 0.0
    LIVE_STOP.unlink(missing_ok=True)
    print(f"policy {a.ckpt} ({meta}), capture={cap.name}, mode={'DRY-RUN' if a.dry_run else 'LIVE'}; press c at battle start")
    try:
        while True:
            if LIVE_STOP.exists():
                LIVE_STOP.unlink(missing_ok=True)
                break
            if cap.name == "scrcpy":
                # one decision per new video frame (static screens send none: re-check at 10 Hz)
                t_wait = time.time()
                while cap.frame_time == last_frame_t and time.time() - t_wait < 0.1:
                    time.sleep(0.003)
                last_frame_t = cap.frame_time
            t0 = time.perf_counter()
            img = cap.grab()
            t_cap = time.perf_counter()
            p = per(img)
            cal = p["cal"]
            t_per = time.perf_counter()
            action, probs, conf, card = 0, np.array([1.0, 0, 0, 0, 0]), 0.0, None
            ready = any(c is not None for c in p["hand"])  # unknown slots are masked out
            obs_t = mask_t = None
            if ready:
                obs = build_obs(p)
                mask = build_mask(obs)
                obs_t, mask_t = torch.from_numpy(obs)[None], torch.from_numpy(mask)[None]
                a_t, q, c = policy.act(obs_t, mask_t, **EVAL_TEMPS)
                action, probs, conf = int(a_t[0]), q[0].numpy(), float(c[0])
            t_model = time.perf_counter()
            tapped = False
            skip_reason = None
            if action > 0:
                slot, t = (action - 1) // TILES, (action - 1) % TILES
                card = p["hand"][slot]
                if time.time() - last_action_t < a.min_interval:
                    skip_reason = "min-interval"
                elif paused:
                    skip_reason = "paused"
                elif not a.dry_run:
                    # re-check elixir on a fresh frame right before committing
                    fresh = cap.grab()
                    el = read_elixir(fresh, cal if tuple(cal.size) == (fresh.shape[1], fresh.shape[0]) else cal0.scaled_to(fresh.shape[1], fresh.shape[0]))
                    if el + 0.05 < CARD_META[card]["cost"]:
                        skip_reason = f"elixir {el:.1f} < {CARD_META[card]['cost']}"
                    else:
                        sx, sy = cal0.to_device(*cal0.hand[slot])
                        tx, ty = cal0.to_device(*cal0.tile_center_px(t % COLS, t // COLS))
                        tapper.tap(sx, sy)
                        time.sleep(a.tap_gap)
                        tapper.tap(tx, ty)
                        tapped = True
                if skip_reason is None:
                    last_action_t = time.time()
            t_end = time.perf_counter()
            lat = (t_end - t0) * 1000
            row = {
                "ts": time.time(), "battle_t": round(p["time"], 2), "action": action, "card": card,
                "tile": [((action - 1) % TILES) % COLS, ((action - 1) % TILES) // COLS] if action else None,
                "p_play": float(1 - probs[0]), "tile_conf": conf, "elixir": p["elixir"], "hand": p["hand"],
                "units": len(p["units"]), "tapped": tapped, "dry_run": a.dry_run, "skip": skip_reason,
                "latency_ms": {"capture": (t_cap - t0) * 1000, "perceive": (t_per - t_cap) * 1000,
                               "model": (t_model - t_per) * 1000, "act": (t_end - t_model) * 1000, "total": lat},
            }
            log.write(json.dumps(row) + "\n"); log.flush()
            if action > 0 and skip_reason is None:
                print(f"[{p['time']:6.1f}s] {'TAP' if tapped else 'DRY'} {card:>12s} -> tile {row['tile']}  p_play {row['p_play']:.2f} conf {conf:.2f}  {lat:.0f} ms")
            now = time.time()
            fps = 0.9 * fps + 0.1 / max(1e-3, now - last)
            last = now
            view = draw_perception(img, p, fps)
            view = draw_intent(view, cal, action if skip_reason in (None, "min-interval") else 0, probs, card, conf, lat, a.dry_run)
            if paused:
                cv2.putText(view, "PAUSED (p)", (10, view.shape[0] // 2), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0, 0, 255), 3)
            if now - last_pub >= 1.0 / a.publish_hz:
                last_pub = now
                # tile distribution of the chosen card (or the model's favourite legal card when waiting)
                show_slot, tile_probs = None, None
                if action > 0:
                    show_slot = (action - 1) // TILES
                elif obs_t is not None and float(probs[1:].max()) > 0:
                    show_slot = int(probs[1:].argmax())
                if show_slot is not None:
                    with torch.no_grad():
                        _, _, ctx = policy(obs_t, mask_t)
                        tl = policy.tile_logits(ctx, torch.tensor([show_slot]))
                        tile_probs = torch.softmax(tl.float() / EVAL_TEMPS["tile_temp"], 1)[0]
                    tile_probs = [round(float(v), 4) for v in tile_probs]
                publish(view, {
                    **row, "mode": "DRY-RUN" if a.dry_run else "LIVE", "paused": paused, "ckpt": a.ckpt, "ckpt_meta": meta,
                    "probs": [float(v) for v in probs], "hand_scores": [float(v) for v in p["hand_scores"]],
                    "next_card": p["next_card"], "towers": p["towers"], "tile_slot": show_slot,
                    "tile_card": p["hand"][show_slot] if show_slot is not None else None, "tile_probs": tile_probs,
                    "loop_fps": fps, "capture": cap.name, "unit_detector": per.units.ok,
                })
            if a.no_window:
                continue
            s = min(1.0, 900 / view.shape[0])
            cv2.imshow("cr-agent live (q quit, c clock, p pause)", cv2.resize(view, None, fx=s, fy=s))
            k = cv2.waitKey(1) & 0xFF
            if k == ord("q"):
                break
            if k == ord("c"):
                per.reset_clock(); print("battle clock reset")
            if k == ord("p"):
                paused = not paused
    finally:
        cap.close()
        if tapper:
            tapper.close()
        log.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
