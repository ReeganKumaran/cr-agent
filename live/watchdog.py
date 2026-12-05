"""Keep every phone playing Training Camp matches, and un-stick anything that stops.

    python -m live.watchdog [--serials A,B] [--every 10] [--max-matches N]
    touch runs/devices/watch.stop        # stop the watchdog (agents keep running)

Every `--every` seconds, for each connected, calibrated phone:
  * agent process dead            -> restart it (live.fleet)
  * agent alive but its state file has not changed for 20 s (frozen video / adb) -> kill + restart
  * in a battle but nothing played for 45 s with full elixir (hand not readable) -> save the frame, restart
  * not in a battle               -> take over the menus until the next Training Camp match starts:
        result screen -> OK; Google Play rating sheet -> "Not now"; event pop-up -> Close;
        other tab -> Battle tab; home -> menu -> Training Camp -> OK (start a training match).
    During the tutorial only (the "Training Progress" banner is on the home screen) it presses Battle,
    which then starts a tutorial training match, at most 3 times. After the tutorial it NEVER presses
    Battle: that would start a multiplayer match.
  * a screen it does not recognise for 60 s -> saves runs/devices/<serial>/stuck.png and logs NEEDS YOU.
Buttons are found by template matching on the live screen (any resolution of the same width class),
so taps go where the button actually is. Events go to logs/watchdog.log.
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import time
from pathlib import Path

import cv2
import numpy as np

from live.calibrate import Calibration
from live.device import ScreencapCapture, adb, list_devices
from live.fleet import CAL_DIR, DEV_RUNS, _alive, start
from live.perception import screen_state

ROOT = Path(__file__).resolve().parent.parent
UI = ROOT / "templates" / "ui"
LOG = ROOT / "logs" / "watchdog.log"
STOP = DEV_RUNS / "watch.stop"
REF_W, REF_H = 1080, 2460  # the launcher.json regions were measured on a 1080x2460 phone

# where each template normally sits (reference coords) and, if the tap is not the template centre,
# where to tap relative to the template's top-left corner
LCFG = json.loads((ROOT / "config" / "launcher.json").read_text())
REGIONS = dict(LCFG["templates"])
REGIONS.update({"menu_icon": [935, 274, 1031, 370], "play_review_not_now": [60, 2188, 510, 2303], "popup_close": [420, 2313, 660, 2393],
                # the Battle tab icon slides sideways depending on which tab is open: search the whole bar
                "nav_battle_tab": [20, 2305, 1060, 2415]})
TAP_OFFSET = {"training_confirm": (735 - 190, 1440 - 1195)}


def log(serial, msg):
    line = f"{time.strftime('%H:%M:%S')} [{serial}] {msg}"
    print(line, flush=True)
    LOG.parent.mkdir(exist_ok=True)
    with open(LOG, "a") as f:
        f.write(line + "\n")


class Screens:
    def __init__(self):
        # name.png plus optional name_2.png, name_3.png ... (the same button captured on other phones)
        self.tpl = {}
        for k in REGIONS:
            files = [UI / f"{k}.png"] + sorted(UI.glob(f"{k}_[0-9].png"))
            imgs = [cv2.imread(str(p)) for p in files if p.exists()]
            if imgs:
                self.tpl[k] = imgs

    def find(self, img, name, band=220):
        """Best match of a UI button (any of its captures) near where it usually is.
        Returns (score, (x, y) tap point)."""
        best = (0.0, None)
        for t in self.tpl.get(name, []):
            r = self._find1(img, name, t, band)
            if r[0] > best[0]:
                best = r
        return best

    def _find1(self, img, name, t, band):
        h, w = img.shape[:2]
        s = w / REF_W
        if abs(s - 1) > 0.01:
            t = cv2.resize(t, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        x0, y0, x1, y1 = [int(v * s) for v in REGIONS[name]]
        b = int(band * s + abs(h - REF_H * s))  # taller/shorter screens shift things up or down
        roi = img[max(0, y0 - b): min(h, y1 + b), max(0, x0 - 20): min(w, x1 + 20)]
        if roi.shape[0] < t.shape[0] or roi.shape[1] < t.shape[1]:
            return 0.0, None
        r = cv2.matchTemplate(roi, t, cv2.TM_CCOEFF_NORMED)
        _, mx, _, loc = cv2.minMaxLoc(r)
        tx, ty = max(0, x0 - 20) + loc[0], max(0, y0 - b) + loc[1]
        ox, oy = TAP_OFFSET.get(name, (t.shape[1] / s / 2, t.shape[0] / s / 2))
        return float(mx), (int(tx + ox * s), int(ty + oy * s))


class Phone:
    def __init__(self, serial, screens: Screens, ckpt: str):
        self.s, self.scr, self.ckpt = serial, screens, ckpt
        self.rd = DEV_RUNS / serial
        self.cal = Calibration.load(CAL_DIR / f"{serial}.json")
        self.cap = ScreencapCapture(serial)
        self.unknown_since = None
        self.battle_presses = 0
        self.menu_tries = 0
        self.last_state_ts, self.state_seen = None, time.time()
        self.last_tap_t = time.time()
        self.matches = 0
        self.was_in_battle = False
        pf = ROOT / "checkpoints" / "phone" / "final.pt"
        # a running agent was started on the newest model already: don't restart it just because the
        # watchdog itself restarted; only a model promoted from now on triggers a switch
        self.model_t = pf.stat().st_mtime if pf.exists() else 0
        if pf.exists():
            self.ckpt = str(pf.relative_to(ROOT))

    def tap(self, xy, what):
        adb("shell", "input", "tap", str(xy[0]), str(xy[1]), serial=self.s)
        log(self.s, f"tap {what} at {xy}")

    def restart_agent(self, why):
        log(self.s, f"RESTART agent: {why}")
        pid = _alive(self.rd / "live.pid")
        if pid:
            (self.rd / "live.stop").touch()
            t = time.time()
            while _alive(self.rd / "live.pid") and time.time() - t < 5:
                time.sleep(0.2)
            if _alive(self.rd / "live.pid"):
                os.kill(pid, signal.SIGKILL)
            (self.rd / "live.pid").unlink(missing_ok=True)
        start([self.s], self.ckpt, False)
        self.state_seen = time.time()

    def state(self):
        try:
            return json.loads((self.rd / "live_state.json").read_text())
        except Exception:
            return {}

    def check_resolution(self):
        """The phone's screen resolution changed since calibration (e.g. a HD+/FHD+ display setting):
        recalibrate, exactly if a battle is on screen, otherwise provisionally by scaling the old
        calibration (made exact at the next battle), and restart the agent so it taps in the right place."""
        img = self.cap.grab()
        h, w = img.shape[:2]
        provisional = self.cal.d.get("note", "").startswith("provisional")
        if tuple(self.cal.size) == (w, h) and not provisional:
            return
        from live.autocal import solve
        cal, score = solve(img)
        if score >= 0.9:
            new, how = cal, f"exact, from a battle frame (match {score:.2f})"
        elif tuple(self.cal.size) != (w, h):
            d = dict(self.cal.scaled_to(w, h).d, device_size=[w, h])
            d["note"] = f"provisional: scaled from {self.cal.size[0]}x{self.cal.size[1]}; made exact at the next battle"
            new, how = d, "provisional (scaled) until the next battle"
        else:
            return  # still provisional, no battle on screen yet
        old = f"{self.cal.size[0]}x{self.cal.size[1]}"
        (CAL_DIR / f"{self.s}.json").write_text(json.dumps(new, indent=1))
        self.cal = Calibration(new)
        log(self.s, f"screen {old} -> {w}x{h}: recalibrated, {how}")
        if self.cal.d.get("note", "").startswith("provisional"):
            self.stop_agent("calibration is provisional until the next battle; no taps until then")
        else:
            self.restart_agent("calibration changed")

    def stop_agent(self, why):
        pid = _alive(self.rd / "live.pid")
        if not pid:
            return
        log(self.s, f"STOP agent: {why}")
        (self.rd / "live.stop").touch()
        t = time.time()
        while _alive(self.rd / "live.pid") and time.time() - t < 5:
            time.sleep(0.2)
        if _alive(self.rd / "live.pid"):
            os.kill(pid, signal.SIGKILL)
        (self.rd / "live.pid").unlink(missing_ok=True)

    def check(self):
        # 0. provisional calibration (new phone): drive the menus, calibrate exactly at the first battle,
        #    and only then start the agent
        if self.cal.d.get("note", "").startswith("provisional"):
            self.check_resolution()
            if self.cal.d.get("note", "").startswith("provisional"):
                for _ in range(6):
                    if not self.menu_step():
                        break
                    time.sleep(2.5)
            return
        # resolution changed since calibration? (cheap: one screenshot every 30 s)
        if time.time() - getattr(self, "res_t", 0) > 30:
            self.res_t = time.time()
            self.check_resolution()
        # 1. agent alive and publishing?
        if not _alive(self.rd / "live.pid"):
            self.restart_agent("agent was not running")
            return
        st = self.state()
        if st.get("ts") != self.last_state_ts:
            self.last_state_ts, self.state_seen = st.get("ts"), time.time()
        elif time.time() - self.state_seen > 20:
            self.restart_agent("agent state frozen for 20 s (video or adb stalled)")
            return
        lr = st.get("last_result")
        if lr and lr.get("ts") != getattr(self, "last_result_ts", None):
            if getattr(self, "last_result_ts", "unset") != "unset":
                tag = "random-move CONTROL, not recorded" if lr.get("baseline") == "random" else "match saved for training"
                log(self.s, f"RESULT {lr['result']} {lr.get('crowns_my')}-{lr.get('crowns_enemy')} ({tag})")
            self.last_result_ts = lr.get("ts")
        elif not hasattr(self, "last_result_ts"):
            self.last_result_ts = lr.get("ts") if lr else None
        if st.get("screen", "").startswith("real-player match"):  # the agent refuses to play people
            if time.time() - getattr(self, "pvp_note_t", 0) > 120:
                log(self.s, "NEEDS YOU: a match against a REAL player is on screen; the agent is idle and won't play it")
                self.pvp_note_t = time.time()
            return
        # 2. in a battle: the agent's job, unless it has stopped acting
        if st.get("in_battle"):
            if not self.was_in_battle:
                log(self.s, "battle started; agent playing")
            self.was_in_battle, self.unknown_since, self.menu_tries, self.battle_presses = True, None, 0, 0
            self.off_once = False
            if st.get("tapped"):
                self.last_tap_t = time.time()
            if time.time() - self.last_tap_t > 45 and (st.get("elixir") or 0) >= 9.5:
                try:
                    cv2.imwrite(str(self.rd / "stuck.png"), self.cap.grab())
                except Exception:
                    pass
                self.restart_agent(f"no card played for 45 s at full elixir (hand read as {st.get('hand')})")
                self.last_tap_t = time.time()
            return
        if self.was_in_battle:
            # one frame off the battle screen (river tinted while a card is selected, a dimmed overlay)
            # is not the end of a match: wait for a second check before taking over the menus
            if not getattr(self, "off_once", False):
                self.off_once = True
                return
            self.off_once = False
            self.matches += 1
            self.was_in_battle = False
            log(self.s, f"battle over (match {self.matches} this session)")
        self.last_tap_t = time.time()
        # between matches (battle over confirmed by two checks): switch to a model fine-tuned on real matches, if a newer one was promoted
        pf = ROOT / "checkpoints" / "phone" / "final.pt"
        if pf.exists() and pf.stat().st_mtime > self.model_t:
            self.ckpt, self.model_t = str(pf.relative_to(ROOT)), pf.stat().st_mtime
            self.restart_agent("new model learned from real phone matches")
            return
        # 3. menus: take over until the next training match is on screen (a few steps per check)
        for _ in range(6):
            if not self.menu_step():
                break
            time.sleep(2.5)

    def ensure_game(self) -> bool:
        """Clash Royale in front? If another app or the home screen is showing, open the game
        (at most every 30 s). Returns True if the game is (now) in front."""
        focus = adb("shell", "dumpsys", "window", serial=self.s)
        line = next((ln for ln in focus.splitlines() if "mCurrentFocus" in ln), "")
        if "com.supercell.clashroyale" in line or "=null" in line:  # null: mid-transition, leave it
            return True
        if time.time() - getattr(self, "launch_t", 0) < 30:
            return False
        self.launch_t = time.time()
        if "com.supercell.clashroyale" not in adb("shell", "pm", "list", "packages", "com.supercell.clashroyale", serial=self.s):
            if time.time() - getattr(self, "not_installed_t", 0) > 600:  # say it once every 10 min, not every check
                log(self.s, "NEEDS YOU: Clash Royale is not installed on this phone")
                self.not_installed_t = time.time()
            return False
        adb("shell", "am", "start", "-n", LCFG["activity"], serial=self.s)
        log(self.s, f"opened Clash Royale (was showing {line.strip()[-60:]})")
        return False

    def menu_step(self) -> bool:
        """One recognised menu action. Returns True if it tapped something (call again), False to wait."""
        if not self.ensure_game():
            return False
        img = self.cap.grab()
        c = self.cal if tuple(self.cal.size) == (img.shape[1], img.shape[0]) else self.cal.scaled_to(img.shape[1], img.shape[0])
        ss = screen_state(img, c, None)
        if ss["arena"] or ss["hud"]:
            self.unknown_since = None
            return False  # battle (or its intro) on screen: the agent takes it from here
        f = {k: self.scr.find(img, k) for k in self.scr.tpl}
        sc = lambda k: f.get(k, (0.0, None))[0]
        if sc("result_ok") >= 0.8:
            self.tap(f["result_ok"][1], "result OK"); return self._known()
        if sc("play_review_not_now") >= 0.8:
            self.tap(f["play_review_not_now"][1], "Google Play rating sheet: Not now"); return self._known()
        if sc("training_confirm") >= 0.85:
            self.tap(f["training_confirm"][1], "'start a training match?' OK"); return self._known()
        if max(sc("menu_training_camp"), sc("menu_training_camp_locked")) >= 0.8:
            if sc("menu_training_camp_locked") > sc("menu_training_camp"):
                self._needs_you(img, "Training Camp is locked in the menu")
                return False
            self.tap(f["menu_training_camp"][1], "menu: Training Camp"); return self._known()
        if sc("popup_close") >= 0.85:
            self.tap(f["popup_close"][1], "pop-up Close"); return self._known()
        if sc("menu_icon") >= 0.8 and sc("home_nav") >= 0.7:
            if sc("training_banner") >= 0.75:  # still in the tutorial: Battle = tutorial training match
                if self.battle_presses >= 3:
                    self._needs_you(img, "pressed Battle 3 times in the tutorial and no match started (tutorial step?)")
                    return False
                self.battle_presses += 1
                s = img.shape[1] / REF_W
                self.tap((int(555 * s), int(img.shape[0] - (REF_H - 2030) * s)), "tutorial Battle (training match)")
                return self._known()
            if self.menu_tries >= 4:
                self._needs_you(img, "opened the menu 4 times but Training Camp never showed")
                return False
            self.menu_tries += 1
            self.tap(f["menu_icon"][1], "home: open menu (for Training Camp; never Battle)"); return self._known()
        if sc("nav_battle_tab") >= 0.8:
            self.tap(f["nav_battle_tab"][1], "switch to the Battle tab (home)"); return self._known()
        if self.unknown_since is None:
            self.unknown_since = time.time()
        elif time.time() - self.unknown_since > 60:
            self._needs_you(img, "unrecognised screen for 60 s (loading, or a pop-up I won't press)")
            self.unknown_since = time.time()
        return False

    def _known(self):
        self.unknown_since = None
        return True

    def _needs_you(self, img, msg):
        cv2.imwrite(str(self.rd / "stuck.png"), img)
        log(self.s, f"NEEDS YOU: {msg} (screen saved to {(self.rd / 'stuck.png').relative_to(ROOT)})")


_cal_note: dict[str, float] = {}


REF_CAL_PATH = ROOT / "config" / "calibration" / "reference_1080x2460.json"


def try_autocal(serial) -> bool:
    """New phone: calibrate it as soon as a battle (river + towers) is on its screen."""
    from live.autocal import OUT_DIR, solve
    try:
        img = ScreencapCapture(serial).grab()
        cal, score = solve(img)
    except Exception as e:
        log(serial, f"autocal failed: {e!r}")
        return False
    if score < 0.9:
        # Not in a battle: write a provisional calibration (the reference one scaled to this screen) so
        # the menus can be driven to a Training Camp match. No agent runs on a provisional calibration;
        # the first battle frame makes it exact (Phone.check_resolution) and only then the agent starts.
        from live.calibrate import Calibration
        h, w = img.shape[:2]
        d = dict(Calibration.load(REF_CAL_PATH).scaled_to(w, h).d, device_size=[w, h])
        d["note"] = "provisional: reference calibration scaled to this screen; made exact at the first battle"
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        (OUT_DIR / f"{serial}.json").write_text(json.dumps(d, indent=1))
        log(serial, f"new phone {w}x{h}: driving its menus to a Training Camp match; calibrating at the first battle")
        return True
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / f"{serial}.json").write_text(json.dumps(cal, indent=1))
    log(serial, f"calibrated automatically ({cal['note']})")
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--serials")
    ap.add_argument("--every", type=float, default=10.0)
    ap.add_argument("--ckpt", default="checkpoints/ppo/final.pt")
    ap.add_argument("--max-matches", type=int, default=0, help="per phone; 0 = no limit")
    a = ap.parse_args()
    screens = Screens()
    phones: dict[str, Phone] = {}
    STOP.unlink(missing_ok=True)
    print("REMINDER: Training Camp only, each phone on a secondary account. Automation can break Supercell's ToS.")
    while not STOP.exists():
        t0 = time.time()
        serials = a.serials.split(",") if a.serials else [d["serial"] for d in list_devices() if d["state"] == "device"]
        for s in serials:
            if s not in phones:
                if not (CAL_DIR / f"{s}.json").exists() and not try_autocal(s):
                    continue  # waits until a battle is on that phone's screen, then calibrates itself
                phones[s] = Phone(s, screens, a.ckpt)
                log(s, "watching")
            p = phones[s]
            if a.max_matches and p.matches >= a.max_matches:
                continue
            if (DEV_RUNS / s / "hold").exists():  # someone is working this phone's menus by hand
                continue
            try:
                p.check()
            except Exception as e:
                log(s, f"check failed: {e!r}")
        for s in [s for s in phones if s not in serials]:
            log(s, "phone disconnected")
            # its agent would keep acting on the last video frame; stop it, a fresh one starts on reconnect
            phones.pop(s).stop_agent("phone disconnected")
        time.sleep(max(0.0, a.every - (time.time() - t0)))
    STOP.unlink(missing_ok=True)
    print("watchdog stopped")


if __name__ == "__main__":
    main()
