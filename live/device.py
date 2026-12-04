"""ADB device access: screen capture (scrcpy stream if available, else screencap) and taps.

    python -m live.device            # list devices, measure capture latency, save a frame
"""
from __future__ import annotations

import shutil
import socket
import struct
import subprocess
import threading
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
ADB = shutil.which("adb") or str(Path.home() / "Library/Android/sdk/platform-tools/adb")


def adb(*args, serial=None, timeout=10, binary=False):
    cmd = [ADB] + (["-s", serial] if serial else []) + list(args)
    out = subprocess.run(cmd, capture_output=True, timeout=timeout)
    return out.stdout if binary else out.stdout.decode(errors="replace")


def list_devices():
    lines = adb("devices", "-l").strip().splitlines()[1:]
    devs = []
    for ln in lines:
        parts = ln.split()
        if len(parts) >= 2:
            devs.append({"serial": parts[0], "state": parts[1], "desc": " ".join(parts[2:])})
    return devs


def pick_serial(serial=None):
    devs = [d for d in list_devices() if d["state"] == "device"]
    if serial:
        return serial
    if not devs:
        raise SystemExit(
            "No ADB device in 'device' state. Run `adb devices`: 'unauthorized' means accept the "
            "USB-debugging prompt on the phone; empty means check the cable / emulator ADB setting."
        )
    return devs[0]["serial"]


class ScreencapCapture:
    """Fallback: `adb exec-out screencap` (raw RGBA, skips PNG encoding on the phone)."""

    name = "screencap"

    def __init__(self, serial):
        self.serial = serial

    def grab(self) -> np.ndarray:
        raw = adb("exec-out", "screencap", serial=self.serial, binary=True, timeout=10)
        if len(raw) < 16:
            raise RuntimeError("screencap returned nothing")
        w, h, fmt = struct.unpack("<III", raw[:12])
        hdr = len(raw) - w * h * 4
        img = np.frombuffer(raw[hdr:], dtype=np.uint8).reshape(h, w, 4)
        return cv2.cvtColor(img, cv2.COLOR_RGBA2BGR)

    def close(self):
        pass


class ScrcpyCapture:
    """Fast path: run the scrcpy server (from a local scrcpy install) and decode its raw H.264
    stream with PyAV in a background thread. grab() returns the latest decoded frame."""

    name = "scrcpy"

    def __init__(self, serial, max_size=1024, port=27199):
        import av  # noqa: F401  (pip install av)

        server = self._find_server()
        if not server:
            raise RuntimeError("scrcpy-server not found (brew install scrcpy)")
        version = subprocess.run(["scrcpy", "--version"], capture_output=True, text=True).stdout.split()[1]
        self.serial = serial
        adb("push", server, "/data/local/tmp/scrcpy-server.jar", serial=serial)
        adb("forward", f"tcp:{port}", "localabstract:scrcpy", serial=serial)
        self.proc = subprocess.Popen(
            [ADB, "-s", serial, "shell", "CLASSPATH=/data/local/tmp/scrcpy-server.jar", "app_process", "/",
             "com.genymobile.scrcpy.Server", version, "tunnel_forward=true", "audio=false", "control=false",
             "raw_stream=true", f"max_size={max_size}", "max_fps=30", "video_codec=h264", "cleanup=true"],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        # `adb forward` accepts the TCP connection even before the server listens, then
        # closes it; retry until the first real bytes of the stream arrive.
        self.sock, self.first = None, b""
        for _ in range(60):
            try:
                s = socket.create_connection(("127.0.0.1", port), timeout=2)
                s.settimeout(2)
                data = s.recv(1 << 16)
                if data:
                    s.settimeout(None)
                    self.sock, self.first = s, data
                    break
                s.close()
            except OSError:
                pass
            time.sleep(0.15)
        if self.sock is None:
            self.proc.kill()
            raise RuntimeError("could not connect to scrcpy server")
        self.frame = None
        self.frame_time = 0.0
        self.running = True
        self.t = threading.Thread(target=self._loop, daemon=True)
        self.t.start()
        t0 = time.time()
        while self.frame is None and time.time() - t0 < 5:
            time.sleep(0.02)
        if self.frame is None:
            self.close()
            raise RuntimeError("scrcpy produced no frames")

    @staticmethod
    def _find_server():
        for p in ["/opt/homebrew/share/scrcpy/scrcpy-server", "/usr/local/share/scrcpy/scrcpy-server",
                  "/usr/share/scrcpy/scrcpy-server"]:
            if Path(p).exists():
                return p
        return None

    def _loop(self):
        import av

        codec = av.CodecContext.create("h264", "r")
        data = self.first
        while self.running:
            if not data:
                try:
                    data = self.sock.recv(1 << 16)
                except OSError:
                    break
                if not data:
                    break
            for pkt in codec.parse(data):
                for fr in codec.decode(pkt):
                    self.frame = fr.to_ndarray(format="bgr24")
                    self.frame_time = time.time()
            data = b""

    def grab(self) -> np.ndarray:
        return self.frame.copy()

    def close(self):
        self.running = False
        try:
            self.sock.close()
        except Exception:
            pass
        try:
            self.proc.kill()
        except Exception:
            pass


def open_capture(serial, prefer="auto", port=27199):
    if prefer in ("auto", "scrcpy") and shutil.which("scrcpy"):
        try:
            return ScrcpyCapture(serial, port=port)
        except Exception as e:  # fall back, but say why
            print(f"[capture] scrcpy unavailable ({e}); falling back to adb screencap")
    return ScreencapCapture(serial)


class Tapper:
    """Persistent `adb shell` so each tap doesn't pay process start-up."""

    def __init__(self, serial):
        self.p = subprocess.Popen([ADB, "-s", serial, "shell"], stdin=subprocess.PIPE, text=True, bufsize=1)

    def tap(self, x, y):
        self.p.stdin.write(f"input tap {int(x)} {int(y)}\n")
        self.p.stdin.flush()

    def close(self):
        try:
            self.p.stdin.write("exit\n")
            self.p.stdin.flush()
            self.p.wait(timeout=2)
        except Exception:
            self.p.kill()


def screen_size(serial):
    out = adb("shell", "wm", "size", serial=serial)
    nums = [ln.split(":")[-1].strip() for ln in out.splitlines() if "size" in ln]
    w, h = map(int, nums[-1].split("x"))
    return w, h


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--serial")
    ap.add_argument("--capture", default="auto", choices=["auto", "scrcpy", "screencap"])
    ap.add_argument("--n", type=int, default=10)
    a = ap.parse_args()
    print("adb devices:")
    for d in list_devices():
        print(f"  {d['serial']:24s} {d['state']:12s} {d['desc']}")
    serial = pick_serial(a.serial)
    print(f"using {serial}, screen {screen_size(serial)}")
    cap = open_capture(serial, a.capture)
    lat = []
    for _ in range(a.n):
        t0 = time.time()
        img = cap.grab()
        lat.append((time.time() - t0) * 1000)
        if cap.name == "scrcpy":
            time.sleep(1 / 30)
    if cap.name == "scrcpy":
        # grab() just copies the latest decoded frame; report delivered fps and frame age instead
        seen, ages, t_end = set(), [], time.time() + 3
        while time.time() < t_end:
            seen.add(cap.frame_time)
            ages.append((time.time() - cap.frame_time) * 1000)
            time.sleep(0.005)
        print(f"capture={cap.name}: grab {np.median(lat):.1f} ms, stream {len(seen)/3:.0f} fps (static screens send fewer), "
              f"decoded-frame age median {np.median(ages):.0f} ms (+ encoder/transport delay on the device)")
    else:
        print(f"capture={cap.name}: median {np.median(lat):.0f} ms, min {min(lat):.0f}, max {max(lat):.0f} over {a.n} grabs")
    out = ROOT / "config" / "last_frame.png"
    out.parent.mkdir(exist_ok=True)
    cv2.imwrite(str(out), img)
    print(f"frame {img.shape[1]}x{img.shape[0]} saved to {out}")
    cap.close()
