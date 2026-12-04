"""Train the YOLOv8n unit detector (perception only) on a Roboflow Clash Royale dataset.

    export ROBOFLOW_API_KEY=...                       # your key, never committed
    python -m live.train_yolo --dataset <workspace>/<project>/<version> --epochs 60

Downloads the dataset in YOLOv8 format to data/yolo/, trains, and copies best.pt to
models/units.pt (picked up automatically by live/perception.py).
--init coco (default) starts from Ultralytics' COCO-pretrained yolov8n.pt: a generic object
detector, not a gameplay model. --init scratch trains from random weights (needs more epochs).
"""
from __future__ import annotations

import argparse
import io
import json
import os
import shutil
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def download(dataset: str, key: str) -> Path:
    ws, proj, ver = dataset.split("/")
    out = ROOT / "data" / "yolo" / f"{proj}-v{ver}"
    if (out / "data.yaml").exists():
        print("dataset already downloaded:", out)
        return out
    url = f"https://api.roboflow.com/{ws}/{proj}/{ver}/yolov8?api_key={key}"
    with urllib.request.urlopen(url, timeout=60) as r:
        meta = json.loads(r.read())
    link = meta.get("export", {}).get("link")
    if not link:
        raise SystemExit(f"Roboflow did not return an export link: {json.dumps(meta)[:300]}")
    print("downloading", proj, "v" + ver, "…")
    with urllib.request.urlopen(link, timeout=600) as r:
        zipfile.ZipFile(io.BytesIO(r.read())).extractall(out)
    # make paths in data.yaml absolute so ultralytics finds the splits
    y = (out / "data.yaml").read_text().splitlines()
    fixed = []
    for ln in y:
        for split in ("train", "val", "test"):
            if ln.startswith(f"{split}:"):
                sub = "valid" if split == "val" else split
                ln = f"{split}: {out / sub / 'images'}"
        fixed.append(ln)
    (out / "data.yaml").write_text("\n".join(fixed) + "\n")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, help="workspace/project/version from Roboflow Universe")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--init", choices=["coco", "scratch"], default="coco")
    ap.add_argument("--batch", type=int, default=16)
    a = ap.parse_args()
    key = os.environ.get("ROBOFLOW_API_KEY")
    if not key:
        raise SystemExit("set ROBOFLOW_API_KEY first")
    d = download(a.dataset, key)
    from ultralytics import YOLO

    import torch

    dev = "mps" if torch.backends.mps.is_available() else (0 if torch.cuda.is_available() else "cpu")
    model = YOLO("yolov8n.pt" if a.init == "coco" else "yolov8n.yaml")
    res = model.train(data=str(d / "data.yaml"), epochs=a.epochs, imgsz=a.imgsz, batch=a.batch, device=dev,
                      project=str(ROOT / "runs" / "yolo"), name="units", exist_ok=True)
    best = Path(res.save_dir) / "weights" / "best.pt"
    (ROOT / "models").mkdir(exist_ok=True)
    shutil.copy(best, ROOT / "models" / "units.pt")
    print("detector saved to models/units.pt; classes:", list(YOLO(str(best)).names.values()))
    from live.perception import class_to_card

    unmapped = [n for n in YOLO(str(best)).names.values() if class_to_card(n)[0] is None]
    if unmapped:
        print("classes not mapped to sim cards (ignored at play time):", unmapped)


if __name__ == "__main__":
    main()
