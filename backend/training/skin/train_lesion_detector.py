"""Train the YOLO26-nano acne-lesion detector (one class: lesion).

    python -m training.skin.train_lesion_detector prepare --src DIR --registry CSV --out DIR
    python -m training.skin.train_lesion_detector train --data DIR/data.yaml --weights yolo26n.pt --out DIR
    python -m training.skin.train_lesion_detector tune --data DIR/data.yaml    # after install_models

``prepare`` re-splits the source set, because the same photograph can appear in several exported versions.
Versions of one photograph are linked by original file name and perceptual hash and stay in one split.
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
import random
import re
from pathlib import Path

import numpy as np
from PIL import Image

from app import config


def prepare(a):
    base = {}
    if a.registry:
        for r in csv.DictReader(open(a.registry)):
            base[r["image_id"]] = re.split(r"[._](?:jpe?g|png)|\.rf\.", Path(r["image_path"]).name)[0]
    imgs = sorted(p for p in a.src.rglob("*.jpg"))
    hashes = []
    for p in imgs:
        g = np.asarray(Image.open(p).convert("L").resize((9, 8), Image.Resampling.LANCZOS), dtype=int)
        hashes.append((g[:, 1:] > g[:, :-1]).ravel().astype(int))
    h = np.array(hashes)
    d = h @ (1 - h).T + (1 - h) @ h.T
    parent = list(range(len(imgs)))

    def find(i):
        while parent[i] != i:
            i = parent[i]
        return i

    names = [base.get(p.stem, p.stem) for p in imgs]
    for i in range(len(imgs)):
        for j in range(i + 1, len(imgs)):
            if d[i, j] <= 5 or names[i] == names[j]:
                parent[find(i)] = find(j)
    groups = collections.defaultdict(list)
    for i in range(len(imgs)):
        groups[find(i)].append(i)
    order = list(groups.values())
    random.Random(42).shuffle(order)
    count = collections.Counter()
    for g in order:
        s = "test" if count["test"] < 0.15 * len(imgs) else "val" if count["val"] < 0.12 * len(imgs) else "train"
        count[s] += len(g)
        for i in g:
            (a.out / "images" / s).mkdir(parents=True, exist_ok=True)
            (a.out / "labels" / s).mkdir(parents=True, exist_ok=True)
            Image.open(imgs[i]).convert("RGB").save(a.out / "images" / s / imgs[i].name, quality=92)
            lab = Path(str(imgs[i]).replace("/images/", "/labels/")).with_suffix(".txt")
            (a.out / "labels" / s / lab.name).write_text(lab.read_text() if lab.exists() else "")
    (a.out / "data.yaml").write_text(f"path: {a.out.resolve()}\ntrain: images/train\nval: images/val\ntest: images/test\nnames:\n  0: lesion\n")
    print(dict(images=len(imgs), groups=len(groups), split=dict(count)))


def train(a):
    from ultralytics import YOLO

    model = YOLO(str(a.weights))
    model.train(data=str(a.data), epochs=a.epochs, imgsz=a.size, batch=a.batch, project=str(a.out), name="lesion_yolo26n", exist_ok=True,
                device=a.device, seed=42, workers=0, freeze=a.freeze, optimizer="AdamW", lr0=0.0015, close_mosaic=4, plots=False, patience=15, cache=True, amp=False)
    best = YOLO(str(a.out / "lesion_yolo26n" / "weights" / "best.pt"))
    r = best.val(data=str(a.data), split="test", imgsz=a.size, device=a.device, plots=False, workers=0)
    out = dict(model="YOLO26n", image_size=a.size, precision=float(r.box.mp), recall=float(r.box.mr), map50=float(r.box.map50), map50_95=float(r.box.map))
    (a.out / "lesion_results.json").write_text(json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in out.items()}, indent=2))
    print(out)


def tune(a):
    """Choose the counting threshold on validation photos with the detector class the app uses."""
    from app.vision.models import LesionDetector

    det = LesionDetector()

    def run(split):
        out = []
        for p in sorted((a.data.parent / "images" / split).glob("*.jpg")):
            lab = p.parents[2] / "labels" / split / (p.stem + ".txt")
            true = sum(1 for line in lab.read_text().splitlines() if line.strip())
            out.append((true, np.array([b[4] for b in det.detect(np.asarray(Image.open(p).convert("RGB")), 0.05)])))
        return out

    def mae(d, c):
        return float(np.mean([abs((p >= c).sum() - y) for y, p in d]))

    val, test = run("val"), run("test")
    cut = round(float(min(np.arange(0.08, 0.6, 0.01), key=lambda c: mae(val, c))), 2)
    true, found = np.array([y for y, _ in test]), np.array([(p >= cut).sum() for _, p in test])
    from scipy.stats import spearmanr

    f = config.MODEL_DIR / "results" / "lesion_results.json"
    r = json.loads(f.read_text())
    r.update(confidence=cut, count_mae=round(mae(test, cut), 2), mean_true_count=round(float(true.mean()), 1), mean_found=round(float(found.mean()), 1),
             count_correlation=round(float(spearmanr(true, found).statistic), 3), test_photos=len(test))
    f.write_text(json.dumps(r, indent=2))
    (config.MODEL_DIR / "lesion_yolo26n.json").write_text(json.dumps(dict(image_size=r["image_size"], confidence=cut)))
    print(r)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--src", type=Path, required=True)
    p.add_argument("--registry", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.set_defaults(fn=prepare)
    t = sub.add_parser("train")
    t.add_argument("--data", type=Path, required=True)
    t.add_argument("--weights", type=Path, required=True)
    t.add_argument("--out", type=Path, required=True)
    t.add_argument("--epochs", type=int, default=30)
    t.add_argument("--size", type=int, default=640)
    t.add_argument("--batch", type=int, default=8)
    t.add_argument("--freeze", type=int, default=0)
    t.add_argument("--device", default="cpu")
    t.set_defaults(fn=train)
    u = sub.add_parser("tune")
    u.add_argument("--data", type=Path, required=True)
    u.set_defaults(fn=tune)
    args = ap.parse_args()
    args.fn(args)
