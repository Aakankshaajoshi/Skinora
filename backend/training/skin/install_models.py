"""Copy trained files into ``models/skin`` and build the attribute reference.

    python -m training.skin.install_models --runs DIR --data DIR --faces DIR
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from app import config


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=Path, required=True)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--faces", type=Path, required=True, help="ACNE04 image folder")
    a = ap.parse_args()
    out, res = config.MODEL_DIR, config.MODEL_DIR / "results"
    res.mkdir(parents=True, exist_ok=True)
    for f in a.runs.glob("*.pt"):
        shutil.copy(f, out)
    for t in ("conditions", "acne"):
        shutil.copy(a.runs / f"{t}_ensemble.json", out)
        for n in (f"{t}_results.json", f"{t}_test_predictions.csv"):
            shutil.copy(a.runs / n, res)
        for f in a.runs.glob(f"{t}_*_history.json"):
            shutil.copy(f, res)
        shutil.copy(a.data / f"{t}.csv", res / f"{t}_split.csv")
    best = a.runs / "lesion_yolo26n" / "weights" / "best.pt"
    from ultralytics import YOLO

    size = json.loads((a.runs / "lesion_results.json").read_text())["image_size"]
    onnx = YOLO(str(best)).export(format="onnx", imgsz=size, opset=17, simplify=False)
    shutil.copy(onnx, out / "lesion_yolo26n.onnx")
    conf = json.loads((a.runs / "lesion_results.json").read_text()).get("confidence", 0.25)
    (out / "lesion_yolo26n.json").write_text(json.dumps(dict(image_size=size, confidence=conf)))
    shutil.copy(a.runs / "lesion_results.json", res)

    # Attribute reference: percentiles over ACNE04 faces.
    from app.vision import attributes, face as F

    level = {r["file"]: r["label"] for r in csv.DictReader(open(a.data / "acne.csv"))}
    grades = ["mild", "moderate", "severe", "very_severe"]
    rows, y = [], []
    for p in sorted(a.faces.rglob("*.jpg")):
        rgb = np.asarray(ImageOps.exif_transpose(Image.open(p)).convert("RGB"))
        f = F.detect(rgb)
        m = attributes.measure(rgb, f) if f else None
        if m:
            rows.append(m)
            y.append(grades.index(level[p.name]))
    from scipy.stats import spearmanr

    ref = dict(source="ACNE04 clinic photographs", photos=len(rows), percentiles={k: np.percentile([r[k] for r in rows], range(0, 101, 5)).round(4).tolist() for k in rows[0]},
               correlation_with_acne_grade={k: round(float(spearmanr([r[k] for r in rows], y).statistic), 3) for k in rows[0]})
    (out / "attribute_reference.json").write_text(json.dumps(ref, indent=1))
    print(len(rows), ref["correlation_with_acne_grade"])


if __name__ == "__main__":
    main()
