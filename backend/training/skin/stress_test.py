"""Stress tests on images the condition model was not built for, and on degraded photos.

    python -m training.skin.stress_test --faces DIR --healthy DIR --data DIR --out FILE
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np

from app.vision import face as F
from app.vision.models import hub
from app.vision.pipeline import BadImage, read_image


def outcomes(paths, use_face):
    ens = hub.get("conditions")
    named, flagged, acne, n, faces = 0, 0, 0, 0, 0
    pri = [i for i, c in enumerate(ens.classes) if ens.cfg["triage"][c] == "priority"]
    for p in paths:
        try:
            rgb = read_image(p.read_bytes())
        except BadImage:
            continue
        f = F.detect(rgb) if use_face else None
        faces += f is not None
        q = ens.predict(F.crop(rgb, f) if f else rgb)["probs"]
        n += 1
        named += q.max() >= ens.cfg["threshold"]
        acne += ens.classes[int(q.argmax())] == "acne"
        flagged += q[pri].sum() >= ens.cfg["priority_cutoff"]
    return dict(photos=n, faces_found=faces, named_match=round(named / n, 4), acne_ranked_first=round(acne / n, 4), referral_flag=round(flagged / n, 4))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--faces", type=Path, required=True, help="ACNE04 folder with stage_1..stage_4")
    ap.add_argument("--healthy", type=Path, required=True)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n", type=int, default=120)
    a = ap.parse_args()
    rng = np.random.default_rng(0)

    def some(ps):
        ps = sorted(ps)
        return [ps[i] for i in rng.permutation(len(ps))[:a.n]]

    r = dict(mild_acne_faces=outcomes(some(a.faces.rglob("stage_1/*.jpg")), True),
             severe_acne_faces=outcomes(some([*a.faces.rglob("stage_3/*.jpg"), *a.faces.rglob("stage_4/*.jpg")]), True),
             healthy_hands=outcomes(some(p for p in a.healthy.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png")), True))
    ens = hub.get("conditions")
    images = np.load(a.data / "conditions.npy", mmap_mode="r")
    rows = [x for x in csv.DictReader(open(a.data / "conditions.csv")) if x["split"] == "test"]
    rows = [rows[i] for i in rng.permutation(len(rows))[:a.n * 2]]

    def jpeg(x):
        return cv2.imdecode(cv2.imencode(".jpg", x, [cv2.IMWRITE_JPEG_QUALITY, 15])[1], 1)

    ops = {"clean": lambda x: x, "dark": lambda x: (x * 0.45).astype(np.uint8), "blur": lambda x: cv2.GaussianBlur(x, (0, 0), 3.0),
           "warm light": lambda x: np.clip(x * np.array([1.2, 1.0, 0.72]), 0, 255).astype(np.uint8), "heavy compression": jpeg}
    r["degraded_accuracy"] = {k: round(float(np.mean([ens.classes[int(ens.predict(op(np.array(images[int(x["index"])])))["probs"].argmax())] == x["label"] for x in rows])), 4) for k, op in ops.items()}
    r["degraded_photos"] = len(rows)
    a.out.write_text(json.dumps(r, indent=2))
    print(json.dumps(r, indent=2))


if __name__ == "__main__":
    main()
