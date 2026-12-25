"""Deletion test for the heatmaps: hide the brightest fifth of each heatmap and compare with hiding a random fifth.

    python -m training.skin.heatmap_check --data DIR --out FILE
"""
import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np

from app.vision.models import hub


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n", type=int, default=100)
    a = ap.parse_args()
    ens, rng = hub.get("conditions"), np.random.default_rng(1)
    images = np.load(a.data / "conditions.npy", mmap_mode="r")
    rows = [r for r in csv.DictReader(open(a.data / "conditions.csv")) if r["split"] == "test"]
    cam_drop, rand_drop = [], []
    for i in rng.permutation(len(rows))[:a.n]:
        im = np.array(images[int(rows[i]["index"])])
        p = ens.predict(im)["probs"]
        t = int(p.argmax())
        cam = cv2.resize(ens.heatmap(im, t), im.shape[1::-1])
        noise = cv2.GaussianBlur(rng.random(im.shape[:2]).astype(np.float32), (0, 0), 24)
        grey = np.full_like(im, im.reshape(-1, 3).mean(0).astype(np.uint8))
        for m, store in ((cam, cam_drop), (noise, rand_drop)):
            hide = m >= np.quantile(m, 0.8)
            store.append(float(p[t] - ens.predict(np.where(hide[..., None], grey, im))["probs"][t]))
    r = dict(photos=len(cam_drop), drop_heatmap=round(float(np.mean(cam_drop)), 3), drop_random=round(float(np.mean(rand_drop)), 3),
             heatmap_larger=round(float(np.mean(np.array(cam_drop) > np.array(rand_drop))), 3))
    a.out.write_text(json.dumps(r, indent=2))
    print(r)


if __name__ == "__main__":
    main()
