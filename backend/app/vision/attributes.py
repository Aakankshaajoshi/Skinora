"""Interpretable facial-skin measurements from classical image analysis.

These are measurements, not trained predictions, because no labelled set for them was available to this project.
Rottenkolber et al. (Scientific Reports 2026, 16:24546) label selfies for several of the same attributes and
are the natural next step towards trained models. Each raw value is reported as a percentile against a reference
set of clinic photographs (``attribute_reference.json``). Percentiles are meant for following one person
over time under similar light, not for diagnosis.
"""
from __future__ import annotations

import json
from functools import lru_cache

import cv2
import numpy as np

from .. import config
from . import face as F

INFO = {
    "redness": ("Redness", "Red tone in the cheeks, nose and chin relative to the rest of the face"),
    "pigmentation": ("Dark spots", "Share of skin covered by spots darker than their surroundings"),
    "tone_unevenness": ("Uneven tone", "How much brightness varies between patches of skin"),
    "texture": ("Texture", "Fine surface roughness on the cheeks and forehead"),
    "shine": ("Shine", "Share of skin with bright, colourless reflection"),
    "pores": ("Visible pores", "Density of tiny dark points on the nose and inner cheeks"),
    "lines": ("Lines", "Strength of fine horizontal and slanted creases on the forehead and under the eyes"),
    "under_eye": ("Under-eye shadow", "Brightness step between the under-eye area and the cheek; swelling and dark circles both raise it"),
}


def _blackhat(l: np.ndarray, k: int) -> np.ndarray:
    return cv2.morphologyEx(l, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))


def measure(rgb: np.ndarray, face: F.Face) -> dict[str, float]:
    img, pts = F.align(rgb, face)
    reg = F.regions(pts)
    skin = F.skin_mask(img)
    lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB).astype(np.float32)
    l, a = lab[..., 0] * (100 / 255), lab[..., 1] - 128
    l8 = lab[..., 0].astype(np.uint8)
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    shine = (hsv[..., 2] > 225) & (hsv[..., 1] < 70)
    zone = {k: m & skin & ~shine for k, m in reg.items()}
    face_all = np.any([zone[k] for k in ("forehead", "right_cheek", "left_cheek", "nose", "chin")], axis=0)
    # A turned face hides one side. Keep the cheek with more visible skin.
    cheeks = [zone["right_cheek"], zone["left_cheek"]]
    area = [c.sum() for c in cheeks]
    if min(area) < 0.4 * max(area):
        cheeks = [cheeks[int(np.argmax(area))]]
    cheek = np.any(cheeks, axis=0)
    if face_all.sum() < 4000 or cheek.sum() < 800:
        return {}
    scale = max(float(np.median(l[face_all])), 15) / 60  # contrast normalisation for darker or dimmer photographs
    out = {}
    central = cheek | zone["nose"] | zone["chin"]
    out["redness"] = float(np.percentile(a[central], 85) - np.percentile(a[face_all], 25))
    smooth = cv2.bilateralFilter(l8, 7, 25, 5)
    bh = _blackhat(smooth, 17).astype(np.float32) * (100 / 255) / scale
    inner = cv2.erode(face_all.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
    out["pigmentation"] = float((bh[inner] > 5).mean() * 100) if inner.sum() else 0.0
    low = cv2.GaussianBlur(l, (0, 0), 7)
    trend = cv2.GaussianBlur(l, (0, 0), 38)
    out["tone_unevenness"] = float(np.std((low - trend)[face_all]) / scale)
    high = l - cv2.GaussianBlur(l, (0, 0), 2.0)
    out["texture"] = float(np.std(high[cheek | zone["forehead"]]) / scale)
    raw = np.any([reg[k] for k in ("forehead", "right_cheek", "left_cheek", "nose", "chin")], axis=0) & (skin | shine)
    out["shine"] = float(shine[raw].mean() * 100)
    pz = zone["nose"] | cheek
    fine = _blackhat(l8, 5).astype(np.float32) * (100 / 255) / scale
    n, _, stats, _ = cv2.connectedComponentsWithStats(((fine > 2.5) & pz).astype(np.uint8), connectivity=8)
    size = stats[1:, cv2.CC_STAT_AREA] if n > 1 else np.array([])
    out["pores"] = float(((size >= 2) & (size <= 25)).sum() / pz.sum() * 1e4)
    lz = zone["forehead"] | zone["under_eye_right"] | zone["under_eye_left"]
    g = l.astype(np.float32)
    ridge = np.max([cv2.filter2D(g, -1, cv2.getGaborKernel((21, 21), 3.0, np.pi / 2 + t, 9.0, 0.35, 0) - cv2.getGaborKernel((21, 21), 3.0, np.pi / 2 + t, 9.0, 0.35, 0).mean())
                    for t in (-0.35, 0, 0.35)], axis=0)
    out["lines"] = float(np.percentile(np.abs(ridge[lz]), 80) / 10 / scale) if lz.sum() > 400 else 0.0
    steps = [np.median(l[c]) - np.median(l[u]) for c, u in ((zone["right_cheek"], zone["under_eye_right"]), (zone["left_cheek"], zone["under_eye_left"])) if c.sum() > 400 and u.sum() > 150]
    out["under_eye"] = float(max(steps) / scale) if steps else 0.0
    return {k: round(v, 4) for k, v in out.items()}


@lru_cache(maxsize=1)
def reference() -> dict | None:
    p = config.MODEL_DIR / "attribute_reference.json"
    return json.loads(p.read_text()) if p.exists() else None


def analyse(rgb: np.ndarray, face: F.Face) -> list[dict]:
    raw, ref = measure(rgb, face), reference()
    if not raw or not ref:
        return []
    out = []
    for k, v in raw.items():
        q = np.array(ref["percentiles"][k])
        pct = int(round(float(np.interp(v, q, np.linspace(0, 100, len(q))))))
        out.append(dict(key=k, name=INFO[k][0], description=INFO[k][1], percentile=pct, raw=v,
                        level="low" if pct < 34 else "medium" if pct < 67 else "high"))
    return out
