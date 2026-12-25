"""Photo-quality gate: resolution, exposure, focus, face position and angle."""
from __future__ import annotations

import cv2
import numpy as np

from .face import Face


def check(rgb: np.ndarray, face: Face | None) -> dict:
    h, w = rgb.shape[:2]
    if face:
        x, y, fw, fh = face.box
        roi = rgb[max(0, y):y + fh, max(0, x):x + fw]
    else:
        roi = rgb[h // 6:h - h // 6, w // 6:w - w // 6]
    if roi.size == 0:
        roi = rgb
    g = cv2.cvtColor(roi, cv2.COLOR_RGB2GRAY)
    s = 384 / max(g.shape)
    g = cv2.resize(g, None, fx=s, fy=s, interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
    sharp, mean = float(cv2.Laplacian(g, cv2.CV_64F).var()), float(g.mean())
    clipped = float(((g < 8) | (g > 250)).mean())
    # Side-lighting: compares the two halves of the region.
    half = g.shape[1] // 2
    imbalance = abs(float(g[:, :half].mean()) - float(g[:, half:].mean())) / max(mean, 1)
    issues, checks = [], {}

    def add(key, bad, good, message):
        checks[key] = "review" if bad else good
        if bad:
            issues.append(message)

    add("resolution", min(h, w) < 300, "good", "The image is small. Use one of at least 300 pixels on the short side.")
    add("lighting", mean < 55 or mean > 215 or clipped > 0.25, "good", "The light is too dark or too bright. Face a window in daylight.")
    add("evenness", bool(face) and imbalance > 0.45 and abs(face.yaw) < 0.5, "good", "One side of the face is in shadow. Turn towards the light.")
    add("sharpness", sharp < 18, "good", "The photo looks blurred. Hold the camera steady and refocus.")
    if face:
        add("face_size", face.box[2] < 110, "good", "The face is small in the frame. Move closer.")
        add("tilt", abs(face.roll) > 22, "good", "The head is tilted. Keep it upright.")
        checks["face"] = "one face" if face.count == 1 else f"{face.count} faces, largest used"
        checks["view"] = "front" if abs(face.yaw) < 0.35 else "side"
    else:
        checks["face"] = "none found"
    blocking = min(h, w) < 120 or mean < 20 or mean > 245 or float(g.std()) < 4
    score = max(0, 100 - 22 * len(issues))
    return dict(uploaded=True, width=w, height=h, brightness=round(mean, 1), sharpness=round(sharp, 1), score=score, usable=not blocking,
                quality="Not usable" if blocking else "Good" if not issues else "Usable, could be better", checks=checks, issues=issues,
                summary="This photo cannot be analysed. " + " ".join(issues) if blocking else " ".join(issues) or "Light, focus and framing look good.")
