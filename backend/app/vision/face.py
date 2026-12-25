"""Face detection (YuNet) and landmark-based facial regions."""
from __future__ import annotations

import threading
from dataclasses import dataclass

import cv2
import numpy as np

from .. import config

_lock = threading.Lock()
_detector = None


@dataclass
class Face:
    box: tuple[int, int, int, int]  # x, y, w, h
    points: np.ndarray  # 5x2: right eye, left eye, nose tip, right mouth corner, left mouth corner
    score: float
    count: int

    @property
    def eye_distance(self) -> float:
        return float(np.linalg.norm(self.points[0] - self.points[1]))

    @property
    def roll(self) -> float:
        d = self.points[1] - self.points[0]
        return float(np.degrees(np.arctan2(d[1], d[0])))

    @property
    def yaw(self) -> float:
        """-1..1, zero when the nose sits midway between the eyes."""
        a, b, n = self.points[0], self.points[1], self.points[2]
        axis = (b - a) / (np.linalg.norm(b - a) + 1e-6)
        return float(np.clip(2 * np.dot(n - (a + b) / 2, axis) / (self.eye_distance + 1e-6), -1, 1))


def detect(rgb: np.ndarray, min_score: float = 0.7, retry_score: float = 0.85) -> Face | None:
    """Largest face. Retries with a border, because tightly cropped faces are often missed."""
    h, w = rgb.shape[:2]
    f = _detect(rgb, min_score)
    if f is None and min(h, w) >= 60:
        for share in (0.25, 0.6):
            b = int(share * max(h, w))
            f = _detect(cv2.copyMakeBorder(rgb, b, b, b, b, cv2.BORDER_CONSTANT, value=(127, 127, 127)), min_score)
            if f is not None and f.score >= retry_score:
                x, y, fw, fh = f.box
                x0, y0, x1, y1 = max(0, x - b), max(0, y - b), min(w, x - b + fw), min(h, y - b + fh)
                f = Face((x0, y0, x1 - x0, y1 - y0), f.points - b, f.score, f.count)
                inside = ((f.points >= 0) & (f.points < (w, h))).all(1).sum()
                if inside >= 4 and x1 > x0 and y1 > y0:
                    return f
            f = None
    return f


def _detect(rgb: np.ndarray, min_score: float) -> Face | None:
    global _detector
    path = config.MODEL_DIR / "face_detection_yunet_2023mar.onnx"
    if not path.exists():
        return None
    h, w = rgb.shape[:2]
    scale = min(1.0, 640 / max(h, w))
    small = cv2.resize(rgb, (max(1, round(w * scale)), max(1, round(h * scale))), interpolation=cv2.INTER_AREA)
    with _lock:
        if _detector is None:
            _detector = cv2.FaceDetectorYN.create(str(path), "", (320, 320), min_score, 0.3, 50)
        _detector.setInputSize((small.shape[1], small.shape[0]))
        _, faces = _detector.detect(cv2.cvtColor(small, cv2.COLOR_RGB2BGR))
    if faces is None:
        return None
    f = max(faces, key=lambda r: r[2] * r[3]) / np.r_[np.full(14, scale), 1.0]
    return Face(tuple(int(v) for v in f[:4]), f[4:14].reshape(5, 2).astype(float), float(f[14]), len(faces))


def crop(rgb: np.ndarray, face: Face, margin: float = 0.35) -> np.ndarray:
    """Square crop around the face, matching the framing of the ACNE04 training images."""
    x, y, w, h = face.box
    side = int(max(w, h) * (1 + margin))
    cx, cy = x + w / 2, y + h / 2 - 0.05 * h
    pad = cv2.copyMakeBorder(rgb, side, side, side, side, cv2.BORDER_REFLECT_101) if min(rgb.shape[:2]) > 1 else rgb
    x0, y0 = int(cx - side / 2) + side, int(cy - side / 2) + side
    return pad[max(0, y0):y0 + side, max(0, x0):x0 + side]


def align(rgb: np.ndarray, face: Face, size: int = 512) -> tuple[np.ndarray, np.ndarray]:
    """Rotate and scale so the eyes are level. Returns the image and the transformed landmarks."""
    a, b = face.points[0], face.points[1]
    centre = (a + b) / 2
    target_eye = 0.36 * size
    # A turned face has a short eye distance, so the vertical eye-to-mouth distance limits the scale.
    vertical = np.linalg.norm((face.points[3] + face.points[4]) / 2 - centre)
    s = min(target_eye / max(face.eye_distance, 1), 0.40 * size / max(vertical, 1))
    m = cv2.getRotationMatrix2D((float(centre[0]), float(centre[1])), face.roll, s)
    m[:, 2] += np.array([0.5 * size, 0.40 * size]) - centre
    out = cv2.warpAffine(rgb, m, (size, size), flags=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT)
    pts = (m[:, :2] @ face.points.T).T + m[:, 2]
    return out, pts


def regions(pts: np.ndarray, size: int = 512) -> dict[str, np.ndarray]:
    """Boolean masks for facial zones on an aligned face."""
    re, le, nose, rm, lm = pts
    eye, mouth = (re + le) / 2, (rm + lm) / 2
    d = max(np.linalg.norm(le - re), 0.5 * np.linalg.norm(mouth - eye))
    v = max(np.linalg.norm(mouth - eye), 1)

    def ellipse(c, ax, ay):
        m = np.zeros((size, size), np.uint8)
        cv2.ellipse(m, (int(c[0]), int(c[1])), (max(2, int(ax)), max(2, int(ay))), 0, 0, 360, 1, -1)
        return m.astype(bool)

    out = {
        "forehead": ellipse(eye - [0, 0.80 * v], 0.62 * d, 0.27 * v),
        "right_cheek": ellipse(re + [-0.10 * d, 0.62 * v], 0.30 * d, 0.27 * v),
        "left_cheek": ellipse(le + [0.10 * d, 0.62 * v], 0.30 * d, 0.27 * v),
        "nose": ellipse((eye * 0.35 + nose * 0.65), 0.17 * d, 0.27 * v),
        "chin": ellipse(mouth + [0, 0.42 * v], 0.34 * d, 0.17 * v),
        "under_eye_right": ellipse(re + [0, 0.24 * v], 0.24 * d, 0.075 * v),
        "under_eye_left": ellipse(le + [0, 0.24 * v], 0.24 * d, 0.075 * v),
    }
    return out


def skin_mask(rgb: np.ndarray) -> np.ndarray:
    """Broad chroma rule that keeps light and dark skin and removes hair, eyes, lips and clothing."""
    ycc = cv2.cvtColor(rgb, cv2.COLOR_RGB2YCrCb).astype(int)
    y, cr, cb = ycc[..., 0], ycc[..., 1], ycc[..., 2]
    m = (y > 35) & (cr > 130) & (cr < 185) & (cb > 75) & (cb < 135)
    return cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)).astype(bool)
