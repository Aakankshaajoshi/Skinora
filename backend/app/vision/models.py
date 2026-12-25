"""Loads the trained models and runs calibrated ensemble inference with Grad-CAM."""
from __future__ import annotations

import base64
import json
import logging
import threading
import time

import cv2
import numpy as np

from .. import config

log = logging.getLogger("skinora.models")
NORM = {"efficientnetv2_s": ([0.5] * 3, [0.5] * 3)}
DEFAULT_NORM = ([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
SEVERITY_COUNTS = {"mild": "5 or fewer", "moderate": "6 to 20", "severe": "21 to 50", "very_severe": "more than 50"}


def square(rgb: np.ndarray, size: int) -> np.ndarray:
    """Centre crop to a square and resize, as in training."""
    h, w = rgb.shape[:2]
    m = min(h, w)
    y, x = (h - m) // 2, (w - m) // 2
    return cv2.resize(rgb[y:y + m, x:x + m], (size, size), interpolation=cv2.INTER_AREA if m > size else cv2.INTER_CUBIC)


class Ensemble:
    def __init__(self, task: str):
        import torch

        from .backbones import build

        self.cfg = json.loads((config.MODEL_DIR / f"{task}_ensemble.json").read_text())
        self.task, self.classes, self.models, self.sizes = task, self.cfg["classes"], {}, {}
        for b in self.cfg["backbones"]:
            ck = torch.load(config.MODEL_DIR / f"{task}_{b}.pt", map_location="cpu", weights_only=True)
            m = build(b, len(self.classes))
            m.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in ck["state_dict"].items()})
            m.eval()
            for p in m.parameters():
                p.requires_grad_(False)
            self.models[b], self.sizes[b] = m, ck["size"]

    def _tensor(self, rgb, b):
        import torch

        mean, std = NORM.get(b, DEFAULT_NORM)
        a = (square(rgb, self.sizes[b]).astype(np.float32) / 255 - mean) / np.array(std)
        return torch.from_numpy(a.astype(np.float32)).permute(2, 0, 1)[None]

    def predict(self, rgb: np.ndarray) -> dict:
        import torch

        from .backbones import SPECS

        total, each, detail = 0, {}, []
        with torch.inference_mode():
            for b, m in self.models.items():
                t0 = time.perf_counter()
                x = self._tensor(rgb, b)
                z = m(torch.cat([x, x.flip(3)])).mean(0)
                p = torch.softmax(z / self.cfg["temperatures"][b], 0)
                each[b] = p.numpy()
                names, order = self.cfg.get("display", {}), np.argsort(-each[b])[:3]
                detail.append(dict(model=SPECS[b]["title"], weight=self.cfg["weights"][b], size=self.sizes[b], ms=round((time.perf_counter() - t0) * 1000),
                                   top=[dict(id=self.classes[i], name=names.get(self.classes[i], self.classes[i].replace("_", " ").capitalize()), probability=round(float(each[b][i]), 4)) for i in order]))
                total = total + self.cfg["weights"][b] * p
            total = torch.softmax(torch.log(total + 1e-9) / self.cfg["ensemble_temperature"], 0).numpy()
        return dict(probs=total, each=each, detail=detail)

    def heatmap(self, rgb: np.ndarray, target: int) -> np.ndarray:
        """Grad-CAM (Selvaraju et al., 2017), averaged over the CNN members. Values 0..1 on the square crop.

        TinyViT is left out: its class-activation maps show corner artefacts unrelated to the skin."""
        import torch

        from .backbones import SPECS

        out = np.zeros((224, 224), np.float32)
        for b, m in self.models.items():
            if not SPECS[b]["cam"]:
                continue
            store = {}
            hook = m.get_submodule(SPECS[b]["cam"]).register_forward_hook(lambda _m, _i, o: store.__setitem__("a", o))
            try:
                with torch.enable_grad():
                    x = self._tensor(rgb, b).requires_grad_(True)
                    score = m(x)[0, target]
                    g = torch.autograd.grad(score, store["a"])[0]
                cam = torch.relu((g.mean((2, 3), keepdim=True) * store["a"]).sum(1))[0].detach().numpy()
            finally:
                hook.remove()
            if cam.max() > 0:
                out += self.cfg["weights"][b] * cv2.resize(cam / cam.max(), (224, 224), interpolation=cv2.INTER_CUBIC)
        out = np.clip(out, 0, None)
        return out / out.max() if out.max() > 0 else out


class LesionDetector:
    """YOLO26n exported to ONNX. Raw output is (cx, cy, w, h, score) per anchor, so overlaps are removed here."""

    def __init__(self):
        import onnxruntime as ort

        self.meta = json.loads((config.MODEL_DIR / "lesion_yolo26n.json").read_text())
        so = ort.SessionOptions()
        so.log_severity_level = 3
        self.sess = ort.InferenceSession(str(config.MODEL_DIR / "lesion_yolo26n.onnx"), so, providers=["CPUExecutionProvider"])

    def detect(self, rgb: np.ndarray, confidence: float | None = None) -> list[tuple[float, float, float, float, float]]:
        n = self.meta["image_size"]
        h, w = rgb.shape[:2]
        s = n / max(h, w)
        nh, nw = round(h * s), round(w * s)
        canvas = np.full((n, n, 3), 114, np.uint8)
        top, left = (n - nh) // 2, (n - nw) // 2
        canvas[top:top + nh, left:left + nw] = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
        x = (canvas.astype(np.float32) / 255).transpose(2, 0, 1)[None]
        r = self.sess.run(None, {self.sess.get_inputs()[0].name: x})[0][0].T
        cut = self.meta["confidence"] if confidence is None else confidence
        r = r[r[:, 4] >= cut]
        boxes = np.c_[r[:, 0] - r[:, 2] / 2, r[:, 1] - r[:, 3] / 2, r[:, 2:4]]
        keep = np.array(cv2.dnn.NMSBoxes(boxes.tolist(), r[:, 4].tolist(), cut, 0.5)).ravel() if len(r) else []
        out = []
        for x1, y1, bw, bh, c in np.c_[boxes, r[:, 4]][keep] if len(keep) else []:
            x2, y2 = x1 + bw, y1 + bh
            x1, x2, y1, y2 = (x1 - left) / nw, (x2 - left) / nw, (y1 - top) / nh, (y2 - top) / nh
            out.append(tuple(float(np.clip(v, 0, 1)) for v in (x1, y1, x2, y2)) + (float(c),))
        return out


class Hub:
    """Lazy, thread-safe holder. A part that cannot be loaded is reported as unavailable and nothing is invented."""

    def __init__(self):
        self._lock = threading.RLock()
        self._parts: dict[str, object] = {}
        self.errors: dict[str, str] = {}

    def get(self, name: str):
        with self._lock:
            if name not in self._parts:
                try:
                    self._parts[name] = LesionDetector() if name == "lesions" else Ensemble(name)
                    self.errors.pop(name, None)
                except Exception as e:  # missing files or packages must not take the app down
                    log.warning("Model '%s' unavailable: %s", name, e)
                    self.errors[name] = type(e).__name__
                    self._parts[name] = None
            return self._parts[name]

    def status(self) -> dict:
        out = {}
        for n, title in (("conditions", "Skin-condition ensemble"), ("acne", "Acne-severity ensemble"), ("lesions", "Lesion detector (YOLO26n)")):
            files = [config.MODEL_DIR / f"{n}_ensemble.json"] if n != "lesions" else [config.MODEL_DIR / "lesion_yolo26n.onnx"]
            if n != "lesions" and files[0].exists():
                files += [config.MODEL_DIR / f"{n}_{b}.pt" for b in json.loads(files[0].read_text())["backbones"]]
            ok = all(f.exists() for f in files) and self._parts.get(n, 1) is not None
            out[n] = dict(title=title, available=ok)
        return out


hub = Hub()


def jpeg_data_url(rgb: np.ndarray, quality: int = 85) -> str:
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, quality])
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode()


def overlay(rgb: np.ndarray, cam: np.ndarray, size: int = 512) -> np.ndarray:
    base = square(rgb, size)
    c = cv2.resize(cam, (size, size), interpolation=cv2.INTER_CUBIC).clip(0, 1)
    colour = cv2.cvtColor(cv2.applyColorMap((c * 255).astype(np.uint8), cv2.COLORMAP_INFERNO), cv2.COLOR_BGR2RGB)
    a = (0.6 * c)[..., None]
    return (base * (1 - a) + colour * a).astype(np.uint8)


def draw_lesions(rgb: np.ndarray, boxes, size: int = 512) -> np.ndarray:
    h, w = rgb.shape[:2]
    s = size / max(h, w)
    im = cv2.resize(rgb, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
    for x1, y1, x2, y2, _ in boxes:
        cv2.rectangle(im, (int(x1 * im.shape[1]), int(y1 * im.shape[0])), (int(x2 * im.shape[1]), int(y2 * im.shape[0])), (120, 235, 140), 2, cv2.LINE_AA)
    return im
