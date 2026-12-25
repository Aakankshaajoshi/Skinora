"""Full photo analysis: quality gate, face, conditions, acne severity, lesions, attributes, explanations."""
from __future__ import annotations

import io
import time

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from .. import config
from . import attributes, face as F, quality
from .models import SEVERITY_COUNTS, draw_lesions, hub, overlay, jpeg_data_url

Image.MAX_IMAGE_PIXELS = config.MAX_IMAGE_PIXELS


class BadImage(ValueError):
    pass


def read_image(data: bytes, max_side: int = 1600) -> np.ndarray:
    try:
        with Image.open(io.BytesIO(data)) as im:
            if im.format not in ("JPEG", "MPO", "PNG", "WEBP") or im.width * im.height > config.MAX_IMAGE_PIXELS:
                raise BadImage("Use a JPG, PNG or WEBP photo under 40 megapixels.")
            im = ImageOps.exif_transpose(im).convert("RGB")
            im.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
            return np.array(im)
    except (UnidentifiedImageError, OSError, SyntaxError, Image.DecompressionBombError) as e:
        raise BadImage("This file is not a readable image.") from e


def analyse(data: bytes, explain: bool = True) -> dict:
    t0 = time.perf_counter()
    rgb = read_image(data)
    face = F.detect(rgb)
    q = quality.check(rgb, face)
    out = dict(quality=q, face_found=face is not None, conditions=None, acne=None, lesions=None, attributes=[], images={}, notes=[])
    if not q["usable"]:
        out["notes"].append("The photo did not pass the quality check, so the AI models were not run.")
        return out
    view = F.crop(rgb, face) if face else rgb

    ens = hub.get("conditions")
    if ens:
        r = ens.predict(view)
        p, cfg = r["probs"], ens.cfg
        order = np.argsort(-p)
        top = [dict(id=ens.classes[i], name=cfg["display"][ens.classes[i]], probability=round(float(p[i]), 4), triage=cfg["triage"][ens.classes[i]]) for i in order[:3]]
        pri = float(sum(p[i] for i, c in enumerate(ens.classes) if cfg["triage"][c] == "priority"))
        votes = {b: ens.classes[int(v.argmax())] for b, v in r["each"].items()}
        out["conditions"] = dict(available=True, confident=bool(p[order[0]] >= cfg["threshold"]), threshold=cfg["threshold"], top=top,
                                 priority_score=round(pri, 4), priority_flag=pri >= cfg["priority_cutoff"],
                                 agreement=sum(v == top[0]["id"] for v in votes.values()), models=len(votes),
                                 votes={b: cfg["display"][v] for b, v in votes.items()}, detail=r["detail"])
        if explain:
            out["images"]["condition_heatmap"] = jpeg_data_url(overlay(view, ens.heatmap(view, int(order[0]))))
    else:
        out["notes"].append("The skin-condition model is not installed.")

    det = hub.get("lesions")
    if det:
        boxes = det.detect(view)
        out["lesions"] = dict(available=True, count=len(boxes), mean_confidence=round(float(np.mean([b[4] for b in boxes])), 3) if boxes else None)
        if boxes:
            out["images"]["lesions"] = jpeg_data_url(draw_lesions(view, boxes))

    if face:
        ens = hub.get("acne")
        c = out["conditions"]
        if c and c["confident"] and c["top"][0]["id"] != "acne":
            out["notes"].append(f"Acne was not graded, because the photo matched {c['top'][0]['name']} instead.")
        elif ens:
            r = ens.predict(view)
            p = r["probs"]
            i = int(p.argmax())
            out["acne"] = dict(available=True, grade=ens.classes[i], confidence=round(float(p[i]), 4), confident=bool(p[i] >= ens.cfg["threshold"]),
                               score=round(float((p * np.arange(len(p))).sum()), 3), typical_count=SEVERITY_COUNTS[ens.classes[i]],
                               probabilities={c: round(float(v), 4) for c, v in zip(ens.classes, p)},
                               votes={b: ens.classes[int(v.argmax())] for b, v in r["each"].items()}, detail=r["detail"])
            if explain:
                out["images"]["acne_heatmap"] = jpeg_data_url(overlay(view, ens.heatmap(view, i)))
        else:
            out["notes"].append("The acne-severity model is not installed.")
        out["attributes"] = attributes.analyse(rgb, face)
        if not out["attributes"]:
            out["notes"].append("Too little clear skin was visible for the skin measurements.")
    else:
        out["notes"].append("No face was found, so acne severity and facial measurements were skipped.")
    out["seconds"] = round(time.perf_counter() - t0, 1)
    out["images"]["view"] = jpeg_data_url(view if max(view.shape[:2]) <= 640 else np.array(Image.fromarray(view).resize((640, round(640 * view.shape[0] / view.shape[1])))))
    return out
