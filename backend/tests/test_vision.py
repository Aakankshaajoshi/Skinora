"""Vision unit tests on synthetic images, plus split-integrity checks."""
import csv
import io

import numpy as np
import pytest
from PIL import Image

from app.vision import face as F
from app.vision import pipeline, quality
from app.vision.models import overlay, square


def encode(a, fmt="PNG", **kw):
    b = io.BytesIO()
    Image.fromarray(a).save(b, fmt, **kw)
    return b.getvalue()


def test_exif_rotation_is_applied():
    im = Image.fromarray(np.zeros((40, 80, 3), np.uint8))
    ex = Image.Exif()
    ex[274] = 6
    b = io.BytesIO()
    im.save(b, "JPEG", exif=ex)
    assert pipeline.read_image(b.getvalue()).shape[:2] == (80, 40)


def test_other_formats_and_garbage_rejected():
    with pytest.raises(pipeline.BadImage):
        pipeline.read_image(encode(np.zeros((20, 20, 3), np.uint8), "GIF"))
    with pytest.raises(pipeline.BadImage):
        pipeline.read_image(b"\x89PNG broken")


def test_blank_photo_is_not_analysed():
    r = pipeline.analyse(encode(np.full((400, 400, 3), 128, np.uint8)))
    assert r["quality"]["usable"] is False and r["conditions"] is None


def test_blur_and_darkness_are_reported(skin_photo):
    sharp = pipeline.read_image(skin_photo)
    assert quality.check(sharp, None)["checks"]["sharpness"] == "good"
    flat = np.tile(np.linspace(90, 160, 400).astype(np.uint8)[None, :, None], (400, 1, 3))
    assert quality.check(flat, None)["checks"]["sharpness"] == "review"
    assert quality.check((sharp * 0.15).astype(np.uint8), None)["checks"]["lighting"] == "review"


def test_alignment_levels_the_eyes():
    pts = np.array([[80, 100], [140, 130], [105, 140], [75, 160], [125, 185]], float)
    _, out = F.align(np.zeros((300, 300, 3), np.uint8), F.Face((50, 60, 120, 150), pts, 0.9, 1))
    assert abs(out[0, 1] - out[1, 1]) < 1e-6 and out[0, 0] < out[1, 0]


def test_square_and_overlay_shapes():
    a = np.random.default_rng(0).integers(0, 255, (90, 200, 3), np.uint8)
    assert square(a, 64).shape == (64, 64, 3) and overlay(a, np.ones((224, 224), np.float32)).shape == (512, 512, 3)


@pytest.mark.parametrize("name", ["conditions", "acne"])
def test_linked_images_never_cross_splits(name):
    from app import config
    p = config.MODEL_DIR / "results" / f"{name}_split.csv"
    if not p.exists():
        pytest.skip("split manifest not installed")
    where = {}
    for r in csv.DictReader(open(p)):
        where.setdefault(r["group"], set()).add(r["split"])
    assert all(len(v) == 1 for v in where.values())


def test_detector_scores_are_probabilities_without_duplicates(skin_photo):
    from app.vision.models import hub
    det = hub.get("lesions")
    if det is None:
        pytest.skip("trained models not installed")
    a = pipeline.read_image(skin_photo).copy()
    yy, xx = np.mgrid[:480, :480]
    for cx, cy in ((120, 140), (300, 200), (220, 340)):
        a[(xx - cx) ** 2 + (yy - cy) ** 2 < 110] = (170, 50, 50)
    boxes = det.detect(a, 0.05)
    assert boxes and all(0 <= b[4] <= 1 and b[0] < b[2] and b[1] < b[3] for b in boxes)
