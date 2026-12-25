"""Guidance rules. These protect the safety behaviour, so change them only on purpose."""
import pytest

from app.knowledge.conditions import CONDITIONS, RED_FLAGS
from app.services.recommend import build
from training.skin.taxonomy import CLASS_IDS, PRIORITY_CLASSES, label_from_filename

BASE = dict(skin_type="Normal", age_range="26–35", concerns=[], sensitivity="Rarely", concern_score=2, red_flags=[], pregnant=False)


def photo(cid="acne", triage="routine", confident=True, flag=False, grade=None):
    return dict(conditions=dict(top=[dict(id=cid, name=cid, probability=0.9, triage=triage)], confident=confident, priority_flag=flag),
                acne=dict(grade=grade, confident=True) if grade else None)


def text(plan):
    return " ".join(plan["routine"]["morning"] + plan["routine"]["evening"]).lower()


@pytest.mark.parametrize("flag,level", [(k, v[1]) for k, v in RED_FLAGS.items()])
def test_warning_signs_override_a_harmless_photo(flag, level):
    assert build({**BASE, "red_flags": [flag]}, photo("benign_growth"))["triage"]["level"] == level


def test_most_serious_warning_wins():
    assert build({**BASE, "red_flags": ["changing_mark", "breathing_swelling"]}, None)["triage"]["level"] == "emergency"


def test_priority_flag_refers_even_without_a_confident_match():
    p = build(BASE, photo("benign_growth", confident=False, flag=True))
    assert p["triage"]["level"] == "priority" and p["condition_info"] is None


def test_severe_acne_gets_a_clinic_visit_and_no_active():
    p = build({**BASE, "concerns": ["Acne & blemishes"]}, photo(grade="severe"))
    assert p["triage"]["level"] == "clinic" and "benzoyl" not in text(p)


def test_unsure_but_probably_severe_acne_is_still_referred():
    ph = photo()
    ph["acne"] = dict(grade="severe", confident=False, probabilities=dict(mild=0.0, moderate=0.35, severe=0.4, very_severe=0.25))
    assert build({**BASE, "concerns": ["Acne & blemishes"]}, ph)["triage"]["level"] == "clinic"
    ph["acne"]["probabilities"] = dict(mild=0.2, moderate=0.45, severe=0.3, very_severe=0.05)
    assert build(BASE, ph)["triage"]["level"] == "routine"


def test_pregnancy_never_gets_a_retinoid():
    p = build({**BASE, "concerns": ["Acne & blemishes"], "pregnant": True}, None)
    assert "adapalene" not in text(p) and "Do not use retinoids" in p["recommendations"][0]["reason"]


def test_sensitive_skin_gets_no_active():
    p = build({**BASE, "skin_type": "Sensitive", "concerns": ["Acne & blemishes"]}, None)
    assert "one active only" not in text(p)


def test_every_class_has_content():
    assert set(CLASS_IDS) == set(CONDITIONS) and all(all(v[k] for k in ("about", "care", "ask", "avoid", "ayurveda")) for v in CONDITIONS.values())
    for c in PRIORITY_CLASSES:
        assert "Do not use home treatment" in CONDITIONS[c]["ayurveda"]


@pytest.mark.parametrize("name,label", [("acne-cystic-12.jpg", "acne"), ("07RosaceaK1.jpg", "rosacea"), ("tinea-face-3.jpg", "tinea"), ("lentigo-maligna-4.jpg", "melanoma"),
                                        ("lentigo-adults-4.jpg", "hyperpigmentation"), ("rosacea-steroid-2.jpg", None), ("psoriasis-histology-1.jpg", None), ("herpes-zoster-1.jpg", None)])
def test_labels_from_file_names(name, label):
    assert label_from_filename(name) == label
