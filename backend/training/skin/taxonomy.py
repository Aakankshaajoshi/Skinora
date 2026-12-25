"""Label taxonomy for the skin-condition classifier.

DermNet file names encode the diagnosis (``acne-cystic-12.jpg``), so labels are taken from the file
name, not from the coarse folder name. This separates conditions that the folders merge, such as acne
and rosacea. Histology slides, laboratory slides and genital sites are excluded.
"""
from __future__ import annotations

import re

# class id -> (display name, triage group, regex over the normalised DermNet file stem)
CONDITIONS: dict[str, tuple[str, str, str]] = {
    "acne": ("Acne", "routine", r"^acne-(cystic|open-comedo|pustular|closed-comedo|excoriated|infantile|primary-lesion)"),
    "rosacea": ("Rosacea", "routine", r"^(rosacea(?!-steroid)|rosaceak|rosaceaok|rhinophyma)"),
    "perioral_dermatitis": ("Perioral dermatitis", "routine", r"^perioral-dermatitis"),
    "eczema_dermatitis": ("Eczema / atopic dermatitis", "routine", r"^(atopic|eczema-(subacute|nummular|face|lids|acute|arms|leg|trunk))"),
    "seborrheic_dermatitis": ("Seborrheic dermatitis", "routine", r"^seborrheic-dermatitis"),
    "psoriasis": ("Psoriasis", "routine", r"^psoriasis-(chronic-plaque|guttate|inversus|scalp)"),
    "tinea": ("Fungal infection (tinea)", "clinic", r"^tinea-(face|body|beard|incognito|primary-lesion)"),
    "bacterial_infection": ("Impetigo / folliculitis", "clinic", r"^(impetigo|staphylococcal-folliculitis|folliculitis(?!-dec)|furuncles|sycosis)"),
    "herpes_simplex": ("Herpes simplex (cold sore)", "clinic", r"^herpes-(type-1|type|simplex|cutaneous)"),
    "warts_molluscum": ("Warts / molluscum", "routine", r"^(warts-(flat|common|digitate)|molluscum)"),
    "hyperpigmentation": ("Melasma / sun-related pigmentation", "routine", r"^(melasma|lentigo-adults|sun-damaged-skin|post-inflammatory-hyper)"),
    "vitiligo": ("Vitiligo", "routine", r"^vitiligo"),
    "lupus": ("Cutaneous lupus", "clinic", r"^lupus-(chronic|acute|subacute)"),
    "actinic_keratosis": ("Actinic keratosis", "priority", r"^actinic-keratosis"),
    "keratinocyte_carcinoma": ("Basal / squamous cell carcinoma", "priority", r"^(basal-cell-carcinoma|squamous-cell-carcinoma)"),
    "melanoma": ("Melanoma", "priority", r"^(malignant-melanoma|lentigo-maligna)"),
    "benign_growth": ("Benign mole / keratosis", "routine", r"^(melanocytic-nevi|seborrheic-keratos|sebaceous-hyperplasia|skin-tags)"),
}

CLASS_IDS = list(CONDITIONS)
PRIORITY_CLASSES = [k for k, v in CONDITIONS.items() if v[1] == "priority"]
EXCLUDE = re.compile(r"histolog|laborator|penis|vulva|vagin|genital|anus|groin|patch-test|dermoscopy", re.I)

# Second source: folder names of a web-collected five-class set. Used for domain variety.
WEB_FOLDERS = {"Acne": "acne", "Rosacea": "rosacea", "Psoriasis": "psoriasis", "Vitiligo": "vitiligo", "Melanoma": "melanoma"}

ACNE_LEVELS = ["mild", "moderate", "severe", "very_severe"]


def label_from_filename(name: str) -> str | None:
    stem = re.sub(r"\.(jpe?g|png)$", "", name.lower())
    stem = re.sub(r"^\d+", "", stem)
    if EXCLUDE.search(stem):
        return None
    for cls, (_, _, pattern) in CONDITIONS.items():
        if re.match(pattern, stem):
            return cls
    return None
