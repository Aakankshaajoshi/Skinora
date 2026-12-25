"""Guidance engine: combines the questionnaire, warning signs and photo results into one plan."""
from __future__ import annotations

from ..knowledge.conditions import CONDITIONS, GENERAL_AYURVEDA, HOMEOPATHY, RED_FLAGS, SOURCES

TRIAGE = {
    "emergency": ("Get emergency help now", "Call your local emergency number (112 in India) or go to the nearest emergency department."),
    "urgent": ("See a doctor today", "This can get worse quickly. Contact a doctor or urgent care today."),
    "priority": ("Book a dermatologist soon", "This needs an in-person skin examination. Try to be seen within two weeks."),
    "clinic": ("Plan a clinic visit", "A doctor can confirm the cause and choose a treatment."),
    "routine": ("Self-care is a reasonable start", "See a dermatologist if it lasts longer than 8 weeks, hurts, scars or bothers you."),
}
ORDER = ["routine", "clinic", "priority", "urgent", "emergency"]

CONCERNS = {
    "Acne & blemishes": ("Acne support", "Keep the routine short. Benzoyl peroxide or adapalene are common first choices; a pharmacist can help you pick a strength."),
    "Dark spots / pigmentation": ("Daily sun protection", "Sunscreen every morning keeps dark spots from deepening and helps every other product work."),
    "Uneven texture": ("Gentle consistency", "Moisturise and use sunscreen for a month before adding an exfoliating product."),
    "Facial puffiness": ("Look for triggers", "Note sleep, salt, alcohol and allergies. Sudden or one-sided swelling needs a doctor."),
    "Dryness": ("Barrier care", "Look for glycerin, ceramides or petrolatum, and apply on damp skin."),
    "Oiliness": ("Light hydration", "Use a gel or lotion moisturiser. Over-washing can leave skin irritated."),
    "Redness / sensitivity": ("Fragrance-free basics", "Stop scrubs and strong actives until the skin settles."),
}


def _raise(current: str, new: str) -> str:
    return max(current, new, key=ORDER.index)


def routine(skin: str, concerns: list[str], sensitive: bool, pregnant: bool, grade: str | None) -> dict:
    light = skin in ("Oily", "Combination")
    am = ["Rinse with water or use a gentle cleanser.", "Light, non-comedogenic gel moisturiser." if light else "Cream moisturiser with glycerin or ceramides.",
          "Broad-spectrum sunscreen, SPF 30 or higher. Reapply every two hours outdoors."]
    pm = ["Gentle cleanser to remove sunscreen and make-up."]
    acne = "Acne & blemishes" in concerns or grade in ("mild", "moderate", "severe", "very_severe") and grade is not None
    if sensitive:
        am[0] = "Rinse with lukewarm water. Skip foaming cleansers."
        pm.append("Leave active ingredients out until the skin has been calm for two weeks.")
    elif grade in ("severe", "very_severe"):
        pm.append("Keep the evening routine plain until a dermatologist has seen your skin.")
    elif acne:
        pm.append("One active only: a low-strength benzoyl peroxide wash, or azelaic acid, two or three evenings a week at first." if pregnant
                  else "One active only: benzoyl peroxide or adapalene, two or three evenings a week at first.")
    elif "Dark spots / pigmentation" in concerns:
        pm.append("One active only: azelaic acid or niacinamide, a few evenings a week at first.")
    pm += ["Moisturiser.", "Try new products on a small patch of the inner arm for two days first."]
    return dict(morning=am, evening=pm)


def build(answers: dict, photo: dict | None) -> dict:
    skin, concerns = answers["skin_type"], answers["concerns"]
    flags = [f for f in answers.get("red_flags", []) if f in RED_FLAGS]
    pregnant = bool(answers.get("pregnant"))
    sensitive = skin == "Sensitive" or answers["sensitivity"] == "Often" or "Redness / sensitivity" in concerns
    level, reasons = "routine", []
    for f in flags:
        level = _raise(level, RED_FLAGS[f][1])
        reasons.append(f"You reported: {RED_FLAGS[f][0][0].lower() + RED_FLAGS[f][0][1:]}.")

    cond = (photo or {}).get("conditions") or {}
    acne = (photo or {}).get("acne") or {}
    match = None
    if cond:
        first = cond["top"][0]
        if cond["priority_flag"]:
            level = _raise(level, "priority")
            reasons.append("The photo shares features with growths that should be examined in person.")
        if cond["confident"]:
            match = first["id"]
            if first["triage"] != "routine" and first["triage"] != "priority":
                level = _raise(level, first["triage"])
                reasons.append(f"The closest match is {first['name']}, which usually needs a doctor to confirm it.")
    grade = acne.get("grade") if acne.get("confident") else None
    # An unsure model still leads to a referral when severe grades together are more likely than not.
    pr = acne.get("probabilities", {})
    if grade not in ("severe", "very_severe") and pr.get("severe", 0) + pr.get("very_severe", 0) >= 0.5:
        grade = "severe"
    if grade in ("severe", "very_severe"):
        level = _raise(level, "clinic")
        reasons.append("The acne model points to severe acne. Early treatment lowers the risk of scars.")
    if answers["concern_score"] >= 5 and level == "routine":
        level = "clinic"
        reasons.append("You rated your concern at the highest level.")
    if not reasons:
        reasons.append("No warning sign was reported" + (" and the photo raised no referral flag." if cond else "."))

    notes = [dict(concern=c, name=CONCERNS[c][0], reason=CONCERNS[c][1]) for c in concerns if c in CONCERNS]
    if pregnant:
        notes.insert(0, dict(concern="Pregnancy or breastfeeding", name="Check every active ingredient", reason="Do not use retinoids such as adapalene or tretinoin. Ask your doctor or pharmacist before you use any treatment."))
    if answers["age_range"] == "Under 18":
        notes.insert(0, dict(concern="Under 18", name="Involve a parent or guardian", reason="Agree on products together and see a doctor for acne that hurts or scars."))
    if not notes:
        notes = [dict(concern="General", name="Gentle basics", reason="Cleanser, moisturiser and sunscreen cover most needs.")]

    info = CONDITIONS.get(match) if match else None
    approaches = dict(
        conventional=dict(title="Conventional dermatology", items=info["ask"] if info else ["Assessment of the cause", "Treatments tested in clinical trials"],
                          note="Strongest evidence. These are topics to discuss with a clinician, not instructions."),
        ayurvedic=dict(title="Ayurvedic", items=[info["ayurveda"] if info else GENERAL_AYURVEDA],
                       note="Traditional use, limited trial evidence. Patch-test first, and buy only products with a full ingredient list."),
        homeopathic=dict(title="Homeopathic", items=[HOMEOPATHY], note="Included because people ask about it."))
    return dict(
        profile=dict(title="Balanced basics" if skin == "Not sure" else f"{skin} skin", summary="A plan based on your answers" + (" and your photo." if photo else "."), tags=[skin, *concerns[:3]]),
        triage=dict(level=level, title=TRIAGE[level][0], action=TRIAGE[level][1], reasons=reasons),
        routine=routine(skin, concerns, sensitive, pregnant, grade), recommendations=notes,
        condition_info=dict(id=match, **{k: info[k] for k in ("about", "care", "avoid")}) if info else None,
        approaches=approaches, sources=SOURCES,
        disclaimer="SKINORA is an educational student project, not a medical device. It does not diagnose. The AI can be wrong, and it has not been tested on all skin tones or cameras. See a doctor about anything that worries you.")
