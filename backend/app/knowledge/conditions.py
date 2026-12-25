"""Educational content for each condition the classifier can suggest.

Text is general information written for this project. It names ingredient types, never doses or
prescription instructions. It needs review by a dermatologist before any real-world use.
Fields: about, care (self-care), ask (what a clinician may discuss), avoid, ayurveda (traditional use).
"""
from __future__ import annotations

GENERAL_AYURVEDA = "Traditional routines favour gentle cleansing, plain aloe vera gel and regular sleep and meals."

CONDITIONS: dict[str, dict] = {
    "acne": dict(
        about="Blocked and inflamed hair follicles that show as blackheads, whiteheads, red bumps or deeper painful lumps.",
        care=["Wash twice a day with a mild cleanser. Do not scrub.", "Use products labelled non-comedogenic.", "Give any new product 6 to 8 weeks before judging it.", "Do not squeeze spots, because that raises the risk of scars."],
        ask=["Benzoyl peroxide", "Topical retinoids such as adapalene", "Salicylic or azelaic acid", "Oral treatment when acne is severe or scarring"],
        avoid=["Steroid creams on the face", "Toothpaste, lemon juice or undiluted essential oils on spots", "Starting several active products at once"],
        ayurveda="Neem, turmeric and aloe are used traditionally. Trials are few and small."),
    "rosacea": dict(
        about="Long-lasting facial redness, often with visible vessels or acne-like bumps, that flares with triggers.",
        care=["Wear a mineral sunscreen every day.", "Keep a trigger diary: sun, heat, spicy food, alcohol, stress.", "Choose fragrance-free products."],
        ask=["Topical metronidazole, ivermectin or azelaic acid", "Laser or light treatment for visible vessels", "An eye check if the eyes feel gritty or sore"],
        avoid=["Steroid creams on the face", "Alcohol-based toners, menthol and scrubs"],
        ayurveda="Cooling preparations such as aloe or sandalwood are used traditionally. Fragrance and plant extracts can trigger flares."),
    "perioral_dermatitis": dict(
        about="Small red bumps around the mouth, nose or eyes, often linked to steroid creams or heavy cosmetics.",
        care=["Pause heavy creams and cosmetics on the area.", "Wash with lukewarm water or a very mild cleanser."],
        ask=["How to stop a facial steroid cream safely, because redness can rebound", "Topical or oral anti-inflammatory treatment"],
        avoid=["Steroid creams, even when they seem to help at first", "Occlusive balms on the area"],
        ayurveda="Oils and thick pastes can make this condition worse, so they are best left out."),
    "eczema_dermatitis": dict(
        about="Dry, itchy, inflamed skin with a weakened barrier. It often comes and goes.",
        care=["Apply a plain, thick moisturiser often, mainly after bathing.", "Keep showers short and lukewarm.", "Wear soft cotton and rinse detergent out well."],
        ask=["Anti-inflammatory creams for flares", "Patch testing if a contact allergy is likely", "Treatment options if sleep is affected"],
        avoid=["Fragranced soap", "Scratching; keep nails short"],
        ayurveda="Coconut oil is used traditionally as a moisturiser. Mustard oil can irritate the skin barrier."),
    "seborrheic_dermatitis": dict(
        about="Flaky, greasy-looking patches on the scalp, eyebrows and sides of the nose.",
        care=["Use an anti-dandruff shampoo as its label directs.", "Clean affected areas gently every day."],
        ask=["Antifungal creams or shampoos", "Short courses of anti-inflammatory treatment"],
        avoid=["Heavy hair oils on affected scalp", "Harsh scrubbing of the scales"],
        ayurveda="Neem-based washes are used traditionally. Leaving oil on the scalp may feed the yeast involved."),
    "psoriasis": dict(
        about="An immune-driven condition with thick, scaly, well-defined patches. It is not contagious.",
        care=["Moisturise every day to soften scale.", "Note triggers such as stress, infections or skin injury."],
        ask=["Vitamin D or anti-inflammatory creams", "Light therapy or systemic treatment", "Joint pain or stiffness, which needs early assessment"],
        avoid=["Picking scales", "Stopping prescribed steroids suddenly"],
        ayurveda="Ayurvedic centres offer oil and internal therapies. Some preparations have contained heavy metals, so tell your doctor before you use one."),
    "tinea": dict(
        about="A contagious fungal infection, often a ring-shaped scaly patch.",
        care=["Keep the area clean and dry.", "Do not share towels or clothes, and wash them hot.", "Check family members and pets for similar patches."],
        ask=["An antifungal treatment and how long to continue it", "A skin scraping to confirm the cause"],
        avoid=["Steroid or combination steroid creams, which hide and spread the infection"],
        ayurveda="Turmeric and neem pastes are used traditionally. They do not replace an antifungal."),
    "bacterial_infection": dict(
        about="Impetigo or infected follicles: honey-coloured crusts, pus bumps or tender red spots.",
        care=["Wash the area gently and cover it.", "Wash hands often and keep towels separate."],
        ask=["Whether an antibiotic is needed", "The cause, if it keeps coming back"],
        avoid=["Squeezing or picking", "Leftover antibiotics"],
        ayurveda="Home pastes on broken skin can add infection, so avoid them here."),
    "herpes_simplex": dict(
        about="A common virus that causes clusters of small painful blisters, often near the lips.",
        care=["Do not touch or share lip products, cups or towels during an outbreak.", "Wash hands after contact.", "Keep away from newborn babies and people with eczema until healed."],
        ask=["Antiviral treatment, which works best when started early", "Prevention if outbreaks are frequent"],
        avoid=["Touching the eyes", "Steroid creams"],
        ayurveda="Aloe or lemon balm are used traditionally for comfort. They are not antiviral treatment."),
    "warts_molluscum": dict(
        about="Small growths caused by common skin viruses. Many clear without treatment, though it can take months.",
        care=["Do not pick or shave over them.", "Do not share towels or razors."],
        ask=["Freezing or topical treatment", "Whether waiting is reasonable"],
        avoid=["Wart acids on the face or genitals", "Cutting growths at home"],
        ayurveda="Caustic plant pastes are sometimes sold for warts and can burn or scar the face."),
    "hyperpigmentation": dict(
        about="Brown or grey-brown patches from sun, hormones or past inflammation.",
        care=["Use a broad-spectrum sunscreen of SPF 30 or higher every day. Tinted sunscreen also blocks visible light.", "Wear a hat outdoors.", "Expect slow change over months."],
        ask=["Azelaic acid, vitamin C or retinoids", "Prescription lightening treatment under supervision"],
        avoid=["Unlabelled fairness creams, which may contain steroid, mercury or strong hydroquinone"],
        ayurveda="Liquorice, turmeric and sandalwood packs are used traditionally. Evidence is limited and packs do not replace sunscreen."),
    "vitiligo": dict(
        about="Pale patches where pigment cells are lost. It is not contagious and not caused by food.",
        care=["Protect pale patches from sunburn.", "Cosmetic camouflage is a safe choice if wanted."],
        ask=["Topical treatment or narrow-band light therapy, which work better when started early", "A thyroid check"],
        avoid=["Unsupervised psoralen products with sun, which can cause severe burns"],
        ayurveda="Bakuchi (babchi) contains psoralens. With sunlight it can cause serious burns."),
    "lupus": dict(
        about="An autoimmune condition that can cause sun-sensitive rashes, sometimes across the cheeks and nose, or scarring patches.",
        care=["Use strict sun protection every day.", "Note joint pain, mouth ulcers, fever or tiredness for your appointment."],
        ask=["Blood tests and sometimes a skin biopsy", "Whether other organs need checking"],
        avoid=["Sunbathing", "Delaying assessment"],
        ayurveda="Immune-stimulating herbs may be unsuitable in autoimmune disease."),
    "actinic_keratosis": dict(
        about="Rough, sun-damaged patches. A small share can turn into skin cancer, so they need an examination.",
        care=["Protect the skin from sun every day.", "Take a dated photo and note any change."],
        ask=["An in-person skin examination", "Freezing, creams or light-based treatment"],
        avoid=["Scraping it off", "Waiting for it to go away"],
        ayurveda="Do not use home treatment. The patch needs a proper examination first."),
    "keratinocyte_carcinoma": dict(
        about="The picture resembles basal or squamous cell skin cancer. These are usually very treatable when found early.",
        care=["Book a dermatologist.", "Take a dated photo with a coin or ruler beside the spot."],
        ask=["An in-person examination and possibly a biopsy"],
        avoid=["Home removal or black salve", "Waiting to see if it heals"],
        ayurveda="Do not use home treatment. Delay can allow a cancer to grow."),
    "melanoma": dict(
        about="The picture resembles melanoma, a serious skin cancer. Many harmless marks look similar, so only an examination can tell.",
        care=["See a dermatologist as soon as you can.", "Note when it appeared and how it changed."],
        ask=["Dermoscopy and possibly a biopsy", "A full-body skin check"],
        avoid=["Home removal, laser or cosmetic treatment before an examination"],
        ayurveda="Do not use home treatment. Early diagnosis matters."),
    "benign_growth": dict(
        about="The picture resembles a common harmless growth, such as a mole, seborrheic keratosis or skin tag.",
        care=["Check your skin monthly for change.", "Use the ABCDE signs: asymmetry, border, colour, diameter, evolving."],
        ask=["An examination if it changes, bleeds, itches or looks different from your other marks"],
        avoid=["Removing it at home"],
        ayurveda="Caustic herbal pastes can scar and can hide a mark that should be examined."),
}

HOMEOPATHY = ("Large evidence reviews, including the 2015 review by Australia's National Health and Medical Research Council, found no "
              "health condition for which homeopathy is reliably effective. It should not replace or delay medical care.")

RED_FLAGS: dict[str, tuple[str, str]] = {
    "breathing_swelling": ("Swelling of the face, lips or tongue, or trouble breathing", "emergency"),
    "fever_spreading": ("Fever, or redness that is spreading fast", "urgent"),
    "eye_involved": ("Painful rash or blisters near the eye", "urgent"),
    "changing_mark": ("A mole or mark that is changing in size, shape or colour", "priority"),
    "bleeding_sore": ("A sore that bleeds or has not healed in 4 weeks", "priority"),
    "new_medicine": ("A rash that began after a new medicine", "urgent"),
}

SOURCES = [
    "Reynolds RV et al. Guidelines of care for the management of acne vulgaris. J Am Acad Dermatol 2024;90(5):1006.e1-1006.e30.",
    "Cao H et al. Complementary therapies for acne vulgaris. Cochrane Database Syst Rev 2015;(1):CD009436.",
    "National Health and Medical Research Council (Australia). Statement on homeopathy. 2015.",
]
