"""Skincare ingredients the checker knows. General information, not medical advice.

Each entry: name, aliases (INCI and common names, lower case), what it does, and flags.
Flags are (level, group, text). Level is "stop", "ask" or "care". Group says who it applies to:
"all", "pregnant", "sensitive" or "acne".
"""
from __future__ import annotations

_RET = [("stop", "pregnant", "Retinoids are not advised in pregnancy."), ("care", "sensitive", "Often stings, peels and dries at first."), ("care", "all", "Use at night and wear sunscreen by day.")]
_AHA = [("care", "all", "Raises the risk of sunburn. Wear sunscreen."), ("care", "sensitive", "Acids can sting and irritate.")]
_STEROID = [("stop", "all", "Strong steroid. On the face it can thin skin, cause rebound redness and acne. Use only when a doctor prescribed it for this spot.")]
_FORM = [("care", "sensitive", "Preservative that releases formaldehyde, a known contact allergen.")]
_SCENT = [("care", "sensitive", "Fragrance ingredient, a common cause of contact allergy.")]
_OIL = [("care", "acne", "May clog pores in some people. The evidence is limited.")]

INGREDIENTS: list[dict] = [dict(name=n, aliases=a, does=d, helps=h, flags=f, family=g) for n, a, d, h, g, f in [
    ("Retinol", ["retinol", "retinal", "retinaldehyde", "retinyl palmitate", "hydroxypinacolone retinoate"], "Vitamin A family. Smooths texture and helps mild acne.", ["acne", "texture"], "retinoid", _RET),
    ("Adapalene or tretinoin", ["adapalene", "tretinoin", "tazarotene", "isotretinoin"], "Medical retinoid for acne.", ["acne"], "retinoid", _RET),
    ("Benzoyl peroxide", ["benzoyl peroxide"], "Kills acne bacteria.", ["acne"], "peroxide", [("care", "sensitive", "Drying and irritating at higher strengths."), ("care", "all", "Bleaches towels and clothes."), ("ask", "pregnant", "Ask your doctor before you use it.")]),
    ("Salicylic acid", ["salicylic acid", "beta hydroxy acid"], "Clears blocked pores.", ["acne", "oiliness"], "acid", [("care", "sensitive", "Acids can sting and irritate."), ("ask", "pregnant", "Ask your doctor, especially about leave-on or peel products.")]),
    ("Glycolic, lactic or mandelic acid", ["glycolic acid", "lactic acid", "mandelic acid", "alpha hydroxy acid"], "Loosens dead surface skin.", ["texture", "dark spots"], "acid", _AHA),
    ("Azelaic acid", ["azelaic acid", "potassium azeloyl diglycinate"], "Calms acne, rosacea and dark marks.", ["acne", "redness", "dark spots"], "azelaic", [("care", "sensitive", "Can tingle in the first weeks.")]),
    ("Niacinamide", ["niacinamide", "nicotinamide"], "Supports the skin barrier and evens tone.", ["dark spots", "oiliness", "redness"], "support", []),
    ("Vitamin C", ["ascorbic acid", "ascorbyl glucoside", "sodium ascorbyl phosphate", "magnesium ascorbyl phosphate"], "Antioxidant that brightens dull tone.", ["dark spots"], "support", [("care", "sensitive", "Strong acidic forms can sting.")]),
    ("Hydroquinone", ["hydroquinone"], "Lightens dark patches.", ["dark spots"], "lightener", [("stop", "pregnant", "Not advised in pregnancy, because much of it is absorbed."), ("ask", "all", "Use only under a doctor's care and for a limited time. Long use can darken skin.")]),
    ("Kojic acid or arbutin", ["kojic acid", "arbutin", "alpha-arbutin"], "Lightens dark marks slowly.", ["dark spots"], "lightener", [("care", "sensitive", "Kojic acid can cause contact allergy.")]),
    ("Potent steroid", ["clobetasol", "betamethasone", "mometasone", "fluocinolone", "beclomethasone", "halobetasol", "triamcinolone"], "Strong anti-inflammatory medicine.", [], "steroid", _STEROID),
    ("Hydrocortisone", ["hydrocortisone"], "Mild steroid that calms itching.", ["redness"], "steroid", [("ask", "all", "Ask a doctor or pharmacist before you use it on the face or for more than a week.")]),
    ("Mercury", ["mercury", "mercurous chloride", "calomel", "mercuric iodide", "mercurio", "ammoniated mercury"], "Toxic metal found in some illegal lightening creams.", [], "toxic", [("stop", "all", "Toxic. Stop using the product and show it to a doctor.")]),
    ("Ceramides", ["ceramide", "phytosphingosine"], "Rebuilds the skin barrier.", ["dryness", "redness"], "support", []),
    ("Hyaluronic acid", ["hyaluronic acid", "sodium hyaluronate"], "Holds water in the skin.", ["dryness"], "support", []),
    ("Glycerin", ["glycerin", "glycerol", "glycerine"], "Draws water into the skin.", ["dryness"], "support", []),
    ("Petrolatum", ["petrolatum", "petroleum jelly", "paraffinum liquidum", "mineral oil"], "Seals moisture in.", ["dryness"], "support", []),
    ("Panthenol", ["panthenol"], "Soothes and moisturises.", ["dryness", "redness"], "support", []),
    ("Centella", ["centella asiatica", "madecassoside", "asiaticoside"], "Plant extract used to calm skin.", ["redness"], "support", []),
    ("Allantoin", ["allantoin"], "Soothes irritated skin.", ["redness"], "support", []),
    ("Urea", ["urea"], "Softens rough, dry skin.", ["dryness", "texture"], "support", [("care", "sensitive", "Can sting on broken skin.")]),
    ("Mineral sunscreen", ["zinc oxide", "titanium dioxide"], "Protects from the sun. Usually gentle.", ["dark spots", "redness"], "sunscreen", []),
    ("Chemical sunscreen filter", ["avobenzone", "butyl methoxydibenzoylmethane", "octocrylene", "homosalate", "octisalate", "ethylhexyl salicylate", "octinoxate", "ethylhexyl methoxycinnamate", "bemotrizinol"], "Protects from the sun.", ["dark spots"], "sunscreen", []),
    ("Oxybenzone", ["oxybenzone", "benzophenone-3"], "Protects from the sun.", ["dark spots"], "sunscreen", [("care", "sensitive", "Known to cause contact allergy in some people.")]),
    ("Fragrance", ["fragrance", "parfum", "perfume", "linalool", "limonene", "citronellol", "geraniol", "eugenol", "cinnamal", "citral", "hydroxycitronellal"], "Adds scent. No benefit for skin.", [], "scent", _SCENT),
    ("Essential oil", ["lavandula angustifolia oil", "citrus limon peel oil", "citrus aurantium dulcis peel oil", "mentha piperita oil", "eucalyptus globulus leaf oil", "lemon oil", "peppermint oil", "lavender oil"], "Plant oil used for scent.", [], "scent", _SCENT),
    ("Tea tree oil", ["melaleuca alternifolia", "tea tree oil"], "Plant oil with some evidence for mild acne.", ["acne"], "botanical", [("care", "sensitive", "Can cause contact allergy, more so when undiluted or old.")]),
    ("Menthol or camphor", ["menthol", "camphor"], "Gives a cooling feeling.", [], "irritant", [("care", "sensitive", "Often irritates sensitive skin and rosacea.")]),
    ("Drying alcohol", ["alcohol denat", "denatured alcohol", "sd alcohol", "isopropyl alcohol"], "Makes a product dry quickly.", [], "irritant", [("care", "sensitive", "Can dry and sting.")]),
    ("Sodium lauryl sulfate", ["sodium lauryl sulfate", "sodium lauryl sulphate"], "Strong foaming cleanser.", [], "irritant", [("care", "sensitive", "Known to irritate and dry the skin.")]),
    ("Isothiazolinone preservative", ["methylisothiazolinone", "methylchloroisothiazolinone"], "Preservative.", [], "preservative", [("care", "sensitive", "Frequent cause of contact allergy, mainly in products left on the skin.")]),
    ("Formaldehyde releaser", ["dmdm hydantoin", "imidazolidinyl urea", "diazolidinyl urea", "quaternium-15", "bronopol", "2-bromo-2-nitropropane-1,3-diol"], "Preservative.", [], "preservative", _FORM),
    ("Coconut oil or cocoa butter", ["cocos nucifera oil", "coconut oil", "theobroma cacao seed butter", "cocoa butter"], "Rich plant fat that softens skin.", ["dryness"], "oil", _OIL),
    ("Isopropyl myristate", ["isopropyl myristate", "isopropyl palmitate"], "Makes creams spread easily.", [], "oil", _OIL),
    ("Lanolin", ["lanolin", "lanolin alcohol"], "Wool fat that seals in moisture.", ["dryness"], "oil", [("care", "sensitive", "Can cause contact allergy in some people.")]),
    ("Neem or turmeric", ["azadirachta indica", "melia azadirachta", "neem", "curcuma longa", "turmeric"], "Traditional Ayurvedic plants. Trials are few and small.", [], "botanical", [("care", "sensitive", "Plant extracts can cause contact allergy. Try a small patch first.")]),
    ("Aloe vera", ["aloe barbadensis", "aloe vera"], "Plant gel that feels soothing.", ["dryness", "redness"], "botanical", []),
]]

# Families that are better not used in the same routine step.
CLASHES = [
    ({"retinoid", "acid"}, "A retinoid with an exfoliating acid often irritates. Use them on different evenings."),
    ({"retinoid", "peroxide"}, "Benzoyl peroxide can weaken some retinoids. Use them at different times unless they come in one tested product."),
]
SOURCES = [
    "American Academy of Dermatology: guidelines of care for acne vulgaris, 2024.",
    "European Union Cosmetics Regulation 1223/2009, annexes on restricted preservatives and fragrance allergens.",
    "World Health Organization: Mercury in skin lightening products, 2019.",
]
