"""Reads a product label and points out ingredients that matter for this person. Fixed rules, no model."""
from __future__ import annotations

import re

from ..knowledge.ingredients import CLASHES, INGREDIENTS, SOURCES

ORDER = {"stop": 0, "ask": 1, "care": 2, "good": 3, "neutral": 4}
_ALIASES = sorted(((a, i) for i, x in enumerate(INGREDIENTS) for a in x["aliases"]), key=lambda t: -len(t[0]))


def _split(text: str) -> list[str]:
    text = re.sub(r"(?i)^\s*(ingredients|composition|contains)\s*[:\-]\s*", "", text.strip())
    text = re.sub(r"(?<=\d),(?=\d)", "\0", text)  # keep names such as 1,2-hexanediol whole
    parts = [re.sub(r"\s+", " ", p.replace("\0", ",")).strip(" .*•") for p in re.split(r"[,;\n•]+", text)]
    return [p for p in dict.fromkeys(parts) if p][:120]


def _match(item: str) -> int | None:
    low = item.lower()
    for alias, i in _ALIASES:
        if re.search(r"(?<![a-z])" + re.escape(alias) + r"(s|(?![a-z]))", low):
            return i
    return None


def check(text: str, pregnant: bool = False, sensitive: bool = False, acne: bool = False) -> dict:
    groups = {"all"} | {g for g, on in (("pregnant", pregnant), ("sensitive", sensitive), ("acne", acne)) if on}
    items, hits, unknown = _split(text), {}, []
    for it in items:
        i = _match(it)
        if i is None:
            unknown.append(it)
        else:
            hits.setdefault(i, []).append(it)
    rows = []
    for i, found in hits.items():
        x = INGREDIENTS[i]
        flags = sorted((f for f in x["flags"] if f[1] in groups), key=lambda f: ORDER[f[0]])
        level = flags[0][0] if flags else "good" if x["helps"] else "neutral"
        rows.append(dict(name=x["name"], found=found, does=x["does"], helps=x["helps"], level=level, notes=[f[2] for f in flags]))
    rows.sort(key=lambda r: ORDER[r["level"]])
    fam = {INGREDIENTS[i]["family"] for i in hits}
    worst = rows[0]["level"] if rows else None
    verdict = {"stop": "Do not use this without a doctor", "ask": "Ask a doctor or pharmacist first", "care": "Usable with care"}.get(worst, "Nothing on our list to worry about" if rows else "No known ingredient found")
    return dict(verdict=verdict, level=worst if worst in ("stop", "ask", "care") else "good" if rows else "none", total=len(items), items=rows, unknown=unknown,
                clashes=[t for s, t in CLASHES if s <= fam], sources=SOURCES,
                note="The checker knows common ingredients only and does not know their strength. An unknown ingredient is not a safe one.")
