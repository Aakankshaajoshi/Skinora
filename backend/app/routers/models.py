"""Model status, evaluation results and figures."""
from __future__ import annotations

import json
import re
from typing import Literal

from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import FileResponse

from .. import config
from ..services import finder
from ..vision.models import hub

router = APIRouter(prefix="/api", tags=["models"])


@router.get("/models")
def models():
    return hub.status()


@router.get("/models/results")
def results():
    out = {}
    for n in ("conditions", "acne"):
        p = config.MODEL_DIR / "results" / f"{n}_results.json"
        out[n] = json.loads(p.read_text()) if p.exists() else None
    for n in ("lesion_results", "robustness"):
        p = config.MODEL_DIR / "results" / f"{n}.json"
        out[n] = json.loads(p.read_text()) if p.exists() else None
    return out


@router.get("/models/figures/{name}")
def figure(name: str):
    p = config.MODEL_DIR / "results" / name
    if not re.fullmatch(r"[a-z0-9_]+\.png", name) or not p.exists():
        raise HTTPException(404, "Figure not found.")
    return FileResponse(p, media_type="image/png")


@router.get("/dermatologists")
async def dermatologists(place: str | None = Query(None, max_length=120), lat: float | None = Query(None, ge=-90, le=90), lon: float | None = Query(None, ge=-180, le=180), radius_km: int = Query(10, ge=1, le=50),
                         level: Literal["routine", "clinic", "priority", "urgent", "emergency"] | None = None):
    """Dermatologists and hospitals, ranked for the urgency of the result. Each row says why it is there."""
    if not (place and place.strip()) and (lat is None or lon is None):
        raise HTTPException(422, "Give a place name or a location.")
    return await finder.search(place.strip() if place else None, lat, lon, radius_km, level)
