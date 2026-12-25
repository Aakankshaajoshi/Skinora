"""Check-ins: create, list, read, delete, progress and PDF report."""
from __future__ import annotations

import base64
import json
import re

from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, Response, UploadFile
from fastapi.concurrency import run_in_threadpool
from sqlalchemy import select
from sqlalchemy.orm import Session, selectinload

from .. import config
from ..db import Analysis, Observation, User, get_db, now
from ..knowledge.conditions import CONDITIONS, HOMEOPATHY, RED_FLAGS, SOURCES
from ..security import current_user, current_user_optional
from ..services import recommend, report_pdf
from ..vision import pipeline
from . import care

router = APIRouter(prefix="/api", tags=["check-ins"])
SKIN_TYPES = ["Oily", "Dry", "Combination", "Normal", "Sensitive", "Not sure"]
AGES = ["Under 18", "18–25", "26–35", "36–45", "46+"]
SENSITIVITY = ["Rarely", "Sometimes", "Often"]


def _json_list(raw: str, allowed, field: str) -> list[str]:
    try:
        v = json.loads(raw)
    except (json.JSONDecodeError, TypeError):
        v = None
    if not isinstance(v, list):
        raise HTTPException(422, f"{field} must be a JSON list.")
    return list(dict.fromkeys(x for x in v if isinstance(x, str) and x in allowed))


def _folder(user_id: str, analysis_id: str):
    return config.UPLOAD_DIR / user_id / analysis_id


def _remove_photo(a: Analysis) -> None:
    d = _folder(a.user_id, a.id)
    if d.exists():
        for f in d.iterdir():
            f.unlink()
        d.rmdir()


def _saved_images(a: Analysis) -> dict[str, str]:
    if not a.photo_saved:
        return {}
    return {f.stem: "data:image/jpeg;base64," + base64.b64encode(f.read_bytes()).decode() for f in sorted(_folder(a.user_id, a.id).glob("*.jpg"))}


@router.get("/options")
def options():
    return dict(skin_types=SKIN_TYPES, ages=AGES, sensitivity=SENSITIVITY, concerns=list(recommend.CONCERNS), red_flags=[dict(id=k, label=v[0]) for k, v in RED_FLAGS.items()])


@router.get("/conditions")
def conditions():
    """The condition library: the same educational text the results use."""
    cfg = config.MODEL_DIR / "conditions_ensemble.json"
    meta = json.loads(cfg.read_text()) if cfg.exists() else {"display": {}, "triage": {}}
    items = [dict(id=k, name=meta["display"].get(k, k.replace("_", " ").capitalize()), level=meta["triage"].get(k, "clinic"), **v) for k, v in CONDITIONS.items()]
    return dict(items=items, homeopathy=HOMEOPATHY, sources=SOURCES)


@router.post("/analyze")
async def analyze(
    skin_type: str = Form(...), age_range: str = Form("18–25"), concerns: str = Form("[]"), sensitivity: str = Form("Sometimes"),
    severity: int = Form(2), red_flags: str = Form("[]"), pregnant: bool = Form(False), save_photo: bool = Form(False),
    photo: UploadFile | None = File(None), user: User | None = Depends(current_user_optional), db: Session = Depends(get_db),
):
    """Runs an assessment. It is stored only when the request is signed in. Photos are stored only when ``save_photo`` is true."""
    if skin_type not in SKIN_TYPES:
        raise HTTPException(422, "Please choose a valid skin type.")
    answers = dict(skin_type=skin_type, age_range=age_range if age_range in AGES else "18–25", concerns=_json_list(concerns, recommend.CONCERNS, "Concerns"),
                   sensitivity=sensitivity if sensitivity in SENSITIVITY else "Sometimes", concern_score=max(1, min(5, severity)),
                   red_flags=_json_list(red_flags, RED_FLAGS, "Warning signs"), pregnant=pregnant)
    result, images = None, {}
    if photo is not None:
        if photo.content_type not in ("image/jpeg", "image/png", "image/webp"):
            raise HTTPException(415, "Upload a JPG, PNG or WEBP image.")
        data = await photo.read(config.MAX_IMAGE_BYTES + 1)
        if not data:
            raise HTTPException(400, "The uploaded image is empty.")
        if len(data) > config.MAX_IMAGE_BYTES:
            raise HTTPException(413, "The image must be 8 MB or smaller.")
        try:
            result = await run_in_threadpool(pipeline.analyse, data)
        except pipeline.BadImage as e:
            raise HTTPException(400, str(e))
        images = result.pop("images")
    plan = recommend.build(answers, result if result and result["quality"]["usable"] else None)
    payload = dict(answers=answers, photo=result, plan=plan)
    if user is None:
        return dict(id=None, saved=False, created_at=now(), images=images, **payload)

    a = Analysis(user_id=user.id, skin_type=skin_type, concern_score=answers["concern_score"], has_photo=result is not None, result=payload)
    obs = [Observation(kind="concern", value=answers["concern_score"])]
    if result:
        if result["acne"]:
            obs.append(Observation(kind="acne_score", value=result["acne"]["score"], label=result["acne"]["grade"], confidence=result["acne"]["confidence"]))
        if result["lesions"]:
            obs.append(Observation(kind="lesion_count", value=result["lesions"]["count"]))
        if result["conditions"]:
            t = result["conditions"]["top"][0]
            obs.append(Observation(kind="condition", value=t["probability"], label=t["id"], confidence=t["probability"]))
        obs += [Observation(kind=x["key"], value=x["percentile"]) for x in result["attributes"]]
    a.observations = obs
    a.photo_saved = bool(save_photo and images)
    db.add(a)
    db.commit()
    if a.photo_saved:
        d = _folder(user.id, a.id)
        d.mkdir(parents=True, exist_ok=True)
        for k, v in images.items():
            (d / f"{k}.jpg").write_bytes(base64.b64decode(v.split(",", 1)[1]))
    return dict(id=a.id, saved=True, photo_saved=a.photo_saved, created_at=a.created_at, images=images, **payload)


def _own(aid: str, user: User, db: Session) -> Analysis:
    a = db.get(Analysis, aid)
    if a is None or a.user_id != user.id:
        raise HTTPException(404, "Check-in not found.")
    return a


@router.get("/assessments")
def assessments(limit: int = Query(50, ge=1, le=200), offset: int = Query(0, ge=0), user: User = Depends(current_user), db: Session = Depends(get_db)):
    rows = db.scalars(select(Analysis).where(Analysis.user_id == user.id).order_by(Analysis.created_at.desc()).limit(limit).offset(offset)).all()
    out = []
    for a in rows:
        ph = a.result.get("photo") or {}
        out.append(dict(id=a.id, created_at=a.created_at, skin_type=a.skin_type, concern_score=a.concern_score, concerns=a.result["answers"]["concerns"], has_photo=a.has_photo,
                        triage=a.result["plan"]["triage"]["level"], acne=(ph.get("acne") or {}).get("grade"), lesions=(ph.get("lesions") or {}).get("count"),
                        condition=ph["conditions"]["top"][0]["name"] if ph.get("conditions") and ph["conditions"]["confident"] else None))
    return out


@router.get("/progress")
def progress(user: User = Depends(current_user), db: Session = Depends(get_db)):
    """One time series per measurement, oldest first, with the change from first to latest."""
    rows = db.scalars(select(Analysis).where(Analysis.user_id == user.id).options(selectinload(Analysis.observations)).order_by(Analysis.created_at)).all()
    series: dict[str, list] = {}
    for a in rows:
        for o in a.observations:
            if o.kind != "condition":
                series.setdefault(o.kind, []).append(dict(at=a.created_at, value=round(o.value, 3), label=o.label))
    return {k: dict(points=v, change=round(v[-1]["value"] - v[0]["value"], 3) if len(v) > 1 else None) for k, v in series.items()}


@router.get("/assessments/{aid}")
def assessment(aid: str, user: User = Depends(current_user), db: Session = Depends(get_db)):
    a = _own(aid, user, db)
    return dict(id=a.id, saved=True, photo_saved=a.photo_saved, created_at=a.created_at, images=_saved_images(a), **a.result, **care.state(a.id, db))


@router.delete("/assessments/{aid}", status_code=204)
def delete_assessment(aid: str, user: User = Depends(current_user), db: Session = Depends(get_db)):
    a = _own(aid, user, db)
    _remove_photo(a)
    db.delete(a)
    db.commit()


@router.get("/assessments/{aid}/report.pdf")
def report(aid: str, tz: str = Query("", max_length=40), user: User = Depends(current_user), db: Session = Depends(get_db)):
    from datetime import timezone
    from zoneinfo import ZoneInfo

    a = _own(aid, user, db)
    t = a.created_at if a.created_at.tzinfo else a.created_at.replace(tzinfo=timezone.utc)
    try:
        t = t.astimezone(ZoneInfo(tz)) if re.fullmatch(r"[A-Za-z0-9_+\-/]+", tz) else t
    except (KeyError, ValueError, OSError):
        pass
    pdf = report_pdf.build(a.result, user.full_name or user.email, t.strftime("%d %B %Y, %H:%M"), _saved_images(a), care.state(a.id, db)["reviews"])
    return Response(pdf, media_type="application/pdf", headers={"Content-Disposition": f'attachment; filename="skinora-{t:%Y-%m-%d}.pdf"'})
