"""Second opinions by a doctor, and the ingredient checker.

A reviewer opens a private link without an account. They give their opinion first and see the result of the
models only afterwards, so the models cannot influence them. SKINORA cannot check who the reviewer is, and says so.
"""
from __future__ import annotations

import base64
import json
import secrets
from datetime import timedelta
from functools import lru_cache
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field, field_validator
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from .. import config
from ..db import Analysis, Review, Share, User, get_db, now
from ..security import current_user
from ..services import ingredients
from ..services.recommend import TRIAGE

router = APIRouter(prefix="/api", tags=["care"])
DAYS, MAX_REVIEWS = 7, 3
OTHER = {"healthy": "Healthy skin", "other": "Another condition", "unclear": "Cannot tell from this photo"}


@lru_cache(maxsize=1)
def names() -> dict[str, str]:
    p = config.MODEL_DIR / "conditions_ensemble.json"
    return {**(json.loads(p.read_text())["display"] if p.exists() else {}), **OTHER}


def _public(r: Review) -> dict:
    return dict(created_at=r.created_at, reviewer=r.reviewer, role=r.role, condition=r.condition, condition_name=names().get(r.condition, r.condition),
                level=r.level, level_name=TRIAGE[r.level][0], note=r.note, agrees=r.condition == r.model_top if r.model_top else None, in_top3=r.model_top3, same_level=r.level == r.model_level)


def state(aid: str, db: Session) -> dict:
    """Reviews and the open link of one check-in, for its owner."""
    s = db.scalar(select(Share).where(Share.analysis_id == aid))
    rows = db.scalars(select(Review).where(Review.analysis_id == aid).order_by(Review.created_at)).all()
    return dict(share=dict(code=s.code, expires_at=s.expires_at) if s and s.expires_at > now() else None, reviews=[_public(r) for r in rows])


def _own(aid: str, user: User, db: Session) -> Analysis:
    a = db.get(Analysis, aid)
    if a is None or a.user_id != user.id:
        raise HTTPException(404, "Check-in not found.")
    return a


def _open(code: str, db: Session) -> tuple[Analysis, int]:
    s = db.get(Share, code)
    if s is None or s.expires_at <= now():
        raise HTTPException(404, "This link does not work any more. Ask for a new one.")
    n = db.scalar(select(func.count()).select_from(Review).where(Review.analysis_id == s.analysis_id))
    return db.get(Analysis, s.analysis_id), n


@router.post("/assessments/{aid}/share", status_code=201)
def share(aid: str, user: User = Depends(current_user), db: Session = Depends(get_db)):
    """Creates a link that works for seven days. A new link replaces the old one."""
    a = _own(aid, user, db)
    if not a.photo_saved:
        raise HTTPException(409, "A doctor needs to see the photo. Keep the photo in your next check-in, then share it.")
    old = db.scalar(select(Share).where(Share.analysis_id == aid))
    if old:
        db.delete(old)
        db.flush()
    s = Share(code=secrets.token_urlsafe(24), analysis_id=aid, expires_at=now() + timedelta(days=DAYS))
    db.add(s)
    db.commit()
    return dict(code=s.code, expires_at=s.expires_at)


@router.delete("/assessments/{aid}/share", status_code=204)
def unshare(aid: str, user: User = Depends(current_user), db: Session = Depends(get_db)):
    _own(aid, user, db)
    s = db.scalar(select(Share).where(Share.analysis_id == aid))
    if s:
        db.delete(s)
        db.commit()


class Opinion(BaseModel):
    reviewer: str = Field(min_length=2, max_length=120)
    role: Literal["Dermatologist", "Doctor", "Medical student", "Other"]
    condition: str
    level: Literal["routine", "clinic", "priority", "urgent", "emergency"]
    note: str = Field("", max_length=1000)

    @field_validator("condition")
    @classmethod
    def known(cls, v: str) -> str:
        if v not in names():
            raise ValueError("Choose a condition from the list.")
        return v


@router.get("/review/{code}")
def open_review(code: str, db: Session = Depends(get_db)):
    """What a reviewer sees first: the photo and the answers. No name, no e-mail and no model result."""
    a, n = _open(code, db)
    q, p = a.result["answers"], config.UPLOAD_DIR / a.user_id / a.id / "view.jpg"
    return dict(created_at=a.created_at, full=n >= MAX_REVIEWS, image="data:image/jpeg;base64," + base64.b64encode(p.read_bytes()).decode() if p.exists() else None,
                answers={k: q[k] for k in ("skin_type", "age_range", "concerns", "sensitivity", "concern_score", "pregnant")}, red_flags=[r for r in a.result["plan"]["triage"]["reasons"] if r.startswith("You reported")],
                conditions=[dict(id=k, name=v) for k, v in names().items()], levels=[dict(id=k, name=v[0]) for k, v in TRIAGE.items()])


@router.post("/review/{code}", status_code=201)
def add_review(code: str, body: Opinion, db: Session = Depends(get_db)):
    """Stores the opinion, then reveals what the models said."""
    a, n = _open(code, db)
    if n >= MAX_REVIEWS:
        raise HTTPException(409, "This check-in already has three opinions.")
    top = ((a.result.get("photo") or {}).get("conditions") or {}).get("top") or []
    level = a.result["plan"]["triage"]["level"]
    r = Review(analysis_id=a.id, reviewer=body.reviewer.strip(), role=body.role, condition=body.condition, level=body.level, note=body.note.strip(),
               model_top=top[0]["id"] if top else None, model_top3=body.condition in [t["id"] for t in top] if top else None, model_level=level)
    db.add(r)
    db.commit()
    return dict(review=_public(r), model=dict(top=top, confident=bool(top) and a.result["photo"]["conditions"]["confident"], level=level, level_name=TRIAGE[level][0]))


@router.get("/models/agreement")
def agreement(db: Session = Depends(get_db)):
    """How often reviewers and models agreed, over all blind reviews. Holds no personal data."""
    rows = [r for r in db.scalars(select(Review)).all() if r.model_top and r.condition not in ("unclear", "other")]
    n = len(rows)
    return dict(reviews=n, same_condition=sum(r.condition == r.model_top for r in rows), in_top3=sum(bool(r.model_top3) for r in rows), same_level=sum(r.level == r.model_level for r in rows),
                by_dermatologists=sum(r.role == "Dermatologist" for r in rows))


class Label(BaseModel):
    text: str = Field(min_length=2, max_length=6000)
    pregnant: bool = False
    sensitive: bool = False
    acne: bool = False


@router.post("/ingredients")
def check_ingredients(body: Label):
    return ingredients.check(body.text, body.pregnant, body.sensitive, body.acne)
