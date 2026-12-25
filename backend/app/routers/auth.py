"""Accounts: register, sign in, profile, data export and account deletion."""
from __future__ import annotations

import shutil
import threading
import time
from collections import defaultdict, deque

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, EmailStr, Field, field_validator
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from .. import config
from ..db import User, get_db
from . import care
from ..security import create_token, current_user, hash_password, verify_password

router = APIRouter(prefix="/api", tags=["account"])
_hits: dict[str, deque] = defaultdict(deque)
_lock = threading.Lock()
LIMIT, WINDOW = 10, 300


def throttle(request: Request, email: str) -> None:
    """At most 10 failed sign-ins per address and e-mail in five minutes (single-process memory)."""
    key, t = f"{request.client.host if request.client else '-'}|{email}", time.monotonic()
    with _lock:
        q = _hits[key]
        while q and t - q[0] > WINDOW:
            q.popleft()
        if len(q) >= LIMIT:
            raise HTTPException(429, "Too many attempts. Wait five minutes and try again.")


def record_failure(request: Request, email: str) -> None:
    with _lock:
        _hits[f"{request.client.host if request.client else '-'}|{email}"].append(time.monotonic())


class Register(BaseModel):
    email: EmailStr
    password: str = Field(min_length=8)
    full_name: str = Field("", max_length=120)

    @field_validator("password")
    @classmethod
    def strong(cls, v: str) -> str:
        if len(v.encode()) > 72:
            raise ValueError("Use at most 72 characters.")
        if not (any(c.isalpha() for c in v) and any(c.isdigit() for c in v)):
            raise ValueError("Use at least one letter and one number.")
        return v


class Login(BaseModel):
    email: EmailStr
    password: str


def public(u: User) -> dict:
    return dict(id=u.id, email=u.email, full_name=u.full_name, created_at=u.created_at)


@router.post("/auth/register", status_code=201)
def register(body: Register, db: Session = Depends(get_db)):
    user = User(email=body.email.lower(), full_name=body.full_name.strip(), hashed_password=hash_password(body.password))
    db.add(user)
    try:
        db.commit()
    except IntegrityError:
        db.rollback()
        raise HTTPException(409, "An account with this e-mail already exists.")
    return dict(access_token=create_token(user.id), token_type="bearer", user=public(user))


@router.post("/auth/login")
def login(body: Login, request: Request, db: Session = Depends(get_db)):
    email = body.email.lower()
    throttle(request, email)
    user = db.scalar(select(User).where(User.email == email))
    if not verify_password(body.password, user.hashed_password if user else None):
        record_failure(request, email)
        raise HTTPException(401, "The e-mail or password is wrong.")
    return dict(access_token=create_token(user.id), token_type="bearer", user=public(user))


@router.get("/me")
def me(user: User = Depends(current_user)):
    return public(user)


@router.get("/me/export")
def export(user: User = Depends(current_user), db: Session = Depends(get_db)):
    """Everything stored about the user, except the password hash."""
    return dict(user=public(user), analyses=[dict(id=a.id, created_at=a.created_at, **a.result, reviews=care.state(a.id, db)["reviews"]) for a in user.analyses])


@router.delete("/me", status_code=204)
def delete_me(user: User = Depends(current_user), db: Session = Depends(get_db)):
    shutil.rmtree(config.UPLOAD_DIR / user.id, ignore_errors=True)
    db.delete(user)
    db.commit()
