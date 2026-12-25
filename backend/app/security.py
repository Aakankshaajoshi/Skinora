"""Password hashing (bcrypt) and signed access tokens (JWT, HS256)."""
from __future__ import annotations

from datetime import timedelta

import bcrypt
import jwt
from fastapi import Depends, HTTPException
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy.orm import Session

from . import config
from .db import User, get_db, now

bearer = HTTPBearer(auto_error=False)
_DUMMY = bcrypt.hashpw(b"timing-equaliser", bcrypt.gensalt())


def hash_password(password: str) -> str:
    return bcrypt.hashpw(password.encode(), bcrypt.gensalt()).decode()


def verify_password(password: str, hashed: str | None) -> bool:
    """Always runs bcrypt, so response time does not show whether the account exists."""
    raw = password.encode()
    ok = bcrypt.checkpw(raw, hashed.encode() if hashed else _DUMMY) if len(raw) <= 72 else False
    return ok and hashed is not None


def create_token(user_id: str) -> str:
    t = now()
    return jwt.encode({"sub": user_id, "iat": t, "exp": t + timedelta(minutes=config.TOKEN_MINUTES)}, config.SECRET_KEY, algorithm="HS256")


def current_user_optional(cred: HTTPAuthorizationCredentials | None = Depends(bearer), db: Session = Depends(get_db)) -> User | None:
    if cred is None:
        return None
    try:
        sub = jwt.decode(cred.credentials, config.SECRET_KEY, algorithms=["HS256"])["sub"]
    except (jwt.PyJWTError, KeyError):
        raise HTTPException(401, "Your session has expired. Please sign in again.")
    user = db.get(User, sub)
    if user is None:
        raise HTTPException(401, "Your session has expired. Please sign in again.")
    return user


def current_user(user: User | None = Depends(current_user_optional)) -> User:
    if user is None:
        raise HTTPException(401, "Please sign in.")
    return user
