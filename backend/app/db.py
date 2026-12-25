"""Database models. SQLite by default; set DATABASE_URL for PostgreSQL."""
from __future__ import annotations

import uuid
from datetime import datetime, timezone

from sqlalchemy import JSON, Boolean, DateTime, Float, ForeignKey, Integer, String, TypeDecorator, create_engine, event
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, relationship, sessionmaker
from sqlalchemy.pool import StaticPool

from . import config


def make_engine(url: str):
    kw = {}
    if url.startswith("sqlite"):
        kw["connect_args"] = {"check_same_thread": False}
        if url in ("sqlite://", "sqlite:///:memory:"):
            kw["poolclass"] = StaticPool
    eng = create_engine(url, **kw)
    if url.startswith("sqlite"):
        @event.listens_for(eng, "connect")
        def _fk(conn, _):
            conn.execute("PRAGMA foreign_keys=ON")
    return eng


engine = make_engine(config.DATABASE_URL)
SessionLocal = sessionmaker(engine, expire_on_commit=False)


def now() -> datetime:
    return datetime.now(timezone.utc)


def new_id() -> str:
    return str(uuid.uuid4())


class UTC(TypeDecorator):
    """Always returns aware UTC times. SQLite drops the time zone, which would shift times in the browser."""
    impl = DateTime(timezone=True)
    cache_ok = True

    def process_result_value(self, value, _):
        return value.replace(tzinfo=timezone.utc) if value is not None and value.tzinfo is None else value


class Base(DeclarativeBase):
    pass


class User(Base):
    __tablename__ = "users"
    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_id)
    email: Mapped[str] = mapped_column(String(254), unique=True, index=True)
    full_name: Mapped[str] = mapped_column(String(120), default="")
    hashed_password: Mapped[str] = mapped_column(String(100))
    created_at: Mapped[datetime] = mapped_column(UTC, default=now)
    analyses: Mapped[list["Analysis"]] = relationship(back_populates="user", cascade="all, delete-orphan", passive_deletes=True)


class Analysis(Base):
    __tablename__ = "analyses"
    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_id)
    user_id: Mapped[str] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), index=True)
    created_at: Mapped[datetime] = mapped_column(UTC, default=now, index=True)
    skin_type: Mapped[str] = mapped_column(String(20))
    concern_score: Mapped[int] = mapped_column(Integer)
    has_photo: Mapped[bool] = mapped_column(Boolean, default=False)
    photo_saved: Mapped[bool] = mapped_column(Boolean, default=False)
    result: Mapped[dict] = mapped_column(JSON)  # everything shown on the result page, without images
    user: Mapped[User] = relationship(back_populates="analyses")
    observations: Mapped[list["Observation"]] = relationship(cascade="all, delete-orphan", passive_deletes=True)


class Observation(Base):
    """One numeric measurement, used by the progress charts. New attributes need no schema change."""
    __tablename__ = "observations"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    analysis_id: Mapped[str] = mapped_column(ForeignKey("analyses.id", ondelete="CASCADE"), index=True)
    kind: Mapped[str] = mapped_column(String(40), index=True)
    value: Mapped[float] = mapped_column(Float)
    label: Mapped[str | None] = mapped_column(String(80), nullable=True)
    confidence: Mapped[float | None] = mapped_column(Float, nullable=True)


class Share(Base):
    """A private link through which one doctor can give a second opinion on one check-in."""
    __tablename__ = "shares"
    code: Mapped[str] = mapped_column(String(64), primary_key=True)
    analysis_id: Mapped[str] = mapped_column(ForeignKey("analyses.id", ondelete="CASCADE"), unique=True, index=True)
    created_at: Mapped[datetime] = mapped_column(UTC, default=now)
    expires_at: Mapped[datetime] = mapped_column(UTC)


class Review(Base):
    """A second opinion, given before the reviewer saw the result of the models."""
    __tablename__ = "reviews"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    analysis_id: Mapped[str] = mapped_column(ForeignKey("analyses.id", ondelete="CASCADE"), index=True)
    created_at: Mapped[datetime] = mapped_column(UTC, default=now)
    reviewer: Mapped[str] = mapped_column(String(120))
    role: Mapped[str] = mapped_column(String(30))
    condition: Mapped[str] = mapped_column(String(40))
    level: Mapped[str] = mapped_column(String(20))
    note: Mapped[str] = mapped_column(String(1000), default="")
    model_top: Mapped[str | None] = mapped_column(String(40), nullable=True)
    model_top3: Mapped[bool | None] = mapped_column(Boolean, nullable=True)
    model_level: Mapped[str] = mapped_column(String(20))


def init_db() -> None:
    Base.metadata.create_all(engine)


def get_db():
    with SessionLocal() as s:
        yield s


__all__ = ["Analysis", "Base", "Observation", "Review", "Share", "Session", "SessionLocal", "User", "engine", "get_db", "init_db", "now"]
