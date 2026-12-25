"""SKINORA API."""
from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from sqlalchemy import text

from . import config
from .acne_model import model_status
from .db import engine, init_db
from .routers import analyses, auth, care, legacy, models
from .vision.models import hub

VERSION = "3.1.0"


@asynccontextmanager
async def lifespan(_: FastAPI):
    init_db()
    yield


app = FastAPI(title="Skinora API", version=VERSION, lifespan=lifespan,
              description="Skin-condition, acne-severity and lesion analysis with explanations, guidance, progress tracking and reports. Educational use only.")
app.add_middleware(CORSMiddleware, allow_origins=config.CORS_ORIGINS, allow_credentials=False, allow_methods=["GET", "POST", "DELETE"], allow_headers=["Authorization", "Content-Type"])


@app.middleware("http")
async def headers(request: Request, call_next):
    r = await call_next(request)
    r.headers["X-Content-Type-Options"] = "nosniff"
    r.headers["Referrer-Policy"] = "no-referrer"
    r.headers["X-Frame-Options"] = "DENY"
    if request.url.path.startswith("/api/") and "/figures/" not in request.url.path:
        r.headers["Cache-Control"] = "no-store"
    return r


for r in (auth.router, analyses.router, care.router, models.router, legacy.router):
    app.include_router(r)


@app.get("/api/health", tags=["service"])
def health():
    with engine.connect() as c:
        c.execute(text("SELECT 1"))
    return {"status": "ok", "version": VERSION, "database": engine.dialect.name, "photo_storage": "opt-in", "acne_model": model_status(), "models": hub.status()}


DIST = Path(__file__).resolve().parents[2] / "frontend" / "dist"


@app.get("/", tags=["service"])
def root():
    """The built web app when it exists, otherwise a status message."""
    if (DIST / "index.html").exists():
        return FileResponse(DIST / "index.html")
    return {"app": "Skinora API", "status": "running", "version": VERSION, "docs": "/docs"}


if DIST.exists():
    from fastapi.staticfiles import StaticFiles

    app.mount("/", StaticFiles(directory=DIST, html=True), name="web")
