"""Application settings, read from environment variables (see .env.example)."""
from __future__ import annotations

import os
import secrets
from pathlib import Path

BACKEND = Path(__file__).resolve().parent.parent
DATABASE_URL = os.getenv("DATABASE_URL", f"sqlite:///{BACKEND / 'skinora.db'}")
MODEL_DIR = Path(os.getenv("SKINORA_MODEL_DIR", BACKEND / "models" / "skin"))
UPLOAD_DIR = Path(os.getenv("SKINORA_UPLOAD_DIR", BACKEND / "uploads"))
TOKEN_MINUTES = int(os.getenv("ACCESS_TOKEN_MINUTES", "720"))
CORS_ORIGINS = [o.strip() for o in os.getenv(
    "CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173,http://localhost:4173,http://127.0.0.1:4173").split(",") if o.strip()]
MAX_IMAGE_BYTES = 8 * 1024 * 1024
MAX_IMAGE_PIXELS = 40_000_000
FINDER_ENABLED = os.getenv("FINDER_ENABLED", "1") == "1"
CONTACT = os.getenv("FINDER_CONTACT", "skinora-student-project")


def _secret() -> str:
    """Use SECRET_KEY when set; otherwise create one per installation so no default ever ships in code."""
    if os.getenv("SECRET_KEY"):
        return os.environ["SECRET_KEY"]
    path = BACKEND / ".secret_key"
    if not path.exists():
        path.write_text(secrets.token_urlsafe(48))
        path.chmod(0o600)
    return path.read_text().strip()


SECRET_KEY = _secret()
