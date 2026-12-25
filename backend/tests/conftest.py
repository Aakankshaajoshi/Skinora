"""Shared fixtures. Every run uses a temporary database and upload folder."""
import os
import sys
import tempfile
from pathlib import Path

TMP = Path(tempfile.mkdtemp(prefix="skinora-test-"))
os.environ["DATABASE_URL"] = "sqlite://"
os.environ["SKINORA_UPLOAD_DIR"] = str(TMP / "uploads")
os.environ["SECRET_KEY"] = "test-key-used-only-by-the-test-suite-000000"
os.environ["FINDER_ENABLED"] = "0"
os.environ.setdefault("MPLCONFIGDIR", str(TMP))

BACKEND = Path(__file__).resolve().parents[1]
for p in (BACKEND.parent, BACKEND):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import io

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image


@pytest.fixture(scope="session")
def client():
    from app.main import app
    with TestClient(app) as c:
        yield c


@pytest.fixture
def account(client):
    """A fresh signed-in user: returns the auth header."""
    import uuid
    r = client.post("/api/auth/register", json=dict(email=f"{uuid.uuid4().hex}@example.com", password="skin1234", full_name="Test User"))
    assert r.status_code == 201
    return {"Authorization": "Bearer " + r.json()["access_token"]}


@pytest.fixture(scope="session")
def skin_photo() -> bytes:
    """Synthetic skin-coloured texture. Contains no real person."""
    rng = np.random.default_rng(0)
    a = np.full((480, 480, 3), (205, 160, 135), np.float32) + rng.normal(0, 14, (480, 480, 1))
    buf = io.BytesIO()
    Image.fromarray(a.clip(0, 255).astype(np.uint8)).save(buf, "JPEG", quality=95)
    return buf.getvalue()


def models_installed() -> bool:
    from app.vision.models import hub
    return all(v["available"] for v in hub.status().values())


needs_models = pytest.mark.skipif("not __import__('tests.conftest', fromlist=['x']).models_installed()", reason="trained models not installed")
