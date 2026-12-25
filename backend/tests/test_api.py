"""API tests: accounts, privacy between users, assessments, reports and model endpoints."""
import json

import pytest

from .conftest import models_installed

FORM = dict(skin_type="Combination", age_range="18–25", concerns='["Acne & blemishes"]', sensitivity="Sometimes", severity=2)


def post(client, photo=None, headers=None, ctype="image/jpeg", **extra):
    files = {"photo": ("p.jpg", photo, ctype)} if photo is not None else None
    return client.post("/api/analyze", data={**FORM, **extra}, files=files, headers=headers or {})


def test_health(client):
    r = client.get("/api/health").json()
    assert r["status"] == "ok" and set(r["models"]) == {"conditions", "acne", "lesions"}


def test_security_headers(client):
    r = client.get("/api/health")
    assert r.headers["x-content-type-options"] == "nosniff" and r.headers["cache-control"] == "no-store"


def test_term1_endpoints_still_work(client):
    assert len(client.get("/api/model-status").json()["classes"]) == 4
    r = client.get("/api/model-evaluation", params=dict(experiment_id="e4_focal_loss")).json()
    assert r["available"] and r["split_sizes"]["total"] == 1457
    assert client.get("/api/model-evaluation/confusion-matrix", params=dict(experiment_id="../..")).status_code == 400


# Accounts
def test_register_login_me(client):
    body = dict(email="Asha@Example.com", password="skin1234", full_name="Asha")
    assert client.post("/api/auth/register", json=body).status_code == 201
    assert client.post("/api/auth/register", json={**body, "email": "asha@example.com"}).status_code == 409
    r = client.post("/api/auth/login", json=dict(email="asha@example.com", password="skin1234"))
    me = client.get("/api/me", headers={"Authorization": "Bearer " + r.json()["access_token"]}).json()
    assert me["full_name"] == "Asha" and "hashed_password" not in me


@pytest.mark.parametrize("pw", ["short1", "onlyletters", "12345678", "a1" * 40])
def test_weak_password_rejected(client, pw):
    assert client.post("/api/auth/register", json=dict(email="w@example.com", password=pw)).status_code == 422


def test_bad_email_rejected(client):
    assert client.post("/api/auth/register", json=dict(email="nope", password="skin1234")).status_code == 422


def test_login_errors_do_not_reveal_accounts(client, account):
    email = client.get("/api/me", headers=account).json()["email"]
    a = client.post("/api/auth/login", json=dict(email=email, password="wrong999"))
    b = client.post("/api/auth/login", json=dict(email="nobody@example.com", password="wrong999"))
    assert a.status_code == b.status_code == 401 and a.json() == b.json()


def test_login_throttled(client):
    codes = [client.post("/api/auth/login", json=dict(email="t@example.com", password="x")).status_code for _ in range(12)]
    assert codes[0] == 401 and codes[-1] == 429


def test_forged_and_missing_tokens(client):
    import jwt
    assert client.get("/api/me").status_code == 401
    bad = jwt.encode({"sub": "x"}, "another-key-that-is-long-enough-to-sign", algorithm="HS256")
    none = jwt.encode({"sub": "x"}, None, algorithm="none")
    for t in (bad, none, "garbage"):
        assert client.get("/api/me", headers={"Authorization": "Bearer " + t}).status_code == 401


# Assessments
def test_questionnaire_only(client):
    r = post(client).json()
    assert r["saved"] is False and r["photo"] is None and len(r["plan"]["routine"]["morning"]) == 3


@pytest.mark.parametrize("change,code", [(dict(skin_type="Purple"), 422), (dict(concerns="not json"), 422), (dict(concerns='{"a":1}'), 422)])
def test_invalid_answers(client, change, code):
    assert post(client, **change).status_code == code


@pytest.mark.parametrize("data,ctype,code", [(b"text", "text/plain", 415), (b"not an image", "image/jpeg", 400), (b"", "image/png", 400), (b"0" * (8 * 1024 * 1024 + 2), "image/png", 413)])
def test_bad_uploads(client, data, ctype, code):
    assert post(client, data, ctype=ctype).status_code == code


def test_history_needs_sign_in(client):
    for path in ("/api/assessments", "/api/progress", "/api/me/export"):
        assert client.get(path).status_code == 401


def test_save_list_read_report_delete(client, account):
    aid = post(client, headers=account).json()["id"]
    assert [x["id"] for x in client.get("/api/assessments", headers=account).json()] == [aid]
    assert client.get(f"/api/assessments/{aid}", headers=account).json()["plan"]["triage"]["level"] == "routine"
    pdf = client.get(f"/api/assessments/{aid}/report.pdf", params=dict(tz="Asia/Kolkata"), headers=account)
    assert pdf.content.startswith(b"%PDF") and pdf.headers["content-type"] == "application/pdf"
    assert client.delete(f"/api/assessments/{aid}", headers=account).status_code == 204
    assert client.get(f"/api/assessments/{aid}", headers=account).status_code == 404


def test_times_carry_a_time_zone(client, account):
    aid = post(client, headers=account).json()["id"]
    assert client.get(f"/api/assessments/{aid}", headers=account).json()["created_at"].endswith(("Z", "+00:00"))


def test_users_cannot_see_each_other(client, account):
    aid = post(client, headers=account).json()["id"]
    r = client.post("/api/auth/register", json=dict(email="other@example.com", password="skin1234"))
    other = {"Authorization": "Bearer " + r.json()["access_token"]}
    assert client.get("/api/assessments", headers=other).json() == []
    for method, path in (("GET", ""), ("DELETE", ""), ("GET", "/report.pdf")):
        assert client.request(method, f"/api/assessments/{aid}{path}", headers=other).status_code == 404


def test_progress_series(client, account):
    for s in (4, 2):
        post(client, headers=account, severity=s)
    p = client.get("/api/progress", headers=account).json()["concern"]
    assert [x["value"] for x in p["points"]] == [4, 2] and p["change"] == -2


def test_photo_storage_is_opt_in(client, account, skin_photo):
    from app import config
    uid = client.get("/api/me", headers=account).json()["id"]
    a = post(client, skin_photo, account).json()
    assert not a["photo_saved"] and not (config.UPLOAD_DIR / uid).exists()
    b = post(client, skin_photo, account, save_photo="true").json()
    assert b["photo_saved"] and list((config.UPLOAD_DIR / uid / b["id"]).glob("*.jpg"))
    assert "view" in client.get(f"/api/assessments/{b['id']}", headers=account).json()["images"]
    assert client.delete("/api/me", headers=account).status_code == 204
    assert not (config.UPLOAD_DIR / uid).exists() and client.get("/api/me", headers=account).status_code == 401


def test_export_has_no_password(client, account):
    post(client, headers=account)
    raw = json.dumps(client.get("/api/me/export", headers=account).json())
    assert "password" not in raw and '"analyses"' in raw


def test_clinic_search_falls_back_to_maps_link(client):
    r = client.get("/api/dermatologists", params=dict(place="Bandra & Mumbai")).json()
    assert r["available"] is False and r["link"].endswith("Bandra+%26+Mumbai")
    assert client.get("/api/dermatologists").status_code == 422


def test_condition_library(client):
    r = client.get("/api/conditions").json()
    assert len(r["items"]) == 17 and all(x["about"] and x["level"] for x in r["items"]) and r["sources"]


def test_figure_path_is_safe(client):
    for n in ("..%2F..%2Fsecret.png", "x.txt", "none.png"):
        assert client.get("/api/models/figures/" + n).status_code == 404


def test_photo_result_structure(client, skin_photo):
    if not models_installed():
        pytest.skip("trained models not installed")
    r = post(client, skin_photo).json()
    c = r["photo"]["conditions"]
    assert len(c["top"]) == 3 and c["top"][0]["probability"] >= c["top"][1]["probability"]
    assert r["photo"]["face_found"] is False and r["photo"]["acne"] is None
    assert r["images"]["condition_heatmap"].startswith("data:image/jpeg;base64,")


def test_clinic_search_parses_map_data(client, monkeypatch):
    import httpx

    from app import config
    from app.services import finder

    def reply(request):
        if "nominatim" in request.url.host:
            return httpx.Response(200, json=[dict(lat="19.06", lon="72.83")])
        return httpx.Response(200, json=dict(elements=[
            dict(type="node", lat=19.10, lon=72.83, tags=dict(name="Far Skin Clinic")),
            dict(type="way", center=dict(lat=19.061, lon=72.83), tags={"name": "Near Skin Clinic", "addr:street": "Hill Road"}),
            dict(type="node", lat=19.2, lon=72.8, tags=dict(name="far skin clinic")), dict(type="node", lat=19.0, lon=72.8, tags={})]))

    real = httpx.AsyncClient
    monkeypatch.setattr(config, "FINDER_ENABLED", True)
    monkeypatch.setattr(finder.httpx, "AsyncClient", lambda **k: real(transport=httpx.MockTransport(reply)))
    r = client.get("/api/dermatologists", params=dict(place="Bandra")).json()
    assert [x["name"] for x in r["results"]] == ["Near Skin Clinic", "Far Skin Clinic"] and r["results"][0]["distance_km"] == 0.1
