"""Dermatologist ranking, second opinions and the ingredient checker."""
from datetime import timedelta

import pytest

from app.services import finder, ingredients
from tests.conftest import models_installed


def checkin(client, account, photo, keep=True):
    r = client.post("/api/analyze", headers=account, data=dict(skin_type="Oily", save_photo=str(keep).lower()), files=dict(photo=("a.jpg", photo, "image/jpeg")))
    assert r.status_code == 200
    return r.json()


OPINION = dict(reviewer="Dr Test", role="Dermatologist", condition="psoriasis", level="clinic", note="Scaly edge.")


def test_specialist_first_for_a_normal_result():
    a, why = finder.score("specialist", 4, {}, "clinic")
    b, _ = finder.score("hospital", 1, {"emergency": "yes"}, "clinic")
    assert a > b and why[0] == "Listed as a dermatology practice"


@pytest.mark.parametrize("level", ["urgent", "emergency"])
def test_hospital_first_when_help_is_needed_today(level):
    assert finder.score("hospital", 6, {"emergency": "yes"}, level)[0] > finder.score("specialist", 1, {"phone": "1"}, level)[0]


def test_nearer_wins_when_all_else_is_equal():
    assert finder.score("skin", 1, {}, None)[0] > finder.score("skin", 9, {}, None)[0]


def test_unrelated_places_are_not_listed():
    assert finder.classify({"name": "City Dental Clinic", "amenity": "clinic"}) is None
    assert finder.classify({"name": "Foxskin Leather"}) is None
    assert finder.classify({"name": "Dr Rao", "healthcare:speciality": "dermatology"}) == "specialist"


def test_second_map_server_is_tried(client, monkeypatch):
    import httpx

    from app import config

    def reply(request):
        if "overpass-api.de" in request.url.host:
            return httpx.Response(504)
        return httpx.Response(200, json=dict(elements=[dict(type="node", lat=19.06, lon=72.83, tags={"name": "Skin Care", "website": "javascript:alert(1)"})]))

    real = httpx.AsyncClient
    monkeypatch.setattr(config, "FINDER_ENABLED", True)
    monkeypatch.setattr(finder.httpx, "AsyncClient", lambda **k: real(transport=httpx.MockTransport(reply)))
    r = client.get("/api/dermatologists", params=dict(lat=19.06, lon=72.83, level="clinic")).json()
    assert r["results"][0]["name"] == "Skin Care" and r["results"][0]["website"] is None and r["results"][0]["reasons"]


def test_each_model_shows_its_own_vote(client, skin_photo):
    if not models_installed():
        pytest.skip("trained models not installed")
    d = client.post("/api/analyze", data=dict(skin_type="Oily"), files=dict(photo=("a.jpg", skin_photo, "image/jpeg"))).json()["photo"]["conditions"]["detail"]
    assert [x["model"] for x in d] == ["ResNet50", "EfficientNetV2-S", "TinyViT-21M"]
    assert all(len(x["top"]) == 3 and x["ms"] >= 0 for x in d) and abs(sum(x["weight"] for x in d) - 1) < 1e-6


def test_review_is_blind_and_anonymous(client, account, skin_photo):
    aid = checkin(client, account, skin_photo)["id"]
    code = client.post(f"/api/assessments/{aid}/share", headers=account).json()["code"]
    r = client.get("/api/review/" + code)
    raw = r.text
    assert r.status_code == 200 and r.json()["image"]
    assert "probability" not in raw and "Test User" not in raw and "example.com" not in raw and "heatmap" not in raw
    done = client.post("/api/review/" + code, json=OPINION).json()
    assert done["review"]["condition_name"] == "Psoriasis" and "top" in done["model"]
    mine = client.get(f"/api/assessments/{aid}", headers=account).json()
    assert mine["reviews"][0]["note"] == "Scaly edge." and mine["share"]["code"] == code
    assert client.get(f"/api/assessments/{aid}/report.pdf", headers=account).content[:4] == b"%PDF"
    assert "Dr Test" in client.get("/api/me/export", headers=account).text


def test_share_needs_owner_and_photo(client, account, skin_photo):
    kept = checkin(client, account, skin_photo)["id"]
    dropped = checkin(client, account, skin_photo, keep=False)["id"]
    assert client.post(f"/api/assessments/{dropped}/share", headers=account).status_code == 409
    assert client.post(f"/api/assessments/{kept}/share").status_code == 401
    import uuid
    t = client.post("/api/auth/register", json=dict(email=f"{uuid.uuid4().hex}@example.com", password="skin1234")).json()["access_token"]
    assert client.post(f"/api/assessments/{kept}/share", headers={"Authorization": "Bearer " + t}).status_code == 404


def test_closed_expired_and_full_links(client, account, skin_photo):
    from app.db import SessionLocal, Share, now

    aid = checkin(client, account, skin_photo)["id"]
    url = f"/api/assessments/{aid}/share"
    code = client.post(url, headers=account).json()["code"]
    assert client.post("/api/review/" + code, json={**OPINION, "condition": "nonsense"}).status_code == 422
    for _ in range(3):
        assert client.post("/api/review/" + code, json=OPINION).status_code == 201
    assert client.post("/api/review/" + code, json=OPINION).status_code == 409
    new = client.post(url, headers=account).json()["code"]
    assert client.get("/api/review/" + code).status_code == 404 and client.get("/api/review/" + new).status_code == 200
    with SessionLocal() as s:
        s.get(Share, new).expires_at = now() - timedelta(minutes=1)
        s.commit()
    assert client.get("/api/review/" + new).status_code == 404
    client.post(url, headers=account)
    assert client.delete(url, headers=account).status_code == 204
    assert client.get("/api/assessments/" + aid, headers=account).json()["share"] is None
    assert client.delete("/api/assessments/" + aid, headers=account).status_code == 204


def test_agreement_counts_hold_no_names(client):
    r = client.get("/api/models/agreement")
    assert r.status_code == 200 and "Dr Test" not in r.text and r.json()["reviews"] >= r.json()["same_condition"]


def level_of(text, **k):
    return ingredients.check(text, **k)["level"]


def test_retinoid_depends_on_pregnancy():
    assert level_of("Aqua, Retinol, Glycerin") == "care"
    assert level_of("Aqua, Retinol, Glycerin", pregnant=True) == "stop"


@pytest.mark.parametrize("text", ["Hydroquinone, Tretinoin, Mometasone Furoate", "Clobetasol Propionate 0.05%", "Mercurous chloride"])
def test_risky_creams_are_stopped(text):
    assert level_of(text) == "stop"


def test_label_parsing():
    r = ingredients.check("Ingredients: Aqua, 1,2-Hexanediol, Ceramide NP, Ceramides, Parfum, Salicylic Acid, Retinol", sensitive=True)
    names = [x["name"] for x in r["items"]]
    assert "1,2-Hexanediol" in r["unknown"] and "Ceramides" in names and "Fragrance" in names and len(r["clashes"]) == 1
    assert "Alcohol" not in str(ingredients.check("Cetyl Alcohol, Cetearyl Alcohol")["items"])
    assert ingredients.check("xyz")["level"] == "none"
