"""Finds and ranks dermatologists near a place, using OpenStreetMap (Nominatim and Overpass).

OpenStreetMap holds no ratings, so nothing here claims that one doctor is better than another. The ranking
uses facts only: what the place is listed as, how far away it is, how it can be reached, and how urgent the result was.
"""
from __future__ import annotations

import math
import re
from urllib.parse import quote_plus, urlsplit

import httpx

from .. import config

HEADERS = {"User-Agent": f"SKINORA/3.1 ({config.CONTACT})"}
NOMINATIM = "https://nominatim.openstreetmap.org"
OVERPASS = ("https://overpass-api.de/api/interpreter", "https://overpass.private.coffee/api/interpreter")
TELE = dict(name="eSanjeevani OPD", link="https://esanjeevani.mohfw.gov.in", note="Free online consultations by the Government of India. Whether a skin specialist is available depends on your state.")
SAME_DAY = ("urgent", "emergency")


def maps_link(text: str) -> str:
    return "https://www.google.com/maps/search/?api=1&query=" + quote_plus(text)


def _km(a, b, c, d) -> float:
    p = math.radians
    h = math.sin(p(c - a) / 2) ** 2 + math.cos(p(a)) * math.cos(p(c)) * math.sin(p(d - b) / 2) ** 2
    return 12742 * math.asin(math.sqrt(h))


def classify(tags: dict) -> str | None:
    """specialist: listed as dermatology. skin: the name says so. hospital: general hospital."""
    if re.search("dermatolog", tags.get("healthcare:speciality", ""), re.I):
        return "specialist"
    if re.search(r"\bskin|derma|cutis", tags.get("name", ""), re.I):
        return "skin"
    return "hospital" if "hospital" in (tags.get("amenity"), tags.get("healthcare")) else None


def score(kind: str, km: float, tags: dict, level: str | None) -> tuple[float, list[str]]:
    """Points and the plain reasons behind them. Distance costs points gradually: 30 at the door, 15 at 5 km."""
    why, s = [], 30 / (1 + km / 5)
    if level in SAME_DAY:
        s += {"hospital": 60, "specialist": 15, "skin": 10}[kind]
        if tags.get("emergency") == "yes":
            s += 25
            why.append("Has an emergency department")
        elif kind == "hospital":
            why.append("Hospital, can see you the same day more often than a clinic")
    else:
        s += {"specialist": 60, "skin": 45, "hospital": 12}[kind]
    if kind == "specialist":
        why.append("Listed as a dermatology practice")
    elif kind == "skin":
        why.append("Name says it treats skin")
    elif level not in SAME_DAY:
        why.append("General hospital, ask for the skin department")
    if km <= 3:
        why.append("Close to you")
    if tags.get("phone") or tags.get("contact:phone"):
        s += 8
        why.append("Phone number listed")
    if tags.get("opening_hours"):
        s += 4
    return round(s, 1), why


def _site(tags: dict) -> str | None:
    u = tags.get("website") or tags.get("contact:website")
    return u if u and urlsplit(u).scheme in ("http", "https") else None


def _query(lat: float, lon: float, m: int) -> str:
    near = f"(around:{m},{lat},{lon})"
    return (f'[out:json][timeout:18];(nwr{near}["healthcare:speciality"~"dermatolog",i];'
            f'nwr{near}["amenity"~"^(doctors|clinic|hospital)$"]["name"~"skin|derma|cutis",i];'
            f'nwr{near}["healthcare"]["name"~"skin|derma|cutis",i];);out center 80;'
            f'nwr{near}["amenity"="hospital"]["name"];out center 60;')


async def _overpass(c: httpx.AsyncClient, q: str) -> list[dict]:
    """Tries the main public server, then a second one, because free servers are often busy."""
    err: Exception | None = None
    for url in OVERPASS:
        try:
            r = await c.post(url, data={"data": q})
            r.raise_for_status()
            return r.json().get("elements", [])
        except (httpx.HTTPError, ValueError) as e:
            err = e
    raise err or ValueError("no server")


async def search(place: str | None, lat: float | None, lon: float | None, radius_km: int = 10, level: str | None = None) -> dict:
    what = "hospital emergency" if level in SAME_DAY else "dermatologist"
    out = dict(available=False, link=maps_link(f"{what} near {place}" if place else f"{what} near {lat},{lon}"), centre=None, place=place, radius_km=radius_km,
               results=[], online=TELE, attribution="© OpenStreetMap contributors")
    if not config.FINDER_ENABLED:
        return out
    try:
        async with httpx.AsyncClient(timeout=20, headers=HEADERS) as c:
            if place:
                r = await c.get(NOMINATIM + "/search", params=dict(q=place, format="json", limit=1))
                r.raise_for_status()
                hits = r.json()
                if not hits:
                    return {**out, "message": "That place was not found. Try a nearby city or postcode."}
                lat, lon = float(hits[0]["lat"]), float(hits[0]["lon"])
            seen, rows = set(), []
            for e in await _overpass(c, _query(lat, lon, radius_km * 1000)):
                t, p = e.get("tags", {}), e.get("center", e)
                name, kind = t.get("name"), classify(t)
                if not name or not kind or "lat" not in p or name.lower() in seen:
                    continue
                seen.add(name.lower())
                km = _km(lat, lon, p["lat"], p["lon"])
                s, why = score(kind, km, t, level)
                rows.append(dict(name=name, kind=kind, lat=p["lat"], lon=p["lon"], distance_km=round(km, 1), score=s, reasons=why,
                                 address=", ".join(t[k] for k in ("addr:housenumber", "addr:street", "addr:suburb", "addr:city") if k in t) or None,
                                 phone=t.get("phone") or t.get("contact:phone"), website=_site(t), hours=t.get("opening_hours"),
                                 link=maps_link(f"{name} {p['lat']},{p['lon']}")))
            rows.sort(key=lambda x: (-x["score"], x["distance_km"]))
            hospitals = [x for x in rows if x["kind"] == "hospital"][:10 if level in SAME_DAY else 5]
            rows = [x for x in rows if x["kind"] != "hospital" or x in hospitals]
            return {**out, "available": True, "centre": dict(lat=lat, lon=lon), "results": rows[:25]}
    except (httpx.HTTPError, ValueError, KeyError):
        return {**out, "message": "The map service did not answer. Use the Google Maps link instead."}
