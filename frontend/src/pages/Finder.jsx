import { useEffect, useRef, useState } from "react";
import L from "leaflet";
import "leaflet/dist/leaflet.css";
import { api } from "../api";

function Map({ centre, rows }) {
  const el = useRef(null);
  useEffect(() => {
    const m = L.map(el.current).setView([centre.lat, centre.lon], 12);
    L.tileLayer("https://tile.openstreetmap.org/{z}/{x}/{y}.png", { maxZoom: 19, attribution: "© OpenStreetMap contributors" }).addTo(m);
    const pts = rows.map((r) => {
      const label = document.createElement("span");
      label.textContent = r.name;
      return L.circleMarker([r.lat, r.lon], { radius: 9, color: "#fff", weight: 2, fillColor: "#38503e", fillOpacity: 1 }).bindPopup(label).addTo(m);
    });
    if (pts.length) m.fitBounds(L.featureGroup(pts).getBounds().pad(0.2), { maxZoom: 14 });
    return () => m.remove();
  }, [centre, rows]);
  return <div className="map" ref={el} aria-label="Map of clinics" />;
}

export default function Finder() {
  const [place, setPlace] = useState("");
  const [km, setKm] = useState(10);
  const [r, setR] = useState(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  async function search(q) {
    setBusy(true);
    setError("");
    try { setR(await api("/dermatologists?radius_km=" + km + "&" + q)); } catch (e) { setError(e.message); }
    setBusy(false);
  }
  const here = () => {
    if (!navigator.geolocation) return setError("Your browser cannot share a location. Type a place instead.");
    navigator.geolocation.getCurrentPosition((p) => search(`lat=${p.coords.latitude.toFixed(3)}&lon=${p.coords.longitude.toFixed(3)}`), () => setError("Location was not shared. Type a place instead."));
  };
  return (
    <div className="columns">
      <section className="panel form">
        <h2>Find a skin clinic</h2>
        <form onSubmit={(e) => { e.preventDefault(); if (place.trim()) search("place=" + encodeURIComponent(place.trim())); }}>
          <label htmlFor="place">City, area or postcode</label>
          <input id="place" className="textinput" value={place} placeholder="Bandra West, Mumbai" onChange={(e) => setPlace(e.target.value)} />
          <label htmlFor="km">Distance</label>
          <select id="km" value={km} onChange={(e) => setKm(+e.target.value)}>{[5, 10, 25, 50].map((x) => <option key={x} value={x}>{x} km</option>)}</select>
          <button className="submit" disabled={busy || !place.trim()}>{busy ? "Searching…" : "Search"}</button>
        </form>
        <button className="link" onClick={here} disabled={busy}>Use my location</button>
        {error && <p className="error" role="alert">{error}</p>}
        {r && (
          <div className="clinics">
            {r.available && r.centre && r.results.length > 0 && <Map centre={r.centre} rows={r.results} />}
            {r.message && <p>{r.message}</p>}
            {r.available && !r.results.length && <p>OpenStreetMap lists no skin clinic here. Google Maps may know more.</p>}
            {r.results.map((x) => (
              <a key={x.name + x.lat} className="clinic" href={x.link} target="_blank" rel="noreferrer">
                <b>{x.name}</b><span>{x.distance_km} km</span>
                <small>{[x.address, x.phone].filter(Boolean).join(" · ") || "Open in maps for details"}</small>
              </a>
            ))}
            <a className="btn btn-outline" href={r.link} target="_blank" rel="noreferrer">Search on Google Maps</a>
          </div>
        )}
      </section>
      <aside className="panel info">
        <h2>When to see a dermatologist</h2>
        <ul>
          <li>A mole or mark changes, bleeds or looks unlike the others.</li>
          <li>A sore has not healed in four weeks.</li>
          <li>Acne is painful, deep or leaving scars.</li>
          <li>A rash spreads, blisters or keeps coming back.</li>
        </ul>
        <div className="callout"><b>Emergency</b><p>Swelling of the face or tongue, or trouble breathing: call 112 in India, or your local emergency number.</p></div>
        <p className="hint">Listings come from OpenStreetMap. SKINORA does not check qualifications.</p>
      </aside>
    </div>
  );
}
