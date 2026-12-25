import { useEffect, useRef, useState } from "react";
import L from "leaflet";
import "leaflet/dist/leaflet.css";
import { Doctor, NoMap, Online, PlaceForm, RankNote, useNearby } from "../ui/Nearby";
import { Note, Skeleton } from "../ui/bits";

function Map({ centre, rows, active }) {
  const el = useRef(null), pins = useRef([]);
  useEffect(() => {
    const m = L.map(el.current, { scrollWheelZoom: false }).setView([centre.lat, centre.lon], 12);
    L.tileLayer("https://tile.openstreetmap.org/{z}/{x}/{y}.png", { maxZoom: 19, attribution: "© OpenStreetMap contributors" }).addTo(m);
    pins.current = rows.map((r, i) => {
      const s = document.createElement("span");
      s.textContent = r.name;
      return L.marker([r.lat, r.lon], { icon: L.divIcon({ className: "pin" + (i ? "" : " top"), html: String(i + 1), iconSize: [32, 32] }), title: r.name }).bindPopup(s).addTo(m);
    });
    if (rows.length) m.fitBounds(L.featureGroup(pins.current).getBounds().pad(0.2), { maxZoom: 14 });
    return () => m.remove();
  }, [centre, rows]);
  useEffect(() => { pins.current[active]?.openPopup(); }, [active]);
  return <div className="map" ref={el} role="region" aria-label="Map of the places listed" />;
}

export default function Clinics() {
  const [km, setKm] = useState(10), [level, setLevel] = useState("clinic"), [active, setActive] = useState(null);
  const n = useNearby(level, km), has = n.r?.available && n.r.results.length > 0;
  return (
    <>
      <header className="pagehead"><div><h1>Dermatologists near you</h1><p>Suggestions with the reason behind each one.</p></div>
        <div className="toggle" role="group" aria-label="How soon">{[["clinic", "Planned visit"], ["urgent", "Need help today"]].map(([k, t]) => <button key={k} aria-pressed={level === k} onClick={() => setLevel(k)}>{t}</button>)}</div></header>
      <PlaceForm n={n}><select aria-label="Distance" value={km} onChange={(e) => setKm(+e.target.value)}>{[5, 10, 25, 50].map((x) => <option key={x} value={x}>Within {x} km</option>)}</select></PlaceForm>
      {level === "urgent" && <Note tone="bad">Trouble breathing, or swelling of the face or tongue? Call 112 now. Do not search first.</Note>}
      {n.error && <Note tone="bad">{n.error}</Note>}
      {n.busy && !n.r && <Skeleton h={420} />}
      {n.r && !has && <NoMap r={n.r} />}
      {has && <div className="clinicgrid"><div><ol className="doctors list">{n.r.results.map((d, i) => <Doctor key={d.name + d.lat} d={d} rank={i + 1} first={i === 0} onMouseEnter={() => setActive(i)} />)}</ol></div><Map centre={n.r.centre} rows={n.r.results} active={active} /></div>}
      {has && <RankNote />}
      {n.r?.online && <Online o={n.r.online} />}
      <section className="signs">
        <h2>See a dermatologist when</h2>
        <ul><li>a mole or mark changes, bleeds or looks unlike your others</li><li>a sore has not healed in four weeks</li><li>acne is painful, deep or leaving scars</li><li>a rash spreads, blisters or keeps coming back</li></ul>
        <p><b>Swelling of the face or tongue, or trouble breathing, is an emergency.</b> Call 112 in India, or your local emergency number.</p>
      </section>
      <p className="disclaimer">Listings come from OpenStreetMap, where volunteers keep them up to date. Call before you travel.</p>
    </>
  );
}
