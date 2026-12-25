import { useCallback, useEffect, useRef, useState } from "react";
import { Check, ExternalLink, Globe, LocateFixed, MapPin, Navigation, Phone, Search, Video } from "lucide-react";
import { api } from "../api";
import { read, write } from "../store";
import { Note, Skeleton } from "./bits";

const KIND = { specialist: "Dermatology practice", skin: "Skin clinic", hospital: "Hospital" };

/** Search state shared by the result page and the full dermatologist page. The last place is remembered on this device only. */
export function useNearby(level, km = 10) {
  const [place, setPlace] = useState(() => read("area", "")), [r, setR] = useState(null), [busy, setBusy] = useState(false), [error, setError] = useState("");
  const last = useRef("");
  const run = useCallback(async (q) => {
    last.current = q; setBusy(true); setError("");
    try { const x = await api(`/dermatologists?radius_km=${km}${level ? "&level=" + level : ""}&${q}`); if (last.current === q) setR(x); } catch (e) { setError(e.message); }
    setBusy(false);
  }, [level, km]);
  const byPlace = useCallback((p) => { if (!p.trim()) return; write("area", p.trim()); run("place=" + encodeURIComponent(p.trim())); }, [run]);
  const here = () => {
    if (!navigator.geolocation) return setError("This browser cannot share a location. Type a place instead.");
    navigator.geolocation.getCurrentPosition((p) => run(`lat=${p.coords.latitude.toFixed(3)}&lon=${p.coords.longitude.toFixed(3)}`), () => setError("Your location was not shared. Type a place instead."));
  };
  useEffect(() => { if (last.current) run(last.current); else if (read("area", "")) byPlace(read("area", "")); }, [run, byPlace]);
  return { place, setPlace, r, busy, error, byPlace, here };
}

export function PlaceForm({ n, children }) {
  return (
    <form className="searchbar" onSubmit={(e) => { e.preventDefault(); n.byPlace(n.place); }}>
      <label className="search"><Search size={19} aria-hidden="true" /><input aria-label="City, area or postcode" placeholder="City, area or postcode" value={n.place} onChange={(e) => n.setPlace(e.target.value)} /></label>
      {children}
      <button className="btn" disabled={n.busy || !n.place.trim()}>{n.busy ? "Searching" : "Search"}</button>
      <button type="button" className="btn ghost" disabled={n.busy} onClick={n.here}><LocateFixed size={18} />Near me</button>
    </form>
  );
}

export function Doctor({ d, rank, first, ...rest }) {
  return (
    <li className={"doctor" + (first ? " first" : "")} {...rest}>
      {first && <span className="pick">Suggested first</span>}
      <header><span className="rank" aria-hidden="true">{rank}</span><div><h3>{d.name}</h3><p>{KIND[d.kind]}, {d.distance_km} km away</p></div></header>
      <ul>{d.reasons.map((x) => <li key={x}><Check size={15} strokeWidth={3} aria-hidden="true" />{x}</li>)}</ul>
      {(d.address || d.hours) && <p className="muted">{[d.address, d.hours].filter(Boolean).join(". Open: ")}</p>}
      <div className="actions">
        {d.phone && <a className="btn small" href={"tel:" + d.phone.split(/[;,]/)[0]}><Phone size={16} />Call</a>}
        <a className="btn small ghost" href={d.link} target="_blank" rel="noreferrer"><Navigation size={16} />Directions</a>
        {d.website && <a className="btn small ghost" href={d.website} target="_blank" rel="noreferrer"><Globe size={16} />Website</a>}
      </div>
    </li>
  );
}

export function NoMap({ r }) {
  return (
    <div className="nomap">
      <p>{r.message || "OpenStreetMap lists no skin clinic or hospital here. Google Maps may know more."}</p>
      <a className="btn" href={r.link} target="_blank" rel="noreferrer">Search on Google Maps<ExternalLink size={17} /></a>
    </div>
  );
}

export const Online = ({ o }) => <p className="online"><Video size={22} aria-hidden="true" /><span><b>See a doctor online</b>{o.note}</span><a className="btn small ghost" href={o.link} target="_blank" rel="noreferrer">Open {o.name}<ExternalLink size={15} /></a></p>;
export const RankNote = () => <p className="muted">OpenStreetMap has no ratings, so this order does not say who is the better doctor. It uses the type of practice, distance, contact details and how soon you should be seen. SKINORA does not check qualifications.</p>;

/** Three suggestions on the result page, ranked for the urgency of this result. */
export default function Nearby({ level }) {
  const n = useNearby(level), soon = ["urgent", "emergency"].includes(level), top = n.r?.results.slice(0, 3) || [];
  return (
    <section className="nearby" id="doctors" aria-labelledby="nearby-h">
      <div className="sectionhead"><h2 id="nearby-h"><MapPin size={24} aria-hidden="true" />{soon ? "Where to go today" : "Dermatologists near you"}</h2>{top.length > 0 && <a className="textlink" href="#/clinics">See all {n.r.results.length} on a map</a>}</div>
      <PlaceForm n={n} />
      {n.error && <Note tone="bad">{n.error}</Note>}
      {n.busy && !n.r && <Skeleton h={190} />}
      {n.r && (top.length ? <><ol className="doctors">{top.map((d, i) => <Doctor key={d.name + d.lat} d={d} rank={i + 1} first={i === 0} />)}</ol><RankNote /></> : <NoMap r={n.r} />)}
      {n.r?.online && !soon && <Online o={n.r.online} />}
      {!n.r && !n.busy && <p className="muted">Only the place you type, or a rounded location, is sent to OpenStreetMap. Your photo and result are not.</p>}
    </section>
  );
}
