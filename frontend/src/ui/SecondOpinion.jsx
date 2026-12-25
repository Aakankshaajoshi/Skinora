import { useState } from "react";
import { Copy, Link2, Stethoscope } from "lucide-react";
import { api, day } from "../api";
import { LevelTag, Note } from "./bits";

export function Opinion({ x }) {
  return (
    <li className="opinion"><header><div><h3>{x.condition_name}</h3><p>{x.reviewer}, {x.role.toLowerCase()}, {day(x.created_at, true)}</p></div><LevelTag level={x.level} /></header>
      {x.note && <blockquote>{x.note}</blockquote>}
      {x.agrees != null && <small>{x.agrees ? "Same as the closest match of the models" : x.in_top3 ? "Among the first three suggestions of the models" : "Different from the models. Follow the doctor, not the app."}</small>}</li>
  );
}

/** Lets the owner create a private link for a doctor and read what came back. */
export default function SecondOpinion({ data, toast }) {
  const [link, setLink] = useState(data.share || null), [error, setError] = useState(""), [busy, setBusy] = useState(false);
  const url = link && window.location.origin + window.location.pathname + "#/review/" + link.code;
  const act = async (method) => {
    setBusy(true); setError("");
    try { const r = await api(`/assessments/${data.id}/share`, { method }); setLink(r); if (!r) toast?.("Link switched off"); } catch (e) { setError(e.message); }
    setBusy(false);
  };
  const copy = async () => { try { await navigator.clipboard.writeText(url); toast?.("Link copied"); } catch { setError("Copying was blocked. Select the link and copy it by hand."); } };
  return (
    <section className="second" aria-labelledby="second-h">
      <h2 id="second-h"><Stethoscope size={24} aria-hidden="true" />Second opinion from a doctor</h2>
      {data.reviews?.length > 0 && <ul className="opinions">{data.reviews.map((x) => <Opinion key={x.created_at} x={x} />)}</ul>}
      <p>Send a doctor a private link. They see the photo and your answers without your name, give their own opinion first, and only then see what the models said.</p>
      {error && <Note tone="bad">{error}</Note>}
      {link ? (
        <>
          <div className="linkbox"><input readOnly aria-label="Private link" value={url} onFocus={(e) => e.target.select()} /><button className="btn" onClick={copy}><Copy size={17} />Copy link</button></div>
          {["localhost", "127.0.0.1"].includes(window.location.hostname) && <Note>SKINORA is running on this computer only, so the link opens here and not on other devices. A doctor elsewhere can open it once the app is hosted online.</Note>}
          <p className="muted">Works until {day(link.expires_at, true)}. Anyone with the link can see this photo. <button className="textlink" disabled={busy} onClick={() => act("DELETE")}>Switch the link off</button></p>
        </>
      ) : data.photo_saved ? <button className="btn ghost" disabled={busy} onClick={() => act("POST")}><Link2 size={18} />Create a private link</button>
        : <p className="muted">This needs a kept photo. Tick "Keep this photo in my history" in your next check-in.</p>}
    </section>
  );
}
