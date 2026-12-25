import { useState } from "react";
import { Ban, CheckCircle2, CircleHelp, Hand, Leaf } from "lucide-react";
import { api } from "../api";
import { Note } from "../ui/bits";

const L = { stop: [Ban, "Do not use"], ask: [CircleHelp, "Ask first"], care: [Hand, "Take care"], good: [CheckCircle2, "Fine"], neutral: [Leaf, "No concern listed"] };
const TONE = { stop: "urgent", ask: "priority", care: "clinic", good: "routine", neutral: "plain", none: "plain" };
const SAMPLES = [["Night serum", "Aqua, Glycerin, Niacinamide, Retinol, Salicylic Acid, Cetearyl Alcohol, Sodium Hyaluronate, Parfum, Linalool, Phenoxyethanol"], ["Lightening cream", "Hydroquinone 2%, Tretinoin 0.025%, Mometasone Furoate 0.1%, Cream base"], ["Gentle moisturiser", "Aqua, Glycerin, Ceramide NP, Petrolatum, Panthenol, Sodium Hyaluronate, Allantoin"]];

export default function Ingredients() {
  const [text, setText] = useState(""), [f, setF] = useState({ sensitive: false, acne: false, pregnant: false }), [r, setR] = useState(null), [error, setError] = useState(""), [busy, setBusy] = useState(false);
  async function check(t = text) {
    setBusy(true); setError("");
    try { setR(await api("/ingredients", { method: "POST", json: { text: t, ...f } })); } catch (e) { setError(e.message); }
    setBusy(false);
  }
  return (
    <>
      <header className="pagehead"><div><h1>Is this product right for my skin?</h1><p>Paste the ingredient list from the pack. SKINORA points out what matters for you.</p></div></header>
      <div className="ingred">
        <form onSubmit={(e) => { e.preventDefault(); check(); }}>
          <label className="area">Ingredient list<textarea rows={8} required minLength={2} maxLength={6000} value={text} onChange={(e) => setText(e.target.value)} placeholder="Aqua, Glycerin, Niacinamide" /></label>
          <fieldset className="choice"><legend>About you</legend><div>{[["sensitive", "Sensitive skin"], ["acne", "Acne-prone"], ["pregnant", "Pregnant or breastfeeding"]].map(([k, n]) => <label key={k} className={f[k] ? "on" : ""}><input type="checkbox" checked={f[k]} onChange={() => setF({ ...f, [k]: !f[k] })} /><b>{n}</b></label>)}</div></fieldset>
          <button className="btn" disabled={busy || text.trim().length < 2}>{busy ? "Checking" : "Check ingredients"}</button>
          <p className="muted samples">Try an example: {SAMPLES.map(([n, t]) => <button type="button" className="textlink" key={n} onClick={() => { setText(t); check(t); }}>{n}</button>)}</p>
          {error && <Note tone="bad">{error}</Note>}
        </form>
        <div aria-live="polite">
          {!r && <div className="ingredempty"><span className="empty-lens" aria-hidden="true" /><p>Creams that mix hydroquinone, tretinoin and a steroid need a doctor. The checker spots that mix too.</p></div>}
          {r && (
            <>
              <div className={"verdict lv-" + TONE[r.level]}><h2>{r.verdict}</h2><p>{r.items.length} known {r.items.length === 1 ? "ingredient" : "ingredients"}, {r.unknown.length} not on our list</p></div>
              {r.clashes.map((c) => <Note key={c}>{c}</Note>)}
              <ul className="ingredlist">{r.items.map((x) => { const [I, n] = L[x.level]; return <li key={x.name}><span className={"tag lv-" + TONE[x.level]}><I size={15} aria-hidden="true" />{n}</span><div><h3>{x.name}</h3><p>{x.does}{x.helps.length > 0 && " Often used for " + x.helps.join(", ") + "."}</p>{x.notes.map((t) => <p key={t} className="why">{t}</p>)}</div></li>; })}</ul>
              {r.unknown.length > 0 && <details><summary>{r.unknown.length} not on our list</summary><p>{r.unknown.join(", ")}</p></details>}
              <p className="muted">{r.note} Sources: {r.sources.join(" ")}</p>
            </>
          )}
        </div>
      </div>
    </>
  );
}
