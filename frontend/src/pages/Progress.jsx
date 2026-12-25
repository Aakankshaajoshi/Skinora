import { useCallback, useEffect, useState } from "react";
import { Link, useNavigate, useParams, useSearchParams } from "react-router-dom";
import { ArrowDown, ArrowUp, ChevronLeft, Minus, Trash2 } from "lucide-react";
import { api, day } from "../api";
import Chart from "../ui/Chart";
import Result from "../ui/Result";
import { Dialog, Empty, Note, Skeleton } from "../ui/bits";
import { Rows } from "./Home";

const G = ["Mild", "Moderate", "Severe", "Very severe"], id = (v) => v;
const M = {
  lesion_count: ["Spots", null, id], acne_score: ["Acne grade", 3, (v) => G[Math.round(v)]], concern: ["How much it bothers you", 5, (v) => v + " of 5"],
  redness: ["Redness", 100, id], pigmentation: ["Dark spots", 100, id], tone_unevenness: ["Uneven tone", 100, id], texture: ["Texture", 100, id],
  shine: ["Shine", 100, id], pores: ["Visible pores", 100, id], lines: ["Lines", 100, id], under_eye: ["Under-eye shadow", 100, id],
};

function valuesOf(a) {
  const p = a.photo, v = { concern: a.answers.concern_score };
  if (p?.lesions) v.lesion_count = p.lesions.count;
  if (p?.acne) v.acne_score = p.acne.score;
  p?.attributes?.forEach((x) => { v[x.key] = x.percentile; });
  return v;
}

function Compare({ rows }) {
  const [a, setA] = useState(rows.at(-1).id), [b, setB] = useState(rows[0].id);
  const [d, setD] = useState(null);
  useEffect(() => {
    let live = true;
    Promise.all([api("/assessments/" + a), api("/assessments/" + b)]).then((x) => live && setD(x)).catch(() => live && setD(null));
    return () => { live = false; };
  }, [a, b]);
  const pick = (v, set, label) => <label><span>{label}</span><select value={v} onChange={(e) => set(e.target.value)}>{rows.map((r) => <option key={r.id} value={r.id}>{day(r.created_at, true)}{r.condition ? ", " + r.condition : ""}</option>)}</select></label>;
  const [x, y] = d ? d.map(valuesOf) : [{}, {}];
  const keys = Object.keys(M).filter((k) => x[k] != null && y[k] != null);
  return (
    <section>
      <h2>Compare two check-ins</h2>
      <div className="comparepick">{pick(a, setA, "Before")}{pick(b, setB, "After")}</div>
      {d && d.every((r) => r.images.view) && <div className="pair">{d.map((r, i) => <figure key={i}><img src={r.images.view} alt={(i ? "After, " : "Before, ") + day(r.created_at)} /><figcaption>{day(r.created_at, true)}</figcaption></figure>)}</div>}
      {d && (
        <table className="compare">
          <thead><tr><th scope="col">Measurement</th><th scope="col">Before</th><th scope="col">After</th><th scope="col">Change</th></tr></thead>
          <tbody>{keys.map((k) => {
            const diff = +(y[k] - x[k]).toFixed(1), I = diff > 0 ? ArrowUp : diff < 0 ? ArrowDown : Minus, f = M[k][2];
            return <tr key={k}><th scope="row">{M[k][0]}</th><td>{f(x[k])}</td><td>{f(y[k])}</td><td><span className="delta"><I size={16} aria-hidden="true" />{k === "acne_score" ? (f(x[k]) === f(y[k]) ? "Same grade" : diff > 0 ? "Higher" : "Lower") : diff === 0 ? "Same" : (diff > 0 ? "Up " : "Down ") + Math.abs(diff)}</span></td></tr>;
          })}</tbody>
        </table>
      )}
    </section>
  );
}

function Detail({ aid, toast }) {
  const go = useNavigate();
  const [item, setItem] = useState(null), [error, setError] = useState(""), [ask, setAsk] = useState(false);
  useEffect(() => { setItem(null); api("/assessments/" + aid).then(setItem).catch((e) => setError(e.message)); }, [aid]);
  async function remove() {
    try { await api("/assessments/" + aid, { method: "DELETE" }); toast("Check-in deleted"); go("/progress"); } catch (e) { setError(e.message); setAsk(false); }
  }
  return (
    <>
      <Link className="back" to="/progress"><ChevronLeft size={18} />Progress</Link>
      {error && <Note tone="bad">{error}</Note>}
      {item ? <Result data={item} toast={toast} actions={<button className="btn ghost danger" onClick={() => setAsk(true)}><Trash2 size={18} />Delete</button>} /> : !error && <><Skeleton h={90} /><Skeleton h={420} /></>}
      {ask && <Dialog title="Delete this check-in?" onClose={() => setAsk(false)}><h2>Delete this check-in?</h2><p>The result and any kept photo are removed for good.</p><div className="actions end"><button className="btn ghost" onClick={() => setAsk(false)}>Keep it</button><button className="btn bad" onClick={remove}>Delete check-in</button></div></Dialog>}
    </>
  );
}

function All() {
  const [q, setQ] = useSearchParams();
  const [rows, setRows] = useState(null), [series, setSeries] = useState(null), [error, setError] = useState("");
  const load = useCallback(() => Promise.all([api("/assessments?limit=200"), api("/progress")]).then(([a, b]) => { setRows(a); setSeries(b); }).catch((e) => setError(e.message)), []);
  useEffect(() => { load(); }, [load]);
  if (error) return <Note tone="bad">{error}</Note>;
  if (!rows) return <><Skeleton h={60} /><Skeleton h={340} /></>;
  if (!rows.length) return <Empty title="Nothing to track yet" text="Your charts start with your first check-in."><Link className="btn" to="/check">Start a check-in</Link></Empty>;
  const keys = Object.keys(M).filter((k) => series[k]), k = keys.includes(q.get("m")) ? q.get("m") : keys[0], [name, max, fmt] = M[k], s = series[k];
  return (
    <>
      <header className="pagehead"><div><h1>Progress</h1><p>{rows.length} check-in{rows.length === 1 ? "" : "s"} since {day(rows.at(-1).created_at, true)}</p></div></header>
      <section className="panel">
        <div className="chips" role="group" aria-label="Measurement">{keys.map((x) => <button key={x} aria-pressed={x === k} onClick={() => setQ({ m: x }, { replace: true })}>{M[x][0]}</button>)}</div>
        <Chart key={k} title={name} points={s.points} max={max} format={fmt} ticks={k === "acne_score" ? G.map((g, i) => [i, g]) : null} />
        <p className="muted">{s.points.length < 2 ? "Add another check-in to see a trend." : max === 100 ? "Percentile among 706 clinic photos. Light and camera angle move this, so watch the overall direction." : "Light and camera angle affect photo results, so watch the overall direction."}</p>
      </section>
      {rows.length > 1 && <Compare rows={rows} />}
      <section><h2>All check-ins</h2><Rows rows={rows} /></section>
    </>
  );
}

export default function Progress({ toast }) {
  const { id: aid } = useParams();
  return aid ? <Detail aid={aid} toast={toast} /> : <All />;
}
