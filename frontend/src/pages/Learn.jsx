import { useEffect, useMemo, useState } from "react";
import { ChevronRight, Search } from "lucide-react";
import { api } from "../api";
import { Evidence } from "../ui/Result";
import { Dialog, LevelTag, Note, Skeleton } from "../ui/bits";

const FILTERS = [["all", "All"], ["routine", "Self-care"], ["clinic", "Clinic visit"], ["priority", "Dermatologist soon"]];

export default function Learn() {
  const [d, setD] = useState(null), [error, setError] = useState("");
  const [q, setQ] = useState(""), [lv, setLv] = useState("all"), [open, setOpen] = useState(null);
  useEffect(() => { api("/conditions").then(setD).catch((e) => setError(e.message)); }, []);
  const list = useMemo(() => (d?.items || []).filter((x) => (lv === "all" || x.level === lv) && (x.name + " " + x.about).toLowerCase().includes(q.trim().toLowerCase())).sort((a, b) => a.name.localeCompare(b.name)), [d, q, lv]);
  return (
    <>
      <header className="pagehead"><div><h1>Condition library</h1><p>The 17 conditions SKINORA can suggest, in plain language.</p></div></header>
      {error && <Note tone="bad">{error}</Note>}
      <div className="libbar">
        <label className="search"><Search size={19} aria-hidden="true" /><input type="search" placeholder="Search by name or sign, such as scaly" aria-label="Search conditions" value={q} onChange={(e) => setQ(e.target.value)} /></label>
        <div className="chips" role="group" aria-label="Filter by next step">{FILTERS.map(([k, n]) => <button key={k} aria-pressed={k === lv} onClick={() => setLv(k)}>{n}</button>)}</div>
      </div>
      {!d && !error && <Skeleton h={400} />}
      {d && !list.length && <p className="sub">No condition matches. Try a shorter word, or choose All.</p>}
      <ul className="library">
        {list.map((x) => <li key={x.id}><button onClick={() => setOpen(x)}><span><b>{x.name}</b><small>{x.about}</small></span><LevelTag level={x.level} /><ChevronRight size={18} aria-hidden="true" /></button></li>)}
      </ul>
      {d && <p className="disclaimer">General information, not advice for your case. A dermatologist has not yet reviewed it. Sources: {d.sources.join(" ")}</p>}
      {open && (
        <Dialog wide title={open.name} onClose={() => setOpen(null)}>
          <LevelTag level={open.level} />
          <h2>{open.name}</h2>
          <p>{open.about}</p>
          <div className="two"><div className="do"><h3>Do</h3><ul>{open.care.map((x) => <li key={x}>{x}</li>)}</ul></div><div className="dont"><h3>Avoid</h3><ul>{open.avoid.map((x) => <li key={x}>{x}</li>)}</ul></div></div>
          <h3>Ask a doctor about</h3><Evidence id="conventional" /><ul>{open.ask.map((x) => <li key={x}>{x}</li>)}</ul>
          <h3>Ayurvedic</h3><Evidence id="ayurvedic" /><p>{open.ayurveda}</p>
          <h3>Homeopathic</h3><Evidence id="homeopathic" /><p>{d.homeopathy}</p>
          <div className="actions end"><button className="btn" onClick={() => setOpen(null)}>Close</button></div>
        </Dialog>
      )}
    </>
  );
}
