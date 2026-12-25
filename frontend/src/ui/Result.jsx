import { useState } from "react";
import { CalendarPlus, Download, MapPin, Moon, RotateCcw, Sun } from "lucide-react";
import { api, save, share, stamp } from "../api";
import Lens from "./Lens";
import Nearby from "./Nearby";
import SecondOpinion from "./SecondOpinion";
import Votes from "./Votes";
import { reminder } from "./reminder";
import { GradeScale, LEVEL, Meter, Note, Tabs } from "./bits";

const LAYERS = [["condition_heatmap", "Condition", "Bright areas had the most influence on the closest match. They show where the two CNN models looked, not where a disease is."],
  ["acne_heatmap", "Acne", "Bright areas had the most influence on the acne grade."],
  ["lesions", "Spots", "Boxes mark spots the detector found. It can mistake moles, stubble or shadows for spots."]];
const EVIDENCE = { conventional: ["Tested in clinical trials", 3], ayurvedic: ["Limited evidence", 1], homeopathic: ["No reliable evidence", 0] };

function Viewer({ images, spots }) {
  const layers = LAYERS.filter(([k]) => images[k]);
  const [k, setK] = useState(layers[0]?.[0]);
  const [full, setFull] = useState(false);
  const cur = layers.find((l) => l[0] === k);
  return (
    <section className="viewer" aria-label="Analysed photo">
      <Lens base={<img src={images.view} alt="The analysed photo" />} layer={cur && <img src={images[k]} alt={cur[1] + " view"} />} full={full} label={"Photo with a lens showing the " + (cur?.[1] || "") + " view"} size={27} />
      {cur && (
        <>
          <div className="viewbar">
            <div className="toggle" role="group" aria-label="What to show">{layers.map(([id, n]) => <button key={id} aria-pressed={id === k} onClick={() => setK(id)}>{n}{id === "lesions" && spots != null ? " " + spots : ""}</button>)}</div>
            <button className="textlink" onClick={() => setFull(!full)}>{full ? "Use lens" : "Show all"}</button>
          </div>
          <p className="muted">{cur[2]}</p>
        </>
      )}
    </section>
  );
}

function Findings({ photo }) {
  const c = photo.conditions, a = photo.acne, l = photo.lesions, q = photo.quality;
  const more = [...q.issues, ...photo.notes];
  return (
    <>
      {c && (
        <section className="block">
          <h2>{c.confident ? c.top[0].name : "No confident match"}</h2>
          <p>{c.confident ? `This is the closest visual match, not a diagnosis. ${c.agreement} of ${c.models} models agree.` : "The photo did not match one condition clearly enough. That does not mean your skin is healthy. These were the nearest patterns."}</p>
          <dl className="matches">{c.top.map((t) => <div key={t.id}><dt>{t.name}</dt><dd><Meter value={t.probability} muted={!c.confident} label="" /><b>{share(t.probability)}</b></dd></div>)}</dl>
        </section>
      )}
      {a && (
        <section className="block">
          <h2>Acne grade{!a.confident && ", uncertain"}</h2>
          <GradeScale grade={a.grade} probabilities={a.probabilities} unsure={!a.confident} />
          <p>In the training photos this grade means {a.typical_count} inflamed spots on one side of the face.{l && ` The detector found ${l.count} here.`}</p>
        </section>
      )}
      {!a && l && <section className="block"><h2>{l.count} {l.count === 1 ? "spot" : "spots"} found</h2><p>This is an estimate. In tests the count was off by about 4 on average.</p></section>}
      <section className="block">
        <h2>Photo quality: {q.quality.toLowerCase()}</h2>
        {more.length ? <ul className="plain">{more.map((x) => <li key={x}>{x}</li>)}</ul> : <p>{q.summary}</p>}
      </section>
    </>
  );
}

const Steps = ({ title, icon: I, items }) => <div><h3><I size={18} aria-hidden="true" />{title}</h3><ol className="routinelist">{items.map((x) => <li key={x}>{x}</li>)}</ol></div>;

function Care({ plan, name }) {
  const i = plan.condition_info;
  return (
    <>
      <section className="block"><h2>Your daily routine</h2><div className="two"><Steps title="Morning" icon={Sun} items={plan.routine.morning} /><Steps title="Evening" icon={Moon} items={plan.routine.evening} /></div></section>
      <section className="block"><h2>Notes for you</h2><dl className="notes">{plan.recommendations.map((x) => <div key={x.concern}><dt>{x.name}</dt><dd>{x.reason}</dd></div>)}</dl></section>
      {i && (
        <section className="block"><h2>About {name.toLowerCase()}</h2><p>{i.about}</p>
          <div className="two"><div className="do"><h3>Do</h3><ul>{i.care.map((x) => <li key={x}>{x}</li>)}</ul></div><div className="dont"><h3>Avoid</h3><ul>{i.avoid.map((x) => <li key={x}>{x}</li>)}</ul></div></div>
        </section>
      )}
    </>
  );
}

export function Evidence({ id }) {
  const [t, n] = EVIDENCE[id];
  return <span className="evidence"><i aria-hidden="true">{[0, 1, 2].map((k) => <em key={k} className={k < n ? "on" : ""} />)}</i>{t}</span>;
}

function Approaches({ plan }) {
  return (
    <>
      {["conventional", "ayurvedic", "homeopathic"].map((k) => {
        const a = plan.approaches[k];
        return <section className="block" key={k}><div className="sectionhead"><h2>{a.title}</h2><Evidence id={k} /></div>{a.items.length > 1 ? <ul>{a.items.map((x) => <li key={x}>{x}</li>)}</ul> : <p>{a.items[0]}</p>}<p className="muted">{a.note}</p></section>;
      })}
      <details className="block"><summary>Sources</summary><ul>{plan.sources.map((x) => <li key={x}>{x}</li>)}</ul></details>
    </>
  );
}

function Measures({ items }) {
  return (
    <section className="block"><h2>Skin measurements</h2>
      <p>Each dot shows where your photo falls among 706 clinic photos. The shaded band holds the middle half. Light and camera change these values, so compare only photos taken in the same place.</p>
      <dl className="measures">
        {items.map((a) => (
          <div key={a.key}><dt>{a.name}<small>{a.description}</small></dt>
            <dd><span className="scale" role="img" aria-label={`Higher than ${a.percentile}% of reference photos`}><i style={{ left: a.percentile + "%" }} /></span><b>{a.percentile}</b></dd></div>
        ))}
      </dl>
      <p className="scalekey"><span>0, lowest</span><span>100, highest</span></p>
    </section>
  );
}

export default function Result({ data, onRestart, onSignIn, toast, actions }) {
  const { plan, photo, images = {} } = data, t = plan.triage, { icon: I } = LEVEL[t.level];
  const tabs = [...(photo ? [["findings", "Findings"]] : []), ["care", "Care plan"], ...(photo?.attributes?.length ? [["measures", "Measurements"]] : []), ["approaches", "Approaches"], ...(photo?.conditions?.detail ? [["votes", "Model votes"]] : [])];
  const [tab, setTab] = useState(tabs[0][0]);
  const [busy, setBusy] = useState(false), [error, setError] = useState("");
  async function report() {
    setBusy(true); setError("");
    try {
      const tz = Intl.DateTimeFormat().resolvedOptions().timeZone || "";
      save(await api(`/assessments/${data.id}/report.pdf?tz=${encodeURIComponent(tz)}`, { blob: true }), "skinora-report.pdf");
      toast?.("Report downloaded");
    } catch (e) { setError(e.message); }
    setBusy(false);
  }
  return (
    <div className="result">
      <header className="pagehead">
        <div><h1>Your result</h1><p>{stamp(data.created_at)}{data.saved ? (photo ? (data.photo_saved ? ", photo kept" : ", photo not kept") : "") : ", not saved"}</p></div>
        <div className="actions">
          {data.saved && <button className="btn ghost" disabled={busy} onClick={report}><Download size={18} />{busy ? "Preparing" : "Download report"}</button>}
          <button className="btn ghost" onClick={() => { save(reminder(), "skinora-reminder.ics"); toast?.("Reminder downloaded. Open it to add it to your calendar."); }}><CalendarPlus size={18} />Weekly reminder</button>
          {onRestart && <button className="btn ghost" onClick={onRestart}><RotateCcw size={18} />New check-in</button>}
          {actions}
        </div>
      </header>
      {error && <Note tone="bad">{error}</Note>}
      <section className={"triage lv-" + t.level} role={["urgent", "emergency"].includes(t.level) ? "alert" : undefined}>
        <I size={34} aria-hidden="true" />
        <div><h2>{t.title}</h2><p>{t.action}</p><ul>{t.reasons.map((r) => <li key={r}>{r}</li>)}</ul></div>
        {["clinic", "priority", "urgent"].includes(t.level) && <button className="btn" onClick={() => document.getElementById("doctors").scrollIntoView({ behavior: "smooth" })}><MapPin size={18} />Doctors near me</button>}
      </section>
      {!data.saved && onSignIn && <Note>Want to follow changes over time? <button className="textlink" onClick={onSignIn}>Sign in</button> before your next check-in.</Note>}
      <div className={images.view ? "resultgrid" : ""}>
        {images.view && <Viewer images={images} spots={photo?.lesions?.count} />}
        <div>
          <Tabs label="Result sections" items={tabs} value={tab} onChange={setTab} />
          <div role="tabpanel" aria-label={tabs.find((x) => x[0] === tab)[1]}>
            {tab === "findings" && <Findings photo={photo} />}
            {tab === "care" && <Care plan={plan} name={photo?.conditions?.top[0].name || ""} />}
            {tab === "measures" && <Measures items={photo.attributes} />}
            {tab === "votes" && <Votes photo={photo} />}
            {tab === "approaches" && <Approaches plan={plan} />}
          </div>
        </div>
      </div>
      {data.saved && <SecondOpinion key={data.id} data={data} toast={toast} />}
      <Nearby level={t.level} />
      <p className="disclaimer">{plan.disclaimer}</p>
    </div>
  );
}
