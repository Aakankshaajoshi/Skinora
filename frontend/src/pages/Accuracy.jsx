import { useEffect, useState } from "react";
import { api, pct, words } from "../api";
import { Meter, Note, Skeleton, Tabs } from "../ui/bits";

function Compare({ res }) {
  return (
    <dl className="models">
      {[...Object.entries(res.models), ["All three combined", res.ensemble]].map(([n, m], i, a) => (
        <div key={n} className={i === a.length - 1 ? "best" : ""}><dt>{n}</dt><dd><Meter value={m.accuracy} label="" /><b>{pct(m.accuracy, 1)}</b><small>{pct(m.accuracy_ci95[0])} to {pct(m.accuracy_ci95[1])}</small></dd></div>
      ))}
    </dl>
  );
}

function Matrix({ res, names }) {
  const [at, setAt] = useState(null);
  const n = (c) => names?.[c] || words(c), rows = res.confusion_matrix;
  const say = (i, j) => `${n(res.classes[i])} read as ${n(res.classes[j])}: ${rows[i][j]} of ${rows[i].reduce((a, b) => a + b)}`;
  return (
    <figure className="matrix">
      <figcaption aria-live="polite">{at ? say(...at) : "Point at or tap a square. Rows are the true condition, columns are the prediction."}</figcaption>
      <div className="scroll"><table style={{ "--n": rows.length }}>
        <tbody>{rows.map((r, i) => {
          const sum = r.reduce((a, b) => a + b);
          return <tr key={i}><th scope="row">{n(res.classes[i])}</th>{r.map((v, j) => <td key={j} onPointerEnter={() => setAt([i, j])} onClick={() => setAt([i, j])} title={say(i, j)} className={v / sum > 0.45 ? "strong" : ""} style={{ "--v": v ? 8 + (v / sum) * 92 + "%" : "0%" }}>{v || ""}</td>)}</tr>;
        })}</tbody>
      </table></div>
    </figure>
  );
}

function Classes({ res, names }) {
  return (
    <details><summary>Results for each class</summary><div className="scroll"><table className="compare"><thead><tr><th scope="col">Class</th><th scope="col">Precision</th><th scope="col">Recall</th><th scope="col">F1</th><th scope="col">Photos</th></tr></thead>
      <tbody>{res.classes.map((c) => { const m = res.per_class[c]; return <tr key={c}><th scope="row">{names?.[c] || words(c)}</th><td>{pct(m.precision)}</td><td>{pct(m.recall)}</td><td>{m["f1-score"].toFixed(2)}</td><td>{m.support}</td></tr>; })}</tbody></table></div></details>
  );
}
const Facts = ({ items }) => <dl className="facts">{items.map(([v, t]) => <div key={t}><dt>{t}</dt><dd>{v}</dd></div>)}</dl>;

export default function Accuracy() {
  const [r, setR] = useState(null), [names, setNames] = useState(null), [error, setError] = useState(""), [tab, setTab] = useState("conditions"), [old, setOld] = useState(null), [agree, setAgree] = useState(null);
  useEffect(() => {
    api("/models/results").then(setR).catch((e) => setError(e.message));
    api("/model-evaluation?experiment_id=e4_focal_loss").then(setOld).catch(() => {});
    api("/models/agreement").then(setAgree).catch(() => {});
    api("/conditions").then((d) => setNames(Object.fromEntries(d.items.map((x) => [x.id, x.name])))).catch(() => {});
  }, []);
  if (error) return <Note tone="bad">{error}</Note>;
  if (!r) return <Skeleton h={420} />;
  const { conditions: c, acne: a, lesion_results: l, robustness: b } = r;
  const tabs = [c && ["conditions", "Conditions"], a && ["acne", "Acne grade"], l && ["spots", "Spots"], b && ["limits", "Weak points"], agree && ["doctors", "Doctor review"]].filter(Boolean);
  return (
    <>
      <header className="pagehead"><div><h1>How accurate is it?</h1><p>Every number comes from test photos the models never trained on.</p></div></header>
      {!tabs.length && <Note>No results are installed with these models.</Note>}
      <Tabs label="Model results" items={tabs} value={tab} onChange={setTab} />
      {tab === "conditions" && c && (
        <>
          <section className="block"><h2>Accuracy on {c.classes.length} conditions</h2><p>{c.ensemble.n} test photos. Guessing would score about {pct(1 / c.classes.length)}. The small range is the 95% interval.</p><Compare res={c} /></section>
          <Facts items={[[pct(c.ensemble.top3_accuracy), "right answer in the top three"], [pct(c.abstention.test_accuracy_when_accepted), "of named matches are right"], [pct(1 - c.abstention.test_coverage), "of photos get no named match"], [pct(c.priority_flag.sensitivity), "of cancer and pre-cancer photos flagged"]]} />
          <section className="block"><h2>What gets mixed up</h2><Matrix res={c} names={names} /><Classes res={c} names={names} /></section>
        </>
      )}
      {tab === "acne" && a && (
        <>
          <section className="block"><h2>Accuracy on 4 acne grades</h2><p>{a.ensemble.n} test photos. The combination was chosen before the test, so it stays in use although one model scored higher here.</p><Compare res={a} /></section>
          <Facts items={[[pct(a.ensemble.within_one_grade), "within one grade"], [a.ensemble.quadratic_kappa.toFixed(2), "weighted kappa, where 1 is perfect"]]} />
          <section className="block"><h2>What gets mixed up</h2><Matrix res={a} /><Classes res={a} /></section>
          {old?.available && <section className="block"><h2>Compared with Term 1</h2><p>The first ResNet50 scored {pct(old.report.accuracy, 1)} on its own {old.report.sample_count}-photo split. The splits differ, so the two results are not directly comparable.</p></section>}
        </>
      )}
      {tab === "spots" && l && <section className="block"><h2>Finding acne spots</h2><p>{l.model} on {l.test_photos} test photos. Spots are small and the labels miss some, so treat the count as an estimate.</p><Facts items={[[pct(l.map50), "mAP at 50% overlap"], [pct(l.precision), "of boxes are real spots"], [pct(l.recall), "of labelled spots are found"], [l.count_mae.toFixed(1), "spots off on average"]]} /></section>}
      {tab === "doctors" && agree && (
        <section className="block"><h2>Do doctors agree with the models?</h2>
          <p>Doctors who receive a private link give their opinion before they see the result. Each opinion is counted here without names.</p>
          {agree.reviews ? <><Facts items={[[agree.reviews, agree.reviews === 1 ? "blind opinion so far" : "blind opinions so far"], [agree.same_condition, "named the same condition"], [agree.in_top3, "named one of the first three"], [agree.same_level, "chose the same urgency"]]} />{agree.reviews < 30 && <Note>Fewer than 30 opinions are too few to draw a conclusion.</Note>}</> : <Note>No opinions yet. Open a saved check-in and create a private link for a doctor.</Note>}
          <p className="muted">SKINORA does not check who the reviewers are. A real study would need confirmed dermatologists and an ethics approval.</p></section>
      )}
      {tab === "limits" && b && <section className="block"><h2>Where it struggles</h2><dl className="notes">{b.findings.map((x) => { const i = x.indexOf(":"); return <div key={x}><dt>{x.slice(0, i)}</dt><dd>{x.slice(i + 2)}</dd></div>; })}</dl></section>}
    </>
  );
}
