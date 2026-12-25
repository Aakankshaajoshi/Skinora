import { useEffect, useState } from "react";
import { api, figure, pct, words } from "../api";

function Compare({ res, cols }) {
  const rows = [...Object.entries(res.models), ["Ensemble", res.ensemble]];
  return (
    <div className="scroll">
      <table className="eval-table">
        <thead><tr><th>Model</th>{cols.map(([k, n]) => <th key={k}>{n}</th>)}</tr></thead>
        <tbody>
          {rows.map(([n, m]) => (
            <tr key={n} className={n === "Ensemble" ? "strong" : ""}>
              <td>{n}</td>
              {cols.map(([k, , f]) => <td key={k}>{f ? f(m[k]) : pct(m[k], 1)}{(k === "accuracy") && m.accuracy_ci95 && <small> {pct(m.accuracy_ci95[0])} to {pct(m.accuracy_ci95[1])}</small>}</td>)}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

function PerClass({ res, names }) {
  return (
    <div className="scroll">
      <table className="eval-table">
        <thead><tr><th>Class</th><th>Precision</th><th>Recall</th><th>F1</th><th>Test photos</th></tr></thead>
        <tbody>{res.classes.map((c) => { const m = res.per_class[c]; return <tr key={c}><td>{names?.[c] || words(c)}</td><td>{pct(m.precision)}</td><td>{pct(m.recall)}</td><td>{m["f1-score"].toFixed(2)}</td><td>{m.support}</td></tr>; })}</tbody>
      </table>
    </div>
  );
}

export default function Models() {
  const [r, setR] = useState(null);
  const [old, setOld] = useState(null);
  const [error, setError] = useState("");
  useEffect(() => {
    api("/models/results").then(setR).catch((e) => setError(e.message));
    api("/model-evaluation?experiment_id=e4_focal_loss").then(setOld).catch(() => {});
  }, []);
  if (error) return <p className="error" role="alert">{error}</p>;
  if (!r) return <p className="empty">Loading…</p>;
  const { conditions: c, acne: a, lesion_results: l, robustness: b } = r;
  const two = (v) => (v == null ? "n/a" : v.toFixed(2));
  return (
    <>
      <p className="lead">Every number below comes from test photos the models never trained on. Linked photos of the same picture stay on one side of the split.</p>
      {c && (
        <section className="panel">
          <h2>Skin conditions, {c.classes.length} classes</h2>
          <p>{c.ensemble.n} test photos. Guessing would score about {pct(1 / c.classes.length)}.</p>
          <Compare res={c} cols={[["accuracy", "Accuracy (95% range)"], ["top3_accuracy", "Top 3"], ["macro_f1", "Macro F1"], ["macro_auroc", "AUROC", two], ["ece", "Calibration error", two]]} />
          <p>The app gives a named match only above {pct(c.abstention.threshold)} confidence. That covers {pct(c.abstention.test_coverage)} of test photos, and {pct(c.abstention.test_accuracy_when_accepted)} of those are right. The referral flag for possible cancer or pre-cancer catches {pct(c.priority_flag.sensitivity)} of those photos and wrongly flags {pct(1 - c.priority_flag.specificity)} of the others.</p>
          <img className="fig" src={figure("conditions_confusion.png")} alt="Confusion matrix for skin conditions" />
          <details><summary>Results for each condition</summary><PerClass res={c} /></details>
        </section>
      )}
      {a && (
        <section className="panel">
          <h2>Acne severity, 4 grades</h2>
          <p>{a.ensemble.n} test photos from ACNE04.</p>
          <Compare res={a} cols={[["accuracy", "Accuracy (95% range)"], ["within_one_grade", "Within one grade"], ["macro_f1", "Macro F1"], ["quadratic_kappa", "Weighted kappa", two], ["ece", "Calibration error", two]]} />
          <img className="fig small" src={figure("acne_confusion.png")} alt="Confusion matrix for acne severity" />
          <details><summary>Results for each grade</summary><PerClass res={a} /></details>
        </section>
      )}
      {l && (
        <section className="panel">
          <h2>Lesion detector</h2>
          <div className="stats"><article><b>{pct(l.map50)}</b><p>mAP at 50% overlap</p></article><article><b>{pct(l.precision)}</b><p>precision</p></article><article><b>{pct(l.recall)}</b><p>recall</p></article></div>
          <p>{l.model}. Small spots are hard to box exactly, and the training labels miss some, so treat the count as an estimate.</p>
        </section>
      )}
      {b && (
        <section className="panel">
          <h2>Known weak points</h2>
          <ul>{b.findings.map((x) => <li key={x}>{x}</li>)}</ul>
        </section>
      )}
      {old?.available && (
        <section className="panel">
          <h2>Term 1 baseline</h2>
          <p>The earlier ResNet50 with focal loss scored {pct(old.report.accuracy, 1)} accuracy and {pct(old.report.macro_f1, 1)} macro F1 on its own {old.report.sample_count}-photo ACNE04 test split. The split differs, so the two results are not directly comparable.</p>
        </section>
      )}
    </>
  );
}
