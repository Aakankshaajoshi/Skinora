import { useState } from "react";
import { api, pct, save, stamp, words } from "../api";

const ICON = { routine: "✓", clinic: "ⓘ", priority: "!", urgent: "!", emergency: "!" };
const VIEWS = [["view", "Photo"], ["condition_heatmap", "Condition focus"], ["acne_heatmap", "Acne focus"], ["lesions", "Spots"]];
const CAPTION = {
  view: "The area the models analysed.",
  condition_heatmap: "Bright areas had the most influence on the closest match. They show where the two CNN models looked, not where a disease is.",
  acne_heatmap: "Bright areas had the most influence on the acne grade.",
  lesions: "Spots found by the lesion detector. Moles, stubble and shadows can be counted by mistake.",
};

function Bars({ rows, muted }) {
  return (
    <div className="bars">
      {rows.map(([name, v]) => (
        <div className="barrow" key={name}>
          <span>{name}</span>
          <div className="track"><i className={muted ? "muted" : ""} style={{ width: Math.max(1, v * 100) + "%" }} /></div>
          <b>{pct(v)}</b>
        </div>
      ))}
    </div>
  );
}

export default function Result({ data, onSignIn }) {
  const { plan, photo, images = {}, answers } = data;
  const views = VIEWS.filter(([k]) => images[k]);
  const [view, setView] = useState("view");
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState("");
  const c = photo?.conditions, acne = photo?.acne, info = plan.condition_info;

  async function report() {
    setBusy(true);
    setErr("");
    try {
      const tz = Intl.DateTimeFormat().resolvedOptions().timeZone || "";
      save(await api(`/assessments/${data.id}/report.pdf?tz=${encodeURIComponent(tz)}`, { blob: true }), "skinora-report.pdf");
    } catch (e) { setErr(e.message); }
    setBusy(false);
  }

  return (
    <div className="resultpage">
      <section className={"triage t-" + plan.triage.level} role={plan.triage.level === "routine" ? undefined : "alert"}>
        <span className="t-icon" aria-hidden="true">{ICON[plan.triage.level]}</span>
        <div>
          <h2>{plan.triage.title}</h2>
          <p>{plan.triage.action}</p>
          <ul>{plan.triage.reasons.map((r) => <li key={r}>{r}</li>)}</ul>
        </div>
      </section>

      {!data.saved && (
        <p className="notice">This check-in is not saved. <button className="link" onClick={onSignIn}>Sign in</button> before your next one to track progress and download reports.</p>
      )}
      {err && <p className="error" role="alert">{err}</p>}

      {photo && (
        <div className="photogrid">
          {views.length > 0 && (
            <section className="panel viewer">
              <div className="source-tabs" role="tablist">
                {views.map(([k, n]) => (
                  <button key={k} role="tab" aria-selected={view === k} className={"source-tab-btn" + (view === k ? " active" : "")} onClick={() => setView(k)}>{n}</button>
                ))}
              </div>
              <img src={images[view]} alt={CAPTION[view]} />
              <p className="hint">{CAPTION[view]}</p>
            </section>
          )}
          <div>
            {c && (
              <section className="panel">
                <h2>{c.confident ? c.top[0].name : "No confident match"}</h2>
                <p>{c.confident
                  ? `This is the closest visual match. ${c.agreement} of ${c.models} models chose it.`
                  : "The photo did not match one condition clearly enough. That does not mean your skin is healthy. These were the nearest patterns."}</p>
                <Bars rows={c.top.map((t) => [t.name, t.probability])} muted={!c.confident} />
              </section>
            )}
            {acne && (
              <section className="panel">
                <h2>Acne: {words(acne.grade).toLowerCase()}{acne.confident ? "" : " (uncertain)"}</h2>
                <p>In the training data this grade means {acne.typical_count} inflamed spots on one side of the face.{photo.lesions ? ` The detector found ${photo.lesions.count} here.` : ""}</p>
                <Bars rows={Object.entries(acne.probabilities).map(([k, v]) => [words(k), v])} muted={!acne.confident} />
              </section>
            )}
            {!acne && photo.lesions && (
              <section className="panel"><h2>{photo.lesions.count} spots detected</h2><p>Counted by the lesion detector on this close-up.</p></section>
            )}
          </div>
        </div>
      )}

      {photo?.attributes?.length > 0 && (
        <section className="panel">
          <h2>Skin measurements</h2>
          <p>Each bar compares your photo with a reference set of clinic photos. 50 is typical. Light and camera change these values, so compare photos taken in the same place.</p>
          <div className="attrs">
            {photo.attributes.map((a) => (
              <div key={a.key} title={a.description}>
                <div className="attrhead"><b>{a.name}</b><span>{a.percentile}</span></div>
                <div className="track"><i style={{ width: Math.max(1, a.percentile) + "%" }} /><em /></div>
                <small>{a.description}</small>
              </div>
            ))}
          </div>
        </section>
      )}

      {photo && (photo.quality.issues.length > 0 || photo.notes.length > 0) && (
        <section className="panel">
          <h2>About this photo</h2>
          <ul>{[...photo.quality.issues, ...photo.notes].map((x) => <li key={x}>{x}</li>)}</ul>
        </section>
      )}

      {info && (
        <section className="panel">
          <h2>About {c.top[0].name.toLowerCase()}</h2>
          <p>{info.about}</p>
          <div className="resultgrid">
            <div><h3>What helps</h3><ul>{info.care.map((x) => <li key={x}>{x}</li>)}</ul></div>
            <div><h3>What to avoid</h3><ul>{info.avoid.map((x) => <li key={x}>{x}</li>)}</ul></div>
          </div>
        </section>
      )}

      <section className="panel">
        <h2>Your routine</h2>
        <div className="resultgrid">
          <div><h3>Morning</h3><ol>{plan.routine.morning.map((x) => <li key={x}>{x}</li>)}</ol></div>
          <div><h3>Evening</h3><ol>{plan.routine.evening.map((x) => <li key={x}>{x}</li>)}</ol></div>
        </div>
        <h3>Notes for you</h3>
        {plan.recommendations.map((x) => <p key={x.concern}><b>{x.name}.</b> {x.reason}</p>)}
      </section>

      <section className="panel">
        <h2>Three approaches</h2>
        <div className="threecol">
          {["conventional", "ayurvedic", "homeopathic"].map((k) => (
            <div key={k}>
              <h3>{plan.approaches[k].title}</h3>
              {plan.approaches[k].items.length > 1 ? <ul>{plan.approaches[k].items.map((x) => <li key={x}>{x}</li>)}</ul> : <p>{plan.approaches[k].items[0]}</p>}
              <small>{plan.approaches[k].note}</small>
            </div>
          ))}
        </div>
      </section>

      <section className="panel fine">
        <p>{stamp(data.created_at)} · {answers.skin_type} skin · concern {answers.concern_score} of 5{data.photo_saved ? " · photo saved" : photo ? " · photo not stored" : ""}</p>
        {data.saved && <button className="btn btn-primary" disabled={busy} onClick={report}>{busy ? "Preparing…" : "Download PDF report"}</button>}
        <p className="hint">{plan.disclaimer}</p>
      </section>
    </div>
  );
}
