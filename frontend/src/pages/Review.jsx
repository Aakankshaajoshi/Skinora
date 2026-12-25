import { useEffect, useState } from "react";
import { useParams } from "react-router-dom";
import { api, day, share } from "../api";
import { LevelTag, Meter, Note, Segments, Skeleton } from "../ui/bits";

const SHORT = { routine: "Self-care", clinic: "Clinic visit", priority: "Within two weeks", urgent: "Today", emergency: "Emergency" };

/** Opened by a doctor through a private link. No account, no navigation, and no model result until they answer. */
export default function Review() {
  const { code } = useParams();
  const [d, setD] = useState(null), [error, setError] = useState(""), [busy, setBusy] = useState(false), [done, setDone] = useState(null);
  const [f, setF] = useState({ reviewer: "", role: "Dermatologist", condition: "", level: "", note: "" });
  const set = (k) => (v) => setF((o) => ({ ...o, [k]: v?.target ? v.target.value : v }));
  useEffect(() => { api("/review/" + code).then(setD).catch((e) => setError(e.message)); }, [code]);
  async function send(e) {
    e.preventDefault();
    if (!f.level) return setError("Choose how soon this person should be seen.");
    setBusy(true); setError("");
    try { setDone(await api("/review/" + code, { method: "POST", json: f })); window.scrollTo({ top: 0 }); } catch (x) { setError(x.message); }
    setBusy(false);
  }
  if (!d) return error ? <Note tone="bad">{error}</Note> : <Skeleton h={420} />;
  const a = d.answers;
  if (done) {
    const { model: m, review: r } = done;
    return (
      <div className="reviewdone">
        <h1>Thank you. Your opinion is saved.</h1>
        <p className="sub">Now you can compare it with the models.</p>
        <div className="versus">
          <section className="panel"><h2>You said</h2><h3>{r.condition_name}</h3><LevelTag level={r.level} />{r.note && <p>{r.note}</p>}</section>
          <section className="panel"><h2>The models said</h2>{m.top.length ? <><h3>{m.confident ? m.top[0].name : "No confident match"}</h3><LevelTag level={m.level} /><dl className="matches">{m.top.map((t) => <div key={t.id}><dt>{t.name}</dt><dd><Meter value={t.probability} muted={!m.confident} label="" /><b>{share(t.probability)}</b></dd></div>)}</dl></> : <p>The photo could not be analysed.</p>}</section>
        </div>
        <p className="muted">You can close this page.</p>
      </div>
    );
  }
  return (
    <>
      <header className="pagehead"><div><h1>Your opinion, please</h1><p>A SKINORA user asked for a second opinion on a photo from {day(d.created_at, true)}. The result of the models appears after you answer, so that it does not influence you.</p></div></header>
      <div className="resultgrid">
        <div className="viewer">{d.image ? <img className="reviewphoto" src={d.image} alt="Skin photo to assess" /> : <Note>The photo is no longer available.</Note>}
          <dl className="notes small"><div><dt>Skin type and age</dt><dd>{a.skin_type}, {a.age_range}{a.pregnant ? ", pregnant or breastfeeding" : ""}</dd></div><div><dt>Concern</dt><dd>{a.concern_score} of 5{a.concerns.length ? ", " + a.concerns.join(", ").toLowerCase() : ""}</dd></div>{d.red_flags.length > 0 && <div><dt>Warning signs</dt><dd>{d.red_flags.map((x) => x.replace("You reported: ", "")).join(" ")}</dd></div>}</dl>
        </div>
        {d.full ? <Note>This check-in already has three opinions. Thank you.</Note> : (
          <form className="reviewform" onSubmit={send}>
            <label>Most likely condition<select required value={f.condition} onChange={set("condition")}><option value="" disabled>Choose one</option>{d.conditions.map((c) => <option key={c.id} value={c.id}>{c.name}</option>)}</select></label>
            <Segments name="lvl" legend="How soon should they be seen?" value={f.level} onChange={set("level")} options={d.levels.map((l) => [l.id, SHORT[l.id]])} />
            <label>Note for the person, optional<textarea rows={4} maxLength={1000} value={f.note} onChange={set("note")} /></label>
            <div className="two"><label>Your name<input required minLength={2} maxLength={120} autoComplete="name" value={f.reviewer} onChange={set("reviewer")} /></label>
              <label>You are a<select value={f.role} onChange={set("role")}>{["Dermatologist", "Doctor", "Medical student", "Other"].map((x) => <option key={x}>{x}</option>)}</select></label></div>
            {error && <Note tone="bad">{error}</Note>}
            <button className="btn" disabled={busy}>{busy ? "Saving" : "Save my opinion"}</button>
            <p className="muted">Your name, role and note are shown to the person who sent the link. SKINORA is a student project and does not check identities.</p>
          </form>
        )}
      </div>
    </>
  );
}
