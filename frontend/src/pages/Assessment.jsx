import { useEffect, useRef, useState } from "react";
import { api, stamp } from "../api";
import CameraCapture from "../components/CameraCapture";
import ImageCropperModal from "../components/ImageCropperModal";
import Result from "../components/Result";

const FALLBACK = {
  skin_types: ["Oily", "Dry", "Combination", "Normal", "Sensitive", "Not sure"], ages: ["Under 18", "18–25", "26–35", "36–45", "46+"],
  sensitivity: ["Rarely", "Sometimes", "Often"], concerns: [], red_flags: [],
};

export default function Assessment({ user, goSignIn }) {
  const [opt, setOpt] = useState(FALLBACK);
  const [f, setF] = useState({ skin: "Not sure", age: "18–25", concerns: [], sensitivity: "Sometimes", severity: 2, flags: [], pregnant: false, savePhoto: false });
  const [photo, setPhoto] = useState(null);
  const [preview, setPreview] = useState("");
  const [raw, setRaw] = useState(null);
  const [crop, setCrop] = useState(null);
  const [camera, setCamera] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [result, setResult] = useState(null);
  const input = useRef(null);
  const set = (k) => (v) => setF((o) => ({ ...o, [k]: v }));
  const toggle = (k, x) => setF((o) => ({ ...o, [k]: o[k].includes(x) ? o[k].filter((y) => y !== x) : [...o[k], x] }));

  useEffect(() => { api("/options").then(setOpt).catch((e) => setError(e.message)); }, []);
  useEffect(() => () => { if (preview) URL.revokeObjectURL(preview); }, [preview]);

  function pick(file) {
    if (!file) return;
    if (!["image/jpeg", "image/png", "image/webp"].includes(file.type)) return setError("Choose a JPG, PNG or WEBP photo.");
    if (file.size > 8 * 1024 * 1024) return setError("The photo must be under 8 MB.");
    setError("");
    setRaw(file);
    setCrop(file);
  }
  function use(file) {
    setPhoto(file);
    setPreview(URL.createObjectURL(file));
    setCrop(null);
  }
  function clear() {
    setPhoto(null); setRaw(null); setPreview("");
    if (input.current) input.current.value = "";
  }
  async function submit() {
    setBusy(true);
    setError("");
    const d = new FormData();
    Object.entries({ skin_type: f.skin, age_range: f.age, concerns: JSON.stringify(f.concerns), sensitivity: f.sensitivity, severity: f.severity, red_flags: JSON.stringify(f.flags), pregnant: f.pregnant, save_photo: f.savePhoto }).forEach(([k, v]) => d.append(k, v));
    if (photo) d.append("photo", photo);
    try {
      setResult(await api("/analyze", { method: "POST", form: d }));
      window.scrollTo({ top: 0 });
    } catch (e) { setError(e.message); }
    setBusy(false);
  }

  if (result) return (
    <>
      <div className="section-head"><small>{stamp(result.created_at)}</small><button className="outline" onClick={() => { setResult(null); clear(); }}>New assessment</button></div>
      <Result data={result} onSignIn={goSignIn} />
    </>
  );

  return (
    <div className="columns">
      <section className="panel form">
        <h2>About your skin</h2>
        <label htmlFor="skin">Skin type</label>
        <select id="skin" value={f.skin} onChange={(e) => set("skin")(e.target.value)}>{opt.skin_types.map((x) => <option key={x}>{x}</option>)}</select>
        <label htmlFor="age">Age range</label>
        <select id="age" value={f.age} onChange={(e) => set("age")(e.target.value)}>{opt.ages.map((x) => <option key={x}>{x}</option>)}</select>
        <label id="track">What would you like to track?</label>
        <div className="chips" role="group" aria-labelledby="track">
          {opt.concerns.map((x) => <button type="button" key={x} aria-pressed={f.concerns.includes(x)} className={f.concerns.includes(x) ? "chip chosen" : "chip"} onClick={() => toggle("concerns", x)}>{x}</button>)}
        </div>
        <label htmlFor="sens">Does your skin react easily?</label>
        <select id="sens" value={f.sensitivity} onChange={(e) => set("sensitivity")(e.target.value)}>{opt.sensitivity.map((x) => <option key={x}>{x}</option>)}</select>
        <div className="rangehead"><label htmlFor="sev">How much does it bother you today?</label><b>{f.severity} of 5</b></div>
        <input id="sev" type="range" min="1" max="5" value={f.severity} onChange={(e) => set("severity")(+e.target.value)} />
        <fieldset>
          <legend>Do any of these apply?</legend>
          {opt.red_flags.map((r) => <label className="check" key={r.id}><input type="checkbox" checked={f.flags.includes(r.id)} onChange={() => toggle("flags", r.id)} />{r.label}</label>)}
          <label className="check"><input type="checkbox" checked={f.pregnant} onChange={(e) => set("pregnant")(e.target.checked)} />Pregnant or breastfeeding</label>
        </fieldset>
        <hr />
        <h2>Add a photo (optional)</h2>
        {camera ? <CameraCapture onCapture={(x) => { setCamera(false); setRaw(x); setCrop(x); }} onCancel={() => setCamera(false)} /> : (
          <>
            <input ref={input} type="file" accept="image/png,image/jpeg,image/webp" hidden onChange={(e) => pick(e.target.files?.[0])} />
            <button type="button" className="upload" onClick={() => input.current?.click()}>
              {preview ? <img src={preview} alt="Your selected photo" /> : <b className="upload-icon">↑</b>}
              <span><b>{photo ? "Photo ready" : "Choose a photo"}</b><small>JPG, PNG or WEBP, up to 8 MB</small></span>
            </button>
            <div className="photoactions">
              <button type="button" className="link" onClick={() => setCamera(true)}>Use camera</button>
              {photo && <button type="button" className="link" onClick={() => setCrop(raw || photo)}>Crop again</button>}
              {photo && <button type="button" className="link" onClick={clear}>Remove photo</button>}
            </div>
          </>
        )}
        {user && photo && <label className="check"><input type="checkbox" checked={f.savePhoto} onChange={(e) => set("savePhoto")(e.target.checked)} />Keep this photo in my history</label>}
        {error && <p className="error" role="alert">{error}</p>}
        <button className="submit" disabled={busy} onClick={submit}>{busy ? (photo ? "Analysing photo…" : "Building plan…") : "Get my result"}</button>
        <p className="hint">{user ? "Your photo is deleted after analysis unless you choose to keep it." : "You are not signed in. Nothing will be stored."}</p>
      </section>
      <aside className="panel info">
        <h2>For a useful photo</h2>
        <ul>
          <li>Face a window in daylight. Avoid flash.</li>
          <li>Remove make-up and turn off filters.</li>
          <li>For acne, show the whole face. For one patch, take a close-up.</li>
          <li>Use the same place and distance each time.</li>
        </ul>
        <div className="callout"><b>What it can suggest</b><p>17 visual patterns, including acne, rosacea, eczema, psoriasis, fungal infection, pigmentation, vitiligo and growths that need a check. It cannot rule anything out.</p></div>
      </aside>
      {crop && <ImageCropperModal file={crop} onConfirmCrop={use} onCancel={() => { if (raw && !photo) use(raw); setCrop(null); }} />}
    </div>
  );
}
