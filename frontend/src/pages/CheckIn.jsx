import { useEffect, useRef, useState } from "react";
import { useNavigate } from "react-router-dom";
import { Camera as CameraIcon, ImageUp, Phone } from "lucide-react";
import { api } from "../api";
import Camera from "../ui/Camera";
import Cropper from "../ui/Cropper";
import Result from "../ui/Result";
import { Note, Segments } from "../ui/bits";

const STEPS = ["Photo", "Your skin", "Warning signs"];
const SKIN = { Oily: "Shiny by midday", Dry: "Tight or flaky", Combination: "Oily T-zone, dry cheeks", Normal: "Rarely a problem", Sensitive: "Stings or reddens easily", "Not sure": "That's fine" };

export default function CheckIn({ user, toast }) {
  const go = useNavigate();
  const [opt, setOpt] = useState(null);
  const [step, setStep] = useState(0);
  const [f, setF] = useState({ skin: "Not sure", age: "18–25", concerns: [], sensitivity: "Sometimes", severity: 2, flags: [], pregnant: false, keep: false });
  const [photo, setPhoto] = useState(null), [preview, setPreview] = useState(""), [raw, setRaw] = useState(null);
  const [crop, setCrop] = useState(null), [camera, setCamera] = useState(false), [over, setOver] = useState(false);
  const [busy, setBusy] = useState(false), [error, setError] = useState(""), [result, setResult] = useState(null);
  const input = useRef(null), head = useRef(null);
  const set = (k) => (v) => setF((o) => ({ ...o, [k]: v }));
  const toggle = (k, x) => setF((o) => ({ ...o, [k]: o[k].includes(x) ? o[k].filter((y) => y !== x) : [...o[k], x] }));

  useEffect(() => { api("/options").then(setOpt).catch((e) => setError(e.message)); }, []);
  useEffect(() => () => { if (preview) URL.revokeObjectURL(preview); }, [preview]);

  const move = (n) => { setStep(n); setError(""); window.scrollTo({ top: 0 }); setTimeout(() => head.current?.focus(), 0); };
  function pick(file) {
    if (input.current) input.current.value = "";
    if (!file) return;
    if (!["image/jpeg", "image/png", "image/webp"].includes(file.type)) return setError("Choose a JPG, PNG or WEBP photo.");
    if (file.size > 8 * 1024 * 1024) return setError("Choose a photo under 8 MB.");
    setError(""); setRaw(file); setCrop(file);
  }
  function restart() { setResult(null); setPhoto(null); setPreview(""); setRaw(null); setF((o) => ({ ...o, flags: [] })); move(0); }
  async function submit() {
    setBusy(true); setError(""); window.scrollTo({ top: 0 });
    const d = new FormData();
    Object.entries({ skin_type: f.skin, age_range: f.age, concerns: JSON.stringify(f.concerns), sensitivity: f.sensitivity, severity: f.severity, red_flags: JSON.stringify(f.flags), pregnant: f.pregnant, save_photo: f.keep }).forEach(([k, v]) => d.append(k, v));
    if (photo) d.append("photo", photo);
    try { const r = await api("/analyze", { method: "POST", form: d }); setResult(r); if (r.saved) toast("Check-in saved"); } catch (e) { setError(e.message); }
    setBusy(false);
  }

  if (result) return <Result data={result} onRestart={restart} onSignIn={() => go("/account")} toast={toast} />;
  if (busy) return (
    <div className="working" role="status">
      <div className="scan">{preview ? <img src={preview} alt="" /> : <span />}</div>
      <h1>{photo ? "Looking at your photo" : "Building your plan"}</h1>
      <p>{photo ? "Checking light and focus, comparing 17 conditions and counting spots. This usually takes a few seconds." : "This takes a moment."}</p>
    </div>
  );

  return (
    <div className="wizard">
      <ol className="steps" aria-label="Progress">
        {STEPS.map((s, i) => <li key={s} className={i === step ? "on" : i < step ? "past" : ""} aria-current={i === step ? "step" : undefined}><button disabled={i >= step} onClick={() => move(i)}>{s}</button></li>)}
      </ol>

      {step === 0 && (
        <>
          <h1 ref={head} tabIndex={-1}>Add a photo of your skin</h1>
          <div className="photostep">
            <div className={"drop" + (over ? " over" : "") + (preview ? " has" : "")} onDragOver={(e) => { e.preventDefault(); setOver(true); }} onDragLeave={() => setOver(false)} onDrop={(e) => { e.preventDefault(); setOver(false); pick(e.dataTransfer.files?.[0]); }}>
              <input ref={input} type="file" accept="image/png,image/jpeg,image/webp" hidden onChange={(e) => pick(e.target.files?.[0])} />
              {preview ? <img src={preview} alt="Your photo, cropped" /> : <button onClick={() => input.current.click()}><b>Choose a photo</b>or drop one here<small>JPG, PNG or WEBP, up to 8 MB</small></button>}
            </div>
            <div className="photoside">
              <div className="actions">
                <button className={preview ? "btn ghost" : "btn"} onClick={() => setCamera(true)}><CameraIcon size={19} />{preview ? "Retake" : "Use camera"}</button>
                <button className="btn ghost" onClick={() => input.current.click()}><ImageUp size={19} />{preview ? "Replace" : "Upload"}</button>
                {preview && <button className="btn ghost" onClick={() => setCrop(raw)}>Adjust crop</button>}
              </div>
              <h2>For a result you can compare</h2>
              <ul className="plain">
                <li>Face a window. Daylight beats flash.</li>
                <li>No make-up and no filters.</li>
                <li>Whole face for acne, close-up for one patch.</li>
                <li>Same place and distance every time.</li>
              </ul>
              {user && photo && <label className="check"><input type="checkbox" checked={f.keep} onChange={(e) => set("keep")(e.target.checked)} /><span>Keep this photo in my history<small>Otherwise it is dropped after the analysis.</small></span></label>}
              {!user && <Note>You are not signed in, so nothing will be saved.</Note>}
            </div>
          </div>
        </>
      )}

      {step === 1 && (
        <>
          <h1 ref={head} tabIndex={-1}>Tell us about your skin</h1>
          <Segments cards name="skin" legend="Skin type" value={f.skin} onChange={set("skin")} options={(opt?.skin_types || Object.keys(SKIN)).map((x) => [x, x, SKIN[x]])} />
          <fieldset className="choice"><legend>What would you like to track?</legend>
            <div>{opt?.concerns.map((x) => <label key={x} className={f.concerns.includes(x) ? "on" : ""}><input type="checkbox" checked={f.concerns.includes(x)} onChange={() => toggle("concerns", x)} /><b>{x}</b></label>)}</div>
          </fieldset>
          <Segments name="sev" legend="How much does it bother you today?" value={f.severity} onChange={set("severity")} options={[[1, "1", "Not much"], [2, "2"], [3, "3"], [4, "4"], [5, "5", "A lot"]]} />
          <div className="two">
            <Segments name="sens" legend="Does your skin react easily?" value={f.sensitivity} onChange={set("sensitivity")} options={opt?.sensitivity || ["Rarely", "Sometimes", "Often"]} />
            <Segments name="age" legend="Age" value={f.age} onChange={set("age")} options={opt?.ages || ["18–25"]} />
          </div>
        </>
      )}

      {step === 2 && (
        <>
          <h1 ref={head} tabIndex={-1}>Do any of these apply?</h1>
          <p className="sub">These matter more than the photo. Leave them empty if none apply.</p>
          <div className="flags">
            {opt?.red_flags.map((r) => <label key={r.id} className={f.flags.includes(r.id) ? "check on" : "check"}><input type="checkbox" checked={f.flags.includes(r.id)} onChange={() => toggle("flags", r.id)} /><span>{r.label}</span></label>)}
          </div>
          {f.flags.includes("breathing_swelling") && <div className="sos" role="alert"><Phone size={22} aria-hidden="true" /><p><b>Get emergency help now.</b> Call 112 in India, or your local emergency number. Do not wait for this result.</p></div>}
          <label className="check apart"><input type="checkbox" checked={f.pregnant} onChange={(e) => set("pregnant")(e.target.checked)} /><span>I am pregnant or breastfeeding<small>Some acne treatments are not safe then, so the plan changes.</small></span></label>
        </>
      )}

      {error && <Note tone="bad">{error}</Note>}
      <footer className="wizfoot">
        {step > 0 ? <button className="btn ghost" onClick={() => move(step - 1)}>Back</button> : <span />}
        {step === 0 && !photo && <button className="btn ghost" onClick={() => move(1)}>Continue without a photo</button>}
        {(step > 0 || photo) && (step < 2 ? <button className="btn" onClick={() => move(step + 1)}>Continue</button> : <button className="btn" onClick={submit}>Get my result</button>)}
      </footer>
      {crop && <Cropper file={crop} onCancel={() => setCrop(null)} onDone={(x) => { setPhoto(x); setPreview(URL.createObjectURL(x)); setCrop(null); }} />}
      {camera && <Camera onCancel={() => setCamera(false)} onCapture={(x) => { setCamera(false); setRaw(x); setCrop(x); }} />}
    </div>
  );
}
