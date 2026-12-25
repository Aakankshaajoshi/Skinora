import { useState } from "react";
import { Link } from "react-router-dom";
import { Download, Eye, EyeOff, LogOut, Trash2 } from "lucide-react";
import { api, day, save, setToken } from "../api";
import { Dialog, Note, Segments } from "../ui/bits";

function Settings({ user, setUser, theme, setTheme, toast }) {
  const [error, setError] = useState(""), [ask, setAsk] = useState(false);
  const leave = () => { setToken(null); setUser(null); };
  const act = (fn) => async () => { setError(""); try { await fn(); } catch (x) { setError(x.message); } };
  return (
    <div className="settings">
      <header className="pagehead"><div><h1>{user.full_name || "Your account"}</h1><p>{user.email}, joined {day(user.created_at, true)}</p></div><button className="btn ghost" onClick={leave}><LogOut size={18} />Sign out</button></header>
      {error && <Note tone="bad">{error}</Note>}
      <section className="block"><h2>Appearance</h2><Segments name="theme" legend="Theme" options={[["light", "Light"], ["dark", "Dark"]]} value={theme} onChange={setTheme} /></section>
      <section className="block"><h2>Your data</h2><p>Photos are kept only when you choose to keep them. You can take everything with you or remove it.</p>
        <div className="actions">
          <button className="btn ghost" onClick={act(async () => { save(new Blob([JSON.stringify(await api("/me/export"), null, 2)], { type: "application/json" }), "skinora-data.json"); toast("Data downloaded"); })}><Download size={18} />Download my data</button>
          <button className="btn ghost danger" onClick={() => setAsk(true)}><Trash2 size={18} />Delete account</button>
        </div>
      </section>
      <section className="block"><h2>About SKINORA</h2><p>An educational student project from TSEC, University of Mumbai. It is not a medical device.</p><Link className="textlink" to="/accuracy">How accurate is it?</Link></section>
      {ask && <Dialog title="Delete your account?" onClose={() => setAsk(false)}><h2>Delete your account?</h2><p>Your account, all check-ins and kept photos are removed for good.</p><div className="actions end"><button className="btn ghost" onClick={() => setAsk(false)}>Keep my account</button><button className="btn bad" onClick={act(async () => { await api("/me", { method: "DELETE" }); toast("Account deleted"); leave(); })}>Delete account</button></div></Dialog>}
    </div>
  );
}

export default function Account({ user, setUser, onDone, ...rest }) {
  const [mode, setMode] = useState("login"), [f, setF] = useState({ email: "", password: "", full_name: "" });
  const [error, setError] = useState(""), [busy, setBusy] = useState(false), [show, setShow] = useState(false);
  const set = (k) => (e) => setF({ ...f, [k]: e.target.value }), reg = mode === "register";
  if (user) return <Settings user={user} setUser={setUser} {...rest} />;
  async function submit(e) {
    e.preventDefault(); setBusy(true); setError("");
    try {
      const r = await api("/auth/" + mode, { method: "POST", json: reg ? f : { email: f.email, password: f.password } });
      setToken(r.access_token); setUser(r.user); onDone();
    } catch (x) { setError(x.message); setBusy(false); }
  }
  return (
    <div className="auth">
      <div className="authside"><h1>Follow your skin over time</h1><ul><li>Weekly check-ins with charts</li><li>Before and after, side by side</li><li>A PDF report for your doctor</li></ul><p>Photos are not kept unless you say so.</p></div>
      <form onSubmit={submit}>
        <h2>{reg ? "Create your account" : "Sign in"}</h2>
        {reg && <label>Name, optional<input autoComplete="name" value={f.full_name} onChange={set("full_name")} /></label>}
        <label>Email<input type="email" required autoComplete="email" value={f.email} onChange={set("email")} /></label>
        <label>Password<span className="pw"><input type={show ? "text" : "password"} required minLength={reg ? 8 : 1} aria-describedby={reg ? "pwh" : undefined} autoComplete={reg ? "new-password" : "current-password"} value={f.password} onChange={set("password")} /><button type="button" aria-label={show ? "Hide password" : "Show password"} onClick={() => setShow(!show)}>{show ? <EyeOff size={19} /> : <Eye size={19} />}</button></span></label>
        {reg && <small id="pwh">At least 8 characters, with a letter and a number.</small>}
        {error && <Note tone="bad">{error}</Note>}
        <button className="btn" disabled={busy}>{busy ? "One moment" : reg ? "Create account" : "Sign in"}</button>
        <button type="button" className="textlink" onClick={() => { setMode(reg ? "login" : "register"); setError(""); }}>{reg ? "I already have an account" : "Create an account"}</button>
      </form>
    </div>
  );
}
