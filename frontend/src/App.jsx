import { Suspense, lazy, useCallback, useEffect, useRef, useState } from "react";
import { Link, NavLink, Navigate, Route, Routes, useLocation, useNavigate } from "react-router-dom";
import { BookOpen, Check, CircleUser, FlaskConical, Gauge, House, LineChart, Menu, Moon, Plus, ScanFace, Stethoscope, Sun, Workflow } from "lucide-react";
import { api, hasToken } from "./api";
import { applyTheme, read } from "./store";
import { Dialog, Skeleton } from "./ui/bits";
import Account from "./pages/Account";
import CheckIn from "./pages/CheckIn";
import Home from "./pages/Home";
import Ingredients from "./pages/Ingredients";
import Learn from "./pages/Learn";
import Progress from "./pages/Progress";

const Clinics = lazy(() => import("./pages/Clinics"));
const Accuracy = lazy(() => import("./pages/Accuracy"));
const Project = lazy(() => import("./pages/Project"));
const Review = lazy(() => import("./pages/Review"));

const GROUPS = [
  ["Your skin", [["/", "Home", House], ["/progress", "Progress", LineChart]]],
  ["Care", [["/clinics", "Dermatologists", Stethoscope], ["/ingredients", "Ingredients", FlaskConical], ["/library", "Conditions", BookOpen]]],
  ["The project", [["/how", "How it works", Workflow], ["/accuracy", "Accuracy", Gauge]]],
];
const ALL = [...GROUPS.flatMap(([, x]) => x), ["/check", "New check-in"], ["/account", "Account"], ["/review", "Second opinion"]];
const Mark = () => <svg viewBox="0 0 48 48" aria-hidden="true"><circle cx="21" cy="21" r="15" /><circle cx="25" cy="18" r="4" /><path d="M32 32l11 11" /></svg>;
const Item = ({ to, name, icon: I, onClick }) => <NavLink to={to} end={to === "/"} onClick={onClick}><I size={20} aria-hidden="true" /><span>{name}</span></NavLink>;

export default function App() {
  const [user, setUser] = useState(null), [ready, setReady] = useState(!hasToken()), [more, setMore] = useState(false);
  const [theme, setTheme] = useState(() => read("look", "dark")), [toastMsg, setToast] = useState("");
  const timer = useRef(0), loc = useLocation(), go = useNavigate();
  const toast = useCallback((m) => { setToast(m); clearTimeout(timer.current); timer.current = setTimeout(() => setToast(""), 3500); }, []);
  useEffect(() => applyTheme(theme), [theme]);
  useEffect(() => {
    if (hasToken()) api("/me").then(setUser).catch(() => {}).finally(() => setReady(true));
    const out = () => setUser(null);
    window.addEventListener("skinora-signed-out", out);
    return () => window.removeEventListener("skinora-signed-out", out);
  }, []);
  const page = ALL.find(([p]) => (p === "/" ? loc.pathname === "/" : loc.pathname.startsWith(p)))?.[1] || "Home";
  useEffect(() => { document.title = page + " | SKINORA"; window.scrollTo(0, 0); }, [page, loc.pathname]);
  const dark = theme === "dark", flip = () => setTheme(dark ? "light" : "dark"), who = user ? user.full_name?.split(" ")[0] || "Account" : "Sign in";
  const ThemeBtn = <button className="themebtn" onClick={flip}>{dark ? <Sun size={20} aria-hidden="true" /> : <Moon size={20} aria-hidden="true" />}<span>{dark ? "Light mode" : "Dark mode"}</span></button>;
  const Toast = <div className="toastwrap" role="status" aria-live="polite">{toastMsg && <div className="toast"><Check size={18} />{toastMsg}</div>}</div>;

  if (loc.pathname.startsWith("/review/")) return (
    <div className="solo"><header><span className="logo"><Mark /><b>Skinora</b></span>{ThemeBtn}</header>
      <main id="main"><Suspense fallback={<Skeleton h={400} />}><Routes><Route path="/review/:code" element={<Review />} /></Routes></Suspense></main></div>
  );
  return (
    <div className="app">
      <a className="skip" href="#main" onClick={(e) => { e.preventDefault(); document.getElementById("main").focus(); }}>Skip to content</a>
      <aside className="rail">
        <Link className="logo" to="/" aria-label="SKINORA home"><Mark /><b>Skinora</b></Link>
        <NavLink className="btn pink newcheck" to="/check"><Plus size={20} aria-hidden="true" /><span>New check-in</span></NavLink>
        <nav aria-label="Main">{GROUPS.map(([g, items]) => <div key={g}><h2>{g}</h2>{items.map(([p, n, I]) => <Item key={p} to={p} name={n} icon={I} />)}</div>)}</nav>
        <div className="railfoot">{ThemeBtn}<Item to="/account" name={who} icon={CircleUser} /></div>
      </aside>
      <div className="mobilebar"><Link className="logo" to="/"><Mark /><b>Skinora</b></Link>{ThemeBtn}<Link to="/account" aria-label={user ? "Account" : "Sign in"}><CircleUser size={23} aria-hidden="true" /></Link></div>
      <main id="main" tabIndex={-1}>
        {ready ? (
          <Suspense fallback={<Skeleton h={400} />}>
            <Routes>
              <Route path="/" element={<Home key={user?.id} user={user} />} />
              <Route path="/check" element={<CheckIn key={loc.key} user={user} toast={toast} />} />
              {["/progress", "/progress/:id"].map((p) => <Route key={p} path={p} element={user ? <Progress toast={toast} /> : <Navigate to="/account" replace />} />)}
              <Route path="/library" element={<Learn />} />
              <Route path="/ingredients" element={<Ingredients />} />
              <Route path="/clinics" element={<Clinics />} />
              <Route path="/accuracy" element={<Accuracy />} />
              <Route path="/how" element={<Project />} />
              <Route path="/account" element={<Account user={user} setUser={setUser} theme={theme} setTheme={setTheme} toast={toast} onDone={() => go("/")} />} />
              <Route path="*" element={<Navigate to="/" replace />} />
            </Routes>
          </Suspense>
        ) : <Skeleton h={400} />}
      </main>
      <nav className="tabbar" aria-label="Main">
        <Item to="/" name="Home" icon={House} /><Item to="/progress" name="Progress" icon={LineChart} />
        <NavLink className="scanlink" to="/check" aria-label="New check-in"><ScanFace size={27} aria-hidden="true" /></NavLink>
        <Item to="/clinics" name="Doctors" icon={Stethoscope} />
        <button onClick={() => setMore(true)}><Menu size={20} aria-hidden="true" /><span>More</span></button>
      </nav>
      {more && <Dialog title="More pages" onClose={() => setMore(false)}><nav className="moremenu" aria-label="More pages">{GROUPS.slice(1).flatMap(([, x]) => x).filter(([p]) => p !== "/clinics").map(([p, n, I]) => <Item key={p} to={p} name={n} icon={I} onClick={() => setMore(false)} />)}</nav><div className="actions end"><button className="btn ghost" onClick={() => setMore(false)}>Close</button></div></Dialog>}
      {Toast}
    </div>
  );
}
