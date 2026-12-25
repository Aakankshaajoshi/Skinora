import { useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { Check, ChevronRight, FlaskConical, Layers, Moon, Stethoscope, Sun, UserRoundCheck } from "lucide-react";
import { api, day, words } from "../api";
import { read, write } from "../store";
import Face from "../ui/Face";
import Lens from "../ui/Lens";
import { Spark } from "../ui/Chart";
import { LevelTag, Skeleton } from "../ui/bits";

const TOOLS = [
  [Stethoscope, "/clinics", "Dermatologists near you", "Suggestions with the reason for each one"],
  [UserRoundCheck, "/check", "Second opinion", "Send a doctor a private link to your check-in"],
  [FlaskConical, "/ingredients", "Ingredient checker", "Find out what a cream contains before you use it"],
  [Layers, "/how", "Nothing hidden", "See how each of the three models voted, and why"],
];

function Welcome({ user }) {
  return (
    <>
      <section className="hero">
        <div>
          <h1>Look closer at your skin</h1>
          <p>Take a photo. SKINORA compares it with 17 skin conditions, shows you what it looked at, and tells you when to see a doctor.</p>
          <div className="actions">
            <Link className="btn pink" to="/check">Start a check-in</Link>
            {!user && <Link className="btn outline" to="/account">Sign in</Link>}
          </div>
        </div>
        <figure>
          <Lens className="round" base={<Face />} layer={<Face seen />} label="Illustrated face with a lens that shows skin zones and spots" start={[31, 52]} size={23} drift />
          <figcaption>Move the lens over the face</figcaption>
        </figure>
      </section>
      <section className="how">
        <h2>How a check-in works</h2>
        <ol>
          <li><b>Add a photo</b><p>Use the camera or upload one. You choose whether it is stored.</p></li>
          <li><b>Answer a few questions</b><p>Your skin type, what bothers you, and any warning signs.</p></li>
          <li><b>Read your result</b><p>A closest match when the models agree, a care plan, and how soon to see someone.</p></li>
        </ol>
      </section>
      <section className="tools">
        <h2>More than a photo check</h2>
        <ul>{TOOLS.map(([I, to, n, t]) => <li key={n}><Link to={to}><I size={26} aria-hidden="true" /><span><b>{n}</b><small>{t}</small></span><ChevronRight size={18} aria-hidden="true" /></Link></li>)}</ul>
      </section>
      <section className="honest">
        <h2>What to expect from it</h2>
        <p>In tests on 640 photos, the right condition was among its first three suggestions 91% of the time. It can still be wrong, and it sometimes names a condition on healthy skin. Use it to prepare for a doctor, not to replace one.</p>
        <Link className="textlink" to="/accuracy">See all test results</Link>
      </section>
    </>
  );
}

function Routine({ plan, userId }) {
  const [part, setPart] = useState(new Date().getHours() < 15 ? "morning" : "evening");
  const key = "routine_" + userId, today = new Date().toDateString();
  const [done, setDone] = useState(() => { const s = read(key, {}); return s.day === today ? s.done : []; });
  // The last evening line is advice for new products, not a daily step.
  const steps = plan.routine[part].filter((x) => !x.startsWith("Try new products"));
  const toggle = (id) => { const n = done.includes(id) ? done.filter((x) => x !== id) : [...done, id]; setDone(n); write(key, { day: today, done: n }); };
  const count = steps.filter((x) => done.includes(part + x)).length;
  return (
    <section className="panel routine">
      <header>
        <h2>Today's routine</h2>
        <div className="toggle" role="group" aria-label="Time of day">
          <button aria-pressed={part === "morning"} onClick={() => setPart("morning")}><Sun size={16} />Morning</button>
          <button aria-pressed={part === "evening"} onClick={() => setPart("evening")}><Moon size={16} />Evening</button>
        </div>
      </header>
      {steps.map((x) => (
        <label key={part + x} className={done.includes(part + x) ? "step done" : "step"}>
          <input type="checkbox" checked={done.includes(part + x)} onChange={() => toggle(part + x)} /><i><Check size={15} strokeWidth={3} /></i><span>{x}</span>
        </label>
      ))}
      <p className="muted" aria-live="polite">{count === steps.length ? "All done for this " + part + "." : count + " of " + steps.length + " done"}</p>
    </section>
  );
}

const TRENDS = [["lesion_count", "Spots", null, (v) => v], ["acne_score", "Acne grade", 3, (v) => ["Mild", "Moderate", "Severe", "Very severe"][Math.round(v)]], ["concern", "How much it bothers you", 5, (v) => v + " of 5"]];

export default function Home({ user }) {
  const [d, setD] = useState(null);
  const [error, setError] = useState("");
  useEffect(() => {
    if (!user) return;
    Promise.all([api("/assessments?limit=4"), api("/progress")])
      .then(async ([rows, series]) => setD({ rows, series, last: rows[0] && (await api("/assessments/" + rows[0].id)) }))
      .catch((e) => setError(e.message));
  }, [user]);
  if (!user) return <Welcome />;
  if (error) return <p className="note bad" role="alert"><span>{error}</span></p>;
  if (!d) return <><Skeleton h={300} /><Skeleton /></>;
  if (!d.last) return <Welcome user={user} />;
  const { last, rows, series } = d, h = new Date().getHours();
  const days = 7 - Math.floor((Date.now() - new Date(last.created_at)) / 864e5);
  const c = last.photo?.conditions, img = last.images?.view;
  const title = c ? (c.confident ? c.top[0].name : "No confident match") : last.answers.skin_type === "Not sure" ? "General check-in" : last.answers.skin_type + " skin";
  return (
    <>
      <header className="pagehead">
        <div><h1>{h < 12 ? "Good morning" : h < 17 ? "Good afternoon" : "Good evening"}{user.full_name && ", " + user.full_name.split(" ")[0]}</h1>
          <p>{days > 0 ? `Your next weekly check-in is in ${days} day${days === 1 ? "" : "s"}.` : "It has been a week or more. Time for a new check-in."}</p></div>
      </header>
      <div className="homegrid">
        <Link className={"latest" + (img ? "" : " noimg")} to={"/progress/" + last.id}>
          {img && <img src={img} alt="Photo from your last check-in" />}
          <div>
            <span className="when">Last check-in, {day(last.created_at)}</span>
            <h2>{title}</h2>
            <LevelTag level={last.plan.triage.level} />
            <p>{last.plan.triage.action}</p>
            <span className="go">Open result<ChevronRight size={18} /></span>
          </div>
        </Link>
        <Routine plan={last.plan} userId={user.id} />
      </div>
      <section className="trends">
        {TRENDS.filter(([k]) => series[k]).map(([k, n, max, f]) => {
          const s = series[k];
          return (
            <Link key={k} to={"/progress?m=" + k}>
              <span>{n}</span><b>{f(s.points.at(-1).value)}</b>
              {s.points.length > 1 ? <Spark points={s.points} max={max} /> : <small>One check-in so far</small>}
            </Link>
          );
        })}
      </section>
      <section>
        <div className="sectionhead"><h2>Recent check-ins</h2><Link className="textlink" to="/progress">See all</Link></div>
        <Rows rows={rows} />
      </section>
    </>
  );
}

export function Rows({ rows }) {
  return (
    <ul className="rows">
      {rows.map((x) => (
        <li key={x.id}>
          <Link to={"/progress/" + x.id}>
            <time dateTime={x.created_at}><b>{new Date(x.created_at).getDate()}</b>{new Date(x.created_at).toLocaleDateString([], { month: "short" })}</time>
            <span className="what"><b>{x.condition || (x.has_photo ? "No confident match" : "Questions only")}</b>
              <small>{[x.acne && words(x.acne) + " acne", x.lesions != null && x.lesions + (x.lesions === 1 ? " spot" : " spots"), "concern " + x.concern_score + " of 5"].filter(Boolean).join(", ")}</small></span>
            <LevelTag level={x.triage} /><ChevronRight size={18} aria-hidden="true" />
          </Link>
        </li>
      ))}
    </ul>
  );
}
