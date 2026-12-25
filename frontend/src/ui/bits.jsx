import { useEffect, useRef, useState } from "react";
import { AlertTriangle, CheckCircle2, Info, Siren, Stethoscope } from "lucide-react";

export const LEVEL = {
  routine: { icon: CheckCircle2, short: "Self-care" }, clinic: { icon: Stethoscope, short: "Clinic visit" },
  priority: { icon: AlertTriangle, short: "Dermatologist soon" }, urgent: { icon: AlertTriangle, short: "Doctor today" }, emergency: { icon: Siren, short: "Emergency" },
};
export const GRADES = ["mild", "moderate", "severe", "very_severe"];

export function LevelTag({ level }) {
  const { icon: I, short } = LEVEL[level];
  return <span className={"tag lv-" + level}><I size={15} aria-hidden="true" />{short}</span>;
}

export function Tabs({ items, value, onChange, label }) {
  const refs = useRef({});
  const key = (e) => {
    const i = items.findIndex(([k]) => k === value), d = { ArrowRight: 1, ArrowLeft: -1 }[e.key];
    if (!d) return;
    const k = items[(i + d + items.length) % items.length][0];
    onChange(k);
    refs.current[k]?.focus();
  };
  return (
    <div className="tabs" role="tablist" aria-label={label} onKeyDown={key}>
      {items.map(([k, n]) => <button key={k} ref={(el) => { refs.current[k] = el; }} role="tab" aria-selected={k === value} tabIndex={k === value ? 0 : -1} onClick={() => onChange(k)}>{n}</button>)}
    </div>
  );
}

/** One choice out of a few. Native radio inputs, so keyboard and screen readers work as expected. */
export function Segments({ name, legend, options, value, onChange, cards }) {
  return (
    <fieldset className={cards ? "choice cards" : "choice"}>
      <legend>{legend}</legend>
      <div>
        {options.map((o) => {
          const [v, title, text] = Array.isArray(o) ? o : [o, o];
          return (
            <label key={v} className={v === value ? "on" : ""}>
              <input type="radio" name={name} checked={v === value} onChange={() => onChange(v)} />
              <b>{title}</b>{text && <small>{text}</small>}
            </label>
          );
        })}
      </div>
    </fieldset>
  );
}

export function Meter({ value, muted, label }) {
  return <span className={"meter" + (muted ? " muted" : "")} role="img" aria-label={label}><i style={{ width: Math.max(1.5, value * 100) + "%" }} /></span>;
}

export function GradeScale({ grade, probabilities, unsure }) {
  const i = GRADES.indexOf(grade);
  return (
    <ol className={"grades" + (unsure ? " unsure" : "")}>
      {GRADES.map((g, k) => <li key={g} className={k === i ? "on" : ""} aria-current={k === i || undefined}><span /><b>{g === "very_severe" ? "Very severe" : g[0].toUpperCase() + g.slice(1)}</b><small>{Math.round((probabilities?.[g] || 0) * 100)}%</small></li>)}
    </ol>
  );
}

export function Note({ children, tone = "info" }) {
  return <p className={"note " + tone} role={tone === "bad" ? "alert" : undefined}>{tone === "bad" ? <AlertTriangle size={18} /> : <Info size={18} />}<span>{children}</span></p>;
}

export const Skeleton = ({ h = 180 }) => <div className="skeleton" style={{ height: h }} role="status" aria-label="Loading" />;

export function Empty({ title, text, children }) {
  return <div className="empty"><span className="empty-lens" aria-hidden="true" /><h2>{title}</h2><p>{text}</p>{children}</div>;
}

export function Dialog({ title, onClose, children, wide }) {
  const ref = useRef(null);
  useEffect(() => { const d = ref.current; if (!d.open) { d.showModal(); d.focus(); d.scrollTop = 0; } return () => d.close(); }, []);
  return (
    <dialog ref={ref} tabIndex={-1} className={wide ? "wide" : ""} aria-label={title} onCancel={(e) => { e.preventDefault(); onClose(); }} onMouseDown={(e) => { if (e.target === ref.current) onClose(); }}>
      <div className="dialog-in">{children}</div>
    </dialog>
  );
}

export function useWidth() {
  const ref = useRef(null);
  const [w, setW] = useState(600);
  useEffect(() => {
    const o = new ResizeObserver(([e]) => setW(e.contentRect.width));
    o.observe(ref.current);
    return () => o.disconnect();
  }, []);
  return [ref, w];
}
