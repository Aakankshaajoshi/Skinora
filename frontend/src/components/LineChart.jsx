import { useState } from "react";
import { day, stamp } from "../api";

/** One measurement over time. Hover, touch or arrow keys show each value. */
export default function LineChart({ title, note, points, max, format = (v) => v, change }) {
  const [i, setI] = useState(null);
  const W = 320, H = 132, L = 30, R = 14, T = 12, B = 24;
  const t = points.map((p) => +new Date(p.at));
  const span = t.at(-1) - t[0] || 1;
  const top = max ?? Math.max(4, Math.ceil(Math.max(...points.map((p) => p.value)) * 1.15));
  const x = (k) => (points.length === 1 ? (L + W - R) / 2 : L + ((t[k] - t[0]) / span) * (W - L - R));
  const y = (v) => H - B - (v / top) * (H - T - B);
  const at = i ?? points.length - 1;
  const move = (e) => {
    const b = e.currentTarget.getBoundingClientRect();
    const px = ((e.clientX - b.left) / b.width) * W;
    setI(points.reduce((best, _, k) => (Math.abs(x(k) - px) < Math.abs(x(best) - px) ? k : best), 0));
  };
  const key = (e) => {
    if (e.key === "ArrowLeft") setI(Math.max(0, at - 1));
    if (e.key === "ArrowRight") setI(Math.min(points.length - 1, at + 1));
  };
  return (
    <figure className="linechart">
      <figcaption>
        <b>{title}</b>
        <span className="lc-value">{format(points[at].value, points[at])}</span>
      </figcaption>
      <svg viewBox={`0 0 ${W} ${H}`} role="img" tabIndex={0} onPointerMove={move} onPointerLeave={() => setI(null)} onKeyDown={key} onBlur={() => setI(null)}
        aria-label={`${title}: ` + points.map((p) => `${day(p.at)} ${format(p.value, p)}`).join(", ")}>
        {[0, top / 2, top].map((v) => (
          <g key={v}>
            <line x1={L} x2={W - R} y1={y(v)} y2={y(v)} className="grid" />
            <text x={L - 6} y={y(v) + 4} textAnchor="end">{+v.toFixed(1)}</text>
          </g>
        ))}
        {i != null && <line x1={x(i)} x2={x(i)} y1={T} y2={H - B} className="cross" />}
        <polyline points={points.map((p, k) => `${x(k)},${y(p.value)}`).join(" ")} />
        {points.map((p, k) => (points.length < 13 || k === at) && <circle key={k} cx={x(k)} cy={y(p.value)} r={k === at ? 5 : 3.5} />)}
        <text x={points.length === 1 ? x(0) : L} y={H - 6} textAnchor={points.length === 1 ? "middle" : "start"}>{day(points[0].at)}</text>
        {points.length > 1 && <text x={W - R} y={H - 6} textAnchor="end">{day(points.at(-1).at)}</text>}
      </svg>
      <small>{i != null ? stamp(points[i].at) : change == null ? note : `${change > 0 ? "Up" : change < 0 ? "Down" : "No change"}${change ? " " + Math.abs(+change.toFixed(1)) : ""} since the first check-in`}</small>
    </figure>
  );
}
