import { useState } from "react";
import { day, stamp } from "../api";
import { useWidth } from "./bits";

export function Spark({ points, max }) {
  const top = max ?? Math.max(1, ...points.map((p) => p.value)), n = points.length;
  const xy = points.map((p, i) => [n === 1 ? 50 : 4 + (i / (n - 1)) * 92, 30 - (p.value / top) * 26]);
  return (
    <svg className="spark" viewBox="0 0 100 34" preserveAspectRatio="none" aria-hidden="true">
      <polyline points={xy.map((q) => q.join()).join(" ")} vectorEffect="non-scaling-stroke" />
    </svg>
  );
}

/** One measurement over time, with pointer, touch and arrow-key read-out. */
export default function Chart({ title, points, max, ticks, format }) {
  const [ref, W] = useWidth();
  const [hover, setHover] = useState(null);
  const H = 290, L = ticks ? 92 : 40, R = 18, T = 18, B = 34;
  const top = max ?? Math.max(4, Math.ceil((Math.max(...points.map((p) => p.value)) * 1.15) / 4) * 4);
  const t = points.map((p) => +new Date(p.at)), span = t.at(-1) - t[0] || 1;
  const x = (i) => (points.length === 1 ? (L + W - R) / 2 : L + ((t[i] - t[0]) / span) * (W - L - R));
  const y = (v) => H - B - (v / top) * (H - T - B);
  const at = Math.min(hover ?? points.length - 1, points.length - 1);
  const move = (e) => {
    const px = e.clientX - e.currentTarget.getBoundingClientRect().left;
    setHover(points.reduce((b, _, i) => (Math.abs(x(i) - px) < Math.abs(x(b) - px) ? i : b), 0));
  };
  const key = (e) => {
    const d = { ArrowLeft: -1, ArrowRight: 1 }[e.key];
    if (d) { e.preventDefault(); setHover(Math.max(0, Math.min(points.length - 1, at + d))); }
  };
  const line = points.map((p, i) => `${x(i)},${y(p.value)}`);
  const lab = points.length === 1 ? [0] : points.length < 3 || W < 480 ? [0, points.length - 1] : [0, Math.round((points.length - 1) / 2), points.length - 1];
  return (
    <figure className="chart" ref={ref}>
      <figcaption><b>{format(points[at].value)}</b><span>{stamp(points[at].at)}</span></figcaption>
      <svg width={W} height={H} role="img" tabIndex={0} onPointerMove={move} onPointerLeave={() => setHover(null)} onKeyDown={key} onBlur={() => setHover(null)}
        aria-label={title + ": " + points.map((p) => day(p.at) + " " + format(p.value)).join(", ")}>
        {(ticks || [0, top / 2, top].map((v) => [v, v])).map(([v, n]) => (
          <g key={v}><line x1={L} x2={W - R} y1={y(v)} y2={y(v)} className="grid" /><text x={L - 10} y={y(v) + 4} textAnchor="end">{n}</text></g>
        ))}
        {points.length > 1 && <polygon className="area" points={`${x(0)},${y(0)} ${line.join(" ")} ${x(points.length - 1)},${y(0)}`} />}
        <line x1={x(at)} x2={x(at)} y1={T} y2={H - B} className="cross" />
        <polyline points={line.join(" ")} />
        {points.map((p, i) => <circle key={i} cx={x(i)} cy={y(p.value)} r={i === at ? 7 : 4.5} className={i === at ? "on" : ""} />)}
        {lab.map((i) => <text key={i} x={x(i)} y={H - 10} textAnchor={points.length === 1 ? "middle" : i === 0 ? "start" : i === points.length - 1 ? "end" : "middle"}>{day(points[i].at)}</text>)}
      </svg>
    </figure>
  );
}
