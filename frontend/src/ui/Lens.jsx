import { useEffect, useRef, useState } from "react";

/**
 * Two aligned layers. The top layer shows only inside a round lens that follows the pointer,
 * a finger or the arrow keys. With `full` the whole top layer is shown.
 */
export default function Lens({ base, layer, full = false, label, start = [50, 50], size = 24, className = "", drift = false }) {
  const box = useRef(null);
  const [at, setAt] = useState(start);
  const [idle, setIdle] = useState(drift);
  // On the welcome page the lens wanders slowly until someone takes it over.
  useEffect(() => {
    if (!idle || window.matchMedia("(prefers-reduced-motion: reduce)").matches) return;
    let id, t0;
    const step = (t) => { t0 ??= t; const a = (t - t0) / 2600; setAt([start[0] + 20 * (1 - Math.cos(a)), start[1] + 13 * Math.sin(a * 1.4)]); id = requestAnimationFrame(step); };
    id = requestAnimationFrame(step);
    return () => cancelAnimationFrame(id);
  }, [idle]); // eslint-disable-line react-hooks/exhaustive-deps
  const clamp = (v) => Math.max(0, Math.min(100, v));
  const move = (e) => {
    setIdle(false);
    const r = box.current.getBoundingClientRect();
    setAt([clamp(((e.clientX - r.left) / r.width) * 100), clamp(((e.clientY - r.top) / r.height) * 100)]);
  };
  const key = (e) => {
    const d = { ArrowLeft: [-5, 0], ArrowRight: [5, 0], ArrowUp: [0, -5], ArrowDown: [0, 5] }[e.key];
    if (!d) return;
    e.preventDefault();
    setIdle(false);
    setAt(([x, y]) => [clamp(x + d[0]), clamp(y + d[1])]);
  };
  const lens = layer && !full;
  return (
    <div ref={box} className={"lens " + className} role={lens ? "group" : undefined} tabIndex={lens ? 0 : undefined}
      aria-label={lens ? label + ". Use the arrow keys to move the lens." : undefined}
      onPointerDown={lens ? move : undefined} onPointerMove={lens ? move : undefined} onKeyDown={lens ? key : undefined}>
      <div className="lens-layer">{base}</div>
      {layer && <div className="lens-layer" style={lens ? { clipPath: `circle(${size}% at ${at[0]}% ${at[1]}%)` } : undefined}>{layer}</div>}
      {lens && <span className="lens-ring" style={{ left: at[0] + "%", top: at[1] + "%", width: size * 2 + "%" }} aria-hidden="true" />}
    </div>
  );
}
