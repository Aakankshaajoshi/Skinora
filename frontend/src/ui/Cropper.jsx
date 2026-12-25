import { useEffect, useRef, useState } from "react";
import { Dialog } from "./bits";

/** Square crop with drag, corner resize and a size slider. Starts with the largest centred square. */
export default function Cropper({ file, onDone, onCancel }) {
  const [url, setUrl] = useState("");
  const [dim, setDim] = useState(null);
  const [box, setBox] = useState(null); // x, y and size in image pixels
  const [bad, setBad] = useState(false);
  const img = useRef(null), grab = useRef(null);
  useEffect(() => { const u = URL.createObjectURL(file); setUrl(u); return () => URL.revokeObjectURL(u); }, [file]);

  const fit = (b) => {
    const s = Math.max(Math.min(120, dim.min), Math.min(b.s, dim.min));
    return { s, x: Math.max(0, Math.min(dim.w - s, b.x)), y: Math.max(0, Math.min(dim.h - s, b.y)) };
  };
  function loaded(e) {
    const w = e.target.naturalWidth, h = e.target.naturalHeight, min = Math.min(w, h);
    setDim({ w, h, min });
    setBox({ s: min, x: (w - min) / 2, y: (h - min) / 2 });
  }
  function down(e, mode) {
    e.stopPropagation();
    e.currentTarget.setPointerCapture(e.pointerId);
    grab.current = { mode, x: e.clientX, y: e.clientY, box, k: dim.w / img.current.clientWidth };
  }
  function move(e) {
    const g = grab.current;
    if (!g) return;
    const dx = (e.clientX - g.x) * g.k, dy = (e.clientY - g.y) * g.k;
    setBox(fit(g.mode === "size" ? { ...g.box, s: Math.min(g.box.s + Math.max(dx, dy), dim.w - g.box.x, dim.h - g.box.y) } : { ...g.box, x: g.box.x + dx, y: g.box.y + dy }));
  }
  const up = () => { grab.current = null; };
  const nudge = (e) => {
    const d = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] }[e.key];
    if (d) { e.preventDefault(); setBox((b) => fit({ ...b, x: b.x + d[0] * dim.min * 0.03, y: b.y + d[1] * dim.min * 0.03 })); }
  };
  const resize = (v) => setBox((b) => { const s = (v / 100) * dim.min; return fit({ s, x: b.x + (b.s - s) / 2, y: b.y + (b.s - s) / 2 }); });
  function done() {
    const n = Math.round(Math.min(box.s, 1600)), c = document.createElement("canvas");
    c.width = c.height = n;
    const g = c.getContext("2d");
    g.imageSmoothingQuality = "high";
    g.drawImage(img.current, box.x, box.y, box.s, box.s, 0, 0, n, n);
    c.toBlob((b) => (b ? onDone(new File([b], "photo.jpg", { type: "image/jpeg" })) : setBad(true)), "image/jpeg", 0.95);
  }
  const pc = (v, of) => (v / of) * 100 + "%";
  return (
    <Dialog title="Frame your photo" onClose={onCancel}>
      <h2>Frame your photo</h2>
      <p>For acne, keep the whole face with hair and chin inside. For one patch, move in close.</p>
      {bad ? <p className="note bad" role="alert"><span>This photo could not be opened. Choose another one.</span></p> : (
        <div className="cropper">
          {url && <img ref={img} src={url} alt="" draggable={false} onLoad={loaded} onError={() => setBad(true)} />}
          {box && (
            <div className="cropbox" tabIndex={0} role="group" aria-label="Crop area. Move it with the arrow keys." style={{ left: pc(box.x, dim.w), top: pc(box.y, dim.h), width: pc(box.s, dim.w), height: pc(box.s, dim.h) }}
              onPointerDown={(e) => down(e, "move")} onPointerMove={move} onPointerUp={up} onPointerCancel={up} onKeyDown={nudge}>
              <span onPointerDown={(e) => down(e, "size")} onPointerMove={move} onPointerUp={up} />
            </div>
          )}
        </div>
      )}
      {box && !bad && <label className="range">Crop size<input type="range" min="25" max="100" value={Math.round((box.s / dim.min) * 100)} onChange={(e) => resize(+e.target.value)} /></label>}
      <div className="actions end">
        <button className="btn ghost" onClick={onCancel}>Cancel</button>
        <button className="btn" disabled={!box || bad} onClick={done}>Use this photo</button>
      </div>
    </Dialog>
  );
}
