import { useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { Camera, Filter, Layers, ListChecks, ScanFace, ScanSearch } from "lucide-react";
import { api } from "../api";

const STAGES = [
  [Camera, "Photo", "The browser crops the photo and sends it with the answers.", ["The server checks type, size and that the file opens as an image.", "It turns the photo upright and limits the long side to 1,600 pixels."], "React, FastAPI, Pillow", "routers/analyses.py"],
  [ScanFace, "Face", "YuNet finds the face and five points on it.", ["The points level the eyes and mark cheeks, forehead, nose and chin.", "Tight crops are tried again with a grey border, because faces are often missed there."], "YuNet, OpenCV", "vision/face.py"],
  [Filter, "Quality", "Blurred, dark or tiny photos are caught before any model runs.", ["Focus is the variance of the Laplacian. Few edges mean a blurred photo.", "A bad photo gets advice, not a guess."], "OpenCV", "vision/quality.py"],
  [Layers, "Three votes", "ResNet50, EfficientNetV2-S and TinyViT each rate 17 conditions.", ["Temperature scaling makes their percentages honest.", "A weighted average combines them. Below 69% no condition is named."], "PyTorch, timm", "vision/models.py"],
  [ScanSearch, "Spots and skin", "YOLO26n counts spots. Image filters measure redness, pores and more.", ["If a face is found, a second set of three models grades acne.", "Grad-CAM shows which areas influenced the two CNN models."], "ONNX Runtime, OpenCV", "vision/attributes.py"],
  [ListChecks, "Advice", "Readable rules choose one of five urgency levels.", ["Reported warning signs can only raise the level. The photo cannot lower it.", "The same level decides whether a skin clinic or a hospital is suggested first."], "Python", "services/recommend.py"],
];
const STACK = [["Models", "PyTorch, timm, Ultralytics, ONNX Runtime, OpenCV, scikit-learn"], ["Server", "Python, FastAPI, SQLAlchemy, Pydantic, bcrypt, JWT, ReportLab"], ["Data", "SQLite on a laptop, PostgreSQL in Docker"], ["Interface", "React 19, Vite, React Router, Leaflet, hand-written CSS and SVG"], ["Quality", "pytest, Playwright, oxlint, GitHub Actions, Docker"]];
const DATA = [["DermNet and a web set", "17 conditions", "4,256"], ["ACNE04 subset", "Acne grade", "752"], ["Kurnaz acne set", "Spots", "520"]];
const PAPERS = [["Label distribution learning for acne grading, ICCV 2019", "The loss for our acne grades", null], ["Grad-CAM, ICCV 2017", "The heatmaps", "https://arxiv.org/abs/1610.02391"], ["On calibration of modern neural networks, ICML 2017", "Honest percentages", "https://arxiv.org/abs/1706.04599"], ["TinyViT, ECCV 2022", "Our strongest single model", "https://arxiv.org/abs/2207.10666"], ["Ultralytics YOLO26, 2026", "The spot detector", "https://arxiv.org/abs/2606.03748"], ["Disease burden over skin tone, 2026", "Why skin models fail on new data", "https://arxiv.org/abs/2609.02111"]];

export default function Project() {
  const [at, setAt] = useState(3), [h, setH] = useState(null);
  useEffect(() => { api("/health").then(setH).catch(() => setH(false)); }, []);
  const [I, name, lead, points, tools, file] = STAGES[at];
  return (
    <>
      <header className="pagehead"><div><h1>From photo to advice in six steps</h1><p>How SKINORA works inside. Choose a step.</p></div></header>
      <section className="pipe">
        <ol>{STAGES.map(([S, n], i) => <li key={n}><button aria-pressed={i === at} onClick={() => setAt(i)}><i><S size={24} aria-hidden="true" /></i><span>{n}</span></button></li>)}</ol>
        <article aria-live="polite" key={name}><I size={40} aria-hidden="true" /><div><h2>{lead}</h2><ul className="plain">{points.map((x) => <li key={x}>{x}</li>)}</ul></div><dl><div><dt>Built with</dt><dd>{tools}</dd></div><div><dt>Code</dt><dd><code>{file}</code></dd></div></dl></article>
      </section>
      <section className="twocol">
        <div><h2>Technology</h2><dl className="stack">{STACK.map(([a, b]) => <div key={a}><dt>{a}</dt><dd>{b}</dd></div>)}</dl></div>
        <div><h2>Data</h2><table className="compare"><thead><tr><th scope="col">Set</th><th scope="col">Used for</th><th scope="col">Photos</th></tr></thead><tbody>{DATA.map((r) => <tr key={r[0]}><th scope="row">{r[0]}</th><td>{r[1]}</td><td>{r[2]}</td></tr>)}</tbody></table>
          <p className="muted">Near-duplicate photos stay in one split, so the test photos are new to the models. No training photo is part of this app.</p><Link className="textlink" to="/accuracy">See the test results</Link></div>
      </section>
      <section className="twocol">
        <div><h2>Research behind it</h2><ul className="papers">{PAPERS.map(([t, w, u]) => <li key={t}><b>{u ? <a className="textlink" href={u} target="_blank" rel="noreferrer">{t}</a> : t}</b><small>{w}</small></li>)}</ul></div>
        <div><h2>Running now</h2>
          {h === false && <p>The server did not answer.</p>}
          {h && <dl className="stack">{Object.values(h.models).map((m) => <div key={m.title}><dt>{m.title}</dt><dd className={m.available ? "up" : "down"}>{m.available ? "Ready" : "Not installed"}</dd></div>)}<div><dt>Database</dt><dd>{h.database === "sqlite" ? "SQLite" : "PostgreSQL"}</dd></div><div><dt>Version</dt><dd>{h.version}</dd></div></dl>}
          <a className="textlink" href="/docs" target="_blank" rel="noreferrer">Open the API documentation</a></div>
      </section>
      <p className="disclaimer">Major project, B.E. Computer Engineering, Group 36, Thadomal Shahani Engineering College, University of Mumbai. For education only. Not a medical device.</p>
    </>
  );
}
