import { share } from "../api";
import { Meter } from "./bits";

const About = { ResNet50: "Classic CNN, our Term 1 baseline", "EfficientNetV2-S": "Modern CNN", "TinyViT-21M": "CNN and transformer hybrid" };

/** Every model's own answer beside the combined one, so the ensemble can be checked by eye. */
export function VoteTable({ title, detail, final, note }) {
  const win = final[0].id;
  return (
    <section className="block">
      <h2>{title}</h2><p>{note}</p>
      <div className="votes">
        {detail.map((d) => (
          <article key={d.model}>
            <header><h3>{d.model}</h3><small>{About[d.model]}</small></header>
            <ol>{d.top.map((t) => <li key={t.id} className={t.id === win ? "win" : ""}><span>{t.name}</span><b>{share(t.probability)}</b><Meter value={t.probability} muted={t.id !== win} label="" /></li>)}</ol>
            <footer><span>{Math.round(d.weight * 100)}% of the vote</span><span>{d.ms} ms</span></footer>
          </article>
        ))}
        <article className="sum">
          <header><h3>Combined</h3><small>Weighted and calibrated</small></header>
          <ol>{final.map((t) => <li key={t.id} className={t.id === win ? "win" : ""}><span>{t.name}</span><b>{share(t.probability)}</b><Meter value={t.probability} muted={t.id !== win} label="" /></li>)}</ol>
          <footer><span>{detail.filter((d) => d.top[0].id === win).length} of {detail.length} models agree</span></footer>
        </article>
      </div>
    </section>
  );
}

export default function Votes({ photo }) {
  const c = photo.conditions, a = photo.acne;
  const grades = a && Object.entries(a.probabilities).map(([id, probability]) => ({ id, name: id === "very_severe" ? "Very severe" : id[0].toUpperCase() + id.slice(1), probability })).sort((x, y) => y.probability - x.probability).slice(0, 3);
  return (
    <>
      {c?.detail && <VoteTable title="How each model voted" detail={c.detail} final={c.top} note="Each model reads the photo on its own, once as it is and once mirrored. The combined result weighs their answers." />}
      {a?.detail && <VoteTable title="Votes on the acne grade" detail={a.detail} final={grades} note="A second set of the same three designs, trained only to grade acne." />}
      {photo.seconds != null && <p className="muted">The whole analysis took {photo.seconds} seconds on this computer, heatmaps included.</p>}
    </>
  );
}
