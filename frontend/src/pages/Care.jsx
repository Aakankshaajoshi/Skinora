const CARDS = [
  ["Conventional dermatology", "Treatments are tested in controlled trials. For acne, the 2024 American Academy of Dermatology guideline strongly recommends benzoyl peroxide and topical retinoids, often combined.", "Strongest evidence"],
  ["Ayurvedic traditions", "Neem, turmeric, aloe and liquorice have long traditional use. Trials are small, and plant extracts can irritate skin. Bakuchi with sunlight can cause severe burns. Tell your doctor about any preparation you take.", "Limited evidence"],
  ["Homeopathy", "Large reviews found no health condition for which homeopathy is reliably effective. Do not use it in place of treatment, above all for infections, spreading rashes or changing marks.", "No reliable evidence"],
];

export default function Care() {
  return (
    <>
      <p className="lead">People ask about all three, so all three are here, each with what the evidence says.</p>
      <div className="approaches">
        {CARDS.map(([t, p, e]) => <article className="panel" key={t}><h2>{t}</h2><p>{p}</p><small>{e}</small></article>)}
      </div>
      <section className="panel">
        <h2>A simple start</h2>
        <div className="routine">
          <div><b>Morning</b><p>Gentle cleanser, moisturiser, and broad-spectrum sunscreen of SPF 30 or higher.</p></div>
          <div><b>Evening</b><p>Gentle cleanser, then moisturiser. Add one new product at a time.</p></div>
        </div>
      </section>
    </>
  );
}
