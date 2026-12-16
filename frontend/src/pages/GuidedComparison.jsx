import { useEffect, useState } from "react";
import { Link, useParams } from "react-router-dom";
import { getComparison } from "../services/api";
import { Page, Crumbs, Header, Section, Badge, Callout, Loading, ErrorNote, fmtDate, modeLabel } from "../components/ui";

const PCT = ["accuracy", "balanced_accuracy", "precision", "recall", "f1"];
const fmt = (k, v) => (v == null ? "—" : PCT.includes(k) ? `${(v * 100).toFixed(1)}%` : Number(v).toFixed(3));

export default function GuidedComparison() {
  const { runId } = useParams();
  const [c, setC] = useState(null);
  const [error, setError] = useState("");
  useEffect(() => { getComparison(runId).then(setC).catch((e) => setError(e.message)); }, [runId]);
  if (error) return <Page><ErrorNote error={error} /></Page>;
  if (!c) return <Page><Loading>Loading comparison…</Loading></Page>;

  const runs = c.runs.filter((r) => r.status === "completed");
  const base = runs.find((r) => r.run_id === c.base_run_id);
  // best value per metric, respecting direction
  const best = Object.fromEntries(c.metrics.map((m) => {
    const vals = runs.map((r) => r.test_metrics?.[m.key]).filter((v) => v != null);
    return [m.key, vals.length ? (m.lower_is_better ? Math.min(...vals) : Math.max(...vals)) : null];
  }));
  const name = (r, i) => (r.mode === "automatic" ? "Automatic (original)" : `Customised #${i}`);
  let n = 0;
  const labels = runs.map((r) => (r.mode === "automatic" ? name(r) : name(r, ++n)));

  return (
    <Page wide>
      <Crumbs items={[{ label: "Runs", to: "/runs" }, { label: "Results", to: `/runs/${runId}/results` }, { label: "Compare runs" }]} />
      <Header eyebrow="Automatic vs customised" title="Compare runs" lead="The automatic run is the original. Each customised run changes some decisions, so differences in the scores show what those changes did. All scores are on the same kind of unseen test rows, but different splits can shift scores slightly." />
      {runs.length < 2 && <Callout tone="info" title="Nothing to compare yet">Customise the automatic run and start a new run — it will appear here beside the original.</Callout>}
      <Section title="Scores on unseen data" hint="The best value in each row is highlighted.">
        <div className="st-table-wrap"><table className="st-table">
          <thead><tr><th>Measure</th>{runs.map((r, i) => <th key={r.run_id} className="st-num">{labels[i]}</th>)}</tr></thead>
          <tbody>
            {c.metrics.map((m) => (
              <tr key={m.key}><td>{m.label}{m.lower_is_better && <span className="st-muted"> (lower is better)</span>}</td>
                {runs.map((r) => { const v = r.test_metrics?.[m.key]; const isBest = runs.length > 1 && v != null && v === best[m.key];
                  return <td key={r.run_id} className="st-num" style={isBest ? { background: "#FBF4F8", fontWeight: 700, color: "#8F185F" } : undefined}>{fmt(m.key, v)}</td>; })}
              </tr>))}
          </tbody></table></div>
      </Section>
      <Section title="What was different">
        <div className="st-grid-2">
          {runs.map((r, i) => (
            <div className="st-card st-card-pad" key={r.run_id}>
              <div className="st-row"><h3 className="st-h2" style={{ fontSize: 16 }}>{labels[i]}</h3><Badge tone={r.mode === "automatic" ? "muted" : "wine"}>{modeLabel(r.mode)}</Badge></div>
              <p className="st-hint">{fmtDate(r.created_at)}</p>
              <p style={{ margin: "10px 0 4px" }}><strong>{r.algorithm}</strong> · {r.n_features} features</p>
              <ul className="st-list">{(r.changes || []).map((x, k) => <li key={k}>{x}</li>)}</ul>
              <div className="st-mt"><Link to={`/runs/${r.run_id}/results`}>Open results →</Link></div>
            </div>))}
        </div>
      </Section>
    </Page>
  );
}
