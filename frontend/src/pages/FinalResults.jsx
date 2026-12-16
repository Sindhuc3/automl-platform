import { useEffect, useState } from "react";
import { Link, useParams } from "react-router-dom";
import { getSummary, getRunRecord, downloadUrl } from "../services/api";
import { Page, Crumbs, Header, Section, Callout, Badge, Loading, ErrorNote, DataTable, Confusion, modeLabel, pollUntil } from "../components/ui";

const pctOf = (v) => `${(v * 100).toFixed(0)}%`;

function MiniBars({ items, isCls }) {
  const max = Math.max(...items.map((i) => Math.abs(i.value)), 1e-9);
  return (
    <div style={{ display: "grid", gap: 6, marginTop: 10 }}>
      {items.map((i) => (
        <div key={i.label} style={{ display: "grid", gridTemplateColumns: "minmax(90px, 190px) 1fr 52px", gap: 10, alignItems: "center", fontSize: 13 }}>
          <span className="st-muted" style={{ overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }} title={i.label}>{i.label}</span>
          <div className="st-bar-track"><div className="st-bar-fill" style={{ width: `${Math.max(2, (isCls ? i.value : Math.abs(i.value) / max) * 100)}%` }} /></div>
          <strong style={{ textAlign: "right" }}>{i.display}</strong>
        </div>
      ))}
    </div>
  );
}

export default function FinalResults() {
  const { runId } = useParams();
  const [s, setS] = useState(null);
  const [error, setError] = useState("");
  const [notReady, setNotReady] = useState(false);

  useEffect(() => pollUntil(async () => {
    try { const v = await getSummary(runId); setS(v); setNotReady(false); return v; }
    catch (e) {
      const run = await getRunRecord(runId).catch(() => null);
      if (run && run.status !== "failed" && run.status !== "completed") { setNotReady(true); return null; }
      setError(e.message); return "stop";
    }
  }, (v) => !!v, 2500), [runId]);

  if (error) return <Page><ErrorNote error={error} /></Page>;
  if (!s) return <Page><Loading>{notReady ? "The run is still working — results will appear here when it finishes." : "Loading results…"}</Loading></Page>;

  const isCls = s.task === "classification";
  const metricCols = [
    { key: "label", label: "Measure" },
    { key: "train", label: "On training rows", numeric: true },
    { key: "test", label: "On unseen rows", numeric: true },
    { key: "meaning", label: "What it tells you" },
  ];
  const fmt = (m, v) => (v == null ? "—" : ["accuracy", "balanced_accuracy", "precision", "recall", "f1"].includes(m.key) ? `${(v * 100).toFixed(1)}%` : Number(v).toFixed(3));
  const metricRows = s.metrics.map((m) => ({ label: m.label, train: fmt(m, m.train), test: <strong>{fmt(m, m.test)}</strong>, meaning: m.meaning }));

  return (
    <Page wide>
      <Crumbs items={[{ label: "Runs", to: "/runs" }, { label: `${modeLabel(s.mode)} run` }, { label: "Results" }]} />
      <Header eyebrow={`${s.dataset_name} · predicting ${s.target}`} title="Your model is ready">
        <Badge tone="wine">{s.task_label}</Badge><Badge tone="muted">{modeLabel(s.mode)}</Badge>
      </Header>

      <div className="st-hero">
        <div><h2>{s.headline}</h2><p className="st-lead" style={{ fontSize: 14.5 }}>{s.hero.meaning}</p></div>
        <div className="st-hero-score"><b>{s.hero.display}</b><span>{s.hero.label} on unseen data</span></div>
      </div>

      <div className="st-actions st-mt-lg">
        <a className="st-action primary" href={downloadUrl(`/runs/${runId}/download/model`)}><b>Download model</b><span>The trained model and its preparation steps, ready to reuse.</span></a>
        <Link className="st-action" to={`/runs/${runId}/inspect`}><b>Inspect pipeline</b><span>See what happened at every stage and why.</span></Link>
        <Link className="st-action" to={`/runs/${runId}/customize`}><b>Customize &amp; run</b><span>Change any decision and compare against this result.</span></Link>
        <Link className="st-action" to={`/runs/${runId}/predict`}><b>Predict on new data</b><span>Upload a file or type values in by hand.</span></Link>
      </div>

      {s.parent_run_id && (
        <div className="st-mt"><Callout tone="info" title="This is a customised run">
          It was started from an automatic run with your changes: {(s.guided_changes?.changes || []).join("; ")}. <Link to={`/runs/${runId}/compare`}>Compare the two runs</Link>.
        </Callout></div>
      )}

      {s.story && (
        <Section title="What the model found — in plain words" hint="Worked out by asking the trained model “what changes if only this one thing is different?” on real rows of your data.">
          <Callout tone="success" title="In short">{s.story.summary}</Callout>
          <div className="st-card st-card-pad st-mt">
            {s.story.findings.map((f) => (
              <div className="st-driver" key={f.feature} style={{ gridTemplateColumns: "180px 1fr" }}>
                <div><h4>{f.feature}</h4><Badge tone={f.strength === "much" ? "wine" : "muted"}>{f.strength === "much" ? "big effect" : f.strength === "clearly" ? "clear effect" : "small effect"}</Badge></div>
                <div><p>{f.text}</p><MiniBars items={f.items} isCls={isCls} /></div>
              </div>
            ))}
          </div>
          {s.story.interaction && (
            <div className="st-card st-card-pad st-mt">
              <h3 className="st-h2" style={{ fontSize: 16 }}>{s.story.interaction.title}</h3>
              <p style={{ marginTop: 6 }}>{s.story.interaction.text}</p>
              <div className="st-grid-2 st-mt">
                {s.story.interaction.groups.map((g) => (
                  <div key={g.group}><h4 className="st-label">{g.group}</h4><MiniBars items={g.items} isCls={isCls} /></div>
                ))}
              </div>
            </div>
          )}
          <p className="st-note">Typical row checked: {s.story.baseline.display} {s.story.baseline.label}. {s.story.note}</p>
        </Section>
      )}

      <Section title="How much each feature matters" hint={s.drivers.method ? `${s.drivers.method}. Bigger share = the model leans on this feature more.` : undefined}>
        {s.drivers.summary && <Callout tone="success" title="Most influential features">{s.drivers.summary}</Callout>}
        <div className="st-card st-card-pad st-mt">
          {s.drivers.items.map((d) => (
            <div className="st-driver" key={d.feature}>
              <div><h4>{d.feature}</h4><span className="pct">{pctOf(d.share)} of influence</span>
                <div className="st-bar-track" style={{ marginTop: 8 }}><div className="st-bar-fill" style={{ width: `${Math.max(3, d.share * 100)}%` }} /></div></div>
              <p>{d.effect}</p>
            </div>
          ))}
          {!s.drivers.items.length && <p className="st-muted">Influence could not be measured for this model.</p>}
        </div>
        <p className="st-note">{s.drivers.note}</p>
        {s.insights.length > 0 && (
          <div className="st-grid-2 st-mt">
            {s.insights.map((i, k) => <div className="st-card st-card-pad" key={k}><h3 className="st-h2" style={{ fontSize: 15.5 }}>{i.title}</h3><p style={{ marginTop: 6 }}>{i.finding}</p>{i.caveat && <p className="st-note">{i.caveat}</p>}</div>)}
          </div>
        )}
      </Section>

      <Section title="How well does it work?" hint="Scores on the training rows show what the model learned; scores on unseen rows show what to expect in practice.">
        <DataTable columns={metricCols} rows={metricRows} />
        <div className="st-card st-card-pad st-mt st-prose">{s.performance_reading.map((p, i) => <p key={i}>{p}</p>)}</div>
        {s.confusion && <div className="st-mt"><Confusion title="Where it was right and wrong" labels={s.confusion.labels.map(String)} matrix={s.confusion.matrix} note="Each box counts unseen test rows. The shaded boxes are correct predictions." /></div>}
      </Section>

      <Section title="The final model">
        <div className="st-grid-2">
          <div className="st-card st-card-pad">
            <div className="st-row"><h3 className="st-h2" style={{ fontSize: 18 }}>{s.model.name}</h3><Badge tone="muted">{s.model.family}</Badge></div>
            <p className="st-muted" style={{ marginTop: 6 }}>{s.model.about}</p>
            <h4 className="st-label" style={{ marginTop: 18 }}>{s.model.n_features} features used</h4>
            <div className="st-row st-mt" aria-label="Model input features" style={{ gap: 6, marginTop: 8, flexWrap: "wrap" }}>
              {s.model.features.map((f, index) => (
                <span key={`${f}-${index}`} style={{ display: "inline-flex", alignItems: "center", gap: 6 }}>
                  <Badge tone="wine">{f}</Badge>{index < s.model.features.length - 1 && <span aria-hidden="true" className="st-muted">·</span>}
                </span>
              ))}
            </div>
          </div>
          <div className="st-card st-card-pad">
            <h3 className="st-h2" style={{ fontSize: 16, marginBottom: 10 }}>Settings it was trained with</h3>
            {s.model.parameters.length ? (
              <table className="st-table"><tbody>{s.model.parameters.map((p) => (
                <tr key={p.name}><td style={{ width: "34%" }}><strong>{p.name}</strong></td><td style={{ width: "20%" }}>{p.value}</td><td className="st-meaning">{p.meaning}</td></tr>
              ))}</tbody></table>
            ) : <p className="st-muted">Default settings were used.</p>}
          </div>
        </div>
      </Section>

      <Section title="How it was built" hint="One line per stage. Open the pipeline for the full reasoning.">
        <div className="st-card"><div style={{ padding: "6px 22px" }}>
          {s.pipeline.map((p) => (
            <div className="st-driver" key={p.stage} style={{ gridTemplateColumns: "230px 1fr" }}><h4>{p.title}</h4><p>{p.summary}</p></div>
          ))}
        </div></div>
      </Section>

      <Section title="Things to keep in mind">
        <div className="st-card st-card-pad"><ul className="st-list">{s.limitations.map((l, i) => <li key={i}>{l}</li>)}</ul></div>
      </Section>
    </Page>
  );
}
