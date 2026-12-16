import { useEffect, useState } from "react";
import { Link, NavLink, useParams } from "react-router-dom";
import { getPipeline, getStageView } from "../services/api";
import { Page, Crumbs, Header, Section, Stats, Callout, Badge, Blocks, Downloads, Loading, ErrorNote, Button, modeLabel, statusLabel, statusTone } from "../components/ui";

const ORDER = ["M3", "M4", "M5", "M6", "M7", "M8"];

function Overview({ runId, pipe }) {
  return (
    <>
      <Header eyebrow={`${pipe.dataset_name} · predicting ${pipe.target}`} title="Inspect the pipeline"
        lead="Your model was built in six stages. Open any stage to see what was done, which choices were made for your data, and why.">
        <Button variant="secondary" to={`/runs/${runId}/results`}>Back to results</Button>
      </Header>
      {pipe.guided_changes && pipe.mode === "guided" && (
        <div className="st-mb" style={{ marginBottom: 20 }}><Callout tone="info" title="Changes you made in this run">{pipe.guided_changes.changes.join("; ")}.</Callout></div>
      )}
      <div className="st-pipe-grid">
        {pipe.cards.map((c, i) => (
          <Link key={c.stage} className="st-pipe-card" to={`/runs/${runId}/inspect/${c.stage}`}>
            <div className="st-pipe-top"><span className="st-pipe-num">STAGE {i + 1}</span><Badge tone={statusTone(c.status)}>{statusLabel(c.status)}</Badge></div>
            <h3>{c.title}</h3>
            <p className="st-pipe-about">{c.about}</p>
            <p className="st-pipe-sum">{c.summary || "Not available for this run."}</p>
            <span className="st-pipe-open">Open stage →</span>
          </Link>
        ))}
      </div>
    </>
  );
}

function StageNav({ runId, cards }) {
  return (
    <nav className="st-stagenav" aria-label="Pipeline stages">
      <NavLink to={`/runs/${runId}/inspect`} end className={({ isActive }) => (isActive ? "active" : "")}><span className="num">⌂</span>Overview</NavLink>
      {cards.map((c, i) => (
        <NavLink key={c.stage} to={`/runs/${runId}/inspect/${c.stage}`} className={({ isActive }) => (isActive ? "active" : "")}><span className="num">{i + 1}</span>{c.title}</NavLink>
      ))}
    </nav>
  );
}

function StageView({ runId, stage, cards }) {
  const [v, setV] = useState(null);
  const [error, setError] = useState("");
  useEffect(() => { setV(null); setError(""); getStageView(runId, stage).then(setV).catch((e) => setError(e.message)); }, [runId, stage]);
  const idx = ORDER.indexOf(stage);
  if (error) return <ErrorNote error={error} />;
  if (!v) return <Loading>Loading stage…</Loading>;
  const prev = ORDER[idx - 1], next = ORDER[idx + 1];
  return (
    <>
      <header className="st-head">
        <div className="st-eyebrow">Stage {idx + 1} of 6</div>
        <h1 className="st-title" style={{ fontSize: 26 }}>{v.title}</h1>
        {v.subtitle && <p className="st-hint" style={{ marginTop: 4 }}>{v.subtitle}</p>}
        {v.headline && <p className="st-lead">{v.headline}</p>}
      </header>
      {v.not_ready && <Callout tone="warn" title="Not available">This stage has not produced results for this run.</Callout>}
      {v.guided_changes && v.guided_changes.changes && v.stage !== "M8" && v.guided_changes.parent_run_id && (
        <div style={{ marginBottom: 18 }}><Callout tone="info" title="This run was customised">{v.guided_changes.changes.join("; ")}.</Callout></div>
      )}
      {v.stats?.length > 0 && <Stats items={v.stats} />}
      <div className="st-mt-lg"><Blocks blocks={v.sections} /></div>
      {v.downloads?.length > 0 && <Section title="Downloads" hint="Files produced by this stage."><Downloads items={v.downloads} /></Section>}
      <div className="st-row st-mt-lg" style={{ justifyContent: "space-between" }}>
        {prev ? <Button variant="secondary" to={`/runs/${runId}/inspect/${prev}`}>← {cards.find((c) => c.stage === prev)?.title}</Button> : <span />}
        {next ? <Button variant="secondary" to={`/runs/${runId}/inspect/${next}`}>{cards.find((c) => c.stage === next)?.title} →</Button> : <Button to={`/runs/${runId}/results`}>Back to results</Button>}
      </div>
    </>
  );
}

export default function RunInspection() {
  const { runId, stage } = useParams();
  const [pipe, setPipe] = useState(null);
  const [error, setError] = useState("");
  useEffect(() => { getPipeline(runId).then(setPipe).catch((e) => setError(e.message)); }, [runId]);
  if (error) return <Page><ErrorNote error={error} /></Page>;
  if (!pipe) return <Page><Loading>Loading pipeline…</Loading></Page>;
  const key = stage ? stage.toUpperCase().replace("M6.5", "M6") : null;
  return (
    <Page wide>
      <Crumbs items={[{ label: "Runs", to: "/runs" }, { label: `${modeLabel(pipe.mode)} run`, to: `/runs/${runId}/results` }, { label: "Inspect pipeline", to: key ? `/runs/${runId}/inspect` : undefined }, ...(key ? [{ label: pipe.cards.find((c) => c.stage === key)?.title || key }] : [])]} />
      {key ? (
        <div className="st-layout">
          <StageNav runId={runId} cards={pipe.cards} />
          <div style={{ minWidth: 0 }}><StageView runId={runId} stage={key} cards={pipe.cards} /></div>
        </div>
      ) : <Overview runId={runId} pipe={pipe} />}
    </Page>
  );
}
