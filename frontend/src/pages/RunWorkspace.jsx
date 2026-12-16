import { useEffect, useState } from "react";
import { useNavigate, useParams } from "react-router-dom";
import { getRunRecord } from "../services/api";
import { Page, Crumbs, Header, Callout, Button, Loading, ErrorNote, Badge, pollUntil, modeLabel } from "../components/ui";

const STEPS = [
  { id: "M3", keys: ["M3"], title: "Preparing the data", text: "Fixing missing values, taming extreme values, converting text to numbers and setting aside rows for the final exam." },
  { id: "M4", keys: ["M4"], title: "Choosing useful features", text: "Checking every column for usefulness and creating helpful new ones." },
  { id: "M5", keys: ["M5"], title: "Comparing algorithms", text: "Testing several kinds of model fairly with cross-validation and ranking them." },
  { id: "M6", keys: ["M6", "M6.5"], title: "Tuning the best candidates", text: "Trying different settings for the most promising algorithms and picking the winner." },
  { id: "M7", keys: ["M7"], title: "Training the final model", text: "Fitting the chosen model on the training rows." },
  { id: "M8", keys: ["M8"], title: "Testing on unseen data", text: "Measuring how well the model does on rows it has never seen, and working out what drives its predictions." },
];

function stepState(run, step) {
  const sts = step.keys.map((k) => run.stages?.[k]?.status || "pending");
  if (sts.includes("failed")) return "failed";
  if (sts.every((s) => s === "completed")) return "done";
  if (sts.some((s) => s === "running" || s === "completed")) return "active";
  return "pending";
}

export default function RunWorkspace() {
  const { runId } = useParams();
  const navigate = useNavigate();
  const [run, setRun] = useState(null);
  const [error, setError] = useState("");

  useEffect(() => {
    let finished = false;
    const stop = pollUntil(async () => { const r = await getRunRecord(runId); setRun(r); return r; }, (r) => {
      if (r.status === "completed") { finished = true; setTimeout(() => navigate(`/runs/${runId}/results`, { replace: true }), 900); return true; }
      return r.status === "failed";
    }, 2000);
    getRunRecord(runId).catch((e) => !finished && setError(e.message));
    return stop;
  }, [runId, navigate]);

  if (error) return <Page><ErrorNote error={error} /></Page>;
  if (!run) return <Page><Loading>Opening run…</Loading></Page>;

  const failed = run.status === "failed";
  const firstPending = STEPS.findIndex((s) => stepState(run, s) !== "done");
  const progress = run.status === "completed" ? 100 : Math.round(run.progress || 0);

  return (
    <Page>
      <Crumbs items={[{ label: "Runs", to: "/runs" }, { label: modeLabel(run.mode) + " run" }]} />
      <Header eyebrow={`${modeLabel(run.mode)} run`} title={failed ? "This run could not finish" : run.status === "completed" ? "All done" : "Building your model"}
        lead={failed ? "Something stopped the pipeline. Details are below." : "Every stage runs automatically, one after the other. This can take a minute or two. You can leave this page — the run keeps going in the background and will be waiting in Runs."} />

      {failed && <div className="st-mt"><ErrorNote error={run.error || run.message || "The pipeline stopped unexpectedly."} /></div>}

      <div className="st-card st-card-pad" style={{ maxWidth: 820 }}>
        <div className="st-row" style={{ marginBottom: 10 }}>
          <strong>{failed ? "Stopped" : run.status === "completed" ? "Completed" : "In progress"}</strong>
          <span className="st-spacer" />
          <span className="st-muted">{progress}%</span>
        </div>
        <div className="st-progress" role="progressbar" aria-valuenow={progress} aria-valuemin={0} aria-valuemax={100}><div style={{ width: `${progress}%`, ...(failed ? { background: "#A32035" } : {}) }} /></div>

        <div className="st-steps st-mt">
          {STEPS.map((s, i) => {
            const st = stepState(run, s);
            const live = !failed && run.status !== "completed" && i === firstPending;
            return (
              <div key={s.id} className={`st-step ${st === "pending" && live ? "active" : st}`}>
                <div className="st-step-dot">{st === "done" ? "✓" : st === "failed" ? "!" : i + 1}</div>
                <div><h4>{s.title}</h4><p>{s.text}</p></div>
                <div>
                  {st === "done" && <Badge tone="success">Done</Badge>}
                  {st === "failed" && <Badge tone="error">Failed</Badge>}
                  {st !== "done" && st !== "failed" && live && <span className="st-badge st-badge-info"><span className="st-spinner" /> Working</span>}
                  {st === "pending" && !live && <Badge tone="muted">Waiting</Badge>}
                </div>
              </div>
            );
          })}
        </div>
      </div>

      <div className="st-row st-mt" style={{ maxWidth: 820 }}>
        {run.status === "completed" && <Button onClick={() => navigate(`/runs/${runId}/results`)}>See results</Button>}
        <Button variant="secondary" to="/runs">Go to all runs</Button>
        {failed && <Button variant="secondary" to={`/datasets/${run.dataset_id}/target`}>Back to target</Button>}
      </div>
      {!failed && run.status !== "completed" && <div className="st-mt" style={{ maxWidth: 820 }}><Callout tone="info" title="Feel free to carry on">Upload another dataset or browse earlier runs while this one finishes.</Callout></div>}
    </Page>
  );
}
