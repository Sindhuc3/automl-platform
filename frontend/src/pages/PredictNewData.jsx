import { useEffect, useRef, useState } from "react";
import { useParams } from "react-router-dom";
import { getPredictionSchema, checkPredictionFile, predictFile, predictManual } from "../services/api";
import { buildManualPredictionRow } from "../services/predictionInput";
import { validatePredictionValue } from "../services/inputValidation";
import { Page, Crumbs, Header, Section, Callout, Badge, Button, Loading, ErrorNote, DataTable } from "../components/ui";

const pct = (v) => `${(v * 100).toFixed(1)}%`;

function Result({ pred, task, target }) {
  const rows = pred.predictions || [];
  if (rows.length === 1) {
    const r = rows[0];
    const probs = Object.entries(r.probabilities || {}).sort((a, b) => b[1] - a[1]);
    return (
      <div className="st-card st-card-pad" style={{ borderLeft: "4px solid #8F185F" }}>
        <div className="st-eyebrow">Prediction for {target}</div>
        <div className="st-result-big">{typeof r.prediction === "number" ? Number(r.prediction).toLocaleString(undefined, { maximumFractionDigits: 3 }) : r.prediction}</div>
        {r.confidence != null && <p className="st-muted">The model is {pct(r.confidence)} confident in this answer.</p>}
        {probs.length > 0 && (
          <div style={{ maxWidth: 460, marginTop: 14 }}>
            {probs.map(([k, v]) => (
              <div className="st-prob" key={k}><span>{target} = {k}</span><div className="st-bar-track"><div className="st-bar-fill" style={{ width: `${v * 100}%` }} /></div><span style={{ textAlign: "right" }}>{pct(v)}</span></div>
            ))}
          </div>
        )}
        <p className="st-note">A prediction is the model's best estimate from patterns in the training data, not a guarantee.</p>
      </div>
    );
  }
  const inputCols = Object.keys(rows[0]?.input || {}).slice(0, 4);
  const cols = [...inputCols.map((k) => ({ key: k, label: k })), { key: "prediction", label: `Predicted ${target}` }, ...(rows[0]?.confidence != null ? [{ key: "confidence", label: "Confidence", numeric: true }] : [])];
  const data = rows.slice(0, 200).map((r) => ({ ...r.input, prediction: <strong>{String(r.prediction)}</strong>, confidence: r.confidence != null ? pct(r.confidence) : "" }));
  return <DataTable title={`Predictions for ${rows.length} rows`} columns={cols} rows={data} note={rows.length > 200 ? "Showing the first 200 rows." : undefined} />;
}

export default function PredictNewData() {
  const { runId } = useParams();
  const [schema, setSchema] = useState(null);
  const [tab, setTab] = useState("file");
  const [error, setError] = useState("");
  const [file, setFile] = useState(null);
  const [check, setCheck] = useState(null);
  const [values, setValues] = useState({});
  const [busy, setBusy] = useState(false);
  const [result, setResult] = useState(null);
  const [over, setOver] = useState(false);
  const input = useRef();

  useEffect(() => {
    getPredictionSchema(runId).then((s) => { setSchema(s); setValues(Object.fromEntries(s.fields.map((f) => [f.name, f.kind === "choice" ? String(f.options[0]) : ""]))); }).catch((e) => setError(e.message));
  }, [runId]);

  async function choose(f) {
    setFile(f); setCheck(null); setResult(null); setError("");
    if (!f) return;
    try { setCheck(await checkPredictionFile(runId, f)); } catch (e) { setError(e.message); }
  }
  async function runFile() { setBusy(true); setError(""); try { setResult(await predictFile(runId, file)); } catch (e) { setError(e.message); } setBusy(false); }
  async function runManual() {
    if (schema.fields.some((f) => validatePredictionValue(f, values[f.name]))) return;
    setBusy(true); setError(""); setResult(null);
    const row = buildManualPredictionRow(schema.fields, values);
    try { setResult(await predictManual(runId, row)); } catch (e) { setError(e.message); }
    setBusy(false);
  }

  if (error && !schema) return <Page><ErrorNote error={error} /></Page>;
  if (!schema) return <Page><Loading>Loading…</Loading></Page>;
  const invalidFields = schema.fields.filter((f) => validatePredictionValue(f, values[f.name]));
  const missingRequired = invalidFields;

  return (
    <Page>
      <Crumbs items={[{ label: "Runs", to: "/runs" }, { label: "Results", to: `/runs/${runId}/results` }, { label: "Predict on new data" }]} />
      <Header eyebrow={`Using the ${schema.task} model for ${schema.target_column}`} title="Predict on new data"
        lead={`Give the model information about new cases and it will estimate ${schema.target_column} for each. It needs the same ${schema.required_columns.length} columns it learned from.`} />

      <div className="st-tabs">
        <button className={`st-tab${tab === "file" ? " active" : ""}`} onClick={() => { setTab("file"); setResult(null); }}>Upload a file</button>
        <button className={`st-tab${tab === "manual" ? " active" : ""}`} onClick={() => { setTab("manual"); setResult(null); }}>Enter values by hand</button>
      </div>
      <ErrorNote error={error} />

      {tab === "file" && (
        <div className="st-stack">
          <div className={`st-drop${over ? " over" : ""}`} onClick={() => input.current.click()} onDragOver={(e) => { e.preventDefault(); setOver(true); }} onDragLeave={() => setOver(false)}
            onDrop={(e) => { e.preventDefault(); setOver(false); choose(e.dataTransfer.files[0]); }} role="button" tabIndex={0} onKeyDown={(e) => e.key === "Enter" && input.current.click()}>
            <strong>{file ? file.name : "Drop a CSV file here, or click to choose one"}</strong>
            <p className="st-hint">The file needs these columns: {schema.required_columns.join(", ")}.</p>
            <input ref={input} type="file" accept=".csv" hidden onChange={(e) => choose(e.target.files[0])} />
          </div>
          {check && (check.matches
            ? <Callout tone="success" title="Columns match">{check.row_count?.toLocaleString()} rows found and every required column is present.{check.extra?.length ? ` ${check.extra.join(", ")} will be ignored.` : ""}{check.has_target_column ? ` The ${schema.target_column} column is also in your file and will be ignored.` : ""}</Callout>
            : <Callout tone="error" title="This file does not match the model">Missing column{check.missing.length > 1 ? "s" : ""}: {check.missing.join(", ")}. Add {check.missing.length > 1 ? "them" : "it"} with exactly this spelling and upload again.</Callout>)}
          <div><Button onClick={runFile} disabled={!file || !check?.matches || busy}>{busy ? "Predicting…" : "Predict"}</Button></div>
        </div>
      )}

      {tab === "manual" && (
        <div className="st-card st-card-pad">
          <div className="st-grid-3">
            {schema.fields.map((f) => (
              <div className="st-field" key={f.name}>
                <label className="st-label" htmlFor={`f-${f.name}`}>{f.name}{f.missing_allowed && <span className="st-muted"> (optional)</span>}</label>
                {f.kind === "choice" ? (
                  <select id={`f-${f.name}`} className="st-select" value={values[f.name] ?? ""} onChange={(e) => setValues({ ...values, [f.name]: e.target.value })}>
                    {f.missing_allowed && <option value="">Unknown</option>}
                    {f.options.map((o) => <option key={String(o)} value={String(o)}>{String(o)}</option>)}
                  </select>
                ) : (
                  <input id={`f-${f.name}`} className="st-input" type={f.kind === "number" ? "number" : "text"} aria-invalid={Boolean(validatePredictionValue(f, values[f.name]))} step="any" value={values[f.name] ?? ""} placeholder={`e.g. ${f.example}`} onChange={(e) => setValues({ ...values, [f.name]: e.target.value })} />
                )}
                {validatePredictionValue(f, values[f.name]) && <small role="alert" style={{ color: "#a11932" }}>{validatePredictionValue(f, values[f.name])}</small>}
                {f.kind === "number" && <span className="st-help">Seen in training: {f.min} to {f.max} (typical {f.median})</span>}
              </div>
            ))}
          </div>
          <div className="st-mt"><Button onClick={runManual} disabled={busy || missingRequired.length > 0}>{busy ? "Predicting…" : "Predict"}</Button>
            {missingRequired.length > 0 && <span className="st-help" style={{ marginLeft: 12 }}>Correct: {missingRequired.map((f) => f.name).join(", ")}</span>}</div>
        </div>
      )}

      {result && <Section title="Result"><Result pred={result} task={schema.task} target={schema.target_column} /></Section>}
    </Page>
  );
}
