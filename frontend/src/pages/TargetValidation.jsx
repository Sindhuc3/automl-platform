import { useEffect, useRef, useState } from "react";
import { useNavigate, useParams } from "react-router-dom";
import { getDatasetDetail, checkTarget, startRun } from "../services/api";
import { Page, Crumbs, Header, Section, Stats, Callout, Badge, Bars, Button, Loading, ErrorNote } from "../components/ui";

const pct = (v) => `${Number(v).toFixed(1)}%`;

function problemSentence(r) {
  const n = r.class_distribution?.class_count;
  if (r.problem_type === "classification") {
    return r.sub_problem_type === "binary"
      ? `Each row falls into one of two groups, so this is a two-class (binary) classification problem. The model will learn to tell which group a new row belongs to.`
      : `Each row falls into one of ${n ?? "several"} groups, so this is a multi-class classification problem. The model will learn to choose the right group for a new row.`;
  }
  return "The target is a number on a continuous scale, so this is a regression problem. The model will learn to estimate the value for a new row.";
}

const REASON = {
  identifier: "Looks like a row identifier — it labels rows but says nothing that generalises.",
  identifier_like: "Mostly unique text, like a name — it behaves like an identifier.",
  constant: "Has the same value in every row, so it carries no information.",
  contact: "Contact detail (e-mail, phone, address) — not a useful predictor.",
  high_missing: "Too many values are missing to be reliable.",
};
const reasonText = (r) => REASON[r] || String(r || "").replace(/_/g, " ");

export default function TargetValidation() {
  const { datasetId } = useParams();
  const navigate = useNavigate();
  const [dataset, setDataset] = useState(null);
  const [target, setTarget] = useState("");
  const [result, setResult] = useState(null);
  const [checking, setChecking] = useState(false);
  const [starting, setStarting] = useState(false);
  const [error, setError] = useState("");
  const [query, setQuery] = useState("");
  const seq = useRef(0);

  useEffect(() => {
    let alive = true;
    getDatasetDetail(datasetId)
      .then((d) => { if (alive) { setDataset(d); if (d.target_column) pick(d.target_column, d); } })
      .catch((e) => alive && setError(e.message));
    return () => { alive = false; };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [datasetId]);

  // Choosing a column validates it straight away; the dataset analysis is never re-run.
  async function pick(column) {
    const mine = ++seq.current;
    setTarget(column); setError(""); setResult(null); setChecking(true);
    try {
      const r = await checkTarget(datasetId, column);
      if (mine === seq.current) setResult(r);
    } catch (e) {
      if (mine === seq.current) setError(e.message);
    } finally {
      if (mine === seq.current) setChecking(false);
    }
  }

  async function begin() {
    setStarting(true); setError("");
    try {
      const run = await startRun(datasetId);
      navigate(`/runs/${run.run_id}`);
    } catch (e) { setError(e.message); setStarting(false); }
  }

  if (!dataset && !error) return <Page><Loading>Loading your dataset…</Loading></Page>;

  const cols = (dataset?.column_names || []).filter((c) => c.toLowerCase().includes(query.toLowerCase()));
  const usable = result && result.status !== "invalid";
  const classes = result?.class_distribution?.classes ? Object.entries(result.class_distribution.classes) : [];
  const maxPct = Math.max(...classes.map(([, c]) => c.percentage), 1);
  const imbalance = result?.class_distribution?.imbalance_ratio;

  return (
    <Page>
      <Crumbs items={[{ label: "Datasets", to: "/datasets" }, { label: dataset?.original_filename || "Dataset", to: `/datasets/${datasetId}` }, { label: "Choose target" }]} />
      <Header eyebrow="Step 2 of 3 · Define the goal" title="What do you want to predict?"
        lead="Pick the column the model should learn to predict. We check it right away and tell you what kind of problem it is. You can change your mind as often as you like." />

      <div className="st-layout" style={{ gridTemplateColumns: "320px minmax(0,1fr)" }}>
        <aside>
          <div className="st-card">
            <div className="st-card-h"><h3>Columns in {dataset?.original_filename}</h3><span className="st-hint">{dataset?.column_names?.length}</span></div>
            <div style={{ padding: "12px 14px 6px" }}>
              <input className="st-input st-input-sm" placeholder="Search columns…" value={query} onChange={(e) => setQuery(e.target.value)} aria-label="Search columns" />
            </div>
            <div style={{ maxHeight: 460, overflowY: "auto", padding: "4px 8px 10px" }} role="radiogroup" aria-label="Target column">
              {cols.map((c) => (
                <label key={c} className="st-algo" style={{ gridTemplateColumns: "20px 1fr", padding: "9px 12px", margin: "4px 0", ...(target === c ? { borderColor: "#8F185F", background: "#FBF4F8" } : {}) }}>
                  <input type="radio" name="target" checked={target === c} onChange={() => pick(c)} style={{ accentColor: "#8F185F" }} />
                  <span style={{ fontWeight: target === c ? 700 : 500, overflowWrap: "anywhere" }}>{c}</span>
                </label>
              ))}
              {!cols.length && <p className="st-muted" style={{ padding: 12 }}>No column matches.</p>}
            </div>
          </div>
        </aside>

        <div className="st-stack" aria-live="polite">
          <ErrorNote error={error} />
          {!target && !error && <Callout tone="info" title="Select a column to begin">Typical choices are an outcome you want to know in advance — for example whether a customer will leave, or the price of a house.</Callout>}
          {checking && <div className="st-card"><Loading>Checking “{target}”…</Loading></div>}

          {result && !checking && (
            <>
              <div className="st-card st-card-pad" style={{ borderLeft: `4px solid ${usable ? "#8F185F" : "#A32035"}` }}>
                <div className="st-row">
                  <span className="st-eyebrow">Selected target</span>
                  <Badge tone={result.status === "valid" ? "success" : result.status === "invalid" ? "error" : "warn"}>
                    {result.status === "valid" ? "Suitable" : result.status === "invalid" ? "Not suitable" : "Suitable, with notes"}
                  </Badge>
                </div>
                <h2 className="st-h2" style={{ fontSize: 24, marginTop: 6 }}>{result.target_column}</h2>
                {usable && (
                  <p className="st-lead" style={{ marginTop: 8 }}>
                    <strong style={{ color: "#2B2528" }}>{result.problem_type === "classification" ? (result.sub_problem_type === "binary" ? "Binary classification" : "Multi-class classification") : "Regression"}.</strong>{" "}
                    {problemSentence(result)}
                  </p>
                )}
              </div>

              {!usable && (
                <Callout tone="error" title="This column cannot be used as the target">
                  {(result.errors || []).map((e) => e.message).join(" ") || "It does not look like something a model can learn to predict."} Please choose another column from the list.
                </Callout>
              )}

              {(result.warnings || []).map((w, i) => <Callout key={i} tone="warn" title="Worth knowing">{w.message}</Callout>)}

              {usable && (
                <>
                  <Stats items={[
                    { label: "Rows with a value", value: (result.target_statistics?.valid_row_count ?? 0).toLocaleString(), hint: `of ${(result.target_statistics?.total_row_count ?? 0).toLocaleString()} rows` },
                    { label: "Missing", value: pct(result.target_statistics?.missing_percentage ?? 0), hint: "rows without a target value" },
                    { label: result.problem_type === "classification" ? "Outcomes" : "Distinct values", value: (result.class_distribution?.class_count ?? result.target_statistics?.unique_count ?? 0).toLocaleString() },
                    { label: "Columns the model can use", value: result.usable_feature_count ?? 0, hint: `${result.excluded_feature_count ?? 0} set aside` },
                  ]} />

                  {classes.length > 0 && classes.length <= 12 && (
                    <Bars title="How the outcomes are spread"
                      items={classes.map(([k, c]) => ({ label: `${result.target_column} = ${k}`, value: c.percentage / maxPct, display: `${pct(c.percentage)} · ${c.count.toLocaleString()}` }))}
                      note={imbalance && imbalance > 3 ? `The most common outcome is ${imbalance}× as frequent as the rarest, so accuracy alone can look better than it is. We will also report measures that handle uneven groups.` : "The outcomes are reasonably balanced, so plain accuracy is a fair way to judge the model."} />
                  )}

                  <div className="st-grid-2">
                    <div className="st-card st-card-pad">
                      <h3 className="st-h2" style={{ fontSize: 16 }}>Columns the model will learn from</h3>
                      <p className="st-hint" style={{ margin: "4px 0 12px" }}>Later stages decide which of these are actually useful.</p>
                      <div className="st-row" style={{ gap: 6 }}>{(result.usable_features || []).map((f) => <Badge key={f} tone="wine">{f}</Badge>)}</div>
                    </div>
                    <div className="st-card st-card-pad">
                      <h3 className="st-h2" style={{ fontSize: 16 }}>Columns set aside</h3>
                      <p className="st-hint" style={{ margin: "4px 0 12px" }}>Left out automatically, with the reason.</p>
                      {(result.excluded_features || []).length === 0 && <p className="st-muted">None — every other column is available.</p>}
                      <ul className="st-list" style={{ listStyle: "none", padding: 0 }}>
                        {(result.excluded_features || []).map((f) => <li key={f.column}><strong>{f.column}</strong> — <span className="st-muted">{reasonText(f.reason)}</span></li>)}
                      </ul>
                    </div>
                  </div>

                  <div className="st-card st-card-pad">
                    <div className="st-row">
                      <div style={{ minWidth: 0 }}>
                        <h3 className="st-h2" style={{ fontSize: 17 }}>Ready to build the model</h3>
                        <p className="st-hint">The automatic run prepares the data, picks features, compares algorithms, tunes the best ones and evaluates the result. You can inspect or customise every step afterwards.</p>
                      </div>
                      <span className="st-spacer" />
                      <Button size="lg" onClick={begin} disabled={starting}>{starting ? "Starting…" : "Start automatic run"}</Button>
                    </div>
                  </div>
                </>
              )}
            </>
          )}
        </div>
      </div>
    </Page>
  );
}
