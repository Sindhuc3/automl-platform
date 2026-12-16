import { useEffect, useMemo, useState } from "react";
import { useNavigate, useParams } from "react-router-dom";
import { getGuidedConfig, startGuidedRun } from "../services/api";
import { validateHpoSetting } from "../services/inputValidation";
import { Page, Crumbs, Header, Section, Callout, Badge, Button, Loading, ErrorNote } from "../components/ui";

const TABS = [
  { id: "prep", label: "1 · Data preparation" },
  { id: "features", label: "2 · Features" },
  { id: "algos", label: "3 · Algorithms" },
  { id: "tuning", label: "4 · Tuning" },
  { id: "review", label: "5 · Review & run" },
];

const OPS = { add: "added to", subtract: "minus", multiply: "multiplied by", divide: "divided by" };
const OP_LABEL = { add: "Add (A + B)", subtract: "Subtract (A − B)", multiply: "Multiply (A × B)", divide: "Divide (A ÷ B)" };
const IMPUTE = { numeric: [["median", "Median (typical value)"], ["mean", "Mean (average)"]], categorical: [["most_frequent", "Most common value"], ["constant:__MISSING__", "Mark as “Missing”"]], boolean: [["most_frequent", "Most common value"]] };
const ENCODE = [["one_hot", "One column per category"], ["ordinal", "Ranked order"], ["frequency", "How common each category is"]];

const pretty = (s) => String(s || "").replace(/_/g, " ");
const parseAtom = (raw) => {
  const v = String(raw).trim();
  if (v === "") return undefined;
  if (v === "null" || v === "None") return null;
  if (v === "true") return true;
  if (v === "false") return false;
  if (/^-?(\d+\.?\d*|\.\d+)(e[+-]?\d+)?$/i.test(v)) return Number(v);
  return v;
};
const show = (v) => (v === null ? "no limit" : String(v));

function missingText(c) {
  const m = c.automatic?.missing;
  if (!m) return "—";
  if (m.action === "impute") return `Fill with ${pretty(m.method)}`;
  return m.missing_count ? "Keep as is" : "None missing";
}

export default function CustomizeRun() {
  const { runId } = useParams();
  const navigate = useNavigate();
  const [cfg, setCfg] = useState(null);
  const [error, setError] = useState("");
  const [tab, setTab] = useState("prep");
  const [busy, setBusy] = useState(false);

  // ---- editable state (only differences from Automatic are sent)
  const [cols, setCols] = useState({});
  const [scaling, setScaling] = useState("");
  const [testPct, setTestPct] = useState(20);
  const [featOff, setFeatOff] = useState(new Set());
  const [newFeats, setNewFeats] = useState([]);
  const [algos, setAlgos] = useState(null);
  const [hpo, setHpo] = useState({});
  const [draft, setDraft] = useState({ name: "", a: "", b: "", op: "add" });

  useEffect(() => { getGuidedConfig(runId).then(setCfg).catch((e) => setError(e.message)); }, [runId]);

  const base = cfg?.automatic_baseline;
  const baseAlgos = useMemo(() => {
    if (!base) return [];
    const fromCands = [...new Set((base.model_selection.candidates || []).map((c) => c.algorithm_id))];
    return fromCands.length ? fromCands : base.model_selection.algorithms.map((a) => a.algorithm_id);
  }, [base]);
  useEffect(() => { if (base && algos === null) setAlgos(new Set(baseAlgos)); }, [base, baseAlgos, algos]);

  if (error) return <Page><ErrorNote error={error} /></Page>;
  if (!cfg || !algos) return <Page><Loading>Loading the automatic run…</Loading></Page>;

  const columns = base.preprocessing.columns;
  const feats = base.feature_engineering.automatic_final_features || [];
  const specs = Object.fromEntries(base.model_selection.algorithms.map((a) => [a.algorithm_id, a]));
  const numericCols = columns.filter((c) => ["numeric", "numeric_categorical"].includes(c.data_type) && c.action === "use").map((c) => c.column);
  const finalSel = base.final_selection || {};

  const setCol = (name, patch) => setCols((s) => {
    const next = { ...(s[name] || {}), ...patch };
    Object.keys(next).forEach((k) => (next[k] === "" || next[k] === undefined) && delete next[k]);
    const out = { ...s, [name]: next };
    if (!Object.keys(next).length) delete out[name];
    return out;
  });

  // ---- build the request body + a readable list of changes
  const changes = [];
  const body = { preprocessing: {}, feature_engineering: {}, model_selection: {}, hyperparameter_optimization: {} };
  if (Object.keys(cols).length) {
    body.preprocessing.columns = cols;
    Object.entries(cols).forEach(([c, o]) => {
      if (o.action === "exclude") changes.push(`Leave out the column “${c}”`);
      if (o.action === "include") changes.push(`Use the column “${c}”`);
      if (o.imputation) changes.push(`Fill missing “${c}” values with ${pretty(o.imputation.replace("constant:__MISSING__", "a ‘Missing’ label"))}`);
      if (o.outlier) changes.push(`Outliers in “${c}”: ${o.outlier === "none" ? "leave untouched" : o.outlier === "iqr_cap" ? "cap extreme values" : "automatic"}`);
      if (o.encoding) changes.push(`Encode “${c}” as ${ENCODE.find((e) => e[0] === o.encoding)?.[1]?.toLowerCase() || o.encoding}`);
    });
  }
  if (scaling) { body.preprocessing.scaling_profile = scaling; changes.push(scaling === "scaled" ? "Always put numbers on a common scale" : "Never rescale numbers"); }
  if (testPct !== 20) { body.preprocessing.split = { test_size: testPct / 100 }; changes.push(`Hold out ${testPct}% of rows for the final test (instead of 20%)`); }

  const kept = feats.filter((f) => !featOff.has(f));
  if (featOff.size || newFeats.length) {
    body.feature_engineering.selected_features = [...kept, ...newFeats.map((n) => n.name)];
    if (featOff.size) changes.push(`Drop ${[...featOff].join(", ")} from the features`);
  }
  if (newFeats.length) {
    body.feature_engineering.new_features = newFeats.map((n) => ({ name: n.name, features: [n.a, n.b], operation: n.op }));
    newFeats.forEach((n) => changes.push(`Create “${n.name}” = ${n.a} ${OPS[n.op]} ${n.b}`));
  }
  const algoList = [...algos];
  if (algoList.length !== baseAlgos.length || algoList.some((a) => !baseAlgos.includes(a))) {
    body.model_selection.algorithms = algoList;
    changes.push(`Compare only: ${algoList.map((a) => specs[a]?.display_name || a).join(", ")}`);
  }
  const hpoErrors = {};
  const hpoOut = {};
  Object.entries(hpo).forEach(([a, params]) => {
    if (!algos.has(a)) return;
    Object.entries(params).forEach(([p, s]) => {
      const checked = validateHpoSetting(s, p, specs[a]?.tunable_parameters?.[p]);
      if (checked.error) { hpoErrors[`${a}.${p}`] = checked.error; return; }
      if (s.mode === "fixed") {
        const v = checked.values[0];
        if (v !== undefined) { (hpoOut[a] ||= { fixed: {}, search_space: {} }).fixed[p] = v; changes.push(`${specs[a]?.display_name}: fix ${pretty(p)} at ${show(v)}`); }
      } else if (s.mode === "range" && s.picked?.length) {
        (hpoOut[a] ||= { fixed: {}, search_space: {} }).search_space[p] = s.picked; changes.push(`${specs[a]?.display_name}: try ${pretty(p)} in {${s.picked.map(show).join(", ")}}`);
      } else if (s.mode === "custom") {
        const vals = checked.values;
        if (vals.length) { (hpoOut[a] ||= { fixed: {}, search_space: {} }).search_space[p] = vals; changes.push(`${specs[a]?.display_name}: try ${pretty(p)} in {${vals.map(show).join(", ")}}`); }
      }
    });
  });
  if (Object.keys(hpoOut).length) body.hyperparameter_optimization.algorithms = hpoOut;

  async function run() {
    if (Object.keys(hpoErrors).length) { setTab("tuning"); return; }
    setBusy(true); setError("");
    try { const r = await startGuidedRun(runId, body); navigate(`/runs/${r.run_id}`); }
    catch (e) { setError(e.message); setBusy(false); }
  }

  const addFeature = () => {
    const name = draft.name.trim();
    if (!name || !draft.a || !draft.b || draft.a === draft.b) return setError("Give the new feature a name and pick two different columns.");
    if (feats.includes(name) || newFeats.some((n) => n.name === name)) return setError("A feature with that name already exists.");
    setError(""); setNewFeats([...newFeats, { name, a: draft.a, b: draft.b, op: draft.op }]); setDraft({ name: "", a: "", b: "", op: "add" });
  };

  return (
    <Page wide>
      <Crumbs items={[{ label: "Runs", to: "/runs" }, { label: "Automatic run", to: `/runs/${runId}/results` }, { label: "Customize" }]} />
      <Header eyebrow="Guided mode" title="Customize and run again"
        lead="The automatic run is your starting point. Change only what you want — everything you leave alone stays exactly as the automatic run chose. Your changes create a new run that you can compare with the original." />
      <ErrorNote error={error} />

      <div className="st-tabs" role="tablist">
        {TABS.map((t) => <button key={t.id} role="tab" aria-selected={tab === t.id} className={`st-tab${tab === t.id ? " active" : ""}`} onClick={() => setTab(t.id)}>{t.label}</button>)}
        <span className="st-spacer" />
        <span className="st-muted" style={{ alignSelf: "center" }}>{changes.length ? `${changes.length} change${changes.length > 1 ? "s" : ""}` : "No changes yet"}</span>
      </div>

      {tab === "prep" && (
        <div className="st-stack">
          <Section title="Each column" hint="The automatic choice is shown first. Pick something else only if you know the data better.">
            <div className="st-gtable"><div className="st-gtable-inner">
              <div className="st-gcol head"><span>Column</span><span>Use it?</span><span>Missing values</span><span>Extreme values</span><span>Text → numbers</span></div>
              {columns.map((c) => {
                const o = cols[c.column] || {};
                const isNum = c.data_type === "numeric";
                const isBool = c.data_type === "boolean";
                const isCat = !isNum && c.data_type;
                const using = o.action ? o.action === "include" : c.action === "use";
                const impOpts = IMPUTE[isNum ? "numeric" : isBool ? "boolean" : "categorical"];
                return (
                  <div key={c.column} className={`st-gcol${Object.keys(o).length ? " changed" : ""}`}>
                    <div><strong style={{ overflowWrap: "anywhere" }}>{c.column}</strong><small>{pretty(c.data_type) || "not used"}</small></div>
                    <div>
                      <select className="st-select st-select-sm" aria-label={`Use ${c.column}`} value={o.action || ""} disabled={!(c.action === "use" ? c.can_exclude : c.can_include)}
                        onChange={(e) => setCol(c.column, { action: e.target.value })}>
                        <option value="">{c.action === "use" ? "Automatic: use" : "Automatic: leave out"}</option>
                        {c.action === "use" ? <option value="exclude">Leave out</option> : <option value="include">Use it</option>}
                      </select>
                      {!(c.action === "use" ? c.can_exclude : c.can_include) && <small>Protected</small>}
                    </div>
                    <div>
                      {using && c.action === "use" && c.data_type ? (
                        <select className="st-select st-select-sm" aria-label={`Missing values in ${c.column}`} value={o.imputation || ""} onChange={(e) => setCol(c.column, { imputation: e.target.value })}>
                          <option value="">Automatic: {missingText(c)}</option>
                          {impOpts.map(([v, l]) => <option key={v} value={v}>{l}</option>)}
                        </select>
                      ) : <span className="st-muted">—</span>}
                    </div>
                    <div>
                      {using && c.action === "use" && isNum ? (
                        <select className="st-select st-select-sm" aria-label={`Outliers in ${c.column}`} value={o.outlier || ""} onChange={(e) => setCol(c.column, { outlier: e.target.value })}>
                          <option value="">Automatic{c.automatic?.outlier ? ": capped" : ": none needed"}</option>
                          <option value="iqr_cap">Cap extreme values</option>
                          <option value="none">Leave untouched</option>
                        </select>
                      ) : <span className="st-muted">—</span>}
                    </div>
                    <div>
                      {using && c.action === "use" && isCat && !isBool ? (
                        <select className="st-select st-select-sm" aria-label={`Encoding of ${c.column}`} value={o.encoding || ""} onChange={(e) => setCol(c.column, { encoding: e.target.value })}>
                          <option value="">Automatic: {pretty(c.automatic?.encoding) || "default"}</option>
                          {ENCODE.map(([v, l]) => <option key={v} value={v}>{l}</option>)}
                        </select>
                      ) : <span className="st-muted">—</span>}
                    </div>
                  </div>
                );
              })}
            </div></div>
          </Section>

          <div className="st-grid-2">
            <div className="st-card st-card-pad">
              <h3 className="st-h2" style={{ fontSize: 16 }}>Scaling numbers</h3>
              <p className="st-hint" style={{ margin: "4px 0 10px" }}>Some algorithms (like logistic regression) work best when numbers share a common scale; tree-based ones do not care.</p>
              <select className="st-select" value={scaling} onChange={(e) => setScaling(e.target.value)} aria-label="Scaling">
                <option value="">Automatic — the best option is chosen for each algorithm</option>
                <option value="scaled">Always scale numbers</option>
                <option value="plain">Never scale numbers</option>
              </select>
            </div>
            <div className="st-card st-card-pad">
              <h3 className="st-h2" style={{ fontSize: 16 }}>Train / test split</h3>
              <p className="st-hint" style={{ margin: "4px 0 10px" }}>The test rows are locked away and used only once at the very end. More test rows give a steadier score; fewer leave more to learn from.</p>
              <div className="st-row"><input type="range" className="st-range" min={10} max={40} step={5} value={testPct} onChange={(e) => setTestPct(+e.target.value)} aria-label="Test share" style={{ flex: 1 }} /><strong style={{ minWidth: 110 }}>{testPct}% test · {100 - testPct}% train</strong></div>
              <p className="st-help">Automatic uses 20% test.</p>
            </div>
          </div>
        </div>
      )}

      {tab === "features" && (
        <div className="st-stack">
          <Section title="Features to keep" hint="Untick a feature to remove it from the model. The automatic run kept all of these.">
            <div className="st-grid-3">
              {feats.map((f) => (
                <label key={f} className={`st-algo${!featOff.has(f) ? " on" : ""}`} style={{ gridTemplateColumns: "24px 1fr" }}>
                  <input type="checkbox" checked={!featOff.has(f)} onChange={() => setFeatOff((s) => { const n = new Set(s); n.has(f) ? n.delete(f) : n.add(f); return n; })} style={{ accentColor: "#8F185F" }} />
                  <b>{f}</b>
                </label>
              ))}
            </div>
            {kept.length + newFeats.length === 0 && <div className="st-mt"><Callout tone="error" title="At least one feature is needed">Keep at least one feature so the model has something to learn from.</Callout></div>}
          </Section>
          <Section title="Create a new feature" hint="Combine two number columns into one — for example, siblings + parents = family size.">
            <div className="st-card st-card-pad">
              {numericCols.length < 2 ? <p className="st-muted">This dataset has fewer than two numeric columns to combine.</p> : (
                <div className="st-grid-2" style={{ gridTemplateColumns: "1.2fr 1fr 1fr 1fr auto", alignItems: "end" }}>
                  <div className="st-field"><label className="st-label" htmlFor="nf-name">New feature name</label><input id="nf-name" className="st-input" value={draft.name} placeholder="e.g. FamilySize" onChange={(e) => setDraft({ ...draft, name: e.target.value.replace(/\s+/g, "_") })} /></div>
                  <div className="st-field"><label className="st-label" htmlFor="nf-a">Column A</label><select id="nf-a" className="st-select" value={draft.a} onChange={(e) => setDraft({ ...draft, a: e.target.value })}><option value="">Choose…</option>{numericCols.map((c) => <option key={c}>{c}</option>)}</select></div>
                  <div className="st-field"><label className="st-label" htmlFor="nf-op">Operation</label><select id="nf-op" className="st-select" value={draft.op} onChange={(e) => setDraft({ ...draft, op: e.target.value })}>{Object.entries(OP_LABEL).map(([v, l]) => <option key={v} value={v}>{l}</option>)}</select></div>
                  <div className="st-field"><label className="st-label" htmlFor="nf-b">Column B</label><select id="nf-b" className="st-select" value={draft.b} onChange={(e) => setDraft({ ...draft, b: e.target.value })}><option value="">Choose…</option>{numericCols.map((c) => <option key={c}>{c}</option>)}</select></div>
                  <Button onClick={addFeature}>Add</Button>
                </div>
              )}
              {newFeats.length > 0 && (
                <ul className="st-list st-mt" style={{ listStyle: "none", padding: 0 }}>
                  {newFeats.map((n) => (
                    <li key={n.name} className="st-row" style={{ padding: "8px 0", borderTop: "1px solid #E8EBEF" }}>
                      <Badge tone="wine">New</Badge><strong>{n.name}</strong><span className="st-muted">= {n.a} {OPS[n.op]} {n.b}</span><span className="st-spacer" />
                      <button className="st-link-btn" onClick={() => setNewFeats(newFeats.filter((x) => x.name !== n.name))}>Remove</button>
                    </li>
                  ))}
                </ul>
              )}
            </div>
          </Section>
        </div>
      )}

      {tab === "algos" && (
        <Section title="Algorithms to compare" hint={`The automatic run compared ${baseAlgos.length} algorithms and chose ${specs[finalSel.algorithm_id]?.display_name || "one"}. Tick the ones you want in the comparison.`}>
          <div className="st-stack">
            {Object.values(specs).map((a) => {
              const on = algos.has(a.algorithm_id);
              return (
                <label key={a.algorithm_id} className={`st-algo${on ? " on" : ""}`}>
                  <input type="checkbox" checked={on} style={{ accentColor: "#8F185F", marginTop: 3 }} onChange={() => setAlgos((s) => { const n = new Set(s); n.has(a.algorithm_id) ? n.delete(a.algorithm_id) : n.add(a.algorithm_id); return n; })} />
                  <div><b>{a.display_name}</b><p>{a.notes || `A ${pretty(a.family)} method${(a.tags || []).length ? ` (${a.tags.map(pretty).join(", ")})` : ""}.`}</p></div>
                  <div className="st-row">
                    <Badge tone="muted">{pretty(a.cost_tier)} cost</Badge>
                    {baseAlgos.includes(a.algorithm_id) && <Badge tone="wine">In automatic run</Badge>}
                    {a.algorithm_id === finalSel.algorithm_id && <Badge tone="success">Winner</Badge>}
                  </div>
                </label>
              );
            })}
          </div>
          {algos.size === 0 && <div className="st-mt"><Callout tone="error" title="Choose at least one algorithm">The pipeline needs something to compare.</Callout></div>}
        </Section>
      )}

      {tab === "tuning" && (
        <Section title="Algorithm settings" hint="Each setting can be left to the automatic search, fixed at one value, searched over values you pick, or searched over your own list.">
          <div className="st-stack">
            {[...algos].map((id) => {
              const a = specs[id]; if (!a) return null;
              const params = Object.keys(a.tunable_parameters || {});
              if (!params.length) return <div key={id} className="st-card st-card-pad"><strong>{a.display_name}</strong><p className="st-hint">Has no settings to tune.</p></div>;
              return (
                <div key={id} className="st-card">
                  <div className="st-card-h"><h3>{a.display_name}</h3>{finalSel.algorithm_id === id && <Badge tone="success">Automatic winner</Badge>}</div>
                  {params.map((p) => {
                    const s = (hpo[id] || {})[p] || { mode: "auto" };
                    const opts = a.tunable_parameters[p];
                    const setS = (patch) => setHpo((h) => ({ ...h, [id]: { ...(h[id] || {}), [p]: { ...s, ...patch } } }));
                    const autoVal = (finalSel.algorithm_id === id && finalSel.hyperparameters?.[p] !== undefined) ? ` (chose ${show(finalSel.hyperparameters[p])})` : "";
                    return (
                      <div className="st-hpo-row" key={p}>
                        <div><strong>{pretty(p)}</strong><small className="st-muted" style={{ display: "block" }}>Automatic tries {opts.map(show).join(", ")}</small></div>
                        <select className="st-select st-select-sm" value={s.mode} aria-label={`${pretty(p)} mode`} onChange={(e) => setS({ mode: e.target.value })}>
                          <option value="auto">Automatic{autoVal}</option><option value="fixed">Fixed value</option><option value="range">Pick values to try</option><option value="custom">Type my own values</option>
                        </select>
                        <div>
                          {s.mode === "fixed" && <input className="st-input st-input-sm" inputMode={opts.some((o) => typeof o === "number") ? "decimal" : "text"} aria-invalid={Boolean(hpoErrors[`${id}.${p}`])} placeholder="One value, e.g. 0.1" value={s.fixed ?? ""} onChange={(e) => setS({ fixed: e.target.value })} aria-label={`${pretty(p)} fixed value`} />}
                          {s.mode === "range" && <div className="st-row" style={{ gap: 12 }}>{opts.map((o) => (
                            <label key={String(o)} className="st-check" style={{ alignItems: "center" }}><input type="checkbox" checked={(s.picked || []).includes(o)} onChange={() => setS({ picked: (s.picked || []).includes(o) ? s.picked.filter((x) => x !== o) : [...(s.picked || []), o] })} />{show(o)}</label>))}</div>}
                          {s.mode === "custom" && <input className="st-input st-input-sm" aria-invalid={Boolean(hpoErrors[`${id}.${p}`])} placeholder="Comma-separated, e.g. 0.05, 0.2, 0.5" value={s.custom ?? ""} onChange={(e) => setS({ custom: e.target.value })} aria-label={`${pretty(p)} custom values`} />}
                          {hpoErrors[`${id}.${p}`] && <small role="alert" style={{ color: "#a11932", display: "block" }}>{hpoErrors[`${id}.${p}`]}</small>}
                          {s.mode === "auto" && <span className="st-muted">Left to the automatic search</span>}
                        </div>
                      </div>
                    );
                  })}
                </div>
              );
            })}
          </div>
        </Section>
      )}

      {tab === "review" && (
        <Section title="Your changes" hint="Review, then run. The automatic run and its results stay untouched.">
          <div className="st-card st-card-pad">
            {changes.length ? <ul className="st-list">{changes.map((c, i) => <li key={i}>{c}</li>)}</ul> : <p className="st-muted">You have not changed anything, so this run would repeat the automatic choices.</p>}
          </div>
        </Section>
      )}

      <div className="st-sticky-bar">
        <span className="st-muted">{changes.length ? `${changes.length} change${changes.length > 1 ? "s" : ""} will be applied` : "Nothing changed yet — this will repeat the automatic run"}</span>
        <div className="st-row">
          {tab !== "review" && <Button variant="secondary" onClick={() => setTab(TABS[TABS.findIndex((t) => t.id === tab) + 1].id)}>Next →</Button>}
          <Button onClick={run} disabled={busy || Object.keys(hpoErrors).length > 0 || algos.size === 0 || kept.length + newFeats.length === 0}>{busy ? "Starting…" : "Run customised pipeline"}</Button>
        </div>
      </div>
    </Page>
  );
}
