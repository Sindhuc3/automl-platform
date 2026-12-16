import { useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { listRuns, listDatasets } from "../services/api";
import { Page, Header, Badge, Button, Empty, Loading, ErrorNote, fmtDate, modeLabel, statusLabel, statusTone, pollUntil } from "../components/ui";

export default function Runs() {
  const [runs, setRuns] = useState(null);
  const [names, setNames] = useState({});
  const [error, setError] = useState("");
  useEffect(() => {
    listDatasets().then((d) => setNames(Object.fromEntries(d.map((x) => [x.dataset_id, x])))).catch(() => {});
    return pollUntil(async () => { const r = await listRuns(); setRuns(r); return r; }, (r) => !r.some((x) => x.status === "running" || x.status === "queued"), 3000);
  }, []);
  if (error) return <Page><ErrorNote error={error} /></Page>;
  if (!runs) return <Page><Loading>Loading runs…</Loading></Page>;
  const parents = runs.filter((r) => !r.parent_run_id);
  const kids = (id) => runs.filter((r) => r.parent_run_id === id);
  const link = (r) => (r.status === "completed" ? `/runs/${r.run_id}/results` : `/runs/${r.run_id}`);
  const row = (r, child) => (
    <tr key={r.run_id}>
      <td style={{ paddingLeft: child ? 36 : 16 }}>{child && "↳ "}<Link to={link(r)}><strong>{modeLabel(r.mode)} run</strong></Link><div className="st-muted" style={{ fontSize: 12.5 }}>{names[r.dataset_id]?.original_filename || ""}{names[r.dataset_id]?.target_column ? ` · predicting ${names[r.dataset_id].target_column}` : ""}</div></td>
      <td>{fmtDate(r.created_at)}</td>
      <td><Badge tone={statusTone(r.status)}>{r.status === "running" && <span className="st-spinner" />} {statusLabel(r.status)}</Badge></td>
      <td className="st-num">{r.status === "completed" ? "100%" : `${Math.round(r.progress || 0)}%`}</td>
      <td><Link to={link(r)}>{r.status === "completed" ? "View results" : "Open"} →</Link></td>
    </tr>
  );
  return (
    <Page>
      <Header eyebrow="History" title="Runs" lead="Every model you have built. Customised runs are listed under the automatic run they came from."><Button to="/upload">New dataset</Button></Header>
      {!runs.length ? <Empty title="No runs yet" action={<Button to="/upload">Upload a dataset</Button>}>Upload a dataset, choose what to predict, and your first run will appear here.</Empty> : (
        <div className="st-table-wrap"><table className="st-table"><thead><tr><th>Run</th><th>Started</th><th>Status</th><th className="st-num">Progress</th><th /></tr></thead>
          <tbody>{parents.flatMap((p) => [row(p, false), ...kids(p.run_id).map((k) => row(k, true))])}{runs.filter((r) => r.parent_run_id && !parents.some((p) => p.run_id === r.parent_run_id)).map((r) => row(r, true))}</tbody></table></div>
      )}
    </Page>
  );
}
