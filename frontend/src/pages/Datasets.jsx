import { useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { listDatasets } from "../services/api";
import { Page, Header, Badge, Button, Empty, Loading, ErrorNote, fmtDate } from "../components/ui";

export default function Datasets() {
  const [rows, setRows] = useState(null);
  const [error, setError] = useState("");
  useEffect(() => { listDatasets().then(setRows).catch((e) => setError(e.message)); }, []);
  if (error) return <Page><ErrorNote error={error} /></Page>;
  if (!rows) return <Page><Loading>Loading datasets…</Loading></Page>;
  return (
    <Page>
      <Header eyebrow="Your data" title="Datasets" lead="Files you have uploaded. Open one to review its analysis or choose what to predict."><Button to="/upload">Upload dataset</Button></Header>
      {!rows.length ? <Empty title="No datasets yet" action={<Button to="/upload">Upload your first dataset</Button>}>Upload a CSV or Excel file to get started.</Empty> : (
        <div className="st-table-wrap"><table className="st-table"><thead><tr><th>Dataset</th><th className="st-num">Rows</th><th className="st-num">Columns</th><th>Target</th><th>Uploaded</th><th /></tr></thead>
          <tbody>{rows.map((d) => (
            <tr key={d.dataset_id}>
              <td><Link to={`/datasets/${d.dataset_id}`}><strong>{d.original_filename}</strong></Link></td>
              <td className="st-num">{d.rows?.toLocaleString()}</td><td className="st-num">{d.columns}</td>
              <td>{d.target_column ? <Badge tone="wine">{d.target_column}</Badge> : <span className="st-muted">Not chosen</span>}</td>
              <td>{fmtDate(d.created_at)}</td>
              <td><Link to={`/datasets/${d.dataset_id}/target`}>{d.target_column ? "Change target" : "Choose target"} →</Link></td>
            </tr>))}</tbody></table></div>
      )}
    </Page>
  );
}
