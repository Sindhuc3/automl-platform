const API_BASE_URL = "http://127.0.0.1:8000/api";
async function request(url, options={}) {
  const response = await fetch(url, options);
  const data = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(data.detail || "Run request failed.");
  return data;
}
export async function startAutoMLRun(datasetId, options={}) {
  const data = await request(`${API_BASE_URL}/runs`, {method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify({dataset_id:datasetId, mode:options.mode||"automatic", options:options.options||{}})});
  return data.run;
}
export async function getRuns(datasetId=null) {
  const url = datasetId ? `${API_BASE_URL}/runs?dataset_id=${encodeURIComponent(datasetId)}` : `${API_BASE_URL}/runs`;
  const data = await request(url); return data.runs || [];
}
export async function getRun(runId) { const data=await request(`${API_BASE_URL}/runs/${runId}`); return data.run; }

export async function getFinalResults(runId) {
  const data = await request(`${API_BASE_URL}/runs/${encodeURIComponent(runId)}/results`);
  return data.results;
}
export async function uploadPrediction(runId, file) {
  const form = new FormData();
  form.append("file", file);
  const data = await request(`${API_BASE_URL}/runs/${encodeURIComponent(runId)}/predict`, {method:"POST", body:form});
  return data.prediction;
}
