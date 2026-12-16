import { identityHeaders, withIdentity, getGuestId } from "./session";

const BASE = "/api";

export class ApiError extends Error {
  constructor(message, status) { super(message); this.status = status; }
}

function plainMessage(detail, status) {
  if (typeof detail === "string") {
    // Backend codes look like "GUIDED_INVALID_SPLIT: message" — show only the message.
    return detail.replace(/^[A-Z0-9_]{4,}:\s*/, "");
  }
  if (Array.isArray(detail)) return detail.map((d) => d.msg || String(d)).join(" ");
  if (status === 404) return "We could not find that. It may have been removed or belongs to another account.";
  return "Something went wrong. Please try again.";
}

export async function apiFetch(path, { method = "GET", body, headers = {}, raw = false } = {}) {
  const init = { method, headers: { Accept: "application/json", ...identityHeaders(), ...headers } };
  if (body instanceof FormData) init.body = body;
  else if (body !== undefined) { init.body = JSON.stringify(body); init.headers["Content-Type"] = "application/json"; }
  let response;
  try {
    response = await fetch(`${BASE}${path}`, init);
  } catch {
    throw new ApiError("Cannot reach the AutoML server. Please check that the backend is running.", 0);
  }
  if (raw) return response;
  const data = await response.json().catch(() => ({}));
  if (!response.ok) throw new ApiError(plainMessage(data.detail, response.status), response.status);
  return data;
}

export const downloadUrl = (path) => withIdentity(`${BASE}${path}`);

// ---- accounts
// Account entry must work even when a previous bearer token has expired.
// Guest adoption is authorized by the current guest credential, not that token.
const accountHeaders = () => ({ "X-Guest-Id": getGuestId(), Authorization: "" });
export const register = (payload) => apiFetch("/auth/register", { method: "POST", body: payload, headers: accountHeaders() });
export const login = (payload) => apiFetch("/auth/login", { method: "POST", body: payload, headers: accountHeaders() });
export const whoAmI = () => apiFetch("/auth/me");

// ---- datasets and target
export const listDatasets = async () => (await apiFetch("/datasets")).datasets || [];
export const getDatasetDetail = (id) => apiFetch(`/datasets/${encodeURIComponent(id)}`);
export const checkTarget = async (id, column) => {
  const d = await apiFetch(`/datasets/${encodeURIComponent(id)}/target`, { method: "POST", body: { target_column: column } });
  return d.target || d;
};
export const getSavedTarget = (id) => apiFetch(`/datasets/${encodeURIComponent(id)}/target`);

// ---- runs
export const startRun = async (datasetId) => (await apiFetch("/runs", { method: "POST", body: { dataset_id: datasetId, mode: "automatic" } })).run;
export const listRuns = async (datasetId) => (await apiFetch(`/runs${datasetId ? `?dataset_id=${encodeURIComponent(datasetId)}` : ""}`)).runs || [];
export const getRunRecord = async (id) => (await apiFetch(`/runs/${encodeURIComponent(id)}`)).run;
export const getSummary = async (id) => (await apiFetch(`/runs/${encodeURIComponent(id)}/summary`)).summary;
export const getPipeline = async (id) => (await apiFetch(`/runs/${encodeURIComponent(id)}/pipeline`)).pipeline;
export const getStageView = async (id, stage) => (await apiFetch(`/runs/${encodeURIComponent(id)}/stages/${stage}`)).view;
export const getComparison = async (id) => (await apiFetch(`/runs/${encodeURIComponent(id)}/compare`)).comparison;

// ---- guided mode
export const getGuidedConfig = async (id) => (await apiFetch(`/runs/${encodeURIComponent(id)}/guided-config`)).guided_config;
export const startGuidedRun = async (id, config) => (await apiFetch(`/runs/${encodeURIComponent(id)}/guided-run`, { method: "POST", body: { config } })).run;

// ---- prediction
export const getPredictionSchema = async (id) => (await apiFetch(`/runs/${encodeURIComponent(id)}/predict/schema`)).schema;
export const checkPredictionFile = async (id, file) => {
  const form = new FormData(); form.append("file", file);
  return (await apiFetch(`/runs/${encodeURIComponent(id)}/predict/check`, { method: "POST", body: form })).check;
};
export const predictFile = async (id, file) => {
  const form = new FormData(); form.append("file", file);
  return (await apiFetch(`/runs/${encodeURIComponent(id)}/predict`, { method: "POST", body: form })).prediction;
};
export const predictManual = async (id, row) => (await apiFetch(`/runs/${encodeURIComponent(id)}/predict/manual`, { method: "POST", body: { row } })).prediction;
