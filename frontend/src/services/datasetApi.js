import axios from "axios";
import { identityHeaders } from "./session";


const api = axios.create({
  baseURL: "/api",
  headers: {
    Accept: "application/json"
  }
});

// Every request carries the signed-in token, or the guest id when signed out.
api.interceptors.request.use((config) => {
  Object.entries(identityHeaders()).forEach(([k, v]) => {
    if (config.headers && typeof config.headers.set === "function") config.headers.set(k, v);
    else config.headers = { ...(config.headers || {}), [k]: v };
  });
  return config;
});


export async function uploadDataset(file, onUploadProgress) {

  const formData = new FormData();

  formData.append("file", file);

  const response = await api.post(
    "/datasets/upload",
    formData,
    {
      // Let the browser/Axios add the multipart boundary automatically.
      // Manually setting this header can produce a body the backend cannot parse.
      onUploadProgress
    }
  );

  return response.data;
}


export async function getDataset(datasetId) {

  const response = await api.get(
    `/datasets/${datasetId}`
  );

  return response.data;
}


export async function getQualityReport(datasetId) {

  const response = await api.get(
    `/datasets/${datasetId}/quality-report`
  );

  return response.data;
}


export async function getDatasets() {

  const response = await api.get(
    "/datasets"
  );

  return response.data;
}


export async function saveTargetColumn(
  datasetId,
  targetColumn
) {

  const response = await api.post(
    `/datasets/${datasetId}/target`,
    {
      target_column: targetColumn
    }
  );

  return response.data;
}