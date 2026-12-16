import { BrowserRouter, Navigate, Route, Routes, useParams } from "react-router-dom";

import AppShell from "./components/AppShell";
import PageErrorBoundary from "./components/PageErrorBoundary";
import Home from "./pages/Home";
import UploadDataset from "./pages/UploadDataset";
import DatasetAnalysis from "./pages/DatasetAnalysis";
import TargetValidation from "./pages/TargetValidation";
import Datasets from "./pages/Datasets";
import Runs from "./pages/Runs";
import RunWorkspace from "./pages/RunWorkspace";
import RunInspection from "./pages/RunInspection";
import FinalResults from "./pages/FinalResults";
import PredictNewData from "./pages/PredictNewData";
import CustomizeRun from "./pages/CustomizeRun";
import GuidedComparison from "./pages/GuidedComparison";
import Settings from "./pages/Settings";
import Auth from "./pages/Auth";

function TargetResultsRedirect() {
  const { datasetId } = useParams();
  return <Navigate to={`/datasets/${datasetId}/target`} replace />;
}

const guard = (el) => <PageErrorBoundary>{el}</PageErrorBoundary>;

export default function App() {
  return (
    <BrowserRouter>
      <Routes>
        <Route element={<AppShell />}>
          <Route path="/" element={<Home />} />
          <Route path="/upload" element={<UploadDataset />} />
          <Route path="/datasets" element={guard(<Datasets />)} />
          <Route path="/datasets/:datasetId" element={<DatasetAnalysis />} />
          <Route path="/datasets/:datasetId/target" element={guard(<TargetValidation />)} />
          <Route path="/datasets/:datasetId/target/results" element={<TargetResultsRedirect />} />
          <Route path="/runs" element={guard(<Runs />)} />
          <Route path="/runs/:runId" element={guard(<RunWorkspace />)} />
          <Route path="/runs/:runId/results" element={guard(<FinalResults />)} />
          <Route path="/runs/:runId/inspect" element={guard(<RunInspection />)} />
          <Route path="/runs/:runId/inspect/:stage" element={guard(<RunInspection />)} />
          <Route path="/runs/:runId/customize" element={guard(<CustomizeRun />)} />
          <Route path="/runs/:runId/compare" element={guard(<GuidedComparison />)} />
          <Route path="/runs/:runId/predict" element={guard(<PredictNewData />)} />
          <Route path="/account" element={<Auth />} />
          <Route path="/settings" element={<Settings />} />
        </Route>
        <Route path="*" element={<Navigate to="/" replace />} />
      </Routes>
    </BrowserRouter>
  );
}
