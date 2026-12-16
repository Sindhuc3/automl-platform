"""Run-scoped, user-facing endpoints: explanations, downloads and prediction helpers."""
import io
from pathlib import Path

import pandas as pd
from fastapi import APIRouter, File, HTTPException, UploadFile
from fastapi.responses import FileResponse

from app.explain.views import (
    Context, comparison_view, pipeline_overview, results_view, stage_view,
)
from app.services.final_model_service import (
    check_prediction_columns, create_model_package, get_prediction_schema,
    predict_new_data, predict_records,
)

router = APIRouter(prefix="/api/runs", tags=["Explanations"])


def _bad(exc: Exception, default=400):
    text = str(exc)
    code = 404 if text.startswith("RUN_NOT_FOUND") else default
    return HTTPException(status_code=code, detail=text)


@router.get("/{run_id}/pipeline")
def pipeline(run_id: str):
    try:
        return {"pipeline": pipeline_overview(run_id)}
    except ValueError as exc:
        raise _bad(exc)


@router.get("/{run_id}/stages/{stage}")
def stage(run_id: str, stage: str):
    try:
        return {"view": stage_view(run_id, stage)}
    except ValueError as exc:
        raise _bad(exc)


@router.get("/{run_id}/summary")
def summary(run_id: str):
    try:
        return {"summary": results_view(run_id)}
    except ValueError as exc:
        status = 409 if str(exc).startswith("RESULTS_NOT_READY") else 400
        raise _bad(exc, status)


@router.get("/{run_id}/compare")
def compare(run_id: str):
    try:
        return {"comparison": comparison_view(run_id)}
    except ValueError as exc:
        raise _bad(exc)


_DOWNLOADS = {
    "pre_log": ("pre", "readable_report", "preprocessing-log.txt"),
    "pre_dataset": ("pre", "processed_dataset", "preprocessed-dataset.csv"),
    "fe_dataset": ("fe", "engineered_training_features", "dataset-with-engineered-features.csv"),
    "fe_report": ("fe", "report", "feature-engineering-report.json"),
    "report_txt": ("m8", "report_text", "evaluation-report.txt"),
    "report_json": ("m8", "report_json", "evaluation-report.json"),
}


@router.get("/{run_id}/download/{key}")
def download(run_id: str, key: str):
    if key == "model":
        try:
            path = create_model_package(run_id)
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc))
        return FileResponse(path, media_type="application/zip", filename=f"automl-model-{run_id}.zip")
    spec = _DOWNLOADS.get(key)
    if not spec:
        raise HTTPException(status_code=404, detail="Unknown download.")
    try:
        ctx = Context(run_id)
    except ValueError as exc:
        raise _bad(exc)
    source, artifact, filename = spec
    paths = {"pre": (ctx.pre or {}).get("artifact_paths"), "fe": (ctx.fe or {}).get("artifact_paths"), "m8": ctx.m8_paths}[source] or {}
    raw = paths.get(artifact)
    if not raw or not Path(raw).is_file():
        raise HTTPException(status_code=404, detail="This file is not available for the run.")
    return FileResponse(raw, filename=filename, media_type="application/octet-stream")


@router.get("/{run_id}/predict/schema")
def predict_schema(run_id: str):
    try:
        return {"schema": get_prediction_schema(run_id)}
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc))


@router.post("/{run_id}/predict/check")
async def predict_check(run_id: str, file: UploadFile = File(...)):
    try:
        content = await file.read()
        frame = pd.read_csv(io.BytesIO(content), nrows=5)
        report = check_prediction_columns(run_id, list(frame.columns))
        full = pd.read_csv(io.BytesIO(content))
        report["row_count"] = int(len(full))
        return {"check": report}
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Could not read this file as CSV: {exc}")


@router.post("/{run_id}/predict/manual")
def predict_manual(run_id: str, request: dict):
    try:
        return {"prediction": predict_records(run_id, request.get("rows") or ([request["row"]] if request.get("row") else []))}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {exc}")
