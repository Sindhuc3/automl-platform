from pathlib import Path
from fastapi import APIRouter, HTTPException, UploadFile, File
from fastapi.responses import FileResponse

from app.database.mongodb import final_model_runs_collection, model_evaluation_runs_collection
from app.services.final_model_service import get_final_results, create_model_package, predict_new_data
import pandas as pd

router = APIRouter(prefix="/api/runs", tags=["Final Model Results"])


@router.get("/{run_id}/results")
def final_results(run_id: str):
    result = get_final_results(run_id)
    if not result:
        raise HTTPException(status_code=409, detail="Final results are not ready. M7 and M8 must complete successfully.")
    return {"results": result}


@router.get("/{run_id}/model-package")
def download_model_package(run_id: str):
    try:
        path = create_model_package(run_id)
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc))
    return FileResponse(path, media_type="application/zip", filename=f"automl-model-{run_id}.zip")


@router.get("/{run_id}/final-report")
def download_final_report(run_id: str, format: str = "txt"):
    evaluation = model_evaluation_runs_collection.find_one({"run_id": run_id}, {"_id": 0})
    if not evaluation:
        raise HTTPException(status_code=409, detail="Final report is not available until M8 completes.")
    paths = evaluation.get("artifact_paths") or {}
    key = "report_json" if format.lower() == "json" else "report_text"
    path = Path(paths.get(key, ""))
    if not path.exists():
        raise HTTPException(status_code=404, detail="Final report artifact was not found.")
    media = "application/json" if key == "report_json" else "text/plain"
    suffix = "json" if key == "report_json" else "txt"
    return FileResponse(path, media_type=media, filename=f"automl-final-report-{run_id}.{suffix}")


@router.get("/{run_id}/m7")
def final_training_status(run_id: str):
    result = final_model_runs_collection.find_one({"run_id": run_id}, {"_id": 0})
    if not result:
        raise HTTPException(status_code=404, detail="M7 final training output is not available.")
    # Artifact paths are internal server details and are not exposed to clients.
    result.pop("artifact_path", None)
    return {"m7": result}


@router.get("/{run_id}/m8")
def final_evaluation_status(run_id: str):
    result = model_evaluation_runs_collection.find_one({"run_id": run_id}, {"_id": 0})
    if not result:
        raise HTTPException(status_code=404, detail="M8 evaluation output is not available.")
    return {"m8": result}


@router.post("/{run_id}/predict")
async def predict_upload(run_id: str, file: UploadFile = File(...)):
    name = (file.filename or "").lower()
    if not name.endswith(".csv"):
        raise HTTPException(status_code=400, detail="Please upload a CSV file for prediction.")
    try:
        content = await file.read()
        import io
        frame = pd.read_csv(io.BytesIO(content))
        result = predict_new_data(run_id, frame)
        return {"prediction": result}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {exc}")
