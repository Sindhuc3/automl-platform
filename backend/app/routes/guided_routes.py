from fastapi import APIRouter, HTTPException

from app.services.guided_service import get_guided_config, validate_guided_config
from app.schemas.guided_schema import GuidedRunRequest
from app.services.run_service import start_guided_run, get_run_comparison

router = APIRouter(prefix="/api/runs", tags=["Guided Mode"])


@router.get("/{run_id}/guided-config")
def guided_config(run_id: str):
    try:
        return {"guided_config": get_guided_config(run_id)}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@router.post("/{run_id}/guided-run")
def guided_run(run_id: str, request: GuidedRunRequest):
    config = request.config.model_dump(exclude_none=True)
    try:
        validate_guided_config(run_id, config)
        return {"run": start_guided_run(run_id, config)}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Unable to start guided run: {exc}")


@router.get("/{run_id}/comparison")
def comparison(run_id: str):
    try:
        return {"comparison": get_run_comparison(run_id)}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
