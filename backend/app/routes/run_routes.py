from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field
from typing import Any, Literal
from app.services.run_service import start_run, get_run, list_runs

router = APIRouter(prefix="/api/runs", tags=["AutoML Runs"])


class RunRequest(BaseModel):
    dataset_id: str = Field(min_length=1)
    mode: Literal["automatic", "guided"] = "automatic"
    options: dict[str, Any] = Field(default_factory=dict)
    parent_run_id: str | None = None

@router.post("")
def create_run(request: RunRequest):
    dataset_id = request.dataset_id.strip()
    if not dataset_id:
        raise HTTPException(400, "dataset_id is required.")
    mode = request.mode
    if mode not in {"automatic", "guided"}:
        raise HTTPException(400, "mode must be automatic or guided.")
    try:
        return {"run": start_run(dataset_id, mode, request.options, request.parent_run_id)}
    except ValueError as exc:
        raise HTTPException(400, str(exc))
    except Exception as exc:
        raise HTTPException(500, f"Unable to start run: {exc}")

@router.get("")
def runs(dataset_id: str | None = None, limit: int = 30):
    return {"runs": list_runs(dataset_id, max(1, min(limit, 100)))}

@router.get("/{run_id}")
def read_run(run_id: str):
    result = get_run(run_id)
    if not result:
        raise HTTPException(404, "Run not found.")
    return {"run": result}
