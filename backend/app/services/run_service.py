from __future__ import annotations

import json
import uuid
import logging
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from typing import Any

from app.auth.context import current_owner
from app.database.mongodb import automl_runs_collection, datasets_collection
from app.services.preprocessing_service import run_preprocessing
from app.services.feature_engineering_service import run_feature_engineering
from app.services.model_screening_service import run_model_screening
from app.services.model_hpo_service import run_model_hpo
from app.services.model_arbiter_service import run_model_arbiter
from app.services.final_model_service import run_final_training, run_final_evaluation

logger = logging.getLogger(__name__)

_EXECUTOR = ThreadPoolExecutor(max_workers=3, thread_name_prefix="automl-run")


def _now():
    return datetime.now(timezone.utc)


def _safe(value: Any):
    return json.loads(json.dumps(value, default=str))


def _update(run_id: str, **fields):
    fields["updated_at"] = _now()
    automl_runs_collection.update_one({"run_id": run_id}, {"$set": _safe(fields)})


def _stage(run_id: str, stage: str, status: str, output_id: str | None = None, **extra):
    """Persist the state of one pipeline stage.

    ``run_id`` identifies the parent AutoML run.  ``output_id`` is the
    identifier produced by the module represented by this stage.  Keeping
    these as separate arguments prevents the stage-output ID from colliding
    with the parent run ID.
    """
    payload = {"status": status, **extra}
    if output_id is not None:
        payload["run_id"] = output_id
    if status == "running":
        payload["started_at"] = _now()
    if status in {"completed", "failed", "skipped"}:
        payload["completed_at"] = _now()

    # MongoDB treats dots in field paths as nesting operators. The stage name
    # "M6.5" therefore cannot safely be updated with {"$set": {
    # "stages.M6.5": ...}} because MongoDB interprets that as stages.M6["5"].
    # Read/merge/write the stages object instead so the literal stage key is
    # preserved as "M6.5". Runs execute their stages sequentially, so this
    # merge is safe for the per-run worker.
    current = automl_runs_collection.find_one({"run_id": run_id}, {"_id": 0, "stages": 1}) or {}
    stages = dict(current.get("stages") or {})
    stages[stage] = _safe(payload)
    automl_runs_collection.update_one(
        {"run_id": run_id},
        {"$set": {"stages": stages, "current_stage": stage, "updated_at": _now()}},
    )


def _execute(run_id: str, dataset_id: str, mode: str, options: dict[str, Any]):
    try:
        _update(run_id, status="running", progress=1, current_stage="M3", message="Starting preprocessing")

        _stage(run_id, "M3", "running")
        pre = run_preprocessing(dataset_id, mode, 1, options.get("preprocessing_overrides") or {})
        _stage(run_id, "M3", "completed", output_id=pre.get("run_id"))
        _update(run_id, progress=15, current_stage="M4", message="Preprocessing completed")

        _stage(run_id, "M4", "running")
        fe = run_feature_engineering(
            dataset_id,
            mode=mode,
            preprocessing_run_id=pre.get("run_id"),
            overrides=options.get("feature_engineering_overrides") or {},
        )
        _stage(run_id, "M4", "completed", output_id=fe.get("run_id"))
        _update(run_id, progress=35, current_stage="M5", message="Feature engineering completed")

        _stage(run_id, "M5", "running")
        screening = run_model_screening(
            dataset_id,
            preprocessing_run_id=pre.get("run_id"),
            feature_engineering_run_id=fe.get("run_id"),
            algorithm_ids=options.get("algorithm_ids"),
            config=options.get("screening_config") or {},
        )
        _stage(run_id, "M5", "completed", output_id=screening.get("screening_id"))
        _update(run_id, progress=58, current_stage="M6", message="Model screening completed")

        _stage(run_id, "M6", "running")
        hpo_config = dict(options.get("hpo_config") or {})
        if options.get("guided_hpo") is not None:
            hpo_config["guided_hpo"] = options.get("guided_hpo") or {}
        if mode == "guided":
            hpo_config["guided_mode"] = bool(options.get("guided_model_control", False))
        hpo = run_model_hpo(
            dataset_id,
            screening_id=screening.get("screening_id"),
            config=hpo_config,
        )
        _stage(run_id, "M6", "completed", output_id=hpo.get("hpo_id"))
        _update(run_id, progress=82, current_stage="M6.5", message="Hyperparameter optimization completed")

        _stage(run_id, "M6.5", "running")
        selection = run_model_arbiter(
            dataset_id,
            hpo_id=hpo.get("hpo_id"),
            config=options.get("arbiter_config") or {},
        )
        _stage(run_id, "M6.5", "completed", output_id=selection.get("selection_id"))
        # Persist the exact upstream output IDs before M7/M8 consume them.
        outputs = {
            "preprocessing_run_id": pre.get("run_id"),
            "feature_engineering_run_id": fe.get("run_id"),
            "screening_id": screening.get("screening_id"),
            "hpo_id": hpo.get("hpo_id"),
            "selection_id": selection.get("selection_id"),
        }
        _update(run_id, progress=86, current_stage="M7", message="Final candidate selected; training final model", outputs=outputs)

        _stage(run_id, "M7", "running")
        m7 = run_final_training(run_id)
        _stage(run_id, "M7", "completed", output_id=m7.get("m7_id"))
        outputs["m7_id"] = m7.get("m7_id")
        _update(run_id, progress=93, current_stage="M8", message="Final model trained; evaluating held-out test set", outputs=outputs)

        _stage(run_id, "M8", "running")
        m8 = run_final_evaluation(run_id)
        _stage(run_id, "M8", "completed", output_id=m8.get("m8_id"))
        outputs["m8_id"] = m8.get("m8_id")

        # Add the final M6.5 decision back to M4/M5 as presentation metadata
        # before the run is marked complete so readers never see it half-written.
        try:
            _attach_final_information(dataset_id, fe, screening, hpo, selection, m7)
        except Exception:  # presentation metadata must never fail a finished run
            pass

        _update(
            run_id,
            status="completed",
            progress=100,
            current_stage="M8",
            message="Pipeline completed through final evaluation",
            outputs=outputs,
            completed_at=_now(),
        )

    except Exception as exc:
        current = automl_runs_collection.find_one({"run_id": run_id}, {"_id": 0}) or {}
        current_stage = current.get("current_stage") or "unknown"
        # Background workers do not propagate exceptions to the API request.
        # Log the traceback so unexpected failures are diagnosable locally.
        logger.exception("AutoML run %s failed in stage %s", run_id, current_stage)
        diagnostic = f"{type(exc).__name__}: {exc}"
        _stage(run_id, current_stage, "failed", error=diagnostic)
        _update(run_id, status="failed", message=str(exc), error=diagnostic,
                error_type=type(exc).__name__, failed_stage=current_stage,
                failed_at=_now())


def _attach_final_information(dataset_id: str, fe, screening, hpo, selection, m7=None):
    """Write user-facing final summaries without changing ML evidence."""
    from app.database.mongodb import (
        feature_engineering_runs_collection,
        model_screening_runs_collection,
    )

    selected = (selection or {}).get("selected") or {}
    selected_set_id = selected.get("feature_set_id")
    selected_algorithm = selected.get("algorithm_id")

    # M4 owns the human-readable feature sets (set_id / name / features). M5
    # holds translated recipes (feature_set_id / columns) for the encoded matrix.
    m4_sets = ((fe or {}).get("report") or {}).get("feature_sets") or []
    m4_set = next((x for x in m4_sets if str(x.get("set_id")) == str(selected_set_id)), None)
    recipe = next(
        (x for x in (screening.get("feature_sets") or []) if str(x.get("feature_set_id")) == str(selected_set_id)),
        None,
    )
    feature_set = {
        "name": (m4_set or {}).get("name"),
        "features": list((m4_set or {}).get("features") or (recipe or {}).get("m4_source_features") or []),
    }
    # M7 has the authoritative fitted feature list. For fold-local selectors,
    # the M4 feature-set input list is only an upper bound and must not be
    # presented as the final selected feature list.
    model_features = list((m7 or {}).get("feature_names") or [])
    final_features = model_features or list(feature_set["features"])
    selection_recipe = next(
        (x for x in (screening.get("feature_sets") or []) if str(x.get("feature_set_id")) == str(selected_set_id)),
        {},
    )
    is_fold_selector = selection_recipe.get("selector") == "compact"

    feature_engineering_runs_collection.update_one(
        {"dataset_id": dataset_id, "run_id": fe.get("run_id")},
        {"$set": {"report.final_selection": {
            "set_id": selected_set_id,
            "set_name": (feature_set or {}).get("name"),
            "encoded_columns": list((recipe or {}).get("columns") or []),
            "features": final_features,
            "selected_model_features": model_features,
            "selection_method": (
                "Fold-local supervised feature selector fitted on the final training partition; the candidate was selected by M6.5 from M5/M6 CV evidence"
                if is_fold_selector else
                "Selected by M6.5 from M5/M6 CV evidence"
            ),
            "algorithm_id": selected_algorithm,
            "cv_score": selected.get("cv_score"),
            "explanation": "This candidate feature set was selected for the final model after model screening, hyperparameter optimization and M6.5 selection. The sealed test set was not used.",
        }}},
    )

    model_screening_runs_collection.update_one(
        {"dataset_id": dataset_id, "screening_id": screening.get("screening_id")},
        {"$set": {"final_model": {
            "algorithm_id": selected_algorithm,
            "feature_set_id": selected_set_id,
            "cv_score": selected.get("cv_score"),
            "primary_metric": selected.get("primary_metric"),
            "hyperparameters": selected.get("hyperparameters") or {},
            "selection_id": selection.get("selection_id"),
            "explanation": "Final model after M5 screening, M6 optimization and M6.5 selection.",
        }}},
    )


def start_run(dataset_id: str, mode="automatic", options=None, parent_run_id=None):
    # The create endpoint carries dataset_id in its body, so path middleware
    # cannot enforce dataset ownership for this request.
    dataset = datasets_collection.find_one({"dataset_id": dataset_id}, {"_id": 0, "owner": 1})
    if not dataset or (dataset.get("owner") is not None and dataset["owner"] != current_owner.get()):
        raise ValueError("DATASET_NOT_FOUND: Dataset not found.")
    options = options or {}
    if mode == "guided":
        if not parent_run_id:
            raise ValueError("GUIDED_PARENT_RUN_REQUIRED: Guided runs must reference a completed automatic run.")
        parent = automl_runs_collection.find_one({"run_id": parent_run_id}, {"_id": 0})
        if not parent or parent.get("dataset_id") != dataset_id or parent.get("mode") != "automatic" or parent.get("status") != "completed" or (parent.get("owner") is not None and parent["owner"] != current_owner.get()):
            raise ValueError("GUIDED_PARENT_RUN_INVALID: Guided run must reference a completed automatic run for the same dataset.")
    run_id = f"RUN-{_now().strftime('%Y%m%d%H%M%S')}-{uuid.uuid4().hex[:8].upper()}"
    stages = {
        s: {"status": "pending"} for s in ["M3", "M4", "M5", "M6", "M6.5", "M7", "M8"]
    }
    doc = {
        "run_id": run_id,
        "dataset_id": dataset_id,
        "mode": mode,
        "parent_run_id": parent_run_id,
        "status": "queued",
        "configuration": options if mode == "guided" else {"mode": "automatic"},
        "progress": 0,
        "current_stage": "M3",
        "message": "Queued for background execution",
        "stages": stages,
        "outputs": {},
        "created_at": _now(),
        "updated_at": _now(),
        "owner": current_owner.get(),
    }
    automl_runs_collection.insert_one(_safe(doc))
    _EXECUTOR.submit(_execute, run_id, dataset_id, mode, options)
    return _safe(doc)


def start_guided_run(base_run_id: str, config: dict[str, Any]):
    base = automl_runs_collection.find_one({"run_id": base_run_id}, {"_id": 0})
    if not base:
        raise ValueError("GUIDED_BASE_RUN_NOT_FOUND: Automatic run was not found.")
    if base.get("mode") != "automatic" or base.get("status") != "completed":
        raise ValueError("GUIDED_BASE_RUN_INVALID: Guided mode requires a completed automatic run.")
    dataset_id = base["dataset_id"]
    fe_config = dict(config.get("feature_engineering", {}) or {})
    # Preserve the automatic M6.5 feature-set choice when Guided Mode does not
    # explicitly choose a different feature set. This is the "Keep Automatic"
    # behavior required by the UI contract.
    if fe_config.get("selected_features") is None and fe_config.get("automatic_final_features") is None:
        base_outputs = base.get("outputs") or {}
        from app.database.mongodb import feature_engineering_runs_collection, model_selection_runs_collection
        fe_base = feature_engineering_runs_collection.find_one({"dataset_id": dataset_id, "run_id": base_outputs.get("feature_engineering_run_id")}, {"_id": 0}) or {}
        sel_base = model_selection_runs_collection.find_one({"dataset_id": dataset_id, "selection_id": base_outputs.get("selection_id")}, {"_id": 0}) or {}
        selected_base = (sel_base.get("selected") or {}).get("feature_set_id")
        base_sets = ((fe_base.get("report") or {}).get("feature_sets") or [])
        automatic_set = next((fs for fs in base_sets if str(fs.get("set_id")) == str(selected_base)), None)
        if automatic_set is not None:
            fe_config["automatic_feature_set"] = automatic_set
            fe_config["automatic_final_features"] = automatic_set.get("features", [])
            fe_config["automatic_final_feature_set_id"] = selected_base

    model_cfg = config.get("model_selection") or {}
    hpo_cfg = config.get("hyperparameter_optimization") or {}
    selected_algorithms = model_cfg.get("algorithms")
    hpo_algorithms = hpo_cfg.get("algorithms") or {}
    # A Guided run remains Automatic downstream unless the user explicitly
    # changes model selection/HPO. This is critical for a preprocessing-only
    # Guided edit: it must not silently widen M5/M6 into a different policy.
    explicit_model_control = selected_algorithms is not None or bool(hpo_algorithms)
    effective_algorithms = selected_algorithms
    if effective_algorithms is None and hpo_algorithms:
        effective_algorithms = list(hpo_algorithms.keys())

    arbiter_overrides = dict(model_cfg.get("arbiter", {}) or {})
    if explicit_model_control and "require_baseline_improvement" not in arbiter_overrides:
        arbiter_overrides["require_baseline_improvement"] = False

    options = {
        "preprocessing_overrides": config.get("preprocessing", {}),
        "feature_engineering_overrides": fe_config,
        "algorithm_ids": effective_algorithms,
        "screening_config": {
            "feature_set_id": (config.get("feature_engineering") or {}).get("feature_set_id"),
            "scaling_profile": (config.get("preprocessing") or {}).get("scaling_profile"),
            "guided_mode": explicit_model_control,
        },
        "guided_hpo": hpo_algorithms,
        "guided_model_control": explicit_model_control,
        "arbiter_config": arbiter_overrides,
    }
    return start_run(dataset_id, mode="guided", options=options, parent_run_id=base_run_id)


def get_run_comparison(run_id: str):
    run = get_run(run_id)
    if not run:
        raise ValueError("RUN_NOT_FOUND: Run not found.")
    base_id = run.get("parent_run_id") or run_id
    base = get_run(base_id)
    if not base:
        raise ValueError("GUIDED_BASE_RUN_NOT_FOUND: Base automatic run not found.")

    def outputs(doc):
        return doc.get("outputs") or {}

    base_out = outputs(base)
    run_out = outputs(run)
    return _safe({
        "base_run_id": base_id,
        "comparison_run_id": run_id,
        "automatic": {
            "run_id": base_id,
            "outputs": base_out,
        },
        "guided": {
            "run_id": run_id,
            "outputs": run_out,
            "configuration": run.get("configuration") or {},
        },
        "status": run.get("status"),
        "message": "Detailed stage-level score comparison is available once the guided run completes; the automatic run remains unchanged.",
    })


def get_run(run_id: str):
    return automl_runs_collection.find_one({"run_id": run_id}, {"_id": 0})


def list_runs(dataset_id: str | None = None, limit: int = 30):
    owner = current_owner.get()
    q = {"dataset_id": dataset_id} if dataset_id else {}
    q["$or"] = ([{"owner": owner}] if owner else []) + [{"owner": {"$exists": False}}, {"owner": None}]
    return list(automl_runs_collection.find(q, {"_id": 0}).sort("created_at", -1).limit(limit))
