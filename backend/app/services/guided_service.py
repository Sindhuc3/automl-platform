from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any, Mapping

from app.database.mongodb import (
    automl_runs_collection,
    preprocessing_runs_collection,
    feature_engineering_runs_collection,
    model_screening_runs_collection,
    model_hpo_runs_collection,
    model_selection_runs_collection,
)
from app.model_selection.algorithm_registry import list_algorithms, get_algorithm


def _now():
    return datetime.now(timezone.utc)


def _safe(value: Any):
    return json.loads(json.dumps(value, default=str))


def _find_base_run(base_run_id: str) -> dict[str, Any]:
    run = automl_runs_collection.find_one({"run_id": base_run_id}, {"_id": 0})
    if not run:
        raise ValueError("GUIDED_BASE_RUN_NOT_FOUND: Automatic run was not found.")
    if run.get("mode") != "automatic":
        raise ValueError("GUIDED_BASE_RUN_INVALID: Guided mode must start from an automatic run.")
    if run.get("status") != "completed":
        raise ValueError("GUIDED_BASE_RUN_NOT_COMPLETE: Complete the automatic run before customizing it.")
    return run


def _latest_stage(collection, dataset_id: str, run_id: str | None, key: str):
    if not run_id:
        return None
    return collection.find_one({"dataset_id": dataset_id, key: run_id}, {"_id": 0})


def get_guided_config(base_run_id: str) -> dict[str, Any]:
    """Return an editable snapshot of the completed automatic run.

    The response deliberately contains the automatic configuration as the baseline;
    Guided Mode sends only overrides back to the execution layer.
    """
    base = _find_base_run(base_run_id)
    dataset_id = base["dataset_id"]
    outputs = base.get("outputs") or {}

    pre = _latest_stage(preprocessing_runs_collection, dataset_id, outputs.get("preprocessing_run_id"), "run_id")
    fe = _latest_stage(feature_engineering_runs_collection, dataset_id, outputs.get("feature_engineering_run_id"), "run_id")
    screening = _latest_stage(model_screening_runs_collection, dataset_id, outputs.get("screening_id"), "screening_id")
    hpo = _latest_stage(model_hpo_runs_collection, dataset_id, outputs.get("hpo_id"), "hpo_id")
    selection = _latest_stage(model_selection_runs_collection, dataset_id, outputs.get("selection_id"), "selection_id")

    pre_report = (pre or {}).get("report") or {}
    column_decisions = pre_report.get("column_decisions") or []
    preprocessing_columns = []
    for d in column_decisions:
        if d.get("category") == "target":
            continue
        semantic_role = str(d.get("semantic_role") or "").lower()
        reason_code = str(d.get("reason_code") or "").lower()
        protected = semantic_role in {"identifier", "identifier_like", "contact", "target"} or any(
            token in reason_code for token in ("identifier", "id_like", "contact", "target_protected")
        )
        preprocessing_columns.append({
            "column": d.get("column"),
            "data_type": d.get("data_type"),
            "action": d.get("action"),
            "semantic_role": d.get("semantic_role"),
            "reason_code": d.get("reason_code"),
            "observed": d.get("observed") or {},
            "automatic": {
                "missing": d.get("missing_plan"),
                "encoding": d.get("encoding"),
                "encoding_plan": d.get("encoding_plan"),
                "outlier": (pre_report.get("outliers") or {}).get(d.get("column")),
            },
            "editable": d.get("action") in {"use", "exclude"},
            "can_include": not protected,
            "can_exclude": d.get("category") != "target",
            "reason": d.get("reason_code") or d.get("explanation"),
        })

    fe_report = (fe or {}).get("report") or {}
    feature_sets = fe_report.get("feature_sets") or []
    available_features = []
    for item in fe_report.get("feature_explanations") or []:
        available_features.append(item)
    if not available_features:
        available_features = [
            {"feature": x, "decision": "AVAILABLE"}
            for x in (feature_sets[0].get("features") if feature_sets else [])
        ]

    task = str((pre or {}).get("inputs", {}).get("problem_type") or "").lower()
    algorithms = []
    for spec in list_algorithms(task) if task in {"classification", "regression"} else []:
        algorithms.append(spec.to_dict())

    final_selected = (selection or {}).get("selected") or {}
    return _safe({
        "base_run_id": base_run_id,
        "dataset_id": dataset_id,
        "mode": "guided",
        "automatic_baseline": {
            "run_id": base_run_id,
            "outputs": outputs,
            "preprocessing": {
                "run_id": (pre or {}).get("run_id"),
                "columns": preprocessing_columns,
                "summary": pre_report.get("summary", {}),
            },
            "feature_engineering": {
                "run_id": (fe or {}).get("run_id"),
                "feature_sets": feature_sets,
                "feature_explanations": fe_report.get("feature_explanations", []),
                "automatic_final_feature_set_id": final_selected.get("feature_set_id"),
                "automatic_final_features": next((fs.get("features", []) for fs in feature_sets if str(fs.get("set_id")) == str(final_selected.get("feature_set_id"))), []),
            },
            "model_selection": {
                "screening_id": (screening or {}).get("screening_id"),
                "task": task,
                "algorithms": algorithms,
                "candidates": (screening or {}).get("candidates", []),
                "eligible_algorithms": sorted({
                    str(candidate.get("algorithm_id"))
                    for candidate in (screening or {}).get("candidates", [])
                    if str(candidate.get("candidate_id")) in set((screening or {}).get("eligible_for_hpo") or [])
                    and candidate.get("algorithm_id")
                }),
                "final_model": (screening or {}).get("final_model"),
            },
            "hpo": {
                "hpo_id": (hpo or {}).get("hpo_id"),
                "candidates": (hpo or {}).get("candidates", []),
                "search_spaces": {
                    c.get("algorithm_id"): next((a.get("tunable_parameters") for a in algorithms if a.get("algorithm_id") == c.get("algorithm_id")), {})
                    for c in (hpo or {}).get("candidates", [])
                },
            },
            "final_selection": final_selected,
        },
        "editable_sections": [
            "preprocessing",
            "feature_engineering",
            "model_selection",
            "hyperparameter_optimization",
        ],
        "notes": [
            "Keep Automatic means the corresponding override is omitted.",
            "Guided runs never modify the source dataset or the automatic run.",
            "The sealed test partition is not exposed to configuration decisions.",
        ],
    })


def validate_guided_config(base_run_id: str, config: Mapping[str, Any]) -> dict[str, Any]:
    """Validate the public Guided configuration before starting execution."""
    base = _find_base_run(base_run_id)
    dataset_id = base["dataset_id"]
    outputs = base.get("outputs") or {}
    pre = _latest_stage(preprocessing_runs_collection, dataset_id, outputs.get("preprocessing_run_id"), "run_id")
    if not pre:
        raise ValueError("GUIDED_PREPROCESSING_BASE_MISSING")
    task = str((pre.get("inputs") or {}).get("problem_type") or "").lower()
    fe = _latest_stage(feature_engineering_runs_collection, dataset_id, outputs.get("feature_engineering_run_id"), "run_id")

    preprocessing = config.get("preprocessing") or {}
    scaling_profile = preprocessing.get("scaling_profile")
    if scaling_profile is not None and scaling_profile not in {"plain", "scaled"}:
        raise ValueError(f"GUIDED_INVALID_SCALING_PROFILE: {scaling_profile}")
    split = preprocessing.get("split")
    if split is not None:
        if not isinstance(split, Mapping):
            raise ValueError("GUIDED_INVALID_SPLIT: split must be an object.")
        try:
            test_size = float(split.get("test_size", 0.2))
        except (TypeError, ValueError):
            raise ValueError("GUIDED_INVALID_SPLIT: test_size must be a number.")
        if not 0.10 <= test_size <= 0.40:
            raise ValueError("GUIDED_INVALID_SPLIT: The held-out test share must be between 10% and 40%.")
    columns = preprocessing.get("columns") or {}
    if not isinstance(columns, Mapping):
        raise ValueError("GUIDED_INVALID_PREPROCESSING: columns must be an object.")
    valid_columns = {d.get("column"): d for d in ((pre.get("report") or {}).get("column_decisions") or [])}
    for col, override in columns.items():
        if col not in valid_columns or valid_columns[col].get("category") == "target":
            raise ValueError(f"GUIDED_UNKNOWN_COLUMN: {col}")
        if not isinstance(override, Mapping):
            raise ValueError(f"GUIDED_INVALID_COLUMN_OVERRIDE: {col}")
        allowed = {"imputation", "encoding", "categories", "outlier", "action"}
        unknown = set(override) - allowed
        if unknown:
            raise ValueError(f"GUIDED_UNKNOWN_PREPROCESSING_OPTIONS: {sorted(unknown)}")
        action = override.get("action")
        if action is not None and action not in {"include", "exclude"}:
            raise ValueError(f"GUIDED_INVALID_ACTION: {action}")
        if action == "include":
            decision = valid_columns[col]
            role = str(decision.get("semantic_role") or "").lower()
            reason_code = str(decision.get("reason_code") or "").lower()
            if role in {"identifier", "identifier_like", "contact", "target"} or any(token in reason_code for token in ("identifier", "id_like", "contact", "target_protected")):
                raise ValueError(f"GUIDED_PROTECTED_COLUMN: '{col}' cannot be included directly in V1 Guided Mode.")
        data_type = str(valid_columns[col].get("data_type") or "")
        imputation = override.get("imputation")
        if imputation is not None:
            allowed_imputation = {"mean", "median"} if data_type == "numeric" else {"most_frequent"} if data_type == "boolean" else {"most_frequent", "constant:__MISSING__"}
            if imputation not in allowed_imputation:
                raise ValueError(f"GUIDED_INVALID_IMPUTATION: '{imputation}' is not supported for '{col}'.")
        outlier = override.get("outlier")
        if outlier is not None and outlier not in {"automatic", "iqr_cap", "none"}:
            raise ValueError(f"GUIDED_INVALID_OUTLIER: {outlier}")
        if outlier is not None and data_type != "numeric":
            raise ValueError(f"GUIDED_OUTLIER_NUMERIC_ONLY: '{col}' is not numeric.")
        encoding = override.get("encoding")
        if encoding is not None and encoding not in {"one_hot", "ordinal", "frequency", "boolean"}:
            raise ValueError(f"GUIDED_INVALID_ENCODING: {encoding}")
        if encoding is not None and data_type == "numeric":
            raise ValueError(f"GUIDED_ENCODING_CATEGORICAL_ONLY: '{col}' is numeric.")
        if encoding is not None and data_type == "boolean" and encoding != "boolean":
            raise ValueError(f"GUIDED_BOOLEAN_ENCODING_ONLY: '{col}' must use boolean encoding.")
        if encoding == "boolean" and data_type != "boolean":
            raise ValueError(f"GUIDED_BOOLEAN_ENCODING_ONLY: '{col}' is not boolean.")

    model_selection = config.get("model_selection") or {}
    algorithms = model_selection.get("algorithms")
    if algorithms is not None:
        valid = {s.algorithm_id for s in list_algorithms(task)}
        invalid = [a for a in algorithms if a not in valid]
        if invalid:
            raise ValueError(f"GUIDED_UNKNOWN_ALGORITHM: {invalid}")
        if not algorithms:
            raise ValueError("GUIDED_NO_ALGORITHMS: Select at least one supported algorithm.")

    feature_engineering = config.get("feature_engineering") or {}
    new_features = feature_engineering.get("new_features") or []
    if not isinstance(new_features, list):
        raise ValueError("GUIDED_INVALID_NEW_FEATURES: new_features must be a list.")
    available_feature_names = {
        str(feature)
        for feature_set in (((fe or {}).get("report") or {}).get("feature_sets") or [])
        for feature in (feature_set.get("features") or [])
    }
    selected_features = feature_engineering.get("selected_features")
    if selected_features is not None:
        if not isinstance(selected_features, list) or not selected_features:
            raise ValueError("GUIDED_NO_FEATURES: selected_features must be a non-empty list when supplied.")
        invalid_features = [name for name in selected_features if not isinstance(name, str) or (name not in available_feature_names and name not in {str(item.get("name") or "") for item in new_features if isinstance(item, Mapping)})]
        if invalid_features:
            raise ValueError(f"GUIDED_UNKNOWN_FEATURES: {invalid_features}")
    excluded_features = feature_engineering.get("excluded_features") or []
    if not isinstance(excluded_features, list):
        raise ValueError("GUIDED_INVALID_EXCLUDED_FEATURES: excluded_features must be a list.")
    invalid_excluded = [name for name in excluded_features if name not in available_feature_names]
    if invalid_excluded:
        raise ValueError(f"GUIDED_UNKNOWN_EXCLUDED_FEATURES: {invalid_excluded}")
    allowed_ops = {"add", "subtract", "multiply", "divide", "ratio", "difference", "product"}
    for item in new_features:
        if not isinstance(item, Mapping):
            raise ValueError("GUIDED_INVALID_NEW_FEATURE: each feature definition must be an object.")
        if item.get("operation") not in allowed_ops:
            raise ValueError(f"GUIDED_INVALID_FEATURE_OPERATION: {item.get('operation')}")
        parents = item.get("features") or item.get("parents") or []
        if len(parents) != 2:
            raise ValueError("GUIDED_FEATURE_COMBINATION_REQUIRES_TWO: numeric feature creation currently requires exactly two parent features.")
        if len(set(parents)) != 2:
            raise ValueError("GUIDED_FEATURE_PARENTS_MUST_DIFFER: choose two different numeric columns.")
        for parent in parents:
            parent_decision = valid_columns.get(parent)
            if not parent_decision or parent_decision.get("category") == "target" or parent_decision.get("data_type") not in {"numeric", "numeric_categorical"}:
                raise ValueError(f"GUIDED_NUMERIC_PARENT_REQUIRED: '{parent}' is not a supported numeric source column.")

    hpo = config.get("hyperparameter_optimization") or {}
    if not isinstance(hpo, Mapping):
        raise ValueError("GUIDED_INVALID_HPO: hyperparameter_optimization must be an object.")
    hpo_algorithms = hpo.get("algorithms") or {}
    if not isinstance(hpo_algorithms, Mapping):
        raise ValueError("GUIDED_INVALID_HPO: algorithms must be an object.")
    selected_algorithms = set(algorithms or [s.algorithm_id for s in list_algorithms(task)])
    unknown_hpo = [a for a in hpo_algorithms if a not in selected_algorithms]
    if unknown_hpo:
        raise ValueError(f"GUIDED_HPO_ALGORITHM_NOT_SELECTED: {unknown_hpo}")
    for algorithm_id, algorithm_cfg in hpo_algorithms.items():
        if not isinstance(algorithm_cfg, Mapping):
            raise ValueError(f"GUIDED_INVALID_HPO_ALGORITHM_CONFIG: {algorithm_id}")
        spec = get_algorithm(str(algorithm_id), task)
        if spec is None:
            raise ValueError(f"GUIDED_UNKNOWN_ALGORITHM: {algorithm_id}")
        supported_params = set(spec.default_parameters or {}) | set(spec.tunable_parameters or {})
        for section in ("fixed", "search_space"):
            values = algorithm_cfg.get(section) or {}
            if not isinstance(values, Mapping):
                raise ValueError(f"GUIDED_INVALID_HPO_{section.upper()}: {algorithm_id}")
            unknown_params = [p for p in values if p not in supported_params]
            if unknown_params:
                raise ValueError(f"GUIDED_UNKNOWN_HYPERPARAMETER: {algorithm_id}: {unknown_params}")
            if section == "search_space":
                empty = [p for p, vals in values.items() if not isinstance(vals, list) or not vals]
                if empty:
                    raise ValueError(f"GUIDED_EMPTY_SEARCH_SPACE: {algorithm_id}: {empty}")

    return {"dataset_id": dataset_id, "task": task, "base_run": base}
