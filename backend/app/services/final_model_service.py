from __future__ import annotations

import json
import math
import pickle
import uuid
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.preprocessing import StandardScaler
import joblib

from app.config import STORAGE_DIR
from app.database.mongodb import (
    datasets_collection, preprocessing_runs_collection,
    feature_engineering_runs_collection, model_screening_runs_collection,
    model_hpo_runs_collection, model_selection_runs_collection,
    automl_runs_collection, final_model_runs_collection,
    model_evaluation_runs_collection,
)
from app.model_selection.algorithm_registry import get_algorithm
from app.model_selection.model_factory import build_estimator
from app.model_selection.cv.fold_runner import _prepare_feature_set
from app.model_selection.cv.metrics import calculate_metrics


def _now():
    return datetime.now(timezone.utc)


def _safe(value):
    return json.loads(json.dumps(value, default=str))


def _find_exact(collection, key, value, label):
    doc = collection.find_one({key: value}, {"_id": 0})
    if not doc:
        raise ValueError(f"{label}_NOT_FOUND: The run-specific {label.lower()} record was not found.")
    return doc


def _load_frame(path, label):
    path = Path(path or "")
    if not path.exists():
        raise ValueError(f"M7_ARTIFACT_MISSING: Required {label} artifact is missing.")
    return pd.read_csv(path)


def _selected_profile(screening, hpo_candidate):
    candidate_id = str((hpo_candidate or {}).get("m5_candidate_id") or "")
    algorithm = str((hpo_candidate or {}).get("algorithm_id") or "")
    feature_set = str((hpo_candidate or {}).get("feature_set_id") or "")
    for profile, output in (screening.get("profile_outputs") or {}).items():
        for candidate in output.get("candidates", []):
            if candidate_id and str(candidate.get("candidate_id")) == candidate_id:
                return profile
            if (str(candidate.get("algorithm_id")) == algorithm
                    and str(candidate.get("feature_set_id")) == feature_set):
                return profile
    spec = get_algorithm(algorithm, (hpo_candidate or {}).get("task"))
    return "scaled" if spec and spec.scaling_profile == "standard" else "plain"


def _engineered_test_features(dataset, pre, fe, raw_test):
    """Recreate row-wise M4 engineered features using training-derived fill values."""
    report = fe.get("report") or {}
    records = (report.get("engineering") or {}).get("created") or []
    if not records:
        return pd.DataFrame(index=raw_test.index)
    pre_report = pre.get("report") or {}
    split_path = Path((pre.get("artifact_paths") or {}).get("split_row_ids", ""))
    split = json.loads(split_path.read_text(encoding="utf-8")) if split_path.exists() else {}
    train_ids = split.get("train", [])
    source_path = Path(dataset.get("validated_storage_path", ""))
    raw_all = pd.read_csv(source_path)
    raw_train = raw_all.loc[raw_all.index.isin(train_ids)].copy()
    generated = pd.DataFrame(index=raw_test.index)
    working = raw_test.copy()
    for item in records:
        name = item.get("name")
        transform = item.get("transform") or item.get("operation")
        parents = item.get("parents") or []
        try:
            if transform == "row_missing_count":
                cols = [c for c in parents if c in raw_test.columns]
                values = raw_test[cols].isna().sum(axis=1) if cols else pd.Series(0, index=raw_test.index)
            elif transform and transform.startswith("datetime_") and parents:
                col = parents[0]
                dt = pd.to_datetime(raw_test[col], errors="coerce", format="mixed")
                part = transform.replace("datetime_", "")
                if part == "year": values = dt.dt.year
                elif part == "month": values = dt.dt.month
                elif part == "day": values = dt.dt.day
                elif part == "dayofweek": values = dt.dt.dayofweek
                elif part == "is_month_end": values = dt.dt.is_month_end.astype("Int64")
                elif part == "is_month_start": values = dt.dt.is_month_start.astype("Int64")
                else: continue
            elif transform == "quantity_times_price" and len(parents) >= 2:
                a, b = parents[:2]
                def safe_num(col):
                    train = pd.to_numeric(raw_train[col], errors="coerce") if col in raw_train else pd.Series(dtype=float)
                    median = float(train.median()) if train.notna().any() else 0.0
                    return pd.to_numeric(raw_test[col], errors="coerce").fillna(median)
                values = safe_num(a) * safe_num(b)
            elif transform == "safe_ratio" and len(parents) >= 2:
                a, b = parents[:2]
                def safe_num(col):
                    train = pd.to_numeric(raw_train[col], errors="coerce") if col in raw_train else pd.Series(dtype=float)
                    median = float(train.median()) if train.notna().any() else 0.0
                    return pd.to_numeric(raw_test[col], errors="coerce").fillna(median)
                denom = safe_num(b).replace(0, np.nan)
                values = safe_num(a) / denom
            elif transform in {"add", "subtract", "difference", "multiply", "product", "divide", "ratio"} and len(parents) == 2:
                a = pd.to_numeric(working[parents[0]], errors="coerce")
                b = pd.to_numeric(working[parents[1]], errors="coerce")
                if transform == "add": values = a + b
                elif transform in {"subtract", "difference"}: values = a - b
                elif transform in {"multiply", "product"}: values = a * b
                else: values = a / b.replace(0, np.nan)
            else:
                continue
            generated[name] = pd.Series(values, index=raw_test.index).replace([np.inf, -np.inf], np.nan)
            working[name] = generated[name]
        except Exception:
            # Keep the schema stable if a derived feature cannot be recreated.
            generated[name] = np.nan
    return generated


def _load_engineered_aligned(fe, pre, partition="train"):
    """Load M4 generated feature values aligned to M3 row order by original row ID."""
    paths = fe.get("artifact_paths") or {}
    engineered_path = paths.get("engineered_training_features")
    row_ids_path = paths.get("engineered_training_row_ids")
    split_path = (pre.get("artifact_paths") or {}).get("split_row_ids")
    if not engineered_path or not row_ids_path or not split_path:
        raise ValueError("M7_ROW_IDS_MISSING: M3/M4 row-ID artifacts are required for safe feature alignment.")
    engineered = _load_frame(engineered_path, "M4 engineered training")
    fe_ids = json.loads(Path(row_ids_path).read_text(encoding="utf-8"))
    split = json.loads(Path(split_path).read_text(encoding="utf-8"))
    wanted = split.get(partition, [])
    if len(fe_ids) != len(engineered):
        raise ValueError("M7_ENGINEERED_ROW_IDS_MISMATCH: M4 row-ID count differs from feature artifact.")
    positions = {str(row_id): i for i, row_id in enumerate(fe_ids)}
    missing = [row_id for row_id in wanted if str(row_id) not in positions]
    if missing:
        raise ValueError(f"M7_ENGINEERED_ROW_IDS_MISSING: M4 artifact lacks {partition} row IDs: {missing[:5]}")
    return engineered.iloc[[positions[str(row_id)] for row_id in wanted]].reset_index(drop=True)


def _get_run_records(run):
    outputs = run.get("outputs") or {}
    pre = _find_exact(preprocessing_runs_collection, "run_id", outputs.get("preprocessing_run_id"), "M3")
    fe = _find_exact(feature_engineering_runs_collection, "run_id", outputs.get("feature_engineering_run_id"), "M4")
    screening = _find_exact(model_screening_runs_collection, "screening_id", outputs.get("screening_id"), "M5")
    hpo = _find_exact(model_hpo_runs_collection, "hpo_id", outputs.get("hpo_id"), "M6")
    selection = _find_exact(model_selection_runs_collection, "selection_id", outputs.get("selection_id"), "M6.5")
    return pre, fe, screening, hpo, selection


def _feature_recipe(screening, selected, profile):
    recipes = screening.get("feature_sets") or []
    wanted = str(selected.get("feature_set_id"))
    matches = [r for r in recipes if str(r.get("feature_set_id")) == wanted]
    if not matches:
        raise ValueError(f"M7_FEATURE_SET_NOT_FOUND: Selected feature set {wanted} is missing from M5 evidence.")
    # A scaled profile applies M3's scaled representation and may additionally
    # scale M4-generated numeric columns. M5 persists those columns on the recipe.
    tagged = [r for r in matches if r.get("profile") in {"plain", "scaled"}]
    if tagged:
        return next((r for r in tagged if r.get("profile") == profile), tagged[0])
    return next((r for r in matches if bool(r.get("scale_columns")) == (profile == "scaled")), matches[0])


def _fit_feature_recipe(X_train, X_test, y_train, recipe, task):
    if recipe.get("selector") == "compact":
        from app.model_selection.cv.feature_sets import CompactFeatureSelector
        selector = CompactFeatureSelector(
            task=task,
            correlation_threshold=float(recipe.get("correlation_threshold", 0.98)),
            n_shuffles=int(recipe.get("n_shuffles", 5)),
            null_quantile=float(recipe.get("null_quantile", 0.95)),
            min_features=int(recipe.get("min_features", 2)),
            max_features_ratio=float(recipe.get("max_features_ratio", 0.70)),
            random_state=int(recipe.get("random_state", 42)),
        )
        selector.fit(X_train, y_train)
        train_out = pd.DataFrame(selector.transform(X_train), index=X_train.index,
                                 columns=list(selector.selected_features_))
        test_out = pd.DataFrame(selector.transform(X_test), index=X_test.index, columns=train_out.columns)
        return train_out, test_out, {"kind": "compact_selector", "selector": selector,
                                     "selected_features": list(train_out.columns), "scaler": None}
    columns = list(recipe.get("columns") or [])
    missing = [c for c in columns if c not in X_train.columns or c not in X_test.columns]
    if missing:
        raise ValueError(f"M7_FEATURE_COLUMNS_MISSING: Selected feature recipe needs unavailable columns: {missing}")
    train_out = X_train.loc[:, columns].copy()
    test_out = X_test.loc[:, columns].copy()
    scale_columns = [c for c in recipe.get("scale_columns", []) if c in train_out.columns]
    scaler = None
    if scale_columns:
        scaler = StandardScaler()
        train_out[scale_columns] = train_out[scale_columns].astype(float)
        train_out.loc[:, scale_columns] = scaler.fit_transform(train_out[scale_columns])
        test_out[scale_columns] = test_out[scale_columns].astype(float)
        test_out.loc[:, scale_columns] = scaler.transform(test_out[scale_columns])
    return train_out, test_out, {
        "kind": "static_columns", "selected_features": columns,
        "scale_columns": scale_columns, "scaler": scaler,
    }


def _resolve_m7_feature_recipe(recipe, pre, profile, available_columns):
    """Resolve M5 source-feature recipes to the persisted M3 transformed columns.

    M5 recipes intentionally store ``source_columns`` because CV preprocessing
    is fitted fold-locally and can produce fold-specific encoded columns. M7
    receives the full-training M3 transform, so it must translate those source
    names through M3's feature mapping before fitting the final estimator.
    """
    recipe = dict(recipe or {})
    if recipe.get("selector") == "compact":
        # Compact selection is fitted on M7's training partition. Restrict its
        # input to the source columns selected by M4/M5, not every M3 column.
        source_columns = list(recipe.get("source_columns") or [])
        if source_columns:
            mapping = ((pre.get("report") or {}).get("feature_mapping") or {}).get(profile) or []
            mapped = []
            unresolved = []
            available = set(map(str, available_columns))
            for source in source_columns:
                if str(source) in available:
                    mapped.append(str(source))
                    continue
                matches = [str(item.get("feature_name")) for item in mapping
                           if str(item.get("source_column")) == str(source)
                           and str(item.get("feature_name")) in available]
                if matches:
                    mapped.extend(matches)
                else:
                    unresolved.append(str(source))
            if unresolved:
                raise ValueError(f"M7_FEATURE_RECIPE_TRANSLATION_FAILED: No transformed columns found for selected source features: {unresolved}")
            recipe["input_columns"] = list(dict.fromkeys(mapped))
        return recipe

    if recipe.get("columns") is not None:
        # Already materialized recipes are retained as-is.
        return recipe

    source_columns = list(recipe.get("source_columns") or [])
    if not source_columns:
        raise ValueError("M7_FEATURE_RECIPE_EMPTY: M5 selected feature recipe contains neither columns nor source_columns.")

    mapping = ((pre.get("report") or {}).get("feature_mapping") or {}).get(profile) or []
    available = set(map(str, available_columns))
    resolved = []
    unresolved = []
    for source in source_columns:
        source = str(source)
        if source in available:
            resolved.append(source)
            continue
        matches = [str(item.get("feature_name")) for item in mapping
                   if str(item.get("source_column")) == source
                   and str(item.get("feature_name")) in available]
        if matches:
            resolved.extend(matches)
        else:
            unresolved.append(source)
    if unresolved:
        raise ValueError(f"M7_FEATURE_RECIPE_TRANSLATION_FAILED: No transformed columns found for selected source features: {unresolved}")
    resolved = list(dict.fromkeys(resolved))
    if not resolved:
        raise ValueError("M7_FEATURE_RECIPE_EMPTY: Selected feature recipe resolved to zero model columns.")
    recipe["columns"] = resolved
    recipe["scale_columns"] = [str(c) for c in recipe.get("scale_columns", []) if str(c) in resolved]
    return recipe


def _fit_training_recipe(X_train, y_train, recipe, task):
    """Fit the selected M4 recipe on training rows only; do not load test data in M7."""
    if recipe.get("selector") == "compact":
        from app.model_selection.cv.feature_sets import CompactFeatureSelector
        selector = CompactFeatureSelector(
            task=task,
            correlation_threshold=float(recipe.get("correlation_threshold", 0.98)),
            n_shuffles=int(recipe.get("n_shuffles", 5)),
            null_quantile=float(recipe.get("null_quantile", 0.95)),
            min_features=int(recipe.get("min_features", 2)),
            max_features_ratio=float(recipe.get("max_features_ratio", 0.70)),
            random_state=int(recipe.get("random_state", 42)),
        )
        input_columns = list(recipe.get("input_columns") or X_train.columns)
        missing = [c for c in input_columns if c not in X_train.columns]
        if missing:
            raise ValueError(f"M7_FEATURE_COLUMNS_MISSING: Compact selector input columns are unavailable: {missing}")
        selector.fit(X_train.loc[:, input_columns], y_train)
        names = list(selector.selected_features_)
        train_out = pd.DataFrame(selector.transform(X_train.loc[:, input_columns]), index=X_train.index, columns=names)
        return train_out, {"kind": "compact_selector", "selector": selector,
                           "selected_features": names, "scaler": None, "scale_columns": []}
    columns = list(recipe.get("columns") or [])
    missing = [c for c in columns if c not in X_train.columns]
    if missing:
        raise ValueError(f"M7_FEATURE_COLUMNS_MISSING: Selected feature recipe needs unavailable training columns: {missing}")
    train_out = X_train.loc[:, columns].copy()
    scale_columns = [c for c in recipe.get("scale_columns", []) if c in train_out.columns]
    scaler = None
    if scale_columns:
        scaler = StandardScaler()
        train_out[scale_columns] = train_out[scale_columns].astype(float)
        train_out.loc[:, scale_columns] = scaler.fit_transform(train_out[scale_columns])
    return train_out, {"kind": "static_columns", "selected_features": columns,
                       "scale_columns": scale_columns, "scaler": scaler}


def _transform_with_fitted_recipe(X, fitted_recipe, expected_names=None):
    """Transform rows with M7-fitted feature-selection/scaling objects; never refit."""
    if fitted_recipe.get("kind") == "compact_selector":
        selector = fitted_recipe["selector"]
        names = list(fitted_recipe.get("selected_features") or [])
        values = selector.transform(X)
        return pd.DataFrame(values, index=X.index, columns=names)
    columns = list(fitted_recipe.get("selected_features") or [])
    missing = [c for c in columns if c not in X.columns]
    if missing:
        raise ValueError(f"M8_FEATURE_SCHEMA_MISMATCH: Missing selected features: {missing}")
    out = X.loc[:, columns].copy()
    if fitted_recipe.get("scaler") is not None and fitted_recipe.get("scale_columns"):
        cols = list(fitted_recipe["scale_columns"])
        out[cols] = out[cols].astype(float)
        out.loc[:, cols] = fitted_recipe["scaler"].transform(out[cols])
    if expected_names and list(out.columns) != list(expected_names):
        raise ValueError("M8_FEATURE_ORDER_MISMATCH: Transformed feature order differs from the M7 model schema.")
    return out


def run_final_training(run_id: str):
    run = _find_exact(automl_runs_collection, "run_id", run_id, "RUN")
    if run.get("status") not in {"running", "queued"}:
        raise ValueError("M7_RUN_STATE_INVALID: M7 can only train a model for an active pipeline run.")
    dataset = _find_exact(datasets_collection, "dataset_id", run.get("dataset_id"), "DATASET")
    pre, fe, screening, hpo, selection = _get_run_records(run)
    selected = selection.get("selected") or {}
    if selection.get("status") != "selected" or not selected:
        raise ValueError("M7_NO_FINAL_CANDIDATE: M6.5 did not select an eligible final candidate.")
    if selection.get("m7_handoff", {}).get("test_set_used") is True:
        raise ValueError("M7_TEST_SET_LEAKAGE_GUARD: Selection evidence indicates test-set usage.")
    if hpo.get("status") != "completed" or screening.get("status") != "completed":
        raise ValueError("M7_UPSTREAM_INCOMPLETE: M5 and M6 must be complete.")

    task = str(selected.get("task") or selection.get("task") or pre.get("inputs", {}).get("problem_type") or "").lower()
    algorithm_id = str(selected.get("algorithm_id") or "")
    spec = get_algorithm(algorithm_id, task)
    if not spec:
        raise ValueError(f"M7_UNKNOWN_ALGORITHM: {algorithm_id}")

    hpo_candidate = next((c for c in (hpo.get("candidates") or [])
        if str(c.get("algorithm_id")) == algorithm_id
        and str(c.get("feature_set_id")) == str(selected.get("feature_set_id"))
        and dict(c.get("best_parameters") or c.get("parameters") or {}) == dict(selected.get("hyperparameters") or {})), None)
    if hpo_candidate is None:
        hpo_candidate = next((c for c in (hpo.get("candidates") or [])
            if str(c.get("algorithm_id")) == algorithm_id
            and str(c.get("feature_set_id")) == str(selected.get("feature_set_id"))), None)
    if hpo_candidate is None:
        raise ValueError("M7_HPO_CANDIDATE_NOT_FOUND: M6.5 winner does not map to a persisted M6 candidate.")
    profile = _selected_profile(screening, hpo_candidate)
    recipe = _feature_recipe(screening, selected, profile)

    pre_paths = pre.get("artifact_paths") or {}
    # M7 intentionally loads only the training partition. The held-out test
    # artifact is not opened until M8 starts.
    train = _load_frame(pre_paths.get(f"processed_train_{profile}"), f"M3 {profile} training")
    if "__target__" not in train:
        raise ValueError("M7_TARGET_ARTIFACT_MISSING: M3 training artifact must contain __target__.")
    y_train = train.pop("__target__")
    if len(train) != len(y_train):
        raise ValueError("M7_ROW_ALIGNMENT_ERROR: M3 training feature and target row counts differ.")

    generated_names = [
        str(item.get("name")) for item in ((fe.get("report") or {}).get("engineering") or {}).get("created") or []
        if item.get("name")
    ]
    train_engineered_path = Path((fe.get("artifact_paths") or {}).get("engineered_training_features", ""))
    if generated_names:
        engineered_train = _load_engineered_aligned(fe, pre, "train")
        if len(engineered_train) != len(train):
            raise ValueError("M7_TRAINING_ROW_ALIGNMENT_ERROR: M3 and M4 aligned training rows do not match.")
        for col in generated_names:
            if col in engineered_train:
                train[col] = pd.to_numeric(engineered_train[col], errors="coerce")
    # M5/M6 feature recipes require numeric input. Any missing derived values
    # are filled from training medians; no test rows are loaded or transformed in M7.
    generated_fill_values = {}
    for col in train.columns:
        if col in generated_names:
            median = pd.to_numeric(train[col], errors="coerce").median()
            generated_fill_values[col] = float(median) if pd.notna(median) else 0.0
        if train[col].isna().any():
            median = pd.to_numeric(train[col], errors="coerce").median()
            fill = float(median) if pd.notna(median) else 0.0
            train[col] = pd.to_numeric(train[col], errors="coerce").fillna(fill)

    recipe = _resolve_m7_feature_recipe(recipe, pre, profile, list(train.columns))
    if train.empty or len(y_train) == 0:
        raise ValueError("M7_EMPTY_TRAINING_DATA: No training rows are available for final model fitting.")
    X_train_fs, fitted_recipe = _fit_training_recipe(train, y_train, recipe, task)
    if X_train_fs.shape[1] == 0:
        raise ValueError("M7_EMPTY_FEATURE_MATRIX: The selected M5 feature recipe produced zero model input columns. Check M4/M5 feature selection and M3 feature mapping.")
    if X_train_fs.shape[0] != len(y_train):
        raise ValueError(f"M7_FEATURE_TARGET_ROW_MISMATCH: Feature rows ({X_train_fs.shape[0]}) differ from target rows ({len(y_train)}).")
    params = dict(selected.get("hyperparameters") or {})
    model = build_estimator(spec, context={"task": task}, overrides=params)
    if list(map(str, X_train_fs.columns)) != list(map(str, fitted_recipe.get("selected_features") or X_train_fs.columns)):
        raise ValueError("M7_FEATURE_SCHEMA_MISMATCH: Fitted recipe output columns do not match the model input schema.")
    model.fit(X_train_fs, y_train)
    model_n_features = getattr(model, "n_features_in_", None)
    if model_n_features is not None and int(model_n_features) != int(X_train_fs.shape[1]):
        raise ValueError("M7_MODEL_INPUT_WIDTH_MISMATCH: Model input width differs from the fitted feature recipe.")

    run_folder = Path(dataset["validated_storage_path"]).parent / "final_models" / run_id
    run_folder.mkdir(parents=True, exist_ok=True)
    artifact_path = run_folder / "final_model.joblib"
    with open(pre_paths.get(f"preprocessor_{profile}"), "rb") as preprocessor_file:
        fitted_preprocessor = pickle.load(preprocessor_file)
    preprocessor_input_columns = list(getattr(fitted_preprocessor, "feature_names_in_", []))
    engineered_records = ((fe.get("report") or {}).get("engineering") or {}).get("created") or []
    generated_parents = [str(parent) for record in engineered_records for parent in (record.get("parents") or [])]
    inference_columns = list(dict.fromkeys(preprocessor_input_columns + generated_parents))
    fitted_bundle = {
        "model": model,
        "feature_recipe": fitted_recipe,
        "m3_preprocessor": fitted_preprocessor,
        "preprocessor_input_columns": preprocessor_input_columns,
        "raw_input_columns": inference_columns,
        "outlier_caps": (pre.get("report") or {}).get("outliers") or {},
        "profile": profile,
        "algorithm_id": algorithm_id,
        "task": task,
        "feature_set_id": str(selected.get("feature_set_id")),
        "feature_names": [str(c) for c in X_train_fs.columns],
        "input_columns": [str(c) for c in train.columns],
        "generated_features": generated_names,
        "generated_fill_values": generated_fill_values,
        "target_column": pre.get("inputs", {}).get("target_column"),
        "target_mapping": (pre.get("report") or {}).get("target_mapping") or {},
        "selected_hyperparameters": params,
        "run_id": run_id,
        "dataset_id": run.get("dataset_id"),
        "selection_id": selection.get("selection_id"),
        "preprocessing_run_id": pre.get("run_id"),
        "feature_engineering_run_id": fe.get("run_id"),
    }
    joblib.dump(fitted_bundle, artifact_path)

    m7_id = f"m7_{uuid.uuid4().hex[:12]}"
    result = {
        "m7_id": m7_id, "run_id": run_id, "dataset_id": run.get("dataset_id"),
        "status": "completed", "task": task, "algorithm_id": algorithm_id,
        "feature_set_id": str(selected.get("feature_set_id")),
        "feature_names": [str(c) for c in X_train_fs.columns],
        "n_training_rows": int(len(X_train_fs)),
        "hyperparameters": params, "cv_score": selected.get("cv_score"),
        "primary_metric": selected.get("primary_metric"), "profile": profile,
        "selection_id": selection.get("selection_id"),
        "test_set_used_for_training": False,
        "artifact_path": str(artifact_path),
        "created_at": _now(),
    }
    final_model_runs_collection.insert_one(_safe(result))
    return _safe(result)


def _insight_records(dataset, pre, fe, m7, X_explain, shap_values, feature_names):
    """Create conservative, evidence-backed model and data insights."""
    insights = []
    # SHAP importance findings
    if shap_values is not None:
        vals = np.asarray(shap_values)
        if vals.ndim == 3:
            vals = np.mean(np.abs(vals), axis=2)
        if vals.ndim == 1:
            vals = vals.reshape(-1, 1)
        importance = np.mean(np.abs(vals), axis=0)
        order = np.argsort(importance)[::-1][:5]
        for rank, idx in enumerate(order, 1):
            if idx >= len(feature_names): continue
            insights.append({
                "kind": "model", "priority": rank,
                "title": f"{feature_names[idx]} is an influential model feature",
                "finding": f"{feature_names[idx]} has mean absolute SHAP contribution {float(importance[idx]):.5g} across the explanation sample.",
                "evidence": {"feature": feature_names[idx], "mean_abs_shap": float(importance[idx]), "sample_size": int(len(vals))},
                "interpretation": "This describes influence on this model's predictions, not a causal effect."
            })

    # Training-partition group differences for classification only.
    try:
        ds = datasets_collection.find_one({"dataset_id": dataset.get("dataset_id")}, {"_id": 0}) or {}
        raw = pd.read_csv(Path(ds["validated_storage_path"]))
        split_path = Path((pre.get("artifact_paths") or {}).get("split_row_ids", ""))
        split = json.loads(split_path.read_text(encoding="utf-8"))
        train_ids = split.get("train", [])
        train = raw.loc[raw.index.isin(train_ids)].copy()
        target = (pre.get("inputs") or {}).get("target_column")
        problem = (pre.get("inputs") or {}).get("problem_type")
        if problem == "classification" and target in train.columns and train[target].nunique(dropna=True) == 2:
            labels = list(train[target].dropna().astype(str).unique())
            positive = labels[-1]
            ystr = train[target].astype(str)
            for col in train.columns:
                if col == target: continue
                s = train[col]
                if pd.api.types.is_numeric_dtype(s):
                    if s.nunique(dropna=True) < 5: continue
                    numeric_values = pd.to_numeric(s, errors="coerce")
                    try:
                        groups = pd.qcut(numeric_values, q=4, duplicates="drop")
                    except Exception: continue
                    # Keep missing values explicit rather than silently turning NaN into a string.
                    group_labels = groups.astype(object)
                    group_labels = pd.Series(group_labels, index=train.index, dtype="object")
                    group_labels.loc[numeric_values.isna()] = "Missing values"
                    group_method = "quartile groups"
                else:
                    if s.nunique(dropna=True) < 2 or s.nunique(dropna=True) > 10: continue
                    group_labels = s.astype(object).where(s.notna(), "Missing values").astype(str)
                    group_method = "category groups"
                table = pd.DataFrame({"group": group_labels.astype(str), "positive": (ystr == positive).astype(int)})
                stats = table.groupby("group", dropna=False)["positive"].agg(["mean", "count"]).reset_index()
                stats = stats[stats["count"] >= max(10, int(0.03 * len(table)))]
                if len(stats) < 2: continue
                stats = stats.sort_values("mean")
                low, high = stats.iloc[0], stats.iloc[-1]
                delta = float(high["mean"] - low["mean"])
                if delta < 0.10: continue
                insights.append({
                    "kind": "dataset", "priority": len(insights) + 1,
                    "title": f"Observed target rates differ across {col} {group_method}",
                    "finding": f"'{high['group']}' has an observed {positive} rate of {high['mean']:.1%} ({int(high['count'])} training rows), compared with {low['mean']:.1%} for '{low['group']}' ({int(low['count'])} training rows).",
                    "evidence": {"feature": col, "grouping_method": group_method, "higher_rate_group": str(high["group"]), "higher_rate": float(high["mean"]), "lower_rate_group": str(low["group"]), "lower_rate": float(low["mean"]), "higher_group_n": int(high["count"]), "lower_group_n": int(low["count"]), "training_rows_only": True},
                    "interpretation": f"Descriptive association in the training partition; it does not establish that {col} causes the outcome."
                })
                if len([x for x in insights if x.get("kind") == "dataset"]) >= 5: break
        elif problem == "regression" and target in train.columns:
            y_numeric = pd.to_numeric(train[target], errors="coerce")
            target_std = float(y_numeric.std()) if y_numeric.notna().sum() > 1 else 0.0
            for col in train.columns:
                if col == target: continue
                series = train[col]
                if pd.api.types.is_numeric_dtype(series):
                    pair = pd.DataFrame({"x": pd.to_numeric(series, errors="coerce"), "y": y_numeric}).dropna()
                    if len(pair) < 20 or pair["x"].nunique() < 5 or pair["y"].nunique() < 2:
                        continue
                    corr = float(pair["x"].corr(pair["y"]))
                    if not np.isfinite(corr) or abs(corr) < 0.30:
                        continue
                    direction = "higher" if corr > 0 else "lower"
                    insights.append({
                        "kind": "dataset", "priority": len(insights) + 1,
                        "title": f"{col} is associated with the target",
                        "finding": f"Higher {col} values are associated with {direction} target values in the training partition (Pearson correlation {corr:.2f}).",
                        "evidence": {"feature": col, "pearson_correlation": corr, "paired_rows": int(len(pair)), "training_rows_only": True},
                        "interpretation": "This is a descriptive linear association; it does not establish a causal relationship."
                    })
                else:
                    if series.nunique(dropna=True) < 2 or series.nunique(dropna=True) > 10:
                        continue
                    table = pd.DataFrame({"group": series.astype(str), "target": y_numeric}).dropna()
                    stats = table.groupby("group")["target"].agg(["mean", "count"]).reset_index()
                    stats = stats[stats["count"] >= max(10, int(0.03 * len(table)))]
                    if len(stats) < 2: continue
                    stats = stats.sort_values("mean")
                    low, high = stats.iloc[0], stats.iloc[-1]
                    delta = float(high["mean"] - low["mean"])
                    if target_std <= 0 or delta < 0.5 * target_std: continue
                    insights.append({
                        "kind": "dataset", "priority": len(insights) + 1,
                        "title": f"Observed target averages differ across {col} groups",
                        "finding": f"Group '{high['group']}' has an average target of {high['mean']:.4g}, compared with {low['mean']:.4g} for '{low['group']}'.",
                        "evidence": {"feature": col, "higher_mean_group": str(high["group"]), "higher_mean": float(high["mean"]), "lower_mean_group": str(low["group"]), "lower_mean": float(low["mean"]), "higher_group_n": int(high["count"]), "lower_group_n": int(low["count"]), "training_rows_only": True},
                        "interpretation": "This group difference is descriptive and does not establish that the feature causes the target."
                    })
                if len([x for x in insights if x.get("kind") == "dataset"]) >= 5: break
    except Exception:
        pass
    return insights[:10]


def _compute_shap(bundle, X_reference):
    """Return SHAP evidence where the optional SHAP dependency supports this model."""
    try:
        import shap
        model = bundle["model"]
        background = X_reference.sample(min(40, len(X_reference)), random_state=42) if len(X_reference) > 40 else X_reference
        sample = X_reference.sample(min(100, len(X_reference)), random_state=7) if len(X_reference) > 100 else X_reference
        explainer = shap.Explainer(model, background)
        explanation = explainer(sample)
        values = explanation.values
        arr = np.asarray(values)
        if arr.ndim == 3:
            global_values = np.mean(np.abs(arr), axis=(0, 2))
            direction_values = np.mean(arr, axis=2)
        else:
            global_values = np.mean(np.abs(arr), axis=0)
            direction_values = arr
        importance = [
            {"feature": str(name), "mean_abs_shap": float(global_values[i])}
            for i, name in enumerate(sample.columns)
        ]
        importance.sort(key=lambda x: x["mean_abs_shap"], reverse=True)
        directional = []
        for i, name in enumerate(sample.columns):
            col_values = pd.to_numeric(sample[name], errors="coerce")
            shap_col = direction_values[:, i] if np.asarray(direction_values).ndim == 2 else np.asarray(direction_values)[:, i]
            if col_values.nunique(dropna=True) < 2: continue
            corr = np.corrcoef(col_values.fillna(col_values.median()), shap_col)[0, 1]
            directional.append({
                "feature": str(name),
                "mean_shap": float(np.mean(shap_col)),
                "correlation_value_shap": float(corr) if np.isfinite(corr) else None,
                "interpretation": "Higher values tend to push model output upward" if np.isfinite(corr) and corr > 0.15 else "Higher values tend to push model output downward" if np.isfinite(corr) and corr < -0.15 else "No clear monotonic direction detected",
            })
        directional.sort(key=lambda x: abs(x.get("correlation_value_shap") or 0), reverse=True)
        return {
            "status": "completed", "method": "SHAP",
            "explainer": type(explainer).__name__,
            "sample_size": int(len(sample)),
            "feature_importance": importance[:25],
            "directional_effects": directional[:20],
            "feature_names": [str(c) for c in sample.columns],
            "note": "SHAP values explain model output contributions; they do not establish causation."
        }
    except Exception as exc:
        # Explicitly report unavailability rather than fabricating SHAP values.
        return {
            "status": "unavailable",
            "method": "SHAP",
            "reason": f"{type(exc).__name__}: {exc}",
            "feature_importance": [],
            "directional_effects": [],
            "note": "SHAP is unavailable for this model or installed environment. See the recorded reason; permutation feature importance remains available."
        }


def _importance_report(model, X_eval, y_eval, task, name_to_source):
    """Model-agnostic permutation importance, always available (no SHAP needed).

    Importance = how much the held-out score drops when one feature's values are
    shuffled. Encoded columns (e.g. Sex_female, Sex_male) are then grouped back
    to the original dataset column so users see "Sex", not "Sex_female".
    """
    try:
        from sklearn.inspection import permutation_importance
        if task == "classification":
            binary = len(np.unique(y_eval)) == 2 and (hasattr(model, "predict_proba") or hasattr(model, "decision_function"))
            scoring = "roc_auc" if binary else "accuracy"
        else:
            scoring = "r2"
        result = permutation_importance(model, X_eval, y_eval, n_repeats=8, random_state=42, scoring=scoring, n_jobs=1)
        encoded = [
            {"feature": str(c), "importance": float(result.importances_mean[i]), "std": float(result.importances_std[i]),
             "source_column": name_to_source.get(str(c), str(c))}
            for i, c in enumerate(X_eval.columns)
        ]
        grouped = {}
        for item in encoded:
            grouped.setdefault(item["source_column"], 0.0)
            grouped[item["source_column"]] += max(item["importance"], 0.0)
        total = sum(grouped.values())
        by_source = [
            {"feature": k, "importance": v, "share": (v / total if total > 0 else 0.0)}
            for k, v in sorted(grouped.items(), key=lambda kv: kv[1], reverse=True)
        ]
        return {"status": "completed", "method": "permutation", "scoring": scoring,
                "n_rows": int(len(X_eval)), "by_encoded": sorted(encoded, key=lambda x: x["importance"], reverse=True),
                "by_source": by_source}
    except Exception as exc:  # explanation must never break a finished model
        return {"status": "unavailable", "method": "permutation", "reason": f"{type(exc).__name__}: {exc}",
                "by_encoded": [], "by_source": []}


def run_final_evaluation(run_id: str):
    run = _find_exact(automl_runs_collection, "run_id", run_id, "RUN")
    model_run = final_model_runs_collection.find_one({"run_id": run_id}, {"_id": 0})
    if not model_run or model_run.get("status") != "completed":
        raise ValueError("M8_FINAL_MODEL_MISSING: M7 must finish before M8.")
    bundle = joblib.load(model_run["artifact_path"])
    pre, fe, screening, hpo, selection = _get_run_records(run)
    dataset = _find_exact(datasets_collection, "dataset_id", run.get("dataset_id"), "DATASET")
    profile = bundle["profile"]
    pre_paths = pre.get("artifact_paths") or {}
    train = _load_frame(pre_paths.get(f"processed_train_{profile}"), "M3 training")
    test = _load_frame(pre_paths.get(f"processed_test_{profile}"), "M3 held-out test")
    y_train = train.pop("__target__")
    y_test = test.pop("__target__")
    generated_names = bundle.get("generated_features") or []
    if generated_names:
        train_eng = _load_engineered_aligned(fe, pre, "train")
        if len(train_eng) != len(train):
            raise ValueError("M8_TRAINING_ROW_ALIGNMENT_ERROR: M3 and M4 aligned training rows do not match.")
        for col in generated_names:
            if col in train_eng: train[col] = pd.to_numeric(train_eng[col], errors="coerce")
        split_path = Path(pre_paths.get("split_row_ids", ""))
        split = json.loads(split_path.read_text(encoding="utf-8"))
        raw_all = pd.read_csv(Path(dataset["validated_storage_path"]))
        raw_test = raw_all.loc[raw_all.index.isin(split.get("test", []))].copy()
        gen_test = _engineered_test_features(dataset, pre, fe, raw_test).reindex(split.get("test", []))
        for col in generated_names:
            if col in gen_test: test[col] = pd.to_numeric(gen_test[col].reset_index(drop=True), errors="coerce")
    for col in train.columns:
        if col not in test.columns: test[col] = np.nan
        if train[col].isna().any() or test[col].isna().any():
            med = pd.to_numeric(train[col], errors="coerce").median()
            fill = float(med) if pd.notna(med) else 0.0
            train[col] = pd.to_numeric(train[col], errors="coerce").fillna(fill)
            test[col] = pd.to_numeric(test[col], errors="coerce").fillna(fill)
    recipe = next((r for r in (screening.get("feature_sets") or [])
                   if str(r.get("feature_set_id")) == str(bundle.get("feature_set_id"))
                   and bool(r.get("scale_columns")) == (profile == "scaled")), None)
    if not recipe:
        recipe = next((r for r in (screening.get("feature_sets") or []) if str(r.get("feature_set_id")) == str(bundle.get("feature_set_id"))), None)
    if not recipe: raise ValueError("M8_FEATURE_RECIPE_MISSING: Could not restore selected feature recipe.")
    # Reuse M7's fitted selector/scaler exactly. M8 never refits transformations on test rows.
    fitted_recipe = bundle["feature_recipe"]
    expected = list(bundle.get("feature_names") or [])
    X_train_fs = _transform_with_fitted_recipe(train, fitted_recipe, expected)
    X_test_fs = _transform_with_fitted_recipe(test, fitted_recipe, expected)
    model = bundle["model"]
    expected_names = list(bundle.get("feature_names") or [])
    if list(map(str, X_train_fs.columns)) != list(map(str, expected_names)) or list(map(str, X_test_fs.columns)) != list(map(str, expected_names)):
        raise ValueError("M8_FEATURE_SCHEMA_MISMATCH: Training and held-out test feature names/order differ from the saved model schema.")
    model_n_features = getattr(model, "n_features_in_", None)
    if model_n_features is not None and int(model_n_features) != int(X_test_fs.shape[1]):
        raise ValueError("M8_MODEL_INPUT_WIDTH_MISMATCH: Held-out test input width differs from the trained model.")
    pred = model.predict(X_test_fs)
    score = None
    if hasattr(model, "predict_proba"):
        try: score = model.predict_proba(X_test_fs)
        except Exception: score = None
    elif hasattr(model, "decision_function"):
        try: score = model.decision_function(X_test_fs)
        except Exception: score = None
    metrics = calculate_metrics(bundle["task"], y_test, pred, y_score=score)
    # Training-partition metrics (for an honest train-vs-test comparison).
    train_metrics = {}
    try:
        train_pred = model.predict(X_train_fs)
        train_score = None
        if hasattr(model, "predict_proba"):
            train_score = model.predict_proba(X_train_fs)
        elif hasattr(model, "decision_function"):
            train_score = model.decision_function(X_train_fs)
        train_metrics = calculate_metrics(bundle["task"], y_train, train_pred, y_score=train_score)
    except Exception:
        train_metrics = {}
    name_to_source = {}
    for item in ((pre.get("report") or {}).get("feature_mapping") or {}).get(profile) or []:
        if item.get("feature_name"):
            name_to_source[str(item["feature_name"])] = str(item.get("source_column") or item["feature_name"])
    importance = _importance_report(model, X_test_fs, y_test, bundle["task"], name_to_source)
    extra = {}
    if bundle["task"] == "classification":
        labels = sorted(set(np.asarray(y_test).tolist()) | set(np.asarray(pred).tolist()) | set(np.asarray(getattr(model, "classes_", [])).tolist()))
        extra["confusion_matrix"] = confusion_matrix(y_test, pred, labels=labels).tolist()
        mapping = (pre.get("report") or {}).get("target_mapping") or {}
        inverse = {int(v): str(k) for k, v in mapping.items()}
        extra["class_labels"] = [inverse.get(int(v), str(v)) for v in labels]
        extra["classification_report"] = classification_report(y_test, pred, labels=labels, target_names=extra["class_labels"], output_dict=True, zero_division=0)
    else:
        residuals = (np.asarray(y_test, dtype=float) - np.asarray(pred, dtype=float))
        extra["residual_summary"] = {
            "mean": float(np.mean(residuals)), "std": float(np.std(residuals)),
            "minimum": float(np.min(residuals)), "maximum": float(np.max(residuals))
        }

    # Explain a training sample from the fitted model; test labels are used only
    # for the held-out metric report and never to select or tune the model.
    train_features = X_train_fs
    if len(train_features) > 100: train_features = train_features.sample(100, random_state=42)
    shap_report = _compute_shap(bundle, train_features)
    insights = _insight_records(dataset, pre, fe, model_run, train_features,
                                None, list(train_features.columns))
    for i, item in enumerate(shap_report.get("feature_importance") or [], 1):
        if i > 5: break
        insights.insert(min(i-1, len(insights)), {
            "kind": "model", "priority": i,
            "title": f"{item['feature']} influences model predictions",
            "finding": f"Mean absolute SHAP contribution: {item['mean_abs_shap']:.5g}.",
            "evidence": item,
            "interpretation": "Influence on model output, not a causal effect."
        })
    final_report = {
        "run_id": run_id, "dataset_id": run.get("dataset_id"),
        "dataset_filename": dataset.get("original_filename") or dataset.get("filename") or "Dataset",
        "status": "completed", "task": bundle["task"],
        "model": {
            "algorithm_id": bundle["algorithm_id"], "feature_set_id": bundle["feature_set_id"],
            "hyperparameters": bundle["selected_hyperparameters"],
            "cv_score": model_run.get("cv_score"), "primary_metric": model_run.get("primary_metric"),
            "n_training_rows": model_run.get("n_training_rows"), "n_test_rows": int(len(y_test)),
        },
        "test_metrics": metrics, "train_metrics": train_metrics, "importance": importance, **extra,
        "split": {"n_train": int(len(y_train)), "n_test": int(len(y_test)),
                  "test_share": float(len(y_test) / max(1, len(y_test) + len(y_train)))},
        "shap": shap_report, "insights": insights,
        "data_boundary": {
            "test_partition_used_for_model_selection": False,
            "test_partition_used_for_training": False,
            "test_partition_used_for_final_metrics_only": True,
            "insight_dataset_scope": "training partition",
        },
        "limitations": [
            "Observed associations and SHAP explanations are not causal conclusions.",
            "SHAP may be unavailable if the optional dependency or selected model cannot be explained by the installed explainer.",
            "The final test metrics are estimates from this dataset's held-out partition and may vary on future data."
        ],
        "created_at": _now(),
    }
    m8_id = f"m8_{uuid.uuid4().hex[:12]}"
    folder = Path(model_run["artifact_path"]).parent
    report_path = folder / "final_evaluation_report.json"
    human_path = folder / "final_evaluation_report.txt"
    report_path.write_text(json.dumps(_safe(final_report), indent=2), encoding="utf-8")
    lines = [
        "AutoML Studio — Final model evaluation", "",
        f"Dataset: {final_report['dataset_filename']}",
        f"Model: {bundle['algorithm_id']}",
        f"Feature set: {bundle['feature_set_id']}",
        f"CV {model_run.get('primary_metric')}: {(-model_run.get('cv_score') if model_run.get('primary_metric') in ('rmse', 'mae') and model_run.get('cv_score') is not None else model_run.get('cv_score'))}",
        f"Test metrics: {json.dumps(metrics, indent=2)}", "",
        "Insights",
    ]
    lines.extend([f"- {i['title']}: {i['finding']} {i.get('interpretation', '')}" for i in insights])
    lines.extend(["", "Limitations", *[f"- {x}" for x in final_report["limitations"]], ""])
    human_path.write_text("\n".join(lines), encoding="utf-8")
    result = {
        "m8_id": m8_id, "run_id": run_id, "dataset_id": run.get("dataset_id"),
        "status": "completed", "report": _safe(final_report),
        "artifact_paths": {"report_json": str(report_path), "report_text": str(human_path)},
        "created_at": _now(),
    }
    model_evaluation_runs_collection.insert_one(_safe(result))
    return _safe(result)


def get_final_results(run_id: str):
    model = final_model_runs_collection.find_one({"run_id": run_id}, {"_id": 0})
    evaluation = model_evaluation_runs_collection.find_one({"run_id": run_id}, {"_id": 0})
    if not model or not evaluation:
        return None
    model = {k: v for k, v in model.items() if k != "artifact_path"}
    return {"model": model, "evaluation": evaluation.get("report"),
            "artifacts": {k: bool(v) for k, v in (evaluation.get("artifact_paths") or {}).items()}}


def predict_new_data(run_id: str, dataframe: pd.DataFrame):
    run = _find_exact(automl_runs_collection, "run_id", run_id, "RUN")
    model_run = final_model_runs_collection.find_one({"run_id": run_id}, {"_id": 0})
    if not model_run or model_run.get("status") != "completed":
        raise ValueError("PREDICT_MODEL_NOT_READY: Final model is not available until M7 completes.")
    bundle = joblib.load(model_run["artifact_path"])
    required = list(bundle.get("raw_input_columns") or [])
    missing = [c for c in required if c not in dataframe.columns]
    if missing:
        raise ValueError(f"PREDICT_REQUIRED_COLUMNS_MISSING: Upload is missing required columns: {missing}")
    raw = dataframe.loc[:, required].copy()
    # Apply M3's training-derived IQR bounds and fitted preprocessing without refitting.
    for col, bounds in (bundle.get("outlier_caps") or {}).items():
        if col in raw.columns:
            raw[col] = pd.to_numeric(raw[col], errors="coerce").clip(
                lower=bounds.get("lower"), upper=bounds.get("upper")
            )
    transformed = bundle["m3_preprocessor"].transform(raw)
    try:
        names = [str(x) for x in bundle["m3_preprocessor"].get_feature_names_out()]
    except Exception:
        names = [f"feature_{i+1}" for i in range(np.asarray(transformed).shape[1])]
    X = pd.DataFrame(transformed, columns=names, index=raw.index)
    # Apply the recorded M4 feature recipes from the fitted run.
    if bundle.get("generated_features"):
        pre, fe, _, _, _ = _get_run_records(run)
        dataset = _find_exact(datasets_collection, "dataset_id", run.get("dataset_id"), "DATASET")
        generated = _engineered_test_features(dataset, pre, fe, dataframe)
        for col in bundle["generated_features"]:
            if col in generated:
                X[col] = pd.to_numeric(generated[col], errors="coerce")
            elif col == "__missing_count":
                X[col] = dataframe.isna().sum(axis=1)
            else:
                X[col] = np.nan
        # M7/M8 fill undefined derived values (e.g. division by zero) with
        # training medians. Prediction must reuse the same values, never learn
        # them from the submitted batch.
        fills = bundle.get("generated_fill_values")
        if fills is None:  # backward compatibility with existing saved runs
            training = _load_engineered_aligned(fe, pre, "train")
            fills = {}
            for col in bundle["generated_features"]:
                values = pd.to_numeric(training[col], errors="coerce") if col in training else pd.Series(dtype=float)
                fills[col] = float(values.median()) if values.notna().any() else 0.0
        for col, fill in fills.items():
            if col in X:
                X[col] = X[col].fillna(fill)
    # The inference transform reuses fitted feature selection/scaling objects.
    recipe = bundle["feature_recipe"]
    if recipe.get("kind") == "compact_selector":
        selector = recipe["selector"]
        values = selector.transform(X)
        X_final = pd.DataFrame(values, index=X.index, columns=list(bundle["feature_names"]))
    else:
        columns = list(recipe.get("selected_features") or [])
        absent = [c for c in columns if c not in X.columns]
        if absent:
            raise ValueError(f"PREDICT_FEATURE_SCHEMA_MISMATCH: Model needs transformed features that could not be recreated: {absent}")
        X_final = X.loc[:, columns].copy()
        if recipe.get("scaler") is not None and recipe.get("scale_columns"):
            cols = list(recipe["scale_columns"])
            X_final[cols] = X_final[cols].astype(float)
            X_final.loc[:, cols] = recipe["scaler"].transform(X_final[cols])
    model = bundle["model"]
    predictions = model.predict(X_final)
    probabilities = None
    if hasattr(model, "predict_proba"):
        try: probabilities = model.predict_proba(X_final)
        except Exception: probabilities = None
    inverse = {int(v): str(k) for k, v in (bundle.get("target_mapping") or {}).items()}
    rows = []
    input_records = json.loads(dataframe.loc[:, required].head(5000).to_json(orient="records"))
    for i, pred in enumerate(predictions):
        label = pred.item() if hasattr(pred, "item") else pred
        if bundle["task"] == "classification":
            try:
                label = inverse.get(int(pred), label)
            except (TypeError, ValueError):
                pass
        row = {"prediction": label, "input": input_records[i] if i < len(input_records) else {}}
        if probabilities is not None:
            row["probabilities"] = {inverse.get(int(c), str(c)): float(probabilities[i, j]) for j, c in enumerate(model.classes_)}
            row["confidence"] = float(max(row["probabilities"].values()))
        rows.append(row)
    return {
        "run_id": run_id, "task": bundle["task"], "algorithm_id": bundle["algorithm_id"],
        "row_count": len(rows), "predictions": rows,
        "note": "The saved fitted preprocessing and feature-selection components were reused; no refitting occurred."
    }


def create_model_package(run_id: str):
    model = final_model_runs_collection.find_one({"run_id": run_id}, {"_id": 0})
    evaluation = model_evaluation_runs_collection.find_one({"run_id": run_id}, {"_id": 0})
    if not model or not evaluation:
        raise ValueError("FINAL_RESULTS_NOT_READY: The final model package is available after M8 completes.")
    artifact = Path(model["artifact_path"])
    if not artifact.exists(): raise ValueError("M7_ARTIFACT_MISSING: Final model artifact is missing.")
    package = artifact.parent / "automl_model_package.zip"
    readme = artifact.parent / "USAGE.txt"
    readme.write_text(
        "AutoML Studio fitted model package\n\n"
        "final_model.joblib contains the fitted estimator and feature recipe.\n"
        "It was trained on the training partition only. The held-out test partition was not used for fitting or selection.\n"
        "The model expects input features in the recorded schema. Use the AutoML Studio prediction endpoint for schema-safe predictions.\n",
        encoding="utf-8",
    )
    with zipfile.ZipFile(package, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.write(artifact, "final_model.joblib")
        for key, name in [("report_json", "final_evaluation_report.json"), ("report_text", "final_evaluation_report.txt")]:
            path = Path((evaluation.get("artifact_paths") or {}).get(key, ""))
            if path.exists(): zf.write(path, name)
        zf.write(readme, "USAGE.txt")
    return package


# ---------------------------------------------------------------------------
# Prediction helpers: input schema, file check and manual entry
# ---------------------------------------------------------------------------

def _load_bundle(run_id: str):
    model_run = final_model_runs_collection.find_one({"run_id": run_id}, {"_id": 0})
    if not model_run or model_run.get("status") != "completed":
        raise ValueError("PREDICT_MODEL_NOT_READY: Final model is not available until M7 completes.")
    return joblib.load(model_run["artifact_path"]), model_run


def get_prediction_schema(run_id: str):
    """Describe the inputs the final model needs, using the training data."""
    run = _find_exact(automl_runs_collection, "run_id", run_id, "RUN")
    bundle, model_run = _load_bundle(run_id)
    dataset = _find_exact(datasets_collection, "dataset_id", run.get("dataset_id"), "DATASET")
    required = list(bundle.get("raw_input_columns") or [])
    raw = pd.read_csv(Path(dataset["validated_storage_path"]))
    fields = []
    for col in required:
        if col not in raw.columns:
            fields.append({"name": col, "kind": "text", "required": True})
            continue
        series = raw[col]
        numeric = pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series)
        nunique = int(series.nunique(dropna=True))
        field = {"name": col, "missing_allowed": bool(series.isna().any()), "required": True}
        if numeric and nunique > 12:
            field.update(kind="number", min=float(series.min()), max=float(series.max()),
                         median=float(series.median()), example=float(series.median()))
        elif nunique <= 30:
            options = [v.item() if hasattr(v, "item") else v for v in series.dropna().value_counts().index.tolist()]
            field.update(kind="choice", options=options, example=options[0] if options else None,
                         numeric_choice=bool(numeric))
        else:
            example = series.dropna().iloc[0] if series.notna().any() else ""
            field.update(kind="text", example=example.item() if hasattr(example, "item") else example)
        fields.append(field)
    return {
        "run_id": run_id, "task": bundle["task"], "algorithm_id": bundle["algorithm_id"],
        "target_column": bundle.get("target_column"),
        "fields": fields, "required_columns": required,
    }


def check_prediction_columns(run_id: str, columns):
    bundle, _ = _load_bundle(run_id)
    required = list(bundle.get("raw_input_columns") or [])
    given = [str(c) for c in columns]
    missing = [c for c in required if c not in given]
    extra = [c for c in given if c not in required and c != bundle.get("target_column")]
    return {"matches": not missing, "required": required, "missing": missing, "extra": extra,
            "has_target_column": bundle.get("target_column") in given}


def predict_records(run_id: str, records):
    if not isinstance(records, list) or not records:
        raise ValueError("PREDICT_NO_ROWS: Provide at least one row of values.")
    frame = pd.DataFrame(records)
    for col in frame.columns:
        converted = pd.to_numeric(frame[col], errors="coerce")
        # Keep text columns as text; only convert columns that are fully numeric.
        if converted.notna().sum() == frame[col].replace("", np.nan).notna().sum():
            frame[col] = converted
        else:
            frame[col] = frame[col].replace("", np.nan)
    return predict_new_data(run_id, frame)
