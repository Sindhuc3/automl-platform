"""Fold-local Module 3 preprocessing used by M5/M6 cross-validation.

All learned statistics (imputation, category vocabulary/frequency, outlier
bounds, and scaling) are fitted on the current CV training fold only.
"""
from __future__ import annotations

from typing import Any, Mapping
import numpy as np
import pandas as pd

from app.preprocessing.missing_values import missing_plan_for_column
from app.preprocessing.outliers import fit_iqr_caps, cap_outliers
from app.preprocessing.pipeline_builder import build_pipeline
from app.preprocessing.encoding import detect_ordinal_order


def _type_lists(decisions):
    used = [d for d in decisions if d.get("action") == "use"]
    numeric = [d["column"] for d in used if d.get("data_type") == "numeric"]
    categorical = [d["column"] for d in used if d.get("data_type") == "categorical"]
    numeric_categorical = [d["column"] for d in used if d.get("data_type") == "numeric_categorical"]
    boolean = [d["column"] for d in used if d.get("data_type") == "boolean"]
    return numeric, categorical, numeric_categorical, boolean


def transform_fold(X_train: pd.DataFrame, X_val: pd.DataFrame,
                   recipe: Mapping[str, Any], profile: str = "plain"):
    # M4's diagnostic frame may contain numeric features whose parent values
    # were filled using full-training medians. Rebuild those recipes here so
    # validation rows cannot influence the parent fill statistics.
    X_train = X_train.copy()
    X_val = X_val.copy()
    arithmetic = {"add", "subtract", "difference", "multiply", "product", "divide", "ratio"}
    for record in recipe.get("generated_records", []):
        operation = record.get("transform") or record.get("operation")
        if operation not in arithmetic | {"quantity_times_price", "safe_ratio"}:
            continue  # datetime parts and missing counts learn no statistics
        parents = record.get("parents") or []
        if len(parents) != 2 or any(c not in X_train or c not in X_val for c in parents):
            raise ValueError("M5_GENERATED_PARENTS_MISSING: Cannot rebuild numeric feature inside its CV fold.")
        train_values = [pd.to_numeric(X_train[c], errors="coerce") for c in parents]
        val_values = [pd.to_numeric(X_val[c], errors="coerce") for c in parents]
        if operation in {"quantity_times_price", "safe_ratio"}:
            for i in range(2):
                median = train_values[i].median()
                fill = float(median) if pd.notna(median) else 0.0
                train_values[i] = train_values[i].fillna(fill)
                val_values[i] = val_values[i].fillna(fill)
        for frame, (a, b) in ((X_train, train_values), (X_val, val_values)):
            if operation == "add": values = a + b
            elif operation in {"subtract", "difference"}: values = a - b
            elif operation in {"multiply", "product", "quantity_times_price"}: values = a * b
            else: values = a / b.replace(0, np.nan)
            frame[record["name"]] = values.replace([np.inf, -np.inf], np.nan)
    decisions = [dict(d) for d in recipe.get("column_decisions", [])]
    raw_columns = [d["column"] for d in decisions if d.get("action") == "use" and d.get("column") in X_train.columns]
    # Generated M4 numeric features are fold-independent transforms of each row
    # and are appended as numeric inputs; they have no fitted dataset statistics.
    generated = [c for c in recipe.get("generated_features", []) if c in X_train.columns]
    columns = list(dict.fromkeys(raw_columns + generated))
    if not columns:
        raise ValueError("M5_FOLD_PREPROCESS_NO_FEATURES")
    train = X_train.loc[:, columns].copy()
    val = X_val.loc[:, columns].copy()
    for c in columns:
        if train[c].dtype == object or pd.api.types.is_bool_dtype(train[c]):
            train[c] = train[c].where(train[c].notna(), np.nan)
            val[c] = val[c].where(val[c].notna(), np.nan)

    numeric, categorical, numeric_categorical, boolean = _type_lists(decisions)
    numeric = [c for c in numeric if c in train.columns] + generated
    categorical = [c for c in categorical if c in train.columns]
    numeric_categorical = [c for c in numeric_categorical if c in train.columns]
    boolean = [c for c in boolean if c in train.columns]

    missing_plans = {}
    encoding_plans = {}
    decision_by_col = {d.get("column"): d for d in decisions}
    for col in columns:
        d = decision_by_col.get(col)
        if col in generated:
            # Generated numeric columns may contain undefined values (for
            # example, division by zero). If so, learn their median in-fold.
            missing_plans[col] = {
                "action": "impute" if train[col].isna().any() else "retain",
                "method": "median" if train[col].isna().any() else None,
                "indicator": False,
            }
            continue
        if not d:
            continue
        plan = dict(d.get("missing_plan") or {})
        # Recompute fold-dependent policy and statistics from this fold only.
        # Only explicit Guided choices are fixed. Automatic mean/median and
        # missingness policies are recalculated from this fold's training rows.
        override = plan.get("method") if plan.get("reason_code") == "GUIDED_OVERRIDE" else None
        fold_plan = missing_plan_for_column(train, col, d.get("data_type"), override)
        if fold_plan.get("action") == "exclude":
            # The column is excluded for this fold only if its fold-training
            # missingness exceeds the supported threshold.
            continue
        missing_plans[col] = fold_plan
        enc = dict(d.get("encoding_plan") or {})
        data_type = str(d.get("data_type") or "").lower()
        # A stale/incomplete preprocessing artifact can omit encoding metadata
        # for a categorical feature. Infer a safe nominal encoding instead of
        # allowing ColumnTransformer to be constructed with zero transformers.
        if data_type in {"categorical", "numeric_categorical"} and not enc:
            enc = {"encoding": "one_hot", "method": "OneHotEncoder", "reason_code": "FOLD_ENCODING_FALLBACK"}
        if enc:
            encoding = enc.get("encoding")
            if encoding == "ordinal":
                categories = (enc.get("categories") if enc.get("reason_code") == "GUIDED_OVERRIDE"
                              else detect_ordinal_order(col, train[col], d.get("data_type")))
                if categories:
                    enc["categories"] = categories
                else:
                    # No defensible order in this fold: use nominal one-hot.
                    enc = {"encoding": "one_hot", "method": "OneHotEncoder", "reason_code": "FOLD_ORDER_UNAVAILABLE"}
            if encoding not in {"one_hot", "ordinal", "frequency"} and data_type in {"categorical", "numeric_categorical"}:
                enc = {"encoding": "one_hot", "method": "OneHotEncoder", "reason_code": "FOLD_ENCODING_FALLBACK"}
            encoding_plans[col] = enc

    retained = [c for c in columns if c in missing_plans or c in generated]
    train = train.loc[:, retained]
    val = val.loc[:, retained]
    numeric = [c for c in numeric if c in retained]
    categorical = [c for c in categorical if c in retained]
    numeric_categorical = [c for c in numeric_categorical if c in retained]
    boolean = [c for c in boolean if c in retained]

    # Fit outlier caps from this fold's training rows only, then apply the same
    # bounds to its validation rows.
    full_caps = recipe.get("outlier_columns") or []
    candidate_caps = fit_iqr_caps(train, numeric)
    caps = {c: b for c, b in candidate_caps.items() if c in full_caps}
    train_capped, _ = cap_outliers(train, caps)
    val_capped, _ = cap_outliers(val, caps)

    # Build and fit an independent preprocessing transformer for this fold.
    if train_capped.shape[1] == 0:
        raise ValueError("M5_FOLD_PREPROCESS_NO_RETAINED_FEATURES: all columns were excluded by fold-local missing-value rules.")
    pipe = build_pipeline(train_capped, numeric, categorical, numeric_categorical,
                          boolean, missing_plans, scaled=(profile == "scaled"),
                          encoding_plans=encoding_plans)
    # Validate the transformer recipe before fitting so malformed/stale column
    # metadata becomes an actionable stage error rather than a NumPy message.
    if not getattr(pipe, "transformers", None):
        raise ValueError("M5_FOLD_PREPROCESS_NO_TRANSFORMERS: retained columns have no supported preprocessing/encoding recipe.")
    try:
        pipe.fit(train_capped)
        tr = pipe.transform(train_capped)
        va = pipe.transform(val_capped)
    except Exception as exc:
        raise ValueError(f"M5_FOLD_PREPROCESS_TRANSFORM_FAILED: {type(exc).__name__}: {exc}") from exc
    if np.asarray(tr).ndim != 2 or np.asarray(tr).shape[1] == 0:
        raise ValueError("M5_FOLD_PREPROCESS_EMPTY_OUTPUT: preprocessing produced zero model features.")
    if np.asarray(va).ndim != 2 or np.asarray(va).shape[1] != np.asarray(tr).shape[1]:
        raise ValueError("M5_FOLD_PREPROCESS_SCHEMA_MISMATCH: train and validation feature matrices differ.")
    try:
        names = [str(n) for n in pipe.get_feature_names_out()]
    except Exception:
        names = [f"feature_{i}" for i in range(np.asarray(tr).shape[1])]
    tr_df = pd.DataFrame(tr, index=X_train.index, columns=names)
    va_df = pd.DataFrame(va, index=X_val.index, columns=names)
    # Preserve generated numeric features by their stable names. They are not
    # transformed by the ColumnTransformer because they are appended to numeric.
    return tr_df, va_df
