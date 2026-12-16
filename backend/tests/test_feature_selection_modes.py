import numpy as np
import pandas as pd

from app.model_selection.screening_service import (
    ScreeningConfig,
    run_screening,
    select_hpo_candidates,
)


def _data():
    rng = np.random.default_rng(2026)
    n = 180
    a = rng.normal(size=n)
    b = rng.normal(size=n)
    y = 4 * a - 2 * b + rng.normal(scale=0.2, size=n)
    X = pd.DataFrame({
        "signal_a": a,
        "signal_b": b,
        **{f"noise_{i}": rng.normal(size=n) for i in range(1, 7)},
    })
    return X, pd.Series(y)


def test_automatic_mode_evaluates_fold_local_selected_feature_candidate():
    X, y = _data()
    full = list(X.columns)
    sets = [
        {"feature_set_id": "A", "columns": full},
        {"feature_set_id": "C", "selector": "compact", "task": "regression",
         "columns": full, "min_features": 2, "max_features_ratio": 0.70,
         "n_shuffles": 5, "null_quantile": 0.95, "random_state": 42},
    ]
    result = run_screening(
        X, y, task="regression", algorithm_ids=["ridge"], feature_sets=sets,
        config=ScreeningConfig(requested_splits=3, requested_repeats=1,
                               max_fits=12, max_candidates=8,
                               global_budget_seconds=60),
    )
    selected_candidate = next(c for c in result["candidates"] if c["feature_set_id"] == "C")
    evidence = selected_candidate["feature_selection_evidence"]
    assert evidence["fit_scope"] == "each_cv_training_fold_only"
    assert evidence["selection_reduced_features"] is True
    assert evidence["mean_selected_features"] < evidence["n_input_features"]


def test_guided_mode_keeps_user_selected_feature_subset_and_guardrail_policy():
    X, y = _data()
    user_features = list(X.columns[:4])
    result = run_screening(
        X, y, task="regression", algorithm_ids=["ridge"],
        feature_sets=[{"feature_set_id": "G", "columns": user_features}],
        config=ScreeningConfig(requested_splits=3, requested_repeats=1,
                               max_fits=8, max_candidates=4,
                               global_budget_seconds=60),
    )
    candidate = result["candidates"][0]
    assert candidate["status"] == "success"
    assert all(f["n_features_out"] == len(user_features)
               for f in candidate["fold_results"] if f["status"] == "success")
    pool, shortlist = select_hpo_candidates([candidate], guided_mode=True, max_hpo_candidates=2)
    assert candidate in pool
    assert candidate in shortlist
