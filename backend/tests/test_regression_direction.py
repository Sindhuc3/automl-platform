"""Regression error metrics are stored negated, so ranking must treat higher as better."""
from app.model_selection.hpo.hpo_service import _direction
from app.model_selection.arbiter.selection_arbiter import _metric_direction
from app.model_selection.screening_service import _rank_candidates as rank_candidates


def test_error_metrics_are_maximised_after_negation():
    assert _direction("rmse") == "maximize"
    assert _direction("mae") == "maximize"
    assert _metric_direction("rmse") == "maximize"


def test_log_loss_is_still_minimised():
    assert _direction("log_loss") == "minimize"


def test_best_regression_candidate_has_smallest_error():
    candidates = [
        {"candidate_id": "svr", "task": "regression", "primary_metric": "rmse", "status": "success", "mean_primary": -25.7, "corrected_se": 1.0},
        {"candidate_id": "ridge", "task": "regression", "primary_metric": "rmse", "status": "success", "mean_primary": -8.9, "corrected_se": 0.2},
    ]
    ordered = rank_candidates(candidates)
    assert ordered[0]["candidate_id"] == "ridge"
