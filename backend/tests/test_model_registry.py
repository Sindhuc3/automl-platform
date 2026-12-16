from app.model_selection.algorithm_registry import list_algorithms
from app.model_selection.model_factory import build_estimator


def test_classification_registry_has_expected_algorithms():
    ids = [s.algorithm_id for s in list_algorithms("classification")]
    assert ids == [
        "logistic_regression", "naive_bayes", "decision_tree", "random_forest",
        "extra_trees", "gradient_boosting", "xgboost", "lightgbm", "catboost", "svm", "knn",
    ]


def test_regression_registry_has_expected_algorithms():
    ids = [s.algorithm_id for s in list_algorithms("regression")]
    assert ids == [
        "linear_regression", "ridge", "lasso", "elastic_net", "decision_tree",
        "random_forest", "extra_trees", "gradient_boosting", "xgboost", "lightgbm",
        "catboost", "svr", "knn",
    ]


def test_factories_build_fresh_estimators():
    from app.model_selection.eligibility import library_available
    for spec in list_algorithms("classification") + list_algorithms("regression"):
        if not library_available(spec.algorithm_id):
            continue  # optional boosting library not installed on this machine
        a = build_estimator(spec)
        b = build_estimator(spec)
        assert type(a) is type(b)
        assert a is not b


def test_missing_optional_library_is_skipped_not_fatal(monkeypatch=None):
    from app.model_selection import eligibility
    from app.model_selection.algorithm_registry import get_algorithm
    spec = get_algorithm("xgboost", "classification")
    original = eligibility.library_available
    eligibility.library_available = lambda _id: False
    try:
        result = eligibility.check_eligibility(spec, {"n_rows": 100, "n_features": 5})
    finally:
        eligibility.library_available = original
    assert result.eligible is False
    assert "not installed" in " ".join(result.reasons)
