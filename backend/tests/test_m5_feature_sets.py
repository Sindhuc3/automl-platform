import numpy as np
import pandas as pd

from app.model_selection.cv.feature_sets import CompactFeatureSelector


def test_compact_selector_is_fit_only_on_training_fold():
    rng = np.random.default_rng(42)
    y = np.array([0, 1] * 40)
    X = pd.DataFrame({
        "signal": y + rng.normal(0, 0.1, 80),
        "duplicate_signal": y + rng.normal(0, 0.1, 80),
        "noise": rng.normal(0, 1, 80),
        "constant": 1.0,
    })

    selector = CompactFeatureSelector(
        correlation_threshold=0.98,
        n_shuffles=2,
        null_quantile=0.95,
        min_features=2,
        random_state=42,
    )
    selector.fit(X.iloc[:60], y[:60])
    transformed = selector.transform(X.iloc[60:])
    assert transformed.shape[0] == 20
    assert transformed.shape[1] >= 1
    assert "constant" not in selector.selected_features_
    assert set(selector.get_feature_names_out()).issubset(set(X.columns))


def test_compact_selector_executes_and_is_fold_local():
    import pandas as pd
    from app.model_selection.cv.feature_sets import CompactFeatureSelector
    from app.model_selection.cv.fold_runner import _prepare_feature_set

    X = pd.DataFrame({
        "a": [0, 1, 2, 3, 4, 5, 6, 7],
        "b": [0, 1, 2, 3, 4, 5, 6, 7],
        "c": [1, 0, 1, 0, 1, 0, 1, 0],
        "d": [7, 6, 5, 4, 3, 2, 1, 0],
        "e": [2, 3, 1, 4, 0, 5, 2, 6],
    })
    y = pd.Series([0, 1, 0, 1, 0, 1, 0, 1])
    recipe = {
        "selector": "compact",
        "task": "classification",
        "correlation_threshold": 0.98,
        "n_shuffles": 2,
        "null_quantile": 0.95,
        "min_features": 2,
        "random_state": 42,
        "columns": list(X.columns),
    }
    train_out, val_out, n_out, names = _prepare_feature_set(
        recipe, X.iloc[:6], X.iloc[6:], y.iloc[:6]
    )
    assert n_out >= 2
    assert len(names) == n_out
    assert list(train_out.columns) == names
    assert list(val_out.columns) == names


def test_compact_selector_reduces_features_and_reports_fold_local_evidence():
    rng = np.random.default_rng(123)
    n = 240
    signal_a = rng.normal(size=n)
    signal_b = rng.normal(size=n)
    y = 3.0 * signal_a - 2.0 * signal_b + rng.normal(scale=0.15, size=n)
    X = pd.DataFrame({
        "signal_a": signal_a,
        "signal_b": signal_b,
        "noise_1": rng.normal(size=n),
        "noise_2": rng.normal(size=n),
        "noise_3": rng.normal(size=n),
        "noise_4": rng.normal(size=n),
        "noise_5": rng.normal(size=n),
        "noise_6": rng.normal(size=n),
        "constant": 1.0,
    })
    selector = CompactFeatureSelector(
        task="regression", n_shuffles=8, null_quantile=0.95,
        min_features=2, max_features_ratio=0.70, random_state=123,
    ).fit(X, y)
    selected = selector.transform(X)
    assert 1 <= selected.shape[1] < X.shape[1]
    assert selected.shape[1] <= int(np.floor(8 * 0.70))
    assert "constant" not in selector.selected_features_
    assert selector.selection_diagnostics_["n_selected_features"] == selected.shape[1]


def test_selection_candidate_is_enabled_for_normal_tabular_datasets():
    from app.feature_engineering.selection import build_compact_spec
    spec = build_compact_spec([f"feature_{i}" for i in range(12)], 545)
    assert spec["enabled"] is True
    params = spec["pipeline_spec"][1]["params"]
    assert params["min_features"] == 2
    assert params["max_features_ratio"] < 1.0
    assert params["n_shuffles"] >= 5


def test_selection_candidate_skips_tiny_feature_spaces():
    from app.feature_engineering.selection import build_compact_spec
    assert build_compact_spec(["a", "b", "c"], 500)["enabled"] is False
    assert build_compact_spec([f"f{i}" for i in range(8)], 40)["enabled"] is False
