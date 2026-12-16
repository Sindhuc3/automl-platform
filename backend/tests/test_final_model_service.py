import numpy as np
import pandas as pd
import pytest

pytest.importorskip("pymongo")

from app.services.final_model_service import _fit_feature_recipe, _resolve_m7_feature_recipe


def test_final_training_static_feature_recipe_fits_scaler_on_training_only():
    train = pd.DataFrame({"a": [1.0, 2.0, 3.0, 4.0], "b": [10.0, 20.0, 30.0, 40.0]})
    test = pd.DataFrame({"a": [100.0, 200.0], "b": [1000.0, 2000.0]})
    y = pd.Series([0, 0, 1, 1])
    train_out, test_out, recipe = _fit_feature_recipe(
        train, test, y,
        {"columns": ["a", "b"], "scale_columns": ["b"]},
        "classification",
    )
    assert list(train_out.columns) == ["a", "b"]
    assert list(test_out.columns) == ["a", "b"]
    # Test values are transformed with the training-fitted scaler, not fitted on test.
    assert train_out["b"].mean() == 0
    assert test_out["b"].mean() > 10
    assert recipe["scale_columns"] == ["b"]


def test_final_training_compact_recipe_fits_selector_on_training_partition():
    rng = np.random.default_rng(42)
    X = pd.DataFrame(rng.normal(size=(40, 7)), columns=[f"f{i}" for i in range(7)])
    y = pd.Series((X["f0"] + X["f1"] > 0).astype(int))
    train_out, test_out, recipe = _fit_feature_recipe(
        X.iloc[:32].copy(), X.iloc[32:].copy(), y.iloc[:32].copy(),
        {
            "selector": "compact", "task": "classification",
            "correlation_threshold": 0.98, "n_shuffles": 2,
            "null_quantile": 0.95, "min_features": 3, "random_state": 42,
        },
        "classification",
    )
    assert len(train_out) == 32
    assert len(test_out) == 8
    assert list(train_out.columns) == list(test_out.columns)
    assert recipe["kind"] == "compact_selector"
    assert recipe["selected_features"] == list(train_out.columns)


def test_m7_resolves_m5_source_columns_to_m3_encoded_columns():
    pre = {
        "report": {
            "feature_mapping": {
                "plain": [
                    {"source_column": "Age", "feature_name": "Age"},
                    {"source_column": "Sex", "feature_name": "Sex_female"},
                    {"source_column": "Sex", "feature_name": "Sex_male"},
                    {"source_column": "Pclass", "feature_name": "Pclass"},
                ]
            }
        }
    }
    recipe = {"feature_set_id": "G", "source_columns": ["Age", "Sex", "Pclass"], "scale_columns": []}
    resolved = _resolve_m7_feature_recipe(
        recipe, pre, "plain", ["Age", "Sex_female", "Sex_male", "Pclass", "__target__"]
    )
    assert resolved["columns"] == ["Age", "Sex_female", "Sex_male", "Pclass"]


def test_m7_keeps_generated_columns_and_resolves_encoded_sources_in_recipe_order():
    pre = {"report": {"feature_mapping": {"plain": [
        {"source_column": "Sex", "feature_name": "Sex_female"},
        {"source_column": "Sex", "feature_name": "Sex_male"},
    ]}}}
    recipe = {"source_columns": ["missing_count", "Sex"], "generated_columns": ["missing_count"]}
    resolved = _resolve_m7_feature_recipe(
        recipe, pre, "plain", ["Sex_female", "Sex_male", "missing_count"]
    )
    assert resolved["columns"] == ["missing_count", "Sex_female", "Sex_male"]

def test_m7_reports_unresolvable_selected_source_feature():
    with pytest.raises(ValueError, match="M7_FEATURE_RECIPE_TRANSLATION_FAILED"):
        _resolve_m7_feature_recipe(
            {"source_columns": ["not_available"]},
            {"report": {"feature_mapping": {"plain": []}}},
            "plain", ["Age"]
        )
