import numpy as np
import pandas as pd
import pytest

from app.preprocessing.pipeline_builder import _boolean_to_int, build_pipeline


def test_boolean_to_int_maps_common_text_values():
    values = np.array([["yes"], ["no"], [" TRUE "], ["false"], ["Y"], ["n"], ["1"], ["0"]], dtype=object)
    result = _boolean_to_int(values)
    assert result.shape == values.shape
    assert result[:, 0].tolist() == [1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0]


def test_boolean_to_int_preserves_numeric_and_boolean_values():
    values = np.array([[True], [False], [1], [0], [1.0], [0.0]], dtype=object)
    assert _boolean_to_int(values)[:, 0].tolist() == [1.0, 0.0, 1.0, 0.0, 1.0, 0.0]


def test_boolean_to_int_rejects_unexpected_values_clearly():
    with pytest.raises(ValueError, match="PRE_BOOLEAN_VALUE_UNRECOGNIZED"):
        _boolean_to_int(np.array([["yes"], ["maybe"]], dtype=object))


def test_housing_yes_no_boolean_features_pass_through_pipeline():
    frame = pd.DataFrame({"mainroad": ["yes", "no", "yes", np.nan], "airconditioning": ["no", "yes", "no", "yes"]})
    pipeline = build_pipeline(
        df_train=frame, numeric=[], categorical=[], numeric_categorical=[],
        boolean=["mainroad", "airconditioning"],
        missing_plans={
            "mainroad": {"method": "most_frequent", "indicator": False},
            "airconditioning": {"method": None, "indicator": False},
        },
    )
    transformed = pipeline.fit_transform(frame)
    assert transformed.shape == (4, 2)
    assert set(np.unique(transformed)).issubset({0.0, 1.0})
    assert transformed[0, 0] == 1.0
    assert transformed[1, 0] == 0.0
