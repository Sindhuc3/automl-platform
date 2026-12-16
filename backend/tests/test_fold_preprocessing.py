import numpy as np
import pandas as pd

from app.model_selection.cv.fold_preprocessing import transform_fold


def test_generated_ratio_relearns_parent_fill_values_in_each_fold():
    recipe={
        'column_decisions':[{'column':c,'action':'use','data_type':'numeric','missing_plan':{}}
                            for c in ['amount','qty']],
        'outlier_columns':[], 'generated_features':['ratio'],
        'generated_records':[{'name':'ratio','transform':'safe_ratio','parents':['amount','qty']}],
    }
    train=pd.DataFrame({'amount':[10.,30.,np.nan],'qty':[2.,3.,2.],'ratio':[999.,999.,999.]})
    val=pd.DataFrame({'amount':[1000.,np.nan],'qty':[2.,2.],'ratio':[999.,999.]})
    tr,va=transform_fold(train,val,recipe,'plain')
    assert np.allclose(tr['ratio'],[5.,10.,10.])
    assert np.allclose(va['ratio'],[500.,10.])


def test_guided_ordinal_category_order_is_preserved_in_cv():
    recipe={'column_decisions':[{
        'column':'priority','action':'use','data_type':'categorical',
        'missing_plan':{},
        'encoding_plan':{'encoding':'ordinal','categories':['high','low','medium'],'reason_code':'GUIDED_OVERRIDE'},
    }], 'generated_features':[], 'outlier_columns':[]}
    tr,va=transform_fold(pd.DataFrame({'priority':['high','low','medium','high']}),
                         pd.DataFrame({'priority':['high']}),recipe,'plain')
    assert tr['priority'].tolist()==[0.,1.,2.,0.]
    assert va['priority'].iloc[0]==0.


def _recipe():
    return {
        "column_decisions": [
            {
                "column": "amount",
                "action": "use",
                "data_type": "numeric",
                "missing_plan": {
                    "method": "mean",
                    "indicator": False,
                    "reason_code": "SYMMETRIC_NUMERIC_MEAN",
                },
            },
            {
                "column": "kind",
                "action": "use",
                "data_type": "categorical",
                "missing_plan": {
                    "method": "most_frequent",
                    "indicator": False,
                    "reason_code": "CATEGORICAL_MISSINGNESS",
                },
                "encoding_plan": {"encoding": "one_hot", "method": "OneHotEncoder"},
            },
        ],
        "outlier_columns": [],
        "generated_features": [],
    }


def test_fold_preprocessing_fit_is_independent_of_validation_values():
    X_train = pd.DataFrame({
        "amount": [1.0, 3.0, np.nan, 5.0],
        "kind": ["a", "a", "b", "b"],
    })
    X_val_a = pd.DataFrame({"amount": [100.0], "kind": ["a"]})
    X_val_b = pd.DataFrame({"amount": [100000.0], "kind": ["unseen-category"]})

    train_a, val_a = transform_fold(X_train, X_val_a, _recipe(), "plain")
    train_b, val_b = transform_fold(X_train, X_val_b, _recipe(), "plain")

    # Validation values/categories must not change anything learned from the
    # fold's training partition.
    pd.testing.assert_frame_equal(train_a, train_b)
    assert list(val_a.columns) == list(val_b.columns)
    assert len(val_b) == 1


def test_fold_preprocessing_imputation_uses_fold_training_mean():
    X_train = pd.DataFrame({"amount": [2.0, 4.0, np.nan, 6.0], "kind": ["x", "x", "y", "y"]})
    X_val = pd.DataFrame({"amount": [999.0], "kind": ["new"]})
    train, val = transform_fold(X_train, X_val, _recipe(), "plain")

    # Numeric feature is first in this recipe; the missing training value is
    # imputed with mean(2,4,6)=4, not influenced by validation's 999.
    assert np.isclose(float(train.loc[2, "amount"]), 4.0)
    assert np.isclose(float(val.loc[0, "amount"]), 999.0)


def test_fold_preprocessing_infers_missing_categorical_encoding_metadata():
    recipe = {
        "column_decisions": [
            {
                "column": "kind",
                "action": "use",
                "data_type": "categorical",
                "missing_plan": {"method": "most_frequent", "indicator": False},
                # Simulate a legacy/incomplete persisted recipe.
                "encoding_plan": {},
            }
        ],
        "outlier_columns": [],
        "generated_features": [],
    }
    X_train = pd.DataFrame({"kind": ["a", "b", "a", "c"]})
    X_val = pd.DataFrame({"kind": ["new"]})
    train, val = transform_fold(X_train, X_val, recipe, "plain")

    assert train.shape[1] >= 1
    assert list(train.columns) == list(val.columns)
    assert len(val) == 1


def test_fold_preprocessing_reports_empty_fold_features_clearly():
    recipe = {
        "column_decisions": [
            {
                "column": "mostly_missing",
                "action": "use",
                "data_type": "numeric",
                "missing_plan": {"method": None, "indicator": False},
            }
        ],
        "outlier_columns": [],
        "generated_features": [],
    }
    X_train = pd.DataFrame({"mostly_missing": [np.nan, np.nan, np.nan]})
    X_val = pd.DataFrame({"mostly_missing": [1.0]})
    try:
        transform_fold(X_train, X_val, recipe, "plain")
    except ValueError as exc:
        assert "M5_FOLD_PREPROCESS" in str(exc)
    else:
        raise AssertionError("Expected a clear empty-feature preprocessing error")
