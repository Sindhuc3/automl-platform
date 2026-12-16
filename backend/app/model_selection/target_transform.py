"""Skew-aware target handling for regression.

Right-skewed, non-negative targets (prices, counts, durations, sales...) are
a very common reason regression R2 stalls: squared-error models spend their
capacity on a few huge values. Fitting on log1p(y) and mapping predictions back
with expm1 usually helps a lot on such data.

The decision is made inside ``fit`` from the *training* target only, so it is
leakage-free in cross-validation, and the wrapper is a normal scikit-learn
estimator: predictions always come back in the original target scale, so every
downstream metric, report and saved model keeps working unchanged.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin, clone

SKEW_THRESHOLD = 1.0


class SkewAwareRegressor(BaseEstimator, RegressorMixin):
    """Wrap a regressor; fit on log1p(y) when the training target warrants it.

    mode: "auto" -> log1p if y >= 0 everywhere and skew(y) > SKEW_THRESHOLD
          "log"  -> log1p whenever y >= 0 (otherwise identity)
          "none" -> never transform
    """

    def __init__(self, estimator=None, mode: str = "auto"):
        self.estimator = estimator
        self.mode = mode

    def _use_log(self, y) -> bool:
        if self.mode == "none":
            return False
        y = np.asarray(y, dtype=float)
        if y.size < 3 or not np.all(np.isfinite(y)) or y.min() < 0:
            return False
        if self.mode == "log":
            return True
        return float(pd.Series(y).skew()) > SKEW_THRESHOLD

    def fit(self, X, y, **fit_params):
        y_arr = np.asarray(y, dtype=float)
        self.log_target_ = self._use_log(y_arr)
        self.estimator_ = clone(self.estimator)
        self.estimator_.fit(X, np.log1p(y_arr) if self.log_target_ else y_arr, **fit_params)
        if hasattr(self.estimator_, "n_features_in_"):
            self.n_features_in_ = self.estimator_.n_features_in_
        if hasattr(X, "columns"):
            self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        return self

    def predict(self, X):
        pred = np.asarray(self.estimator_.predict(X), dtype=float)
        return np.clip(np.expm1(pred), 0, None) if self.log_target_ else pred
