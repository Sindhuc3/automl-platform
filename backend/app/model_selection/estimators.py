"""Thread-pinned HistGradientBoosting estimators.

scikit-learn's HistGradientBoosting parallelises with OpenMP across *all* cores
and has no ``n_jobs`` argument. On a shared/busy server (or alongside other
single-threaded work) OpenMP threads can stall each other and a fit that should
take a second takes a minute. Every other M5/M6 model is pinned to ``n_jobs=1``,
so these subclasses pin HGB the same way for predictable run times.
"""
from __future__ import annotations

from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits


def _pinned(method_name):
    def wrapper(self, *args, **kwargs):
        with threadpool_limits(limits=1, user_api="openmp"):
            return getattr(super(type(self), self), method_name)(*args, **kwargs)
    wrapper.__name__ = method_name
    return wrapper


class PinnedHGBClassifier(HistGradientBoostingClassifier):
    fit = _pinned("fit")
    predict = _pinned("predict")
    predict_proba = _pinned("predict_proba")


class PinnedHGBRegressor(HistGradientBoostingRegressor):
    fit = _pinned("fit")
    predict = _pinned("predict")
