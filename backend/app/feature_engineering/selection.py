from __future__ import annotations
from typing import Any, Dict, List

METHODS = [
    {"id": "variance", "name": "Variance Threshold", "family": "filter", "execution": "module4-forward-or-fold", "automatic": "target-blind only when a genuinely constant feature is found"},
    {"id": "univariate", "name": "Univariate Tests (ANOVA-F / F-regression)", "family": "filter", "execution": "module5-cv", "automatic": True},
    {"id": "mutual_information", "name": "Mutual Information", "family": "filter", "execution": "module5-cv", "automatic": True},
    {"id": "correlation", "name": "Correlation / Redundancy Filtering", "family": "filter", "execution": "module5-cv", "automatic": True},
    {"id": "l1", "name": "L1 / Lasso", "family": "embedded", "execution": "module5-cv", "automatic": True},
    {"id": "tree_importance", "name": "Tree-based Importance", "family": "embedded", "execution": "module5-cv", "automatic": True},
    {"id": "rfe", "name": "Recursive Feature Elimination", "family": "wrapper", "execution": "module5-cv", "automatic": True},
    {"id": "rfecv", "name": "RFECV", "family": "wrapper", "execution": "module5-cv", "automatic": True},
    {"id": "sequential", "name": "Sequential Forward / Backward Selection", "family": "wrapper", "execution": "module5-cv", "automatic": True},
]


def selector_capability_report() -> List[Dict[str, Any]]:
    return METHODS


def build_compact_spec(features: List[str], n_rows: int) -> Dict[str, Any]:
    """Describe a fold-local supervised selection candidate.

    Selection is offered for ordinary tabular datasets too; it is not restricted
    to very wide datasets. The full Baseline/Engineered candidates remain in M5
    so CV can decide whether reducing features actually helps.
    """
    n_features = len(features)
    enabled = n_features >= 4 and n_rows >= 60
    min_features = min(2, n_features)
    max_features_ratio = 0.70
    return {
        "kind": "selector_based",
        "enabled": enabled,
        "fit_scope": "inside_cross_validation",
        "pipeline_spec": [
            {"step": "redundancy_prune", "params": {"threshold": 0.98, "measure": "spearman", "representative": "fold_training_evidence"}},
            {"step": "mi_null_selector", "params": {
                "n_shuffles": 10,
                "quantile": 0.95,
                "min_features": min_features,
                "max_features_ratio": max_features_ratio,
                "group_aware": False,
            }},
        ] if enabled else [],
        "n_features_upper_bound": n_features,
        "reason": (
            "A supervised feature-selection candidate is evaluated inside every Module 5 CV training fold. "
            "The selector removes constant/redundant features, tests mutual information against a shuffled-target null, "
            "and caps the selected set at 70% of available inputs. Full-feature candidates remain available for fair CV comparison."
            if enabled else
            "At least four usable features and 60 training rows are required for a meaningful automatic selection candidate; "
            "the full feature set is retained for evaluation."
        ),
    }
