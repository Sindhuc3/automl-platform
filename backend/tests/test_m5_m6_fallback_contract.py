"""Regression checks for M5's explicit automatic promotion fallback."""
import pytest
from app.model_selection.hpo.hpo_service import _candidate_lookup


def _screening(*, fallback_id=None, guardrail=True):
    candidate = {
        "candidate_id": "candidate-A", "status": "success", "mean_primary": 0.4,
        "guardrail_pass": guardrail, "baseline_evidence": {"beats_baseline": False},
        "within_one_se_of_best": False, "promotion_fallback": bool(fallback_id),
    }
    return {
        "candidates": [candidate], "eligible_for_hpo": ["candidate-A"],
        "m6_handoff": {"promotion_fallback_candidate_id": fallback_id},
    }


def test_explicit_cv_valid_fallback_reaches_m6():
    assert _candidate_lookup(_screening(fallback_id="candidate-A"))[0]["candidate_id"] == "candidate-A"


def test_unsupported_fallback_is_rejected():
    with pytest.raises(ValueError, match="M6_INVALID_M5_PROMOTION"):
        _candidate_lookup(_screening())


def test_fallback_cannot_bypass_cv_guardrail():
    with pytest.raises(ValueError, match="M6_INVALID_M5_PROMOTION"):
        _candidate_lookup(_screening(fallback_id="candidate-A", guardrail=False))
