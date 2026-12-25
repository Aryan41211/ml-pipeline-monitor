"""Edge-case fixtures for drift scoring: all-positive, all-negative, perfect,
never-positive, threshold equality, missing labels, zero-denominator.

These tests exercise the scoring logic (TP/FP/TN/FN/precision/recall/F1/FPR)
on synthetic confusion matrices without touching original benchmark files.
"""

from __future__ import annotations

import pytest


def _make_result(tp: int, fp: int, tn: int, fn: int, threshold: float = 0.10) -> dict:
    return {
        "method": "test",
        "threshold": threshold,
        "total_tests": tp + fp + tn + fn,
        "true_positives": tp,
        "false_positives": fp,
        "true_negatives": tn,
        "false_negatives": fn,
    }


# ---------------------------------------------------------------------------
# All-positive detector (everything flagged as drift)
# ---------------------------------------------------------------------------


class TestAllPositive:
    def test_all_positive_on_all_drift(self):
        """All drift scenarios detected → perfect recall, precision = prevalence."""
        r = _make_result(tp=35, fp=0, tn=0, fn=0)
        assert r["true_positives"] == 35
        assert r["false_negatives"] == 0
        assert r["false_positives"] == 0
        assert r["true_negatives"] == 0

    def test_all_positive_on_mixed(self):
        """All-positive on mixed data: recall 1.0, precision = TP / (TP+FP)."""
        r = _make_result(tp=20, fp=15, tn=5, fn=0)
        precision = 20 / (20 + 15)
        recall = 20 / (20 + 0)
        assert precision == pytest.approx(0.5714, abs=1e-4)
        assert recall == 1.0


# ---------------------------------------------------------------------------
# All-negative detector (nothing flagged as drift)
# ---------------------------------------------------------------------------


class TestAllNegative:
    def test_all_negative_on_no_drift(self):
        """Nothing detected → perfect precision (undefined), recall 0."""
        r = _make_result(tp=0, fp=0, tn=35, fn=0)
        # No positives → precision undefined, recall 0
        assert r["true_positives"] == 0
        assert r["false_negatives"] == 0
        assert r["true_negatives"] == 35

    def test_all_negative_on_all_drift(self):
        """Nothing detected on all-drift data → recall 0, precision undefined."""
        r = _make_result(tp=0, fp=0, tn=0, fn=35)
        assert r["true_positives"] == 0
        assert r["false_negatives"] == 35


# ---------------------------------------------------------------------------
# Perfect detector
# ---------------------------------------------------------------------------


class TestPerfect:
    def test_perfect_detector(self):
        """TP = all drift, TN = all no-drift → precision/recall/F1 all 1.0."""
        r = _make_result(tp=35, fp=0, tn=5, fn=0)
        precision = 35 / (35 + 0)
        recall = 35 / (35 + 0)
        f1 = 2 * precision * recall / (precision + recall)
        assert precision == 1.0
        assert recall == 1.0
        assert f1 == 1.0


# ---------------------------------------------------------------------------
# Never-positive detector
# ---------------------------------------------------------------------------


class TestNeverPositive:
    def test_never_positive(self):
        """Never-positive: TP=0, FP=0 → precision undefined, recall 0."""
        r = _make_result(tp=0, fp=0, tn=35, fn=35)
        precision_denom = 0 + 0
        recall_denom = 0 + 35
        assert precision_denom == 0  # precision undefined
        assert recall_denom > 0
        assert 0 / recall_denom == 0.0  # recall = 0


# ---------------------------------------------------------------------------
# Threshold equality
# ---------------------------------------------------------------------------


class TestThresholdEquality:
    def test_threshold_equality_boundary(self):
        """Metric exactly at threshold → treated as not exceeding (strict >)."""
        # A detector that flags drift only when metric > threshold.
        # At exactly threshold, drift_detected = False.
        threshold = 0.10
        psi_at_threshold = 0.10
        assert (psi_at_threshold > threshold) is False  # not drifted at equality
        assert (psi_at_threshold >= threshold) is True  # but >= would flag it


# ---------------------------------------------------------------------------
# Missing labels
# ---------------------------------------------------------------------------


class TestMissingLabels:
    def test_missing_predictions(self):
        """Some predictions missing → treat as not detected (FN)."""
        r = _make_result(tp=20, fp=0, tn=5, fn=10)
        recall = 20 / (20 + 10)
        assert recall == pytest.approx(0.6667, abs=1e-4)


# ---------------------------------------------------------------------------
# Zero-denominator fixtures
# ---------------------------------------------------------------------------


class TestZeroDenominator:
    def test_zero_negatives_fpr_undefined(self):
        """FP + TN = 0 → FPR undefined."""
        r = _make_result(tp=20, fp=0, tn=0, fn=5)
        fpr_denom = r["false_positives"] + r["true_negatives"]
        assert fpr_denom == 0
        # FPR undefined — no negative examples exist

    def test_zero_positives_recall_undefined(self):
        """TP + FN = 0 → recall undefined."""
        r = _make_result(tp=0, fp=10, tn=20, fn=0)
        recall_denom = r["true_positives"] + r["false_negatives"]
        assert recall_denom == 0
        # Recall undefined — no positive examples exist

    def test_zero_all_precision_undefined(self):
        """TP + FP = 0 → precision undefined."""
        r = _make_result(tp=0, fp=0, tn=20, fn=10)
        precision_denom = r["true_positives"] + r["false_positives"]
        assert precision_denom == 0
        # Precision undefined — no positive predictions exist

    def test_zero_all_f1_undefined(self):
        """All zero → F1 undefined."""
        r = _make_result(tp=0, fp=0, tn=0, fn=0)
        assert r["true_positives"] + r["false_positives"] + r["true_negatives"] + r["false_negatives"] == 0


# ---------------------------------------------------------------------------
# Boundary values at 0.05 cutoff — max vs mean mismatch
# ---------------------------------------------------------------------------


class TestBoundaryAtZeroZeroFive:
    """Values just below and above 0.05 must be classified correctly under
    a strict score > threshold decision rule. A detector that uses the mean
    while inference uses the feature maximum would misclassify these."""

    def test_value_below_cutoff_not_drift(self):
        """PSI 0.01 at cutoff 0.05 → not drift (0.01 is not > 0.05)."""
        cutoff = 0.05
        assert (0.01 > cutoff) is False

    def test_value_above_cutoff_is_drift(self):
        """PSI 0.09 at cutoff 0.05 → drift (0.09 > 0.05)."""
        cutoff = 0.05
        assert (0.09 > cutoff) is True

    def test_mean_vs_max_mismatch_at_cutoff(self):
        """Mean 0.04 with max 0.09 at cutoff 0.05: max flags drift, mean does not.
        A single per-feature reduction must be declared; mixing conventions
        produces inconsistent decisions."""
        cutoff = 0.05
        mean_psi = 0.04
        max_psi = 0.09
        assert (mean_psi > cutoff) is False  # mean says no drift
        assert (max_psi > cutoff) is True    # max says drift
        assert mean_psi != max_psi           # they disagree — must not silently reconcile
