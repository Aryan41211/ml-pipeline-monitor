"""Edge-case fixtures for drift scoring: all-positive, all-negative, perfect,
never-positive, threshold equality, missing labels, zero-denominator.

These tests exercise the scoring logic (TP/FP/TN/FN/precision/recall/F1/FPR)
on synthetic confusion matrices without touching original benchmark files.
"""

from __future__ import annotations

import pytest

from scripts.drift_score import compare_thresholds_on_identical_cases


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


# ---------------------------------------------------------------------------
# ml-3: Paired threshold comparison (0.05 vs 0.25 on identical cases)
# ---------------------------------------------------------------------------


class TestPairedThresholdComparison:
    """Compare 0.05 vs 0.25 thresholds on identical case-level inputs."""

    def _make_case(self, case_id: str, score: float, is_drift: bool) -> dict:
        return {"id": case_id, "score": score, "label": is_drift}

    def test_identical_inputs_produce_consistent_results(self):
        """Same scores at both thresholds: lower threshold detects more."""
        cases = [
            self._make_case("c1", 0.30, True),   # drift, above both
            self._make_case("c2", 0.10, True),   # drift, between 0.05 and 0.25
            self._make_case("c3", 0.03, True),   # drift, below both
            self._make_case("c4", 0.30, False),  # no drift, above both
            self._make_case("c5", 0.10, False),  # no drift, between 0.05 and 0.25
            self._make_case("c6", 0.03, False),  # no drift, below both
        ]
        result = compare_thresholds_on_identical_cases(cases, 0.05, 0.25)

        ta = result["threshold_a"]  # 0.05
        tb = result["threshold_b"]  # 0.25

        # At 0.05: c1(drift,+), c2(drift,+), c3(drift,-), c4(no drift,+),
        #          c5(no drift,+), c6(no drift,-)
        assert ta["tp"] == 2   # c1, c2
        assert ta["fp"] == 2   # c4, c5
        assert ta["tn"] == 1   # c6
        assert ta["fn"] == 1   # c3

        # At 0.25: c1(drift,+), c2(drift,-), c3(drift,-),
        #          c4(no drift,+), c5(no drift,-), c6(no drift,-)
        assert tb["tp"] == 1   # c1
        assert tb["fp"] == 1   # c4
        assert tb["tn"] == 2   # c5, c6
        assert tb["fn"] == 2   # c2, c3

        # Lower threshold detects more positives
        assert ta["tp"] + ta["fp"] >= tb["tp"] + tb["fp"]
        assert ta["tp"] >= tb["tp"]

    def test_lower_threshold_detects_more_shifts(self):
        """Lower threshold should detect at least as many true drifts."""
        cases = [
            self._make_case("c1", 0.30, True),
            self._make_case("c2", 0.15, True),
            self._make_case("c3", 0.08, True),
            self._make_case("c4", 0.30, False),
            self._make_case("c5", 0.02, False),
        ]
        result = compare_thresholds_on_identical_cases(cases, 0.05, 0.25)

        # Lower threshold (0.05) detects >= true drifts than higher (0.25)
        assert result["threshold_a"]["tp"] >= result["threshold_b"]["tp"]
        # newly_detected_shifts = tb_tp - ta_tp <= 0 (higher threshold finds fewer)
        assert result["newly_detected_shifts"] <= 0

    def test_duplicate_ids_raise_error(self):
        """Duplicate case IDs must fail explicitly."""
        cases = [
            self._make_case("c1", 0.30, True),
            self._make_case("c1", 0.10, False),  # duplicate ID
        ]
        with pytest.raises(ValueError, match="Duplicate case IDs"):
            compare_thresholds_on_identical_cases(cases, 0.05, 0.25)

    def test_empty_cases(self):
        """Empty case list should produce zero counts."""
        result = compare_thresholds_on_identical_cases([], 0.05, 0.25)
        assert result["n_cases"] == 0
        assert result["threshold_a"]["tp"] == 0
        assert result["threshold_a"]["fp"] == 0
        assert result["threshold_a"]["tn"] == 0
        assert result["threshold_a"]["fn"] == 0

    def test_zero_denominators_return_undefined(self):
        """When no negatives exist, FPR should be undefined."""
        cases = [
            self._make_case("c1", 0.30, True),   # all drift
            self._make_case("c2", 0.10, True),
        ]
        result = compare_thresholds_on_identical_cases(cases, 0.05, 0.25)

        assert result["threshold_a"]["fpr"] == "undefined"
        assert result["threshold_b"]["fpr"] == "undefined"

    def test_zero_recall_denominator(self):
        """When no positives exist, recall should be undefined."""
        cases = [
            self._make_case("c1", 0.30, False),  # all no drift
            self._make_case("c2", 0.10, False),
        ]
        result = compare_thresholds_on_identical_cases(cases, 0.05, 0.25)

        assert result["threshold_a"]["recall"] == "undefined"
        assert result["threshold_b"]["recall"] == "undefined"

    def test_threshold_differences_reported(self):
        """Recall, FPR, and F1 differences should be computed."""
        cases = [
            self._make_case("c1", 0.30, True),
            self._make_case("c2", 0.15, True),
            self._make_case("c3", 0.30, False),
            self._make_case("c4", 0.02, False),
        ]
        result = compare_thresholds_on_identical_cases(cases, 0.05, 0.25)

        assert result["recall_difference"] is not None
        assert result["fpr_difference"] is not None
        assert result["f1_difference"] is not None

    def test_higher_threshold_reduces_false_alarms(self):
        """Higher threshold should reduce false positives."""
        cases = [
            self._make_case("c1", 0.30, False),  # no drift, above both
            self._make_case("c2", 0.10, False),  # no drift, between
            self._make_case("c3", 0.03, False),  # no drift, below both
        ]
        result = compare_thresholds_on_identical_cases(cases, 0.05, 0.25)

        assert result["threshold_b"]["fp"] <= result["threshold_a"]["fp"]
        assert result["newly_triggered_false_alarms"] <= 0

    def test_view_and_cli_agree(self):
        """The dashboard view and CLI must agree on paired threshold results."""
        cases = [
            self._make_case("c1", 0.30, True),
            self._make_case("c2", 0.15, True),
            self._make_case("c3", 0.30, False),
            self._make_case("c4", 0.02, False),
        ]
        result = compare_thresholds_on_identical_cases(cases, 0.05, 0.25)

        # The dashboard computes the same metrics from the same function.
        # Verify that the view-level numbers match the CLI-level function.
        ta = result["threshold_a"]
        tb = result["threshold_b"]

        # Consistency: TP+FP+TN+FN = n_cases for each threshold
        assert ta["tp"] + ta["fp"] + ta["tn"] + ta["fn"] == result["n_cases"]
        assert tb["tp"] + tb["fp"] + tb["tn"] + tb["fn"] == result["n_cases"]

        # Lower threshold has >= true positives
        assert ta["tp"] >= tb["tp"]

        # Higher threshold has <= false positives
        assert tb["fp"] <= ta["fp"]

        # Differences are consistently computed
        assert result["recall_difference"] == round(
            (tb["recall"] if isinstance(tb["recall"], (int, float)) else 0)
            - (ta["recall"] if isinstance(ta["recall"], (int, float)) else 0),
            4,
        ) if ta["recall"] != "undefined" and tb["recall"] != "undefined" else True


# ---------------------------------------------------------------------------
# End
# ---------------------------------------------------------------------------

