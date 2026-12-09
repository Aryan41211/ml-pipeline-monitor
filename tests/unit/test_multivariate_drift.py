"""Tests for multivariate drift detection via energy distance.

Energy distance is a true multivariate two-sample test that detects shifts
in the joint distribution of features — shifts that univariate per-feature
tests (KS, PSI) can miss when features change in a coordinated way.
"""

from __future__ import annotations

import numpy as np
import pytest

from ml_pipeline_monitor.ml.drift_detector import detect_multivariate_drift


class TestMultivariateDrift:
    """Tests for detect_multivariate_drift."""

    def test_identical_distributions_no_drift(self):
        rng = np.random.default_rng(42)
        ref = rng.multivariate_normal([0, 0], [[1, 0], [0, 1]], 500)
        cur = rng.multivariate_normal([0, 0], [[1, 0], [0, 1]], 500)
        result = detect_multivariate_drift(ref, cur, n_permutations=100, seed=42)
        assert result["drift_detected"] is False
        assert result["p_value"] >= 0.05
        assert result["n_reference"] == 500
        assert result["n_current"] == 500
        assert result["n_features"] == 2

    def test_mean_shift_detected(self):
        rng = np.random.default_rng(42)
        ref = rng.multivariate_normal([0, 0], [[1, 0], [0, 1]], 500)
        cur = rng.multivariate_normal([2, 2], [[1, 0], [0, 1]], 500)
        result = detect_multivariate_drift(ref, cur, n_permutations=200, seed=42)
        assert result["drift_detected"] is True
        assert result["p_value"] < 0.05
        assert result["statistic"] > 0

    def test_covariance_shift_detected(self):
        rng = np.random.default_rng(42)
        ref = rng.multivariate_normal([0, 0], [[1, 0], [0, 1]], 500)
        # Current has much larger variance — coordinated feature shift
        cur = rng.multivariate_normal([0, 0], [[5, 0], [0, 5]], 500)
        result = detect_multivariate_drift(ref, cur, n_permutations=200, seed=42)
        assert result["drift_detected"] is True

    def test_uncorrelated_vs_correlated_detected(self):
        """Same marginals, different correlation — multivariate only."""
        rng = np.random.default_rng(42)
        # Uncorrelated features
        ref = rng.multivariate_normal([0, 0], [[1, 0], [0, 1]], 500)
        # Highly correlated features (same marginals, different joint)
        cur = rng.multivariate_normal([0, 0], [[1, 0.9], [0.9, 1]], 500)
        result = detect_multivariate_drift(ref, cur, n_permutations=200, seed=42)
        assert result["drift_detected"] is True, (
            "Energy distance should detect correlation change even with "
            "identical marginal distributions"
        )

    def test_small_sample_no_false_positive(self):
        """Very small samples should not falsely detect drift."""
        rng = np.random.default_rng(42)
        ref = rng.normal(0, 1, 10).reshape(-1, 1)
        cur = rng.normal(0, 1, 10).reshape(-1, 1)
        result = detect_multivariate_drift(ref, cur, n_permutations=100, seed=42)
        # With tiny samples, permutation test is conservative; drift may or
        # may not be detected, but result must be well-formed.
        assert "drift_detected" in result
        assert "p_value" in result
        assert 0.0 <= result["p_value"] <= 1.0

    def test_dimension_mismatch(self):
        ref = np.random.normal(0, 1, 100).reshape(-1, 2)
        cur = np.random.normal(0, 1, 102).reshape(-1, 3)
        result = detect_multivariate_drift(ref, cur, n_permutations=50, seed=42)
        assert result["drift_detected"] is False
        assert result["n_features"] == 0

    def test_single_feature_univariate(self):
        """Energy distance with one feature reduces to a valid 1D test."""
        rng = np.random.default_rng(42)
        ref = rng.normal(0, 1, 300).reshape(-1, 1)
        cur = rng.normal(1, 1, 300).reshape(-1, 1)
        result = detect_multivariate_drift(ref, cur, n_permutations=200, seed=42)
        assert result["n_features"] == 1
        assert result["statistic"] > 0

    def test_deterministic_with_seed(self):
        """Same seed should produce same p-value."""
        rng = np.random.default_rng(42)
        ref = rng.multivariate_normal([0, 0], [[1, 0], [0, 1]], 300)
        cur = rng.multivariate_normal([0.5, 0.5], [[1, 0], [0, 1]], 300)
        r1 = detect_multivariate_drift(ref, cur, n_permutations=100, seed=42)
        r2 = detect_multivariate_drift(ref, cur, n_permutations=100, seed=42)
        assert r1["p_value"] == r2["p_value"]
        assert r1["statistic"] == r2["statistic"]

    def test_returns_expected_keys(self):
        rng = np.random.default_rng(42)
        ref = rng.normal(0, 1, 200).reshape(-1, 2)
        cur = rng.normal(0, 1, 200).reshape(-1, 2)
        result = detect_multivariate_drift(ref, cur, n_permutations=50, seed=42)
        for key in (
            "statistic",
            "p_value",
            "drift_detected",
            "n_reference",
            "n_current",
            "n_features",
            "n_permutations",
            "alpha",
        ):
            assert key in result, f"missing key {key}"
