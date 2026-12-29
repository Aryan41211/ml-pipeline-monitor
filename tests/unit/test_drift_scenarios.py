"""Unit tests for drift scenario generators (drift_scenarios.py).

Verifies that synthetic drift scenarios are deterministic given a seed,
produce correctly-shaped arrays, and carry the expected drift labels.
"""

from __future__ import annotations

import numpy as np
import pytest

from ml_pipeline_monitor.ml.drift_scenarios import (
    make_batch_scenario,
    make_batch_scenario_with_quality,
    make_stream_scenario,
    make_stream_scenarios,
)


@pytest.mark.parametrize(
    "drift_type",
    [
        "small_drift",
        "moderate_drift",
        "severe_drift",
        "scale_change",
        "covariate_shift",
        "feature_level_drift",
        "class_imbalance",
        "gradual_drift",
        "recurring_drift",
    ],
)
def test_make_batch_scenario_shapes_and_determinism(drift_type):
    ref_a, cur_a = make_batch_scenario(
        drift_type=drift_type, intensity=0.7, n_samples=200, n_features=5, seed=42
    )
    ref_b, cur_b = make_batch_scenario(
        drift_type=drift_type, intensity=0.7, n_samples=200, n_features=5, seed=42
    )

    # Deterministic given seed.
    assert np.array_equal(ref_a, ref_b)
    assert np.array_equal(cur_a, cur_b)

    # Correct number of rows; class_imbalance always has 2 columns.
    assert ref_a.shape[0] == 200
    assert cur_a.shape[0] == 200
    if drift_type != "class_imbalance":
        assert ref_a.shape[1] == 5
        assert cur_a.shape[1] == 5
    else:
        assert ref_a.shape[1] == 2
        assert cur_a.shape[1] == 2


def test_no_drift_is_similar():
    """no_drift should produce reference/current with similar means.

    no_drift requires intensity=0.0 (nonzero intensity with no_drift is a
    contradictory label and is rejected by the generator).
    """
    ref, cur = make_batch_scenario(
        drift_type="no_drift", intensity=0.0, n_samples=1000, n_features=5, seed=42
    )
    ref_mean = float(np.mean(ref))
    cur_mean = float(np.mean(cur))
    assert abs(ref_mean - cur_mean) < 0.2


def test_severe_drift_has_large_mean_shift():
    """severe_drift should produce a clearly shifted current distribution."""
    ref, cur = make_batch_scenario(
        drift_type="severe_drift", intensity=1.5, n_samples=1000, n_features=5, seed=42
    )
    ref_mean = float(np.mean(ref))
    cur_mean = float(np.mean(cur))
    assert abs(cur_mean - ref_mean) > 1.0


def test_class_imbalance_has_two_columns():
    ref, cur = make_batch_scenario(
        drift_type="class_imbalance", intensity=0.7, n_samples=200, n_features=2, seed=42
    )
    assert ref.shape[1] == 2
    assert cur.shape[1] == 2


def test_make_batch_scenario_with_quality_introduces_nans():
    ref, cur = make_batch_scenario_with_quality(
        drift_type="moderate_drift",
        intensity=0.7,
        n_samples=200,
        n_features=5,
        missing_fraction=0.2,
        noise_std=0.1,
        seed=42,
    )
    assert np.isnan(cur).any()
    assert not np.isnan(ref).any()


def test_make_stream_scenario_known_drift_point():
    stream, drift_at = make_stream_scenario(
        pre_error_rate=0.1,
        post_error_rate=0.8,
        n_pre=200,
        n_post=400,
        drift_at=200,
        seed=42,
    )
    assert len(stream) == 600
    assert drift_at == 200

    # Pre-drift error rate should be low; post-drift should be high.
    pre_errors = sum(1 for v in stream[:drift_at] if v >= 1.0) / drift_at
    post_errors = sum(1 for v in stream[drift_at:] if v >= 1.0) / (
        len(stream) - drift_at
    )
    assert pre_errors < 0.3
    assert post_errors > 0.5


def test_make_stream_scenario_deterministic():
    s1, d1 = make_stream_scenario(
        pre_error_rate=0.1, post_error_rate=0.5, n_pre=100, n_post=100, seed=7
    )
    s2, d2 = make_stream_scenario(
        pre_error_rate=0.1, post_error_rate=0.5, n_pre=100, n_post=100, seed=7
    )
    assert s1 == s2
    assert d1 == d2


def test_make_stream_scenarios_matrix():
    scenarios = make_stream_scenarios(
        intensities=[0.1, 0.35], n_pre=50, n_post=100, seeds=[42, 43]
    )
    # 2 intensities × 2 seeds = 4 scenarios.
    assert len(scenarios) == 4
    for s in scenarios:
        assert "pre_error_rate" in s
        assert "post_error_rate" in s
        assert "seed" in s
        assert "intensity" in s
        assert s["post_error_rate"] > s["pre_error_rate"]


# ---------------------------------------------------------------------------
# ml-1: data invariants, no-op transformations, contradictory label quarantine
# ---------------------------------------------------------------------------


class TestNoDriftInvariant:
    """no_drift with intensity=0.0 must produce indistinguishable distributions."""

    def test_no_drift_zero_intensity_means_match(self):
        ref, cur = make_batch_scenario(
            drift_type="no_drift", intensity=0.0, n_samples=1000, n_features=5, seed=42
        )
        ref_mean = float(np.mean(ref))
        cur_mean = float(np.mean(cur))
        assert abs(ref_mean - cur_mean) < 0.05

    def test_no_drift_zero_intensity_identical_shape(self):
        ref, cur = make_batch_scenario(
            drift_type="no_drift", intensity=0.0, n_samples=100, n_features=3, seed=7
        )
        assert ref.shape == cur.shape == (100, 3)


class TestNoOpScaleChange:
    """scale_change with intensity=1.0 is a no-op (variance multiplier of 1)."""

    def test_scale_change_intensity_one_means_match(self):
        ref, cur = make_batch_scenario(
            drift_type="scale_change", intensity=1.0, n_samples=1000, n_features=5, seed=42
        )
        ref_mean = float(np.mean(ref))
        cur_mean = float(np.mean(cur))
        assert abs(ref_mean - cur_mean) < 0.05

    def test_scale_change_intensity_one_variance_matches(self):
        ref, cur = make_batch_scenario(
            drift_type="scale_change", intensity=1.0, n_samples=1000, n_features=5, seed=42
        )
        ref_var = float(np.var(ref))
        cur_var = float(np.var(cur))
        assert abs(ref_var - cur_var) < 0.1


class TestInvalidDriftTypeRejected:
    """Unknown drift types must raise ValueError (quarantined at source)."""

    def test_unknown_drift_type_raises(self):
        with pytest.raises(ValueError, match="Unknown drift_type"):
            make_batch_scenario(
                drift_type="not_a_real_drift", intensity=0.7, n_samples=100, n_features=5, seed=42
            )

    def test_empty_drift_type_raises(self):
        with pytest.raises(ValueError, match="Unknown drift_type"):
            make_batch_scenario(
                drift_type="", intensity=0.7, n_samples=100, n_features=5, seed=42
            )


class TestNegativeIntensityRejected:
    """Negative intensity is an invalid scenario parameter."""

    def test_negative_intensity_raises(self):
        with pytest.raises(ValueError, match="intensity must be non-negative"):
            make_batch_scenario(
                drift_type="moderate_drift", intensity=-0.5, n_samples=100, n_features=5, seed=42
            )


class TestNonPositiveCountsRejected:
    """Non-positive sample/feature counts are invalid."""

    def test_zero_samples_raises(self):
        with pytest.raises(ValueError, match="n_samples must be a positive integer"):
            make_batch_scenario(
                drift_type="moderate_drift", intensity=0.7, n_samples=0, n_features=5, seed=42
            )

    def test_negative_features_raises(self):
        with pytest.raises(ValueError, match="n_features must be a positive integer"):
            make_batch_scenario(
                drift_type="moderate_drift", intensity=0.7, n_samples=100, n_features=-3, seed=42
            )


class TestContradictoryLabelsQuarantined:
    """no_drift with nonzero intensity is a contradictory label and must be rejected."""

    def test_no_drift_nonzero_intensity_raises(self):
        with pytest.raises(ValueError, match="Contradictory scenario"):
            make_batch_scenario(
                drift_type="no_drift", intensity=0.7, n_samples=100, n_features=5, seed=42
            )

    def test_no_drift_small_intensity_raises(self):
        with pytest.raises(ValueError, match="Contradictory scenario"):
            make_batch_scenario(
                drift_type="no_drift", intensity=0.01, n_samples=100, n_features=5, seed=42
            )


class TestStreamValidation:
    """Stream scenario input validation."""

    def test_negative_pre_error_rate_raises(self):
        with pytest.raises(ValueError, match="pre_error_rate must be non-negative"):
            make_stream_scenario(
                pre_error_rate=-0.1, post_error_rate=0.35, n_pre=50, n_post=50, seed=42
            )

    def test_error_rate_above_one_raises(self):
        with pytest.raises(ValueError, match="Error rates must be in \[0, 1\]"):
            make_stream_scenario(
                pre_error_rate=0.1, post_error_rate=1.5, n_pre=50, n_post=50, seed=42
            )

    def test_zero_n_pre_raises(self):
        with pytest.raises(ValueError, match="n_pre must be a positive integer"):
            make_stream_scenario(
                pre_error_rate=0.1, post_error_rate=0.35, n_pre=0, n_post=50, seed=42
            )
