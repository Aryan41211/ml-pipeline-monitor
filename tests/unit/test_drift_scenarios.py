"""Unit tests for drift scenario generators (drift_scenarios.py).

Verifies that synthetic drift scenarios are deterministic given a seed,
produce correctly-shaped arrays, and carry the expected drift labels.
"""

from __future__ import annotations

import numpy as np
import pytest

from ml_pipeline_monitor.ml.drift_scenarios import (
    build_family_grouped_scenarios,
    make_batch_scenario,
    make_batch_scenario_with_quality,
    make_stream_scenario,
    make_stream_scenarios,
    split_scenarios_by_family,
    verify_family_disjointness,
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


# ---------------------------------------------------------------------------
# ml-2: family-grouped scenario generation with independent seeds
# ---------------------------------------------------------------------------


class TestFamilyGroupedScenarios:
    """Family grouping: independent seed streams, family IDs, disjoint splits."""

    def test_build_family_grouped_scenarios_has_family_ids(self):
        """Every scenario carries a unique family_id and family_seed."""
        scenarios = build_family_grouped_scenarios(
            drift_types=["small_drift", "moderate_drift"],
            intensities=[0.5, 1.0],
            families_per_combination=2,
        )
        assert len(scenarios) == 8  # 2 drift_types × 2 intensities × 2 families
        for s in scenarios:
            assert "family_id" in s
            assert "family_seed" in s
            assert s["family_id"].startswith("family_")

    def test_family_ids_are_unique_per_family(self):
        """Each family gets a distinct family_id."""
        scenarios = build_family_grouped_scenarios(
            drift_types=["small_drift"], intensities=[0.5], families_per_combination=3
        )
        family_ids = [s["family_id"] for s in scenarios]
        assert len(family_ids) == len(set(family_ids))

    def test_family_seeds_are_independent(self):
        """Different families get different seeds even with the same base seed."""
        scenarios = build_family_grouped_scenarios(
            drift_types=["small_drift"], intensities=[0.5], families_per_combination=3,
            base_seeds=[42],
        )
        seeds = [s["family_seed"] for s in scenarios]
        assert len(seeds) == len(set(seeds)), "family seeds must be unique"

    def test_scenarios_produce_different_data_per_family(self):
        """Same drift_type+intensity but different families produce different data."""
        scenarios = build_family_grouped_scenarios(
            drift_types=["small_drift"], intensities=[0.5], families_per_combination=2,
            base_seeds=[42],
        )
        from ml_pipeline_monitor.ml.drift_scenarios import make_batch_scenario
        ref_a, cur_a = make_batch_scenario(
            drift_type=scenarios[0]["drift_type"],
            intensity=scenarios[0]["intensity"],
            n_samples=scenarios[0]["n_samples"],
            n_features=scenarios[0]["n_features"],
            seed=scenarios[0]["family_seed"],
        )
        ref_b, cur_b = make_batch_scenario(
            drift_type=scenarios[1]["drift_type"],
            intensity=scenarios[1]["intensity"],
            n_samples=scenarios[1]["n_samples"],
            n_features=scenarios[1]["n_features"],
            seed=scenarios[1]["family_seed"],
        )
        # Different seeds → different data
        assert not np.array_equal(ref_a, ref_b)
        assert not np.array_equal(cur_a, cur_b)


class TestSplitByFamily:
    """split_scenarios_by_family keeps whole families in one split."""

    def test_no_family_crosses_dev_holdout(self):
        """No family_id appears in both dev and holdout."""
        scenarios = build_family_grouped_scenarios(
            drift_types=["small_drift", "moderate_drift"],
            intensities=[0.5, 1.0],
            families_per_combination=3,
        )
        dev, holdout = split_scenarios_by_family(scenarios, dev_fraction=0.5, seed=42)
        dev_families = {s["family_id"] for s in dev}
        holdout_families = {s["family_id"] for s in holdout}
        assert dev_families & holdout_families == set()

    def test_all_families_assigned(self):
        """Every family scenario ends up in exactly one of dev or holdout."""
        scenarios = build_family_grouped_scenarios(
            drift_types=["small_drift"], intensities=[0.5], families_per_combination=5
        )
        dev, holdout = split_scenarios_by_family(scenarios, dev_fraction=0.6, seed=42)
        assert len(dev) + len(holdout) == len(scenarios)

    def test_dev_fraction_respected(self):
        """Approximately dev_fraction of families go to dev."""
        scenarios = build_family_grouped_scenarios(
            drift_types=["small_drift"], intensities=[0.5], families_per_combination=10
        )
        dev, holdout = split_scenarios_by_family(scenarios, dev_fraction=0.5, seed=42)
        dev_families = {s["family_id"] for s in dev}
        total_families = {s["family_id"] for s in scenarios}
        dev_ratio = len(dev_families) / len(total_families)
        assert 0.4 <= dev_ratio <= 0.6

    def test_invalid_dev_fraction_raises(self):
        """dev_fraction outside (0, 1) raises ValueError."""
        scenarios = build_family_grouped_scenarios(
            drift_types=["small_drift"], intensities=[0.5], families_per_combination=2
        )
        with pytest.raises(ValueError, match="dev_fraction must be in"):
            split_scenarios_by_family(scenarios, dev_fraction=0.0, seed=42)
        with pytest.raises(ValueError, match="dev_fraction must be in"):
            split_scenarios_by_family(scenarios, dev_fraction=1.0, seed=42)

    def test_missing_family_id_raises(self):
        """Scenarios without family_id raise ValueError."""
        bad_scenarios = [
            {"drift_type": "small_drift", "intensity": 0.5, "seed": 42}
        ]
        with pytest.raises(ValueError, match="family_id"):
            split_scenarios_by_family(bad_scenarios, dev_fraction=0.5, seed=42)


class TestVerifyFamilyDisjointness:
    """verify_family_disjointness catches shared families and signatures."""

    def test_disjoint_split_passes(self):
        """A properly split dev/holdout pair reports disjoint=True."""
        scenarios = build_family_grouped_scenarios(
            drift_types=["small_drift"], intensities=[0.5], families_per_combination=4
        )
        dev, holdout = split_scenarios_by_family(scenarios, dev_fraction=0.5, seed=42)
        result = verify_family_disjointness(dev, holdout)
        assert result["disjoint"] is True
        assert result["shared_families"] == []
        assert result["shared_signatures"] == []

    def test_shared_family_detected(self):
        """Manually sharing a family across splits is detected."""
        scenarios = build_family_grouped_scenarios(
            drift_types=["small_drift"], intensities=[0.5], families_per_combination=2
        )
        # Put the same family in both dev and holdout
        shared = scenarios[0]
        dev = [shared] + scenarios[1:]
        holdout = [shared]
        result = verify_family_disjointness(dev, holdout)
        assert result["disjoint"] is False
        assert shared["family_id"] in result["shared_families"]

    def test_shared_signature_detected(self):
        """Same (drift_type, intensity, seed) across splits is detected."""
        scenarios = build_family_grouped_scenarios(
            drift_types=["small_drift"], intensities=[0.5], families_per_combination=1
        )
        # Create a holdout scenario with same signature but different family_id
        shared_sig_scenario = dict(scenarios[0])
        shared_sig_scenario["family_id"] = "family_9999"
        dev = [scenarios[0]]
        holdout = [shared_sig_scenario]
        result = verify_family_disjointness(dev, holdout)
        # Same drift_type, intensity, seed → shared signature
        sig = (scenarios[0]["drift_type"], scenarios[0]["intensity"], scenarios[0]["seed"])
        assert result["disjoint"] is False
        assert sig in result["shared_signatures"]
