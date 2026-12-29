"""Synthetic drift scenario generators for ML Pipeline Monitor benchmarking.

Produces controlled reference/current distribution pairs (batch mode) and
error-indicator streams (streaming mode) with *known* ground truth about
whether and when drift occurs. All generators are deterministic given a
random seed.

These are synthetic scenarios used for controlled benchmarking only; they are
not presented as real-world data.

Data invariants
---------------
Every generator validates its inputs before producing data. Invalid
parameters (unknown drift type, negative intensity, non-positive sample
counts) raise ValueError so contradictory or mislabeled scenarios are
quarantined at the source rather than silently scored as drift or no-drift.
"""

from __future__ import annotations

from typing import Tuple

import numpy as np

# Drift types recognized by the batch generators. Any drift_type not in this
# set is rejected as an invalid scenario.
VALID_DRIFT_TYPES = frozenset(
    {
        "no_drift",
        "small_drift",
        "moderate_drift",
        "severe_drift",
        "scale_change",
        "covariate_shift",
        "feature_level_drift",
        "class_imbalance",
        "gradual_drift",
        "recurring_drift",
    }
)


def _validate_drift_type(drift_type: str) -> None:
    """Reject unknown drift types as invalid scenarios.

    Raising here prevents a misspelled or unsupported drift_type from being
    silently treated as ``no_drift`` by the else-branch fallback.
    """
    if drift_type not in VALID_DRIFT_TYPES:
        raise ValueError(
            f"Unknown drift_type '{drift_type}'. "
            f"Valid types: {sorted(VALID_DRIFT_TYPES)}"
        )


def _validate_positive(name: str, value: int) -> None:
    """Reject non-positive counts for samples or features."""
    if not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")


def _validate_non_negative(name: str, value: float) -> None:
    """Reject negative intensities or noise values."""
    if value < 0:
        raise ValueError(f"{name} must be non-negative, got {value!r}")


def _validate_no_contradictory_labels(
    drift_type: str, intensity: float
) -> None:
    """Quarantine scenarios whose drift label contradicts their parameters.

    A ``no_drift`` scenario with a nonzero intensity is contradictory: the
    label says no drift but the parameters would shift the distribution.
    A ``scale_change`` with intensity exactly 1.0 is a no-op (no drift),
    which is valid but must not be mislabeled as drifted. These checks keep
    contradictory labels out of benchmark results.
    """
    if drift_type == "no_drift" and intensity != 0.0:
        raise ValueError(
            "Contradictory scenario: drift_type='no_drift' with "
            f"intensity={intensity} != 0.0. Use intensity=0.0 for no_drift, "
            "or choose a drifted drift_type."
        )


def _rng(seed: int) -> np.random.Generator:
    return np.random.default_rng(seed)


# ---------------------------------------------------------------------------
# Batch scenario generators (reference, current distributions)
# ---------------------------------------------------------------------------


def make_batch_scenario(
    *,
    drift_type: str,
    intensity: float = 0.7,
    n_samples: int = 1000,
    n_features: int = 5,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """Generate a reference/current pair with a known drift label.

    Parameters
    ----------
    drift_type : str
        One of: ``no_drift``, ``small_drift``, ``moderate_drift``,
        ``severe_drift``, ``scale_change``, ``covariate_shift``,
        ``feature_level_drift``, ``class_imbalance``, ``gradual_drift``,
        ``recurring_drift``.
    intensity : float
        Drift magnitude (interpreted per drift type; typically a mean shift
        or variance multiplier). Larger = easier to detect. Must be
        non-negative.
    n_samples : int
        Number of samples per distribution. Must be positive.
    n_features : int
        Number of features. Must be positive.
    seed : int
        Random seed.

    Returns
    -------
    (reference, current) : tuple of np.ndarray, each shape (n_samples, n_features)

    Raises
    ------
    ValueError
        If ``drift_type`` is unknown, ``intensity`` is negative, or
        ``n_samples`` / ``n_features`` are not positive. Also raised when
        ``drift_type="no_drift"`` is paired with a nonzero intensity
        (contradictory label).
    """
    _validate_drift_type(drift_type)
    _validate_non_negative("intensity", intensity)
    _validate_positive("n_samples", n_samples)
    _validate_positive("n_features", n_features)
    _validate_no_contradictory_labels(drift_type, intensity)

    rng = _rng(seed)

    if drift_type == "no_drift":
        reference = rng.normal(0.0, 1.0, (n_samples, n_features))
        current = rng.normal(0.0, 1.0, (n_samples, n_features))

    elif drift_type in ("small_drift", "moderate_drift", "severe_drift"):
        # Mean shift on all features by ``intensity``.
        shift = intensity if drift_type != "small_drift" else min(intensity, 0.3)
        reference = rng.normal(0.0, 1.0, (n_samples, n_features))
        current = rng.normal(shift, 1.0, (n_samples, n_features))

    elif drift_type == "scale_change":
        # Variance multiplier.
        scale = max(1.0, intensity)
        reference = rng.normal(0.0, 1.0, (n_samples, n_features))
        current = rng.normal(0.0, scale, (n_samples, n_features))

    elif drift_type == "covariate_shift":
        reference = rng.normal(0.0, 1.0, (n_samples, n_features))
        current = rng.normal(intensity, 1.0, (n_samples, n_features))

    elif drift_type == "feature_level_drift":
        # Only a subset of features drift.
        reference = rng.normal(0.0, 1.0, (n_samples, n_features))
        current = rng.normal(0.0, 1.0, (n_samples, n_features))
        n_drift = max(1, n_features // 2)
        current[:, :n_drift] = rng.normal(intensity, 1.0, (n_samples, n_drift))

    elif drift_type == "class_imbalance":
        # Two columns: a continuous feature + a binary label whose prevalence changes.
        reference = np.column_stack(
            [
                rng.normal(0.0, 1.0, n_samples),
                rng.binomial(1, 0.5, n_samples),
            ]
        )
        current = np.column_stack(
            [
                rng.normal(0.0, 1.0, n_samples),
                rng.binomial(1, min(0.95, 0.5 + intensity / 2.0), n_samples),
            ]
        )

    elif drift_type == "gradual_drift":
        # Drift ramps up linearly across the current batch (0 -> intensity).
        reference = rng.normal(0.0, 1.0, (n_samples, n_features))
        ramp = np.linspace(0.0, intensity, n_samples)[:, None]
        current = rng.normal(0.0, 1.0, (n_samples, n_features)) + ramp

    elif drift_type == "recurring_drift":
        # Drift present in alternating halves of the current batch.
        reference = rng.normal(0.0, 1.0, (n_samples, n_features))
        current = rng.normal(0.0, 1.0, (n_samples, n_features))
        half = n_samples // 2
        current[:half] = current[:half] + intensity

    else:
        reference = rng.normal(0.0, 1.0, (n_samples, n_features))
        current = rng.normal(0.0, 1.0, (n_samples, n_features))

    return reference, current


def make_batch_scenario_with_quality(
    *,
    drift_type: str,
    intensity: float = 0.7,
    n_samples: int = 1000,
    n_features: int = 5,
    missing_fraction: float = 0.0,
    noise_std: float = 0.0,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """Like :func:`make_batch_scenario` but with optional missing values and
    observation noise, to test robustness of detectors to imperfect data."""
    _validate_drift_type(drift_type)
    _validate_non_negative("intensity", intensity)
    _validate_positive("n_samples", n_samples)
    _validate_positive("n_features", n_features)
    _validate_non_negative("missing_fraction", missing_fraction)
    _validate_non_negative("noise_std", noise_std)
    _validate_no_contradictory_labels(drift_type, intensity)

    reference, current = make_batch_scenario(
        drift_type=drift_type,
        intensity=intensity,
        n_samples=n_samples,
        n_features=n_features,
        seed=seed,
    )
    if missing_fraction > 0.0:
        mask = _rng(seed + 1).random(current.shape) < missing_fraction
        current = current.copy()
        current[mask] = np.nan
    if noise_std > 0.0:
        current = current + _rng(seed + 2).normal(0.0, noise_std, current.shape)
    return reference, current


# ---------------------------------------------------------------------------
# Streaming scenario generators (error-indicator streams)
# ---------------------------------------------------------------------------


def make_stream_scenario(
    *,
    drift_type: str = "error_rate_shift",
    pre_error_rate: float = 0.1,
    post_error_rate: float = 0.35,
    n_pre: int = 500,
    n_post: int = 1000,
    drift_at: int | None = None,
    seed: int = 42,
) -> Tuple[list[float], int]:
    """Generate a stream of binary error indicators (1 = incorrect prediction).

    Parameters
    ----------
    pre_error_rate : float
        Error rate before the drift point.
    post_error_rate : float
        Error rate after the drift point.
    n_pre : int
        Number of samples before drift.
    n_post : int
        Number of samples after drift.
    drift_at : int | None
        Index at which drift begins. Defaults to ``n_pre``.
    seed : int
        Random seed.

    Returns
    -------
    (stream, drift_at) : tuple of (list of 0/1 floats, drift start index)

    Raises
    ------
    ValueError
        If error rates are outside [0, 1] or sample counts are not positive.
    """
    _validate_non_negative("pre_error_rate", pre_error_rate)
    _validate_non_negative("post_error_rate", post_error_rate)
    if pre_error_rate > 1.0 or post_error_rate > 1.0:
        raise ValueError(
            "Error rates must be in [0, 1]; "
            f"got pre={pre_error_rate}, post={post_error_rate}"
        )
    _validate_positive("n_pre", n_pre)
    _validate_positive("n_post", n_post)

    rng = _rng(seed)
    if drift_at is None:
        drift_at = n_pre
    stream: list[float] = []
    for i in range(n_pre + n_post):
        rate = post_error_rate if i >= drift_at else pre_error_rate
        stream.append(1.0 if rng.random() < rate else 0.0)
    return stream, drift_at


def make_stream_scenarios(
    *,
    intensities: list[float] | None = None,
    n_pre: int = 500,
    n_post: int = 1000,
    seeds: list[int] | None = None,
) -> list[dict]:
    """Build a matrix of streaming scenarios across intensities and seeds."""
    if intensities is None:
        intensities = [0.1, 0.2, 0.35]
    if seeds is None:
        seeds = [42, 43, 44]
    scenarios = []
    for intensity in intensities:
        for seed in seeds:
            pre = 0.1
            post = min(0.9, pre + intensity)
            scenarios.append(
                {
                    "drift_type": "error_rate_shift",
                    "pre_error_rate": pre,
                    "post_error_rate": post,
                    "n_pre": n_pre,
                    "n_post": n_post,
                    "seed": seed,
                    "intensity": intensity,
                }
            )
    return scenarios
