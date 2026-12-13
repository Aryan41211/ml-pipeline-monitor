"""
Statistical data drift detection.

Implements the Kolmogorov-Smirnov two-sample test for continuous features
and the Population Stability Index (PSI) as a complementary measure.
A feature is flagged as drifted when either the KS p-value falls below the
significance level or the PSI exceeds the moderate-change threshold.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from ml_pipeline_monitor.core.config_loader import load_config

# ---------------------------------------------------------------------------
# PSI
# ---------------------------------------------------------------------------


def compute_psi(
    reference: np.ndarray,
    current: np.ndarray,
    n_bins: int = 10,
) -> float:
    """
    Compute Population Stability Index between two continuous distributions.

    PSI interpretation:
      < 0.10  — no significant change
      0.10–0.25 — moderate shift; worth monitoring
      > 0.25  — significant distribution change

    Parameters
    ----------
    reference : array-like
        Baseline distribution (e.g. training data).
    current : array-like
        Observed distribution to compare against baseline.
    n_bins : int
        Number of histogram bins used for discretisation.
    """
    ref = np.asarray(reference, dtype=float).ravel()
    cur = np.asarray(current, dtype=float).ravel()

    if ref.size < 2 or cur.size < 2:
        return 0.0

    # Adapt bin count to the smaller sample so each bin stays meaningful;
    # PSI on a 10-bin grid is unstable when a distribution has only tens of rows.
    n_bins = max(2, min(n_bins, min(ref.size, cur.size) // 15))

    lo = float(min(ref.min(), cur.min()))
    hi = float(max(ref.max(), cur.max()))
    if not (np.isfinite(lo) and np.isfinite(hi)) or hi <= lo:
        return 0.0

    edges = np.linspace(lo, hi, n_bins + 1)

    ref_counts, _ = np.histogram(ref, bins=edges)
    cur_counts, _ = np.histogram(cur, bins=edges)

    # Laplace smoothing keeps PSI bounded when small samples leave bins empty
    # (a raw 1e-6 epsilon blows up the log-ratio and flags drift on identical data).
    ref_pct = (ref_counts + 1.0) / (ref_counts.sum() + n_bins)
    cur_pct = (cur_counts + 1.0) / (cur_counts.sum() + n_bins)

    psi = float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))
    return round(psi, 5)


# ---------------------------------------------------------------------------
# Per-feature result
# ---------------------------------------------------------------------------


@dataclass
class FeatureDriftResult:
    feature: str
    ks_statistic: float
    p_value: float
    psi: float
    drift_detected: bool
    severity: str  # 'none' | 'moderate' | 'significant'


def _classify_severity(
    p_value: float,
    psi: float,
    alpha: float,
    moderate_threshold: float,
    significant_threshold: float,
) -> str:
    if psi > significant_threshold or p_value < 0.01:
        return "significant"
    if psi > moderate_threshold or p_value < alpha:
        return "moderate"
    return "none"


def analyze_feature(
    reference: pd.Series,
    current: pd.Series,
    alpha: float = 0.05,
    moderate_threshold: float = 0.10,
    significant_threshold: float = 0.25,
) -> FeatureDriftResult:
    """
    Run KS test + PSI for a single numeric feature.

    Parameters
    ----------
    reference : pd.Series
        Baseline observations.
    current : pd.Series
        New observations to test.
    alpha : float
        Significance level for the KS test.
    """
    ref_clean = reference.dropna().values
    cur_clean = current.dropna().values

    ks_stat, p_value = stats.ks_2samp(ref_clean, cur_clean)
    psi = compute_psi(ref_clean, cur_clean)

    drift_detected = bool((p_value < alpha) or (psi > moderate_threshold))
    severity = _classify_severity(
        p_value,
        psi,
        alpha,
        moderate_threshold,
        significant_threshold,
    )

    return FeatureDriftResult(
        feature=str(reference.name),
        ks_statistic=round(float(ks_stat), 5),
        p_value=round(float(p_value), 5),
        psi=psi,
        drift_detected=drift_detected,
        severity=severity,
    )


# ---------------------------------------------------------------------------
# Full dataset drift report
# ---------------------------------------------------------------------------


def run_drift_analysis(
    reference: pd.DataFrame,
    current: pd.DataFrame,
    alpha: float = 0.05,
    moderate_threshold: float = 0.10,
    significant_threshold: float = 0.25,
    feature_ratio_threshold: float = 0.20,
) -> dict[str, Any]:
    """
    Compare two DataFrames column by column and return a drift report.

    Returns
    -------
    dict with keys:
        features_analyzed  : int
        features_drifted   : int
        drift_ratio        : float  (0–1)
        overall_drift      : bool
        average_psi        : float
        feature_results    : list[dict]

    Notes
    -----
    The default PSI moderate threshold (0.10) is aligned with config.yaml and
    reflects controlled-benchmark evidence that a lower threshold (0.05–0.10)
    detects small/moderate drift far better than the historical 0.25 default
    (Recall 0.57 → 0.94 at FPR 0.0 on the benchmark suite) while keeping false
    positives at zero. The significant threshold (0.25) is preserved for
    severity classification only; drift detection uses the moderate threshold.
    """
    cfg = load_config().get("monitoring", {})
    moderate_threshold = float(cfg.get("psi_moderate_threshold", moderate_threshold))
    significant_threshold = float(cfg.get("psi_significant_threshold", significant_threshold))
    feature_ratio_threshold = float(cfg.get("drift_feature_ratio_threshold", feature_ratio_threshold))

    common = [c for c in reference.columns if c in current.columns]
    results: list[dict[str, Any]] = []

    for col in common:
        r = analyze_feature(
            reference[col],
            current[col],
            alpha=alpha,
            moderate_threshold=moderate_threshold,
            significant_threshold=significant_threshold,
        )
        results.append(
            {
                "feature": r.feature,
                "ks_statistic": r.ks_statistic,
                "p_value": r.p_value,
                "psi": r.psi,
                "drift_detected": r.drift_detected,
                "severity": r.severity,
            }
        )

    n_drifted = sum(1 for r in results if r["drift_detected"])
    drift_ratio = (n_drifted / len(results)) if results else 0.0
    avg_psi = float(np.mean([r["psi"] for r in results])) if results else 0.0

    overall_drift = bool(drift_ratio > feature_ratio_threshold)

    if drift_ratio >= 0.50 or avg_psi >= significant_threshold:
        overall_severity = "critical"
    elif drift_ratio >= feature_ratio_threshold or avg_psi >= moderate_threshold:
        overall_severity = "warning"
    else:
        overall_severity = "stable"

    return {
        "features_analyzed": len(results),
        "features_drifted": n_drifted,
        "drift_ratio": round(float(drift_ratio), 4),
        "overall_drift": overall_drift,
        "overall_severity": overall_severity,
        "average_psi": round(avg_psi, 5),
        "feature_results": results,
    }


# ---------------------------------------------------------------------------
# Multivariate drift detection (energy distance)
# ---------------------------------------------------------------------------


def _energy_distance_statistic(
    ref: np.ndarray,
    cur: np.ndarray,
) -> float:
    """
    Compute the energy distance statistic between two multivariate samples.

    Energy distance measures the distance between two probability
    distributions. For samples X (reference) and Y (current):

        D(X, Y) = 2 * E|X - Y| - E|X - X'| - E|Y - Y'|

    where |.| is Euclidean distance. Larger values indicate greater
    distributional difference. This is a true multivariate test — it
    detects shifts in the joint distribution that univariate per-feature
    tests (KS, PSI) can miss when features shift in a coordinated way.

    Returns a non-negative float; 0 means identical distributions.
    """
    ref = np.asarray(ref, dtype=float)
    cur = np.asarray(cur, dtype=float)
    n_ref = ref.shape[0]
    n_cur = cur.shape[0]
    if n_ref < 2 or n_cur < 2 or ref.shape[1] != cur.shape[1]:
        return 0.0

    def _mean_pairwise_dist(a: np.ndarray, b: np.ndarray) -> float:
        # Efficient pairwise Euclidean distance via (a-b)^2 = a^2 + b^2 - 2ab.
        a_sq = np.sum(a * a, axis=1, keepdims=True)  # (n_a, 1)
        b_sq = np.sum(b * b, axis=1, keepdims=True).T  # (1, n_b)
        ab = a @ b.T  # (n_a, n_b)
        d2 = np.maximum(a_sq + b_sq - 2.0 * ab, 0.0)
        return float(np.sqrt(d2).mean())

    d_xy = _mean_pairwise_dist(ref, cur)       # E|X - Y|
    d_xx = _mean_pairwise_dist(ref, ref)       # E|X - X'|
    d_yy = _mean_pairwise_dist(cur, cur)       # E|Y - Y'|

    return float(2.0 * d_xy - d_xx - d_yy)


def detect_multivariate_drift(
    reference: np.ndarray,
    current: np.ndarray,
    *,
    n_permutations: int = 200,
    alpha: float = 0.05,
    seed: int = 42,
) -> dict[str, Any]:
    """
    Multivariate drift detection via energy distance with permutation test.

    Computes the observed energy distance between reference and current
    samples, then builds a null distribution by permuting labels across the
    pooled sample. The p-value is the fraction of permutations whose
    energy distance exceeds the observed value.

    Parameters
    ----------
    reference : np.ndarray
        Reference (baseline) multivariate sample, shape (n_ref, n_features).
    current : np.ndarray
        Current multivariate sample, shape (n_cur, n_features).
    n_permutations : int
        Number of permutations for the null distribution (default 200).
    alpha : float
        Significance level (default 0.05).
    seed : int
        Random seed for reproducibility (default 42).

    Returns
    -------
    dict with keys:
        statistic : float       observed energy distance
        p_value   : float       permutation p-value
        drift_detected : bool   True if p_value < alpha
        n_reference : int
        n_current : int
        n_features : int
    """
    ref = np.asarray(reference, dtype=float)
    cur = np.asarray(current, dtype=float)
    n_ref, n_cur = ref.shape[0], cur.shape[0]
    n_features = ref.shape[1] if ref.ndim == 2 else 0

    if n_ref < 2 or n_cur < 2 or n_features == 0 or ref.shape[1] != cur.shape[1]:
        return {
            "statistic": 0.0,
            "p_value": 1.0,
            "drift_detected": False,
            "n_reference": n_ref,
            "n_current": n_cur,
            "n_features": 0,
            "note": "insufficient data or dimension mismatch",
        }

    observed = _energy_distance_statistic(ref, cur)

    # Permutation test: pool and shuffle labels.
    pooled = np.vstack([ref, cur])
    n_total = n_ref + n_cur
    rng = np.random.default_rng(seed)
    count_ge = 0

    for _ in range(n_permutations):
        perm = rng.permutation(n_total)
        perm_ref = pooled[perm[:n_ref]]
        perm_cur = pooled[perm[n_ref:]]
        stat = _energy_distance_statistic(perm_ref, perm_cur)
        if stat >= observed:
            count_ge += 1

    p_value = (count_ge + 1) / (n_permutations + 1)  # +1 smoothing
    drift_detected = bool(p_value < alpha)

    return {
        "statistic": round(float(observed), 6),
        "p_value": round(float(p_value), 6),
        "drift_detected": drift_detected,
        "n_reference": int(n_ref),
        "n_current": int(n_cur),
        "n_features": int(n_features),
        "n_permutations": int(n_permutations),
        "alpha": float(alpha),
    }

