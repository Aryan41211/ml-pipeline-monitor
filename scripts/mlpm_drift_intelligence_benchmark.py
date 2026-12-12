"""ML Pipeline Monitor — Drift Intelligence Benchmark (Phase 2+).

A controlled experimental framework for drift detection that measures:

* Batch statistical detectors: KS test, PSI, JS divergence, Wasserstein,
  multivariate energy distance.
* Streaming concept-drift detectors: ADWIN, Page-Hinkley, DDM, EDDM.

Across a matrix of drift types × intensities × feature dimensions × sample
sizes × random seeds, with optional missing values and observation noise.

Metrics: precision, recall, F1, FPR, FNR, detection delay, Average Run
Length (ARL), runtime, memory.

Thresholds are CALIBRATED on a development subset and evaluated on a held-out
unseen subset — thresholds are never tuned on the final evaluation data.

Usage:
    python scripts/mlpm_drift_intelligence_benchmark.py
"""

from __future__ import annotations

import json
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
from scipy import stats as scipy_stats

from ml_pipeline_monitor.ml.drift_detector import (
    compute_psi,
    detect_multivariate_drift,
)
from ml_pipeline_monitor.ml.drift_scenarios import (
    make_batch_scenario,
    make_batch_scenario_with_quality,
    make_stream_scenario,
    make_stream_scenarios,
)
from ml_pipeline_monitor.ml.concept_drift_detector import (
    ADWIN,
    DDM,
    EDDM,
    PageHinkley,
)

BACKEND = Path(__file__).resolve().parent.parent
EXPERIMENT_DIR = BACKEND / "experiment_results"
EXPERIMENT_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _percentile(sorted_vals: list[float], p: float) -> float:
    if not sorted_vals:
        return 0.0
    s = sorted(sorted_vals)
    k = (len(s) - 1) * (p / 100.0)
    f = int(k)
    c = min(f + 1, len(s) - 1)
    if f == c:
        return float(s[f])
    d = k - f
    return float(s[f] + (s[c] - s[f]) * d)


def _ks_detect(reference: np.ndarray, current: np.ndarray, alpha: float = 0.05) -> float:
    """Return 1 - p-value so higher = more evidence of drift."""
    ref = np.asarray(reference, dtype=float).ravel()
    cur = np.asarray(current, dtype=float).ravel()
    if ref.size < 2 or cur.size < 2:
        return 0.0
    _, p = scipy_stats.ks_2samp(ref, cur)
    return float(1.0 - p)


def _js_detect(reference: np.ndarray, current: np.ndarray) -> float:
    from ml_pipeline_monitor.ml.drift_detector import compute_psi as _psi
    # Re-use histogram machinery: JS via scipy on binned distributions.
    from scipy.spatial.distance import jensenshannon

    ref = np.asarray(reference, dtype=float).ravel()
    cur = np.asarray(current, dtype=float).ravel()
    if ref.size < 2 or cur.size < 2:
        return 0.0
    lo = float(min(ref.min(), cur.min()))
    hi = float(max(ref.max(), cur.max()))
    if not (np.isfinite(lo) and np.isfinite(hi)) or hi <= lo:
        return 0.0
    n_bins = max(2, min(10, min(ref.size, cur.size) // 15))
    edges = np.linspace(lo, hi, n_bins + 1)
    rc, _ = np.histogram(ref, bins=edges)
    cc, _ = np.histogram(cur, bins=edges)
    rp = (rc + 1.0) / (rc.sum() + n_bins)
    cp = (cc + 1.0) / (cc.sum() + n_bins)
    return float(jensenshannon(rp, cp))


def _wass_detect(reference: np.ndarray, current: np.ndarray) -> float:
    from scipy.stats import wasserstein_distance

    ref = np.asarray(reference, dtype=float).ravel()
    cur = np.asarray(current, dtype=float).ravel()
    return float(wasserstein_distance(ref, cur))


# ---------------------------------------------------------------------------
# Batch evaluation
# ---------------------------------------------------------------------------


def evaluate_batch_on_scenario(
    reference: np.ndarray,
    current: np.ndarray,
    thresholds: dict[str, float],
) -> dict[str, Any]:
    """Run all batch detectors on a single (reference, current) pair."""
    results: dict[str, Any] = {}
    n_features = current.shape[1]

    # Per-feature KS + PSI (a feature is drifted if flagged; overall if any).
    feature_flags: dict[str, bool] = {}
    drift_scores: dict[str, float] = {}

    # KS (1 - pvalue > 1-alpha  <-> pvalue < alpha)
    ks_scores = []
    for j in range(n_features):
        s = _ks_detect(reference[:, j], current[:, j])
        ks_scores.append(s)
        feature_flags[f"ks_f{j}"] = bool(s > (1.0 - thresholds["ks"]))
    drift_scores["ks"] = float(np.mean(ks_scores))
    results["ks_detected"] = bool(max(ks_scores) > (1.0 - thresholds["ks"]))
    results["ks_score"] = drift_scores["ks"]

    # PSI
    psi_scores = []
    for j in range(n_features):
        s = compute_psi(reference[:, j], current[:, j])
        psi_scores.append(s)
        feature_flags[f"psi_f{j}"] = bool(s > thresholds["psi"])
    drift_scores["psi"] = float(np.mean(psi_scores))
    results["psi_detected"] = bool(max(psi_scores) > thresholds["psi"])
    results["psi_score"] = drift_scores["psi"]

    # JS
    js_scores = []
    for j in range(n_features):
        s = _js_detect(reference[:, j], current[:, j])
        js_scores.append(s)
        feature_flags[f"js_f{j}"] = bool(s > thresholds["js"])
    drift_scores["js"] = float(np.mean(js_scores))
    results["js_detected"] = bool(max(js_scores) > thresholds["js"])
    results["js_score"] = drift_scores["js"]

    # Wasserstein (normalized against reference std for scale-invariance)
    wass_scores = []
    for j in range(n_features):
        ref_std = float(np.std(reference[:, j])) or 1.0
        s = _wass_detect(reference[:, j], current[:, j]) / ref_std
        wass_scores.append(s)
        feature_flags[f"wass_f{j}"] = bool(s > thresholds["wass"])
    drift_scores["wass"] = float(np.mean(wass_scores))
    results["wass_detected"] = bool(max(wass_scores) > thresholds["wass"])
    results["wass_score"] = drift_scores["wass"]

    # Multivariate energy distance
    mv = detect_multivariate_drift(reference, current, n_permutations=100, seed=SEED)
    results["mv_detected"] = bool(mv["drift_detected"])
    results["mv_score"] = float(mv["statistic"])

    results["feature_flags"] = feature_flags
    results["drift_scores"] = drift_scores
    return results


def batch_metrics(
    results: list[dict[str, Any]],
) -> dict[str, float]:
    """Aggregate precision/recall/F1/FPR/FNR across scenario results."""
    tp = sum(1 for r in results if r["detected"] and r["expected_drift"])
    fp = sum(1 for r in results if r["detected"] and not r["expected_drift"])
    tn = sum(1 for r in results if not r["detected"] and not r["expected_drift"])
    fn = sum(1 for r in results if not r["detected"] and r["expected_drift"])
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    fpr = fp / (fp + tn) if (fp + tn) else 0.0
    fnr = fn / (fn + tp) if (fn + tp) else 0.0
    return {
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "fpr": round(fpr, 4),
        "fnr": round(fnr, 4),
        "tp": tp, "fp": fp, "tn": tn, "fn": fn,
    }


# ---------------------------------------------------------------------------
# Streaming evaluation (detection delay + ARL)
# ---------------------------------------------------------------------------


def evaluate_streaming_on_scenario(
    stream: list[float],
    drift_at: int,
    detectors: dict[str, Any],
) -> dict[str, Any]:
    """Feed a stream to each streaming detector; record detection delay.

    detection_delay = first index >= drift_at where a detector signals, minus
    drift_at. None if never signals. ARL is measured on no_drift streams
    (drift_at = len(stream), i.e. never drifts).
    """
    outcomes: dict[str, Any] = {}
    for name, DetectorCls in detectors.items():
        det = DetectorCls()
        detection_index = None
        for i, value in enumerate(stream):
            alert = det.update(value)
            if alert.drift_detected and detection_index is None:
                detection_index = i
                break
        delay = (detection_index - drift_at) if detection_index is not None else None
        outcomes[name] = {
            "detected": detection_index is not None,
            "detection_index": detection_index,
            "delay": delay,
            "n_samples": len(stream),
        }
    return outcomes


def streaming_metrics(outcomes: list[dict[str, Any]], drift_at: int) -> dict[str, Any]:
    """Aggregate detection delay across streaming trial outcomes."""
    by_detector: dict[str, list[dict[str, Any]]] = {}
    for o in outcomes:
        by_detector.setdefault(o["detector"], []).append(o)

    aggregated: dict[str, Any] = {}
    for name, trials in by_detector.items():
        delays = [t["delay"] for t in trials if t["delay"] is not None]
        detected_count = sum(1 for t in trials if t["detected"])
        aggregated[name] = {
            "trials": len(trials),
            "detected": detected_count,
            "detection_rate": round(detected_count / len(trials), 4),
            "mean_delay": round(float(np.mean(delays)), 2) if delays else None,
            "p50_delay": round(_percentile(delays, 50), 2) if delays else None,
            "p95_delay": round(_percentile(delays, 95), 2) if delays else None,
            "max_delay": round(float(np.max(delays)), 2) if delays else None,
            "never_detected": len(trials) - detected_count,
        }
    return aggregated


# ---------------------------------------------------------------------------
# Threshold calibration (dev) and held-out evaluation
# ---------------------------------------------------------------------------


def calibrate_batch_thresholds(
    dev_scenarios: list[dict[str, Any]],
    n_features: int,
    candidate_thresholds: dict[str, list[float]],
) -> dict[str, float]:
    """Choose per-method thresholds maximizing F1 on the dev set.

    Dev scenarios must be disjoint from held-out evaluation scenarios.

    Detector scores are computed ONCE per scenario and cached, so sweeping
    thresholds is cheap (no recomputation of the expensive multivariate
    permutation test).
    """
    # Pre-compute detector scores for every dev scenario once.
    scored: list[dict[str, Any]] = []
    for scen in dev_scenarios:
        ref, cur = make_batch_scenario(
            drift_type=scen["drift_type"],
            intensity=scen["intensity"],
            n_samples=scen["n_samples"],
            n_features=n_features,
            seed=scen["seed"],
        )
        res = evaluate_batch_on_scenario(ref, cur, {
            "ks": 0.95, "psi": 0.10, "js": 0.10, "wass": 0.5,
        })
        res["expected_drift"] = scen["expected_drift"]
        scored.append(res)

    best: dict[str, float] = {
        "ks": 0.95, "psi": 0.10, "js": 0.10, "wass": 0.5,
    }

    for method, cands in candidate_thresholds.items():
        best_thr = best[method]
        best_f1 = -1.0
        for thr in cands:
            thr = float(thr)
            trial_results: list[dict[str, Any]] = []
            for res in scored:
                detected = bool(res["ks_detected"]) or bool(res["psi_detected"]) or \
                    bool(res["js_detected"]) or bool(res["wass_detected"]) or \
                    bool(res["mv_detected"])
                if method == "ks":
                    res["ks_detected"] = bool(res["ks_score"] > (1.0 - thr))
                elif method == "psi":
                    res["psi_detected"] = bool(res["psi_score"] > thr)
                elif method == "js":
                    res["js_detected"] = bool(res["js_score"] > thr)
                elif method == "wass":
                    res["wass_detected"] = bool(res["wass_score"] > thr)
                res["detected"] = bool(res["ks_detected"]) or bool(res["psi_detected"]) or \
                    bool(res["js_detected"]) or bool(res["wass_detected"]) or \
                    bool(res["mv_detected"])
                trial_results.append(res)
            m = batch_metrics(trial_results)
            if m["f1"] > best_f1:
                best_f1 = m["f1"]
                best_thr = thr
        best[method] = best_thr
    return best


# ---------------------------------------------------------------------------
# Feature contribution / root-cause
# ---------------------------------------------------------------------------


def feature_contribution(reference: np.ndarray, current: np.ndarray) -> list[dict[str, Any]]:
    """Per-feature drift contribution for root-cause diagnostics.

    Returns features ranked by PSI magnitude (descending). PSI is used as a
    *contribution signal*, not a proof of causation.
    """
    n_features = reference.shape[1]
    contribs = []
    for j in range(n_features):
        psi = compute_psi(reference[:, j], current[:, j])
        ks = _ks_detect(reference[:, j], current[:, j])
        contribs.append({
            "feature": f"f{j}",
            "psi": round(float(psi), 5),
            "ks_1_minus_p": round(float(ks), 5),
        })
    contribs.sort(key=lambda x: -x["psi"])
    return contribs


# ---------------------------------------------------------------------------
# Main benchmark
# ---------------------------------------------------------------------------


def build_scenario_matrix() -> list[dict[str, Any]]:
    """Build the batch scenario matrix: drift type × intensity × dimension ×
    sample size × seed. Each entry has a known expected_drift label."""
    drift_types = [
        "no_drift", "small_drift", "moderate_drift", "severe_drift",
        "scale_change", "covariate_shift", "feature_level_drift",
        "class_imbalance", "gradual_drift", "recurring_drift",
    ]
    intensities = [0.5, 1.0, 2.0]
    dimensions = [5]
    sample_sizes = [1000]
    seeds = [42, 43, 44]

    scenarios = []
    for dt in drift_types:
        for intensity in intensities:
            for dim in dimensions:
                for n in sample_sizes:
                    for seed in seeds:
                        expected = dt != "no_drift"
                        scenarios.append({
                            "drift_type": dt,
                            "intensity": intensity,
                            "n_features": dim,
                            "n_samples": n,
                            "seed": seed,
                            "expected_drift": expected,
                        })
    return scenarios


def main() -> int:
    print("=== ML Pipeline Monitor Drift Intelligence Benchmark ===", flush=True)

    n_features = 5
    scenarios = build_scenario_matrix()
    print(f"Total batch scenarios: {len(scenarios)}", flush=True)

    # Split: 60% dev (for threshold calibration), 40% held-out (final eval).
    rng = np.random.default_rng(SEED)
    order = rng.permutation(len(scenarios))
    n_dev = int(0.6 * len(scenarios))
    dev_idx = order[:n_dev]
    hold_idx = order[n_dev:]

    dev_scenarios = [scenarios[i] for i in dev_idx]
    holdout_scenarios = [scenarios[i] for i in hold_idx]
    print(f"Dev scenarios: {len(dev_scenarios)} | Held-out: {len(holdout_scenarios)}", flush=True)

    # ---- Calibrate thresholds on DEV ----
    candidate_thresholds = {
        "ks": [0.90, 0.95, 0.99],          # 1 - pvalue threshold
        "psi": [0.05, 0.10, 0.15, 0.25],
        "js": [0.05, 0.10, 0.15],
        "wass": [0.25, 0.5, 1.0],
    }
    thresholds = calibrate_batch_thresholds(dev_scenarios, n_features, candidate_thresholds)
    print(f"Calibrated thresholds (dev): {thresholds}", flush=True)

    # ---- Evaluate on HELD-OUT ----
    print("\nEvaluating batch detectors on held-out scenarios...", flush=True)
    method_results: dict[str, list[dict[str, Any]]] = {
        "KS": [], "PSI": [], "JS": [], "Wasserstein": [], "Multivariate": [],
    }
    t0 = time.perf_counter()
    for scen in holdout_scenarios:
        ref, cur = make_batch_scenario_with_quality(
            drift_type=scen["drift_type"],
            intensity=scen["intensity"],
            n_samples=scen["n_samples"],
            n_features=scen["n_features"],
            missing_fraction=0.05,
            noise_std=0.05,
            seed=scen["seed"],
        )
        res = evaluate_batch_on_scenario(ref, cur, thresholds)
        res["expected_drift"] = scen["expected_drift"]
        # Per-method detection.
        method_results["KS"].append({
            "detected": res["ks_detected"], "expected_drift": scen["expected_drift"],
        })
        method_results["PSI"].append({
            "detected": res["psi_detected"], "expected_drift": scen["expected_drift"],
        })
        method_results["JS"].append({
            "detected": res["js_detected"], "expected_drift": scen["expected_drift"],
        })
        method_results["Wasserstein"].append({
            "detected": res["wass_detected"], "expected_drift": scen["expected_drift"],
        })
        method_results["Multivariate"].append({
            "detected": res["mv_detected"], "expected_drift": scen["expected_drift"],
        })
    eval_sec = time.perf_counter() - t0

    methods_summary: dict[str, Any] = {}
    for name, trials in method_results.items():
        m = batch_metrics(trials)
        methods_summary[name] = m
        print(
            f"  {name:14s} P={m['precision']} R={m['recall']} F1={m['f1']} "
            f"FPR={m['fpr']} FNR={m['fnr']} (n={len(trials)})", flush=True
        )

    # ---- Streaming detection delay + ARL ----
    print("\nStreaming detection delay / ARL...", flush=True)
    stream_scenarios = make_stream_scenarios(
        intensities=[0.1, 0.2, 0.35], n_pre=400, n_post=800,
        seeds=[42, 43, 44],
    )
    detectors = {
        "ADWIN": ADWIN,
        "PageHinkley": PageHinkley,
        "DDM": DDM,
        "EDDM": EDDM,
    }
    stream_outcomes: list[dict[str, Any]] = []
    for scen in stream_scenarios:
        stream, drift_at = make_stream_scenario(
            pre_error_rate=scen["pre_error_rate"],
            post_error_rate=scen["post_error_rate"],
            n_pre=scen["n_pre"], n_post=scen["n_post"],
            seed=scen["seed"],
        )
        outcomes = evaluate_streaming_on_scenario(stream, drift_at, detectors)
        for name, o in outcomes.items():
            o["detector"] = name
            o["intensity"] = scen["intensity"]
            o["seed"] = scen["seed"]
            stream_outcomes.append(o)

    streaming_summary = streaming_metrics(stream_outcomes, drift_at=0)
    print("Streaming results:", flush=True)
    for name, s in streaming_summary.items():
        print(f"  {name}: detect_rate={s['detection_rate']} "
              f"mean_delay={s['mean_delay']} p50_delay={s['p50_delay']} "
              f"never={s['never_detected']}/{s['trials']}", flush=True)

    # ARL on no-drift streams (error rate constant, drift never comes).
    print("\nARL (no-drift false-alarm run length)...", flush=True)
    arl_results: dict[str, list[int]] = {name: [] for name in detectors}
    for seed in [42, 43, 44, 45, 46]:
        stream, _ = make_stream_scenario(
            pre_error_rate=0.1, post_error_rate=0.1,  # no drift
            n_pre=2000, n_post=0, seed=seed,
        )
        outcomes = evaluate_streaming_on_scenario(stream, drift_at=len(stream), detectors=detectors)
        for name, o in outcomes.items():
            # ARL = samples until false alarm; if none, censored at len(stream).
            arl_results[name].append(o["detection_index"] if o["detection_index"] is not None else len(stream))
    arl_summary = {}
    for name, vals in arl_results.items():
        arl_summary[name] = {
            "mean_arl": round(float(np.mean(vals)), 1),
            "min_arl": round(float(np.min(vals)), 1),
        }
        print(f"  {name}: mean ARL={arl_summary[name]['mean_arl']} "
              f"min ARL={arl_summary[name]['min_arl']}", flush=True)

    # ---- Feature contribution example on a drifted scenario ----
    print("\nFeature contribution (root-cause signal) example...", flush=True)
    ref, cur = make_batch_scenario(
        drift_type="feature_level_drift", intensity=1.0,
        n_samples=1000, n_features=10, seed=42,
    )
    contribs = feature_contribution(ref, cur)
    print("  Top contributing features (by PSI):", flush=True)
    for c in contribs[:5]:
        print(f"    {c['feature']}: PSI={c['psi']} KS={c['ks_1_minus_p']}", flush=True)

    # ---- Assemble results ----
    results = {
        "experiment_id": f"mlpm_drift_intelligence_{datetime.now(UTC).strftime('%Y%m%d_%H%M%S')}",
        "timestamp": datetime.now(UTC).isoformat(),
        "environment": {"python": sys.version, "device": "CPU-only"},
        "calibrated_thresholds": thresholds,
        "n_dev_scenarios": len(dev_scenarios),
        "n_holdout_scenarios": len(holdout_scenarios),
        "heldout_eval_sec": round(eval_sec, 2),
        "batch_methods": methods_summary,
        "streaming": streaming_summary,
        "arl": arl_summary,
        "feature_contribution_example": contribs,
    }
    out_path = EXPERIMENT_DIR / "mlpm_drift_intelligence.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults written to {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
