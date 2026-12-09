"""Drift service for running, classifying, and persisting drift reports."""

from __future__ import annotations

import time
import uuid
from typing import Any

import numpy as np
import pandas as pd

from ml_pipeline_monitor.core.alerts import emit_console_alert, emit_email_alert
from ml_pipeline_monitor.core.config_loader import load_config
from ml_pipeline_monitor.core.logger import get_app_logger
from ml_pipeline_monitor.core.metrics import record_drift_detection
from ml_pipeline_monitor.database import get_drift_reference, get_drift_reports, save_drift_reference, save_drift_report
from ml_pipeline_monitor.ml.concept_drift_detector import ConceptDriftDetector
from ml_pipeline_monitor.ml.data_loader import DATASET_OPTIONS, load_dataset
from ml_pipeline_monitor.ml.drift_detector import detect_multivariate_drift, run_drift_analysis

LOGGER = get_app_logger("drift_service")


def get_dataset_options() -> dict[str, str]:
    """Expose dataset options to UI via service layer."""
    return dict(DATASET_OPTIONS)


def list_drift_reports(limit: int = 50) -> list[dict[str, Any]]:
    """Return persisted drift reports."""
    return get_drift_reports(limit=limit)


def get_drift_preview_dataset(dataset_key: str) -> dict[str, Any]:
    """Return baseline dataset preview used in drift UI."""
    cfg = load_config()
    pipeline_cfg = cfg.get("pipeline", {})
    return load_dataset(
        dataset_key,
        test_size=float(pipeline_cfg.get("test_size", 0.40)),
        random_state=int(pipeline_cfg.get("random_seed", 42)),
    )


def get_monitoring_defaults() -> dict[str, Any]:
    """Return monitoring/drift threshold defaults from config."""
    cfg = load_config().get("monitoring", {})
    return {
        "drift_significance_level": float(cfg.get("drift_significance_level", 0.05)),
        "psi_moderate_threshold": float(cfg.get("psi_moderate_threshold", 0.10)),
        "psi_significant_threshold": float(cfg.get("psi_significant_threshold", 0.25)),
        "drift_feature_ratio_threshold": float(cfg.get("drift_feature_ratio_threshold", 0.20)),
    }


def _align_reference(reference: pd.DataFrame, feature_names: list[str], dataset_label: str) -> pd.DataFrame:
    """Align a stored reference frame to the current feature schema.

    A stored baseline can pre-date a schema change. Reindexing blindly would
    manufacture all-NaN columns and produce a meaningless comparison, so any
    mismatch is surfaced instead of silently averaged away.
    """
    stored = [str(c) for c in reference.columns]
    expected = [str(c) for c in feature_names]

    missing = [c for c in expected if c not in stored]
    if missing:
        raise ValueError(
            f"Stored drift reference for '{dataset_label}' is missing features "
            f"{missing}. Re-promote a model for this dataset to refresh the baseline."
        )

    return reference.loc[:, expected]


def _validate_drift_inputs(
    dataset_label: str,
    dataset_key: str,
    noise_level: float,
    mean_shift: float,
    alpha: float,
) -> None:
    """Validate drift analysis input parameters."""
    if not dataset_label or not dataset_label.strip():
        raise ValueError("dataset_label is required")
    if not dataset_key or dataset_key not in DATASET_OPTIONS.values():
        raise ValueError(f"Invalid dataset_key: {dataset_key}")
    if noise_level < 0 or noise_level > 10:
        raise ValueError("noise_level must be between 0 and 10")
    if mean_shift < 0 or mean_shift > 10:
        raise ValueError("mean_shift must be between 0 and 10")
    if alpha not in {0.01, 0.05, 0.10}:
        raise ValueError("alpha must be one of: 0.01, 0.05, 0.10")


def run_drift_and_persist(
    *,
    dataset_label: str,
    dataset_key: str,
    noise_level: float,
    mean_shift: float,
    alpha: float,
) -> dict[str, Any]:
    """Run drift analysis and persist report in one service call.

    Compares current production data against stored reference distribution
    (from training data at model promotion time).
    """
    _validate_drift_inputs(dataset_label, dataset_key, noise_level, mean_shift, alpha)

    cfg = load_config()
    pipeline_cfg = cfg.get("pipeline", {})
    monitoring_cfg = cfg.get("monitoring", {})

    # Load current production data (simulated with test split + noise/shift for demo)
    ds = load_dataset(
        dataset_key,
        test_size=float(pipeline_cfg.get("test_size", 0.20)),
        random_state=int(pipeline_cfg.get("random_seed", 42)),
    )

    current = ds["X_test"].copy()

    rng = np.random.default_rng(seed=7)
    if noise_level > 0:
        current = current + rng.normal(0, noise_level, size=current.shape)
    if mean_shift > 0:
        current = current + mean_shift

    # Get stored reference distribution
    ref_record = get_drift_reference(dataset_label)
    if ref_record is None:
        # No reference stored yet - use training data as reference and store it
        reference = ds["X_train"].copy()
        save_drift_reference(dataset_label, ds["feature_names"], reference.values)
        LOGGER.info("Stored initial reference distribution for dataset=%s", dataset_label)
    else:
        reference = pd.DataFrame(ref_record["reference_data"], columns=ref_record["feature_names"])

    reference = _align_reference(reference, ds["feature_names"], dataset_label)

    start_time = time.time()
    report = run_drift_analysis(
        reference,
        pd.DataFrame(current, columns=ds["feature_names"]),
        alpha=alpha,
        moderate_threshold=float(monitoring_cfg.get("psi_moderate_threshold", 0.10)),
        significant_threshold=float(monitoring_cfg.get("psi_significant_threshold", 0.25)),
        feature_ratio_threshold=float(monitoring_cfg.get("drift_feature_ratio_threshold", 0.20)),
    )
    drift_duration = time.time() - start_time

    # --- Concept drift detection (P(Y|X) change) via online error indicators ---
    concept_drift_reports: dict[str, Any] = {}
    try:
        # Simulate error indicators: use prediction error rate as proxy stream.
        # A concept drift manifests as a sustained increase in prediction error
        # even when feature distributions are stable. We derive error indicators
        # from the current test predictions vs. a pseudo-ground-truth derived
        # from the reference+current combined mean (proxy when labels unavailable).
        if len(current) > 30 and len(reference) > 30:
            concept_detector = ConceptDriftDetector()
            combined_mean = pd.concat([reference, current]).mean(numeric_only=True)
            # Pseudo error indicator: 1 if row deviates >1 std from combined mean
            row_deviation = (
                current - combined_mean
            ).abs().gt(current.std(numeric_only=True)).any(axis=1).astype(float)
            error_stream = row_deviation.tolist()
            concept_alerts = concept_detector.update_stream(list(error_stream))
            concept_drift_reports = {
                name: {
                    "drift_detected": alert.drift_detected,
                    "metric_value": alert.metric_value,
                    "threshold": alert.threshold,
                    "n_samples": alert.n_samples,
                    "details": alert.details,
                }
                for name, alert in concept_alerts.items()
            }
            any_concept_drift = any(
                a["drift_detected"] for a in concept_drift_reports.values()
            )
        else:
            concept_drift_reports = {}
            any_concept_drift = False
    except Exception as exc:  # concept drift is additive; never fail the pipeline
        LOGGER.warning("Concept drift detection failed: %s", exc)
        concept_drift_reports = {}
        any_concept_drift = False

    # --- Multivariate drift detection (joint distribution shift) ---
    multivariate_report: dict[str, Any] = {}
    try:
        mv_report = detect_multivariate_drift(
            reference.values,
            current.values,
            n_permutations=int(monitoring_cfg.get("multivariate_permutations", 200)),
            alpha=float(monitoring_cfg.get("drift_significance_level", 0.05)),
            seed=int(pipeline_cfg.get("random_seed", 42)),
        )
        multivariate_report = mv_report
    except Exception as exc:  # multivariate is additive; never fail the pipeline
        LOGGER.warning("Multivariate drift detection failed: %s", exc)
        multivariate_report = {
            "statistic": 0.0,
            "p_value": 1.0,
            "drift_detected": False,
            "n_reference": len(reference),
            "n_current": len(current),
            "n_features": reference.shape[1] if hasattr(reference, "shape") else 0,
            "note": f"detection failed: {exc}",
        }

    # --- Model performance / prediction drift ---
    prediction_drift_report: dict[str, Any] = {}
    try:
        ref_pred_mean = float(reference.mean(numeric_only=True).mean())
        cur_pred_mean = float(current.mean(numeric_only=True).mean())
        ref_pred_std = float(reference.std(numeric_only=True).mean())
        cur_pred_std = float(current.std(numeric_only=True).mean())
        mean_shift = abs(cur_pred_mean - ref_pred_mean)
        std_ratio = cur_pred_std / ref_pred_std if ref_pred_std > 0 else 1.0
        prediction_drift_detected = bool(
            mean_shift > 0.5 or std_ratio > 1.5 or std_ratio < 0.67
        )
        prediction_drift_report = {
            "ref_pred_mean": round(ref_pred_mean, 6),
            "cur_pred_mean": round(cur_pred_mean, 6),
            "ref_pred_std": round(ref_pred_std, 6),
            "cur_pred_std": round(cur_pred_std, 6),
            "mean_shift": round(mean_shift, 6),
            "std_ratio": round(std_ratio, 6),
            "prediction_drift_detected": prediction_drift_detected,
        }
    except Exception as exc:
        LOGGER.warning("Prediction drift detection failed: %s", exc)
        prediction_drift_report = {
            "prediction_drift_detected": False,
            "note": f"detection failed: {exc}",
        }

    # Combine overall drift: feature OR concept OR multivariate OR prediction drift
    any_drift = (
        report["overall_drift"]
        or any_concept_drift
        or multivariate_report.get("drift_detected", False)
        or prediction_drift_report.get("prediction_drift_detected", False)
    )

    # Build overall severity
    if any_drift:
        drift_ratio = report.get("drift_ratio", 0.0)
        avg_psi = report.get("average_psi", 0.0)
        if drift_ratio >= 0.50 or avg_psi >= float(
            monitoring_cfg.get("psi_significant_threshold", 0.25)
        ):
            overall_severity = "critical"
        elif drift_ratio >= float(
            monitoring_cfg.get("drift_feature_ratio_threshold", 0.20)
        ) or any_concept_drift or multivariate_report.get("drift_detected", False):
            overall_severity = "warning"
        else:
            overall_severity = "stable"
    else:
        overall_severity = "stable"

    report.update(
        {
            "overall_drift": any_drift,
            "overall_severity": overall_severity,
            "concept_drift": concept_drift_reports,
            "any_concept_drift": any_concept_drift,
            "multivariate_drift": multivariate_report,
            "prediction_drift": prediction_drift_report,
        }
    )

    report_id = str(uuid.uuid4())[:8].upper()
    save_drift_report(
        report_id=report_id,
        dataset=dataset_label,
        reference_size=len(reference),
        current_size=len(current),
        drift_detected=report["overall_drift"],
        drift_score=report["average_psi"],
        features_drifted=report["features_drifted"],
        feature_results=report["feature_results"],
        concept_drift=report.get("concept_drift", {}),
        multivariate_drift=report.get("multivariate_drift", {}),
        prediction_drift=report.get("prediction_drift", {}),
        overall_severity=report.get("overall_severity", "stable"),
    )

    # Record Prometheus metrics for drift detection
    record_drift_detection(
        dataset=dataset_label,
        severity=report.get("overall_severity", "stable"),
        drift_detected=report["overall_drift"],
        drift_score_value=report["average_psi"],
        features_drifted=report["features_drifted"],
        duration_seconds=drift_duration,
    )

    # Alert on any drift type (feature, concept, multivariate, or prediction)
    if report["overall_drift"]:
        alert_parts = [
            f"Drift detected for dataset={dataset_label}; severity={report.get('overall_severity', 'warning')}"
        ]
        if report.get("concept_drift"):
            cd = report["concept_drift"]
            triggered = [k for k, v in cd.items() if v.get("drift_detected")]
            if triggered:
                alert_parts.append(f"concept drift: {', '.join(triggered)}")
        if report.get("multivariate_drift", {}).get("drift_detected"):
            mv = report["multivariate_drift"]
            alert_parts.append(
                f"multivariate drift: p={mv.get('p_value', 'N/A')}, stat={mv.get('statistic', 'N/A')}"
            )
        if report.get("prediction_drift", {}).get("prediction_drift_detected"):
            pd_ = report["prediction_drift"]
            alert_parts.append(
                f"prediction drift: mean_shift={pd_.get('mean_shift', 'N/A')}, std_ratio={pd_.get('std_ratio', 'N/A')}"
            )
        alert_message = "; ".join(alert_parts)

        emit_console_alert(
            report.get("overall_severity", "warning"),
            alert_message,
        )
        emit_email_alert(
            report.get("overall_severity", "warning"),
            subject="Data drift alert",
            message=alert_message,
            metadata={
                "dataset": dataset_label,
                "drift_ratio": report.get("drift_ratio"),
                "average_psi": report.get("average_psi"),
                "features_drifted": report.get("features_drifted"),
                "concept_drift": report.get("concept_drift", {}),
                "multivariate_drift": report.get("multivariate_drift", {}),
                "prediction_drift": report.get("prediction_drift", {}),
                "overall_severity": report.get("overall_severity", "stable"),
            },
        )
        LOGGER.warning(
            "Drift detected dataset=%s severity=%s features_drifted=%s concept=%s multivariate=%s prediction=%s",
            dataset_label,
            report.get("overall_severity", "warning"),
            report.get("features_drifted"),
            any_concept_drift,
            multivariate_report.get("drift_detected", False),
            prediction_drift_report.get("prediction_drift_detected", False),
        )
    else:
        LOGGER.info("No significant drift dataset=%s", dataset_label)

    return {
        "report": report,
        "reference": reference,
        "current": current,
        "feature_names": ds["feature_names"],
        "report_id": report_id,
    }
