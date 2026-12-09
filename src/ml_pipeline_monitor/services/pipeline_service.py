"""Pipeline service for manual and scheduled execution workflows."""

from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from typing import Any

import joblib

from ml_pipeline_monitor.core.alerts import emit_console_alert, emit_email_alert
from ml_pipeline_monitor.core.config_loader import get_artifact_dirs, load_config
from ml_pipeline_monitor.core.logger import get_app_logger
from ml_pipeline_monitor.core.metrics import (
    record_experiment,
    record_model_registration,
    record_pipeline_run,
)
from ml_pipeline_monitor.database import (
    create_dataset,
    create_dataset_version,
    create_lineage_edge,
    get_dataset_versions,
    get_experiments,
    save_experiment,
    save_model,
    save_schema_snapshot,
)
from ml_pipeline_monitor.ml.data_loader import DATASET_OPTIONS, get_feature_statistics, load_dataset
from ml_pipeline_monitor.ml.feature_store import load_cached_splits, make_feature_key, save_cached_splits
from ml_pipeline_monitor.ml.mlflow_tracker import log_pipeline_run
from ml_pipeline_monitor.ml.pipeline import CLF_REGISTRY, REG_REGISTRY, MLPipeline, PipelineResult

ProgressCallback = Callable[[str, float, str], None]
LOGGER = get_app_logger("pipeline_service")


def _retry_with_backoff(
    func: Callable,
    *args,
    max_retries: int = 3,
    base_delay: float = 1.0,
    max_delay: float = 30.0,
    **kwargs,
) -> Any:
    """Execute a function with bounded exponential backoff retry.

    Retries on any exception. Delays grow exponentially (base_delay * 2^attempt)
    capped at max_delay. On final failure, the last exception is re-raised.
    """
    last_exception: Exception | None = None
    for attempt in range(max_retries + 1):
        try:
            return func(*args, **kwargs)
        except Exception as exc:
            last_exception = exc
            if attempt < max_retries:
                delay = min(base_delay * (2**attempt), max_delay)
                LOGGER.warning(
                    "Pipeline attempt %d/%d failed: %s; retrying in %.1fs",
                    attempt + 1,
                    max_retries + 1,
                    exc,
                    delay,
                )
                time.sleep(delay)
            else:
                LOGGER.error(
                    "Pipeline failed after %d attempts: %s", max_retries + 1, exc
                )
    raise last_exception  # type: ignore[misc]


def list_experiments(limit: int = 200) -> list[dict[str, Any]]:
    """Return persisted experiments for analytics views."""
    return get_experiments(limit=limit)


def get_pipeline_defaults() -> dict[str, Any]:
    """Return default pipeline controls from config."""
    cfg = load_config().get("pipeline", {})
    return {
        "test_size": float(cfg.get("test_size", 0.20)),
        "cv_folds": int(cfg.get("cv_folds", 5)),
        "random_seed": int(cfg.get("random_seed", 42)),
        "n_jobs": int(cfg.get("n_jobs", -1)),
    }


def get_quality_gate_settings() -> dict[str, Any]:
    """Return data-quality gate settings from the monitoring config block."""
    cfg = load_config().get("monitoring", {}).get("data_quality", {}) or {}
    return {
        "enabled": bool(cfg.get("enabled", False)),
        "min_quality_score": float(cfg.get("min_quality_score", 75.0)),
    }


def get_dataset_options() -> dict[str, str]:
    """Expose dataset options to UI without direct core imports."""
    return dict(DATASET_OPTIONS)


def get_task_and_model_options(dataset_key: str) -> dict[str, Any]:
    """Resolve task type and available model choices for a dataset key."""
    app_cfg = load_config()
    ds_cfg = app_cfg.get("datasets", {})
    task = ds_cfg.get(dataset_key, {}).get("task")
    if task not in {"classification", "regression"}:
        clf_datasets = {"breast_cancer", "wine", "iris", "digits", "synthetic_clf"}
        task = "classification" if dataset_key in clf_datasets else "regression"

    return {
        "task": task,
        "model_options": list(CLF_REGISTRY.keys()) if task == "classification" else list(REG_REGISTRY.keys()),
    }


def get_dataset_preview(dataset_key: str, *, test_size: float, random_state: int) -> dict[str, Any]:
    """Load dataset preview and feature statistics for UI pages."""
    ds = load_dataset(dataset_key, test_size=float(test_size), random_state=int(random_state))
    feat_stats = get_feature_statistics(ds["X_train"])
    return {"dataset": ds, "feature_stats": feat_stats}


def _persist_artifacts(run_id: str, model: object, scaler: object) -> dict[str, str]:
    """Persist model and scaler using canonical artifact layout."""
    dirs = get_artifact_dirs()
    model_path = dirs["models"] / f"{run_id}_model.joblib"
    scaler_path = dirs["scalers"] / f"{run_id}_scaler.joblib"

    joblib.dump(model, model_path)
    if scaler is not None:
        joblib.dump(scaler, scaler_path)

    return {
        "model_path": str(model_path),
        "scaler_path": str(scaler_path),
    }


def _validate_pipeline_inputs(
    dataset_label: str,
    dataset_key: str,
    model_type: str,
    task: str,
    test_size: float,
    cv_folds: int,
    random_state: int,
) -> None:
    """Validate pipeline input parameters."""
    if not dataset_label or not dataset_label.strip():
        raise ValueError("dataset_label is required")
    if not dataset_key or dataset_key not in DATASET_OPTIONS.values():
        raise ValueError(f"Invalid dataset_key: {dataset_key}")
    if not model_type or model_type not in {**CLF_REGISTRY, **REG_REGISTRY}:
        raise ValueError(f"Unsupported model_type: {model_type}")
    if task not in {"classification", "regression"}:
        raise ValueError(f"Invalid task: {task}. Must be 'classification' or 'regression'")
    if not 0.05 <= test_size <= 0.5:
        raise ValueError("test_size must be between 0.05 and 0.5")
    if not 2 <= cv_folds <= 10:
        raise ValueError("cv_folds must be between 2 and 10")
    if random_state < 0:
        raise ValueError("random_state must be non-negative")


def run_pipeline_and_persist(
    *,
    dataset_label: str,
    dataset_key: str,
    model_type: str,
    task: str,
    params: dict[str, Any],
    test_size: float,
    cv_folds: int,
    random_state: int,
    progress_callback: ProgressCallback | None = None,
) -> dict[str, Any]:
    """Execute pipeline run end-to-end and persist experiment/model artifacts."""
    _validate_pipeline_inputs(dataset_label, dataset_key, model_type, task, test_size, cv_folds, random_state)

    app_cfg = load_config()
    pipeline_cfg = app_cfg.get("pipeline", {})
    quality_gate = get_quality_gate_settings()
    feature_key = make_feature_key(dataset_key, test_size, random_state)
    ds = load_cached_splits(feature_key)
    if ds is None:
        ds = load_dataset(
            dataset_key,
            test_size=float(test_size),
            random_state=int(random_state),
        )
        save_cached_splits(feature_key, ds)
        LOGGER.info("Feature store miss: cached new splits for key=%s", feature_key)
    else:
        LOGGER.info("Feature store hit: reused splits for key=%s", feature_key)

    try:
        pipeline = MLPipeline(
            dataset_name=dataset_label,
            model_type=model_type,
            task=task,
            params=params,
            cv_folds=int(cv_folds),
            random_state=int(random_state),
            n_jobs=int(pipeline_cfg.get("n_jobs", -1)),
            progress_callback=progress_callback,
            min_quality_score=quality_gate["min_quality_score"],
            enforce_quality_gate=quality_gate["enabled"],
        )

        result: PipelineResult = _retry_with_backoff(
            pipeline.run,
            ds["X_train"],
            ds["X_test"],
            ds["y_train"],
            ds["y_test"],
            max_retries=int(pipeline_cfg.get("pipeline_max_retries", 3)),
            base_delay=float(pipeline_cfg.get("pipeline_retry_base_delay", 1.0)),
            max_delay=float(pipeline_cfg.get("pipeline_retry_max_delay", 30.0)),
        )
    except Exception as exc:
        # Record failed pipeline run
        record_pipeline_run(
            status="failed",
            dataset=dataset_label,
            model_type=model_type,
            duration_seconds=0.0,
        )
        emit_console_alert("critical", f"Pipeline failure for dataset={dataset_label}: {exc}")
        emit_email_alert(
            "critical",
            subject="Pipeline failure detected",
            message=f"Pipeline run failed for dataset={dataset_label}, model={model_type}",
            metadata={"dataset": dataset_label, "model_type": model_type, "error": str(exc)},
        )
        LOGGER.exception("Pipeline run failed")
        raise

    # Record successful pipeline run
    record_pipeline_run(
        status="success",
        dataset=dataset_label,
        model_type=model_type,
        duration_seconds=result.duration,
    )

    save_experiment(
        run_id=result.run_id,
        name=f"{dataset_label} / {model_type}",
        dataset=dataset_label,
        model_type=model_type,
        task=task,
        params=params,
        metrics=result.metrics,
        duration=result.duration,
    )

    # Record experiment creation
    record_experiment(
        status="success",
        dataset=dataset_label,
        model_type=model_type,
    )

    artifact_paths = _persist_artifacts(result.run_id, result.model, result.scaler)

    model_record = save_model(
        model_id=result.run_id,
        run_id=result.run_id,
        name=model_type,
        dataset=dataset_label,
        model_type=model_type,
        task=task,
        metrics=result.metrics,
        artifact_path=artifact_paths["model_path"],
        params=params,
        experiment_id=result.run_id,
        confusion_matrix=result.confusion_mat,
        feature_importances=result.feature_importances,
    )

    # Record model registration
    # save_model() registers new models in "development"; labelling the metric
    # "staging" made the registration counter disagree with the registry.
    record_model_registration(
        dataset=dataset_label,
        model_type=model_type,
        stage="development",
    )

    _record_lineage(
        dataset_key=dataset_key,
        dataset_label=dataset_label,
        run_id=result.run_id,
        frame=ds["X_train"],
    )

    LOGGER.info(
        "Pipeline run completed run_id=%s dataset=%s model=%s version=%s",
        result.run_id,
        dataset_label,
        model_type,
        model_record.get("version"),
    )

    log_pipeline_run(
        run_name=f"{dataset_label}-{model_type}-{result.run_id}",
        params=params,
        metrics=result.metrics,
        artifact_path=artifact_paths["model_path"],
        model=result.model,
    )

    return {
        "result": result,
        "dataset": ds,
        "model_record": model_record,
        "artifacts": artifact_paths,
    }


def compute_next_run_ts(interval_minutes: int) -> datetime:
    """Return next scheduled run timestamp from now."""
    return datetime.now(UTC) + timedelta(minutes=max(1, int(interval_minutes)))


def should_trigger_scheduled_run(
    enabled: bool,
    next_run_at: datetime | None,
    now: datetime | None = None,
) -> bool:
    """Determine if the simulated cron run should trigger now."""
    if not enabled or next_run_at is None:
        return False

    now = now or datetime.now(UTC)
    return now >= next_run_at


def _record_lineage(*, dataset_key: str, dataset_label: str, run_id: str, frame: Any) -> None:
    """Record the dataset version, column schema, and dataset -> model edge.

    Lineage is supporting metadata: a training run that otherwise succeeded must
    not fail because provenance could not be written, so errors are logged.
    """
    try:
        create_dataset(dataset_id=dataset_key, dataset_name=dataset_label)

        existing = get_dataset_versions(dataset_key, limit=1)
        next_version = int(existing[0]["version"]) + 1 if existing else 1

        column_signature = "|".join(f"{col}:{frame[col].dtype}" for col in frame.columns)
        checksum = hashlib.sha256(f"{dataset_key}|{len(frame)}|{column_signature}".encode()).hexdigest()[:32]

        version_id = create_dataset_version(
            dataset_id=dataset_key,
            version=next_version,
            content_hash=checksum,
            row_count=int(len(frame)),
            column_count=int(frame.shape[1]),
            missing_values_summary=json.dumps({str(col): int(frame[col].isna().sum()) for col in frame.columns}),
        )

        for column in frame.columns:
            save_schema_snapshot(
                dataset_version_id=version_id,
                column_name=str(column),
                dtype=str(frame[column].dtype),
            )

        create_lineage_edge(
            edge_type="trained_on",
            from_dataset_id=dataset_key,
            from_version=next_version,
            to_run_id=run_id,
            to_model_id=run_id,
            note=f"pipeline run {run_id}",
        )
    except Exception as exc:
        LOGGER.warning("Failed to record lineage for run %s: %s", run_id, exc)
