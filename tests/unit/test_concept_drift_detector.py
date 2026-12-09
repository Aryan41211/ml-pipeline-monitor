"""Tests for concept drift detection algorithms.

Tests ADWIN, Page-Hinkley, DDM, EDDM, and the ConceptDriftDetector ensemble.
These algorithms detect concept drift (change in P(Y|X)) via a stream of
binary error indicators, distinct from feature/data drift (change in P(X)).
"""

from __future__ import annotations

import numpy as np
import pytest

from ml_pipeline_monitor.ml.concept_drift_detector import (
    ADWIN,
    ConceptDriftDetector,
    DDM,
    EDDM,
    PageHinkley,
)


class TestADWIN:
    """Tests for ADWIN adaptive windowing."""

    def test_no_drift_on_stationary_stream(self):
        """Constant stream should not trigger drift."""
        detector = ADWIN(delta=0.01)
        drift_count = 0
        for _ in range(200):
            alert = detector.update(0.0)
            if alert.drift_detected:
                drift_count += 1
        assert drift_count == 0, f"Expected 0 drifts on stationary stream, got {drift_count}"

    def test_detects_abrupt_mean_shift(self):
        """Stream shifting from 0.0 to 1.0 should trigger drift."""
        detector = ADWIN(delta=0.01)  # more sensitive for test
        drift_detected = False
        # First half: all zeros
        for _ in range(100):
            alert = detector.update(0.0)
            if alert.drift_detected:
                drift_detected = True
                break
        assert not drift_detected, "Should not detect drift on stationary zero stream"
        # Second half: all ones — should trigger drift
        for _ in range(200):
            alert = detector.update(1.0)
            if alert.drift_detected:
                drift_detected = True
                break
        assert drift_detected, "ADWIN should detect abrupt shift from 0 to 1"

    def test_returns_valid_alert(self):
        """update() should return a DriftAlert with expected fields."""
        detector = ADWIN()
        alert = detector.update(1.0)
        assert alert.detector == "ADWIN"
        assert isinstance(alert.drift_detected, bool)
        assert alert.n_samples >= 1
        assert isinstance(alert.metric_value, float)

    def test_reset(self):
        """reset() should clear detector state."""
        detector = ADWIN()
        detector.update(1.0)
        detector.update(1.0)
        detector.reset()
        assert detector._width == 0
        assert detector._total == 0.0
        assert detector._bucket_list == []
        assert not detector.drift_detected


class TestPageHinkley:
    """Tests for Page-Hinkley cumulative sum detector."""

    def test_no_drift_on_stationary_stream(self):
        detector = PageHinkley(lambda_threshold=50.0)
        drift_count = 0
        for _ in range(200):
            alert = detector.update(0.0)
            if alert.drift_detected:
                drift_count += 1
        assert drift_count == 0

    def test_detects_abrupt_shift(self):
        detector = PageHinkley(lambda_threshold=10.0, alpha=0.01)
        drift_detected = False
        # Stationary zeros
        for _ in range(50):
            detector.update(0.0)
        # Abrupt shift to ones
        for _ in range(200):
            alert = detector.update(1.0)
            if alert.drift_detected:
                drift_detected = True
                break
        assert drift_detected, "Page-Hinkley should detect abrupt shift"

    def test_returns_valid_alert(self):
        detector = PageHinkley()
        alert = detector.update(0.5)
        assert alert.detector == "PageHinkley"
        assert isinstance(alert.metric_value, float)

    def test_reset(self):
        detector = PageHinkley()
        detector.update(1.0)
        detector.update(0.0)
        detector.reset()
        assert detector._n == 0
        assert detector._mean == 0.0
        assert detector._cum_sum == 0.0


class TestDDM:
    """Tests for DDM (Drift Detection Method)."""

    def test_no_drift_on_stationary_stream(self):
        detector = DDM(min_num_samples=30)
        drift_count = 0
        for _ in range(200):
            alert = detector.update(0.0)
            if alert.drift_detected:
                drift_count += 1
        assert drift_count == 0

    def test_detects_error_rate_increase(self):
        """Stream shifting from zero error to full error should trigger drift."""
        detector = DDM(min_num_samples=30, drift_level=2.0)
        drift_detected = False
        # Zero error rate for 100 samples
        for _ in range(100):
            detector.update(0.0)
        # Full error rate — should trigger drift quickly
        for _ in range(100):
            alert = detector.update(1.0)
            if alert.drift_detected:
                drift_detected = True
                break
        assert drift_detected, "DDM should detect shift from 0% to 100% error rate"

    def test_warning_zone_field_exists(self):
        """DDM alert details should contain warning_zone boolean."""
        detector = DDM(min_num_samples=30, warning_level=2.0, drift_level=3.0)
        rng = np.random.default_rng(7)
        for _ in range(100):
            err = 1.0 if rng.random() < 0.30 else 0.0
            alert = detector.update(err)
        assert "warning_zone" in alert.details
        assert isinstance(alert.details["warning_zone"], bool)

    def test_reset(self):
        detector = DDM()
        detector.update(1.0)
        detector.reset()
        assert detector._n == 0
        assert detector._sum == 0.0
        assert detector._baseline_mean is None


class TestEDDM:
    """Tests for EDDM (Early Drift Detection Method)."""

    def test_no_drift_on_stationary_stream(self):
        detector = EDDM(min_num_samples=30)
        drift_count = 0
        for _ in range(500):
            alert = detector.update(0.0)
            if alert.drift_detected:
                drift_count += 1
        assert drift_count == 0

    def test_returns_valid_alert(self):
        detector = EDDM()
        alert = detector.update(1.0)
        assert alert.detector == "EDDM"
        assert "n_errors" in alert.details
        assert "error_rate" in alert.details
        assert isinstance(alert.n_samples, int)
        assert alert.n_samples > 0

    def test_reset(self):
        detector = EDDM()
        detector.update(1.0)
        detector.reset()
        assert detector._total_samples == 0
        assert detector._n_errors == 0


class TestConceptDriftDetectorEnsemble:
    """Tests for the multi-detector ensemble."""

    def test_any_drift(self):
        ensemble = ConceptDriftDetector()
        # Stationary stream: no drift
        for _ in range(100):
            ensemble.update(0.0)
        assert not ensemble.any_drift()
        # Abrupt shift to all ones: should trigger some detector
        triggered = False
        for _ in range(300):
            ensemble.update(1.0)
            if ensemble.any_drift():
                triggered = True
                break
        assert triggered, "Ensemble should detect abrupt shift via at least one detector"

    def test_update_returns_all_detectors(self):
        ensemble = ConceptDriftDetector()
        alerts = ensemble.update(1.0)
        assert set(alerts.keys()) == {"ADWIN", "PageHinkley", "DDM", "EDDM"}
        for name, alert in alerts.items():
            assert alert.detector == name
            assert isinstance(alert.drift_detected, bool)

    def test_reset(self):
        ensemble = ConceptDriftDetector()
        ensemble.update(1.0)
        ensemble.update(0.0)
        ensemble.reset()
        assert not ensemble.any_drift()
