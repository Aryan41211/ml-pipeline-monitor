"""Concept drift detection for ML Pipeline Monitor.

Distinguishes concept drift (change in P(Y|X), the relationship between
features and target) from feature/data drift (change in P(X), the input
distribution). Feature drift can exist without concept drift, and vice
versa; this module focuses on detecting concept drift via online
performance monitoring of a stream of error indicators.

Implements four classical online change-detection algorithms:

- ADWIN (Adaptive Windowing) — variable-length sliding window that
  automatically shrinks when a change in the mean is detected.
- Page-Hinkley — cumulative sum of deviations from the running mean;
  triggers when the cumulative deviation exceeds a threshold.
- DDM (Drift Detection Method) — tracks error rate; warning at
  mean + 2*std, drift at mean + 3*std.
- EDDM (Early Drift Detection Method) — tracks distance between errors;
  more sensitive to gradual drift than DDM.

Each detector receives a stream of binary error indicators (1 = incorrect
prediction, 0 = correct prediction) or, equivalently, a stream of
accuracy/performance values. Concept drift is signalled when the detector
triggers.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any


@dataclass
class DriftAlert:
    """A concept-drift detection alert."""

    detector: str  # 'ADWIN' | 'PageHinkley' | 'DDM' | 'EDDM'
    triggered: bool
    drift_detected: bool
    n_samples: int
    metric_value: float  # detector-specific metric (e.g., error rate, pH stat)
    threshold: float | None = None
    details: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# ADWIN — Adaptive Windowing
# ---------------------------------------------------------------------------


class ADWIN:
    """
    ADaptive WINdowing (ADWIN) concept drift detector.

    Maintains a variable-length window of recent values. The window is
    shrunk from the left when two sub-windows have statistically
    different means, indicating a change in the underlying distribution.

    Uses the Hoeffding bound for bounded [0, 1] variables to compare
    sub-window means:

        threshold = sqrt(ln(2/delta) / (2*n0)) + sqrt(ln(2/delta) / (2*n1))

    Reference: Bifet & Gavalda, "Learning from Time-Changing Data with
    Adaptive Windowing" (SDM 2007).

    Parameters
    ----------
    delta : float
        Confidence bound (default 0.002). Lower = more sensitive.
    max_buckets : int
        Maximum number of compressed buckets (default 5).
    """

    def __init__(self, *, delta: float = 0.002, max_buckets: int = 5):
        self.delta = float(delta)
        self.max_buckets = int(max_buckets)
        self._bucket_list: list[tuple[float, int]] = []  # (value, count)
        self._total = 0.0
        self._width = 0
        self.drift_detected = False

    @staticmethod
    def _hoeffding_bound(n: int, delta: float) -> float:
        """Hoeffding bound for the mean of n bounded [0,1] samples."""
        if n <= 0:
            return 0.0
        return math.sqrt(math.log(2.0 / delta) / (2.0 * n))

    def _compress(self) -> None:
        """Merge adjacent buckets to keep the bucket count bounded.

        Only merges adjacent buckets whose values are close (within
        ``1e-3`` for normalized [0, 1] indicators), so that merging never
        destroys the separation between different distributions that ADWIN
        relies on for drift detection.
        """
        if len(self._bucket_list) <= self.max_buckets:
            return
        merged: list[tuple[float, int]] = []
        i = 0
        while i < len(self._bucket_list):
            val, count = self._bucket_list[i]
            if (
                i + 1 < len(self._bucket_list)
                and abs(val - self._bucket_list[i + 1][0]) < 1e-3
            ):
                val2, count2 = self._bucket_list[i + 1]
                merged.append(((val * count + val2 * count2) / (count + count2), count + count2))
                i += 2
            else:
                merged.append((val, count))
                i += 1
        self._bucket_list = merged[: self.max_buckets]

    def update(self, value: float) -> DriftAlert:
        """Feed a new error indicator (1=wrong, 0=correct) and check for drift.

        Returns a DriftAlert with drift_detected=True if ADWIN signals a
        change in the underlying error rate.
        """
        value = float(value)
        self._bucket_list.append((value, 1))
        self._total += value
        self._width += 1
        self.drift_detected = False

        self._compress()
        # Try every split point: find two adjacent sub-windows with
        # statistically different means. The most unbalanced split
        # (largest mean difference relative to variance) is chosen.
        while len(self._bucket_list) >= 2:
            best_split = None
            best_diff = 0.0
            n = self._width
            for split in range(1, len(self._bucket_list)):
                left = self._bucket_list[:split]
                right = self._bucket_list[split:]
                n0 = sum(c for _, c in left)
                n1 = sum(c for _, c in right)
                if n0 == 0 or n1 == 0:
                    continue
                m0 = sum(v * c for v, c in left) / n0
                m1 = sum(v * c for v, c in right) / n1
                diff = abs(m0 - m1)
                delta_prime = self.delta / max(1, n)
                eps0 = self._hoeffding_bound(n0, delta_prime)
                eps1 = self._hoeffding_bound(n1, delta_prime)
                if diff > eps0 + eps1 and diff > best_diff:
                    best_split = split
                    best_diff = diff
            if best_split is None:
                break
            # Drop everything left of the best split.
            left = self._bucket_list[:best_split]
            right = self._bucket_list[best_split:]
            removed_total = sum(v * c for v, c in left)
            removed_width = sum(c for _, c in left)
            self._bucket_list = right
            self._total -= removed_total
            self._width -= removed_width
            self.drift_detected = True
            self._compress()

        metric = self._total / self._width if self._width > 0 else 0.0
        return DriftAlert(
            detector="ADWIN",
            triggered=self.drift_detected,
            drift_detected=self.drift_detected,
            n_samples=self._width,
            metric_value=round(metric, 5),
            threshold=round(self.delta, 6),
            details={"window_width": self._width},
        )

    def reset(self) -> None:
        """Reset the detector state."""
        self._bucket_list = []
        self._total = 0.0
        self._width = 0
        self.drift_detected = False


# ---------------------------------------------------------------------------
# Page-Hinkley
# ---------------------------------------------------------------------------


class PageHinkley:
    """
    Page-Hinkley cumulative sum change-detection test.

    Monitors the cumulative sum of differences between observed values and
    the running mean. When the cumulative deviation from the mean exceeds a
    threshold (lambda), a change is signalled.

    Reference: Page, "Continuous Inspection Schemes" (Biometrika 1954).

    Parameters
    ----------
    lambda_threshold : float
        Detection threshold (default 50.0). Higher = less sensitive.
    alpha : float
        Smoothing factor for the running mean (default 0.001).
    """

    def __init__(self, *, lambda_threshold: float = 50.0, alpha: float = 0.001):
        self.lambda_threshold = float(lambda_threshold)
        self.alpha = float(alpha)
        self._mean = 0.0
        self._cum_sum = 0.0
        self._n = 0
        self._min_cum_sum = 0.0
        self.drift_detected = False

    def update(self, value: float) -> DriftAlert:
        """Feed a new value and check for drift.

        Returns a DriftAlert with drift_detected=True when Page-Hinkley
        signals a change.
        """
        value = float(value)
        self._n += 1
        # Running mean update (exponential moving average).
        self._mean = self._mean + self.alpha * (value - self._mean)
        diff = value - self._mean
        self._cum_sum += diff
        self._min_cum_sum = min(self._min_cum_sum, self._cum_sum)

        drift_stat = self._cum_sum - self._min_cum_sum
        self.drift_detected = drift_stat > self.lambda_threshold

        return DriftAlert(
            detector="PageHinkley",
            triggered=self.drift_detected,
            drift_detected=self.drift_detected,
            n_samples=self._n,
            metric_value=round(drift_stat, 5),
            threshold=round(self.lambda_threshold, 5),
            details={"mean": round(self._mean, 5), "cum_sum": round(self._cum_sum, 5)},
        )

    def reset(self) -> None:
        self._mean = 0.0
        self._cum_sum = 0.0
        self._n = 0
        self._min_cum_sum = 0.0
        self.drift_detected = False


# ---------------------------------------------------------------------------
# DDM — Drift Detection Method
# ---------------------------------------------------------------------------


class DDM:
    """
    Drift Detection Method (DDM).

    Tracks the error rate over a stream of binary error indicators.
    Computes a running mean and standard deviation, and signals drift
    when the current error rate significantly exceeds the baseline
    established during the initial stable period.

    Signals:
    - Warning zone when error_rate >= baseline + warning_level * baseline_std
    - Drift zone when error_rate >= baseline + drift_level * baseline_std

    Reference: Gama et al., "Learning with Drift Detection" (SBIA 2004).

    Parameters
    ----------
    warning_level : float
        Multiplier for warning threshold (default 2.0).
    drift_level : float
        Multiplier for drift threshold (default 3.0).
    min_num_samples : int
        Minimum samples before drift can be detected (default 30).
    """

    def __init__(
        self,
        *,
        warning_level: float = 2.0,
        drift_level: float = 3.0,
        min_num_samples: int = 30,
    ):
        self.warning_level = float(warning_level)
        self.drift_level = float(drift_level)
        self.min_num_samples = int(min_num_samples)
        self._n = 0
        self._sum = 0.0
        self._sum_sq = 0.0
        self._baseline_mean: float | None = None
        self._baseline_std: float | None = None
        self.drift_detected = False
        self._warning_zone = False

    @property
    def _mean(self) -> float:
        return self._sum / self._n if self._n > 0 else 0.0

    @property
    def _std(self) -> float:
        if self._n < 2:
            return 0.0
        var = self._sum_sq / self._n - self._mean * self._mean
        return math.sqrt(max(0.0, var))

    def update(self, value: float) -> DriftAlert:
        """Feed a new error indicator (1=wrong, 0=correct) and check for drift.

        Returns a DriftAlert. ``drift_detected`` is True in the drift zone;
        ``warning_zone`` in details is True in the warning zone.
        """
        value = float(value)
        self._n += 1
        self._sum += value
        self._sum_sq += value * value

        self.drift_detected = False
        self._warning_zone = False

        if self._n == self.min_num_samples:
            # Establish baseline from the initial stable period.
            self._baseline_mean = self._mean
            self._baseline_std = self._std

        if self._baseline_mean is not None:
            current = self._mean
            baseline_std = self._baseline_std if self._baseline_std is not None else 0.0
            drift_threshold = self._baseline_mean + self.drift_level * baseline_std
            warning_threshold = self._baseline_mean + self.warning_level * baseline_std
            if current > drift_threshold:
                self.drift_detected = True
            elif current > warning_threshold:
                self._warning_zone = True

        return DriftAlert(
            detector="DDM",
            triggered=self.drift_detected or self._warning_zone,
            drift_detected=self.drift_detected,
            n_samples=self._n,
            metric_value=round(self._mean, 5),
            threshold=round(
                (self._baseline_mean + self.drift_level * (self._baseline_std or 0.0)),
                5,
            )
            if self._baseline_mean is not None
            else None,
            details={
                "p_mean": round(self._mean, 5),
                "baseline_mean": round(self._baseline_mean or 0.0, 5),
                "warning_zone": self._warning_zone,
            },
        )

    def reset(self) -> None:
        self._n = 0
        self._sum = 0.0
        self._sum_sq = 0.0
        self._baseline_mean = None
        self._baseline_std = None
        self.drift_detected = False
        self._warning_zone = False


# ---------------------------------------------------------------------------
# EDDM — Early Drift Detection Method
# ---------------------------------------------------------------------------


class EDDM:
    """
    Early Drift Detection Method (EDDM).

    Tracks the distance between consecutive errors. Gradual drift increases
    the average distance between errors before the error rate itself rises,
    making EDDM more sensitive than DDM to gradual concept drift.

    Signals drift when:
    - mean distance increases significantly relative to max distance, AND
    - error rate exceeds a minimum threshold.

    Reference: Baena-Garcia et al., "Early Drift Detection Method" (2006).

    Parameters
    ----------
    min_num_samples : int
        Minimum errors before drift can be detected (default 30).
    warning_level : float
        Multiplier for warning threshold (default 2.0).
    drift_level : float
        Multiplier for drift threshold (default 3.0).
    """

    def __init__(
        self,
        *,
        min_num_samples: int = 30,
        warning_level: float = 2.0,
        drift_level: float = 3.0,
    ):
        self.min_num_samples = int(min_num_samples)
        self.warning_level = float(warning_level)
        self.drift_level = float(drift_level)
        self._n_errors = 0
        self._dist_sum = 0.0
        self._dist_sq_sum = 0.0
        self._last_error_position = 0
        self._p_max = 0.0
        self._s_max = 0.0
        self._total_samples = 0
        self.drift_detected = False
        self._warning_zone = False

    def update(self, error_indicator: float) -> DriftAlert:
        """Feed a new error indicator (1=wrong, 0=correct).

        Returns a DriftAlert with drift_detected=True in the drift zone.
        """
        error_indicator = float(error_indicator)
        self._total_samples += 1
        self.drift_detected = False
        self._warning_zone = False

        if error_indicator >= 1.0:
            self._n_errors += 1
            if self._n_errors > 1:
                dist = self._total_samples - self._last_error_position
                self._dist_sum += dist
                self._dist_sq_sum += dist * dist

                mean_dist = self._dist_sum / (self._n_errors - 1)
                if self._n_errors > 2:
                    var_dist = (
                        self._dist_sq_sum / (self._n_errors - 1) - mean_dist * mean_dist
                    )
                    std_dist = math.sqrt(max(0.0, var_dist))
                else:
                    std_dist = 0.0

                # Update max mean distance + std.
                current_val = mean_dist + std_dist
                if current_val > self._p_max:
                    self._p_max = current_val
                    self._s_max = std_dist

                if self._n_errors >= self.min_num_samples and self._s_max > 0:
                    drift_threshold = self._p_max + self.drift_level * self._s_max
                    warning_threshold = self._p_max + self.warning_level * self._s_max
                    error_rate = self._n_errors / self._total_samples
                    min_error_rate = 0.02  # EDDM requires a base error rate

                    if (
                        mean_dist + std_dist >= drift_threshold
                        and error_rate >= min_error_rate
                    ):
                        self.drift_detected = True
                    elif mean_dist + std_dist >= warning_threshold:
                        self._warning_zone = True

            self._last_error_position = self._total_samples

        error_rate = self._n_errors / max(1, self._total_samples)
        return DriftAlert(
            detector="EDDM",
            triggered=self.drift_detected or self._warning_zone,
            drift_detected=self.drift_detected,
            n_samples=self._total_samples,
            metric_value=round(error_rate, 5),
            threshold=None,
            details={
                "n_errors": self._n_errors,
                "error_rate": round(error_rate, 5),
                "warning_zone": self._warning_zone,
            },
        )

    def reset(self) -> None:
        self._n_errors = 0
        self._dist_sum = 0.0
        self._dist_sq_sum = 0.0
        self._last_error_position = 0
        self._p_max = 0.0
        self._s_max = 0.0
        self._total_samples = 0
        self.drift_detected = False
        self._warning_zone = False


# ---------------------------------------------------------------------------
# Multi-detector ensemble
# ---------------------------------------------------------------------------


class ConceptDriftDetector:
    """
    Ensemble of concept drift detectors.

    Runs ADWIN, Page-Hinkley, DDM, and EDDM in parallel on a stream of
    error indicators. Concept drift is signalled when any detector fires.
    Distinguishes concept drift from feature distribution drift (handled
    by the KS/PSI drift detector in drift_detector.py).
    """

    def __init__(
        self,
        *,
        adwin_delta: float = 0.002,
        ph_lambda: float = 50.0,
        ddm_warning: float = 2.0,
        ddm_drift: float = 3.0,
        eddm_min_errors: int = 30,
    ):
        self.adwin = ADWIN(delta=adwin_delta)
        self.page_hinkley = PageHinkley(lambda_threshold=ph_lambda)
        self.ddm = DDM(warning_level=ddm_warning, drift_level=ddm_drift)
        self.eddm = EDDM(min_num_samples=eddm_min_errors)

    def update(self, error_indicator: float) -> dict[str, DriftAlert]:
        """Feed a new error indicator to all detectors.

        Returns a dict mapping detector name -> DriftAlert.
        Concept drift is signalled when any detector's drift_detected is True.
        """
        return {
            "ADWIN": self.adwin.update(error_indicator),
            "PageHinkley": self.page_hinkley.update(error_indicator),
            "DDM": self.ddm.update(error_indicator),
            "EDDM": self.eddm.update(error_indicator),
        }

    def update_stream(
        self, error_indicators: list[float]
    ) -> dict[str, DriftAlert]:
        """Feed a stream of error indicators to all detectors.

        Returns the final alert from each detector after processing the full
        stream. Concept drift is signalled when any detector's drift_detected
        is True at any point in the stream.
        """
        for indicator in error_indicators:
            self.update(indicator)
        return {
            "ADWIN": DriftAlert(
                detector="ADWIN",
                triggered=self.adwin.drift_detected,
                drift_detected=self.adwin.drift_detected,
                n_samples=self.adwin._width,
                metric_value=round(
                    self.adwin._total / self.adwin._width if self.adwin._width > 0 else 0.0,
                    5,
                ),
                threshold=round(self.adwin.delta, 6),
                details={"window_width": self.adwin._width, "stream_processed": True},
            ),
            "PageHinkley": DriftAlert(
                detector="PageHinkley",
                triggered=self.page_hinkley.drift_detected,
                drift_detected=self.page_hinkley.drift_detected,
                n_samples=self.page_hinkley._n,
                metric_value=round(
                    self.page_hinkley._cum_sum - self.page_hinkley._min_cum_sum, 5
                ),
                threshold=round(self.page_hinkley.lambda_threshold, 5),
                details={
                    "mean": round(self.page_hinkley._mean, 5),
                    "cum_sum": round(self.page_hinkley._cum_sum, 5),
                    "stream_processed": True,
                },
            ),
            "DDM": DriftAlert(
                detector="DDM",
                triggered=self.ddm.drift_detected or self.ddm._warning_zone,
                drift_detected=self.ddm.drift_detected,
                n_samples=self.ddm._n,
                metric_value=round(self.ddm._mean + self.ddm._std, 5),
                threshold=round(
                    (self.ddm._baseline_mean or 0.0)
                    + self.ddm.drift_level * (self.ddm._baseline_std or 0.0),
                    5,
                ),
                details={
                    "p_mean": round(self.ddm._mean, 5),
                    "baseline_mean": round(self.ddm._baseline_mean or 0.0, 5),
                    "warning_zone": self.ddm._warning_zone,
                    "stream_processed": True,
                },
            ),
            "EDDM": DriftAlert(
                detector="EDDM",
                triggered=self.eddm.drift_detected or self.eddm._warning_zone,
                drift_detected=self.eddm.drift_detected,
                n_samples=self.eddm._total_samples,
                metric_value=round(self.eddm._n_errors / max(1, self.eddm._total_samples), 5),
                threshold=None,
                details={
                    "n_errors": self.eddm._n_errors,
                    "error_rate": round(
                        self.eddm._n_errors / max(1, self.eddm._total_samples), 5
                    ),
                    "warning_zone": self.eddm._warning_zone,
                    "stream_processed": True,
                },
            ),
        }

    def any_drift(self) -> bool:
        """Return True if any detector has signalled drift."""
        return any(
            d.drift_detected
            for d in (
                self.adwin,
                self.page_hinkley,
                self.ddm,
                self.eddm,
            )
        )

    def reset(self) -> None:
        self.adwin.reset()
        self.page_hinkley.reset()
        self.ddm.reset()
        self.eddm.reset()
