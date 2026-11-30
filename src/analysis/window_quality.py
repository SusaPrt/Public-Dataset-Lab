"""Quality checks for already segmented sensor data."""

from collections.abc import Iterable
from dataclasses import dataclass
import math

import numpy as np

from preprocessing.windowing import SignalWindow


@dataclass(frozen=True)
class WindowQuality:
    """Measured fractions and all reasons for rejecting a window."""

    nonfinite_fraction: float
    at_limit_fraction: float | None
    rejection_reasons: tuple[str, ...]

    @property
    def accepted(self) -> bool:
        return not self.rejection_reasons


def assess_window_quality(
    windows: Iterable[SignalWindow],
    *,
    require_complete: bool = True,
    max_nonfinite_fraction: float = 0.0,
    sensor_limits: tuple[float, float] | None = None,
    max_at_limit_fraction: float = 0.0,
) -> list[WindowQuality]:
    """Measure bad rows, counting a row once if any channel is affected.

    NaN and infinity count as nonfinite. When sensor_limits are supplied,
    finite values at or beyond either inclusive limit count as saturated.
    Use bounds suitable for all supplied channels. Fractions use all rows
    as the denominator. Windows are assessed in input order.
    """
    if not 0 <= max_nonfinite_fraction <= 1 or not 0 <= max_at_limit_fraction <= 1:
        raise ValueError("quality thresholds must be in [0, 1]")
    if sensor_limits is not None:
        lower, upper = sensor_limits
        if not (math.isfinite(lower) and math.isfinite(upper) and lower < upper):
            raise ValueError("sensor_limits must be finite and increasing")

    results = []
    for window in windows:
        samples = window.samples
        if samples.ndim == 1:
            samples = samples[:, None]
        if samples.ndim != 2 or not all(samples.shape) or samples.dtype.kind not in "iuf":
            raise ValueError("window samples must be a nonempty real numeric array")

        finite = np.isfinite(samples)
        nonfinite_fraction = float(np.any(~finite, axis=1).mean())
        at_limit_fraction = None
        reasons = []
        if require_complete and not window.complete:
            reasons.append("incomplete")
        if nonfinite_fraction > max_nonfinite_fraction:
            reasons.append("nonfinite")
        if sensor_limits is not None:
            at_limit = finite & ((samples <= lower) | (samples >= upper))
            at_limit_fraction = float(np.any(at_limit, axis=1).mean())
            if at_limit_fraction > max_at_limit_fraction:
                reasons.append("sensor_limit")
        results.append(WindowQuality(nonfinite_fraction, at_limit_fraction, tuple(reasons)))
    return results
