"""Quality checks for already segmented sensor data."""

from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np

from numpy.typing import ArrayLike

from .windowing import SignalWindow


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
    sensor_limits: tuple[ArrayLike, ArrayLike] | None = None,
    max_at_limit_fraction: float = 0.0,
) -> list[WindowQuality]:
    """Measure bad rows, counting a row once if any channel is affected.

    NaN and infinity count as nonfinite. When sensor_limits are supplied,
    finite values at or beyond either inclusive limit count as saturated.
    Bounds can be scalars or broadcast to the trailing feature axes. Fractions use all rows
    as the denominator. Windows are assessed in input order.
    """
    if not 0 <= max_nonfinite_fraction <= 1 or not 0 <= max_at_limit_fraction <= 1:
        raise ValueError("quality thresholds must be in [0, 1]")
    if sensor_limits is not None:
        lower, upper = (np.asarray(bound, dtype=float) for bound in sensor_limits)
        if not (np.isfinite(lower).all() and np.isfinite(upper).all() and np.all(lower < upper)):
            raise ValueError("sensor_limits must be finite and increasing")

    results = []
    for window in windows:
        samples = window.samples
        if samples.ndim == 0 or not samples.size or samples.dtype.kind not in "iuf":
            raise ValueError("window samples must be a nonempty real numeric array")

        finite = np.isfinite(samples)
        nonfinite_fraction = float((~finite).reshape(len(samples), -1).any(axis=1).mean())
        at_limit_fraction = None
        reasons = []
        if require_complete and not window.complete:
            reasons.append("incomplete")
        if nonfinite_fraction > max_nonfinite_fraction:
            reasons.append("nonfinite")
        if sensor_limits is not None:
            lower_bound = np.broadcast_to(lower, samples.shape[1:])
            upper_bound = np.broadcast_to(upper, samples.shape[1:])
            at_limit = finite & ((samples <= lower_bound) | (samples >= upper_bound))
            at_limit_fraction = float(at_limit.reshape(len(samples), -1).any(axis=1).mean())
            if at_limit_fraction > max_at_limit_fraction:
                reasons.append("sensor_limit")
        results.append(WindowQuality(nonfinite_fraction, at_limit_fraction, tuple(reasons)))
    return results
