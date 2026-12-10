"""Sliding windows for uniformly sampled recordings."""

from dataclasses import dataclass
import math
from typing import Iterator, Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray


@dataclass(frozen=True)
class SignalWindow:
    """A slice of one recording, with a half-open sample interval."""

    start: int
    stop: int
    samples: NDArray
    complete: bool


def segment_windows(
    signals: ArrayLike,
    *,
    sampling_rate_hz: float = 50,
    window_duration_s: float = 2.56,
    overlap_ratio: float = 0.5,
    incomplete: Literal["drop", "keep"] = "drop",
    timestamps_s: ArrayLike | None = None,
    max_gap_s: float | None = None,
) -> Iterator[SignalWindow]:
    """Segment one recording shaped (samples, ...), preserving trailing axes.

    Call separately for each subject and session. With timestamps, a gap above
    max_gap_s starts a new segment (default: 1.5 sampling periods). The sampling
    rate defines the window size even when there is timestamp jitter. Window
    length and stride are rounded to the nearest sample (ties rounded up).

    With incomplete="keep", emit the first short window on the stride grid at
    the end of each segment if it contains samples beyond the last full window.
    Samples are unmodified slices and may share memory with the input.
    """
    samples = np.asarray(signals)
    if samples.ndim == 0 or not all(samples.shape[1:]):
        raise ValueError("signals must have a leading sample axis and nonempty trailing axes")
    if not math.isfinite(sampling_rate_hz) or sampling_rate_hz <= 0:
        raise ValueError("sampling_rate_hz must be finite and positive")
    if not math.isfinite(window_duration_s) or window_duration_s <= 0:
        raise ValueError("window_duration_s must be finite and positive")
    if not 0 <= overlap_ratio < 1:
        raise ValueError("overlap_ratio must be in [0, 1)")
    if incomplete not in ("drop", "keep"):
        raise ValueError('incomplete must be "drop" or "keep"')

    nominal_size = sampling_rate_hz * window_duration_s
    if not math.isfinite(nominal_size) or nominal_size < 0.5:
        raise ValueError("window duration must round to at least one sample")
    size = math.floor(nominal_size + 0.5)
    stride = max(1, math.floor(size * (1 - overlap_ratio) + 0.5))

    split_points = []
    if timestamps_s is not None:
        timestamps = np.asarray(timestamps_s, dtype=float)
        if timestamps.shape != (len(samples),) or not np.isfinite(timestamps).all():
            raise ValueError("timestamps_s must contain one finite timestamp per sample")
        deltas = np.diff(timestamps)
        if np.any(deltas <= 0):
            raise ValueError("timestamps_s must be strictly increasing")
        gap = 1.5 / sampling_rate_hz if max_gap_s is None else max_gap_s
        if not math.isfinite(gap) or gap <= 0:
            raise ValueError("max_gap_s must be finite and positive")
        split_points = (np.flatnonzero(deltas > gap) + 1).tolist()
    elif max_gap_s is not None:
        raise ValueError("max_gap_s requires timestamps_s")

    boundaries = [0, *split_points, len(samples)]
    for left, right in zip(boundaries, boundaries[1:]):
        start = covered_until = left
        while start + size <= right:
            stop = start + size
            yield SignalWindow(start, stop, samples[start:stop], complete=True)
            covered_until = stop
            start += stride
        if incomplete == "keep" and covered_until < right:
            yield SignalWindow(start, right, samples[start:right], complete=False)


@dataclass(frozen=True)
class WindowSegmenter:
    """Store segmentation parameters for reuse across recordings."""

    sampling_rate_hz: float = 50
    window_duration_s: float = 2.56
    overlap_ratio: float = 0.5
    incomplete: Literal["drop", "keep"] = "drop"
    max_gap_s: float | None = None

    def transform(
        self, signals: ArrayLike, *, timestamps_s: ArrayLike | None = None,
    ) -> Iterator[SignalWindow]:
        return segment_windows(
            signals, sampling_rate_hz=self.sampling_rate_hz,
            window_duration_s=self.window_duration_s, overlap_ratio=self.overlap_ratio,
            incomplete=self.incomplete, timestamps_s=timestamps_s, max_gap_s=self.max_gap_s,
        )
