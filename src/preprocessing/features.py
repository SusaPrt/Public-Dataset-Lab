"""Configurable statistics for numeric arrays."""

from collections.abc import Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray

WINDOW_STATISTICS = ("mean", "std", "min", "max", "rms")
_REDUCERS = {"mean": np.mean, "std": np.std, "min": np.min, "max": np.max, "median": np.median}


class WindowStatistics:
    """Summarize samples without assuming a sensor layout.

    Each statistic reduces the sample axis. Results are concatenated along
    the last remaining axis, with statistics in the configured order.
    """

    def __init__(self, statistics: Sequence[str] = WINDOW_STATISTICS, *, sample_axis: int = 0):
        self.statistics = tuple(statistics)
        allowed = {*_REDUCERS, "rms"}
        if not self.statistics or any(name not in allowed for name in self.statistics):
            raise ValueError(f"Choose at least one statistic from {sorted(allowed)}.")
        if len(set(self.statistics)) != len(self.statistics):
            raise ValueError("Statistics must be unique.")
        self.sample_axis = sample_axis

    def feature_names(self, channels: Sequence[str]) -> list[str]:
        """Name the last output axis in the same order as transform."""
        return [f"{statistic}_{channel}" for statistic in self.statistics for channel in channels]

    def transform(self, samples: ArrayLike) -> NDArray[np.float64]:
        values = np.asarray(samples, dtype=float)
        if values.ndim == 0 or not values.size:
            raise ValueError("Expected a nonempty array with a sample axis.")

        features = []
        for name in self.statistics:
            if name == "rms":
                result = np.sqrt(np.mean(np.square(values), axis=self.sample_axis))
            else:
                result = _REDUCERS[name](values, axis=self.sample_axis)
            features.append(np.atleast_1d(result))
        return np.concatenate(features, axis=-1)


def window_statistics(samples: ArrayLike) -> NDArray[np.float64]:
    """Summarize samples with the default statistics along the first axis."""
    return WindowStatistics().transform(samples)
