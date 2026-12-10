"""Statistics shared by window-based inertial studies."""

import numpy as np
from numpy.typing import ArrayLike, NDArray

WINDOW_STATISTICS = ("mean", "std", "min", "max", "rms")


def window_statistics(samples: ArrayLike) -> NDArray[np.float64]:
    """Summarize a window across its sample axis.

    Accept (samples, channels) or (samples, sensors, channels). The last
    output axis groups channels by statistic, in WINDOW_STATISTICS order.
    """
    values = np.asarray(samples, dtype=float)
    if values.ndim not in (2, 3) or not all(values.shape):
        raise ValueError("Expected a nonempty window of channels, optionally grouped by sensor.")
    return np.concatenate((
        values.mean(axis=0), values.std(axis=0), values.min(axis=0), values.max(axis=0),
        np.sqrt(np.mean(np.square(values), axis=0)),
    ), axis=-1)
