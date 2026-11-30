"""Plots for continuous signals and their sliding windows."""

from collections.abc import Iterable, Sequence
import math

import matplotlib.pyplot as plt
from matplotlib.axes import Axes
import numpy as np
from numpy.typing import ArrayLike

from preprocessing import SignalWindow


def plot_signals(
    signals: ArrayLike,
    *,
    timestamps_s: ArrayLike | None = None,
    sampling_rate_hz: float | None = None,
    channel_names: Sequence[str] | None = None,
    ylabel: str = "Signal",
    ax: Axes | None = None,
) -> Axes:
    """Plot one or more channels against timestamps, elapsed time or sample index."""
    samples = np.asarray(signals)
    if samples.ndim == 1:
        samples = samples[:, None]
    if samples.ndim != 2 or not all(samples.shape):
        raise ValueError("signals must contain at least one sample and one channel")
    if channel_names is not None and len(channel_names) != samples.shape[1]:
        raise ValueError("supply one name per channel")
    if timestamps_s is not None and sampling_rate_hz is not None:
        raise ValueError("supply timestamps_s or sampling_rate_hz")
    x = np.arange(len(samples))
    xlabel = "Sample"
    if timestamps_s is not None:
        x = np.asarray(timestamps_s, dtype=float)
        if x.shape != (len(samples),) or not np.isfinite(x).all() or np.any(np.diff(x) <= 0):
            raise ValueError("timestamps_s must contain one increasing finite value per sample")
        xlabel = "Time (s)"
    elif sampling_rate_hz is not None:
        if not math.isfinite(sampling_rate_hz) or sampling_rate_hz <= 0:
            raise ValueError("sampling_rate_hz must be finite and positive")
        x = x / sampling_rate_hz
        xlabel = "Time (s)"

    if ax is None:
        _, ax = plt.subplots()
    for channel, values in enumerate(samples.T):
        label = None if channel_names is None else channel_names[channel]
        ax.plot(x, values, label=label)
    ax.set(xlabel=xlabel, ylabel=ylabel)
    if channel_names is not None:
        ax.legend()
    return ax


def plot_window_coverage(
    signals: ArrayLike,
    windows: Iterable[SignalWindow],
    *,
    timestamps_s: ArrayLike | None = None,
    sampling_rate_hz: float | None = None,
    channel_names: Sequence[str] | None = None,
    ylabel: str = "Signal",
    ax: Axes | None = None,
) -> Axes:
    """Shade window spans on a recording. Orange indicates a partial window."""
    ax = plot_signals(
        signals,
        timestamps_s=timestamps_s,
        sampling_rate_hz=sampling_rate_hz,
        channel_names=channel_names,
        ylabel=ylabel,
        ax=ax,
    )
    x = ax.lines[-1].get_xdata()
    for window in windows:
        if not 0 <= window.start < window.stop <= len(x):
            raise ValueError("window interval is outside the plotted recording")
        # End at the last included sample so shading does not extend into gaps.
        color = "tab:blue" if window.complete else "tab:orange"
        if window.stop - window.start == 1:
            ax.axvline(x[window.start], color=color, alpha=0.35)
        else:
            ax.axvspan(x[window.start], x[window.stop - 1], color=color, alpha=0.18)
    return ax
