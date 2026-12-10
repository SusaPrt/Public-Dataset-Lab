"""Distribution plots for subject recordings and inertial sensor readings."""

from collections.abc import Mapping
import math

import matplotlib.pyplot as plt
from matplotlib.figure import Figure
import numpy as np
from numpy.typing import ArrayLike

from .comparisons import plot_grouped_bars


def plot_subject_durations(
    sample_counts: Mapping[int, tuple[int, int]], *, sampling_rate_hz: float
) -> Figure:
    """Plot (annotated, unannotated) sample counts as minutes for each subject."""
    if not sample_counts or not math.isfinite(sampling_rate_hz) or sampling_rate_hz <= 0:
        raise ValueError("Provide subject counts and a positive sampling rate.")
    subjects = sorted(sample_counts)
    annotated, unannotated = np.asarray([sample_counts[subject] for subject in subjects]).T
    if np.any(annotated < 0) or np.any(unannotated < 0):
        raise ValueError("Sample counts must be nonnegative.")
    annotated = annotated / (60 * sampling_rate_hz)
    unannotated = unannotated / (60 * sampling_rate_hz)

    fig, ax = plt.subplots(figsize=(max(8, len(subjects) / 3), 4), layout="constrained")
    plot_grouped_bars(
        subjects, {"Annotated": annotated, "Unannotated / transient": unannotated},
        xlabel="Subject ID", ylabel="Recorded duration (min)", title="Recording duration by subject",
        stacked=True, colors=("tab:blue", "0.75"), ax=ax,
    )
    return fig


def plot_numeric_distributions(
    panels: Mapping[str, Mapping[str, ArrayLike]],
    *,
    units: Mapping[str, str] | None = None,
    whiskers: tuple[float, float] = (5, 95),
) -> Figure:
    """Plot finite numeric values grouped into named panels and series."""
    if not panels or any(not series for series in panels.values()):
        raise ValueError("Provide at least one series for each distribution panel.")
    height = max(3, max(map(len, panels.values())) * 0.45)
    fig, grid = plt.subplots(
        1, len(panels), squeeze=False, figsize=(6 * len(panels), height), layout="constrained",
    )
    for ax, (title, series) in zip(grid[0], panels.items(), strict=True):
        columns = [np.asarray(values, dtype=float).ravel() for values in series.values()]
        finite = [values[np.isfinite(values)] for values in columns]
        ax.boxplot(finite, orientation="horizontal", whis=whiskers, showfliers=False)
        ax.set_yticks(range(1, len(series) + 1), list(series))
        ax.invert_yaxis()
        ax.set(xlabel=units.get(title, "") if units else "", title=title)
        ax.grid(axis="x", alpha=0.25)
    return fig


def plot_imu_distributions(
    samples_by_position: Mapping[str, ArrayLike], *, acceleration_unit: str
) -> Figure:
    """Plot finite readings from arrays with columns acc xyz and gyro xyz.

    Boxes span the interquartile range and whiskers span the 5th to 95th
    percentiles. Channels with no finite readings have an empty row.
    """
    if not samples_by_position:
        raise ValueError("Provide at least one sensor position.")
    acceleration, gyroscope = {}, {}
    for position, signals in samples_by_position.items():
        values = np.asarray(signals)
        if values.ndim != 2 or values.shape[1] != 6:
            raise ValueError(f"{position} must have six channels: acc xyz and gyro xyz.")
        labels = [f"{position.capitalize()} · {axis}" for axis in "xyz"]
        acceleration.update(zip(labels, values[:, :3].T, strict=True))
        gyroscope.update(zip(labels, values[:, 3:].T, strict=True))

    return plot_numeric_distributions(
        {"Accelerometer": acceleration, "Gyroscope": gyroscope},
        units={"Accelerometer": acceleration_unit, "Gyroscope": "rad/s"},
    )
