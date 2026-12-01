"""Distribution plots for subject recordings and inertial sensor readings."""

from collections.abc import Mapping
import math

import matplotlib.pyplot as plt
from matplotlib.figure import Figure
import numpy as np
from numpy.typing import ArrayLike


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
    positions = np.arange(len(subjects))
    ax.bar(positions, annotated, label="Annotated", color="tab:blue")
    ax.bar(positions, unannotated, bottom=annotated, label="Unannotated / transient", color="0.75")
    ax.set_xticks(positions, subjects)
    ax.set(xlabel="Subject ID", ylabel="Recorded duration (min)", title="Recording duration by subject")
    ax.legend()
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
    acceleration, gyroscope, labels = [], [], []
    for position, signals in samples_by_position.items():
        values = np.asarray(signals)
        if values.ndim != 2 or values.shape[1] != 6:
            raise ValueError(f"{position} must have six channels: acc xyz and gyro xyz.")
        finite = [column[np.isfinite(column)] for column in values.T]
        acceleration.extend(finite[:3])
        gyroscope.extend(finite[3:])
        labels.extend(f"{position.capitalize()} · {axis}" for axis in "xyz")

    fig, axes = plt.subplots(
        1, 2, figsize=(12, max(3, len(labels) * 0.45)), layout="constrained",
    )
    for ax, values, title, unit in zip(
        axes, (acceleration, gyroscope), ("Accelerometer", "Gyroscope"),
        (acceleration_unit, "rad/s"), strict=True,
    ):
        ax.boxplot(values, orientation="horizontal", whis=(5, 95), showfliers=False)
        ax.set_yticks(range(1, len(labels) + 1), labels)
        ax.invert_yaxis()
        ax.set(xlabel=unit, title=title)
        ax.grid(axis="x", alpha=0.25)
    return fig
