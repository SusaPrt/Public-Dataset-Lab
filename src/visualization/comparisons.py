"""Comparison plots shared across studies."""

from collections.abc import Mapping, Sequence
from math import ceil

import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure
import numpy as np
from numpy.typing import ArrayLike


def plot_confusion_matrices(
    comparisons: Mapping[str, tuple[ArrayLike, ArrayLike]],
    *,
    labels: Sequence,
    display_labels: Sequence[str] | None = None,
    columns: int = 3,
    annotate: bool = False,
) -> Figure:
    """Compare true-normalized confusion matrices with a common color scale."""
    from sklearn.metrics import ConfusionMatrixDisplay

    if not comparisons or columns < 1:
        raise ValueError("Provide at least one comparison and a positive column count.")

    columns = min(columns, len(comparisons))
    rows = ceil(len(comparisons) / columns)
    fig, axes = plt.subplots(
        rows, columns, squeeze=False, figsize=(4.5 * columns, 4.1 * rows), layout="constrained",
    )
    names = list(labels) if display_labels is None else list(display_labels)
    for axis, (name, (actual, predicted)) in zip(axes.flat, comparisons.items()):
        matrix = ConfusionMatrixDisplay.from_predictions(
            actual, predicted, labels=labels, display_labels=names,
            normalize="true", values_format=".2f", include_values=annotate,
            cmap="Blues", colorbar=False, ax=axis, im_kw={"vmin": 0, "vmax": 1},
            xticks_rotation="vertical" if len(names) > 5 else "horizontal",
        )
        axis.tick_params(labelsize=8)
        axis.set_title(name)
    for axis in list(axes.flat)[len(comparisons):]:
        axis.set_visible(False)
    fig.colorbar(matrix.im_, ax=list(axes.flat), label="Share of true class", shrink=0.8)
    return fig


def plot_count_heatmaps(
    matrices: Mapping[str, ArrayLike],
    *,
    row_labels: Sequence,
    column_labels: Sequence,
    xlabel: str = "Subject ID",
    colorbar_label: str = "Count",
) -> Figure:
    """Compare count matrices on the same row, column, and color scales."""
    if not matrices:
        raise ValueError("Provide at least one matrix.")
    values = [np.asarray(matrix) for matrix in matrices.values()]
    shape = (len(row_labels), len(column_labels))
    if any(matrix.shape != shape for matrix in values):
        raise ValueError("Each matrix must match the row and column labels.")
    fig, axes = plt.subplots(1, len(values), figsize=(12, 5), sharey=True, squeeze=False, layout="constrained")
    vmax = max(1, *(matrix.max(initial=0) for matrix in values))
    for axis, title, matrix in zip(axes.flat, matrices, values, strict=True):
        image = axis.imshow(matrix, aspect="auto", cmap="Blues", vmin=0, vmax=vmax)
        axis.set_xticks(range(len(column_labels)), column_labels, rotation=45, fontsize=8)
        axis.set_yticks(range(len(row_labels)), row_labels, fontsize=9)
        axis.set(xlabel=xlabel, title=title)
    fig.colorbar(image, ax=list(axes.flat), label=colorbar_label)
    return fig


def plot_grouped_bars(
    categories: Sequence[str],
    series: Mapping[str, ArrayLike],
    *,
    ylabel: str,
    title: str,
    ax: Axes | None = None,
) -> Axes:
    """Draw aligned bars for multiple series over the same categories."""
    if not series:
        raise ValueError("Provide at least one series.")
    if ax is None:
        _, ax = plt.subplots(layout="constrained")
    positions = np.arange(len(categories))
    width = 0.8 / len(series)
    for index, (name, values) in enumerate(series.items()):
        offset = (index - (len(series) - 1) / 2) * width
        ax.bar(positions + offset, values, width=width, label=name)
    ax.set_xticks(positions, categories)
    ax.set(ylabel=ylabel, title=title)
    if len(series) > 1:
        ax.legend()
    return ax
