"""Comparison plots shared across studies."""

from collections.abc import Mapping, Sequence
from math import ceil
from typing import Literal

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
    normalize: Literal["true", "pred", "all"] | None = "true",
    cmap: str = "Blues",
) -> Figure:
    """Compare confusion matrices with a common scale for counts or proportions."""
    from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix

    if not comparisons or columns < 1:
        raise ValueError("Provide at least one comparison and a positive column count.")

    columns = min(columns, len(comparisons))
    rows = ceil(len(comparisons) / columns)
    fig, axes = plt.subplots(
        rows, columns, squeeze=False, figsize=(4.5 * columns, 4.1 * rows), layout="constrained",
    )
    names = list(labels) if display_labels is None else list(display_labels)
    matrices = {
        name: confusion_matrix(actual, predicted, labels=labels, normalize=normalize)
        for name, (actual, predicted) in comparisons.items()
    }
    vmax = max(1, *(matrix.max() for matrix in matrices.values())) if normalize is None else 1
    for axis, (name, values) in zip(axes.flat, matrices.items()):
        matrix = ConfusionMatrixDisplay(values, display_labels=names).plot(
            values_format="d" if normalize is None else ".2f", include_values=annotate,
            cmap=cmap, colorbar=False, ax=axis, im_kw={"vmin": 0, "vmax": vmax},
            xticks_rotation="vertical" if len(names) > 5 else "horizontal",
        )
        axis.tick_params(labelsize=8)
        axis.set_title(name)
    for axis in list(axes.flat)[len(comparisons):]:
        axis.set_visible(False)
    scale_label = {None: "Count", "true": "Share of true class",
                   "pred": "Share of predicted class", "all": "Share of all samples"}
    fig.colorbar(matrix.im_, ax=list(axes.flat), label=scale_label[normalize], shrink=0.8)
    return fig


def plot_count_heatmaps(
    matrices: Mapping[str, ArrayLike],
    *,
    row_labels: Sequence,
    column_labels: Sequence,
    xlabel: str = "Column",
    ylabel: str | None = None,
    colorbar_label: str = "Count",
    cmap: str = "Blues",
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
        image = axis.imshow(matrix, aspect="auto", cmap=cmap, vmin=0, vmax=vmax)
        axis.set_xticks(range(len(column_labels)), column_labels, rotation=45, fontsize=8)
        axis.set_yticks(range(len(row_labels)), row_labels, fontsize=9)
        axis.set(xlabel=xlabel, ylabel=ylabel, title=title)
    fig.colorbar(image, ax=list(axes.flat), label=colorbar_label)
    return fig


def plot_grouped_bars(
    categories: Sequence[object],
    series: Mapping[str, ArrayLike],
    *,
    ylabel: str,
    title: str,
    ax: Axes | None = None,
    xlabel: str | None = None,
    stacked: bool = False,
    colors: Sequence[str] | None = None,
) -> Axes:
    """Draw multiple aligned or stacked series over shared categories."""
    if not series:
        raise ValueError("Provide at least one series.")
    if ax is None:
        _, ax = plt.subplots(layout="constrained")
    positions = np.arange(len(categories))
    if colors is not None and len(colors) != len(series):
        raise ValueError("Provide one color per series.")
    width = 0.8 if stacked else 0.8 / len(series)
    bottom = np.zeros(len(categories))
    for index, (name, values) in enumerate(series.items()):
        heights = np.asarray(values, dtype=float)
        if heights.shape != positions.shape:
            raise ValueError("Provide one value per category in each series.")
        color = None if colors is None else colors[index]
        if stacked:
            ax.bar(positions, heights, bottom=bottom, width=width, label=name, color=color)
            bottom = bottom + heights
        else:
            offset = (index - (len(series) - 1) / 2) * width
            ax.bar(positions + offset, heights, width=width, label=name, color=color)
    ax.set_xticks(positions, categories)
    ax.set(xlabel=xlabel, ylabel=ylabel, title=title)
    if len(series) > 1:
        ax.legend()
    return ax
