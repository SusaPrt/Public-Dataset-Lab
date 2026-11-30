"""Class balancing for labeled training windows."""

from numbers import Integral

import numpy as np
from numpy.typing import ArrayLike, NDArray


def balance_windows(
    labels: ArrayLike,
    *,
    max_per_class: int | None = None,
    seed: int | None = 0,
) -> NDArray[np.intp]:
    """Return sorted indices for an equal number of windows per observed class.

    Supply one label per window from the training split, using strings or
    finite numeric labels of a common type. Sample without replacement. The
    smallest class determines the count, optionally reduced by max_per_class.
    An empty input yields an empty index array. A fixed seed makes the
    selection reproducible.
    """
    if max_per_class is not None and (
        isinstance(max_per_class, (bool, np.bool_))
        or not isinstance(max_per_class, Integral)
        or max_per_class < 1
    ):
        raise ValueError("max_per_class must be a positive integer")

    labels = np.asarray(labels)
    if labels.ndim != 1:
        raise ValueError("labels must contain one scalar label per window")
    if labels.dtype.kind not in "biufUS" or (
        labels.dtype.kind == "f" and not np.isfinite(labels).all()
    ):
        raise ValueError("labels must be strings or finite real numbers")
    if not labels.size:
        return np.empty(0, dtype=np.intp)

    _, class_ids, counts = np.unique(labels, return_inverse=True, return_counts=True)
    count = int(counts.min())
    if max_per_class is not None:
        count = min(count, max_per_class)

    rng = np.random.default_rng(seed)
    ordered_indices = np.argsort(class_ids, kind="stable")
    groups = np.split(ordered_indices, np.cumsum(counts[:-1]))
    selected = [
        group if group.size == count else rng.choice(group, size=count, replace=False)
        for group in groups
    ]
    return np.sort(np.concatenate(selected))
