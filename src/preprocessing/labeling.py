"""Assign activity labels to windows from sample annotations."""

from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
import math
from numbers import Real
from typing import Generic, TypeVar

from .windowing import SignalWindow

Label = TypeVar("Label", str, int, float)


@dataclass(frozen=True)
class WindowLabel(Generic[Label]):
    """Label decision and fraction of samples supporting the leading class."""

    label: Label | None
    dominant_fraction: float
    rejection_reason: str | None = None


def label_windows(
    windows: Iterable[SignalWindow],
    sample_labels: Sequence[Label | None],
    *,
    min_label_fraction: float = 0.8,
) -> list[WindowLabel[Label]]:
    """Label windows from one recording, using None for unannotated samples.

    A class must have a unique lead and meet the threshold as a fraction of
    all samples, including unannotated ones. Use 1.0 for pure windows only.
    Returns one decision per input window, in the same order.
    """
    if not 0 < min_label_fraction <= 1:
        raise ValueError("min_label_fraction must be in (0, 1]")

    decisions = []
    for window in windows:
        if not 0 <= window.start < window.stop <= len(sample_labels):
            raise ValueError("window interval is outside the sample annotations")
        annotations = Counter()
        for label in sample_labels[window.start:window.stop]:
            if label is None:
                continue
            if isinstance(label, Real) and not math.isfinite(label):
                raise ValueError("use None for missing labels and finite numeric class IDs")
            annotations[label] += 1
        counts = annotations.most_common(2)
        if not counts:
            decisions.append(WindowLabel(None, 0.0, "unannotated"))
            continue

        lead, support = counts[0]
        fraction = support / (window.stop - window.start)
        if len(counts) == 2 and counts[1][1] == support:
            decisions.append(WindowLabel(None, fraction, "label_tie"))
        elif fraction < min_label_fraction:
            decisions.append(WindowLabel(None, fraction, "low_label_fraction"))
        else:
            decisions.append(WindowLabel(lead, fraction))
    return decisions
