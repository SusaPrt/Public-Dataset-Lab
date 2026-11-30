"""Window counts grouped by activity class and subject."""

from collections.abc import Hashable, Iterable


def window_distribution(
    labels: Iterable[Hashable],
    subjects: Iterable[Hashable],
) -> dict[Hashable, dict[Hashable, int]]:
    """Count windows as counts[label][subject], including unlabeled (None).

    Absent combinations are omitted. Labels and subjects must be aligned
    and have the same length.
    """
    counts: dict[Hashable, dict[Hashable, int]] = {}
    for label, subject in zip(labels, subjects, strict=True):
        by_subject = counts.setdefault(label, {})
        by_subject[subject] = by_subject.get(subject, 0) + 1
    return counts
