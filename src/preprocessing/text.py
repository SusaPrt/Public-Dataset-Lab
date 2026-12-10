"""Shared preparation for labeled text corpora."""

from collections import Counter, defaultdict
from collections.abc import Hashable, Sequence
from dataclasses import dataclass
import unicodedata


@dataclass(frozen=True)
class TextDeduplication:
    kept_indices: list[int]
    keys: list[str]
    blank_rows: int
    normalized_repeats: int
    conflicting_groups: int
    removed: Counter[str]


def deduplicate_text(
    texts: Sequence[str],
    labels: Sequence[Hashable],
    *,
    groups: Sequence[Hashable] | None = None,
) -> TextDeduplication:
    """Keep the first row for each consistent NFKC, casefolded text key.

    Drop blank texts and all copies of conflicting labels. When groups are
    supplied, also drop copies appearing in multiple groups.
    """
    if len(texts) != len(labels) or (groups is not None and len(groups) != len(texts)):
        raise ValueError("Text, labels, and groups must have the same number of rows.")

    by_key = defaultdict(list)
    blank = 0
    for index, text in enumerate(texts):
        key = " ".join(unicodedata.normalize("NFKC", text).casefold().split())
        if key:
            by_key[key].append(index)
        else:
            blank += 1

    kept, keys = [], []
    removed = Counter()
    conflicts = 0
    for key, indices in by_key.items():
        if len({labels[index] for index in indices}) > 1:
            conflicts += 1
            removed["conflicting labels"] += len(indices)
        elif groups is not None and len({groups[index] for index in indices}) > 1:
            removed["multiple sources"] += len(indices)
        else:
            kept.append(indices[0])
            keys.append(key)
            removed["duplicate within one source"] += len(indices) - 1
    return TextDeduplication(kept, keys, blank, len(texts) - blank - len(by_key), conflicts, removed)


def make_tfidf(*, ngram_range: Sequence[int] = (1, 1), **settings):
    """Build an unfitted TF-IDF transformer from settings read from TOML."""
    from sklearn.feature_extraction.text import TfidfVectorizer

    return TfidfVectorizer(ngram_range=tuple(ngram_range), **settings)
