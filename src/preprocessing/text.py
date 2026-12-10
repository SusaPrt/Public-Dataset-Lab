"""Shared preparation for labeled text corpora."""

from collections import Counter, defaultdict
from collections.abc import Callable, Hashable, Sequence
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


@dataclass(frozen=True)
class TextNormalizer:
    """Build matching keys with configurable Unicode, case, and spacing rules."""

    unicode_form: str | None = "NFKC"
    casefold: bool = True
    collapse_whitespace: bool = True

    def __call__(self, text: str) -> str:
        value = unicodedata.normalize(self.unicode_form, text) if self.unicode_form else text
        if self.casefold:
            value = value.casefold()
        return " ".join(value.split()) if self.collapse_whitespace else value.strip()


@dataclass(frozen=True)
class TextDeduplicator:
    """Return row indices so every label and metadata array stays aligned."""

    normalize: Callable[[str], str] = TextNormalizer()
    reject_cross_group: bool = True

    def transform(
        self,
        texts: Sequence[str],
        labels: Sequence[Hashable],
        *,
        groups: Sequence[Hashable] | None = None,
    ) -> TextDeduplication:
        """Keep the first consistent normalized key and report excluded rows."""
        if len(texts) != len(labels) or (groups is not None and len(groups) != len(texts)):
            raise ValueError("Text, labels, and groups must have the same number of rows.")

        by_key = defaultdict(list)
        blank = 0
        for index, text in enumerate(texts):
            key = self.normalize(text)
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
            elif self.reject_cross_group and groups is not None and len({groups[i] for i in indices}) > 1:
                removed["multiple sources"] += len(indices)
            else:
                kept.append(indices[0])
                keys.append(key)
                removed["duplicate within one source"] += len(indices) - 1
        return TextDeduplication(kept, keys, blank, len(texts) - blank - len(by_key), conflicts, removed)


def deduplicate_text(
    texts: Sequence[str],
    labels: Sequence[Hashable],
    *,
    groups: Sequence[Hashable] | None = None,
) -> TextDeduplication:
    """Deduplicate text with the default normalization and group rules."""
    return TextDeduplicator().transform(texts, labels, groups=groups)


def make_tfidf(*, ngram_range: Sequence[int] = (1, 1), **settings):
    """Build an unfitted TF-IDF transformer from settings read from TOML."""
    from sklearn.feature_extraction.text import TfidfVectorizer

    return TfidfVectorizer(ngram_range=tuple(ngram_range), **settings)
