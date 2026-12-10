"""Reusable data transformations and window quality checks."""

from .balancing import balance_windows
from .distribution import window_distribution
from .features import WINDOW_STATISTICS, WindowStatistics, window_statistics
from .labeling import WindowLabel, label_windows
from .text import TextDeduplicator, TextNormalizer, deduplicate_text, make_tfidf
from .window_quality import WindowQuality, assess_window_quality
from .windowing import SignalWindow, WindowSegmenter, segment_windows

__all__ = [
    "WINDOW_STATISTICS",
    "SignalWindow",
    "TextDeduplicator",
    "TextNormalizer",
    "WindowLabel",
    "WindowQuality",
    "WindowSegmenter",
    "WindowStatistics",
    "assess_window_quality",
    "balance_windows",
    "deduplicate_text",
    "label_windows",
    "make_tfidf",
    "segment_windows",
    "window_distribution",
    "window_statistics",
]
