"""Reusable data transformations and window quality checks."""

from .balancing import balance_windows
from .distribution import window_distribution
from .features import WINDOW_STATISTICS, window_statistics
from .labeling import WindowLabel, label_windows
from .text import deduplicate_text, make_tfidf
from .window_quality import WindowQuality, assess_window_quality
from .windowing import SignalWindow, segment_windows

__all__ = [
    "WINDOW_STATISTICS",
    "SignalWindow",
    "WindowLabel",
    "WindowQuality",
    "assess_window_quality",
    "balance_windows",
    "deduplicate_text",
    "label_windows",
    "make_tfidf",
    "segment_windows",
    "window_distribution",
    "window_statistics",
]
