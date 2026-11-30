"""Run the first HAPT windowing and quality analysis from the repository root."""

from collections import Counter
from pathlib import Path
import tomllib

from analysis import assess_window_quality, window_distribution
from datasets.hapt import SAMPLING_RATE_HZ, download_hapt, iter_hapt_recordings
from preprocessing import label_windows, segment_windows


def analyze_hapt(archive: Path | None = None) -> tuple[dict, list[int]]:
    """Print quality and class counts and return the distribution for plotting."""
    study_dir = Path(__file__).resolve().parent
    with (study_dir / "configs/hapt.toml").open("rb") as file:
        config = tomllib.load(file)
    if archive is None:
        archive = download_hapt()
    labels, subjects = [], []
    rejection_counts = Counter()
    recordings = samples = candidates = retained_pure = 0
    seen_subjects = set()

    for recording in iter_hapt_recordings(archive):
        recordings += 1
        samples += len(recording.signals)
        seen_subjects.add(recording.subject_id)
        windows = list(segment_windows(
            recording.signals, sampling_rate_hz=SAMPLING_RATE_HZ,
            **config["windowing"],
        ))
        candidates += len(windows)
        decisions = label_windows(windows, recording.sample_labels, **config["labeling"])
        checks = assess_window_quality(windows, **config["quality"])
        for decision, quality in zip(decisions, checks, strict=True):
            rejection_counts.update(quality.rejection_reasons)
            if decision.rejection_reason is not None:
                rejection_counts[decision.rejection_reason] += 1
            if quality.accepted and decision.label is not None:
                labels.append(decision.label)
                subjects.append(recording.subject_id)
                retained_pure += decision.dominant_fraction == 1.0

    counts = window_distribution(labels, subjects)
    activities = sorted(counts, key=lambda activity: (-sum(counts[activity].values()), activity))
    subject_ids = sorted(seen_subjects)
    print(f"Recordings: {recordings} | Subjects: {len(subject_ids)} | Samples: {samples:,}")
    print(f"Candidate windows: {candidates:,} | Retained: {len(labels):,}")
    print(f"Retained at 100% label coverage: {retained_pure:,}")
    print(f"Rejection flags (may overlap): {dict(sorted(rejection_counts.items()))}")
    for activity in activities:
        print(f"{activity}: {sum(counts[activity].values()):,} windows")
    return counts, subject_ids


if __name__ == "__main__":
    analyze_hapt()
