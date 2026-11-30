"""Run the first HAPT windowing and quality analysis from the repository root."""

from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from analysis import assess_window_quality, window_distribution
from datasets.hapt import SAMPLING_RATE_HZ, download_hapt, iter_hapt_recordings
from preprocessing import label_windows, segment_windows


def main() -> None:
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
            window_duration_s=2.56, overlap_ratio=0.5, incomplete="keep",
        ))
        candidates += len(windows)
        decisions = label_windows(windows, recording.sample_labels, min_label_fraction=0.8)
        for decision, quality in zip(decisions, assess_window_quality(windows), strict=True):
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
    matrix = np.array([[counts[activity].get(subject, 0) for subject in subject_ids]
                       for activity in activities])
    fig, ax = plt.subplots(figsize=(12, 5), layout="constrained")
    image = ax.imshow(matrix, aspect="auto", cmap="Blues", vmin=0)
    ax.set_xticks(range(len(subject_ids)), subject_ids, fontsize=8)
    ax.set_yticks(range(len(activities)), activities, fontsize=9)
    ax.set(xlabel="Subject ID", title="HAPT windows retained by activity and subject")
    fig.colorbar(image, ax=ax, label="Window count")
    output = Path(__file__).resolve().parent / "reports/figures/hapt-windows-by-subject.png"
    fig.savefig(output, dpi=150)
    plt.close(fig)

    print(f"Recordings: {recordings} | Subjects: {len(subject_ids)} | Samples: {samples:,}")
    print(f"Candidate windows: {candidates:,} | Retained: {len(labels):,}")
    print(f"Retained at 100% label coverage: {retained_pure:,}")
    print(f"Rejection flags (may overlap): {dict(sorted(rejection_counts.items()))}")
    for activity in activities:
        print(f"{activity}: {sum(counts[activity].values()):,} windows")
    print(f"Figure: {output}")


if __name__ == "__main__":
    main()
