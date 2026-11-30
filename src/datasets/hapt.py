"""Load the continuous recordings from the official UCI HAPT 2.1 ZIP."""

from collections import defaultdict
from collections.abc import Iterator
from dataclasses import dataclass
from hashlib import file_digest
from pathlib import Path
import shutil
from tempfile import NamedTemporaryFile
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
from numpy.typing import NDArray

HAPT_URL = (
    "https://archive.ics.uci.edu/static/public/341/"
    "smartphone%2Bbased%2Brecognition%2Bof%2Bhuman%2Bactivities%2Band%2Bpostural%2Btransitions.zip"
)
HAPT_SHA256 = "4ac4ae064227c07045a99551876b54d204837e995e298b6488559e209b3deb09"
SAMPLING_RATE_HZ = 50
CHANNELS = ("acc_x_g", "acc_y_g", "acc_z_g", "gyro_x_rad_s", "gyro_y_rad_s", "gyro_z_rad_s")


@dataclass(frozen=True)
class HaptRecording:
    experiment_id: int
    subject_id: int
    signals: NDArray[np.float64]
    sample_labels: list[str | None]


def _verify_archive(path: Path) -> None:
    with path.open("rb") as archive:
        digest = file_digest(archive, "sha256").hexdigest()
    if digest != HAPT_SHA256:
        raise ValueError(f"Unexpected HAPT archive SHA-256 for {path}: {digest}")


def download_hapt(cache_dir: Path = Path("data/uci_hapt/raw")) -> Path:
    """Return a verified local archive, downloading it if absent."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    archive = cache_dir / "hapt.zip"
    if archive.exists():
        _verify_archive(archive)
        return archive

    temporary = NamedTemporaryFile(dir=cache_dir, suffix=".part", delete=False)
    temporary_path = Path(temporary.name)
    try:
        with temporary, urlopen(HAPT_URL, timeout=60) as response:
            shutil.copyfileobj(response, temporary)
        _verify_archive(temporary_path)
        temporary_path.replace(archive)
    finally:
        temporary_path.unlink(missing_ok=True)
    return archive


def iter_hapt_recordings(archive: Path) -> Iterator[HaptRecording]:
    """Yield one experiment at a time with six channels and aligned activity labels."""
    with ZipFile(archive) as source:
        activities = {}
        for line in source.read("activity_labels.txt").decode("ascii").splitlines():
            activity, name = line.split()
            activities[int(activity)] = name

        annotations = defaultdict(list)
        with source.open("RawData/labels.txt") as file:
            for experiment, subject, activity, start, end in np.loadtxt(file, dtype=int, ndmin=2):
                # Interpret source endpoints as one-based and inclusive.
                annotations[int(experiment), int(subject)].append((start - 1, end, activities[activity]))

        for (experiment, subject), intervals in sorted(annotations.items()):
            suffix = f"exp{experiment:02}_user{subject:02}.txt"
            with source.open(f"RawData/acc_{suffix}") as file:
                acceleration = np.loadtxt(file, ndmin=2)
            with source.open(f"RawData/gyro_{suffix}") as file:
                gyroscope = np.loadtxt(file, ndmin=2)
            if acceleration.shape != gyroscope.shape or acceleration.shape[1] != 3:
                raise ValueError(f"Unaligned sensor channels in HAPT recording {suffix}")

            signals = np.column_stack((acceleration, gyroscope))
            labels = [None] * len(signals)
            previous_stop = 0
            for start, stop, activity in sorted(intervals):
                if not previous_stop <= start < stop <= len(labels):
                    raise ValueError(f"Invalid or overlapping annotation in HAPT recording {suffix}")
                labels[start:stop] = [activity] * (stop - start)
                previous_stop = stop
            yield HaptRecording(experiment, subject, signals, labels)
