"""Load continuous inertial recordings from the official UCI PAMAP2 archive."""

from collections.abc import Iterator
from dataclasses import dataclass
from hashlib import file_digest
from pathlib import Path, PurePosixPath
import re
import shutil
from tempfile import NamedTemporaryFile
from typing import Literal
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
from numpy.typing import NDArray

PAMAP2_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/00231/PAMAP2_Dataset.zip"
PAMAP2_SHA256 = "6c2282b5b52775cd0588d450d10a315260c94fa3228b9fe453f48c47fda106f4"
SAMPLING_RATE_HZ = 100
SENSOR_POSITIONS = ("wrist", "chest", "ankle")
CHANNELS = tuple(
    f"{position}_{channel}"
    for position in SENSOR_POSITIONS
    for channel in ("acc_x", "acc_y", "acc_z", "gyro_x", "gyro_y", "gyro_z")
)
ACTIVITIES = {
    0: "Unannotated / transient", 1: "Lying", 2: "Sitting", 3: "Standing",
    4: "Walking", 5: "Running", 6: "Cycling", 7: "Nordic walking",
    9: "Watching TV", 10: "Computer work", 11: "Car driving",
    12: "Ascending stairs", 13: "Descending stairs", 16: "Vacuum cleaning",
    17: "Ironing", 18: "Folding laundry", 19: "House cleaning",
    20: "Playing soccer", 24: "Rope jumping",
}

# The three IMU blocks begin at zero-based columns 3, 20, and 37.
# In each block select the ±16 g accelerometer and the gyroscope.
_IMU_COLUMNS = tuple(
    base + offset for base in (3, 20, 37) for offset in (1, 2, 3, 7, 8, 9)
)


@dataclass(frozen=True)
class Pamap2Recording:
    subject_id: int
    session: str
    timestamps_s: NDArray[np.float64]
    activity_ids: NDArray[np.int_]
    signals: NDArray[np.float64]


def _verify_archive(path: Path) -> None:
    with path.open("rb") as archive:
        digest = file_digest(archive, "sha256").hexdigest()
    if digest != PAMAP2_SHA256:
        raise ValueError(f"Unexpected PAMAP2 archive SHA-256 for {path}: {digest}")


def download_pamap2(cache_dir: Path = Path("data/uci_pamap2/raw")) -> Path:
    """Download the official ZIP once and verify it before use."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    archive = cache_dir / "pamap2.zip"
    if archive.exists():
        _verify_archive(archive)
        return archive

    temporary = NamedTemporaryFile(dir=cache_dir, suffix=".part", delete=False)
    temporary_path = Path(temporary.name)
    try:
        with temporary, urlopen(PAMAP2_URL, timeout=60) as response:
            shutil.copyfileobj(response, temporary)
        _verify_archive(temporary_path)
        temporary_path.replace(archive)
    finally:
        temporary_path.unlink(missing_ok=True)
    return archive


def iter_pamap2_recordings(
    archive: Path,
    *,
    session: Literal["Protocol", "Optional"] = "Protocol",
) -> Iterator[Pamap2Recording]:
    """Read one subject file at a time and retain timestamp and NaN values."""
    if session not in ("Protocol", "Optional"):
        raise ValueError('session must be "Protocol" or "Optional"')

    with ZipFile(archive) as source:
        members = []
        for name in source.namelist():
            path = PurePosixPath(name)
            match = re.fullmatch(r"subject(\d+)\.dat", path.name)
            if path.parent.name == session and match:
                members.append((int(match[1]), name))
        if not members:
            raise ValueError(f"No PAMAP2 {session} recordings found in {archive}")

        for subject_id, member in sorted(members):
            with source.open(member) as file:
                rows = np.loadtxt(file, usecols=(0, 1, *_IMU_COLUMNS), ndmin=2)
            activity_ids = rows[:, 1].astype(int)
            if not np.all(rows[:, 1] == activity_ids) or set(activity_ids) - ACTIVITIES.keys():
                raise ValueError(f"Unknown activity ID in {member}")
            yield Pamap2Recording(subject_id, session, rows[:, 0], activity_ids, rows[:, 2:])
