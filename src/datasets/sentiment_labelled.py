"""Download and load UCI Sentiment Labelled Sentences."""

from hashlib import file_digest
from pathlib import Path
import shutil
from tempfile import NamedTemporaryFile
from urllib.request import urlopen
from zipfile import ZipFile

SENTIMENT_URL = "https://archive.ics.uci.edu/static/public/331/sentiment+labelled+sentences.zip"
SENTIMENT_SHA256 = "afc26626d710899948693e1a61405dce197f57ffa719fa1130d346b4cc095343"
MEMBERS = {
    "Amazon": "amazon_cells_labelled.txt",
    "IMDb": "imdb_labelled.txt",
    "Yelp": "yelp_labelled.txt",
}


def _verify_archive(archive: Path) -> None:
    with archive.open("rb") as stream:
        checksum = file_digest(stream, "sha256").hexdigest()
    if checksum != SENTIMENT_SHA256:
        raise ValueError(f"Unexpected SHA-256 for the UCI sentiment archive: {checksum}")


def download_sentiment(cache_dir: Path = Path("data/uci_sentiment/raw")) -> Path:
    """Download the official ZIP once and verify it before use."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    archive = cache_dir / "sentiment.zip"
    if archive.exists():
        _verify_archive(archive)
        return archive

    temporary = NamedTemporaryFile(dir=cache_dir, suffix=".part", delete=False)
    temporary_path = Path(temporary.name)
    try:
        with temporary, urlopen(SENTIMENT_URL, timeout=60) as response:
            shutil.copyfileobj(response, temporary)
        _verify_archive(temporary_path)
        temporary_path.replace(archive)
    finally:
        temporary_path.unlink(missing_ok=True)
    return archive


def load_sentiment(archive: Path) -> list[tuple[str, str, int]]:
    """Return records as (domain, sentence, sentiment), with sentiment 0 or 1."""
    rows = []
    with ZipFile(archive) as source:
        for domain, member in MEMBERS.items():
            text = source.read(f"sentiment labelled sentences/{member}").decode("utf-8")
            # IMDb contains U+0085 within some sentences. Only LF separates records.
            for index, line in enumerate(text.split("\n"), 1):
                if not line.strip():
                    continue
                sentence, separator, label = line.rpartition("\t")
                if not separator or label.strip() not in ("0", "1"):
                    raise ValueError(f"Invalid record on line {index} of {member}")
                rows.append((domain, sentence.strip(), int(label)))
    return rows
