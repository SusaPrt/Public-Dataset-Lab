"""Download and read the raw UCI SMS Spam Collection."""

from hashlib import file_digest
from pathlib import Path
import shutil
from tempfile import NamedTemporaryFile
from urllib.request import urlopen
from zipfile import ZipFile

SMS_SPAM_URL = "https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip"
SMS_SPAM_SHA256 = "1587ea43e58e82b14ff1f5425c88e17f8496bfcdb67a583dbff9eefaf9963ce3"


def _verify_archive(path: Path) -> None:
    with path.open("rb") as stream:
        checksum = file_digest(stream, "sha256").hexdigest()
    if checksum != SMS_SPAM_SHA256:
        raise ValueError(f"Unexpected SHA-256 for the SMS Spam Collection archive: {checksum}")


def download_sms_spam(cache_dir: Path = Path("data/uci_sms_spam/raw")) -> Path:
    """Download the official ZIP once and verify it before use."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    archive = cache_dir / "sms_spam.zip"
    if archive.exists():
        _verify_archive(archive)
        return archive

    temporary = NamedTemporaryFile(dir=cache_dir, suffix=".part", delete=False)
    temporary_path = Path(temporary.name)
    try:
        with temporary, urlopen(SMS_SPAM_URL, timeout=60) as response:
            shutil.copyfileobj(response, temporary)
        _verify_archive(temporary_path)
        temporary_path.replace(archive)
    finally:
        temporary_path.unlink(missing_ok=True)
    return archive


def load_sms_spam(archive: Path) -> list[tuple[str, str]]:
    """Return (label, message) pairs in source order."""
    rows = []
    with ZipFile(archive) as source:
        for index, line in enumerate(source.read("SMSSpamCollection").decode("utf-8").splitlines(), 1):
            label, separator, message = line.partition("\t")
            if not separator or label not in {"ham", "spam"}:
                raise ValueError(f"Invalid record on SMS Spam Collection line {index}")
            rows.append((label, message))
    return rows
