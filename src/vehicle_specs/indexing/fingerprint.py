"""Content fingerprints that tie an index to the PDF it was built from."""

import hashlib
from functools import lru_cache
from pathlib import Path


@lru_cache(maxsize=64)
def _sha256(path: Path, _file_state: tuple[int, ...]) -> str:
    with path.open("rb") as pdf:
        return hashlib.file_digest(pdf, "sha256").hexdigest()


def fingerprint_pdf(path: str | Path) -> str:
    """Hash a PDF, reusing the digest until the file changes on disk."""
    resolved = Path(path).resolve()
    stat = resolved.stat()
    state = (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
    return _sha256(resolved, state)
