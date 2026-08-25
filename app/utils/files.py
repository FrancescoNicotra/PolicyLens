import hashlib
from pathlib import Path


def calculate_file_hash(
    path: str | Path,
) -> str:
    path = Path(path)

    hasher = hashlib.sha256()

    with path.open("rb") as file:
        while chunk := file.read(1024 * 1024):
            hasher.update(chunk)

    return hasher.hexdigest()