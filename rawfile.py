"""Raw-data files are never overwritten.

Recorders call :func:`require_new` when they start (so a reused name is refused before any
recording is made) and :func:`create_new` when they save. ``create_new`` opens the file
exclusively (``O_EXCL``); if the name was taken in the meantime it saves under
``<stem>_1<suffix>``, ``<stem>_2<suffix>`` ... instead, so freshly recorded data is never lost
and never replaces an older file.
"""

from __future__ import annotations

from pathlib import Path
from typing import BinaryIO


def with_suffix(path: str | Path, suffix: str | None) -> Path:
    """``path`` with ``suffix`` added if it has none of its own (``np.savez`` appends ``.npz``)."""
    path = Path(path)
    if suffix and path.suffix != suffix:
        path = path.with_name(path.name + suffix)
    return path


def require_new(path: str | Path, suffix: str | None = None) -> Path:
    """The final path; ``SystemExit`` with a clear message if a file is already there."""
    path = with_suffix(path, suffix)
    if path.exists():
        raise SystemExit(f"{path} already exists: raw data is never overwritten; choose a new name")
    return path


def create_new(path: str | Path, suffix: str | None = None) -> tuple[BinaryIO, Path]:
    """Open a new file for binary writing without replacing anything; returns ``(file, path)``.

    Creates the parent directory. When ``path`` exists, the first free ``<stem>_<n><suffix>``
    is used instead (the caller reports the returned path).
    """
    path = with_suffix(path, suffix)
    path.parent.mkdir(parents=True, exist_ok=True)
    candidate, n = path, 0
    while True:
        try:
            return open(candidate, "xb"), candidate
        except FileExistsError:
            n += 1
            candidate = path.with_name(f"{path.stem}_{n}{path.suffix}")
