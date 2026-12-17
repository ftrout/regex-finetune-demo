"""Read and write JSON Lines files."""

import errno
import json
import os


class SymlinkRefused(OSError):
    """A write with follow_symlinks=False found a symlink at the destination."""


def load_jsonl(path):
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def _open_write(path, follow_symlinks):
    """Open path for writing. With follow_symlinks false, a symlink is an error.

    Path.open("w") follows a symlink and truncates its target. Callers that must
    not replace the file they just read pass follow_symlinks=False.
    """
    if follow_symlinks:
        return path.open("w", encoding="utf-8")
    flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW
    try:
        fd = os.open(os.fspath(path), flags, 0o644)
    except OSError as error:
        if error.errno in (errno.ELOOP, errno.EEXIST):
            raise SymlinkRefused(error.errno, f"refusing to write through the symlink {path}", os.fspath(path)) from error
        raise
    return os.fdopen(fd, "w", encoding="utf-8")


def write_jsonl(path, rows, *, follow_symlinks=True):
    with _open_write(path, follow_symlinks) as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_text(path, text, *, follow_symlinks=True):
    with _open_write(path, follow_symlinks) as handle:
        handle.write(text)
