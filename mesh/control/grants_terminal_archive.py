"""Where grant records pruned from the control store go: an append-only file chain on the relay's disk.

A grant that is retired through the replay archive (every grant of a run without the learner tier;
with the tier, the grants the batched retirement cannot take) leaves in ``grants/0`` the archive pages
that hold its client receipts and one ``replay/grant-results`` row. They exist to answer a client that
repeats an old request with the original reply. Nothing deleted them: on the first production run
(no learner tier) every completed grant left 7.9 keys and 7.3 KB.

Sealed ``relay_tier_policy.grants_terminal_prune_retain_revs`` lets the data authority's housekeeping
delete those rows once they are older than the sealed store revisions. Before a row is deleted its
key, revisions and exact value are appended here and synced, so what an auditor may want of them is
kept off the store. A request that old is then answered REFUSED_REPLAY (it is below its scope's retired floor and its
reply is no longer kept): never executed again.

File format (``terminal-NNNNNN.log`` in the directory): frames of a 4-byte big-endian length and a
canonical CBOR map ``{v, family, key, create_revision, mod_revision, value, read_revision, prev}``;
``prev`` is the SHA-256 of the previous frame's bytes (32 zero bytes for the first frame of the first
file; the chain runs on across files). A torn last frame (a crash during an append: the delete it was
for did not run, the sync comes first) is cut off when the directory is opened again. A row whose
delete did not commit is appended again by a later pass: readers key on (key, mod_revision).
"""
from __future__ import annotations

import hashlib
import os
import threading
from pathlib import Path
from typing import Iterator

from mesh.wire import cbor

FAMILY_ARCHIVE_PAGE = "replay-archive-page"
FAMILY_GRANT_RESULT = "grant-result"
_ZERO = bytes(32)
_NAME = "terminal-{:06d}.log"


def _frames(path: Path) -> Iterator[tuple[int, bytes]]:
    """(offset after the frame, frame bytes) of every whole frame of one file."""
    with path.open("rb") as fh:
        offset = 0
        while True:
            head = fh.read(4)
            if len(head) < 4:
                return
            size = int.from_bytes(head, "big")
            body = fh.read(size)
            if len(body) < size:
                return
            offset += 4 + size
            yield offset, body


class TerminalArchive:
    def __init__(self, directory: str | os.PathLike, *, max_file_bytes: int = 256 << 20) -> None:
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.max_file_bytes = int(max_file_bytes)
        self._lock = threading.Lock()
        self.appended = 0
        files = sorted(self.directory.glob("terminal-*.log"))
        self._index = int(files[-1].stem.split("-")[1]) if files else 1
        self._prev = _ZERO
        # the chain's last hash: the last whole frame of the newest file that has one
        for path in reversed(files):
            good, last = 0, None
            for offset, body in _frames(path):
                good, last = offset, body
            if path == files[-1] and good != path.stat().st_size:
                with path.open("r+b") as fh:          # a torn tail of the newest file
                    fh.truncate(good)
                    fh.flush()
                    os.fsync(fh.fileno())
            if last is not None:
                self._prev = hashlib.sha256(last).digest()
                break

    def _path(self) -> Path:
        return self.directory / _NAME.format(self._index)

    def append(self, rows, *, family: str, read_revision: int) -> int:
        """Append and sync one frame for every row (objects with key, value, create_revision,
        mod_revision). Returns the number appended. Raises OSError when the disk refuses: the caller
        then deletes nothing."""
        rows = list(rows)
        if not rows:
            return 0
        with self._lock:
            path = self._path()
            if path.exists() and path.stat().st_size >= self.max_file_bytes:
                self._index += 1
                path = self._path()
            prev = self._prev
            chunks = []
            for row in rows:
                body = cbor.encode({
                    "v": 1, "family": str(family), "key": str(row.key), "create_revision": int(row.create_revision),
                    "mod_revision": int(row.mod_revision), "value": bytes(row.value), "read_revision": int(read_revision),
                    "prev": prev,
                })
                chunks.append(len(body).to_bytes(4, "big") + body)
                prev = hashlib.sha256(body).digest()
            with path.open("ab") as fh:
                fh.write(b"".join(chunks))
                fh.flush()
                os.fsync(fh.fileno())
            self._prev = prev
            self.appended += len(rows)
            return len(rows)


def read(directory: str | os.PathLike) -> list[dict]:
    """Every record of a directory, oldest first, with the chain checked (ValueError on a break)."""
    out: list[dict] = []
    prev = _ZERO
    for path in sorted(Path(directory).glob("terminal-*.log")):
        for _offset, body in _frames(path):
            record = cbor.decode(body)
            if not isinstance(record, dict) or record.get("v") != 1 or bytes(record.get("prev", b"")) != prev:
                raise ValueError(f"grants terminal archive: the chain breaks in {path.name} at record {len(out)}")
            prev = hashlib.sha256(body).digest()
            out.append(record)
    return out
