"""Cache directory names between mutations; validate files at point of use.

Directory metadata invalidates the snapshot for external writers too. No
journal can reliably describe a crash between rename/unlink and journal append.
As with glob, callers must tolerate a file disappearing after enumeration.

zeta perf (2026-09-23): the owner hand-off directory holds ~7k files (evidence
mail + state) and changes many times a second, so a snapshot that is rebuilt
on every directory change -- and then re-validated with one ``lexists`` per
entry, per caller, per sibling -- kept the decode/sibling threads on the GIL
(owner rank-0 training thread GIL-waited 22% of samples). The snapshot is now
kept as NAMES partitioned at rescan time into state names and per-composer
mail groups, and the hot APIs (``other_minus``, ``mail_minus``,
``mail_staged_through``) never enumerate the directory or touch per-entry
metadata: their cost is O(result) (plus a C-level set difference), not
O(directory). Rescans still happen when the directory changes; a caller may
bound how often by passing ``max_age_s`` (the snapshot is then at most that
old for EXTERNAL mutations -- this process's own writes and unlinks are
applied immediately through ``note``/``discard``).
"""
from __future__ import annotations

import os
import threading
import time
from pathlib import Path

_MAIL = "mail-"


def _mail_key(name: str):
    """``mail-<cid>-<rest>.bin`` -> (cid text, seq or None); else None.

    The cid text is kept verbatim so a group is exactly the set of names
    matching the ``f"mail-{cid}-"`` prefix the callers used with glob."""
    if not name.startswith(_MAIL):
        return None
    cid, sep, rest = name[len(_MAIL):-4].partition("-")
    if not sep:
        return None
    try:
        seq = int(rest)
    except ValueError:
        seq = None
    return cid, seq


class ShmDirIndex:
    def __init__(self, directory) -> None:
        self.directory = Path(directory)
        self._signature = None
        self._checked_at: float | None = None
        self._names: set[str] = set()
        self._other: set[str] = set()                   # non-mail .bin names
        self._mail: dict[str, dict[str, int | None]] = {}  # cid text -> name -> seq
        self._mail_seqs: dict[str, dict[int, int]] = {}    # cid text -> seq -> names
        self._lock = threading.Lock()
        self.scans = 0  # directory enumerations (telemetry / tests)

    def _stamp(self):
        try:
            st = self.directory.stat()
            return st.st_dev, st.st_ino, st.st_mtime_ns, st.st_ctime_ns
        except OSError:
            return None

    # ---- mutation bookkeeping (lock held) ---------------------------------
    def _add(self, name: str) -> None:
        if name in self._names:
            return
        self._names.add(name)
        key = _mail_key(name)
        if key is None:
            if not name.startswith(_MAIL):
                self._other.add(name)
            return
        self._mail_add(name, key)

    def _mail_add(self, name: str, key) -> None:
        cid, seq = key
        self._mail.setdefault(cid, {})[name] = seq
        if seq is not None:
            seqs = self._mail_seqs.setdefault(cid, {})
            seqs[seq] = seqs.get(seq, 0) + 1

    def _remove(self, name: str) -> None:
        if name not in self._names:
            return
        self._names.discard(name)
        self._other.discard(name)
        key = _mail_key(name)
        if key is not None:
            cid, seq = key
            group = self._mail.get(cid)
            if group is not None:
                group.pop(name, None)
                if not group:
                    del self._mail[cid]
            seqs = self._mail_seqs.get(cid)
            if seqs is not None and seq is not None and seq in seqs:
                seqs[seq] -= 1
                if seqs[seq] <= 0:
                    del seqs[seq]
                if not seqs:
                    del self._mail_seqs[cid]

    def _rebuild(self, names: set[str]) -> None:
        self._names = names
        self._other = set()
        self._mail = {}
        self._mail_seqs = {}
        for name in names:
            key = _mail_key(name)
            if key is None:
                if not name.startswith(_MAIL):
                    self._other.add(name)
            else:
                self._mail_add(name, key)

    def _refresh(self, max_age_s: float = 0.0) -> None:
        """Bring the snapshot up to date (lock held).

        ``max_age_s`` > 0 skips even the directory stat while the last check
        is younger than that: external writers become visible within
        ``max_age_s``; this process's own mutations are already applied."""
        now = time.monotonic()
        if (max_age_s > 0 and self._checked_at is not None
                and now - self._checked_at < max_age_s):
            return
        before = self._stamp()
        if before is not None and before == self._signature:
            self._checked_at = now
            return
        try:
            with os.scandir(self.directory) as entries:
                names = {e.name for e in entries if e.name.endswith('.bin')}
        except OSError:
            names = set()
        self.scans += 1
        after = self._stamp()
        self._rebuild(names)
        self._checked_at = now
        # A mutation during enumeration forces another scan next time.
        self._signature = after if before == after else None
        # Coarse directory timestamps can hide same-tick mutations.
        # Cache only once the directory is outside the racy window.
        if after is not None and time.time_ns() - after[2] < 100_000_000:
            self._signature = None

    # ---- this process's own mutations -------------------------------------
    def note(self, path) -> None:
        """A file this process just renamed into place: visible at once.

        The signature is also dropped so an exact (``max_age_s=0``) caller
        re-validates against the directory -- a writer may have replaced a
        name already in the cache."""
        name = os.path.basename(os.fspath(path))
        with self._lock:
            if name.endswith('.bin'):
                self._add(name)
            self._signature = None

    def discard(self, path) -> None:
        """A file this process just unlinked: gone at once."""
        name = os.path.basename(os.fspath(path))
        with self._lock:
            self._remove(name)
            self._signature = None

    # ---- validated (slow-path) views --------------------------------------
    def _snapshot(self) -> tuple[Path, ...]:
        with self._lock:
            self._refresh()
            names = tuple(self._names)
        return tuple(self.directory / n for n in names)

    def paths(self) -> list[Path]:
        # As with glob, deletion after validation is handled by the reader.
        # Slow path (cleanup, bounded-set pruning): not for per-poll use.
        return [path for path in self._snapshot() if os.path.lexists(path)]

    def entries(self) -> list[tuple[Path, int]]:
        entries = []
        for path in self._snapshot():
            try:
                entries.append((path, path.stat().st_mtime_ns))
            except OSError:
                continue
        return entries

    def lookup(self, name: str) -> bool:
        # Known filenames need no directory enumeration, including on a miss.
        if os.path.basename(name) != name or not name.endswith('.bin'):
            return False
        return os.path.lexists(self.directory / name)

    # ---- hot-path views: O(result), no per-entry syscalls -----------------
    # Returned names may have vanished since the snapshot (cleanup, another
    # rank's purge); callers must treat a failed stat/read as "not there".
    def names(self, max_age_s: float = 0.0) -> set[str]:
        with self._lock:
            self._refresh(max_age_s)
            return set(self._names)

    def other_names(self, max_age_s: float = 0.0) -> set[str]:
        """Non-mail ``.bin`` names (state hand-off), as a private copy."""
        with self._lock:
            self._refresh(max_age_s)
            return set(self._other)

    def other_minus(self, exclude, max_age_s: float = 0.0) -> set[str]:
        """Non-mail ``.bin`` names not in ``exclude`` (state hand-off)."""
        with self._lock:
            self._refresh(max_age_s)
            return self._other - exclude

    def mail_minus(self, composer_id, exclude, max_age_s: float = 0.0) -> dict[str, int | None]:
        """``mail-<cid>-*.bin`` names not in ``exclude`` -> parsed sequence
        (None when the suffix is not an integer)."""
        with self._lock:
            self._refresh(max_age_s)
            group = self._mail.get(str(int(composer_id)))
            if not group:
                return {}
            return {n: s for n, s in group.items() if n not in exclude}

    def mail_group(self, composer_id, max_age_s: float = 0.0) -> set[str]:
        with self._lock:
            self._refresh(max_age_s)
            return set(self._mail.get(str(int(composer_id)), ()))

    def mail_staged_through(self, composer_id, ack: int, max_age_s: float = 0.0) -> int:
        """Highest CONTIGUOUS staged sequence above ``ack``: O(run length)."""
        with self._lock:
            self._refresh(max_age_s)
            seqs = self._mail_seqs.get(str(int(composer_id)), {})
            nxt = int(ack)
            while (nxt + 1) in seqs:
                nxt += 1
            return nxt
