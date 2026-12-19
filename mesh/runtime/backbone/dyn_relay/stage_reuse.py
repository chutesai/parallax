"""A restarted relay does not read its whole native export again (RELAY_DEATH.md).

Measured on real hardware (launch shape, 99 GiB of export in 253,353 files, 2026-12-16): a relay that is
started again spent 330 s and 210 GB of reads in its constructor, staging every export blob once more,
before it made its first request. A relay cannot be back inside the head's staleness bound that way.

With ``legacy_trunk_home.outage.relay_reuse_staged_exports`` sealed, the first complete staging of a
relay leaves a marker in its state directory: what it staged for (the run object's export inventory, the
trunk copy inventory) and the CID and size of every blob it stored. A later start of the same relay for
the same run lists its two blob directories once, and if every recorded blob is there with its recorded
size it skips the staging and only reads the (small) export roots again.

What a reuse gives up, and what keeps it: the content of the blobs is not hashed again at start (the
relay's store hashes every blob on every read, ``CIDStore.get``, so a damaged blob is refused when it is
first served, not at start); the check that the reproduced trunk equals the sealed inventory ran on the
first start only. A missing blob or one of another size makes the relay stage everything again, as does a
marker for another run, an unreadable marker, or a run that does not seal the field.
"""
from __future__ import annotations

import json
import os
import tempfile
import time
from pathlib import Path
from typing import Callable, Iterable

FORMAT = 1
MARKER = "native-stage-complete.json"


def sealed(run_object) -> bool:
    home = run_object.get("legacy_trunk_home") if isinstance(run_object, dict) else None
    outage = home.get("outage") if isinstance(home, dict) else None
    return isinstance(outage, dict) and outage.get("relay_reuse_staged_exports") is True


def _sizes(directories: Iterable[Path]) -> dict[str, int]:
    """name -> size over the directories (the first one that holds a name wins, as the store reads)."""
    out: dict[str, int] = {}
    for directory in directories:
        if directory is None:
            continue
        try:
            with os.scandir(directory) as it:
                for entry in it:
                    if entry.name not in out and entry.is_file():
                        out[entry.name] = entry.stat().st_size
        except OSError:
            continue
    return out


def reusable(marker_path: Path, key: dict, directories: Iterable[Path]) -> tuple[bool, str]:
    """(True, text) when the marker is for ``key`` and every recorded blob is present with its size."""
    try:
        doc = json.loads(Path(marker_path).read_text(encoding="utf-8"))
    except FileNotFoundError:
        return False, "no marker: first start of this relay for the run"
    except (OSError, ValueError) as exc:
        return False, f"marker unreadable ({type(exc).__name__})"
    if not isinstance(doc, dict) or doc.get("format") != FORMAT or doc.get("key") != key:
        return False, "marker is for another run or format"
    blobs = doc.get("blobs")
    if not isinstance(blobs, dict) or not blobs:
        return False, "marker lists no blob"
    have = _sizes(directories)
    for name, size in blobs.items():
        if have.get(name) != size:
            return False, f"blob {name[:16]} is {'missing' if name not in have else 'of another size'}"
    return True, f"{len(blobs)} staged blobs present with their sizes"


def write_marker(marker_path: Path, key: dict, blobs: dict[str, int]) -> None:
    marker_path = Path(marker_path)
    marker_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=marker_path.parent, prefix=".stage-")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump({"format": FORMAT, "key": key, "blobs": blobs}, fh, sort_keys=True)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, marker_path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def stage_or_reuse(*, enabled: bool, marker_path: Path, key: dict, directories: Iterable[Path],
                   stage: Callable, put: Callable, roots: Callable, log: Callable = print,
                   clock: Callable = time.monotonic) -> dict:
    """The export roots of the run ({cid: bytes}), after a full staging or a reuse of the last one.

    ``stage(put)`` is the full staging (it returns the roots); ``roots()`` reads and checks only the
    roots. Not ``enabled``: exactly ``stage(put)``, nothing is written.
    """
    if not enabled:
        return stage(put)
    directories = list(directories)
    started = clock()
    ok, why = reusable(marker_path, key, directories)
    if ok:
        objects = roots()
        log(f"RELAY_STAGE_REUSED {why}; export not read again; checked in {clock() - started:.1f} s")
        return objects
    log(f"RELAY_STAGE_FULL {why}; staging the whole export (minutes at launch shape)")
    recorded: dict[str, int] = {}

    def recording_put(cid, data):
        put(cid, data)
        recorded[cid.hex()] = len(data)

    objects = stage(recording_put)
    write_marker(marker_path, key, recorded)
    log(f"RELAY_STAGE_DONE blobs={len(recorded)} bytes={sum(recorded.values())} in {clock() - started:.1f} s; "
        f"marker written")
    return objects
