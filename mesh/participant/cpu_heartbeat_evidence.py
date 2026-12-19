"""Bounded original acknowledged CPU heartbeat bytes; no authorization cache."""
import errno
from itertools import islice
import os
from pathlib import Path
import stat
import tempfile

MAX_ACKS = 64
MAX_BYTES = 64 << 10


def history(path):
    return Path(path).with_name(Path(path).name+'.history')


def name(sequence):
    if type(sequence) is not int or not 0 < sequence < 1 << 64:
        raise OSError(errno.EINVAL, 'invalid heartbeat evidence sequence')
    return f'{sequence:020d}.cbor'


def inventory(directory):
    """Bound inventory before reading any body; symlinks are never evidence."""
    meta = directory.lstat()
    if not stat.S_ISDIR(meta.st_mode):
        raise OSError(errno.EINVAL, 'heartbeat history is not a regular directory')
    with os.scandir(directory) as entries:
        rows = list(islice(entries, MAX_ACKS+1))
    if len(rows) > MAX_ACKS:
        raise OSError(errno.EFBIG, 'heartbeat history exceeds its bound')
    result = {}
    for row in rows:
        if (len(row.name) != 25 or not row.name[:20].isascii() or not row.name[:20].isdigit()
                or row.name[20:] != '.cbor' or row.name != name(int(row.name[:20]))):
            raise OSError(errno.EINVAL, 'unknown heartbeat history entry')
        meta = row.stat(follow_symlinks=False)
        if not stat.S_ISREG(meta.st_mode) or not 0 < meta.st_size <= MAX_BYTES:
            raise OSError(errno.EINVAL, 'invalid heartbeat history file')
        result[int(row.name[:20])] = Path(row.path)
    return result


def retain(path, raw, *, sequence):
    """Called only after the original RPC succeeded; IO cannot change it."""
    directory = history(path)
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    entries = inventory(directory)
    target = directory/name(sequence)
    if sequence in entries:
        if target.read_bytes() != raw:
            raise OSError(errno.EINVAL, 'heartbeat history identity changed')
        return
    # Remove the oldest before adding one, so a concurrent reader always sees
    # at most MAX_ACKS files. It can miss a retired body, never invent one.
    if len(entries) == MAX_ACKS:
        entries[min(entries)].unlink()
    # The closed history inventory must never see an atomic writer's staging
    # name or partial bytes. Stage on the same filesystem, OUTSIDE its directory,
    # and link the completed private file into place without replacing an
    # existing sequence. A crash can leave only an unconsumed sibling temp.
    fd, temporary = tempfile.mkstemp(prefix='.'+directory.name+'.', dir=directory.parent)
    try:
        os.fchmod(fd, 0o600)
        with os.fdopen(fd, 'wb') as handle:
            handle.write(raw)
            handle.flush()
            os.fsync(handle.fileno())
        try:
            os.link(temporary, target)
        except FileExistsError:
            if target.read_bytes() != raw:
                raise OSError(errno.EINVAL, 'heartbeat history identity changed')
        dfd = os.open(directory, os.O_RDONLY)
        try:
            os.fsync(dfd)
        finally:
            os.close(dfd)
    finally:
        os.unlink(temporary)
