"""Local checkpoint layout of the native Mac learner: records in content-addressed chunks.

The capture yields ordered records (a header, then typed pieces of at most 4 MiB).  The base
layout frames all of them into one file, ``mlx_checkpoint.bin``, built whole in memory.  The
chunked layout (learner-local option ``ckpt_mlx_chunked``) frames the same records, in the same
order and with the same framing, into chunks of about 8 MiB that are named by their SHA-256 and
handed to the checkpoint writer one by one:

- memory while capturing is one chunk plus the writer's queue, not twice the state;
- a chunk whose records did not change has the same name as in the previous checkpoint, so the
  writer's hard-link option applies to it;
- ``manifest.cbor`` lists the chunks in order, so the directory can be verified by re-hashing.

What authorizes a restore is unchanged: the ordered root over the records, recomputed by the
session while it installs them and again from the device afterwards.  The manifest carries that
root; ``latest.json`` carries the digest of the manifest.

This module imports nothing of the device runtime.
"""
from __future__ import annotations

import hashlib
import struct
from pathlib import Path

from mesh.runtime.fleet_formats import tensors as F
from mesh.runtime.fleet_formats.torch_checkpoint import REF

FORMAT = 'mlx-local-records-v1'
SINGLE_FILE = 'mlx_checkpoint.bin'
# A chunk is closed before it would pass this size, and at the first record of another array once
# it holds at least CUT_MIN_BYTES: a record that changes its size then moves only the boundaries
# up to the next large array, not every later chunk.
# (two 4 MiB pieces with their framing fit one chunk).
CHUNK_BYTES = (8 << 20) + (64 << 10)
CUT_MIN_BYTES = 1 << 20
_FRAME = struct.Struct('<II')


def frame(name: str, payload: bytes) -> tuple[bytes, bytes, bytes]:
    """The single-file layout's framing of one record: lengths, name, payload."""
    encoded = name.encode('utf-8')
    return _FRAME.pack(len(encoded), len(payload)), encoded, payload


class RecordChunker:
    """A capture sink: frames records into content-addressed chunks and hands each to ``put``.

    ``put(digest_hex, raw)`` is the checkpoint writer's ``enqueue_chunk``; it may block, which is
    what bounds memory.  Call ``finish(root)`` with the capture's ordered root when it ends.
    """

    def __init__(self, put, *, chunk_bytes: int = CHUNK_BYTES, cut_min_bytes: int = CUT_MIN_BYTES):
        self._put = put
        self._chunk_bytes = max(1, int(chunk_bytes))
        self._cut_min_bytes = max(0, int(cut_min_bytes))
        self._parts: list[bytes] = []
        self._size = 0
        self._array = None
        self._digests: list[str] = []
        self._total = 0
        self._records = 0
        self._finished = False

    def _flush(self) -> None:
        if not self._parts:
            return
        raw = b''.join(self._parts)
        self._parts, self._size = [], 0
        digest = hashlib.sha256(raw).hexdigest()
        self._digests.append(digest)
        self._total += len(raw)
        self._put(digest, raw)

    def __call__(self, record) -> None:
        F.require(not self._finished, 'checkpoint capture already finished')
        name, payload = record.name, record.payload
        F.require(type(name) is str and type(payload) is bytes, 'checkpoint record differs')
        parts = frame(name, payload)
        size = sum(len(p) for p in parts)
        array = name.split('@', 1)[0]
        if self._parts and (
            self._size + size > self._chunk_bytes
            or self._records == 1                      # the header is a chunk of its own
            or (array != self._array and self._size >= self._cut_min_bytes)
        ):
            self._flush()
        self._parts.extend(parts)
        self._size += size
        self._array = array
        self._records += 1

    def finish(self, root: bytes) -> tuple[bytes, str]:
        """Close the last chunk; return (manifest bytes, hex digest of the manifest)."""
        F.require(type(root) is bytes and len(root) == 32, 'checkpoint ordered root required')
        F.require(not self._finished and self._records > 0, 'checkpoint capture is empty')
        self._flush()
        self._finished = True
        manifest = F.pack(dict(
            format=FORMAT,
            root=root,
            records=self._records,
            state=dict(records={REF: ('uint8', (self._total,), tuple(self._digests))}),
        ))
        return manifest, hashlib.sha256(manifest).hexdigest()


def read_manifest(ckpt_dir) -> dict | None:
    """The chunked layout's manifest of ``ckpt_dir``, or None when the directory is not in that layout."""
    path = Path(ckpt_dir) / 'manifest.cbor'
    try:
        raw = path.read_bytes()
    except OSError:
        return None
    if not raw:
        return None
    try:
        row = F.unpack(raw)
    except Exception:
        return None
    if type(row) is not dict or row.get('format') != FORMAT:
        return None
    return dict(row, _raw=raw)


def is_restorable(ckpt_dir) -> bool:
    """True when ``ckpt_dir`` holds a local checkpoint in either layout."""
    return (Path(ckpt_dir) / SINGLE_FILE).is_file() or read_manifest(ckpt_dir) is not None


def _iter_frames(read, record_type):
    while True:
        head = read(_FRAME.size)
        if not head:
            return
        F.require(len(head) == _FRAME.size, 'checkpoint record framing is cut short')
        name_len, payload_len = _FRAME.unpack(head)
        name = read(name_len)
        payload = read(payload_len)
        F.require(len(name) == name_len and len(payload) == payload_len, 'checkpoint record framing is cut short')
        yield record_type(name.decode('utf-8'), payload)


def open_records(ckpt_dir, digest_hex: str, record_type):
    """(ordered record iterator, expected ordered root) of a local checkpoint in either layout.

    ``digest_hex`` is ``latest.json``'s: the ordered root itself for the single-file layout, the
    digest of the manifest for the chunked one.  Every chunk is hashed against its name as it is
    read, and the bytes read must add up to the manifest's total.
    """
    ckpt_dir = Path(ckpt_dir)
    row = read_manifest(ckpt_dir)
    if row is None:
        def single():
            with (ckpt_dir / SINGLE_FILE).open('rb') as fh:
                yield from _iter_frames(fh.read, record_type)
        return single(), bytes.fromhex(str(digest_hex))

    F.require(hashlib.sha256(row['_raw']).hexdigest() == str(digest_hex),
              'local checkpoint manifest digest differs from latest.json')
    F.require(set(row) == {'format', 'root', 'records', 'state', '_raw'} and type(row['root']) is bytes
              and len(row['root']) == 32 and type(row['records']) is int
              and type(row['state']) is dict and set(row['state']) == {'records'}
              and type(row['state']['records']) is dict and set(row['state']['records']) == {REF},
              'local checkpoint manifest differs')
    dtype, shape, digests = row['state']['records'][REF]
    F.require(dtype == 'uint8' and type(shape) is tuple and len(shape) == 1 and type(digests) is tuple
              and all(type(d) is str and len(d) == 64 and all(c in '0123456789abcdef' for c in d) for d in digests),
              'local checkpoint manifest differs')

    def chunked():
        total = count = 0
        for digest in digests:
            raw = (ckpt_dir / digest).read_bytes()
            F.require(hashlib.sha256(raw).hexdigest() == digest, 'local checkpoint chunk digest differs')
            total += len(raw)
            view = memoryview(raw)
            offset = 0

            def read(n, _view=view):
                nonlocal offset
                piece = bytes(_view[offset:offset + n])
                offset += len(piece)
                return piece
            for record in _iter_frames(read, record_type):
                count += 1
                yield record
        F.require(total == shape[0] and count == row['records'], 'local checkpoint record inventory differs')
    return chunked(), row['root']
