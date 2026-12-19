"""Length-prefixed container for per-key evidence frames.

Pure transport aggregation: the frames inside are unmodified
`FederatedHeadEvidence.to_bytes()` outputs, and every per-frame integrity and
authorization check still runs on the receiving side. Batching exists because
the per-ARTIFACT fixed cost (prepare job on a shared CUDA stream, HTTP POST,
JWT, transport slot) is ~200ms, and the fold schedule needs ~75 artifacts per
step -- infeasible per-key, trivial per-owner.
"""
from __future__ import annotations

import struct

MAGIC = b"FREB"
VERSION = 1
_HEAD = struct.Struct("<4sBI")
_LEN = struct.Struct("<I")
MAX_FRAMES = 65536
MAX_FRAME_BYTES = 256 << 20


class EvidenceBatchError(ValueError):
    """Raised when a batch container is malformed."""


def pack_evidence_batch(frames) -> bytes:
    frames = list(frames)
    if not frames:
        raise EvidenceBatchError("refusing to pack an empty evidence batch")
    if len(frames) > MAX_FRAMES:
        raise EvidenceBatchError(f"batch of {len(frames)} exceeds {MAX_FRAMES}")
    parts = [_HEAD.pack(MAGIC, VERSION, len(frames))]
    for frame in frames:
        blob = bytes(frame)
        if not blob or len(blob) > MAX_FRAME_BYTES:
            raise EvidenceBatchError("frame is empty or oversized")
        parts.append(_LEN.pack(len(blob)))
        parts.append(blob)
    return b"".join(parts)


def unpack_evidence_batch(blob: bytes) -> list:
    view = memoryview(blob)
    if len(view) < _HEAD.size:
        raise EvidenceBatchError("batch shorter than its header")
    magic, version, count = _HEAD.unpack_from(view, 0)
    if magic != MAGIC or version != VERSION:
        raise EvidenceBatchError("bad batch magic/version")
    if not 0 < count <= MAX_FRAMES:
        raise EvidenceBatchError(f"implausible batch count {count}")
    frames, offset = [], _HEAD.size
    for _ in range(count):
        if offset + _LEN.size > len(view):
            raise EvidenceBatchError("truncated batch (missing length)")
        (length,) = _LEN.unpack_from(view, offset)
        offset += _LEN.size
        if length == 0 or length > MAX_FRAME_BYTES or offset + length > len(view):
            raise EvidenceBatchError("truncated or oversized frame")
        frames.append(bytes(view[offset : offset + length]))
        offset += length
    if offset != len(view):
        raise EvidenceBatchError(f"{len(view) - offset} trailing bytes after batch")
    return frames
