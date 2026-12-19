"""Length-prefixed container for authoritative state fan-out batches (WS-B F4).

Pure transport aggregation, mirroring `federated_relora_evidence_batch`: the
frames inside are unmodified `ExpertStateArtifact.to_bytes()` outputs and
every per-frame integrity check still runs on the consuming side. Unlike the
evidence container, each frame carries its OWN idempotency key: the relay
stores per-artifact mailbox rows without parsing opaque artifact manifests,
so per-destination dedup keeps exactly the legacy per-artifact granularity.

Deploy contract (documented, deploy-coordinated): a client only emits
`state_batch` Deliver items when MESH_BACKBONE_STATE_BATCH=1, and a relay
only unpacks them when the SAME env is set on the relay. A relay without the
flag NACKs the batch and the client falls back to per-artifact sends, so a
half-flipped fleet degrades instead of silently dropping state.
"""

from __future__ import annotations

import struct

MAGIC = b"FRSB"
VERSION = 1
_HEAD = struct.Struct("<4sBI")
_ITEM = struct.Struct("<HI")  # idempotency-key bytes, frame bytes
MAX_ITEMS = 4096
MAX_IDEM_BYTES = 4096
# Frame cap for one batch RPC. Also the publisher-side slicing bound: a
# batch larger than this must be split (or sent per-artifact).
MAX_BATCH_BYTES = 64 << 20


HEADER_BYTES = _HEAD.size
ITEM_PREFIX_BYTES = _ITEM.size


class StateBatchError(ValueError):
    """Raised when a state batch container is malformed."""


def packed_batch_size(items) -> int:
    """Exact packed container size for (idempotency_key, frame_len) pairs."""
    total = HEADER_BYTES
    for idem, frame_len in items:
        total += (
            ITEM_PREFIX_BYTES
            + len(str(idem).encode("utf-8"))
            + int(frame_len)
        )
    return total


def pack_state_batch(items) -> bytes:
    """items: iterable of (idempotency_key, frame_bytes)."""
    items = list(items)
    if not items:
        raise StateBatchError("refusing to pack an empty state batch")
    if len(items) > MAX_ITEMS:
        raise StateBatchError(f"batch of {len(items)} exceeds {MAX_ITEMS}")
    parts = [_HEAD.pack(MAGIC, VERSION, len(items))]
    total = _HEAD.size
    for idem, frame in items:
        idem_raw = str(idem).encode("utf-8")
        blob = bytes(frame)
        if not blob:
            raise StateBatchError("state batch frame is empty")
        if not idem_raw:
            # Per-item dedup at the relay keys on this; an empty key would
            # disable it for that row.
            raise StateBatchError("state batch item requires an idempotency key")
        if len(idem_raw) > MAX_IDEM_BYTES:
            raise StateBatchError("state batch idempotency key is oversized")
        parts.append(_ITEM.pack(len(idem_raw), len(blob)))
        parts.append(idem_raw)
        parts.append(blob)
        total += _ITEM.size + len(idem_raw) + len(blob)
        if total > MAX_BATCH_BYTES:
            raise StateBatchError(
                f"state batch exceeds the {MAX_BATCH_BYTES} byte frame cap"
            )
    return b"".join(parts)


def unpack_state_batch(blob: bytes) -> list[tuple[str, bytes]]:
    view = memoryview(blob)
    if len(view) > MAX_BATCH_BYTES:
        raise StateBatchError(
            f"state batch exceeds the {MAX_BATCH_BYTES} byte frame cap"
        )
    if len(view) < _HEAD.size:
        raise StateBatchError("state batch shorter than its header")
    magic, version, count = _HEAD.unpack_from(view, 0)
    if magic != MAGIC or version != VERSION:
        raise StateBatchError("bad state batch magic/version")
    if not 0 < count <= MAX_ITEMS:
        raise StateBatchError(f"implausible state batch count {count}")
    items: list[tuple[str, bytes]] = []
    offset = _HEAD.size
    for _ in range(count):
        if offset + _ITEM.size > len(view):
            raise StateBatchError("truncated state batch (missing lengths)")
        idem_len, frame_len = _ITEM.unpack_from(view, offset)
        offset += _ITEM.size
        if idem_len == 0 or idem_len > MAX_IDEM_BYTES or frame_len == 0:
            raise StateBatchError("invalid state batch item lengths")
        if offset + idem_len + frame_len > len(view):
            raise StateBatchError("truncated state batch item")
        idem = bytes(view[offset : offset + idem_len]).decode("utf-8")
        offset += idem_len
        items.append((idem, bytes(view[offset : offset + frame_len])))
        offset += frame_len
    if offset != len(view):
        raise StateBatchError(
            f"{len(view) - offset} trailing bytes after state batch"
        )
    return items
