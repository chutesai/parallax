"""Immutable contribution identity (LIBP2P_BACKBONE v8 §2.7)."""

from __future__ import annotations

import hashlib


def contrib_digest(
    values: bytes,
    *,
    round_key: str,
    composer_id: int,
) -> bytes:
    """blake2b(values ‖ round_key ‖ composer_id). Computed at snapshot time."""
    h = hashlib.blake2b(digest_size=32)
    h.update(values)
    h.update(b"\x00")
    h.update(round_key.encode("utf-8"))
    h.update(b"\x00")
    h.update(int(composer_id).to_bytes(8, "little", signed=False))
    return h.digest()


def inclusion_of(own_digest: bytes, included_digests: bytes | list[bytes]) -> bool:
    """True iff this contribution was folded into the committed result."""
    if isinstance(included_digests, (bytes, bytearray)):
        return own_digest in unpack_digests(bytes(included_digests))
    return own_digest in included_digests


def pack_digests(digests: list[bytes]) -> bytes:
    for item in digests:
        if len(item) != 32:
            raise ValueError(f"contrib digest must be 32 bytes, got {len(item)}")
    return b"".join(digests)


def unpack_digests(blob: bytes) -> tuple[bytes, ...]:
    if len(blob) % 32 != 0:
        raise ValueError("included_digests blob is not a multiple of 32")
    return tuple(blob[i : i + 32] for i in range(0, len(blob), 32))
