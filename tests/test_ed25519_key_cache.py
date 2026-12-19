"""Regression and parity tests for the bounded Ed25519 public-key cache."""
from __future__ import annotations

import pytest
from nacl.exceptions import BadSignatureError
from nacl.signing import SigningKey

from mesh.wire import ed25519


def test_ed25519_key_cache_does_not_thrash_at_1k_fleet() -> None:
    """1,000 rotating active fleet keys must stay resident instead of thrashing."""
    assert ed25519._native_public_key.cache_info().maxsize >= 4096

    keys = [SigningKey.generate() for _ in range(1024)]
    msg = b"mesh-1k-fleet-cache-test"
    triples = [
        (bytes(sk.verify_key), msg, bytes(sk.sign(msg).signature))
        for sk in keys
    ]

    ed25519._native_public_key.cache_clear()
    # Warm pass
    for pk, m, sig in triples:
        ed25519.verify(pk, m, sig)
    after_warm = ed25519._native_public_key.cache_info()

    # Second pass over the same 1,024 active keys must hit the cache (no eviction thrash)
    for pk, m, sig in triples:
        ed25519.verify(pk, m, sig)
    after_second = ed25519._native_public_key.cache_info()

    assert after_second.hits - after_warm.hits == len(triples)
    assert after_second.misses == after_warm.misses


def test_ed25519_key_cache_is_strictly_bounded_under_key_rotation_flood() -> None:
    """Even under an attacker rotating more keys than cache capacity, size stays bounded."""
    maxsize = ed25519._native_public_key.cache_info().maxsize
    assert maxsize is not None and 4096 <= maxsize <= 16384

    ed25519._native_public_key.cache_clear()
    # Probe maxsize + 64 distinct invalid/random 32-byte keys (fast: prime-point check)
    for i in range(maxsize + 64):
        raw = i.to_bytes(32, "little")
        ed25519._native_public_key(raw)
    info = ed25519._native_public_key.cache_info()
    assert info.currsize == maxsize


def test_ed25519_verify_behavior_identical_edge_cases() -> None:
    """Sizing the key cache must not change acceptance or rejection on edge cases."""
    sk = SigningKey.generate()
    pk = bytes(sk.verify_key)
    msg = b"edge-case-payload"
    sig = bytes(sk.sign(msg).signature)

    # Valid signature passes
    ed25519.verify(pk, msg, sig)

    # Flipped signature bit rejected
    bad_sig = bytearray(sig)
    bad_sig[0] ^= 0x01
    with pytest.raises(BadSignatureError):
        ed25519.verify(pk, msg, bytes(bad_sig))

    # Wrong message rejected
    with pytest.raises(BadSignatureError):
        ed25519.verify(pk, b"wrong-payload", sig)

    # Small-order public key (identity point y=1) rejected
    identity_pk = (1).to_bytes(32, "little")
    with pytest.raises(BadSignatureError):
        ed25519.verify(identity_pk, msg, sig)

    # Non-canonical S >= L rejected
    noncanon_s = sig[:32] + ed25519._L.to_bytes(32, "little")
    with pytest.raises(BadSignatureError):
        ed25519.verify(pk, msg, noncanon_s)

    # Non-canonical public key y >= P rejected
    noncanon_pk = ed25519._P.to_bytes(32, "little")
    with pytest.raises((BadSignatureError, ValueError)):
        ed25519.verify(noncanon_pk, msg, sig)

    # Malformed lengths rejected
    with pytest.raises((BadSignatureError, ValueError, TypeError)):
        ed25519.verify(pk[:31], msg, sig)
    with pytest.raises((BadSignatureError, ValueError, TypeError)):
        ed25519.verify(pk, msg, sig[:63])
