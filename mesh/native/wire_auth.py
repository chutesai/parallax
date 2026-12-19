"""Kernel #2 Python wrapper: GIL-free Ed25519 (single & parallel batch),
RFC 8949 §4.2.1 canonical CBOR validator, SHA-256 / BLAKE2b-256, and Merkle proof check.
"""
from __future__ import annotations

import ctypes
from typing import Any, Mapping, Sequence

from ._loader import load_lib, native_workers


def ed25519_verify_one(public_key: bytes, message: bytes, signature: bytes) -> bool:
    """Strict Ed25519 verify in Rust (`ed25519-dalek`), GIL released.

    Returns True on strict acceptance; returns False on invalid/non-strict input
    (callers needing NaCl fallback for rare non-canonical points can fall back on False).
    """
    lib = load_lib()
    if lib is None:
        return False
    if (
        type(public_key) is not bytes
        or len(public_key) != 32
        or type(signature) is not bytes
        or len(signature) != 64
        or type(message) is not bytes
    ):
        return False
    return lib.mesh_native_ed25519_verify_one(public_key, message, len(message), signature) == 1


def ed25519_verify_batch(
    items: Sequence[tuple[bytes, bytes, bytes]],
    *,
    workers: int = 0,
) -> list[bool]:
    """Parallel GIL-free Ed25519 strict verification of `(pubkey, message, sig)` triples."""
    n = len(items)
    if n == 0:
        return []
    lib = load_lib()
    if lib is None:
        raise RuntimeError("libmesh_native is not loaded")

    pubs_buf = bytearray(n * 32)
    sigs_buf = bytearray(n * 64)
    msg_ptrs = (ctypes.c_void_p * n)()
    msg_lens = (ctypes.c_size_t * n)()
    keep_refs: list[bytes] = []
    valid_shape = [True] * n

    for i, (pk, msg, sg) in enumerate(items):
        if (
            type(pk) is not bytes
            or len(pk) != 32
            or type(sg) is not bytes
            or len(sg) != 64
            or type(msg) is not bytes
        ):
            valid_shape[i] = False
            msg_ptrs[i] = 0
            msg_lens[i] = 0
            continue
        pubs_buf[i * 32 : (i + 1) * 32] = pk
        sigs_buf[i * 64 : (i + 1) * 64] = sg
        keep_refs.append(msg)
        msg_ptrs[i] = ctypes.cast(ctypes.c_char_p(msg), ctypes.c_void_p).value or 0
        msg_lens[i] = len(msg)

    pubs_arr = (ctypes.c_uint8 * (n * 32)).from_buffer(pubs_buf)
    sigs_arr = (ctypes.c_uint8 * (n * 64)).from_buffer(sigs_buf)
    out_arr = (ctypes.c_uint8 * n)()
    w = workers if workers > 0 else native_workers(4)
    rc = lib.mesh_native_ed25519_verify_batch(
        n,
        ctypes.byref(pubs_arr),
        ctypes.byref(msg_ptrs),
        ctypes.byref(msg_lens),
        ctypes.byref(sigs_arr),
        ctypes.byref(out_arr),
        w,
    )
    if rc != 0:
        raise RuntimeError(f"mesh_native_ed25519_verify_batch failed with rc={rc}")
    return [bool(out_arr[i]) and valid_shape[i] for i in range(n)]


def cbor_check_code(data: bytes | bytearray | memoryview, *, max_depth: int = 8) -> int:
    """Zero-allocation RFC 8949 §4.2.1 / B1.2 canonical CBOR validator (0 = OK)."""
    lib = load_lib()
    if lib is None:
        raise RuntimeError("libmesh_native is not loaded")
    b = data if type(data) is bytes else bytes(data)
    ptr = ctypes.cast(ctypes.c_char_p(b), ctypes.c_void_p).value if len(b) else 0
    return int(lib.mesh_native_cbor_check(ptr, len(b), int(max_depth)))


def cbor_check(data: bytes | bytearray | memoryview, *, max_depth: int = 8) -> bool:
    return cbor_check_code(data, max_depth=max_depth) == 0


def cbor_check_batch(
    items: Sequence[bytes],
    *,
    max_depth: int = 8,
    workers: int = 0,
) -> list[int]:
    """Parallel GIL-free canonical CBOR validation of N byte strings."""
    n = len(items)
    if n == 0:
        return []
    lib = load_lib()
    if lib is None:
        raise RuntimeError("libmesh_native is not loaded")
    ptrs = (ctypes.c_void_p * n)()
    lens = (ctypes.c_size_t * n)()
    keep: list[bytes] = []
    for i, raw in enumerate(items):
        b = raw if type(raw) is bytes else bytes(raw)
        keep.append(b)
        ptrs[i] = ctypes.cast(ctypes.c_char_p(b), ctypes.c_void_p).value if len(b) else 0
        lens[i] = len(b)
    out = (ctypes.c_int32 * n)()
    w = workers if workers > 0 else native_workers(4)
    rc = lib.mesh_native_cbor_check_batch(
        n, ctypes.byref(ptrs), ctypes.byref(lens), int(max_depth), ctypes.byref(out), w
    )
    if rc != 0:
        raise RuntimeError(f"mesh_native_cbor_check_batch failed with rc={rc}")
    return [int(out[i]) for i in range(n)]


def sha256_native(data: bytes) -> bytes:
    lib = load_lib()
    if lib is None:
        raise RuntimeError("libmesh_native is not loaded")
    b = data if type(data) is bytes else bytes(data)
    out = (ctypes.c_uint8 * 32)()
    ptr = ctypes.cast(ctypes.c_char_p(b), ctypes.c_void_p).value if len(b) else 0
    rc = lib.mesh_native_sha256(ptr, len(b), ctypes.byref(out))
    if rc != 0:
        raise RuntimeError(f"mesh_native_sha256 failed with rc={rc}")
    return bytes(out)


def blake2b_256_native(data: bytes) -> bytes:
    lib = load_lib()
    if lib is None:
        raise RuntimeError("libmesh_native is not loaded")
    b = data if type(data) is bytes else bytes(data)
    out = (ctypes.c_uint8 * 32)()
    ptr = ctypes.cast(ctypes.c_char_p(b), ctypes.c_void_p).value if len(b) else 0
    rc = lib.mesh_native_blake2b_256(ptr, len(b), ctypes.byref(out))
    if rc != 0:
        raise RuntimeError(f"mesh_native_blake2b_256 failed with rc={rc}")
    return bytes(out)


def verify_merkle_proof_native(
    leaf_cbor: bytes,
    path: Sequence[Mapping[str, Any]],
    expected_root: bytes,
) -> bool:
    """Verify learner-tier Merkle proof in Rust (exact parity with `learner_tier.verify_merkle_proof`)."""
    lib = load_lib()
    if lib is None:
        raise RuntimeError("libmesh_native is not loaded")
    if len(expected_root) != 32 or len(path) > 20:
        return False
    plen = len(path)
    sides = (ctypes.c_uint8 * plen)()
    sibs = bytearray(plen * 32)
    for i, step in enumerate(path):
        if type(step) is not dict or set(step) != {"side", "hash"}:
            return False
        s = step["side"]
        h = step["hash"]
        if s not in ("L", "R") or type(h) is not bytes or len(h) != 32:
            return False
        sides[i] = 0 if s == "L" else 1
        sibs[i * 32 : (i + 1) * 32] = h
    sibs_arr = (ctypes.c_uint8 * (plen * 32)).from_buffer(sibs) if plen else None
    leaf_b = leaf_cbor if type(leaf_cbor) is bytes else bytes(leaf_cbor)
    root_b = expected_root if type(expected_root) is bytes else bytes(expected_root)
    lf_ptr = ctypes.cast(ctypes.c_char_p(leaf_b), ctypes.c_void_p).value if len(leaf_b) else 0
    rt_ptr = ctypes.cast(ctypes.c_char_p(root_b), ctypes.c_void_p).value
    return (
        lib.mesh_native_verify_merkle_proof(
            lf_ptr,
            len(leaf_b),
            ctypes.byref(sides) if plen else 0,
            ctypes.byref(sibs_arr) if sibs_arr is not None else 0,
            plen,
            rt_ptr,
        )
        == 1
    )
