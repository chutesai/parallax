"""C ABI loader and sealed-parameter-only gating for `libmesh_native`.

Security and consensus invariants:
1. Single fixed in-tree install path: `mesh/native/libmesh_native.{dylib,so}`.
   Never searches environment variables (`MESH_NATIVE_LIB`), working directories,
   out-of-tree target dirs, or system loader paths. Rejects symlinks.
2. Sealed-parameter-only selection: environment variables NEVER activate,
   disable, or redirect native kernels. Only a validated sealed `native_kernels`
   block from a `RunObject` can activate native kernels.
3. Refuse-to-start provenance verification: when `native_kernels.enabled` is
   True, `activate_from_run_object()` / `load_verified_lib()` verifies:
   - the installed library exists at the exact in-tree path and is not a symlink,
   - its SHA-256 content hash matches the sealed `library_sha256` (or
     `library_sha256_by_platform[current_platform_tag()]`),
   - its exported `mesh_native_abi_version()` equals `policy["abi_version"]`
     and `ABI_VERSION`.
   Any mismatch raises `NativeKernelPolicyError` so the trusted process refuses
   to start instead of silently mixing Python and native kernels across homes.
"""
from __future__ import annotations

import contextlib
import ctypes
import hashlib
import hmac
import os
import platform
import re
import sys
from contextvars import ContextVar
from pathlib import Path
from typing import Any, Iterator, Mapping

ABI_VERSION = 2

_LIB_NAME = "libmesh_native.dylib" if sys.platform == "darwin" else "libmesh_native.so"
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")

SUPPORTED_PLATFORMS = ("darwin_arm64", "linux_aarch64", "linux_x86_64")


class NativeKernelPolicyError(RuntimeError):
    """Raised when a sealed `native_kernels` policy cannot be satisfied (refuse to start)."""


class OwnedBuf(ctypes.Structure):
    _fields_ = [
        ("ptr", ctypes.c_void_p),
        ("len", ctypes.c_size_t),
        ("cap", ctypes.c_size_t),
    ]


def current_platform_tag() -> str:
    """Return canonical platform tag used in `library_sha256_by_platform`."""
    mach = platform.machine().lower()
    if sys.platform == "darwin":
        if mach in ("arm64", "aarch64"):
            return "darwin_arm64"
        return f"darwin_{mach}"
    if sys.platform.startswith("linux"):
        if mach in ("aarch64", "arm64"):
            return "linux_aarch64"
        if mach in ("x86_64", "amd64"):
            return "linux_x86_64"
        return f"linux_{mach}"
    return f"{sys.platform}_{mach}"


def installed_lib_path() -> Path:
    """Return the ONE fixed in-tree install path for `libmesh_native`."""
    return Path(__file__).resolve().parent / _LIB_NAME


def _check_installed_file(path: Path) -> Path:
    if path.is_symlink():
        raise NativeKernelPolicyError(
            f"native library path {path} is a symlink; refusing to load"
        )
    if not path.is_file():
        raise NativeKernelPolicyError(
            f"native library missing at fixed in-tree install path {path}; "
            f"build and install with `python scripts/build_mesh_native.py`"
        )
    resolved = path.resolve()
    if resolved.parent != path.parent.resolve():
        raise NativeKernelPolicyError(
            f"native library resolved outside package dir ({resolved}); refusing to load"
        )
    return resolved


def library_sha256(path: Path | None = None) -> str | None:
    """Compute lowercase 64-hex SHA-256 of the installed in-tree library, or None if absent/invalid."""
    p = installed_lib_path() if path is None else path
    if p.is_symlink() or not p.is_file():
        return None
    if p.resolve().parent != p.parent.resolve():
        return None
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _is_exact_int(val: Any) -> bool:
    return type(val) is int


def validate_native_kernels_policy(policy: Any) -> dict[str, Any]:
    """Validator for sealed run parameter `native_kernels` (torch-free, canonical CBOR safe)."""
    if not isinstance(policy, Mapping):
        raise ValueError("native_kernels must be a map")
    allowed = {
        "v",
        "enabled",
        "abi_version",
        "library_sha256",
        "library_sha256_by_platform",
        "trunk_merge",
        "wire_auth",
        "head_export",
        "workers",
    }
    extra = set(policy) - allowed
    if extra:
        raise ValueError(f"unknown native_kernels fields: {sorted(extra)}")
    if not _is_exact_int(policy.get("v")) or policy.get("v") != 1:
        raise ValueError("native_kernels.v must be integer 1")
    enabled_raw = policy.get("enabled", False)
    if type(enabled_raw) is not bool:
        raise ValueError("native_kernels.enabled must be a bool")

    for k in ("trunk_merge", "wire_auth", "head_export"):
        if k in policy and type(policy[k]) is not bool:
            raise ValueError(f"native_kernels.{k} must be a bool")

    workers_raw = policy.get("workers", 0)
    if not _is_exact_int(workers_raw) or workers_raw < 0 or workers_raw > 64:
        raise ValueError("native_kernels.workers must be an integer in 0..64")

    has_single = "library_sha256" in policy
    has_by_plat = "library_sha256_by_platform" in policy
    if has_single and has_by_plat:
        raise ValueError(
            "native_kernels cannot specify both library_sha256 and library_sha256_by_platform"
        )

    single_hash: str | None = None
    if has_single:
        h = policy["library_sha256"]
        if type(h) is not str or not _HEX64_RE.fullmatch(h):
            raise ValueError("native_kernels.library_sha256 must be 64 lowercase hex characters")
        single_hash = h

    by_plat: dict[str, str] | None = None
    if has_by_plat:
        raw_map = policy["library_sha256_by_platform"]
        if not isinstance(raw_map, Mapping) or not raw_map:
            raise ValueError("native_kernels.library_sha256_by_platform must be a non-empty map")
        by_plat = {}
        for ptag, phash in raw_map.items():
            if type(ptag) is not str or ptag not in SUPPORTED_PLATFORMS:
                raise ValueError(
                    f"native_kernels.library_sha256_by_platform unknown platform {ptag!r}; "
                    f"expected one of {SUPPORTED_PLATFORMS}"
                )
            if type(phash) is not str or not _HEX64_RE.fullmatch(phash):
                raise ValueError(
                    f"native_kernels.library_sha256_by_platform[{ptag!r}] must be 64 lowercase hex"
                )
            by_plat[ptag] = phash

    abi_raw = policy.get("abi_version")
    if enabled_raw:
        if not _is_exact_int(abi_raw) or abi_raw < 1:
            raise ValueError("native_kernels.abi_version (int >= 1) is required when enabled=True")
        if not has_single and not has_by_plat:
            raise ValueError(
                "native_kernels.library_sha256 (or library_sha256_by_platform) is required when enabled=True"
            )
        abi_ver = int(abi_raw)
    else:
        if abi_raw is not None:
            if not _is_exact_int(abi_raw) or abi_raw < 1:
                raise ValueError("native_kernels.abi_version must be an integer >= 1")
            abi_ver = int(abi_raw)
        else:
            abi_ver = ABI_VERSION

    out: dict[str, Any] = {
        "v": 1,
        "enabled": enabled_raw,
        "abi_version": abi_ver,
        "trunk_merge": bool(policy.get("trunk_merge", True)),
        "wire_auth": bool(policy.get("wire_auth", True)),
        "head_export": bool(policy.get("head_export", True)),
        "workers": int(workers_raw),
    }
    if single_hash is not None:
        out["library_sha256"] = single_hash
    if by_plat is not None:
        out["library_sha256_by_platform"] = by_plat
    return out


def _configure_signatures(lib: ctypes.CDLL) -> None:
    lib.mesh_native_abi_version.argtypes = []
    lib.mesh_native_abi_version.restype = ctypes.c_uint32

    lib.mesh_native_buf_free.argtypes = [ctypes.POINTER(OwnedBuf)]
    lib.mesh_native_buf_free.restype = None

    # Kernel #2: Wire Auth
    lib.mesh_native_ed25519_verify_one.argtypes = [
        ctypes.c_char_p,
        ctypes.c_char_p,
        ctypes.c_size_t,
        ctypes.c_char_p,
    ]
    lib.mesh_native_ed25519_verify_one.restype = ctypes.c_int32

    lib.mesh_native_ed25519_verify_batch.argtypes = [
        ctypes.c_size_t,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_size_t,
    ]
    lib.mesh_native_ed25519_verify_batch.restype = ctypes.c_int32

    lib.mesh_native_cbor_check.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t]
    lib.mesh_native_cbor_check.restype = ctypes.c_int32

    lib.mesh_native_cbor_check_batch.argtypes = [
        ctypes.c_size_t,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_void_p,
        ctypes.c_size_t,
    ]
    lib.mesh_native_cbor_check_batch.restype = ctypes.c_int32

    lib.mesh_native_sha256.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p]
    lib.mesh_native_sha256.restype = ctypes.c_int32

    lib.mesh_native_blake2b_256.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p]
    lib.mesh_native_blake2b_256.restype = ctypes.c_int32

    lib.mesh_native_verify_merkle_proof.argtypes = [
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_void_p,
    ]
    lib.mesh_native_verify_merkle_proof.restype = ctypes.c_int32

    # Kernel #3: Head Snapshot Export
    lib.mesh_native_snapshot_encode.argtypes = [
        ctypes.c_size_t,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_uint8,
        ctypes.c_uint8,
        ctypes.c_uint8,
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.POINTER(OwnedBuf)),
        ctypes.c_void_p,
    ]
    lib.mesh_native_snapshot_encode.restype = ctypes.c_int32

    # Kernel #1 + Item 3: Trunk Merge, Robust Stats, HQ4 Encode
    lib.mesh_native_trunk_merge_stream.argtypes = [
        ctypes.c_size_t,  # numel
        ctypes.c_size_t,  # block_size
        ctypes.c_uint8,   # value_bits
        ctypes.c_uint8,   # wire_lane
        ctypes.c_uint8,   # is_unit_domain
        ctypes.c_size_t,  # n_keys
        ctypes.c_void_p,  # key_offsets
        ctypes.c_void_p,  # key_numels
        ctypes.c_uint64,  # geometry_hash
        ctypes.c_uint8,   # check_geometry_hash
        ctypes.c_uint8,   # check_binding
        ctypes.c_uint64,  # fragment_id
        ctypes.c_uint64,  # version
        ctypes.c_size_t,  # n_fresh_sem
        ctypes.c_void_p,  # fresh_sem_hashes
        ctypes.c_size_t,  # n_debt_sem
        ctypes.c_void_p,  # debt_sem_hashes
        ctypes.c_size_t,  # k_offers
        ctypes.c_void_p,  # fresh_ptrs
        ctypes.c_void_p,  # fresh_lens
        ctypes.c_void_p,  # debt_ptrs
        ctypes.c_void_p,  # debt_lens
        ctypes.c_void_p,  # box_ids
        ctypes.c_void_p,  # fresh_cids_flat
        ctypes.c_void_p,  # fresh_has_cid
        ctypes.c_void_p,  # debt_cids_flat
        ctypes.c_void_p,  # debt_has_cid
        ctypes.c_void_p,  # weights
        ctypes.c_void_p,  # g_norms
        ctypes.c_double,  # norm_clip_mult
        ctypes.c_double,  # norm_floor
        ctypes.c_void_p,  # acc_q
        ctypes.c_void_p,  # acc_u
        ctypes.c_void_p,  # acc_d
        ctypes.c_void_p,  # support
        ctypes.c_void_p,  # out_sent_norms
        ctypes.c_void_p,  # out_debt_norms
        ctypes.c_void_p,  # out_densities
        ctypes.c_void_p,  # out_clip_scales
        ctypes.c_void_p,  # out_median_norm
        ctypes.c_void_p,  # out_failed_offer
        ctypes.c_size_t,  # workers
    ]
    lib.mesh_native_trunk_merge_stream.restype = ctypes.c_int32

    lib.mesh_native_trunk_robust_aggregate.argtypes = [
        ctypes.c_size_t,  # numel
        ctypes.c_size_t,  # block_size
        ctypes.c_uint8,   # value_bits
        ctypes.c_uint8,   # wire_lane
        ctypes.c_size_t,  # n_keys
        ctypes.c_void_p,  # key_offsets
        ctypes.c_void_p,  # key_numels
        ctypes.c_size_t,  # k_offers
        ctypes.c_void_p,  # fresh_ptrs
        ctypes.c_void_p,  # fresh_lens
        ctypes.c_void_p,  # offer_scales
        ctypes.c_uint8,   # mode
        ctypes.c_double,  # trim_fraction
        ctypes.c_size_t,  # tile_blocks
        ctypes.c_void_p,  # out_vals
        ctypes.c_void_p,  # out_support
        ctypes.c_void_p,  # out_norms
        ctypes.c_size_t,  # workers
    ]
    lib.mesh_native_trunk_robust_aggregate.restype = ctypes.c_int32

    lib.mesh_native_encode_hq4_tensor.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.POINTER(OwnedBuf)),
    ]
    lib.mesh_native_encode_hq4_tensor.restype = ctypes.c_int32


# Cache verified CDLL handles keyed by (resolved_path_str, sha256_hex)
_CDLL_CACHE: dict[tuple[str, str], ctypes.CDLL] = {}

# Process-wide sealed state (bound at trusted process startup via activate_from_run_object)
_PROCESS_POLICY: dict[str, Any] | None = None
_PROCESS_LIB: ctypes.CDLL | None = None
_PROCESS_SHA256: str | None = None

# Optional ContextVar override for scoped tests / multi-run harnesses
_CTX_STATE: ContextVar[tuple[dict[str, Any] | None, ctypes.CDLL | None, str | None] | None] = ContextVar(
    "mesh_native_sealed_state", default=None
)


def _extract_policy_block(run_or_policy: Mapping[str, Any] | None) -> Mapping[str, Any] | None:
    if run_or_policy is None:
        return None
    if not isinstance(run_or_policy, Mapping):
        raise NativeKernelPolicyError("run_or_policy must be a mapping or None")
    if "native_kernels" in run_or_policy:
        blk = run_or_policy["native_kernels"]
        if blk is None:
            return None
        if not isinstance(blk, Mapping):
            raise NativeKernelPolicyError("native_kernels must be a map")
        return blk
    # Direct policy dict (contains v/enabled without run_id)
    if "v" in run_or_policy and "enabled" in run_or_policy and "run_id" not in run_or_policy:
        return run_or_policy
    return None


def _expected_hash_for_host(validated: Mapping[str, Any]) -> str:
    if "library_sha256" in validated:
        return str(validated["library_sha256"])
    by_plat = validated.get("library_sha256_by_platform")
    if isinstance(by_plat, Mapping):
        tag = current_platform_tag()
        if tag not in by_plat:
            raise NativeKernelPolicyError(
                f"sealed native_kernels.library_sha256_by_platform has no entry for host platform {tag!r} "
                f"(sealed platforms: {sorted(by_plat)}); refusing to start"
            )
        return str(by_plat[tag])
    raise NativeKernelPolicyError("sealed native_kernels enabled without library_sha256; refusing to start")


def load_verified_lib(policy: Mapping[str, Any]) -> tuple[ctypes.CDLL, str]:
    """Load the ONE fixed in-tree library after verifying exact SHA-256 and ABI version.

    Raises `NativeKernelPolicyError` on any missing file, symlink, hash mismatch,
    load error, or ABI version mismatch. Never falls back silently.
    """
    try:
        validated = validate_native_kernels_policy(policy)
    except ValueError as exc:
        raise NativeKernelPolicyError(f"invalid native_kernels policy: {exc}") from exc

    if not validated["enabled"]:
        raise NativeKernelPolicyError("load_verified_lib called with enabled=False policy")

    sealed_abi = int(validated["abi_version"])
    if sealed_abi != ABI_VERSION:
        raise NativeKernelPolicyError(
            f"sealed native_kernels.abi_version={sealed_abi} != supported ABI {ABI_VERSION}; "
            f"refusing to start"
        )

    expected_sha = _expected_hash_for_host(validated)
    resolved = _check_installed_file(installed_lib_path())
    actual_sha = hashlib.sha256(resolved.read_bytes()).hexdigest()
    if not hmac.compare_digest(actual_sha, expected_sha):
        raise NativeKernelPolicyError(
            f"native library sha256 mismatch at {resolved}: "
            f"expected {expected_sha}, got {actual_sha}; refusing to start"
        )

    cache_key = (str(resolved), actual_sha)
    lib = _CDLL_CACHE.get(cache_key)
    if lib is None:
        try:
            lib = ctypes.CDLL(str(resolved))
            _configure_signatures(lib)
            actual_abi = int(lib.mesh_native_abi_version())
        except (OSError, AttributeError, ValueError) as exc:
            raise NativeKernelPolicyError(
                f"failed to load native library {resolved}: {exc}; refusing to start"
            ) from exc
        if actual_abi != sealed_abi:
            raise NativeKernelPolicyError(
                f"native library ABI version mismatch at {resolved}: "
                f"sealed {sealed_abi}, library reported {actual_abi}; refusing to start"
            )
        _CDLL_CACHE[cache_key] = lib
    else:
        actual_abi = int(lib.mesh_native_abi_version())
        if actual_abi != sealed_abi:
            raise NativeKernelPolicyError(
                f"native library ABI version mismatch: sealed {sealed_abi}, got {actual_abi}"
            )
    return lib, actual_sha


def activate_from_run_object(run_or_policy: Mapping[str, Any] | None) -> dict[str, Any] | None:
    """Bind process-wide native-kernel state strictly from a sealed `RunObject`.

    Must be called at startup of trusted processes (`run_syncer_home`, relay
    `serve`, control services) after verifying the `RunObject`.
    Refuses to start (`NativeKernelPolicyError`) if `native_kernels.enabled=True`
    and the fixed in-tree library is missing, has a different SHA-256, or has a
    different ABI version.
    """
    global _PROCESS_POLICY, _PROCESS_LIB, _PROCESS_SHA256
    blk = _extract_policy_block(run_or_policy)
    if blk is None:
        _PROCESS_POLICY = None
        _PROCESS_LIB = None
        _PROCESS_SHA256 = None
        return None
    try:
        validated = validate_native_kernels_policy(blk)
    except ValueError as exc:
        raise NativeKernelPolicyError(f"invalid sealed native_kernels block: {exc}") from exc
    if not validated["enabled"]:
        _PROCESS_POLICY = validated
        _PROCESS_LIB = None
        _PROCESS_SHA256 = None
        return validated
    lib, sha = load_verified_lib(validated)
    _PROCESS_POLICY = validated
    _PROCESS_LIB = lib
    _PROCESS_SHA256 = sha
    return validated


@contextlib.contextmanager
def sealed_native_policy(run_or_policy: Mapping[str, Any] | None) -> Iterator[dict[str, Any] | None]:
    """Context-scoped activation of a sealed `native_kernels` policy (for tests/harnesses)."""
    blk = _extract_policy_block(run_or_policy)
    if blk is None:
        tok = _CTX_STATE.set((None, None, None))
        try:
            yield None
        finally:
            _CTX_STATE.reset(tok)
        return

    try:
        validated = validate_native_kernels_policy(blk)
    except ValueError as exc:
        raise NativeKernelPolicyError(f"invalid sealed native_kernels block: {exc}") from exc
    if not validated["enabled"]:
        tok = _CTX_STATE.set((validated, None, None))
        try:
            yield validated
        finally:
            _CTX_STATE.reset(tok)
        return

    lib, sha = load_verified_lib(validated)
    tok = _CTX_STATE.set((validated, lib, sha))
    try:
        yield validated
    finally:
        _CTX_STATE.reset(tok)


def build_sealed_native_policy(
    *,
    trunk_merge: bool = True,
    wire_auth: bool = True,
    head_export: bool = True,
    workers: int = 0,
    by_platform: bool = False,
) -> dict[str, Any]:
    """Construct a valid sealed `native_kernels` block pinned to the currently installed in-tree library."""
    resolved = _check_installed_file(installed_lib_path())
    sha = hashlib.sha256(resolved.read_bytes()).hexdigest()
    blk: dict[str, Any] = {
        "v": 1,
        "enabled": True,
        "abi_version": ABI_VERSION,
        "trunk_merge": bool(trunk_merge),
        "wire_auth": bool(wire_auth),
        "head_export": bool(head_export),
        "workers": int(workers),
    }
    if by_platform:
        blk["library_sha256_by_platform"] = {current_platform_tag(): sha}
    else:
        blk["library_sha256"] = sha
    return validate_native_kernels_policy(blk)


def _active_state() -> tuple[dict[str, Any] | None, ctypes.CDLL | None, str | None]:
    ctx = _CTX_STATE.get()
    if ctx is not None:
        return ctx
    return _PROCESS_POLICY, _PROCESS_LIB, _PROCESS_SHA256


def active_native_policy() -> dict[str, Any] | None:
    pol, _lib, _sha = _active_state()
    return dict(pol) if pol is not None else None


def active_library_sha256() -> str | None:
    _pol, _lib, sha = _active_state()
    return sha


def load_lib() -> ctypes.CDLL | None:
    """Return the verified active `ctypes.CDLL` handle, or None when native kernels are not active."""
    pol, lib, _sha = _active_state()
    if pol is None or not pol.get("enabled", False):
        return None
    if lib is None:
        raise NativeKernelPolicyError(
            "sealed native_kernels policy is enabled without a verified library handle"
        )
    return lib


def is_available() -> bool:
    """True iff a non-symlink library exists at the fixed in-tree install path."""
    return library_sha256() is not None


def native_kernels_enabled(
    run_or_policy: Mapping[str, Any] | None = None,
    *,
    kernel: str | None = None,
) -> bool:
    """Return True iff the active (or passed) SEALED run parameter enables `kernel`.

    Environment variables NEVER enable, disable, or redirect native kernels.
    When a sealed policy enables native kernels, missing/mismatched library
    raises `NativeKernelPolicyError` rather than silently falling back to Python.
    """
    if run_or_policy is not None:
        blk = _extract_policy_block(run_or_policy)
        if blk is None:
            return False
        try:
            validated = validate_native_kernels_policy(blk)
        except ValueError as exc:
            raise NativeKernelPolicyError(f"invalid sealed native_kernels block: {exc}") from exc
        if not validated["enabled"]:
            return False
        if kernel is not None and not bool(validated.get(kernel, True)):
            return False
        # Fail closed: require verified library (never silent fallback)
        load_verified_lib(validated)
        return True

    pol, lib, _sha = _active_state()
    if pol is None or not pol.get("enabled", False):
        return False
    if kernel is not None and not bool(pol.get(kernel, True)):
        return False
    if lib is None:
        raise NativeKernelPolicyError(
            "sealed native_kernels policy is enabled without a verified library handle"
        )
    return True


def native_workers(default: int = 4) -> int:
    pol, _lib, _sha = _active_state()
    if pol is not None:
        w = int(pol.get("workers", 0))
        if w > 0:
            return min(w, 64)
    return max(1, min(int(default), os.cpu_count() or 4))
