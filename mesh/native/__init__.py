"""Optional memory-safe Rust native kernels for 1k-learner syncer & control hot paths.

All kernels are OFF by default (pure-Python reference path identical to `the main lane`).
Selection is strictly by sealed run parameter `run_object["native_kernels"]`
pinned to the library's SHA-256 content hash and ABI version (no environment
variable activation or library path overrides). Trusted processes whose sealed
run parameter enables native kernels refuse to start if the fixed in-tree
library is missing, has a different hash, or has a different ABI version.
"""
from __future__ import annotations

from ._loader import (
    ABI_VERSION,
    SUPPORTED_PLATFORMS,
    NativeKernelPolicyError,
    activate_from_run_object,
    active_library_sha256,
    active_native_policy,
    build_sealed_native_policy,
    current_platform_tag,
    installed_lib_path,
    is_available,
    library_sha256,
    load_lib,
    load_verified_lib,
    native_kernels_enabled,
    native_workers,
    sealed_native_policy,
    validate_native_kernels_policy,
)

__all__ = [
    "ABI_VERSION",
    "SUPPORTED_PLATFORMS",
    "NativeKernelPolicyError",
    "activate_from_run_object",
    "active_library_sha256",
    "active_native_policy",
    "build_sealed_native_policy",
    "current_platform_tag",
    "installed_lib_path",
    "is_available",
    "library_sha256",
    "load_lib",
    "load_verified_lib",
    "native_kernels_enabled",
    "native_workers",
    "sealed_native_policy",
    "validate_native_kernels_policy",
]
