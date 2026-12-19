"""Ceremony side of the sealed ``native_kernels`` run parameter.

A run object may carry ``native_kernels``: which native kernels the trusted processes of the run
use, pinned to the SHA-256 of the one library distributed with the tree (fixed path
``mesh/native/libmesh_native.{so,dylib}``) and to its ABI version. Every trusted process that
activates the block at start (relay ``serve``, trunk home) refuses to start when the library at
that path is missing, is a symlink, has other bytes or another ABI, and never falls back to the
interpreter path while the block is sealed (``mesh/native/_loader.py``).

This module is the only place a ceremony gets the block from: it hashes the installed library on
the ceremony host. Nothing here reads the environment. With no kernel named nothing is written and
the run object carries no block, which is the behaviour of every run before this path existed.
"""
from __future__ import annotations

from typing import Any, Iterable

KERNELS: tuple[str, ...] = ("wire_auth", "trunk_merge", "head_export")


class NativeSealError(RuntimeError):
    """The requested block cannot be sealed on this host."""


def parse_kernels(text: str | Iterable[str] | None) -> tuple[str, ...]:
    """``"wire_auth,trunk_merge"`` or a sequence of names -> sorted unique known names."""
    if text is None:
        return ()
    names = [p.strip() for p in (text.split(",") if isinstance(text, str) else list(text))]
    names = [n for n in names if n]
    unknown = sorted(set(names) - set(KERNELS))
    if unknown:
        raise NativeSealError(f"unknown native kernels {unknown}; known: {list(KERNELS)}")
    return tuple(k for k in KERNELS if k in names)


def seal_block(kernels: str | Iterable[str], *, workers: int = 0) -> dict[str, Any]:
    """The block to seal: only the named kernels on, pinned to the installed library's hash."""
    from mesh.native import _loader as L

    names = parse_kernels(kernels)
    if not names:
        raise NativeSealError("no native kernel named; to seal none, leave native_kernels out of the spec")
    try:
        block = L.build_sealed_native_policy(
            trunk_merge="trunk_merge" in names, wire_auth="wire_auth" in names,
            head_export="head_export" in names, workers=int(workers),
        )
        # The ceremony host must itself be able to load what it seals (same bytes, same ABI).
        L.load_verified_lib(block)
    except (L.NativeKernelPolicyError, ValueError) as exc:
        raise NativeSealError(f"cannot seal native_kernels on this host: {exc}") from exc
    return block


def apply_to_spec(spec: dict[str, Any], kernels: str | Iterable[str] | None, *, workers: int = 0) -> dict[str, Any]:
    """Write the block into a ceremony spec, in place; with no kernel named the spec is untouched."""
    names = parse_kernels(kernels)
    if not names:
        return spec
    block = seal_block(names, workers=workers)
    if spec.get("native_kernels") not in (None, block):
        raise NativeSealError("spec already carries a different native_kernels block")
    spec["native_kernels"] = block
    return spec
