"""Restart-reproducible stochastic rounding seed derivation.

Derives deterministic 32-bit unsigned seeds from (run_seed, update, microbatch, layer, op_tag)
without using Python object ids, silent fallback seeds, or sticky process-global state.

All callers must scope SR coordinates through ``sr_seed_context(run_seed=..., update=..., microbatch=...)``.
Exiting the context manager always clears/restores the coordinates; invoking any SR seed query
outside an active ``sr_seed_context`` fails closed with ``RuntimeError``.
"""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
import hashlib
import threading

_RUN_SEED: ContextVar[int | None] = ContextVar("mesh_sr_run_seed", default=None)
_UPDATE_INDEX: ContextVar[int | None] = ContextVar("mesh_sr_update", default=None)
_MICROBATCH_INDEX: ContextVar[int | None] = ContextVar("mesh_sr_microbatch", default=None)
_CONTEXT_ACTIVE: ContextVar[bool] = ContextVar("mesh_sr_active", default=False)

# Scoped process-level mirror solely for PyTorch C++ autograd worker threads (which do not
# inherit Python ContextVars from the thread calling .backward()). Only written inside
# sr_seed_context() and unconditionally popped/cleared in its finally block.
# Overlapping scopes across distinct threads are refused loudly so autograd worker threads
# can never observe ambiguous or stale coordinates.
_PROC_LOCK = threading.Lock()
_PROC_OWNER_TID: int | None = None
_PROC_STACK: list[tuple[int, int, int]] = []


def _splitmix64(x: int) -> int:
    x = (x + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    return (x ^ (x >> 31)) & 0xFFFFFFFFFFFFFFFF


def sr_run_seed_from_genesis(run_genesis_id: str) -> int:
    """Derive a deterministic explicit integer SR run seed from run_genesis_id.

    Every node in the same run computes the exact same 31-bit positive integer
    seed solely from the authenticated 32-hex-character run_genesis_id.
    """
    if type(run_genesis_id) is not str or len(run_genesis_id) != 32 or any(
        c not in "0123456789abcdef" for c in run_genesis_id
    ):
        raise ValueError(f"explicit 32-hex run_genesis_id required, got {run_genesis_id!r}")
    digest = hashlib.sha256(b"mesh-sr-run-seed-v1:" + run_genesis_id.encode("ascii")).digest()
    seed = int.from_bytes(digest[:8], "little") & 0x7FFFFFFF
    return seed if seed != 0 else 1


def derive_sr_seed(
    run_seed: int,
    update: int,
    microbatch: int,
    layer: int,
    op_tag: int = 0,
) -> int:
    """Derive a restart-reproducible uint32 seed from (run_seed, update, microbatch, layer, op_tag)."""
    h = _splitmix64(int(run_seed) & 0xFFFFFFFFFFFFFFFF)
    h = _splitmix64(h ^ (int(update) & 0xFFFFFFFFFFFFFFFF))
    h = _splitmix64(h ^ (int(microbatch) & 0xFFFFFFFFFFFFFFFF))
    h = _splitmix64(h ^ (int(layer) & 0xFFFFFFFFFFFFFFFF))
    h = _splitmix64(h ^ (int(op_tag) & 0xFFFFFFFFFFFFFFFF))
    return int((h ^ (h >> 32)) & 0xFFFFFFFF)


def is_sr_context_active() -> bool:
    """Return True if an active scoped ``sr_seed_context`` is currently entered."""
    if _CONTEXT_ACTIVE.get():
        return True
    with _PROC_LOCK:
        return bool(_PROC_STACK)


def clear_sr_context() -> None:
    """Reset SR context to inactive (for test isolation).

    Refuses to clear while any ``sr_seed_context`` scope is live so an active
    owner or autograd worker thread cannot lose its coordinates or ownership lock.
    """
    global _PROC_OWNER_TID
    with _PROC_LOCK:
        if _PROC_STACK or _CONTEXT_ACTIVE.get():
            raise RuntimeError(
                "Cannot clear_sr_context() while an sr_seed_context scope is live"
            )
        _PROC_OWNER_TID = None
    _CONTEXT_ACTIVE.set(False)
    _RUN_SEED.set(None)
    _UPDATE_INDEX.set(None)
    _MICROBATCH_INDEX.set(None)


def get_sr_context() -> tuple[int, int, int]:
    """Return ``(run_seed, update, microbatch)`` for the active ``sr_seed_context``.

    Fails closed (raises ``RuntimeError``) whenever called outside an active
    ``sr_seed_context(...)``; there is no silent fallback seed.
    """
    if _CONTEXT_ACTIVE.get():
        rs, upd, mb = _RUN_SEED.get(), _UPDATE_INDEX.get(), _MICROBATCH_INDEX.get()
        if rs is None or upd is None or mb is None:
            raise RuntimeError("Active sr_seed_context has incomplete coordinates")
        return (int(rs), int(upd), int(mb))
    with _PROC_LOCK:
        top = _PROC_STACK[-1] if _PROC_STACK else None
    if top is not None:
        return top
    raise RuntimeError(
        "Stochastic rounding kernel invoked without active sr_seed_context(run_seed, update, microbatch). "
        "Wrap microbatch execution in mesh.backends.sr_seed.sr_seed_context(...)."
    )


@contextmanager
def sr_seed_context(
    *,
    run_seed: int | None = None,
    update: int | None = None,
    microbatch: int | None = None,
):
    """Scoped stochastic-rounding context restoring/clearing coordinates on exit.

    Outermost entry requires explicit ``run_seed``, ``update``, and ``microbatch``
    (all integers, never bools). Same-thread nested entries may override a subset
    of coordinates. Concurrent overlapping scopes on distinct threads are refused
    loudly with ``RuntimeError`` because PyTorch C++ autograd worker threads read
    the process mirror without thread-local ContextVar inheritance.
    """
    global _PROC_OWNER_TID
    for name, val in (("run_seed", run_seed), ("update", update), ("microbatch", microbatch)):
        if val is not None and (isinstance(val, bool) or not isinstance(val, int)):
            raise TypeError(f"sr_seed_context {name} must be int, got {type(val).__name__}")

    tid = threading.get_ident()
    with _PROC_LOCK:
        if _PROC_OWNER_TID is not None and _PROC_OWNER_TID != tid:
            raise RuntimeError(
                "Overlapping sr_seed_context across distinct threads is unsupported "
                f"(active on thread {_PROC_OWNER_TID}, requested on thread {tid})"
            )
        if _CONTEXT_ACTIVE.get():
            parent_active = True
            cur_r = _RUN_SEED.get()
            cur_u = _UPDATE_INDEX.get()
            cur_m = _MICROBATCH_INDEX.get()
        elif _PROC_STACK:
            parent_active = True
            cur_r, cur_u, cur_m = _PROC_STACK[-1]
        else:
            parent_active = False
            cur_r = cur_u = cur_m = None
        new_r = cur_r if run_seed is None else int(run_seed)
        new_u = cur_u if update is None else int(update)
        new_m = cur_m if microbatch is None else int(microbatch)
        if not parent_active and (new_r is None or new_u is None or new_m is None):
            raise ValueError(
                "Outermost sr_seed_context requires explicit run_seed, update, and microbatch"
            )
        entry = (int(new_r), int(new_u), int(new_m))
        _PROC_OWNER_TID = tid
        _PROC_STACK.append(entry)

    tokens = [
        (_CONTEXT_ACTIVE, _CONTEXT_ACTIVE.set(True)),
        (_RUN_SEED, _RUN_SEED.set(entry[0])),
        (_UPDATE_INDEX, _UPDATE_INDEX.set(entry[1])),
        (_MICROBATCH_INDEX, _MICROBATCH_INDEX.set(entry[2])),
    ]
    try:
        yield entry
    finally:
        with _PROC_LOCK:
            if _PROC_STACK:
                _PROC_STACK.pop()
            if not _PROC_STACK:
                _PROC_OWNER_TID = None
        for var, tok in reversed(tokens):
            var.reset(tok)


def current_sr_seed(layer: int, op_tag: int = 0) -> int:
    """Derive a uint32 seed from the active ``sr_seed_context``.

    Always fails closed (raises ``RuntimeError``) when no ``sr_seed_context`` is active.
    """
    run_seed, update, microbatch = get_sr_context()
    return derive_sr_seed(run_seed, update, microbatch, layer, op_tag)
