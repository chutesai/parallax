"""Bounded pinned-buffer pool for the evidence capture D2H (R37 A2).

Why this exists
---------------
`FederatedReLoRAAsyncBridge.capture_local_heads` gathers every due expert of
one layer with ONE `pack_factor_rows` plus one `index_select` per count
source, and then copied the three results to the host with three `.cpu()`
calls. Each of those is a BLOCKING device-to-host copy out of pageable
memory: the CUDA driver cannot DMA from pageable host memory, so it
serialises the transfer through a staging buffer and the calling thread sits
in `cudaMemcpy` until the whole thing lands. Measured on the owner box that
was `capture_pack_ms` = 321 ms of every step, paid on the poll-lane worker
thread and therefore paid again by the training thread on the capture fence
(`relora_poll_fence_wait_ms` ~445 ms/step).

Into PINNED memory the same three copies are asynchronous: they are enqueued
on the capture side stream, the lane records one event behind them and waits
once, so the three transfers overlap each other and the gathers instead of
being three round trips in series.

Host-memory bound
-----------------
The pool is a fixed set of buffers, allocated lazily and NEVER grown past
the bound:

    bytes = sum over live buffers of slots * width * itemsize

with `slots = min(max_capture_per_poll, most experts registered on one
runtime)` (see `FederatedReLoRAAsyncBridge._capture_pinned_pool`) and one
buffer per `(name, dtype, width)` the capture path asks for, capped at
`max_buffers` (6 by default). A controller-built `capture_local_heads` call
stages ONE runtime's due experts (distinct registered ids, at most the
per-poll budget), so its leases never need more rows than that and the slot
cap never forces a fallback for them; a direct call with duplicate ids or
more ids than the budget may exceed it and takes the fallback below. In production that is three buffers per distinct
packed width: the factor rows (bf16, `rank*(d_in+inter)*2` = 86,016
elements at rank 16, so 256 experts x 168 KiB = 42 MiB), the assignment
counts and the totals (int64, one element each, 2 KiB apiece). Total
~42 MiB of pinned host memory per process, constant for the life of the
run.

Zeta (2026-09-23): the slots used to be `max_capture_per_poll` alone, and
production launches pin that at 100000 (effectively "no per-poll cap"), so
the factor-rows buffer was 100000 x 86016 x 2 B = ~16 GiB of pinned host
memory per rank -- of which at most 256 rows were ever written.

Snapshots are NOT pool-backed
-----------------------------
A captured snapshot is retained until authoritative state for its expert
activates and retires it -- up to ~2,000 pending keys (see
`_capture_headroom`). Handing those out as views of a pool buffer would
either pin the pool for the whole pipeline latency or hand every consumer a
buffer the next poll overwrites. So the pool is strictly a staging area:
`capture_local_heads` waits for the copy event and then copies each row
into the snapshot's own storage before releasing the lease. The pool's
residency is exactly one `capture_local_heads` call.

Exhaustion is never an error: `acquire` returns None (counted in
`stats["fallbacks"]`) and the caller takes the pre-A2 blocking `.cpu()`
path for that tensor.
"""

from __future__ import annotations

import threading

import torch


class PinnedLease:
    """One in-flight staging buffer. Released exactly once, by the caller."""

    __slots__ = ("tensor", "_pool", "_key", "_released")

    def __init__(self, pool: "PinnedCapturePool", key, tensor: torch.Tensor) -> None:
        self._pool = pool
        self._key = key
        self.tensor = tensor
        self._released = False

    def release(self) -> None:
        """Return the buffer to the pool. Only after its DMA has landed."""
        if self._released:
            return
        self._released = True
        self.tensor = None
        self._pool._release(self._key)

    def abandon(self) -> None:
        """Give the buffer up WITHOUT returning it (Review R37 A2 r1 P1).

        Used when the copy into it could not be fenced: the DMA may still
        be writing, so reusing the buffer would tear the next capture's
        evidence. The buffer stays inside the pool's bound and is simply
        never handed out again; its kind falls back to the blocking path
        from here on.
        """
        if self._released:
            return
        self._released = True
        self.tensor = None
        self._pool._quarantine(self._key)


class PinnedCapturePool:
    """Fixed-size pinned staging buffers for the capture path.

    `slots` rows per buffer, at most `max_buffers` buffers, allocated on
    first use and never reallocated. Thread safe: the poll lane owns the
    capture path today, but a synchronous poll (eval / checkpoint drain)
    can reach it from the training thread, and two holders of the same
    buffer would silently tear each other's rows -- so a leased buffer is
    refused rather than shared, and the caller falls back.
    """

    def __init__(
        self,
        *,
        slots: int,
        max_buffers: int = 6,
        pin: bool | None = None,
    ) -> None:
        self._slots = max(0, int(slots))
        self._max_buffers = max(1, int(max_buffers))
        self._pin = torch.cuda.is_available() if pin is None else bool(pin)
        self._buffers: dict[tuple, torch.Tensor] = {}
        self._leased: set[tuple] = set()
        self._lock = threading.Lock()
        self.stats: dict[str, float] = {
            "acquires": 0.0,
            "fallbacks": 0.0,
            "wait_ms": 0.0,
            "bytes": 0.0,
            "buffers": 0.0,
            "quarantined": 0.0,
        }

    # -- introspection ----------------------------------------------------
    @property
    def slots(self) -> int:
        return self._slots

    @property
    def pinned(self) -> bool:
        return self._pin

    @property
    def bytes(self) -> int:
        with self._lock:
            return int(
                sum(
                    buffer.numel() * buffer.element_size()
                    for buffer in self._buffers.values()
                )
            )

    # -- lease ------------------------------------------------------------
    def acquire(self, *, name: str, shape, dtype) -> PinnedLease | None:
        """A staging view of `shape`, or None when the caller must fall back.

        `name` separates buffers that would otherwise collide on
        (dtype, width) -- the assignment counts and their totals are both
        int64 of width 1 and are copied in the SAME call, so they must not
        be handed the same memory.
        """
        shape = tuple(int(dim) for dim in shape)
        if not shape or any(dim < 0 for dim in shape):
            return self._refuse()
        rows = shape[0]
        width = 1
        for dim in shape[1:]:
            width *= dim
        if rows <= 0 or width <= 0 or rows > self._slots:
            return self._refuse()
        key = (str(name), str(dtype), width)
        with self._lock:
            if key in self._leased:
                self.stats["fallbacks"] += 1.0
                return None
            buffer = self._buffers.get(key)
            if buffer is None:
                if len(self._buffers) >= self._max_buffers:
                    self.stats["fallbacks"] += 1.0
                    return None
                try:
                    buffer = torch.empty(
                        (self._slots, width),
                        dtype=dtype,
                        device="cpu",
                        pin_memory=self._pin,
                    )
                except (RuntimeError, torch.cuda.OutOfMemoryError):
                    # Pinned memory is a finite, process-wide resource; a
                    # refusal to allocate is a fallback, never a crash in
                    # the capture path.
                    self.stats["fallbacks"] += 1.0
                    return None
                self._buffers[key] = buffer
                self.stats["buffers"] = float(len(self._buffers))
                self.stats["bytes"] = float(
                    sum(
                        existing.numel() * existing.element_size()
                        for existing in self._buffers.values()
                    )
                )
            self._leased.add(key)
            self.stats["acquires"] += 1.0
        return PinnedLease(self, key, buffer[:rows].view(shape))

    def _refuse(self) -> None:
        with self._lock:
            self.stats["fallbacks"] += 1.0
        return None

    def _release(self, key) -> None:
        with self._lock:
            self._leased.discard(key)

    def _quarantine(self, key) -> None:
        """Retire one buffer permanently (an unfenced copy may still own it).

        The key stays in `_leased`, so `acquire` refuses it forever and the
        caller falls back; the allocation is already inside the pool's
        bound, so nothing grows.
        """
        with self._lock:
            self._leased.add(key)
            self.stats["quarantined"] = self.stats.get("quarantined", 0.0) + 1.0
            count = self.stats["quarantined"]
        if count <= 4.0 or count % 100.0 == 0.0:
            print(
                "[federated-relora] capture staging buffer quarantined "
                f"({key}); its device copy could not be fenced, so the kind "
                f"falls back to the blocking path (total {int(count)})",
                flush=True,
            )

    def note_wait(self, milliseconds: float) -> None:
        with self._lock:
            self.stats["wait_ms"] += float(milliseconds)
