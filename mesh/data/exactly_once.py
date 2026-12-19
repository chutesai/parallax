"""Fleet-wide exactly-once data sampling (GLOBAL_FLEET_PLAN.md §4b).

Replaces i.i.d.-with-replacement sampling with a permuted single-visit
stream: the corpus tiles into N non-overlapping ``seq_len``-token samples,
a seeded FORMAT-PRESERVING PERMUTATION defines each epoch's visit order,
and the permuted stream partitions into fixed per-(box, rank) REGIONS of
consecutive windows. Guarantees, in order of importance:

1. NO TOKEN IS EVER SEEN TWICE fleet-wide within an epoch — regions are
   disjoint by construction, on every box, with zero coordination.
2. Every box's read position is a pure function of its own monotone
   ``sample_step`` — resume-exact, membership-blind, no server state.
3. A box that is down simply leaves its region unread (at-most-once with
   bounded loss = its share × its downtime). Redistribution of a dead
   box's share happens at GENERATION boundaries (the roster retiles),
   never mid-generation: any live redistribution scheme lets a box with
   a stale membership view read a region someone else owns — the exact
   double-visit this design exists to forbid.
4. Regions are CONTIGUOUS in permuted order → each box reads
   near-sequential byte ranges → the streaming reader's block cache
   degenerates to readahead.

Epochs are implicit: global position ``p`` maps to epoch ``p // N`` and
permuted index ``perm(epoch_seed, p % N)`` — the stream never ends, each
N-chunk is an exact cover.
"""

from __future__ import annotations

import hashlib

import numpy as np
import torch

__all__ = ["feistel_permutation", "ExactlyOnceSampler"]


def _round_keys(seed: int, rounds: int) -> list[int]:
    keys = []
    state = seed & 0xFFFFFFFFFFFFFFFF
    for r in range(rounds):
        digest = hashlib.sha256(f"eo:{state}:{r}".encode()).digest()
        keys.append(int.from_bytes(digest[:8], "little"))
    return keys


def feistel_permutation(
    index: np.ndarray | int, n: int, seed: int, rounds: int = 4
) -> np.ndarray:
    """Bijective permutation of [0, n) via cycle-walking Feistel.

    Deterministic in (n, seed); vectorized over ``index``. Balanced
    Feistel over the smallest even-bit domain >= n; out-of-range outputs
    re-walk (expected < 4 walks worst-case since domain < 4n).
    """
    if n <= 0:
        raise ValueError("permutation domain must be positive")
    bits = max(2, (int(n) - 1).bit_length())
    if bits % 2:
        bits += 1
    half = bits // 2
    mask = (1 << half) - 1
    keys = _round_keys(int(seed), rounds)
    idx = np.atleast_1d(np.asarray(index, dtype=np.uint64))
    out = idx.copy()
    pending = np.ones(out.shape, dtype=bool)
    # Cycle-walk until every value lands inside [0, n). Termination is
    # guaranteed (inputs are < n; each orbit returns to its in-range
    # start), but orbit tails through the out-of-range region can be
    # long — no small fixed cap (Review data-plane #3: n=4194305 needed
    # more than 64 walks). The bound below is a corruption tripwire,
    # not a budget.
    for _walk in range(1_000_000):
        if not pending.any():
            break
        val = out[pending]
        left = (val >> np.uint64(half)) & np.uint64(mask)
        right = val & np.uint64(mask)
        for key in keys:
            mixed = (
                right * np.uint64(0x9E3779B97F4A7C15)
                + np.uint64(key)
            ) & np.uint64(0xFFFFFFFFFFFFFFFF)
            mixed ^= mixed >> np.uint64(29)
            mixed = (mixed * np.uint64(0xBF58476D1CE4E5B9)) & np.uint64(
                0xFFFFFFFFFFFFFFFF
            )
            mixed ^= mixed >> np.uint64(32)
            left, right = right, left ^ (mixed & np.uint64(mask))
        val = (left << np.uint64(half)) | right
        out[pending] = val
        pending = out >= np.uint64(n)
    if pending.any():
        raise RuntimeError("feistel cycle-walk failed to converge")
    if np.isscalar(index) or np.asarray(index).ndim == 0:
        return int(out[0])
    return out.astype(np.int64)


class ExactlyOnceSampler:
    """Pure mapping from (sample_step, local_rank) to token starts.

    Layout: the permuted stream is cut into WINDOWS of
    ``n_slots × ranks_per_box × calls_per_window × batch_size`` samples.
    Window w, box-slot k, rank r, call c owns permuted positions::

        base = w*W + (k*ranks_per_box + r)*calls_per_window*batch_size
                 + c*batch_size
        positions = base .. base+batch_size-1     (c = sample_step % calls)
        w = sample_step // calls_per_window

    ``box_slot`` is the box's FIXED index in the launch roster — regions
    never move within a generation (see module docstring #3).
    """

    def __init__(
        self,
        *,
        n_tokens: int,
        seq_len: int,
        base_seed: int,
        box_slot: int,
        n_slots: int,
        ranks_per_box: int,
        calls_per_window: int = 1440,
        batch_size: int = 1,
    ) -> None:
        self.n_samples = (int(n_tokens) - 1) // int(seq_len)
        if self.n_samples <= 0:
            raise ValueError("corpus smaller than one sample")
        self.seq_len = int(seq_len)
        self.base_seed = int(base_seed)
        if not 0 <= int(box_slot) < int(n_slots):
            raise ValueError(
                f"box_slot {box_slot} outside roster [0, {n_slots})"
            )
        self.box_slot = int(box_slot)
        self.n_slots = int(n_slots)
        self.ranks_per_box = int(ranks_per_box)
        self.calls_per_window = int(calls_per_window)
        self.batch_size = int(batch_size)
        self.window_samples = (
            self.n_slots
            * self.ranks_per_box
            * self.calls_per_window
            * self.batch_size
        )

    def epoch_of(self, sample_step: int, local_rank: int = 0) -> int:
        pos = self._positions(sample_step, local_rank, 1)[0]
        return int(pos // self.n_samples)

    def _positions(
        self, sample_step: int, local_rank: int, batch_size: int
    ) -> np.ndarray:
        if not 0 <= int(local_rank) < self.ranks_per_box:
            raise ValueError(
                f"local_rank {local_rank} outside box "
                f"[0, {self.ranks_per_box})"
            )
        step = int(sample_step)
        window = step // self.calls_per_window
        call = step % self.calls_per_window
        lane = self.box_slot * self.ranks_per_box + int(local_rank)
        base = (
            window * self.window_samples
            + lane * self.calls_per_window * self.batch_size
            + call * self.batch_size
        )
        return base + np.arange(int(batch_size), dtype=np.int64)

    def sample_indices(
        self, sample_step: int, local_rank: int, batch_size: int
    ) -> np.ndarray:
        """Permuted corpus sample indices for one call (batch)."""
        if int(batch_size) != self.batch_size:
            raise ValueError(
                f"batch_size {batch_size} != partition-configured "
                f"{self.batch_size} (overlapping intervals)"
            )
        positions = self._positions(sample_step, local_rank, batch_size)
        epochs = positions // self.n_samples
        within = positions % self.n_samples
        out = np.empty(len(positions), dtype=np.int64)
        for epoch in np.unique(epochs):
            mask = epochs == epoch
            out[mask] = feistel_permutation(
                within[mask], self.n_samples,
                self.base_seed + int(epoch) * 0x10001,
            )
        return out

    def token_starts(
        self, sample_step: int, local_rank: int, batch_size: int
    ) -> np.ndarray:
        return self.sample_indices(
            sample_step, local_rank, batch_size
        ) * self.seq_len

    # ---- batch materialization -----------------------------------------
    def get_batch(
        self, dataset, sample_step: int, local_rank: int, batch_size: int
    ):
        """(input_ids, targets) int64 tensors read through ``dataset.data``
        — works identically over a local memmap and a RemoteTokenFile."""
        if int(batch_size) != self.batch_size:
            raise ValueError(
                f"batch_size {batch_size} != partition-configured "
                f"{self.batch_size} (overlapping intervals)"
            )
        if getattr(dataset, "_fixed_sample_len", None) is not None:
            raise NotImplementedError(
                "exactly-once sampling does not support fixed_blocks"
            )
        starts = self.token_starts(sample_step, local_rank, batch_size)
        prefetch = getattr(dataset.data, "prefetch_tokens", None)
        if prefetch is not None:
            spans = [(int(s), self.seq_len + 1) for s in starts]
            # Warm this call and the NEXT one (sequential in-region).
            nxt = self.token_starts(
                int(sample_step) + 1, local_rank, batch_size
            )
            spans += [(int(s), self.seq_len + 1) for s in nxt]
            prefetch(spans)
        inputs = np.empty((len(starts), self.seq_len), dtype=np.int64)
        targets = np.empty((len(starts), self.seq_len), dtype=np.int64)
        for i, s in enumerate(starts):
            chunk = dataset.data[int(s): int(s) + self.seq_len + 1]
            chunk = np.asarray(chunk).astype(np.int64)
            inputs[i] = chunk[:-1]
            targets[i] = chunk[1:]
        return torch.from_numpy(inputs), torch.from_numpy(targets)
