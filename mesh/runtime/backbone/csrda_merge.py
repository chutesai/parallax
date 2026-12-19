"""Streaming relay-side merge for the coupled Sparse-RDA lane.

WSC_CSRDA_MERGE.md §2.2: the csrda cross-box merge decomposes into linear
reductions over per-box dequantized packets plus streaming-reducible scalars.
This module is that reduction — and ONLY that reduction. Every nonlinear step
(consensus norm, amplification, momentum coupling, caps, EF) stays in the one
battle-tested torch implementation on the box; the relay computes
scatter-adds and scalar folds, so there is no second implementation of the
algebra to drift.

**numpy only** — same rule as `aggregate.py`/`csrda_wire.py`.

Memory contract (the property the whole design stands on): `add` folds a
contribution into fixed-size fp32 sums and FORGETS it. Peak transient per
fold is one key's dense reconstruction; steady state is
O(fragment) — independent of how many boxes contribute. `absorb` merges
another relay's partial under the same bound. Nothing here retains per-box
tensors.

Identity discipline: contributions are validated in FULL (decode + hash +
identity checks) before the first array op mutates state — a rejected
contribution must never half-fold. Duplicates are refused on BOTH identity
axes (composer for the server's bookkeeping, box for the merge), and the
round's geometry/semantic/topology hashes are fixed by the first
contribution and enforced on every later one.
"""

from __future__ import annotations

import numpy as np

from mesh.runtime.backbone.aggregate import DuplicateContribution, MergeError
from mesh.runtime.backbone.csrda_wire import (
    LANE_NORMAL,
    Contribution,
    CsrdaWireError,
    MergedResult,
    Partial,
    PartialKey,
    ResultKey,
    ResultTensor,
    decode_contribution,
    decode_partial,
    dequantize_packet,
    encode_partial,
    encode_result,
    packet_norm_sq,
)

_COS_STATS = 6


class _KeyState:
    """Fixed-size running sums for one tensor of the fragment.

    `allocate=False` skips the zero arrays for callers that immediately
    adopt decoded arrays (`from_partial`) -- allocating fragment-sized
    zeros only to drop them was ~5 B/element of avoidable scratch.
    """

    __slots__ = ("numel", "lane", "fresh_sum", "fresh_mask", "debt_sum",
                 "debt_mask")

    def __init__(self, numel: int, lane: int, *, allocate: bool = True) -> None:
        self.numel = int(numel)
        self.lane = int(lane)
        if allocate:
            self.fresh_sum = np.zeros(self.numel, dtype=np.float32)
            self.fresh_mask = np.zeros(self.numel, dtype=bool)
        else:
            self.fresh_sum = np.empty(0, dtype=np.float32)
            self.fresh_mask = np.empty(0, dtype=bool)
        self.debt_sum: np.ndarray | None = None
        self.debt_mask: np.ndarray | None = None

    def ensure_debt(self) -> None:
        if self.debt_sum is None:
            self.debt_sum = np.zeros(self.numel, dtype=np.float32)
            self.debt_mask = np.zeros(self.numel, dtype=bool)


class CsrdaAccumulator:
    """Streaming fold of csrda contributions for one fragment round.

    Server bookkeeping compatibility: exposes `contributors` (composer ids)
    and `weight` like the other accumulators, so `Round`/`_region_complete`
    logic treats it uniformly. Box identity is tracked separately — box
    count is what quorum and the committed contributor set are judged in.
    """

    def __init__(
        self,
        *,
        fragment_id: int,
        boundary_index: int,
        block_size: int,
        geometry_hash: int,
        semantic_hash: int,
        topology_digest: int,
        key_shapes: list,
        allocate: bool = True,
    ) -> None:
        if not key_shapes:
            raise MergeError("csrda round needs at least one key")
        self.fragment_id = int(fragment_id)
        self.boundary_index = int(boundary_index)
        self.block_size = int(block_size)
        self.geometry_hash = int(geometry_hash)
        self.semantic_hash = int(semantic_hash)
        self.topology_digest = int(topology_digest)
        self.keys = [
            _KeyState(numel, lane, allocate=allocate)
            for numel, lane in key_shapes
        ]
        self.numel = sum(state.numel for state in self.keys)
        self._composers: set = set()
        self._boxes: dict = {}      # box_id -> (raw_norm f32, ref_hash u64)
        # Exact (composer, box) pairs seen in DIRECT folds on this relay.
        # The two identity sets alone form a Cartesian product (Review r5:
        # with 107/7 and 108/8 folded, a forged 107-under-8 passes both
        # independent membership checks); the server's pre-decode duplicate
        # shortcut may only fire on an exact stored pair. Deliberately NOT
        # reconstructible from absorbed partials -- the CSRP wire carries
        # the composer and box lists independently sorted, so pairing is
        # unprovable there and those origins conservatively take the fully
        # validated decode path.
        self._pairs: set = set()
        self.n_nz = 0
        self.sum_raw_norms = 0.0    # accumulated in python float (f64)
        self.cos_stats = np.zeros((_COS_STATS, 3), dtype=np.float64)
        self.cos_stats[:, 1] = np.inf
        self.cos_stats[:, 2] = -np.inf

    # ------------------------------------------------------ bookkeeping ----
    @classmethod
    def from_contribution(cls, contrib: Contribution) -> "CsrdaAccumulator":
        return cls(
            fragment_id=contrib.fragment_id,
            boundary_index=contrib.boundary_index,
            block_size=contrib.block_size,
            geometry_hash=contrib.geometry_hash,
            semantic_hash=contrib.semantic_hash,
            topology_digest=contrib.topology_digest,
            key_shapes=[(key.numel, key.lane) for key in contrib.keys],
        )

    @property
    def contributors(self) -> set:
        return set(self._composers)

    @property
    def contributor_boxes(self) -> set:
        return set(self._boxes)

    @property
    def contributor_pairs(self) -> set:
        """Exact (composer, box) pairs from direct folds — the ONLY basis
        on which a pre-decode duplicate ack may fire."""
        return set(self._pairs)

    def same_seq_ref_cohort_ok(self, boxes=None) -> bool:
        """False if two boxes at the same applied_seq disagree on ref_hash.

        That is a proven fork (ae16: seqs all 15, hashes split, client
        latched). Mixed *seqs* are arrival skew and are fine. Commit must
        tombstone a disagreeing same-seq cohort so nobody applies a mixed
        merge.

        ``boxes`` (learner contract, Review final-round #6): when given,
        only that box subset — the EXPECTED/owner cohort — arbitrates.
        A diverged opportunistic learner must never tombstone a healthy
        owner round; it latches ITSELF at its own fetch-side ref verify.
        """
        seen: dict[int, int] = {}
        for _box, rec in self._boxes.items():
            if boxes is not None and int(_box) not in boxes:
                continue
            _norm, ref_h, seq = rec
            seq = int(seq)
            ref_h = int(ref_h)
            prev = seen.get(seq)
            if prev is None:
                seen[seq] = ref_h
            elif prev != ref_h:
                return False
        return True

    @property
    def weight(self) -> float:
        return float(len(self._composers))

    @property
    def n_contrib(self) -> int:
        return len(self._boxes)

    def accumulator_bytes(self) -> int:
        """Resident sum/mask bytes — the Health `csrda_accum_bytes` gauge."""
        total = 0
        for state in self.keys:
            total += state.fresh_sum.nbytes + state.fresh_mask.nbytes
            if state.debt_sum is not None:
                total += state.debt_sum.nbytes + state.debt_mask.nbytes
        return total

    def _check_round_identity(
        self, *, fragment_id, boundary_index, block_size,
        geometry, semantic, topology, what: str,
    ) -> None:
        if (int(fragment_id), int(boundary_index)) != (
            self.fragment_id, self.boundary_index
        ):
            raise MergeError(
                f"{what} addresses fragment {fragment_id} boundary "
                f"{boundary_index}, round is f{self.fragment_id}"
                f"b{self.boundary_index}"
            )
        if int(block_size) != self.block_size:
            raise MergeError(
                f"{what} block_size {block_size} != round {self.block_size}"
            )
        if int(geometry) != self.geometry_hash:
            raise MergeError(f"csrda_geometry_mismatch in {what}")
        if int(semantic) != self.semantic_hash:
            raise MergeError(f"csrda_semantic_mismatch in {what}")
        if int(topology) != self.topology_digest:
            raise MergeError(f"csrda_topology_mismatch in {what}")

    # ------------------------------------------------------------- fold ----
    def add(
        self,
        contrib: Contribution | bytes,
        *,
        composer_id: int,
        node_id: int,
        weight: float = 1.0,
        weight_normal: float | None = None,
    ) -> None:
        """Fold one box's contribution. Validate EVERYTHING, then mutate.

        `weight` (trunk chain, M0 weighted mean): a FOLD weight applied to
        everything that the consumer divides by n_contrib -- sensitive-lane
        sums, debt sums, sum_raw_norms, cosine sums. `weight_normal`
        (default: `weight`) scales the unit direction the consumer divides
        by n_nz. The caller normalizes so the wire's integer counts stay
        exact denominators (trunk_chain.py). At 1.0 (every legacy path)
        the fold is BYTE-IDENTICAL to the unweighted one: the multiply is
        skipped, not applied.
        """
        if isinstance(contrib, (bytes, bytearray, memoryview)):
            try:
                contrib = decode_contribution(bytes(contrib))
            except CsrdaWireError as exc:
                raise MergeError(f"csrda_malformed_contribution: {exc}") from exc
        self._check_round_identity(
            fragment_id=contrib.fragment_id,
            boundary_index=contrib.boundary_index,
            block_size=contrib.block_size,
            geometry=contrib.geometry_hash,
            semantic=contrib.semantic_hash,
            topology=contrib.topology_digest,
            what="contribution",
        )
        if int(node_id) != int(contrib.box_id):
            # Normative triple equality (§4.8): the registered member's node,
            # the gRPC header's node and the blob's box must agree.
            raise MergeError(
                f"csrda_identity_conflict: header node {node_id} != "
                f"blob box {contrib.box_id}"
            )
        if len(contrib.keys) != len(self.keys):
            raise MergeError(
                f"contribution carries {len(contrib.keys)} keys, round has "
                f"{len(self.keys)}"
            )
        for index, (state, key) in enumerate(zip(self.keys, contrib.keys)):
            if key.numel != state.numel or key.lane != state.lane:
                raise MergeError(
                    f"key[{index}] geometry ({key.numel}, lane {key.lane}) "
                    f"!= round ({state.numel}, lane {state.lane})"
                )
        if int(composer_id) in self._composers:
            raise DuplicateContribution(int(composer_id))
        if int(contrib.box_id) in self._boxes:
            raise DuplicateContribution(int(contrib.box_id))
        w_s = float(weight)
        w_n = w_s if weight_normal is None else float(weight_normal)
        if not (w_s > 0.0 and w_n > 0.0) or not (
            np.isfinite(w_s) and np.isfinite(w_n)
        ):
            raise MergeError(f"csrda fold weights must be finite and > 0: {w_s}, {w_n}")
        scale_s = None if w_s == 1.0 else np.float32(w_s)
        scale_n = None if w_n == 1.0 else np.float32(w_n)

        # --- validation is complete; from here on we mutate -----------------
        # q_i: the whole-normal-lane norm of THIS box's unit-domain
        # reconstruction, recomputed from the decoded packets (never trusted
        # from the summary — §2.2). Padding and top-k uniqueness make the
        # selected-values norm equal the scattered-reconstruction norm.
        q_sq = 0.0
        for state, key in zip(self.keys, contrib.keys):
            if state.lane == LANE_NORMAL:
                q_sq += packet_norm_sq(key.fresh)
        q = float(np.sqrt(q_sq))
        inv_q = np.float32(1.0 / q) if q > 0.0 else None

        for state, key in zip(self.keys, contrib.keys):
            flat, mask = dequantize_packet(
                key.fresh, numel=state.numel, n_blocks=key.n_blocks,
                block_size=self.block_size,
            )
            if state.lane == LANE_NORMAL:
                if inv_q is not None:
                    direction = flat * inv_q
                    if scale_n is not None:
                        direction = direction * scale_n
                    state.fresh_sum += direction
                    state.fresh_mask |= mask
            else:
                state.fresh_sum += flat if scale_s is None else flat * scale_s
                state.fresh_mask |= mask
            if key.debt is not None:
                state.ensure_debt()
                debt_flat, debt_mask = dequantize_packet(
                    key.debt, numel=state.numel, n_blocks=key.n_blocks,
                    block_size=self.block_size,
                )
                state.debt_sum += (
                    debt_flat if scale_s is None else debt_flat * scale_s
                )
                state.debt_mask |= debt_mask

        if inv_q is not None:
            self.n_nz += 1
        raw_norm = float(contrib.summary[0])
        self.sum_raw_norms += raw_norm * w_s
        cosines = np.asarray(contrib.summary[2:8], dtype=np.float64)
        self.cos_stats[:, 0] += cosines * w_s if scale_s is not None else cosines
        self.cos_stats[:, 1] = np.minimum(self.cos_stats[:, 1], cosines)
        self.cos_stats[:, 2] = np.maximum(self.cos_stats[:, 2], cosines)
        self._composers.add(int(composer_id))
        self._boxes[int(contrib.box_id)] = (
            raw_norm, int(contrib.ref_hash),
            int(getattr(contrib, "applied_seq", 0)),
        )
        self._pairs.add((int(composer_id), int(contrib.box_id)))

    # ---------------------------------------------------------- partials ----
    def absorb(self, other: "CsrdaAccumulator") -> None:
        """Fold another region's accumulator in. Caller enforces canonical
        order (sorted source_relay, server-side)."""
        self._check_round_identity(
            fragment_id=other.fragment_id,
            boundary_index=other.boundary_index,
            block_size=other.block_size,
            geometry=other.geometry_hash,
            semantic=other.semantic_hash,
            topology=other.topology_digest,
            what="partial",
        )
        if len(other.keys) != len(self.keys):
            raise MergeError("partial key count mismatch")
        composer_overlap = self._composers & other._composers
        box_overlap = set(self._boxes) & set(other._boxes)
        if composer_overlap or box_overlap:
            raise MergeError(
                "partial double-counts contributors: composers "
                f"{sorted(composer_overlap)[:8]} boxes {sorted(box_overlap)[:8]}"
            )
        for index, (state, other_state) in enumerate(
            zip(self.keys, other.keys)
        ):
            if (state.numel, state.lane) != (other_state.numel, other_state.lane):
                raise MergeError(f"partial key[{index}] geometry mismatch")
            state.fresh_sum += other_state.fresh_sum
            state.fresh_mask |= other_state.fresh_mask
            if other_state.debt_sum is not None:
                state.ensure_debt()
                state.debt_sum += other_state.debt_sum
                state.debt_mask |= other_state.debt_mask
        self.n_nz += other.n_nz
        self.sum_raw_norms += other.sum_raw_norms
        self.cos_stats[:, 0] += other.cos_stats[:, 0]
        self.cos_stats[:, 1] = np.minimum(
            self.cos_stats[:, 1], other.cos_stats[:, 1]
        )
        self.cos_stats[:, 2] = np.maximum(
            self.cos_stats[:, 2], other.cos_stats[:, 2]
        )
        self._composers |= other._composers
        self._boxes.update(other._boxes)
        # other._pairs holds only the peer accumulator's DIRECT folds; a
        # rehydrated partial carries none (unprovable pairing on the wire).
        self._pairs |= other._pairs

    def to_partial_bytes(self, *, source_relay: str) -> bytes:
        """Serialize this region's running state as a CSRP.

        Regenerated per ship attempt from the live accumulator — never
        retained across retries (§4 memory discipline)."""
        if not self._boxes:
            raise MergeError("cannot ship an empty csrda partial")
        box_order = sorted(self._boxes)
        composer_order = sorted(self._composers)
        keys = []
        for state in self.keys:
            keys.append(
                PartialKey(
                    numel=state.numel, lane=state.lane,
                    fresh_sum=state.fresh_sum, fresh_mask=state.fresh_mask,
                    debt_sum=state.debt_sum, debt_mask=state.debt_mask,
                )
            )
        return encode_partial(
            Partial(
                fragment_id=self.fragment_id,
                boundary_index=self.boundary_index,
                semantic_hash=self.semantic_hash,
                geometry_hash=self.geometry_hash,
                block_size=self.block_size,
                source_relay=source_relay,
                topology_digest=self.topology_digest,
                content_hash=0,  # filled by encode_partial
                # composer/box lists are independent identity sets; the box
                # scalars (raw norms, ref hashes) ride in box-id order.
                composer_ids=np.asarray(composer_order, dtype=np.uint32),
                box_ids=np.asarray(box_order, dtype=np.uint32),
                raw_norms=np.asarray(
                    [self._boxes[box][0] for box in box_order],
                    dtype=np.float32,
                ),
                ref_hashes=np.asarray(
                    [self._boxes[box][1] for box in box_order],
                    dtype=np.uint64,
                ),
                applied_seqs=np.asarray(
                    [self._boxes[box][2] for box in box_order],
                    dtype=np.uint64,
                ),
                n_nz=self.n_nz,
                sum_raw_norms=self.sum_raw_norms,
                cos_stats=self.cos_stats,
                keys=keys,
            )
        )

    @classmethod
    def from_partial_bytes(cls, raw: bytes) -> "CsrdaAccumulator":
        try:
            partial = decode_partial(raw)
        except CsrdaWireError as exc:
            raise MergeError(f"csrda_malformed_partial: {exc}") from exc
        return cls.from_partial(partial)

    @classmethod
    def from_partial(cls, partial: Partial) -> "CsrdaAccumulator":
        """Rehydrate from an ALREADY-decoded Partial, ADOPTING its arrays.

        `decode_partial` allocates fresh writable copies for every sum/mask,
        so re-copying here only doubled the rehydration transient (~fragment
        RAM) for nothing -- the server decodes each CSRP exactly once and
        hands the Partial over. The caller must drop its Partial reference
        after this call: the accumulator will mutate the adopted arrays in
        place on absorb.
        """
        if partial.composer_ids.size != partial.box_ids.size:
            raise MergeError("partial contributor lists inconsistent")
        out = cls(
            fragment_id=partial.fragment_id,
            boundary_index=partial.boundary_index,
            block_size=partial.block_size,
            geometry_hash=partial.geometry_hash,
            semantic_hash=partial.semantic_hash,
            topology_digest=partial.topology_digest,
            key_shapes=[(key.numel, key.lane) for key in partial.keys],
            allocate=False,  # every array below is adopted
        )
        for state, key in zip(out.keys, partial.keys):
            state.fresh_sum = np.asarray(key.fresh_sum, dtype=np.float32)
            state.fresh_mask = np.asarray(key.fresh_mask, dtype=bool)
            if key.debt_sum is not None:
                state.debt_sum = np.asarray(key.debt_sum, dtype=np.float32)
                state.debt_mask = np.asarray(key.debt_mask, dtype=bool)
        out.n_nz = partial.n_nz
        out.sum_raw_norms = float(partial.sum_raw_norms)
        out.cos_stats = np.array(partial.cos_stats, dtype=np.float64)
        out._composers = {int(c) for c in partial.composer_ids}
        boxes = [int(b) for b in partial.box_ids]
        if len(set(boxes)) != len(boxes):
            raise MergeError("partial repeats a box id")
        _seqs = getattr(partial, "applied_seqs", None)
        out._boxes = {
            box: (
                float(partial.raw_norms[i]),
                int(partial.ref_hashes[i]),
                int(_seqs[i]) if _seqs is not None else 0,
            )
            for i, box in enumerate(boxes)
        }
        return out

    # ------------------------------------------------------------ commit ----
    def to_result_bytes(self, *, result_dtype: int) -> bytes:
        """Encode the committed CSRR. Pure function of accumulator state —
        deterministic, so re-encoding after a crash-recovery yields the
        stored bytes' semantics (the STORED bytes remain the promise)."""
        if not self._boxes:
            raise MergeError("cannot commit an empty csrda round")
        box_order = sorted(self._boxes)
        keys = []
        for state in self.keys:
            debt = None
            if state.debt_sum is not None:
                debt = ResultTensor(values=state.debt_sum,
                                    touched=state.debt_mask)
            keys.append(
                ResultKey(
                    numel=state.numel, lane=state.lane,
                    fresh=ResultTensor(values=state.fresh_sum,
                                       touched=state.fresh_mask),
                    debt=debt,
                )
            )
        cos = np.array(self.cos_stats, dtype=np.float64)
        # min/max stay +/-inf only when nothing folded, which the emptiness
        # guard above excludes.
        return encode_result(
            MergedResult(
                fragment_id=self.fragment_id,
                boundary_index=self.boundary_index,
                semantic_hash=self.semantic_hash,
                geometry_hash=self.geometry_hash,
                topology_digest=self.topology_digest,
                n_contrib=len(box_order),
                n_nz=self.n_nz,
                box_ids=np.asarray(box_order, dtype=np.uint32),
                raw_norms=np.asarray(
                    [self._boxes[box][0] for box in box_order],
                    dtype=np.float32,
                ),
                ref_hashes=np.asarray(
                    [self._boxes[box][1] for box in box_order],
                    dtype=np.uint64,
                ),
                applied_seqs=np.asarray(
                    [self._boxes[box][2] for box in box_order],
                    dtype=np.uint64,
                ),
                sum_raw_norms=self.sum_raw_norms,
                cos_stats=cos,
                block_size=self.block_size,
                result_dtype=int(result_dtype),
                keys=keys,
            )
        )

    def release_arrays(self) -> None:
        """Post-commit memory release (§4): drop the sums/masks, KEEP the
        identity sets (duplicate acks and partial-retry checks still need
        them). The round's terminal flag — not these arrays — is what marks
        it committed."""
        for state in self.keys:
            state.fresh_sum = np.empty(0, dtype=np.float32)
            state.fresh_mask = np.empty(0, dtype=bool)
            state.debt_sum = None
            state.debt_mask = None
