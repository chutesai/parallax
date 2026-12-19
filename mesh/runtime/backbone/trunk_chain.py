"""Relay-side canonical trunk chain with exact-root admission (M0).

NEXT_RUN_CONTRACT_20260904 sections 1 and 10, POSTMORTEM_51f5 sections 7-9,
track A. This replaces the ad-hoc csrda round commit path for the next
generation: ONE canonical chain per fragment on a term-fenced authority,
dense `seq`, every transition an UPDATE or an explicit NOOP, every record
durable BEFORE it is visible, and an admission predicate that refuses --
never merges-and-defers -- anything not pinned to the exact current root.

The DEFINITIONS (GlobalRoot, ChainRecord, OfferBinding, Bounds, admit_offer,
verify_chain) live in mesh.runtime.canonical_root and are imported, never
redefined. The payload codec is the existing csrda wire (CSRC in, CSRR out)
and the fold is CsrdaAccumulator: nothing here re-implements the algebra.

M0 semantics implemented here (the contract every client must assume)
-----------------------------------------------------------------------
* One TrunkChain per run: current GlobalRoot, static roster
  {node_id: Member(incarnation, weight, owner)}, authority term,
  per-fragment ChainRecord history
  in the sqlite store (tables trunk_records / trunk_root). A record is
  appended exactly once (PRIMARY KEY) and committed before the in-memory
  root/head advance, so a reader never observes a record the store could
  lose.
* Offer intake = OfferBinding + CSRC payload bytes. Admission is
  `canonical_root.admit_offer` against the CURRENT root, the chain term, the
  roster, the seen offer ids and the fixed Bounds, with payload_stats
  (rms, max_abs, finite) computed from the DECODED contribution. Refused
  offers are never staged, never folded, never counted; the Admission
  reason is returned to the sender. Every ROSTER member contributes --
  owners AND learners (learner evidence is used): a node outside the
  roster is `not_member`, a member at weight 0 is `zero_weight`, a
  held/behind offer is `wrong_root`. Reasons beyond the
  definitions module's list, all relay-local: `halted` (epoch halted),
  `malformed` (CSRC does not decode / fragment out of range),
  `payload_mismatch` (bytes do not match the binding's digest/length),
  `identity_mismatch` (CSRC box/fragment/geometry differ from the binding
  or from the round's first admitted offer). A second offer from a node
  already in the open round is `duplicate`.
* Rounds. A round for fragment f opens at the current root V with the
  first admitted offer for f and carries a deadline (opened_at +
  round_deadline_s). Every offer is pinned to the FULL root hash, so a
  root transition in ANY fragment invalidates every offer still pinned to
  V. Consequently a close is a ROOT TRANSITION, not a per-fragment event:
  when the earliest open deadline passes, EVERY open round at V closes, in
  fragment order, each as UPDATE (quorum reached: >= min_quorum_owners
  admitted OWNERS; learners never satisfy quorum) or NOOP "abandoned"
  (no quorum). This keeps the
  invariant "every open round is pinned to the current root", so a
  record's base_root_hash is always the root its offers were admitted at
  and no round can outlive its base. Fragments with no open round append
  nothing (their seq does not move). Rounds never close early: a trainer
  submits its F offers sequentially, and an early close of one fragment
  would refuse the rest of that trainer's batch.
* Aggregation is deterministic and WEIGHTED: admitted payloads are folded
  in ascending node_id order into a fresh CsrdaAccumulator (composer_id ==
  node_id) and encoded with `to_result_bytes` -- the same bytes whatever
  the arrival order. Contribution i enters at its member's role weight
  w_i (owners 1.0, learners the configured weight). Because the CSRR wire
  carries integer contributor counts as denominators, the relay folds at
  NORMALIZED fold weights: w^s_i = w_i * N / sum(w) for everything the
  consumer divides by n_contrib (sensitive lanes, debt, raw norms,
  cosines) and w^n_i = w_i * n_nz / sum over non-zero-direction
  contributions of w for the normal-lane unit directions the consumer
  divides by n_nz -- so the consumer's plain division yields exactly
  sum(w_i x_i) / sum(w_i). The record's aggregation carries
  `contributors` (sorted node ids), `weights` (role weights, aligned),
  `roles` ("owner"|"learner"), `fold_weights` and `fold_weights_normal`
  (the normalized values used), so the merge is reproducible from the
  record and the contributions. The AGGREGATE is validated against
  Bounds before anything is
  published (finite, rms, max_abs, cumulative rms over the last
  cumulative_window UPDATE records of that fragment); a violation appends
  NOOP "halt" and sets the durable `halted` flag: the run epoch is over,
  no further round opens and every later offer is refused `halted`. Open
  rounds of other fragments at that root are discarded without a record.
* After every record the root advances via GlobalRoot.advanced() (exactly
  +1 seq for that fragment); the next round for f opens at the new root.
* Every CSRC offer names its target boundary: `boundary_index` MUST equal
  the seq the round will produce (the fragment's current seq + 1 at the
  pinned root); anything else is refused `boundary_mismatch`. The CSRR
  delta therefore carries boundary_index == record seq -- the apply math
  keys on it -- and because NOOP records consume seqs too, a chain with
  abandoned boundaries still has contiguous seqs.
* post_state_digest(fragment_id, delta_bytes, pre_digest, aggregation)
  -> str is pluggable and the relay stays torch-free: it never computes a
  state digest itself. The production callback (track C) is backed by the
  tracker-side dense replica and computes, on a CLONE of the replica's
  fragment state at pre_digest,
      apply_csrda_delta(clone, delta_bytes, config=..., force_fresh_only=
                        aggregation["force_fresh_only"])   # mesh/runtime/trunk_client.py
      fragment_digest_of(clone.tensors())                   # same module
  (reused, never re-derived here). A callback that raises abandons the
  round: NOOP "abandoned" with aggregation["error"], the seq still
  advances, the delta is discarded. `stub_post_state_digest` (tests / a
  relay launched without a holder) hashes pre_digest + delta_digest and
  is NOT a state digest; records made with it carry
  aggregation["post_digest_stub"] = True.
* aggregation["force_fresh_only"] is stamped on every UPDATE (chain-level
  policy, default False) so every consumer applies the record with the
  option the authority used; the tracker callback applies with the same.
* Payload bytes are CID-addressed and land under their CID BEFORE any log
  row names them: the UPDATE delta (store.blobs.put, then the record) and
  any absolute fragment snapshot the canonical-state holder hands the
  relay (`put_blob`, table trunk_blobs). Clients fetch by CID
  (`get_blob` / TrunkFetchBlob serves only CIDs the run's chain names).
* No composed or summed delta payloads exist anywhere on the relay:
  catch-up is absolute snapshot + suffix replay (tracks B/C); the relay
  serves records and CID-addressed blobs, nothing derived.

Aggregate statistics (definition, so bounds can be declared offline): the
mean delta the CSRR represents -- for LANE_NORMAL keys the mean unit
direction (fresh_sum / n_nz) scaled by the mean raw contributor norm
(sum_raw_norms / n_contrib), for LANE_SENSITIVE keys the plain mean
(fresh_sum / n_contrib); rms over the fragment's element count (untouched
positions count as zeros), max_abs over the same, finite over fresh AND
debt tensors. Per-offer stats use the offer's own dequantized fresh delta
the same way. Cumulative rms = SUM of the per-record rms over the window
(triangle-inequality upper bound on the composed delta's rms).

Not in M0 (open): rounds and staged offers do not survive a relay restart
(M3 restart WAL); trunk delta/snapshot retention (M1 certificate GC);
pause NOOPs driven by checkpoint capture; a multi-relay authority (the
chain is ONE static, externally fenced process).
"""

from __future__ import annotations

import json
import logging
import math
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Callable, Mapping

import numpy as np

from mesh.runtime.backbone.aggregate import MergeError
from mesh.runtime.backbone.csrda_merge import CsrdaAccumulator
from mesh.runtime.backbone.csrda_wire import (
    LANE_NORMAL,
    RESULT_F16,
    RESULT_F32,
    RESULT_HQ4,
    RESULT_INT8,
    Contribution,
    CsrdaWireError,
    MergedResult,
    decode_contribution,
    decode_result,
    dequantize_packet,
    packet_norm_sq,
)
from mesh.runtime.backbone.store import BackboneStore, TrunkAppendConflict
from mesh.runtime.canonical_root import (
    GENESIS_PREV,
    NOOP,
    UPDATE,
    Admission,
    Bounds,
    ChainRecord,
    GlobalRoot,
    Member,
    OfferBinding,
    admit_offer,
    blake,
    verify_chain,
)

logger = logging.getLogger(__name__)

RESULT_DTYPE_NAMES = {
    RESULT_F32: "f32", RESULT_F16: "f16", RESULT_INT8: "int8", RESULT_HQ4: "hq4",
}
_RESULT_DTYPE_BY_NAME = {v: k for k, v in RESULT_DTYPE_NAMES.items()}

# Relay-local admission reasons (extensions to canonical_root.Admission's
# list; see the module docstring).
REASON_HALTED = "halted"
REASON_MALFORMED = "malformed"
REASON_PAYLOAD_MISMATCH = "payload_mismatch"
REASON_IDENTITY_MISMATCH = "identity_mismatch"
REASON_BOUNDARY_MISMATCH = "boundary_mismatch"

# NOOP reasons.
NOOP_ABANDONED = "abandoned"
NOOP_HALT = "halt"

# (fragment_id, delta_bytes, pre_digest, aggregation) -> post_digest
PostStateDigest = Callable[[int, bytes, str, Mapping[str, object]], str]


class TrunkChainError(RuntimeError):
    """The chain cannot boot or advance consistently (corrupt store, stale
    authority term, genesis mismatch). Never raised for a refused offer."""


def stub_post_state_digest(
    fragment_id: int, delta_bytes: bytes, pre_digest: str,
    aggregation: Mapping[str, object] | None = None,
) -> str:
    """M0 STUB -- NOT a state digest. Hashes pre_digest + delta digest so a
    chain can be built and verified without a canonical-state holder. A
    relay running this cannot certify fragment STATE; records produced with
    it carry aggregation["post_digest_stub"] = True. Production plugs the
    tracker-side replica callback (apply_csrda_delta + fragment_digest_of
    from mesh/runtime/trunk_client.py, see the module docstring)."""
    return blake(
        b"m0-stub-post-state|" + str(int(fragment_id)).encode() + b"|"
        + str(pre_digest).encode() + b"|" + blake(delta_bytes).encode()
    )


# --------------------------------------------------------------------------
# statistics
# --------------------------------------------------------------------------

def _finite_stats(arrays, *, fixed_order: bool = False) -> dict:
    """rms / max_abs / finite over a sequence of (values, counts_toward_rms).

    `fixed_order` (the trunk home under sealed `outer_arithmetic = 1`): each array's sum of squares is the
    fixed-order double precision sum `merge.f64_dot` (docs/ops/dynamic_fleet/CONTRACTS.md, "Fixed-order
    arithmetic"), the arrays added one after the other in the order given. Default: the BLAS dot product of
    runs made before the key, unchanged."""
    if fixed_order:
        from mesh.runtime.trunk_syncer.merge import f64_dot
    sq = 0.0
    max_abs = 0.0
    count = 0
    finite = True
    for values, in_rms in arrays:
        flat = np.asarray(values, dtype=np.float64).reshape(-1)
        if flat.size == 0:
            continue
        if not np.all(np.isfinite(flat)):
            finite = False
            continue
        max_abs = max(max_abs, float(np.max(np.abs(flat))))
        if in_rms:
            sq += f64_dot(flat, flat) if fixed_order else float(np.dot(flat, flat))
            count += int(flat.size)
    rms = math.sqrt(sq / count) if count else 0.0
    if not math.isfinite(rms):
        finite = False
    return {"rms": rms, "max_abs": max_abs, "finite": finite, "numel": count}


def contribution_stats(contrib: Contribution, *, fixed_order: bool = False) -> dict:
    """payload_stats for admit_offer: the offer's dequantized fresh delta
    (rms over the fragment's numel, zeros for untouched positions; max_abs
    over fresh and debt; finite over both). `fixed_order`: see `_finite_stats`."""
    arrays = []
    normal_sq = 0.0
    for key in contrib.keys:
        for pkt, in_rms in ((key.fresh, True), (key.debt, False)):
            if pkt is None:
                continue
            flat, _mask = dequantize_packet(
                pkt, numel=key.numel, n_blocks=key.n_blocks,
                block_size=contrib.block_size,
            )
            arrays.append((flat, in_rms))
        if int(key.lane) == LANE_NORMAL:
            normal_sq += packet_norm_sq(key.fresh)
    stats = _finite_stats(arrays, fixed_order=fixed_order)
    # Whether this contribution carries a normal-lane direction at all --
    # the SAME test CsrdaAccumulator.add applies (q > 0), so the chain's
    # normal-lane weight normalization matches the wire's n_nz exactly.
    stats["normal_nz"] = bool(normal_sq > 0.0)
    return stats


def aggregate_stats(result: MergedResult) -> dict:
    """Statistics of the mean delta a CSRR represents (module docstring)."""
    n_contrib = max(1, int(result.n_contrib))
    n_nz = max(1, int(result.n_nz))
    mean_raw = float(result.sum_raw_norms) / n_contrib
    arrays = []
    for key in result.keys:
        vals = np.asarray(key.fresh.values, dtype=np.float64)
        if int(key.lane) == LANE_NORMAL:
            delta = vals * (mean_raw / n_nz)
        else:
            delta = vals / n_contrib
        arrays.append((delta, True))
        if key.debt is not None:
            arrays.append((np.asarray(key.debt.values, dtype=np.float64) / n_contrib, False))
    stats = _finite_stats(arrays)
    if not math.isfinite(mean_raw):
        stats["finite"] = False
    stats["n_contrib"] = int(result.n_contrib)
    stats["n_nz"] = int(result.n_nz)
    return stats


def _jf(value: float):
    """JSON-safe float (canonical_json refuses NaN/Infinity)."""
    value = float(value)
    return value if math.isfinite(value) else repr(value)


def _is_finiteness_error(exc: CsrdaWireError) -> bool:
    text = str(exc).lower()
    return "finite" in text or "overflow" in text


# --------------------------------------------------------------------------
# rounds
# --------------------------------------------------------------------------

@dataclass
class _Admitted:
    binding: OfferBinding
    cid: str          # staging blob (store.trunk_staging)
    nbytes: int
    stats: dict
    weight: float     # the member's role weight (Admission.weight)
    owner: bool


@dataclass
class _Round:
    fragment_id: int
    base_root_hash: str
    opened_at: float
    deadline: float
    identity: tuple   # (boundary_index, block_size, geometry, semantic, topology, key_shapes)
    admitted: dict = field(default_factory=dict)   # node_id -> _Admitted


def _round_identity(contrib: Contribution) -> tuple:
    return (
        int(contrib.boundary_index), int(contrib.block_size),
        int(contrib.geometry_hash), int(contrib.semantic_hash),
        int(contrib.topology_digest),
        tuple((int(k.numel), int(k.lane)) for k in contrib.keys),
    )


def roster_from_spec(spec: Mapping) -> dict[int, Member]:
    """Roster from a genesis spec: explicit `roster` {node: {incarnation,
    weight, owner}} or `owners` {node: incarnation} + optional `learners`
    {node: incarnation} at `learner_weight` (default 1.0)."""
    out: dict[int, Member] = {}
    if "roster" in spec:
        for node, entry in dict(spec["roster"]).items():
            entry = dict(entry)
            out[int(node)] = Member(
                incarnation=int(entry["incarnation"]),
                weight=float(entry.get("weight", 1.0)),
                owner=bool(entry.get("owner", False)),
            )
        return out
    for node, inc in dict(spec.get("owners", {})).items():
        out[int(node)] = Member(incarnation=int(inc), weight=1.0, owner=True)
    learner_weight = float(spec.get("learner_weight", 1.0))
    for node, inc in dict(spec.get("learners", {})).items():
        if int(node) in out:
            raise TrunkChainError(f"node {node} is both an owner and a learner")
        out[int(node)] = Member(incarnation=int(inc), weight=learner_weight, owner=False)
    return out


# --------------------------------------------------------------------------
# the chain
# --------------------------------------------------------------------------

class TrunkChain:
    """One run's canonical trunk chain (module docstring for semantics)."""

    def __init__(
        self,
        *,
        store: BackboneStore,
        run_id: str,
        genesis_root: GlobalRoot,
        term: int,
        roster: Mapping[int, Member],
        bounds: Bounds,
        round_deadline_s: float,
        post_state_digest: PostStateDigest | None = None,
        result_dtype: int = RESULT_HQ4,
        force_fresh_only: bool = False,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if store is None:
            raise TrunkChainError("the trunk chain needs a durable store")
        if int(term) < 0:
            raise TrunkChainError("term must be non-negative")
        if int(result_dtype) not in RESULT_DTYPE_NAMES:
            raise TrunkChainError(f"unknown result dtype {result_dtype}")
        self.store = store
        self.run_id = str(run_id)
        self.term = int(term)
        self.roster: dict[int, Member] = {}
        for node, member in dict(roster).items():
            if not isinstance(member, Member):
                member = Member(**dict(member))
            self.roster[int(node)] = member
        if not any(m.owner for m in self.roster.values()):
            logger.warning("trunk chain run=%s: roster has no owners; no round can reach quorum", run_id)
        self.bounds = bounds
        self.round_deadline_s = float(round_deadline_s)
        self.result_dtype = int(result_dtype)
        self.force_fresh_only = bool(force_fresh_only)
        self._clock = clock
        self._post_state_digest = post_state_digest or stub_post_state_digest
        self._stub_digest = post_state_digest is None
        self._lock = threading.RLock()
        self._staging = store.trunk_staging
        self.metrics: dict[str, float] = {}
        self._rounds: dict[int, _Round] = {}
        self._boot(genesis_root)

    # ------------------------------------------------------------- boot ----
    def _boot(self, genesis_root: GlobalRoot) -> None:
        now = time.time()
        stored = self.store.trunk_load_root(self.run_id)
        if stored is None:
            self._root = genesis_root
            self._halted = False
            self.store.trunk_put_root(
                self.run_id, genesis_root.canonical_bytes().decode("utf-8"),
                genesis_root.hash, term=self.term, halted=False, now=now,
            )
        else:
            root = GlobalRoot.from_dict(stored["root"])
            if root.hash != stored["root_hash"]:
                raise TrunkChainError("stored trunk root does not hash to its row")
            if (
                root.run_epoch != genesis_root.run_epoch
                or root.config_digest != genesis_root.config_digest
                or root.roster_epoch != genesis_root.roster_epoch
                or len(root.fragments) != len(genesis_root.fragments)
            ):
                raise TrunkChainError(
                    "stored trunk root belongs to a different run epoch/config/"
                    "roster than the genesis given"
                )
            if int(stored["term"]) > self.term:
                raise TrunkChainError(
                    f"stale authority term {self.term} < stored {stored['term']}"
                )
            self._root = root
            self._halted = bool(stored["halted"])
            if int(stored["term"]) != self.term:
                self.store.trunk_put_root(
                    self.run_id, root.canonical_bytes().decode("utf-8"),
                    root.hash, term=self.term, halted=self._halted, now=now,
                )
        n_frag = len(self._root.fragments)
        self._head_hash: list[str] = [GENESIS_PREV] * n_frag
        self._last: dict[int, ChainRecord] = {}
        window = max(1, int(self.bounds.cumulative_window))
        self._rms_window: list[deque] = [deque(maxlen=window) for _ in range(n_frag)]
        for f in range(n_frag):
            last = self.store.trunk_last_record(self.run_id, f)
            seq = self._root.fragment_seq(f)
            if last is None:
                if seq != 0:
                    raise TrunkChainError(
                        f"fragment {f}: root says seq {seq} but the store holds no record"
                    )
                continue
            rec = ChainRecord.from_dict(last["record"])
            if rec.hash != last["hash"]:
                raise TrunkChainError(f"fragment {f} seq {rec.seq}: record does not hash to its row")
            if rec.seq != seq or rec.post_digest != self._root.fragment_digest(f):
                raise TrunkChainError(
                    f"fragment {f}: root ({seq}, {self._root.fragment_digest(f)}) != "
                    f"last record ({rec.seq}, {rec.post_digest})"
                )
            self._head_hash[f] = rec.hash
            self._last[f] = rec
            for row in self.store.trunk_records_since(
                self.run_id, f, max(0, seq - window), limit=window
            ):
                if row["kind"] == UPDATE:
                    try:
                        self._rms_window[f].append(float(row["record"]["aggregation"]["rms"]))
                    except (KeyError, TypeError, ValueError):
                        pass
        self._seen: set = self.store.trunk_offer_ids(self.run_id)

    @classmethod
    def from_spec(
        cls, store: BackboneStore, spec: Mapping, *, run_id: str | None = None,
        post_state_digest: PostStateDigest | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> "TrunkChain":
        """Build from a genesis spec (the JSON the relay is launched with):
        {run_id, root, term, bounds: {...}, round_deadline_s,
        result_dtype: "hq4"|"f32"|"f16"|"int8", force_fresh_only, and the
        roster as EITHER roster: {node: {incarnation, weight, owner}} OR
        owners: {node: incarnation} + learners: {node: incarnation} +
        learner_weight (default 1.0)}."""
        bounds_d = dict(spec.get("bounds") or {})
        if "bounds_id" not in bounds_d:
            raise TrunkChainError("genesis spec needs bounds.bounds_id")
        for key in ("max_offer_rms", "max_offer_abs", "max_aggregate_rms",
                    "max_aggregate_abs", "max_cumulative_rms"):
            if key in bounds_d and isinstance(bounds_d[key], str):
                bounds_d[key] = float(bounds_d[key])
        dtype = spec.get("result_dtype", "hq4")
        if isinstance(dtype, str):
            dtype = _RESULT_DTYPE_BY_NAME[dtype]
        return cls(
            store=store,
            run_id=str(run_id or spec["run_id"]),
            genesis_root=GlobalRoot.from_dict(spec["root"]),
            term=int(spec["term"]),
            roster=roster_from_spec(spec),
            bounds=Bounds(**bounds_d),
            round_deadline_s=float(spec.get("round_deadline_s", 120.0)),
            post_state_digest=post_state_digest,
            result_dtype=int(dtype),
            force_fresh_only=bool(spec.get("force_fresh_only", False)),
            clock=clock,
        )

    @staticmethod
    def load_genesis_file(path: str) -> dict:
        with open(path, "r", encoding="utf-8") as handle:
            return json.load(handle)

    # -------------------------------------------------------- read API ----
    @property
    def halted(self) -> bool:
        with self._lock:
            return self._halted

    @property
    def fragments(self) -> int:
        return len(self._root.fragments)

    @property
    def owner_incarnations(self) -> dict[int, int]:
        """Owners only (quorum members), {node_id: incarnation}."""
        return {n: int(m.incarnation) for n, m in sorted(self.roster.items()) if m.owner}

    def roster_dict(self) -> dict:
        return {
            str(n): {"incarnation": int(m.incarnation), "weight": float(m.weight), "owner": bool(m.owner)}
            for n, m in sorted(self.roster.items())
        }

    def current_root(self) -> GlobalRoot:
        with self._lock:
            return self._root

    def record(self, fragment_id: int, seq: int) -> ChainRecord | None:
        row = self.store.trunk_record(self.run_id, int(fragment_id), int(seq))
        return ChainRecord.from_dict(row["record"]) if row is not None else None

    def records_since(self, fragment_id: int, since_seq: int, limit: int = 1024) -> list[ChainRecord]:
        """Records with seq > since_seq (catch-up), ascending."""
        rows = self.store.trunk_records_since(
            self.run_id, int(fragment_id), int(since_seq), limit=int(limit)
        )
        return [ChainRecord.from_dict(r["record"]) for r in rows]

    def chain_verify(self, fragment_id: int) -> None:
        """verify_chain over the fragment's whole durable history AND
        check the head matches the current root. Raises ValueError."""
        f = int(fragment_id)
        records: list[ChainRecord] = []
        since = 0
        while True:
            page = self.records_since(f, since, limit=4096)
            if not page:
                break
            records.extend(page)
            since = page[-1].seq
        verify_chain(records)
        with self._lock:
            root = self._root
            head = self._head_hash[f]
        if records:
            if records[0].seq != 1:
                raise ValueError(f"fragment {f}: history starts at seq {records[0].seq}")
            if records[-1].seq != root.fragment_seq(f):
                raise ValueError(f"fragment {f}: head seq {records[-1].seq} != root {root.fragment_seq(f)}")
            if records[-1].post_digest != root.fragment_digest(f):
                raise ValueError(f"fragment {f}: head digest != root digest")
            if records[-1].hash != head:
                raise ValueError(f"fragment {f}: head hash != in-memory head")
        elif root.fragment_seq(f) != 0:
            raise ValueError(f"fragment {f}: root seq {root.fragment_seq(f)} with no records")

    def status(self) -> dict:
        with self._lock:
            return {
                "run_id": self.run_id,
                "root_hash": self._root.hash,
                "term": self.term,
                "halted": self._halted,
                "bounds_id": self.bounds.bounds_id,
                "roster": self.roster_dict(),
                "fragments": [list(x) for x in self._root.fragments],
                "open_rounds": {
                    int(f): {
                        "admitted": sorted(r.admitted),
                        "deadline_in_s": r.deadline - self._clock(),
                    }
                    for f, r in self._rounds.items()
                },
                "metrics": dict(self.metrics),
            }

    # ------------------------------------------------------------- blobs ---
    def put_blob(self, payload: bytes, *, kind: str, label: str = "") -> str:
        """A CID-addressed payload from the canonical-state holder (an
        absolute fragment snapshot). Bytes land under their CID before the
        row that names them. Never a delta and never a composed payload:
        deltas are written by round close only."""
        payload = bytes(payload)
        if not payload:
            raise TrunkChainError("empty trunk blob")
        if not kind or kind == "delta":
            raise TrunkChainError("trunk blobs carry a kind other than 'delta'")
        cid = self.store.trunk_put_blob(
            self.run_id, payload, kind=str(kind), label=str(label or ""), now=time.time(),
        )
        with self._lock:
            self._record("trunk_blobs_put")
        return cid

    def get_blob(self, cid: str) -> bytes | None:
        """Bytes of a CID this run's chain names (an UPDATE's delta_cid or
        a put blob); None for anything else or a missing file."""
        cid = str(cid or "")
        if not cid or not self.store.trunk_names_blob(self.run_id, cid):
            return None
        try:
            return self.store.blobs.get(cid)
        except FileNotFoundError:
            return None

    def blobs(self, kind: str | None = None) -> list[dict]:
        return self.store.trunk_blob_rows(self.run_id, kind)

    # ------------------------------------------------------------ intake ---
    def _record(self, name: str, value: float = 1.0) -> None:
        self.metrics[name] = self.metrics.get(name, 0.0) + float(value)

    def _refuse(self, reason: str) -> Admission:
        with self._lock:
            self._record("trunk_offers_refused")
            self._record(f"trunk_refused:{reason}")
        return Admission(False, reason)

    def _admit_locked(self, binding: OfferBinding, stats: Mapping[str, float]) -> Admission:
        """The admission decision at this instant (lock held)."""
        if self._halted:
            return Admission(False, REASON_HALTED)
        if not 0 <= int(binding.fragment_id) < len(self._root.fragments):
            return Admission(False, REASON_MALFORMED)
        adm = admit_offer(
            binding, current_root=self._root, term=self.term, roster=self.roster,
            seen_offer_ids=self._seen, bounds=self.bounds, payload_stats=stats,
        )
        if not adm.ok:
            return adm
        rnd = self._rounds.get(int(binding.fragment_id))
        if rnd is not None and int(binding.node_id) in rnd.admitted:
            return Admission(False, "duplicate")
        return adm

    def offer(self, binding: OfferBinding, payload: bytes) -> Admission:
        """Admit or refuse one offer. A refused offer has touched nothing."""
        payload = bytes(payload)
        # Phase 1 -- binding-only pre-check (stats stubbed as passing): can
        # only REFUSE; a wrong-root or non-owner offer never pays a decode.
        with self._lock:
            pre = self._admit_locked(binding, {"finite": True, "rms": 0.0, "max_abs": 0.0})
        if not pre.ok:
            return self._refuse(pre.reason)
        # Phase 2 -- payload validation, outside the lock.
        if len(payload) != int(binding.payload_bytes) or blake(payload) != str(binding.payload_digest):
            return self._refuse(REASON_PAYLOAD_MISMATCH)
        try:
            contrib = decode_contribution(payload)
        except CsrdaWireError as exc:
            return self._refuse("nonfinite" if _is_finiteness_error(exc) else REASON_MALFORMED)
        if int(contrib.fragment_id) != int(binding.fragment_id) or int(contrib.box_id) != int(binding.node_id):
            return self._refuse(REASON_IDENTITY_MISMATCH)
        stats = contribution_stats(contrib)
        identity = _round_identity(contrib)
        # Phase 3 -- the decision, with real stats, against the root NOW.
        with self._lock:
            adm = self._admit_locked(binding, stats)
            if not adm.ok:
                return self._refuse(adm.reason)
            f = int(binding.fragment_id)
            # The offer names the boundary it targets; it must be the seq
            # this round will produce (CSRR boundary_index == record seq).
            if int(contrib.boundary_index) != self._root.fragment_seq(f) + 1:
                return self._refuse(REASON_BOUNDARY_MISMATCH)
            rnd = self._rounds.get(f)
            if rnd is not None and rnd.identity != identity:
                return self._refuse(REASON_IDENTITY_MISMATCH)
            if rnd is None:
                now = self._clock()
                rnd = _Round(
                    fragment_id=f, base_root_hash=self._root.hash, opened_at=now,
                    deadline=now + self.round_deadline_s, identity=identity,
                )
                self._rounds[f] = rnd
                self._record("trunk_rounds_opened")
            cid = self._staging.put(payload)
            member = self.roster[int(binding.node_id)]
            rnd.admitted[int(binding.node_id)] = _Admitted(
                binding=binding, cid=cid, nbytes=len(payload), stats=stats,
                weight=float(adm.weight), owner=bool(member.owner),
            )
            self._seen.add(str(binding.offer_id))
            self._record("trunk_offers_admitted")
            return adm

    # ------------------------------------------------------------- close ---
    def next_deadline(self) -> float | None:
        with self._lock:
            if not self._rounds:
                return None
            return min(r.deadline for r in self._rounds.values())

    def close_due_rounds(self, now: float | None = None) -> list[ChainRecord]:
        """Sweeper entry point: if the earliest open deadline has passed,
        close EVERY open round at the current root (module docstring)."""
        with self._lock:
            if not self._rounds:
                return []
            if now is None:
                now = self._clock()
            if min(r.deadline for r in self._rounds.values()) > now:
                return []
            return self._close_all_locked()

    def _close_all_locked(self) -> list[ChainRecord]:
        # Every open round was pinned to the root the batch starts at; each
        # record advances the root, so later rounds in the batch compare
        # against this captured hash, not the moving one.
        batch_root_hash = self._root.hash
        rounds = [self._rounds[f] for f in sorted(self._rounds)]
        self._rounds = {}
        out: list[ChainRecord] = []
        try:
            for rnd in rounds:
                if self._halted:
                    self._discard(rnd)
                    self._record("trunk_rounds_discarded_halted")
                    continue
                out.append(self._close_round_locked(rnd, batch_root_hash))
        finally:
            # A failed append (store error, lost authority) must not leak
            # the staged payloads of the rounds it never reached.
            for rnd in rounds:
                self._discard(rnd)
        return out

    def _discard(self, rnd: _Round) -> None:
        for adm in rnd.admitted.values():
            try:
                self._staging.unlink(adm.cid)
            except OSError:
                pass

    def _close_round_locked(self, rnd: _Round, batch_root_hash: str) -> ChainRecord:
        f = rnd.fragment_id
        root = self._root
        if rnd.base_root_hash != batch_root_hash:
            # Cannot happen while the invariant holds; refuse to fabricate.
            self._discard(rnd)
            raise TrunkChainError(
                f"fragment {f}: open round pinned to {rnd.base_root_hash} but the "
                f"batch root is {batch_root_hash}"
            )
        # pre/seq come from the CURRENT root: fragment f itself has not moved
        # in this batch, so its entry is the one every offer was pinned to.
        pre = root.fragment_digest(f)
        seq = root.fragment_seq(f) + 1
        nodes = sorted(rnd.admitted)
        owners = [n for n in nodes if rnd.admitted[n].owner]
        learners = [n for n in nodes if not rnd.admitted[n].owner]
        common = dict(
            run_epoch=root.run_epoch, fragment_id=f, seq=seq, term=self.term,
            prev_hash=self._head_hash[f], base_root_hash=rnd.base_root_hash,
            pre_digest=pre,
        )
        halted = False
        try:
            if len(owners) < int(self.bounds.min_quorum_owners):
                # Learners never satisfy quorum.
                rec = ChainRecord(
                    kind=NOOP, post_digest=pre, reason=NOOP_ABANDONED,
                    aggregation={
                        "admitted": nodes, "admitted_owners": owners,
                        "admitted_learners": learners,
                        "bounds_id": self.bounds.bounds_id,
                        "min_quorum_owners": int(self.bounds.min_quorum_owners),
                    },
                    **common,
                )
                self._record("trunk_rounds_abandoned")
            else:
                delta, stats, fold = self._aggregate(rnd, nodes, seq)
                violation = self._aggregate_violation(f, stats)
                if violation is not None:
                    halted = True
                    rec = ChainRecord(
                        kind=NOOP, post_digest=pre, reason=NOOP_HALT,
                        aggregation={
                            "violation": violation, "admitted": nodes,
                            "bounds_id": self.bounds.bounds_id,
                            "rms": _jf(stats["rms"]), "max_abs": _jf(stats["max_abs"]),
                            "cumulative_rms": _jf(stats["cumulative_rms"]),
                            "finite": bool(stats["finite"]),
                        },
                        **common,
                    )
                    self._record("trunk_rounds_halted")
                    logger.error(
                        "trunk chain HALT run=%s fragment=%d seq=%d violation=%s stats=%s",
                        self.run_id, f, seq, violation, stats,
                    )
                else:
                    aggregation = {
                        "codec": "csrr:" + RESULT_DTYPE_NAMES[self.result_dtype],
                        "weights": [float(rnd.admitted[n].weight) for n in nodes],
                        "roles": ["owner" if rnd.admitted[n].owner else "learner" for n in nodes],
                        "fold_weights": fold["sensitive"],
                        "fold_weights_normal": fold["normal"],
                        "n_owners": len(owners),
                        "n_learners": len(learners),
                        "min_quorum_owners": int(self.bounds.min_quorum_owners),
                        "force_fresh_only": bool(self.force_fresh_only),
                        "bounds_id": self.bounds.bounds_id,
                        "bounds_hash": self.bounds.hash,
                        "n_contrib": int(stats["n_contrib"]),
                        "n_nz": int(stats["n_nz"]),
                        "rms": _jf(stats["rms"]), "max_abs": _jf(stats["max_abs"]),
                        "cumulative_rms": _jf(stats["cumulative_rms"]),
                        "boundary_index": int(seq),
                        "block_size": int(rnd.identity[1]),
                        "geometry_hash": str(rnd.identity[2]),
                        "semantic_hash": str(rnd.identity[3]),
                        "topology_digest": str(rnd.identity[4]),
                        "delta_bytes": len(delta),
                        "post_digest_stub": bool(self._stub_digest),
                    }
                    # The delta lands under its CID before the record names it.
                    delta_cid = self.store.blobs.put(delta)
                    delta_digest = blake(delta)
                    try:
                        post = str(self._post_state_digest(f, delta, pre, aggregation))
                        if len(post) != len(pre):
                            raise TrunkChainError(f"post digest {post!r} is not a fragment digest")
                    except Exception as exc:  # noqa: BLE001 - never publish without a digest
                        # No post-state digest, no UPDATE: the boundary is
                        # abandoned explicitly (seq advances, delta dropped).
                        logger.error(
                            "trunk chain: post-state digest failed run=%s fragment=%d seq=%d: %r",
                            self.run_id, f, seq, exc,
                        )
                        self._record("trunk_rounds_digest_failed")
                        rec = ChainRecord(
                            kind=NOOP, post_digest=pre, reason=NOOP_ABANDONED,
                            aggregation={
                                "admitted": nodes, "bounds_id": self.bounds.bounds_id,
                                "min_quorum_owners": int(self.bounds.min_quorum_owners),
                                "error": f"post_state_digest:{type(exc).__name__}",
                            },
                            **common,
                        )
                        self.store.blobs.unlink(delta_cid)
                    else:
                        rec = ChainRecord(
                            kind=UPDATE, post_digest=post, delta_cid=delta_cid,
                            delta_digest=delta_digest, contributors=tuple(nodes),
                            offer_ids=tuple(sorted(rnd.admitted[n].binding.offer_id for n in nodes)),
                            aggregation=aggregation,
                            **common,
                        )
                        self._record("trunk_rounds_committed")
        finally:
            self._discard(rnd)
        self._append_locked(rec, halted=halted)
        return rec

    @staticmethod
    def fold_weights(weights: Mapping[int, float], normal_nz: Mapping[int, bool]) -> dict:
        """Normalized fold weights (module docstring): w^s_i = w_i*N/sum(w)
        over all contributors; w^n_i = w_i*n_nz/sum_nz(w) over the
        contributors with a normal-lane direction. Pure, so an offline
        verifier reproduces them from the record's weights + roles."""
        nodes = sorted(weights)
        n = len(nodes)
        total = float(sum(float(weights[k]) for k in nodes))
        nz = [k for k in nodes if bool(normal_nz.get(k, True))]
        total_nz = float(sum(float(weights[k]) for k in nz))
        sens = {k: float(weights[k]) * n / total for k in nodes}
        norm = {
            k: (float(weights[k]) * len(nz) / total_nz if k in nz and total_nz > 0.0 else sens[k])
            for k in nodes
        }
        return {"sensitive": [sens[k] for k in nodes], "normal": [norm[k] for k in nodes]}

    def _aggregate(self, rnd: _Round, nodes: list, seq: int) -> tuple[bytes, dict, dict]:
        boundary, block, geom, sem, topo, key_shapes = rnd.identity
        if int(boundary) != int(seq):
            # Intake pinned every offer to seq; a mismatch here is a bug.
            raise TrunkChainError(f"round boundary {boundary} != record seq {seq}")
        acc = CsrdaAccumulator(
            fragment_id=rnd.fragment_id, boundary_index=boundary, block_size=block,
            geometry_hash=geom, semantic_hash=sem, topology_digest=topo,
            key_shapes=list(key_shapes),
        )
        fold = self.fold_weights(
            {n: rnd.admitted[n].weight for n in nodes},
            {n: bool(rnd.admitted[n].stats.get("normal_nz", True)) for n in nodes},
        )
        expected_nz = sum(1 for n in nodes if rnd.admitted[n].stats.get("normal_nz", True))
        for index, node in enumerate(nodes):  # ascending node id: arrival order never matters
            adm = rnd.admitted[node]
            payload = self._staging.get(adm.cid)
            try:
                acc.add(
                    payload, composer_id=node, node_id=node,
                    weight=fold["sensitive"][index], weight_normal=fold["normal"][index],
                )
            except (MergeError, CsrdaWireError) as exc:
                # Admission validated identity and geometry; a fold failure
                # here is a relay bug, and a bug must never publish.
                raise TrunkChainError(f"fold failed for admitted node {node}: {exc}") from exc
        delta = acc.to_result_bytes(result_dtype=self.result_dtype)
        acc.release_arrays()
        result = decode_result(delta)
        if int(result.boundary_index) != int(seq):
            raise TrunkChainError(f"CSRR boundary {result.boundary_index} != record seq {seq}")
        if int(result.n_nz) != int(expected_nz) or int(result.n_contrib) != len(nodes):
            raise TrunkChainError(
                f"CSRR counts (n_contrib={result.n_contrib}, n_nz={result.n_nz}) != "
                f"admitted ({len(nodes)}, {expected_nz})"
            )
        stats = aggregate_stats(result)
        window = list(self._rms_window[rnd.fragment_id])
        keep = max(0, int(self.bounds.cumulative_window) - 1)
        stats["cumulative_rms"] = float(sum(window[-keep:]) if keep else 0.0) + float(stats["rms"])
        return delta, stats, fold

    def _aggregate_violation(self, fragment_id: int, stats: Mapping) -> str | None:
        if not bool(stats.get("finite", False)):
            return "nonfinite"
        if float(stats["rms"]) > float(self.bounds.max_aggregate_rms):
            return "aggregate_rms_bound"
        if float(stats["max_abs"]) > float(self.bounds.max_aggregate_abs):
            return "aggregate_abs_bound"
        if float(stats["cumulative_rms"]) > float(self.bounds.max_cumulative_rms):
            return "cumulative_rms_bound"
        return None

    def _append_locked(self, rec: ChainRecord, *, halted: bool) -> None:
        """Durable first, visible second."""
        f = rec.fragment_id
        root_after = self._root.advanced(f, seq=rec.seq, digest=rec.post_digest)
        try:
            self.store.trunk_append(
                self.run_id, fragment_id=f, seq=rec.seq, kind=rec.kind,
                record_hash=rec.hash, record_json=rec.canonical_bytes().decode("utf-8"),
                delta_cid=rec.delta_cid,
                root_json=root_after.canonical_bytes().decode("utf-8"),
                root_hash=root_after.hash, term=self.term,
                halted=bool(halted or self._halted), now=time.time(),
            )
        except TrunkAppendConflict:
            # Another append already holds this seq: this process is not the
            # authority it thinks it is. Stop advancing; never publish ours.
            self._halted = True
            raise
        self._root = root_after
        self._head_hash[f] = rec.hash
        self._last[f] = rec
        if rec.kind == UPDATE:
            self._rms_window[f].append(float(rec.aggregation.get("rms", 0.0)))
        if halted:
            self._halted = True
            # No round may open again; anything still open is dropped.
            for rnd in self._rounds.values():
                self._discard(rnd)
            self._rounds = {}

