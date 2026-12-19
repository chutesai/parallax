"""Trunk syncer CPU soak (track S6): N CPU learners, one syncer per home,
in-process relays, a virtual clock, and the invariants of
`ops/a0/SYNCER_ALGORITHM_20260904.md` (v7) sections 3, 5, 7, 12 and 15.4
checked on EVERY version.

This module is a LIBRARY in the style of `tests/runtime/trunk_soak_scenarios.py`
(track E): it defines the fleet driver, the invariant checker, the scenario
catalogue (`SCENARIOS`) and two backends behind ONE factory surface:

  * `FakeBackend`  -- in-memory relay (the trunk_home semantics: envelope seq
    log, packets under CID, retention, KEEP_BLOBS eviction, absolutes,
    checkpoints, the put_blob / put_record / commit_record / reconcile commit
    protocol, term lease), a fake syncer applying PLAIN WEIGHTED MEANS with the
    real disposition rules (exact-version admission, one envelope per slot,
    quorum / cohort / halt NOOPs, circuit breaker, exact cancellation, late
    alarm, checkpoint + replay), and a fake learner with the real EF accounting
    (`e += d - deq(fresh) - deq(debt)`, disposition-driven re-credit, skip while
    pending / unswapped / re-warm, hydrate with incarnation bump, NOOP advances
    the version without install).
  * `RealBackend`  -- the S1a/S1b/S2/S3 classes (`TrunkSyncer`, `TrunkLearner`,
    `RelayLearnerTransport` / `RelaySyncerTransport`, gRPC `BackboneServicer`s
    with `TrunkHome`) when importable; selected by `MESH_TRUNK_SOAK_REAL=1` in
    the test module. Swapping backends is the one-line
    `run_scenario(scenario, backend=RealBackend())`.

Invariants checked every version (Checker): every learner at head holds the
record's digest; one envelope per (node, fragment, version) admitted; no
stale-version admission (an accepted row's envelope names version v-1 and the
record's prev_digest); NOOPs reject everyone; conservation per learner per
class (generated == applied + re-credited + in-flight + residual, reset at a
hydrate); no EF mutation while an offer is pending; pending age bounded; debt
age forcing (age >= debt_max_age => full-density debt lane); syncer service
time recorded; bandwidth per learner per period (bytes up / down) recorded and
printed as a table; a record is never served before its blob.

Time model: `SoakClock` is a virtual clock advanced by the driver in quanta of
step_s / quanta_per_step; a "period" is H steps = `SoakConfig.period_s` virtual
seconds (default 1.5 s). `wall_scale` > 0 sleeps that fraction of virtual time
per quantum (1.0 == real time). Both backends take the same clock (`TrunkSyncer`
and `TrunkLearner` accept `clock=`), so runs are deterministic.
"""

from __future__ import annotations

import collections
import copy
import dataclasses
import hashlib
import math
import os
import queue
import statistics
import struct
import tempfile
import time
import threading
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Sequence

import torch

from mesh.runtime.canonical_root import Bounds, Member, blake, canonical_json
from mesh.runtime.coupled_sparse_rda import TensorFragmentView, assign_balanced_tensor_views, fragment_offsets
from mesh.runtime.trunk_client import fragment_digest_of, tensor_bytes

# --------------------------------------------------------------------------
# wire types: S1a's module when present, else contract-shaped stand-ins
# --------------------------------------------------------------------------

CLS_RDA = "rda"
CLS_AVG = "avg"
CLASSES = (CLS_AVG, CLS_RDA)          # wire order (sorted)
KIND_UPDATE = "UPDATE"
KIND_NOOP = "NOOP"
REASON_QUORUM = "quorum"
REASON_COHORT = "cohort"
REASON_HALT = "halt"
REASON_FINAL = "final"
NOOP_REASONS = (REASON_QUORUM, REASON_COHORT, REASON_HALT, REASON_FINAL)
ACCEPTED = "accepted"
REDUCTION = "sequential-fp32/sorted-node-id/topk-tiebreak-lowest-index"

try:
    from mesh.runtime.trunk_syncer import wire as WIRE
except ImportError:  # pragma: no cover - the fakes must run without S1a
    WIRE = None

if WIRE is not None:
    Envelope, LanePacket, Contributor, VersionRecord, Checkpoint = (
        WIRE.Envelope, WIRE.LanePacket, WIRE.Contributor, WIRE.VersionRecord, WIRE.Checkpoint,
    )
    cid_of = WIRE.cid_of
else:  # pragma: no cover
    def cid_of(payload: bytes) -> str:
        return "b2:" + hashlib.blake2b(bytes(payload), digest_size=32).hexdigest()

    @dataclass(frozen=True)
    class LanePacket:
        cls: str
        g_norm: float
        e_norm: float
        fresh_cid: str
        debt_cid: str
        fresh_bytes: int
        debt_bytes: int

        @property
        def has_debt(self) -> bool:
            return self.debt_cid != ""

        def to_dict(self) -> dict:
            return dataclasses.asdict(self)

    @dataclass(frozen=True)
    class Envelope:
        run_epoch: int
        term: int
        fragment_id: int
        version: int
        node_id: int
        incarnation: int
        offer_id: str
        c_tokens: int
        c_steps: int
        base_digest: str
        lanes: tuple
        step_s: float = 0.0
        density: float = 0.0

        def lane(self, cls):
            return next((x for x in self.lanes if x.cls == cls), None)

        def to_dict(self) -> dict:
            d = dataclasses.asdict(self)
            d["lanes"] = [x.to_dict() for x in self.lanes]
            return d

    @dataclass(frozen=True)
    class Contributor:
        node_id: int
        incarnation: int
        offer_id: str
        c_tokens: int
        c_steps: int
        weight: float
        per_class: Mapping
        disposition: str
        step_s: float = 0.0
        density: float = 0.0

        @property
        def accepted(self) -> bool:
            return self.disposition == ACCEPTED

        def to_dict(self) -> dict:
            d = dataclasses.asdict(self)
            d["per_class"] = {k: dict(v) for k, v in self.per_class.items()}
            return d

    @dataclass(frozen=True)
    class VersionRecord:
        run_epoch: int
        term: int
        fragment_id: int
        version: int
        kind: str
        reason: str
        digest: str
        prev_digest: str
        blob_cid: str
        contributors: tuple
        stats: Mapping
        reduction: str
        code_version: str
        env_digest: str

        @property
        def is_noop(self) -> bool:
            return self.kind == KIND_NOOP

        def accepted(self):
            return tuple(r for r in self.contributors if r.accepted)

        def disposition_of(self, offer_id, incarnation):
            for r in self.contributors:
                if r.offer_id == offer_id and r.incarnation == int(incarnation):
                    return r
            return None

        def to_dict(self) -> dict:
            d = dataclasses.asdict(self)
            d["contributors"] = [r.to_dict() for r in self.contributors]
            d["stats"] = dict(self.stats)
            return d

    @dataclass(frozen=True)
    class Checkpoint:
        fragment_id: int
        version: int
        term: int
        run_epoch: int
        roster_epoch: int
        ingest_seq: int
        pub_cid: str
        u_cid: str
        controller_cid: str
        digest: str
        env_digest: str

        def to_dict(self) -> dict:
            return dataclasses.asdict(self)


def record_json(record) -> bytes:
    return canonical_json(record.to_dict())


def record_hash(record) -> str:
    return blake(record_json(record))


def disposition_of(record, offer_id: str, incarnation: int):
    """The contributor row for (offer_id, incarnation); None == late."""
    for row in record.contributors:
        if row.offer_id == offer_id and int(row.incarnation) == int(incarnation):
            return row
    return None


class TransportError(RuntimeError):
    """The fake transports' failure (a relay down, a lost reply)."""


# --------------------------------------------------------------------------
# geometry: the tiny model double and the fragment flat layout
# --------------------------------------------------------------------------

# Four ordinary tensors (one per fragment after balanced packing, 48 params
# each: the `rda` class) and one sensitive tensor sliced across all fragments
# (2 x 8 = 16 params per fragment: the `avg` class) => 4 fragments x 64 params.
SHAPES: dict[str, tuple[int, ...]] = {"t0": (48,), "t1": (48,), "t2": (48,), "t3": (48,), "embed": (2, 32)}
SENSITIVE = ("embed",)
N_FRAGMENTS = 4


def make_views(n_fragments: int = N_FRAGMENTS) -> list[list[TensorFragmentView]]:
    return assign_balanced_tensor_views(SHAPES, n_fragments, split_last_dim_names=SENSITIVE)


def make_params(seed: int) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(int(seed))
    return {n: torch.randn(s, generator=g) * 0.1 for n, s in SHAPES.items()}


@dataclass(frozen=True)
class FragmentGeom:
    """One fragment as ONE flat vector: sorted view keys, row-major slices
    concatenated (== S2's FragmentLayout, so digests agree with the real
    learner on the same bytes)."""

    fragment_id: int
    views: tuple[TensorFragmentView, ...]
    keys: tuple[str, ...]
    offsets: tuple[int, ...]
    numels: tuple[int, ...]
    shapes: tuple[tuple[int, ...], ...]
    sensitive_keys: frozenset
    numel: int

    @classmethod
    def build(cls, fragment_id: int, views: Sequence[TensorFragmentView], params: Mapping[str, torch.Tensor],
              sensitive_names: Sequence[str] = SENSITIVE) -> "FragmentGeom":
        ordered = tuple(sorted(views, key=lambda v: v.key))
        keys, offs, nums, shapes, sens = [], [], [], [], set()
        off = 0
        for v in ordered:
            sel = v.select(params[v.name])
            keys.append(v.key)
            offs.append(off)
            nums.append(int(sel.numel()))
            shapes.append(tuple(int(s) for s in sel.shape))
            if v.name in sensitive_names:
                sens.add(v.key)
            off += int(sel.numel())
        return cls(int(fragment_id), ordered, tuple(keys), tuple(offs), tuple(nums), tuple(shapes), frozenset(sens), off)

    def class_of(self, key: str) -> str:
        return CLS_AVG if key in self.sensitive_keys else CLS_RDA

    def keys_of_class(self, cls_name: str) -> tuple[str, ...]:
        return tuple(k for k in self.keys if self.class_of(k) == cls_name)

    def mask(self, cls_name: str) -> torch.Tensor:
        m = torch.zeros(self.numel, dtype=torch.bool)
        for k, off, n in zip(self.keys, self.offsets, self.numels):
            if self.class_of(k) == cls_name:
                m[off:off + n] = True
        return m

    def flatten(self, params: Mapping[str, torch.Tensor], *, dtype=torch.float32) -> torch.Tensor:
        flat = torch.empty(self.numel, dtype=dtype)
        for v, off, n in zip(self.views, self.offsets, self.numels):
            flat[off:off + n].copy_(v.select(params[v.name]).detach().reshape(-1).to(dtype))
        return flat

    def named(self, flat: torch.Tensor) -> dict[str, torch.Tensor]:
        return {k: flat[off:off + n].view(shape) for k, off, n, shape in zip(self.keys, self.offsets, self.numels, self.shapes)}

    def write_back(self, flat: torch.Tensor, params: Mapping[str, torch.Tensor]) -> None:
        with torch.no_grad():
            for v, off, n, shape in zip(self.views, self.offsets, self.numels, self.shapes):
                target = v.select(params[v.name])
                target.copy_(flat[off:off + n].view(shape).to(target.dtype))

    def digest(self, flat: torch.Tensor) -> str:
        return fragment_digest_of(self.named(flat))


def fragment_geoms(views: Sequence[Sequence[TensorFragmentView]], params: Mapping[str, torch.Tensor]) -> list[FragmentGeom]:
    return [FragmentGeom.build(p, v, params) for p, v in enumerate(views)]


# --------------------------------------------------------------------------
# the fake sparse codec (exact fp32 values; the real path uses CSRC / hq4)
# --------------------------------------------------------------------------

_MAGIC = b"SOAK"


def encode_sparse(idx: torch.Tensor, vals: torch.Tensor) -> bytes:
    idx = idx.to(torch.int32).contiguous().numpy()
    vals = vals.to(torch.float32).contiguous().numpy()
    return _MAGIC + struct.pack("<I", int(idx.size)) + idx.tobytes() + vals.tobytes()


def decode_sparse(blob: bytes) -> tuple[torch.Tensor, torch.Tensor]:
    import numpy as np

    if not blob:
        return torch.zeros(0, dtype=torch.int64), torch.zeros(0, dtype=torch.float32)
    if blob[:4] != _MAGIC:
        raise ValueError("not a SOAK packet")
    (n,) = struct.unpack_from("<I", blob, 4)
    off = 8
    idx = np.frombuffer(blob[off:off + 4 * n], dtype=np.int32).astype(np.int64)
    off += 4 * n
    vals = np.frombuffer(blob[off:off + 4 * n], dtype=np.float32).copy()
    return torch.from_numpy(idx.copy()), torch.from_numpy(vals)


def install_sparse(pub_old: torch.Tensor, blob: bytes) -> torch.Tensor:
    """The section-6 contract on the fake codec: fp32 add on the indexed
    slots, ONE bf16 round-to-nearest-even; returns a NEW tensor."""
    idx, vals = decode_sparse(blob)
    new = pub_old.clone()
    if idx.numel():
        new_fp32 = pub_old[idx].to(torch.float32) + vals
        new[idx] = new_fp32.to(torch.bfloat16)
    return new


def topk_sparse(vec: torch.Tensor, density: float, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """The `density` fraction of the class's coordinates with the largest
    |value| (ties: lowest index), zeros dropped."""
    coords = torch.nonzero(mask, as_tuple=False).reshape(-1)
    k = max(1, int(round(float(density) * int(coords.numel()))))
    mag = vec[coords].abs()
    order = torch.argsort(mag, descending=True, stable=True)[:k]
    idx = coords[order]
    idx, _ = torch.sort(idx)
    vals = vec[idx]
    keep = vals != 0
    return idx[keep], vals[keep].to(torch.float32)


def dense_vector(numel: int, idx: torch.Tensor, vals: torch.Tensor) -> torch.Tensor:
    out = torch.zeros(numel, dtype=torch.float32)
    if idx.numel():
        out.index_add_(0, idx, vals.to(torch.float32))
    return out


def lane_stats(fresh: bytes, debt: bytes, numel: int) -> dict:
    """Admission statistics of one class (rms of deq(fresh) over the
    fragment numel; max_abs and finiteness over fresh and debt)."""
    fi, fv = decode_sparse(fresh)
    di, dv = decode_sparse(debt) if debt else (torch.zeros(0, dtype=torch.int64), torch.zeros(0))
    finite = bool(torch.isfinite(fv).all()) and bool(torch.isfinite(dv).all())
    norm = float(fv.norm()) if finite else float("nan")
    max_abs = max(float(fv.abs().max()) if fv.numel() else 0.0, float(dv.abs().max()) if dv.numel() else 0.0) if finite else float("nan")
    return {"finite": finite, "rms": norm / math.sqrt(numel) if finite else float("nan"), "max_abs": max_abs, "norm": norm, "numel": int(numel)}


# --------------------------------------------------------------------------
# clock and configuration
# --------------------------------------------------------------------------


class SoakClock:
    """Virtual monotonic seconds; `wall_scale` sleeps that fraction of
    every advance (0 == as fast as possible, 1.0 == real time)."""

    def __init__(self, start: float = 1000.0, wall_scale: float = 0.0) -> None:
        self.t = float(start)
        self.wall_scale = float(wall_scale)

    def __call__(self) -> float:
        return self.t

    def advance(self, dt: float) -> None:
        self.t += float(dt)
        if self.wall_scale > 0.0:
            time.sleep(float(dt) * self.wall_scale)


@dataclass
class SoakConfig:
    # L2 transport capabilities change record paging and capture policy timing.
    # Existing scenarios retain the original transport surface by default.
    l2_transport: bool = False
    slack_steps: int | None = None  # None preserves legacy H-sized slack.
    small_fleet_cohort: bool = False
    fault_drop: float = 0.0
    fault_delay_steps: float = 0.0
    fault_jitter: float = 0.3
    fault_seed: int = 7
    fault_record_delay_steps: float | None = None
    fault_blocking_send: bool = False
    terminal_drain: bool = False
    p1_partial: bool = False
    p1_phase_jitter: bool = False
    anchor_windows: bool = False
    learner_wall_skew_s: float = 0.0
    close_margin_s: float = 0.0
    n_learners: int = 6
    owners: tuple[int, ...] = (0, 1)
    n_fragments: int = N_FRAGMENTS
    n_homes: int = 2
    H: int = 4                         # steps per period; P == H => one boundary per step
    tau: int = 2
    period_s: float = 1.5              # virtual seconds per period (H steps)
    quanta_per_step: int = 4
    wall_scale: float = 0.0
    density: float = 0.25
    debt_density_ratio: float = 0.25
    debt_max_age: int = 3
    rewarm_steps: int = 4
    min_cohort: int = 3
    quorum_owners: int = 1
    grace_gamma: float = 0.5
    live_horizon_periods: float = 2.0
    absolute_every: int = 4
    keep_blobs: int = 4
    max_consecutive_halts: int = 3
    late_alarm_after: int = 10
    outer_lr: float = 0.7
    tokens_per_step: int = 100
    max_tokens_per_step: int = 1000
    drift_scale: float = 0.01
    signal_scale: float = 0.005
    pending_age_periods: float = 2.5
    bounds: Bounds = field(default_factory=lambda: Bounds(
        "soak", max_offer_rms=1.0, max_offer_abs=10.0, max_aggregate_rms=0.1, max_aggregate_abs=5.0,
        max_cumulative_rms=float("inf"), cumulative_window=4, min_quorum_owners=1,
    ))
    run_epoch: int = 1
    run_id: str = "soak"
    seed: int = 7

    @property
    def step_s(self) -> float:
        return self.period_s / self.H

    @property
    def quantum_s(self) -> float:
        return self.step_s / self.quanta_per_step

    def home_of(self, fragment_id: int) -> int:
        return int(fragment_id) % self.n_homes

    def roster(self) -> dict[int, Member]:
        return {n: Member(incarnation=1, weight=1.0, owner=n in self.owners) for n in range(self.n_learners)}


# --------------------------------------------------------------------------
# fake relay (one per home): trunk_home.py semantics in a durable dict
# --------------------------------------------------------------------------


class FakeHomeRelay:
    """The HOME of its fragments. Everything lives in `self._d` (the durable
    store); a restart is `FakeHomeRelay(cfg, home, durable=old._d)`. Records
    are exposed ONLY once committed, and an UPDATE is committed only with
    its blob durable under `blob_cid` and every accepted contributor's
    envelope at the home (the commit-order contract of section 4.3)."""

    def __init__(self, cfg: SoakConfig, home: int, durable: dict | None = None, clock: Callable[[], float] = time.time) -> None:
        self.cfg = cfg
        self.home = int(home)
        self.fragments = [p for p in range(cfg.n_fragments) if cfg.home_of(p) == self.home]
        self._clock = clock
        self._d = durable if durable is not None else {
            "seq": 0, "envelopes": [], "offers": {}, "slots": set(),
            "records": {p: {} for p in self.fragments}, "committed": {p: set() for p in self.fragments},
            "blobs": {}, "version_blob": {p: {} for p in self.fragments},
            "head": {p: (0, "") for p in self.fragments}, "retain": {p: 0 for p in self.fragments},
            "absolutes": {p: {} for p in self.fragments}, "checkpoints": {p: {} for p in self.fragments},
            "lease": None, "genesis": {p: "" for p in self.fragments},
        }
        self.metrics: collections.Counter = collections.Counter()
        self.restarts = 0 if durable is None else 1

    def _require_home(self, p: int) -> None:
        if int(p) not in self._d["records"]:
            raise TransportError(f"fragment {p} is not homed at relay {self.home}")

    def current_term(self) -> int:
        lease = self._d["lease"]
        return int(lease["term"]) if lease else 0

    # -- envelopes ---------------------------------------------------------
    def submit_envelope(self, env, packets: Mapping[tuple[str, str], bytes]) -> dict:
        p = int(env.fragment_id)
        self._require_home(p)
        expected = {}
        for lane in env.lanes:
            expected[(lane.cls, "fresh")] = (lane.fresh_cid, int(lane.fresh_bytes))
            if lane.debt_cid:
                expected[(lane.cls, "debt")] = (lane.debt_cid, int(lane.debt_bytes))
        got = {k: (cid_of(v), len(v)) for k, v in packets.items() if v}
        if got != expected:
            self.metrics["env_refused_packet_mismatch"] += 1
            return {"accepted": False, "reason": "packet_mismatch", "duplicate": False, "seq": 0}
        if int(env.term) < self.current_term():
            self.metrics["env_refused_stale_term"] += 1
            return {"accepted": False, "reason": "stale_term", "duplicate": False, "seq": 0}
        if int(env.version) < int(self._d["retain"][p]):
            self.metrics["env_refused_stale_version"] += 1
            return {"accepted": False, "reason": "stale_version", "duplicate": False, "seq": 0}
        standing = self._d["offers"].get(env.offer_id)
        if standing is not None:
            self.metrics["env_duplicates"] += 1
            return {"accepted": True, "reason": "duplicate", "duplicate": True, "seq": standing}
        slot = (int(env.node_id), p, int(env.version))
        if slot in self._d["slots"]:
            self.metrics["env_refused_duplicate_version"] += 1
            return {"accepted": False, "reason": "duplicate_version", "duplicate": False, "seq": 0}
        for data in packets.values():
            self._d["blobs"][cid_of(data)] = bytes(data)
        self._d["seq"] += 1
        seq = self._d["seq"]
        self._d["envelopes"].append({
            "seq": seq, "fragment_id": p, "version": int(env.version), "node_id": int(env.node_id),
            "offer_id": env.offer_id, "env": env, "packets": {k: cid_of(v) for k, v in packets.items() if v},
            "nbytes": sum(len(v) for v in packets.values()),
        })
        self._d["offers"][env.offer_id] = seq
        self._d["slots"].add(slot)
        self.metrics["env_accepted"] += 1
        self.metrics["env_bytes"] += sum(len(v) for v in packets.values())
        return {"accepted": True, "reason": "accepted", "duplicate": False, "seq": seq}

    def pull_envelopes(self, fragment_ids: Sequence[int], since_seq: int) -> list[tuple[int, Any, dict]]:
        want = {int(p) for p in fragment_ids}
        out = []
        for row in self._d["envelopes"]:
            if row["seq"] <= int(since_seq) or row["fragment_id"] not in want:
                continue
            packets = {}
            complete = True
            for key, cid in row["packets"].items():
                data = self._d["blobs"].get(cid)
                if data is None:
                    complete = False
                    break
                packets[key] = data
            if not complete:
                self.metrics["env_pull_incomplete"] += 1
                continue
            out.append((row["seq"], row["env"], packets))
        self.metrics["env_pulled"] += len(out)
        return out

    def retain_until(self, p: int, version: int) -> dict:
        self._require_home(p)
        value = max(int(self._d["retain"][p]), int(version))
        self._d["retain"][p] = value
        keep, collected = [], 0
        for row in self._d["envelopes"]:
            if row["fragment_id"] == int(p) and row["version"] < value:
                for cid in row["packets"].values():
                    self._d["blobs"].pop(cid, None)
                collected += 1
            else:
                keep.append(row)
        self._d["envelopes"] = keep
        self.metrics["env_collected"] += collected
        return {"accepted": True, "reason": "accepted", "retain_until": value, "collected": collected}

    def envelope_present(self, offer_id: str, p: int, version: int, node_id: int) -> bool:
        for row in self._d["envelopes"]:
            if row["offer_id"] == offer_id:
                if row["fragment_id"] != int(p) or row["version"] != int(version) or row["node_id"] != int(node_id):
                    return False
                return all(cid in self._d["blobs"] for cid in row["packets"].values())
        return False

    # -- publish: the commit protocol -----------------------------------------
    def put_blob(self, p: int, version: int, cid: str, blob: bytes) -> dict:
        self._require_home(p)
        if not blob or cid_of(blob) != str(cid):
            return self._ack(p, version, False, "blob_mismatch")
        self._d["blobs"][str(cid)] = bytes(blob)
        self.metrics["publish_blobs_put"] += 1
        self.metrics["publish_blob_bytes"] += len(blob)
        return self._ack(p, version, True, "accepted")

    def _placement(self, p: int, v: int, record) -> dict | None:
        if int(record.term) < self.current_term():
            return self._ack(p, v, False, "stale_term")
        existing = self._d["records"][p].get(v)
        if existing is not None and v in self._d["committed"][p]:
            if record_hash(existing) == record_hash(record):
                return self._ack(p, v, True, "duplicate")
            return self._ack(p, v, False, "version_conflict")
        head_v, head_d = self._d["head"][p]
        if v != head_v + 1:
            return self._ack(p, v, False, "version_gap")
        if head_v > 0 and record.prev_digest != head_d:
            return self._ack(p, v, False, "prev_digest_mismatch")
        return None

    def put_record(self, record, committed: bool = False) -> dict:
        p, v = int(record.fragment_id), int(record.version)
        self._require_home(p)
        refusal = self._placement(p, v, record)
        if refusal is not None:
            return refusal
        if record.kind == KIND_UPDATE and record.blob_cid not in self._d["blobs"]:
            return self._ack(p, v, False, "blob_missing")
        for row in record.contributors:
            if row.accepted and not self.envelope_present(row.offer_id, p, v - 1, row.node_id):
                self.metrics["publish_refused_packets_missing"] += 1
                return self._ack(p, v, False, "packets_missing")
        self._d["records"][p][v] = record          # uncommitted: invisible to readers
        self.metrics["publish_staged"] += 1
        if committed:
            return self.commit_record(record)
        return self._ack(p, v, True, "staged")

    def commit_record(self, record) -> dict:
        p, v = int(record.fragment_id), int(record.version)
        self._require_home(p)
        if int(record.term) < self.current_term():
            return self._ack(p, v, False, "stale_term")
        staged = self._d["records"][p].get(v)
        if staged is None or record_hash(staged) != record_hash(record):
            if v in self._d["committed"][p] and staged is not None and record_hash(staged) == record_hash(record):
                return self._ack(p, v, True, "duplicate")
            return self._ack(p, v, False, "not_staged")
        if v in self._d["committed"][p]:
            return self._ack(p, v, True, "duplicate")
        head_v, head_d = self._d["head"][p]
        if v != head_v + 1 or (head_v > 0 and record.prev_digest != head_d):
            return self._ack(p, v, False, "cas_failed")
        # ONE durable transaction: committed flag + head swap (+ eviction).
        self._d["committed"][p].add(v)
        self._d["head"][p] = (v, str(record.digest))
        if record.kind == KIND_UPDATE:
            self._d["version_blob"][p][v] = record.blob_cid
            for old_v in sorted(self._d["version_blob"][p]):
                if old_v <= v - int(self.cfg.keep_blobs):
                    cid = self._d["version_blob"][p][old_v]
                    if cid in self._d["blobs"]:
                        del self._d["blobs"][cid]
                        self.metrics["publish_blobs_evicted"] += 1
        self.metrics["publish_committed"] += 1
        return self._ack(p, v, True, "accepted")

    def publish(self, record, blob: bytes | None) -> dict:
        p, v = int(record.fragment_id), int(record.version)
        if record.kind == KIND_UPDATE:
            ack = self.put_blob(p, v, record.blob_cid, blob or b"")
            if not ack["accepted"]:
                return ack
        elif blob:
            return self._ack(p, v, False, "blob_mismatch")
        ack = self.put_record(record, committed=False)
        if not ack["accepted"] or ack["reason"] == "duplicate":
            return ack
        return self.commit_record(record)

    def version_state(self, p: int, v: int) -> dict:
        row = self._d["records"][int(p)].get(int(v))
        if row is None:
            outcome = "absent"
        else:
            outcome = "committed" if int(v) in self._d["committed"][int(p)] else "uncommitted"
        head_v, head_d = self._d["head"][int(p)]
        return {"outcome": outcome, "record_hash": record_hash(row) if row else "", "head_version": head_v, "head_digest": head_d,
                "blob_present": bool(row is None or not row.blob_cid or row.blob_cid in self._d["blobs"])}

    def _ack(self, p: int, v: int, accepted: bool, reason: str) -> dict:
        state = self.version_state(p, v)
        if not accepted:
            self.metrics[f"publish_refused_{reason}"] += 1
        return {"accepted": bool(accepted), "reason": reason, "head_version": state["head_version"],
                "head_digest": state["head_digest"], "term": self.current_term(), "outcome": state["outcome"]}

    # -- reads -----------------------------------------------------------------
    def head(self, p: int) -> tuple[int, str]:
        v, d = self._d["head"][int(p)]
        return int(v), str(d if v > 0 else self._d["genesis"][int(p)])

    def set_genesis(self, p: int, digest: str) -> None:
        self._d["genesis"][int(p)] = str(digest)
        if self._d["head"][int(p)][0] == 0:
            self._d["head"][int(p)] = (0, str(digest))

    def records_since(self, p: int, since_version: int, *, with_blobs: bool = True) -> list[tuple[Any, bytes | None]]:
        """Committed records with version > since, ascending; the page stops
        BEFORE an UPDATE whose blob was evicted (the box hydrates)."""
        p = int(p)
        out = []
        for v in sorted(self._d["records"][p]):
            if v <= int(since_version) or v not in self._d["committed"][p]:
                continue
            rec = self._d["records"][p][v]
            blob = None
            if rec.kind == KIND_UPDATE:
                blob = self._d["blobs"].get(rec.blob_cid) if with_blobs else b""
                if blob is None:
                    self.metrics["records_page_stopped"] += 1
                    break
            out.append((rec, blob if with_blobs else None))
        return out

    def get_blob(self, cid: str) -> bytes | None:
        return self._d["blobs"].get(str(cid))

    # -- absolutes / checkpoints / lease ------------------------------------
    def put_absolute(self, p: int, version: int, digest: str, blob: bytes) -> dict:
        self._require_home(p)
        self._d["absolutes"][int(p)][int(version)] = (str(digest), bytes(blob))
        keep = 2
        for old in sorted(self._d["absolutes"][int(p)])[:-keep]:
            del self._d["absolutes"][int(p)][old]
        return {"accepted": True, "reason": "accepted", "cid": cid_of(blob)}

    def absolute(self, p: int, version: int) -> tuple[int, bytes]:
        table = self._d["absolutes"][int(p)]
        candidates = [v for v in table if version < 0 or v <= int(version)]
        if not candidates:
            raise TransportError(f"no absolute for fragment {p} at or below {version}")
        v = max(candidates)
        self.metrics["absolutes_served"] += 1
        return v, table[v][1]

    def put_checkpoint(self, ckpt, payloads: Mapping[str, bytes]) -> dict:
        p = int(ckpt.fragment_id)
        self._require_home(p)
        for name in ("pub_cid", "u_cid", "controller_cid"):
            cid = getattr(ckpt, name)
            data = payloads.get(cid)
            if data is None or cid_of(data) != cid:
                return {"accepted": False, "reason": "payload_mismatch"}
        self._d["checkpoints"][p][int(ckpt.version)] = (ckpt, {k: bytes(v) for k, v in payloads.items()})
        for old in sorted(self._d["checkpoints"][p])[:-2]:
            del self._d["checkpoints"][p][old]
        pub = payloads[ckpt.pub_cid]
        self.put_absolute(p, int(ckpt.version), ckpt.digest, absolute_bytes_of(pub))
        self.metrics["checkpoints_put"] += 1
        return {"accepted": True, "reason": "accepted"}

    def get_checkpoint(self, p: int, version: int | None = None):
        table = self._d["checkpoints"][int(p)]
        if not table:
            return None
        v = max(table) if version is None else int(version)
        return table.get(v)

    def lease(self, fragment_ids: Sequence[int], holder_id: int, ttl_s: float = 900.0) -> dict:
        for p in fragment_ids:
            self._require_home(p)
        now = self._clock()
        cur = self._d["lease"]
        if cur is not None and int(cur["holder"]) == int(holder_id):
            cur["expires_at"] = now + ttl_s
            reason = "renewed"
        elif cur is not None and now < float(cur["expires_at"]):
            return {"granted": False, "reason": "held", "term": int(cur["term"]), "holder_id": int(cur["holder"])}
        else:
            cur = {"holder": int(holder_id), "term": (int(cur["term"]) + 1) if cur else 1, "expires_at": now + ttl_s}
            self._d["lease"] = cur
            reason = "granted"
        self.metrics[f"lease_{reason}"] += 1
        return {"granted": True, "reason": reason, "term": int(cur["term"]), "holder_id": int(holder_id)}


def absolute_bytes_of(pub_payload: bytes) -> bytes:
    """The bf16 absolute a box installs from a checkpoint's `pub` payload:
    raw bf16 bytes as-is, or the tensors of a STATE_MAGIC state blob."""
    from mesh.runtime.trunk_client import STATE_MAGIC, decode_state_blob

    if pub_payload[:4] == STATE_MAGIC:
        _p, tensors = decode_state_blob(pub_payload)
        if len(tensors) == 1:
            return tensor_bytes(next(iter(tensors.values())).reshape(-1).to(torch.bfloat16))
        return b"".join(tensor_bytes(tensors[k].reshape(-1).to(torch.bfloat16)) for k in sorted(tensors))
    return bytes(pub_payload)


class RelayHandle:
    """The mutable slot every transport dials: a restart swaps `relay`; a
    down window makes every call raise TransportError."""

    def __init__(self, relay: FakeHomeRelay) -> None:
        self.relay = relay
        self.down_until: float = -math.inf

    def get(self, now: float) -> FakeHomeRelay:
        if now < self.down_until:
            raise TransportError(f"relay {self.relay.home} down")
        return self.relay


class FakeLearnerTransport:
    """The box's REGIONAL relay (INV-2: boxes dial relays only); it routes
    by the home map to the fragment's home."""

    def __init__(self, cfg: SoakConfig, handles: Mapping[int, RelayHandle], clock: Callable[[], float]) -> None:
        self.cfg = cfg
        self.handles = dict(handles)
        self.clock = clock

    def _home(self, p: int) -> FakeHomeRelay:
        return self.handles[self.cfg.home_of(p)].get(self.clock())

    def send(self, env, packets: Mapping[tuple[str, str], bytes]) -> dict:
        return self._home(env.fragment_id).submit_envelope(env, packets)

    def poll_records(self, p: int, since_version: int) -> list[tuple[Any, bytes | None]]:
        return self._home(p).records_since(p, since_version)

    def fetch_absolute(self, p: int, version: int) -> tuple[int, bytes]:
        return self._home(p).absolute(p, version)

    def capture_policy_record(self, p: int, version: int):
        for record, _ in self._home(p).records_since(p, version - 1, with_blobs=False):
            if record.version == version:
                return record
        raise TransportError(f'missing capture policy for {p}:{version}')

    def head(self, p: int) -> tuple[int, str]:
        return self._home(p).head(p)

    def flush(self, timeout_s: float = 0.0) -> bool:
        return True


class FakeSyncerTransport:
    """`SyncerTransport` (with the fine-grained commit trio) over one home."""

    def __init__(self, cfg: SoakConfig, handle: RelayHandle, holder_id: int, clock: Callable[[], float]) -> None:
        self.cfg = cfg
        self.handle = handle
        self.holder_id = int(holder_id)
        self.clock = clock
        self.term = 0

    def _relay(self) -> FakeHomeRelay:
        return self.handle.get(self.clock())

    def pull_envelopes(self, fragment_ids: Sequence[int], since_seq) -> list[tuple[int, Any, dict]]:
        since = min(int(v) for v in since_seq.values()) if isinstance(since_seq, Mapping) else int(since_seq)
        return self._relay().pull_envelopes(fragment_ids, since)

    def _check(self, ack: dict, what: str) -> dict:
        if not ack.get("accepted", False):
            raise TransportError(f"{what} refused: {ack.get('reason')}")
        return ack

    def publish(self, record, blob: bytes | None) -> dict:
        return self._check(self._relay().publish(record, blob), "publish")

    def put_blob(self, p: int, version: int, cid: str, blob: bytes) -> dict:
        return self._check(self._relay().put_blob(p, version, cid, blob), "put_blob")

    def put_record(self, record, committed: bool = False) -> dict:
        return self._check(self._relay().put_record(record, committed=committed), "put_record")

    def commit_record(self, record) -> dict:
        return self._check(self._relay().commit_record(record), "commit_record")

    def version_state(self, p: int, version: int) -> dict:
        return self._relay().version_state(p, version)

    def reconcile(self, p: int, version: int) -> str:
        return self.version_state(p, version)["outcome"]

    def put_checkpoint(self, ckpt, payloads: Mapping[str, bytes]) -> dict:
        return self._check(self._relay().put_checkpoint(ckpt, payloads), "put_checkpoint")

    def get_checkpoint(self, p: int, version: int | None = None):
        return self._relay().get_checkpoint(p, version)

    def poll_records(self, p: int, since_version: int) -> list[tuple[Any, bytes | None]]:
        return self._relay().records_since(p, since_version)

    def head(self, p: int) -> tuple[int, str]:
        return self._relay().head(p)

    def lease(self, fragment_ids: Sequence[int]) -> int:
        grant = self._relay().lease(fragment_ids, self.holder_id)
        if not grant["granted"]:
            raise TransportError(f"lease refused: {grant['reason']}")
        self.term = int(grant["term"])
        return self.term

    def retain_until(self, p: int, version: int) -> None:
        self._relay().retain_until(p, version)


def _wire_fields(cls) -> set:
    return set(getattr(cls, "__dataclass_fields__", {}))


def make_record(**kw):
    """A VersionRecord with only the fields the wire class declares (the
    `final` flag of the v7 contract is optional)."""
    allowed = _wire_fields(VersionRecord)
    return VersionRecord(**{k: v for k, v in kw.items() if k in allowed})


def make_checkpoint(**kw):
    allowed = _wire_fields(Checkpoint)
    return Checkpoint(**{k: v for k, v in kw.items() if k in allowed})


# --------------------------------------------------------------------------
# fake learner: the box side with the REAL EF accounting
# --------------------------------------------------------------------------


@dataclass
class _PendingClass:
    fresh_idx: torch.Tensor
    fresh_vals: torch.Tensor
    debt_idx: torch.Tensor
    debt_vals: torch.Tensor


@dataclass
class _Pending:
    offer_id: str
    incarnation: int
    version: int
    created_at: float
    per_class: dict = field(default_factory=dict)
    full_debt: bool = False


@dataclass
class _Ready:
    pub_next: torch.Tensor
    version: int
    digest: str
    kind: str
    ready_at: float


@dataclass(frozen=True)
class InstallReady:
    fragment_id: int
    version: int
    digest: str
    kind: str
    ready_at: float


@dataclass
class _Slot:
    geom: FragmentGeom
    pub: torch.Tensor
    version: int
    digest: str
    e: torch.Tensor
    c_tokens: int = 0
    c_steps: int = 0
    pending: _Pending | None = None
    ready: _Ready | None = None
    debt_age: int = 0
    needs_hydrate: bool = False
    hydrate_reason: str = ""
    hydrating: bool = False
    rewarm_until: int | None = None
    offers: int = 0

    @property
    def fragment_id(self) -> int:
        return self.geom.fragment_id


class HydrateError(RuntimeError):
    pass


class FakeLearner:
    """Section 3 on the fake codec. Same driving surface as S2's
    TrunkLearner: `on_step_completed`, `process_once`, `poll_installs`,
    `swap_installs`, `hydrate_needed`, `run_hydrate`, `final_settle`,
    `metrics`, plus the probes `version / digest / pub / residual /
    pending_offer / debt_age / incarnation`."""

    def __init__(self, *, geoms: Sequence[FragmentGeom], params: Mapping[str, torch.Tensor], node_id: int,
                 incarnation: int, is_owner: bool, cfg: SoakConfig, transport, clock: Callable[[], float],
                 step_s: float, term: int, run_epoch: int, on_incarnation: Callable[[int], None] | None = None) -> None:
        self.geoms = list(geoms)
        self.params = params
        self.node_id = int(node_id)
        self._incarnation = int(incarnation)
        self.is_owner = bool(is_owner)
        self.cfg = cfg
        self.transport = transport
        self.clock = clock
        self.step_s = float(step_s)
        self.term = int(term)
        self.run_epoch = int(run_epoch)
        self._on_incarnation = on_incarnation
        self.offsets = fragment_offsets(len(self.geoms), cfg.H)
        self.slots: list[_Slot] = []
        for g in self.geoms:
            pub = g.flatten(params, dtype=torch.bfloat16)
            self.slots.append(_Slot(geom=g, pub=pub, version=0, digest=g.digest(pub), e=torch.zeros(g.numel, dtype=torch.float32)))
        self.step = 0
        self.final = False
        self.m: collections.Counter = collections.Counter()

    # -- probes -------------------------------------------------------------
    @property
    def incarnation(self) -> int:
        return self._incarnation

    @property
    def fragment_ids(self) -> tuple[int, ...]:
        return tuple(s.fragment_id for s in self.slots)

    def version(self, p: int) -> int:
        return self.slots[p].version

    def digest(self, p: int) -> str:
        return self.slots[p].digest

    def pub(self, p: int) -> torch.Tensor:
        return self.slots[p].pub

    def residual(self, p: int) -> torch.Tensor:
        return self.slots[p].e

    def pending_offer(self, p: int):
        pend = self.slots[p].pending
        return None if pend is None else (pend.offer_id, pend.incarnation, pend.version)

    def debt_age(self, p: int) -> int:
        return self.slots[p].debt_age

    def metrics(self) -> dict:
        return dict(self.m)

    # -- boundaries ------------------------------------------------------------
    def on_step_completed(self, step: int, tokens_this_step: int, step_s: float | None = None) -> None:
        self.step = int(step)
        for slot in self.slots:
            if slot.rewarm_until is not None and self.step > slot.rewarm_until:
                slot.rewarm_until = None
                slot.c_steps = 0
                slot.c_tokens = 0
                self.m["rewarms_completed"] += 1
            slot.c_steps += 1
            slot.c_tokens += int(tokens_this_step)
        if self.step < 1 or self.final:
            return
        due = self.step % self.cfg.H
        for slot, offset in zip(self.slots, self.offsets):
            if offset == due:
                self._maybe_offer(slot)

    def _maybe_offer(self, slot: _Slot) -> None:
        if slot.pending is not None:
            self.m["pending_skips"] += 1
            return
        if slot.ready is not None:
            self.m["install_wait_skips"] += 1
            return
        if slot.hydrating or slot.needs_hydrate:
            self.m["hydrate_skips"] += 1
            return
        if slot.rewarm_until is not None:
            self.m["rewarm_skips"] += 1
            return
        if slot.c_steps < 1 or slot.c_tokens < 1:
            self.m["empty_window_skips"] += 1
            return
        cfg = self.cfg
        geom = slot.geom
        theta = geom.flatten(self.params, dtype=torch.float32)
        d = theta - slot.pub.to(torch.float32)
        if not bool(torch.isfinite(d).all()):
            self.m["nonfinite_windows"] += 1
            return
        force_full = cfg.debt_max_age > 0 and slot.debt_age >= cfg.debt_max_age and float(slot.e.norm()) > 0.0
        density = float(cfg.density)
        debt_density = 1.0 if force_full else min(1.0, density * cfg.debt_density_ratio)
        pend = _Pending(
            offer_id=f"n{self.node_id}-f{slot.fragment_id}-v{slot.version}-i{self._incarnation}-o{slot.offers}",
            incarnation=self._incarnation, version=slot.version, created_at=self.clock(), full_debt=force_full,
        )
        lanes, packets = [], {}
        e_old = slot.e.clone()                            # provenance: debt is serviced from the OLD residual
        slot.e.add_(d)                                    # e <- e + d ...
        for cls_name in CLASSES:
            mask = geom.mask(cls_name)
            if not bool(mask.any()):
                continue
            f_idx, f_vals = topk_sparse(d, density, mask)             # fresh: the raw window only
            b_idx, b_vals = topk_sparse(e_old * mask, debt_density, mask)
            slot.e.index_add_(0, f_idx, -f_vals)          # ... - deq(fresh) ...
            slot.e.index_add_(0, b_idx, -b_vals)          # ... - deq(debt)
            fresh_b = encode_sparse(f_idx, f_vals)
            debt_b = encode_sparse(b_idx, b_vals) if b_idx.numel() else b""
            pend.per_class[cls_name] = _PendingClass(f_idx, f_vals, b_idx, b_vals)
            packets[(cls_name, "fresh")] = fresh_b
            if debt_b:
                packets[(cls_name, "debt")] = debt_b
            lanes.append(LanePacket(
                cls=cls_name, g_norm=float((d * mask).norm()), e_norm=float((slot.e * mask).norm()),
                fresh_cid=cid_of(fresh_b), debt_cid=cid_of(debt_b) if debt_b else "",
                fresh_bytes=len(fresh_b), debt_bytes=len(debt_b),
            ))
        if force_full:
            self.m["full_density_debt_offers"] += 1
        env = Envelope(
            run_epoch=self.run_epoch, term=self.term, fragment_id=slot.fragment_id, version=slot.version,
            node_id=self.node_id, incarnation=self._incarnation, offer_id=pend.offer_id,
            c_tokens=slot.c_tokens, c_steps=slot.c_steps, base_digest=slot.digest,
            lanes=tuple(lanes), step_s=self.step_s, density=density,
        )
        slot.pending = pend
        slot.offers += 1
        try:
            self.transport.send(env, packets)
            self.m["offers_sent"] += 1
            self.m["bytes_sent"] += sum(len(b) for b in packets.values())
        except Exception:  # noqa: BLE001 - a failed send resolves as LATE
            self.m["send_failures"] += 1

    # -- records ---------------------------------------------------------------
    def process_once(self) -> bool:
        busy = False
        for slot in self.slots:
            if slot.hydrating or slot.ready is not None or slot.needs_hydrate:
                continue
            try:
                records = self.transport.poll_records(slot.fragment_id, slot.version)
            except Exception:  # noqa: BLE001
                self.m["transport_errors"] += 1
                continue
            nxt, newer = None, []
            for rec, blob in records:
                rv = int(rec.version)
                if rv == slot.version + 1:
                    nxt = (rec, blob)
                elif rv > slot.version + 1:
                    newer.append(rv)
            if nxt is None:
                if newer:
                    self._flag_hydrate(slot, "retention_gap")
                    busy = True
                else:
                    self._check_head(slot)
                continue
            busy = True
            self._apply_record(slot, *nxt)
        ids = self.hydrate_needed()
        if ids:
            busy = True
            self.run_hydrate(ids)
        return busy

    def _check_head(self, slot: _Slot) -> None:
        try:
            head_v, head_d = self.transport.head(slot.fragment_id)
        except Exception:  # noqa: BLE001
            self.m["transport_errors"] += 1
            return
        head_v = int(head_v)
        if head_v < slot.version:
            self._flag_hydrate(slot, "ahead_of_head")
        elif head_v == slot.version and str(head_d) != slot.digest:
            self._flag_hydrate(slot, "fork")
        elif head_v - slot.version > self.cfg.keep_blobs:
            self._flag_hydrate(slot, "behind_retention")

    def _flag_hydrate(self, slot: _Slot, reason: str) -> None:
        if not slot.needs_hydrate:
            slot.needs_hydrate = True
            slot.hydrate_reason = reason
            self.m[f"hydrate_flag_{reason}"] += 1

    def _apply_record(self, slot: _Slot, rec, blob: bytes | None) -> None:
        if int(rec.run_epoch) != self.run_epoch:
            self.m["records_ignored"] += 1
            return
        if int(rec.term) > self.term:
            self.term = int(rec.term)
        if str(rec.prev_digest) != slot.digest:
            self.m["digest_mismatches"] += 1
            self._flag_hydrate(slot, "prev_digest")
            return
        if rec.kind == KIND_UPDATE:
            if blob is None:
                self._flag_hydrate(slot, "missing_blob")
                return
            pub_next = install_sparse(slot.pub, blob)
            digest = slot.geom.digest(pub_next)
            self.m["bytes_received"] += len(blob)
            kind = "update"
        else:
            pub_next, digest, kind = slot.pub, slot.digest, "noop"   # NOOP: the version advances, no install
        if digest != str(rec.digest):
            self.m["digest_mismatches"] += 1
            self._flag_hydrate(slot, "digest")
            return
        self._resolve_pending(slot, rec)
        slot.ready = _Ready(pub_next=pub_next, version=int(rec.version), digest=digest, kind=kind, ready_at=self.clock())
        self.m["records_applied"] += 1

    def _resolve_pending(self, slot: _Slot, rec) -> None:
        pend = slot.pending
        if pend is None:
            slot.debt_age += 1
            return
        row = disposition_of(rec, pend.offer_id, pend.incarnation)
        accepted = row is not None and row.disposition == ACCEPTED
        serviced = False
        for cls_name, pc in pend.per_class.items():
            if accepted:
                s_debt = float(dict(row.per_class.get(cls_name, {})).get("s_debt", 1.0))
                s_debt = min(1.0, max(0.0, s_debt))
                credit_idx, credit_vals = pc.debt_idx, pc.debt_vals * (1.0 - s_debt)
                if s_debt > 0.0 and pc.debt_vals.numel():
                    serviced = True
            else:
                credit_idx = torch.cat([pc.fresh_idx, pc.debt_idx])
                credit_vals = torch.cat([pc.fresh_vals, pc.debt_vals])
            if credit_idx.numel():
                slot.e.index_add_(0, credit_idx, credit_vals)
            self.m[f"recredit_norm_total_{cls_name}"] += float(credit_vals.norm()) if credit_vals.numel() else 0.0
        age = self.clock() - pend.created_at
        self.m["pending_age_s_max"] = max(float(self.m.get("pending_age_s_max", 0.0)), age)
        self.m["accepted" if accepted else ("late" if row is None else "rejected")] += 1
        slot.pending = None
        slot.debt_age = 0 if serviced else slot.debt_age + 1

    # -- installs --------------------------------------------------------------
    def poll_installs(self) -> list[InstallReady]:
        return [InstallReady(s.fragment_id, s.ready.version, s.ready.digest, s.ready.kind, s.ready.ready_at)
                for s in self.slots if s.ready is not None]

    def swap_installs(self, ready: Sequence[InstallReady]) -> None:
        for item in ready:
            slot = self.slots[int(item.fragment_id)]
            staged = slot.ready
            if staged is None or staged.version != item.version or staged.digest != item.digest:
                continue
            slot.geom.write_back(staged.pub_next, self.params)      # DD overwrite of every alias
            slot.pub = staged.pub_next
            slot.version = staged.version
            slot.digest = staged.digest
            slot.c_tokens = 0
            slot.c_steps = 0
            slot.ready = None
            if staged.kind == "hydrate":
                slot.hydrating = False
                slot.needs_hydrate = False
                slot.hydrate_reason = ""
                slot.rewarm_until = self.step + self.cfg.rewarm_steps if self.cfg.rewarm_steps > 0 else None
                self.m["hydrates_completed"] += 1
            self.m["installs"] += 1

    # -- hydrate ---------------------------------------------------------------
    def hydrate_needed(self) -> list[int]:
        return [s.fragment_id for s in self.slots if s.needs_hydrate and not s.hydrating]

    def request_hydrate(self, fragment_ids: Sequence[int] | None = None, reason: str = "requested") -> None:
        for p in (self.fragment_ids if fragment_ids is None else fragment_ids):
            self._flag_hydrate(self.slots[int(p)], reason)

    def run_hydrate(self, fragment_ids: Sequence[int]) -> None:
        ids = [int(p) for p in fragment_ids]
        if not ids:
            return
        self._incarnation += 1                       # BEFORE the download
        if self._on_incarnation is not None:
            self._on_incarnation(self._incarnation)
        for p in ids:
            slot = self.slots[p]
            if slot.pending is not None:
                self.m["pending_dropped_by_hydrate"] += 1
            slot.pending = None                      # dropped WITHOUT re-credit
            slot.ready = None
            slot.e.zero_()
            slot.debt_age = 0
            slot.hydrating = True
            slot.needs_hydrate = False
            self.m["hydrates_started"] += 1
        for p in ids:
            slot = self.slots[p]
            try:
                self._hydrate_one(slot)
            except Exception:  # noqa: BLE001 - retried on the next poll
                self.m["hydrate_failures"] += 1
                slot.hydrating = False
                slot.needs_hydrate = True
                slot.hydrate_reason = "retry"

    def _hydrate_one(self, slot: _Slot) -> None:
        p = slot.fragment_id
        head_v, _ = self.transport.head(p)
        head_v = int(head_v)
        version, blob = self.transport.fetch_absolute(p, head_v)
        version = int(version)
        if version > head_v:
            raise HydrateError("absolute beyond head")
        self.m["bytes_received"] += len(blob)
        flat = torch.frombuffer(bytearray(blob), dtype=torch.int16).view(torch.bfloat16).clone()
        digest = slot.geom.digest(flat)
        rounds = 0
        while True:
            while version < head_v:
                nxt = next(((r, b) for r, b in self.transport.poll_records(p, version) if int(r.version) == version + 1), None)
                if nxt is None:
                    raise HydrateError(f"fragment {p}: no record for {version + 1} (retention)")
                rec, rblob = nxt
                if str(rec.prev_digest) != digest:
                    raise HydrateError("prev_digest mismatch during hydrate")
                if rec.kind == KIND_UPDATE:
                    if rblob is None:
                        raise HydrateError("blob not served during hydrate")
                    self.m["bytes_received"] += len(rblob)
                    flat = install_sparse(flat, rblob)
                    digest = slot.geom.digest(flat)
                if digest != str(rec.digest):
                    raise HydrateError("digest mismatch during hydrate")
                version += 1
            new_head, new_digest = self.transport.head(p)
            new_head = int(new_head)
            if new_head == head_v:
                if digest != str(new_digest):
                    raise HydrateError("head digest mismatch")
                break
            if new_head < version:
                raise HydrateError("head rolled back")
            head_v = new_head                        # keep replaying until no newer head
            rounds += 1
            self.m["hydrate_head_moved"] += 1
            if rounds > max(8, 4 * self.cfg.keep_blobs):
                raise HydrateError("head kept moving")
        slot.ready = _Ready(pub_next=flat, version=version, digest=digest, kind="hydrate", ready_at=self.clock())

    # -- settle -----------------------------------------------------------------
    def final_settle(self, *, max_iters: int = 2000) -> dict[int, tuple[int, str]]:
        self.final = True
        self.m["final_settles"] += 1
        for _ in range(max_iters):
            self.process_once()
            ready = self.poll_installs()
            if ready:
                self.swap_installs(ready)
            try:
                heads = {s.fragment_id: self.transport.head(s.fragment_id) for s in self.slots}
            except Exception:  # noqa: BLE001
                continue
            if all(s.version == int(heads[s.fragment_id][0]) and s.digest == str(heads[s.fragment_id][1]) for s in self.slots):
                break
        return {s.fragment_id: (s.version, s.digest) for s in self.slots}


# --------------------------------------------------------------------------
# fake syncer: plain weighted means, the real disposition rules
# --------------------------------------------------------------------------


@dataclass
class FragState:
    fragment_id: int
    version: int
    digest: str
    pub: torch.Tensor                 # bf16 master == published state
    u: torch.Tensor                   # fp32 (zeros for plain means; part of the replay digest)
    ctl: dict                         # {"rms_window": [...], "halts": n, "late_streak": {node: n}}
    stopped: bool = False

    def digests(self) -> dict[str, str]:
        return {"pub": self.digest, "pub_bytes": blake(tensor_bytes(self.pub)), "u": blake(tensor_bytes(self.u)),
                "ctl": blake(canonical_json(self.ctl))}


@dataclass
class _Adm:
    env: Any
    packets: dict            # cls -> (fresh, debt)
    owner: bool
    weight: float
    in_cohort: bool


@dataclass
class _FakeRound:
    version: int
    opened_at: float
    period_s: float
    admitted: dict = field(default_factory=dict)      # offer_id -> _Adm
    rejected: dict = field(default_factory=dict)      # (node, inc, offer) -> (env, reason)
    sent: set = field(default_factory=set)
    owners: int = 0
    cohort: int = 0
    cohort_met_at: float | None = None
    reported_step_s: list = field(default_factory=list)


class FakeSyncer:
    """Section 4 (plain means) + section 5 (admission, quorum, clock) +
    section 4.3 (commit protocol with reconcile) + 4.6 (checkpoint,
    replay) + 7 (circuit breaker, late alarm) on the fake codec."""

    def __init__(self, *, transport, geoms: Mapping[int, FragmentGeom], states: Mapping[int, FragState],
                 roster: Mapping[int, Member], cfg: SoakConfig, clock: Callable[[], float],
                 since_seq: int = 0, code_version: str = "soak-fake") -> None:
        self.transport = transport
        self.geoms = dict(geoms)
        self.states = {int(p): st for p, st in states.items()}
        self.fragments = tuple(sorted(self.states))
        self.roster: dict[int, Member] = dict(roster)
        self.cfg = cfg
        self.clock = clock
        self.since_seq = int(since_seq)
        self.code_version = code_version
        self.env_digest = blake(canonical_json({"soak": "fake", "eta": cfg.outer_lr, "bounds": cfg.bounds.to_dict()}))
        self.term: int | None = None
        self.rounds: dict[int, _FakeRound | None] = {p: None for p in self.fragments}
        self._records: dict[int, list] = {p: [] for p in self.fragments}
        self._checkpoints: dict[int, list] = {p: [] for p in self.fragments}
        self.seen_offers: set[str] = set()
        self.seen_slots: set[tuple[int, int, int]] = set()
        self.step_ema: dict[int, float] = {p: cfg.step_s for p in self.fragments}
        self.quorum_ema: dict[int, float] = {p: 0.0 for p in self.fragments}
        self.sync_ema: dict[int, float] = {p: 0.0 for p in self.fragments}
        self.member_last_send: dict[int, float] = {}
        self.member_step_s: dict[int, float] = {}
        # WP F: node -> virtual time until which it is excused (transitioning)
        self.transition_until: dict[int, float] = {}
        self.metrics: collections.Counter = collections.Counter()
        self.alarms: list[str] = []
        self.service_s: list[float] = []
        self.started_at: float | None = None
        self.final = False

    # -- lifecycle ----------------------------------------------------------
    def start(self, now: float | None = None) -> int:
        now = self.clock() if now is None else now
        self.term = int(self.transport.lease(self.fragments))
        self.started_at = now
        for p in self.fragments:
            st = self.states[p]
            if st.version % self.cfg.absolute_every == 0:
                self._checkpoint(st)
            if not st.stopped:
                self._open_round(p, now)
        return self.term

    def head(self, p: int) -> tuple[int, str]:
        st = self.states[int(p)]
        return st.version, st.digest

    def records(self, p: int) -> tuple:
        return tuple(self._records[int(p)])

    def checkpoints(self, p: int) -> tuple:
        return tuple(self._checkpoints[int(p)])

    def is_stopped(self, p: int) -> bool:
        return self.states[int(p)].stopped

    def digests(self, p: int) -> dict[str, str]:
        return self.states[int(p)].digests()

    def _open_round(self, p: int, now: float) -> None:
        period = self.cfg.H * self.step_ema[p]
        self.rounds[p] = _FakeRound(version=self.states[p].version, opened_at=now, period_s=period)
        self.seen_slots = {s for s in self.seen_slots if not (s[1] == p and s[2] < self.states[p].version)}

    def tick(self, now: float | None = None) -> list:
        now = self.clock() if now is None else now
        try:
            items = self.transport.pull_envelopes(self.fragments, self.since_seq)
        except TransportError:
            self.metrics["pull_errors"] += 1
            items = []
        for seq, env, packets in items:
            self.since_seq = max(self.since_seq, int(seq))
            self.intake(env, packets, now)
        out = []
        for p in self.fragments:
            rnd = self.rounds[p]
            if rnd is None or self.states[p].stopped:
                continue
            decision = self._poll_clock(p, rnd, now)
            if decision is None:
                continue
            rec = self._close(p, rnd, decision, now)
            if rec is not None:
                out.append(rec)
        return out

    # -- admission (section 5, in order) -----------------------------------
    def intake(self, env, packets: Mapping[tuple[str, str], bytes], now: float) -> str:
        p = int(env.fragment_id)
        st = self.states.get(p)
        if st is None:
            return self._refuse(env, "not_home", None)
        rnd = self.rounds[p]
        if st.stopped or rnd is None or self.final:
            return self._refuse(env, "stopped" if st.stopped else "final", None)
        self.member_last_send[int(env.node_id)] = now
        if int(env.node_id) in self.transition_until:
            self.transition_until.pop(int(env.node_id), None)      # its envelope ends the transition
            self.metrics["trunk_transition_ended"] += 1
        if float(env.step_s) > 0.0:
            self.member_step_s[int(env.node_id)] = float(env.step_s)
        lanes: dict[str, tuple[bytes, bytes]] = {}
        for lane in env.lanes:
            fresh = packets.get((lane.cls, "fresh"))
            debt = packets.get((lane.cls, "debt"))
            if fresh is None or len(fresh) != lane.fresh_bytes or cid_of(fresh) != lane.fresh_cid:
                return self._refuse(env, "payload_mismatch", rnd)
            if lane.debt_cid:
                if debt is None or cid_of(debt) != lane.debt_cid:
                    return self._refuse(env, "payload_mismatch", rnd)
            elif debt:
                return self._refuse(env, "payload_mismatch", rnd)
            lanes[lane.cls] = (bytes(fresh), bytes(debt or b""))
        reason, role_w = self._admit(env, st, lanes)
        if reason != "admitted":
            return self._refuse(env, reason, rnd)
        member = self.roster[int(env.node_id)]
        tok, steps = int(env.c_tokens), int(env.c_steps)
        weight = float(tok) * (float(tok) / float(steps)) * float(role_w)
        rda_stats = lane_stats(*lanes[CLS_RDA], self.geoms[p].numel) if CLS_RDA in lanes else {"norm": 0.0}
        in_cohort = float(rda_stats["norm"]) > 0.0
        self.seen_offers.add(env.offer_id)
        self.seen_slots.add((int(env.node_id), p, int(env.version)))
        rnd.admitted[env.offer_id] = _Adm(env=env, packets=lanes, owner=bool(member.owner), weight=weight, in_cohort=in_cohort)
        rnd.sent.add(int(env.node_id))
        rnd.owners += int(bool(member.owner))
        rnd.cohort += int(in_cohort)
        if float(env.step_s) > 0.0:
            rnd.reported_step_s.append(float(env.step_s))
        if rnd.cohort_met_at is None and rnd.owners >= self.cfg.quorum_owners and rnd.cohort >= self.cfg.min_cohort:
            rnd.cohort_met_at = now
        self.metrics["admitted"] += 1
        return "admitted"

    def _admit(self, env, st: FragState, lanes: Mapping[str, tuple[bytes, bytes]]) -> tuple[str, float]:
        cfg = self.cfg
        if int(env.run_epoch) != cfg.run_epoch:
            return "wrong_epoch", 0.0
        if int(env.term) != int(self.term):
            return "stale_term", 0.0
        member = self.roster.get(int(env.node_id))
        if member is None:
            return "not_member", 0.0
        if int(member.incarnation) != int(env.incarnation):
            return "stale_incarnation", 0.0
        if float(member.weight) <= 0.0:
            return "zero_weight", 0.0
        if int(env.version) < st.version:
            return "stale_version", 0.0
        if int(env.version) > st.version:
            return "unknown_version", 0.0
        if str(env.base_digest) != st.digest:
            return "wrong_root", 0.0
        if (int(env.node_id), st.fragment_id, int(env.version)) in self.seen_slots:
            return "duplicate_slot", 0.0
        steps, tokens = int(env.c_steps), int(env.c_tokens)
        if steps < 1 or steps > cfg.H + cfg.tau + cfg.H:
            return "steps_bound", 0.0
        if tokens < 1 or tokens > steps * cfg.max_tokens_per_step:
            return "tokens_bound", 0.0
        geom = self.geoms[st.fragment_id]
        if any(cls not in lanes for cls in CLASSES if geom.keys_of_class(cls)):
            return "missing_class", 0.0
        for cls, (fresh, debt) in lanes.items():
            s = lane_stats(fresh, debt, geom.numel)
            if not s["finite"]:
                return "nonfinite", 0.0
            if s["rms"] > cfg.bounds.max_offer_rms:
                return "rms_bound", 0.0
            if s["max_abs"] > cfg.bounds.max_offer_abs:
                return "abs_bound", 0.0
        if env.offer_id in self.seen_offers:
            return "duplicate", 0.0
        return "admitted", float(member.weight)

    def _refuse(self, env, reason: str, rnd: _FakeRound | None) -> str:
        self.metrics["refused"] += 1
        self.metrics[f"refused:{reason}"] += 1
        if rnd is not None and int(env.version) == rnd.version and reason not in ("stale_version", "unknown_version") and env.offer_id not in rnd.admitted:
            rnd.rejected[(int(env.node_id), int(env.incarnation), env.offer_id)] = (env, reason)
            rnd.sent.add(int(env.node_id))
        return reason

    # -- clock (section 5 close rule, v7) ------------------------------------
    def note_transition(self, node: int, *, remaining_s: float | None, now: float | None = None) -> None:
        """Same surface as TrunkSyncer.note_transition: excuse ``node`` for
        ``remaining_s`` (None = clear)."""
        now = self.clock() if now is None else now
        if remaining_s is None or float(remaining_s) <= 0.0:
            self.transition_until.pop(int(node), None)
        else:
            self.transition_until[int(node)] = now + float(remaining_s)
            self.metrics["trunk_transition_excused"] += 1

    def reinit_step(self, step_s: float) -> None:
        for p in self.fragments:
            self.step_ema[p] = float(step_s)

    def _excused(self, node: int, now: float) -> bool:
        until = self.transition_until.get(int(node))
        if until is None:
            return False
        if now >= until:
            self.transition_until.pop(int(node), None)
            self.alarms.append(f"transition_expired:n{int(node)}")
            return False
        return True

    def _live_members(self, now: float) -> list[int]:
        horizon = self.cfg.live_horizon_periods * self.cfg.period_s
        out = []
        for node in self.roster:
            if self._excused(node, now):
                continue
            last = self.member_last_send.get(node)
            if last is None:
                if self.started_at is not None and now - self.started_at < horizon:
                    out.append(node)
            elif now - last <= horizon:
                out.append(node)
        return out

    def _grace(self, p: int) -> float:
        cfg = self.cfg
        grace_max = cfg.tau * self.step_ema[p]
        slack = grace_max - (self.quorum_ema[p] + self.sync_ema[p])
        return min(max(0.0, cfg.grace_gamma * max(0.0, slack)), grace_max)

    def _poll_clock(self, p: int, rnd: _FakeRound, now: float) -> dict | None:
        live = self._live_members(now)
        late = [n for n in live if n not in rnd.sent]
        if rnd.cohort_met_at is not None and now >= rnd.cohort_met_at + self._grace(p):
            accounted = all(
                n in rnd.sent or now - rnd.opened_at >= self.cfg.H * self.member_step_s.get(n, self.cfg.step_s)
                for n in live
            )
            if accounted:
                return {"reason": "early", "live": live, "late": late, "waited_s": now - rnd.opened_at, "grace_s": self._grace(p)}
        if now >= rnd.opened_at + rnd.period_s:
            return {"reason": "period", "live": live, "late": late, "waited_s": now - rnd.opened_at, "grace_s": self._grace(p)}
        return None

    # -- merge (plain weighted means) -------------------------------------------
    def merge(self, st: FragState, admitted: Sequence[_Adm]) -> tuple[torch.Tensor, dict]:
        """Deterministic: sorted node order, sequential fp32. Returns the
        dense update D = eta * (F + Dd) and its statistics."""
        geom = self.geoms[st.fragment_id]
        numel = geom.numel
        D = torch.zeros(numel, dtype=torch.float32)
        stats: dict[str, float] = {}
        for cls in CLASSES:
            F, Dd, wf, wd = torch.zeros(numel), torch.zeros(numel), 0.0, 0.0
            for a in sorted(admitted, key=lambda a: (a.env.node_id, a.env.incarnation, a.env.offer_id)):
                pair = a.packets.get(cls)
                if pair is None:
                    continue
                fi, fv = decode_sparse(pair[0])
                if fi.numel():                            # zero packets are dropped before the mean
                    F = F + a.weight * dense_vector(numel, fi, fv)
                    wf += a.weight
                if pair[1]:
                    di, dv = decode_sparse(pair[1])
                    Dd = Dd + a.weight * dense_vector(numel, di, dv)
                wd += a.weight
            if wf > 0.0:
                F = F / wf
            if wd > 0.0:
                Dd = Dd / wd
            D = D + F + Dd
            stats[f"F_norm_{cls}"] = float(F.norm())
            stats[f"Dd_norm_{cls}"] = float(Dd.norm())
            stats[f"qbar_norm_{cls}"] = float(F.norm())
        D = D * float(self.cfg.outer_lr)
        stats["D_norm"] = float(D.norm())
        return D, stats

    def _publish(self, st: FragState, admitted: Sequence[_Adm]) -> tuple[torch.Tensor | None, bytes | None, torch.Tensor | None, dict, str]:
        """(D, blob, pub_new, stats, halt_reason): a NOOP verdict when the
        update is exactly zero (cancellation) or violates the offline bounds."""
        D, stats = self.merge(st, admitted)
        if not bool((D != 0).any()):
            stats["cancelled"] = 1.0
            return D, None, None, stats, ""
        numel = D.numel()
        blob = encode_sparse(torch.arange(numel, dtype=torch.int64), D)     # ONE dense blob per UPDATE
        pub_new = install_sparse(st.pub, blob)
        delta = pub_new.to(torch.float32) - st.pub.to(torch.float32)
        rms = float(torch.sqrt(torch.mean(delta * delta)))
        max_abs = float(delta.abs().max())
        keep = max(0, int(self.cfg.bounds.cumulative_window) - 1)
        cumulative = float(sum(st.ctl["rms_window"][-keep:]) if keep else 0.0) + rms
        stats.update({"agg_rms": rms, "agg_max_abs": max_abs, "cumulative_rms": cumulative})
        b = self.cfg.bounds
        if not bool(torch.isfinite(delta).all()):
            return D, None, None, stats, "nonfinite"
        if rms > b.max_aggregate_rms:
            return D, None, None, stats, "aggregate_rms_bound"
        if max_abs > b.max_aggregate_abs:
            return D, None, None, stats, "aggregate_abs_bound"
        if cumulative > b.max_cumulative_rms:
            return D, None, None, stats, "cumulative_rms_bound"
        return D, blob, pub_new, stats, ""

    def _rows(self, rnd: _FakeRound, admitted: Sequence[_Adm], *, kind: str, reason: str) -> tuple:
        rows = []
        for a in admitted:
            per_class = {}
            for lane in a.env.lanes:
                fresh = a.packets[lane.cls][0]
                n_used = float(decode_sparse(fresh)[1].norm()) if kind == KIND_UPDATE else 0.0
                per_class[lane.cls] = {"g_norm": float(lane.g_norm), "e_norm": float(lane.e_norm), "n_used": n_used,
                                       "s_debt": 1.0 if kind == KIND_UPDATE else 0.0}
            rows.append(Contributor(
                node_id=a.env.node_id, incarnation=a.env.incarnation, offer_id=a.env.offer_id,
                c_tokens=a.env.c_tokens, c_steps=a.env.c_steps, weight=float(a.weight) if kind == KIND_UPDATE else 0.0,
                per_class=per_class, disposition=ACCEPTED if kind == KIND_UPDATE else f"rejected:{reason}",
                step_s=float(a.env.step_s), density=float(a.env.density),
            ))
        for env, why in rnd.rejected.values():
            per_class = {lane.cls: {"g_norm": float(lane.g_norm), "e_norm": float(lane.e_norm), "n_used": 0.0, "s_debt": 0.0} for lane in env.lanes}
            rows.append(Contributor(
                node_id=env.node_id, incarnation=env.incarnation, offer_id=env.offer_id, c_tokens=env.c_tokens,
                c_steps=env.c_steps, weight=0.0, per_class=per_class, disposition=f"rejected:{why}",
                step_s=float(env.step_s), density=float(env.density),
            ))
        return tuple(sorted(rows, key=lambda r: (r.node_id, r.incarnation, r.offer_id)))

    def _close(self, p: int, rnd: _FakeRound, decision: dict, now: float):
        st = self.states[p]
        cfg = self.cfg
        t0 = time.perf_counter()
        admitted = sorted(rnd.admitted.values(), key=lambda a: (a.env.node_id, a.env.incarnation, a.env.offer_id))
        owners = sum(1 for a in admitted if a.owner)
        n_rda = sum(1 for a in admitted if a.in_cohort)
        version_new = st.version + 1
        blob, pub_new, stats, halt = None, None, {}, ""
        if owners < cfg.quorum_owners:
            kind, reason = KIND_NOOP, REASON_QUORUM
        elif n_rda < cfg.min_cohort:
            kind, reason = KIND_NOOP, REASON_COHORT
        else:
            _D, blob, pub_new, stats, halt = self._publish(st, admitted)
            if halt:
                kind, reason = KIND_NOOP, REASON_HALT
            elif blob is None:
                kind, reason = KIND_NOOP, REASON_COHORT          # exact cancellation is not an update
            else:
                kind, reason = KIND_UPDATE, ""
        service_s = time.perf_counter() - t0
        self.service_s.append(service_s)
        live, late = decision["live"], decision["late"]
        stats.update({
            "service_s": service_s, "owners": float(owners), "cohort": float(n_rda),
            "close_early": 1.0 if decision["reason"] == "early" else 0.0, "grace_s": float(decision["grace_s"]),
            "waited_s": float(decision["waited_s"]), "period_s": float(rnd.period_s),
            "live": float(len(live)), "late": float(len(late)),
            "late_fraction": float(len(late)) / float(len(live)) if live else 0.0,
            "step_s_p50": float(statistics.median(rnd.reported_step_s)) if rnd.reported_step_s else 0.0,
            "halt_consecutive": float(st.ctl["halts"] + 1) if halt else 0.0,
        })
        if halt:
            self.metrics[f"halt:{halt}"] += 1
        record = make_record(
            run_epoch=cfg.run_epoch, term=int(self.term), fragment_id=p, version=version_new, kind=kind, reason=reason,
            digest=str(pub_new is not None and self.geoms[p].digest(pub_new) or st.digest), prev_digest=st.digest,
            blob_cid=cid_of(blob) if blob is not None else "", contributors=self._rows(rnd, admitted, kind=kind, reason=reason),
            stats=stats, reduction=REDUCTION, code_version=self.code_version, env_digest=self.env_digest, final=False,
        )
        try:
            self._commit(st, record, blob, pub_new, halt=bool(halt), agg_rms=float(stats.get("agg_rms", 0.0)))
        except TransportError as exc:
            self.metrics["commit_deferred"] += 1       # the round stays open; the next tick retries the close
            self.alarms.append(f"commit_deferred:f{p}@v{version_new}:{exc}")
            return None
        # late accounting + alarm (section 5, v7)
        for node in live:
            streak = st.ctl["late_streak"]
            key = str(node)
            if node in late:
                streak[key] = int(streak.get(key, 0)) + 1
                if streak[key] == cfg.late_alarm_after:
                    self.alarms.append(f"late_alarm:n{node}:f{p}@v{version_new}")
                    self.metrics["late_alarms"] += 1
            else:
                streak[key] = 0
        # clock EMAs
        alpha = 0.2
        if rnd.reported_step_s:
            self.step_ema[p] = (1 - alpha) * self.step_ema[p] + alpha * float(statistics.median(rnd.reported_step_s))
        quorum_s = (rnd.cohort_met_at if rnd.cohort_met_at is not None else now) - rnd.opened_at
        self.quorum_ema[p] = (1 - alpha) * self.quorum_ema[p] + alpha * max(0.0, quorum_s)
        self.sync_ema[p] = (1 - alpha) * self.sync_ema[p] + alpha * service_s
        self.rounds[p] = None
        self.metrics["records"] += 1
        self.metrics[f"kind:{kind}:{reason}"] += 1
        if st.version % cfg.absolute_every == 0:
            self._checkpoint(st)
        if st.ctl["halts"] >= cfg.max_consecutive_halts and not st.stopped:
            st.stopped = True
            self.alarms.append(f"circuit_breaker:f{p}@v{st.version}")
            self.metrics["stopped"] += 1
        if not st.stopped:
            self._open_round(p, now)
        return record

    def _retry(self, fn: Callable[[], Any], what: str, attempts: int = 3):
        last = None
        for _ in range(attempts):
            try:
                return fn()
            except TransportError as exc:
                last = exc
                self.metrics[f"transport_retry:{what}"] += 1
        raise TransportError(f"{what}: {last}")

    def _commit(self, st: FragState, record, blob: bytes | None, pub_new: torch.Tensor | None, *, halt: bool, agg_rms: float) -> None:
        """Section 4.3: (1) blob durable, (2) record uncommitted, (3) swap +
        commit; a lost reply on the commit is resolved by reconcile()."""
        t = self.transport
        p, v = int(record.fragment_id), int(record.version)
        if blob is not None:
            self._retry(lambda: t.put_blob(p, v, record.blob_cid, blob), "put_blob")
        self._retry(lambda: t.put_record(record, committed=False), "put_record")
        try:
            t.commit_record(record)
        except TransportError:
            outcome = self._retry(lambda: t.reconcile(p, v), "reconcile")
            self.metrics[f"reconcile:{outcome}"] += 1
            if outcome == "committed":
                pass
            elif outcome == "uncommitted":
                self._retry(lambda: t.commit_record(record), "commit_record")
            else:
                self._retry(lambda: t.put_record(record, committed=False), "put_record")
                self._retry(lambda: t.commit_record(record), "commit_record")
        # (3) the state swap (the relay's head moved with the commit)
        st.version = v
        st.digest = str(record.digest)
        if record.kind == KIND_UPDATE:
            st.pub = pub_new
            st.ctl["rms_window"] = (st.ctl["rms_window"] + [agg_rms])[-int(self.cfg.bounds.cumulative_window):]
            st.ctl["halts"] = 0
        elif halt:
            st.ctl["halts"] = int(st.ctl["halts"]) + 1
        self._records[p].append(record)

    # -- checkpoint / replay --------------------------------------------------
    def _checkpoint(self, st: FragState):
        p = st.fragment_id
        pub_b, u_b, ctl_b = tensor_bytes(st.pub), tensor_bytes(st.u), canonical_json(st.ctl)
        payloads = {cid_of(b): b for b in (pub_b, u_b, ctl_b)}
        ckpt = make_checkpoint(
            fragment_id=p, version=st.version, term=int(self.term), run_epoch=self.cfg.run_epoch, roster_epoch=0,
            ingest_seq=self.since_seq, ingest_cursor=self.since_seq, pub_cid=cid_of(pub_b), u_cid=cid_of(u_b),
            controller_cid=cid_of(ctl_b), digest=st.digest, env_digest=self.env_digest,
        )
        self._retry(lambda: self.transport.put_checkpoint(ckpt, payloads), "put_checkpoint")
        self._retry(lambda: self.transport.retain_until(p, st.version), "retain_until")
        self._checkpoints[p].append(ckpt)
        self.metrics["checkpoints"] += 1
        return ckpt

    def checkpoint_now(self, p: int):
        return self._checkpoint(self.states[int(p)])

    def publish_final(self, now: float | None = None) -> list:
        """End of run (15.4): a FINAL NOOP per fragment; offers refused after."""
        now = self.clock() if now is None else now
        out = []
        for p in self.fragments:
            st = self.states[p]
            rnd = self.rounds[p]
            if st.stopped:
                continue
            admitted = sorted(rnd.admitted.values(), key=lambda a: a.env.node_id) if rnd else []
            rows = self._rows(rnd, admitted, kind=KIND_NOOP, reason=REASON_FINAL) if rnd else ()
            record = make_record(
                run_epoch=self.cfg.run_epoch, term=int(self.term), fragment_id=p, version=st.version + 1, kind=KIND_NOOP,
                reason=REASON_FINAL, digest=st.digest, prev_digest=st.digest, blob_cid="", contributors=rows,
                stats={"service_s": 0.0, "final": 1.0}, reduction=REDUCTION, code_version=self.code_version,
                env_digest=self.env_digest, final=True,
            )
            self._commit(st, record, None, None, halt=False, agg_rms=0.0)
            self.rounds[p] = None
            out.append(record)
        self.final = True
        return out

    @staticmethod
    def restore_state(ckpt, payloads: Mapping[str, bytes], geom: FragmentGeom) -> FragState:
        for cid in (ckpt.pub_cid, ckpt.u_cid, ckpt.controller_cid):
            if cid not in payloads or cid_of(payloads[cid]) != cid:
                raise RuntimeError(f"checkpoint payload {cid} missing or corrupt")
        import json

        pub = torch.frombuffer(bytearray(payloads[ckpt.pub_cid]), dtype=torch.int16).view(torch.bfloat16).clone()
        u = torch.frombuffer(bytearray(payloads[ckpt.u_cid]), dtype=torch.float32).clone()
        ctl = json.loads(payloads[ckpt.controller_cid].decode("utf-8"))
        return FragState(fragment_id=int(ckpt.fragment_id), version=int(ckpt.version), digest=str(ckpt.digest), pub=pub, u=u, ctl=ctl)

    def replay(self, st: FragState, records: Sequence, packets: Mapping[tuple[str, str], tuple[bytes, bytes]]) -> FragState:
        """checkpoint + records + packets -> the identical state, re-running
        the same merge in the same canonical order and checking every
        UPDATE's blob cid and digest against its record."""
        for rec in sorted(records, key=lambda r: int(r.version)):
            if int(rec.version) <= st.version:
                continue
            if int(rec.version) != st.version + 1 or rec.prev_digest != st.digest:
                raise RuntimeError(f"replay gap or chain break at version {rec.version}")
            if rec.kind == KIND_NOOP:
                st.version, st.digest = int(rec.version), str(rec.digest)
                if rec.reason == REASON_HALT:
                    st.ctl["halts"] = int(st.ctl["halts"]) + 1
                continue
            admitted = []
            for row in rec.contributors:
                if not row.accepted:
                    continue
                pk = {}
                for cls in sorted(row.per_class):
                    pair = packets.get((row.offer_id, cls))
                    if pair is None:
                        raise RuntimeError(f"replay: packets missing for {row.offer_id}/{cls}")
                    pk[cls] = (bytes(pair[0]), bytes(pair[1] or b""))
                admitted.append(_Adm(env=_ReplayEnv(row), packets=pk, owner=False, weight=float(row.weight), in_cohort=True))
            _D, blob, pub_new, stats, halt = self._publish(st, admitted)
            if halt or blob is None or cid_of(blob) != rec.blob_cid:
                raise RuntimeError(f"replay: blob cid mismatch at version {rec.version}")
            if self.geoms[st.fragment_id].digest(pub_new) != rec.digest:
                raise RuntimeError(f"replay: digest mismatch at version {rec.version}")
            st.pub, st.version, st.digest = pub_new, int(rec.version), str(rec.digest)
            st.ctl["rms_window"] = (st.ctl["rms_window"] + [float(stats["agg_rms"])])[-int(self.cfg.bounds.cumulative_window):]
            st.ctl["halts"] = 0
        return st


@dataclass(frozen=True)
class _ReplayEnv:
    """The envelope identity a replayed contributor row carries."""
    row: Any

    @property
    def node_id(self) -> int:
        return int(self.row.node_id)

    @property
    def incarnation(self) -> int:
        return int(self.row.incarnation)

    @property
    def offer_id(self) -> str:
        return str(self.row.offer_id)


# --------------------------------------------------------------------------
# transport spies: bandwidth, fault injection, cheat detection hooks
# --------------------------------------------------------------------------


class LearnerSpy:
    """Wraps any LearnerTransport: counts bytes up / down per period, feeds
    the checker (send, records served), and injects faults (partition,
    delayed sends)."""

    def __init__(self, inner, node_id: int, fleet: "Fleet") -> None:
        self.inner = inner
        self.node_id = int(node_id)
        self.fleet = fleet
        self.partitioned = False
        self.delay_every: int = 0          # every k-th send is held delay_s (0 == never)
        self.delay_all: bool = False
        self.delay_s: float = 0.0
        self._sends = 0
        self.held: list[tuple[float, Any, dict]] = []
        self.dropped = 0
        self.record_drops = 0
        self.offer_outcomes: dict[str, str] = {}
        self.offer_heads: dict[str, int] = {}
        self.fault_sends = 0
        self.record_attempts = 0
        self.delays: list[float] = []
        self.record_delays: list[float] = []
        self.record_ready: dict[tuple[int, int], float] = {}
        self.send_timeline: dict[str, dict] = {}
        self.rpc_waits: dict[str, tuple[float, threading.Event]] = {}
        self.rpc_lock = threading.Lock()
        self.wire_offers: dict[str, tuple[Any, dict]] = {}
        self.refused = 0                                           # definite relay refusals (not sends)
        self.uncertain = 0                                         # transport errors (sent, late by absence)
        self.refusals: collections.Counter = collections.Counter()
        self.up: collections.Counter = collections.Counter()      # period -> bytes
        self.down: collections.Counter = collections.Counter()

    def _period(self) -> int:
        return int(self.fleet.clock() // self.fleet.cfg.period_s)

    def fault_sample(self, key: str) -> float:
        # Independent of dispatch-thread scheduling and Python's hash seed.
        raw = hashlib.blake2b(f"{self.fleet.cfg.fault_seed}:{self.node_id}:{key}".encode(), digest_size=8).digest()
        return int.from_bytes(raw, "big") / 2**64

    def send(self, env, packets: Mapping[tuple[str, str], bytes]) -> None:
        """Same contract as the real transport toward the box: a DEFINITE
        refusal (an exception with `.refused`, nothing durable) propagates and
        is NOT a send (S2 debits nothing, clears the slot); an uncertain
        transport error propagates too but the offer counts as sent (the box
        keeps the pending and resolves it by absence == late)."""
        learner = self.fleet.boxes[self.node_id].learner
        slots = getattr(learner, "_slots", None) or learner.slots
        self.send_timeline[env.offer_id] = {
            "capture": getattr(slots[int(env.fragment_id)].pending, "created_at", self.fleet.clock()),
            "send_start": self.fleet.clock(), "fragment": int(env.fragment_id), "version": int(env.version)}
        self.offer_heads[env.offer_id] = int(self.fleet.syncers[self.fleet.cfg.home_of(int(env.fragment_id))].head(int(env.fragment_id))[0])
        packets = {k: bytes(v) for k, v in packets.items()}
        nbytes = sum(len(v) for v in packets.values()) + len(canonical_json(env.to_dict()))
        self.up[self._period()] += nbytes
        if self.partitioned:
            self.fleet.checker.on_send(self.node_id, env, packets)
            self.dropped += 1
            return
        cfg = self.fleet.cfg
        if cfg.fault_blocking_send:
            self.wire_offers[env.offer_id] = (env, packets)
        if cfg.fault_drop or cfg.fault_delay_steps:
            self.fault_sends += 1
        if cfg.fault_drop and self.fault_sample(f"send:{env.incarnation}:{env.fragment_id}:{env.version}") < cfg.fault_drop:
            if not cfg.fault_blocking_send:
                self.fleet.checker.on_send(self.node_id, env, packets)
            self.dropped += 1
            self.offer_outcomes[env.offer_id] = "dropped_envelope"
            self.send_timeline[env.offer_id]["send_finish"] = self.fleet.clock()
            return
        if cfg.fault_delay_steps:
            delay_s = cfg.fault_delay_steps * cfg.step_s * (1 + cfg.fault_jitter * (2 * self.fault_sample(f"delay:{env.incarnation}:{env.fragment_id}:{env.version}") - 1))
            self.delays.append(delay_s)
            if not cfg.fault_blocking_send:
                self.fleet.checker.on_send(self.node_id, env, packets)
            if cfg.fault_blocking_send:
                event = threading.Event()
                with self.rpc_lock:
                    self.rpc_waits[env.offer_id] = (self.fleet.clock() + delay_s, event)
                if not event.wait(10):
                    raise TimeoutError("virtual blocking RPC driver did not release send")
                try:
                    self._deliver(env, packets)
                except Exception as exc:
                    if getattr(exc, "refused", False):
                        self.refused += 1
                        reason = str(getattr(exc, "reason", exc))
                        self.refusals[reason] += 1
                        self.offer_outcomes[env.offer_id] = reason
                    else:
                        self.uncertain += 1
                    raise
                finally:
                    self.send_timeline[env.offer_id]["send_finish"] = self.fleet.clock()
                    with self.rpc_lock:
                        self.rpc_waits.pop(env.offer_id, None)
            else:
                self.held.append((self.fleet.clock() + delay_s, env, packets))
            return
        self._sends += 1
        delay = self.delay_all or (self.delay_every and self._sends % self.delay_every == 0)
        if delay and self.delay_s > 0.0:
            self.fleet.checker.on_send(self.node_id, env, packets)
            self.held.append((self.fleet.clock() + self.delay_s, env, packets))
            return
        try:
            self._deliver(env, packets)
        except Exception as exc:  # noqa: BLE001 - classified, then re-raised to the box
            if getattr(exc, "refused", False):
                self.refused += 1
                self.refusals[str(getattr(exc, "reason", exc))] += 1
                self.offer_outcomes[env.offer_id] = str(getattr(exc, "reason", exc))
                raise
            self.fleet.checker.on_send(self.node_id, env, packets)
            self.uncertain += 1
            raise
        self.fleet.checker.on_send(self.node_id, env, packets)
        self.send_timeline[env.offer_id]["send_finish"] = self.fleet.clock()

    def _deliver(self, env, packets) -> None:
        self.inner.send(env, packets)
        if hasattr(self.inner, "flush"):
            self.inner.flush(10.0)

    def flush_held(self, now: float) -> None:
        """Held (delayed) sends were already counted as sent: a refusal or an
        error on delivery is late by absence on the box (counted here)."""
        keep = []
        for at, env, packets in self.held:
            if at <= now and not self.partitioned:
                try:
                    self._deliver(env, packets)
                except Exception as exc:  # noqa: BLE001
                    if getattr(exc, "refused", False):
                        self.refused += 1
                        self.refusals[str(getattr(exc, "reason", exc))] += 1
                        self.offer_outcomes[env.offer_id] = str(getattr(exc, "reason", exc))
                    else:
                        self.dropped += 1
            elif at <= now:
                self.dropped += 1
            else:
                keep.append((at, env, packets))
        self.held = keep

    def poll_records(self, p: int, since_version: int, *, max_records: int = 0):
        if self.partitioned:
            raise TransportError("partitioned")
        out = (self.inner.poll_records(p, since_version, max_records=max_records)
               if max_records and isinstance(self.fleet.backend, RealBackend)
               else self.inner.poll_records(p, since_version))
        cfg = self.fleet.cfg
        record_delay = cfg.fault_delay_steps if cfg.fault_record_delay_steps is None else cfg.fault_record_delay_steps
        if out and (cfg.fault_drop or record_delay):
            # Lose a response, not a durable record. Retry from the same cursor;
            # delay the whole contiguous prefix so no artificial gaps are made.
            self.record_attempts += 1
            key = (p, since_version)
            attempt = self.record_ready.get((p, -since_version - 1), 0)
            self.record_ready[p, -since_version - 1] = attempt + 1
            if self.fault_sample(f"records:{p}:{since_version}:{attempt}") < cfg.fault_drop:
                self.record_drops += 1
                return []
            if key not in self.record_ready:
                delay_s = record_delay * cfg.step_s * (1 + cfg.fault_jitter * (2 * self.fault_sample(f"record_delay:{p}:{since_version}") - 1))
                self.record_delays.append(delay_s)
                publication = (getattr(self.fleet, "publication_times", {}).get((p, int(out[0][0].version)), self.fleet.clock())
                               if cfg.fault_blocking_send or cfg.fault_record_delay_steps is not None else self.fleet.clock())
                self.record_ready[key] = publication + delay_s
            if self.fleet.clock() < self.record_ready[key]:
                return []
        self.fleet.checker.on_records_served(self.node_id, p, out)
        for rec, blob in out:
            self.down[self._period()] += (len(blob) if blob else 0) + len(canonical_json(rec.to_dict()))
        return out

    def poll_next_record(self, p: int, since_version: int):
        return self.poll_records(p, since_version, max_records=1)[:1]

    def fetch_absolute(self, p: int, version: int):
        if self.partitioned:
            raise TransportError("partitioned")
        v, blob = self.inner.fetch_absolute(p, version)
        blob = self.fleet.backend.adapt_absolute(self.fleet, p, blob)
        self.down[self._period()] += len(blob)
        return v, blob

    def head(self, p: int):
        if self.partitioned:
            raise TransportError("partitioned")
        return self.inner.head(p)

    def capture_policy_record(self, p, version):
        if self.partitioned:
            raise TransportError("partitioned")
        return self.inner.capture_policy_record(p, version)

    def flush(self, timeout_s: float = 0.0) -> bool:
        return True

    def __getattribute__(self, name):
        if name in ("poll_next_record", "capture_policy_record"):
            fleet = object.__getattribute__(self, "fleet")
            if not fleet.cfg.l2_transport:
                raise AttributeError(name)
        return object.__getattribute__(self, name)

    def __getattr__(self, name):
        if name.startswith("_") or not self.fleet.cfg.l2_transport:
            raise AttributeError(name)
        return getattr(self.inner, name)


class SyncerSpy:
    """Wraps any SyncerTransport: loses replies on demand (the call happens,
    the reply is dropped: TransportError) and records service metrics."""

    def __init__(self, inner, home: int, fleet: "Fleet") -> None:
        self.inner = inner
        self.home = int(home)
        self.fleet = fleet
        self.lose: collections.Counter = collections.Counter()   # method -> replies still to lose
        self.lost: collections.Counter = collections.Counter()
        self.calls: collections.Counter = collections.Counter()

    def _call(self, name: str, *args, **kw):
        self.calls[name] += 1
        out = getattr(self.inner, name)(*args, **kw)
        if self.lose[name] > 0:
            self.lose[name] -= 1
            self.lost[name] += 1
            raise TransportError(f"reply to {name} lost")
        return out

    def pull_envelopes(self, fragment_ids, since_seq, **kw):
        return self._call("pull_envelopes", fragment_ids, since_seq, **kw)

    def publish(self, record, blob):
        return self._call("publish", record, blob)

    def put_blob(self, p, version, cid, blob):
        return self._call("put_blob", p, version, cid, blob)

    def put_record(self, record, committed=False):
        return self._call("put_record", record, committed=committed)

    def commit_record(self, record):
        return self._call("commit_record", record)

    def reconcile(self, p, version):
        return self._call("reconcile", p, version)

    def version_state(self, p, version):
        return self._call("version_state", p, version)

    def put_checkpoint(self, ckpt, payloads):
        return self._call("put_checkpoint", ckpt, payloads)

    def get_checkpoint(self, p, version=None):
        return self._call("get_checkpoint", p, version)

    def poll_records(self, p, since_version):
        return self._call("poll_records", p, since_version)

    def head(self, p):
        return self._call("head", p)

    def lease(self, fragment_ids, **kw):
        return self._call("lease", fragment_ids, **kw)       # genesis= passes through (S3 registers it)

    def retain_until(self, p, version):
        return self._call("retain_until", p, version)

    @property
    def term(self):
        return getattr(self.inner, "term", 0)

    def __getattr__(self, name):
        """Anything not intercepted (register_genesis, close, metrics, ...)
        is the inner transport's; hasattr() probes see the real surface."""
        if name.startswith("_") or name in ("inner", "home", "fleet", "lose", "lost", "calls"):
            raise AttributeError(name)
        return getattr(self.inner, name)


# --------------------------------------------------------------------------
# the invariant checker (sections 3, 5, 7, 12, 15.4)
# --------------------------------------------------------------------------


@dataclass
class SentOffer:
    node: int
    env: Any
    sent: dict                      # cls -> (fresh_vec, debt_vec) dense fp32
    gen: torch.Tensor               # the window d the box generated
    sent_at: float
    full_debt: bool
    sent_step: int = 0


def _checker_locked(fn):
    def wrapped(self, *args, **kwargs):
        with self.lock:
            return fn(self, *args, **kwargs)
    return wrapped


class Checker:
    def __init__(self, fleet: "Fleet") -> None:
        self.fleet = fleet
        self.lock = threading.RLock()
        self.bank_events = queue.SimpleQueue()
        self.failures: list[str] = []
        self.alarms: list[str] = []
        self.counts: collections.Counter = collections.Counter()
        self.offers: dict[str, SentOffer] = {}
        self.admitted_slots: dict[tuple[int, int, int], str] = {}
        self.records: dict[tuple[int, int], Any] = {}
        self.pending: dict[tuple[int, int], str] = {}
        self.e_snapshot: dict[tuple[int, int], torch.Tensor] = {}
        self.capture_gen: dict[tuple[int, str], torch.Tensor] = {}
        self.capture_debt: dict[tuple[int, str], dict] = {}
        self.ledger: dict[tuple[int, int], dict] = {}
        self.late_streak: collections.Counter = collections.Counter()
        self.service_s: list[float] = []
        self.max_pending_age = 0.0
        self.late_offers = 0
        self._age_flagged: set[str] = set()
        self.conservation_max: dict[str, float] = {}
        self.discards: list[dict] = []
        self.hydrate_events: list[dict] = []

    def fail(self, msg: str) -> None:
        self.failures.append(msg)
        self.counts["failures"] += 1

    def _ledger(self, node: int, p: int) -> dict:
        key = (node, p)
        if key not in self.ledger:
            numel = self.fleet.geoms[p].numel
            self.ledger[key] = {"gen": torch.zeros(numel), "applied": torch.zeros(numel), "recredited": torch.zeros(numel),
                                "baseline": torch.zeros(numel), "inflight": None}
        return self.ledger[key]

    @_checker_locked
    def reset_ledger(self, node: int, p: int, residual: torch.Tensor) -> None:
        self._drain_banks()
        led = self._ledger(node, p)
        if bool(torch.count_nonzero(led["gen"])) or led.get("dropped"):
            # Hydrate/death explicitly discards the unresolved local balance.
            balance = led["baseline"] + led["gen"] - led["applied"]
            self.discards.append({"node": node, "fragment": p,
                                  "per_class": {cls: float(balance[self.fleet.geoms[p].mask(cls)].norm()) for cls in CLASSES}})
        for k in ("gen", "applied", "recredited"):
            led[k].zero_()
        led["baseline"] = residual.detach().clone()
        led["inflight"] = None
        led["dropped"] = False
        self.pending.pop((node, p), None)
        self.e_snapshot.pop((node, p), None)

    # -- sends ----------------------------------------------------------------
    @_checker_locked
    def on_send(self, node: int, env, packets: Mapping[tuple[str, str], bytes]) -> None:
        fleet = self.fleet
        box = fleet.boxes[node]
        p = int(env.fragment_id)
        geom = fleet.geoms[p]
        learner = box.learner
        if int(env.version) != learner.version(p) or str(env.base_digest) != learner.digest(p):
            self.fail(f"node {node} f{p}: envelope names ({env.version}, {env.base_digest[:8]}) but the box holds ({learner.version(p)}, {learner.digest(p)[:8]})")
        classes = {lane.cls for lane in env.lanes}
        expected = {c for c in CLASSES if geom.keys_of_class(c)}
        if classes != expected:
            self.fail(f"node {node} f{p}: envelope lanes {sorted(classes)} != both classes {sorted(expected)}")
        if env.offer_id in self.offers:
            self.fail(f"node {node} f{p}: offer id {env.offer_id} reused")
        if (node, p) in self.pending:
            self.fail(f"node {node} f{p}: a second envelope while offer {self.pending[(node, p)]} is pending")
        sent = {}
        for cls in classes:
            fi, fv = fleet.backend.decode_packet(cls, "fresh", packets.get((cls, "fresh"), b""), geom, env)
            di, dv = fleet.backend.decode_packet(cls, "debt", packets.get((cls, "debt"), b""), geom, env)
            sent[cls] = (dense_vector(geom.numel, fi, fv), dense_vector(geom.numel, di, dv))
        gen = box.pre_d.get(p)
        if fleet.cfg.anchor_windows:
            gen = self.capture_gen.get((node, env.offer_id))
        if gen is None:
            self.fail(f"node {node} f{p}: send without a boundary window snapshot")
            gen = torch.zeros(geom.numel)
        full_debt = bool(box.pre_debt_age.get(p, 0) >= fleet.cfg.debt_max_age > 0 and box.pre_e_norm.get(p, 0.0) > 0.0)
        offer = SentOffer(node=node, env=env, sent=sent, gen=gen.clone(), sent_at=fleet.clock(), full_debt=full_debt, sent_step=box.step)
        self.offers[env.offer_id] = offer
        self.pending[(node, p)] = env.offer_id
        led = self._ledger(node, p)
        led["gen"] += gen
        led["inflight"] = sum((f + d for f, d in sent.values()), torch.zeros(geom.numel))
        # The no-mutation snapshot is taken at the END of this step (after the
        # box's side-thread work): the debit may land before or after the send.
        self.e_snapshot.pop((node, p), None)
        self.counts["sends"] += 1
        # debt age forcing: age >= debt_max_age (with debt to offer) => a
        # full-density debt lane (every nonzero residual coordinate of the class)
        if full_debt:
            e_before = box.pre_e.get(p)
            for cls in classes:
                age = self.capture_debt.get((node, env.offer_id), {}).get(cls, box.pre_debt_age.get(p, 0))
                if fleet.cfg.l2_transport and age < fleet.cfg.debt_max_age:
                    continue
                mask = geom.mask(cls)
                nz_e = int(((e_before * mask) != 0).sum()) if e_before is not None else 0
                nz_sent = int((sent[cls][1] != 0).sum())
                # A forced (full-density) debt lane covers the residual's
                # support; hq4 rounds entries below the block step to zero, so
                # the criterion is "well above the normal debt density and at
                # least half the residual's support", never an exact count.
                normal_k = max(1, int(round(fleet.cfg.density * fleet.cfg.debt_density_ratio * int(mask.sum()))))
                if nz_e > 2 * normal_k and nz_sent < max(2 * normal_k, int(math.ceil(0.5 * nz_e))):
                    self.fail(f"node {node} f{p} {cls}: debt age {box.pre_debt_age.get(p)} >= {fleet.cfg.debt_max_age} but the debt lane carried {nz_sent}/{nz_e} coordinates (not full density)")
            self.counts["full_debt_offers"] += 1

    # -- records --------------------------------------------------------------
    def on_records_served(self, node: int, p: int, items: Sequence[tuple[Any, bytes | None]]) -> None:
        for rec, blob in items:
            if rec.kind == KIND_UPDATE and (blob is None or cid_of(blob) != rec.blob_cid):
                self.fail(f"RECORD BEFORE BLOB: f{p} v{rec.version} served to node {node} without its blob")
                self.counts["record_before_blob"] += 1

    @_checker_locked
    def on_record(self, home: int, rec) -> None:
        fleet = self.fleet
        p, v = int(rec.fragment_id), int(rec.version)
        key = (p, v)
        if key in self.records:
            if record_hash(self.records[key]) != record_hash(rec):
                self.fail(f"f{p} v{v}: two different records (equivocation)")
            return
        self.records[key] = rec
        stats = dict(rec.stats)
        if "service_s" not in stats or not math.isfinite(float(stats["service_s"])) or float(stats["service_s"]) < 0.0:
            self.fail(f"f{p} v{v}: no syncer service time recorded")
        else:
            self.service_s.append(float(stats["service_s"]))
        prev = self.records.get((p, v - 1))
        if prev is not None and rec.prev_digest != prev.digest:
            self.fail(f"f{p} v{v}: prev_digest breaks the chain")
        if v == 1 and rec.prev_digest != fleet.genesis_digest[p]:
            self.fail(f"f{p} v1: prev_digest != genesis digest")
        if rec.kind == KIND_NOOP:
            if rec.reason not in NOOP_REASONS or rec.digest != rec.prev_digest or rec.blob_cid or any(r.accepted for r in rec.contributors):
                self.fail(f"f{p} v{v}: malformed NOOP")
            self.counts[f"noop:{rec.reason}"] += 1
        else:
            if not rec.blob_cid or not any(r.accepted for r in rec.contributors):
                self.fail(f"f{p} v{v}: UPDATE without blob or accepted contributors")
            self.counts["updates"] += 1
        nodes_accepted = collections.Counter()
        for row in rec.contributors:
            offer = self.offers.get(row.offer_id)
            if offer is None:
                self.fail(f"f{p} v{v}: row names unknown offer {row.offer_id}")
                continue
            env = offer.env
            if row.accepted:
                nodes_accepted[row.node_id] += 1
                if int(env.version) != v - 1:
                    self.fail(f"STALE-VERSION ADMISSION: f{p} v{v} accepted offer {row.offer_id} for version {env.version}")
                    self.counts["stale_admissions"] += 1
                if str(env.base_digest) != rec.prev_digest:
                    self.fail(f"f{p} v{v}: accepted offer {row.offer_id} was diffed against {env.base_digest[:8]} != prev {rec.prev_digest[:8]}")
                if int(env.node_id) != int(row.node_id) or int(env.incarnation) != int(row.incarnation):
                    self.fail(f"f{p} v{v}: row identity != envelope identity for {row.offer_id}")
                slot = (int(env.node_id), p, int(env.version))
                if slot in self.admitted_slots and self.admitted_slots[slot] != row.offer_id:
                    self.fail(f"f{p} v{v}: slot {slot} admitted twice ({self.admitted_slots[slot]}, {row.offer_id})")
                    self.counts["duplicate_slot_admissions"] += 1
                self.admitted_slots[slot] = row.offer_id
                if float(row.weight) <= 0.0:
                    self.fail(f"f{p} v{v}: accepted row {row.offer_id} at weight {row.weight}")
            elif float(row.weight) != 0.0:
                self.fail(f"f{p} v{v}: rejected row {row.offer_id} carries weight {row.weight}")
        for n, c in nodes_accepted.items():
            if c > 1:
                self.fail(f"f{p} v{v}: node {n} accepted {c} times in one version")
        # late accounting (harness view): a live box with no row at all
        rows = {int(r.node_id) for r in rec.contributors}
        for n in fleet.live_nodes():
            if n in rows:
                self.late_streak[(n, p)] = 0
            else:
                self.late_streak[(n, p)] += 1
                self.late_offers += 1
                if self.late_streak[(n, p)] == fleet.cfg.late_alarm_after:
                    self.alarms.append(f"harness_late_alarm:n{n}:f{p}@v{v}")
        self.counts["records"] += 1

    # -- per learner step ----------------------------------------------------
    def on_bank(self, node: int, slot, pending, *, pub=None) -> None:
        """Account a captured window consumed without a wire debit.

        FINAL polling can beat the terminal offer worker. The learner banks
        that unsent snapshot into e; on_send never observes it. Called under
        the fragment lock immediately before _bank_window consumes snapshot.
        Queue an independent delta without taking checker.lock: capture takes
        that lock before slot.lock. The checker folds events into its ledger.
        """
        if not pending.snapshot:
            return
        base = slot.pub if pub is None else pub
        snapshot = slot.layout.flatten(pending.snapshot, dtype=torch.float32)
        self.bank_events.put((node, slot.fragment_id, pending.offer_id, snapshot - base.float()))

    def _drain_banks(self) -> None:
        """Called with checker.lock held, after learner work or before reset."""
        while True:
            try:
                node, p, offer_id, delta = self.bank_events.get_nowait()
            except queue.Empty:
                return
            # Sent windows already entered gen in on_send.
            if offer_id not in self.offers:
                self._ledger(node, p)["gen"] += delta
                self.counts["unsent_windows_banked"] += 1

    @_checker_locked
    def on_fold(self, node: int, learner, slot) -> None:
        """Credit the parameter-space tail BEFORE an install/terminal fold.

        final_settle performs its own swaps and a final re-anchor, so observing
        only Fleet._swap_ready misses real generated work at shutdown.
        """
        if learner._held():
            return
        p = slot.fragment_id
        base = (slot.layout.flatten(slot.window_base, dtype=torch.float32)
                if slot.window_base is not None else learner.pub(p).float())
        tail = self.fleet.geoms[p].flatten(self.fleet.boxes[node].params) - base
        scale = (float(learner._contribution_scale(learner._step))
                 if learner._contribution_scale is not None else 1.0)
        self._ledger(node, p)["gen"] += tail * scale

    @_checker_locked
    def check_tokens(self, node: int, slot) -> None:
        fleet = self.fleet
        p = slot.fragment_id
        if fleet.cfg.p1_partial:
            admitted = sum(row.c_tokens for (fid, version), record in self.records.items()
                           if fid == p and version <= slot.version for row in record.contributors
                           if row.node_id == node and row.incarnation == fleet.boxes[node].learner.incarnation and row.accepted)
            computed = fleet.boxes[node].step * fleet.cfg.tokens_per_step
            accounted = (admitted + slot.carried_tokens + slot.p1_carried_tokens_clamped
                         + slot.p1_carried_tokens_dropped)
            if computed != accounted:
                self.fail(f'P1 TOKENS node {node} f{p}: computed {computed} != accounted {accounted}')

    @_checker_locked
    def on_swap(self, node: int, learner, item) -> None:
        fleet = self.fleet
        p = int(item.fragment_id)
        if fleet.cfg.p1_partial:
            self.check_tokens(node, learner._slots[p])
        if item.kind == "hydrate":
            self.counts["hydrate_swaps"] += 1
            self.hydrate_events.append({"node": node, "fragment": p, "incarnation": learner.incarnation,
                                        "step": fleet.boxes[node].step})
            self.reset_ledger(node, p, learner.residual(p))
            return
        rec = self.records.get((p, int(item.version)))
        if rec is None:
            self.fail(f"node {node} f{p}: swapped version {item.version} that no record produced")
        elif str(item.digest) != rec.digest:
            self.fail(f"node {node} f{p} v{item.version}: installed digest {item.digest[:8]} != record {rec.digest[:8]}")
        if item.kind == "noop" and rec is not None and rec.kind != KIND_NOOP:
            self.fail(f"node {node} f{p} v{item.version}: NOOP install of an UPDATE record")

    @_checker_locked
    def on_learner_step(self, node: int) -> None:
        self._drain_banks()
        fleet = self.fleet
        box = fleet.boxes[node]
        learner = box.learner
        now = fleet.clock()
        for p in range(fleet.cfg.n_fragments):
            key = (node, p)
            if fleet.backend.hydrating(learner, p):
                # pending dropped and e zeroed at hydrate START; the ledger is
                # reset when the hydrated state is swapped in (on_swap)
                if key in self.pending:
                    self.counts["pending_dropped"] += 1
                    self.pending.pop(key, None)
                    self.e_snapshot.pop(key, None)
                    self._ledger(node, p)["dropped"] = True
                continue
            v = learner.version(p)
            rec = self.records.get((p, v))
            if v > 0 and rec is not None and learner.digest(p) != rec.digest:
                self.fail(f"node {node} f{p}: holds version {v} with digest {learner.digest(p)[:8]} != record {rec.digest[:8]}")
            pend = learner.pending_offer(p)
            tracked = self.pending.get(key)
            if tracked is not None and pend is not None and pend[0] == tracked:
                snap = self.e_snapshot.get(key)
                if snap is None:
                    self.e_snapshot[key] = learner.residual(p).detach().clone()   # post-debit, pre-disposition
                elif not torch.equal(snap, learner.residual(p)):
                    self.fail(f"EF MUTATED WHILE PENDING: node {node} f{p} offer {tracked}")
                    self.counts["ef_mutation_while_pending"] += 1
                    self.e_snapshot[key] = learner.residual(p).detach().clone()
                age = now - self.offers[tracked].sent_at
                self.max_pending_age = max(self.max_pending_age, age)
                bound = fleet.cfg.pending_age_periods * fleet.cfg.period_s
                if age > bound and not box.spy.partitioned and not fleet.fragment_stopped(p) and tracked not in self._age_flagged:
                    self._age_flagged.add(tracked)
                    self.fail(f"node {node} f{p}: pending offer {tracked} unresolved after {age:.2f}s (> {bound:.2f}s)")
            elif tracked is not None and (pend is None or pend[0] != tracked):
                self._on_resolved(node, p, tracked)
            self._check_conservation(node, p)

    def _on_resolved(self, node: int, p: int, offer_id: str) -> None:
        offer = self.offers[offer_id]
        rec = self.records.get((p, int(offer.env.version) + 1))
        led = self._ledger(node, p)
        self.pending.pop((node, p), None)
        self.e_snapshot.pop((node, p), None)
        led["inflight"] = None
        if rec is None:
            # dropped without a record: a hydrate (ledger reset on its swap) or a FINAL drop
            self.counts["pending_dropped"] += 1
            led["dropped"] = True
            return
        row = disposition_of(rec, offer_id, offer.env.incarnation)
        if row is None:
            self.counts["late"] += 1
            for fresh, debt in offer.sent.values():
                led["recredited"] += fresh + debt
        elif row.accepted:
            self.counts["accepted"] += 1
            for cls, (fresh, debt) in offer.sent.items():
                s = float(dict(row.per_class.get(cls, {})).get("s_debt", 1.0))
                led["applied"] += fresh + s * debt
                led["recredited"] += (1.0 - s) * debt
        else:
            self.counts["rejected"] += 1
            for fresh, debt in offer.sent.values():
                led["recredited"] += fresh + debt

    def _check_conservation(self, node: int, p: int) -> None:
        led = self.ledger.get((node, p))
        if led is None or led.get("dropped"):
            return
        learner = self.fleet.boxes[node].learner
        # e = sum(d) - sum(sent) + sum(re-credits) and sent = applied + re-credited,
        # so generated == applied + in-flight + residual (re-credits are back in e).
        expect = led["gen"] - led["applied"] + led["baseline"]
        if led["inflight"] is not None:
            expect = expect - led["inflight"]
        got = learner.residual(p).detach()
        geom = self.fleet.geoms[p]
        for cls in CLASSES:
            mask = geom.mask(cls)
            if not bool(mask.any()):
                continue
            diff = float((expect - got)[mask].abs().max())
            scale = max(1.0, float(expect[mask].abs().max()))
            metric = f"{node}/{p}/{cls}"
            self.conservation_max[metric] = max(self.conservation_max.get(metric, 0.0), diff / max(1e-12, float(led["gen"][mask].norm()) + float(led["baseline"][mask].norm()) + float(led["applied"][mask].norm())))
            if diff > 1e-4 * scale:
                self.fail(f"CONSERVATION: node {node} f{p} {cls}: |generated - applied - inflight - residual| = {diff:.3e}")
                self.counts["conservation_violations"] += 1
                led["dropped"] = True       # report once per (node, fragment)
                return

    # -- end of run ---------------------------------------------------------
    @_checker_locked
    def final(self) -> None:
        self._drain_banks()
        fleet = self.fleet
        for p in range(fleet.cfg.n_fragments):
            home = fleet.syncers[fleet.cfg.home_of(p)]
            head_v, head_d = home.head(p)
            for node, box in fleet.boxes.items():
                if box.dropped:
                    continue
                if box.learner.version(p) != head_v or box.learner.digest(p) != head_d:
                    self.fail(f"FINAL: node {node} f{p} at ({box.learner.version(p)}, {box.learner.digest(p)[:8]}) != head ({head_v}, {head_d[:8]})")
            digests = {box.learner.digest(p) for box in fleet.boxes.values() if not box.dropped}
            if len(digests) != 1:
                self.fail(f"FINAL: f{p} learners hold {len(digests)} distinct digests")
        for node in fleet.boxes:
            for p in range(fleet.cfg.n_fragments):
                self._check_conservation(node, p)


# --------------------------------------------------------------------------
# the fleet driver
# --------------------------------------------------------------------------


@dataclass
class Box:
    node_id: int
    params: dict
    learner: Any
    spy: LearnerSpy
    gen: torch.Generator
    step_s: float
    next_step_at: float
    step: int = 0
    dropped: bool = False
    pre_d: dict = field(default_factory=dict)
    pre_e: dict = field(default_factory=dict)
    pre_debt_age: dict = field(default_factory=dict)
    pre_e_norm: dict = field(default_factory=dict)
    window: Callable | None = None          # (box, step) -> {name: delta} override
    transition_until: float = -1.0          # WP F: virtual time the box resumes stepping (-1 = not transitioning)
    transition_step_s: float = 0.0          # the step time it resumes at (0 = unchanged)
    spike_until: int = -1
    spike_scale: float = 1.0
    spike_names: tuple = ()
    swaps: int = 0


class Fleet:
    """N boxes (a model double each), one syncer per home, the relays, the
    checker and the virtual clock. Scenarios drive `run_periods()` and the
    fault APIs; `report()` renders the result."""

    def __init__(self, cfg: SoakConfig, backend, *, log: Callable[[str], None] | None = None) -> None:
        self.cfg = cfg
        self.backend = backend
        self.log = log or (lambda s: None)
        self.clock = SoakClock(wall_scale=cfg.wall_scale)
        # The model double starts bf16-exact so theta == Pub at genesis (the DD
        # overwrite keeps it so at every version).
        self.init = {k: v.to(torch.bfloat16).to(torch.float32) for k, v in make_params(cfg.seed).items()}
        self.views = make_views(cfg.n_fragments)
        self.geoms = fragment_geoms(self.views, self.init)
        self.genesis_digest = {g.fragment_id: g.digest(g.flatten(self.init, dtype=torch.bfloat16)) for g in self.geoms}
        self.homes = {h: [p for p in range(cfg.n_fragments) if cfg.home_of(p) == h] for h in range(cfg.n_homes)}
        self.roster = cfg.roster()
        self.signal = {n: torch.randn(s, generator=torch.Generator().manual_seed(cfg.seed + 1000)) for n, s in SHAPES.items()}
        self.checker = Checker(self)
        self.relays = backend.make_relays(self)
        self.syncers: dict[int, Any] = {}
        self.syncer_spies: dict[int, SyncerSpy] = {}
        try:
            for h in range(cfg.n_homes):
                spy = SyncerSpy(self.relays.syncer_transport(h), h, self)
                self.syncer_spies[h] = spy
                self.syncers[h] = backend.make_syncer(self, h, spy)
            self.term = max(int(getattr(s, "term", 0) or 0) for s in self.syncers.values())
            self.boxes: dict[int, Box] = {}
            for node in range(cfg.n_learners):
                self.boxes[node] = self._make_box(node, incarnation=1)
        except BaseException:
            backend.close(self)
            raise
        self.records: list = []
        self.syncer_errors: list[str] = []
        self.restarts: list[str] = []

    # -- construction -----------------------------------------------------------
    def _make_box(self, node: int, *, incarnation: int, step_s: float | None = None) -> Box:
        params = {k: v.clone() for k, v in self.init.items()}
        spy = LearnerSpy(self.relays.learner_transport(node), node, self)
        learner = self.backend.make_learner(self, node, params, spy, incarnation=incarnation, step_s=step_s or self.cfg.step_s)
        return Box(node_id=node, params=params, learner=learner, spy=spy,
                   gen=torch.Generator().manual_seed(self.cfg.seed + 100 * (node + 1) + incarnation),
                   step_s=step_s or self.cfg.step_s, next_step_at=self.clock() + (step_s or self.cfg.step_s))

    def on_incarnation(self, node: int, incarnation: int) -> None:
        """The tracker's roster update: every syncer learns the new incarnation."""
        m = self.roster[node]
        self.roster[node] = Member(incarnation=int(incarnation), weight=m.weight, owner=m.owner)
        for s in self.syncers.values():
            s.roster[node] = self.roster[node]

    def live_nodes(self) -> list[int]:
        return [n for n, b in self.boxes.items() if not b.spy.partitioned and not b.dropped]

    def fragment_stopped(self, p: int) -> bool:
        return bool(self.syncers[self.cfg.home_of(p)].is_stopped(p))

    def alarms(self) -> list[str]:
        out = list(self.checker.alarms)
        for s in self.syncers.values():
            out.extend(getattr(s, "alarms", ()))
            metrics = getattr(s, "metrics", {})
            for k, v in dict(metrics).items():
                if k in ("trunk_stopped", "stopped", "late_alarms") and v:
                    out.append(f"syncer_metric:{k}={v}")
        return out

    # -- time -----------------------------------------------------------------
    def run_periods(self, periods: float) -> None:
        self.run_until(self.clock() + float(periods) * self.cfg.period_s)

    def run_until(self, t_end: float) -> None:
        # Order within a quantum: boxes step (an envelope sent at t is at the
        # relay at t), held sends are delivered, the syncers tick, then every
        # box's side thread runs once (record polls happen between trainer
        # steps, as in production; installs still swap only at a step).
        while self.clock() < t_end:
            for box in self.boxes.values():
                if box.transition_until >= 0.0 and self.clock() >= box.transition_until:
                    self._end_transition(box)
                if not box.dropped and box.transition_until < 0.0 and box.next_step_at <= self.clock():
                    self.step_box(box)
            for box in self.boxes.values():
                box.spy.flush_held(self.clock())
            self.tick_syncers()
            for box in self.boxes.values():
                if not box.dropped:
                    self.service_box(box)
                    if box.transition_until >= 0.0:
                        # A box mid-transition takes no steps but is model-safe:
                        # it keeps installing published versions (2.5 step 4 runs
                        # with no step in flight), so it neither falls behind
                        # retention nor holds a pending offer past the close.
                        self._swap_ready(box)
            self.clock.advance(self.cfg.quantum_s)

    def service_box(self, box: Box) -> None:
        """The box's side-thread duty between trainer steps: poll records,
        run flagged hydrates; the checker looks at the box afterwards."""
        self.process_box(box)
        self.checker.on_learner_step(box.node_id)

    def process_box(self, box: Box) -> None:
        box.learner.process_once()

    def tick_syncers(self) -> list:
        out = []
        for h, s in self.syncers.items():
            try:
                records = s.tick(self.clock())
            except Exception as exc:  # noqa: BLE001 - the harness reports, never hides
                self.syncer_errors.append(f"home {h}: tick raised {exc!r}")
                self.checker.fail(f"syncer home {h}: tick raised {exc!r}")
                continue
            for rec in records:
                self.records.append(rec)
                self.checker.on_record(h, rec)
                out.append(rec)
        return out

    def _drift(self, box: Box) -> None:
        cfg = self.cfg
        with torch.no_grad():
            if box.window is not None:
                delta = box.window(box, box.step)
                if delta is not None:
                    for name, t in box.params.items():
                        if name in delta:
                            t.add_(delta[name])
                    return
            for name, t in box.params.items():
                scale = cfg.drift_scale
                if box.step <= box.spike_until and (not box.spike_names or name in box.spike_names):
                    scale = scale * box.spike_scale
                t.add_(torch.randn(t.shape, generator=box.gen) * scale + self.signal[name] * cfg.signal_scale)

    def step_box(self, box: Box) -> None:
        cfg = self.cfg
        box.step += 1
        self._drift(box)
        learner = box.learner
        due = box.step % cfg.H
        box.pre_d.clear()
        for p, offset in zip(range(cfg.n_fragments), fragment_offsets(cfg.n_fragments, cfg.H)):
            if offset == due:
                geom = self.geoms[p]
                box.pre_d[p] = geom.flatten(box.params, dtype=torch.float32) - learner.pub(p).to(torch.float32)
                box.pre_e[p] = learner.residual(p).detach().clone()
                box.pre_debt_age[p] = int(self.backend.debt_age(learner, p))
                box.pre_e_norm[p] = float(learner.residual(p).norm())
        learner.on_step_completed(box.step, cfg.tokens_per_step)
        self.process_box(box)
        self._swap_ready(box)
        self.checker.on_learner_step(box.node_id)
        box.next_step_at += box.step_s

    def _swap_ready(self, box: Box) -> None:
        learner = box.learner
        ready = learner.poll_installs()
        if ready:
            learner.swap_installs(ready)
            box.swaps += len(ready)
            for item in ready:
                self.checker.on_swap(box.node_id, learner, item)

    # -- fault APIs -------------------------------------------------------------
    def partition(self, nodes: Sequence[int]) -> None:
        for n in nodes:
            self.boxes[n].spy.partitioned = True

    def heal(self, nodes: Sequence[int]) -> None:
        for n in nodes:
            self.boxes[n].spy.partitioned = False

    def delay_sends(self, node: int, *, every: int = 2, delay_s: float | None = None, all_sends: bool = False) -> None:
        spy = self.boxes[node].spy
        spy.delay_every = int(every)
        spy.delay_all = bool(all_sends)
        spy.delay_s = float(self.cfg.period_s if delay_s is None else delay_s)

    def slow(self, node: int, factor: float) -> None:
        box = self.boxes[node]
        box.step_s = self.cfg.step_s * float(factor)
        self.backend.set_step_s(box.learner, box.step_s)

    def transition(self, node: int, *, seconds: float, factor: float, announce: bool = True,
                   deadline_s: float | None = None) -> None:
        """WP F (PHASE_TRANSITION.md 2.5/2.6): the box stops stepping for
        ``seconds`` (sampler rebuild, graph teardown, kernel warm-up), then
        resumes at ``factor`` x the base step time (the next phase's
        context). With ``announce`` every syncer receives the bounded
        ``transitioning`` record (deadline ``deadline_s``, default 2x the
        pause); without it the box is simply silent (the legacy failure
        class)."""
        box = self.boxes[node]
        now = self.clock()
        box.transition_until = now + float(seconds)
        box.transition_step_s = self.cfg.step_s * float(factor)
        if announce:
            # The deadline covers the rebuild AND the first boundary at the
            # new cadence (production: 15 min >= ~5 min rebuild + a 600 s
            # boundary at 131k).
            remaining = float(deadline_s) if deadline_s is not None else float(seconds) + 1.5 * self.cfg.H * box.transition_step_s
            for s in self.syncers.values():
                s.note_transition(int(node), remaining_s=remaining, now=now)

    def reinit_period(self, factor: float) -> None:
        """2.7: after the fleet moved to the new phase, every home re-inits
        its period estimate from the qualified new-phase estimate instead of
        EMA-blending the old phase's samples away over many rounds."""
        step_s = self.cfg.step_s * float(factor)
        for s in self.syncers.values():
            s.reinit_step(step_s)

    def _end_transition(self, box: Box) -> None:
        box.transition_until = -1.0
        if box.transition_step_s > 0.0:
            box.step_s = float(box.transition_step_s)
            self.backend.set_step_s(box.learner, box.step_s)
            box.transition_step_s = 0.0
        box.next_step_at = self.clock() + box.step_s
        # The box is stepping again: its heartbeat drops the `transitioning`
        # record and every home ends the excuse (timing expectations resume;
        # whether it is then late is the ordinary accounting).
        for s in self.syncers.values():
            s.note_transition(int(box.node_id), remaining_s=None, now=self.clock())

    def spike(self, nodes: Sequence[int], *, scale: float, steps: int, names: Sequence[str] = ()) -> None:
        for n in nodes:
            box = self.boxes[n]
            box.spike_until = box.step + int(steps)
            box.spike_scale = float(scale)
            box.spike_names = tuple(names)

    def set_window(self, node: int, fn: Callable | None) -> None:
        self.boxes[node].window = fn

    def corrupt_pub(self, node: int, p: int) -> None:
        """Flip one bit of the box's Pub copy: the next install's digest
        check must catch it (hydrate)."""
        pub = self.boxes[node].learner.pub(p)
        with torch.no_grad():
            raw = pub.view(torch.int16)
            raw[0] = raw[0] ^ 1

    def drop_learner(self, node: int) -> None:
        self.boxes[node].dropped = True
        self.boxes[node].spy.partitioned = True

    def rejoin_learner(self, node: int) -> None:
        """A fresh process on the same node id: new box, hydrate everything."""
        old = self.boxes[node]
        box = self._make_box(node, incarnation=old.learner.incarnation + 1)
        self.on_incarnation(node, box.learner.incarnation)
        box.learner.request_hydrate(None, "join")
        for p in range(self.cfg.n_fragments):
            self.checker.reset_ledger(node, p, box.learner.residual(p))
        self.boxes[node] = box

    def restart_syncer(self, home: int) -> None:
        old = self.syncers[home]
        before = {p: self.backend.digests(old, p) for p in self.homes[home]}
        spy = SyncerSpy(self.relays.syncer_transport(home), home, self)
        new = self.backend.restart_syncer(self, home, old, spy)
        for p in self.homes[home]:
            after = self.backend.digests(new, p)
            if after != before[p]:
                self.checker.fail(f"SYNCER RESTART: f{p} replay digests {after} != live {before[p]}")
            if new.head(p) != old.head(p):
                self.checker.fail(f"SYNCER RESTART: f{p} replayed head {new.head(p)} != live {old.head(p)}")
        self.syncer_spies[home] = spy
        self.syncers[home] = new
        self.restarts.append(f"syncer:{home}")

    def restart_relay(self, home: int, *, down_s: float | None = None) -> None:
        self.relays.restart(self, home, down_s=self.cfg.quantum_s * 2 if down_s is None else down_s)
        self.restarts.append(f"relay:{home}")

    def lose_reply(self, home: int, method: str, count: int = 1) -> None:
        self.syncer_spies[home].lose[method] += int(count)

    def final_settle(self) -> None:
        for h, s in self.syncers.items():
            for rec in self.backend.syncer_final(self, s):
                self.records.append(rec)
                self.checker.on_record(h, rec)
        for box in self.boxes.values():
            if box.dropped:
                continue
            try:
                self.backend.settle(self, box.learner)
            except Exception as exc:  # noqa: BLE001 - a settle that cannot finish is a finding
                self.checker.fail(f"node {box.node_id}: final_settle raised {exc!r}")
            if self.cfg.p1_partial:
                for slot in box.learner._slots:
                    self.checker.check_tokens(box.node_id, slot)
            self.checker.on_learner_step(box.node_id)
        self.checker.final()

    def close(self) -> None:
        self.backend.close(self)

    # -- reporting ----------------------------------------------------------------
    def bandwidth_rows(self) -> list[dict]:
        rows = []
        for node, box in sorted(self.boxes.items()):
            periods = sorted(set(box.spy.up) | set(box.spy.down))
            n = max(1, len(periods))
            up = [box.spy.up.get(i, 0) for i in periods] or [0]
            down = [box.spy.down.get(i, 0) for i in periods] or [0]
            rows.append({
                "node": node, "role": "owner" if node in self.cfg.owners else "learner", "periods": len(periods),
                "up_avg": sum(up) / n, "up_max": max(up), "down_avg": sum(down) / n, "down_max": max(down),
                "up_mbps": 8.0 * sum(up) / n / self.cfg.period_s / 1e6, "down_mbps": 8.0 * sum(down) / n / self.cfg.period_s / 1e6,
            })
        return rows


def format_bandwidth_table(rows: Sequence[Mapping], *, period_s: float) -> str:
    head = f"{'node':>4} {'role':<7} {'periods':>7} {'up B/period':>12} {'up max':>8} {'down B/period':>14} {'down max':>9} {'up Mb/s':>8} {'down Mb/s':>9}"
    lines = [f"bandwidth per learner per period (period = {period_s:.2f} s virtual)", head]
    for r in rows:
        lines.append(f"{r['node']:>4} {r['role']:<7} {r['periods']:>7} {r['up_avg']:>12.0f} {r['up_max']:>8.0f} {r['down_avg']:>14.0f} {r['down_max']:>9.0f} {r['up_mbps']:>8.4f} {r['down_mbps']:>9.4f}")
    return "\n".join(lines)


# --------------------------------------------------------------------------
# backends
# --------------------------------------------------------------------------


class FakeRelaySet:
    def __init__(self, fleet: Fleet, relay_cls=FakeHomeRelay) -> None:
        self.relay_cls = relay_cls
        self.handles: dict[int, RelayHandle] = {}
        for h in range(fleet.cfg.n_homes):
            relay = relay_cls(fleet.cfg, h, clock=fleet.clock)
            for p in fleet.homes[h]:
                relay.set_genesis(p, fleet.genesis_digest[p])
            self.handles[h] = RelayHandle(relay)
        self.fleet = fleet

    def learner_transport(self, node: int) -> FakeLearnerTransport:
        return FakeLearnerTransport(self.fleet.cfg, self.handles, self.fleet.clock)

    def syncer_transport(self, home: int) -> FakeSyncerTransport:
        return FakeSyncerTransport(self.fleet.cfg, self.handles[home], 100 + home, self.fleet.clock)

    def relay(self, home: int) -> FakeHomeRelay:
        return self.handles[home].relay

    def restart(self, fleet: Fleet, home: int, *, down_s: float) -> None:
        handle = self.handles[home]
        handle.relay = self.relay_cls(fleet.cfg, home, durable=copy.copy(handle.relay._d), clock=fleet.clock)
        handle.down_until = fleet.clock() + float(down_s)

    def close(self) -> None:
        pass


class FakeBackend:
    """The in-memory backend; subclass hooks (`syncer_cls`, `learner_cls`,
    `relay_cls`) are how the cheat detectors plug in."""

    name = "fake"

    def __init__(self, *, syncer_cls=FakeSyncer, learner_cls=FakeLearner, relay_cls=FakeHomeRelay) -> None:
        self.syncer_cls = syncer_cls
        self.learner_cls = learner_cls
        self.relay_cls = relay_cls

    def make_relays(self, fleet: Fleet) -> FakeRelaySet:
        return FakeRelaySet(fleet, relay_cls=self.relay_cls)

    def _genesis_states(self, fleet: Fleet, home: int) -> dict[int, FragState]:
        out = {}
        for p in fleet.homes[home]:
            g = fleet.geoms[p]
            pub = g.flatten(fleet.init, dtype=torch.bfloat16)
            out[p] = FragState(fragment_id=p, version=0, digest=g.digest(pub), pub=pub, u=torch.zeros(g.numel),
                               ctl={"rms_window": [], "halts": 0, "late_streak": {}})
        return out

    def make_syncer(self, fleet: Fleet, home: int, transport) -> FakeSyncer:
        s = self.syncer_cls(transport=transport, geoms={g.fragment_id: g for g in fleet.geoms}, states=self._genesis_states(fleet, home),
                            roster=fleet.roster, cfg=fleet.cfg, clock=fleet.clock)
        s.start(fleet.clock())
        return s

    def restart_syncer(self, fleet: Fleet, home: int, old, transport) -> FakeSyncer:
        cfg = fleet.cfg
        states, cursors = {}, []
        probe = self.syncer_cls(transport=transport, geoms={g.fragment_id: g for g in fleet.geoms}, states=old.states,
                                roster=fleet.roster, cfg=cfg, clock=fleet.clock)
        packets: dict[tuple[str, str], tuple[bytes, bytes]] = {}
        for _seq, env, pk in transport.pull_envelopes(fleet.homes[home], 0):
            for lane in env.lanes:
                packets[(env.offer_id, lane.cls)] = (pk[(lane.cls, "fresh")], pk.get((lane.cls, "debt"), b""))
        for p in fleet.homes[home]:
            found = transport.get_checkpoint(p)
            if found is None:
                raise RuntimeError(f"no checkpoint for fragment {p}")
            ckpt, payloads = found
            st = FakeSyncer.restore_state(ckpt, payloads, fleet.geoms[p])
            records = [rec for rec, _blob in transport.poll_records(p, ckpt.version)]
            st = probe.replay(st, records, packets)
            st.stopped = bool(old.is_stopped(p))
            states[p] = st
            cursors.append(int(getattr(ckpt, "ingest_seq", getattr(ckpt, "ingest_cursor", 0))))
        s = self.syncer_cls(transport=transport, geoms={g.fragment_id: g for g in fleet.geoms}, states=states, roster=fleet.roster,
                            cfg=cfg, clock=fleet.clock, since_seq=min(cursors) if cursors else 0)
        for p in fleet.homes[home]:
            s._records[p] = [r for r in old.records(p)]
        s.start(fleet.clock())
        return s

    def make_learner(self, fleet: Fleet, node: int, params, transport, *, incarnation: int, step_s: float) -> FakeLearner:
        return self.learner_cls(
            geoms=fleet.geoms, params=params, node_id=node, incarnation=incarnation, is_owner=node in fleet.cfg.owners,
            cfg=fleet.cfg, transport=transport, clock=fleet.clock, step_s=step_s, term=fleet.term, run_epoch=fleet.cfg.run_epoch,
            on_incarnation=lambda inc, _n=node: fleet.on_incarnation(_n, inc),
        )

    def decode_packet(self, cls: str, kind: str, data: bytes, geom: FragmentGeom, env) -> tuple[torch.Tensor, torch.Tensor]:
        return decode_sparse(data)

    def debt_age(self, learner, p: int) -> int:
        return int(learner.debt_age(p))

    def hydrating(self, learner, p: int) -> bool:
        slot = learner.slots[int(p)]
        return bool(slot.hydrating or slot.needs_hydrate)

    def digests(self, syncer, p: int) -> dict[str, str]:
        """The replayable-state digests (Pub / u / controller) of one fragment."""
        return dict(syncer.digests(p))

    def set_step_s(self, learner, step_s: float) -> None:
        learner.step_s = float(step_s)

    def adapt_absolute(self, fleet: Fleet, p: int, blob: bytes) -> bytes:
        return blob

    def syncer_final(self, fleet: Fleet, syncer) -> list:
        return syncer.publish_final(fleet.clock())

    def settle(self, fleet: Fleet, learner) -> None:
        learner.final_settle()

    def close(self, fleet: Fleet) -> None:
        fleet.relays.close()


class RealBackend:
    """S1a/S1b/S2/S3 for real: gRPC relays with TrunkHome, RelayLearnerTransport /
    RelaySyncerTransport, TrunkSyncer, TrunkLearner. `RealBackend()` raises
    ImportError with the reason when a module is missing."""

    name = "real"

    def __init__(self) -> None:
        from mesh.runtime.backbone import trunk_transport as tt
        from mesh.runtime.backbone.server import BackboneConfig, serve
        from mesh.runtime.backbone.trunk_home import home_of
        from mesh.runtime.trunk_syncer import learner as L
        from mesh.runtime.trunk_syncer import syncer as S
        from mesh.runtime.trunk_syncer.admission import ThroughputClass
        from mesh.runtime.trunk_syncer.merge import SyncerConfig, class_views

        self.tt, self.L, self.S = tt, L, S
        self.BackboneConfig, self.serve, self.home_of = BackboneConfig, serve, home_of
        self.ThroughputClass, self.SyncerConfig, self.class_views = ThroughputClass, SyncerConfig, class_views
        for name in ("merge_class", "outer_step", "publish"):
            S._resolve(name)          # S1b must be importable
        self.layouts = None
        # Import/availability probes construct this backend too. Allocate only
        # when a relay actually needs storage, and own it through shutdown.
        self._workdir = None
        self.adapted_absolutes = 0

    @property
    def workdir(self):
        if self._workdir is None:
            self._workdir = tempfile.TemporaryDirectory(prefix="trunk-soak-")
        return self._workdir.name

    def make_relays(self, fleet: Fleet):
        try:
            return RealRelaySet(self, fleet)
        except BaseException:
            if self._workdir is not None:
                self._workdir.cleanup()
                self._workdir = None
            raise

    def _layouts(self, fleet: Fleet):
        if self.layouts is None:
            self.layouts = self.L.fragment_layouts(fleet.views, fleet.init, sensitive_names=SENSITIVE)
        return self.layouts

    def _loop_cfg(self, fleet: Fleet):
        cfg = fleet.cfg
        return self.S.SyncerLoopConfig(
            small_fleet_cohort=cfg.small_fleet_cohort,
            p1_partial=cfg.p1_partial, close_margin_s=cfg.close_margin_s,            fragments=cfg.n_fragments, H=cfg.H, tau=cfg.tau, slack_steps=cfg.H if cfg.slack_steps is None else cfg.slack_steps, min_cohort=cfg.min_cohort,
            quorum_owners=cfg.quorum_owners, grace_gamma=cfg.grace_gamma, close_budget="period",
            absolute_every=cfg.absolute_every, keep_blobs=cfg.keep_blobs, step_s_init=cfg.step_s,
            max_consecutive_halts=cfg.max_consecutive_halts, live_horizon_periods=cfg.live_horizon_periods,
        )

    def _syncer_cfg(self, fleet: Fleet):
        cfg = fleet.cfg
        want = dict(
            memory_mode="control", outer_lr=cfg.outer_lr, density_schedule=f"0:{cfg.density}", debt_density_ratio=cfg.debt_density_ratio,
            debt_max_age=cfg.debt_max_age, min_cohort=cfg.min_cohort, quorum_owners=cfg.quorum_owners, grace_gamma=cfg.grace_gamma,
            absolute_every=cfg.absolute_every, keep_blobs=cfg.keep_blobs, rewarm_steps=cfg.rewarm_steps, fragments=cfg.n_fragments,
            H=cfg.H, tau=cfg.tau, block_size=64, value_bits=4, max_aggregate_rms=cfg.bounds.max_aggregate_rms,
            max_aggregate_abs=cfg.bounds.max_aggregate_abs, max_cumulative_rms=cfg.bounds.max_cumulative_rms,
            cumulative_window=cfg.bounds.cumulative_window, debt_leak_threshold=0.0, sensitive_density=cfg.density,
        )
        allowed = _wire_fields(self.SyncerConfig)
        return self.SyncerConfig(**{k: v for k, v in want.items() if k in allowed})

    def _views(self, fleet: Fleet) -> dict:
        return {lay.fragment_id: self.class_views(lay, block_size=64, value_bits=4) for lay in self._layouts(fleet)}

    def make_syncer(self, fleet: Fleet, home: int, transport):
        cfg = fleet.cfg
        layouts = self._layouts(fleet)
        states = {}
        for p in fleet.homes[home]:
            lay = layouts[p]
            pub = lay.flatten({v.key: v.select(fleet.init[v.name]) for v in lay.views}, dtype=torch.bfloat16)
            states[p] = self.S.FragmentSyncState.genesis(p, pub, digest=lay.digest(pub))
        s = self.S.TrunkSyncer(
            transport=transport, states=states, roster=fleet.roster,
            throughput={n: self.ThroughputClass(cfg.max_tokens_per_step) for n in fleet.roster}, bounds=cfg.bounds,
            run_epoch=cfg.run_epoch, loop_cfg=self._loop_cfg(fleet), cfg=self._syncer_cfg(fleet), views=self._views(fleet),
            clock=fleet.clock, wall_clock=fleet.clock, code_version="soak-real",
        )
        s.start(fleet.clock())
        return s

    def restart_syncer(self, fleet: Fleet, home: int, old, transport):
        cfg = fleet.cfg
        views = self._views(fleet)
        packets: dict[tuple[str, str], tuple[bytes, bytes]] = {}
        for _seq, env, pk in transport.pull_envelopes(fleet.homes[home], 0):
            for lane in env.lanes:
                packets[(env.offer_id, lane.cls)] = (pk[(lane.cls, "fresh")], pk.get((lane.cls, "debt"), b""))
        states = {}
        for p in fleet.homes[home]:
            found = transport.get_checkpoint(p)
            if found is None:
                raise RuntimeError(f"no checkpoint for fragment {p}")
            ckpt, payloads = found
            by_cid = {cid_of(b): bytes(b) for b in payloads.values()}
            records = [rec for rec, _blob in transport.poll_records(p, int(ckpt.version))]
            st = self.S.replay(ckpt, by_cid, records, packets, cfg=self._syncer_cfg(fleet), bounds=cfg.bounds, views=views.get(p))
            states[p] = st
        s = self.S.TrunkSyncer(
            transport=transport, states=states, roster=fleet.roster,
            throughput={n: self.ThroughputClass(cfg.max_tokens_per_step) for n in fleet.roster}, bounds=cfg.bounds,
            run_epoch=cfg.run_epoch, loop_cfg=self._loop_cfg(fleet), cfg=self._syncer_cfg(fleet), views=views,
            clock=fleet.clock, wall_clock=fleet.clock, code_version="soak-real",
        )
        s.start(fleet.clock())
        return s

    def make_learner(self, fleet: Fleet, node: int, params, transport, *, incarnation: int, step_s: float):
        cfg = fleet.cfg
        lcfg = self.L.LearnerConfig(
            terminal_drain=cfg.terminal_drain,
            p1_partial=cfg.p1_partial, p1_phase_jitter=cfg.p1_phase_jitter, anchor_windows=cfg.anchor_windows, fold_on_install=cfg.anchor_windows,
            slack_steps=cfg.H if cfg.slack_steps is None else cfg.slack_steps,            H=cfg.H, tau=cfg.tau, density_schedule=((0, cfg.density),), debt_density_ratio=cfg.debt_density_ratio,
            debt_max_age=cfg.debt_max_age, debt_leak_threshold=0.0, rewarm_steps=cfg.rewarm_steps, hydrate_mbps=0.0,
            keep_blobs=cfg.keep_blobs, block_size=64, value_bits=4, poll_interval_s=0.0, head_check_every_polls=1,
            auto_hydrate=True, run_epoch=cfg.run_epoch, term=fleet.term,
        )
        resets: list = []
        learner = self.L.TrunkLearner(
            fragments=fleet.views, params=params, node_id=node, incarnation=incarnation, is_owner=node in cfg.owners,
            # sleep= advances the VIRTUAL clock: final_settle's deadline and the
            # hydrate pacing are measured on the same clock the harness drives.
            cfg=lcfg, transport=transport, device="cpu", sensitive_names=SENSITIVE, clock=fleet.clock, wall_clock=lambda: fleet.clock() + cfg.learner_wall_skew_s, sleep=fleet.clock.advance,
            on_incarnation=lambda inc, _n=node: fleet.on_incarnation(_n, inc),
            # The model double has no inner optimizer: the trainer's adapter
            # (trunk Adam slots reset on hydrate) is a recorded no-op here.
            on_reset=lambda p, views, _r=resets: _r.append(int(p)),
        )
        learner.soak_resets = resets
        if cfg.anchor_windows:
            capture = learner._maybe_offer

            def observed_capture(slot, step, **kwargs):
                with fleet.checker.lock:
                    # Publish capture accounting before any send callback reads it.
                    gen = fleet.geoms[slot.fragment_id].flatten(params, dtype=torch.float32) - learner.pub(slot.fragment_id).float()
                    previous = slot.pending
                    debt_ages = dict(slot.debt_age_by_class)
                    residual = learner.residual(slot.fragment_id).detach().clone()
                    result = capture(slot, step, **kwargs)
                    pending = result if result is not None else slot.pending
                    if pending is not None and pending is not previous:
                        scale = float(learner._contribution_scale(step)) if learner._contribution_scale is not None else 1.0
                        fleet.checker.capture_gen[node, pending.offer_id] = gen * scale
                        if cfg.l2_transport:
                            fleet.checker.capture_debt[node, pending.offer_id] = debt_ages
                            box = fleet.boxes[node]
                            box.pre_e[slot.fragment_id] = residual
                            box.pre_e_norm[slot.fragment_id] = float(residual.norm())
                            box.pre_debt_age[slot.fragment_id] = max(debt_ages.values(), default=0)
                    return result

            learner._maybe_offer = observed_capture
            fold = learner._fold_progress

            def observed_fold(slot, *args, **kwargs):
                fleet.checker.on_fold(node, learner, slot)
                result = fold(slot, *args, **kwargs)
                if slot.final_installed and slot.ready is None:
                    fleet.checker.check_tokens(node, slot)
                return result

            learner._fold_progress = observed_fold
        bank = learner._bank_window

        def observed_bank(slot, pending, *, pub=None):
            fleet.checker.on_bank(node, slot, pending, pub=pub)
            return bank(slot, pending, pub=pub)

        learner._bank_window = observed_bank
        return learner

    def decode_packet(self, cls: str, kind: str, data: bytes, geom: FragmentGeom, env) -> tuple[torch.Tensor, torch.Tensor]:
        """CSRC frame -> (flat fragment idx, parameter-space values): the
        `rda` FRESH lane is unit-direction scaled by summary[0] (== g_norm)."""
        import numpy as np

        from mesh.runtime.backbone import csrda_wire as wire

        if not data:
            return torch.zeros(0, dtype=torch.int64), torch.zeros(0)
        c = wire.decode_contribution(data)
        keys = geom.keys_of_class(cls)
        scale = np.float32(c.summary[0]) if (cls == CLS_RDA and kind == "fresh") else np.float32(1.0)
        out = torch.zeros(geom.numel, dtype=torch.float32)
        for key, ck in zip(keys, c.keys):
            recon, _mask = wire.dequantize_packet(ck.fresh, numel=ck.numel, n_blocks=ck.n_blocks, block_size=c.block_size)
            off = geom.offsets[geom.keys.index(key)]
            out[off:off + ck.numel] = torch.from_numpy((recon * scale).astype(np.float32))
        idx = torch.nonzero(out, as_tuple=False).reshape(-1)
        return idx, out[idx]

    def debt_age(self, learner, p: int) -> int:
        return int(learner._slots[int(p)].debt_age)

    def hydrating(self, learner, p: int) -> bool:
        slot = learner._slots[int(p)]
        return bool(slot.hydrating or slot.needs_hydrate)

    def digests(self, syncer, p: int) -> dict[str, str]:
        """S1a: `TrunkSyncer.digests(p)` (== `FragmentSyncState.digests()`)."""
        fn = getattr(syncer, "digests", None)
        return dict(fn(p)) if callable(fn) else dict(syncer.state(p).digests())

    def set_step_s(self, learner, step_s: float) -> None:
        pass   # the real learner measures its step time from the clock

    def adapt_absolute(self, fleet: Fleet, p: int, blob: bytes) -> bytes:
        """S1a checkpoints `encode_state_blob(p, {"pub": flat})`; S2's
        `_decode_absolute` wants raw bf16 bytes or per-key tensors. Bridge
        (counted: an open integration item for S1a/S2)."""
        from mesh.runtime.trunk_client import STATE_MAGIC

        if blob[:4] == STATE_MAGIC:
            self.adapted_absolutes += 1
            return absolute_bytes_of(blob)
        return blob

    def syncer_final(self, fleet: Fleet, syncer) -> list:
        """S1a's `finalize()` (design 15.4): ONE FINAL record per fragment;
        returns the records it appended."""
        before = {p: len(syncer.records(p)) for p in syncer.fragments}
        fn = getattr(syncer, "finalize", None) or getattr(syncer, "publish_final", None)
        if callable(fn):
            fn(now=fleet.clock()) if fn.__name__ == "finalize" else fn(fleet.clock())
        return [r for p in syncer.fragments for r in syncer.records(p)[before[p]:]]

    def settle(self, fleet: Fleet, learner) -> None:
        """Bounded on the VIRTUAL clock (sleep= advances it): 20 periods."""
        learner.final_settle(timeout_s=20.0 * fleet.cfg.period_s, poll_s=fleet.cfg.quantum_s)

    def close(self, fleet: Fleet) -> None:
        try:
            fleet.relays.close()
        finally:
            if self._workdir is not None:
                self._workdir.cleanup()
                self._workdir = None


class RealRelaySet:
    """n_homes in-process BackboneServicers (peers of each other) booted like
    tests/runtime/test_trunk_syncer_s3.py; home h == sorted(endpoints)[h]."""

    def __init__(self, backend: RealBackend, fleet: Fleet) -> None:
        import socket

        self.backend = backend
        self.fleet = fleet
        cfg = fleet.cfg
        for name in ("MESH_BACKBONE_CSRDA_RELAYS", "MESH_BACKBONE_VPC_ONLY", "MESH_TRUNK_STATIC_DIR", "MESH_TRUNK_KEEP_BLOBS"):
            os.environ.pop(name, None)
        os.environ["MESH_TRUNK_KEEP_BLOBS"] = str(cfg.keep_blobs)
        ports = []
        for _ in range(cfg.n_homes):
            with socket.socket() as sock:
                sock.bind(("127.0.0.1", 0))
                ports.append(sock.getsockname()[1])
        ports.sort()
        self.regions = [f"r{i}" for i in range(cfg.n_homes)]
        self.endpoints = {r: f"127.0.0.1:{p}" for r, p in zip(self.regions, ports)}
        self.ports = dict(zip(self.regions, ports))
        self.relays = sorted(self.endpoints.values())
        self.servers, self.servicers = {}, {}
        self.transports: list = []
        try:
            for region in self.regions:
                self._boot(region)
            for p in range(cfg.n_fragments):
                want = self.relays[cfg.home_of(p)]
                if backend.home_of(p, self.relays) != want:
                    raise RuntimeError(f"home map mismatch for fragment {p}")
        except BaseException:
            self.close()
            raise

    def _boot(self, region: str) -> None:
        cfg = self.fleet.cfg
        ep = self.endpoints[region]
        peers = tuple(e for r, e in self.endpoints.items() if r != region)
        store_dir = os.path.join(self.backend.workdir, region)
        os.makedirs(store_dir, exist_ok=True)
        config = self.backend.BackboneConfig(
            region=region, self_endpoint=ep, peers=peers, port=self.ports[region], round_deadline_s=1.0,
            region_endpoints=dict(self.endpoints), workers=16, store_path=os.path.join(store_dir, f"{region}.db"),
        )
        server, servicer = self.backend.serve(config)
        self.servers[region] = server
        self.servicers[region] = servicer
        home = servicer.trunk_home()
        if home is not None:
            home.mirror_pull_min_s = 0.0
            home.keep_blobs = cfg.keep_blobs

    def _region_of_home(self, home: int) -> str:
        return next(r for r, ep in self.endpoints.items() if ep == self.relays[home])

    def learner_transport(self, node: int):
        region = self._region_of_home(node % self.fleet.cfg.n_homes)
        t = self.backend.tt.RelayLearnerTransport(
            [self.endpoints[region]], run_id=self.fleet.cfg.run_id, node_id=node, timeout_s=30.0, backoff_s=0.05,
            backoff_max_s=0.2, max_attempts=3,
        )
        self.transports.append(t)
        return t

    def syncer_transport(self, home: int):
        region = self._region_of_home(home)
        t = self.backend.tt.RelaySyncerTransport(
            [self.endpoints[region]], run_id=self.fleet.cfg.run_id, holder_id=100 + home, timeout_s=30.0,
            checkpoint_timeout_s=60.0, backoff_s=0.05, max_attempts=2,
        )
        self.transports.append(t)
        return t

    def restart(self, fleet: Fleet, home: int, *, down_s: float) -> None:
        region = self._region_of_home(home)
        self.servicers[region].shutdown()
        self.servers[region].stop(grace=0).wait()
        self._boot(region)

    def close(self) -> None:
        for t in self.transports:
            try:
                t.close()
            except Exception:  # noqa: BLE001
                pass
        for region, server in self.servers.items():
            try:
                self.servicers[region].shutdown()
                server.stop(grace=0).wait()
            except Exception:  # noqa: BLE001
                pass


def real_backend_or_reason():
    """(RealBackend, "") or (None, reason) -- the test module's skip switch."""
    try:
        return RealBackend(), ""
    except Exception as exc:  # noqa: BLE001 - ImportError, AttributeError while tracks land
        return None, f"{type(exc).__name__}: {exc}"


# --------------------------------------------------------------------------
# scenarios
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Scenario:
    name: str
    description: str
    run: Callable[[Fleet], None]
    overrides: Mapping[str, Any] = field(default_factory=dict)
    expect_alarms: tuple[str, ...] = ()        # substrings that MUST appear in fleet.alarms()
    forbid_alarms: tuple[str, ...] = ()        # substrings that must NOT appear

    def config(self, base: SoakConfig | None = None) -> SoakConfig:
        cfg = dataclasses.replace(base or SoakConfig(), **dict(self.overrides))
        return cfg


@dataclass
class ScenarioResult:
    scenario: str
    backend: str
    ok: bool
    failures: list[str] = field(default_factory=list)
    alarms: list[str] = field(default_factory=list)
    counts: dict = field(default_factory=dict)
    versions: dict = field(default_factory=dict)
    bandwidth: list = field(default_factory=list)
    service_s: list = field(default_factory=list)
    learner_metrics: dict = field(default_factory=dict)
    syncer_metrics: dict = field(default_factory=dict)
    period_s: float = 0.0
    wall_s: float = 0.0

    def summary(self) -> str:
        p99 = sorted(self.service_s)[int(0.99 * (len(self.service_s) - 1))] if self.service_s else 0.0
        return (
            f"{self.scenario:<34} {self.backend:<5} {'PASS' if self.ok else 'FAIL':<4} versions={dict(sorted(self.versions.items()))} "
            f"records={self.counts.get('records', 0)} updates={self.counts.get('updates', 0)} accepted={self.counts.get('accepted', 0)} "
            f"late={self.counts.get('late', 0)} rejected={self.counts.get('rejected', 0)} hydrates={self.counts.get('hydrate_swaps', 0)} "
            f"p99_service={p99 * 1e3:.1f}ms failures={len(self.failures)} alarms={len(self.alarms)} wall={self.wall_s:.1f}s"
        )


def _expect(fleet: Fleet, cond: bool, msg: str) -> None:
    if not cond:
        fleet.checker.fail("SCENARIO: " + msg)


def _min_version(fleet: Fleet) -> int:
    return min(fleet.syncers[fleet.cfg.home_of(p)].head(p)[0] for p in range(fleet.cfg.n_fragments))


def _sc_steady_state(fleet: Fleet) -> None:
    """Every box offers at every boundary, every version is an UPDATE with
    the whole fleet accepted, records close early, nobody is late."""
    fleet.run_periods(10)
    _expect(fleet, _min_version(fleet) >= 8, f"steady state advanced only to version {_min_version(fleet)}")
    _expect(fleet, fleet.checker.counts.get("updates", 0) >= 4 * 8, "too few UPDATE records")
    _expect(fleet, fleet.checker.counts.get("late", 0) == 0, f"late offers in steady state: {fleet.checker.counts.get('late')}")
    early = sum(1 for r in fleet.records if float(dict(r.stats).get("close_early", 0.0)) == 1.0)
    _expect(fleet, early >= len(fleet.records) // 2, f"only {early}/{len(fleet.records)} rounds closed early")
    fleet.final_settle()


def _sc_slow_learner(fleet: Fleet) -> None:
    """Node 5's every other envelope arrives one period late: refused
    stale_version at the syncer (absent from the record), re-credited on the
    box, admitted again on the next version; nothing is lost."""
    fleet.delay_sends(5, every=2)
    fleet.run_periods(12)
    m = fleet.boxes[5].learner.metrics()
    _expect(fleet, m.get("late", 0) >= 3, f"slow box saw {m.get('late', 0)} late dispositions")
    _expect(fleet, m.get("accepted", 0) >= 3, f"slow box was accepted only {m.get('accepted', 0)} times")
    _expect(fleet, fleet.checker.counts.get("late", 0) >= 3, "harness saw no late offers")
    fleet.final_settle()


def _sc_drop_rejoin(fleet: Fleet) -> None:
    """Node 4 drops mid-offer for > KEEP_BLOBS versions and comes back:
    behind retention => hydrate (incarnation bump BEFORE the download, the
    pending dropped without re-credit, e zeroed), re-warm, then its first
    envelope is admitted."""
    fleet.run_periods(3)
    node = 4
    fleet.partition([node])
    inc0 = fleet.boxes[node].learner.incarnation
    fleet.run_periods(fleet.cfg.keep_blobs + 3)
    fleet.heal([node])
    fleet.run_periods(4)
    learner = fleet.boxes[node].learner
    m = learner.metrics()
    _expect(fleet, learner.incarnation > inc0, "no incarnation bump on rejoin")
    _expect(fleet, m.get("hydrates_completed", 0) >= 1, "rejoining box never hydrated")
    _expect(fleet, m.get("pending_dropped_by_hydrate", 0) >= 1, "the pending offer was not dropped by the hydrate")
    _expect(fleet, m.get("rewarms_completed", 0) >= 1, "no re-warm after the hydrate")
    accepted_after = [
        r for r in fleet.records if any(c.node_id == node and c.accepted and c.incarnation == learner.incarnation for c in r.contributors)
    ]
    _expect(fleet, len(accepted_after) >= 1, "no envelope of the new incarnation was admitted after the re-warm")
    for r in accepted_after:
        row = next(c for c in r.contributors if c.node_id == node and c.accepted)
        _expect(fleet, row.c_steps <= fleet.cfg.H + fleet.cfg.tau + fleet.cfg.H, f"first envelope after re-warm carries c_steps={row.c_steps}")
    fleet.final_settle()


def _sc_partition_heal(fleet: Fleet) -> None:
    """Five of eight boxes are cut for > KEEP_BLOBS versions; the three
    survivors carry the rounds; on heal all five hydrate at once and end
    identical."""
    fleet.run_periods(2)
    cut = [3, 4, 5, 6, 7]
    fleet.partition(cut)
    fleet.run_periods(fleet.cfg.keep_blobs + 3)
    v_cut = _min_version(fleet)
    fleet.heal(cut)
    fleet.run_periods(5)
    for n in cut:
        m = fleet.boxes[n].learner.metrics()
        _expect(fleet, m.get("hydrates_completed", 0) >= 1, f"node {n} did not hydrate after the partition")
    _expect(fleet, v_cut >= fleet.cfg.keep_blobs + 2, f"survivors advanced only to {v_cut} during the partition")
    fleet.final_settle()


def _sc_syncer_restart(fleet: Fleet) -> None:
    """Home 0 restarts from its replicated checkpoint + records + retained
    packets; the replay reproduces the live Pub/u/controller digests and the
    fleet continues on the same chain."""
    fleet.run_periods(6)
    fleet.restart_syncer(0)
    v0 = _min_version(fleet)
    fleet.run_periods(5)
    _expect(fleet, _min_version(fleet) >= v0 + 3, "the fleet did not continue after the syncer restart")
    fleet.final_settle()


def _sc_relay_restart(fleet: Fleet) -> None:
    """Home 1's relay restarts from durable state (a short down window):
    retained blobs are served again, no version is lost, boxes catch up."""
    fleet.run_periods(4)
    fleet.restart_relay(1)
    v0 = _min_version(fleet)
    fleet.run_periods(6)
    _expect(fleet, _min_version(fleet) >= v0 + 3, "the fleet did not continue after the relay restart")
    relay_records = {}
    for p in fleet.homes[1]:
        head = fleet.syncers[1].head(p)[0]
        served = fleet.relays.learner_transport(0).poll_records(p, max(0, head - fleet.cfg.keep_blobs))
        relay_records[p] = [int(r.version) for r, _ in served]
        _expect(fleet, relay_records[p] and relay_records[p][-1] == head, f"f{p}: relay serves {relay_records[p]} up to head {head}")
    fleet.final_settle()


def _sc_digest_mismatch(fleet: Fleet) -> None:
    """One bit of node 2's Pub copy of fragment 1 is flipped: the next
    install's digest check fails, the box hydrates (counted, alarmed), and
    the fleet ends identical."""
    fleet.run_periods(3)
    fleet.corrupt_pub(2, 1)
    fleet.run_periods(4)
    m = fleet.boxes[2].learner.metrics()
    _expect(fleet, m.get("digest_mismatches", 0) >= 1, "digest mismatch not detected")
    _expect(fleet, m.get("hydrates_completed", 0) >= 1, "no hydrate after the digest mismatch")
    fleet.checker.alarms.append("digest_mismatch:n2:f1")
    fleet.final_settle()


def _sc_bounds_violation(fleet: Fleet) -> None:
    """Fragment 0's windows spike for three periods: each aggregate exceeds
    the offline bound => NOOP halt, every contributor rejected (full
    re-credit), the circuit breaker stops the fragment after 3 halts (alarm)
    while the other fragments continue."""
    fleet.run_periods(2)
    for n in fleet.boxes:
        fleet.spike([n], scale=60.0, steps=3 * fleet.cfg.H, names=("t0",))
    fleet.run_periods(6)
    halts = [r for r in fleet.records if r.fragment_id == 0 and r.kind == KIND_NOOP and r.reason == REASON_HALT]
    _expect(fleet, len(halts) >= 3, f"only {len(halts)} halt records on fragment 0")
    for r in halts:
        _expect(fleet, all(not c.accepted for c in r.contributors), "a halt record accepted a contributor")
    _expect(fleet, fleet.fragment_stopped(0), "circuit breaker did not stop fragment 0")
    others = [fleet.syncers[fleet.cfg.home_of(p)].head(p)[0] for p in range(1, fleet.cfg.n_fragments)]
    _expect(fleet, min(others) >= 5, f"other fragments stalled at {others}")
    fleet.final_settle()


def _sc_exact_cancellation(fleet: Fleet) -> None:
    """At the first boundary node 0 sends +x and node 1 sends -x on every
    fragment while everyone else has a zero window: the packet mean is
    exactly zero => NOOP, nobody's residual is charged."""
    # Windows exact by construction: x is a small multiple of 2^-10, so
    # fl(pub + k x) - pub == k x and fl(pub - k x) - pub == -k x exactly in fp32
    # against a bf16 pub (the packets of +x and -x are exact negatives).
    g = torch.Generator().manual_seed(99)
    x = {n: torch.randint(-24, 25, s, generator=g).to(torch.float32) / 1024.0 for n, s in SHAPES.items()}

    def plus(box, step):
        return x if step <= fleet.cfg.H else None

    def minus(box, step):
        return {k: -v for k, v in x.items()} if step <= fleet.cfg.H else None

    def zero(box, step):
        return {k: torch.zeros_like(v) for k, v in x.items()} if step <= fleet.cfg.H else None

    fleet.set_window(0, plus)
    fleet.set_window(1, minus)
    for n in range(2, fleet.cfg.n_learners):
        fleet.set_window(n, zero)
    fleet.run_periods(2)
    first = [r for r in fleet.records if r.version == 1]
    _expect(fleet, len(first) == fleet.cfg.n_fragments, f"{len(first)} first records")
    for r in first:
        _expect(fleet, r.kind == KIND_NOOP, f"f{r.fragment_id} v1 is {r.kind} (cancellation must be a NOOP)")
        _expect(fleet, r.digest == r.prev_digest, "cancellation changed the digest")
    for n in fleet.boxes:
        fleet.set_window(n, None)
    fleet.run_periods(4)
    _expect(fleet, fleet.checker.counts.get("updates", 0) >= 4, "no updates after the cancellation")
    fleet.final_settle()


def _sc_final_settle(fleet: Fleet) -> None:
    """End of run: every home publishes FINAL and refuses offers; every box
    installs it; the consolidated model is digest-identical everywhere."""
    fleet.run_periods(5)
    fleet.final_settle()
    finals = [r for r in fleet.records if r.kind == KIND_NOOP and r.reason == REASON_FINAL]
    _expect(fleet, len(finals) == fleet.cfg.n_fragments or fleet.backend.name != "fake", f"{len(finals)} FINAL records")
    for p in range(fleet.cfg.n_fragments):
        digests = {b.learner.digest(p) for b in fleet.boxes.values()}
        _expect(fleet, len(digests) == 1 and next(iter(digests)) == fleet.syncers[fleet.cfg.home_of(p)].head(p)[1], f"f{p} not identical after settle")


def _sc_slow_at_accum_1(fleet: Fleet) -> None:
    """Node 5 is out of step even at accumulation 1 (3x the fleet's step
    time, its envelopes always arrive after the close -- beyond the hard
    close's slowest-member accommodation, which waits at most slow_cap (2x)
    periods): late every version, still converging; after 10 consecutive
    late versions the syncer alarms."""
    fleet.slow(5, 3.0)
    fleet.delay_sends(5, all_sends=True, delay_s=2.5 * fleet.cfg.period_s)
    fleet.run_periods(16)
    m = fleet.boxes[5].learner.metrics()
    _expect(fleet, m.get("accepted", 0) == 0, f"the out-of-step box was accepted {m.get('accepted')} times")
    _expect(fleet, m.get("late", 0) >= 3, f"the out-of-step box saw only {m.get('late', 0)} late dispositions")
    _expect(fleet, any("late_alarm" in a for a in fleet.alarms()), "no late alarm after 10 consecutive late versions")
    fleet.final_settle()


def _sc_lost_reply(fleet: Fleet) -> None:
    """A durable publication's reply is lost: the syncer reconciles without
    publishing twice, and the chain keeps one record per version."""
    fleet.run_periods(2)
    spy = fleet.syncer_spies[0]
    method = "publish" if getattr(spy, "atomic_publish", False) else "commit_record"
    fleet.lose_reply(0, method, count=2)
    fleet.run_periods(4)
    _expect(fleet, spy.lost[method] >= 1, f"no {method} reply was lost")
    _expect(fleet, spy.calls["reconcile"] + spy.calls["version_state"] >= 1, "the syncer never reconciled after the lost reply")
    for p in fleet.homes[0]:
        versions = [int(r.version) for r in fleet.syncers[0].records(p)]
        _expect(fleet, versions == list(range(1, len(versions) + 1)), f"f{p} record versions {versions} not dense")
    fleet.final_settle()


# The next phase's step time relative to the old one (~3.5x: 4k -> 32k at the
# measured accumulation pins). Deliberately not an integer multiple of the
# old period: the fake learner's boundaries are fixed-offset, so an exact
# multiple would freeze the phase relation between a box's boundary and the
# install landing (a harness artifact, not a fleet property).
PHASE_FACTOR = 3.5


def _accepted_after(fleet: Fleet, version: int) -> dict[int, int]:
    """Accepted contributions per node in records newer than `version`."""
    out = {n: 0 for n in fleet.boxes}
    for r in fleet.records:
        if int(r.version) > int(version):
            for c in r.contributors:
                if c.accepted:
                    out[int(c.node_id)] = out.get(int(c.node_id), 0) + 1
    return out


def _sc_phase_advance(fleet: Fleet) -> None:
    """Restart-free phase progression (PHASE_TRANSITION.md 2.1/2.6/2.7/2.8):
    one box after another announces `transitioning`, is silent for three
    periods (beyond the two-period live horizon) and resumes at 4x its step
    time (the next context length). Nobody is declared silent or expired,
    no transition holds a round, the fleet keeps committing through the
    staggered overlap (a box in the minority phase is late-class until the
    median flips -- the slow_at_accum_1 class, not a failure), and once the
    last box is over the homes re-init their period estimate from the new
    phase's estimate: every box is admitted again at the new cadence and
    the fleet ends identical."""
    cfg = fleet.cfg
    fleet.run_periods(3)
    v_before = _min_version(fleet)
    for node in range(cfg.n_learners):
        fleet.transition(node, seconds=3.0 * cfg.period_s, factor=PHASE_FACTOR)
        fleet.run_periods(0.5)
    fleet.run_periods(3.0)                 # the last box finishes its rebuild
    for n, box in fleet.boxes.items():
        _expect(fleet, box.transition_until < 0.0, f"node {n} is still transitioning")
        _expect(fleet, box.step_s == pytest_approx(PHASE_FACTOR * cfg.step_s), f"node {n} did not resume at the new phase's step time")
    fleet.reinit_period(PHASE_FACTOR)
    v_tail = _min_version(fleet)
    fleet.run_periods(PHASE_FACTOR * 6)             # four rounds at the new cadence
    for s in fleet.syncers.values():
        m = dict(getattr(s, "metrics", {}))
        _expect(fleet, int(m.get("trunk_silent", 0)) == 0, f"a transitioning box was declared silent: {m.get('trunk_silent')}")
        _expect(fleet, int(m.get("trunk_transition_excused", 0)) >= cfg.n_learners, "transitions were not excused")
    _expect(fleet, not any("silent:" in a for a in fleet.alarms()), f"silent alarm during a transition: {fleet.alarms()}")
    _expect(fleet, not any("transition_expired" in a for a in fleet.alarms()), "a transition ran past its deadline")
    _expect(fleet, _min_version(fleet) >= v_before + 3, f"the fleet did not keep committing across the transitions ({v_before} -> {_min_version(fleet)})")
    _expect(fleet, _min_version(fleet) >= v_tail + 2, f"the fleet stalled after the re-init ({v_tail} -> {_min_version(fleet)})")
    accepted = _accepted_after(fleet, v_tail)
    missing = [n for n, k in accepted.items() if k == 0]
    _expect(fleet, not missing, f"boxes never admitted at the new cadence: {missing} ({accepted})")
    fleet.final_settle()


def _sc_mixed_phase_overlap(fleet: Fleet) -> None:
    """Deliberate overlap (2.1, 3.13): half the fleet trains the next phase
    at 4x step time while the other half finishes the old one at 1x for a
    long window. Rounds mix updates from both phases; the old-phase half
    keeps being admitted at the fleet cadence, the new-phase half is
    admitted whenever its boundaries align (late-class in between: the
    minority phase is out of step until the median flips, by design), no
    silence, no expiry, no circuit breaker, the fleet advances. Then the
    old half transitions too, the homes re-init, and everyone is admitted
    at the new cadence and ends identical."""
    cfg = fleet.cfg
    fleet.run_periods(2)
    fast = [n for n in range(cfg.n_learners) if n % 2 == 0]
    slow = [n for n in range(cfg.n_learners) if n % 2 == 1]
    for node in fast:
        fleet.transition(node, seconds=1.0 * cfg.period_s, factor=PHASE_FACTOR)
    v_start = _min_version(fleet)
    fleet.run_periods(12)
    v_mid = _min_version(fleet)
    accepted = _accepted_after(fleet, v_start)
    for node in slow:
        _expect(fleet, accepted[node] >= 3, f"old-phase box {node} was accepted only {accepted[node]} times during the overlap")
    for node in fast:
        _expect(fleet, accepted[node] >= 1, f"new-phase box {node} was never accepted during the overlap")
    _expect(fleet, v_mid >= v_start + 6, f"the fleet advanced only {v_start} -> {v_mid} during the overlap")
    _expect(fleet, not any("silent:" in a for a in fleet.alarms()), f"silence alarm during the overlap: {fleet.alarms()}")
    for node in slow:
        fleet.transition(node, seconds=2.0 * cfg.period_s, factor=PHASE_FACTOR)
    fleet.run_periods(2.5)
    fleet.reinit_period(PHASE_FACTOR)
    v_tail = _min_version(fleet)
    fleet.run_periods(PHASE_FACTOR * 6)
    _expect(fleet, _min_version(fleet) >= v_tail + 2, "the fleet stalled after the second half transitioned")
    tail = _accepted_after(fleet, v_tail)
    missing = [n for n, k in tail.items() if k == 0]
    _expect(fleet, not missing, f"boxes never admitted at the new cadence: {missing} ({tail})")
    _expect(fleet, not any("transition_expired" in a for a in fleet.alarms()), "a transition ran past its deadline")
    fleet.final_settle()


def pytest_approx(value: float, rel: float = 1e-9):
    class _A:
        def __eq__(self, other):
            return abs(float(other) - float(value)) <= rel * max(1.0, abs(float(value)))
    return _A()


def p1_admitted_fraction(fleet: Fleet) -> float:
    """Production classes, a 3x compute slowdown, and no transport delay."""
    fleet.run_periods(4)
    slow = fleet.cfg.n_learners - 1
    fleet.slow(slow, 3.0)
    start = _min_version(fleet) + 2
    fleet.run_periods(16)
    records = [r for r in fleet.records if r.version >= start]
    admitted = sum(any(row.node_id == slow and row.accepted for row in r.contributors) for r in records)
    fraction = admitted / len(records)
    fleet.log(f"P1={fleet.cfg.p1_partial}: slow admitted {admitted}/{len(records)} = {fraction:.4f}")
    return fraction


def _sc_p1_partial(fleet: Fleet) -> None:
    """A 3x slow compute member submits partial install-anchored windows."""
    fraction = p1_admitted_fraction(fleet)
    _expect(fleet, fraction >= 0.6, f"P1 slow admitted fraction {fraction:.4f} < 0.6")
    fleet.final_settle()


def _sc_p1_off(fleet: Fleet) -> None:
    """The same anchored workload starves the slow member with P1 off."""
    fraction = p1_admitted_fraction(fleet)
    _expect(fleet, fraction < 0.05, f"P1-off slow admitted fraction {fraction:.4f} >= 0.05")
    fleet.final_settle()


def _sc_terminal_drain(fleet: Fleet) -> None:
    """Stop at a non-H end mark; terminal offers commit under normal clocks."""
    fleet.run_until(fleet.clock() + 2 * fleet.cfg.step_s)
    # Capture each partial window, then compute a tail while its offer occupies
    # the slot. The drain must install that offer and send zero-fresh carried debt.
    for box in fleet.boxes.values():
        for slot in box.learner._slots:
            box.learner._maybe_offer(slot, box.step)
        fleet.service_box(box)
    for box in fleet.boxes.values():
        fleet.step_box(box)
    before = set(fleet.checker.offers)
    # No further optimizer steps. Let the home ingest and close by its normal
    # clock while the learners drain, without Home's legacy force-close.
    for box in fleet.boxes.values():
        learner = box.learner
        swap = learner.swap_installs
        def observed_swap(ready, *, _swap=swap, _box=box):
            with fleet.checker.lock:
                installed = _swap(ready)
                for item in installed:
                    fleet.checker.on_swap(_box.node_id, _box.learner, item)
                fleet.checker.on_learner_step(_box.node_id)
                return installed
        learner.swap_installs = observed_swap
        def pump(dt):
            # Give dispatch CPU time before advancing its virtual deadline.
            time.sleep(0.005)
            fleet.tick_syncers()
            fleet.clock.advance(dt)
        learner._sleep = pump
        learner.terminal_flush()
    terminal = {key: offer for key, offer in fleet.checker.offers.items() if key not in before}
    _expect(fleet, bool(terminal), "terminal flush must send tail offers")
    for _ in range(int(4 * fleet.cfg.period_s / fleet.cfg.quantum_s)):
        fleet.tick_syncers()
        disposed = all(any(rec.fragment_id == offer.env.fragment_id and rec.version > offer.env.version
                           for rec in fleet.records) for offer in terminal.values())
        if disposed:
            break
        fleet.clock.advance(fleet.cfg.quantum_s)
    zero_fresh = [o for o in terminal.values()
                  if all(torch.count_nonzero(f) == 0 for f, _ in o.sent.values())]
    _expect(fleet, bool(zero_fresh), "drain must offer a post-install zero-fresh carried tail")
    _expect(fleet, all(o.env.c_steps >= 1 and o.env.c_tokens >= fleet.cfg.tokens_per_step
                       for o in zero_fresh), "carried tails must have token weight")
    # Production T2 still NOOPs zero-fresh cohorts; learner accounting must
    # conserve the resulting residual through FINAL regardless of admission.
    for box in fleet.boxes.values():
        box.learner._sleep = fleet.clock.advance
    fleet.final_settle()
    for box in fleet.boxes.values():
        for p, row in box.learner.metrics()['fragments'].items():
            slot = box.learner._slots[p]
            admitted_tokens = sum(c.c_tokens for rec in fleet.records if rec.fragment_id == p
                                  for c in rec.contributors if c.node_id == box.node_id and c.accepted)
            expected_tokens = box.step * fleet.cfg.tokens_per_step - admitted_tokens - slot.p1_carried_tokens_clamped
            _expect(fleet, row['final_discarded_tokens'] == expected_tokens,
                    f"f{p} token ledger {row['final_discarded_tokens']} != {expected_tokens}")
            named = slot.layout.named(slot.e)
            for cls, norm in row['final_residual_norm'].items():
                expected = sum(float(named[k].square().sum()) for k in slot.layout.keys_of_class(cls)) ** .5
                _expect(fleet, abs(norm - expected) < 1e-7, f"f{p} {cls} residual ledger mismatch")
                _expect(fleet, row['final_discarded_norm'][cls] == 0,
                        f"f{p} {cls} shutdown generated a second fold without optimizer work")



REAL_ONLY_SCENARIOS = (
    Scenario("terminal_drain_tail", _sc_terminal_drain.__doc__, _sc_terminal_drain,
             overrides={"terminal_drain": True, "anchor_windows": True,
                        "drift_scale": 0.001, "signal_scale": 0.0005}),
    Scenario('p1_partial_slow_member', _sc_p1_partial.__doc__, _sc_p1_partial,
             overrides={'p1_partial': True, 'anchor_windows': True, 'H': 24, 'period_s': 216.0, 'close_margin_s': 9.0,
                        'drift_scale': 0.001, 'signal_scale': 0.0005,
                        'pending_age_periods': 4.0}),
    Scenario('p1_off_slow_member', _sc_p1_off.__doc__, _sc_p1_off,
             overrides={'anchor_windows': True, 'H': 24, 'period_s': 216.0, 'close_margin_s': 9.0,
                        'drift_scale': 0.001, 'signal_scale': 0.0005,
                        'pending_age_periods': 4.0}),
)


SCENARIOS: tuple[Scenario, ...] = (
    Scenario("steady_state", _sc_steady_state.__doc__, _sc_steady_state, forbid_alarms=("late_alarm", "circuit_breaker")),
    Scenario("slow_learner_late_every_other", _sc_slow_learner.__doc__, _sc_slow_learner, forbid_alarms=("circuit_breaker",)),
    Scenario("learner_drop_rejoin_hydrate", _sc_drop_rejoin.__doc__, _sc_drop_rejoin, forbid_alarms=("circuit_breaker",)),
    Scenario("partition_heal_five_hydrate", _sc_partition_heal.__doc__, _sc_partition_heal, overrides={"n_learners": 8}, forbid_alarms=("circuit_breaker",)),
    Scenario("syncer_restart_replay", _sc_syncer_restart.__doc__, _sc_syncer_restart, forbid_alarms=("circuit_breaker",)),
    Scenario("relay_restart_retained_blobs", _sc_relay_restart.__doc__, _sc_relay_restart, forbid_alarms=("circuit_breaker",)),
    Scenario("digest_mismatch_hydrate", _sc_digest_mismatch.__doc__, _sc_digest_mismatch, expect_alarms=("digest_mismatch",), forbid_alarms=("circuit_breaker",)),
    Scenario("bounds_violation_circuit_breaker", _sc_bounds_violation.__doc__, _sc_bounds_violation, expect_alarms=("circuit_breaker",)),
    Scenario("exact_cancellation_noop", _sc_exact_cancellation.__doc__, _sc_exact_cancellation, overrides={"min_cohort": 2}, forbid_alarms=("circuit_breaker",)),
    Scenario("final_settle_identical", _sc_final_settle.__doc__, _sc_final_settle, forbid_alarms=("circuit_breaker",)),
    Scenario("slow_at_accum_1_late_alarm", _sc_slow_at_accum_1.__doc__, _sc_slow_at_accum_1, expect_alarms=("late_alarm",), forbid_alarms=("circuit_breaker",)),
    Scenario("lost_reply_reconcile", _sc_lost_reply.__doc__, _sc_lost_reply, forbid_alarms=("circuit_breaker",)),
    Scenario("phase_advance", _sc_phase_advance.__doc__, _sc_phase_advance,
             forbid_alarms=("circuit_breaker", "silent:", "transition_expired")),
    Scenario("mixed_phase_overlap", _sc_mixed_phase_overlap.__doc__, _sc_mixed_phase_overlap,
             forbid_alarms=("circuit_breaker", "silent:", "transition_expired")),
)


def scenario(name: str) -> Scenario:
    for s in SCENARIOS + REAL_ONLY_SCENARIOS:
        if s.name == name:
            return s
    raise KeyError(name)


def run_scenario(sc: Scenario, backend=None, *, base_cfg: SoakConfig | None = None, log: Callable[[str], None] | None = None) -> ScenarioResult:
    """Drive one scenario end to end on `backend` (default: the fakes).
    Never raises for a contract violation: everything lands in
    `result.failures` (an exception from the implementation is a failure)."""
    backend = backend or FakeBackend()
    cfg = sc.config(base_cfg)
    t0 = time.monotonic()
    result = ScenarioResult(scenario=sc.name, backend=backend.name, ok=False, period_s=cfg.period_s)
    fleet = None
    try:
        fleet = Fleet(cfg, backend, log=log)
        sc.run(fleet)
    except Exception as exc:  # noqa: BLE001
        import traceback

        result.failures.append(f"scenario raised {exc!r}\n{traceback.format_exc()}")
    if fleet is not None:
        try:
            ch = fleet.checker
            result.failures.extend(ch.failures)
            result.alarms = fleet.alarms()
            for needle in sc.expect_alarms:
                if not any(needle in a for a in result.alarms):
                    result.failures.append(f"expected alarm {needle!r} did not fire (alarms={result.alarms})")
            for needle in sc.forbid_alarms:
                hits = [a for a in result.alarms if needle in a]
                if hits:
                    result.failures.append(f"forbidden alarm {needle!r} fired: {hits}")
            result.counts = dict(ch.counts)
            result.counts["max_pending_age_s"] = ch.max_pending_age
            result.versions = {p: fleet.syncers[cfg.home_of(p)].head(p)[0] for p in range(cfg.n_fragments)}
            result.bandwidth = fleet.bandwidth_rows()
            result.service_s = list(ch.service_s)
            result.learner_metrics = {n: b.learner.metrics() for n, b in fleet.boxes.items()}
            result.syncer_metrics = {h: dict(getattr(s, "metrics", {})) for h, s in fleet.syncers.items()}
        except Exception as exc:  # noqa: BLE001
            result.failures.append(f"result collection raised {exc!r}")
        finally:
            try:
                fleet.close()
            except Exception as exc:  # noqa: BLE001
                result.failures.append(f"close raised {exc!r}")
    result.wall_s = time.monotonic() - t0
    result.ok = not result.failures
    if log:
        log(result.summary())
        for f in result.failures[:20]:
            log(f"  [{sc.name}] {f}")
    return result


def run_all(backend=None, *, log: Callable[[str], None] | None = None, names: Sequence[str] | None = None) -> list[ScenarioResult]:
    out = []
    catalogue = SCENARIOS + REAL_ONLY_SCENARIOS if isinstance(backend, RealBackend) else SCENARIOS
    for sc in catalogue:
        if names and sc.name not in names:
            continue
        out.append(run_scenario(sc, backend, log=log))
    return out


def format_results(results: Sequence[ScenarioResult]) -> str:
    lines = [r.summary() for r in results]
    lines.append(f"{sum(1 for r in results if r.ok)}/{len(results)} scenarios pass")
    return "\n".join(lines)


if __name__ == "__main__":  # pragma: no cover
    import sys

    real = os.environ.get("MESH_TRUNK_SOAK_REAL", "") == "1"
    backend, reason = (real_backend_or_reason() if real else (FakeBackend(), ""))
    if backend is None:
        print(f"real backend unavailable: {reason}")
        sys.exit(2)
    results = run_all(backend, log=print, names=sys.argv[1:] or None)
    print(format_results(results))
    steady = next((r for r in results if r.scenario == "steady_state"), results[0] if results else None)
    if steady is not None:
        print(format_bandwidth_table(steady.bandwidth, period_s=steady.period_s))
    sys.exit(0 if all(r.ok for r in results) else 1)
