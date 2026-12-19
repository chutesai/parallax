"""Track S1a: wire types, admission vocabulary and order, the round clock,
and the TrunkSyncer loop (NOOP re-credit, commit order, halts + circuit
breaker, checkpoint cadence, golden replay) against in-memory fakes of the
transport and of S1b's merge / outer / publish."""

from __future__ import annotations

import json
import math
import time
from types import SimpleNamespace

import pytest
import torch

from mesh.runtime.canonical_root import Bounds, Member, canonical_json
from mesh.runtime.trunk_client import fragment_digest_of
from mesh.runtime.trunk_syncer import admission as adm
from mesh.runtime.trunk_syncer import syncer as syncer_mod
from mesh.runtime.trunk_syncer.admission import (
    CLOSE_EARLY,
    CLOSE_PERIOD,
    Cohort,
    RoundClock,
    SeenLedger,
    ThroughputClass,
    admit,
    contributor_weight,
)
from mesh.runtime.trunk_syncer.syncer import (
    DefaultControllerCodec,
    FragmentSyncState,
    NotLeader,
    ReplayError,
    SyncerError,
    SyncerLoopConfig,
    TrunkSyncer,
    replay,
    syncer_config_from_env,
)
from mesh.runtime.trunk_syncer.wire import (
    ACCEPTED,
    KIND_NOOP,
    KIND_UPDATE,
    REASON_COHORT,
    REASON_HALT,
    REASON_QUORUM,
    REDUCTION,
    Checkpoint,
    Contributor,
    Envelope,
    LanePacket,
    VersionRecord,
    WireError,
    cid_of,
    rejected,
)

NUMEL = 8
RUN_EPOCH = 7
TERM = 3
H, TAU, SLACK = 24, 2, 24


# --------------------------------------------------------------------------
# fake packets, statistics and S1b functions
# --------------------------------------------------------------------------

def pkt(values) -> bytes:
    return canonical_json([float(v) for v in values])


def deq(data: bytes) -> torch.Tensor:
    return torch.tensor(json.loads(data.decode("utf-8")), dtype=torch.float32)


def fake_stats(cls, fresh, debt, view=None):
    v = deq(fresh)
    vals = [x for x in [v] + ([deq(debt)] if debt else []) if x.numel()]
    finite = all(bool(torch.isfinite(x).all()) for x in vals)
    norm = float(torch.linalg.vector_norm(v)) if (finite and v.numel()) else (0.0 if finite else float("nan"))
    return {
        "finite": finite, "rms": norm / math.sqrt(NUMEL) if finite else float("nan"),
        "max_abs": max([float(x.abs().max()) for x in vals] or [0.0]) if finite else float("nan"),
        "norm": norm, "numel": NUMEL,
    }


def _vec(data: bytes) -> torch.Tensor:
    v = deq(data)
    return v if v.numel() else torch.zeros(NUMEL)          # an EMPTY packet is a zero direction


def fake_merge_class(cohort: Cohort, cls, cfg, *, view, w_full=0.0, version=None):
    envs = cohort.members(cls)
    total = 0.0
    F = torch.zeros(NUMEL)
    Dd = torch.zeros(NUMEL)
    for env in envs:                                  # sequential fp32, sorted node order
        w = float(cohort.weights[env.offer_id])
        fresh, debt = cohort.packets[(env.offer_id, cls)]
        F = F + w * _vec(fresh)
        if debt:
            Dd = Dd + w * _vec(debt)
        total += w
    F = F / total
    Dd = Dd / total
    return SimpleNamespace(
        F=F, Dd=Dd, Qbar=F.clone(), cons=float(torch.linalg.vector_norm(F)), N=1.0, amp=1.5,
        mass=1.0, rho=0.5, n_admitted=len(envs),
    )


def fake_outer_step(u, merge, cfg, ctl, *, version, cls):
    ctl["calls"] = int(ctl.get("calls", 0)) + 1     # in-place mutation: candidate semantics are the syncer's job
    ctl["last_version"] = int(version)
    lr, mu = float(cfg.lr), float(cfg.mu)
    if getattr(cfg, "memory_mode", "control") == "candidate":
        mu *= 0.5                                                               # the candidate arm changes the math
    u_new = mu * u + merge.F
    boost = 8.0 if getattr(cfg, "rda_cap_ref", "qbar") == "cons" else 1.0     # an "arm" that steps 8x larger
    return SimpleNamespace(
        D_exact=boost * lr * (merge.F + merge.Dd), M=lr * mu * u, u_new=u_new, s_debt=float(cfg.s_debt),
        stats={"mu_eff": mu, "note": "ignored",
               "candidate": 1.0 if getattr(cfg, "memory_mode", "control") == "candidate" else 0.0},
    )


def fake_publish(pub_old, steps, cfg, *, views, version=None, bounds=None, rms_history=()):
    """One dense blob of the whole outer update (round 3: no residual lane)."""
    delta = torch.zeros(NUMEL)
    for cls in sorted(steps):
        delta = delta + steps[cls].D_exact + steps[cls].M
    if getattr(cfg, "poison", False):
        delta = delta + 1000.0
    pub_new = (pub_old.float() + delta).to(torch.bfloat16)
    return SimpleNamespace(
        blob=pkt(delta.tolist()), pub_new=pub_new, digest=fragment_digest_of({"pub": pub_new}),
        stats={"blob_bytes": len(pkt(delta.tolist())), "r0": 0.3, "xs": 0.1,
               "zero_update": 1.0 if getattr(cfg, "flag_zero", False) else 0.0},
    )


def content(d):
    """State digests without the version (a NOOP advances the version, never the state)."""
    return {k: v for k, v in dict(d).items() if k != "version"}


def fake_install(pub_old, blob):
    """The box-side contract for the JSON fake blobs: pub_new = bf16(pub_old + delta)."""
    return (pub_old.float() + deq(blob)).to(torch.bfloat16)


def no_identity(env, lane, fresh, debt, view=None):
    return None


def make_cfg(**kw):
    base = dict(lr=0.5, mu=0.5, s_debt=0.25, poison=False)
    base.update(kw)
    return SimpleNamespace(**base)


# --------------------------------------------------------------------------
# fake transport
# --------------------------------------------------------------------------

class CoarseTransport:
    """In-memory relay with the tracks-file protocol only: envelope queue,
    blob/record/head stores, checkpoint store, one-call `publish`."""

    def __init__(self, *, term=TERM, not_leader=False, lease_grant=None):
        self.term = term
        self.not_leader = not_leader
        self.lease_grant = lease_grant     # None: bare term; dict: {holder, term, token, ttl_s}
        self.renew_fail = False
        self.lease_calls = 0
        self.renew_calls = 0
        self.queue = []
        self.blobs = {}
        self.records = {}          # (p, version) -> [record, committed]
        self.heads = {}
        self.checkpoints = []
        self.retained = []
        self.log = []
        self.packets = {}          # (offer_id, cls) -> (fresh, debt) as pulled
        self.syncer = None
        self.publish_calls = []
        self.creds_seen = []
        self.fail_commit = None    # None | "lost_ack" | "refuse" | "conflict"
        self.fail_commit_persistent = False
        self.reject_checkpoints = False
        self.ckpt_ack = None       # None (no ack) | dict {accepted, replicas, replica_errors[, replication]}
        self.ckpt_states = []      # scripted checkpoint_state() answers (async replication)

    def checkpoint_state(self, fragment_id, version=None):
        if not self.ckpt_states:
            return {"stored": True, "version": version, "replicas": 0, "required": 2, "replication": "pending", "replica_errors": []}
        return dict(self.ckpt_states.pop(0))

    def push(self, env, packets):
        self.queue.append((len(self.queue) + 1, env, dict(packets)))

    def pull_envelopes(self, fragment_ids, since_seq):
        out = []
        for seq, env, packets in self.queue:
            if seq > since_seq and env.fragment_id in fragment_ids:
                out.append((seq, env, packets))
                for lane in env.lanes:
                    self.packets[(env.offer_id, lane.cls)] = (
                        packets[(lane.cls, "fresh")], packets.get((lane.cls, "debt"), b""),
                    )
        return out

    def lease(self, fragment_ids, *, genesis=None):
        self.lease_calls += 1
        if genesis:
            self.genesis = dict(genesis)
        if self.not_leader:
            raise NotLeader(self.not_leader if isinstance(self.not_leader, str) else "no")
        if self.lease_grant is not None:
            self.term = int(self.lease_grant["term"])      # the transport's view follows its grant
            return dict(self.lease_grant)
        return self.term

    def register_genesis(self, genesis):
        self.registered = dict(genesis)

    def close(self):
        self.closed = True

    def renew_lease(self, creds, fragment_ids):
        self.renew_calls += 1
        if self.renew_fail:
            raise NotLeader("held")
        assert creds["term"] == self.lease_grant["term"] and creds["token"] == self.lease_grant["token"]
        self.lease_grant = {**self.lease_grant, "token": f"{self.lease_grant['token']}+"}
        self.term = int(self.lease_grant["term"])
        return dict(self.lease_grant)

    def _check_lease(self, lease):
        self.creds_seen.append(lease)
        if self.lease_grant is not None:
            assert lease == {"holder": self.lease_grant["holder"], "term": self.lease_grant["term"],
                             "token": self.lease_grant["token"]}

    def _commit_fault(self, record):
        """Failure injection at the durable commit: the outcome the relay
        would report afterwards decides what the syncer must do."""
        fault = self.fail_commit
        if not self.fail_commit_persistent:
            self.fail_commit = None
        if fault == "lost_ack":
            self.records[(record.fragment_id, record.version)] = [record, True]
            self.heads[record.fragment_id] = (record.version, record.digest)
            raise ConnectionError("reply lost")
        if fault == "refuse":
            raise ConnectionError("relay unreachable")
        if fault == "conflict":
            foreign = VersionRecord.from_dict({**record.to_dict(), "code_version": "someone-else"})
            self.records[(record.fragment_id, record.version)] = [foreign, True]
            self.heads[record.fragment_id] = (record.version, record.digest)
            raise ConnectionError("reply lost")

    def version_state(self, fragment_id, version):
        entry = self.records.get((fragment_id, version))
        if entry is None:
            return {"outcome": "absent", "record_hash": ""}
        return {"outcome": "committed" if entry[1] else "uncommitted", "record_hash": entry[0].hash}

    # coarse commit
    def publish(self, record, blob, *, lease=None):
        self._check_lease(lease)
        self._commit_fault(record)
        if blob is not None:
            self.blobs[record.blob_cid] = bytes(blob)
        self.records[(record.fragment_id, record.version)] = [record, True]
        self.heads[record.fragment_id] = (record.version, record.digest)
        self.publish_calls.append((record.version, blob is not None, self.syncer.head(record.fragment_id)[0] if self.syncer else None))

    def put_checkpoint(self, ckpt, payloads):
        if self.reject_checkpoints:
            raise ConnectionError("replicas down")
        assert set(payloads) == {"pub", "u", "controller", "meta"}
        assert cid_of(payloads["pub"]) == ckpt.pub_cid and cid_of(payloads["u"]) == ckpt.u_cid
        assert cid_of(payloads["controller"]) == ckpt.controller_cid and cid_of(payloads["meta"]) == ckpt.meta_cid
        self.checkpoints.append((ckpt, dict(payloads)))
        self.log.append(("checkpoint", ckpt.fragment_id, ckpt.version))
        return dict(self.ckpt_ack) if self.ckpt_ack is not None else None

    def retain_until(self, fragment_id, version):
        self.retained.append((fragment_id, version))

    def committed_records(self, p):
        return [r for (pp, _v), (r, c) in sorted(self.records.items()) if pp == p and c]


class FakeTransport(CoarseTransport):
    """The coarse relay plus the fine-grained commit trio, which asserts
    section 4.3's order: blob durable before the record, the record before
    the head, and the syncer's state swapped only after the durable head."""

    def put_blob(self, fragment_id, version, cid, blob):
        assert cid_of(blob) == cid
        self.blobs[cid] = bytes(blob)
        self.log.append(("blob", fragment_id, version))

    def put_record(self, record, *, committed, lease=None):
        assert committed is False
        self._check_lease(lease)
        if record.kind == KIND_UPDATE:
            assert record.blob_cid in self.blobs, "record before its blob was durable"
        if self.syncer is not None:                       # head not yet exposed: state not swapped
            assert self.syncer.head(record.fragment_id)[0] == record.version - 1
        self.records[(record.fragment_id, record.version)] = [record, False]
        self.log.append(("record", record.fragment_id, record.version))

    def commit_record(self, record, *, lease=None):
        self._check_lease(lease)
        self._commit_fault(record)
        entry = self.records[(record.fragment_id, record.version)]
        assert entry[1] is False
        if self.syncer is not None:                       # the local swap follows the durable head
            assert self.syncer.head(record.fragment_id)[0] == record.version - 1
        entry[1] = True
        self.heads[record.fragment_id] = (record.version, record.digest)
        self.log.append(("head", record.fragment_id, record.version))

    def publish(self, record, blob, *, lease=None):
        raise AssertionError("a fine-grained transport is driven through the trio, never publish()")


class FakeClock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t

    def advance(self, dt):
        self.t += dt


# --------------------------------------------------------------------------
# builders
# --------------------------------------------------------------------------

def lane(cls, fresh, debt=None, *, g_norm=1.0, e_norm=0.5):
    fresh_b = pkt(fresh)
    debt_b = pkt(debt) if debt is not None else b""
    packet = LanePacket(
        cls=cls, g_norm=g_norm, e_norm=e_norm, fresh_cid=cid_of(fresh_b),
        debt_cid=cid_of(debt_b) if debt is not None else "", fresh_bytes=len(fresh_b), debt_bytes=len(debt_b),
    )
    packets = {(cls, "fresh"): fresh_b}
    if debt is not None:
        packets[(cls, "debt")] = debt_b
    return packet, packets


def make_env(node, version, digest, *, inc=1, rda=None, rda_debt=None, avg=None, tokens=1000, steps=H,
             term=TERM, run_epoch=RUN_EPOCH, offer_id=None, fragment_id=0, step_s=8.0, density=0.125):
    lanes, packets = [], {}
    if avg is not None:
        p, pk = lane("avg", avg)
        lanes.append(p)
        packets.update(pk)
    if rda is None and avg is None:
        rda = [0.01 * node * (k + 1) for k in range(NUMEL)]
    if rda is not None:
        p, pk = lane("rda", rda, rda_debt)
        lanes.append(p)
        packets.update(pk)
    env = Envelope(
        run_epoch=run_epoch, term=term, fragment_id=fragment_id, version=version, node_id=node,
        incarnation=inc, offer_id=offer_id or f"o{node}-{fragment_id}-{version}", c_tokens=tokens, c_steps=steps,
        base_digest=digest, lanes=tuple(lanes), step_s=step_s, density=density,
    )
    return env, packets


def node_packets(node, *, debt=True):
    return (
        [0.01 * node * (k + 1) for k in range(NUMEL)],
        [0.001 * node] * NUMEL if debt else None,
        [0.02 * node] * NUMEL,
    )


def roster_owners(*nodes, learners=()):
    out = {n: Member(incarnation=1, weight=1.0, owner=True) for n in nodes}
    out.update({n: Member(incarnation=1, weight=1.0, owner=False) for n in learners})
    return out


def throughput_for(roster, max_tps=100):
    return {n: ThroughputClass(max_tps) for n in roster}


BOUNDS = Bounds(
    "t", max_offer_rms=10.0, max_offer_abs=100.0, max_aggregate_rms=10.0, max_aggregate_abs=100.0,
    max_cumulative_rms=1e6, cumulative_window=4,
)


def loop_cfg(**kw):
    base = dict(H=H, tau=TAU, slack_steps=SLACK, min_cohort=3, quorum_owners=1, grace_gamma=0.0,
                close_budget="100", absolute_every=2, keep_blobs=8, max_consecutive_halts=3,
                step_s_init=8.0, live_seed_roster=False, ckpt_min_replicas=0,
                deadline_participation=False)  # legacy clock parity; policy tests opt in below
    base.update(kw)
    return SyncerLoopConfig(**base)


def build(roster=None, *, fragments=(0,), fine_grained=True, cfg=None, lc=None, not_leader=False,
          transport=None, states=None, clock=None, **kw):
    roster = roster or roster_owners(1, 2, 3, learners=(4,))
    transport = transport or (FakeTransport if fine_grained else CoarseTransport)(not_leader=not_leader)
    clock = clock or FakeClock()
    states = states or {
        p: FragmentSyncState.genesis(p, torch.full((NUMEL,), 0.5, dtype=torch.bfloat16), ctl={"calls": 0})
        for p in fragments
    }
    cfg = cfg or make_cfg()
    kw.setdefault("identity_fn", no_identity)
    kw.setdefault("install_fn", fake_install)
    kw.setdefault("holder", "syncer-test")
    s = TrunkSyncer(
        transport=transport, states=states, roster=roster, throughput=throughput_for(roster), bounds=kw.pop("bounds", BOUNDS),
        run_epoch=RUN_EPOCH, loop_cfg=lc or loop_cfg(), cfg=cfg, clock=clock,
        merge_fn=fake_merge_class, outer_fn=fake_outer_step, publish_fn=fake_publish, stats_fn=fake_stats,
        code_version="test", **kw,
    )
    transport.syncer = s
    return s, transport, clock, cfg


def send(s, transport, node, *, p=0, version=None, **kw):
    version = s.head(p)[0] if version is None else version
    digest = s.head(p)[1] if version == s.head(p)[0] else "stale-digest"
    rda, debt, avg = node_packets(node)
    kw.setdefault("rda", rda)
    kw.setdefault("rda_debt", debt)
    kw.setdefault("avg", avg)
    env, packets = make_env(node, version, kw.pop("digest", digest), fragment_id=p, **kw)
    transport.push(env, packets)
    return env


# --------------------------------------------------------------------------
# wire
# --------------------------------------------------------------------------

def _contrib(node=1, disposition=ACCEPTED, weight=2.0, s_debt=0.25, offer=None, density=0.125):
    return Contributor(
        node_id=node, incarnation=1, offer_id=offer or f"o{node}", c_tokens=100, c_steps=10,
        weight=weight if disposition == ACCEPTED else 0.0,
        per_class={"rda": {"g_norm": 1.0, "e_norm": 0.5, "n_used": 1.0, "s_debt": s_debt}},
        disposition=disposition, step_s=8.0, density=density,
    )


def _record(kind=KIND_UPDATE, reason="", rows=None, **kw):
    rows = (_contrib(1),) if rows is None else rows
    args = dict(
        run_epoch=RUN_EPOCH, term=TERM, fragment_id=0, version=1, kind=kind, reason=reason,
        digest="dA" if kind == KIND_UPDATE else "d0", prev_digest="d0",
        blob_cid=cid_of(b"blob") if kind == KIND_UPDATE else "", contributors=rows,
        stats={"owners": 1.0, "rda.cons": 0.5}, reduction=REDUCTION, code_version="x", env_digest="e",
    )
    args.update(kw)
    return VersionRecord(**args)


def test_wire_round_trips_and_hashes_are_stable():
    env, _ = make_env(1, 4, "d4", rda=[0.1] * NUMEL, rda_debt=[0.01] * NUMEL, avg=[0.2] * NUMEL, step_s=7.5, density=0.0625)
    assert Envelope.from_dict(json.loads(canonical_json(env.to_dict()))) == env
    assert env.hash == Envelope.from_dict(env.to_dict()).hash
    assert env.classes == ("avg", "rda") and env.slot == (1, 1, 0, 4) and env.step_s == 7.5 and env.density == 0.0625
    legacy = dict(env.to_dict())
    legacy.pop("step_s"), legacy.pop("density")
    assert Envelope.from_dict(legacy).step_s == 0.0                # unreported
    rec = _record(rows=(Contributor(node_id=1, incarnation=1, offer_id="o1", c_tokens=100, c_steps=10, weight=2.0,
                                    per_class={"rda": {"g_norm": 1.0, "e_norm": 0.5, "n_used": 1.0, "s_debt": 0.25}},
                                    disposition=ACCEPTED, step_s=7.5, density=0.0625),))
    back = VersionRecord.from_dict(json.loads(rec.canonical_bytes()))
    assert back == rec and back.hash == rec.hash and back.contributors[0].step_s == 7.5
    assert rec.disposition_of("o1", 1).accepted and rec.disposition_of("o1", 2) is None   # dead incarnation == late
    noop = _record(kind=KIND_NOOP, reason=REASON_QUORUM, rows=(), version=2, prev_digest="d1", digest="d1")
    assert noop.version == 2 and noop.digest == noop.prev_digest and noop.final is False   # a NOOP consumes the version
    fin = _record(kind=KIND_NOOP, reason="final", rows=(_contrib(1, "rejected:final"),), version=3, prev_digest="d1",
                  digest="d1", final=True)
    assert fin.final and VersionRecord.from_dict(json.loads(fin.canonical_bytes())) == fin
    assert VersionRecord.from_dict({k: v for k, v in noop.to_dict().items() if k != "final"}).final is False
    implied = _record(kind=KIND_NOOP, reason="final", rows=(), digest="d0")       # reason final IS the seal
    assert implied.final is True and implied.hash == VersionRecord.from_dict({**implied.to_dict(), "final": True}).hash
    ck = Checkpoint(fragment_id=0, version=8, term=TERM, run_epoch=RUN_EPOCH, roster_epoch=2, ingest_seq=40,
                    pub_cid="a", u_cid="b", controller_cid="d", digest="dg", env_digest="e")
    assert Checkpoint.from_dict(ck.to_dict()) == ck and len(ck.hash) == 32 and ck.cids == ("a", "b", "d")
    with pytest.raises(TypeError):
        rec.stats["owners"] = 2.0          # frozen metadata
    assert rejected("quorum") == "rejected:quorum"


@pytest.mark.parametrize("bad", [
    lambda: LanePacket(cls="foo", g_norm=1, e_norm=1, fresh_cid="x", debt_cid="", fresh_bytes=1, debt_bytes=0),
    lambda: LanePacket(cls="rda", g_norm=float("nan"), e_norm=1, fresh_cid="x", debt_cid="", fresh_bytes=1, debt_bytes=0),
    lambda: LanePacket(cls="rda", g_norm=1, e_norm=1, fresh_cid="x", debt_cid="", fresh_bytes=1, debt_bytes=3),
    lambda: LanePacket(cls="rda", g_norm=1, e_norm=-1, fresh_cid="x", debt_cid="", fresh_bytes=1, debt_bytes=0),
    lambda: make_env(1, -1, "d")[0],                                  # version >= 0
    lambda: make_env(1, 0, "d", steps=0)[0],                          # steps >= 1
    lambda: make_env(1, 0, "d", step_s=-1.0)[0],
    lambda: make_env(1, 0, "d", step_s=float("inf"))[0],
    lambda: make_env(1, 0, "d", density=1.5)[0],
    lambda: _contrib(density=2.0),
    lambda: Checkpoint(fragment_id=0, version=1, term=1, run_epoch=1, roster_epoch=-1, ingest_seq=0,
                       pub_cid="a", u_cid="b", controller_cid="c", digest="d", env_digest="e"),
    lambda: Envelope(run_epoch=1, term=1, fragment_id=0, version=0, node_id=1, incarnation=1, offer_id="",
                     c_tokens=1, c_steps=1, base_digest="d", lanes=(lane("rda", [1.0])[0],)),
    lambda: Envelope(run_epoch=1, term=1, fragment_id=0, version=0, node_id=1, incarnation=1, offer_id="o",
                     c_tokens=1, c_steps=1, base_digest="d", lanes=()),
    lambda: Envelope(run_epoch=1, term=1, fragment_id=0, version=0, node_id=1, incarnation=1, offer_id="o",
                     c_tokens=1, c_steps=1, base_digest="d",
                     lanes=(lane("rda", [1.0])[0], lane("avg", [1.0])[0])),       # unsorted lanes
    lambda: _contrib(disposition="late"),
    lambda: _contrib(disposition="rejected:"),
    lambda: _contrib(weight=0.0),                                     # accepted needs weight > 0
    lambda: _contrib(s_debt=1.5),
    lambda: Contributor(node_id=1, incarnation=1, offer_id="o", c_tokens=1, c_steps=1, weight=1.0,
                        per_class={"rda": {"g_norm": 1.0, "e_norm": 0.0, "n_used": 0.0}}, disposition=ACCEPTED),
    lambda: _record(rows=(_contrib(2), _contrib(1))),                 # unsorted contributors
    lambda: _record(rows=(_contrib(1), _contrib(1))),                 # duplicate offer id
    lambda: _record(version=0),
    lambda: _record(kind=KIND_NOOP, reason=REASON_QUORUM, rows=(_contrib(1),)),          # NOOP with accepted row
    lambda: _record(kind=KIND_NOOP, reason="", rows=(_contrib(1, "rejected:quorum"),)),
    lambda: _record(kind=KIND_NOOP, reason=REASON_QUORUM, digest="dX", rows=()),         # NOOP changes digest
    lambda: _record(kind=KIND_NOOP, reason=REASON_QUORUM, blob_cid="b", rows=()),
    lambda: _record(blob_cid=""),
    lambda: _record(reason="quorum"),
    lambda: _record(rows=(_contrib(1, "rejected:x"),)),               # UPDATE needs an accepted row
    lambda: _record(stats={"a": float("inf")}),
    lambda: _record(kind="MERGE"),
    lambda: _record(final=True),                                          # final is a NOOP
    lambda: _record(kind=KIND_NOOP, reason=REASON_QUORUM, rows=(), final=True),   # final needs reason final
    lambda: Contributor(node_id=1, incarnation=1, offer_id="o", c_tokens=1, c_steps=1, weight=1.0,
                        per_class={}, disposition=ACCEPTED),                       # accepted rows account for a class
    lambda: _record(rows=(_contrib(1), Contributor(                                # accepted rows: ONE class set
        node_id=2, incarnation=1, offer_id="o2", c_tokens=100, c_steps=10, weight=2.0, disposition=ACCEPTED,
        per_class={"avg": {"g_norm": 1.0, "e_norm": 0.0, "n_used": 0.0, "s_debt": 0.0},
                   "rda": {"g_norm": 1.0, "e_norm": 0.5, "n_used": 1.0, "s_debt": 0.25}}))),
])
def test_wire_validation_rejects(bad):
    with pytest.raises((WireError, ValueError)):
        bad()


# --------------------------------------------------------------------------
# admission
# --------------------------------------------------------------------------

class Ctx:
    def __init__(self):
        self.roster = {1: Member(incarnation=3, weight=1.0, owner=True), 2: Member(incarnation=1, weight=0.5, owner=False),
                       5: Member(incarnation=1, weight=0.0, owner=False)}
        self.throughput = {1: ThroughputClass(100), 2: ThroughputClass(100), 5: ThroughputClass(100)}
        self.bounds = Bounds("t", max_offer_rms=1.0, max_offer_abs=5.0)
        self.seen = SeenLedger()
        self.kw = dict(run_epoch=RUN_EPOCH, head_version=4, head_digest="d4", roster=self.roster, term=TERM,
                       seen=self.seen, bounds=self.bounds, throughput=self.throughput, H=H, tau=TAU, slack_steps=SLACK)

    def env(self, **kw):
        kw.setdefault("inc", 3)
        kw.setdefault("rda", [0.1] * NUMEL)
        return make_env(kw.pop("node", 1), kw.pop("version", 4), kw.pop("digest", "d4"), **kw)[0]

    def admit(self, env, stats=None, **over):
        stats = {"rda": {"finite": True, "rms": 0.1, "max_abs": 0.1}} if stats is None else stats
        kw = dict(self.kw)
        kw.update(over)
        return admit(env, lane_stats=stats, **kw)


def test_admission_reasons_each_reachable_in_order():
    c = Ctx()
    ok = c.admit(c.env())
    assert ok.ok and ok.reason == "admitted" and ok.weight == 1.0
    learner = c.admit(c.env(node=2, inc=1))
    assert learner.ok and learner.weight == 0.5
    assert c.admit(c.env(run_epoch=RUN_EPOCH + 1)).reason == "wrong_epoch"
    assert c.admit(c.env(term=TERM - 1)).reason == "stale_term"
    assert c.admit(c.env(node=9, inc=1)).reason == "not_member"
    assert c.admit(c.env(inc=2)).reason == "stale_incarnation"
    assert c.admit(c.env(node=5, inc=1)).reason == "zero_weight"
    assert c.admit(c.env(version=3, digest="d3")).reason == "stale_version"
    assert c.admit(c.env(version=5, digest="d5")).reason == "unknown_version"
    assert c.admit(c.env(digest="dX")).reason == "wrong_root"
    c.seen.add(c.env(offer_id="first"))
    assert c.admit(c.env(offer_id="second")).reason == "duplicate_slot"
    newer = c.admit(c.env(offer_id="third", inc=4))              # a NEWER incarnation is current: a new slot
    assert newer.ok and newer.weight == 1.0
    assert c.admit(c.env(offer_id="fourth", inc=2)).reason == "stale_incarnation"
    c.seen.slots.clear()
    assert c.admit(c.env(steps=H + TAU + SLACK + 1)).reason == "steps_bound"
    assert c.admit(c.env(steps=H + TAU + SLACK)).ok
    zero_steps = c.env()
    object.__setattr__(zero_steps, "c_steps", 0)                     # bypass wire validation: predicate still refuses
    assert c.admit(zero_steps).reason == "steps_bound"
    assert c.admit(c.env(), throughput={}).reason == "no_throughput_class"
    assert c.admit(c.env(tokens=0)).reason == "tokens_bound"
    assert c.admit(c.env(tokens=H * 100 + 1)).reason == "tokens_bound"
    assert c.admit(c.env(tokens=H * 100)).ok
    assert c.admit(c.env(), required_classes=("avg", "rda")).reason == "missing_class"
    both_empty = c.env(rda=[0.1] * NUMEL, avg=[])                      # an EMPTY avg packet (norm 0) is legal
    assert both_empty.lane("avg").fresh_bytes == len(pkt([]))
    assert c.admit(both_empty, stats={"rda": {"finite": True, "rms": 0.1, "max_abs": 0.1},
                                      "avg": {"finite": True, "rms": 0.0, "max_abs": 0.0, "norm": 0.0}},
                   required_classes=("avg", "rda")).ok
    assert c.admit(c.env(), stats={}).reason == "nonfinite"           # statistics are mandatory per lane
    assert c.admit(c.env(), stats={"rda": {"finite": False, "rms": 0.0, "max_abs": 0.0}}).reason == "nonfinite"
    assert c.admit(c.env(), stats={"rda": {"finite": True, "rms": float("nan"), "max_abs": 0.0}}).reason == "nonfinite"
    assert c.admit(c.env(), stats={"rda": {"finite": True, "rms": 1.5, "max_abs": 0.0}}).reason == "rms_bound"
    assert c.admit(c.env(), stats={"rda": {"finite": True, "rms": 0.5, "max_abs": 6.0}}).reason == "abs_bound"
    both = c.env(rda=[0.1] * NUMEL, avg=[0.1] * NUMEL)
    assert c.admit(both, stats={"rda": {"finite": True, "rms": 0.1, "max_abs": 0.1}}).reason == "nonfinite"
    assert c.admit(both, stats={"rda": {"finite": True, "rms": 0.1, "max_abs": 0.1},
                                "avg": {"finite": True, "rms": 0.1, "max_abs": 9.0}}).reason == "abs_bound"
    c.seen.add(c.env(offer_id="dup"))
    c.seen.slots.clear()
    assert c.admit(c.env(offer_id="dup")).reason == "duplicate"
    # order: the earliest failing predicate names the refusal
    assert c.admit(c.env(version=3, digest="dX", term=TERM - 1)).reason == "stale_term"
    assert c.admit(c.env(version=3, digest="dX")).reason == "stale_version"
    assert c.admit(c.env(digest="dX", offer_id="dup")).reason == "wrong_root"
    assert c.admit(c.env(offer_id="dup"), stats={"rda": {"finite": True, "rms": 9.0, "max_abs": 0.0}}).reason == "rms_bound"
    assert c.admit(c.env(offer_id="dup", tokens=0)).reason == "tokens_bound"
    assert c.admit(c.env(offer_id="dup"), required_classes=("avg",)).reason == "missing_class"
    assert set(adm.REFUSAL_REASONS) >= {
        "wrong_epoch", "stale_term", "not_member", "stale_incarnation", "zero_weight", "stale_version",
        "unknown_version", "wrong_root", "duplicate_slot", "steps_bound", "no_throughput_class", "tokens_bound",
        "missing_class", "nonfinite", "rms_bound", "abs_bound", "duplicate",
    }


def test_seen_ledger_one_envelope_per_slot_and_pruning():
    s = SeenLedger()
    e = make_env(1, 4, "d")[0]
    s.add(e)
    assert s.has_slot(1, 1, 0, 4) and s.has_offer(e.offer_id) and (1, 1, 0, 4) in s and e.offer_id in s
    assert not s.has_slot(1, 2, 0, 4)                               # a newer incarnation is another slot
    s.forget_slots_below(0, 5)
    assert not s.has_slot(1, 1, 0, 4) and s.has_offer(e.offer_id)   # offer ids are never forgotten


def test_contributor_weight_is_dd_weight_times_role():
    assert contributor_weight(1000, 24, 1.0) == pytest.approx(1000 * (1000 / 24))
    assert contributor_weight(1000, 24, 0.5, quality_exp=0.5) == pytest.approx(1000 * math.sqrt(1000 / 24) * 0.5)
    with pytest.raises(ValueError):
        contributor_weight(10, 0, 1.0)


def test_cohort_validates_canonical_order_and_completeness():
    e1 = make_env(1, 0, "d")[0]
    e2 = make_env(2, 0, "d")[0]
    packets = {(e.offer_id, "rda"): (b"f", b"") for e in (e1, e2)}
    weights = {e.offer_id: 1.0 for e in (e1, e2)}
    c = Cohort(fragment_id=0, version=0, envelopes=(e1, e2), packets=packets, weights=weights, owners=2)
    assert c.n == 2 and c.members("rda") == (e1, e2) and c.members("avg") == () and c.total_weight() == 2.0
    with pytest.raises(ValueError):
        Cohort(fragment_id=0, version=0, envelopes=(e2, e1), packets=packets, weights=weights, owners=2)
    with pytest.raises(ValueError):
        Cohort(fragment_id=0, version=0, envelopes=(e1,), packets={}, weights=weights, owners=1)


# --------------------------------------------------------------------------
# round clock
# --------------------------------------------------------------------------

def make_clock(**kw):
    base = dict(H=H, tau=TAU, quorum_owners=1, min_cohort=3, grace_gamma=0.5, close_budget="period",
                step_s_init=10.0, ema_alpha=0.5)
    base.update(kw)
    return RoundClock(**base)


def test_clock_early_close_requires_owner_quorum_and_cohort_and_grace():
    c = make_clock()
    c.open(0, now=0.0)
    assert c.period_s == H * 10.0 and c.poll(1.0) is None
    c.note_admitted(owner=True, in_cohort=True, now=1.0)     # one fast owner
    assert c.poll(2.0) is None and c.poll(c.period_s - 0.001) is None
    c.note_admitted(owner=False, in_cohort=True, now=2.0)
    assert c.poll(3.0) is None                                # cohort 2 < 3
    c.note_admitted(owner=False, in_cohort=True, now=3.0)     # cohort met at t=3
    assert c.cohort_met_at == 3.0 and c.quorum_met()
    grace = c.grace()
    assert grace == pytest.approx(0.5 * TAU * 10.0) and 0 < grace <= c.grace_max()
    assert c.poll(3.0 + grace - 0.01) is None                 # grace not elapsed
    d = c.poll(3.0 + grace)
    assert d is not None and d.reason == CLOSE_EARLY and d.owners == 1 and d.cohort == 3
    c.close(d, now=3.0 + grace, sync_s=2.0)
    assert not c.is_open and c.quorum_ema == pytest.approx(0.5 * 3.0) and c.sync_ema == pytest.approx(1.0)
    assert c.poll(1e9) is None                                # closed: nothing to poll


def test_clock_single_fast_owner_with_zero_grace_waits_for_the_period():
    c = make_clock(grace_gamma=0.0, close_budget=100.0)
    c.open(0, now=0.0)
    c.note_admitted(owner=True, in_cohort=True, now=0.0)
    assert c.grace() == 0.0
    assert c.poll(0.0) is None and c.poll(99.9) is None
    d = c.poll(100.0)
    assert d.reason == CLOSE_PERIOD and d.cohort == 1
    c.close(d, now=100.0)
    assert c.quorum_ema == pytest.approx(0.5 * 100.0)         # a round that never met quorum earns no grace
    c.open(1, now=100.0)
    for _ in range(3):
        c.note_admitted(owner=True, in_cohort=True, now=100.0)
    assert c.poll(100.0).reason == CLOSE_EARLY                # zero grace + both thresholds => immediate


def test_clock_grace_clamps_and_owner_without_direction_does_not_count():
    c = make_clock(grace_gamma=5.0)
    assert c.grace() == c.grace_max() == TAU * 10.0           # clamp at tau x step_ema
    c.note_sync_time(1e6)
    assert c.slack() < 0 and c.grace() == 0.0                 # negative slack => zero grace
    c.open(0, now=0.0)
    c.note_admitted(owner=True, in_cohort=False, now=0.0)     # zero rda packet: owner counts, cohort does not
    assert c.owners == 1 and c.cohort == 0 and not c.quorum_met()
    with pytest.raises(RuntimeError):
        c.open(1, now=0.0)                                    # still open


def test_clock_step_time_estimator_uses_per_node_cadence_median_as_fallback():
    c = make_clock(ema_alpha=1.0)
    c.open(0, now=0.0)
    c.note_arrival(1, now=0.0)
    c.note_arrival(1, now=H * 8.0)                            # 8 s/step sample
    assert c.step_ema == pytest.approx(8.0)
    c.note_arrival(1, now=H * 8.0 + H * 8.0 * 4)              # skipped boundaries: outlier, ignored
    assert c.step_ema == pytest.approx(8.0)
    c.note_arrival(2, now=0.0)
    c.note_arrival(2, now=H * 12.0)
    assert c.step_ema == pytest.approx(10.0)                  # median of {8, 12}
    c.observe_step_time(6.0)
    assert c.step_ema == pytest.approx(6.0)
    assert c.snapshot()["open"] is True and c.reported_p50() is None


def test_clock_reported_step_s_drives_the_ema_and_cadence_is_ignored():
    c = make_clock(ema_alpha=1.0)
    c.open(0, now=0.0)
    c.note_report(1, 6.0, now=0.0)
    c.note_report(2, 12.0, now=0.0)
    assert c.step_ema == pytest.approx(9.0) and c.reported_p50(0.0) == pytest.approx(9.0)
    c.note_report(3, 0.0, now=0.0)
    c.note_report(3, 0.0, now=H * 30.0)                       # cadence sample of a non-reporter: not used
    assert c.step_ema == pytest.approx(9.0)
    c.note_report(1, 6.0, now=H * 9.0 * 10)                   # nodes 2's report is stale now: p50 over {6}
    assert c.reported_p50(H * 9.0 * 10) == pytest.approx(6.0)


def test_clock_early_close_waits_for_live_members_first_boundary():
    c = make_clock(grace_gamma=0.0, close_budget=1000.0, step_s_init=10.0)
    c.open(0, now=0.0)
    for n in (1, 2, 3):
        c.note_sent(n, now=0.0)
        c.note_admitted(owner=True, in_cohort=True, now=0.0)
    live = {1: 10.0, 2: 10.0, 3: 10.0, 4: 10.0}
    assert c.poll(0.0) is not None                            # without a live roster: closes on quorum + cohort
    assert c.poll(0.0, live=live) is None                     # member 4 has not had a boundary yet
    assert c.pending_members(live, 0.0) == [4] and c.late_members(live) == [4]
    assert c.poll(H * 10.0 - 0.01, live=live) is None
    d = c.poll(H * 10.0, live=live)                           # one period at ITS step time since open
    assert d.reason == CLOSE_EARLY and d.live == 4 and d.late == 1 and d.late_fraction == 0.25 and d.pending == 0
    c.close(d, now=H * 10.0)
    # with history, the schedule follows the member's own last boundary
    c.open(1, now=H * 10.0)
    for n in (1, 2, 3):
        c.note_sent(n, now=H * 10.0)
        c.note_admitted(owner=True, in_cohort=True, now=H * 10.0)
    c.last_send[4] = H * 10.0 - 30.0                          # member 4 sent 30 s before the round opened
    assert c.poll(H * 10.0 + H * 10.0 - 31.0, live=live) is None
    assert c.poll(H * 10.0 + H * 10.0 - 30.0, live=live).reason == CLOSE_EARLY
    c.close(c.poll(H * 10.0 + H * 10.0 - 30.0, live=live), now=H * 10.0 + H * 10.0 - 30.0)
    # the hard close bounds the wait regardless of pending members
    c.close_budget = 50.0
    c.open(2, now=1000.0)
    c.note_sent(1, now=1000.0)
    c.note_admitted(owner=True, in_cohort=True, now=1000.0)
    d = c.poll(1050.0, live=live)
    assert d.reason == CLOSE_PERIOD and d.pending == 3 and d.late == 3
    c.close(d, now=1050.0)
    # eviction undoes the counts and restarts the grace
    c.open(3, now=2000.0)
    for _ in range(3):
        c.note_admitted(owner=True, in_cohort=True, now=2000.0)
    assert c.cohort_met_at == 2000.0
    c.note_evicted(owner=True, in_cohort=True)
    assert c.owners == 2 and c.cohort == 2 and c.cohort_met_at is None


# --------------------------------------------------------------------------
# syncer loop
# --------------------------------------------------------------------------

def test_update_round_records_accepted_rows_and_swaps_candidate_state():
    s, t, clock, cfg = build()
    assert s.start() == TERM
    genesis = s.state(0).digests()
    ctl_before = s.state(0).ctl
    envs = [send(s, t, n) for n in (1, 2, 3, 4)]
    recs = s.tick()
    assert len(recs) == 1
    rec = recs[0]
    assert rec.kind == KIND_UPDATE and rec.version == 1 and rec.prev_digest == genesis["pub"]
    assert [r.node_id for r in rec.contributors] == [1, 2, 3, 4]
    assert all(r.accepted for r in rec.contributors)
    for row, env in zip(rec.contributors, envs):
        assert row.offer_id == env.offer_id and row.weight == pytest.approx(contributor_weight(1000, H, 1.0))
        assert row.per_class["rda"]["s_debt"] == 0.25 and row.per_class["avg"]["s_debt"] == 0.25
        assert row.per_class["rda"]["n_used"] == pytest.approx(fake_stats("rda", pkt(node_packets(env.node_id)[0]), b"")["norm"])
    assert rec.stats["owners"] == 3 and rec.stats["n_admitted"] == 4 and rec.stats["close_early"] == 1.0
    assert rec.stats["rda.cons"] > 0 and rec.stats["rda.mu_eff"] == 0.5 and "rda.note" not in rec.stats
    assert rec.stats["step_s_p50"] == 8.0 and rec.stats["late_fraction"] == 0.0 and rec.stats["live_members"] == 4
    assert rec.stats["pub.r0"] == 0.3 and "r_norm" not in rec.stats
    assert rec.contributors[0].step_s == 8.0 and rec.contributors[0].density == 0.125
    assert rec.blob_cid in t.blobs and t.heads[0] == (1, rec.digest)
    st = s.state(0)
    assert s.head(0) == (1, rec.digest) and st.digests()["pub"] == rec.digest
    assert st.digests()["pub_bytes"] == fragment_digest_of({"pub": st.pub}) == rec.digest
    assert st.digests()["u"] != genesis["u"] and set(st.digests()) == {"pub", "pub_bytes", "u", "controller", "version"}
    assert s.digests(0) == st.digests() and s.digests(0)["version"] == 1 and s.digests(0)["controller"] != genesis["controller"]
    assert st.ctl is not ctl_before and st.ctl["calls"] == 2 and ctl_before["calls"] == 0    # candidate copy
    assert st.halts == 0 and s.clock(0).is_open and s.clock(0).version == 1
    assert s.metrics["trunk_admitted"] == 4 and s.metrics["trunk_records"] == 1


def test_single_fast_owner_cannot_force_noop_and_late_envelope_is_absent():
    s, t, clock, cfg = build()
    s.start()
    send(s, t, 1)
    assert s.tick() == [] and s.tick(50.0) == []              # owner quorum alone never closes early
    clock.t = 100.0
    recs = s.tick()
    assert len(recs) == 1 and recs[0].kind == KIND_NOOP and recs[0].reason == REASON_COHORT
    assert [(r.node_id, r.disposition, r.weight) for r in recs[0].contributors] == [(1, "rejected:cohort", 0.0)]
    assert recs[0].stats["close_early"] == 0.0 and recs[0].stats["waited_s"] == 100.0
    assert recs[0].stats["step_s_p50"] == 8.0 and recs[0].stats["live_members"] == 1   # NOOPs carry it too
    late = send(s, t, 2, version=0)                           # arrives after the close
    s.tick()
    assert s.metrics["trunk_refused:stale_version"] == 1
    clock.t = 200.0
    rec2 = s.tick()[0]
    assert rec2.version == 2 and all(r.offer_id != late.offer_id for r in rec2.contributors)


def test_noop_recredits_everyone_and_leaves_state_untouched():
    roster = roster_owners(1, learners=(4, 5, 6))
    s, t, clock, cfg = build(roster)
    s.start()
    before = content(s.state(0).digests())
    ctl = s.state(0).ctl
    for n in (4, 5, 6):
        send(s, t, n)
    assert s.tick() == []                                     # three learners, no owner: no early close
    clock.t = 100.0
    rec = s.tick()[0]
    assert rec.kind == KIND_NOOP and rec.reason == REASON_QUORUM and rec.blob_cid == "" and rec.digest == rec.prev_digest
    assert [r.disposition for r in rec.contributors] == ["rejected:quorum"] * 3
    assert all(r.weight == 0.0 and r.per_class["rda"]["s_debt"] == 0.0 for r in rec.contributors)
    after = content(s.state(0).digests())
    assert after == before and s.state(0).ctl is ctl and s.head(0) == (1, before["pub"])
    assert t.records[(0, 1)][1] is True and not t.blobs
    # a zero rda packet does not count toward the cohort
    send(s, t, 1, rda=[0.0] * NUMEL, rda_debt=None)
    send(s, t, 4)
    send(s, t, 5)
    assert s.tick() == []
    clock.t = 200.0
    rec = s.tick()[0]
    assert rec.reason == REASON_COHORT and rec.stats["n_rda"] == 2 and rec.stats["owners"] == 1


def test_refusals_of_the_open_version_are_rejected_rows_late_and_duplicates_are_not():
    s, t, clock, cfg = build()
    s.start()
    e1 = send(s, t, 1)
    dup_slot = send(s, t, 1, offer_id="o1-again")            # second envelope for the slot (1, 0, 0)
    send(s, t, 1, offer_id=e1.offer_id)                       # resend: the slot check precedes the id check
    bad_root = send(s, t, 2, digest="wrong")
    bad_bytes = send(s, t, 3)
    t.queue[-1] = (t.queue[-1][0], bad_bytes, {k: b"[1.0]" for k in t.queue[-1][2]})
    e4 = send(s, t, 4)
    ahead, pk = make_env(4, 5, "future", rda=[0.1] * NUMEL, offer_id="ahead")
    t.push(ahead, pk)
    s.tick()
    m = s.metrics
    assert m["trunk_refused:duplicate_slot"] == 2 and m["trunk_refused:wrong_root"] == 1
    assert m["trunk_refused:payload_mismatch"] == 1 and m["trunk_refused:unknown_version"] == 1
    clock.t = 100.0
    rec = s.tick()[0]
    rows = {r.offer_id: r.disposition for r in rec.contributors}
    assert rows[e1.offer_id] == "rejected:cohort"             # admitted, then NOOP (cohort 2): ONE row
    assert rows[e4.offer_id] == "rejected:cohort"
    assert rows[dup_slot.offer_id] == "rejected:duplicate_slot"
    assert rows[bad_root.offer_id] == "rejected:wrong_root"
    assert rows[bad_bytes.offer_id] == "rejected:payload_mismatch"
    assert "ahead" not in rows and len(rows) == 5
    # a reused offer id on a free slot (node 4 at version 1) is `duplicate`, recorded for re-credit
    reuse = send(s, t, 4, offer_id=e4.offer_id)
    for n in (1, 2, 3):
        send(s, t, n)
    rec2 = s.tick()[0]
    assert rec2.kind == KIND_UPDATE and s.metrics["trunk_refused:duplicate"] == 1
    assert {r.offer_id: r.disposition for r in rec2.contributors}[reuse.offer_id] == "rejected:duplicate"
    assert rec2.disposition_of(reuse.offer_id, 1).c_steps == H


def test_commit_order_blob_before_record_before_head():
    s, t, clock, cfg = build()
    s.start()
    for n in (1, 2, 3):
        send(s, t, n)
    s.tick()
    assert [e[0] for e in t.log if e[0] != "checkpoint"] == ["blob", "record", "head"]
    assert t.records[(0, 1)][1] is True and s.head(0) == (1, t.records[(0, 1)][0].digest)
    assert t.creds_seen == [{"holder": "syncer-test", "term": TERM, "token": ""}] * 2   # put_record + commit_record
    # coarse transport: one publish call, the local head swaps right after it
    s2, t2, clock2, _ = build(fine_grained=False)
    s2.start()
    for n in (1, 2, 3):
        send(s2, t2, n)
    rec = s2.tick()[0]
    assert t2.publish_calls == [(1, True, 0)] and s2.head(0) == (1, rec.digest) and t2.heads[0] == (1, rec.digest)


@pytest.mark.parametrize("fine", [True, False])
def test_lost_ack_is_reconciled_and_refused_commit_retries_the_identical_record(fine):
    s, t, clock, cfg = build(fine_grained=fine)
    s.start()
    # 1. the relay committed but the reply was lost: version_state says committed with OUR hash
    t.fail_commit = "lost_ack"
    for n in (1, 2, 3):
        send(s, t, n)
    rec = s.tick()[0]
    assert rec.version == 1 and s.head(0) == (1, rec.digest) and s.metrics["trunk_commit_reconciled"] == 1
    assert t.records[(0, 1)][0].hash == rec.hash and s.snapshot()["inflight"] == []
    # 2. the relay was unreachable: nothing committed, the identical record is retried next tick
    t.fail_commit = "refuse"
    for n in (1, 2, 3):
        send(s, t, n)
    assert s.tick() == [] and s.metrics["trunk_commit_retry"] == 1 and s.snapshot()["inflight"] == [0]
    assert s.head(0) == (1, rec.digest) and s.metrics["trunk_records"] == 1
    inflight = s._inflight[0][0]
    late = send(s, t, 4)                                       # arrives while the record is in flight: next round
    rec2 = s.tick()[0]
    assert rec2 is inflight and rec2.version == 2 and s.head(0) == (2, rec2.digest) and s.metrics["trunk_records"] == 2
    assert late.offer_id not in {r.offer_id for r in rec2.contributors}
    assert s.metrics["trunk_refused:stale_version"] == 1     # its version-1 envelope met a closed round
    # 3. a different record committed at our version: the fragment stops, state untouched
    #    (node 4 is live since its late envelope, so it must send for the round to close early)
    t.fail_commit = "conflict"
    for n in (1, 2, 3, 4):
        send(s, t, n)
    assert s.tick() == [] and s.is_stopped(0) and s.metrics["trunk_commit_conflict"] == 1
    assert s.head(0) == (2, rec2.digest) and s.snapshot()["inflight"] == []


def test_halts_are_noops_that_keep_state_and_trip_the_breaker_after_three():
    s, t, clock, cfg = build()
    s.start()
    genesis = content(s.state(0).digests())
    ctl_before = s.state(0).ctl
    cfg.poison = True
    for v in range(3):
        for n in (1, 2, 3):
            send(s, t, n)
        rec = s.tick()[0]
        assert rec.kind == KIND_NOOP and rec.reason == REASON_HALT and rec.version == v + 1
        assert [r.disposition for r in rec.contributors] == ["rejected:halt"] * 3
        assert rec.stats["halt_consecutive"] == v + 1 and rec.stats["agg_rms"] > 10.0
        assert content(s.state(0).digests()) == genesis and s.state(0).halts == v + 1
        # the controller state the outer step mutated was a COPY: the committed one is untouched
        assert s.state(0).ctl is ctl_before and ctl_before == {"calls": 0}
    assert s.is_stopped(0) and s.metrics["trunk_stopped"] == 1 and s.metrics["trunk_halt:aggregate_rms_bound"] == 3
    assert not s.clock(0).is_open and "circuit_breaker:f0@v3" in s.alarms and s.snapshot()["alarms"] == s.alarms
    assert [a for a in s.alarms if a.startswith("halt:f0@v")] == [f"halt:f0@v{v}:aggregate_rms_bound" for v in (1, 2, 3)]
    parked = send(s, t, 1)
    assert s.tick() == [] and s.metrics["trunk_refused:stopped"] == 1
    clock.t = 1000.0
    assert s.tick() == [] and s.head(0) == (3, genesis["pub"]) and content(s.digests(0)) == genesis
    # the FINAL record names the parked offer (rejected => full re-credit), never drops it silently
    s.finalize()
    fin = s.records(0)[-1]
    assert fin.final and fin.disposition_of(parked.offer_id, 1).disposition == "rejected:stopped"


def test_exact_cancellation_is_a_noop_cohort_not_an_update():
    s, t, clock, cfg = build()
    s.start()
    genesis = content(s.state(0).digests())
    ctl_before = s.state(0).ctl
    v = [0.01 * (k + 1) for k in range(NUMEL)]
    w = [0.02] * NUMEL
    neg = [-x for x in v]
    negw = [-x for x in w]
    envs = [send(s, t, 1, rda=v, rda_debt=None, avg=w), send(s, t, 2, rda=neg, rda_debt=None, avg=negw),
            send(s, t, 3, rda=v, rda_debt=None, avg=w), send(s, t, 4, rda=neg, rda_debt=None, avg=negw)]
    rec = s.tick()[0]
    assert rec.kind == KIND_NOOP and rec.reason == REASON_COHORT and rec.stats["zero_update"] == 1.0
    assert rec.blob_cid == "" and rec.digest == rec.prev_digest == genesis["pub"]
    assert [r.disposition for r in rec.contributors] == ["rejected:cohort"] * 4      # full re-credit, fresh included
    assert {r.offer_id for r in rec.contributors} == {e.offer_id for e in envs}
    assert content(s.state(0).digests()) == genesis and s.state(0).ctl is ctl_before and ctl_before == {"calls": 0}
    assert s.state(0).halts == 0 and "trunk_halts" not in s.metrics and s.metrics["trunk_noop:zero_update"] == 1
    assert all(not bool(u.any()) for u in s.state(0).u.values())                     # u untouched (a NOOP)
    # S1b's own zero_update flag is honoured even when the fake delta is nonzero
    # (all four members are live now, so all four send for the round to close early)
    cfg.flag_zero = True
    for n in (1, 2, 3, 4):
        send(s, t, n)
    rec2 = s.tick()[0]
    assert rec2.kind == KIND_NOOP and rec2.reason == REASON_COHORT and rec2.stats["zero_update"] == 1.0
    cfg.flag_zero = False
    for n in (1, 2, 3, 4):
        send(s, t, n)
    rec3 = s.tick()[0]
    assert rec3.kind == KIND_UPDATE and rec3.version == 3 and rec3.stats.get("zero_update", 0.0) == 0.0


def test_a_successful_update_resets_the_halt_counter():
    s, t, clock, cfg = build()
    s.start()
    cfg.poison = True
    for n in (1, 2, 3):
        send(s, t, n)
    assert s.tick()[0].reason == REASON_HALT and s.state(0).halts == 1
    cfg.poison = False
    for n in (1, 2, 3):
        send(s, t, n)
    assert s.tick()[0].kind == KIND_UPDATE and s.state(0).halts == 0
    cfg.poison = True
    for _ in range(2):
        for n in (1, 2, 3):
            send(s, t, n)
        s.tick()
    assert s.state(0).halts == 2 and not s.is_stopped(0)


def test_envelope_at_the_relay_in_the_same_tick_as_the_close_joins_the_round():
    """The close is the syncer's event: an envelope that reached the relay
    before the syncer executes the close (even one sent exactly on the
    period grid, pulled in the closing tick) is judged against the head it
    was built for and joins the round; only what arrives after the close is
    stale (absent == late on the box)."""
    s, t, clock, cfg = build()
    s.start()
    send(s, t, 1)
    s.tick()
    clock.t = 100.0                                            # the hard deadline
    send(s, t, 2)
    send(s, t, 3)                                              # both at the relay when the syncer ticks at t=100
    recs = s.tick()
    assert len(recs) == 1 and recs[0].kind == KIND_UPDATE and recs[0].version == 1
    assert [r.node_id for r in recs[0].accepted()] == [1, 2, 3] and recs[0].stats["waited_s"] == 100.0
    late = send(s, t, 4, version=0)                            # after the close: stale, absent from every record
    s.tick()
    assert s.metrics["trunk_refused:stale_version"] == 1 and "trunk_refused:late" not in s.metrics
    assert all(late.offer_id != r.offer_id for r in recs[0].contributors)
    # a lone owner on the grid still cannot force an update: the period close is a NOOP cohort
    send(s, t, 1)
    clock.t = 200.0
    rec = s.tick()[0]
    assert rec.kind == KIND_NOOP and rec.reason == REASON_COHORT and [r.node_id for r in rec.contributors] == [1]


def test_every_record_carries_the_full_stats_key_set():
    from mesh.runtime.trunk_syncer.syncer import base_record_stats
    keys = set(base_record_stats())
    assert {"service_s", "w_full", "step_s_p50", "late_fraction", "rda.cons", "avg.s_debt", "r0", "xs"} <= keys
    s, t, clock, cfg = build()
    s.start()
    send(s, t, 4)                                              # learner only: NOOP quorum at the period
    clock.t = 100.0
    quorum = s.tick()[0]
    for n in (1, 2, 3, 4):                                     # node 4 is live: it must send for an early close
        send(s, t, n)
    update = s.tick()[0]
    send(s, t, 1)                                              # admitted into the open round, then finalize()
    assert s.tick() == []
    digests = s.finalize()
    final = s.records(0)[-1]
    assert (quorum.reason, update.kind, final.final) == (REASON_QUORUM, KIND_UPDATE, True) and digests == {0: update.digest}
    for rec in (quorum, update, final):
        assert keys <= set(rec.stats), sorted(keys - set(rec.stats))
        assert rec.stats["service_s"] >= 0.0 and rec.stats["w_full"] == s.w_full
    assert quorum.stats["rda.cons"] == 0.0 and update.stats["rda.cons"] > 0.0 and final.stats["final"] == 1.0
    assert final.stats["n_admitted"] == 1.0 and final.stats["service_s"] == 0.0


def test_effective_quorum_never_below_the_offline_bound():
    with pytest.raises(ValueError):
        loop_cfg(quorum_owners=0)
    bounds = Bounds("k2", max_offer_rms=10.0, max_offer_abs=100.0, max_aggregate_rms=10.0, max_aggregate_abs=100.0,
                    max_cumulative_rms=1e6, cumulative_window=4, min_quorum_owners=2)
    s, t, clock, cfg = build(bounds=bounds)
    assert s.quorum_owners == 2 and s.clock(0).quorum_owners == 2
    s.start()
    send(s, t, 1)                                              # one owner
    send(s, t, 4)
    assert s.tick() == []
    clock.t = 100.0
    rec = s.tick()[0]
    assert rec.kind == KIND_NOOP and rec.reason == REASON_QUORUM


def test_lease_is_renewed_at_half_ttl_presented_on_commits_and_lost_on_expiry():
    grant = {"holder": "syncer-test", "term": 5, "token": "tok", "ttl_s": 100.0}
    s, t, clock, cfg = build(transport=FakeTransport(lease_grant=grant))
    assert s.start() == 5 and s.lease.token == "tok" and s.lease.expires_at == 100.0
    for n in (1, 2, 3):
        send(s, t, n, term=5)
    rec = s.tick()[0]
    assert rec.term == 5 and t.creds_seen[-1] == {"holder": "syncer-test", "term": 5, "token": "tok"}
    clock.t = 50.0                                             # half the TTL: renew
    s.tick()
    assert t.renew_calls == 1 and s.lease.token == "tok+" and s.lease.acquired_at == 50.0 and not s.lease_lost
    for n in (1, 2, 3):
        send(s, t, n, term=5)
    assert s.tick()[0].version == 2 and t.creds_seen[-1]["token"] == "tok+"
    # renewal refused and no new grant: the lease is lost; nothing is admitted or published
    t.renew_fail = True
    t.not_leader = True
    clock.t = 100.0
    assert s.tick() == [] and s.lease_lost and s.metrics["trunk_lease_lost:renew:held"] == 1
    assert not s.clock(0).is_open
    env, pk = make_env(1, 2, s.head(0)[1], rda=[0.1] * NUMEL, avg=[0.1] * NUMEL, term=5)
    assert s.intake(env, pk) == "lease_lost" and s.metrics["trunk_refused:lease_lost"] == 1
    assert any(a.startswith("lease_lost:renew:") for a in s.alarms) and not s.snapshot()["lease_terminal"]
    with pytest.raises(SyncerError):
        s.finalize()
    # NOT terminal (no standby): the relay refuses for a while (counted), then grants a new term under
    # the same holder: the lease is adopted, rounds reopen, records carry the new term
    for _ in range(3):
        clock.t += 1.0
        assert s.tick() == [] and s.lease_lost
    assert s.metrics["trunk_lease_refused:no"] == 3 and not s.snapshot()["lease_terminal"]
    t.lease_grant = {"holder": "syncer-test", "term": 6, "token": "tok6", "ttl_s": 100.0}
    t.renew_fail = False
    t.not_leader = False
    clock.t = 110.0
    assert s.tick() == [] and not s.lease_lost and s.term == 6 and s.clock(0).is_open
    assert "lease_reacquired:6" in s.alarms and s.lease.token == "tok6"
    for n in (1, 2, 3):
        send(s, t, n, term=6)
    rec = s.tick()[0]
    assert rec.term == 6 and rec.version == 3 and t.creds_seen[-1]["token"] == "tok6"
    # terminal only after lease_reacquire_max consecutive re-claim failures
    t.renew_fail = True
    t.not_leader = True
    clock.t = 160.0                                             # renew due at 110 + 50
    assert s.tick() == [] and s.lease_lost
    for i in range(s.loop_cfg.lease_reacquire_max):
        clock.t += 1.0
        s.tick()
    assert s.snapshot()["lease_terminal"] and any(a.startswith("lease_lost_terminal:") for a in s.alarms)
    calls = t.lease_calls
    t.not_leader = False
    clock.t += 1.0
    assert s.tick() == [] and t.lease_calls == calls          # terminal: no more claims
    # an expired lease (no renewal API) is lost too
    t2 = FakeTransport(lease_grant=grant)
    t2.renew_lease = None
    s2, t2, clock2, _ = build(transport=t2)
    s2.start()
    clock2.t = 100.0
    assert s2.tick() == [] and s2.lease_lost and s2.metrics["trunk_lease_lost:expired"] == 1


def test_finalize_publishes_one_final_noop_and_seals_the_fragment():
    s, t, clock, cfg = build()
    s.start()
    for n in (1, 2, 3):
        send(s, t, n)
    rec1 = s.tick()[0]
    pending = send(s, t, 1)                                    # admitted into the open round for version 1
    bad = send(s, t, 2, digest="wrong")
    s.tick()
    digests = s.finalize()
    assert digests == {0: rec1.digest}
    fin = s.records(0)[-1]
    assert fin.final and fin.kind == KIND_NOOP and fin.reason == "final" and fin.version == 2
    assert fin.digest == fin.prev_digest == rec1.digest and fin.blob_cid == ""
    rows = {r.offer_id: r.disposition for r in fin.contributors}
    assert rows == {pending.offer_id: "rejected:final", bad.offer_id: "rejected:wrong_root"}
    assert fin.stats["final"] == 1.0 and t.records[(0, 2)][0].final and t.heads[0] == (2, rec1.digest)
    assert s.state(0).sealed and not s.clock(0).is_open and s.head(0) == (2, rec1.digest)
    send(s, t, 3)
    assert s.tick() == [] and s.metrics["trunk_refused:sealed"] == 1
    assert s.finalize() == {0: rec1.digest} and s.metrics["trunk_final"] == 1     # idempotent
    # a stopped fragment still gets its FINAL record
    s2, t2, clock2, cfg2 = build()
    s2.start()
    cfg2.poison = True
    for _ in range(3):
        for n in (1, 2, 3):
            send(s2, t2, n)
        s2.tick()
    assert s2.is_stopped(0)
    fin2 = s2.finalize()
    assert s2.records(0)[-1].final and s2.records(0)[-1].version == 4 and s2.state(0).sealed
    assert fin2 == {0: s2.state(0).digest}


def test_checkpoint_refusal_is_alarmed_never_retained_against():
    s, t, clock, cfg = build(lc=loop_cfg(absolute_every=1))
    s.start()
    t.reject_checkpoints = True
    for n in (1, 2, 3):
        send(s, t, n)
    s.tick()
    assert s.metrics["trunk_checkpoint_failed"] == 1 and [v for _, v in t.retained] == [0]
    assert [c.version for c, _ in t.checkpoints] == [0]
    t2 = FakeTransport()
    t2.reject_checkpoints = True
    with pytest.raises(SyncerError):
        build(transport=t2)[0].start()                          # no anchor: not started


def test_checkpoint_cadence_every_a_versions_from_zero():
    s, t, clock, cfg = build(lc=loop_cfg(absolute_every=2))
    s.start()
    assert [c.version for c, _ in t.checkpoints] == [0]
    for v in range(5):
        for n in (1, 2, 3):
            send(s, t, n)
        s.tick()
    assert [c.version for c, _ in t.checkpoints] == [0, 2, 4] == [v for _, v in t.retained]
    ck, payloads = t.checkpoints[-1]
    assert ck.digest == s.records(0)[3].digest and ck.term == TERM and set(payloads) == {"pub", "u", "controller", "meta"}
    assert ck.cids == tuple(cid_of(payloads[k]) for k in ("pub", "u", "controller", "meta"))
    assert s.checkpoints(0)[-1] == ck and s.metrics["trunk_checkpoints"] == 3
    assert (ck.run_epoch, ck.roster_epoch, ck.ingest_seq) == (RUN_EPOCH, 0, 12)      # 3 envelopes x 4 versions ingested


def test_restart_from_checkpoint_resumes_the_ingest_cursor():
    s, t, clock, cfg = build(roster_epoch=5)
    s.start()
    for _ in range(2):
        for n in (1, 2, 3):
            send(s, t, n)
        s.tick()
    ck, payloads = t.checkpoints[-1]
    assert ck.version == 2 and ck.roster_epoch == 5 and ck.ingest_seq == 6
    assert len(payloads["pub"]) == 2 * NUMEL                   # raw bf16: the learner-absolute format
    with pytest.raises(ReplayError):
        syncer_mod.restore_state(ck, {**payloads, "pub": payloads["pub"][:-2] + b"\x00\x00"}, bounds=BOUNDS)
    st = syncer_mod.restore_state(ck, payloads, bounds=BOUNDS)
    # the plain (dict) checkpoint form and cid-keyed payloads are accepted too
    by_cid = {cid_of(b): b for b in payloads.values()}
    st_plain = syncer_mod.restore_state(ck.to_dict(), by_cid, bounds=BOUNDS)
    assert st_plain.digests() == st.digests() and st_plain.version == 2
    assert syncer_mod.replay(ck.to_dict(), by_cid, [r.to_dict() for r in s.records(0)], t.packets, cfg=cfg, bounds=BOUNDS,
                             merge_fn=fake_merge_class, outer_fn=fake_outer_step, publish_fn=fake_publish,
                             install_fn=fake_install).digests() == s.state(0).digests()
    s2, t2, clock2, _ = build(transport=t, states={0: st}, since_seq=ck.ingest_seq, roster_epoch=5)
    s2.start()
    assert s2.head(0) == (2, ck.digest) and s2.tick() == [] and "trunk_admitted" not in s2.metrics   # nothing re-pulled
    for n in (1, 2, 3):
        send(s2, t, n)
    rec = s2.tick()[0]
    assert rec.version == 3 and rec.prev_digest == ck.digest and rec.kind == KIND_UPDATE


def test_replay_from_checkpoint_rebuilds_identical_state():
    s, t, clock, cfg = build(lc=loop_cfg(absolute_every=2))
    s.start()
    for v in range(6):
        nodes = (1, 2) if v == 3 else (1, 2, 3, 4)            # v=3: cohort NOOP
        for n in nodes:
            send(s, t, n)
        if v == 3:
            clock.t += 100.0
        s.tick()
    records = s.records(0)
    assert [r.kind for r in records] == [KIND_UPDATE] * 3 + [KIND_NOOP] + [KIND_UPDATE] * 2
    live = s.state(0)
    fakes = dict(merge_fn=fake_merge_class, outer_fn=fake_outer_step, publish_fn=fake_publish, install_fn=fake_install)
    for ck, payloads in t.checkpoints:
        st = replay(ck, payloads, records, t.packets, cfg=cfg, bounds=BOUNDS, **fakes)
        assert st.version == live.version == 6 and st.digest == live.digest
        assert st.digests() == live.digests()
        assert torch.equal(st.pub, live.pub)
        assert all(torch.equal(st.u[c], live.u[c]) for c in live.u) and st.ctl == live.ctl
        assert list(st.rms_window) == list(live.rms_window)   # the window travels in the checkpoint meta (finding 10)
        assert (st.halts, st.stopped, st.sealed) == (live.halts, live.stopped, live.sealed)
    # tampering with a retained packet or a record breaks the replay
    ck, payloads = t.checkpoints[0]
    key = next(k for k in t.packets if k[1] == "rda")
    bad = dict(t.packets)
    bad[key] = (pkt([9.0] * NUMEL), bad[key][1])
    with pytest.raises(ReplayError):
        replay(ck, payloads, records, bad, cfg=cfg, bounds=BOUNDS, **fakes)
    with pytest.raises(ReplayError):
        replay(ck, payloads, records[2:], t.packets, cfg=cfg, bounds=BOUNDS, **fakes)      # gap
    with pytest.raises(ReplayError):
        replay(ck, {k: v for k, v in payloads.items() if k != "u"}, records, t.packets, cfg=cfg, bounds=BOUNDS, **fakes)


def test_module_level_s1b_names_are_used_when_monkeypatched(monkeypatch):
    monkeypatch.setattr(syncer_mod, "merge_class", fake_merge_class)
    monkeypatch.setattr(syncer_mod, "outer_step", fake_outer_step)
    monkeypatch.setattr(syncer_mod, "publish", fake_publish)
    roster = roster_owners(1, 2, 3)
    t = FakeTransport()
    states = {2: FragmentSyncState.genesis(2, torch.zeros(NUMEL, dtype=torch.bfloat16), ctl={})}
    s = TrunkSyncer(transport=t, states=states, roster=roster, throughput=throughput_for(roster), bounds=BOUNDS,
                    run_epoch=RUN_EPOCH, loop_cfg=loop_cfg(), cfg=make_cfg(), clock=FakeClock(), stats_fn=fake_stats,
                    identity_fn=no_identity, install_fn=fake_install)
    s.start()
    for n in (1, 2, 3):
        send(s, t, n, p=2)
    other, pk = make_env(1, 0, "x", rda=[0.1] * NUMEL, fragment_id=7)
    assert s.intake(other, pk) == "not_home"                  # the relay routes by home; a stray is refused
    rec = s.tick()[0]
    assert rec.fragment_id == 2 and rec.kind == KIND_UPDATE and s.metrics["trunk_refused:not_home"] == 1
    assert s.env_digest == s.records(2)[0].env_digest and rec.code_version != ""


def test_newer_incarnation_replaces_older_within_the_open_round():
    s, t, clock, cfg = build()
    s.start()
    old = send(s, t, 1, inc=1)
    send(s, t, 2)
    send(s, t, 3)
    new = send(s, t, 1, inc=2, offer_id="o1-inc2")
    late_old = send(s, t, 1, inc=1, offer_id="o1-inc1-late")
    rec = s.tick()[0]
    assert rec.kind == KIND_UPDATE
    rows = {(r.incarnation, r.offer_id): r.disposition for r in rec.contributors}
    assert rows[(1, old.offer_id)] == "rejected:stale_incarnation"      # evicted: full re-credit semantics
    assert rows[(2, new.offer_id)] == ACCEPTED
    assert rows[(1, late_old.offer_id)] == "rejected:stale_incarnation"  # older after newer: refused
    assert rec.stats["owners"] == 3 and rec.stats["n_admitted"] == 3 and rec.stats["n_rejected"] == 2
    assert s.roster[1].incarnation == 2 and s.metrics["trunk_incarnation_bump"] == 1
    assert s.metrics["trunk_evicted:stale_incarnation"] == 1 and s.metrics["trunk_refused:stale_incarnation"] == 1
    # the newer incarnation counts once it is the one admitted; the older slot stays dead
    send(s, t, 1, inc=1, offer_id="o1-v1-old")
    for n in (2, 3):
        send(s, t, n)
    send(s, t, 1, inc=2, offer_id="o1-v1-new")
    rec2 = s.tick()[0]
    assert rec2.kind == KIND_UPDATE and [r.node_id for r in rec2.accepted()] == [1, 2, 3]
    assert rec2.disposition_of("o1-v1-old", 1).disposition == "rejected:stale_incarnation"


def test_newer_incarnation_refused_on_bounds_still_supersedes_and_relay_roster_can_bump():
    s, t, clock, cfg = build()
    s.start()
    old = send(s, t, 1, inc=1)
    send(s, t, 1, inc=2, offer_id="o1-inc2-bad", rda=[1e6] * NUMEL)     # newer, but out of bounds
    send(s, t, 2)
    send(s, t, 3)
    assert s.tick() == []                                                # cohort 2: the old one is gone
    assert s.roster[1].incarnation == 2 and s.metrics["trunk_refused:rms_bound"] == 1
    s.update_roster({1: Member(incarnation=1, weight=1.0, owner=True)})   # a smaller report never downgrades
    assert s.roster[1].incarnation == 2
    s.update_roster({2: Member(incarnation=7, weight=1.0, owner=True), 9: Member(incarnation=1, weight=1.0, owner=False)})
    assert s.roster[2].incarnation == 7 and 9 in s.roster and s.metrics["trunk_evicted:stale_incarnation"] == 2
    clock.t = 100.0
    rec = s.tick()[0]
    assert rec.kind == KIND_NOOP and rec.reason == REASON_COHORT
    rows = {r.offer_id: r.disposition for r in rec.contributors}
    assert rows[old.offer_id] == "rejected:stale_incarnation" and rows["o1-inc2-bad"] == "rejected:rms_bound"
    assert rows["o2-0-0"] == "rejected:stale_incarnation" and rows["o3-0-0"] == "rejected:cohort"


def test_required_classes_from_views_and_empty_packets():
    s, t, clock, cfg = build(views={0: {"avg": None, "rda": None}})       # both classes present, no geometry
    s.start()
    rda_only = send(s, t, 1, avg=None)
    send(s, t, 2, avg=[])                                                # empty avg packet: legal, norm 0
    send(s, t, 3)
    assert s.tick() == [] and s.metrics["trunk_refused:missing_class"] == 1
    clock.t = 100.0
    rec = s.tick()[0]
    assert rec.kind == KIND_NOOP and rec.reason == REASON_COHORT and rec.stats["n_rda"] == 2
    assert rec.disposition_of(rda_only.offer_id, 1).disposition == "rejected:missing_class"
    for n in (2, 3, 4):
        send(s, t, n, avg=[])
    send(s, t, 1, avg=[0.1] * NUMEL)
    rec = s.tick()[0]
    assert rec.kind == KIND_UPDATE and [r.node_id for r in rec.accepted()] == [1, 2, 3, 4]
    s3, t3, _, _ = build(required_classes={0: ("rda",)})
    s3.start()
    send(s3, t3, 1, avg=None)
    send(s3, t3, 2, avg=None)
    send(s3, t3, 3, avg=None)
    assert s3.tick()[0].kind == KIND_UPDATE


def test_zero_rda_packets_never_count_toward_the_cohort_at_any_close():
    s, t, clock, cfg = build()
    s.start()
    send(s, t, 1, rda=[0.0] * NUMEL, rda_debt=None)
    send(s, t, 2, rda=[], rda_debt=None)
    send(s, t, 3)
    send(s, t, 4)
    assert s.tick() == []
    clock.t = 100.0
    rec = s.tick()[0]
    assert rec.kind == KIND_NOOP and rec.reason == REASON_COHORT and rec.stats["n_admitted"] == 4 and rec.stats["n_rda"] == 2


def test_step_s_p50_over_live_roster_and_clock_follows_reports():
    s, t, clock, cfg = build()
    s.start()
    for n, step in ((1, 6.0), (2, 8.0), (3, 10.0), (4, 12.0)):
        send(s, t, n, step_s=step)
    rec = s.tick()[0]
    assert rec.stats["step_s_p50"] == 9.0 and s.step_s_p50(0) == 9.0
    assert s.clock(0).step_ema != 8.0 and s.clock(0).reported_p50() == 9.0
    # a member that skipped this fragment's boundary but reported elsewhere is still live
    s2, t2, clock2, _ = build(fragments=(0, 1))
    s2.start()
    send(s2, t2, 1, p=1, step_s=20.0)
    for n in (2, 3, 4):
        send(s2, t2, n, p=0, step_s=4.0)
    assert s2.tick() == []                                              # node 1 is live and owed a fragment-0 boundary
    clock2.t = 100.0
    recs = {r.fragment_id: r for r in s2.tick()}
    assert recs[0].kind == KIND_UPDATE and recs[0].stats["close_early"] == 0.0
    assert recs[0].stats["step_s_p50"] == 4.0                          # median of {20, 4, 4, 4}
    assert recs[0].stats["late_fraction"] == 0.25 and recs[0].stats["live_members"] == 4
    assert recs[1].kind == KIND_NOOP and recs[1].stats["late_fraction"] == 0.75
    # nobody reports: the cadence estimator is the fallback
    s3, t3, clock3, _ = build()
    s3.start()
    send(s3, t3, 1, step_s=0.0)
    s3.tick()
    clock3.t = H * 7.0
    send(s3, t3, 1, step_s=0.0, offer_id="again")                        # duplicate_slot, still a cadence sample
    s3.tick()
    assert s3.clock(0).step_ema == pytest.approx(0.8 * 8.0 + 0.2 * 7.0) and s3.step_s_p50(0) == s3.clock(0).step_ema


def test_syncer_early_close_waits_for_a_live_member_until_its_boundary():
    s, t, clock, cfg = build(lc=loop_cfg(close_budget="1000"))
    s.start()
    for n in (1, 2, 3, 4):
        send(s, t, n, step_s=10.0)
    assert s.tick()[0].version == 1                                      # everyone sent: immediate
    for n in (1, 2, 3):
        send(s, t, n, step_s=10.0)
    assert s.tick() == [] and s.tick(H * 10.0 - 1.0) == []              # member 4 live, not yet at its boundary
    clock.t = H * 10.0
    rec = s.tick()[0]
    assert rec.version == 2 and rec.stats["close_early"] == 1.0 and rec.stats["late_fraction"] == 0.25
    assert rec.stats["waited_s"] == H * 10.0 and rec.stats["pending_members"] == 0
    # a live member absent for late_alarm_after consecutive versions raises the late alarm once
    s2, t2, clock2, _ = build(lc=loop_cfg(late_alarm_after=3, close_budget="10"))
    s2.start()
    for n in (1, 2, 3, 4):
        send(s2, t2, n)
    s2.tick()
    for v in range(4):
        for n in (1, 2, 3):
            send(s2, t2, n)
        clock2.t += 10.0
        s2.tick()
    assert [a for a in s2.alarms if a.startswith("late_alarm")] == ["late_alarm:n4:f0@v4"] and s2.metrics["late_alarms"] == 1


# --------------------------------------------------------------------------
# real S1b end to end: CSRC packets -> merge/outer/publish -> install -> replay
# --------------------------------------------------------------------------

class TinyGeometry:
    """Two rda keys and one avg key (the avg key sorts first, so the class
    views interleave in the flat vector), block 128."""

    def __init__(self, fragment_id=3):
        from mesh.runtime.trunk_syncer.merge import FragmentClassView
        self.shapes = {"a.emb": (8, 25), "l0.w": (20, 30), "l1.w": (300,)}
        self.keys = tuple(sorted(self.shapes))
        self.numels = tuple(math.prod(self.shapes[k]) for k in self.keys)
        self.offsets = tuple(int(sum(self.numels[:i])) for i in range(len(self.keys)))
        self.numel = int(sum(self.numels))
        self.cls_of = {k: ("avg" if k.endswith(".emb") else "rda") for k in self.keys}
        self.fragment_id = fragment_id
        self.views = {}
        for cls in ("rda", "avg"):
            ks = [k for k in self.keys if self.cls_of[k] == cls]
            self.views[cls] = FragmentClassView(
                cls=cls, fragment_id=fragment_id, keys=tuple(ks),
                offsets=tuple(self.offsets[self.keys.index(k)] for k in ks),
                numels=tuple(self.numels[self.keys.index(k)] for k in ks),
                shapes=tuple(self.shapes[k] for k in ks), numel=self.numel, block_size=128, value_bits=4,
            )

    def envelope(self, node, version, digest, gen, *, tokens=2400, inc=1, offer_id=None, box_id=None, boundary=None, term=TERM):
        """A box's window: unit-direction rda packet (g_norm = its param-space
        norm) and parameter-space avg packet, both CSRC via S1b's encoder."""
        from dataclasses import replace as dc_replace
        from mesh.runtime.backbone.csrda_wire import decode_contribution, encode_contribution
        from mesh.runtime.trunk_syncer.merge import encode_class_packets
        vec = torch.randn(self.numel, generator=gen) * 0.01
        lanes, packets = [], {}
        for cls in ("avg", "rda"):
            view = self.views[cls]
            segs = [vec[o:o + n] for o, n in zip(view.offsets, view.numels)]
            gn = float(torch.cat(segs).norm())
            per_key = [s / gn for s in segs] if cls == "rda" else segs
            fresh = encode_class_packets(per_key, view, density=0.25, box_id=node if box_id is None else box_id,
                                         boundary_index=version + 1 if boundary is None else boundary)
            # the learner stamps applied_seq = the version offered against (the relay and the
            # syncer both check it); S1b's test encoder leaves it 0
            fresh = encode_contribution(dc_replace(decode_contribution(fresh), applied_seq=int(version)))
            lanes.append(LanePacket(cls=cls, g_norm=gn, e_norm=0.0, fresh_cid=cid_of(fresh), debt_cid="",
                                    fresh_bytes=len(fresh), debt_bytes=0))
            packets[(cls, "fresh")] = fresh
        env = Envelope(
            run_epoch=RUN_EPOCH, term=term, fragment_id=self.fragment_id, version=version, node_id=node,
            incarnation=inc, offer_id=offer_id or f"r{node}-{version}", c_tokens=tokens, c_steps=H,
            base_digest=digest, lanes=tuple(lanes), step_s=8.0, density=0.25,
        )
        return env, packets


def test_real_s1b_end_to_end_update_install_and_replay():
    from mesh.runtime.trunk_syncer.install import install
    from mesh.runtime.trunk_syncer.merge import SyncerConfig, w_full_from_roster
    from mesh.runtime.trunk_syncer.outer import ControllerState
    from mesh.runtime.trunk_syncer.publish import publication_digest

    geom = TinyGeometry()
    p = geom.fragment_id
    gen = torch.Generator().manual_seed(7)
    pub0 = (torch.randn(geom.numel, generator=gen) * 0.1).to(torch.bfloat16)
    cfg = SyncerConfig(memory_mode="control", block_size=128, min_cohort=3, density_schedule="0:0.25")
    roster = roster_owners(1, 2, 3, learners=(4,))
    t = FakeTransport()
    states = {p: FragmentSyncState.genesis(p, pub0, views=geom.views)}
    assert isinstance(states[p].ctl, ControllerState) and states[p].digest == publication_digest(pub0, geom.views)
    bounds = Bounds("real", cumulative_window=4)
    s = TrunkSyncer(
        transport=t, states=states, roster=roster, throughput=throughput_for(roster), bounds=bounds,
        run_epoch=RUN_EPOCH, loop_cfg=loop_cfg(absolute_every=2), cfg=cfg, views={p: geom.views}, clock=FakeClock(),
        code_version="test", holder="syncer-test",
    )
    t.syncer = s
    s.start()
    expect_w = w_full_from_roster(roster, throughput_for(roster), H=H)
    assert s.w_full == expect_w > 0 and states[p].ctl.w_full == expect_w
    # CSRC identity is bound to the envelope (default identity check, real frames)
    wrong_box, pk = geom.envelope(1, 0, s.head(p)[1], gen, box_id=9, offer_id="wrong-box")
    assert s.intake(wrong_box, pk) == "identity_mismatch"
    wrong_boundary, pk = geom.envelope(1, 0, s.head(p)[1], gen, boundary=7, offer_id="wrong-boundary")
    assert s.intake(wrong_boundary, pk) == "identity_mismatch"
    garbage, pk = geom.envelope(1, 0, s.head(p)[1], gen, offer_id="garbage")
    pk = {k: b"not a frame" for k in pk}
    assert s.intake(Envelope.from_dict({**garbage.to_dict(), "lanes": [
        {**lane.to_dict(), "fresh_cid": cid_of(b"not a frame"), "fresh_bytes": len(b"not a frame")} for lane in garbage.lanes
    ]}), pk) == "malformed"
    history = []
    for v in range(4):
        before = s.state(p).pub.clone()
        for n in (1, 2, 3, 4):
            env, pk = geom.envelope(n, v, s.head(p)[1], gen)
            t.push(env, pk)
        rec = s.tick()[0]
        assert rec.kind == KIND_UPDATE and rec.version == v + 1, rec.stats
        assert [r.node_id for r in rec.accepted()] == [1, 2, 3, 4]
        assert rec.stats["rda.mass"] == 1.0 and rec.stats["w_full"] == expect_w and rec.stats["rda.n_rda"] == 4
        assert rec.stats["rda.step.mass"] == 1.0 and "rda.xs" in rec.stats and "r0" in rec.stats
        assert rec.stats["rda.n_admitted"] == 4 and rec.stats["avg.n_admitted"] == 4 and rec.stats["rda.s_debt"] >= 0.0
        assert all(0.0 < r.per_class["rda"]["n_used"] for r in rec.accepted())
        pub_box = install(before, t.blobs[rec.blob_cid])               # the box-side contract
        assert torch.equal(pub_box, s.state(p).pub) and publication_digest(pub_box, geom.views) == rec.digest
        assert not torch.equal(before, pub_box)
        history.append(rec)
    assert [c.version for c, _ in t.checkpoints] == [0, 2, 4]
    live = s.state(p)
    for ck, payloads in t.checkpoints:
        st = replay(ck, payloads, history, t.packets, cfg=cfg, bounds=bounds, views=geom.views)
        assert st.digests() == live.digests() and st.ctl.to_dict() == live.ctl.to_dict()
        assert all(torch.equal(st.u[c], live.u[c]) for c in live.u)
    # a roster epoch changes W_full for later versions only; replay pins each version's value
    s.update_roster({5: Member(incarnation=1, weight=1.0, owner=False)}, roster_epoch=1,
                    throughput={5: ThroughputClass(100)})
    assert s.w_full > expect_w and live.ctl.w_full == s.w_full
    for n in (1, 2, 3, 4):
        env, pk = geom.envelope(n, 4, s.head(p)[1], gen)
        t.push(env, pk)
    rec5 = s.tick()[0]
    # The already-open round keeps its denominator. The next round takes
    # the new nominal roster; reload cannot rescale work mid-round.
    assert rec5.stats["w_full"] == expect_w and rec5.stats["rda.mass"] == pytest.approx(1.0)
    assert rec5.stats["rda.step.mass"] == 1.0
    st = replay(t.checkpoints[-1][0], t.checkpoints[-1][1], history + [rec5], t.packets, cfg=cfg, bounds=bounds, views=geom.views)
    assert st.digests() == s.state(p).digests() and st.ctl.w_full == expect_w
    # operator arm flip on the real stack: CONTROL -> CANDIDATE at the next boundary; candidate
    # applies the roster mass (0.8) to the momentum intake where CONTROL pinned 1
    assert s.reconfigure(memory_mode="candidate") == 1
    for n in (1, 2, 3, 4):
        env, pk = geom.envelope(n, 5, s.head(p)[1], gen)
        t.push(env, pk)
    rec6 = s.tick()[0]
    assert rec6.stats["config_epoch"] == 0.0 and rec6.stats["rda.step.mass"] == 1.0
    assert rec6.stats["w_full"] == s.w_full and rec6.stats["rda.mass"] == pytest.approx(0.8)
    for n in (1, 2, 3, 4):
        env, pk = geom.envelope(n, 6, s.head(p)[1], gen)
        t.push(env, pk)
    rec7 = s.tick()[0]
    assert rec7.kind == KIND_UPDATE and rec7.stats["config_epoch"] == 1.0 and rec7.stats["config_changed.memory_mode"] == 1.0
    assert rec7.stats["rda.step.mass"] == pytest.approx(0.8) and rec7.env_digest != rec6.env_digest
    # FINAL over the real stack
    final = s.finalize()
    assert final == {p: rec7.digest} and s.records(p)[-1].final and t.heads[p] == (8, rec7.digest)


class S3ShapeTransport(FakeTransport):
    """S3's lease shape: `lease(fragment_ids, *, genesis=None, token="")`
    granting {holder_id, term, token, expires_in_s}; the relay-side lease
    lives in `shared` so two transport instances (crash + restart) see it.
    Rules: same holder + live token => renewed (same term, fresh token);
    same holder without its token on a live lease => same term, fresh
    token (S3's restart fix); another holder on a live lease => held;
    vacant or expired => term + 1."""

    def __init__(self, shared: dict, holder_id: int, clock, **kw):
        super().__init__(**kw)
        self.shared = shared
        self.holder_id = holder_id
        self.clock = clock
        self.ttl_s = 100.0

    def _grant(self, term, token):
        self.shared["lease"] = {"holder_id": self.holder_id, "term": term, "token": token,
                                "expires_at": self.clock() + self.ttl_s}
        self.term, self.token = int(term), token              # the transport's own view of its lease
        return {"holder_id": self.holder_id, "term": term, "token": token, "expires_in_s": self.ttl_s}

    def lease(self, fragment_ids, *, genesis=None, token=""):
        self.lease_calls += 1
        if genesis:
            self.genesis = dict(genesis)
        cur = self.shared.get("lease")
        live = cur is not None and self.clock() < cur["expires_at"]
        if live and cur["holder_id"] == self.holder_id and token and token == cur["token"]:
            return self._grant(cur["term"], cur["token"] + "r")
        if live and cur["holder_id"] == self.holder_id:
            return self._grant(cur["term"], cur["token"] + "n")
        if live:
            raise NotLeader("held")
        return self._grant((cur["term"] if cur else 0) + 1, f"t{(cur['term'] if cur else 0) + 1}")

    def renew_lease(self, creds, fragment_ids):
        return self.lease(fragment_ids, token=creds["token"])

    def _check_lease(self, lease):
        self.creds_seen.append(lease)
        cur = self.shared["lease"]
        assert lease["term"] == cur["term"] and lease["token"] == cur["token"], (lease, cur)


def test_restart_represents_the_persisted_lease_under_a_stable_holder(tmp_path):
    from mesh.runtime.trunk_syncer.syncer import LEASE_FILE, POINTER_FILE, default_holder
    shared: dict = {}
    clock = FakeClock()
    ta = S3ShapeTransport(shared, 107, clock)
    a, _, _, cfg = build(transport=ta, holder="relay-a:home0", state_dir=str(tmp_path), clock=clock)
    assert a.start() == 1 and (tmp_path / LEASE_FILE).exists() and (tmp_path / POINTER_FILE).exists()
    for n in (1, 2, 3):
        send(a, ta, n, term=1)
    rec1 = a.tick()[0]
    assert rec1.term == 1 and a.checkpoint_pointer()[0].version == 0
    # crash: no stop(); a fresh process with the same holder id and state dir restores from the
    # checkpoint, re-presents its token and resumes on the SAME term without waiting for expiry
    ck, payloads = ta.checkpoints[-1]
    st = syncer_mod.replay(ck, payloads, a.records(0), ta.packets, cfg=cfg, bounds=BOUNDS, merge_fn=fake_merge_class,
                           outer_fn=fake_outer_step, publish_fn=fake_publish, install_fn=fake_install)
    tb = S3ShapeTransport(shared, 107, clock)
    tb.queue = ta.queue
    b, _, _, _ = build(transport=tb, states={0: st}, holder="relay-a:home0", state_dir=str(tmp_path),
                       since_seq=ck.ingest_seq, clock=clock)
    clock.t = 10.0
    assert b.start() == 1 and not b.lease_lost and b.metrics["trunk_lease_represented"] == 1
    assert shared["lease"]["token"].endswith("r") and b.lease.token == shared["lease"]["token"]
    assert b.digests(0) == a.digests(0) and b.head(0) == a.head(0)
    for n in (1, 2, 3):
        send(b, tb, n, term=1)
    rec2 = b.tick()[0]
    assert rec2.version == 2 and rec2.term == 1 and rec2.prev_digest == rec1.digest
    # a persisted lease that has already expired is not re-presented: a plain claim under the
    # same holder (S3's rule: same term, fresh token while the relay's lease is live)
    (tmp_path / LEASE_FILE).write_bytes(canonical_json({"holder": "relay-a:home0", "term": 1, "token": "stale",
                                                        "ttl_s": 100.0, "expires_wall": 1.0, "run_epoch": RUN_EPOCH}))
    tc = S3ShapeTransport(shared, 107, clock)
    c, _, _, _ = build(transport=tc, states={0: b.state(0)}, holder="relay-a:home0", state_dir=str(tmp_path), clock=clock)
    assert c.start() == 1 and c.metrics["trunk_lease_persisted_expired"] == 1 and shared["lease"]["token"].endswith("n")
    # another holder on the live lease waits (held); stop() forgets the file
    td = S3ShapeTransport(shared, 108, clock)
    d, _, _, _ = build(transport=td, states={0: b.state(0)}, holder="relay-b:home0", state_dir=str(tmp_path / "d"), clock=clock)
    assert d.start() is None and d.lease_lost
    c.stop()
    assert not (tmp_path / LEASE_FILE).exists()
    assert default_holder([3, 5]).endswith(":home3")


def test_reconfigure_switches_the_arm_at_the_next_boundary_and_persists(tmp_path):
    from mesh.runtime.trunk_syncer.syncer import CONFIG_FILE
    s, t, clock, cfg = build(state_dir=str(tmp_path))
    s.start()
    for n in (1, 2, 3):
        send(s, t, n)
    rec1 = s.tick()[0]
    assert rec1.stats["config_epoch"] == 0.0 and rec1.stats["rda.candidate"] == 0.0
    # requested MID-ROUND (one envelope already admitted into round 2)
    send(s, t, 1)
    assert s.tick() == []
    assert s.reconfigure(memory_mode="candidate", min_cohort=2) == 1
    assert s.snapshot()["config_staged"] == ["memory_mode", "min_cohort"] and (tmp_path / CONFIG_FILE).exists()
    send(s, t, 2)
    send(s, t, 3)
    rec2 = s.tick()[0]                                          # the round that was open closes under the OLD config
    assert rec2.kind == KIND_UPDATE and rec2.stats["config_epoch"] == 0.0 and rec2.stats["rda.candidate"] == 0.0
    assert "config_changed.memory_mode" not in rec2.stats and rec2.env_digest == rec1.env_digest
    assert s.snapshot()["config_epochs"] == {0: 1} and s.snapshot()["config_staged"] == []
    # the next round runs the new arm; min_cohort 2 is in force (node 3 is live and owed a
    # boundary, so this round closes at the period: under the old min_cohort 3 it would be a
    # NOOP cohort); the record names the switch
    for n in (1, 2):
        send(s, t, n)
    clock.t += 100.0
    rec3 = s.tick()[0]
    assert rec3.kind == KIND_UPDATE and rec3.stats["config_epoch"] == 1.0 and rec3.stats["rda.candidate"] == 1.0
    assert rec3.stats["config_changed.memory_mode"] == 1.0 and rec3.stats["config_changed.min_cohort"] == 1.0
    assert rec3.stats["n_rda"] == 2 and rec3.env_digest != rec1.env_digest
    for n in (1, 2, 3):
        send(s, t, n)
    rec4 = s.tick()[0]
    assert rec4.stats["config_epoch"] == 1.0 and not any(k.startswith("config_changed.") for k in rec4.stats)
    # refusals: run-epoch changes, unknown keys, bad values; nothing is staged by a refused call
    for bad in (dict(density_schedule="0:0.1"), dict(block_size=64), dict(H=12), dict(outer_lr=0.1),
                dict(radial_target="both"), dict(rda_cap_ref="mean"), dict(learner_weight=0.0), dict(min_cohort=0),
                dict(memory_mode="bogus")):
        with pytest.raises(SyncerError):
            s.reconfigure(**bad)
    assert s.config_epoch == 1 and s.snapshot()["config_staged"] == []
    # learner_weight flips the shared roster at the first boundary and W_full follows
    w_before = s.w_full
    assert s.reconfigure(learner_weight=0.5) == 2
    for n in (1, 2, 3):
        send(s, t, n)
    s.tick()
    assert s._frag_learner_weight[0] == 0.5 and s.roster[4].weight == 1.0 and s.w_full < w_before
    assert s.snapshot()["config_epochs"] == {0: 2}
    # a restart resumes with the persisted config epoch (applied immediately: a restart is a boundary)
    b, _, _, _ = build(transport=t, states={0: s.state(0)}, state_dir=str(tmp_path))
    assert b.config_epoch == 2 and b.snapshot()["config_epochs"] == {0: 2} and b.metrics["trunk_config_restored"] == 1
    assert b._frag_cfg[0].memory_mode == "candidate" and b.clock(0).min_cohort == 2 and b._frag_learner_weight[0] == 0.5
    b.start()
    for n in (1, 2, 3):
        send(b, t, n)
    rec = b.tick()[0]
    assert rec.stats["config_epoch"] == 2.0 and rec.stats["rda.candidate"] == 1.0


# --------------------------------------------------------------------------
# final review: findings 2, 3, 7, 8, 9, 10, 14 (Review) + Review 1 / 4
# --------------------------------------------------------------------------

def test_term_is_per_home_not_global():
    """Finding 2: every envelope / record carries the term of the fragment's
    HOME; two homes mint terms independently and each admits only its own."""
    a, ta, _, _ = build(fragments=(0,))                                  # home A: term 3
    b, tb, _, _ = build(fragments=(1,), transport=FakeTransport(term=5))  # home B: term 5
    a.start()
    b.start()
    assert (a.term, b.term) == (3, 5)
    stamped_a, pk = make_env(1, 0, b.head(1)[1], rda=[0.1] * NUMEL, avg=[0.1] * NUMEL, fragment_id=1, term=3)
    assert b.intake(stamped_a, pk) == "stale_term"                       # a fleet-global term 3 is wrong for home B
    stamped_b, pk = make_env(1, 0, b.head(1)[1], rda=[0.1] * NUMEL, avg=[0.1] * NUMEL, fragment_id=1, term=5, offer_id="b1")
    assert b.intake(stamped_b, pk) == "admitted"
    for n in (1, 2, 3):
        send(a, ta, n, p=0)
        send(b, tb, n, p=1, term=5)
    ra, rb = a.tick()[0], b.tick()[0]
    assert (ra.term, rb.term) == (3, 5) and ra.fragment_id == 0 and rb.fragment_id == 1


class LeaseGrantInt(int):
    """S3's LeaseGrant shape: an int (the term) carrying the credentials."""

    def __new__(cls, term, token, ttl):
        obj = int.__new__(cls, term)
        obj.token = token
        obj.ttl_s = ttl
        obj.expires_in_s = ttl
        return obj


class _LeaseRefused(Exception):
    def __init__(self, reason):
        super().__init__(reason)
        self.reason = reason


class S3LikeTransport(FakeTransport):
    """`lease()` returns the full grant as an int subclass (token, TTL); the
    transport may rotate its token in the background (`rotate`) or move to a
    new term (`bump_term`); `renew_lease` renews the presented token; commits
    are checked against the transport's CURRENT credentials."""

    def __init__(self, **kw):
        super().__init__(**kw)
        self.token = "t1"
        self.lease_ttl_s = 100.0
        self.refuse_next_commit_with = None

    def lease(self, fragment_ids, *, genesis=None, token=None):
        self.lease_calls += 1
        if self.not_leader:
            raise NotLeader(self.not_leader if isinstance(self.not_leader, str) else "no")
        if token:
            assert token == self.token, (token, self.token)
        return LeaseGrantInt(self.term, self.token, self.lease_ttl_s)

    def renew_lease(self, creds, fragment_ids):
        self.renew_calls += 1
        assert creds["token"] == self.token, (creds, self.token)
        self.token += "r"
        return LeaseGrantInt(self.term, self.token, self.lease_ttl_s)

    def rotate(self):
        self.token += "b"                                     # the transport's own background renewal

    def bump_term(self):
        self.term += 1
        self.token = f"t{self.term}"

    def _check_lease(self, lease):
        self.creds_seen.append(lease)
        assert lease["term"] == self.term and lease["token"] == self.token, (lease, self.term, self.token)

    def _commit_fault(self, record):
        if self.refuse_next_commit_with:
            why, self.refuse_next_commit_with = self.refuse_next_commit_with, None
            raise _LeaseRefused(why)
        super()._commit_fault(record)


def test_transport_grant_is_consumed_and_lease_loss_reacquires_under_the_same_holder():
    """Finding 3 / Review 1: token + TTL come from the transport's grant; a
    rotated token is adopted; a term change, a lease refusal at commit or
    exhausted retries lose the lease -> abandon rounds + in-flight, re-claim
    under the same holder, adopt (term, token), reopen; never a retry storm."""
    t = S3LikeTransport()
    s, _, clock, cfg = build(transport=t)
    assert s.start() == TERM and s.lease.token == "t1" and s.lease.ttl_s == 100.0 and s.lease.expires_at == 100.0
    t.rotate()                                                # background renewal by the transport
    for n in (1, 2, 3):
        send(s, t, n)
    rec1 = s.tick()[0]
    assert s.lease.token == "t1b" and t.creds_seen[-1]["token"] == "t1b" and s.metrics["trunk_lease_token_rotated"] == 1
    clock.t = 50.0                                            # our own renewal at half TTL, with the adopted token
    s.tick()
    assert t.renew_calls == 1 and s.lease.token == "t1br" and s.lease.acquired_at == 50.0
    # a term change under the transport: loss, abandon, re-claim next tick, records under the new term
    send(s, t, 1)
    s.tick()
    assert s.clock(0).sent == {1}
    t.bump_term()
    clock.t = 51.0
    assert s.tick() == [] and s.lease_lost and any(a.startswith("lease_lost:term_changed:3->4") for a in s.alarms)
    assert not s.clock(0).is_open and s.snapshot()["inflight"] == []
    clock.t = 52.0
    assert s.tick() == [] and not s.lease_lost and s.term == 4 and s.lease.token == "t4" and s.clock(0).is_open
    assert "lease_reacquired:4" in s.alarms
    for n in (1, 2, 3):
        send(s, t, n, term=4, offer_id=f"o{n}-v1-retry")       # new offer ids: the abandoned slots are free again
    rec2 = s.tick()[0]
    assert rec2.term == 4 and rec2.version == 2 and rec2.prev_digest == rec1.digest
    assert all(r.node_id != 1 or r.offer_id != "o1-0-1" for r in rec2.contributors)   # the abandoned round's offer is absent
    # a lease refusal at commit is a loss (in-flight dropped), not a retry
    t.refuse_next_commit_with = "lease_lost"
    for n in (1, 2, 3):
        send(s, t, n, term=4)
    assert s.tick() == [] and s.lease_lost and s.snapshot()["inflight"] == [] and s.metrics["trunk_commit_lease_refused"] == 1
    assert "trunk_commit_retry" not in s.metrics and s.head(0)[0] == 2
    clock.t = 53.0
    assert s.tick() == [] and not s.lease_lost and s.term == 4
    # exhausted generic retries are a loss too (the home is unreachable), then a re-claim resumes
    t.fail_commit, t.fail_commit_persistent = "refuse", True
    for n in (1, 2, 3):
        send(s, t, n, term=4, offer_id=f"o{n}-v2-retry")         # fresh offer ids after the abandoned round
    for _ in range(syncer_mod.MAX_COMMIT_RETRIES + 1):
        clock.t += 1.0
        s.tick()
    assert any(k.startswith("trunk_lease_lost:commit_retries_exhausted:f0@v3") for k in s.metrics), \
        sorted(k for k in s.metrics if "lease" in k or "commit" in k)
    assert s.snapshot()["inflight"] == []
    t.fail_commit, t.fail_commit_persistent = None, False
    clock.t += 1.0
    s.tick()
    for n in (1, 2, 3):
        send(s, t, n, term=4, offer_id=f"o{n}-v2-again")
    assert s.tick()[0].version == 3 and s.head(0)[0] == 3


def test_real_relay_transport_survives_lease_expiry_without_a_restart(tmp_path):
    """Review 1: TrunkSyncer + the real RelaySyncerTransport on an in-process
    relay with a short TTL; the relay goes away longer than the TTL while the
    syncer process stays up; the lease lapses, is re-claimed under the same
    holder with a new term, and commits continue under that term."""
    s3 = pytest.importorskip("tests.runtime.test_trunk_syncer_s3")
    from mesh.runtime.trunk_syncer.merge import SyncerConfig
    relays = s3.Relays(tmp_path, ("a",))
    try:
        p = relays.fragment_homed_at("a")
        relays.home("a").lease_ttl_s = 3.0
        transport = relays.syncer("a", holder_id=100 + p, lease_ttl_s=3.0)
        geom = TinyGeometry(fragment_id=p)
        gen = torch.Generator().manual_seed(11)
        pub0 = (torch.randn(geom.numel, generator=gen) * 0.1).to(torch.bfloat16)
        cfg = SyncerConfig(memory_mode="control", block_size=128, min_cohort=3, density_schedule="0:0.25")
        roster = roster_owners(1, 2, 3, learners=(4,))
        s = TrunkSyncer(
            transport=transport, states={p: FragmentSyncState.genesis(p, pub0, views=geom.views)}, roster=roster,
            throughput=throughput_for(roster), bounds=Bounds("real", cumulative_window=4), run_epoch=RUN_EPOCH,
            loop_cfg=loop_cfg(absolute_every=8, close_budget="1000", lease_reacquire_max=500), cfg=cfg,
            views={p: geom.views}, clock=time.monotonic, code_version="test", holder=f"test:home{p}",
            state_dir=str(tmp_path / "syncer"),
        )
        term1 = s.start()
        assert term1 >= 1 and s.lease.token and s.lease.ttl_s > 0.0
        boxes = {n: relays.learner("a", node_id=n) for n in (1, 2, 3, 4)}   # offers go THROUGH the relay

        def offer(version, term):
            for n, box in boxes.items():
                env, pk = geom.envelope(n, version, s.head(p)[1], gen, term=term)
                box.send(env, pk)

        offer(0, term1)
        rec1 = s.tick()[0]
        assert rec1.kind == KIND_UPDATE and rec1.term == term1 and transport.head(p) == (1, rec1.digest)
        # the relay is gone longer than the TTL; the syncer process stays up
        relays.stop("a")
        time.sleep(4.0)
        relays.restart("a")
        deadline = time.monotonic() + 20.0
        while time.monotonic() < deadline and not any(a.startswith("lease_reacquired:") for a in s.alarms):
            s.tick()
            time.sleep(0.1)
        # a FRESH claim under the same holder after the expiry: term + 1 (a re-presented token would
        # have been renewed on the old term; a foreign claim in the gap would have refused ours)
        assert any(a.startswith("lease_lost:") for a in s.alarms) and s.term == term1 + 1 and not s.lease_lost
        assert f"lease_reacquired:{s.term}" in s.alarms and s.clock(p).is_open and not s.snapshot()["lease_terminal"]
        offer(1, s.term)
        rec2 = s.tick()[0]
        assert rec2.kind == KIND_UPDATE and rec2.term == s.term and rec2.version == 2
        assert transport.head(p) == (2, rec2.digest)
    finally:
        relays.close()


def test_replay_crosses_a_config_epoch_and_a_standby_restores_it(tmp_path):
    """Finding 7: the config history (epoch, changes, effective version per
    fragment) rides in the checkpoint meta and beside the pointer; a switch
    forces a checkpoint at the last old-config version; replay picks the
    config in force at each record; a standby with no state dir resumes
    from the checkpoint alone."""
    s, t, clock, cfg = build(state_dir=str(tmp_path), lc=loop_cfg(absolute_every=8))
    s.start()
    fakes = dict(merge_fn=fake_merge_class, outer_fn=fake_outer_step, publish_fn=fake_publish, install_fn=fake_install)
    for _ in range(2):
        for n in (1, 2, 3):
            send(s, t, n)
        s.tick()
    send(s, t, 1)
    s.tick()
    s.reconfigure(memory_mode="candidate")
    for n in (2, 3):
        send(s, t, n)
    rec3 = s.tick()[0]                                                    # old config; the switch applies after it
    assert rec3.stats["config_epoch"] == 0.0 and [c.version for c, _ in t.checkpoints] == [0, 3]   # forced anchor at v3
    for _ in range(2):
        for n in (1, 2, 3):
            send(s, t, n)
        s.tick()
    records = s.records(0)
    assert [r.stats["config_epoch"] for r in records] == [0.0, 0.0, 0.0, 1.0, 1.0]
    assert [r.stats["rda.candidate"] for r in records] == [0.0, 0.0, 0.0, 1.0, 1.0]
    live = s.digests(0)
    ck3, pay3 = t.checkpoints[-1]
    meta = json.loads(pay3["meta"].decode("utf-8"))
    assert meta["config_epoch"] == 1 and meta["config_history"][0]["applied"] == {"0": 3}
    # from the forced anchor: the meta carries the history
    st = replay(ck3, pay3, records, t.packets, cfg=cfg, bounds=BOUNDS, **fakes)
    assert st.digests() == live
    # from genesis across the switch: mixed records, per-record config selection
    ck0, pay0 = t.checkpoints[0]
    st0 = replay(ck0, pay0, records, t.packets, cfg=cfg, bounds=BOUNDS, config_history=s._config_history, **fakes)
    assert st0.digests() == live
    with pytest.raises(ReplayError):
        replay(ck0, pay0, records, t.packets, cfg=cfg, bounds=BOUNDS, **fakes)      # one cfg for all: mismatch
    # a standby: checkpoint + records only, no state directory
    standby_state = syncer_mod.restore_state(ck3, pay3, bounds=BOUNDS)
    standby, _, _, _ = build(transport=t, states={0: standby_state})
    assert standby.config_epoch == 1 and standby.snapshot()["config_epochs"] == {0: 1}
    assert standby._frag_cfg[0].memory_mode == "candidate" and standby.metrics["trunk_config_restored"] == 1


def test_arm_transition_matrix_switch_guard_and_per_fragment_bounds_and_weights(tmp_path):
    """Finding 8: control -> {candidate, ef_only, control_a} and back only;
    dd_plain refused; u kept, W_full recomputed, bounds kept; the first
    post-switch UPDATE is capped at the previous applied norm and the scale
    is replayed; a bounds change governs admission too; a learner weight
    change is pinned per open round."""
    s, t, clock, cfg = build(state_dir=str(tmp_path), lc=loop_cfg(absolute_every=8))
    s.start()
    for bad in ("dd_plain", "nonsense"):
        with pytest.raises(SyncerError):
            s.reconfigure(memory_mode=bad)
    assert s.reconfigure(memory_mode="candidate") == 1
    with pytest.raises(SyncerError):
        s.reconfigure(memory_mode="ef_only")                    # arm -> arm is refused; back to control first
    assert s.reconfigure(memory_mode="control") == 2
    # the switch guard: a change that would make the first step 8x larger is capped
    for _ in range(2):
        for n in (1, 2, 3):
            send(s, t, n)
        s.tick()
    u_before = {c: u.clone() for c, u in s.state(0).u.items()}
    assert s.reconfigure(rda_cap_ref="cons") == 3                 # the fake outer boosts D_exact x8 under "cons"
    for n in (1, 2, 3):
        send(s, t, n)
    rec3 = s.tick()[0]                                            # old config still
    assert rec3.stats["switch_guard_scale"] == 1.0
    for n in (1, 2, 3):
        send(s, t, n)
    rec4 = s.tick()[0]
    assert rec4.stats["config_epoch"] == 3.0 and 0.0 < rec4.stats["switch_guard_scale"] < 0.5
    assert rec4.stats["agg_rms"] == pytest.approx(rec3.stats["agg_rms"], rel=1e-3) and s.metrics["trunk_switch_guard"] >= 1
    assert all(not torch.equal(s.state(0).u[c], u_before[c]) for c in u_before)   # u carried and still updated
    for n in (1, 2, 3):
        send(s, t, n)
    rec5 = s.tick()[0]
    assert rec5.stats["switch_guard_scale"] == 1.0 and rec5.stats["agg_rms"] > 3.0 * rec4.stats["agg_rms"]
    fakes = dict(merge_fn=fake_merge_class, outer_fn=fake_outer_step, publish_fn=fake_publish, install_fn=fake_install)
    ck, pay = t.checkpoints[0]
    assert replay(ck, pay, s.records(0), t.packets, cfg=cfg, bounds=BOUNDS, config_history=s._config_history,
                  **fakes).digests() == s.digests(0)
    # bounds: admission and publication follow the reconfigured bounds from the next boundary
    tight = Bounds("tight", max_offer_rms=1e-6, max_offer_abs=100.0, max_aggregate_rms=10.0, max_aggregate_abs=100.0,
                   max_cumulative_rms=1e6, cumulative_window=4)
    assert s.reconfigure(bounds=tight) == 4
    for n in (1, 2, 3):
        send(s, t, n)
    assert s.tick()[0].kind == KIND_UPDATE                      # the open round was admitted under the old bounds
    send(s, t, 1)
    s.tick()
    assert s.metrics["trunk_refused:rms_bound"] == 1 and s._frag_bounds[0] is tight
    # learner weight: per fragment, pinned per open round, W_full recomputed
    w0 = s.w_full
    assert s.reconfigure(learner_weight=0.25, bounds=BOUNDS) == 5
    assert s._frag_learner_weight[0] == 1.0 and s.w_full == w0          # not before the boundary
    clock.t += 100.0
    s.tick()
    assert s._frag_learner_weight[0] == 0.25 and s.w_full < w0 and s.roster[4].weight == 1.0


def test_checkpoint_is_durable_only_with_enough_replicas():
    """Finding 9: the transport's ack decides; under-replicated checkpoints
    are alarmed and never retained against; a home without peers is durable
    on its own store."""
    s, t, clock, cfg = build(lc=loop_cfg(absolute_every=1, ckpt_min_replicas=2))
    t.ckpt_ack = {"accepted": True, "replicas": 2, "replica_errors": []}
    s.start()
    assert s.checkpoints(0) and [v for _, v in t.retained] == [0]
    t.ckpt_ack = {"accepted": True, "replicas": 1, "replica_errors": ["b: timeout"]}
    for n in (1, 2, 3):
        send(s, t, n)
    s.tick()
    assert s.metrics["trunk_checkpoint_underreplicated"] == 1 and [v for _, v in t.retained] == [0]
    assert any(a.startswith("checkpoint_underreplicated:f0@v1") for a in s.alarms) and len(s.checkpoints(0)) == 1
    t.ckpt_ack = {"accepted": True, "replicas": 0, "replica_errors": []}    # no peers configured: own store
    for n in (1, 2, 3):
        send(s, t, n)
    s.tick()
    assert [v for _, v in t.retained] == [0, 2]
    t.ckpt_ack = {"accepted": False, "replicas": 3, "replica_errors": []}
    for n in (1, 2, 3):
        send(s, t, n)
    s.tick()
    assert s.metrics["trunk_checkpoint_underreplicated"] == 2
    # asynchronous replication (S3): the ack says pending; the commit path does not wait; retention
    # follows once checkpoint_state reports the minimum, or the checkpoint is alarmed at the deadline
    s2, t2, clock2, _ = build(lc=loop_cfg(absolute_every=1, ckpt_min_replicas=2, ckpt_wait_s=50.0))
    t2.ckpt_ack = {"accepted": True, "replicas": 0, "replica_errors": [], "replication": "pending"}
    t2.ckpt_states = [{"stored": True, "replicas": 1, "required": 2, "replication": "pending", "replica_errors": []},
                      {"stored": True, "replicas": 2, "required": 2, "replication": "done", "replica_errors": []}]
    s2.start()
    assert s2.metrics["trunk_checkpoint_pending"] == 1 and t2.retained == [] and s2.checkpoints(0)
    s2.tick()                                                   # replicas 1: still pending
    assert t2.retained == []
    s2.tick()                                                   # replicas 2: durable, retained
    assert t2.retained == [(0, 0)] and s2.metrics["trunk_checkpoint_replicated"] == 1
    for n in (1, 2, 3):
        send(s2, t2, n)
    s2.tick()                                                   # v1's checkpoint pending, never reaches 2
    for _ in range(3):
        clock2.t += 20.0
        s2.tick()
    assert t2.retained == [(0, 0)] and any(a.startswith("checkpoint_underreplicated:f0@v1:timeout") for a in s2.alarms)


def test_restart_keeps_the_cumulative_window_and_the_circuit_breaker_state():
    """Finding 10: RMS window, halts, stopped and sealed travel in the
    checkpoint meta (or are reconstructed from the records' stats)."""
    s, t, clock, cfg = build(lc=loop_cfg(absolute_every=100))
    s.start()
    fakes = dict(merge_fn=fake_merge_class, outer_fn=fake_outer_step, publish_fn=fake_publish, install_fn=fake_install)
    for _ in range(3):
        for n in (1, 2, 3):
            send(s, t, n)
        s.tick()
    cfg.poison = True
    for _ in range(2):
        for n in (1, 2, 3):
            send(s, t, n)
        s.tick()
    assert s.state(0).halts == 2 and len(s.state(0).rms_window) == 3
    ck = s.checkpoint_now(0)
    _, payloads = t.checkpoints[-1]
    st = syncer_mod.restore_state(ck, payloads, bounds=BOUNDS)
    assert st.halts == 2 and list(st.rms_window) == list(s.state(0).rms_window) and not st.stopped
    # without the meta payload: reconstructed from the records
    bare = {k: v for k, v in payloads.items() if k != "meta"}
    st2 = syncer_mod.restore_state(Checkpoint.from_dict({**ck.to_dict(), "meta_cid": ""}), bare, bounds=BOUNDS,
                                   records=s.records(0))
    assert st2.halts == 2 and list(st2.rms_window) == list(s.state(0).rms_window)
    # the restarted syncer trips the breaker on the THIRD halt, not on a fresh count
    s2, t2, _, cfg2 = build(transport=t, states={0: st}, since_seq=ck.ingest_seq, lc=loop_cfg(absolute_every=100), cfg=cfg)
    s2.start()
    for n in (1, 2, 3):
        send(s2, t2, n)
    rec = s2.tick()[0]
    assert rec.reason == REASON_HALT and s2.is_stopped(0) and rec.stats["halt_consecutive"] == 3.0
    assert replay(ck, payloads, s.records(0), t.packets, cfg=cfg, bounds=BOUNDS, **fakes).halts == 2


def test_roster_seeded_liveness_silent_alarm_noop_streak_and_roster_late_accounting():
    """Finding 14 / Review 4: every roster member is expected from the start;
    a member unheard for 2 periods is `silent` (excluded from the live set,
    still expected); absences count against the roster; two consecutive
    quorum/cohort NOOPs alarm without stopping; early close needs min_cohort
    distinct members heard on the home."""
    s, t, clock, cfg = build(lc=loop_cfg(live_seed_roster=True, late_alarm_after=3, noop_alarm_after=2))
    assert s.loop_cfg.step_s_init == 8.0 and SyncerLoopConfig().step_s_init == 9.25 and SyncerLoopConfig().live_seed_roster
    s.start()
    assert set(s._live_roster(0, 0.0)) == {1, 2, 3, 4}
    for n in (1, 2, 3):
        send(s, t, n)
    assert s.tick() == []                                       # node 4 is expected: no 3/4 early close
    clock.t = 100.0
    rec1 = s.tick()[0]
    assert rec1.kind == KIND_UPDATE and rec1.stats["close_early"] == 0.0 and rec1.stats["late_members"] == 1
    for v in range(2, 4):                                       # node 4 stays silent: absences accrue against the roster
        for n in (1, 2, 3):
            send(s, t, n)
        clock.t += 100.0
        s.tick()
    assert "late_alarm:n4:f0@v3" in s.alarms and "silent:n4" in s.alarms and s.snapshot()["silent"] == [4]
    assert set(s._live_roster(0, clock.t)) == {1, 2, 3}          # excluded from the live set ...
    for n in (1, 2, 3):
        send(s, t, n)
    rec4 = s.tick()[0]                                          # ... so the early close no longer waits for it
    assert rec4.stats["close_early"] == 1.0
    send(s, t, 4)                                               # heard again: silence recovers
    s.tick()
    assert s.snapshot()["silent"] == [] and s.metrics["trunk_silent_recovered"] == 1
    # two consecutive quorum NOOPs alarm; the fragment keeps going
    s2, t2, clock2, _ = build(lc=loop_cfg(noop_alarm_after=2))
    s2.start()
    for _ in range(2):
        send(s2, t2, 4)
        clock2.t += 100.0
        s2.tick()
    assert any(a.startswith("noop_streak:f0@v2:quorum") for a in s2.alarms) and not s2.is_stopped(0)
    for n in (1, 2, 3, 4):                                      # node 4 is live from its NOOP rounds: it must send too
        send(s2, t2, n)
    assert s2.tick()[0].kind == KIND_UPDATE and s2.snapshot()["heard"] == [1, 2, 3, 4]


def test_start_requires_the_lease():
    s, t, clock, cfg = build(not_leader=True)
    with pytest.raises(NotLeader):
        s.start()
    with pytest.raises(Exception):
        s.tick()


def test_held_lease_at_start_waits_registers_genesis_and_stop_hands_the_lease_back():
    s, t, clock, cfg = build(not_leader="held")
    genesis_digest = s.state(0).digest
    assert s.start() is None and s.lease_lost and s.metrics["trunk_lease_held"] == 1
    assert t.registered == {0: genesis_digest} and t.genesis == {0: genesis_digest}     # before the claim
    assert t.checkpoints == [] and not s.clock(0).is_open
    env, pk = make_env(1, 0, genesis_digest, rda=[0.1] * NUMEL, avg=[0.1] * NUMEL)
    assert s.intake(env, pk) == "lease_lost"
    assert s.tick() == [] and s.metrics["trunk_lease_refused:held"] == 1
    t.not_leader = False                                        # the predecessor's lease lapsed
    assert s.tick() == [] and not s.lease_lost and s.term == TERM and s.clock(0).is_open
    assert [c.version for c, _ in t.checkpoints] == [0]         # the anchor follows the first successful claim
    for n in (1, 2, 3):
        send(s, t, n)
    assert s.tick()[0].kind == KIND_UPDATE
    s.stop()
    assert getattr(t, "closed", False) and s.lease_lost and not s.clock(0).is_open and s.snapshot()["started"] is False
    with pytest.raises(SyncerError):
        s.tick()


def test_loop_config_env_and_s1b_config_parsing():
    env = {"MESH_TRUNK_H": "12", "MESH_TRUNK_TAU": "1", "MESH_TRUNK_MIN_COHORT": "2", "MESH_TRUNK_QUORUM_OWNERS": "2",
           "MESH_TRUNK_GRACE_GAMMA": "0.25", "MESH_TRUNK_CLOSE_BUDGET": "45", "MESH_TRUNK_ABSOLUTE_EVERY": "4",
           "MESH_CSRDA_LEARNER_WEIGHT": "0.5", "MESH_TRUNK_MAX_HALTS": "2"}
    lc = SyncerLoopConfig.from_env(env)
    assert (lc.H, lc.tau, lc.slack_steps, lc.min_cohort, lc.quorum_owners) == (12, 1, 12, 2, 2)
    assert lc.grace_gamma == 0.25 and lc.close_budget_value == 45.0 and lc.absolute_every == 4
    assert lc.learner_weight == 0.5 and lc.max_consecutive_halts == 2
    assert SyncerLoopConfig.from_env({}).close_budget_value == "period"
    with pytest.raises(ValueError):
        SyncerLoopConfig(min_cohort=0)
    with pytest.raises(ValueError):
        SyncerLoopConfig(close_budget="-1")

    from dataclasses import dataclass

    @dataclass
    class Cfg:
        memory_mode: str = "control"
        outer_lr: float = 0.7
        min_cohort: int = 3
        learner_weight: float = 1.0
        density_schedule: tuple = ((0, 0.125),)
        qk_clip: bool = False

    cfg = syncer_config_from_env(Cfg, {"MESH_TRUNK_MEMORY": "candidate", "MESH_TRUNK_OUTER_LR": "0.5",
                                       "MESH_TRUNK_MIN_COHORT": "4", "MESH_CSRDA_LEARNER_WEIGHT": "0.5",
                                       "MESH_TRUNK_DENSITY_SCHEDULE": "0:0.1", "MESH_TRUNK_QK_CLIP": "1"})
    assert (cfg.memory_mode, cfg.outer_lr, cfg.min_cohort, cfg.learner_weight, cfg.qk_clip) == ("candidate", 0.5, 4, 0.5, True)
    assert cfg.density_schedule == ((0, 0.125),)               # schedule strings are S1b's to parse
    assert syncer_config_from_env(None, {}) is None or syncer_mod.SyncerConfig is not None


def test_controller_codec_round_trips_dict_and_class_objects():
    codec = DefaultControllerCodec()
    assert codec.decode(codec.encode({"calls": 3, "ema": 0.5})) == {"calls": 3, "ema": 0.5}
    assert codec.encode({"a": 1}) == codec.encode({"a": 1})

    class Ctl:
        def __init__(self, x):
            self.x = x

        def to_dict(self):
            return {"x": self.x}

        @classmethod
        def from_dict(cls, d):
            return cls(d["x"])

    Ctl.__module__ = __name__
    Ctl.__qualname__ = "test_controller_codec_round_trips_dict_and_pickle_objects.<locals>.Ctl"
    globals()["_CtlForCodec"] = Ctl
    Ctl.__qualname__ = "_CtlForCodec"
    # a controller class is named to the codec in code; a payload cannot name one (review finding H4)
    own = DefaultControllerCodec(classes=[Ctl])
    data = own.encode(Ctl(4))
    assert data.startswith(b"CTLJ") and own.decode(data).x == 4
    with pytest.raises(SyncerError):
        codec.decode(data)
    with pytest.raises(SyncerError):
        codec.encode(Ctl(4))


def test_close_gap_staggers_consecutive_closes_in_fragment_order():
    """With close_gap_factor, closes on one home are spaced >= factor * (H /
    fragments) * step_ema apart in fragment-id order: a synchronized backlog
    (start, resume) turns into the P=H stagger instead of a lockstep."""
    lc = loop_cfg(close_budget="100", close_gap_factor=0.5)
    s, t, clock, cfg = build(fragments=(0, 1, 2), lc=lc)
    s.start()
    gap = s.close_gap_s()
    assert gap == pytest.approx(0.5 * (lc.H / 3.0) * s._clocks[0].step_ema) and gap > 0.0
    for p in (0, 1, 2):
        for node in (1, 2, 3):
            send(s, t, node, p=p)
    clock.t = 100.0
    recs = s.tick()
    assert [r.fragment_id for r in recs] == [0]
    clock.t = 100.0 + gap - 0.01
    assert s.tick() == []
    clock.t = 100.0 + gap
    assert [r.fragment_id for r in s.tick()] == [1]
    clock.t = 100.0 + 2 * gap
    assert [r.fragment_id for r in s.tick()] == [2]
    assert s.head(0)[0] == 1 and s.head(1)[0] == 1 and s.head(2)[0] == 1
    # off by default: everything due closes in one tick
    s2, t2, clock2, _ = build(fragments=(0, 1), lc=loop_cfg(close_budget="100"))
    s2.start()
    for p in (0, 1):
        send(s2, t2, 1, p=p)
    clock2.t = 100.0
    assert sorted(r.fragment_id for r in s2.tick()) == [0, 1]


def test_step_s_target_is_published_instead_of_the_measured_p50():
    """A fixed accumulation target keeps the boxes' alignment loop from
    chasing its own moving median; the clock still uses measured reports."""
    s, t, clock, cfg = build(lc=loop_cfg(close_budget="100", step_s_target=8.5))
    s.start()
    send(s, t, 1, step_s=13.0)
    send(s, t, 2, step_s=13.0)
    send(s, t, 3, step_s=13.0)
    clock.t = 100.0
    rec = s.tick()[0]
    assert rec.stats["step_s_p50"] == 8.5
    assert s.step_s_p50(0) == 13.0 and s.published_step_s_p50(0) == 8.5
    s2, t2, clock2, _ = build(lc=loop_cfg(close_budget="100"))
    s2.start()
    send(s2, t2, 1, step_s=13.0)
    clock2.t = 100.0
    assert s2.tick()[0].stats["step_s_p50"] == 13.0
    with pytest.raises(ValueError):
        loop_cfg(step_s_target=-1.0)


def test_clock_hardening_clamps_reports_and_keeps_the_hard_close_monotone():
    from mesh.runtime.trunk_syncer.admission import CLOSE_PERIOD, RoundClock

    c = RoundClock(H=24, tau=2, quorum_owners=1, min_cohort=1, grace_gamma=0.0, step_s_init=8.0,
                   close_margin_s=46.0, anchored_due=True, slow_cap=2.0, clock=lambda: 0.0)
    c.note_report(9, 1e308, 0.0)                        # absurd report is clamped to 4 x the fleet estimate
    assert c.reported_p50() <= 4.0 * 8.0 + 1e-9
    c.open(1, 0.0)
    live = {1: 8.0, 2: 15.0}
    hard = c.hard_close_s(live)
    assert hard == 24 * 15.0 + 46.0
    assert c.hard_close_s({1: 8.0}) == hard             # member 2 aged out: the deadline does not regress
    c.note_sent(1, 100.0)                                # sent but no admitted packet: quorum never met
    d = c.poll(hard + 1.0, live={1: 8.0, 3: 8.0})
    assert d is not None and d.reason == CLOSE_PERIOD and d.late == 1   # hard close past the deadline


def test_close_gap_round_robin_does_not_starve_higher_fragments():
    lc = loop_cfg(close_budget="1", close_gap_factor=1.0)
    s, t, clock, cfg = build(fragments=(0, 1, 2), lc=lc)
    s.start()
    gap = s.close_gap_s()
    seen = []
    for k in range(6):
        for p in (0, 1, 2):
            if s.head(p)[0] == len([x for x in seen if x == p]):
                send(s, t, 1, p=p)
        clock.t = 1.0 + k * (gap + 0.01)
        seen += [r.fragment_id for r in s.tick()]
    assert set(seen) == {0, 1, 2}, seen


def test_deadline_island_cannot_hold_fleet_and_can_requalify():
    s, t, clock, _ = build(lc=loop_cfg(deadline_participation=True))
    s.start()
    # First demonstrate successful service twice, including the future island.
    for _ in range(2):
        for n in (1, 2, 3, 4):
            send(s, t, n)
        assert len(s.tick()) == 1
    assert 4 in s._deadline_roster(0, clock.t)
    for _ in range(3):
        send(s, t, 4, version=0)  # heartbeat from a stale node is NOT success
        for n in (1, 2, 3):
            send(s, t, n)
        assert s.tick() == []
        clock.t += 100
        assert len(s.tick()) == 1
    assert 4 in s._live_roster(0, clock.t)  # still connected, still a member
    assert 4 not in s._deadline_roster(0, clock.t)
    for n in (1, 2, 3):
        send(s, t, n)
    assert s.tick() == []  # nominal admission opportunity remains available
    clock.t += 100
    rec = s.tick()[0]  # the island cannot extend the nominal window
    assert rec.stats['waited_s'] == 100
    assert rec.stats['live_members'] == 4
    assert rec.stats['deadline_eligible'] == 3
    assert rec.stats['n_admitted'] == 3
    for i in range(2):
        for n in (1, 2, 3, 4):
            send(s, t, n)
        assert len(s.tick()) == 1
        assert (4 in s._deadline_roster(0, clock.t)) == (i == 1)


def test_deadline_probation_is_per_fragment_and_does_not_weaken_owner_quorum():
    s, t, clock, _ = build(fragments=(0, 1), lc=loop_cfg(deadline_participation=True))
    s.start()
    for _ in range(2):
        for n in (1, 2, 3, 4):
            send(s, t, n, p=0)
        assert len(s.tick()) == 1
    assert 4 in s._deadline_roster(0, clock.t)
    assert 4 not in s._deadline_roster(1, clock.t)
    s2, t2, c2, _ = build(roster_owners(1, learners=(4, 5, 6)),
                          lc=loop_cfg(deadline_participation=True))
    s2.start()
    for n in (4, 5, 6):
        send(s2, t2, n)
    assert s2.tick() == []
    c2.t = 100
    assert s2.tick()[0].reason == REASON_QUORUM
    assert not s2._deadline_roster(0, c2.t)


def test_incarnation_eviction_does_not_count_as_deadline_success():
    s, t, clock, _ = build(lc=loop_cfg(deadline_participation=True))
    s.start()
    send(s, t, 4)
    assert s.tick() == []
    s._bump_incarnation(4, s.roster[4].incarnation + 1)
    for n in (1, 2, 3):
        send(s, t, n)
    rec = s.tick()[0]
    assert 4 not in {r.node_id for r in rec.accepted()}
    assert s.snapshot()['deadline_participation'][0][4]['successes'] == 0


def test_replacing_roster_retires_absent_nodes_but_preserves_open_work():
    s, t, clock, cfg = build()
    s.start()
    for node in (1, 2, 3, 4):
        send(s, t, node)
    # Intake now so retirement occurs after this work was validly admitted.
    s._ingest(clock.t)
    old_mass = s.w_full
    s.update_roster({n: m for n, m in s.roster.items() if n != 4}, replace=True, roster_epoch=2)
    assert 4 not in s.roster and 4 not in s.throughput
    assert s.w_full < old_mass
    rec = s.tick()[0]
    assert {r.node_id for r in rec.accepted()} == {1, 2, 3, 4}
    assert rec.stats['w_full'] == old_mass


@pytest.mark.parametrize('fine', [True, False])
def test_launch_gate_retry_inflight_opens_next_round_once(fine, monkeypatch):
    s, t, clock, _ = build(fine_grained=fine)
    # Production enables the launch gate; its release path also opens rounds.
    s._launch_gate = SimpleNamespace(check=lambda: True)
    s.start()
    t.fail_commit = 'refuse'
    for n in (1, 2, 3):
        send(s, t, n)
    assert s.tick() == []
    assert 0 in s._inflight and s._rounds[0] is None
    assert not s.clock(0).is_open
    record = s._inflight[0][0]
    opened = []
    original = s._open_round

    def track_open(p, now):
        opened.append((p, s.head(p)[0], p in s._inflight))
        original(p, now)

    monkeypatch.setattr(s, '_open_round', track_open)
    assert s.tick() == [record]
    assert opened == [(0, record.version, False)]
    assert s.clock(0).is_open and s._rounds[0].version == record.version
    assert not s._inflight
    for n in (1, 2, 3):
        send(s, t, n)
    assert s.tick()[0].version == record.version + 1
