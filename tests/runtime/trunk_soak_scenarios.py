"""M0 trunk soak scenarios: the CPU fleet soak of NEXT_RUN_CONTRACT section 9
(gate 3) as data + assertions, independent of the implementation.

This module is a LIBRARY. It defines
  * the interfaces track A (TrunkChain: the canonical per-fragment chain on
    the term-fenced authority) and track B (TrunkClient: the trainer's
    trunk applier) must satisfy (`TrunkChain`, `ChainFactory`, `TrunkClient`,
    `ClientFactory`, plain typing.Protocols),
  * the ten M0 scenarios (`SCENARIOS`), each a generator of events with
    expected dispositions,
  * the runner `run_scenario(scenario, chain_factory, client_factory)` that
    drives any chain/client pair through a scenario, checks every expected
    disposition and, at the end, the final invariant

        all eligible nodes share one (seq, digest) vector per fragment;
        zero stale accepts, zero non-MEMBER accepts, zero accepts below the
        offer's role weight; zero skips,

  * in-memory fakes (`FakeChainFactory`, `FakeClientFactory`) that implement
    the interfaces so the harness is testable today (tests/runtime/
    test_trunk_soak_scenarios.py). They are NOT the implementation under
    test: when tracks A and B land, the same scenarios run against their
    factories (in-process relay chain + real client on a CPU trainer
    double, then the deployed relays), unchanged.

Every definition (root, record, offer, bounds, admission) is imported from
mesh.runtime.canonical_root and never redefined here.

Model (contract section 10, round-4 corrections)
  A ROUND is one boundary: every offer submitted during the boundary is
  pinned to the ONE global root V current at that time; at the boundary's
  close the authority appends exactly one record per fragment (UPDATE from
  the admitted offers, else NOOP: abandoned / pause / quorum / halt), all
  carrying base_root_hash == V.hash, and the root advances to V+1. Pinning
  offers to the full global root makes per-fragment staggered resolution
  impractical (resolving fragment g would invalidate every pending offer
  for fragment f), hence `resolve_boundary()` rather than a per-fragment
  resolve; if track A resolves per fragment instead, only `Resolve`'s
  handler changes.

  Roster (user decision 2026-09-04): owners AND learners are roster
  members. Any member with a known incarnation whose offer is pinned to the
  head root is admitted at its role weight (`Member.weight`) and its delta
  enters the weighted mean; owners count for quorum (K of the owner roster
  at the root), learners never satisfy quorum. A node outside the roster is
  `not_member`; a member at weight 0 is `zero_weight`.

  A client applies ONLY local_seq+1 (verifying predecessor hash, pre-digest,
  delta cid/digest and post-digest), or ONE composed payload spanning
  (local_seq, head]; anything else is `out_of_order` / `duplicate` /
  `refused` and changes nothing. A node that is behind keeps training but is
  refused (`wrong_root`) until it catches up.

Persistence points (track A exposes them by these names, in order)
  offer_admitted    admission decided, offer NOT yet durable   (lost on crash)
  offer_journaled   offer durable, ack not yet returned         (re-offer -> duplicate)
  record_appended   boundary records durable, not yet published
  record_published  records published (clients may have fetched them)
A crash armed at a point fires (ChainCrashed) when the chain reaches it;
the factory's `restart` rebuilds the chain from durable state only. After
a restart the head is unchanged or advanced by exactly one seq, every
record observed before the crash is still there with the same hash, and
the chain verifies.
"""

from __future__ import annotations

import collections
from dataclasses import dataclass, field
from typing import Callable, Iterator, Mapping, Protocol, Sequence

from mesh.runtime.canonical_root import (
    Admission, Bounds, ChainRecord, GENESIS_PREV, GlobalRoot, Member, NOOP, OfferBinding, UPDATE,
    admit_offer, blake, canonical_json, verify_chain,
)

# ------------------------------------------------------------ vocabulary --

P_OFFER_ADMITTED = "offer_admitted"
P_OFFER_JOURNALED = "offer_journaled"
P_RECORD_APPENDED = "record_appended"
P_RECORD_PUBLISHED = "record_published"
PERSISTENCE_POINTS = (P_OFFER_ADMITTED, P_OFFER_JOURNALED, P_RECORD_APPENDED, P_RECORD_PUBLISHED)

# admission dispositions == canonical_root.Admission.reason
ADMITTED = "admitted"
WRONG_ROOT = "wrong_root"
WRONG_EPOCH = "wrong_epoch"
STALE_TERM = "stale_term"
NOT_MEMBER = "not_member"
STALE_INCARNATION = "stale_incarnation"
DUPLICATE = "duplicate"
NONFINITE = "nonfinite"
RMS_BOUND = "rms_bound"
ABS_BOUND = "abs_bound"
ZERO_WEIGHT = "zero_weight"
# apply / transport dispositions
APPLIED = "applied"
OUT_OF_ORDER = "out_of_order"
REFUSED = "refused"
UNREACHABLE = "unreachable"
CRASHED = "crashed"
DOWN = "down"
SUPPRESSED = "suppressed"
# NOOP reasons
R_ABANDONED = "abandoned"
R_PAUSE = "pause"
R_QUORUM = "quorum"
R_HALT = "halt"
# resolve dispositions
MIXED = "MIXED"


class ChainCrashed(RuntimeError):
    """An armed crash fired: the chain is dead until ChainFactory.restart."""


class ChainDown(RuntimeError):
    """A call on a dead chain."""


# ------------------------------------------------------------ interfaces --


@dataclass(frozen=True)
class FleetSpec:
    fragments: int
    owners: tuple[int, ...]
    learners: tuple[int, ...]
    bounds: Bounds
    run_epoch: int = 1
    roster_epoch: int = 1
    term: int = 1
    config_digest: str = blake(b"m0-trunk-soak")
    owner_weight: float = 1.0
    learner_weight: float = 1.0
    weight_overrides: tuple[tuple[int, float], ...] = ()   # (node, weight) exceptions, e.g. a weight-0 learner

    @property
    def nodes(self) -> tuple[int, ...]:
        return tuple(self.owners) + tuple(self.learners)

    def weight_of(self, node_id: int) -> float:
        for n, w in self.weight_overrides:
            if n == node_id:
                return float(w)
        return float(self.owner_weight if node_id in self.owners else self.learner_weight)

    def roster(self, incarnation: int = 1) -> dict[int, Member]:
        """The static roster every member starts from: owners and learners at
        their role weight, all at `incarnation`."""
        return {
            n: Member(incarnation=int(incarnation), weight=self.weight_of(n), owner=n in self.owners)
            for n in self.nodes
        }


@dataclass(frozen=True)
class OfferMessage:
    """What a node sends: the binding, the payload stats the relay judges
    (rms, max_abs, finite) and the payload itself (opaque to the harness)."""
    binding: OfferBinding
    stats: Mapping[str, float]
    payload: object


@dataclass(frozen=True)
class ComposedPayload:
    """ONE catch-up payload for one fragment: composition of every UPDATE
    delta in (from_seq, to_seq] plus the records it spans, so the client can
    verify the chain it is jumping over."""
    fragment_id: int
    from_seq: int
    to_seq: int
    from_digest: str
    to_digest: str
    records: tuple[ChainRecord, ...]
    payload: object


@dataclass(frozen=True)
class AppliedEntry:
    """One client-side transition of one fragment (record or composed)."""
    from_seq: int
    to_seq: int
    digest: str
    via: str          # "record" | "composed"


class TrunkChain(Protocol):
    """Track A: the canonical trunk chain on the authority."""

    def current_root(self) -> GlobalRoot: ...
    def term(self) -> int: ...
    def roster(self) -> Mapping[int, Member]: ...      # node -> Member(incarnation, weight, owner)
    def bounds(self) -> Bounds: ...
    def head(self, fragment_id: int) -> tuple[int, str]: ...
    def submit_offer(self, offer: OfferBinding, payload_stats: Mapping[str, float], payload: object) -> Admission: ...
    def resolve_boundary(self, *, reason: str = "") -> Sequence[ChainRecord]: ...   # one record per fragment id 0..F-1
    def records(self, fragment_id: int, *, from_seq: int = 1) -> Sequence[ChainRecord]: ...
    def fetch_delta(self, delta_cid: str) -> object: ...
    def composed_delta(self, fragment_id: int, *, from_seq: int) -> ComposedPayload: ...
    def set_incarnation(self, node_id: int, incarnation: int) -> None: ...
    def persistence_points(self) -> Sequence[str]: ...
    def arm_crash(self, point: str) -> None: ...


class ChainFactory(Protocol):
    def create(self, spec: FleetSpec) -> TrunkChain: ...
    def restart(self, chain: TrunkChain) -> TrunkChain: ...   # from durable state only


class TrunkClient(Protocol):
    """Track B: the trainer's trunk applier / offer builder."""
    node_id: int
    incarnation: int

    def local_root(self) -> GlobalRoot: ...
    def local_head(self, fragment_id: int) -> tuple[int, str]: ...
    def make_offer(self, fragment_id: int, *, offer_id: str, capture_step: int, rms: float = 1.0,
                   max_abs: float | None = None, finite: bool = True,
                   base_root_hash: str | None = None, incarnation: int | None = None) -> OfferMessage: ...
    def apply_record(self, record: ChainRecord, payload: object) -> str: ...
    def apply_composed(self, composed: ComposedPayload) -> str: ...
    def apply_log(self, fragment_id: int) -> Sequence[AppliedEntry]: ...


class ClientFactory(Protocol):
    def create(self, spec: FleetSpec, node_id: int, incarnation: int) -> TrunkClient: ...
    def rejoin(self, client: TrunkClient, incarnation: int) -> TrunkClient: ...   # fresh incarnation, empty state


# ---------------------------------------------------------------- events --


@dataclass(frozen=True)
class Offer:
    node: int
    fragment: int
    expect: tuple[str, ...] = (ADMITTED,)
    rms: float = 1.0
    max_abs: float | None = None
    finite: bool = True
    base: str = "local"                 # "local" | "head" | "genesis" | <root hash>
    incarnation: int | None = None
    offer_id: str | None = None


@dataclass(frozen=True)
class Resolve:
    expect: tuple[str, ...] = (UPDATE,)   # UPDATE | NOOP | crashed
    reason: str = ""                      # requested from the chain: "" | pause | halt
    expect_reason: str | None = None      # NOOP reason expected (defaults to `reason` when given)
    contributors: tuple[int, ...] | None = None

    @property
    def noop_reason(self) -> str | None:
        return self.expect_reason if self.expect_reason is not None else (self.reason or None)


@dataclass(frozen=True)
class Deliver:
    nodes: tuple[int, ...]
    mode: str = "records"                 # records | composed | duplicate | reordered
    expect: tuple[str, ...] = (APPLIED,)


@dataclass(frozen=True)
class Partition:
    nodes: tuple[int, ...]


@dataclass(frozen=True)
class Heal:
    nodes: tuple[int, ...]


@dataclass(frozen=True)
class ArmCrash:
    point: str


@dataclass(frozen=True)
class Restart:
    expect_head_advanced: bool | None = None


@dataclass(frozen=True)
class Rejoin:
    node: int
    incarnation: int


@dataclass(frozen=True)
class Check:
    pass


@dataclass(frozen=True)
class Eligible:
    nodes: tuple[int, ...]
    eligible: bool


Event = Offer | Resolve | Deliver | Partition | Heal | ArmCrash | Restart | Rejoin | Check | Eligible


@dataclass
class Outcome:
    event: Event
    disposition: object              # str, or {node: str} for Deliver
    detail: object = None
    failures: tuple[str, ...] = ()

    @property
    def ok(self) -> bool:
        return not self.failures


@dataclass(frozen=True)
class Scenario:
    name: str
    description: str
    events: Callable[["RunContext"], Iterator[Event]]
    fragments: int = 2
    owners: tuple[int, ...] = tuple(range(10))
    learners: tuple[int, ...] = (10, 11, 12, 13)
    bounds: Bounds = Bounds(bounds_id="m0-soak", max_offer_rms=10.0, max_offer_abs=100.0, min_quorum_owners=5)
    zero_effect_nodes: tuple[int, ...] = ()   # a twin run without these nodes' offers must end at the same digests
    learner_weight: float = 1.0
    weight_overrides: tuple[tuple[int, float], ...] = ()

    def spec(self) -> FleetSpec:
        return FleetSpec(fragments=self.fragments, owners=self.owners, learners=self.learners, bounds=self.bounds,
                         learner_weight=self.learner_weight, weight_overrides=self.weight_overrides)


# ---------------------------------------------------------------- ledger --


class Ledger:
    """What the runner itself knows about admissions, keyed by (fragment,
    root hash): the authority's records must agree with it."""

    def __init__(self) -> None:
        self.admitted: dict[tuple[int, str], set[int]] = collections.defaultdict(set)
        self.maybe: dict[tuple[int, str], set[int]] = collections.defaultdict(set)
        self.stale_accepts: list[str] = []
        self.count: collections.Counter = collections.Counter()

    def record(self, binding: OfferBinding, root: GlobalRoot, adm: Admission, *,
               roster: Mapping[int, Member]) -> list[str]:
        key = (binding.fragment_id, root.hash)
        self.count[adm.reason] += 1
        failures = []
        if adm.ok:
            if binding.base_root_hash != root.hash:
                msg = f"STALE ACCEPT node {binding.node_id} f{binding.fragment_id}: base {binding.base_root_hash[:8]} != root {root.hash[:8]}"
                self.stale_accepts.append(msg)
                failures.append(msg)
            member = roster.get(binding.node_id)
            if member is None:
                msg = f"NON-MEMBER ACCEPT node {binding.node_id} f{binding.fragment_id}"
                self.stale_accepts.append(msg)
                failures.append(msg)
            elif float(adm.weight) != float(member.weight) or float(adm.weight) <= 0.0:
                msg = (f"WEIGHT ACCEPT node {binding.node_id} f{binding.fragment_id}: admitted at "
                       f"{adm.weight} != role weight {member.weight}")
                self.stale_accepts.append(msg)
                failures.append(msg)
            self.admitted[key].add(binding.node_id)
        elif adm.reason == DUPLICATE and binding.node_id in self.maybe[key]:
            # a duplicate verdict asserts the earlier (unacked) offer is journaled
            self.admitted[key].add(binding.node_id)
        return failures

    def crashed(self, binding: OfferBinding, root: GlobalRoot) -> None:
        self.maybe[(binding.fragment_id, root.hash)].add(binding.node_id)


# --------------------------------------------------------------- context --


class RunContext:
    def __init__(self, scenario: Scenario, chain: TrunkChain, clients: dict, *, suppressed=(),
                 client_factory: ClientFactory | None = None):
        self.scenario = scenario
        self.spec = scenario.spec()
        self.chain = chain
        self.clients = clients
        self.client_factory = client_factory
        self.owners = tuple(self.spec.owners)
        self.learners = tuple(self.spec.learners)
        self.nodes = tuple(self.spec.nodes)
        self.fragments = tuple(range(self.spec.fragments))
        self.persistence_points = tuple(chain.persistence_points())
        self.reachable: set[int] = set(self.nodes)
        self.eligible: set[int] = set(self.nodes)
        self.suppressed: set[int] = set(suppressed)
        self.chain_alive = True
        self.boundary = 0
        self.ledger = Ledger()
        self.known_heads: dict[int, tuple[int, str]] = {f: chain.head(f) for f in self.fragments}
        self.observed: dict[tuple[int, int], str] = {}     # (fragment, seq) -> record hash
        self._serial = 0

    def reachable_nodes(self) -> tuple[int, ...]:
        return tuple(n for n in self.nodes if n in self.reachable)

    def client_for(self, node: int):
        """A roster node's client, or a fresh client for a node OUTSIDE the
        roster (a stranger whose offers must be refused `not_member`)."""
        if node not in self.clients:
            if self.client_factory is None:
                raise KeyError(node)
            self.clients[node] = self.client_factory.create(self.spec, node, 1)
        return self.clients[node]

    def reachable_owners(self) -> tuple[int, ...]:
        return tuple(n for n in self.owners if n in self.reachable)

    @property
    def step(self) -> int:
        return 24 * (self.boundary + 1)

    def offer_id(self, node: int, fragment: int, tag: str = "") -> str:
        """Deterministic id for (node, fragment, next seq); a re-offer after a
        crash must carry the same id. Without a tag a serial keeps repeated
        offers in one boundary distinct (the stale re-offer scenario)."""
        seq = self.known_heads[fragment][0] + 1
        if tag:
            return f"n{node}-f{fragment}-s{seq}-{tag}"
        self._serial += 1
        return f"n{node}-f{fragment}-s{seq}-#{self._serial}"

    def note_heads(self) -> None:
        for f in self.fragments:
            self.known_heads[f] = self.chain.head(f)


# ---------------------------------------------------------------- runner --


def _fold_root(root: GlobalRoot, records: Sequence[ChainRecord]) -> GlobalRoot:
    for rec in records:
        root = root.advanced(rec.fragment_id, seq=rec.seq, digest=rec.post_digest)
    return root


def _handle_offer(ctx: RunContext, ev: Offer) -> Outcome:
    if ev.node in ctx.suppressed:
        return Outcome(ev, SUPPRESSED)
    if ev.node in ctx.nodes and ev.node not in ctx.reachable:
        return Outcome(ev, UNREACHABLE)
    if not ctx.chain_alive:
        return Outcome(ev, DOWN)
    client = ctx.client_for(ev.node)
    if ev.base == "local":
        base = None
    elif ev.base == "head":
        base = ctx.chain.current_root().hash
    elif ev.base == "genesis":
        base = _genesis_root(ctx.spec).hash
    else:
        base = ev.base
    oid = ev.offer_id or ctx.offer_id(ev.node, ev.fragment)
    msg = client.make_offer(
        ev.fragment, offer_id=oid, capture_step=ctx.step, rms=ev.rms, max_abs=ev.max_abs,
        finite=ev.finite, base_root_hash=base, incarnation=ev.incarnation,
    )
    root_before = ctx.chain.current_root()
    try:
        adm = ctx.chain.submit_offer(msg.binding, msg.stats, msg.payload)
    except ChainCrashed as exc:
        ctx.chain_alive = False
        ctx.ledger.crashed(msg.binding, root_before)
        return Outcome(ev, CRASHED, detail=str(exc))
    except ChainDown:
        ctx.chain_alive = False
        return Outcome(ev, DOWN)
    failures = ctx.ledger.record(msg.binding, root_before, adm, roster=ctx.chain.roster())
    return Outcome(ev, adm.reason, detail=adm, failures=tuple(failures))


def _handle_resolve(ctx: RunContext, ev: Resolve) -> Outcome:
    if not ctx.chain_alive:
        return Outcome(ev, DOWN)
    chain = ctx.chain
    root_before = chain.current_root()
    heads_before = {f: chain.head(f) for f in ctx.fragments}
    try:
        records = tuple(chain.resolve_boundary(reason=ev.reason))
    except ChainCrashed as exc:
        ctx.chain_alive = False
        return Outcome(ev, CRASHED, detail=str(exc))
    except ChainDown:
        ctx.chain_alive = False
        return Outcome(ev, DOWN)
    failures = []
    kinds = set()
    roster = chain.roster()
    quorum = int(chain.bounds().min_quorum_owners)
    if len(records) != len(ctx.fragments):
        failures.append(f"resolve returned {len(records)} records for {len(ctx.fragments)} fragments")
    for rec in records:
        f = rec.fragment_id
        kinds.add(rec.kind)
        seq0, dig0 = heads_before.get(f, (None, None))
        if rec.seq != (seq0 or 0) + 1:
            failures.append(f"f{f}: record seq {rec.seq} is not head+1 ({seq0})")
        if rec.pre_digest != dig0:
            failures.append(f"f{f} seq {rec.seq}: pre_digest != head digest")
        if rec.base_root_hash != root_before.hash:
            failures.append(f"f{f} seq {rec.seq}: base_root_hash {rec.base_root_hash[:8]} != round root {root_before.hash[:8]}")
        if rec.term != chain.term() or rec.run_epoch != ctx.spec.run_epoch:
            failures.append(f"f{f} seq {rec.seq}: term/epoch mismatch")
        if rec.kind == UPDATE:
            contributors = set(rec.contributors)
            key = (f, root_before.hash)
            admitted, maybe = ctx.ledger.admitted[key], ctx.ledger.maybe[key]
            if not admitted <= contributors:
                failures.append(f"f{f} seq {rec.seq}: admitted offers missing from contributors: {sorted(admitted - contributors)}")
            if not contributors <= (admitted | maybe):
                failures.append(f"f{f} seq {rec.seq}: contributors never admitted at this root: {sorted(contributors - admitted - maybe)}")
            if not contributors <= set(roster):
                failures.append(f"f{f} seq {rec.seq}: non-member contributors {sorted(contributors - set(roster))}")
            owner_contributors = {c for c in contributors if c in roster and roster[c].owner}
            if len(owner_contributors) < quorum:
                failures.append(f"f{f} seq {rec.seq}: UPDATE with {len(owner_contributors)} owners < quorum {quorum} (learners never satisfy quorum)")
            weights = rec.aggregation.get("weights") if isinstance(rec.aggregation, Mapping) else None
            if isinstance(weights, Mapping):
                for c in contributors:
                    w = weights.get(str(c), weights.get(c))
                    if c in roster and w is not None and float(w) != float(roster[c].weight):
                        failures.append(f"f{f} seq {rec.seq}: node {c} aggregated at weight {w} != role weight {roster[c].weight}")
            if ev.contributors is not None and tuple(sorted(contributors)) != tuple(sorted(ev.contributors)):
                failures.append(f"f{f} seq {rec.seq}: contributors {sorted(contributors)} != expected {sorted(ev.contributors)}")
        else:
            if ev.noop_reason is not None and rec.reason != ev.noop_reason:
                failures.append(f"f{f} seq {rec.seq}: NOOP reason {rec.reason!r} != {ev.noop_reason!r}")
            if rec.reason == R_QUORUM:
                key = (f, root_before.hash)
                owners_admitted = {n for n in ctx.ledger.admitted[key] if n in roster and roster[n].owner}
                if len(owners_admitted) >= quorum:
                    failures.append(f"f{f} seq {rec.seq}: NOOP quorum although {len(owners_admitted)} owners were admitted")
        if chain.head(f) != (rec.seq, rec.post_digest):
            failures.append(f"f{f}: head {chain.head(f)} != appended record ({rec.seq}, {rec.post_digest[:8]})")
        ctx.observed[(f, rec.seq)] = rec.hash
    try:
        expect_root = _fold_root(root_before, sorted(records, key=lambda r: r.fragment_id))
        if expect_root.hash != chain.current_root().hash:
            failures.append("root after resolve is not the fold of the appended records over the previous root")
    except ValueError as exc:
        failures.append(f"root fold: {exc}")
    disposition = kinds.pop() if len(kinds) == 1 else MIXED
    ctx.boundary += 1
    ctx.note_heads()
    return Outcome(ev, disposition, detail=records, failures=tuple(failures))


def _deliver_records(ctx: RunContext, client, f: int) -> tuple[str, list[str]]:
    failures = []
    local_seq, _ = client.local_head(f)
    for rec in ctx.chain.records(f, from_seq=local_seq + 1):
        payload = ctx.chain.fetch_delta(rec.delta_cid) if rec.kind == UPDATE else None
        d = client.apply_record(rec, payload)
        if d != APPLIED:
            failures.append(f"node {client.node_id} f{f} seq {rec.seq}: apply -> {d}")
            return d, failures
    return APPLIED, failures


def _deliver_composed(ctx: RunContext, client, f: int) -> tuple[str, list[str]]:
    local_seq, _ = client.local_head(f)
    head_seq, _ = ctx.chain.head(f)
    if head_seq == local_seq:
        return APPLIED, []
    comp = ctx.chain.composed_delta(f, from_seq=local_seq)
    failures = []
    if (comp.from_seq, comp.to_seq) != (local_seq, head_seq):
        failures.append(f"node {client.node_id} f{f}: composed spans ({comp.from_seq}, {comp.to_seq}] not ({local_seq}, {head_seq}]")
    d = client.apply_composed(comp)
    if d != APPLIED:
        failures.append(f"node {client.node_id} f{f}: composed apply -> {d}")
    return d, failures


def _deliver_duplicate(ctx: RunContext, client, f: int) -> tuple[str, list[str]]:
    local_seq, local_dig = client.local_head(f)
    if local_seq < 1:
        return REFUSED, [f"node {client.node_id} f{f}: nothing applied yet, cannot re-deliver"]
    rec = ctx.chain.records(f, from_seq=local_seq)[0]
    payload = ctx.chain.fetch_delta(rec.delta_cid) if rec.kind == UPDATE else None
    d = client.apply_record(rec, payload)
    failures = []
    if client.local_head(f) != (local_seq, local_dig):
        failures.append(f"node {client.node_id} f{f}: duplicate delivery changed the head")
    if d != DUPLICATE:
        failures.append(f"node {client.node_id} f{f}: duplicate apply -> {d}")
    return d, failures


def _deliver_reordered(ctx: RunContext, client, f: int) -> tuple[str, list[str]]:
    local_seq, local_dig = client.local_head(f)
    pending = list(ctx.chain.records(f, from_seq=local_seq + 1))
    failures = []
    if len(pending) < 2:
        failures.append(f"node {client.node_id} f{f}: reordered delivery needs >= 2 pending records, has {len(pending)}")
        return REFUSED, failures
    payloads = {r.seq: (ctx.chain.fetch_delta(r.delta_cid) if r.kind == UPDATE else None) for r in pending}
    for rec in reversed(pending):
        d = client.apply_record(rec, payloads[rec.seq])
        if rec.seq == local_seq + 1:
            if d != APPLIED:
                failures.append(f"node {client.node_id} f{f} seq {rec.seq}: in-order apply -> {d}")
        else:
            if d != OUT_OF_ORDER:
                failures.append(f"node {client.node_id} f{f} seq {rec.seq}: out-of-order delivery -> {d} (must be {OUT_OF_ORDER})")
            if client.local_head(f) != (local_seq, local_dig):
                failures.append(f"node {client.node_id} f{f} seq {rec.seq}: out-of-order delivery changed the head")
    for rec in pending[1:]:
        d = client.apply_record(rec, payloads[rec.seq])
        if d != APPLIED:
            failures.append(f"node {client.node_id} f{f} seq {rec.seq}: forward apply -> {d}")
    return APPLIED if not failures else REFUSED, failures


_DELIVER = {
    "records": _deliver_records, "composed": _deliver_composed,
    "duplicate": _deliver_duplicate, "reordered": _deliver_reordered,
}


def _handle_deliver(ctx: RunContext, ev: Deliver) -> Outcome:
    if ev.mode not in _DELIVER:
        return Outcome(ev, REFUSED, failures=(f"unknown delivery mode {ev.mode!r}",))
    if not ctx.chain_alive:
        return Outcome(ev, {n: DOWN for n in ev.nodes})
    disp: dict[int, str] = {}
    failures: list[str] = []
    for node in ev.nodes:
        if node not in ctx.reachable:
            disp[node] = UNREACHABLE
            continue
        client = ctx.clients[node]
        node_disp = APPLIED
        for f in ctx.fragments:
            try:
                d, fl = _DELIVER[ev.mode](ctx, client, f)
            except ChainDown:
                ctx.chain_alive = False
                d, fl = DOWN, [f"node {node} f{f}: chain down during delivery"]
            failures.extend(fl)
            if d != APPLIED:
                node_disp = d
        if ev.mode in ("records", "composed", "reordered") and node_disp == APPLIED:
            for f in ctx.fragments:
                if client.local_head(f) != ctx.chain.head(f):
                    failures.append(f"node {node} f{f}: after delivery {client.local_head(f)} != head {ctx.chain.head(f)}")
                    node_disp = REFUSED
        disp[node] = node_disp
    return Outcome(ev, disp, failures=tuple(failures))


def _handle_restart(ctx: RunContext, ev: Restart, chain_factory: ChainFactory) -> Outcome:
    failures = []
    try:
        ctx.chain = chain_factory.restart(ctx.chain)
    except Exception as exc:  # noqa: BLE001 - the harness reports, never hides
        return Outcome(ev, DOWN, failures=(f"restart raised {exc!r}",))
    ctx.chain_alive = True
    advanced = None
    for f in ctx.fragments:
        recs = list(ctx.chain.records(f, from_seq=1))
        try:
            verify_chain(recs)
        except ValueError as exc:
            failures.append(f"f{f} after restart: {exc}")
        seq0, dig0 = ctx.known_heads[f]
        head = ctx.chain.head(f)
        if head == (seq0, dig0):
            adv = False
        elif head[0] == seq0 + 1:
            adv = True
        else:
            adv = None
            failures.append(f"f{f} after restart: head {head} is neither the known head {(seq0, dig0[:8])} nor +1")
        if advanced is None:
            advanced = adv
        elif adv is not None and adv != advanced:
            failures.append("fragments disagree on whether the crashed boundary was durable")
        for (ff, seq), h in ctx.observed.items():
            if ff != f:
                continue
            match = [r for r in recs if r.seq == seq]
            if not match:
                failures.append(f"f{f} seq {seq}: record observed before the crash is gone after restart")
            elif match[0].hash != h:
                failures.append(f"f{f} seq {seq}: record hash changed across restart (equivocation)")
    if ev.expect_head_advanced is not None and advanced is not None and advanced != ev.expect_head_advanced:
        failures.append(f"restart: head advanced={advanced}, expected {ev.expect_head_advanced}")
    if advanced:
        ctx.boundary += 1
        for f in ctx.fragments:
            for rec in ctx.chain.records(f, from_seq=ctx.known_heads[f][0] + 1):
                ctx.observed[(f, rec.seq)] = rec.hash
    ctx.note_heads()
    return Outcome(ev, "restarted", detail={"head_advanced": bool(advanced)}, failures=tuple(failures))


def _handle_rejoin(ctx: RunContext, ev: Rejoin, client_factory: ClientFactory) -> Outcome:
    failures = []
    if not ctx.chain_alive:
        return Outcome(ev, DOWN)
    try:
        ctx.chain.set_incarnation(ev.node, ev.incarnation)
    except ChainDown:
        ctx.chain_alive = False
        return Outcome(ev, DOWN)
    member = ctx.chain.roster().get(ev.node)
    if ev.node in ctx.nodes and (member is None or int(member.incarnation) != ev.incarnation):
        failures.append(f"chain did not record incarnation {ev.incarnation} for node {ev.node}")
    ctx.clients[ev.node] = client_factory.rejoin(ctx.clients[ev.node], ev.incarnation)
    if ctx.clients[ev.node].incarnation != ev.incarnation:
        failures.append("rejoined client does not carry the new incarnation")
    return Outcome(ev, "rejoined", failures=tuple(failures))


def check_invariants(ctx: RunContext, *, nodes: Sequence[int] | None = None, final: bool = False) -> list[str]:
    """The invariant: all eligible nodes share one (seq, digest) vector per
    fragment (== the chain head); zero stale accepts, zero non-member
    accepts, zero accepts below the role weight; zero skips; the chain
    verifies; every UPDATE's contributors are admitted roster members."""
    failures: list[str] = []
    if not ctx.chain_alive:
        return ["chain is down at check time"]
    chain = ctx.chain
    roster = chain.roster()
    for f in ctx.fragments:
        recs = list(chain.records(f, from_seq=1))
        try:
            verify_chain(recs)
        except ValueError as exc:
            failures.append(f"f{f}: chain does not verify: {exc}")
        if recs and [r.seq for r in recs] != list(range(1, recs[-1].seq + 1)):
            failures.append(f"f{f}: seqs are not dense from 1")
        head = chain.head(f)
        if recs and head != (recs[-1].seq, recs[-1].post_digest):
            failures.append(f"f{f}: head {head} != last record")
        for r in recs:
            if r.kind == UPDATE and not set(r.contributors) <= set(roster):
                failures.append(f"f{f} seq {r.seq}: non-member contributor {sorted(set(r.contributors) - set(roster))}")
            if r.kind == UPDATE:
                key = (f, r.base_root_hash)
                adm = ctx.ledger.admitted[key] | ctx.ledger.maybe[key]
                if not set(r.contributors) <= adm:
                    failures.append(f"f{f} seq {r.seq}: contributors {sorted(set(r.contributors) - adm)} were never admitted at its base")
    chain_vec = tuple(chain.head(f) for f in ctx.fragments)
    want = [n for n in (nodes if nodes is not None else ctx.nodes) if n in ctx.eligible]
    vectors = {}
    for n in want:
        vec = tuple(ctx.clients[n].local_head(f) for f in ctx.fragments)
        vectors[n] = vec
        if vec != chain_vec:
            failures.append(
                f"node {n} off the canonical vector: {[(s, d[:8]) for s, d in vec]} != {[(s, d[:8]) for s, d in chain_vec]}"
            )
    if len(set(vectors.values())) > 1:
        failures.append(f"eligible nodes hold {len(set(vectors.values()))} distinct (seq, digest) vectors")
    if ctx.ledger.stale_accepts:
        failures.append(f"{len(ctx.ledger.stale_accepts)} stale / non-member / under-weight accepts")
    for n in ctx.nodes:
        for f in ctx.fragments:
            expect_from = 0
            for e in ctx.clients[n].apply_log(f):
                # a record apply advances by exactly one seq; a composed apply
                # spans exactly the records it carried; nothing else is contiguous
                if e.from_seq != expect_from or e.to_seq <= e.from_seq or (e.via == "record" and e.to_seq != e.from_seq + 1):
                    failures.append(f"node {n} f{f}: SKIP in apply log at {e} (expected from_seq {expect_from})")
                    break
                expect_from = e.to_seq
            if final and n in ctx.eligible and expect_from != chain_vec[f][0]:
                failures.append(f"node {n} f{f}: apply log ends at seq {expect_from}, head is {chain_vec[f][0]}")
    return failures


@dataclass
class ScenarioResult:
    scenario: str
    ok: bool
    failures: list[str] = field(default_factory=list)
    outcomes: list[Outcome] = field(default_factory=list)
    heads: tuple = ()
    admissions: dict = field(default_factory=dict)
    boundaries: int = 0

    def summary(self) -> str:
        return (
            f"{self.scenario:<40} {'PASS' if self.ok else 'FAIL':<4} events={len(self.outcomes):<4} "
            f"boundaries={self.boundaries:<3} failures={len(self.failures)} "
            f"admissions={dict(sorted(self.admissions.items()))}"
        )


def run_scenario(scenario: Scenario, chain_factory: ChainFactory, client_factory: ClientFactory,
                 *, log: Callable[[str], None] | None = None, twin: bool = True,
                 _suppress: Sequence[int] = ()) -> ScenarioResult:
    """Drive one scenario end to end. Never raises for a contract violation:
    every mismatch lands in `result.failures` (an exception from the
    implementation is a failure too)."""
    spec = scenario.spec()
    chain = chain_factory.create(spec)
    clients = {n: client_factory.create(spec, n, 1) for n in spec.nodes}
    ctx = RunContext(scenario, chain, clients, suppressed=_suppress, client_factory=client_factory)
    label = scenario.name + (f" [twin without {tuple(_suppress)}]" if _suppress else "")
    result = ScenarioResult(scenario=label, ok=False)
    gen = scenario.events(ctx)
    outcome: Outcome | None = None
    try:
        while True:
            ev = gen.send(outcome) if outcome is not None else next(gen)
            if isinstance(ev, Offer):
                outcome = _handle_offer(ctx, ev)
                expected = ev.expect if outcome.disposition != SUPPRESSED else (SUPPRESSED,)
                if outcome.disposition not in expected:
                    outcome.failures += (f"{ev}: disposition {outcome.disposition!r} not in {expected}",)
            elif isinstance(ev, Resolve):
                outcome = _handle_resolve(ctx, ev)
                if outcome.disposition not in ev.expect:
                    outcome.failures += (f"{ev}: disposition {outcome.disposition!r} not in {ev.expect}",)
            elif isinstance(ev, Deliver):
                outcome = _handle_deliver(ctx, ev)
                for node, d in outcome.disposition.items():
                    if d not in ev.expect:
                        outcome.failures += (f"Deliver({node}, {ev.mode}): {d!r} not in {ev.expect}",)
            elif isinstance(ev, Partition):
                ctx.reachable -= set(ev.nodes)
                outcome = Outcome(ev, "partitioned")
            elif isinstance(ev, Heal):
                ctx.reachable |= set(ev.nodes)
                outcome = Outcome(ev, "healed")
            elif isinstance(ev, ArmCrash):
                if ev.point not in ctx.persistence_points:
                    outcome = Outcome(ev, REFUSED, failures=(f"unknown persistence point {ev.point!r}",))
                else:
                    ctx.chain.arm_crash(ev.point)
                    outcome = Outcome(ev, "armed")
            elif isinstance(ev, Restart):
                outcome = _handle_restart(ctx, ev, chain_factory)
            elif isinstance(ev, Rejoin):
                outcome = _handle_rejoin(ctx, ev, client_factory)
            elif isinstance(ev, Check):
                fl = check_invariants(ctx, nodes=ctx.reachable_nodes())
                outcome = Outcome(ev, "ok" if not fl else "violated", failures=tuple(fl))
            elif isinstance(ev, Eligible):
                if ev.eligible:
                    ctx.eligible |= set(ev.nodes)
                else:
                    ctx.eligible -= set(ev.nodes)
                outcome = Outcome(ev, "eligible" if ev.eligible else "ineligible")
            else:
                outcome = Outcome(ev, REFUSED, failures=(f"unknown event {ev!r}",))
            result.outcomes.append(outcome)
            if log and outcome.failures:
                for fl in outcome.failures:
                    log(f"[{scenario.name}] {fl}")
    except StopIteration:
        pass
    except Exception as exc:  # noqa: BLE001
        result.failures.append(f"scenario raised {exc!r} after {len(result.outcomes)} events")
    result.failures.extend(fl for o in result.outcomes for fl in o.failures)
    result.failures.extend(check_invariants(ctx, final=True))
    result.boundaries = ctx.boundary
    result.admissions = dict(ctx.ledger.count)
    if ctx.chain_alive:
        result.heads = tuple(ctx.chain.head(f) for f in ctx.fragments)
    if twin and scenario.zero_effect_nodes and not _suppress:
        twin_result = run_scenario(scenario, chain_factory, client_factory, log=log, twin=False,
                                   _suppress=scenario.zero_effect_nodes)
        if twin_result.heads != result.heads:
            result.failures.append(
                f"zero-effect violated: without nodes {scenario.zero_effect_nodes} the chain ends at "
                f"{[(s, d[:8]) for s, d in twin_result.heads]} vs {[(s, d[:8]) for s, d in result.heads]}"
            )
        result.failures.extend(f"twin: {fl}" for fl in twin_result.failures)
    result.ok = not result.failures
    if log:
        log(result.summary())
    return result


def format_results(results: Sequence[ScenarioResult]) -> str:
    lines = [r.summary() for r in results]
    lines.append(f"{sum(1 for r in results if r.ok)}/{len(results)} scenarios pass")
    return "\n".join(lines)


# ------------------------------------------------------------- scenarios --


def normal_boundary(ctx: RunContext, *, owners: Sequence[int] | None = None,
                    learners: Sequence[int] = (), deliver_to: Sequence[int] | None = None,
                    expect_kind: str = UPDATE):
    """Every reachable owner (and the named learners) offers at its local
    root on every fragment, the boundary resolves to an UPDATE naming exactly
    those members, and every reachable node applies the records. Learners are
    members too; the default keeps them silent only so that each scenario
    states its contributor set explicitly."""
    owners = tuple(owners if owners is not None else ctx.reachable_owners())
    members = owners + tuple(learners)
    for node in members:
        for f in ctx.fragments:
            yield Offer(node, f, expect=(ADMITTED,))
    yield Resolve(expect=(expect_kind,), contributors=members if expect_kind == UPDATE else None)
    yield Deliver(nodes=tuple(deliver_to if deliver_to is not None else ctx.reachable_nodes()), mode="records")


def _sc_relay_sigkill(ctx: RunContext):
    """(1) SIGKILL the authority at each persistence point; restart from
    durable state; the round completes exactly once; nobody skips."""
    yield from normal_boundary(ctx)
    for point in ctx.persistence_points:
        yield ArmCrash(point)
        ids = {(n, f): ctx.offer_id(n, f, tag=f"crash-{point}") for n in ctx.owners for f in ctx.fragments}
        crashed = False
        for node in ctx.owners:
            for f in ctx.fragments:
                out = yield Offer(node, f, expect=(ADMITTED, CRASHED), offer_id=ids[(node, f)])
                if out.disposition == CRASHED:
                    crashed = True
                    break
            if crashed:
                break
        if crashed:
            yield Restart(expect_head_advanced=False)
            for node in ctx.owners:
                for f in ctx.fragments:
                    # lost before journaling -> admitted; journaled but unacked -> duplicate
                    yield Offer(node, f, expect=(ADMITTED, DUPLICATE), offer_id=ids[(node, f)])
        out = yield Resolve(expect=(UPDATE, CRASHED), contributors=ctx.owners)
        if out.disposition == CRASHED:
            r = yield Restart()
            if not r.detail["head_advanced"]:
                yield Resolve(expect=(UPDATE,), contributors=ctx.owners)
        yield Deliver(nodes=ctx.nodes, mode="records")
        yield Check()
    yield from normal_boundary(ctx)


def _sc_relay_outage(ctx: RunContext):
    """(2) 10-minute authority outage (~3 boundaries at the 51f5 cadence):
    nobody can offer, every boundary becomes an explicit NOOP (the chain
    never dams), a stale offer after the outage is refused, and every node
    catches up with ONE composed payload per fragment, then re-enters."""
    yield from normal_boundary(ctx)
    yield Partition(ctx.nodes)
    for _ in range(3):
        for node in ctx.owners:
            yield Offer(node, 0, expect=(UNREACHABLE,))
        yield Resolve(expect=(NOOP,), expect_reason=R_ABANDONED)
    yield Heal(ctx.nodes)
    yield Offer(ctx.owners[0], 0, expect=(WRONG_ROOT,))
    yield Deliver(nodes=ctx.nodes, mode="composed")
    yield Check()
    yield from normal_boundary(ctx)
    yield from normal_boundary(ctx)


def _sc_partition_3_of_10(ctx: RunContext):
    """(3) three owners partitioned for two boundaries; the other seven
    carry the rounds (quorum 5); after healing the three are refused at
    their stale root, catch up composed, and contribute again."""
    cut = ctx.owners[-3:]
    yield from normal_boundary(ctx)
    yield Partition(cut)
    for _ in range(2):
        for node in cut:
            yield Offer(node, 0, expect=(UNREACHABLE,))
        yield from normal_boundary(ctx)
    yield Heal(cut)
    for node in cut:
        for f in ctx.fragments:
            yield Offer(node, f, expect=(WRONG_ROOT,))
    yield Deliver(nodes=cut, mode="composed")
    yield Check()
    yield from normal_boundary(ctx)


def _sc_stale_root_reoffer(ctx: RunContext):
    """(4) one owner stuck at an old root re-offers every boundary; it is
    refused every time and has zero effect on the aggregates (twin run)."""
    stale = ctx.owners[-1]
    active = tuple(n for n in ctx.owners if n != stale)
    others = tuple(n for n in ctx.nodes if n != stale)
    # the stale node never receives a record: it stays at the genesis root
    yield from normal_boundary(ctx, owners=active, deliver_to=others)
    for _ in range(5):
        for f in ctx.fragments:
            yield Offer(stale, f, expect=(WRONG_ROOT,))
        yield from normal_boundary(ctx, owners=active, deliver_to=others)
        for f in ctx.fragments:
            yield Offer(stale, f, expect=(WRONG_ROOT,))
    yield Eligible((stale,), eligible=False)


def _sc_learner_offers(ctx: RunContext):
    """(5) learners are roster members: a learner at the head root is
    ADMITTED at its role weight and enters the weighted mean; a learner at a
    stale root is refused wrong_root every boundary (zero effect); a member at
    weight 0 is zero_weight; a node outside the roster is not_member; and
    learners never satisfy quorum (owners silent -> NOOP quorum even with
    admitted learner offers)."""
    at_root, stale, zero = ctx.learners[0], ctx.learners[1], ctx.learners[2]
    stranger = max(ctx.nodes) + 100
    others = tuple(n for n in ctx.nodes if n != stale)     # the stale learner never receives a record
    yield from normal_boundary(ctx, learners=(at_root,), deliver_to=others)
    for _ in range(3):
        for f in ctx.fragments:
            yield Offer(stale, f, expect=(WRONG_ROOT,))
            yield Offer(zero, f, base="head", expect=(ZERO_WEIGHT,))
            yield Offer(stranger, f, base="head", expect=(NOT_MEMBER,))
        yield from normal_boundary(ctx, learners=(at_root,), deliver_to=others)
    for f in ctx.fragments:
        yield Offer(at_root, f, expect=(ADMITTED,))
    yield Resolve(expect=(NOOP,), expect_reason=R_QUORUM)
    yield Deliver(nodes=others, mode="records")
    yield Eligible((stale,), eligible=False)
    yield Check()


def _sc_outlier_owner(ctx: RunContext):
    """(6) an owner at the CORRECT root whose contributions violate the fixed
    bounds (rms, max-abs, non-finite) is refused by the bound, never
    averaged; the aggregates equal a run without it."""
    outlier = ctx.owners[3]
    others = tuple(n for n in ctx.owners if n != outlier)
    bound = ctx.spec.bounds
    yield from normal_boundary(ctx, owners=others)
    for _ in range(3):
        for f in ctx.fragments:
            yield Offer(outlier, f, rms=bound.max_offer_rms * 5, expect=(RMS_BOUND,))
            yield Offer(outlier, f, rms=1.0, max_abs=bound.max_offer_abs * 5, expect=(ABS_BOUND,))
            yield Offer(outlier, f, finite=False, expect=(NONFINITE,))
        yield from normal_boundary(ctx, owners=others)


def _sc_checkpoint_pause(ctx: RunContext):
    """(7) a checkpoint pause: two boundaries with no offers resolve to NOOP
    records (reason pause); every node applies them (seq advances, digest
    does not) and training resumes on the same chain."""
    yield from normal_boundary(ctx)
    for _ in range(2):
        yield Resolve(expect=(NOOP,), reason=R_PAUSE)
    yield Deliver(nodes=ctx.nodes, mode="records")
    yield Check()
    yield from normal_boundary(ctx)


def _sc_backlog_burst(ctx: RunContext):
    """(8) one owner and one learner stop consuming for 15 boundaries; the
    backlog is applied strictly in order (owner) or as one composed payload
    (learner); digests equal at the end."""
    busy_owner, busy_learner = ctx.owners[5], ctx.learners[1]
    yield from normal_boundary(ctx)
    yield Partition((busy_owner, busy_learner))
    for _ in range(15):
        yield from normal_boundary(ctx)
    yield Heal((busy_owner, busy_learner))
    yield Deliver(nodes=(busy_owner,), mode="records")
    yield Deliver(nodes=(busy_learner,), mode="composed")
    yield Check()
    yield from normal_boundary(ctx)


def _sc_duplicate_reordered(ctx: RunContext):
    """(9) records delivered out of order are held (never applied early) and
    a re-delivered record is a no-op duplicate."""
    node = ctx.owners[2]
    yield from normal_boundary(ctx)
    yield Partition((node,))
    for _ in range(2):
        yield from normal_boundary(ctx)
    yield Heal((node,))
    yield Deliver(nodes=(node,), mode="reordered")
    yield Deliver(nodes=(node,), mode="duplicate", expect=(DUPLICATE,))
    yield Check()
    yield from normal_boundary(ctx)


def _sc_old_incarnation(ctx: RunContext):
    """(10) an owner rejoins with a new incarnation; an offer carrying the
    old incarnation is refused even at the head root; the new one is
    admitted after hydration."""
    node = ctx.owners[4]
    yield from normal_boundary(ctx)
    yield from normal_boundary(ctx)
    yield Rejoin(node, incarnation=2)
    yield Deliver(nodes=(node,), mode="composed")
    for f in ctx.fragments:
        yield Offer(node, f, incarnation=1, base="head", expect=(STALE_INCARNATION,))
    yield from normal_boundary(ctx)
    yield Check()


SCENARIOS: tuple[Scenario, ...] = (
    Scenario("relay_sigkill_each_persistence_point", _sc_relay_sigkill.__doc__, _sc_relay_sigkill),
    Scenario("relay_outage_10min_composed_catchup", _sc_relay_outage.__doc__, _sc_relay_outage),
    Scenario("partition_3_of_10_owners", _sc_partition_3_of_10.__doc__, _sc_partition_3_of_10),
    Scenario("stale_root_reoffer_every_round", _sc_stale_root_reoffer.__doc__, _sc_stale_root_reoffer,
             zero_effect_nodes=(9,)),
    Scenario("learner_offers_admitted_at_role_weight", _sc_learner_offers.__doc__, _sc_learner_offers,
             zero_effect_nodes=(11, 12, 113), weight_overrides=((12, 0.0),)),
    Scenario("outlier_norm_owner_at_correct_root", _sc_outlier_owner.__doc__, _sc_outlier_owner,
             zero_effect_nodes=(3,)),
    Scenario("checkpoint_pause_noops", _sc_checkpoint_pause.__doc__, _sc_checkpoint_pause),
    Scenario("backlog_burst_15_rounds", _sc_backlog_burst.__doc__, _sc_backlog_burst),
    Scenario("duplicate_and_reordered_delivery", _sc_duplicate_reordered.__doc__, _sc_duplicate_reordered),
    Scenario("old_incarnation_offer_after_rejoin", _sc_old_incarnation.__doc__, _sc_old_incarnation),
)


def scenario(name: str) -> Scenario:
    for s in SCENARIOS:
        if s.name == name:
            return s
    raise KeyError(name)


# ------------------------------------------------------------------ fakes --
# Minimal in-memory implementations of the interfaces. State per fragment is
# an integer vector keyed by node; a contribution is {node: unit}; the
# aggregate is the role-weighted sum (round(unit x weight), weights also
# recorded in the record's aggregation metadata); composition of deltas is
# elementwise addition, so ONE composed payload equals the in-order
# application of its records. Digests are blake of the canonical state
# bytes, exactly as the real fragment digest is blake of canonical
# post-state bytes.


def fake_state_digest(spec: FleetSpec, fragment_id: int, state: Mapping[str, int]) -> str:
    return blake(canonical_json({"run": spec.run_epoch, "fragment": int(fragment_id), "state": dict(state)}))


def _genesis_root(spec: FleetSpec) -> GlobalRoot:
    return GlobalRoot(
        run_epoch=spec.run_epoch, config_digest=spec.config_digest, roster_epoch=spec.roster_epoch,
        fragments=tuple((0, fake_state_digest(spec, f, {})) for f in range(spec.fragments)),
        planes=(), indexer_cid="",
    )


def _root_from_heads(spec: FleetSpec, heads: Sequence[tuple[int, str]]) -> GlobalRoot:
    return GlobalRoot(
        run_epoch=spec.run_epoch, config_digest=spec.config_digest, roster_epoch=spec.roster_epoch,
        fragments=tuple((int(s), str(d)) for s, d in heads), planes=(), indexer_cid="",
    )


def _add(state: Mapping[str, int], delta: Mapping[str, int]) -> dict[str, int]:
    out = dict(state)
    for k, v in delta.items():
        out[k] = out.get(k, 0) + int(v)
    return out


def _scale(payload: Mapping[str, int], weight: float) -> dict[str, int]:
    return {k: int(round(int(v) * float(weight))) for k, v in payload.items()}


def contribution_unit(node_id: int, fragment_id: int, seq: int) -> int:
    return 1 + int(blake(f"{node_id}:{fragment_id}:{seq}".encode())[:4], 16) % 997


class FakeTrunkChain:
    def __init__(self, spec: FleetSpec, durable: dict | None = None):
        self.spec = spec
        F = spec.fragments
        self._d = durable if durable is not None else {
            "records": {f: [] for f in range(F)}, "deltas": {}, "state": {f: {} for f in range(F)},
            "offers": {f: {} for f in range(F)}, "seen": set(),
            "roster": spec.roster(), "term": spec.term, "published": {},
        }
        self._alive = True
        self._armed: str | None = None

    # -- harness surface
    def persistence_points(self):
        return PERSISTENCE_POINTS

    def arm_crash(self, point: str) -> None:
        if point not in PERSISTENCE_POINTS:
            raise ValueError(point)
        self._armed = point

    def _hit(self, point: str) -> None:
        if self._armed == point:
            self._armed = None
            self._alive = False
            raise ChainCrashed(point)

    def _check(self) -> None:
        if not self._alive:
            raise ChainDown()

    # -- state
    def _records(self, f: int) -> list[ChainRecord]:
        return [ChainRecord.from_dict(d) for d in self._d["records"][f]]

    def head(self, f: int) -> tuple[int, str]:
        recs = self._d["records"][f]
        if recs:
            return int(recs[-1]["seq"]), str(recs[-1]["post_digest"])
        return 0, fake_state_digest(self.spec, f, {})

    def _digest_at(self, f: int, seq: int) -> str:
        if seq == 0:
            return fake_state_digest(self.spec, f, {})
        for d in self._d["records"][f]:
            if int(d["seq"]) == seq:
                return str(d["post_digest"])
        raise ValueError(f"f{f}: no record at seq {seq}")

    def current_root(self) -> GlobalRoot:
        return _root_from_heads(self.spec, [self.head(f) for f in range(self.spec.fragments)])

    def term(self) -> int:
        return int(self._d["term"])

    def roster(self) -> dict[int, Member]:
        return dict(self._d["roster"])

    def bounds(self) -> Bounds:
        return self.spec.bounds

    def set_incarnation(self, node_id: int, incarnation: int) -> None:
        self._check()
        m = self._d["roster"].get(node_id)
        if m is not None:
            self._d["roster"][node_id] = Member(incarnation=int(incarnation), weight=m.weight, owner=m.owner)

    # -- offers
    def submit_offer(self, offer: OfferBinding, payload_stats, payload) -> Admission:
        self._check()
        root = self.current_root()
        adm = admit_offer(
            offer, current_root=root, term=self.term(), roster=self._d["roster"],
            seen_offer_ids=self._d["seen"], bounds=self.spec.bounds, payload_stats=payload_stats,
        )
        self._hit(P_OFFER_ADMITTED)
        if adm.ok:
            self._d["offers"][offer.fragment_id][offer.offer_id] = {
                "binding": offer.to_dict(), "payload": dict(payload), "root": root.hash,
                "weight": float(adm.weight),
            }
            self._d["seen"].add(offer.offer_id)
        self._hit(P_OFFER_JOURNALED)
        return adm

    # -- rounds
    def resolve_boundary(self, *, reason: str = "") -> Sequence[ChainRecord]:
        self._check()
        root = self.current_root()
        built = []
        for f in range(self.spec.fragments):
            pending = [o for o in self._d["offers"][f].values() if o["root"] == root.hash]
            prev = self._records(f)
            prev_hash = prev[-1].hash if prev else GENESIS_PREV
            seq0, pre = self.head(f)
            contributors = tuple(sorted({int(o["binding"]["node_id"]) for o in pending}))
            roster = self._d["roster"]
            owner_contributors = [c for c in contributors if c in roster and roster[c].owner]
            common = dict(run_epoch=self.spec.run_epoch, fragment_id=f, seq=seq0 + 1, term=self.term(),
                          prev_hash=prev_hash, base_root_hash=root.hash, pre_digest=pre)
            if reason in (R_PAUSE, R_HALT):
                rec, delta = ChainRecord(kind=NOOP, post_digest=pre, reason=reason, **common), None
            elif not pending:
                rec, delta = ChainRecord(kind=NOOP, post_digest=pre, reason=R_ABANDONED, **common), None
            elif len(owner_contributors) < self.spec.bounds.min_quorum_owners:
                # learners never satisfy quorum: their admitted offers lapse with the boundary
                rec, delta = ChainRecord(kind=NOOP, post_digest=pre, reason=R_QUORUM, **common), None
            else:
                delta: dict[str, int] = {}
                weights: dict[str, float] = {}
                for o in pending:
                    delta = _add(delta, _scale(o["payload"], o["weight"]))
                    weights[str(int(o["binding"]["node_id"]))] = float(o["weight"])
                delta_bytes = canonical_json(delta)
                post_state = _add(self._d["state"][f], delta)
                rec = ChainRecord(
                    kind=UPDATE, post_digest=fake_state_digest(self.spec, f, post_state),
                    delta_cid="b2:" + blake(delta_bytes), delta_digest=blake(delta_bytes),
                    contributors=contributors,
                    offer_ids=tuple(sorted(o["binding"]["offer_id"] for o in pending)),
                    aggregation={"codec": "fake-weighted-sum", "weights": weights,
                                 "bounds_id": self.spec.bounds.bounds_id},
                    **common,
                )
            built.append((rec, delta))
        # durable append: the whole boundary at once
        for f, (rec, delta) in enumerate(built):
            self._d["records"][f].append(rec.to_dict())
            if delta is not None:
                self._d["deltas"][rec.delta_cid] = dict(delta)
                self._d["state"][f] = _add(self._d["state"][f], delta)
            self._d["offers"][f] = {}
        self._hit(P_RECORD_APPENDED)
        self._d["published"] = {f: rec.seq for f, (rec, _) in enumerate(built)}
        self._hit(P_RECORD_PUBLISHED)
        return tuple(rec for rec, _ in built)

    def records(self, f: int, *, from_seq: int = 1) -> Sequence[ChainRecord]:
        self._check()
        return [r for r in self._records(f) if r.seq >= from_seq]

    def fetch_delta(self, delta_cid: str):
        self._check()
        return dict(self._d["deltas"][delta_cid])

    def composed_delta(self, f: int, *, from_seq: int) -> ComposedPayload:
        self._check()
        recs = tuple(self.records(f, from_seq=from_seq + 1))
        head_seq, head_dig = self.head(f)
        if from_seq > head_seq:
            raise ValueError(f"f{f}: from_seq {from_seq} beyond head {head_seq}")
        delta: dict[str, int] = {}
        for r in recs:
            if r.kind == UPDATE:
                delta = _add(delta, self._d["deltas"][r.delta_cid])
        return ComposedPayload(
            fragment_id=f, from_seq=from_seq, to_seq=head_seq,
            from_digest=self._digest_at(f, from_seq), to_digest=head_dig, records=recs, payload=delta,
        )


class FakeTrunkClient:
    def __init__(self, spec: FleetSpec, node_id: int, incarnation: int):
        self.spec = spec
        self.node_id = int(node_id)
        self.incarnation = int(incarnation)
        F = spec.fragments
        self._state = {f: {} for f in range(F)}
        self._head = {f: (0, fake_state_digest(spec, f, {})) for f in range(F)}
        self._last_hash = {f: GENESIS_PREV for f in range(F)}
        self._log = {f: [] for f in range(F)}

    def local_root(self) -> GlobalRoot:
        return _root_from_heads(self.spec, [self._head[f] for f in range(self.spec.fragments)])

    def local_head(self, f: int) -> tuple[int, str]:
        return self._head[f]

    def apply_log(self, f: int):
        return tuple(self._log[f])

    def make_offer(self, f: int, *, offer_id: str, capture_step: int, rms: float = 1.0,
                   max_abs: float | None = None, finite: bool = True,
                   base_root_hash: str | None = None, incarnation: int | None = None) -> OfferMessage:
        unit = contribution_unit(self.node_id, f, self._head[f][0] + 1)
        payload = {str(self.node_id): unit}
        raw = canonical_json(payload)
        binding = OfferBinding(
            run_epoch=self.spec.run_epoch, term=self.spec.term, fragment_id=f,
            base_root_hash=base_root_hash or self.local_root().hash, roster_epoch=self.spec.roster_epoch,
            node_id=self.node_id, incarnation=self.incarnation if incarnation is None else int(incarnation),
            offer_id=offer_id, capture_step=int(capture_step), payload_digest=blake(raw), payload_bytes=len(raw),
        )
        stats = {"rms": float(rms), "max_abs": float(rms if max_abs is None else max_abs), "finite": bool(finite)}
        return OfferMessage(binding, stats, payload)

    def _verify_records(self, f: int, records: Sequence[ChainRecord]) -> bool:
        seq, dig = self._head[f]
        prev_hash = self._last_hash[f]
        for r in records:
            if r.fragment_id != f or r.run_epoch != self.spec.run_epoch:
                return False
            if r.seq != seq + 1 or r.prev_hash != prev_hash or r.pre_digest != dig:
                return False
            seq, dig, prev_hash = r.seq, r.post_digest, r.hash
        return True

    def apply_record(self, record: ChainRecord, payload) -> str:
        f = record.fragment_id
        seq, dig = self._head[f]
        if record.seq <= seq:
            return DUPLICATE
        if record.seq != seq + 1:
            return OUT_OF_ORDER
        if not self._verify_records(f, [record]):
            return REFUSED
        if record.kind == UPDATE:
            if payload is None:
                return REFUSED
            raw = canonical_json(payload)
            if blake(raw) != record.delta_digest or "b2:" + blake(raw) != record.delta_cid:
                return REFUSED
            new_state = _add(self._state[f], payload)
        else:
            new_state = dict(self._state[f])
        new_digest = fake_state_digest(self.spec, f, new_state)
        if new_digest != record.post_digest:
            return REFUSED
        # atomic: state, cursor, predecessor, journal
        self._state[f] = new_state
        self._head[f] = (record.seq, new_digest)
        self._last_hash[f] = record.hash
        self._log[f].append(AppliedEntry(seq, record.seq, new_digest, "record"))
        return APPLIED

    def apply_composed(self, composed: ComposedPayload) -> str:
        f = composed.fragment_id
        seq, dig = self._head[f]
        if composed.to_seq <= seq:
            return DUPLICATE
        if composed.from_seq != seq:
            return OUT_OF_ORDER
        if composed.from_digest != dig or not composed.records:
            return REFUSED
        if not self._verify_records(f, composed.records):
            return REFUSED
        if composed.records[-1].seq != composed.to_seq or composed.records[-1].post_digest != composed.to_digest:
            return REFUSED
        new_state = _add(self._state[f], composed.payload)
        new_digest = fake_state_digest(self.spec, f, new_state)
        if new_digest != composed.to_digest:
            return REFUSED
        self._state[f] = new_state
        self._head[f] = (composed.to_seq, new_digest)
        self._last_hash[f] = composed.records[-1].hash
        self._log[f].append(AppliedEntry(seq, composed.to_seq, new_digest, "composed"))
        return APPLIED


class FakeChainFactory:
    def create(self, spec: FleetSpec) -> FakeTrunkChain:
        return FakeTrunkChain(spec)

    def restart(self, chain: FakeTrunkChain) -> FakeTrunkChain:
        return FakeTrunkChain(chain.spec, durable=chain._d)


class FakeClientFactory:
    def create(self, spec: FleetSpec, node_id: int, incarnation: int) -> FakeTrunkClient:
        return FakeTrunkClient(spec, node_id, incarnation)

    def rejoin(self, client: FakeTrunkClient, incarnation: int) -> FakeTrunkClient:
        return FakeTrunkClient(client.spec, client.node_id, incarnation)


def run_all(chain_factory: ChainFactory | None = None, client_factory: ClientFactory | None = None,
            *, log=None) -> list[ScenarioResult]:
    chain_factory = chain_factory or FakeChainFactory()
    client_factory = client_factory or FakeClientFactory()
    return [run_scenario(s, chain_factory, client_factory, log=log) for s in SCENARIOS]


if __name__ == "__main__":
    results = run_all(log=print)
    print(format_results(results))
    raise SystemExit(0 if all(r.ok for r in results) else 1)
