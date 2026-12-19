"""Expert Version Log simulation gate (EXPERT_VERSION_LOG.md C4).

Contract under test -- the spec's relay-side surface, independent of the
transport:

    log.append(frame, composer_id=...)  -> entry | None   (owner publish)
    log.plan(have=[(wire_key, version, checksum)], want_all=False)
                                        -> [ServeItem]     (consumer sync)
    log.root()                          -> str             (replica-bank digest)
    log.tail(wire_key)                  -> (version, checksum)

and the invariants every implementation must hold:

  1. CONVERGENCE: after any pattern of lag/loss, ONE plan()+apply round
     brings a consumer to the owners' latest (version, checksum) for every
     key the relay knows -- regardless of how far behind it fell.
  2. NEVER OLD: a consumer is never served a version at or below what it
     holds, and never an intermediate version (each ServeItem's
     new_version == the relay tail for that key).
  3. SHORTEST PATH: a consumer whose (version, checksum) the relay can
     reconstruct gets ONE consolidated patch (kind "patch",
     base_version == have.version); otherwise ONE absolute
     (kind "keyframe"). Never a chain of patches.
  4. ROOT CONVERGENCE: relays that received the same publications (in any
     order) report the same root(); a relay that missed some converges
     after pulling the difference from a peer through the same plan()
     surface (anti-entropy).
  5. VERIFIED: every served item applies to the consumer's copy and lands
     on the owner's checksum (the consumer verifies, the sim asserts).

The default fixture is an in-process reference implementation over a toy
"ternary" state (small int8 arrays; patches are position/value lists whose
composition is exactly what a relay computing diff(have, latest) yields).
Set MESH_TEST_REAL_EVL=1 to run the SAME tests against the real
`mesh.runtime.backbone.expert_log.ExpertVersionLog` once the relay
implementer lands it (the `evl_backend` fixture adapts the frame format
through the `EvlAdapter` protocol below; the real backend is skipped when
the module is absent so this file never blocks the suite).
"""

from __future__ import annotations

import hashlib
import json
import os
import random
from dataclasses import dataclass, field

import pytest

# ---------------------------------------------------------------------------
# Toy state + frame codec (what the reference log and the sim owners share)
# ---------------------------------------------------------------------------

N_TRITS = 64


def _checksum(codes: list[int]) -> str:
    return hashlib.blake2b(bytes((c + 1) for c in codes), digest_size=8).hexdigest()


def _diff(old: list[int], new: list[int]) -> list[tuple[int, int]]:
    return [(i, new[i]) for i in range(len(old)) if old[i] != new[i]]


def _apply(codes: list[int], flips: list[tuple[int, int]]) -> list[int]:
    out = list(codes)
    for i, v in flips:
        out[i] = v
    return out


def make_frame(
    *, wire_key: str, kind: str, base_version: int, new_version: int,
    base_checksum: str, new_checksum: str, body, writer_term: int = 1,
) -> bytes:
    """A toy MEXP1-like frame: JSON manifest + JSON body. ``body`` is the
    flip list for a patch or the full code list for a keyframe."""
    return json.dumps(
        {
            "manifest": {
                "wire_key": wire_key, "kind": kind,
                "base_version": base_version, "new_version": new_version,
                "base_checksum": base_checksum, "new_checksum": new_checksum,
                "writer_term": writer_term,
            },
            "body": body,
        },
        sort_keys=True,
    ).encode()


def parse_frame(frame: bytes) -> tuple[dict, object]:
    doc = json.loads(frame.decode())
    return doc["manifest"], doc["body"]


@dataclass
class ServeItem:
    wire_key: str
    kind: str
    base_version: int
    new_version: int
    new_checksum: str
    payload: bytes


# ---------------------------------------------------------------------------
# Reference relay log (the contract, executable)
# ---------------------------------------------------------------------------


@dataclass
class _KeyState:
    codes: list[int] | None = None          # verified replica at `version`
    version: int = -1
    checksum: str = ""
    term: int = 0
    # retained absolutes for consolidation: version -> codes (bounded)
    snapshots: dict = field(default_factory=dict)
    # pending patches that arrived before their base (gap)
    gap: list = field(default_factory=list)


class ReferenceExpertLog:
    """In-process reference implementation of the EVL contract."""

    RETAIN = 8

    def __init__(self, run_id: str = "sim"):
        self.run_id = run_id
        self.keys: dict[str, _KeyState] = {}
        self.entries: list[dict] = []
        self.metrics = {"appended": 0, "gap_held": 0, "refused_term": 0,
                        "served_patch": 0, "served_absolute": 0}

    # -- ingest ------------------------------------------------------------
    def append(self, frame: bytes, *, composer_id: int = 0):
        manifest, body = parse_frame(frame)
        key = manifest["wire_key"]
        st = self.keys.setdefault(key, _KeyState())
        if manifest["writer_term"] < st.term:
            self.metrics["refused_term"] += 1
            return None
        if manifest["kind"] == "keyframe":
            codes = list(body)
            assert _checksum(codes) == manifest["new_checksum"]
            if manifest["new_version"] <= st.version:
                return None  # stale/duplicate root
            self._install(st, codes, manifest)
        else:
            if st.codes is None or manifest["base_version"] != st.version:
                # Out of order or base missing: hold, never apply blindly.
                st.gap.append((manifest, body))
                self.metrics["gap_held"] += 1
                return None
            assert manifest["base_checksum"] == st.checksum
            codes = _apply(st.codes, [tuple(x) for x in body])
            assert _checksum(codes) == manifest["new_checksum"]
            self._install(st, codes, manifest)
        self.metrics["appended"] += 1
        entry = {"wire_key": key, "kind": manifest["kind"],
                 "new_version": manifest["new_version"]}
        self.entries.append(entry)
        self._drain_gap(st)
        return entry

    def _install(self, st: _KeyState, codes, manifest):
        st.codes = codes
        st.version = manifest["new_version"]
        st.checksum = manifest["new_checksum"]
        st.term = manifest["writer_term"]
        st.snapshots[st.version] = list(codes)
        while len(st.snapshots) > self.RETAIN:
            del st.snapshots[min(st.snapshots)]

    def _drain_gap(self, st: _KeyState):
        progressed = True
        while progressed and st.gap:
            progressed = False
            for pending in list(st.gap):
                manifest, body = pending
                if manifest["base_version"] == st.version:
                    st.gap.remove(pending)
                    codes = _apply(st.codes, [tuple(x) for x in body])
                    assert _checksum(codes) == manifest["new_checksum"]
                    self._install(st, codes, manifest)
                    self.metrics["appended"] += 1
                    progressed = True
                elif manifest["new_version"] <= st.version:
                    st.gap.remove(pending)  # dominated

    # -- serve -------------------------------------------------------------
    def tail(self, wire_key: str):
        st = self.keys.get(wire_key)
        if st is None or st.codes is None:
            return None
        return st.version, st.checksum

    def root(self) -> str:
        h = hashlib.blake2b(digest_size=16)
        for key in sorted(self.keys):
            st = self.keys[key]
            if st.codes is None:
                continue
            h.update(f"{key}:{st.version}:{st.checksum};".encode())
        return h.hexdigest()

    def plan(self, have, want_all: bool = False) -> list[ServeItem]:
        held = {k: (v, c) for k, v, c in have}
        items = []
        for key in sorted(self.keys):
            st = self.keys[key]
            if st.codes is None:
                continue
            hv = held.get(key)
            if hv is not None and not want_all:
                v, c = hv
                if v == st.version and c == st.checksum:
                    continue  # unchanged
                if v > st.version:
                    continue  # consumer ahead of this relay: never serve old
                base = st.snapshots.get(v)
                if base is not None and _checksum(base) == c:
                    flips = _diff(base, st.codes)
                    self.metrics["served_patch"] += 1
                    items.append(ServeItem(
                        key, "patch", v, st.version, st.checksum,
                        make_frame(wire_key=key, kind="patch", base_version=v,
                                   new_version=st.version, base_checksum=c,
                                   new_checksum=st.checksum, body=flips,
                                   writer_term=st.term),
                    ))
                    continue
            self.metrics["served_absolute"] += 1
            items.append(ServeItem(
                key, "keyframe", -1, st.version, st.checksum,
                make_frame(wire_key=key, kind="keyframe", base_version=-1,
                           new_version=st.version, base_checksum="",
                           new_checksum=st.checksum, body=st.codes,
                           writer_term=st.term),
            ))
        return items


# ---------------------------------------------------------------------------
# Consumer (the trainer side of the contract) and owners
# ---------------------------------------------------------------------------


class SimConsumer:
    def __init__(self, name: str):
        self.name = name
        self.codes: dict[str, list[int]] = {}
        self.version: dict[str, int] = {}
        self.checksum: dict[str, str] = {}
        self.served_versions: list[tuple[str, int, int]] = []  # key, from, to

    def have(self):
        return [(k, self.version[k], self.checksum[k]) for k in sorted(self.codes)]

    def install(self, item: ServeItem):
        manifest, body = parse_frame(item.payload)
        key = manifest["wire_key"]
        held = self.version.get(key, -1)
        # invariant 2: never old, never intermediate
        assert manifest["new_version"] > held, (self.name, key, held, manifest)
        if manifest["kind"] == "patch":
            assert manifest["base_version"] == held
            assert manifest["base_checksum"] == self.checksum[key]
            codes = _apply(self.codes[key], [tuple(x) for x in body])
        else:
            codes = list(body)
        # invariant 5: verified on install
        assert _checksum(codes) == manifest["new_checksum"], (self.name, key)
        self.served_versions.append((key, held, manifest["new_version"]))
        self.codes[key] = codes
        self.version[key] = manifest["new_version"]
        self.checksum[key] = manifest["new_checksum"]

    def sync(self, log) -> int:
        items = log.plan(self.have())
        for item in items:
            self.install(item)
        return len(items)


class SimOwner:
    """Owns some keys; each fold flips a few trits and publishes a patch,
    every `keyframe_every` folds a keyframe."""

    def __init__(self, keys, rng: random.Random, keyframe_every: int = 6):
        self.keys = list(keys)
        self.rng = rng
        self.keyframe_every = keyframe_every
        self.codes = {k: [rng.choice((-1, 0, 1)) for _ in range(N_TRITS)] for k in keys}
        self.version = {k: 0 for k in keys}
        self.folds = {k: 0 for k in keys}

    def genesis_frames(self):
        return [
            make_frame(wire_key=k, kind="keyframe", base_version=-1, new_version=0,
                       base_checksum="", new_checksum=_checksum(self.codes[k]),
                       body=self.codes[k])
            for k in self.keys
        ]

    def fold(self, key) -> bytes:
        old = self.codes[key]
        new = list(old)
        for _ in range(self.rng.randint(1, 6)):
            i = self.rng.randrange(N_TRITS)
            new[i] = self.rng.choice([v for v in (-1, 0, 1) if v != new[i]])
        self.folds[key] += 1
        base_v = self.version[key]
        self.version[key] = base_v + 1
        self.codes[key] = new
        if self.folds[key] % self.keyframe_every == 0:
            return make_frame(wire_key=key, kind="keyframe", base_version=-1,
                              new_version=self.version[key], base_checksum="",
                              new_checksum=_checksum(new), body=new)
        return make_frame(wire_key=key, kind="patch", base_version=base_v,
                          new_version=self.version[key],
                          base_checksum=_checksum(old),
                          new_checksum=_checksum(new), body=_diff(old, new))

    def latest(self):
        return {k: (self.version[k], _checksum(self.codes[k])) for k in self.keys}


# ---------------------------------------------------------------------------
# Backend fixture: reference by default; the real relay module when asked.
# ---------------------------------------------------------------------------


class EvlAdapter:
    """Adapts a backend to the contract used by the sim. The reference log
    speaks the toy frame format directly; a real `ExpertVersionLog` would
    need its frames re-encoded as MEXP1 -- that adapter belongs to the relay
    implementer (`mesh.runtime.backbone.expert_log.SimAdapter`, if provided)."""

    def __init__(self, backend):
        self.backend = backend

    def append(self, frame, *, composer_id=0):
        return self.backend.append(frame, composer_id=composer_id)

    def plan(self, have, want_all=False):
        return self.backend.plan(have, want_all=want_all)

    def root(self):
        return self.backend.root()

    def tail(self, key):
        return self.backend.tail(key)


@pytest.fixture
def make_log():
    if os.environ.get("MESH_TEST_REAL_EVL", "0") == "1":
        try:
            from mesh.runtime.backbone import expert_log as real
        except ImportError:  # pragma: no cover - relay module not landed yet
            pytest.skip("mesh.runtime.backbone.expert_log not available")
        adapter = getattr(real, "SimAdapter", None)
        if adapter is None:
            pytest.skip("expert_log.SimAdapter (toy-frame adapter) not provided")

        def _make(run_id="sim"):
            return EvlAdapter(adapter(run_id))

        return _make
    return lambda run_id="sim": EvlAdapter(ReferenceExpertLog(run_id))


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def _seed_world(make_log, n_relays=4, n_owners=3, keys_per_owner=6, seed=7):
    rng = random.Random(seed)
    owners = [
        SimOwner([f"moe{o}.expert{i}" for i in range(keys_per_owner)], rng)
        for o in range(n_owners)
    ]
    relays = [make_log(f"sim-r{i}") for i in range(n_relays)]
    for owner in owners:
        for frame in owner.genesis_frames():
            for relay in relays:
                relay.append(frame)
    return rng, owners, relays


def _publish_everywhere(frame, relays, drop_for=()):
    for i, relay in enumerate(relays):
        if i in drop_for:
            continue
        relay.append(frame)


def test_convergence_after_arbitrary_lag(make_log):
    """Invariant 1+3: a consumer that slept through many folds converges in
    ONE sync, via one item per changed key (a consolidated patch when its
    version is retained, an absolute otherwise)."""
    rng, owners, relays = _seed_world(make_log, n_relays=1)
    relay = relays[0]
    fast = SimConsumer("fast")
    slow = SimConsumer("slow")
    for c in (fast, slow):
        c.sync(relay)
    for round_no in range(40):
        for owner in owners:
            key = rng.choice(owner.keys)
            _publish_everywhere(owner.fold(key), relays)
        fast.sync(relay)  # keeps up every round
    # slow syncs ONCE after 40 rounds of folds (only THIS sync's items are
    # checked for intermediates; the genesis sync above served version 0).
    slow.served_versions.clear()
    served = slow.sync(relay)
    latest = {}
    for owner in owners:
        latest.update(owner.latest())
    for consumer in (fast, slow):
        for key, (v, c) in latest.items():
            assert consumer.version[key] == v, (consumer.name, key)
            assert consumer.checksum[key] == c
    changed = sum(1 for key, (v, _c) in latest.items() if v > 0)
    assert served == changed, "one item per changed key, never a chain"
    # invariant 2: nothing intermediate was ever served to slow
    for key, frm, to in slow.served_versions:
        assert to == latest[key][0], (key, frm, to)


def test_consolidated_patch_when_version_retained_else_absolute(make_log):
    rng, owners, relays = _seed_world(make_log, n_relays=1, n_owners=1, keys_per_owner=1)
    relay = relays[0]
    owner = owners[0]
    key = owner.keys[0]
    consumer = SimConsumer("c")
    consumer.sync(relay)
    for _ in range(3):
        _publish_everywhere(owner.fold(key), relays)
    items = relay.plan(consumer.have())
    assert len(items) == 1 and items[0].kind == "patch"
    assert items[0].base_version == 0 and items[0].new_version == 3
    # Fall so far behind that version 0 leaves the retention window.
    for _ in range(ReferenceExpertLog.RETAIN + 5):
        _publish_everywhere(owner.fold(key), relays)
    items = relay.plan(consumer.have())
    assert len(items) == 1 and items[0].kind == "keyframe"
    assert items[0].new_version == owner.version[key]
    consumer.install(items[0])
    assert consumer.checksum[key] == owner.latest()[key][1]


def test_wrong_checksum_at_held_version_gets_an_absolute(make_log):
    """A consumer whose local copy diverged (same version number, different
    bytes) must get the absolute, never a patch built for someone else's
    base."""
    rng, owners, relays = _seed_world(make_log, n_relays=1, n_owners=1, keys_per_owner=1)
    relay = relays[0]
    owner = owners[0]
    key = owner.keys[0]
    consumer = SimConsumer("c")
    consumer.sync(relay)
    consumer.codes[key][0] = 1 if consumer.codes[key][0] != 1 else -1  # corrupt
    consumer.checksum[key] = _checksum(consumer.codes[key])
    _publish_everywhere(owner.fold(key), relays)
    items = relay.plan(consumer.have())
    assert [i.kind for i in items] == ["keyframe"]
    consumer.install(items[0])
    assert consumer.checksum[key] == owner.latest()[key][1]


def test_never_served_old_or_intermediate(make_log):
    rng, owners, relays = _seed_world(make_log, n_relays=1)
    relay = relays[0]
    consumers = [SimConsumer(f"c{i}") for i in range(5)]
    for c in consumers:
        c.sync(relay)
    for round_no in range(60):
        for owner in owners:
            _publish_everywhere(owner.fold(rng.choice(owner.keys)), relays)
        for c in consumers:
            if rng.random() < 0.3:   # each consumer syncs ~30% of rounds
                c.sync(relay)
    # a consumer ahead of a lagging relay copy is never served backwards
    lagging = make_log("lagging")
    for owner in owners:
        for frame in owner.genesis_frames():
            lagging.append(frame)
    for c in consumers:
        assert lagging.plan(c.have()) == [] or all(
            item.new_version > c.version[item.wire_key]
            for item in lagging.plan(c.have())
        )
    for c in consumers:
        for key, frm, to in c.served_versions:
            assert to > frm


def test_out_of_order_and_lossy_replication_converges_roots(make_log):
    """Invariant 4: relays receiving the same publications in different
    orders (and one relay dropping some) converge through anti-entropy."""
    rng, owners, relays = _seed_world(make_log, n_relays=4)
    frames = []
    for round_no in range(30):
        for owner in owners:
            frames.append(owner.fold(rng.choice(owner.keys)))
    # relay 0: in order; relay 1: shuffled; relay 2: reversed (gaps held);
    # relay 3: lossy (drops 40%).
    for f in frames:
        relays[0].append(f)
    shuffled = list(frames)
    rng.shuffle(shuffled)
    for f in shuffled:
        relays[1].append(f)
    for f in reversed(frames):
        relays[2].append(f)
    for f in frames:
        if rng.random() > 0.4:
            relays[3].append(f)
    assert relays[0].root() == relays[1].root() == relays[2].root()
    assert relays[3].root() != relays[0].root()
    # anti-entropy: the lossy relay pulls the difference like a consumer.
    have = [(k, *relays[3].tail(k)) for k in sorted(
        set(k for o in owners for k in o.keys)) if relays[3].tail(k)]
    for item in relays[0].plan(have):
        relays[3].append(item.payload)
    assert relays[3].root() == relays[0].root()
    latest = {}
    for owner in owners:
        latest.update(owner.latest())
    for relay in relays:
        for key, (v, c) in latest.items():
            assert relay.tail(key) == (v, c), (key, relay.tail(key), v, c)


def test_stale_writer_term_is_refused(make_log):
    rng, owners, relays = _seed_world(make_log, n_relays=1, n_owners=1, keys_per_owner=1)
    relay = relays[0]
    owner = owners[0]
    key = owner.keys[0]
    good = owner.fold(key)
    relay.append(good)
    m, body = parse_frame(good)
    zombie = make_frame(wire_key=key, kind="keyframe", base_version=-1,
                        new_version=m["new_version"] + 5, base_checksum="",
                        new_checksum=_checksum(body and owner.codes[key]),
                        body=owner.codes[key], writer_term=0)
    assert relay.append(zombie) is None
    assert relay.tail(key) == owner.latest()[key]
