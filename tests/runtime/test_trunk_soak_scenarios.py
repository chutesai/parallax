"""The M0 trunk soak harness is testable today: every scenario passes on the
in-memory fakes, and the harness DETECTS each class of violation the
scenarios exist to catch (stale accept, skip, lost record on restart,
silent digest divergence, non-owner accept), so a green run against the
real TrunkChain/TrunkClient (tracks A/B) will mean something.

    uv run pytest -q tests/runtime/test_trunk_soak_scenarios.py
"""

from __future__ import annotations

import pytest

from mesh.runtime.canonical_root import Admission, ChainRecord, GENESIS_PREV, UPDATE, verify_chain
from tests.runtime import trunk_soak_scenarios as soak
from tests.runtime.trunk_soak_scenarios import (
    ADMITTED, APPLIED, DUPLICATE, FakeChainFactory, FakeClientFactory, FakeTrunkChain,
    FakeTrunkClient, NOT_MEMBER, OUT_OF_ORDER, P_OFFER_ADMITTED, P_OFFER_JOURNALED, P_RECORD_APPENDED,
    P_RECORD_PUBLISHED, PERSISTENCE_POINTS, REFUSED, SCENARIOS, WRONG_ROOT, ZERO_WEIGHT, ChainCrashed,
    ChainDown, Check, Deliver, Offer, Resolve, Scenario, format_results, run_scenario, scenario,
)


@pytest.mark.parametrize("sc", SCENARIOS, ids=[s.name for s in SCENARIOS])
def test_every_m0_scenario_passes_on_the_fakes(sc):
    lines = []
    result = run_scenario(sc, FakeChainFactory(), FakeClientFactory(), log=lines.append)
    assert result.ok, "\n".join(result.failures + lines)
    assert result.boundaries >= 2
    assert result.heads and all(seq == result.boundaries for seq, _ in result.heads)
    assert result.admissions.get(ADMITTED, 0) > 0


def test_scenario_catalogue_matches_the_contract_gate():
    names = [s.name for s in SCENARIOS]
    assert len(names) == 10 and len(set(names)) == 10
    for key in ("sigkill", "outage", "partition", "stale_root", "learner", "outlier", "pause",
                "backlog", "duplicate", "incarnation"):
        assert any(key in n for n in names), key
    learner_sc = scenario("learner_offers_admitted_at_role_weight")
    assert learner_sc.spec().weight_of(12) == 0.0 and learner_sc.spec().weight_of(10) == 1.0
    assert learner_sc.spec().roster()[12].weight == 0.0 and learner_sc.spec().roster()[0].owner
    assert scenario("checkpoint_pause_noops").description
    with pytest.raises(KeyError):
        scenario("nope")
    assert PERSISTENCE_POINTS == (P_OFFER_ADMITTED, P_OFFER_JOURNALED, P_RECORD_APPENDED, P_RECORD_PUBLISHED)


def test_summary_table():
    results = [run_scenario(s, FakeChainFactory(), FakeClientFactory()) for s in SCENARIOS[:2]]
    text = format_results(results)
    assert "2/2 scenarios pass" in text and "PASS" in text


# ------------------------------------------------- the fakes are honest --


def test_fake_chain_and_client_agree_on_definitions():
    spec = SCENARIOS[0].spec()
    chain, client = FakeTrunkChain(spec), FakeTrunkClient(spec, 0, 1)
    assert chain.current_root().hash == client.local_root().hash   # byte-identical genesis
    msg = client.make_offer(0, offer_id="o1", capture_step=24)
    assert chain.submit_offer(msg.binding, msg.stats, msg.payload) == Admission(True, ADMITTED, 1.0)
    assert chain.submit_offer(msg.binding, msg.stats, msg.payload).reason == DUPLICATE
    for n in range(1, 5):
        m = FakeTrunkClient(spec, n, 1).make_offer(0, offer_id=f"p{n}", capture_step=24)
        assert chain.submit_offer(m.binding, m.stats, m.payload).ok
    recs = chain.resolve_boundary()
    assert [r.kind for r in recs] == [UPDATE, "NOOP"] and recs[1].reason == "abandoned"
    assert recs[0].contributors == (0, 1, 2, 3, 4)
    verify_chain(chain.records(0))
    assert client.apply_record(recs[0], chain.fetch_delta(recs[0].delta_cid)) == APPLIED
    assert client.apply_record(recs[1], None) == APPLIED
    assert client.local_root().hash == chain.current_root().hash
    # a stale offer after the round is refused for its root, not averaged (owner or learner)
    stale = FakeTrunkClient(spec, 6, 1).make_offer(0, offer_id="s", capture_step=48)
    assert chain.submit_offer(stale.binding, stale.stats, stale.payload).reason == WRONG_ROOT
    stale_learner = FakeTrunkClient(spec, 11, 1).make_offer(0, offer_id="sl", capture_step=48)
    assert chain.submit_offer(stale_learner.binding, stale_learner.stats, stale_learner.payload).reason == WRONG_ROOT
    # a learner at the head root is a member: admitted at its role weight
    learner = FakeTrunkClient(spec, 10, 1)
    learner.apply_record(recs[0], chain.fetch_delta(recs[0].delta_cid))
    learner.apply_record(recs[1], None)
    m = learner.make_offer(0, offer_id="l", capture_step=48)
    assert chain.submit_offer(m.binding, m.stats, m.payload) == Admission(True, ADMITTED, 1.0)
    # a node outside the roster is not a member; the roster is the chain's, not the offer's claim
    stranger = FakeTrunkClient(spec, 99, 1).make_offer(0, offer_id="x", capture_step=48, base_root_hash=chain.current_root().hash)
    assert chain.submit_offer(stranger.binding, stranger.stats, stranger.payload).reason == NOT_MEMBER
    # owners only count for quorum: the learner's admitted offer alone -> NOOP quorum
    recs2 = chain.resolve_boundary()
    assert recs2[0].kind == "NOOP" and recs2[0].reason == "quorum"
    # composed catch-up from genesis equals the in-order application
    fresh = FakeTrunkClient(spec, 7, 1)
    comp = chain.composed_delta(0, from_seq=0)
    assert (comp.from_seq, comp.to_seq) == (0, 2) and fresh.apply_composed(comp) == APPLIED
    assert client.apply_record(recs2[0], None) == APPLIED
    assert fresh.local_head(0) == client.local_head(0)
    assert fresh.apply_composed(comp) == DUPLICATE
    # a learner at weight 0 is refused before the root is even looked at
    zero_spec = Scenario("z", "d", lambda ctx: iter(()), weight_overrides=((10, 0.0),)).spec()
    zchain = FakeTrunkChain(zero_spec)
    z = FakeTrunkClient(zero_spec, 10, 1).make_offer(0, offer_id="z", capture_step=24)
    assert zchain.submit_offer(z.binding, z.stats, z.payload).reason == ZERO_WEIGHT


def test_fake_client_refuses_everything_but_local_seq_plus_one():
    spec = SCENARIOS[0].spec()
    chain = FakeTrunkChain(spec)
    client = FakeTrunkClient(spec, 0, 1)
    for b in range(3):
        for n in range(6):
            c = FakeTrunkClient(spec, n, 1)
            for r in chain.records(0):
                c.apply_record(r, chain.fetch_delta(r.delta_cid) if r.kind == UPDATE else None)
            for r in chain.records(1):
                c.apply_record(r, chain.fetch_delta(r.delta_cid) if r.kind == UPDATE else None)
            m = c.make_offer(0, offer_id=f"b{b}n{n}", capture_step=24)
            assert chain.submit_offer(m.binding, m.stats, m.payload).ok
        chain.resolve_boundary()
    recs = chain.records(0)
    payload = lambda r: chain.fetch_delta(r.delta_cid) if r.kind == UPDATE else None  # noqa: E731
    assert client.apply_record(recs[1], payload(recs[1])) == OUT_OF_ORDER
    assert client.local_head(0) == (0, recs[0].pre_digest)
    tampered = ChainRecord.from_dict({**recs[0].to_dict(), "post_digest": "f" * 32})
    assert client.apply_record(tampered, payload(recs[0])) == REFUSED
    assert client.apply_record(recs[0], {"0": 1}) == REFUSED           # wrong delta bytes
    assert client.apply_record(recs[0], payload(recs[0])) == APPLIED
    assert client.apply_record(recs[0], payload(recs[0])) == DUPLICATE
    forged = ChainRecord.from_dict({**recs[1].to_dict(), "prev_hash": GENESIS_PREV})
    assert client.apply_record(forged, payload(recs[1])) == REFUSED    # predecessor mismatch
    assert client.apply_record(recs[1], payload(recs[1])) == APPLIED
    assert client.apply_record(recs[2], payload(recs[2])) == APPLIED
    assert [(e.from_seq, e.to_seq) for e in client.apply_log(0)] == [(0, 1), (1, 2), (2, 3)]


def test_fake_chain_crash_points_and_restart():
    spec = SCENARIOS[0].spec()
    chain = FakeTrunkChain(spec)
    m = FakeTrunkClient(spec, 0, 1).make_offer(0, offer_id="a", capture_step=24)
    chain.arm_crash(P_OFFER_ADMITTED)
    with pytest.raises(ChainCrashed):
        chain.submit_offer(m.binding, m.stats, m.payload)
    with pytest.raises(ChainDown):
        chain.head(0) if False else chain.records(0)
    chain = FakeChainFactory().restart(chain)
    assert chain.submit_offer(m.binding, m.stats, m.payload).ok      # lost before journaling
    chain.arm_crash(P_OFFER_JOURNALED)
    m2 = FakeTrunkClient(spec, 1, 1).make_offer(0, offer_id="b", capture_step=24)
    with pytest.raises(ChainCrashed):
        chain.submit_offer(m2.binding, m2.stats, m2.payload)
    chain = FakeChainFactory().restart(chain)
    assert chain.submit_offer(m2.binding, m2.stats, m2.payload).reason == DUPLICATE   # journaled
    for n in (2, 3, 4):   # quorum is 5 owners
        mn = FakeTrunkClient(spec, n, 1).make_offer(0, offer_id=f"c{n}", capture_step=24)
        assert chain.submit_offer(mn.binding, mn.stats, mn.payload).ok
    chain.arm_crash(P_RECORD_APPENDED)
    with pytest.raises(ChainCrashed):
        chain.resolve_boundary()
    chain = FakeChainFactory().restart(chain)
    assert chain.head(0)[0] == 1 and chain.records(0)[0].contributors == (0, 1, 2, 3, 4)
    assert chain.records(1)[0].kind == "NOOP" and chain.records(1)[0].reason == "abandoned"
    verify_chain(chain.records(0))
    # below quorum the boundary is an explicit NOOP, never a thin mean
    m5 = FakeTrunkClient(spec, 5, 1)
    for f in (0, 1):
        for r in chain.records(f):
            m5.apply_record(r, chain.fetch_delta(r.delta_cid) if r.kind == UPDATE else None)
    o = m5.make_offer(0, offer_id="q", capture_step=48)
    assert chain.submit_offer(o.binding, o.stats, o.payload).ok
    recs = chain.resolve_boundary()
    assert recs[0].kind == "NOOP" and recs[0].reason == "quorum" and chain.head(0)[0] == 2


# ------------------------------------------- the harness catches cheats --


class _ChainAdmitsStaleRoots(FakeTrunkChain):
    """The 51f5 relay: merges whatever arrives, base or no base."""

    def submit_offer(self, offer, payload_stats, payload):
        adm = super().submit_offer(offer, payload_stats, payload)
        if adm.reason == WRONG_ROOT:
            self._d["offers"][offer.fragment_id][offer.offer_id] = {
                "binding": offer.to_dict(), "payload": dict(payload), "root": self.current_root().hash,
            }
            self._d["seen"].add(offer.offer_id)
            return Admission(True, ADMITTED)
        return adm


class _ChainAdmitsStrangers(FakeTrunkChain):
    """Admits nodes outside the roster (and weight-0 members) at weight 1."""

    def submit_offer(self, offer, payload_stats, payload):
        adm = super().submit_offer(offer, payload_stats, payload)
        if adm.reason in (NOT_MEMBER, ZERO_WEIGHT):
            self._d["offers"][offer.fragment_id][offer.offer_id] = {
                "binding": offer.to_dict(), "payload": dict(payload), "root": self.current_root().hash,
                "weight": 1.0,
            }
            return Admission(True, ADMITTED, 1.0)
        return adm


class _ChainDropsLearnerWeight(FakeTrunkChain):
    """The old rule in disguise: learners are 'admitted' but at weight 0, so
    their evidence never reaches the mean."""

    def submit_offer(self, offer, payload_stats, payload):
        adm = super().submit_offer(offer, payload_stats, payload)
        member = self._d["roster"].get(offer.node_id)
        if adm.ok and member is not None and not member.owner:
            self._d["offers"][offer.fragment_id][offer.offer_id]["weight"] = 0.0
            return Admission(True, ADMITTED, 0.0)
        return adm


class _ClientThatSkips(FakeTrunkClient):
    """Applies whatever arrives and trusts the record's post digest (the
    51f5 applier: terminal_skipped as a counter, never an alarm)."""

    def apply_record(self, record, payload):
        f = record.fragment_id
        seq, _ = self._head[f]
        if record.seq <= seq:
            return DUPLICATE
        if record.kind == UPDATE:
            self._state[f] = soak._add(self._state[f], payload)
        self._head[f] = (record.seq, record.post_digest)
        self._last_hash[f] = record.hash
        self._log[f].append(soak.AppliedEntry(seq, record.seq, record.post_digest, "record"))
        return APPLIED


class _ClientThatDiverges(FakeTrunkClient):
    """Applies correctly ordered records without verifying the post digest
    and drifts by one unit: a silent fork."""

    def apply_record(self, record, payload):
        f = record.fragment_id
        seq, _ = self._head[f]
        if record.seq <= seq:
            return DUPLICATE
        if record.seq != seq + 1:
            return OUT_OF_ORDER
        if record.kind == UPDATE:
            self._state[f] = soak._add(soak._add(self._state[f], payload), {"drift": 1})
        digest = soak.fake_state_digest(self.spec, f, self._state[f])
        self._head[f] = (record.seq, digest)
        self._last_hash[f] = record.hash
        self._log[f].append(soak.AppliedEntry(seq, record.seq, digest, "record"))
        return APPLIED


class _FactoryLosingLastRecord(FakeChainFactory):
    """A relay whose restart forgets the last appended boundary."""

    def restart(self, chain):
        d = chain._d
        for f in d["records"]:
            if d["records"][f]:
                d["records"][f].pop()
        return FakeTrunkChain(chain.spec, durable=d)


def _factory(cls):
    class _F(FakeChainFactory):
        def create(self, spec):
            return cls(spec)

        def restart(self, chain):
            return cls(chain.spec, durable=chain._d)
    return _F()


def _client_factory(cls):
    class _F(FakeClientFactory):
        def create(self, spec, node_id, incarnation):
            return cls(spec, node_id, incarnation)

        def rejoin(self, client, incarnation):
            return cls(client.spec, client.node_id, incarnation)
    return _F()


def test_harness_detects_stale_accepts():
    result = run_scenario(scenario("stale_root_reoffer_every_round"), _factory(_ChainAdmitsStaleRoots), FakeClientFactory())
    assert not result.ok
    assert any("STALE ACCEPT" in f for f in result.failures)
    assert any("zero-effect violated" in f for f in result.failures)


def test_harness_detects_non_member_and_zero_weight_accepts():
    result = run_scenario(scenario("learner_offers_admitted_at_role_weight"), _factory(_ChainAdmitsStrangers), FakeClientFactory())
    assert not result.ok
    assert any("NON-MEMBER ACCEPT" in f for f in result.failures)
    assert any("non-member contributor" in f for f in result.failures)
    assert any("WEIGHT ACCEPT node 12" in f for f in result.failures)
    assert any("zero-effect violated" in f for f in result.failures)


def test_harness_detects_learner_evidence_silently_dropped():
    result = run_scenario(scenario("learner_offers_admitted_at_role_weight"), _factory(_ChainDropsLearnerWeight), FakeClientFactory())
    assert not result.ok
    assert any("WEIGHT ACCEPT node 10" in f and "admitted at 0.0 != role weight 1.0" in f for f in result.failures)
    assert any("aggregated at weight 0.0 != role weight 1.0" in f for f in result.failures)


def test_harness_detects_skips():
    result = run_scenario(scenario("duplicate_and_reordered_delivery"), FakeChainFactory(), _client_factory(_ClientThatSkips))
    assert not result.ok
    assert any("out-of-order delivery" in f for f in result.failures)
    assert any("SKIP in apply log" in f for f in result.failures)


def test_harness_detects_silent_divergence():
    result = run_scenario(scenario("checkpoint_pause_noops"), FakeChainFactory(), _client_factory(_ClientThatDiverges))
    assert not result.ok
    assert any("off the canonical vector" in f for f in result.failures)


def test_harness_detects_lost_records_across_restart():
    result = run_scenario(scenario("relay_sigkill_each_persistence_point"), _FactoryLosingLastRecord(), FakeClientFactory())
    assert not result.ok
    assert any("gone after restart" in f or "neither the known head" in f for f in result.failures)


def test_harness_reports_implementation_exceptions_instead_of_raising():
    class _Boom(FakeTrunkChain):
        def resolve_boundary(self, *, reason=""):
            raise RuntimeError("boom")
    result = run_scenario(scenario("checkpoint_pause_noops"), _factory(_Boom), FakeClientFactory())
    assert not result.ok and any("boom" in f for f in result.failures)


def test_custom_scenario_with_explicit_expectations():
    def events(ctx):
        yield from soak.normal_boundary(ctx)
        for f in ctx.fragments:
            out = yield Offer(ctx.learners[0], f, expect=(ADMITTED,))
            assert out.disposition == ADMITTED and out.detail.weight == 1.0
        out = yield Resolve(expect=("NOOP",), expect_reason="quorum")   # a learner alone never fills a round
        assert out.disposition == "NOOP"
        yield Deliver(nodes=ctx.nodes, mode="records")
        yield Check()

    sc = Scenario("custom", "doc", events, fragments=3, owners=(0, 1, 2, 3, 4, 5), learners=(6,))
    result = run_scenario(sc, FakeChainFactory(), FakeClientFactory())
    assert result.ok, result.failures
    assert result.boundaries == 2 and len(result.heads) == 3
