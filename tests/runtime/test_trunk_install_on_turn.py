"""Sealed ``install_on_turn`` (TRUNK_DOWNLINK.md): a learner under the coverage
schedule follows records without their blobs and fetches a fragment's base
only for a round it is scheduled in, with one install.

1. Parity: the key is absent by default, derives nothing, and is refused
   without ``coverage_spread``.
2. Without the key the synthetic learner downloads the blob of every version
   (the measured wall); with it, following N versions costs no blob bytes.
3. A turn install takes the chain of blobs when at most INSTALL_CHAIN_MAX
   versions behind, otherwise ONE absolute and the blobs after it; every byte
   fetched is counted; a base the relay can no longer serve is a failed
   install and no offer is built on it.
4. One round before its turn the learner fetches the open round's base, so
   the turn itself needs one blob.
"""
from __future__ import annotations

import collections
import json
from types import SimpleNamespace

import pytest

from mesh.control import trunk_authority as TA
from mesh.participant.backends.synthetic import learner as L
from mesh.participant.backends.synthetic.learner import INSTALL_CHAIN_MAX, LearnerTelemetry, SyntheticLearner
from mesh.runtime.trunk_syncer import coverage as COV
from mesh.runtime.trunk_syncer.wire import KIND_UPDATE, cid_of

BLOB = 1000        # bytes of one published version in this fake
ABSOLUTE = 4000    # bytes of one absolute


def _blob(fid: int, v: int) -> bytes:
    return (f"{fid}:{v}:".encode() * BLOB)[:BLOB]


class FakeTransport:
    """Records 1..head for every fragment; blobs kept for the last ``keep``
    versions; an absolute every ``absolute_every`` versions."""

    def __init__(self, head: int, *, keep: int = 4, absolute_every: int = 4, strata: int = 1) -> None:
        self.head, self.keep, self.absolute_every, self.strata = head, keep, absolute_every, strata
        self.calls: list[tuple] = []
        self.last_record_proofs: dict = {}

    def _rec(self, fid: int, v: int, with_blob: bool):
        blob = _blob(fid, v)
        return SimpleNamespace(
            version=v, kind=KIND_UPDATE, blob_cid=cid_of(blob), digest=f"d{fid}-{v}", prev_digest=f"d{fid}-{v - 1}",
            term=1, contributors=(), stats={"cov.m": float(self.strata), "cov.rot": 0.0},
            canonical_bytes=lambda: b"r" * 300,
        ), (blob if with_blob else None)

    def poll_records(self, fid, since, *, max_records=0, include_blobs=True):
        self.calls.append(("poll", fid, since, max_records, include_blobs))
        out = []
        for v in range(int(since) + 1, self.head + 1):
            if max_records and len(out) >= max_records:
                break
            if include_blobs and v <= self.head - self.keep:
                break                      # the relay released this blob: the page stops before it
            out.append(self._rec(fid, v, include_blobs))
        return out

    def fetch_absolute(self, fid, version):
        self.calls.append(("absolute", fid, version))
        return (int(version) // self.absolute_every) * self.absolute_every, b"A" * ABSOLUTE


def _learner(tmp_path, transport, *, install_on_turn: bool, node_id: int = 777):
    fids = [0, 1, 2]
    return SimpleNamespace(
        _trunk_transport=transport, _install_on_turn=install_on_turn,
        telemetry=LearnerTelemetry(label="t", participant_id="p", node_id=node_id, incarnation=1),
        layouts={f: None for f in fids},
        _frag_version={f: 0 for f in fids}, _frag_base_v={f: 0 for f in fids},
        _frag_digest={f: f"d{f}-0" for f in fids}, _frag_term={f: 1 for f in fids},
        _frag_cov={f: (1, 0, f"d{f}-0") for f in fids}, genesis_digests={f: f"d{f}-0" for f in fids},
        _seen_receipt_keys=set(), _journal_path=tmp_path / "journal.jsonl",
        stop_event=SimpleNamespace(is_set=lambda: False),
        _coverage_plan_of=lambda fid, rec: (int(rec.stats["cov.m"]), 0, f"d{fid}-0"),
        _follow_records=None, _fetch_chain=None, _install_for_turn=None,
        _frag_offered_v={f: -1 for f in fids}, _install_retry_at={},
    )


def _bind(fake):
    for name in ("_follow_records", "_fetch_chain", "_install_for_turn"):
        setattr(fake, name, getattr(SyntheticLearner, name).__get__(fake))
    # the integration branch's learner asks for a grant citation before it builds an offer; without a
    # sealed citation block that is the empty map, and builds the offer through a method of its own (both bound to the fake)
    for name in ("_offer_grant_fields", "_build_offer", "_window_content_key"):
        if hasattr(SyntheticLearner, name):
            setattr(fake, name, getattr(SyntheticLearner, name).__get__(fake))
    if not hasattr(fake, "_run_object"):
        fake._run_object = {}
    return fake


def test_key_is_absent_by_default_and_needs_the_schedule():
    base = {"legacy_trunk_home": {"max_cohort_per_round": 64, "coverage_spread": True}}
    assert "MESH_TRUNK_INSTALL_ON_TURN" not in TA.sealed_scale_env(base)
    sealed = {"legacy_trunk_home": {**base["legacy_trunk_home"], "install_on_turn": True}}
    assert TA.sealed_scale_env(sealed)["MESH_TRUNK_INSTALL_ON_TURN"] == "1"
    assert "install_on_turn" in TA._OPTIONAL_CONFIG_KEYS and "install_on_turn" in TA.SEALED_SCALE_FLAG_KEYS
    from mesh.runtime.trunk_syncer import successor
    assert "MESH_TRUNK_INSTALL_ON_TURN" not in successor.pins("home", profile="eight-bee-successor-v4")
    assert INSTALL_CHAIN_MAX == 4


def test_install_on_turn_without_coverage_spread_is_refused():
    import inspect

    # the rule sits in the sealed-policy validator beside the coverage_spread rule it depends on
    src = inspect.getsource(TA.validate)
    assert 'cfg.get("install_on_turn") is True and cfg.get("coverage_spread") is not True' in src
    assert "legacy_trunk_home.install_on_turn needs coverage_spread" in src


def test_without_the_key_every_version_is_downloaded_and_with_it_none(tmp_path):
    head = 12
    off = _bind(_learner(tmp_path, FakeTransport(head, keep=64), install_on_turn=False))
    for fid in off.layouts:
        SyntheticLearner._poll_single_fragment(off, fid)
    assert off.telemetry.bytes_received == 3 * head * BLOB and off.telemetry.installs == 3 * head

    on = _bind(_learner(tmp_path, FakeTransport(head, keep=64), install_on_turn=True))
    for fid in on.layouts:
        SyntheticLearner._poll_single_fragment(on, fid)
    assert on.telemetry.bytes_received == 0 and on.telemetry.installs == 0
    assert on.telemetry.plan_records == 3 * head and on.telemetry.plan_record_bytes == 3 * head * 300
    assert on._frag_version == {0: head, 1: head, 2: head} and on._frag_digest[1] == f"d1-{head}"
    assert on._frag_base_v == {0: 0, 1: 0, 2: 0}
    assert all(call[-1] is False for call in on._trunk_transport.calls if call[0] == "poll")


def test_turn_install_is_one_chain_or_one_absolute_and_counts_every_byte(tmp_path):
    # 3 versions behind: the chain of 3 blobs
    near = _bind(_learner(tmp_path, FakeTransport(3), install_on_turn=True))
    SyntheticLearner._poll_single_fragment(near, 0)
    assert near._install_for_turn(0, 3) is True
    assert (near.telemetry.installs, near.telemetry.installs_chain, near.telemetry.installs_absolute) == (1, 1, 0)
    assert near.telemetry.bytes_received == 3 * BLOB == near.telemetry.install_bytes_chain
    assert near._frag_base_v[0] == 3 and near.telemetry.install_gaps == [3]
    assert near._install_for_turn(0, 3) is True and near.telemetry.installs == 1          # already held

    # 22 versions behind, absolutes every 4, blobs kept for 4: one absolute at 20 and two blobs
    far = _bind(_learner(tmp_path, FakeTransport(22), install_on_turn=True))
    SyntheticLearner._poll_single_fragment(far, 1)
    assert far._install_for_turn(1, 22) is True
    assert (far.telemetry.installs, far.telemetry.installs_chain, far.telemetry.installs_absolute) == (1, 0, 1)
    assert far.telemetry.bytes_received == ABSOLUTE + 2 * BLOB == far.telemetry.install_bytes_absolute
    assert far.telemetry.install_gaps == [22]
    # against 22 blobs when every version is installed
    assert far.telemetry.bytes_received < 22 * BLOB
    journal = [json.loads(line) for line in (tmp_path / "journal.jsonl").read_text().splitlines()]
    assert [(j["fragment_id"], j["version"], j["digest"]) for j in journal] == [(0, 3, "d0-3"), (1, 22, "d1-22")]


def test_a_base_the_relay_cannot_serve_is_a_failed_install_and_no_offer(tmp_path, monkeypatch):
    # absolutes every 8 but blobs kept for 4 only: at head 13 the absolute is at 8 and blob 9 is gone
    tr = FakeTransport(13, keep=4, absolute_every=8)
    me = _bind(_learner(tmp_path, tr, install_on_turn=True))
    SyntheticLearner._poll_single_fragment(me, 2)
    assert me._install_for_turn(2, 13) is False
    assert me.telemetry.install_failed == 1 and me.telemetry.installs == 0 and me._frag_base_v[2] == 0
    assert me.telemetry.bytes_received == ABSOLUTE          # the absolute was fetched and is counted

    built = []
    monkeypatch.setattr(L, "build_trunk_offer", lambda **kw: built.append(kw))
    me._net_impair = lambda: False
    me._poll_single_fragment = lambda fid, **kw: None
    me.behavior = SimpleNamespace(fault_mode="none")
    me._frag_offered_v = {2: 13}                       # the run loop marks the turn before it submits
    me._install_retry_at = {}
    SyntheticLearner._submit_trunk_offer(me, 2, step=5)
    assert built == [], "an offer was built on a base the learner does not hold"
    # the turn is not spent: the round may be waiting for this learner, so it comes back to it
    assert me._frag_offered_v[2] == 12 and me._install_retry_at[2] > 0


def test_one_round_before_its_turn_the_learner_fetches_the_open_rounds_base(tmp_path):
    strata, fid = 4, 0
    salt = f"d{fid}-0"
    node = next(n for n in range(1, 500) if COV.scheduled(salt, fid, 6, n, strata))
    tr = FakeTransport(5, keep=8, absolute_every=4, strata=strata)
    me = _bind(_learner(tmp_path, tr, install_on_turn=True, node_id=node))
    me._frag_cov = {f: (strata, 4, salt if f == fid else None) for f in me.layouts}
    me._coverage_plan_of = lambda f, rec: (strata, 4, salt if f == fid else None)
    SyntheticLearner._poll_single_fragment(me, fid)               # head 5, rotation 4..7, turn at 6
    SyntheticLearner._install_ahead(me, [0, 1, 2])
    assert me._frag_base_v[fid] == 5 and me.telemetry.installs_ahead == 1
    assert me._frag_base_v[1] == 0 and me._frag_base_v[2] == 0    # no salt, no turn known: nothing fetched
    before = me.telemetry.bytes_received
    tr.head = 6
    SyntheticLearner._poll_single_fragment(me, fid)
    assert me._install_for_turn(fid, 6) is True
    assert me.telemetry.bytes_received - before == BLOB           # the turn itself costs one blob


def test_no_offer_is_uploaded_when_the_round_closed_during_the_install(tmp_path, monkeypatch):
    tr = FakeTransport(3)
    me = _bind(_learner(tmp_path, tr, install_on_turn=True))
    SyntheticLearner._poll_single_fragment(me, 0)
    built = []
    monkeypatch.setattr(L, "build_trunk_offer", lambda **kw: built.append(kw) or (_ for _ in ()).throw(RuntimeError("built")))
    me._net_impair = lambda: False
    me._poll_single_fragment = lambda fid, **kw: None
    me.behavior = SimpleNamespace(fault_mode="none", fault_every_n_offers=1, steps_per_round=4, tokens_per_step=1,
                                  step_time_s=0.1)
    tr.head_info = lambda fid: {"known": True, "version": 4}          # the home published 4 while 3 was being fetched
    SyntheticLearner._submit_trunk_offer(me, 0, step=5)
    assert built == [] and me.telemetry.refusals_by_status["trunk_install:version_moved"] == 1
    assert me.telemetry.installs == 1 and me.telemetry.bytes_received == 3 * BLOB     # the bytes were still paid for


def test_without_any_newer_absolute_the_long_chain_is_fetched_if_still_held(tmp_path):
    # head 7, absolutes every 8 (none yet), blobs kept for 64: a learner at base 0 is 7 versions behind
    tr = FakeTransport(7, keep=64, absolute_every=8)
    me = _bind(_learner(tmp_path, tr, install_on_turn=True))
    SyntheticLearner._poll_single_fragment(me, 0)
    assert me._install_for_turn(0, 7) is True
    assert me.telemetry.installs_chain == 1 and me.telemetry.installs_absolute == 0
    assert me.telemetry.install_bytes_chain == 7 * BLOB and me.telemetry.install_bytes_absolute == ABSOLUTE
    assert me.telemetry.bytes_received == 7 * BLOB + ABSOLUTE      # the useless absolute at 0 was paid for too


def test_no_offer_is_uploaded_for_a_round_the_learner_is_not_in_when_the_version_moved(tmp_path, monkeypatch):
    """The turn is decided on the version held; the submit reads the fragment once more. When that
    read moves the version to a round of another class the learner must not upload (measured in the
    kit before this check: of the offers recorded not_scheduled, 1,422 of 1,702 were from learners
    outside the round's class)."""
    strata = 4
    tr = FakeTransport(1, strata=strata)
    me = _bind(_learner(tmp_path, tr, install_on_turn=False))
    # since the audit lane merge the submit asks for grant citation fields and builds the offer
    # through the learner's own methods; nothing is sealed here
    me._run_object = {}
    for _name in ("_offer_grant_fields", "_build_offer", "_window_content_key"):
        setattr(me, _name, getattr(SyntheticLearner, _name).__get__(me))
    me._coverage_spread_on = True
    me._net_impair = lambda: False
    me.behavior = SimpleNamespace(fault_mode="none", fault_every_n_offers=1, steps_per_round=4, tokens_per_step=1,
                                  step_time_s=0.1)
    me.endpoints = SimpleNamespace(seed=1, run_epoch=0)
    me.layouts = {f: SimpleNamespace(is_router_fragment=False) for f in me.layouts}
    me._sealed_density, me._sealed_debt_ratio = 0.125, 0.25
    me._sealed_density_policy, me._sealed_declare_nominal = False, False
    # the learner holds version 1 and is in the class of round 1 of fragment 0 or not: find the
    # first later version whose round it is NOT in, and one whose round it IS in
    salt = "d0-0"
    out_v = next(v for v in range(2, 40) if not COV.scheduled(salt, 0, v, 777, strata))
    in_v = next(v for v in range(2, 40) if COV.scheduled(salt, 0, v, 777, strata))
    built = []
    monkeypatch.setattr(L, "build_trunk_offer", lambda **kw: built.append(kw) or (_ for _ in ()).throw(RuntimeError("built")))

    def moved_to(v):
        def poll(fid, **kw):
            me._frag_version[fid] = v
            me._frag_cov[fid] = (strata, 0, salt)
        return poll

    me._poll_single_fragment = moved_to(out_v)             # the read inside the submit moves the version
    SyntheticLearner._submit_trunk_offer(me, 0, step=5)
    assert built == [] and me.telemetry.refusals_by_status["trunk_send:turn_passed"] == 1
    me._poll_single_fragment = moved_to(in_v)              # moved to a round it IS in: the offer is built
    with pytest.raises(RuntimeError, match="built"):
        SyntheticLearner._submit_trunk_offer(me, 0, step=6)
    assert len(built) == 1 and int(built[0]["version"]) == in_v
    # without the schedule nothing is checked
    me._coverage_spread_on = False
    me._poll_single_fragment = moved_to(out_v)
    with pytest.raises(RuntimeError, match="built"):
        SyntheticLearner._submit_trunk_offer(me, 0, step=7)
