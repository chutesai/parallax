"""A learner's START survives one relay of three that stands still, also when that relay carries homes
(sealed ``legacy_trunk_home.outage.start_relay_majority``; nothing changes without it).

The twelfth integration shift made the start clock and the trunk protocol check pass by a majority of the
relays. With real processes the start then still ended (``RANK_FAILED 37``, again on this tree before the
change: an unpublished measurement/): the learner reads the head of EVERY fragment and
for the fragments whose home is the standing relay

1. each healthy relay forwarded the head read to that relay with its 120 s peer timeout and let the
   failure leave its handler (``UNKNOWN: Exception calling application``). Now, with the key, the forward
   has a short bound, a relay that did not answer is remembered for a few seconds, and the reader gets
   what the healthy relay holds as a mirror, marked ``stale`` and WITHOUT a profile identity;
2. the client judged every head answer for the protocol profile. A stale answer has none (the answering
   relay is not the home and cannot vouch for its lease). Now, on a transport whose start check ran by
   the majority rule, a stale answer is not judged and is never returned as fresh; in the start check
   itself an endpoint that answers stale for the probed fragment is asked for the next one;
3. the learner ended the start unless every fragment had a fresh head. Now, with the key and only when
   the protocol check left a silent minority of endpoints out, a strict MINORITY of the fragments may
   start without one: nothing is heard for them (no term, no anchor), no offer is made for them, and
   the first fresh head a poll brings puts them in the ordinary state.

An endpoint or a home that ANSWERS with another protocol still ends the start, in every case.

Real here: ``TrunkHome.head`` (the relay's head path) with real gRPC channels to a peer that is a listening
socket which accepts and never answers, or a real gRPC server; the learner's ``RelayLearnerTransport`` with
real channels against gRPC servers that answer per fragment; ``TrunkLearner._verify_protocol``,
``_start_without_fresh_head``, ``_fresh_head_heard`` and ``_maybe_offer``'s hold, run on an object that
carries only what they read. Not here: a relay runtime, a control store, a training process (the scenes
with real processes are an unpublished measurement).
"""
from __future__ import annotations

import inspect
import threading
import time
from concurrent import futures
from types import SimpleNamespace

import grpc
import pytest

from mesh.control import trunk_outage as TO
from mesh.runtime.backbone import backbone_pb2 as pb
from mesh.runtime.backbone import backbone_pb2_grpc as pb_grpc
from mesh.runtime.backbone import server as relay_server
from mesh.runtime.backbone import trunk_home as th
from mesh.runtime.backbone import trunk_transport as tt
from mesh.runtime.trunk_syncer import learner as TL
from mesh.runtime.trunk_syncer import successor
from tests.runtime.test_trunk_protocol_check_silent_minority import _Hung, _Relay


# ---------------------------------------------------------------- 1. the relay's head path

class _Refusing(pb_grpc.BackboneServicer):
    """A home relay that ANSWERS, with a refusal that is not silence."""
    def __init__(self):
        self.server = grpc.server(futures.ThreadPoolExecutor(max_workers=2))
        pb_grpc.add_BackboneServicer_to_server(self, self.server)
        self.port = self.server.add_insecure_port("127.0.0.1:0")
        self.server.start()

    def TrunkHead(self, request, context):
        context.abort(grpc.StatusCode.FAILED_PRECONDITION, "mirror_regressed:test")

    def close(self):
        self.server.stop(0)


ASKED = {"stale_if_home_silent": True}      # what the relay's handler passes for a caller that sent the metadata


def _mirror(home_endpoint: str, *, sealed: bool, peer_timeout_s: float = 6.0):
    """The real TrunkHome of a relay that is a MIRROR of fragment 3 (its home is ``home_endpoint``)."""
    home = object.__new__(th.TrunkHome)
    channels = {}

    def stub(endpoint):
        if endpoint not in channels:
            channels[endpoint] = grpc.insecure_channel(endpoint)
        return pb_grpc.BackboneStub(channels[endpoint])

    home._stub = stub
    home._maybe_refresh_home_map = lambda run_id: None
    home.is_home = lambda f: False
    home.home_of = lambda f: home_endpoint
    home.peer_timeout_s = peer_timeout_s
    home.counts = {}
    home._record = lambda key, value=1.0: home.counts.__setitem__(key, home.counts.get(key, 0) + value)
    home._guarded_head = lambda run_id, f: {
        "known": True, "version": 11, "digest": "m" * 64, "term": 4, "retain_until": 0, "home": home_endpoint,
        "is_home": False, "sealed": False, "stale": False, "authoritative_version": 11, "synced_age_s": 1.0,
        "protocol_revision": 2, "successor_config_sha256": "the mirror's own, never to be handed out"}
    if sealed:
        home.stale_head_when_home_silent = True
    home.close = lambda: [c.close() for c in channels.values()]
    return home


def test_sealed_a_head_whose_home_relay_stands_still_is_answered_stale_within_the_bound():
    hung = _Hung()
    mirror = _mirror(f"127.0.0.1:{hung.port}", sealed=True)
    try:
        began = time.monotonic()
        head = mirror.head("r", 3, protocol_revision=2, successor_config_sha256="x", **ASKED)
        first = time.monotonic() - began
        assert head["stale"] is True and head["is_home"] is False and head["successor_config_sha256"] == ""
        assert head["version"] == 11 and head["term"] == 4
        assert first < th.TrunkHome.HOME_SILENT_FORWARD_BOUND_S + 2.0, f"the first answer took {first:.1f} s"
        began = time.monotonic()                      # remembered: the next readers do not pay the bound again
        again = mirror.head("r", 3, protocol_revision=2, successor_config_sha256="x", **ASKED)
        assert again["stale"] is True and time.monotonic() - began < 0.5
        assert mirror.counts.get("head_home_silent_stale_answers") == 2
        pb.TrunkHeadResponse(**head)                   # it is the handler's answer as it stands
    finally:
        mirror.close()
        hung.close()


def test_not_sealed_or_not_asked_the_forward_fails_in_the_handler_as_before():
    """A run that does not seal the key, whatever the caller sends; and a run that seals it, for a caller
    that did not ask (a trunk home, an older client): the failure of the forward leaves as it always did."""
    hung = _Hung()
    not_sealed = _mirror(f"127.0.0.1:{hung.port}", sealed=False, peer_timeout_s=1.5)
    sealed = _mirror(f"127.0.0.1:{hung.port}", sealed=True, peer_timeout_s=1.5)
    try:
        assert th.TrunkHome.stale_head_when_home_silent is False
        with pytest.raises(grpc.RpcError):
            not_sealed.head("r", 3, protocol_revision=2, successor_config_sha256="x", **ASKED)
        with pytest.raises(grpc.RpcError):
            sealed.head("r", 3, protocol_revision=2, successor_config_sha256="x")
        assert "head_home_silent_stale_answers" not in sealed.counts
    finally:
        not_sealed.close()
        sealed.close()
        hung.close()


def test_sealed_a_home_relay_that_answers_is_passed_on_and_is_asked_again_after_silence(monkeypatch):
    monkeypatch.setenv("MESH_SUCCESSOR_PROFILE", successor.PROFILE)
    real = _Relay(successor.expected_config_sha256(), is_home=True)
    mirror = _mirror(f"127.0.0.1:{real.port}", sealed=True)
    try:
        head = mirror.head("r", 3, protocol_revision=2, successor_config_sha256="x", **ASKED)
        assert head["stale"] is False and head["is_home"] is True and head["version"] == 7
        assert head["successor_config_sha256"] == successor.expected_config_sha256()
        # a home relay remembered as silent is asked again when the short memory has run out
        mirror._home_silent_until[f"127.0.0.1:{real.port}"] = time.monotonic() + 0.2
        assert mirror.head("r", 3, protocol_revision=2, successor_config_sha256="x", **ASKED)["stale"] is True
        time.sleep(0.3)
        assert mirror.head("r", 3, protocol_revision=2, successor_config_sha256="x", **ASKED)["stale"] is False
    finally:
        mirror.close()
        real.close()


def test_sealed_a_home_relay_that_answers_with_a_refusal_is_not_taken_for_silence():
    refusing = _Refusing()
    mirror = _mirror(f"127.0.0.1:{refusing.port}", sealed=True)
    try:
        with pytest.raises(grpc.RpcError) as caught:
            mirror.head("r", 3, protocol_revision=2, successor_config_sha256="x", **ASKED)
        assert caught.value.code() == grpc.StatusCode.FAILED_PRECONDITION
        assert "head_home_silent_stale_answers" not in mirror.counts
    finally:
        mirror.close()
        refusing.close()


def test_the_relay_sets_the_rule_from_the_sealed_run_object_only():
    source = inspect.getsource(relay_server)
    assert "th.TrunkHome.STALE_HEAD_OK_METADATA" in source and '{"stale_if_home_silent": True} if _stale_ok' in source
    assert 'sealed_true(_ro, "start_relay_majority")' in source
    assert "self._trunk_home.stale_head_when_home_silent = True" in source
    assert TO.sealed_true({"legacy_trunk_home": {"outage": {"start_relay_majority": True}}}, "start_relay_majority")
    assert not TO.sealed_true({"legacy_trunk_home": {"outage": {}}}, "start_relay_majority")


# ---------------------------------------------------------------- 2. the learner's transport

class _Table(pb_grpc.BackboneServicer):
    """A healthy relay: fresh heads with the home's profile, but for ``stale`` fragments (their home is the
    relay that stands still) what the changed relay answers: stale, no profile identity."""
    def __init__(self, sha: str, stale=(), wrong=(), always=False):
        self.sha, self.stale, self.wrong, self.asked, self.always = sha, set(stale), set(wrong), [], always
        self.server = grpc.server(futures.ThreadPoolExecutor(max_workers=4))
        pb_grpc.add_BackboneServicer_to_server(self, self.server)
        self.port = self.server.add_insecure_port("127.0.0.1:0")
        self.server.start()

    def TrunkHead(self, request, context):
        f = int(request.fragment_id)
        self.asked.append(f)
        asked = any(k == th.TrunkHome.STALE_HEAD_OK_METADATA for k, _v in context.invocation_metadata())
        if f in self.stale and not asked and not self.always:
            # the changed relay, for a caller that did not ask: the failure it always gave
            context.abort(grpc.StatusCode.UNKNOWN, "Exception calling application: the home relay did not answer")
        if f in self.stale:
            return pb.TrunkHeadResponse(known=True, version=5, digest="s" * 64, term=3, stale=True,
                                        authoritative_version=5, protocol_revision=2, successor_config_sha256="")
        return pb.TrunkHeadResponse(known=True, version=7, digest="d" * 64, term=3, is_home=True, protocol_revision=2,
                                    successor_config_sha256=("0" * 64 if f in self.wrong else self.sha))

    def close(self):
        self.server.stop(0)


class _Scene:
    def __init__(self, monkeypatch, *, stale=(0, 1), wrong=(), hung=True, all_stale_on=(), always=False):
        monkeypatch.setenv("MESH_SUCCESSOR_PROFILE", successor.PROFILE)
        monkeypatch.delenv("MESH_SUCCESSOR_CONFIG_SHA256", raising=False)
        sha = successor.expected_config_sha256()
        self.fragments = (0, 1, 2, 3, 4, 5)
        self.nodes = [_Table(sha, stale=self.fragments if i in all_stale_on else stale, wrong=wrong, always=always)
                      for i in range(2)]
        self.nodes.append(_Hung() if hung else _Table(sha, stale=stale, wrong=wrong, always=always))
        self.endpoints = [f"127.0.0.1:{n.port}" for n in self.nodes]
        self.transport = tt.RelayLearnerTransport(self.endpoints, run_id="r", node_id=0, start=False,
                                                  prefer_local=False, timeout_s=120.0, backoff_s=0.05)

    def close(self):
        self.transport._stubs.close()
        for node in self.nodes:
            node.close()


def test_the_start_check_asks_the_next_fragment_when_the_probed_one_is_answered_stale(monkeypatch):
    scene = _Scene(monkeypatch)                 # fragment 0, the one the check probes, is behind the standing relay
    try:
        began = time.monotonic()
        scene.transport.verify_protocol(scene.fragments, tolerate_silent_minority=True)
        assert time.monotonic() - began < tt.PROTOCOL_CHECK_SILENT_BOUND_S + 3.0
        assert sorted(scene.transport._protocol_unverified) == [scene.endpoints[2]]
        assert scene.nodes[0].asked[:3] == [0, 1, 2]           # stale, stale, fresh: passed on the third
        stale = scene.transport.head(0)
        assert stale.stale is True and int(stale[0]) == 5      # returned as what it is, never as fresh
        fresh = scene.transport.head(4)
        assert fresh.stale is False and int(fresh[0]) == 7
    finally:
        scene.close()


def test_another_profile_behind_a_stale_first_fragment_still_ends_the_start(monkeypatch):
    scene = _Scene(monkeypatch, wrong=(2, 3, 4, 5))
    try:
        with pytest.raises(tt.TrunkProtocolMismatch):
            scene.transport.verify_protocol(scene.fragments, tolerate_silent_minority=True)
    finally:
        scene.close()


def test_endpoints_with_no_fresh_head_of_any_fragment_have_not_passed(monkeypatch):
    scene = _Scene(monkeypatch, all_stale_on=(0, 1))
    try:
        with pytest.raises((tt.TrunkTransportError, grpc.RpcError)):
            scene.transport.verify_protocol(scene.fragments, tolerate_silent_minority=True)
    finally:
        scene.close()


def test_without_the_majority_rule_a_stale_answer_is_judged_as_before(monkeypatch):
    """(Passes on the code before the change too.) The plain check and a transport that never ran the
    majority check judge every answer: a stale one without a profile identity is a mismatch."""
    scene = _Scene(monkeypatch, hung=False, always=True)
    try:
        assert getattr(tt.RelayLearnerTransport, "_stale_answers_unjudged", False) is False
        with pytest.raises(tt.TrunkProtocolMismatch):
            scene.transport.verify_protocol(scene.fragments)
        with pytest.raises(tt.TrunkProtocolMismatch):
            scene.transport.head(0)
    finally:
        scene.close()


def test_a_transport_that_never_ran_the_majority_check_does_not_ask_for_stale_answers(monkeypatch):
    """So a relay of a run that seals the key answers it as before (here: the failure in its handler)."""
    scene = _Scene(monkeypatch, hung=False)
    try:
        assert scene.transport._head_call_extra() == {}
        with pytest.raises(tt.TrunkTransportError):
            scene.transport.head(0)             # every endpoint failed in its handler, as on the base
        assert scene.transport.head(4).stale is False
    finally:
        scene.close()


# ---------------------------------------------------------------- 3. the learner's start

def _learner(transport, fragments, *, sealed=True):
    heard, bumps = [], {}
    slots = [SimpleNamespace(fragment_id=f, lock=threading.Lock(), term=0, fresh_head_version=-1) for f in fragments]
    this = SimpleNamespace(
        cfg=SimpleNamespace(start_relay_majority=sealed, history_across_terms=False), transport=transport,
        fragment_ids=tuple(fragments), _slots=slots, node_id=0, heard=heard, bumps=bumps,
        # (the terms lane hands the answering endpoint too: for its refusal line under signed terms)
        _hear_head_term=lambda slot, term, endpoint="": heard.append((slot.fragment_id, int(term))),
        _note_fresh_head=lambda slot, version, digest: None,
        _bump=lambda key, amount=1: bumps.__setitem__(key, bumps.get(key, 0) + amount))
    this._start_without_fresh_head = lambda waiting: TL.TrunkLearner._start_without_fresh_head(this, waiting)
    return this


def test_sealed_a_minority_of_fragments_without_a_fresh_head_start_held_and_the_rest_as_always(monkeypatch):
    scene = _Scene(monkeypatch)                 # fragments 0 and 1 of six: their home is the standing relay
    try:
        this = _learner(scene.transport, scene.fragments)
        TL.TrunkLearner._verify_protocol(this)
        assert this._protocol_verified is True
        waiting = [s.fragment_id for s in this._slots if getattr(s, "awaiting_start_head", False)]
        assert waiting == [0, 1]
        assert sorted(f for f, _term in this.heard) == [2, 3, 4, 5]      # nothing heard for the two
        assert this.bumps == {"start_fragments_without_fresh_head": 2}
        # no offer for a fragment that waits; the others are not held here
        held = this._slots[0]
        assert TL.TrunkLearner._maybe_offer(this, held, 7) is None
        assert this.bumps["start_no_fresh_head_offer_holds"] == 1
        # the first fresh head puts the fragment in the ordinary state, once
        with held.lock:
            TL.TrunkLearner._fresh_head_heard(this, held)
            TL.TrunkLearner._fresh_head_heard(this, held)
        assert held.awaiting_start_head is False and this.bumps["start_fragments_fresh_head_arrived"] == 1
    finally:
        scene.close()


def test_sealed_half_of_the_fragments_without_a_fresh_head_end_the_start(monkeypatch):
    scene = _Scene(monkeypatch, stale=(0, 1, 2))
    try:
        this = _learner(scene.transport, scene.fragments)
        with pytest.raises(TL.TrunkLearnerError, match="not a minority"):
            TL.TrunkLearner._verify_protocol(this)
        assert not getattr(this, "_protocol_verified", False)
    finally:
        scene.close()


def test_sealed_a_home_of_another_profile_still_ends_the_start(monkeypatch):
    scene = _Scene(monkeypatch, wrong=(5,))
    try:
        this = _learner(scene.transport, scene.fragments)
        with pytest.raises(tt.TrunkProtocolMismatch):
            TL.TrunkLearner._verify_protocol(this)
    finally:
        scene.close()


def test_sealed_with_every_endpoint_answering_a_stale_head_ends_the_start_as_before(monkeypatch):
    """No endpoint was silent in the protocol check: a stale head then has another cause, and the start
    ends as it always did."""
    monkeypatch.setenv("MESH_SUCCESSOR_PROFILE", successor.PROFILE)
    stale_head = tt.HeadTuple({"known": True, "version": 5, "digest": "s" * 64, "term": 3, "stale": True})
    transport = SimpleNamespace(verify_protocol=lambda fragments, **kw: None, head=lambda f: stale_head,
                                _protocol_unverified={})
    this = _learner(transport, (0, 1, 2))
    with pytest.raises(TL.TrunkLearnerError, match="fragment 0: no fresh home handshake"):
        TL.TrunkLearner._verify_protocol(this)


def test_not_sealed_one_fragment_without_a_fresh_head_ends_the_start_as_before(monkeypatch):
    """(Passes on the code before the change too.)"""
    monkeypatch.setenv("MESH_SUCCESSOR_PROFILE", successor.PROFILE)
    fresh = tt.HeadTuple({"known": True, "version": 7, "digest": "d" * 64, "term": 3, "stale": False})
    stale = tt.HeadTuple({"known": True, "version": 5, "digest": "s" * 64, "term": 3, "stale": True})
    transport = SimpleNamespace(verify_protocol=lambda fragments, **kw: None,
                                head=lambda f: stale if f == 4 else fresh, _protocol_unverified={"127.0.0.1:1": 0.0})
    this = _learner(transport, (2, 3, 4, 5), sealed=False)
    with pytest.raises(TL.TrunkLearnerError, match="fragment 4: no fresh home handshake"):
        TL.TrunkLearner._verify_protocol(this)
    assert TL._Slot.__dataclass_fields__["awaiting_start_head"].default is False if hasattr(
        TL._Slot, "__dataclass_fields__") and "awaiting_start_head" in TL._Slot.__dataclass_fields__ else True
