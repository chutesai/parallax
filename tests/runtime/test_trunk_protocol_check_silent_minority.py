"""The trunk client's protocol check at start passes with a silent MINORITY of its endpoints
(sealed ``legacy_trunk_home.outage.start_relay_majority``).

Root cause of the eleventh shift's item M (one relay of three accepts connections and answers nothing, the
outside time servers answer: the learner is admitted and its training process ends with exit 3):
``verify_protocol`` asked every endpoint in a plain loop and let the RPC error of the first one that did not
answer leave the function. Nothing caught it: ``TrunkLearner.start`` runs the check before any worker
exists, on purpose, so that a relay of another protocol cannot hide in a worker's error counter.

With the key: a strict majority of the endpoints must pass; the others may fail ONLY by not answering
(UNAVAILABLE, DEADLINE_EXCEEDED). An endpoint that ANSWERS with another protocol ends the start exactly as
before, and so does a majority that does not answer. The endpoints that did not answer are named in one
warning line, are left out of reads and uploads, and are used again once they pass the same check; one
that comes back with another protocol raises the same error. Without the key nothing changes.

Real here: gRPC servers on loopback (the generated ``Backbone`` service) and the learner's
``RelayLearnerTransport`` with real channels and real deadlines; an endpoint that stands still is a
listening TCP socket that accepts connections and never answers; the learner's ``_verify_protocol``.
Stand-ins: the server answers ``TrunkHead`` from a small table (no relay runtime, no home, no control
store: nothing here is about commits or leases); ``_verify_protocol`` is run on an object that carries
only what it reads, not on a built ``TrunkLearner``. No training process runs here.
"""
from __future__ import annotations

import logging
import socket
import threading
import time
from concurrent import futures
from types import SimpleNamespace

import grpc
import pytest

from mesh.control import trunk_outage as TO
from mesh.runtime.backbone import backbone_pb2 as pb
from mesh.runtime.backbone import backbone_pb2_grpc as pb_grpc
from mesh.runtime.backbone import trunk_transport as tt
from mesh.runtime.trunk_syncer import learner as TL
from mesh.runtime.trunk_syncer import successor

KEY = "start_relay_majority"


class _Relay(pb_grpc.BackboneServicer):
    def __init__(self, sha: str, *, revision: int = 2, port: int = 0, is_home: bool = False, term: int = 3):
        self.sha, self.revision, self.asked, self.is_home, self.term = sha, revision, 0, is_home, term
        self.server = grpc.server(futures.ThreadPoolExecutor(max_workers=4))
        pb_grpc.add_BackboneServicer_to_server(self, self.server)
        self.port = self.server.add_insecure_port(f"127.0.0.1:{port}")
        assert self.port, "the port could not be bound"
        self.server.start()

    def TrunkHead(self, request, context):
        self.asked += 1
        return pb.TrunkHeadResponse(known=True, version=7, digest="d" * 64, term=self.term, is_home=self.is_home,
                                    protocol_revision=self.revision, successor_config_sha256=self.sha)

    def Health(self, request, context):
        self.asked += 1
        return pb.HealthResponse()

    def close(self):
        self.server.stop(0)


class _Hung:
    def __init__(self):
        self.sock = socket.socket()
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.sock.bind(("127.0.0.1", 0))
        self.sock.listen(16)
        self.port = self.sock.getsockname()[1]
        self.held: list = []
        self.stop = threading.Event()
        self.sock.settimeout(0.2)
        self.thread = threading.Thread(target=self._accept, daemon=True)
        self.thread.start()

    def _accept(self):
        while not self.stop.is_set():
            try:
                self.held.append(self.sock.accept()[0])
            except OSError:
                continue

    def close(self):
        self.stop.set()
        self.thread.join(timeout=2)
        for conn in self.held:
            conn.close()
        self.sock.close()


class _World:
    def __init__(self, monkeypatch, *, n: int, silent=(), other_protocol=(), timeout_s: float = 120.0):
        monkeypatch.setenv("MESH_SUCCESSOR_PROFILE", successor.PROFILE)
        monkeypatch.delenv("MESH_SUCCESSOR_CONFIG_SHA256", raising=False)
        self.sha = successor.expected_config_sha256()
        self.nodes = []
        for index in range(n):
            if index in silent:
                self.nodes.append(_Hung())
            else:
                self.nodes.append(_Relay("0" * 64 if index in other_protocol else self.sha))
        self.endpoints = [f"127.0.0.1:{node.port}" for node in self.nodes]
        self.transport = tt.RelayLearnerTransport(self.endpoints, run_id="r", node_id=0, start=False,
                                                  prefer_local=False, timeout_s=timeout_s, backoff_s=0.05)
        assert list(self.transport._stubs.endpoints) == self.endpoints
        self.silent = [self.endpoints[i] for i in silent]

    def close(self):
        self.transport._stubs.close()
        for node in self.nodes:
            node.close()


def _lines(caplog, token: str) -> list[str]:
    return [r.getMessage() for r in caplog.records if token in r.getMessage()]


@pytest.mark.parametrize("n,silent", [(3, (0,)), (3, (2,)), (5, (0, 3))])
def test_a_silent_minority_passes_is_named_and_the_client_works_without_it(monkeypatch, caplog, n, silent):
    w = _World(monkeypatch, n=n, silent=silent)
    try:
        caplog.set_level(logging.WARNING, logger=tt.logger.name)
        began = time.monotonic()
        w.transport.verify_protocol([4], tolerate_silent_minority=True)
        elapsed = time.monotonic() - began
        # the silent endpoints are asked side by side: together they cost one short bound, not the
        # client's 120 s each (and not the 20 s a channel waits for a connection that says nothing)
        assert elapsed < tt.PROTOCOL_CHECK_SILENT_BOUND_S + 3.0, f"the check took {elapsed:.1f} s"
        lines = _lines(caplog, "TRUNK_PROTOCOL_CHECK_SILENT_MINORITY")
        assert len(lines) == 1 and f"passed={n - len(silent)} of {n} endpoints" in lines[0], lines
        assert all(endpoint in lines[0] for endpoint in w.silent)
        assert sorted(w.transport._protocol_unverified) == sorted(w.silent)
        # afterwards: heads are read from the endpoints that passed, at once, and the silent ones are not asked
        began = time.monotonic()
        for fragment in range(8):
            head = w.transport.head(fragment)
            assert (int(head[0]), head.term) == (7, 3)
            assert w.transport._call_sharded(lambda stub: stub.TrunkHead(
                pb.TrunkHeadRequest(run_id="r", fragment_id=fragment), timeout=5.0).version,
                what="read", fragment_id=fragment) == 7
        assert time.monotonic() - began < 2.0, "a read waited on an endpoint that had not answered the check"
        assert w.transport._stubs.current not in w.silent
    finally:
        w.close()


def test_an_endpoint_that_answers_with_another_protocol_still_ends_the_start(monkeypatch):
    w = _World(monkeypatch, n=3, other_protocol=(1,))
    try:
        with pytest.raises(tt.TrunkProtocolMismatch, match="relay ingress 1: incompatible trunk protocol/profile"):
            w.transport.verify_protocol([4], tolerate_silent_minority=True)
        with pytest.raises(tt.TrunkProtocolMismatch, match="relay ingress 1: incompatible trunk protocol/profile"):
            w.transport.verify_protocol([4])
        assert not w.transport._protocol_unverified
    finally:
        w.close()


def test_another_protocol_ends_the_start_also_beside_a_silent_endpoint(monkeypatch):
    w = _World(monkeypatch, n=5, silent=(0,), other_protocol=(3,))
    try:
        with pytest.raises(tt.TrunkProtocolMismatch, match="relay ingress 3"):
            w.transport.verify_protocol([4], tolerate_silent_minority=True)
    finally:
        w.close()


@pytest.mark.parametrize("n,silent", [(3, (0, 2)), (5, (1, 2, 4)), (2, (1,)), (1, (0,))])
def test_a_silent_majority_ends_the_start(monkeypatch, caplog, n, silent):
    w = _World(monkeypatch, n=n, silent=silent)
    try:
        caplog.set_level(logging.WARNING, logger=tt.logger.name)
        began = time.monotonic()
        with pytest.raises(grpc.RpcError) as caught:
            w.transport.verify_protocol([4], tolerate_silent_minority=True)
        assert caught.value.code() in (grpc.StatusCode.UNAVAILABLE, grpc.StatusCode.DEADLINE_EXCEEDED)
        assert time.monotonic() - began < tt.PROTOCOL_CHECK_SILENT_BOUND_S + 3.0
        lines = _lines(caplog, "TRUNK_PROTOCOL_CHECK_REFUSED")
        assert len(lines) == 1 and f"passed={n - len(silent)} of {n} endpoints, {len(silent)} did not answer" in lines[0]
        assert not w.transport._protocol_unverified
    finally:
        w.close()


def test_all_endpoints_answering_is_the_plain_check(monkeypatch, caplog):
    w = _World(monkeypatch, n=3)
    try:
        caplog.set_level(logging.WARNING, logger=tt.logger.name)
        w.transport.verify_protocol([4], tolerate_silent_minority=True)
        assert not caplog.records and not w.transport._protocol_unverified
        assert [node.asked for node in w.nodes] == [1, 1, 1]
    finally:
        w.close()


def test_a_silent_endpoint_is_used_again_when_it_passes_the_check(monkeypatch, caplog):
    monkeypatch.setattr(tt, "PROTOCOL_RECHECK_EVERY_S", 0.3)
    w = _World(monkeypatch, n=3, silent=(1,))
    back = None
    try:
        caplog.set_level(logging.WARNING, logger=tt.logger.name)
        w.transport.verify_protocol([4], tolerate_silent_minority=True)
        silent = w.silent[0]
        assert w.transport._endpoint_usable(silent) is False
        port = w.nodes[1].port
        w.nodes[1].close()
        back = _Relay(w.sha, port=port)             # the relay runs again at its address
        deadline = time.monotonic() + 30.0
        while time.monotonic() < deadline and not w.transport._endpoint_usable(silent):
            time.sleep(0.2)
        assert not w.transport._protocol_unverified, "the endpoint that came back was never taken in again"
        assert len(_lines(caplog, "TRUNK_PROTOCOL_CHECK_ENDPOINT_BACK")) == 1
        before = back.asked
        # fragment 1 of node 0 shards to endpoint 1: the read goes there again
        assert w.transport._shard_index(1) == 1
        w.transport._call_sharded(lambda stub: stub.TrunkHead(
            pb.TrunkHeadRequest(run_id="r", fragment_id=1), timeout=5.0), what="read", fragment_id=1)
        assert back.asked == before + 1
    finally:
        if back is not None:
            back.close()
        w.close()


def test_a_silent_endpoint_that_comes_back_with_another_protocol_raises_the_start_error(monkeypatch):
    monkeypatch.setattr(tt, "PROTOCOL_RECHECK_EVERY_S", 0.3)
    w = _World(monkeypatch, n=3, silent=(1,))
    back = None
    try:
        w.transport.verify_protocol([4], tolerate_silent_minority=True)
        port = w.nodes[1].port
        w.nodes[1].close()
        back = _Relay("0" * 64, port=port)
        deadline = time.monotonic() + 30.0
        with pytest.raises(tt.TrunkProtocolMismatch, match="incompatible trunk protocol/profile") as caught:
            while time.monotonic() < deadline:
                w.transport._call_sharded(lambda stub: stub.TrunkHead(
                    pb.TrunkHeadRequest(run_id="r", fragment_id=1), timeout=5.0), what="read", fragment_id=1)
                time.sleep(0.2)
        assert getattr(caught.value, "fatal_protocol", False) is True      # the learner's workers end on it
    finally:
        if back is not None:
            back.close()
        w.close()


def test_without_the_key_one_silent_endpoint_ends_the_start_as_before(monkeypatch, caplog):
    w = _World(monkeypatch, n=3, silent=(2,), timeout_s=2.0)
    try:
        caplog.set_level(logging.WARNING, logger=tt.logger.name)
        with pytest.raises(grpc.RpcError) as caught:
            w.transport.verify_protocol([4])
        assert caught.value.code() in (grpc.StatusCode.UNAVAILABLE, grpc.StatusCode.DEADLINE_EXCEEDED)
        # (this test passes on the code before the key existed too: it pins what was there)
        assert getattr(w.transport, "_protocol_unverified", None) is None and not _lines(caplog, "TRUNK_PROTOCOL_CHECK")
        assert [w.nodes[0].asked, w.nodes[1].asked] == [1, 1]     # one after the other, in order
    finally:
        w.close()


def test_an_endpoint_left_out_is_not_asked_for_the_home_term_nor_handed_out(monkeypatch):
    """The endpoint that did not answer the check runs again, with another protocol, and says it is the home
    at a high term. Until it has passed the check its word is not taken: not for the home's term, not by
    the stub handed to callers outside the transport, not for the health read."""
    monkeypatch.setattr(tt, "PROTOCOL_RECHECK_EVERY_S", 600.0)      # the whole test lies before its next probe
    w = _World(monkeypatch, n=3, silent=(1,))
    back = None
    try:
        for node in (w.nodes[0], w.nodes[2]):
            node.is_home, node.term = True, 5
        w.transport.verify_protocol([4], tolerate_silent_minority=True)
        port = w.nodes[1].port
        w.nodes[1].close()
        back = _Relay("0" * 64, port=port, is_home=True, term=99)
        # the scene: the transport's own channel to that address answers again (the test asks it directly,
        # around the fence, until it does; a channel that has just failed waits before it connects again)
        probe = pb.TrunkHeadRequest(run_id="r", fragment_id=4)
        deadline = time.monotonic() + 40.0
        while True:
            try:
                assert w.transport._stubs._stub_for_endpoint(w.silent[0]).TrunkHead(probe, timeout=2.0).term == 99
                break
            except grpc.RpcError:
                assert time.monotonic() < deadline, "the relay that came back was never reached"
                time.sleep(0.3)
        back.asked = 0
        assert w.transport.home_term(4) == 5
        # the caller moves the cursor onto the endpoint that is left out: what is handed out is not it
        with w.transport._stubs._lock:
            w.transport._stubs._index = 1
        assert w.transport._stubs.current == w.silent[0]
        w.transport.stub().TrunkHead(pb.TrunkHeadRequest(run_id="r", fragment_id=4), timeout=5.0)
        assert w.transport._stubs.current != w.silent[0]
        with w.transport._stubs._lock:
            w.transport._stubs._index = 1
        tt.RelaySyncerTransport.home_round_periods(w.transport)
        assert back.asked == 0, "an endpoint that had not passed the check was asked"
        assert sorted(w.transport._protocol_unverified) == w.silent
    finally:
        if back is not None:
            back.close()
        w.close()


def test_without_a_fence_the_home_term_asks_every_endpoint_as_before(monkeypatch):
    """(Passes on the code before the fence reached ``home_term`` too: it pins what was there.)"""
    w = _World(monkeypatch, n=3)
    try:
        w.nodes[1].is_home, w.nodes[1].term = True, 9
        assert w.transport.home_term(4) == 9 and [node.asked for node in w.nodes] == [1, 1, 1]
        w.transport.verify_protocol([4], tolerate_silent_minority=True)       # every endpoint answers: no fence
        assert w.transport.home_term(4) == 9 and [node.asked for node in w.nodes] == [3, 3, 3]
    finally:
        w.close()


class _RecordingTransport:
    def __init__(self):
        self.calls: list = []

    def verify_protocol(self, fragment_ids, **kwargs):
        self.calls.append((tuple(fragment_ids), dict(kwargs)))


@pytest.mark.parametrize("sealed", [False, True])
def test_the_learner_asks_for_the_majority_check_only_when_the_run_seals_the_key(monkeypatch, sealed):
    monkeypatch.setenv("MESH_SUCCESSOR_PROFILE", successor.PROFILE)
    fields = TO.learner_fields({"outage": {KEY: True}} if sealed else {"outage": {"relay_loss_wait_s": 120}})
    assert fields == ({"start_relay_majority": True} if sealed else {})
    assert TO.learner_fields({}) == {} and TO.learner_fields({"outage": {KEY: False}}) == {}
    assert TL.LearnerConfig.__dataclass_fields__["start_relay_majority"].default is False
    transport = _RecordingTransport()
    this = SimpleNamespace(cfg=SimpleNamespace(start_relay_majority=bool(fields.get("start_relay_majority", False))),
                           transport=transport, fragment_ids=(4, 5), _slots=())
    TL.TrunkLearner._verify_protocol(this)
    assert transport.calls == [((4, 5), {"tolerate_silent_minority": True} if sealed else {})]
    assert this._protocol_verified is True
