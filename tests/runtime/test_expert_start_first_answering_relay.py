"""The expert adapter's first registration at start goes to a relay that answers
(sealed ``legacy_trunk_home.outage.start_relay_majority``).

Found on the start path beside the two failures the key was made for: the adapter registers with the FIRST
relay of the sealed list, which is the same relay for every learner, and its registration retries that one
relay for the whole outage budget (600 s by default) before the next relay is tried. A relay standing
still at the head of the list holds every new learner's expert lane that long. With the key the start
first finds which relays answer a connection (all at once, 3 s at most) and begins with the first that
does; without the key it begins with relay 0 as before, and nothing is probed.

Real here: gRPC servers on loopback and real channels; a relay that stands still is a listening TCP socket
that accepts connections and never answers; the adapter's own ``start`` (the Spark adapter's method).
Stand-ins: ``start`` runs on an object that carries only what it reads; its ``_failover_locked`` records
where it was told to begin instead of registering (no relay runtime, no model, no expert state here), so
that the registration itself, and the 600 s it can take, are NOT run or measured here.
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

from mesh.runtime import legacy_expert_binding as LEB

KEY = "start_relay_majority"


class _Hung:
    def __init__(self):
        self.sock = socket.socket()
        self.sock.bind(("127.0.0.1", 0))
        self.sock.listen(16)
        self.port = self.sock.getsockname()[1]

    def close(self):
        self.sock.close()


class _Relay:
    def __init__(self):
        self.server = grpc.server(futures.ThreadPoolExecutor(max_workers=1))
        self.port = self.server.add_insecure_port("127.0.0.1:0")
        self.server.start()

    def close(self):
        self.server.stop(0)


def _nodes(kinds: str):
    nodes = [_Hung() if kind == "h" else _Relay() for kind in kinds]
    return nodes, tuple(f"127.0.0.1:{node.port}" for node in nodes)


def _ro(sealed):
    outage = {} if sealed is None else {KEY: sealed}
    return {"trunk_authority": "legacy_home", "legacy_trunk_home": {"v": 1, "outage": outage}}


def _start(run_object, endpoints):
    """The Spark adapter's own start on an object that records where the first registration goes."""
    begun: list = []
    this = SimpleNamespace(
        _lock=threading.RLock(), _started=False, _stopped=False, endpoints=endpoints, _run_object=run_object,
        _failover_locked=lambda *, start_idx, attach_controller, reason: begun.append((start_idx, attach_controller, reason)),
        _poll_ownership_epoch=lambda step: None, _expert_lane=None)
    LEB.SparkLegacyExpertAdapter.start(this)
    return begun


@pytest.mark.parametrize("kinds,want", [("hrr", 1), ("hhr", 2), ("rhr", 0), ("rrr", 0), ("hrrhr", 1)])
def test_sealed_the_start_begins_with_the_first_relay_that_answers(caplog, kinds, want):
    nodes, endpoints = _nodes(kinds)
    try:
        caplog.set_level(logging.WARNING, logger=LEB.logger.name)
        began = time.monotonic()
        assert _start(_ro(True), endpoints) == [(want, True, "start")]
        assert time.monotonic() - began < LEB.EXPERT_START_PROBE_S + 3.0
        lines = [r.getMessage() for r in caplog.records if "LEGACY_EXPERT_START_SILENT_RELAYS" in r.getMessage()]
        assert len(lines) == (1 if want else 0)
        if want:
            assert all(endpoint in lines[0] for endpoint in endpoints[:want]) and endpoints[want] in lines[0]
    finally:
        for node in nodes:
            node.close()


def test_sealed_and_no_relay_answering_the_start_begins_where_it_always_did():
    nodes, endpoints = _nodes("hhh")
    try:
        assert _start(_ro(True), endpoints) == [(0, True, "start")]
    finally:
        for node in nodes:
            node.close()


@pytest.mark.parametrize("sealed", [None, False])
def test_not_sealed_the_start_begins_with_relay_0_and_probes_nothing(monkeypatch, sealed):
    """(Passes on the code before the key existed too: it pins what was there.)"""
    def never(*_a, **_k):
        raise AssertionError("a relay was probed for a run that does not seal the key")

    monkeypatch.setattr(LEB, "first_answering_endpoint", never, raising=False)
    nodes, endpoints = _nodes("hrr")
    try:
        assert _start(_ro(sealed), endpoints) == [(0, True, "start")]
        assert _start({}, endpoints) == [(0, True, "start")] and _start(None, endpoints) == [(0, True, "start")]
    finally:
        for node in nodes:
            node.close()


def test_one_endpoint_is_never_probed(monkeypatch):
    monkeypatch.setattr(LEB.threading, "Thread", lambda *a, **k: (_ for _ in ()).throw(AssertionError("probed")))
    assert LEB.first_answering_endpoint(["127.0.0.1:1"]) == 0 and LEB.first_answering_endpoint([]) == 0


# ----------------------------------------------------------------- the adapter of an Apple learner
def test_the_apple_adapter_connects_to_the_first_relay_that_answers_when_sealed(caplog):
    """That adapter connects once, in its constructor, and has no failover at start. Its constructor
    cannot run here (it builds the model's adapters with the Apple array library, which this test
    neither imports nor runs): the choice it makes is the function tested here, and that the constructor
    makes it with the sealed run object and its own endpoint list is read from its source."""
    import inspect
    import sys

    nodes, endpoints = _nodes("hrr")
    try:
        caplog.set_level(logging.WARNING, logger=LEB.logger.name)
        assert LEB._start_endpoint_index(_ro(True), endpoints) == 1
        assert LEB._start_endpoint_index(_ro(False), endpoints) == 0
        assert LEB._start_endpoint_index(_ro(None), endpoints) == 0 and LEB._start_endpoint_index(None, endpoints) == 0
        assert len([r for r in caplog.records if "LEGACY_EXPERT_START_SILENT_RELAYS" in r.getMessage()]) == 1
    finally:
        for node in nodes:
            node.close()
    source = inspect.getsource(LEB.MLXLegacyExpertAdapter.__init__)
    assert "self.active_endpoint: str = self.endpoints[_start_endpoint_index(self._run_object, self.endpoints)]" in source
    assert source.index("self._run_object") < source.index("_start_endpoint_index(")
    assert "endpoint=str(self.active_endpoint)," in source[source.index("_start_endpoint_index("):]
    assert not any(name == "mlx" or name.startswith("mlx.") for name in sys.modules), "this test must not load it"
