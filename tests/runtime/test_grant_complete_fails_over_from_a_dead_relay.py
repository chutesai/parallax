"""The synthetic learner's grant Complete against a relay that is down (1,024 rung: one whole join over 60 s).

Seen in the scale lane's rung a94b8a871_q2_n1024: learner sim-0104 held a grant issued by relay 3 at the second
relay 3 (the grant shard leader) was killed. Its Complete was answered eight times with UNKNOWN_COMMIT (the
transport's word for "the relay gave no answer") over 72 s: it asked the SAME dead relay every time, although
eleven others were up; an Issue in the same state moves to the next relay.

The transport here is the real ``GrpcGrantTransport`` over real gRPC channels: one address with nothing
listening (the killed relay) and one real gRPC server answering Complete.
"""
from __future__ import annotations

import random
import socket
import threading
from collections import Counter
from concurrent import futures
from types import SimpleNamespace

import grpc
import pytest

from mesh.data.trainer import GrpcGrantTransport
from mesh.participant.backends.synthetic import learner as L
from mesh.runtime.backbone import dyn_pb2 as pb, dyn_pb2_grpc
from mesh.wire.status import DynStatus as D


def _free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


class _Grant(dyn_pb2_grpc.DynGrantServicer):
    def __init__(self):
        self.completes = 0

    def Complete(self, request, context):
        self.completes += 1
        return pb.StatusReply(status=int(D.OK))


@pytest.mark.parametrize("sealed", [True, False])
def test_a_complete_that_gets_no_answer_from_its_relay_is_asked_of_the_next_relay(monkeypatch, sealed):
    """With the grant runtime block sealed (the retry rule's own switch) the learner moves on; without it the
    learner asks its own relay alone, as before (the default path is unchanged)."""
    servicer = _Grant()
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=2))
    dyn_pb2_grpc.add_DynGrantServicer_to_server(servicer, server)
    live_port = server.add_insecure_port("127.0.0.1:0")
    server.start()
    dead = f"127.0.0.1:{_free_port()}"          # nothing listens: the killed relay
    live = f"127.0.0.1:{live_port}"
    channels = []

    def channel(ep, **_kw):
        ch = grpc.insecure_channel(ep)
        channels.append(ch)
        return ch

    import mesh.runtime.backbone.tls as tls
    monkeypatch.setattr(tls, "make_grpc_channel", channel)
    try:
        ln = object.__new__(L.SyntheticLearner)
        ln.endpoints = SimpleNamespace(trunk_relays=[dead, live], canon_urls=[])
        ln.behavior = SimpleNamespace(enable_corpus=False)
        ln.telemetry = SimpleNamespace(refusals_by_status=Counter(), grant_parts_completed=0, grants_completed=0,
                                       grant_completion_times_s=[], errors=[], steps=0)
        ln.stop_event = threading.Event()
        ln._worker_t0 = 0.0
        from mesh.participant import grant_retry as _GR
        # sealed: the retry rule's object (1 to 2 s before the second try); not sealed: 0.25 s per attempt
        ln._grant_policy = _GR.IssueRetry(random.Random(2)) if sealed else None
        ln._grant_complete_rng = random.Random(1)
        ln._learner_client = None
        ln._signer = SimpleNamespace(sign=lambda method, raw, **kw: b"auth")
        ln._maybe_heartbeat = lambda force=False: None
        ln._grant_relay_idx = 0
        ln._grant_channel = channel(dead)
        ln._grant_transport = GrpcGrantTransport(ln._grant_channel, ln._signer.sign, timeout_s=2.0)
        grant = {"range_id": "r1", "visit_interval": {"kind": "canon_range", "member": "m", "block_indices": [0],
                                                       "part_tokens": [4096]}}
        if not sealed:
            # the default path: stop the learner after a few tries and see that it never left its relay
            stopper = threading.Timer(3.0, ln.stop_event.set)
            stopper.start()
            try:
                done = ln._verify_and_complete_grant(grant)
            finally:
                stopper.cancel()
            assert done is False and servicer.completes == 0 and ln._grant_relay_idx == 0
            assert ln.telemetry.refusals_by_status["grant_complete:UNKNOWN_COMMIT"] >= 2
            return
        done = ln._verify_and_complete_grant(grant)
        assert ln.telemetry.refusals_by_status["grant_complete:UNKNOWN_COMMIT"] >= 1     # the dead relay
        assert done is True and servicer.completes == 1, (
            "the Complete stayed on the relay that does not answer: %r" % dict(ln.telemetry.refusals_by_status))
        assert ln._grant_relay_idx == 1
        assert ln.telemetry.refusals_by_status["grant_complete:UNKNOWN_COMMIT"] == 1, "one try at the dead relay, then the next"
    finally:
        server.stop(0)
        for ch in channels:
            ch.close()
