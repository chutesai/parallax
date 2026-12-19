"""Failing-first regression test for S82: GrpcGrantTransport must re-sign with fresh learner_proof on retry.

Previously, GrpcGrantTransport._pending was keyed only by (method, logical_raw) without checking
whether learner_proof_provider() returned a newer proof after heartbeat/relay failover, causing
retries after REFUSED_AUTH/REFUSED_TERM to resend the dead/expired learner_proof forever.
"""
from __future__ import annotations

from types import SimpleNamespace

from mesh.data.trainer import GrpcGrantTransport
from mesh.wire import cbor
from mesh.wire.status import DynStatus as D


def test_grpc_grant_transport_resigns_when_learner_proof_refreshes():
    proofs = [b"expired-proof-v1"]
    sent_bodies = []

    class _FakeStub:
        def Complete(self, req, timeout=None):
            sent_bodies.append(cbor.decode(req.body))
            if sent_bodies[-1].get("learner_proof") == b"expired-proof-v1":
                return SimpleNamespace(status=int(D.REFUSED_AUTH), body=b"", refusal_reason=0)
            return SimpleNamespace(status=int(D.OK), body=b"", refusal_reason=0)

    sign_calls = []

    def _fake_sign(method, raw, **kw):
        sign_calls.append(raw)
        return b"sig-" + str(len(sign_calls)).encode()

    gt = GrpcGrantTransport.__new__(GrpcGrantTransport)
    import threading
    from mesh.runtime.backbone import dyn_pb2 as pb
    import grpc

    gt._grpc = grpc
    gt._pb = pb
    gt.stub = _FakeStub()
    gt.sign = _fake_sign
    gt.timeout = 5.0
    gt.version = 1
    gt.learner_proof_provider = lambda: proofs[0]
    gt._pending = {}
    gt._lock = threading.Lock()

    body = {"range_id": "a" * 32, "part": 0, "tokens": 32768, "payload_hash": b"\x01" * 32}

    # Attempt 1: sends expired-proof-v1 -> REFUSED_AUTH
    r1 = gt("Complete", body)
    assert r1.status == D.REFUSED_AUTH
    assert sent_bodies[-1]["learner_proof"] == b"expired-proof-v1"

    # Learner refreshes session proof via heartbeat / relay failover
    proofs[0] = b"fresh-proof-v2"

    # Attempt 2 (retry same logical Complete): MUST attach fresh-proof-v2 and succeed!
    r2 = gt("Complete", body)
    assert r2.status == D.OK, f"expected OK with refreshed proof, got {r2.status} (sent {sent_bodies[-1]})"
    assert sent_bodies[-1]["learner_proof"] == b"fresh-proof-v2"
    assert len(sign_calls) == 2
