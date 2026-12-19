"""Failing-first regression test for GrpcGrantTransport stale learner_proof cache on definite refusal.

When DynGrant.Issue/Complete returns a definite refusal (e.g. REFUSED_LEAD, REFUSED_AUTH,
REFUSED_TERM, RATE_LIMITED), the relay did NOT commit the mutation. GrpcGrantTransport MUST
evict its cached wire request so the next retry picks up a refreshed learner_proof from
learner_proof_provider() instead of re-sending an expired proof forever.
"""
from __future__ import annotations

import unittest
from types import SimpleNamespace

from mesh.data.trainer import GrpcGrantTransport
from mesh.wire import cbor, envelope
from mesh.wire.status import DynStatus as D
from nacl.signing import SigningKey


class _FakeGrantStub:
    def __init__(self, statuses: list[D]) -> None:
        self._statuses = list(statuses)
        self.seen_proofs: list[bytes | None] = []
        self.seen_seqs: list[int] = []

    def Issue(self, req, timeout=None):
        body = cbor.decode(req.body)
        self.seen_proofs.append(body.get("learner_proof"))
        auth_body = envelope.open_envelope(req.signed_rpc_auth)["_body"]
        self.seen_seqs.append(int(auth_body["sequence"]))
        st = self._statuses.pop(0)
        return SimpleNamespace(status=int(st), body=(cbor.encode({"range_id": "a" * 32}) if st == D.OK else b""), refusal_reason=0)


class TestGrpcGrantTransportProofRefresh(unittest.TestCase):
    def test_definite_refusal_evicts_pending_and_picks_up_fresh_learner_proof(self) -> None:
        sk = SigningKey.generate()
        seed = bytes(sk)
        seq_box = [0]
        forgotten: list[tuple[str, int]] = []

        class _FakeSigner:
            def sign(self, method: str, raw: bytes, **options) -> bytes:
                seq_box[0] += 1
                return envelope.sign("rpc-auth", {"method": method, "sequence": seq_box[0], "body_len": len(raw)}, seed)

            def forget_reply(self, method: str, seq: int, **options) -> None:
                forgotten.append((method, int(seq)))

        signer = _FakeSigner()
        proofs = [b"proof-v1-expiring", b"proof-v2-fresh", b"proof-v3-fresher"]
        idx = [0]

        def proof_provider() -> bytes:
            p = proofs[min(idx[0], len(proofs) - 1)]
            idx[0] += 1
            return p

        stub = _FakeGrantStub([D.REFUSED_LEAD, D.REFUSED_AUTH, D.OK])
        # Build transport without needing a real gRPC channel
        t = GrpcGrantTransport.__new__(GrpcGrantTransport)
        from mesh.runtime.backbone import dyn_pb2 as pb
        import grpc
        import threading
        t._grpc = grpc
        t._pb = pb
        t.stub = stub
        t.sign = signer.sign
        t.timeout = 5.0
        t.version = 1
        t.learner_proof_provider = proof_provider
        t._pending = {}
        t._lock = threading.Lock()

        req = {"participant_id": "a" * 64, "incarnation": 1, "request_seq": 1}
        r1 = t("Issue", req)
        self.assertEqual(r1.status, D.REFUSED_LEAD)
        r2 = t("Issue", req)
        self.assertEqual(r2.status, D.REFUSED_AUTH)
        r3 = t("Issue", req)
        self.assertEqual(r3.status, D.OK)

        # Every retry after a definite refusal MUST have used the refreshed proof
        self.assertEqual(stub.seen_proofs, [b"proof-v1-expiring", b"proof-v2-fresh", b"proof-v3-fresher"])
        self.assertEqual(len(set(stub.seen_seqs)), 3)
        self.assertEqual(len(forgotten), 2)


if __name__ == "__main__":
    unittest.main()
