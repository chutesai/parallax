"""Failing-first regression test for _CpuDispatchTransport preserving refusal_reason.

On the integrate lane, join_provider.py:716 includes 'refusal_reason' in the
CpuGrantDispatch reply dict whenever reply.refusal_reason != 0, but
join_provider.py:1281 rejects any key set other than {'status', 'body'} with
REFUSED_BINDING, crashing ranks during transient UNFENCED_AUTH_REFRESH refusals.
"""
from __future__ import annotations

from types import SimpleNamespace

from mesh.runtime.join_provider import _RankGrantCalls
from mesh.wire.status import DynStatus as D, RefusalReason


def test_cpu_grant_dispatch_preserves_refusal_reason():
    def fake_request(op, body):
        assert op == "CpuGrantDispatch"
        return {
            "status": int(D.REFUSED_AUTH),
            "body": {},
            "refusal_reason": int(RefusalReason.AUTH_LEASE_ABSENT_UNFENCED),
        }

    inner = SimpleNamespace(_deadline_request=None, _request=fake_request)
    transport = _RankGrantCalls(inner)
    reply = transport.dispatch({"method": "Issue", "raw": b"x", "end_ns": 1, "boot": b"b"}, recovering=False)
    assert reply.status == D.REFUSED_AUTH
    assert reply.body == {}
    assert reply.refusal_reason == RefusalReason.AUTH_LEASE_ABSENT_UNFENCED
