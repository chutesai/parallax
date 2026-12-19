"""Failing-first regression test for refusal_reason preservation across CpuGrantDispatch.

Without the fix in _RankGrantCalls.dispatch() (mesh/runtime/join_provider.py:1279) and
cpu_grant_dispatch.dispatch() (mesh/runtime/cpu_grant_dispatch.py:194), a remote
REFUSED_AUTH reply carrying refusal_reason=AUTH_LEASE_ABSENT_UNFENCED is:
  1. rejected with REFUSED_BINDING because set(result) == {'status', 'body'} forbids
     the 'refusal_reason' key returned by JoinProvider.request(), and
  2. on retry / catch stripped down to RefusalReason.UNSPECIFIED, preventing
     CanonFleetStream._can_retry_unfenced_auth() from retrying a transient unfenced
     auth-lease gap during Complete/Issue.
"""
from __future__ import annotations

import pytest

from mesh.data.trainer import Reply
from mesh.runtime.join_provider import RankGrantTransport, _RankGrantCalls
from mesh.wire import cbor
from mesh.wire.status import DynError, DynStatus as D, RefusalReason


def test_rank_grant_calls_dispatch_preserves_unfenced_auth_refusal_reason():
    def fake_request(op, body, *, deadline=None):
        assert op == "CpuGrantDispatch"
        return {
            "status": int(D.REFUSED_AUTH),
            "body": {},
            "refusal_reason": int(RefusalReason.AUTH_LEASE_ABSENT_UNFENCED),
        }

    transport = RankGrantTransport(
        fake_request,
        submit_budget_s=5.0,
        deadline_request=fake_request,
        cpu_issue=True,
    )
    calls = _RankGrantCalls(transport)
    ticket = calls.prepare_dispatch("Complete", {"range_id": "0" * 64, "part": 0, "tokens": 64})
    reply = calls.dispatch(ticket, recovering=False)
    assert isinstance(reply, Reply)
    assert reply.status == D.REFUSED_AUTH
    assert reply.refusal_reason == RefusalReason.AUTH_LEASE_ABSENT_UNFENCED


def test_rank_grant_calls_dispatch_rejects_unknown_extra_keys():
    def fake_request(op, body, *, deadline=None):
        return {
            "status": int(D.REFUSED_AUTH),
            "body": {},
            "unexpected": 123,
        }

    transport = RankGrantTransport(
        fake_request,
        submit_budget_s=5.0,
        deadline_request=fake_request,
        cpu_issue=True,
    )
    calls = _RankGrantCalls(transport)
    ticket = calls.prepare_dispatch("Complete", {"range_id": "0" * 64, "part": 0, "tokens": 64})
    with pytest.raises(DynError) as exc_info:
        calls.dispatch(ticket, recovering=False)
    assert exc_info.value.status == D.REFUSED_BINDING
