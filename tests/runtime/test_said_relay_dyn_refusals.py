"""Audit 3.2 place 7: the relay's signed-request dispatcher.  A refusal was logged for five
services only; a refused DynJoin, DynHeartbeat, DynMembers, DynControl or DynRelayMembership
left no line, and an answer thrown away because its evaluation outlived the caller's deadline was
logged for one method only.  Now every answer that is not a success is counted by service, method
and status and said with the caller's address.  The dispatcher is the real one; refusals come
from its own request checks (the last case replaces the handler layer below the function under
test to produce a late answer)."""
from __future__ import annotations

import logging
import time

from mesh.runtime.backbone.dyn_service import DynDispatcher, HandlerResult
from mesh.runtime.said import parse_line
from mesh.runtime.said_hooks import said_snapshot
from mesh.wire.status import DynStatus as D


def _rows(caplog):
    return [r for r in (parse_line(rec.getMessage()) for rec in caplog.records) if r is not None]


def test_refused_and_expired_dyn_calls_are_said(caplog):
    dispatcher = DynDispatcher(max_concurrency=2, max_rpc_seconds=5.0)
    dispatcher.register_handler("DynJoin", "Join", lambda *args: None, max_body=1 << 20)
    dispatcher.context.authenticator = dispatcher.context.policy_view = object()
    dispatcher.start()
    try:
        with caplog.at_level(logging.WARNING, logger="mesh.runtime.backbone.dyn_service"):
            far = time.monotonic() + 30.0
            for _ in range(4):        # a join frame over the cap: refused by the dispatcher's own check
                out = dispatcher._safe_evaluate("DynJoin", "Join", b"x" * 70000, far, "198.51.100.7", None)
                assert out.status == D.RECORD_REJECTED
            out = dispatcher._safe_evaluate("DynHeartbeat", "Heartbeat", b"", far, "198.51.100.8", None)
            assert out.status == D.UNSUPPORTED_VERSION   # no such handler on this relay
            # an answer that came after the caller's deadline is thrown away
            dispatcher._evaluate = lambda *args, **kw: HandlerResult(D.OK)
            late = dispatcher._safe_evaluate("DynMembers", "Page", b"", time.monotonic() - 1.0, "198.51.100.9", None)
            assert late.status == D.RETRY_UNAVAILABLE
    finally:
        dispatcher.stop()
    rows = _rows(caplog)
    by = {r["reason"]: r for r in rows}
    join = [r for r in rows if r["reason"] == "DynJoin.Join:RECORD_REJECTED"]
    assert len(join) == 1 and join[0]["who"] == "198.51.100.7" and join[0]["role"] == "relay", rows
    assert by["DynHeartbeat.Heartbeat:UNSUPPORTED_VERSION"]["who"] == "198.51.100.8"
    expired = by["DynMembers.Page:evaluation_expired"]
    assert expired["kind"] == "stalled" and expired["who"] == "198.51.100.9" and "original_status=OK" in expired["detail"]
    snap = said_snapshot(dispatcher)["dyn"]
    assert snap["DynJoin.Join:RECORD_REJECTED"] == 4 and snap["DynMembers.Page:evaluation_expired"] == 1
