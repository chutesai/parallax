"""Sealed relay_tier_policy.request_line: a handler that ends in the control store client's StoreUnavailable
answers RETRY_UNAVAILABLE (as before) and logs one warning line instead of an error with a traceback.

The REAL servicer's ``_safe_evaluate``. Before the fix the first test fails (an ERROR record with a traceback).
"""
from __future__ import annotations

import logging

from mesh.control.client import StoreError, StoreUnavailable
from mesh.runtime.backbone import dyn_service as DS
from mesh.wire.status import DynStatus as S

SEALED = {"relay_tier_policy": {"v": 1, "request_line": {"v": 1, "trunk_reads_outside_the_line": True}}}


def _servicer(run_object, exc):
    sv = object.__new__(DS.DynDispatcher) if hasattr(DS, "DynDispatcher") else None
    assert sv is not None, "the servicer class moved"
    sv._run_object = run_object
    sv.context = None

    def boom(*_a):
        raise exc

    sv._evaluate = boom
    return sv


def _call(sv, caplog):
    with caplog.at_level(logging.WARNING, logger=DS.__name__):
        out = sv._safe_evaluate("DynSession", "Heartbeat", b"", 1e18)
    # the operations lane counts every refusal in one more line of the same logger ("OPS_SAID ..."): its count,
    # not the refusal line whose level these tests are about (the same repair as the store outage test, 35cd1bf5b)
    return out, [r for r in caplog.records if r.name == DS.__name__ and not r.getMessage().startswith("OPS_SAID ")]


def test_sealed_a_store_request_that_was_not_served_is_one_warning_line(caplog):
    exc = StoreUnavailable("http://127.0.0.1:1: deadline reached before send")
    out, records = _call(_servicer(SEALED, exc), caplog)
    assert out.status == S.RETRY_UNAVAILABLE
    assert [r.levelname for r in records] == ["WARNING"], [(r.levelname, r.getMessage()) for r in records]
    assert records[0].exc_info is None and "deadline reached before send" in records[0].getMessage()


def test_without_the_key_the_line_is_the_error_it_was(caplog):
    exc = StoreUnavailable("http://127.0.0.1:1: deadline reached before send")
    out, records = _call(_servicer({"relay_tier_policy": {"v": 1}}, exc), caplog)
    assert out.status == S.RETRY_UNAVAILABLE
    assert [r.levelname for r in records] == ["ERROR"] and records[0].exc_info is not None


def test_sealed_any_other_failure_of_a_handler_is_still_an_error(caplog):
    for exc in (RuntimeError("bug"), StoreError("other store failure"), KeyError("x")):
        caplog.clear()
        out, records = _call(_servicer(SEALED, exc), caplog)
        assert out.status == S.RETRY_UNAVAILABLE
        assert [r.levelname for r in records] == ["ERROR"], (exc, [(r.levelname, r.getMessage()) for r in records])


def _service_line(run_object, exc, caplog):
    from mesh.runtime.backbone.dyn_relay import runtime as RT
    rt = object.__new__(RT.RelayRuntime)
    rt.ro = run_object
    with caplog.at_level(logging.WARNING, logger=RT.__name__):
        try:
            raise exc
        except Exception as caught:
            rt._service_store_trouble(("grants", "members-proj"), caught)
    return [r for r in caplog.records if r.name == RT.__name__ and not r.getMessage().startswith("OPS_SAID ")]


def test_sealed_an_elected_service_turn_that_met_a_broken_store_connection_is_one_warning_line(caplog):
    # Narrowed by the integration branch: only the two places named by their mark (the lease revoke of a
    # retiring lead; a read that met its deadline before it was sent) are one warning line; the real places
    # set the mark (tests/runtime/test_service_turn_warning_only_for_two_named_places.py).
    from mesh.control.client import AmbiguousCommit
    for exc, place in ((AmbiguousCommit("http://127.0.0.1:1/v3/lease/revoke: [Errno 32] Broken pipe"),
                        "retiring_lead_lease_revoke"),
                       (StoreUnavailable("http://127.0.0.1:1: deadline reached before send"),
                        "store_read_deadline")):
        exc.request_line_place = place
        caplog.clear()
        records = _service_line(SEALED, exc, caplog)
        assert [r.levelname for r in records] == ["WARNING"], [(r.levelname, r.getMessage()) for r in records]
        assert records[0].exc_info is None and "grants/members-proj" in records[0].getMessage()


def test_without_the_key_the_service_line_is_the_error_it_was(caplog):
    from mesh.control.client import AmbiguousCommit
    records = _service_line({"relay_tier_policy": {"v": 1}}, AmbiguousCommit("broken pipe"), caplog)
    assert [r.levelname for r in records] == ["ERROR"] and records[0].exc_info is not None
    assert records[0].getMessage() == "dyn service grants/members-proj failed"
