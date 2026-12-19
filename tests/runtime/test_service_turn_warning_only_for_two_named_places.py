"""Sealed ``relay_tier_policy.request_line``: an elected service's failed turn is ONE warning line only for the
two places it was made for, told by the place the exception is raised:

* the lease revoke of a retiring lead (``RelayRuntime._retire_lead``), ``AmbiguousCommit`` or
  ``StoreUnavailable``;
* a READ whose deadline passed before it was sent (the real store client, ``StoreUnavailable``).

Everything else in a turn stays the error with its traceback that the ladder's check f counts: an
``AmbiguousCommit`` anywhere else (a head, a grant, a projection row whose outcome is unknown), a mutation
that met its deadline, a store that cannot be reached, a subclass of either class.

Before the fix (the clause covered the whole turn of every elected service) the tests named
``..._stays_an_error`` fail: the line was a warning.
"""
from __future__ import annotations

import logging
import threading
import time

import pytest

from mesh.control.client import AmbiguousCommit, EtcdControlStore, StoreUnavailable
from mesh.runtime.backbone.dyn_relay import runtime as RT

SEALED = {"relay_tier_policy": {"v": 1, "request_line": {"v": 1, "trunk_reads_outside_the_line": True}}}
KEY = ("grants", "members-proj")


def _line(run_object, exc, caplog):
    """The service loop's clause as it is written: the exception is caught and handed to the runtime."""
    rt = object.__new__(RT.RelayRuntime)
    rt.ro = run_object
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger=RT.__name__):
        try:
            raise exc
        except (StoreUnavailable, AmbiguousCommit) as caught:
            rt._service_store_trouble(KEY, caught)
    return [r for r in caplog.records if r.name == RT.__name__]


class _Keeper:
    def stop(self, revoke=False):
        pass


class _Guard:
    lease_id = 7


class _Lead:
    guard = _Guard()
    keeper = _Keeper()
    lost = True


class _Cancel:
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


class _Store:
    def __init__(self, exc):
        self.exc = exc

    def request_cancellation(self, _ev):
        return _Cancel()

    def lease_revoke(self, _lease_id):
        raise self.exc


class _Election:
    def __init__(self, store):
        self.store = store

    def release(self, lead):
        from mesh.control import transactions as T  # noqa: F401  (the real outcome type)
        raise AssertionError("not reached in this test: the revoke error is raised first")


def _retire_raises(exc):
    """The REAL ``_retire_lead`` with a store whose lease revoke raises ``exc``; returns what it raises."""
    rt = object.__new__(RT.RelayRuntime)
    rt._lock = threading.RLock()
    rt._retiring_leaders = {}
    rt.leaders = {}
    rt.store = _Store(exc)
    with pytest.raises(type(exc)) as got:
        rt._retire_lead(KEY, _Election(rt.store), _Lead())
    return got.value


@pytest.mark.parametrize("exc", [
    AmbiguousCommit("http://127.0.0.1:1/v3/lease/revoke: [Errno 32] Broken pipe"),
    StoreUnavailable("http://127.0.0.1:1: connect refused"),
])
def test_sealed_the_lease_revoke_of_a_retiring_lead_is_one_warning_line(exc, caplog):
    raised = _retire_raises(exc)
    assert raised is exc and raised.request_line_place == "retiring_lead_lease_revoke"
    records = _line(SEALED, raised, caplog)
    assert [r.levelname for r in records] == ["WARNING"], [(r.levelname, r.getMessage()) for r in records]
    assert records[0].exc_info is None and "retiring_lead_lease_revoke" in records[0].getMessage()


def _real_client_read_past_its_deadline():
    store = EtcdControlStore(["http://127.0.0.1:1"])
    with pytest.raises(StoreUnavailable) as got:
        store._post("/v3/kv/range", {"key": "AA=="}, mutating=False, deadline=time.monotonic() - 1.0)
    return got.value


def test_sealed_a_read_that_met_its_deadline_before_it_was_sent_is_one_warning_line(caplog):
    exc = _real_client_read_past_its_deadline()
    assert "deadline reached before send" in str(exc) and exc.request_line_place == "store_read_deadline"
    records = _line(SEALED, exc, caplog)
    assert [r.levelname for r in records] == ["WARNING"], [(r.levelname, r.getMessage()) for r in records]
    assert records[0].exc_info is None and "store_read_deadline" in records[0].getMessage()


def _assert_error(records, exc):
    assert [r.levelname for r in records] == ["ERROR"], (exc, [(r.levelname, r.getMessage()) for r in records])
    assert records[0].exc_info is not None
    assert records[0].getMessage() == "dyn service grants/members-proj failed"


def test_sealed_an_ambiguous_commit_anywhere_else_in_a_turn_stays_an_error(caplog):
    # a head publication, a grant commit, a projection row: raised by the store client with no place mark
    for exc in (AmbiguousCommit("http://127.0.0.1:1/v3/kv/txn: [Errno 32] Broken pipe"),
                AmbiguousCommit("http://127.0.0.1:1/v3/kv/put: undecodable reply"),
                AmbiguousCommit("http://127.0.0.1:1/v3/lease/revoke: [Errno 32] Broken pipe")):   # a revoke NOT of a retiring lead
        _assert_error(_line(SEALED, exc, caplog), exc)


def test_sealed_a_mutation_that_met_its_deadline_stays_an_error(caplog):
    store = EtcdControlStore(["http://127.0.0.1:1"])
    with pytest.raises(StoreUnavailable) as got:
        store._post("/v3/kv/put", {"key": "AA==", "value": "AA=="}, mutating=True, deadline=time.monotonic() - 1.0)
    assert getattr(got.value, "request_line_place", None) is None
    _assert_error(_line(SEALED, got.value, caplog), got.value)


def test_sealed_a_read_that_failed_for_another_reason_stays_an_error(caplog):
    store = EtcdControlStore(["http://127.0.0.1:1"], timeout=0.5)
    with pytest.raises(StoreUnavailable) as got:
        store._post("/v3/kv/range", {"key": "AA=="}, mutating=False)      # connection refused, no deadline
    assert getattr(got.value, "request_line_place", None) is None
    _assert_error(_line(SEALED, got.value, caplog), got.value)


def test_sealed_a_subclass_is_not_downgraded_even_with_the_place_mark(caplog):
    class Later(AmbiguousCommit):
        pass

    class LaterUnavailable(StoreUnavailable):
        pass

    for exc, place in ((Later("x"), "retiring_lead_lease_revoke"), (LaterUnavailable("x"), "store_read_deadline"),
                       (AmbiguousCommit("x"), "store_read_deadline"), (AmbiguousCommit("x"), "somewhere_else")):
        exc.request_line_place = place
        _assert_error(_line(SEALED, exc, caplog), exc)


def test_without_the_key_both_named_places_are_the_error_they_were(caplog):
    no_key = {"relay_tier_policy": {"v": 1}}
    revoke = _retire_raises(AmbiguousCommit("http://127.0.0.1:1/v3/lease/revoke: [Errno 32] Broken pipe"))
    _assert_error(_line(no_key, revoke, caplog), revoke)
    read = _real_client_read_past_its_deadline()
    _assert_error(_line(no_key, read, caplog), read)
