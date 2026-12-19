"""Failing-first test for the bug that killed a real learner at update 33 (a hardware run, 17:18:56Z).

Sequence on real hardware (spark-1-dyn, incarnation 3, admitted through open admission):
  17:18:51.002  relay refuses a grant Issue: HEAD_BELOW_FLOOR "native grant requires the
                original committed current head" (the relay had not yet adopted the head
                another relay had just committed; publishes take 3.5-4.5 s at this shape)
  17:18:51.015  the learner is told UNKNOWN_COMMIT
  17:18:56.119  its recovery read of the original receipt is refused REFUSED_AUTH ->
                CANON_PRODUCER_FAULT -> step failed -> supervisor RANK_FAILED, exit 37

The recovery read (``read_grant_cut``) requires a Tier-1 session row ``sess/<pid>`` under
open admission.  A learner-tier (Tier-2) member never has one: its session is
``learner-session/<pid>``, held by a relay.  So the one designed way out of UNKNOWN_COMMIT
was closed to every admitted learner, and the first ambiguous grant killed it.

For a learner-tier run the read must not demand the Tier-1 row.  Everything else stays:
the current signed view check, the signed admission record check (not revoked, this key,
this incarnation), the fence check and the current-head check.
"""
from __future__ import annotations

import time
from types import SimpleNamespace

import pytest

import mesh.runtime.fleet_native_grant_reads as ngr
from mesh.control import learner_tier as LT, open_admission as OA
from mesh.runtime.committed_reads import ReadBudget
from mesh.wire.status import DynError, DynStatus as D

PID = "3622a337442b99b866c59d1d303a83bfeeb75449bb0b6800b8cbc65bc8dc7fcf"
INC = 3
RUN = {"run_id": "r", "marker": "open-admission-learner-tier"}


class _Store:
    def __init__(self):
        self.asked = []

    def get(self, key, *, revision=None):
        self.asked.append(key)
        return None, 1  # a Tier-2 learner has no sess/<pid> row


class _AdmitReader:
    def __init__(self, *, admitted=True):
        self.store = _Store()
        self.partition = SimpleNamespace(key=lambda suffix: "/r/members/0/" + suffix)
        self.verified = []
        self._admitted = admitted

    def verify_participant(self, pid, inc=None, **kwargs):
        if not self._admitted:
            raise DynError(D.REFUSED_AUTH, "admission revoked")
        self.verified.append((pid, inc, kwargs.get("node_pubkey")))
        return {}, b""


class _Cut:
    def __init__(self, reader):
        self._run = RUN
        self._head = {"time_unix_ms": 1}
        self._open_admission_reader = reader
        self.calls = []

    def _source(self, domain, partition):
        self.calls.append(("source", domain, partition))

    def _participant_fences(self):
        self.calls.append("fences")

    def _check_current(self):
        self.calls.append("current")


def _fleet(cut, checks):
    learner = SimpleNamespace(
        run_object=RUN, pid=PID, inc=INC,
        identity=SimpleNamespace(node_pubkey=b"k" * 32),
        _check=lambda: checks.append("view"),
    )
    return SimpleNamespace(learner=learner, reads=SimpleNamespace(cut=lambda **kw: cut))


@pytest.fixture
def tier_run(monkeypatch):
    monkeypatch.setattr(ngr, "validate", lambda ro: None)
    monkeypatch.setattr(ngr.S, "RUN_OBJECTS", SimpleNamespace(encode=lambda ro: repr(sorted(ro.items())).encode()))
    monkeypatch.setattr(OA, "is_enabled", lambda ro: True)
    monkeypatch.setattr(OA, "light_heads_enabled", lambda ro: True)
    monkeypatch.setattr(LT, "is_enabled", lambda ro: True)


def test_tier_learner_receipt_read_does_not_need_a_tier1_session_row(tier_run):
    reader = _AdmitReader()
    cut = _Cut(reader)
    checks: list[str] = []
    got = ngr.read_grant_cut(_fleet(cut, checks), ReadBudget(time.monotonic() + 30.0, None), qualify=True)
    assert got is cut
    assert checks == ["view"], "the current signed view must still be checked"
    assert reader.verified == [(PID, INC, b"k" * 32)], "the signed admission record must still be checked"
    assert "fences" in cut.calls and "current" in cut.calls


def test_tier_learner_with_revoked_admission_is_still_refused(tier_run):
    reader = _AdmitReader(admitted=False)
    cut = _Cut(reader)
    with pytest.raises(DynError) as err:
        ngr.read_grant_cut(_fleet(cut, []), ReadBudget(time.monotonic() + 30.0, None), qualify=True)
    assert err.value.status == D.REFUSED_AUTH


def test_tier1_open_admission_member_still_needs_its_session_row(tier_run, monkeypatch):
    monkeypatch.setattr(LT, "is_enabled", lambda ro: False)
    reader = _AdmitReader()
    cut = _Cut(reader)
    with pytest.raises(DynError) as err:
        ngr.read_grant_cut(_fleet(cut, []), ReadBudget(time.monotonic() + 30.0, None), qualify=True)
    assert err.value.status == D.REFUSED_AUTH


def test_refused_grant_operations_are_logged_by_the_rank_bridge():
    """The refusal that ended the learner left no trace of which check refused."""
    from mesh.node_supervisor import rank_bridge

    for op in ("Issue", "IssueReceipt", "Complete", "CompleteReceipt", "CpuGrantDispatch"):
        assert op in rank_bridge._LOGGED_REFUSAL_OPERATIONS
    assert "NativeBootstrap" in rank_bridge._LOGGED_REFUSAL_OPERATIONS  # unchanged set kept
