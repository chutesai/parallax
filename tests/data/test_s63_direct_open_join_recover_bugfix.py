"""Failing-first regression test: DurableAdmissionQueue.recover() under direct_open_join.

When open_admission + direct_open_join is active, learners bypass the R4 FIFO queue on Join.
If E(members) fails over to another relay while open-admitted learners are live,
DurableAdmissionQueue.recover() previously saw `live.keys() - reserved` non-empty and
raised RETRY_UNAVAILABLE ("membership has unaccounted reservations") forever, wedging
heartbeats, fencing, and grant settlement cluster-wide.
"""
from __future__ import annotations

from types import SimpleNamespace

from mesh.control.services.admission_queue import DurableAdmissionQueue


def test_direct_open_join_queue_recover_does_not_wedge_on_leader_failover() -> None:
    ro = {"v": 2, "open_admission": {"v": 1, "enabled": True}}

    class _FailStore:
        def range(self, *args, **kwargs):
            raise AssertionError("recover() should not scan/reject R4 reservations under direct_open_join")

    members = SimpleNamespace(
        store=_FailStore(),
        p=SimpleNamespace(key=lambda k: k),
        plan=SimpleNamespace(run_object=ro),
        admission_plan=None,
        admission_selection=None,
    )
    settings = SimpleNamespace(capacity=1024, queue_bound=128)
    q = DurableAdmissionQueue(members, settings)
    assert q._ready is False
    q.recover()
    assert q._ready is True
