"""Failing-first regression test for inc=2 rejoin projection lag in mesh.data.grants._auth.

When a participant rejoins as inc=2 after a crash, members/0 already records (pid, inc=2)
as live, unfenced, and training_entitled before grants/members-proj updates grants/0's
pterm/<pid> from inc=1 to inc=2 and projects auth/<pid>/2. During that brief lag,
GrantService._auth must classify the refusal as AUTH_LEASE_ABSENT_UNFENCED (when
is_live_unfenced_member_session confirms (pid, inc=2) is live and unfenced in members/0),
rather than returning an unretryable plain REFUSED_AUTH that kills the rejoined rank.
"""
from __future__ import annotations

import unittest
from types import SimpleNamespace
from unittest import mock

from mesh.control import members as M, schema as S
from mesh.data.grants import DataAuthority
from mesh.wire.status import DynError, DynStatus as D, RefusalReason


class _FakeReads:
    def __init__(self, decoded: dict, rows: dict):
        self._decoded = decoded
        self._rows = rows

    def decoded(self, key, _schema):
        return self._decoded.get(key)

    def get(self, key):
        return self._rows.get(key)


class GrantsRejoinProjectionLagTest(unittest.TestCase):
    def _make_svc(self) -> DataAuthority:
        svc = object.__new__(DataAuthority)
        svc.ro = {"v": 2}
        svc.p = S.Partition("0" * 32, "grants")
        svc.store = object()
        svc.clock = lambda: 1_700_000_000_000
        svc.native_execution = object()
        return svc

    def test_rejoin_inc2_with_stale_inc1_pterm_reports_unfenced_auth_lag(self) -> None:
        svc = self._make_svc()
        pid = "ab" * 32
        ak, pk, fk = svc._auth_keys(pid, 2)
        stale_pt = {
            "participant_id": pid,
            "incarnation": 1,
            "participant_term": 1,
            "status": "live",
            "role": "trainer",
            "effect_scope": "participant",
        }
        reads = _FakeReads(decoded={ak: None, pk: stale_pt}, rows={fk: None})
        tx = SimpleNamespace()
        with mock.patch("mesh.control.projection.is_live_unfenced_member_session", return_value=True):
            with self.assertRaises(DynError) as cm:
                svc._auth(tx, reads, pid, 2)
        self.assertEqual(cm.exception.status, D.REFUSED_AUTH)
        self.assertEqual(cm.exception.refusal_reason, RefusalReason.AUTH_LEASE_ABSENT_UNFENCED)

    def test_fenced_inc2_still_fails_closed_without_unfenced_reason(self) -> None:
        svc = self._make_svc()
        pid = "cd" * 32
        ak, pk, fk = svc._auth_keys(pid, 2)
        reads = _FakeReads(decoded={ak: None, pk: None}, rows={fk: SimpleNamespace(value=b"fenced")})
        tx = SimpleNamespace()
        with mock.patch("mesh.control.projection.is_live_unfenced_member_session", return_value=True):
            with self.assertRaises(DynError) as cm:
                svc._auth(tx, reads, pid, 2)
        self.assertEqual(cm.exception.status, D.REFUSED_AUTH)
        self.assertEqual(cm.exception.refusal_reason, RefusalReason.UNSPECIFIED)


if __name__ == "__main__":
    unittest.main()
