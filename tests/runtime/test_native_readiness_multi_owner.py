"""Failing-first regression tests for NativeReadinessSources strict default and sealed opt-in.

Strict 589306942 parity:
  - By default (and regardless of environment variables), _session_matches_projection
    MUST enforce exact session_digest, heartbeat_seq, and fresh_until equality.
  - Monotonic heartbeat-ahead relaxation is allowed ONLY when explicitly enabled by the
    sealed RunObject parameter ``native_ready_groups.allow_hb_advance = True``.
  - _compact_holder_guards stays well below Txn.max_ops (100) for N > 2 owners.
"""
from __future__ import annotations

import os
import unittest
from unittest import mock

from mesh.runtime.native_readiness import (
    _compact_holder_guards,
    _session_matches_projection,
)
from mesh.wire import ids
from mesh.wire.status import DynError, DynStatus as D


class NativeReadinessMultiOwnerTest(unittest.TestCase):
    def _pair(self, *, sess_hb: int, proj_hb: int, sess_fresh: int, proj_fresh: int, pid: str = "a" * 64):
        raw_sess = f"sess-{pid}-{sess_hb}-{sess_fresh}".encode()
        session = {
            "participant_id": pid,
            "incarnation": 1,
            "lease_id": "42",
            "heartbeat_seq": sess_hb,
            "fresh_until": sess_fresh,
        }
        projection = {
            "participant_id": pid,
            "incarnation": 1,
            "participant_term": 1,
            "status": "live",
            "role": "trainer",
            "effect_scope": "participant",
            "session_digest": ids.sha256(raw_sess) if sess_hb == proj_hb else bytes(32),
            "heartbeat_seq": proj_hb,
            "fresh_until": proj_fresh,
        }
        return raw_sess, session, projection

    def test_default_strict_refuses_mismatched_heartbeat_even_when_fresh(self) -> None:
        now_ms = 1_000_000
        raw_sess, session, projection = self._pair(
            sess_hb=38, proj_hb=37, sess_fresh=now_ms + 30_000, proj_fresh=now_ms + 20_000
        )
        # Default (no sealed parameter) must refuse strictly like 589306942,
        # and env var MESH_NATIVE_READINESS_STRICT_HB=0 must NOT relax it.
        with mock.patch.dict(os.environ, {"MESH_NATIVE_READINESS_STRICT_HB": "0"}, clear=False):
            with self.assertRaises(DynError) as cm:
                _session_matches_projection(
                    raw_sess=raw_sess,
                    session=session,
                    projection=projection,
                    pid="a" * 64,
                    inc=1,
                    member_term=1,
                    now_ms=now_ms,
                )
        self.assertEqual(cm.exception.status, D.REFUSED_AUTH)

    def test_default_strict_accepts_exact_match(self) -> None:
        now_ms = 1_000_000
        raw_sess, session, projection = self._pair(
            sess_hb=38, proj_hb=38, sess_fresh=now_ms + 30_000, proj_fresh=now_ms + 30_000
        )
        _session_matches_projection(
            raw_sess=raw_sess,
            session=session,
            projection=projection,
            pid="a" * 64,
            inc=1,
            member_term=1,
            now_ms=now_ms,
        )

    def test_sealed_allow_hb_advance_accepts_monotonic_fresh_and_still_refuses_bad_cases(self) -> None:
        now_ms = 1_000_000
        sealed_run = {"native_ready_groups": {"v": 1, "mode": "original-native-ready-groups-v1", "allow_hb_advance": True}}
        raw_sess, session, projection = self._pair(
            sess_hb=38, proj_hb=37, sess_fresh=now_ms + 30_000, proj_fresh=now_ms + 20_000
        )
        _session_matches_projection(
            raw_sess=raw_sess,
            session=session,
            projection=projection,
            pid="a" * 64,
            inc=1,
            member_term=1,
            now_ms=now_ms,
            run_object=sealed_run,
        )

        # Regressed session heartbeat (< projection) must be refused even with sealed flag.
        raw_sess_r, session_r, projection_r = self._pair(
            sess_hb=36, proj_hb=37, sess_fresh=now_ms + 30_000, proj_fresh=now_ms + 20_000
        )
        with self.assertRaises(DynError) as cm:
            _session_matches_projection(
                raw_sess=raw_sess_r, session=session_r, projection=projection_r,
                pid="a" * 64, inc=1, member_term=1, now_ms=now_ms, run_object=sealed_run,
            )
        self.assertEqual(cm.exception.status, D.REFUSED_AUTH)

        # Expired projection (proj_fresh <= now_ms) must be refused.
        raw_sess2, session2, projection2 = self._pair(
            sess_hb=38, proj_hb=37, sess_fresh=now_ms + 30_000, proj_fresh=now_ms - 1
        )
        with self.assertRaises(DynError) as cm2:
            _session_matches_projection(
                raw_sess=raw_sess2, session=session2, projection=projection2,
                pid="a" * 64, inc=1, member_term=1, now_ms=now_ms, run_object=sealed_run,
            )
        self.assertEqual(cm2.exception.status, D.REFUSED_AUTH)

        # Equal heartbeat_seq with mismatched session_digest must still be refused.
        raw_sess3, session3, projection3 = self._pair(
            sess_hb=38, proj_hb=38, sess_fresh=now_ms + 30_000, proj_fresh=now_ms + 30_000
        )
        projection3["session_digest"] = bytes([7]) * 32
        with self.assertRaises(DynError) as cm3:
            _session_matches_projection(
                raw_sess=raw_sess3, session=session3, projection=projection3,
                pid="a" * 64, inc=1, member_term=1, now_ms=now_ms, run_object=sealed_run,
            )
        self.assertEqual(cm3.exception.status, D.REFUSED_AUTH)

    def test_compact_holder_guards_stay_well_below_100_ops_for_6_and_32_owners(self) -> None:
        from mesh.control import schema as S
        from mesh.control.client import Cmp

        run_id = "11" * 16
        own = S.Partition(run_id, "ownership")
        mem = S.Partition(run_id, "members")
        for n in (6, 32):
            lease_cmps = [
                Cmp(mem.key(f"sess/{i:064x}"), "LEASE", "EQUAL", 100 + i)
                for i in range(n)
            ] + [
                Cmp(own.key(f"auth/{i:064x}/1"), "LEASE", "EQUAL", 200 + i)
                for i in range(n)
            ]
            guards = _compact_holder_guards(own, mem, revision=500, holder_leases=lease_cmps)
            self.assertEqual(len(guards), 12 + 2 * n)
            if n == 6:
                self.assertLess(len(guards), 40)


if __name__ == "__main__":
    unittest.main()
