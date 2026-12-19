"""Failing-first test: RunObject timing schema must refuse T_hb_max > T_stale."""
from __future__ import annotations

import unittest

from mesh.control import schema as S
from mesh.wire.status import DynError, DynStatus as D


def _base_timing() -> dict[str, int]:
    return {
        "T_hb": 10_000,
        "T_hb_max": 30_000,
        "T_rank": 60_000,
        "T_coll": 120_000,
        "session_ttl": 600_000,
        "T_reconnect": 180_000,
        "T_seal": 180_000,
        "T_ready": 300_000,
        "T_stale": 60_000,
        "max_skew": 5_000,
        "T_observe": 15_000,
        "T_open_max": 600_000,
    }


class TestTimingSchemaTHbMaxLeTStale(unittest.TestCase):
    def test_production_30s_t_hb_max_under_60s_t_stale_accepted(self) -> None:
        S._timing_check(_base_timing())

    def test_t_hb_max_equal_t_stale_accepted(self) -> None:
        t = _base_timing()
        t["T_hb_max"] = 50_000
        t["T_stale"] = 50_000
        S._timing_check(t)

    def test_t_hb_max_above_t_stale_refused(self) -> None:
        t = _base_timing()
        t["T_hb_max"] = 120_000
        t["T_rank"] = 180_000
        t["T_coll"] = 240_000
        t["T_stale"] = 60_000
        with self.assertRaises(DynError) as cm:
            S._timing_check(t)
        self.assertEqual(cm.exception.status, D.RECORD_REJECTED)
        self.assertIn("T_stale", str(cm.exception))


if __name__ == "__main__":
    unittest.main()
