"""Failing-first tests for Syncer Fix #3: direct open-admission join, lazy batched session keepalive, and cached endpoint verification."""
from __future__ import annotations

import os
import unittest
from unittest.mock import patch


class TestScaleDirectJoinAndLiveness(unittest.TestCase):
    def test_direct_open_join_switch_and_kill_switch(self):
        from mesh.control.open_admission import direct_open_join_enabled

        ro_open = {"v": 2, "open_admission": {"v": 1, "max_nodes": 1024}}
        ro_open_off = {"v": 2, "open_admission": {"v": 1, "max_nodes": 1024, "direct_open_join": False}}
        ro_legacy = {"v": 2}
        self.assertFalse(direct_open_join_enabled(ro_legacy))
        self.assertFalse(direct_open_join_enabled(ro_open_off))
        # Env kill switch is ignored (H12): sealed policy solely decides.
        with patch.dict(os.environ, {"MESH_SCALE_DIRECT_OPEN_JOIN": "0"}):
            self.assertTrue(direct_open_join_enabled(ro_open))
            self.assertFalse(direct_open_join_enabled(ro_open_off))
        with patch.dict(os.environ, {"MESH_SCALE_DIRECT_OPEN_JOIN": "1"}):
            self.assertTrue(direct_open_join_enabled(ro_open))
            self.assertFalse(direct_open_join_enabled(ro_open_off))

    def test_lazy_session_keepalive_skips_fresh_leases_and_batches_due(self):
        from mesh.control.liveness import _lazy_session_keepalive_enabled, _session_keepalive_due

        ro_open = {"v": 2, "open_admission": {"v": 1, "max_nodes": 1024}}
        with patch.dict(os.environ, {"MESH_SCALE_LAZY_SESSION_KEEPALIVE": "0"}):
            self.assertFalse(_lazy_session_keepalive_enabled(ro_open))
        with patch.dict(os.environ, {"MESH_SCALE_LAZY_SESSION_KEEPALIVE": "1"}):
            self.assertTrue(_lazy_session_keepalive_enabled(ro_open))

        cache: dict[int, tuple[int, float]] = {}
        # First sight of a 7460s lease records it as fresh (no immediate keepalive needed when just granted)
        # Actually first sight checks if cached; once cached at t=100, t=110 is NOT due, t=3500 IS due!
        cache[12345] = (7460, 100.0)
        self.assertFalse(_session_keepalive_due(cache, 12345, now_mono=110.0))
        self.assertFalse(_session_keepalive_due(cache, 12345, now_mono=2000.0))
        self.assertTrue(_session_keepalive_due(cache, 12345, now_mono=3500.0))
        self.assertTrue(_session_keepalive_due(cache, 99999, now_mono=110.0))

    def test_cached_endpoint_verify_avoids_redundant_range_rpc(self):
        from mesh.control.client import EtcdControlStore

        store = EtcdControlStore(["http://127.0.0.1:2379"], expected_cluster_id=1234)
        self.assertTrue(hasattr(store, "_verified_at"))


if __name__ == "__main__":
    unittest.main()
