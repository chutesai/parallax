"""Failing-first tests for Syncer Fix #5: coalesced heartbeat micro-batching without _head_lock starvation."""
from __future__ import annotations

import os
import threading
import time
import unittest
from unittest.mock import patch


class TestScaleHeartbeatCoalesce(unittest.TestCase):
    def test_hb_coalesce_config_and_kill_switch(self):
        from mesh.control.liveness import hb_coalesce_window_s

        ro_open = {"v": 2, "open_admission": {"v": 1, "max_nodes": 1024}}
        ro_legacy = {"v": 2}
        self.assertEqual(hb_coalesce_window_s(ro_legacy), 0.0)
        with patch.dict(os.environ, {"MESH_SCALE_HB_COALESCE_MS": "0"}):
            self.assertEqual(hb_coalesce_window_s(ro_open), 0.0)
        with patch.dict(os.environ, {"MESH_SCALE_HB_COALESCE_MS": "200"}):
            self.assertAlmostEqual(hb_coalesce_window_s(ro_open), 0.2, places=3)

    def test_coalescer_batches_concurrent_callers_into_one_tick(self):
        from mesh.control.liveness import CoalescedFlusher

        tick_calls = []
        pending_count = [0]

        def fake_tick():
            n = pending_count[0]
            pending_count[0] = 0
            tick_calls.append(n)

        flusher = CoalescedFlusher(fake_tick, window_s=0.05, batch_target=8)
        try:
            # 6 concurrent arrivals within 5ms should coalesce into 1 tick!
            for _ in range(6):
                pending_count[0] += 1
                flusher.notify(pending_count[0])
            time.sleep(0.12)
            self.assertEqual(len(tick_calls), 1)
            self.assertEqual(tick_calls[0], 6)
        finally:
            flusher.stop()


if __name__ == "__main__":
    unittest.main()
