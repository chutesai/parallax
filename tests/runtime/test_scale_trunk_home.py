"""Failing-first tests for Syncer Fix #6: trunk home paged ingest, bounded SeenLedger, and compact record stats."""
from __future__ import annotations

import os
import unittest
from unittest.mock import patch


class TestScaleTrunkHome(unittest.TestCase):
    def test_seen_ledger_bounds_offers_on_forget_slots_below(self):
        from mesh.runtime.trunk_syncer.admission import SeenLedger
        from mesh.runtime.trunk_syncer.wire import Envelope, LanePacket

        led = SeenLedger()
        for v in range(10):
            for n in range(1, 5):
                env = Envelope(
                    run_epoch=0, term=1, fragment_id=0, version=v,
                    node_id=n, incarnation=1, offer_id=f"o-f0-v{v}-n{n}",
                    base_digest="0" * 32, c_tokens=100, c_steps=1,
                    lanes=[LanePacket(cls="rda", g_norm=1.0, e_norm=0.0, fresh_cid="c", debt_cid="", fresh_bytes=1, debt_bytes=0)],
                )
                led.add(env)
        self.assertEqual(len(led.offers), 40)
        with patch.dict(os.environ, {"MESH_SCALE_TRUNK_BOUNDED_SEEN": "1"}):
            led.forget_slots_below(0, 8)
        # Old offers from v < 6 should be pruned while recent offers (v >= 6) remain
        self.assertLess(len(led.offers), 40)
        self.assertIn("o-f0-v9-n1", led.offers)
        self.assertNotIn("o-f0-v0-n1", led.offers)

    def test_compact_stats_helper_and_kill_switch(self):
        from mesh.runtime.trunk_syncer.syncer import _compact_record_stats_enabled

        with patch.dict(os.environ, {"MESH_SCALE_TRUNK_COMPACT_STATS": "0"}):
            self.assertFalse(_compact_record_stats_enabled(1000))
        with patch.dict(os.environ, {"MESH_SCALE_TRUNK_COMPACT_STATS": "1"}):
            self.assertFalse(_compact_record_stats_enabled(8))
            self.assertTrue(_compact_record_stats_enabled(64))

    def test_paged_ingest_max_pages_and_kill_switch(self):
        from mesh.runtime.trunk_syncer.syncer import _ingest_max_pages

        with patch.dict(os.environ, {"MESH_SCALE_TRUNK_PAGED_INGEST": "0"}):
            self.assertEqual(_ingest_max_pages(), 1)
        with patch.dict(os.environ, {"MESH_SCALE_TRUNK_PAGED_INGEST": "1"}):
            self.assertGreaterEqual(_ingest_max_pages(), 8)


if __name__ == "__main__":
    unittest.main()
