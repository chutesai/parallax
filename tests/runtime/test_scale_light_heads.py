"""Failing-first tests for Syncer Fix #4: O(1) light heads and zero-cohort-churn for open_admission pure learners."""
from __future__ import annotations

import os
import unittest
from unittest.mock import patch


class TestScaleLightHeads(unittest.TestCase):
    def test_light_head_excludes_per_learner_rows_and_keeps_safety_rows(self):
        from mesh.control.heads import light_head_excludes

        ro_open = {"v": 2, "open_admission": {"v": 1, "max_nodes": 1024}}
        ro_legacy = {"v": 2}

        # Legacy runs never exclude anything
        self.assertFalse(light_head_excludes(ro_legacy, "members", "part/abc"))
        self.assertFalse(light_head_excludes(ro_legacy, "grants", "native-budget/abc/1"))

        # Sealed light_heads=False restores legacy behavior; env MESH_SCALE_LIGHT_HEADS is ignored (H12).
        ro_open_off = {"v": 2, "open_admission": {"v": 1, "max_nodes": 1024, "light_heads": False}}
        self.assertFalse(light_head_excludes(ro_open_off, "members", "part/abc"))
        self.assertFalse(light_head_excludes(ro_open_off, "grants", "range/123"))
        with patch.dict(os.environ, {"MESH_SCALE_LIGHT_HEADS": "0"}):
            self.assertTrue(light_head_excludes(ro_open, "members", "part/abc"))
            self.assertFalse(light_head_excludes(ro_open_off, "members", "part/abc"))

        # Enabled by sealed policy: per-learner O(N) rows excluded; O(1) & fence/revoke/relay rows kept!
        with patch.dict(os.environ, {"MESH_SCALE_LIGHT_HEADS": "1"}):
            # Excluded O(N) rows
            for dom, key in [
                ("members", "part/deadbeef"),
                ("members", "sess/deadbeef"),
                ("members", "pterm/deadbeef"),
                ("members", "open-admit/deadbeef"),
                ("members", "open-revoke/deadbeef"),
                ("members", "liveness/deadbeef"),
                ("members", "admission-queue/state"),
                ("grants", "range/abc"),
                ("grants", "grant-index/deadbeef"),
                ("grants", "native-budget/deadbeef/1"),
                ("grants", "issue/abc"),
                ("grants", "auth/deadbeef/1"),
                ("ownership", "auth/deadbeef/1"),
                ("services", "sess/deadbeef"),
                ("placement", "pterm/deadbeef"),
            ]:
                self.assertTrue(light_head_excludes(ro_open, dom, key), f"expected exclude for {dom}/{key}")

            # Preserved O(1) / O(R) / safety rows
            for dom, key in [
                ("members", "fence/deadbeef/1"),
                ("members", "revoke/deadbeef"),
                ("members", "policy"),
                ("members", "lineage"),
                ("grants", "counters"),
                ("grants", "corpus"),
                ("grants", "quota/0"),
                ("grants", "fence/deadbeef/1"),
                ("relays", "relay/r0"),
                ("relays", "relay-auth/r0/1"),
                ("services", "run-state"),
                ("ownership", "own/0"),
                ("placement", "plc/0"),
            ]:
                self.assertFalse(light_head_excludes(ro_open, dom, key), f"must preserve {dom}/{key}")


if __name__ == "__main__":
    unittest.main()
