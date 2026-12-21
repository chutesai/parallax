"""Failing-first tests for Syncer Fix #1: relay control admission slots, join concurrency, and scaled grant lead tokens."""
from __future__ import annotations

import os
import unittest
from unittest.mock import patch


class TestScaleRelaySlotsAndLead(unittest.TestCase):
    def test_admission_slots_respects_max_concurrency_and_kill_switch(self):
        from mesh.runtime.backbone.dyn_relay.config import S1_ADMISSION_SLOTS, admission_slots

        ro = {"v": 2, "open_admission": {"v": 1, "max_nodes": 1024}}
        # A run that seals NO open admission: MESH_SCALE_RELAY_SLOTS=0 -> exact 589306942 default (16)
        with patch.dict(os.environ, {"MESH_DYN_MAX_CONCURRENCY": "128", "MESH_SCALE_RELAY_SLOTS": "0"}):
            self.assertEqual(admission_slots({"v": 2}), S1_ADMISSION_SLOTS)
            # Sealed open admission scales whatever the variable says (design ruling 4 of
            # design ruling: no environment variable decides beside a sealed value; this test pinned
            # the variable as a kill switch of the sealed open admission before).
            self.assertEqual(admission_slots(ro), 128)
            # and a sealed admission_slots is not raised by the variable
            self.assertEqual(admission_slots(dict(ro, admission_slots=32)), 32)

        # Enabled -> honors MESH_DYN_MAX_CONCURRENCY up to 1024
        with patch.dict(os.environ, {"MESH_DYN_MAX_CONCURRENCY": "128", "MESH_SCALE_RELAY_SLOTS": "1"}):
            self.assertEqual(admission_slots(ro), 128)

        # Capped at 1024
        with patch.dict(os.environ, {"MESH_DYN_MAX_CONCURRENCY": "9999", "MESH_SCALE_RELAY_SLOTS": "1"}):
            self.assertEqual(admission_slots(ro), 1024)

    def test_join_prep_slots_scales_and_kill_switch(self):
        from mesh.runtime.backbone.dyn_relay.admission import _join_prep_slots

        with patch.dict(os.environ, {"MESH_DYN_JOIN_PREP_SLOTS": "24", "MESH_SCALE_RELAY_SLOTS": "0"}):
            self.assertEqual(_join_prep_slots(), 4)
        with patch.dict(os.environ, {"MESH_DYN_JOIN_PREP_SLOTS": "24", "MESH_SCALE_RELAY_SLOTS": "1"}):
            self.assertEqual(_join_prep_slots(), 24)

    def test_lead_tokens_scale_with_max_nodes_for_open_admission_and_kill_switch(self):
        from ops.fleet.artifacts.v2 import LEAD_TOKENS, _scaled_lead_tokens

        spec_open = {"max_nodes": 1024, "open_admission": {"v": 1, "max_nodes": 1024}}
        spec_legacy = {"max_nodes": 1024}

        # Legacy spec unchanged
        self.assertEqual(_scaled_lead_tokens(spec_legacy), (LEAD_TOKENS, LEAD_TOKENS, LEAD_TOKENS))

        # Env MESH_SCALE_LEAD_TOKENS is ignored (H12): always deterministic from sealed spec.
        for env_val in ("0", "1"):
            with patch.dict(os.environ, {"MESH_SCALE_LEAD_TOKENS": env_val}):
                fleet, young, young_inc = _scaled_lead_tokens(spec_open)
                self.assertGreaterEqual(fleet, 1024 * 2 * 262_144)
                self.assertGreaterEqual(young, 1024 * 262_144)
                self.assertGreaterEqual(young_inc, LEAD_TOKENS)


if __name__ == "__main__":
    unittest.main()
