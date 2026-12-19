"""Unit tests for the synthetic learner backend: analytical layouts, streaming genesis,
deterministic wire payloads, real TrunkSyncer merge parity, and exact correctness oracle.
"""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from mesh.participant.backends.synthetic.layout import (
    build_synthetic_layouts,
    load_layouts_from_genesis,
    shape_geometry,
    write_synthetic_genesis,
)
from mesh.participant.backends.synthetic.oracle import verify_fleet_correctness
from mesh.participant.backends.synthetic.payloads import (
    build_expert_fold_payload,
    build_trunk_offer,
    verify_expert_fold_payload,
)
from mesh.runtime.trunk_syncer.admission import Member, ThroughputClass
from mesh.runtime.trunk_syncer.merge import SyncerConfig
from mesh.runtime.trunk_syncer.syncer import (
    FragmentSyncState,
    SyncerLoopConfig,
    TrunkSyncer,
)
from ops.a1 import genesis_manifest as gm
from tests.runtime.test_trunk_syncer_s1a import FakeTransport


class TestSyntheticBackend(unittest.TestCase):
    def test_analytical_layout_production_p20_without_model_allocation(self):
        layouts = build_synthetic_layouts("fine3_p20_e96_k10_f7168", n_fragments=24, router_family=True)
        self.assertEqual(len(layouts), 24)
        total = sum(l.numel for l in layouts.values())
        # Production fine-3 p20 trunk has >1B parameters (embed + 40 layers + shared experts)
        self.assertGreater(total, 1_000_000_000)
        self.assertTrue(layouts[23].is_router_fragment)
        geom = shape_geometry("fine3_p20_e96_k10_f7168")
        self.assertEqual(geom["layers"], 20)
        self.assertEqual(geom["experts"], 96)
        self.assertEqual(geom["B"], 128)

    def test_genesis_digest_matches_real_syncer_and_exact_oracle_catches_faults(self):
        from unittest.mock import patch
        with patch.dict("os.environ", {"MESH_TRUNK_ROUTER_FAMILY": "1"}), tempfile.TemporaryDirectory(prefix="synth_test_") as td:
            gdir = Path(td) / "genesis"
            info = write_synthetic_genesis(
                gdir,
                shape_id="fine3_p2_e8_k2_d128_cpu",
                run_id="a" * 32,
                run_epoch=0,
                n_fragments=6,
                H=24,
                router_family=True,
                seed=42,
            )
            # Verify ops/a1/genesis_manifest loads and verifies EVERY pub file bit-for-bit!
            manifest = gm.load_manifest(gdir)
            digests = gm.manifest_digests(manifest)
            views = {int(fid): gm.class_views_of(manifest, int(fid)) for fid in digests}
            states = {}
            for fid in range(6):
                pub = gm.load_pub(manifest, fid, verify=True)
                lay = gm.layout_of(manifest, fid)
                states[fid] = FragmentSyncState.genesis(fid, pub, classes=lay.classes, digest=digests[fid], views=views.get(fid))

            # Boot REAL TrunkSyncer with EMPTY roster + auto_learners=True + quorum_owners=0 (zero pre-sealed IDs!)
            now_t = [100.0]
            transport = FakeTransport()
            loop_cfg = SyncerLoopConfig(
                H=24,
                min_cohort=2,
                quorum_owners=0,
                auto_learners=True,
                auto_learner_max_tokens=200_000,
                close_gap_factor=0.0,
                grace_gamma=0.0,
            )
            syncer = TrunkSyncer(
                states=states,
                transport=transport,
                roster={},
                throughput={},
                cfg=SyncerConfig(),
                loop_cfg=loop_cfg,
                bounds=gm.load_bounds(None),
                run_epoch=0,
                views=views,
                clock=lambda: now_t[0],
            )
            syncer.start()

            synth_layouts, synth_digests, _ = load_layouts_from_genesis(gdir)
            submissions = []
            # Submit 3 healthy dynamic learners + 1 malformed fault learner on fragment 0 and router fragment 5
            for fid in (0, 5):
                lay = synth_layouts[fid]
                for idx in range(3):
                    nid = 1000 + idx
                    pid = f"{nid:064x}"
                    built = build_trunk_offer(
                        seed=42,
                        participant_id=pid,
                        node_id=nid,
                        incarnation=1,
                        step=24,
                        layout=lay,
                        run_epoch=0,
                        term=syncer.term,
                        version=0,
                        base_digest=synth_digests[fid],
                        steps_in_window=24,
                        tokens_in_window=24 * 4096,
                        density=0.125,
                    )
                    transport.push(built.envelope, built.packets)
                    submissions.append(built.metadata)

                # Malformed fault offer must be refused without harming healthy learners
                bad = build_trunk_offer(
                    seed=42,
                    participant_id=f"{9999:064x}",
                    node_id=9999,
                    incarnation=1,
                    step=24,
                    layout=lay,
                    run_epoch=0,
                    term=syncer.term,
                    version=0,
                    base_digest=synth_digests[fid],
                    steps_in_window=24,
                    tokens_in_window=24 * 4096,
                    density=0.125,
                    fault_mode="malformed_offer",
                )
                transport.push(bad.envelope, bad.packets)
                submissions.append(bad.metadata)

            # Tick syncer to ingest & close round (advance past router_avg hard close)
            syncer.tick()
            now_t[0] += 300.0
            syncer.tick()

            records_by_frag = {fid: transport.committed_records(fid) for fid in range(6)}
            self.assertGreaterEqual(len(records_by_frag[0]), 1)
            self.assertEqual(records_by_frag[0][0].kind, "UPDATE")
            self.assertGreaterEqual(len(records_by_frag[5]), 1)
            self.assertEqual(records_by_frag[5][0].kind, "UPDATE")

            # Build matching learner install journals
            journals = [
                {
                    "participant_id": f"{1000 + idx:064x}",
                    "fragment_id": fid,
                    "version": 1,
                    "digest": records_by_frag[fid][0].digest,
                }
                for fid in (0, 5)
                for idx in range(3)
            ]

            # Build deterministic expert fold payload
            exp_raw, _ = build_expert_fold_payload(
                seed=42, participant_id=f"{1000:064x}", incarnation=1, step=12, layer=0, expert=3
            )
            verify_expert_fold_payload(exp_raw, expected_seed=42)

            # Oracle must report EXACT match!
            report = verify_fleet_correctness(
                genesis_dir=gdir,
                records_by_fragment=records_by_frag,
                submissions=submissions,
                install_journals=journals,
                expert_payloads=[exp_raw],
                replay_syncer_cfg=SyncerConfig(),
                seed=42,
            )
            self.assertTrue(report.exact, f"expected exact match, got divergence: {report.first_divergence}")
            self.assertEqual(report.fault_offers_submitted, 2)
            self.assertEqual(report.fault_offers_accepted, 0)
            self.assertEqual(report.replay_verified_fragments, 6)

            # Negative check: corrupt a learner journal digest -> oracle MUST catch exact divergence
            bad_journals = list(journals) + [{
                "participant_id": f"{1000:064x}",
                "fragment_id": 0,
                "version": 1,
                "digest": "0" * len(records_by_frag[0][0].digest),
            }]
            bad_report = verify_fleet_correctness(
                genesis_dir=gdir,
                records_by_fragment=records_by_frag,
                submissions=submissions,
                install_journals=bad_journals,
                replay_syncer_cfg=SyncerConfig(),
                seed=42,
            )
            self.assertFalse(bad_report.exact)
            self.assertEqual(bad_report.first_divergence.kind, "learner_digest_mismatch")
            self.assertEqual(bad_report.first_divergence.fragment_id, 0)

    def test_mid_grant_crash_and_router_distribution_fidelity(self):
        import base64
        import threading
        from collections import Counter
        from mesh.participant.backends.synthetic.learner import (
            ClusterEndpoints,
            LearnerBehavior,
            SyntheticLearner,
            _MidGrantCrash,
        )
        from mesh.sim.runner import build_learner_behaviors

        behaviors = build_learner_behaviors(
            n_learners=16,
            mix_str="spark:70,m5:30",
            churn_per_min=1.0,
            duration_s=120.0,
            faults_str="malformed:1,mid_grant_crash:3,straggler:1",
            seed=99,
            router_skew_alpha=1.2,
            expert_payload_bytes=4096,
            expert_layers=20,
            expert_count=96,
        )
        mg = [b for b in behaviors if b.crash_mid_grant]
        self.assertEqual(len(mg), 3)
        self.assertTrue(all(b.crash_without_goodbye for b in mg))
        self.assertEqual(behaviors[0].expert_layers, 20)
        self.assertEqual(behaviors[0].expert_count, 96)
        self.assertEqual(behaviors[0].expert_payload_bytes, 4096)

        # Verify Zipf router distribution skew + priority bitmap encoding
        with tempfile.TemporaryDirectory(prefix="synth_route_") as td:
            b = behaviors[0]
            ep = ClusterEndpoints(
                trust_dir=Path(td),
                sidecar_ctl="127.0.0.1:1",
                admission_url="http://127.0.0.1:1",
                genesis_dir=Path(td),
                trunk_relays=(),
                home_pubkeys={},
                shared_layouts={},
                shared_genesis_digests={},
            )
            learner = SyntheticLearner(b, ep, volume_dir=Path(td) / "v0", stop_event=threading.Event())
            counts: Counter[int] = Counter()
            for step in range(400):
                layer, expert, gidx = learner._sample_routed_expert(step)
                self.assertGreaterEqual(layer, 0)
                self.assertLess(layer, 20)
                self.assertGreaterEqual(expert, 0)
                self.assertLess(expert, 96)
                counts[expert] += 1
                learner._routed_experts.add(gidx)
            # Zipf skew concentrates mass well above uniform (uniform top-10 of 96 = ~42/400)
            top10 = sum(c for _, c in counts.most_common(10))
            self.assertGreater(top10, 75)
            bm = base64.b64decode(learner._priority_bitmap_b64())
            self.assertEqual(len(bm), (20 * 96 + 7) // 8)
            self.assertGreater(sum(bin(byte).count("1") for byte in bm), 0)

            # Verify mid-grant crash triggers while holding an active uncompleted grant
            mg_learner = SyntheticLearner(mg[0], ep, volume_dir=Path(td) / "v1", stop_event=threading.Event())
            mg_learner.telemetry.participant_id = "p" * 64
            mg_learner.telemetry.incarnation = 1

            class _FakeGrantTransport:
                def __call__(self, method, body):
                    class _R:
                        ok = True
                        body = {"range_id": "rng-1", "token_count": 32768, "part_count": 1}
                    return _R()
                def acknowledge(self, method, body):
                    pass

            mg_learner._grant_transport = _FakeGrantTransport()
            mg_learner.behavior.enable_corpus = False
            with self.assertRaises(_MidGrantCrash):
                mg_learner._exercise_grants_and_corpus()
            self.assertEqual(mg_learner.telemetry.grants_issued, 1)
            self.assertEqual(mg_learner.telemetry.grants_completed, 0)
            self.assertEqual(mg_learner.telemetry.mid_grant_crashes, 1)


if __name__ == "__main__":
    unittest.main()
