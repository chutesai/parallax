"""Failing-first tests for zero-loss owner block takeover via deferred evidence ACK,
relay-side takeover mailbox migration & rerouting, and real OwnerAssignment fencing."""
from __future__ import annotations

import socket
import threading
import time
from concurrent import futures

import grpc
import pytest
import torch

from mesh.runtime.async_expert_state import ExpertStateArtifact, ExpertStateKey
from mesh.runtime.backbone import backbone_pb2_grpc as pb_grpc
from mesh.runtime.backbone.client import (
    BackboneConnection,
    BackboneError,
    BackboneExpertMesh,
)
from mesh.runtime.backbone.server import BackboneConfig, BackboneServicer
from mesh.runtime.federated_relora_evidence import encode_federated_head_evidence
from mesh.runtime.federated_relora_state import encode_federated_expert_state
from mesh.runtime.legacy_expert_profile import (
    extract_relay_evl_policy,
    scale_1k_expert_lane_config,
)
from mesh.runtime.promotion_relay import (
    activate_adoption,
    propose_block_adoption,
    read_assignment_state,
)


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _start_real_relay(tmp_path):
    port = _free_port()
    ep = f"127.0.0.1:{port}"
    cfg = BackboneConfig(
        region="r0",
        self_endpoint=ep,
        peers=(),
        port=port,
        store_path=str(tmp_path / "relay.sqlite"),
        dyn_enable=False,
    )
    servicer = BackboneServicer(cfg, dyn_enable=False)
    server = grpc.server(
        futures.ThreadPoolExecutor(max_workers=16),
        options=[
            ("grpc.max_send_message_length", 64 * 1024 * 1024),
            ("grpc.max_receive_message_length", 64 * 1024 * 1024),
        ],
    )
    pb_grpc.add_BackboneServicer_to_server(servicer, server)
    server.add_insecure_port(ep)
    server.start()
    return ep, servicer, server


def _make_evidence(run_id: str, cid: int, base_version: int, seq: int = 1):
    vec = torch.full((512,), 0.01 * (cid + 1), dtype=torch.float32)
    enc = encode_federated_head_evidence(
        vec,
        run_id=run_id,
        membership_epoch=0,
        key=ExpertStateKey(0, 0),
        composer_id=cid,
        base_version=base_version,
        snapshot_sequence=seq,
        source_step=32 * seq,
        assignment_count=100 + cid,
        total_assignment_count=100 + cid,
        codec="bf16",
    )
    return enc.artifact


def _make_state(
    run_id: str,
    *,
    kind: str,
    base_v: int,
    new_v: int,
    base_cs: str,
    writer_term: int,
    assign_rev: int,
):
    codes = torch.zeros(128, dtype=torch.int8)
    codes[0::4] = 1
    codes[1::4] = -1
    if new_v > 0:
        codes[0] = -1
        codes[1] = 1
    enc = encode_federated_expert_state(
        torch.zeros(128, dtype=torch.int8) if kind == "patch" else torch.empty(0, dtype=torch.int8),
        codes,
        torch.tensor([0.05, 0.05], dtype=torch.float32),
        torch.zeros(16, dtype=torch.float32),
        kind=kind,
        base_version=base_v,
        new_version=new_v,
        scale_version=1,
        contribution_sequences=torch.tensor([new_v], dtype=torch.int64),
    )
    return ExpertStateArtifact.create(
        run_id=run_id,
        membership_epoch=0,
        key=ExpertStateKey(0, 0),
        kind=kind,
        codec="federated-relora-state-v2",
        base_version=base_v,
        new_version=new_v,
        update_id=f"u-{new_v}-t{writer_term}",
        source_step=32 * max(1, new_v),
        activation_step=32 * max(1, new_v) + 1,
        base_checksum=base_cs,
        new_checksum=enc.state_checksum,
        payload=enc.payload,
        writer_term=writer_term,
        assignment_revision=assign_rev,
    )


def test_scale_1k_profile_enables_defer_ack_and_keeps_takeover_migration_opt_in():
    prof = scale_1k_expert_lane_config()
    assert prof["env"]["MESH_EVL_DEFER_EVIDENCE_ACK"] == "1"
    assert "MESH_EVL_MIGRATE_EVIDENCE_ON_TAKEOVER" not in prof["env"]
    pol = extract_relay_evl_policy(prof)
    assert pol["migrate_evidence_on_takeover"] is False
    assert extract_relay_evl_policy(None)["migrate_evidence_on_takeover"] is False


def test_owner_crash_after_poll_and_different_host_takeover_loses_zero_acknowledged_evidence(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("MESH_BACKBONE_EVL", "1")
    monkeypatch.setenv("MESH_EVL", "1")
    monkeypatch.setenv("MESH_FEDERATED_RELORA_OWNER_MODULUS", "2")
    monkeypatch.setenv("MESH_ASSIGNMENT_ADOPTION_EVIDENCE", "0")
    monkeypatch.setenv("MESH_ASSIGNMENT_ACTIVATE_STEP_FENCE", "0")
    monkeypatch.delenv("MESH_OWNER_NODE_COMPOSER_MAP", raising=False)
    monkeypatch.delenv("MESH_LIVE_GENERATION_FILE", raising=False)

    ep, servicer, server = _start_real_relay(tmp_path)
    servicer._sealed_evl_run_object = {
        "legacy_trunk_home": {
            "expert_lane_config": scale_1k_expert_lane_config(
                migrate_evidence_on_takeover=True
            ),
        }
    }
    run_id = "run-takeover-zero-loss"
    try:
        # 1) Owner A (host 0, composer_id=0) owns block 0 and publishes v0 (term=0).
        conn_a = BackboneConnection(
            endpoint=ep, run_id=run_id, composer_id=0, node_id=0,
            weight=1.0, region="r0", world_size=14, membership_epoch=0,
        )
        conn_a.register()
        mesh_a = BackboneExpertMesh(
            conn_a, world_size=14, poll_interval_s=0.02, poll_wait_ms=50, defer_evidence_ack=True,
        )
        got_a: list[int] = []
        ev_a = threading.Event()

        class _CtrlA:
            state_receiver = None

            def receive_evidence(self, sender_cid, artifact):
                got_a.append(int(artifact.manifest.composer_id))
                if len(got_a) >= 8:
                    ev_a.set()
                return True

            def receive_state(self, _a):
                return True

        mesh_a.attach_controller(_CtrlA())
        kf0 = _make_state(
            run_id, kind="keyframe", base_v=-1, new_v=0, base_cs="", writer_term=0, assign_rev=1,
        )
        mesh_a.send_state(kf0)

        # 2) 8 learners (cids 3..10) deliver signed evidence to owner block 0 (mailbox 0);
        #    relay persists every row in SQLite and returns DeliverAck(accepted=True).
        for cid in range(3, 11):
            lconn = BackboneConnection(
                endpoint=ep, run_id=run_id, composer_id=cid, node_id=cid,
                weight=1.0, region="r0", world_size=14, membership_epoch=0,
            )
            lconn.register()
            lmesh = BackboneExpertMesh(lconn, world_size=14)
            lmesh.send_evidence(_make_evidence(run_id, cid, base_version=0, seq=1))
            lmesh.close()
            lconn.close()

        # Wait for Owner A to poll ALL 8 batches AND complete extra poll cycles.
        assert ev_a.wait(timeout=10.0), f"owner A only polled {len(got_a)}/8"
        time.sleep(0.25)
        assert mesh_a.pending_evidence_ack_count() == 8
        first_pending_seq = min(mesh_a._pending_evidence_seqs)
        assert mesh_a._installed_through < first_pending_seq
        assert len(servicer._run(run_id).mailbox(0).items) == 8

        # 3) Simulate abrupt Owner A crash BEFORE folding/publishing!
        mesh_a.close()
        conn_a.close()

        # 4) Real relay OwnerAssignment takeover: promote DIFFERENT host (node 2, composer_id=2)
        #    to own checkpoint_slot=0! ActivateAssignment automatically migrates all 8 un-acked
        #    evidence rows from dead mailbox 0 -> mailbox 2!
        with grpc.insecure_channel(ep) as admin_ch:
            admin_stub = pb_grpc.BackboneStub(admin_ch)
            prop = propose_block_adoption(
                admin_stub,
                run_id,
                checkpoint_slot=0,
                new_physical_node=2,
                activation_step=32,
                generation="g-takeover",
                owner_modulus=2,
                node_span=1,
            )
            assert prop["won"], prop
            activate_adoption(admin_stub, run_id, digest=prop["candidate_digest"], at_step=32)
            active, pending = read_assignment_state(admin_stub, run_id)
            assert pending is None and active is not None
            new_term = int(active.term_by_slot[0])
            new_rev = int(active.revision)
            assert int(active.holder_of(0)) == 2
            assert new_term >= 1

        # Verify mailbox 0 was drained cleanly into mailbox 2!
        assert len(servicer._run(run_id).mailbox(0).items) == 0
        assert len(servicer._run(run_id).mailbox(2).items) == 8

        # 5) Late in-flight learner (cid 11) still addresses old dest=0 before seeing new assignment ->
        #    relay transparently reroutes it into new holder mailbox 2!
        lconn_late = BackboneConnection(
            endpoint=ep, run_id=run_id, composer_id=11, node_id=11,
            weight=1.0, region="r0", world_size=14, membership_epoch=0,
        )
        lconn_late.register()
        lmesh_late = BackboneExpertMesh(lconn_late, world_size=14)
        lmesh_late.send_evidence(_make_evidence(run_id, 11, base_version=0, seq=1))
        lmesh_late.close()
        lconn_late.close()
        assert len(servicer._run(run_id).mailbox(2).items) == 9

        # 6) Owner B (DIFFERENT host, composer_id=2) registers and polls ONLY its own mailbox 2,
        #    recovering ALL 9/9 acknowledged evidence items (8 migrated + 1 rerouted = 0 lost)!
        conn_b = BackboneConnection(
            endpoint=ep, run_id=run_id, composer_id=2, node_id=2,
            weight=1.0, region="r0", world_size=14, membership_epoch=0,
        )
        conn_b.register()
        mesh_b = BackboneExpertMesh(
            conn_b,
            world_size=14,
            poll_interval_s=0.02,
            poll_wait_ms=50,
            defer_evidence_ack=True,
            owned_keys={"moe0.expert0"},
        )
        got_b: list[int] = []
        ev_b = threading.Event()

        class _CtrlB:
            state_receiver = None

            def receive_evidence(self, sender_cid, artifact):
                got_b.append(int(artifact.manifest.composer_id))
                if len(got_b) >= 9:
                    ev_b.set()
                return True

            def receive_state(self, _a):
                return True

        mesh_b.attach_controller(_CtrlB())
        assert ev_b.wait(timeout=10.0), f"takeover owner B only recovered {len(got_b)}/9 items!"
        assert sorted(got_b) == list(range(3, 12))
        assert mesh_b.pending_evidence_ack_count() == 9

        # 7) While Owner B is about to publish v1 (folding base_version=0), a learner delivers
        #    base_version=1 evidence for the NEXT fold. Publishing v1 via send_state MUST
        #    automatically commit base_version <= 0 while KEEPING base_version=1 safe!
        lconn_next = BackboneConnection(
            endpoint=ep, run_id=run_id, composer_id=3, node_id=3,
            weight=1.0, region="r0", world_size=14, membership_epoch=0,
        )
        lconn_next.register()
        lmesh_next = BackboneExpertMesh(lconn_next, world_size=14)
        lmesh_next.send_evidence(_make_evidence(run_id, 3, base_version=1, seq=2))
        lmesh_next.close()
        lconn_next.close()

        dl = time.monotonic() + 5.0
        while time.monotonic() < dl and mesh_b.pending_evidence_ack_count() < 10:
            time.sleep(0.02)
        assert mesh_b.pending_evidence_ack_count() == 10

        kf1_b = _make_state(
            run_id,
            kind="keyframe",
            base_v=-1,
            new_v=1,
            base_cs="",
            writer_term=new_term,
            assign_rev=new_rev,
        )
        pub_res = mesh_b.send_state(kf1_b)
        assert pub_res and pub_res.get("evl") is True
        # send_state auto-committed the 9 base_version=0 rows and protected the 1 base_version=1 row!
        assert mesh_b.pending_evidence_ack_count() == 1

        time.sleep(0.25)
        assert len(servicer._run(run_id).mailbox(2).items) == 1

        # 8) Zombie Owner A (composer_id=0) is permanently fenced from re-registering AND publishing!
        with pytest.raises(BackboneError, match="composer_retired_by_promotion"):
            BackboneConnection(
                endpoint=ep, run_id=run_id, composer_id=0, node_id=0,
                weight=1.0, region="r0", world_size=14, membership_epoch=0,
            )
        evl = servicer._evl_for(run_id)
        assert evl is not None
        stale_art = _make_state(
            run_id, kind="keyframe", base_v=-1, new_v=2, base_cs="", writer_term=0, assign_rev=1,
        )
        # Direct EVL append also rejects term regression!
        res = evl.append_many([stale_art.to_bytes()], composer_id=0, backpressure=False)
        assert res and res[0][0] is False and res[0][2] == "term_regression"

        mesh_b.close()
        conn_b.close()
    finally:
        server.stop(grace=1.0)
        for l in list(servicer._evl.values()):
            l.close()
        servicer.shutdown()
