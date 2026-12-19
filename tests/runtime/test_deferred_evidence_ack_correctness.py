"""Failing-first tests for Item 1: deferred evidence ACK correctness.

Covers BOTH defects found in REVIEW_expert3_1k_20261215.md Finding 4:
  1. Permanent stall on rejected, non-owned, or superseded evidence rows:
     one evidence row for a key the owner never publishes (or a row rejected by
     receive_evidence) must NOT pin ack_through at 0 while owned keys fold.
  2. Post-snapshot evidence loss on the kit fold path:
     an evidence row arriving AFTER the controller's fold snapshot (take/take_multi)
     and BEFORE send_state publishes v+1 must NOT be acknowledged when v+1 publishes;
     it must remain pending until folded (or explicitly retired/dropped).
"""
from __future__ import annotations

import threading
import types

import pytest
import torch

from mesh.model.federated_relora_controller import (
    EvidenceDisposition,
    FederatedReLoRAAsyncController,
)
from mesh.runtime.async_expert_state import ExpertStateArtifact, ExpertStateKey
from mesh.runtime.backbone import backbone_pb2 as pb
from mesh.runtime.backbone.client import BackboneExpertMesh
from mesh.runtime.federated_relora_evidence import encode_federated_head_evidence
from mesh.runtime.federated_relora_evidence_batch import pack_evidence_batch
from mesh.runtime.federated_relora_state import encode_federated_expert_state


class _FakeConn:
    def __init__(self, composer_id: int = 0, run_id: str = "run-defer-ack") -> None:
        self.composer_id = int(composer_id)
        self.node_id = int(composer_id)
        self.run_id = str(run_id)
        self.membership_epoch = 0
        self.endpoint = "127.0.0.1:0"
        self.region = "r0"
        self.metrics: dict[str, float] = {}
        self.stub = None

    def record(self, name: str, delta: float = 1.0) -> None:
        self.metrics[name] = self.metrics.get(name, 0.0) + float(delta)


def _make_evidence_batch_payload(
    run_id: str,
    *,
    layer: int,
    expert: int,
    cid: int,
    base_version: int,
    seq: int,
):
    vec = torch.full((256,), 0.02 * (cid + 1), dtype=torch.float32)
    enc = encode_federated_head_evidence(
        vec,
        run_id=run_id,
        membership_epoch=0,
        key=ExpertStateKey(layer, expert),
        composer_id=cid,
        base_version=base_version,
        snapshot_sequence=seq,
        source_step=32 * seq,
        assignment_count=100,
        total_assignment_count=100,
        codec="bf16",
    )
    return enc.artifact, pack_evidence_batch([enc.artifact.to_bytes()])


def _make_state_artifact(
    run_id: str,
    *,
    layer: int = 0,
    expert: int = 0,
    base_v: int = -1,
    new_v: int = 1,
):
    codes = torch.zeros(128, dtype=torch.int8)
    codes[0::4] = 1
    codes[1::4] = -1
    if new_v > 0:
        codes[0] = -1
        codes[1] = 1
    enc = encode_federated_expert_state(
        torch.empty(0, dtype=torch.int8),
        codes,
        torch.tensor([0.05, 0.05], dtype=torch.float32),
        torch.zeros(16, dtype=torch.float32),
        kind="keyframe",
        base_version=-1,
        new_version=new_v,
        scale_version=1,
        contribution_sequences=torch.tensor([new_v, 0, 0, 0], dtype=torch.int64),
    )
    return ExpertStateArtifact.create(
        run_id=run_id,
        membership_epoch=0,
        key=ExpertStateKey(layer, expert),
        kind="keyframe",
        codec="federated-relora-state-v2",
        base_version=base_v,
        new_version=new_v,
        update_id=f"u-{layer}-{expert}-v{new_v}",
        source_step=32 * max(1, new_v),
        activation_step=32 * max(1, new_v) + 1,
        base_checksum="",
        new_checksum=enc.state_checksum,
        payload=enc.payload,
    )


def test_non_owned_and_rejected_evidence_do_not_stall_deferred_ack(monkeypatch):
    """Reproduces Finding 4a: one evidence row for a key this owner never publishes
    (and one row rejected/dropped by controller), followed by 100 rows and 10 folds
    of an owned key, must advance _installed_through all the way to the last sequence.
    """
    monkeypatch.setenv("MESH_FEDERATED_RELORA_OWNER_MODULUS", "2")
    monkeypatch.delenv("MESH_OWNER_NODE_COMPOSER_MAP", raising=False)
    conn = _FakeConn(composer_id=0)
    mesh = BackboneExpertMesh(conn, world_size=4, defer_evidence_ack=True)
    mesh._evl_enabled = True
    mesh._evl_publish = lambda **kwargs: {"evl": True, "ok": True}

    class _Ctrl:
        state_receiver = None

        def receive_evidence(self, _cid, artifact):
            # Reject expert 2 explicitly as DROPPED; admit expert 1 (non-owned!) and expert 0 (owned).
            if artifact.manifest.key.expert_id == 2:
                return EvidenceDisposition.DROPPED
            return EvidenceDisposition.ADMITTED

        def receive_state(self, _a):
            return True

    mesh._controller = _Ctrl()

    # Seq 1: misdirected evidence for moe0.expert1 (owned by composer 1, NOT composer 0)
    _art1, raw1 = _make_evidence_batch_payload(
        conn.run_id, layer=0, expert=1, cid=3, base_version=0, seq=1
    )
    hdr = pb.Header(run_id=conn.run_id, kind="evidence_batch", composer_id=3)
    mesh._install_item(1, hdr, raw1)

    # Seq 2: evidence for owned key moe0.expert2 explicitly DROPPED by controller
    _art2, raw2 = _make_evidence_batch_payload(
        conn.run_id, layer=0, expert=2, cid=3, base_version=0, seq=2
    )
    mesh._install_item(2, hdr, raw2)

    # Neither seq 1 nor seq 2 should block ack_through!
    assert mesh._installed_through == 2, (
        f"ack_through stalled at {mesh._installed_through} after non-owned/dropped rows"
    )
    assert mesh.pending_evidence_ack_count() == 0

    # Seqs 3..102: 10 rounds of 10 rows for owned key moe0.expert0
    seq = 2
    for rnd in range(10):
        for j in range(10):
            seq += 1
            scid = 2 + (j % 2)
            _art, raw = _make_evidence_batch_payload(
                conn.run_id, layer=0, expert=0, cid=scid, base_version=rnd, seq=seq
            )
            shdr = pb.Header(run_id=conn.run_id, kind="evidence_batch", composer_id=scid)
            mesh._install_item(seq, shdr, raw)
        assert mesh.pending_evidence_ack_count() == 10
        st = _make_state_artifact(conn.run_id, layer=0, expert=0, base_v=-1, new_v=rnd + 1)
        mesh.send_state(st)
        assert mesh._installed_through == seq, (
            f"round {rnd}: ack_through={mesh._installed_through} != {seq}"
        )
        assert mesh.pending_evidence_ack_count() == 0


def test_post_snapshot_evidence_not_acked_by_kit_fold_publish(monkeypatch):
    """Reproduces Finding 4b on the real kit controller dispatch seam:
    evidence arriving AFTER the fold snapshot watermark (same base_version=0) and
    BEFORE send_state publishes v1 must remain pending (unacked) after v1 publishes.
    """
    monkeypatch.setenv("MESH_FEDERATED_RELORA_OWNER_MODULUS", "2")
    monkeypatch.delenv("MESH_OWNER_NODE_COMPOSER_MAP", raising=False)
    conn = _FakeConn(composer_id=0)
    mesh = BackboneExpertMesh(conn, world_size=4, defer_evidence_ack=True)
    mesh._evl_enabled = True
    mesh._evl_publish = lambda **kwargs: {"evl": True, "ok": True}

    class _StubController:
        state_receiver = None

        def receive_evidence(self, _cid, _artifact):
            return EvidenceDisposition.ADMITTED

        def receive_state(self, _a):
            return True

    ctrl_stub = _StubController()
    mesh._controller = ctrl_stub

    hdr2 = pb.Header(run_id=conn.run_id, kind="evidence_batch", composer_id=2)
    hdr3 = pb.Header(run_id=conn.run_id, kind="evidence_batch", composer_id=3)
    hdr1 = pb.Header(run_id=conn.run_id, kind="evidence_batch", composer_id=1)
    # Seqs 1, 2 arrive BEFORE the fold snapshot for (moe0.expert0, base_version=0)
    art1, raw1 = _make_evidence_batch_payload(
        conn.run_id, layer=0, expert=0, cid=2, base_version=0, seq=1
    )
    art2, raw2 = _make_evidence_batch_payload(
        conn.run_id, layer=0, expert=0, cid=3, base_version=0, seq=2
    )
    mesh._install_item(1, hdr2, raw1)
    mesh._install_item(2, hdr3, raw2)
    snapshot_watermark = mesh.evidence_received_watermark()
    assert snapshot_watermark == 2

    # Controller snapshots roster = [art1, art2] at watermark=2.
    # Now, BEFORE send_state(v1) runs, seq 3 arrives for the SAME (moe0.expert0, base_version=0)!
    art3, raw3 = _make_evidence_batch_payload(
        conn.run_id, layer=0, expert=0, cid=1, base_version=0, seq=3
    )
    mesh._install_item(3, hdr1, raw3)
    assert mesh.evidence_received_watermark() == 3
    assert mesh.pending_evidence_ack_count() == 3

    # Build a minimal real FederatedReLoRAController dispatch context using _dispatch_state_send
    # so we test the actual kit controller -> mesh.send_state handoff.
    v1_artifact = _make_state_artifact(conn.run_id, layer=0, expert=0, base_v=-1, new_v=1)
    fake_ctrl = types.SimpleNamespace(
        _send_state_raw=mesh.send_state,
        _expert_mesh=mesh,
        _fold_ack_meta={
            v1_artifact.manifest.idempotency_key: (
                snapshot_watermark,
                frozenset({art1.manifest.idempotency_key, art2.manifest.idempotency_key}),
            )
        },
    )
    FederatedReLoRAAsyncController._dispatch_state_send(fake_ctrl, v1_artifact)

    # Seqs 1 and 2 were folded and MUST be acknowledged; seq 3 arrived AFTER snapshot
    # and was NOT folded so it MUST remain pending (ack_through == 2, NOT 3)!
    assert mesh._installed_through == 2, (
        f"post-snapshot seq 3 was silently acknowledged! _installed_through={mesh._installed_through}"
    )
    assert mesh.pending_evidence_ack_count() == 1
    assert 3 in mesh._pending_evidence_seqs

    # Once seq 3 is folded into v2 (or explicitly released), ack_through advances to 3.
    v2_artifact = _make_state_artifact(conn.run_id, layer=0, expert=0, base_v=-1, new_v=2)
    fake_ctrl._fold_ack_meta[v2_artifact.manifest.idempotency_key] = (
        3,
        frozenset({art3.manifest.idempotency_key}),
    )
    FederatedReLoRAAsyncController._dispatch_state_send(fake_ctrl, v2_artifact)
    assert mesh._installed_through == 3
    assert mesh.pending_evidence_ack_count() == 0


def test_superseded_and_externally_installed_state_releases_deferred_ack(monkeypatch):
    """Evidence already superseded at intake (bv < current_v - reanchor_lag) is never
    pinned, and externally received state advances ack_through for superseded pending rows."""
    monkeypatch.setenv("MESH_FEDERATED_RELORA_OWNER_MODULUS", "2")
    monkeypatch.delenv("MESH_OWNER_NODE_COMPOSER_MAP", raising=False)
    conn = _FakeConn(composer_id=0)
    mesh = BackboneExpertMesh(conn, world_size=4, defer_evidence_ack=True)
    mesh._evl_enabled = True
    mesh._evl_publish = lambda **kwargs: {"evl": True, "ok": True}

    class _Ctrl:
        state_receiver = None

        def receive_evidence(self, _cid, _artifact):
            return EvidenceDisposition.ADMITTED

        def receive_state(self, _a):
            return True

    mesh._controller = _Ctrl()
    hdr = pb.Header(run_id=conn.run_id, kind="evidence_batch", composer_id=2)

    # Seq 1: bv=0 arrives and stays pending.
    _art1, raw1 = _make_evidence_batch_payload(
        conn.run_id, layer=0, expert=0, cid=2, base_version=0, seq=1
    )
    mesh._install_item(1, hdr, raw1)
    assert mesh._installed_through == 0
    assert mesh.pending_evidence_ack_count() == 1

    # Seq 2: externally received state for moe0.expert0 at v2 supersedes bv=0 -> releases seq 1!
    st2 = _make_state_artifact(conn.run_id, layer=0, expert=0, base_v=-1, new_v=2)
    shdr = pb.Header(
        run_id=conn.run_id,
        kind="state_keyframe",
        composer_id=0,
        idempotency_key=st2.manifest.idempotency_key,
    )
    mesh._install_item(2, shdr, st2.to_bytes())
    assert mesh._installed_through == 2
    assert mesh.pending_evidence_ack_count() == 0

    # Seq 3: stale bv=0 arrives AFTER v2 is known -> immediately skipped as superseded!
    _art3, raw3 = _make_evidence_batch_payload(
        conn.run_id, layer=0, expert=0, cid=3, base_version=0, seq=3
    )
    hdr3 = pb.Header(run_id=conn.run_id, kind="evidence_batch", composer_id=3)
    mesh._install_item(3, hdr3, raw3)
    assert mesh._installed_through == 3
    assert mesh.pending_evidence_ack_count() == 0
    assert conn.metrics.get("deferred_ack_skipped_superseded", 0.0) >= 1.0

