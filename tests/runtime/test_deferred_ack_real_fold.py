"""Deferred acknowledgement against the kit's real fold path.

What runs here: the relay servicer on a real local port with its real store,
the kit's owner classes (connection, expert mesh, controller, bridge, inbox)
and a separate learner connection that delivers evidence through the relay.
Everything is in one test process (no control store is involved: these tests
are about mailbox acknowledgement, not commits or leases).

Each test fails on the code before the fix:

* an evidence row replaced in the owner's inbox by a newer row from the same
  learner was never released, so the owner's acknowledgement stayed below it
  for good and the relay kept (and later trimmed) everything behind it;
* a state publish that carries no fold record (a repair keyframe) released
  every pending row at or below its base version, including a row still
  waiting in the inbox for the next fold: acknowledged without being folded;
* a row that was folded but whose mailbox sequence was above the intake
  watermark read just before the fold was skipped at release and, having left
  the inbox, was never released by anything else.
"""
from __future__ import annotations

import socket
import time
from concurrent import futures

import grpc
import pytest
import torch

from mesh.model.federated_relora import (
    FederatedReLoRAAdamW,
    FederatedReLoRAConfig,
    FederatedReLoRACoordinator,
    FederatedReLoRALayerRuntime,
)
from mesh.model.federated_relora_async import FederatedReLoRAAsyncBridge
from mesh.model.federated_relora_controller import (
    FederatedReLoRAAsyncController,
    FederatedReLoRAControllerConfig,
)
from mesh.model.moe_offload import OffloadedExpertState
from mesh.runtime.async_expert_state import ExpertStateArtifact, ExpertStateKey
from mesh.runtime.backbone import backbone_pb2_grpc as pb_grpc
from mesh.runtime.backbone.client import BackboneConnection, BackboneExpertMesh
from mesh.runtime.backbone.server import BackboneConfig, BackboneServicer
from mesh.runtime.federated_relora_evidence import encode_federated_head_evidence
from mesh.runtime.federated_relora_state import encode_federated_expert_state

RUN_ID = "run-deferred-ack-real-fold"
KEY = ExpertStateKey(0, 0)


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


class _Rig:
    def __init__(self, tmp_path, *, quorum: int = 1):
        port = _free_port()
        self.ep = f"127.0.0.1:{port}"
        cfg = BackboneConfig(
            region="r0", self_endpoint=self.ep, peers=(), port=port,
            store_path=str(tmp_path / "relay.sqlite"), dyn_enable=False,
        )
        self.servicer = BackboneServicer(cfg, dyn_enable=False)
        self.server = grpc.server(futures.ThreadPoolExecutor(max_workers=16))
        pb_grpc.add_BackboneServicer_to_server(self.servicer, self.server)
        self.server.add_insecure_port(self.ep)
        self.server.start()

        n_experts, dim, rank = 2, 32, 4
        up = torch.zeros(n_experts, dim, dim, dtype=torch.int8)
        dn = torch.zeros(n_experts, dim, dim, dtype=torch.int8)
        up[:, :, 0::4] = 1
        up[:, :, 1::4] = -1
        dn[:, :, 2::4] = -1
        dn[:, :, 3::4] = 1
        a = torch.full((n_experts,), 0.125, dtype=torch.float32)
        owned = {0}
        bank = OffloadedExpertState(
            layer_key="moe0", expert_ids=list(range(n_experts)), n_routed_experts=n_experts,
            t_up=up, t_dn=dn, a_up=a.clone(), a_dn=a.clone(),
            masters_up={e: up[e].float() * 0.125 for e in owned},
            masters_dn={e: dn[e].float() * 0.125 for e in owned},
            train_wgrads=False, owned_lids=owned, need_step_buffers=False,
        )
        rcfg = FederatedReLoRAConfig(
            rank=rank, alpha=float(rank), fold_every=1, late_fold_every=1,
            merge_rule="fleet_average", merge_weighting="sqrt_assignment",
            adapter_scaling="rslora", persistent_heads=True,
            factor_wire_format="hq4", factor_wire_semantics="absolute",
        )
        self.runtime = FederatedReLoRALayerRuntime(
            state=bank, layer_ordinal=0, composer_id=0, world_size=2, config=rcfg,
        )
        coord = FederatedReLoRACoordinator(
            [self.runtime], FederatedReLoRAAdamW([self.runtime], rcfg), composer_id=0, world_size=2,
        )
        self.bridge = FederatedReLoRAAsyncBridge(coord, run_id=RUN_ID, membership_epoch=0)
        self.owner_conn = BackboneConnection(
            endpoint=self.ep, run_id=RUN_ID, composer_id=0, node_id=0, weight=1.0,
            region="r0", world_size=2, membership_epoch=0,
        )
        self.owner_mesh = BackboneExpertMesh(
            self.owner_conn, world_size=2, poll_interval_s=0.02, poll_wait_ms=50,
            defer_evidence_ack=True,
        )
        self.controller = FederatedReLoRAAsyncController(
            self.bridge,
            config=FederatedReLoRAControllerConfig(
                evidence_bytes_per_step=16 * 1024 * 1024,
                state_bytes_per_step=32 * 1024 * 1024,
                activation_delay_steps=1,
                evidence_quorum=quorum,
            ),
            send_evidence=self.owner_mesh.send_evidence,
            send_state=self.owner_mesh.send_state,
        )
        # A dedicated owner has no local training step to capture.
        self.controller._capture_due = lambda *a, **k: None
        self.controller._capture_due_batched = lambda *a, **k: None
        self.owner_mesh.attach_controller(self.controller)

        self.learner_conn = BackboneConnection(
            endpoint=self.ep, run_id=RUN_ID, composer_id=1, node_id=1, weight=1.0,
            region="r0", world_size=2, membership_epoch=0,
        )
        self.learner_mesh = BackboneExpertMesh(
            self.learner_conn, world_size=2, poll_interval_s=0.02, poll_wait_ms=50,
        )
        self.step = 1

    def close(self):
        for obj in (self.controller, self.owner_mesh, self.learner_mesh, self.owner_conn, self.learner_conn):
            try:
                obj.close()
            except Exception:
                pass
        self.server.stop(grace=0.5)
        self.servicer.shutdown()

    def state(self):
        return self.bridge.read_authoritative_state(runtime_index=0, expert_id=0, force_checksum=True)

    def evidence(self, *, base_version: int, seq: int, seed: int):
        g = torch.Generator().manual_seed(seed)
        row = (torch.randn(int(self.runtime.packed_factor_width()), generator=g) * 0.8).to(torch.bfloat16)
        st = self.state()
        return encode_federated_head_evidence(
            row, run_id=RUN_ID, membership_epoch=0, key=KEY, composer_id=1,
            base_version=base_version,
            base_checksum=st.checksum if base_version == int(st.base_version) else "",
            snapshot_sequence=seq, source_step=seq, assignment_count=100,
            total_assignment_count=100, codec="hq4", semantics="absolute",
            adapter_scaling="rslora",
        ).artifact

    def intake(self, want_pending: int, timeout_s: float = 10.0):
        """Poll the mailbox without folding until ``want_pending`` rows are pending."""
        dl = time.monotonic() + timeout_s
        while time.monotonic() < dl:
            self.controller.poll(completed_step=self.step, mutate=False)
            if self.owner_mesh.pending_evidence_ack_count() >= want_pending:
                return
            time.sleep(0.02)
        raise AssertionError(
            f"owner took in {self.owner_mesh.pending_evidence_ack_count()} pending rows, wanted {want_pending}"
        )

    def fold_until_version(self, version: int, timeout_s: float = 15.0):
        # The step is the owner's clock: advance it once per fold, as a
        # dedicated owner does (racing it trips the controller's age governor).
        self.step += 1
        bumped = time.monotonic()
        dl = time.monotonic() + timeout_s
        while time.monotonic() < dl:
            if time.monotonic() - bumped >= 0.4:
                # A published version activates one step later.
                self.step += 1
                bumped = time.monotonic()
            self.controller._fold_ready_owner_evidence(completed_step=self.step)
            self.controller._flush_state_batches(completed_step=self.step)
            self.controller.poll(completed_step=self.step, mutate=True)
            if int(self.state().base_version) >= version:
                return
            time.sleep(0.02)
        raise AssertionError(f"owner did not reach version {version} (at {int(self.state().base_version)})")

    def settle(self, rounds: int = 25):
        for _ in range(rounds):
            self.controller._fold_ready_owner_evidence(completed_step=self.step)
            self.controller.poll(completed_step=self.step, mutate=True)
            time.sleep(0.02)

    def relay_mailbox_rows(self) -> int:
        box = self.servicer._run(RUN_ID).mailbox(0)
        with box.arrival:
            return sum(1 for it in box.items.values() if str(it.header.kind).startswith("evidence"))


@pytest.fixture()
def rig(tmp_path):
    r = _Rig(tmp_path)
    try:
        yield r
    finally:
        r.close()


def test_row_replaced_in_the_inbox_does_not_pin_the_acknowledgement(rig):
    # Two rows from the same learner on the same base version: the inbox keeps
    # only the newer one.  Only the newer one is ever folded.
    rig.learner_mesh.send_evidence(rig.evidence(base_version=0, seq=1, seed=11))
    rig.intake(1)
    rig.learner_mesh.send_evidence(rig.evidence(base_version=0, seq=2, seed=12))
    rig.intake(2)
    rig.fold_until_version(1)
    rig.settle()
    assert rig.owner_mesh.pending_evidence_ack_count() == 0, (
        "a row replaced in the inbox stays pending for good: "
        f"{sorted(rig.owner_mesh._pending_evidence_seqs.items())}"
    )
    # The acknowledgement really reached the relay: the mailbox is empty.
    dl = time.monotonic() + 5.0
    while time.monotonic() < dl and rig.relay_mailbox_rows():
        rig.settle(2)
    assert rig.relay_mailbox_rows() == 0


def test_publish_without_fold_record_does_not_acknowledge_a_row_still_waiting(rig):
    rig.learner_mesh.send_evidence(rig.evidence(base_version=0, seq=1, seed=21))
    rig.intake(1)
    rig.fold_until_version(1)
    rig.settle()
    assert rig.owner_mesh.pending_evidence_ack_count() == 0

    # A late row on the previous version: still foldable (re-anchored) by the
    # next fold, so it is admitted and waits in the inbox.
    late = rig.evidence(base_version=0, seq=5, seed=22)
    rig.learner_mesh.send_evidence(late)
    rig.intake(1)
    held_before = any(
        a.manifest.idempotency_key == late.manifest.idempotency_key
        for a in rig.controller.evidence_inbox._artifacts.values()
    )
    assert held_before, "the late row was not admitted to the inbox; the test premise is wrong"

    # A repair keyframe of the current version: a publish with no fold record.
    st = rig.state()
    enc = encode_federated_expert_state(
        st.codes, st.codes, st.alphas, st.carry, kind="keyframe",
        base_version=-1, new_version=int(st.base_version),
        scale_version=int(st.scale_version),
        contribution_sequences=torch.full((2,), -1, dtype=torch.int64),
    )
    rig.owner_mesh.send_state(ExpertStateArtifact.create(
        run_id=RUN_ID, membership_epoch=0, key=KEY, kind="keyframe",
        codec="federated-relora-state-v2", base_version=-1, new_version=int(st.base_version),
        update_id="repair-keyframe", source_step=rig.step, activation_step=rig.step,
        base_checksum="", new_checksum=enc.state_checksum, payload=enc.payload,
    ))
    assert rig.owner_mesh.pending_evidence_ack_count() == 1, (
        "the publish acknowledged a row that is still waiting in the inbox un-folded"
    )
    assert rig.relay_mailbox_rows() >= 1


def test_folded_row_above_the_intake_watermark_is_released(rig):
    mesh = rig.owner_mesh
    with mesh._evidence_ack_lock:
        mesh._pending_evidence_seqs[7] = {(KEY.wire_key, 0, "idem-folded")}
        mesh._max_completed_seq = 7
    # The fold read the watermark (6) before this row's intake completed, but
    # the row was in the roster it folded.
    mesh.commit_evidence_fold(
        KEY.wire_key, through_base_version=0, through_sequence=6,
        folded_evidence_keys={"idem-folded"},
    )
    assert mesh.pending_evidence_ack_count() == 0
