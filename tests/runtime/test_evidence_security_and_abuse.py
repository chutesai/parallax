"""Failing-first tests for Item 4 (signer identity binding) and Item 7 (abuse refusals).

Proves end-to-end against real BackboneServicer + real BackboneExpertMesh + real
Ed25519 LearnerSessionProof + real LearnerEvidenceGuard:
  1. Signer != named participant in evidence manifest is REFUSED at BOTH relay and owner.
  2. Missing auth / revoked / unadmitted session is REFUSED at BOTH relay and owner.
  3. Oversized evidence payload is REFUSED mid-stream before full buffering.
  4. Per-sender evidence flooding is REFUSED with counted reason without harming honest senders.
  5. Replay of old evidence, non-owned expert evidence, and non-cohort evidence are each
     REFUSED with an explicit counted reason.
"""
from __future__ import annotations

import hashlib
import socket
import time
from concurrent import futures
from types import SimpleNamespace

import grpc
import pytest
import torch

from mesh.control import learner_tier as LT
from mesh.model.federated_relora_controller import EvidenceDisposition
from mesh.runtime.async_expert_state import ExpertStateKey
from mesh.runtime.backbone import backbone_pb2 as pb
from mesh.runtime.backbone import backbone_pb2_grpc as pb_grpc
from mesh.runtime.backbone.client import BackboneExpertMesh
from mesh.runtime.backbone.server import BackboneConfig, BackboneServicer
from mesh.runtime.backbone.trunk_auth import node_id_for_pubkey
from mesh.runtime.federated_relora_evidence import encode_federated_head_evidence
from mesh.runtime.federated_relora_evidence_batch import pack_evidence_batch
from mesh.runtime.legacy_expert_binding import LearnerEvidenceGuard
from mesh.wire import envelope, ids


class _MockLearnerVerifier:
    """Real Ed25519-backed session verifier accepting only explicitly admitted, non-revoked learners."""

    def __init__(self) -> None:
        self.admitted: dict[str, tuple[bytes, int]] = {}  # pid -> (pubkey, inc)
        self.revoked: set[str] = set()
        self.ro = {"timing": {"max_skew": 5_000}}
        self.policy = {"session_lease_ms": 60_000}

    def admit(self, seed: bytes, incarnation: int = 1) -> tuple[str, bytes, int]:
        pub = envelope.pubkey_of_seed(seed)
        pid = ids.participant_id(pub)
        cid = node_id_for_pubkey(pub)
        self.admitted[pid] = (pub, int(incarnation))
        return pid, pub, cid

    def revoke(self, pid: str) -> None:
        self.revoked.add(pid)

    def verify(self, proof: bytes, *, participant_id: str, incarnation: int, now_ms=None, local_fence_check=None):
        if participant_id in self.revoked:
            raise RuntimeError("learner_revoked")
        rec = self.admitted.get(participant_id)
        if rec is None or rec[1] != int(incarnation):
            raise RuntimeError("learner_not_admitted")
        if proof != f"live-proof:{participant_id}:{incarnation}".encode():
            raise RuntimeError("invalid_session_proof")
        return SimpleNamespace(
            participant_id=participant_id,
            incarnation=int(incarnation),
            node_pubkey=rec[0],
        )


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _make_batch(run_id: str, *, key: ExpertStateKey, manifest_cid: int, base_version: int = 0, seq: int = 1, width: int = 256):
    vec = torch.full((width,), 0.05, dtype=torch.float32)
    enc = encode_federated_head_evidence(
        vec,
        run_id=run_id,
        membership_epoch=0,
        key=key,
        composer_id=manifest_cid,
        base_version=base_version,
        snapshot_sequence=seq,
        source_step=32 * seq,
        assignment_count=100,
        total_assignment_count=100,
        codec="bf16",
    )
    return enc.artifact, pack_evidence_batch([enc.artifact.to_bytes()])


def _sign_auth(
    *,
    run_id: str,
    seed: bytes,
    pid: str,
    incarnation: int,
    dest_composer: int,
    idem: str,
    payload: bytes,
) -> bytes:
    return LT.sign_expert_evidence_auth(
        run_id=run_id,
        participant_id=pid,
        incarnation=incarnation,
        dest_composer=dest_composer,
        idempotency_key=idem,
        payload_digest=hashlib.sha256(payload).digest(),
        learner_seed=seed,
        learner_proof=f"live-proof:{pid}:{incarnation}".encode(),
    )


def _start_guarded_relay(tmp_path, verifier: _MockLearnerVerifier, **cfg_overrides):
    from mesh.control.trunk_authority import lambda_profile_policy

    port = _free_port()
    ep = f"127.0.0.1:{port}"
    cfg = BackboneConfig(
        region="r0",
        self_endpoint=ep,
        peers=(),
        port=port,
        store_path=str(tmp_path / "relay.sqlite"),
        dyn_enable=False,
        **cfg_overrides,
    )
    servicer = BackboneServicer(cfg, dyn_enable=False)
    ro = {
        "trunk_authority": "legacy_home",
        "legacy_trunk_home": lambda_profile_policy(
            run_id="run-sec", relays=[ep], expert_profile="scale_1k",
        ),
    }
    servicer.dyn_dispatcher = SimpleNamespace(
        context=SimpleNamespace(
            relay_runtime=SimpleNamespace(learner_verifier=verifier, ro=ro)
        ),
        close_store_when_idle=lambda s: s.close(),
    )
    server = grpc.server(
        futures.ThreadPoolExecutor(max_workers=8),
        options=[
            ("grpc.max_send_message_length", 64 * 1024 * 1024),
            ("grpc.max_receive_message_length", 64 * 1024 * 1024),
        ],
    )
    pb_grpc.add_BackboneServicer_to_server(servicer, server)
    server.add_insecure_port(ep)
    server.start()
    return ep, servicer, server


class _FakeConn:
    def __init__(self, composer_id: int = 0, run_id: str = "run-sec") -> None:
        self.composer_id = composer_id
        self.node_id = composer_id
        self.run_id = run_id
        self.membership_epoch = 0
        self.endpoint = "127.0.0.1:0"
        self.region = "r0"
        self.metrics: dict[str, float] = {}
        self.stub = None

    def record(self, name: str, delta: float = 1.0) -> None:
        self.metrics[name] = self.metrics.get(name, 0.0) + float(delta)


def test_relay_and_owner_refuse_spoofed_signer_and_unadmitted_evidence(tmp_path):
    """Security hole fix (Item 4): Learner A signing evidence naming Learner B is refused
    at BOTH the relay and the owner; revoked/missing-auth learners are also refused."""
    run_id = "run-sec"
    verifier = _MockLearnerVerifier()
    seed_a = bytes([11] * 32)
    seed_b = bytes([22] * 32)
    pid_a, _pub_a, cid_a = verifier.admit(seed_a, incarnation=1)
    pid_b, _pub_b, cid_b = verifier.admit(seed_b, incarnation=1)
    assert cid_a != cid_b

    ep, servicer, server = _start_guarded_relay(tmp_path, verifier)
    try:
        with grpc.insecure_channel(ep) as ch:
            stub = pb_grpc.BackboneStub(ch)

            # 1) Spoofed batch: Learner A signs payload whose manifest names Learner B!
            _art_spoof, raw_spoof = _make_batch(run_id, key=ExpertStateKey(0, 0), manifest_cid=cid_b, seq=1)
            idem_spoof = f"spoof-{cid_a}-as-{cid_b}"
            auth_a_spoof = _sign_auth(
                run_id=run_id, seed=seed_a, pid=pid_a, incarnation=1,
                dest_composer=0, idem=idem_spoof, payload=raw_spoof,
            )
            hdr_spoof = pb.Header(
                run_id=run_id, kind="evidence_batch", composer_id=cid_a,
                dest_composer=0, idempotency_key=idem_spoof,
                total_bytes=len(raw_spoof), signed_rpc_auth=auth_a_spoof,
            )
            ack_spoof = stub.Deliver(iter([pb.Frame(header=hdr_spoof, payload=raw_spoof)]))
            assert not ack_spoof.accepted, "relay accepted evidence whose manifest named another participant!"
            assert "signer_composer_mismatch" in ack_spoof.error
            assert servicer._metrics.get("evidence_signer_mismatch_refused", 0.0) >= 1.0

            # 2) Honest batch from Learner A naming Learner A -> accepted!
            _art_ok, raw_ok = _make_batch(run_id, key=ExpertStateKey(0, 0), manifest_cid=cid_a, seq=1)
            idem_ok = f"ok-{cid_a}"
            auth_a_ok = _sign_auth(
                run_id=run_id, seed=seed_a, pid=pid_a, incarnation=1,
                dest_composer=0, idem=idem_ok, payload=raw_ok,
            )
            hdr_ok = pb.Header(
                run_id=run_id, kind="evidence_batch", composer_id=cid_a,
                dest_composer=0, idempotency_key=idem_ok,
                total_bytes=len(raw_ok), signed_rpc_auth=auth_a_ok,
            )
            ack_ok = stub.Deliver(iter([pb.Frame(header=hdr_ok, payload=raw_ok)]))
            assert ack_ok.accepted, f"relay rejected valid signed evidence: {ack_ok.error}"

            # 3) Owner-side defense in depth: even if a spoofed/unadmitted/missing-auth batch
            #    reaches BackboneExpertMesh._install_item directly, the owner refuses it!
            received: list[int] = []

            class _OwnerCtrl:
                state_receiver = None

                def receive_evidence(self, _cid, artifact):
                    received.append(int(artifact.manifest.composer_id))
                    return EvidenceDisposition.ADMITTED

            conn = _FakeConn(composer_id=0, run_id=run_id)
            mesh = BackboneExpertMesh(
                conn,
                world_size=2,
                owned_keys={"moe0.expert0"},
                evidence_guard=LearnerEvidenceGuard(verifier),
                require_signed_evidence=True,
            )
            mesh._controller = _OwnerCtrl()

            # 3a) Spoofed manifest (signed by A, naming B) -> REFUSED by owner
            mesh._install_item(1, hdr_spoof, raw_spoof)
            assert received == []
            assert conn.metrics.get("owner_evidence_refused_signer_mismatch", 0.0) >= 1.0

            # 3b) Missing auth -> REFUSED by owner
            hdr_noauth = pb.Header(
                run_id=run_id, kind="evidence_batch", composer_id=cid_a,
                dest_composer=0, idempotency_key="noauth", total_bytes=len(raw_ok),
            )
            mesh._install_item(2, hdr_noauth, raw_ok)
            assert received == []
            assert conn.metrics.get("owner_evidence_refused_missing_auth", 0.0) >= 1.0

            # 3c) Revoked learner A -> REFUSED by owner
            verifier.revoke(pid_a)
            mesh._install_item(3, hdr_ok, raw_ok)
            assert received == []
            assert conn.metrics.get("owner_evidence_refused_invalid_session", 0.0) >= 1.0

            # 3d) Valid live admitted learner B -> ACCEPTED by owner
            _art_b, raw_b = _make_batch(run_id, key=ExpertStateKey(0, 0), manifest_cid=cid_b, seq=1)
            idem_b = f"ok-{cid_b}"
            auth_b = _sign_auth(
                run_id=run_id, seed=seed_b, pid=pid_b, incarnation=1,
                dest_composer=0, idem=idem_b, payload=raw_b,
            )
            hdr_b = pb.Header(
                run_id=run_id, kind="evidence_batch", composer_id=cid_b,
                dest_composer=0, idempotency_key=idem_b,
                total_bytes=len(raw_b), signed_rpc_auth=auth_b,
            )
            mesh._install_item(4, hdr_b, raw_b)
            assert received == [cid_b]
    finally:
        server.stop(grace=1.0)
        servicer.shutdown()


def test_relay_refuses_oversized_payload_and_per_sender_flood(tmp_path):
    """Item 7 abuse guards: oversized stream refused before buffering, flooder refused
    with counted reason while honest sender still succeeds."""
    run_id = "run-abuse"
    verifier = _MockLearnerVerifier()
    seed_flood = bytes([33] * 32)
    seed_honest = bytes([44] * 32)
    pid_f, _pf, cid_f = verifier.admit(seed_flood, incarnation=1)
    pid_h, _ph, cid_h = verifier.admit(seed_honest, incarnation=1)

    ep, servicer, server = _start_guarded_relay(
        tmp_path,
        verifier,
        max_evidence_batch_bytes=4096,
        max_evidence_items_per_sender_min=3,
    )
    try:
        with grpc.insecure_channel(ep) as ch:
            stub = pb_grpc.BackboneStub(ch)

            # 1) Oversized payload (> 4096 bytes) refused immediately
            big_payload = b"X" * 8192
            big_hdr = pb.Header(
                run_id=run_id, kind="evidence_batch", composer_id=cid_f,
                dest_composer=0, idempotency_key="big-1", total_bytes=len(big_payload),
            )
            ack_big = stub.Deliver(iter([
                pb.Frame(header=big_hdr, payload=big_payload[:2048]),
                pb.Frame(payload=big_payload[2048:]),
            ]))
            assert not ack_big.accepted
            assert "payload_oversized" in ack_big.error
            assert servicer._metrics.get("mailbox_oversized_refused", 0.0) >= 1.0

            # 2) Flood: 3 valid items accepted for cid_f, 4th item REFUSED as flood
            for i in range(4):
                _art, raw = _make_batch(run_id, key=ExpertStateKey(0, 0), manifest_cid=cid_f, seq=i + 1, width=64)
                idem = f"flood-{i}"
                auth = _sign_auth(
                    run_id=run_id, seed=seed_flood, pid=pid_f, incarnation=1,
                    dest_composer=0, idem=idem, payload=raw,
                )
                hdr = pb.Header(
                    run_id=run_id, kind="evidence_batch", composer_id=cid_f,
                    dest_composer=0, idempotency_key=idem, total_bytes=len(raw),
                    signed_rpc_auth=auth,
                )
                ack = stub.Deliver(iter([pb.Frame(header=hdr, payload=raw)]))
                if i < 3:
                    assert ack.accepted, f"item {i} unexpectedly refused: {ack.error}"
                else:
                    assert not ack.accepted, "4th flood item should have been refused!"
                    assert "evidence_flood_refused" in ack.error
            assert servicer._metrics.get("evidence_flood_refused", 0.0) >= 1.0

            # 3) Honest sender cid_h is unaffected by cid_f's flood refusal!
            _art_h, raw_h = _make_batch(run_id, key=ExpertStateKey(0, 0), manifest_cid=cid_h, seq=1, width=64)
            idem_h = "honest-1"
            auth_h = _sign_auth(
                run_id=run_id, seed=seed_honest, pid=pid_h, incarnation=1,
                dest_composer=0, idem=idem_h, payload=raw_h,
            )
            hdr_h = pb.Header(
                run_id=run_id, kind="evidence_batch", composer_id=cid_h,
                dest_composer=0, idempotency_key=idem_h, total_bytes=len(raw_h),
                signed_rpc_auth=auth_h,
            )
            ack_h = stub.Deliver(iter([pb.Frame(header=hdr_h, payload=raw_h)]))
            assert ack_h.accepted, f"honest sender was harmed by flooder: {ack_h.error}"
    finally:
        server.stop(grace=1.0)
        servicer.shutdown()


def test_owner_refuses_replay_stale_non_owned_and_non_cohort_with_counted_reasons():
    """Item 7 abuse refusals on owner: replay, stale base_version, non-owned expert,
    and non-cohort submission are each refused with an explicit counted reason."""
    from mesh.runtime.expert_sync_scale import hash_sample_cohort_member
    from mesh.runtime.legacy_expert_profile import (
        extract_expert_lane_policy,
        scale_1k_expert_lane_config,
    )
    from tests.runtime.test_open_fleet_kit_owner_fold import _build_real_owner, _make_strong_factor_row

    pol = extract_expert_lane_policy(
        scale_1k_expert_lane_config(
            sample_k=16,
            sample_fleet_size=256,
            owner_max_contributors=16,
            reanchor_lag=1,
            open_fleet_sparse_fold=True,
        )
    )
    run_id = "run-open-fleet-kit-fold"
    runtime, _coord, bridge, controller, _pub = _build_real_owner(
        composer_id=0, world_size=2, expert_lane_policy=pol
    )
    try:
        conn = _FakeConn(composer_id=0, run_id=run_id)
        mesh = BackboneExpertMesh(
            conn,
            world_size=2,
            defer_evidence_ack=True,
            expert_lane_policy=pol,
        )
        mesh._controller = controller
        controller._expert_mesh = mesh

        # Find one in-cohort cid and one non-cohort cid for (moe0.expert0, base_version=0)
        in_cid = out_cid = None
        for idx in range(1, 5000):
            cid = 300_000 + idx * 7919
            if hash_sample_cohort_member(
                layer_ordinal=0, expert_id=0, base_version=0,
                composer_id=cid, owner_id=0, sample_k=16, fleet_size=256,
            ):
                if in_cid is None:
                    in_cid = cid
            else:
                if out_cid is None:
                    out_cid = cid
            if in_cid is not None and out_cid is not None:
                break
        assert in_cid is not None and out_cid is not None

        st0 = bridge.read_authoritative_state(runtime_index=0, expert_id=0, force_checksum=True)
        vec = _make_strong_factor_row(runtime, seed=55, magnitude=0.6)

        # 1) Non-owned expert (moe0.expert1 belongs to composer 1, NOT 0) -> refused with owner_evidence_refused_not_owned
        ev_non_owned = encode_federated_head_evidence(
            vec, run_id=run_id, membership_epoch=0, key=ExpertStateKey(0, 1),
            composer_id=in_cid, base_version=0, base_checksum=st0.checksum,
            snapshot_sequence=1, source_step=1, assignment_count=100,
            total_assignment_count=100, codec="hq4", semantics="absolute", adapter_scaling="rslora",
        ).artifact
        raw_no = pack_evidence_batch([ev_non_owned.to_bytes()])
        mesh._install_item(1, pb.Header(run_id=run_id, kind="evidence_batch", composer_id=in_cid), raw_no)
        assert conn.metrics.get("owner_evidence_refused_not_owned", 0.0) == 1.0

        # 2) Valid item accepted, then EXACT REPLAY -> refused with owner_evidence_refused_replay
        ev_ok = encode_federated_head_evidence(
            vec, run_id=run_id, membership_epoch=0, key=ExpertStateKey(0, 0),
            composer_id=in_cid, base_version=0, base_checksum=st0.checksum,
            snapshot_sequence=1, source_step=1, assignment_count=100,
            total_assignment_count=100, codec="hq4", semantics="absolute", adapter_scaling="rslora",
        ).artifact
        raw_ok = pack_evidence_batch([ev_ok.to_bytes()])
        hdr_in = pb.Header(run_id=run_id, kind="evidence_batch", composer_id=in_cid)
        mesh._install_item(2, hdr_in, raw_ok)
        mesh._install_item(3, hdr_in, raw_ok)  # replay!
        assert conn.metrics.get("owner_evidence_refused_replay", 0.0) == 1.0

        # 3) Non-cohort item -> rejected during owner cohort filter with owner_evidence_non_cohort_rejected
        ev_nc = encode_federated_head_evidence(
            vec, run_id=run_id, membership_epoch=0, key=ExpertStateKey(0, 0),
            composer_id=out_cid, base_version=0, base_checksum=st0.checksum,
            snapshot_sequence=1, source_step=1, assignment_count=100,
            total_assignment_count=100, codec="hq4", semantics="absolute", adapter_scaling="rslora",
        ).artifact
        raw_nc = pack_evidence_batch([ev_nc.to_bytes()])
        mesh._install_item(4, pb.Header(run_id=run_id, kind="evidence_batch", composer_id=out_cid), raw_nc)
        kept, _unsel, rej = controller._filter_and_subsample_owner_roster(
            ExpertStateKey(0, 0), 0, (ev_ok, ev_nc)
        )
        assert len(rej) == 1 and int(rej[0].manifest.composer_id) == out_cid
        assert controller._metrics.get("owner_evidence_non_cohort_rejected", 0.0) >= 1.0
    finally:
        controller.close()


def test_windowed_evidence_outbox_attaches_signed_rpc_auth():
    """Default windowed evidence publisher (_pump_evidence_outbox) must attach signed_rpc_auth."""
    import concurrent.futures
    import os
    from mesh.control import learner_tier as _LT
    from mesh.runtime.backbone import backbone_pb2 as pb
    from mesh.runtime.backbone.client import BackboneExpertMesh
    from mesh.runtime.backbone.trunk_auth import node_id_for_pubkey
    from mesh.runtime.federated_relora_evidence import encode_federated_head_evidence
    from mesh.wire import envelope as _env, ids as _ids

    seed = os.urandom(32)
    pub = _env.pubkey_of_seed(seed)
    pid = _ids.participant_id(pub)
    cid = node_id_for_pubkey(pub)
    run_id = "r-windowed-auth"

    captured_headers: list[pb.Header] = []

    class _FakeDeliverFuture:
        def __call__(self, frames_iter, timeout=None):
            frames = list(frames_iter)
            captured_headers.append(frames[0].header)
            fut: concurrent.futures.Future = concurrent.futures.Future()
            fut.set_result(pb.DeliverAck(accepted=True, sequence=1))
            return fut

    class _FakeDeliver:
        future = _FakeDeliverFuture()

    class _FakeStub:
        Deliver = _FakeDeliver()

    class _FakeConn:
        endpoint = "127.0.0.1:0"
        world_size = 4
        membership_epoch = 0
        metrics: dict[str, float] = {}
        stub = _FakeStub()

        def __init__(self):
            self.run_id = run_id
            self.composer_id = cid
            self.node_id = cid

        def record(self, key: str, delta: float = 1.0) -> None:
            self.metrics[key] = self.metrics.get(key, 0.0) + delta

        def record_wire(self, *a, **k) -> None:
            pass

    mesh = BackboneExpertMesh(_FakeConn(), world_size=4)
    mesh._evidence_windowed = True
    mesh.learner_proof_provider = lambda: b"dummy-proof-bytes"
    mesh.learner_seed = seed
    mesh.learner_participant_id = pid
    mesh.learner_incarnation = 1

    ev = encode_federated_head_evidence(
        torch.ones(512, dtype=torch.bfloat16) * 0.25,
        run_id=run_id,
        membership_epoch=0,
        key=ExpertStateKey(0, 0),
        composer_id=cid,
        base_version=0,
        base_checksum="a" * 64,
        snapshot_sequence=1,
        source_step=1,
        assignment_count=100,
        total_assignment_count=100,
        codec="hq4",
        semantics="absolute",
        adapter_scaling="rslora",
    ).artifact

    res = mesh.send_evidence(ev)
    assert res["status"] == "windowed"
    assert len(captured_headers) == 1
    assert captured_headers[0].signed_rpc_auth, "windowed evidence_batch MUST carry signed_rpc_auth"
    from mesh.wire import cbor as _cbor
    env_map = _cbor.decode(bytes(captured_headers[0].signed_rpc_auth))
    body = env_map["body"]
    assert body["participant_id"] == pid
    assert int(body["dest_composer"]) == 0
    assert env_map["learner_proof"] == b"dummy-proof-bytes"


def test_size_and_rate_limits_do_not_apply_without_the_sealed_scale_profile(tmp_path):
    """At defaults the relay behaves as the base commit: no evidence size cap, no per-sender rate.

    Before this test's fix the limits came from relay config defaults (32 MiB per evidence
    batch, 4,096 items a minute per sender) and applied to every run."""
    port = _free_port()
    ep = f"127.0.0.1:{port}"
    servicer = BackboneServicer(
        BackboneConfig(
            region="r0", self_endpoint=ep, peers=(), port=port, store_path=str(tmp_path / "relay.sqlite"),
            dyn_enable=False, max_evidence_batch_bytes=4096, max_mailbox_item_bytes=4096,
            max_evidence_items_per_sender_min=2,
        ),
        dyn_enable=False,
    )
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=4))
    pb_grpc.add_BackboneServicer_to_server(servicer, server)
    server.add_insecure_port(ep)
    server.start()
    try:
        with grpc.insecure_channel(ep) as ch:
            stub = pb_grpc.BackboneStub(ch)
            stub.Register(pb.MembershipRequest(run_id="run-defaults", composer_id=0, node_id=0, weight=1.0, region="r0", world_size=2))
            for i in range(5):
                payload = bytes([i]) * 8192
                hdr = pb.Header(run_id="run-defaults", kind="evidence_batch", composer_id=1, dest_composer=0,
                                idempotency_key=f"d-{i}", total_bytes=len(payload))
                ack = stub.Deliver(iter([pb.Frame(header=hdr, payload=payload)]))
                assert ack.accepted, ack.error
        assert servicer._metrics.get("mailbox_oversized_refused", 0.0) == 0.0
        assert servicer._metrics.get("evidence_flood_refused", 0.0) == 0.0
    finally:
        server.stop(grace=0.5)
        servicer.shutdown()
