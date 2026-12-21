"""Real dynamic fleet owner OS process (zero pre-sealed identities).

Implements the hybrid architecture's stable owner role:
  1. Generates a fresh Ed25519 identity at runtime and obtains a validator-quorum
     admission record over pinned HTTPS TLS from the separate validator processes.
  2. Joins the control plane as a real member (``DynJoin.Join`` + signed
     heartbeats via ``DynHeartbeatSink``), exercising the real mixed fleet
     (control-plane owners + two-tier learners).
  3. Registers its expert owner mailbox on a relay (``BackboneStub.Register``),
     continuously drains incoming learner ``Deliver`` evidence via
     ``BackboneStub.Poll``, verifies every evidence payload, performs real
     3x-median norm-clipped weighted folds, and publishes folded ``MEXP1\\0``
     expert states via ``BackboneStub.PublishState``.
  4. Participates in trunk consensus on all fragments as a real ``owner=True``
     roster member (satisfying sealed ``quorum_owners=1`` and ``W_full > 0``
     under ``memory_mode='candidate'``), recording submissions, home-signed
     receipts, and install journal for the independent oracle.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import logging
import math
import os
import signal
import struct
import threading
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

import grpc
import numpy as np

from mesh.discovery.client import DiscoveryClient
from mesh.identity.keys import NodeIdentity
from mesh.participant import boot as PBoot
from mesh.participant import session as SS
from mesh.participant.backends.synthetic.layout import load_layouts_from_genesis
from mesh.participant.backends.synthetic.payloads import (
    EXPERT_FOLD_MAGIC,
    build_trunk_offer,
    verify_expert_fold_payload,
)
from mesh.runtime.backbone import backbone_pb2 as pb
from mesh.runtime.backbone import backbone_pb2_grpc as pb_grpc
from mesh.runtime.backbone.trunk_auth import LearnerTrunkAuth, node_id_for_pubkey
from mesh.runtime.backbone.trunk_transport import (
    RelayLearnerTransport,
    TrunkSendRefused,
    TrunkTransportError,
)
from mesh.runtime.trunk_syncer.wire import ACCEPTED, KIND_UPDATE, cid_of
from mesh.sim.validator_node import pinned_https_json
from mesh.wire import ids
from mesh.wire.status import DynError, DynStatus as D

logger = logging.getLogger("sim_expert_owner")


def _parse_layer_expert(wire_key: str) -> tuple[int, int]:
    """Parse ``l<L>_e<E>`` or ``moe<L>.expert<E>`` into ``(layer_index, expert_id)``."""
    import re as _re

    m = _re.match(r"^(?:l(\d+)_e(\d+)|moe(\d+)\.expert(\d+))$", str(wire_key).strip())
    if m is None:
        return 0, 0
    if m.group(1) is not None:
        return int(m.group(1)), int(m.group(2))
    return int(m.group(3)), int(m.group(4))


def encode_owner_fold_state(
    *,
    owner_composer_id: int,
    wire_key: str,
    fold_version: int,
    contributor_ids: Sequence[str],
    state_vec: np.ndarray,
    run_id: str = "sim-run",
    source_step: int = 1,
) -> bytes:
    """Encode a real production ``MEXP1\\0`` + ``FRS2`` ``ExpertStateArtifact`` keyframe
    that passes relay ``ExpertVersionLog.append`` and ``keyframe_head_fields_from_frame``
    (including full nested decode verification)."""
    import torch
    from mesh.runtime.async_expert_state import ExpertStateArtifact, ExpertStateKey
    from mesh.runtime.federated_relora_state import encode_federated_expert_state

    arr = np.ascontiguousarray(state_vec, dtype=np.float32).reshape(-1)
    # Pad/slice to 64 elements for compact, deterministic ternary projection
    if arr.size < 64:
        padded = np.zeros(64, dtype=np.float32)
        padded[: arr.size] = arr
        arr = padded
    else:
        arr = arr[:64]
    scale = float(np.max(np.abs(arr))) if arr.size else 1.0
    if not (scale > 0.0 and np.isfinite(scale)):
        scale = 1.0
    normed = arr / scale
    codes_np = np.where(normed > 0.25, 1, np.where(normed < -0.25, -1, 0)).astype(np.int8)
    codes_t = torch.from_numpy(codes_np.copy())
    alphas_t = torch.tensor([scale, scale, scale, scale], dtype=torch.float32)
    carry_t = torch.from_numpy((arr - codes_np.astype(np.float32) * scale).copy()).to(torch.bfloat16)

    enc = encode_federated_expert_state(
        torch.zeros_like(codes_t),
        codes_t,
        alphas_t,
        carry_t,
        kind="keyframe",
        base_version=-1,
        new_version=int(fold_version),
        scale_version=int(fold_version),
    )
    layer_idx, expert_id = _parse_layer_expert(wire_key)
    art = ExpertStateArtifact.create(
        run_id=str(run_id),
        membership_epoch=1,
        key=ExpertStateKey(layer_index=layer_idx, expert_id=expert_id),
        kind="keyframe",
        codec="federated_relora_state_v2",
        base_version=-1,
        new_version=int(fold_version),
        update_id=f"owner-{int(owner_composer_id)}-{layer_idx}-{expert_id}-v{int(fold_version)}",
        source_step=int(source_step),
        activation_step=int(source_step),
        base_checksum="",
        new_checksum=enc.state_checksum,
        payload=enc.payload,
        writer_term=0,
        lineage_epoch=1,
    )
    return art.to_bytes()


def verify_owner_fold_state(raw: bytes) -> dict[str, Any]:
    """Torch-free verification of a real ``MEXP1\\0`` + ``FRS2`` ``ExpertStateArtifact`` frame."""
    from mesh.runtime.backbone.store import keyframe_head_fields_from_frame

    fields = keyframe_head_fields_from_frame(bytes(raw), verify_nested_decode=False)
    if fields is None:
        raise ValueError("invalid ExpertStateArtifact MEXP1/FRS2 frame")
    return dict(fields)


def _extract_evidence_vector(raw: bytes, *, expected_seed: int, dim: int = 256) -> tuple[dict[str, Any], np.ndarray]:
    """Verify a learner's deterministic ``MEXP1\\0`` evidence frame and project its body to fp32."""
    man = verify_expert_fold_payload(raw, expected_seed=expected_seed)
    man_len = struct.unpack_from("<I", raw, len(EXPERT_FOLD_MAGIC))[0]
    body = raw[len(EXPERT_FOLD_MAGIC) + 4 + man_len :]
    u8 = np.frombuffer(body, dtype=np.uint8)
    # Deterministic zero-centered float32 gradient vector of fixed dimension
    if u8.size >= dim:
        vec = (u8[:dim].astype(np.float32) - 127.5) * np.float32(1e-3 / 127.5)
    else:
        padded = np.zeros(dim, dtype=np.float32)
        padded[: u8.size] = (u8.astype(np.float32) - 127.5) * np.float32(1e-3 / 127.5)
        vec = padded
    return man, vec


def fold_evidence_cohort(
    prev_state: np.ndarray,
    vectors: Sequence[np.ndarray],
    *,
    lr: float = 0.5,
) -> tuple[np.ndarray, int]:
    """Real 3x-median norm-clipped weighted fold matching ``the expert lane`` rules."""
    if not vectors:
        return prev_state, 0
    norms = [float(np.linalg.norm(v.astype(np.float64))) for v in vectors]
    clipped = 0
    clip_lim = float("inf")
    if len(norms) >= 4:
        med = float(np.median(norms))
        if med > 0.0:
            clip_lim = 3.0 * med
    acc = np.zeros_like(prev_state, dtype=np.float32)
    for v, n in zip(vectors, norms):
        if n > clip_lim > 0.0:
            acc = acc + v * np.float32(clip_lim / n)
            clipped += 1
        else:
            acc = acc + v
    mean_v = acc / np.float32(len(vectors))
    return (prev_state + mean_v * np.float32(lr)).astype(np.float32, copy=False), clipped


class DynamicOwnerProcess:
    """Runs one real dynamic owner node (expert folding + trunk owner quorum)."""

    def __init__(self, spec: Mapping[str, Any]) -> None:
        self.spec = dict(spec)
        self.owner_index = int(spec["owner_index"])
        self.composer_id = int(spec["composer_id"])
        self.work_dir = Path(spec["work_dir"]).resolve()
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self.ready_path = Path(spec["ready_out"])
        self.roster_ready_path = Path(spec["roster_ready_file"])
        self.result_path = Path(spec["result_out"])
        self.relay_ep = str(spec["relay_endpoint"])
        self.trunk_relays = tuple(spec["trunk_relays"])
        self.trust_dir = Path(spec["trust_dir"])
        self.sidecar_ctl = str(spec["sidecar_ctl"])
        self.admission_url = str(spec["admission_url"])
        self.admission_tls_sha256 = bytes.fromhex(str(spec["admission_tls_sha256"]))
        self.genesis_dir = Path(spec["genesis_dir"])
        self.home_pubkeys = {str(k): bytes.fromhex(v) for k, v in (spec.get("home_pubkeys") or {}).items()}
        self.package_digest = bytes.fromhex(str(spec["package_digest"]))
        self.run_epoch = int(spec.get("run_epoch", 0))
        self.seed = int(spec.get("seed", 1337))
        self.step_time_s = float(spec.get("step_time_s", 0.25))
        self.steps_per_round = int(spec.get("steps_per_round", 24))
        self.tokens_per_step = int(spec.get("tokens_per_step", 4096))
        self.stop_event = threading.Event()

        self.layouts, self.genesis_digests, _ = load_layouts_from_genesis(self.genesis_dir)
        self._frag_version: dict[int, int] = {fid: 0 for fid in self.layouts}
        self._frag_digest: dict[int, str] = {fid: self.genesis_digests[fid] for fid in self.layouts}
        self._frag_term: dict[int, int] = {fid: 1 for fid in self.layouts}

        self.participant_id = ""
        self.node_id = 0
        self.incarnation = 1
        self.pubkey_hex = ""
        self._binding: dict[str, Any] = {}
        self._run_object: dict[str, Any] = {}
        self._lock = threading.Lock()

        # Telemetry & oracle data
        self.evidence_received = 0
        self.evidence_verified = 0
        self.evidence_rejected = 0
        self.folds_performed = 0
        self.norms_clipped = 0
        self.states_published = 0
        self.trunk_offers_sent = 0
        self.trunk_offers_accepted = 0
        self.trunk_installs = 0
        self.refusals: Counter = Counter()
        self.errors: list[str] = []
        self.submissions: list[dict[str, Any]] = []
        self.signed_receipts: list[dict[str, Any]] = []
        self.install_journal: list[dict[str, Any]] = []
        self.folded_keys: dict[str, int] = {}

    def _boot(self) -> tuple[NodeIdentity, bytes, SS.RelayPool, SS.DynHeartbeatSink, RelayLearnerTransport]:
        ident = NodeIdentity.start(self.work_dir / "vol")
        seed = bytes(ident.seed)
        self._node_seed = seed
        pubkey = bytes(ident.node_pubkey)
        pid = ids.participant_id(pubkey)
        nid = node_id_for_pubkey(pubkey)
        self.participant_id = pid
        self.node_id = nid
        self.pubkey_hex = pubkey.hex()

        # 1. Dynamic validator-quorum admission over pinned HTTPS TLS
        # (a run that seals attestation: the kit's owners are the operator's own machines and attest with
        # the class the kit configured for them, as any admitted node must)
        att_fields: dict[str, Any] = {}
        att_spec = self.spec.get("attestation")
        if isinstance(att_spec, Mapping):
            from mesh.participant.attest import client as _AC
            from mesh.sim.validator_node import _load_run_object
            vol = self.work_dir / "vol"
            (vol / _AC.CONFIG_FILE).write_text(json.dumps(att_spec["config"]), encoding="utf-8")

            def _post(path: str, body: Mapping[str, Any]) -> Mapping[str, Any]:
                return pinned_https_json(f"{self.admission_url.rstrip('/')}{path}", body,
                                         tls_sha256=self.admission_tls_sha256, timeout_s=30.0)[1]
            digest = _AC.admission_digest_for(vol, run_object=_load_run_object(Path(att_spec["run_object"])),
                                              node_seed=seed, post=_post)
            if digest is not None:
                att_fields["attestation_digest_b64"] = base64.b64encode(digest).decode("ascii")
        code, resp = pinned_https_json(
            f"{self.admission_url.rstrip('/')}/admit",
            {
                "node_pubkey_hex": pubkey.hex(),
                "capacity_class": "spark-gb10-128",
                "incarnation_min": 1,
                "incarnation_max": 1000,
                **att_fields,
            },
            tls_sha256=self.admission_tls_sha256,
            timeout_s=20.0,
        )
        if code != 200 or not resp.get("ok"):
            raise RuntimeError(f"owner admission failed ({code}): {resp}")
        join_token = base64.b64decode(resp["join_token_b64"])

        # 2. Trust anchors & HeadKeeper via pxp2p sidecar
        dyn_dir = self.work_dir / "dyn"
        dyn_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
        disc = DiscoveryClient(self.sidecar_ctl, timeout=20.0)
        root = SS.read_image_root(self.trust_dir)
        deadline = time.monotonic() + 45.0
        anchors = None
        while time.monotonic() < deadline and not self.stop_event.is_set():
            try:
                anchors = SS.TrustAnchors.from_discovery(root, disc, now_ms=int(time.time_ns() // 1_000_000))
                break
            except Exception:
                self.stop_event.wait(0.3)
        if anchors is None:
            raise RuntimeError("owner timed out fetching trust anchors")
        self._binding = dict(anchors.binding)

        keeper = SS.HeadKeeper(
            anchors,
            disc,
            floor_path=dyn_dir / SS.HEAD_FLOOR_FILE,
            store=SS.ClosureStore(dyn_dir / SS.CLOSURE_DIR),
            supported_run_versions=(1, 2),
        )
        keeper.cancel = self.stop_event
        keeper.deadline = time.monotonic() + 60.0
        accepted = None
        for _ in range(40):
            try:
                accepted = keeper.adopt()
                break
            except DynError:
                self.stop_event.wait(0.25)
        if accepted is None:
            raise RuntimeError("owner unable to adopt ControlHead")
        self._run_object = dict(accepted.run_object)
        ro = self._run_object
        timing = dict(ro["timing"])

        # 3. Real DynJoin.Join as a control-plane member (mixed fleet: owners in heads, learners in tier)
        from mesh.participant.rpc import client_factory as _relay_client_factory
        pool = SS.RelayPool(
            accepted.relay_set,
            selection=ro.get("selection") or None,
            seed=int.from_bytes(ids.sha256(pubkey)[:8], "big"),
            rpc_factory=_relay_client_factory(ro),   # the run's sealed connection deadline, if any
        )
        floor_path = dyn_dir / SS.PARTICIPANT_FLOOR_FILE
        floor = SS.read_participant_floor(floor_path, self._binding["run_genesis_id"])
        request = PBoot.build_join_request(
            seed,
            **self._binding,
            launch_generation=int(ident.launch_generation),
            launch_nonce=bytes(ident.launch_nonce),
            expected_participant_floor=floor,
            protocol_version=PBoot.PROTOCOL_VERSION,
            package_digest=self.package_digest,
        )
        join_signer = SS.make_signer(seed, self._binding, incarnation=0, package_digest=self.package_digest, node_identity=ident)
        preimage = PBoot.join_preimage(request, join_token)

        class _JoinCtx:
            cancel = self.stop_event
            deadline_monotonic = time.monotonic() + 60.0

        reply = PBoot.run_join(
            pool,
            signed_rpc_auth=join_signer.sign("Join", preimage),
            join_request=request,
            join_token=join_token,
            ctx=_JoinCtx(),
            retry_interval_s=0.3,
            resign=lambda: join_signer.sign("Join", preimage),
        )
        outcome = PBoot.verify_join_reply(
            reply.body,
            control_pubkey=anchors.control_pubkey,
            trust=keeper.trust,
            binding=self._binding,
            participant_id=pid,
            node_pubkey=pubkey,
            launch_generation=int(ident.launch_generation),
            capacity_classes=set(ro["allowed_capacity_classes"]),
            fenced=SS.fenced_set(keeper.accepted, keeper.fetch),
        )
        SS.write_participant_floor(floor_path, self._binding["run_genesis_id"], int(ident.launch_generation))
        incarnation = int(outcome.reply["incarnation"])
        self.incarnation = incarnation

        signer = SS.make_signer(seed, self._binding, incarnation=incarnation, package_digest=self.package_digest)
        pool.set_signer(signer)
        sink = SS.DynHeartbeatSink(
            pool,
            seed=seed,
            binding=self._binding,
            participant_id=pid,
            incarnation=incarnation,
            signer=signer,
            rank_count=int(ro["rank_count"]),
            timing_ms=timing,
            cancel=self.stop_event,
        )
        # Send 2 advancing heartbeats for training_entitled=True
        from types import SimpleNamespace
        from mesh.participant.session import RETRYABLE as _RETRYABLE
        for seq_i in (1, 2):
            # A member's heartbeat that is refused "try again" is sent again, as the production supervisor's
            # loop sends it: with the control store's voters in three regions the relays' services were not
            # all up when this owner's first heartbeat arrived, and one refusal ended the owner and the run.
            _hb_until = time.monotonic() + 240.0
            _hb_sent_again = False
            while True:
                rep = SimpleNamespace(
                    participant_id=pid,
                    incarnation=incarnation,
                    sequence=seq_i,
                    time_unix_ms=int(time.time_ns() // 1_000_000),
                    rank_progress=[seq_i] * int(sink.rank_count),
                    **self._binding,
                )
                try:
                    sink.submit(rep)
                    break
                except DynError as _hb_exc:
                    if _hb_exc.status in (D.REPLAY, D.REFUSED_REPLAY):
                        # The heartbeat was applied and its answer came late or not at all (this loop sent it
                        # again, or the session client did inside one submit: with the control store's voters
                        # in three regions the first answer takes longer than the client waits): its sequence
                        # is taken, which is what this loop wanted. A production member goes on to its next
                        # heartbeat in the same case.
                        logger.warning("owner-%d first heartbeats: sequence %d was already applied (%s)",
                                       self.owner_index, seq_i, _hb_exc.status.name)
                        break
                    # HEAD_STALE at start: the relay's newest head is older than its bound for a moment (seen on a
                    # loaded host with voters in three regions); the next head ends it, and a member asks again.
                    if (_hb_exc.status not in _RETRYABLE and _hb_exc.status != D.HEAD_STALE) \
                            or time.monotonic() > _hb_until or self.stop_event.is_set():
                        raise
                    _hb_sent_again = True
                    logger.warning("owner-%d first heartbeats: %s; sending again", self.owner_index, _hb_exc.status.name)
                    self.stop_event.wait(2.0)

        # 4. Trunk transport with real Ed25519 auth
        # Sealed update_guards (absent: neither): sign the scalars, cite completed grants in offers.
        from mesh.guards import grant_citation as _GC
        self._signer = signer
        self._citations = _GC.ledger_for(self._run_object, pid, incarnation)
        trunk_auth = LearnerTrunkAuth(
            run_id=str(self._binding["run_id"]),
            participant_id=pid,
            node_id=nid,
            seed=seed,
            pubkey=pubkey,
            join_token_bytes=join_token,
            home_pubkeys=self.home_pubkeys,
            require_home_signatures=LearnerTrunkAuth.needs_home_signatures(self._run_object),   # hook of the security lane (F1)
            **({"bind_scalars": True} if _GC.scalars_bound(self._run_object) else {}),
        )
        trunk_transport = RelayLearnerTransport(
            list(self.trunk_relays),
            run_id=str(self._binding["run_id"]),
            node_id=nid,
            timeout_s=30.0,
            max_attempts=3,
            backoff_s=0.25,
            backoff_max_s=3.0,
            blocking=True,
            shard_reads=True,
            prefer_local=False,
            auth=trunk_auth,
        )
        return ident, join_token, pool, sink, trunk_transport

    def _objective_kwargs(self) -> dict[str, Any]:
        """Sealed held-out loss probe: honest synthetic updates descend the synthetic objective."""
        from mesh.guards.loss_probe_service import synthetic_objective_bias
        bias = synthetic_objective_bias(self._run_object)
        return {"objective_bias": bias} if bias else {}

    def _run_grant_loop(self) -> None:
        """Take one data grant per trunk window and complete it (sealed grant-bound weights only)."""
        from mesh.control import txn as T
        from mesh.data.trainer import GrpcGrantTransport
        from mesh.runtime.backbone.tls import make_grpc_channel
        from mesh.wire.status import DynError

        ch = make_grpc_channel(self.trunk_relays[self.node_id % len(self.trunk_relays)])
        gt = GrpcGrantTransport(ch, self._signer.sign, timeout_s=15.0)
        seq = 0
        period = max(0.5, self.step_time_s * self.steps_per_round * 0.9)
        while not self.stop_event.is_set():
            body = {"participant_id": self.participant_id, "incarnation": self.incarnation, "request_seq": seq}
            try:
                reply = gt("Issue", body)
                ok = bool(reply.ok)
                why = "" if ok else reply.status.name
            except DynError as exc:
                ok, why, reply = False, exc.status.name, None
            except Exception as exc:  # noqa: BLE001
                ok, why, reply = False, type(exc).__name__, None
            if not ok:
                with self._lock:
                    self.refusals[f"owner_grant_issue:{why}"] += 1
                self.stop_event.wait(1.0)
                continue
            gt.acknowledge("Issue", body)
            seq += 1
            gdoc = dict(reply.body)
            rng = gdoc.get("range") if isinstance(gdoc.get("range"), dict) else gdoc
            vi = rng.get("visit_interval") if isinstance(rng, dict) else None
            rid = str(gdoc.get("range_id", ""))
            parts = [int(x) for x in ((vi or {}).get("part_tokens") or ())]
            done = bool(rid and parts)
            for p_idx, tok in enumerate(parts):
                core = {"range_id": rid, "part": int(p_idx), "tokens": int(tok)}
                comp = {**core, "payload_hash": T.payload_hash(core)}
                part_ok = False
                for attempt in range(6):
                    try:
                        r = gt("Complete", comp)
                        status = "OK" if r.ok else r.status.name
                    except DynError as exc:
                        status = exc.status.name
                    except Exception as exc:  # noqa: BLE001
                        status = type(exc).__name__
                    if status in ("OK", "REFUSED_DUPLICATE"):
                        gt.acknowledge("Complete", comp)
                        part_ok = True
                        break
                    with self._lock:
                        self.refusals[f"owner_grant_complete:{status}"] += 1
                    if self.stop_event.wait(0.3 * (attempt + 1)):
                        return
                if not part_ok:
                    done = False
                    break
            if done:
                self._citations.note_completed(rid, sum(parts), interval=vi)
                with self._lock:
                    self.refusals["owner_grants_completed"] += 1
            self.stop_event.wait(period)

    def _run_expert_fold_loop(self) -> None:
        from mesh.runtime.backbone.tls import make_grpc_channel

        run_id = str(self._binding["run_id"])
        ch = make_grpc_channel(
            self.relay_ep,
            options=[
                ("grpc.max_send_message_length", 64 * 1024 * 1024),
                ("grpc.max_receive_message_length", 64 * 1024 * 1024),
            ],
        )
        stub = pb_grpc.BackboneStub(ch)
        try:
            _reg = pb.MembershipRequest(
                run_id=run_id,
                composer_id=self.composer_id,
                node_id=self.node_id,
                region=f"r{self.owner_index}",
                weight=1.0,
            )
            _reg_md = None
            _reg_seed = getattr(self, "_node_seed", None)
            if isinstance(_reg_seed, (bytes, bytearray)) and len(_reg_seed) == 32:
                # the owner proves it owns the composer id it registers (signed with its node key)
                from mesh.runtime.backbone import mailbox_auth as _MA

                _reg_md = ((_MA.REGISTER_AUTH_METADATA_KEY, _MA.sign_register_auth(
                    run_id=run_id, composer_id=int(self.composer_id), node_id=int(self.node_id),
                    region=str(_reg.region), world_size=0, seed=bytes(_reg_seed))),)
            # The production owner's client retries its registration for minutes (mesh/runtime/backbone/
            # client.py); this simulated owner asked once with 10 s and its fold thread died with the first
            # deadline (seen with relays and control store in different regions while 256 learners joined).
            for _reg_try in range(12):
                try:
                    stub.Register(_reg, timeout=10.0, **({"metadata": _reg_md} if _reg_md else {}))
                    break
                except grpc.RpcError as _reg_exc:
                    if (_reg_try == 11 or self.stop_event.is_set()
                            or _reg_exc.code() not in (grpc.StatusCode.DEADLINE_EXCEEDED, grpc.StatusCode.UNAVAILABLE)):
                        raise
                    logger.warning("owner-%d registration attempt %d: %s; trying again", self.owner_index,
                                   _reg_try + 1, _reg_exc.code().name)
                    self.stop_event.wait(min(10.0, 1.0 + _reg_try))
            logger.info("owner-%d registered expert mailbox composer_id=%d on %s", self.owner_index, self.composer_id, self.relay_ep)
            cursor = 0
            ack_through = 0
            from mesh.control import learner_tier as _LT
            from mesh.guards.evidence_auth import authenticator_for_owner
            evidence_authn = authenticator_for_owner(
                self._run_object,
                _LT.HeadBackedLearnerVerifier(self._run_object) if _LT.is_enabled(self._run_object) else None,
                state_dir=self.work_dir / "evidence_auth",
            )
            self._evidence_authn = evidence_authn
            pending_by_key: dict[str, list[tuple[str, np.ndarray]]] = defaultdict(list)
            expert_states: dict[str, np.ndarray] = {}
            fold_versions: dict[str, int] = defaultdict(int)
            last_fold = time.monotonic()

            while not self.stop_event.is_set():
                try:
                    req = pb.PollRequest(
                        run_id=run_id,
                        composer_id=self.composer_id,
                        cursor=cursor,
                        max_items=64,
                        wait_ms=400,
                        ack_through=ack_through,
                    )
                    cur_hdr = None
                    cur_buf = bytearray()
                    for item in stub.Poll(req, timeout=5.0, **self._poll_call_kwargs(
                            run_id, cursor=cursor, ack_through=ack_through)):
                        if item.header and item.header.run_id:
                            cur_hdr = item.header
                            cur_buf = bytearray()
                        if item.payload:
                            cur_buf.extend(item.payload)
                        if item.last_chunk:
                            seq = int(item.sequence)
                            if seq > cursor:
                                cursor = seq
                            if cur_hdr is not None and cur_hdr.kind == "evidence":
                                raw = bytes(cur_buf)
                                wire_key = str(cur_hdr.round_key or "l0_e0")
                                with self._lock:
                                    self.evidence_received += 1
                                try:
                                    man, vec = _extract_evidence_vector(raw, expected_seed=self.seed)
                                    if evidence_authn is not None:
                                        # update_guards (sealed): the owner itself checks the sender's
                                        # signature, live admitted session, sequence and the name.
                                        res = evidence_authn.authenticate(
                                            auth_bytes=bytes(cur_hdr.signed_rpc_auth or b""), run_id=run_id,
                                            dest_composer=int(cur_hdr.dest_composer),
                                            idempotency_key=str(cur_hdr.idempotency_key),
                                            payload_digest=hashlib.sha256(raw).digest(),
                                            named_participant=str(man["participant_id"]),
                                            expert_key=(int(man.get("layer", 0)), int(man.get("expert", 0))),
                                        )
                                        if not res.ok:
                                            with self._lock:
                                                self.evidence_rejected += 1
                                                self.refusals[f"owner_ev:{res.reason}"] += 1
                                                if res.strike_identity:
                                                    self.refusals[f"owner_ev_strike:{res.strike_identity[:12]}"] += 1
                                            cur_hdr = None
                                            cur_buf = bytearray()
                                            continue
                                    with self._lock:
                                        self.evidence_verified += 1
                                    pending_by_key[wire_key].append((str(man["participant_id"]), vec))
                                except Exception as exc:
                                    with self._lock:
                                        self.evidence_rejected += 1
                                        self.refusals[f"owner_ev_bad:{type(exc).__name__}"] += 1
                            cur_hdr = None
                            cur_buf = bytearray()
                    ack_through = cursor
                except grpc.RpcError as exc:
                    if exc.code() != grpc.StatusCode.DEADLINE_EXCEEDED:
                        with self._lock:
                            self.refusals[f"owner_poll:{exc.code().name}"] += 1
                        self.stop_event.wait(0.25)
                except Exception as exc:
                    with self._lock:
                        self.errors.append(f"owner_poll: {exc}")
                    self.stop_event.wait(0.25)

                now = time.monotonic()
                if (now - last_fold) >= 1.5 or any(len(v) >= 4 for v in pending_by_key.values()):
                    last_fold = now
                    for wire_key in list(pending_by_key.keys()):
                        batch = pending_by_key.pop(wire_key, [])
                        if not batch:
                            continue
                        prev = expert_states.get(wire_key)
                        if prev is None:
                            prev = np.zeros(256, dtype=np.float32)
                        cids = [p for p, _ in batch]
                        vecs = [v for _, v in batch]
                        new_state, n_clip = fold_evidence_cohort(prev, vecs)
                        expert_states[wire_key] = new_state
                        fold_versions[wire_key] += 1
                        fv = fold_versions[wire_key]
                        payload = encode_owner_fold_state(
                            owner_composer_id=self.composer_id,
                            wire_key=wire_key,
                            fold_version=fv,
                            contributor_ids=cids,
                            state_vec=new_state,
                            run_id=run_id,
                            source_step=max(1, fv),
                        )
                        hdr = pb.Header(
                            run_id=run_id,
                            membership_epoch=1,
                            round_key=wire_key,
                            weight=float(len(batch)),
                            composer_id=self.composer_id,
                            node_id=self.node_id,
                            idempotency_key=f"owner-fold-{self.composer_id}-{wire_key}-v{fv}",
                            kind="state",
                            total_bytes=len(payload),
                            dtype="opaque",
                        )
                        try:
                            ack = stub.PublishState(iter([pb.Frame(header=hdr, payload=payload)]), timeout=10.0)
                            with self._lock:
                                self.folds_performed += 1
                                self.norms_clipped += n_clip
                                self.folded_keys[wire_key] = fv
                                if ack.accepted:
                                    self.states_published += 1
                                else:
                                    self.refusals[f"owner_pub:{ack.error or 'rejected'}"] += 1
                        except grpc.RpcError as exc:
                            with self._lock:
                                self.refusals[f"owner_pub_rpc:{exc.code().name}"] += 1
        finally:
            try:
                ch.close()
            except Exception:
                pass

    def _poll_call_kwargs(self, run_id: str, *, cursor: int, ack_through: int) -> dict:
        """The owner's statement that the mailbox it polls is its own, as call metadata (signed
        with its node key, as its registration is).  A relay of a public run serves no Poll
        without it; a relay that does not check ignores it.  ``{}`` for an owner with no key."""
        seed = getattr(self, "_node_seed", None)
        if not isinstance(seed, (bytes, bytearray)) or len(seed) != 32:
            return {}
        from mesh.runtime.backbone import mailbox_auth as _MA

        return {"metadata": ((_MA.POLL_AUTH_METADATA_KEY, _MA.sign_mailbox_poll_auth(
            run_id=str(run_id), composer_id=int(self.composer_id), cursor=int(cursor),
            ack_through=int(ack_through), seed=bytes(seed))),)}

    def run(self) -> int:
        ident, _tok, pool, sink, trunk_transport = self._boot()
        # Write ready.json so cluster registers this dynamic owner in homes' live roster
        ready_doc = {
            "owner_index": self.owner_index,
            "composer_id": self.composer_id,
            "participant_id": self.participant_id,
            "node_id": self.node_id,
            "incarnation": self.incarnation,
            "pubkey_hex": self.pubkey_hex,
            "relay_endpoint": self.relay_ep,
            "max_tokens_per_step": self.tokens_per_step * 4,
            "nominal_tokens_per_step": self.tokens_per_step,
        }
        tmp_r = self.ready_path.with_suffix(".tmp")
        tmp_r.write_text(json.dumps(ready_doc, indent=2), encoding="utf-8")
        os.replace(tmp_r, self.ready_path)
        logger.info("owner-%d READY pid=%s nid=%d inc=%d", self.owner_index, self.participant_id[:12], self.node_id, self.incarnation)

        fold_thread = threading.Thread(target=self._run_expert_fold_loop, name=f"owner-fold-{self.owner_index}", daemon=True)
        fold_thread.start()
        if getattr(self, "_citations", None) is not None:
            # An owner is a learner too: under grant-bound weights its trunk offers need grants.
            threading.Thread(target=self._run_grant_loop, name=f"owner-grants-{self.owner_index}", daemon=True).start()

        # Wait for homes to reload roster with this dynamic owner
        while not self.stop_event.is_set() and not self.roster_ready_path.is_file():
            self.stop_event.wait(0.1)

        lth = self._run_object.get("legacy_trunk_home") or {}
        dens_sched = str(lth.get("density_schedule", "0:0.125"))
        density = float(dens_sched.split(",")[0].split(":")[1])
        debt_ratio = float(lth.get("debt_density_ratio", 0.25)) if bool(lth.get("debt_lane", True)) else 0.0
        H = int(lth.get("H", self.steps_per_round))
        hb_period = max(1.0, float(self._run_object.get("timing", {}).get("T_hb", 5000)) / 1000.0 * 0.5)
        frag_ids = sorted(self.layouts)
        hb_seq = 2
        last_hb = time.monotonic()
        step = 0

        from types import SimpleNamespace
        loop_t0 = time.monotonic()
        self._loop_t0 = loop_t0
        logger.info("owner-%d trunk loop start H=%d step_time_s=%.3f fragments=%d", self.owner_index, H,
                    float(self.step_time_s), len(frag_ids))
        try:
            while not self.stop_event.is_set():
                if self.stop_event.wait(max(0.02, self.step_time_s)):
                    break
                step += 1
                now = time.monotonic()
                if step % 6 == 0:
                    # measurement only: how far this single-threaded loop is behind a clock of step_time_s
                    logger.info("owner-%d step=%d elapsed_s=%.1f behind_nominal_s=%.1f", self.owner_index, step,
                                now - loop_t0, (now - loop_t0) - step * float(self.step_time_s))
                if (now - last_hb) >= hb_period:
                    hb_seq += 1
                    rep = SimpleNamespace(
                        participant_id=self.participant_id,
                        incarnation=self.incarnation,
                        sequence=hb_seq,
                        time_unix_ms=int(time.time_ns() // 1_000_000),
                        rank_progress=[step + 2] * int(sink.rank_count),
                        **self._binding,
                    )
                    try:
                        sink.submit(rep)
                    except Exception as exc:
                        with self._lock:
                            self.refusals[f"owner_hb:{type(exc).__name__}"] += 1
                    last_hb = now

                if getattr(self, "_unacked", None):
                    self._resend_unacknowledged(trunk_transport)   # sealed quorum_hold_s only
                # Submit on staggered fragment schedule covering all 24 fragments (including router_avg)
                for idx, fid in enumerate(frag_ids):
                    if (step + idx) % H == 0:
                        self._poll_fragment(trunk_transport, fid)
                        self._submit_fragment(trunk_transport, fid, step=step, H=H, density=density, debt_ratio=debt_ratio)
                # Also poll a slice of fragments every 2 steps
                if step % 2 == 0:
                    s0 = (step * 4) % len(frag_ids)
                    for off in range(min(6, len(frag_ids))):
                        self._poll_fragment(trunk_transport, frag_ids[(s0 + off) % len(frag_ids)])
        finally:
            self.stop_event.set()
            fold_thread.join(timeout=5.0)
            try:
                trunk_transport.close()
            except Exception:
                pass
            try:
                pool.close()
            except Exception:
                pass
            self._write_result()
        return 0

    def _submit_fragment(
        self,
        transport: RelayLearnerTransport,
        fid: int,
        *,
        step: int,
        H: int,
        density: float,
        debt_ratio: float,
    ) -> None:
        lay = self.layouts[fid]
        cur_v = self._frag_version[fid]
        cur_dig = self._frag_digest[fid]
        cur_term = self._frag_term[fid]
        if not hasattr(self, "_last_sent_version"):
            self._last_sent_version: dict[int, int] = {}
        if self._last_sent_version.get(fid) == cur_v:
            return
        win_steps, win_tokens = int(H), int(H * self.tokens_per_step)
        cite_kwargs: dict[str, Any] = {}
        cite_handle = f"owner-f{fid}-s{step}-v{cur_v}"
        led = getattr(self, "_citations", None)
        if led is not None:
            from mesh.guards.grant_citation import cited_envelope_fields, window_content_key
            fields = cited_envelope_fields(led, fid, offer_id=cite_handle, claimed_tokens=win_tokens, claimed_steps=win_steps)
            if not fields:
                with self._lock:
                    self.refusals["owner_trunk:no_completed_grant_to_cite"] += 1
                return
            win_tokens, win_steps = int(fields["c_tokens"]), int(fields["c_steps"])
            cite_kwargs["grant_ids"] = tuple(fields["grant_ids"])
            if led.grants_per_offer == 1 and len(fields["grant_ids"]) == 1:
                from mesh.guards.grant_citation import offer_content_key
                ckey = offer_content_key(led, tuple(fields["grant_ids"]), cur_v, win_steps)   # with sealed spot validation: also the steps
                if ckey:
                    cite_kwargs["content_key"] = ckey
        built = build_trunk_offer(
            seed=self.seed,
            participant_id=self.participant_id,
            node_id=self.node_id,
            incarnation=self.incarnation,
            step=step,
            layout=lay,
            run_epoch=self.run_epoch,
            term=cur_term,
            version=cur_v,
            base_digest=cur_dig,
            steps_in_window=win_steps,
            tokens_in_window=win_tokens,
            density=density,
            debt_density_ratio=0.0 if lay.is_router_fragment else debt_ratio,
            step_s=max(0.01, self.step_time_s),
            density_epoch=0,
            nominal_tokens_per_step=self.tokens_per_step,
            nominal_sequence=1,
            is_owner=True,
            **cite_kwargs,
            **self._objective_kwargs(),
        )
        with self._lock:
            self.trunk_offers_sent += 1
            self.submissions.append(built.metadata)
        _send_t0 = time.monotonic()
        try:
            transport.send(built.envelope, built.packets)
            # measurement only: when this owner's offer for (fragment, version) was handed to its relay
            logger.info("owner-%d offer f=%d v=%d step=%d elapsed_s=%.1f send_ms=%.0f", self.owner_index, fid, cur_v,
                        step, time.monotonic() - getattr(self, "_loop_t0", _send_t0), (time.monotonic() - _send_t0) * 1e3)
            self._last_sent_version[fid] = cur_v
            if led is not None:
                led.confirm(cite_handle)
            with self._lock:
                self.trunk_offers_accepted += 1
        except TrunkSendRefused as exc:
            if led is not None:
                led.release(cite_handle)
            with self._lock:
                self.refusals[f"owner_trunk:{exc.reason}"] += 1
            if exc.reason in ("stale_version", "stale_term"):
                self._poll_fragment(transport, fid)
        except (TrunkTransportError, grpc.RpcError) as exc:
            with self._lock:
                self.refusals[f"owner_trunk_rpc:{type(exc).__name__}"] += 1
            if self._quorum_hold_sealed():
                # No relay acknowledged the offer (the relay in front of this fragment's home was down): with the
                # sealed quorum hold the home keeps the round open for its owner, so the SAME offer is sent
                # again on the following steps for as long as the fragment stays at this version.
                if not hasattr(self, "_unacked"):
                    self._unacked: dict[int, tuple[int, Any, Any, str]] = {}
                self._unacked[fid] = (int(cur_v), built.envelope, built.packets, cite_handle)
                logger.info("owner-%d offer f=%d v=%d step=%d not acknowledged (%s); kept to send again",
                            self.owner_index, fid, cur_v, step, type(exc).__name__)

    def _quorum_hold_sealed(self) -> bool:
        lth = (getattr(self, "_run_object", None) or {}).get("legacy_trunk_home") or {}
        try:
            return float(lth.get("quorum_hold_s", 0.0) or 0.0) > 0.0
        except (TypeError, ValueError):
            return False

    def _resend_unacknowledged(self, transport: RelayLearnerTransport) -> None:
        """Sealed ``legacy_trunk_home.quorum_hold_s`` only (without the key nothing is ever kept): send again
        every offer no relay acknowledged, while its fragment is still at the version it was built for. The
        envelope is the one built then, byte for byte (a relay that did retain it answers ``duplicate``)."""
        for fid, (ver, env, packets, cite_handle) in list((getattr(self, "_unacked", None) or {}).items()):
            self._poll_fragment(transport, fid)
            if int(self._frag_version[fid]) != int(ver):
                self._unacked.pop(fid, None)        # the round closed without it; the next sweep builds a new offer
                continue
            try:
                transport.send(env, packets)
            except TrunkSendRefused as exc:
                self._unacked.pop(fid, None)
                led = getattr(self, "_citations", None)
                if led is not None:
                    led.release(cite_handle)
                with self._lock:
                    self.refusals[f"owner_trunk:{exc.reason}"] += 1
                continue
            except (TrunkTransportError, grpc.RpcError) as exc:
                with self._lock:
                    self.refusals[f"owner_trunk_rpc:{type(exc).__name__}"] += 1
                continue                              # still no acknowledgement: again on the next step
            self._unacked.pop(fid, None)
            self._last_sent_version[fid] = int(ver)
            led = getattr(self, "_citations", None)
            if led is not None:
                led.confirm(cite_handle)
            with self._lock:
                self.trunk_offers_accepted += 1
            logger.info("owner-%d offer f=%d v=%d acknowledged on a later step", self.owner_index, fid, int(ver))

    def _poll_fragment(self, transport: RelayLearnerTransport, fid: int) -> None:
        try:
            since = self._frag_version[fid]
            items = transport.poll_records(fid, since)
            proofs = getattr(transport, "last_record_proofs", {}) or {}
            for rec, blob in items:
                v = int(rec.version)
                if v <= self._frag_version[fid]:
                    continue
                if rec.kind == KIND_UPDATE and blob and rec.blob_cid and cid_of(blob) != rec.blob_cid:
                    with self._lock:
                        self.errors.append(f"owner blob_cid mismatch f={fid} v={v}")
                    continue
                self._frag_version[fid] = v
                self._frag_digest[fid] = str(rec.digest)
                self._frag_term[fid] = max(self._frag_term[fid], int(rec.term))
                pkey = f"{fid}:{v}"
                with self._lock:
                    self.trunk_installs += 1
                    self.install_journal.append({
                        "participant_id": self.participant_id,
                        "node_id": self.node_id,
                        "incarnation": self.incarnation,
                        "fragment_id": fid,
                        "version": v,
                        "digest": str(rec.digest),
                        "kind": str(rec.kind),
                    })
                    self.signed_receipts.append({
                        "fragment_id": fid,
                        "version": v,
                        "prev_digest": str(rec.prev_digest),
                        "digest": str(rec.digest),
                        "blob_cid": str(rec.blob_cid),
                        "kind": str(rec.kind),
                        "proof": proofs.get(pkey),
                        "accepted_offer_ids": [str(c.offer_id) for c in rec.contributors if c.disposition == ACCEPTED],
                    })
        except Exception as exc:
            with self._lock:
                self.refusals[f"owner_poll_trunk:{type(exc).__name__}"] += 1

    def _write_result(self) -> None:
        with self._lock:
            doc = {
                "owner_index": self.owner_index,
                "composer_id": self.composer_id,
                "participant_id": self.participant_id,
                "node_id": self.node_id,
                "incarnation": self.incarnation,
                "evidence_auth": (self._evidence_authn.status() if getattr(self, "_evidence_authn", None) is not None else None),
                "evidence_received": self.evidence_received,
                "evidence_verified": self.evidence_verified,
                "evidence_rejected": self.evidence_rejected,
                "folds_performed": self.folds_performed,
                "norms_clipped": self.norms_clipped,
                "states_published": self.states_published,
                "folded_keys": dict(self.folded_keys),
                "trunk_offers_sent": self.trunk_offers_sent,
                "trunk_offers_accepted": self.trunk_offers_accepted,
                "trunk_installs": self.trunk_installs,
                "refusals_by_status": dict(self.refusals),
                "error_count": len(self.errors),
                "errors": list(self.errors[:20]),
                "submissions": list(self.submissions),
                "signed_receipts": list(self.signed_receipts),
                "install_journal": list(self.install_journal),
            }
        tmp = self.result_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(doc), encoding="utf-8")
        os.replace(tmp, self.result_path)


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, required=True)
    args = parser.parse_args(argv)
    spec = json.loads(args.spec.read_text(encoding="utf-8"))
    proc = DynamicOwnerProcess(spec)

    def _on_sig(_s, _f):
        proc.stop_event.set()

    signal.signal(signal.SIGTERM, _on_sig)
    signal.signal(signal.SIGINT, _on_sig)
    return proc.run()


if __name__ == "__main__":
    raise SystemExit(main())
