"""Native Spark (and MLX codec) binding to the legacy backbone expert sharing lane.

In lambda, routed experts were shared via Federated ReLoRA over the legacy
backbone gRPC relay:
  * Uplink: local rank-16 rsLoRA adapter deltas encoded as HQ4
    ``FederatedHeadEvidence`` (`FHE1`/`FHE2`) delivered to the owning
    composer's relay mailbox (`Deliver` / `Poll`).
  * Owner fold: `FederatedReLoRACoordinator` + `FederatedReLoRAAsyncBridge` +
    `FederatedReLoRAAsyncController` reconstruct anchored deltas, clip and
    merge (`norm_clip`, `sqrt_assignment`), apply Fleet Muon on CPU fp32
    masters, re-quantize to pair-sparse ternary, and emit `ExpertStateArtifact`
    (`MEXP1\0` / `FRS2`).
  * Downlink: owners publish once via `PublishState` to the relay
    `ExpertVersionLog` (EVL) (or relay mailbox fan-out); consumers pull via
    `SyncExperts` / `FetchBlob` (or `Poll`) and install into local expert
    banks + refresh grouped execution (`refresh_grouped_synced`).

This module reuses ``FederatedReLoRAAsyncBridge``,
``FederatedReLoRAAsyncController``, ``BackboneConnection``, and
``BackboneExpertMesh`` completely unchanged, supplying ONLY the thin binding
between them and the native Spark learner's ``bindings`` / safe point /
``refresh_synced`` hook (plus MLX ``ExpertStateArtifact`` decode helpers),
strictly gated behind authenticated ``trunk_authority == "legacy_home"`` with
``legacy_trunk_home.expert_lane == True``.
"""
from __future__ import annotations

import contextlib
import json
import logging
import threading
from collections import deque
from collections.abc import Mapping, Sequence
from typing import Any

from mesh.control import trunk_authority as _ta
from mesh.model.federated_relora_controller import (
    FederatedReLoRAAsyncController,
    FederatedReLoRAControllerConfig,
)
from mesh.runtime.backbone.client import BackboneConnection, BackboneExpertMesh
from mesh.runtime.federated_relora_state import decode_federated_expert_state
from mesh.runtime.legacy_expert_profile import (
    apply_expert_lane_env,
    extract_sealed_expert_lane_config,
)
from mesh.wire.status import DynError, DynStatus as D

logger = logging.getLogger(__name__)


# Sealed outage.start_relay_majority: how long the start waits for the relays' connections before it
# chooses the relay it registers with first.
EXPERT_START_PROBE_S = 3.0


def first_answering_endpoint(endpoints: Sequence[str], *, timeout_s: float = EXPERT_START_PROBE_S) -> int:
    """The index of the first endpoint whose gRPC connection becomes ready within ``timeout_s``; 0 when
    none does (the caller then starts as it always did) or when there is one endpoint.

    Every endpoint is tried at once. Ready means the relay completed the connection (it answered the
    HTTP/2 handshake): a relay that accepts connections and answers nothing is not ready. Nothing is
    sent to a relay beyond the connection, and the probe's channels are closed again."""
    eps = [str(e) for e in endpoints]
    if len(eps) < 2:
        return 0
    import grpc
    from mesh.runtime.backbone.tls import make_grpc_channel

    ready: list[bool] = [False] * len(eps)

    def probe(index: int) -> None:
        channel = None
        try:
            channel = make_grpc_channel(eps[index])
            grpc.channel_ready_future(channel).result(timeout=max(0.05, float(timeout_s)))
            ready[index] = True
        except Exception:  # noqa: BLE001 - not ready in time, or no channel: not chosen
            pass
        finally:
            if channel is not None:
                with contextlib.suppress(Exception):
                    channel.close()

    threads = [threading.Thread(target=probe, args=(i,), name="expert-start-probe", daemon=True)
               for i in range(len(eps))]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=max(0.05, float(timeout_s)) + 2.0)
    return ready.index(True) if any(ready) else 0


def _start_endpoint_index(run_object: Any, endpoints: Sequence[str]) -> int:
    """Where the first registration of a start goes: 0, as always, unless the run seals
    ``legacy_trunk_home.outage.start_relay_majority``; then the first relay that answers a connection,
    so that a relay standing still at the head of the list does not hold the start for the whole
    registration budget (600 s) before the next relay is tried."""
    from mesh.control import trunk_outage as _trunk_outage

    if len(endpoints) < 2 or not _trunk_outage.sealed_true(run_object, "start_relay_majority"):
        return 0
    index = first_answering_endpoint(endpoints)
    if index:
        logger.warning("LEGACY_EXPERT_START_SILENT_RELAYS %s",
                       json.dumps({"not_answering": list(endpoints[:index]), "starts_with": endpoints[index]}))
    return index


class _ExpertRelayDegradedError(RuntimeError):
    """Raised internally when every configured expert relay endpoint is unreachable."""

__all__ = [
    "LegacyExpertAdapter",
    "LearnerEvidenceGuard",
    "SparkLegacyExpertAdapter",
    "MLXLegacyExpertAdapter",
    "attach_legacy_expert_adapter",
    "decode_expert_artifact_for_mlx",
]


def _relay_world_size(run_object: Any, world_size: int) -> int:
    """The roster size a learner names when it registers at a relay.  Under sealed
    trusted owner hosts the relay's roster for the run is the owner slots (the
    slot workers register with the sealed slot count), so a learner names that
    count; a relay refuses a registration that names another."""
    from mesh.runtime import expert_owner_hosts as _owner_hosts

    pol = _owner_hosts.owner_hosting_policy(run_object) if run_object is not None else None
    return int(pol.owner_host_slots) if pol is not None else int(world_size)


def _bind_expert_census(binding, mesh=None) -> None:
    """Under a sealed learner census (mesh/runtime/expert_census.py): one verified view of the
    census for the life of this binding (a new connection to another relay keeps what the last
    one showed), filled by the client from what its relays show, read by the controller's cohort
    rule.  Nothing happens unless the sealed expert profile selects the census."""
    from mesh.runtime import expert_census as _EC

    ro = getattr(binding, "_run_object", None)
    if not isinstance(ro, dict) or _EC.census_policy(ro) is None:
        return
    view = getattr(binding, "_expert_census_view", None)
    if view is None:
        view = binding._expert_census_view = _EC.CensusView(None, ro)
    if mesh is not None:
        mesh._expert_census_view_obj = view
    controller = getattr(binding, "controller", None)
    if controller is not None:
        controller.expert_census_provider = view.current


def _session_provider_of(run_object, learner_proof_provider):
    """The learner's session-proof callable, or None where the run seals no learner tier.

    The kit's native host hands the expert entry a session-proof callable in EVERY run.  Where no learner
    tier is sealed there are no sessions and the callable never yields a proof, but its mere presence made
    the client act as a learner with a session: the node key was not handed to it for its deliveries, so
    every evidence row went out unsigned and a relay of a public run refused it
    (``learner_evidence_refused:missing_signed_rpc_auth``), and it would adopt no fold policy and sign its
    Polls as a session learner without a session.  Such a learner is a member of the existing tier and
    signs with its node key.  With a learner tier sealed nothing changes; on a run that is not open to
    the public (no open admission and no relay policy sealed) nothing changes either: a relay there
    stores unsigned evidence as it always did, and the client stays exactly as it was."""
    if learner_proof_provider is None:
        return None
    try:
        from mesh.control import learner_tier as _LT
        from mesh.runtime.backbone import mailbox_auth as _MA

        if _LT.is_enabled(run_object) or not isinstance(run_object, Mapping):
            return learner_proof_provider
        return None if _MA.run_object_is_public(dict(run_object)) else learner_proof_provider
    except Exception:  # noqa: BLE001 - an unreadable section: the behaviour of before
        return learner_proof_provider


def _sign_register_statement(request, *, proof_provider, learner_seed, learner_participant_id, learner_incarnation,
                             node_seed) -> bytes:
    """The statement by which a process proves it owns the composer id it registers: a learner signs
    with its key and its session proof, a member of the existing tier with its node key."""
    from mesh.runtime.backbone import mailbox_auth as _MA

    common = dict(
        run_id=str(request.run_id), composer_id=int(request.composer_id), node_id=int(request.node_id),
        region=str(request.region or ""), world_size=int(request.world_size or 0),
    )
    if callable(proof_provider) and isinstance(learner_seed, (bytes, bytearray)) and len(learner_seed) == 32:
        proof = bytes(proof_provider() or b"")
        if proof:
            pid = str(learner_participant_id or "")
            if not pid:
                from mesh.wire import envelope as _env, ids as _ids

                pid = _ids.participant_id(_env.pubkey_of_seed(bytes(learner_seed)))
            return _MA.sign_register_auth(
                **common, seed=bytes(learner_seed), participant_id=pid,
                incarnation=int(learner_incarnation or 1), learner_proof=proof,
            )
    if isinstance(node_seed, (bytes, bytearray)) and len(node_seed) == 32:
        return _MA.sign_register_auth(**common, seed=bytes(node_seed))
    return b""


def _note_attested_composer(verifier: Any, participant_id: Any, composer_id: int) -> None:
    """Sealed attestation only: tell the expert lane's class ceilings which admitted participant a composer
    id is (mesh.control.attestation_guard). A no-op for a run that does not seal attestation."""
    from mesh.control.attestation_guard import note_expert_composer
    note_expert_composer(verifier, participant_id, composer_id)


class LearnerEvidenceGuard:
    """Fail-closed two-tier expert evidence admission guard.

    Verifies that a submitting learner holds a live, committed relay vouch and is
    neither revoked nor fenced before its adapter evidence can be folded by an owner.
    Never places learners into any fold quorum.
    """

    def __init__(self, learner_verifier: Any, *, local_fence_check: Any = None) -> None:
        self._verifier = learner_verifier
        self._local_fence_check = local_fence_check
        self.verified_count: int = 0
        self.rejected_count: int = 0

    def verify_signed_evidence(
        self,
        *,
        auth_bytes: bytes | None,
        run_id: str,
        dest_composer: int,
        idempotency_key: str,
        payload_digest: bytes,
        now_ms: int | None = None,
    ) -> Any:
        from mesh.control import learner_tier as _LT
        try:
            verified = _LT.verify_expert_evidence_auth(
                bytes(auth_bytes or b""),
                verifier=self._verifier,
                run_id=str(run_id),
                dest_composer=int(dest_composer),
                idempotency_key=str(idempotency_key),
                payload_digest=bytes(payload_digest),
                now_ms=now_ms,
                local_fence_check=self._local_fence_check,
            )
        except Exception:
            self.rejected_count += 1
            raise
        self.verified_count += 1
        return verified

    def member_key_lookup(self, run_id: str, composer_id: int) -> bytes | None:
        """Key of the admitted member of the existing tier that holds ``composer_id``, from
        the control store this guard's verifier reads (the one member directory of
        ``mesh/control/member_directory.py``: live, not fenced, not revoked).  None when
        there is no such member, when the run is another one, or when this guard has no
        control store to ask: whoever asks then refuses the member's statement."""
        from mesh.control.member_directory import directory_for

        ro = getattr(self._verifier, "ro", None)
        store = getattr(self._verifier, "store", None)
        if store is None or not isinstance(ro, dict) or str(ro.get("run_id", "")) != str(run_id):
            return None
        directory = directory_for(self, "_member_directory", store, ro)
        return directory.lookup(int(composer_id)) if directory is not None else None

    def signer_may_name(self, verified: Any, composer_id: int) -> bool:
        """Whether the verified signer of an evidence batch is the participant
        that ``composer_id`` names: either the id derived from its public key
        or an id inside the composer range its live session was leased."""
        from mesh.runtime.backbone.trunk_auth import node_id_for_pubkey

        cid = int(composer_id)
        pub = verified.get("node_pubkey") if isinstance(verified, dict) else getattr(verified, "node_pubkey", None)
        pid = verified.get("participant_id") if isinstance(verified, dict) else getattr(verified, "participant_id", None)
        if isinstance(pub, (bytes, bytearray)) and len(pub) == 32:
            if cid == int(node_id_for_pubkey(bytes(pub))):
                _note_attested_composer(self._verifier, pid, cid)
                return True
        self.last_naming_detail = f"cid={cid} no participant"
        if not pid:
            return False
        # The lease is in the learner's session pointer.  The verifier's cache
        # has it once it has seen a fresh proof of this learner; a process
        # that has not (an owner that took a slot over and reads rows that
        # waited) reads the pointer from the control store.
        ptr = None
        source = "none"
        cache = getattr(self._verifier, "_cache", None)
        getter = getattr(cache, "get_session_pointer", None)
        if callable(getter) and getattr(self._verifier, "_cache_started", False):
            try:
                ptr = getter(str(pid))
                source = "cache"
            except Exception as exc:  # noqa: BLE001
                ptr = None
                source = f"cache_error:{type(exc).__name__}"
        if not (isinstance(ptr, dict) and "composer_base" in ptr):
            store = getattr(self._verifier, "admission_store", None)
            reader = getattr(store, "read_session_pointer", None)
            if callable(reader):
                try:
                    ptr = reader(str(pid))
                    source = "store"
                except Exception as exc:  # noqa: BLE001
                    ptr = None
                    source = f"store_error:{type(exc).__name__}"
        if isinstance(ptr, dict) and "composer_base" in ptr:
            base = int(ptr.get("composer_base", 0) or 0)
            count = max(1, int(ptr.get("composer_count", 1) or 1))
            # Kept for the refusal line an owner or relay prints: which lease it compared with.
            self.last_naming_detail = (
                f"cid={cid} participant={str(pid)[:12]} lease={base}+{count} "
                f"session_epoch={ptr.get('session_epoch')} from={source}"
            )
            if base > 0 and base <= cid < base + count:
                _note_attested_composer(self._verifier, pid, cid)
                return True
            return False
        self.last_naming_detail = f"cid={cid} participant={str(pid)[:12]} no session pointer from={source}"
        return False

    def verify_evidence(
        self,
        *,
        participant_id: str,
        incarnation: int,
        learner_proof: bytes | None,
        now_ms: int | None = None,
    ) -> Any:
        if self._verifier is None:
            raise DynError(D.REFUSED_AUTH, "learner evidence verifier unavailable")
        if not isinstance(learner_proof, (bytes, bytearray)) or not learner_proof:
            raise DynError(D.REFUSED_AUTH, "missing learner session proof for expert evidence")
        return self._verifier.verify(
            bytes(learner_proof),
            participant_id=str(participant_id),
            incarnation=int(incarnation),
            now_ms=now_ms,
            local_fence_check=self._local_fence_check,
        )


class LegacyExpertAdapter:
    """Common interface implemented by backend-specific legacy expert lane adapters."""

    def start(self) -> None:  # pragma: no cover - overridden by concrete adapters
        raise NotImplementedError

    def stop(self) -> None:  # pragma: no cover - overridden by concrete adapters
        raise NotImplementedError

    def after_optimizer_step(self, step: int) -> dict[str, Any]:  # pragma: no cover
        raise NotImplementedError


def _unwrap_spark_expert_components(target: Any) -> tuple[Any, Any, Any, Any]:
    """Unwrap ``(backend_or_native, bindings, coordinator, bridge)`` from real ``SparkAttachment`` or ``LearnerBindings``."""
    native = getattr(target, "backend", None)
    if native is None:
        native = getattr(target, "native", target)
    bindings = getattr(native, "bindings", None)
    if bindings is None and hasattr(target, "model") and hasattr(target, "state_objects"):
        bindings = target
        native = target
    if bindings is None:
        raise TypeError(f"unsupported Spark learner target for legacy expert binding: {type(target).__name__}")
    state_objects = getattr(bindings, "state_objects", None) or {}
    numerics = getattr(bindings, "numerics", None)
    num_bridge = getattr(numerics, "bridge", None)
    bridge = num_bridge or state_objects.get("bridge") or getattr(bindings, "bridge", None)
    if bridge is not None and not hasattr(bridge, "coordinator") and hasattr(bridge, "bridge"):
        bridge = bridge.bridge
    coordinator = (
        getattr(bridge, "coordinator", None)
        or state_objects.get("coordinator")
        or getattr(bindings, "coordinator", None)
    )
    if coordinator is not None and not hasattr(coordinator, "composer_id") and hasattr(coordinator, "coordinator"):
        coordinator = coordinator.coordinator
    if coordinator is None or bridge is None:
        raise ValueError("Spark bindings must expose coordinator and bridge for legacy expert sharing")
    return native, bindings, coordinator, bridge


def _configure_learner_tier_expert_bridge(
    bridge: Any,
    *,
    run_object: Mapping[str, Any] | None,
    world_size: int,
    owner_count: int | None = None,
) -> bool:
    """Enable variable contributor decoding & owner-count phase modulus when learner_tier is active.

    No-op when ``learner_tier`` is disabled in ``run_object`` so tier-off runs remain untouched.
    """
    from mesh.control import learner_tier as _LT

    if not _LT.is_enabled(run_object):
        return False
    import os as _os
    from mesh.runtime.owner_modulus import owner_modulus as _owner_modulus

    bridge.allow_variable_contributor_count = True
    _os.environ.setdefault("MESH_EVL", "1")
    n_owners = owner_count
    if n_owners is None:
        from mesh.runtime.active_assignment import active_assignment as _active_assign
        from mesh.runtime.owner_assignment import BlockAssignment as _BlockAssignment

        _act = _active_assign()
        if isinstance(_act, _BlockAssignment) and _act.composer_map:
            n_owners = len(_act.composer_map)
    if n_owners is not None and 1 <= int(n_owners) <= max(1, int(world_size)):
        _os.environ.setdefault("MESH_FEDERATED_RELORA_OWNER_MODULUS", str(int(n_owners)))
        _owner_modulus.cache_clear()
    return True


class SparkLegacyExpertAdapter(LegacyExpertAdapter):
    """Bind a native Spark learner's coordinator/bridge to the legacy backbone expert mesh."""

    def __init__(
        self,
        target: Any,
        *,
        endpoint: str | None = None,
        endpoints: Sequence[str] | None = None,
        run_id: str,
        composer_id: int,
        node_id: int,
        world_size: int,
        region: str = "",
        weight: float = 1.0,
        membership_epoch: int = 0,
        controller_config: FederatedReLoRAControllerConfig | None = None,
        expert_lane_config: Mapping[str, Any] | None = None,
        poll_interval_s: float = 0.05,
        poll_wait_ms: int = 250,
        max_sync_events: int = 1024,
        run_object: Mapping[str, Any] | None = None,
        participant_id: str | None = None,
        incarnation: int | None = None,
        node_seed: bytes | None = None,
        learner_proof_provider: Any = None,
        learner_seed: bytes | None = None,
        learner_participant_id: str | None = None,
        learner_incarnation: int = 1,
        learner_evidence_guard: LearnerEvidenceGuard | None = None,
    ) -> None:
        self._learner_proof_provider = _session_provider_of(run_object, learner_proof_provider)
        self._learner_seed = bytes(learner_seed) if learner_seed is not None else None
        self._learner_participant_id = str(learner_participant_id or "")
        self._learner_incarnation = int(learner_incarnation)
        self._learner_evidence_guard = learner_evidence_guard
        native, bindings, coordinator, bridge = _unwrap_spark_expert_components(target)
        self._native = native
        self._bindings = bindings
        self._coordinator = coordinator
        self._bridge = bridge
        self._lock = threading.RLock()
        self._started = False
        self._stopped = False

        ep_list: list[str] = []
        if endpoints is not None:
            for ep in endpoints:
                s = str(ep).strip()
                if s and s not in ep_list:
                    ep_list.append(s)
        if endpoint is not None:
            s = str(endpoint).strip()
            if s and s not in ep_list:
                ep_list.insert(0, s)
        if not ep_list:
            raise ValueError("at least one legacy expert relay endpoint is required")
        self.endpoints: tuple[str, ...] = tuple(ep_list)
        self._active_idx: int = 0
        self.active_endpoint: str = self.endpoints[0]
        self._connected: bool = False
        self.degraded: bool = False
        self._degraded_reason: str = ""
        self.failovers: int = 0

        self._run_id = str(run_id)
        self._region = str(region)
        self._weight = float(weight)
        self._membership_epoch = int(membership_epoch)
        self._poll_interval_s = float(poll_interval_s)
        self._poll_wait_ms = int(poll_wait_ms)
        self.composer_id = int(composer_id)
        self.node_id = int(node_id)
        self.world_size = int(world_size)
        self._run_object: dict[str, Any] | None = dict(run_object) if run_object is not None else None
        self._participant_id: str | None = str(participant_id) if participant_id is not None else None
        self._incarnation: int | None = int(incarnation) if incarnation is not None else None
        self._node_seed: bytes | None = bytes(node_seed) if node_seed is not None else None
        self._verified_epoch: Any = None
        self._applied_epoch: int = -1
        self._exported_handoffs: set[tuple[int, int]] = set()
        self._quiesced_blocks: dict[int, tuple[float, list[Any]]] = {}
        self._last_epoch_poll_mono: float = 0.0
        self.ownership_epoch_events: deque[dict[str, Any]] = deque(maxlen=128)
        from mesh.control.ownership_epoch import dynamic_ownership_epochs_enabled as _dyn_ep_enabled

        _dyn_active = _dyn_ep_enabled(self._run_object)
        if _dyn_active:
            import os as _os
            self._bridge.allow_variable_contributor_count = True
            _os.environ.setdefault("MESH_EVL", "1")
        _configure_learner_tier_expert_bridge(
            self._bridge,
            run_object=self._run_object,
            world_size=self.world_size,
        )

        self.expert_lane_config: dict[str, Any] | None = (
            dict(expert_lane_config) if expert_lane_config is not None else None
        )
        from mesh.runtime.legacy_expert_profile import extract_expert_lane_policy

        self.expert_lane_policy = extract_expert_lane_policy(self.expert_lane_config)
        applied_env: dict[str, str] = {}
        if self.expert_lane_config is not None:
            applied_env = apply_expert_lane_env(self.expert_lane_config)
        try:
            bridge._expert_policy = self.expert_lane_policy
        except Exception:  # noqa: BLE001
            pass

        if controller_config is not None:
            cfg = controller_config
        else:
            from mesh.runtime.active_assignment import active_assignment
            from mesh.runtime.owner_assignment import BlockAssignment
            _act = active_assignment()
            _owner_quorum = (
                len(_act.composer_map)
                if isinstance(_act, BlockAssignment) and _act.composer_map
                else 0
            )
            elc = self.expert_lane_config or {}
            cfg = FederatedReLoRAControllerConfig(
                evidence_bytes_per_step=int(elc.get("evidence_bytes_per_step", 16 * 1024 * 1024)),
                state_bytes_per_step=int(elc.get("state_bytes_per_step", 32 * 1024 * 1024)),
                activation_delay_steps=int(elc.get("activation_delay_steps", 1)),
                publish_deadline_steps=int(elc.get("publish_deadline_steps", 3100)),
                max_publish_workers=int(elc.get("max_publish_workers", 2)),
                max_prepare_pending=int(elc.get("max_prepare_pending", 2)),
                evidence_quorum=_owner_quorum,
            )
        self._controller_config = cfg
        self.connection: BackboneConnection | None = None
        self.mesh: BackboneExpertMesh | None = None
        self.controller = FederatedReLoRAAsyncController(
            bridge,
            config=cfg,
            send_evidence=self._send_evidence_with_failover,
            send_state=self._send_state_with_failover,
            expert_lane_policy=self.expert_lane_policy,
        )
        _bind_expert_census(self)
        from mesh.guards.engine import ExpertUpdateGuard
        _exp_ug = ExpertUpdateGuard.from_run_object(self._run_object)
        if _exp_ug is not None:
            self.controller.update_guards = _exp_ug
            self._bridge.update_guards = _exp_ug
            self._coordinator.update_guards = _exp_ug
        # Under authenticated legacy_home + expert_lane=True, bind a concrete
        # ownership-context resolver and evidence guard against the locally
        # installed BlockAssignment so active-block peer/self evidence is
        # admitted cleanly while FROZEN/stale-run/wrong-owner evidence still
        # drops or refuses closed.
        def _resolve_legacy_context(artifact, placement):
            manifest = getattr(artifact, "manifest", None)
            if manifest is None:
                return None
            if (
                str(manifest.run_id) != str(self._bridge.run_id)
                or int(manifest.membership_epoch) != int(self._bridge.membership_epoch)
            ):
                return None
            block = placement.geometry.block_of(manifest.key.expert_id, manifest.key.layer_index)
            row = placement.own(block)
            if row.get("state") != "ACTIVE":
                return None
            return dict(
                placement.binding,
                block=block,
                holder_pid=row["holder_pid"],
                holder_inc=row["holder_inc"],
                term=row["term"],
            )

        def _guard_legacy_evidence(artifact, ctx, placement) -> bool:
            manifest = getattr(artifact, "manifest", None)
            if manifest is None or not isinstance(ctx, Mapping):
                return False
            if (
                str(manifest.run_id) != str(self._bridge.run_id)
                or int(manifest.membership_epoch) != int(self._bridge.membership_epoch)
            ):
                return False
            evidence_guard = getattr(self, "_learner_evidence_guard", None)
            if evidence_guard is not None:
                from mesh.control import learner_tier as _LT
                src_cid = int(getattr(manifest, "composer_id", 0) or 0)
                auth_bytes = getattr(artifact, "signed_rpc_auth", None) or ctx.get("signed_rpc_auth")
                if src_cid >= _LT.TIER_COMPOSER_BASE_START or auth_bytes:
                    if not getattr(artifact, "_owner_evidence_auth_verified", False):
                        payload_digest = getattr(artifact, "_evidence_payload_digest", None) or ctx.get("payload_digest")
                        idem = str(getattr(artifact, "_evidence_idempotency_key", "") or ctx.get("idempotency_key") or "")
                        dest_comp = int(getattr(artifact, "_evidence_dest_composer", None) or ctx.get("dest_composer", self.controller.composer_id))
                        if not auth_bytes or not isinstance(payload_digest, (bytes, bytearray)):
                            evidence_guard.rejected_count += 1
                            return False
                        _authn = getattr(self, "_evidence_authenticator", None)
                        if _authn is None and getattr(self, "_evidence_authenticator_checked", False) is False:
                            # update_guards hook (sealed only): signature, live admitted session and
                            # per-identity sequence checked by this owner; nobody feeds it keys.
                            from mesh.guards.evidence_auth import authenticator_for_owner
                            self._evidence_authenticator_checked = True
                            _authn = self._evidence_authenticator = authenticator_for_owner(
                                getattr(self, "_run_object", None), getattr(evidence_guard, "_verifier", None),
                                local_fence_check=getattr(evidence_guard, "_local_fence_check", None),
                            )
                        if _authn is not None:
                            _res = _authn.authenticate(
                                auth_bytes=bytes(auth_bytes), run_id=str(manifest.run_id), dest_composer=dest_comp,
                                idempotency_key=idem, payload_digest=bytes(payload_digest),
                                item_id=f"{manifest.key}|{src_cid}|{getattr(manifest, 'base_version', '')}|{getattr(manifest, 'payload_sha256', '')}",
                                expert_key=(int(manifest.key.layer_index), int(manifest.key.expert_id)),
                                claimed_assignments=int(getattr(manifest, "assignment_count", 1) or 1),
                            )
                            if not _res.ok:
                                evidence_guard.rejected_count += 1
                                return False
                            evidence_guard.verified_count += 1
                            _claims = self.__dict__.setdefault("_evidence_composer_claims", {})
                            _who = f"{_res.participant_id}/{_res.incarnation}"
                            if _claims.setdefault(src_cid, _who) != _who:
                                # Another admitted participant already delivers under this composer id.
                                # Which of the two it belongs to is not in any record this owner can
                                # verify: refuse, strike neither.
                                evidence_guard.rejected_count += 1
                                return False
                            try:
                                artifact._guard_authenticated_identity = str(src_cid)
                            except Exception:
                                pass
                            return (
                                placement.physical_owner(manifest.key.expert_id, layer_index=manifest.key.layer_index)
                                == int(self.controller.composer_id)
                            )
                        try:
                            evidence_guard.verify_signed_evidence(
                                auth_bytes=bytes(auth_bytes),
                                run_id=str(manifest.run_id),
                                dest_composer=dest_comp,
                                idempotency_key=idem,
                                payload_digest=bytes(payload_digest),
                            )
                        except Exception:
                            return False
            return (
                placement.physical_owner(manifest.key.expert_id, layer_index=manifest.key.layer_index)
                == int(self.controller.composer_id)
            )

        def _owner_node_ids_from_assignment():
            import os as _os
            from mesh.runtime.active_assignment import active_assignment
            from mesh.runtime.owner_assignment import BlockAssignment
            rec = active_assignment()
            if isinstance(rec, BlockAssignment) and rec.composer_map:
                span = max(1, int(_os.environ.get("MESH_FEDERATED_RELORA_NODE_SPAN", "8") or 8))
                return frozenset(int(cid) // span for cs in rec.composer_map.values() for cid in cs)
            return None

        self.controller._legacy_expert_ownership_context = _resolve_legacy_context
        self.controller.block_evidence_guard = _guard_legacy_evidence
        self.controller.owner_learner_evidence_guard = learner_evidence_guard
        self.controller._legacy_owner_node_ids_fn = _owner_node_ids_from_assignment
        if _dyn_active:
            self.controller.dynamic_ownership_epochs_active = True
        self._last_versions: dict[tuple[int, int], tuple[int, int]] = self._snapshot_versions()
        self.refreshes_applied = 0
        self.peer_expert_installs = 0
        self.owned_expert_folds = 0
        self.steps_notified = 0
        self.sync_events: deque[dict[str, Any]] = deque(maxlen=max(1, int(max_sync_events)))
        from mesh.runtime.expert_sync_scale import RoutedExpertTracker

        self._routed_tracker = RoutedExpertTracker(policy=self.expert_lane_policy)
        # Sealed MESH_EVL_LEARNER_EXPERT_PACE_S (under sealed owner hosting): the expert lane on a
        # thread of its own (mesh/runtime/expert_learner_lane.py).  None when the key is absent.
        from mesh.runtime import expert_learner_lane as _expert_lane

        self._expert_lane = _expert_lane.lane_for_adapter(self)

        eff_summary = {
            "node_id": self.node_id,
            "composer_id": self.composer_id,
            "endpoints": list(self.endpoints),
            "profile": (self.expert_lane_config or {}).get("profile", "defaults"),
            "env_keys_applied": len(applied_env),
            "evidence_bytes_per_step": int(cfg.evidence_bytes_per_step),
            "state_bytes_per_step": int(cfg.state_bytes_per_step),
            "activation_delay_steps": int(cfg.activation_delay_steps),
            "publish_deadline_steps": int(cfg.publish_deadline_steps),
            "max_publish_workers": int(cfg.max_publish_workers),
        }
        if self.expert_lane_config is not None:
            # A sealed profile: which evidence sampling this learner applies to its own captures (the
            # sample size, the fleet size and where the fleet size comes from).
            try:
                from mesh.model.federated_relora_controller import FederatedReLoRAAsyncController as _Ctl

                eff_summary["evidence_sampling"] = _Ctl._evidence_sampling_summary(self.controller)
            except Exception:  # noqa: BLE001 - a line of the log, never a reason not to start
                pass
        logger.info("LEGACY_EXPERT_EFFECTIVE_CONFIG %s", json.dumps(eff_summary, sort_keys=True))
        print(f"LEGACY_EXPERT_EFFECTIVE_CONFIG {json.dumps(eff_summary, sort_keys=True)}", flush=True)

    def _close_transport_locked(self) -> None:
        mesh, conn = self.mesh, self.connection
        self.mesh = None
        self.connection = None
        self._connected = False
        if mesh is not None:
            try:
                mesh.close()
            except Exception:
                pass
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass

    def _connect_endpoint_locked(self, idx: int, *, attach_controller: bool) -> None:
        ep = self.endpoints[idx]
        self._close_transport_locked()
        conn = BackboneConnection(
            endpoint=ep,
            run_id=self._run_id,
            composer_id=self.composer_id,
            node_id=self.node_id,
            weight=self._weight,
            region=self._region,
            world_size=_relay_world_size(self._run_object, self.world_size),
            membership_epoch=self._membership_epoch,
            register_auth_fn=lambda _req: _sign_register_statement(
                _req, proof_provider=self._learner_proof_provider, learner_seed=self._learner_seed,
                learner_participant_id=self._learner_participant_id,
                learner_incarnation=self._learner_incarnation, node_seed=self._node_seed,
            ),
        )
        mesh = BackboneExpertMesh(
            conn,
            world_size=_relay_world_size(self._run_object, self.world_size),
            poll_interval_s=self._poll_interval_s,
            poll_wait_ms=self._poll_wait_ms,
            expert_lane_policy=self.expert_lane_policy,
            evidence_guard=self._learner_evidence_guard,
            require_signed_evidence=bool(self._learner_evidence_guard is not None),
        )
        # Every client holds the sealed run object for the checks of who wrote what it is served
        # (expert state, fold policy responses): they must not depend on the learner tier.
        mesh.sealed_run_object = self._run_object
        _bind_expert_census(self, mesh)
        _floor_dir = getattr(self, "_author_floor_dir", None)
        if _floor_dir is not None:
            # the floors of who may write an owner slot survive a restart of this learner (its volume)
            from pathlib import Path as _FloorPath
            mesh.author_floor_path = _FloorPath(_floor_dir) / "expert_author_floors.json"
        if self._learner_proof_provider is None and self._node_seed is not None:
            # A member of the existing tier signs its evidence deliveries with its node key.
            mesh.mailbox_auth_seed = self._node_seed
        if self._learner_proof_provider is not None:
            mesh.learner_proof_provider = self._learner_proof_provider
            mesh.learner_seed = self._learner_seed
            mesh.run_object = self._run_object  # update_guards hook: sealed evidence sequence numbers
            mesh.learner_participant_id = self._learner_participant_id
            mesh.learner_incarnation = self._learner_incarnation
        try:
            if attach_controller:
                conn.register()
                mesh.attach_controller(self.controller)
        except Exception:
            try:
                mesh.close()
            except Exception:
                pass
            try:
                conn.close()
            except Exception:
                pass
            raise
        self.connection = conn
        self.mesh = mesh
        _pub_cache_dir = getattr(self, "_published_blob_cache_dir", None)
        if _pub_cache_dir and _ta.is_checkpoint_free(getattr(self, "_run_object", None)):
            from mesh.runtime.published_blob_cache import PublishedBlobCache
            mesh._published_blob_cache = PublishedBlobCache(_pub_cache_dir)
        from mesh.control.ownership_epoch import dynamic_ownership_epochs_enabled as _dyn_ep_conn
        if _dyn_ep_conn(self._run_object):
            mesh.writer_auth_fn = self._sign_writer_auth
            mesh.record_recent_evidence_for_failover = True
        self._active_idx = idx
        self.active_endpoint = ep
        self._connected = True
        self.degraded = False
        self._degraded_reason = ""

    def _mark_degraded_locked(self, reason: str, step: int | None = None) -> None:
        self.degraded = True
        self._degraded_reason = str(reason)
        payload = {
            "node_id": self.node_id,
            "composer_id": self.composer_id,
            "step": step,
            "endpoints": list(self.endpoints),
            "reason": str(reason),
        }
        logger.warning("LEGACY_EXPERT_RELAY_DEGRADED %s", json.dumps(payload, sort_keys=True))
        print(f"LEGACY_EXPERT_RELAY_DEGRADED {json.dumps(payload, sort_keys=True)}", flush=True)

    def _failover_locked(
        self,
        *,
        start_idx: int,
        attach_controller: bool,
        reason: str,
        step: int | None = None,
    ) -> bool:
        n = len(self.endpoints)
        prev_ep = self.active_endpoint
        last_err = ""
        for offset in range(n):
            idx = (start_idx + offset) % n
            ep = self.endpoints[idx]
            try:
                self._connect_endpoint_locked(idx, attach_controller=attach_controller)
                if ep != prev_ep or reason != "start":
                    self.failovers += 1
                    ev = {
                        "node_id": self.node_id,
                        "composer_id": self.composer_id,
                        "from": prev_ep,
                        "to": ep,
                        "reason": reason,
                        "failovers": self.failovers,
                    }
                    logger.warning("LEGACY_EXPERT_RELAY_FAILOVER %s", json.dumps(ev, sort_keys=True))
                    print(f"LEGACY_EXPERT_RELAY_FAILOVER {json.dumps(ev, sort_keys=True)}", flush=True)
                return True
            except Exception as exc:
                last_err = f"{ep}:{type(exc).__name__}:{exc}"
        self._close_transport_locked()
        self._mark_degraded_locked(f"{reason}:{last_err}", step=step)
        return False

    def _send_with_failover(self, method_name: str, *args: Any, **kwargs: Any) -> Any:
        n = len(self.endpoints)
        last_err: Exception | None = None
        for attempt in range(n):
            with self._lock:
                if self._stopped:
                    raise _ExpertRelayDegradedError("adapter stopped")
                if not self._connected or self.mesh is None:
                    ok = self._failover_locked(
                        start_idx=(self._active_idx + (1 if attempt > 0 else 0)) % n,
                        attach_controller=self._started,
                        reason=f"{method_name}_reconnect",
                    )
                    if not ok or self.mesh is None:
                        raise _ExpertRelayDegradedError(self._degraded_reason or "all relays unreachable")
                mesh = self.mesh
                cur_idx = self._active_idx
                cur_ep = self.active_endpoint
            try:
                return getattr(mesh, method_name)(*args, **kwargs)
            except Exception as exc:
                last_err = exc
                if attempt + 1 >= n:
                    with self._lock:
                        self._close_transport_locked()
                        self._mark_degraded_locked(f"{method_name}:{cur_ep}:{type(exc).__name__}:{exc}")
                    raise _ExpertRelayDegradedError(str(exc)) from exc
                with self._lock:
                    ok = self._failover_locked(
                        start_idx=(cur_idx + 1) % n,
                        attach_controller=self._started,
                        reason=f"{method_name}_error:{cur_ep}:{type(exc).__name__}",
                    )
                    if not ok:
                        raise _ExpertRelayDegradedError(self._degraded_reason or str(exc)) from exc
        raise _ExpertRelayDegradedError(str(last_err or "all relays unreachable"))

    def _send_evidence_with_failover(self, *args: Any, **kwargs: Any) -> Any:
        return self._send_with_failover("send_evidence", *args, **kwargs)

    def _send_state_with_failover(self, *args: Any, **kwargs: Any) -> Any:
        return self._send_with_failover("send_state", *args, **kwargs)

    def _snapshot_versions(self) -> dict[tuple[int, int], tuple[int, int]]:
        out: dict[tuple[int, int], tuple[int, int]] = {}
        for r_idx, rt in enumerate(self._coordinator.runtimes):
            for eid in range(int(rt.n_experts)):
                out[(r_idx, eid)] = (int(rt.base_versions[eid]), int(rt.scale_versions[eid]))
        return out

    def start(self) -> None:
        with self._lock:
            if self._started or self._stopped:
                return
            self._started = True
            self._failover_locked(start_idx=_start_endpoint_index(getattr(self, "_run_object", None), self.endpoints),
                                  attach_controller=True, reason="start")
        # Immediately poll the ownership epoch chain on startup/restart so
        # `_applied_epoch` is synced and any previously adopted blocks resume
        # before step 1 publishes state.
        try:
            self._last_epoch_poll_mono = 0.0
            self._poll_ownership_epoch(0)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Initial ownership epoch poll on start() failed: %s", exc)
        if getattr(self, "_expert_lane", None) is not None:
            self._expert_lane.start()

    def stop(self) -> None:
        if getattr(self, "_expert_lane", None) is not None:
            self._expert_lane.stop()
        with self._lock:
            if self._stopped:
                return
            self._stopped = True
            mesh, conn = self.mesh, self.connection
            self.mesh = None
            self.connection = None
            self._connected = False
        try:
            if mesh is not None:
                mesh.close()
        finally:
            try:
                self.controller.close()
            finally:
                if conn is not None:
                    conn.close()

    def _safe_point_ctx(self):
        sp = getattr(self._native, "_safe_point", None)
        return sp() if callable(sp) else contextlib.nullcontext()

    def _refresh_updated_experts(self, step: int = 0) -> list[tuple[int, int]]:
        """Invoke ``bindings.refresh_synced`` (``refresh_grouped_synced``) for every updated expert."""
        current = self._snapshot_versions()
        changed: list[tuple[int, int]] = []
        refresh_synced = getattr(self._bindings, "refresh_synced", None)
        step_local_folds = 0
        step_remote_installs = 0
        step_refreshed = 0
        step_max_base = 0
        for key, ver in current.items():
            prev = self._last_versions.get(key)
            if prev != ver:
                changed.append(key)
                r_idx, eid = key
                rt = self._coordinator.runtimes[r_idx]
                owned_lids = getattr(getattr(rt, "state", None), "owned_lids", None) or set()
                is_local_owner = eid in owned_lids
                if callable(refresh_synced):
                    refresh_synced(r_idx, eid)
                    self.refreshes_applied += 1
                    step_refreshed += 1
                if is_local_owner:
                    self.owned_expert_folds += 1
                    step_local_folds += 1
                else:
                    self.peer_expert_installs += 1
                    step_remote_installs += 1
                if int(ver[0]) > step_max_base:
                    step_max_base = int(ver[0])
                event = {
                    "step": int(step),
                    "node_id": self.node_id,
                    "composer_id": self.composer_id,
                    "layer_ordinal": int(r_idx),
                    "expert_id": int(eid),
                    "prev_base_version": int(prev[0]) if prev else 0,
                    "new_base_version": int(ver[0]),
                    "prev_scale_version": int(prev[1]) if prev else 0,
                    "new_scale_version": int(ver[1]),
                    "local_owner": bool(is_local_owner),
                    "source": "local_fold" if is_local_owner else "remote_peer_install",
                    "refreshed": bool(callable(refresh_synced)),
                }
                self.sync_events.append(event)
        if changed:
            expert_digests: dict[str, list[Any]] = {}
            for r_idx, eid in changed:
                try:
                    st_a = self._bridge.read_authoritative_state(
                        runtime_index=r_idx, expert_id=eid, force_checksum=False
                    )
                    rt_l = int(self._coordinator.runtimes[r_idx].layer_ordinal)
                    expert_digests[f"moe{rt_l}.expert{int(eid)}"] = [
                        int(st_a.base_version),
                        str(st_a.checksum),
                    ]
                except Exception:
                    pass
            summary = {
                "step": int(step),
                "node_id": self.node_id,
                "composer_id": self.composer_id,
                "changed_count": len(changed),
                "local_folds": step_local_folds,
                "remote_peer_installs": step_remote_installs,
                "refreshed": step_refreshed,
                "max_base_version": step_max_base,
                "total_owned_folds": self.owned_expert_folds,
                "total_peer_installs": self.peer_expert_installs,
                "expert_digests": expert_digests,
            }
            logger.info("LEGACY_EXPERT_SYNC_SUMMARY %s", json.dumps(summary, sort_keys=True))
            print(f"LEGACY_EXPERT_SYNC_SUMMARY {json.dumps(summary, sort_keys=True)}", flush=True)
        self._last_versions = current
        return changed

    def _sign_writer_auth(self, payload: bytes, channel: str) -> bytes:
        """Sign an Ed25519 writer-identity + epoch + payload-digest proof for relay fencing."""
        if (
            self._node_seed is None
            or self._participant_id is None
            or self._incarnation is None
            or self._run_object is None
        ):
            return b""
        from mesh.control.ownership_epoch import (
            dynamic_ownership_epochs_enabled,
            sign_writer_publish_auth,
        )

        if not dynamic_ownership_epochs_enabled(self._run_object):
            return b""
        ep_num = max(0, int(self._applied_epoch))
        return sign_writer_publish_auth(
            node_seed=self._node_seed,
            run_id=self._run_id,
            participant_id=self._participant_id,
            incarnation=self._incarnation,
            composer_id=int(self.composer_id),
            epoch=ep_num,
            payload=payload,
            channel=channel,
        )

    def _publish_handoff_bundle(self, *, channel: str, term: int, version: int, payload: bytes) -> bool:
        import hashlib
        from mesh.control.ownership_epoch import WRITER_AUTH_METADATA_KEY
        from mesh.runtime.backbone import backbone_pb2 as pb

        blake_digest = hashlib.blake2b(payload, digest_size=16).hexdigest()
        chunk_bytes = 512 * 1024

        def _chunks():
            header = pb.BundleHeader(
                run_id=self._run_id,
                channel=str(channel),
                composer_id=int(self.composer_id),
                node_id=int(self.node_id),
                term=int(term),
                version=int(version),
                checksum=blake_digest,
            )
            first = True
            for off in range(0, max(len(payload), 1), chunk_bytes):
                piece = payload[off : off + chunk_bytes]
                msg = pb.BundleChunk(
                    payload=piece,
                    last_chunk=(off + chunk_bytes >= len(payload)),
                    total_bytes=len(payload),
                )
                if first:
                    msg.header.CopyFrom(header)
                    first = False
                yield msg

        conn = self.connection
        if conn is None or getattr(conn, "stub", None) is None:
            return False
        auth_bytes = self._sign_writer_auth(payload, str(channel))
        metadata = [(WRITER_AUTH_METADATA_KEY, auth_bytes)] if auth_bytes else None
        ack = conn.stub.PublishBundle(_chunks(), timeout=60.0, metadata=metadata)
        return bool(getattr(ack, "accepted", False))

    def _fetch_handoff_bundle(self, block: int, epoch: int, expected_digest: bytes) -> bytes:
        from mesh.runtime.backbone import backbone_pb2 as pb
        from mesh.wire.status import DynError, DynStatus as _D

        channel = f"ownership-handoff/{int(epoch)}/{int(block)}"
        conn = self.connection
        if conn is None or getattr(conn, "stub", None) is None:
            raise DynError(_D.RETRY_UNAVAILABLE, "no active relay connection for handoff bundle fetch")
        pulled: list[bytes] = []
        for chunk in conn.stub.FetchBundle(
            pb.BundleRequest(
                run_id=self._run_id,
                channel=channel,
                have_version=-1,
                composer_id=int(self.composer_id),
            ),
            timeout=60.0,
        ):
            if chunk.payload:
                pulled.append(bytes(chunk.payload))
        if not pulled:
            raise DynError(_D.RETRY_UNAVAILABLE, f"handoff bundle unavailable on relay for {channel}")
        return b"".join(pulled)

    def _sync_evl_before_failover(self, block: int) -> None:
        mesh = self.mesh
        if mesh is not None and hasattr(mesh, "_evl_sync_once"):
            for _ in range(4):
                try:
                    n_items, truncated = mesh._evl_sync_once()
                    if hasattr(self.controller, "poll"):
                        self.controller.poll(completed_step=int(self.steps_notified))
                    if not truncated and n_items == 0:
                        break
                except Exception:
                    break

    def _evl_tail_for_block(self, block: int, *, page_limit: int = 512, max_pages: int = 64) -> dict[tuple[int, int], tuple[int, str]] | None:
        """Query the relay's current EVL (version, checksum) tail in paged metadata-only mode.

        Returns ``None`` (refuse/defer adoption) if the relay truncates without cursor progress
        or fails before emitting the ``done`` trailer.
        """
        import re as _re
        from mesh.runtime.backbone import backbone_pb2 as pb

        conn = self.connection
        if conn is None or getattr(conn, "stub", None) is None:
            return None
        try:
            tail: dict[tuple[int, int], tuple[int, str]] = {}
            cursor = ""
            eff_limit = max(1, min(4096, int(page_limit)))
            for _page in range(max(1, int(max_pages))):
                req = pb.SyncExpertsRequest(
                    run_id=self._run_id,
                    composer_id=int(self.composer_id),
                    want_all=True,
                    max_bytes=0,
                )
                md = [
                    ("x-mesh-evl-metadata-only", "1"),
                    ("x-mesh-evl-cursor", cursor),
                    ("x-mesh-evl-page-limit", str(eff_limit)),
                ]
                saw_done = False
                truncated = False
                last_key = ""
                for msg in conn.stub.SyncExperts(req, timeout=15.0, metadata=md):
                    for item in msg.items:
                        wk = str(item.wire_key)
                        if wk > last_key:
                            last_key = wk
                        m = _re.fullmatch(r"moe(\d+)\.expert(\d+)", wk)
                        if m is not None:
                            tail[(int(m.group(1)), int(m.group(2)))] = (
                                int(item.new_version),
                                str(item.new_checksum),
                            )
                    if getattr(msg, "done", False):
                        saw_done = True
                        truncated = bool(getattr(msg, "truncated", False))
                if not saw_done:
                    return None
                if not truncated:
                    return tail
                if not last_key or last_key <= cursor:
                    return None
                cursor = last_key
            return None
        except Exception:
            return None

    def _poll_ownership_epoch(self, step: int) -> None:
        """Poll relay for validator-signed ownership epoch chains and planned handoff requests."""
        import base64
        import os
        import time
        from mesh.control.ownership_epoch import (
            FROM_EPOCH_METADATA_KEY,
            HAVE_EPOCH_METADATA_KEY,
            dynamic_ownership_epochs_enabled,
            epoch_to_block_assignment,
            verify_ownership_epoch,
        )
        from mesh.runtime.active_assignment import active_assignment
        from mesh.runtime.async_expert_state import ExpertStateKey
        from mesh.runtime.backbone import backbone_pb2 as pb
        from mesh.runtime.owner_assignment import BlockAssignment
        from mesh.runtime.ownership_handoff import (
            apply_ownership_epoch_transition,
            export_block_state_bundle,
        )

        if self._run_object is None or self._participant_id is None or self._incarnation is None:
            return
        if not dynamic_ownership_epochs_enabled(self._run_object):
            return
        try:
            poll_s = float(os.environ.get("MESH_OWNERSHIP_EPOCH_POLL_S", "0.5") or 0.5)
        except ValueError:
            poll_s = 0.5
        now = time.monotonic()
        if (now - self._last_epoch_poll_mono) < max(0.0, poll_s):
            return
        self._last_epoch_poll_mono = now

        # Check quiesce timeouts FIRST so an abandoned handoff request never freezes a block.
        try:
            quiesce_timeout_s = float(os.environ.get("MESH_HANDOFF_QUIESCE_TIMEOUT_S", "45.0") or 45.0)
        except ValueError:
            quiesce_timeout_s = 45.0
        for q_block, (q_since, q_keys) in list(self._quiesced_blocks.items()):
            if (now - q_since) >= quiesce_timeout_s:
                if hasattr(self.controller, "clear_quiesced_handoff_keys"):
                    self.controller.clear_quiesced_handoff_keys(q_keys)
                self._quiesced_blocks.pop(q_block, None)
                logger.warning("OWNERSHIP_HANDOFF_QUIESCE_TIMEOUT block=%d after %.1fs", q_block, now - q_since)

        conn = self.connection
        if conn is None or getattr(conn, "stub", None) is None:
            return
        metadata: list[tuple[str, str]] = []
        if self._applied_epoch >= 0:
            metadata.append((HAVE_EPOCH_METADATA_KEY, str(self._applied_epoch)))
        else:
            metadata.append((FROM_EPOCH_METADATA_KEY, "0"))
        try:
            resp = conn.stub.GetAssignment(pb.AssignmentQuery(run_id=self._run_id), timeout=5.0, metadata=metadata)
        except TypeError:
            try:
                resp = conn.stub.GetAssignment(pb.AssignmentQuery(run_id=self._run_id), timeout=5.0)
            except Exception:
                return
        except Exception:
            return
        raw_active = str(getattr(resp, "active_json", "") or "")
        if not raw_active:
            return
        try:
            payload = json.loads(raw_active)
        except Exception:
            return
        if not isinstance(payload, dict) or payload.get("schema") != "signed_ownership_epoch:1":
            return

        cur_ba = active_assignment()
        if not isinstance(cur_ba, BlockAssignment):
            return

        # 1. Service any planned-handoff export requests targeting this node.
        active_req_blocks: set[int] = set()
        for req in payload.get("handoff_requests") or []:
            if not isinstance(req, dict):
                continue
            if (
                str(req.get("donor_pid", "")) != self._participant_id
                or int(req.get("donor_inc", -1)) != self._incarnation
            ):
                continue
            target_epoch = int(req.get("target_epoch", -1))
            block = int(req.get("block", -1))
            active_req_blocks.add(block)
            if target_epoch <= self._applied_epoch or (target_epoch, block) in self._exported_handoffs:
                continue
            if block not in cur_ba.blocks_for(self._participant_id, self._incarnation):
                continue
            block_keys = [ExpertStateKey(l, e) for b, l, e in cur_ba.geometry.slots if b == block]
            try:
                if hasattr(self.controller, "quiesce_handoff_keys"):
                    self.controller.quiesce_handoff_keys(block_keys)
                self._quiesced_blocks[block] = (now, block_keys)
                if hasattr(self.controller, "drain_fold_pipeline"):
                    self.controller.drain_fold_pipeline(int(step), timeout_s=15.0)
                if hasattr(self._coordinator, "optimizer") and hasattr(self._coordinator.optimizer, "drain_owner_lane"):
                    self._coordinator.optimizer.drain_owner_lane()
                # If a fold for any key in this block was already published to EVL
                # and is waiting on activation_delay_steps to activate locally, keep
                # the block quiesced and wait 1 step so the bundle includes it.
                receiver = getattr(self.controller, "state_receiver", None)
                has_pending = getattr(receiver, "has_pending_state", None)
                if callable(has_pending) and any(has_pending(k) for k in block_keys):
                    continue
                bundle_bytes, digest = export_block_state_bundle(
                    self._coordinator,
                    cur_ba.geometry,
                    block,
                    run_id=self._run_id,
                    epoch=target_epoch,
                    controller=self.controller,
                )
                cur_term = int(cur_ba.own(block)["term"])
                ok = self._publish_handoff_bundle(
                    channel=f"ownership-handoff/{target_epoch}/{block}",
                    term=cur_term,
                    version=max(1, int(step)),
                    payload=bundle_bytes,
                )
                if ok:
                    self._exported_handoffs.add((target_epoch, block))
                    ev = {
                        "step": int(step),
                        "node_id": self.node_id,
                        "composer_id": self.composer_id,
                        "target_epoch": target_epoch,
                        "block": block,
                        "term": cur_term,
                        "digest": digest.hex(),
                        "nbytes": len(bundle_bytes),
                    }
                    logger.info("OWNERSHIP_HANDOFF_EXPORTED %s", json.dumps(ev, sort_keys=True))
                    print(f"OWNERSHIP_HANDOFF_EXPORTED {json.dumps(ev, sort_keys=True)}", flush=True)
                else:
                    self._quiesced_blocks.pop(block, None)
                    if hasattr(self.controller, "clear_quiesced_handoff_keys"):
                        self.controller.clear_quiesced_handoff_keys(block_keys)
            except Exception as exc:  # noqa: BLE001
                self._quiesced_blocks.pop(block, None)
                if hasattr(self.controller, "clear_quiesced_handoff_keys"):
                    self.controller.clear_quiesced_handoff_keys(block_keys)
                logger.warning("Planned handoff export failed for epoch=%d block=%d: %s", target_epoch, block, exc)

        # If a previously quiesced block no longer has an active handoff request (expired/deleted), release quiesce.
        for q_block, (_q_since, q_keys) in list(self._quiesced_blocks.items()):
            if q_block not in active_req_blocks:
                self._quiesced_blocks.pop(q_block, None)
                if hasattr(self.controller, "clear_quiesced_handoff_keys"):
                    self.controller.clear_quiesced_handoff_keys(q_keys)

        # Compact unchanged fast path.
        if payload.get("unchanged"):
            return

        advertised_epoch = int(payload.get("epoch", -1))
        if advertised_epoch <= self._applied_epoch:
            return

        # 2. Gather the full chain from `self._applied_epoch + 1 .. advertised_epoch`.
        raw_chain_b64 = payload.get("chain_b64")
        if not raw_chain_b64:
            if self._applied_epoch >= 0 and advertised_epoch > self._applied_epoch + 1:
                try:
                    resp2 = conn.stub.GetAssignment(
                        pb.AssignmentQuery(run_id=self._run_id),
                        timeout=5.0,
                        metadata=[(FROM_EPOCH_METADATA_KEY, str(self._applied_epoch + 1))],
                    )
                    p2 = json.loads(str(getattr(resp2, "active_json", "") or "{}"))
                    raw_chain_b64 = p2.get("chain_b64")
                except Exception:
                    raw_chain_b64 = None
            if not raw_chain_b64:
                b64_epoch = str(payload.get("signed_epoch_b64", "") or "")
                if not b64_epoch:
                    return
                raw_chain_b64 = [b64_epoch]

        current_head_seq = int(payload.get("current_head_seq", 0) or 0)
        verified_links: list[Any] = []
        prev_ep = self._verified_epoch
        for b64_item in raw_chain_b64:
            try:
                signed_bytes = base64.b64decode(str(b64_item))
                cand = verify_ownership_epoch(
                    signed_bytes,
                    self._run_object,
                    previous=(prev_ep if prev_ep is not None else None),
                    current_head_seq=current_head_seq,
                )
            except DynError as exc:
                if exc.status == D.REFUSED_STATE:
                    break
                logger.warning("Refused ownership epoch link: %s", exc)
                return
            except Exception as exc:  # noqa: BLE001
                logger.warning("Failed to decode ownership epoch link: %s", exc)
                return
            if cand.epoch <= self._applied_epoch:
                prev_ep = cand
                continue
            verified_links.append(cand)
            prev_ep = cand

        if not verified_links:
            return

        # 3. Apply each verified epoch link in strict monotonic order.
        for idx_link, verified in enumerate(verified_links):
            cur_ba = active_assignment()
            if not isinstance(cur_ba, BlockAssignment):
                return
            is_historical = idx_link < (len(verified_links) - 1)
            new_ba = epoch_to_block_assignment(
                verified,
                cur_ba.geometry,
                revision=max(cur_ba.revision + 1, verified.epoch + 1),
                extra_composers=cur_ba.composer_map,
                previous=cur_ba,
            )
            moved_keys: list[ExpertStateKey] = []
            for b_row in verified.blocks:
                b_num = int(b_row["block"])
                old_row = cur_ba.own(b_num)
                if (
                    old_row.get("holder_pid") != b_row["writer_pid"]
                    or int(old_row.get("holder_inc", -1)) != int(b_row["writer_inc"])
                ):
                    moved_keys.extend(
                        ExpertStateKey(l, e) for blk, l, e in cur_ba.geometry.slots if blk == b_num
                    )
            try:
                transition = apply_ownership_epoch_transition(
                    self._coordinator,
                    self.controller,
                    old_assignment=cur_ba,
                    new_epoch=verified,
                    new_assignment=new_ba,
                    my_pid=self._participant_id,
                    my_inc=self._incarnation,
                    my_composer_id=self.composer_id,
                    bundle_fetcher=self._fetch_handoff_bundle,
                    evl_sync_fn=self._sync_evl_before_failover,
                    evl_tail_fn=self._evl_tail_for_block,
                    refresh_synced=getattr(self._bindings, "refresh_synced", None),
                    step=int(step),
                    is_historical_replay=is_historical,
                )
            except DynError as exc:
                if exc.status in (D.RETRY_UNAVAILABLE, D.REFUSED_DIGEST):
                    logger.warning("Deferring ownership epoch %d transition (retry at next step): %s", verified.epoch, exc)
                    return
                logger.warning("Ownership epoch %d transition refused: %s", verified.epoch, exc)
                return
            self._verified_epoch = verified
            self._applied_epoch = int(verified.epoch)
            self._quiesced_blocks.clear()
            self._last_versions = self._snapshot_versions()
            if moved_keys and self.mesh is not None:
                if hasattr(self.mesh, "flush_unowned_evidence_for_keys"):
                    transition["evidence_unowned_flushed"] = int(
                        self.mesh.flush_unowned_evidence_for_keys(moved_keys)
                    )
                if hasattr(self.mesh, "replay_recent_evidence_for_keys"):
                    oe_pol = (self._run_object or {}).get("ownership_epochs") or {}
                    replay_win_s = max(
                        120.0,
                        float(oe_pol.get("failover_heartbeat_timeout_ms", 45_000)) / 1000.0 + 30.0,
                    )
                    replayed, expired = self.mesh.replay_recent_evidence_for_keys(moved_keys, max_age_s=replay_win_s)
                    transition["evidence_replayed"] = int(replayed)
                    transition["evidence_expired"] = int(expired)
            transition["step"] = int(step)
            self.ownership_epoch_events.append(transition)
            logger.info("OWNERSHIP_EPOCH_APPLIED %s", json.dumps(transition, sort_keys=True))
            print(f"OWNERSHIP_EPOCH_APPLIED {json.dumps(transition, sort_keys=True)}", flush=True)

    _CAPTURE_SUMMARY_EVERY_STEPS = 32

    def _capture_summary(self, step: int) -> None:
        """One line every 32 step boundaries of a learner under a sealed expert profile: what its
        capture did (experts found due, captured, waiting and why, evidence sent and refused).  A
        learner that sends no evidence said nothing about it before: no counter of the capture
        reached its log, and the expert lane of a whole run could stand still while every role
        reported healthy."""
        try:
            if (getattr(self, "expert_lane_config", None) is None
                    or int(getattr(self, "steps_notified", 0)) % self._CAPTURE_SUMMARY_EVERY_STEPS):
                return
            ctl = self.controller
            metrics = {k: float(v) for k, v in sorted(dict(getattr(ctl, "_metrics", {}) or {}).items())
                       if k.startswith(("captur", "evidence_")) and not k.endswith("_ms") and float(v)}
            waiting: dict[str, int] = {}
            for entry in list((getattr(ctl, "_capture_gates", None) or {}).values()):
                waiting[str(entry[0])] = waiting.get(str(entry[0]), 0) + 1
            conn = dict(getattr(getattr(self.mesh, "conn", None), "metrics", {}) or {})
            summary = {
                "step": int(step), "boundaries": int(self.steps_notified), "composer_id": int(self.composer_id),
                "world_size": int(self.world_size), "controller": metrics, "experts_waiting_by_reason": waiting,
                "pending_experts": len(getattr(ctl, "_pending_keys", ()) or ()),
                "client": {k: float(v) for k, v in sorted(conn.items()) if k.startswith("evidence_") and float(v)},
                "degraded": bool(self.degraded),
            }
            _census = getattr(ctl, "expert_census_provider", None)
            if callable(_census):
                # a sealed learner census: the record this learner holds (epoch 0: none was shown yet)
                _cur = _census()
                summary["census"] = {"epoch": int(_cur.epoch), "learners": int(_cur.learners)}
            print(f"LEGACY_EXPERT_CAPTURE_SUMMARY {json.dumps(summary, sort_keys=True)}", flush=True)
        except Exception as exc:  # noqa: BLE001 - a line of the log, never a failed step
            logger.warning("capture summary failed at step %d (ignored): %s", int(step), exc)

    def after_optimizer_step(self, step: int) -> dict[str, Any]:
        """Drive local evidence capture, owner folding, state publication, and grouped-bank refresh.

        Never fails the training step if the expert relay(s) become unreachable: fails over
        across all configured relays and degrades gracefully with an alert if all are down.
        """
        lane = getattr(self, "_expert_lane", None)
        if lane is not None:
            # Sealed own pace: the step does what must happen between two steps and waits for nothing.
            return lane.training_step(int(step))
        return self._step_boundary(step)

    def _step_boundary(self, step: int, *, reconnect: bool = True) -> dict[str, Any]:
        if reconnect:   # under a sealed lane the lane's thread dials (and holds this lock while it does)
            with self._lock:
                if self._started and (self.degraded or not self._connected):
                    self._failover_locked(
                        start_idx=(self._active_idx + 1) % len(self.endpoints),
                        attach_controller=True,
                        reason="step_reconnect",
                        step=int(step),
                    )
        with self._safe_point_ctx():
            req_boundary = getattr(self._native, "require_optimizer_boundary", None)
            if callable(req_boundary):
                req_boundary()
            from mesh.runtime.expert_sync_scale import (
                compute_pinned_keys_for_learner,
                routed_sync_enabled,
            )

            if routed_sync_enabled(self.expert_lane_policy) and self.mesh is not None and hasattr(self.mesh, "set_routed_experts"):
                try:
                    self._routed_tracker.record_from_coordinator(self._coordinator, step=int(step))
                    cid = getattr(self, "composer_id", None)
                    if cid is not None and hasattr(self._routed_tracker, "set_pinned_keys"):
                        pinned = compute_pinned_keys_for_learner(
                            self._coordinator,
                            composer_id=int(cid),
                            world_size=int(getattr(self, "world_size", 1) or 1),
                            policy=self.expert_lane_policy,
                        )
                        self._routed_tracker.set_pinned_keys(pinned)
                    active_routed = self._routed_tracker.active_wire_keys(step=int(step))
                    if active_routed:
                        self.mesh.set_routed_experts(active_routed)
                except Exception as exc:  # noqa: BLE001 - tracker must never degrade training or folds
                    logger.warning("routed expert tracker failed at step %d (ignored): %s", int(step), exc)
            try:
                self._poll_ownership_epoch(int(step))
            except Exception as exc:  # noqa: BLE001
                logger.warning("Ownership epoch poll error at step %d: %s", int(step), exc)
            try:
                if hasattr(self.controller, "on_step_completed"):
                    self.controller.on_step_completed(int(step))
                poll_stats = self.controller.poll(completed_step=int(step))
            except _ExpertRelayDegradedError as exc:
                refreshed = self._refresh_updated_experts(step=int(step))
                self.steps_notified += 1
                return {
                    "step": int(step),
                    "poll": None,
                    "degraded": True,
                    "reason": str(exc),
                    "refreshed_experts": refreshed,
                    "owned_expert_folds": self.owned_expert_folds,
                    "peer_expert_installs": self.peer_expert_installs,
                }
            except Exception as exc:
                with self._lock:
                    self._mark_degraded_locked(f"step_error:{type(exc).__name__}:{exc}", step=int(step))
                refreshed = self._refresh_updated_experts(step=int(step))
                self.steps_notified += 1
                return {
                    "step": int(step),
                    "poll": None,
                    "degraded": True,
                    "reason": f"{type(exc).__name__}:{exc}",
                    "refreshed_experts": refreshed,
                    "owned_expert_folds": self.owned_expert_folds,
                    "peer_expert_installs": self.peer_expert_installs,
                }
            refreshed = self._refresh_updated_experts(step=int(step))
            self.steps_notified += 1
            self._capture_summary(int(step))
        return {
            "step": int(step),
            "poll": poll_stats,
            "degraded": bool(self.degraded),
            "refreshed_experts": refreshed,
            "owned_expert_folds": self.owned_expert_folds,
            "peer_expert_installs": self.peer_expert_installs,
        }


def decode_expert_artifact_for_mlx(artifact, old_codes) -> dict[str, Any]:
    """Decode a legacy ``ExpertStateArtifact`` (``MEXP1``/``FRS2``) against ``old_codes``
    into dense/patch components ready for an MLX ``ResidentSession`` / ``MLXBlockOwner``
    ternary bank update."""
    m = artifact.manifest
    decoded = decode_federated_expert_state(
        artifact.payload,
        old_codes,
        expected_kind=str(m.kind),
        expected_base_version=int(m.base_version),
        expected_new_version=int(m.new_version),
        expected_state_checksum=str(m.new_checksum),
    )
    return {
        "layer_ordinal": int(m.key.layer_index),
        "expert_id": int(m.key.expert_id),
        "base_version": int(m.base_version),
        "new_version": int(m.new_version),
        "scale_version": int(decoded.scale_version),
        "state_checksum": str(m.new_checksum),
        "decoded": decoded,
    }


def _unwrap_mlx_expert_session(target: Any) -> tuple[Any, Any]:
    """Unwrap ``(participant_or_none, ResidentSession)`` from an MLXParticipant or ResidentSession."""
    from mesh.participant.backends.mlx_native.session import ResidentSession
    if isinstance(target, ResidentSession):
        return None, target
    ensure = getattr(target, "_ensure_session", None)
    if callable(ensure):
        return target, ensure()
    sess = getattr(target, "_session", None)
    if isinstance(sess, ResidentSession):
        return target, sess
    raise TypeError(f"unsupported MLX learner target for legacy expert binding: {type(target).__name__}")


class MLXLegacyExpertAdapter(LegacyExpertAdapter):
    """Bind a native MLX learner (MLXParticipant / ResidentSession) to the legacy backbone expert mesh.

    Uses the exact same BackboneConnection, BackboneExpertMesh, FederatedReLoRACoordinator,
    FederatedReLoRAAsyncBridge, and FederatedReLoRAAsyncController as SparkLegacyExpertAdapter,
    bridging MLX ResidentSession's live routed expert LoRA adapters and NAX 2-bit ternary banks
    at every committed optimizer boundary.
    """

    def __init__(
        self,
        target: Any,
        *,
        endpoint: str | None = None,
        endpoints: Sequence[str] | None = None,
        run_id: str,
        composer_id: int,
        node_id: int,
        world_size: int,
        owned_slots: set[tuple[int, int]],
        region: str = "",
        weight: float = 1.0,
        membership_epoch: int = 0,
        controller_config: FederatedReLoRAControllerConfig | None = None,
        expert_lane_config: Mapping[str, Any] | None = None,
        poll_interval_s: float = 0.05,
        poll_wait_ms: int = 250,
        run_object: Mapping[str, Any] | None = None,
        participant_id: str | None = None,
        incarnation: int | None = None,
        node_seed: bytes | None = None,
        learner_proof_provider: Any = None,
        learner_seed: bytes | None = None,
        learner_participant_id: str | None = None,
        learner_incarnation: int = 1,
        learner_evidence_guard: LearnerEvidenceGuard | None = None,
    ) -> None:
        self._learner_proof_provider = _session_provider_of(run_object, learner_proof_provider)
        self._learner_seed = bytes(learner_seed) if learner_seed is not None else None
        self._learner_participant_id = str(learner_participant_id or "")
        self._learner_incarnation = int(learner_incarnation)
        self._learner_evidence_guard = learner_evidence_guard
        import numpy as np
        import torch
        from mesh.model.federated_relora import (
            FederatedReLoRAAdamW,
            FederatedReLoRAConfig,
            FederatedReLoRACoordinator,
            FederatedReLoRALayerRuntime,
        )
        from mesh.model.federated_relora_async import FederatedReLoRAAsyncBridge
        from mesh.model.moe_offload import OffloadedExpertState
        from mesh.participant.backends.mlx_native import nax_grouped_experts as _nax

        participant, session = _unwrap_mlx_expert_session(target)
        self._participant = participant
        self._session = session
        self._run_id = str(run_id)
        self._run_object: dict[str, Any] | None = dict(run_object) if run_object is not None else None
        self._participant_id: str | None = str(participant_id) if participant_id is not None else None
        self._incarnation: int | None = int(incarnation) if incarnation is not None else None
        self._node_seed: bytes | None = bytes(node_seed) if node_seed is not None else None
        self._verified_epoch: Any = None
        self._applied_epoch: int = -1
        self._exported_handoffs: set[tuple[int, int]] = set()
        self._quiesced_blocks: dict[int, tuple[float, list[Any]]] = {}
        self._last_epoch_poll_mono: float = 0.0
        self.ownership_epoch_events: deque[dict[str, Any]] = deque(maxlen=128)
        from mesh.control.ownership_epoch import dynamic_ownership_epochs_enabled as _dyn_ep_mlx
        _dyn_active_mlx = _dyn_ep_mlx(self._run_object)
        if _dyn_active_mlx:
            import os as _os
            _os.environ.setdefault("MESH_EVL", "1")
        self._lock = threading.RLock()
        self._started = False
        self._stopped = False

        pattern = str(session.pattern)
        self._moe_layer_indices: list[int] = [i for i, k in enumerate(pattern) if k == "E"]
        n_experts = int(session.num_experts)
        adapter_rank = int(session.config.get("adapter_rank", 32))
        lora_alpha = float(session.config.get("lora_alpha", 32.0))

        relora_cfg = FederatedReLoRAConfig(
            rank=adapter_rank,
            alpha=lora_alpha,
            beta1=0.9,
            beta2=0.95,
            adapter_weight_decay=0.0,
            restart_every_folds=0,
            merge_rule="owner_full_control_variate",
            persistent_heads=True,
            fleet_update_optimizer="linear",
            canonical_carry_rank=0,
            restart_every_tokens=0,
            fold_every_tokens=0,
            reanchor_tokens=0,
        )

        # The exact codes stay where they already are: packed, two bits per code, in the layer's
        # device bank.  The state reads an expert's int8 rows from it when a reader asks and keeps
        # no host copy (mesh/runtime/mlx_expert_bank_state.py).
        from mesh.runtime import mlx_expert_bank_state as _bank
        # Host copies of the adapter factors exist while the coordinator may write them (inside an
        # optimizer boundary); between boundaries an unwritten one is a view of the device array.
        self.factor_zero_copy = True
        self._factor_view_versions: dict[int, int] = {}
        self._factor_sync_versions: dict[int, int] = {}
        runtimes: list[FederatedReLoRALayerRuntime] = []
        for r_idx, layer_idx in enumerate(self._moe_layer_indices):
            exp_layer = session.model.experts[layer_idx]
            _bank_experts, bank_inter, bank_d_in = _bank.device_bank_geometry(exp_layer)
            if _bank_experts != n_experts:
                raise ValueError(f"MLX expert bank of layer {layer_idx} holds {_bank_experts} experts, expected {n_experts}")
            a_up_np, a_dn_np = _bank.read_device_bank_scales(exp_layer, n_experts)
            a_up = torch.from_numpy(a_up_np.astype(np.float32, copy=True))
            a_dn = torch.from_numpy(a_dn_np.astype(np.float32, copy=True))
            owned_e = sorted(eid for (lo, eid) in owned_slots if lo == r_idx)
            masters_up: dict[int, Any] = {}
            masters_dn: dict[int, Any] = {}
            for e in owned_e:
                up_i8, dn_i8 = _bank.read_device_bank_row(exp_layer, e)
                masters_up[e] = (torch.from_numpy(up_i8).to(torch.float32) * a_up[e]).clone()
                masters_dn[e] = (torch.from_numpy(dn_i8).to(torch.float32) * a_dn[e]).clone()
            state = _bank.MLXBankExpertState(
                layer_key=f"moe{r_idx}",
                expert_layer=exp_layer,
                n_experts=n_experts,
                inter=bank_inter,
                d_in=bank_d_in,
                a_up=a_up,
                a_dn=a_dn,
                masters_up=masters_up,
                masters_dn=masters_dn,
                owned_lids=set(owned_e),
            )
            rt = FederatedReLoRALayerRuntime(
                state=state,
                layer_ordinal=r_idx,
                composer_id=int(composer_id),
                world_size=int(world_size),
                config=relora_cfg,
            )
            # The factors' first memory comes from the general allocator, which keeps freed large
            # blocks; move them to memory that is returned when dropped, layer by layer, so the
            # block one layer frees is the block the next layer's construction takes.
            with torch.no_grad():
                for _factor in (rt.a_up, rt.b_up, rt.a_dn, rt.b_dn):
                    _factor.data = self._factor_private_copy(_factor.data)
            # Populate initial versions and adapters from live MLX session state.
            for eid in range(n_experts):
                meta = session.expert_metadata.get((layer_idx, eid))
                if meta is not None:
                    ident = meta[0]
                    rt.base_versions[eid] = int(ident.get("base_version", 0))
                    rt.scale_versions[eid] = int(ident.get("scale_version", 0))
                    rt.head_epochs[eid] = int(ident.get("head_epoch", 0))
            runtimes.append(rt)

        self._sync_adapters_mlx_to_runtimes(runtimes)
        # This optimizer never steps here (the adapters are stepped on the device): its zero
        # moments, twice the size of the factors, take memory only where a row reset writes them.
        adapter_opt = FederatedReLoRAAdamW(runtimes, relora_cfg, zeros_like=_bank.lazy_zeros_like)
        self._coordinator = FederatedReLoRACoordinator(
            runtimes, adapter_opt, composer_id=int(composer_id), world_size=int(world_size)
        )
        self._bridge = FederatedReLoRAAsyncBridge(
            self._coordinator, run_id=str(run_id), membership_epoch=int(membership_epoch)
        )
        if _dyn_active_mlx:
            self._bridge.allow_variable_contributor_count = True
        _configure_learner_tier_expert_bridge(
            self._bridge,
            run_object=self._run_object,
            world_size=int(world_size),
        )

        ep_list: list[str] = []
        if endpoints is not None:
            for ep in endpoints:
                s = str(ep).strip()
                if s and s not in ep_list:
                    ep_list.append(s)
        if endpoint is not None:
            s = str(endpoint).strip()
            if s and s not in ep_list:
                ep_list.insert(0, s)
        if not ep_list:
            raise ValueError("at least one legacy expert relay endpoint is required")
        self.endpoints: tuple[str, ...] = tuple(ep_list)
        # This adapter connects once, here, and has no failover at start: endpoint 0, as always, unless
        # the run seals outage.start_relay_majority; then the first relay that answers a connection.
        self.active_endpoint: str = self.endpoints[_start_endpoint_index(self._run_object, self.endpoints)]
        self.expert_lane_config: dict[str, Any] | None = (
            dict(expert_lane_config) if expert_lane_config is not None else None
        )
        from mesh.runtime.legacy_expert_profile import extract_expert_lane_policy

        self.expert_lane_policy = extract_expert_lane_policy(self.expert_lane_config)
        self._bridge._expert_policy = self.expert_lane_policy
        if self.expert_lane_config is not None:
            apply_expert_lane_env(self.expert_lane_config)

        self.connection = BackboneConnection(
            endpoint=str(self.active_endpoint),
            run_id=str(run_id),
            composer_id=int(composer_id),
            node_id=int(node_id),
            weight=float(weight),
            region=str(region),
            world_size=_relay_world_size(run_object, int(world_size)),
            membership_epoch=int(membership_epoch),
            register_auth_fn=lambda _req: _sign_register_statement(
                _req, proof_provider=self._learner_proof_provider, learner_seed=self._learner_seed,
                learner_participant_id=self._learner_participant_id,
                learner_incarnation=self._learner_incarnation, node_seed=self._node_seed,
            ),
        )
        self.mesh = BackboneExpertMesh(
            self.connection,
            world_size=_relay_world_size(run_object, int(world_size)),
            poll_interval_s=float(poll_interval_s),
            poll_wait_ms=int(poll_wait_ms),
            expert_lane_policy=self.expert_lane_policy,
            evidence_guard=self._learner_evidence_guard,
            require_signed_evidence=bool(self._learner_evidence_guard is not None),
        )
        _pub_cache_dir = getattr(self, "_published_blob_cache_dir", None)
        if _pub_cache_dir and _ta.is_checkpoint_free(run_object):
            from mesh.runtime.published_blob_cache import PublishedBlobCache
            self.mesh._published_blob_cache = PublishedBlobCache(_pub_cache_dir)
        if _dyn_active_mlx:
            self.mesh.writer_auth_fn = self._sign_writer_auth
            self.mesh.record_recent_evidence_for_failover = True
        # Every client holds the sealed run object for the checks of who wrote what it is served
        # (expert state, fold policy responses): they must not depend on the learner tier.
        self.mesh.sealed_run_object = self._run_object
        _bind_expert_census(self, self.mesh)
        _floor_dir = getattr(self, "_author_floor_dir", None)
        if _floor_dir is not None:
            from pathlib import Path as _FloorPath
            self.mesh.author_floor_path = _FloorPath(_floor_dir) / "expert_author_floors.json"
        if self._learner_proof_provider is None and self._node_seed is not None:
            # A member of the existing tier signs its evidence deliveries with its node key.
            self.mesh.mailbox_auth_seed = self._node_seed
        if self._learner_proof_provider is not None:
            self.mesh.learner_proof_provider = self._learner_proof_provider
            self.mesh.learner_seed = self._learner_seed
            self.mesh.run_object = self._run_object  # update_guards hook: sealed evidence sequence numbers
            self.mesh.learner_participant_id = self._learner_participant_id
            self.mesh.learner_incarnation = self._learner_incarnation
        if controller_config is not None:
            cfg = controller_config
        else:
            from mesh.runtime.active_assignment import active_assignment
            from mesh.runtime.owner_assignment import BlockAssignment
            _act = active_assignment()
            _owner_quorum = (
                len(_act.composer_map)
                if isinstance(_act, BlockAssignment) and _act.composer_map
                else 0
            )
            elc = self.expert_lane_config or {}
            cfg = FederatedReLoRAControllerConfig(
                evidence_bytes_per_step=int(elc.get("evidence_bytes_per_step", 16 * 1024 * 1024)),
                state_bytes_per_step=int(elc.get("state_bytes_per_step", 32 * 1024 * 1024)),
                activation_delay_steps=int(elc.get("activation_delay_steps", 1)),
                publish_deadline_steps=int(elc.get("publish_deadline_steps", 3100)),
                max_publish_workers=int(elc.get("max_publish_workers", 2)),
                max_prepare_pending=int(elc.get("max_prepare_pending", 2)),
                evidence_quorum=_owner_quorum,
            )
        self.controller = FederatedReLoRAAsyncController(
            self._bridge,
            config=cfg,
            send_evidence=self.mesh.send_evidence,
            send_state=self.mesh.send_state,
            expert_lane_policy=self.expert_lane_policy,
        )
        _bind_expert_census(self, self.mesh)
        from mesh.guards.engine import ExpertUpdateGuard
        _exp_ug_mlx = ExpertUpdateGuard.from_run_object(self._run_object)
        if _exp_ug_mlx is not None:
            self.controller.update_guards = _exp_ug_mlx
            self._bridge.update_guards = _exp_ug_mlx
            self._coordinator.update_guards = _exp_ug_mlx
        if _dyn_active_mlx:
            self.controller.dynamic_ownership_epochs_active = True

        def _resolve_legacy_context(artifact, placement):
            manifest = getattr(artifact, "manifest", None)
            if manifest is None:
                return None
            if (
                str(manifest.run_id) != str(self._bridge.run_id)
                or int(manifest.membership_epoch) != int(self._bridge.membership_epoch)
            ):
                return None
            block = placement.geometry.block_of(manifest.key.expert_id, manifest.key.layer_index)
            row = placement.own(block)
            if row.get("state") != "ACTIVE":
                return None
            return dict(
                placement.binding,
                block=block,
                holder_pid=row["holder_pid"],
                holder_inc=row["holder_inc"],
                term=row["term"],
            )

        def _guard_legacy_evidence(artifact, ctx, placement) -> bool:
            manifest = getattr(artifact, "manifest", None)
            if manifest is None or not isinstance(ctx, Mapping):
                return False
            if (
                str(manifest.run_id) != str(self._bridge.run_id)
                or int(manifest.membership_epoch) != int(self._bridge.membership_epoch)
            ):
                return False
            evidence_guard = getattr(self, "_learner_evidence_guard", None)
            if evidence_guard is not None:
                from mesh.control import learner_tier as _LT
                src_cid = int(getattr(manifest, "composer_id", 0) or 0)
                auth_bytes = getattr(artifact, "signed_rpc_auth", None) or ctx.get("signed_rpc_auth")
                if src_cid >= _LT.TIER_COMPOSER_BASE_START or auth_bytes:
                    if not getattr(artifact, "_owner_evidence_auth_verified", False):
                        payload_digest = getattr(artifact, "_evidence_payload_digest", None) or ctx.get("payload_digest")
                        idem = str(getattr(artifact, "_evidence_idempotency_key", "") or ctx.get("idempotency_key") or "")
                        dest_comp = int(getattr(artifact, "_evidence_dest_composer", None) or ctx.get("dest_composer", self.controller.composer_id))
                        if not auth_bytes or not isinstance(payload_digest, (bytes, bytearray)):
                            evidence_guard.rejected_count += 1
                            return False
                        _authn = getattr(self, "_evidence_authenticator", None)
                        if _authn is None and getattr(self, "_evidence_authenticator_checked", False) is False:
                            # update_guards hook (sealed only): signature, live admitted session and
                            # per-identity sequence checked by this owner; nobody feeds it keys.
                            from mesh.guards.evidence_auth import authenticator_for_owner
                            self._evidence_authenticator_checked = True
                            _authn = self._evidence_authenticator = authenticator_for_owner(
                                getattr(self, "_run_object", None), getattr(evidence_guard, "_verifier", None),
                                local_fence_check=getattr(evidence_guard, "_local_fence_check", None),
                            )
                        if _authn is not None:
                            _res = _authn.authenticate(
                                auth_bytes=bytes(auth_bytes), run_id=str(manifest.run_id), dest_composer=dest_comp,
                                idempotency_key=idem, payload_digest=bytes(payload_digest),
                                item_id=f"{manifest.key}|{src_cid}|{getattr(manifest, 'base_version', '')}|{getattr(manifest, 'payload_sha256', '')}",
                                expert_key=(int(manifest.key.layer_index), int(manifest.key.expert_id)),
                                claimed_assignments=int(getattr(manifest, "assignment_count", 1) or 1),
                            )
                            if not _res.ok:
                                evidence_guard.rejected_count += 1
                                return False
                            evidence_guard.verified_count += 1
                            _claims = self.__dict__.setdefault("_evidence_composer_claims", {})
                            _who = f"{_res.participant_id}/{_res.incarnation}"
                            if _claims.setdefault(src_cid, _who) != _who:
                                # Another admitted participant already delivers under this composer id.
                                # Which of the two it belongs to is not in any record this owner can
                                # verify: refuse, strike neither.
                                evidence_guard.rejected_count += 1
                                return False
                            try:
                                artifact._guard_authenticated_identity = str(src_cid)
                            except Exception:
                                pass
                            return (
                                placement.physical_owner(manifest.key.expert_id, layer_index=manifest.key.layer_index)
                                == int(self.controller.composer_id)
                            )
                        try:
                            evidence_guard.verify_signed_evidence(
                                auth_bytes=bytes(auth_bytes),
                                run_id=str(manifest.run_id),
                                dest_composer=dest_comp,
                                idempotency_key=idem,
                                payload_digest=bytes(payload_digest),
                            )
                        except Exception:
                            return False
            return (
                placement.physical_owner(manifest.key.expert_id, layer_index=manifest.key.layer_index)
                == int(self.controller.composer_id)
            )

        def _owner_node_ids_from_assignment():
            import os as _os
            from mesh.runtime.active_assignment import active_assignment
            from mesh.runtime.owner_assignment import BlockAssignment
            rec = active_assignment()
            if isinstance(rec, BlockAssignment) and rec.composer_map:
                span = max(1, int(_os.environ.get("MESH_FEDERATED_RELORA_NODE_SPAN", "8") or 8))
                return frozenset(int(cid) // span for cs in rec.composer_map.values() for cid in cs)
            return None

        self.controller._legacy_expert_ownership_context = _resolve_legacy_context
        self.controller.block_evidence_guard = _guard_legacy_evidence
        self.controller.owner_learner_evidence_guard = learner_evidence_guard
        self.controller._legacy_owner_node_ids_fn = _owner_node_ids_from_assignment
        if _dyn_active_mlx:
            self.controller.dynamic_ownership_epochs_active = True
        self._last_versions: dict[tuple[int, int], tuple[int, int]] = self._snapshot_versions()
        self.composer_id = int(composer_id)
        self.node_id = int(node_id)
        self.world_size = int(world_size)
        self.refreshes_applied = 0
        self.peer_expert_installs = 0
        self.owned_expert_folds = 0
        self.steps_notified = 0
        self.unversioned_bank_flushes = 0
        self.sync_events: list[dict[str, Any]] = []

    def _snapshot_versions(self) -> dict[tuple[int, int], tuple[int, int]]:
        out: dict[tuple[int, int], tuple[int, int]] = {}
        for r_idx, rt in enumerate(self._coordinator.runtimes):
            for eid in range(int(rt.n_experts)):
                out[(r_idx, eid)] = (int(rt.base_versions[eid]), int(rt.scale_versions[eid]))
        return out

    def _sync_adapters_mlx_to_runtimes(self, runtimes=None) -> None:
        import mlx.core as mx
        import numpy as np
        import torch

        rts = self._coordinator.runtimes if runtimes is None else runtimes
        params = self._session.model.params
        for r_idx, layer_idx in enumerate(self._moe_layer_indices):
            rt = rts[r_idx]
            prefix = f"layers.{layer_idx}.experts."
            mapping = (
                ("up_A", rt.a_up),
                ("up_B", rt.b_up),
                ("dn_A", rt.a_dn),
                ("dn_B", rt.b_dn),
            )
            with torch.no_grad():
                for suffix, dst in mapping:
                    arr = params[prefix + suffix]
                    mx.eval(arr)
                    src_np = np.asarray(arr, dtype=np.float32)
                    src = torch.from_numpy(src_np).to(dtype=dst.dtype, device=dst.device)
                    viewed_at = self._factor_view_versions.get(id(dst))
                    if viewed_at is not None:
                        # Between two boundaries this tensor was a view of the device array (see
                        # release_boundary_copies): nothing may have written it.
                        if dst._version != viewed_at:
                            self._factor_view_was_written(rts, f"layer {layer_idx} {suffix}")
                        dst.data = self._factor_private_copy(src)
                        del self._factor_view_versions[id(dst)]
                    else:
                        dst.copy_(src)
                    self._factor_sync_versions[id(dst)] = dst._version

    def _factor_view_was_written(self, runtimes, where: str) -> None:
        """A factor tensor was written while it was a view: the write went into the device array.

        Nothing in the product writes these tensors between boundaries (such a write was lost at
        the next sync when they were copies).  If it happens the session's parameters were
        changed behind the optimizer: the learner must not train on, checkpoint or report that
        state.  The participant's fault latch refuses its next step and every capture; the
        supervisor then ends the process and the learner rejoins from verified state."""
        import torch

        self.factor_zero_copy = False
        with torch.no_grad():
            for rt in runtimes:
                for tensor in (rt.a_up, rt.b_up, rt.a_dn, rt.b_dn):
                    if self._factor_view_versions.pop(id(tensor), None) is not None:
                        tensor.data = self._factor_private_copy(tensor.data)
        if self._participant is not None and getattr(self._participant, "_fault", None) is None:
            try:
                self._participant._fault = "expert-factor-view-written"
            except Exception:  # noqa: BLE001
                pass
        message = (f"expert factor rows ({where}) were written outside the optimizer boundary "
                   "while they were a view of the device array; the learner is stopped")
        print(f"LEGACY_EXPERT_FACTOR_VIEW_WRITTEN {json.dumps({'where': where}, sort_keys=True)}", flush=True)
        raise RuntimeError(message)

    def _factor_private_copy(self, src):
        """``src`` copied into memory of its own that goes back to the system the moment it is dropped."""
        from mesh.runtime.mlx_expert_bank_state import lazy_zeros
        out = lazy_zeros(src.shape, src.dtype)
        out.copy_(src)
        return out

    def release_boundary_copies(self) -> int:
        """End of an optimizer boundary: a factor tensor nothing wrote since the sync becomes a view.

        Inside a boundary the coordinator works on host copies of the adapter factors, exactly
        as before: it may write rows there, and a row it wrote is pushed to the device.  Between
        boundaries the copies are only read.  A copy that was not written at this boundary holds
        the device array's bytes, so it is replaced by a view of that array (4.2 GiB of copies at
        the launch shape, during the step, when memory is shortest); a tensor that WAS written
        keeps its copy until the next sync, which is what readers saw before.  Returns the number
        of tensors now views."""
        import mlx.core as mx
        import numpy as np
        import torch

        if not self.factor_zero_copy:
            return 0
        params = self._session.model.params
        count = 0
        for r_idx, layer_idx in enumerate(self._moe_layer_indices):
            rt = self._coordinator.runtimes[r_idx]
            prefix = f"layers.{layer_idx}.experts."
            for suffix, dst in (("up_A", rt.a_up), ("up_B", rt.b_up), ("dn_A", rt.a_dn), ("dn_B", rt.b_dn)):
                if id(dst) in self._factor_view_versions:
                    count += 1
                    continue
                if dst._version != self._factor_sync_versions.get(id(dst)):
                    continue
                arr = params[prefix + suffix]
                if not isinstance(arr, mx.array) or arr.dtype != mx.float32 or dst.dtype != torch.float32 \
                        or tuple(int(n) for n in arr.shape) != tuple(dst.shape):
                    continue
                mx.eval(arr)
                host = np.asarray(arr)
                if host.dtype != np.float32 or host.flags.owndata:
                    continue
                dst.data = torch.from_numpy(host)
                self._factor_view_versions[id(dst)] = dst._version
                count += 1
        return count

    def _sync_counts_mlx_to_runtimes(self) -> None:
        import mlx.core as mx
        import numpy as np
        import torch

        last_counts = getattr(self._session, "last_step_counts", None) or {}
        for r_idx, layer_idx in enumerate(self._moe_layer_indices):
            rt = self._coordinator.runtimes[r_idx]
            cnt_arr = last_counts.get(layer_idx)
            if cnt_arr is None:
                continue
            mx.eval(cnt_arr)
            cnt_t = torch.from_numpy(np.asarray(cnt_arr, dtype=np.int64))
            with torch.no_grad():
                rt.assignment_counts.add_(cnt_t.to(rt.assignment_counts.dtype))
                rt.total_assignment_counts.add_(cnt_t.to(rt.total_assignment_counts.dtype))

    def _push_updated_expert_to_mlx(self, r_idx: int, eid: int) -> None:
        import mlx.core as mx
        import numpy as np
        from mesh.participant.backends.mlx_native import nax_grouped_experts as _nax
        from mesh.runtime.fleet_formats.tensors import TensorBytes

        layer_idx = self._moe_layer_indices[r_idx]
        rt = self._coordinator.runtimes[r_idx]
        state = rt.state
        a_up = float(state.a_up[eid].item())
        a_dn = float(state.a_dn[eid].item())
        # Scales always; the codes when an install of this expert is waiting for the device.
        state.flush_row(state.lid_of[int(eid)], alpha_up=a_up, alpha_dn=a_dn)

        # Copy reset/reanchored LoRA adapter rows from runtime back to MLX params and reset adapter AdamW moments.
        prefix = f"layers.{layer_idx}.experts."
        params = self._session.model.params
        opt_state = self._session.optimizer_state
        for suffix, src_param in (
            ("up_A", rt.a_up),
            ("up_B", rt.b_up),
            ("dn_A", rt.a_dn),
            ("dn_B", rt.b_dn),
        ):
            pname = prefix + suffix
            row_np = src_param[eid].detach().cpu().float().numpy()
            row_mx = mx.array(row_np, dtype=mx.float32)
            cur = params[pname]
            params[pname] = cur.at[eid].add(row_mx - cur[eid])
            if pname in opt_state:
                entry = dict(opt_state[pname])
                for slot in ("m", "v"):
                    if slot in entry:
                        v = entry[slot]
                        entry[slot] = v.at[eid].add(-v[eid])
                if "step" in entry:
                    st_arr = entry["step"]
                    if getattr(st_arr, "ndim", 0) >= 1:
                        entry["step"] = st_arr.at[eid].add(-st_arr[eid])
                opt_state[pname] = entry
        mx.eval(
            *[params[prefix + s] for s in ("up_A", "up_B", "dn_A", "dn_B")],
            *[opt_state[prefix + s] for s in ("up_A", "up_B", "dn_A", "dn_B") if (prefix + s) in opt_state],
        )

        # Update session.expert_metadata so local checkpoints retain the authoritative version/checksum/scales.
        st_auth = self._bridge.read_authoritative_state(runtime_index=r_idx, expert_id=eid, force_checksum=True)
        prev_meta = self._session.expert_metadata.get((layer_idx, eid))
        if prev_meta is not None:
            ident_dict = dict(prev_meta[0])
            ident_dict["base_version"] = int(st_auth.base_version)
            ident_dict["scale_version"] = int(st_auth.scale_version)
            ident_dict["head_epoch"] = int(rt.head_epochs[eid])
            scales_tb = TensorBytes(
                "float32",
                (2,),
                np.asarray([a_up, a_dn], dtype="<f4").tobytes(),
            )
            self._session.expert_metadata[(layer_idx, eid)] = (
                ident_dict,
                str(st_auth.checksum),
                scales_tb,
                prev_meta[3],
            )

    _sign_writer_auth = SparkLegacyExpertAdapter._sign_writer_auth
    _publish_handoff_bundle = SparkLegacyExpertAdapter._publish_handoff_bundle
    _fetch_handoff_bundle = SparkLegacyExpertAdapter._fetch_handoff_bundle
    _sync_evl_before_failover = SparkLegacyExpertAdapter._sync_evl_before_failover
    _evl_tail_for_block = SparkLegacyExpertAdapter._evl_tail_for_block

    def _poll_ownership_epoch(self, step: int) -> None:
        """Poll relay for validator-signed ownership epochs on the Apple MLX backend."""
        # Bind `_bindings.refresh_synced` shim so SparkLegacyExpertAdapter's epoch
        # applier pushes every adopted/refreshed expert row into MLX NAX + params.
        if not hasattr(self, "_bindings"):
            self._bindings = type(
                "_MLXRefreshShim",
                (),
                {"refresh_synced": lambda _s, r_idx, eid: self._push_updated_expert_to_mlx(r_idx, eid)},
            )()
        SparkLegacyExpertAdapter._poll_ownership_epoch(self, step)

    def start(self) -> None:
        with self._lock:
            if self._started or self._stopped:
                return
            self.connection.register()
            self.mesh.attach_controller(self.controller)
            self._started = True
        try:
            self._last_epoch_poll_mono = 0.0
            self._poll_ownership_epoch(0)
        except Exception as exc:  # noqa: BLE001
            logger.warning("MLX initial ownership epoch poll on start() failed: %s", exc)
        with self._safe_lock_ctx():
            self.release_boundary_copies()

    def stop(self) -> None:
        with self._lock:
            if self._stopped:
                return
            self._stopped = True
        try:
            self.mesh.close()
        finally:
            try:
                self.controller.close()
            finally:
                self.connection.close()

    def _safe_lock_ctx(self):
        lock = getattr(self._participant, "_lock", None)
        return lock if lock is not None else contextlib.nullcontext()

    def after_optimizer_step(self, step: int) -> dict[str, Any]:
        """Drive MLX adapter sync, evidence upload, owner folding, publication, and NAX bank install."""
        with self._safe_lock_ctx():
            self._sync_adapters_mlx_to_runtimes()
            self._sync_counts_mlx_to_runtimes()
            try:
                self._poll_ownership_epoch(int(step))
            except Exception as exc:  # noqa: BLE001
                logger.warning("MLX ownership epoch poll error at step %d: %s", int(step), exc)
            if hasattr(self.controller, "on_step_completed"):
                self.controller.on_step_completed(int(step))
            poll_stats = self.controller.poll(completed_step=int(step))
            current = self._snapshot_versions()
            refreshed: list[tuple[int, int]] = []
            for key, ver in current.items():
                prev = self._last_versions.get(key)
                if prev != ver:
                    refreshed.append(key)
                    r_idx, eid = key
                    rt = self._coordinator.runtimes[r_idx]
                    owned_lids = getattr(getattr(rt, "state", None), "owned_lids", None) or set()
                    is_local_owner = eid in owned_lids
                    self._push_updated_expert_to_mlx(r_idx, eid)
                    self.refreshes_applied += 1
                    if is_local_owner:
                        self.owned_expert_folds += 1
                    else:
                        self.peer_expert_installs += 1
                    event = {
                        "step": int(step),
                        "node_id": self.node_id,
                        "composer_id": self.composer_id,
                        "layer_ordinal": int(r_idx),
                        "expert_id": int(eid),
                        "prev_base_version": int(prev[0]) if prev else 0,
                        "new_base_version": int(ver[0]),
                        "prev_scale_version": int(prev[1]) if prev else 0,
                        "new_scale_version": int(ver[1]),
                        "local_owner": bool(is_local_owner),
                        "source": "local_fold" if is_local_owner else "remote_peer_install",
                        "refreshed": True,
                        "backend": "mlx-metal",
                    }
                    self.sync_events.append(event)
                    logger.info("LEGACY_EXPERT_SYNC_EVENT %s", json.dumps(event, sort_keys=True))
                    print(f"LEGACY_EXPERT_SYNC_EVENT {json.dumps(event, sort_keys=True)}", flush=True)
            # An install that changed codes without moving the row's versions has no event above;
            # the device bank still follows the state, at this boundary.
            for r_idx, rt in enumerate(self._coordinator.runtimes):
                for lid in rt.state.pending_local_ids():
                    eid = int(rt.state.expert_ids[lid])
                    rt.state.flush_row(lid, alpha_up=float(rt.state.a_up[eid].item()),
                                       alpha_dn=float(rt.state.a_dn[eid].item()))
                    self.unversioned_bank_flushes += 1
            self._last_versions = current
            self.steps_notified += 1
            self.release_boundary_copies()
        return {
            "step": int(step),
            "poll": poll_stats,
            "refreshed_experts": refreshed,
            "owned_expert_folds": self.owned_expert_folds,
            "peer_expert_installs": self.peer_expert_installs,
        }


def attach_legacy_expert_adapter(
    target: Any,
    *,
    run_object: Mapping[str, Any],
    backend: str = "cuda",
    composer_id: int | None = None,
    node_id: int,
    world_size: int | None = None,
    owned_slots: set[tuple[int, int]] | None = None,
    region: str = "",
    weight: float = 1.0,
    membership_epoch: int = 0,
    controller_config: FederatedReLoRAControllerConfig | None = None,
    start: bool = True,
    participant_id: str | None = None,
    incarnation: int | None = None,
    node_seed: bytes | None = None,
    learner_proof_provider: Any = None,
    learner_seed: bytes | None = None,
    learner_participant_id: str | None = None,
    learner_incarnation: int = 1,
    learner_evidence_guard: LearnerEvidenceGuard | None = None,
    expert_state_dir: Any = None,
    published_blob_cache_dir: Any = None,
) -> LegacyExpertAdapter:
    """Attach a native Spark or MLX learner to the legacy backbone expert sharing lane.

    ``expert_state_dir``: a directory on the learner's durable volume. The floors of who may write an
    owner slot (the highest term verified per slot) are kept there across a restart; None keeps them
    in the process only.

    Fails closed with ``DynError(REFUSED_POLICY)`` unless the authenticated
    ``run_object`` explicitly selects ``trunk_authority == "legacy_home"`` AND
    ``legacy_trunk_home.expert_lane == True``.
    """
    if not _ta.legacy_trunk_home_enabled(dict(run_object)):
        raise DynError(
            D.REFUSED_POLICY,
            "legacy expert adapter requires authenticated trunk_authority == 'legacy_home'",
        )
    policy = _ta.validate(dict(run_object))
    if not bool(policy.get("expert_lane", False)):
        raise DynError(
            D.REFUSED_POLICY,
            "legacy expert adapter requires authenticated legacy_trunk_home.expert_lane == True",
        )
    endpoints = tuple(str(r) for r in policy["relays"])
    elc = extract_sealed_expert_lane_config(run_object)
    # Trusted owner hosts (sealed): a learner writes no expert.  Its evidence for
    # expert e goes to owner slot e % slots and it installs what that slot publishes.
    from mesh.runtime import expert_owner_hosts as _owner_hosts

    _oh_policy = _owner_hosts.owner_hosting_policy(run_object)
    if _oh_policy is not None:
        from mesh.runtime import active_assignment as _active_assignment

        _active_assignment.install_owner_host_slots(int(_oh_policy.owner_host_slots))
    # Allow non-CUDA backends (e.g. MLX) to supply a backend-native LegacyExpertAdapter
    # while keeping all RunObject policy enforcement, config application, and relay wiring here.
    custom_attach = getattr(target, "attach_legacy_expert_adapter", None)
    if callable(custom_attach):
        if elc is not None:
            apply_expert_lane_env(elc)
        adapter = custom_attach(
            run_object=dict(run_object),
            endpoints=endpoints,
            run_id=str(policy["run_id"]),
            composer_id=composer_id,
            node_id=int(node_id),
            world_size=world_size,
            region=region,
            weight=weight,
            membership_epoch=membership_epoch,
            controller_config=controller_config,
            expert_lane_config=elc,
        )
        if not isinstance(adapter, LegacyExpertAdapter):
            raise DynError(
                D.REFUSED_BINDING,
                f"custom attach_legacy_expert_adapter must return LegacyExpertAdapter, got {type(adapter).__name__}",
            )
        adapter._author_floor_dir = expert_state_dir
        adapter._published_blob_cache_dir = published_blob_cache_dir
        if start:
            adapter.start()
        return adapter
    if backend == "mlx-metal":
        if composer_id is None or world_size is None or owned_slots is None:
            raise DynError(
                D.REFUSED_BINDING,
                "MLX legacy expert adapter requires explicit composer_id, world_size, and owned_slots",
            )
        adapter = MLXLegacyExpertAdapter(
            target,
            endpoints=endpoints,
            run_id=str(policy["run_id"]),
            composer_id=int(composer_id),
            node_id=int(node_id),
            world_size=int(world_size),
            owned_slots=set(owned_slots),
            region=region,
            weight=weight,
            membership_epoch=int(membership_epoch),
            controller_config=controller_config,
            expert_lane_config=elc,
            run_object=run_object,
            participant_id=participant_id,
            incarnation=incarnation,
            node_seed=node_seed,
            learner_proof_provider=learner_proof_provider,
            learner_seed=learner_seed,
            learner_participant_id=learner_participant_id,
            learner_incarnation=int(learner_incarnation),
            learner_evidence_guard=learner_evidence_guard,
        )
        adapter._author_floor_dir = expert_state_dir
        adapter._published_blob_cache_dir = published_blob_cache_dir
        if start:
            adapter.start()
        return adapter
    _native, _bindings, coordinator, bridge = _unwrap_spark_expert_components(target)
    resolved_composer = int(coordinator.composer_id) if composer_id is None else int(composer_id)
    resolved_world = int(coordinator.world_size) if world_size is None else int(world_size)
    resolved_epoch = int(getattr(bridge, "membership_epoch", membership_epoch))
    adapter = SparkLegacyExpertAdapter(
        target,
        endpoints=endpoints,
        run_id=str(policy["run_id"]),
        composer_id=resolved_composer,
        node_id=int(node_id),
        world_size=resolved_world,
        region=region,
        weight=weight,
        membership_epoch=resolved_epoch,
        controller_config=controller_config,
        expert_lane_config=elc,
        run_object=run_object,
        participant_id=participant_id,
        incarnation=incarnation,
        node_seed=node_seed,
        learner_proof_provider=learner_proof_provider,
        learner_seed=learner_seed,
        learner_participant_id=learner_participant_id,
        learner_incarnation=int(learner_incarnation),
        learner_evidence_guard=learner_evidence_guard,
    )
    adapter._author_floor_dir = expert_state_dir
    adapter._published_blob_cache_dir = published_blob_cache_dir
    from mesh.guards.spot_experts import on_expert_adapter as _spot_experts; _spot_experts(adapter, run_object)  # update_guards hook: sealed spot_continuation (absent: nothing)
    if start:
        adapter.start()
    return adapter
