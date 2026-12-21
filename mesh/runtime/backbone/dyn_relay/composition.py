"""C06 production service graph. No fixture authorities or extra elections.

Inputs are local dependency slots, NOT a new signed configuration format.
Owners must validate their artifacts before supplying them. An absent producer
stays unavailable; in particular a Join hardware report cannot supply throughput
or owner eligibility. Signed v2 policy adoption is a subsequent schema mount.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
import logging
import threading
import time
from types import SimpleNamespace
from types import MappingProxyType
from typing import Callable

from mesh.control import schema as S
from mesh.control.services import ElectedService
from mesh.control.services.opening import OpeningService
from mesh.control.services.planner import PlannerService
from mesh.control.services.supervisor import SupervisorService
from mesh.data.clock import ClockReader
from mesh.data.grants import genesis_rows
from mesh.data.service import DataService
from mesh.data.tiles import CorpusManifest
from mesh.wire import ids
from mesh.wire.status import DynError, DynStatus as D

log = logging.getLogger(__name__)


def verified_plan(config, now_ms):
    """Use schema's explicit v2 boundary over the actual signed run directory."""
    from .config import RelayConfig
    # Keep one validator for the launcher and in-process consumers. The
    # unbound form also supports path-only callers without a second verifier.
    return RelayConfig.plan(config, now_ms)


def policy_objects(runtime):
    """CID-bound policy closure; local files supply bytes, never authority."""
    from mesh.control import heads
    r = runtime
    if r.ro["v"] == 1:
        return {}, None
    names = {"capability-limits": "capability-limits.cbor", "t1-cluster-map": "cluster-map.cbor",
        "route-spec": "route-spec.cbor", "admission-policy": "admission-policy.cbor",
        "model-shape": "model-shape.cbor", "training-recipe": "training-recipe.cbor",
        "recompute-certification": "recompute-certification.cbor", "cluster-genesis-cover": "cluster-geneses.cbor",
        "native-fold-certification-v1": "native-fold-certification.cbor",
        "bootstrap-contributors": "bootstrap-contributors.cbor",
        "native-export-inventory-v1": "native-export-inventory.cbor",
        "canon-manifest": "canon-manifest.cbor"}
    objects = {}
    for cid, record in S.run_policy_dependencies(r.ro):
        path = r.config.run_dir / names[record]
        raw = path.read_bytes() if path.exists() else r.sink.required_get(cid)
        if raw is None:
            raise DynError(D.RETRY_UNAVAILABLE, record + " closure unavailable")
        if ids.cid(raw) != cid:
            raise DynError(D.REFUSED_DIGEST, record + " differs from signed RunObject")
        objects[cid] = raw
    policy = S.POLICY_COPIES.decode((r.config.run_dir / "policy-copy.cbor").read_bytes())
    S.validate_policy_binding(policy, r.ro, r.plan.run_object_env)
    heads.validate_v2_policy_closure(r.ro, policy, objects.get,
        root_pubkey=(r.config.run_dir / "root.pub").read_bytes(),
        expected_etcd_cluster_id=r.plan.cluster_genesis["etcd_cluster_id"],
        expected_cluster_genesis=r.plan.cluster_genesis)
    for cid, raw in objects.items():
        r.sink.put(cid, raw)
    if 'native_exports_cid' in r.ro:
        from mesh.runtime.fleet_native_registry import stage
        def native_blob(cid):
            if cid in objects:return objects[cid]
            path = r.config.run_dir/'native-exports'/cid.hex()
            return path.read_bytes() if path.is_file() else r.sink.required_get(cid)
        copies = None
        if r.ro.get('native_trunk_model', {}).get('v') in (3, 4, 5):
            with (r.config.run_dir/'native-trunk-copies.cbor').open('rb') as physical:
                copies = physical.read(S.CONTROL_BYTES+1)
        from mesh.runtime.backbone.dyn_relay import stage_reuse
        def stage_all(put):
            return stage(r.ro,native_blob,put,readback=r.sink.required_get,receiver_inventory=copies)
        def roots_only():
            # The export roots alone (each read and checked against its CID and the sealed inventory).
            from mesh.runtime.fleet_native_registry import class_template_roots, roots
            return {entry['cid']: raw for entry,_value,raw in
                    list(roots(r.ro,native_blob)) + list(class_template_roots(r.ro,native_blob))}
        objects.update(stage_reuse.stage_or_reuse(
            enabled=stage_reuse.sealed(r.ro), marker_path=r.config.state_dir/stage_reuse.MARKER,
            key={'run_object_cid': ids.cid(r.plan.run_object_env).hex(),
                 'native_exports_cid': r.ro['native_exports_cid'].hex(),
                 'trunk_copies_cid': None if copies is None else ids.cid(copies).hex()},
            directories=(r.sink.directory, r.config.run_dir/'native-exports'),
            stage=stage_all, put=r.sink.put, roots=roots_only, log=log.info))
        r.native_trunk_copy_inventory = copies
    asn = r.config.run_dir / 'admission-asn.cbor'
    if asn.exists():
        from mesh.identity.asn_source import source_cid
        record = S.ADMISSION_POLICY.decode(objects[r.ro['rate_limits']])
        cid, raw = source_cid(record['asn_source']), asn.read_bytes()
        if ids.cid(raw) != cid:
            raise DynError(D.REFUSED_DIGEST, 'ASN source differs from sealed admission policy')
        objects[cid] = raw
        r.sink.put(cid, raw)
    from ops.fleet.artifacts.native_qualification import load_qualification_dir
    qual = load_qualification_dir(r.config.run_dir, r.ro)
    if qual is not None:
        _, qblobs = qual
        for cid, (_rec, raw) in qblobs.items():
            objects[cid] = raw
            r.sink.put(cid, raw)
    if 'canon_corpus' in r.ro:
        cm = r.config.run_dir / 'canon-manifest.cbor'
        if cm.is_file():
            raw_cm = cm.read_bytes()
            if ids.cid(raw_cm) != r.ro['canon_corpus']['manifest_cid']:
                raise DynError(D.REFUSED_DIGEST, 'canon-manifest.cbor differs from RunObject')
            objects[r.ro['canon_corpus']['manifest_cid']] = raw_cm
            r.sink.put(r.ro['canon_corpus']['manifest_cid'], raw_cm)
    table = r.config.run_dir / "corpus-member-table.cbor"
    return objects, table.read_bytes() if table.exists() else None


class RelayReadKeeper:
    """The runtime's live adoption and lock, with no second head authority."""
    def __init__(self, runtime):
        self.runtime = runtime
        self._lock = runtime._head_lock

    @property
    def acceptor(self):
        return self.runtime.acceptor

    @property
    def trust(self):
        return self.runtime.head_trust

    def current(self):
        return self.runtime.current_head()

    def verify_relay_read(self, *args, **kwargs):
        return self.runtime.verify_relay_read(*args, **kwargs)


@dataclass(frozen=True)
class PlannerInputs:
    verify_recovery: Callable
    reservation_for: Callable
    verify_policy: Callable
    verify_safe_point: Callable | None = None


@dataclass(frozen=True)
class PlacementInputs:
    replicas: object
    single_region: bool
    identity_ok: Callable
    pubkeys: tuple = ()


@dataclass(frozen=True)
class OpeningInputs:
    # Must come from the authenticated genesis/assignment producer. Never infer
    # an opening origin on restart or sealed blocks from an untrusted local file.
    opened_unix_ms: int
    sealed_blocks: tuple[int, ...]
    ready_origin_ms: int | None = None
    replacement_for: Callable | None = None


@dataclass(frozen=True)
class FaaInputs:
    indexer_seed: bytes
    router_seed: bytes
    blobs: object
    checks: object
    canonical_source: object | None = None
    state_metadata: Callable | None = None
    verify_state: Callable | None = None


@dataclass(frozen=True)
class RolloutInputs:
    """Local request, never policy authority. All effects use committed v2 policy.

    cancel_agent must reach the actual native consumer and acknowledge the exact
    order. Missing native IPC cannot be replaced by an OK callback in production.
    Short health windows and these unsealed time bounds remain CPU/sim only.
    """
    rollout_id: str
    digest_n: bytes
    digest_next: bytes
    learners: tuple[str, ...]
    owners: tuple[str, ...]
    cancel_agent: Callable
    order_ttl_ms: int
    sim_window_ms: int | None = None
    capacity_participants: tuple[str, ...] = ()


@dataclass(frozen=True)
class VerificationInputs:
    """Independent local verifier dependencies; never an alternate G writer.

    These are the existing VerifierService ports. Missing accepted selection,
    source imports and native codecs remain unavailable, even with a live lease.
    """
    selection_secret: bytes
    verify_packet: Callable
    verify_grants: Callable


class ElectedVerificationGrants:
    """Reach the existing G port only while both composition elections are live.

    G still MUST authenticate/classify imported work and compare current fences
    in its own CAS. Holding these local locks cannot substitute for those guards.
    """
    def __init__(self, composition):
        self.composition = composition

    def _call(self, method, *args, deadline):
        from mesh.runtime.fleet_verify import _deadline
        _deadline(deadline)
        c = self.composition
        verifier, data = c.verifier_service, c.data_service
        if not c._running or verifier is None or data is None:
            raise DynError(D.RETRY_UNAVAILABLE, 'elected verifier/G source unavailable')
        # Fixed order, no additional election/lease or training-grant fallback.
        # Bounded acquisition retains the original LT deadline.
        acquired = []
        try:
            for service in (verifier, data):
                while not service._lock.acquire(blocking=False):
                    _deadline(deadline)
                    if not c._running or service._stop.is_set():
                        raise DynError(D.RETRY_NOT_LEADER)
                    time.sleep(min(.02, max(0, deadline-time.monotonic())))
                acquired.append(service._lock)
                _deadline(deadline)
                if service._stop.is_set() or service.authority is None or service.lead is None or service.lead.lost:
                    raise DynError(D.RETRY_NOT_LEADER)
            c.runtime._assert_relay()
            return getattr(data.authority, method)(*args, deadline=deadline)
        finally:
            for lock in reversed(acquired):
                lock.release()

    def issue_verification(self, request, *, deadline):
        return self._call('issue_verification', request, deadline=deadline)

    def complete_verification(self, work, result, *, deadline):
        return self._call('complete_verification', work, result, deadline=deadline)


@dataclass(frozen=True)
class ServiceInputs:
    data_throughput: Callable | None = None
    planner: PlannerInputs | None = None
    placement: PlacementInputs | None = None
    opening: OpeningInputs | None = None
    faa: FaaInputs | None = None
    rollout: RolloutInputs | None = None
    verification: VerificationInputs | None = None


class RolloutAuthority:
    """Adapter for the existing ElectedService, with no additional lease owner."""
    def __init__(self, composition):
        from mesh.control.services.rollout import MountedRolloutController, CommittedRolloutFleet
        c, r, p = composition, composition.runtime, composition.inputs.rollout
        self.composition = composition
        service = c.rollout_service
        self.controller = MountedRolloutController(election=service.election, leadership=service.lead,
            run_object=r.ro, rollout_id=p.rollout_id, digest_n=p.digest_n, digest_next=p.digest_next,
            learners=p.learners, owners=p.owners, order_factory=c.upgrade_order,
            order_sink=c.queue_upgrade, fleet=CommittedRolloutFleet(SimpleNamespace(cut=c.rollout_cut),
                tuple(dict.fromkeys((*p.learners, *p.owners, *p.capacity_participants))), clock_ms=r.clock), clock_ms=r.clock,
            cancel_agent=c.cancel_upgrade, sim_window_ms=p.sim_window_ms)

    def reconcile(self):
        refusal = self.composition._rollout_refusal
        if (refusal is not None and refusal[0] == self.controller.state['active']
                and self.controller.state['phase'] not in ('cancel_pending', 'aborting', 'aborted')):
            # Retry cancellation before step can queue a refused active order.
            return [self.controller.abort()]
        result = self.controller.step()
        refusal = self.composition._rollout_refusal
        if (refusal is not None and refusal[0] == self.controller.state['active']
                and self.controller.state['phase'] not in ('cancel_pending', 'aborting', 'aborted')):
            # A definite delivery refusal cannot become permission by retrying
            # until TTL. Persist cancellation before native IPC/rollback.
            return [self.controller.abort()]
        return [result]


class RolloutService(ElectedService):
    def __init__(self, composition, election):
        self.composition = composition
        super().__init__(election, composition.runtime.ro,
            lambda guard: RolloutAuthority(composition), candidate_check=composition.runtime._assert_relay)

    def tick(self):
        try:
            return super().tick()
        finally:
            self.composition._publish_contexts(clear=not self.composition._running)


class ServiceLifecycle:
    """Record before starting: partially started services also get stopped."""
    def __init__(self):
        self._started = []

    def start(self, services):
        if self._started:
            return
        try:
            for service in services:
                self._started.append(service)
                service.start()
        except BaseException:
            self.stop()
            raise

    def stop(self):
        errors = []
        pending = []
        while self._started:
            service = self._started.pop()
            try:
                service.stop()
            except Exception as exc:
                errors.append(exc)
                pending.append(service)
        self._started = list(reversed(pending))
        if errors:
            raise errors[0]


class ServiceComposition:
    """R0 owns construction, start and reverse stop of every mounted service.

    Order: validated plan/corpus -> genesis -> caches -> projections/core
    elections -> data, observer, planner, placement, FAA. Opening borrows the
    existing transient supervisor guard. Stop services before core/caches/store.
    F and FAA transport remain explicit owner requests, never alias RPCs.
    """
    context_fields = ("data_service", "data_services", "supervisor_service", "planner_service",
                      "placement_service", "opening_service", "faa_services",
                      "faa_outcome_readers", "faa_version_reader", "committed_reads", "liveness_aggregator",
                      "rollout_service", "rollout", "verifier_service", "verification_grants")

    def __init__(self, runtime, inputs=None):
        self.runtime = runtime
        self.inputs = inputs or ServiceInputs()
        self.lifecycle = ServiceLifecycle()
        self.manifest = self.data_service = self.planner_service = None
        self.data_services: dict[int, DataService] = {}
        self.cpu_owner_service = None
        self.native_owner_service = None
        self.native_first_verifier = None
        self._corpus_tiles = ()
        self.corpus_sources = ()
        self.corpus_source = None
        self.placement_service = self.opening_service = None
        self.supervisor_service = None
        self.verifier_service = None
        self.verification_grants = ElectedVerificationGrants(self)
        self.faa_services = {}
        self.native_seed_services = {}
        self.faa_outcome_readers = {}
        self.faa_version_reader = None
        self._contexts = []
        self._prepared = self._running = False
        self.opening_outcome = None
        self.committed_reads = None
        self.projection_refusals = {}
        self._age_after = {}
        self.rollout_service = None
        self.rollout_error = None
        self._rollout_delivery = None
        self._rollout_cancelling = None
        self._rollout_refusal = None
        self._rollout_lock = threading.RLock()
        self._clock_lock = threading.Lock()
        from mesh.control import learner_tier as _LT_clk
        _clk_watch = (
            runtime.caches.get("grants")
            if isinstance(runtime.ro, dict)
            and (runtime.ro.get("open_admission") or _LT_clk.is_enabled(runtime.ro))
            else None
        )
        self._clock_reader = ClockReader.from_store(
            runtime.store,
            S.Partition(runtime.binding["run_id"], "grants"),
            runtime.binding,
            watch_cache=_clk_watch,
            ro=runtime.ro,
        )

    def prepare(self):
        if self._prepared:
            return
        r = self.runtime
        data_source = S.data_source_of(r.ro)
        if data_source == S.DATA_SOURCE_CANON_SERVER and r.ro.get("canon_corpus") is not None:
            import os
            from mesh.data.canon_authority_state import CanonManifestStore
            policy = r.ro["canon_corpus"]
            cpath = r.config.run_dir / "canon-manifest.cbor"
            raw = cpath.read_bytes() if cpath.exists() else r.sink.required_get(policy["manifest_cid"])
            if raw is None:
                raise DynError(D.RETRY_UNAVAILABLE, "sealed canon manifest unavailable")
            if ids.cid(raw) != policy["manifest_cid"]:
                raise DynError(D.REFUSED_DIGEST, "canon manifest differs from RunObject")
            self.manifest = CanonManifestStore(
                raw,
                r.plan.control_service_pubkey,
                r.ro,
                require_initial_pin=True,
                canon_root=os.environ.get("MESH_CANON_ROOT") or None,
                cidx_cache_dir=os.environ.get("MESH_CANON_CIDX_DIR") or None,
            )
            genesis_rows(r.ro, self.manifest)
            r.sink.put(self.manifest.cid, raw)
            if (r.config.run_dir / "tiles").exists() and r.ro.get("execution_profile") == "production":
                raise DynError(D.REFUSED_POLICY, "production relay corpus disk staging forbidden")
            from mesh.control import canon_corpus_policy as _CCP
            from mesh.data.grants import ensure_grant_shard_partition
            shard_count = _CCP.grant_shard_count(r.ro)
            multi_shard = shard_count > 1
            native_execution = None
            from mesh.control.open_admission import is_open_admission as _is_open_admit
            if r.ro.get("execution_profile") == "production" and ("native_exports_cid" in r.ro or _is_open_admit(r.ro)):
                from mesh.control.services.native_execution import for_runtime
                native_execution = for_runtime(r, self.owner_policy)
            # Deterministic preferred shard placement across active relays. Every relay gets
            # a distinct preferred shard (whichever relay wins heads defers via _heads_leader_state),
            # spreading shards 1-per-relay without leaving an idle non-heads relay.
            sorted_peers = sorted(r.relays.keys()) if isinstance(getattr(r, "relays", None), dict) else []
            # Sealed dedicated control relay placement (scale_profile.control_relays_dedicated): a voter relay
            # leads no grant shard and has no place in the preferred order. Otherwise nothing changes.
            from mesh.control import scale_profile as _scale_profile
            _control_only = bool(multi_shard and _scale_profile.control_relays_dedicated(r.ro))
            if _control_only:
                sorted_peers = [p for p in sorted_peers if p not in getattr(r, "voters", {})]
            my_idx = sorted_peers.index(r.node.peer_id) if r.node.peer_id in sorted_peers else -1
            if multi_shard and my_idx >= 0:
                preferred_shard = my_idx % shard_count
            else:
                preferred_shard = -1

            def _make_other_shard_check(this_s: int):
                def _check() -> bool:
                    return any(
                        other_s != this_s and svc.lead is not None and not svc.lead.lost
                        for other_s, svc in self.data_services.items()
                    )
                return _check

            from mesh.data.grants import (
                grant_shard_retention_service_name,
                grant_shard_service_name,
            )
            shard_acquire_lock = threading.Lock() if multi_shard else None
            # Sealed relay_tier_policy.grant_shard_balance only (absent: None, and nothing below changes).
            from mesh.control.services import shard_balance as _shard_balance
            _balance_block = _shard_balance.settings(r.ro) if multi_shard else None
            shard_balance = None
            if _balance_block is not None and my_idx >= 0:
                from .shard_balance_wiring import relay_shard_balance
                shard_balance = relay_shard_balance(r, self.data_services, _balance_block,
                    shard_count=shard_count, preferred_shard=preferred_shard)
            from mesh.control import relay_capacity as _relay_capacity
            for s_idx in range(shard_count):
                if _control_only and r.node.peer_id in getattr(r, "voters", {}):
                    break                     # a dedicated control relay: no grant shard, no retention
                svc_name = grant_shard_service_name(s_idx)
                ret_name = grant_shard_retention_service_name(s_idx)
                election = r.service_election(
                    "grants", svc_name, partition="0", allow_non_voter=multi_shard
                )
                if election is None:
                    continue
                if multi_shard:
                    election.startup_delay_s = 0.0 if s_idx == preferred_shard else 3.0
                retention_election = r.service_election(
                    "grants", ret_name, partition="0", allow_non_voter=multi_shard
                )
                if retention_election is not None and multi_shard:
                    retention_election.startup_delay_s = 0.0 if s_idx == preferred_shard else 3.0
                if shard_balance is not None:
                    election.ttl_s = shard_balance.lease_ttl_s
                    if retention_election is not None:
                        retention_election.ttl_s = shard_balance.lease_ttl_s
                b_fn = (
                    (lambda _s=s_idx: ensure_grant_shard_partition(
                        r.store, r.ro, self.manifest, r.binding, shard_id=_s, shard_count=shard_count
                    ))
                    if s_idx > 0
                    else None
                )
                rank_delay = 0.0 if (not multi_shard or s_idx == preferred_shard) else 4.0
                ds = DataService(
                    election,
                    r.ro,
                    self.manifest,
                    throughput=self.throughput,
                    clock=r.clock,
                    candidate_check=r._assert_relay,
                    retention_election=retention_election,
                    supported_run_versions=(r.ro["v"],),
                    native_execution=native_execution,
                    learner_verifier=getattr(r, "learner_verifier", None),
                    shard_rank_delay_s=rank_delay,
                    other_shard_held_fn=_make_other_shard_check(s_idx) if multi_shard else None,
                    bootstrap_fn=b_fn,
                    shard_acquire_lock=shard_acquire_lock,
                    other_shard_defer_s=min(30.0, max(6.0, float(shard_count) * 3.5)) if multi_shard else 6.0,
                    shard_balance=shard_balance,
                    shard_id=s_idx,
                    capacity_poll=_relay_capacity.shard_poll(r.ro) if multi_shard else None,   # sealed relay_capacity; absent: None
                )
                self.data_services[s_idx] = ds
                if s_idx == 0:
                    self.data_service = ds
        elif r.ro.get("corpus_manifest_cid") is not None:
            path = r.config.run_dir / "corpus-manifest.cbor"
            raw = path.read_bytes() if path.exists() else r.sink.required_get(r.ro["corpus_manifest_cid"])
            if raw is None:
                raise DynError(D.RETRY_UNAVAILABLE, "sealed corpus manifest unavailable")
            if ids.cid(raw) != r.ro["corpus_manifest_cid"]:
                raise DynError(D.REFUSED_DIGEST, "corpus manifest differs from RunObject")
            self.manifest = CorpusManifest(raw, r.plan.control_service_pubkey)
            if S.binding_of(self.manifest.body) != S.binding_of(r.binding):
                raise DynError(D.WRONG_RUN, "corpus manifest binding differs")
            # Validate all grant bootstrap constraints before installing any rows.
            genesis_rows(r.ro, self.manifest)
            r.sink.put(self.manifest.cid, raw)
            if r.ro['v'] == 2:
                from mesh.data.tiles import CorpusMemberTable
                table_raw = (r.config.run_dir / 'corpus-member-table.cbor').read_bytes()
                table = CorpusMemberTable(table_raw, r.plan.control_service_pubkey)
                table.bind(self.manifest, r.ro, seq_len=r.ro['model']['sequence_length'])
                streaming = r.ro.get('execution_profile') == 'production'
                if streaming:
                    # Production corpus bytes may never enter either relay disk
                    # store. The CPU/sim artifact path remains explicit below.
                    import os
                    from mesh.data.nas_stream import LiveGrantSource, NasTileClient, private_key
                    upstream = os.environ.get('MESH_DYN_NAS_SOCKET')
                    key_file = os.environ.get('MESH_DYN_NAS_KEY_FILE')
                    if not upstream or not key_file:
                        raise DynError(D.RETRY_UNAVAILABLE, 'NAS relay stream is unbound')
                    if (r.config.run_dir / 'tiles').exists():
                        raise DynError(D.REFUSED_POLICY, 'production relay corpus disk staging forbidden')
                    self.corpus_source = LiveGrantSource(store=r.store, run_object=r.ro,
                        manifest=self.manifest, member_table=table,
                        upstream=NasTileClient(upstream, private_key(key_file), manifest=self.manifest,
                            member_table=table), assert_relay=r._assert_relay)
                tiles = []
                for tile in (() if streaming else self.manifest.body['tiles']):
                    cid = tile['cid']
                    if tile['token_count'] * 4 > S.BULK_BYTES:
                        raise DynError(D.REFUSED_LIMIT, 'corpus tile requires approved blob paging')
                    path = r.config.run_dir / 'tiles' / (cid.hex() + '.bin')
                    if path.is_file():
                        with path.open('rb') as source:
                            value = source.read(S.BULK_BYTES + 1)
                    else:
                        value = r.sink.required_get(cid)
                    if value is None:
                        raise DynError(D.RETRY_UNAVAILABLE, 'sealed corpus tile unavailable')
                    if ids.cid(value) != cid or len(value) != tile['token_count'] * 4:
                        raise DynError(D.REFUSED_DIGEST, 'sealed corpus tile bytes differ')
                    r.sink.put(cid, value)
                    tiles.append(cid)
                self._corpus_tiles = tuple(tiles)
                self._stage_corpus()
                from mesh.data.cpu_corpus import prepare
                self.corpus_sources=prepare(r.ro,self.manifest,r.sink.required_get,r.plan.control_service_pubkey)
            election = r.service_election("grants", "data")
            if election is not None:
                retention_election = r.service_election("grants", "retention")
                cpu_execution = None
                if r.ro['v'] == 2 and 'cpu_execution' in r.ro:
                    from mesh.control.services.cpu_execution import CpuExecution
                    cpu_execution = CpuExecution(r.ro, owner_policy=self.owner_policy, read_blob=r._cpu_source_blob,
                        manifest=self.manifest, member_table=table)
                native_execution = None
                from mesh.control.open_admission import is_open_admission as _is_open_admit
                if r.ro.get('execution_profile') == 'production' and ('native_exports_cid' in r.ro or _is_open_admit(r.ro)):
                    from mesh.control.services.native_execution import for_runtime
                    native_execution = for_runtime(r, self.owner_policy)
                self.data_service = DataService(election, r.ro, self.manifest,
                    throughput=self.throughput, clock=r.clock, candidate_check=r._assert_relay,
                    retention_election=retention_election,
                    supported_run_versions=(r.ro["v"],), cpu_execution=cpu_execution,
                    native_execution=native_execution,
                    learner_verifier=getattr(r, "learner_verifier", None),
                    idle_poll_s=(1 if r.ro.get('cpu_execution', {}).get('v') == 2 else .5)
                    if cpu_execution is not None else None)
                if r.ro.get('cpu_lifecycle', {}).get('v') == 2:
                    r.caches['grants'].on_change = r._wake_grants_consumers
        self.supervisor_service = SupervisorService(r.store, r.services_partition, r.binding, r.ro)
        if self.inputs.verification is not None:
            from mesh.control.services.verifier import VerifierService, verification_policy
            p = self.inputs.verification
            if type(p) is not VerificationInputs or not all(callable(x) for x in (p.verify_packet, p.verify_grants)):
                raise DynError(D.RETRY_UNAVAILABLE, 'independent verifier dependencies unavailable')
            sealed = verification_policy(r.ro)
            if type(p.selection_secret) is not bytes or len(p.selection_secret) != 32 or ids.sha256(p.selection_secret) != sealed['selection_key_digest']:
                raise DynError(D.REFUSED_POLICY, 'verifier selection secret differs from sealed policy')
            election = r.service_election('services', 'verifier')
            if election is not None:
                self.verifier_service = VerifierService(election, r.ro,
                    selection_secret=p.selection_secret, verify_packet=p.verify_packet,
                    verify_grants=p.verify_grants)
                self.verifier_service.candidate_check = r._assert_relay
        if self.inputs.planner is not None:
            election = r.service_election("ownership", "planner")
            if election is not None:
                p = self.inputs.planner
                self.planner_service = PlannerService(election, r.ro,
                    read_blob=r.sink.required_get, verify_recovery=p.verify_recovery,
                    reservation_for=p.reservation_for, verify_policy=p.verify_policy,
                    verify_safe_point=p.verify_safe_point, clock=r.clock,
                    candidate_check=r._assert_relay)
        elif 'cpu_ownership' in r.ro:
            from mesh.control.services.cpu_ownership import CpuOwnership, CpuInitialOwnership
            election = r.service_election('ownership', 'planner')
            if election is not None:
                ownership = CpuOwnership(r.ro, owner_policy=self.owner_policy, read_blob=r._cpu_source_blob)
                self.cpu_owner_service = ElectedService(election, r.ro,
                    lambda guard, election=election, ownership=ownership: CpuInitialOwnership(r.store, election.p, guard, r.ro,
                        ownership=ownership, clock=r.clock, runtime=r), candidate_check=r._assert_relay,
                    idle_replays=True,idle_poll_s=2)
        elif 'native_initialization' in r.ro:
            from mesh.runtime.native_initial_composition import elected
            self.native_owner_service = elected(self)
            if r.ro['native_initialization']['v'] == 3:
                self.native_first_verifier = elected(self, verifier=True)
        if self.inputs.placement is not None:
            from mesh.control.services.placement import elected_service
            election = r.service_election("placement", "placement")
            if election is not None:
                p = self.inputs.placement
                self.placement_service = elected_service(election, r.ro,
                    replicas=p.replicas, single_region=p.single_region,
                    identity_ok=p.identity_ok, pubkeys=p.pubkeys, now_ms=r.clock,
                    read_blob=r.sink.required_get, candidate_check=r._assert_relay)
        elif r.ro.get('native_trunk_model', {}).get('v') in (3, 4, 5):
            from mesh.runtime.native_trunk_seed import NativeTrunkSeed
            election = r.service_election('placement', 'placement')
            if election is not None:
                self.placement_service = ElectedService(election, r.ro,
                    lambda guard: NativeTrunkSeed(r, guard, self.owner_policy), candidate_check=r._assert_relay)
        elif 'cpu_lifecycle' in r.ro:
            from mesh.runtime.cpu_trunk_seed import CpuTrunkSeed
            from mesh.control.services.cpu_ownership import CpuOwnership
            election = r.service_election('placement', 'placement')
            if election is not None:
                ownership = CpuOwnership(r.ro, owner_policy=self.owner_policy, read_blob=r._cpu_source_blob)
                self.placement_service = ElectedService(election, r.ro,
                    lambda guard: CpuTrunkSeed(r, guard, ownership), candidate_check=r._assert_relay,
                    idle_replays=True,idle_poll_s=2)
        if self.inputs.faa is None and 'cpu_lifecycle' in r.ro:
            from mesh.runtime.cpu_faa_seeds import CpuFaaSeeds
            from mesh.control.services.cpu_ownership import CpuOwnership
            from mesh.data.work_proof import ProductiveWorkChecks
            source = CpuFaaSeeds(r,CpuOwnership(r.ro,owner_policy=self.owner_policy,read_blob=r._cpu_source_blob))
            from mesh.runtime.cpu_faa_work import measure_norm
            # The productive profile selects the actual work-ID import and
            # original participant signature. Legacy seed-only profiles have
            # no productive admission capability.
            checks = ProductiveWorkChecks(read_blob=source.blobs.read,
                work_key=(source.trained.work_key if source.trained is not None else
                    lambda request:S.rest('productive-work',request['name'],request['participant_id'],
                        request['incarnation'],request['seq'])),measure_norm=measure_norm,
                signed_work=None if source.trained is None else source.trained.signed_work,clock_ms=r.clock)
            self.inputs = replace(self.inputs,faa=FaaInputs(source.seeds['indexer'],source.seeds['router'],
                source.blobs,checks,source,source.state_metadata,source.verify_state))
        if self.inputs.faa is not None:
            from mesh.runtime.indexer_faa_authority import (
                FaaContracts, FaaOutcomeReader, CommittedFaaVersionReader, elected_faa_service,
            )
            # Only schema's real contracts are accepted. No test schema injection.
            contracts = FaaContracts.from_control(r.ro["v"])
            p = self.inputs.faa
            owner_policy = None
            if r.ro["v"] == 2:
                from mesh.data.work_proof import ProductiveWorkChecks
                if (type(p.checks) is not ProductiveWorkChecks
                        or not all(callable(getattr(p.canonical_source, name, None)) for name in
                            ("admission_keys", "base_key", "pending", "prepare", "verify_state"))
                        or not callable(p.state_metadata) or not callable(p.verify_state)):
                    raise DynError(D.RETRY_UNAVAILABLE, "certified FAA work/canonical/metadata bundle unavailable")
                owner_policy = self.owner_policy
            self.faa_version_reader = CommittedFaaVersionReader(r.store, r.binding["run_id"],
                binding=r.binding, read_blob=p.blobs.read, contracts=contracts,
                run_object=r.ro, owner_policy=owner_policy, state_metadata=p.state_metadata, verify_state=p.verify_state)
            for name in ("indexer", "router"):
                election = r.service_election("services", "faa-" + name)
                if election is not None:
                    service = elected_faa_service(election, r.ro, name=name,
                        seed_state=getattr(p, name + "_seed"), blobs=p.blobs, checks=p.checks,
                        owner_policy=owner_policy, canonical_source=p.canonical_source,
                        idle_poll_s=2 if r.ro.get('cpu_lifecycle',{}).get('v') == 2 else .5)
                    service.candidate_check = (r._faa_authority
                        if r.ro.get('cpu_lifecycle',{}).get('v') == 2 else r._assert_relay)
                    self.faa_services[name] = service
                self.faa_outcome_readers[name] = FaaOutcomeReader(r.store, r.services_partition,
                    name=name, binding=r.binding, read_blob=p.blobs.read, contracts=contracts)
        elif 'native_faa_paging' in r.ro:
            from mesh.runtime.native_faa_reader import NativeCommittedReader
            self.faa_version_reader = NativeCommittedReader(r, self.owner_policy)
            if 'native_faa_seed' in r.ro:
                from mesh.runtime.native_faa_origin import NativeSeedIssuer
                from mesh.control.native_faa_paging import checkpoint_samples
                from mesh.runtime.indexer_faa_authority import FaaContracts, FaaOutcomeReader
                for name in ('indexer', 'router'):
                    if checkpoint_samples(r.ro):
                        self.faa_outcome_readers[name] = FaaOutcomeReader(r.store, r.services_partition,
                            name=name, binding=r.binding, read_blob=r._publication_blob,
                            contracts=FaaContracts.from_control(r.ro['v']))
                    election = r.service_election('services', 'faa-' + name)
                    if election is not None:
                        self.native_seed_services[name] = ElectedService(election, r.ro,
                            lambda guard, name=name: NativeSeedIssuer(self.faa_version_reader, name, guard),
                            candidate_check=r._assert_relay)
        if self.inputs.rollout is not None:
            from mesh.control.services.rollout import RolloutLimits
            p = self.inputs.rollout
            # Validate before creating a lease or starting a worker. Incomplete
            # R2 dependencies must not remove any other feature mount.
            try:
                RolloutLimits.from_run_object(r.ro, sim_window_ms=p.sim_window_ms)
                if (not callable(p.cancel_agent) or type(p.order_ttl_ms) is not int
                        or p.order_ttl_ms <= 0):
                    raise DynError(D.REFUSED_POLICY, "native cancellation and bounded order TTL required")
            except DynError as exc:
                self.rollout_error = exc
            else:
                election = r.service_election("services", "rollout")
                if election is not None:
                    self.rollout_service = RolloutService(self, election)
        self._prepared = True

    def bootstrap_rows(self):
        return {} if self.manifest is None else {"grants/0": genesis_rows(self.runtime.ro, self.manifest)}

    @property
    def owner_policy(self):
        """Authenticate the configured E/F/N policy through its sole verifier.

        Construction is not ownership or candidate authorization. Every effect
        still checks the current policy and its original transaction sources.
        """
        r = self.runtime
        if r.ro['v'] == 1:
            return None
        from mesh.runtime.backbone.dyn_handlers.publication import OwnerPolicy
        def read(name):
            return (r.config.run_dir / name).read_bytes()
        policy = OwnerPolicy.authenticate(r.plan.run_object_env, r.plan.route_spec,
            root_pubkey=read('root.pub'), cluster_genesis_env=read('cluster-genesis.cbor'),
            control_service_cert_env=read('control-service-cert.cbor'), now_ms=r.clock(),
            capability_limits=r.policy_objects[r.ro['capability_limits']], cluster_map=r.plan.cluster_map,
            cluster_geneses=r.policy_objects.get(r.ro.get('cluster_geneses_cid')))
        if policy.raw != S.RUN_OBJECTS.encode(r.ro):
            raise DynError(D.REFUSED_POLICY, 'runtime RunObject differs from authenticated owner policy')
        return policy

    def throughput(self, pid, inc):
        if self.inputs.data_throughput is None:
            raise DynError(D.RETRY_UNAVAILABLE, "authenticated measured throughput producer unavailable")
        return self.inputs.data_throughput(pid, inc)

    @property
    def liveness_aggregator(self):
        service = self.runtime.members_service
        return None if service is None else service.aggregators.get(self.runtime.node.peer_id)

    def members_changed(self):
        self._publish_contexts(clear=not self._running)

    def start(self):
        from mesh.runtime.committed_reads import CommittedReads
        self.committed_reads = CommittedReads(RelayReadKeeper(self.runtime), fetch=self.runtime.sink.required_get)
        _all_data_svcs = (
            list(self.data_services.values())
            if self.data_services
            else ([self.data_service] if self.data_service is not None else [])
        )
        self.lifecycle.start([s for s in (*_all_data_svcs, self.supervisor_service,
            self.verifier_service, self.planner_service, self.cpu_owner_service, self.native_owner_service, self.native_first_verifier, self.placement_service,
            *self.faa_services.values(), *self.native_seed_services.values(), self.rollout_service) if s is not None])
        self._running = True
        self._publish_contexts()

    def stop(self):
        self._running = False
        self.opening_service = None
        try:
            self.lifecycle.stop()
        finally:
            with self._rollout_lock:
                self._rollout_delivery = None
            self._publish_contexts(clear=True)

    def bind_context(self, context):
        prev_disks = {id(d) for d in self._unique_disks()}
        if not any(ctx is context for ctx in self._contexts):
            self._contexts.append(context)
            sink = getattr(self.runtime, "sink", None)
            if sink is not None and hasattr(sink, "_bridged"):
                sink._bridged.clear()
        context.service_composition = self
        new_disks = {id(d) for d in self._unique_disks()}
        if (
            new_disks != prev_disks
            and hasattr(self.runtime, "sink")
            and hasattr(self.runtime.sink, "_bridged")
        ):
            self.runtime.sink._bridged.clear()
        self._stage_corpus()
        self._publish_contexts(clear=not self._running)

    def _stage_corpus(self):
        """Each relay owns and reads back its own authenticated corpus copy.

        These immutable manifest-bound bytes confer no grant, receipt or
        ownership authority. The ordinary DynBlob.Get authentication still
        applies to every participant fetch.
        """
        for cid in self._corpus_tiles:
            self.stage_blob(cid, self.runtime.sink.required_get(cid))

    def is_corpus_tile(self, cid):
        """Dispatcher selector only; a sealed CID alone grants no read access."""
        return self.corpus_source is not None and cid in self.corpus_source.cids

    def read_corpus_tile(self, cid, *, participant_id, incarnation, deadline, cancel=None):
        """Called AFTER ordinary DynBlob.Get authentication, with its identity.

        Dispatcher owner must pass the original verified RpcAuth identity, never
        request-body identity. This API does not register or bypass a handler.
        """
        if not self._running or self.corpus_source is None:
            raise DynError(D.RETRY_UNAVAILABLE, 'NAS corpus stream unavailable')
        def subject():
            entry = self.runtime.authenticator.directory.lookup(participant_id, incarnation)
            if entry is None or not entry.live or entry.fenced:
                raise DynError(D.REFUSED_AUTH, 'corpus participant expired or fenced')
            if time.monotonic() >= deadline or (cancel is not None and cancel.is_set()):
                raise DynError(D.REFUSED_DEADLINE)
        subject()
        raw = self.corpus_source.read(cid, participant_id=participant_id, incarnation=incarnation,
            deadline=deadline, cancel=cancel)
        subject()  # Also cover a members fence before its G projection arrives.
        return raw

    def _unique_disks(self):
        seen = set()
        disks = []
        for context in self._contexts:
            disk = getattr(context, "store", None)
            if disk is not None and id(disk) not in seen:
                seen.add(id(disk))
                disks.append(disk)
        return disks

    def stage_blobs_on_put(self, rows):
        """Batch-stage a quorum delivery into DynBlob without blocking head publication.

        Returns True only when every eligible blob was durably bridged to at
        least one bound publication disk (or when no blobs in ``rows`` are
        eligible for DynBlob staging). Returning False keeps ``CIDStore._bridged``
        unset so subsequent deliveries retry staging.
        """
        eligible = []
        for cid, raw in rows:
            if len(raw) > S.BULK_BYTES:
                continue
            if self.is_corpus_tile(cid):
                log.warning("DynBlob staging skipped for corpus tile %s", cid.hex())
                continue
            eligible.append((cid, raw))
        if not eligible:
            return True
        disks = self._unique_disks()
        if not disks:
            return False
        all_ok = True
        for disk in disks:
            if hasattr(disk, "dyn_stage_blobs_batch"):
                try:
                    disk.dyn_stage_blobs_batch(self.runtime.binding, "accepted-closure", eligible)
                    continue
                except Exception:
                    log.warning("DynBlob batch staging fallback for %d blobs", len(eligible), exc_info=True)
            for cid, raw in eligible:
                if not self.stage_blob_on_put(cid, raw):
                    all_ok = False
        return all_ok

    _supports_hold_lock_acquired = True

    def gc_accepted_closure(
        self,
        evict_cids=None,
        *,
        keep_cids=None,
        min_age_s: float = 0.0,
        hold_lock_acquired: bool = False,
    ) -> bool:
        """Evict superseded accepted-closure blobs (previous - keep) and aged committed staging rows.

        Returns True if any relay disk skipped eviction due to an active offloader hold lock.
        """
        evict = set(evict_cids or ())
        keep = set(keep_cids or ())
        skipped_hold = False
        for disk in self._unique_disks():
            if evict and hasattr(disk, "dyn_gc_accepted_closure"):
                try:
                    res = disk.dyn_gc_accepted_closure(
                        self.runtime.binding,
                        evict_cids=evict,
                        keep_cids=keep,
                        min_age_s=min_age_s,
                        hold_lock_acquired=hold_lock_acquired,
                    )
                    if isinstance(res, dict) and res.get("skipped_offload_hold"):
                        skipped_hold = True
                except Exception:
                    log.warning("DynBlob accepted-closure GC failed", exc_info=True)
            if hasattr(disk, "dyn_prune_committed_staging"):
                try:
                    disk.dyn_prune_committed_staging(self.runtime.binding)
                except Exception:
                    log.warning("DynBlob committed staging prune failed", exc_info=True)
            if hasattr(disk, "checkpoint_wals"):
                try:
                    disk.checkpoint_wals()
                except Exception:
                    log.warning("BackboneStore WAL checkpoint failed", exc_info=True)
        return skipped_hold

    def stage_blob_on_put(self, cid, raw):
        """Keep the optional DynBlob bridge from blocking head publication.

        Returns False when no publication disk is bound yet or staging raises,
        so ``CIDStore`` does not mark ``cid`` as bridged before a disk has it.
        """
        # Stage 1 snapshots may be 4 MiB; DynBlob.Get remains capped at 1 MiB.
        if len(raw) > S.BULK_BYTES:
            return True
        if not self._unique_disks():
            return False
        try:
            self.stage_blob(cid, raw)
            return True
        except Exception:
            log.warning("DynBlob staging unavailable for closure %s", cid.hex(), exc_info=True)
            return False

    def stage_blob(self, cid, raw):
        """Existing authenticated DynBlob.Get backend, including readback."""
        if self.is_corpus_tile(cid):
            raise DynError(D.REFUSED_POLICY, 'production corpus disk caching forbidden')
        if ids.cid(raw) != cid:
            raise DynError(D.REFUSED_DIGEST)
        if len(raw) > S.BULK_BYTES:
            raise DynError(D.REFUSED_LIMIT, "closure object requires schema-approved paging")
        for disk in self._unique_disks():
            # This bridge is an immutable byte cache, not a receipt or
            # an authority result. Re-read the actual binding-scoped
            # durable index and CID-checked bytes on EVERY put. An exact
            # existing object needs no new preparation/fsync transaction.
            # Missing objects still take the full durable staging path;
            # corrupt objects refuse rather than being silently repaired.
            try:
                existing = disk.dyn_read_blob(self.runtime.binding, cid)
            except DynError as exc:
                if exc.status != D.REFUSED_PREDECESSOR:
                    raise
            else:
                if existing != raw:
                    raise DynError(D.REFUSED_DIGEST, "DynBlob closure readback differs")
                continue
            staged = disk.dyn_stage_blob(self.runtime.binding, "accepted-closure", raw)
            if staged != cid or disk.dyn_read_blob(self.runtime.binding, cid) != raw:
                raise DynError(D.REFUSED_DIGEST, "DynBlob closure readback differs")

    def _publish_contexts(self, *, clear=False):
        for context in self._contexts:
            for name in self.context_fields:
                value = getattr(self, name)
                setattr(context, name, ({} if isinstance(value, dict) else None) if clear else value)

    def opening_pending(self, policy):
        """Read-only scheduling; absence never grants a lifecycle permission."""
        if self.inputs.opening is not None:
            return True
        if self.native_owner_service is not None:
            from mesh.runtime.native_initial_composition import opening_work
            return policy['run_status'] in ('OPENING','GENESIS') and opening_work(self.runtime) is not None
        if self.cpu_owner_service is None:
            return False
        r = self.runtime
        if policy['run_status'] == 'GENESIS':
            if r.ro.get('cpu_lifecycle',{}).get('v')==2:
                # The original epoch-one cohort cannot release without READY.
                # Opening a supervisor election on every missing-READY poll
                # only appends acquire/release receipts to each future head.
                # Absence is a scheduling hint only: a real READY, replacement,
                # missing origin or ORIGINAL timeout takes the full old path.
                ownership=S.Partition(r.binding['run_id'],'ownership')
                source_key=r.services_partition.key('opening-source')
                own_key,xfer_key=(ownership.key(k) for k in ('own/0','xfer/0'))
                rows,_=r.store.get_many([source_key,own_key,xfer_key])
                if rows[source_key] is not None and rows[own_key] is not None and rows[xfer_key] is None:
                    source=S.OPENING_SOURCE.decode(rows[source_key].value)
                    from mesh.discovery.records import OWN
                    own=OWN.decode(rows[own_key].value)
                    if S.binding_of(source)!=S.binding_of(r.binding):
                        raise DynError(D.WRONG_RUN,'opening scheduling source belongs to another run')
                    elapsed=r.clock()-source['opened_unix_ms']
                    original=(source['sealed_blocks']==[0] and r.ro['geometry']['B']==1
                        and (own['block'],own['term'],own['state'],own['holder_pid'],own['holder_inc'])==
                            (0,1,'ACTIVE',r.ro['cpu_ownership']['initial_holder'],1))
                    if original and 0<=elapsed<r.ro['timing']['T_ready']:
                        ready,_=r.store.range_prefix(ownership.key('ready/0/'))
                        if not ready:return False
            return True
        if policy['run_status'] != 'OPENING':
            return False
        row, _ = r.store.get(r.services_partition.key('opening-source'))
        if row is None:
            # Do not acquire/release E(supervisor) on every cold boot tick.
            # First E must finish before there is an opening source to write.
            row, _ = r.store.get(S.Partition(r.binding['run_id'],'ownership').key('assignment/0/1'))
            return row is not None
        source = S.OPENING_SOURCE.decode(row.value)
        elapsed = r.clock()-source['opened_unix_ms']
        return elapsed >= r.ro['timing']['T_observe']

    def opening_tick(self, guard):
        cpu = self.cpu_owner_service
        native = self.native_owner_service
        if self.inputs.opening is None and cpu is None and native is None:
            return
        r, p = self.runtime, self.inputs.opening
        opening_compares = ()
        cpu_ownership = None
        native_opening = None
        planner = None if self.planner_service is None else self.planner_service.authority
        if p is None and native is not None:
            from mesh.runtime.native_initial_composition import NativeOpeningSources, opening_work
            work = opening_work(r)
            if work is None:
                return
            native_opening = NativeOpeningSources(self)
            outcome = native_opening.ensure(guard)
            if not outcome.ok:
                raise DynError(outcome.status,outcome.detail)
            if work == 'origin':
                return
            p, opening_compares = native_opening.inputs()
            planner = native.authority
        if p is None and cpu is not None:
            from mesh.control.services.cpu_opening import CpuOpeningSources
            from mesh.control.services.cpu_ownership import CpuOwnership
            planner = cpu.authority
            # E(supervisor) and E(planner) are independent elections. The
            # original committed assignment is a quorum source on every relay;
            # consuming it neither needs nor grants the local planner lease.
            cpu_ownership = CpuOwnership(r.ro, owner_policy=self.owner_policy, read_blob=r._cpu_source_blob)
            sources = CpuOpeningSources(r.store, r.ro, ownership=cpu_ownership, clock=r.clock)
            outcome = sources.ensure(guard)
            if not outcome.ok:
                raise DynError(outcome.status, outcome.detail)
            source = S.OPENING_SOURCE.decode(r.store.get(r.services_partition.key('opening-source'))[0].value)
            opening_compares = sources.guards()
            p = OpeningInputs(source['opened_unix_ms'], tuple(source['sealed_blocks']),
                source['opened_unix_ms'])
        if (planner is None and cpu_ownership is None and native is None) or r.control_seed is None:
            raise DynError(D.RETRY_UNAVAILABLE, "opening requires live planner and certified signer")
        readiness_source = None
        faa_genesis = None
        if cpu_ownership is not None and 'cpu_lifecycle' in r.ro:
            from mesh.runtime.cpu_readiness import CpuReadinessSources
            readiness_source = CpuReadinessSources(r, cpu_ownership)
            faa_genesis = readiness_source.faa_genesis_committed
        elif 'native_faa_paging' in r.ro:
            from mesh.runtime.native_faa_reader import CommittedNativeMetadata
            faa_genesis = CommittedNativeMetadata(r, self.owner_policy).genesis_committed
            if native_opening is not None and (
                    ('native_ready_groups' in r.ro
                     and r.ro.get('native_trunk_model', {}).get('v') in (3, 4, 5))
                    or r.ro.get('trunk_authority') == S.TRUNK_AUTHORITY_LEGACY_HOME):
                from mesh.runtime.native_readiness import NativeReadinessSources
                readiness_source = NativeReadinessSources(native_opening)
        self.opening_service = OpeningService(r.store, r.ro, guard, r.control_seed, r.clock,
            binding=r.binding, planner=planner, opened_unix_ms=p.opened_unix_ms,
            sealed_blocks=p.sealed_blocks, ready_origin_ms=p.ready_origin_ms,
            replacement_for=p.replacement_for,
            cpu_ownership=cpu_ownership, native_opening=native_opening,
            readiness_source=readiness_source,
            faa_genesis_committed=faa_genesis,
            opening_compares=opening_compares)
        self._publish_contexts()
        try:
            self.opening_outcome = self.opening_service.reconcile()
            if not self.opening_outcome.ok:
                raise DynError(self.opening_outcome.status, self.opening_outcome.detail)
        finally:
            self.opening_service = None
            self._publish_contexts()

    def _store_restore_covers_clock(self, current, sample) -> bool:
        """True when a verified store restore statement that names this store gave up the revision at which this
        relay saw ``current`` (a clock above the store's) and the sample at hand was read after it."""
        from mesh.control import store_recovery as _SR
        r = self.runtime
        if _SR.policy(r.ro) is None:
            return False
        try:
            cid = getattr(r.store, "cluster_id", None)
            found = _SR.read_statement(r.store, r.services_partition, r.ro,
                                       etcd_cluster_id=None if cid is None else format(int(cid), "x"))
        except Exception:
            return False
        if found is None:
            return False
        lost = int(found["payload"]["last_lost_revision"])
        covered = int(current["revision"]) <= lost < int(sample["revision"])
        if covered:
            import logging
            logging.getLogger(__name__).warning(
                "STORE_RESTORE_CLOCK_ACCEPTED statement=%s held_clock_seq=%d held_served=%d held_revision=%d "
                "store_clock_seq=%d store_served=%d store_revision=%d", found["id"][:16], current["clock_seq"],
                current["served"], current["revision"], sample["clock_seq"], sample["served"], sample["revision"])
        return covered

    def clock_sample(self):
        reader = self._clock_reader
        for attempt in range(2):
            try:
                sample = reader.source()
            except DynError as exc:
                # S1 control-only relays have no allocating G service. Before
                # their first empty-ledger settlement there is no counters row.
                # Zero retains the original refusal of future package bounds;
                # never synthesize a v2 clock or forget an observed counter.
                with self._clock_lock:
                    if (exc.status == D.REFUSED_PREDECESSOR and self.runtime.ro["v"] == 1
                            and self.manifest is None and reader.current is None):
                        return dict(v=1, clock_seq=0, aggregate_seq=0, served=0, shard=0,
                                    allocation_clock_present=False)
                raise
            with self._clock_lock:
                current = reader.current
                if current is not None and sample["revision"] < current["revision"]:
                    # Another RPC offered a later quorum read while this one
                    # was in flight. Read again under this request's original
                    # store budget. Never substitute the other RPC's sample.
                    if sample["clock_seq"] > current["clock_seq"] or sample["served"] > current["served"]:
                        raise DynError(D.RECORD_REJECTED, "allocation clock regressed at later revision")
                    if sample["clock_seq"] == current["clock_seq"] and sample["served"] != current["served"]:
                        raise DynError(D.PAYLOAD_FORK, "same allocation sequence has different served totals")
                    if attempt == 0:
                        continue
                    raise DynError(D.HEAD_STALE, "committed allocation clock revision overtaken")
                if current is not None and (sample["clock_seq"] < current["clock_seq"] or sample["served"] < current["served"]) \
                        and self._store_restore_covers_clock(current, sample):
                    # Sealed relay_tier_policy.store_recovery: the operator's store restore statement gave up the
                    # store revisions in which this relay saw the higher clock. The restored store's clock is
                    # the committed one; this relay's memory of the lost one is dropped, once (the new sample's
                    # revision is beyond what the statement covers).
                    reader.current = None
                    current = None
                if current is not None and sample["clock_seq"] < current["clock_seq"]:
                    raise DynError(D.HEAD_STALE, "committed allocation clock sequence regressed")
                return reader.offer(sample)

    @property
    def rollout(self):
        service = self.rollout_service
        authority = None if service is None else service.authority
        return None if authority is None else authority.controller

    def rollout_action(self, action):
        """Explicit local operator action under the same serialized controller tick."""
        from mesh.control import txn as T
        if action not in ("abort", "request_owner_wave"):
            raise ValueError("unknown rollout action")
        service = self.rollout_service
        if service is None:
            return T.Outcome(D.RETRY_UNAVAILABLE, detail="rollout dependencies unavailable")
        with service._lock:
            controller = self.rollout
            if service._stop.is_set() or controller is None:
                return T.Outcome(D.RETRY_NOT_LEADER)
            self.runtime._assert_relay()
            return getattr(controller, action)()

    def upgrade_order(self, pid, digest, boundary):
        """Construct once from accepted member identity and the real order predecessor."""
        from mesh.control.controls import ORDER
        r, p = self.runtime, self.inputs.rollout
        cut = self.rollout_cut()
        member = cut.current_participant(pid).value
        if member["status"] != "live":
            raise DynError(D.REFUSED_STATE, "rollout target is not live")
        policy = cut.policy().value
        row, _ = r.store.get(r.services_partition.key("order/" + pid))
        seq = 1 if row is None else ORDER.decode(row.value)["order_seq"] + 1
        cut._check_current()
        return dict(v=2, **S.binding_of(r.binding), order_id=ids.sha256(
            (p.rollout_id + ":" + pid + ":" + str(seq)).encode()).hex()[:32],
            participant_id=pid, incarnation=member["incarnation"], participant_term=member["term"],
            action="upgrade", reason="rollout " + p.rollout_id, order_seq=seq, term=seq,
            expiry_unix_ms=r.clock() + p.order_ttl_ms, upgrade=dict(target_digest=digest,
                boundary_token=boundary, protocol_version_min=policy["protocol_version_min"],
                protocol_version_max=policy["protocol_version_max"]))

    def rollout_cut(self):
        """Select a live rollout member from the current accepted head.

        The relay's process identity is not trainer membership. The selected
        member opens a local read cut only; T45 still compares the actual order
        target's imported incarnation/term under both election guards.
        """
        from mesh.control import heads as H
        from mesh.discovery import records as R
        from mesh.runtime.committed_reads import ReadBudget, require
        from mesh.wire import cbor
        r, reads, p = self.runtime, self.committed_reads, self.inputs.rollout
        budget = ReadBudget(time.monotonic() + r.ro["limits"]["rpc_query_deadline_ms"] / 1000, r._stop)
        budget.check()
        accepted = reads.keeper.current()
        require(type(accepted) is H.Accepted, D.HEAD_STALE, "no usable accepted head")
        fetch = reads.fetch if reads.fetch is not None else reads.keeper.store.get
        raw = reads.cache.get(accepted.head["participant_term_snapshot_cid"], fetch, budget,
            limit=H.V2_SNAPSHOT_BYTES if accepted.run_object["v"] == 2 else H.MAX_SNAPSHOT_BYTES)
        snapshot = cbor.decode(raw)
        S.snapshot_bytes(snapshot)
        participants = set((*p.learners, *p.owners, *p.capacity_participants))
        for row in snapshot:
            term = R.PTERM.decode(row["row"])
            if term["participant_id"] not in participants or term["status"] != "live":
                continue
            try:
                cut = reads._cut(binding=r.binding, participant_id=term["participant_id"],
                    incarnation=term["incarnation"], deadline=budget.deadline, cancel=budget.cancel)
            except DynError as exc:
                if exc.status in (D.REFUSED_AUTH, D.WRONG_INCARNATION, D.REFUSED_STATE):
                    # A fenced member is not a read principal. Continue within
                    # this same head/deadline to another authenticated live one.
                    budget.check()
                    continue
                raise
            require(cut.head_cid == accepted.head_cid, D.HEAD_BELOW_FLOOR,
                "accepted head changed during rollout member selection")
            return cut
        raise DynError(D.REFUSED_STATE, "no live rollout participant in accepted head")

    def queue_upgrade(self, row):
        """Borrow R0's transient supervisor window; never acquire its election here."""
        from mesh.control import txn as T
        from mesh.control.controls import ORDER
        raw = ORDER.encode(row)
        with self._rollout_lock:
            if self._rollout_cancelling is not None:
                return T.Outcome(D.RETRY_UNAVAILABLE, detail="original cancellation pending")
            if self._rollout_delivery is not None:
                previous, result = self._rollout_delivery
                if previous != raw:
                    return T.Outcome(D.REFUSED_STATE, detail="another rollout order is pending")
                if result is not None:
                    self._rollout_delivery = None
                    if not result.ok and result.status not in (
                            D.UNKNOWN_COMMIT, D.RETRY_UNAVAILABLE, D.RETRY_NOT_LEADER):
                        self._rollout_refusal = (raw, result)
                    return result
            self._rollout_delivery = (raw, None)
        return T.Outcome(D.RETRY_UNAVAILABLE, detail="awaiting existing supervisor window")

    def rollout_delivery_pending(self):
        with self._rollout_lock:
            return self._rollout_delivery is not None and self._rollout_delivery[1] is None

    def deliver_rollout(self, supervisor_guard):
        from mesh.control import txn as T
        from mesh.control.controls import ORDER
        from mesh.control.services.rollout import submit_upgrade_order
        service, r = self.rollout_service, self.runtime
        if service is None:
            return
        # Controller ticks also take service -> delivery. Never invert that
        # order, and snapshot lead only while its owner holds the service lock.
        with service._lock, self._rollout_lock:
            if not self.rollout_delivery_pending() or self._rollout_cancelling is not None:
                return
            raw, _ = self._rollout_delivery
            if self._rollout_refusal is not None and self._rollout_refusal[0] == raw:
                return
            lead = service.lead
            if lead is None or lead.lost or service._stop.is_set():
                # Let the original controller observe the refusal. Its durable
                # active bytes survive lease loss and retain their expiry.
                self._rollout_delivery = (raw, T.Outcome(D.RETRY_NOT_LEADER))
                return
            controller = service.authority
            if controller is None or controller.controller.state['active'] != raw:
                self._rollout_delivery = (raw, T.Outcome(D.REFUSED_PREDECESSOR))
                return
            row = ORDER.decode(raw)
            result = submit_upgrade_order(r.store, r.binding, supervisor_guard, lead.guard, row,
                run_object=r.ro, effective_token=row["upgrade"]["boundary_token"], now_ms=r.clock())
            self._rollout_delivery = (raw, result)

    def cancel_upgrade(self, row):
        # Serialize cancellation with any already invoked delivery. The native
        # consumer must acknowledge cancellation even after a lost launch reply.
        from mesh.control import txn as T
        from mesh.control.controls import ORDER
        raw = ORDER.encode(row)
        with self._rollout_lock:
            if self._rollout_cancelling is not None:
                return T.Outcome(D.RETRY_UNAVAILABLE, detail="original cancellation in flight")
            if self._rollout_delivery is not None and self._rollout_delivery[0] != raw:
                return T.Outcome(D.REFUSED_PREDECESSOR, detail="another original order is pending")
            self._rollout_cancelling = raw
        try:
            result = self.inputs.rollout.cancel_agent(row)
            if result.ok:
                with self._rollout_lock:
                    if self._rollout_delivery is not None and self._rollout_delivery[0] == raw:
                        self._rollout_delivery = None
            return result
        finally:
            with self._rollout_lock:
                self._rollout_cancelling = None

    def rollout_provenance(self):
        """Small diagnostic, never a readiness seal or production acceptance."""
        from mesh.control.controls import ORDER
        result = dict(mounted=self.rollout_service is not None, acceptance_pass=False,
            run_object_sha256=ids.sha256(S.RUN_OBJECTS.encode(self.runtime.ro)).hex())
        with self._rollout_lock:
            pending = self._rollout_delivery
            raw = self._rollout_cancelling or (None if pending is None else pending[0])
            if raw is not None:
                row = ORDER.decode(raw)
                result['pending_order'] = dict(sha256=ids.sha256(raw).hex(), cid=ids.cid(raw).hex(),
                    order_id=row['order_id'], expiry_unix_ms=row['expiry_unix_ms'],
                    cancelling=self._rollout_cancelling is not None)
        service = self.rollout_service
        if service is None or not service._lock.acquire(blocking=False):
            result['controller_snapshot'] = 'unavailable'
            return result
        try:
            controller = self.rollout
            if controller is None:
                return result
            raw = controller.state["active"]
            result.update(rollout_id=controller.rollout_id, record_seq=controller.seq,
                phase=controller.state["phase"], record_sha256=ids.sha256(controller.raw).hex(),
                election_key=service.election.svc_suffix,
                election_value_sha256=ids.sha256(controller.lead.guard.value).hex(),
                election_revision=controller.lead.guard.leader_revision,
                clock_floor=controller.state["clock_floor"])
            if raw:
                row = ORDER.decode(raw)
                result["order"] = dict(sha256=ids.sha256(raw).hex(), cid=ids.cid(raw).hex(),
                    order_id=row["order_id"], participant_id=row["participant_id"],
                    order_seq=row["order_seq"], target_sha256=row["upgrade"]["target_digest"].hex(),
                    boundary_token=row["upgrade"]["boundary_token"], expiry_unix_ms=row["expiry_unix_ms"])
            policy, _ = self.runtime.store.get(self.runtime.services_partition.key("policy"))
            if policy is not None:
                result["current_policy"] = dict(sha256=ids.sha256(policy.value).hex(),
                    cid=ids.cid(policy.value).hex(), revision=policy.mod_revision)
            return result
        finally:
            service._lock.release()

    def project_member_ages(self, partition, source_guard):
        """Mount G's existing T-58 importer under the sole source-proj guard.

        A source leader need not also hold E(data). Reading that guard only
        constructs the real library adapter; the effect pins E(source-proj),
        committed ParticipantTerm/source digest and membership admission time.
        """
        if partition.domain != "grants" or self.manifest is None:
            return
        from mesh.control import members as M, txn as T
        from mesh.data.grants import DataAuthority, AGE
        r = self.runtime
        suffix = S.svc_key("data", partition)
        row, _ = r.store.get(partition.key(suffix))
        if row is None:
            return
        guard = T.ElectionGuard(suffix, row.mod_revision, row.value, row.lease)
        authority = DataAuthority(r.store, partition, r.binding, guard, r.ro, self.manifest,
            throughput=self.throughput, clock=r.clock, supported_run_versions=(r.ro["v"],),
            learner_verifier=getattr(r, "learner_verifier", None))
        rows = sorted(r._hint_rows(partition, "pterm/"), key=lambda row: row.key)
        after = self._age_after.get(partition.label, "")
        rows = [row for row in rows if row.key > after] + [row for row in rows if row.key <= after]
        for row in rows[:r.ro['limits']['projection_batch']]:
            self._age_after[partition.label] = row.key
            ident = (partition.label, row.key)
            try:
                term = M.PARTICIPANT_TERM.decode(row.value)
                if term['status'] != 'live' or term['role'] != 'trainer':
                    continue
                pid, inc = term['participant_id'], term['incarnation']
                age, _ = r.store.get(partition.key(S.rest('age-copy', pid, inc)))
                if age is None or AGE.decode(age.value)['source_term'] != term['participant_term']:
                    out = authority.install_member_age(pid, inc, source_guard=source_guard)
                    if not out.ok:
                        raise DynError(out.status, out.detail)
                self.projection_refusals.pop(ident, None)
            except (DynError, T.Refuse) as exc:
                self.projection_refusals[ident] = (exc.status.name, str(exc))

    def election_inventory(self):
        """Exact constructed election keys and their single lifecycle owners."""
        external = {("grants", "data"): "data_service",
                    ("grants", "retention"): "data_service",
                    ("services", "verifier"): "verifier_service",
                    ("ownership", "planner"): "planner_service",
                    ("ownership", "replicas"): "native_first_verifier",
                    ("placement", "placement"): "placement_service",
                    ("services", "rollout"): "rollout_service",
                    ("services", "faa-indexer"): "faa_services[indexer]",
                    ("services", "faa-router"): "faa_services[router]"}
        for name in self.native_seed_services:
            external[('services', 'faa-' + name)] = 'native_seed_services[' + name + ']'
        if self.manifest is None:
            external[("grants", "data")] = "RelayRuntime._loop/EmptyGrants (settlement only)"
        return tuple(dict(partition=e.p.label, key=e.svc_suffix,
            constructor="RelayRuntime.service_election", owner=external.get(key, "RelayRuntime._loop"),
            guard="ElectionGuard(value, mod_revision, lease); T-55 certified initial voter",
            projections=("lineage", "policy", "route", "auth/pterm/fence"),
            context=external.get(key, "relay_runtime"),
            start="after genesis/caches", stop="services in reverse, then core, caches, store")
            for key, e in sorted(self.runtime.elections.items()))

    def diagnostic_state(self):
        services = [self.data_service, self.supervisor_service, self.planner_service,
                    self.cpu_owner_service, self.native_owner_service, self.native_first_verifier, self.verifier_service, self.placement_service,
                    *self.faa_services.values(), *self.native_seed_services.values(), self.rollout_service]
        return dict(running=self._running, readiness=dict(self.readiness()),
            projection_refusals=[dict(partition=partition,key=key,status=status,detail=detail[:512])
                for (partition,key),(status,detail) in sorted(list(self.projection_refusals.items()))[:128]],
            elections=list(self.election_inventory()),
            rollout=self.rollout_provenance(),
            context_visible=bool(self._contexts) and all(
                getattr(ctx, 'data_service', None) is self.data_service
                and getattr(ctx, 'supervisor_service', None) is self.supervisor_service
                for ctx in self._contexts),
            services=[dict(type=type(service).__name__, state=service.state,
                           thread=service._thread.name if service._thread else None,
                           outcome=(getattr(service,'last_outcome',None).status.name
                               if getattr(service,'last_outcome',None) is not None else None),
                           detail=(getattr(service,'last_outcome',None).detail[:512]
                               if getattr(service,'last_outcome',None) is not None else None))
                      for service in services if service is not None])

    def readiness(self):
        # Report dependency availability separately from election leadership.
        return MappingProxyType({
            "data": "mounted" if self.data_service else "sealed corpus or voter authority unavailable",
            "data-throughput": "mounted" if self.inputs.data_throughput else "capability producer unavailable",
            "supervisor": "observing" if self._running else "stopped",
            "planner": "mounted" if self.planner_service else "recovery/reservation/capability producers unavailable",
            "cpu-initial-ownership": "mounted" if self.cpu_owner_service else "separate signed CPU ownership policy unavailable",
            "placement": "mounted" if self.placement_service else "replica/identity producers unavailable",
            "opening": ("reconciling under supervisor guard" if self.opening_service else
                "last reconcile: " + self.opening_outcome.status.name if self.opening_outcome is not None else
                "authenticated genesis/assignment producer unavailable"),
            "trunk": "owner authority/bytes/route mount unavailable",
            "faa": "mounted; transport pending" if self.faa_services else "FAA schemas/work/durability/routes unavailable",
            "reads": "mounted" if self.committed_reads and self._running else "stopped",
            "verification": ("elected consumer; accepted selection/result/accounting sources unavailable"
                if self.verifier_service else "verifier/accepted selection/result/accounting sources unavailable"),
            "rollout": ("mounted; CPU/sim policy only" if self.rollout_service else
                str(self.rollout_error) if self.rollout_error else "rollout plan/native cancellation unavailable"),
            "sidecar": "running" if getattr(self.runtime, "sidecar", None) else "certified relay child unavailable",
        })
