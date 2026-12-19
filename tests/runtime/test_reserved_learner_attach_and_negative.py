"""Tests for reserved non-owner learner attach/bootstrap/hydration and negative tests for all 4 genesis-pinned checks."""
from __future__ import annotations

from types import SimpleNamespace
import pytest

from mesh.control import native_capability_policy as ncp, schema as S
from mesh.runtime import (
    fleet_native_artifacts as fna,
    fleet_native_bookkeeping as fnb,
    fleet_native_bootstrap as fnb_boot,
    fleet_native_hydration as fnh,
    fleet_native_spark as fns,
)
from mesh.runtime.fleet_formats.tensors import pack
from mesh.runtime.owner_assignment import BlockAssignment, BlockGeometry
from mesh.wire import cbor, ids
from mesh.wire.status import DynError, DynStatus as D


def _pid(seed_byte: int) -> str:
    return ids.participant_id(bytes([seed_byte]) * 32)


def _sample_run(*, owners, reserved=None, inv_cid=None):
    from ops.fleet.artifacts import layout as _layout, v2 as _v2
    from mesh.control.native_state_policy import GROUP_PAGES, PAGE_BYTES
    from mesh.control.trunk_authority import lambda_profile_policy

    max_state = 4 << 30
    pages = (max_state + PAGE_BYTES - 1) // PAGE_BYTES
    objects = pages + (pages + GROUP_PAGES - 1) // GROUP_PAGES
    dummy_cid = ids.cid(b'latejoin-attach-placeholder')
    dummy_dig = ids.sha256(b'latejoin-attach-placeholder')
    actual_inv = dummy_cid if inv_cid is None else inv_cid
    init = dict(
        v=1,
        mode='signed-owner-inventory-v1',
        inventory_cid=actual_inv,
        owners=list(owners),
    )
    if reserved is not None:
        init['reserved'] = list(reserved)
    lth = lambda_profile_policy(
        run_id='11' * 16,
        relays=['127.0.0.1:50001'],
        profile='eight-bee-successor-v4',
        home_map='0=127.0.0.1:50001',
        home_pubkeys={'100': 'aa' * 32},
        genesis_sha256='bb' * 32,
        expert_lane=True,
        auth_mode='fleet_ed25519',
        install_mode='safe_point_journaled',
        small_fleet_cohort=True,
        p1_partial=True,
    )
    return dict(
        v=2,
        run_genesis_id='00' * 16,
        run_id='11' * 16,
        lineage_id='22' * 16,
        protocol_version_min=1,
        protocol_version_max=1,
        domain_version=1,
        geometry=dict(layers=2, experts=8, B=8, slots=16),
        packages=[dict(digest=bytes(32), valid_from_token=0)],
        corpus_manifest_cid=dummy_cid,
        norm_max=cbor.f64be(100.0),
        admission_policy='token-v1',
        allowed_capacity_classes=cbor.sorted_set(list(S.PRODUCTION_CLASSES)),
        token_issuer_kids=[ids.kid(b'\x01' * 32)],
        rank_count=1,
        weight_mode='equal-node',
        quorum_f_num=1,
        quorum_f_den=2,
        w_min=1,
        max_outstanding_ranges=2,
        young_outstanding_ranges=1,
        probation_windows=1800,
        abandon_budget_ppm=5000,
        lead_fleet_tokens=1_000_000,
        lead_young_tokens=1_000_000,
        lead_young_inc_tokens=1_000_000,
        max_range_tokens=64_000_000,
        max_part_tokens=1_000_000,
        replay_window_keys=256,
        max_parts_per_range=60,
        archive_reserve_keys=8,
        retained_head_window=64,
        route_generation=1,
        route_map_cid=dummy_cid,
        route_map_digest=dummy_dig,
        owner_policy='ss-10',
        capability_policy='class-caps',
        durability_mode='two-copy',
        diversity_mode='operator',
        timing=dict(_layout.STAGE1_TIMING),
        limits=dict(_layout.STAGE1_LIMITS),
        selection={},
        rendezvous_enabled=False,
        failpoints=False,
        genesis_seed=bytes(32),
        execution_profile='production',
        model=dict(
            v=1,
            shape_id='fine3_p2_e8_k2_d128_cpu',
            tokenizer_id='o200k-d1',
            sequence_length=4096,
            adapter_rank=32,
            shape_cid=dummy_cid,
            recipe_cid=dummy_cid,
            optimized_recipe=True,
        ),
        capability_limits=dummy_cid,
        rate_limits=dummy_cid,
        cluster_map_cid=dummy_cid,
        cluster_map_digest=dummy_dig,
        native_owner_layout=S.NATIVE_OWNER_LAYOUT_V2,
        max_nodes=1000,
        state_paging=dict(
            v=4,
            format='native-block-state-v1',
            max_state_bytes=max_state,
            page_bytes=PAGE_BYTES,
            max_pages=objects,
            staging_quota_bytes=2 * (max_state + objects * 4096),
        ),
        native_exports_cid=actual_inv,
        native_initialization=init,
        trunk_authority=S.TRUNK_AUTHORITY_LEGACY_HOME,
        legacy_trunk_home=lth,
        **_v2._policies(),
    )


def _make_assignment(run, owners):
    slots = tuple(
        sorted(((l * 8 + e) % 8, l, e) for l in range(2) for e in range(8))
    )
    geom = BlockGeometry(slots, 1, 2)
    by_b = {o['block']: o for o in owners}
    own_rows = []
    for b in range(8):
        if b in by_b:
            o = by_b[b]
            own_rows.append(dict(
                v=1, block=b, holder_pid=o['participant_id'], holder_inc=o['incarnation'],
                term=1, state='ACTIVE', replicas=[],
            ))
        else:
            own_rows.append(dict(
                v=1, block=b, holder_pid='', holder_inc=0, term=1, state='FROZEN',
                replicas=[], reason='no-capacity',
            ))
    composers = {(o['participant_id'], o['incarnation']): (o['block'],) for o in owners}
    return BlockAssignment.create(
        binding=S.binding_of(run),
        revision=1,
        geometry=geom,
        own_rows=own_rows,
        composers=composers,
    )


def test_negative_check1_subject_row_refuses_undeclared_wrong_class_and_unlisted_incarnation():
    """Check 1 (capability_limits v4 subject_row) refuses undeclared, wrong class, and inc=201."""
    p0, r0, stranger = _pid(1), _pid(2), _pid(99)
    hw = ids.cid(b'hw')
    bench = ids.cid(b'bench')
    spark_row = dict(
        hardware_cid=hw, benchmark_cid=bench, owner_eligible=True,
        measured_tokens_per_s=1000, min_vram_bytes=64 << 30, min_tokens_per_s=100,
        microbatch_tokens=4096, accumulation=1, block_cap_1x=1, block_cap_2x=1,
        grant_token_cap=262144, execution_recipe_id='spark-gb10-flex-v1',
    )
    mac_row = dict(
        hardware_cid=hw, benchmark_cid=bench, owner_eligible=False,
        measured_tokens_per_s=500, min_vram_bytes=64 << 30, min_tokens_per_s=10,
        microbatch_tokens=4096, accumulation=1, block_cap_1x=0, block_cap_2x=0,
        grant_token_cap=262144,
    )
    table = dict(
        v=4,
        execution_profile='production',
        shape_cid=ids.cid(b'shape'),
        classes={'spark-gb10-128': spark_row, 'm5max-128': mac_row},
        subjects=[
            dict(participant_id=p0, incarnation=1, capacity_class='spark-gb10-128', class_row=spark_row),
            dict(participant_id=r0, incarnation=1, capacity_class='m5max-128', class_row=mac_row),
            dict(participant_id=r0, incarnation=200, capacity_class='m5max-128', class_row=mac_row),
        ],
    )
    # Valid reserved lookups pass
    assert ncp.subject_row(table, 'm5max-128', r0, 1) == mac_row
    assert ncp.subject_row(table, 'm5max-128', r0, 200) == mac_row
    # Undeclared stranger refused
    with pytest.raises(DynError) as exc1:
        ncp.subject_row(table, 'm5max-128', stranger, 1)
    assert exc1.value.status == D.REFUSED_CAPACITY
    # Reserved key with wrong class id refused
    with pytest.raises(DynError) as exc2:
        ncp.subject_row(table, 'spark-gb10-128', r0, 1)
    assert exc2.value.status == D.REFUSED_CAPACITY
    # Reserved key with unlisted incarnation (201) refused
    with pytest.raises(DynError) as exc3:
        ncp.subject_row(table, 'm5max-128', r0, 201)
    assert exc3.value.status == D.REFUSED_CAPACITY


def test_mlx_learner_bookkeeping_accepts_non_owner_session_and_rejects_tampering():
    """MLXLearnerBookkeeping validates non-owner warm refs and live RNG readback."""
    p0, p1, r0 = _pid(10), _pid(11), _pid(12)
    owners = [
        dict(block=0, participant_id=p0, incarnation=1),
        dict(block=1, participant_id=p1, incarnation=1),
    ]
    reserved = [dict(participant_id=r0, incarnation=1, capacity_class='m5max-128')]
    run = _sample_run(owners=owners, reserved=reserved)
    pub_lineage = cbor.encode(dict(**S.binding_of(run), block=0, head_digest=bytes(32), term=0, fold_seq=0))
    rng_bytes = b'\x01' * 16
    warm = dict(
        outer_momentum={},
        fold_cadence={},
        restart_book=dict(rng=rng_bytes, owner={}),
        publication_lineage=pub_lineage,
        consumed_sequences=cbor.encode([]),
        evidence_watermarks=cbor.encode([]),
    )
    source = dict(
        v=1,
        kind=fnb.KIND_LEARNER,
        binding=S.binding_of(run),
        initial_digest=ids.sha256(pack(warm)),
    )
    export = SimpleNamespace(authority=b'\x02' * 32, counters=dict(steps=0, productive_tokens=0, input_tokens=0), warm=warm)
    bk = fnb.MLXLearnerBookkeeping(source, run=run, export=export)
    provider = object()
    session = SimpleNamespace(
        owner=None,
        authority=export.authority,
        counters=dict(export.counters),
        read_rng=lambda: rng_bytes,
    )
    bk.bind(session, provider, session_source=lambda: session)
    val, dig = bk(provider, dict(export.counters))
    assert val == warm
    assert dig == ids.sha256(pack(warm))

    # Tampered RNG readback must still fail if bind doesn't match initial digest
    bad_session = SimpleNamespace(
        owner=None,
        authority=export.authority,
        counters=dict(export.counters),
        read_rng=lambda: b'\xff' * 16,
    )
    bk2 = fnb.MLXLearnerBookkeeping(source, run=run, export=export)
    with pytest.raises(DynError) as exc:
        bk2.bind(bad_session, provider, session_source=lambda: bad_session)
    assert exc.value.status == D.REFUSED_DIGEST


def test_spark_reserved_check_owner_assignment_enforces_zero_masters_and_exact_composer():
    """AcceptedSpark.check_owner_assignment verifies reserved composer_id and empty masters."""
    p0, p1, r0, stranger = _pid(30), _pid(31), _pid(32), _pid(33)
    owners = [
        dict(block=0, participant_id=p0, incarnation=1),
        dict(block=1, participant_id=p1, incarnation=1),
    ]
    reserved = [dict(participant_id=r0, incarnation=1, capacity_class='spark-gb10-128')]
    run = _sample_run(owners=owners, reserved=reserved)
    assignment = _make_assignment(run, owners)

    # Valid reserved Spark initializer with composer_id=2 and empty masters
    artifacts = SimpleNamespace(
        run=run,
        value=dict(participant_id=r0, incarnation=1, capacity_class='spark-gb10-128'),
    )
    initializer = dict(
        v=1,
        run=S.binding_of(run),
        composer_id=2,
        runtimes=(
            dict(masters_up={}, masters_dn={}),
            dict(masters_up={}, masters_dn={}),
        ),
    )
    accepted = fns.AcceptedSpark(artifacts, {}, initializer, None, None, {})
    accepted.check_owner_assignment(assignment)

    # Non-empty masters for reserved learner must be refused!
    bad_masters = fns.AcceptedSpark(
        artifacts, {},
        dict(initializer, runtimes=(dict(masters_up={0: b'x'}, masters_dn={}), dict(masters_up={}, masters_dn={}))),
        None, None, {},
    )
    with pytest.raises(DynError) as exc1:
        bad_masters.check_owner_assignment(assignment)
    assert exc1.value.status == D.REFUSED_CAPACITY

    # Undeclared stranger (not in owners or reserved) MUST STILL BE REFUSED!
    stranger_artifacts = SimpleNamespace(
        run=run,
        value=dict(participant_id=stranger, incarnation=1, capacity_class='spark-gb10-128'),
    )
    stranger_acc = fns.AcceptedSpark(stranger_artifacts, {}, initializer, None, None, {})
    with pytest.raises(DynError) as exc2:
        stranger_acc.check_owner_assignment(assignment)
    assert exc2.value.status == D.REFUSED_CAPACITY


def test_bootstrap_reserved_learner_rejects_undeclared_stranger_and_waits_for_training():
    """NativeBootstrap refuses reserved_learner=True for an undeclared participant."""
    p0, p1, r0, stranger = _pid(40), _pid(41), _pid(42), _pid(43)
    owners = [
        dict(block=0, participant_id=p0, incarnation=1),
        dict(block=1, participant_id=p1, incarnation=1),
    ]
    reserved = [dict(participant_id=r0, incarnation=1, capacity_class='m5max-128')]
    run = _sample_run(owners=owners, reserved=reserved)
    assignment = _make_assignment(run, owners)

    class _Cancel:
        def is_set(self):
            return False
        def wait(self, _s):
            return False

    class _FakeClient:
        def __init__(self, obs):
            self.endpoint = SimpleNamespace(cancel=_Cancel())
            self._obs = obs
            self.reports = []
        def request(self, op, body, **_kw):
            if op == 'OpeningObserve':
                return self._obs
            if op == 'NativeReport':
                self.reports.append(body)
                return {'ok': True}
            if op == 'NativeHydrate':
                return {'source_head_cid': ids.cid(b'head'), 'rank_digest': fnh.rank_digest(body)}
            raise AssertionError(f'unexpected op {op}')

    # Undeclared stranger trying reserved_learner=True must be refused immediately!
    stranger_inputs = SimpleNamespace(
        run_object=run,
        participant_id=stranger,
        incarnation=1,
        fence_source=lambda: None,
        clock_source=lambda: 1,
    )
    stranger_fleet = SimpleNamespace(client=_FakeClient(dict(
        run_status='TRAINING', run_object=run, participant_id=stranger, incarnation=1,
        assignment=assignment.to_bytes(),
    )))
    boot_stranger = fnb_boot.NativeBootstrap(
        stranger_fleet, stranger_inputs, ids.cid(b'src'), '/tmp/state.sqlite', reserved_learner=True,
    )
    with pytest.raises(DynError) as exc:
        boot_stranger.attach(lambda: None)
    assert exc.value.status == D.REFUSED_CAPACITY

    # Valid reserved participant attaches cleanly at step 0 during TRAINING!
    r0_inputs = SimpleNamespace(
        run_object=run,
        participant_id=r0,
        incarnation=1,
        fence_source=lambda: None,
        clock_source=lambda: 1,
    )
    fake_client = _FakeClient(dict(
        run_status='TRAINING', run_object=run, participant_id=r0, incarnation=1,
        assignment=assignment.to_bytes(),
    ))
    r0_fleet = SimpleNamespace(client=fake_client)
    boot_r0 = fnb_boot.NativeBootstrap(
        r0_fleet, r0_inputs, ids.cid(b'src'), '/tmp/state.sqlite', reserved_learner=True,
    )
    from mesh.node_supervisor.benchmark import Progress
    fake_backend = SimpleNamespace(
        health=lambda: {'optimizer_steps': 0, 'phase': 'attached', 'tainted': False, 'fault': None},
        progress=lambda: Progress(tokens=0, elapsed_ns=1),
        discard=lambda: None,
    )
    attached = boot_r0.attach(lambda: fake_backend)
    assert attached is fake_backend
    assert boot_r0.snapshot['block'] == -1
    assert boot_r0.snapshot['reserved'] is True
    assert len(fake_client.reports) == 1
    assert fake_client.reports[0]['steps'] == 0


def test_negative_check2_accepted_source_refuses_undeclared_and_wrong_class():
    """Check 2 (native_exports_cid accepted_source) refuses undeclared identity and wrong class."""
    from mesh.runtime import fleet_native_producer, fleet_native_registry as fnr
    from mesh.runtime.fleet_native_publish import NativeExportWriter

    p0, p1, r0, stranger = _pid(50), _pid(51), _pid(52), _pid(53)
    owners = [
        dict(block=0, participant_id=p0, incarnation=1),
        dict(block=1, participant_id=p1, incarnation=1),
    ]
    reserved = [dict(participant_id=r0, incarnation=1, capacity_class='m5max-128')]
    stub_run = _sample_run(owners=owners, reserved=reserved)

    blobs: dict[bytes, bytes] = {}
    def put(raw: bytes) -> bytes:
        c = ids.cid(raw)
        blobs[c] = raw
        return c

    entries = []
    for pid, cls in ((p0, 'spark-gb10-128'), (p1, 'spark-gb10-128'), (r0, 'm5max-128')):
        w = NativeExportWriter(put)
        root_cid = w.finish(
            run=stub_run,
            participant_id=pid,
            incarnation=1,
            capacity_class=cls,
            descriptor=dict(kind='mlx-main-v1' if cls == 'm5max-128' else 'spark-main-v2'),
        )
        entries.append(dict(participant_id=pid, incarnation=1, capacity_class=cls, cid=root_cid))

    inv_raw = fleet_native_producer.registry(stub_run, entries)
    inv_cid = put(inv_raw)
    run = _sample_run(owners=owners, reserved=reserved, inv_cid=inv_cid)

    deps = cbor.sorted_iarray(
        [
            dict(cid=inv_cid, record=fnr.RECORD_INVENTORY),
            *[dict(cid=e['cid'], record=fna.RECORD) for e in entries],
        ],
        ('cid',),
    )
    deps_cid = put(S.dependency_vector_bytes(deps))
    bundle = dict(
        v=1, seq=1,
        snapshot_commitments={k: ids.cid(b's') for k in S.SNAPSHOT_FIELDS},
        snapshot_cid=ids.cid(b'snap'), snapshot_count=1,
        source_vector_cid=ids.cid(b'sv'), dependency_vector_cid=deps_cid,
        coherent_policy_generation=1,
    )
    bundle_cid = put(S.HEAD_BUNDLE.encode(bundle))

    def _make_cut(member_pid, member_inc, member_class):
        class _FakeCut:
            _run = run
            _head = dict(head_bundle_cid=bundle_cid)
            def blob(self, c):
                return blobs[c]
            def current_participant(self, pid):
                assert pid == member_pid
                return SimpleNamespace(value=dict(
                    participant_id=member_pid, incarnation=member_inc,
                    capacity_class=member_class, status='live',
                ))
            def _participant_fences(self):
                return None
            def _check_current(self):
                return None
        return _FakeCut()

    # Valid reserved participant at inc=1 AND inc=2 (rejoin) passes accepted_source as written!
    cid1, _, _ = fna.accepted_source(_make_cut(r0, 1, 'm5max-128'), run_object=run, participant_id=r0, incarnation=1)
    cid2, _, _ = fna.accepted_source(_make_cut(r0, 2, 'm5max-128'), run_object=run, participant_id=r0, incarnation=2)
    assert cid1 == cid2 == entries[2]['cid']

    # Undeclared stranger refused with RETRY_UNAVAILABLE
    with pytest.raises(DynError) as exc1:
        fna.accepted_source(_make_cut(stranger, 1, 'm5max-128'), run_object=run, participant_id=stranger, incarnation=1)
    assert exc1.value.status == D.RETRY_UNAVAILABLE

    # Reserved key with wrong capacity class refused with REFUSED_BINDING
    with pytest.raises(DynError) as exc2:
        fna.accepted_source(_make_cut(r0, 1, 'spark-gb10-128'), run_object=run, participant_id=r0, incarnation=1)
    assert exc2.value.status == D.REFUSED_BINDING


def test_negative_check3_and_check4_refuse_undeclared_in_mlx_attach_and_hydrate(monkeypatch):
    """Checks 3 & 4: real fleet_native_mlx.attach_learner(original=None) and supervisor_hydrate
    refuse undeclared identities, wrong-class reserved keys, and non-legacy_home runs."""
    from mesh.runtime import fleet_native_mlx as fnm
    import mesh.participant.backends.mlx as _mlx_mod
    import mesh.runtime.fleet_native_quantizer as _fnq

    p0, p1, r0, stranger = _pid(60), _pid(61), _pid(62), _pid(63)
    owners = [
        dict(block=0, participant_id=p0, incarnation=1),
        dict(block=1, participant_id=p1, incarnation=1),
    ]
    reserved = [dict(participant_id=r0, incarnation=1, capacity_class='m5max-128')]
    run = _sample_run(owners=owners, reserved=reserved)

    discarded = []
    ensured = []

    class _FakeAttached:
        def __init__(self):
            self._session = SimpleNamespace(owner=None)
        def _ensure_session(self):
            ensured.append(True)
            return self._session
        def discard(self):
            discarded.append(True)

    monkeypatch.setattr(_fnq, 'initialize_mlx', lambda _sync: None)
    monkeypatch.setattr(_mlx_mod, 'attach', lambda **_kw: _FakeAttached())

    def _call_attach(target_run, pid, inc, cap_class):
        inputs = SimpleNamespace(run_object=target_run, participant_id=pid, incarnation=inc)
        stream = SimpleNamespace(documents=None)
        export = SimpleNamespace(recipe={'sync': b'legacy-home-v1'})
        return fnm.attach_learner(
            inputs=inputs,
            stream=stream,
            export=export,
            original=None,
            rates=None,
            bookkeeping=None,
            require_mounts=lambda: None,
            accepted_class=cap_class,
            bootstrap=None,
        )

    # Check 3a: undeclared stranger MUST be refused with REFUSED_CAPACITY and discarded.
    discarded.clear()
    with pytest.raises(DynError) as exc_stranger:
        _call_attach(run, stranger, 1, 'm5max-128')
    assert exc_stranger.value.status == D.REFUSED_CAPACITY
    assert len(discarded) == 1

    # Check 3b: reserved key with WRONG capacity class MUST be refused with REFUSED_CAPACITY and discarded.
    discarded.clear()
    with pytest.raises(DynError) as exc_wrong_class:
        _call_attach(run, r0, 1, 'spark-gb10-128')
    assert exc_wrong_class.value.status == D.REFUSED_CAPACITY
    assert len(discarded) == 1

    # Check 3c: valid reserved key under NON-legacy_home run MUST be refused with REFUSED_CAPACITY.
    non_legacy = dict(run)
    non_legacy.pop('trunk_authority', None)
    non_legacy.pop('legacy_trunk_home', None)
    discarded.clear()
    with pytest.raises(DynError) as exc_non_legacy:
        _call_attach(non_legacy, r0, 1, 'm5max-128')
    assert exc_non_legacy.value.status == D.REFUSED_CAPACITY
    assert len(discarded) == 1

    # Check 3d: valid reserved key + matching class under legacy_home succeeds.
    ensured.clear()
    attached = _call_attach(run, r0, 1, 'm5max-128')
    assert attached is not None and ensured == [True]

    # Check 4: supervisor_hydrate with reserved=True refuses undeclared stranger immediately.
    fake_learner = SimpleNamespace(run_object=run, pid=stranger, inc=1)
    fake_fleet = SimpleNamespace(
        learner=fake_learner,
        journal=SimpleNamespace(same_boot=True),
    )
    body = dict(
        mode='legacy_home',
        source=ids.cid(b'src'),
        block=-1,
        steps=0,
        tokens=0,
        local_resumed=False,
        records={},
        reserved=True,
    )
    import time
    with pytest.raises(DynError) as exc:
        fnh.supervisor_hydrate(fake_fleet, body, deadline=time.monotonic() + 10.0, cancel=SimpleNamespace(is_set=lambda: False))
    assert exc.value.status == D.REFUSED_CAPACITY


def test_trainer_mounts_reserved_learner_vs_undeclared():
    """TrainerMounts accepts a hydrated reserved learner under legacy_home without an owner pipeline,
    while still refusing undeclared identities or unhydrated reserved learners."""
    import time
    from mesh.runtime.fleet_provider import SupervisorFleetProvider

    p0, p1, r0, stranger = _pid(70), _pid(71), _pid(72), _pid(73)
    owners = [
        dict(block=0, participant_id=p0, incarnation=1),
        dict(block=1, participant_id=p1, incarnation=1),
    ]
    reserved = [dict(participant_id=r0, incarnation=1, capacity_class='spark-gb10-128')]
    run = _sample_run(owners=owners, reserved=reserved)
    run['native_faa_seed'] = {'v': 2, 'export_cid': ids.cid(b'faa')}

    def _make_provider(pid: str, inc: int, *, hydrated: bool = True, opening_status: str = 'TRAINING'):
        import threading
        cancel = SimpleNamespace(is_set=lambda: False)
        provider = SupervisorFleetProvider.__new__(SupervisorFleetProvider)
        provider._lock = threading.RLock()
        provider.learner = SimpleNamespace(
            run_object=run,
            pid=pid,
            inc=inc,
            gate=SimpleNamespace(hydration_channel=cancel, learner_hydrated=hydrated),
            _check=lambda: None,
        )
        provider._opening = SimpleNamespace(
            observe=lambda deadline=None, cancel=None: SimpleNamespace(
                run_status=opening_status,
                proof=b'signed-proof' if opening_status == 'TRAINING' else None,
                source_head_cid=ids.cid(b'head'),
            )
        )
        provider.native_owner_pipeline = None
        provider.cpu_owner_pipeline = None
        provider.native_faa_receiver = SimpleNamespace(
            installed_for=lambda _c: False,
            productive_for=lambda _c, deadline=None, opening_head=None: False,
        )
        provider.cpu_faa_pipeline = None
        provider.native_trunk_receiver = None
        provider.native_handoff_pipeline = object()
        provider.cpu_handoff_pipeline = None
        provider.native_departure = SimpleNamespace(node_managed=True)
        provider.cpu_departure = None
        provider.journal = SimpleNamespace(same_boot=True)
        provider.native_artifacts = None
        provider.native_hydration = None
        provider.native_drain_sources = None
        provider.native_owner_readback = None
        provider.native_training_source = None
        provider._closed = False
        provider._closing = False
        return provider, cancel

    # 1. Reserved learner (inc=1, hydrated, TRAINING) MUST be ready with no missing mounts.
    prov_r, cancel_r = _make_provider(r0, 1, hydrated=True, opening_status='TRAINING')
    res_r = prov_r.request('TrainerMounts', {}, deadline=time.monotonic() + 10.0, cancel=cancel_r)
    assert res_r == {'ready': True, 'missing': []}

    # 2. Reserved learner BEFORE hydration MUST still report native-learner-hydration missing.
    prov_unhyd, cancel_u = _make_provider(r0, 1, hydrated=False, opening_status='TRAINING')
    res_u = prov_unhyd.request('TrainerMounts', {}, deadline=time.monotonic() + 10.0, cancel=cancel_u)
    assert res_u['ready'] is False
    assert 'native-learner-hydration' in res_u['missing']

    # 3. Reserved learner BEFORE TRAINING MUST still report opening-ready-source missing.
    prov_open, cancel_o = _make_provider(r0, 1, hydrated=True, opening_status='OPENING')
    res_o = prov_open.request('TrainerMounts', {}, deadline=time.monotonic() + 10.0, cancel=cancel_o)
    assert res_o['ready'] is False
    assert 'opening-ready-source' in res_o['missing']

    # 4. Undeclared stranger MUST still be refused (owner-capture-fold-install + faa-exact-install).
    prov_s, cancel_s = _make_provider(stranger, 1, hydrated=True, opening_status='TRAINING')
    res_s = prov_s.request('TrainerMounts', {}, deadline=time.monotonic() + 10.0, cancel=cancel_s)
    assert res_s['ready'] is False
    assert 'owner-capture-fold-install' in res_s['missing']
    assert 'faa-exact-install' in res_s['missing']


def test_relay_evl_owner_fence_uses_signed_run_owners_not_world_size_with_reserved():
    """With 2 founding owners + 2 reserved learners (world_size=4), the relay EVL owner fence
    must route moe0.expert2 to owner 0 and moe0.expert3 to owner 1, and fence reserved composers 2 and 3."""
    import threading
    from mesh.runtime.backbone.server import BackboneServicer

    p0, p1, r0, r1 = _pid(80), _pid(81), _pid(82), _pid(83)
    owners = [
        dict(block=0, participant_id=p0, incarnation=1),
        dict(block=1, participant_id=p1, incarnation=1),
    ]
    reserved = [
        dict(participant_id=r0, incarnation=1, capacity_class='spark-gb10-128'),
        dict(participant_id=r1, incarnation=1, capacity_class='m5max-128'),
    ]
    run = _sample_run(owners=owners, reserved=reserved)
    run['geometry'] = {'layers': 2, 'experts': 8, 'B': 2, 'slots': 16}
    run_id = run['run_id']

    srv = BackboneServicer.__new__(BackboneServicer)
    srv._runs_lock = threading.Lock()
    srv._runs = {run_id: SimpleNamespace(world_size=4)}
    srv._evl_resolve_assignment = lambda _rid: None
    srv._record = lambda *_a, **_kw: None
    srv.dyn_dispatcher = SimpleNamespace(
        context=SimpleNamespace(relay_runtime=SimpleNamespace(ro=run))
    )

    # Experts 0, 2, 4, 6 belong to block 0 -> owner composer 0 (NOT reserved composer 2!)
    for exp in (0, 2, 4, 6):
        assert srv._evl_key_owner(run_id, f'moe0.expert{exp}') == 0
        assert srv._evl_identity_owner_fence(run_id, 0, f'moe0.expert{exp}') == ''
        assert srv._evl_identity_owner_fence(run_id, 2, f'moe0.expert{exp}') == 'not_key_owner'
    # Experts 1, 3, 5, 7 belong to block 1 -> owner composer 1 (NOT reserved composer 3!)
    for exp in (1, 3, 5, 7):
        assert srv._evl_key_owner(run_id, f'moe0.expert{exp}') == 1
        assert srv._evl_identity_owner_fence(run_id, 1, f'moe0.expert{exp}') == ''
        assert srv._evl_identity_owner_fence(run_id, 3, f'moe0.expert{exp}') == 'not_key_owner'

    # Frozen block (when B > len(owners)) has no owner and fences everyone.
    frozen_run = _sample_run(owners=owners, reserved=reserved)  # B=16, only blocks 0 and 1 active
    srv.dyn_dispatcher = SimpleNamespace(
        context=SimpleNamespace(relay_runtime=SimpleNamespace(ro=frozen_run))
    )
    assert srv._evl_key_owner(run_id, 'moe0.expert2') is None
    assert srv._evl_identity_owner_fence(run_id, 0, 'moe0.expert2') == 'not_key_owner'
    assert srv._evl_identity_owner_fence(run_id, 2, 'moe0.expert2') == 'not_key_owner'



