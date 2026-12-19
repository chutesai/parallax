"""Tests for signed reserved (non-founding) participants in RunObject, NativeInitialization, and Members."""
from __future__ import annotations

import pytest

from mesh.control import members as M, schema as S
from mesh.control.services.native_initial_ownership import NativeInitialization
from mesh.runtime import fleet_native_producer
from mesh.runtime.backbone.dyn_handlers.publication import OwnerPolicy
from mesh.wire import cbor, envelope, ids
from mesh.wire.status import DynError, DynStatus as D


def _pid(seed_byte: int) -> str:
    return ids.participant_id(bytes([seed_byte]) * 32)


def _minimal_v2_run(*, owners: list[dict], reserved: list[dict] | None = None,
                    layout: str = S.NATIVE_OWNER_LAYOUT_V2, inv_cid: bytes | None = None) -> dict:
    from ops.fleet.artifacts import layout as _layout, v2 as _v2
    from mesh.control.native_state_policy import GROUP_PAGES, PAGE_BYTES

    max_state = 4 << 30
    pages = (max_state + PAGE_BYTES - 1) // PAGE_BYTES
    objects = pages + (pages + GROUP_PAGES - 1) // GROUP_PAGES
    dummy_cid = ids.cid(b'reserved-test-placeholder')
    dummy_dig = ids.sha256(b'reserved-test-placeholder')
    actual_inv = dummy_cid if inv_cid is None else inv_cid
    init = dict(
        v=1,
        mode='signed-owner-inventory-v1',
        inventory_cid=actual_inv,
        owners=list(owners),
    )
    if reserved is not None:
        init['reserved'] = list(reserved)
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
            shape_id='fine3_p2_e8_k2_f1024',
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
        native_owner_layout=layout,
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
        **_v2._policies(),
    )


def test_schema_accepts_reserved_participants_and_keeps_active_owner_blocks_unchanged():
    p0, p1 = _pid(1), _pid(2)
    r0, r1 = _pid(3), _pid(4)
    owners = [
        dict(block=0, participant_id=p0, incarnation=1),
        dict(block=1, participant_id=p1, incarnation=1),
    ]
    reserved = cbor.sorted_iarray(
        [
            dict(participant_id=r0, incarnation=1, capacity_class='m5max-128'),
            dict(participant_id=r1, incarnation=1, capacity_class='spark-gb10-128'),
        ],
        ('participant_id',),
    )
    run = _minimal_v2_run(owners=owners, reserved=reserved)
    S.RUN_OBJECTS.validate(run)
    # Reserved participants hold NO founding blocks.
    assert S.active_owner_blocks(run) == (0, 1)
    assert len(S.native_reserved_participants(run)) == 2
    assert S.is_native_reserved(run, r0, 1) is True
    assert S.is_native_reserved(run, r1, 1) is True
    assert S.is_native_reserved(run, p0, 1) is False
    assert S.is_native_reserved(run, _pid(99), 1) is False
    assert S.native_composer_world_size(run) == 4
    c_r0 = S.native_reserved_composer_id(run, r0)
    c_r1 = S.native_reserved_composer_id(run, r1)
    assert {c_r0, c_r1} == {2, 3}
    assert S.native_reserved_composer_id(run, p0) is None


def test_schema_rejects_overlapping_or_malformed_reserved_participants():
    p0, p1, r0 = _pid(1), _pid(2), _pid(3)
    owners = [
        dict(block=0, participant_id=p0, incarnation=1),
        dict(block=1, participant_id=p1, incarnation=1),
    ]
    # Overlapping participant_id with founding owner must fail.
    bad_overlap = _minimal_v2_run(
        owners=owners,
        reserved=[dict(participant_id=p0, incarnation=1, capacity_class='spark-gb10-128')],
    )
    with pytest.raises(DynError):
        S.RUN_OBJECTS.validate(bad_overlap)

    # Unknown capacity class must fail.
    bad_class = _minimal_v2_run(
        owners=owners,
        reserved=[dict(participant_id=r0, incarnation=1, capacity_class='unknown-gpu')],
    )
    with pytest.raises(DynError):
        S.RUN_OBJECTS.validate(bad_class)

    # Reserved is rejected on legacy 128-owner layout.
    bad_legacy = _minimal_v2_run(
        owners=owners,
        reserved=[dict(participant_id=r0, incarnation=1, capacity_class='m5max-128')],
        layout=S.NATIVE_OWNER_LAYOUT_LEGACY,
    )
    with pytest.raises(DynError):
        S.RUN_OBJECTS.validate(bad_legacy)


def test_native_initialization_owners_accepts_exact_owners_plus_reserved_and_rejects_mismatch():
    p0, p1, r0 = _pid(10), _pid(11), _pid(12)
    owners = [
        dict(block=0, participant_id=p0, incarnation=1),
        dict(block=1, participant_id=p1, incarnation=1),
    ]
    reserved = [dict(participant_id=r0, incarnation=1, capacity_class='m5max-128')]
    stub_run = _minimal_v2_run(owners=owners, reserved=reserved)

    exports = [
        dict(participant_id=p0, incarnation=1, capacity_class='spark-gb10-128', cid=ids.cid(b'exp-p0')),
        dict(participant_id=p1, incarnation=1, capacity_class='spark-gb10-128', cid=ids.cid(b'exp-p1')),
        dict(participant_id=r0, incarnation=1, capacity_class='m5max-128', cid=ids.cid(b'exp-r0')),
    ]
    inv_raw = fleet_native_producer.registry(stub_run, exports)
    inv_cid = ids.cid(inv_raw)
    cover = cbor.sorted_iarray(
        [dict(domain=d, partition='0', ranges=[0]) for d in S.DOMAINS],
        ('domain', 'partition'),
    )
    cover_digest = ids.sha256(cbor.encode(cover))
    routes = cbor.sorted_iarray(
        [
            dict(
                v=1,
                route_generation=1,
                domain=d,
                partition='0',
                ranges=[0],
                complete_cover_digest=cover_digest,
                enabled=True,
                term=1,
            )
            for d in S.DOMAINS
        ],
        ('domain', 'partition'),
    )
    routes_raw = cbor.encode(routes)
    routes_cid, routes_digest = S.route_map_commitments(routes)
    run = _minimal_v2_run(owners=owners, reserved=reserved, inv_cid=inv_cid)
    run['route_map_cid'] = routes_cid
    run['route_map_digest'] = routes_digest

    def _make_policy(r):
        p = object.__new__(OwnerPolicy)
        object.__setattr__(p, 'raw', S.RUN_OBJECTS.encode(r))
        object.__setattr__(p, 'signed', b'signed-run-object')
        return p

    blobs = {inv_cid: inv_raw, routes_cid: routes_raw}
    ni = NativeInitialization(run, owner_policy=_make_policy(run), fetch=blobs.__getitem__)
    # Only founding owners appear in ni.owners — OpeningService/T_ready ignore reserved.
    assert set(ni.owners) == {0, 1}
    assert ni.owners[0]['participant_id'] == p0
    assert ni.owners[1]['participant_id'] == p1

    # Wrong capacity class in inventory for reserved participant must fail closed.
    bad_exports = [
        dict(participant_id=p0, incarnation=1, capacity_class='spark-gb10-128', cid=ids.cid(b'exp-p0')),
        dict(participant_id=p1, incarnation=1, capacity_class='spark-gb10-128', cid=ids.cid(b'exp-p1')),
        dict(participant_id=r0, incarnation=1, capacity_class='spark-gb10-128', cid=ids.cid(b'exp-r0-wrong')),
    ]
    bad_inv_raw = fleet_native_producer.registry(stub_run, bad_exports)
    bad_inv_cid = ids.cid(bad_inv_raw)
    bad_run = _minimal_v2_run(owners=owners, reserved=reserved, inv_cid=bad_inv_cid)
    bad_run['route_map_cid'] = routes_cid
    bad_run['route_map_digest'] = routes_digest
    bad_blobs = {bad_inv_cid: bad_inv_raw, routes_cid: routes_raw}
    with pytest.raises(DynError) as exc_info:
        NativeInitialization(bad_run, owner_policy=_make_policy(bad_run), fetch=bad_blobs.__getitem__)
    assert exc_info.value.status == D.REFUSED_BINDING

    # Undeclared extra export not in owners or reserved must still be refused.
    extra_exports = exports + [
        dict(participant_id=_pid(99), incarnation=1, capacity_class='m5max-128', cid=ids.cid(b'exp-stray')),
    ]
    extra_inv_raw = fleet_native_producer.registry(stub_run, extra_exports)
    extra_inv_cid = ids.cid(extra_inv_raw)
    extra_run = _minimal_v2_run(owners=owners, reserved=reserved, inv_cid=extra_inv_cid)
    extra_run['route_map_cid'] = routes_cid
    extra_run['route_map_digest'] = routes_digest
    extra_blobs = {extra_inv_cid: extra_inv_raw, routes_cid: routes_raw}
    with pytest.raises(DynError) as exc_info2:
        NativeInitialization(extra_run, owner_policy=_make_policy(extra_run), fetch=extra_blobs.__getitem__)
    assert exc_info2.value.status == D.RETRY_UNAVAILABLE


def test_members_allocate_composer_base_is_deterministic_for_reserved_across_incarnations():
    p0, p1, r0, r1 = _pid(20), _pid(21), _pid(22), _pid(23)
    reserved = cbor.sorted_iarray(
        [
            dict(participant_id=r0, incarnation=1, capacity_class='m5max-128'),
            dict(participant_id=r1, incarnation=1, capacity_class='spark-gb10-128'),
        ],
        ('participant_id',),
    )
    policy = dict(
        trunk_authority=S.TRUNK_AUTHORITY_LEGACY_HOME,
        native_initialization=dict(
            owners=[
                dict(block=0, participant_id=p0, incarnation=1),
                dict(block=1, participant_id=p1, incarnation=1),
            ],
            reserved=reserved,
        ),
    )
    cc = {'next_id': 2}
    # Order matches sorted reserved list
    first_r, second_r = reserved[0]['participant_id'], reserved[1]['participant_id']
    base1, next1 = M.Members._allocate_composer_base(policy, cc, first_r, 1, 1)
    assert base1 == 2
    assert next1 == 4
    # Rejoin at inc=2 gets the exact same composer_base!
    base1_inc2, _ = M.Members._allocate_composer_base(policy, {'next_id': next1}, first_r, 2, 1)
    assert base1_inc2 == 2
    base2, next2 = M.Members._allocate_composer_base(policy, {'next_id': next1}, second_r, 1, 1)
    assert base2 == 3
    assert next2 == 4
