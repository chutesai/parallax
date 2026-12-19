"""Real 3-voter etcd tests for single-leader batched grants (IssueBatcher + issue_batch + complete_many).

Verifies:
  1. Single-learner issue_many commits consecutive ranges in 1 atomic etcd CAS transaction.
  2. Multi-learner relay IssueBatcher + DataAuthority.issue_batch across 16 concurrent learners
     maintains ONE exact fleet-wide served counter (shard=0), zero duplicates, exact conservation,
     and signed mix fidelity.
  3. v2 RunObject supports scaled lead_fleet_tokens when open_admission is enabled.
"""
from __future__ import annotations

import os
from pathlib import Path
import threading
import time

from nacl.signing import SigningKey
import pytest

from mesh.control import members as M, schema as S
from mesh.control.client import EtcdControlStore, Put
from mesh.control.lease import Election
from mesh.data.canon_authority_state import CanonManifestStore
from mesh.data.canon_schedule import build_stage_manifest
from mesh.data.canon_trust import sign_canon_manifest, sign_mix_weights
from mesh.data.grants import AGE, DataAuthority, age_policy_digest, genesis_rows
from mesh.runtime.backbone.dyn_handlers.g import CompletionBatcher, IssueBatcher
from mesh.wire import envelope, ids
from tests.data.test_canon_dataserve import (
    _bootstrap_etcd_authority,
    _find_etcd_bin,
    _make_v1_canon_run_object,
    _make_val_artifact,
    _write_synthetic_member,
)


def _setup_multi_member_manifest(
    tmp_path: Path,
    *,
    blocks_per_member: int = 32,
    tokens_per_block: int = 8192,
    stage_epochs: int = 1,
):
    canon_root = tmp_path / "canon"
    val_dir = tmp_path / "val"
    cidx_dir = tmp_path / "cidx"
    _write_synthetic_member(canon_root, "fwhq_sel", n_blocks=blocks_per_member * 2, tokens_per_block=tokens_per_block, lane="web", domain="web", seed_offset=1)
    _write_synthetic_member(canon_root, "stackv3_hyg", n_blocks=blocks_per_member, tokens_per_block=tokens_per_block, lane="code", domain="code", seed_offset=2)
    _write_synthetic_member(canon_root, "owm", n_blocks=blocks_per_member, tokens_per_block=tokens_per_block, lane="math", domain="math", seed_offset=3)
    val_c = {"val_mix_s1": _make_val_artifact(val_dir, "val_mix_s1", n_windows=2)}
    ctrl_seed = os.urandom(32)
    ctrl_pub = bytes(SigningKey(ctrl_seed).verify_key)
    binding = {"run_genesis_id": "11" * 16, "run_id": "22" * 16, "lineage_id": "33" * 16}
    stage_tokens = int(stage_epochs) * 4 * blocks_per_member * tokens_per_block
    mix_env = sign_mix_weights(
        {"fwhq_sel": 0.50, "stackv3_hyg": 0.25, "owm": 0.25},
        binding=binding,
        stage="S1",
        stage_tokens=stage_tokens,
        seed=ctrl_seed,
    )
    manifest = build_stage_manifest(
        canon_root,
        stage="S1",
        target_stage_tokens=stage_tokens,
        val_contracts=val_c,
        seal_block_merkle=True,
        merkle_cache_dir=cidx_dir,
        allow_planned_late_reservation=False,
        signed_mix_weights_env=mix_env,
        control_pubkey=ctrl_pub,
        expected_binding=binding,
    )
    signed_env = sign_canon_manifest(manifest, binding=binding, seed=ctrl_seed)
    ro = _make_v1_canon_run_object(
        binding,
        ctrl_pub,
        signed_env,
        manifest,
        urls=["https://127.0.0.1:9601"],
        blocks_per_grant=4,
    )
    ro["lead_fleet_tokens"] = 100_000_000
    ro["lead_young_tokens"] = 100_000_000
    ro["lead_young_inc_tokens"] = 10_000_000
    return canon_root, cidx_dir, ctrl_seed, ctrl_pub, binding, manifest, signed_env, ro


def _bootstrap_single_leader_etcd(
    tmp_path: Path,
    etcd_bin: str,
    ro: dict,
    ctrl_seed: bytes,
    mstore: CanonManifestStore,
    participants: list[tuple[str, int, bytes]],
    *,
    canon_root: Path,
    cidx_cache_dir: Path,
):
    table, _etcd, store, _p, _pm, elect_leader = _bootstrap_etcd_authority(
        tmp_path,
        etcd_bin,
        ro,
        ctrl_seed,
        mstore,
        participants,
        canon_root=canon_root,
        cidx_cache_dir=cidx_cache_dir,
    )
    lead = None
    try:
        (_elec, lead), auth = elect_leader("relay-0")
        auth.throughput = lambda _p, _i: 100_000
        auth.clock = lambda: int(time.time() * 1000) + 3_600_000
        return table, store, auth, lead
    except BaseException:
        if lead is not None:
            try:
                lead.keeper.stop(revoke=True)
            except Exception:
                pass
        table.close()
        raise


def test_issue_many_batches_multiple_ranges_in_one_txn(tmp_path: Path) -> None:
    etcd_bin = _find_etcd_bin()
    if not etcd_bin:
        pytest.skip("etcd binary not found")
    canon_root, cidx_dir, ctrl_seed, ctrl_pub, _binding, _manifest, signed_env, ro = _setup_multi_member_manifest(tmp_path)
    mstore = CanonManifestStore(signed_env, ctrl_pub, ro, canon_root=canon_root, cidx_cache_dir=cidx_dir)
    seed0 = os.urandom(32)
    pub0 = bytes(SigningKey(seed0).verify_key)
    pid0 = ids.participant_id(pub0)

    table, _store, auth, lead = _bootstrap_single_leader_etcd(
        tmp_path, etcd_bin, ro, ctrl_seed, mstore, [(pid0, 1, pub0)],
        canon_root=canon_root, cidx_cache_dir=cidx_dir,
    )
    try:
        tx_before = auth.transactions
        results = auth.issue_many(pid0, 1, [0, 1])
        assert len(results) == 2
        assert all(r.ok for r in results), [r.detail for r in results]
        assert auth.transactions == tx_before + 1, f"expected 1 txn for 2 batched issues, got {auth.transactions - tx_before}"
        assert results[0].range["request_seq"] == 0
        assert results[1].range["request_seq"] == 1
        assert results[1].body["served"] > results[0].body["served"]
        assert results[0].body["shard"] == 0 and results[1].body["shard"] == 0

        all_bodies = auth.completion_bodies(results[0].range) + auth.completion_bodies(results[1].range)
        tx_before_c = auth.transactions
        c_res = auth.complete_many(pid0, 1, all_bodies)
        assert all(r.ok for r in c_res)
        assert auth.transactions == tx_before_c + 1, f"expected 1 txn for {len(all_bodies)} batched completes"

        c = auth.audit()
        assert c["served"] == c["completed"]
        assert c["outstanding"] == 0
    finally:
        lead.keeper.stop(revoke=True)
        table.close()


def test_single_leader_issue_batcher_16learners_exact_once_and_mix(tmp_path: Path) -> None:
    etcd_bin = _find_etcd_bin()
    if not etcd_bin:
        pytest.skip("etcd binary not found")
    canon_root, cidx_dir, ctrl_seed, ctrl_pub, _binding, _manifest, signed_env, ro = _setup_multi_member_manifest(
        tmp_path, blocks_per_member=128, tokens_per_block=8192, stage_epochs=1,
    )
    mstore = CanonManifestStore(signed_env, ctrl_pub, ro, canon_root=canon_root, cidx_cache_dir=cidx_dir)
    participants = []
    for _ in range(16):
        s = os.urandom(32)
        pub = bytes(SigningKey(s).verify_key)
        participants.append((ids.participant_id(pub), 1, pub))

    table, _store, auth, lead = _bootstrap_single_leader_etcd(
        tmp_path, etcd_bin, ro, ctrl_seed, mstore, participants,
        canon_root=canon_root, cidx_cache_dir=cidx_dir,
    )
    ib = IssueBatcher(collect_s=0.005, capacity=256, max_batch=6)
    ib.start()
    try:
        seen_units: list[tuple[str, int, int, int]] = []
        member_tokens: dict[str, int] = {}
        seen_lock = threading.Lock()
        errors: list[str] = []

        tx_start = auth.transactions

        def _learner(pid: str) -> None:
            for seq in range(4):
                dl = time.monotonic() + 30.0
                r = ib.submit(auth, pid, 1, seq, dl)
                if not r.ok:
                    errors.append(f"{pid[:8]} seq={seq} issue failed: {r.status.name}:{r.detail}")
                    return
                assert r.body["shard"] == 0
                iv = r.range["visit_interval"]
                for off, (bidx, toks) in enumerate(zip(iv["block_indices"], iv["part_tokens"])):
                    uk = (iv["member"], int(iv["epoch"]), int(iv["rank_start"]) + off, int(bidx))
                    with seen_lock:
                        seen_units.append(uk)
                        member_tokens[iv["member"]] = member_tokens.get(iv["member"], 0) + int(toks)
                bodies = auth.completion_bodies(r.range)
                cres = auth.complete_many(pid, 1, bodies)
                if not all(c.ok for c in cres):
                    errors.append(f"{pid[:8]} complete_many failed: {[c.status.name for c in cres]}")
                    return

        ths = [threading.Thread(target=_learner, args=(pid,)) for pid, _, _ in participants]
        for th in ths:
            th.start()
        for th in ths:
            th.join()

        assert not errors, f"single-leader batched grant errors: {errors[:5]}"
        # 16 learners * 4 grants * 4 blocks = 256 blocks issued & completed!
        assert len(seen_units) == 256
        # EXACTLY-ONCE fleet-wide: ZERO duplicate (member, epoch, rank, block_idx)!
        assert len(set(seen_units)) == len(seen_units), "duplicate block issued!"

        c = auth.audit()
        assert c["served"] == c["completed"] == 256 * 8192
        assert c["outstanding"] == 0
        assert c["abandoned"] == 0

        # Signed mix weights respected fleet-wide (50% fwhq_sel, 25% stackv3_hyg, 25% owm)
        tot_tok = sum(member_tokens.values())
        assert abs(member_tokens["fwhq_sel"] / tot_tok - 0.50) < 0.08
        assert abs(member_tokens["stackv3_hyg"] / tot_tok - 0.25) < 0.08
        assert abs(member_tokens["owm"] / tot_tok - 0.25) < 0.08

        # Confirm batched Issue + complete_many cut etcd txns well below unbatched minimum
        # (unbatched 64 grants * (1 issue + 4 part completes) = 320 txns minimum before contention)
        total_txns = auth.transactions - tx_start
        assert total_txns < 280, f"expected batched Issue + complete_many to cut CAS txns (<280 vs >=320 unbatched), got {total_txns}"
    finally:
        ib.stop()
        lead.keeper.stop(revoke=True)
        table.close()


def test_v2_run_object_allows_scaled_lead_fleet_tokens() -> None:
    from ops.fleet.artifacts import v2 as v2_art

    # Legacy spec (no open_admission) keeps 1,000,000
    assert v2_art._scaled_lead_tokens({"max_nodes": 1000}) == (1_000_000, 1_000_000, 1_000_000)
    # Open admission spec scales with max_nodes
    lf, ly, lyi = v2_art._scaled_lead_tokens({"open_admission": {"v": 1}, "max_nodes": 1000})
    assert lf > 100_000_000 and ly > 100_000_000 and lyi >= 1_000_000
