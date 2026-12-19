"""Failing-first tests for Item 6 (Review Findings 7 & 8):
  1. Replica verification fails closed (refuses to start when control key or run object absent).
  2. Cooperative hot-window fill fetches each block ONCE from origin fleet-wide across R replicas
     (each replica fills its assigned stripe from origin and fills non-owned stripes from peers
     via ?cache_only=1 without amplifying origin load R times).
  3. Moving window evicts behind the cursor (never permanently stalls at 90% cache budget) and
     remote replicas without etcd advance via authenticated GET /v1/hot-cursors.
  4. Fill is throttled by default (fill_rate_bps > 0).
  5. Origin-mode replica serves from its own local mount with role='origin_replica' and optional
     upstream auth lookup (no direct etcd required).
"""
from __future__ import annotations

import inspect
import os
from pathlib import Path

from nacl.signing import SigningKey
import pytest

from mesh.data import canon_server as cs
from mesh.data.canon_schedule import build_stage_manifest
from mesh.data.canon_trust import sign_block_http_request, sign_canon_manifest, sign_mix_weights
from mesh.wire import envelope, ids
from tests.data.test_canon_dataserve import (
    _make_v1_canon_run_object,
    _make_val_artifact,
    _write_synthetic_member,
)


def _build_fixture(tmp_path: Path, *, n_blocks: int = 24, tokens_per_block: int = 4096):
    canon_root = tmp_path / "canon"
    val_dir = tmp_path / "val"
    cidx_dir = tmp_path / "cidx"
    _write_synthetic_member(canon_root, "m0", n_blocks=n_blocks, tokens_per_block=tokens_per_block, lane="web", domain="web", seed_offset=11)
    val_c = {"val_s1": _make_val_artifact(val_dir, "val_s1", n_windows=2)}
    ctrl_seed = os.urandom(32)
    ctrl_pub = bytes(SigningKey(ctrl_seed).verify_key)
    binding = {"run_genesis_id": "11" * 16, "run_id": "22" * 16, "lineage_id": "33" * 16}
    mix_env = sign_mix_weights({"m0": 1.0}, binding=binding, stage="S1", stage_tokens=n_blocks * tokens_per_block, seed=ctrl_seed)
    manifest = build_stage_manifest(
        canon_root, stage="S1", target_stage_tokens=n_blocks * tokens_per_block,
        val_contracts=val_c, seal_block_merkle=True, merkle_cache_dir=cidx_dir,
        allow_planned_late_reservation=False, signed_mix_weights_env=mix_env,
        control_pubkey=ctrl_pub, expected_binding=binding,
    )
    signed_env = sign_canon_manifest(manifest, binding=binding, seed=ctrl_seed)
    sm_path = tmp_path / "canon-manifest.cbor"
    sm_path.write_bytes(signed_env)
    mp_path = tmp_path / "manifest.json"
    import json
    mp_path.write_text(json.dumps(manifest), encoding="utf-8")
    ro = _make_v1_canon_run_object(binding, ctrl_pub, signed_env, manifest, urls=["http://127.0.0.1:9600"], blocks_per_grant=2)
    run_dir = tmp_path / "run"
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "run-object.cbor").write_bytes(envelope.sign("run-object", ro, ctrl_seed))
    return {
        "canon_root": canon_root,
        "val_dir": val_dir,
        "cidx_dir": cidx_dir,
        "manifest_path": mp_path,
        "signed_manifest_path": sm_path,
        "ctrl_seed": ctrl_seed,
        "ctrl_pub": ctrl_pub,
        "binding": binding,
        "manifest": manifest,
        "ro": ro,
        "run_dir": run_dir,
    }


def test_replica_verification_fails_closed_and_fill_throttled_by_default(tmp_path):
    fix = _build_fixture(tmp_path, n_blocks=8)

    # 1. Default fill_rate_bps must be throttled (> 0), not unlimited (0)
    sig = inspect.signature(cs.CanonReplicaStore.__init__)
    assert sig.parameters["fill_rate_bps"].default > 0

    # 2. CanonReplicaStore refuses to start when require_verify=True and control_pubkey absent
    with pytest.raises(ValueError, match="control_pubkey"):
        cs.CanonReplicaStore(
            "http://127.0.0.1:9600",
            tmp_path / "c1",
            run_object=fix["ro"],
            control_pubkey=None,
            require_verify=True,
        )

    # 3. Even without explicit require_verify=True, passing hot_window_blocks > 0 without control_pubkey must fail closed
    with pytest.raises(ValueError, match="control_pubkey"):
        cs.CanonReplicaStore(
            "http://127.0.0.1:9600",
            tmp_path / "c2",
            run_object=fix["ro"],
            control_pubkey=None,
            hot_window_blocks=4,
        )

    # 4. CLI main() in replica mode refuses to start without --control-pubkey-file
    with pytest.raises(SystemExit):
        cs.main([
            "--upstream-url", "http://127.0.0.1:9600",
            "--cache-dir", str(tmp_path / "c3"),
            "--run-dir", str(fix["run_dir"]),
        ])


def test_cooperative_peer_fill_reads_each_block_once_from_origin(tmp_path):
    fix = _build_fixture(tmp_path, n_blocks=24, tokens_per_block=4096)
    rep_seed = os.urandom(32)
    rep_pub = bytes(SigningKey(rep_seed).verify_key)
    rep_pid = ids.participant_id(rep_pub)
    extra = {(rep_pid, 1): rep_pub}

    def _signer(method: str, path: str) -> dict[str, str]:
        return sign_block_http_request(
            method=method, path=path, node_seed=rep_seed, incarnation=1,
            binding=fix["binding"], timestamp_ms=int(__import__("time").time() * 1000),
            nonce=os.urandom(12).hex(),
        )

    origin_auth = cs.FleetMemberAuthenticator(binding=fix["binding"], extra_allowed=extra)
    origin_srv = cs.serve_canon(
        fix["canon_root"], fix["manifest_path"],
        signed_manifest_path=fix["signed_manifest_path"],
        control_pubkey=fix["ctrl_pub"],
        host="127.0.0.1", port=0,
        cidx_cache_dir=fix["cidx_dir"],
        authenticator=origin_auth,
    )
    oh, op = origin_srv.start_background()
    origin_url = f"http://{oh}:{op}"

    # Start 3 replicas (R=3) with hot_window_blocks=18, fill_batch_blocks=3
    # Each replica owns 6 of the 18 blocks from origin, and fills the other 12 from peers!
    reps = []
    rep_urls = []
    try:
        for r_idx in range(3):
            r_auth = cs.FleetMemberAuthenticator(binding=fix["binding"], extra_allowed=extra)
            rs = cs.serve_canon_replica(
                origin_url, tmp_path / f"rep_{r_idx}",
                host="127.0.0.1", port=0,
                authenticator=r_auth,
                upstream_auth_signer=_signer,
                control_pubkey=fix["ctrl_pub"],
                run_object=fix["ro"],
                signed_manifest_path=fix["signed_manifest_path"],
                hot_window_blocks=18,
                fill_batch_blocks=3,
                fill_rate_bps=50 * 1024 * 1024,
                replica_index=r_idx,
                replica_count=3,
                require_verify=True,
            )
            rh, rp = rs.start_background()
            reps.append(rs)
            rep_urls.append(f"http://{rh}:{rp}")

        # Wire peer URLs across all 3 replicas (ordered by replica_index)
        for r_idx, rs in enumerate(reps):
            rs.store.set_peer_urls(rep_urls)

        # Pass 1: each replica fills its own 6-block stripe from origin
        for rs in reps:
            rs.store.fill_hot_window_once()

        origin_reads_after_p1 = origin_srv.store.blocks_served
        assert origin_reads_after_p1 == 18, (
            f"3 replicas must fetch each of 18 blocks ONCE from origin (not 3x=54), got {origin_reads_after_p1}"
        )

        # Pass 2: each replica fills the other 12 blocks from its peers (ZERO additional origin reads!)
        for rs in reps:
            rs.store.fill_hot_window_once()

        origin_reads_after_p2 = origin_srv.store.blocks_served
        assert origin_reads_after_p2 == 18, (
            f"peer fill must cause ZERO extra origin reads, got {origin_reads_after_p2} (was {origin_reads_after_p1})"
        )
        for r_idx, rs in enumerate(reps):
            cached = list((tmp_path / f"rep_{r_idx}" / "blocks" / "m0").glob("*.cnbk"))
            assert len(cached) == 18, f"replica {r_idx} should hold all 18 verified blocks, got {len(cached)}"
            assert rs.store.blocks_verified >= 18
    finally:
        for rs in reps:
            rs.server_close()
        origin_srv.server_close()


def test_moving_window_evicts_behind_cursor_and_remote_cursor_endpoint(tmp_path):
    fix = _build_fixture(tmp_path, n_blocks=24, tokens_per_block=4096)
    rep_seed = os.urandom(32)
    rep_pub = bytes(SigningKey(rep_seed).verify_key)
    rep_pid = ids.participant_id(rep_pub)
    extra = {(rep_pid, 1): rep_pub}

    def _signer(method: str, path: str) -> dict[str, str]:
        return sign_block_http_request(
            method=method, path=path, node_seed=rep_seed, incarnation=1,
            binding=fix["binding"], timestamp_ms=int(__import__("time").time() * 1000),
            nonce=os.urandom(12).hex(),
        )

    cur_cursor = {"m0": [0, 0]}
    origin_auth = cs.FleetMemberAuthenticator(binding=fix["binding"], extra_allowed=extra)
    origin_srv = cs.serve_canon(
        fix["canon_root"], fix["manifest_path"],
        signed_manifest_path=fix["signed_manifest_path"],
        control_pubkey=fix["ctrl_pub"],
        host="127.0.0.1", port=0,
        cidx_cache_dir=fix["cidx_dir"],
        authenticator=origin_auth,
    )
    # Inject dynamic cursor provider on origin (simulating live etcd canon-sched advancing)
    origin_srv.store.set_cursor_provider(lambda: dict(cur_cursor))
    oh, op = origin_srv.start_background()
    origin_url = f"http://{oh}:{op}"

    # Create a remote replica (NO etcd_endpoints!) with a TINY cache budget that holds ~8 blocks
    sample_frame = origin_srv.store.get_block_frame("m0", 0)
    tiny_budget = len(sample_frame) * 8

    rep_store = cs.CanonReplicaStore(
        origin_url, tmp_path / "remote_rep",
        max_cache_bytes=tiny_budget,
        auth_signer=_signer,
        control_pubkey=fix["ctrl_pub"],
        run_object=fix["ro"],
        signed_manifest_path=fix["signed_manifest_path"],
        hot_window_blocks=6,
        fill_batch_blocks=2,
        fill_rate_bps=50 * 1024 * 1024,
        etcd_endpoints=None,  # REMOTE replica without etcd!
        require_verify=True,
    )
    # Force exact tiny budget (bypass 16 MiB floor for unit test)
    rep_store.max_cache_bytes = tiny_budget
    try:
        # Cursor at rank 0 -> fills ranks 0..5 (6 blocks)
        r1 = rep_store.fill_hot_window_once()
        assert r1["filled"] == 6

        # Advance cursor to rank 12 -> remote replica polls /v1/hot-cursors, evicts behind-cursor blocks,
        # and fills ranks 12..17 (NEVER permanently stalled at 90%!)
        cur_cursor["m0"] = [0, 12]
        r2 = rep_store.fill_hot_window_once()
        assert rep_store._member_cursor_floor["m0"] == (0, 12), (
            f"remote replica without etcd must advance cursor via /v1/hot-cursors, got {rep_store._member_cursor_floor}"
        )
        assert r2["filled"] == 6, f"moving window must evict behind cursor and keep filling, got {r2}"
        assert r2["evicted"] > 0
    finally:
        rep_store.close()
        origin_srv.server_close()


def test_origin_mode_replica_serves_local_mount_with_upstream_auth(tmp_path):
    fix = _build_fixture(tmp_path, n_blocks=8, tokens_per_block=4096)
    rep_seed = os.urandom(32)
    rep_pub = bytes(SigningKey(rep_seed).verify_key)
    rep_pid = ids.participant_id(rep_pub)

    learner_seed = os.urandom(32)
    learner_pub = bytes(SigningKey(learner_seed).verify_key)
    learner_pid = ids.participant_id(learner_pub)

    # Primary origin knows both replica (extra_allowed) and learner (admitted)
    origin_auth = cs.FleetMemberAuthenticator(
        binding=fix["binding"],
        pubkey_lookup=lambda p, i: learner_pub if (p, i) == (learner_pid, 1) else None,
        extra_allowed={(rep_pid, 1): rep_pub},
    )
    origin_srv = cs.serve_canon(
        fix["canon_root"], fix["manifest_path"],
        signed_manifest_path=fix["signed_manifest_path"],
        control_pubkey=fix["ctrl_pub"],
        host="127.0.0.1", port=0,
        cidx_cache_dir=fix["cidx_dir"],
        authenticator=origin_auth,
    )
    oh, op = origin_srv.start_background()
    origin_url = f"http://{oh}:{op}"

    # Origin-mode replica: own local mount (--canon-root), NO etcd, authenticates learners via origin /v1/auth/member/
    def _rep_signer(method: str, path: str) -> dict[str, str]:
        return sign_block_http_request(
            method=method, path=path, node_seed=rep_seed, incarnation=1,
            binding=fix["binding"], timestamp_ms=int(__import__("time").time() * 1000),
            nonce=os.urandom(12).hex(),
        )

    up_lookup = cs.make_upstream_auth_lookup(origin_url, auth_signer=_rep_signer)
    ori_rep_auth = cs.FleetMemberAuthenticator(
        binding=fix["binding"],
        upstream_auth_lookup=up_lookup,
    )
    ori_rep = cs.serve_canon(
        fix["canon_root"], fix["manifest_path"],
        signed_manifest_path=fix["signed_manifest_path"],
        control_pubkey=fix["ctrl_pub"],
        host="127.0.0.1", port=0,
        cidx_cache_dir=tmp_path / "cidx_rep",
        authenticator=ori_rep_auth,
        origin_replica=True,
    )
    rh, rp = ori_rep.start_background()
    ori_rep_url = f"http://{rh}:{rp}"
    try:
        assert ori_rep.store.status_dict()["role"] == "origin_replica"
        # Learner fetches block directly from origin-mode replica (0 block fetches on primary origin!)
        from mesh.data.canon_stream import CanonHttpClient

        def _l_signer(method: str, path: str) -> dict[str, str]:
            return sign_block_http_request(
                method=method, path=path, node_seed=learner_seed, incarnation=1,
                binding=fix["binding"], timestamp_ms=int(__import__("time").time() * 1000),
                nonce=os.urandom(12).hex(),
            )

        cli = CanonHttpClient([ori_rep_url], auth_signer=_l_signer)
        status, _hdrs, body, _used = cli.get("/v1/block/m0/0")
        assert status == 200 and len(body) > 0
        assert origin_srv.store.blocks_served == 0, "origin-mode replica must serve locally without fetching blocks from origin"
        assert ori_rep.store.blocks_served == 1
        cli.close()
    finally:
        ori_rep.server_close()
        origin_srv.server_close()
