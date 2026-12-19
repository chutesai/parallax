"""Tests for exact checkpoint resume across crashes: zero lost blocks, zero duplicates.

Covers all four required failure modes against real etcd + DataAuthority + serve_canon + CanonFleetStream:
1. Kill mid-block (including concurrent peer node and rejoin before prior fence settlement).
2. Kill at block boundary (checkpoint at block boundary followed by completed blocks before crash).
3. Kill several blocks after the checkpoint (multiple completed grants between checkpoint and crash).
4. Full fleet restart (all learners killed simultaneously and restarted from their checkpoints).
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import threading
import time

import numpy as np
import pytest

from mesh.control import members as M, schema as S
from mesh.control.client import Put
from mesh.data.canon_authority_state import CanonManifestStore
from mesh.data.canon_schedule import build_stage_manifest
from mesh.data.canon_server import FleetMemberAuthenticator, generate_self_signed_tls, serve_canon
from mesh.data.canon_stream import CanonFleetStream, CanonHttpClient
from mesh.data.canon_trust import sign_block_http_request, sign_canon_manifest
from mesh.data.grants import AGE, age_policy_digest
from mesh.data.trainer import TrainerDataClient
from mesh.wire import envelope, ids
from mesh.wire.status import DynStatus as D
from tests.data.test_canon_dataserve import (
    _LocalDataAuthorityTransport,
    _bootstrap_etcd_authority,
    _find_etcd_bin,
    _make_v1_canon_run_object,
    _make_val_artifact,
    _write_synthetic_member,
)


def _pull_n_batches(stream: CanonFleetStream, n: int, *, timeout_each: float = 15.0) -> list[dict]:
    out = []
    for _ in range(n):
        deadline = time.monotonic() + timeout_each
        batch = None
        while time.monotonic() < deadline:
            batch = stream.pull(timeout_s=0.1)
            if batch is not None:
                break
        assert batch is not None, f"timed out pulling batch {len(out) + 1}/{n}"
        prep = stream._inflight[batch.batch_id]
        meta = {
            "batch_id": int(batch.batch_id),
            "sha256": hashlib.sha256(batch.inputs).hexdigest(),
            "inputs": batch.inputs,
            "member": prep.primary_member,
            "block_idx": int(prep.primary_block_idx),
            "tok_start": int(prep.primary_tok_start),
            "tok_end": int(prep.primary_tok_end),
            "range_id": prep.primary_range_id,
            "actual_tokens": int(batch.actual_tokens),
        }
        stream.note_trained(batch)
        meta["cursor_after"] = stream.cursor_snapshot()
        out.append(meta)
    return out


def _register_incarnation(store, pg, ro, pid: str, inc: int, now_ms: int) -> None:
    lid, _ = store.lease_grant(120)
    zero_dig = hashlib.sha256(b"").digest()
    pterm = {
        "v": 1,
        "participant_id": pid,
        "incarnation": inc,
        "participant_term": inc,
        "term": inc,
        "status": "live",
        "source_generation": 1,
        "source_revision": inc,
        "source_digest": zero_dig,
        "role": "trainer",
        "effect_scope": "participant",
    }
    auth_rec = {
        "v": 1,
        "participant_id": pid,
        "incarnation": inc,
        "participant_term": inc,
        "lease_id": str(lid),
        "source_rev": inc,
    }
    age_rec = {
        "v": 1,
        "term": inc,
        "participant_id": pid,
        "incarnation": inc,
        "admitted_unix_ms": now_ms - 600_000,
        "age_policy_digest": age_policy_digest(ro),
        "source_term": inc,
    }
    assert store.txn(
        [],
        [
            Put(pg.key(S.rest("auth", pid, inc)), M.AUTH_KEY.encode(auth_rec), lease=lid),
            Put(pg.key(S.rest("pterm", pid)), M.PARTICIPANT_TERM.encode(pterm)),
            Put(pg.key(S.rest("age-copy", pid, inc)), AGE.encode(age_rec)),
        ],
        [],
    ).succeeded


def _fence_and_settle(store, pg, auth, pid: str, inc: int, tag: str) -> None:
    fence_id = hashlib.sha256(f"fence:{tag}:{pid}:{inc}".encode()).hexdigest()[:32]
    now_ms = int(time.time() * 1000)
    zero_cid = ids.cid(b"")
    fence_rec = {
        "v": 1,
        "participant_id": pid,
        "incarnation": inc,
        "participant_term": inc,
        "reason": "supersede",
        "revoke_id": fence_id,
        "fenced_unix_ms": now_ms,
        "destination_set_cid": zero_cid,
        "destination_count": 1,
        "route_generation": 1,
        "source_generation": 1,
        "source_revision": inc,
        "final_heartbeat_seq": 1,
        "term": inc,
    }
    assert store.txn([], [Put(pg.key(S.rest("fence", pid, inc)), M.FENCE_RECORD.encode(fence_rec))], []).succeeded
    res = auth.settle(pid, inc, fence_id)
    assert res.status in (D.OK, D.IDEMPOTENT_REPLAY), f"settle failed: {res}"


def _setup_cluster(tmp_path: Path, *, blocks_per_grant: int = 2, n_blocks: int = 20):
    etcd_bin = _find_etcd_bin()
    if etcd_bin is None:
        pytest.skip("etcd binary not available")

    canon_root = tmp_path / "canon"
    val_dir = tmp_path / "val"
    cidx_dir = tmp_path / "cidx"
    _write_synthetic_member(canon_root, "fwhq_sel", n_blocks=n_blocks, tokens_per_block=8192, lane="web", domain="web", seed_offset=101)
    _write_synthetic_member(canon_root, "stackv3_hyg", n_blocks=n_blocks, tokens_per_block=8192, lane="code", domain="code", seed_offset=202)
    vc = _make_val_artifact(val_dir, "val_mix_s1", n_windows=2, seq_len=4096)

    control_seed = hashlib.sha256(b"ctrl-exact-resume").digest()
    control_pub = envelope.pubkey_of_seed(control_seed)
    binding = {
        "run_genesis_id": hashlib.sha256(b"rg-exact-resume").hexdigest()[:32],
        "run_id": hashlib.sha256(b"ri-exact-resume").hexdigest()[:32],
        "lineage_id": hashlib.sha256(b"li-exact-resume").hexdigest()[:32],
    }
    m0 = build_stage_manifest(
        canon_root,
        stage="S1",
        target_stage_tokens=n_blocks * 2 * 8192,
        member_filter=["fwhq_sel", "stackv3_hyg"],
        val_contracts={"val_mix_s1": vc},
        seal_block_merkle=True,
        merkle_cache_dir=cidx_dir,
        allow_planned_late_reservation=False,
    )
    m0_env = sign_canon_manifest(m0, binding=binding, seed=control_seed)
    m_json = tmp_path / "manifest.json"
    m_cbor = tmp_path / "manifest.cbor"
    m_json.write_text(json.dumps(m0), encoding="utf-8")
    m_cbor.write_bytes(m0_env)

    cert, key, tls_sha = generate_self_signed_tls(tmp_path / "tls", san_ips=["127.0.0.1"])
    seeds = [
        hashlib.sha256(b"exact-resume-node-0").digest(),
        hashlib.sha256(b"exact-resume-node-1").digest(),
    ]
    pubs = [envelope.pubkey_of_seed(s) for s in seeds]
    pids = [ids.participant_id(p) for p in pubs]
    admitted_map = {}
    for pid, pub in zip(pids, pubs):
        for inc in (1, 2, 3):
            admitted_map[(pid, inc)] = pub

    srv = serve_canon(
        canon_root, m_json, signed_manifest_path=m_cbor, control_pubkey=control_pub,
        val_dir=val_dir, cidx_cache_dir=cidx_dir, host="127.0.0.1", port=0,
        authenticator=FleetMemberAuthenticator(binding=binding, pubkey_lookup=lambda p, i: admitted_map.get((p, i))),
        tls_cert=cert, tls_key=key,
    )
    sh, sp = srv.start_background()
    srv_url = f"https://{sh}:{sp}"

    ro = _make_v1_canon_run_object(
        binding, control_pub, m0_env, m0,
        urls=[srv_url], tls_sha256=tls_sha,
        blocks_per_grant=blocks_per_grant, corrupt_threshold=2,
    )
    ms = CanonManifestStore(m0_env, control_pub, ro, require_initial_pin=True, canon_root=canon_root, cidx_cache_dir=cidx_dir)
    table, _etcd_info, store, pg, _pm, elect_leader = _bootstrap_etcd_authority(
        tmp_path, etcd_bin, ro, control_seed, ms,
        [(pids[0], 1, pubs[0]), (pids[1], 1, pubs[1])],
        canon_root=canon_root, cidx_cache_dir=cidx_dir,
    )
    elec, auth = elect_leader("exact-resume-auth")
    return {
        "table": table,
        "store": store,
        "pg": pg,
        "elec": elec,
        "auth": auth,
        "srv": srv,
        "srv_url": srv_url,
        "tls_sha": tls_sha,
        "ro": ro,
        "ms": ms,
        "binding": binding,
        "control_pub": control_pub,
        "seeds": seeds,
        "pids": pids,
    }


def _make_stream(env: dict, node_idx: int, inc: int, vol_dir: Path, *, initial_cursor: dict | None = None) -> CanonFleetStream:
    vol_dir.mkdir(parents=True, exist_ok=True)
    pid = env["pids"][node_idx]
    seed = env["seeds"][node_idx]
    auth_ref = [env["auth"]]
    tr = _LocalDataAuthorityTransport(auth_ref, pid, inc)
    client = TrainerDataClient(
        pid, inc, env["ro"], env["ms"], tr,
        lookup_range=lambda rid: auth_ref[0].lookup_range(rid),
        state_path=vol_dir / f"grants-{inc}.cbor",
    )

    def _sign(method: str, path: str) -> dict[str, str]:
        return sign_block_http_request(
            method=method, path=path, node_seed=seed, incarnation=inc,
            binding=env["binding"], timestamp_ms=int(time.time() * 1000), nonce=os.urandom(8).hex(),
        )

    http = CanonHttpClient([env["srv_url"]], auth_signer=_sign, tls_cert_sha256=env["tls_sha"], timeout_s=5.0)
    return CanonFleetStream(
        participant_id=pid,
        incarnation=inc,
        run_object=env["ro"],
        manifest_store=env["ms"],
        client=client,
        http_client=http,
        control_pubkey=env["control_pub"],
        batch_rows=1,
        seq_len=4096,
        prefetch_blocks=1,
        prefetch_batches=1,
        cursor_path=vol_dir / "canon-cursor.json",
        initial_cursor=initial_cursor,
    )


def test_exact_resume_mid_block_no_duplicate_with_peer_and_pending_settlement(tmp_path: Path):
    """Kill mid-block: peer must NOT steal owner's reclaimed block, and rejoin before settlement
    must NOT fall back to replay-only + duplicate block later.
    """
    env = _setup_cluster(tmp_path, blocks_per_grant=1, n_blocks=16)
    streams: list[CanonFleetStream] = []
    try:
        vol0 = tmp_path / "vol0"
        vol1 = tmp_path / "vol1"
        s0 = _make_stream(env, 0, 1, vol0)
        s1 = _make_stream(env, 1, 1, vol1)
        streams.extend([s0, s1])

        # learner-1 trains 1 batch mid-block (tok_off=4096), saves checkpoint, then crashes!
        b1_pre = _pull_n_batches(s1, 1)
        ckpt1 = dict(b1_pre[0]["cursor_after"])
        assert ckpt1["token_offset"] == 4096
        owned_blk = (ckpt1["member"], ckpt1["block_idx"])
        s1.close()

        # Fence and settle learner-1 inc=1 -> owned_blk enters reclaim_queue with owner_pid=pid1
        _fence_and_settle(env["store"], env["pg"], env["auth"], env["pids"][1], 1, "mid-blk-1")

        # While learner-1 is down, learner-0 trains 4 batches (2 full blocks) -> MUST NOT steal owned_blk!
        b0_during = _pull_n_batches(s0, 4)
        peer_blks = {(b["member"], b["block_idx"]) for b in b0_during}
        assert owned_blk not in peer_blks, f"peer stole recovering owner's block {owned_blk}!"

        # Register learner-1 inc=2 and resume from ckpt1 -> MUST get owned_blk as REAL grant, resume at 4096, no duplicate!
        _register_incarnation(env["store"], env["pg"], env["ro"], env["pids"][1], 2, int(time.time() * 1000))
        s1_inc2 = _make_stream(env, 1, 2, vol1, initial_cursor=ckpt1)
        streams.append(s1_inc2)
        b1_post = _pull_n_batches(s1_inc2, 3)  # finishes owned_blk tail + 1 full new block
        assert (b1_post[0]["member"], b1_post[0]["block_idx"]) == owned_blk
        assert b1_post[0]["tok_start"] == 4096 and b1_post[0]["tok_end"] == 8192
        assert b1_post[0]["range_id"] != ckpt1["range_id"], "expected fresh reclaimed grant, not replay-only old range_id"

        # Now test rejoin BEFORE prior fence settles (inc=2 crashes mid-block of b1_post[1..2], inc=3 joins before settle)
        # Train 1 more batch so inc=2 is mid-block on a fresh block
        b1_mid2 = _pull_n_batches(s1_inc2, 1)
        ckpt2 = dict(b1_mid2[0]["cursor_after"])
        assert ckpt2["token_offset"] == 4096
        owned_blk2 = (ckpt2["member"], ckpt2["block_idx"])
        s1_inc2.close()

        # Admit inc=3 BEFORE inc=2 is settled; settle inc=2 asynchronously 0.4s later!
        _register_incarnation(env["store"], env["pg"], env["ro"], env["pids"][1], 3, int(time.time() * 1000))

        def _delayed_settle():
            time.sleep(0.4)
            _fence_and_settle(env["store"], env["pg"], env["auth"], env["pids"][1], 2, "mid-blk-2")

        th = threading.Thread(target=_delayed_settle, daemon=True)
        th.start()
        s1_inc3 = _make_stream(env, 1, 3, vol1, initial_cursor=ckpt2)
        streams.append(s1_inc3)
        b1_post3 = _pull_n_batches(s1_inc3, 5)
        th.join(timeout=5.0)
        assert (b1_post3[0]["member"], b1_post3[0]["block_idx"]) == owned_blk2
        assert b1_post3[0]["tok_start"] == 4096
        assert b1_post3[0]["range_id"] != ckpt2["range_id"], "inc=3 must wait for inc=2 settlement instead of replay-only"

        # Pull more blocks on learner-0 too; owned_blk and owned_blk2 must NEVER be served a second time!
        b0_after = _pull_n_batches(s0, 6)
        all_post_blks_0 = {(b["member"], b["block_idx"]) for b in b0_during + b0_after}
        assert owned_blk not in all_post_blks_0
        assert owned_blk2 not in all_post_blks_0
        later_1 = [(b["member"], b["block_idx"]) for b in b1_post3[1:]]
        assert owned_blk2 not in later_1, f"owned_blk2 {owned_blk2} was duplicated after settlement!"
    finally:
        for s in streams:
            s.close()
        env["elec"][1].keeper.stop(revoke=True)
        env["srv"].server_close()
        env["table"].close()


def test_exact_resume_at_block_boundary(tmp_path: Path):
    """Checkpoint at exact block boundary (member=None, tok_off=0) followed by completed blocks before crash:
    resume must replay every block completed after that checkpoint with zero loss and zero duplicate.
    """
    env = _setup_cluster(tmp_path, blocks_per_grant=1, n_blocks=16)
    streams: list[CanonFleetStream] = []
    try:
        vol0 = tmp_path / "vol0"
        s0 = _make_stream(env, 0, 1, vol0)
        streams.append(s0)

        # Complete block 0 (2 batches of 4096 = 8192 tokens -> exact block boundary!)
        pre_ckpt = _pull_n_batches(s0, 2)
        ckpt = dict(pre_ckpt[-1]["cursor_after"])
        assert ckpt["member"] is None and ckpt["token_offset"] == 0 and ckpt["batch_seq"] == 2

        # Train 4 more batches AFTER checkpoint (completing 2 full blocks B1 and B2!), then crash at block boundary!
        lost_window = _pull_n_batches(s0, 4)
        assert lost_window[-1]["cursor_after"]["member"] is None
        s0.close()

        _fence_and_settle(env["store"], env["pg"], env["auth"], env["pids"][0], 1, "blk-boundary")
        _register_incarnation(env["store"], env["pg"], env["ro"], env["pids"][0], 2, int(time.time() * 1000))

        s0_inc2 = _make_stream(env, 0, 2, vol0, initial_cursor=ckpt)
        streams.append(s0_inc2)
        resumed = _pull_n_batches(s0_inc2, 6)

        # First 4 batches after resume MUST bit-for-bit match lost_window (B1 and B2), followed by fresh B3!
        assert [b["sha256"] for b in resumed[:4]] == [b["sha256"] for b in lost_window], (
            f"blocks completed after block-boundary checkpoint were lost or reordered!\n"
            f"expected={[ (b['member'], b['block_idx'], b['tok_start']) for b in lost_window ]}\n"
            f"got     ={[ (b['member'], b['block_idx'], b['tok_start']) for b in resumed[:4] ]}"
        )
        seen_blks = [(b["member"], b["block_idx"]) for b in (pre_ckpt[::2] + resumed[::2])]
        assert len(seen_blks) == len(set(seen_blks)), f"duplicate block after block-boundary resume: {seen_blks}"
    finally:
        for s in streams:
            s.close()
        env["elec"][1].keeper.stop(revoke=True)
        env["srv"].server_close()
        env["table"].close()


def test_exact_resume_several_blocks_after_checkpoint(tmp_path: Path):
    """Checkpoint mid-block B0, learner completes B0..B4 across multiple grants and dies mid-block B5:
    resume must replay exact token stream B0[4096:], B1, B2, B3, B4, B5[0:4096], B5[4096:] with zero loss/duplicate.
    """
    env = _setup_cluster(tmp_path, blocks_per_grant=2, n_blocks=20)
    streams: list[CanonFleetStream] = []
    try:
        vol0 = tmp_path / "vol0"
        s0 = _make_stream(env, 0, 1, vol0)
        streams.append(s0)

        # Checkpoint mid-block B0 (batch_seq=1, tok_off=4096)
        b_init = _pull_n_batches(s0, 1)
        ckpt = dict(b_init[0]["cursor_after"])
        assert ckpt["token_offset"] == 4096 and ckpt["batch_seq"] == 1

        # Train 10 more batches: finishes B0 (1), completes B1 (2), B2 (2), B3 (2), B4 (2), and half of B5 (1)!
        post_ckpt_pre_crash = _pull_n_batches(s0, 10)
        assert post_ckpt_pre_crash[-1]["cursor_after"]["token_offset"] == 4096
        s0.close()

        _fence_and_settle(env["store"], env["pg"], env["auth"], env["pids"][0], 1, "multi-block")
        _register_incarnation(env["store"], env["pg"], env["ro"], env["pids"][0], 2, int(time.time() * 1000))

        s0_inc2 = _make_stream(env, 0, 2, vol0, initial_cursor=ckpt)
        streams.append(s0_inc2)
        resumed = _pull_n_batches(s0_inc2, 13)

        # Every single one of the 10 post-checkpoint batches MUST be replayed bit-for-bit identically!
        assert [b["sha256"] for b in resumed[:10]] == [b["sha256"] for b in post_ckpt_pre_crash], (
            f"multi-block post-checkpoint stream diverged!\n"
            f"expected={[(b['member'], b['block_idx'], b['tok_start']) for b in post_ckpt_pre_crash]}\n"
            f"got     ={[(b['member'], b['block_idx'], b['tok_start']) for b in resumed[:10]]}"
        )
        # And batch 11 (index 10) finishes the tail [4096:8192] of B5, then batch 12..13 are fresh blocks!
        assert (resumed[10]["member"], resumed[10]["block_idx"]) == (post_ckpt_pre_crash[-1]["member"], post_ckpt_pre_crash[-1]["block_idx"])
        assert resumed[10]["tok_start"] == 4096 and resumed[10]["tok_end"] == 8192

        # Zero duplicate blocks across the entire effective trained history (init + resumed)
        full_blocks = []
        for b in [b_init[0]] + resumed:
            key = (b["member"], b["block_idx"], b["tok_start"])
            full_blocks.append(key)
        assert len(full_blocks) == len(set(full_blocks)), f"duplicate batch segment in resumed stream: {full_blocks}"
        audit = env["auth"].audit()
        assert audit["served"] == audit["completed"] + audit["abandoned"] + audit["outstanding"]
    finally:
        for s in streams:
            s.close()
        env["elec"][1].keeper.stop(revoke=True)
        env["srv"].server_close()
        env["table"].close()


def test_exact_resume_full_fleet_restart(tmp_path: Path):
    """Full fleet restart: both learners killed simultaneously after checkpoints and multi-block progress;
    both restart as inc=2 concurrently -> zero lost blocks, zero cross-node duplicates, conservation holds.
    """
    env = _setup_cluster(tmp_path, blocks_per_grant=2, n_blocks=24)
    streams: list[CanonFleetStream] = []
    try:
        vol0 = tmp_path / "vol0"
        vol1 = tmp_path / "vol1"
        s0 = _make_stream(env, 0, 1, vol0)
        s1 = _make_stream(env, 1, 1, vol1)
        streams.extend([s0, s1])

        # learner-0 checkpoints mid-block (1 batch), then trains 5 more batches (completes B0, B1, B2; mid B3)
        pre0 = _pull_n_batches(s0, 1)
        ckpt0 = dict(pre0[-1]["cursor_after"])
        assert ckpt0["token_offset"] == 4096
        post0_orig = _pull_n_batches(s0, 5)

        # learner-1 checkpoints at block boundary (2 batches), then trains 5 more batches (completes B1, B2; mid B3)
        pre1 = _pull_n_batches(s1, 2)
        ckpt1 = dict(pre1[-1]["cursor_after"])
        assert ckpt1["member"] is None and ckpt1["token_offset"] == 0
        post1_orig = _pull_n_batches(s1, 5)

        # Kill BOTH learners simultaneously!
        s0.close()
        s1.close()

        # Fence and settle BOTH inc=1 incarnations, register BOTH inc=2 incarnations
        now_ms = int(time.time() * 1000)
        _fence_and_settle(env["store"], env["pg"], env["auth"], env["pids"][0], 1, "fleet-0")
        _fence_and_settle(env["store"], env["pg"], env["auth"], env["pids"][1], 1, "fleet-1")
        _register_incarnation(env["store"], env["pg"], env["ro"], env["pids"][0], 2, now_ms)
        _register_incarnation(env["store"], env["pg"], env["ro"], env["pids"][1], 2, now_ms)

        # Restart BOTH learners concurrently!
        s0_new = _make_stream(env, 0, 2, vol0, initial_cursor=ckpt0)
        s1_new = _make_stream(env, 1, 2, vol1, initial_cursor=ckpt1)
        streams.extend([s0_new, s1_new])

        res: dict[int, list[dict]] = {}
        errs: list[BaseException] = []

        def _run(idx: int, st: CanonFleetStream, n: int):
            try:
                res[idx] = _pull_n_batches(st, n)
            except BaseException as exc:
                errs.append(exc)

        t0 = threading.Thread(target=_run, args=(0, s0_new, 8))
        t1 = threading.Thread(target=_run, args=(1, s1_new, 8))
        t0.start()
        t1.start()
        t0.join(timeout=30.0)
        t1.join(timeout=30.0)
        assert not errs, f"fleet restart error: {errs}"

        # Both learners must replay their exact post-checkpoint token streams!
        assert [b["sha256"] for b in res[0][:5]] == [b["sha256"] for b in post0_orig]
        assert [b["sha256"] for b in res[1][:5]] == [b["sha256"] for b in post1_orig]

        # Across the ENTIRE fleet (both learners combined), every (member, block_idx, tok_start) trained
        # into the effective recovered models MUST be globally unique (zero cross-node duplicates)!
        fleet_segments = (
            [(b["member"], b["block_idx"], b["tok_start"]) for b in pre0 + res[0]]
            + [(b["member"], b["block_idx"], b["tok_start"]) for b in pre1 + res[1]]
        )
        assert len(fleet_segments) == len(set(fleet_segments)), f"fleet duplicate segments detected!"
        audit = env["auth"].audit()
        assert audit["served"] == audit["completed"] + audit["abandoned"] + audit["outstanding"]
    finally:
        for s in streams:
            s.close()
        env["elec"][1].keeper.stop(revoke=True)
        env["srv"].server_close()
        env["table"].close()
