"""Real-etcd + real-SIGKILL tests for exact mid-range resume and grant-orphan resistance (Item 3)."""
from __future__ import annotations

import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import signal
import time

import numpy as np
import pytest

from mesh.control import members as M, schema as S
from mesh.control.client import EtcdControlStore, Put
from mesh.control.lease import Election
from mesh.data.canon_authority_state import CanonManifestStore
from mesh.data.canon_schedule import build_stage_manifest
from mesh.data.canon_server import FleetMemberAuthenticator, generate_self_signed_tls, serve_canon
from mesh.data.canon_stream import CanonBlockHttpError, CanonFleetStream, CanonHttpClient
from mesh.data.canon_trust import (
    PRODUCTION_EOS,
    sign_block_http_request,
    sign_canon_manifest,
)
from mesh.data.grants import AGE, DataAuthority, age_policy_digest
from mesh.data.trainer import TrainerDataClient
from mesh.wire import cbor, envelope, ids
from mesh.wire.status import DynStatus as D
from tests.data.test_canon_dataserve import (
    _LocalDataAuthorityTransport,
    _bootstrap_etcd_authority,
    _find_etcd_bin,
    _make_v1_canon_run_object,
    _make_val_artifact,
    _write_synthetic_member,
)


def _worker_train_until_killed(
    etcd_endpoints: list[str],
    cluster_id_hex: str,
    binding: dict,
    ro_cbor: bytes,
    manifest_env: bytes,
    control_pub: bytes,
    node_seed: bytes,
    incarnation: int,
    server_url: str,
    tls_sha: bytes,
    state_path_str: str,
    cursor_path_str: str,
    out_log_str: str,
    ready_file_str: str,
    n_batches_before_pause: int,
) -> None:
    """Real child process that trains N batches mid-range, persists cursor, then waits for SIGKILL."""
    ro = cbor.decode(ro_cbor)
    store = EtcdControlStore(etcd_endpoints, expected_cluster_id=int(cluster_id_hex, 16))
    p_grants = S.Partition(ro["run_id"], "grants")
    store.get(p_grants.key("lineage"))
    ms = CanonManifestStore(manifest_env, control_pub, ro, require_initial_pin=False)
    peer_id = hashlib.sha256(b"child-worker-auth").digest()[:16]
    cert_dig = hashlib.sha256(b"cert:child-worker-auth").digest()
    el = Election(
        store, p_grants, "data",
        peer_id=peer_id, certificate_digest=cert_dig,
        binding={"v": 1, **S.binding_of(ro)}, ttl_s=5,
        candidate_guard=lambda _tx, _r: None,
    )
    el.expire()
    out, lead = el.acquire()
    assert out.ok and lead is not None, f"child election acquire failed: {out}"
    auth = DataAuthority(
        store, p_grants, {"v": 1, **S.binding_of(ro)}, lead.guard, ro, ms,
        throughput=lambda _p, _i: 4000,
        supported_run_versions=(ro["v"],),
    )
    node_pub = envelope.pubkey_of_seed(node_seed)
    pid = ids.participant_id(node_pub)
    tr = _LocalDataAuthorityTransport([auth], pid, incarnation)
    client = TrainerDataClient(
        pid, incarnation, ro, ms, tr,
        lookup_range=lambda rid: auth.lookup_range(rid),
        state_path=Path(state_path_str),
    )

    def _sign(method: str, path: str) -> dict[str, str]:
        return sign_block_http_request(
            method=method,
            path=path,
            node_seed=node_seed,
            incarnation=incarnation,
            binding=binding,
            timestamp_ms=int(time.time() * 1000),
            nonce=os.urandom(8).hex(),
        )

    http = CanonHttpClient([server_url], auth_signer=_sign, tls_cert_sha256=tls_sha, timeout_s=5.0)
    stream = CanonFleetStream(
        participant_id=pid,
        incarnation=incarnation,
        run_object=ro,
        manifest_store=ms,
        client=client,
        http_client=http,
        control_pubkey=control_pub,
        batch_rows=1,
        seq_len=4096,
        prefetch_blocks=1,
        prefetch_batches=1,
        cursor_path=Path(cursor_path_str),
    )
    trained = []
    for _ in range(n_batches_before_pause):
        b = None
        for _ in range(80):
            b = stream.pull(timeout_s=0.25)
            if b is not None:
                break
        assert b is not None
        stream.note_trained(b)
        trained.append({
            "batch_id": b.batch_id,
            "sha256": hashlib.sha256(b.inputs).hexdigest(),
            "cursor": stream.cursor_snapshot(),
        })
    Path(out_log_str).write_text(json.dumps(trained), encoding="utf-8")
    Path(ready_file_str).write_text("READY\n", encoding="utf-8")
    while True:
        time.sleep(0.5)


def test_real_sigkill_mid_range_exact_resume_and_no_grant_orphan(tmp_path: Path):
    """Real subprocess SIGKILL mid-range resumes at the exact same sample of the same range
    (same-incarnation and cross-incarnation) and transient fetch errors / older-cursor restarts
    never orphan held grants or fence the learner.
    """
    etcd_bin = _find_etcd_bin()
    if etcd_bin is None:
        pytest.skip("etcd binary not available")

    canon_root = tmp_path / "canon"
    val_dir = tmp_path / "val"
    cidx_dir = tmp_path / "cidx"
    _write_synthetic_member(canon_root, "fwhq_sel", n_blocks=12, tokens_per_block=8192, lane="web", domain="web", seed_offset=11)
    _write_synthetic_member(canon_root, "stackv3_hyg", n_blocks=12, tokens_per_block=8192, lane="code", domain="code", seed_offset=22)
    vc = _make_val_artifact(val_dir, "val_mix_s1", n_windows=2, seq_len=4096)

    control_seed = hashlib.sha256(b"ctrl-resume").digest()
    control_pub = envelope.pubkey_of_seed(control_seed)
    binding = {
        "run_genesis_id": hashlib.sha256(b"rg-resume").hexdigest()[:32],
        "run_id": hashlib.sha256(b"ri-resume").hexdigest()[:32],
        "lineage_id": hashlib.sha256(b"li-resume").hexdigest()[:32],
    }
    m0 = build_stage_manifest(
        canon_root,
        stage="S1",
        target_stage_tokens=400_000,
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
    node_seed = hashlib.sha256(b"node-resume-0").digest()
    node_pub = envelope.pubkey_of_seed(node_seed)
    node_pid = ids.participant_id(node_pub)
    admitted_map = {(node_pid, 1): node_pub, (node_pid, 2): node_pub}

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
        blocks_per_grant=2, corrupt_threshold=1,
    )
    ms = CanonManifestStore(m0_env, control_pub, ro, require_initial_pin=True, canon_root=canon_root, cidx_cache_dir=cidx_dir)
    table, etcd_info, store, pg, pm, elect_leader = _bootstrap_etcd_authority(
        tmp_path, etcd_bin, ro, control_seed, ms,
        [(node_pid, 1, node_pub)],
        canon_root=canon_root, cidx_cache_dir=cidx_dir,
    )

    elec = None
    stream1 = None
    stream1b = None
    stream2 = None
    try:
        # Phase A: Real child process trains 1 batch mid-range (token_offset=4096 of 2-block range), then SIGKILL!
        state_inc1 = tmp_path / "grants-1.cbor"
        cursor_path = tmp_path / "canon-cursor.json"
        out_log = tmp_path / "child_batches.json"
        ready_file = tmp_path / "child_ready"

        ctx = mp.get_context("spawn")
        child = ctx.Process(
            target=_worker_train_until_killed,
            args=(
                list(etcd_info["endpoints"]), str(etcd_info["cluster_id_hex"]),
                binding, cbor.encode(ro), m0_env, control_pub,
                node_seed, 1, srv_url, tls_sha, str(state_inc1), str(cursor_path),
                str(out_log), str(ready_file), 1,
            ),
        )
        child.start()
        t_wait = time.monotonic() + 30.0
        while not ready_file.is_file() and time.monotonic() < t_wait:
            assert child.is_alive(), f"child exited prematurely with {child.exitcode}"
            time.sleep(0.05)
        assert ready_file.is_file(), "child did not reach mid-range checkpoint"

        os.kill(child.pid, signal.SIGKILL)
        child.join(timeout=10.0)
        assert child.exitcode == -signal.SIGKILL

        child_rec = json.loads(out_log.read_text(encoding="utf-8"))
        assert len(child_rec) == 1
        cur_after_b1 = json.loads(cursor_path.read_text(encoding="utf-8"))
        assert cur_after_b1["token_offset"] == 4096
        orig_range_id = cur_after_b1["range_id"]
        orig_member = cur_after_b1["member"]
        orig_bidx = cur_after_b1["block_idx"]

        # Wait for child's 5s etcd lease to expire, then elect parent DataAuthority leader
        deadline = time.monotonic() + 20.0
        auth = None
        while time.monotonic() < deadline:
            try:
                elec, auth = elect_leader("parent-auth")
                break
            except AssertionError:
                time.sleep(0.5)
        assert auth is not None
        auth_ref = [auth]

        def _sign(inc: int):
            def _fn(method: str, path: str) -> dict[str, str]:
                return sign_block_http_request(
                    method=method, path=path, node_seed=node_seed, incarnation=inc,
                    binding=binding, timestamp_ms=int(time.time() * 1000), nonce=os.urandom(8).hex(),
                )
            return _fn

        # Phase B: Same-incarnation resume + injected transient fetch failures -> exact sample 4096, zero orphan/fence!
        tr1 = _LocalDataAuthorityTransport(auth_ref, node_pid, 1)
        client1 = TrainerDataClient(
            node_pid, 1, ro, ms, tr1,
            lookup_range=lambda rid: auth_ref[0].lookup_range(rid),
            state_path=state_inc1,
        )
        assert orig_range_id in client1.state["ranges"]

        flaky_attempts = {"n": 0}
        http1 = CanonHttpClient([srv_url], auth_signer=_sign(1), tls_cert_sha256=tls_sha, timeout_s=5.0)
        orig_req = http1._request_one_url

        def _flaky_req(idx: int, path: str, *, method: str = "GET"):
            flaky_attempts["n"] += 1
            if flaky_attempts["n"] <= 2:
                raise CanonBlockHttpError("injected transient connection reset")
            return orig_req(idx, path, method=method)

        http1._request_one_url = _flaky_req  # type: ignore[method-assign]
        stream1 = CanonFleetStream(
            participant_id=node_pid, incarnation=1, run_object=ro, manifest_store=ms,
            client=client1, http_client=http1, control_pubkey=control_pub,
            batch_rows=1, seq_len=4096, prefetch_blocks=1, prefetch_batches=1,
            cursor_path=cursor_path,
            allow_cursor_file_fallback=True,
        )
        b2 = None
        for _ in range(80):
            b2 = stream1.pull(timeout_s=0.25)
            if b2 is not None:
                break
        assert b2 is not None
        assert flaky_attempts["n"] >= 3
        assert client1.state["fence_id"] is None, "transient fetch error must not fence learner"
        assert len(client1.state["ranges"]) == 1, "transient fetch error must not orphan held range"
        assert b2.parts[0][0] == orig_range_id

        fb_ref = stream1._fetch_and_verify_block({
            "range_id": orig_range_id, "part": 0, "tokens": 8192,
            "member": orig_member, "epoch": cur_after_b1["epoch"],
            "rank": cur_after_b1["rank"], "block_idx": orig_bidx, "manifest_revision": 0,
        })
        # Batch 2 consumes the exact tail [4096:8192] of part 0 (4096 tokens, terminal boundary masked)
        assert b2.inputs == fb_ref.tokens[4096:8192].tobytes(), "same-incarnation resume diverged from exact sample 4096!"
        assert stream1.spark_documents(b2).batch_id == b2.batch_id
        stream1.note_trained(b2)

        # Pull batch 3 (inside part 1 of orig_range_id -> token_offset=4096)
        b3 = None
        for _ in range(40):
            b3 = stream1.pull(timeout_s=0.25)
            if b3 is not None:
                break
        assert b3 is not None
        assert b3.parts[0][0] == orig_range_id
        assert stream1.spark_documents(b3).batch_id == b3.batch_id
        stream1.note_trained(b3)
        cur_mid_part1 = stream1.cursor_snapshot()
        assert cur_mid_part1["token_offset"] == 4096
        assert cur_mid_part1["part_idx"] == 1
        stream1.close()
        stream1 = None

        # Phase C: Older cursor with token_offset=0 while holding orig_range_id -> MUST NOT orphan held range!
        older_zero_cursor = dict(cur_after_b1, range_id="f" * 32, member="fwhq_sel", block_idx=999, token_offset=0)
        client1b = TrainerDataClient(
            node_pid, 1, ro, ms, tr1,
            lookup_range=lambda rid: auth_ref[0].lookup_range(rid),
            state_path=state_inc1,
        )
        http1b = CanonHttpClient([srv_url], auth_signer=_sign(1), tls_cert_sha256=tls_sha, timeout_s=5.0)
        stream1b = CanonFleetStream(
            participant_id=node_pid, incarnation=1, run_object=ro, manifest_store=ms,
            client=client1b, http_client=http1b, control_pubkey=control_pub,
            batch_rows=1, seq_len=4096, prefetch_blocks=1, prefetch_batches=1,
            initial_cursor=older_zero_cursor,
        )
        b_check = None
        for _ in range(40):
            b_check = stream1b.pull(timeout_s=0.25)
            if b_check is not None:
                break
        assert b_check is not None
        assert b_check.parts[0][0] == orig_range_id, "held range orphaned on token_offset=0 older cursor!"
        stream1b.close()
        stream1b = None

        # Phase D: Cross-incarnation (inc=2) rejoin after inc=1 fence/abandon mid-part1!
        fence_id = hashlib.sha256(b"fence-inc1-resume").hexdigest()[:32]
        now_ms = int(time.time() * 1000)
        zero_cid = ids.cid(b"")
        zero_dig = hashlib.sha256(b"").digest()
        fence_rec = {
            "v": 1,
            "participant_id": node_pid,
            "incarnation": 1,
            "participant_term": 1,
            "reason": "supersede",
            "revoke_id": fence_id,
            "fenced_unix_ms": now_ms,
            "destination_set_cid": zero_cid,
            "destination_count": 1,
            "route_generation": 1,
            "source_generation": 1,
            "source_revision": 1,
            "final_heartbeat_seq": 1,
            "term": 1,
        }
        assert store.txn([], [Put(pg.key(S.rest("fence", node_pid, 1)), M.FENCE_RECORD.encode(fence_rec))], []).succeeded
        ab_res = auth.settle(node_pid, 1, fence_id)
        assert ab_res.status in (D.OK, D.IDEMPOTENT_REPLAY)

        # Register inc=2 in grants/0 (auth, pterm, age-copy)
        lid2, _ = store.lease_grant(120)
        pterm2 = {
            "v": 1,
            "participant_id": node_pid,
            "incarnation": 2,
            "participant_term": 2,
            "term": 2,
            "status": "live",
            "source_generation": 1,
            "source_revision": 2,
            "source_digest": zero_dig,
            "role": "trainer",
            "effect_scope": "participant",
        }
        auth2 = {
            "v": 1,
            "participant_id": node_pid,
            "incarnation": 2,
            "participant_term": 2,
            "lease_id": str(lid2),
            "source_rev": 2,
        }
        age2 = {
            "v": 1,
            "term": 2,
            "participant_id": node_pid,
            "incarnation": 2,
            "admitted_unix_ms": now_ms - 600_000,
            "age_policy_digest": age_policy_digest(ro),
            "source_term": 2,
        }
        assert store.txn([], [
            Put(pg.key(S.rest("auth", node_pid, 2)), M.AUTH_KEY.encode(auth2), lease=lid2),
            Put(pg.key(S.rest("pterm", node_pid)), M.PARTICIPANT_TERM.encode(pterm2)),
            Put(pg.key(S.rest("age-copy", node_pid, 2)), AGE.encode(age2)),
        ], []).succeeded

        tr2 = _LocalDataAuthorityTransport(auth_ref, node_pid, 2)
        client2 = TrainerDataClient(
            node_pid, 2, ro, ms, tr2,
            lookup_range=lambda rid: auth_ref[0].lookup_range(rid),
            state_path=tmp_path / "grants-2.cbor",
        )
        http2 = CanonHttpClient([srv_url], auth_signer=_sign(2), tls_cert_sha256=tls_sha, timeout_s=5.0)
        stream2 = CanonFleetStream(
            participant_id=node_pid, incarnation=2, run_object=ro, manifest_store=ms,
            client=client2, http_client=http2, control_pubkey=control_pub,
            batch_rows=1, seq_len=4096, prefetch_blocks=1, prefetch_batches=1,
            initial_cursor=cur_mid_part1,
        )
        b4 = None
        for _ in range(60):
            b4 = stream2.pull(timeout_s=0.25)
            if b4 is not None:
                break
        assert b4 is not None
        fb_p1 = stream2._fetch_and_verify_block({
            "range_id": "0" * 32, "part": 0, "tokens": 8192,
            "member": cur_mid_part1["member"], "epoch": cur_mid_part1["epoch"],
            "rank": cur_mid_part1["rank"], "block_idx": cur_mid_part1["block_idx"], "manifest_revision": 0,
        })
        expected_b4_in = fb_p1.tokens[4096:8192]
        assert b4.inputs == expected_b4_in.tobytes(), "cross-incarnation resume did not start at exact sample 4096!"
        assert stream2.spark_documents(b4).batch_id == b4.batch_id
        stream2.note_trained(b4)
        stream2.close()
        stream2 = None
        audit = auth.audit()
        assert audit["served"] == audit["completed"] + audit["abandoned"] + audit["outstanding"]
    finally:
        for s in (stream1, stream1b, stream2):
            if s is not None:
                s.close()
        if elec is not None:
            elec[1].keeper.stop(revoke=True)
        srv.server_close()
        table.close()


def test_canon_stream_from_rank_defers_issue_until_training_permitted(tmp_path: Path):
    """Regression: CanonFleetStream.from_rank must NOT issue grants during OPENING/GENESIS
    (before first pull() and while permission_source() is non-None), otherwise DataAuthority
    returns REFUSED_STATE and join_provider permanently withdraws training permission.
    """
    import types
    from mesh.data.canon_stream import _FetchedBlock

    canon_root = tmp_path / "canon"
    val_dir = tmp_path / "val"
    cidx_dir = tmp_path / "cidx"
    _write_synthetic_member(canon_root, "fwhq_sel", n_blocks=2, tokens_per_block=8192, lane="web", domain="web", seed_offset=51)
    vc = _make_val_artifact(val_dir, "val_mix_s1", n_windows=2, seq_len=4096)
    control_seed = hashlib.sha256(b"ctrl-defer").digest()
    control_pub = envelope.pubkey_of_seed(control_seed)
    binding = {
        "run_genesis_id": hashlib.sha256(b"rg-defer").hexdigest()[:32],
        "run_id": hashlib.sha256(b"ri-defer").hexdigest()[:32],
        "lineage_id": hashlib.sha256(b"li-defer").hexdigest()[:32],
    }
    m0 = build_stage_manifest(
        canon_root, stage="S1", target_stage_tokens=16384,
        member_filter=["fwhq_sel"], val_contracts={"val_mix_s1": vc},
        seal_block_merkle=True, merkle_cache_dir=cidx_dir,
        allow_planned_late_reservation=False,
    )
    m0_env = sign_canon_manifest(m0, binding=binding, seed=control_seed)
    ro = _make_v1_canon_run_object(
        binding, control_pub, m0_env, m0,
        urls=["https://127.0.0.1:9999"], tls_sha256=b"\x00" * 32,
        blocks_per_grant=1, corrupt_threshold=1,
    )
    ms = CanonManifestStore(m0_env, control_pub, ro, require_initial_pin=True, canon_root=canon_root, cidx_cache_dir=cidx_dir)

    issue_calls = {"count": 0}
    perm_state = {"reason": "opening_not_training"}

    def _fake_transport(method: str, body: dict):
        if method == "Issue":
            issue_calls["count"] += 1
        return types.SimpleNamespace(ok=False, status=D.RETRY_UNAVAILABLE, body={})

    inputs = types.SimpleNamespace(
        participant_id=hashlib.sha256(b"p-defer").hexdigest(),
        incarnation=1,
        run_object=ro,
        manifest=ms,
        transport=_fake_transport,
        lookup_range=lambda _rid: None,
        control_pubkey=control_pub,
        sign_canon_http=None,
        permission_source=lambda: perm_state["reason"],
    )
    stream = CanonFleetStream.from_rank(
        inputs,
        state_path=tmp_path / "grants.cbor",
        batch_rows=1,
    )
    try:
        # Even after waiting, producer must NOT have started or called Issue before pull()
        time.sleep(0.3)
        assert issue_calls["count"] == 0, f"expected 0 Issue calls before pull(), got {issue_calls['count']}"

        # Calling pull() while permission_source() still returns a hold reason must STILL not issue
        assert stream.pull(timeout_s=0.3) is None
        assert issue_calls["count"] == 0, f"expected 0 Issue calls while permission held, got {issue_calls['count']}"

        # Once permission is granted (TRAINING), producer attempts Issue
        perm_state["reason"] = None
        deadline = time.monotonic() + 5.0
        while issue_calls["count"] == 0 and time.monotonic() < deadline:
            time.sleep(0.05)
        assert issue_calls["count"] >= 1
    finally:
        stream.close()


def test_canon_stream_cross_block_document_layout_validates_all_block_sizes(tmp_path: Path):
    """Regression: _pack_one_batch must mask terminal block-boundary tokens so
    DocumentLayout.from_lengths validates across exact multiples (32768), non-multiples
    (30000, 4097), and grant-end padding without RECORD_REJECTED.
    """
    from mesh.data.canon_stream import _FetchedBlock

    canon_root = tmp_path / "canon"
    val_dir = tmp_path / "val"
    cidx_dir = tmp_path / "cidx"
    _write_synthetic_member(canon_root, "fwhq_sel", n_blocks=2, tokens_per_block=8192, lane="web", domain="web", seed_offset=61)
    vc = _make_val_artifact(val_dir, "val_mix_s1", n_windows=2, seq_len=4096)
    control_seed = hashlib.sha256(b"ctrl-docmask").digest()
    control_pub = envelope.pubkey_of_seed(control_seed)
    binding = {
        "run_genesis_id": hashlib.sha256(b"rg-docmask").hexdigest()[:32],
        "run_id": hashlib.sha256(b"ri-docmask").hexdigest()[:32],
        "lineage_id": hashlib.sha256(b"li-docmask").hexdigest()[:32],
    }
    m0 = build_stage_manifest(
        canon_root, stage="S1", target_stage_tokens=16384,
        member_filter=["fwhq_sel"], val_contracts={"val_mix_s1": vc},
        seal_block_merkle=True, merkle_cache_dir=cidx_dir,
        allow_planned_late_reservation=False,
    )
    m0_env = sign_canon_manifest(m0, binding=binding, seed=control_seed)
    ro = _make_v1_canon_run_object(
        binding, control_pub, m0_env, m0,
        urls=["https://127.0.0.1:9999"], tls_sha256=b"\x00" * 32,
        blocks_per_grant=2, corrupt_threshold=1,
    )
    ms = CanonManifestStore(m0_env, control_pub, ro, require_initial_pin=True, canon_root=canon_root, cidx_cache_dir=cidx_dir)
    dummy_http = CanonHttpClient(["https://127.0.0.1:9999"])
    dummy_client = TrainerDataClient(
        hashlib.sha256(b"p-docmask").hexdigest(), 1, ro, ms,
        lambda _m, _b: None, lookup_range=lambda _r: None,
        state_path=tmp_path / "grants-docmask.cbor",
    )
    stream = CanonFleetStream(
        participant_id=hashlib.sha256(b"p-docmask").hexdigest(),
        incarnation=1,
        run_object=ro,
        manifest_store=ms,
        client=dummy_client,
        http_client=dummy_http,
        control_pubkey=control_pub,
        batch_rows=1,
        seq_len=4096,
        start_immediately=False,
    )
    try:
        rng = np.random.default_rng(1234)
        # Mix exact-multiple (8192), non-multiple (5000 with non-EOS last token), and 4097-token blocks
        # in the SAME range_id, then terminate range (triggers grant-end padding).
        blocks = []
        for idx, ntok in enumerate((8192, 5000, 4097)):
            toks = rng.integers(10, 500, size=ntok, dtype="<u4")
            toks[1000] = PRODUCTION_EOS
            if idx == 0:
                toks[-1] = PRODUCTION_EOS
            blocks.append(
                _FetchedBlock(
                    range_id="a" * 32,
                    part_idx=idx,
                    part_tokens=ntok,
                    member="fwhq_sel",
                    plan_domain="web",
                    epoch=0,
                    rank=idx,
                    block_idx=idx,
                    tokens=toks,
                    doc_boundaries=[1001, ntok - 1001],
                    fetch_s=0.001,
                    wire_bytes=ntok,
                    url_used="https://127.0.0.1:9999",
                )
            )
        blk_iter = iter(blocks)
        stream._part_queue.extend({"range_id": "a" * 32, "part": i} for i in range(len(blocks)))
        def _next(*, required_range_id=None):
            # As the real method: with required_range_id (a batch being packed) never cross into another grant.
            if not stream._part_queue:
                return None
            if required_range_id is not None and stream._part_queue[0]["range_id"] != required_range_id:
                return None
            stream._part_queue.popleft()
            return next(blk_iter), 0
        stream._next_verified_block = _next  # type: ignore[method-assign]

        batches = []
        while True:
            try:
                prep = stream._pack_one_batch()
            except StopIteration:
                break
            if prep is None:
                break
            stream._inflight[prep.batch.batch_id] = prep
            stream._last_pulled = prep
            # Real Spark DocumentLayout validator — must accept EVERY batch with zero RECORD_REJECTED!
            layout = stream.spark_documents(prep.batch)
            assert layout.batch_id == prep.batch.batch_id
            assert prep.batch.actual_tokens > 0
            batches.append(prep.batch)
        assert len(batches) >= 4
    finally:
        stream.close()
