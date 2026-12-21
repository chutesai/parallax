"""Tests for client-selectable canon replicas, sticky failover on primary SIGKILL, and server capacity."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import signal
import time

import pytest

from mesh.control import schema as S
from mesh.data.canon_authority_state import CanonManifestStore
from mesh.data.canon_schedule import build_stage_manifest
from mesh.data.canon_server import (
    FleetMemberAuthenticator,
    generate_self_signed_tls,
    parse_block_frame,
    serve_canon,
)
from mesh.data.canon_stream import CanonFleetStream, CanonHttpClient
from mesh.data.canon_trust import (
    sign_block_http_request,
    sign_canon_manifest,
    verify_block_commitment,
)
from mesh.data.canon_zstd import decompress as zstd_decompress
from mesh.data.trainer import TrainerDataClient
from mesh.wire import envelope, ids
from mesh.wire.status import DynError, DynStatus as D
from tests.data.test_canon_dataserve import (
    _LocalDataAuthorityTransport,
    _bootstrap_etcd_authority,
    _find_etcd_bin,
    _make_v1_canon_run_object,
    _make_val_artifact,
    _write_synthetic_member,
)


def _run_canon_server_proc(
    canon_root_str: str,
    manifest_json_str: str,
    signed_manifest_str: str,
    control_pub: bytes,
    val_dir_str: str,
    cidx_dir_str: str,
    tls_cert_str: str,
    tls_key_str: str,
    binding: dict,
    admitted_pairs: list[tuple[str, int, bytes]],
    ready_file_str: str,
    io_workers: int = 8,
) -> None:
    admitted = {(p, i): pub for p, i, pub in admitted_pairs}
    auth = FleetMemberAuthenticator(binding=binding, pubkey_lookup=lambda p, i: admitted.get((p, i)))
    srv = serve_canon(
        Path(canon_root_str),
        Path(manifest_json_str),
        signed_manifest_path=Path(signed_manifest_str),
        control_pubkey=control_pub,
        val_dir=Path(val_dir_str),
        cidx_cache_dir=Path(cidx_dir_str),
        host="127.0.0.1",
        port=0,
        authenticator=auth,
        tls_cert=Path(tls_cert_str),
        tls_key=Path(tls_key_str),
        io_workers=io_workers,
    )
    host, port = srv.start_background()
    Path(ready_file_str).write_text(json.dumps({"host": host, "port": port, "pid": os.getpid()}), encoding="utf-8")
    try:
        while True:
            time.sleep(0.5)
    finally:
        srv.server_close()


def test_client_replica_selection_enforces_signed_allowlist():
    """Clients can select a replica by index or URL, and unsigned URLs are refused fail-closed."""
    urls = ["https://127.0.0.1:9600", "https://127.0.0.1:9601", "https://127.0.0.1:9602"]
    cli = CanonHttpClient(urls, preferred_replica=1)
    assert cli.preferred_url == urls[1]
    assert cli.ordered_indices() == [1, 2, 0]

    assert cli.select_replica("https://127.0.0.1:9602/") == urls[2]
    assert cli.ordered_indices() == [2, 0, 1]

    assert cli.select_replica("0") == urls[0]
    assert cli.ordered_indices() == [0, 1, 2]

    with pytest.raises(DynError) as exc_bad_url:
        cli.select_replica("https://evil.example.com:9600")
    assert exc_bad_url.value.status == D.REFUSED_POLICY

    with pytest.raises(DynError) as exc_bad_idx:
        cli.select_replica(99)
    assert exc_bad_idx.value.status == D.REFUSED_POLICY


def test_live_primary_sigkill_failover_and_capacity(tmp_path: Path):
    """Kill the primary canon server subprocess with SIGKILL mid-run: client fails over
    automatically to the selected replica with zero dropped blocks, zero fencing, and
    sticky routing away from the dead primary.
    """
    etcd_bin = _find_etcd_bin()
    if etcd_bin is None:
        pytest.skip("etcd binary not available")

    canon_root = tmp_path / "canon"
    val_dir = tmp_path / "val"
    cidx_dir = tmp_path / "cidx"
    _write_synthetic_member(canon_root, "fwhq_sel", n_blocks=16, tokens_per_block=8192, lane="web", domain="web", seed_offset=31)
    _write_synthetic_member(canon_root, "stackv3_hyg", n_blocks=16, tokens_per_block=8192, lane="code", domain="code", seed_offset=32)
    vc = _make_val_artifact(val_dir, "val_mix_s1", n_windows=2, seq_len=4096)

    control_seed = hashlib.sha256(b"ctrl-failover").digest()
    control_pub = envelope.pubkey_of_seed(control_seed)
    binding = {
        "run_genesis_id": hashlib.sha256(b"rg-failover").hexdigest()[:32],
        "run_id": hashlib.sha256(b"ri-failover").hexdigest()[:32],
        "lineage_id": hashlib.sha256(b"li-failover").hexdigest()[:32],
    }
    m0 = build_stage_manifest(
        canon_root,
        stage="S1",
        target_stage_tokens=600_000,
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
    node_seed = hashlib.sha256(b"node-failover").digest()
    node_pub = envelope.pubkey_of_seed(node_seed)
    node_pid = ids.participant_id(node_pub)
    admitted = [(node_pid, 1, node_pub)]

    ctx = mp.get_context("spawn")
    ready_p = tmp_path / "primary_ready.json"
    ready_r = tmp_path / "replica_ready.json"
    proc_primary = ctx.Process(
        target=_run_canon_server_proc,
        args=(
            str(canon_root), str(m_json), str(m_cbor), control_pub,
            str(val_dir), str(cidx_dir), str(cert), str(key),
            binding, admitted, str(ready_p), 8,
        ),
    )
    proc_replica = ctx.Process(
        target=_run_canon_server_proc,
        args=(
            str(canon_root), str(m_json), str(m_cbor), control_pub,
            str(val_dir), str(cidx_dir), str(cert), str(key),
            binding, admitted, str(ready_r), 8,
        ),
    )
    proc_primary.start()
    proc_replica.start()
    elec = None
    stream = None
    table = None
    try:
        for rf, pr in ((ready_p, proc_primary), (ready_r, proc_replica)):
            dl = time.monotonic() + 20.0
            while not rf.is_file() and time.monotonic() < dl:
                assert pr.is_alive(), f"server exited early: {pr.exitcode}"
                time.sleep(0.05)
            assert rf.is_file(), f"server did not start: {rf}"
        p_info = json.loads(ready_p.read_text(encoding="utf-8"))
        r_info = json.loads(ready_r.read_text(encoding="utf-8"))
        primary_url = f"https://{p_info['host']}:{p_info['port']}"
        replica_url = f"https://{r_info['host']}:{r_info['port']}"

        ro = _make_v1_canon_run_object(
            binding, control_pub, m0_env, m0,
            urls=[primary_url, replica_url], tls_sha256=tls_sha,
            blocks_per_grant=1, corrupt_threshold=1,
        )
        ms = CanonManifestStore(m0_env, control_pub, ro, require_initial_pin=True, canon_root=canon_root, cidx_cache_dir=cidx_dir)
        table, _etcd, _store, _pg, _pm, elect_leader = _bootstrap_etcd_authority(
            tmp_path, etcd_bin, ro, control_seed, ms,
            [(node_pid, 1, node_pub)],
            canon_root=canon_root, cidx_cache_dir=cidx_dir,
        )
        elec, auth = elect_leader("relay-failover")
        auth_ref = [auth]

        def _sign(method: str, path: str) -> dict[str, str]:
            return sign_block_http_request(
                method=method, path=path, node_seed=node_seed, incarnation=1,
                binding=binding, timestamp_ms=int(time.time() * 1000), nonce=os.urandom(8).hex(),
            )

        # Client explicitly selects primary_url first
        http = CanonHttpClient(
            [primary_url, replica_url],
            auth_signer=_sign,
            tls_cert_sha256=tls_sha,
            timeout_s=3.0,
            preferred_replica=primary_url,
            failover_cooldown_s=30.0,
        )
        tr = _LocalDataAuthorityTransport(auth_ref, node_pid, 1)
        client = TrainerDataClient(
            node_pid, 1, ro, ms, tr,
            lookup_range=lambda rid: auth_ref[0].lookup_range(rid),
            state_path=tmp_path / "grants-failover.cbor",
        )
        stream = CanonFleetStream(
            participant_id=node_pid, incarnation=1, run_object=ro, manifest_store=ms,
            client=client, http_client=http, control_pubkey=control_pub,
            batch_rows=1, seq_len=4096, prefetch_blocks=1, prefetch_batches=1,
        )

        # Train 4 batches from primary
        for _ in range(4):
            b = None
            for _ in range(60):
                b = stream.pull(timeout_s=0.25)
                if b is not None:
                    break
            assert b is not None
            stream.note_trained(b)
        assert http.requests_by_url[primary_url] >= 2
        assert http.requests_by_url[replica_url] == 0

        # Real SIGKILL of primary server process mid-run!
        os.kill(proc_primary.pid, signal.SIGKILL)
        proc_primary.join(timeout=5.0)
        assert proc_primary.exitcode == -signal.SIGKILL

        # Continue training 6 more batches seamlessly -> MUST fail over to replica!
        for _ in range(6):
            b = None
            for _ in range(80):
                b = stream.pull(timeout_s=0.25)
                if b is not None:
                    break
            assert b is not None, "stream stalled after primary SIGKILL"
            stream.note_trained(b)

        assert http.failover_events >= 1
        assert http.preferred_url == replica_url
        assert http.requests_by_url[replica_url] >= 3
        assert client.state["fence_id"] is None

        # Quick multi-client concurrency check on live replica (32 concurrent real clients, full crypto verify)
        members_by_name = {m["member"]: m for m in m0["members"]}

        def _fetch_verified(cid: int) -> int:
            c = CanonHttpClient([replica_url], auth_signer=_sign, tls_cert_sha256=tls_sha, timeout_s=10.0)
            try:
                mname = "fwhq_sel" if cid % 2 == 0 else "stackv3_hyg"
                bidx = cid % 16
                st, _h, raw_frame, _u = c.get(f"/v1/block/{mname}/{bidx}")
                assert st == 200
                ntok, sha, bcls, _e, ew, zv, proof, end = parse_block_frame(raw_frame, 0)
                assert end == len(raw_frame)
                toks = zstd_decompress(bytes(zv), expected_size=ntok * 4)
                verify_block_commitment(
                    member_row=members_by_name[mname],
                    block_idx=bidx, blk_ntok=ntok, blk_sha256=sha, blk_class=bcls,
                    entries_wire=ew, raw_tokens=toks, proof_obj=proof,
                    control_pubkey=control_pub, run_object=ro,
                )
                return ntok
            finally:
                c.close()

        t0 = time.monotonic()
        with ThreadPoolExecutor(max_workers=32) as pool:
            tok_counts = list(pool.map(_fetch_verified, range(64)))
        elapsed = max(1e-6, time.monotonic() - t0)
        agg_tok_s = sum(tok_counts) / elapsed
        assert len(tok_counts) == 64
        # Must exceed review ceiling (117,958 tok/s = 39-59 nodes) by a wide margin
        assert agg_tok_s > 300_000, f"unexpectedly low server throughput: {agg_tok_s:.1f} tok/s"
    finally:
        if stream is not None:
            stream.close()
        if elec is not None:
            elec[1].keeper.stop(revoke=True)
        for pr in (proc_primary, proc_replica):
            if pr.is_alive():
                pr.terminate()
                pr.join(timeout=5.0)
                if pr.is_alive():
                    os.kill(pr.pid, signal.SIGKILL)
        if table is not None:
            table.close()
