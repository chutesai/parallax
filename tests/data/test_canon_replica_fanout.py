"""Failing-first tests for Item 2: verified fan-out replicas, bounded resumable hot-window fill,
origin-independent auth resilience, and health-based learner failover with backpressure.
"""
from __future__ import annotations

import hashlib
import http.server
import json
import os
from pathlib import Path
import socket
import threading
import time

from nacl.signing import SigningKey
import pytest

from mesh.control import canon_corpus_policy as CCP, schema as S
from mesh.data.canon_schedule import build_stage_manifest
from mesh.data.canon_server import (
    CanonAsyncServer,
    CanonReplicaStore,
    FleetMemberAuthenticator,
    serve_canon,
    serve_canon_replica,
)
from mesh.data.canon_stream import CanonHttpClient
from mesh.data.canon_trust import (
    sign_block_http_request,
    sign_canon_manifest,
)
from mesh.wire import ids
from mesh.wire.status import DynError, DynStatus as D
from tests.data.test_canon_dataserve import (
    _make_v1_canon_run_object,
    _make_val_artifact,
    _write_synthetic_member,
)


def _build_fixture(tmp_path: Path, *, n_blocks: int = 12, tokens_per_block: int = 4096):
    canon_root = tmp_path / "canon"
    val_dir = tmp_path / "val"
    cidx_dir = tmp_path / "cidx"
    _write_synthetic_member(canon_root, "fwhq_sel", n_blocks=n_blocks, tokens_per_block=tokens_per_block, seed_offset=1)
    _write_synthetic_member(canon_root, "owm", n_blocks=n_blocks, tokens_per_block=tokens_per_block, seed_offset=2)
    val_c = {"val_mix_s1": _make_val_artifact(val_dir, "val_mix_s1", n_windows=2)}
    manifest = build_stage_manifest(
        canon_root,
        stage="S1",
        target_stage_tokens=2 * n_blocks * tokens_per_block,
        val_contracts=val_c,
        seal_block_merkle=True,
        merkle_cache_dir=cidx_dir,
        allow_planned_late_reservation=False,
    )
    ctrl_seed = os.urandom(32)
    ctrl_pub = bytes(SigningKey(ctrl_seed).verify_key)
    binding = {"run_genesis_id": "11" * 16, "run_id": "22" * 16, "lineage_id": "33" * 16}
    signed_env = sign_canon_manifest(manifest, binding=binding, seed=ctrl_seed)
    mpath = tmp_path / "manifest.json"
    spath = tmp_path / "manifest.cbor"
    mpath.write_text(json.dumps(manifest), encoding="utf-8")
    spath.write_bytes(signed_env)
    ro = _make_v1_canon_run_object(
        binding,
        ctrl_pub,
        signed_env,
        manifest,
        urls=["http://127.0.0.1:9601", "http://127.0.0.1:9602", "http://127.0.0.1:9603"],
        blocks_per_grant=2,
    )
    return {
        "canon_root": canon_root,
        "val_dir": val_dir,
        "cidx_dir": cidx_dir,
        "manifest": manifest,
        "mpath": mpath,
        "spath": spath,
        "signed_env": signed_env,
        "ctrl_pub": ctrl_pub,
        "binding": binding,
        "ro": ro,
    }


def test_canon_corpus_policy_allows_up_to_16_replica_urls_at_default(tmp_path: Path) -> None:
    fx = _build_fixture(tmp_path, n_blocks=4)
    urls16 = [f"https://10.0.0.{i}:9601" for i in range(1, 17)]
    ro = _make_v1_canon_run_object(
        fx["binding"], fx["ctrl_pub"], fx["signed_env"], fx["manifest"], urls=urls16
    )
    assert len(ro["canon_corpus"]["block_server_urls"]) == 16
    urls17 = [f"https://10.0.0.{i}:9601" for i in range(1, 18)]
    with pytest.raises(DynError):
        _make_v1_canon_run_object(
            fx["binding"], fx["ctrl_pub"], fx["signed_env"], fx["manifest"], urls=urls17
        )


def test_replica_verifies_blocks_against_manifest_and_refuses_tampered_upstream(tmp_path: Path) -> None:
    fx = _build_fixture(tmp_path, n_blocks=6)
    origin = serve_canon(
        fx["canon_root"],
        fx["mpath"],
        signed_manifest_path=fx["spath"],
        control_pubkey=fx["ctrl_pub"],
        host="127.0.0.1",
        port=0,
        val_dir=fx["val_dir"],
        cidx_cache_dir=fx["cidx_dir"],
        io_workers=2,
    )
    host, port = origin.start_background()
    origin_url = f"http://{host}:{port}"

    # Monkeypatch origin store to corrupt block 3's payload bytes (keeping valid frame length)
    orig_get = origin.store.get_block_frame

    def _tampered_get(member_name: str, block_idx: int) -> bytes:
        frame = bytearray(orig_get(member_name, block_idx))
        if member_name == "fwhq_sel" and block_idx == 3:
            frame[-10] ^= 0xFF
        return bytes(frame)

    origin.store.get_block_frame = _tampered_get  # type: ignore[method-assign]

    replica = serve_canon_replica(
        origin_url,
        tmp_path / "rep_cache",
        host="127.0.0.1",
        port=0,
        io_workers=2,
        control_pubkey=fx["ctrl_pub"],
        run_object=fx["ro"],
        signed_manifest_path=fx["spath"],
    )
    rhost, rport = replica.start_background()
    rep_url = f"http://{rhost}:{rport}"
    try:
        # Good block succeeds and is verified + cached
        client = CanonHttpClient([rep_url])
        st, _h, body, _u = client.get("/v1/block/fwhq_sel/0")
        assert st == 200 and len(body) > 0
        assert replica.store.blocks_verified >= 1

        # Tampered block 3 MUST be refused by replica and NEVER cached on disk
        with pytest.raises(Exception):
            client.get("/v1/block/fwhq_sel/3")
        assert replica.store.verify_failures >= 1
        assert not (tmp_path / "rep_cache" / "blocks" / "fwhq_sel" / "3.cnbk").exists()
        client.close()
    finally:
        replica.server_close()
        origin.server_close()


def test_replica_bounded_resumable_hot_window_survives_origin_kill(tmp_path: Path) -> None:
    fx = _build_fixture(tmp_path, n_blocks=10)
    node_seed = os.urandom(32)
    node_pub = bytes(SigningKey(node_seed).verify_key)
    node_pid = ids.participant_id(node_pub)
    rep_seed = os.urandom(32)
    rep_pub = bytes(SigningKey(rep_seed).verify_key)
    rep_pid = ids.participant_id(rep_pub)

    # Origin authenticates replica + learner
    origin_auth = FleetMemberAuthenticator(
        binding=fx["binding"],
        pubkey_lookup=lambda pid, inc: node_pub if (pid, inc) == (node_pid, 1) else None,
        extra_allowed={(rep_pid, 1): rep_pub},
    )
    origin = serve_canon(
        fx["canon_root"],
        fx["mpath"],
        signed_manifest_path=fx["spath"],
        control_pubkey=fx["ctrl_pub"],
        host="127.0.0.1",
        port=0,
        val_dir=fx["val_dir"],
        cidx_cache_dir=fx["cidx_dir"],
        authenticator=origin_auth,
        io_workers=2,
    )
    ohost, oport = origin.start_background()
    origin_url = f"http://{ohost}:{oport}"

    def _sign_rep(method: str, path: str) -> dict[str, str]:
        return sign_block_http_request(
            method=method, path=path, node_seed=rep_seed, incarnation=1,
            binding=fx["binding"], timestamp_ms=int(time.time() * 1000), nonce=os.urandom(12).hex(),
        )

    def _sign_node(method: str, path: str) -> dict[str, str]:
        return sign_block_http_request(
            method=method, path=path, node_seed=node_seed, incarnation=1,
            binding=fx["binding"], timestamp_ms=int(time.time() * 1000), nonce=os.urandom(12).hex(),
        )

    cache_dir = tmp_path / "rep_hot"
    rep_store = CanonReplicaStore(
        origin_url,
        cache_dir,
        max_cache_bytes=64 * 1024 * 1024,
        auth_signer=_sign_rep,
        control_pubkey=fx["ctrl_pub"],
        run_object=fx["ro"],
        signed_manifest_path=fx["spath"],
        hot_window_blocks=4,
    )
    # 1. Bounded fill: fill 4 blocks per member (8 total, NOT all 20)
    fill1 = rep_store.fill_hot_window_once()
    assert fill1["filled"] == 8
    assert (cache_dir / "hot_window_state.json").is_file()
    up_after_fill1 = rep_store.upstream_fetches
    rep_store.close()

    # 2. Resumable restart: reopen replica on same cache_dir -> must NOT re-fetch already cached 8 blocks
    rep_store2 = CanonReplicaStore(
        origin_url,
        cache_dir,
        max_cache_bytes=64 * 1024 * 1024,
        auth_signer=_sign_rep,
        control_pubkey=fx["ctrl_pub"],
        run_object=fx["ro"],
        signed_manifest_path=fx["spath"],
        hot_window_blocks=4,
    )
    origin_blocks_before = origin.store.blocks_served
    fill2 = rep_store2.fill_hot_window_once()
    assert fill2["filled"] == 0
    assert fill2["skipped_cached"] >= 8
    assert origin.store.blocks_served == origin_blocks_before

    # Mount replica server with short cache_ttl_s=0.1s + stale_grace_s=60s to prove origin-kill auth resilience
    rep_auth = FleetMemberAuthenticator(
        binding=fx["binding"],
        upstream_auth_lookup=rep_store2.lookup_member_pubkey,
        cache_ttl_s=0.1,
        stale_grace_s=60.0,
    )
    rep_srv = CanonAsyncServer("127.0.0.1", 0, rep_store2, authenticator=rep_auth, io_workers=2)
    rhost, rport = rep_srv.start_background()
    rep_url = f"http://{rhost}:{rport}"
    try:
        client = CanonHttpClient([rep_url], auth_signer=_sign_node)
        # Prime auth + fetch one cached block while origin is up
        from mesh.data.canon_schedule import seam_safe_epoch_block
        b0 = seam_safe_epoch_block(fx["binding"]["run_genesis_id"], "fwhq_sel", 10, 0, 0)
        b1 = seam_safe_epoch_block(fx["binding"]["run_genesis_id"], "fwhq_sel", 10, 0, 1)
        st, _, body0, _ = client.get(f"/v1/block/fwhq_sel/{b0}")
        assert st == 200 and len(body0) > 0
        # Also fetch manifest once to cache it
        stm, _, mbody, _ = client.get("/v1/manifest.cbor")
        assert stm == 200 and len(mbody) > 0

        # KILL ORIGIN COMPLETELY and sleep past cache_ttl_s (0.1s)
        origin.server_close()
        time.sleep(0.2)

        # Replica MUST still authenticate learner (via stale grace) and serve cached block b1 + manifest!
        st1, _, body1, _ = client.get(f"/v1/block/fwhq_sel/{b1}")
        assert st1 == 200 and len(body1) > 0
        stm2, _, mbody2, _ = client.get("/v1/manifest.cbor")
        assert stm2 == 200 and mbody2 == mbody
        client.close()
    finally:
        rep_srv.server_close()


def test_http_client_health_routing_spread_and_backpressure() -> None:
    hits: dict[str, int] = {"slow": 0, "busy": 0, "fast": 0}
    lock = threading.Lock()

    class _Handler(http.server.BaseHTTPRequestHandler):
        role = "fast"

        def do_GET(self):
            with lock:
                hits[self.role] += 1
            if self.role == "busy":
                self.send_response(503)
                self.send_header("Retry-After", "5")
                self.send_header("X-Mesh-Backpressure", "1")
                self.send_header("Content-Length", "4")
                self.end_headers()
                self.wfile.write(b"busy")
                return
            if self.role == "slow":
                time.sleep(0.04)
            body = b"ok-data-" + self.role.encode("ascii")
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, fmt, *args):
            return

    servers = []
    urls = []
    for role in ("busy", "slow", "fast"):
        cls = type(f"H_{role}", (_Handler,), {"role": role})
        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), cls)
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        servers.append(srv)
        urls.append(f"http://127.0.0.1:{srv.server_address[1]}")

    try:
        # 1. Backpressure on url[0] (503 + Retry-After) fails over immediately when health_routing=True
        c = CanonHttpClient(urls, preferred_replica=0, health_routing=True)
        st, _, body, used = c.get("/v1/block/m/0")
        assert st == 200
        assert used in (urls[1], urls[2])
        assert c.backpressure_events >= 1
        assert c.failover_events >= 1
        # Next request should skip busy url[0] completely (cooled for >= 5s)
        busy_before = hits["busy"]
        st2, _, _, used2 = c.get("/v1/block/m/1")
        assert st2 == 200 and hits["busy"] == busy_before
        c.close()

        # 2. Deterministic spread across 3+ replicas when replica_spread=True
        starts = set()
        for i in range(12):
            ci = CanonHttpClient(urls, spread_key=f"pid-{i:04d}", replica_spread=True)
            starts.add(ci.preferred_url)
            ci.close()
        assert len(starts) == 3, f"expected spread across all 3 replicas, got {starts}"
    finally:
        for srv in servers:
            srv.shutdown()
            srv.server_close()
