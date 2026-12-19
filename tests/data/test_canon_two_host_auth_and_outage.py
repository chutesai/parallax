"""Failing-first tests for Item 1 (B1): two-host replica auth, etcd outage 503, and resilient client failover/retry."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import socket
import time

import pytest

from mesh.control import schema as S
from mesh.data.canon_authority_state import CanonManifestStore
from mesh.data.canon_schedule import build_stage_manifest, seam_safe_epoch_block
from mesh.data.canon_server import (
    CanonAsyncServer,
    CanonReplicaStore,
    FleetMemberAuthenticator,
    generate_self_signed_tls,
    serve_canon,
    serve_canon_replica,
)
from mesh.data.canon_stream import (
    CanonBlockHttpError,
    CanonFleetStream,
    CanonHttpClient,
)
from mesh.data.canon_trust import (
    build_run_canon_policy,
    sign_block_http_request,
    sign_canon_manifest,
)
from mesh.data.trainer import TrainerDataClient
from mesh.wire import envelope, ids
from mesh.wire.status import DynError, DynStatus as D

from tests.data.test_canon_dataserve import (
    _make_val_artifact,
    _write_synthetic_member,
)


def _setup_corpus(tmp_path: Path):
    canon_root = tmp_path / "canon_root"
    canon_root.mkdir()
    _write_synthetic_member(canon_root, "fwhq_sel", n_blocks=16, tokens_per_block=8192, lane="web", domain="web", seed_offset=1)
    _write_synthetic_member(canon_root, "owm", n_blocks=16, tokens_per_block=8192, lane="math", domain="math", seed_offset=2)
    val_dir = tmp_path / "val"
    val_dir.mkdir()
    vc = _make_val_artifact(val_dir, "val_mix_s1", n_windows=2, seq_len=4096)
    cidx_dir = tmp_path / "cidx"
    cidx_dir.mkdir()

    manifest = build_stage_manifest(
        canon_root,
        stage="S1",
        target_stage_tokens=500_000,
        member_filter=["fwhq_sel", "owm"],
        val_contracts={"val_mix_s1": vc},
        seal_block_merkle=True,
        merkle_cache_dir=cidx_dir,
        allow_planned_late_reservation=False,
    )
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    control_seed = hashlib.sha256(b"item1-control-seed").digest()
    control_pub = envelope.pubkey_of_seed(control_seed)
    binding = {
        "run_genesis_id": "a" * 32,
        "run_id": "b" * 32,
        "lineage_id": "c" * 32,
    }
    signed_env = sign_canon_manifest(manifest, binding=binding, seed=control_seed)
    signed_path = tmp_path / "canon-manifest.cbor"
    signed_path.write_bytes(signed_env)

    cert, key, tls_sha = generate_self_signed_tls(tmp_path / "tls")
    return {
        "canon_root": canon_root,
        "val_dir": val_dir,
        "cidx_dir": cidx_dir,
        "manifest": manifest,
        "manifest_path": manifest_path,
        "signed_env": signed_env,
        "signed_path": signed_path,
        "control_pub": control_pub,
        "cert": cert,
        "key": key,
        "tls_sha": tls_sha,
        "binding": binding,
    }


def _signer_for(seed: bytes, binding: dict, inc: int = 1):
    def _sign(method: str, path: str) -> dict[str, str]:
        return sign_block_http_request(
            method=method,
            path=path,
            node_seed=seed,
            incarnation=inc,
            binding=binding,
            timestamp_ms=int(time.time() * 1000),
            nonce=os.urandom(12).hex(),
        )
    return _sign


class _SimpleGrantClient:
    """Minimal deterministic grant provider for unit-testing CanonFleetStream resilience."""

    def __init__(self, manifest: dict, run_genesis_id: str, blocks_per_grant: int = 2):
        self._manifest = manifest
        self._gen = run_genesis_id
        self._bpg = blocks_per_grant
        self._rank = 0
        self._gid = 0
        self._member = manifest["members"][0]
        self.state = {"ranges": {}, "pending": [], "completed_total": 0}
        self.corrupt_calls: list[tuple[str, int, str]] = []

    def issue(self) -> dict:
        self._gid += 1
        rid = f"{self._gid:032x}"
        items = []
        tb = int(self._member["train_blocks"])
        mname = str(self._member["member"])
        for _ in range(self._bpg):
            rank = self._rank
            self._rank += 1
            bidx = seam_safe_epoch_block(self._gen, mname, tb, 0, rank % tb)
            items.append({
                "member": mname,
                "epoch": 0,
                "rank": rank % tb,
                "block_idx": bidx,
                "tokens": 8192,
                "manifest_revision": int(self._manifest["revision"]),
            })
        grant = {"range_id": rid, "items": items}
        self.state["ranges"][rid] = {"grant": grant, "completed": [], "started": []}
        return grant

    def parts(self, grant: dict, *, allow_resume_started: bool = False):
        return [(idx, item, int(item["tokens"])) for idx, item in enumerate(grant["items"])]

    def record_completed(self, rid: str, pidx: int, ptoks: int) -> None:
        self.state["completed_total"] += 1

    def flush(self) -> None:
        pass

    def report_corrupt(self, rid: str, part: int, reason: str = "") -> None:
        self.corrupt_calls.append((rid, part, reason))


def test_replica_without_etcd_authenticates_via_origin_upstream(tmp_path: Path):
    """Two-host layout (B1): replica on spark-1 has no etcd access and authenticates clients via origin."""
    env = _setup_corpus(tmp_path)
    node_seed = os.urandom(32)
    node_pub = envelope.pubkey_of_seed(node_seed)
    node_pid = ids.participant_id(node_pub)

    replica_seed = os.urandom(32)
    replica_pub = envelope.pubkey_of_seed(replica_seed)
    replica_pid = ids.participant_id(replica_pub)

    rogue_seed = os.urandom(32)

    admitted = {(node_pid, 1): node_pub}
    origin_auth = FleetMemberAuthenticator(
        binding=env["binding"],
        pubkey_lookup=lambda p, i: admitted.get((p, i)),
        extra_allowed={(replica_pid, 1): replica_pub},
        cache_ttl_s=1.0,
    )
    origin = serve_canon(
        env["canon_root"],
        env["manifest_path"],
        signed_manifest_path=env["signed_path"],
        control_pubkey=env["control_pub"],
        val_dir=env["val_dir"],
        cidx_cache_dir=env["cidx_dir"],
        host="127.0.0.1",
        port=0,
        authenticator=origin_auth,
        tls_cert=env["cert"],
        tls_key=env["key"],
    )
    oh, op = origin.start_background()
    origin_url = f"https://{oh}:{op}"

    # Replica has NO etcd access (simulating spark-1 where spark-0's etcd is loopback-only)
    rep_store = CanonReplicaStore(
        origin_url,
        tmp_path / "replica_cache",
        auth_signer=_signer_for(replica_seed, env["binding"]),
        upstream_tls_sha256=env["tls_sha"],
    )
    assert hasattr(rep_store, "lookup_member_pubkey"), "CanonReplicaStore must expose lookup_member_pubkey for upstream auth"
    rep_auth = FleetMemberAuthenticator(
        binding=env["binding"],
        upstream_auth_lookup=rep_store.lookup_member_pubkey,
        cache_ttl_s=1.0,
    )
    replica = CanonAsyncServer(
        "127.0.0.1",
        0,
        rep_store,
        authenticator=rep_auth,
        ssl_context=origin.ssl_context,
    )
    rh, rp = replica.start_background()
    rep_url = f"https://{rh}:{rp}"

    try:
        # 1. Admitted learner fetches via replica (NO etcd on replica!) -> HTTP 200
        cli = CanonHttpClient([rep_url], auth_signer=_signer_for(node_seed, env["binding"]), tls_cert_sha256=env["tls_sha"])
        st, _hdrs, body, used = cli.get("/v1/block/fwhq_sel/0")
        assert st == 200 and used == rep_url and len(body) > 100

        # 2. Rogue identity is still rejected by replica with 401
        rogue_cli = CanonHttpClient([rep_url], auth_signer=_signer_for(rogue_seed, env["binding"]), tls_cert_sha256=env["tls_sha"])
        with pytest.raises(DynError) as exc_rogue:
            rogue_cli.get("/v1/block/fwhq_sel/0")
        assert exc_rogue.value.status == D.REFUSED_AUTH

        # 3. Normal learner cannot directly query origin's internal /v1/auth/member endpoint (403)
        learner_origin = CanonHttpClient([origin_url], auth_signer=_signer_for(node_seed, env["binding"]), tls_cert_sha256=env["tls_sha"])
        st_direct, _, _ = learner_origin._request_one_url(0, f"/v1/auth/member/{node_pid}/1")
        assert st_direct == 403
    finally:
        replica.server_close()
        origin.server_close()


def test_etcd_outage_returns_503_not_401_and_never_caches_negative(tmp_path: Path):
    """Unreachable etcd (e.g. 30s etcd block) must return HTTP 503 (never 401) on origin and replica."""
    env = _setup_corpus(tmp_path)
    node_seed = os.urandom(32)
    node_pub = envelope.pubkey_of_seed(node_seed)
    node_pid = ids.participant_id(node_pub)
    replica_seed = os.urandom(32)
    replica_pub = envelope.pubkey_of_seed(replica_seed)
    replica_pid = ids.participant_id(replica_pub)

    # First verify real _lookup_etcd against a closed port raises RETRY_UNAVAILABLE (not returns None!)
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    dead_port = sock.getsockname()[1]
    sock.close()
    dead_etcd_auth = FleetMemberAuthenticator(
        binding=env["binding"],
        etcd_endpoints=[f"http://127.0.0.1:{dead_port}"],
        run_id=env["binding"]["run_id"],
        cache_ttl_s=0.1,
    )
    with pytest.raises(DynError) as exc_dead:
        dead_etcd_auth.lookup_pubkey(node_pid, 1)
    assert exc_dead.value.status == D.RETRY_UNAVAILABLE

    # Now test origin + replica HTTP 503 propagation and recovery
    etcd_state = {"down": False}

    def _lookup(p: str, i: int) -> bytes | None:
        if etcd_state["down"]:
            raise DynError(D.RETRY_UNAVAILABLE, "simulated etcd outage")
        if p == node_pid and i == 1:
            return node_pub
        return None

    origin_auth = FleetMemberAuthenticator(
        binding=env["binding"],
        pubkey_lookup=_lookup,
        extra_allowed={(replica_pid, 1): replica_pub},
        cache_ttl_s=0.1,
    )
    origin = serve_canon(
        env["canon_root"],
        env["manifest_path"],
        signed_manifest_path=env["signed_path"],
        control_pubkey=env["control_pub"],
        val_dir=env["val_dir"],
        cidx_cache_dir=env["cidx_dir"],
        host="127.0.0.1",
        port=0,
        authenticator=origin_auth,
        tls_cert=env["cert"],
        tls_key=env["key"],
    )
    oh, op = origin.start_background()
    origin_url = f"https://{oh}:{op}"

    rep_store = CanonReplicaStore(
        origin_url,
        tmp_path / "replica_cache",
        auth_signer=_signer_for(replica_seed, env["binding"]),
        upstream_tls_sha256=env["tls_sha"],
    )
    rep_auth = FleetMemberAuthenticator(
        binding=env["binding"],
        upstream_auth_lookup=rep_store.lookup_member_pubkey,
        cache_ttl_s=0.1,
    )
    replica = CanonAsyncServer("127.0.0.1", 0, rep_store, authenticator=rep_auth, ssl_context=origin.ssl_context)
    rh, rp = replica.start_background()
    rep_url = f"https://{rh}:{rp}"

    try:
        cli_origin = CanonHttpClient([origin_url], auth_signer=_signer_for(node_seed, env["binding"]), tls_cert_sha256=env["tls_sha"])
        cli_rep = CanonHttpClient([rep_url], auth_signer=_signer_for(node_seed, env["binding"]), tls_cert_sha256=env["tls_sha"])

        st, _, _, _ = cli_origin.get("/v1/block/fwhq_sel/0")
        assert st == 200

        etcd_state["down"] = True
        time.sleep(0.15)

        with pytest.raises(CanonBlockHttpError) as exc_o:
            cli_origin.get("/v1/block/fwhq_sel/1")
        assert "503" in str(exc_o.value)

        with pytest.raises(CanonBlockHttpError) as exc_r:
            cli_rep.get("/v1/block/fwhq_sel/1")
        assert "503" in str(exc_r.value)

        # Recover etcd -> both immediately serve 200 again
        etcd_state["down"] = False
        st2, _, _, _ = cli_origin.get("/v1/block/fwhq_sel/1")
        assert st2 == 200
        st3, _, _, _ = cli_rep.get("/v1/block/fwhq_sel/2")
        assert st3 == 200
    finally:
        replica.server_close()
        origin.server_close()


def test_client_failover_on_replica_401_and_outage_stall_resume(tmp_path: Path):
    """Replica returning 401 fails over to origin; full outage stalls safely and resumes without killing learner."""
    env = _setup_corpus(tmp_path)
    node_seed = os.urandom(32)
    node_pub = envelope.pubkey_of_seed(node_seed)
    node_pid = ids.participant_id(node_pub)

    admitted = {(node_pid, 1): node_pub}
    origin_auth = FleetMemberAuthenticator(
        binding=env["binding"],
        pubkey_lookup=lambda p, i: admitted.get((p, i)),
        cache_ttl_s=0.1,
    )
    origin = serve_canon(
        env["canon_root"],
        env["manifest_path"],
        signed_manifest_path=env["signed_path"],
        control_pubkey=env["control_pub"],
        val_dir=env["val_dir"],
        cidx_cache_dir=env["cidx_dir"],
        host="127.0.0.1",
        port=0,
        authenticator=origin_auth,
        tls_cert=env["cert"],
        tls_key=env["key"],
    )
    oh, op = origin.start_background()
    origin_url = f"https://{oh}:{op}"

    # Broken replica that ALWAYS rejects auth (401) simulating unpatched spark-1 replica unable to reach etcd
    broken_auth = FleetMemberAuthenticator(
        binding=env["binding"],
        pubkey_lookup=lambda p, i: None,
        cache_ttl_s=0.1,
    )
    broken_rep = serve_canon_replica(
        origin_url,
        tmp_path / "broken_rep_cache",
        host="127.0.0.1",
        port=0,
        authenticator=broken_auth,
        upstream_tls_sha256=env["tls_sha"],
        tls_cert=env["cert"],
        tls_key=env["key"],
    )
    brh, brp = broken_rep.start_background()
    broken_rep_url = f"https://{brh}:{brp}"

    pol = build_run_canon_policy(
        signed_manifest_env=env["signed_env"],
        manifest=env["manifest"],
        block_server_urls=[broken_rep_url, origin_url],
        server_tls_sha256=env["tls_sha"],
        blocks_per_grant=2,
    )
    ro = {
        **env["binding"],
        "v": 2,
        "execution_profile": "production",
        "data_source": S.DATA_SOURCE_CANON_SERVER,
        "canon_corpus": pol,
    }
    ms = CanonManifestStore(env["signed_env"], env["control_pub"], ro, require_initial_pin=True)

    try:
        # 1. Direct CanonHttpClient.get MUST fail over from 401 replica to healthy origin!
        http = CanonHttpClient(
            [broken_rep_url, origin_url],
            auth_signer=_signer_for(node_seed, env["binding"]),
            tls_cert_sha256=env["tls_sha"],
            timeout_s=3.0,
            failover_cooldown_s=60.0,
        )
        st, _, _, used = http.get("/v1/manifest.cbor")
        assert st == 200
        assert used == origin_url
        assert http.failover_events >= 1

        # 2. CanonFleetStream with broken replica FIRST must fail over to origin and train cleanly
        http2 = CanonHttpClient(
            [broken_rep_url, origin_url],
            auth_signer=_signer_for(node_seed, env["binding"]),
            tls_cert_sha256=env["tls_sha"],
            timeout_s=3.0,
            failover_cooldown_s=60.0,
        )
        gclient = _SimpleGrantClient(env["manifest"], env["binding"]["run_genesis_id"], blocks_per_grant=2)
        stream = CanonFleetStream(
            participant_id=node_pid,
            incarnation=1,
            run_object=ro,
            manifest_store=ms,
            client=gclient,
            http_client=http2,
            control_pubkey=env["control_pub"],
            batch_rows=1,
            seq_len=4096,
            cursor_path=tmp_path / "cursor.json",
            prefetch_blocks=1,
        )
        try:
            b1 = None
            deadline = time.monotonic() + 10.0
            while b1 is None and time.monotonic() < deadline:
                b1 = stream.pull(timeout_s=0.2)
            assert b1 is not None
            stream.note_trained(b1)
            assert http2.failover_events >= 1
            assert stream.corrupt_reports == 0

            # 3. Now simulate ALL servers returning 401 (transient auth outage) -> stream stalls safely, NEVER dies!
            orig_lookup = origin_auth._pubkey_lookup
            origin_auth._pubkey_lookup = lambda p, i: None
            origin_auth._member_cache.clear()

            stall_seen = False
            t_start = time.monotonic()
            while time.monotonic() - t_start < 5.0:
                b = stream.pull(timeout_s=0.2)
                if b is not None:
                    stream.note_trained(b)
                elif stream.outage_retries > 0:
                    stall_seen = True
                    break
            assert stall_seen, "expected stream to enter safe outage retry stall on 401"
            assert stream._fault is None, f"401 must NOT fault producer: {stream._fault}"
            assert stream.corrupt_reports == 0, "401 must NOT report block corruption"

            # 4. Restore origin auth -> stream recovers and produces more verified batches!
            origin_auth._pubkey_lookup = orig_lookup
            origin_auth._member_cache.clear()

            recovered_batch = None
            deadline2 = time.monotonic() + 10.0
            while recovered_batch is None and time.monotonic() < deadline2:
                recovered_batch = stream.pull(timeout_s=0.2)
            assert recovered_batch is not None
            stream.note_trained(recovered_batch)
            assert stream._fault is None
            assert stream.corrupt_reports == 0
            assert len(gclient.corrupt_calls) == 0
        finally:
            stream.close()
    finally:
        broken_rep.server_close()
        origin.server_close()
