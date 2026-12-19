"""Regression tests for N2: manifest refresh errors must retry with backoff & alarm, never kill producer."""
from __future__ import annotations

import hashlib
import json
import logging
import os
import time
from pathlib import Path

from mesh.data.canon_authority_state import CanonManifestStore
from mesh.data.canon_schedule import admit_members, build_stage_manifest, seam_safe_epoch_block
from mesh.data.canon_server import FleetMemberAuthenticator, generate_self_signed_tls, serve_canon
from mesh.data.canon_stream import CanonFleetStream, CanonHttpClient
from mesh.data.canon_trust import sign_block_http_request, sign_canon_manifest
from mesh.wire import envelope, ids
from tests.data.test_canon_dataserve import (
    _make_v1_canon_run_object,
    _make_val_artifact,
    _write_synthetic_member,
)


class _SingleGrantClient:
    """Minimal grant client issuing one real grant at a requested manifest revision."""

    def __init__(self, pid: str, inc: int, member: str, block_idx: int, manifest_revision: int):
        self.pid = pid
        self.inc = inc
        self.member = member
        self.block_idx = block_idx
        self.manifest_revision = manifest_revision
        self.issued = 0
        self.state = {"ranges": {}, "pending": [], "completed_total": 0}
        self.path = None

    def issue(self):
        self.issued += 1
        rid = hashlib.sha256(f"grant-{self.issued}".encode()).hexdigest()[:32]
        g = {
            "range_id": rid,
            "request_seq": self.issued,
            "visit_interval": {
                "kind": "canon_range",
                "member": self.member,
                "epoch": 0,
                "rank_start": 0,
                "rank_end": 1,
                "block_indices": [self.block_idx],
                "part_tokens": [8192],
                "manifest_revision": self.manifest_revision,
            },
        }
        self.state["ranges"][rid] = g
        return g

    def parts(self, g, allow_resume_started=True):
        vi = g["visit_interval"]
        item = {
            "member": vi["member"],
            "epoch": vi["epoch"],
            "rank": vi["rank_start"],
            "block_idx": vi["block_indices"][0],
            "manifest_revision": vi["manifest_revision"],
        }
        yield 0, item, vi["part_tokens"][0]

    def record_completed(self, rid, pidx, ptoks):
        self.state["completed_total"] += 1

    def flush(self):
        pass

    def on_fence(self, fence):
        return {"ok": True}


def _build_env(tmp_path: Path):
    canon_root = tmp_path / "canon_gen"
    cidx_dir = tmp_path / "cidx"
    val_dir = tmp_path / "val"
    _write_synthetic_member(canon_root, "fwhq_sel", n_blocks=4, tokens_per_block=8192, lane="web", domain="web", seed_offset=11)
    _write_synthetic_member(canon_root, "stackv3_hyg", n_blocks=4, tokens_per_block=8192, lane="code", domain="code", seed_offset=22)

    vc = _make_val_artifact(val_dir, "val_mix_s1", n_windows=2, seq_len=4096)
    control_seed = hashlib.sha256(b"n2-manifest-refresh-control").digest()
    control_pub = envelope.pubkey_of_seed(control_seed)
    binding = {
        "run_genesis_id": hashlib.sha256(b"rg-n2").hexdigest()[:32],
        "run_id": hashlib.sha256(b"ri-n2").hexdigest()[:32],
        "lineage_id": hashlib.sha256(b"li-n2").hexdigest()[:32],
    }
    m0 = build_stage_manifest(
        canon_root,
        stage="S1",
        target_stage_tokens=8 * 8192,
        member_filter=["fwhq_sel"],
        val_contracts={"val_mix_s1": vc},
        seal_block_merkle=True,
        merkle_cache_dir=cidx_dir,
        allow_planned_late_reservation=False,
    )
    from mesh.data.canon_trust import verify_canon_manifest

    m0_env = sign_canon_manifest(m0, binding=binding, seed=control_seed)
    m0_verified, _ = verify_canon_manifest(m0_env, control_pubkey=control_pub, run_object={"run_genesis_id": binding["run_genesis_id"], "run_id": binding["run_id"], "lineage_id": binding["lineage_id"]}, require_initial_pin=False)
    m1 = admit_members(
        m0_verified,
        canon_root,
        activate_at_clock=0,
        member_filter=["stackv3_hyg"],
        seal_block_merkle=True,
        merkle_cache_dir=cidx_dir,
        consumed_tokens={"fwhq_sel": 0},
    )
    m1_env = sign_canon_manifest(m1, binding=binding, seed=control_seed)
    assert int(m1["revision"]) == 1

    cert, key, tls_sha = generate_self_signed_tls(tmp_path / "tls", san_ips=["127.0.0.1"])
    node_seed = hashlib.sha256(b"n2-node-0").digest()
    node_pub = envelope.pubkey_of_seed(node_seed)
    node_pid = ids.participant_id(node_pub)
    auth = FleetMemberAuthenticator(binding=binding, pubkey_lookup=lambda p, i: node_pub if p == node_pid else None)

    def _sign(method: str, path: str) -> dict[str, str]:
        return sign_block_http_request(
            method=method,
            path=path,
            node_seed=node_seed,
            incarnation=1,
            binding=binding,
            timestamp_ms=int(time.time() * 1000),
            nonce=os.urandom(8).hex(),
        )

    return {
        "canon_root": canon_root,
        "cidx_dir": cidx_dir,
        "val_dir": val_dir,
        "binding": binding,
        "control_pub": control_pub,
        "m0": m0,
        "m0_env": m0_env,
        "m1": m1,
        "m1_env": m1_env,
        "cert": cert,
        "key": key,
        "tls_sha": tls_sha,
        "node_pid": node_pid,
        "auth": auth,
        "sign": _sign,
    }


def test_manifest_refresh_stale_rev_retries_with_alarm_and_recovers(tmp_path: Path, caplog):
    """When a grant requires rev=1 while the block server still serves rev=0 (which triggers
    REFUSED_STATE in verify_canon_revision), the producer MUST NOT die; it must emit an alarm,
    retry with backoff, upgrade once the server reloads rev=1, and deliver the rev=1 batch.
    """
    env = _build_env(tmp_path)
    m_json = tmp_path / "m_origin.json"
    m_cbor = tmp_path / "m_origin.cbor"
    m_json.write_text(json.dumps(env["m0"]), encoding="utf-8")
    m_cbor.write_bytes(env["m0_env"])

    srv = serve_canon(
        env["canon_root"],
        m_json,
        signed_manifest_path=m_cbor,
        control_pubkey=env["control_pub"],
        val_dir=env["val_dir"],
        cidx_cache_dir=env["cidx_dir"],
        host="127.0.0.1",
        port=0,
        authenticator=env["auth"],
        tls_cert=env["cert"],
        tls_key=env["key"],
    )
    sh, sp = srv.start_background()
    srv_url = f"https://{sh}:{sp}"
    stream = None
    try:
        ro = _make_v1_canon_run_object(
            env["binding"],
            env["control_pub"],
            env["m0_env"],
            env["m0"],
            urls=[srv_url],
            tls_sha256=env["tls_sha"],
            blocks_per_grant=1,
            corrupt_threshold=2,
        )
        ms = CanonManifestStore(
            env["m0_env"],
            env["control_pub"],
            ro,
            require_initial_pin=True,
            canon_root=env["canon_root"],
            cidx_cache_dir=env["cidx_dir"],
        )
        # Compute seam-safe block_idx for hot-admitted stackv3_hyg rank 0
        m1_row = [r for r in env["m1"]["members"] if r["member"] == "stackv3_hyg"][0]
        bidx = seam_safe_epoch_block(env["binding"]["run_genesis_id"], "stackv3_hyg", int(m1_row["train_blocks"]), 0, 0)
        client = _SingleGrantClient(env["node_pid"], 1, "stackv3_hyg", bidx, manifest_revision=1)
        http = CanonHttpClient([srv_url], auth_signer=env["sign"], tls_cert_sha256=env["tls_sha"], timeout_s=5.0)

        with caplog.at_level(logging.WARNING, logger="mesh.data.canon_stream"):
            stream = CanonFleetStream(
                participant_id=env["node_pid"],
                incarnation=1,
                run_object=ro,
                manifest_store=ms,
                client=client,
                http_client=http,
                control_pubkey=env["control_pub"],
                batch_rows=1,
                seq_len=4096,
                prefetch_blocks=1,
                prefetch_batches=1,
            )
            # Server still serves rev=0 for ~1.2s -> producer must stay alive, NOT fault!
            t_wait = time.monotonic() + 1.2
            while time.monotonic() < t_wait:
                b = stream.pull(timeout_s=0.15)
                assert b is None, "should not have yielded batch before rev=1 is served"
                assert stream._fault is None, f"producer died on stale manifest: {stream._fault}"

            # Now hot-reload rev=1 on origin server
            m_json.write_text(json.dumps(env["m1"]), encoding="utf-8")
            m_cbor.write_bytes(env["m1_env"])
            srv.store.reload_manifest(force=True)

            # Producer must recover automatically and deliver the rev=1 batch!
            batch = None
            deadline = time.monotonic() + 10.0
            while time.monotonic() < deadline:
                batch = stream.pull(timeout_s=0.25)
                if batch is not None:
                    break
            assert batch is not None, "producer did not recover after server reloaded rev=1"
            assert stream._fault is None

        msgs = [r.getMessage() for r in caplog.records]
        assert any("CANON_MANIFEST_REFRESH_ALARM" in m for m in msgs), f"missing alarm log: {msgs}"
        assert stream.telemetry_dict()["manifest_refresh_errors"] >= 1
    finally:
        if stream is not None:
            stream.close()
        srv.server_close()


def test_manifest_refresh_fails_over_from_stale_replica_to_updated_origin(tmp_path: Path):
    """If preferred replica still serves rev=0 while origin serves rev=1, refresh fails over
    to origin immediately and succeeds on the first pass.
    """
    env = _build_env(tmp_path)
    m0_json = tmp_path / "m0.json"
    m0_cbor = tmp_path / "m0.cbor"
    m0_json.write_text(json.dumps(env["m0"]), encoding="utf-8")
    m0_cbor.write_bytes(env["m0_env"])

    m1_json = tmp_path / "m1.json"
    m1_cbor = tmp_path / "m1.cbor"
    m1_json.write_text(json.dumps(env["m1"]), encoding="utf-8")
    m1_cbor.write_bytes(env["m1_env"])

    stale_srv = serve_canon(
        env["canon_root"], m0_json, signed_manifest_path=m0_cbor, control_pubkey=env["control_pub"],
        val_dir=env["val_dir"], cidx_cache_dir=env["cidx_dir"], host="127.0.0.1", port=0,
        authenticator=env["auth"], tls_cert=env["cert"], tls_key=env["key"],
    )
    fresh_srv = serve_canon(
        env["canon_root"], m1_json, signed_manifest_path=m1_cbor, control_pubkey=env["control_pub"],
        val_dir=env["val_dir"], cidx_cache_dir=env["cidx_dir"], host="127.0.0.1", port=0,
        authenticator=env["auth"], tls_cert=env["cert"], tls_key=env["key"],
    )
    h0, p0 = stale_srv.start_background()
    h1, p1 = fresh_srv.start_background()
    url_stale = f"https://{h0}:{p0}"
    url_fresh = f"https://{h1}:{p1}"
    stream = None
    try:
        ro = _make_v1_canon_run_object(
            env["binding"], env["control_pub"], env["m0_env"], env["m0"],
            urls=[url_stale, url_fresh], tls_sha256=env["tls_sha"],
            blocks_per_grant=1, corrupt_threshold=2,
        )
        ms = CanonManifestStore(
            env["m0_env"], env["control_pub"], ro, require_initial_pin=True,
            canon_root=env["canon_root"], cidx_cache_dir=env["cidx_dir"],
        )
        client = _SingleGrantClient(env["node_pid"], 1, "stackv3_hyg", 0, manifest_revision=1)
        http = CanonHttpClient(
            [url_stale, url_fresh], auth_signer=env["sign"], tls_cert_sha256=env["tls_sha"],
            timeout_s=5.0, preferred_replica=url_stale,
        )
        stream = CanonFleetStream(
            participant_id=env["node_pid"], incarnation=1, run_object=ro, manifest_store=ms,
            client=client, http_client=http, control_pubkey=env["control_pub"],
            batch_rows=1, seq_len=4096, start_immediately=False,
        )
        stream._refresh_manifest_for_revision(1)
        assert int(stream._manifest["revision"]) == 1
        assert "stackv3_hyg" in stream._members_by_name
    finally:
        if stream is not None:
            stream.close()
        stale_srv.server_close()
        fresh_srv.server_close()
