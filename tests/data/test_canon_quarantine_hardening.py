"""Failing-first tests for Item 5 (B5 + M7):
- Systemic faults (TLS pin mismatch, parse error, short read, auth error, coordinate mismatch)
  NEVER count as block corruption or quarantine blocks.
- Quarantine ONLY on content-hash mismatch of fully read bytes, rate limited, with loud alarm.
- More than N quarantines in a window trips circuit breaker and HALTS grants instead of burning corpus.
- Failed report_corrupt does not pop/leak the unit from _part_queue (M7).
"""
from __future__ import annotations

import hashlib
import logging
import os
from pathlib import Path
import time

import pytest

from mesh.control import schema as S
from mesh.data import canon_authority_state as CAS
from mesh.data.canon_authority_state import CanonManifestStore
from mesh.data.canon_server import (
    BLOCK_FRAME_V2_HEADER,
    BLOCK_META_V2_HEADER,
    FleetMemberAuthenticator,
    serve_canon,
)
from mesh.data.canon_stream import (
    CanonBlockContentCorruptionError,
    CanonBlockHttpError,
    CanonFleetStream,
    CanonHttpClient,
    CanonTlsPinError,
)
from mesh.data.canon_trust import build_run_canon_policy
from mesh.data.canon_zstd import compress as zstd_compress, decompress as zstd_decompress
from mesh.wire import envelope, ids
from mesh.wire.status import DynError, DynStatus as D

from tests.data.test_canon_two_host_auth_and_outage import (
    _SimpleGrantClient,
    _setup_corpus,
    _signer_for,
)


def _tamper_block_frame_content(raw_frame: bytes) -> bytes:
    """Flip 1 byte of decompressed token payload and recompress, producing a valid CNBK frame
    whose fully read bytes fail ONLY the cryptographic content SHA-256 verification."""
    magic, ver, flags, meta_len, proof_len, zstd_len = BLOCK_FRAME_V2_HEADER.unpack_from(raw_frame, 0)
    hdr_end = BLOCK_FRAME_V2_HEADER.size
    meta_bytes = raw_frame[hdr_end : hdr_end + meta_len]
    proof_bytes = raw_frame[hdr_end + meta_len : hdr_end + meta_len + proof_len]
    zstd_bytes = raw_frame[hdr_end + meta_len + proof_len : hdr_end + meta_len + proof_len + zstd_len]
    blk_ntok, blk_sha256, blk_class, n_entries = BLOCK_META_V2_HEADER.unpack_from(meta_bytes, 0)
    toks = bytearray(zstd_decompress(zstd_bytes, expected_size=blk_ntok * 4))
    toks[0] ^= 0x01  # Flip 1 bit of token payload; blk_sha256 in header & Merkle leaf unchanged!
    bad_zstd = zstd_compress(bytes(toks), level=3)
    new_hdr = BLOCK_FRAME_V2_HEADER.pack(magic, ver, flags, meta_len, proof_len, len(bad_zstd))
    return new_hdr + meta_bytes + proof_bytes + bad_zstd


def test_systemic_faults_never_count_as_corruption_or_quarantine(tmp_path: Path):
    """TLS pin mismatch, parse/truncated frame, short read, and auth error must NEVER call report_corrupt."""
    env = _setup_corpus(tmp_path)
    node_seed = os.urandom(32)
    node_pub = envelope.pubkey_of_seed(node_seed)
    node_pid = ids.participant_id(node_pub)
    origin_auth = FleetMemberAuthenticator(
        binding=env["binding"],
        pubkey_lookup=lambda p, i: node_pub if (p == node_pid and i == 1) else None,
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

    pol = build_run_canon_policy(
        signed_manifest_env=env["signed_env"],
        manifest=env["manifest"],
        block_server_urls=[origin_url],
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
        # 1. TLS pin mismatch -> CanonBlockHttpError (systemic), NEVER CanonBlockContentCorruptionError / report_corrupt!
        bad_pin_http = CanonHttpClient(
            [origin_url],
            auth_signer=_signer_for(node_seed, env["binding"]),
            tls_cert_sha256=b"\x00" * 32,
            timeout_s=3.0,
        )
        gclient1 = _SimpleGrantClient(env["manifest"], env["binding"]["run_genesis_id"], blocks_per_grant=2)
        stream1 = CanonFleetStream(
            participant_id=node_pid,
            incarnation=1,
            run_object=ro,
            manifest_store=ms,
            client=gclient1,
            http_client=bad_pin_http,
            control_pubkey=env["control_pub"],
            batch_rows=1,
            seq_len=4096,
            start_immediately=False,
        )
        g = gclient1.issue()
        u0 = {**g["items"][0], "range_id": g["range_id"], "part": 0}
        with pytest.raises(CanonBlockHttpError):
            stream1._fetch_and_verify_block(u0)
        assert stream1.corrupt_reports == 0
        assert len(gclient1.corrupt_calls) == 0

        # 2. Truncated / parse-error frame (e.g. stalled NAS short read / proxy truncation) -> systemic, NEVER corruption!
        good_http = CanonHttpClient(
            [origin_url],
            auth_signer=_signer_for(node_seed, env["binding"]),
            tls_cert_sha256=env["tls_sha"],
            timeout_s=3.0,
        )
        st, hdrs, real_frame, _ = good_http.get(f"/v1/block/{u0['member']}/{u0['block_idx']}")
        assert st == 200

        class _InjectedHttp(CanonHttpClient):
            def __init__(self, payload: bytes):
                super().__init__([origin_url])
                self._payload = payload

            def _request_one_url(self, url_idx: int, path: str, *, method: str = "GET"):
                return 200, {"content-length": str(len(self._payload))}, self._payload

        trunc_stream = CanonFleetStream(
            participant_id=node_pid,
            incarnation=1,
            run_object=ro,
            manifest_store=ms,
            client=gclient1,
            http_client=_InjectedHttp(real_frame[:40]),
            control_pubkey=env["control_pub"],
            batch_rows=1,
            seq_len=4096,
            start_immediately=False,
        )
        with pytest.raises(CanonBlockHttpError):
            trunc_stream._fetch_and_verify_block(u0)
        assert trunc_stream.corrupt_reports == 0

        # 3. Invalid block_idx coordinate / missing member -> systemic (NOT block corruption!)
        bad_coord = dict(u0, block_idx=int(u0["block_idx"]) + 1)
        with pytest.raises(CanonBlockHttpError):
            trunc_stream._fetch_and_verify_block(bad_coord)
        bad_member = dict(u0, member="nonexistent_member")
        with pytest.raises(CanonBlockHttpError):
            trunc_stream._fetch_and_verify_block(bad_member)

        # 4. Fully read valid CNBK frame with content SHA-256 mismatch -> MUST raise CanonBlockContentCorruptionError!
        tampered = _tamper_block_frame_content(real_frame)
        corrupt_stream = CanonFleetStream(
            participant_id=node_pid,
            incarnation=1,
            run_object=ro,
            manifest_store=ms,
            client=gclient1,
            http_client=_InjectedHttp(tampered),
            control_pubkey=env["control_pub"],
            batch_rows=1,
            seq_len=4096,
            start_immediately=False,
        )
        with pytest.raises(CanonBlockContentCorruptionError):
            corrupt_stream._fetch_and_verify_block(u0)
    finally:
        origin.server_close()


def test_quarantine_rate_limit_alarm_and_circuit_breaker_halts_grants(caplog):
    """Rate limit corrupt reports, emit loud alarm, and halt grants if >N quarantines occur in a window."""
    from tests.data.test_canon_sched_64k_pruning_and_30day_sim import (
        _FastManifestStore,
        _make_s1_91_member_manifest,
    )

    manifest = _make_s1_91_member_manifest()
    mstore = _FastManifestStore(manifest)
    rgen = "3" * 64
    sched = CAS.init_canon_sched(manifest, rgen)
    now_ms = 1_765_000_000_000

    # Rate limit: same reporter reporting twice within min_report_interval_ms -> RATE_LIMITED
    sched, iv0, _, _ = CAS.allocate_canon_range(
        sched, mstore, pid="a" * 64, run_genesis_id=rgen,
        target_tokens=300_000, max_parts=8, max_range_tokens=1_000_000,
        max_part_tokens=200_000, lead_tokens=1_000_000, blocks_per_grant=4,
    )
    g0 = {"range_id": "1" * 32, "visit_interval": iv0}
    sched, q_now, _ = CAS.record_corrupt_report(
        sched, g0, 0, reporter_pid="a" * 64, reason="content_hash_mismatch:blk0",
        threshold=2, now_ms=now_ms, min_report_interval_ms=10_000,
    )
    assert not q_now
    with pytest.raises(DynError) as exc_rl:
        CAS.record_corrupt_report(
            sched, g0, 1, reporter_pid="a" * 64, reason="content_hash_mismatch:blk1",
            threshold=2, now_ms=now_ms + 1000, min_report_interval_ms=10_000,
        )
    assert exc_rl.value.status == D.RATE_LIMITED

    # Circuit breaker: max_quarantines_in_window=3 -> 4th quarantine in window HALTS grants!
    caplog.set_level(logging.ERROR)
    for k in range(4):
        sched, ivk, _, _ = CAS.allocate_canon_range(
            sched, mstore, pid="b" * 64, run_genesis_id=rgen,
            target_tokens=300_000, max_parts=8, max_range_tokens=1_000_000,
            max_part_tokens=200_000, lead_tokens=1_000_000, blocks_per_grant=1,
        )
        gk = {"range_id": f"{k + 10:032x}", "visit_interval": ivk}
        now_ms += 20_000
        sched, q_now, _ = CAS.record_corrupt_report(
            sched, gk, 0, reporter_pid="b" * 64, reason=f"content_hash_mismatch:k{k}",
            threshold=1, now_ms=now_ms,
            quarantine_window_ms=3_600_000,
            max_quarantines_in_window=3,
            min_report_interval_ms=5_000,
            trusted_verify=lambda _member, _block_idx: "corrupt",
        )
        assert q_now is True

    assert sched.get("quarantine_halted") is True
    assert any("CANON_CORRUPTION_ALARM_QUARANTINED" in rec.message for rec in caplog.records)
    assert any("CANON_QUARANTINE_CIRCUIT_BREAKER_TRIPPED" in rec.message for rec in caplog.records)

    # Subsequent allocate_canon_range MUST refuse with REFUSED_STATE (halts grants!)
    with pytest.raises(DynError) as exc_halt:
        CAS.allocate_canon_range(
            sched, mstore, pid="c" * 64, run_genesis_id=rgen,
            target_tokens=300_000, max_parts=8, max_range_tokens=1_000_000,
            max_part_tokens=200_000, lead_tokens=1_000_000, blocks_per_grant=1,
        )
    assert exc_halt.value.status == D.REFUSED_STATE
    assert "quarantine circuit breaker" in str(exc_halt.value).lower()


def test_failed_report_corrupt_does_not_leak_unit(tmp_path: Path):
    """M7: transient failure in report_corrupt must NOT pop/leak the unit from _part_queue."""
    env = _setup_corpus(tmp_path)
    node_seed = os.urandom(32)
    node_pub = envelope.pubkey_of_seed(node_seed)
    node_pid = ids.participant_id(node_pub)
    pol = build_run_canon_policy(
        signed_manifest_env=env["signed_env"],
        manifest=env["manifest"],
        block_server_urls=["https://127.0.0.1:9999"],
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

    class _FlakyCorruptClient(_SimpleGrantClient):
        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            self.attempts = 0

        def report_corrupt(self, rid: str, part: int, reason: str = "") -> None:
            self.attempts += 1
            if self.attempts == 1:
                raise DynError(D.RETRY_UNAVAILABLE, "transient etcd blip during report_corrupt")
            super().report_corrupt(rid, part, reason)

    gclient = _FlakyCorruptClient(env["manifest"], env["binding"]["run_genesis_id"], blocks_per_grant=2)
    stream = CanonFleetStream(
        participant_id=node_pid,
        incarnation=1,
        run_object=ro,
        manifest_store=ms,
        client=gclient,
        http_client=CanonHttpClient(["https://127.0.0.1:9999"]),
        control_pubkey=env["control_pub"],
        batch_rows=1,
        seq_len=4096,
        start_immediately=False,
    )
    # First unit fails with content hash mismatch; second unit succeeds
    g = gclient.issue()
    stream._enqueue_grant_parts(g)
    assert len(stream._part_queue) == 2

    from mesh.data.canon_stream import _FetchedBlock
    import numpy as np

    def _fake_fetch(unit: dict):
        if int(unit["part"]) == 0:
            raise CanonBlockContentCorruptionError("verified content sha256 mismatch")
        return _FetchedBlock(
            range_id=unit["range_id"], part_idx=int(unit["part"]), part_tokens=8192,
            member=unit["member"], plan_domain="web", epoch=0, rank=int(unit["rank"]),
            block_idx=int(unit["block_idx"]), tokens=np.full(8192, 42, dtype="<u4"),
            doc_boundaries=[8192], fetch_s=0.001, wire_bytes=100, url_used="https://127.0.0.1:9999",
        )

    stream._fetch_and_verify_block = _fake_fetch  # type: ignore[method-assign]
    res = stream._next_verified_block()
    assert res is not None
    blk, _off = res
    assert blk.part_idx == 1
    assert gclient.attempts == 2, "must retry report_corrupt rather than popping/leaking unit on first error"
    assert len(gclient.corrupt_calls) == 1
    assert stream.corrupt_reports == 1
