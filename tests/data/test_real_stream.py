"""The signed data span end to end on the data path: a REAL stream, a REAL corpus server, REAL grants.

A corpus server over TLS with fleet authentication, a control store (the real binary) with the data
authority issuing and completing grants, the learner's own `CanonFleetStream` pulling batches, the span
log fed by the stream's hook. Then the validator's loader (`spot_corpus.CorpusBlocks`: its own reader key,
grant records from the control store, blocks fetched and verified with the stream's own method) rebuilds
every window's batches from the span the learner would sign: byte for byte, with the document lengths.

Before the fix (the parent commit): the stream tells nobody which batches it trained, no span exists, and
nothing but the learner can name a window's tokens (an unpublished measurement).
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path

import pytest

from mesh.control import update_guards as UG
from mesh.data.canon_authority_state import CanonManifestStore
from mesh.data.canon_schedule import build_stage_manifest
from mesh.data.canon_server import FleetMemberAuthenticator, generate_self_signed_tls, serve_canon
from mesh.data.canon_stream import CanonFleetStream, CanonHttpClient
from mesh.data.canon_trust import sign_block_http_request, sign_canon_manifest
from mesh.data.trainer import TrainerDataClient
from mesh.wire import envelope, ids
from tests.data.test_canon_dataserve import (
    _bootstrap_etcd_authority, _find_etcd_bin, _LocalDataAuthorityTransport, _make_v1_canon_run_object, _make_val_artifact,
    _write_synthetic_member,
)

ROWS, SEQ = 2, 1024


def test_the_validators_loader_rebuilds_every_window_of_a_real_stream_from_its_span(tmp_path: Path) -> None:
    from mesh.guards import spot_span as SP
    from mesh.guards.spot_corpus import CorpusBlocks, CorpusUnavailable, grant_interval_reader

    etcd_bin = _find_etcd_bin()
    if etcd_bin is None:
        pytest.skip("control store binary not available")
    canon_root, val_dir, cidx_dir = tmp_path / "canon", tmp_path / "val", tmp_path / "cidx"
    _write_synthetic_member(canon_root, "fwhq_sel", n_blocks=10, tokens_per_block=8192, lane="web", domain="web", seed_offset=1)
    _write_synthetic_member(canon_root, "d3_stack_00", n_blocks=10, tokens_per_block=8192, lane="code", domain="code", seed_offset=2)
    vc = _make_val_artifact(val_dir, "val_mix_s1", n_windows=4, seq_len=4096)
    control_seed = hashlib.sha256(b"ctrl-span").digest()
    control_pub = envelope.pubkey_of_seed(control_seed)
    binding = {k: hashlib.sha256(f"{k}-span".encode()).hexdigest()[:32] for k in ("run_genesis_id", "run_id", "lineage_id")}
    manifest = build_stage_manifest(canon_root, stage="S1", target_stage_tokens=500_000, val_contracts={"val_mix_s1": vc},
                                    seal_block_merkle=True, merkle_cache_dir=cidx_dir, allow_planned_late_reservation=False)
    signed = sign_canon_manifest(manifest, binding=binding, seed=control_seed)
    m_json, m_cbor = tmp_path / "manifest.json", tmp_path / "manifest.cbor"
    m_json.write_text(json.dumps(manifest), encoding="utf-8")
    m_cbor.write_bytes(signed)
    cert, key, tls_sha = generate_self_signed_tls(tmp_path / "tls", san_ips=["127.0.0.1"])

    node_seed = hashlib.sha256(b"span-learner").digest()
    node_pub = envelope.pubkey_of_seed(node_seed)
    node_pid = ids.participant_id(node_pub)
    reader_seed = hashlib.sha256(b"span-validator-reader").digest()
    reader_pub = envelope.pubkey_of_seed(reader_seed)
    stranger_seed = hashlib.sha256(b"span-stranger").digest()
    admitted = {(node_pid, 1): node_pub, (ids.participant_id(reader_pub), 1): reader_pub}
    origin = serve_canon(canon_root, m_json, signed_manifest_path=m_cbor, control_pubkey=control_pub, val_dir=val_dir, cidx_cache_dir=cidx_dir,
                         host="127.0.0.1", port=0, tls_cert=cert, tls_key=key,
                         authenticator=FleetMemberAuthenticator(binding=binding, pubkey_lookup=lambda p, i: admitted.get((p, i))))
    host, port = origin.start_background()
    url = f"https://{host}:{port}"

    def signer(seed: bytes):
        return lambda method, path: sign_block_http_request(method=method, path=path, node_seed=seed, incarnation=1, binding=binding,
                                                            timestamp_ms=int(time.time() * 1000), nonce=os.urandom(12).hex())

    ro = _make_v1_canon_run_object(binding, control_pub, signed, manifest, urls=[url], tls_sha256=tls_sha, blocks_per_grant=2)
    # (this fixture's run object is the data path's own small one; the sealed block rides beside it for the hook)
    sealed_ro = dict(ro, update_guards=UG.public_v1_policy(**UG.public_v1_pending_keys("grant_bound_weights"), spot_data_span=True))
    ms = CanonManifestStore(signed, control_pub, ro, require_initial_pin=True, canon_root=canon_root, cidx_cache_dir=cidx_dir)
    _table, _etcd, store, _pg, _pm, elect = _bootstrap_etcd_authority(tmp_path, etcd_bin, ro, control_seed, ms, [(node_pid, 1, node_pub)],
                                                                    canon_root=canon_root, cidx_cache_dir=cidx_dir)
    elec, auth = elect("relay-0")
    stream = None
    try:
        client = TrainerDataClient(node_pid, 1, ro, ms, _LocalDataAuthorityTransport([auth], node_pid, 1),
                                   lookup_range=lambda rid: auth.lookup_range(rid), state_path=tmp_path / "grants.cbor")
        stream = CanonFleetStream(participant_id=node_pid, incarnation=1, run_object=ro, manifest_store=ms, client=client,
                                  http_client=CanonHttpClient([url], auth_signer=signer(node_seed), tls_cert_sha256=tls_sha, timeout_s=5.0),
                                  control_pubkey=control_pub, batch_rows=ROWS, seq_len=SEQ, prefetch_blocks=1, prefetch_batches=1,
                                  cursor_path=tmp_path / "cursor.json")
        assert SP.log_for(ro, node_pid, 2) is None        # key absent: no log, the stream's hook reads one dictionary and returns
        log = SP.log_for(sealed_ro, node_pid, 1)          # what the trunk binding attaches for this learner incarnation
        assert log is not None
        trained = []
        for step in range(1, 23):                         # 22 steps of 2,048 tokens: more than two grants of 16,384
            batch = None
            for _ in range(80):
                batch = stream.pull(timeout_s=0.25)
                if batch is not None:
                    break
            assert batch is not None, f"no batch at step {step}"
            meta, _digest = stream.documents(batch)
            stream.note_trained(batch)                    # the stream's hook hands the batch to the log
            log.note_step(step)
            trained.append((batch, tuple(meta.lengths)))
        assert log.stats["batches"] == 22

        corpus = CorpusBlocks(ro, ms, CanonHttpClient([url], auth_signer=signer(reader_seed), tls_cert_sha256=tls_sha, timeout_s=5.0),
                              control_pubkey=control_pub, grant_interval=grant_interval_reader(store, ro, claimant_of=lambda _rid: node_pid))
        grants_seen = set()
        for end, n in ((22, 5), (22, 22), (9, 8), (16, 3), (12, 12), (1, 1)):
            span = SP.decode(log.span(n, end_step=end).encode())
            grants_seen.update(e.range_id for e in span.entries)
            got = SP.pack_span(span, corpus.blocks_of)
            want = trained[end - n:end]
            assert len(got) == n
            for g, (b, lengths) in zip(got, want):
                assert g.inputs.tobytes() == b.inputs and g.targets.tobytes() == b.targets and g.mask.tobytes() == b.mask
                assert g.doc_lengths == lengths
        assert len(grants_seen) >= 3 and corpus.stats["blocks"] >= 5          # windows crossed grants; the last grant is still being trained

        # a reader the origin does not list gets nothing; a grant nobody issued is unavailable, not a crash
        stranger = CorpusBlocks(ro, ms, CanonHttpClient([url], auth_signer=signer(stranger_seed), tls_cert_sha256=tls_sha, timeout_s=5.0),
                                control_pubkey=control_pub, grant_interval=grant_interval_reader(store, ro, claimant_of=lambda _rid: node_pid))
        with pytest.raises(CorpusUnavailable):
            stranger.blocks_of(next(iter(grants_seen)))
        with pytest.raises(CorpusUnavailable, match="grant_record_absent"):
            corpus.blocks_of("ee" * 16)
    finally:
        if stream is not None:
            stream.close()
        try:
            origin.server_close()
        except Exception:  # noqa: BLE001
            pass
        elec[1].keeper.stop(revoke=True)
