"""Failing-first test for Queue 2c:
Relay mirror push (_push_loop) under sealed signed_terms must include the signed term grant
(grant_b64 via proofs_with_grants) in x-mesh-trunk-record-sig so a peer mirror relay whose
GrantBook has not yet seen the new term accepts the pushed record instead of refusing with
`auth_rejected: record <f>: term <T> is not granted to the home that signed it`.
"""
from __future__ import annotations

import base64
import hashlib
import json
import time
from pathlib import Path
from types import SimpleNamespace

from mesh.control import open_admission as OA
from mesh.runtime import trunk_term_grant as TTG
from mesh.runtime.backbone import trunk_auth as TA
from mesh.runtime.backbone import trunk_home as TH
from mesh.runtime.backbone.store import BackboneStore
from mesh.wire import cbor, envelope


def _signed_term_grant(run_id: str, fragment: int, term: int, holder_id: int, holder_pub: bytes, val_seeds: list[bytes]) -> tuple[bytes, dict]:
    """Build a valid 2-of-3 validator-signed term grant and matching minimal RunObject."""
    val_ids = [f"val-{i:02d}" for i in range(len(val_seeds))]
    ro = {
        "run_id": run_id,
        "run_genesis_id": "2" * 64,
        "lineage_id": "3" * 64,
        "open_admission": {"v": 1, "enabled": True, "max_nodes": 16},
        "validator_quorum": {
            "v": 1,
            "validators": [{"validator_id": vid, "pubkey": envelope.pubkey_of_seed(s)} for vid, s in zip(val_ids, val_seeds)],
            "threshold": 2,
        },
        "legacy_trunk_home": {
            "signed_terms": True,
            "home_pubkeys": {str(holder_id): holder_pub.hex()},
        },
    }
    payload = TTG.build_payload(
        ro, fragment=fragment, term=term, holder_id=holder_id,
        home_pubkey=holder_pub, prev=None,
    )
    body = TTG.DOMAIN_GRANT + cbor.encode(payload)
    sigs = [{"validator_id": val_ids[i], "sig": OA.sign_bytes(val_seeds[i], body)} for i in range(2)]
    return cbor.encode({"payload": payload, "signatures": sigs}), ro


def _make_record(fragment_id: int, version: int, term: int, prev_digest: str) -> dict:
    return {
        "v": 1,
        "run_epoch": 0,
        "term": int(term),
        "fragment_id": int(fragment_id),
        "version": int(version),
        "kind": "NOOP",
        "reason": "quorum",
        "digest": prev_digest,
        "prev_digest": prev_digest,
        "blob_cid": "",
        "contributors": [],
        "stats": {},
        "reduction": "mean",
        "code_version": "test",
        "env_digest": "0" * 64,
    }


def _sign_proof_md(run_id: str, rec: dict, holder_id: int, home_seed: bytes, grant_bytes: bytes | None = None) -> list[tuple[str, str]]:
    signer = TA.HomeTrunkAuth(
        run_id=run_id, holder_id=holder_id, seed=home_seed,
        pubkey=envelope.pubkey_of_seed(home_seed),
    )
    md = signer.record_proof_metadata(rec)
    if grant_bytes is not None:
        hdr, raw = md[0]
        obj = json.loads(raw)
        obj[TA.TERM_GRANT_FIELD] = base64.b64encode(grant_bytes).decode("ascii")
        md = [(hdr, json.dumps(obj, sort_keys=True, separators=(",", ":")))]
    return md


def test_mirror_push_carries_signed_term_grant_for_new_term(tmp_path: Path):
    """When home relay commits a term-3 record and pushes to a peer mirror relay whose GrantBook
    only knows term 1, the mirror push MUST carry grant_b64 and succeed (0 push_refused)."""
    run_id = "e7" * 16
    val_seeds = [hashlib.sha256(f"val-{i}".encode()).digest() for i in range(3)]
    val_pubs = {f"val-{i:02d}": envelope.pubkey_of_seed(s) for i, s in enumerate(val_seeds)}
    home_seed = hashlib.sha256(b"home-0-seed").digest()
    home_pub = envelope.pubkey_of_seed(home_seed)

    grant_t3, ro = _signed_term_grant(run_id, fragment=0, term=3, holder_id=0, holder_pub=home_pub, val_seeds=val_seeds)
    # Home relay's GrantBook holds term 3; peer mirror's GrantBook is empty (has not seen term 3 yet!)
    home_book = TTG.GrantBook(ro)
    home_book.offer(grant_t3)
    assert home_book.allows(0, 3, home_pub)

    peer_book = TTG.GrantBook(ro)
    assert not peer_book.allows(0, 3, home_pub)

    # Set up home verifier & peer verifier
    home_ver = TA.RelayTrunkAuthVerifier(home_pubkeys={0: home_pub}, require_auth=True)
    home_ver.term_grants = home_book
    peer_ver = TA.RelayTrunkAuthVerifier(home_pubkeys={0: home_pub}, require_auth=True)
    peer_ver.term_grants = peer_book

    # Set up home store + TrunkHomeService and peer store + TrunkHomeService
    home_store = BackboneStore(tmp_path / "home_relay")
    peer_store = BackboneStore(tmp_path / "peer_relay")

    rec = _make_record(fragment_id=0, version=1, term=3, prev_digest="a" * 32)
    # Store proof on home relay (via verify_and_store_record_proof)
    md_home = _sign_proof_md(run_id, rec, 0, home_seed, grant_bytes=grant_t3)
    ctx_home = SimpleNamespace(invocation_metadata=lambda: md_home)
    home_ver.verify_and_store_record_proof(ctx_home, run_id=run_id, rec=rec, holder_id=0)

    # Peer stub simulates BackboneServicer.TrunkPublishVersion(phase="mirror")
    peer_svc = TH.TrunkHome(store=peer_store, relays=["home-0:9999", "peer-1:9999"], self_relay="peer-1:9999", push_records=False)

    class _FakePeerStub:
        def TrunkPublishVersion(self, frames_iter, timeout=None, metadata=None):
            frames = list(frames_iter)
            header = frames[0].header
            blob = b"".join(bytes(f.chunk) for f in frames[1:])
            md_list = list(metadata or ())
            ctx = SimpleNamespace(invocation_metadata=lambda: md_list)
            raw_sig = TA._extract_meta(ctx, TA.RECORD_SIG_HEADER)
            try:
                if not raw_sig:
                    raise TA.TrunkAuthError("mirror record missing home signature")
                pobj = json.loads(raw_sig)
                peer_ver.verify_and_store_record_proof(
                    ctx, run_id=header.run_id, rec=json.loads(header.record_json), holder_id=int(pobj["holder_id"]),
                )
            except TA.TrunkAuthError as exc:
                return SimpleNamespace(accepted=False, reason=f"auth_rejected:{exc}")
            ack = peer_svc.install_mirror_record(header.run_id, json.loads(header.record_json), blob)
            return SimpleNamespace(accepted=bool(ack["accepted"]), reason=str(ack["reason"]))

    fake_stub = _FakePeerStub()
    metrics: dict[str, float] = {}
    home_svc = TH.TrunkHome(
        store=home_store,
        relays=["home-0:9999", "peer-1:9999"],
        self_relay="home-0:9999",
        peer_stub=lambda _ep: fake_stub,
        push_records=True,
    )
    home_svc._record = lambda k, v=1.0: metrics.__setitem__(k, metrics.get(k, 0.0) + float(v))
    home_svc._auth_verifier = home_ver
    try:
        home_svc._enqueue_push(run_id, rec)
        dl = time.monotonic() + 5.0
        while time.monotonic() < dl and not any(k.startswith("push_") for k in metrics):
            time.sleep(0.02)
        assert metrics.get("push_ok", 0.0) == 1.0, f"mirror push failed: {metrics}"
        assert not any(k.startswith("push_refused:") for k in metrics), metrics
        assert peer_book.allows(0, 3, home_pub)
    finally:
        home_svc.close()
        peer_svc.close()
        home_store.close()
        peer_store.close()
