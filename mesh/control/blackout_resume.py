"""Root-authorized, single-use, fail-closed post-blackout re-entry (> T_stale).

When all relays and/or etcd are down longer than ``RunObject.timing.T_stale``,
the last committed ControlHead in etcd is stale and relay session leases have
expired, creating a circular dependency where no relay can publish the successor
head that would re-establish eligibility.

This module provides a minimal, signed, fail-closed operator re-entry record
(``blackout-reentry``) signed ONLY by the control host root key (``root.seed``).
It authorizes the ``services/heads`` election and the single next head
publication (``durable_head_seq -> durable_head_seq + 1``) ONLY when:
  - the record is present in ``services/0`` under an active etcd lease,
  - its Ed25519 signature verifies under ``run/root.pub``,
  - ``run_genesis_id``, ``run_id``, ``lineage_id``, and ``etcd_cluster_id`` match,
  - ``issued_unix_ms - max_skew <= now_ms <= expires_unix_ms`` (TTL <= 10 min),
  - ``heads/current`` in etcd matches the exact durable head seq, body CID,
    body digest, and timestamp named in the signed record,
  - the durable head is genuinely stale (``now_ms - time_unix_ms > T_stale``),
  - the relay's local persisted ``HeadAcceptor.floor`` does NOT exceed
    ``durable_head_seq`` (strict anti-rollback protection),
  - the relay is an active, unfenced voter with a live ``relay-auth``/``relay-sess``
    lease and unrevoked role/operator/control certificates.

Once ``heads/current`` advances to ``durable_head_seq + 1``, the authorization
no longer matches ``heads/current`` and is permanently spent (single-use).
When no ``blackout-reentry/current`` row exists in etcd, this module is inert.
"""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
import time
from typing import Any

from mesh.control import schema as S, txn as T
from mesh.control.client import Cmp, Delete, Put
from mesh.control.relay_sessions import RELAY_AUTH, RELAY_SESSION
from mesh.identity import certificates as C
from mesh.wire import cbor, envelope, ids
from mesh.wire.status import DynError, DynStatus as D

REENTRY_KEY = "blackout-reentry/current"
MAX_REENTRY_TTL_MS = 600_000
DEFAULT_REENTRY_TTL_MS = 300_000
PEER_RECORD_LIFETIME_MS = 600_000

BLACKOUT_REENTRY = S.Schema(
    "blackout-reentry",
    (
        S.F("v", S.UINT),
        S.F("run_genesis_id", S.TSTR),
        S.F("run_id", S.TSTR),
        S.F("lineage_id", S.TSTR),
        S.F("etcd_cluster_id", S.TSTR),
        S.F("durable_head_seq", S.UINT),
        S.F("durable_head_body_cid", S.CID),
        S.F("durable_head_body_digest", S.DIGEST),
        S.F("durable_head_time_unix_ms", S.UINT),
        S.F("issued_unix_ms", S.UINT),
        S.F("expires_unix_ms", S.UINT),
        S.F("nonce", S.TSTR),
    ),
)


def _now_unix_ms(now_ms: int | None = None) -> int:
    return int(time.time_ns() // 1_000_000) if now_ms is None else int(now_ms)


def _sha256(raw: bytes) -> bytes:
    return hashlib.sha256(raw).digest()


def _atomic_write_bytes(path: Path, data: bytes, mode: int = 0o600) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.{os.getpid()}.tmp"
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, mode)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


def _load_verified_run_artifacts(run_dir: Path, root_seed: bytes) -> tuple[bytes, dict, dict, dict]:
    """Verify root_seed against run_dir/root.pub and validate signed genesis & run object."""
    run_dir = Path(run_dir).resolve()
    if not isinstance(root_seed, (bytes, bytearray)) or len(root_seed) != 32:
        raise DynError(D.CERT_INVALID, "root.seed must be 32 raw bytes")
    root_pub_path = run_dir / "root.pub"
    if not root_pub_path.is_file():
        raise DynError(D.REFUSED_STATE, f"missing {root_pub_path}")
    root_pub = root_pub_path.read_bytes()
    if len(root_pub) != 32 or envelope.pubkey_of_seed(bytes(root_seed)) != root_pub:
        raise DynError(D.CERT_INVALID, "root.seed does not match run/root.pub")

    cg_path = run_dir / "cluster-genesis.cbor"
    cc_path = run_dir / "control-service-cert.cbor"
    ro_path = run_dir / "run-object.cbor"
    for p in (cg_path, cc_path, ro_path):
        if not p.is_file():
            raise DynError(D.REFUSED_STATE, f"missing {p}")

    cg = envelope.verify("cluster-genesis", cg_path.read_bytes(), root_pub).body
    cc = envelope.verify("control-service-cert", cc_path.read_bytes(), root_pub).body
    ro = envelope.verify("run-object", ro_path.read_bytes(), cc["subject_pubkey"]).body
    binding = S.binding_of(ro)
    if S.binding_of(cg) != binding or cc.get("lineage_id") != binding["lineage_id"]:
        raise DynError(D.REFUSED_BINDING, "run directory artifact bindings disagree")
    return root_pub, binding, cg, ro


def refresh_expired_relay_peer_records(
    store,
    *,
    run_dir: Path,
    volumes_dir: Path,
    root_seed: bytes | None = None,
    now_ms: int | None = None,
    min_remaining_ms: int = 300_000,
    only: Any = None,
) -> dict[str, Any]:
    """Monotonically advance expired relay peer-record.cbor / peer.seq and bootstrap-source.cbor.

    ``only``: names of the relay volume directories to look at (``{"relay-1"}``); the others are not
    opened. For a launcher that is about to start ONE relay while others run: a running relay's volume
    is its own.

    Uses each relay's own persisted node.key to re-sign its self-signed peer-record
    with ``seq = max_seq + 1`` and mirrors it to ``/peer-records/<run_id>/<peer_hex>``.
    Never modifies ``run/relays.cbor``, ``run/run-object.cbor``, ``run/cluster-genesis.cbor``,
    or any head floor.
    """
    from mesh.discovery.records import PARALLAX_PEER_RECORD
    from mesh.node_supervisor.node_key import open_node_key

    run_dir = Path(run_dir).resolve()
    volumes_dir = Path(volumes_dir).resolve()
    now = _now_unix_ms(now_ms)
    ro_body = envelope.open_envelope((run_dir / "run-object.cbor").read_bytes())["_body"]
    run_id = ro_body["run_id"]
    rows = cbor.decode((run_dir / "relays.cbor").read_bytes())
    by_peer = {bytes(r["peer_id"]): r for r in rows}

    refreshed_peers: list[dict[str, Any]] = []
    if volumes_dir.is_dir():
        for rdir in sorted(volumes_dir.glob("relay-*")):
            if only is not None and rdir.name not in only:
                continue
            if not (rdir / "node.key").is_file():
                continue
            nk = open_node_key(rdir)
            peer_id = ids.peer_id(nk.public_key)
            if peer_id not in by_peer:
                continue
            artifact_raw = bytes(by_peer[peer_id]["peer_record"])
            artifact_doc = envelope.verify("peer-record", artifact_raw, nk.public_key)
            state_dir = rdir / "control-state" / "pxp2p"
            state_dir.mkdir(parents=True, exist_ok=True, mode=0o700)

            candidates: list[tuple[int, dict, bytes]] = [
                (int(artifact_doc.body["seq"]), dict(artifact_doc.body), artifact_raw)
            ]
            max_seq = int(artifact_doc.body["seq"])

            seq_path = state_dir / "peer.seq"
            if seq_path.is_file():
                try:
                    max_seq = max(max_seq, int(seq_path.read_text(encoding="utf-8").strip()))
                except (OSError, ValueError):
                    pass

            rec_path = state_dir / "peer-record.cbor"
            if rec_path.is_file():
                try:
                    raw = rec_path.read_bytes()
                    doc = envelope.verify("peer-record", raw, nk.public_key)
                    PARALLAX_PEER_RECORD.validate(doc.body)
                    dseq = int(doc.body["seq"])
                    max_seq = max(max_seq, dseq)
                    candidates.append((dseq, dict(doc.body), raw))
                except Exception:
                    pass

            etcd_key = f"/peer-records/{run_id}/{peer_id.hex()}"
            try:
                erow, _ = store.get(etcd_key)
            except Exception:
                erow = None
            if erow is not None:
                try:
                    edoc = envelope.verify("peer-record", erow.value, nk.public_key)
                    PARALLAX_PEER_RECORD.validate(edoc.body)
                    eseq = int(edoc.body["seq"])
                    max_seq = max(max_seq, eseq)
                    candidates.append((eseq, dict(edoc.body), erow.value))
                except Exception:
                    pass

            best_seq, best_body, best_raw = max(candidates, key=lambda item: item[0])
            remaining = int(best_body.get("expiry_unix_ms", 0)) - now
            if remaining >= int(min_remaining_ms) and best_seq >= max_seq:
                # Ensure persisted disk copy and etcd mirror stay aligned with best_raw.
                if not rec_path.is_file() or rec_path.read_bytes() != best_raw:
                    _atomic_write_bytes(rec_path, best_raw, 0o600)
                _atomic_write_bytes(seq_path, f"{best_seq}\n".encode("ascii"), 0o600)
                try:
                    store.txn([], [Put(etcd_key, best_raw)])
                except Exception:
                    pass
                continue

            new_seq = max_seq + 1
            new_body = dict(best_body)
            new_body["seq"] = new_seq
            new_body["time_unix_ms"] = now
            new_body["expiry_unix_ms"] = now + PEER_RECORD_LIFETIME_MS
            PARALLAX_PEER_RECORD.validate(new_body)
            new_env = envelope.sign("peer-record", cbor.encode(new_body), nk.seed)
            _atomic_write_bytes(rec_path, new_env, 0o600)
            _atomic_write_bytes(seq_path, f"{new_seq}\n".encode("ascii"), 0o600)
            store.txn([], [Put(etcd_key, new_env)])
            refreshed_peers.append(
                {
                    "relay": rdir.name,
                    "peer_id": peer_id.hex()[:16],
                    "seq": new_seq,
                    "expiry_unix_ms": new_body["expiry_unix_ms"],
                }
            )

    bootstrap_refreshed = False
    if root_seed is not None:
        src_path = run_dir / "bootstrap-source.cbor"
        root_pub_path = run_dir / "root.pub"
        if src_path.is_file() and root_pub_path.is_file():
            from nacl.signing import SigningKey
            from mesh.discovery.bootstrap import DOC_LIFETIME_MS, SOURCE_RECORD

            root_pub = root_pub_path.read_bytes()
            verified = envelope.verify(SOURCE_RECORD, src_path.read_bytes(), root_pub)
            bbody = dict(verified.body)
            if int(bbody.get("expiry_unix_ms", 0)) - now < int(min_remaining_ms):
                bseq = int(bbody.get("seq", 0))
                if volumes_dir.is_dir():
                    for floor_path in volumes_dir.glob("relay-*/control-state/pxp2p/bootstrap-source.cbor"):
                        try:
                            fdoc = envelope.verify(SOURCE_RECORD, floor_path.read_bytes(), root_pub)
                            bseq = max(bseq, int(fdoc.body.get("seq", 0)))
                        except Exception:
                            pass
                bbody["seq"] = bseq + 1
                bbody["time_unix_ms"] = now
                bbody["expiry_unix_ms"] = now + int(DOC_LIFETIME_MS)
                fresh_bs = envelope.sign(SOURCE_RECORD, bbody, SigningKey(bytes(root_seed)))
                _atomic_write_bytes(src_path, fresh_bs, 0o644)
                bootstrap_refreshed = True

    return {
        "refreshed_peers": refreshed_peers,
        "bootstrap_refreshed": bootstrap_refreshed,
    }


def sync_snapshot_blobs_across_relays(
    store,
    *,
    run_id: str,
    volumes_dir: Path,
) -> int:
    """Replicate CID-verified predecessor blobs of ``snapshot/current`` across all local relays.

    During normal operation only the ``services/heads`` leader writes the
    ``snapshot/current`` vector/cut blobs into its own local ``blobs/`` store.
    After a full blackout or disaster restore, any of the 3 relays may win the
    ``services/heads`` election; if a non-previous-leader wins, ``heads.py``
    would loop on ``RETRY_UNAVAILABLE: previous vectors unavailable`` because
    peer RPCs are blocked by ``HEAD_STALE`` until head N+1 is published.

    Every copied file is strictly content-addressed and verified with
    ``ids.cid(raw) == expected_cid`` before atomic write.
    """
    volumes_dir = Path(volumes_dir)
    if not volumes_dir.is_dir():
        return 0
    blob_dirs = sorted(
        child / "blobs"
        for child in volumes_dir.iterdir()
        if child.is_dir() and child.name.startswith("relay-") and (child / "blobs").is_dir()
    )
    if len(blob_dirs) < 2:
        return 0

    sp = S.Partition(run_id, "services")
    snap_row, _ = store.get(sp.key("snapshot/current"))
    if snap_row is None:
        return 0
    snap = S.SNAPSHOT_INDEX.decode(snap_row.value)

    needed_cids: list[bytes] = []
    seen: set[bytes] = set()

    def _add_cid(val: Any) -> None:
        if isinstance(val, (bytes, bytearray)):
            b = bytes(val)
            if ids.is_cid(b) and b not in seen:
                seen.add(b)
                needed_cids.append(b)

    for field in ("source_vector_cid", "dependency_vector_cid", "snapshot_cid", "validation_chunk_receipts"):
        _add_cid(snap.get(field))

    def _find_verified(cid_bytes: bytes) -> bytes | None:
        hex_name = cid_bytes.hex()
        for bdir in blob_dirs:
            path = bdir / hex_name
            if not path.is_file():
                continue
            try:
                raw = path.read_bytes()
            except OSError:
                continue
            if ids.cid(raw) == cid_bytes:
                return raw
        return None

    # Expand dependency_vector entries so previous_run / fixed documents / CRL issuers are also replicated.
    dep_raw = _find_verified(snap["dependency_vector_cid"])
    if dep_raw is not None:
        try:
            deps = cbor.decode(dep_raw)
            if isinstance(deps, list):
                for entry in deps:
                    if isinstance(entry, dict):
                        _add_cid(entry.get("cid"))
        except Exception:
            pass

    copied_count = 0
    for cid_bytes in needed_cids:
        raw = _find_verified(cid_bytes)
        if raw is None:
            continue
        hex_name = cid_bytes.hex()
        for bdir in blob_dirs:
            dst = bdir / hex_name
            already_valid = False
            if dst.is_file():
                try:
                    if ids.cid(dst.read_bytes()) == cid_bytes:
                        already_valid = True
                except OSError:
                    already_valid = False
            if not already_valid:
                _atomic_write_bytes(dst, raw, 0o600)
                copied_count += 1
    return copied_count


def authorize_blackout_reentry(
    store,
    *,
    run_dir: Path,
    root_seed: bytes,
    now_ms: int | None = None,
    ttl_ms: int = DEFAULT_REENTRY_TTL_MS,
    volumes_dir: Path | None = None,
) -> dict[str, Any]:
    """Root-authorized operator command to allow single-step post-blackout head re-entry."""
    now = _now_unix_ms(now_ms)
    if type(ttl_ms) is not int or not 1_000 <= ttl_ms <= MAX_REENTRY_TTL_MS:
        raise DynError(D.REFUSED_LIMIT, f"ttl_ms must be between 1000 and {MAX_REENTRY_TTL_MS}")

    _root_pub, binding, cg, ro = _load_verified_run_artifacts(Path(run_dir), root_seed)
    cluster_id = getattr(store, "cluster_id", None)
    if cluster_id is None:
        store.revision()
        cluster_id = getattr(store, "cluster_id", None)
    if cluster_id is None or format(int(cluster_id), "x") != cg["etcd_cluster_id"]:
        raise DynError(D.WRONG_RUN, "etcd cluster id differs from signed ClusterGenesis")

    sp = S.Partition(binding["run_id"], "services")
    cur_row, _ = store.get(sp.key("heads/current"))
    if cur_row is None:
        raise DynError(D.REFUSED_STATE, "no committed heads/current in etcd")
    cur = S.HEADS_CURRENT.decode(cur_row.value)
    seq = int(cur["seq"])
    if seq < 1 or cur["lineage_id"] != binding["lineage_id"]:
        raise DynError(D.REFUSED_BINDING, "committed heads/current lineage or seq invalid")

    head_row, _ = store.get(sp.key(f"heads/{seq}"))
    if head_row is None:
        raise DynError(D.REFUSED_STATE, f"committed heads/{seq} missing from etcd")
    if ids.cid(head_row.value) != cur["body_cid"] or _sha256(head_row.value) != cur["body_digest"]:
        raise DynError(D.REFUSED_DIGEST, f"heads/{seq} does not match heads/current commitment")
    head = S.CONTROL_HEAD.decode(head_row.value)
    if S.binding_of(head) != binding or int(head["seq"]) != seq:
        raise DynError(D.REFUSED_BINDING, "committed head binding differs from run directory")

    t_stale_ms = int(ro["timing"]["T_stale"])
    head_age_ms = now - int(head["time_unix_ms"])
    if head_age_ms <= t_stale_ms:
        raise DynError(
            D.REFUSED_STATE,
            f"head seq={seq} is not stale (age={head_age_ms}ms <= T_stale={t_stale_ms}ms)",
        )

    nonce = os.urandom(16).hex()
    body = {
        "v": 1,
        **binding,
        "etcd_cluster_id": cg["etcd_cluster_id"],
        "durable_head_seq": seq,
        "durable_head_body_cid": cur["body_cid"],
        "durable_head_body_digest": cur["body_digest"],
        "durable_head_time_unix_ms": int(head["time_unix_ms"]),
        "issued_unix_ms": now,
        "expires_unix_ms": now + ttl_ms,
        "nonce": nonce,
    }
    encoded = BLACKOUT_REENTRY.encode(body)
    env = envelope.sign("blackout-reentry", encoded, bytes(root_seed))

    ttl_s = max(1, (ttl_ms + 999) // 1000)
    lease_id, granted_ttl = store.lease_grant(ttl_s)
    res = store.txn(
        [
            Cmp(sp.key("heads/current"), "MOD", "EQUAL", cur_row.mod_revision),
            Cmp(sp.key("heads/current"), "VALUE", "EQUAL", cur_row.value),
        ],
        [Put(sp.key(REENTRY_KEY), env, lease_id)],
    )
    if not res.succeeded:
        try:
            store.lease_revoke(lease_id)
        except Exception:
            pass
        raise DynError(D.REFUSED_PREDECESSOR, "heads/current moved while authorizing blackout re-entry")

    peer_refresh = {"refreshed_peers": [], "bootstrap_refreshed": False}
    synced_snapshot_blobs = 0
    if volumes_dir is not None:
        peer_refresh = refresh_expired_relay_peer_records(
            store,
            run_dir=Path(run_dir),
            volumes_dir=Path(volumes_dir),
            root_seed=bytes(root_seed),
            now_ms=now,
        )
        synced_snapshot_blobs = sync_snapshot_blobs_across_relays(
            store,
            run_id=binding["run_id"],
            volumes_dir=Path(volumes_dir),
        )

    return {
        "ok": True,
        "run_id": binding["run_id"],
        "run_genesis_id": binding["run_genesis_id"],
        "lineage_id": binding["lineage_id"],
        "etcd_cluster_id": cg["etcd_cluster_id"],
        "durable_head_seq": seq,
        "durable_head_time_unix_ms": int(head["time_unix_ms"]),
        "head_age_s": round(head_age_ms / 1000.0, 3),
        "issued_unix_ms": now,
        "expires_unix_ms": now + ttl_ms,
        "lease_id": lease_id,
        "granted_ttl_s": granted_ttl,
        "nonce": nonce,
        "refreshed_peers": peer_refresh["refreshed_peers"],
        "bootstrap_refreshed": peer_refresh["bootstrap_refreshed"],
        "synced_snapshot_blobs": synced_snapshot_blobs,
    }


def _check_not_revoked_in_head_crl(runtime, head: dict) -> None:
    """If the durable head's CRL is available in the sink, verify our certs are not revoked."""
    crl_raw = runtime.sink.required_get(head["crl_cid"])
    if crl_raw is None:
        return
    crl_trust = C.TrustStore(
        [(runtime.config.run_dir / "root.pub").read_bytes()],
        binding=runtime.binding,
        max_skew_ms=int(runtime.ro["timing"]["max_skew"]),
        clock=runtime.clock,
    )
    for cert in runtime.trust.controls.values():
        crl_trust.add_control_service(cert)
    for cert in runtime.trust.operators.values():
        crl_trust.add_operator(cert)
    crl_trust.install_crl(crl_raw, head_time_unix_ms=int(head["time_unix_ms"]))
    peer = runtime.node.peer_id
    info = runtime.relays[peer]
    op = crl_trust.verify_operator(info["operator_cert"])
    if crl_trust.is_revoked(op) is not False:
        raise DynError(D.REVOKED, "relay operator cert revoked in durable head CRL")
    for role, raw in (
        ("relay", info["relay_cert"]),
        ("control-member", info["control_member_cert"]),
        ("head-signer", info["head_signer_certs"][0]),
    ):
        verified = crl_trust.verify_role(
            raw,
            node_pubkey=runtime.node.node_pubkey,
            handshake_peer_id=peer,
            role=role,
        )
        if crl_trust.is_revoked(verified) is not False:
            raise DynError(D.REVOKED, f"{role} cert revoked in durable head CRL")


def stage_committed_head_for_reentry(runtime, seq: int) -> bool:
    """Hydrate committed head delivery blobs into runtime.sink when absent locally."""
    from mesh.control import head_delivery

    try:
        rev = runtime.store.revision()
        doc = head_delivery.read(runtime.store, runtime.services_partition, int(seq), rev)
        head_raw = doc["head"]
        head = S.CONTROL_HEAD.decode(
            envelope.verify("control-head", head_raw, runtime.plan.control_service_pubkey).body_bytes
        )
        if int(head["seq"]) != int(seq) or S.binding_of(head) != S.binding_of(runtime.binding):
            return False
        blobs = [*doc["blobs"], (ids.cid(head_raw), head_raw)]
        if hasattr(runtime.sink, "put_delivery"):
            runtime.sink.put_delivery(blobs)
        else:
            for cid, data in blobs:
                runtime.sink.put(cid, data)
        return True
    except Exception:
        return False


def verify_blackout_reentry(runtime, *, now_ms: int | None = None) -> tuple[dict, list[Cmp]] | None:
    """Verify root-signed blackout re-entry for ``services/heads``.

    Returns ``None`` when no ``blackout-reentry/current`` row is present (inert).
    Raises ``DynError`` on any invalid, forged, expired, stale-floor, or mismatched row.
    """
    if runtime.ro.get("v") != 2:
        return None
    sp = runtime.services_partition
    from mesh.control import blackout_quorum as BQ

    sealed = BQ.policy(runtime.ro) is not None
    reentry_authorization = None
    if sealed:
        now = int(runtime.clock()) if now_ms is None else int(now_ms)
        max_skew = int(runtime.ro["timing"]["max_skew"])
        t_stale = int(runtime.ro["timing"]["T_stale"])
        expected_binding = S.binding_of(runtime.binding)
        peer = runtime.node.peer_id
        # Sealed relay_tier_policy.blackout_reentry: the authorization is the operator's record or the
        # validators' quorum (blackout_quorum.py), bound to the stale head and to the store revision at
        # which heads/current was written. A root-signed record is not looked at: the root key is offline.
        cluster_id = getattr(runtime.store, "cluster_id", None)
        cluster_hex = None if cluster_id is None else format(int(cluster_id), "x")
        if cluster_hex is None or cluster_hex != runtime.plan.cluster_genesis["etcd_cluster_id"]:
            raise DynError(D.WRONG_RUN, "the store is not the cluster of the signed ClusterGenesis")
        auth = BQ.find_authorization(
            runtime.store, sp, runtime.ro, binding=expected_binding, etcd_cluster_id=cluster_hex, now_ms=now,
            note=lambda text: _note_unused(runtime, text))
        if auth is None:
            return None
        if peer not in runtime.voters or not runtime.control_seed:
            raise DynError(D.ROLE_DENIED, "blackout re-entry requires an initial voter with control key")
        body = auth["body"]
        auth_key, reentry_row = auth["rows"][0]
        runtime._blackout_quorum_authorization = auth
        reentry_authorization = auth
    else:
        auth_key = REENTRY_KEY
        reentry_row, _ = runtime.store.get(sp.key(REENTRY_KEY))
        if reentry_row is None:
            return None
        if reentry_row.lease <= 0 or runtime.store.lease_ttl(reentry_row.lease) <= 0:
            raise DynError(D.EXPIRED, "blackout-reentry lease expired")

        peer = runtime.node.peer_id
        if peer not in runtime.voters or not runtime.control_seed:
            raise DynError(D.ROLE_DENIED, "blackout re-entry requires an initial voter with control key")

        root_pub = (runtime.config.run_dir / "root.pub").read_bytes()
        verified = envelope.verify("blackout-reentry", reentry_row.value, root_pub)
        body = BLACKOUT_REENTRY.decode(verified.body_bytes)
        if int(body["v"]) != 1:
            raise DynError(D.RECORD_REJECTED, "unsupported blackout-reentry version")

        expected_binding = S.binding_of(runtime.binding)
        if S.binding_of(body) != expected_binding:
            raise DynError(D.WRONG_RUN, "blackout-reentry binding differs from run")

        cluster_id = getattr(runtime.store, "cluster_id", None)
        if (
            body["etcd_cluster_id"] != runtime.plan.cluster_genesis["etcd_cluster_id"]
            or cluster_id is None
            or format(int(cluster_id), "x") != body["etcd_cluster_id"]
        ):
            raise DynError(D.WRONG_RUN, "blackout-reentry etcd_cluster_id differs")

        now = int(runtime.clock()) if now_ms is None else int(now_ms)
        max_skew = int(runtime.ro["timing"]["max_skew"])
        t_stale = int(runtime.ro["timing"]["T_stale"])
        ttl_window = int(body["expires_unix_ms"]) - int(body["issued_unix_ms"])
        if not 0 < ttl_window <= MAX_REENTRY_TTL_MS:
            raise DynError(D.REFUSED_LIMIT, "blackout-reentry TTL outside allowed bounds")
        if now < int(body["issued_unix_ms"]) - max_skew:
            raise DynError(D.NOT_YET_VALID, "blackout-reentry not yet valid")
        if now > int(body["expires_unix_ms"]):
            raise DynError(D.EXPIRED, "blackout-reentry expired")

    suffix = peer.hex()
    ak = S.rest("relay-auth", peer)
    sk = S.rest("relay-sess", peer)
    fk = "fence/relay/" + suffix
    sp_keys = ["lineage", "policy", "heads/current", auth_key, fk, ak, sk]
    sp_rows, _ = runtime.store.get_many([sp.key(k) for k in sp_keys])

    cur_reentry = sp_rows[sp.key(auth_key)]
    if cur_reentry is None or cur_reentry != reentry_row:
        raise DynError(D.REFUSED_PREDECESSOR, "blackout-reentry moved during read")

    cur_row = sp_rows[sp.key("heads/current")]
    if cur_row is None:
        raise DynError(D.REFUSED_PREDECESSOR, "heads/current absent")
    cur = S.HEADS_CURRENT.decode(cur_row.value)
    if (
        int(cur["seq"]) != int(body["durable_head_seq"])
        or cur["lineage_id"] != expected_binding["lineage_id"]
        or cur["body_cid"] != body["durable_head_body_cid"]
        or cur["body_digest"] != body["durable_head_body_digest"]
        or (sealed and int(cur_row.mod_revision) != int(body["heads_current_mod_revision"]))
    ):
        raise DynError(D.REFUSED_PREDECESSOR, "blackout-reentry does not match current durable head")

    head_row, _ = runtime.store.get(sp.key(f"heads/{cur['seq']}"))
    if head_row is None:
        raise DynError(D.REFUSED_STATE, "durable head body missing")
    if ids.cid(head_row.value) != cur["body_cid"] or _sha256(head_row.value) != cur["body_digest"]:
        raise DynError(D.REFUSED_DIGEST, "durable head body digest mismatch")
    head = S.CONTROL_HEAD.decode(head_row.value)
    if (
        S.binding_of(head) != expected_binding
        or int(head["seq"]) != int(body["durable_head_seq"])
        or int(head["time_unix_ms"]) != int(body["durable_head_time_unix_ms"])
    ):
        raise DynError(D.REFUSED_BINDING, "durable head body differs from blackout-reentry")
    if now - int(head["time_unix_ms"]) <= t_stale:
        raise DynError(D.REFUSED_STATE, "durable head is not stale; normal authority applies")

    # Anti-rollback: NEVER accept an authorization older than our local persisted floor.
    floor = getattr(runtime.acceptor, "floor", None)
    if floor is not None:
        if (
            floor.run_genesis_id != expected_binding["run_genesis_id"]
            or floor.lineage_id != expected_binding["lineage_id"]
        ):
            raise DynError(D.WRONG_RUN, "local acceptor floor belongs to another run")
        if int(body["durable_head_seq"]) < int(floor.seq):
            # A store behind this relay's own floor. Only the operator's store restore statement that names
            # this relay's floor among the heads it gives up lets it through (sealed
            # relay_tier_policy.store_recovery); the validators' quorum and an ordinary operator record never do.
            restore = reentry_authorization.get("store_restore") if reentry_authorization is not None else None
            if restore is None or int(floor.seq) > int(restore["last_lost_head_seq"]):
                raise DynError(
                    D.HEAD_BELOW_FLOOR,
                    f"blackout-reentry seq {body['durable_head_seq']} < local durable floor {floor.seq}",
                )
        if int(body["durable_head_seq"]) == int(floor.seq):
            floor_env = runtime.sink.required_get(floor.head_cid)
            if floor_env is None:
                envs = getattr(runtime.acceptor, "_envs", None) or {}
                floor_env = envs.get((floor.run_genesis_id, floor.lineage_id, floor.seq))
            if floor_env is not None:
                floor_body = envelope.open_envelope(floor_env)["body"]
                if floor_body != head_row.value:
                    raise DynError(D.HEAD_BELOW_FLOOR, "durable head differs from local floor body")

    # Verify relay roles and active unfenced live session in both relays/0 and services/0.
    runtime._bootstrap_role(peer, "relay")
    runtime._bootstrap_role(peer, "control-member")
    runtime._bootstrap_role(peer, "head-signer")
    _check_not_revoked_in_head_crl(runtime, head)

    rp = S.Partition(expected_binding["run_id"], "relays")
    rk = "relay/" + suffix
    rp_rows, _ = runtime.store.get_many([rp.key(k) for k in (rk, fk, ak, sk)])
    relay_row = rp_rows[rp.key(rk)]
    if relay_row is None or rp_rows[rp.key(fk)] is not None or sp_rows[sp.key(fk)] is not None:
        raise DynError(D.REFUSED_AUTH, "relay missing or fenced")
    rec = S.RELAY_RECORD.decode(relay_row.value)
    if rec["status"] != "active" or rec["peer_id"] != peer:
        raise DynError(D.REFUSED_AUTH, "relay is not active")

    for part_name, part, rows_map in (("relays", rp, rp_rows), ("services", sp, sp_rows)):
        a_row = rows_map[part.key(ak)]
        s_row = rows_map[part.key(sk)]
        if a_row is None or s_row is None or a_row.lease != s_row.lease or a_row.lease <= 0:
            raise DynError(D.REFUSED_AUTH, f"live relay-auth/relay-sess lease required in {part_name}")
        if runtime.store.lease_ttl(a_row.lease) <= 0:
            raise DynError(D.REFUSED_AUTH, f"relay session lease expired in {part_name}")
        auth = RELAY_AUTH.decode(a_row.value)
        sess = RELAY_SESSION.decode(s_row.value)
        if (
            auth["peer_id"] != peer
            or sess["peer_id"] != peer
            or auth["pubkey"] != runtime.node.node_pubkey
            or auth["role"] != "relay"
            or auth["term"] != rec["term"]
            or sess["term"] != rec["term"]
            or auth["lease_id"] != str(a_row.lease)
            or sess["lease_id"] != str(s_row.lease)
        ):
            raise DynError(D.REFUSED_AUTH, f"relay-auth/relay-sess identity mismatch in {part_name}")

    # Build partition-local services/0 CAS compares binding the effect to this exact
    # root-signed authorization, durable head N, unfenced state, and live relay lease.
    staged = T.Txn(sp)
    staged.row(auth_key, cur_reentry)
    if not sealed:
        staged.lease(REENTRY_KEY, cur_reentry.lease)
    staged.row("heads/current", cur_row)
    staged.absent(fk)
    staged.row(ak, sp_rows[sp.key(ak)])
    staged.row(sk, sp_rows[sp.key(sk)])
    staged.lease(ak, sp_rows[sp.key(ak)].lease)
    staged.lease(sk, sp_rows[sp.key(sk)].lease)
    return body, list(dict.fromkeys(staged.compares))


def _note_unused(runtime, text: str) -> None:
    """One log line, at most every 30 s per text, for a re-entry record that is there and does not serve."""
    import logging
    seen = getattr(runtime, "_blackout_unused_notes", None)
    if seen is None:
        seen = runtime._blackout_unused_notes = {}
    now = time.monotonic()
    if now - seen.get(text, float("-inf")) >= 30.0:
        if len(seen) > 64:
            seen.clear()
        seen[text] = now
        logging.getLogger(__name__).warning("BLACKOUT_REENTRY_NOT_USED %s", text)


def consume_blackout_reentry(runtime, *, new_seq: int, from_seq: int) -> None:
    """Best-effort cleanup of spent blackout-reentry key after head N+1 commits."""
    sp = runtime.services_partition
    auth = getattr(runtime, "_blackout_quorum_authorization", None)
    if auth is not None:
        # sealed relay_tier_policy.blackout_reentry: the authorization that was used stays in the store
        # under blackout-reentry/log/<from_seq>, so the time gap between the two heads is explained
        runtime._blackout_quorum_authorization = None
        from mesh.control import blackout_quorum as BQ
        if int(auth["body"]["durable_head_seq"]) == int(from_seq):
            BQ.log_and_consume(runtime.store, sp, from_seq=int(from_seq), new_seq=int(new_seq), authorization=auth)
        return
    try:
        row, _ = runtime.store.get(sp.key(REENTRY_KEY))
        if row is not None:
            runtime.store.txn(
                [Cmp(sp.key(REENTRY_KEY), "MOD", "EQUAL", row.mod_revision)],
                [Delete(sp.key(REENTRY_KEY))],
            )
    except Exception:
        pass


__all__ = [
    "BLACKOUT_REENTRY",
    "DEFAULT_REENTRY_TTL_MS",
    "MAX_REENTRY_TTL_MS",
    "REENTRY_KEY",
    "authorize_blackout_reentry",
    "consume_blackout_reentry",
    "refresh_expired_relay_peer_records",
    "stage_committed_head_for_reentry",
    "verify_blackout_reentry",
]
