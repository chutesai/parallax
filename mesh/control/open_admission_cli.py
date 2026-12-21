"""Operator & node-side open admission commands: admit_participant, join_fleet, revoke.

Library functions operate on any control store (etcd or in-memory test store)
and are exposed both via ``python -m mesh.control.open_admission_cli`` and via
``ops/launch/fine3/launch_common.py {admit_participant,join_fleet,revoke}``.
"""
from __future__ import annotations

import argparse
import base64
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import urllib.error
import urllib.request
from typing import Any, Mapping, Sequence

from mesh.control import capability_pages as CP
from mesh.control import open_admission as OA
from mesh.control import schema as S
from mesh.wire import cbor, envelope, ids
from mesh.wire.status import DynError, DynStatus as D


def _write_0600(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    fd = os.open(str(tmp), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        os.write(fd, data)
        os.fsync(fd)
    finally:
        os.close(fd)
    os.chmod(tmp, 0o600)
    os.replace(tmp, path)


def load_validator_seeds(spec_items: Sequence[str] | None, *, validator_dir: Path | None = None) -> dict[str, bytes]:
    """Load validator Ed25519 32-byte seeds from ``vid=path`` args and/or a directory of ``<vid>.seed`` files."""
    seeds: dict[str, bytes] = {}
    if validator_dir is not None and validator_dir.is_dir():
        for p in sorted(validator_dir.glob("*.seed")):
            vid = p.stem
            raw = p.read_bytes()
            if len(raw) != 32:
                raise DynError(D.REFUSED_BINDING, f"validator seed {p} must be 32 bytes")
            seeds[vid] = raw
    for item in (spec_items or ()):
        if "=" not in item:
            p = Path(item).resolve()
            vid = p.stem
        else:
            vid, raw_p = item.split("=", 1)
            p = Path(raw_p).resolve()
        raw = p.read_bytes()
        if len(raw) != 32:
            raise DynError(D.REFUSED_BINDING, f"validator seed {p} must be 32 bytes")
        seeds[vid.strip()] = raw
    if not seeds:
        raise DynError(D.REFUSED_SIGNATURE, "no validator seeds loaded")
    return seeds


def load_run_and_capability_table(
    work_dir: Path,
    *,
    require_production: bool = False,
    allow_legacy_unmarked: bool = False,
) -> tuple[dict[str, Any], dict[str, Any]]:
    from mesh.control import production_policy as _PP

    run_dir = work_dir / "run"
    ro = _PP.verify_and_enforce_run_object_file(
        run_dir / "run-object.cbor",
        require_production=require_production,
        allow_legacy_unmarked=allow_legacy_unmarked,
        where="open_admission_cli",
        as_system_exit=False,
    )
    cap_cid = ro["capability_limits"]
    cap_blob_path = work_dir / "blobs" / cap_cid.hex()
    if not cap_blob_path.is_file():
        cap_blob_path = run_dir / "capability-limits.cbor"
    if not cap_blob_path.is_file():
        # Search inside run_dir or relay_state blobs
        for cand in (
            run_dir / "blobs" / cap_cid.hex(),
            work_dir / "export_objects" / cap_cid.hex(),
        ):
            if cand.is_file():
                cap_blob_path = cand
                break
    if not cap_blob_path.is_file():
        # Fallback: extract from dependency-closure.cbor
        closure_path = run_dir / "dependency-closure.cbor"
        if closure_path.is_file():
            closure = cbor.decode(closure_path.read_bytes())
            blobs_map = closure.get("blobs") if isinstance(closure, dict) else None
            if isinstance(blobs_map, dict) and cap_cid in blobs_map:
                raw_cap = blobs_map[cap_cid]
                return ro, S.validate_capability_limits(raw_cap, ro)
        raise FileNotFoundError(f"capability_limits blob {cap_cid.hex()} not found under {work_dir}")
    raw_cap = cap_blob_path.read_bytes()
    return ro, S.validate_capability_limits(raw_cap, ro)


def open_etcd_store(work_dir: Path | None = None, *, etcd_endpoints: Sequence[str] | None = None, cluster_id_hex: str | None = None):
    from mesh.control.client import EtcdControlStore
    eps = list(etcd_endpoints or ())
    cid_hex = cluster_id_hex
    if not eps and work_dir is not None:
        info = json.loads((work_dir / "etcd_info.json").read_text(encoding="utf-8"))
        eps = list(info["endpoints"])
        cid_hex = cid_hex or info.get("cluster_id_hex")
    if not eps:
        raise ValueError("etcd endpoints required")
    cid_int = int(cid_hex, 16) if isinstance(cid_hex, str) and cid_hex else None
    return EtcdControlStore(eps, timeout=5.0, expected_cluster_id=cid_int)


def publish_attestation_allowlist(
    *,
    store: Any,
    run_object: dict[str, Any],
    digests: Sequence[bytes],
    epoch: int,
    validator_seeds: Mapping[str, bytes],
    now_ms: int | None = None,
) -> dict[str, Any]:
    ts = OA._now_ms_default(now_ms)
    reader = OA.OpenAdmissionStoreReader(store, run_object)
    raw = OA.build_attestation_allowlist(
        run_object=run_object,
        digests=digests,
        epoch=int(epoch),
        updated_at_ms=ts,
        validator_seeds=validator_seeds,
    )
    reader.put_allowlist(raw)
    return {
        "epoch": int(epoch),
        "digest_count": len(set(bytes(d) for d in digests)),
        "quorum_signers": sorted(validator_seeds),
    }


def admit_participant(
    *,
    store: Any,
    run_object: dict[str, Any],
    capability_table: dict[str, Any],
    validator_seeds: Mapping[str, bytes],
    participant_id: str | None = None,
    node_pubkey: bytes | None = None,
    capacity_class: str | None = None,
    attestation_digest: bytes | None = None,
    request_raw: bytes | None = None,
    incarnation_min: int = 1,
    incarnation_max: int = 200,
    ttl_ms: int | None = None,
    now_ms: int | None = None,
    attestation_verifier: OA.AttestationVerifier | None = None,
    page_size: int = CP.DEFAULT_PAGE_SIZE,
) -> dict[str, Any]:
    """Validator-side admission: verify request & attestation, quorum-sign record + capability pages, publish."""
    _vmap, _threshold, policy = OA.validator_map(run_object)
    ts = OA._now_ms_default(now_ms)
    reader = OA.OpenAdmissionStoreReader(store, run_object, attestation_verifier=attestation_verifier)

    req_doc: dict[str, Any] | None = None
    if request_raw is not None:
        req_doc = OA.verify_admission_request(request_raw, run_object=run_object)
    elif participant_id is not None and node_pubkey is None:
        req_doc = reader.read_request(participant_id)
        if req_doc is None:
            raise DynError(D.REFUSED_CAPACITY, f"no admission request found for {participant_id}")

    if req_doc is not None:
        pid = str(req_doc["participant_id"])
        pub = bytes(req_doc["node_pubkey"])
        cclass = str(capacity_class or req_doc["capacity_class"])
        if cclass != req_doc["capacity_class"]:
            raise DynError(D.REFUSED_CAPACITY, "capacity_class disagrees with signed admission request")
        raw_digest = attestation_digest if attestation_digest is not None else req_doc.get("attestation_digest")
        digest = bytes(raw_digest) if raw_digest is not None else None
    else:
        if node_pubkey is None or capacity_class is None:
            raise DynError(D.REFUSED_BINDING, "node_pubkey and capacity_class required when no request is supplied")
        pub = bytes(node_pubkey)
        pid = participant_id or ids.participant_id(pub)
        if ids.participant_id(pub) != pid:
            raise DynError(D.REFUSED_BINDING, "participant_id does not match node_pubkey")
        cclass = str(capacity_class)
        digest = bytes(attestation_digest) if attestation_digest is not None else bytes(32)

    if reader.is_revoked(pid, incarnation_min):
        raise DynError(D.REVOKED, f"participant {pid} is revoked and cannot be admitted")
    OA.check_admission_limits(
        store,
        run_object,
        participant_id=pid,
        capacity_class=cclass,
        now_ms=ts,
    )

    verifier = attestation_verifier
    if verifier is None and policy["require_attestation"]:
        verifier = OA.ValidatorSignedAllowlistVerifier(reader)
    if verifier is not None:
        ok = bool(verifier(digest, req_doc or {"participant_id": pid, "capacity_class": cclass}, run_object))
        if not ok:
            raise DynError(D.REFUSED_AUTH, "attestation digest rejected by verifier")

    eff_ttl = int(policy["default_record_ttl_ms"] if ttl_ms is None else ttl_ms)
    if not (1 <= eff_ttl <= int(policy["max_record_ttl_ms"])):
        raise DynError(D.REFUSED_POLICY, f"ttl_ms {eff_ttl} exceeds max_record_ttl_ms {policy['max_record_ttl_ms']}")
    expires_at_ms = ts + eff_ttl

    admit_raw = OA.build_admission_record(
        run_object=run_object,
        participant_id=pid,
        node_pubkey=pub,
        capacity_class=cclass,
        incarnation_min=int(incarnation_min),
        incarnation_max=int(incarnation_max),
        admitted_at_ms=ts,
        expires_at_ms=expires_at_ms,
        attestation_digest=digest,
        validator_seeds=validator_seeds,
    )
    verified_rec = OA.verify_admission_record(
        admit_raw,
        run_object=run_object,
        participant_id=pid,
        node_pubkey=pub,
        capacity_class=cclass,
        now_ms=ts,
    )

    base_row = CP.non_owner_class_row(capability_table, cclass)
    pages = CP.build_subject_pages(
        run_object=run_object,
        table=capability_table,
        participant_id=pid,
        capacity_class=cclass,
        base_class_row=base_row,
        incarnation_min=int(incarnation_min),
        incarnation_max=int(incarnation_max),
        admitted_at_ms=ts,
        expires_at_ms=expires_at_ms,
        validator_seeds=validator_seeds,
        page_size=int(page_size),
    )
    for page_idx, raw_page in pages:
        reader.put_capability_page(raw_page, pid, page_idx)
    reader.put_admission_record(admit_raw, pid, now_ms=ts, validator_seeds=validator_seeds)

    return {
        "participant_id": pid,
        "record_id": verified_rec["record_id"],
        "capacity_class": cclass,
        "incarnation_min": int(incarnation_min),
        "incarnation_max": int(incarnation_max),
        "admitted_at_ms": ts,
        "expires_at_ms": expires_at_ms,
        "pages_written": len(pages),
        "quorum_signers": sorted(validator_seeds),
    }


def prepare_join_fleet(
    *,
    run_object: dict[str, Any],
    volume_dir: Path,
    capacity_class: str,
    attestation_digest: bytes | None = None,
    store: Any | None = None,
    request_out: Path | None = None,
    now_ms: int | None = None,
) -> dict[str, Any]:
    """Node-side setup: generate fresh 0600 Package-B NodeIdentity (or reuse on rejoin) & submit PoP admission request."""
    from mesh.identity.keys import (
        _atomic_write as _id_write,
        _decode_node_key as _dec_nk,
        _encode_node_key as _enc_nk,
        _prepare_volume as _prep_vol,
    )

    volume_dir = _prep_vol(Path(volume_dir).resolve())
    key_path = volume_dir / "node.key"
    if key_path.is_file():
        raw_key = key_path.read_bytes()
        if len(raw_key) == 68:
            seed = _dec_nk(raw_key)
        elif len(raw_key) == 32:
            seed = raw_key
        else:
            raise DynError(D.REFUSED_BINDING, f"existing {key_path} is not a valid Ed25519 node.key")
        pub = OA.public_from_seed(seed)
    else:
        seed = os.urandom(32)
        pub = OA.public_from_seed(seed)
        peer = ids.peer_id(pub)
        _id_write(key_path, _enc_nk(seed))
        _id_write(volume_dir / "node.seq", cbor.encode({"peer_id": peer, "last_seq": 1}))
        _id_write(volume_dir / "launch_generation", b"1")
        _id_write(volume_dir / "join.seq", cbor.encode({"peer_id": peer, "sequences": {}}))
    pid = ids.participant_id(pub)
    pub_path = volume_dir / "node.pub"
    if not pub_path.is_file():
        pub_path.write_bytes(pub)
    token_path = volume_dir / "join.token"
    if not token_path.is_file():
        _write_0600(token_path, OA.OPEN_ADMIT_TOKEN)

    digest = bytes(attestation_digest) if attestation_digest is not None else bytes(32)
    req_raw = OA.build_admission_request(
        run_object=run_object,
        node_seed=seed,
        capacity_class=capacity_class,
        attestation_digest=digest,
        requested_at_ms=now_ms,
    )
    if request_out is not None:
        Path(request_out).parent.mkdir(parents=True, exist_ok=True)
        Path(request_out).write_bytes(req_raw)
    if store is not None:
        reader = OA.OpenAdmissionStoreReader(store, run_object)
        reader.put_request(req_raw, pid)
    return {
        "participant_id": pid,
        "pubkey_hex": pub.hex(),
        "capacity_class": capacity_class,
        "volume_dir": str(volume_dir),
        "token_file": str(token_path),
        "request_bytes_len": len(req_raw),
    }


def wait_for_admission(
    *,
    store: Any,
    run_object: dict[str, Any],
    capability_table: dict[str, Any] | None,
    participant_id: str,
    capacity_class: str,
    incarnation: int = 1,
    timeout_s: float = 120.0,
    poll_interval_s: float = 0.25,
    now_ms: int | None = None,
) -> dict[str, Any]:
    """Node-side wait: poll control store until validator-quorum-signed admission & capability page verify locally."""
    reader = OA.OpenAdmissionStoreReader(store, run_object)
    deadline = time.monotonic() + float(timeout_s)
    last_err: Exception | None = None
    while True:
        try:
            rec, _raw = reader.verify_participant(
                participant_id,
                incarnation,
                capacity_class=capacity_class,
                now_ms=now_ms,
            )
            if capability_table is not None:
                CP.lookup_subject_row(
                    reader,
                    table=capability_table,
                    run_object=run_object,
                    capacity_class=capacity_class,
                    participant_id=participant_id,
                    incarnation=incarnation,
                    now_ms=now_ms,
                )
            return rec
        except DynError as exc:
            if exc.status == D.REVOKED:
                raise
            last_err = exc
        if time.monotonic() >= deadline:
            raise DynError(D.REFUSED_DEADLINE, f"timed out waiting for admission of {participant_id}: {last_err}")
        time.sleep(min(float(poll_interval_s), max(0.05, deadline - time.monotonic())))


def revoke_participant(
    *,
    store: Any,
    run_object: dict[str, Any],
    participant_id: str,
    validator_seeds: Mapping[str, bytes],
    reason: str = "operator-revoke",
    min_incarnation: int = 1,
    now_ms: int | None = None,
) -> dict[str, Any]:
    """Validator-side revocation: quorum-sign revocation record and publish to control store."""
    ts = OA._now_ms_default(now_ms)
    reader = OA.OpenAdmissionStoreReader(store, run_object)
    raw = OA.build_revocation_record(
        run_object=run_object,
        participant_id=participant_id,
        revoked_at_ms=ts,
        reason=reason,
        validator_seeds=validator_seeds,
        min_incarnation=int(min_incarnation),
    )
    verified = OA.verify_revocation_record(raw, run_object=run_object, participant_id=participant_id)
    reader.put_revocation_record(raw, participant_id, validator_seeds=validator_seeds)
    return {
        "participant_id": participant_id,
        "revoke_id": verified["revoke_id"],
        "min_incarnation": int(min_incarnation),
        "revoked_at_ms": ts,
        "reason": reason,
        "quorum_signers": sorted(validator_seeds),
    }


def _load_run_object_only(
    *,
    run_object_path: Path | None = None,
    trust_dir: Path | None = None,
    work_dir: Path | None = None,
) -> dict[str, Any]:
    candidates: list[Path] = []
    if run_object_path is not None:
        candidates.append(Path(run_object_path).resolve())
    if trust_dir is not None:
        candidates.append(Path(trust_dir).resolve() / "run-object.cbor")
    if work_dir is not None:
        candidates.append(Path(work_dir).resolve() / "run" / "run-object.cbor")
    for cand in candidates:
        if cand.is_file():
            return S.RUN_OBJECTS.decode(envelope.open_envelope(cand.read_bytes())["body"])
    raise FileNotFoundError(f"run-object.cbor not found in {[str(c) for c in candidates]}")


# ---- a join that is told to come back later comes back --------------------------------------------
# The admission coordinator answers HTTP 429 (its rate per address, its worker pool) and 503 (busy)
# to requests it has NOT processed.  A join client that gives up on the first such answer loses its
# join for good when twenty machines behind one address start together.  Both join clients (this
# command and the learner's own admission request) repeat such a request, and only such a request:
# a refusal (400, 403, ...) is an answer and is never asked again.
ADMIT_RETRY_STATUSES = (429, 503)
ADMIT_RETRY_BUDGET_S = 300.0        # all waiting for one admission, in total
ADMIT_RETRY_FIRST_WAIT_S = 0.5      # doubles after each try
ADMIT_RETRY_MAX_WAIT_S = 30.0       # one wait, also when the service names a longer one


def retry_after_seconds(headers: Any = None, body: Any = None) -> float | None:
    """The wait the service asked for: the ``Retry-After`` header in seconds, or a ``retry_after_s``
    field of its JSON answer.  None when it named none (or something unreadable)."""
    for raw in (
        (headers.get("Retry-After") if headers is not None and hasattr(headers, "get") else None),
        (body.get("retry_after_s") if isinstance(body, Mapping) else None),
    ):
        try:
            value = float(raw)
        except (TypeError, ValueError):
            continue
        if value >= 0.0:
            return value
    return None


def call_with_admission_retry(
    call,
    *,
    budget_s: float = ADMIT_RETRY_BUDGET_S,
    first_wait_s: float = ADMIT_RETRY_FIRST_WAIT_S,
    max_wait_s: float = ADMIT_RETRY_MAX_WAIT_S,
    sleep=time.sleep,
    clock=time.monotonic,
    jitter=None,
    on_retry=None,
) -> tuple[int, dict[str, Any], int]:
    """``call()`` returns ``(http status, JSON answer, wait the service named or None)``.  It is made
    again only after a 429 or 503, after a wait that doubles from ``first_wait_s`` (each wait drawn
    between half of it and all of it, so machines that started together do not come back together;
    a wait the service names is honoured, up to ``max_wait_s``), and only while the waits fit into
    ``budget_s`` in total.  Returns the last ``(status, answer, number of calls made)``."""
    import random as _random

    draw = jitter if jitter is not None else _random.random
    deadline = clock() + max(0.0, float(budget_s))
    step = max(0.01, float(first_wait_s))
    calls = 0
    while True:
        code, body, named = call()
        calls += 1
        if int(code) not in ADMIT_RETRY_STATUSES:
            return int(code), body, calls
        if named is not None:
            # never less than a short pause: a service that names 0 is not asked again in a tight loop
            wait = min(float(max_wait_s), max(0.05, min(1.0, float(first_wait_s)), float(named)))
        else:
            wait = min(float(max_wait_s), step) * (0.5 + 0.5 * float(draw()))
        if clock() + wait > deadline:
            return int(code), body, calls           # the budget is used up: the caller reports the refusal
        if on_retry is not None:
            on_retry(int(code), calls, wait)
        sleep(wait)
        step = min(float(max_wait_s), step * 2.0)


def admission_tls_context(url: str, run_object: Mapping[str, Any] | None, *, ca_file: Path | str | None):
    """The TLS context a caller of the admission coordinator must use, or None when the run does
    not seal ``transport_security.tls_required`` (plain HTTP, as before).

    Sealed: an ``http://`` URL is refused by name, and only the run CA whose digest the run
    object seals is trusted (the CA file is checked against that pin before use)."""
    import ssl
    from mesh.runtime.backbone import pq_kex, tls as btls

    if not btls.is_sealed_tls_required(run_object):
        return None
    if not str(url).strip().lower().startswith("https://"):
        raise RuntimeError(f"REFUSED_ADMISSION_TLS: the sealed RunObject requires TLS; plaintext admission URL {url!r} is refused")
    if not ca_file or not Path(ca_file).is_file():
        raise RuntimeError(f"REFUSED_ADMISSION_TLS: the run CA file is required to reach {url!r} (got {str(ca_file)!r})")
    ca_pem = Path(ca_file).read_bytes()
    pin = btls.get_sealed_run_ca_sha256(run_object)
    if pin is None:
        raise RuntimeError("REFUSED_ADMISSION_TLS: the sealed RunObject carries no run_ca_sha256 to pin the admission server to")
    try:
        btls.verify_ca_pin(ca_pem, pin)
    except RuntimeError as exc:
        raise RuntimeError(f"REFUSED_ADMISSION_TLS: {exc}") from None
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    ctx.minimum_version = ssl.TLSVersion.TLSv1_2
    ctx.verify_mode = ssl.CERT_REQUIRED
    ctx.check_hostname = True
    ctx.load_verify_locations(cadata=ca_pem.decode("utf-8"))
    return pq_kex.apply_to_context(ctx, what="admission client")


def refuse_unpinned_admission_server(err: BaseException, url: str) -> None:
    """Name the refusal when the admission server's certificate chain is not the pinned run CA."""
    import ssl

    reason = getattr(err, "reason", err)
    if isinstance(reason, ssl.SSLError) or isinstance(err, ssl.SSLError):
        raise RuntimeError(
            f"REFUSED_ADMISSION_TLS: admission server {url!r} did not prove the pinned run CA: {reason}"
        ) from None


def _post_json_once(url: str, path: str, payload: Mapping[str, Any], *, timeout_s: float = 30.0,
                    ssl_context: Any = None) -> tuple[int, dict[str, Any], float | None]:
    req = urllib.request.Request(
        f"{str(url).rstrip('/')}{path}",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=float(timeout_s), context=ssl_context) as resp:
            return int(resp.status), json.loads(resp.read().decode("utf-8")), None
    except urllib.error.HTTPError as err:
        raw = err.read().decode("utf-8", errors="replace")
        try:
            body = json.loads(raw)
            if not isinstance(body, dict):
                body = {"error": raw}
        except ValueError:
            body = {"error": raw}
        body.setdefault("_raw", raw)
        return int(err.code), body, retry_after_seconds(err.headers, body)
    except urllib.error.URLError as err:
        if ssl_context is not None:
            refuse_unpinned_admission_server(err, url)
        raise


def _run_ca_file(args: Any) -> Path | None:
    """Where the caller's copy of the run CA is: --tls-ca, the trust bundle, or the kit."""
    cands = [getattr(args, "tls_ca", None)]
    for base, rel in ((getattr(args, "trust_dir", None), "tls_ca.crt"),
                      (getattr(args, "work_dir", None), "trust/tls_ca.crt"),
                      (getattr(args, "work_dir", None), "pki/tls_ca.crt")):
        if base is not None:
            cands.append(Path(base) / rel)
    for c in cands:
        if c is not None and Path(c).is_file():
            return Path(c)
    return None


def post_admit_through_connection_errors(url: str, payload: Mapping[str, Any], *, fresh_payload, timeout_s: float,
                                         retry_budget_s: float, connect_retry_s: float = 0.0, sleep=time.sleep,
                                         clock=time.monotonic, ssl_context: Any = None) -> dict[str, Any]:
    """``POST /admit``. With ``connect_retry_s`` > 0 (sealed relay_tier_policy.wide_area.admit_connect_retry_s) a
    request that got NO answer (the connection failed, was cut, or timed out) is followed, after a pause that
    doubles from 1 s, by a NEW request from ``fresh_payload()`` for at most that long in all. An answer of the
    service, whatever it says, is never asked again here (429 and 503 have their own rule in ``_post_json``).
    A new request and not the same one: the service refuses a request it has seen as a replay, and whether
    the lost one was processed cannot be known. With 0: one request, as before."""
    deadline = clock() + max(0.0, float(connect_retry_s))
    pause = 1.0
    while True:
        try:
            # (ssl_context: the run's pinned admission context of the join command; every request of the loop,
            #  the first and each new one after no answer, goes out on it)
            return _post_json(url, "/admit", payload, timeout_s=timeout_s, retry_budget_s=retry_budget_s,
                              ssl_context=ssl_context)
        except (urllib.error.URLError, OSError) as exc:
            if isinstance(exc, urllib.error.HTTPError) or clock() + pause > deadline:
                raise
            print(json.dumps({"stage": "admission_connection_retry", "error": type(exc).__name__, "wait_s": pause},
                             sort_keys=True), file=sys.stderr, flush=True)
            sleep(pause)
            pause = min(30.0, pause * 2.0)
            payload = fresh_payload()


def _post_json(url: str, path: str, payload: Mapping[str, Any], *, timeout_s: float = 30.0,
               retry_budget_s: float = 0.0, ssl_context: Any = None) -> dict[str, Any]:
    """One POST; with ``retry_budget_s`` > 0 a 429 or 503 answer is waited out (see
    ``call_with_admission_retry``).  Any other HTTP error, and a 429 or 503 that outlasts the budget,
    raises as before."""
    def _note(code: int, calls: int, wait: float) -> None:
        print(json.dumps({"stage": "admission_retry", "http": code, "attempt": calls, "wait_s": round(wait, 2)},
                         sort_keys=True), file=sys.stderr, flush=True)

    code, body, calls = call_with_admission_retry(
        lambda: _post_json_once(url, path, payload, timeout_s=timeout_s, ssl_context=ssl_context),
        budget_s=float(retry_budget_s), on_retry=_note,
    )
    if code >= 400:
        raw = body.pop("_raw", None) if isinstance(body, dict) else None
        tries = f" after {calls} attempts" if calls > 1 else ""
        raise RuntimeError(f"coordinator {path} returned HTTP {code}{tries}: {raw if raw is not None else body}") from None
    return body


def main(argv: Sequence[str] | None = None) -> int:
    # Multi-seed admit_participant CLI command is removed (Item 7); refuse explicitly.
    raw_argv = list(argv) if argv is not None else list(sys.argv[1:])
    if raw_argv and str(raw_argv[0]) == "admit_participant":
        raise SystemExit(
            "REFUSED_MULTI_SEED_COMMAND: multi-seed admit_participant CLI is removed; "
            "run isolated validator signers + admission-coordinator and use 'join_fleet --coordinator-url'"
        )

    ap = argparse.ArgumentParser(description="Open admission operator and node commands")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_join = sub.add_parser("join_fleet", help="Node-side: generate identity, request admission via coordinator, verify, train")
    p_join.add_argument("--work-dir", type=Path, default=None)
    p_join.add_argument("--run-object", type=Path, default=None, help="Signed run-object.cbor (no etcd access needed)")
    p_join.add_argument("--trust-dir", type=Path, default=None, help="Trust bundle directory containing run-object.cbor")
    p_join.add_argument("--coordinator-url", default="", help="Admission coordinator HTTP URL (preferred; zero direct etcd access)")
    p_join.add_argument("--tls-ca", type=Path, default=None, help="Run CA file (default: the trust bundle or the kit); needed when the run seals TLS")
    p_join.add_argument("--name", required=True)
    p_join.add_argument("--volume-dir", type=Path, default=None)
    p_join.add_argument("--capacity-class", default="spark-gb10-128")
    p_join.add_argument("--attestation-digest-hex", default=None)
    p_join.add_argument("--request-out", type=Path, default=None)
    p_join.add_argument("--wait-timeout-s", type=float, default=120.0)
    p_join.add_argument("--admit-retry-budget-s", type=float, default=ADMIT_RETRY_BUDGET_S,
                        help="how long in total to wait out 'come back later' answers (HTTP 429/503) of the "
                             "admission coordinator before giving up; 0: give up on the first")
    p_join.add_argument("--prepare-only", action="store_true")
    p_join.add_argument("--submit-only", action="store_true")
    p_join.add_argument("--pxp2p", default=None)
    p_join.add_argument("--status-port", type=int, default=None)
    p_join.add_argument("--python-bin", default=sys.executable)

    p_rev = sub.add_parser("revoke", help="Operator-side: revoke participant via admission coordinator (no direct etcd/multi-seed)")
    p_rev.add_argument("--work-dir", type=Path, default=None)
    p_rev.add_argument("--run-object", type=Path, default=None)
    p_rev.add_argument("--coordinator-url", default="", help="Admission coordinator HTTP URL (required; zero direct etcd access)")
    p_rev.add_argument("--tls-ca", type=Path, default=None, help="Run CA file (default: the kit); needed when the run seals TLS")
    p_rev.add_argument("--operator-seed-file", type=Path, default=None, help="Sealed revocation operator 32-byte Ed25519 seed")
    p_rev.add_argument("--participant-id", required=True)
    p_rev.add_argument("--reason", default="operator-revoke")
    p_rev.add_argument("--min-incarnation", type=int, default=1)

    p_al = sub.add_parser("allowlist_attestation", help="Validator-side: quorum-sign and publish attestation allow-list")
    p_al.add_argument("--work-dir", required=True, type=Path)
    p_al.add_argument("--digest-hex", action="append", required=True)
    p_al.add_argument("--epoch", type=int, default=1)
    p_al.add_argument("--validator-key", action="append", default=[])
    p_al.add_argument("--validator-dir", type=Path, default=None)

    args = ap.parse_args(argv)

    # Coordinator-backed join_fleet: NEVER opens etcd directly (Item 6)
    if args.cmd == "join_fleet" and str(args.coordinator_url or "").strip():
        ro = _load_run_object_only(
            run_object_path=args.run_object,
            trust_dir=args.trust_dir,
            work_dir=args.work_dir,
        )
        if args.volume_dir is not None:
            vol = args.volume_dir.resolve()
        elif args.work_dir is not None:
            vol = args.work_dir.resolve() / "participants" / args.name
        else:
            raise SystemExit("join_fleet requires --volume-dir (or --work-dir)")
        req_path = args.request_out if args.request_out is not None else (vol / "admit-request.cbor")
        digest = bytes.fromhex(args.attestation_digest_hex) if args.attestation_digest_hex else None
        prep = prepare_join_fleet(
            run_object=ro,
            volume_dir=vol,
            capacity_class=args.capacity_class,
            attestation_digest=digest,
            store=None,
            request_out=req_path,
        )
        print(json.dumps({"stage": "prepared", **prep}, sort_keys=True), flush=True)
        if args.submit_only:
            return 0
        def _fresh_request() -> dict[str, Any]:
            # a NEW signed request (new nonce) with the same node key: the service refuses a repeated one as a replay
            again = prepare_join_fleet(run_object=ro, volume_dir=vol, capacity_class=args.capacity_class,
                                       attestation_digest=digest, store=None, request_out=req_path)
            print(json.dumps({"stage": "prepared_again", **again}, sort_keys=True), flush=True)
            return {"admission_request_b64": base64.b64encode(Path(req_path).read_bytes()).decode("ascii")}

        from mesh.control import wide_area as _wide_area
        req_raw = Path(req_path).read_bytes()
        resp = post_admit_through_connection_errors(
            args.coordinator_url,
            {"admission_request_b64": base64.b64encode(req_raw).decode("ascii")},
            fresh_payload=_fresh_request,
            timeout_s=args.wait_timeout_s,
            retry_budget_s=args.admit_retry_budget_s,
            ssl_context=admission_tls_context(args.coordinator_url, ro, ca_file=_run_ca_file(args)),
            connect_retry_s=float(_wide_area.value(ro, "admit_connect_retry_s") or 0),
        )
        if not resp.get("ok") or not resp.get("record_b64"):
            raise SystemExit(f"coordinator refused admission: {resp}")
        rec_raw = base64.b64decode(resp["record_b64"])
        rec_doc = OA.verify_admission_record(
            rec_raw,
            run_object=ro,
            participant_id=prep["participant_id"],
            node_pubkey=bytes.fromhex(prep["pubkey_hex"]),
            capacity_class=args.capacity_class,
        )
        (vol / "admit-record.cbor").write_bytes(rec_raw)
        if resp.get("join_token_b64"):
            _write_0600(vol / "join.token", base64.b64decode(resp["join_token_b64"]))
        print(
            json.dumps(
                {
                    "stage": "admitted",
                    "participant_id": prep["participant_id"],
                    "record_id": rec_doc["record_id"],
                    "record_seq": rec_doc.get("record_seq", 1),
                    "log_seq": resp.get("log_seq"),
                    "expires_at_ms": rec_doc["expires_at_ms"],
                    "quorum_signers": resp.get("quorum_signers"),
                },
                sort_keys=True,
            ),
            flush=True,
        )
        if args.prepare_only:
            return 0
        if args.work_dir is None:
            return 0
        work = args.work_dir.resolve()
        sup_cmd = [
            args.python_bin,
            str(Path(__file__).resolve().parents[2] / "ops" / "launch" / "fine3" / "launch_common.py"),
            "supervisor",
            "--work-dir", str(work),
            "--name", args.name,
            "--volume-dir", str(vol),
            "--token-file", str(vol / "join.token"),
            "--capacity-class", args.capacity_class,
        ]
        if args.pxp2p:
            sup_cmd += ["--pxp2p", args.pxp2p]
        if args.status_port is not None:
            sup_cmd += ["--status-port", str(args.status_port)]
        return subprocess.call(sup_cmd)

    # Coordinator-backed revoke is the ONLY supported CLI revoke path (Item 7: multi-seed direct etcd revoke removed)
    if args.cmd == "revoke":
        if not str(args.coordinator_url or "").strip():
            raise SystemExit(
                "REFUSED_MULTI_SEED_COMMAND: multi-seed direct etcd revoke is removed; "
                "pass --coordinator-url and --operator-seed-file"
            )
        ro = _load_run_object_only(run_object_path=args.run_object, work_dir=args.work_dir)
        if args.operator_seed_file is None:
            raise SystemExit("revoke via --coordinator-url requires --operator-seed-file")
        rev_req = OA.build_revocation_request(
            run_object=ro,
            participant_id=args.participant_id,
            reason=args.reason,
            min_incarnation=args.min_incarnation,
            operator_seed=args.operator_seed_file.read_bytes(),
        )
        resp = _post_json(
            args.coordinator_url,
            "/revoke",
            {"revoke_request_b64": base64.b64encode(rev_req).decode("ascii")},
            ssl_context=admission_tls_context(args.coordinator_url, ro, ca_file=_run_ca_file(args)),
        )
        print(json.dumps(resp, indent=2, sort_keys=True), flush=True)
        return 0 if resp.get("ok") else 1

    if args.work_dir is None:
        raise SystemExit("--work-dir required when --coordinator-url is not specified")
    work = args.work_dir.resolve()
    ro, table = load_run_and_capability_table(work)
    store = open_etcd_store(work)

    if args.cmd == "allowlist_attestation":
        vdir = args.validator_dir or (work / "keys" / "validators")
        vseeds = load_validator_seeds(args.validator_key, validator_dir=(None if args.validator_key else vdir))
        res = publish_attestation_allowlist(
            store=store,
            run_object=ro,
            digests=[bytes.fromhex(h) for h in args.digest_hex],
            epoch=args.epoch,
            validator_seeds=vseeds,
        )
        print(json.dumps(res, indent=2, sort_keys=True), flush=True)
        return 0

    if args.cmd == "join_fleet":
        vol = (args.volume_dir.resolve() if args.volume_dir else (work / "participants" / args.name))
        digest = bytes.fromhex(args.attestation_digest_hex) if args.attestation_digest_hex else None
        prep = prepare_join_fleet(
            run_object=ro,
            volume_dir=vol,
            capacity_class=args.capacity_class,
            attestation_digest=digest,
            store=store,
            request_out=args.request_out,
        )
        print(json.dumps({"stage": "prepared", **prep}, sort_keys=True), flush=True)
        if args.submit_only:
            return 0
        rec = wait_for_admission(
            store=store,
            run_object=ro,
            capability_table=table,
            participant_id=prep["participant_id"],
            capacity_class=args.capacity_class,
            timeout_s=args.wait_timeout_s,
        )
        print(json.dumps({"stage": "admitted", "participant_id": prep["participant_id"], "record_id": rec["record_id"]}, sort_keys=True), flush=True)
        if args.prepare_only:
            return 0
        # Launch the real node supervisor entry to hydrate and train!
        cluster_info = json.loads((work / "cluster_info.json").read_text(encoding="utf-8"))
        repo_root = Path(__file__).resolve().parents[2]
        launch_common = repo_root / "ops" / "launch" / "fine3" / "launch_common.py"
        backend = "cuda" if args.capacity_class == "spark-gb10-128" else "mlx-metal"
        argv_sup = [
            args.python_bin,
            "-u",
            str(launch_common),
            "supervisor",
            "--name",
            args.name,
            "--bootstrap",
            str(cluster_info["bootstrap"]),
            "--volume",
            str(vol),
            "--token-file",
            str(vol / "join.token"),
            "--package-digest",
            str(cluster_info["package_digest"]),
            "--trust-dir",
            str(cluster_info["trust_dir"]),
            "--image-class-file",
            str(cluster_info["image_class_file"]),
            "--capacity-class",
            args.capacity_class,
            "--backend",
            backend,
        ]
        if args.status_port is not None:
            argv_sup.extend(["--status-port", str(int(args.status_port))])
        if args.pxp2p:
            argv_sup.extend(["--pxp2p", str(args.pxp2p)])
        elif cluster_info.get("pxp2p_bin"):
            argv_sup.extend(["--pxp2p", str(cluster_info["pxp2p_bin"])])
        proc = subprocess.run(argv_sup)
        return int(proc.returncode)

    raise SystemExit(f"unknown cmd {args.cmd}")


if __name__ == "__main__":
    raise SystemExit(main())
