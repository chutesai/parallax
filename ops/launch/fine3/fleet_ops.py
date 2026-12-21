#!/usr/bin/env python3
"""Operator commands for a trusted node under attack (see RUNBOOK_UNDER_ATTACK.md).

    fleet_ops.py relay init      on the NEW relay host: make its node key, print its public key
    fleet_ops.py relay certify   operator: role certificate (and TLS certificate) for that key
    fleet_ops.py relay record    on the relay host: the signed candidate record for its address
    fleet_ops.py relay admit     operator: validators probe and vote, a live relay commits
    fleet_ops.py relay retire    operator: retire a relay's record (dead or alive)
    fleet_ops.py relay move      operator: same key, new address (retire, then admit again)
    fleet_ops.py relay seat      operator: give a trunk seat to another relay key (sealed relay_ids)
    fleet_ops.py voter replace   operator: a control store voter's member at a new address
    fleet_ops.py validator rotate  operator: one validator key out, one in (sealed validator_quorum.rotation)
    fleet_ops.py bootstrap publish operator: the quorum-signed bootstrap record (sealed signed_bootstrap)
    fleet_ops.py status          what the control store says now: relays, seats, voters

Every changing command has ``--dry-run`` (prints what it would do and every refusal, changes
nothing) and refuses an unsafe state unless the operator names the override it needs. No command
holds a validator key: validators sign in their own processes. The operator seed and, for a new
address, the run CA key are read from the files the operator names.
"""
from __future__ import annotations

import argparse
import json
import socket
import sys
import time
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[3]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from mesh.control import relay_membership as rm  # noqa: E402
from mesh.control import schema as S  # noqa: E402
from mesh.control.client import EtcdControlStore  # noqa: E402
from mesh.wire import cbor, envelope, ids  # noqa: E402


class Refused(SystemExit):
    """An unsafe state. The message says what is unsafe and which flag overrides it (if any)."""

    def __init__(self, msg: str) -> None:
        super().__init__(f"REFUSED: {msg}")


def _out(doc: dict[str, Any]) -> None:
    print(json.dumps(doc, indent=2, sort_keys=True, default=lambda o: o.hex() if isinstance(o, (bytes, bytearray)) else str(o)))


# The control service key the operator named (``--control-pubkey-file``): when set, every read of the
# run object verifies its signature with it.  The run directory holds no trust anchor of its own, so
# without the parameter the file is read as the operator's own, as before.
_CONTROL_PUBKEY_FILE: Path | None = None


def _run_object(run_dir: Path, *, control_pubkey_file: Path | None = None) -> dict[str, Any]:
    raw = (Path(run_dir) / "run-object.cbor").read_bytes()
    anchor = control_pubkey_file or _CONTROL_PUBKEY_FILE
    if anchor:
        pub = Path(anchor).read_bytes()
        if len(pub) != 32:
            raise Refused(f"the control key file {anchor} must hold exactly 32 bytes (an Ed25519 public key)")
        try:
            envelope.verify("run-object", raw, pub)
        except Exception as exc:  # noqa: BLE001 - one reason for the operator
            raise Refused(f"the run object's signature does not verify with the control key given: {str(exc)[:160]}") from exc
    return S.RUN_OBJECTS.decode(envelope.open_envelope(raw)["body"])


def _host_of(endpoint: str) -> str:
    ep = str(endpoint).strip()
    if "://" in ep:
        ep = ep.split("://", 1)[1]
    ep = ep.split("/", 1)[0]
    if ep.startswith("["):
        return ep[1:].split("]", 1)[0]
    return ep.rsplit(":", 1)[0] if ep.count(":") == 1 else ep


def _is_loopback(endpoint: str) -> bool:
    """Only a literal loopback address or the name ``localhost``; any other name is another host."""
    import ipaddress

    host = _host_of(endpoint)
    if host.lower() == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def _seed_file(path) -> bytes:
    """A key file is exactly 32 bytes: anything else is not the key the operator thinks it is."""
    try:
        raw = Path(path).read_bytes()
    except OSError as exc:
        raise Refused(f"cannot read the key file {path}: {exc}") from exc
    if len(raw) != 32:
        raise Refused(f"the key file {path} holds {len(raw)} bytes; a seed is exactly 32 bytes")
    return raw


def _store(args) -> EtcdControlStore:
    eps = [(e.strip() if "://" in e else f"http://{e.strip()}") for e in str(args.etcd_endpoints).split(",") if e.strip()]
    cid = str(getattr(args, "etcd_cluster_id", "") or "").strip()
    for ep in eps:
        if _is_loopback(ep):
            continue
        if not ep.lower().startswith("https://"):
            raise Refused(f"the control store endpoint {ep} is not on this host and is not https://: an operator "
                          "command does not speak to a store at another address in clear")
        if not cid:
            raise Refused(f"the control store endpoint {ep} is not on this host: give --etcd-cluster-id (the store "
                          "this run was sealed on), or the command acts on whatever store answers there")
    return EtcdControlStore(eps, timeout=5.0, **({"expected_cluster_id": int(cid, 16)} if cid else {}))


def _binding(ro: dict[str, Any]) -> dict[str, Any]:
    return {k: ro[k] for k in ("run_id", "run_genesis_id", "lineage_id")}


def _b58(data: bytes) -> str:
    alphabet = "123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz"
    n, chars = int.from_bytes(data, "big"), []
    while n:
        n, r = divmod(n, 58)
        chars.append(alphabet[r])
    return "1" * (len(data) - len(data.lstrip(b"\0"))) + "".join(reversed(chars))


def relay_rows(store, run_id: str) -> list[dict[str, Any]]:
    from mesh.control import relays as _relays

    rows, _rev = _relays._rows(store, S.Partition(run_id, "relays"))
    return [dict(r) for r in rows]


def _bulk(rec: dict[str, Any]) -> str:
    from mesh.runtime import trunk_seats

    return trunk_seats.endpoints_of({"entries": [dict(rec, status="active")]}).get(bytes(rec["peer_id"]).hex(), "")


def _answers(endpoint: str, timeout_s: float = 2.0) -> bool:
    host, _, port = endpoint.rpartition(":")
    try:
        with socket.create_connection((host, int(port)), timeout=timeout_s):
            return True
    except OSError:
        return False


def _seat_of(ro: dict[str, Any], store, relay_id_hex: str) -> str | None:
    from mesh.runtime import trunk_seats

    if not trunk_seats.enabled(ro):
        return None
    for seat, holder in trunk_seats.current_record(store, ro)["seats"].items():
        if holder == relay_id_hex:
            return seat
    return None


# ---------------------------------------------------------------------------------------------
# relay
# ---------------------------------------------------------------------------------------------

def cmd_relay_init(args) -> int:
    """On the new relay host: the node key (created when absent). Nothing leaves the host but the public key."""
    from mesh.identity.keys import NodeIdentity

    vol = Path(args.volume)
    (vol / "blobs").mkdir(parents=True, exist_ok=True)
    ident = NodeIdentity.start(vol)
    pub = bytes(ident.node_pubkey)
    _out({"volume": str(vol), "node_pubkey_hex": pub.hex(), "relay_id": ids.peer_id(pub).hex()})
    return 0


def cmd_relay_certify(args) -> int:
    """Operator: the role certificate for a relay key and, with the run CA, a TLS certificate for its address."""
    ro = _run_object(args.run_dir)
    pub = bytes.fromhex(args.node_pubkey_hex)
    pid = ids.peer_id(pub)
    gen = cbor.decode((Path(args.run_dir) / "relays.cbor").read_bytes())
    op_env = bytes(gen[0]["operator_cert"])
    op_id = str(envelope.open_envelope(op_env)["_body"]["operator_id"])
    now_ms = time.time_ns() // 1_000_000
    plan = {"relay_id": pid.hex(), "operator_id": op_id, "serial": int(args.serial), "valid_days": int(args.valid_days),
            "tls_for_address": args.address or None, "out_dir": str(args.out_dir)}
    if args.dry_run:
        _out({"dry_run": True, **plan})
        return 0
    seed = _seed_file(args.operator_seed_file)
    role_env = envelope.sign("role-cert", {
        "v": 1, "serial": int(args.serial), "operator_id": op_id, "subject_pubkey": pub, "subject_peer_id": pid,
        "role": "relay", "run_id": ro["run_id"], "not_before_unix_ms": now_ms - 60_000,
        "not_after_unix_ms": now_ms + int(args.valid_days) * 86_400_000,
    }, seed)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "relay-role-cert.cbor").write_bytes(role_env)
    (out / "operator-cert.cbor").write_bytes(op_env)
    done: dict[str, Any] = {"dry_run": False, **plan, "role_cert": str(out / "relay-role-cert.cbor"),
                            "operator_cert": str(out / "operator-cert.cbor")}
    if args.address:
        if not (args.tls_ca_cert and args.tls_ca_key):
            raise Refused("a TLS certificate for a new address needs --tls-ca-cert and --tls-ca-key (the run CA)")
        from mesh.runtime.backbone import tls as btls
        rg = ro["run_genesis_id"]
        cert = btls.issue_run_cert(out / "tls", name=f"relay-{pid.hex()[:16]}", role="relay",
                                   run_genesis_id=bytes.fromhex(rg) if isinstance(rg, str) else bytes(rg),
                                   ca_cert_path=args.tls_ca_cert, ca_key_path=args.tls_ca_key,
                                   san_ips=[args.address],
                                   # the name localhost only on a certificate for a loopback address
                                   san_dns=(["localhost"] if _is_loopback(args.address) else []),
                                   node_peer_id=pid,
                                   is_server=True, is_client=True)
        done["tls_cert"], done["tls_key"] = str(cert["cert_path"]), str(cert["key_path"])
    _out(done)
    return 0


def build_candidate(*, run_dir: Path, volume: Path, role_cert: bytes, operator_cert: bytes, host: str, bulk_port: int,
                    discovery_port: int, region: str, failure_domain: str, peer_seq: int,
                    capacity_slots: int = 64, capacity_bps: int = 10_000_000_000) -> dict[str, Any]:
    """On the relay host: the peer record signed by the relay's own key, and the record the operator submits."""
    from mesh.identity.keys import NodeIdentity
    from ops.fleet.artifacts.ceremony import _as_multiaddr

    ro = _run_object(run_dir)
    ident = NodeIdentity.start(volume)
    seed, pub = bytes(ident.seed), bytes(ident.node_pubkey)
    pid = ids.peer_id(pub)
    gen = cbor.decode((Path(run_dir) / "relays.cbor").read_bytes())
    op_id = str(envelope.open_envelope(operator_cert)["_body"]["operator_id"])
    role_cid, op_cid = ids.cid(role_cert), ids.cid(operator_cert)
    now_ms = time.time_ns() // 1_000_000
    bulk_ma = _as_multiaddr(f"/ip4/{host}/tcp/{int(bulk_port)}", "bulk")
    disc_ma = _as_multiaddr(f"/ip4/{host}/tcp/{int(discovery_port)}/p2p/{_b58(pid)}", "disc")
    pkg = bytes(ro["packages"][0]["digest"])
    protos = cbor.sorted_set(gen[0].get("protocols") or [])
    peer_record = envelope.sign("peer-record", {
        "v": 1, "peer_id": pid, "node_pubkey": pub, "seq": int(peer_seq), "time_unix_ms": now_ms,
        "expiry_unix_ms": now_ms + 600_000, "roles": cbor.sorted_set(["relay"]), "role_cert_cids": [role_cid],
        "multiaddrs": [disc_ma, bulk_ma], "protocol_version": 1, "package_digest": pkg,
        "run_ids": cbor.sorted_set([ro["run_id"]]), "region": region, "capacity_class": "spark-gb10-128", "load_ppm": 0,
    }, seed)
    record = {
        "v": 1, "relay_id": pid.hex(), "peer_id": pid, "role_cert_cid": role_cid, "certificates": [role_cid, op_cid],
        "operator_id": op_id, "region": region, "failure_domain": failure_domain,
        "public_endpoints": [
            {"family": "public", "service": "bulk", "transport": "tcp", "multiaddr": bulk_ma},
            {"family": "public", "service": "discovery", "transport": "tcp", "multiaddr": disc_ma},
        ],
        "configured_backend_network_ids": [], "capacity_slots": int(capacity_slots), "capacity_bps": int(capacity_bps),
        "package_digest": pkg, "protocols": protos, "status": "active", "term": 1, "peer_seq": int(peer_seq),
    }
    runtime = {"peer_id": pid, "node_pubkey": pub, "relay_cert": role_cert, "operator_cert": operator_cert,
               "peer_record": peer_record, "protocols": protos}
    return {"candidate_record": record, "certificates": [role_cert, operator_cert], "runtime_relay": runtime,
            "endpoint": f"{host}:{int(bulk_port)}"}


def cmd_relay_record(args) -> int:
    cand = build_candidate(
        run_dir=Path(args.run_dir), volume=Path(args.volume), role_cert=Path(args.role_cert).read_bytes(),
        operator_cert=Path(args.operator_cert).read_bytes(), host=args.address, bulk_port=args.bulk_port,
        discovery_port=args.discovery_port, region=args.region, failure_domain=args.failure_domain or f"fd-{args.region}",
        peer_seq=args.peer_seq)
    vol = Path(args.volume)
    if not args.dry_run:
        (vol / "runtime-relay.cbor").write_bytes(cbor.encode(cand["runtime_relay"]))
        (vol / "candidate.cbor").write_bytes(cbor.encode({"candidate_record": cand["candidate_record"],
                                                           "certificates": cand["certificates"], "endpoint": cand["endpoint"]}))
    _out({"dry_run": bool(args.dry_run), "relay_id": cand["candidate_record"]["relay_id"], "endpoint": cand["endpoint"],
          "peer_seq": int(args.peer_seq), "start_the_relay_with": {"MESH_DYN_RUNTIME_RELAY_PATH": str(vol / "runtime-relay.cbor")},
          "give_the_operator": str(vol / "candidate.cbor")})
    return 0


def admit_checks(ro: dict[str, Any], store, cand: dict[str, Any], *, relay_validators: list[str], threshold: int,
                 allow_readmit: bool = False) -> list[str]:
    """Every reason an admission would be unsafe (empty: go)."""
    from mesh.control.relay_validator_service import wait_validators_ready

    rec = cand["candidate_record"]
    refusals: list[str] = []
    rows = relay_rows(store, ro["run_id"])
    mine = next((r for r in rows if bytes(r["peer_id"]) == bytes(rec["peer_id"])), None)
    if mine is not None and mine["status"] != "gone":
        refusals.append(f"this key already has a record with status {mine['status']}: retire it first (relay move does both)")
    if mine is not None and mine["status"] == "gone" and int(rec["peer_seq"]) <= int(mine["peer_seq"]) and not allow_readmit:
        refusals.append(f"peer_seq {rec['peer_seq']} is not above the retired record's {mine['peer_seq']}")
    ep = cand["endpoint"]
    for r in rows:
        if r["status"] == "active" and bytes(r["peer_id"]) != bytes(rec["peer_id"]) and _bulk(r) == ep:
            refusals.append(f"address {ep} is the address of another active relay {bytes(r['peer_id']).hex()[:16]}")
    if not _answers(ep):
        refusals.append(f"nothing answers at {ep}: start the relay first (the validators probe it)")
    n = 0
    for ep in relay_validators:
        try:
            wait_validators_ready([ep], timeout_s=3.0)
            n += 1
        except Exception:  # noqa: BLE001 - an unreachable validator is counted, not fatal
            continue
    if n < threshold:
        refusals.append(f"only {n} of {len(relay_validators)} relay validators answer, the threshold is {threshold}")
    return refusals


def _next_admission_seq(store, run_id: str) -> int:
    """The request sequence of an admission or leave. The registry keys a request by (relay key, action,
    sequence) so that a repeated request is the same request; a new request for a key needs a sequence
    it has not used: the wall clock in milliseconds, and never the same number twice from one
    process (whole seconds gave two requests made inside one second the same sequence)."""
    global _LAST_ADMISSION_SEQ
    with _ADMISSION_SEQ_LOCK:
        _LAST_ADMISSION_SEQ = max(time.time_ns() // 1_000_000, _LAST_ADMISSION_SEQ + 1)
        return int(_LAST_ADMISSION_SEQ)


_LAST_ADMISSION_SEQ = 0
_ADMISSION_SEQ_LOCK = __import__("threading").Lock()


def commit_with_retry(submit, *, wait_s: float = 90.0) -> tuple[dict[str, Any], int]:
    """Submit a quorum-signed change to the live relays until one that leads the relay registry commits it.

    When the relay that was lost led the registry, the others answer RETRY_NOT_LEADER until one of
    them has taken the lead (seconds): the same signed request is sent again, it is never signed again.
    """
    deadline = time.monotonic() + float(wait_s)
    attempts = 0
    while True:
        attempts += 1
        resp = submit()
        status = str(resp.get("status", ""))
        if resp.get("ok") or status not in ("RETRY_NOT_LEADER", "RETRY_UNAVAILABLE", "UNKNOWN_COMMIT") or time.monotonic() >= deadline:
            return resp, attempts
        time.sleep(1.0)


def admit(ro, store, cand, *, relay_validators: list[str], relays: list[str], threshold: int, seq: int | None = None) -> dict[str, Any]:
    from mesh.control.relay_validator_service import collect_quorum_admission_from_validators
    from mesh.runtime.backbone.relay_membership_rpc import submit_relay_admission_rpc

    now_ms = time.time_ns() // 1_000_000
    t0 = time.time()
    q = collect_quorum_admission_from_validators(
        relay_validators, binding=_binding(ro), relay_record=cand["candidate_record"], certificates=cand["certificates"],
        admission_seq=int(seq if seq is not None else _next_admission_seq(store, ro["run_id"])), threshold=int(threshold),
        issued_unix_ms=now_ms, expiry_unix_ms=now_ms + 300_000, tolerate_unreachable=True)
    t1 = time.time()
    resp, attempts = commit_with_retry(lambda: submit_relay_admission_rpc(
        [e for e in relays if e != cand["endpoint"]], admission_record=q["admission_record"],
        relay_record=q["relay_record"], certificates=cand["certificates"], probe_evidence=q["probe_evidence"]))
    return {"ok": bool(resp.get("ok")), "commit_attempts": attempts,
            "validators_s": round(t1 - t0, 2), "commit_s": round(time.time() - t1, 2),
            "unreachable_validators": list(q.get("unreachable") or []), "response": {k: str(v)[:200] for k, v in resp.items()}}


def retire_checks(ro: dict[str, Any], store, peer: bytes, *, min_active: int, allow_seat: bool, allow_alive: bool,
                  allow_genesis: bool) -> tuple[dict[str, Any] | None, list[str]]:
    rows = relay_rows(store, ro["run_id"])
    rec = next((r for r in rows if bytes(r["peer_id"]) == bytes(peer)), None)
    if rec is None:
        return None, ["no record for this relay id"]
    refusals: list[str] = []
    if rec["status"] != "active":
        refusals.append(f"the record's status is {rec['status']}, not active")
    active = [r for r in rows if r["status"] == "active"]
    if len(active) - 1 < int(min_active):
        refusals.append(f"retiring it leaves {len(active) - 1} active relays, below --min-active {min_active}: admit a replacement first")
    seat = _seat_of(ro, store, bytes(peer).hex())
    if seat is not None and not allow_seat:
        refusals.append(f"it holds trunk seat {seat}: give the seat to another relay first (relay seat), "
                        "or pass --keeps-seat when the same key comes back at a new address (relay move)")
    if _answers(_bulk(rec)) and not allow_alive:
        refusals.append(f"something still answers at {_bulk(rec)}: pass --alive to retire a relay that is still serving")
    gen = cbor.decode((Path(ro["_run_dir"]) / "relays.cbor").read_bytes()) if ro.get("_run_dir") else []
    is_genesis = any(bytes(g["peer_id"]) == bytes(peer) for g in gen)
    ordinary = bool((ro.get("relay_tier_policy") or {}).get("genesis_relays_ordinary"))
    if is_genesis and not ordinary and not allow_genesis:
        refusals.append("it is a GENESIS relay and this run does not seal relay_tier_policy.genesis_relays_ordinary: retiring "
                        "its record ends head publication for the run (unpublished engineering notes F2). Leave the record; replace it "
                        "with a new key. --i-accept-no-more-heads overrides")
    return rec, refusals


def retire(ro, store, rec: dict[str, Any], *, signer_seed: bytes, certificates: list[bytes], relay_validators: list[str],
           relays: list[str], threshold: int, seq: int | None = None, action: str = "leave") -> dict[str, Any]:
    """``action``: "leave" is signed by the relay's own key; "revoke" by the operator key (the host
    is gone and its key with it)."""
    from mesh.control.relay_validator_service import collect_quorum_leave_from_validators
    from mesh.runtime.backbone.relay_membership_rpc import submit_relay_leave_rpc

    now_ms = time.time_ns() // 1_000_000
    n = int(seq if seq is not None else _next_admission_seq(store, ro["run_id"]))
    t0 = time.time()
    auth = rm.sign_relay_leave_auth(_binding(ro), rec, action=action, admission_seq=n, issued_unix_ms=now_ms,
                                    expiry_unix_ms=now_ms + 300_000, signer_seed=signer_seed)
    q = collect_quorum_leave_from_validators(
        relay_validators, binding=_binding(ro), relay_record=rec, admission_seq=n, threshold=int(threshold),
        issued_unix_ms=now_ms, expiry_unix_ms=now_ms + 300_000, action=action, leave_auth=auth, certificates=certificates,
        tolerate_unreachable=True)
    resp, attempts = commit_with_retry(lambda: submit_relay_leave_rpc(
        [e for e in relays if e != _bulk(rec)], leave_record=q["leave_record"], peer_id=bytes(rec["peer_id"]),
        # the registry's last step takes "leave" or "death" (mesh/control/relays.py, Registry.gone): an operator's
        # revocation is of a host that is gone. Passing the action's own name made that step raise after the first
        # step had committed, and the record stayed "draining" for good (no validator signs for a record that is
        # not active, so the retirement could not be made again)
        reason=("death" if action == "revoke" else action)))
    return {"ok": bool(resp.get("ok")), "action": action, "commit_attempts": attempts, "seconds": round(time.time() - t0, 2),
            "response": {k: str(v)[:200] for k, v in resp.items()}}


def _load_candidate(path: Path) -> dict[str, Any]:
    doc = cbor.decode(Path(path).read_bytes())
    return {"candidate_record": dict(doc["candidate_record"]), "certificates": [bytes(c) for c in doc["certificates"]],
            "endpoint": str(doc["endpoint"])}


def _common(args) -> tuple[dict[str, Any], EtcdControlStore, list[str], list[str]]:
    ro = _run_object(args.run_dir)
    ro["_run_dir"] = str(args.run_dir)
    vals = [v for v in str(getattr(args, "relay_validators", "") or "").split(",") if v.strip()]
    relays = [r for r in str(getattr(args, "relays", "") or "").split(",") if r.strip()]
    return ro, _store(args), vals, relays


def _tls_for_operator(args) -> None:
    import os
    if not getattr(args, "tls_ca_cert", None):
        far = [e.strip() for name in ("relays", "relay_validators") for e in str(getattr(args, name, "") or "").split(",")
               if e.strip() and not _is_loopback(e)]
        if far:
            raise Refused(f"{', '.join(far[:4])} {'is' if len(far) == 1 else 'are'} not on this host: give "
                          "--tls-ca-cert (the run CA), or the command speaks to them in clear and to whoever answers")
    if getattr(args, "tls_ca_cert", None):
        ro = _run_object(args.run_dir)
        rg = ro["run_genesis_id"]
        os.environ.update({"MESH_GRPC_TLS": "1", "MESH_GRPC_TLS_CA": str(args.tls_ca_cert),
                           "MESH_GRPC_TLS_RUN_GENESIS_ID": rg if isinstance(rg, str) else bytes(rg).hex()})


def cmd_relay_admit(args) -> int:
    _tls_for_operator(args)
    ro, store, vals, relays = _common(args)
    cand = _load_candidate(args.candidate)
    refusals = admit_checks(ro, store, cand, relay_validators=vals, threshold=args.threshold)
    plan = {"relay_id": cand["candidate_record"]["relay_id"], "endpoint": cand["endpoint"],
            "peer_seq": cand["candidate_record"]["peer_seq"], "refusals": refusals}
    if args.dry_run or refusals:
        _out({"dry_run": bool(args.dry_run), **plan})
        if refusals and not args.dry_run:
            raise Refused("; ".join(refusals))
        return 0
    _out({"dry_run": False, **plan, "admission": admit(ro, store, cand, relay_validators=vals, relays=relays,
                                                       threshold=args.threshold)})
    return 0


def _retire_material(args, rec: dict[str, Any]) -> tuple[bytes, list[bytes], str]:
    """Who signs: the relay's own key when its volume is at hand (a "leave"), else the operator key
    (a "revoke": a host that is gone cannot sign); the certificates are the record's."""
    if getattr(args, "volume", None):
        from mesh.identity.keys import NodeIdentity
        seed, action = bytes(NodeIdentity.start(Path(args.volume)).seed), "leave"
    elif getattr(args, "operator_seed_file", None):
        seed, action = _seed_file(args.operator_seed_file), "revoke"
    else:
        raise Refused("give --volume (the relay's key signs its leave) or --operator-seed-file (the operator revokes a lost host)")
    certs = [Path(p).read_bytes() for p in (args.certificate or [])]
    return seed, certs, action


def cmd_relay_retire(args) -> int:
    _tls_for_operator(args)
    ro, store, vals, relays = _common(args)
    peer = bytes.fromhex(args.relay_id)
    rec, refusals = retire_checks(ro, store, peer, min_active=args.min_active, allow_seat=args.keeps_seat,
                                  allow_alive=args.alive, allow_genesis=args.i_accept_no_more_heads)
    plan = {"relay_id": args.relay_id, "address": _bulk(rec) if rec else None, "refusals": refusals}
    if args.dry_run or refusals:
        _out({"dry_run": bool(args.dry_run), **plan})
        if refusals and not args.dry_run:
            raise Refused("; ".join(refusals))
        return 0
    seed, certs, action = _retire_material(args, rec)
    _out({"dry_run": False, **plan, "retirement": retire(ro, store, rec, signer_seed=seed, certificates=certs, action=action,
                                                         relay_validators=vals, relays=relays, threshold=args.threshold)})
    return 0


def cmd_relay_move(args) -> int:
    """Same key, new address: retire the record, then admit the key again with the candidate made at
    the new address (``relay record --peer-seq <old + 1>``). The relay is out of the signed set
    between the two commits; a trunk seat it holds stays its seat (the seat names the key)."""
    _tls_for_operator(args)
    ro, store, vals, relays = _common(args)
    cand = _load_candidate(args.candidate)
    peer = bytes(cand["candidate_record"]["peer_id"])
    rec, refusals = retire_checks(ro, store, peer, min_active=args.min_active, allow_seat=True, allow_alive=args.alive,
                                  allow_genesis=args.i_accept_no_more_heads)
    if rec is not None:
        if int(cand["candidate_record"]["peer_seq"]) <= int(rec["peer_seq"]):
            refusals.append(f"the candidate's peer_seq {cand['candidate_record']['peer_seq']} must be above the committed {rec['peer_seq']}")
        if _bulk(rec) == cand["endpoint"]:
            refusals.append("the candidate's address is the committed address: nothing to move")
    if not _answers(cand["endpoint"]):
        refusals.append(f"nothing answers at the new address {cand['endpoint']}: start the relay there first")
    plan = {"relay_id": peer.hex(), "from": _bulk(rec) if rec else None, "to": cand["endpoint"], "refusals": refusals,
            "steps": ["retire the committed record", "admit the same key at the new address"]}
    if args.dry_run or refusals:
        _out({"dry_run": bool(args.dry_run), **plan})
        if refusals and not args.dry_run:
            raise Refused("; ".join(refusals))
        return 0
    seed, certs, action = _retire_material(args, rec)
    out: dict[str, Any] = {"dry_run": False, **plan}
    if rec["status"] == "active":
        out["retirement"] = retire(ro, store, rec, signer_seed=seed, certificates=certs or cand["certificates"], action=action,
                                   relay_validators=vals, relays=relays, threshold=args.threshold)
        if not out["retirement"]["ok"]:
            _out(out)
            raise Refused("the retirement did not commit; nothing else was done")
    out["admission"] = admit(ro, store, cand, relay_validators=vals, relays=relays, threshold=args.threshold)
    _out(out)
    return 0 if out["admission"]["ok"] else 2


def cmd_relay_seat(args) -> int:
    from mesh.runtime import trunk_seats

    # The request to the home map signers is made in the operator's name: everything but a dry run
    # needs the operator's key (the signers refuse a request nobody signed).
    if not args.operator_seed_file and not args.dry_run:
        raise Refused("relay seat needs --operator-seed-file (the operator's key signs the request to the home map "
                      "signers); only --dry-run goes without")
    seed = _seed_file(args.operator_seed_file) if args.operator_seed_file else None
    ro, store, _vals, _relays = _common(args)
    if not trunk_seats.enabled(ro):
        raise Refused("this run does not seal legacy_trunk_home.relay_ids: trunk relays are sealed addresses and cannot move")
    urls = [u for u in str(args.map_validators or "").split(",") if u.strip()]
    cur = trunk_seats.current_record(store, ro)
    old = cur["seats"].get(args.seat)
    old_addr = trunk_seats.endpoints_of(trunk_seats.read_committed_relays(store, ro["run_id"])).get(old or "")
    if old_addr and _answers(old_addr) and not args.alive and old != args.relay_id.lower():
        raise Refused(f"the seat's current holder still answers at {old_addr}: pass --alive to take the seat from a relay that is serving")
    try:
        res = trunk_seats.publish_seats(store, ro, assign={args.seat: args.relay_id}, validator_urls=urls, caller_seed=seed,
                                        dry_run=bool(args.dry_run))
    except Exception as exc:
        raise Refused(str(exc)) from exc
    _out(res)
    return 0


# ---------------------------------------------------------------------------------------------
# voter, validator, bootstrap, status
# ---------------------------------------------------------------------------------------------

def cmd_voter_replace(args) -> int:
    """A control store voter's member at a new address under the same voter identity (needs the sealed
    ``relay_tier_policy.voter_url_records`` and ``follow_store_members``). Two phases around starting the
    new store process: ``--phase prepare`` (record the new address, add the member) and ``--phase promote``."""
    from mesh.control import voter_urls as VU

    ro = _run_object(args.run_dir)
    pol = ro.get("relay_tier_policy") or {}
    refusals = []
    if not pol.get("voter_url_records"):
        refusals.append("this run does not seal relay_tier_policy.voter_url_records: a replaced member ends head publication")
    if not pol.get("follow_store_members"):
        refusals.append("this run does not seal relay_tier_policy.follow_store_members: trusted processes keep the old address list")
    store = _store(args)
    try:
        members = store.member_list()
        healthy = len(members)
    except Exception as exc:
        members, healthy = [], 0
        refusals.append(f"the control store does not answer on the endpoints given: {str(exc)[:160]}")
    if hasattr(VU, "rebind_pending"):
        try:
            if VU.rebind_pending(store, ro) and args.phase == "prepare":
                refusals.append("an earlier voter replacement is not finished (membership revision pending): wait for the next head")
        except Exception:
            pass
    plan = {"phase": args.phase, "voter_peer_hex": args.voter_peer_hex, "old_peer_url": args.old_peer_url,
            "new_peer_url": args.new_peer_url, "new_client_url": args.new_client_url, "members_now": healthy,
            "refusals": refusals}
    if args.dry_run or refusals:
        _out({"dry_run": bool(args.dry_run), **plan})
        if refusals and not args.dry_run:
            raise Refused("; ".join(refusals))
        return 0
    argv = [args.phase, "--run-dir", str(args.run_dir), "--etcd-endpoints", str(args.etcd_endpoints),
            "--operator-seed-file", str(args.operator_seed_file), "--voter-peer-hex", args.voter_peer_hex,
            "--old-peer-url", args.old_peer_url, "--new-peer-url", args.new_peer_url,
            "--new-client-url", args.new_client_url, "--new-name", args.new_name]
    if args.etcd_cluster_id:
        argv += ["--etcd-cluster-id", args.etcd_cluster_id]
    return int(VU.main(argv) or 0)


def cmd_validator_rotate(args) -> int:
    """One validator key out, one in, signed by a threshold of the CURRENT validators in their own
    processes (``python -m mesh.control.validator_set rotate``; sealed ``validator_quorum.rotation``)."""
    try:
        from mesh.control import validator_set as VS
    except ImportError as exc:
        raise Refused(f"validator rotation is not in this tree: {exc}") from exc
    ro = _run_object(args.run_dir)
    if not (ro.get("validator_quorum") or {}).get("rotation"):
        raise Refused("this run does not seal validator_quorum.rotation: the validator keys are fixed for the run "
                      "(one of three may stay dead; a second loss ends admissions)")
    argv = ["rotate", "--run-object", str(Path(args.run_dir) / "run-object.cbor"), "--etcd-endpoints", str(args.etcd_endpoints),
            "--remove", str(args.remove), "--add", f"{args.add_id}:{args.add_pubkey_hex}"]
    for url in [u for u in str(args.signer_urls or "").split(",") if u.strip()]:
        argv += ["--validator-url", url]
    if args.signer_tls_sha256:
        argv += ["--tls-sha256", str(args.signer_tls_sha256)]
    if args.dry_run:
        argv.append("--dry-run")
    elif not args.operator_seed_file:
        raise Refused("a validator rotation is ordered with the operator's key: --operator-seed-file "
                      "(a key sealed in validator_quorum.rotation.operator_pubkeys)")
    if args.operator_seed_file:
        argv += ["--operator-seed-file", str(args.operator_seed_file)]
    return int(VS.main(argv) or 0)


def cmd_bootstrap_publish(args) -> int:
    """Write the newest validator-quorum-signed bootstrap record to files the operator copies to the
    well-known locations (``python -m mesh.control.bootstrap_record publish``; sealed
    ``relay_tier_policy.signed_bootstrap``). The validators sign it themselves on their own period; this
    command signs nothing."""
    try:
        from mesh.control import bootstrap_record as BR
    except ImportError as exc:
        raise Refused(f"the signed bootstrap record is not in this tree: {exc}") from exc
    ro = _run_object(args.run_dir)
    if not BR.gate(ro):
        raise Refused("this run does not seal relay_tier_policy.signed_bootstrap: a restarting learner has only the "
                      "addresses in the files it was given")
    argv = ["publish", "--run-dir", str(args.run_dir), "--etcd-endpoints", str(args.etcd_endpoints)]
    for out in args.out:
        argv += ["--out", str(out)]
    if args.dry_run:
        argv.append("--dry-run")
    return int(BR.main(argv) or 0)


def cmd_status(args) -> int:
    from mesh.runtime import trunk_seats

    ro = _run_object(args.run_dir)
    store = _store(args)
    rows = relay_rows(store, ro["run_id"])
    doc: dict[str, Any] = {"relays": [
        {"relay_id": bytes(r["peer_id"]).hex(), "status": r["status"], "address": _bulk(r), "peer_seq": r["peer_seq"],
         "region": r["region"], "answers": _answers(_bulk(r)) if r["status"] == "active" and _bulk(r) else None}
        for r in rows]}
    if trunk_seats.enabled(ro):
        cur = trunk_seats.current_record(store, ro)
        eps = trunk_seats.endpoints_of(trunk_seats.read_committed_relays(store, ro["run_id"]))
        doc["trunk_seats"] = {"epoch": cur["epoch"], "seats": {s: {"relay_id": h, "address": eps.get(h)} for s, h in cur["seats"].items()}}
    else:
        doc["trunk_seats"] = "not sealed: the trunk lane is addressed by the sealed host:port list " + json.dumps(
            list((ro.get("legacy_trunk_home") or {}).get("relays") or []))
    try:
        doc["control_store_members"] = [{"name": getattr(m, "name", None), "peer_urls": list(getattr(m, "peer_urls", []) or []),
                                         "client_urls": list(getattr(m, "client_urls", []) or [])} for m in store.member_list()]
    except Exception as exc:
        doc["control_store_members"] = f"unavailable: {str(exc)[:120]}"
    pol = ro.get("relay_tier_policy") or {}
    doc["sealed"] = {k: bool(pol.get(k)) for k in ("follow_store_members", "voter_url_records", "signed_bootstrap",
                                                  "genesis_relays_ordinary", "unverified_per_address")}
    doc["sealed"]["relay_ids"] = trunk_seats.enabled(ro)
    doc["sealed"]["validator_rotation"] = bool((ro.get("validator_quorum") or {}).get("rotation"))
    _out(doc)
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--control-pubkey-file", default="",
                    help="the run's control service public key (32 bytes): the run object's signature is verified with it")
    sub = ap.add_subparsers(dest="group", required=True)

    def store_args(p):
        p.add_argument("--run-dir", required=True, type=Path)
        p.add_argument("--etcd-endpoints", required=True)
        p.add_argument("--etcd-cluster-id", default="")
        p.add_argument("--dry-run", action="store_true")

    def quorum_args(p):
        p.add_argument("--relay-validators", required=True, help="host:port of each relay validator, comma separated")
        p.add_argument("--relays", required=True, help="host:port of live relays that may commit, comma separated")
        p.add_argument("--threshold", type=int, default=2)
        p.add_argument("--tls-ca-cert", default="", help="the run CA certificate (relays and validators speak TLS)")

    relay = sub.add_parser("relay").add_subparsers(dest="cmd", required=True)
    p = relay.add_parser("init"); p.add_argument("--volume", required=True); p.set_defaults(fn=cmd_relay_init)
    p = relay.add_parser("certify")
    p.add_argument("--run-dir", required=True, type=Path); p.add_argument("--node-pubkey-hex", required=True)
    p.add_argument("--operator-seed-file", required=True); p.add_argument("--serial", type=int, required=True)
    p.add_argument("--valid-days", type=int, default=7); p.add_argument("--out-dir", required=True)
    p.add_argument("--address", default=""); p.add_argument("--tls-ca-cert", default=""); p.add_argument("--tls-ca-key", default="")
    p.add_argument("--dry-run", action="store_true"); p.set_defaults(fn=cmd_relay_certify)
    p = relay.add_parser("record")
    p.add_argument("--run-dir", required=True, type=Path); p.add_argument("--volume", required=True)
    p.add_argument("--role-cert", required=True); p.add_argument("--operator-cert", required=True)
    p.add_argument("--address", required=True); p.add_argument("--bulk-port", type=int, required=True)
    p.add_argument("--discovery-port", type=int, required=True); p.add_argument("--region", required=True)
    p.add_argument("--failure-domain", default=""); p.add_argument("--peer-seq", type=int, default=1)
    p.add_argument("--dry-run", action="store_true"); p.set_defaults(fn=cmd_relay_record)
    p = relay.add_parser("admit"); store_args(p); quorum_args(p); p.add_argument("--candidate", required=True, type=Path)
    p.set_defaults(fn=cmd_relay_admit)
    for name, fn in (("retire", cmd_relay_retire), ("move", cmd_relay_move)):
        p = relay.add_parser(name); store_args(p); quorum_args(p)
        p.add_argument("--min-active", type=int, default=2)
        p.add_argument("--alive", action="store_true", help="the relay (or the seat's holder) still answers and that is intended")
        p.add_argument("--i-accept-no-more-heads", action="store_true")
        p.add_argument("--volume", default="", help="the relay's own volume (its key signs the leave)")
        p.add_argument("--operator-seed-file", default="")
        p.add_argument("--certificate", action="append", default=[], help="the record's certificates (role, operator), in order")
        if name == "retire":
            p.add_argument("--relay-id", required=True); p.add_argument("--keeps-seat", action="store_true")
        else:
            p.add_argument("--candidate", required=True, type=Path)
        p.set_defaults(fn=fn)
    p = relay.add_parser("seat"); store_args(p)
    p.add_argument("--seat", required=True); p.add_argument("--relay-id", required=True)
    p.add_argument("--map-validators", required=True, help="URL of each home map validator, comma separated")
    p.add_argument("--operator-seed-file", default=""); p.add_argument("--alive", action="store_true")
    p.set_defaults(fn=cmd_relay_seat)

    voter = sub.add_parser("voter").add_subparsers(dest="cmd", required=True)
    p = voter.add_parser("replace"); store_args(p)
    p.add_argument("--phase", required=True, choices=("prepare", "promote")); p.add_argument("--operator-seed-file", required=True)
    p.add_argument("--voter-peer-hex", required=True); p.add_argument("--old-peer-url", required=True)
    p.add_argument("--new-peer-url", required=True); p.add_argument("--new-client-url", required=True)
    p.add_argument("--new-name", required=True); p.set_defaults(fn=cmd_voter_replace)

    validator = sub.add_parser("validator").add_subparsers(dest="cmd", required=True)
    p = validator.add_parser("rotate"); store_args(p)
    p.add_argument("--remove", required=True, help="validator id to rotate out")
    p.add_argument("--add-id", required=True); p.add_argument("--add-pubkey-hex", required=True)
    p.add_argument("--signer-urls", default="", help="HTTPS endpoints of the CURRENT validators (default: their records in the store)")
    p.add_argument("--signer-tls-sha256", default="")
    p.add_argument("--operator-seed-file", default="", help="the operator's key file (sealed in validator_quorum.rotation.operator_pubkeys)")
    p.set_defaults(fn=cmd_validator_rotate)

    boot = sub.add_parser("bootstrap").add_subparsers(dest="cmd", required=True)
    p = boot.add_parser("publish"); store_args(p)
    p.add_argument("--out", action="append", required=True, help="file to write (repeat: one per well-known location)")
    p.set_defaults(fn=cmd_bootstrap_publish)

    p = sub.add_parser("status"); store_args(p); p.set_defaults(fn=cmd_status)
    return ap


def main(argv: list[str] | None = None) -> int:
    global _CONTROL_PUBKEY_FILE
    args = build_parser().parse_args(argv)
    _CONTROL_PUBKEY_FILE = Path(args.control_pubkey_file) if getattr(args, "control_pubkey_file", "") else None
    return int(args.fn(args) or 0)


if __name__ == "__main__":
    raise SystemExit(main())
