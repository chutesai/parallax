#!/usr/bin/env python3
"""Renewal of a relay's ROLE certificate while the fleet runs, for a relay that is NOT a control member.

What a role certificate is bound into (why a renewal is not "write a new file"): the certificate's content id is
named by the relay's peer record (signed by the relay's own key), by the relay's record in the control store and
by the control-signed relay set built from it. A new certificate is a new id, so the tree has exactly one way to
put one in place: the relay LEAVES (its own key signs the leave, the validators vote) and is ADMITTED again with
the new certificate (the validators probe it and vote). Both steps exist for host mobility; this file strings
them together for the same key at the same address:

    operator's machine   `fleetctl renew role-cert --stage`: the OPERATOR key signs the next certificate of the same
    (where the operator   relay key (`sign` below; lifetime: the run's sealed credential_validity.role_ttl_ms, or
     seed lives)          shorter when asked; never longer) and the kit carries it to the relay host's
                          `<volume>/renewal/`. The operator key never leaves that machine.
    relay host            the unit `relay-renew:<index>` (`watch` below; the per-host timer): one look a minute. When
                          the certificate in use has a third of its life left and a newer one is staged: the next peer
                          record (own key), leave (own key, validators vote), the new runtime relay document into
                          the volume, the relay's process ended (its launcher starts it again, alone), admission
                          (validators vote). Learners and homes are not touched; the relay is out of the signed set
                          between the two commits.

What it does NOT cover, and nothing in this tree does: the three relays that are control members (they hold the
control service key and vote in the control store). Their relay, control-member and head-signer certificates are
named by the voter list and the store's membership rows and held by every relay from voters.cbor; no transition
replaces them. A run ends when THEIR certificates lapse (unpublished engineering notes).

Needs sealed: relay_tier_policy.genesis_relays_ordinary (a ceremony relay's record may be retired and the key
admitted again), runtime_relay_no_head_wait (the mobility sheets seal both), and the relay membership validators
running (inventory `mobility`).
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import sys
import time
from pathlib import Path

_REPO = Path(__file__).resolve().parents[4]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

STAGED_ROLE, STAGED_OPERATOR, STAGED_NOW = "relay-role-cert.cbor", "operator-cert.cbor", "install-now"
STAGED_CONTROL_BUNDLE, STATUS_FILE = "control-member-bundle.cbor", "status.json"
DUE_FRACTION = 1.0 / 3.0          # renew when this part of the certificate's life is left
DEFAULT_ROLE_TTL_MS = 7 * 86_400_000
LISTEN_WAIT_S = 500.0             # as fleet/replace.py: a relay admitted at run time may wait for a head first
PEER_RECORD_MS = 600_000


def say(msg: str) -> None:
    print(f"{msg} at={time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}", flush=True)


def _now_ms() -> int:
    return time.time_ns() // 1_000_000


# --------------------------------------------------------------------------------------------- certificates
def cert_body(raw: bytes) -> dict:
    from mesh.wire import envelope

    return dict(envelope.open_envelope(bytes(raw), max_size=8192)["_body"])


def sealed_role_ttl_ms(run_object: dict) -> int:
    """The lifetime the run seals for a role certificate (credential_validity.role_ttl_ms; 30 days at most)."""
    from mesh.control import credential_validity as CV

    cv = CV.optional(run_object)
    return int(cv["role_ttl_ms"]) if cv else DEFAULT_ROLE_TTL_MS


def sign_renewal(*, run_object: dict, operator_cert: bytes, operator_seed: bytes, node_pubkey: bytes, serial: int,
                 valid_ms: int | None = None, now_ms: int | None = None) -> bytes:
    """The next role certificate (role relay) of one relay key, signed with the operator key. Its lifetime is the
    sealed one unless a SHORTER one is asked; it never outlives the operator certificate that vouches for it."""
    from nacl.signing import SigningKey

    from mesh.identity import certificates as C
    from mesh.wire import envelope, ids

    op = cert_body(operator_cert)
    if bytes(SigningKey(bytes(operator_seed)).verify_key) != bytes(op["subject_pubkey"]):
        raise SystemExit("REFUSED_NOT_THE_OPERATOR_KEY: the seed given is not the key of the run's operator certificate")
    ttl = sealed_role_ttl_ms(run_object)
    if valid_ms is not None:
        if not 0 < int(valid_ms) <= ttl:
            raise SystemExit(f"REFUSED_LIFETIME: {int(valid_ms)} ms asked; the run seals {ttl} ms for a role certificate "
                             "(credential_validity.role_ttl_ms) and a renewal never lives longer")
        ttl = int(valid_ms)
    now = _now_ms() if now_ms is None else int(now_ms)
    back = min(60_000, max(1_000, ttl // 4))
    not_before, not_after = now - back, now - back + ttl
    if not_after > int(op["not_after_unix_ms"]):
        raise SystemExit("REFUSED_OPERATOR_CERT_ENDS_FIRST: the operator certificate lapses "
                         f"{(int(op['not_after_unix_ms']) - now) // 1000} s from now, before the role certificate asked for; "
                         "the ROOT key signs operator certificates and this tree has no renewal of one for a running fleet")
    if len(bytes(node_pubkey)) != 32:
        raise SystemExit("REFUSED: the relay's node public key must be 32 bytes")
    body = {"v": 1, "serial": int(serial), "operator_id": str(op["operator_id"]), "subject_pubkey": bytes(node_pubkey),
            "subject_peer_id": ids.peer_id(bytes(node_pubkey)), "role": "relay", "run_id": run_object["run_id"],
            "not_before_unix_ms": not_before, "not_after_unix_ms": not_after}
    C._validate_body("role-cert", dict(body))          # the protocol's own bounds (30 days), before anything is signed
    return envelope.sign("role-cert", body, bytes(operator_seed))


def check_staged(*, role_cert: bytes, operator_cert: bytes, root_pub: bytes, run_id: str, node_pubkey: bytes,
                 now_ms: int | None = None) -> dict:
    """Why a staged certificate is not worth installing raises ValueError; else its body. A pre-check only: the
    validators and every verifier check the chain themselves at the admission and afterwards."""
    from mesh.identity import certificates as C
    from mesh.wire import envelope, ids

    now = _now_ms() if now_ms is None else int(now_ms)
    try:
        op = envelope.verify("operator-cert", bytes(operator_cert), bytes(root_pub)).body
        C._validate_body("operator-cert", dict(op))
        body = envelope.verify("role-cert", bytes(role_cert), bytes(op["subject_pubkey"])).body
        C._validate_body("role-cert", dict(body))
    except Exception as exc:  # noqa: BLE001 - one reason
        raise ValueError(f"chain does not verify under the pinned root key: {str(exc)[:160]}") from None
    if "issue-role" not in op["caps"] or body["operator_id"] != op["operator_id"]:
        raise ValueError("the operator certificate does not vouch for this role certificate")
    if bytes(body["subject_pubkey"]) != bytes(node_pubkey) or bytes(body["subject_peer_id"]) != ids.peer_id(bytes(node_pubkey)):
        raise ValueError("it is for another relay key")
    if body["role"] != "relay" or body["run_id"] not in ("*", run_id):
        raise ValueError(f"role {body['role']!r} run {str(body['run_id'])[:12]!r}: not a relay certificate of this run")
    if not int(body["not_before_unix_ms"]) - 5000 <= now < int(body["not_after_unix_ms"]):
        raise ValueError("it is not valid now")
    if now >= int(op["not_after_unix_ms"]):
        raise ValueError("the operator certificate has lapsed")
    return dict(body)


def decide(*, current: dict, staged: dict | None, staged_error: str = "", now_ms: int, install_now: bool = False,
           due_fraction: float = DUE_FRACTION) -> dict:
    """What one look does. ``current``/``staged``: certificate bodies. Returns {action, ...}: not-due, install,
    missing (due and nothing newer staged), expired."""
    life = int(current["not_after_unix_ms"]) - int(current["not_before_unix_ms"])
    left = int(current["not_after_unix_ms"]) - int(now_ms)
    out = {"left_s": left // 1000, "life_s": life // 1000, "serial": int(current["serial"])}
    due = install_now or left <= life * float(due_fraction)
    newer = staged is not None and int(staged["not_after_unix_ms"]) > int(current["not_after_unix_ms"])
    if staged is not None and install_now and int(staged["not_before_unix_ms"]) > int(current["not_before_unix_ms"]):
        # the operator's explicit order (`--stage --now`): a certificate ISSUED later is installed even when it ends
        # sooner than the one in use (a shorter lifetime was asked for). Without the order only one that outlives it.
        newer = True
    if staged is not None and not newer:
        staged_error = staged_error or "the staged certificate does not outlive the one in use"
    if due and newer:
        return {**out, "action": "install", "new_serial": int(staged["serial"]),
                "new_left_s": (int(staged["not_after_unix_ms"]) - int(now_ms)) // 1000}
    if not due:
        return {**out, "action": "not-due", "staged": bool(newer)}
    return {**out, "action": "expired" if left <= 0 else "missing", "why": staged_error or "no certificate is staged"}


def format_status_alarms(rows: list[dict]) -> dict:
    """Format per-relay renewal status records into operator-visible alarm lines and exit code.

    Returns ``{"exit_code": 0 | 2, "lines": [...]}`` surfacing ``ALARM RENEW_FAILED``,
    ``ALARM RENEW_CERT_EXPIRED``, and ``ALARM RENEW_CERT_MISSING`` for any unhealthy relay.
    """
    lines: list[str] = []
    exit_code = 0
    for row in rows:
        host = str(row.get("host") or "?")
        relay = row.get("relay", "?")
        kind = "control-member" if row.get("is_control_member") else "ordinary"
        state = str(row.get("state") or "unknown")
        step = str(row.get("last_step") or "")
        err = str(row.get("last_error") or "")
        fails = int(row.get("consecutive_failures") or 0)
        exp_s = row.get("expires_in_s")
        if state == "failed":
            exit_code = 2
            lines.append(
                f"ALARM RENEW_FAILED host={host} relay={relay} kind={kind} step={step} "
                f"failures={fails} expires_in_s={exp_s} error={err}"
            )
        elif state == "expired":
            exit_code = 2
            lines.append(
                f"ALARM RENEW_CERT_EXPIRED host={host} relay={relay} kind={kind} "
                f"expires_in_s={exp_s} error={err}"
            )
        elif state == "missing":
            exit_code = 2
            lines.append(
                f"ALARM RENEW_CERT_MISSING host={host} relay={relay} kind={kind} "
                f"expires_in_s={exp_s} error={err}"
            )
        else:
            lines.append(
                f"RENEW_OK host={host} relay={relay} kind={kind} state={state} expires_in_s={exp_s}"
            )
    return {"exit_code": exit_code, "lines": lines}


def _write_status(h: "RelayHost", *, state: str, last_step: str = "", last_error: str = "",
                  expires_in_s: int | None = None, consecutive_failures: int = 0) -> None:
    try:
        h.staged.mkdir(parents=True, exist_ok=True)
        doc = {
            "host": h.host,
            "relay": h.index,
            "is_control_member": h.is_control_member(),
            "state": state,
            "last_step": last_step,
            "last_error": last_error,
            "expires_in_s": expires_in_s,
            "consecutive_failures": int(consecutive_failures),
            "updated_unix_ms": _now_ms(),
        }
        _atomic(h.staged / STATUS_FILE, (json.dumps(doc, sort_keys=True) + "\n").encode("utf-8"), mode=0o644)
    except OSError:
        pass


def _prev_failures(h: "RelayHost") -> int:
    try:
        p = h.staged / STATUS_FILE
        if p.is_file():
            return int(json.loads(p.read_text()).get("consecutive_failures") or 0)
    except Exception:
        pass
    return 0


# --------------------------------------------------------------------------------------------- one relay host
class RelayHost:
    """The relay ``index`` of this host as the kit laid it out, and the calls of the tree's own tools it needs.
    Holds the relay's node key (to sign its peer record and its leave) and nothing else."""

    def __init__(self, plan: dict, host: str, index: int):
        r = plan["relays"][int(index)]
        if r["host"] != host:
            raise SystemExit(f"relay {index} is planned on {r['host']}, not {host}")
        p = plan["paths"]
        self.plan, self.host, self.index, self.r = plan, host, int(index), r
        self.work = Path(p["work"])
        self.run_dir = self.work / "run"
        self.volume = self.work / "volumes" / f"relay-{self.index}"
        self.staged = self.volume / "renewal"
        self.pin = Path(p["root_pin"])
        self._fo = None

    # -- files
    def identity(self):
        """The relay's node key, READ (never `NodeIdentity.start`: that is a launch, it counts the volume's launch
        generation up, and this is asked at every look beside a running relay)."""
        from types import SimpleNamespace

        from nacl.signing import SigningKey

        from mesh.identity.keys import _decode_node_key
        from mesh.wire import ids

        seed = _decode_node_key((self.volume / "node.key").read_bytes()[:69])
        pub = bytes(SigningKey(seed).verify_key)
        return SimpleNamespace(seed=seed, node_pubkey=pub, peer_id=ids.peer_id(pub))

    def run_object(self) -> dict:
        return self.fo._run_object(self.run_dir)

    def is_control_member(self) -> bool:
        from mesh.wire import cbor

        if (self.volume / "runtime-relay.cbor").is_file():
            return False
        pid = bytes(self.identity().peer_id)
        try:
            for row in cbor.decode((self.run_dir / "relays.cbor").read_bytes()):
                if bytes(row["peer_id"]) == pid:
                    return "control_member_cert" in row
        except Exception:
            pass
        return not self.r.get("runtime") and self.index < len(self.plan.get("voters") or ())

    def current_certs(self) -> tuple[bytes, bytes]:
        """(role certificate, operator certificate) the relay runs with now."""
        from mesh.wire import cbor

        rt = self.volume / "runtime-relay.cbor"
        if rt.is_file():
            row = cbor.decode(rt.read_bytes())
            return bytes(row["relay_cert"]), bytes(row["operator_cert"])
        cm_cur = self.volume / "control-member-certs.cbor"
        if cm_cur.is_file() and self.plan.get("control_member_cert_renewal"):
            row = cbor.decode(cm_cur.read_bytes())
            return bytes(row["relay_cert"]), bytes(row["operator_cert"])
        pid = bytes(self.identity().peer_id)
        for row in cbor.decode((self.run_dir / "relays.cbor").read_bytes()):
            if bytes(row["peer_id"]) == pid:
                if "control_member_cert" in row and not self.plan.get("control_member_cert_renewal"):
                    raise SystemExit(f"REFUSED_CONTROL_MEMBER: relay {self.index} is a control member of the ceremony; its three "
                                     "role certificates are named by the voter list and have no renewal in this tree")
                return bytes(row["relay_cert"]), bytes(row["operator_cert"])
        raise SystemExit(f"relay {self.index}: no runtime relay document in {self.volume} and no row of the ceremony for its key")

    def staged_control_bundle(self) -> dict | None:
        from mesh.wire import cbor

        p = self.staged / STAGED_CONTROL_BUNDLE
        if not p.is_file():
            return None
        return cbor.decode(p.read_bytes())

    def staged_certs(self) -> tuple[bytes, bytes] | None:
        if self.is_control_member() and self.plan.get("control_member_cert_renewal"):
            b = self.staged_control_bundle()
            if isinstance(b, dict) and b.get("relay_cert") and b.get("operator_cert"):
                return bytes(b["relay_cert"]), bytes(b["operator_cert"])
            return None
        a, b = self.staged / STAGED_ROLE, self.staged / STAGED_OPERATOR
        return (a.read_bytes(), b.read_bytes()) if a.is_file() and b.is_file() else None

    # -- the tree's tools (ops/launch/fine3/fleet_ops.py), with this relay's own client certificate
    @property
    def fo(self):
        if self._fo is None:
            info = json.loads((self.work / "cluster_info.json").read_text())
            pki = info.get("tls_pki") if isinstance(info.get("tls_pki"), dict) else None
            rc = ((pki or {}).get("relays") or {}).get(str(self.index))
            if pki and isinstance(rc, dict):
                os.environ.update({"MESH_ETCD_TLS_CA": str(pki["ca_cert_path"]), "MESH_ETCD_TLS_CERT": str(rc["cert_path"]),
                                   "MESH_ETCD_TLS_KEY": str(rc["key_path"]),
                                   "MESH_GRPC_TLS": "1",
                                   "MESH_GRPC_TLS_CA": str(pki["ca_cert_path"]),
                                   "MESH_GRPC_TLS_CERT": str(rc["cert_path"]),
                                   "MESH_GRPC_TLS_KEY": str(rc["key_path"])})
            from ops.launch.fine3 import fleet_ops as FO

            self._fo = FO
            self._ca = str(pki["ca_cert_path"]) if pki else ""
        return self._fo

    def _ns(self) -> argparse.Namespace:
        ei = json.loads((self.work / "etcd_info.json").read_text())
        plan = self.plan
        return argparse.Namespace(
            run_dir=self.run_dir, etcd_endpoints=",".join(plan["sealed"]["etcd_endpoints"]), etcd_cluster_id=ei["cluster_id_hex"],
            relay_validators=",".join(v["relay_validator"] for v in plan["validators"] if not v.get("rotated_in")),
            # every relay, this one too: the relay registry may be led by any relay of the signed set (fourth
            # rehearsal run: after its first renewal THIS relay led it, and a leave sent only to the others was
            # answered RETRY_NOT_LEADER until the certificate had lapsed)
            relays=",".join(f"{x['trusted_ip']}:{x['backbone_port']}" for x in plan["relays"]),
            tls_ca_cert=getattr(self, "_ca", "") or None)

    def open(self):
        fo = self.fo
        ns = self._ns()
        fo._tls_for_operator(ns)
        ro, store, vals, relays = fo._common(ns)
        return ro, store, vals, relays

    def rows(self, ro, store) -> list[dict]:
        return self.fo.relay_rows(store, ro["run_id"])

    def relay_pid(self) -> list[int]:
        """The relay's own process (the child of its launcher): `run_backbone ... --self <address>`, same user."""
        want = f"{self.r['public_ip']}:{self.r['backbone_port']}"
        out = []
        for entry in Path("/proc").iterdir() if Path("/proc").is_dir() else ():
            if not entry.name.isdigit():
                continue
            try:
                if entry.stat().st_uid != os.getuid():
                    continue
                argv = (entry / "cmdline").read_bytes().split(b"\0")
            except OSError:
                continue
            args = [a.decode("utf-8", "replace") for a in argv]
            if "mesh.runtime.backbone.run_backbone" in args and "--self" in args and args[args.index("--self") + 1:][:1] == [want]:
                out.append(int(entry.name))
        return out

    def end_relay(self) -> list[int]:
        pids = self.relay_pid()
        for pid in pids:
            try:
                os.kill(pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
        dl = time.monotonic() + 40
        while time.monotonic() < dl and any(Path(f"/proc/{p}").exists() for p in pids):
            time.sleep(0.5)
        return pids

    def listens(self) -> bool:
        import socket

        try:
            socket.create_connection((self.r["private_ip"], int(self.r["backbone_port"])), 3).close()
            return True
        except OSError:
            return False


def _atomic(path: Path, data: bytes, mode: int = 0o600) -> None:
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    tmp.write_bytes(data)
    tmp.chmod(mode)
    tmp.replace(path)


def _settled(h: RelayHost, ro, store, own: bytes, want, wait_s: float = 30.0) -> dict:
    """This relay's committed record, read until ``want`` holds or ``wait_s`` have passed (a change is two commits)."""
    dl = time.monotonic() + wait_s
    while True:
        mine = next(x for x in h.rows(ro, store) if bytes(x["peer_id"]) == own)
        if want(mine) or time.monotonic() > dl:
            return mine
        time.sleep(1.0)


def renew(h: RelayHost, role_cert: bytes, operator_cert: bytes, *, listen_wait_s: float = LISTEN_WAIT_S, log=say) -> dict:
    """Leave and admit again with ``role_cert``. Every step reads the committed record first, so a renewal that
    stopped half way is taken up where the control store says it is."""
    from mesh.wire import cbor, ids

    fo = h.fo
    i = h.index
    t0 = time.time()
    ident = h.identity()
    own = bytes(ident.peer_id)
    new_cid = ids.cid(role_cert)
    ro, store, vals, relays = h.open()
    threshold = int(h.plan["validator_quorum"])
    try:
        rows = h.rows(ro, store)
        mine = next((x for x in rows if bytes(x["peer_id"]) == own), None)
        if mine is None:
            return {"ok": False, "step": "read", "why": "the control store holds no record of this relay's key"}
        if mine["status"] == "active" and bytes(mine["role_cert_cid"]) == new_cid:
            return {"ok": True, "step": "already", "seconds": 0.0}
        others = [x for x in rows if bytes(x["peer_id"]) != own]
        changing = [bytes(x["peer_id"]).hex()[:16] for x in others if x["status"] in ("joining", "draining")]
        n_active = sum(1 for x in others if x["status"] == "active")
        planned = len(h.plan["relays"])
        if mine["status"] == "active":
            # one relay at a time: every other planned relay must be in the signed set while this one is out
            if changing or n_active < planned - 1:
                return {"ok": False, "step": "wait", "why": f"{n_active} of the other {planned - 1} relays are active"
                        + (f", {changing} changing" if changing else "") + ": this relay stays in until they are"}
            ro["_run_dir"] = str(h.run_dir)
            _rec, refusals = fo.retire_checks(ro, store, own, min_active=planned - 1, allow_seat=True, allow_alive=True,
                                              allow_genesis=False)
            if refusals:
                return {"ok": False, "step": "retire-checks", "why": "; ".join(refusals)}
            cur_role, cur_op = h.current_certs()
            log(f"RENEW_LEAVE relay={i} the relay's own key signs its leave; {len(vals)} relay validators are asked (threshold {threshold})")
            ret = fo.retire(ro, store, mine, signer_seed=bytes(ident.seed), certificates=[cur_role, cur_op], action="leave",
                            relay_validators=vals, relays=relays, threshold=threshold)
            if not ret.get("ok"):
                lapsed = cert_body(cur_role)["not_after_unix_ms"] <= _now_ms()
                return {"ok": False, "step": "retire", "why": json.dumps(ret.get("response"))[:400]
                        + (" (the certificate in use has LAPSED: if the validators no longer take a leave signed under it, the "
                           "operator revokes the record, `fleet_ops.py relay retire --operator-seed-file`, and this unit goes on "
                           "with the admission)" if lapsed else "")}
            t_out = time.time()
            mine = _settled(h, ro, store, own, lambda x: x["status"] == "gone")
        else:
            t_out = t0
        if mine["status"] != "gone":
            return {"ok": False, "step": "retire", "why": f"the record's status is {mine['status']!r}, not gone: no validator "
                                                           "signs for it and nothing in the tree finishes a retirement that stopped half way"}
        # The record of the new admission: as `fleetctl replace-host` makes one (the tool's own capacity figures; the
        # ceremony's figures for its relays may lie under what the relay validators admit).
        kept = h.staged / "candidate.cbor"
        cand = None
        if kept.is_file() and h.relay_pid() and h.listens():
            # an admission that was tried and not committed: the relay already runs with this document; while its
            # peer record has life left it is offered again as it is, and the relay is not ended a second time
            doc = cbor.decode(kept.read_bytes())
            if (bytes(doc["runtime_relay"]["relay_cert"]) == bytes(role_cert) and int(doc["candidate_record"]["peer_seq"]) == int(mine["peer_seq"]) + 1
                    and _now_ms() - int(doc["built_unix_ms"]) < PEER_RECORD_MS - 180_000):
                cand = {k: doc[k] for k in ("candidate_record", "certificates", "runtime_relay", "endpoint")}
        if cand is None:
            cand = fo.build_candidate(
                run_dir=h.run_dir, volume=h.volume, role_cert=role_cert, operator_cert=operator_cert, host=h.r["public_ip"],
                bulk_port=int(h.r["backbone_port"]), discovery_port=int(h.r["discovery_port"]), region=str(mine["region"]),
                failure_domain=str(mine["failure_domain"]), peer_seq=int(mine["peer_seq"]) + 1)
            rt = h.volume / "runtime-relay.cbor"
            if rt.is_file() and not (h.volume / "runtime-relay.cbor.before-renewal").exists():
                (h.volume / "runtime-relay.cbor.before-renewal").write_bytes(rt.read_bytes())
            _atomic(rt, cbor.encode(cand["runtime_relay"]))
            _atomic(kept, cbor.encode({**{k: cand[k] for k in ("candidate_record", "certificates", "runtime_relay", "endpoint")},
                                       "built_unix_ms": _now_ms()}))
            ended = h.end_relay()
            log(f"RENEW_RESTART relay={i} the new runtime relay document is in its volume; its process {ended} was ended, its launcher starts it again")
            dl = time.monotonic() + float(listen_wait_s)
            time.sleep(2.0)
            while not (h.relay_pid() and h.listens()):
                if time.monotonic() > dl:
                    return {"ok": False, "step": "listen", "why": f"the relay did not open its port in {listen_wait_s:.0f} s"}
                time.sleep(2.0)
        refusals = fo.admit_checks(ro, store, cand, relay_validators=vals, threshold=threshold, allow_readmit=False)
        if refusals:
            return {"ok": False, "step": "admit-checks", "why": "; ".join(refusals)}
        try:
            adm = fo.admit(ro, store, cand, relay_validators=vals, relays=relays, threshold=threshold)
        except Exception as exc:  # noqa: BLE001 - the validators' refusal, word for word; tried again at the next look
            return {"ok": False, "step": "admit", "why": f"{type(exc).__name__}: {str(exc)[:600]}"}
        if not adm.get("ok"):
            return {"ok": False, "step": "admit", "why": json.dumps(adm.get("response"))[:400]}
        t_in = time.time()
        mine = _settled(h, ro, store, own, lambda x: x["status"] == "active" and bytes(x["role_cert_cid"]) == new_cid)
        ok = mine["status"] == "active" and bytes(mine["role_cert_cid"]) == new_cid
        return {"ok": ok, "step": "done" if ok else "verify", "seconds": round(t_in - t0, 1), "out_of_set_s": round(t_in - t_out, 1),
                "peer_seq": int(mine["peer_seq"]), "validators_s": adm.get("validators_s"), "commit_s": adm.get("commit_s"),
                "why": "" if ok else f"the committed record is {mine['status']} with another certificate"}
    finally:
        try:
            store.close()
        except Exception:  # noqa: BLE001
            pass


def renew_control_member(h: RelayHost, bundle: dict, *, timeout_s: float = 120.0, log=say) -> dict:
    """In-place renewal of a control relay's three role certificates (relay, control-member, head-signer).

    Signs a fresh peer-record with this host's own node key, submits the verified operator-signed bundle
    to ``relays/0/pending-control-renewal/<peer_hex>``, and waits for the ``relays/registry`` leader to
    commit it atomically (preserving live sessions when active; re-activating on recovery after lapse).
    """
    from mesh.control import control_member_renewal as CMR, relay_validator_service as RVS, schema as S
    from mesh.control.client import Put
    from mesh.wire import cbor, envelope, ids

    t0 = time.time()
    ident = h.identity()
    own = bytes(ident.peer_id)
    new_relay_cid = ids.cid(bytes(bundle["relay_cert"]))
    new_cm_cid = ids.cid(bytes(bundle["control_member_cert"]))
    new_hs_cid = ids.cid(bytes(bundle["head_signer_cert"]))
    new_op_cid = ids.cid(bytes(bundle["operator_cert"]))
    ro, store, vals, _relays = h.open()
    try:
        rp = S.Partition(ro["run_id"], "relays")
        row, _ = store.get(rp.key("relay/" + own.hex()))
        if row is None:
            return {"ok": False, "step": "read", "why": "control store holds no relay record for this control member"}
        mine = S.RELAY_RECORD.decode(row.value)
        if mine["status"] == "active" and bytes(mine["role_cert_cid"]) == new_relay_cid:
            _atomic(h.volume / "control-member-certs.cbor", cbor.encode(bundle), mode=0o600)
            return {"ok": True, "step": "already", "seconds": 0.0, "peer_seq": int(mine["peer_seq"])}
        disk_seq = 0
        for sp in h.volume.rglob("peer.seq"):
            try:
                disk_seq = max(disk_seq, int(sp.read_text().strip()))
            except (OSError, ValueError):
                pass
        etcd_pr_seq = 0
        try:
            pr_row, _ = store.get(f"/peer-records/{ro['run_id']}/{own.hex()}")
            if pr_row is not None and pr_row.value:
                etcd_pr_seq = int(envelope.open_envelope(pr_row.value)["_body"].get("seq", 0))
        except Exception:
            pass
        next_peer_seq = max(int(mine["peer_seq"]), disk_seq, etcd_pr_seq) + 1
        peer_rec = CMR.sign_control_member_peer_record(
            run_object=ro,
            relay_record=mine,
            node_seed=bytes(ident.seed),
            node_pubkey=bytes(ident.node_pubkey),
            relay_cert=bytes(bundle["relay_cert"]),
            control_member_cert=bytes(bundle["control_member_cert"]),
            head_signer_cert=bytes(bundle["head_signer_cert"]),
            peer_seq=next_peer_seq,
        )
        # Collect real validator-signed probe_evidence so the renewed term>=2 RelayRecord satisfies
        # pxp2p validate_relay_set_with_genesis_set (probe_receipts_cid) and relay_rows_verified.
        cap_slots = max(int(mine["capacity_slots"]), 64)
        cand_rec = dict(
            mine,
            status="active",
            term=int(mine["term"]) + 1,
            role_cert_cid=new_relay_cid,
            certificates=cbor.sorted_set([new_relay_cid, new_cm_cid, new_hs_cid, new_op_cid]),
            peer_seq=next_peer_seq,
            capacity_slots=cap_slots,
        )
        cand_rec.pop("gone_reason", None)
        probe_evidence = RVS.collect_probe_evidence_from_validators(
            vals,
            binding=S.lineage_binding(**S.binding_of(ro)),
            relay_record=cand_rec,
            certificates=[
                bytes(bundle["relay_cert"]),
                bytes(bundle["control_member_cert"]),
                bytes(bundle["head_signer_cert"]),
                bytes(bundle["operator_cert"]),
            ],
            threshold=int(h.plan["validator_quorum"]),
            tolerate_unreachable=True,
        )
        payload = {
            **bundle,
            "peer_record": peer_rec,
            "probe_evidence": probe_evidence,
            "capacity_slots": cap_slots,
        }
        res_key = rp.key("control-renewal-result/" + own.hex())
        old_res, _ = store.get(res_key)
        old_mod = int(old_res.mod_revision) if old_res is not None else 0
        pkey = rp.key("pending-control-renewal/" + own.hex())
        log(f"RENEW_CONTROL_SUBMIT relay={h.index} submitting operator-signed control-member bundle to relays/0")
        if not store.txn([], [Put(pkey, cbor.encode(payload))], []).succeeded:
            return {"ok": False, "step": "submit", "why": "etcd txn failed submitting pending-control-renewal"}
        dl = time.monotonic() + float(timeout_s)
        res = None
        while time.monotonic() < dl:
            cur, _ = store.get(res_key)
            if cur is not None and int(cur.mod_revision) > old_mod:
                res = cbor.decode(cur.value)
                break
            time.sleep(0.5)
        if not isinstance(res, dict):
            return {"ok": False, "step": "commit", "why": f"registry leader did not commit within {timeout_s:.0f} s"}
        if not res.get("ok"):
            return {"ok": False, "step": "commit", "why": f"{res.get('status')}: {res.get('reason')}"}
        _atomic(h.volume / "control-member-certs.cbor", cbor.encode({**bundle, "peer_record": peer_rec}), mode=0o600)
        row2, _ = store.get(rp.key("relay/" + own.hex()))
        mine2 = S.RELAY_RECORD.decode(row2.value) if row2 is not None else mine
        return {
            "ok": True,
            "step": "done",
            "seconds": round(time.time() - t0, 1),
            "out_of_set_s": 0.0,
            "peer_seq": int(mine2["peer_seq"]),
        }
    finally:
        try:
            store.close()
        except Exception:
            pass


def look(h: RelayHost, *, due_fraction: float = DUE_FRACTION, renew_fn=renew, now_ms: int | None = None, log=say) -> dict:
    """One look of the per-host timer. Returns the decision (with ``result`` when a renewal was tried)."""
    now = _now_ms() if now_ms is None else int(now_ms)
    cur_role, _cur_op = h.current_certs()
    current = cert_body(cur_role)
    staged_raw, staged, err = h.staged_certs(), None, ""
    if staged_raw is not None:
        try:
            staged = check_staged(role_cert=staged_raw[0], operator_cert=staged_raw[1], root_pub=h.pin.read_bytes(),
                                  run_id=str(current["run_id"]) if current["run_id"] != "*" else str(h.run_object()["run_id"]),
                                  node_pubkey=bytes(h.identity().node_pubkey), now_ms=now)
        except ValueError as exc:
            err = f"the staged certificate is refused: {exc}"
    d = decide(current=current, staged=staged, staged_error=err, now_ms=now, install_now=(h.staged / STAGED_NOW).is_file(),
               due_fraction=due_fraction)
    if staged is not None and staged_raw[0] == cur_role:
        # the staged certificate already is the relay's document: an installation stopped after the leave (the record
        # is gone) or after the admission (nothing left to do). `renew` reads the committed record and goes on there.
        d = {**d, "action": "install", "new_serial": int(staged["serial"]), "resumed": True,
             "new_left_s": (int(staged["not_after_unix_ms"]) - now) // 1000}
    i = h.index
    if d["action"] == "not-due":
        _write_status(h, state="not-due", last_step="check", expires_in_s=d["left_s"], consecutive_failures=0)
        return d
    if d["action"] in ("missing", "expired"):
        _write_status(h, state=d["action"], last_step="check", last_error=d["why"],
                      expires_in_s=d["left_s"], consecutive_failures=_prev_failures(h))
        log(f"RENEW_CERT_{'EXPIRED' if d['action'] == 'expired' else 'MISSING'} relay={i} serial={d['serial']} expires_in_s={d['left_s']} "
            f"of {d['life_s']}: {d['why']}. The operator signs the next one: `fleetctl renew role-cert --stage` where the operator key lives")
        return d
    log(f"RENEW_START relay={i} serial {d['serial']} (expires in {d['left_s']} s) -> serial {d['new_serial']} (lives {d['new_left_s']} s)")
    if h.is_control_member() and h.plan.get("control_member_cert_renewal") and renew_fn is renew:
        bundle = h.staged_control_bundle()
        res = renew_control_member(h, bundle, log=log) if bundle is not None else {"ok": False, "step": "stage", "why": "missing control-member-bundle.cbor"}
    else:
        res = renew_fn(h, staged_raw[0], staged_raw[1], log=log)
    d["result"] = res
    if res.get("ok"):
        for name in (STAGED_ROLE, STAGED_OPERATOR, STAGED_CONTROL_BUNDLE, STAGED_NOW, "candidate.cbor"):
            (h.staged / name).unlink(missing_ok=True)
        (h.staged / "last.json").write_text(json.dumps({"at_unix_ms": _now_ms(), "serial": d["new_serial"], **res}, sort_keys=True) + "\n")
        _write_status(h, state="renewed", last_step=str(res.get("step") or "done"),
                      expires_in_s=d["new_left_s"], consecutive_failures=0)
        log(f"RENEWED relay={i} serial={d['new_serial']} valid_for_s={d['new_left_s']} took_s={res.get('seconds')} "
            f"out_of_the_signed_set_s={res.get('out_of_set_s')} peer_seq={res.get('peer_seq')} step={res.get('step')}")
    else:
        fails = _prev_failures(h) + 1
        _write_status(h, state="failed", last_step=str(res.get("step") or "renew"),
                      last_error=str(res.get("why") or ""), expires_in_s=d["left_s"], consecutive_failures=fails)
        log(f"RENEW_FAILED relay={i} step={res.get('step')} why={res.get('why')} (tried again at the next look)")
    return d


def watch(h: RelayHost, *, interval_s: float, once: bool = False, due_fraction: float = DUE_FRACTION) -> int:
    say(f"RENEW_WATCH relay={h.index} host={h.host} one look every {interval_s:.0f} s; renews when {due_fraction:.2f} of the "
        f"certificate's life is left and a newer one is staged in {h.staged}")
    n, last = 0, ""
    while True:
        try:
            d = look(h, due_fraction=due_fraction)
        except SystemExit as exc:
            say(f"RENEW_REFUSED relay={h.index} {exc}")
            return 2
        except Exception as exc:  # noqa: BLE001 - a look that fails is tried again; the line says why
            d = {"action": "error"}
            say(f"RENEW_LOOK_FAILED relay={h.index} {type(exc).__name__}: {str(exc)[:300]}")
        if d["action"] == "not-due" and (n % 30 == 0 or last != "not-due"):
            say(f"RENEW_NOT_DUE relay={h.index} serial={d['serial']} expires_in_s={d['left_s']} of {d['life_s']} staged={d['staged']}")
        last, n = d["action"], n + 1
        if once:
            return 0 if d["action"] in ("not-due",) or (d.get("result") or {}).get("ok") else 3
        time.sleep(float(interval_s) if (d.get("result") or {"ok": True}).get("ok") else min(float(interval_s), 20.0))


# --------------------------------------------------------------------------------------------- command lines
def cmd_sign(a) -> int:
    """Where the operator seed lives: the next certificate of one relay key, into --out-dir."""
    from ops.launch.fine3 import fleet_ops as FO
    from mesh.wire import cbor

    work = Path(a.work).resolve()
    ro = FO._run_object(work / "run")
    op_env = bytes(cbor.decode((work / "run" / "relays.cbor").read_bytes())[0]["operator_cert"])
    role = sign_renewal(run_object=ro, operator_cert=op_env, operator_seed=FO._seed_file(a.operator_seed_file),
                        node_pubkey=bytes.fromhex(a.node_pubkey_hex), serial=int(a.serial),
                        valid_ms=None if a.valid_s is None else int(float(a.valid_s) * 1000))
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / STAGED_ROLE).write_bytes(role)
    (out / STAGED_OPERATOR).write_bytes(op_env)
    b = cert_body(role)
    print("RENEWAL_SIGNED " + json.dumps({"serial": int(b["serial"]), "relay_id": bytes(b["subject_peer_id"]).hex(),
                                          "not_after_unix_ms": int(b["not_after_unix_ms"]),
                                          "lives_s": (int(b["not_after_unix_ms"]) - int(b["not_before_unix_ms"])) // 1000,
                                          "dir": str(out)}, sort_keys=True), flush=True)
    return 0


def cmd_sign_control(a) -> int:
    """Where the operator seed lives: sign all three control-member role certificates + operator order."""
    from mesh.control import control_member_renewal as CMR, schema as S
    from mesh.wire import cbor
    from ops.launch.fine3 import fleet_ops as FO

    work = Path(a.work).resolve()
    ro = FO._run_object(work / "run")
    binding = S.lineage_binding(**S.binding_of(ro))
    op_env = bytes(cbor.decode((work / "run" / "relays.cbor").read_bytes())[0]["operator_cert"])
    bundle = CMR.sign_control_member_renewal_bundle(
        run_object=ro,
        binding=binding,
        operator_cert=op_env,
        operator_seed=FO._seed_file(a.operator_seed_file),
        node_pubkey=bytes.fromhex(a.node_pubkey_hex),
        seq=int(a.seq),
        serial_base=int(a.serial),
        valid_ms=None if a.valid_s is None else int(float(a.valid_s) * 1000),
    )
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    _atomic(out / STAGED_CONTROL_BUNDLE, cbor.encode(bundle), mode=0o644)
    b = cert_body(bundle["relay_cert"])
    print("RENEWAL_SIGNED " + json.dumps({
        "serial": int(b["serial"]),
        "seq": int(a.seq),
        "control_member": True,
        "relay_id": bytes(b["subject_peer_id"]).hex(),
        "not_after_unix_ms": int(b["not_after_unix_ms"]),
        "lives_s": (int(b["not_after_unix_ms"]) - int(b["not_before_unix_ms"])) // 1000,
        "dir": str(out),
    }, sort_keys=True), flush=True)
    return 0


def cmd_show(a) -> int:
    """On a relay host: the certificate in use and the staged one (no key is used for anything)."""
    plan = json.loads(Path(a.plan).read_text())
    h = RelayHost(plan, a.host, a.relay_index)
    cur = cert_body(h.current_certs()[0])
    now = _now_ms()
    doc = {"relay": h.index, "serial": int(cur["serial"]), "expires_in_s": (int(cur["not_after_unix_ms"]) - now) // 1000,
           "life_s": (int(cur["not_after_unix_ms"]) - int(cur["not_before_unix_ms"])) // 1000,
           "node_pubkey_hex": bytes(h.identity().node_pubkey).hex(), "staged": None,
           "relay_id": bytes(h.identity().peer_id).hex(),
           "certs_b64": [__import__("base64").b64encode(c).decode() for c in h.current_certs()],
           "last": json.loads((h.staged / "last.json").read_text()) if (h.staged / "last.json").is_file() else None}
    st = h.staged_certs()
    if st is not None:
        sb = cert_body(st[0])
        doc["staged"] = {"serial": int(sb["serial"]), "expires_in_s": (int(sb["not_after_unix_ms"]) - now) // 1000}
    print("RENEW_SHOW " + json.dumps(doc, sort_keys=True), flush=True)
    return 0


def cmd_watch(a) -> int:
    plan = json.loads(Path(a.plan).read_text())
    cfg = plan.get("relay_cert_renewal") or {}
    h = RelayHost(plan, a.host, a.relay_index)
    return watch(h, interval_s=float(a.interval_s or cfg.get("interval_s") or 60.0), once=bool(a.once),
                 due_fraction=float(cfg.get("due_fraction") or DUE_FRACTION))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("sign", help="where the operator seed lives: sign the next role certificate of one relay key")
    p.add_argument("--work", required=True)
    p.add_argument("--node-pubkey-hex", required=True)
    p.add_argument("--operator-seed-file", required=True)
    p.add_argument("--serial", type=int, required=True)
    p.add_argument("--valid-s", type=float, default=None, help="shorter than the sealed lifetime (never longer)")
    p.add_argument("--out-dir", required=True)
    p.set_defaults(fn=cmd_sign)
    p = sub.add_parser("sign-control", help="where the operator seed lives: sign all three control-member role certificates")
    p.add_argument("--work", required=True)
    p.add_argument("--node-pubkey-hex", required=True)
    p.add_argument("--operator-seed-file", required=True)
    p.add_argument("--seq", type=int, required=True)
    p.add_argument("--serial", type=int, required=True)
    p.add_argument("--valid-s", type=float, default=None)
    p.add_argument("--out-dir", required=True)
    p.set_defaults(fn=cmd_sign_control)
    for name, fn in (("watch", cmd_watch), ("show", cmd_show)):
        p = sub.add_parser(name)
        p.add_argument("--plan", required=True)
        p.add_argument("--host", required=True)
        p.add_argument("--relay-index", type=int, required=True)
        if name == "watch":
            p.add_argument("--interval-s", type=float, default=0.0)
            p.add_argument("--once", action="store_true")
        p.set_defaults(fn=fn)
    a = ap.parse_args(argv)
    return int(a.fn(a) or 0)


if __name__ == "__main__":
    sys.exit(main())
