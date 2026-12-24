"""Standalone per-validator OS process (and attachable gRPC handler) for runtime relay membership quorum (T3/U2/U6).

Each validator runs in its OWN OS process and loads ONLY its own single 32-byte
Ed25519 seed file (enforced via single-key validator directory check; never
holding sibling validator keys). On an admission request:
  1. Verifies the candidate relay's certificate chain against the run's root
     pubkey using the validator's OWN clock (never trusting caller ``now_ms``).
  2. Performs an independent live gRPC ``Backbone.Ping`` probe against the
     candidate relay's declared public endpoint(s) (over TLS when enabled) and
     signs its own probe receipt.
  3. Checks validator policy (capacity floor, allow/deny lists, capped validity
     window) and signs its own Ed25519 vote over the canonical admission body.

On a leave/revoke request (U2):
  1. Requires a signed caller authorization (``leave_auth``):
     - ``action='leave'``: signed by the target relay's OWN key, verified
       against its root-chained ``role-cert`` and ``peer_id``.
     - ``action='revoke'``: signed by EITHER the target relay's root-chained
       ``operator-cert`` key OR a configured quorum-policy / root revocation
       authority key.
  2. Checks the validator's own view (control-store active relay record when
     connected) and refuses unknown/inactive relays and planned ``leave`` of
     control-plane voters.
  3. Enforces the validator's own clock, clock skew, and capped validity window.

Transport security (U2):
  - ``serve_validator`` uses ``mesh.runtime.backbone.tls.add_grpc_server_port``
    (and run-bound TLS interceptor when enabled), refusing plaintext connections
    whenever transport encryption is active.
  - ``_rpc`` uses ``mesh.runtime.backbone.tls.make_grpc_channel``.
  - ``attach_relay_validator_handlers`` allows a unified per-host validator
    service (coordinated with ``the admit lane``) to host relay membership
    voting inside the same single-key validator OS process.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import signal
import sys
import time
from concurrent import futures
from pathlib import Path
from typing import Callable, Iterable

import grpc
from nacl.signing import SigningKey

from mesh.control import relay_membership as rm
from mesh.control import schema as S
from mesh.runtime.backbone import tls as btls
from mesh.wire import cbor, envelope, ids
from mesh.wire.status import DynError, DynStatus as D

log = logging.getLogger(__name__)

SERVICE_NAME = "mesh.dyn.v1.RelayValidator"
METHOD_HEALTH = f"/{SERVICE_NAME}/Health"
METHOD_PROBE_AND_SIGN_ADMIT = f"/{SERVICE_NAME}/ProbeAndSignAdmit"
METHOD_SIGN_ADMIT_VOTE = f"/{SERVICE_NAME}/SignAdmitVote"
METHOD_SIGN_LEAVE_VOTE = f"/{SERVICE_NAME}/SignLeaveVote"
MAX_MSG_BYTES = 256 * 1024

DEFAULT_MAX_WINDOW_MS = 3_600_000        # 1 hour default validity window cap (U2)
HARD_MAX_WINDOW_MS = 86_400_000          # 24 hour absolute ceiling
DEFAULT_MAX_SKEW_MS = 60_000             # 60s clock-skew tolerance on issued_unix_ms


def _make_etcd_relay_view(etcd_endpoints: list[str], run_id: str) -> Callable[[bytes], dict | None]:
    """Create a validator-local control-store view lookup for active relay records."""
    from mesh.control.client import EtcdControlStore

    store = EtcdControlStore(list(etcd_endpoints))
    rp = S.Partition(str(run_id), "relays")

    def _lookup(peer_id: bytes) -> dict | None:
        row, _ = store.get(rp.key(S.rest("relay", bytes(peer_id).hex())))
        if row is None or not row.value:
            return None
        try:
            return S.RELAY_RECORD.decode(row.value)
        except Exception:
            return None

    return _lookup


class SingleKeyRelayValidator:
    """One validator identity holding strictly one Ed25519 seed."""

    def __init__(
        self,
        *,
        validator_id: str,
        seed: bytes,
        root_pubkey: bytes,
        binding: dict,
        min_capacity_slots: int = 16,
        deny_peers: Iterable[bytes] = (),
        testing: bool = False,
        clock: Callable[[], int] | None = None,
        max_window_ms: int = DEFAULT_MAX_WINDOW_MS,
        max_skew_ms: int = DEFAULT_MAX_SKEW_MS,
        revoke_authority_pubkeys: Iterable[bytes] = (),
        relay_view: Callable[[bytes], dict | None] | None = None,
        voter_peers: Iterable[bytes] = (),
    ) -> None:
        if not isinstance(seed, (bytes, bytearray)) or len(seed) != 32:
            raise ValueError("validator seed must be 32 bytes")
        if not isinstance(root_pubkey, (bytes, bytearray)) or len(root_pubkey) != 32:
            raise ValueError("root_pubkey must be 32 bytes")
        if type(max_window_ms) is not int or not (1_000 <= max_window_ms <= HARD_MAX_WINDOW_MS):
            raise ValueError(f"max_window_ms must be 1000..{HARD_MAX_WINDOW_MS}")
        if type(max_skew_ms) is not int or max_skew_ms < 0:
            raise ValueError("max_skew_ms must be a non-negative integer")
        self.validator_id = str(validator_id)
        self._seed = bytes(seed)
        self.pubkey = bytes(SigningKey(self._seed).verify_key)
        self.kid = ids.kid(self.pubkey)
        self.root_pubkey = bytes(root_pubkey)
        self.binding = dict(binding)
        self.min_capacity_slots = int(min_capacity_slots)
        self.deny_peers = {bytes(p) for p in deny_peers}
        self.testing = bool(testing)
        self._clock: Callable[[], int] = (
            clock if clock is not None else (lambda: time.time_ns() // 1_000_000)
        )
        self.max_window_ms = int(max_window_ms)
        self.max_skew_ms = int(max_skew_ms)
        self.revoke_authority_pubkeys = tuple(bytes(p) for p in revoke_authority_pubkeys if len(bytes(p)) == 32)
        self._relay_view = relay_view
        self.voter_peers: set[bytes] = {bytes(p) for p in voter_peers}

    def _now_ms(self) -> int:
        return int(self._clock())

    def _check_window(self, issued_unix_ms: int, expiry_unix_ms: int, now_ms: int) -> None:
        if type(issued_unix_ms) is not int or type(expiry_unix_ms) is not int or expiry_unix_ms <= issued_unix_ms:
            raise DynError(D.RECORD_REJECTED, "invalid vote validity timestamps")
        window = expiry_unix_ms - issued_unix_ms
        if window > self.max_window_ms:
            raise DynError(
                D.RECORD_REJECTED,
                f"requested validity window {window}ms exceeds validator cap {self.max_window_ms}ms",
            )
        if issued_unix_ms > now_ms + self.max_skew_ms or issued_unix_ms < now_ms - self.max_skew_ms:
            raise DynError(D.NOT_YET_VALID, "issued_unix_ms outside validator clock skew")
        if now_ms > expiry_unix_ms + self.max_skew_ms:
            raise DynError(D.EXPIRED, "requested validity window already expired")

    def health(self) -> dict:
        return {
            "ok": True,
            "validator_id": self.validator_id,
            "pid": os.getpid(),
            "pubkey_hex": self.pubkey.hex(),
            "kid_hex": self.kid.hex(),
            "max_window_ms": self.max_window_ms,
            "tls_enabled": btls.grpc_tls_enabled(),
        }

    def probe_candidate(self, payload: dict) -> dict:
        """Verify candidate certs against root using validator's own clock, probe live endpoints, and return ONE signed probe receipt."""
        try:
            rec = payload["relay_record"]
            certs = payload.get("certificates") or ()
            # U2: ALWAYS use validator's own clock, never trust caller payload["now_ms"].
            now_ms = self._now_ms()
            timeout_s = max(0.2, min(30.0, int(payload.get("probe_timeout_ms", 3000)) / 1000.0))
            peer_id = bytes(rec["peer_id"])
            if peer_id in self.deny_peers:
                raise DynError(D.ROLE_DENIED, "candidate peer denied by validator policy")
            if int(rec.get("capacity_slots", 0)) < self.min_capacity_slots:
                raise DynError(D.REFUSED_CAPACITY, "candidate capacity_slots below validator minimum")
            rm.verify_relay_certificates(
                rec,
                certs,
                root_pubkey=self.root_pubkey,
                binding=self.binding,
                now_ms=now_ms,
                testing=self.testing,
            )
            receipt = rm.probe_relay_endpoint_single(
                binding=self.binding,
                target_peer_id=peer_id,
                public_endpoints=list(rec.get("public_endpoints") or ()),
                validator_seed=self._seed,
                now_ms=now_ms,
                timeout_s=timeout_s,
            )
            return {
                "ok": True,
                "validator_id": self.validator_id,
                "pid": os.getpid(),
                "receipt": receipt,
            }
        except DynError as exc:
            return {
                "ok": False,
                "validator_id": self.validator_id,
                "pid": os.getpid(),
                "status": exc.status.name,
                "reason": str(exc),
            }
        except Exception as exc:
            return {
                "ok": False,
                "validator_id": self.validator_id,
                "pid": os.getpid(),
                "status": D.RECORD_REJECTED.name,
                "reason": str(exc),
            }

    def sign_admit_vote(self, payload: dict) -> dict:
        """Verify certs, probe_receipts_cid binding, validator clock & window cap, and sign ONE admission vote."""
        try:
            rec = payload["relay_record"]
            certs = payload.get("certificates") or ()
            probe_evidence = bytes(payload["probe_evidence"])
            admission_seq = int(payload["admission_seq"])
            issued_unix_ms = int(payload["issued_unix_ms"])
            expiry_unix_ms = int(payload["expiry_unix_ms"])
            # U2: ALWAYS use validator's own clock & cap the validity window.
            now_ms = self._now_ms()
            self._check_window(issued_unix_ms, expiry_unix_ms, now_ms)
            peer_id = bytes(rec["peer_id"])
            if peer_id in self.deny_peers:
                raise DynError(D.ROLE_DENIED, "candidate peer denied by validator policy")
            if int(rec.get("capacity_slots", 0)) < self.min_capacity_slots:
                raise DynError(D.REFUSED_CAPACITY, "candidate capacity_slots below validator minimum")
            if rec.get("probe_receipts_cid") != ids.cid(probe_evidence):
                raise DynError(D.REFUSED_BINDING, "probe_receipts_cid does not match probe_evidence")
            rm.verify_relay_certificates(
                rec,
                certs,
                root_pubkey=self.root_pubkey,
                binding=self.binding,
                now_ms=now_ms,
                testing=self.testing,
            )
            vote = rm.sign_relay_admission_vote(
                self.binding,
                rec,
                action="admit",
                admission_seq=admission_seq,
                issued_unix_ms=issued_unix_ms,
                expiry_unix_ms=expiry_unix_ms,
                validator_seed=self._seed,
                attestation_ref=payload.get("attestation_ref"),
            )
            return {
                "ok": True,
                "validator_id": self.validator_id,
                "pid": os.getpid(),
                "signature": vote,
            }
        except DynError as exc:
            return {
                "ok": False,
                "validator_id": self.validator_id,
                "pid": os.getpid(),
                "status": exc.status.name,
                "reason": str(exc),
            }
        except Exception as exc:
            return {
                "ok": False,
                "validator_id": self.validator_id,
                "pid": os.getpid(),
                "status": D.RECORD_REJECTED.name,
                "reason": str(exc),
            }

    def sign_leave_vote(self, payload: dict) -> dict:
        """Authenticate caller, check validator's own view & clock, cap window, and sign ONE leave/revoke vote (U2)."""
        try:
            rec = payload["relay_record"]
            action = str(payload.get("action", "leave"))
            if action not in ("leave", "revoke"):
                raise DynError(D.RECORD_REJECTED, f"invalid leave action {action}")
            admission_seq = int(payload["admission_seq"])
            issued_unix_ms = int(payload["issued_unix_ms"])
            expiry_unix_ms = int(payload["expiry_unix_ms"])
            now_ms = self._now_ms()
            self._check_window(issued_unix_ms, expiry_unix_ms, now_ms)

            peer_id = bytes(rec["peer_id"])
            if action == "leave" and peer_id in self.voter_peers:
                raise DynError(
                    D.ROLE_DENIED,
                    "planned leave refused for control-plane voter relay",
                )

            # The validator decides against ITS OWN view of the relay, never
            # the caller's copy: without a view it signs no leave or revoke,
            # and the operator, certificates and every other field the vote
            # covers are taken from the validator's own active record. (A
            # caller could otherwise name itself as the relay's operator in
            # the record it sends and have its own operator key accepted.)
            if self._relay_view is None:
                raise DynError(
                    D.REFUSED_STATE,
                    "validator has no relay view; leave and revoke votes need its own control-store view",
                )
            active = self._relay_view(peer_id)
            if active is None or active.get("status") != "active":
                raise DynError(
                    D.REFUSED_STATE,
                    "target relay is not active in validator view",
                )
            if (
                bytes(active.get("peer_id", b"")) != peer_id
                or str(active.get("relay_id", "")) != str(rec.get("relay_id", ""))
                or int(active.get("term", -1)) != int(rec.get("term", -2))
            ):
                raise DynError(
                    D.REFUSED_BINDING,
                    "relay record does not match active relay in validator view",
                )
            if str(active.get("operator_id", "")) != str(rec.get("operator_id", "")):
                raise DynError(
                    D.REFUSED_BINDING,
                    "relay record operator does not match active relay in validator view",
                )
            rec = dict(active)

            # Authenticate caller: relay's own key for planned leave; operator or quorum-policy key for revoke.
            rm.verify_relay_leave_auth(
                payload.get("leave_auth"),
                relay_record=rec,
                certificates=payload.get("certificates") or (),
                root_pubkey=self.root_pubkey,
                binding=self.binding,
                action=action,
                admission_seq=admission_seq,
                issued_unix_ms=issued_unix_ms,
                expiry_unix_ms=expiry_unix_ms,
                now_ms=now_ms,
                max_window_ms=self.max_window_ms,
                max_skew_ms=self.max_skew_ms,
                revoke_authority_pubkeys=self.revoke_authority_pubkeys,
                testing=self.testing,
            )

            vote = rm.sign_relay_admission_vote(
                self.binding,
                rec,
                action=action,
                admission_seq=admission_seq,
                issued_unix_ms=issued_unix_ms,
                expiry_unix_ms=expiry_unix_ms,
                validator_seed=self._seed,
            )
            return {
                "ok": True,
                "validator_id": self.validator_id,
                "pid": os.getpid(),
                "signature": vote,
            }
        except DynError as exc:
            return {
                "ok": False,
                "validator_id": self.validator_id,
                "pid": os.getpid(),
                "status": exc.status.name,
                "reason": str(exc),
            }
        except Exception as exc:
            return {
                "ok": False,
                "validator_id": self.validator_id,
                "pid": os.getpid(),
                "status": D.RECORD_REJECTED.name,
                "reason": str(exc),
            }


def attach_relay_validator_handlers(server: grpc.Server, validator: SingleKeyRelayValidator) -> None:
    """Mount RelayValidator gRPC handlers onto an existing gRPC server (for shared single-process validator hosts)."""

    def _wrap(fn):
        def _handler(raw_req: bytes, _ctx) -> bytes:
            payload = cbor.decode(bytes(raw_req), max_size=MAX_MSG_BYTES) if raw_req else {}
            return cbor.encode(fn(payload))

        return grpc.unary_unary_rpc_method_handler(_handler)

    handlers = {
        "Health": _wrap(lambda _p: validator.health()),
        "ProbeAndSignAdmit": _wrap(validator.probe_candidate),
        "SignAdmitVote": _wrap(validator.sign_admit_vote),
        "SignLeaveVote": _wrap(validator.sign_leave_vote),
    }
    server.add_generic_rpc_handlers((grpc.method_handlers_generic_handler(SERVICE_NAME, handlers),))


def serve_validator(
    validator: SingleKeyRelayValidator,
    listen: str,
    *,
    workers: int = 4,
    tls_override: bool | None = None,
    cert_path: str | None = None,
    key_path: str | None = None,
    ca_path: str | None = None,
):
    interceptors = []
    use_tls = btls.grpc_tls_enabled() if tls_override is None else bool(tls_override)
    if use_tls:
        eff_ca = ca_path or os.environ.get(btls.ENV_GRPC_TLS_CA, "").strip()
        raw_rg = (
            validator.binding.get("run_genesis_id")
            or os.environ.get(btls.ENV_GRPC_TLS_RUN_GENESIS_ID)
        )
        rg_bytes = btls._normalize_run_genesis_bytes(raw_rg)
        # only relays and operators' tools dial a validator: the sealed mtls_control decides
        req_cli = btls.require_client_auth_on_server(trusted_peers_only=True)
        if rg_bytes is not None and eff_ca and Path(eff_ca).is_file():
            interceptors.append(
                btls.make_tls_run_binding_interceptor(
                    rg_bytes,
                    Path(eff_ca).read_bytes(),
                    require_client_cert=req_cli,
                )
            )
    server = grpc.server(
        futures.ThreadPoolExecutor(max_workers=workers),
        interceptors=interceptors,
    )
    attach_relay_validator_handlers(server, validator)
    bound = btls.add_grpc_server_port(
        server,
        listen,
        tls_override=tls_override,
        cert_path=cert_path,
        key_path=key_path,
        ca_path=ca_path,
        trusted_peers_only=True,
    )
    if not bound:
        raise RuntimeError(f"failed to bind validator server on {listen}")
    server.start()
    return server, bound


def _rpc(
    endpoint: str,
    method: str,
    payload: dict,
    *,
    timeout_s: float = 10.0,
    tls_override: bool | None = None,
    ca_path: str | None = None,
) -> dict:
    with btls.make_grpc_channel(
        endpoint,
        tls_override=tls_override,
        ca_path=ca_path,
        apply_dial_map=False,
    ) as ch:
        raw = ch.unary_unary(method)(cbor.encode(payload), timeout=timeout_s)
    return cbor.decode(bytes(raw), max_size=MAX_MSG_BYTES)


def wait_validators_ready(endpoints: Iterable[str], *, timeout_s: float = 10.0) -> list[dict]:
    ep_list = list(endpoints)
    deadline = time.monotonic() + timeout_s
    last_err = None
    while time.monotonic() < deadline:
        results = []
        ok = True
        for ep in ep_list:
            try:
                r = _rpc(ep, METHOD_HEALTH, {}, timeout_s=2.0)
                if not r.get("ok"):
                    ok = False
                    break
                results.append(r)
            except Exception as exc:
                last_err = exc
                ok = False
                break
        if ok:
            return results
        time.sleep(0.1)
    raise RuntimeError(f"validators not ready within {timeout_s}s: {last_err}")


def _reachable_validators(endpoints: list[str], *, threshold: int, timeout_s: float) -> tuple[list[str], list[dict]]:
    """The listed validators that answer a health call, and the ones that do not.

    Waits up to ``timeout_s`` for all of them; after that goes on with those that answer when they
    are at least ``threshold`` (the record needs no more), and raises below it.
    """
    deadline = time.monotonic() + float(timeout_s)
    while True:
        up: list[str] = []
        down: list[dict] = []
        for ep in endpoints:
            try:
                r = _rpc(ep, METHOD_HEALTH, {}, timeout_s=2.0)
                if r.get("ok"):
                    up.append(ep)
                else:
                    down.append({"endpoint": ep, "reason": str(r.get("reason") or "not ok")})
            except Exception as exc:
                down.append({"endpoint": ep, "reason": f"{type(exc).__name__}: {str(exc)[:200]}"})
        if not down or (time.monotonic() >= deadline and len(up) >= int(threshold)):
            return up, down
        if time.monotonic() >= deadline:
            raise DynError(
                D.RETRY_UNAVAILABLE,
                f"validator quorum unmet: {len(up)} of {len(endpoints)} validators answer, {threshold} needed: {down}",
            )
        time.sleep(0.2)


def _rpc_or_error(tolerate: bool, ep: str, method: str, payload: dict, *, timeout_s: float) -> dict:
    """``_rpc``; with ``tolerate`` a transport failure is one validator's refusal, not the caller's."""
    if not tolerate:
        return _rpc(ep, method, payload, timeout_s=timeout_s)
    try:
        return _rpc(ep, method, payload, timeout_s=timeout_s)
    except Exception as exc:
        return {"ok": False, "endpoint": ep, "status": D.RETRY_UNAVAILABLE.name,
                "reason": f"{type(exc).__name__}: {str(exc)[:200]}"}


def collect_probe_evidence_from_validators(
    validator_endpoints: Iterable[str],
    *,
    binding: dict,
    relay_record: dict,
    certificates: Iterable[bytes],
    threshold: int,
    probe_timeout_s: float = 3.0,
    startup_wait_s: float = 10.0,
    tolerate_unreachable: bool = False,
) -> bytes:
    """Run Round 1 across independent validator OS processes and assemble canonical signed probe_evidence."""
    ep_list = list(validator_endpoints)
    cert_list = [bytes(c) for c in certificates]
    if tolerate_unreachable:
        ep_list, _unreachable = _reachable_validators(ep_list, threshold=int(threshold), timeout_s=startup_wait_s)
    else:
        wait_validators_ready(ep_list, timeout_s=startup_wait_s)
    receipts: list[dict] = []
    probe_errors: list[dict] = []
    for ep in ep_list:
        r = _rpc_or_error(
            tolerate_unreachable,
            ep,
            METHOD_PROBE_AND_SIGN_ADMIT,
            {
                "relay_record": relay_record,
                "certificates": cert_list,
                "probe_timeout_ms": max(200, int(probe_timeout_s * 1000)),
            },
            timeout_s=max(5.0, probe_timeout_s + 3.0),
        )
        if r.get("ok"):
            receipts.append(r["receipt"])
        else:
            probe_errors.append(r)
    if len(receipts) < int(threshold):
        raise DynError(
            D.REFUSED_RECEIPT,
            f"validator probe quorum unmet ({len(receipts)}/{threshold}): {probe_errors}",
        )
    return rm.assemble_probe_evidence(
        binding=binding,
        target_peer_id=bytes(relay_record["peer_id"]),
        receipts=receipts,
    )


def collect_quorum_admission_from_validators(
    validator_endpoints: Iterable[str],
    *,
    binding: dict,
    relay_record: dict,
    certificates: Iterable[bytes],
    admission_seq: int,
    threshold: int,
    issued_unix_ms: int,
    expiry_unix_ms: int,
    probe_timeout_s: float = 3.0,
    startup_wait_s: float = 10.0,
    attestation_ref: bytes | None = None,
    tolerate_unreachable: bool = False,
) -> dict:
    """Two-round quorum admission across independent validator OS processes (T3/U2).

    Round 1: each validator process independently verifies candidate certs against root
             (using its own clock) and dials the candidate relay's live endpoints,
             returning its own probe receipt.
    Round 2: assemble canonical probe_evidence, bind ``probe_receipts_cid`` into the
             candidate ``relay_record``, and collect independent admission signatures from
             each validator process.

    ``tolerate_unreachable`` (default False: every listed validator must answer, as before): go on
    with the validators that answer when they are at least ``threshold``; the ones that do not are
    returned under ``unreachable``.
    """
    ep_list = list(validator_endpoints)
    cert_list = [bytes(c) for c in certificates]
    unreachable: list[dict] = []
    if tolerate_unreachable:
        ep_list, unreachable = _reachable_validators(ep_list, threshold=int(threshold), timeout_s=startup_wait_s)
    else:
        wait_validators_ready(ep_list, timeout_s=startup_wait_s)

    # Round 1: independent live endpoint probes from separate validator processes.
    receipts: list[dict] = []
    probe_pids: list[int] = []
    probe_errors: list[dict] = []
    for ep in ep_list:
        r = _rpc_or_error(
            tolerate_unreachable,
            ep,
            METHOD_PROBE_AND_SIGN_ADMIT,
            {
                "relay_record": relay_record,
                "certificates": cert_list,
                "probe_timeout_ms": max(200, int(probe_timeout_s * 1000)),
            },
            timeout_s=max(5.0, probe_timeout_s + 3.0),
        )
        if r.get("ok"):
            receipts.append(r["receipt"])
            probe_pids.append(int(r["pid"]))
        else:
            probe_errors.append(r)
    if len(receipts) < threshold:
        raise DynError(
            D.REFUSED_RECEIPT,
            f"validator probe quorum unmet ({len(receipts)}/{threshold}): {probe_errors}",
        )

    probe_evidence = rm.assemble_probe_evidence(
        binding=binding,
        target_peer_id=bytes(relay_record["peer_id"]),
        receipts=receipts,
    )
    final_record = dict(relay_record, probe_receipts_cid=ids.cid(probe_evidence))

    # Round 2: independent admission votes over the probe-bound relay record.
    signatures: list[dict] = []
    vote_pids: list[int] = []
    vote_errors: list[dict] = []
    for ep in ep_list:
        vote_payload: dict = {
            "relay_record": final_record,
            "certificates": cert_list,
            "probe_evidence": probe_evidence,
            "admission_seq": int(admission_seq),
            "issued_unix_ms": int(issued_unix_ms),
            "expiry_unix_ms": int(expiry_unix_ms),
        }
        if attestation_ref is not None:
            vote_payload["attestation_ref"] = bytes(attestation_ref)
        r = _rpc_or_error(tolerate_unreachable, ep, METHOD_SIGN_ADMIT_VOTE, vote_payload, timeout_s=10.0)
        if r.get("ok"):
            signatures.append(r["signature"])
            vote_pids.append(int(r["pid"]))
        else:
            vote_errors.append(r)
    if len(signatures) < threshold:
        raise DynError(
            D.REFUSED_AUTH,
            f"validator admission quorum unmet ({len(signatures)}/{threshold}): {vote_errors}",
        )

    admission_record = rm.assemble_relay_admission_record(
        binding,
        final_record,
        action="admit",
        admission_seq=int(admission_seq),
        issued_unix_ms=int(issued_unix_ms),
        expiry_unix_ms=int(expiry_unix_ms),
        signatures=signatures,
        attestation_ref=attestation_ref,
    )
    return {
        "relay_record": final_record,
        "probe_evidence": probe_evidence,
        "admission_record": admission_record,
        "validator_pids": vote_pids,
        "probe_pids": probe_pids,
        **({"unreachable": unreachable} if tolerate_unreachable else {}),
    }


def collect_quorum_leave_from_validators(
    validator_endpoints: Iterable[str],
    *,
    binding: dict,
    relay_record: dict,
    admission_seq: int,
    threshold: int,
    issued_unix_ms: int,
    expiry_unix_ms: int,
    action: str = "leave",
    leave_auth: bytes | None = None,
    certificates: Iterable[bytes] = (),
    startup_wait_s: float = 10.0,
    tolerate_unreachable: bool = False,
) -> dict:
    """Collect independent authenticated leave/revoke signatures from separate validator OS processes (U2).

    ``tolerate_unreachable``: as for ``collect_quorum_admission_from_validators``.
    """
    ep_list = list(validator_endpoints)
    cert_list = [bytes(c) for c in certificates]
    unreachable: list[dict] = []
    if tolerate_unreachable:
        ep_list, unreachable = _reachable_validators(ep_list, threshold=int(threshold), timeout_s=startup_wait_s)
    else:
        wait_validators_ready(ep_list, timeout_s=startup_wait_s)
    signatures: list[dict] = []
    vote_pids: list[int] = []
    vote_errors: list[dict] = []
    for ep in ep_list:
        req: dict = {
            "relay_record": relay_record,
            "certificates": cert_list,
            "action": action,
            "admission_seq": int(admission_seq),
            "issued_unix_ms": int(issued_unix_ms),
            "expiry_unix_ms": int(expiry_unix_ms),
        }
        if leave_auth is not None:
            req["leave_auth"] = bytes(leave_auth)
        r = _rpc_or_error(tolerate_unreachable, ep, METHOD_SIGN_LEAVE_VOTE, req, timeout_s=10.0)
        if r.get("ok"):
            signatures.append(r["signature"])
            vote_pids.append(int(r["pid"]))
        else:
            vote_errors.append(r)
    if len(signatures) < threshold:
        raise DynError(
            D.REFUSED_AUTH,
            f"validator leave quorum unmet ({len(signatures)}/{threshold}): {vote_errors}",
        )
    leave_record = rm.assemble_relay_admission_record(
        binding,
        relay_record,
        action=action,
        admission_seq=int(admission_seq),
        issued_unix_ms=int(issued_unix_ms),
        expiry_unix_ms=int(expiry_unix_ms),
        signatures=signatures,
    )
    return {
        "leave_record": leave_record,
        "validator_pids": vote_pids,
        **({"unreachable": unreachable} if tolerate_unreachable else {}),
    }


def _read_key32(path: str | Path) -> bytes:
    raw = Path(path).read_bytes()
    if len(raw) == 32:
        return raw
    txt = raw.decode("utf-8").strip()
    return bytes.fromhex(txt)


def _load_voter_peers_from_run_dir(run_dir: Path) -> set[bytes]:
    peers: set[bytes] = set()
    cg_path = run_dir / "cluster-genesis.cbor"
    if cg_path.is_file():
        try:
            cg = cbor.decode(envelope.open_envelope(cg_path.read_bytes())["body"])
            for v in cg.get("initial_voters") or ():
                if isinstance(v, dict) and isinstance(v.get("peer_id"), (bytes, bytearray)):
                    peers.add(bytes(v["peer_id"]))
                elif isinstance(v, (bytes, bytearray)):
                    peers.add(bytes(v))
        except Exception:
            pass
    return peers


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Single-key standalone relay membership validator process")
    ap.add_argument("--validator-id", required=True)
    ap.add_argument("--validator-dir", default="", help="Single-key host directory holding ONLY this validator's seed")
    ap.add_argument("--seed-file", default="", help="32-byte raw or 64-char hex Ed25519 seed file")
    ap.add_argument("--root-pub", default="", help="32-byte raw or 64-char hex root pubkey file outside the work tree")
    ap.add_argument("--trust-root-sha256", default="", help="Pinned 64-hex SHA-256 fingerprint of root.pub")
    ap.add_argument("--binding-file", default="", help="CBOR file containing run binding dict")
    ap.add_argument("--run-dir", default="", help="Run directory containing run-object.cbor and cluster-genesis.cbor")
    ap.add_argument("--etcd-endpoints", default="", help="Comma-separated etcd endpoints for validator's own relay view")
    ap.add_argument("--listen", required=True, help="host:port to bind gRPC server")
    ap.add_argument("--min-capacity-slots", type=int, default=16)
    ap.add_argument("--max-window-ms", type=int, default=DEFAULT_MAX_WINDOW_MS)
    ap.add_argument("--revoke-authority-pub", action="append", default=[], help="32-byte pubkey file or 64-hex for quorum-policy revoke")
    ap.add_argument("--tls-cert", default="", help="Optional TLS server certificate path")
    ap.add_argument("--tls-key", default="", help="Optional TLS server key path")
    ap.add_argument("--tls-ca", default="", help="Optional TLS CA certificate path")
    ap.add_argument("--admission-http-bind", default="127.0.0.1", help="Optional host to co-host ValidatorSignerHTTPServer in the same validator process")
    ap.add_argument("--admission-http-port", type=int, default=0, help="Optional port > 0 to co-host ValidatorSignerHTTPServer in the same single-key process")
    ap.add_argument("--admission-tls-cert", default="", help="The admission signer's run CA leaf (with --tls-ca; required when the run seals tls_required)")
    ap.add_argument("--admission-tls-key", default="")
    ap.add_argument("--testing", action="store_true")
    ap.add_argument("--production", action="store_true")
    ap.add_argument("--allow-legacy-unmarked-run-object", action="store_true")
    args = ap.parse_args(argv)
    if args.production and args.allow_legacy_unmarked_run_object:
        raise SystemExit(
            "REFUSED_CONFLICTING_FLAGS: relay_validator_service: --allow-legacy-unmarked-run-object "
            "cannot be combined with --production"
        )

    seed_path = Path(args.seed_file).resolve() if args.seed_file else None
    if args.validator_dir:
        from ops.launch.fine3.run_ownership_validator import _ensure_single_validator_key_dir

        vdir = Path(args.validator_dir).resolve()
        if seed_path is None:
            cand = vdir / f"{args.validator_id}.seed"
            seed_path = cand if cand.is_file() else (vdir / "validator.seed")
        _ensure_single_validator_key_dir(vdir, seed_path)
    if seed_path is None:
        raise SystemExit("relay_validator_service requires --seed-file or --validator-dir")

    from mesh.control import production_policy as _PP

    run_dir = Path(args.run_dir).resolve() if args.run_dir else None
    cg_ver = _PP.peek_cluster_genesis_version(run_dir) if run_dir is not None else None
    v3_or_prod = bool(args.production) or (cg_ver is not None and (cg_ver >= 3 or cg_ver < 0))
    root_pub_path = Path(args.root_pub).resolve() if args.root_pub else None
    root_pub: bytes | None = None
    if run_dir is not None:
        try:
            root_pub = _PP.resolve_pinned_root_pubkey(
                run_dir,
                root_pub_path=root_pub_path,
                trust_root_sha256=getattr(args, "trust_root_sha256", ""),
                env=os.environ,
                reject_work_dir_path=True,
            )
        except _PP.ProductionPolicyError as exc:
            raise SystemExit(str(exc)) from None
        if root_pub is None:
            if v3_or_prod:
                raise SystemExit(
                    f"REFUSED_MISSING_PINNED_ROOT_KEY: relay_validator_service requires an operator-provisioned root public key pin "
                    f"outside the work tree for version 3 genesis / production (pass --root-pub <outside>, --trust-root-sha256, or set MESH_ROOT_PUBKEY_HEX/PATH)"
                )
            if (run_dir / "root.pub").is_file():
                root_pub = _read_key32(run_dir / "root.pub")
    elif root_pub_path is not None:
        if not root_pub_path.is_file():
            raise SystemExit(f"relay_validator_service: --root-pub not found: {root_pub_path}")
        root_pub = _read_key32(root_pub_path)
    if root_pub is None:
        raise SystemExit("REFUSED_MISSING_PINNED_ROOT_KEY: relay_validator_service requires --root-pub outside work tree or --trust-root-sha256")

    seed = _read_key32(seed_path)

    ro_decoded = None
    if run_dir is not None and (run_dir / "run-object.cbor").is_file():
        ro_decoded = _PP.verify_and_enforce_run_object_file(
            run_dir / "run-object.cbor",
            root_pubkey=root_pub,
            env=os.environ,
            require_production=bool(args.production),
            allow_legacy_unmarked=bool(args.allow_legacy_unmarked_run_object),
            where="relay_validator_service",
            as_system_exit=True,
        )
    # production runs only (launch policy, security lane row G7)
    _PP.refuse_testing_switch_in_production(ro_decoded, bool(args.testing), where="relay_validator_service")
    if args.binding_file:
        binding = cbor.decode(Path(args.binding_file).read_bytes())
    elif ro_decoded is not None:
        binding = S.binding_of(ro_decoded)
    else:
        raise SystemExit("relay_validator_service requires --binding-file or --run-dir with run-object.cbor")

    if ro_decoded is not None:
        # A run that seals transport security gets it here because of the
        # sealed parameter: no plaintext port and no plaintext control-store
        # endpoint, whatever the environment says.
        btls.set_sealed_transport_security(ro_decoded)

    revoke_pubs: list[bytes] = [root_pub]
    for item in args.revoke_authority_pub:
        p = Path(item)
        if p.is_file():
            revoke_pubs.append(_read_key32(p))
        else:
            revoke_pubs.append(bytes.fromhex(str(item).strip()))

    etcd_store = None
    relay_view = None
    if args.etcd_endpoints.strip():
        eps = [e.strip() for e in args.etcd_endpoints.split(",") if e.strip()]
        if eps:
            from mesh.control.client import EtcdControlStore

            etcd_store = EtcdControlStore(eps)
            relay_view = _make_etcd_relay_view(eps, str(binding["run_id"]))

    voter_peers = _load_voter_peers_from_run_dir(run_dir) if run_dir is not None else set()

    validator = SingleKeyRelayValidator(
        validator_id=args.validator_id,
        seed=seed,
        root_pubkey=root_pub,
        binding=binding,
        min_capacity_slots=args.min_capacity_slots,
        max_window_ms=args.max_window_ms,
        revoke_authority_pubkeys=revoke_pubs,
        relay_view=relay_view,
        voter_peers=voter_peers,
        testing=args.testing,
    )
    # sealed relay_tier_policy.signed_bootstrap: this validator signs the current relay list with its own key
    from mesh.control import bootstrap_record as _boot_rec
    _boot_signer = _boot_rec.start_validator_signer_if_sealed(
        etcd_store, ro_decoded, validator_id=args.validator_id, validator_seed=seed)
    server, bound = serve_validator(
        validator,
        args.listen,
        cert_path=(args.tls_cert or None),
        key_path=(args.tls_key or None),
        ca_path=(args.tls_ca or None),
    )

    admission_http_server = None
    admission_http_thread = None
    if int(args.admission_http_port) > 0:
        if ro_decoded is None:
            server.stop(0)
            raise SystemExit("--admission-http-port requires --run-dir with run-object.cbor")
        if etcd_store is None:
            server.stop(0)
            raise SystemExit("--admission-http-port requires --etcd-endpoints (the admission signer needs the control store)")
        import threading
        from mesh.control import open_admission as _OA
        from mesh.control.validator_admission_service import ValidatorSigner, ValidatorSignerHTTPServer

        # The same signer the admission lane's own command starts, with its
        # state kept in this validator's directory: what it has already
        # signed must survive a restart.
        state_dir = Path(args.validator_dir).resolve() if args.validator_dir else seed_path.parent
        admit_signer = ValidatorSigner(
            validator_id=args.validator_id,
            validator_seed=seed,
            run_object=ro_decoded,
            store=etcd_store,
            state_path=state_dir / f"{args.validator_id}.signer_state.json",
        )
        if admit_signer.reader is not None:
            admit_signer.reader = _OA.OpenAdmissionStoreReader(
                etcd_store, ro_decoded, partition=admit_signer.partition,
                hwm_path=state_dir / f"{args.validator_id}.open-admit-hwm.json",
            )
        from mesh.control.validator_admission_service import signer_listener_tls as _signer_listener_tls
        try:
            # a run that seals tls_required gets no plain HTTP signer here either
            _adm_tls = _signer_listener_tls(
                ro_decoded, ca_path=(args.tls_ca or None), cert_path=(args.admission_tls_cert or None),
                key_path=(args.admission_tls_key or None), where="relay_validator_service:admission",
            ) if (args.admission_tls_cert or args.admission_tls_key or btls.is_sealed_tls_required(ro_decoded)) else None
        except RuntimeError as exc:
            server.stop(0)
            raise SystemExit(str(exc)) from None
        admission_http_server = ValidatorSignerHTTPServer(
            (str(args.admission_http_bind), int(args.admission_http_port)),
            admit_signer,
        )
        if _adm_tls:
            admission_http_server.enable_tls(**_adm_tls)
        admission_http_thread = threading.Thread(
            target=admission_http_server.serve_forever,
            name=f"validator-admit-http-{args.validator_id}",
            daemon=True,
        )
        admission_http_thread.start()

    stop_flag = False

    def _stop(_sig, _frame):
        nonlocal stop_flag
        stop_flag = True

    signal.signal(signal.SIGTERM, _stop)
    signal.signal(signal.SIGINT, _stop)
    sys.stdout.write(
        f"RELAY_VALIDATOR_READY id={validator.validator_id} pid={os.getpid()} "
        f"port={bound} tls={int(btls.grpc_tls_enabled())} "
        f"admit_http_port={int(args.admission_http_port)} pub={validator.pubkey.hex()[:16]}\n"
    )
    sys.stdout.flush()
    while not stop_flag:
        time.sleep(0.1)
    if admission_http_server is not None:
        admission_http_server.shutdown()
        admission_http_server.server_close()
    server.stop(1.0)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
