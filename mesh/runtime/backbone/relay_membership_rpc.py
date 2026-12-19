"""Authenticated gRPC request path for runtime validator-quorum relay admission & leave (Item 4 / N6).

Replaces direct etcd queue writes with a real gRPC service ``mesh.dyn.v1.DynRelayMembership``
mounted on every dyn-enabled relay server:
- ``/mesh.dyn.v1.DynRelayMembership/AdmitRelay``
- ``/mesh.dyn.v1.DynRelayMembership/RemoveRelay``
- ``/mesh.dyn.v1.DynRelayMembership/GetAdmissionAudit``

Requests carry canonical CBOR payloads authenticated by validator-quorum Ed25519
signatures and real endpoint probe receipts. Verification runs strictly BEFORE
staging any certificate or touching the control store, and every refusal returns
and records an explicit ``(status, reason)``.
"""
from __future__ import annotations

import logging
from typing import Iterable

import grpc

from mesh.runtime.backbone import tls as btls
from mesh.wire import cbor
from mesh.wire.status import DynStatus as D

log = logging.getLogger(__name__)

SERVICE_NAME = "mesh.dyn.v1.DynRelayMembership"
METHOD_ADMIT = f"/{SERVICE_NAME}/AdmitRelay"
METHOD_REMOVE = f"/{SERVICE_NAME}/RemoveRelay"
METHOD_AUDIT = f"/{SERVICE_NAME}/GetAdmissionAudit"
MAX_REQUEST_BYTES = 256 * 1024


def _decode_request(raw: bytes) -> dict:
    if not isinstance(raw, (bytes, bytearray)) or not (0 < len(raw) <= MAX_REQUEST_BYTES):
        raise ValueError("relay membership request empty or oversized")
    val = cbor.decode(bytes(raw), max_size=MAX_REQUEST_BYTES)
    if not isinstance(val, dict):
        raise ValueError("relay membership request must be a CBOR map")
    return val


def should_mount_relay_membership(runtime) -> bool:
    """Return True only when the relay runtime has a sealed ``relay_tier_policy`` (T2)."""
    if runtime is None:
        return False
    ro = getattr(runtime, "ro", None)
    return isinstance(ro, dict) and isinstance(ro.get("relay_tier_policy"), dict)


def mount_relay_membership_servicer(grpc_server, runtime) -> None:
    """Register ``mesh.dyn.v1.DynRelayMembership`` unary RPC handlers on ``grpc_server``."""

    def _admit(raw_req: bytes, _ctx) -> bytes:
        try:
            payload = _decode_request(raw_req)
            result = runtime.handle_relay_admission_rpc(payload)
        except Exception as exc:
            result = {
                "ok": False,
                "action": "admit",
                "status": D.RECORD_REJECTED.name,
                "reason": str(exc),
            }
        return cbor.encode(result)

    def _remove(raw_req: bytes, _ctx) -> bytes:
        try:
            payload = _decode_request(raw_req)
            result = runtime.handle_relay_leave_rpc(payload)
        except Exception as exc:
            result = {
                "ok": False,
                "action": "leave",
                "status": D.RECORD_REJECTED.name,
                "reason": str(exc),
            }
        return cbor.encode(result)

    def _audit(raw_req: bytes, _ctx) -> bytes:
        try:
            payload = _decode_request(raw_req)
            result = runtime.handle_relay_audit_rpc(payload)
        except Exception as exc:
            result = {
                "ok": False,
                "action": "audit",
                "status": D.REFUSED_AUTH.name,
                "reason": str(exc),
            }
        return cbor.encode(result)

    handlers = {
        "AdmitRelay": grpc.unary_unary_rpc_method_handler(_admit),
        "RemoveRelay": grpc.unary_unary_rpc_method_handler(_remove),
        "GetAdmissionAudit": grpc.unary_unary_rpc_method_handler(_audit),
    }
    generic = grpc.method_handlers_generic_handler(SERVICE_NAME, handlers)
    grpc_server.add_generic_rpc_handlers((generic,))


def _call_membership_rpc(
    endpoints: str | Iterable[str],
    method_path: str,
    payload: dict,
    *,
    timeout_s: float = 10.0,
) -> dict:
    ep_list = [endpoints] if isinstance(endpoints, str) else list(endpoints)
    if not ep_list:
        raise ValueError("at least one relay endpoint is required")
    req_bytes = cbor.encode(payload)
    last_resp: dict | None = None
    last_err: Exception | None = None
    for ep in ep_list:
        try:
            with btls.make_grpc_channel(ep) as ch:
                call = ch.unary_unary(method_path)
                raw_reply = call(req_bytes, timeout=timeout_s)
            resp = cbor.decode(bytes(raw_reply), max_size=MAX_REQUEST_BYTES)
            if isinstance(resp, dict):
                if resp.get("status") == D.RETRY_NOT_LEADER.name:
                    last_resp = resp
                    continue
                return resp
        except Exception as exc:
            last_err = exc
    if last_resp is not None:
        return last_resp
    raise RuntimeError(f"{method_path} failed on all endpoints {ep_list}: {last_err}")


def submit_relay_admission_rpc(
    endpoints: str | Iterable[str],
    *,
    admission_record: bytes,
    relay_record: dict,
    certificates: Iterable[bytes],
    probe_evidence: bytes,
    timeout_s: float = 10.0,
) -> dict:
    """Send an authenticated validator-quorum relay admission RPC to the fleet."""
    payload = {
        "v": 1,
        "record": bytes(admission_record),
        "relay_record": relay_record,
        "certificates": [bytes(c) for c in certificates],
        "probe_evidence": bytes(probe_evidence),
    }
    return _call_membership_rpc(endpoints, METHOD_ADMIT, payload, timeout_s=timeout_s)


def submit_relay_leave_rpc(
    endpoints: str | Iterable[str],
    *,
    leave_record: bytes,
    peer_id: bytes | None = None,
    leave_id: str | None = None,
    reason: str = "leave",
    timeout_s: float = 10.0,
) -> dict:
    """Send an authenticated validator-quorum relay leave/revoke RPC to the fleet."""
    payload: dict = {
        "v": 1,
        "record": bytes(leave_record),
        "reason": str(reason),
    }
    if peer_id is not None:
        payload["peer_id"] = bytes(peer_id)
    if leave_id is not None:
        payload["leave_id"] = str(leave_id)
    return _call_membership_rpc(endpoints, METHOD_REMOVE, payload, timeout_s=timeout_s)


def query_relay_admission_audit_rpc(
    endpoints: str | Iterable[str],
    *,
    audit_request: bytes,
    timeout_s: float = 10.0,
) -> dict:
    """Query the relay-membership audit log with a validator-signed request (T2)."""
    payload = {
        "v": 1,
        "request": bytes(audit_request),
    }
    return _call_membership_rpc(endpoints, METHOD_AUDIT, payload, timeout_s=timeout_s)
