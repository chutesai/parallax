"""Trusted-host validator admission HTTP service for the scale simulator.

Uses the single canonical admission and revocation record format owned by
``mesh.control.open_admission`` (written to ``members/0/open-admit/<pid>`` and
``members/0/open-revoke/<pid>``). Never defines a second admission record.
"""
from __future__ import annotations

import base64
import http.server
import json
import secrets
import socketserver
import threading
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from mesh.control import open_admission as OA
from mesh.control import schema as S
from mesh.wire import cbor, ids
from mesh.wire.status import DynError, DynStatus as D


def _require(cond: bool, status: D, msg: str) -> None:
    if not cond:
        raise DynError(status, msg)


@dataclass
class AdmissionGrant:
    participant_id: str
    record_id: str
    capacity_class: str
    record_bytes: bytes
    join_token_bytes: bytes
    expiry_unix_ms: int


class ValidatorAdmissionAuthority:
    """Trusted-host validator admission policy engine backed by ``mesh.control.open_admission``.

    Enforces ``max_nodes``, per-class limits, optional allow/deny lists, and
    validator-signed revocation. Writes canonical validator-quorum-signed
    admission/revocation records to ``members/0/open-admit/<pid>`` and
    ``members/0/open-revoke/<pid>`` via ``OpenAdmissionStoreReader``.
    """

    def __init__(
        self,
        *,
        run_object: Mapping[str, Any],
        run_dir: Path | None,
        control_service_seed: bytes,
        validator_seeds: Mapping[str, bytes],
        store: Any = None,
        allow_list: Sequence[str] = (),
        deny_list: Sequence[str] = (),
        clock: Any = None,
    ) -> None:
        self.ro = dict(run_object)
        OA.validate_policy(self.ro["open_admission"], self.ro)
        self.policy = dict(self.ro["open_admission"])
        self.binding = S.binding_of(self.ro)
        self.run_dir = Path(run_dir) if run_dir is not None else None
        self.control_seed = bytes(control_service_seed)
        self.validator_seeds = {str(k): bytes(v) for k, v in validator_seeds.items()}
        self.store = store
        self.members_partition = S.Partition(self.ro["run_id"], "members")
        self.reader = (
            OA.OpenAdmissionStoreReader(store, self.ro, partition=self.members_partition)
            if store is not None
            else None
        )
        self.clock = clock or (lambda: int(time.time_ns() // 1_000_000))
        self.allow_list: set[str] = set(allow_list)
        self.deny_list: set[str] = set(deny_list)
        self._lock = threading.Lock()
        self._active: dict[str, tuple[str, str, int]] = {}  # pid -> (capacity_class, record_id, expires_at_ms)
        self._revoked_pids: set[str] = set()
        self._admitted_total = 0
        self._refused_total = 0

    def _max_nodes(self) -> int:
        return int(self.policy.get("max_nodes", self.ro.get("max_nodes", 65536)))

    def _default_ttl_ms(self) -> int:
        return int(self.policy.get("default_record_ttl_ms", OA.DEFAULT_RECORD_TTL_MS))

    def _prune_expired_locked(self, now_ms: int) -> None:
        expired = [pid for pid, (_, _, exp) in self._active.items() if exp <= now_ms]
        for pid in expired:
            del self._active[pid]

    def stats(self) -> dict[str, Any]:
        with self._lock:
            by_class: dict[str, int] = {}
            for cls_name, _, _ in self._active.values():
                by_class[cls_name] = by_class.get(cls_name, 0) + 1
            return {
                "active_nodes": len(self._active),
                "by_class": by_class,
                "max_nodes": self._max_nodes(),
                "admitted_total": self._admitted_total,
                "refused_total": self._refused_total,
                "revoked_nodes": len(self._revoked_pids),
            }

    def admit(
        self,
        *,
        node_pubkey: bytes,
        capacity_class: str,
        incarnation_min: int = 1,
        incarnation_max: int = 1000,
        ttl_ms: int | None = None,
        attestation_ref: bytes | None = None,
    ) -> AdmissionGrant:
        pub = bytes(node_pubkey)
        _require(len(pub) == 32, D.RECORD_REJECTED, "node_pubkey must be 32 bytes")
        pid = ids.participant_id(pub)
        now_ms = int(self.clock())
        max_ttl = int(self.policy.get("max_record_ttl_ms", OA.MAX_RECORD_TTL_MS))
        eff_ttl = min(max_ttl, int(self._default_ttl_ms() if ttl_ms is None else ttl_ms))
        exp_ms = now_ms + eff_ttl
        with self._lock:
            self._prune_expired_locked(now_ms)
            try:
                _require(
                    capacity_class in self.ro["allowed_capacity_classes"],
                    D.REFUSED_ROLE,
                    f"capacity_class {capacity_class!r} not allowed",
                )
                _require(
                    pid not in self._revoked_pids
                    and pid not in self.deny_list
                    and pub.hex() not in self.deny_list,
                    D.REVOKED,
                    "participant denied or revoked",
                )
                if self.allow_list:
                    _require(
                        pid in self.allow_list or pub.hex() in self.allow_list,
                        D.REFUSED_AUTH,
                        "participant not in allow_list",
                    )
                if pid not in self._active:
                    _require(
                        len(self._active) < self._max_nodes(),
                        D.REFUSED_CAPACITY,
                        "fleet max_nodes capacity reached",
                    )
                    class_limits = self.policy.get("class_limits")
                    if isinstance(class_limits, Mapping):
                        cls_limit = int(class_limits.get(capacity_class, 0))
                        cls_count = sum(1 for c, _, _ in self._active.values() if c == capacity_class)
                        _require(
                            cls_count < cls_limit,
                            D.REFUSED_CAPACITY,
                            f"class limit reached for {capacity_class!r} ({cls_count}/{cls_limit})",
                        )
                raw = OA.build_admission_record(
                    run_object=self.ro,
                    participant_id=pid,
                    node_pubkey=pub,
                    capacity_class=capacity_class,
                    incarnation_min=incarnation_min,
                    incarnation_max=incarnation_max,
                    admitted_at_ms=now_ms,
                    expires_at_ms=exp_ms,
                    attestation_ref=attestation_ref if attestation_ref else None,
                    validator_seeds=self.validator_seeds,
                )
                body = cbor.decode(raw)["payload"]
                tok_bytes = self._mint_join_token(pub, capacity_class, now_ms, eff_ttl)
                if self.reader is not None:
                    self.reader.put_admission_record(raw, pid, now_ms=now_ms)
                self._active[pid] = (capacity_class, str(body["record_id"]), int(body["expires_at_ms"]))
                self._admitted_total += 1
                return AdmissionGrant(
                    participant_id=pid,
                    record_id=str(body["record_id"]),
                    capacity_class=capacity_class,
                    record_bytes=raw,
                    join_token_bytes=tok_bytes,
                    expiry_unix_ms=int(body["expires_at_ms"]),
                )
            except DynError:
                self._refused_total += 1
                raise

    def _mint_join_token(self, node_pubkey: bytes, capacity_class: str, now_ms: int, ttl_ms: int) -> bytes:
        from mesh.identity.credentials import JoinToken

        token = JoinToken(
            self.binding["run_id"],
            secrets.token_hex(16),
            ids.sha256(bytes(node_pubkey)),
            max(0, int(now_ms) - 60_000),
            int(now_ms) + int(ttl_ms),
            str(capacity_class),
        )
        return token.sign(self.control_seed)

    def release(self, participant_id: str) -> None:
        """Release active fleet slot on clean departure so churning nodes reuse capacity."""
        with self._lock:
            self._active.pop(str(participant_id), None)

    def revoke(
        self,
        participant_id: str,
        *,
        record_id: str | None = None,
        reason: str = "revoked",
        min_incarnation: int = 1,
    ) -> bytes:
        """Revoke a participant fail-closed via a validator-quorum-signed revocation record."""
        _ = record_id
        pid = str(participant_id)
        now_ms = int(self.clock())
        rev_raw = OA.build_revocation_record(
            run_object=self.ro,
            participant_id=pid,
            revoked_at_ms=now_ms,
            reason=str(reason),
            validator_seeds=self.validator_seeds,
            min_incarnation=int(min_incarnation),
        )
        with self._lock:
            self._revoked_pids.add(pid)
            self._active.pop(pid, None)
            if self.reader is not None:
                self.reader.put_revocation_record(rev_raw, pid)
        return rev_raw


class AdmissionHTTPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    """Lightweight trusted-host HTTP endpoint for dynamic learner admission."""

    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, server_address: tuple[str, int], authority: ValidatorAdmissionAuthority) -> None:
        self.authority = authority
        super().__init__(server_address, _AdmissionHandler)


class _AdmissionHandler(http.server.BaseHTTPRequestHandler):
    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return

    def _send_json(self, code: int, obj: Mapping[str, Any]) -> None:
        raw = json.dumps(obj, sort_keys=True).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self) -> None:  # noqa: N802
        if self.path == "/healthz":
            self._send_json(200, {"ok": True, **self.server.authority.stats()})  # type: ignore[attr-defined]
            return
        self._send_json(404, {"error": "not_found"})

    def do_POST(self) -> None:  # noqa: N802
        length = int(self.headers.get("Content-Length", "0") or "0")
        if length <= 0 or length > 65536:
            self._send_json(400, {"error": "invalid_content_length"})
            return
        try:
            req = json.loads(self.rfile.read(length).decode("utf-8"))
        except Exception:
            self._send_json(400, {"error": "invalid_json"})
            return
        auth: ValidatorAdmissionAuthority = self.server.authority  # type: ignore[attr-defined]
        if self.path == "/admit":
            try:
                pub = bytes.fromhex(str(req["node_pubkey_hex"]))
                cap = str(req["capacity_class"])
                inc_min = int(req.get("incarnation_min", 1))
                inc_max = int(req.get("incarnation_max", 1000))
                att = base64.b64decode(req["attestation_ref_b64"]) if req.get("attestation_ref_b64") else None
                grant = auth.admit(
                    node_pubkey=pub,
                    capacity_class=cap,
                    incarnation_min=inc_min,
                    incarnation_max=inc_max,
                    attestation_ref=att,
                )
                self._send_json(
                    200,
                    {
                        "ok": True,
                        "participant_id": grant.participant_id,
                        "record_id": grant.record_id,
                        "capacity_class": grant.capacity_class,
                        "record_b64": base64.b64encode(grant.record_bytes).decode("ascii"),
                        "join_token_b64": base64.b64encode(grant.join_token_bytes).decode("ascii"),
                        "expiry_unix_ms": grant.expiry_unix_ms,
                    },
                )
            except DynError as exc:
                self._send_json(403, {"ok": False, "status": exc.status.name, "error": str(exc)})
            except Exception as exc:
                self._send_json(400, {"ok": False, "error": str(exc)})
            return
        if self.path == "/release":
            auth.release(str(req.get("participant_id", "")))
            self._send_json(200, {"ok": True})
            return
        if self.path == "/revoke":
            auth.revoke(
                str(req.get("participant_id", "")),
                record_id=req.get("record_id"),
                reason=str(req.get("reason", "revoked")),
                min_incarnation=int(req.get("min_incarnation", 1)),
            )
            self._send_json(200, {"ok": True})
            return
        self._send_json(404, {"error": "not_found"})
