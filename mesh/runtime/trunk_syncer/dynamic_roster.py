"""Dynamic trunk roster driven by ``mesh.control.open_admission``.

Imports the single canonical validator-quorum admission and revocation format
owned by ``mesh/control/open_admission.py`` (no parallel record format, no
local directory or HTTP URL sources).

Fail-closed guarantees:
  * Every admission and revocation record is verified by
    ``mesh.control.open_admission.verify_admission_record`` and
    ``verify_revocation_record`` against the sealed ``RunObject``.
  * Control-store read errors are NEVER swallowed: while the store is
    unreachable, new admissions stop immediately, an alarm is raised, and once
    ``store_grace_s`` elapses without a healthy poll, the tracker fails closed
    and refuses offers from all dynamically-admitted members until store
    connectivity is confirmed again.
  * Revocations (including per-incarnation revocations) are enforced on EVERY
    offer at intake and drop already-admitted offers from open rounds BEFORE
    merge.
  * Silently departed learners are NOT re-added on the next tick; they remain
    excluded from the live expected set until they send a valid offer again or
    present a newer admission record.
  * Kill switch: ``MESH_TRUNK_DYNAMIC_ROSTER=0`` disables dynamic roster sync.
"""
from __future__ import annotations

import hashlib
import logging
import os
import threading
import time
from dataclasses import dataclass
from typing import Any, Callable, Mapping

from mesh.control import open_admission as OA, schema as S
from mesh.runtime.canonical_root import Member
from mesh.runtime.trunk_syncer.admission import ThroughputClass
from mesh.wire import ids
from mesh.wire.status import DynError

logger = logging.getLogger(__name__)

DEFAULT_MAX_TOKENS_PER_STEP = 16_384
DEFAULT_STORE_GRACE_S = 30.0


class DynamicRosterError(PermissionError):
    """Fail-closed verification or store-availability error for dynamic roster."""


def dynamic_roster_kill_switch_disabled(env: Mapping[str, str] | None = None) -> bool:
    env = os.environ if env is None else env
    raw = str(env.get("MESH_TRUNK_DYNAMIC_ROSTER", "") or "").strip().lower()
    return raw in ("0", "false", "no", "off")


def node_id_for_pubkey(pubkey: bytes) -> int:
    """Deterministic 31-bit trunk node_id matching ``trunk_auth.node_id_for_pubkey``."""
    pid = ids.participant_id(bytes(pubkey))
    digest = hashlib.blake2b(pid.encode("utf-8"), digest_size=4).digest()
    return int.from_bytes(digest, "big") & 0x7FFFFFFF


@dataclass(frozen=True)
class AdmittedLearner:
    node_id: int
    participant_id: str
    node_pubkey: bytes
    capacity_class: str
    incarnation_min: int
    incarnation_max: int
    admitted_at_ms: int
    expires_at_ms: int
    record_id: str
    max_tokens_per_step: int
    owner_eligible: bool = False
    attestation_digest: bytes = b"\x00" * 32


@dataclass(frozen=True)
class RevocationEntry:
    participant_id: str
    min_incarnation: int
    revoked_at_ms: int
    reason: str
    revoke_id: str


def _class_max_tokens_from_run_object(
    run_object: Mapping[str, Any],
    capacity_class: str,
    *,
    default_max_tokens: int = DEFAULT_MAX_TOKENS_PER_STEP,
) -> int:
    """Extract ``max_tokens_per_step`` from RunObject policy.

    Ownership is NEVER inferred from capacity class names; it comes solely from
    validator-signed ownership epochs (``the own lane``) or explicit static
    roster / OwnerAssignment configuration.
    """
    cap = run_object.get("capability_limits")
    if isinstance(cap, Mapping):
        for map_key in ("classes", "class_policies"):
            cmap = cap.get(map_key)
            if isinstance(cmap, Mapping) and capacity_class in cmap:
                entry = cmap[capacity_class]
                if isinstance(entry, Mapping):
                    mt = entry.get("max_tokens_per_step")
                    if mt is None:
                        mb = entry.get("microbatch_tokens")
                        acc = entry.get("accumulation", 1)
                        if mb is not None:
                            mt = int(mb) * max(1, int(acc))
                    if mt and int(mt) > 0:
                        return int(mt)
    oa = run_object.get("open_admission")
    if isinstance(oa, Mapping):
        ct = oa.get("class_templates")
        if isinstance(ct, Mapping) and capacity_class in ct and isinstance(ct[capacity_class], Mapping):
            mt = ct[capacity_class].get("max_tokens_per_step")
            if mt and int(mt) > 0:
                return int(mt)
    lth = run_object.get("legacy_trunk_home")
    if isinstance(lth, Mapping):
        mt = lth.get("max_tokens_per_step")
        if mt and int(mt) > 0:
            return int(mt)
    return int(default_max_tokens)


def _verify_signed_ownership_epoch_pids(
    store: Any,
    run_object: dict[str, Any],
    *,
    last_epoch: int = -1,
) -> tuple[int, frozenset[str]] | None:
    """Read and verify the latest validator-quorum-signed ownership epoch from etcd.

    Delegates exclusively to the ownership lane's canonical verifier
    (``mesh.control.ownership_epoch.read_verified_epoch_chain``). Per
    ``design ruling``, no lane-local fallback verifier exists here; until the
    ownership lane module is present, returns ``None``.
    """
    try:
        from mesh.control.ownership_epoch import read_verified_epoch_chain
    except ImportError:
        return None
    chain, _rev = read_verified_epoch_chain(store, run_object)
    if not chain:
        return None
    ep = chain[-1]
    ep_num = int(ep.epoch)
    if ep_num < int(last_epoch):
        return None
    pids = frozenset(str(b["writer_pid"]) for b in ep.blocks if b.get("state") == "ACTIVE")
    return ep_num, pids


class OpenAdmissionRosterSource:
    """Reads canonical ``open-admit/<pid>``, ``open-revoke/<pid>``, and optional
    validator-signed ownership epochs directly from the control store through
    ``mesh.control.open_admission``.

    Store failures are NEVER swallowed: any store exception propagates so the
    tracker fails closed and raises alarms.
    """

    def __init__(
        self,
        store: Any,
        run_object: dict[str, Any],
        *,
        partition: Any | None = None,
        reader: OA.OpenAdmissionStoreReader | None = None,
        hwm_path: Path | str | None = None,
        head_log_head_provider: Any = None,
    ) -> None:
        self.store = store
        self.run_object = run_object
        if reader is not None:
            self.reader = reader
        else:
            eff_head_prov = head_log_head_provider if head_log_head_provider is not None else OA.make_store_head_log_head_provider(store, run_object)
            self.reader = OA.OpenAdmissionStoreReader(
                store,
                run_object,
                partition=partition,
                hwm_path=hwm_path,
                head_log_head_provider=eff_head_prov,
            )
        self.partition = self.reader.partition
        self._seen_revs: dict[str, int] = {}

    def mark_seen(self, key: str, mod_rev: int) -> None:
        """Mark a control-store row revision applied (only AFTER successful apply)."""
        self._seen_revs[str(key)] = int(mod_rev)

    def fetch_updates_with_meta(
        self,
    ) -> tuple[list[tuple[str, str, int, bytes]], list[tuple[str, str, int, bytes]], set[str]]:
        """Return ``(admits, revokes, present_admit_pids)``.

        Each entry is ``(store_key, participant_id, mod_revision, raw_cbor)``.
        Rows are NOT marked seen here so records refused for transient limits
        (e.g. fleet cap) are retried on subsequent polls once capacity frees up,
        and deleted admission rows are detected via ``present_admit_pids``.
        """
        admit_prefix = self.partition.key(OA.PREFIX_ADMIT + "/")
        revoke_prefix = self.partition.key(OA.PREFIX_REVOKE + "/")
        # Verify tamper-evident open-admission log (persisted HWM + signed head anchor) on every poll (H3)
        _head_doc, _log_state = self.reader.verify_log_integrity()
        scan = self.store.range_prefix if hasattr(self.store, "range_prefix") else self.store.get_prefix
        admit_rows, _rev1 = scan(admit_prefix)
        revoke_rows, _rev2 = scan(revoke_prefix)
        admits: list[tuple[str, str, int, bytes]] = []
        revokes: list[tuple[str, str, int, bytes]] = []
        present_admit_pids: set[str] = set()
        present_keys: set[str] = set()
        for row in admit_rows:
            pid = row.key[len(admit_prefix):]
            if not ids.is_hex64(pid):
                continue
            present_admit_pids.add(pid)
            present_keys.add(row.key)
            mod_rev = int(getattr(row, "mod_revision", 0))
            if self._seen_revs.get(row.key) != mod_rev:
                admits.append((row.key, pid, mod_rev, bytes(row.value)))
        for row in revoke_rows:
            pid = row.key[len(revoke_prefix):]
            if not ids.is_hex64(pid):
                continue
            present_keys.add(row.key)
            mod_rev = int(getattr(row, "mod_revision", 0))
            if self._seen_revs.get(row.key) != mod_rev:
                revokes.append((row.key, pid, mod_rev, bytes(row.value)))
        # Forget seen_revs for rows deleted from the control store
        for stale_key in [k for k in self._seen_revs if k not in present_keys]:
            self._seen_revs.pop(stale_key, None)
        return admits, revokes, present_admit_pids

    def fetch_updates(self) -> tuple[list[tuple[str, bytes]], list[tuple[str, bytes]]]:
        """Backwards-compatible wrapper returning ``([(pid, raw), ...], [(pid, raw), ...])``."""
        admits, revokes, _present = self.fetch_updates_with_meta()
        return [(pid, raw) for _, pid, _, raw in admits], [(pid, raw) for _, pid, _, raw in revokes]

    def fetch_ownership_epoch_owners(self, *, last_epoch: int = -1) -> tuple[int, frozenset[str]] | None:
        """Return ``(epoch_num, active_writer_pids)`` from signed ownership epochs, or None."""
        return _verify_signed_ownership_epoch_pids(self.store, self.run_object, last_epoch=last_epoch)


class DynamicRosterTracker:
    """Thread-safe, fail-closed dynamic roster tracker backed by ``open_admission``.

    Zero pre-sealed participant identities: starts empty, verifies admission and
    revocation records exclusively via ``mesh.control.open_admission``, fails
    closed when the control store is unreachable past ``store_grace_s``, drops
    revoked learners' open-round offers before merge, and avoids re-adding
    silently departed learners until they offer again.
    """

    def __init__(
        self,
        run_object: dict[str, Any],
        *,
        source: OpenAdmissionRosterSource | None = None,
        poll_interval_s: float = 2.0,
        store_grace_s: float = DEFAULT_STORE_GRACE_S,
        clock: Callable[[], float] = time.monotonic,
        max_fleet_size: int = 16_384,
        default_learner_weight: float = 1.0,
        default_max_tokens_per_step: int = DEFAULT_MAX_TOKENS_PER_STEP,
        owner_node_ids: set[int] | frozenset[int] | tuple[int, ...] = (),
        require_store_confirmed: bool | None = None,
    ) -> None:
        if not OA.is_enabled(run_object):
            raise DynamicRosterError("open_admission is not enabled in RunObject")
        OA.validate_policy(run_object["open_admission"], run_object)
        self.run_object = run_object
        self.source = source
        self.poll_interval_s = max(0.0, float(poll_interval_s))
        self.store_grace_s = max(0.0, float(store_grace_s))
        self._clock = clock
        self.max_fleet_size = int(run_object.get("max_nodes") or max_fleet_size)
        self.default_learner_weight = float(default_learner_weight)
        _sealed_lth_mtps = (
            run_object.get("legacy_trunk_home", {}).get("max_tokens_per_step")
            if isinstance(run_object.get("legacy_trunk_home"), Mapping)
            else None
        )
        if (
            int(default_max_tokens_per_step) == DEFAULT_MAX_TOKENS_PER_STEP
            and isinstance(_sealed_lth_mtps, int)
            and not isinstance(_sealed_lth_mtps, bool)
            and _sealed_lth_mtps > 0
        ):
            self.default_max_tokens_per_step = int(_sealed_lth_mtps)
        else:
            self.default_max_tokens_per_step = int(default_max_tokens_per_step)
        self.owner_node_ids: set[int] = {int(n) for n in owner_node_ids}
        self._ownership_epoch_num: int = -1
        self._epoch_owner_pids: frozenset[str] = frozenset()
        self._require_store = (source is not None) if require_store_confirmed is None else bool(require_store_confirmed)
        self._lock = threading.RLock()
        self._admitted_by_node: dict[int, AdmittedLearner] = {}
        self._node_by_pid: dict[str, int] = {}
        self._revoked_min_inc: dict[str, int] = {}
        self._revoked_at_ms: dict[str, int] = {}
        self._pending_revoke_drops: dict[int, int] = {}  # node_id -> min_incarnation
        self._synced_records: dict[int, str] = {}        # node_id -> record_id pushed to syncer
        self._silently_evicted: set[int] = set()         # departed silently; do not re-add until they offer again
        self._last_poll_mono: float = -1e18
        self._last_healthy_poll_mono: float | None = None
        self._first_error_mono: float | None = None
        self.store_degraded: bool = False
        self.store_failed_closed: bool = False
        self.consecutive_store_errors: int = 0
        self.last_store_error: str = ""
        self._alarm_degraded_emitted: bool = False
        self._alarm_fail_closed_emitted: bool = False
        self.stats: dict[str, int] = {
            "admitted_total": 0,
            "revoked_total": 0,
            "expired_total": 0,
            "rejected_records": 0,
            "store_errors": 0,
        }

    @classmethod
    def from_open_admission(
        cls,
        run_object: dict[str, Any],
        store: Any,
        *,
        partition: Any | None = None,
        poll_interval_s: float = 2.0,
        store_grace_s: float = DEFAULT_STORE_GRACE_S,
        clock: Callable[[], float] = time.monotonic,
        default_learner_weight: float = 1.0,
        default_max_tokens_per_step: int = DEFAULT_MAX_TOKENS_PER_STEP,
        owner_node_ids: set[int] | frozenset[int] | tuple[int, ...] = (),
        reader: OA.OpenAdmissionStoreReader | None = None,
    ) -> "DynamicRosterTracker":
        source = OpenAdmissionRosterSource(store, run_object, partition=partition, reader=reader)
        return cls(
            run_object,
            source=source,
            poll_interval_s=poll_interval_s,
            store_grace_s=store_grace_s,
            clock=clock,
            default_learner_weight=default_learner_weight,
            default_max_tokens_per_step=default_max_tokens_per_step,
            owner_node_ids=owner_node_ids,
        )

    @property
    def epoch_owner_node_ids(self) -> frozenset[int]:
        """Node IDs currently authorized as owners by signed ownership epochs (or explicit owner_node_ids)."""
        with self._lock:
            out = set(self.owner_node_ids)
            for pid in self._epoch_owner_pids:
                nid = self._node_by_pid.get(pid)
                if nid is not None:
                    out.add(nid)
            return frozenset(out)

    def _is_revoked_locked(
        self,
        pid: str,
        incarnation: int | None = None,
        admitted_at_ms: int | None = None,
    ) -> bool:
        min_inc = self._revoked_min_inc.get(pid)
        if min_inc is None:
            return False
        if incarnation is not None:
            return int(incarnation) >= int(min_inc)
        if admitted_at_ms is not None and int(admitted_at_ms) > self._revoked_at_ms.get(pid, 0):
            return False
        return True

    def is_revoked(self, participant_id: str, *, incarnation: int | None = None) -> bool:
        with self._lock:
            return self._is_revoked_locked(str(participant_id), incarnation=incarnation)

    def _update_store_health_locked(self, now_mono: float) -> None:
        if not self.store_degraded:
            return
        anchor = self._last_healthy_poll_mono if self._last_healthy_poll_mono is not None else self._first_error_mono
        if anchor is None:
            self.store_failed_closed = True
        elif (now_mono - anchor) > self.store_grace_s:
            self.store_failed_closed = True

    def apply_admission_record(
        self,
        raw: bytes,
        *,
        participant_id: str | None = None,
        now_ms: int | None = None,
    ) -> AdmittedLearner:
        """Verify and register an ``open_admission`` record. Refuses while store is degraded."""
        with self._lock:
            if self.store_degraded or self.store_failed_closed:
                self.stats["rejected_records"] += 1
                raise DynamicRosterError("cannot admit new members while control store is unreachable/degraded")
        try:
            payload = OA.verify_admission_record(
                raw,
                run_object=self.run_object,
                participant_id=participant_id,
                now_ms=now_ms,
            )
        except DynError as exc:
            with self._lock:
                self.stats["rejected_records"] += 1
            raise DynamicRosterError(str(exc)) from exc
        pub = bytes(payload["node_pubkey"])
        pid = str(payload["participant_id"])
        nid = node_id_for_pubkey(pub)
        cclass = str(payload["capacity_class"])
        max_tok = _class_max_tokens_from_run_object(
            self.run_object, cclass, default_max_tokens=self.default_max_tokens_per_step,
        )
        # Ownership NEVER comes from capacity class name: only from signed ownership epochs.
        learner = AdmittedLearner(
            node_id=nid,
            participant_id=pid,
            node_pubkey=pub,
            capacity_class=cclass,
            incarnation_min=int(payload["incarnation_min"]),
            incarnation_max=int(payload["incarnation_max"]),
            admitted_at_ms=int(payload["admitted_at_ms"]),
            expires_at_ms=int(payload["expires_at_ms"]),
            record_id=str(payload["record_id"]),
            max_tokens_per_step=int(max_tok),
            owner_eligible=False,
            attestation_digest=bytes(payload.get("attestation_digest") or (b"\x00" * 32)),
        )
        with self._lock:
            rev_min = self._revoked_min_inc.get(pid)
            if rev_min is not None and learner.incarnation_min >= rev_min:
                if learner.admitted_at_ms <= self._revoked_at_ms.get(pid, 0):
                    self.stats["rejected_records"] += 1
                    raise DynamicRosterError(f"participant {pid[:12]} is revoked")
            existing = self._admitted_by_node.get(nid)
            if existing is None and len(self._admitted_by_node) >= self.max_fleet_size:
                self.stats["rejected_records"] += 1
                raise DynamicRosterError(f"fleet size cap {self.max_fleet_size} reached")
            if existing is not None and existing.node_pubkey != pub:
                self.stats["rejected_records"] += 1
                raise DynamicRosterError(f"node_id collision for {nid}")
            if existing is None or learner.admitted_at_ms >= existing.admitted_at_ms:
                self._admitted_by_node[nid] = learner
                self._node_by_pid[pid] = nid
                # A genuinely newer record_id allows a silently-evicted learner to re-sync.
                if existing is not None and learner.record_id != existing.record_id:
                    self._silently_evicted.discard(nid)
                self.stats["admitted_total"] += 1
        return learner

    def apply_revocation_record(
        self,
        raw: bytes,
        *,
        participant_id: str | None = None,
        fail_closed_pid: str | None = None,
    ) -> int | None:
        """Verify and apply an ``open_admission`` revocation record.

        If ``fail_closed_pid`` is provided (e.g. from a store key under
        ``open-revoke/<pid>``) and the bytes are corrupt, fail closed and revoke
        that participant from incarnation 1 (matching ``open_admission.py``).
        """
        try:
            payload = OA.verify_revocation_record(
                raw, run_object=self.run_object, participant_id=participant_id or fail_closed_pid,
            )
            pid = str(payload["participant_id"])
            min_inc = int(payload["min_incarnation"])
            rev_at_ms = int(payload["revoked_at_ms"])
        except DynError as exc:
            if fail_closed_pid and ids.is_hex64(fail_closed_pid):
                pid = str(fail_closed_pid)
                min_inc = 1
                rev_at_ms = int(time.time() * 1000)
                logger.error("corrupt revocation row for %s (fail-closed): %s", pid[:12], exc)
            else:
                with self._lock:
                    self.stats["rejected_records"] += 1
                raise DynamicRosterError(str(exc)) from exc
        with self._lock:
            prev_min = self._revoked_min_inc.get(pid)
            eff_min = min_inc if prev_min is None else min(prev_min, min_inc)
            self._revoked_min_inc[pid] = eff_min
            self._revoked_at_ms[pid] = max(self._revoked_at_ms.get(pid, 0), rev_at_ms)
            self.stats["revoked_total"] += 1
            nid = self._node_by_pid.get(pid)
            if nid is not None:
                prev_drop = self._pending_revoke_drops.get(nid)
                self._pending_revoke_drops[nid] = eff_min if prev_drop is None else min(prev_drop, eff_min)
                cur = self._admitted_by_node.get(nid)
                if cur is not None and eff_min <= cur.incarnation_min:
                    self._admitted_by_node.pop(nid, None)
            return nid

    def expire_stale(self, *, now_ms: int | None = None) -> list[int]:
        now = int(time.time_ns() // 1_000_000) if now_ms is None else int(now_ms)
        expired: list[int] = []
        with self._lock:
            for nid, learner in list(self._admitted_by_node.items()):
                if now >= learner.expires_at_ms:
                    self._admitted_by_node.pop(nid, None)
                    self._silently_evicted.discard(nid)
                    expired.append(nid)
                    self.stats["expired_total"] += 1
        return expired

    def check_offer_admission(
        self,
        node_id: int,
        incarnation: int,
        *,
        pubkey: bytes | None = None,
        now_ms: int | None = None,
    ) -> str | None:
        """Fail-closed per-offer admission check (called at intake and close).

        Returns ``None`` if admitted and confirmed, or a refusal reason string:
        ``admission_unconfirmed``, ``revoked``, ``unadmitted``,
        ``admission_expired``, ``incarnation_out_of_range``, ``pubkey_mismatch``.
        """
        now = int(time.time_ns() // 1_000_000) if now_ms is None else int(now_ms)
        now_mono = float(self._clock())
        with self._lock:
            self._update_store_health_locked(now_mono)
            if self.store_failed_closed:
                return "admission_unconfirmed"
            nid = int(node_id)
            inc = int(incarnation)
            learner = self._admitted_by_node.get(nid)
            # Check revocation even if learner was already removed from _admitted_by_node.
            pid = learner.participant_id if learner is not None else None
            if pid is None:
                for p_cand, n_cand in self._node_by_pid.items():
                    if n_cand == nid:
                        pid = p_cand
                        break
            if pid is not None and self._is_revoked_locked(pid, incarnation=inc):
                if learner is None or learner.admitted_at_ms <= self._revoked_at_ms.get(pid, 0):
                    return "revoked"
            if learner is None:
                return "admission_store_degraded" if self.store_degraded else "unadmitted"
            if now >= learner.expires_at_ms:
                self._admitted_by_node.pop(nid, None)
                self.stats["expired_total"] += 1
                return "admission_expired"
            if pubkey is not None and bytes(pubkey) != learner.node_pubkey:
                return "pubkey_mismatch"
            if not (learner.incarnation_min <= inc <= learner.incarnation_max):
                return "incarnation_out_of_range"
            return None

    def is_admitted(
        self,
        node_id: int,
        *,
        pubkey: bytes | None = None,
        incarnation: int | None = None,
        now_ms: int | None = None,
    ) -> AdmittedLearner | None:
        now = int(time.time_ns() // 1_000_000) if now_ms is None else int(now_ms)
        now_mono = float(self._clock())
        with self._lock:
            self._update_store_health_locked(now_mono)
            if self.store_failed_closed:
                return None
            nid = int(node_id)
            learner = self._admitted_by_node.get(nid)
            if learner is None:
                return None
            if now >= learner.expires_at_ms:
                self._admitted_by_node.pop(nid, None)
                self.stats["expired_total"] += 1
                return None
            if pubkey is not None and bytes(pubkey) != learner.node_pubkey:
                return None
            if incarnation is not None:
                inc = int(incarnation)
                if not (learner.incarnation_min <= inc <= learner.incarnation_max):
                    return None
                if self._is_revoked_locked(learner.participant_id, incarnation=inc):
                    if learner.admitted_at_ms <= self._revoked_at_ms.get(learner.participant_id, 0):
                        return None
            elif self._is_revoked_locked(learner.participant_id, admitted_at_ms=learner.admitted_at_ms):
                return None
            return learner

    def active_learners(self, *, now_ms: int | None = None) -> dict[int, AdmittedLearner]:
        self.expire_stale(now_ms=now_ms)
        with self._lock:
            return dict(self._admitted_by_node)

    def poll_source(self, *, now_ms: int | None = None, force: bool = True) -> dict[str, Any]:
        """Poll ``OpenAdmissionRosterSource``; updates store health fail-closed."""
        if self.source is None:
            return {"admitted": 0, "revoked": 0, "errors": 0, "store_ok": True}
        mono = float(self._clock())
        if not force and self.poll_interval_s > 0 and (mono - self._last_poll_mono) < self.poll_interval_s:
            with self._lock:
                self._update_store_health_locked(mono)
                return {
                    "admitted": 0, "revoked": 0, "errors": 0,
                    "store_ok": not self.store_degraded,
                    "store_degraded": self.store_degraded,
                    "store_failed_closed": self.store_failed_closed,
                }
        self._last_poll_mono = mono
        present_admit_pids: set[str] | None = None
        try:
            if hasattr(self.source, "fetch_updates_with_meta"):
                admits_meta, revokes_meta, present_admit_pids = self.source.fetch_updates_with_meta()
            else:
                raw_admits, raw_revokes = self.source.fetch_updates()
                admits_meta = [("", pid, 0, raw) for pid, raw in raw_admits]
                revokes_meta = [("", pid, 0, raw) for pid, raw in raw_revokes]
            epoch_info = None
            if hasattr(self.source, "fetch_ownership_epoch_owners"):
                try:
                    epoch_info = self.source.fetch_ownership_epoch_owners(last_epoch=self._ownership_epoch_num)
                except DynamicRosterError as exc:
                    logger.warning("dynamic roster rejected invalid ownership epoch: %s", exc)
        except Exception as exc:  # noqa: BLE001
            with self._lock:
                self.consecutive_store_errors += 1
                self.stats["store_errors"] += 1
                self.last_store_error = f"{type(exc).__name__}: {exc}"
                self.store_degraded = True
                if self._first_error_mono is None:
                    self._first_error_mono = mono
                self._update_store_health_locked(mono)
                logger.error(
                    "dynamic roster control-store poll failed (degraded=%s fail_closed=%s err=%s)",
                    self.store_degraded, self.store_failed_closed, self.last_store_error,
                )
                return {
                    "admitted": 0, "revoked": 0, "errors": 1,
                    "store_ok": False,
                    "store_degraded": self.store_degraded,
                    "store_failed_closed": self.store_failed_closed,
                }
        # Control store responded cleanly: clear degradation state BEFORE applying records.
        with self._lock:
            self._last_healthy_poll_mono = mono
            self._first_error_mono = None
            self.consecutive_store_errors = 0
            self.store_degraded = False
            self.store_failed_closed = False
            self.last_store_error = ""
            self._alarm_degraded_emitted = False
            self._alarm_fail_closed_emitted = False
            if epoch_info is not None:
                self._ownership_epoch_num, self._epoch_owner_pids = epoch_info
            # Detect admission rows deleted from the control store
            if present_admit_pids is not None:
                for pid, nid in list(self._node_by_pid.items()):
                    if pid not in present_admit_pids and nid in self._admitted_by_node:
                        self._admitted_by_node.pop(nid, None)
                        self._node_by_pid.pop(pid, None)
        n_adm = n_rev = n_err = 0
        # Apply revocations FIRST so a newly-revoked participant is never admitted in the same poll.
        for key, pid, mod_rev, raw in revokes_meta:
            try:
                self.apply_revocation_record(raw, fail_closed_pid=pid)
                if key and hasattr(self.source, "mark_seen"):
                    self.source.mark_seen(key, mod_rev)
                n_rev += 1
            except DynamicRosterError as exc:
                n_err += 1
                logger.warning("dynamic roster refused revocation record: %s", exc)
        for key, pid, mod_rev, raw in admits_meta:
            try:
                self.apply_admission_record(raw, participant_id=pid, now_ms=now_ms)
                if key and hasattr(self.source, "mark_seen"):
                    self.source.mark_seen(key, mod_rev)
                n_adm += 1
            except DynamicRosterError as exc:
                n_err += 1
                if key and "is revoked" in str(exc) and hasattr(self.source, "mark_seen"):
                    self.source.mark_seen(key, mod_rev)
                logger.warning("dynamic roster refused admission record: %s", exc)
        return {
            "admitted": n_adm, "revoked": n_rev, "errors": n_err,
            "store_ok": True, "store_degraded": False, "store_failed_closed": False,
        }

    def mark_silently_departed(self, node_id: int) -> None:
        """Record that ``node_id`` stopped offering without revocation.

        Unlike ``forget_synced``, this keeps the node's ``record_id`` marked
        synced so ``sync_to_syncer`` does NOT re-add the silent learner on the
        next tick. It re-enters ``syncer.roster`` ONLY when it submits a valid
        offer again (or presents a newer admission record).
        """
        with self._lock:
            self._silently_evicted.add(int(node_id))

    def mark_returned(self, node_id: int) -> None:
        with self._lock:
            self._silently_evicted.discard(int(node_id))

    def forget_synced(self, node_id: int) -> None:
        """Backwards-compatible alias: marks a silently evicted learner departed
        without causing an evict/re-add loop."""
        self.mark_silently_departed(node_id)

    def sync_to_syncer(self, syncer: Any, *, now_ms: int | None = None, poll: bool = True) -> dict[str, Any]:
        """Synchronize live validator-admitted learners, revocations, and store alarms into ``TrunkSyncer``."""
        if dynamic_roster_kill_switch_disabled():
            return {"added": 0, "evicted": 0, "revoked_dropped": 0, "active": len(getattr(syncer, "roster", {}))}
        if poll and self.source is not None:
            self.poll_source(now_ms=now_ms, force=False)
        else:
            with self._lock:
                self._update_store_health_locked(float(self._clock()))
        # Emit alarms on control-store unavailability / fail-closed transitions.
        with self._lock:
            emit_degraded = self.store_degraded and not self._alarm_degraded_emitted
            if emit_degraded:
                self._alarm_degraded_emitted = True
            emit_fail_closed = self.store_failed_closed and not self._alarm_fail_closed_emitted
            if emit_fail_closed:
                self._alarm_fail_closed_emitted = True
            err_msg = self.last_store_error
            pending_revokes = dict(self._pending_revoke_drops)
            self._pending_revoke_drops.clear()
        if emit_degraded and hasattr(syncer, "_alarm"):
            syncer._alarm(f"admission_store_unreachable: {err_msg}")
        if emit_fail_closed and hasattr(syncer, "_alarm"):
            syncer._alarm(f"admission_store_fail_closed: grace={self.store_grace_s:.1f}s exceeded ({err_msg})")

        revoked_dropped = 0
        for nid, min_inc in pending_revokes.items():
            if hasattr(syncer, "revoke_node"):
                res = syncer.revoke_node(nid, min_incarnation=min_inc)
                revoked_dropped += int(res.get("open_offers_dropped", 0))
            elif nid in syncer.roster:
                syncer.evict_node(nid)

        expired = self.expire_stale(now_ms=now_ms)
        added = 0
        evicted = 0
        with self._lock:
            active = dict(self._admitted_by_node)
            managed = set(self._synced_records) | set(expired)
            for nid in list(managed):
                if nid not in active:
                    self._synced_records.pop(nid, None)
                    self._silently_evicted.discard(nid)
                    if nid in syncer.roster:
                        syncer.evict_node(nid)
                        evicted += 1
            new_roster: dict[int, Member] = {}
            new_tp: dict[int, ThroughputClass] = {}
            epoch_owners = set(self.owner_node_ids)
            for pid in self._epoch_owner_pids:
                onid = self._node_by_pid.get(pid)
                if onid is not None:
                    epoch_owners.add(onid)
            has_epoch = self._ownership_epoch_num >= 0
            if not self.store_degraded and not self.store_failed_closed:
                for nid, learner in active.items():
                    if nid in self._silently_evicted:
                        continue
                    cur = syncer.roster.get(nid)
                    if has_epoch:
                        is_owner = nid in epoch_owners
                    elif nid in self.owner_node_ids:
                        is_owner = True
                    else:
                        is_owner = bool(cur.owner) if cur is not None else False
                    same_rec = self._synced_records.get(nid) == learner.record_id
                    same_role = cur is not None and bool(cur.owner) == is_owner
                    if same_rec and same_role:
                        continue
                    inc = max(int(cur.incarnation), learner.incarnation_min) if cur is not None else learner.incarnation_min
                    weight = float(cur.weight) if (cur is not None and is_owner) else float(self.default_learner_weight)
                    new_roster[nid] = Member(incarnation=inc, weight=weight, owner=is_owner)
                    new_tp[nid] = ThroughputClass(
                        max_tokens_per_step=int(learner.max_tokens_per_step),
                        nominal_tokens_per_step=None,
                        active_for_mass=True,
                    )
                    self._synced_records[nid] = learner.record_id
                    added += 1
        if new_roster:
            syncer.update_roster(new_roster, throughput=new_tp)
        elif evicted or revoked_dropped:
            syncer._refresh_w_full()
        return {
            "added": added,
            "evicted": evicted,
            "revoked_dropped": revoked_dropped,
            "active": len(syncer.roster),
            "store_degraded": self.store_degraded,
            "store_failed_closed": self.store_failed_closed,
        }


__all__ = [
    "DEFAULT_MAX_TOKENS_PER_STEP",
    "DEFAULT_STORE_GRACE_S",
    "DynamicRosterError",
    "AdmittedLearner",
    "RevocationEntry",
    "OpenAdmissionRosterSource",
    "DynamicRosterTracker",
    "dynamic_roster_kill_switch_disabled",
    "node_id_for_pubkey",
]
