"""Members/0 effects. CONTRACTS v1-rc2 A0, T-01..T-11, B3.5/B3.10.

Identity validation is injected: JoinAdmission and heartbeat verifier are package B
seams. All state predicates are derived from linearizable, CAS-pinned rows.
"""

from __future__ import annotations

import threading
import time
from collections import deque
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from contextvars import ContextVar
from hashlib import sha256
from typing import Protocol

from mesh.control import schema as S
from mesh.control import txn as T
from mesh.control.client import (
    AmbiguousCommit,
    Compacted,
    Put,
    StoreError,
    StoreUnavailable,
)
from mesh.wire import cbor, envelope, ids
from mesh.wire.status import DynError
from mesh.wire.status import DynStatus as D


_JOIN_DEADLINE = ContextVar('members_join_deadline', default=None)


def digest(value):
    return sha256(value if isinstance(value, bytes) else cbor.encode(value)).digest()


def join_semantics(request):
    # C-RC2-42.4: refreshed evidence remains signature-bound at ingress, but
    # cannot mint a second launch or change the retained launch outcome.
    return {k: v for k, v in request.items() if k != 'evidence'}


def record(name, spec, *, context=False, validator=None):
    fields = [S.F("v", S.UINT)]
    enums = {
        "participant-term": {"status": ("live", "revoked")},
        "participant": {"status": ("live", "retired")},
        "fence": {"reason": ("session-loss", "supersede", "retire", "death", "leave")},
        "supersession": {"stage": ("REVOKING", "RETIRING", "LOST", "COMPLETE")},
        "token-consumption": {"state": ("CONSUMED",)},
        "source-member": {"status": ("live", "fenced")},
        "composer-allocation": {"status": ("RESERVED", "RELEASED")},
        "capacity-reservation": {
            "state": ("RESERVED", "RELEASED"),
            "slot_kind": ("donor", "target"),
        },
        "terminal-slot": {"state": ("RELEASED",)},
        "heartbeat-receipt": {
            "result": ("OK",),
            "renewal_state": ("pending", "claimed"),
        },
        "auth-renewal": {"result": ("OK",), "renewal_state": ("pending", "claimed")},
        "join-outcome": {"result": ("OK", "PENDING")},
        "auth-cohort": {"state": ("LIVE", "RETIRED")},
        "source-copy": {
            "copy_kind": (
                "relay",
                "owner",
                "population",
                "counter",
                "capacity",
                "quota",
                "snapshot-source-index",
            )
        },
    }

    def validate(value):
        for key, choices in enums.get(name, {}).items():
            if value.get(key) not in choices:
                raise DynError(D.RECORD_REJECTED, f"{name}.{key}")
        for key in ("incarnation", "term", "participant_term"):
            if key in value and value[key] == 0:
                raise DynError(D.RECORD_REJECTED, f"{name}.{key}: nonzero required")
        if name == "source-member":
            fenced = value["status"] == "fenced"
            if fenced != ("fence_digest" in value and "revoke_id" in value) or (
                not fenced and ("fence_digest" in value or "revoke_id" in value)
            ):
                raise DynError(D.RECORD_REJECTED, "source fence fields")
        if name == "capacity-reservation" and (value["state"] == "RELEASED") != (
            "terminal_ack_digest" in value
        ):
            raise DynError(D.RECORD_REJECTED, "terminal ack conditional")
        if name == "supersession":
            if value["ack_count"] > value["destination_count"] or (
                value["stage"] == "COMPLETE"
                and value["ack_count"] != value["destination_count"]
            ):
                raise DynError(D.RECORD_REJECTED, "supersession acknowledgements")
            if "new_inc" in value and (
                value.get("next_inc") != value["new_inc"]
                or value["new_inc"] != value["old_inc"] + 1
                or (value["stage"] == "COMPLETE" and "credential_digest" not in value)
            ):
                raise DynError(D.RECORD_REJECTED, "supersession reservation")
        if validator:
            validator(value)

    if context:
        fields.extend(S.context_fields())
    for entry in spec.split():
        key, typ = entry.split(":")
        optional = key.endswith("?")
        key = key.rstrip("?")
        if typ.startswith("["):
            fields.append(S.F(key, S.ARRAY, not optional, elem=typ[1:-1]))
        else:
            fields.append(S.F(key, typ, not optional))
    return S.Schema(name, tuple(fields), max_size=65536, validator=validate)


PARTICIPANT_RECORD = record(
    "participant",
    "participant_id:tstr node_pubkey:bstr incarnation:uint term:uint status:tstr launch_generation:uint launch_nonce_digest:digest token_id:tstr capacity_class:tstr package_digest:digest composer_base:uint composer_count:uint owner_eligibility:bool pending_revoke_id?:tstr admitted_unix_ms:unix_ms",
    validator=lambda r: validate_part(r),
)
SESSION_RECORD = record(
    "session",
    "participant_id:tstr incarnation:uint lease_id:tstr heartbeat_seq:uint rank_progress:[uint] rank_baseline:[uint] rank_progress_at:[unix_ms] training_entitled:bool progress_vector_digest:digest progress_observed_at:unix_ms fresh_until:unix_ms liveness_owner:peer_id liveness_owner_term:uint",
    validator=lambda r: validate_session(r),
)
PARTICIPANT_TERM = record(
    "participant-term",
    "participant_id:tstr incarnation:uint participant_term:uint term:uint status:tstr source_generation:uint source_revision:uint source_digest:digest role:tstr effect_scope:tstr",
)
AUTH_KEY = record(
    "auth",
    "participant_id:tstr incarnation:uint participant_term:uint lease_id:tstr source_rev:uint",
    validator=lambda r: positive_lease(r),
)
FENCE_RECORD = record(
    "fence",
    "participant_id:tstr incarnation:uint participant_term:uint reason:tstr revoke_id:hex32 fenced_unix_ms:unix_ms destination_set_cid:cid destination_count:uint route_generation:uint source_generation:uint source_revision:uint final_heartbeat_seq:uint term:uint",
)
SUPERSESSION_RECORD = record(
    "supersession",
    "revoke_id:hex32 participant_id:tstr old_inc:uint new_inc?:uint launch_generation:uint launch_nonce_digest:digest request_hash:digest stage:tstr destination_set_cid:cid destination_count:uint ack_count:uint ack_set_digest:digest ack_cid?:cid next_inc?:uint credential_digest?:digest source_revision:uint term:uint",
)
PROJECTION_ACK = record(
    "projection-ack",
    "revoke_id:hex32 destination:tstr fence_digest:digest auth_deleted:bool floor_generation:uint source_revision:uint decision_digest:digest affected_keys:[tstr] outstanding?:uint abandon_receipt_digest?:digest abandon_complete?:bool destination_revision?:uint",
    context=True,
)
TOKEN_CONSUMPTION = record(
    "token-consumption",
    "token_id:tstr issuer_kid:kid participant_id:tstr incarnation:uint consumed_unix_ms:unix_ms join_reply_cid:cid state:tstr",
)
DESCRIPTOR_FLOOR = record(
    "descriptor-floor",
    "floor_seq:uint protocol_version_min:uint protocol_version_max:uint package_set_digest:digest source_revision:uint term:uint",
)
JOIN_OUTCOME = record(
    "join-outcome",
    "participant_id:tstr launch_generation:uint launch_nonce_digest:digest result:tstr join_reply_cid:cid",
)
HEARTBEAT = record(
    "heartbeat",
    "participant_id:tstr incarnation:uint sequence:uint time_unix_ms:unix_ms rank_progress:[uint]",
    context=True,
)
HEARTBEAT_RECEIPT = record(
    "heartbeat-receipt",
    "participant_id:tstr incarnation:uint heartbeat_seq:uint payload_hash:digest result:tstr session_lease_id:tstr fresh_until:unix_ms decision_digest:digest renewal_state:tstr",
    context=True,
)
SOURCE_MEMBER = record(
    "source-member",
    "term:uint participant_id:tstr incarnation:uint participant_term:uint status:tstr source_generation:uint source_revision:uint source_digest:digest session_digest:digest heartbeat_seq:uint fresh_until:unix_ms fence_digest?:digest revoke_id?:hex32 role:tstr effect_scope:tstr",
)
PROJECTION_CURSOR = record(
    "projection-cursor",
    "term:uint source_partition:tstr source_lineage:hex32 source_generation:uint source_revision:uint source_digest:digest floor_generation:uint heartbeat_seq:uint fresh_until:unix_ms dependencies:cid lease_generation:uint",
)
AUTH_RENEWAL = record(
    "auth-renewal",
    "participant_id:tstr incarnation:uint participant_term:uint lease_id:tstr heartbeat_seq:uint source_generation:uint fresh_until:unix_ms payload_hash:digest result:tstr decision_digest:digest renewal_state:tstr",
    context=True,
)
OWNER_ELIGIBILITY = record(
    "owner-eligibility",
    "term:uint participant_id:tstr incarnation:uint participant_term:uint owner_eligibility:bool capacity_class:tstr capability_policy_digest:digest source_generation:uint source_digest:digest",
)
COMPOSER_COUNTER = record("composer-counter", "term:uint next_id:uint")
COMPOSER_ALLOCATION = record(
    "composer-allocation",
    "participant_id:tstr incarnation:uint composer_base:uint composer_count:uint allocation_seq:uint status:tstr request_digest:digest",
)
CAPACITY_COUNTER = record(
    "capacity-counter",
    "term:uint participant_id:tstr active_donor_count:uint active_target_count:uint byte_limit:uint block_limit:uint",
)
CAPACITY_RESERVATION = record(
    "capacity-reservation",
    "term:uint participant_id:tstr incarnation:uint reservation_id:tstr workflow_id:tstr destination_partition:tstr block:uint slot_kind:tstr state:tstr capacity_proof:digest terminal_ack_digest?:digest",
)
JOIN_ARTIFACT = record("join-artifact", "join_reply:bstr join_cert:bstr")
PENDING_JOIN = record(
    "pending-join",
    "revoke_id:hex32 request:bstr token_id:tstr issuer_kid:kid capacity_class:tstr expires_unix_ms:unix_ms",
)
TERMINAL_SLOT = record(
    "terminal-slot",
    "term:uint participant_id:tstr incarnation:uint reservation_id:tstr workflow_id:tstr attempt_id:tstr decision_digest:digest state:tstr",
)


def _learner_composer_floor(policy_or_ro) -> int:
    """First composer id available to member/learner allocations, strictly disjoint
    from the trusted owner slot range ``[0, slots)`` fixed by the sealed run object.

    When trusted owner hosting is not sealed (defaults), returns ``1`` (identical
    to base commit 589306942c5679429feef6ed209d2afa6b27a06a).
    """
    from mesh.runtime import expert_owner_hosts as _OH

    return max(1, int(_OH.reserved_owner_slot_end(policy_or_ro)))


def genesis_rows(plan) -> list[tuple[str, bytes]]:
    """T-57.0 owner-supplied members/0 bootstrap, installed create-only by A1."""
    ro = plan.run_object
    # [DECISION] Genesis descriptor source_revision is the initial logical policy revision (1).
    return [
        ("composer/next", COMPOSER_COUNTER.encode(dict(v=1, term=1, next_id=_learner_composer_floor(ro)))),
        (
            "descriptor-floor",
            DESCRIPTOR_FLOOR.encode(
                dict(
                    v=1,
                    floor_seq=1,
                    term=1,
                    source_revision=1,
                    protocol_version_min=ro["protocol_version_min"],
                    protocol_version_max=ro["protocol_version_max"],
                    package_set_digest=digest(ro["packages"]),
                )
            ),
        ),
    ]


def require(ok, status=D.REFUSED_STATE, detail=""):
    if not ok:
        raise T.Refuse(status, detail)


def build_members_run_status(policy, *, run_status, source_revision, supported_versions=(1,)) -> bytes | None:
    """Build the verbatim C-RC2-54 members/0 PolicyCopy for J's T-47.

    The caller compares the current policy, E(planner) and RunState revision
    in its transaction. This builder only supplies validated row contents.
    """
    versions = S.supported_versions(supported_versions)
    schema = S.POLICY_COPIES if 2 in versions else S.POLICY_COPY
    schema.validate(policy)
    require(policy['v'] in versions, D.REFUSED_POLICY)
    require(run_status in S.RUN_STATUSES, D.RECORD_REJECTED)
    if policy["run_status"] == run_status:
        return None
    return schema.encode(
        dict(
            policy,
            run_status=run_status,
            policy_seq=successor(policy["policy_seq"]),
            term=successor(policy["term"]),
            source_revision=source_revision,
        )
    )


def positive_lease(r):
    if not r["lease_id"].isdigit() or int(r["lease_id"]) <= 0:
        raise DynError(D.RECORD_REJECTED, "nonzero decimal lease required")


def validate_part(r):
    if (
        len(r["node_pubkey"]) != 32
        or r["status"] not in ("live", "retired")
        or r["incarnation"] == 0
    ):
        raise DynError(D.RECORD_REJECTED, "invalid participant")
    if ids.participant_id(r["node_pubkey"]) != r["participant_id"]:
        raise DynError(D.RECORD_REJECTED, "participant key mismatch")


def validate_session(r):
    positive_lease(r)
    n = len(r["rank_progress"])
    if (
        not n
        or len(r["rank_baseline"]) != n
        or len(r["rank_progress_at"]) != n
        or digest(r["rank_progress"]) != r["progress_vector_digest"]
    ):
        raise DynError(D.RECORD_REJECTED, "invalid rank vector")


def successor(n):
    require(n < (1 << 64) - 1, D.REFUSED_LIMIT, "counter overflow")
    return n + 1


def heartbeat_ops(n, *, claim=False, initial=False, actual=False):
    if not 1 <= n <= 9:
        raise ValueError("heartbeat batch must contain 1..9 subjects")
    return (8 if actual else 7) + (9 if claim or initial else 10) * n


class JoinAdmission(Protocol):
    request: dict
    token_id: str
    issuer_kid: str
    capacity_class: str
    expires_unix_ms: int


@dataclass(frozen=True)
class Admission:
    """Structural test/adapter implementation of package B's JoinAdmission."""

    request: dict
    token_id: str
    issuer_kid: str
    capacity_class: str
    expires_unix_ms: int


@dataclass(frozen=True)
class JoinAllocation:
    participant_id: str
    incarnation: int
    launch_generation: int
    composer_base: int
    composer_count: int
    term: int
    head_cid: bytes


class Members:
    def __init__(
        self,
        store,
        partition,
        *,
        binding,
        leader,
        timing,
        clock=None,
        replay_window=256,
        destinations=("ownership/0", "grants/0", "placement/0", "services/0"),
        route_generation=1,
        heartbeat_verifier: Callable[[dict], dict] | None = None,
        blob_sink: Callable[[bytes, bytes], None] | None = None,
        admission_settings=None,
        admission_queue=None,
        admission_record_reader=None,
        admission_completion_verifier=None,
        admission_plan=None,
        admission_reader=None,
    ):
        if partition.domain != "members" or partition.partition != "0":
            raise ValueError("members/0 required")
        self.store, self.p, self.binding, self.leader = (
            store,
            partition,
            binding,
            leader,
        )
        if leader.suffix != S.svc_key("members", partition):
            raise ValueError("members election required")
        self.timing, self.clock = timing, clock or (lambda: int(time.time() * 1000))
        self.replay_window, self.destinations, self.route_generation = (
            replay_window,
            tuple(sorted(destinations)),
            route_generation,
        )
        self.heartbeat_verifier = heartbeat_verifier
        self.blob_sink = blob_sink
        self.admission_settings, self.admission_queue = admission_settings, admission_queue
        self.admission_record_reader = admission_record_reader
        self.admission_completion_verifier = admission_completion_verifier
        self.admission_reader = admission_reader
        self.admission_selection = None
        if admission_plan is not None:
            from mesh.control.liveness import RenewalSelection
            self.admission_selection = RenewalSelection(admission_plan)
            require(S.binding_of(self.admission_selection.ro) == S.binding_of(binding)
                    and self.admission_selection.ro['timing'] == timing, D.REFUSED_BINDING)
        self.last_op_count = 0
        self._counters_lock = threading.Lock()
        self.counters = {
            "txn": 0,
            "txn_heartbeat": 0,
            "txn_claim": 0,
            "txn_effect": 0,
            "keepalive_session": 0,
            "keepalive_auth": 0,
        }
        self._claims = {}
        self._renewal_lock = threading.Lock()
        self._renewal_workers = threading.BoundedSemaphore(32)
        self._keepalive_lock = threading.Lock()
        self._keepalive_starts = deque()
        # [DECISION] T-01's single composer counter orders allocations globally.
        # Serialize local contenders before reading it; etcd CAS still arbitrates
        # other processes and every authority/receipt compare remains in place.
        self._composer_lock = threading.RLock()

    def participant(self, pid):
        row, _ = self.store.get(self.p.key(S.rest("part", pid)))
        return None if row is None else PARTICIPANT_RECORD.decode(row.value)

    def session(self, pid):
        row, _ = self.store.get(self.p.key(S.rest("sess", pid)))
        return None if row is None else SESSION_RECORD.decode(row.value)

    def _decode_policy(self, row):
        return (
            S.POLICY_COPIES if self.admission_settings is not None else S.POLICY_COPY
        ).decode(row.value)

    def base(self, reads):
        policy = reads.get("policy")
        require(policy is not None, D.REFUSED_POLICY)
        value = self._decode_policy(policy)
        if value['v'] == 2:
            selection = self.admission_selection
            require(selection is not None, D.REFUSED_POLICY, 'authenticated v2 admission plan required')
            selection.policy(policy)
            gen = reads.decoded('genesis', S.GENESIS_INSTALL)
            route = reads.decoded('route', S.ROUTE_RECORD)
            require(gen is not None and route is not None and gen['state'] == 'COMPLETE'
                and S.binding_of(gen) == S.binding_of(self.binding)
                and gen['run_object_cid'] == route['run_object_cid'] == ids.cid(selection.env)
                and gen['route_generation'] == route['route_generation'] == selection.ro['route_generation'],
                D.REFUSED_BINDING, 'current genesis/route differs from signed admission plan')
            sealed = next((r for r in selection.routes
                if (r['domain'], r['partition']) == (self.p.domain, self.p.partition)), None)
            require(sealed is not None and all(route[k] == sealed[k] for k in
                ('v', 'domain', 'partition', 'route_generation', 'ranges', 'complete_cover_digest')),
                D.REFUSED_BINDING, 'current admission route differs from sealed cover')
        require(
            value["valid_from_tokens"] == 0,
            D.REFUSED_POLICY,
            "nonzero allocation boundary needs a clock projection",
        )
        tx = T.Txn(self.p).leader(self.leader, service="members").lineage(
            self.binding
        ).policy(policy, supported_versions=(1, 2) if self.admission_settings is not None else (1,))
        if value['v'] == 2:
            tx.row('genesis', reads.get('genesis')).enabled(reads.get('route'))
        return tx, value

    def revocation_key(self, node_pubkey):
        from mesh.identity.admission_policy import revocation_suffix
        return revocation_suffix(S.binding_of(self.binding), node_pubkey)

    def read_admission_revocation(self, binding, node_pubkey):
        require(S.binding_of(binding) == S.binding_of(self.binding), D.REFUSED_BINDING)
        row, _ = self.store.get(self.p.key(self.revocation_key(node_pubkey)))
        return None if row is None else row.value

    def _admission_guard(self, tx, r, node_pubkey):
        # This guard is independent of the CURRENT policy: rollback to token-v1
        # cannot restore an ejected key. It also precedes retained Join replies.
        key = self.revocation_key(node_pubkey)
        require(self.p.key(key) in r.rows, D.RETRY_UNAVAILABLE, 'ledger not read')
        require(r.get(key) is None, D.REVOKED)
        if tx is not None:
            tx.absent(key)

    def _needs_open_admission_keys(self) -> bool:
        """True unless the immutable sealed RunObject is known not to enable open admission."""
        sel = getattr(self, "admission_selection", None)
        if sel is not None:
            from mesh.control import open_admission as OA
            return OA.is_enabled(sel.ro)
        return True

    def _get_oa_reader(self, store, policy):
        """Return a cached incremental OpenAdmissionStoreReader (O(delta) log verification)."""
        from mesh.control import open_admission as OA
        hwm_path = getattr(self, "open_admission_hwm_path", None)
        head_provider = getattr(self, "head_log_head_provider", None)
        cache_key = (id(store), str(policy.get("run_id", "")), str(hwm_path) if hwm_path is not None else None, id(head_provider))
        cached = getattr(self, "_oa_reader_cache", None)
        if cached is not None and cached[0] == cache_key:
            return cached[1]
        reader = OA.OpenAdmissionStoreReader(
            store,
            policy,
            partition=self.p,
            hwm_path=hwm_path,
            head_log_head_provider=head_provider,
        )
        self._oa_reader_cache = (cache_key, reader)
        return reader

    def _verify_open_admission(self, tx, r, policy, *, node_pubkey, capacity_class, incarnation, now_ms):
        from mesh.control import open_admission as OA
        if not OA.is_enabled(policy):
            return
        pid = ids.participant_id(node_pubkey)
        ak = OA.admit_key(pid)
        rk = OA.revoked_participant_key(pid)
        rev_row = r.get(rk)
        OA.check_revocation_row(rev_row, run_object=policy, participant_id=pid, incarnation=incarnation)
        store = getattr(self, "store", None)
        lh_doc = None
        log_state = None
        if store is not None:
            oa_reader = self._get_oa_reader(store, policy)
            lh_doc, log_state = oa_reader.verify_log_integrity()
            if log_state is not None:
                st = log_state.get(pid)
                if st is not None and bytes(st.get("revoke_digest") or OA.ZERO_DIGEST) != OA.ZERO_DIGEST:
                    if rev_row is None or ids.sha256(rev_row.value) != bytes(st["revoke_digest"]):
                        raise DynError(D.REVOKED, "revocation row tampered/deleted against signed log")
                    if int(incarnation) >= int(st.get("revoke_min_incarnation", 1)):
                        raise DynError(D.REVOKED, "participant revoked in signed log")
        admit_row = r.get(ak)
        require(admit_row is not None, D.REFUSED_AUTH, 'validator-signed admission record absent')
        if log_state is not None and lh_doc is not None:
            st = log_state.get(pid)
            exp_dig = OA.ZERO_DIGEST if st is None else bytes(st.get("admit_digest") or OA.ZERO_DIGEST)
            if exp_dig == OA.ZERO_DIGEST or ids.sha256(admit_row.value) != exp_dig:
                raise DynError(D.REFUSED_DIGEST, "admission record rollback/tamper against signed log")
        OA.verify_admission_record(
            admit_row.value,
            run_object=policy,
            participant_id=pid,
            node_pubkey=node_pubkey,
            incarnation=incarnation,
            capacity_class=capacity_class,
            now_ms=now_ms,
        )
        if tx is not None:
            # Pin this participant's own admission and revocation rows atomically.
            # Do NOT pin hot global KEY_LOG_HEAD in DynJoin CAS compares: concurrent
            # admissions for other participants advance KEY_LOG_HEAD and would cause
            # needless CAS retries, while rk already fences concurrent revocation of pid.
            tx.row(ak, admit_row).row(rk, rev_row)

    def _enforce_open_admission_join_limits(self, tx, r, policy, *, pid: str, capacity_class: str):
        """Enforce sealed max_nodes and class_limits inside the join transaction.

        Uses O(1) signed log-head active counts as an exact upper bound on live members
        (every live member in part/ must hold an active non-revoked admission in the log),
        falling back to an exact live part/ scan only when active_total/active_class reaches
        the sealed limit (so departed/lapsed slots are reclaimed accurately) or when no log
        head is present.
        """
        from mesh.control import open_admission as OA
        if not OA.is_enabled(policy):
            return
        store = getattr(self, "store", None)
        if store is None:
            return
        max_nodes = OA.effective_max_nodes(policy)
        oa_cfg = policy.get("open_admission") or {}
        class_limits = oa_cfg.get("class_limits")
        oa_reader = self._get_oa_reader(store, policy)
        lh_doc, log_state = oa_reader.verify_log_integrity()
        if lh_doc is not None and log_state is not None:
            # Every live member in part/ MUST hold a non-revoked admission in the signed log,
            # so the count of other non-revoked admitted participants in the verified log is a
            # sound upper bound on both live_total and any per-class live_cls.
            non_revoked_other = sum(
                1
                for other_pid, st in log_state.items()
                if other_pid != pid
                and bytes(st.get("admit_digest") or OA.ZERO_DIGEST) != OA.ZERO_DIGEST
                and bytes(st.get("revoke_digest") or OA.ZERO_DIGEST) == OA.ZERO_DIGEST
            )
            total_under_cap = non_revoked_other < max_nodes
            cls_under_cap = True
            if isinstance(class_limits, dict):
                cls_cap = int(class_limits.get(capacity_class, 0))
                cls_under_cap = non_revoked_other < cls_cap
            if total_under_cap and cls_under_cap:
                return
        revoked_in_log: dict[str, int] = {}
        if log_state is not None:
            for rpid, st in log_state.items():
                if bytes(st.get("revoke_digest") or OA.ZERO_DIGEST) != OA.ZERO_DIGEST:
                    revoked_in_log[rpid] = int(st.get("revoke_min_incarnation", 1))
        rows, _ = OA.store_prefix(store, self.p.key("part/"), revision=r.revision)
        live_total = 0
        live_cls = 0
        for row in rows:
            try:
                pdoc = PARTICIPANT_RECORD.decode(row.value)
            except Exception:
                continue
            if pdoc.get("status") != "live":
                continue
            p_pid = str(pdoc["participant_id"])
            if p_pid == pid:
                continue
            p_inc = int(pdoc.get("incarnation", 1))
            if log_state is not None:
                rev_min = revoked_in_log.get(p_pid)
                if rev_min is not None and p_inc >= rev_min:
                    continue
            elif oa_reader.is_revoked(p_pid, p_inc, revision=r.revision):
                continue
            live_total += 1
            if str(pdoc.get("capacity_class", "")) == capacity_class:
                live_cls += 1
        require(
            live_total < max_nodes,
            D.REFUSED_CAPACITY,
            f"fleet max_nodes reached in join txn ({live_total}/{max_nodes})",
        )
        if isinstance(class_limits, dict):
            cls_cap = int(class_limits.get(capacity_class, 0))
            require(
                live_cls < cls_cap,
                D.REFUSED_CAPACITY,
                f"class limit reached for {capacity_class!r} in join txn ({live_cls}/{cls_cap})",
            )

    def effect(self, q, payload, keys, builder, *, pid, initial_reads=None):
        keys = ['genesis', *keys]
        scope = "member." + pid
        index = S.rest("replay", "index", scope)
        ph = digest(payload)

        def build(r):
            self._admission_deadline()
            tx, policy = self.base(r)
            builder(tx, r, policy)
            slots = 1 + sum(
                1 for s in tx.written if s.startswith("part/") and r.get(s) is None
            )
            tx.charge_replay(
                scope,
                r.get(index),
                slots=slots,
                live_window=self.replay_window,
                source_lineage=self.binding["lineage_id"],
            )
            tx.receipt(q, ph, "OK", self.binding)
            # Independent CPU retirement/source and original members guards
            # can compare the same row/lease. Pack their exact conjunction
            # once before the ORIGINAL operation/byte cap and store dispatch;
            # every distinct predicate, validation and write remains intact.
            tx.compares = list(dict.fromkeys(tx.compares))
            self.last_op_count = tx.op_count
            with self._counters_lock:
                self.counters["txn"] += 1
                self.counters["txn_effect"] += 1
            self._admission_deadline()
            return tx

        if initial_reads is not None:
            # The Join preflight already resolved live/archive receipts at this cut.
            # Reuse it for the first attempt, then let A1 handle failed compares
            # and ambiguous submissions under its unchanged receipt protocol.
            try:
                tx = T.apply_enablement(build(initial_reads), initial_reads)
                tx.check_budget()
                result = self.store.txn(tx.compares, tx.success)
            except T.Refuse as exc:
                return T.Outcome(exc.status, initial_reads.revision, detail=exc.detail)
            except DynError as exc:
                return T.Outcome(exc.status, initial_reads.revision, detail=str(exc))
            except StoreUnavailable as exc:
                return T.Outcome(D.RETRY_UNAVAILABLE, detail=str(exc))
            except StoreError as exc:
                status = {3: D.REFUSED_LIMIT, 5: D.REFUSED_STATE}.get(
                    exc.code, D.RETRY_UNAVAILABLE
                )
                return T.Outcome(status, detail=str(exc))
            except AmbiguousCommit as exc:
                return T.resolve_unknown(self.store, self.p, q, ph, detail=str(exc))
            if result.succeeded:
                op_key = self.p.key(S.rest("op", q))
                rec = next(
                    S.OPERATION_RECEIPT.decode(o.value)
                    for o in tx.success
                    if isinstance(o, Put) and o.key == op_key
                )
                return T.Outcome(D.OK, result.revision, rec["result"], rec)

        # A0-16: after a failed fast submission, the fallback's first coherent
        # read must include EVERY guard, including election/lineage/artifact keys.
        diagnosis_keys = tx.guarded if initial_reads is not None else []
        return T.commit(
            self.store,
            self.p,
            q=q,
            phash=ph,
            read_suffixes=["policy", index, *keys, *diagnosis_keys],
            build=build,
        )

    def _session_ttl(self):
        # [DECISION] Reserve bounded queue/commit time plus 5s transport/clock
        # granularity inside the seal. KeepAlive always restores this ORIGINAL TTL.
        return (
            self.timing["session_ttl"]
            - self.timing["T_hb_max"]
            - self.timing["max_skew"]
            - 5000
        ) // 1000

    def _grant_session(self):
        requested = self._session_ttl()
        require(requested > 0, D.REFUSED_DEADLINE)
        lid, actual = self.store.lease_grant(requested)
        if actual <= 0 or actual > requested:
            self.store.lease_revoke(lid)
            raise T.Refuse(D.REFUSED_DEADLINE, "granted session TTL exceeds reserve")
        return lid, actual

    def _granted_ttl(self, lid):
        # A1 lease_ttl exposes remaining TTL only. Use its existing verified
        # transport to read etcd's original grant, including after leader restart.
        result = self.store._post(
            "/v3/lease/timetolive", {"ID": str(lid)}, mutating=False
        )
        require(int(result.get("ID", 0)) == lid, D.REFUSED_DEADLINE)
        ttl = int(result.get("grantedTTL", 0))
        require(int(result.get("TTL", -1)) > 0 and ttl > 0, D.REFUSED_DEADLINE)
        return ttl

    def _session(self, pid, inc, lease, n, relay, now):
        return dict(
            v=1,
            participant_id=pid,
            incarnation=inc,
            lease_id=str(lease),
            heartbeat_seq=0,
            rank_progress=[0] * n,
            rank_baseline=[0] * n,
            rank_progress_at=[now] * n,
            training_entitled=False,
            progress_vector_digest=digest([0] * n),
            progress_observed_at=now,
            fresh_until=now + self.timing["session_ttl"],
            liveness_owner=relay,
            liveness_owner_term=1,
        )

    def _put_initial_session(self, tx, reads, session):
        """Versioned membership may bind its initial renewal owner here."""
        tx.put(S.rest('sess',session['participant_id']),SESSION_RECORD.encode(session),
            lease=int(session['lease_id']))

    def _verified_initial_owner_evidence(self, policy, pid, inc, node_pubkey, package_digest, capacity_class):
        """Return (match, ev_raw, owner_eligible) for a pre-verified native qualification entry."""
        qual = getattr(self, 'native_qualification', None)
        if not qual or policy.get('v') != 2 or policy.get('execution_profile') != 'production':
            return None
        manifest, blobs = qual
        match = next(
            (s for s in manifest.get('subjects', ()) if (s['participant_id'], s['incarnation']) == (pid, inc)),
            None,
        )
        if match is None or match['capacity_class'] != capacity_class:
            return None
        ev_entry = blobs.get(match['evidence_cid'])
        if ev_entry is None:
            return None
        _rec, ev_raw = ev_entry
        ev_body = S.OWNER_CAPABILITY_EVIDENCE.decode(envelope.open_envelope(ev_raw)['body'])
        if (ev_body['participant_id'], ev_body['incarnation'], ev_body['node_pubkey'],
                ev_body['package_digest'], ev_body['capacity_class']) != (
                pid, inc, node_pubkey, package_digest, capacity_class):
            return None
        init_owners = {
            (o['participant_id'], o['incarnation'])
            for o in (policy.get('native_initialization') or {}).get('owners', ())
        }
        init_owner_pids = {p for p, _ in init_owners}
        legacy_rejoin = (
            (policy.get('trunk_authority') == S.TRUNK_AUTHORITY_LEGACY_HOME or 'canon_corpus' in policy)
            and inc > 1
            and pid in init_owner_pids
        )
        initial_owner_eligible = (
            bool(ev_body.get('owner_eligible'))
            and ((pid, inc) in init_owners or legacy_rejoin)
        )
        return match, ev_raw, initial_owner_eligible

    def _put_initial_owner_evidence(self, tx, reads, policy, part, pterm, session):
        """Bind pre-verified signed native qualification to this live Join/rejoin CAS."""
        verified = self._verified_initial_owner_evidence(
            policy,
            part['participant_id'],
            part['incarnation'],
            part['node_pubkey'],
            part['package_digest'],
            part['capacity_class'],
        )
        if verified is None:
            return
        match, ev_raw, _owner_eligible = verified
        pid, inc = part['participant_id'], part['incarnation']
        part_raw = PARTICIPANT_RECORD.encode(part)
        sess_raw = SESSION_RECORD.encode(session)
        source = dict(
            v=1,
            **S.binding_of(self.binding),
            participant_id=pid,
            incarnation=inc,
            participant_term=part['term'],
            evidence_cid=match['evidence_cid'],
            evidence_digest=ids.sha256(ev_raw),
            capability_limits_cid=policy['capability_limits'],
            run_object_cid=policy['run_object_cid'],
            policy_cid=ids.cid(reads.get('policy').value),
            member_digest=ids.sha256(part_raw),
            session_digest=ids.sha256(sess_raw),
            fence_digest=bytes(32),
            source_generation=pterm['source_generation'],
            source_revision=reads.revision,
            dependencies=match['dependencies_cid'],
        )
        tx.put(S.rest('owner-evidence', pid), S.OWNER_CAPABILITY_SOURCE.encode(source))

    @staticmethod
    def _allocate_composer_base(policy, cc, pid, inc, n):
        """Assign deterministic composer_base disjoint from any sealed trusted owner slots."""
        from mesh.control import open_admission as OA
        init = policy.get("native_initialization") or {}
        init_owners = init.get("owners", ())
        init_reserved = init.get("reserved", ())
        floor = _learner_composer_floor(policy)
        if OA.is_enabled(policy):
            require(not init_reserved, D.REFUSED_POLICY, "reserved participants are forbidden under open admission")
            base = max(int(cc["next_id"]), floor)
            return base, base + n
        if init_owners and n == 1:
            reserved_end = max(int(o["block"]) + 1 for o in init_owners)
            total_reserved_end = reserved_end + len(init_reserved)
            match = next(
                (o for o in init_owners if o["participant_id"] == pid and o["incarnation"] == inc),
                None,
            )
            if match is None and (policy.get("trunk_authority") == S.TRUNK_AUTHORITY_LEGACY_HOME or "canon_corpus" in policy) and inc > 1:
                match = next((o for o in init_owners if o["participant_id"] == pid), None)
            if match is not None:
                base = int(match["block"])
                return base, max(cc["next_id"], total_reserved_end, floor, base + n)
            for idx, r_entry in enumerate(init_reserved):
                if r_entry["participant_id"] == pid and (
                    r_entry["incarnation"] == inc
                    or (policy.get("trunk_authority") == S.TRUNK_AUTHORITY_LEGACY_HOME and inc >= 1)
                ):
                    base = reserved_end + idx
                    return base, max(cc["next_id"], total_reserved_end, floor, base + n)
            base = max(int(cc["next_id"]), total_reserved_end, floor)
            return base, base + n
        base = max(int(cc["next_id"]), floor)
        return base, base + n

    def _allocation(self, pid, inc, base, count, seq=0, status="RELEASED"):
        return dict(
            v=1,
            participant_id=pid,
            incarnation=inc,
            composer_base=base,
            composer_count=count,
            allocation_seq=seq,
            status=status,
            request_digest=digest(
                dict(participant_id=pid, incarnation=inc, allocation_seq=seq)
            ),
        )

    def counters_snapshot(self):
        with self._counters_lock:
            return dict(self.counters)

    def _admission_deadline(self):
        deadline = _JOIN_DEADLINE.get()
        require(deadline is None or time.monotonic() < deadline, D.REFUSED_DEADLINE)
        # RelayMembers retains its production preparation deadline as well.
        check = getattr(self, '_check_join_deadline', None)
        if check is not None:
            check()

    def join(self, admission: JoinAdmission, *, reply_signer, head_cid, deadline=None):
        prepared = getattr(self, '_prepared_session', None)
        relay_deadline = getattr(prepared, 'deadline', None)
        if relay_deadline is not None:
            deadline = relay_deadline if deadline is None else min(deadline, relay_deadline)
        if deadline is not None:
            import math
            require(type(deadline) in (int, float) and math.isfinite(deadline), D.RECORD_REJECTED)
        token = _JOIN_DEADLINE.set(deadline)
        acquired = False
        try:
            acquired = self._composer_lock.acquire(timeout=-1 if deadline is None else max(0, deadline-time.monotonic()))
            if not acquired:
                return T.Outcome(D.REFUSED_DEADLINE)
            try:
                self._admission_deadline()
                return self._join(
                    admission, reply_signer=reply_signer, head_cid=head_cid
                )
            except (StoreUnavailable, StoreError, Compacted) as exc:
                return T.Outcome(D.RETRY_UNAVAILABLE, detail=str(exc))
            except (DynError, T.Refuse) as exc:
                return T.Outcome(exc.status, detail=str(exc))
        finally:
            if acquired:
                self._composer_lock.release()
            _JOIN_DEADLINE.reset(token)

    def preflight_join(self, admission):
        """Cheap current predicates before reserving FIFO capacity.

        This read never authorizes admission; T-01/T-02 repeat all compares.
        Retained outcomes are resolved by join() before new-operation checks.
        """
        req = admission.request
        pk = S.rest('part', ids.participant_id(req['node_pubkey']))
        try:
            from mesh.control import open_admission as OA
            pid_pre = ids.participant_id(req['node_pubkey'])
            read_keys = ['policy', 'genesis', 'route', 'descriptor-floor', pk,
                         self.revocation_key(req['node_pubkey'])]
            if self._needs_open_admission_keys():
                read_keys.extend((OA.admit_key(pid_pre), OA.revoked_participant_key(pid_pre), OA.KEY_LOG_HEAD))
            r = T.read(self.store, self.p, read_keys)
            tx, policy = self.base(r)
            self._admission_guard(None, r, req['node_pubkey'])
            require(policy['run_status'] not in ('DRAINING', 'CLOSED'), D.REFUSED_POLICY)
            require(self.clock() <= admission.expires_unix_ms, D.TOKEN_REJECTED)
            part = r.decoded(pk, PARTICIPANT_RECORD)
            floor = 0 if part is None else part['launch_generation']
            require(req['expected_participant_floor'] == floor and req['launch_generation'] > floor, D.SUPERSEDED)
            next_inc = 1 if part is None else part['incarnation'] + 1
            self._verify_open_admission(
                None, r, policy,
                node_pubkey=req['node_pubkey'],
                capacity_class=admission.capacity_class,
                incarnation=next_inc,
                now_ms=self.clock(),
            )
            self._descriptor(tx, r, req, policy)
            return T.Outcome(D.OK, r.revision)
        except (DynError, T.Refuse) as exc:
            return T.Outcome(exc.status, detail=str(exc))
        except (StoreUnavailable, StoreError, Compacted) as exc:
            return T.Outcome(D.RETRY_UNAVAILABLE, detail=str(exc))

    def _join(
        self,
        admission: JoinAdmission,
        *,
        reply_signer: Callable[[JoinAllocation], tuple[bytes, bytes]],
        head_cid: bytes,
    ):
        req = admission.request
        pid = ids.participant_id(req["node_pubkey"])
        gen = req["launch_generation"]
        nonce = digest(req["launch_nonce"])
        outcome_key = S.rest("join", pid, gen)
        q = T.q_key("join", pid, gen)
        from mesh.control import open_admission as OA
        keys = [
            self.revocation_key(req['node_pubkey']),
            S.rest("part", pid),
            S.rest("sess", pid),
            S.rest("token", admission.token_id),
            "composer/next",
            "descriptor-floor",
            S.rest("fence", pid, 1),
            outcome_key,
            S.rest("pterm", pid),
            S.rest("composer", pid, 1),
        ]
        if self._needs_open_admission_keys():
            keys.extend((OA.admit_key(pid), OA.revoked_participant_key(pid), OA.KEY_LOG_HEAD, OA.KEY_COUNTS))
        scope_index = S.rest("replay", "index", "member." + pid)
        r = T.read(
            self.store, self.p, [S.rest("op", q), "policy", "genesis", "route", scope_index, *keys]
        )
        rec = r.get(S.rest("op", q))
        if rec is None:
            try:
                rec = T.archived_receipt(self.store, self.p, q, r.revision)
            except DynError as exc:
                raise StoreUnavailable(
                    f"Join receipt archive unavailable: {exc}"
                ) from None
        part = r.decoded(S.rest("part", pid), PARTICIPANT_RECORD)
        self._admission_guard(None, r, req['node_pubkey'])
        old = r.get(outcome_key)
        # [DECISION] The retained current JoinOutcome outranks the request's original floor on an exact retry.
        if part and gen < part["launch_generation"]:
            return T.Outcome(D.SUPERSEDED)
        if old:
            o = JOIN_OUTCOME.decode(old.value)
            if o["launch_nonce_digest"] != nonce:
                return T.Outcome(D.PAYLOAD_FORK)
            # C-RC2-23: the initial Join receipt may belong to any generation >= 1.
            if rec is not None:
                row = rec
                stored_hash = (
                    None
                    if row is None
                    else S.OPERATION_RECEIPT.decode(row.value)["payload_hash"]
                )
            else:
                rid = self._supersession_id(pid, gen)
                row, _ = self.store.get(
                    self.p.key(S.rest("revoke", rid)), revision=r.revision
                )
                stored_hash = (
                    None
                    if row is None
                    else SUPERSESSION_RECORD.decode(row.value)["request_hash"]
                )
            if stored_hash is None:
                return T.Outcome(D.REFUSED_RECEIPT)
            if stored_hash != digest(join_semantics(req)):
                return T.Outcome(D.PAYLOAD_FORK)
            return T.Outcome(D.IDEMPOTENT_REPLAY, old.mod_revision, o["result"])
        if part and gen == part["launch_generation"]:
            rid = part.get("pending_revoke_id")
            if nonce != part["launch_nonce_digest"]:
                return T.Outcome(D.PAYLOAD_FORK)
            if not rid:
                # A drained successor completed as retirement and has no Join.
                row, _ = self.store.get(self.p.key(S.rest('revoke', self._supersession_id(pid, gen))), revision=r.revision)
                cancelled = None if row is None else SUPERSESSION_RECORD.decode(row.value)
                if (cancelled is not None and cancelled['stage'] == 'COMPLETE'
                        and 'new_inc' not in cancelled and cancelled['request_hash'] == digest(join_semantics(req))):
                    return T.Outcome(D.REFUSED_POLICY, detail='successor cancelled during drain')
                return T.Outcome(D.PAYLOAD_FORK)
            row, _ = self.store.get(
                self.p.key(S.rest("revoke", rid)), revision=r.revision
            )
            if row is None:
                return T.Outcome(D.REFUSED_RECEIPT)
            if SUPERSESSION_RECORD.decode(row.value)["request_hash"] != digest(join_semantics(req)):
                return T.Outcome(D.PAYLOAD_FORK)
            return T.Outcome(D.PENDING, result=rid)
        if part:
            return self.begin_supersession(admission, head_cid=head_cid)
        if rec is not None:
            return T._receipt_outcome(rec, digest(join_semantics(req)), r.revision)
        now = self.clock()
        lease_holder = []

        def build(tx, r, policy):
            self._admission_deadline()
            self._admission_guard(tx, r, req['node_pubkey'])
            if self.admission_settings is not None:
                require(policy['rate_limits'] == self.admission_settings.record_cid
                        and policy['admission_policy'] == self.admission_settings.policy_name, D.REFUSED_POLICY)
                from mesh.control import open_admission as OA
                if not OA.direct_open_join_enabled(policy):
                    require(self.admission_queue is not None, D.RETRY_UNAVAILABLE, 'authoritative FIFO missing')
                    self.admission_queue.guard_join(tx, r, admission)
            require(S.binding_of(req) == S.binding_of(self.binding), D.REFUSED_BINDING)
            require(gen >= 1 and req["expected_participant_floor"] == 0, D.SUPERSEDED)
            require(now <= admission.expires_unix_ms, D.TOKEN_REJECTED)
            require(
                r.get(S.rest("token", admission.token_id)) is None, D.TOKEN_REJECTED
            )
            require(r.get(S.rest("part", pid)) is None, D.REFUSED_STATE)
            require(
                policy["run_status"] not in ("DRAINING", "CLOSED"),
                D.REFUSED_POLICY,
                f"join refused while {policy['run_status']}",
            )
            self._verify_open_admission(
                tx, r, policy,
                node_pubkey=req["node_pubkey"],
                capacity_class=admission.capacity_class,
                incarnation=1,
                now_ms=now,
            )
            self._enforce_open_admission_join_limits(
                tx, r, policy, pid=pid, capacity_class=admission.capacity_class
            )
            self._descriptor(tx, r, req, policy)
            cc = r.decoded("composer/next", COMPOSER_COUNTER)
            require(cc is not None)
            n = policy["rank_count"]
            base, next_id = self._allocate_composer_base(policy, cc, pid, 1, n)
            require(next_id < 1 << 64, D.REFUSED_LIMIT)
            alloc = JoinAllocation(pid, 1, gen, base, n, 1, head_cid)
            reply, cert = reply_signer(alloc)
            require(
                isinstance(reply, bytes) and isinstance(cert, bytes),
                D.REFUSED_SIGNATURE,
            )
            artifact = S.rest("join-artifact", ids.cid(reply))
            tx.absent(artifact).put(
                artifact,
                JOIN_ARTIFACT.encode(dict(v=1, join_reply=reply, join_cert=cert)),
            )
            if self.blob_sink:
                self.blob_sink(ids.cid(reply), reply)
                self.blob_sink(ids.cid(cert), cert)
            if not lease_holder:
                lid, _ = self._grant_session()
                lease_holder.append(lid)
            lid = lease_holder[0]
            verified_ev = self._verified_initial_owner_evidence(
                policy,
                pid,
                1,
                req["node_pubkey"],
                req["package_digest"],
                admission.capacity_class,
            )
            part = dict(
                v=1,
                participant_id=pid,
                node_pubkey=req["node_pubkey"],
                incarnation=1,
                term=1,
                status="live",
                launch_generation=gen,
                launch_nonce_digest=nonce,
                token_id=admission.token_id,
                capacity_class=admission.capacity_class,
                package_digest=req["package_digest"],
                composer_base=base,
                composer_count=n,
                owner_eligibility=bool(verified_ev and verified_ev[2]),
                admitted_unix_ms=now,
            )
            for k in (
                S.rest("part", pid),
                S.rest("sess", pid),
                S.rest("fence", pid, 1),
                outcome_key,
                S.rest("composer", pid, 1),
                S.rest("pterm", pid),
            ):
                tx.absent(k)
            tx.absent(S.rest("token", admission.token_id)).row(
                "composer/next", r.get("composer/next")
            )
            tx.put(S.rest("part", pid), PARTICIPANT_RECORD.encode(part))
            pterm_doc = self._pterm(part, r.revision, "live")
            tx.put(
                S.rest("pterm", pid),
                PARTICIPANT_TERM.encode(pterm_doc),
            )
            init_sess = self._session(pid, 1, lid, n,
                cbor.decode(self.leader.value)["principal_peer_id"], now)
            self._put_initial_session(tx, r, init_sess)
            self._put_initial_owner_evidence(tx, r, policy, part, pterm_doc, init_sess)
            tx.put(
                "composer/next",
                COMPOSER_COUNTER.encode(
                    dict(v=1, term=successor(cc["term"]), next_id=next_id)
                ),
            )
            tx.put(
                S.rest("composer", pid, 1),
                COMPOSER_ALLOCATION.encode(self._allocation(pid, 1, base, n)),
            )
            tx.put(
                S.rest("token", admission.token_id),
                TOKEN_CONSUMPTION.encode(
                    dict(
                        v=1,
                        token_id=admission.token_id,
                        issuer_kid=admission.issuer_kid,
                        participant_id=pid,
                        incarnation=1,
                        consumed_unix_ms=now,
                        join_reply_cid=ids.cid(reply),
                        state="CONSUMED",
                    )
                ),
            )
            tx.put(
                outcome_key,
                JOIN_OUTCOME.encode(
                    dict(
                        v=1,
                        participant_id=pid,
                        launch_generation=gen,
                        launch_nonce_digest=nonce,
                        result="OK",
                        join_reply_cid=ids.cid(reply),
                    )
                ),
            )

        if self.admission_settings is not None:
            # The queue row participates in the SAME membership CAS.
            keys.append(self.admission_queue.state_key if self.admission_queue else 'admission-queue/state')
            r = T.read(self.store, self.p, [S.rest('op', q), 'policy', 'genesis', 'route', scope_index, *keys])
        out = self.effect(q, join_semantics(req), keys, build, pid=pid, initial_reads=r)
        # Ambiguous outcomes retain their lease: absence at one revision is not cancellation.
        if not out.ok and out.status not in (D.UNKNOWN_COMMIT, D.RETRY_UNAVAILABLE):
            for lid in lease_holder:
                self.store.lease_revoke(lid)
        return out

    def join_artifacts(self, pid, launch_generation):
        """Retrieve the original committed reply and certificate, including after restart."""
        row, _ = self.store.get(self.p.key(S.rest("join", pid, launch_generation)))
        require(row is not None, D.REFUSED_RECEIPT)
        outcome = JOIN_OUTCOME.decode(row.value)
        artifact, _ = self.store.get(
            self.p.key(S.rest("join-artifact", outcome["join_reply_cid"]))
        )
        require(artifact is not None, D.RETRY_UNAVAILABLE)
        value = JOIN_ARTIFACT.decode(artifact.value)
        require(
            ids.cid(value["join_reply"]) == outcome["join_reply_cid"], D.REFUSED_DIGEST
        )
        return value["join_reply"], value["join_cert"]

    def _descriptor(self, tx, r, req, policy):
        floor = r.decoded("descriptor-floor", DESCRIPTOR_FLOOR)
        require(floor is not None, D.REFUSED_FLOOR)
        require(
            floor["protocol_version_min"]
            <= req["protocol_version"]
            <= floor["protocol_version_max"],
            D.REFUSED_FLOOR,
        )
        require(
            digest(policy["packages"]) == floor["package_set_digest"], D.REFUSED_FLOOR
        )
        require(
            req["package_digest"]
            in {p["digest"] for p in policy["packages"] if p["valid_from_token"] == 0},
            D.REFUSED_PACKAGE,
        )
        tx.row("descriptor-floor", r.get("descriptor-floor"))

    def _pterm(self, part, revision, status, old=None):
        return dict(
            v=1,
            participant_id=part["participant_id"],
            incarnation=part["incarnation"],
            participant_term=part["term"],
            term=1 if old is None else successor(old["term"]),
            status=status,
            source_generation=part["term"],
            source_revision=revision,
            source_digest=digest(PARTICIPANT_RECORD.encode(part)),
            role="trainer",
            effect_scope="participant",
        )

    @staticmethod
    def _supersession_id(pid, generation):
        return digest(dict(pid=pid, reason="supersede", seq=generation, incarnation=0))[
            :16
        ].hex()

    def begin_supersession(self, admission, *, head_cid):
        req = admission.request
        pid = ids.participant_id(req["node_pubkey"])
        return self._fence(
            pid, "supersede", req["launch_generation"], payload=req, admission=admission
        )

    def fence_lost(self, pid, inc):
        return self._fence(
            pid,
            "session-loss",
            inc,
            payload=dict(participant_id=pid, incarnation=inc, reason="session-loss"),
        )

    def retire(self, pid, inc, seq, *, self_request=None, order_id=None, cpu_guard=None, native_guard=None):
        require((self_request is None) != (order_id is None), D.REFUSED_AUTH)
        if cpu_guard is not None:
            from mesh.runtime.cpu_departure import CpuRetirementGuard
            require(type(cpu_guard) is CpuRetirementGuard and self_request is not None
                and cpu_guard.request['participant_id'] == pid and inc == 1,D.REFUSED_AUTH)
        if native_guard is not None:
            from mesh.runtime.native_retirement import NativeRetirementGuard
            require(type(native_guard) is NativeRetirementGuard and cpu_guard is None and self_request is not None
                and (native_guard.request['participant_id'], native_guard.request['incarnation']) == (pid, inc)
                and self_request == dict(participant_id=pid, incarnation=inc, signed_request=native_guard.signed),
                D.REFUSED_AUTH)
        return self._fence(
            pid,
            "retire",
            seq,
            payload=self_request
            or dict(
                participant_id=pid, incarnation=inc, order_id=order_id, retire_seq=seq
            ),
            order_id=order_id,
            cpu_guard=cpu_guard,
            native_guard=native_guard,
        )

    def _fence(self, pid, reason, seq, *, payload, admission=None, order_id=None, revocation=None, cpu_guard=None, native_guard=None):
        rid = digest(
            dict(
                pid=pid,
                reason=reason,
                seq=seq,
                incarnation=payload.get("incarnation", 0),
            )
        )[:16].hex()
        q = T.q_key("fence", rid)
        if revocation:
            # One immutable credential decision identity, including when a
            # concurrent self-retirement makes conversion retry the ledger arm.
            credential = cbor.decode(revocation['raw'])['credential_id']
            rid = digest(dict(pid=pid, admission_revocation=credential))[:16].hex()
            q = T.q_key('r4-ledger', credential)
        old = self.participant(pid)
        if old is None:
            return T.Outcome(D.INCARNATION_STALE)
        inc = old["incarnation"]
        fk = S.rest("fence", pid, inc)
        rk = S.rest("revoke", rid)
        pk = S.rest("part", pid)
        sk = S.rest("sess", pid)
        relay_b = S.rest("heartbeat", pid)
        pt = S.rest("pterm", pid)
        keys = [pk, sk, relay_b, fk, rk, pt, "composer/next", "descriptor-floor"]
        if admission:
            keys.append(self.revocation_key(admission.request['node_pubkey']))
            if self._needs_open_admission_keys():
                from mesh.control import open_admission as OA
                keys.extend((OA.admit_key(pid), OA.revoked_participant_key(pid), OA.KEY_LOG_HEAD))
            if self.admission_settings is not None:
                keys.append('admission-queue/state')
        if revocation:
            keys += [revocation['key'], revocation['decision_suffix'], *revocation['source_keys']]
        if admission:
            keys += [
                S.rest("token", admission.token_id),
                S.rest("composer", pid, inc + 1),
                S.rest("join-pending", rid),
            ]
        if order_id:
            keys += [S.rest("order-copy", order_id)]
        if cpu_guard is not None:keys += cpu_guard.keys()
        if native_guard is not None:keys += native_guard.keys()

        def build(tx, r, policy):
            if cpu_guard is not None:cpu_guard.conjoin(tx,r,policy)
            if native_guard is not None:native_guard.conjoin(tx,r,policy)
            part = r.decoded(pk, PARTICIPANT_RECORD)
            sess = r.decoded(sk, SESSION_RECORD)
            require(part is not None and part["incarnation"] == inc, D.REFUSED_TERM)
            require(
                part["status"] == "live" and not part.get("pending_revoke_id"),
                D.REFUSED_STATE,
            )
            if reason == "session-loss":
                require(sess is None, D.REFUSED_STATE)
                require(payload["incarnation"] == inc, D.REFUSED_TERM)
            elif reason == "retire":
                if revocation:
                    self._write_admission_revocation(tx, r, policy, revocation)
                elif order_id:
                    order = r.get(S.rest("order-copy", order_id))
                    require(order is not None, D.REFUSED_AUTH)
                    body = cbor.decode(order.value)
                    require(
                        body.get("participant_id") == pid
                        and body.get("incarnation") == inc
                        and body.get("participant_term") == part["term"]
                        and body.get("action") == "retire",
                        D.REFUSED_AUTH,
                    )
                    tx.row(S.rest("order-copy", order_id), order)
                else:
                    require(
                        sess is not None
                        and payload.get("participant_id") == pid
                        and payload.get("incarnation") == inc,
                        D.REFUSED_AUTH,
                    )
                    tx.lease(sk, int(sess["lease_id"]))
            if admission:
                self._admission_guard(tx, r, admission.request['node_pubkey'])
                self._verify_open_admission(
                    tx, r, policy,
                    node_pubkey=admission.request['node_pubkey'],
                    capacity_class=admission.capacity_class,
                    incarnation=inc + 1,
                    now_ms=self.clock(),
                )
                if self.admission_settings is not None:
                    require(policy['rate_limits'] == self.admission_settings.record_cid
                            and policy['admission_policy'] == self.admission_settings.policy_name, D.REFUSED_POLICY)
                    from mesh.control import open_admission as OA
                    if not OA.direct_open_join_enabled(policy):
                        require(self.admission_queue is not None, D.RETRY_UNAVAILABLE)
                        self.admission_queue.guard_join(tx, r, admission)
                require(policy['run_status'] not in ('DRAINING', 'CLOSED'), D.REFUSED_POLICY)
                require(seq > part["launch_generation"], D.SUPERSEDED)
                require(
                    payload["expected_participant_floor"] == part["launch_generation"],
                    D.SUPERSEDED,
                )
                require(self.clock() <= admission.expires_unix_ms, D.TOKEN_REJECTED)
                token = r.decoded(
                    S.rest("token", admission.token_id), TOKEN_CONSUMPTION
                )
                require(
                    token is not None and token["participant_id"] == pid,
                    D.TOKEN_REJECTED,
                )
                tx.row(
                    S.rest("token", admission.token_id),
                    r.get(S.rest("token", admission.token_id)),
                )
                self._descriptor(tx, r, payload, policy)
                cc = r.decoded("composer/next", COMPOSER_COUNTER)
                require(cc is not None)
                n = policy["rank_count"]
                base, next_id = self._allocate_composer_base(policy, cc, pid, inc + 1, n)
                require(next_id < 1 << 64, D.REFUSED_LIMIT)
                ak = S.rest("composer", pid, inc + 1)
                tx.absent(ak).row("composer/next", r.get("composer/next"))
                tx.put(
                    ak,
                    COMPOSER_ALLOCATION.encode(
                        self._allocation(pid, inc + 1, base, n, status="RESERVED")
                    ),
                )
                # [DECISION] Persist admitted successor inputs; finish cannot rely on process memory.
                pending = S.rest("join-pending", rid)
                tx.absent(pending).put(
                    pending,
                    PENDING_JOIN.encode(
                        dict(
                            v=1,
                            revoke_id=rid,
                            request=cbor.encode(payload),
                            token_id=admission.token_id,
                            issuer_kid=admission.issuer_kid,
                            capacity_class=admission.capacity_class,
                            expires_unix_ms=admission.expires_unix_ms,
                        )
                    ),
                )
                tx.put(
                    "composer/next",
                    COMPOSER_COUNTER.encode(
                        dict(v=1, term=successor(cc["term"]), next_id=next_id)
                    ),
                )
            new = dict(
                part,
                status="retired",
                owner_eligibility=False,
                term=successor(part["term"]),
                pending_revoke_id=rid,
            )
            if admission:
                new.update(
                    launch_generation=seq,
                    launch_nonce_digest=digest(payload["launch_nonce"]),
                )
            dest_cid = ids.cid(cbor.encode(list(self.destinations)))
            fence = dict(
                v=1,
                participant_id=pid,
                incarnation=inc,
                participant_term=new["term"],
                reason=reason,
                revoke_id=rid,
                fenced_unix_ms=self.clock(),
                destination_set_cid=dest_cid,
                destination_count=len(self.destinations),
                route_generation=self.route_generation,
                source_generation=new["term"],
                source_revision=r.revision,
                final_heartbeat_seq=0 if sess is None else sess["heartbeat_seq"],
                term=1,
            )
            revoke = dict(
                v=1,
                revoke_id=rid,
                participant_id=pid,
                old_inc=inc,
                launch_generation=new["launch_generation"],
                launch_nonce_digest=new["launch_nonce_digest"],
                request_hash=digest(join_semantics(payload) if admission else payload),
                stage={
                    "supersede": "REVOKING",
                    "retire": "RETIRING",
                    "session-loss": "LOST",
                }[reason],
                destination_set_cid=dest_cid,
                destination_count=len(self.destinations),
                ack_count=0,
                ack_set_digest=digest([]),
                source_revision=r.revision,
                term=1,
            )
            if admission:
                revoke.update(new_inc=successor(inc), next_inc=successor(inc))
            tx.row(pk, r.get(pk)).row(sk, r.get(sk)).row(relay_b, r.get(relay_b)).absent(
                fk
            ).absent(rk).row(pt, r.get(pt))
            tx.put(pk, PARTICIPANT_RECORD.encode(new)).put(
                pt,
                PARTICIPANT_TERM.encode(
                    self._pterm(
                        new, r.revision, "revoked", r.decoded(pt, PARTICIPANT_TERM)
                    )
                ),
            )
            tx.put(fk, FENCE_RECORD.encode(fence)).put(
                rk, SUPERSESSION_RECORD.encode(revoke)
            ).delete(sk).delete(relay_b)

        semantic = (dict(node_pubkey=revocation['node_pubkey'], evidence_cid=revocation['evidence_cid'])
                    if revocation else join_semantics(payload) if admission else payload)
        out = self.effect(q, semantic, keys, build, pid=pid)
        if out.ok and admission:
            out.result = rid
            out.status = D.PENDING
        return out

    def _write_admission_revocation(self, tx, r, policy, decision):
        settings = self.admission_settings
        require(settings is not None and policy['rate_limits'] == settings.record_cid
                and policy['admission_policy'] in ('open-ish', 'vouch-only'), D.REFUSED_POLICY)
        source = r.get(decision['decision_suffix'])
        require(source is not None, D.REFUSED_RECEIPT)
        if settings.proven_required:
            body = S.ADMISSION_DECISION.decode(source.value)
            pid = ids.participant_id(decision['node_pubkey'])
            part = r.decoded(S.rest('part', pid), PARTICIPANT_RECORD)
            require(S.binding_of(body) == S.binding_of(self.binding)
                    and body['node_pubkey'] == decision['node_pubkey']
                    and body['participant_id'] == pid and part is not None
                    and body['incarnation'] == part['incarnation']
                    and body['policy_cid'] == ids.cid(r.get('policy').value)
                    and body['evidence_cid'] == decision['evidence_cid'], D.REFUSED_BINDING)
        require(decision['verify'](source.value, node_pubkey=decision['node_pubkey'],
                binding=S.binding_of(self.binding), evidence_cid=decision['evidence_cid']) is True,
                D.REFUSED_AUTH)
        if settings.proven_required:
            # A true pre-read is not a source CAS. The production verifier
            # supplies the exact local T58 cursor/dependency comparisons.
            verifier = decision['verify']
            require(callable(getattr(verifier, 'conjoin', None)) and decision['source_keys'],
                    D.REFUSED_AUTH, 'current decision source comparisons required')
            before = tuple(tx.success)
            verifier.conjoin(tx, r, node_pubkey=decision['node_pubkey'],
                binding=S.binding_of(self.binding), evidence_cid=decision['evidence_cid'])
            require(tuple(tx.success) == before, D.REFUSED_AUTH, 'decision source must be read-only')
            for key in decision['source_keys']:
                require(self.p.key(key) in r.rows, D.RETRY_UNAVAILABLE, 'unread decision source')
                require(all(c in tx.compares for c in T.Txn(self.p).row(key, r.get(key)).compares),
                        D.REFUSED_AUTH, 'decision source row not pinned')
        tx.row(decision['decision_suffix'], source)
        prior = r.get(decision['key'])
        if prior is None:
            tx.absent(decision['key']).put(decision['key'], decision['raw'])
        else:
            # Keep the original timestamp and evidence forever; no rewrite.
            from mesh.identity.admission_policy import validate_revocation
            validate_revocation(prior.value, settings, decision['node_pubkey'])
            require(cbor.decode(prior.value)['evidence_cid'] == decision['evidence_cid'], D.PAYLOAD_FORK)
            tx.row(decision['key'], prior)

    def revoke_admission(self, node_pubkey, *, evidence_cid, decision_suffix, verify_decision):
        """Members-only conversion of an AUTHENTICATED local decision/projection.

        The producer/projection is supplied by liveness/schema. No fixture feed,
        cross-partition compare or verifier election is created here. A live
        subject's ledger and ordinary T-03 retire fence commit atomically.
        """
        require(type(node_pubkey) is bytes and len(node_pubkey) == 32 and ids.is_cid(evidence_cid), D.REFUSED_BINDING)
        require(callable(verify_decision) and type(decision_suffix) is str
                and decision_suffix.startswith('admission-decision/'), D.REFUSED_AUTH)
        from mesh.identity.admission_policy import openish_credential_id
        pid = ids.participant_id(node_pubkey)
        key = self.revocation_key(node_pubkey)
        payload = dict(v=1, **S.binding_of(self.binding), node_pubkey_digest=digest(node_pubkey),
            credential_id=openish_credential_id(S.binding_of(self.binding), node_pubkey),
            revoked_unix_ms=self.clock(), evidence_cid=evidence_cid)
        decision = dict(key=key, node_pubkey=node_pubkey, evidence_cid=evidence_cid,
            decision_suffix=decision_suffix, verify=verify_decision, raw=cbor.encode(payload),
            source_keys=(tuple(verify_decision.keys()) if callable(getattr(verify_decision, 'keys', None)) else ()))
        part = self.participant(pid)
        if part is not None and part['status'] == 'live':
            return self._fence(pid, 'retire', part['incarnation'],
                payload=dict(participant_id=pid, incarnation=part['incarnation'], evidence_cid=evidence_cid),
                revocation=decision)
        pk = S.rest('part', pid)
        pending_id = None if part is None else part.get('pending_revoke_id')
        pending_key = None if pending_id is None else S.rest('revoke', pending_id)
        def build(tx, r, policy):
            current = r.decoded(pk, PARTICIPANT_RECORD)
            require(current is None or current['status'] != 'live', D.REFUSED_STATE, 'retry T-03 conversion')
            require((None if current is None else current.get('pending_revoke_id')) == pending_id,
                    D.REFUSED_STATE, 'retry changed fence')
            tx.row(pk, r.get(pk))
            self._write_admission_revocation(tx, r, policy, decision)
            if pending_key is not None:
                pending = r.decoded(pending_key, SUPERSESSION_RECORD)
                require(pending is not None and pending['stage'] != 'COMPLETE'
                        and pending['participant_id'] == pid
                        and pending['old_inc'] == current['incarnation']
                        and pending['launch_generation'] == current['launch_generation'])
                tx.row(pending_key, r.get(pending_key))
                if 'new_inc' in pending:
                    # Cancel the successor with the ledger, but retain the
                    # pending fence until T-06 has every destination's ack.
                    tx.put(pending_key, SUPERSESSION_RECORD.encode(dict(pending,
                        stage='RETIRING', term=successor(pending['term']))))
        # Stable semantic payload excludes the newly sampled timestamp.
        return self.effect(T.q_key('r4-ledger', payload['credential_id']),
            dict(node_pubkey=node_pubkey, evidence_cid=evidence_cid),
            [pk, key, decision_suffix, *decision['source_keys'],
             *([] if pending_key is None else [pending_key])], build, pid=pid)

    def import_ack(self, ack, *, verify: Callable[[dict], bool]):
        ack = PROJECTION_ACK.validate(dict(ack))
        pid = None
        row, _ = self.store.get(self.p.key(S.rest("revoke", ack["revoke_id"])))
        if row is None:
            return T.Outcome(D.REFUSED_RECEIPT)
        rev = SUPERSESSION_RECORD.decode(row.value)
        pid = rev["participant_id"]
        rk = S.rest("revoke", ack["revoke_id"])
        dest = ack["destination"]
        ak = S.rest("revoke-ack", ack["revoke_id"], dest.replace("/", "_"))
        allkeys = [
            S.rest("revoke-ack", ack["revoke_id"], d.replace("/", "_"))
            for d in self.destinations
        ]

        def build(tx, r, policy):
            cur = r.decoded(rk, SUPERSESSION_RECORD)
            f = r.decoded(S.rest("fence", pid, cur["old_inc"]), FENCE_RECORD)
            require(verify(ack), D.REFUSED_RECEIPT)
            require(S.binding_of(ack) == S.binding_of(self.binding), D.REFUSED_BINDING)
            require(
                dest in self.destinations
                and cur["destination_set_cid"]
                == ids.cid(cbor.encode(list(self.destinations))),
                D.REFUSED_RECEIPT,
            )
            require(
                ack["auth_deleted"]
                and ack.get("destination_revision", 0) > 0
                and ack["floor_generation"] >= f["source_generation"]
                and ack["source_revision"] >= f["source_revision"],
                D.REFUSED_RECEIPT,
            )
            require(
                ack["fence_digest"] == digest(FENCE_RECORD.encode(f)), D.REFUSED_DIGEST
            )
            if dest.startswith("grants/"):
                require(
                    ack.get("abandon_complete") is True
                    and ack.get("outstanding") == 0
                    and isinstance(ack.get("abandon_receipt_digest"), bytes)
                    and len(ack["abandon_receipt_digest"]) == 32,
                    D.REFUSED_RECEIPT,
                )
            require(cur["stage"] != "COMPLETE", D.REFUSED_STATE)
            tx.row(rk, r.get(rk)).row(
                S.rest("fence", pid, cur["old_inc"]),
                r.get(S.rest("fence", pid, cur["old_inc"])),
            ).absent(ak)
            # [DECISION] Four destinations use the bounded inline index, never a blob index.
            present = []
            for k in allkeys:
                tx.row(k, r.get(k))
                if r.get(k):
                    present.append(PROJECTION_ACK.decode(r.get(k).value)["destination"])
            present.append(dest)
            tx.put(ak, PROJECTION_ACK.encode(ack)).put(
                rk,
                SUPERSESSION_RECORD.encode(
                    dict(
                        cur,
                        ack_count=len(present),
                        ack_set_digest=digest(sorted(present)),
                        term=successor(cur["term"]),
                    )
                ),
            )

        return self.effect(
            T.q_key("ack", ack["revoke_id"], dest.replace("/", "_")),
            ack,
            [rk, *allkeys, S.rest("fence", pid, rev["old_inc"])],
            build,
            pid=pid,
        )

    def finish(self, revoke_id, *, reply_signer=None, head_cid=None):
        rk = S.rest("revoke", revoke_id)
        row, _ = self.store.get(self.p.key(rk))
        if row is None:
            return T.Outcome(D.REFUSED_STATE)
        rev = SUPERSESSION_RECORD.decode(row.value)
        pid = rev["participant_id"]
        pk = S.rest("part", pid)
        sk = S.rest("sess", pid)
        pt = S.rest("pterm", pid)
        ak = S.rest("composer", pid, rev.get("new_inc", rev["old_inc"]))
        jk = S.rest("join", pid, rev["launch_generation"])
        fkey = S.rest("fence", pid, rev["old_inc"])
        pendingkey = S.rest("join-pending", revoke_id)
        original = self.participant(pid)
        if original is None:
            return T.Outcome(D.INCARNATION_STALE)
        ledger_key = self.revocation_key(original['node_pubkey'])
        ackkeys = [
            S.rest("revoke-ack", revoke_id, d.replace("/", "_"))
            for d in self.destinations
        ]
        lease_holder = []

        def build(tx, r, policy):
            cur = r.decoded(rk, SUPERSESSION_RECORD)
            part = r.decoded(pk, PARTICIPANT_RECORD)
            f = r.decoded(fkey, FENCE_RECORD)
            require(
                cur["stage"] != "COMPLETE"
                and part.get("pending_revoke_id") == revoke_id
            )
            require(
                cur["destination_set_cid"]
                == ids.cid(cbor.encode(list(self.destinations)))
                and cur["ack_count"] == len(self.destinations),
                D.REFUSED_RECEIPT,
            )
            require(
                cur["ack_set_digest"] == digest(list(self.destinations)),
                D.REFUSED_DIGEST,
            )
            for dest, k in zip(self.destinations, ackkeys):
                ack = r.decoded(k, PROJECTION_ACK)
                require(
                    ack is not None
                    and ack["destination"] == dest
                    and ack["auth_deleted"]
                    and ack["floor_generation"] >= f["source_generation"]
                    and ack["fence_digest"] == digest(FENCE_RECORD.encode(f))
                    and ack.get("destination_revision", 0) > 0,
                    D.REFUSED_RECEIPT,
                )
                if dest.startswith("grants/"):
                    require(
                        ack.get("abandon_complete") is True
                        and ack.get("outstanding") == 0
                        and isinstance(ack.get("abandon_receipt_digest"), bytes)
                        and len(ack["abandon_receipt_digest"]) == 32,
                        D.REFUSED_RECEIPT,
                    )
                tx.row(k, r.get(k))
            tx.row(pk, r.get(pk)).row(rk, r.get(rk)).row(fkey, r.get(fkey)).absent(
                sk
            ).row(pt, r.get(pt))
            new = dict(part, term=successor(part["term"]))
            new.pop("pending_revoke_id", None)
            terminal = dict(cur, stage="COMPLETE", term=successor(cur["term"]))
            if "new_inc" in cur and (r.get(ledger_key) is not None or policy['run_status'] == 'DRAINING'):
                # An ejected replacement must finish as a retirement. This
                # also recovers an older ledger-only commit over this fence.
                allocation = r.decoded(ak, COMPOSER_ALLOCATION)
                require(allocation is not None and allocation['status'] == 'RESERVED')
                tx.row(ledger_key, r.get(ledger_key)).row(ak, r.get(ak)).absent(jk)
                tx.put(ak, COMPOSER_ALLOCATION.encode(dict(allocation, status='RELEASED')))
                terminal.pop('new_inc')
                terminal.pop('next_inc')
            if "new_inc" in terminal:
                self._admission_guard(tx, r, part['node_pubkey'])
                require(cur['stage'] == 'REVOKING', D.REFUSED_STATE)
                require(policy['run_status'] not in ('DRAINING', 'CLOSED'), D.REFUSED_POLICY)
                require(
                    reply_signer is not None and head_cid is not None,
                    D.REFUSED_SIGNATURE,
                )
                pending = r.decoded(pendingkey, PENDING_JOIN)
                require(pending is not None, D.REFUSED_RECEIPT)
                request = cbor.decode(pending["request"])
                require(digest(join_semantics(request)) == cur["request_hash"], D.REFUSED_DIGEST)
                tx.row(pendingkey, r.get(pendingkey))
                allocation = r.decoded(ak, COMPOSER_ALLOCATION)
                require(allocation is not None and allocation["status"] == "RESERVED")
                verified_rejoin_ev = self._verified_initial_owner_evidence(
                    policy,
                    pid,
                    cur["new_inc"],
                    new["node_pubkey"],
                    request["package_digest"],
                    pending["capacity_class"],
                )
                new.update(
                    package_digest=request["package_digest"],
                    capacity_class=pending["capacity_class"],
                    token_id=pending["token_id"],
                    incarnation=cur["new_inc"],
                    term=successor(part["term"]),
                    status="live",
                    owner_eligibility=bool(verified_rejoin_ev and verified_rejoin_ev[2]),
                    composer_base=allocation["composer_base"],
                    composer_count=allocation["composer_count"],
                    admitted_unix_ms=self.clock(),
                )
                reply, cert = reply_signer(
                    JoinAllocation(
                        pid,
                        new["incarnation"],
                        new["launch_generation"],
                        new["composer_base"],
                        new["composer_count"],
                        new["term"],
                        head_cid,
                    )
                )
                artifact = S.rest("join-artifact", ids.cid(reply))
                tx.absent(artifact).put(
                    artifact,
                    JOIN_ARTIFACT.encode(dict(v=1, join_reply=reply, join_cert=cert)),
                )
                if self.blob_sink:
                    self.blob_sink(ids.cid(reply), reply)
                    self.blob_sink(ids.cid(cert), cert)
                terminal["credential_digest"] = digest(cert)
                if not lease_holder:
                    lid, _ = self._grant_session()
                    lease_holder.append(lid)
                lid = lease_holder[0]
                tx.absent(S.rest("fence", pid, new["incarnation"])).row(
                    ak, r.get(ak)
                ).absent(jk)
                tx.put(
                    ak, COMPOSER_ALLOCATION.encode(dict(allocation, status="RELEASED"))
                )
                rejoin_sess = self._session(pid, new["incarnation"], lid, new["composer_count"],
                    cbor.decode(self.leader.value)["principal_peer_id"], self.clock())
                self._put_initial_session(tx, r, rejoin_sess)
                rejoin_pterm = self._pterm(new, r.revision, "live", r.decoded(pt, PARTICIPANT_TERM))
                self._put_initial_owner_evidence(tx, r, policy, new, rejoin_pterm, rejoin_sess)
                tx.put(
                    jk,
                    JOIN_OUTCOME.encode(
                        dict(
                            v=1,
                            participant_id=pid,
                            launch_generation=new["launch_generation"],
                            launch_nonce_digest=new["launch_nonce_digest"],
                            result="OK",
                            join_reply_cid=ids.cid(reply),
                        )
                    ),
                )
            tx.put(pk, PARTICIPANT_RECORD.encode(new)).put(
                pt,
                PARTICIPANT_TERM.encode(
                    self._pterm(
                        new,
                        r.revision,
                        "live" if new["status"] == "live" else "revoked",
                        r.decoded(pt, PARTICIPANT_TERM),
                    )
                ),
            )
            tx.put(rk, SUPERSESSION_RECORD.encode(terminal))

        out = self.effect(
            T.q_key("finish", revoke_id),
            dict(revoke_id=revoke_id),
            [pk, sk, rk, ak, jk, pt, fkey, pendingkey, ledger_key, *ackkeys],
            build,
            pid=pid,
        )
        if not out.ok and out.status not in (D.UNKNOWN_COMMIT, D.RETRY_UNAVAILABLE):
            for lid in lease_holder:
                self.store.lease_revoke(lid)
        return out

    def seal_owner(
        self,
        pid,
        inc,
        *,
        capability_policy_digest,
        verify_capability: Callable[[dict, dict, bytes], bool] | None = None,
    ):
        pk = S.rest("part", pid)
        sk = S.rest("sess", pid)
        fk = S.rest("fence", pid, inc)
        pt = S.rest("pterm", pid)
        reader = self.admission_reader
        from mesh.control.native_member_history import NativeMemberHistory
        native = self.admission_selection is not None and 'native_member_history' in self.admission_selection.ro
        admission_keys = [] if reader is None else list(reader.keys(pid, inc))

        if native:
            admission_keys.append('owner-evidence/'+pid)

        def build(tx, r, policy):
            part = r.decoded(pk, PARTICIPANT_RECORD)
            sess = r.decoded(sk, SESSION_RECORD)
            require(
                part is not None
                and part["incarnation"] == inc
                and part["status"] == "live"
                and not part["owner_eligibility"],
                D.REFUSED_ROLE,
            )
            require(sess is not None and sess["incarnation"] == inc, D.REFUSED_AUTH)
            require(native == ('native_member_history' in policy), D.REFUSED_POLICY)
            if native:
                require(type(getattr(reader, 'proven_source', None)) is NativeMemberHistory and
                        verify_capability is None, D.REFUSED_POLICY)
            if native or self.admission_settings is not None and self.admission_settings.proven_required:
                require(policy['rate_limits'] == self.admission_settings.record_cid
                        and policy['admission_policy'] == self.admission_settings.policy_name, D.REFUSED_POLICY)
                require(reader is not None, D.REFUSED_RECEIPT, 'CAS-pinned admission reader required')
                require(reader.snapshot(tx, r, pid, inc, now_ms=self.clock()).proven, D.REFUSED_RECEIPT)
            if not native:
                require(callable(verify_capability) and verify_capability(part, policy, capability_policy_digest),
                        D.REFUSED_RECEIPT)
            tx.row(pk, r.get(pk)).row(sk, r.get(sk)).lease(
                sk, int(sess["lease_id"])
            ).absent(fk).row(pt, r.get(pt))
            new = dict(part, owner_eligibility=True, term=successor(part["term"]))
            next_term = self._pterm(new, r.revision, "live", r.decoded(pt, PARTICIPANT_TERM))
            if native:
                from mesh.control.native_owner_seal import conjoin
                conjoin(reader.proven_source, tx, r, part, new, next_term, capability_policy_digest)
            tx.put(pk, PARTICIPANT_RECORD.encode(new)).put(pt, PARTICIPANT_TERM.encode(next_term))

        return self.effect(
            T.q_key("owner", pid, inc, capability_policy_digest.hex()),
            dict(pid=pid, inc=inc, capability_policy_digest=capability_policy_digest),
            [pk, sk, fk, pt, *admission_keys],
            build,
            pid=pid,
        )

    def liveness_transfer(self, *args, **kwargs):
        return T.Outcome(D.REFUSED_STATE, detail="T-10 is disabled in Stage 1")

    def _hb_reads(self, pids):
        initial = T.read(self.store, self.p, [S.rest("part", p) for p in pids])
        fences = [
            S.rest(
                "fence",
                p,
                PARTICIPANT_RECORD.decode(initial.get(S.rest("part", p)).value)[
                    "incarnation"
                ],
            )
            for p in pids
            if initial.get(S.rest("part", p))
        ]
        return T.read(
            self.store,
            self.p,
            [
                "policy",
                "lineage",
                self.leader.suffix,
                *fences,
                *[
                    k
                    for p in pids
                    for k in (
                        S.rest("part", p),
                        S.rest("sess", p),
                        S.rest("heartbeat", p),
                    )
                ],
            ],
        )

    def _live(self, tx, r, pid, inc):
        pk = S.rest("part", pid)
        sk = S.rest("sess", pid)
        relay_b = S.rest("heartbeat", pid)
        fk = S.rest("fence", pid, inc)
        part = r.decoded(pk, PARTICIPANT_RECORD)
        sess = r.decoded(sk, SESSION_RECORD)
        hb = r.decoded(relay_b, HEARTBEAT_RECEIPT)
        require(
            part is not None
            and sess is not None
            and part["status"] == "live"
            and part["incarnation"] == inc
            and sess["incarnation"] == inc,
            D.INCARNATION_STALE,
        )
        require(
            r.get(sk).lease == int(sess["lease_id"]) and r.get(fk) is None,
            D.INCARNATION_STALE,
        )
        tx.row(pk, r.get(pk)).absent(fk).row(sk, r.get(sk)).lease(
            sk, int(sess["lease_id"])
        ).row(relay_b, r.get(relay_b))
        return sess, hb

    def heartbeat_batch(self, reports, *, relay, receipt_time=None):
        require(self.admission_settings is None or not self.admission_settings.proven_required,
                D.REFUSED_STATE, 'v2 uses R1 renewal authority')
        heartbeat_ops(len(reports))
        pids = [h["participant_id"] for h in reports]
        if len(set(pids)) != len(pids):
            raise ValueError("distinct sessions required")
        now = self.clock()
        received_times = (
            {pid: now if receipt_time is None else receipt_time for pid in pids}
            if not isinstance(receipt_time, dict)
            else receipt_time
        )
        results = {}
        for attempt in range(4):
            try:
                r = self._hb_reads(pids)
                tx, policy = self.base(r)
                accepted = []
                for raw in reports:
                    pid = raw["participant_id"]
                    try:
                        received = received_times[pid]
                        require(received <= self.clock(), D.REFUSED_DEADLINE)
                        h = HEARTBEAT.validate(
                            self.heartbeat_verifier(raw)
                            if self.heartbeat_verifier
                            else raw
                        )
                        require(
                            S.binding_of(h) == S.binding_of(self.binding),
                            D.REFUSED_BINDING,
                        )
                        # Build each subject separately so one refusal adds no partial guards/writes.
                        sub = T.Txn(self.p)
                        sess, hb = self._live(sub, r, pid, h["incarnation"])
                        seq = h["sequence"]
                        ph = digest(h)
                        if (
                            seq <= sess["heartbeat_seq"]
                            and hb
                            and hb["incarnation"] == h["incarnation"]
                        ):
                            require(
                                seq != sess["heartbeat_seq"]
                                or hb["payload_hash"] == ph,
                                D.PAYLOAD_FORK,
                            )
                            results[pid] = T.Outcome(
                                D.IDEMPOTENT_REPLAY, r.revision, "OK"
                            )
                            continue
                        require(seq > sess["heartbeat_seq"], D.REFUSED_REPLAY)
                        # C-RC2-25: lost reports may precede the first committed sequence.
                        require(
                            hb is None
                            or hb["incarnation"] == h["incarnation"]
                            or seq == sess["heartbeat_seq"] + 1,
                            D.REFUSED_REPLAY,
                        )
                        age = received - h["time_unix_ms"]
                        require(
                            -self.timing["max_skew"]
                            <= age
                            <= self.timing["T_hb_max"] + self.timing["max_skew"],
                            D.REFUSED_DEADLINE,
                        )
                        progress = h["rank_progress"]
                        n = policy["rank_count"]
                        require(len(progress) == n, D.RECORD_REJECTED)
                        first = sess["heartbeat_seq"] == 0
                        require(
                            first
                            or all(
                                a >= b for a, b in zip(progress, sess["rank_progress"])
                            ),
                            D.REFUSED_STATE,
                        )
                        times = [
                            received if first or a > b else t
                            for a, b, t in zip(
                                progress,
                                sess["rank_progress"],
                                sess["rank_progress_at"],
                            )
                        ]
                        baseline = progress if first else sess["rank_baseline"]
                        training = policy["run_status"] in ("TRAINING", "DRAINING")
                        if training and not first:
                            require(
                                all(
                                    0 <= received - t <= self.timing["T_rank"]
                                    for t in times
                                ),
                                D.REFUSED_DEADLINE,
                            )
                        fresh = received + self.timing["session_ttl"]
                        new = dict(
                            sess,
                            heartbeat_seq=seq,
                            rank_progress=progress,
                            rank_baseline=baseline,
                            rank_progress_at=times,
                            training_entitled=training
                            and not first
                            and all(a > b for a, b in zip(progress, baseline)),
                            progress_vector_digest=digest(progress),
                            progress_observed_at=received,
                            fresh_until=fresh,
                            liveness_owner=relay,
                        )
                        decision = dict(
                            payload_hash=ph,
                            result="OK",
                            heartbeat_seq=seq,
                            session_lease_id=sess["lease_id"],
                            fresh_until=fresh,
                        )
                        marker = dict(
                            v=1,
                            **S.binding_of(self.binding),
                            participant_id=pid,
                            incarnation=h["incarnation"],
                            **decision,
                            decision_digest=digest(decision),
                            renewal_state="pending",
                        )
                        sub.put(
                            S.rest("sess", pid),
                            SESSION_RECORD.encode(new),
                            lease=int(sess["lease_id"]),
                        ).put(
                            S.rest("heartbeat", pid), HEARTBEAT_RECEIPT.encode(marker)
                        )
                        tx.compares.extend(sub.compares)
                        tx.success.extend(sub.success)
                        accepted.append(pid)
                    except (T.Refuse, DynError) as e:
                        results[pid] = T.Outcome(e.status, r.revision, detail=str(e))
                if not accepted:
                    return results
                self.last_op_count = tx.op_count
                with self._counters_lock:
                    self.counters["txn"] += 1
                    self.counters["txn_heartbeat"] += 1
                ok, rev, detail = T.submit_raw(self.store, tx)
                if ok:
                    for pid in accepted:
                        results[pid] = T.Outcome(D.OK, rev, "OK")
                    return results
                if ok is None:
                    # An immutable receipt is unavailable; matching in-place decisions prove each subject only.
                    after = self._hb_reads(accepted)
                    for h in reports:
                        pid = h["participant_id"]
                        if pid not in accepted:
                            continue
                        hb = after.decoded(S.rest("heartbeat", pid), HEARTBEAT_RECEIPT)
                        proved = (
                            hb is not None
                            and hb["incarnation"] == h["incarnation"]
                            and hb["heartbeat_seq"] == h["sequence"]
                            and hb["payload_hash"] == digest(h)
                        )
                        results[pid] = T.Outcome(
                            D.OK if proved else D.UNKNOWN_COMMIT,
                            after.revision,
                            detail=detail,
                        )
                    return results
            except (StoreUnavailable, StoreError) as e:
                return {
                    pid: T.Outcome(D.RETRY_UNAVAILABLE, detail=str(e)) for pid in pids
                }
        return {
            pid: T.Outcome(D.RETRY_UNAVAILABLE, detail="heartbeat contention")
            for pid in pids
        }

    def claim_renewals(self, pids):
        require(self.admission_settings is None or not self.admission_settings.proven_required,
                D.REFUSED_STATE, 'v2 excludes S1 renewal claims')
        if not pids:
            return []
        heartbeat_ops(len(pids), claim=True)
        if len(set(pids)) != len(pids):
            raise ValueError("distinct claims required")
        r = self._hb_reads(pids)
        tx, _ = self.base(r)
        claimed = []

        # [DECISION] TTL transport work is bounded independently of the unchanged
        # nine-subject claim transaction. Unavailable grants refuse that subject.
        def granted(pid):
            with self._renewal_workers:
                return read_grant(pid)

        def read_grant(pid):
            try:
                sess = r.decoded(S.rest("sess", pid), SESSION_RECORD)
                return (
                    None if sess is None else self._granted_ttl(int(sess["lease_id"]))
                )
            except (T.Refuse, DynError, StoreUnavailable, StoreError):
                return None

        with ThreadPoolExecutor(max_workers=min(32, len(pids))) as pool:
            ttls = dict(zip(pids, pool.map(granted, pids)))
        for pid in pids:
            sess = r.decoded(S.rest("sess", pid), SESSION_RECORD)
            if sess is None:
                continue
            sub = T.Txn(self.p)
            try:
                sess, hb = self._live(sub, r, pid, sess["incarnation"])
                require(
                    hb is not None
                    and hb["incarnation"] == sess["incarnation"]
                    and hb["heartbeat_seq"] == sess["heartbeat_seq"]
                    and hb["session_lease_id"] == sess["lease_id"]
                    and hb["fresh_until"] == sess["fresh_until"]
                    and hb["renewal_state"] == "pending"
                )
                ttl = ttls[pid]
                require(ttl is not None, D.REFUSED_DEADLINE)
                require(
                    self.clock() + ttl * 1000 + self.timing["max_skew"] + 1000
                    <= hb["fresh_until"],
                    D.REFUSED_DEADLINE,
                )
                sub.put(
                    S.rest("heartbeat", pid),
                    HEARTBEAT_RECEIPT.encode(dict(hb, renewal_state="claimed")),
                )
                tx.compares.extend(sub.compares)
                tx.success.extend(sub.success)
                claimed.append(pid)
                ttls[pid] = ttl
            except (T.Refuse, StoreUnavailable, StoreError):
                continue
        if not claimed:
            return []
        with self._counters_lock:
            self.counters["txn"] += 1
            self.counters["txn_claim"] += 1
        ok, _, _ = T.submit_raw(self.store, tx)
        # Ambiguous claims are never delivered: only the successful claimant owns the call.
        if ok is True:
            with self._renewal_lock:
                for pid in claimed:
                    original = r.decoded(S.rest("heartbeat", pid), HEARTBEAT_RECEIPT)
                    self._claims[pid] = (
                        dict(original, renewal_state="claimed"),
                        ttls[pid],
                    )
            return claimed
        return []

    def _session_keepalive_slot(self):
        # [DECISION] At most 150 session starts per rolling second across callers
        # on this Members instance; 1 ms conservative scheduling margin. Auth and
        # election traffic remain with their schedulers, not an AT-31 fleet seal.
        with self._keepalive_lock:
            now = time.monotonic()
            while self._keepalive_starts and now - self._keepalive_starts[0] >= 1.001:
                self._keepalive_starts.popleft()
            if len(self._keepalive_starts) >= 150:
                time.sleep(max(0, self._keepalive_starts[0] + 1.001 - now))
                now = time.monotonic()
                while (
                    self._keepalive_starts and now - self._keepalive_starts[0] >= 1.001
                ):
                    self._keepalive_starts.popleft()
            self._keepalive_starts.append(now)

    def keepalive_claimed(self, pids):
        require(self.admission_settings is None or not self.admission_settings.proven_required,
                D.REFUSED_STATE, 'v2 excludes S1 session KeepAlive')
        """Consume local one-shot tickets; deliver guarded groups concurrently."""
        with self._renewal_lock:
            tickets = [
                (pid, self._claims.pop(pid))
                for pid in dict.fromkeys(pids)
                if pid in self._claims
            ]
        if not tickets:
            return []

        def deliver(item, r):
            # Share the transport bound with claim TTL reads and other callers.
            with self._renewal_workers:
                return guarded_delivery(item, r)

        def guarded_delivery(item, r):
            pid, (ticket, ttl) = item
            try:
                tx, _ = self.base(r)
                sess, hb = self._live(tx, r, pid, ticket["incarnation"])
                require(
                    hb == ticket
                    and hb["heartbeat_seq"] == sess["heartbeat_seq"]
                    and hb["incarnation"] == sess["incarnation"]
                    and hb["session_lease_id"] == sess["lease_id"]
                    and hb["fresh_until"] == sess["fresh_until"]
                )
                require(
                    self._granted_ttl(int(sess["lease_id"])) == ttl, D.REFUSED_DEADLINE
                )
                self._session_keepalive_slot()
                # Recheck the horizon after any pacing/transport wait, immediately
                # before delivery. Every authority row comes from the same cut.
                require(
                    self.clock() + ttl * 1000 + self.timing["max_skew"] + 1000
                    <= hb["fresh_until"],
                    D.REFUSED_DEADLINE,
                )
                lead = r.get(self.leader.suffix)
                require(
                    lead is not None
                    and lead.value == self.leader.value
                    and lead.mod_revision == self.leader.leader_revision
                    and lead.lease == self.leader.lease_id,
                    D.RETRY_NOT_LEADER,
                )
                require(
                    r.decoded("lineage", S.LINEAGE_BINDING) == self.binding,
                    D.REFUSED_BINDING,
                )
                with self._counters_lock:
                    self.counters["keepalive_session"] += 1
                return self.store.lease_keepalive_once(int(sess["lease_id"])) > 0
            except (T.Refuse, DynError, StoreUnavailable, StoreError, AmbiguousCommit):
                return False

        renewed = []
        with ThreadPoolExecutor(max_workers=min(32, len(tickets))) as pool:
            # [DECISION] 3 shared Gets + 4 Gets/subject: 24 subjects cost 99,
            # within the existing 100-operation ceiling. Ticket incarnation
            # supplies the exact fence key; a changed participant fails _live.
            # Join each group before reading the next, bounding age of the cut.
            for start in range(0, len(tickets), 24):
                group = tickets[start : start + 24]
                try:
                    r = T.read(
                        self.store,
                        self.p,
                        [
                            "policy",
                            "lineage",
                            self.leader.suffix,
                            *[
                                key
                                for pid, (ticket, _) in group
                                for key in (
                                    S.rest("part", pid),
                                    S.rest("sess", pid),
                                    S.rest("heartbeat", pid),
                                    S.rest("fence", pid, ticket["incarnation"]),
                                )
                            ],
                        ],
                    )
                except (StoreUnavailable, StoreError):
                    continue
                results = list(pool.map(lambda item: deliver(item, r), group))
                renewed.extend(item[0] for item, ok in zip(group, results) if ok)
        return renewed

    def supplement_composers(self, pid, inc, seq, count):
        pk = S.rest("part", pid)
        ak = S.rest("composer", pid, inc, seq)
        pt = S.rest("pterm", pid)

        def build(tx, r, policy):
            part = r.decoded(pk, PARTICIPANT_RECORD)
            cc = r.decoded("composer/next", COMPOSER_COUNTER)
            require(
                part is not None
                and part["status"] == "live"
                and part["incarnation"] == inc,
                D.REFUSED_TERM,
            )
            base = max(int(cc["next_id"]), _learner_composer_floor(policy))
            require(
                0 < count <= policy["rank_count"] and base + count < 1 << 64,
                D.REFUSED_LIMIT,
            )
            tx.row(pk, r.get(pk)).row("composer/next", r.get("composer/next")).absent(
                ak
            )
            tx.put(
                "composer/next",
                COMPOSER_COUNTER.encode(
                    dict(cc, next_id=base + count, term=successor(cc["term"]))
                ),
            )
            tx.put(
                ak,
                COMPOSER_ALLOCATION.encode(
                    self._allocation(pid, inc, base, count, seq)
                ),
            )
            new = dict(
                part,
                composer_count=part["composer_count"] + count,
                term=successor(part["term"]),
            )
            tx.row(pt, r.get(pt)).put(pk, PARTICIPANT_RECORD.encode(new)).put(
                pt,
                PARTICIPANT_TERM.encode(
                    self._pterm(
                        new, r.revision, "live", r.decoded(pt, PARTICIPANT_TERM)
                    )
                ),
            )

        return self.effect(
            T.q_key("composer", pid, inc, seq),
            dict(pid=pid, inc=inc, seq=seq, count=count),
            [pk, ak, pt, "composer/next"],
            build,
            pid=pid,
        )

    def capacity(
        self, reservation, *, release=False, verify: Callable[[dict, dict], bool], cpu_guard=None, native_guard=None
    ):
        value = CAPACITY_RESERVATION.validate(reservation)
        pid = value["participant_id"]
        pk = S.rest("part", pid)
        ck = S.rest("capacity-counter", pid)
        rk = S.rest("capacity-reservation", pid, value["reservation_id"])
        tk = S.rest("terminal-slot", value["reservation_id"])
        if cpu_guard is not None:
            from mesh.control.services.cpu_handoff_capacity import CpuHandoffCapacityGuard
            from mesh.runtime.cpu_departure import CpuCapacityReleaseGuard
            require((type(cpu_guard) is CpuHandoffCapacityGuard and not release) or
                (type(cpu_guard) is CpuCapacityReleaseGuard and release and cpu_guard.terminal_key == tk), D.REFUSED_AUTH)
        if native_guard is not None:
            from mesh.runtime.native_retirement import NativeCapacityReleaseGuard
            require(type(native_guard) is NativeCapacityReleaseGuard and release and cpu_guard is None, D.REFUSED_AUTH)
            request = native_guard.request
            role = ('donor' if (pid, value['incarnation']) == (request['participant_id'], request['incarnation']) else
                'target' if (pid, value['incarnation']) == (request['observer_pid'], request['observer_inc']) else None)
            require(role is not None and (value['slot_kind'], value['reservation_id'], value['workflow_id'], value['block']) ==
                (role, role+'-'+request['attempt_id'], request['attempt_id'], request['block']), D.REFUSED_BINDING)

        def build(tx, r, policy):
            if cpu_guard is not None:
                cpu_guard.conjoin(tx, r, policy)
            if native_guard is not None:
                native_guard.conjoin(tx, r, policy)
            part = r.decoded(pk, PARTICIPANT_RECORD)
            counter = r.decoded(ck, CAPACITY_COUNTER)
            old = r.decoded(rk, CAPACITY_RESERVATION)
            require(
                part is not None and part["incarnation"] == value["incarnation"],
                D.REFUSED_TERM,
            )
            require(counter is not None and verify(value, policy), D.REFUSED_CAPACITY)
            field = "active_" + value["slot_kind"] + "_count"
            require(value["slot_kind"] in ("donor", "target"), D.REFUSED_ROLE)
            expected = digest(
                {
                    k: value[k]
                    for k in (
                        "participant_id",
                        "incarnation",
                        "reservation_id",
                        "slot_kind",
                        "block",
                    )
                }
            )
            require(value["capacity_proof"] == expected, D.REFUSED_DIGEST)
            if release:
                terminal = r.decoded(tk, TERMINAL_SLOT)
                require(
                    old is not None
                    and old["state"] == "RESERVED"
                    and terminal is not None,
                    D.REFUSED_RECEIPT,
                )
                require(
                    all(
                        terminal[k] == old[k]
                        for k in (
                            "participant_id",
                            "incarnation",
                            "reservation_id",
                            "workflow_id",
                        )
                    ),
                    D.REFUSED_RECEIPT,
                )
                td = digest(
                    {k: v for k, v in terminal.items() if k != "decision_digest"}
                )
                require(
                    td == terminal["decision_digest"] == value["terminal_ack_digest"]
                    and counter[field] > 0,
                    D.REFUSED_RECEIPT,
                )
                tx.row(tk, r.get(tk))
                new = dict(
                    old,
                    state="RELEASED",
                    term=successor(old["term"]),
                    terminal_ack_digest=td,
                )
                delta = -1
            else:
                require(
                    part["status"] == "live"
                    and old is None
                    and counter[field] < counter["block_limit"],
                    D.REFUSED_CAPACITY,
                )
                require(
                    value["state"] == "RESERVED"
                    and value["term"] == 1
                    and "terminal_ack_digest" not in value,
                    D.REFUSED_STATE,
                )
                new = value
                delta = 1
            tx.row(pk, r.get(pk)).row(ck, r.get(ck)).row(rk, r.get(rk))
            tx.put(rk, CAPACITY_RESERVATION.encode(new)).put(
                ck,
                CAPACITY_COUNTER.encode(
                    dict(
                        counter,
                        **{field: counter[field] + delta},
                        term=successor(counter["term"]),
                    )
                ),
            )

        return self.effect(
            T.q_key(
                "capacity",
                pid,
                value["reservation_id"],
                "release" if release else "reserve",
            ),
            value,
            [pk, ck, rk, tk, *(cpu_guard.keys() if cpu_guard is not None else ()),
                *(native_guard.keys() if native_guard is not None else ())],
            build,
            pid=pid,
        )
