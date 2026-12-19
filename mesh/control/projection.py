"""Partition-local member authorization and committed-source projections.

OPEN-Q2 amendment: six-subject cohorts have dedicated (never relay/service)
leases. Every renewal claims all current subjects under their own guards; only
definite non-delivery may release the claim for retry.
A revoke shrinks the cohort on its existing lease; it neither grants a lease
nor rewrites survivor AuthKeys.
Freshness combines T-58 source installation and T-07.F in one local transaction;
the in-place AuthRenewal is its bounded receipt (same exception as T-09).
"""

from __future__ import annotations

import os
import threading
import time
import logging
import traceback
from collections.abc import Callable
from dataclasses import dataclass
from math import ceil
from typing import Protocol

from mesh.control import members as M
from mesh.control import schema as S
from mesh.control import txn as T
from mesh.control.client import AmbiguousCommit, StoreError, StoreUnavailable
from mesh.wire import cbor, ids
from mesh.wire.stability_switches import renewal_stale_head_grace_enabled
from mesh.wire.status import DynError
from mesh.wire.status import DynStatus as D

EMPTY_CID = ids.cid(cbor.encode([]))
_LOCAL_SOURCE = object()
AUTHORIZING = ("ownership", "grants", "placement", "services")
_COHORT_RENEWAL_BACKOFF_LOGGED = False


def cohort_renewal_cadence_backoff_enabled() -> bool:
    """Kill switch for CohortRenewals cadence deferral & claimed-replay backoff (default ON)."""
    global _COHORT_RENEWAL_BACKOFF_LOGGED
    raw = os.environ.get("MESH_COHORT_RENEWAL_CADENCE_BACKOFF", "1").strip().lower()
    enabled = raw not in ("0", "false", "no", "off")
    if not _COHORT_RENEWAL_BACKOFF_LOGGED:
        _COHORT_RENEWAL_BACKOFF_LOGGED = True
        logging.getLogger(__name__).info(
            "COHORT_RENEWAL_CADENCE_BACKOFF enabled=%d env=%r", int(enabled), raw
        )
    return enabled


def _refusal_site(partition,operation,exc):
    status=getattr(exc,'status',type(exc).__name__)
    logging.getLogger(__name__).warning('%s %s refused %s at %s',partition.label,operation,
        getattr(status,'name',status),[(f.name,f.lineno) for f in traceback.extract_tb(exc.__traceback__)])
COHORT = M.record(
    "auth-cohort",
    "term:uint lease_id:tstr subjects:[tstr] state:tstr last_freshness_unix_ms:unix_ms",
)
SOURCE_COPY = M.record(
    "source-copy",
    "term:uint copy_kind:tstr source_domain:tstr source_partition:tstr source_lineage:hex32 source_generation:uint source_revision:uint decision_digest:digest payload_cid:cid payload_digest:digest dependencies:cid",
)


@dataclass(frozen=True)
class CommittedMember:
    """Authenticated source snapshot. Wire signatures can be verified by the injected validator."""

    binding: dict
    member: dict
    session: dict | None
    fence: dict | None
    revision: int
    generation: int
    role: str = "trainer"
    effect_scope: str = "participant"
    dependencies: bytes = EMPTY_CID
    _authority: object | None = None
    _snapshot: tuple = ()


class SourceValidator(Protocol):
    """Authenticate the complete source cut and verify it is still current."""

    def __call__(self, source: CommittedMember) -> bool: ...


def is_live_unfenced_member_session(
    store,
    run_id: str,
    pid: str,
    inc: int,
    *,
    clock=None,
    require_training_entitled: bool = False,
) -> bool:
    """Positively confirm from linearizable members/0 quorum that (pid, inc) has a live,
    unfenced session (and training entitlement if required).

    Fails closed (returns False) on any store error, missing row, fence, lease mismatch,
    expiry, or pending revoke. Used solely to classify an absent projected auth lease as
    RefusalReason.AUTH_LEASE_ABSENT_UNFENCED on REFUSED_AUTH replies.
    """
    now_ms = int(time.time() * 1000) if clock is None else int(clock())
    mp = S.Partition(run_id, "members")
    pk, sk, fk = S.rest("part", pid), S.rest("sess", pid), S.rest("fence", pid, inc)
    try:
        mr = T.read(store, mp, [pk, sk, fk])
        if mr.get(fk) is not None:
            return False
        part = mr.decoded(pk, M.PARTICIPANT_RECORD)
        sess = mr.decoded(sk, M.SESSION_RECORD)
        sess_row = mr.get(sk)
        if (
            part is None
            or sess is None
            or sess_row is None
            or part["participant_id"] != pid
            or part["incarnation"] != inc
            or part["status"] != "live"
            or part.get("pending_revoke_id")
        ):
            return False
        if (
            sess["participant_id"] != pid
            or sess["incarnation"] != inc
            or sess_row.lease <= 0
            or str(sess_row.lease) != sess["lease_id"]
            or sess["fresh_until"] <= now_ms
        ):
            return False
        if require_training_entitled and sess.get("training_entitled") is not True:
            return False
        return True
    except Exception:
        return False


def read_member_source(store, partition, pid, *, binding):
    """Read committed members bytes directly; hints never establish latest/negative answers."""
    row, _ = store.get(partition.key(S.rest("part", pid)))
    if row is None:
        raise T.Refuse(D.INCARNATION_STALE)
    initial = M.PARTICIPANT_RECORD.decode(row.value)
    inc = initial["incarnation"]
    r = T.read(
        store,
        partition,
        [
            "lineage",
            S.rest("part", pid),
            S.rest("sess", pid),
            S.rest("fence", pid, inc),
        ],
    )
    M.require(r.decoded("lineage", S.LINEAGE_BINDING) == binding, D.REFUSED_BINDING)
    part = r.decoded(S.rest("part", pid), M.PARTICIPANT_RECORD)
    M.require(part is not None and part["incarnation"] == inc, D.REFUSED_TERM)
    sess = r.decoded(S.rest("sess", pid), M.SESSION_RECORD)
    fence = r.decoded(S.rest("fence", pid, inc), M.FENCE_RECORD)
    M.require(
        (
            part["status"] == "live"
            and sess is not None
            and sess["incarnation"] == inc
            and fence is None
        )
        or fence is not None,
        D.REFUSED_AUTH,
    )
    if sess:
        M.require(
            r.get(S.rest("sess", pid)).lease == int(sess["lease_id"]), D.REFUSED_AUTH
        )
    source_revision = max(
        row.mod_revision
        for row in r.rows.values()
        if row is not None and row.key != partition.key("lineage")
    )
    snapshot = (
        S.LINEAGE_BINDING.encode(binding),
        M.PARTICIPANT_RECORD.encode(part),
        None if sess is None else M.SESSION_RECORD.encode(sess),
        None if fence is None else M.FENCE_RECORD.encode(fence),
        source_revision,
        part["term"],
        "trainer",
        "participant",
        EMPTY_CID,
    )
    return CommittedMember(
        binding,
        part,
        sess,
        fence,
        source_revision,
        part["term"],
        _authority=_LOCAL_SOURCE,
        _snapshot=snapshot,
    )


def freshness_ops(n, *, claim=False):
    if not 1 <= n <= 6:
        raise ValueError("auth cohort batch must contain 1..6 subjects")
    # E(4),L(1),Q(3),R(cohort)(2); per freshness src/cursor/pterm/marker R=8,
    # Z(fence)=1, auth presence+lease=2, three puts=3. V2 uses the equivalent
    # nonzero lease/presence predicate=1 and four puts (including pterm).
    # Claim: source R adds two, 12 per member.
    return (10 if claim else 11) + (12 if claim else 14) * n


def maintenance_budget(*, participants=500, relays=6, hb_seconds=5, auth_seconds=10):
    """Conservative balanced-relay maintenance bound; excludes application effects/elections."""
    n = ceil(participants / relays)
    hb = relays * ceil(n / 9) / hb_seconds
    auth = 4 * relays * ceil(n / 6) / auth_seconds
    return dict(
        txn_s=2 * hb + 2 * auth,
        heartbeat_txn_s=2 * hb,
        auth_txn_s=2 * auth,
        keepalive_session_s=participants / hb_seconds,
        keepalive_auth_s=auth,
        keepalive_total_s=participants / hb_seconds + auth,
        leases=participants + 4 * relays * ceil(n / 6),
    )


# [DECISION] Cohort rows share the dedicated auth lease; expiration removes bookkeeping
# with all cohort AuthKeys. Creation receipts use one partition scope, so regrouping
# cannot bypass N-24 by inventing a new scope for each membership combination.
class Projection:
    def __init__(
        self,
        store,
        partition,
        *,
        binding,
        leader,
        clock=None,
        max_skew=5000,
        auth_ttl_s=23,
        source_validator: SourceValidator | None = None,
        source_available: Callable[[], bool] | None = None,
        source_leader: T.ElectionGuard | None = None,
        replay_window=256,
        authenticated_plan=None,
    ):
        if partition.domain not in AUTHORIZING:
            raise ValueError("authorizing partition required")
        if not 1 <= auth_ttl_s <= 30 - max_skew // 1000 - 1:
            raise ValueError("auth TTL must fit 30s effective bound")
        self.store, self.p, self.binding, self.leader = (
            store,
            partition,
            binding,
            leader,
        )
        if leader.suffix != S.svc_key("members-proj", partition):
            raise ValueError("members-proj election required")
        self.source_leader = source_leader
        self.clock = clock or (lambda: int(time.time() * 1000))
        self.max_skew = max_skew
        self.ttl = auth_ttl_s
        self.source_validator = source_validator
        self.replay_window = replay_window
        self._policy_plan = None
        if authenticated_plan is not None:
            from .genesis import GenesisPlan
            from mesh.wire import envelope
            M.require(type(authenticated_plan) is GenesisPlan, D.REFUSED_POLICY)
            raw = bytes(authenticated_plan.run_object_env)
            run = S.RUN_OBJECTS.decode(envelope.verify('run-object', raw,
                authenticated_plan.control_service_pubkey).body_bytes)
            M.require(S.RUN_OBJECTS.encode(run) == S.RUN_OBJECTS.encode(authenticated_plan.run_object)
                and S.binding_of(run) == S.binding_of(binding), D.REFUSED_POLICY)
            # Freeze the signed identity; caller map mutations cannot alter an
            # already mounted projection's version or policy binding.
            self._policy_plan = (raw, S.RUN_OBJECTS.encode(run))

        # [DECISION] S1 colocated default; split clusters inject the authenticated source reachability check.
        def local_source_available():
            row, _ = self.store.get(
                S.Partition(self.p.run_id, "members").key("lineage")
            )
            return (
                row is not None and S.LINEAGE_BINDING.decode(row.value) == self.binding
            )

        self.source_available = source_available or local_source_available
        self.counters = {
            "txn": 0,
            "txn_effect": 0,
            "txn_freshness": 0,
            "txn_claim": 0,
            "keepalive_auth": 0,
            "keepalive_session": 0,
            "lease_grant_auth": 0,
            "renewal_head_age_deferred": 0,
            "renewal_head_age_skipped": 0,
            "renewal_head_age_grace_renewed": 0,
        }
        self.last_op_count = 0
        self.renewals = None
        self._renew_lock = threading.Lock()
        self._failed_claims = {}

    def base(self, r, *, source=False, supported_policy_versions=(1,)):
        policy = r.get("policy")
        M.require(policy is not None, D.REFUSED_POLICY)
        if self._policy_plan is not None:
            signed, raw = self._policy_plan
            run = S.RUN_OBJECTS.decode(raw)
            S.validate_policy_binding(S.POLICY_COPIES.decode(policy.value), run, signed)
            supported_policy_versions = (run['v'],)
        guard = self.source_leader if source else self.leader
        M.require(
            guard is not None
            and (not source or guard.suffix == S.svc_key("source-proj", self.p)),
            D.RETRY_NOT_LEADER,
        )
        return (
            T.Txn(self.p)
            .leader(guard, service="source-proj" if source else "members-proj")
            .lineage(self.binding)
            .policy(policy, supported_versions=supported_policy_versions)
        )

    def maintain(self, guard: T.ElectionGuard) -> list[T.Outcome]:
        """C-RC2-16: archive single-slot scopes owned by this elected service.

        members-proj owns auth-cohorts/projection.*, source-proj owns copy.*.
        The caller schedules this upkeep while holding the corresponding election.
        """
        from . import replay

        if guard.suffix == S.svc_key("members-proj", self.p):
            service = "members-proj"
            owns = lambda scope: (
                scope == "auth-cohorts" or scope.startswith("projection.")
            )
        elif guard.suffix == S.svc_key("source-proj", self.p):
            service = "source-proj"
            owns = lambda scope: scope.startswith("copy.")
        else:
            raise ValueError("members-proj or source-proj election required")
        rows, _ = self.store.range_prefix(self.p.key("replay/index/"))
        return [
            replay.archive(
                self.store,
                self.p,
                scope,
                guard=guard,
                binding=self.binding,
                live_window=self.replay_window,
                service=service,
            )
            for row in rows
            if owns(scope := row.key.rsplit("/", 1)[1])
        ]

    def _keys(self, pid, inc):
        return (
            S.rest("src", "member", pid),
            S.rest("source", "member", pid),
            S.rest("pterm", pid),
            S.rest("auth", pid, inc),
            S.rest("fence", pid, inc),
            S.rest("auth-renew", pid),
        )

    def _source(self, source, *, verify=True):
        M.require(
            S.binding_of(source.binding) == S.binding_of(self.binding),
            D.REFUSED_BINDING,
        )
        if verify and self.source_validator:
            M.require(self.source_validator(source), D.REFUSED_RECEIPT)
        elif verify:
            snapshot = (
                S.LINEAGE_BINDING.encode(source.binding),
                M.PARTICIPANT_RECORD.encode(source.member),
                None
                if source.session is None
                else M.SESSION_RECORD.encode(source.session),
                None if source.fence is None else M.FENCE_RECORD.encode(source.fence),
                source.revision,
                source.generation,
                source.role,
                source.effect_scope,
                source.dependencies,
            )
            M.require(
                source._authority is _LOCAL_SOURCE and snapshot == source._snapshot,
                D.REFUSED_RECEIPT,
                "source must come from an authenticated committed read or validator",
            )
            current = read_member_source(
                self.store,
                S.Partition(self.p.run_id, "members"),
                source.member["participant_id"],
                binding=self.binding,
            )
            M.require(
                source._snapshot == current._snapshot,
                D.REFUSED_PREDECESSOR,
                "source snapshot is no longer current",
            )
        part = M.PARTICIPANT_RECORD.validate(source.member)
        sess = (
            None
            if source.session is None
            else M.SESSION_RECORD.validate(source.session)
        )
        fence = None if source.fence is None else M.FENCE_RECORD.validate(source.fence)
        M.require(
            source.revision > 0 and source.generation >= part["term"],
            D.REFUSED_PREDECESSOR,
        )
        if fence:
            M.require(
                fence["participant_id"] == part["participant_id"]
                and fence["incarnation"] == part["incarnation"],
                D.REFUSED_DIGEST,
            )
            value = fence
            status = "fenced"
        else:
            M.require(
                part["status"] == "live"
                and sess is not None
                and sess["incarnation"] == part["incarnation"]
                and sess["participant_id"] == part["participant_id"],
                D.REFUSED_AUTH,
            )
            value = part
            status = "live"
        src = dict(
            v=1,
            term=1,
            participant_id=part["participant_id"],
            incarnation=part["incarnation"],
            participant_term=part["term"],
            status=status,
            source_generation=source.generation,
            source_revision=source.revision,
            source_digest=M.digest(cbor.encode(value)),
            session_digest=M.digest({} if sess is None else sess),
            heartbeat_seq=0 if sess is None else sess["heartbeat_seq"],
            fresh_until=0 if sess is None else sess["fresh_until"],
            role=source.role,
            effect_scope=source.effect_scope,
        )
        if fence:
            src.update(fence_digest=M.digest(fence), revoke_id=fence["revoke_id"])
        return M.SOURCE_MEMBER.validate(src)

    def _cursor(self, source, src, *, old=None, lease_generation=0):
        floor = max(source.generation, 0 if old is None else old["floor_generation"])
        return dict(
            v=1,
            term=1 if old is None else M.successor(old["term"]),
            source_partition="0",
            source_lineage=self.binding["lineage_id"],
            source_generation=source.generation,
            source_revision=source.revision,
            source_digest=src["source_digest"],
            floor_generation=floor,
            heartbeat_seq=src["heartbeat_seq"],
            fresh_until=src["fresh_until"],
            dependencies=source.dependencies,
            lease_generation=lease_generation
            if old is None
            else max(lease_generation, old["lease_generation"]),
        )

    def effect(self, q, payload, keys, builder, *, scope, source=False, supported_policy_versions=(1,)):
        index = S.rest("replay", "index", scope)
        ph = M.digest(payload)

        def build(r):
            tx = self.base(r, source=source, supported_policy_versions=supported_policy_versions)
            builder(tx, r)
            tx.charge_replay(
                scope,
                r.get(index),
                live_window=self.replay_window,
                source_lineage=self.binding["lineage_id"],
            )
            tx.receipt(q, ph, "OK", self.binding)
            tx.check_budget()
            self.last_op_count = tx.op_count
            self.counters["txn"] += 1
            self.counters["txn_effect"] += 1
            return tx

        return T.commit(
            self.store,
            self.p,
            q=q,
            phash=ph,
            read_suffixes=["policy", index, *keys],
            build=build,
        )

    def import_member(self, source: CommittedMember):
        try:
            src = self._source(source, verify=False)
        except (T.Refuse, DynError) as e:
            return T.Outcome(e.status)
        except (StoreUnavailable, StoreError) as e:
            return T.Outcome(D.RETRY_UNAVAILABLE, detail=str(e))
        pid = src["participant_id"]
        inc = src["incarnation"]
        keys = self._keys(pid, inc)
        sk, ck, pt, ak, fk, mk = keys

        def build(tx, r):
            # Receipt lookup precedes mutable source authority checks.
            try:
                self._source(source)
            except (StoreUnavailable, StoreError) as exc:
                raise T.Refuse(D.RETRY_UNAVAILABLE, str(exc)) from exc
            old = r.decoded(sk, M.SOURCE_MEMBER)
            cursor = r.decoded(ck, M.PROJECTION_CURSOR)
            self._monotone(source, src, old, cursor)
            tx.row(sk, r.get(sk)).row(ck, r.get(ck))
            if old:
                src["term"] = M.successor(old["term"])
            tx.put(sk, M.SOURCE_MEMBER.encode(src)).put(
                ck, M.PROJECTION_CURSOR.encode(self._cursor(source, src, old=cursor))
            )

        return self.effect(
            T.q_key("source", pid, source.generation, source.revision),
            dict(source=src, dependencies=source.dependencies),
            [sk, ck],
            build,
            scope="projection." + pid,
        )

    def _monotone(self, source, src, old, cursor):
        if cursor:
            M.require(
                cursor["source_lineage"] == self.binding["lineage_id"],
                D.REFUSED_BINDING,
            )
            M.require(
                source.generation >= cursor["floor_generation"]
                and source.revision > cursor["source_revision"],
                D.REFUSED_PREDECESSOR,
            )
        if old:
            M.require(
                source.generation >= old["source_generation"]
                and source.revision > old["source_revision"],
                D.REFUSED_PREDECESSOR,
            )
            M.require(
                src["incarnation"] >= old["incarnation"]
                and src["participant_term"] >= old["participant_term"],
                D.REFUSED_TERM,
            )

    def _horizon(self, until):
        return self.clock() + self.ttl * 1000 + self.max_skew + 1000 <= until

    def create(self, pid):
        """T-07.C with a previously imported SourceMember; singleton dedicated cohort."""
        row, _ = self.store.get(self.p.key(S.rest("src", "member", pid)))
        if row is None:
            return T.Outcome(D.REFUSED_AUTH)
        src = M.SOURCE_MEMBER.decode(row.value)
        keys = self._keys(pid, src["incarnation"])
        sk, ck, pt, ak, fk, mk = keys
        q = T.q_key("auth", pid, src["incarnation"], src["source_generation"])

        def build(tx, r):
            current = r.decoded(sk, M.SOURCE_MEMBER)
            cursor = r.decoded(ck, M.PROJECTION_CURSOR)
            M.require(
                current is not None
                and cursor is not None
                and current["status"] == "live"
                and current["source_generation"] >= cursor["floor_generation"]
                and current["source_digest"] == cursor["source_digest"],
                D.REFUSED_AUTH,
            )
            M.require(self._horizon(current["fresh_until"]), D.REFUSED_DEADLINE)
            lid, _ = self.store.lease_grant(self.ttl)
            self.counters["lease_grant_auth"] += 1
            cohortkey = S.rest("auth-cohort", lid)
            oldpt = r.decoded(pt, M.PARTICIPANT_TERM)
            if oldpt:
                M.require(
                    current["incarnation"] >= oldpt["incarnation"]
                    and current["participant_term"] >= oldpt["participant_term"],
                    D.REFUSED_TERM,
                )
            tx.row(sk, r.get(sk)).row(ck, r.get(ck)).row(pt, r.get(pt)).absent(
                fk
            ).absent(ak).absent(cohortkey)
            tx.put(pt, M.PARTICIPANT_TERM.encode(self._pterm(current, oldpt))).put(
                ak, M.AUTH_KEY.encode(self._auth(current, lid)), lease=lid
            )
            tx.put(
                ck,
                M.PROJECTION_CURSOR.encode(
                    dict(
                        cursor,
                        term=M.successor(cursor["term"]),
                        lease_generation=M.successor(cursor["lease_generation"]),
                    )
                ),
            )
            tx.put(
                cohortkey,
                COHORT.encode(
                    dict(
                        v=1,
                        term=1,
                        lease_id=str(lid),
                        subjects=[pid],
                        state="LIVE",
                        last_freshness_unix_ms=self.clock(),
                    )
                ),
                lease=lid,
            )

        outcome = self.effect(
            q,
            dict(
                pid=pid,
                inc=src["incarnation"],
                source_generation=src["source_generation"],
            ),
            keys,
            build,
            scope="projection." + pid,
        )
        self._schedule_created(outcome, pid, src["incarnation"])
        return outcome

    def _schedule_created(self, outcome, pid, incarnation):
        if self.renewals is not None and outcome.status in (D.OK, D.IDEMPOTENT_REPLAY):
            try:
                row, _ = self.store.get(self.p.key(S.rest("auth", pid, incarnation)))
                if row is not None:
                    self.renewals.register(row.lease)
            except (StoreUnavailable, StoreError, AmbiguousCommit):
                # The creation already committed. Recover discovery separately
                # and let the caller register the remaining subjects.
                self.renewals.request_scan()

    def start_renewals(self):
        """Start independent maintenance while this members-proj election is held."""
        scheduler = CohortRenewals(self)
        try:
            return scheduler.start()
        except Exception:
            scheduler.stop()
            raise

    def _pterm(self, src, old):
        return dict(
            v=1,
            participant_id=src["participant_id"],
            incarnation=src["incarnation"],
            participant_term=src["participant_term"],
            term=1 if old is None else M.successor(old["term"]),
            status="live" if src["status"] == "live" else "revoked",
            source_generation=src["source_generation"],
            source_revision=src["source_revision"],
            source_digest=src["source_digest"],
            role=src["role"],
            effect_scope=src["effect_scope"],
        )

    def _auth(self, src, lid):
        return dict(
            v=1,
            participant_id=src["participant_id"],
            incarnation=src["incarnation"],
            participant_term=src["participant_term"],
            lease_id=str(lid),
            source_rev=src["source_generation"],
        )

    def create_cohort(self, sources, *, replace_lease_id=None):
        """T-58+T-07.C, atomic source installs and auth creates, bounded six subjects."""
        freshness_ops(len(sources))
        pids = [s.member["participant_id"] for s in sources]
        if len(set(pids)) != len(pids):
            raise ValueError("duplicate cohort subject")
        try:
            values = [self._source(s, verify=False) for s in sources]
        except (T.Refuse, DynError) as e:
            return T.Outcome(e.status)
        except (StoreUnavailable, StoreError) as e:
            return T.Outcome(D.RETRY_UNAVAILABLE, detail=str(e))
        payload = dict(
            subjects=values,
            dependencies=[s.dependencies for s in sources],
            replace_lease_id=replace_lease_id or 0,
        )
        q = T.q_key("cohort", M.digest(payload).hex())
        keys = [
            k
            for s in sources
            for k in self._keys(s.member["participant_id"], s.member["incarnation"])
        ]

        old_cohortkey = (
            None
            if replace_lease_id is None
            else S.rest("auth-cohort", replace_lease_id)
        )
        if old_cohortkey:
            keys.append(old_cohortkey)

        def build(tx, r):
            # C-RC2-16: a committed retry survives source changes.
            try:
                for source in sources:
                    self._source(source)
            except (StoreUnavailable, StoreError) as exc:
                raise T.Refuse(D.RETRY_UNAVAILABLE, str(exc)) from exc
            if old_cohortkey:
                old_cohort = r.decoded(old_cohortkey, COHORT)
                M.require(
                    old_cohort is not None
                    and old_cohort["state"] == "LIVE"
                    and old_cohort["subjects"] == sorted(pids),
                    D.REFUSED_AUTH,
                )
                changed = any(
                    (
                        oldpt := r.decoded(
                            self._keys(v["participant_id"], v["incarnation"])[2],
                            M.PARTICIPANT_TERM,
                        )
                    )
                    is not None
                    and (
                        v["participant_term"] > oldpt["participant_term"]
                        or v["incarnation"] > oldpt["incarnation"]
                    )
                    for v in values
                )
                M.require(
                    changed,
                    D.REFUSED_REPLAY,
                    "cohort replacement requires a new authorization term",
                )
                tx.row(old_cohortkey, r.get(old_cohortkey))
            changed_pids = [
                v["participant_id"]
                for v in values
                if replace_lease_id is None
                or (
                    (
                        oldpt := r.decoded(
                            self._keys(v["participant_id"], v["incarnation"])[2],
                            M.PARTICIPANT_TERM,
                        )
                    )
                    is not None
                    and (
                        v["participant_term"] > oldpt["participant_term"]
                        or v["incarnation"] > oldpt["incarnation"]
                    )
                )
            ]
            unchanged_pids = sorted(set(pids) - set(changed_pids))
            if old_cohortkey:
                if unchanged_pids:
                    tx.put(
                        old_cohortkey,
                        COHORT.encode(
                            dict(
                                old_cohort,
                                term=M.successor(old_cohort["term"]),
                                subjects=unchanged_pids,
                            )
                        ),
                        lease=replace_lease_id,
                    )
                else:
                    tx.delete(old_cohortkey)
            M.require(
                all(
                    v["status"] == "live" and self._horizon(v["fresh_until"])
                    for v in values
                ),
                D.REFUSED_AUTH,
            )
            lid, _ = self.store.lease_grant(self.ttl)
            self.counters["lease_grant_auth"] += 1
            cohortkey = S.rest("auth-cohort", lid)
            tx.absent(cohortkey)
            for source, src in zip(sources, values):
                pid = src["participant_id"]
                sk, ck, pt, ak, fk, mk = self._keys(pid, src["incarnation"])
                old = r.decoded(sk, M.SOURCE_MEMBER)
                cursor = r.decoded(ck, M.PROJECTION_CURSOR)
                oldpt = r.decoded(pt, M.PARTICIPANT_TERM)
                identical = old is not None and all(
                    old.get(k) == v for k, v in src.items() if k != "term"
                )
                if not (replace_lease_id is not None and identical):
                    self._monotone(source, src, old, cursor)
                if old:
                    src = dict(
                        src, term=old["term"] if identical else M.successor(old["term"])
                    )
                if oldpt:
                    M.require(
                        src["incarnation"] >= oldpt["incarnation"]
                        and src["participant_term"] >= oldpt["participant_term"],
                        D.REFUSED_TERM,
                    )
                tx.row(sk, r.get(sk)).row(ck, r.get(ck)).row(pt, r.get(pt)).absent(fk)
                if replace_lease_id is None:
                    tx.absent(ak)
                else:
                    M.require(
                        r.get(ak) is not None and r.get(ak).lease == replace_lease_id,
                        D.REFUSED_AUTH,
                    )
                    tx.row(ak, r.get(ak))
                if pid not in changed_pids:
                    # [DECISION] Unchanged peers retain exact AuthKey bytes, lease and expiry.
                    continue
                tx.put(sk, M.SOURCE_MEMBER.encode(src)).put(
                    ck,
                    M.PROJECTION_CURSOR.encode(
                        self._cursor(
                            source,
                            src,
                            old=cursor,
                            lease_generation=1
                            if cursor is None
                            else M.successor(cursor["lease_generation"]),
                        )
                    ),
                )
                tx.put(pt, M.PARTICIPANT_TERM.encode(self._pterm(src, oldpt))).put(
                    ak, M.AUTH_KEY.encode(self._auth(src, lid)), lease=lid
                )
            tx.put(
                cohortkey,
                COHORT.encode(
                    dict(
                        v=1,
                        term=1,
                        lease_id=str(lid),
                        subjects=sorted(changed_pids),
                        state="LIVE",
                        last_freshness_unix_ms=self.clock(),
                    )
                ),
                lease=lid,
            )

        outcome = self.effect(q, payload, keys, build, scope="auth-cohorts")
        for pid, value in zip(pids, values):
            self._schedule_created(outcome, pid, value["incarnation"])
        return outcome

    def split_cohort_subject(self, source, *, from_lease_id: int):
        """Atomically move one live subject out of a multi-subject cohort onto its own lease.

        Preserves continuous authorization for both the moved subject and all remaining
        siblings in the source cohort (AuthKey is replaced in place, never absent).
        Enforces the exact same source verification, liveness, fence-absence, and
        freshness-horizon invariants as ``create_cohort``.
        """
        pid = source.member["participant_id"]
        try:
            src_val = self._source(source, verify=False)
        except (T.Refuse, DynError) as e:
            return T.Outcome(e.status)
        except (StoreUnavailable, StoreError) as e:
            return T.Outcome(D.RETRY_UNAVAILABLE, detail=str(e))
        payload = dict(
            subject=src_val,
            dependencies=source.dependencies,
            split_from_lease_id=int(from_lease_id),
        )
        q = T.q_key("cohort-split", M.digest(payload).hex())
        old_cohortkey = S.rest("auth-cohort", int(from_lease_id))
        keys = [*self._keys(pid, src_val["incarnation"]), old_cohortkey]

        def build(tx, r):
            try:
                self._source(source)
            except (StoreUnavailable, StoreError) as exc:
                raise T.Refuse(D.RETRY_UNAVAILABLE, str(exc)) from exc
            old_cohort = r.decoded(old_cohortkey, COHORT)
            M.require(
                old_cohort is not None
                and old_cohort["state"] == "LIVE"
                and pid in old_cohort["subjects"]
                and len(old_cohort["subjects"]) > 1,
                D.REFUSED_AUTH,
            )
            remaining = [p for p in old_cohort["subjects"] if p != pid]
            sk, ck, pt, ak, fk, mk = self._keys(pid, src_val["incarnation"])
            self._live(r, src_val, sk, ck, pt, ak, fk, int(from_lease_id))
            M.require(
                src_val["status"] == "live" and self._horizon(src_val["fresh_until"]),
                D.REFUSED_AUTH,
            )
            old = r.decoded(sk, M.SOURCE_MEMBER)
            cursor = r.decoded(ck, M.PROJECTION_CURSOR)
            oldpt = r.decoded(pt, M.PARTICIPANT_TERM)
            identical = old is not None and all(
                old.get(k) == v for k, v in src_val.items() if k != "term"
            )
            if not identical:
                self._monotone(source, src_val, old, cursor)
            src = dict(
                src_val,
                term=old["term"] if identical else M.successor(old["term"]),
            )
            marker_row = r.get(mk)
            if marker_row is not None:
                marker = r.decoded(mk, M.AUTH_RENEWAL)
                M.require(
                    marker is not None and marker["renewal_state"] == "claimed",
                    D.REFUSED_STATE,
                )
            lid, _ = self.store.lease_grant(self.ttl)
            self.counters["lease_grant_auth"] += 1
            new_cohortkey = S.rest("auth-cohort", lid)
            tx.row(old_cohortkey, r.get(old_cohortkey))
            tx.row(sk, r.get(sk)).row(ck, r.get(ck)).row(pt, r.get(pt)).row(ak, r.get(ak)).absent(fk)
            tx.absent(new_cohortkey)
            if marker_row is not None:
                tx.row(mk, marker_row).delete(mk)
            else:
                tx.absent(mk)
            tx.put(
                old_cohortkey,
                COHORT.encode(
                    dict(
                        old_cohort,
                        term=M.successor(old_cohort["term"]),
                        subjects=remaining,
                    )
                ),
                lease=int(from_lease_id),
            )
            tx.put(sk, M.SOURCE_MEMBER.encode(src)).put(
                ck,
                M.PROJECTION_CURSOR.encode(
                    self._cursor(
                        source,
                        src,
                        old=cursor,
                        lease_generation=M.successor(cursor["lease_generation"]),
                    )
                ),
            )
            tx.put(pt, M.PARTICIPANT_TERM.encode(self._pterm(src, oldpt))).put(
                ak, M.AUTH_KEY.encode(self._auth(src, lid)), lease=lid
            )
            tx.put(
                new_cohortkey,
                COHORT.encode(
                    dict(
                        v=1,
                        term=1,
                        lease_id=str(lid),
                        subjects=[pid],
                        state="LIVE",
                        last_freshness_unix_ms=self.clock(),
                    )
                ),
                lease=lid,
            )

        outcome = self.effect(q, payload, keys, build, scope="auth-cohorts")
        self._schedule_created(outcome, pid, src_val["incarnation"])
        return outcome

    def freshness_batch(self, sources):
        """T-07.F+T-58 committed source import. No replay may mint a renewal marker."""
        freshness_ops(len(sources))
        try:
            values = [self._source(s) for s in sources]
        except (T.Refuse, DynError) as e:
            _refusal_site(self.p,'freshness-source',e)
            return T.Outcome(e.status)
        except (StoreUnavailable, StoreError) as e:
            return T.Outcome(D.RETRY_UNAVAILABLE, detail=str(e))
        pids = [v["participant_id"] for v in values]
        if len(set(pids)) != len(pids):
            raise ValueError("distinct auth subjects required")
        keys = [
            k for v in values for k in self._keys(v["participant_id"], v["incarnation"])
        ]
        try:
            initial = T.read(self.store, self.p, keys)
            leases = {
                initial.get(self._keys(v["participant_id"], v["incarnation"])[3]).lease
                for v in values
                if initial.get(self._keys(v["participant_id"], v["incarnation"])[3])
            }
            M.require(len(leases) == 1, D.REFUSED_AUTH)
            lid = leases.pop()
            cohortkey = S.rest("auth-cohort", lid)
            r = T.read(self.store, self.p, ["policy", cohortkey, *keys])
            tx = self.base(r)
            v2 = r.decoded("policy", S.POLICY_COPIES)["v"] == 2
            cohort = r.decoded(cohortkey, COHORT)
            M.require(
                cohort is not None
                and cohort["state"] == "LIVE"
                and sorted(pids) == cohort["subjects"],
                D.REFUSED_AUTH,
            )
            tx.row(cohortkey, r.get(cohortkey))
            replay = 0
            for source, src in zip(sources, values):
                pid = src["participant_id"]
                sk, ck, pt, ak, fk, mk = self._keys(pid, src["incarnation"])
                old = r.decoded(sk, M.SOURCE_MEMBER)
                cursor = r.decoded(ck, M.PROJECTION_CURSOR)
                marker = r.decoded(mk, M.AUTH_RENEWAL)
                self._live(r, src, sk, ck, pt, ak, fk, lid)
                payload = {
                    k: src[k]
                    for k in (
                        "participant_id",
                        "incarnation",
                        "participant_term",
                        "heartbeat_seq",
                        "source_generation",
                        "fresh_until",
                    )
                }
                payload["lease_id"] = str(lid)
                ph = M.digest(payload)
                if (
                    marker
                    and marker["incarnation"] == src["incarnation"]
                    and src["heartbeat_seq"] <= marker["heartbeat_seq"]
                ):
                    M.require(
                        src["heartbeat_seq"] != marker["heartbeat_seq"]
                        or marker["payload_hash"] == ph,
                        D.PAYLOAD_FORK,
                    )
                    replay += 1
                    continue
                M.require(
                    src["heartbeat_seq"] > cursor["heartbeat_seq"]
                    and self._horizon(src["fresh_until"]),
                    D.REFUSED_DEADLINE,
                )
                self._monotone(source, src, old, cursor)
                tx.row(sk, r.get(sk)).row(ck, r.get(ck)).row(pt, r.get(pt)).absent(
                    fk
                )
                if v2:
                    tx.present(ak, lease_id=lid)
                else:
                    tx.present(ak).lease(ak, lid)
                tx.row(mk, r.get(mk))
                src = dict(src, term=M.successor(old["term"]))
                tx.put(sk, M.SOURCE_MEMBER.encode(src)).put(
                    ck,
                    M.PROJECTION_CURSOR.encode(self._cursor(source, src, old=cursor)),
                )
                if v2:
                    # V2 effects require exact current source provenance. Keep
                    # the semantic participant term and its existing auth lease;
                    # advance only this compared row and its source reference.
                    tx.put(pt, M.PARTICIPANT_TERM.encode(self._pterm(
                        src, r.decoded(pt, M.PARTICIPANT_TERM))))
                tx.put(
                    mk,
                    M.AUTH_RENEWAL.encode(
                        dict(
                            v=1,
                            **S.binding_of(self.binding),
                            **payload,
                            payload_hash=ph,
                            result="OK",
                            decision_digest=M.digest(
                                dict(payload_hash=ph, result="OK")
                            ),
                            renewal_state="pending",
                        )
                    ),
                )
            if replay:
                # [DECISION] Cohort renewal is all-subject or none: mixed replay is not a new permit.
                M.require(replay == len(values), D.REFUSED_REPLAY)
                return T.Outcome(D.IDEMPOTENT_REPLAY, r.revision, "OK")
            # [DECISION] The local cohort timestamp enforces 10s between grants/freshness decisions.
            # Membership-only changes preserve it, so churn cannot bypass the cadence.
            now = self.clock()
            M.require(
                now - cohort["last_freshness_unix_ms"] >= 10000, D.REFUSED_DEADLINE
            )
            tx.put(
                cohortkey,
                COHORT.encode(
                    dict(
                        cohort,
                        term=M.successor(cohort["term"]),
                        last_freshness_unix_ms=now,
                    )
                ),
                lease=lid,
            )
            self.last_op_count = tx.op_count
            self.counters["txn"] += 1
            self.counters["txn_freshness"] += 1
            ok, rev, detail = T.submit_raw(self.store, tx)
            if ok is None:
                after = T.read(
                    self.store,
                    self.p,
                    [
                        self._keys(v["participant_id"], v["incarnation"])[5]
                        for v in values
                    ],
                )
                proved = all(
                    (
                        marker := after.decoded(
                            self._keys(v["participant_id"], v["incarnation"])[5],
                            M.AUTH_RENEWAL,
                        )
                    )
                    is not None
                    and marker["heartbeat_seq"] == v["heartbeat_seq"]
                    and marker["incarnation"] == v["incarnation"]
                    and marker["fresh_until"] == v["fresh_until"]
                    for v in values
                )
                return T.Outcome(
                    D.OK if proved else D.UNKNOWN_COMMIT, after.revision, detail=detail
                )
            return T.Outcome(D.OK if ok else D.RETRY_UNAVAILABLE, rev)
        except (T.Refuse, DynError) as e:
            _refusal_site(self.p,'freshness',e)
            return T.Outcome(e.status, detail=str(e))
        except (StoreUnavailable, StoreError) as e:
            return T.Outcome(D.RETRY_UNAVAILABLE, detail=str(e))

    def _live(self, r, src, sk, ck, pt, ak, fk, lid):
        old = r.decoded(sk, M.SOURCE_MEMBER)
        cursor = r.decoded(ck, M.PROJECTION_CURSOR)
        pterm = r.decoded(pt, M.PARTICIPANT_TERM)
        auth = r.decoded(ak, M.AUTH_KEY)
        M.require(
            old is not None
            and cursor is not None
            and pterm is not None
            and auth is not None
            and r.get(fk) is None,
            D.REFUSED_AUTH,
        )
        M.require(
            src["status"] == "live"
            and old["status"] == "live"
            and pterm["status"] == "live"
            and src["incarnation"] == old["incarnation"] == pterm["incarnation"]
            and src["participant_term"]
            == old["participant_term"]
            == pterm["participant_term"]
            == auth["participant_term"],
            D.REFUSED_TERM,
        )
        M.require(
            src["source_generation"] >= cursor["floor_generation"]
            and r.get(ak).lease == lid
            and auth["lease_id"] == str(lid),
            D.REFUSED_AUTH,
        )

    def renew_cohort(self, lease_id):
        """One-shot delivery; definite failed delivery may release its exact claim."""
        with self._renew_lock:
            failed = self._failed_claims.get(lease_id)
            if failed is not None:
                released = self._release_failed_claim(*failed)
                if released is not True:
                    return False
                self._failed_claims.pop(lease_id, None)
            try:
                return self._renew_cohort(lease_id)
            except (T.Refuse, DynError, StoreUnavailable, StoreError, AmbiguousCommit):
                return False

    def _renew_cohort(self, lease_id):
        claimed = False
        cohortkey = S.rest("auth-cohort", lease_id)
        row, _ = self.store.get(self.p.key(cohortkey))
        if row is None:
            return False
        cohort = COHORT.decode(row.value)
        pids = cohort["subjects"]
        if cohort["state"] != "LIVE" or not pids:
            return False
        # Dynamic auth incarnations are obtained from the live pterm then pinned in the claim.
        terms = T.read(self.store, self.p, [S.rest("pterm", p) for p in pids])
        incs = {
            p: terms.decoded(S.rest("pterm", p), M.PARTICIPANT_TERM)["incarnation"]
            for p in pids
            if terms.get(S.rest("pterm", p))
        }
        if len(incs) != len(pids):
            return False
        keys = [k for p in pids for k in self._keys(p, incs[p])]
        try:
            r = T.read(self.store, self.p, ["policy", cohortkey, *keys])
            tx = self.base(r)
            current = r.decoded(cohortkey, COHORT)
            M.require(current == cohort, D.REFUSED_STATE)
            tx.row(cohortkey, r.get(cohortkey))
            markers = []
            for pid in pids:
                sk, ck, pt, ak, fk, mk = self._keys(pid, incs[pid])
                src = r.decoded(sk, M.SOURCE_MEMBER)
                marker = r.decoded(mk, M.AUTH_RENEWAL)
                cursor = r.decoded(ck, M.PROJECTION_CURSOR)
                M.require(
                    src is not None and marker is not None and cursor is not None,
                    D.REFUSED_AUTH,
                )
                self._live(r, src, sk, ck, pt, ak, fk, lease_id)
                M.require(
                    marker["renewal_state"] == "pending"
                    and marker["lease_id"] == str(lease_id)
                    and marker["incarnation"] == incs[pid]
                    and marker["participant_term"] == src["participant_term"]
                    and marker["heartbeat_seq"] == cursor["heartbeat_seq"]
                    and marker["source_generation"] == cursor["source_generation"]
                    and marker["fresh_until"] == cursor["fresh_until"]
                    and self._horizon(marker["fresh_until"]),
                    D.REFUSED_DEADLINE,
                )
                tx.row(sk, r.get(sk)).row(mk, r.get(mk)).row(ck, r.get(ck)).row(
                    pt, r.get(pt)
                ).absent(fk).present(ak).lease(ak, lease_id)
                tx.put(mk, M.AUTH_RENEWAL.encode(dict(marker, renewal_state="claimed")))
                markers.append(marker)
            M.require(self.source_available(), D.RETRY_UNAVAILABLE)
            self.counters["txn"] += 1
            self.counters["txn_claim"] += 1
            self.last_op_count = tx.op_count
            ok, _, _ = T.submit_raw(self.store, tx)
            if ok is None:
                failed = (r, cohortkey, pids, incs, markers, lease_id)
                try:
                    resolved = T.read(
                        self.store, self.p, [self._keys(p, incs[p])[-1] for p in pids]
                    )
                    values = [resolved.get(self._keys(p, incs[p])[-1]) for p in pids]
                    if all(
                        value is not None
                        and value.value == M.AUTH_RENEWAL.encode(marker)
                        for value, marker in zip(values, markers)
                    ):
                        return False
                    if not all(
                        value is not None
                        and value.value
                        == M.AUTH_RENEWAL.encode(dict(marker, renewal_state="claimed"))
                        for value, marker in zip(values, markers)
                    ):
                        self._failed_claims[lease_id] = failed
                        return False
                except (
                    T.Refuse,
                    DynError,
                    StoreUnavailable,
                    StoreError,
                    AmbiguousCommit,
                ):
                    self._failed_claims[lease_id] = failed
                    return False
                # Proven claimed bytes resolve the lost claim response. No
                # delivery occurred yet; the complete post-check still applies.
                ok = True
            if ok is not True:
                return False
            claimed = True
            # One linearizable read rechecks the election, cohort, all incarnations and permits.
            after = T.read(self.store, self.p, [self.leader.suffix, cohortkey, *keys])
            lead = after.get(self.leader.suffix)
            M.require(
                lead is not None
                and lead.mod_revision == self.leader.leader_revision
                and lead.value == self.leader.value
                and lead.lease == self.leader.lease_id,
                D.RETRY_NOT_LEADER,
            )
            M.require(
                after.get(cohortkey) is not None
                and after.get(cohortkey).value == row.value,
                D.REFUSED_STATE,
            )
            for pid, marker in zip(pids, markers):
                sk, ck, pt, ak, fk, mk = self._keys(pid, incs[pid])
                src = after.decoded(sk, M.SOURCE_MEMBER)
                self._live(after, src, sk, ck, pt, ak, fk, lease_id)
                new = after.decoded(mk, M.AUTH_RENEWAL)
                M.require(
                    new == dict(marker, renewal_state="claimed")
                    and self._horizon(marker["fresh_until"]),
                    D.REFUSED_DEADLINE,
                )
            M.require(
                self.source_available()
                and all(self._horizon(marker["fresh_until"]) for marker in markers),
                D.RETRY_UNAVAILABLE,
            )
            self.counters["keepalive_auth"] += 1
            if self.store.lease_keepalive_once(lease_id) > 0:
                return True
        except AmbiguousCommit:
            # A3-04a: an unknown auth delivery remains terminal; it cannot be retried.
            return False
        except (T.Refuse, DynError, StoreUnavailable, StoreError) as exc:
            _refusal_site(self.p,'cohort-renewal',exc)
        if claimed:
            failed = (r, cohortkey, pids, incs, markers, lease_id)
            self._failed_claims[lease_id] = failed
            if self._release_failed_claim(*failed) is True:
                self._failed_claims.pop(lease_id, None)
        return False

    def _release_failed_claim(self, original, cohortkey, pids, incs, markers, lid):
        # C-RC2-22: definite non-delivery may release the same permit
        # after T-08 shrinks the cohort. Pin the current complete authority cut;
        # successful/ambiguous KeepAlive never enters this recovery path.
        keys = [k for p in pids for k in self._keys(p, incs[p])]
        try:
            r = T.read(self.store, self.p, ["policy", cohortkey, *keys])
            remaining = [
                (pid, marker)
                for pid, marker in zip(pids, markers)
                if r.get(self._keys(pid, incs[pid])[-1]) is not None
                and r.get(self._keys(pid, incs[pid])[-1]).value
                == M.AUTH_RENEWAL.encode(dict(marker, renewal_state="claimed"))
            ]
            # Only a committed release or proof that every saved claim is gone
            # or replaced allows the caller to forget known non-delivery.
            if not remaining:
                return True
            tx = self.base(r)
            cohort = r.decoded(cohortkey, COHORT)
            tx.row(cohortkey, r.get(cohortkey))
            for pid, marker in remaining:
                sk, ck, pt, ak, fk, mk = self._keys(pid, incs[pid])
                tx.row(mk, r.get(mk))
                in_cohort = (
                    cohort is not None
                    and cohort["state"] == "LIVE"
                    and cohort["lease_id"] == str(lid)
                    and r.get(cohortkey).lease == lid
                    and pid in cohort["subjects"]
                )
                authrow = r.get(ak)
                if authrow is None or authrow.lease != lid or not in_cohort:
                    # Replacement/revoke makes this exact claim obsolete.
                    # Compare current authority; never write an AuthKey or lease.
                    tx.row(ak, authrow).delete(mk)
                    continue
                saved_auth = original.get(ak)
                M.require(
                    saved_auth is not None
                    and authrow.value == saved_auth.value
                    and authrow.lease == saved_auth.lease,
                    D.REFUSED_AUTH,
                )
                src = r.decoded(sk, M.SOURCE_MEMBER)
                cursor = r.decoded(ck, M.PROJECTION_CURSOR)
                M.require(src is not None and cursor is not None, D.REFUSED_AUTH)
                self._live(r, src, sk, ck, pt, ak, fk, lid)
                M.require(
                    marker["incarnation"] == src["incarnation"]
                    and marker["participant_term"] == src["participant_term"]
                    and marker["heartbeat_seq"] == cursor["heartbeat_seq"]
                    and marker["source_generation"] == cursor["source_generation"]
                    and marker["fresh_until"] == cursor["fresh_until"],
                    D.REFUSED_AUTH,
                )
                tx.row(sk, r.get(sk)).row(ck, r.get(ck)).row(pt, r.get(pt)).absent(
                    fk
                ).row(ak, r.get(ak)).lease(ak, lid)
                tx.put(mk, M.AUTH_RENEWAL.encode(marker))
            self.counters["txn"] += 1
            ok, _, _ = T.submit_raw(self.store, tx)
            return True if ok else None
        except (T.Refuse, DynError, StoreUnavailable, StoreError, AmbiguousCommit):
            # A refusal may be a concurrent authority change with the same
            # claim still present. Retain it and re-read on the next attempt.
            return None

    def revoke(self, pid, fence):
        """T-08. Remove the subject while retaining survivors' existing lease expiry."""
        fence = M.FENCE_RECORD.validate(dict(fence))
        inc = fence["incarnation"]
        sk, ck, pt, ak, fk, mk = self._keys(pid, inc)
        authrow, _ = self.store.get(self.p.key(ak))
        lid = 0 if authrow is None else authrow.lease
        cohortkey = S.rest("auth-cohort", lid) if lid else None
        cohortrow = (
            None if cohortkey is None else self.store.get(self.p.key(cohortkey))[0]
        )
        cohort = None if cohortrow is None else COHORT.decode(cohortrow.value)
        survivors = (
            [] if cohort is None else [p for p in cohort["subjects"] if p != pid]
        )
        terms = T.read(self.store, self.p, [S.rest("pterm", p) for p in survivors])
        incs = {
            p: terms.decoded(S.rest("pterm", p), M.PARTICIPANT_TERM)["incarnation"]
            for p in survivors
            if terms.get(S.rest("pterm", p))
        }
        if len(incs) != len(survivors):
            return T.Outcome(D.REFUSED_AUTH)
        rid = fence["revoke_id"]
        ackkey = S.rest("revoke-ack", rid)
        keys = [
            sk,
            ck,
            pt,
            ak,
            fk,
            mk,
            ackkey,
            *([cohortkey] if cohortkey else []),
            *[k for p in survivors for k in self._keys(p, incs[p])],
        ]

        def build(tx, r):
            src = r.decoded(sk, M.SOURCE_MEMBER)
            cursor = r.decoded(ck, M.PROJECTION_CURSOR)
            M.require(
                src is not None
                and src["status"] == "fenced"
                and src["fence_digest"] == M.digest(fence)
                and src["revoke_id"] == rid
                and src["source_generation"] >= fence["source_generation"],
                D.REFUSED_RECEIPT,
            )
            if cursor:
                M.require(
                    src["source_generation"] >= cursor["floor_generation"],
                    D.REFUSED_PREDECESSOR,
                )
            oldpt = r.decoded(pt, M.PARTICIPANT_TERM)
            tx.row(sk, r.get(sk)).row(ck, r.get(ck)).row(pt, r.get(pt)).row(
                ak, r.get(ak)
            ).row(mk, r.get(mk)).absent(fk).absent(ackkey)
            tx.delete(ak).delete(mk).put(fk, M.FENCE_RECORD.encode(fence)).put(
                pt, M.PARTICIPANT_TERM.encode(self._pterm(src, oldpt))
            )
            if cursor:
                tx.put(
                    ck,
                    M.PROJECTION_CURSOR.encode(
                        dict(
                            cursor,
                            term=M.successor(cursor["term"]),
                            floor_generation=max(
                                cursor["floor_generation"], src["source_generation"]
                            ),
                            fresh_until=0,
                        )
                    ),
                )
            if cohortkey:
                tx.row(cohortkey, r.get(cohortkey))
                M.require(
                    r.get(cohortkey) is not None
                    and r.get(cohortkey).value == cohortrow.value,
                    D.REFUSED_STATE,
                )
                if not survivors:
                    tx.delete(cohortkey)
            if survivors:
                horizons = [
                    r.decoded(self._keys(p, incs[p])[1], M.PROJECTION_CURSOR)[
                        "fresh_until"
                    ]
                    for p in survivors
                ]
                # [DECISION] Insufficient horizon fences availability for the whole residual cohort.
                safe = self._horizon(min(horizons))
                if not safe:
                    tx.delete(cohortkey)
                for p in survivors:
                    ss, cs, pts, aks, fks, mks = self._keys(p, incs[p])
                    a = r.decoded(aks, M.AUTH_KEY)
                    term = r.decoded(pts, M.PARTICIPANT_TERM)
                    M.require(
                        a is not None
                        and term is not None
                        and term["status"] == "live"
                        and a["participant_term"] == term["participant_term"]
                        and r.get(aks).lease == lid,
                        D.REFUSED_AUTH,
                    )
                    tx.row(aks, r.get(aks)).row(cs, r.get(cs)).row(
                        pts, r.get(pts)
                    ).absent(fks)
                    if not safe:
                        tx.row(mks, r.get(mks)).delete(mks)
                        tx.delete(aks)
                if safe:
                    # [DECISION] Shrinking the cohort never grants or refreshes survivor authority.
                    tx.put(
                        cohortkey,
                        COHORT.encode(
                            dict(
                                cohort,
                                term=M.successor(cohort["term"]),
                                subjects=sorted(survivors),
                            )
                        ),
                        lease=lid,
                    )
            affected = list(tx.written)
            ack = dict(
                v=1,
                **S.binding_of(self.binding),
                revoke_id=rid,
                destination=self.p.label,
                fence_digest=M.digest(fence),
                auth_deleted=True,
                floor_generation=src["source_generation"],
                source_revision=src["source_revision"],
                decision_digest=M.digest(
                    dict(
                        revoke_id=rid,
                        affected_keys=affected,
                        fence_digest=M.digest(fence),
                    )
                ),
                affected_keys=affected,
            )
            tx.put(ackkey, M.PROJECTION_ACK.encode(ack))

        return self.effect(
            T.q_key("revoke", rid, self.p.domain),
            dict(fence=fence, destination=self.p.label),
            keys,
            build,
            scope="projection." + pid,
        )

    def ack(self, revoke_id):
        row, _ = self.store.get(self.p.key(S.rest("revoke-ack", revoke_id)))
        if row is None:
            raise T.Refuse(D.REFUSED_RECEIPT)
        return dict(
            M.PROJECTION_ACK.decode(row.value), destination_revision=row.mod_revision
        )

    def import_copy(self, key, value, **kwargs):
        """Retained v1 surface; v2 policy imports must authenticate their signed plan."""
        if key == "policy" and value.get("v") != 1:
            return T.Outcome(D.REFUSED_STATE, detail="v2 requires import_policy")
        return self._import_copy(key, value, **kwargs)

    def import_policy(self, value, *, run_object_env, route_spec, root_pubkey, cluster_genesis_env,
                      control_service_cert_env, now_ms, capability_limits, cluster_map,
                      source_generation, source_revision, source_digest, dependencies, verify, read_blob,
                      cluster_geneses=None):
        """T-58: signed policy inputs plus authenticated committed-source/dependency proof.

        verify(payload) must authenticate the exact CURRENT services/0 decision,
        including this revision/generation/digest and dependency CID, before CAS.
        """
        from . import genesis
        try:
            # Caller-owned maps can change during store I/O. Freeze them before
            # verification, and select the home only from the verified copy.
            cluster_map = cbor.decode(cbor.encode(cluster_map))
            route_spec = cbor.decode(cbor.encode(route_spec))
            plan = genesis.verify_plan(run_object_env, route_spec, root_pubkey=root_pubkey,
                cluster_genesis_env=cluster_genesis_env, control_service_cert_env=control_service_cert_env,
                now_ms=now_ms, supported_run_versions=(2,), capability_limits=capability_limits, cluster_map=cluster_map,
                cluster_geneses=cluster_geneses)
            S.validate_policy_binding(value, plan.run_object, run_object_env)
            self.store.revision()
            home = next((e["cluster_id"] for e in cluster_map["routes"]
                         if (e["domain"], e["partition"]) == (self.p.domain, self.p.partition)), None)
            M.require(self.store.cluster_id == home,
                      D.REFUSED_BINDING)
            from .heads import validate_v2_policy_closure
            validate_v2_policy_closure(plan.run_object, value, read_blob, root_pubkey=root_pubkey,
                expected_etcd_cluster_id=format(home, 'x'), expected_cluster_genesis=plan.cluster_geneses.get(home))
            M.require(S.binding_of(value) == S.binding_of(self.binding), D.REFUSED_BINDING)
            raw = read_blob(dependencies)
            M.require(raw is not None and ids.cid(raw) == dependencies, D.REFUSED_DIGEST)
            vector = cbor.decode(raw)
            S.dependency_vector_bytes(vector)
            pairs = {(e["cid"], e["record"]) for e in vector}
            M.require(set(S.run_policy_dependencies(plan.run_object)) | {(plan.run_object_cid, "run-object")} <= pairs,
                      D.REFUSED_RECEIPT)
            return self._import_copy("policy", value, schema=S.POLICY_COPY_V2, source_domain="services",
                source_generation=source_generation, source_revision=source_revision, source_digest=source_digest,
                dependencies=dependencies, verify=verify, authenticated_plan=plan)
        except (DynError, T.Refuse) as exc:
            return T.Outcome(exc.status, detail=str(exc))

    def _import_copy(
        self,
        key,
        value,
        *,
        schema,
        source_domain,
        source_generation,
        source_revision,
        source_digest,
        dependencies,
        verify: Callable[[dict], bool],
        authenticated_plan=None,
        native_owner=None,
    ):
        """T-58 S1 policy, owner-eligibility and relay copy. Pins authenticated dependencies."""
        if not (
            key == "policy"
            or key.startswith("owner-eligibility/")
            or key.startswith("relay-copy/")
        ):
            return T.Outcome(D.REFUSED_STATE)
        if (
            (key == "policy" and schema is not S.POLICY_COPY and not
             (schema is S.POLICY_COPY_V2 and authenticated_plan is not None))
            or (
                key.startswith("owner-eligibility/")
                and schema is not M.OWNER_ELIGIBILITY
            )
            or (key.startswith("relay-copy/") and schema is not SOURCE_COPY)
        ):
            return T.Outcome(D.REFUSED_STATE)
        cursor_key = "source/" + key
        payload = dict(
            key=key,
            value=value,
            source_domain=source_domain,
            source_generation=source_generation,
            source_revision=source_revision,
            source_digest=source_digest,
            dependencies=dependencies,
        )

        def build(tx, r):
            M.require(verify(payload) is True, D.REFUSED_RECEIPT)
            if key == "policy" and value.get("v") == 2:
                S._check_scalar("source_generation", S.UINT, source_generation)
                S._check_scalar("source_revision", S.UINT, source_revision)
                S._check_scalar("source_digest", S.DIGEST, source_digest)
                M.require(authenticated_plan is not None and source_domain == "services"
                          and value["source_revision"] == source_revision
                          and source_revision > 0 and type(source_generation) is int and source_generation > 0,
                          D.REFUSED_BINDING)
                S.validate_policy_binding(value, authenticated_plan.run_object, authenticated_plan.run_object_env)
            schema.validate(value)
            old = r.decoded(key, S.POLICY_COPIES if key == "policy" else schema)
            cursor = r.decoded(cursor_key, M.PROJECTION_CURSOR)
            if cursor:
                M.require(
                    source_generation >= cursor["floor_generation"]
                    and source_revision > cursor["source_revision"],
                    D.REFUSED_PREDECESSOR,
                )
            if old:
                M.require(value["term"] == M.successor(old["term"]), D.REFUSED_TERM)
            else:
                M.require(value["term"] == 1, D.REFUSED_TERM)
            if key == "policy" and old:
                M.require(value["v"] >= old["v"], D.REFUSED_PREDECESSOR)
                if old["v"] == 2:
                    M.require(value["run_object_cid"] == old["run_object_cid"], D.REFUSED_BINDING)
                M.require(
                    value["policy_seq"] > old["policy_seq"], D.REFUSED_PREDECESSOR
                )
            if key.startswith("owner-eligibility/"):
                if 'native_member_history' in S.POLICY_COPIES.decode(r.get('policy').value):
                    from mesh.control.native_owner_projection import NativeOwnerProjection
                    M.require(type(native_owner) is NativeOwnerProjection and native_owner.projection is self,
                              D.REFUSED_POLICY)
                    native_owner.close(payload, tx, r)
                pid = value["participant_id"]
                src_key = S.rest("src", "member", pid)
                src = r.decoded(src_key, M.SOURCE_MEMBER)
                M.require(
                    src is not None
                    and src["status"] == "live"
                    and src["incarnation"] == value["incarnation"]
                    and src["participant_term"] == value["participant_term"]
                    and src["source_digest"] == value["source_digest"]
                    and value["source_generation"] >= src["source_generation"],
                    D.REFUSED_TERM,
                )
                tx.row(src_key, r.get(src_key)).absent(
                    S.rest("fence", pid, value["incarnation"])
                )
            tx.row(key, r.get(key)).row(cursor_key, r.get(cursor_key)).put(
                key, schema.encode(value)
            )
            c = dict(
                v=1,
                term=1 if cursor is None else M.successor(cursor["term"]),
                source_partition="0",
                source_lineage=self.binding["lineage_id"],
                source_generation=source_generation,
                source_revision=source_revision,
                source_digest=source_digest,
                floor_generation=source_generation,
                heartbeat_seq=0,
                fresh_until=0,
                dependencies=dependencies,
                lease_generation=0,
            )
            tx.put(cursor_key, M.PROJECTION_CURSOR.encode(c))

        extra = []
        if key.startswith("owner-eligibility/"):
            extra = [S.rest("src", "member", value["participant_id"])]
        return self.effect(
            T.q_key("copy", M.digest(payload).hex()),
            payload,
            [key, cursor_key, *extra],
            build,
            scope="copy." + M.digest(key.encode()).hex()[:32],
            source=True,
            supported_policy_versions=(1, 2) if authenticated_plan is not None else (1,),
        )


class CohortRenewals:
    """Independent per-cohort 10s maintenance deadlines, attached before creation.

    Call start() on the elected projection service and stop() before releasing its
    election. run_due() also supports deterministic service-loop tests.
    """

    def __init__(self, projection, *, monotonic=time.monotonic):
        if projection.ttl <= 10:
            raise ValueError("scheduled auth renewal needs TTL greater than 10s")
        if projection.renewals is not None:
            raise ValueError("projection already has a renewal scheduler")
        self.projection = projection
        self.monotonic = monotonic
        self._due = {}
        self._lock = threading.Lock()
        self._run_lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = None
        self._scan_needed = False
        self.last_status = D.OK
        self._grace_renewed = {}
        self.counters = {
            "head_age_deferred": 0,
            "head_age_skipped": 0,
            "head_age_grace_renewed": 0,
        }
        projection.renewals = self

    def register(self, lease_id):
        # [DECISION] Each lease starts its own deadline at creation, without a
        # fleet-wide barrier. The worker runs independently of producer sweeps.
        with self._lock:
            self._due.setdefault(lease_id, self.monotonic() + 10)

    def start(self):
        if self._thread is not None or self._stop.is_set():
            raise ValueError("renewal scheduler already started")
        self._scan_existing()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return self

    def request_scan(self):
        with self._lock:
            self._scan_needed = True

    def _scan_existing(self):
        # Restart may attach to existing leases. Preserve the committed cadence,
        # but never postpone an older lease beyond its remaining TTL margin.
        proj = self.projection
        rows, _ = proj.store.range_prefix(proj.p.key("auth-cohort/"))
        for row in rows:
            cohort = COHORT.decode(row.value)
            if cohort["state"] != "LIVE":
                continue
            lid = int(cohort["lease_id"])
            cadence = max(
                0, (cohort["last_freshness_unix_ms"] + 10000 - proj.clock()) / 1000
            )
            delay = min(10, cadence, max(0, proj.store.lease_ttl(lid) - 13))
            with self._lock:
                self._due.setdefault(lid, self.monotonic() + delay)

    def _run(self):
        while not self._stop.wait(0.1):
            self.run_due()

    def run_due(self):
        with self._run_lock:
            return self._run_due()

    def _run_due(self):
        renewed = []
        with self._lock:
            scan_needed = self._scan_needed
            self._scan_needed = False
        if scan_needed:
            try:
                self._scan_existing()
            except (StoreUnavailable, StoreError, AmbiguousCommit):
                self.request_scan()
                self.last_status = D.RETRY_UNAVAILABLE
            except (T.Refuse, DynError) as exc:
                self.request_scan()
                self.last_status = exc.status
        with self._lock:
            due = sorted(
                (at, lid) for lid, at in self._due.items() if at <= self.monotonic()
            )
        for _, lid in due:
            if self._stop.is_set():
                break
            # A service transition may mount a new original R1 reader. Freeze
            # the complete callback bundle for this operation; mixing readers
            # would change its private source authority halfway through.
            import copy
            proj = copy.copy(self.projection)
            delay = 0.5
            try:
                row, _ = proj.store.get(proj.p.key(S.rest("auth-cohort", lid)))
                if row is None or COHORT.decode(row.value)["state"] != "LIVE":
                    with self._lock:
                        self._due.pop(lid, None)
                    continue
                cohort = COHORT.decode(row.value)
                backoff_on = cohort_renewal_cadence_backoff_enabled()
                marker_keys = [S.rest("auth-renew", pid) for pid in cohort["subjects"]]
                # Check pending permits and remaining 10s cadence BEFORE opening source_scope()
                # (which enters CurrentHead.cut) so premature ticks do not burn relay CPU/GIL.
                pre_markers = None
                if backoff_on:
                    pre_permits = T.read(proj.store, proj.p, marker_keys)
                    pre_markers = [pre_permits.decoded(key, M.AUTH_RENEWAL) for key in marker_keys]
                    has_pending = all(
                        marker is not None
                        and marker["renewal_state"] == "pending"
                        and marker["lease_id"] == str(lid)
                        for marker in pre_markers
                    )
                    if not has_pending:
                        cadence_rem = (cohort["last_freshness_unix_ms"] + 10000 - proj.clock()) / 1000.0
                        if cadence_rem > 0.05:
                            ttl_margin = max(0.5, proj.store.lease_ttl(lid) - 13)
                            delay = max(0.5, min(cadence_rem, ttl_margin))
                            with self._lock:
                                self._due[lid] = self.monotonic() + delay
                            continue
                # The live R1 projection carries its original authenticated
                # delta/owner/admission reader. A legacy member-only snapshot
                # cannot satisfy that validator or renew its AuthKey lease.
                from contextlib import nullcontext
                from mesh.control import liveness as L
                grace_ctx = nullcontext()
                grace_head_cid = None
                grace_head_age_ms = None
                grace_t_hb_max = None
                grace_t_stale = None
                grace_ttl_before = None
                head_status_fn = getattr(proj, "head_status", None)
                head_info = head_status_fn() if callable(head_status_fn) else None
                if head_info is not None:
                    h_cid, h_age, t_hb_max, t_stale = head_info
                    if h_age <= t_hb_max:
                        if self._grace_renewed:
                            self._grace_renewed = {
                                k: v for k, v in self._grace_renewed.items() if v == h_cid
                            }
                    else:
                        ttl_now = proj.store.lease_ttl(lid)
                        grace_on = renewal_stale_head_grace_enabled()
                        if h_age > t_stale or not grace_on:
                            self.counters["head_age_skipped"] += 1
                            if isinstance(getattr(proj, "counters", None), dict):
                                proj.counters["renewal_head_age_skipped"] = (
                                    proj.counters.get("renewal_head_age_skipped", 0) + 1
                                )
                            logging.getLogger(__name__).warning(
                                "LEASE_RENEWAL_HEAD_AGE action=skipped partition=%s lease_id=%s "
                                "head_age_s=%.3f t_hb_max_s=%.1f t_stale_s=%.1f ttl_s=%s reason=%s count=%d",
                                proj.p.label, lid, h_age / 1000.0,
                                t_hb_max / 1000.0, t_stale / 1000.0, ttl_now,
                                "above_t_stale" if h_age > t_stale else "grace_disabled",
                                self.counters["head_age_skipped"],
                            )
                            self.last_status = D.RETRY_UNAVAILABLE
                            with self._lock:
                                self._due[lid] = self.monotonic() + 1.0
                            continue
                        if self._grace_renewed.get(lid) == h_cid:
                            self.counters["head_age_skipped"] += 1
                            if isinstance(getattr(proj, "counters", None), dict):
                                proj.counters["renewal_head_age_skipped"] = (
                                    proj.counters.get("renewal_head_age_skipped", 0) + 1
                                )
                            logging.getLogger(__name__).warning(
                                "LEASE_RENEWAL_HEAD_AGE action=skipped partition=%s lease_id=%s "
                                "head_age_s=%.3f t_hb_max_s=%.1f t_stale_s=%.1f ttl_s=%s reason=grace_already_used count=%d",
                                proj.p.label, lid, h_age / 1000.0,
                                t_hb_max / 1000.0, t_stale / 1000.0, ttl_now,
                                self.counters["head_age_skipped"],
                            )
                            self.last_status = D.RETRY_UNAVAILABLE
                            with self._lock:
                                self._due[lid] = self.monotonic() + 1.0
                            continue
                        defer_until_ms = min(t_stale - 5000, t_hb_max + 4000)
                        if h_age < defer_until_ms and ttl_now > 7:
                            self.counters["head_age_deferred"] += 1
                            if isinstance(getattr(proj, "counters", None), dict):
                                proj.counters["renewal_head_age_deferred"] = (
                                    proj.counters.get("renewal_head_age_deferred", 0) + 1
                                )
                            delay = max(0.5, min((defer_until_ms - h_age) / 1000.0, ttl_now - 7.0))
                            logging.getLogger(__name__).warning(
                                "LEASE_RENEWAL_HEAD_AGE action=deferred partition=%s lease_id=%s "
                                "head_age_s=%.3f t_hb_max_s=%.1f t_stale_s=%.1f ttl_s=%s defer_s=%.2f count=%d",
                                proj.p.label, lid, h_age / 1000.0,
                                t_hb_max / 1000.0, t_stale / 1000.0, ttl_now, delay,
                                self.counters["head_age_deferred"],
                            )
                            with self._lock:
                                self._due[lid] = self.monotonic() + delay
                            continue
                        grace_ctx = L.stale_head_renewal_grace(max_age_ms=t_stale)
                        grace_head_cid = h_cid
                        grace_head_age_ms = h_age
                        grace_t_hb_max = t_hb_max
                        grace_t_stale = t_stale
                        grace_ttl_before = ttl_now
                source_scope = getattr(proj,'source_scope',None)
                with grace_ctx, source_scope() if callable(source_scope) else nullcontext():
                    # A prior T58 can have committed complete unclaimed
                    # permits before its reply/source delivery was lost. A
                    # NEW partial/replayed cohort is not a replacement for
                    # that original authority. Deliver the existing permits
                    # first through the unchanged one-shot claim, full live
                    # row/lease/fence/horizon checks and post-claim recheck.
                    if pre_markers is None:
                        permits=T.read(proj.store,proj.p,marker_keys)
                        markers=[permits.decoded(key,M.AUTH_RENEWAL) for key in marker_keys]
                    else:
                        markers=pre_markers
                    if all(marker is not None and marker['renewal_state']=='pending'
                            and marker['lease_id']==str(lid) for marker in markers):
                        if proj.renew_cohort(lid):
                            if grace_head_cid is not None:
                                self._grace_renewed[lid] = grace_head_cid
                                self.counters["head_age_grace_renewed"] += 1
                                if isinstance(getattr(proj, "counters", None), dict):
                                    proj.counters["renewal_head_age_grace_renewed"] = (
                                        proj.counters.get("renewal_head_age_grace_renewed", 0) + 1
                                    )
                                logging.getLogger(__name__).warning(
                                    "LEASE_RENEWAL_HEAD_AGE action=grace_renewed partition=%s lease_id=%s "
                                    "head_age_s=%.3f t_hb_max_s=%.1f t_stale_s=%.1f ttl_before_s=%s count=%d",
                                    proj.p.label, lid, grace_head_age_ms / 1000.0,
                                    grace_t_hb_max / 1000.0, grace_t_stale / 1000.0, grace_ttl_before,
                                    self.counters["head_age_grace_renewed"],
                                )
                            renewed.append(lid)
                            self.last_status=D.OK
                            with self._lock:self._due[lid]=self.monotonic()+10
                            continue
                    reader = getattr(proj,'read_sources',None)
                    sources = (reader(cohort['subjects']) if callable(reader) else [
                        read_member_source(proj.store,S.Partition(proj.p.run_id,'members'),pid,
                            binding=proj.binding) for pid in cohort['subjects']])
                    out = proj.freshness_batch(sources)
                    self.last_status = out.status
                    if (
                        backoff_on
                        and out.status == D.IDEMPOTENT_REPLAY
                        and all(
                            marker is not None
                            and marker["renewal_state"] == "claimed"
                            and marker["lease_id"] == str(lid)
                            for marker in markers
                        )
                    ):
                        # Already renewed for the latest heartbeat; avoid calling renew_cohort
                        # (which deterministically refuses REFUSED_DEADLINE on claimed markers)
                        # and back off gently while keeping lease TTL margin safe.
                        ttl_rem = proj.store.lease_ttl(lid)
                        delay = min(2.0, max(0.5, (ttl_rem - 10) / 3.0))
                    elif out.status in (D.OK, D.IDEMPOTENT_REPLAY):
                        if proj.renew_cohort(lid):
                            if grace_head_cid is not None:
                                self._grace_renewed[lid] = grace_head_cid
                                self.counters["head_age_grace_renewed"] += 1
                                if isinstance(getattr(proj, "counters", None), dict):
                                    proj.counters["renewal_head_age_grace_renewed"] = (
                                        proj.counters.get("renewal_head_age_grace_renewed", 0) + 1
                                    )
                                logging.getLogger(__name__).warning(
                                    "LEASE_RENEWAL_HEAD_AGE action=grace_renewed partition=%s lease_id=%s "
                                    "head_age_s=%.3f t_hb_max_s=%.1f t_stale_s=%.1f ttl_before_s=%s count=%d",
                                    proj.p.label, lid, grace_head_age_ms / 1000.0,
                                    grace_t_hb_max / 1000.0, grace_t_stale / 1000.0, grace_ttl_before,
                                    self.counters["head_age_grace_renewed"],
                                )
                            renewed.append(lid)
                            delay = 10
                            self.last_status = D.OK
                        else:
                            self.last_status = D.RETRY_UNAVAILABLE
            except (StoreUnavailable, StoreError, AmbiguousCommit):
                self.last_status = D.RETRY_UNAVAILABLE
            except (T.Refuse, DynError) as exc:
                self.last_status = exc.status
            with self._lock:
                self._due[lid] = self.monotonic() + delay
        return renewed

    def stop(self):
        self._stop.set()
        if self._thread is not None:
            cancel = getattr(self.projection.store,'cancel_requests',None)
            if callable(cancel) and self._thread.ident is not None:cancel(self._thread.ident)
            self._thread.join(timeout=5)
            if self._thread.is_alive():
                raise DynError(D.RETRY_UNAVAILABLE,'original cohort renewal worker still stopping')
        if self.projection.renewals is self:
            self.projection.renewals = None
