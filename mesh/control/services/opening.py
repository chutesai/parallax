"""Committed run lifecycle OPENING → GENESIS → TRAINING → DRAINING → CLOSED.

Every services edge is one conjunction on services/0 under an injected
E(supervisor) guard (C-04). The T-47 run-status projection onto members/0
is a second transaction under the planner leader's E(planner) and the
services RunState revision (C-RC2-54). This module does not elect a
service and does not create ``svc/opening/0``.
The readiness proof is signed by the planner leader's control-service seed
(B1.4). T-57.1 own/head rows and the T-57.2 RunObject CID re-bind are not
written here.

[DECISION] Lifecycle receipts use replay scope ``opening`` so they do not
share H's ``policy`` scope. ``opening_reason`` is not a RunState field in
this tree (controls.py owns that schema): the reason is the outcome detail,
the service attribute, and the receipt payload hash. A closed barrier cannot
carry the readiness proof, so DRAINING and CLOSED keep ``barrier=open`` and
the same proof. ``genesis_digest`` is in the T-46.G receipt payload, not the
proof body. Sealed block ids are a constructor argument until a RunObject
field names them. ``T_ready`` for an epoch-1 holder is the GENESIS commit in
this process, or an explicit ``ready_origin_ms`` after a restart. A restart
that does not supply that origin stays ``ready-origin-unknown`` and writes
nothing; the durable start is the T-57.1 assignment receipt (ask J5-I-1).
A replacement is timed from its DONE T-12.R xfer ``started_at_unix_ms``.
A missing ``replacement_for`` is not N-12 exhaustion: the run stays
``replacement-source-absent`` and writes nothing. Once replacements are
exhausted, the committed run-state row keeps the run OPENING: a later
reconcile does not enter GENESIS again. A lost reply
re-reads the committed receipt. It does not rebuild that effect from
later snapshot or policy bytes.

[DECISION] J6-1 / C-RC2-54: members/0 carries the services status verbatim.
``PROJECTED_RUN_STATUS`` is the identity over ``schema.RUN_STATUSES``,
GENESIS included. CLOSED stays CLOSED. The write goes through
``members.build_members_run_status`` and does not encode PolicyCopy itself.
The caller compares E(planner) on ownership/0 and the services policy and
RunState mod-revisions taken from one snapshot. The receipt q is the
projected status, the source policy seq, and the predecessor members
policy seq, so a later repair is a new effect. It creates
``replay/index/members-run-status`` and one members/0 receipt per such q.
There is no new election. ``reconcile`` re-aligns on every supervisor tick.
A failed align replaces the tick outcome. The services edge is already
committed and idempotent, so the caller retries the tick. When the
supervisor leader is not the planner leader the tick is
``RETRY_NOT_LEADER`` and the projection waits (ask J-REVIEW-2).
"""

from __future__ import annotations

import hashlib
import os
from collections.abc import Callable
from typing import Protocol

from mesh.control import members as M
from mesh.control import schema as S
from mesh.control import txn as T
from mesh.control.client import AmbiguousCommit, Cmp, StoreError, StoreUnavailable
from mesh.control.controls import RUN_STATE
from mesh.control.services import require_static_authority
from mesh.control.services.planner import OWN, XFER
from mesh.wire import cbor, envelope, ids
from mesh.wire.status import DynError
from mesh.wire.status import DynStatus as D

FAA_NAMES = ("indexer", "router")
_SCOPE = "opening"
_PROJ_SCOPE = "members-run-status"
_GENESIS_GUARD_SUFFIX = "opening-genesis-guard"
# C-RC2-54. members/0 stores the services status verbatim, GENESIS included.
PROJECTED_RUN_STATUS = {status: status for status in S.RUN_STATUSES}
faa_legacy_invocations = 0


class LeaderLost(Exception):
    """The opening leader died after a committed prefix of the release."""


class FaaGenesisCommitted(Protocol):
    """N's read-only predicate. Strict True for one FAA name."""

    def __call__(self, store, run_id: str, name: str) -> bool: ...


def _n_authority():
    try:
        import mesh.runtime.indexer_faa_authority as mod
    except ImportError:
        return None
    return mod


def default_faa_genesis_committed(store, run_id: str, name: str) -> bool:
    """Fail closed until N's ``faa_genesis_committed`` is importable."""
    mod = _n_authority()
    fn = getattr(mod, "faa_genesis_committed", None) if mod else None
    if fn is None:
        return False
    try:
        return fn(store, run_id, name) is True
    except (DynError, StoreError, StoreUnavailable, TypeError, ValueError):
        return False


def _dyn_active(*, env=None, run_object=None) -> bool:
    try:
        require_static_authority(env=env, run_object=run_object)
    except DynError as exc:
        return exc.status == D.REFUSED_STATE
    return False


def refuse_legacy_faa_token(*, env=None, run_object=None):
    """§8.8 FAA-startup disable. N's hook when it exists; else this fixture.

    Raises REFUSED_POLICY when a dynfleet run is present. A static process
    returns without touching the counter.
    """
    global faa_legacy_invocations
    mod = _n_authority()
    hook = getattr(mod, "faa_legacy_token_refused", None) if mod else None
    if hook is not None:
        try:
            # N-J-1: (*, run_object=None, run_dir=None, env=None, dyn_enable=False).
            # This mount has env and run_object; the hook reads the rest itself.
            hook(env=env, run_object=run_object)
        except DynError as exc:
            if exc.status == D.REFUSED_POLICY:
                faa_legacy_invocations += 1
            raise
        return
    if _dyn_active(env=env, run_object=run_object):
        faa_legacy_invocations += 1
        raise DynError(D.REFUSED_POLICY, "legacy FAA startup token refused")


def legacy_writer_cutover(*, env=None, run_object=None):
    """Invoke the FAA startup refusal, then the AT-21 static-authority gate.

    [DECISION] J5-FAA-STATUS. The hook's REFUSED_POLICY is not swallowed.
    It is re-raised as REFUSED_STATE, chained from that error, so a mounted
    writer keeps AT-21's status even when the static gate would pass.
    Direct callers of ``refuse_legacy_faa_token`` see REFUSED_POLICY.
    """
    try:
        refuse_legacy_faa_token(env=env, run_object=run_object)
    except DynError as exc:
        if exc.status == D.REFUSED_POLICY:
            raise DynError(
                D.REFUSED_STATE, "legacy FAA startup token refused"
            ) from exc
        raise
    require_static_authority(env=env, run_object=run_object)


def opening_heartbeat_observation(run_status, *, sequence, incarnation, report_age_ms):
    """B3.5.4. OPENING/GENESIS check sequence, incarnation and report age only.

    ``training_entitled`` is false. This function writes no session.
    """
    if run_status not in ("OPENING", "GENESIS"):
        raise ValueError("opening heartbeat observation is OPENING/GENESIS only")
    for name, value in (
        ("sequence", sequence),
        ("incarnation", incarnation),
        ("report_age_ms", report_age_ms),
    ):
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(name)
    return {
        "sequence": sequence,
        "incarnation": incarnation,
        "report_age_ms": report_age_ms,
        "training_entitled": False,
    }


def _stay(reason: str) -> T.Outcome:
    return T.Outcome(D.OK, result="NOOP", detail=reason)


def _uint(value) -> bool:
    return not isinstance(value, bool) and isinstance(value, int) and value >= 0


def default_replacement_for(
    store,
    run_object,
    members_partition,
    ownership_partition,
    *,
    allowed_classes=None,
) -> Callable[[int, str], tuple[str, int] | None]:
    """Build a live-member standby replacement selector for no-show opening owners (Rank 9 row 2.2).

    Selects a live, unfenced, ``owner_eligibility=True`` participant in
    ``members/part/`` whose capacity class is allowed and whose ``participant_id``
    differs from the failing ``holder_pid``. Prefers standbys holding the fewest
    active blocks (0-block idle standbys first). Returns ``None`` if none exist.
    """
    allowed = (
        set(allowed_classes)
        if allowed_classes is not None
        else set(run_object.get("allowed_capacity_classes") or [])
    )

    def _select(block: int, failing_pid: str) -> tuple[str, int] | None:
        try:
            part_rows, _ = store.range_prefix(members_partition.key("part/"))
            own_rows, _ = store.range_prefix(ownership_partition.key("own/"))
            fence_rows, _ = store.range_prefix(ownership_partition.key("fence/"))
        except (StoreUnavailable, StoreError, AmbiguousCommit):
            return None

        fenced_keys = {r.key for r in fence_rows}
        block_counts: dict[str, int] = {}
        for row in own_rows:
            try:
                own = OWN.decode(row.value)
            except DynError:
                continue
            if own.get("state") == "ACTIVE" and own.get("holder_pid"):
                pid = own["holder_pid"]
                block_counts[pid] = block_counts.get(pid, 0) + 1

        candidates: list[tuple[int, str, int]] = []
        for row in part_rows:
            try:
                rec = M.PARTICIPANT_RECORD.decode(row.value)
            except DynError:
                continue
            pid = rec["participant_id"]
            inc = int(rec["incarnation"])
            if pid == failing_pid:
                continue
            if rec.get("status") != "live" or not rec.get("owner_eligibility"):
                continue
            if rec.get("pending_revoke_id"):
                continue
            if allowed and rec.get("capacity_class") not in allowed:
                continue
            if ownership_partition.key(S.rest("fence", pid, inc)) in fenced_keys:
                continue
            candidates.append((block_counts.get(pid, 0), pid, inc))

        if not candidates:
            return None
        candidates.sort(key=lambda item: (item[0], item[1]))
        _cnt, chosen_pid, chosen_inc = candidates[0]
        return chosen_pid, chosen_inc

    return _select


class OpeningService:
    """T-46 edges and T-46.G under a caller-supplied E(supervisor) guard."""

    def __init__(
        self,
        store,
        run_object,
        guard,
        signer,
        clock,
        *,
        binding,
        planner=None,
        faa_genesis_committed: FaaGenesisCommitted | None = None,
        opened_unix_ms: int,
        sealed_blocks,
        before_commit: Callable | None = None,
        ready_origin_ms: int | None = None,
        replacement_for: Callable | None = None,
        crash_after_import: bool = False,
        cpu_ownership=None,
        native_opening=None,
        readiness_source=None,
        opening_compares=(),
    ):
        if not isinstance(signer, (bytes, bytearray)) or len(signer) != 32:
            raise ValueError("signer is the planner leader control-service seed")
        if not _uint(opened_unix_ms):
            raise ValueError("opened_unix_ms")
        if ready_origin_ms is not None and not _uint(ready_origin_ms):
            raise ValueError("ready_origin_ms")
        blocks = tuple(sealed_blocks)
        for i, block in enumerate(blocks):
            if not _uint(block) or (i and block <= blocks[i - 1]):
                raise ValueError("sealed blocks must be strictly increasing uints")
        self.store = store
        self.ro = run_object
        self.version = run_object.get('v', 1)
        self.policy_schema = S.POLICY_COPY
        if self.version == 2:
            S.RUN_OBJECT_V2.validate(run_object)
            self.policy_schema = S.POLICY_COPIES
            from mesh.control.services.cpu_ownership import CpuOwnership
            if cpu_ownership is not None and (type(cpu_ownership) is not CpuOwnership
                    or cpu_ownership.raw != S.RUN_OBJECTS.encode(run_object)):
                raise DynError(D.REFUSED_POLICY, 'opening CPU authority differs from signed RunObject')
        if native_opening is not None:
            from mesh.runtime.native_initial_composition import NativeOpeningSources
            if (type(native_opening) is not NativeOpeningSources or cpu_ownership is not None
                    or native_opening.r.store is not store or native_opening.initial.policy.raw != S.RUN_OBJECTS.encode(run_object)):
                raise DynError(D.REFUSED_POLICY, 'native opening requires the original elected source')
        self.native_opening = native_opening
        self.cpu_ownership, self.readiness_source = cpu_ownership, readiness_source
        if type(opening_compares) is not tuple or any(type(c) is not Cmp for c in opening_compares):
            raise DynError(D.REFUSED_RECEIPT, 'opening origin comparisons required')
        self.opening_compares = opening_compares
        self.guard = guard
        self.signer = bytes(signer)
        self.clock = clock
        self.binding = binding
        self.planner = planner
        self.faa = faa_genesis_committed or default_faa_genesis_committed
        self.opened_unix_ms = opened_unix_ms
        self.sealed_blocks = blocks
        self.before_commit = before_commit
        self.ready_origin_ms = ready_origin_ms
        self.replacement_for = replacement_for
        self.crash_after_import = crash_after_import
        self.run_id = run_object["run_id"]
        self.services = S.Partition(self.run_id, "services")
        self.ownership = S.Partition(self.run_id, "ownership")
        self.members = S.Partition(self.run_id, "members")
        if (
            self.replacement_for is None
            and not S.is_production_run(self.ro)
            and os.environ.get("MESH_OPENING_AUTO_REPLACE", "0") == "1"
        ):
            self.replacement_for = default_replacement_for(
                self.store, self.ro, self.members, self.ownership
            )
        T.require_service(self.guard, self.services, "supervisor")
        self.reason = "observing"
        self.last_release_semantic = None

    def start(self):
        """Handler lifecycle hook. H's supervisor tick calls reconcile."""

    def stop(self):
        """Pair of start(). This object holds no election lease."""

    def _planner_guard(self):
        """Ownership E(planner), or None. This method does not elect."""
        planner = self.planner
        guard = getattr(planner, "leader", None) if planner is not None else None
        if not isinstance(guard, T.ElectionGuard):
            return None
        try:
            T.require_service(guard, self.ownership, "planner")
        except T.Refuse:
            return None
        return guard

    def _leader_compares(self) -> list:
        """Canonical supervisor leader compares E(supervisor) for witness and guard txns."""
        ltx = T.Txn(self.services)
        ltx.leader(self.guard, service="supervisor")
        return list(ltx.compares)

    def _resolve_genesis_guard(self, *, revision_hint: int | None = None) -> T.Outcome | None:
        """Verify and clear a pending ``opening-genesis-guard`` committed with paged lease pins.

        Guarantees crash safety for >48 owners: ``opening-genesis-guard`` is written atomically
        inside the GENESIS commit txn, and neither ``members/0`` projection nor ``GENESIS->TRAINING``
        can proceed until every overflow lease pin is verified at the exact commit revision
        (``guard_row.mod_revision``). If any overflow owner was dead at commit revision, rolls
        back ``GENESIS -> OPENING`` (clearing the guard) and returns ``REFUSED_AUTH``.
        """
        from mesh.control.client import Delete
        from mesh.runtime.native_initial_composition import verify_lease_pins_at_revision

        guard_key = self.services.key(_GENESIS_GUARD_SUFFIX)
        try:
            guard_row, _rev = self.store.get(guard_key)
        except (StoreUnavailable, StoreError, AmbiguousCommit) as exc:
            return T.Outcome(D.RETRY_UNAVAILABLE, detail=str(exc))
        if guard_row is None:
            return None
        try:
            doc = cbor.decode(guard_row.value)
            raw_pins = doc.get("pins", ()) if isinstance(doc, dict) else ()
            overflow_pins = [Cmp(str(k), "LEASE", "EQUAL", int(lid)) for k, lid in raw_pins]
        except Exception:  # noqa: BLE001
            overflow_pins = []
        check_rev = int(guard_row.mod_revision) if int(guard_row.mod_revision) > 0 else int(revision_hint or 0)
        try:
            if overflow_pins and check_rev > 0:
                verify_lease_pins_at_revision(self.store, overflow_pins, revision=check_rev)
        except DynError as exc:
            rb = self._edge(
                "OPENING",
                reason="overflow-lease-expired-at-commit",
                delete_suffixes=(_GENESIS_GUARD_SUFFIX,),
            )
            if not rb.ok:
                cur_status = self._status()
                if cur_status == "OPENING":
                    try:
                        self.store.txn(
                            [*self._leader_compares(), Cmp(guard_key, "MOD", "EQUAL", guard_row.mod_revision)],
                            [Delete(guard_key)],
                        )
                    except Exception:  # noqa: BLE001
                        pass
            return T.Outcome(exc.status, detail=str(exc))
        try:
            res = self.store.txn(
                [*self._leader_compares(), Cmp(guard_key, "MOD", "EQUAL", guard_row.mod_revision)],
                [Delete(guard_key)],
            )
            if not getattr(res, "succeeded", False):
                return T.Outcome(D.RETRY_NOT_LEADER, detail="failed to clear opening-genesis-guard")
        except (StoreUnavailable, StoreError, AmbiguousCommit) as exc:
            return T.Outcome(D.RETRY_UNAVAILABLE, detail=str(exc))
        return None

    def reconcile(self) -> T.Outcome:
        """One supervisor tick. Re-align the members/0 projection after the edge.

        OPENING and GENESIS keep their existing results when the projection
        accepts. The projection runs on every tick, including TRAINING,
        DRAINING, and CLOSED. A failed projection replaces that result,
        including a committed OPENING to GENESIS edge. The edge is already
        committed and idempotent, so the caller retries the tick and the
        next align finishes the projection.
        """
        guard_err = self._resolve_genesis_guard()
        if guard_err is not None:
            return guard_err
        status = self._status()
        if isinstance(status, T.Outcome):
            return status
        if status == "OPENING":
            out = self._maybe_genesis()
        elif status == "GENESIS":
            out = self._maybe_step0()
        else:
            out = _stay(status)
        if not out.ok:
            return out
        aligned = self._align_run_status()
        if not aligned.ok:
            return aligned
        return out

    def transition(self, target: str) -> T.Outcome:
        """TRAINING→DRAINING→CLOSED. Every other public edge is REFUSED_STATE.

        A committed DRAINING or CLOSED receipt is resolved before any refusal,
        including after the run has moved on. A successful edge projects the
        current services status onto members/0. CLOSED projects CLOSED.
        """
        status = self._status()
        if isinstance(status, T.Outcome):
            return status
        if target in ("DRAINING", "CLOSED"):
            origin = "TRAINING" if target == "DRAINING" else "DRAINING"
            missing = f"{target} without receipt"
            replay = self._receipt_replay(
                T.q_key("opening", origin, target), missing=missing
            )
            if not (replay.status == D.REFUSED_STATE and replay.detail == missing):
                if replay.ok:
                    return self._project_draining(replay)
                return replay
        allowed = {("TRAINING", "DRAINING"), ("DRAINING", "CLOSED")}
        if (status, target) not in allowed:
            return T.Outcome(D.REFUSED_STATE, detail=f"{status}->{target}")
        return self._project_draining(self._edge(target, reason=target.lower()))

    def _project_draining(self, out: T.Outcome) -> T.Outcome:
        """Keep the services outcome when the members/0 projection accepts."""
        if not out.ok:
            return out
        aligned = self._align_run_status()
        if not aligned.ok:
            return aligned
        return out

    def _align_run_status(self, *, follow: bool = True) -> T.Outcome:
        """Project one services snapshot onto members/0.

        The token and both mod-revisions come from that snapshot. A
        lifecycle edge before the members commit moves the services policy
        mod-revision, so the stale token does not land. Key off the
        snapshot, not the receipt being replayed. A DRAINING write then
        takes a second snapshot, so a CLOSE that landed during the write
        still projects CLOSED. Without E(planner) this returns
        ``RETRY_NOT_LEADER`` and writes nothing (ask J-REVIEW-2). That
        result replaces the tick outcome in ``reconcile``.
        """
        try:
            rows, _rev = self.store.get_many(
                [
                    self.services.key("policy"),
                    self.services.key("run-state"),
                    self.services.key(_GENESIS_GUARD_SUFFIX),
                    self.members.key("policy"),
                ]
            )
        except (StoreUnavailable, StoreError, AmbiguousCommit) as exc:
            return T.Outcome(D.RETRY_UNAVAILABLE, detail=str(exc))
        if rows.get(self.services.key(_GENESIS_GUARD_SUFFIX)) is not None:
            return T.Outcome(D.RETRY_UNAVAILABLE, detail="opening-genesis-guard pending verification")
        pol_row = rows[self.services.key("policy")]
        state_row = rows[self.services.key("run-state")]
        mem_row = rows[self.members.key("policy")]
        if pol_row is None:
            return T.Outcome(D.REFUSED_POLICY, detail="no committed policy")
        if self.version == 2:
            # T-47's real receiving policy-proj owns the exact v2 copy. The
            # legacy status-only writer would produce different source bytes
            # at the same generation, permanently forking the policy cursor.
            return T.Outcome(D.OK if mem_row is not None and mem_row.value == pol_row.value
                else D.RETRY_UNAVAILABLE,detail='exact members policy projection pending'
                if mem_row is None or mem_row.value != pol_row.value else '')
        try:
            source = self.policy_schema.decode(pol_row.value)
        except DynError as exc:
            return T.Outcome(exc.status, detail=str(exc))
        projected = PROJECTED_RUN_STATUS.get(source["run_status"])
        if projected is None:
            return T.Outcome(D.OK, detail="run-status projection not required")
        if self._planner_guard() is None:
            return T.Outcome(D.RETRY_NOT_LEADER, detail="E(planner) required")
        if state_row is None:
            return T.Outcome(D.OK, detail="run-state absent")
        if mem_row is None:
            return T.Outcome(D.REFUSED_POLICY, detail="no committed members policy")
        try:
            RUN_STATE.decode(state_row.value)
            members_seq = self.policy_schema.decode(mem_row.value)["policy_seq"]
        except DynError as exc:
            return T.Outcome(exc.status, detail=str(exc))
        written = self._put_members_run_status(
            projected,
            source_policy_seq=source["policy_seq"],
            source_policy_rev=pol_row.mod_revision,
            run_state=state_row,
            members_policy_seq=members_seq,
            members_policy_rev=mem_row.mod_revision,
        )
        if not written.ok or not follow or projected != "DRAINING":
            return written
        return self._align_run_status(follow=False)

    def _put_members_run_status(
        self,
        projected: str,
        *,
        source_policy_seq: int,
        source_policy_rev: int,
        run_state,
        members_policy_seq: int,
        members_policy_rev: int,
    ) -> T.Outcome:
        """One members/0 policy write through A1's builder.

        Guard is E(planner) on ownership/0 plus the services policy and
        RunState mod-revisions captured with the projected token. No new
        election. The write creates ``replay/index/members-run-status`` and
        ``op/opening.members-run-status.<status>.<source_seq>.<members_seq>``.
        The predecessor members policy seq is part of q, so an overwrite is
        not an idempotent replay of the old effect.
        ``build_members_run_status`` returns None when the row already
        carries ``projected`` and returns the encoded policy bytes otherwise.
        This method does not encode PolicyCopy itself and does not re-read
        the services snapshot inside the builder.
        """
        guard = self._planner_guard()
        if guard is None:
            return T.Outcome(D.RETRY_NOT_LEADER, detail="E(planner) required")
        planner_key = self.ownership.key(guard.suffix)
        policy_key = self.services.key("policy")
        state_key = self.services.key("run-state")
        members_key = self.members.key("policy")
        replay = S.rest("replay", "index", _PROJ_SCOPE)
        semantic = {
            "overlay": "run-status",
            "to_status": projected,
            "source_policy_seq": source_policy_seq,
        }
        phash = T.payload_hash(semantic)
        q = T.q_key(
            "opening",
            "members-run-status",
            projected,
            source_policy_seq,
            members_policy_seq,
        )
        run_rev = run_state.mod_revision

        def build(
            reads,
            projected=projected,
            guard=guard,
            planner_key=planner_key,
            policy_key=policy_key,
            state_key=state_key,
            members_key=members_key,
            source_policy_rev=source_policy_rev,
            members_policy_rev=members_policy_rev,
            run_rev=run_rev,
            q=q,
            phash=phash,
            replay=replay,
        ):
            got = reads.get("policy")
            if got is None:
                raise T.Refuse(D.REFUSED_POLICY, "no committed members policy")
            now = self.policy_schema.decode(got.value)
            try:
                encoded = M.build_members_run_status(
                    now, run_status=projected, source_revision=reads.revision,
                    **({'supported_versions': (2,)} if self.version == 2 else {})
                )
            except DynError as exc:
                raise T.Refuse(exc.status, str(exc)) from exc
            if encoded is None:
                raise T.Refuse(D.OK, "members run-status already applied")
            if not isinstance(encoded, (bytes, bytearray)) or len(encoded) == 0:
                raise T.Refuse(
                    D.RECORD_REJECTED, "run-status builder returned no row"
                )
            tx = T.Txn(self.members)
            tx.lineage(self.binding)
            # Close replaces a draining row. Q(pv) still refuses a members
            # row that already says CLOSED.
            tx.policy(got, supported_versions=(self.version,))
            # E(planner) lives on ownership/0. Txn.leader would prefix members.
            tx.compares.append(Cmp(planner_key, "MOD", "EQUAL", guard.leader_revision))
            tx.compares.append(Cmp(planner_key, "VALUE", "EQUAL", guard.value))
            tx.compares.append(Cmp(planner_key, "LEASE", "EQUAL", guard.lease_id))
            # Snapshot revisions. A newer services policy or RunState fails
            # the commit. A newer members row fails it too, so q stays tied
            # to the predecessor this snapshot named.
            tx.compares.append(Cmp(policy_key, "MOD", "EQUAL", source_policy_rev))
            tx.compares.append(Cmp(state_key, "MOD", "EQUAL", run_rev))
            tx.compares.append(Cmp(members_key, "MOD", "EQUAL", members_policy_rev))
            tx.put("policy", bytes(encoded))
            tx.charge_replay(
                _PROJ_SCOPE,
                reads.get(replay),
                live_window=self.ro["replay_window_keys"],
                source_lineage=self.binding["lineage_id"],
            )
            tx.receipt(q, phash, "OK", self.binding)
            return tx

        return T.commit(
            self.store,
            self.members,
            q=q,
            phash=phash,
            read_suffixes=["policy", replay],
            build=build,
            attempts=1,
        )

    def release(self) -> T.Outcome:
        """Import the readiness proof, then the single T-46.G conjunction."""
        status = self._status()
        if isinstance(status, T.Outcome):
            return status
        if status in ("TRAINING", "DRAINING", "CLOSED"):
            return self._replay_release()
        if status != "GENESIS":
            return T.Outcome(D.REFUSED_STATE, detail=f"{status}->TRAINING")
        if not self.sealed_blocks:
            return T.Outcome(D.REFUSED_STATE, detail="no-sealed-blocks")
        if not self._faa_ok():
            self.reason = "faa-genesis-uncommitted"
            return _stay("faa-genesis-uncommitted")
        built = self._build_proof()
        if isinstance(built, T.Outcome):
            return built
        env, body, cid = built
        imported = self._import(env, cid)
        if not imported.ok:
            return imported
        if self.crash_after_import:
            raise LeaderLost("IP-1: killed between proof import and T-46.G")
        return self._t46g(env, body, cid)

    def genesis_digest(self) -> bytes | None:
        """sha256(cbor({geometry, seed, table})) from committed own rows."""
        owns = self._owns()
        if owns is None:
            return None
        table = cbor.sorted_iarray(
            [
                {
                    "block": row["block"],
                    "holder_pid": row["holder_pid"],
                    "holder_inc": row["holder_inc"],
                    "term": row["term"],
                }
                for row in owns
            ],
            ("block",),
        )
        return hashlib.sha256(
            cbor.encode(
                {
                    "geometry": self.ro["geometry"],
                    "seed": self.ro["genesis_seed"],
                    "table": table,
                }
            )
        ).digest()

    def _status(self):
        row, _ = self.store.get(self.services.key("policy"))
        if row is None:
            return T.Outcome(D.REFUSED_POLICY, detail="no committed policy")
        try:
            return self.policy_schema.decode(row.value)["run_status"]
        except DynError as exc:
            return T.Outcome(exc.status, detail=str(exc))

    def _returned_opening(self):
        """GENESIS→OPENING is only exhaustion, and it leaves a run-state row.

        A later tick must stay OPENING. The reason field itself is still an
        ask (J5-A1-2); the committed row is the durable signal.
        """
        try:
            row, _rev = self.store.get(self.services.key("run-state"))
        except (StoreUnavailable, StoreError, AmbiguousCommit) as exc:
            return T.Outcome(D.RETRY_UNAVAILABLE, detail=str(exc))
        if row is None:
            return None
        try:
            RUN_STATE.decode(row.value)
        except DynError as exc:
            return T.Outcome(exc.status, detail=str(exc))
        self.reason = "replacements-exhausted"
        return _stay("replacements-exhausted")

    def _maybe_genesis(self) -> T.Outcome:
        if self.version == 2 and not self.opening_compares:
            return T.Outcome(D.RETRY_UNAVAILABLE, detail='original opening origin guards unavailable')
        now = self.clock()
        if not _uint(now):
            return T.Outcome(D.RECORD_REJECTED, detail="clock")
        stayed = self._returned_opening()
        if stayed is not None:
            return stayed
        m_min, reserve = self.ro.get("m_min"), self.ro.get("reserve")
        from mesh.control.learner_tier import allow_zero_learners_enabled
        from mesh.control.open_admission import allow_zero_learners as oa_allow_zero_learners
        zero_ok = allow_zero_learners_enabled(self.ro) or oa_allow_zero_learners(self.ro)
        if (not _uint(m_min) and not (zero_ok and m_min == 0)) or (not _uint(reserve) and not (zero_ok and reserve == 0)):
            self.reason = "at1-unset"
            return _stay("at1-unset")
        elapsed = now - self.opened_unix_ms
        if elapsed >= self.ro["timing"]["T_open_max"]:
            self.reason = "t-open-max"
            return _stay("t-open-max")
        if elapsed < self.ro["timing"]["T_observe"]:
            self.reason = "observing"
            return _stay("observing")
        counted = self._members()
        if isinstance(counted, T.Outcome):
            return counted
        count, digest = counted
        if count < m_min + reserve:
            self.reason = "below-m-min-reserve"
            return _stay("below-m-min-reserve")
        # The digest from this read is the pin. A later read inside the
        # conjunction refuses if those part bytes moved (IP-4).
        out = self._edge("GENESIS", reason="ready", member_digest=digest)
        if out.ok and self.ready_origin_ms is None:
            self.ready_origin_ms = now
        if out.ok:
            self.reason = "ready"
            out.detail = "ready"
        return out

    def _maybe_step0(self) -> T.Outcome:
        if self.native_opening is None:
            owns, ready_for = self._owns(), self._ready
        else:
            revision = self.store.revision()
            owns = self._owns(revision=revision)
            ready_for = self._native_ready_at(revision) if owns is not None else None
        if owns is None:
            self.reason = "genesis-table-absent"
            return _stay("genesis-table-absent")
        pending = []
        for own in owns:
            ready = ready_for(own)
            if isinstance(ready, T.Outcome):
                return ready
            if ready is None:
                pending.append(own)
        if not pending:
            return self.release()
        now = self.clock()
        if not _uint(now):
            return T.Outcome(D.RECORD_REJECTED, detail="clock")
        due = []
        for own in pending:
            origin = self._assignment_origin(own)
            if origin is None:
                # No clock to measure. Do not treat that as "not yet due":
                # a restarted supervisor would otherwise sit in awaiting-ready.
                self.reason = "ready-origin-unknown"
                return _stay("ready-origin-unknown")
            if now < origin + self.ro["timing"]["T_ready"]:
                continue
            due.append(own)
        if not due:
            self.reason = "awaiting-ready"
            return _stay("awaiting-ready")
        return self._exclude(due)

    def _assignment_origin(self, own):
        """S5-8. A replacement is timed from its T-12.R xfer start.

        Epoch-1 holders have no exclusion xfer, so they use the GENESIS commit
        clock (or the explicit restart ``ready_origin_ms``). None means that
        origin was not supplied; the caller stays ``ready-origin-unknown``.
        """
        row, _rev = self.store.get(self.ownership.key(f"xfer/{own['block']}"))
        if row is None:
            return self.ready_origin_ms
        try:
            xfer = (XFER if self.version == 1 else S.ownership_schema('xfer', self.ro)).decode(row.value)
        except DynError:
            if self.version == 2:
                raise
            return self.ready_origin_ms
        if (
            xfer["status"] == "DONE"
            and (xfer["to_pid"], xfer["to_inc"])
            == (own["holder_pid"], own["holder_inc"])
        ):
            return xfer["started_at_unix_ms"]
        return self.ready_origin_ms

    def _exclude(self, pending) -> T.Outcome:
        # A missing source is not N-12 exhaustion. The callable returning None
        # is the exhausted case and is the only path into GENESIS→OPENING.
        if self.replacement_for is None:
            self.reason = "replacement-source-absent"
            return _stay("replacement-source-absent")
        for own in pending:
            repl = self.replacement_for(own["block"], own["holder_pid"])
            if repl is None:
                return self._exhaust()
            if self.planner is None:
                return T.Outcome(D.REFUSED_STATE, detail="planner-absent")
            pid, inc = repl
            out = self.planner.exclude_unready(
                own["block"],
                own["term"],
                replacement_pid=pid,
                replacement_inc=inc,
            )
            if not out.ok:
                if (
                    out.status == D.REFUSED_DEADLINE
                    and out.detail == "replacements-exhausted"
                ):
                    return self._exhaust()
                return out
        owns = self._owns()
        if owns is None:
            self.reason = "genesis-table-absent"
            return _stay("genesis-table-absent")
        for own in owns:
            ready = self._ready(own)
            if isinstance(ready, T.Outcome):
                return ready
            if ready is None:
                self.reason = "excluded-replacing"
                return _stay("excluded-replacing")
        self.reason = "excluded-replacing"
        released = self.release()
        if released.ok:
            self.reason = "ready"
        return released

    def _exhaust(self) -> T.Outcome:
        out = self._edge("OPENING", reason="replacements-exhausted")
        if out.ok:
            self.reason = "replacements-exhausted"
            out.detail = "replacements-exhausted"
        return out

    def _faa_ok(self) -> bool:
        for name in FAA_NAMES:
            try:
                ok = self.faa(self.store, self.run_id, name)
            except (DynError, StoreError, StoreUnavailable, TypeError, ValueError):
                return False
            if ok is not True:
                return False
        return True

    def _members(self, tx=None):
        try:
            rows, revision = self.store.range_prefix(self.members.key("part/"))
        except (StoreUnavailable, StoreError, AmbiguousCommit) as exc:
            return T.Outcome(D.RETRY_UNAVAILABLE, detail=str(exc))
        if self.native_opening is not None:
            try:
                return self.native_opening.members(rows, revision=revision, now_ms=self.clock(), tx=tx)
            except DynError as exc:
                return T.Outcome(exc.status, detail=str(exc))
        allowed = set(self.ro.get("allowed_capacity_classes") or [])
        parts = []
        count = 0
        if self.version == 2 and self.cpu_ownership is None:
            return T.Outcome(D.RETRY_UNAVAILABLE, detail='opening v2 admission authority absent')
        for row in sorted(rows, key=lambda item: item.key):
            try:
                rec = M.PARTICIPANT_RECORD.decode(row.value)
            except DynError as exc:
                return T.Outcome(exc.status, detail=str(exc))
            parts.append([row.key, row.value])
            if self.version == 2:
                subjects = {r['participant_id'] for r in self.ro['cpu_execution']['subjects']}
                if rec['status'] != 'live' or rec['participant_id'] not in subjects:
                    continue
                reads = T.read(self.store, self.ownership,
                    ['policy', *self.cpu_ownership.keys(rec['participant_id'], rec['incarnation'])])
                authority = T.Txn(self.ownership)
                try:
                    pt = self.cpu_ownership.authorize(authority, reads, self.ro,
                        rec['participant_id'], rec['incarnation'], now_ms=self.clock())
                    authority.row('policy',reads.get('policy'))
                    if pt['source_digest'] != ids.sha256(row.value):
                        raise DynError(D.REFUSED_AUTH, 'opening membership differs from original CPU authority')
                except DynError as exc:
                    return T.Outcome(exc.status, detail=str(exc))
                count += 1
                if tx is not None:
                    tx.compares.extend(authority.compares)
                    tx.compares.append(Cmp(row.key, 'MOD', 'EQUAL', row.mod_revision))
                    tx.compares.append(Cmp(row.key, 'VALUE', 'EQUAL', row.value))
            elif (
                rec["status"] == "live"
                and rec["owner_eligibility"]
                and rec["capacity_class"] in allowed
            ):
                count += 1
        return count, hashlib.sha256(cbor.encode(parts)).digest()

    def _owns(self, *, revision=0, source_revision=None):
        if self.native_opening is not None:
            rows, _ = self.store.range_prefix(self.ownership.key("own/"), revision=revision)
            table = {row.key: row for row in rows}
            owners = []
            for block in self.sealed_blocks:
                row = table.get(self.ownership.key(f"own/{block}"))
                if row is None:
                    return None
                if source_revision is not None and row.mod_revision > source_revision:
                    raise DynError(D.REFUSED_PREDECESSOR, 'ownership advanced past readiness source vector')
                own = OWN.decode(row.value)
                if own['block'] != block:
                    raise DynError(D.REFUSED_BINDING, 'opening ownership key differs from block')
                owners.append(own)
            return owners
        if not self.sealed_blocks:
            return None
        if len(self.sealed_blocks) > 64:
            # Paginated / prefix read avoids exceeding max_txn_ops at B=128 blocks.
            pref_rows, _ = self.store.range_prefix(self.ownership.key("own/"))
            table = {row.key: row for row in pref_rows}
            rows = []
            for block in self.sealed_blocks:
                row = table.get(self.ownership.key(f"own/{block}"))
                if row is None:
                    return None
                rows.append(OWN.decode(row.value))
            return rows
        reads = T.read(
            self.store, self.ownership, [f"own/{block}" for block in self.sealed_blocks]
        )
        rows = []
        for block in self.sealed_blocks:
            decoded = reads.decoded(f"own/{block}", OWN)
            if decoded is None:
                return None
            rows.append(decoded)
        return rows

    def _participant(self, pid):
        row, _rev = self.store.get(self.members.key(S.rest("part", pid)))
        if row is None:
            return None
        return M.PARTICIPANT_RECORD.decode(row.value)

    def _ready_schema(self):
        from mesh.runtime.promotion_adoption import READY_RECORD

        return READY_RECORD if self.version == 1 else S.ownership_schema('ready', self.ro)

    def _ready(self, own):
        part = self._participant(own["holder_pid"])
        if part is None:
            return None
        prefix = self.ownership.key(S.rest("ready", own["block"])) + "/"
        rows, _rev = self.store.range_prefix(prefix)
        return self._signed_ready(own, part, rows)

    def _signed_ready(self, own, part, rows):
        found = []
        schema = self._ready_schema()
        for row in rows:
            try:
                verified = envelope.verify("ready", row.value, part["node_pubkey"])
                body = schema.decode(verified.body_bytes)
            except DynError:
                continue
            if (
                row.key == self.ownership.key(S.rest("ready", own["block"], body["attempt_id"]))
                and body["block"] == own["block"]
                and body["participant_id"] == own["holder_pid"]
                and body["target_inc"] == own["holder_inc"]
                and body["expected_own_term"] == own["term"]
                and body["run_genesis_id"] == self.binding["run_genesis_id"]
                and body["run_id"] == self.run_id
                and body["lineage_id"] == self.binding["lineage_id"]
            ):
                found.append((row.value, ids.cid(row.value)))
        if not found:
            return None
        if len(found) > 1:
            return T.Outcome(D.REFUSED_STATE, detail="ready-ambiguous")
        return found[0]

    def _native_ready_at(self, revision, sources=None):
        """Read every original holder and READY at the snapshot index's exact revision."""
        members, _ = self.store.range_prefix(self.members.key("part/"), revision=revision)
        holders = {row.key:row for row in members}
        rows, _ = self.store.range_prefix(self.ownership.key("ready/"), revision=revision)
        by_block = {}
        for row in rows:
            prefix, _, _ = row.key.rpartition("/")
            by_block.setdefault(prefix, []).append(row)
        if sources is not None:
            member_revision = sources[self.members.domain, self.members.partition]
            own_revision = sources[self.ownership.domain, self.ownership.partition]
            historical, _ = self.store.range_prefix(self.ownership.key("ready/"),
                                                    revision=own_revision, keys_only=True)
            original = {}
            for row in historical:
                prefix, _, _ = row.key.rpartition("/")
                original.setdefault(prefix, []).append((row.key, row.mod_revision))

        def ready_for(own):
            row = holders.get(self.members.key(S.rest("part", own["holder_pid"])))
            if row is None:
                return None
            member = M.PARTICIPANT_RECORD.decode(row.value)
            if (member["participant_id"], member["incarnation"], member["status"],
                ids.participant_id(member["node_pubkey"])) != (
                    own["holder_pid"], own["holder_inc"], "live", own["holder_pid"]):
                return None
            prefix = self.ownership.key(S.rest("ready", own["block"]))
            candidates = by_block.get(prefix, ())
            result = self._signed_ready(own, member, candidates)
            if sources is not None and isinstance(result, tuple):
                if row.mod_revision > member_revision or original.get(prefix, []) != [
                    (r.key, r.mod_revision) for r in candidates
                ]:
                    raise DynError(D.REFUSED_PREDECESSOR, 'READY or holder differs from readiness source vector')
            return result
        return ready_for

    def _build_proof(self):
        snap_row, revision = self.store.get(self.services.key("snapshot/current"))
        if self.native_opening is None:
            owns, ready_for = self._owns(), self._ready
            if owns is None:
                self.reason = "genesis-table-absent"
                return _stay("genesis-table-absent")
        if snap_row is None:
            return T.Outcome(D.REFUSED_STATE, detail="snapshot-absent")
        try:
            snap = S.SNAPSHOT_INDEX.decode(snap_row.value)
            if self.native_opening is not None:
                sources = self.native_opening.ready_source_revisions(snap, revision)
                own_revision = sources[self.ownership.domain, self.ownership.partition]
                owns = self._owns(revision=revision, source_revision=own_revision)
                if owns is None:
                    self.reason = "genesis-table-absent"
                    return _stay("genesis-table-absent")
                ready_for = self._native_ready_at(revision, sources)
        except DynError as exc:
            return T.Outcome(exc.status, detail=str(exc))
        entries = []
        for own in owns:
            try:
                ready = ready_for(own)
            except DynError as exc:
                return T.Outcome(exc.status, detail=str(exc))
            if isinstance(ready, T.Outcome):
                return ready
            if ready is None:
                self.reason = "awaiting-ready"
                return _stay("awaiting-ready")
            _env, ready_cid = ready
            entries.append(
                {
                    "block": own["block"],
                    "holder_pid": own["holder_pid"],
                    "holder_inc": own["holder_inc"],
                    "own_term": own["term"],
                    "ready_cid": ready_cid,
                }
            )
        entries = cbor.sorted_iarray(entries, ("block",))
        body = {
            "v": 1,
            "run_genesis_id": self.binding["run_genesis_id"],
            "run_id": self.run_id,
            "lineage_id": self.binding["lineage_id"],
            "sealed_block_set_digest": hashlib.sha256(
                cbor.encode(list(self.sealed_blocks))
            ).digest(),
            "source_vector_digest": snap["source_vector_digest"],
            "entries": entries,
        }
        env = envelope.sign("readiness-proof", body, self.signer)
        return env, body, ids.cid(env)

    def _import(self, env: bytes, cid: bytes) -> T.Outcome:
        suffix = S.rest("readiness", cid.hex())
        q = T.q_key("readiness-import", cid.hex())
        phash = T.payload_hash({"cid": cid, "envelope": env})
        replay = S.rest("replay", "index", _SCOPE)

        proof = None
        sources = []
        if self.native_opening is not None:
            proof = S.READINESS_PROOF.decode(envelope.verify('readiness-proof', env,
                envelope.pubkey_of_seed(self.signer)).body_bytes)
            if ids.cid(env) != cid:
                return T.Outcome(D.REFUSED_DIGEST, detail='native readiness import CID')
            sources.append('snapshot/current')

        def build(reads, suffix=suffix, env=env, q=q, phash=phash):
            if reads.get(suffix) is not None:
                raise T.Refuse(D.REFUSED_STATE, "readiness key exists without this receipt")
            tx = T.Txn(self.services)
            tx.lineage(self.binding)
            tx.policy(reads.get("policy"), supported_versions=(self.version,))
            tx.leader(self.guard, service="supervisor")
            if proof is not None:
                snap = reads.decoded('snapshot/current', S.SNAPSHOT_INDEX)
                if snap is None or snap['source_vector_digest'] != proof['source_vector_digest']:
                    raise T.Refuse(D.REFUSED_DIGEST, 'native readiness snapshot moved before import')
                tx.row('snapshot/current', reads.get('snapshot/current'))
                tx.compares.extend(self.native_opening.proof_pins(proof, snap, revision=reads.revision))
            tx.absent(suffix).put(suffix, env)
            tx.charge_replay(
                _SCOPE,
                reads.get(replay),
                live_window=self.ro["replay_window_keys"],
                source_lineage=self.binding["lineage_id"],
            )
            tx.receipt(q, phash, "OK", self.binding)
            return tx

        return T.commit(
            self.store,
            self.services,
            q=q,
            phash=phash,
            read_suffixes=["policy", "lineage", suffix, replay, self.guard.suffix, *sources],
            build=build,
            attempts=1,
        )

    def _training_semantic(self, run_term, cid, proof_digest, source_digest, genesis):
        # Policy seq/term are consequences of the release and of later refreshes.
        # The effect identity is the proof CID, so a refresh cannot hide the receipt.
        return {
            "barrier": "open",
            "from_status": "GENESIS",
            "genesis_digest": genesis,
            "proof_cid": cid,
            "ready_proof_digest": proof_digest,
            "run_state_term": run_term,
            "source_vector_digest": source_digest,
            "to_status": "TRAINING",
        }

    def _t46g(self, env: bytes, body: dict, cid: bytes) -> T.Outcome:
        if self.version == 2 and not callable(self.readiness_source):
            return T.Outcome(D.RETRY_UNAVAILABLE, detail='complete original F/FAA/READY release source absent')
        source_compares = ()
        training_started = None
        if self.version == 2:
            source = self.readiness_source(env, body)
            if 'cpu_lifecycle' in self.ro:
                from mesh.runtime.cpu_readiness import CpuReadinessCut,CpuReadinessSources
                if (type(source) is not CpuReadinessCut or type(source.source) is not CpuReadinessSources
                        or source.source is not self.readiness_source or source.proof_cid != cid):
                    return T.Outcome(D.REFUSED_RECEIPT,detail='original CPU readiness observation clock absent')
                source_compares=source.compares
                training_started=source.training_started_unix_ms
            else:source_compares=source
            if (type(source_compares) is not tuple or not source_compares
                    or any(type(c) is not Cmp for c in source_compares)):
                return T.Outcome(D.REFUSED_RECEIPT, detail='full readiness source must pin its original rows')
        digest = self.genesis_digest()
        if digest is None:
            self.reason = "genesis-table-absent"
            return _stay("genesis-table-absent")
        suffix = S.rest("readiness", cid.hex())
        replay = S.rest("replay", "index", _SCOPE)
        view = T.read(
            self.store,
            self.services,
            ["policy", "run-state", "snapshot/current", suffix, replay],
        )
        policy_row = view.get("policy")
        snap_row = view.get("snapshot/current")
        ready_row = view.get(suffix)
        if policy_row is None or snap_row is None or ready_row is None:
            return T.Outcome(D.REFUSED_STATE, detail="release rows absent")
        policy = self.policy_schema.decode(policy_row.value)
        if policy["run_status"] != "GENESIS":
            return T.Outcome(
                D.REFUSED_STATE, detail=f"{policy['run_status']}->TRAINING"
            )
        snap = S.SNAPSHOT_INDEX.decode(snap_row.value)
        if snap["source_vector_digest"] != body["source_vector_digest"]:
            return T.Outcome(D.REFUSED_DIGEST, detail="source_vector_digest")
        if self.native_opening is not None:
            try:
                source_compares += self.native_opening.proof_pins(body, snap, revision=view.revision)
            except DynError as exc:
                return T.Outcome(exc.status, detail=str(exc))
        if ready_row.value != env:
            return T.Outcome(D.REFUSED_DIGEST, detail="readiness bytes")
        prev = view.decoded("run-state", RUN_STATE)
        run_term = 1 if prev is None else prev["term"] + 1
        proof_digest = hashlib.sha256(env).digest()
        future = dict(
            policy,
            run_status="TRAINING",
            policy_seq=policy["policy_seq"] + 1,
            term=policy["term"] + 1,
            source_revision=view.revision,
        )
        semantic = self._training_semantic(
            run_term, cid, proof_digest, snap["source_vector_digest"], digest
        )
        if self.version == 2 and 'cpu_lifecycle' in self.ro:
            # This ONE original signed T-46.G effect starts the optimizer
            # liveness interval. Later policy copies/heartbeats preserve it;
            # opening work and polling never claim numerical progress.
            future['training_started_unix_ms']=training_started
            semantic['training_started_unix_ms']=training_started
        self.last_release_semantic = semantic
        out = self._commit_edge(
            view,
            future,
            {"v": 1, "term": run_term, "barrier": "open",
             "ready_proof_cid": cid, "ready_proof_digest": proof_digest},
            semantic,
            q=T.q_key("t46g", cid.hex()),
            extra=(("snapshot/current", snap_row), (suffix, ready_row)),
            source_compares=source_compares,
        )
        if out.ok:
            self.reason = "ready"
            out.detail = "ready"
        return out

    def _receipt_replay(self, q: str, *, missing: str) -> T.Outcome:
        """A0-15. The committed receipt is the effect, whatever later rows say."""
        try:
            row, revision = T.get_receipt(self.store, self.services, q)
        except (StoreUnavailable, StoreError, AmbiguousCommit, DynError) as exc:
            return T.Outcome(D.RETRY_UNAVAILABLE, detail=str(exc))
        if row is None:
            return T.Outcome(D.REFUSED_STATE, detail=missing)
        try:
            rec = S.OPERATION_RECEIPT.decode(row.value)
        except DynError as exc:
            return T.Outcome(exc.status, detail=str(exc))
        return T._receipt_outcome(row, rec["payload_hash"], revision)

    def _replay_release(self) -> T.Outcome:
        # The proof CID in run-state names the committed T-46.G. Rebuilding the
        # proof from the current snapshot or table would miss that receipt.
        try:
            row, _rev = self.store.get(self.services.key("run-state"))
        except (StoreUnavailable, StoreError, AmbiguousCommit) as exc:
            return T.Outcome(D.RETRY_UNAVAILABLE, detail=str(exc))
        if row is None:
            return T.Outcome(D.REFUSED_STATE, detail="training proof does not match")
        try:
            state = RUN_STATE.decode(row.value)
        except DynError as exc:
            return T.Outcome(exc.status, detail=str(exc))
        cid = state.get("ready_proof_cid")
        if state.get("barrier") != "open" or not isinstance(cid, bytes):
            return T.Outcome(D.REFUSED_STATE, detail="training proof does not match")
        return self._receipt_replay(
            T.q_key("t46g", cid.hex()),
            missing="training without readiness receipt",
        )

    def _edge(
        self,
        target: str,
        *,
        reason: str,
        member_digest: bytes | None = None,
        delete_suffixes=(),
    ) -> T.Outcome:
        status = self._status()
        if isinstance(status, T.Outcome):
            return status
        allowed = {
            ("OPENING", "GENESIS"),
            ("GENESIS", "OPENING"),
            ("TRAINING", "DRAINING"),
            ("DRAINING", "CLOSED"),
        }
        if (status, target) not in allowed or target == "TRAINING":
            return T.Outcome(D.REFUSED_STATE, detail=f"{status}->{target}")
        replay = S.rest("replay", "index", _SCOPE)
        view = T.read(self.store, self.services, ["policy", "run-state", replay])
        policy = self.policy_schema.decode(view.get("policy").value)
        if policy["run_status"] != status:
            return T.Outcome(D.REFUSED_STATE, detail="policy moved")
        prev = view.decoded("run-state", RUN_STATE)
        run_term = 1 if prev is None else prev["term"] + 1
        if target in ("DRAINING", "CLOSED"):
            if prev is None or prev["barrier"] != "open":
                return T.Outcome(D.REFUSED_STATE, detail="open barrier required")
            state = {
                "v": 1,
                "term": run_term,
                "barrier": "open",
                "ready_proof_cid": prev["ready_proof_cid"],
                "ready_proof_digest": prev["ready_proof_digest"],
            }
        else:
            state = {"v": 1, "term": run_term, "barrier": "closed"}
        future = dict(
            policy,
            run_status=target,
            policy_seq=policy["policy_seq"] + 1,
            term=policy["term"] + 1,
            source_revision=view.revision,
        )
        # source_revision is the read's revision, not the effect. Two identical
        # drains that straddle an unrelated write must still share one receipt.
        semantic = {
            "from_status": status,
            "policy_seq": future["policy_seq"],
            "reason": reason,
            "run_state_term": run_term,
            "term": future["term"],
            "to_status": target,
        }
        # q omits policy_seq. A later policy refresh must still find this edge.
        return self._commit_edge(
            view, future, state, semantic,
            q=T.q_key("opening", status, target),
            pin_members=member_digest,
            delete_suffixes=delete_suffixes,
        )

    def _commit_edge(
        self, view, policy, state, semantic, *, q, extra=(), pin_members=None, source_compares=(),
        delete_suffixes=(),
    ) -> T.Outcome:
        phash = T.payload_hash(semantic)
        replay = S.rest("replay", "index", _SCOPE)
        encoded_policy = self.policy_schema.encode(policy)
        encoded_state = RUN_STATE.encode(state)
        leader_compares = self._leader_compares()

        def build(
            reads,
            view=view,
            encoded_policy=encoded_policy,
            encoded_state=encoded_state,
            q=q,
            phash=phash,
            extra=extra,
            pin_members=pin_members,
        ):
            tx = T.Txn(self.services)
            tx._leader_compares = list(leader_compares)
            if pin_members is not None:
                if self.before_commit is not None:
                    self.before_commit()
                now = self.clock()
                elapsed = now - self.opened_unix_ms if _uint(now) else -1
                if not _uint(now) or elapsed >= self.ro["timing"]["T_open_max"]:
                    raise T.Refuse(D.REFUSED_STATE, "t-open-max")
                if elapsed < self.ro["timing"]["T_observe"]:
                    raise T.Refuse(D.REFUSED_STATE, "observing")
                fresh = self._members(tx)
                if isinstance(fresh, T.Outcome):
                    raise T.Refuse(fresh.status, fresh.detail)
                if fresh[1] != pin_members:
                    raise T.Refuse(D.REFUSED_STATE, "membership moved")
            live_policy = reads.get("policy")
            if live_policy is None:
                raise T.Refuse(D.REFUSED_POLICY, "policy missing")
            current = self.policy_schema.decode(live_policy.value)
            if current["run_status"] == "CLOSED":
                raise T.Refuse(D.REFUSED_POLICY, "run is CLOSED")
            if current["policy_seq"] + 1 != policy["policy_seq"]:
                raise T.Refuse(D.REFUSED_STATE, "policy_seq moved")
            tx.lineage(self.binding)
            tx.compares.extend(source_compares)
            tx.compares.extend(self.opening_compares)
            if live_policy != view.get("policy"):
                raise T.Refuse(D.REFUSED_PREDECESSOR, "original policy moved")
            tx.policy(live_policy, supported_versions=(self.version,))
            tx.leader(self.guard, service="supervisor")
            for suffix, row in (("run-state", view.get("run-state")), *extra):
                if reads.get(suffix) != row:
                    raise T.Refuse(D.REFUSED_PREDECESSOR, f"original {suffix} moved")
                tx.row(suffix, row)
            tx.put("policy", encoded_policy)
            tx.put("run-state", encoded_state)
            for dsuf in delete_suffixes:
                tx.delete(str(dsuf))
            _ovf = getattr(tx, "_overflow_lease_pins", None)
            if _ovf and policy.get("run_status") == "GENESIS":
                tx.put(
                    _GENESIS_GUARD_SUFFIX,
                    cbor.encode({"v": 1, "pins": [[c.key, int(c.value)] for c in _ovf]}),
                )
            if self.version == 2:
                from mesh.control.policy_decision import put_decision
                put_decision(tx, reads.get('policy').value, encoded_policy,
                    q=q, phash=phash, signer=self.signer, binding=self.binding)
            tx.charge_replay(
                _SCOPE,
                reads.get(replay),
                live_window=self.ro["replay_window_keys"],
                source_lineage=self.binding["lineage_id"],
            )
            tx.receipt(q, phash, "OK", self.binding)
            # Collapse redundant VALUE/VERSION predicates on local services rows
            # already pinned by positive MOD == mod_revision (same MVCC rule as
            # NativeReadinessSources, keeping every external/lease/absence guard).
            from mesh.runtime.native_training_reads import pin_checked_versions, pin_local_versions
            pin_local_versions(tx, reads)
            # Independent source validators can pin the same original row.
            # Deduplicate only identical predicates, preserving every guard.
            tx.compares = list(dict.fromkeys(tx.compares))
            if tx.op_count > tx.max_ops and reads.revision > 0:
                import time as _time
                from mesh.runtime.committed_reads import ReadBudget
                _dl = _time.monotonic() + float(self.ro["limits"]["rpc_query_deadline_ms"]) / 1000.0
                pin_checked_versions(self.store, tx, revision=reads.revision, budget=ReadBudget(_dl))
                tx.compares = list(dict.fromkeys(tx.compares))
            if tx.op_count > tx.max_ops and policy.get("run_status") == "TRAINING":
                # For B >= 4 founding owners, verify write-once immutable opening
                # receipts/assignments in leader-guarded witness txns (same pattern as
                # commit_paged_lease_checks) so all live own/ready/member/lease pins
                # remain inline within max_txn_ops.
                from mesh.control.client import Put as _Put
                from mesh.runtime.native_initial_composition import cleanup_witness_keys
                _imm_tokens = ("/op/opening-ready.", "/op/genesis-assignment.", "/receipt/ready/", "/assignment/")
                _imm = [
                    c for c in tx.compares
                    if c.target == "MOD" and c.result == "EQUAL" and c.value > 0
                    and any(tok in c.key for tok in _imm_tokens)
                ]
                if len(_imm) > 2:
                    _imm_set = set(_imm)
                    _lead = list(leader_compares or ())
                    _chunk_sz = max(1, 90 - len(_lead) - 1)
                    _wsufs: list[str] = []
                    _wcmps: list = []
                    for _pidx, _off in enumerate(range(0, len(_imm), _chunk_sz)):
                        _ch = _imm[_off : _off + _chunk_sz]
                        _wsuf = f"opening-t46g-witness/{_pidx}"
                        _wkey = self.services.key(_wsuf)
                        _wres = self.store.txn(
                            [*_lead, *_ch],
                            [_Put(_wkey, f"{_pidx}:{len(_ch)}".encode())],
                        )
                        if not bool(getattr(_wres, "succeeded", False)):
                            cleanup_witness_keys(self.store, self.services, _wsufs, leader_compares=_lead)
                            raise T.Refuse(D.REFUSED_PREDECESSOR, "immutable opening witness check failed")
                        _wsufs.append(_wsuf)
                        _wcmps.append(Cmp(_wkey, "MOD", "EQUAL", int(_wres.revision)))
                    tx.compares = [c for c in tx.compares if c not in _imm_set] + _wcmps
                    for _ws in _wsufs:
                        tx.delete(_ws)
                    tx._witness_suffixes = list(getattr(tx, "_witness_suffixes", ())) + _wsufs
            return tx

        read_suffixes = ["policy", "run-state", "lineage", replay, self.guard.suffix]
        read_suffixes.extend(suffix for suffix, _row in extra)
        overflow_holder: list = []
        witness_holder: list[str] = []

        def _build_and_capture(reads):
            tx = build(reads)
            overflow_pins = getattr(tx, "_overflow_lease_pins", None)
            if overflow_pins:
                overflow_holder.clear()
                overflow_holder.extend(overflow_pins)
            w_sufs = getattr(tx, "_witness_suffixes", None)
            if w_sufs:
                witness_holder.clear()
                witness_holder.extend(w_sufs)
            return tx

        try:
            out = T.commit(
                self.store,
                self.services,
                q=q,
                phash=phash,
                read_suffixes=read_suffixes,
                build=_build_and_capture,
                attempts=1,
            )
        except T.LimitExceeded as exc:
            if witness_holder:
                from mesh.runtime.native_initial_composition import cleanup_witness_keys
                cleanup_witness_keys(
                    self.store, self.services, witness_holder, leader_compares=leader_compares,
                )
            # The final budget includes enablement and every original source
            # compare. An oversized edge has not been submitted to etcd.
            return T.Outcome(exc.status, detail=str(exc))
        if not out.ok:
            if witness_holder:
                from mesh.runtime.native_initial_composition import cleanup_witness_keys
                cleanup_witness_keys(
                    self.store, self.services, witness_holder, leader_compares=leader_compares,
                )
            return out
        if out.ok and overflow_holder and policy.get("run_status") == "GENESIS":
            guard_err = self._resolve_genesis_guard(revision_hint=int(out.revision))
            if guard_err is not None:
                return guard_err
        return out
