"""J's partition-local planner effects, CONTRACTS A1/A2/A7/A8/A9/A10.

I supplies exact-state verification and global capacity reservations; E supplies
immutable CID reads and the compared local durability receipts. Neither a watch,
a heartbeat nor a successful read alone can authorize an ownership effect.
T-16/T-21 activation and T-23 publication remain participant effects, outside J.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

from mesh.control import members as M
from mesh.control import projection as P
from mesh.control import schema as S
from mesh.control import txn as T
from mesh.control.client import Row, StoreError, StoreUnavailable
from mesh.wire import cbor, ids
from mesh.wire.status import DynError
from mesh.wire.status import DynStatus as D

from . import ElectedService


def _suspend_clock():
    """Suspend-inclusive elapsed milliseconds on the Stage 1 Linux/Mac hosts."""
    if hasattr(time, "CLOCK_BOOTTIME"):
        return lambda: time.clock_gettime_ns(time.CLOCK_BOOTTIME) // 1_000_000
    import ctypes
    import sys

    if sys.platform != "darwin":
        raise ValueError(
            "a suspend-inclusive elapsed_clock is required on this platform"
        )

    class Timebase(ctypes.Structure):
        _fields_ = [("numer", ctypes.c_uint32), ("denom", ctypes.c_uint32)]

    kernel = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
    base = Timebase()
    if kernel.mach_timebase_info(ctypes.byref(base)) != 0 or base.denom == 0:
        raise RuntimeError("cannot establish suspend-inclusive elapsed clock")
    kernel.mach_continuous_time.restype = ctypes.c_uint64
    return lambda: kernel.mach_continuous_time() * base.numer // base.denom // 1_000_000


OWN = M.record(
    "own-row",
    "block:uint holder_pid:tstr holder_inc:uint term:uint state:tstr "
    "replicas:[map] xfer_attempt?:tstr reason?:tstr retained_manifest_cid?:cid",
)
XFER = M.record(
    "xfer-record",
    "block:uint attempt_id:hex32 kind:tstr from_pid:tstr from_inc:uint "
    "to_pid:tstr to_inc:uint term:uint expected_own_term:uint source_term:uint destination_term:uint "
    "attempt_active:bool parked_reason?:tstr retry_count:uint deadline_unix_ms:unix_ms "
    "started_at_unix_ms:unix_ms elapsed_budget_ms:uint recovery_generation:uint manifest_cid?:cid "
    "head_digest?:digest cut_fold_seq:uint rank_count:uint ready_digest?:digest state_digest?:digest "
    "prior_attempt_digest?:digest status:tstr",
)
SLOT = M.record(
    "ownership-slot",
    "participant_id:tstr incarnation:uint reservation_id:tstr "
    "workflow_id:tstr attempt_id:hex32 block:uint",
)
ALARM = M.record(
    "ownership-alarm",
    "term:uint scope:tstr reason:tstr missing_cids:[cid] "
    "incident_id:tstr state:tstr first_evidence:digest decision_binding:digest committed_head_digest:digest",
)


@dataclass(frozen=True)
class Recovery:
    """Result of E/I verification, consumed only with the exact local rows pinned.

    rows MUST include the local receipt binding the exact current head and, if
    selected, the sealed manifest. The trusted verifier validates signatures,
    readback, lineage, cut, all state components and rank geometry (A2-02/05/06).
    REFUSED_RECEIPT means proven manifest ineligibility at the compared receipt
    rows. Transport/replica-unreachable conditions MUST be RETRY_UNAVAILABLE,
    never REFUSED_RECEIPT: degraded parking has no exit until T-12.S lands.
    A missing byte/transport timeout is never a durability-loss proof.
    """

    head_digest: bytes
    rows: tuple[Row, ...]
    state_digest: bytes
    rank_digests: tuple[bytes, ...]
    manifest_cid: bytes | None = None


class Planner:
    """Planner effects under ownership E(planner), with no alternate authority.

    verify_recovery(own, head, xfer) -> Recovery is the I/E proof seam.
    read_blob(cid) -> bytes fetches immutable SourceCopy payloads.
    reservation_for(block,pid,inc,attempt_id) -> reservation_id|None supplies an
    ALREADY committed T-11.R/T-58 reservation, never an advisory free-slot count.
    verify_policy(eligibility,policy,capacity_entry) must verify the sealed AT-1
    class/caps and recovery_generation against the compared policy (A9-06).
    verify_safe_point(own,head,row) -> True must verify the donor's token boundary,
    last committed fold and exact own/head binding. T-13 refuses without it.
    Unavailable proof transport raises DynError(RETRY_UNAVAILABLE); False means
    proven ineligibility, not an unreachable producer.
    Part B has no SafePoint schema/producer yet; no record shape is invented here.
    These are required dependencies, with no permissive default implementation.
    """

    def __init__(
        self,
        store,
        partition,
        binding,
        leader,
        run_object,
        *,
        read_blob,
        verify_recovery,
        reservation_for,
        verify_policy,
        verify_safe_point=None,
        clock=None,
        elapsed_clock=None,
        cpu_ownership=None,
        cpu_handoff_inputs=None,
    ):
        if partition.domain != "ownership":
            raise ValueError("ownership partition required")
        T.require_service(leader, partition, "planner")
        self.store, self.p, self.binding, self.leader, self.ro = (
            store,
            partition,
            binding,
            leader,
            run_object,
        )
        self.read_blob, self.verify_recovery = read_blob, verify_recovery
        self.reservation_for, self.verify_policy = reservation_for, verify_policy
        self.verify_safe_point = verify_safe_point
        self.clock = clock or (lambda: time.time_ns() // 1_000_000)
        self.elapsed_clock = elapsed_clock or _suspend_clock()
        if cpu_ownership is not None:
            from .cpu_ownership import CpuOwnership
            M.require(type(cpu_ownership) is CpuOwnership and cpu_ownership.raw == S.RUN_OBJECTS.encode(run_object),D.REFUSED_POLICY)
        if cpu_handoff_inputs is not None:
            from .cpu_handoff_source import CpuHandoffInputGuard
            M.require(cpu_ownership is not None and type(cpu_handoff_inputs) is CpuHandoffInputGuard,D.REFUSED_POLICY)
        self.cpu_handoff_inputs = cpu_handoff_inputs
        self.xfer_schema = XFER if run_object["v"] == 1 else S.ownership_schema("xfer",run_object)
        self.cpu_ownership = cpu_ownership
        self._observed = {}
        self._pending = {}

    def current_block_owner(self, block: int, *, revision: int | None = None) -> dict | None:
        """Read current ownership row for ``block`` from verified ownership epoch when sealed, else ``own/<block>``."""
        from mesh.control.ownership_epoch import dynamic_ownership_epochs_enabled, read_live_own_rows

        if dynamic_ownership_epochs_enabled(self.ro):
            live = read_live_own_rows(self.store, self.ro, revision=revision)
            if live is None:
                return None
            rows, _ep, _rev = live
            for row in rows:
                if int(row["block"]) == int(block):
                    return row
            return None
        row, _ = self.store.get(self.p.key(f"own/{int(block)}"), revision=revision)
        return None if row is None else OWN.decode(row.value)

    def _effect(self, block, own_term, name, payload, suffixes, change):
        from mesh.control.ownership_epoch import dynamic_ownership_epochs_enabled

        if dynamic_ownership_epochs_enabled(self.ro):
            return T.Outcome(
                D.REFUSED_POLICY,
                detail="validator-signed ownership epochs own block transitions for this run",
            )
        request = (own_term, name, payload, suffixes, change)
        prior = self._pending.get(block)
        if prior is not None and prior[:3] != request[:3]:
            return T.Outcome(
                D.UNKNOWN_COMMIT, detail="resolve the original planner request first"
            )
        self._pending[block] = request
        scope = f"planner.{block}"
        index = S.rest("replay", "index", scope)
        q = T.q_key("planner", block, own_term, name)
        semantic = dict(block=block, own_term=own_term, effect=name, **payload)
        phash = T.payload_hash(semantic)

        def build(r):
            own = r.decoded(f"own/{block}", OWN)
            M.require(
                own is not None and own["block"] == block and own["term"] == own_term,
                D.REFUSED_TERM,
            )
            tx = (
                T.Txn(self.p)
                .lineage(self.binding)
                .policy(r.get("policy"), supported_versions=(2,) if self.cpu_ownership is not None else (1,))
                .leader(self.leader, service="planner")
            )
            tx.row(f"own/{block}", r.get(f"own/{block}")).row(
                f"xfer/{block}", r.get(f"xfer/{block}")
            )
            x = r.decoded(f"xfer/{block}", self.xfer_schema)
            M.require(
                own["state"]
                in ("ACTIVE", "HANDOFF", "SEALED", "ORPHANED", "ADOPTING", "FROZEN")
                and own["replicas"] == [],
                D.REFUSED_STATE,
            )
            if x is not None:
                M.require(
                    x["block"] == block
                    and x["kind"] in ("handoff", "failover")
                    and x["status"] in ("OPEN", "DONE", "ABORTED")
                    and x["rank_count"] == self.ro["rank_count"],
                    D.REFUSED_ATTEMPT,
                )
                if x["status"] == "OPEN":
                    M.require(x["expected_own_term"] == own["term"], D.REFUSED_TERM)
            change(tx, r, own, x)
            tx.charge_replay(
                scope,
                r.get(index),
                live_window=self.ro["limits"]["replay_window_keys"],
                source_lineage=self.binding["lineage_id"],
            )
            tx.receipt(q, phash, "OK", self.binding)
            return tx

        try:
            out = T.commit(
                self.store,
                self.p,
                q=q,
                phash=phash,
                read_suffixes=[
                    f"own/{block}",
                    f"xfer/{block}",
                    "policy",
                    index,
                    *suffixes,
                ],
                build=build,
                attempts=1,
                retry_min_ms=self.ro["limits"]["cas_retry_min_ms"],
                retry_max_ms=self.ro["limits"]["cas_retry_max_ms"],
            )
        except DynError as exc:
            out = T.Outcome(exc.status, detail=str(exc))
        if out.status not in (D.UNKNOWN_COMMIT, D.RETRY_UNAVAILABLE):
            self._pending.pop(block, None)
        return out

    def _auth_keys(self, pid, inc):
        if self.cpu_ownership is not None:
            return self.cpu_ownership.keys(pid,inc)
        return [
            S.rest("pterm", pid),
            S.rest("auth", pid, inc),
            S.rest("owner-eligibility", pid),
        ]

    def _authorize(self, tx, r, pid, inc, *, require_eligibility=True):
        if self.cpu_ownership is not None:
            # The distinct CPU policy never manufactures hardware eligibility.
            # Its complete original member/auth/source/cursor/fence conjunction
            # is in this very planner transaction for both donor and target.
            pt = self.cpu_ownership.authorize(tx,r,self.ro,pid,inc,now_ms=self.clock())
            from .cpu_handoff_planner import CpuPlannerEligibility
            return pt, CpuPlannerEligibility(pid,inc,self.cpu_ownership.raw) if require_eligibility else None
        pk, ak, ek = self._auth_keys(pid, inc)
        pt, auth, eligibility = (
            r.decoded(pk, M.PARTICIPANT_TERM),
            r.decoded(ak, M.AUTH_KEY),
            r.decoded(ek, M.OWNER_ELIGIBILITY) if require_eligibility else None,
        )
        M.require(
            pt is not None and auth is not None and r.get(ak).lease > 0, D.REFUSED_AUTH
        )
        M.require(
            pt["status"] == "live"
            and pt["incarnation"] == inc
            and auth["participant_id"] == pid
            and auth["incarnation"] == inc
            and auth["participant_term"] == pt["participant_term"]
            and int(auth["lease_id"]) == r.get(ak).lease,
            D.REFUSED_AUTH,
        )
        tx.row(pk, r.get(pk)).present(ak).lease(ak, r.get(ak).lease)
        if require_eligibility:
            M.require(
                eligibility is not None
                and eligibility["owner_eligibility"]
                and eligibility["participant_id"] == pid
                and eligibility["incarnation"] == inc
                and eligibility["participant_term"] == pt["participant_term"],
                D.REFUSED_ROLE,
            )
            tx.row(ek, r.get(ek))
        return pt, eligibility

    def _slots(self, xfer):
        if xfer is None or xfer["status"] != "OPEN" or not xfer["attempt_active"]:
            return []
        return [
            S.rest("donor-slot", xfer["from_pid"]),
            S.rest("target-slot", xfer["to_pid"]),
        ]

    def _release(self, tx, r, xfer, *, keep_donor=False, successor_attempt=None):
        for suffix in self._slots(xfer):
            row = r.get(suffix)
            tx.row(suffix, row)  # absent-slot arms are explicit Z(slot)
            if row is None:
                continue
            value = SLOT.decode(row.value)
            M.require(
                value["attempt_id"] == xfer["attempt_id"]
                and value["block"] == xfer["block"],
                D.REFUSED_ATTEMPT,
            )
            if keep_donor and suffix.startswith("donor-slot/"):
                tx.put(suffix, SLOT.encode(dict(value, attempt_id=successor_attempt)))
                continue
            terminal = {
                "v": 1,
                "term": 1,
                "participant_id": value["participant_id"],
                "incarnation": value["incarnation"],
                "reservation_id": value["reservation_id"],
                "workflow_id": value["workflow_id"],
                "attempt_id": xfer["attempt_id"],
                "state": "RELEASED",
            }
            terminal["decision_digest"] = M.digest(terminal)
            key = S.rest("terminal-slot", value["reservation_id"])
            tx.absent(key).put(key, M.TERMINAL_SLOT.encode(terminal)).delete(suffix)

    def _archive(self, tx, old):
        if old is not None and old["status"] == "OPEN" and old["attempt_active"]:
            # [DECISION] Terminal prior attempts are immutable under this block's
            # workflow namespace. They are not another ownership authority.
            key = S.rest("attempt", old["block"], old["attempt_id"])
            tx.absent(key).put(
                key, self.xfer_schema.encode(dict(old, status="ABORTED", attempt_active=False))
            )

    def _head(self, tx, r, block):
        row = r.get(f"head/{block}")
        M.require(row is not None, D.REFUSED_RECEIPT)
        head = cbor.decode(row.value)
        M.require(isinstance(head, dict) and head["block"] == block, D.REFUSED_DIGEST)
        tx.row(f"head/{block}", row)
        return head, M.digest(row.value)

    def _recovery(self, tx, r, own, head, xfer):
        proof = self.verify_recovery(own, head, xfer)
        M.require(
            isinstance(proof, Recovery)
            and proof.rows
            and proof.head_digest == M.digest(cbor.encode(head))
            and isinstance(proof.state_digest, bytes)
            and len(proof.state_digest) == 32
            and len(proof.rank_digests) == self.ro["rank_count"]
            and all(isinstance(d, bytes) and len(d) == 32 for d in proof.rank_digests),
            D.REFUSED_RECEIPT,
        )
        if xfer and xfer["status"] == "OPEN" and "manifest_cid" in xfer:
            M.require(
                proof.manifest_cid == xfer["manifest_cid"]
                and xfer["cut_fold_seq"] == head["fold_seq"],
                D.REFUSED_RECEIPT,
                "eligible sealed manifest must win over reconstruction",
            )
        else:
            M.require(
                proof.manifest_cid is None,
                D.REFUSED_RECEIPT,
                "manifest proof requires a pinned OPEN carrier",
            )
        for row in proof.rows:
            # Pin precisely the row the verifier checked. A replaced receipt
            # causes the final CAS to fail even if its signatures were valid.
            suffix = self.p.suffix_of(row.key)
            M.require(suffix.startswith("receipt/"), D.REFUSED_RECEIPT)
            tx.row(suffix, row)
        return proof

    def orphan(self, block, own_term):
        r = T.read(self.store, self.p, [f"own/{block}", f"xfer/{block}"])
        own = r.decoded(f"own/{block}", OWN)
        if own is None:
            return T.Outcome(D.REFUSED_STATE)
        pid, inc = own["holder_pid"], own["holder_inc"]
        old = r.decoded(f"xfer/{block}", self.xfer_schema)
        ak, pk = S.rest("auth", pid, inc), S.rest("pterm", pid)
        fk, ck = S.rest("fence", pid, inc), S.rest("source", "member", pid)

        def change(tx, r, own, x):
            M.require(
                own["state"] in ("ACTIVE", "HANDOFF", "SEALED")
                and (own["holder_pid"], own["holder_inc"]) == (pid, inc),
                D.REFUSED_STATE,
            )
            pt = r.decoded(pk, M.PARTICIPANT_TERM)
            M.require(r.get(ak) is None, D.REFUSED_AUTH)
            if pt is None:
                fence = r.decoded(fk, M.FENCE_RECORD)
                floor = r.decoded(ck, M.PROJECTION_CURSOR)
                M.require(
                    fence is not None
                    and floor is not None
                    and fence["participant_id"] == pid
                    and fence["incarnation"] == inc
                    and floor["source_lineage"] == self.binding["lineage_id"]
                    and floor["floor_generation"] >= fence["source_generation"] > 0,
                    D.REFUSED_AUTH,
                )
                tx.row(fk, r.get(fk)).row(ck, r.get(ck))
            else:
                M.require(pt["incarnation"] >= inc, D.REFUSED_AUTH)
            tx.absent(ak).row(pk, r.get(pk))
            new = dict(own, state="ORPHANED", term=own["term"] + 1)
            new.pop("xfer_attempt", None)
            if own["state"] == "SEALED":
                head, hd = self._head(tx, r, block)
                try:
                    M.require(
                        x is not None and x["status"] == "OPEN" and "manifest_cid" in x,
                        D.REFUSED_RECEIPT,
                    )
                    self._recovery(tx, r, own, head, x)
                except (T.Refuse, DynError) as exc:
                    if exc.status not in (D.REFUSED_RECEIPT, D.REFUSED_DIGEST):
                        raise
                    # C-RC2-32: only independently verified HEAD recovery permits
                    # this degraded park. Transport failure is not byte-loss proof.
                    self._recovery(tx, r, own, head, None)
                    self._release(tx, r, x)
                    self._archive(tx, x)
                    new["state"] = "SEALED"
                    if x is not None:
                        parked = dict(
                            x,
                            status="ABORTED",
                            term=x["term"] + 1,
                            expected_own_term=new["term"],
                            attempt_active=False,
                            parked_reason="manifest-ineligible",
                            head_digest=hd,
                            prior_attempt_digest=M.digest(x),
                            attempt_id=M.digest(
                                {
                                    "block": block,
                                    "term": new["term"],
                                    "manifest-ineligible": hd,
                                }
                            ).hex()[:32],
                        )
                        parked.pop("manifest_cid", None)
                        tx.put(f"xfer/{block}", self.xfer_schema.encode(parked))
                    self._alarm(tx, r, block, "manifest-ineligible", hd, own_term)
                    tx.put(f"own/{block}", OWN.encode(new))
                    return
                self._release(tx, r, x)
                self._archive(tx, x)
                parked_id = M.digest(
                    {"block": block, "term": new["term"], "lost": pid}
                ).hex()[:32]
                tx.put(
                    f"xfer/{block}",
                    self.xfer_schema.encode(
                        dict(
                            x,
                            term=x["term"] + 1,
                            expected_own_term=new["term"],
                            attempt_active=False,
                            attempt_id=parked_id,
                            prior_attempt_digest=M.digest(x),
                            parked_reason="no-capacity",
                        )
                    ),
                )
            elif x is not None:
                self._release(tx, r, x)
                self._archive(tx, x)
                tx.put(
                    f"xfer/{block}",
                    self.xfer_schema.encode(
                        dict(
                            x,
                            term=x["term"] + 1,
                            status="ABORTED",
                            attempt_active=False,
                        )
                    ),
                )
            tx.put(f"own/{block}", OWN.encode(new))

        return self._effect(
            block,
            own_term,
            "T-12",
            {},
            [ak, pk, fk, ck, f"head/{block}", f"alarm/{block}", *self._slots(old)],
            change,
        )

    def _capacity(self, tx, r, *, verified_payload=None):
        row = r.get("capacity-copy")
        M.require(row is not None, D.REFUSED_CAPACITY)
        copy = P.SOURCE_COPY.decode(row.value)
        M.require(
            copy["copy_kind"] == "capacity"
            and copy["source_domain"] == "members"
            and copy["source_lineage"] == self.binding["lineage_id"],
            D.REFUSED_BINDING,
        )
        raw = self.read_blob(copy["payload_cid"])
        if raw is None:
            raw = verified_payload
        M.require(
            type(raw) is bytes and ids.cid(raw) == copy["payload_cid"]
            and ids.sha256(raw) == copy["payload_digest"],
            D.REFUSED_DIGEST,
        )
        values = cbor.decode(raw)
        M.require(isinstance(values, list), D.RECORD_REJECTED)
        cbor.check_iarray(values, ("participant_id",))
        required = {
            "participant_id",
            "active_donor_count",
            "active_target_count",
            "byte_limit",
            "block_limit",
            "recovery_generation",
        }
        for value in values:
            M.require(set(value) == required, D.RECORD_REJECTED)
            for key in required - {"participant_id"}:
                M.require(
                    type(value[key]) is int and value[key] >= 0, D.RECORD_REJECTED
                )
        tx.row("capacity-copy", row)
        return values

    def _free(self, value):
        return (
            value["active_target_count"] < self.ro["limits"]["adoptions_per_target"]
            and value["block_limit"] > 0
            and value["byte_limit"] > 0
        )

    def _reserved_capacity(self, value):
        # T-11.R has already charged this request's reservation to the source
        # counter. The exact compared reservation below proves which slot is
        # ours; a count of one is valid under the one-adoption limit (N-34).
        return (
            value["active_target_count"] <= self.ro["limits"]["adoptions_per_target"]
            and value["block_limit"] > 0
            and value["byte_limit"] > 0
        )

    def _alarm(self, tx, r, block, reason, hd, own_term):
        # C-RC2-33: B3.10.9's enum binds. first_evidence / parked_reason carry
        # the incident taxonomy; OwnRow.reason stays the B3.6 no-capacity value.
        key = f"alarm/{block}"
        old = r.decoded(key, ALARM)
        tx.row(key, r.get(key))
        binding = {
            "incident_id": str(block),
            "reason": "degraded",
            "committed_head_digest": hd,
        }
        alarm = {
            "v": 1,
            "term": (old["term"] + 1 if old else 1),
            "scope": f"ownership/{self.p.partition}/{block}",
            "reason": "degraded",
            "missing_cids": [],
            "incident_id": str(block),
            "state": "OPEN",
            "first_evidence": M.digest({"reason": reason, "own_term": own_term}),
            "decision_binding": M.digest(binding),
            "committed_head_digest": hd,
        }
        tx.put(key, ALARM.encode(alarm))

    @staticmethod
    def _exclusion_spent(xfer, now):
        """Durable N-12 time since this xfer's committed start, plus stored spend."""
        if xfer is None:
            return 0
        delta = max(0, now - xfer["started_at_unix_ms"])
        return xfer["elapsed_budget_ms"] + delta

    def _budget(self, block, x):
        # A2-08 permits a fresh interval on planner failover. Observations are
        # process-local: repeated restarts can undercount persisted active time.
        # Journaling each scan needs a contract row; no invented effect here.
        now = self.elapsed_clock()
        key = (block, x["attempt_id"])
        first, last = self._observed.get(key, (now, now))
        if now < last:
            first = now  # continuity lost: wait a fresh full interval, A2-08
        self._observed[key] = first, now
        return max(0, now - first), self.clock()

    def _duration(self, state, x):
        named = self.ro["timing"]["T_seal" if state == "HANDOFF" else "T_ready"]
        return min(named, max(0, x["deadline_unix_ms"] - x["started_at_unix_ms"]))

    def _trigger(self, tx, r, own, x):
        M.require(
            x is not None and x["status"] == "OPEN" and x["attempt_active"],
            D.REFUSED_ATTEMPT,
        )
        elapsed, now = self._budget(own["block"], x)
        ak = S.rest("auth", x["to_pid"], x["to_inc"])
        if r.get(ak) is None:
            tx.absent(ak)  # R2 / F4 loss arm, independent from deadline
        else:
            duration = self._duration(own["state"], x)
            M.require(
                now >= x["deadline_unix_ms"] and elapsed >= duration, D.REFUSED_DEADLINE
            )
        return x["elapsed_budget_ms"] + elapsed, now

    def handoff_start(
        self,
        block,
        own_term,
        *,
        attempt_id,
        donor_pid,
        donor_inc,
        target_pid,
        target_inc,
        head_digest,
        safe_point_digest,
        donor_reservation_id,
        target_reservation_id,
    ):
        """S-01 / T-13.C/U: one planner conjunction at an exact token boundary.

        The caller supplies stable request identities/digests, including on
        replay. A/I must already have projected both global reservations and
        preclaimed donor-slot for this attempt. Only that exact existing slot
        satisfies R(donor-slot); an absent/busy slot never becomes an idle arm.
        The safe-point verifier is a required production seam, not a bool flag
        from a caller or an invented SafePoint schema. Current tests are fixture
        producers pending the Part B / A / I asks (C-RC2-37(a), A10, N-34).
        """
        dk, tk = S.rest("donor-slot", donor_pid), S.rest("target-slot", target_pid)
        sk = f"safe-point/{block}"
        reservations = (
            ("donor", donor_pid, donor_inc, donor_reservation_id),
            ("target", target_pid, target_inc, target_reservation_id),
        )
        keys = [
            f"head/{block}",
            sk,
            dk,
            tk,
            "capacity-copy",
            *(self._auth_keys(donor_pid,donor_inc) if self.cpu_ownership is not None else self._auth_keys(donor_pid,donor_inc)[:2]),
            *self._auth_keys(target_pid, target_inc),
            *[S.rest("reservation-copy", rid) for _, _, _, rid in reservations],
            *(self.cpu_handoff_inputs.keys() if self.cpu_handoff_inputs is not None else ()),
        ]

        def change(tx, r, own, x):
            M.require(own["state"] == "ACTIVE", D.REFUSED_STATE)
            M.require(
                (own["holder_pid"], own["holder_inc"]) == (donor_pid, donor_inc),
                D.REFUSED_TERM,
            )
            M.require(
                donor_pid != target_pid
                and donor_reservation_id != target_reservation_id,
                D.REFUSED_CAPACITY,
            )
            M.require(
                x is None
                or (
                    x["status"] in ("DONE", "ABORTED")
                    and not x["attempt_active"]
                    and x["attempt_id"] != attempt_id
                ),
                D.REFUSED_ATTEMPT,
            )
            source, _ = self._authorize(
                tx, r, donor_pid, donor_inc, require_eligibility=False
            )
            destination, eligibility = self._authorize(tx, r, target_pid, target_inc)
            M.require(
                all(
                    pt["participant_id"] == pid
                    and pt["role"] == "trainer"
                    and pt["effect_scope"] == "participant"
                    for pt, pid in ((source, donor_pid), (destination, target_pid))
                ),
                D.REFUSED_ROLE,
            )
            head, hd = self._head(tx, r, block)
            point = r.get(sk)
            M.require(
                hd == head_digest
                and point is not None
                and M.digest(point.value) == safe_point_digest
                and self.verify_safe_point is not None,
                D.REFUSED_RECEIPT,
            )
            M.require(
                self.verify_safe_point(own, head, point) is True, D.REFUSED_RECEIPT
            )
            tx.row(sk, point)
            verified_capacity = None
            if self.cpu_ownership is not None:
                M.require(self.cpu_handoff_inputs is not None,D.REFUSED_RECEIPT)
                verified_capacity = self.cpu_handoff_inputs.conjoin(tx,r,own,head)
            capacities = {v["participant_id"]: v for v in self._capacity(tx, r, verified_payload=verified_capacity)}
            donor, target = capacities.get(donor_pid), capacities.get(target_pid)
            M.require(
                donor is not None
                and target is not None
                and 0
                < donor["active_donor_count"]
                <= self.ro["limits"]["handoffs_per_donor"]
                and 0 < target["active_target_count"]
                and self._reserved_capacity(target),
                D.REFUSED_CAPACITY,
            )
            policy = S.POLICY_COPIES.decode(r.get("policy").value)
            M.require(self.verify_policy(eligibility, policy, target), D.REFUSED_POLICY)
            slots = {}
            for role, pid, inc, rid in reservations:
                rk = S.rest("reservation-copy", rid)
                reservation = r.decoded(rk, M.CAPACITY_RESERVATION)
                M.require(
                    reservation is not None
                    and reservation["state"] == "RESERVED"
                    and reservation["participant_id"] == pid
                    and reservation["incarnation"] == inc
                    and reservation["reservation_id"] == rid
                    and reservation["workflow_id"] == attempt_id
                    and reservation["block"] == block
                    and reservation["slot_kind"] == role
                    and reservation["destination_partition"] == self.p.label,
                    D.REFUSED_CAPACITY,
                )
                preimage = {
                    k: reservation[k]
                    for k in (
                        "participant_id",
                        "incarnation",
                        "reservation_id",
                        "slot_kind",
                        "block",
                    )
                }
                M.require(
                    reservation["capacity_proof"] == M.digest(preimage),
                    D.REFUSED_RECEIPT,
                )
                tx.row(rk, r.get(rk))
                slots[role] = {
                    "v": 1,
                    "participant_id": pid,
                    "incarnation": inc,
                    "reservation_id": rid,
                    "workflow_id": attempt_id,
                    "attempt_id": attempt_id,
                    "block": block,
                }
            # [DECISION] Until A allocates the slot producer, accept only the
            # exact preclaim for this request. Do not invent Z(donor-slot).
            M.require(r.get(dk) is not None, D.REFUSED_CAPACITY)
            M.require(
                SLOT.decode(r.get(dk).value) == slots["donor"], D.REFUSED_CAPACITY
            )
            M.require(r.get(tk) is None, D.REFUSED_CAPACITY)
            tx.row(dk, r.get(dk)).put(dk, SLOT.encode(slots["donor"]))
            tx.absent(tk).put(tk, SLOT.encode(slots["target"]))
            if x is not None:
                # T-13.U keeps an existing terminal archive immutable. T-15
                # may already have archived the attempt before its final term
                # and elapsed-budget update; that remains the same attempt.
                key = S.rest("attempt", block, x["attempt_id"])
                try:
                    archive, _ = self.store.get(self.p.key(key), revision=r.revision)
                except (StoreError, StoreUnavailable) as exc:
                    raise DynError(D.RETRY_UNAVAILABLE, str(exc)) from None
                tx.row(key, archive)
                if archive is None:
                    tx.put(key, self.xfer_schema.encode(x))
                else:
                    prior = self.xfer_schema.decode(archive.value)
                    identity = (
                        "block",
                        "attempt_id",
                        "kind",
                        "from_pid",
                        "from_inc",
                        "to_pid",
                        "to_inc",
                        "source_term",
                        "destination_term",
                        "cut_fold_seq",
                        "rank_count",
                        "head_digest",
                        "manifest_cid",
                    )
                    M.require(
                        prior["status"] in ("DONE", "ABORTED")
                        and not prior["attempt_active"]
                        and prior["term"] <= x["term"]
                        and all(prior.get(k) == x.get(k) for k in identity),
                        D.REFUSED_ATTEMPT,
                    )
            now, term = self.clock(), own["term"] + 1
            newx = {
                "v": self.ro["v"],
                "block": block,
                "attempt_id": attempt_id,
                "kind": "handoff",
                "from_pid": donor_pid,
                "from_inc": donor_inc,
                "to_pid": target_pid,
                "to_inc": target_inc,
                "term": x["term"] + 1 if x else 1,
                "expected_own_term": term,
                "source_term": source["participant_term"],
                "destination_term": destination["participant_term"],
                "attempt_active": True,
                "retry_count": 0,
                "elapsed_budget_ms": 0,
                "started_at_unix_ms": now,
                "deadline_unix_ms": now + self.ro["timing"]["T_seal"],
                "recovery_generation": target["recovery_generation"],
                "head_digest": hd,
                "cut_fold_seq": head["fold_seq"],
                "rank_count": self.ro["rank_count"],
                "status": "OPEN",
            }
            if x is not None:
                newx["prior_attempt_digest"] = M.digest(x)
            new = dict(own, state="HANDOFF", term=term, xfer_attempt=attempt_id)
            new.pop("reason", None)
            tx.put(f"own/{block}", OWN.encode(new)).put(
                f"xfer/{block}", self.xfer_schema.encode(newx)
            )

        return self._effect(
            block,
            own_term,
            "T-13",
            {
                "attempt_id": attempt_id,
                "donor_pid": donor_pid,
                "donor_inc": donor_inc,
                "target_pid": target_pid,
                "target_inc": target_inc,
                "head_digest": head_digest,
                "safe_point_digest": safe_point_digest,
                "donor_reservation_id": donor_reservation_id,
                "target_reservation_id": target_reservation_id,
            },
            keys,
            change,
        )

    def assign(self, block, own_term, *, target_pid, target_inc, reservation_id):
        """T-18/T-20/T-17.R/T-22.R; one stable request from the compared term."""
        rk = S.rest("reservation-copy", reservation_id)
        snap = T.read(self.store, self.p, [f"own/{block}", f"xfer/{block}"])
        old = snap.decoded(f"xfer/{block}", self.xfer_schema)
        origin = snap.decoded(f"own/{block}", OWN)
        if origin is None:
            return T.Outcome(D.REFUSED_STATE)
        source_key = S.rest("pterm", old["from_pid"] if old else origin["holder_pid"])
        attempt = T.q_key("attempt", block, own_term, target_pid, target_inc)
        attempt = M.digest(attempt.encode()).hex()[:32]
        keys = [
            f"head/{block}",
            "capacity-copy",
            rk,
            f"alarm/{block}",
            f"loss/{block}",
            source_key,
            *self._auth_keys(target_pid, target_inc),
            S.rest("target-slot", target_pid),
            *self._slots(old),
        ]
        if old:
            keys.append(S.rest("auth", old["to_pid"], old["to_inc"]))

        def change(tx, r, own, x):
            state = own["state"]
            M.require(
                state in ("ORPHANED", "FROZEN", "ADOPTING", "SEALED"), D.REFUSED_STATE
            )
            if state == "ADOPTING":
                M.require(x is not None and x["attempt_active"], D.REFUSED_ATTEMPT)
            M.require(
                not x or x.get("parked_reason") != "manifest-ineligible",
                D.REFUSED_ATTEMPT,
            )
            if state == "FROZEN":
                M.require(
                    own.get("reason") == "no-capacity",
                    D.REFUSED_FROZEN,
                    "A8 incidents require exact-byte resolution before capacity recovery",
                )
            loss = r.decoded(f"loss/{block}", ALARM)
            M.require(loss is None or loss["state"] == "RESOLVED", D.REFUSED_FROZEN)
            tx.row(f"loss/{block}", r.get(f"loss/{block}"))
            head, hd = self._head(tx, r, block)
            proof = self._recovery(tx, r, own, head, x)
            capacities = self._capacity(tx, r)
            cap = next(
                (v for v in capacities if v["participant_id"] == target_pid), None
            )
            M.require(
                cap is not None and self._reserved_capacity(cap), D.REFUSED_CAPACITY
            )
            pt, eligibility = self._authorize(tx, r, target_pid, target_inc)
            policy = S.POLICY_COPY.decode(r.get("policy").value)
            M.require(self.verify_policy(eligibility, policy, cap), D.REFUSED_POLICY)
            retries, budget = (
                (x["retry_count"], x["elapsed_budget_ms"]) if x else (0, 0)
            )
            if state in ("ADOPTING", "SEALED") and x and x["attempt_active"]:
                budget, _ = self._trigger(tx, r, own, x)
                retries += 1
                M.require(
                    (target_pid, target_inc) != (x["to_pid"], x["to_inc"]),
                    D.REFUSED_CAPACITY,
                )
            elif state in ("FROZEN", "SEALED"):
                M.require(
                    cap["recovery_generation"] > (x["recovery_generation"] if x else 0),
                    D.REFUSED_POLICY,
                )
                retries, budget = 0, 0
            M.require(
                retries < self.ro["limits"]["target_retries"]
                and budget < self.ro["limits"]["active_workflow_budget_ms"],
                D.REFUSED_DEADLINE,
            )
            reservation = r.decoded(rk, M.CAPACITY_RESERVATION)
            M.require(
                reservation is not None
                and reservation["state"] == "RESERVED"
                and reservation["participant_id"] == target_pid
                and reservation["incarnation"] == target_inc
                and reservation["reservation_id"] == reservation_id
                and reservation["block"] == block
                and reservation["workflow_id"] == attempt
                and reservation["slot_kind"] == "target"
                and reservation["destination_partition"] == self.p.label,
                D.REFUSED_CAPACITY,
            )
            preimage = {
                k: reservation[k]
                for k in (
                    "participant_id",
                    "incarnation",
                    "reservation_id",
                    "slot_kind",
                    "block",
                )
            }
            M.require(
                reservation["capacity_proof"] == M.digest(preimage), D.REFUSED_RECEIPT
            )
            tx.row(rk, r.get(rk))
            self._release(
                tx, r, x, keep_donor=state == "SEALED", successor_attempt=attempt
            )
            self._archive(tx, x)
            slot = S.rest("target-slot", target_pid)
            M.require(r.get(slot) is None, D.REFUSED_CAPACITY)
            tx.absent(slot).put(
                slot,
                SLOT.encode(
                    {
                        "v": 1,
                        "participant_id": target_pid,
                        "incarnation": target_inc,
                        "reservation_id": reservation_id,
                        "workflow_id": attempt,
                        "attempt_id": attempt,
                        "block": block,
                    }
                ),
            )
            now = self.clock()
            term = own["term"] + 1
            source = r.decoded(source_key, M.PARTICIPANT_TERM)
            M.require(x is not None or source is not None, D.REFUSED_AUTH)
            if x is None:
                tx.row(source_key, r.get(source_key))
            newx = {
                "v": self.ro["v"],
                "block": block,
                "attempt_id": attempt,
                "kind": "handoff" if proof.manifest_cid else "failover",
                "from_pid": x["from_pid"] if x else own["holder_pid"],
                "from_inc": x["from_inc"] if x else own["holder_inc"],
                "to_pid": target_pid,
                "to_inc": target_inc,
                "term": x["term"] + 1 if x else 1,
                "expected_own_term": term,
                "source_term": x["source_term"] if x else source["participant_term"],
                "destination_term": pt["participant_term"],
                "attempt_active": True,
                "retry_count": retries,
                "deadline_unix_ms": now
                + min(
                    self.ro["timing"]["T_ready"],
                    self.ro["limits"]["active_workflow_budget_ms"] - budget,
                ),
                "started_at_unix_ms": now,
                "elapsed_budget_ms": budget,
                "recovery_generation": cap["recovery_generation"],
                "cut_fold_seq": head["fold_seq"],
                "rank_count": self.ro["rank_count"],
                "ready_digest": M.digest(list(proof.rank_digests)),
                "state_digest": proof.state_digest,
                "status": "OPEN",
            }
            if proof.manifest_cid:
                newx["manifest_cid"] = proof.manifest_cid
            else:
                newx["head_digest"] = hd
            if x:
                newx["prior_attempt_digest"] = M.digest(x)
            new = dict(
                own,
                state="SEALED" if state == "SEALED" else "ADOPTING",
                term=term,
                xfer_attempt=attempt,
            )
            if state != "SEALED":
                new.update(holder_pid=target_pid, holder_inc=target_inc)
            new.pop("reason", None)
            tx.put(f"own/{block}", OWN.encode(new)).put(
                f"xfer/{block}", self.xfer_schema.encode(newx)
            )

        return self._effect(
            block,
            own_term,
            "assign",
            {
                "target_pid": target_pid,
                "target_inc": target_inc,
                "reservation_id": reservation_id,
            },
            keys,
            change,
        )

    def exclude_unready(self, block, own_term, *, replacement_pid, replacement_inc):
        """T-12.R. Reassign one step-0 block whose holder missed T_ready.

        N-12 bounds this effect: ``limits.target_retries`` successful exclusions
        and ``limits.active_workflow_budget_ms`` of durable time since each
        committed xfer start. Exhaustion writes nothing. The xfer is DONE so a
        later exclusion is not pinned to an OPEN term. ``attempt_active`` stays
        true: the canonical record requires ``parked_reason`` iff it is false,
        and that enum has no exclusion value. OwnRow.reason is not written
        (ACTIVE forbids it). The receipt payload carries ``excluded-replacing``.
        """
        from mesh.runtime.owner_assignment import OWN_ROW
        from mesh.runtime.promotion_adoption import HEAD_RECORD, XFER_RECORD

        # No pre-read refusal. A lost reply leaves the committed term/holder
        # already moved; commit() must still see the receipt (A0-15).
        now = self.clock()
        attempt = M.digest(
            T.q_key(
                "t12r", block, own_term, replacement_pid, replacement_inc
            ).encode()
        ).hex()[:32]

        def change(tx, r, own, x):
            if isinstance(now, bool) or not isinstance(now, int):
                raise T.Refuse(D.RECORD_REJECTED, "clock")
            M.require(own["state"] == "ACTIVE", D.REFUSED_STATE)
            M.require(
                (own["holder_pid"], own["holder_inc"])
                != (replacement_pid, replacement_inc),
                D.REFUSED_STATE,
            )
            M.require(x is None or x["status"] != "OPEN", D.REFUSED_STATE, "xfer open")
            used = x["retry_count"] + 1 if x else 0
            spent = self._exclusion_spent(x, now)
            M.require(
                used < self.ro["limits"]["target_retries"]
                and spent < self.ro["limits"]["active_workflow_budget_ms"],
                D.REFUSED_DEADLINE,
                "replacements-exhausted",
            )
            pinned_head = r.get(f"head/{block}")
            M.require(pinned_head is not None, D.REFUSED_STATE, "head-absent")
            try:
                decoded_head = HEAD_RECORD.decode(pinned_head.value)
            except DynError as exc:
                raise T.Refuse(exc.status, str(exc)) from None
            M.require(decoded_head["block"] == block, D.REFUSED_BINDING, "head block")
            tx.row(f"head/{block}", pinned_head)
            new_own = dict(
                own,
                holder_pid=replacement_pid,
                holder_inc=replacement_inc,
                term=own["term"] + 1,
                state="ACTIVE",
                replicas=[],
                xfer_attempt=attempt,
            )
            new_own.pop("reason", None)
            newx = {
                "v": self.ro["v"],
                "block": block,
                "attempt_id": attempt,
                "kind": "failover",
                "from_pid": own["holder_pid"],
                "from_inc": own["holder_inc"],
                "to_pid": replacement_pid,
                "to_inc": replacement_inc,
                "term": x["term"] + 1 if x else 1,
                "expected_own_term": own["term"] + 1,
                "source_term": own["holder_inc"],
                "destination_term": replacement_inc,
                "attempt_active": True,
                "retry_count": used,
                "deadline_unix_ms": now,
                "started_at_unix_ms": now,
                "elapsed_budget_ms": spent,
                "recovery_generation": 0,
                "cut_fold_seq": decoded_head["fold_seq"],
                "rank_count": self.ro["rank_count"],
                "head_digest": ids.sha256(pinned_head.value),
                "status": "DONE",
            }
            if x is not None:
                newx["prior_attempt_digest"] = M.digest(x)
            try:
                own_bytes = OWN_ROW.encode(new_own)
                xfer_bytes = XFER_RECORD.encode(newx)
            except DynError as exc:
                raise T.Refuse(exc.status, str(exc)) from None
            tx.put(f"own/{block}", own_bytes).put(f"xfer/{block}", xfer_bytes)

        return self._effect(
            block,
            own_term,
            "T-12.R",
            {
                "replacement_pid": replacement_pid,
                "replacement_inc": replacement_inc,
                "attempt_id": attempt,
                "reason": "excluded-replacing",
            },
            [f"head/{block}"],
            change,
        )

    def seal_timeout(self, block, own_term):
        """S-03/T-15. Donor loss is T-12, never an abort to a dead donor."""
        snap = T.read(self.store, self.p, [f"own/{block}", f"xfer/{block}"])
        own = snap.decoded(f"own/{block}", OWN)
        old = snap.decoded(f"xfer/{block}", self.xfer_schema)
        if own is None:
            return T.Outcome(D.REFUSED_STATE)
        pid, inc = own["holder_pid"], own["holder_inc"]

        def change(tx, r, own, x):
            M.require(
                own["state"] == "HANDOFF"
                and x is not None
                and x["status"] == "OPEN"
                and x["attempt_active"]
                and "manifest_cid" not in x,
                D.REFUSED_STATE,
            )
            M.require(
                (own["holder_pid"], own["holder_inc"]) == (pid, inc), D.REFUSED_TERM
            )
            self._authorize(tx, r, pid, inc)
            elapsed, now = self._budget(block, x)
            M.require(
                now >= x["deadline_unix_ms"]
                and elapsed >= self._duration("HANDOFF", x),
                D.REFUSED_DEADLINE,
            )
            self._release(tx, r, x)
            self._archive(tx, x)
            new = dict(own, state="ACTIVE", term=own["term"] + 1)
            new.pop("xfer_attempt", None)
            tx.put(f"own/{block}", OWN.encode(new)).put(
                f"xfer/{block}",
                self.xfer_schema.encode(
                    dict(
                        x,
                        term=x["term"] + 1,
                        status="ABORTED",
                        attempt_active=False,
                        elapsed_budget_ms=x["elapsed_budget_ms"] + elapsed,
                    )
                ),
            )

        return self._effect(
            block,
            own_term,
            "T-15",
            {},
            [*self._auth_keys(pid, inc), *self._slots(old)],
            change,
        )

    def freeze_incident(self, block, own_term):
        """T-60.P: E/I imports a proven loss, bound to the current head.

        A transport failure cannot create this proof. T-62 belongs to incident
        recovery; reconcile never clears a durability or verification freeze.
        """
        snap = T.read(self.store, self.p, [f"xfer/{block}"])
        old = snap.decoded(f"xfer/{block}", self.xfer_schema)

        def change(tx, r, own, x):
            _, hd = self._head(tx, r, block)
            loss = r.decoded(f"loss/{block}", ALARM)
            M.require(
                loss is not None
                and loss["state"] == "OPEN"
                and loss["reason"] == "durability-gap"
                and loss["committed_head_digest"] == hd,
                D.REFUSED_RECEIPT,
            )
            binding = {
                k: loss[k] for k in ("incident_id", "reason", "committed_head_digest")
            }
            M.require(loss["decision_binding"] == M.digest(binding), D.REFUSED_DIGEST)
            tx.row(f"loss/{block}", r.get(f"loss/{block}"))
            self._release(tx, r, x)
            self._archive(tx, x)
            term = own["term"] + 1
            new = dict(own, state="FROZEN", term=term, reason="durability-gap")
            new.pop("xfer_attempt", None)
            if x:
                carrier = x["status"] == "OPEN" and "manifest_cid" in x
                newx = dict(
                    x,
                    term=x["term"] + 1,
                    expected_own_term=term,
                    attempt_active=False,
                    attempt_id=M.digest(
                        {"incident": hd, "block": block, "term": term}
                    ).hex()[:32],
                    prior_attempt_digest=M.digest(x),
                    parked_reason="no-capacity",
                    status="OPEN" if carrier else "ABORTED",
                )
                tx.put(f"xfer/{block}", self.xfer_schema.encode(newx))
                if carrier:
                    new["retained_manifest_cid"] = x["manifest_cid"]
            alarm = r.decoded(f"alarm/{block}", ALARM)
            tx.row(f"alarm/{block}", r.get(f"alarm/{block}"))
            tx.put(
                f"alarm/{block}",
                ALARM.encode(
                    dict(
                        loss,
                        incident_id=str(block),
                        term=alarm["term"] + 1 if alarm else 1,
                        decision_binding=M.digest(
                            dict(binding, incident_id=str(block))
                        ),
                    )
                ),
            )
            tx.put(f"own/{block}", OWN.encode(new))

        return self._effect(
            block,
            own_term,
            "T-60.P",
            {},
            [f"head/{block}", f"loss/{block}", f"alarm/{block}", *self._slots(old)],
            change,
        )

    def park(self, block, own_term):
        """T-19.C/T-17.P/T-22.F; no automatic recovery of A8 incidents."""
        snap = T.read(self.store, self.p, [f"xfer/{block}"])
        old = snap.decoded(f"xfer/{block}", self.xfer_schema)
        keys = ["capacity-copy", f"head/{block}", f"alarm/{block}", *self._slots(old)]
        if old:
            keys.append(S.rest("auth", old["to_pid"], old["to_inc"]))

        def change(tx, r, own, x):
            M.require(
                own["state"] in ("ORPHANED", "ADOPTING", "SEALED"), D.REFUSED_STATE
            )
            head, hd = self._head(tx, r, block)
            self._recovery(tx, r, own, head, x)
            retries, budget, reason = 0, 0, "no-capacity"
            if own["state"] != "ORPHANED":
                budget, _ = self._trigger(tx, r, own, x)
                retries = x["retry_count"] + 1
                if retries >= self.ro["limits"]["target_retries"]:
                    reason = "retry-limit"
                elif budget >= self.ro["limits"]["active_workflow_budget_ms"]:
                    reason = "elapsed-limit"
            if reason == "no-capacity":
                capacities = self._capacity(tx, r)
                M.require(
                    not any(self._free(v) for v in capacities), D.REFUSED_CAPACITY
                )
            self._release(tx, r, x)
            self._archive(tx, x)
            term = own["term"] + 1
            new = dict(
                own, term=term, state="SEALED" if own["state"] == "SEALED" else "FROZEN"
            )
            new.pop("xfer_attempt", None)
            if new["state"] == "FROZEN":
                new["reason"] = "no-capacity"
            if x:
                eligible = x["status"] == "OPEN" and "manifest_cid" in x
                parked = dict(
                    x,
                    term=x["term"] + 1,
                    expected_own_term=term,
                    attempt_active=False,
                    attempt_id=M.digest(
                        {"block": block, "term": term, "parked": x["attempt_id"]}
                    ).hex()[:32],
                    parked_reason=reason,
                    prior_attempt_digest=M.digest(x),
                    retry_count=retries,
                    elapsed_budget_ms=budget,
                    status="OPEN" if eligible else "ABORTED",
                )
                if eligible:
                    new["retained_manifest_cid"] = x["manifest_cid"]
                tx.put(f"xfer/{block}", self.xfer_schema.encode(parked))
            self._alarm(tx, r, block, reason, hd, own_term)
            tx.put(f"own/{block}", OWN.encode(new))

        return self._effect(block, own_term, "park", {}, keys, change)

    def maintain(self):
        """T-63 archives completed effect receipts; original q stays queryable.

        [DECISION] Archive at A's half-window threshold before another scan.
        Each effect is atomic even when its larger ownership workflow is OPEN;
        archiving its immutable result never retires the workflow or its roots.
        """
        from mesh.control import replay

        rows, _ = self.store.range_prefix(self.p.key("replay/index/planner."))
        return [
            replay.archive(
                self.store,
                self.p,
                row.key.rsplit("/", 1)[1],
                guard=self.leader,
                binding=self.binding,
                live_window=self.ro["limits"]["replay_window_keys"],
                service="planner",
            )
            for row in rows
        ]

    def reconcile(self):
        """Linearizable own scan; each selected effect rereads and CAS-pins inputs.

        Failover precedes all discretionary work. Stage 1 uses one block/txn,
        below N-20; A's exact estimator still enforces <=100 total operations.
        """
        results = [out for out in self.maintain() if not out.ok]
        retried = set(self._pending)
        for block, request in list(self._pending.items()):
            results.append(self._effect(block, *request))
        rows, _ = self.store.range_prefix(self.p.key("own/"))
        for row in rows:
            own = OWN.decode(row.value)
            b, term, state = own["block"], own["term"], own["state"]
            if b in retried:
                continue
            loss, _ = self.store.get(self.p.key(f"loss/{b}"))
            if loss is not None and not (
                state == "FROZEN" and own.get("reason") == "durability-gap"
            ):
                incident = ALARM.decode(loss.value)
                if (
                    incident["state"] == "OPEN"
                    and incident["reason"] == "durability-gap"
                ):
                    results.append(self.freeze_incident(b, term))
                    continue
            xrow, _ = self.store.get(self.p.key(f"xfer/{b}"))
            x = self.xfer_schema.decode(xrow.value) if xrow else None
            if state == "SEALED":
                alarmrow, _ = self.store.get(self.p.key(f"alarm/{b}"))
                headrow, _ = self.store.get(self.p.key(f"head/{b}"))
                if alarmrow and headrow:
                    alarm = ALARM.decode(alarmrow.value)
                    if (
                        alarm["state"] == "OPEN"
                        and alarm["reason"] == "degraded"
                        and alarm["committed_head_digest"] == M.digest(headrow.value)
                        and alarm["first_evidence"]
                        == M.digest(
                            {"reason": "manifest-ineligible", "own_term": term - 1}
                        )
                    ):
                        continue  # C-RC2-32: parked, never a refused-receipt loop
            if state in ("ACTIVE", "HANDOFF", "SEALED"):
                auth, _ = self.store.get(
                    self.p.key(S.rest("auth", own["holder_pid"], own["holder_inc"]))
                )
                if auth is None:
                    results.append(self.orphan(b, term))
                    continue
            if state == "HANDOFF":
                results.append(self.seal_timeout(b, term))
                continue
            if state == "ACTIVE" or (
                state == "FROZEN" and own.get("reason") != "no-capacity"
            ):
                continue
            if state in ("SEALED", "ADOPTING") and x and x["attempt_active"]:
                targetauth, _ = self.store.get(
                    self.p.key(S.rest("auth", x["to_pid"], x["to_inc"]))
                )
                elapsed, now = self._budget(b, x)
                if targetauth is not None and (
                    now < x["deadline_unix_ms"] or elapsed < self._duration(state, x)
                ):
                    continue
                if (
                    x["retry_count"] + 1 >= self.ro["limits"]["target_retries"]
                    or x["elapsed_budget_ms"] + elapsed
                    >= self.ro["limits"]["active_workflow_budget_ms"]
                ):
                    results.append(self.park(b, term))
                    continue
            # Loading candidates is a hint. assign() rechecks auth, eligibility,
            # capacity, reservation and policy in its final local transaction.
            r = T.read(self.store, self.p, ["capacity-copy"])
            hint = T.Txn(self.p)
            try:
                caps = sorted(
                    self._capacity(hint, r),
                    key=lambda v: (v["active_target_count"], v["participant_id"]),
                )
                selected = False
                for cap in caps:
                    if not self._reserved_capacity(cap):
                        continue
                    pid = cap["participant_id"]
                    erow, _ = self.store.get(
                        self.p.key(S.rest("owner-eligibility", pid))
                    )
                    if erow is None:
                        continue
                    eligibility = M.OWNER_ELIGIBILITY.decode(erow.value)
                    inc = eligibility["incarnation"]
                    if (
                        x
                        and x["attempt_active"]
                        and (pid, inc) == (x["to_pid"], x["to_inc"])
                    ):
                        continue
                    attempt = M.digest(
                        T.q_key("attempt", b, term, pid, inc).encode()
                    ).hex()[:32]
                    rid = self.reservation_for(b, pid, inc, attempt)
                    if rid is not None:
                        results.append(
                            self.assign(
                                b,
                                term,
                                target_pid=pid,
                                target_inc=inc,
                                reservation_id=rid,
                            )
                        )
                        selected = True
                        break
                if not selected and state != "FROZEN":
                    results.append(self.park(b, term))
            except T.Refuse as exc:
                results.append(T.Outcome(exc.status, detail=exc.detail))
        return results


class PlannerService(ElectedService):
    def __init__(self, election, run_object, *, candidate_check=None, **dependencies):
        if election.p.domain != "ownership" or election.service != "planner":
            raise ValueError("ownership E(planner) required")
        super().__init__(
            election,
            run_object,
            lambda guard: Planner(
                election.store,
                election.p,
                election.binding,
                guard,
                run_object,
                **dependencies,
            ),
            candidate_check=candidate_check,
        )
