"""Leases and partition-local service elections (CONTRACTS.md A0-25, T-55/T-56, B3.10.5).

* Every ``svc/``, ``sess/`` and ``auth/`` Put attaches a nonzero lease (enforced by ``Txn.put``).
* A LeaderRecord is written once at acquisition and NEVER rewritten: KeepAlive renews
  the lease only, so the ``mod_revision`` that in-flight effects compared (C-04) is stable.
* ``ElectionFloor`` makes generations monotone: T-55 acquires generation+1 only when the
  floor is absent or TERMINAL; T-56 (release by the leader, or expiry by any controller
  after the lease vanished) terminalizes the floor. A successor always goes through T-55.
"""

from __future__ import annotations

import logging
import os
import threading
import time
from dataclasses import dataclass
from typing import Callable

from mesh.wire.status import DynStatus

from . import schema as S
from . import txn as T
from .client import EtcdControlStore, StoreError, StoreUnavailable, AmbiguousCommit

log = logging.getLogger(__name__)


class LeaseKeeper:
    """Keeps ONE lease alive from a background thread (service leases only).

    Session leases of participants are never renewed here: only the members leader
    renews them, after committed heartbeat claims (B3.5.4, C5).
    """

    def __init__(self, store: EtcdControlStore, lease_id: int, ttl_s: int, *, on_lost: Callable[[], None] | None = None):
        self.store = store
        self.lease_id = lease_id
        self.ttl_s = ttl_s
        self.on_lost = on_lost
        self.lost = threading.Event()
        self._stop = threading.Event()
        self._t = threading.Thread(target=self._run, name=f"lease-{lease_id}", daemon=True)

    def start(self) -> "LeaseKeeper":
        self._t.start()
        return self

    def _run(self) -> None:
        interval = max(0.5, self.ttl_s / 3.0)
        deadline = time.monotonic() + self.ttl_s
        while not self._stop.wait(interval):
            try:
                ttl = self.store.lease_keepalive_once(self.lease_id)
            except (StoreUnavailable, AmbiguousCommit, StoreError) as exc:
                log.warning("lease %s keepalive failed: %s", self.lease_id, exc)
                if time.monotonic() >= deadline:
                    self._mark_lost()
                    return
                continue
            if ttl <= 0:
                self._mark_lost()
                return
            deadline = time.monotonic() + ttl

    def _mark_lost(self) -> None:
        self.lost.set()
        if self.on_lost is not None:
            try:
                self.on_lost()
            except Exception:  # noqa: BLE001 - callback must not kill the keeper thread silently
                log.exception("lease lost callback failed")

    def stop(self, *, revoke: bool = False) -> None:
        self._stop.set()
        if self._t.is_alive():
            self._t.join(timeout=5)
        if revoke:
            try:
                self.store.lease_revoke(self.lease_id)
            except (StoreUnavailable, AmbiguousCommit, StoreError):
                pass


@dataclass
class Leadership:
    partition: S.Partition
    service: str
    record: dict
    guard: T.ElectionGuard
    keeper: LeaseKeeper

    @property
    def lost(self) -> bool:
        return self.keeper.lost.is_set()


class Election:
    """One service election ``svc/<name>/<partition>`` in one partition."""

    def __init__(self, store: EtcdControlStore, partition: S.Partition, service: str, *, peer_id: bytes,
                 certificate_digest: bytes, binding: dict, ttl_s: int = 15, live_window: int = 256,
                 candidate_guard: Callable[[T.Txn, T.Reads], None] | None = None,
                 candidate_reads: tuple[str, ...] = (), bootstrap_genesis: dict | None = None,
                 supported_policy_versions=(1,)):
        S.component(service)
        self.store = store
        self.p = partition
        self.service = service
        self.peer_id = bytes(peer_id)
        self.certificate_digest = bytes(certificate_digest)
        self.binding = S.LINEAGE_BINDING.validate(dict(binding, v=1))
        # Only verified composition may opt in. The local authenticated Q row,
        # its binding and version are checked and compared on every effect.
        self.supported_policy_versions = S.supported_versions(supported_policy_versions)
        self.ttl_s = int(ttl_s)
        self.live_window = live_window
        # A(candidate relay) compare (T-55) is injected by the projection package. Only an
        # explicit genesis bootstrap election may run without it (A0-09 / T-55 exception).
        if candidate_guard is None:
            # Bootstrap path (A0-09/T-55 exception): only an initial voter named by the verified,
            # root-signed ClusterGenesis of this run may elect without a projected relay auth row.
            if bootstrap_genesis is None:
                raise ValueError("T-55 requires A(candidate relay) outside the genesis bootstrap path")
            S.CLUSTER_GENESIS.validate(bootstrap_genesis)
            if any(bootstrap_genesis[k] != binding[k] for k in ("run_genesis_id", "run_id", "lineage_id")):
                raise ValueError("bootstrap ClusterGenesis is for another run/lineage")
            if bytes(peer_id) not in bootstrap_genesis["initial_voters"]:
                raise ValueError("bootstrap elections are limited to ClusterGenesis initial voters")
        self.candidate_guard = candidate_guard
        self.candidate_reads = candidate_reads
        self.bootstrap_genesis = bootstrap_genesis
        self._pending: dict[str, tuple[int, int]] = {}   # nonce -> (lease_id, ttl) while unresolved
        self.svc_suffix = S.svc_key(service, partition)
        self.floor_suffix = S.rest("election-floor", service)

    # -- T-55 -------------------------------------------------------------------
    def acquire(self, *, nonce: str | None = None) -> tuple[T.Outcome, Leadership | None]:
        nonce = nonce or os.urandom(8).hex()
        q = T.q_key("elect", self.service, self.peer_id, nonce)
        # The semantic request excludes the (transport-level) lease id, so a retry from ANY process
        # with the same nonce has the same payload hash (A0-14).
        phash = T.payload_hash({"service": self.service, "candidate": self.peer_id, "election_nonce": nonce,
                                "binding": self.binding})
        # Receipt first, before allocating anything (A0-16).
        prior, prev_rev = T.get_receipt(self.store, self.p, q)
        if prior is not None:
            rec = S.OPERATION_RECEIPT.decode(prior.value)
            if rec["payload_hash"] != phash:
                return T.Outcome(DynStatus.PAYLOAD_FORK, prior.mod_revision, rec["result"], rec), None
            out = T.Outcome(DynStatus.IDEMPOTENT_REPLAY, prior.mod_revision, rec["result"], rec)
            return out, self._leadership_of_receipt(prior)
        if nonce in self._pending:
            lease_id, granted = self._pending[nonce]
        else:
            lease_id, granted = self.store.lease_grant(self.ttl_s)
            self._pending[nonce] = (lease_id, granted)
        holder: dict = {}

        def build(r: T.Reads) -> T.Txn:
            if r.get(self.svc_suffix) is not None:
                raise T.Refuse(DynStatus.REFUSED_STATE, "service already has a leader")
            floor = r.decoded(self.floor_suffix, S.ELECTION_FLOOR)
            if floor is not None and floor["state"] != "TERMINAL":
                raise T.Refuse(DynStatus.REFUSED_STATE, "previous generation not terminal (run T-56.X)")
            gen = (floor["generation"] + 1) if floor else 1
            term = (floor["term"] + 1) if floor else 1
            rec = {"v": 1, "service": self.service, "partition": self.p.partition,
                   "principal_peer_id": self.peer_id, "election_generation": gen, "lease_id": str(lease_id),
                   "certificate_digest": self.certificate_digest, "term": term}
            holder["rec"] = rec
            tx = T.Txn(self.p)
            tx.lineage(self.binding)
            self._policy(tx, r)
            if self.candidate_guard is not None:
                self.candidate_guard(tx, r)
            tx.absent(self.svc_suffix)
            tx.row(self.floor_suffix, r.get(self.floor_suffix))
            tx.put(self.svc_suffix, S.LEADER_RECORD.encode(rec), lease=lease_id)
            tx.put(self.floor_suffix, S.ELECTION_FLOOR.encode(
                {"v": 1, "service": self.service, "generation": gen, "term": term, "state": "OPEN"}))
            tx.charge_replay(f"svc.{self.service}", r.get(S.rest("replay", "index", f"svc.{self.service}")),
                             live_window=self.live_window, source_lineage=self.binding["lineage_id"])
            tx.receipt(q, phash, "OK", self.binding)
            return tx

        reads = [self.svc_suffix, self.floor_suffix, "policy", S.rest("replay", "index", f"svc.{self.service}"),
                 *self.candidate_reads]
        out = T.commit(self.store, self.p, q=q, phash=phash, read_suffixes=reads, build=build,
                       classify=lambda r: DynStatus.REFUSED_STATE if r.get(self.svc_suffix) is not None else None)
        if out.status in (DynStatus.UNKNOWN_COMMIT, DynStatus.RETRY_UNAVAILABLE):
            return out, None          # keep the pending lease: the caller retries the SAME nonce
        if out.status == DynStatus.IDEMPOTENT_REPLAY:
            # The original acquisition committed (a matching receipt): report that success, with
            # leadership only if the CURRENT LeaderRecord is the one that acquisition created.
            rec_row, _ = T.get_receipt(self.store, self.p, q)
            return out, (self._leadership_of_receipt(rec_row) if rec_row is not None else None)
        if out.status != DynStatus.OK:
            self._pending.pop(nonce, None)     # definite refusal: this nonce never committed
            try:
                self.store.lease_revoke(lease_id)
            except (StoreUnavailable, AmbiguousCommit, StoreError):
                pass
            return out, None
        row, _ = self.store.get(self.p.key(self.svc_suffix))
        if row is None or row.lease != lease_id or row.create_revision != out.revision:
            return out, None          # committed (A0-15 result preserved); leadership already gone
        guard = T.ElectionGuard(self.svc_suffix, row.mod_revision, row.value, lease_id)
        keeper = LeaseKeeper(self.store, lease_id, granted).start()
        return out, Leadership(self.p, self.service, S.LEADER_RECORD.decode(row.value), guard, keeper)

    def _leadership_of_receipt(self, receipt_row) -> "Leadership | None":
        """The LeaderRecord written in the same transaction as this receipt (same create revision)."""
        row, _ = self.store.get(self.p.key(self.svc_suffix))
        if row is None or row.create_revision != receipt_row.mod_revision:
            return None
        lrec = S.LEADER_RECORD.decode(row.value)
        guard = T.ElectionGuard(self.svc_suffix, row.mod_revision, row.value, row.lease)
        return Leadership(self.p, self.service, lrec, guard, LeaseKeeper(self.store, row.lease, self.ttl_s).start())

    # -- T-56.R -------------------------------------------------------------------
    def release(self, lead: Leadership) -> T.Outcome:
        if lead.partition != self.p or lead.service != self.service:
            return T.Outcome(DynStatus.RETRY_NOT_LEADER, detail="leadership of another election")
        gen = S.LEADER_RECORD.decode(lead.guard.value)["election_generation"]
        q = T.q_key("release", self.service, gen)
        phash = T.payload_hash({"service": self.service, "generation": gen, "kind": "release"})

        def build(r: T.Reads) -> T.Txn:
            floor = r.decoded(self.floor_suffix, S.ELECTION_FLOOR)
            if floor is None or floor["generation"] != gen or floor["state"] != "OPEN":
                raise T.Refuse(DynStatus.REFUSED_TERM, "floor is not this open generation")
            tx = T.Txn(self.p)
            tx.lineage(self.binding)
            self._policy(tx, r, refuse_closed=False)
            tx.leader(lead.guard, service=self.service)
            tx.row(self.floor_suffix, r.get(self.floor_suffix))
            tx.delete(self.svc_suffix)
            tx.put(self.floor_suffix, S.ELECTION_FLOOR.encode(dict(floor, state="TERMINAL", term=floor["term"] + 1)))
            tx.charge_replay(f"svc.{self.service}", r.get(S.rest("replay", "index", f"svc.{self.service}")),
                             live_window=self.live_window, source_lineage=self.binding["lineage_id"])
            tx.receipt(q, phash, "OK", self.binding)
            return tx

        out = T.commit(self.store, self.p, q=q, phash=phash,
                       read_suffixes=[self.floor_suffix, self.svc_suffix, "policy",
                                      S.rest("replay", "index", f"svc.{self.service}")],
                       build=build, classify=lambda r: DynStatus.RETRY_NOT_LEADER)
        lead.keeper.stop(revoke=out.ok)
        return out

    # -- T-56.X -------------------------------------------------------------------
    def expire(self) -> T.Outcome:
        """Terminalize the floor after the leader's lease expired (any controller)."""
        reads = T.read(self.store, self.p, [self.floor_suffix, self.svc_suffix])
        floor = reads.decoded(self.floor_suffix, S.ELECTION_FLOOR)
        if floor is None or floor["state"] == "TERMINAL":
            return T.Outcome(DynStatus.OK, reads.revision, detail="nothing to expire")
        gen = floor["generation"]
        q = T.q_key("expire", self.service, gen)
        phash = T.payload_hash({"service": self.service, "generation": gen, "kind": "expiry"})

        def build(r: T.Reads) -> T.Txn:
            f = r.decoded(self.floor_suffix, S.ELECTION_FLOOR)
            if r.get(self.svc_suffix) is not None:
                raise T.Refuse(DynStatus.REFUSED_STATE, "leader lease still live")
            if f is None or f["generation"] != gen or f["state"] != "OPEN":
                raise T.Refuse(DynStatus.REFUSED_TERM, "floor moved")
            tx = T.Txn(self.p)
            tx.lineage(self.binding)
            self._policy(tx, r, refuse_closed=False)
            tx.absent(self.svc_suffix)
            tx.row(self.floor_suffix, r.get(self.floor_suffix))
            tx.put(self.floor_suffix, S.ELECTION_FLOOR.encode(dict(f, state="TERMINAL", term=f["term"] + 1)))
            tx.charge_replay(f"svc.{self.service}", r.get(S.rest("replay", "index", f"svc.{self.service}")),
                             live_window=self.live_window, source_lineage=self.binding["lineage_id"])
            tx.receipt(q, phash, "OK", self.binding)
            return tx

        return T.commit(self.store, self.p, q=q, phash=phash,
                        read_suffixes=[self.floor_suffix, self.svc_suffix, "policy",
                                       S.rest("replay", "index", f"svc.{self.service}")], build=build)

    def campaign(self, *, poll_s: float = 1.0, stop: threading.Event | None = None) -> Leadership | None:
        """Loop: expire a dead generation, then try to acquire. Returns leadership or None on stop."""
        stop = stop or threading.Event()
        nonce = os.urandom(8).hex()      # retained until this acquisition is definitively resolved (A0-17)
        while not stop.is_set():
            try:
                out, lead = self.acquire(nonce=nonce)
                if lead is not None:
                    return lead
                if out.status in (DynStatus.UNKNOWN_COMMIT, DynStatus.RETRY_UNAVAILABLE):
                    stop.wait(poll_s)
                    continue                     # retry the SAME nonce
                if out.status == DynStatus.IDEMPOTENT_REPLAY:
                    nonce = os.urandom(8).hex()   # committed earlier but leadership ended: a new request
                elif out.status == DynStatus.REFUSED_STATE:
                    # definitive refusal (leader present or floor OPEN): the nonce never committed
                    row, _ = self.store.get(self.p.key(self.svc_suffix))
                    if row is None:
                        self.expire()
                    nonce = os.urandom(8).hex()
                else:
                    nonce = os.urandom(8).hex()
            except (StoreUnavailable, AmbiguousCommit, StoreError) as exc:
                log.warning("campaign %s: %s", self.service, exc)
            stop.wait(poll_s)
        return None

    def _policy(self, tx, reads, *, refuse_closed=True):
        row = reads.get("policy")
        tx.policy(row, supported_versions=self.supported_policy_versions, refuse_closed=refuse_closed)
        S.validate_policy_context(S.POLICY_COPIES.decode(row.value), self.binding)

    def current(self) -> tuple[dict | None, T.ElectionGuard | None]:
        row, _ = self.store.get(self.p.key(self.svc_suffix))
        if row is None:
            return None, None
        return S.LEADER_RECORD.decode(row.value), T.ElectionGuard(self.svc_suffix, row.mod_revision, row.value, row.lease)
