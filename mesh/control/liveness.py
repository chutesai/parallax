"""R1 relay liveness, bound to tests/dyn/r1/contract_draft.md (not enabled).

SessionRecord remains the shared sequence authority. Only T-10 writes the
LivenessOwner transfer cut. This module owns one relay lease, never session or
auth leases. Authenticated v2 R1-LD commits also authorize one-shot session
KeepAlive within each trainer's freshness horizon. A2/R0 mounts and T1's
authenticated snapshot reader are explicit dependencies; importing enables nothing.
An instance cannot re-register after its relay lease expires. New instances can
adopt the exact stored lease under the current leader, after a fresh drain.
Version-1 constructors are retained only for the historical R1 library tests;
production selection requires an authenticated plan and current v2 readers.
"""
from __future__ import annotations

from collections import Counter, deque
from contextlib import contextmanager, ExitStack, nullcontext
from contextvars import ContextVar
from copy import deepcopy
from dataclasses import dataclass, field, replace
import threading
import time
import json
import logging
import traceback

from mesh.control import members as M, schema as S, txn as T
from mesh.control.client import AmbiguousCommit, Row, StoreError, StoreUnavailable
from mesh.wire import cbor, envelope, ids
from mesh.wire.stability_switches import renewal_stale_head_grace_enabled
from mesh.wire.status import DynError, DynStatus as D

_STALE_HEAD_RENEWAL_MAX_AGE_MS: ContextVar[int | None] = ContextVar(
    "r1_stale_head_renewal_max_age_ms", default=None
)


def stale_head_renewal_grace_max_age_ms() -> int | None:
    """Active renewal-only max fence-head age (ms), or None when strict T_hb_max applies."""
    return _STALE_HEAD_RENEWAL_MAX_AGE_MS.get()


@contextmanager
def stale_head_renewal_grace(*, max_age_ms: int):
    """Scoped renewal-only opt-in allowing AcceptedFenceReader up to min(max_age_ms, T_stale).

    Never enables onboarding, ownership transfer, or relay registration. Never
    bypasses fence verification or local quorum fence-absent CAS.
    """
    token = _STALE_HEAD_RENEWAL_MAX_AGE_MS.set(int(max_age_ms))
    try:
        yield
    finally:
        _STALE_HEAD_RENEWAL_MAX_AGE_MS.reset(token)


def _refusal_site(operation,exc):
    # Preserve the original outcome and expose only local program counters.
    # No report, credential, exception payload or private input is logged.
    logging.getLogger(__name__).warning('r1.%s refused %s at %s',operation,exc.status.name,
        [(frame.name,frame.lineno) for frame in traceback.extract_tb(exc.__traceback__)])


LIVENESS_OWNER = M.record("liveness-owner",
    "term:uint participant_id:tstr incarnation:uint owner_peer_id:peer_id heartbeat_seq:uint fresh_until:unix_ms lease_id:tstr",
    validator=M.positive_lease)
LIVENESS_TRANSFER = M.record("liveness-transfer",
    "participant_id:tstr incarnation:uint expected_owner_term:uint last_shared_seq:uint transfer_seq:uint new_owner_peer_id:peer_id time_unix_ms:unix_ms",
    context=True)
RELAY_LEASE = M.record("liveness-relay", "term:uint peer_id:peer_id lease_id:tstr",
    validator=M.positive_lease)
DELTA_ENTRY = M.record("liveness-delta-entry",
    "participant_id:tstr incarnation:uint owner_term:uint heartbeat_seq:uint fresh_until:unix_ms payload_hash:digest")


def _delta_check(value):
    M.positive_lease(value)
    M.require(value["term"] > 0, D.RECORD_REJECTED)
    M.require(value["renewal_state"] in ("pending", "claimed"), D.RECORD_REJECTED)
    pids = []
    for entry in value["entries"]:
        M.require(isinstance(entry, dict), D.RECORD_REJECTED)
        M.require("v" not in entry, D.UNKNOWN_FIELD)
        DELTA_ENTRY.validate(dict(v=1, **entry))
        pids.append(entry["participant_id"])
    M.require(bool(pids) and pids == sorted(set(pids)), D.RECORD_REJECTED)


LIVENESS_DELTA = S.Schema("liveness-delta", (
    S.F("v", S.UINT), *S.context_fields(), S.F("term", S.UINT),
    S.F("relay_peer_id", S.PEER_ID), S.F("lease_id", S.TSTR),
    S.F("slot", S.UINT), S.F("renewal_state", S.TSTR), S.F("entries", S.ARRAY),
), validator=_delta_check)


class RenewalSelection:
    """Authenticated version boundary: v1 uses S1, v2 requires R1.

    The runtime supplies its verified GenesisPlan, never a CLI/environment flag.
    Every effect also checks the *current* policy against those signed bytes.
    Unported Members callers remain v1-only.
    """
    def __init__(self, plan):
        from mesh.control.genesis import GenesisPlan, verify_route_spec
        M.require(isinstance(plan, GenesisPlan), D.REFUSED_POLICY)
        verified = envelope.verify("run-object", plan.run_object_env,
                                   plan.control_service_pubkey)
        self.ro = S.RUN_OBJECTS.validate(verified.body)
        M.require(self.ro == plan.run_object, D.REFUSED_BINDING)
        self.env = plan.run_object_env
        verify_route_spec(self.ro, plan.route_spec)
        self.routes = deepcopy(plan.route_spec)
        self.mode = "s1" if self.ro["v"] == 1 else "r1"

    def policy(self, row):
        M.require(row is not None, D.REFUSED_POLICY)
        policy = S.POLICY_COPIES.decode(row.value)
        S.validate_policy_binding(policy, self.ro, self.env)
        return policy


class AcceptedFenceReader:
    """Adapt shard's reviewed exact-cover reader; HeadAcceptor owns adoption.

    get_accepted must return the runtime's currently adopted head. No cached
    genesis-only or locally fabricated negative fence set is a production input.
    """
    def __init__(self, get_accepted, fetch, *, partitions, clock, current_lock=None):
        self.get_accepted, self.fetch = get_accepted, fetch
        self.partitions, self.clock = tuple(partitions), clock
        self.previous = None
        self._previous_verified_key = None
        self._previous_sources = None
        self._lock = threading.Lock()
        self.current_lock = current_lock
        self._request_cut = ContextVar('r1_original_fence_cut',default=None)
        self.stale_refusals = 0

    def head_status(self):
        """Return (head_cid, age_ms, T_hb_max, T_stale) for the currently adopted head, or None."""
        with self.current_lock if self.current_lock is not None else nullcontext():
            accepted = self.get_accepted()
            if accepted is None:
                return None
            timing = accepted.run_object["timing"]
            age_ms = self.clock() - accepted.head["time_unix_ms"]
            return (accepted.head_cid, age_ms, timing["T_hb_max"], timing["T_stale"])

    @contextmanager
    def scope(self):
        """Reuse one fully verified immutable cut inside an original RPC only."""
        if self._request_cut.get() is not None:
            yield
            return
        token = self._request_cut.set({})
        try: yield
        finally: self._request_cut.reset(token)

    @classmethod
    def from_acceptor(cls, acceptor, fetch, *, partitions, clock):
        from mesh.control.heads import HeadAcceptor
        M.require(isinstance(acceptor, HeadAcceptor), D.REFUSED_AUTH,
                  "live HeadAcceptor required")
        return cls(lambda: acceptor.adopted, fetch, partitions=partitions, clock=clock,
            current_lock=getattr(acceptor,'current_lock',None))

    def __call__(self, *, max_age_ms: int | None = None):
        # Every production caller takes adoption before this reader's private
        # state lock. A projection already holds adoption; another heartbeat
        # must not own the private lock while waiting for that projection.
        with self.current_lock if self.current_lock is not None else nullcontext():
            return self._read(max_age_ms=max_age_ms)

    @staticmethod
    def _accepted_key(accepted):
        return (
            accepted.head_cid,
            accepted.head_env,
            S.CONTROL_HEAD.encode(accepted.head),
            S.RUN_OBJECTS.encode(accepted.run_object),
            S.POLICY_COPIES.encode(accepted.policy),
        )

    def _read(self, *, max_age_ms: int | None = None):
        from mesh.control.router import verify_accepted_fences, verify_fence_cut_monotonicity
        with self._lock:
            accepted = self.get_accepted()
            M.require(accepted is not None, D.RETRY_UNAVAILABLE, "no adopted fence head")
            timing = accepted.run_object["timing"]
            t_hb_max = timing["T_hb_max"]
            t_stale = timing["T_stale"]
            if max_age_ms is not None and renewal_stale_head_grace_enabled():
                effective_max_age = max(t_hb_max, min(int(max_age_ms), t_stale))
            else:
                effective_max_age = t_hb_max
            age = self.clock() - accepted.head["time_unix_ms"]
            if not (-timing["max_skew"] <= age <= effective_max_age):
                self.stale_refusals += 1
                logging.getLogger(__name__).warning(
                    "FENCE_READER_HEAD_AGE_STALE head_age_s=%.3f limit_s=%.1f t_hb_max_s=%.1f t_stale_s=%.1f count=%d",
                    age / 1000.0,
                    effective_max_age / 1000.0,
                    t_hb_max / 1000.0,
                    t_stale / 1000.0,
                    self.stale_refusals,
                )
                raise T.Refuse(D.RETRY_UNAVAILABLE, "adopted fence head is stale")
            cache = self._request_cut.get()
            # Current-head readers may replace an Accepted wrapper while
            # retaining the exact original signed bytes. Pin all authority
            # inputs AND effective_max_age, not wrapper identity; the closing
            # live identity check remains mandatory before every use.
            accepted_key = self._accepted_key(accepted)
            key = None if cache is None else (*accepted_key, effective_max_age)
            if cache is not None and cache.get('key') == key:
                M.require(self.get_accepted() is accepted,D.REFUSED_PREDECESSOR)
                return deepcopy(cache['views'])
            evicted_previous_fallback = False
            try:
                shards = verify_accepted_fences(accepted, self.fetch,
                    partitions=self.partitions, previous=self.previous)
            except DynError as exc:
                # If self.previous was already verified by this reader and its historical
                # closure blobs have since been evicted from head_blobs, avoid permanent
                # livelock: verify the NEW accepted head in full from live fetch, then
                # enforce every monotonicity/fork invariant against our retained verified
                # previous source vector.
                if (
                    exc.status != D.RETRY_UNAVAILABLE
                    or self.previous is None
                    or self._previous_sources is None
                    or self._previous_verified_key != self._accepted_key(self.previous)
                ):
                    raise
                shards = verify_accepted_fences(accepted, self.fetch,
                    partitions=self.partitions, previous=None)
                evicted_previous_fallback = True
            try:
                def blob(cid):
                    raw = self.fetch(cid)
                    M.require(raw is not None, D.RETRY_UNAVAILABLE, 'fence source unavailable on re-fetch')
                    M.require(type(raw) is bytes and ids.cid(raw) == cid, D.REFUSED_DIGEST,
                              'fence source CID differs on re-fetch')
                    return raw
                bundle = S.HEAD_BUNDLE.decode(blob(accepted.head["head_bundle_cid"]))
                source_list = cbor.decode(blob(bundle["source_vector_cid"]))
                sources = {(s["domain"], s["partition"]): s["revision"] for s in source_list}
                M.require(all((p.domain, p.partition) in sources for p in self.partitions),
                          D.RETRY_UNAVAILABLE, "fence source vector incomplete")
            except (KeyError, TypeError, ValueError) as exc:
                raise T.Refuse(D.RETRY_UNAVAILABLE, "fence source vector unavailable") from exc
            if evicted_previous_fallback:
                verify_fence_cut_monotonicity(
                    accepted,
                    source_list,
                    self.previous,
                    self._previous_sources,
                    expected={(p.domain, p.partition) for p in self.partitions},
                )
                logging.getLogger(__name__).info(
                    "AcceptedFenceReader advanced past evicted previous head seq=%s -> %s",
                    self.previous.head.get("seq"),
                    accepted.head.get("seq"),
                )
            M.require(self.get_accepted() is accepted, D.REFUSED_PREDECESSOR,
                      "fence adoption changed during read")
            result = {(p.domain, p.partition): FenceSnapshot(p,
                S.binding_of(accepted.head), sources[p.domain, p.partition], accepted.policy["policy_seq"],
                accepted.head["time_unix_ms"] + effective_max_age,
                frozenset((M.FENCE_RECORD.decode(e["row"])["participant_id"],
                           M.FENCE_RECORD.decode(e["row"])["incarnation"]) for e in shards[p.domain, p.partition]),
                accepted.head["run_object_cid"])
                for p in self.partitions}
            M.require(self.get_accepted() is accepted, D.REFUSED_PREDECESSOR)
            self.previous = deepcopy(accepted)
            self._previous_verified_key = accepted_key
            self._previous_sources = {
                (s["domain"], s["partition"]): {"revision": s["revision"], "digest": s["digest"]}
                for s in source_list
            }
            if cache is not None:
                cache.update(key=key,views=deepcopy(result))
            return result


def _eligibility_keys(reader, peer):
    M.require(reader is not None, D.RETRY_UNAVAILABLE,
              "current authenticated relay eligibility is unavailable (LIVE-ELIG)")
    keys = tuple(reader.keys(peer))
    M.require(bool(keys) and len(set(keys)) == len(keys),
              D.REFUSED_LIMIT)
    return keys


def _eligible(reader, peer, tx, reads, now):
    """Relaytrust validates current local projection bytes and pins their rows.

    Reader API: keys(peer)->suffixes; conjoin(tx, reads, peer, *, now_ms)->None.
    It authenticates role/lease/revocation under PX-06. Boolean verifiers cannot
    implement this seam. No writer or eligibility schema is invented here.
    """
    keys = _eligibility_keys(reader, peer)
    before, writes = len(tx.compares), tuple(tx.success)
    result = reader.conjoin(tx, reads, peer, now_ms=now)
    M.require(result is None and len(tx.compares) > before
              and tuple(tx.success) == writes, D.REFUSED_AUTH)
    for key in keys:
        _require_row_pin(tx, reads, key)


def _require_row_pin(tx, reads, key):
    """A presence/lease hint cannot substitute for exact value+revision CAS."""
    M.require(reads.partition == tx.p and tx.p.key(key) in reads.rows,
              D.RETRY_UNAVAILABLE, "reader key was not observed")
    row = reads.get(key)
    required = T.Txn(tx.p).row(key, row)
    if row is not None and row.lease:
        required.lease(key, row.lease)
    M.require(all(compare in tx.compares for compare in required.compares),
              D.REFUSED_AUTH, "reader did not pin exact current row/lease")


def _admission_keys(reader, pid, inc):
    M.require(reader is not None, D.RETRY_UNAVAILABLE,
              "current admission ledger/probation inputs unavailable (LIVE-LEDGER)")
    keys = tuple(reader.keys(pid, inc))
    M.require(bool(keys) and len(set(keys)) == len(keys), D.REFUSED_AUTH)
    return keys


def _admission(reader, tx, reads, pid, inc, now):
    keys = _admission_keys(reader, pid, inc)
    before, writes = len(tx.compares), tuple(tx.success)
    result = reader.conjoin(tx, reads, pid, inc, now_ms=now)
    M.require(result is None and len(tx.compares) > before and tuple(tx.success) == writes,
              D.REFUSED_AUTH)
    for key in keys:
        _require_row_pin(tx, reads, key)


def hb_coalesce_window_s(ro) -> float:
    """Micro-batching window (seconds) for R1 heartbeats under open_admission.

    Kill switch: ``MESH_SCALE_HB_COALESCE_MS=0`` restores synchronous per-RPC ``tick(force=True)``.
    Legacy (non-open-admission) runs always return ``0.0``.
    """
    import os as _os
    from mesh.control import open_admission as OA
    if not OA.is_open_admission(ro):
        return 0.0
    raw = _os.environ.get("MESH_SCALE_HB_COALESCE_MS", "200").strip()
    try:
        ms = float(raw)
    except ValueError:
        ms = 200.0
    return max(0.0, min(2.0, ms / 1000.0))


def relay_reg_cache_enabled(run_object=None) -> bool:
    """Kill switch MESH_SCALE_CACHE_RELAY_REG (default ON under open_admission).

    Caches recently confirmed live R1 relay registration TTL so ingress
    heartbeats do not serialize behind _tick_lock + etcd get on every call.
    """
    import os as _os
    raw = _os.environ.get("MESH_SCALE_CACHE_RELAY_REG")
    if raw is not None:
        return raw.strip().lower() not in ("0", "false", "no", "off")
    if run_object is not None:
        from mesh.control import open_admission as OA
        return OA.is_open_admission(run_object)
    return False


class CoalescedFlusher:
    """Single background drainer that coalesces concurrent heartbeat arrivals into micro-batches."""

    def __init__(self, tick_fn, *, window_s: float = 0.2, batch_target: int = 9):
        self._tick_fn = tick_fn
        self._window_s = max(0.005, float(window_s))
        self._batch_target = max(1, int(batch_target))
        self._cond = threading.Condition()
        self._dirty = False
        self._immediate = False
        self._stop = False
        self._thread = threading.Thread(target=self._run, name="dyn-hb-coalesce", daemon=True)
        self._thread.start()

    def notify(self, pending_count: int) -> None:
        with self._cond:
            if self._stop:
                return
            self._dirty = True
            if pending_count >= self._batch_target:
                self._immediate = True
            self._cond.notify()

    def stop(self) -> None:
        with self._cond:
            self._stop = True
            self._cond.notify_all()
        self._thread.join(timeout=2.0)

    def _run(self) -> None:
        while True:
            with self._cond:
                while not self._dirty and not self._stop:
                    self._cond.wait(timeout=0.5)
                if self._stop:
                    return
                if not self._immediate:
                    deadline = time.monotonic() + self._window_s
                    while not self._immediate and not self._stop:
                        rem = deadline - time.monotonic()
                        if rem <= 0:
                            break
                        self._cond.wait(timeout=rem)
                    if self._stop:
                        return
                self._dirty = False
                self._immediate = False
            try:
                self._tick_fn()
            except Exception:
                pass


def _lazy_session_keepalive_enabled(ro) -> bool:
    import os as _os
    from mesh.control import open_admission as OA
    if not OA.is_open_admission(ro):
        return False
    raw = _os.environ.get("MESH_SCALE_LAZY_SESSION_KEEPALIVE", "1").strip().lower()
    return raw not in {"0", "false", "no", "off"}


def _session_keepalive_due(cache: dict, lease_id: int, *, now_mono: float) -> bool:
    entry = cache.get(int(lease_id))
    if entry is None:
        return True
    ttl, last_ts = entry
    return (now_mono - last_ts) >= max(30.0, float(ttl) * 0.4)


def _compact_compares(tx):
    # Readers share policy/session/fence keys. Remove only identical conjuncts;
    # conflicting compares remain present and cannot become a successful CAS.
    tx.compares[:] = list(dict.fromkeys(tx.compares))


@dataclass(frozen=True)
class FenceSnapshot:
    """Fixture adapter shape; T1 owns the authenticated CID reader (S-6).

    The reader must validate complete, coherent CID/generation sets before
    returning. These negative hints supplement the current local fence CAS.
    """
    partition: S.Partition
    binding: dict
    revision: int
    generation: int
    valid_until: int
    fenced: frozenset[tuple[str, int]]
    run_object_cid: bytes | None = None


def _snapshots(reader, members, pid=None, incarnation=None, *, allow_stale_renewal=False):
    M.require(reader is not None, D.RETRY_UNAVAILABLE, "fence evidence unavailable")
    grace_max_age_ms = None
    if isinstance(reader, AcceptedFenceReader) and renewal_stale_head_grace_enabled():
        ctx_max = _STALE_HEAD_RENEWAL_MAX_AGE_MS.get()
        if allow_stale_renewal:
            grace_max_age_ms = members.timing["T_stale"] if ctx_max is None else min(ctx_max, members.timing["T_stale"])
        elif ctx_max is not None:
            grace_max_age_ms = min(ctx_max, members.timing["T_stale"])
    views = reader(max_age_ms=grace_max_age_ms) if isinstance(reader, AcceptedFenceReader) else reader()
    expected = ({(p.domain, p.partition) for p in reader.partitions}
                if isinstance(reader, AcceptedFenceReader) else set(S.DOMAINS))
    M.require(isinstance(views, dict) and set(views) == expected, D.RETRY_UNAVAILABLE,
              "T1 snapshot set incomplete")
    for domain, view in views.items():
        M.require(isinstance(view, FenceSnapshot)
            and view.partition.run_id == members.p.run_id
            and (view.partition.domain, view.partition.partition) ==
                (domain if isinstance(domain, tuple) else (domain, "0"))
            and isinstance(view.binding, dict)
            and {"run_genesis_id", "run_id", "lineage_id"} <= view.binding.keys()
            and S.binding_of(view.binding) == S.binding_of(members.binding)
            and view.revision > 0 and view.generation > 0
            and view.valid_until >= members.clock(), D.RETRY_UNAVAILABLE,
            "T1 snapshot set stale or mismatched")
        selection = getattr(members, "renewal_selection", None)
        if selection is not None:
            M.require(view.run_object_cid == ids.cid(selection.env), D.REFUSED_BINDING,
                      "fence cut belongs to another signed RunObject")
        M.require(pid is None or (pid, incarnation) not in view.fenced,
                  D.REFUSED_AUTH, "subject is fenced in snapshot set")


def _relay_key(peer):
    return S.rest("liveness-relay", peer.hex())


def _subject(tx, reads, pid, inc):
    pk, sk, ok, fk = (S.rest("part", pid), S.rest("sess", pid),
                      S.rest("liveness", pid), S.rest("fence", pid, inc))
    part = reads.decoded(pk, M.PARTICIPANT_RECORD)
    sess = reads.decoded(sk, M.SESSION_RECORD)
    owner = reads.decoded(ok, LIVENESS_OWNER)
    M.require(part is not None and sess is not None
        and part["status"] == "live" and not part.get("pending_revoke_id")
        and part["incarnation"] == inc and sess["incarnation"] == inc
        and reads.get(fk) is None, D.REFUSED_AUTH)
    M.require(reads.get(sk).lease == int(sess["lease_id"]), D.REFUSED_AUTH)
    tx.row(pk, reads.get(pk)).row(sk, reads.get(sk)).lease(sk, int(sess["lease_id"]))
    tx.row(ok, reads.get(ok)).absent(fk)
    return sess, owner


def _subject_keys(pid, inc):
    return [S.rest("part", pid), S.rest("sess", pid), S.rest("liveness", pid),
            S.rest("fence", pid, inc)]


def _live_relay(tx, reads, peer, lease_id=None, registration=None):
    key = _relay_key(peer)
    row = reads.get(key)
    value = reads.decoded(key, RELAY_LEASE)
    M.require(value is not None and value["peer_id"] == peer
        and row.lease == int(value["lease_id"])
        and (lease_id is None or row.lease == lease_id), D.REFUSED_AUTH)
    M.require(registration is None or row == registration, D.REFUSED_TERM,
              "relay registration was adopted by another instance")
    tx.row(key, row).lease(key, row.lease)


def transfer_liveness(members, envelope_bytes, *, verify_transfer, run_object,
                      fence_snapshot_reader, relay_eligibility_reader=None,
                      admission_reader=None):
    """T-10 enable draft: trainer-signed transfer, committed by E(members).

    verify_transfer authenticates the complete request with the current trainer
    key. Existing Members.effect supplies receipt ambiguity and replay budgets.
    A transfer never increases sequence/freshness or changes the session lease.
    """
    try:
        ro = S.RUN_OBJECTS.validate(run_object)
        M.require(S.binding_of(ro) == S.binding_of(members.binding), D.REFUSED_BINDING)
        req = LIVENESS_TRANSFER.validate(verify_transfer(envelope_bytes))
        M.require(S.binding_of(req) == S.binding_of(members.binding), D.REFUSED_BINDING)
        pid, inc, peer = req["participant_id"], req["incarnation"], req["new_owner_peer_id"]
        production = ro["v"] == 2
        from mesh.control import native_session_source
        keys = [*_subject_keys(pid, inc), _relay_key(peer), *native_session_source.keys(ro, pid)]
        if production:
            admission = admission_reader or getattr(members, "admission_reader", None)
            M.require(getattr(members, "renewal_selection", None) is not None
                      and members.renewal_selection.ro == ro, D.REFUSED_POLICY)
            M.require(isinstance(fence_snapshot_reader, AcceptedFenceReader), D.RETRY_UNAVAILABLE)
            keys.extend(_eligibility_keys(relay_eligibility_reader, peer))
            keys.extend(_admission_keys(admission, pid, inc))

        def build(tx, reads, policy):
            _snapshots(fence_snapshot_reader, members, pid, inc)
            age = members.clock() - req["time_unix_ms"]
            M.require(-ro["timing"]["max_skew"] <= age
                <= ro["timing"]["T_hb_max"] + ro["timing"]["max_skew"], D.REFUSED_DEADLINE)
            sess, old = _subject(tx, reads, pid, inc)
            current_term = sess["liveness_owner_term"] if old is None else old["term"]
            M.require(req["expected_owner_term"] == current_term, D.REFUSED_TERM)
            if old is not None and old["incarnation"] == inc:
                M.require(old["term"] == sess["liveness_owner_term"]
                    and old["owner_peer_id"] == sess["liveness_owner"], D.REFUSED_TERM)
            elif old is not None:
                M.require(old["incarnation"] < inc, D.REFUSED_TERM)
            M.require(req["last_shared_seq"] == sess["heartbeat_seq"]
                and req["transfer_seq"] == M.successor(current_term), D.REFUSED_REPLAY)
            _live_relay(tx, reads, peer)
            if production:
                _eligible(relay_eligibility_reader, peer, tx, reads, members.clock())
                _admission(admission, tx, reads, pid, inc, members.clock())
            term = req["transfer_seq"]
            owner = dict(v=1, term=term, participant_id=pid, incarnation=inc,
                owner_peer_id=peer, heartbeat_seq=sess["heartbeat_seq"],
                fresh_until=sess["fresh_until"], lease_id=sess["lease_id"])
            tx.put(S.rest("liveness", pid), LIVENESS_OWNER.encode(owner))
            native_session_source.put_session(tx, reads, getattr(members, "renewal_selection", None),
                dict(sess, liveness_owner=peer, liveness_owner_term=term))
            _compact_compares(tx)

        return members.effect(T.q_key("liveness", pid, inc, req["transfer_seq"]),
                              req, keys, build, pid=pid)
    except (T.Refuse, DynError) as exc:
        return T.Outcome(exc.status, detail=str(exc))
    except (StoreUnavailable, StoreError) as exc:
        return T.Outcome(D.RETRY_UNAVAILABLE, detail=str(exc))


def adopt_liveness_owner(members, pid, inc, new_owner_peer_id, *, run_object,
                         fence_snapshot_reader, relay_eligibility_reader=None,
                         admission_reader=None):
    """Atomic E(members) leader failover takeover of a live participant's liveness owner.

    Only the currently elected E(members) leader may call this on receipt of an
    authenticated RPC (PullView or Heartbeat) from a live, non-fenced, admitted
    participant whose session['liveness_owner'] still points to a previous leader.
    Never advances heartbeat_seq or fresh_until and never renews any lease.
    """
    try:
        ro = S.RUN_OBJECTS.validate(run_object)
        M.require(S.binding_of(ro) == S.binding_of(members.binding), D.REFUSED_BINDING)
        leader_peer = S.LEADER_RECORD.decode(members.leader.value)["principal_peer_id"]
        M.require(new_owner_peer_id == leader_peer, D.RETRY_NOT_LEADER)
        production = ro["v"] == 2
        from mesh.control import native_session_source
        pre = T.read(members.store, members.p, _subject_keys(pid, inc))
        pre_sess = pre.decoded(S.rest("sess", pid), M.SESSION_RECORD)
        pre_old = pre.decoded(S.rest("liveness", pid), LIVENESS_OWNER)
        M.require(pre_sess is not None and pre_sess["incarnation"] == inc, D.REFUSED_AUTH)
        if (pre_sess["liveness_owner"] == new_owner_peer_id
                and (pre_old is None or (pre_old["owner_peer_id"] == new_owner_peer_id
                                         and pre_old["term"] == pre_sess["liveness_owner_term"]))):
            return T.Outcome(D.OK, pre.revision)
        expected_term = pre_sess["liveness_owner_term"] if pre_old is None else pre_old["term"]
        transfer_seq = M.successor(expected_term)
        req = dict(
            v=1,
            **S.binding_of(members.binding),
            participant_id=pid,
            incarnation=inc,
            expected_owner_term=expected_term,
            transfer_seq=transfer_seq,
            new_owner_peer_id=new_owner_peer_id,
        )
        keys = [*_subject_keys(pid, inc), _relay_key(new_owner_peer_id),
                *native_session_source.keys(ro, pid)]
        if production:
            admission = admission_reader or getattr(members, "admission_reader", None)
            M.require(getattr(members, "renewal_selection", None) is not None
                      and members.renewal_selection.ro == ro, D.REFUSED_POLICY)
            M.require(isinstance(fence_snapshot_reader, AcceptedFenceReader), D.RETRY_UNAVAILABLE)
            keys.extend(_eligibility_keys(relay_eligibility_reader, new_owner_peer_id))
            keys.extend(_admission_keys(admission, pid, inc))

        def build(tx, reads, policy):
            _snapshots(fence_snapshot_reader, members, pid, inc)
            sess, old = _subject(tx, reads, pid, inc)
            M.require(members.clock() < sess["fresh_until"], D.REFUSED_AUTH)
            current_term = sess["liveness_owner_term"] if old is None else old["term"]
            M.require(expected_term == current_term, D.REFUSED_TERM)
            if old is not None and old["incarnation"] == inc:
                M.require(old["term"] == sess["liveness_owner_term"]
                    and old["owner_peer_id"] == sess["liveness_owner"], D.REFUSED_TERM)
            elif old is not None:
                M.require(old["incarnation"] < inc, D.REFUSED_TERM)
            M.require(sess["liveness_owner"] != new_owner_peer_id, D.REFUSED_TERM)
            _live_relay(tx, reads, new_owner_peer_id)
            if production:
                _eligible(relay_eligibility_reader, new_owner_peer_id, tx, reads, members.clock())
                _admission(admission, tx, reads, pid, inc, members.clock())
            owner = dict(v=1, term=transfer_seq, participant_id=pid, incarnation=inc,
                owner_peer_id=new_owner_peer_id, heartbeat_seq=sess["heartbeat_seq"],
                fresh_until=sess["fresh_until"], lease_id=sess["lease_id"])
            tx.put(S.rest("liveness", pid), LIVENESS_OWNER.encode(owner))
            native_session_source.put_session(tx, reads, getattr(members, "renewal_selection", None),
                dict(sess, liveness_owner=new_owner_peer_id, liveness_owner_term=transfer_seq))
            _compact_compares(tx)

        return members.effect(T.q_key("liveness", pid, inc, transfer_seq),
                              req, keys, build, pid=pid)
    except (T.Refuse, DynError) as exc:
        _refusal_site('adopt_owner', exc)
        return T.Outcome(exc.status, detail=str(exc))
    except (StoreUnavailable, StoreError) as exc:
        return T.Outcome(D.RETRY_UNAVAILABLE, detail=str(exc))


def batched_freshness(projection, sources):
    """Consume existing committed sources through A2's real cohort API.

    Caller supplies one exact existing auth cohort (at most six), as required by
    Projection.freshness_batch. No new projection or KeepAlive implementation.
    A2's mount must first validate owner/relay/delta authorization at the source.
    """
    return projection.freshness_batch(sources)


@dataclass
class HeartbeatTicket:
    report: dict
    received: int
    deadline: float | None = None
    outcome: T.Outcome | None = None
    ready: threading.Event = field(default_factory=threading.Event)


class LivenessAggregator:
    """Tick-driven leader-side relay aggregation; no background KeepAlive loop.

    RPC ingress verifies signatures before queueing. R0 drains tick() at T_hb;
    forwarding uses the existing members-leader path until the mount is approved.
    verify_relay must authenticate relay-role eligibility, never an untrusted hint.
    """
    def __init__(self, members, *, relay_peer_id, run_object, verify_heartbeat,
                 verify_relay=None, fence_snapshot_reader=None, plan=None,
                 relay_eligibility_reader=None, admission_reader=None):
        self.ro = S.RUN_OBJECTS.validate(run_object)
        M.require(S.binding_of(self.ro) == S.binding_of(members.binding), D.REFUSED_BINDING)
        M.require(self.ro["timing"] == members.timing, D.REFUSED_STATE,
                  "members and relay must use the same sealed timing")
        self.members, self.peer = members, relay_peer_id
        self.timing, self.limits = dict(self.ro["timing"]), dict(self.ro["limits"])
        self.verify_heartbeat, self.verify_relay = verify_heartbeat, verify_relay
        self.snapshot_reader = fence_snapshot_reader
        self.selection = None if plan is None else RenewalSelection(plan)
        M.require(self.selection is None or
                  (self.selection.mode == "r1" and self.selection.ro == self.ro), D.REFUSED_POLICY)
        self.eligibility_reader = relay_eligibility_reader
        self.admission_reader = admission_reader
        self._source_authority = object()
        self._claimable = set()
        if self.ro["v"] == 2:
            M.require(self.selection is not None and self.selection.mode == "r1"
                      and self.selection.ro == self.ro, D.REFUSED_POLICY)
            M.require(isinstance(fence_snapshot_reader, AcceptedFenceReader), D.RETRY_UNAVAILABLE)
        self._registration = None
        self._pending_registration = None
        self._detached_lease = 0
        self.lease_id = 0
        self.ttl = 0
        self.counters = Counter(
            lease_grant_session=0,
            keepalive_session=0,
            renewal_head_age_deferred=0,
            renewal_head_age_skipped=0,
            renewal_head_age_grace_renewed=0,
        )
        self._relay_grace_head_cid = None
        self.max_observed_ops = 0
        self.max_observed_request_bytes = 0
        self.max_observed_gateway_request_bytes = 0
        self.max_observed_value_bytes = 0
        self.observed_budgets = {}
        self._pending = deque()
        self._queue_lock = threading.Lock()
        self._tick_lock = threading.RLock()
        self._stopped = False
        self._last_tick = None
        self._recovery_attempt = None
        self._reg_confirmed_until: float = 0.0
        self._session_keepalive_cache: dict[int, tuple[int, float]] = {}
        _cw = hb_coalesce_window_s(self.ro)
        self._flusher = (
            CoalescedFlusher(
                lambda: self.tick(force=True),
                window_s=_cw,
                batch_target=max(1, int(self.limits.get("heartbeat_batch", 9))),
            )
            if _cw > 0.0
            else None
        )

    def _base(self, reads):
        tx, policy = self.members.base(reads)
        if self.selection is not None:
            self.selection.policy(reads.get("policy"))
        tx.max_ops = min(tx.max_ops, self.limits["max_txn_ops"])
        tx.enabled(reads.get("route"))
        return tx, policy

    def _keys(self):
        return ([] if self.ro["v"] == 1 else
                ["genesis", *_eligibility_keys(self.eligibility_reader, self.peer)])

    def _relay(self, tx, reads):
        M.require(self._registration is not None, D.RETRY_UNAVAILABLE)
        _live_relay(tx, reads, self.peer, self.lease_id, self._registration)
        if self.ro["v"] == 2:
            _eligible(self.eligibility_reader, self.peer, tx, reads, self.members.clock())
        else:
            M.require(self.verify_relay is not None and self.verify_relay(self.peer) is True,
                      D.REFUSED_AUTH)

    def _admission_keys(self, pid, inc):
        if self.ro["v"] == 1:
            return []
        return _admission_keys(self.admission_reader, pid, inc)

    def _admission(self, tx, reads, pid, inc):
        if self.ro["v"] == 2:
            _admission(self.admission_reader, tx, reads, pid, inc, self.members.clock())

    def _submit(self, tx, *, phase="effect"):
        _compact_compares(tx)
        tx.check_budget()
        M.require(tx.request_bytes() <= self.limits["max_request_bytes"], D.REFUSED_LIMIT)
        gateway_bytes = len(json.dumps(dict(compare=[c.to_json() for c in tx.compares],
            success=[op.to_json() for op in tx.success], failure=[])).encode())
        M.require(gateway_bytes <= self.limits["max_request_bytes"], D.REFUSED_LIMIT)
        self.max_observed_ops = max(self.max_observed_ops, tx.op_count)
        self.max_observed_request_bytes = max(self.max_observed_request_bytes, tx.request_bytes())
        self.max_observed_gateway_request_bytes = max(self.max_observed_gateway_request_bytes, gateway_bytes)
        self.max_observed_value_bytes = max(self.max_observed_value_bytes,
            max((len(op.value) for op in tx.success if hasattr(op, "value")), default=0))
        observed = self.observed_budgets.setdefault(phase,
            dict(ops=0, compares=0, request_bytes=0, gateway_request_bytes=0, value_bytes=0))
        for name, value in (("ops", tx.op_count), ("request_bytes", tx.request_bytes()),
                            ("compares", len(tx.compares)), ("gateway_request_bytes", gateway_bytes),
                            ("value_bytes", max((len(op.value) for op in tx.success
                                                   if hasattr(op, "value")), default=0))):
            observed[name] = max(observed[name], value)
        self.counters["txn"] += 1
        ok, revision, detail = T.submit_raw(self.members.store, tx)
        return T.Outcome(D.OK if ok else D.RETRY_UNAVAILABLE if ok is False
                         else D.UNKNOWN_COMMIT, revision, detail=detail)

    def start(self):
        """Serialize registration with stop; ambiguous grants remain TTL-bounded."""
        with self._tick_lock:
            return self._start()

    def _mark_reg_confirmed(self):
        ttl = int(getattr(self, "ttl", 0) or 0)
        window = min(2.0, max(0.5, ttl / 4.0)) if ttl > 0 else 1.0
        self._reg_confirmed_until = time.monotonic() + window

    def forget_expired_registration(self, *, deadline, force=False):
        """Resolve a definitely expired local R1 registration, without effects.

        R1-LEASE permits expiry followed by a NEW registration. Never renew or
        recover the expired lease, reuse its delta claims, or relabel a live or
        uncertain registration. The runtime calls this only after screening a
        fresh original signed heartbeat; start() still repeats every original
        E/L/Q/route/role/source/fence guard before a new registration can land.
        """
        if (
            not force
            and relay_reg_cache_enabled(getattr(self, "ro", None))
            and self.lease_id
            and not self._stopped
            and time.monotonic() < getattr(self, "_reg_confirmed_until", 0.0)
        ):
            return False
        with self._tick_lock, self.members.store.request_deadline(deadline):
            M.require(time.monotonic() < deadline,D.REFUSED_DEADLINE)
            if not self.lease_id or self._stopped:
                return False
            row,_ = self.members.store.get(self.members.p.key(_relay_key(self.peer)))
            if row is not None:
                self._mark_reg_confirmed()
                return False
            # Zero can be a rounded live TTL. Only etcd's negative TTL is
            # conclusive absence of this exact old lease.
            if self.members.store.lease_ttl(self.lease_id) >= 0:
                self._mark_reg_confirmed()
                return False
            M.require(time.monotonic() < deadline,D.REFUSED_DEADLINE)
            with self._queue_lock:
                pending = list(self._pending)
                self._pending.clear()
                self.lease_id,self.ttl = 0,0
                self._reg_confirmed_until = 0.0
                self._registration = self._pending_registration = None
                self._claimable.clear()
                self._last_tick = self._recovery_attempt = None
            for ticket in pending:
                ticket.outcome = T.Outcome(D.REFUSED_AUTH,detail='original R1 registration expired before drain')
                ticket.ready.set()
            return True

    def _start(self):
        if self.lease_id or self._detached_lease or self._stopped:
            return T.Outcome(D.REFUSED_STATE)
        try:
            # Registration joins the original fence and relay eligibility
            # sources to ONE lease/CAS effect. Letting unrelated head readers
            # enter between those proofs repeats adoption waits inside the
            # original short forwarded attempt. Pin only this conjunction;
            # concurrent heartbeat ingress can still reach the bounded queue.
            with self._source_cut():
                _snapshots(self.snapshot_reader, self.members)
                key = _relay_key(self.peer)
                reads = T.read(self.members.store, self.members.p, ["policy", "route", key, *self._keys()])
                tx, _ = self._base(reads)
                M.require(reads.get(key) is None, D.REFUSED_AUTH,
                          "live registration requires exact-lease recovery")
                if self.ro["v"] == 2:
                    _eligible(self.eligibility_reader, self.peer, tx, reads, self.members.clock())
                else:
                    M.require(self.verify_relay is not None and self.verify_relay(self.peer) is True,
                              D.REFUSED_AUTH)
                # etcd accepts whole seconds. Budget its actual returned TTL and a
                # full second of granularity explicitly; never round milliseconds up.
                ttl = (self.timing["T_hb_max"] - self.timing["max_skew"]) // 1000 - 1
                M.require(ttl > 0, D.REFUSED_LIMIT)
                self.lease_id, self.ttl = self.members.store.lease_grant(ttl)
                self.counters["lease_grant_relay"] += 1
                M.require(0 < self.ttl <= ttl, D.REFUSED_LIMIT)
                tx.absent(key).put(key, RELAY_LEASE.encode(dict(v=1, term=1,
                    peer_id=self.peer, lease_id=str(self.lease_id))), lease=self.lease_id)
                self._pending_registration = tx.success[-1].value
                out = self._submit(tx, phase="start")
                if out.status == D.OK:
                    self._registration = Row(self.members.p.key(key), tx.success[-1].value,
                        out.revision, out.revision, 1, self.lease_id)
                    self._mark_reg_confirmed()
                if not out.ok and out.status != D.UNKNOWN_COMMIT:
                    self._detach_grant()
                return out
        except (T.Refuse, DynError) as exc:
            if self.lease_id:
                self._detach_grant()
            _refusal_site('registration',exc)
            return T.Outcome(exc.status, detail=str(exc))
        except AmbiguousCommit as exc:
            return T.Outcome(D.UNKNOWN_COMMIT, detail=str(exc))
        except (StoreUnavailable, StoreError) as exc:
            # A grant lookup/validation failure before any registration was
            # assembled cannot have published this fresh lease.
            if self.lease_id and self._pending_registration is None:
                self._detach_grant()
            return T.Outcome(D.RETRY_UNAVAILABLE, detail=str(exc))

    def _detach_grant(self):
        """Only for a provably unpublished grant or a successful own-row delete."""
        self._detached_lease = self.lease_id
        self.lease_id, self.ttl = 0, 0
        self._registration = self._pending_registration = None
        self._revoke_detached()

    def _revoke_detached(self):
        if self._detached_lease:
            try:
                self.members.store.lease_revoke(self._detached_lease)
            except (StoreUnavailable, StoreError, AmbiguousCommit):
                return  # A later stop retries this exact, detached lease only.
            self._detached_lease = 0

    def recover(self, envelope_bytes, *, deadline=None):
        """Adopt the exact stored lease under E/L/Q/route, without KeepAlive.

        A fresh authenticated trainer drain is required. Old deltas remain on
        the same lease, but only a subsequent R1-LD can authorize a new claim.
        Unknown adoption never revokes the possibly adopted lease.
        """
        with self._tick_lock:
            if self.lease_id or self._stopped:
                return T.Outcome(D.REFUSED_STATE)
            try:
                M.require(self.ro["v"] == 1 or deadline is not None, D.REFUSED_DEADLINE,
                          "v2 recovery requires the original request deadline")
                h = self._validate_ingress(self.verify_heartbeat(envelope_bytes), deadline)
                if self._recovery_attempt is None:
                    self._recovery_attempt = (envelope_bytes, deadline)
                else:
                    original, original_deadline = self._recovery_attempt
                    M.require(envelope_bytes == original, D.REFUSED_STATE,
                              "retry must retain original recovery heartbeat")
                    if original_deadline is not None:
                        deadline = original_deadline if deadline is None else min(deadline, original_deadline)
                    self._recovery_attempt = (original, deadline)
                M.require(deadline is None or time.monotonic() < deadline, D.REFUSED_DEADLINE)
                pid, inc = h["participant_id"], h["incarnation"]
                key = _relay_key(self.peer)
                r = T.read(self.members.store, self.members.p,
                    ["policy", "route", key, *self._keys(), *_subject_keys(pid, inc),
                     *self._admission_keys(pid, inc)])
                tx, policy = self._base(r)
                _snapshots(self.snapshot_reader, self.members, pid, inc)
                _live_relay(tx, r, self.peer)
                if self.ro["v"] == 2:
                    _eligible(self.eligibility_reader, self.peer, tx, r, self.members.clock())
                else:
                    M.require(self.verify_relay(self.peer) is True, D.REFUSED_AUTH)
                row = r.get(key)
                value = RELAY_LEASE.decode(row.value)
                ceiling = (self.timing["T_hb_max"] - self.timing["max_skew"]) // 1000 - 1
                M.require(0 < self.members.store.lease_ttl(row.lease) <= ceiling, D.REFUSED_AUTH)
                sess, owner = _subject(tx, r, pid, inc)
                self._admission(tx, r, pid, inc)
                M.require(owner is not None and owner["owner_peer_id"] == self.peer
                    and owner["incarnation"] == inc and owner["lease_id"] == sess["lease_id"]
                    and owner["term"] == sess["liveness_owner_term"]
                    and sess["liveness_owner"] == self.peer, D.REFUSED_TERM)
                self.ttl = ceiling
                self._updated_session(sess, h, self.members.clock(), policy)
                tx.put(key, RELAY_LEASE.encode(dict(value, term=M.successor(value["term"]))), lease=row.lease)
                M.require(deadline is None or time.monotonic() < deadline, D.REFUSED_DEADLINE)
                out = self._submit(tx, phase="recover")
                # UNKNOWN cannot be retried by this instance. Definite compare
                # failure retains only identity/deadline, never unusable lease state.
                self.lease_id = row.lease if out.status in (D.OK, D.UNKNOWN_COMMIT) else 0
                if not self.lease_id:
                    self.ttl = 0
                if out.status == D.OK:
                    self._registration = replace(row, value=tx.success[-1].value,
                        mod_revision=out.revision, version=row.version + 1)
                return out
            except (T.Refuse, DynError) as exc:
                _refusal_site('recovery',exc)
                return T.Outcome(exc.status, detail=str(exc))
            except (StoreUnavailable, StoreError) as exc:
                # This lease belongs to the stored registration, not to this
                # failed local attempt. Never revoke it on recovery failure.
                self.lease_id, self.ttl = 0, 0
                return T.Outcome(D.RETRY_UNAVAILABLE, detail=str(exc))

    def submit_heartbeat(self, envelope_bytes, *, deadline=None):
        """Queue one verified attempt. Tickets complete only after commit/refusal."""
        return self._queue_heartbeat(self.verify_heartbeat(envelope_bytes), deadline=deadline)

    def _validate_ingress(self, verified_body, deadline):
        body = M.HEARTBEAT.validate(verified_body)
        M.require(S.binding_of(body) == S.binding_of(self.members.binding), D.REFUSED_BINDING)
        M.require(deadline is None or time.monotonic() < deadline, D.REFUSED_DEADLINE)
        age = self.members.clock() - body["time_unix_ms"]
        M.require(-self.timing["max_skew"] <= age <= self.timing["T_hb_max"] + self.timing["max_skew"],
                  D.REFUSED_DEADLINE)
        M.require(body["incarnation"] > 0 and body["sequence"] > 0, D.REFUSED_REPLAY)
        M.require(len(body["rank_progress"]) == self.ro["rank_count"], D.RECORD_REJECTED)
        # Snapshot the verified payload; callers cannot mutate queued authority.
        return cbor.decode(cbor.encode(body))

    def submit_authenticated(self, envelope_bytes, *, participant_id, incarnation,
                             sequence, deadline):
        """Runtime ingress: bind B1 signature to RpcAuth before queueing.

        The current SessionRecord screens incarnation/replay, then R1-LD checks
        it again under CAS. Ownership is read only by the drain transaction.
        """
        body = self._validate_ingress(self.verify_heartbeat(envelope_bytes), deadline)
        M.require((body["participant_id"], body["incarnation"]) == (participant_id, incarnation),
                  D.WRONG_INCARNATION)
        M.require(body["sequence"] == sequence, D.PAYLOAD_FORK)
        sess = self.members.session(participant_id)
        M.require(sess is not None and sess["incarnation"] == incarnation, D.WRONG_INCARNATION)
        M.require(sequence > sess["heartbeat_seq"], D.REFUSED_REPLAY)
        return self._queue_heartbeat(body, deadline=deadline)

    def _queue_heartbeat(self, verified_body, *, deadline=None):
        """Internal ingress for an envelope already verified by the RPC handler."""
        body = M.HEARTBEAT.validate(verified_body)
        M.require(S.binding_of(body) == S.binding_of(self.members.binding), D.REFUSED_BINDING)
        return self._queue_reports([body], deadline=deadline)[0]

    def _queue_reports(self, bodies, *, deadline=None):
        """Reserve a complete authenticated batch or refuse it without queueing."""
        with self._queue_lock:
            M.require(not self._stopped and self.lease_id and self._registration is not None,
                      D.RETRY_UNAVAILABLE)
            # [DECISION] Pending attempts share the sealed lease population cap;
            # no new unsealed queue limit or unbounded duplicate-report queue.
            M.require(len(self._pending) + len(bodies) <= self.limits["at31_leases"], D.REFUSED_LIMIT)
            tickets = [HeartbeatTicket(cbor.decode(cbor.encode(body)), self.members.clock(), deadline)
                       for body in bodies]
            self._pending.extend(tickets)
            self.counters["attempts"] += len(tickets)
            return tickets

    def _updated_session(self, sess, h, received, policy):
        M.require(h["sequence"] > sess["heartbeat_seq"], D.REFUSED_REPLAY)
        now = self.members.clock()
        age = received - h["time_unix_ms"]
        M.require(received <= now
            and -self.timing["max_skew"] <= age
            <= self.timing["T_hb_max"] + self.timing["max_skew"], D.REFUSED_DEADLINE)
        progress = h["rank_progress"]
        M.require(len(progress) == policy["rank_count"], D.RECORD_REJECTED)
        first = sess["heartbeat_seq"] == 0
        M.require(first or all(a >= b for a, b in zip(progress, sess["rank_progress"])), D.REFUSED_STATE)
        times = [received if first or a > b else t
                 for a, b, t in zip(progress, sess["rank_progress"], sess["rank_progress_at"])]
        training = policy["run_status"] in ("TRAINING", "DRAINING")
        if training and not first:
            started=0
            if policy.get('v') == 2 and 'cpu_lifecycle' in policy:
                started=policy.get('training_started_unix_ms',0)
                M.require(type(started) is int and 0 <= started <= received,D.REFUSED_DEADLINE)
            # rank_progress_at remains the timestamp of ACTUAL progress.
            # Only the immutable, signed and CAS-pinned original T-46.G
            # start may bound opening time outside the optimizer interval.
            M.require(all(0 <= received - max(t,started) <= self.timing["T_rank"] for t in times), D.REFUSED_DEADLINE)
        fresh = received + self.timing["session_ttl"]
        M.require(now + self.ttl * 1000 + self.timing["max_skew"] + 1000 <= fresh,
                  D.REFUSED_DEADLINE, "cached report cannot grant a full TTL")
        baseline = progress if first else sess["rank_baseline"]
        return dict(sess, heartbeat_seq=h["sequence"], rank_progress=progress,
            rank_baseline=baseline, rank_progress_at=times,
            training_entitled=training and not first and all(a > b for a, b in zip(progress, baseline)),
            progress_vector_digest=M.digest(progress), progress_observed_at=received,
            fresh_until=fresh)

    def _delta_slot(self):
        """Keep every subject's original current delta across separate drains.

        A slot is reusable only when other retained ORIGINAL delta rows cover
        all its entries. Their exact bytes/revisions/leases join the next CAS.
        This is bounded by the existing read_sources inventory ceiling; a full
        uncovered inventory refuses rather than discarding live evidence.
        """
        from mesh.control.client import prefix_end
        prefix = self.members.p.key(S.rest('liveness-delta',self.peer.hex())+'/')
        rows,_,more,_ = self.members.store.range(prefix,prefix_end(prefix.encode()),
            limit=self.limits['at31_leases'])
        M.require(not more,D.REFUSED_LIMIT)
        occupied,latest = {},{}
        for row in rows:
            delta = LIVENESS_DELTA.decode(row.value)
            M.require(delta['relay_peer_id'] == self.peer and S.binding_of(delta) ==
                S.binding_of(self.members.binding) and row.key == prefix+str(delta['slot']),D.REFUSED_BINDING)
            occupied[delta['slot']] = (row,delta)
            if row.lease != self.lease_id:continue
            M.require(delta['lease_id'] == str(self.lease_id),D.REFUSED_AUTH)
            for entry in delta['entries']:
                identity = tuple(entry[k] for k in ('participant_id','incarnation','owner_term'))
                prior = latest.get(identity)
                if prior is None or entry['heartbeat_seq'] > prior[0]['heartbeat_seq']:
                    latest[identity] = (entry,row)
                elif entry['heartbeat_seq'] == prior[0]['heartbeat_seq']:
                    M.require(entry == prior[0],D.PAYLOAD_FORK)
        for slot,(row,delta) in sorted(occupied.items()):
            if row.lease != self.lease_id:continue
            guards = {row.key:row}
            for entry in delta['entries']:
                identity = tuple(entry[k] for k in ('participant_id','incarnation','owner_term'))
                other,cover = latest[identity]
                if cover.key == row.key or other['heartbeat_seq'] <= entry['heartbeat_seq'] or\
                        other['fresh_until'] < entry['fresh_until']:
                    break
                guards[cover.key] = cover
            else:
                return slot,tuple(guards.values())
        for slot in range(self.limits['at31_leases']):
            if slot not in occupied:return slot,()
        raise T.Refuse(D.REFUSED_LIMIT,'no covered R1 delta slot available')

    def _batch(self, tickets, slot, retained=()):
        # A batch and its confirmed session deliveries consume ONE original
        # accepted source cut. Keep its adoption/trust lock through that
        # conjunction; fresh etcd rows, ticket deadlines and every lease/fence
        # compare still run at their original points.
        with self._source_cut():
            return self._batch_at_cut(tickets,slot,retained)

    def _source_cut(self):
        source = getattr(self.eligibility_reader,'sources',None)
        cut = getattr(source,'cut',None)
        return cut() if callable(cut) else nullcontext()

    def _batch_at_cut(self,tickets,slot,retained=()):
        p = self.members.p
        key = S.rest("liveness-delta", self.peer.hex(), slot)
        retained = tuple((p.suffix_of(row.key),row) for row in retained)
        from mesh.control import native_session_source
        keys = ["policy", "route", key, _relay_key(self.peer), *self._keys(), *(k for k,_ in retained),
                *(k for t in tickets for k in [*_subject_keys(t.report["participant_id"], t.report["incarnation"]),
                    *self._admission_keys(t.report["participant_id"], t.report["incarnation"]),
                    *native_session_source.keys(self.ro, t.report["participant_id"])])]
        reads = T.read(self.members.store, p, keys)
        tx, policy = self._base(reads)
        self._relay(tx, reads)
        for suffix,row in retained:
            M.require(reads.get(suffix) == row,D.REFUSED_PREDECESSOR)
            tx.row(suffix,row).lease(suffix,self.lease_id)
        old = reads.decoded(key, LIVENESS_DELTA)
        tx.row(key, reads.get(key))
        entries, accepted, sessions, results = [], [], [], {}
        for ticket in tickets:
            h = ticket.report
            pid, inc = h["participant_id"], h["incarnation"]
            try:
                M.require(ticket.deadline is None or time.monotonic() < ticket.deadline,
                          D.REFUSED_DEADLINE)
                _snapshots(self.snapshot_reader, self.members, pid, inc, allow_stale_renewal=True)
                sub = T.Txn(p)
                sess, owner = _subject(sub, reads, pid, inc)
                self._admission(sub, reads, pid, inc)
                M.require(owner is not None and owner["incarnation"] == inc
                    and owner["lease_id"] == sess["lease_id"] and owner["owner_peer_id"] == self.peer
                    and sess["liveness_owner"] == self.peer
                    and owner["term"] == sess["liveness_owner_term"], D.REFUSED_TERM)
                # R1-LD derives the owner term from this batch's CAS-pinned read,
                # never from a per-RPC read or an ingress authorization cache.
                term = owner["term"]
                new = self._updated_session(sess, h, ticket.received, policy)
                native_session_source.put_session(sub, reads, self.selection, new)
                # The delta is a receipt of these same CAS-pinned session writes,
                # not a second advancing sequence authority.
                entries.append(dict(participant_id=pid, incarnation=inc, owner_term=term,
                    heartbeat_seq=new["heartbeat_seq"], fresh_until=new["fresh_until"], payload_hash=M.digest(h)))
                tx.compares.extend(sub.compares)
                tx.success.extend(sub.success)
                accepted.append(ticket)
                sessions.append(new)
            except (T.Refuse, DynError) as exc:
                _refusal_site('subject',exc)
                results[id(ticket)] = T.Outcome(exc.status, reads.revision, detail=str(exc))
        if not accepted:
            return results
        delta = dict(v=1, **S.binding_of(self.members.binding),
            term=1 if old is None else M.successor(old["term"]), relay_peer_id=self.peer,
            lease_id=str(self.lease_id), slot=slot, renewal_state="pending",
            entries=sorted(entries, key=lambda e: e["participant_id"]))
        raw = LIVENESS_DELTA.encode(delta)
        # [RULING-PENDING R-1] Use the sealed p99 ceiling for EVERY delta value.
        M.require(len(raw) <= min(self.limits["p99_value_bytes"], self.limits["max_value_bytes"]), D.REFUSED_LIMIT)
        tx.put(key, raw, lease=self.lease_id)
        M.require(all(t.deadline is None or time.monotonic() < t.deadline for t in accepted),
                  D.REFUSED_DEADLINE)
        out = self._submit(tx, phase="delta")
        for ticket in accepted:
            results[id(ticket)] = out
        if out.status == D.RETRY_UNAVAILABLE:
            # Diagnose a raced transfer from current state; failed conjunctions
            # have no writes and must report old owner terms as TERM.
            after = T.read(self.members.store, p, keys)
            for ticket in accepted:
                key = S.rest("liveness", ticket.report["participant_id"])
                owner = after.decoded(key, LIVENESS_OWNER)
                before = reads.decoded(key, LIVENESS_OWNER)
                if owner is None or (owner["term"] != before["term"]
                                     or owner["owner_peer_id"] != self.peer):
                    results[id(ticket)] = T.Outcome(D.REFUSED_TERM, after.revision)
        if out.status == D.OK:
            self.counters["logical_accepted"] += len(accepted)
            self.counters["txn_delta"] += 1
            if self.selection is not None:
                # Every successful R1-LD slot owns its session deliveries;
                # renewal_slot below only coalesces the shared relay KeepAlive.
                # Historical v1 draft callers retain their relay-only behavior.
                if _lazy_session_keepalive_enabled(self.ro):
                    now_m = time.monotonic()
                    due = [
                        (ticket, session)
                        for ticket, session in zip(accepted, sessions)
                        if _session_keepalive_due(self._session_keepalive_cache, int(session["lease_id"]), now_mono=now_m)
                    ]
                    if due:
                        self._renew_sessions_batched(due)
                else:
                    for ticket, session in zip(accepted, sessions):
                        self._renew_session(session, deadline=ticket.deadline)
        return results

    def _renew_sessions_batched(self, due_pairs):
        """Batch _confirm_sessions across all due leases in a heartbeat tick."""
        now_m = time.monotonic()
        eligible = []
        for ticket, session in due_pairs:
            try:
                lease = int(session["lease_id"])
                ttl = self.members._granted_ttl(lease)
                M.require(0 < ttl <= self.members._session_ttl(), D.REFUSED_DEADLINE)
                M.require(not self._stopped, D.RETRY_UNAVAILABLE)
                if ticket.deadline is not None and time.monotonic() >= ticket.deadline:
                    continue
                rem = self.members.store.lease_ttl(lease)
                M.require(0 < rem <= ttl, D.REFUSED_AUTH, 'original session lease expired')
                if rem > ttl * 0.6:
                    self._session_keepalive_cache[lease] = (ttl, now_m)
                    continue
                eligible.append((ticket, session, lease, ttl))
            except (T.Refuse, DynError, StoreUnavailable, StoreError, AmbiguousCommit):
                pass
        if not eligible:
            return
        try:
            self._confirm_sessions([s for _, s, _, _ in eligible])
        except (T.Refuse, DynError, StoreUnavailable, StoreError, AmbiguousCommit):
            return
        for ticket, session, lease, ttl in eligible:
            try:
                if ticket.deadline is not None and time.monotonic() >= ticket.deadline:
                    continue
                self.members._session_keepalive_slot()
                M.require(self.members.clock() + ttl * 1000 + self.timing["max_skew"] + 1000
                          <= session["fresh_until"], D.REFUSED_DEADLINE)
                returned = self.members.store.lease_keepalive_once(lease)
                M.require(0 < returned <= ttl, D.REFUSED_AUTH)
                self._session_keepalive_cache[lease] = (ttl, time.monotonic())
                self.counters["keepalive_session"] += 1
                with self.members._counters_lock:
                    self.members.counters["keepalive_session"] += 1
            except (T.Refuse, DynError, StoreUnavailable, StoreError, AmbiguousCommit):
                pass

    def _renew_session(self, session, *, deadline):
        """Deliver once after confirmed R1-LD, never from cached delta claims.

        A failed/ambiguous delivery does not erase the committed heartbeat and
        is never retried without another newly accepted trainer heartbeat.
        """
        try:
            lease = int(session["lease_id"])
            self.counters["session_grant_lookup"] += 1
            self.counters["session_grant_request_bytes"] += len(json.dumps({"ID": str(lease)}).encode())
            ttl = self.members._granted_ttl(lease)
            M.require(0 < ttl <= self.members._session_ttl(), D.REFUSED_DEADLINE)
            self.members._session_keepalive_slot()
            M.require(not self._stopped, D.RETRY_UNAVAILABLE)
            M.require(deadline is None or time.monotonic() < deadline, D.REFUSED_DEADLINE)
            M.require(0 < self.members.store.lease_ttl(lease) <= ttl, D.REFUSED_AUTH,
                      'original session lease expired')
            self._confirm_sessions([session])
            M.require(deadline is None or time.monotonic() < deadline, D.REFUSED_DEADLINE)
            # Check after grant lookup/pacing, immediately before delivery.
            # KeepAlive restores the SESSION grant, not the shorter relay TTL.
            M.require(self.members.clock() + ttl * 1000 + self.timing["max_skew"] + 1000
                      <= session["fresh_until"], D.REFUSED_DEADLINE)
            self.counters["session_keepalive_attempt"] += 1
            self.counters["session_keepalive_request_bytes"] += len(json.dumps({"ID": str(lease)}).encode())
            returned = self.members.store.lease_keepalive_once(lease)
            M.require(0 < returned <= ttl, D.REFUSED_AUTH)
            self.counters["keepalive_session"] += 1
            with self.members._counters_lock:
                self.members.counters["keepalive_session"] += 1
        except (T.Refuse, DynError, StoreUnavailable, StoreError, AmbiguousCommit):
            pass

    def _confirm_sessions(self, sessions):
        """Fresh linearizable E/fence/eligibility/admission CAS before delivery.

        KeepAlive itself has no compare API. This closes the commit/pacing gap;
        a revoke concurrent with the final external RPC remains TTL-bounded.
        """
        keys = ["policy", "route", *self._keys(), _relay_key(self.peer)]
        for session in sessions:
            pid, inc = session["participant_id"], session["incarnation"]
            keys.extend([*_subject_keys(pid, inc), *self._admission_keys(pid, inc)])
        reads = T.read(self.members.store, self.members.p, keys)
        tx, _ = self._base(reads)
        self._relay(tx, reads)
        for expected in sessions:
            pid, inc = expected["participant_id"], expected["incarnation"]
            _snapshots(self.snapshot_reader, self.members, pid, inc, allow_stale_renewal=True)
            current, owner = _subject(tx, reads, pid, inc)
            self._admission(tx, reads, pid, inc)
            M.require(current == expected and owner is not None
                and owner["incarnation"] == inc and owner["lease_id"] == current["lease_id"]
                and owner["owner_peer_id"] == current["liveness_owner"] == self.peer
                and owner["term"] == current["liveness_owner_term"], D.REFUSED_TERM)
        out = self._submit(tx, phase="renewal_check")
        M.require(out.status == D.OK, out.status, "renewal authority moved")

    def tick(self, *, force=False):
        """Flush bounded batches. Empty ticks never keep a relay alive."""
        # A periodic members worker can take the original queued tickets
        # before the ingress thread's forced tick. Scope the actual bounded
        # drain, retaining EVERY ticket's original deadline and live checks.
        with ExitStack() as scope:
            if type(self.snapshot_reader) is AcceptedFenceReader:
                scope.enter_context(self.snapshot_reader.scope())
            for source in (self.eligibility_reader,getattr(self.eligibility_reader,'sources',None)):
                for name in ('peer_record_scope','verification_scope'):
                    factory = getattr(source,name,None)
                    if callable(factory):scope.enter_context(factory())
            return self._tick(force=force)

    def _tick(self, *, force=False):
        with self._tick_lock:
            with self._queue_lock:
                pending = bool(self._pending)
            # Keep the original accepted cut across the delta, confirmed
            # session deliveries AND the one-shot relay claim. A queued head
            # adoption cannot interleave and repeat large verification between
            # those dependent phases. Empty ticks still open no authority cut.
            with self._source_cut() if pending else nullcontext():
                return self._tick_at_cut(force=force)

    def _tick_at_cut(self, *, force=False):
        with self._tick_lock:
            now = self.members.clock()
            if not force and self._last_tick is not None and now - self._last_tick < self.timing["T_hb"]:
                return {}
            self._last_tick = now
            self._claimable.clear()
            with self._queue_lock:
                pending, self._pending = self._pending, deque()
            results, slot, renewal_slot = {}, 0, None
            while pending:
                # Build the actual v2 conjunction, compact identical reader
                # guards, and check ops/value/gateway bytes before submission.
                # Reader sets vary; a stale fixed per-subject estimate is unsafe.
                n = self.limits["heartbeat_batch"]
                batch, remaining, seen = [], deque(), set()
                while pending:
                    ticket = pending.popleft()
                    if ticket.deadline is not None and time.monotonic() >= ticket.deadline:
                        ticket.outcome = T.Outcome(D.REFUSED_DEADLINE)
                        ticket.ready.set()
                        continue
                    pid = ticket.report["participant_id"]
                    if len(batch) < n and pid not in seen:
                        batch.append(ticket)
                        seen.add(pid)
                    else:
                        remaining.append(ticket)
                pending = remaining
                if not batch:
                    continue
                try:
                    M.require(not self._stopped, D.RETRY_UNAVAILABLE)
                    while True:
                        try:
                            retained = ()
                            if self.selection is not None and self.ro['v'] == 2:
                                slot,retained = self._delta_slot()
                            outcomes = self._batch(batch, slot, retained)
                            break
                        except (T.Refuse, DynError) as exc:
                            if exc.status != D.REFUSED_LIMIT or len(batch) == 1:
                                raise
                            pending.appendleft(batch.pop())
                    if renewal_slot is None and any(out.status == D.OK for out in outcomes.values()):
                        renewal_slot = slot
                except (T.Refuse, DynError) as exc:
                    _refusal_site('delta',exc)
                    outcomes = {id(t): T.Outcome(exc.status, detail=str(exc)) for t in batch}
                except (StoreUnavailable, StoreError) as exc:
                    outcomes = {id(t): T.Outcome(D.RETRY_UNAVAILABLE, detail=str(exc)) for t in batch}
                for ticket in batch:
                    ticket.outcome = outcomes[id(ticket)]
                    ticket.ready.set()
                    pid = ticket.report["participant_id"]
                    # Preserve logical success when a subsequent duplicate refuses;
                    # every attempt still has its own independently resolved ticket.
                    if pid not in results or not results[pid].ok:
                        results[pid] = ticket.outcome
                slot += 1
            # One relay lease needs one claim/KeepAlive per tick, regardless of
            # how many bounded delta batches terminated trainer heartbeats.
            if renewal_slot is not None:
                self._claimable.add(renewal_slot)
                self.renew_relay(renewal_slot)
            return results

    def renew_relay(self, slot):
        """One-shot relay-only KeepAlive; cached old-term reports cannot renew."""
        with self._tick_lock:
            return self._renew_relay(slot)

    def _renew_relay(self, slot):
        if self._stopped:
            return T.Outcome(D.RETRY_UNAVAILABLE)
        try:
            with self._source_cut():
                return self._renew_relay_at_cut(slot)
        except (T.Refuse,DynError) as exc:
            _refusal_site('relay-renewal-source',exc)
            return T.Outcome(exc.status,detail=str(exc))
        except (StoreUnavailable,StoreError) as exc:
            return T.Outcome(D.RETRY_UNAVAILABLE,detail=str(exc))

    def _renew_relay_at_cut(self,slot):
        if self._stopped:
            return T.Outcome(D.RETRY_UNAVAILABLE)
        key = S.rest("liveness-delta", self.peer.hex(), slot)
        grace_head_cid = None
        grace_age_ms = None
        grace_t_hb_max = None
        grace_t_stale = None
        grace_ttl_before = None
        allow_stale = False
        if isinstance(self.snapshot_reader, AcceptedFenceReader):
            hs = self.snapshot_reader.head_status()
            if hs is not None:
                h_cid, h_age, t_hb_max, t_stale = hs
                if h_age <= t_hb_max:
                    if self._relay_grace_head_cid is not None and self._relay_grace_head_cid != h_cid:
                        self._relay_grace_head_cid = None
                elif h_age > t_stale or not renewal_stale_head_grace_enabled():
                    self.counters["renewal_head_age_skipped"] += 1
                    ttl_now = self.members.store.lease_ttl(self.lease_id) if self.lease_id else -1
                    logging.getLogger(__name__).warning(
                        "LEASE_RENEWAL_HEAD_AGE action=skipped partition=%s lease_id=%s head_age_s=%.3f "
                        "t_hb_max_s=%.1f t_stale_s=%.1f ttl_s=%s reason=%s count=%d",
                        self.members.p.label, self.lease_id, h_age / 1000.0,
                        t_hb_max / 1000.0, t_stale / 1000.0, ttl_now,
                        "above_t_stale" if h_age > t_stale else "grace_disabled",
                        self.counters["renewal_head_age_skipped"],
                    )
                    return T.Outcome(D.RETRY_UNAVAILABLE, detail="adopted fence head is stale")
                else:
                    ttl_now = self.members.store.lease_ttl(self.lease_id) if self.lease_id else -1
                    if self._relay_grace_head_cid == h_cid:
                        self.counters["renewal_head_age_skipped"] += 1
                        logging.getLogger(__name__).warning(
                            "LEASE_RENEWAL_HEAD_AGE action=skipped partition=%s lease_id=%s head_age_s=%.3f "
                            "t_hb_max_s=%.1f t_stale_s=%.1f ttl_s=%s reason=grace_already_used count=%d",
                            self.members.p.label, self.lease_id, h_age / 1000.0,
                            t_hb_max / 1000.0, t_stale / 1000.0, ttl_now,
                            self.counters["renewal_head_age_skipped"],
                        )
                        return T.Outcome(D.RETRY_UNAVAILABLE, detail="relay grace renewal already used for stale head")
                    defer_until_ms = min(t_stale - 5000, t_hb_max + 3000)
                    if h_age < defer_until_ms and ttl_now > 13:
                        self.counters["renewal_head_age_deferred"] += 1
                        logging.getLogger(__name__).warning(
                            "LEASE_RENEWAL_HEAD_AGE action=deferred partition=%s lease_id=%s head_age_s=%.3f "
                            "t_hb_max_s=%.1f t_stale_s=%.1f ttl_s=%s count=%d",
                            self.members.p.label, self.lease_id, h_age / 1000.0,
                            t_hb_max / 1000.0, t_stale / 1000.0, ttl_now,
                            self.counters["renewal_head_age_deferred"],
                        )
                        return T.Outcome(D.RETRY_UNAVAILABLE, detail="relay renewal deferred under head age")
                    allow_stale = True
                    grace_head_cid = h_cid
                    grace_age_ms = h_age
                    grace_t_hb_max = t_hb_max
                    grace_t_stale = t_stale
                    grace_ttl_before = ttl_now
        try:
            initial = T.read(self.members.store, self.members.p, [key])
            delta = initial.decoded(key, LIVENESS_DELTA)
            M.require(delta is not None, D.REFUSED_AUTH)
            keys = ["policy", "route", key, _relay_key(self.peer), *self._keys(),
                    *(k for e in delta["entries"] for k in [*_subject_keys(e["participant_id"], e["incarnation"]),
                        *self._admission_keys(e["participant_id"], e["incarnation"])])]
            reads = T.read(self.members.store, self.members.p, keys)
            M.require(reads.get(key) == initial.get(key), D.REFUSED_TERM)
            tx, _ = self._base(reads)
            self._relay(tx, reads)
            M.require(initial.get(key).lease == self.lease_id
                and delta["lease_id"] == str(self.lease_id)
                and delta["relay_peer_id"] == self.peer and delta["slot"] == slot
                and S.binding_of(delta) == S.binding_of(self.members.binding), D.REFUSED_AUTH)
            for entry in delta["entries"]:
                pid, inc = entry["participant_id"], entry["incarnation"]
                _snapshots(self.snapshot_reader, self.members, pid, inc, allow_stale_renewal=allow_stale)
                sess, owner = _subject(tx, reads, pid, inc)
                self._admission(tx, reads, pid, inc)
                M.require(owner is not None and owner["incarnation"] == inc
                    and owner["lease_id"] == sess["lease_id"] and owner["owner_peer_id"] == self.peer
                    and sess["liveness_owner"] == self.peer
                    and owner["term"] == entry["owner_term"] == sess["liveness_owner_term"], D.REFUSED_TERM)
                M.require(sess["heartbeat_seq"] == entry["heartbeat_seq"]
                    and sess["fresh_until"] == entry["fresh_until"], D.REFUSED_REPLAY)
                M.require(self.members.clock() + self.ttl * 1000 + self.timing["max_skew"] + 1000
                    <= entry["fresh_until"], D.REFUSED_DEADLINE)
            M.require(delta["renewal_state"] == "pending", D.REFUSED_REPLAY)
            M.require(slot in self._claimable, D.REFUSED_AUTH, "fresh drain required after recovery")
            self._claimable.remove(slot)
            tx.row(key, reads.get(key)).put(key,
                LIVENESS_DELTA.encode(dict(delta, renewal_state="claimed")), lease=self.lease_id)
            out = self._submit(tx, phase="relay_claim")
            if out.status == D.OK and not self._stopped:
                # Claimed is terminal even on ambiguous/failed KeepAlive.
                if self.selection is not None:
                    sessions = [reads.decoded(S.rest("sess", e["participant_id"]), M.SESSION_RECORD)
                                for e in delta["entries"]]
                    M.require(0 < self.members.store.lease_ttl(self.lease_id) <= self.ttl,
                              D.REFUSED_AUTH, 'original relay lease expired')
                    self._confirm_sessions(sessions)
                    M.require(all(self.members.clock() + self.ttl * 1000
                        + self.timing["max_skew"] + 1000 <= s["fresh_until"] for s in sessions),
                        D.REFUSED_DEADLINE)
                ttl = self.members.store.lease_keepalive_once(self.lease_id)
                M.require(0 < ttl <= self.ttl, D.REFUSED_AUTH)
                self.counters["keepalive_relay"] += 1
                self._mark_reg_confirmed()
                if grace_head_cid is not None:
                    self._relay_grace_head_cid = grace_head_cid
                    self.counters["renewal_head_age_grace_renewed"] += 1
                    logging.getLogger(__name__).warning(
                        "LEASE_RENEWAL_HEAD_AGE action=grace_renewed partition=%s lease_id=%s head_age_s=%.3f "
                        "t_hb_max_s=%.1f t_stale_s=%.1f ttl_before_s=%s count=%d",
                        self.members.p.label, self.lease_id, grace_age_ms / 1000.0,
                        grace_t_hb_max / 1000.0, grace_t_stale / 1000.0, grace_ttl_before,
                        self.counters["renewal_head_age_grace_renewed"],
                    )
            return out
        except (T.Refuse, DynError) as exc:
            _refusal_site('relay-renewal',exc)
            return T.Outcome(exc.status, detail=str(exc))
        except AmbiguousCommit as exc:
            return T.Outcome(D.UNKNOWN_COMMIT, detail=str(exc))
        except (StoreUnavailable, StoreError) as exc:
            return T.Outcome(D.RETRY_UNAVAILABLE, detail=str(exc))

    def read_sources(self, pids):
        """One bounded committed member cohort plus current R1 evidence.

        Projection receives its existing CommittedMember type and must install
        validate_source as its validator. No AuthKey uses the relay lease.
        Fences propagate through the ordinary source path even after relay loss.
        """
        from mesh.control import projection as P
        from mesh.control.client import prefix_end
        pids = tuple(pids)
        M.require(0 < len(pids) <= 6 and len(set(pids)) == len(pids), D.REFUSED_LIMIT)
        initial = T.read(self.members.store, self.members.p, [S.rest("part", pid) for pid in pids])
        parts = [initial.decoded(S.rest("part", pid), M.PARTICIPANT_RECORD) for pid in pids]
        M.require(all(part is not None for part in parts), D.REFUSED_AUTH)
        keys = ["lineage", "policy", "route", self.members.leader.suffix, _relay_key(self.peer), *self._keys()]
        for pid, part in zip(pids, parts):
            keys.extend([*_subject_keys(pid, part["incarnation"]),
                         *self._admission_keys(pid, part["incarnation"])])
        r = T.read(self.members.store, self.members.p, keys)
        tx, _ = self._base(r)
        leader = r.get(self.members.leader.suffix)
        M.require(leader is not None and leader.value == self.members.leader.value
                  and leader.mod_revision == self.members.leader.leader_revision
                  and leader.lease == self.members.leader.lease_id, D.RETRY_NOT_LEADER)
        M.require(r.decoded("lineage", S.LINEAGE_BINDING) == self.members.binding, D.REFUSED_BINDING)
        prefix = self.members.p.key(S.rest("liveness-delta", self.peer.hex()) + "/")
        rows, _, more, _ = self.members.store.range(prefix, prefix_end(prefix.encode()),
            revision=r.revision, limit=self.limits["at31_leases"])
        M.require(not more, D.REFUSED_LIMIT)
        deltas = [LIVENESS_DELTA.decode(row.value) for row in rows if row.lease == self.lease_id]
        result = []
        for pid, part in zip(pids, parts):
            inc = part["incarnation"]
            fence = r.decoded(S.rest("fence", pid, inc), M.FENCE_RECORD)
            current = r.decoded(S.rest("part", pid), M.PARTICIPANT_RECORD)
            M.require(current is not None and current["incarnation"] == inc, D.REFUSED_TERM)
            sess = r.decoded(S.rest("sess", pid), M.SESSION_RECORD)
            if fence is None:
                self._relay(tx, r)
                _snapshots(self.snapshot_reader, self.members, pid, inc)
                sess, owner = _subject(tx, r, pid, inc)
                self._admission(tx, r, pid, inc)
                M.require(owner is not None and owner["incarnation"] == inc
                    and owner["owner_peer_id"] == sess["liveness_owner"] == self.peer
                    and owner["term"] == sess["liveness_owner_term"]
                    and owner["lease_id"] == sess["lease_id"], D.REFUSED_TERM)
                M.require(self.members.clock() < sess["fresh_until"] and any(
                    d["relay_peer_id"] == self.peer and d["lease_id"] == str(self.lease_id)
                    and S.binding_of(d) == S.binding_of(self.members.binding) and any(
                        e["participant_id"] == pid and e["incarnation"] == inc
                        and e["owner_term"] == owner["term"]
                        and e["heartbeat_seq"] == sess["heartbeat_seq"]
                        and e["fresh_until"] == sess["fresh_until"] for e in d["entries"])
                    for d in deltas), D.REFUSED_AUTH, "no current authenticated R1 delta")
            revision = max(r.get(k).mod_revision for k in _subject_keys(pid, inc) if r.get(k) is not None)
            # Bytes, not references into a mutable runtime object, are authority.
            snapshot = (cbor.encode(current), None if sess is None else cbor.encode(sess),
                        None if fence is None else cbor.encode(fence), revision)
            result.append(P.CommittedMember(dict(self.members.binding), current, sess, fence,
                revision, current["term"], _authority=self._source_authority, _snapshot=snapshot))
        return result

    def validate_source(self, source):
        M.require(source._authority is self._source_authority, D.REFUSED_RECEIPT)
        M.require(source.role == "trainer" and source.effect_scope == "participant"
                  and source.dependencies == ids.cid(cbor.encode([]))
                  and S.binding_of(source.binding) == S.binding_of(self.members.binding), D.REFUSED_RECEIPT)
        current = self.read_sources([source.member["participant_id"]])[0]
        snapshot = (cbor.encode(source.member), None if source.session is None else cbor.encode(source.session),
                    None if source.fence is None else cbor.encode(source.fence), source.revision)
        M.require(snapshot == source._snapshot == current._snapshot
                  and source.generation == current.generation, D.REFUSED_PREDECESSOR)
        return True

    def stop(self):
        """Fail outstanding ingress closed and revoke this instance's own lease."""
        if getattr(self, "_flusher", None) is not None:
            self._flusher.stop()
        with self._tick_lock:
            with self._queue_lock:
                self._stopped = True
                for ticket in self._pending:
                    ticket.outcome = T.Outcome(D.RETRY_UNAVAILABLE)
                    ticket.ready.set()
                self._pending.clear()
            self._revoke_detached()
            if self.lease_id and (self._registration is not None or self._pending_registration is not None):
                # Delete under the SAME E/L/Q/route and registration cut before
                # revoking. A former leader/instance cannot revoke an adopted
                # lease or detach the new leader's deltas.
                key = _relay_key(self.peer)
                try:
                    reads = T.read(self.members.store, self.members.p, ["policy", "route", "genesis", key])
                    tx, _ = self._base(reads)
                    row = reads.get(key)
                    if self._registration is None:
                        # A lost start reply can be reconciled only while its
                        # exact original bytes/lease still occupy the row.
                        M.require(row is not None and row.value == self._pending_registration,
                                  D.REFUSED_TERM)
                    _live_relay(tx, reads, self.peer, self.lease_id, self._registration)
                    tx.delete(key)
                    if self._submit(tx, phase="stop").status == D.OK:
                        self._detach_grant()
                except (T.Refuse, DynError, StoreUnavailable, StoreError, AmbiguousCommit):
                    pass  # Orphan expires; never revoke unproven ownership.
