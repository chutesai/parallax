"""Elected J services and the static-authority cutover (A1 I-05, AT-21)."""

from __future__ import annotations

import logging
import os
import random
import threading
import time
from pathlib import Path

from mesh.control import txn as T
from mesh.control import schema as S
from mesh.control.client import AmbiguousCommit, StoreError, StoreUnavailable
from mesh.wire.status import DynError
from mesh.wire.status import DynStatus as D

log = logging.getLogger(__name__)


def join_worker(thread, *, deadline):
    """Bound a join and retain the thread handle for a subsequent reap."""
    if thread is not None and thread.ident is not None and thread is not threading.current_thread():
        thread.join(timeout=max(0, deadline - time.monotonic()))
        if thread.is_alive():
            raise DynError(D.RETRY_UNAVAILABLE, "service tick still stopping: " + thread.name)


def revoke_lead(election, lead):
    """Revoke the exact lease before LeaseKeeper.stop can join its thread."""
    store = getattr(election, 'store', None)
    revoke = getattr(store, 'lease_revoke', None)
    try:
        if callable(revoke):
            revoke(lead.guard.lease_id)
    finally:
        lead.keeper.stop(revoke=True)


def finish_election_retirement(election, lead):
    """Resolve only this generation through original T56 identities and CAS.

    Expire's public API selects the current floor. A retiring worker must not
    select a successor, even if it arrives between our read and submission.
    Reuse T56.X's exact payload/receipt/replay contract with a pinned generation.
    A newer floor proves local retirement, not the result of an ambiguous RPC.
    """
    try:
        out = election.release(lead)
    except StoreError as exc:
        out = T.Outcome(D.UNKNOWN_COMMIT if isinstance(exc, AmbiguousCommit)
                        else D.RETRY_UNAVAILABLE, detail=str(exc))
    if out.ok:
        return out
    if lead.partition != election.p or lead.service != election.service:
        return T.Outcome(D.RETRY_NOT_LEADER, detail="retirement belongs to another election")
    generation = S.LEADER_RECORD.decode(lead.guard.value)['election_generation']

    def observed():
        reads = T.read(election.store, election.p, [election.floor_suffix, election.svc_suffix])
        floor = reads.decoded(election.floor_suffix, S.ELECTION_FLOOR)
        if floor is None or floor['generation'] < generation:
            return T.Outcome(D.REFUSED_TERM, reads.revision, detail="retiring floor unavailable or regressed")
        if floor['generation'] > generation or floor['state'] == 'TERMINAL':
            return T.Outcome(D.OK, reads.revision, detail="retiring generation already closed")
        if reads.get(election.svc_suffix) is not None:
            return T.Outcome(D.RETRY_UNAVAILABLE, reads.revision, detail="retiring generation still has a leader")
        return None

    done = observed()
    if done is not None:
        return done
    q = T.q_key('expire', election.service, generation)
    phash = T.payload_hash(dict(service=election.service, generation=generation, kind='expiry'))
    index = S.rest('replay', 'index', 'svc.'+election.service)

    def build(reads):
        floor = reads.decoded(election.floor_suffix, S.ELECTION_FLOOR)
        if floor is None or floor['generation'] != generation or floor['state'] != 'OPEN':
            raise T.Refuse(D.REFUSED_TERM, "retiring generation already moved")
        if reads.get(election.svc_suffix) is not None:
            raise T.Refuse(D.REFUSED_STATE, "retiring leader lease still live")
        tx = T.Txn(election.p).lineage(election.binding)
        election._policy(tx, reads, refuse_closed=False)
        tx.absent(election.svc_suffix).row(election.floor_suffix, reads.get(election.floor_suffix))
        tx.put(election.floor_suffix, S.ELECTION_FLOOR.encode(dict(
            floor, state='TERMINAL', term=floor['term']+1)))
        tx.charge_replay('svc.'+election.service, reads.get(index),
            live_window=election.live_window, source_lineage=election.binding['lineage_id'])
        tx.receipt(q, phash, 'OK', election.binding)
        return tx

    result = T.commit(election.store, election.p, q=q, phash=phash,
        read_suffixes=[election.floor_suffix, election.svc_suffix, 'policy', index], build=build)
    # A concurrent T56.X/T55 may close our generation before this scoped CAS.
    # Never retry against their new generation or treat it as our failed reap.
    if not result.ok:
        done = observed()
        if done is not None and done.ok:
            return done
    return result


def stop_elected_service(service):
    """Fence the lease before waiting for a blocked dependency/authority tick.

    The tick may hold the service lock, so fence its exact lease first. Public
    authority becomes unavailable through _stop; pointer changes use _lock.
    Retain the original handles when either the tick or floor still needs reap.
    """
    service._stop.set()
    wake=getattr(service,'_wake',None)
    if wake is not None:wake.set()
    store = getattr(service.election, "store", None)
    cancel = getattr(store, "cancel_requests", None)
    errors = []
    def clean(fn):
        try:
            return fn()
        except Exception as exc:
            errors.append(exc)
    if cancel is not None and service._thread is not None and service._thread.ident is not None:
        clean(lambda: cancel(service._thread.ident))
    lead = service.lead
    if lead is not None:
        clean(lambda: revoke_lead(service.election, lead))
    deadline = time.monotonic() + service.ro.get("limits", {}).get("rpc_query_deadline_ms", 5000) / 1000
    clean(lambda: join_worker(service._thread, deadline=deadline))
    if service._thread is not None and service._thread.is_alive():
        raise errors[0] if errors else DynError(D.RETRY_UNAVAILABLE, "service tick still stopping")
    # A late acquire fences itself before returning. Retire a known completed
    # generation through the existing T56 implementation; never invent a row.
    if not service._lock.acquire(timeout=max(0, deadline - time.monotonic())):
        raise DynError(D.RETRY_UNAVAILABLE, "service authority still stopping")
    try:
        service.authority = None
        service.state = "FROZEN"
        if hasattr(service, "_suspended_authority"):
            service._suspended_authority = None
        lead = service.lead
        if lead is not None:
            try:
                # Revocation may have removed the leader before T56.R. T56.X
                # then terminalizes the original open floor through real CAS.
                out = finish_election_retirement(service.election, lead)
                if not out.ok:
                    raise DynError(out.status, out.detail)
                service.lead = None
            except Exception as exc:
                errors.append(exc)
            finally:
                clean(lambda: lead.keeper.stop(revoke=True))
    finally:
        service._lock.release()
    if errors:
        raise errors[0]


class ElectedAuthority:
    """Stop hides a captured authority immediately; writes stay under _lock."""
    @property
    def authority(self):
        stop = getattr(self, "_stop", None)
        return None if stop is not None and stop.is_set() else getattr(self, "_authority", None)

    @authority.setter
    def authority(self, value):
        self._authority = value

    @property
    def state(self):
        stop = getattr(self, "_stop", None)
        return "FROZEN" if stop is not None and stop.is_set() else self._state

    @state.setter
    def state(self, value):
        self._state = value


def require_static_authority(
    *, env=None, run_object=None, run_dir=None, dyn_enable=False
):
    """Disable legacy clocks before files, SSH, client construction or mutation.

    Run-object presence closes the gate even if its bytes cannot be verified.
    Client mounts are defence in depth; relay/store mounts are the authoritative
    refusal for clients launched outside the run directory without dynamic env.
    [DECISION] An explicit empty object is presence, not permission to reopen.
    """
    dynamic = dyn_enable or run_object is not None
    try:
        cwd = Path.cwd()
    except OSError as exc:
        raise DynError(D.REFUSED_STATE, "cannot inspect legacy run context") from exc
    roots = [cwd, *cwd.parents]
    if run_dir is not None:
        roots.append(Path(run_dir))
    for values in (os.environ, env or {}):
        if str(values.get("MESH_DYN_ENABLE", "")).lower() in (
            "1",
            "true",
            "yes",
            "on",
        ) or values.get("MESH_DYN_RUN_DIR"):
            dynamic = True
    if not dynamic:
        for root in roots:
            try:
                (root / "run-object.cbor").lstat()
            except FileNotFoundError:
                continue
            except OSError:
                pass  # inability to inspect a run object cannot reopen authority
            dynamic = True
            break
    if dynamic:
        raise DynError(
            D.REFUSED_STATE, "legacy ownership/finality authority disabled in dynfleet"
        )


def require_static_store(store):
    """AT-21 direct SQLite boundary, including a run object beside the DB."""
    path = getattr(store, "path", None)
    require_static_authority(
        dyn_enable=getattr(store, "dyn_enable", False),
        run_object=getattr(store, "dyn_run_object", None),
        run_dir=Path(path).parent if path else None,
    )


def require_static_rpc(servicer, context=None):
    """AT-21 legacy RPC boundary. Dynamic instance state outranks unset env."""
    try:
        require_static_authority(
            dyn_enable=getattr(servicer, "dyn_enable", False)
            or getattr(servicer, "dyn_dispatcher", None) is not None,
            run_object=getattr(servicer, "dyn_run_object", None),
        )
        if getattr(servicer, "store", None) is not None:
            require_static_store(servicer.store)
    except DynError as exc:
        if context is not None:
            import grpc

            context.set_trailing_metadata((("dyn-status", str(int(exc.status))),))
            context.abort(grpc.StatusCode.FAILED_PRECONDITION, exc.status.name)
        raise


class ElectedService(ElectedAuthority):
    """A T-55/T-56 election; every effect independently pins E(service).

    A9 N-08 owns the supplied Election's lease. N-29/N-30 own retry pacing;
    N-31 bounds shutdown IO. An ambiguous acquire retains its original nonce.
    The relay supplies certified candidate guards to A's Election constructor.
    """

    def __init__(self, election, run_object, authority_factory, *, candidate_check=None,idle_replays=False,idle_poll_s=.5):
        if election.service == "supervisor":
            raise ValueError("J supervisor is read-only; R0 owns its election")
        if not 0 < election.ttl_s <= 30:
            raise ValueError("A9 N-08 service lease must be <=30s")
        self.election, self.ro = election, run_object
        self.authority_factory = authority_factory
        self.candidate_check = candidate_check
        if type(idle_replays) is not bool:
            raise ValueError('idle_replays must be boolean')
        self.idle_replays = idle_replays
        if type(idle_poll_s) not in (int,float) or not .5 <= idle_poll_s <= 2:
            raise ValueError('idle poll must be between .5 and 2 seconds')
        self.idle_poll_s = idle_poll_s
        self.lead = self.authority = None
        self._suspended_authority = None
        self.state = "FROZEN"
        self.last_outcome = None
        self._nonce = os.urandom(16).hex()
        self._acquisition_pending = False
        self._idle_reconcile = False
        self._stop = threading.Event()
        self._wake = threading.Event()
        self._lock = threading.RLock()
        self._thread = None
        self._backoff = self.ro["limits"]["cas_retry_min_ms"]

    def tick(self):
        with self._lock:
            self._idle_reconcile = False
            try:
                if self._stop.is_set():
                    self.authority = None
                    return T.Outcome(D.RETRY_NOT_LEADER)
                if self.lead is None and not self._acquisition_pending:
                    # An occupied election permits only a read-only deferral.
                    # Standby workers must not queue full eligibility cuts
                    # ahead of live participant reads for a campaign that
                    # cannot start. A vacancy still runs EVERY candidate,
                    # policy, lease and T55 absence/CAS check below. An
                    # ambiguous acquisition must resolve its SAME nonce even
                    # when that acquisition wrote the visible leader row.
                    record, _ = self.election.current()
                    if record is not None:
                        self.authority = self._suspended_authority = None
                        self.state = "FROZEN"
                        self.last_outcome = T.Outcome(D.RETRY_NOT_LEADER)
                        return self.last_outcome
                if self.candidate_check is not None:
                    try:
                        self.candidate_check()
                    except Exception:
                        self.authority = self._suspended_authority = None
                        lead = self.lead
                        if lead is not None:
                            try:
                                revoke_lead(self.election, lead)
                                out = finish_election_retirement(self.election, lead)
                                if not out.ok:
                                    raise DynError(out.status, out.detail)
                            finally:
                                lead.keeper.stop(revoke=True)
                            self.lead = None
                        raise
                if self.lead is not None:
                    _, current = self.election.current()  # A7: never a watch hint
                    if self.lead.lost or current != self.lead.guard:
                        revoke_lead(self.election, self.lead)
                        out = finish_election_retirement(self.election, self.lead)
                        if not out.ok:
                            raise DynError(out.status, out.detail)
                        self.lead = self.authority = None
                        self._suspended_authority = None
                        self.state = "FROZEN"
                if self.lead is None:
                    self.election.expire()
                    self._acquisition_pending = True
                    out, lead = self.election.acquire(nonce=self._nonce)
                    self._acquisition_pending = out.status in (D.UNKNOWN_COMMIT, D.RETRY_UNAVAILABLE)
                    self.last_outcome = out
                    if lead is None:
                        if out.status not in (D.UNKNOWN_COMMIT, D.RETRY_UNAVAILABLE):
                            self._nonce = os.urandom(16).hex()
                        return out
                    self.lead = lead
                    self._nonce = os.urandom(16).hex()
                if self._stop.is_set():
                    self.lead.keeper.stop(revoke=True)
                    self.authority = self._suspended_authority = None
                    return T.Outcome(D.RETRY_NOT_LEADER)
                if self.authority is None:
                    self.authority = (
                        self._suspended_authority
                        or self.authority_factory(self.lead.guard)
                    )
                    self._suspended_authority = None
                self.state = "LEADER"
                results = self.authority.reconcile()
                if self.idle_replays:results=list(results)
                self._idle_reconcile = not results or (self.idle_replays
                    and all(x.status == D.IDEMPOTENT_REPLAY for x in results))
                if self._stop.is_set():
                    self.authority = self._suspended_authority = None
                    self.state = "FROZEN"
                    return T.Outcome(D.RETRY_NOT_LEADER)
                self.last_outcome = next(
                    (x for x in results if not x.ok), T.Outcome(D.OK)
                )
                return self.last_outcome
            except Exception as exc:
                if not isinstance(
                    exc,
                    (StoreUnavailable, StoreError, AmbiguousCommit, DynError, T.Refuse),
                ):
                    log.exception("J service dependency failed; freezing authority")
                self._suspended_authority = None if self._stop.is_set() else self.authority or self._suspended_authority
                self.authority = None
                self.state = "FROZEN"
                self.last_outcome = T.Outcome(
                    getattr(exc, "status", D.RETRY_UNAVAILABLE), detail=str(exc)
                )
                return self.last_outcome

    def start(self):
        if self._stop.is_set():
            raise RuntimeError("stopped service cannot be restarted")
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(
            target=self._run, name=f"j-{self.election.service}", daemon=True
        )
        self._thread.start()

    def _run(self):
        from contextlib import nullcontext
        cancellation = getattr(self.election.store, "request_cancellation", lambda _: nullcontext())
        with cancellation(self._stop):
            self._run_until_stopped()

    def request_reconcile(self):
        """Coalesce an input-change hint; the next tick repeats ALL authority."""
        self._wake.set()

    def _wait_for_reconcile(self,delay):
        self._wake.wait(delay)

    def _run_until_stopped(self):
        from .startup import await_contender
        if not await_contender(self.election,self._stop):return
        limits = self.ro["limits"]
        last_refusal = None
        while not self._stop.is_set():
            # Clear BEFORE reading inputs so a real receipt committed during
            # this tick cannot be lost before the original poll/backoff wait.
            self._wake.clear()
            out = self.tick()
            refusal = None if out.ok else (out.status, out.detail[:512])
            if refusal is not None and refusal != last_refusal:
                log.warning('J service %s refused: %s %s', self.election.service,
                    out.status.name, out.detail[:512])
            last_refusal = refusal
            unavailable = out.status in (D.RETRY_UNAVAILABLE, D.UNKNOWN_COMMIT)
            lo = limits["store_retry_min_ms" if unavailable else "cas_retry_min_ms"]
            hi = limits["store_retry_max_ms" if unavailable else "cas_retry_max_ms"]
            self._backoff = lo if out.ok else min(hi, max(lo, self._backoff * 2))
            delay=random.uniform(0, self._backoff) / 1000
            if out.ok and self._idle_reconcile:
                # Empty work, or opt-in conclusive completed replays, made
                # no effect or unresolved retry attempt. The original full
                # candidate/guard/reconcile/receipt checks just ran; a replay
                # outcome supplies scheduling information, never authority.
                # Match the core workers' bounded idle poll rather than
                # flooding full current eligibility cuts at CAS retry speed.
                # Next tick and EVERY actual effect retain all live checks;
                # no permission result survives this cancellable wait.
                delay=max(delay,self.idle_poll_s)
            self._wait_for_reconcile(delay)

    def stop(self):
        stop_elected_service(self)
