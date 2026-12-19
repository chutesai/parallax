"""R0 Join scheduling around A2's unchanged transaction implementation."""

import os
import threading
import time

from mesh.control import members as M
from mesh.control import txn as T
from mesh.control.client import Compacted, StoreError, StoreUnavailable
from mesh.wire import ids
from .trace import TracedLock, traced
from mesh.wire.status import DynError
from mesh.wire.status import DynStatus as D


def default_join_prep_slots(run_object=None, *, env=None) -> int:
    """Return join preparation concurrency: base 589306942 value (4) unless sealed in
    ``run_object["relay_tier_policy"]`` (never overridden by process environment)."""
    from mesh.runtime.backbone.admission_control import classed_admission_enabled
    _ = env
    if isinstance(run_object, dict):
        pol = run_object.get("relay_tier_policy")
        if isinstance(pol, dict) and isinstance(pol.get("join_prep_slots"), int) and pol["join_prep_slots"] >= 1:
            return int(pol["join_prep_slots"])
    if classed_admission_enabled(run_object):
        return 16
    return 4


def _join_prep_slots() -> int:
    raw = os.environ.get("MESH_SCALE_RELAY_SLOTS", "").strip().lower()
    if raw in {"0", "false", "no", "off"}:
        return 4
    if raw in {"1", "true", "yes", "on"}:
        try:
            n = int(os.environ.get("MESH_DYN_JOIN_PREP_SLOTS", "16"))
        except ValueError:
            n = 16
        return max(4, min(64, n))
    return 4


class RelayMembers(M.Members):
    """Prepare initial session leases outside composer serialization.

    A2 still owns every admission decision, receipt and transaction. A preliminary
    participant read schedules preparation only; A2 repeats all authoritative reads.
    An unused lease is revoked, while consumed leases keep A2's ordinary definite
    refusal / ambiguous-commit handling.
    """

    def __init__(self, *args, trace=None, join_prep_slots: int | None = None, **kwargs):
        self.trace = trace
        super().__init__(*args, **kwargs)
        # [DECISION] Four preparation slots bound speculative leases and I/O at base defaults.
        prep_slots = _join_prep_slots() if join_prep_slots is None else max(1, int(join_prep_slots))
        self._admission_slots = threading.BoundedSemaphore(prep_slots)
        self._prepared_session = threading.local()
        if trace is not None and trace.fd is not None:
            self._admission_slots = TracedLock(self._admission_slots, trace, "admission.wait")
            self._composer_lock = TracedLock(self._composer_lock, trace, "composer.wait")

    @traced("members.join")
    def join(self, admission, *, reply_signer, head_cid, deadline=None):
        remaining = None if deadline is None else max(0, deadline - time.monotonic())
        if not self._admission_slots.acquire(timeout=remaining):
            return T.Outcome(D.REFUSED_DEADLINE)
        state = self._prepared_session
        state.lease = None
        state.deadline = deadline
        try:
            self._check_join_deadline()
            pid = ids.participant_id(admission.request["node_pubkey"])
            participant = self.participant(pid)
            if participant is None:
                state.lease = super()._grant_session()
            self._check_join_deadline()
            if participant is not None:
                # [DECISION] Four restart/replay callers may overlap their
                # quorum reads. T-02 retains its composer/next CAS and A2's
                # unchanged contention retries; no local allocation is guessed.
                return self._join(
                    admission, reply_signer=reply_signer, head_cid=head_cid
                )
            return super().join(admission, reply_signer=reply_signer, head_cid=head_cid)
        except (StoreUnavailable, StoreError, Compacted) as exc:
            return T.Outcome(D.RETRY_UNAVAILABLE, detail=str(exc))
        except DynError as exc:
            return T.Outcome(exc.status, detail=str(exc))
        except T.Refuse as exc:
            return T.Outcome(exc.status, detail=exc.detail)
        finally:
            try:
                if state.lease is not None:
                    self.store.lease_revoke(state.lease[0])
            finally:
                state.lease = None
                state.deadline = None
                self._admission_slots.release()

    def _check_join_deadline(self):
        deadline = getattr(self._prepared_session, "deadline", None)
        if deadline is not None and time.monotonic() >= deadline:
            raise DynError(D.REFUSED_DEADLINE)

    @traced("members.execute")
    def _join(self, admission, *, reply_signer, head_cid):
        # A2 calls this after acquiring the composer lock. A request that
        # expired while queued must leave no admission or supersession effect.
        self._check_join_deadline()

        def sign(allocation):
            self._check_join_deadline()
            return reply_signer(allocation)

        return super()._join(admission, reply_signer=sign, head_cid=head_cid)

    def begin_supersession(self, admission, *, head_cid):
        # The independent Join/receipt preflight runs in parallel. Serialize
        # only the counter-changing T-02 so local siblings do not spend A2's
        # unchanged 100ms contention backoff racing composer/next.
        with self._composer_lock:
            self._check_join_deadline()
            return super().begin_supersession(admission, head_cid=head_cid)

    def _grant_session(self):
        self._check_join_deadline()
        state = self._prepared_session
        if getattr(state, "lease", None) is None:
            return super()._grant_session()
        lease, state.lease = state.lease, None
        # An expired prepared lease is rejected by etcd when A2 attaches the
        # session. No positive TTL, credential or compare is synthesized here.
        return lease
