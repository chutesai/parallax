"""Trainer grant client. Durable identities survive retries and process restart."""
from __future__ import annotations

import os
from pathlib import Path
import logging
import tempfile
import threading
import time
from dataclasses import dataclass
from concurrent.futures import ThreadPoolExecutor

from mesh.control import txn as T
from mesh.wire import cbor, ids, envelope
from mesh.wire.status import SUCCESS, DynError, DynStatus as D, RefusalReason, parse_refusal_reason, parse_status
from .clock import ClockReader
from .tiles import require

_RESIGN_MAX = 4  # [DECISION] C-RC2-25: at most four fresh envelopes per call/identity.


@dataclass
class Reply:
    status: D
    body: dict
    refusal_reason: RefusalReason = RefusalReason.UNSPECIFIED
    retry_after_ms: int = 0  # the relay's hint on a refusal (StatusReply field 2); 0 when it gave none

    @property
    def ok(self):
        return self.status in (D.OK, D.IDEMPOTENT_REPLAY)


def _refused(reply):
    """The error for a refused Issue. It carries the relay's ``retry_after_ms`` (0 when the relay
    gave none) so the caller's retry rule can obey it; nothing else reads the attribute."""
    exc = DynError(reply.status, origin='remote', refusal_reason=reply.refusal_reason)
    hint = getattr(reply, 'retry_after_ms', 0)
    exc.retry_after_ms = hint if type(hint) is int and 0 <= hint <= 0xffffffff else 0
    return exc


class GrantPreparationExpired(DynError):
    """The signing allocation ended before invoking the grant stub."""


class GrpcGrantTransport:
    """sign(method, canonical_body) is the package-B RpcSigner.sign seam."""
    def __init__(self, channel, sign, *, timeout_s=5, protocol_version=1, learner_proof_provider=None):
        import grpc
        from mesh.runtime.backbone import dyn_pb2 as pb, dyn_pb2_grpc
        self._grpc, self._pb = grpc, pb
        self.stub = dyn_pb2_grpc.DynGrantStub(channel)
        self.sign, self.timeout, self.version = sign, timeout_s, protocol_version
        self.learner_proof_provider = learner_proof_provider
        self._pending = {}
        self._lock = threading.Lock()

    def __call__(self, method, body, *, prepare_budget=None):
        logical_body = body
        logical_raw = cbor.encode(logical_body)
        key = method, logical_raw
        has_proof_provider = (
            (method in ('Issue', 'Complete')
             or (method == 'Abandon' and isinstance(body, dict) and body.get('kind') == 'corrupt_block'))
            and callable(self.learner_proof_provider)
            and isinstance(body, dict)
            and 'learner_proof' not in body
        )
        if has_proof_provider:
            proof = self.learner_proof_provider()
            if proof is not None:
                body = dict(body, learner_proof=bytes(proof))
        raw = cbor.encode(body)
        refresh_proof = (
            method in ('Issue', 'Complete')
            and callable(self.learner_proof_provider)
            and os.environ.get('MESH_GRANT_REFRESH_LEARNER_PROOF', '1').strip().lower() not in ('0', 'false', 'no', 'off')
        )
        try:
            with self._lock if prepare_budget is None else prepare_budget.locked(self._lock):
                cached = self._pending.get(key)
                if cached is None or (callable(self.learner_proof_provider) and bytes(cached.body) != raw):
                    options = {} if prepare_budget is None else {'budget': prepare_budget}
                    if cached is not None:
                        signer = getattr(self.sign, '__self__', None)
                        if signer is not None and hasattr(signer, 'forget_reply'):
                            try:
                                old_seq = envelope.open_envelope(cached.signed_rpc_auth)['_body']['sequence']
                                signer.forget_reply(method, old_seq, **options)
                            except Exception:
                                pass
                    auth = self.sign(method, raw, **options)
                    cached = self._pb.Rpc(signed_rpc_auth=auth, protocol_version=self.version, body=raw)
                    self._pending[key] = cached
                req = cached
        except DynError as exc:
            if prepare_budget is not None and exc.status == D.REFUSED_DEADLINE:
                raise GrantPreparationExpired(exc.status, 'grant signing allocation expired') from exc
            raise
        try:
            result = getattr(self.stub, method)(req, timeout=self.timeout)
        except self._grpc.RpcError as exc:
            # A sent request may have committed. Caller keeps its logical q.
            raise DynError(D.UNKNOWN_COMMIT, str(exc.code())) from None
        status = parse_status(result.status)
        # B6.5 reserves bodies for success and idempotent replay. A
        # contradictory frame cannot settle the original mutation identity.
        require(status in SUCCESS or not result.body, D.UNKNOWN_COMMIT,
                'grant refusal carried a reply body')
        # Definite non-commit refusal under two-tier learner proofs: evict the
        # cached request so retries re-sign with a fresh learner_proof instead of
        # re-sending an expired session proof forever.
        if has_proof_provider and status not in SUCCESS and status != D.UNKNOWN_COMMIT:
            self.acknowledge(method, logical_body)
        reason = (
            RefusalReason.UNSPECIFIED
            if status in SUCCESS
            else parse_refusal_reason(int(getattr(result, 'refusal_reason', 0)))
        )
        hint = getattr(result, 'retry_after_ms', 0)
        return Reply(status, cbor.decode(result.body) if result.body else {}, refusal_reason=reason,
                     retry_after_ms=hint if type(hint) is int and 0 <= hint <= 0xffffffff and status not in SUCCESS else 0)

    def acknowledge(self, method, body, *, budget=None):
        """Release package-B retry bytes AFTER the client checkpoint is durable."""
        key = method, cbor.encode(body)
        signer = getattr(self.sign, '__self__', None)
        def forget(request, **options):
            if request is not None and signer is not None and hasattr(signer, 'forget_reply'):
                sequence = envelope.open_envelope(request.signed_rpc_auth)['_body']['sequence']
                signer.forget_reply(method, sequence, **options)

        if budget is None:
            with self._lock:
                request = self._pending.pop(key, None)
            forget(request)
            return
        # A timed supervisor ACK takes the same transport-then-signer lock
        # order as signing. Preserve both retry caches if either lock is busy.
        with budget.locked(self._lock):
            forget(self._pending.get(key), budget=budget)
            self._pending.pop(key, None)

    def complete_many(self, reports):
        # Concurrent single-part B3.9.5 RPCs allow the relay to batch disjoint
        # identities without inventing a second completion wire format.
        if not reports:
            return []
        with ThreadPoolExecutor(max_workers=len(reports), thread_name_prefix='grant-report') as executor:
            return list(executor.map(lambda body: self('Complete', body), reports))


def issue_reply_carries_range(run_object) -> bool:
    """Whether a relay of this run puts the issued range into its Issue reply (key ``range``).

    The relay's rule (dyn_handlers/g.py): with the learner tier, or with open admission's light
    heads (the range row is then in no signed head a learner could read it from). The learner's
    side must accept exactly what the relay sends: a reply with the key where it is not expected,
    or without it where it is, is refused as before.
    """
    from mesh.control import learner_tier as _LT, open_admission as _OA
    return bool(_LT.is_enabled(run_object) or _OA.light_heads_enabled(run_object))


class TrainerDataClient:
    # The value of a run that does not seal outage.refused_completion_abandon_s (never give a refused
    # completion up, as the base commit). The constructor always sets it from the sealed run object;
    # this stands only for a client that was built without its constructor.
    _abandon_refused_s = None
    # Likewise outage.no_progress_exit_s, and the time since which the read-back of an unknown grant
    # request has been refused (_unknown_issue_read_back_refused).
    _no_progress_exit_s = None
    _unknown_issue_refused_since = None

    def __init__(self, participant_id, incarnation, run_object, manifest, transport,
                 *, lookup_range, state_path, completion_source=None, learner_proof_provider=None):
        self._lock = threading.RLock()
        self.pid, self.inc, self.ro, self.manifest = participant_id, incarnation, run_object, manifest
        self.transport, self.lookup_range = transport, lookup_range
        self.completion_source = completion_source
        self.learner_proof_provider = learner_proof_provider
        if learner_proof_provider is not None and hasattr(transport, 'learner_proof_provider') and transport.learner_proof_provider is None:
            transport.learner_proof_provider = learner_proof_provider
        self.path = Path(state_path)
        self.clock = ClockReader(None)
        # update_guards hook: completed grants become citable by trunk offers (None unless sealed).
        from mesh.guards.grant_citation import ledger_for as _citation_ledger_for
        self._grant_citations = _citation_ledger_for(run_object, participant_id, incarnation)
        self.state = dict(v=1, participant_id=self.pid, incarnation=self.inc,
                          binding={k: manifest.body[k] for k in ('run_genesis_id', 'run_id', 'lineage_id')},
                          next_sequence=0, pending_issue=None, ranges={}, completed=[], pending=[], fence_id=None,
                          clock=None, started=[], completed_total=0)
        if 'native_input_completion' in run_object:
            from mesh.control.native_input_policy import validate
            validate(run_object)
        self._cpu_issue_delivery='cpu_execution' in run_object or 'native_input_completion' in run_object
        self._issue_resolver=getattr(transport,'resolve_issue',None) if self._cpu_issue_delivery else None
        self._complete_resolver=getattr(transport,'resolve_complete',None) if self._cpu_issue_delivery else None
        self._delivery_retry = None
        if callable(self._issue_resolver):self.state['pending_issue_unknown']=False
        if callable(self._complete_resolver):self.state['pending_complete_unknown']=[]
        if self._cpu_issue_delivery:self.state['pending_issue_reply']=None
        # Sealed legacy_trunk_home.outage.refused_completion_abandon_s (None: never, as the base commit).
        from mesh.control import trunk_outage as _trunk_outage
        self._abandon_refused_s = _trunk_outage.sealed_int(run_object, 'refused_completion_abandon_s')
        self._no_progress_exit_s = _trunk_outage.sealed_int(run_object, 'no_progress_exit_s')
        self._refused_since = {}
        self._monotonic = time.monotonic
        if self.path.exists():
            held = cbor.decode(self.path.read_bytes())
            require(all(held[k] == self.state[k] for k in ('v', 'participant_id', 'incarnation', 'binding')), D.WRONG_INCARNATION)
            self.state.update(held)
            if callable(self._issue_resolver):
                if 'pending_issue_unknown' not in held:
                    self.state['pending_issue_unknown']=(held.get('pending_issue') is not None
                        and held.get('pending_issue_reply') is None)
                require(type(self.state['pending_issue_unknown']) is bool,D.REFUSED_BINDING)
            if callable(self._complete_resolver):
                pending=[[r['range_id'],r['part']] for r in self.state['pending']]
                if 'pending_complete_unknown' not in held:self.state['pending_complete_unknown']=pending
                unknown=self.state['pending_complete_unknown']
                require(type(unknown) is list and all(type(k) is list and k in pending for k in unknown)
                    and len({tuple(k) for k in unknown})==len(unknown),D.REFUSED_BINDING)
            # Older checkpoints saved successful parts before retiring their
            # ranges. Restore the outstanding set before checking Issue lead.
            self._retire_completed_ranges()
            if callable(self._issue_resolver) and self.state['pending_issue'] is None:
                # The range checkpoint precedes Acknowledge and returning the
                # grant to the stream. Older checkpoints have the same ordering.
                seq = self.state['next_sequence'] - 1
                self._delivery_retry = next((r for r in self.state['ranges'].values()
                                             if r['request_seq'] == seq and self._unstarted_range(r['range_id'])), None)
            if held.get('clock'):
                self.clock.offer(held['clock'])

    def _unstarted_range(self, rid):
        return (rid in self.state['ranges']
                and not any(k[0] == rid for k in self.state['started'])
                and not any(k[0] == rid for k in self.state['completed'])
                and not any(r['range_id'] == rid for r in self.state['pending']))

    def _save(self):
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile('wb', dir=self.path.parent, delete=False) as f:
                f.write(cbor.encode({k: v for k, v in self.state.items() if v is not None}))
                f.flush()
                os.fsync(f.fileno())
            os.replace(f.name, self.path)
            fd = os.open(self.path.parent, os.O_RDONLY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)

    def _dispatch_ticket(self, method, body, *, prepare=False):
        make = getattr(self.transport, 'prepare_dispatch', None)
        if not callable(make):
            return None
        tickets = self.state.setdefault('cpu_dispatch', {})
        key = ids.sha256(cbor.encode([method, body])).hex()
        if prepare and key not in tickets:
            tickets[key] = make(method, body)
        ticket = tickets.get(key)
        if ticket is not None:
            require(type(ticket) is dict and ticket.get('method') == method
                    and ticket.get('raw') == cbor.encode(body), D.PAYLOAD_FORK)
        return ticket

    def _forget_dispatch(self, method, body):
        tickets = self.state.get('cpu_dispatch')
        if tickets:
            tickets.pop(ids.sha256(cbor.encode([method, body])).hex(), None)

    def issue(self):
        with self._lock:
            return self._issue_locked()

    def _issue_locked(self):
        require(self.state['fence_id'] is None, D.REFUSED_AUTH, 'trainer fenced')
        if callable(self._complete_resolver) and self.state['pending']:
            # Reserve only the logical next sequence, never an Issue send.
            # An original unresolved completion cannot authorize more CPU
            # work or acquire a new mutation envelope/budget on the next pull.
            if self.state['pending_issue'] is None and self._delivery_retry is None:
                self.state['pending_issue']=self.state['next_sequence']
                self._save()
            reports=list(self.state['pending'])
            replies=self.flush()
            if self._abandon_refused_s is not None:
                self._abandon_refused(reports, replies)
            if self.state['pending']:
                from mesh.wire.stability_switches import transient_refusal_retry_enabled
                transient=(
                    (
                        D.UNKNOWN_COMMIT, D.PENDING, D.RETRY_UNAVAILABLE, D.RETRY_NOT_LEADER,
                        D.HEAD_STALE, D.HEAD_BELOW_FLOOR, D.REFUSED_PREDECESSOR,
                        D.RELAY_BUSY, D.RATE_LIMITED,
                    )
                    if transient_refusal_retry_enabled()
                    else (
                        D.UNKNOWN_COMMIT, D.PENDING, D.RETRY_UNAVAILABLE,
                        D.HEAD_STALE, D.HEAD_BELOW_FLOOR,
                    )
                )
                fatal_reply=next((r for r in replies if not r.ok and r.status not in transient),None)
                if fatal_reply is not None:
                    raise DynError(
                        fatal_reply.status,
                        f'original CPU completion remains unresolved (status={fatal_reply.status.name})',
                        origin='remote',
                        refusal_reason=fatal_reply.refusal_reason,
                    )
                real_reply=next((r for r in replies if not r.ok), None)
                real_status=real_reply.status if real_reply is not None else D.RETRY_UNAVAILABLE
                raise DynError(
                    real_status,
                    f'original CPU completion remains unresolved (status={real_status.name})',
                    origin='remote',
                    refusal_reason=real_reply.refusal_reason if real_reply is not None else RefusalReason.UNSPECIFIED,
                )
        elif self._abandon_refused_s is not None and self.state['pending']:
            # A client without the resolver does not stop here on a refused completion, but it would
            # hold the dead range for good (and ask in vain once every range it may hold is dead).
            reports=list(self.state['pending'])
            try:
                replies=self.flush()
            except DynError:
                replies=None  # no definite answer for every report: nothing is given up on this call
            if replies is not None:
                self._abandon_refused(reports, replies)
        if self._delivery_retry is not None:
            grant = self._delivery_retry
            rid = grant['range_id']
            if self._unstarted_range(rid):
                request = dict(participant_id=self.pid, incarnation=self.inc, request_seq=grant['request_seq'])
                # A lost ACK reply may have removed the supervisor's delivery
                # hint. Reopen it only from the accepted original Issue receipt.
                result = self._issue_resolver(request)
                require(result.ok, result.status)
                inline_retry = (
                    result.body.get('range')
                    if (issue_reply_carries_range(self.ro) and isinstance(result.body, dict)
                        and isinstance(result.body.get('range'), dict))
                    else None
                )
                resolved_retry = inline_retry if inline_retry is not None else self.lookup_range(rid)
                require(result.body.get('range_id') == rid and resolved_retry == grant, D.REFUSED_RECEIPT)
                self._acknowledge('Issue', request)
                self._delivery_retry = None
                return grant
            self._delivery_retry = None
        require(len(self.state['ranges']) < self.ro['max_outstanding_ranges'], D.REFUSED_LEAD)
        if self.state['pending_issue'] is None:
            self.state['pending_issue'] = self.state['next_sequence']
            self._save()
        seq = self.state['pending_issue']
        request = dict(participant_id=self.pid, incarnation=self.inc, request_seq=seq)
        saved=self.state.get('pending_issue_reply') if self._cpu_issue_delivery else None
        if saved is not None:
            result=Reply(D.OK,saved)
        elif callable(self._issue_resolver):
            recovering = self.state['pending_issue_unknown']
            ticket = self._dispatch_ticket('Issue', request, prepare=not recovering)
            if ticket is not None:
                for attempt in range(_RESIGN_MAX+1):
                    if not recovering:
                        self.state['pending_issue_unknown'] = True
                        self._save()
                    try:
                        result = self.transport.dispatch(ticket, recovering=recovering)
                    except DynError as exc:
                        if recovering:
                            self._unknown_issue_read_back_refused(seq, request, exc)
                        raise
                    if result.status != D.REPLAY or attempt == _RESIGN_MAX:
                        break
                    # Only a definite G rejection releases the old envelope.
                    self._acknowledge('Issue', request)
                    self._forget_dispatch('Issue', request)
                    ticket = self._dispatch_ticket('Issue', request, prepare=True)
                    recovering = False
            elif recovering:
                # A possibly sent Issue cannot acquire a new envelope or
                # deadline. Only its genuine accepted original receipt can
                # resolve this durable identity, including after restart.
                try:
                    result=self._issue_resolver(request)
                except DynError as exc:
                    self._unknown_issue_read_back_refused(seq, request, exc)
                    raise
            else:
                self.state['pending_issue_unknown']=True
                self._save()  # Conservative across a crash before/after send.
                result=self._request('Issue',request)
        else:
            result=self._request('Issue',request)
        if result.ok or result.status not in (D.UNKNOWN_COMMIT, D.PENDING, D.RETRY_UNAVAILABLE):
            # Only an ANSWER ends the time a refused read-back has lasted. A reply that says the outcome is
            # still unknown (or that the service cannot say now) between two refusals used to restart the
            # clock, so a request whose read-back is refused for good was never given up (review F4.1).
            self._unknown_issue_refused_since = None
        if not result.ok:
            if result.status not in (D.UNKNOWN_COMMIT, D.PENDING):
                if callable(self._issue_resolver):
                    self.state['pending_issue_unknown']=False
                    self._forget_dispatch('Issue', request)
                    self._save()
                self._acknowledge('Issue', request)
                from mesh.control import learner_tier as _LT_replay
                if (result.status == D.REFUSED_REPLAY and _LT_replay.is_enabled(self.ro)
                        and not self._cpu_issue_delivery):
                    # The authority has consumed this request sequence and holds no live grant
                    # for it (its session was reclaimed). Asking again can never succeed: move
                    # to the next sequence so the following Issue is a new request.
                    self.state.update(pending_issue=None, next_sequence=seq + 1)
                    self._save()
            raise _refused(result)
        inline_range = None
        core_body = result.body
        if issue_reply_carries_range(self.ro) and isinstance(result.body, dict) and 'range' in result.body:
            inline_range = result.body['range']
            core_body = {k: v for k, v in result.body.items() if k != 'range'}
        require(set(core_body) == {'v', 'clock_seq', 'served', 'range_id', 'issued_clock', 'aggregate_seq', 'shard'}
                and core_body['v'] == 1 and core_body['shard'] == 0
                and core_body['aggregate_seq'] == core_body['clock_seq']
                and core_body['issued_clock'] == core_body['served'], D.REFUSED_BINDING)
        sample = self.clock.offer(core_body)
        if self._cpu_issue_delivery:
            from .grants import REPLY_BODY
            REPLY_BODY.validate(core_body)
            require(core_body['range_id'] == T.payload_hash(dict(request,**self.state['binding'])).hex()[:32],D.REFUSED_BINDING)
            if saved is None:
                # The successful original reply is only a delivery identity.
                # Checkpoint it before the first read; a later read retry or
                # restart must never send/re-sign/rebudget Issue again.
                self.state.update(pending_issue_reply=result.body,clock=sample)
                if callable(self._issue_resolver):
                    self.state['pending_issue_unknown']=False
                    self._forget_dispatch('Issue', request)
                self._save()
        grant = (
            dict(inline_range)
            if (isinstance(inline_range, dict) and not self._cpu_issue_delivery)
            else self.lookup_range(core_body['range_id'])
        )
        from .grants import RANGE
        RANGE.validate(grant)
        require((grant['participant_id'], grant['incarnation'], grant['request_seq']) == (self.pid, self.inc, seq), D.REFUSED_BINDING)
        require(grant['range_id'] == result.body['range_id'], D.REFUSED_BINDING)
        require(grant['issued_clock'] == result.body['issued_clock'] and grant['clock_seq'] == result.body['clock_seq'], D.REFUSED_RECEIPT)
        parts = self.manifest.parts(grant['visit_interval'])
        require(ids.cid(cbor.encode(parts)) == grant['tile_parts_cid'] and len(parts) == grant['part_count']
                and sum(p['tokens'] for p in parts) == grant['token_count'], D.REFUSED_DIGEST)
        outstanding, young_outstanding = 0, 0
        for held in self.state['ranges'].values():
            tail = sum(p['tokens'] for index, p in enumerate(self.manifest.parts(held['visit_interval']))
                       if [held['range_id'], index] not in self.state['completed'])
            outstanding += tail
            young_outstanding += tail if held['charged_young'] else 0
        young_allowed = not grant['charged_young'] or (
            len(self.state['ranges']) < self.ro['young_outstanding_ranges']
            and young_outstanding + grant['token_count'] <= min(
                self.ro['lead_young_inc_tokens'], self.ro['lead_young_tokens']))
        require(grant['token_count'] <= self.ro['max_range_tokens']
                and grant['part_count'] <= self.ro['max_parts_per_range']
                and outstanding + grant['token_count'] <= self.ro['lead_fleet_tokens']
                and young_allowed, D.REFUSED_LEAD)
        self.state['ranges'][grant['range_id']] = grant
        self.state.update(pending_issue=None, next_sequence=seq+1, clock=sample)
        if self._cpu_issue_delivery:self.state['pending_issue_reply']=None
        self._save()
        if callable(self._issue_resolver):
            self._delivery_retry = grant
        self._acknowledge('Issue', request)
        self._delivery_retry = None
        return grant

    def _unknown_issue_read_back_refused(self, seq, request, exc):
        """The outcome of this grant request is unknown (it was sent; no answer was kept) and the read
        of its original receipt was refused with REFUSED_RECEIPT. That refusal says that the receipt
        which was read could not be accepted; it does not say that the request was not applied. With
        neither outage key sealed nothing changes here (the caller raises the refusal, as the base
        commit). With sealed ``outage.refused_completion_abandon_s`` or ``outage.no_progress_exit_s``
        the request stays unknown and the refusal is raised as UNKNOWN_COMMIT, which the data stream
        asks again. Once it has been refused so for ``refused_completion_abandon_s`` the request
        identity is given up: the next request uses the next sequence. If the request was applied
        after all, its range stays outstanding at the authority, counted against this learner, until
        the authority takes it back for its age; its tokens are scheduled again then."""
        if exc.status != D.REFUSED_RECEIPT or not self.state.get('pending_issue_unknown'):
            return
        if self._abandon_refused_s is None and self._no_progress_exit_s is None:
            return
        now = self._monotonic()
        if self._unknown_issue_refused_since is None or self._unknown_issue_refused_since[0] != seq:
            self._unknown_issue_refused_since = (seq, now)
        refused_for_s = now - self._unknown_issue_refused_since[1]
        if self._abandon_refused_s is None or refused_for_s < self._abandon_refused_s:
            line = (f"CANON_ISSUE_READ_BACK_REFUSED pid={self.pid[:12]} inc={self.inc} request_seq={seq} "
                    f"status={exc.status.name} refused_for_s={refused_for_s:.1f} bound_s={self._abandon_refused_s} "
                    f"detail={str(exc)[:120]!r}: outcome still unknown, asked again")
            print(line, flush=True)
            logging.getLogger(__name__).warning("%s", line)
            raise DynError(D.UNKNOWN_COMMIT, f'receipt read-back of grant request {seq} refused '
                           f'({exc.status.name}); its outcome is still unknown') from exc
        self._unknown_issue_refused_since = None
        self._forget_dispatch('Issue', request)
        self.state.update(pending_issue=None, next_sequence=seq + 1, pending_issue_unknown=False)
        if self._cpu_issue_delivery:
            self.state['pending_issue_reply'] = None
        self.state['abandoned_issue_total'] = int(self.state.get('abandoned_issue_total', 0)) + 1
        self._save()
        try:
            self._acknowledge('Issue', request)
        except DynError:
            pass  # the supervisor may hold no record of it; the next request is a new identity either way
        line = (f"CANON_ISSUE_ABANDONED pid={self.pid[:12]} inc={self.inc} request_seq={seq} "
                f"status={exc.status.name} refused_for_s={refused_for_s:.1f} bound_s={self._abandon_refused_s}")
        print(line, flush=True)
        logging.getLogger(__name__).warning("%s", line)
        raise DynError(D.RETRY_UNAVAILABLE, f'grant request {seq} given up after its receipt read-back was '
                       f'refused for {refused_for_s:.0f} s; the next request is a new one') from exc

    def issue_many(self, count: int = 2) -> list[dict]:
        """Request up to ``count`` consecutive ranges concurrently so relay IssueBatcher coalesces them.

        Falls back to single ``issue()`` when recovering a pending Issue, when ticketed CPU/native
        issue delivery is active, or when ``count <= 1``. Commits any accepted prefix strictly in
        sequence order and never drops an already-issued grant.
        """
        with self._lock:
            return self._issue_many_locked(int(count))

    def _issue_many_locked(self, count: int) -> list[dict]:
        require(self.state['fence_id'] is None, D.REFUSED_AUTH, 'trainer fenced')
        avail = int(self.ro['max_outstanding_ranges']) - len(self.state['ranges'])
        require(avail >= 1, D.REFUSED_LEAD)
        take = max(1, min(int(count), avail))
        if (
            take <= 1
            or self._delivery_retry is not None
            or self.state.get('pending_issue') is not None
            or self._cpu_issue_delivery
            or callable(self._issue_resolver)
        ):
            return [self._issue_locked()]

        base_seq = int(self.state['next_sequence'])
        requests = [
            dict(participant_id=self.pid, incarnation=self.inc, request_seq=base_seq + i)
            for i in range(take)
        ]
        batch_fn = getattr(self.transport, 'issue_many', None)
        if callable(batch_fn):
            replies = batch_fn(requests)
        else:
            replies = [self._request('Issue', req) for req in requests]
        require(len(replies) == len(requests), D.REFUSED_RECEIPT)

        from .grants import RANGE
        accepted: list[dict] = []
        first_err: DynError | None = None
        for req, result in zip(requests, replies):
            seq = req['request_seq']
            if not result.ok:
                if result.status not in (D.UNKNOWN_COMMIT, D.PENDING):
                    self._acknowledge('Issue', req)
                if first_err is None:
                    first_err = _refused(result)
                break
            require(
                set(result.body) == {'v', 'clock_seq', 'served', 'range_id', 'issued_clock', 'aggregate_seq', 'shard'}
                and result.body['v'] == 1 and result.body['shard'] == 0
                and result.body['aggregate_seq'] == result.body['clock_seq']
                and result.body['issued_clock'] == result.body['served'],
                D.REFUSED_BINDING,
            )
            sample = self.clock.offer(result.body)
            grant = self.lookup_range(result.body['range_id'])
            RANGE.validate(grant)
            require((grant['participant_id'], grant['incarnation'], grant['request_seq']) == (self.pid, self.inc, seq), D.REFUSED_BINDING)
            require(grant['range_id'] == result.body['range_id'], D.REFUSED_BINDING)
            require(grant['issued_clock'] == result.body['issued_clock'] and grant['clock_seq'] == result.body['clock_seq'], D.REFUSED_RECEIPT)
            parts = self.manifest.parts(grant['visit_interval'])
            require(
                ids.cid(cbor.encode(parts)) == grant['tile_parts_cid']
                and len(parts) == grant['part_count']
                and sum(p['tokens'] for p in parts) == grant['token_count'],
                D.REFUSED_DIGEST,
            )
            outstanding, young_outstanding = 0, 0
            for held in self.state['ranges'].values():
                tail = sum(p['tokens'] for index, p in enumerate(self.manifest.parts(held['visit_interval']))
                           if [held['range_id'], index] not in self.state['completed'])
                outstanding += tail
                young_outstanding += tail if held['charged_young'] else 0
            young_allowed = not grant['charged_young'] or (
                len(self.state['ranges']) < self.ro['young_outstanding_ranges']
                and young_outstanding + grant['token_count'] <= min(
                    self.ro['lead_young_inc_tokens'], self.ro['lead_young_tokens'])
            )
            require(
                grant['token_count'] <= self.ro['max_range_tokens']
                and grant['part_count'] <= self.ro['max_parts_per_range']
                and outstanding + grant['token_count'] <= self.ro['lead_fleet_tokens']
                and young_allowed,
                D.REFUSED_LEAD,
            )
            self.state['ranges'][grant['range_id']] = grant
            self.state.update(pending_issue=None, next_sequence=seq + 1, clock=sample)
            self._save()
            self._acknowledge('Issue', req)
            accepted.append(grant)

        if not accepted and first_err is not None:
            raise first_err
        return accepted

    @property
    def waiting_for_issue(self):
        with self._lock:
            return (callable(self._issue_resolver) and self.state['fence_id'] is None
                    and (self.state['pending_issue'] is not None or self._delivery_retry is not None))

    def _acknowledge(self, method, body):
        acknowledge = getattr(self.transport, 'acknowledge', None)
        if acknowledge is not None:
            acknowledge(method, body)

    def _request(self, method, body):
        for attempt in range(_RESIGN_MAX+1):
            result = self.transport(method, body)
            if result.status != D.REPLAY:
                return result
            # A completed 16 has no effect; discard only its signed envelope.
            # The durable logical request and its transaction identity stay put.
            self._acknowledge(method, body)
            require(attempt < _RESIGN_MAX, D.REPLAY, 're-sign cap exhausted')

    def parts(self, grant, *, allow_resume_started: bool = False):
        with self._lock:
            require(self.state['ranges'].get(grant['range_id']) == grant, D.REFUSED_STATE, 'range no longer held')
            parts = self.manifest.parts(grant['visit_interval'])
            require(ids.cid(cbor.encode(parts)) == grant['tile_parts_cid'], D.REFUSED_DIGEST)
        is_canon = isinstance(grant['visit_interval'], dict) and grant['visit_interval'].get('kind') == 'canon_range'
        for p, item in enumerate(parts):
            with self._lock:
                require(self.state['fence_id'] is None, D.REFUSED_AUTH, 'trainer fenced')
                key = [grant['range_id'], p]
                if key in self.state['completed'] or any((b['range_id'], b['part']) == tuple(key) for b in self.state['pending']):
                    continue
                if key in self.state['started']:
                    if not allow_resume_started:
                        # Ambiguous local training progress is never retrained unless resuming from
                        # an explicit verified model checkpoint cursor (P0-3).
                        raise DynError(D.REFUSED_STATE, 'part already started; fence incarnation before restart')
                else:
                    self.state['started'].append(key)
                    self._save()
                out_item = dict(item) if is_canon else dict(item, cid=self.manifest.tile(item['tile_index'])['cid'])
                out_tokens = item['tokens']
            yield p, out_item, out_tokens

    def _abandon_refused(self, reports, replies):
        """Sealed ``outage.refused_completion_abandon_s``. ``replies`` are the authority's answers to the
        completions ``reports`` (one flush). REFUSED_STATE on a completion says its range is not
        outstanding for this learner any more (grants.py: the range record is absent or closed: the
        relays took it back when this learner's session lapsed, or for its age); no retry changes
        that. Once a completion has been refused so for the sealed time, its range is given up: every
        completion of it leaves the pending list, the range leaves the held ranges, and parts of it
        trained later are not reported. The authority has already put its blocks back into the
        schedule. A completion that is refused in any other way, or not answered, is kept as before."""
        if len(replies) != len(reports):
            return
        now = self._monotonic()
        refused = set()
        for report, reply in zip(reports, replies):
            key = (report['range_id'], report['part'])
            if reply is None or reply.ok or reply.status != D.REFUSED_STATE or report not in self.state['pending']:
                continue
            refused.add(key)
            since = self._refused_since.setdefault(key, now)
            if now - since >= self._abandon_refused_s:
                self._abandon_range(report['range_id'], refused_for_s=now - since)
        for key in [k for k in self._refused_since if k not in refused]:
            del self._refused_since[key]

    def _abandon_range(self, range_id, *, refused_for_s):
        dropped = [r for r in self.state['pending'] if r['range_id'] == range_id]
        for report in dropped:
            if callable(self._complete_resolver):
                self._forget_dispatch('Complete', report)
                key = [report['range_id'], report['part']]
                if key in self.state['pending_complete_unknown']:
                    self.state['pending_complete_unknown'].remove(key)
            self._refused_since.pop((report['range_id'], report['part']), None)
        self.state['pending'] = [r for r in self.state['pending'] if r['range_id'] != range_id]
        grant = self.state['ranges'].pop(range_id, None)
        self.state['completed'] = [k for k in self.state['completed'] if k[0] != range_id]
        self.state['started'] = [k for k in self.state['started'] if k[0] != range_id]
        abandoned = list(self.state.get('abandoned_ranges') or [])
        if range_id not in abandoned:
            abandoned.append(range_id)
        self.state['abandoned_ranges'] = abandoned[-4096:]
        self.state['abandoned_total'] = int(self.state.get('abandoned_total', 0)) + 1
        self._save()
        line = (f"CANON_COMPLETION_ABANDONED pid={self.pid[:12]} inc={self.inc} range={range_id[:12]} "
                f"completions_dropped={len(dropped)} tokens_dropped={sum(int(r['tokens']) for r in dropped)} "
                f"range_parts={grant['part_count'] if grant else 0} refused_for_s={refused_for_s:.1f} "
                f"status=REFUSED_STATE bound_s={self._abandon_refused_s}")
        print(line, flush=True)
        logging.getLogger(__name__).warning("%s", line)

    def range_abandoned(self, range_id) -> bool:
        """Whether this learner gave the range up (sealed ``outage.refused_completion_abandon_s``)."""
        with self._lock:
            return range_id in (self.state.get('abandoned_ranges') or ())

    def _is_canon_mode(self) -> bool:
        return bool(self.ro.get('data_source') == 'canon_server' or self.ro.get('canon_corpus') is not None)

    def record_completed(self, range_id, part, tokens):
        with self._lock:
            return self._record_completed_locked(range_id, part, tokens)

    def _record_completed_locked(self, range_id, part, tokens):
        require(self.state['fence_id'] is None, D.REFUSED_AUTH, 'trainer fenced')
        if range_id in (self.state.get('abandoned_ranges') or ()):
            return  # given up with its range (_abandon_range): nothing to report
        if self._is_canon_mode():
            # Canon mode: check completed/retired BEFORE ranges so resuming from a checkpoint cursor
            # older than a completed range is an idempotent no-op instead of REFUSED_STATE.
            if [range_id, part] in self.state['completed']:
                return
            if any((r['range_id'], r['part']) == (range_id, part) for r in self.state['pending']):
                return
            retired = self.state.get('retired_ranges') or []
            if range_id in retired:
                return
        grant = self.state['ranges'].get(range_id)
        require(grant is not None, D.REFUSED_STATE)
        parts = self.manifest.parts(grant['visit_interval'])
        require(type(part) is int and 0 <= part < len(parts) and parts[part]['tokens'] == tokens, D.REFUSED_BINDING)
        body = dict(range_id=range_id, part=part, tokens=tokens)
        report = dict(body, payload_hash=T.payload_hash(body))
        if ([range_id, part] not in self.state['completed']
                and not any((r['range_id'], r['part']) == (range_id, part) for r in self.state['pending'])):
            if self.completion_source is not None:
                prepared = self.completion_source(dict(report))
                require(type(prepared) is dict and all(prepared.get(k) == v for k,v in report.items())
                    and set(prepared) == set(report) | {'cpu_work'} and type(prepared['cpu_work']) is bytes,
                    D.REFUSED_BINDING, 'CPU completion producer changed original input obligation')
                report = prepared
            self.state['pending'].append(report)
            self._save()

    def report_corrupt(self, range_id: str, part: int, reason: str = 'digest_mismatch'):
        """Report a verified corrupt canon block to DataAuthority without fencing this node (P1-6)."""
        with self._lock:
            require(self.state['fence_id'] is None, D.REFUSED_AUTH, 'trainer fenced')
            body = dict(kind='corrupt_block', range_id=str(range_id), part=int(part), reason=str(reason)[:128])
            reply = self._request('Abandon', body)
            if reply.status not in (D.OK, D.IDEMPOTENT_REPLAY):
                raise DynError(reply.status, origin='remote', refusal_reason=reply.refusal_reason)
            key = [str(range_id), int(part)]
            if key not in self.state['completed']:
                self.state['completed'].append(key)
            self.state['pending'] = [r for r in self.state['pending'] if (r['range_id'], r['part']) != (str(range_id), int(part))]
            self._retire_completed_ranges()
            self._save()
            return reply

    def _retire_completed_ranges(self):
        with self._lock:
            canon_mode = self._is_canon_mode()
            retired = list(self.state.get('retired_ranges') or []) if canon_mode else None
            for rid, grant in list(self.state['ranges'].items()):
                if all([rid, p] in self.state['completed'] for p in range(grant['part_count'])):
                    if self._grant_citations is not None:  # update_guards hook
                        self._grant_citations.note_completed(rid, grant['token_count'], interval=grant.get('visit_interval'))
                    del self.state['ranges'][rid]
                    self.state['completed'] = [k for k in self.state['completed'] if k[0] != rid]
                    self.state['started'] = [k for k in self.state['started'] if k[0] != rid]
                    if canon_mode and retired is not None and rid not in retired:
                        retired.append(rid)
            if canon_mode and retired is not None:
                if len(retired) > 4096:
                    retired = retired[-4096:]
                if retired:
                    self.state['retired_ranges'] = retired

    def flush(self):
        with self._lock:
            return self._flush_locked()

    def _flush_locked(self):
        require(self.state['fence_id'] is None, D.REFUSED_AUTH, 'trainer fenced')
        # B3.9.5 permits exactly one part per wire RPC. An injected local/relay
        # transport may expose complete_many, preserving per-part identities.
        pending = list(self.state['pending'])
        batch = getattr(self.transport, 'complete_many', None)
        results = []
        for start in range(0, len(pending), self.ro['limits']['tile_completion_batch']):
            group = pending[start:start+self.ro['limits']['tile_completion_batch']]
            retry = list(range(len(group)))
            final = [None] * len(group)
            for attempt in range(_RESIGN_MAX+1):
                reports = [group[i] for i in retry]
                resolving=[False]*len(reports)
                if callable(self._complete_resolver):
                    unknown=self.state['pending_complete_unknown']
                    resolving=[[r['range_id'],r['part']] in unknown for r in reports]
                    send=[i for i,held in enumerate(resolving) if not held]
                    tickets = [self._dispatch_ticket('Complete', r, prepare=not held)
                               for r, held in zip(reports, resolving)]
                    for i in send:unknown.append([reports[i]['range_id'],reports[i]['part']])
                    self._save()
                    replies=[None]*len(reports)
                    fresh=[reports[i] for i in send if tickets[i] is None]
                    def complete(body):
                        try:return self.transport('Complete',body)
                        except DynError as exc:return Reply(exc.status,{},refusal_reason=exc.refusal_reason)
                    sent=(batch(fresh) if batch is not None else [complete(b) for b in fresh]) if fresh else []
                    require(len(sent)==len(fresh),D.REFUSED_RECEIPT)
                    responses=iter(sent)
                    for i,(ticket,held) in enumerate(zip(tickets,resolving)):
                        try:
                            if ticket is not None:
                                replies[i]=self.transport.dispatch(ticket, recovering=held)
                                resolving[i]=False  # A returned refusal is definitive.
                            elif held:
                                replies[i]=self._complete_resolver(reports[i])
                            else:
                                replies[i]=next(responses)
                        except DynError as exc:
                            replies[i]=Reply(exc.status,{},refusal_reason=exc.refusal_reason)
                            # A failed private delivery/lookup cannot settle
                            # the original dispatch. Keep its deadline.
                            if ticket is not None: resolving[i]=True
                else:
                    def _complete_one(body):
                        try:
                            return self.transport('Complete', body)
                        except DynError as exc:
                            if exc.status in (D.UNKNOWN_COMMIT, D.PENDING):
                                return Reply(exc.status, {})
                            raise
                    replies = batch(reports) if batch is not None else [_complete_one(b) for b in reports]
                require(len(replies) == len(reports), D.REFUSED_RECEIPT)
                again = []
                for i, report, result, reading in zip(retry, reports, replies,resolving):
                    final[i] = result
                    if result.status == D.REPLAY and not reading:
                        again.append(i)
                    if callable(self._complete_resolver) and (result.ok or (not reading
                            and result.status not in (D.UNKNOWN_COMMIT,D.PENDING))):
                        self._forget_dispatch('Complete', report)
                        self.state['pending_complete_unknown'].remove([report['range_id'],report['part']])
                    if result.ok:
                        key = [report['range_id'], report['part']]
                        if key not in self.state['completed']:
                            self.state['completed'].append(key)
                            self.state['completed_total'] += 1
                        self.state['pending'].remove(report)
                # Persist successful siblings before releasing any retry bytes,
                # including when another report exhausts its re-sign budget.
                self._retire_completed_ranges()
                self._save()
                for report, result, reading in zip(reports, replies,resolving):
                    if result.ok or (not reading and result.status not in (D.UNKNOWN_COMMIT, D.PENDING)):
                        self._acknowledge('Complete', report)
                if not again:
                    break
                require(attempt < _RESIGN_MAX, D.REPLAY, 're-sign cap exhausted')
                retry = again
            results.extend(final)
        return results

    def on_fence(self, fence_id):
        """Stop training before notification; a missing local fence never settles."""
        with self._lock:
            self.state['fence_id'] = fence_id
            self._save()
            request = dict(fence_id=fence_id)
            result = self._request('Abandon', request)
            # Diagnostics retain unreported trained work separately from completion.
            # The authority counts all unfinished obligations as abandonment.
            if not result.ok:
                if result.status not in (D.UNKNOWN_COMMIT, D.PENDING):
                    self._acknowledge('Abandon', request)
                raise DynError(result.status, origin='remote', refusal_reason=result.refusal_reason)
            self._acknowledge('Abandon', request)
            return result

    def diagnostics(self):
        with self._lock:
            return dict(fenced=self.state['fence_id'] is not None,
                        trained_unreported_tokens=sum(x['tokens'] for x in self.state['pending']),
                        completed_parts=self.state['completed_total'], clock=self.state['clock'])
