"""Mandatory opening adapters for the supervisor and the authenticated rank pipe.

Keys and READY RPCs stay in the supervisor. Rank step zero supplies physical
installed-state readback; rank admission consumes the existing T-46.G barrier.
There is no environment switch, local row installer, timer-based release, or
trainer control-store client. Participant owns mounting the bridge operations.
"""
from __future__ import annotations

import math
import threading
import time
from contextlib import nullcontext
from dataclasses import dataclass

from mesh.control import schema as S
from mesh.control.services.genesis_producers import require
from mesh.runtime.promotion_adoption import BlockInstallState, READY_RECORD
from mesh.wire import cbor, envelope, ids
from mesh.wire.status import DynError, DynStatus as D


def _requires_training_clock(run, status):
    return status in ('TRAINING', 'DRAINING') and run.get('cpu_lifecycle', {}).get('v') == 2


def signed_training_start(snapshot, run, control_key):
    """The versioned local CPU clock carries original head-committed bytes.

    It exposes the existing T-46.G epoch, never a new duration or a rank's
    timestamp claim. Legacy snapshots retain their original closed grammar.
    """
    if 'cpu_training_clock' not in snapshot:
        require(not _requires_training_clock(run, snapshot.get('run_status')), D.REFUSED_RECEIPT,
                'released CPU lifecycle requires its signed training clock')
        return None
    run = S.RUN_OBJECTS.validate(run)
    require(run['v'] == 2 and run['execution_profile'] in ('cpu', 'sim')
        and run.get('cpu_execution', {}).get('v') == 2
        and run.get('cpu_lifecycle', {}).get('v') == 2, D.REFUSED_POLICY)
    clock = snapshot['cpu_training_clock']
    require(type(clock) is dict and set(clock) == {'v', 'policy'}
        and type(clock['v']) is int and clock['v'] == 1
        and type(clock['policy']) is bytes and 0 < len(clock['policy']) <= S.CONTROL_BYTES,
        D.REFUSED_BINDING)
    require('source_head' in snapshot and 'source_head_cid' in snapshot, D.REFUSED_RECEIPT)
    head = S.CONTROL_HEAD.decode(envelope.verify('control-head', snapshot['source_head'], control_key).body_bytes)
    policy = S.POLICY_COPIES.decode(clock['policy'])
    require(S.binding_of(head) == S.binding_of(policy) == S.binding_of(run)
        and ids.cid(snapshot['source_head']) == snapshot['source_head_cid']
        and ids.cid(clock['policy']) == head['policy_cid']
        and policy['run_object_cid'] == head['run_object_cid']
        and policy.get('cpu_lifecycle') == run['cpu_lifecycle']
        and policy['run_status'] == snapshot['run_status']
        and policy['run_status'] in ('TRAINING', 'DRAINING'), D.REFUSED_BINDING)
    start = policy.get('training_started_unix_ms')
    require(type(start) is int and 0 < start <= head['time_unix_ms']
        and type(snapshot['clock_unix_ms']) is int
        and start <= snapshot['clock_unix_ms']+run['timing']['max_skew'], D.REFUSED_DEADLINE)
    return start


def attest_installed(*, state_reader, geometry, block, head_bytes, binding, step, run_object=None):
    """Read real installed state twice at the backend's locked step-0 boundary.

    The backend supplies its existing complete capture/readback hook and sealed
    geometry, not a map of claimed digests. The caller retains the model lock
    across both captures and signing. This is an attestation candidate only.
    """
    from mesh.runtime.dyn_ownership.handoff import validate_exact_state
    require(type(step) is int and step == 0, D.REFUSED_STATE, 'READY requires actual rank step zero')
    require(callable(state_reader), D.RETRY_UNAVAILABLE, 'installed state reader unavailable')
    before = state_reader(block)
    require(type(before) is BlockInstallState and before.geometry == geometry and before.block == block,
            D.REFUSED_BINDING, 'installed state/geometry differs')
    validate_exact_state(before, head_bytes=head_bytes, binding=S.binding_of(binding), run_object=run_object)
    after = state_reader(block)
    require(type(after) is BlockInstallState and after.geometry == geometry and after.block == block
            and (after.block, after.components) == (before.block, before.components),
            D.REFUSED_DIGEST, 'installed state moved during READY')
    head = cbor.decode(head_bytes)
    return dict(head_digest=ids.sha256(head_bytes), cut_fold_seq=head['fold_seq'],
                rank_digests=list(before.rank_digests()), state_digest=before.state_digest)


class Step0ReadyTransport:
    """Existing DynPublication.Ack preimage; exact retry identity and deadline.

    Preparing/sending an Ack is not success evidence. Only the committed READY
    and its two-domain ReceiptSet in a subsequent accepted cut can authorize
    release. The receiving owner mount is absent on the starting main.
    """
    def __init__(self, wire, signer, *, node_pubkey, binding, participant_id, incarnation, run_object=None, journal=None):
        from mesh.runtime.fleet_owner import OwnerTransport
        require(ids.participant_id(node_pubkey) == participant_id and type(incarnation) is int
                and incarnation > 0, D.WRONG_INCARNATION)
        self.run = None if run_object is None else S.RUN_OBJECTS.validate(run_object)
        require(self.run is None or self.run['v'] == 1 or journal is not None, D.RETRY_UNAVAILABLE,
                'rank-one READY requires its durable original request journal')
        self.transport = OwnerTransport(wire, signer, journal=journal)
        self.pub, self.binding = bytes(node_pubkey), S.binding_of(binding)
        self.pid, self.inc = participant_id, incarnation
        self._pending, self._lock = {}, threading.RLock()
        for pending in (() if journal is None else journal.pending()):
            if (pending.service, pending.method) != ('DynPublication', 'Ack'):
                continue
            request = cbor.decode(pending.raw)
            if request.get('kind') == 'ready':
                body = self._ready_schema().decode(envelope.verify('ready', request['ready'], self.pub).body_bytes)
                require(S.binding_of(body) == self.binding, D.REFUSED_BINDING)
                self._pending[body['block'], body['expected_own_term']] = pending
                self.transport._record(pending)

    def _ready_schema(self):
        return READY_RECORD if self.run is None else S.ownership_schema('ready', self.run)

    def prepare(self, ready, *, deadline):
        require(type(deadline) in (int, float) and math.isfinite(deadline)
                and time.monotonic() < deadline, D.REFUSED_DEADLINE)
        body = self._ready_schema().decode(envelope.verify('ready', ready, self.pub).body_bytes)
        require(S.binding_of(body) == self.binding
                and (body['participant_id'], body['target_pid'], body['target_inc']) ==
                    (self.pid, self.pid, self.inc)
                and 'head_digest' in body and 'manifest_cid' not in body,
                D.REFUSED_BINDING, 'step-0 READY actor/binding/head arm differs')
        key = body['block'], body['expected_own_term']
        request = dict(v=1, kind='ready', attempt_id=body['attempt_id'], ready=ready)
        raw = S.READY_ACK_REQUEST.encode(request)
        with self._lock:
            prior = self._pending.get(key)
            if prior is not None:
                require(prior.raw == raw and prior.deadline == deadline,
                        D.PAYLOAD_FORK, 'READY retry changed bytes or original deadline')
                return prior
            pending = self.transport.prepare('DynPublication', 'Ack', request, deadline=deadline)
            auth = envelope.verify('rpc-auth', pending.auth, self.pub).body
            require(S.binding_of(auth) == self.binding
                    and (auth['participant_id'], auth['incarnation'], auth['method']) == (self.pid, self.inc, 'Ack')
                    and auth['payload_digest'] == ids.sha256(raw), D.REFUSED_BINDING)
            self._pending[key] = pending
            return pending

    def send(self, pending, *, cancel=None):
        with self._lock:
            require(any(pending is p for p in self._pending.values()), D.REFUSED_BINDING,
                    'READY must retain its original pending identity')
        return self.transport.send(pending, cancel=cancel)


@dataclass(frozen=True)
class OpeningObservation:
    """Local supervisor result; participant owns authenticated pipe framing."""
    run_status: str
    source_head_cid: bytes
    proof: bytes | None


class SupervisorOpeningProvider:
    """Borrow the participant's learner/reads; never create a session/election.

    trainerfinish calls prepare_ready under its real backend capture lock at
    step zero. It retains the returned PendingOwnerRpc through UNKNOWN_COMMIT,
    including its signed auth, body and original deadline. No Ack response
    changes this provider's admission state.
    """
    def __init__(self, learner, producers, *, clock, journal=None):
        require(callable(clock), D.RETRY_UNAVAILABLE, 'authenticated unix clock required')
        require((learner.pid, learner.inc) ==
                (producers.reads.participant_id, producers.reads.incarnation), D.WRONG_INCARNATION)
        require(S.binding_of(learner.run_object) == S.binding_of(producers.reads.binding), D.WRONG_RUN)
        self.learner, self.sources, self.clock = learner, producers, clock
        self._verified_release = None
        self.ready = Step0ReadyTransport(learner._wire, learner.session.poller.signer,
            node_pubkey=learner.identity.node_pubkey, binding=learner.run_object,
            participant_id=learner.pid, incarnation=learner.inc, run_object=learner.run_object, journal=journal)

    def _cut(self, deadline, cancel=None):
        self.learner._check()
        cut = self.sources.cut(deadline=deadline, cancel=cancel)
        require(S.RUN_OBJECTS.encode(cut._run) == S.RUN_OBJECTS.encode(self.learner.run_object),
                D.REFUSED_BINDING, 'installed RunObject differs from current opening cut')
        return cut

    def observe(self, *, deadline, cancel=None):
        cut = self._cut(deadline, cancel)
        status = cut.policy().value['run_status']
        proof = None
        from mesh.control import open_admission as _OA_op
        zero_learner_training = status == 'TRAINING' and _OA_op.allow_zero_learners(cut._run)
        if status == 'TRAINING' and not zero_learner_training:
            self.sources.opening_inputs(cut)
            proof = self.sources.readiness_proof(cut)
            # The validator belongs with schema's closed source shapes and
            # the same source guards in T-46.G. A proof signature alone cannot
            # establish owner/head/READY/F/FAA coherence or installed state.
            # Under legacy_home, once this immutable TRAINING readiness proof
            # has passed full validation on this supervisor, avoid re-fetching
            # and re-verifying all 42+ FAA/head pages 4x per optimizer step.
            release_key = (ids.sha256(proof), cut.policy().value['policy_seq'])
            if (
                S.trunk_authority_of(cut._run) != S.TRUNK_AUTHORITY_LEGACY_HOME
                or self._verified_release != release_key
            ):
                self.sources.validate_readiness(cut, proof, released=True)
                if S.trunk_authority_of(cut._run) == S.TRUNK_AUTHORITY_LEGACY_HOME:
                    self._verified_release = release_key
        self.sources.check(cut)
        self.learner._check()
        return OpeningObservation(status, cut.head_cid, proof)

    def snapshot(self, *, deadline, cut=None, cancel=None, readiness_scope=nullcontext):
        """Build the rank's opening view from ONE accepted source cut.

        A partial assignment is never an empty assignment. OPENING may have
        no owners yet; GENESIS and TRAINING must inventory every sealed block,
        its original assignment receipt and its live member allocation.
        """
        from mesh.runtime.owner_assignment import BlockAssignment, BlockGeometry
        if cut is None:
            cut = self._cut(deadline, cancel)
        else:
            # A compound read can share its already validated original cut.
            # It must belong to this exact keeper/participant/budget; all
            # opening source, assignment and closing checks below still run.
            self.learner._check()
            self.sources.check(cut)
            require(cut.budget.deadline == deadline and (cancel is None or cut.budget.cancel is cancel)
                and S.RUN_OBJECTS.encode(cut._run) == S.RUN_OBJECTS.encode(self.learner.run_object),
                D.REFUSED_BINDING,'opening read changed the original source/budget')
        run = cut._run
        status = cut.policy().value['run_status']
        assignment, origins, proof = b'', [], b''
        from mesh.control import open_admission as _OA_op
        zero_learner_training = status == 'TRAINING' and _OA_op.allow_zero_learners(run)
        if status in ('GENESIS', 'TRAINING') and not zero_learner_training:
            g = run['geometry']
            geometry = BlockGeometry(tuple(sorted((n % g['B'], l, e)
                for n, (l, e) in enumerate((l, e) for l in range(g['layers'])
                                         for e in range(g['experts'])))), run['rank_count'], run['v'])
            own_rows, composers = [], {}
            is_v2 = run.get('native_owner_layout') == S.NATIVE_OWNER_LAYOUT_V2
            active_set = set(S.active_owner_blocks(run))
            for block in geometry.blocks:
                if is_v2 and block not in active_set:
                    own = cut._ownership_at(block, cut._home(block))
                    require(own.value['state'] == 'FROZEN' and own.value.get('reason') == 'no-capacity'
                            and own.value['holder_pid'] == '' and own.value['holder_inc'] == 0,
                            D.REFUSED_PREDECESSOR, 'inactive block must remain FROZEN no-capacity')
                    own_rows.append(own.value)
                    continue
                own = self.sources.own(cut, block)
                pid, inc = own.value['holder_pid'], own.value['holder_inc']
                member = cut.current_participant(pid).value
                legacy_released = (
                    status == 'TRAINING'
                    and S.trunk_authority_of(run) == S.TRUNK_AUTHORITY_LEGACY_HOME
                )
                if legacy_released:
                    require(member['incarnation'] >= inc and member['composer_count'] == geometry.rank_count,
                            D.REFUSED_AUTH, 'opening holder allocation is not current')
                    require(member['status'] == 'live',
                            D.RETRY_UNAVAILABLE, 'opening holder temporarily not live during rejoin')
                else:
                    require((member['incarnation'], member['status'], member['composer_count']) ==
                            (inc, 'live', geometry.rank_count), D.REFUSED_AUTH,
                            'opening holder allocation is not current')
                composers[pid, inc] = tuple(range(member['composer_base'],
                    member['composer_base'] + member['composer_count']))
                own_rows.append(own.value)
                # All assignments retain an authenticated origin, even when
                # this rank is a learner and holds none of these blocks.
                origins.append(dict(block=block, origin_unix_ms=self.sources.ready_origin(
                    cut, block, released=status == 'TRAINING')))
            assignment = BlockAssignment.create(binding=cut.binding, revision=cut._head['seq'],
                geometry=geometry, own_rows=own_rows, composers=composers).to_bytes()
            self.sources.opening_inputs(cut)
        elif zero_learner_training:
            g = run['geometry']
            geometry = BlockGeometry(tuple(sorted((n % g['B'], l, e)
                for n, (l, e) in enumerate((l, e) for l in range(g['layers'])
                                         for e in range(g['experts'])))), run['rank_count'], run['v'])
            own_rows = [
                dict(v=1, block=block, holder_pid='', holder_inc=0, term=1, state='FROZEN', replicas=[], reason='no-capacity')
                for block in geometry.blocks
            ]
            assignment = BlockAssignment.create(binding=cut.binding, revision=cut._head['seq'],
                geometry=geometry, own_rows=own_rows, composers={}).to_bytes()
        if status == 'TRAINING' and not zero_learner_training:
            proof = self.sources.readiness_proof(cut)
            # Every source read checks this cut. A supervisor may yield its
            # outer adoption locks until the complete physical comparison ends.
            release_key = (ids.sha256(proof), cut.policy().value['policy_seq'])
            if (
                S.trunk_authority_of(cut._run) != S.TRUNK_AUTHORITY_LEGACY_HOME
                or self._verified_release != release_key
            ):
                with readiness_scope():
                    self.sources.validate_readiness(cut, proof, released=True)
                if S.trunk_authority_of(cut._run) == S.TRUNK_AUTHORITY_LEGACY_HOME:
                    self._verified_release = release_key
        now = self.clock()
        require(type(now) is int and now >= 0, D.REFUSED_BINDING)
        self.sources.check(cut)
        self.learner._check()
        result = dict(participant_id=self.learner.pid, incarnation=self.learner.inc,
            run_object=run, node_pubkey=self.learner.identity.node_pubkey,
            run_status=status, assignment=assignment, origins=origins,
            clock_unix_ms=now, proof=proof)
        if run.get('cpu_execution',{}).get('v') == 2:
            # The exact cut observed by THIS complete phase read, not the
            # older READY proof's source or a preparation from before a wait.
            current=cut.keeper.current()
            require(current is not None and current.head_cid==cut.head_cid,D.HEAD_BELOW_FLOOR)
            require(ids.cid(current.head_env)==cut.head_cid,D.REFUSED_DIGEST)
            result['source_head_cid'] = cut.head_cid
            result['source_head'] = current.head_env
            if _requires_training_clock(run, status):
                result['cpu_training_clock'] = dict(v=1, policy=cut.policy().raw)
                signed_training_start(result, run,
                    lambda kid: cut.keeper.trust.control_service_key(cut.binding['lineage_id'], kid))
            cut._check_current()
        return result

    def prepare_ready(self, *, block, state_reader, geometry, step, deadline, cancel=None):
        cut = self._cut(deadline, cancel)
        own = self.sources.own(cut, block).value
        require((own['holder_pid'], own['holder_inc']) == (self.learner.pid, self.learner.inc), D.REFUSED_TERM)
        require(cut.policy().value['run_status'] == 'GENESIS', D.REFUSED_STATE, 'READY outside GENESIS')
        from mesh.runtime.fleet_handoff import validate_geometry
        validate_geometry(geometry, cut._run)
        origin = self.sources.ready_origin(cut, block)
        now = self.clock()
        require(type(now) is int and origin <= now < origin + cut._run['timing']['T_ready'],
                D.REFUSED_DEADLINE, 'original READY window expired or origin is in the future')
        require(time.monotonic() < deadline <= time.monotonic() +
                (origin + cut._run['timing']['T_ready'] - now)/1000,
                D.REFUSED_DEADLINE, 'RPC deadline exceeds original assignment window')
        head_raw = self.sources.head(cut, block).raw
        attested = attest_installed(state_reader=state_reader, geometry=geometry, block=block,
            head_bytes=head_raw, binding=cut.binding, step=step, run_object=cut._run)
        # The pipe is authenticated, but a rank-supplied state/digest alone is
        # not proof of the committed numerical and warm-state contents.
        installed = state_reader(block)
        require(type(installed) is BlockInstallState and installed.geometry == geometry
                and installed.block == block and installed.state_digest == attested['state_digest'],
                D.REFUSED_DIGEST, 'installed state moved before READY source validation')
        try:
            self.sources.check(cut)
        except DynError as exc:
            if exc.status != D.HEAD_BELOW_FLOOR:
                raise
            fresh = self._cut(deadline, cancel)
            require(S.RUN_OBJECTS.encode(fresh._run) == S.RUN_OBJECTS.encode(cut._run), D.WRONG_RUN)
            require(self.sources.own(fresh, block).value == own
                    and self.sources.head(fresh, block).raw == head_raw,
                    D.REFUSED_PREDECESSOR)
            cut = fresh
        self.sources.validate_installed_state(cut, installed)
        attempt = ids.sha256(cbor.encode(dict(**cut.binding, block=block, holder_pid=self.learner.pid,
            holder_inc=self.learner.inc, own_term=own['term']))).hex()[:32]
        body = dict(v=cut._run['v'], **cut.binding, participant_id=self.learner.pid, target_pid=self.learner.pid,
            target_inc=self.learner.inc, block=block, attempt_id=attempt,
            expected_own_term=own['term'], rank_count=len(attested['rank_digests']), **attested)
        S.ownership_schema('ready', cut._run).validate(body)
        try:
            self.sources.check(cut)
        except DynError as exc:
            if exc.status != D.HEAD_BELOW_FLOOR:
                raise
            fresh = self._cut(deadline, cancel)
            require(S.RUN_OBJECTS.encode(fresh._run) == S.RUN_OBJECTS.encode(cut._run), D.WRONG_RUN)
            require(self.sources.own(fresh, block).value == own
                    and self.sources.head(fresh, block).raw == head_raw,
                    D.REFUSED_PREDECESSOR)
            fresh._participant_fences()
            self.sources.check(fresh)
            cut = fresh
        self.learner._check()
        cut.budget.check()
        ready = envelope.sign('ready', body, self.learner.identity.seed)
        return self.ready.prepare(ready, deadline=deadline)

    def resolve_ready_source(self, *, block, geometry, step, deadline, cancel=None):
        """Resolve and authenticate the committed v5 head descriptor for step-0 READY without reading multi-GiB pages."""
        from mesh.runtime.backbone.dyn_handlers import publication as E
        from mesh.runtime import fleet_state_pages as pages
        from mesh.runtime.fleet_handoff import validate_geometry
        from mesh.runtime.promotion_adoption import verify_committed_frames

        require(type(step) is int and step == 0, D.REFUSED_STATE, 'READY requires actual rank step zero')
        cut = self._cut(deadline, cancel)
        own = self.sources.own(cut, block).value
        require((own['holder_pid'], own['holder_inc']) == (self.learner.pid, self.learner.inc), D.REFUSED_TERM)
        require(cut.policy().value['run_status'] == 'GENESIS', D.REFUSED_STATE, 'READY outside GENESIS')
        validate_geometry(geometry, cut._run)
        origin = self.sources.ready_origin(cut, block)
        now = self.clock()
        require(type(now) is int and origin <= now < origin + cut._run['timing']['T_ready'],
                D.REFUSED_DEADLINE, 'original READY window expired or origin is in the future')
        require(time.monotonic() < deadline <= time.monotonic() +
                (origin + cut._run['timing']['T_ready'] - now) / 1000,
                D.REFUSED_DEADLINE, 'RPC deadline exceeds original assignment window')
        head = self.sources.head(cut, block)
        require(head.value['term'] == own['term'], D.RETRY_UNAVAILABLE,
                'replacement READY requires its authenticated original publisher source')
        member = cut.current_participant(own['holder_pid']).value
        require((member['incarnation'], member['status']) == (own['holder_inc'], 'live')
                and ids.participant_id(member['node_pubkey']) == own['holder_pid'], D.REFUSED_AUTH)
        for _attempt in range(4):
            try:
                payloads = verify_committed_frames(head.raw, binding=cut.binding, pubkey=member['node_pubkey'],
                    block=block, fetch_blob=cut.blob)
                break
            except DynError as exc:
                if exc.status != D.HEAD_BELOW_FLOOR or _attempt >= 3:
                    raise
                fresh = self._cut(deadline, cancel)
                require(S.RUN_OBJECTS.encode(fresh._run) == S.RUN_OBJECTS.encode(cut._run), D.WRONG_RUN)
                require(self.sources.own(fresh, block).value == own
                        and self.sources.head(fresh, block).raw == head.raw
                        and fresh.current_participant(own['holder_pid']).value == member,
                        D.REFUSED_PREDECESSOR)
                cut = fresh
        require(len(payloads) == 1, D.REFUSED_BINDING, 'one full committed frame required')
        model = E._payload(payloads[0])['model']
        committed_doc = pages.describe(model, run_object=cut._run,
            block=block, term=head.value['term'], fold_seq=head.value['fold_seq'])
        return cut.binding, own, head.raw, committed_doc

    def prepare_ready_from_attested(self, *, block, geometry, step, attested, expected_own, expected_head_raw,
                                    deadline, cancel=None):
        """Re-check current cut/window/fences and sign READY from an off-GIL verified attestation."""
        from mesh.runtime.fleet_handoff import validate_geometry

        require(type(step) is int and step == 0, D.REFUSED_STATE, 'READY requires actual rank step zero')
        cut = self._cut(deadline, cancel)
        own = self.sources.own(cut, block).value
        require(own == expected_own and (own['holder_pid'], own['holder_inc']) == (self.learner.pid, self.learner.inc),
                D.REFUSED_TERM)
        require(cut.policy().value['run_status'] == 'GENESIS', D.REFUSED_STATE, 'READY outside GENESIS')
        validate_geometry(geometry, cut._run)
        origin = self.sources.ready_origin(cut, block)
        now = self.clock()
        require(type(now) is int and origin <= now < origin + cut._run['timing']['T_ready'],
                D.REFUSED_DEADLINE, 'original READY window expired or origin is in the future')
        require(time.monotonic() < deadline <= time.monotonic() +
                (origin + cut._run['timing']['T_ready'] - now) / 1000,
                D.REFUSED_DEADLINE, 'RPC deadline exceeds original assignment window')
        head_raw = self.sources.head(cut, block).raw
        require(head_raw == expected_head_raw, D.REFUSED_PREDECESSOR)
        member = cut.current_participant(own['holder_pid']).value
        require((member['incarnation'], member['status']) == (own['holder_inc'], 'live')
                and ids.participant_id(member['node_pubkey']) == own['holder_pid'], D.REFUSED_AUTH)
        attempt = ids.sha256(cbor.encode(dict(**cut.binding, block=block, holder_pid=self.learner.pid,
            holder_inc=self.learner.inc, own_term=own['term']))).hex()[:32]
        body = dict(v=cut._run['v'], **cut.binding, participant_id=self.learner.pid, target_pid=self.learner.pid,
            target_inc=self.learner.inc, block=block, attempt_id=attempt,
            expected_own_term=own['term'], rank_count=len(attested['rank_digests']),
            head_digest=attested['head_digest'], cut_fold_seq=attested['cut_fold_seq'],
            rank_digests=list(attested['rank_digests']), state_digest=attested['state_digest'])
        S.ownership_schema('ready', cut._run).validate(body)
        try:
            cut._participant_fences()
            self.sources.check(cut)
        except DynError as exc:
            if exc.status != D.HEAD_BELOW_FLOOR:
                raise
            fresh = self._cut(deadline, cancel)
            require(S.RUN_OBJECTS.encode(fresh._run) == S.RUN_OBJECTS.encode(cut._run), D.WRONG_RUN)
            require(self.sources.own(fresh, block).value == own
                    and self.sources.head(fresh, block).raw == head_raw,
                    D.REFUSED_PREDECESSOR)
            fresh._participant_fences()
            self.sources.check(fresh)
            cut = fresh
        self.learner._check()
        cut.budget.check()
        ready = envelope.sign('ready', body, self.learner.identity.seed)
        return self.ready.prepare(ready, deadline=deadline)


class RankOpeningProvider:
    """Existing mandatory trainer seam inputs, supplied over RankClient only.

    Participant must add OpeningObserve to its supervisor service and invoke
    real step-0 capture before allowing a TRAINING response. No node seed is
    sent to the rank. Missing bridge operations propagate a refusal.
    """
    def __init__(self, client, *, inputs_type):
        from mesh.node_supervisor.rank_bridge import RankClient
        require(isinstance(client, RankClient), D.REFUSED_AUTH, 'authenticated rank pipe required')
        self.client, self.inputs_type = client, inputs_type
        self._run_bytes = None
        self._snapshot = None

    def _observe(self):
        snapshot = self.client.request('OpeningObserve', {})
        fields={'participant_id', 'incarnation', 'run_object', 'node_pubkey', 'run_status',
                'assignment', 'origins', 'clock_unix_ms', 'proof'}
        source_fields={'source_head_cid','source_head'}
        require(type(snapshot) is dict and set(snapshot) in
            (fields,fields|source_fields,fields|source_fields|{'cpu_training_clock'}),D.REFUSED_BINDING)
        run = S.RUN_OBJECTS.validate(snapshot['run_object'])
        require(run['v'] != 1 or 'cpu_training_clock' not in snapshot, D.REFUSED_BINDING)
        require(S.binding_of(run) == S.binding_of(self.client.context), D.WRONG_RUN)
        encoded = S.RUN_OBJECTS.encode(run)
        require(self._run_bytes is None or self._run_bytes == encoded, D.REFUSED_POLICY, 'opening run changed')
        self._run_bytes = encoded
        require((snapshot['participant_id'], snapshot['incarnation']) ==
                (self.client.context['participant_id'], self.client.context['incarnation'])
                and ids.participant_id(snapshot['node_pubkey']) == snapshot['participant_id'], D.WRONG_INCARNATION)
        require(snapshot['run_status'] in S.RUN_STATUSES
                and type(snapshot['clock_unix_ms']) is int and snapshot['clock_unix_ms'] >= 0)
        if snapshot['run_status'] == 'TRAINING':
            from mesh.control.services.genesis_producers import contract
            verified = envelope.verify('readiness-proof', snapshot['proof'], self.client.control_key)
            proof = contract('READINESS_PROOF').decode(verified.body_bytes)
            require(S.binding_of(proof) == S.binding_of(run), D.WRONG_RUN)
        if 'source_head_cid' in snapshot:
            require(run.get('cpu_execution',{}).get('v')==2 and ids.is_cid(snapshot['source_head_cid'])
                and type(snapshot['source_head']) is bytes,D.REFUSED_BINDING)
            source=S.CONTROL_HEAD.decode(envelope.verify('control-head',snapshot['source_head'],
                self.client.control_key).body_bytes)
            require(S.binding_of(source)==S.binding_of(run),D.WRONG_RUN)
            require(ids.cid(snapshot['source_head'])==snapshot['source_head_cid'],D.REFUSED_DIGEST)
        signed_training_start(snapshot, run, self.client.control_key)
        self._snapshot = snapshot
        return snapshot['run_status']

    def _assignment(self):
        from mesh.runtime.owner_assignment import BlockAssignment
        require(self._snapshot is not None, D.REFUSED_STATE, 'observe opening before assignment')
        raw = self._snapshot['assignment']
        if raw == b'':
            return None
        run = self._snapshot['run_object']
        if run['v'] == 1:
            assignment = BlockAssignment.from_bytes(raw)
        else:
            from mesh.runtime.owner_assignment import BlockGeometry
            value = cbor.decode(raw)
            require(type(value) is dict and set(value) == {'binding', 'revision', 'slots', 'rank_count', 'own', 'composers'}, D.RECORD_REJECTED)
            assignment = BlockAssignment(value['binding'], value['revision'],
                BlockGeometry(tuple(map(tuple, value['slots'])), value['rank_count'], 2),
                tuple(value['own']), tuple((p, i, tuple(cs)) for p, i, cs in value['composers']))
        require(assignment.binding == S.binding_of(self._snapshot['run_object']), D.WRONG_RUN)
        from mesh.runtime.fleet_handoff import validate_geometry
        validate_geometry(assignment.geometry, run)
        require(assignment.geometry.rank_count == run['rank_count']
                and assignment.geometry.blocks == tuple(range(run['geometry']['B']))
                and len(assignment.geometry.slots) == run['geometry']['slots'], D.REFUSED_BINDING,
                'opening assignment geometry differs from sealed run')
        g = run['geometry']
        expected = tuple(sorted((n % g['B'], l, e) for n, (l, e) in enumerate(
            (l, e) for l in range(g['layers']) for e in range(g['experts']))))
        require(assignment.geometry.slots == expected, D.REFUSED_BINDING, 'opening sealed slot inventory differs')
        held = assignment.blocks_for(self._snapshot['participant_id'], self._snapshot['incarnation'])
        for block in held:
            self._origin(block)
        return assignment

    def _origin(self, block):
        require(self._snapshot is not None, D.REFUSED_STATE)
        rows = self._snapshot['origins']
        require(type(rows) is list, D.REFUSED_BINDING)
        matches = [r for r in rows if type(r) is dict and r.get('block') == block]
        require(len(matches) == 1 and set(matches[0]) == {'block', 'origin_unix_ms'}
                and type(matches[0]['origin_unix_ms']) is int
                and 0 <= matches[0]['origin_unix_ms'] <= self._snapshot['clock_unix_ms'],
                D.REFUSED_RECEIPT, 'ready-origin-unknown')
        return matches[0]['origin_unix_ms']

    def __call__(self):
        self._observe()
        snapshot = self._snapshot
        # The historical trainer validator is v1-only. Refuse v2 until its
        # physical owner mounts the schema-owned versioned seam validator.
        S.RUN_OBJECTS.validate(snapshot['run_object'])
        return self.inputs_type(participant_id=snapshot['participant_id'], incarnation=snapshot['incarnation'],
            run_object=snapshot['run_object'], node_pubkey=snapshot['node_pubkey'],
            status_source=self._observe, read_assignment=self._assignment,
            xfer_origin=self._origin, clock=lambda: self._snapshot['clock_unix_ms'])
