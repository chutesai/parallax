"""Installed MAC and relay composition for independent native replay jobs.

Signatures attest the input sender/result origin, not numerical truth. The
original G numerical-work/result CAS and accepted predecessor chain are still
required before any productive credit, contribution, head or install.
"""
from contextlib import contextmanager
from dataclasses import asdict
import threading
import time
from types import SimpleNamespace

from mesh.control import members as M, schema as S
from mesh.control import native_replay_job as J
from mesh.runtime.committed_reads import ReadBudget
from mesh.runtime.join_control_pack import require
from mesh.wire import cbor, envelope, ids
from mesh.wire.status import DynError, DynStatus as D


OPERATIONS = frozenset(('NativeReplayJobSign', 'NativeReplayObservationSign', 'NativeReplayJobRead',
    'NativeReplayWorkerBatch', 'NativeReplayObservationRead', 'NativeReplayWorkerClock',
    'NativeReplayWorkerSources'))


def _received(fleet, original, *, deadline, cancel):
    from mesh.runtime.fleet_native_worker_source import _close, _context
    require(type(original) is dict and set(original) == {'job', 'join_certificate', 'worker_join_certificate'} and
        all(type(v) is bytes and 0 < len(v) <= S.CONTROL_BYTES for v in original.values()), D.REFUSED_BINDING)
    require(len(cbor.encode(original)) <= J.MAX_CONTEXT_BYTES, D.REFUSED_LIMIT)
    run = fleet.learner.run_object
    job = J.job(envelope.open_envelope(original['job'])['_body'], run)
    require((job['worker_pid'], job['worker_inc']) == (fleet.learner.pid, fleet.learner.inc), D.REFUSED_ROLE)
    require(time.time_ns()//1_000_000 < job['expiry_unix_ms'], D.REFUSED_DEADLINE)
    source, origin, remote, export = _context(fleet, dict(participant_id=job['participant_id'], incarnation=job['incarnation'],
        source=job['source'], job_digest=job['manifest_cid'][len(ids.CID_PREFIX):],
        join_certificate=original['join_certificate']), deadline=deadline, cancel=cancel)
    member = M.PARTICIPANT_RECORD.decode(source['member'])
    require(envelope.verify(J.JOB, original['job'], member['node_pubkey']).body == job and
        job['run_object_cid'] == origin._head['run_object_cid'] and
        source['join_certificate'] == original['worker_join_certificate'] and
        (job['capacity_class'], job['package_digest']) ==
            (member['capacity_class'], member['package_digest']), D.REFUSED_BINDING)
    if job['v'] == 3:
        from mesh.control.native_predecessor import accepted
        accepted(remote,job)
        from mesh.control.native_faa_paging import checkpoint_anchors
        if job['sequence'] > 1 and checkpoint_anchors(run):
            from mesh.runtime.fleet_native_faa_basis import accepted as accepted_faa
            accepted_faa(remote, job['faa_bases'])
    _close(fleet, origin, remote)
    return job, source, origin, remote, export


_SIGN_TABLES = ('native_faa_round_signature', 'native_faa_initial_signature', 'native_replay_job_sign', 'native_replay_observation_sign', 'native_fold_observation_sign', 'native_fold_observation_model', 'native_trained_proof_sign')


def _store(fleet, table, key, original, produce, *, budget):
    """Retain exact signed bytes across MAC loss and same-boot reconstruction."""
    require(fleet.journal.same_boot and table in _SIGN_TABLES,
        D.UNKNOWN_COMMIT)
    with budget.locked(fleet.journal.lock):
        db = fleet.journal.db
        db.execute(f'CREATE TABLE IF NOT EXISTS {table} (id BLOB PRIMARY KEY, request BLOB NOT NULL, reply BLOB NOT NULL)')
        saved = db.execute(f'SELECT request,reply FROM {table} WHERE id=?', (key,)).fetchone()
        require(saved is None or saved[0] == original, D.PAYLOAD_FORK)
        if saved is not None:return cbor.decode(saved[1])
        require(db.execute(f'SELECT COUNT(*) FROM {table}').fetchone()[0] <
            fleet.learner.run_object['replay_window_keys'], D.REFUSED_LIMIT)
        reply = produce()
        raw = cbor.encode(reply)
        total = len(original) + len(raw)
        for name in _SIGN_TABLES:
            if db.execute("SELECT name FROM sqlite_master WHERE type='table' AND name=?", (name,)).fetchone():
                total += db.execute(f'SELECT COALESCE(SUM(length(request)+length(reply)),0) FROM {name}').fetchone()[0]
        require(total <= J.MAX_METADATA_BYTES, D.REFUSED_LIMIT,
            'retain original job metadata; do not erase unknown observations to admit another job')
        budget.check()
        require(fleet.journal.same_boot, D.UNKNOWN_COMMIT)
        db.execute(f'INSERT INTO {table} VALUES (?,?,?)', (key, original, raw))
        return reply


def batch_inputs(fleet, original, job, origin, remote, export, *, budget):
    """Recipient reconstructs the SENDER's actual G/corpus/document operands."""
    from mesh.control.services.classes import TargetPolicyReader
    from mesh.identity.owner_capability import CapabilitySubject
    from mesh.control.native_capability_policy import subject_row
    from mesh.runtime.fleet_native_artifacts import RECORD
    from mesh.runtime.fleet_native_input import _operands
    from mesh.runtime.fleet_formats.tensors import pack
    require(job['v'] in (2, 3), D.REFUSED_POLICY, 'input job v1 has no authenticated batch coordinates')
    member = remote.current_participant(remote.participant_id).value
    caps = S.validate_capability_limits(remote.blob(remote._run['capability_limits']), remote._run)
    row = subject_row(caps, member['capacity_class'], remote.participant_id, remote.incarnation)
    subject = CapabilitySubject(remote.participant_id, remote.incarnation, member['node_pubkey'],
        member['capacity_class'], 'cuda' if member['capacity_class'] == 'spark-gb10-128' else 'mlx-metal',
        remote._run['model']['shape_cid'], member['package_digest'], row['hardware_cid'], row['benchmark_cid'])
    reader = TargetPolicyReader(remote, trust=remote.keeper.trust, subject=subject,
        join_certificate=original['join_certificate'], allow_recorded=False)
    limits = reader.assess(subject.capacity_class)
    require(dict(cid=job['source'], record=RECORD) in remote._dependencies, D.REFUSED_RECEIPT)
    fetch_source = getattr(fleet.learner, 'corpus_source', None)
    require(callable(fetch_source), D.RETRY_UNAVAILABLE, 'original relay corpus source unavailable')
    batch, documents, receipt = _operands(remote, job['batch'], limits=limits,
        root=job['source'], export=export, fetch=fetch_source)
    raw = pack(dict(batch=pack(asdict(batch)), documents=documents.to_bytes(), receipt=receipt))
    require(len(raw) <= S.BULK_BYTES, D.REFUSED_LIMIT)
    for cut in (origin, remote):
        cut._participant_fences()
        cut._check_current()
    fleet.learner._check()
    budget.check()
    require(fleet.journal.same_boot, D.UNKNOWN_COMMIT)
    return dict(raw=raw)


def request(fleet, op, body, *, deadline, cancel):
    from mesh.runtime.fleet_native_decode import request_scope
    with request_scope(fleet, deadline=deadline, cancel=cancel):
        return _request(fleet, op, body, deadline=deadline, cancel=cancel)


def _request(fleet, op, body, *, deadline, cancel):
    budget = ReadBudget(deadline, cancel)
    budget.check()
    require(op in OPERATIONS and type(body) is dict and fleet.journal.same_boot, D.REFUSED_BINDING)
    if op == 'NativeReplayJobSign':
        from mesh.runtime.fleet_native_worker_source import request as selected
        from mesh.runtime.fleet_native_grant_reads import read_grant_cut
        from mesh.runtime.fleet_native_artifacts import SupervisorNativeArtifacts
        run = fleet.learner.run_object
        backward = 'native_faa_backward' in run
        from mesh.control.native_faa_paging import basis_required
        basis = basis_required(run)
        samples = run.get('native_faa_backward', {}).get('v') == 3
        require(('samples_cid' in body) == samples, D.REFUSED_BINDING)
        require(('faa_bases' in body) == basis, D.REFUSED_BINDING)
        signing_fields = set(body) - ({'samples_cid'} if samples else set()) - ({'backward_cid'} if backward else set()) - ({'faa_bases'} if basis else set())
        require(('backward_cid' in body) == backward and signing_fields in ({'worker_pid', 'worker_inc', 'worker_join_certificate', 'sequence',
            'source', 'manifest_cid', 'chunks', 'original_deadline'},
            {'worker_pid', 'worker_inc', 'worker_join_certificate', 'sequence',
            'source', 'manifest_cid', 'chunks', 'original_deadline', 'batch'},
            {'worker_pid', 'worker_inc', 'worker_join_certificate', 'sequence',
            'source', 'manifest_cid', 'chunks', 'original_deadline', 'batch','predecessor'}) and
            type(body['original_deadline']) is bytes and len(body['original_deadline']) == 8,
            D.REFUSED_BINDING)
        end = cbor.from_f64be(body['original_deadline'])
        require(time.monotonic() < end <= time.monotonic() +
            run['limits']['active_workflow_budget_ms']/1000, D.REFUSED_DEADLINE)
        budget = ReadBudget(min(deadline, end), cancel)
        selected(fleet, dict(participant_id=body['worker_pid'], incarnation=body['worker_inc'],
            join_certificate=body['worker_join_certificate']), deadline=budget.deadline, cancel=cancel)
        cut = read_grant_cut(fleet, budget, qualify=True)
        root, _, _ = SupervisorNativeArtifacts(fleet)._source(cut)
        require(root == body['source'], D.REFUSED_RECEIPT)
        if basis:
            from mesh.runtime.fleet_native_faa_basis import accepted
            require(fleet.native_faa_receiver is not None and fleet.native_faa_receiver.installed_for(cancel),
                    D.REFUSED_RECEIPT, 'original cold FAA report required on this rank generation')
            accepted(cut, body['faa_bases'])
        member = cut.current_participant(fleet.learner.pid).value
        key = cbor.encode(dict(participant_id=fleet.learner.pid, incarnation=fleet.learner.inc,
            sequence=body['sequence']))
        def produce():
            value = J.job(dict(v=3 if 'predecessor' in body else 2 if 'batch' in body else 1,
                **S.binding_of(run), run_object_cid=cut._head['run_object_cid'],
                participant_id=fleet.learner.pid, incarnation=fleet.learner.inc,
                **{k:body[k] for k in ('worker_pid', 'worker_inc', 'sequence', 'source', 'manifest_cid', 'chunks')},
                capacity_class=member['capacity_class'], package_digest=member['package_digest'],
                **({'batch':body['batch']} if 'batch' in body else {}),
                **({'backward_cid':body['backward_cid']} if backward else {}),
                **({'faa_bases':body['faa_bases']} if basis else {}),
                **({'samples_cid':body['samples_cid']} if samples else {}),
                **({'predecessor':body['predecessor']} if 'predecessor' in body else {}),
                expiry_unix_ms=time.time_ns()//1_000_000 + int((end-time.monotonic())*1000)), run)
            if value['v'] == 3:
                from mesh.control.native_predecessor import accepted as accepted_predecessor
                accepted_predecessor(cut,value)
            signed = dict(job=envelope.sign(J.JOB, value, fleet.learner.identity.seed),
                join_certificate=fleet.learner.session.join.reply['join_cert'],
                worker_join_certificate=body['worker_join_certificate'])
            require(len(cbor.encode(signed)) <= J.MAX_CONTEXT_BYTES, D.REFUSED_LIMIT,
                'original job context must leave room for its bounded signed observation')
            return signed
        cut._participant_fences(); cut._check_current(); fleet.learner._check(); budget.check()
        result = _store(fleet, 'native_replay_job_sign', key, cbor.encode(body), produce, budget=budget)
        cut._participant_fences(); cut._check_current(); fleet.learner._check(); budget.check()
        return result
    require(set(body) == ({'original', 'observation'} if op == 'NativeReplayObservationSign' else
        {'original', 'certificates'} if op == 'NativeReplayWorkerSources' else
        {'original', 'certificate'} if op == 'NativeReplayWorkerClock' else
        {'original'} if op in ('NativeReplayWorkerBatch', 'NativeReplayObservationRead')
        else {'original', 'index', 'peer_id'}), D.REFUSED_BINDING)
    job, source, origin, remote, export = _received(fleet, body['original'], deadline=deadline, cancel=cancel)
    if op == 'NativeReplayWorkerSources':
        # One original cut for the context AND every historical clock input.
        # Each certificate retains its complete signature/source/expiry check;
        # no observation or qualification is reused across MAC requests.
        from mesh.control.native_replay_clock import verify, MAX_METADATA_BYTES
        require(job['v'] in (2, 3) and type(body['certificates']) is list and
            len(body['certificates']) <= 256 and
            all(type(raw) is bytes and 0 < len(raw) <= 4096 for raw in body['certificates']) and
            sum(map(len, body['certificates'])) <= min(S.BULK_BYTES, MAX_METADATA_BYTES),
            D.REFUSED_BINDING)
        clocks = [verify(raw, remote, participant_id=job['participant_id'],
            incarnation=job['incarnation'], source=job['source'], operation=job['sequence'],
            now_ms=time.time_ns()//1_000_000)['clock'] for raw in body['certificates']]
        for cut in (origin, remote):
            cut._participant_fences(); cut._check_current()
        fleet.learner._check(); budget.check()
        return dict(context=source, clocks=clocks)
    if op == 'NativeReplayWorkerClock':
        from mesh.control.native_replay_clock import verify
        require(job['v'] in (2, 3), D.REFUSED_POLICY)
        value = verify(body['certificate'], remote, participant_id=job['participant_id'],
            incarnation=job['incarnation'], source=job['source'], operation=job['sequence'],
            now_ms=time.time_ns()//1_000_000)
        for cut in (origin, remote):
            cut._participant_fences(); cut._check_current()
        fleet.learner._check(); budget.check()
        return dict(clock=value['clock'])
    if op == 'NativeReplayWorkerBatch':
        return batch_inputs(fleet, body['original'], job, origin, remote, export, budget=budget)
    if op == 'NativeReplayObservationRead':
        # A lost completion reply must reconcile the original retained signed
        # observation BEFORE another native process or device allocation.
        with budget.locked(fleet.journal.lock):
            db = fleet.journal.db
            exists = db.execute("SELECT name FROM sqlite_master WHERE type='table' AND "
                "name='native_replay_observation_sign'").fetchone()
            saved = None if exists is None else db.execute('SELECT request,reply FROM '
                'native_replay_observation_sign WHERE id=?', (ids.cid(body['original']['job']),)).fetchone()
            if saved is None:result = dict(signed=b'')
            else:
                retained = cbor.decode(saved[0])
                result = cbor.decode(saved[1])
                require(type(retained) is dict and set(retained) == {'original', 'observation'} and
                    retained['original'] == body['original'] and type(result) is dict and set(result) == {'signed'},
                    D.UNKNOWN_COMMIT)
                actual = envelope.verify(J.OBSERVATION, result['signed'], fleet.learner.identity.node_pubkey).body
                require(J.observation(actual, body['original']['job']) == retained['observation'], D.UNKNOWN_COMMIT)
        _received(fleet, body['original'], deadline=deadline, cancel=cancel)
        budget.check()
        return result
    if op == 'NativeReplayObservationSign':
        if 'faa_bases' in job:
            from mesh.runtime.fleet_native_faa_basis import accepted
            accepted(remote, job['faa_bases'])
        value = J.observation(body['observation'], body['original']['job'])
        original = cbor.encode(body)
        reply = _store(fleet, 'native_replay_observation_sign', ids.cid(body['original']['job']), original,
            lambda:dict(signed=envelope.sign(J.OBSERVATION, value, fleet.learner.identity.seed)), budget=budget)
        _received(fleet, body['original'], deadline=deadline, cancel=cancel)
        budget.check()
        return reply
    index, peer = body['index'], body['peer_id']
    require(type(index) is int and 0 <= index < len(job['chunks']) and type(peer) is bytes,
        D.REFUSED_BINDING)
    cut = fleet.reads.cut(deadline=deadline, cancel=cancel)
    cut.current_relays([peer], exact=True)
    request_body = dict(body['original'], kind='native-replay-manifest', index=index)
    raw = fetch(fleet.owner.transport.wire, fleet.owner.transport.signer, request_body,
        spec=job['chunks'][index], peer=peer, budget=budget)
    _received(fleet, body['original'], deadline=deadline, cancel=cancel)
    cut._participant_fences(); cut._check_current(); budget.check()
    return dict(raw=raw)


def fetch(wire, signer, body, *, spec, peer, budget):
    """Existing authenticated relay pool, one original bounded bulk Get."""
    import grpc
    from mesh.participant.rpc import RpcReply
    from mesh.runtime.backbone import dyn_pb2 as P, dyn_pb2_grpc as R
    budget.check()
    raw = cbor.encode(body)
    signed = signer.sign('Get', raw)
    sequence = envelope.open_envelope(signed)['_body']['sequence']
    frame = P.Rpc(signed_rpc_auth=signed, protocol_version=1, body=raw)
    def invoke(client, timeout, cancel):
        budget.check()
        # The pool's ORIGINAL attempt allocation also pays for channel
        # contention. Preserve both cancellation sources before any Get can
        # start; acquiring the shared mutex never buys another RPC timeout.
        attempt = ReadBudget(min(budget.deadline, time.monotonic()+timeout),
            SimpleNamespace(is_set=lambda:bool(cancel and cancel.is_set()) or
                bool(budget.cancel and budget.cancel.is_set())))
        with attempt.locked(wire._lock):
            channel = wire._channels.get(client.endpoint)
            if channel is None:
                from mesh.runtime.backbone.tls import make_grpc_channel
                channel = wire._channels[client.endpoint] = make_grpc_channel(client.endpoint)
        attempt.check()
        call = R.DynBlobStub(channel).Get(frame, timeout=attempt.deadline-time.monotonic())
        result = []
        done = threading.Event()
        def stop_on_cancel():
            while not done.wait(.01):
                if (cancel and cancel.is_set()) or (budget.cancel and budget.cancel.is_set()) or time.monotonic() >= attempt.deadline:
                    call.cancel()
                    return
        watcher = threading.Thread(target=stop_on_cancel, name='native-job-read-cancel', daemon=True)
        watcher.start()
        try:
            for received in call:
                budget.check()
                attempt.check()
                require(not (cancel and cancel.is_set()) and not received.HasField('header') and not result and
                    len(received.payload) == spec['size'] and ids.cid(received.payload) == spec['cid'],
                    D.REFUSED_DIGEST)
                result.append(received.payload)
            try:status = D(int(dict(call.trailing_metadata() or ())['dyn-status']))
            except (KeyError, TypeError, ValueError):
                raise DynError(D.RECORD_REJECTED, 'original native job status is missing or unknown') from None
            require(status == D.OK, status)
            require(len(result) == 1, D.REFUSED_RECEIPT)
            attempt.check()
            return RpcReply(D.OK, 0, result[0])
        except grpc.RpcError:
            raise DynError(D.RETRY_UNAVAILABLE, 'original native job fragment unavailable') from None
        finally:
            done.set()
            call.cancel()
            watcher.join()
    try:
        with wire.scope(deadline=budget.deadline, cancel=budget.cancel, peer_id=peer):
            _, reply = wire._dispatch(invoke, budget_s=max(0, budget.deadline-time.monotonic()),
                attempt_s=min(wire.timeout, max(0, budget.deadline-time.monotonic())), cancel=budget.cancel)
        require(reply.ok, reply.status, refusal_reason=getattr(reply, 'refusal_reason', 0))
        budget.check()
        return reply.body
    finally:
        # A pure immutable read has no unknown mutation to preserve. It may be
        # requested again with a fresh query allocation and the SAME job/CID.
        signer.forget_reply('Get', sequence)


def send_original(fleet, pending, *, peer, ambiguous=False):
    """Reconcile ambiguous transport using one retained frame and deadline."""
    end = cbor.from_f64be(pending['deadline'])
    cancel = fleet.client.endpoint.cancel
    while True:
        if ambiguous and (cancel.is_set() or time.monotonic() >= end):
            raise DynError(D.UNKNOWN_COMMIT, 'original checkpoint frame remains unresolved')
        try:
            reply = fleet.send(pending, peer_id=peer)
            require(reply['status'] != int(D.UNKNOWN_COMMIT), D.UNKNOWN_COMMIT)
            if peer is None and reply['status'] == int(D.RETRY_NOT_LEADER):
                raise DynError(D.RETRY_NOT_LEADER)
            return reply
        except DynError as exc:
            ambiguous = ambiguous or exc.status == D.UNKNOWN_COMMIT
            # A local deadline on a replay attempt cannot settle an earlier
            # transmitted frame. Leave its original handle for reconciliation.
            if ambiguous and exc.status == D.REFUSED_DEADLINE and time.monotonic() >= end:
                raise DynError(D.UNKNOWN_COMMIT, 'original checkpoint frame remains unresolved') from None
            reroute = peer is None and exc.status == D.RETRY_NOT_LEADER
            if not reroute and exc.status not in (D.UNKNOWN_COMMIT, D.RETRY_UNAVAILABLE):raise
            if cancel.is_set() or time.monotonic() >= end:
                if ambiguous:raise DynError(D.UNKNOWN_COMMIT, 'original checkpoint frame remains unresolved') from None
                raise
            # No new prepare, signature, handle, bytes, peer or allocation.
            # The supervisor repeats all current source/fence checks on send.
            cancel.wait(min(.01, max(0, end-time.monotonic())))


def exchange(fleet, body, *, deadline, peer):
    pending = fleet.prepare('DynPublication', 'Ack', body, deadline=deadline)
    reply = send_original(fleet, pending, peer=peer)
    require(reply['status'] == int(D.OK), D(reply['status']))
    result = cbor.decode(reply['body'])
    fleet.retire(pending)
    return result


def _fragment_replies(fleet, pending, peers):
    """Replicate one immutable Put and resolve lost replies using its original handle."""
    try:
        replies = fleet.send_many(pending, peer_ids=peers)
    except DynError as exc:
        if exc.status not in (D.UNKNOWN_COMMIT, D.RETRY_UNAVAILABLE):
            raise
        # No individual replies reached the rank. Each exact-peer send first
        # reads the supervisor's durable outcome for this handle and peer.
        replies = [dict(status=int(exc.status)) for _ in peers]
    require(type(replies) is list and len(replies) == len(peers), D.REFUSED_RECEIPT)
    confirmed = []
    for peer, reply in zip(peers, replies, strict=True):
        status = D(reply['status'])
        if status in (D.UNKNOWN_COMMIT, D.RETRY_UNAVAILABLE):
            reply = send_original(fleet, pending, peer=peer, ambiguous=status == D.UNKNOWN_COMMIT)
        confirmed.append(reply)
    return confirmed


class NativeRelayReplay:
    def __init__(self, producer, selection, fleet, *, scheduled_peer=None):
        from mesh.runtime.fleet_native_recompute_source import NativeReplayProducer
        from mesh.runtime.fleet_native_worker_source import NativeWorkerSelection
        from mesh.runtime.fleet_provider import RankFleetProvider
        require(type(producer) is NativeReplayProducer and type(fleet) is RankFleetProvider
                and fleet.client is producer.client, D.REFUSED_BINDING)
        if scheduled_peer is None:
            require(type(selection) is NativeWorkerSelection and selection.producer is producer, D.REFUSED_BINDING)
        else:
            require(selection is None and type(scheduled_peer) is bytes, D.REFUSED_BINDING)
        self.producer, self.fleet = producer, fleet
        self.manifest = producer.manifest if producer.manifest is not None else producer.prepare()
        self.chunks = [self.manifest[i:i + J.CHUNK_BYTES] for i in range(0, len(self.manifest), J.CHUNK_BYTES)]
        if scheduled_peer is None:
            row = selection.recheck()['worker']
        else:
            # Open the actual election after manifest preparation. resolve()
            # rechecks this producer and the selected public Join on this turn.
            from mesh.runtime.native_scheduled_worker import resolve
            selection = resolve(producer, fleet, scheduled_peer)
            row = selection.original['worker']
        self.selection = selection
        self.deadline = producer.operation.deadline
        from mesh.runtime.fleet_native_faa_backward import job_evidence
        backward = job_evidence(producer, verify_retention=True)
        if producer.operation.numerical.faa_basis:
            backward['faa_bases'] = producer.original['faa_bases']
        self.original = producer.client.request('NativeReplayJobSign', dict(worker_pid=row['participant_id'],
            worker_inc=row['incarnation'], worker_join_certificate=selection.body['join_certificate'],
            sequence=producer.operation.sequence, source=producer.origin['source'], manifest_cid=ids.cid(self.manifest),
            chunks=[dict(cid=ids.cid(raw), size=len(raw)) for raw in self.chunks],
            **({'predecessor':b'' if producer.operation.sequence == 1 else
                dict(sequence=producer.operation.sequence-1,
                    record_cid=ids.cid(producer.origin['predecessor']['raw']))}
                if producer.origin['v'] == 2 else {}),
            **backward, batch=producer.result['batch'], original_deadline=cbor.f64be(self.deadline)), deadline=self.deadline)
        require(type(self.original) is dict and set(self.original) ==
            {'job', 'join_certificate', 'worker_join_certificate'}, D.REFUSED_BINDING)
        signed = J.job(envelope.open_envelope(self.original['job'])['_body'], fleet.run)
        require(all(signed[k] == v for k, v in backward.items()), D.REFUSED_DIGEST)
        J.manifest(self.manifest, signed)
        require(producer.signed_original in (None, self.original), D.PAYLOAD_FORK)
        producer.signed_original = self.original

    def submit(self, *, peer):
        peers = [peer]
        if 'native_fold_round' in self.fleet.run:
            # Final E publication replays the original G input on the elected
            # relay's physical disk. Retain the signed job's exact chunks on
            # the same authenticated recipients as the trained frame.
            from mesh.runtime.fleet_native_initial_publish import publication_peers
            relays = self.fleet.client.request('OwnerRelays', {}, deadline=self.deadline)['relays']
            peers = publication_peers(relays)
            require(peer in peers, D.NOT_IN_RELAY_SET)
        for index, raw in enumerate(self.chunks):
            self.selection.recheck()
            pending = self.fleet.prepare_upload(dict(self.original, kind='native-replay-fragment',
                index=index, raw=raw), deadline=self.deadline)
            if len(peers) == 1:
                replies = [send_original(self.fleet, pending, peer=peer)]
            else:
                replies = _fragment_replies(self.fleet, pending, peers)
            expected = dict(cid=ids.cid(raw))
            for reply in replies:
                require(reply['status'] == int(D.OK), D(reply['status']))
                require(cbor.decode(reply['body']) == expected, D.REFUSED_RECEIPT)
            if len(peers) > 1:
                # All sends and retries have returned. Reopen the live selection
                # once over the complete set before retiring the original handle.
                self.selection.recheck()
            self.fleet.retire(pending, deadline=self.deadline)
        self.selection.recheck()
        result = exchange(self.fleet, dict(self.original, kind='native-replay-submit'), deadline=self.deadline, peer=peer)
        if 'native_training' in self.fleet.run:
            from mesh.runtime.fleet_native_training import precommit
            precommit(self.fleet,self.original,self.producer.operation.numerical,
                self.producer.operation.sequence,deadline=self.deadline,peer=peer)
        if 'native_numerical_work' in self.fleet.run:
            from mesh.runtime.fleet_native_verification import selected
            selected(self.fleet, self.original, deadline=self.deadline, peer=peer, issuing=True)
        return result

    def observed(self, *, peer):
        with self.observation(peer=peer) as signed:
            return signed

    @contextmanager
    def observation(self, *, peer):
        """Bracket the signed reply and its local numerical reads with the live selection."""
        self.selection.recheck()
        result = exchange(self.fleet, dict(self.original, kind='native-replay-observed'),
            deadline=self.deadline, peer=peer)
        require(type(result) is dict and set(result) == {'job', 'observation'} and
            result['job'] == self.original['job'], D.REFUSED_BINDING)
        raw = result['observation']
        require(type(raw) is bytes and bool(raw), D.RETRY_UNAVAILABLE)
        member = M.PARTICIPANT_RECORD.decode(self.selection.original['member'])
        value = J.observation(envelope.verify(J.OBSERVATION, raw, member['node_pubkey']).body, self.original['job'])
        p = self.producer
        require(value['before'] == p.original['before'] and value['after'] == p.result['after'] and
            value['batch_digest'] == p.operation.documents.batch_digest and
            value['actual_tokens'] == p.result['actual_tokens'] and
            value['optimizer_committed'] == p.result['optimizer_committed'], D.REFUSED_DIGEST)
        from mesh.runtime.fleet_native_faa_backward import job_evidence
        expected = job_evidence(p)
        require(all(value.get(k) == v for k, v in expected.items()), D.REFUSED_DIGEST)
        yield raw
        self.selection.recheck()

    def observed_gradients(self, *, peer):
        """Recover the physical gradient leaves named by the independent worker's original signature."""
        require(self.producer.operation.numerical.faa_backward and self.producer.result['optimizer_committed'],
                D.REFUSED_POLICY)
        with self.observation(peer=peer) as signed:
            return self._gradients(signed)

    def _gradients(self, signed):
        from mesh.runtime.fleet_native_faa_backward import read_gradients
        producer, operation = self.producer, self.producer.operation
        journal = operation.numerical
        require(journal.faa_backward and producer.result['optimizer_committed'], D.REFUSED_POLICY)
        observed = envelope.open_envelope(signed)['_body']
        return read_gradients(journal, operation.sequence, deadline=self.deadline,
                              expected_measurement=observed['backward_cid'])

    def observed_faa_inputs(self, *, peer):
        """Read the worker-certified gradients and verify their original numerical basis."""
        from mesh.runtime.fleet_native_faa_basis import observed
        return observed(self, peer=peer)

    def observed_faa_packets(self, *, peer, retain=False):
        from mesh.runtime.fleet_native_faa_basis import observed
        return observed(self, peer=peer, packets=True, retain=retain)

    def checkpoint(self, *, peer):
        """Publish this actual learner operation under its original G result.

        The caller cannot supply checkpoint bytes, another journal, an after
        digest or a fresh deadline. Reauthenticate the worker's original
        observation and G assignment, then publish the complete captured
        learner checkpoint through the existing elected G/relay path.
        This grants no productive work, E/F/FAA or installation permission.
        """
        from mesh.runtime.fleet_native_verification import selected
        from mesh.runtime.fleet_native_checkpoint_publish import publish
        self.producer.recheck()
        result = self.observed(peer=peer)
        # The sender reconciles its SAME original Issue identity. The read
        # route belongs to the worker; no role check is broadened here.
        # G returns the original issue receipt, and refuses a new selection
        # once the external result is present.
        work = selected(self.fleet, self.original, deadline=self.deadline, peer=peer, issuing=True)
        value = publish(self.fleet, self.producer.operation.numerical,
            self.producer.operation.sequence, work, result, deadline=self.deadline, peer=peer, manifest=self.manifest)
        self.producer.recheck()
        return value

    def training(self, *, peer):
        """Bind actual learner observations to the original productive G effect.

        The complete canonical checkpoint must already be in an accepted head.
        Its presence alone earns no credit; the separate G effect repeats all
        original input, numerical, live identity and CAS checks.
        """
        from mesh.runtime.fleet_native_training import sign_numerical, publish
        self.producer.recheck()
        signed = sign_numerical(self.fleet, self.producer.operation.numerical,
            self.producer.operation.sequence, deadline=self.deadline)
        result = publish(self.fleet, self.original, signed, deadline=self.deadline, peer=peer)
        self.producer.recheck()
        return result

    def accepted_training(self):
        from mesh.runtime.fleet_native_training_receipt import confirm
        return confirm(self)


def execute(fleet, *, participant_id, incarnation, sequence, peer, scratch, deadline, resident=None, expected_work=None):
    """Recipient uses its own installed client, fixed factory and private slot."""
    from mesh.runtime.fleet_native_worker_execution import NativeWorkerExecution
    require(not fleet.client.endpoint.cancel.is_set(), D.REVOKED,
        'cancelled native replay cannot prepare another original request')
    journal = None
    if resident is not None:
        from mesh.runtime.fleet_provider import NativeExecution
        require(type(resident) is NativeExecution and resident._numerical is not None and
                resident._numerical.client is fleet.client and resident._numerical.backend is resident._backend
                and resident.inputs.run_object == fleet.run and resident._numerical.verification is not None,
                D.REFUSED_BINDING)
        require(ids.is_cid(expected_work), D.REFUSED_RECEIPT)
        journal = resident._numerical.verification
    original = exchange(fleet, dict(kind='native-replay-inbox', v=2,
        original=dict(participant_id=participant_id, incarnation=incarnation, sequence=sequence)),
        deadline=deadline, peer=peer)
    job = J.job(envelope.open_envelope(original['job'])['_body'], fleet.run)
    require((job['participant_id'], job['incarnation'], job['sequence']) ==
            (participant_id, incarnation, sequence) and
            (job['worker_pid'], job['worker_inc']) ==
            (fleet.client.context['participant_id'], fleet.client.context['incarnation']), D.REFUSED_BINDING)
    remaining = (job['expiry_unix_ms'] - time.time_ns()//1_000_000)/1000
    require(remaining > 0, D.REFUSED_DEADLINE)
    deadline = min(deadline, time.monotonic() + remaining)
    work = None
    if 'native_numerical_work' in fleet.run:
        from mesh.runtime.fleet_native_verification import selected
        work = selected(fleet, original, deadline=deadline, peer=peer, issuing=False)
    budget = ReadBudget(deadline, fleet.client.endpoint.cancel)
    key = ids.cid(work.encode()) if work is not None else None
    if expected_work is not None:
        require(ids.is_cid(expected_work) and expected_work == key, D.REFUSED_RECEIPT,
                'current G authorization differs from the discovered verifier slot')

    def release_signed(signed):
        if journal is not None:
            cert = envelope.open_envelope(original['worker_join_certificate'])['_body']
            require(ids.participant_id(cert['node_pubkey']) == job['worker_pid'], D.REFUSED_AUTH)
            value = J.observation(envelope.verify(J.OBSERVATION, signed, cert['node_pubkey']).body, original['job'])
            journal.signed(key, cbor.encode(value), budget)

    retained = fleet.client.request('NativeReplayObservationRead', dict(original=original), deadline=deadline)
    require(type(retained) is dict and set(retained) == {'signed'} and type(retained['signed']) is bytes,
        D.REFUSED_BINDING)
    if retained['signed']:
        release_signed(retained['signed'])
        exchange(fleet, dict(original, kind='native-replay-result', observation=retained['signed']),
            deadline=deadline, peer=peer)
        if work is not None:
            from mesh.runtime.fleet_native_verification import complete
            complete(fleet, original, work, retained['signed'], deadline=deadline, peer=peer)
        return retained['signed']
    if resident is not None and resident.defer_verification(budget, key):
        # The original G slot and deadline stay live. Let the host finish
        # its existing optimizer window before staging any child operands.
        return None
    received = []
    for index in range(len(job['chunks'])):
        received.append(fleet.client.request('NativeReplayJobRead', dict(original=original,
            index=index, peer_id=peer), deadline=deadline)['raw'])
    raw = b''.join(received)
    inputs = J.manifest(raw, job)
    actual = fleet.client.request('NativeReplayWorkerBatch', dict(original=original), deadline=deadline)
    require(type(actual) is dict and set(actual) == {'raw'} and type(actual['raw']) is bytes and
        0 < len(actual['raw']) <= S.BULK_BYTES, D.REFUSED_BINDING)
    from mesh.runtime.fleet_formats.tensors import unpack
    operands = unpack(actual['raw'])
    require(type(operands) is dict and set(operands) == {'batch', 'documents', 'receipt'} and
        operands['batch'] == inputs['batch'] and operands['documents'] == inputs['documents'],
        D.REFUSED_DIGEST, 'recipient replay must use the original G/corpus/document bytes')
    cached = journal.retained(key, budget) if journal is not None else None
    if cached is None:
        with_job = NativeWorkerExecution(fleet.client, raw, join_certificate=original['join_certificate'],
            scratch=scratch, deadline=deadline, original_job=original)
        try:
            if journal is None:
                value = J.measured(asdict(with_job.run().validate()), original['job'])
            else:
                with budget.locked(resident._operations):
                    with resident.verification_safe_point(budget, verifying=key):
                        journal.claim(key, budget)
                        value = J.measured(asdict(with_job.run().validate()), original['job'])
                    journal.checked(key, cbor.encode(value), budget)
        finally:
            with_job.close()
    else:
        with resident.verification_safe_point(budget):
            value = J.observation(cbor.decode(cached), original['job'])
    current = fleet.client.request('NativeReplayWorkerBatch', dict(original=original), deadline=deadline)
    same_batch(actual, current)
    signed = fleet.client.request('NativeReplayObservationSign', dict(original=original, observation=value),
        deadline=deadline)['signed']
    release_signed(signed)
    exchange(fleet, dict(original, kind='native-replay-result', observation=signed), deadline=deadline, peer=peer)
    if work is not None:
        from mesh.runtime.fleet_native_verification import complete
        complete(fleet, original, work, signed, deadline=deadline, peer=peer)
    return signed


def same_batch(original, current):
    """Permit only a fully reauthenticated successor naming identical inputs."""
    from mesh.runtime.fleet_formats.tensors import unpack
    for value in (original, current):
        require(type(value) is dict and set(value) == {'raw'} and type(value['raw']) is bytes and
            0 < len(value['raw']) <= S.BULK_BYTES, D.REFUSED_BINDING)
    before, after = (unpack(value['raw']) for value in (original, current))
    require(type(before) is dict and type(after) is dict and set(before) == set(after) ==
        {'batch', 'documents', 'receipt'} and before['batch'] == after['batch'] and
        before['documents'] == after['documents'] and type(before['receipt']) is dict and
        type(after['receipt']) is dict and set(before['receipt']) == set(after['receipt']) ==
            {'v', 'batch_id', 'batch_digest', 'input_tokens', 'unmasked_input_positions', 'mask',
             'document_lengths', 'source_head_cid', 'export_cid', 'document_cid', 'grant_cids',
             'completion_source_cids'} and
        all(ids.is_cid(row.get('source_head_cid')) for row in (before['receipt'], after['receipt'])) and
        all(before['receipt'][k] == after['receipt'][k] for k in before['receipt'] if k != 'source_head_cid'),
        D.REFUSED_DIGEST, 'original recipient batch source changed during native replay')
