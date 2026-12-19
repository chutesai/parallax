"""Installed recipient reads of E's original native fold input closure.

The original generation MAC, RpcAuth, relay pool and bulk Get carry bytes.
No fold certificate, result signature, assignment or publication is issued.
The separately signed training WORK certificate cannot authorize a fold.
"""
from copy import deepcopy
import threading
import time
from types import SimpleNamespace

from mesh.control import schema as S
from mesh.runtime.committed_reads import ReadBudget
from mesh.runtime.fleet_native_decode import scoped
from mesh.runtime.join_control_pack import require
from mesh.wire import cbor, envelope, ids
from mesh.wire.status import DynError, DynStatus as D


OPERATION = 'NativeFoldSourceRead'


@scoped
def request(fleet, body, *, deadline, cancel):
    from mesh.runtime.native_fold_source import validate
    from mesh.runtime.fleet_native_fold_query import received
    require(type(body) is dict and set(body) == {'request', 'peer_id'}, D.REFUSED_BINDING)
    query, peer = body['request'], body['peer_id']
    validate(query, bulk=True)
    require(type(peer) is bytes, D.REFUSED_BINDING)
    budget = ReadBudget(deadline, cancel)
    job, origin, remote = received(fleet, query, budget)
    require(origin.head_cid == remote.head_cid == query['source_head_cid'], D.HEAD_BELOW_FLOOR)
    origin.current_relays([peer], exact=True)
    raw = _fetch(fleet.owner.transport, query, peer=peer, budget=budget)
    received(fleet, query, budget)
    for cut in (origin, remote):
        cut._participant_fences(); cut._check_current()
    require(time.time_ns()//1_000_000 < job['expiry_unix_ms'], D.REFUSED_DEADLINE)
    budget.check()
    return dict(raw=raw)


def _fetch(transport, body, *, peer, budget):
    """One CID-checked frame on the original bulk plane, with bounded IO."""
    import grpc
    from mesh.participant.rpc import RpcReply
    from mesh.runtime.backbone import dyn_pb2 as P, dyn_pb2_grpc as R
    from mesh.runtime.fleet_native_recompute_worker import MAX_OBJECT
    wire, signer = transport.wire, transport.signer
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
        result, done = [], threading.Event()
        def stop():
            while not done.wait(.01):
                if (cancel and cancel.is_set()) or (budget.cancel and budget.cancel.is_set()) or \
                        time.monotonic() >= attempt.deadline:
                    call.cancel(); return
        watcher = threading.Thread(target=stop, name='native-fold-read-cancel', daemon=True)
        watcher.start()
        try:
            for received in call:
                budget.check()
                attempt.check()
                require(not (cancel and cancel.is_set()) and not received.HasField('header') and not result and
                    0 < len(received.payload) <= MAX_OBJECT,
                    D.REFUSED_DIGEST)
                if 'cid' in body:require(ids.cid(received.payload) == body['cid'], D.REFUSED_DIGEST)
                elif body.get('layout') == 'manifest-index-v1':_index(received.payload, body['root'])
                elif body.get('layout') in ('manifest-resident-v1','manifest-window-v1'):
                    _resident_rows(received.payload, body)
                elif 'layout' in body:_manifest_prefix(received.payload, body['root'])
                else:_group(received.payload, body)
                result.append(received.payload)
            try:status = D(int(dict(call.trailing_metadata() or ())['dyn-status']))
            except (KeyError, TypeError, ValueError):
                raise DynError(D.RECORD_REJECTED, 'native fold input status absent or unknown') from None
            require(status == D.OK, status)
            require(len(result) == 1, D.REFUSED_RECEIPT)
            attempt.check()
            return RpcReply(D.OK, 0, result[0])
        except grpc.RpcError:
            raise DynError(D.RETRY_UNAVAILABLE, 'native fold input unavailable') from None
        finally:
            done.set(); call.cancel(); watcher.join()
    try:
        with wire.scope(deadline=budget.deadline, cancel=budget.cancel, peer_id=peer):
            _, reply = wire._dispatch(invoke, budget_s=max(0, budget.deadline-time.monotonic()),
                attempt_s=min(wire.timeout, max(0, budget.deadline-time.monotonic())), cancel=budget.cancel)
        require(reply.ok, reply.status, refusal_reason=getattr(reply, 'refusal_reason', 0))
        budget.check()
        return reply.body
    finally:signer.forget_reply('Get', sequence)


def _group(raw, body):
    require(type(raw) is bytes and len(raw) <= S.BULK_BYTES, D.REFUSED_LIMIT)
    value = cbor.decode(raw)
    require(type(value) is dict and set(value) == {'v', 'source', 'parts'} and
        type(value['v']) is int and value['v'] == 1 and value['source'] == body['root'] and
        type(value['parts']) is list and 0 < len(value['parts']) <= len(body['cids']), D.REFUSED_BINDING)
    return _checked_parts(value['parts'], body['cids'])


def _checked_parts(parts, expected):
    from mesh.runtime.fleet_native_fold_transport import PART_BYTES
    require(type(parts) is list and len(parts) <= len(expected), D.REFUSED_BINDING)
    for cid, row in zip(expected, parts):
        require(type(row) is dict and set(row) == {'cid', 'raw'} and row['cid'] == cid and
            type(row['raw']) is bytes and 0 < len(row['raw']) <= PART_BYTES and
            ids.cid(row['raw']) == cid, D.REFUSED_DIGEST)
    return {row['cid']:row['raw'] for row in parts}


def _resident_rows(raw, query):
    from mesh.runtime.fleet_native_fold_transport import PART_BYTES
    require(type(raw) is bytes and 0 < len(raw) <= S.BULK_BYTES, D.REFUSED_LIMIT)
    value = cbor.decode(raw)
    require(type(value) is dict and set(value) == {'v', 'source', 'parts'} and type(value['v']) is int
            and value['v'] == 1 and value['source'] == query['root'] and type(value['parts']) is list
            and 0 < len(value['parts']) <= len(query['cids']), D.REFUSED_BINDING)
    expected = query['cids']
    if query.get('layout') == 'manifest-window-v1':
        returned = [part.get('cid') if type(part) is dict else None for part in value['parts']]
        require(all(ids.is_cid(cid) for cid in returned) and returned[0] == expected[0]
                and returned == [cid for cid in expected if cid in returned], D.REFUSED_BINDING)
        expected = returned
    for cid, part in zip(expected, value['parts']):
        if cid in query['resident']:
            require(type(part) is dict and set(part) == {'cid', 'size'} and part['cid'] == cid
                    and type(part['size']) is int and 0 < part['size'] <= PART_BYTES, D.REFUSED_DIGEST)
        else:
            _checked_parts([part], [cid])
    return value['parts']


def _manifest_prefix(raw, root):
    from mesh.runtime.fleet_formats.tensors import unpack
    from mesh.runtime.fleet_native_fold_transport import transfer_order
    require(type(raw) is bytes and 0 < len(raw) <= S.BULK_BYTES, D.REFUSED_LIMIT)
    value = cbor.decode(raw)
    require(type(value) is dict and set(value) == {'v','source','manifest','parts'} and
        type(value['v']) is int and value['v'] == 1 and value['source'] == root and
        type(value['manifest']) is bytes and ids.cid(value['manifest']) == root, D.REFUSED_DIGEST)
    order = transfer_order(unpack(value['manifest']))
    return value['manifest'], order, _checked_parts(value['parts'], order[:32])


def _index(raw, root):
    from mesh.runtime.fleet_native_fold_transport import MAX_OBJECT, PART_BYTES
    require(type(raw) is bytes and 0 < len(raw) <= S.CONTROL_BYTES, D.REFUSED_LIMIT)
    value = cbor.decode(raw)
    require(type(value) is dict and set(value) == {'v','root','size','parts'} and
            type(value['v']) is int and value['v'] == 1 and value['root'] == root and
            type(value['size']) is int and S.BULK_BYTES < value['size'] <= MAX_OBJECT and
            type(value['parts']) is list and len(value['parts']) == (value['size']+PART_BYTES-1)//PART_BYTES
            and all(ids.is_cid(cid) for cid in value['parts']), D.REFUSED_BINDING)
    return value


def _read_manifest(header, fetch, check):
    from mesh.runtime.fleet_native_fold_transport import PART_BYTES
    check()
    doc = _index(fetch(dict(layout='manifest-index-v1')), header['root'])
    require(doc['size'] == header['size'], D.REFUSED_DIGEST)
    parts = []
    for index, cid in enumerate(doc['parts']):
        check()
        part = fetch(dict(layout='manifest-part-v1', index=index, cid=cid))
        require(type(part) is bytes and len(part) == min(PART_BYTES, doc['size']-index*PART_BYTES)
                and ids.cid(part) == cid, D.REFUSED_DIGEST)
        parts.append(part)
    raw = b''.join(parts)
    require(ids.cid(raw) == header['root'], D.REFUSED_DIGEST)
    check()
    return raw


class RankNativeFoldSource:
    """Retain one elected input root; every fragment repeats original checks."""
    def __init__(self, fleet, original, *, block, packet, activation_step=None, update_id=None, deadline, peer,
                 relay_candidates=None):
        from mesh.runtime.fleet_provider import RankFleetProvider
        from mesh.runtime.fleet_native_fold_transport import decode
        from mesh.runtime.native_fold_source import validate
        from mesh.runtime.fleet_native_recompute_worker import MAX_OBJECT
        require(type(fleet) is RankFleetProvider, D.REFUSED_BINDING)
        self.fleet = fleet
        self.budget = ReadBudget(deadline, fleet.client.endpoint.cancel)
        from mesh.control import native_replay_job as J
        from mesh.control.native_worker_policy import worker
        from mesh.runtime.fleet_native_recompute_worker import CONTROLLER_MEMORY
        self.body = dict(kind='native-trained-set', original=deepcopy(original), block=block, packet=packet)
        if 'native_fold_round' in fleet.run:
            require(activation_step is None and update_id is None, D.REFUSED_BINDING)
            self.body['v'] = 3
        else:
            self.body.update(v=2, activation_step=activation_step, update_id=update_id)
        validate(self.body)
        row = worker(fleet.run, fleet.client.context['participant_id'], fleet.client.context['incarnation'])
        self._expiry = J.job(envelope.open_envelope(original['job'])['_body'], fleet.run)['expiry_unix_ms']
        from mesh.runtime.fleet_native_fold_query import elected_context
        candidates = (peer,) if relay_candidates is None else relay_candidates
        require(type(candidates) is tuple and candidates and candidates[0] == peer, D.REFUSED_BINDING)
        self.peer, self.header = elected_context(fleet, self.body, candidates, self.budget)
        require(type(self.header) is dict and set(self.header) == {'v', 'root', 'size', 'source_head_cid'} and
            type(self.header['v']) is int and self.header['v'] == 1 and
            all(ids.is_cid(self.header[k]) for k in ('root', 'source_head_cid')) and
            type(self.header['size']) is int and 0 < self.header['size'] <= MAX_OBJECT, D.REFUSED_BINDING)
        self._declared = {self.header['root']}
        self._parts = {}
        if self.body['v'] == 3 and self.header['size']+256 <= S.BULK_BYTES:
            self.budget.check()
            require(time.time_ns()//1_000_000 < self._expiry, D.REFUSED_DEADLINE)
            query = dict(self.body, kind='native-replay-manifest', root=self.header['root'],
                source_head_cid=self.header['source_head_cid'], layout='manifest-prefix-v1')
            response = fleet.client.request(OPERATION, dict(request=query, peer_id=self.peer), deadline=deadline)
            require(type(response) is dict and set(response) == {'raw'}, D.REFUSED_BINDING)
            self.manifest, self._objects, self._parts = _manifest_prefix(response['raw'], self.header['root'])
            self.budget.check()
        else:
            from mesh.runtime.fleet_formats.tensors import unpack
            from mesh.runtime.fleet_native_fold_transport import transfer_order
            self.manifest = self.read(self.header['root'])
            self._objects = transfer_order(unpack(self.manifest))
        require(len(self.manifest) == self.header['size'], D.REFUSED_DIGEST)
        self._declared.update(self._objects)
        self._positions = {cid:i for i, cid in enumerate(self._objects)}
        self.inputs, self.replay = decode(self.manifest, read=self.read, boundary=self.budget.check,
            max_input_bytes=min(row['max_scratch_bytes'], row['max_memory_bytes']-CONTROLLER_MEMORY))
        require(self.inputs.packet == packet and self.inputs.run == S.RUN_OBJECTS.encode(fleet.run), D.REFUSED_BINDING)
        if self.body['v'] == 2:
            require(self.inputs.activation_step == activation_step and self.inputs.update_id == update_id,
                D.REFUSED_BINDING)
        self.check()
        # These fields contain only immutable decoded operands. The worker
        # rechecks the elected source at dispatch and reads its files through
        # fresh authenticated bulk requests under the original job budget.
        self._preflight = (self.manifest, self.inputs, self.replay['capacity_class'])

    def validated_inputs(self, manifest, *, capacity_class, limit):
        original, inputs, capacity = self._preflight
        require(manifest == original == self.manifest and inputs is self.inputs and capacity == capacity_class,
                D.REFUSED_BINDING)
        from mesh.runtime.fleet_formats.tensors import unpack
        inventory = unpack(original)
        total = len(original)+inventory['trained']['size']+inventory['replay']['size']
        total += sum(row['size'] for _,row in inventory['evidence'])
        require(total <= limit, D.REFUSED_LIMIT)
        return inputs, inventory

    def resident_inputs(self):
        """Index the last verified input frame and the decoded owner and evidence bytes."""
        from mesh.runtime.fleet_native_fold_transport import PART_BYTES
        from mesh.runtime.fleet_formats.tensors import unpack
        inventory = unpack(self.manifest)
        entries = [(inventory['trained'], self.inputs.trained)]
        evidence = dict(self.inputs.evidence)
        entries.extend((descriptor, evidence[key]) for key, descriptor in inventory['evidence'])
        # This frame may contain additional original replay objects after
        # the last evidence item. The elected relay still reads each part
        # under its live guards, and batch() checks the resident bytes and
        # the size the peer measured before passing them to the worker.
        views = {cid: memoryview(raw) for cid, raw in self._parts.items()}
        for descriptor, raw in entries:
            view = memoryview(raw)
            for i, cid in enumerate(descriptor['parts']):
                views[cid] = view[i*PART_BYTES:(i+1)*PART_BYTES]
        return views

    def batch(self, cids, *, resident=None, fill=False):
        """Read one bounded reply from the original peer with a live check on every returned part."""
        self.budget.check()
        require(time.time_ns()//1_000_000 < self._expiry, D.REFUSED_DEADLINE)
        require(type(cids) is list and 0 < len(cids) <= 32 and len(set(cids)) == len(cids)
                and all(cid in self._positions for cid in cids), D.REFUSED_BINDING)
        query = dict(self.body,kind='native-replay-manifest',source_head_cid=self.header['source_head_cid'],
                     root=self.header['root'],cids=cids)
        known = [cid for cid in cids if resident is not None and cid in resident]
        if fill:
            require(self.body['v'] == 3, D.REFUSED_BINDING)
            query.update(layout='manifest-window-v1', resident=known)
        elif known and self.body['v'] == 3:
            query.update(layout='manifest-resident-v1', resident=known)
        result = self.fleet.client.request(OPERATION,dict(request=query,peer_id=self.peer),deadline=self.budget.deadline)
        require(type(result) is dict and set(result) == {'raw'}, D.REFUSED_BINDING)
        if 'resident' in query:
            rows = {}
            for part in _resident_rows(result['raw'], query):
                cid = part['cid']
                view = resident[cid] if cid in known else part['raw']
                if cid in known:
                    require(len(view) == part['size'] and ids.cid(bytes(view)) == cid, D.REFUSED_DIGEST)
                rows[cid] = view
        else:
            rows = _group(result['raw'],query)
        self.budget.check()
        return rows

    def check(self):
        from mesh.runtime.fleet_native_fold_query import context
        self.budget.check()
        require(context(self.fleet, self.body, deadline=self.budget.deadline, peer=self.peer) == self.header,
            D.HEAD_BELOW_FLOOR)
        self.budget.check()

    def observe(self, *, scratch):
        """Compute an isolated observation; original fold authority is separate."""
        from mesh.runtime.fleet_native_fold_execution import NativeFoldWorkerExecution
        execution = NativeFoldWorkerExecution(self, scratch=scratch)
        try:return execution.run()
        finally:execution.close()

    def attest(self, *, scratch):
        """Submit the fixed verifier's complete readback on its authenticated rank channel."""
        from mesh.runtime.fleet_native_fold_observation import MAX_RECORD, OPERATION, READ, RECORD, measured
        require(self.body['v'] == 3 and self.fleet.run.get('native_initialization', {}).get('v') == 3,
                D.REFUSED_POLICY)
        body = dict(request=self.body, peer_id=self.peer)
        def response(op, request):
            reply = self.fleet.client.request(op, request, deadline=self.budget.deadline)
            require(type(reply) is dict and set(reply) == {'signed', 'pubkey'} and
                    type(reply['pubkey']) is bytes and len(reply['pubkey']) == 32 and
                    ids.participant_id(reply['pubkey']) == self.fleet.client.context['participant_id'] and
                    type(reply['signed']) is bytes, D.REFUSED_AUTH)
            if reply['signed']:
                value = envelope.verify(RECORD, reply['signed'], reply['pubkey'], max_size=MAX_RECORD).body
                require(value['input_root'] == self.header['root'] and value['source_head_cid'] ==
                        self.header['source_head_cid'] and value['packet_cid'] == ids.cid(self.body['packet'])
                        and ids.is_cid(value['assignment_cid']) and value['verifier_inc'] ==
                        self.fleet.client.context['incarnation'], D.REFUSED_BINDING)
            return reply['signed']
        signed = response(READ, body)
        if not signed:
            result = self.observe(scratch=scratch)
            self.check()
            from mesh.runtime import fleet_state_pages as pages
            model, objects = pages.prepare(result.state.to_bytes(), run_object=self.fleet.run,
                                           block=self.body['block'], term=1, fold_seq=2)
            from mesh.runtime.fleet_native_pages import stage_fold_pages
            stage_fold_pages(self.fleet, model, objects, self.budget)
            signed = response(OPERATION, dict(body, measurement=measured(self, result), model=model))
            require(bool(signed), D.REFUSED_RECEIPT)
        self.check()
        return signed

    def candidate(self, candidate_inputs, *, scratch):
        """Compare a fixed independent observation with the original W6 source.

        The full elected assignment/execution authenticators remain mandatory;
        this method signs nothing and cannot open ordinary TrainerMounts.
        """
        from mesh.runtime.fleet_native_fold_candidate import preflight, compare
        original = preflight(self, candidate_inputs)
        observed = self.observe(scratch=scratch)
        raw = compare(self, candidate_inputs, observed)
        require(raw == original, D.PAYLOAD_FORK)
        return raw

    def read(self, cid):
        self.budget.check()
        require(time.time_ns()//1_000_000 < self._expiry, D.REFUSED_DEADLINE)
        require(ids.is_cid(cid) and cid in self._declared, D.REFUSED_BINDING)
        if cid in self._parts:
            require(ids.cid(self._parts[cid]) == cid, D.REFUSED_DIGEST)
            return self._parts[cid]
        query = dict(self.body, kind='native-replay-manifest', root=self.header['root'],
            source_head_cid=self.header['source_head_cid'])
        if cid == self.header['root'] and self.body['v'] == 3 and self.header['size'] > S.BULK_BYTES:
            def fetch(selector):
                result = self.fleet.client.request(OPERATION, dict(request=dict(query, **selector),
                    peer_id=self.peer), deadline=self.budget.deadline)
                require(type(result) is dict and set(result) == {'raw'}, D.REFUSED_BINDING)
                return result['raw']
            def current():
                self.budget.check()
                require(time.time_ns()//1_000_000 < self._expiry, D.REFUSED_DEADLINE)
            return _read_manifest(self.header, fetch, current)
        if cid == self.header['root']:query['cid'] = cid
        else:query['cids'] = list(self._objects[self._positions[cid]:self._positions[cid]+32])
        result = self.fleet.client.request(OPERATION, dict(request=query, peer_id=self.peer),
            deadline=self.budget.deadline)
        require(type(result) is dict and set(result) == {'raw'} and type(result['raw']) is bytes and
            0 < len(result['raw']) <= S.BULK_BYTES, D.REFUSED_DIGEST)
        if 'cids' in query:
            self._parts = _group(result['raw'], query)
            raw = self._parts[cid]
        else:
            raw = result['raw']
            require(ids.cid(raw) == cid, D.REFUSED_DIGEST)
        self.budget.check()
        return raw
