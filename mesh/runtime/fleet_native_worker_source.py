"""Installed native worker selection against one original accepted head.

The Join certificate is public input, never an authority callback. The real
TrustStore and independent native qualifier authenticate it and every current
member/session/CRL/fence source. Selection creates neither a reservation nor a
numerical-work receipt; physical admission still belongs to the native factory.
"""
from copy import deepcopy

from mesh.control import schema as S
from mesh.control.native_worker_policy import worker
from mesh.identity.owner_capability import CapabilitySubject, verify_data_capability
from mesh.runtime.committed_reads import CommittedReadCut, ReadBudget
from mesh.runtime.join_control_pack import require
from mesh.wire import cbor, envelope, ids
from mesh.wire.status import DynStatus as D


OPERATION = 'NativeReplayWorkerSource'
CONTEXT_OPERATION = 'NativeReplayWorkerContext'
READ_OPERATION = 'NativeReplayWorkerRead'


def _body(body, fields):
    require(type(body) is dict and set(body) == fields and
        ids.is_hex64(body['participant_id']) and type(body['incarnation']) is int and
        body['incarnation'] > 0 and type(body['join_certificate']) is bytes and
        0 < len(body['join_certificate']) <= S.CONTROL_BYTES, D.REFUSED_BINDING)


def _peer(origin, body):
    run, pid, inc = origin._run, body['participant_id'], body['incarnation']
    require(pid != origin.participant_id, D.REFUSED_AUTH,
        'the native worker and original learner must be distinct subjects')
    local = origin.current_participant(origin.participant_id).value
    # A distinct subject needs a distinct real cut. Never change the identity
    # on the learner cut or share a request-scoped subject cache with it.
    remote = CommittedReadCut(origin.keeper, binding=origin.binding,
        participant_id=pid, incarnation=inc, budget=origin.budget,
        cache=origin.cache, fetch=origin._fetch)
    require(remote.head_cid == origin.head_cid and
        S.RUN_OBJECTS.encode(remote._run) == S.RUN_OBJECTS.encode(run), D.HEAD_BELOW_FLOOR)
    member = remote.current_participant(pid).value
    require((member['incarnation'], member['status']) == (inc, 'live'), D.WRONG_INCARNATION)
    require(member['capacity_class'] == local['capacity_class'] and
        member['package_digest'] == local['package_digest'], D.REFUSED_POLICY,
        'cross-class/package native numerical comparison has no authorization on this version')
    caps = S.validate_capability_limits(remote.blob(run['capability_limits']), run)
    from mesh.control.native_capability_policy import subject_row
    measured = subject_row(caps, member['capacity_class'], pid, inc)
    original = subject_row(caps, local['capacity_class'], origin.participant_id, origin.incarnation)
    require(all(measured.get(k) == original.get(k) for k in
        ('execution_recipe_id', 'microbatch_tokens', 'accumulation')), D.REFUSED_POLICY)
    subject = CapabilitySubject(pid, inc, member['node_pubkey'], member['capacity_class'],
        'cuda' if member['capacity_class'] == 'spark-gb10-128' else 'mlx-metal',
        run['model']['shape_cid'], member['package_digest'], measured['hardware_cid'], measured['benchmark_cid'])
    verify_data_capability(remote, trust=remote.keeper.trust, subject=subject,
        join_certificate=body['join_certificate'])
    return remote, member, measured


def _close(fleet, *cuts):
    for cut in cuts:
        cut._participant_fences()
        cut._check_current()
    fleet.learner._check()
    cuts[0].budget.check()
    require(fleet.journal.same_boot, D.UNKNOWN_COMMIT)


def request(fleet, body, *, deadline, cancel):
    from mesh.runtime.fleet_native_grant_reads import read_grant_cut
    _body(body, {'participant_id', 'incarnation', 'join_certificate'})
    require(fleet.journal.same_boot, D.UNKNOWN_COMMIT)
    budget = ReadBudget(deadline, cancel)
    origin = read_grant_cut(fleet, budget, qualify=True)
    run = origin._run
    row = worker(run, body['participant_id'], body['incarnation'])
    require(row['participant_id'] != fleet.learner.pid, D.REFUSED_AUTH,
        'a learner cannot select its own isolated observation as an independent worker')
    remote, member, measured = _peer(origin, body)
    require((member['incarnation'], member['status'], member['capacity_class'], member['package_digest']) ==
        (row['incarnation'], 'live', row['capacity_class'], row['package_digest']), D.REFUSED_PACKAGE)
    # Closing checks run on BOTH identities, under the original unchanged
    # deadline. No source row or result can be accepted after a concurrent head
    # replacement or either participant's revocation.
    _close(fleet, remote, origin)
    result = dict(v=1, worker=deepcopy(row), member=remote.current_participant(row['participant_id']).raw,
        join_certificate=body['join_certificate'], source_head_cid=origin.head_cid,
        run=S.RUN_OBJECTS.encode(run), capability_limits=run['capability_limits'],
        hardware_cid=measured['hardware_cid'], benchmark_cid=measured['benchmark_cid'])
    require(len(cbor.encode(result)) <= S.BULK_BYTES, D.REFUSED_LIMIT)
    for cut in (remote, origin):cut._check_current()
    budget.check()
    return result


def _context(fleet, body, *, deadline, cancel):
    from mesh.runtime.fleet_native_decode import request_scope
    with request_scope(fleet, deadline=deadline, cancel=cancel):
        return _context_parsed(fleet, body, deadline=deadline, cancel=cancel)


def _context_parsed(fleet, body, *, deadline, cancel):
    """Recipient-side current source, bound to exact input job bytes.

    The recipient has its OWN authenticated RankClient and independently
    qualified subject. No learner client, its environment/credentials or its
    observed numerical result is admitted into the worker process.
    """
    from mesh.runtime.fleet_native_grant_reads import read_grant_cut
    from mesh.runtime.fleet_native_registry import inventory
    _body(body, {'participant_id', 'incarnation', 'join_certificate', 'source', 'job_digest'})
    require(ids.is_cid(body['source']) and type(body['job_digest']) is bytes and
        len(body['job_digest']) == 32, D.REFUSED_BINDING)
    require(fleet.journal.same_boot, D.UNKNOWN_COMMIT)
    origin = read_grant_cut(fleet, ReadBudget(deadline, cancel), qualify=True)
    run = origin._run
    require(origin.policy().value['run_status'] == 'TRAINING', D.REFUSED_STATE,
        'native replay execution requires the ordinary training policy')
    row = worker(run, fleet.learner.pid, fleet.learner.inc)
    local = origin.current_participant(fleet.learner.pid)
    require((local.value['capacity_class'], local.value['package_digest']) ==
        (row['capacity_class'], row['package_digest']), D.REFUSED_PACKAGE)
    remote, member, measured = _peer(origin, body)
    entries = inventory(remote.blob(run['native_exports_cid']), run)['exports']
    require(any((e['participant_id'], e['incarnation'], e['capacity_class'], e['cid']) ==
        (body['participant_id'], body['incarnation'], row['capacity_class'], body['source'])
        for e in entries), D.REFUSED_RECEIPT,
        'worker inputs require the original learner in the independently signed initializer inventory')
    # The immutable received initializer must itself match the signed subject,
    # class, shape and recipe, before any worker directory or process exists.
    from mesh.runtime.fleet_native_artifacts import validate_export
    from mesh.runtime.fleet_formats.tensors import unpack
    source = validate_export(unpack(remote.blob(body['source'])), run=run,
        participant_id=body['participant_id'], incarnation=body['incarnation'],
        capacity_class=row['capacity_class'])
    require(source['v'] in (2, 3), D.REFUSED_POLICY)
    result = dict(v=1, worker=deepcopy(row), worker_member=local.raw,
        member=remote.current_participant(body['participant_id']).raw,
        join_certificate=fleet.learner.session.join.reply['join_cert'],
        original=deepcopy(body), source_head_cid=origin.head_cid, run=S.RUN_OBJECTS.encode(run),
        hardware_cid=measured['hardware_cid'], benchmark_cid=measured['benchmark_cid'])
    require(len(cbor.encode(result)) <= S.BULK_BYTES, D.REFUSED_LIMIT)
    _close(fleet, remote, origin)
    return result, origin, remote, source


def context(fleet, body, *, deadline, cancel):
    return _context(fleet, body, deadline=deadline, cancel=cancel)[0]


def read(fleet, body, *, deadline, cancel):
    """Receiver fetches original accepted source slices through its own host.

    No learner-supplied tensor bytes, observed results, paths or staged blobs
    enter this source. Large logical payloads retain their original fragmented
    reader and all its membership/CID/size/offset/deadline checks.
    """
    if type(body) is dict and type(body.get('v')) is int and body['v'] in (3, 4):
        from mesh.runtime.fleet_native_worker_groups import read as grouped
        return grouped(fleet, body, deadline=deadline, cancel=cancel)
    if type(body) is dict and 'v' in body:
        return _checkpoint_read(fleet,body,deadline=deadline,cancel=cancel)
    require(type(body) is dict and set(body) == {'original', 'cid', 'offset'} and
        ids.is_cid(body['cid']) and type(body['offset']) is int, D.REFUSED_BINDING)
    _, origin, remote, source = _context(fleet, body['original'], deadline=deadline, cancel=cancel)
    from mesh.runtime.fleet_native_artifacts import SLICE_BYTES, source_slice
    root, cid, offset = body['original']['source'], body['cid'], body['offset']
    if cid in {root, origin._run['native_exports_cid'], origin._run['capability_limits']}:
        raw = remote.blob(cid)
        require(0 <= offset < len(raw) and offset % SLICE_BYTES == 0, D.REFUSED_BINDING)
        result = dict(cid=cid, offset=offset, size=len(raw), raw=raw[offset:offset + SLICE_BYTES], source=root)
    else:
        result = source_slice(remote, source, dict(source=root, cid=cid, offset=offset))
    _close(fleet, remote, origin)
    return result


def _checkpoint_read(fleet, body, *, deadline, cancel):
    from mesh.runtime.fleet_native_job_transport import _received
    from mesh.control.native_predecessor import accepted
    from mesh.control.native_checkpoint_source import read_manifest, PART_BYTES
    from mesh.runtime.fleet_native_checkpoint_source import part_sizes, read_scope
    require(set(body) == {'v','original','cid'} and type(body['v']) is int and
        body['v'] == 2 and ids.is_cid(body['cid']), D.REFUSED_BINDING)
    job, _, origin, remote, _ = _received(fleet,body['original'],deadline=deadline,cancel=cancel)
    prior = accepted(remote,job)
    require(prior is not None,D.REFUSED_PREDECESSOR)
    from mesh.runtime.fleet_native_worker_checkpoint import reader
    read_part = reader(fleet, body['original'], origin, remote)
    locator, cid = prior['value']['manifest_locator'], body['cid']
    with read_scope():
        sizes = {part:min(PART_BYTES,locator['size']-i*PART_BYTES)
            for i,part in enumerate(locator['parts'])}
        if cid not in sizes:
            raw = read_manifest(locator,read_part,remote.budget.check)
            sizes.update(part_sizes(raw,remote._run,read_part,remote.budget.check))
        require(cid in sizes,D.REFUSED_PREDECESSOR)
        raw = read_part(cid)
        require(type(raw) is bytes and len(raw) == sizes[cid] and ids.cid(raw) == cid,D.REFUSED_DIGEST)
    _close(fleet,remote,origin)
    return dict(v=2,cid=cid,raw=raw,predecessor=ids.cid(prior['raw']))


class NativeWorkerSelection:
    """Retain/recheck the exact original installed selection, never availability.

    The independent worker transport must authenticate this input recipient
    before transmitting any job. This object cannot execute a local learner
    worker, sign a numerical result or authorize productive work by itself.
    """
    def __init__(self, producer, *, participant_id, incarnation, join_certificate):
        from mesh.runtime.fleet_native_recompute_source import NativeReplayProducer
        require(type(producer) is NativeReplayProducer, D.REFUSED_AUTH)
        self.producer = producer
        self.body = dict(participant_id=participant_id, incarnation=incarnation,
            join_certificate=join_certificate)
        self.original = self._read()

    def _read(self):
        producer = self.producer
        producer.recheck()
        result = producer.client.request(OPERATION, self.body, deadline=producer.operation.deadline)
        require(type(result) is dict and set(result) == {'v', 'worker', 'member', 'join_certificate',
            'source_head_cid', 'run', 'capability_limits', 'hardware_cid', 'benchmark_cid'} and
            type(result['v']) is int and result['v'] == 1 and ids.is_cid(result['source_head_cid']) and
            result['run'] == producer.operation.numerical.inputs.run and
            result['join_certificate'] == self.body['join_certificate'], D.REFUSED_BINDING)
        run = S.RUN_OBJECTS.decode(result['run'])
        row = worker(run, self.body['participant_id'], self.body['incarnation'])
        require(result['worker'] == row and result['capability_limits'] == run['capability_limits'] and
            all(ids.is_cid(result[k]) for k in ('hardware_cid', 'benchmark_cid')),
            D.REFUSED_BINDING)
        from mesh.control import members as M
        member = M.PARTICIPANT_RECORD.decode(result['member'])
        require((member['participant_id'], member['incarnation'], member['package_digest'],
            member['capacity_class'], member['status']) == (row['participant_id'], row['incarnation'],
                row['package_digest'], producer.name, 'live'), D.REFUSED_BINDING)
        # MAC authenticates the supervisor decision. Repeat the public
        # certificate's structural identity before retaining it as transport
        # input; the supervisor above already verified its chain/current CRL.
        certificate = envelope.open_envelope(result['join_certificate'])['_body']
        require((certificate['participant_id'], certificate['incarnation'], certificate['node_pubkey']) ==
            (row['participant_id'], row['incarnation'], member['node_pubkey']), D.REFUSED_BINDING)
        producer.budget.check()
        return result

    def recheck(self):
        current = self._read()
        require(all(current[k] == self.original[k] for k in self.original if k != 'source_head_cid'),
            D.HEAD_BELOW_FLOOR, 'native worker selection cannot replace its original identity or source')
        return current
