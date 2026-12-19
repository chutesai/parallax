"""T5's first trained CPU input, from the original complete G batch.

This is a read-only source for FleetAsync. It creates no admission decision,
merge weight, owner fold, publication or install permission. Both the sender
and the current publisher retain their ordinary live CPU owner authorization.
"""
import time

from mesh.control import genesis as G, members as M, schema as S
from mesh.control.services.cpu_ownership import CpuOwnership
from mesh.control.services.cpu_work_batch import key_for, verify_batch
from mesh.participant.backends.cpu import CpuEmbedding
from mesh.runtime import fleet_cpu_state as C
from mesh.runtime.backbone.dyn_handlers.publication import HEAD
from mesh.runtime.backbone.dyn_handlers.trunk import CONTRIBUTION
from mesh.runtime.fleet_async import AsyncSnapshot
from mesh.runtime.fleet_cpu_contribution import decode_payload
from mesh.runtime.join_control_pack import require
from mesh.wire import cbor, envelope, ids
from mesh.wire.status import DynStatus as D


class CpuTrainedAsyncSource:
    """Authenticate immutable numerical evidence and compare its local imports.

    The imported batch authenticates every original G result, grant and full
    Complete receipt. The current E base, source cursor, live member/AuthKey,
    fence, policy and route are compared in the caller's SAME transaction.
    Nothing here upgrades CPU qualification to native hardware eligibility.
    """
    def __init__(self, run_object, *, ownership, fetch):
        require(type(ownership) is CpuOwnership and callable(fetch)
            and S.RUN_OBJECTS.encode(run_object) == ownership.raw, D.REFUSED_POLICY)
        C.seal(run_object)
        self.raw, self.ownership, self.fetch = ownership.raw, ownership, fetch

    def blob(self, cid):
        raw = self.fetch(cid)
        require(type(raw) is bytes and ids.cid(raw) == cid, D.REFUSED_DIGEST)
        require(len(raw) <= S.BULK_BYTES, D.REFUSED_LIMIT)
        return raw

    def keys(self, raw):
        body = CONTRIBUTION.decode(envelope.open_envelope(raw)['body'])
        run = S.RUN_OBJECTS.decode(self.raw)
        require(S.binding_of(body) == S.binding_of(run), D.WRONG_RUN)
        pid, inc = body['participant_id'], body['incarnation']
        key = key_for(pid, inc)
        holder = run['cpu_ownership']['initial_holder']
        return tuple(dict.fromkeys(('genesis', 'route', 'own/0', 'head/0', 'root/aggregation/0', key, 'source/'+key,
            *self.ownership.keys(pid, inc), *self.ownership.keys(holder, 1))))

    def snapshot(self, raw, body, reads, guards):
        from mesh.control.services.planner import OWN
        run = S.RUN_OBJECTS.decode(self.raw)
        require(reads.partition.domain == 'ownership' and reads.partition.partition == '0'
            and reads.partition.run_id == run['run_id'] and guards.p == reads.partition,
            D.REFUSED_BINDING)
        require(CONTRIBUTION.decode(envelope.open_envelope(raw)['body']) == body, D.REFUSED_BINDING)
        for key in self.keys(raw):
            require(reads.partition.key(key) in reads.rows, D.RETRY_UNAVAILABLE,
                'CPU async cut omits an original dependency guard')
            guards.row(key, reads.get(key))
        pid, inc = body['participant_id'], body['incarnation']
        now_ms = time.time_ns()//1_000_000
        self.ownership.authorize(guards, reads, run, pid, inc, now_ms=now_ms)
        holder = run['cpu_ownership']['initial_holder']
        self.ownership.authorize(guards, reads, run, holder, 1, now_ms=now_ms)
        own = reads.decoded('own/0', OWN)
        head = reads.decoded('head/0', HEAD)
        genesis = reads.decoded('genesis', S.GENESIS_INSTALL)
        route = reads.decoded('route', S.ROUTE_RECORD)
        require(own is not None and head is not None and genesis is not None and route is not None,
            D.REFUSED_PREDECESSOR)
        require((own['block'], own['holder_pid'], own['holder_inc'], own['term'], own['state']) ==
                (0, holder, 1, 1, 'ACTIVE') and
            (head['block'], head['term'], head['fold_seq'], head['previous_head_digest']) == (0,1,1,bytes(32)),
            D.REFUSED_PREDECESSOR, 'first CPU trained input requires its exact epoch-1 base')
        require(S.binding_of(genesis) == S.binding_of(run) and genesis['state'] == 'COMPLETE'
            and genesis['run_object_cid'] == route['run_object_cid'] == ids.cid(self.ownership.policy.signed)
            and genesis['route_generation'] == route['route_generation'] == run['route_generation']
            and route['enabled'] and route['ranges'] == [0], D.REFUSED_POLICY)
        # Derive the source key from the original authenticated plan certificate;
        # the policy verifier above rechecks its full live root/CRL closure.
        cluster = S.CLUSTER_GENESIS.decode(self.ownership.policy.cluster_genesis)
        cert = G.CONTROL_SERVICE_CERT.decode(envelope.verify('control-service-cert',
            self.blob(cluster['control_service_cert_cid']),self.ownership.policy.root_pubkey).body_bytes)
        require(cert['lineage_id'] == run['lineage_id'] and 'sign-head' in cert['caps']
            and cert['not_before_unix_ms'] <= now_ms <= cert['not_after_unix_ms'], D.CERT_INVALID)
        key = key_for(pid, inc)
        imported = reads.get(key)
        require(imported is not None, D.RETRY_UNAVAILABLE, 'complete original CPU G batch unavailable')
        batch = verify_batch(imported.value, run=run, fetch=self.blob, control_key=cert['subject_pubkey'])
        cursor = reads.decoded('source/'+key, M.PROJECTION_CURSOR)
        require(cursor is not None and
            (batch['participant_id'], batch['incarnation']) == (pid, inc) and
            (cursor['source_partition'], cursor['source_lineage'], cursor['source_generation'],
             cursor['floor_generation'], cursor['source_revision'], cursor['source_digest'], cursor['dependencies']) ==
            ('0',run['lineage_id'],S.cpu_qualification_steps(run),S.cpu_qualification_steps(run),batch['source_revision'],batch['source_digest'],batch['dependencies']),
            D.REFUSED_PREDECESSOR, 'CPU async original source/cursor/floor differs')
        source_head = S.CONTROL_HEAD.decode(envelope.verify('control-head',
            self.blob(batch['source_head_cid']),cert['subject_pubkey']).body_bytes)
        require(source_head['policy_cid'] == ids.cid(reads.get('policy').value), D.REFUSED_POLICY)
        snapshot = cbor.decode(self.blob(batch['snapshot_cid']))
        bases = [e['row'] for e in snapshot if (e['domain'],e['partition'],e['k']) == ('ownership','0','head/0')]
        require(bases == [reads.get('head/0').value], D.REFUSED_PREDECESSOR)
        member_source = reads.decoded('src/member/'+pid, M.SOURCE_MEMBER)
        member = M.PARTICIPANT_RECORD.decode(self.blob(ids.CID_PREFIX+member_source['source_digest']))
        body = CONTRIBUTION.decode(envelope.verify('trunk-contribution',raw,member['node_pubkey']).body_bytes)
        payload = self.blob(body['payload_cid'])
        require(ids.sha256(payload) == body['payload_digest'], D.REFUSED_DIGEST)
        value,state,candidate,_,norm = decode_payload(payload,run=run,fetch=self.blob)
        require(value['base_head'] == reads.get('head/0').value and
            (body['frag'],body['base_version'],body['version'],body['sequence'],body['staleness']) == (0,1,2,1,0),
            D.REFUSED_PREDECESSOR)
        require(value['range_ids'] == batch['range_ids'] and value['work_cids'] == batch['work_cids']
            and value['completion_cids'] == batch['completion_cids']
            and body['grant_id'] == batch['range_ids'][-1]
            and body['actual_tokens'] == candidate.actual_tokens == batch['productive_unmasked_tokens']
            and candidate.input_tokens == batch['input_tokens'] and candidate.steps == S.cpu_qualification_steps(run),
            D.REFUSED_RECEIPT)
        progress = S.CPU_WORK_PROGRESS.decode(self.blob(batch['progress_cid']))
        first = S.CPU_WORK_RESULT.decode(self.blob(batch['work_cids'][0]))
        initial = CpuEmbedding(run,recipe_raw=self.blob(run['model']['recipe_cid']))
        require(first['before_digest'] == initial.work_digest()
            and progress['state_digest'] == candidate.work_digest() == value['numerical_digest']
            and body['rng_context'] == value['rng_context'] and cbor.from_f64be(body['norm']) == norm,
            D.REFUSED_DIGEST)
        _, components = C.validate(state,run)
        consumed = cbor.encode(head['consumed_vector'])
        require(components['consumed_sequences'] == components['evidence_watermarks'] == consumed,
            D.REFUSED_REPLAY)
        # Full-state/optimizer decoding can take appreciable time. The clock
        # taken before authentication cannot authorize a late source result.
        require(time.time_ns()//1_000_000 <= value['original_deadline_unix_ms'], D.REFUSED_DEADLINE)
        return AsyncSnapshot(binding_bytes=cbor.encode(S.binding_of(run)), packet_digest=ids.sha256(raw),
            head_cid=batch['source_head_cid'], source_vector_cid=batch['source_vector_cid'],
            dependency_vector_cid=batch['dependencies'], policy_cid=ids.cid(reads.get('policy').value),
            participant_pubkey=member['node_pubkey'], participant_id=pid, incarnation=inc,
            frag=0,version=2,base_version=1,base_digest=ids.sha256(value['base_head']),head_version=1,
            grant_id=body['grant_id'],actual_tokens=body['actual_tokens'],capacity_class=member['capacity_class'],
            capability_limits_cid=run['capability_limits'],deadline_unix_ms=value['original_deadline_unix_ms'],
            state_digest=state.state_digest,consumed_vector=consumed,stream_id=pid)
