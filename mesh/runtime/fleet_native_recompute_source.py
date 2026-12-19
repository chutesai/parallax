"""Installed original-source preparation for independent native replay.

This is a pure input reader and a local numerical observer. It creates no work
receipt, productive import, qualification, probation or E/F/FAA authority.
The child receives only the independently accepted initializer and original
input/rate operands; never the learner's observed numerical result.
"""
from dataclasses import asdict
from types import SimpleNamespace

from mesh.control import schema as S
from mesh.runtime.committed_reads import ReadBudget
from mesh.runtime.fleet_formats.tensors import TypedDecodeCache, pack, unpacking_scope
from mesh.control.native_faa_paging import round_history
from mesh.runtime.join_control_pack import require
from mesh.runtime.fleet_native_decode import scoped
from mesh.wire import cbor, ids
from mesh.wire.status import DynStatus as D


OPERATION = 'NativeRecomputeSource'


def owner_composer(member, owner, *, run=None):
    from mesh.control.members import validate_part
    validate_part(member)
    require((member['participant_id'], member['incarnation'], member['status'], member['composer_count']) ==
            (owner['holder_pid'], owner['holder_inc'], 'live', 1)
            and not member.get('pending_revoke_id'), D.REFUSED_AUTH,
            'native owner requires its live one-rank member allocation')
    max_composers = S.native_max_nodes(run) if run is not None else 128
    require(member['composer_base'] < max_composers, D.REFUSED_CAPACITY,
            'native owner composer falls outside the signed composer layout')
    return (member['composer_base'],)


def assignment_for(cut):
    """Original full current native roster; shared by the producer and G."""
    from mesh.runtime.fleet_native_handoff import geometry
    from mesh.runtime.owner_assignment import BlockAssignment
    from mesh.runtime.committed_reads import CommittedReadCut
    require(type(cut) is CommittedReadCut, D.REFUSED_AUTH)
    run = cut._run
    g = geometry(run)
    is_v2 = run.get('native_owner_layout') == S.NATIVE_OWNER_LAYOUT_V2
    active_set = set(S.active_owner_blocks(run))
    own_rows, revision, composers = [], None, {}
    for block, source in cut.ownership_rows(g.blocks):
        row = source.value
        require(revision is None or source.proof.revision == revision, D.REFUSED_PREDECESSOR)
        revision = source.proof.revision
        if is_v2 and block not in active_set:
            require(row['state'] == 'FROZEN' and row.get('reason') == 'no-capacity'
                    and row['holder_pid'] == '' and row['holder_inc'] == 0, D.REFUSED_PREDECESSOR)
            own_rows.append(row)
            continue
        require(row['state'] == 'ACTIVE', D.REFUSED_PREDECESSOR)
        own_rows.append(row)
        subject = row['holder_pid'], row['holder_inc']
        member = cut.current_participant(subject[0]).value
        composers[subject] = owner_composer(member, row, run=run)
    if is_v2:
        require(1 <= len(composers) <= S.native_max_nodes(run), D.REFUSED_CAPACITY,
            'native replay requires at least one admitted owner')
    else:
        require(len(composers) == 128, D.REFUSED_CAPACITY,
            'native replay retains the complete original 128-owner roster')
    assignment = BlockAssignment.create(binding=cut.binding, revision=revision, geometry=g,
        own_rows=own_rows, composers=composers)
    require(len(assignment.blocks_for(cut.participant_id, cut.incarnation)) == 1, D.REFUSED_CAPACITY)
    return assignment


@scoped
def request(fleet, body, *, deadline, cancel):
    from mesh.runtime.fleet_native_grant_reads import read_grant_cut
    from mesh.runtime.fleet_native_artifacts import SupervisorNativeArtifacts
    from mesh.runtime.fleet_native_window import reader_for, qualified_owner
    from mesh.control.native_predecessor import enabled, names
    chained = enabled(fleet.learner.run_object)
    issued = type(body) is dict and set(body) == {'v','sequence','assignment','original'}
    retaining = issued or type(body) is dict and set(body) == {'v','sequence','assignment'}
    if retaining:
        from mesh.control.native_training_policy import CONTRIBUTION_POLICIES,validate as training
        require(type(body['v']) is int and body['v'] == (4 if issued else 3) and chained and
            training(fleet.learner.run_object) in CONTRIBUTION_POLICIES and type(body['assignment']) is bytes and
            0 < len(body['assignment']) <= S.CONTROL_BYTES,D.REFUSED_POLICY)
    require(type(body) is dict and (body == {} or chained and (set(body) == {'sequence'} or retaining) and
        type(body['sequence']) is int and 0 < body['sequence'] <=
        fleet.learner.run_object['replay_window_keys']),D.REFUSED_BINDING)
    sequence = body.get('sequence',1)
    require(fleet.journal.same_boot,D.UNKNOWN_COMMIT)
    budget = ReadBudget(deadline,cancel)
    cut = read_grant_cut(fleet, budget, qualify=True)
    run = cut._run
    from mesh.control.native_replay_policy import validate
    validate(run)
    reader = reader_for(fleet,cut)
    require(qualified_owner(reader) is True,D.REFUSED_CAPACITY,
        'current replay constructor requires its original complete native owner')
    cid,_,_ = SupervisorNativeArtifacts(fleet)._source(cut)
    assignment = assignment_for(cut)
    caps,registry = (cut.blob(run[key]) for key in ('capability_limits','native_exports_cid'))
    S.validate_capability_limits(caps,run)
    from mesh.runtime.fleet_native_registry import inventory
    inventory(registry,run)
    result = dict(v=1,source=cid,assignment=assignment.to_bytes(),
        capability_limits=caps,registry=registry,source_head_cid=cut.head_cid)
    if chained:
        result.update(v=2,predecessor=b'')
        from mesh.runtime import fleet_native_opening_numerical as opening
        if sequence == 1 and opening.enabled(run):
            result['opening_head'] = opening.head(cut, fleet.learner.pid, fleet.learner.inc).raw
        if sequence > 1:
            from mesh.control.native_checkpoint_source import source
            keys = names(fleet.learner.pid,fleet.learner.inc,sequence-1)
            rows = {k:raw for (d,p,k),raw in cut._rows.items() if (d,p) == ('grants','0')}
            source(rows,run,participant_id=fleet.learner.pid,incarnation=fleet.learner.inc,sequence=sequence-1)
            result['predecessor'] = dict(raw=rows[keys[0]],receipts={k:rows[k] for k in keys[1:]})
    if retaining:
        from mesh.runtime.fleet_native_original_assignment import retained
        require(not issued or type(body['original']) is dict, D.REFUSED_BINDING)
        result.update(v=body['v'], **retained(cut, body['assignment'], assignment, sequence=sequence,
                                             signed_original=body.get('original')))
    require(len(pack(result)) <= S.BULK_BYTES,D.REFUSED_LIMIT)
    cut._participant_fences(); cut._check_current(); fleet.learner._check(); budget.check()
    require(fleet.journal.same_boot,D.UNKNOWN_COMMIT)
    return result


class NativeReplayProducer:
    """Compose actual installed sources, then compare separate-process readback.

    V1 starts only from the independently accepted initializer. The separate
    signed WORK v2 path reads each later complete predecessor through the
    original installed G checkpoint source. A local numerical observation
    cannot certify or replace that predecessor.
    """
    def __init__(self, operation, *, prepare=False):
        from mesh.runtime.fleet_native_replay_inputs import NativeReplayOperation
        require(type(operation) is NativeReplayOperation,D.REFUSED_AUTH)
        self.operation = operation
        self.client = operation.numerical.client
        self.budget = ReadBudget(operation.deadline,self.client.endpoint.cancel)
        self._checkpoint_metadata = TypedDecodeCache()
        self.signed_original = None
        self.origin = self._origin()
        self._retaining_assignment = False
        self.original = cbor.decode(operation.before)
        self.result = cbor.decode(operation.after)
        self.name = self.original['class_source']['binding']['capacity_class']
        require(self.origin['source'] == cbor.decode(operation.receipt)['export_cid'],D.REFUSED_RECEIPT)
        self.manifest = self.objects = None
        if prepare:
            # Preparation verifies the local checkpoint against its live G/N
            # predecessor before and after reading any job inputs.
            self.prepare()
        else:
            self._predecessor()

    def recover_assignment(self, original, signed_original):
        """Restore only the roster proved by the original G checkpoint and current owners."""
        require(type(original) is bytes, D.REFUSED_BINDING)
        self.signed_original = signed_original
        if original == self.origin['assignment']:
            return
        current = self._origin(retained=True, assignment=original)
        require(all(current[k] == self.origin[k] for k in ('source', 'capability_limits',
            'registry', 'predecessor')) and current.get('opening_head') == self.origin.get('opening_head'),
            D.REFUSED_PREDECESSOR)
        self.origin = dict(self.origin, assignment=original)
        self._retaining_assignment = True

    def _predecessor(self, *, capture=None):
        """Refuse a local numerical fork before exporting/signing its input.

        The isolated fixed factory still restores the complete predecessor
        independently. This early check binds the original learner journal to
        that SAME accepted G observation; a valid local archive is insufficient.
        """
        if self.origin['v'] != 2 or self.operation.sequence == 1:
            return
        from mesh.control.native_checkpoint_source import source
        from mesh.control.native_predecessor import names
        run = S.RUN_OBJECTS.decode(self.operation.numerical.inputs.run)
        pid, inc = (self.client.context[k] for k in ('participant_id','incarnation'))
        prior = self.origin['predecessor']
        keys = names(pid,inc,self.operation.sequence-1)
        checkpoint, observed = source({keys[0]:prior['raw'],**prior['receipts']},run,
            participant_id=pid,incarnation=inc,sequence=self.operation.sequence-1)
        if round_history(run):
            from mesh.runtime.fleet_native_faa_transition import verify_rank
            with unpacking_scope(shared=self._checkpoint_metadata):
                verify_rank(self, run, checkpoint, observed, capture=capture)
            return
        require(observed['after'] == self.original['before'],D.REFUSED_PREDECESSOR,
            'original learner readback differs from its accepted G predecessor')

    def _origin(self, *, retained=False, assignment=None):
        self.budget.check()
        from mesh.control.native_predecessor import enabled
        run = S.RUN_OBJECTS.decode(self.operation.numerical.inputs.run)
        chained = enabled(run)
        if retained and assignment is None:
            assignment = self.origin['assignment']
        body = (dict(v=3,sequence=self.operation.sequence,assignment=assignment) if retained else
            dict(sequence=self.operation.sequence) if chained else {})
        issued = retained and self.signed_original is not None
        if issued:
            body.update(v=4, original=self.signed_original)
        proof = 'original_issue_cid' if issued else 'original_checkpoint_cid'
        value = self.client.request(OPERATION,body,
            deadline=self.operation.deadline)
        from mesh.runtime.fleet_native_opening_numerical import enabled as opening
        require(type(value) is dict and set(value) == {'v','source','assignment',
            'capability_limits','registry','source_head_cid'} | ({'predecessor'} if chained else set()) |
            ({'opening_head'} if self.operation.sequence == 1 and opening(run) else set()) |
            ({'original_source_head_cid',proof} if retained else set()) and
            type(value['v']) is int and value['v'] == (4 if issued else 3 if retained else 2 if chained else 1) and
            all(type(value[k]) is bytes for k in ('assignment','capability_limits','registry')) and
            ids.is_cid(value['source']) and ids.is_cid(value['source_head_cid']),D.REFUSED_BINDING)
        if retained:
            require(all(ids.is_cid(value[k]) for k in ('original_source_head_cid',proof)) and
                value['assignment'] == assignment,D.REFUSED_RECEIPT)
        return value

    def recheck(self, *, capture=None):
        self.operation.recheck()
        current = self._origin(retained=self._retaining_assignment)
        if current['assignment'] != self.origin['assignment']:
            # This separately versioned query proves the original G issue
            # receipt/head/snapshot AND every unchanged current owner. New
            # work keeps the exact-source equality above and in G itself.
            current = self._origin(retained=True)
            # Remember only which query grammar to use. That endpoint repeats
            # ALL original G/head/snapshot/current-roster checks on every call.
            self._retaining_assignment = True
        require(all(current[k] == self.origin[k] for k in
            ('source','assignment','capability_limits','registry')),D.HEAD_BELOW_FLOOR,
            'native replay cannot replace its original initializer/owner roster')
        if self.origin['v'] == 2:
            require(current['predecessor'] == self.origin['predecessor'],D.REFUSED_PREDECESSOR)
        if 'opening_head' in self.origin:
            require(current['opening_head'] == self.origin['opening_head'], D.REFUSED_PREDECESSOR)
        self._predecessor(capture=capture)
        self.budget.check()

    def prepare(self):
        from mesh.runtime.fleet_native_artifacts import RankNativeArtifacts, SLICE_BYTES
        from mesh.runtime.fleet_native_recompute import read_rate_operands
        from mesh.control.native_faa_paging import checkpoint_anchors
        from mesh.runtime import native_faa_replay_updates as updates
        operation,client = self.operation,self.client
        budget = self.budget
        run = S.RUN_OBJECTS.decode(operation.numerical.inputs.run)
        captured, parts = {}, {}
        def capture(name, record, snapshot):
            captured[name] = updates.split_state(record, snapshot, parts, budget.check)
        if operation.sequence > 1 and checkpoint_anchors(run):
            # The transition reader already checks these physical pages between
            # two exact live selectors, together with both numerical checkpoints.
            self.recheck(capture=capture)
        else:
            self.recheck()
        received = []
        # RankNativeArtifacts normally uses the per-query default budget. This
        # scoped adapter only SHORTENS every original request to the numerical
        # operation deadline, including each bounded payload slice.
        class Scoped:
            endpoint = client.endpoint
            def request(self,op,body,*,deadline=None):
                budget.check()
                end = budget.deadline if deadline is None else min(deadline,budget.deadline)
                value = client.request(op,body,deadline=end)
                if op == 'NativeSource':received.append(value['raw'])
                budget.check()
                return value
        inputs = SimpleNamespace(run_object=run,participant_id=client.context['participant_id'],
            incarnation=client.context['incarnation'])
        artifacts = RankNativeArtifacts(Scoped(),inputs,self.name)
        require(artifacts.cid == self.origin['source'],D.REFUSED_RECEIPT)
        require(len(received) == 1 and ids.cid(received[0]) == artifacts.cid,D.REFUSED_DIGEST)
        special = {artifacts.cid:received[0],run['native_exports_cid']:self.origin['registry'],
            run['capability_limits']:self.origin['capability_limits']}
        if artifacts.value['v'] == 3:
            metadata = artifacts.value['payload_index']
            special[metadata['cid']] = artifacts._read(metadata['cid'],metadata['size'])
        logical = dict.fromkeys([*special,*artifacts.value['payloads']])
        locations,values = {},{}
        last = [None,None]
        def value(cid):
            budget.check()
            if last[0] != cid:
                raw = special[cid] if cid in special else artifacts.read(cid)
                require(ids.cid(raw) == cid,D.REFUSED_DIGEST)
                last[:] = [cid,raw]
            return last[1]
        from mesh.runtime.fleet_native_artifacts import payload_size
        indexed = artifacts.value['v'] in (2,3)
        total = sum(len(special[cid]) if cid in special else payload_size(artifacts.value,cid) for cid in logical)
        require(total <= operation.numerical.archive.policy['checkpoint_quota_bytes'],D.REFUSED_LIMIT)
        if indexed:
            # The original signed source ALREADY pins every physical part.
            # Read those exact hashed indexes, not all numerical planes just
            # to hash them again on the learner. The independent worker still
            # receives and validates EVERY complete logical payload byte.
            cids = [cid for cid in logical if cid not in special]
            from mesh.runtime.fleet_native_source_groups import MAX_INDEX_GROUP
            for start in range(0,len(cids),MAX_INDEX_GROUP):
                budget.check()
                values.update(artifacts.indexes(cids[start:start+MAX_INDEX_GROUP]))
        for cid in logical:
            if cid not in values:
                raw = value(cid)
                values[cid] = tuple(ids.cid(raw[offset:offset+SLICE_BYTES])
                    for offset in range(0,len(raw),SLICE_BYTES))
            for index,part in enumerate(values[cid]):
                locations.setdefault(part,(cid,index*SLICE_BYTES))
        last[:] = [None,None]
        def read(cid):
            require(cid in locations,D.REFUSED_BINDING)
            original,offset = locations[cid]
            if indexed and original not in special:
                size = payload_size(artifacts.value,original)
                reply = artifacts.client.request('NativeSourceRead',dict(source=artifacts.cid,cid=original,offset=offset))
                require(type(reply) is dict and set(reply) == {'source','cid','offset','size','raw'} and
                    (reply['source'],reply['cid'],reply['offset'],reply['size']) ==
                    (artifacts.cid,original,offset,size) and type(reply['offset']) is int and
                    type(reply['size']) is int and type(reply['raw']) is bytes and
                    len(reply['raw']) == min(SLICE_BYTES,size-offset),D.REFUSED_BINDING)
                raw = reply['raw']
            else:
                raw = value(original)[offset:offset+SLICE_BYTES]
            require(ids.cid(raw) == cid,D.REFUSED_DIGEST)
            budget.check()
            return raw
        from mesh.control.native_predecessor import enabled
        version = 3 if enabled(run) else operation.numerical.archive.policy['v']
        job = dict(v=version,capacity_class=self.name,run=S.RUN_OBJECTS.encode(run),
            participant_id=inputs.participant_id,incarnation=inputs.incarnation,source=artifacts.cid,
            values=values,objects=tuple(locations),assignment=self.origin['assignment'],
            batch=pack(asdict(operation.batch)),documents=operation.documents.to_bytes(),rates=read_rate_operands(operation, budget))
        if operation.numerical.faa_basis:
            job['faa_bases'] = self.original['faa_bases']
        if version in (2,3):
            from mesh.runtime.fleet_formats.tensors import unpack
            job['clocks'] = tuple(unpack(raw)['source']['certificate'] for _, raw, _ in operation.rates)
        if version == 3:
            job.update(sequence=operation.sequence,predecessor=None if operation.sequence == 1 else
                self.origin['predecessor'],checkpoint_objects=())
            if 'opening_head' in self.origin:
                job['opening_head'] = self.origin['opening_head']
            if operation.sequence > 1:
                from mesh.runtime.fleet_native_checkpoint_source import RankCheckpointSource
                root = RankCheckpointSource(client,run,operation.sequence-1,deadline=budget.deadline)
                require(job['predecessor'] == dict(raw=root.original['raw'],receipts=root.original['receipts']),
                    D.REFUSED_PREDECESSOR)
                publication = root.publication()
                job['checkpoint_objects'] = tuple(dict.fromkeys([*root.value['manifest_locator']['parts'],
                    *[part for row in publication.value['objects'].values() for part in row['parts']]]))
                original_read = read
                def read(cid):
                    budget.check()
                    return root.read(cid) if cid in checkpoint_parts else original_read(cid)
                checkpoint_parts = set(job['checkpoint_objects'])
                job['objects'] = tuple(dict.fromkeys([*job['objects'],*job['checkpoint_objects']]))
            if updates.enabled(run, job):
                if captured:
                    from mesh.runtime.fleet_native_predecessor import predecessor
                    job['faa_updates'] = captured
                    updates.descriptors(job, run, predecessor(job, run))
                else:
                    # An unchanged numerical baseline needs a separate pair
                    # of live selectors, even though it carries no new pages.
                    job['faa_updates'], parts = updates.rank_sources(client, run, job, deadline=budget.deadline)
                job['objects'] = tuple(dict.fromkeys([*job['objects'], *parts]))
                initial_read = read
                def read(cid):
                    budget.check()
                    return parts[cid] if cid in parts else initial_read(cid)
            from mesh.runtime.fleet_native_recompute_factories import input_fields
            input_fields(job)
        self.recheck()
        self.manifest,self.objects = pack(job),read
        return self.manifest

    def observe(self, worker):
        from mesh.runtime.fleet_native_recompute_worker import NativeReplayWorker, FACTORIES
        require(type(worker) is NativeReplayWorker and worker.capacity_class == self.name,D.REFUSED_BINDING)
        require(worker.factory == FACTORIES[self.name] and worker.isolated is True,D.REFUSED_POLICY,
            'installed replay must use the fixed native factory, not a local test factory')
        if self.manifest is None:self.prepare()
        result = worker.run(self.manifest,self.objects,deadline=self.operation.deadline,
            cancel=self.client.endpoint.cancel,recheck=self.recheck)
        self.recheck()
        require(worker.capacity_class == self.name and worker.factory == FACTORIES[self.name] and
            worker.isolated is True,D.REFUSED_POLICY)
        # The child never received either of these observations. Its baseline
        # came from the independent signed source, including every warm byte.
        require(result.before == self.original['before'] and result.after == self.result['after'] and
            result.batch_digest == self.operation.documents.batch_digest and
            result.actual_tokens == self.result['actual_tokens'] and
            result.optimizer_committed == self.result['optimizer_committed'],D.REFUSED_DIGEST,
            'full native numerical readback differs from separate original-source replay')
        from mesh.runtime.fleet_native_faa_backward import job_evidence
        require({k:v for k,v in asdict(result).items() if k in ('backward_cid', 'samples_cid')} == job_evidence(self),
                D.REFUSED_DIGEST, 'independent replay differs at the optimizer input')
        return result

    def select_worker(self, *, participant_id, incarnation, join_certificate):
        from mesh.runtime.fleet_native_worker_source import NativeWorkerSelection
        return NativeWorkerSelection(self, participant_id=participant_id, incarnation=incarnation,
            join_certificate=join_certificate)

    def scheduled_relay(self, fleet, *, peer):
        from mesh.runtime.fleet_native_job_transport import NativeRelayReplay
        return NativeRelayReplay(self, None, fleet, scheduled_peer=peer)

    def relay(self, selection, fleet):
        from mesh.runtime.fleet_native_job_transport import NativeRelayReplay
        return NativeRelayReplay(self, selection, fleet)
