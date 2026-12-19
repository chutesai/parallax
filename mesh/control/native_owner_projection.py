"""Project an original T-06.E hardware owner seal through the elected ownership T-58."""
import time

from mesh.control import members as M, native_owner_seal as seals, schema as S, txn as T
from mesh.runtime.join_control_pack import require
from mesh.wire import cbor, ids
from mesh.wire.status import DynError, DynStatus as D


class NativeOwnerProjection:
    def __init__(self, runtime, projection):
        from mesh.control.native_training_source import destination
        require(destination(runtime.ro, 'members') and projection.p.domain == 'ownership' and
            projection.store is runtime.store and projection._policy_plan ==
            (runtime.plan.run_object_env, S.RUN_OBJECTS.encode(runtime.ro)), D.REFUSED_POLICY)
        self.runtime, self.projection = runtime, projection
        self.home = S.Partition(runtime.ro['run_id'], 'members')

    def _source(self, pid, inc, reads):
        from mesh.control.native_departure_policy import new_work
        from mesh.control.services.native_execution import for_runtime
        from mesh.runtime.native_replay_jobs import _qualify, _pin
        runtime, home = self.runtime, self.home
        run, revision = runtime.ro, reads.revision
        require(reads.partition == self.projection.p, D.REFUSED_BINDING)
        end = time.monotonic() + run['limits']['rpc_query_deadline_ms']/1000
        execution = for_runtime(runtime, runtime.composition.owner_policy)
        cut = execution.reads._cut(binding=runtime.binding, participant_id=pid, incarnation=inc,
            deadline=end, cancel=getattr(runtime, '_stop', None))
        with cut.budget.locked(cut._lock):
            require(S.RUN_OBJECTS.encode(cut._run) == S.RUN_OBJECTS.encode(run), D.REFUSED_POLICY)
            policy = execution.owner_policy.check(run, reads.get('policy'), cut.blob)
            require(reads.get('policy').value == cut.policy().raw, D.REFUSED_POLICY)
            new_work(run, policy, cut.blob, ((pid, inc),))
            routes = cbor.decode(cut.blob(run['cluster_map_cid']))['routes']
            require(routes and all(r['cluster_id'] == runtime.store.cluster_id for r in routes), D.RETRY_UNAVAILABLE)
            member = cut.current_participant(pid).value
            require((member['incarnation'], member['status']) == (inc, 'live'), D.REFUSED_AUTH)
            seals.predecessor(run, member, cut._rows)
            marker, receipt = seals.marker_key(pid, inc), seals.receipt_key(run, pid, inc)
            keys = [marker, receipt, 'part/'+pid, 'pterm/'+pid]
            rows, selected = runtime.store.get_many([home.key(k) for k in keys], revision=revision)
            require(selected == revision, D.HEAD_BELOW_FLOOR)
            tx = T.Txn(self.projection.p)
            for name in keys:
                row = rows[home.key(name)]
                require(row is not None and row.lease == 0 and row.value == cut._rows.get(('members','0',name)) and
                    row.mod_revision <= cut._source('members','0')['revision'], D.REFUSED_PREDECESSOR)
                tx.compares.extend(T.Txn(home).row(name, row).compares)
            a, b = (rows[home.key(k)] for k in (marker,receipt))
            require(a.version == b.version == 1 and a.create_revision == b.create_revision ==
                a.mod_revision == b.mod_revision, D.REFUSED_RECEIPT)
            term = M.PARTICIPANT_TERM.decode(rows[home.key('pterm/'+pid)].value)
            digest = ids.sha256(M.PARTICIPANT_RECORD.encode(member))
            require((term['participant_id'], term['incarnation'], term['participant_term'], term['source_digest']) ==
                (pid, inc, member['term'], digest), D.REFUSED_TERM)
            execution._head(tx, cut, revision)
            join, joins_home, joins = execution._join(cut, revision)
            execution._pin(tx, joins, joins_home)
            _, policy_row, assessment = _qualify(cut, join)
            require(assessment.owner_eligible is True, D.REFUSED_CAPACITY)
            _pin(runtime.store, tx, revision, (cut,), ((policy_row, assessment),))
            value = dict(v=1, participant_id=pid, incarnation=inc, participant_term=member['term'],
                owner_eligibility=True, capacity_class=member['capacity_class'],
                capability_policy_digest=run['capability_limits'][len(ids.CID_PREFIX):],
                source_generation=term['source_generation'], source_digest=digest)
            source = dict(source_domain='members', source_generation=term['source_generation'],
                source_revision=a.mod_revision, source_digest=digest, dependencies=seals.SEAL.decode(a.value)['dependencies'])
            cut._participant_fences()
            cut._check_current()
            return value, source, tx.compares

    def close(self, payload, tx, reads):
        value = payload['value']
        require(self.projection.p == reads.partition == tx.p and payload['key'] ==
            S.rest('owner-eligibility',value['participant_id']), D.REFUSED_BINDING)
        canonical, source, compares = self._source(value['participant_id'], value['incarnation'], reads)
        require(value == dict(canonical, term=value['term']) and
            all(payload[k] == expected for k, expected in source.items()), D.REFUSED_PREDECESSOR)
        tx.compares.extend(compares)
        tx.compares[:] = list(dict.fromkeys(tx.compares))

    def _receipt(self, key, inc, reads):
        prior = reads.decoded(key, M.OWNER_ELIGIBILITY)
        cursor = reads.decoded('source/'+key, M.PROJECTION_CURSOR)
        if prior is None or prior['incarnation'] != inc or not prior['owner_eligibility'] or cursor is None:
            return None
        require(cursor['source_lineage'] == self.runtime.ro['lineage_id'] and cursor['source_partition'] == '0'
            and cursor['source_generation'] == prior['source_generation'] and
            cursor['source_digest'] == prior['source_digest'], D.REFUSED_PREDECESSOR)
        payload = dict(key=key, value=prior, source_domain='members', **{field:cursor[field] for field in
            ('source_generation', 'source_revision', 'source_digest', 'dependencies')})
        digest = M.digest(payload)
        q = T.q_key('copy', digest.hex())
        store, home = self.runtime.store, reads.partition
        row, _ = store.get(home.key('op/'+q), revision=reads.revision)
        if row is None:
            row = T.archived_receipt(store, home, q, reads.revision)
        require(row is not None and row.mod_revision == reads.get(key).mod_revision ==
            reads.get('source/'+key).mod_revision, D.REFUSED_RECEIPT)
        receipt = S.OPERATION_RECEIPT.decode(row.value)
        require(receipt['q'] == q and S.binding_of(receipt) == S.binding_of(self.runtime.ro) and
            receipt['result'] == 'OK' and {key, 'source/'+key} <= set(receipt['affected_keys']) and
            receipt['decision_digest'] == T.payload_hash({k:receipt[k] for k in
                ('q','payload_hash','result','affected_keys')}), D.REFUSED_RECEIPT)
        return T._receipt_outcome(row, digest, reads.revision)

    def project(self, pid, inc):
        runtime, projection = self.runtime, self.projection
        key = S.rest('owner-eligibility', pid)
        end = time.monotonic()+runtime.ro['limits']['rpc_query_deadline_ms']/1000
        with runtime.store.request_deadline(end):
            reads = T.read(runtime.store, projection.p, [key, 'source/'+key, 'policy'])
            replay = self._receipt(key, inc, reads)
            if replay is not None:
                return replay
            value, source, _ = self._source(pid, inc, reads)
            prior = reads.decoded(key, M.OWNER_ELIGIBILITY)
            value['term'] = 1 if prior is None else M.successor(prior['term'])
            return projection._import_copy(key, value, schema=M.OWNER_ELIGIBILITY, **source,
                verify=lambda request: request['value'] == value, native_owner=self)


def poll(runtime, projection):
    producer = NativeOwnerProjection(runtime, projection)
    prefix = 'native-member-seal/'
    rows = sorted(runtime._hint_rows(producer.home, prefix), key=lambda row: row.key)
    if not rows:
        return
    state = getattr(runtime, '_native_eligibility_after', {})
    after = state.get(projection.p.label, '')
    rows = [r for r in rows if r.key > after] + [r for r in rows if r.key <= after]
    for hint in rows[:runtime.ro['limits']['projection_batch']]:
        ident = projection.p.label, hint.key
        state[projection.p.label] = hint.key
        try:
            marker = seals.SEAL.decode(hint.value)
            require(hint.key == producer.home.key(seals.marker_key(marker['participant_id'],marker['incarnation'])),
                D.REFUSED_BINDING)
            # Scheduling hint only. A durable import for this exact seal already
            # exists; every E effect still independently authorizes its owner.
            target = S.rest('owner-eligibility', marker['participant_id'])
            local = T.read(runtime.store, projection.p, [target, 'source/'+target])
            value, cursor = local.decoded(target, M.OWNER_ELIGIBILITY), local.decoded('source/'+target, M.PROJECTION_CURSOR)
            if (value and cursor and value['owner_eligibility'] and value['incarnation'] == marker['incarnation']
                    and value['source_digest'] == marker['after_digest'] == cursor['source_digest']
                    and cursor['source_revision'] == hint.mod_revision):
                runtime.composition.projection_refusals.pop(ident, None)
                continue
            out = producer.project(marker['participant_id'], marker['incarnation'])
            require(out.ok, out.status, out.detail)
            runtime.composition.projection_refusals.pop(ident, None)
        except (DynError, T.Refuse) as exc:
            runtime.composition.projection_refusals[ident] = (exc.status.name,str(exc))
    runtime._native_eligibility_after = state
