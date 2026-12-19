"""CAS-pinned members-local R4 evidence from the elected native training copy."""
import time

from mesh.control import native_training_source as N, schema as S, txn as T
from mesh.runtime.join_control_pack import require
from mesh.wire import cbor
from mesh.wire.status import DynStatus as D


class NativeMemberHistory:
    def __init__(self, runtime, members):
        require(N.destination(runtime.ro, 'members') and members.p == S.Partition(runtime.ro['run_id'], 'members'),
                D.REFUSED_POLICY)
        self.runtime, self.members = runtime, members

    def keys(self, pid, inc):
        # The signed policy is a local guard. Once a complete accepted proof
        # exists, its selected window rows are read at the very same revision
        # and explicitly compared in the caller's transaction.
        return ('policy',)

    def evidence(self, tx, reads, member, *, now_ms):
        from mesh.control.services.native_execution import for_runtime
        from mesh.runtime.native_training_admission import NativeTrainingAdmission

        runtime, home = self.runtime, self.members.p
        require(reads.partition == tx.p == home, D.REFUSED_BINDING)
        settings = self.members.admission_settings
        duration = settings.probation_ms + settings.proven_windows * settings.probation_window_s * 1000
        require(duration >= 40*60*1000, D.REFUSED_POLICY)
        mature = member['admitted_unix_ms'] + duration
        if now_ms < mature:
            return None
        execution = for_runtime(runtime, runtime.composition.owner_policy)
        end = time.monotonic() + runtime.ro['limits']['rpc_query_deadline_ms']/1000
        pid, inc = member['participant_id'], member['incarnation']
        with runtime.store.request_deadline(end):
            cut = execution.reads._cut(binding=runtime.binding, participant_id=pid, incarnation=inc,
                deadline=end, cancel=getattr(runtime, '_stop', None))
            if cut._head['time_unix_ms'] < mature:
                return None
            require(cut._head['time_unix_ms'] <= now_ms and
                S.RUN_OBJECTS.encode(cut._run) == S.RUN_OBJECTS.encode(runtime.ro), D.REFUSED_BINDING)
            if reads.get('policy') is None or reads.get('policy').value != cut.policy().raw:
                return None
            for key in (S.rest('part', pid), S.rest('sess', pid), S.rest('pterm', pid),
                        'admission-queue/state'):
                row = reads.get(key)
                if row is None or cut._rows.get(('members', '0', key)) != row.value:
                    return None
            require(cut.current_participant(pid).value == member, D.REFUSED_PREDECESSOR)
            session_key = S.rest('sess', pid)
            session = cut.session(pid, inc).value
            physical_lease = reads.get(session_key).lease
            require(physical_lease > 0 and str(physical_lease) == session['lease_id'] and
                session['training_entitled'] and now_ms < session['fresh_until'], D.REFUSED_AUTH)
            tx.lease(session_key, physical_lease)
            snapshot = NativeTrainingAdmission(runtime.ro).from_cut(cut, domain='members')
            if not snapshot.admission.proven or snapshot.ejected:
                return None
            routes = cbor.decode(cut.blob(runtime.ro['cluster_map_cid']))['routes']
            require(bool(routes) and all(r['cluster_id'] == runtime.store.cluster_id for r in routes),
                    D.RETRY_UNAVAILABLE)
            execution._head(tx, cut, reads.revision)
            wanted = {cid for _, cid in snapshot.admission.record.windows}
            pairs = []
            for (domain, part, name), raw in cut._rows.items():
                if (domain, part) == ('members', '0') and name.startswith(N.PREFIX):
                    source = N.SOURCE.decode(raw)
                    if source['training_cid'] in wanted:
                        require((source['participant_id'], source['incarnation']) == (pid, inc), D.REFUSED_RECEIPT)
                        pairs.append((name, 'source/'+name))
            require(len(pairs) == len(wanted), D.REFUSED_RECEIPT)
            if member['owner_eligibility']:
                from mesh.control.native_owner_seal import receipt_key, marker_key
                seal = receipt_key(runtime.ro, pid, inc)
                if ('members','0',seal) in cut._rows:
                    pairs.append((seal, marker_key(pid, inc)))
            self._pin(tx, reads, cut, home, [name for pair in pairs for name in pair], immutable_pairs=pairs)
            services = S.Partition(runtime.ro['run_id'], 'services')
            self._pin(tx, reads, cut, services, [f'verification/ejection/{pid}/{inc}', f'reputation/{pid}/{inc}'])
            cut._participant_fences()
            cut._check_current()
            return snapshot.admission.record

    def _pin(self, tx, reads, cut, home, names, *, immutable_pairs=()):
        revision = cut._source(home.domain, home.partition)['revision']
        physical, actual = self.runtime.store.get_many([home.key(name) for name in names], revision=reads.revision)
        require(actual == reads.revision, D.HEAD_BELOW_FLOOR)
        for name in names:
            row = physical[home.key(name)]
            raw = cut._rows.get((home.domain, home.partition, name))
            require((row is None and raw is None) or
                (row is not None and row.lease == 0 and row.mod_revision <= revision and row.value == raw),
                D.REFUSED_PREDECESSOR)
            tx.compares.extend(T.Txn(home).row(name, row).compares)
        for left, right in immutable_pairs:
            a, b = physical[home.key(left)], physical[home.key(right)]
            require(a is not None and b is not None and a.version == b.version == 1 and
                a.create_revision == b.create_revision == a.mod_revision == b.mod_revision,
                D.REFUSED_PREDECESSOR)
