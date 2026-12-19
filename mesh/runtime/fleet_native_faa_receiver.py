"""Generation-local evidence of the two physical cold FAA installs."""
from mesh.control import schema as S
from mesh.control.native_faa_seed import NAMES, validate
from mesh.runtime.committed_reads import ReadBudget
from mesh.runtime.fleet_faa_read import verify_commitments
from mesh.runtime.fleet_native_faa import accepted_version, receiver_current, _replica
from mesh.runtime.join_control_pack import require
from mesh.runtime.native_faa_pages import index_for
from mesh.wire import ids
from mesh.wire.status import DynStatus as D


OPERATION = 'NativeFaaColdInstalled'


class NativeFaaReceiver:
    def __init__(self, fleet):
        self.fleet = fleet
        self.policy = validate(fleet.learner.run_object)
        require(self.policy['v'] == 2, D.REFUSED_POLICY)
        self._channel = None
        self._origin = None
        self._pages = {}

    def installed_for(self, channel):
        return channel is not None and self._channel is channel and self._origin is not None and not channel.is_set()

    def productive_for(self, channel, *, deadline, opening_head):
        """Observe both elected next-round assignments at the opening observation's head."""
        from mesh.control import members as M
        from mesh.control.native_faa_paging import assigned_before_work
        from mesh.control.services.native_initial_ownership import NativeInitialization
        from mesh.runtime.fleet_native_faa import _targets
        from mesh.runtime.fleet_native_faa_verifier import ServiceRows
        from mesh.runtime.native_faa_assignment import role_members
        from mesh.runtime.native_faa_round_assignment import issued, keys, next_version
        import time

        fleet = self.fleet
        if not self.installed_for(channel) or not assigned_before_work(fleet.learner.run_object):
            return False
        budget = ReadBudget(deadline, channel)
        cut = fleet.reads.cut(deadline=deadline, cancel=channel)
        require(cut.head_cid == opening_head, D.HEAD_BELOW_FLOOR)
        require(cut.policy().value['run_status'] == 'TRAINING', D.REFUSED_STATE)
        initial = NativeInitialization.from_cut(fleet, cut)
        services = ServiceRows(cut)
        _targets(fleet, cut, NAMES, budget)
        expiries = []
        for name in NAMES:
            parent = cut.record('services', 'faa/'+name, S.FAA_RECORD_V2)
            key, source_key = keys(name, next_version(cut._run, name, parent.raw))
            if services.get(key) is None and services.get(source_key) is None:
                budget.check()
                cut._check_current()
                return False
            assignment_raw, context = issued(services, initial, name, parent.raw)
            assignment = S.ASSIGNMENT_EVIDENCE.decode(assignment_raw)
            roles, _ = role_members(initial, services, assignment, S.ASSIGNMENT_CUT.decode(context))
            for member in roles.values():
                pid, inc = member['participant_id'], member['incarnation']
                auth = cut.record('services', S.rest('auth', pid, inc), M.AUTH_KEY).value
                session = cut.session(pid, inc).value
                require(cut.current_participant(pid).value == member and
                        (auth['participant_id'], auth['incarnation'], auth['participant_term']) ==
                        (pid, inc, member['term']), D.REFUSED_AUTH)
                expiries.append(session['fresh_until'])
                fence = S.rest('fence', pid, inc)
                require(all((s['domain'], s['partition'], fence) not in cut._rows for s in cut._sources),
                        D.REFUSED_AUTH)
        cut._participant_fences()
        cut._check_current()
        budget.check()
        require(time.time_ns()//1_000_000 < min(expiries), D.REFUSED_AUTH)
        return self.installed_for(channel)

    def cold_records_for(self, channel):
        if self.installed_for(channel):
            return dict(zip(NAMES, self._origin, strict=True))
        return None

    def page(self, name, record_cid, head_cid, index, count, budget):
        """Remember a completed exact replica read on this rank generation."""
        with budget.locked(self.fleet.journal.lock):
            channel = budget.cancel
            require(channel is not None, D.REFUSED_AUTH)
            if self._channel is not channel:
                require(self._channel is None or self._channel.is_set(), D.WRONG_INCARNATION)
                self._channel = channel
                self._origin = None
                self._pages.clear()
            v1_init = self.fleet.learner.run_object.get('native_initialization', {}).get('v') == 1
            source = (record_cid, count) if v1_init else (record_cid, head_cid, count)
            previous = self._pages.get(name)
            if previous is None or previous[0] != source:
                previous = self._pages[name] = source, set()
            previous[1].add(index)

    def report(self, body, *, deadline, cancel):
        fleet = self.fleet
        budget = ReadBudget(deadline, cancel)
        budget.check()
        require(cancel is not None and fleet.journal.same_boot, D.UNKNOWN_COMMIT)
        require(type(body) is dict and set(body) == {'source_head_cid', 'states', 'records'}
                and ids.is_cid(body['source_head_cid']) and type(body['states']) is dict
                and body['states'] == self.policy['states'] and type(body['records']) is dict
                and set(body['records']) == set(NAMES) and all(ids.is_cid(v) for v in body['records'].values()),
                D.REFUSED_BINDING)
        fleet.learner._check()
        cut = fleet.reads.cut(deadline=deadline, cancel=cancel)
        require(cut.head_cid == body['source_head_cid'] and cut._run == fleet.learner.run_object,
                D.HEAD_BELOW_FLOOR)
        rows = {name:cut.record('services', 'faa/'+name, S.FAA_RECORD_V2) for name in NAMES}
        peers = list(dict.fromkeys(_replica(cut, row.value) for row in rows.values()))
        receiver_current(fleet, cut, peers, budget)
        expected_pages = {}
        for name, row in rows.items():
            require(row.value['name'] == name and row.value['version'] == 0 and
                    row.value['state_cid'] == body['states'][name] and ids.cid(row.raw) == body['records'][name],
                    D.REFUSED_PREDECESSOR)
            accepted_version(cut, row, name)
            verify_commitments(cut, row.value)
            index_cid, index = index_for(row.value, cut._run, cut.blob)
            require(index_cid == self.policy['indexes'][name], D.REFUSED_RECEIPT)
            count = len(index['page_cids'])
            v1_init = cut._run.get('native_initialization', {}).get('v') == 1
            expected_pages[name] = ((body['records'][name], count) if v1_init else (body['records'][name], cut.head_cid, count)), set(range(count))
        origin = tuple(body['records'][name] for name in NAMES)
        with budget.locked(fleet.journal.lock):
            receiver_current(fleet, cut, peers, budget)
            require(cancel is self._channel, D.WRONG_INCARNATION)
            require(self._pages == expected_pages, D.REFUSED_RECEIPT)
            require(self._origin in (None, origin), D.PAYLOAD_FORK)
            cut._check_current()
            budget.check()
            self._origin = origin
        return dict(records=dict(body['records']))
