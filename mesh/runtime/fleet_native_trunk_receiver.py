"""Current-rank cold F readbacks against every released dense fragment."""
from mesh.runtime.committed_reads import ReadBudget
from mesh.runtime.join_control_pack import require
from mesh.wire import ids
from mesh.wire.status import DynStatus as D


OPERATION = 'NativeTrunkInstalled'


class NativeTrunkReceiver:
    def __init__(self, fleet):
        self.fleet = fleet
        self._generation = None
        self._source = None
        self._fragments = {}
        self._installed = None

    def read(self, cut, result, budget):
        """Called only after the current head, physical pages and receipts were verified."""
        with budget.locked(self.fleet.journal.lock):
            cut._check_current()
            budget.check()
            channel = budget.cancel
            require(channel is not None, D.REFUSED_AUTH)
            identity = result['source'], result['source_head_cid']
            if self._generation is not channel:
                require(self._generation is None or self._generation.is_set(), D.WRONG_INCARNATION)
                self._generation = channel
                self._source = None
            if self._source != identity:
                self._fragments.clear()
                self._installed = None
                self._source = identity
            frag, model = result['frag'], result['model_cid']
            require(self._fragments.setdefault(frag, model) == model, D.PAYLOAD_FORK)

    def report(self, body, *, deadline, cancel):
        from mesh.runtime.fleet_native_artifacts import SupervisorNativeArtifacts
        from mesh.runtime.native_trunk_model import MAX_FRAGMENTS, _index

        fleet = self.fleet
        budget = ReadBudget(deadline, cancel)
        budget.check()
        require(cancel is not None and fleet.journal.same_boot, D.UNKNOWN_COMMIT)
        require(type(body) is dict and set(body) == {'source', 'source_head_cid', 'fragments'}
                and ids.is_cid(body['source']) and ids.is_cid(body['source_head_cid'])
                and type(body['fragments']) is list and 0 < len(body['fragments']) <= MAX_FRAGMENTS
                and all(ids.is_cid(model) for model in body['fragments']), D.REFUSED_BINDING)
        fleet.learner._check()
        cut = fleet.reads.cut(deadline=deadline, cancel=cancel)
        require(cut.head_cid == body['source_head_cid'], D.HEAD_BELOW_FLOOR)
        cid, _, _ = SupervisorNativeArtifacts(fleet)._source(cut)
        require(cid == body['source'] and cut.policy().value['run_status'] == 'TRAINING', D.REFUSED_BINDING)
        from mesh.control.native_learner_roster import admit
        admit(cut._run, cut.participant_id, cut.incarnation)
        _, index = _index(cut._run, cut.blob)
        require(index['fragments'] == body['fragments'], D.REFUSED_DIGEST)
        with budget.locked(fleet.journal.lock):
            require(self._generation is cancel and self._source == (cid, cut.head_cid)
                    and self._fragments == dict(enumerate(index['fragments'])), D.REFUSED_RECEIPT)
            cut._participant_fences()
            cut._check_current()
            fleet.learner._check()
            budget.check()
            self._installed = tuple(index['fragments'])
        return dict(source_head_cid=cut.head_cid, index_cid=cut._run['native_trunk_model']['index_cid'])

    def installed_for(self, channel, source, head, fragments):
        return (channel is not None and channel is self._generation and not channel.is_set()
                and self._source == (source, head)
                and self._installed == tuple(fragments))
