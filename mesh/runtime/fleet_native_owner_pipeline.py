"""Supervisor callbacks for an original native first E and scheduled trained fold."""
from mesh.control.native_fold_round import validate
from mesh.runtime import fleet_native_fold_work, fleet_native_owner_capture, fleet_native_owner_publication
from mesh.runtime import fleet_native_state, fleet_native_trained_verifier_work
from mesh.runtime.fleet_native_opening_numerical import enabled
from mesh.runtime.join_control_pack import require
from mesh.wire.status import DynStatus as D


class NativeInitialOwnerPipeline:
    """Real owner-state capture/install pipeline for signed native_initialization v1 runs.

    Binds the same SupervisorNativeState and authenticated OwnerProvider transport
    (PublishState, Ack, Put) without requiring v3 per-step verifier replay.
    """
    def __init__(self, fleet):
        run = fleet.learner.run_object
        init = run.get('native_initialization')
        require(type(init) is dict and init.get('v') == 1 and 'verification_policy' not in run,
                D.REFUSED_POLICY)
        owners = {(r['participant_id'], r['incarnation']) for r in init['owners']}
        from mesh.control import schema as S
        legacy_rejoin = S.trunk_authority_of(run) == S.TRUNK_AUTHORITY_LEGACY_HOME and fleet.learner.inc > 1
        require(
            (fleet.learner.pid, fleet.learner.inc) in owners
            or (legacy_rejoin and (fleet.learner.pid, 1) in owners),
            D.RETRY_UNAVAILABLE,
        )
        transport = fleet.owner.transport
        require(callable(getattr(fleet.reads, 'cut', None)) and callable(fleet.owner.prepare_frame) and
                all(callable(getattr(transport, method, None)) for method in
                    ('prepare', 'prepare_upload_pages', 'send')) and
                {('DynPublication', 'PublishState'), ('DynPublication', 'Ack'), ('DynBlob', 'Put')}
                <= set(transport.METHODS), D.RETRY_UNAVAILABLE)
        self.fleet = fleet
        self.state = fleet_native_state.SupervisorNativeState(fleet)

    operations = fleet_native_state.OPERATIONS

    def request(self, op, body, *, deadline, cancel):
        require(self.fleet.journal.same_boot, D.UNKNOWN_COMMIT)
        require(op in self.operations, D.REFUSED_BINDING)
        return self.state.request(op, body, deadline=deadline, cancel=cancel)


class NativeOwnerPipeline:
    def __init__(self, fleet):
        run = fleet.learner.run_object
        validate(run)
        require(enabled(run) and run['native_initialization']['v'] == 3, D.REFUSED_POLICY)
        owners = {(r['participant_id'], r['incarnation']) for r in run['native_initialization']['owners']}
        require((fleet.learner.pid, fleet.learner.inc) in owners, D.RETRY_UNAVAILABLE)
        transport = fleet.owner.transport
        require(callable(getattr(fleet.reads, 'cut', None)) and callable(fleet.owner.prepare_frame) and
                all(callable(getattr(transport, method, None)) for method in
                    ('prepare', 'prepare_upload_pages', 'send')) and
                {('DynPublication', 'PublishState'), ('DynPublication', 'Ack'), ('DynBlob', 'Put')}
                <= set(transport.METHODS), D.RETRY_UNAVAILABLE)
        self.fleet = fleet
        self.state = fleet_native_state.SupervisorNativeState(fleet)

    operations = frozenset(('NativeAcceptedResult', 'NativeOwnerNumericalCapture', 'NativeFoldOwnerWork', 'NativeFoldPacketWork',
        'NativeTrainedProofWork')) | fleet_native_state.OPERATIONS

    def request(self, op, body, *, deadline, cancel):
        require(self.fleet.journal.same_boot, D.UNKNOWN_COMMIT)
        if op == 'NativeAcceptedResult':
            from mesh.wire import ids
            require(type(body) is dict and set(body) == {'head_cid'} and ids.is_cid(body['head_cid']),
                    D.REFUSED_BINDING)
            return self.accepted_result(deadline=deadline, cancel=cancel, expected_head=body['head_cid'])
        if op in fleet_native_state.OPERATIONS:
            return self.state.request(op, body, deadline=deadline, cancel=cancel)
        callbacks = dict(NativeOwnerNumericalCapture=fleet_native_owner_capture.request,
            NativeFoldOwnerWork=fleet_native_owner_publication.request,
            NativeFoldPacketWork=fleet_native_fold_work.request,
            NativeTrainedProofWork=fleet_native_trained_verifier_work.work)
        require(op in callbacks, D.REFUSED_BINDING)
        return callbacks[op](self.fleet, body, deadline=deadline, cancel=cancel)

    def accepted_result(self, *, deadline, cancel, opening_head=None, expected_head=None):
        from mesh.runtime.native_accepted_result import owned_block, read
        from mesh.runtime.fleet_native_grant_reads import read_grant_cut
        from mesh.runtime.committed_reads import ReadBudget
        budget = ReadBudget(deadline, cancel)
        require(self.fleet.journal.same_boot, D.UNKNOWN_COMMIT)
        cut = read_grant_cut(self.fleet, budget, qualify=True)
        require(cut.policy().value['run_status'] == 'TRAINING', D.REFUSED_STATE)
        require(opening_head is None or cut.head_cid == opening_head, D.HEAD_BELOW_FLOOR)
        result = read(cut, block=owned_block(cut), expected_head=expected_head)
        self.fleet.learner._check()
        budget.check()
        return result
