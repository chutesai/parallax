"""Current original ownership source for native round preparation.

The same installed MAC/accepted-cut reader used by the handoff service names
the actual current OwnRow and E head. This is not a contribution admission or
a publication capability. The E set consumer must still check T2/T5 and every
original signed work/receipt input before accepting the proposed numerics.
"""
import time

from mesh.control import schema as S
from mesh.runtime.committed_reads import ReadBudget
from mesh.runtime.fleet_native_bootstrap import NativeBootstrap
from mesh.runtime.join_control_pack import require
from mesh.runtime.owner_assignment import BlockAssignment, OWN_ROW
from mesh.wire import ids
from mesh.wire.status import DynStatus as D


class RankOwnerRound:
    def __init__(self, bootstrap, owner, assignment, *, source_budget=None):
        from mesh.node_supervisor.rank_bridge import RankClient
        from mesh.participant.backends.mlx_native.owner_state import MLXBlockOwner
        from mesh.runtime.fleet_native_owner import SparkBlockOwner
        spark = type(owner) is SparkBlockOwner
        require(type(bootstrap) is NativeBootstrap and type(bootstrap.fleet.client) is RankClient and
            (spark or type(owner) is MLXBlockOwner and owner.session.owner is owner) and
            callable(bootstrap.inputs.fence_source) and
            type(assignment) is BlockAssignment and assignment.geometry == owner.geometry and
            assignment.binding == S.binding_of(bootstrap.inputs.run_object) == S.binding_of(owner.run),
            D.REFUSED_BINDING)
        self.bootstrap, self.owner, self.assignment = bootstrap, owner, assignment
        self.spark = spark
        self.client, self.inputs = bootstrap.fleet.client, bootstrap.inputs
        require(S.binding_of(self.client.context) == assignment.binding and
            (self.client.context['participant_id'], self.client.context['incarnation']) ==
            (self.inputs.participant_id, self.inputs.incarnation), D.WRONG_INCARNATION)
        blocks = assignment.blocks_for(self.inputs.participant_id, self.inputs.incarnation)
        require(len(blocks) == 1 and (spark or blocks == (owner.block,)), D.REFUSED_BINDING)
        self.block = blocks[0]
        self.own = OWN_ROW.encode(assignment.own(self.block))
        expected = assignment.own(self.block)
        require(expected['state'] == 'ACTIVE' and (expected['holder_pid'], expected['holder_inc']) ==
            (self.inputs.participant_id, self.inputs.incarnation), D.REFUSED_TERM)
        self.end = time.monotonic() + owner.run['limits']['active_workflow_budget_ms'] / 1000
        cancel = self.client.endpoint.cancel
        if source_budget is not None:
            require(type(source_budget) is ReadBudget, D.REFUSED_BINDING)
            source_budget.check()
            self.end = min(self.end, source_budget.deadline)
            endpoint_cancel = cancel
            class Cancel:
                def is_set(self):
                    return endpoint_cancel.is_set() or bool(source_budget.cancel and source_budget.cancel.is_set())
            cancel = Cancel()
        self.budget = ReadBudget(self.end, cancel)
        self.source = None
        self.state = None

    def check(self):
        self.budget.check()
        require(not getattr(self.owner.coordinator, '_ownership_tainted', False) if self.spark else
            self.owner.session.owner is self.owner, D.REFUSED_PREDECESSOR)
        require(self.inputs.fence_source() is None, D.REVOKED)
        end = min(self.end, time.monotonic() + self.owner.run['limits']['rpc_query_deadline_ms'] / 1000)
        if self.spark:
            from mesh.runtime.fleet_native_window import validate_class
            row = self.client.request('NativeClass', {}, deadline=end)
            validate_class(row, client=self.client, run=self.inputs.run_object)
            require(row['binding']['capacity_class'] == 'spark-gb10-128' and
                row['owner_eligible'] is True, D.REFUSED_CAPACITY)
        current = self.client.request('NativeHandoffObserve', dict(block=self.block), deadline=end)
        require(type(current) is dict and set(current) == {'own', 'head', 'xfer', 'source_head_cid'} and
            current['own'] == self.own and type(current['head']) is bytes and
            type(current['xfer']) is bytes and ids.is_cid(current['source_head_cid']), D.HEAD_BELOW_FLOOR)
        if current['xfer']:
            x = S.ownership_schema('xfer', self.owner.run).decode(current['xfer'])
            require(x['status'] == 'DONE' and not x['attempt_active'], D.REFUSED_ATTEMPT)
        identity = current['own'], current['head'], current['xfer']
        require(self.source is None or identity == self.source, D.HEAD_BELOW_FLOOR,
            'native owner round must retain its original ownership and numerical base')
        # This checks the actual resident base, all warm metadata and original
        # publication pin under the participant's already held safe-point lock.
        actual = self.owner.capture_block(self.block, head_bytes=current['head'])
        require(self.state is None or self.state.to_bytes() == actual.to_bytes(), D.REFUSED_DIGEST,
            'prospective native fold cannot change its live physical owner')
        self.state = actual
        self.budget.check()
        self.source = identity
        return current
