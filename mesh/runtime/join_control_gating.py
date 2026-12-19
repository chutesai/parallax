"""S2 learner gating from L1-verified TrainerViews and the sealed run object."""
import time

from mesh.control import schema as S
from mesh.control.controls import verify_view_controls
from mesh.identity.certificates import context_check
from mesh.participant.session import check_view_shape
from mesh.runtime.join_control_pack import authenticated_run, require
from mesh.wire.status import DynStatus as D


class ControlJoinGate:
    def __init__(self, run_object, participant_id, incarnation, *, keeper=None, supported_run_versions=(1,)):
        self._keeper, self._versions = keeper, tuple(supported_run_versions)
        self.ro = authenticated_run(run_object, keeper=keeper, supported_run_versions=self._versions)
        self.pid, self.inc = participant_id, incarnation
        self.view = None
        self.fence = None
        self.revoked = False
        self.learner_hydrated = False
        self.hydration_channel = None
        self.admission_started = time.monotonic()
        self._active_blocks = None
        self._adopting_blocks = set()
        self._target_attempts = {}
        self._ownership_transition = False
        self._observed_head_cid = None
        self._observed_accepted = None
        # [DECISION] Keep successful attempt ids for this incarnation. The set
        # grows only on installs, cannot authorize another id, and dies on rebind.
        self.installed = set()

    def observe(self, view, *, target_rows=(), initial_assignments=()):
        if (self._keeper is not None and self.ro['v'] == 2
                and view is self.view and view is not None
                and not target_rows and not initial_assignments
                and not self._target_attempts
                and not self.revoked and self.fence is None
                and not self._ownership_transition):
            accepted = self._keeper.current()
            if (accepted is not None
                    and accepted is self._observed_accepted
                    and accepted.head_cid == self._observed_head_cid
                    and view.get('head_cid') == accepted.head_cid):
                return True
        self.view = None  # failure withdraws prior permission
        self._observed_head_cid = None
        self._observed_accepted = None
        authenticated_run(self.ro, keeper=self._keeper, supported_run_versions=self._versions)
        if self.ro['v'] == 1:
            check_view_shape(view)
            verify_view_controls(view)
        else:
            check_view_shape(view, supported_run_versions=self._versions)
            require(view['policy']['v'] == self.ro['v'], D.REFUSED_POLICY)
        if self.ro['v'] == 2:
            accepted = self._keeper.current()
            require(accepted is not None and view['head_cid'] == accepted.head_cid, D.HEAD_BELOW_FLOOR)
            require(view['run_object_cid'] == accepted.head['run_object_cid']
                    and S.POLICY_COPIES.encode(view['policy']) ==
                    self._keeper.fetch(accepted.head['policy_cid']), D.REFUSED_POLICY)
        context_check(view, self.ro)
        require(view['participant_id'] == self.pid
                and view['participant_term']['incarnation'] == self.inc, D.WRONG_INCARNATION)
        if 'fence' in view:
            self.fence = dict(view['fence'])
        require(not self.revoked and self.fence is None and view['participant_term']['status'] == 'live',
                D.INCARNATION_STALE)
        require(view['run_status'] == view['policy']['run_status'], D.REFUSED_POLICY)
        require(view['policy']['rank_count'] == self.ro['rank_count'], D.RECORD_REJECTED)
        # [DECISION] Remember verified subject attempts across the commit view,
        # which omits DONE xfers. T-16 gains ACTIVE directly from the donor's
        # SEALED row; T-21 gains it from this subject's ADOPTING row. Both extend
        # our baseline. A2-04 stops the donor at HANDOFF, before the final cut.
        own = {r['block']: r for r in view['own_rows']}
        active = {b for b, r in own.items() if r['state'] == 'ACTIVE'}
        initial=set()
        if initial_assignments:
            from mesh.runtime.cpu_initial_assignment import CpuInitialAssignment
            from mesh.runtime.native_initial_assignment import NativeInitialAssignment
            require(self.ro['v'] == 2 and all(
                ('cpu_ownership' in self.ro and type(p) is CpuInitialAssignment)
                or ('native_initialization' in self.ro and type(p) is NativeInitialAssignment)
                for p in initial_assignments), D.REFUSED_AUTH)
            initial={p.block_for(self.ro,view) for p in initial_assignments}
        completed_targets = {x['block'] for x in target_rows if x['status'] == 'DONE'
            and (x['to_pid'], x['to_inc']) == (self.pid, self.inc)
            and self._target_attempts.get(x['block']) == x['attempt_id']}
        # Omitted DONE rows are not evidence of abandonment. Explicit terminal,
        # parked or rebound rows release the OLD target's remembered attempt.
        for x in (*view['xfer_rows'], *target_rows):
            if (x['status'] != 'OPEN' or not x.get('attempt_active', True)
                    or (x['to_pid'], x['to_inc']) != (self.pid, self.inc)
                    or self._target_attempts.get(x['block']) != x['attempt_id']):
                self._target_attempts.pop(x['block'], None)
        targets = {x['block']: x['attempt_id'] for x in view['xfer_rows']
                   if x['status'] == 'OPEN' and x.get('attempt_active', True)
                   and (x['to_pid'], x['to_inc']) == (self.pid, self.inc)}
        self._target_attempts.update(targets)
        if self._active_blocks is not None:
            if (self._active_blocks - own.keys()
                    or active - self._active_blocks - self._adopting_blocks
                        - self._target_attempts.keys() - completed_targets - initial):
                self._ownership_transition = True
            self._active_blocks.update(active)
        else:
            self._active_blocks = set(own) - {b for b, r in own.items() if r['state'] == 'ADOPTING'}
        self._adopting_blocks = {b for b, r in own.items() if r['state'] == 'ADOPTING'}
        for block in active:
            self._target_attempts.pop(block, None)
        self.view = view
        if self._keeper is not None and self.ro['v'] == 2:
            self._observed_accepted = accepted
            self._observed_head_cid = accepted.head_cid
        return True

    @property
    def permission_reason(self):
        # P-1/P-2: preparation holds; only the committed ownership cut withdraws.
        if self.revoked or self.fence is not None:
            return 'revoked'
        if self.view is None:
            return 'view_unavailable'
        if getattr(self, '_ownership_transition', False):
            return 'committed_cut'
        if self.view['run_status'] not in ('GENESIS', 'OPENING', 'TRAINING'):
            return 'not_training'
        return None

    @property
    def hold_reason(self):
        if self.permission_reason is not None:
            return None
        for row in self.view.get('own_rows', ()):
            if row['state'] in ('HANDOFF', 'SEALED'):
                return 'handoff:donor_'+row['state'].lower()
        if any(x['status'] == 'OPEN' and x.get('attempt_active', True)
               and (x['from_pid'], x['from_inc']) == (self.pid, self.inc)
               for x in self.view['xfer_rows']):
            return 'handoff:donor_open'
        if getattr(self, '_target_attempts', {}) or getattr(self, '_adopting_blocks', set()):
            return 'handoff:awaiting_cut'
        if self.view['run_status'] != 'TRAINING':
            return 'admission:awaiting_release'
        channel = getattr(self, 'hydration_channel', None)
        if not self.learner_hydrated or (channel is not None and channel.is_set()):
            return 'admission:not_hydrated'
        return None

    @property
    def training_allowed(self):
        return self.permission_reason is None and self.hold_reason is None

    def require_training(self):
        require(self.training_allowed, D.REFUSED_STATE, 'learner is not admitted for training')

    def installed_cut(self, plan, proof):
        require(proof is plan._installed and proof.plan_digest == plan.digest, D.REFUSED_BINDING)
        require(self.view is not None and plan.xfer in self.view['xfer_rows'], D.REFUSED_PREDECESSOR)
        self.installed.add(plan.xfer['attempt_id'])
