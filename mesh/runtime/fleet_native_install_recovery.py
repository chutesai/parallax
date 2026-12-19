"""Reconcile an uncertain physical install by readback, never by reexecution.

The current accepted E source and all ordinary native safe-point checks still
apply. A private journal phase is not evidence that device work succeeded.
Only two complete physical captures equal to the original target permit its
original report to continue. Any other state leaves the operation unresolved.
"""
from contextlib import nullcontext

from mesh.runtime.join_control_pack import require
from mesh.wire.status import DynStatus as D


def readback(execution, control, expected):
    from mesh.runtime.fleet_provider import NativeExecution
    from mesh.runtime.fleet_native_committed_install import NativeCommittedControl
    from mesh.runtime.promotion_adoption import BlockInstallState
    require(type(execution) is NativeExecution and type(control) is NativeCommittedControl and
        execution.inputs is control.inputs and type(expected) is BlockInstallState and
        expected.block == control.block and expected.state_digest == control.state_digest,
        D.REFUSED_BINDING)
    # Use the actual NativeExecution capture interface and its original locks,
    # LR/LT/class/mount/permission gates. Never use I's narrower transfer scope.
    budget = control.budget
    native_lock = nullcontext() if execution.spark else budget.locked(execution._backend._lock)
    with (control.fleet.client.operation_deadline(budget.deadline),
          budget.locked(execution._operations), budget.locked(execution._lock), native_lock):
        try:
            execution._check(budget=budget)
            control.check()
            with control.scope(execution):
                first = execution.capture_block(control.block, head_bytes=control.head, budget=budget)
                second = execution.capture_block(control.block, head_bytes=control.head, budget=budget)
                require(first.to_bytes() == second.to_bytes() == expected.to_bytes(),
                    D.UNKNOWN_COMMIT, 'uncertain native install differs from its original complete target')
                control.check()
            execution._check(budget=budget)
            return first
        except BaseException:
            execution.window.abort()
            raise
