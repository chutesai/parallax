"""Recover a target's original sealed install by complete physical readback.

The local entry phase is not success evidence. Repeated turns retain exactly
the original source, state and workflow deadline, never repeat device install,
and obtain READY only from the original independent supervisor checker.
"""
from mesh.runtime import fleet_state_pages as P
from mesh.runtime.fleet_native_pages import state
from mesh.runtime.join_control_pack import require
from mesh.wire import cbor, ids
from mesh.wire.status import DynStatus as D


def install(workflow, execution, control):
    from mesh.runtime.fleet_native_transfer import NativeHandoffWorkflow, NativeTransferControl
    from mesh.runtime.fleet_provider import NativeExecution
    require(type(workflow) is NativeHandoffWorkflow and type(execution) is NativeExecution and
        type(control) is NativeTransferControl and workflow.bootstrap is control.bootstrap and
        execution.inputs is control.inputs and not control.donor and control.owner['state'] == 'SEALED',
        D.REFUSED_BINDING)
    v = workflow.value
    require(v['phase'] in ('new', 'installing', 'installed'), D.REFUSED_STATE)
    control.check()
    sealed = workflow.query('NativeHandoffSnapshot', dict(block=v['block']))
    source = dict(own=control.own, head=control.head, xfer=control.xfer)
    require(type(sealed) is dict and set(sealed) ==
        {'own','xfer','head','model','state_digest','source_head_cid'} and
        all(sealed[k] == raw for k,raw in source.items()) and ids.is_cid(sealed['source_head_cid']),
        D.HEAD_BELOW_FLOOR)
    doc = P.descriptor_schema(workflow.run).decode(sealed['model'])
    raw,_ = P.read(doc, lambda cid:workflow.query('StatePageRead',dict(cid=cid))['raw'],
        run_object=workflow.run, deadline=workflow.end, cancel=control.budget.cancel, collect=True, retain_pages=False)
    received = state(raw, workflow.run, v['block'])
    require(received.state_digest == sealed['state_digest'] == control.state_digest, D.REFUSED_DIGEST)
    identity = cbor.encode(source)
    control.check()
    if v['phase'] == 'new':
        # FULL-synchronous journal precedes physical entry. Every uncertain
        # path below can only observe the same original complete target.
        v.update(phase='installing', model=sealed['model'], state_digest=received.state_digest,
            install_source=identity)
        workflow.save()
        control.check()
        actual = execution.owner_transfer(control, 'install', received)
    else:
        require(v['model'] == sealed['model'] and v['state_digest'] == received.state_digest and
            v['install_source'] == identity, D.PAYLOAD_FORK)
        actual = execution.owner_transfer(control, 'capture')
    require(actual.to_bytes() == received.to_bytes(), D.UNKNOWN_COMMIT,
        'retain uncertain target installation; complete physical state differs')
    control.check()
    model = workflow.stage(actual, control.head)
    require(model == v['model'], D.REFUSED_DIGEST)
    result = workflow.query('NativeHandoffInstalled', dict(block=v['block'], model=model))
    require(type(result) is dict and set(result) == {'ready','state_digest','head_digest'} and
        type(result['ready']) is bytes and result['ready'] and
        result['state_digest'] == actual.state_digest and result['head_digest'] == ids.sha256(control.head),
        D.REFUSED_DIGEST)
    require(not v['ready'] or v['ready'] == result['ready'], D.PAYLOAD_FORK)
    control.check()
    v.update(ready=result['ready'], phase='installed')
    workflow.save()
