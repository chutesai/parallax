"""Publication Ack dispatch to the original elected G training attestor."""
from mesh.data.native_verification import CONTEXT
from mesh.data.native_training import NativeTraining, identity
from mesh.data.service import DataService
from mesh.runtime.join_control_pack import require
from mesh.wire import cbor, envelope
from mesh.wire.status import DynStatus as D


def ingress(ctx, body):
    from mesh.runtime.native_replay_jobs import _sources, _close
    committing=type(body) is dict and body.get('kind')=='native-training-commit'
    field='commitment' if committing else 'report'
    require(type(body) is dict and set(body)=={'kind',field,*CONTEXT} and
        body['kind'] in ('native-training-record','native-training-commit') and type(body[field]) is bytes and
        0 < len(body[field]) <= 4096,D.REFUSED_BINDING)
    job = envelope.open_envelope(body['job'])['_body']
    _, runtime, budget, cuts, _, assessed = _sources(ctx,body,job)
    if committing:
        from mesh.control.native_training_policy import commitment
        value=commitment(envelope.open_envelope(body[field])['_body'],runtime.ro)
    else:value,_,_,_=identity(body[field],runtime.ro)
    require((ctx.participant_id,ctx.incarnation)==(value['participant_id'],value['incarnation'])==
        (job['participant_id'],job['incarnation']) and value['sequence']==job['sequence'],D.WRONG_INCARNATION)
    # The outer authenticated context cannot be substituted by another valid
    # signed job for the same numerical sequence.
    if not committing:
        rows={k:v for (d,p,k),v in cuts[0]._rows.items() if (d,p)==('grants','0')}
        from mesh.control.native_checkpoint_source import source
        checkpoint,_=source(rows,runtime.ro,participant_id=value['participant_id'],
            incarnation=value['incarnation'],sequence=value['sequence'])
        require(all(cbor.decode(checkpoint['request'])[k]==body[k] for k in CONTEXT),D.REFUSED_BINDING)
    service=getattr(getattr(runtime,'composition',None),'data_service',None)
    require(type(service) is DataService,D.RETRY_UNAVAILABLE)
    _close(budget,cuts,assessed)
    with budget.locked(service._lock):
        require(service.authority is not None and not service._stop.is_set(),D.RETRY_NOT_LEADER)
        if committing:
            from mesh.data.native_training import commit_training
            out=commit_training(service.authority,{k:body[k] for k in CONTEXT},body[field],deadline=budget.deadline)
        else:out=NativeTraining(service.authority).record(body[field],deadline=budget.deadline)
    require(out.ok,out.status,out.detail)
    return cbor.encode(dict(v=1,receipt=out.receipt,revision=out.revision))
