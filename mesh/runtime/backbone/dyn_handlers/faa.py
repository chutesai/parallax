"""Allocated DynFAA routes; composition owns the elected service lifecycle.

The sole exact version Get remains publication's schema-dispatched DynBlob.Get.
Absent work/source/election providers refuse through these concrete routes.
"""
import time
from contextlib import ExitStack

from mesh.control import schema as S
from mesh.runtime.backbone.dyn_service import HandlerResult
from mesh.wire import cbor
from mesh.wire.status import DynError
from mesh.wire.status import DynStatus as D


def _request(ctx, raw):
    if time.monotonic() >= ctx.deadline:
        raise DynError(D.REFUSED_DEADLINE, 'FAA handler deadline elapsed')
    request = cbor.decode(raw)
    if not isinstance(request, dict) or request.get('name') not in ('indexer', 'router'):
        raise DynError(D.RECORD_REJECTED, 'FAA request name/shape differs')
    return request


def _authority(ctx, name):
    services = getattr(ctx.context, 'faa_services', {})
    service = services.get(name)
    authority = None if service is None else service.authority
    if authority is None:
        runtime = getattr(ctx.context, 'relay_runtime', None)
        if runtime is not None:
            from mesh.control.native_faa_paging import checkpoint_samples
            from mesh.runtime.committed_reads import ReadBudget
            from mesh.runtime.native_faa_origin import NativeSeedIssuer
            if checkpoint_samples(getattr(runtime, 'ro', None)):
                service = runtime.composition.native_seed_services.get(name)
                issuer = None if service is None else service.authority
                if type(issuer) is NativeSeedIssuer:
                    authority = issuer.authority(ReadBudget(ctx.deadline, ctx.cancel), committed=True)
    if authority is None:
        raise DynError(D.RETRY_NOT_LEADER, 'FAA authority is not the elected leader')
    if S.binding_of(vars(ctx.binding)) != authority.binding:
        raise DynError(D.WRONG_RUN, 'FAA handler run/lineage differs')
    return authority


def submit(ctx, raw):
    """Control class: admit a CID/digest after the caller's bulk Blob.Put."""
    request = _request(ctx, raw)
    S.FAA_SUBMIT.validate(request)
    from mesh.control.native_faa_paging import checkpoint_samples
    runtime = getattr(ctx.context, 'relay_runtime', None)
    with ExitStack() as scope:
        if checkpoint_samples(getattr(runtime, 'ro', None)):
            scope.enter_context(runtime.store.request_deadline(ctx.deadline))
            scope.enter_context(runtime.store.request_cancellation(ctx.cancel))
        result = _authority(ctx, request['name']).submit(ctx, request)
    return HandlerResult(result.status,
        cbor.encode({'revision': result.revision, 'receipt': result.receipt}) if result.ok else b'')


def outcome_query(ctx, raw):
    request = _request(ctx, raw)
    S.FAA_QUERY.validate(request)
    if S.binding_of(request) != S.binding_of(vars(ctx.binding)):
        raise DynError(D.WRONG_RUN, 'FAA query lineage differs')
    # Read-only outcome queries do not require a live election; the retained
    # read authority remains usable after the leader crashes (A7).
    authorities = getattr(ctx.context, 'faa_outcome_readers', {})
    authority = authorities.get(request['name'])
    if authority is None:
        authority = _authority(ctx, request['name'])
    if S.binding_of(vars(ctx.binding)) != authority.binding:
        raise DynError(D.WRONG_RUN, 'FAA outcome context differs')
    result = authority.query(request['q'])
    return HandlerResult(result['status'], cbor.encode({k: v for k, v in result.items() if v is not None})
                         if result['receipt'] is not None else b'')


def version_fetch(ctx, raw):
    """Compatibility Python entry to the single exact Get implementation."""
    from mesh.runtime.backbone.dyn_handlers.publication import FetchFaaVersion
    return FetchFaaVersion(ctx, raw)


def register(dispatcher, context):
    composition = getattr(context, 'service_composition', None)
    for name, service in getattr(context, 'faa_services', {}).items():
        if name not in ('indexer', 'router'):
            raise DynError(D.REFUSED_POLICY, 'unrecognized FAA service')
        if composition is not None:
            if composition.faa_services.get(name) is not service:
                raise DynError(D.REFUSED_POLICY, 'FAA service differs from production composition')
        else:
            # Retained pre-composition fixture callers. A production runtime
            # binds service_composition and must never start this service twice.
            dispatcher.register_lifecycle(service.start, service.stop)
    dispatcher.register_handler('DynFAA', 'Submit', submit, max_body=S.CONTROL_BYTES)
    dispatcher.register_handler('DynFAA', 'Query', outcome_query, max_body=S.CONTROL_BYTES)
