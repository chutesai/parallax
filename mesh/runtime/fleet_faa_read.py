"""Canonical FAA Get and replica readback shared by installed trainer hosts."""
import time
from types import SimpleNamespace

from mesh.control import projection as P, schema as S
from mesh.runtime.backbone.client import faa_version_request
from mesh.runtime.join_control_pack import require
from mesh.wire import envelope, ids
from mesh.wire.status import DynStatus as D


def read_exact(fleet, cut, record, *, deadline, cancel, peer=None, page=None):
    require(S.binding_of(record) == cut.binding, D.WRONG_RUN)
    selector = dict(v=1,**cut.binding,kind='faa-version',**{k:record[k] for k in
        ('name','term','version','round','cohort_digest','proposal_cid','proposal_digest')})
    if page is not None:
        from mesh.runtime.native_faa_pages import index_for
        cid, index = index_for(record, cut._run, cut.blob)
        require(type(page) is int and 0 <= page < len(index['page_cids']), D.REFUSED_LIMIT)
        selector = dict(kind='faa-version-page', selector=selector, index_cid=cid, index=page,
                        page_cid=index['page_cids'][page])
    transport = fleet.owner.transport
    expected = S.FAA_STATE_METADATA.validate({f.name:record[f.name] if f.name != 'v' else 2
        for f in S.FAA_STATE_METADATA.fields})
    def verify_state(signed,*,deadline):
        require(time.monotonic() < deadline,D.REFUSED_DEADLINE)
        verified = envelope.verify('faa-state',signed,
            lambda kid:cut.keeper.trust.control_service_key(cut.binding['lineage_id'],kid))
        require(S.FAA_STATE_METADATA.validate(verified.body) == expected,D.REFUSED_BINDING)
        cut._check_current()
        return verified
    target = {} if peer is None else dict(peer_id=peer)
    request = faa_version_request(transport.signer, selector, deadline=deadline)
    sequence = envelope.open_envelope(request.signed_rpc_auth)['_body']['sequence']
    try:
        with transport.wire.scope(deadline=deadline, cancel=cancel, **target):
            fetch = getattr(transport.wire,'faa_exact',None)
            if fetch is not None:
                header,raw = fetch(request,deadline=deadline,verify_state=verify_state,cancel=cancel)
            else:
                # The production JoinedLearner owns the original PooledJoinRpc.
                # Reuse its pool/channels/scope, as the bulk Put adapter does;
                # never create a second signer, client pool or transport identity.
                from mesh.runtime.fleet_owner import OwnerWire
                header,raw = OwnerWire.faa_exact(transport.wire,request,deadline=deadline,
                    verify_state=verify_state,cancel=cancel)
    finally:
        # This pure Get has completed every transport attempt under its original auth.
        transport.signer.forget_reply('Get', sequence)
    require(header['record'] == record, D.REFUSED_DIGEST)
    if page is None:
        require(ids.cid(raw) == record['state_cid'] and ids.sha256(raw) == record['state_digest'], D.REFUSED_DIGEST)
    else:
        require(ids.cid(raw) == selector['page_cid'], D.REFUSED_DIGEST)
    return header, raw


def verify_copies(cut, record, raw):
    require(ids.cid(raw) == record['state_cid'] and ids.sha256(raw) == record['state_digest'], D.REFUSED_DIGEST)
    return verify_commitments(cut, record)


def verify_commitments(cut, record):
    from mesh.runtime.backbone.dyn_handlers.publication import RECEIPT_SET
    from mesh.runtime.indexer_faa_authority import _verify_copy_commitments
    class Rows:
        def get(self,key):
            schema = RECEIPT_SET if key.startswith('receipt/') else P.SOURCE_COPY
            return SimpleNamespace(value=cut.record('services',key,schema).raw)
    return _verify_copy_commitments(Rows(), name=record['name'], version=record['version'],
                                   record=record, binding=cut.binding, read_blob=cut.blob)
