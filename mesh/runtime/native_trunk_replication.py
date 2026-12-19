"""Read the original cold model and full receiver on the serving disk before signing."""
import hashlib
import os

from mesh.control import schema as S
from mesh.control.native_state_policy import GROUP_PAGES, PAGE_BYTES
from mesh.control.native_trunk_model import RECEIVER_PAGES, validate
from mesh.runtime.fleet_native_objects import checked
from mesh.runtime.join_control_pack import require
from mesh.runtime.native_trunk_model import _index
from mesh.wire import cbor, envelope, ids
from mesh.wire.status import DynStatus as D


def measure(run, inventory, frag, fetch, *, boundary):
    policy = validate(run)
    require(policy['v'] in (3, 4, 5) and type(inventory) is bytes and len(inventory) <= S.CONTROL_BYTES, D.REFUSED_POLICY)
    binding = S.binding_of(run)
    run_cid = ids.cid(S.RUN_OBJECTS.encode(run))

    def physical(cid):
        boundary()
        return checked(fetch, cid)

    _, index = _index(run, physical)
    value = cbor.decode(inventory)
    fragments = value.get('fragments') if type(value) is dict else None
    require(type(fragments) is list and len(fragments) == len(index['fragments'])
            and value == dict(v=1, kind='native-initial-trunk-copies', **binding, run_object_cid=run_cid,
                              index_cid=policy['index_cid'], fragments=fragments)
            and physical(ids.cid(inventory)) == inventory and type(frag) is int and 0 <= frag < len(fragments),
            D.REFUSED_BINDING)
    return measure_fragment(run, frag, fragments[frag], fetch, boundary=boundary)


def measure_fragment(run, frag, root, fetch, *, boundary):
    policy = validate(run)
    binding = S.binding_of(run)
    run_cid = ids.cid(S.RUN_OBJECTS.encode(run))
    def physical(cid):
        boundary()
        return checked(fetch, cid)
    _, index = _index(run, physical)
    require(policy['v'] in (3, 4, 5) and type(frag) is int and 0 <= frag < len(index['fragments'])
            and ids.is_cid(root), D.REFUSED_BINDING)
    model_cid = index['fragments'][frag]
    model = cbor.decode(physical(model_cid))
    state = cbor.decode(physical(root))
    require(type(model) is dict and set(model) == {'v','kind',*binding,'frag','export_cid','layout_cid',
            'model_cid','fragment_digest','byte_length','pages'} and type(state) is dict and set(state) ==
            {'v','kind',*binding,'run_object_cid','model_cid','frag','term','version','byte_length','groups',
             'state_cid','state_digest','rank_digests'} and type(state['groups']) is list
            and type(state['rank_digests']) is list and type(model['pages']) is list
            and type(state['v']) is int and type(model['v']) is int and model['v'] == state['v'] == 1
            and type(state['byte_length']) is int and len(state['groups']) <=
                (run['state_paging']['max_pages'] + GROUP_PAGES-1)//GROUP_PAGES
            and model['kind'] == 'native-trunk-model' and state['kind'] == RECEIVER_PAGES
            and S.binding_of(model) == S.binding_of(state) == binding and model['frag'] == state['frag'] == frag
            and model['export_cid'] == policy['export_cid'] and model['layout_cid'] == policy['layout_cid']
            and state['run_object_cid'] == run_cid and state['model_cid'] == model_cid
            and (state['term'], state['version']) == (1, 0) and len(state['rank_digests']) == 1,
            D.REFUSED_BINDING)
    def stream(pages, size, expected):
        require(type(size) is int and 0 < size <= run['state_paging']['max_state_bytes'], D.REFUSED_LIMIT)
        remaining = size
        digest = hashlib.sha256()
        for cid in pages:
            part = physical(cid)
            require(len(part) == min(PAGE_BYTES, remaining), D.REFUSED_DIGEST)
            digest.update(part)
            remaining -= len(part)
        require(remaining == 0 and ids.CID_PREFIX + digest.digest() == expected, D.REFUSED_DIGEST)
    def receiver_pages():
        remaining = (state['byte_length'] + PAGE_BYTES - 1) // PAGE_BYTES
        for group_cid in state['groups']:
            row = cbor.decode(physical(group_cid))
            pages = row.get('pages') if type(row) is dict else None
            require(type(pages) is list and row == dict(v=1, kind='native-trunk-receiver-group', pages=pages)
                    and 0 < len(pages) == min(GROUP_PAGES, remaining), D.REFUSED_BINDING)
            remaining -= len(pages)
            yield from pages
        require(remaining == 0, D.REFUSED_DIGEST)
    stream(model['pages'], model['byte_length'], model['model_cid'])
    stream(receiver_pages(), state['byte_length'], state['state_cid'])
    require(state['state_cid'] == ids.CID_PREFIX + state['state_digest'], D.REFUSED_DIGEST)
    boundary()
    return dict(run_object_cid=run_cid, export_cid=policy['export_cid'], frag=frag, term=1, version=0,
                model_cid=model_cid, state_pages_cid=root, state_cid=state['state_cid'],
                rank_digests=state['rank_digests'])


def receipt_body(run, effect, peer, domain):
    return dict(v=1, **S.binding_of(run), object_kind='native-trunk-initial', object_id=str(effect['frag']),
                version=0, replica=peer, failure_domain=domain, fsync=True, bytes_cid=effect['state_cid'],
                readback_digest=effect['state_cid'][len(ids.CID_PREFIX):], effect=effect)


def durable_measure(run, original, frag, sink, *, boundary):
    from mesh.runtime.backbone.dyn_relay.runtime import CIDStore
    require(type(sink) is CIDStore, D.REFUSED_RECEIPT)
    def read(cid):
        require(ids.is_cid(cid), D.REFUSED_BINDING)
        boundary()
        try:
            with (sink.directory/cid.hex()).open('rb') as physical:
                os.fsync(physical.fileno())
                raw = physical.read(S.BULK_BYTES+1)
        except OSError as exc:
            from mesh.wire.status import DynError
            raise DynError(D.RETRY_UNAVAILABLE, 'cold trunk serving file unavailable') from exc
        require(len(raw) <= S.BULK_BYTES and ids.cid(raw) == cid, D.REFUSED_DIGEST)
        return raw
    effect = measure(run, original, frag, read, boundary=boundary)
    directory = os.open(sink.directory, os.O_RDONLY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)
    boundary()
    return effect


def copies(run, effect, receipts, relay):
    """Verify each original signature against its current committed relay and domain."""
    from mesh.runtime.backbone.dyn_handlers.publication import DURABILITY, RECEIPT_SET
    require(type(receipts) is list and len(receipts) == 2, D.REFUSED_RECEIPT)
    peers, domains = [], []
    for signed in receipts:
        body = DURABILITY.validate(envelope.open_envelope(signed)['_body'])
        peer = body['replica']
        pub = peer[-32:]
        require(ids.peer_id(pub) == peer, D.REFUSED_RECEIPT)
        verified = envelope.verify('durability-receipt', signed, pub).body
        certified = relay(peer)
        domain = certified['failure_domain']
        require(certified['peer_id'] == peer and certified['status'] == 'active'
                and verified == receipt_body(run, effect, peer, domain), D.REFUSED_RECEIPT)
        peers.append(peer)
        domains.append(domain)
    require(len(set(peers)) == len(set(domains)) == 2, D.REFUSED_RECEIPT)
    return RECEIPT_SET.validate(dict(v=1, **S.binding_of(run), object_kind='native-trunk-initial',
        object_id=str(effect['frag']), version=0, effect_input_digest=ids.sha256(cbor.encode([effect, effect])),
        receipt_bytes=receipts, replica_ids=peers, failure_domains=domains, count=2, cid=ids.cid(cbor.encode(receipts)),
        state_digest=effect['state_cid'][len(ids.CID_PREFIX):], single_copy=False, term=1))


def ack(ctx, request):
    from mesh.runtime.backbone.dyn_handlers.publication import DURABILITY, _service
    from mesh.runtime.backbone.dyn_service import HandlerResult
    from mesh.runtime.committed_reads import ReadBudget
    from mesh.runtime.fleet_native_registry import inventory
    from mesh.runtime.native_ready_publication import authorize, keys
    service = _service(ctx)
    run = service.ro
    policy = validate(run)
    require(policy['v'] in (3, 4, 5) and set(request) == {'kind', 'frag', 'source'}
            and request['source'] == policy['export_cid'], D.REFUSED_BINDING)
    runtime = ctx.context.relay_runtime
    original = getattr(runtime, 'native_trunk_copy_inventory', None)
    require(type(original) is bytes and run == runtime.ro, D.RETRY_UNAVAILABLE)
    peer = ids.peer_id(runtime.node.node_pubkey)
    pid, inc = ctx.participant_id, ctx.incarnation
    registry = inventory(checked(runtime._cpu_source_blob, run['native_exports_cid']), run)
    matches = [row for row in registry['exports'] if row['cid'] == policy['export_cid']]
    require(len(matches) == 1, D.REFUSED_RECEIPT)
    origin = matches[0]
    require((origin['participant_id'], origin['incarnation']) == (pid, inc), D.REFUSED_ROLE)
    budget = ReadBudget(ctx.deadline, ctx.cancel)
    def guard():
        budget.check()
        reads = service._read(service.p, ['lineage', 'policy', *service.auth_keys(pid, inc),
                                         *keys(pid), S.rest('relay-copy', peer)])
        tx = service._base(reads, service.p)
        member = authorize(service, reads, tx, pid, inc)
        require(origin['capacity_class'] == member['capacity_class'] and member['node_pubkey'] == ctx.signer_key
                and member['package_digest'] == ctx.package_digest, D.REFUSED_AUTH)
        require(reads.decoded('policy', S.POLICY_COPIES)['run_status'] in ('OPENING', 'GENESIS'), D.REFUSED_STATE)
        record = service._replica(reads, peer, tx)
        require(service.store.txn(tx.compares, []).succeeded, D.REFUSED_PREDECESSOR)
        budget.check()
        return record, tx
    with service.store.request_deadline(budget.deadline), service.store.request_cancellation(budget.cancel):
        replica, tx = guard()
        effect = durable_measure(run, original, request['frag'], runtime.sink, boundary=budget.check)
        fresh, current = guard()
        require(fresh == replica and current.compares == tx.compares and
                ids.peer_id(envelope.pubkey_of_seed(runtime.node.seed)) == peer, D.REFUSED_PREDECESSOR)
        signed = envelope.sign('durability-receipt', DURABILITY.encode(
            receipt_body(run, effect, peer, replica['failure_domain'])), runtime.node.seed)
        budget.check()
        return HandlerResult(D.OK, signed)
