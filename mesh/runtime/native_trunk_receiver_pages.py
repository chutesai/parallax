"""Bounded encoding of an independently preflighted native F receiver at step zero.

The model, full receiver state and initialization outcome have separate CIDs.
The elected placement and physical copy verifiers own authority for the parent.
"""
from mesh.control import schema as S
from mesh.control.native_state_policy import GROUP_PAGES, PAGE_BYTES
from mesh.control.native_trunk_model import RECEIVER_PAGES, validate
from mesh.runtime.fleet_native_objects import checked
from mesh.runtime.join_control_pack import require
from mesh.runtime.native_trunk_model import _index
from mesh.wire import cbor, ids
from mesh.wire.status import DynStatus as D


def stage(run, frag, prepared, *, fetch, put, boundary):
    """Write pages one at a time. The sink must return the CID of the exact bytes."""
    policy = validate(run)
    require(policy['v'] in (2, 3, 4, 5), D.REFUSED_POLICY)
    boundary()
    _, index = _index(run, fetch)
    require(type(frag) is int and 0 <= frag < len(index['fragments']), D.REFUSED_BINDING)
    return encode(run, frag, index['fragments'][frag], prepared, put=put, boundary=boundary)


def encode(run, frag, model_cid, prepared, *, put, boundary):
    """Use the same canonical page layout on the serving relay and originating rank."""
    from mesh.runtime.fleet_formats.consumer import PreparedInstall
    require(type(prepared) is PreparedInstall and prepared.block == frag and len(prepared.rank_digests) == 1,
            D.REFUSED_BINDING)
    size = len(prepared.raw)
    require(0 < size <= run['state_paging']['max_state_bytes'], D.REFUSED_LIMIT)
    from mesh.runtime.backbone.dyn_handlers.trunk import checked_trunk_identity
    identity = checked_trunk_identity(prepared)
    data = memoryview(prepared.raw)

    def store(raw):
        boundary()
        cid = ids.cid(raw)
        require(0 < len(raw) <= S.BULK_BYTES and put(raw) == cid, D.REFUSED_DIGEST)
        boundary()
        return cid

    # Indices and the exact extent of every slice are committed by the
    # ordered group lists. Repeated identical data pages retain their indices.
    groups = []
    for first in range(0, size, GROUP_PAGES * PAGE_BYTES):
        end = min(size, first + GROUP_PAGES * PAGE_BYTES)
        group = [store(bytes(data[offset:min(offset + PAGE_BYTES, end)]))
                 for offset in range(first, end, PAGE_BYTES)]
        groups.append(store(cbor.encode(dict(v=1, kind='native-trunk-receiver-group', pages=group))))
    descriptor = dict(v=1, kind=RECEIVER_PAGES, **S.binding_of(run),
        run_object_cid=ids.cid(S.RUN_OBJECTS.encode(run)), model_cid=model_cid,
        frag=frag, term=1, version=0, byte_length=size, groups=groups,
        state_cid=ids.CID_PREFIX + identity.owner_state, state_digest=identity.owner_state,
        rank_digests=list(identity.ranks))
    raw = cbor.encode(descriptor)
    require(len(raw) <= S.CONTROL_BYTES, D.REFUSED_LIMIT)
    return store(raw)


def read_parent(cut, parent, prepared):
    """Match every original physical page to this receiver before accepting the parent."""
    def current():
        cut.budget.check()
        cut._check_current()

    current()
    S.TRUNK_PARENT_V2.validate(parent)
    require(S.binding_of(parent) == cut.binding and 'state_pages_cid' in parent
            and (parent['term'], parent['version']) == (1, 0), D.REFUSED_PREDECESSOR)
    root = checked(cut.blob, parent['state_pages_cid'])
    require(len(root) <= S.CONTROL_BYTES, D.REFUSED_LIMIT)
    descriptor = cbor.decode(root)
    fields = ('model_cid', 'frag', 'term', 'version', 'state_cid', 'state_digest', 'rank_digests')
    require(type(descriptor) is dict and all(k in descriptor and descriptor[k] == parent[k] for k in fields),
            D.REFUSED_DIGEST)

    def compare(raw):
        cid = ids.cid(raw)
        require(checked(cut.blob, cid) == raw, D.REFUSED_DIGEST)
        return cid

    measured = stage(cut._run, parent['frag'], prepared, fetch=cut.blob, put=compare, boundary=current)
    require(measured == parent['state_pages_cid'], D.REFUSED_DIGEST)
    current()
    return prepared.raw
