"""Live placement predicates for the native opening import and release."""
from mesh.control import schema as S
from mesh.control.client import Cmp, prefix_end
from mesh.runtime.backbone.dyn_handlers import publication
from mesh.runtime.join_control_pack import require
from mesh.runtime.native_trunk_model import _index
from mesh.runtime.native_trunk_replication import measure_fragment
from mesh.runtime.native_trunk_retention import validate_original
from mesh.runtime.native_trunk_seed import seed_q, targets
from mesh.wire.status import DynStatus as D


def placement_pins(runtime, run_cid, revisions, *, revision, budget):
    run, store = runtime.ro, runtime.store
    placement = S.Partition(run['run_id'], 'placement')
    ownership = S.Partition(run['run_id'], 'ownership')
    # The caller verified the route map, source vector and common physical home.
    original = revisions['placement', '0']
    require(0 < original <= revision < (1 << 63) - 1, D.REFUSED_PREDECESSOR)
    guards = {}
    def read(partition, keys):
        budget.check()
        rows, _ = store.get_many([partition.key(k) for k in keys], revision=revision)
        selected = {}
        for key in keys:
            full = partition.key(key)
            row = rows[full]
            require(row is not None and row.lease == 0 and
                    row.mod_revision <= revisions[partition.domain, partition.partition],
                    D.REFUSED_PREDECESSOR, 'original native placement source moved')
            selected[key] = row
            # A positive MOD binds the exact physical value, including deletion
            # or a rewrite to the same bytes after this observation.
            guards[full] = Cmp(full, 'MOD', 'EQUAL', row.mod_revision)
        return selected

    def physical(cid):
        budget.check()
        return runtime._publication_blob(cid)

    _, index = _index(run, physical)
    fragments = range(len(index['fragments']))
    prefix = placement.key('home/')
    homes, _ = store.range_prefix(prefix, revision=revision, keys_only=True)
    require({row.key for row in homes} == {placement.key(f'home/{f}') for f in fragments},
            D.REFUSED_RECEIPT, 'live placement inventory differs from signed fragments')
    guards[prefix] = Cmp(prefix, 'CREATE', 'LESS', revision + 1,
                         range_end=prefix_end(prefix.encode()).decode())
    genesis = read(placement, ['genesis'])['genesis']
    for frag in fragments:
        keys = (*targets(frag), 'op/' + seed_q(run_cid, frag))
        originals = read(placement, keys)
        seed_row = originals[keys[0]]
        seed = S.NATIVE_TRUNK_SEED.decode(seed_row.value)
        require(seed['frag'] == frag and seed['run_object_cid'] == run_cid and
                seed['genesis'] == genesis.value and seed['source_revision'] == genesis.mod_revision and
                all(r.create_revision == r.mod_revision == seed_row.mod_revision and r.version == 1
                    for r in originals.values()), D.REFUSED_RECEIPT,
                'native placement sources must be the original seed decision')
        copies = publication.RECEIPT_SET.decode(seed['copies'])
        peers = read(ownership, [S.rest('relay-copy', peer) for peer in copies['replica_ids']])
        def certified(peer):
            return publication.relay_copy(peers[S.rest('relay-copy', peer)], peer, S.binding_of(run), physical)
        _, effect, _ = validate_original(run, seed, {k:r.value for k, r in originals.items()}, certified, physical)
        measured = measure_fragment(run, frag, seed['state_pages_cid'], physical, boundary=budget.check)
        require(measured == effect, D.REFUSED_DIGEST, 'physical native placement differs from its decision')
    budget.check()
    return tuple(guards.values())
