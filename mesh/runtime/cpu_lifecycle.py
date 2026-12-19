"""Signed CPU lifecycle seed recipe, using the original full numerical codecs.

This execution profile is deliberately explicit and never hardware evidence.
The embedding's first two rows seed the auxiliary indexer/router matrices; the
complete initialized embedding supplies the F state. None of these snapshots
authorizes publication, READY, installation or a productive G completion.
"""
from mesh.control import schema as S
from mesh.runtime.join_control_pack import require
from mesh.wire import cbor, ids
from mesh.wire.status import DynStatus as D


SEED_POLICY = dict(v=1, mode='cpu-full-lifecycle-v1', seed_recipe='embedding-prefix-v1',
              trunk_fragments=1, faa_names=['indexer', 'router'])
POLICY = dict(SEED_POLICY,v=2,mode='cpu-full-lifecycle-v2',
    faa_work_recipe='masked-prefix-ce-v1',router_min_tokens=21)


def check(run):
    from mesh.runtime.fleet_cpu_state import seal
    seal(run)
    require(run.get('cpu_lifecycle') in (SEED_POLICY,POLICY) and 'cpu_ownership' in run
        and run['cpu_execution']['v'] == 2 and 'verification_policy' not in run,
        D.REFUSED_POLICY, 'original signed CPU lifecycle recipe required')


def work_policy(run):
    check(run)
    require(run['cpu_lifecycle'] == POLICY,D.REFUSED_POLICY,
        'separately signed CPU auxiliary work recipe required')


def _recipe(run, fetch):
    check(run)
    raw = fetch(run['model']['recipe_cid'])
    require(type(raw) is bytes and ids.cid(raw) == run['model']['recipe_cid'], D.REFUSED_DIGEST)
    return raw


def initialize(run, fetch):
    from mesh.participant.backends.cpu import CpuEmbedding
    return CpuEmbedding(run, recipe_raw=_recipe(run,fetch))


def faa_seed(run, name, fetch):
    from mesh.runtime import indexer_faa, router_faa
    from mesh.participant.backends.cpu import CpuEmbedding
    require(name in POLICY['faa_names'], D.REFUSED_BINDING)
    prefix = CpuEmbedding.initial_prefix(run, recipe_raw=_recipe(run,fetch))
    # Fresh private CPU storage; the published embedding is never mutated.
    weights = {'embedding-prefix': prefix.detach().clone()}
    if name == 'indexer':
        state = indexer_faa.initialize_state(weights, run_id=run['run_id'], generation=run['lineage_id'])
        return indexer_faa.encode_state(state)
    config = (router_faa.RouterFAAConfig(min_tokens=POLICY['router_min_tokens'])
        if run['cpu_lifecycle'] == POLICY else None)
    state = router_faa.initialize_state(weights, run_id=run['run_id'], generation=run['lineage_id'],config=config,
        layout_sha=indexer_faa.layout_hash(weights))
    return router_faa.encode_state(state)


@cbor.bulk_decoding_scope()
def trunk_seed(run, fetch):
    from mesh.participant.backends.cpu_owner import CpuOwnerState
    backend = initialize(run, fetch)
    owner = CpuOwnerState(backend)
    try:
        state, values = owner.capture_with_values()
    finally:
        # This independent initializer owns its backend. Release the resident
        # adapter link after capture so each full readiness read frees its
        # private embedding and optimizer even when the capture refuses.
        del backend._owner_state
    # F has its own independent parent identity; it is not an E head.
    # Receiver preflight uses the original initialized lineage (zero head).
    from mesh.runtime.fleet_formats.consumer import ReceiverSchema, prepare_install, _tensor_layouts
    from mesh.runtime.fleet_formats import adapters as A, tensors as F
    # The physical capture has already decoded and validated both slots. Its
    # layouts are the receiver templates. The independent install preflight
    # below still decodes every transferred component and compares its layout.
    slots = {key:A.layout_of(row) for key,row in values.items()}
    specs = {}
    for key, value in slots.items():
        for path, tensor in _tensor_layouts(value, key):
            axes = ('vocabulary_row', 'hidden') if len(tensor.shape) == 2 else ('rng_byte',)
            specs[path] = F.TensorSpec('/'.join(map(str,path[2:])), tensor.dtype, tensor.shape, axes)
    receiver = ReceiverSchema(state.geometry, 0, slots, {}, specs, specs)
    vector = cbor.encode([])
    return prepare_install(state, receiver=receiver, expected_digest=state.state_digest,
        expected_lineage=next(data for l,_,data in state._rows(state.component('publication_lineage')) if l is None),
        consumed_vector_cid=ids.cid(vector), expected_bookkeeping_vector=vector)
