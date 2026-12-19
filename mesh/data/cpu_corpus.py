"""Declared tiny CPU corpus bytes, authenticated by the original signed manifest."""
from mesh.control import schema as S
from mesh.data.tiles import CorpusManifest,require
from mesh.wire import ids
from mesh.wire.status import DynStatus as D


def validate(value,*,run_object,control_key):
    S.CPU_CORPUS_TILE.validate(value)
    require(run_object is not None and run_object['v'] == 2 and 'cpu_execution' in run_object,D.REFUSED_POLICY)
    from mesh.runtime.fleet_cpu_seal import seal
    seal(run_object)
    manifest=CorpusManifest(value['manifest'],control_key)
    require(manifest.cid == run_object['corpus_manifest_cid']
        and S.binding_of(value) == S.binding_of(manifest.body) == S.binding_of(run_object),D.REFUSED_BINDING)
    require(len(manifest.body['tiles']) == 1,D.REFUSED_LIMIT)
    tile=manifest.body['tiles'][0]
    require(tile['cid'] == value['tile_cid'] and tile['token_count'] == 8 and tile['part_tokens'] == [8],D.REFUSED_BINDING)
    from mesh.data.fleet_stream import verify_le_u32_tile
    verify_le_u32_tile(tile,value['payload'],vocab=201216)
    return value['payload']


def prepare(run,manifest,fetch,control_key):
    if 'cpu_execution' not in run:return ()
    require(len(manifest.body['tiles']) == 1,D.REFUSED_LIMIT)
    tile=manifest.body['tiles'][0]
    value=dict(v=2,**S.binding_of(run),manifest=manifest.signed,tile_cid=tile['cid'],payload=fetch(tile['cid']))
    validate(value,run_object=run,control_key=control_key)
    return (S.CPU_CORPUS_TILE.encode(value),)


def payloads(run,deps,fetch,control_key):
    selected=[entry for entry in deps if entry['record'] == 'cpu-corpus-tile']
    require('cpu_execution' in run and len(selected) == 1,D.REFUSED_RECEIPT,
        'CPU corpus needs exactly one original manifest-bound tile source')
    entry=selected[0]
    raw=fetch(entry['cid'])
    require(type(raw) is bytes and ids.cid(raw) == entry['cid'],D.REFUSED_DIGEST)
    value=S.CPU_CORPUS_TILE.decode(raw)
    return {value['tile_cid']:validate(value,run_object=run,control_key=control_key)}
