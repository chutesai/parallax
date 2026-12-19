"""RunObject binding for the cold numerical origin of both native FAA services."""
from mesh.wire import ids
from mesh.wire.status import DynError, DynStatus as D


NAMES = ('indexer', 'router')
SUCCESSOR = 'published-bf16-fp32-price-retain-local-optimizer-v1'


def validate(run):
    from mesh.control.native_faa_paging import validate as paging
    paging(run)
    value = run.get('native_faa_seed')
    successor = type(value) is dict and value.get('v') == 2
    required = {'v', 'mode', 'export_cid', 'states', 'indexes', 'configs'}
    if successor:
        required.add('successor_install')
    if (not ids.is_cid(run.get('native_exports_cid')) or type(value) is not dict
            or set(value) != required
            or type(value['v']) is not int or value['v'] not in (1, 2)
            or value['mode'] != ('native-cold-faa-v2' if successor else 'native-cold-faa-v1')
            or (successor and value['successor_install'] != SUCCESSOR)
            or not ids.is_cid(value['export_cid'])
            or type(value['states']) is not dict or set(value['states']) != set(NAMES)
            or not all(ids.is_cid(cid) for cid in value['states'].values())
            or type(value['indexes']) is not dict or set(value['indexes']) != set(NAMES)
            or not all(ids.is_cid(cid) for cid in value['indexes'].values())
            or type(value['configs']) is not dict or set(value['configs']) != set(NAMES)
            or not all(type(raw) is bytes and 0 < len(raw) <= 4096 for raw in value['configs'].values())):
        raise DynError(D.REFUSED_POLICY, 'invalid native FAA seed source or canonical kernel configuration')
    return value
