"""Closed input-job grammar for the signed native replay recipient policy.

These records transport inputs and observations. They are never numerical
WORK, a grant duplicate, productive evidence or an installation permission.
"""
from mesh.control import schema as S
from mesh.control.native_worker_policy import validate
from mesh.runtime.join_control_pack import require
from mesh.wire import cbor, ids
from mesh.wire.status import DynStatus as D


JOB = 'native-replay-job'
OBSERVATION = 'native-replay-observation'
CHUNK_BYTES = 512 << 10
MAX_MANIFEST = 16 << 20
TRANSPORT_RESERVE_BYTES = 8 << 20
MAX_METADATA_BYTES = 1 << 20
MAX_CONTEXT_BYTES = S.CONTROL_BYTES - 8192
FIELDS = {'v', 'run_genesis_id', 'run_id', 'lineage_id', 'run_object_cid',
    'participant_id', 'incarnation', 'worker_pid', 'worker_inc', 'sequence',
    'capacity_class', 'package_digest', 'source', 'manifest_cid', 'chunks',
    'expiry_unix_ms'}


def job(value, run):
    workers = validate(run)['workers']
    require(all(run['native_replay_inputs']['checkpoint_quota_bytes'] +
        row['max_scratch_bytes'] + TRANSPORT_RESERVE_BYTES <= 80 << 30 for row in workers),
        D.REFUSED_LIMIT, 'native input transport retains space inside the original shared storage ceiling')
    from mesh.control.native_faa_paging import basis_required, basis_records
    backward = 'native_faa_backward' in run
    basis = basis_required(run)
    samples = run.get('native_faa_backward', {}).get('v') == 3
    require(type(value) is dict and type(value.get('v')) is int and value['v'] in (1, 2, 3) and
        set(value) == FIELDS | ({'samples_cid'} if samples else set()) | ({'faa_bases'} if basis else set()) | ({'backward_cid'} if backward else set()) | ({'batch', 'predecessor'} if value['v'] == 3 else
            {'batch'} if value['v'] == 2 else set()) and
        S.binding_of(value) == S.binding_of(run), D.REFUSED_BINDING)
    if samples:
        require(type(value['samples_cid']) is bytes and (value['samples_cid'] == b'' or ids.is_cid(value['samples_cid'])), D.REFUSED_DIGEST)
    if basis:
        basis_records(value['faa_bases'])
    if backward:
        require(value['v'] in (2, 3) and (type(value['backward_cid']) is bytes and (value['backward_cid'] == b'' or ids.is_cid(value['backward_cid']))),
                D.REFUSED_POLICY)
    if value['v'] in (2, 3):
        from mesh.runtime.fleet_native_input import validate_observation
        validate_observation(value['batch'])
    require(all(ids.is_cid(value[k]) for k in ('run_object_cid', 'source', 'manifest_cid')) and
        all(ids.is_hex64(value[k]) for k in ('participant_id', 'worker_pid')) and
        value['participant_id'] != value['worker_pid'] and
        all(type(value[k]) is int and 0 < value[k] <= cbor.UINT64_MAX
            for k in ('incarnation', 'worker_inc', 'sequence', 'expiry_unix_ms')) and
        value['sequence'] <= run['replay_window_keys'] and
        type(value['capacity_class']) is str and value['capacity_class'] in S.PRODUCTION_CLASSES and
        type(value['package_digest']) is bytes and len(value['package_digest']) == 32,
        D.REFUSED_BINDING)
    from mesh.control.native_learner_roster import admit
    admit(run, value['participant_id'], value['incarnation'])
    if value['v'] == 3:
        from mesh.control.native_predecessor import enabled, reference
        require(enabled(run), D.REFUSED_POLICY)
        reference(value['predecessor'], value['sequence'])
        require(value['batch']['batch_id'] == value['sequence'], D.REFUSED_PREDECESSOR)
    chunks = value['chunks']
    require(type(chunks) is list and 0 < len(chunks) <= MAX_MANIFEST // CHUNK_BYTES and
        all(type(row) is dict and set(row) == {'cid', 'size'} and ids.is_cid(row['cid']) and
            type(row['size']) is int and 0 < row['size'] <= CHUNK_BYTES for row in chunks) and
        all(row['size'] == CHUNK_BYTES for row in chunks[:-1]), D.REFUSED_LIMIT)
    return value


def manifest(raw, value):
    """Bind the complete byte stream, never just its first uploaded fragment."""
    require(type(raw) is bytes and 0 < len(raw) <= MAX_MANIFEST and
        ids.cid(raw) == value['manifest_cid'] and
        value['chunks'] == [dict(cid=ids.cid(raw[i:i + CHUNK_BYTES]), size=len(raw[i:i + CHUNK_BYTES]))
            for i in range(0, len(raw), CHUNK_BYTES)], D.REFUSED_DIGEST)
    from mesh.runtime.fleet_formats.tensors import unpack
    from mesh.runtime.fleet_native_recompute_factories import input_fields
    body = unpack(raw)
    input_fields(body)
    require(body.get('faa_bases') == value.get('faa_bases'), D.REFUSED_PREDECESSOR)
    require(all(body[k] == value[k] for k in ('participant_id', 'incarnation', 'capacity_class', 'source')),
        D.REFUSED_BINDING)
    if body['v'] == 3 or value['v'] == 3:
        from mesh.control.native_predecessor import reference
        require(body['v'] == value['v'] == 3 and body['sequence'] == value['sequence'], D.REFUSED_BINDING)
        predecessor = body['predecessor']
        reference(b'' if predecessor is None else dict(sequence=body['sequence']-1,
            record_cid=ids.cid(predecessor['raw'])), body['sequence'])
        require(value['predecessor'] == (b'' if predecessor is None else dict(sequence=body['sequence']-1,
            record_cid=ids.cid(predecessor['raw']))), D.REFUSED_PREDECESSOR)
    return body


def result_fields(observed):
    return {'before', 'after', 'batch_digest', 'optimizer_committed', 'actual_tokens'} | (
        {'backward_cid'} if 'backward_cid' in observed else set()) | ({'samples_cid'} if 'samples_cid' in observed else set())


def numerical_result(observation):
    return {k: observation[k] for k in result_fields(observation)}


def measured(result, signed_job):
    return observation(dict(v=3 if 'samples_cid' in result else 2 if 'backward_cid' in result else 1,
                            job_cid=ids.cid(signed_job), **result), signed_job)


def observation(value, signed_job):
    from mesh.wire import envelope
    from mesh.runtime.fleet_native_recompute import decode_result
    job = envelope.open_envelope(signed_job)['_body']
    samples = 'samples_cid' in job
    backward = 'backward_cid' in job
    require(type(value) is dict and type(value.get('v')) is int and value['v'] == (3 if samples else 2 if backward else 1)
            and set(value) == {'v', 'job_cid', *result_fields(job)} and value['job_cid'] == ids.cid(signed_job)
            and type(value['batch_digest']) is bytes and len(value['batch_digest']) == 32
            and type(value['actual_tokens']) is int and 0 <= value['actual_tokens'] <= cbor.UINT64_MAX
            and type(value['optimizer_committed']) is bool, D.REFUSED_BINDING)
    if backward:
        require(value['backward_cid'] == job['backward_cid'], D.REFUSED_DIGEST,
                'independent backward measurement differs from the original learner job')
    if samples:
        require(value['samples_cid'] == job['samples_cid'], D.REFUSED_DIGEST)
    result = decode_result({k: v for k, v in value.items() if k not in ('v', 'job_cid')})
    from mesh.runtime.fleet_native_numerical import SPARK, MLX
    require(result.before['format'] == (SPARK if job['capacity_class'] == 'spark-gb10-128' else MLX), D.REFUSED_POLICY)
    return value
