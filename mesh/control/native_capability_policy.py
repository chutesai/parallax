"""Signed per-subject native measurements under the common class recipe.

One class sample cannot attest two independently keyed Sparks. Version four
names each original subject's exact measurement and bounds without inventing
a class-wide identity or weakening the original qualification verifier.
"""
from mesh.control import schema as S
from mesh.runtime.join_control_pack import require
from mesh.wire import cbor
from mesh.wire.status import DynStatus as D


def validate(table, run):
    max_nodes = S.native_max_nodes(run)
    S._flat_record(table, (S.F('v', S.UINT, choices=(4,)),
        S.F('execution_profile', S.TSTR, choices=('production',)), S.F('shape_cid', S.CID),
        S.F('classes', S.MAP), S.F('subjects', S.ARRAY, max_len=max_nodes,
            iarray=('participant_id', 'incarnation'), elem=S.F('subject', S.MAP))))
    shape_id = run['model']['shape_id']
    valid_shape = (
        shape_id in S.OPTIMIZED_PRODUCTION_SHAPES
        if S.optimized_recipe_enabled(run)
        else shape_id == 'fine3_f7168_k10'
    )
    from mesh.control import open_admission as _OA_cap
    zero_ok = _OA_cap.allow_zero_learners(run)
    require(run['execution_profile'] == 'production' and run['rank_count'] == 1 and
        valid_shape and
        table['shape_cid'] == run['model']['shape_cid'] and
        set(table['classes']) == set(S.PRODUCTION_CLASSES) and
        (len(table['subjects']) == 0 if zero_ok else len(table['subjects']) >= 2),
        D.REFUSED_POLICY)
    for name, limits in table['classes'].items():
        S._validate_capability_class(name, limits, 3)
    if zero_ok:
        return table
    represented = set()
    measurements = set()
    for entry in table['subjects']:
        S._flat_record(entry, (S.F('participant_id', S.HEX64), S.POS_UINT('incarnation'),
            S.F('capacity_class', S.TSTR, choices=S.PRODUCTION_CLASSES), S.F('class_row', S.MAP)),
            versioned=False)
        name, limits = entry['capacity_class'], entry['class_row']
        S._validate_capability_class(name, limits, 3)
        common = table['classes'][name]
        shared = ('microbatch_tokens', 'accumulation', 'min_tokens_per_s', 'min_vram_bytes')
        if name == 'spark-gb10-128':
            shared += ('execution_recipe_id',)
        require(all(limits[k] == common[k] for k in shared), D.REFUSED_POLICY,
            'native subject must retain the original signed class recipe and floors')
        require(all(limits[k] <= common[k] for k in ('grant_token_cap', 'block_cap_1x', 'block_cap_2x')),
            D.REFUSED_CAPACITY, 'native subject may not exceed its signed class bounds')
        require(limits['benchmark_cid'] not in measurements, D.REFUSED_DUPLICATE,
            'independent subjects require their own exact native benchmark')
        measurements.add(limits['benchmark_cid'])
        if limits == common:
            represented.add(name)
    require(represented == set(S.PRODUCTION_CLASSES), D.REFUSED_BINDING,
        'each common class representative must be one exact declared subject')
    return table


def subject_row(
    table,
    name,
    participant_id,
    incarnation,
    *,
    run_object=None,
    admission_reader=None,
    now_ms=None,
):
    """Content selection only; original signatures/qualification still decide.

    Checks sealed v4 ``table['subjects']`` first (preserving legacy sealed tables
    unchanged). When absent and validator-signed open admission is enabled with
    a control-store ``admission_reader``, performs an O(1) fail-closed lookup
    against the participant's validator-signed, Merkle-proven capability page.
    """
    require(name in S.PRODUCTION_CLASSES and name in table['classes'], D.REFUSED_ROLE)
    if table['v'] != 4:
        return table['classes'][name]
    matches = [s for s in table['subjects'] if
        (s['participant_id'], s['incarnation'], s['capacity_class']) == (participant_id, incarnation, name)]
    if len(matches) == 1:
        return matches[0]['class_row']
    if run_object is not None and admission_reader is not None:
        from mesh.control import open_admission as OA
        if OA.is_enabled(run_object):
            from mesh.control import capability_pages as CP
            return CP.lookup_subject_row(
                admission_reader,
                table=table,
                run_object=run_object,
                capacity_class=name,
                participant_id=participant_id,
                incarnation=incarnation,
                now_ms=now_ms,
            )
    require(False, D.REFUSED_CAPACITY,
        'original native subject/incarnation absent from the signed class map')


def descriptor(*, shape_cid, classes, subjects):
    """Prepare unsigned bytes for the existing offline policy ceremony."""
    return cbor.encode(dict(v=4, execution_profile='production', shape_cid=shape_cid,
        classes=classes, subjects=cbor.sorted_iarray(subjects, ('participant_id', 'incarnation'))))
