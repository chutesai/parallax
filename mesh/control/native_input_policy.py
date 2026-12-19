"""Signed native T-30 input settlement, separate from productive work.

Complete's original sealed corpus parts account INPUT tokens. Native numerical
work, masked-token counts, F/E/FAA admissions and probation require their own
authenticated producers. This policy cannot enable or stand in for any of them.
"""
from mesh.wire.status import DynError, DynStatus as D


POLICY = dict(v=1, mode='sealed-input-only-v1')


def validate(run):
    from mesh.control import schema as S
    policy = run.get('native_input_completion')
    shape_id = run.get('model', {}).get('shape_id') if isinstance(run, dict) else None
    opt = isinstance(run, dict) and isinstance(run.get('model'), dict) and run['model'].get('optimized_recipe') is True
    valid_shape = shape_id in S.OPTIMIZED_PRODUCTION_SHAPES if opt else shape_id == 'fine3_f7168_k10'
    from mesh.control import open_admission as OA
    has_exports_or_open = isinstance(run, dict) and ('native_exports_cid' in run or OA.is_open_admission(run))
    if (type(policy) is not dict or set(policy) != set(POLICY) or
            type(policy.get('v')) is not int or policy != POLICY or
            run.get('execution_profile') != 'production' or run.get('rank_count') != 1 or
            not valid_shape or
            not has_exports_or_open or 'cpu_execution' in run):
        raise DynError(D.REFUSED_POLICY, 'native input completion requires its exact signed policy')
    return policy


def optional(run):
    if 'native_input_completion' in run:
        validate(run)
