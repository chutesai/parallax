"""Explicit native state paging opt-in; CPU/sim policies stay unchanged."""
from mesh.wire.status import DynError, DynStatus as D


MAX_STATE_BYTES = 32 << 30
MAX_STAGING_BYTES = 80 << 30
PAGE_BYTES = 512 << 10
GROUP_PAGES = 1024


def validate(policy, run):
    from mesh.control import schema as S
    fields = {'v','format','max_state_bytes','page_bytes','max_pages','staging_quota_bytes'}
    shape_id = run.get('model', {}).get('shape_id') if isinstance(run, dict) else None
    opt_enabled = isinstance(run, dict) and isinstance(run.get('model'), dict) and run['model'].get('optimized_recipe') is True
    valid_shape = shape_id in S.OPTIMIZED_PRODUCTION_SHAPES if opt_enabled else shape_id == 'fine3_f7168_k10'
    if (type(policy) is not dict or set(policy) != fields or type(policy['v']) is not int or
            policy['v'] != 4 or policy['format'] != 'native-block-state-v1' or
            any(type(policy[k]) is not int for k in fields-{'format'}) or
            run.get('execution_profile') != 'production' or run.get('rank_count') != 1 or
            not valid_shape):
        raise DynError(D.REFUSED_POLICY,'signed native state paging profile differs')
    if not (0 < policy['max_state_bytes'] <= MAX_STATE_BYTES and policy['page_bytes'] == PAGE_BYTES):
        raise DynError(D.REFUSED_LIMIT,'native state/page bound differs')
    pages = (policy['max_state_bytes']+PAGE_BYTES-1)//PAGE_BYTES
    objects = pages+(pages+GROUP_PAGES-1)//GROUP_PAGES
    if (policy['max_pages'] != objects or
            not 2*(policy['max_state_bytes']+objects*4096) <= policy['staging_quota_bytes'] <= MAX_STAGING_BYTES):
        raise DynError(D.REFUSED_LIMIT,'native exact-state staging quotas differ')
    return policy
