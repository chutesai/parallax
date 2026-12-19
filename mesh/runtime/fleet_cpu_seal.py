"""Original CPU representation seal, independent of numerical installation.

The native metadata schema worker uses this same check without initializing
a tensor backend. State capture/installation still owns its original codecs.
"""
from mesh.control import schema as S
from mesh.wire import ids
from mesh.wire.status import DynError,DynStatus as D


def require(ok, detail='sealed CPU ownership state differs', status=D.REFUSED_BINDING):
    if not ok:
        raise DynError(status, detail)


def seal(run_object):
    from ops.fleet.artifacts.v2 import cpu_safe_point_recipe, cpu_seal, cpu_three_step_recipe
    from mesh.runtime.fleet_state_pages import policy
    policy(run_object)  # explicit authenticated profile opt-in
    width = S.cpu_model_width(run_object['model']['shape_cid'])
    shape, recipe, shape_cid, base_cid = cpu_seal(hidden=width)
    author = cpu_safe_point_recipe if S.cpu_lifetime_tokens(run_object) == 32 else cpu_three_step_recipe
    document, raw = author(S.binding_of(run_object), run_object['execution_profile'], hidden=width)
    recipe = dict(recipe)
    if run_object['model']['recipe_cid'] == ids.cid(raw):
        recipe['steps'] = document['steps']
    else:
        require(width == 8 and S.cpu_lifetime_tokens(run_object) == 24 and run_object['model']['recipe_cid'] == base_cid)
    require(run_object['geometry'] == dict(layers=1, experts=2, B=1, slots=2)
        and run_object['model'] == dict(v=1, shape_id=shape['shape_id'], tokenizer_id='o200k-d1',
            sequence_length=shape['sequence_length'], adapter_rank=2, shape_cid=shape_cid,
            recipe_cid=run_object['model']['recipe_cid']))
    return shape, recipe
