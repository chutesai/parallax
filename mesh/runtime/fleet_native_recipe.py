"""Explicit class projections under one signed mixed-fleet recipe CID.

The container changes no optimizer, codec or sync math. Old direct recipe
bindings retain exact byte equality. Only this separately versioned container
may select distinct, independently pinned native representations.
"""
from mesh.control import schema as S
from mesh.runtime.fleet_formats.tensors import pack
from mesh.runtime.join_control_pack import require
from mesh.wire import ids
from mesh.wire.status import DynStatus as D


KIND = 'native-fleet-recipe-v1'


def validate(parent):
    require(type(parent) is dict and set(parent) == {'v','kind','recipes'} and
        type(parent['v']) is int and parent['v'] == 1 and parent['kind'] == KIND and
        type(parent['recipes']) is dict and set(parent['recipes']) == set(S.PRODUCTION_CLASSES) and
        all(ids.is_cid(cid) for cid in parent['recipes'].values()),
        D.REFUSED_POLICY,'explicit native recipe container required')
    return parent


def check(recipe,common_cid,capacity_class,read_parent):
    require(not (type(recipe) is dict and recipe.get('kind') == KIND), D.REFUSED_POLICY,
            'native export must carry the selected class recipe')
    check_digest(ids.cid(pack(recipe)), common_cid, capacity_class, read_parent)


def check_digest(recipe_cid, common_cid, capacity_class, read_parent):
    require(capacity_class in S.PRODUCTION_CLASSES and ids.is_cid(recipe_cid) and ids.is_cid(common_cid),
            D.REFUSED_POLICY)
    if recipe_cid == common_cid:return
    parent = validate(read_parent(common_cid))
    require(ids.cid(pack(parent)) == common_cid and parent['recipes'][capacity_class] == recipe_cid,
        D.REFUSED_POLICY,'native recipe differs from the signed class projection')


def bundle(*,spark_recipe,mlx_recipe):
    return dict(v=1,kind=KIND,recipes={
        'spark-gb10-128':ids.cid(pack(spark_recipe)),
        'm5max-128':ids.cid(pack(mlx_recipe))})
