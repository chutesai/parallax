"""Immutable class execution recipes, separate from the main optimizer recipe."""
from mesh.runtime.capability import (SPARK_DEFAULT_RECIPE as SPARK_DEFAULT_RECIPE, SPARK_DENSE_RECIPE,
                                     SPARK_EXECUTION_RECIPES, SPARK_FLEX_RECIPE)
from mesh.runtime.fleet_formats.tensors import require
from mesh.runtime.fleet_formats.spark_checkpoint import validate_recipe as validate

_workspace_configured = False
_deterministic_on = False


def add_determinism_arguments(parser):
    parser.add_argument('--sp9-deterministic-on', action='store_true',
                        help='restore the exact PyTorch deterministic dispatch profile')
    parser.add_argument('--sp9-deterministic-off', action='store_true',
                        help='compatibility no-op; deterministic dispatch is off by default')


def set_deterministic_mode(enabled):
    """Select global dispatch without changing the ordered reduction kernels."""
    import torch
    global _deterministic_on
    _deterministic_on = enabled
    torch.use_deterministic_algorithms(enabled)


def head_chunk(recipe_id):
    return 4096 if validate(recipe_id) == SPARK_FLEX_RECIPE else 1024


def configure(recipe_id, *, deterministic_on=None):
    """One device/rank per process; call before constructing resident tensors."""
    import os
    import torch
    global _workspace_configured
    if not torch.cuda.is_initialized():
        _workspace_configured = os.environ.get('CUBLAS_WORKSPACE_CONFIG') == ':4096:8'
    flex = validate(recipe_id) == SPARK_FLEX_RECIPE
    if flex:
        if torch.cuda.is_available():
            require(_workspace_configured and os.environ.get('CUBLAS_WORKSPACE_CONFIG') == ':4096:8',
                    'Flex class recipe requires CUBLAS_WORKSPACE_CONFIG=:4096:8 before CUDA initialization')
        else:
            os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
            _workspace_configured = True
        # GB10 shares host memory with the device. The default 20-worker
        # Inductor pool retains several GiB after compilation. Reuse compiled
        # programs with synchronous cache misses, without a resident pool.
        from torch._inductor import config as inductor_config
        inductor_config.compile_threads = 1
        from torch._dynamo import config
        config.recompile_limit = max(config.recompile_limit, 4096)
        config.accumulated_recompile_limit = max(config.accumulated_recompile_limit, 8192)
        # Every selected kernel writes its consumed outputs/workspaces. Filling
        # uninitialized allocations adds work; it does not order reductions.
        torch.utils.deterministic.fill_uninitialized_memory = False
    if torch.cuda.is_available():
        from . import ordered
        ordered.select(flex)
        set_deterministic_mode(flex and (_deterministic_on if deterministic_on is None else deterministic_on))
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = flex
        os.environ['MESH_DETERMINISTIC_BLOCK_ATTN_RES'] = '1' if flex else '0'
        os.environ['MESH_HEAD_DXLT384'] = '0'
        from .native import cached_head
        cached_head._dx384_on = False
        torch.backends.cuda.matmul.allow_tf32 = False
    else:
        set_deterministic_mode(False)
        os.environ['MESH_DETERMINISTIC_BLOCK_ATTN_RES'] = '1' if flex else '0'
        os.environ['MESH_HEAD_DXLT384'] = '0'
        torch.backends.cuda.matmul.allow_tf32 = False


def require_runtime(recipe_id):
    """Refuse process-global drift before native training mutates state."""
    import os
    import torch
    flex = validate(recipe_id) == SPARK_FLEX_RECIPE
    if not torch.cuda.is_available():
        require(os.environ.get('MESH_DETERMINISTIC_BLOCK_ATTN_RES', '0') == ('1' if flex else '0')
                and not torch.backends.cuda.matmul.allow_tf32,
                'Spark execution recipe runtime drift')
        return
    from . import ordered
    from .native import cached_head
    require(torch.are_deterministic_algorithms_enabled() == (flex and _deterministic_on)
            and ordered.selected() == flex
            and os.environ.get('MESH_DETERMINISTIC_BLOCK_ATTN_RES', '0') == ('1' if flex else '0')
            and not cached_head._dx384_on and not torch.backends.cuda.matmul.allow_tf32,
            'Spark execution recipe runtime drift')
    if flex and torch.cuda.is_available():
        require(os.environ.get('CUBLAS_WORKSPACE_CONFIG') == ':4096:8',
                'Spark deterministic workspace drift')


def require_binding(bindings, context):
    validate(context.execution_recipe_id)
    require(bool(getattr(bindings, 'optimized_recipe', False)) == bool(getattr(context, 'optimized_recipe', False)),
            'bindings/context optimized_recipe flag differs')
    require(bool(getattr(bindings, 'ordered_reductions', False)) == bool(getattr(context, 'ordered_reductions', False)),
            'bindings/context ordered_reductions flag differs')
    if bindings.device.startswith('cuda'):
        require(getattr(bindings, 'execution_recipe_id', None) == context.execution_recipe_id
                and getattr(getattr(bindings, 'model', None), 'execution_recipe_id', None) == context.execution_recipe_id,
                'model/binding/checkpoint execution recipe differs')


def context_record(row):
    """Only pre-versioned checkpoints acquire legacy defaults."""
    require(type(row) is dict, 'checkpoint context must be a map')
    out = dict(row)
    if 'execution_recipe_id' not in out:
        out['execution_recipe_id'] = SPARK_DENSE_RECIPE
    if 'optimized_recipe' not in out:
        out['optimized_recipe'] = False
    if 'ordered_reductions' not in out:
        out['ordered_reductions'] = False
    return out
