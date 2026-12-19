"""Fuse BAR source/cotangent product and native-order D2048 row reduction (iter18).

Copied from the source learner's macos27/bar_da_fused/candidate.py
with path/parent deltas only: the parent capture is the local
bar_rms_scores capture (iter17) instead of the source's
bar_saved_stats capture, and SavedBAR/_functions/_tree come from the
local bar_saved_stats copy. The kernel SOURCE, the AST rewrite of the
v7 backward's `da = mx.sum(values * dy, axis=-1)` into the fused
native-order row reduction, and the reverse-AST exactness assert are
verbatim. The removed temporary is the FP32 [S,T,D] product (288 MiB
at S9/T4096); the source's strict component gate is bit-exact over
S1/2/3/8/9 with capture+VJP time reductions 6-12% at S>=2.
"""
import ast
import copy
from functools import lru_cache
from pathlib import Path
import types

STATS = {'fused_calls': 0, 'logical_temporary_bytes_removed': 0}
SOURCE = r'''
 uint tid=thread_position_in_threadgroup.x;
 uint warp=tid/32,lane=tid%32;
 uint row0=threadgroup_position_in_grid.x*4;
 threadgroup float partials[64];
 float totals[4];
 for(uint j=0;j<4;++j)totals[j]=0.f;
 for(uint j=0;j<4;++j){
  uint row=row0+j;
  for(uint k=0;k<4;++k){
   uint d=tid*4+k;
   float product=values[row*2048+d]*dy[(row%T)*2048+d];
   totals[j]=product+totals[j];
  }
 }
 for(uint j=0;j<4;++j){
  totals[j]=simd_sum(totals[j]);
  if(lane==0)partials[warp*4+j]=totals[j];
 }
 threadgroup_barrier(mem_flags::mem_threadgroup);
 for(uint j=0;j<4;++j){
  float v=(tid<16)?partials[tid*4+j]:0.f;
  float total=simd_sum(v);
  if(tid==0)out[row0+j]=total;
 }
'''


def verify_sources():
    import bar_rms_scores
    import bar_saved_stats
    return {**bar_saved_stats.verify_sources(), **bar_rms_scores.verify_sources()}


@lru_cache(maxsize=1)
def _kernel():
    import mlx.core as mx
    from bar_fused_v4 import HEADER
    return mx.fast.metal_kernel(name='sparknet_bar_da_native_reduce_v1', input_names=['values', 'dy'],
                                 output_names=['out'], source=SOURCE, header=HEADER,
                                 compile_options={'math_mode': 'safe'})


def _fused_da(values, dy):
    import mlx.core as mx
    from bar_fused_v7 import supports_backward_geometry, _mlx_version
    s, t, d = values.shape
    if not supports_backward_geometry(s, t, d, _mlx_version()):
        raise ValueError('Only native-v7 fast row geometry admitted')
    STATS['fused_calls'] += 1
    STATS['logical_temporary_bytes_removed'] += values.nbytes
    return _kernel()(inputs=[values, dy], template=[('T', t)], grid=((s * t // 4) * 512, 1, 1),
                     threadgroup=(512, 1, 1), output_shapes=[(s, t)], output_dtypes=[mx.float32])[0]


def _tree():
    import bar_saved_stats as parent
    original, _ = parent._tree('bar_fused_v7.py', 'native_order_backward', 'backward')
    tree = copy.deepcopy(original)
    fn = tree.body[0]
    nodes = [n for n in fn.body if isinstance(n, ast.Assign) and ast.unparse(n.targets[0]) == 'da']
    assert len(nodes) == 1 and ast.unparse(nodes[0].value) == 'mx.sum(values * dy, axis=-1)'
    saved = copy.deepcopy(nodes[0].value)
    nodes[0].value = ast.parse('_fused_da(values,dy)', mode='eval').body
    restored = copy.deepcopy(tree)
    node = next(n for n in restored.body[0].body if isinstance(n, ast.Assign) and ast.unparse(n.targets[0]) == 'da')
    node.value = saved
    assert ast.dump(restored) == ast.dump(original)
    return ast.fix_missing_locations(tree)


@lru_cache(maxsize=1)
def _functions():
    import bar_saved_stats as parent
    forward, backward = parent._functions()
    namespace = {**backward.__globals__, '_fused_da': _fused_da}
    exec(compile(_tree(), str(Path(__file__)) + '::<fused-da-only>', 'exec'), namespace)
    return forward, namespace.pop('native_order_backward')


def capture(sources, p, *, generation, guard=lambda: None):
    import bar_rms_scores
    import bar_saved_stats as parent
    verify_sources()
    out, cache = bar_rms_scores.capture(sources, p, generation=generation, guard=guard)
    fn = parent.SavedBAR.vjp
    vjp = types.FunctionType(fn.__code__, {**fn.__globals__, '_functions': _functions},
                             fn.__name__, fn.__defaults__, fn.__closure__)
    vjp.__kwdefaults__ = fn.__kwdefaults__

    class FusedDA(type(cache)):
        def vjp(self, *args, **kwargs):
            verify_sources()
            return vjp(self, *args, **kwargs)

    cache.__class__ = FusedDA
    return out, cache


def cpu_contract():
    verify_sources()
    _tree()
    return dict(reverse_ast_exact=True,
                math='native row_reduce_simple D2048 product rounding and reduction order',
                extra_cache_bytes=0,
                scope='Only native-v7 fast geometry; original fallback unchanged')
