"""Whole-GDN-layer saved scan; native whole-body gradient ordering.

Iter109 port of the source learner's qualified macos27/gdn_saved_layer
candidate (bit-exact component gate at T129/T4096, staged component
154.700 -> 141.900 ms at T4096), with two adaptations for this tree:

- Multi-segment: hybrid.gdn here scans each doc_tokens segment
  independently (document masking), so capture/vjp keep an ordered
  list of per-segment saved scans instead of exactly one.
- Trimmed retention (the source's gdn_saved_layer_trim discipline):
  after capture evaluates delta, each segment scan drops its raw
  input references, returned outputs and identity tuples, which the
  whole-layer direct replay graph never reads (it closes over only
  the saved chunk states/innovations/output via _load_*).

Capture and vjp are explicit first-order drivers outside any enclosing
MLX transform. The scan stub's derivative builds a lazy graph;
evaluation and release occur only after the whole layer's mx.vjp
returns. Projection-forward replay is unchanged; only the scan's
propagation output/state replay inside propagate_vjp is replaced
with saved data, so every gradient is bit-identical to the native
mx.vjp(local_body) path by the source candidate's construction.
"""
import ast
import copy
from functools import lru_cache
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
PINS = {
    'hybrid.py': '0a0bd379f3c8dcfacad42f003d9a22515ed0c6d06e7970f2cb10609dd81e9c80',
    'gdn2/metal_scan.py': 'f826fb7242b4f280cfba78384d4c28f686fb82e3518b5a40ffb6308d8cba4898',
    'gdn2/stable_solve.py': 'e3138a250c922b7b3230278201e42288d6d33378b9530db0c682ae28826229a1',
    'gdn_saved_scan.py': 'b45e2f5b2c3afde5bb54cc889e3f62f6a36b9c1542876936b815463497abac71',
}


def _pins():
    for name, expected in PINS.items():
        if hashlib.sha256((HERE / name).read_bytes()).hexdigest() != expected:
            raise RuntimeError('Selected layer source changed: ' + name)
    return {name: hashlib.sha256((HERE / name).read_bytes()).hexdigest()
            for name in PINS}


@lru_cache(None)
def _code():
    _pins()
    tree = ast.parse((HERE / 'hybrid.py').read_text())
    fn = next(n for n in tree.body
              if isinstance(n, ast.FunctionDef) and n.name == 'gdn')
    original = copy.deepcopy(fn)
    imports = [n for n in ast.walk(fn) if isinstance(n, ast.ImportFrom)
               and n.module == 'gdn2.metal_scan']
    if len(imports) != 1 or [a.name for a in imports[0].names] != ['gdn2_scan_log_metal']:
        raise RuntimeError('Expected one selected local Metal scan import')

    class Replace(ast.NodeTransformer):
        def visit_ImportFrom(self, node):
            if node is imports[0]:
                return ast.copy_location(
                    ast.Assign(targets=[ast.Name(id='gdn2_scan_log_metal', ctx=ast.Store())],
                               value=ast.Name(id='_private_saved_scan', ctx=ast.Load())), node)
            return node
    fn = Replace().visit(fn)
    # Prove restoring the import restores every original arithmetic AST node.
    restored = copy.deepcopy(fn)

    class Restore(ast.NodeTransformer):
        def visit_Assign(self, node):
            if isinstance(node.value, ast.Name) and node.value.id == '_private_saved_scan':
                return copy.deepcopy(imports[0])
            return node
    restored = Restore().visit(restored)
    assert ast.dump(restored, include_attributes=False) == ast.dump(original, include_attributes=False)
    return compile(ast.fix_missing_locations(ast.Module(body=[fn], type_ignores=[])),
                   str(HERE / 'hybrid.py') + '::<saved scan binding>', 'exec')


def _clone(scan):
    import hybrid
    ns = {**hybrid.gdn.__globals__, '_private_saved_scan': scan}
    exec(_code(), ns)
    return ns['gdn']


def _config(c):
    return json.dumps(c, sort_keys=True, separators=(',', ':'))


def _signature(raw):
    return tuple((tuple(x.shape), str(x.dtype)) for x in raw)


class SavedLayer:
    def __init__(self):
        self.state = 'building'
        self.scans = []
        self.signatures = []
        self.payload_bytes = 0

    def metadata(self):
        return dict(state=self.state, generation=self.generation,
                    payload_bytes=self.payload_bytes,
                    payload_accounting='sum of trimmed per-segment scan cache byte categories',
                    scan_bytes=self.scan_bytes, segments=len(self.scan_bytes),
                    borrowed_h_bytes=self.h_bytes, source_sha256=self.pins,
                    projection_replay_unchanged=True,
                    scan_forward_replay_in_backward=False,
                    whole_layer_native_vjp_order=True)

    def validate(self, p, h, c, generation):
        if self.state != 'ready':
            raise RuntimeError('Saved GDN layer not ready: ' + self.state)
        if generation != self.generation:
            raise ValueError('Update generation changed')
        if h is not self.h:
            raise ValueError('Layer input identity changed')
        if tuple(p) != self.names or any(p[n] is not self.params[n] for n in self.names):
            raise ValueError('Layer master namespace/order/identity changed')
        if _config(c) != self.config_key:
            raise ValueError('Layer configuration changed')
        if _pins() != self.pins:
            raise ValueError('Layer or saved scan source changed after capture')

    def release(self):
        for scan in self.scans:
            scan.release()
        self.scans = []
        self.params = {}
        self.h = None
        self.state = 'released'

    def vjp(self, p, h, c, gout, *, generation, guard=None):
        import mlx.core as mx
        import hybrid
        self.validate(p, h, c, generation)
        if gout.shape != h.shape or gout.dtype != mx.float32:
            raise ValueError('Expected selected FP32 residual-output cotangent')
        if guard is not None:
            guard()
        self.state = 'consuming'
        calls = []
        try:
            def scan_stub(*raw, chunk_size=64):
                index = len(calls)
                calls.append(1)
                if (chunk_size != 64 or len(raw) != 6
                        or index >= len(self.scans)
                        or _signature(raw) != self.signatures[index]):
                    raise ValueError('Selected scan signature changed during layer replay')
                scan = self.scans[index]
                if scan.used or scan.released:
                    raise RuntimeError('Saved raw scan already consumed')
                scan.used = True
                # Keep the original raw prefix, cast edges and propagate
                # custom node INSIDE the original whole-layer VJP. An extra
                # custom node around the whole raw scan changes input-gradient
                # accumulation order (preserved failed-v1 receipt).
                # This private pinned callable substitutes only captured
                # propagate outputs/states/innovations; it has no mx.eval.
                return scan._scan(*raw, chunk_size=64)
            fn = _clone(scan_stub)

            def body(*xs):
                params = dict(zip(self.names, xs[1:]))
                return fn(hybrid.norm(xs[0], params['norm.weight']), params, c, 'metal')
            unused, grads = mx.vjp(body, [h] + [p[n] for n in self.names], [gout])
            del unused
            if len(calls) != len(self.scans):
                raise RuntimeError('Expected one cached scan graph replay per segment')
            # Sole materialization boundary; captured scan references remain
            # alive throughout evaluation of the enclosing transform result.
            mx.async_eval(grads)
            if guard is not None:
                guard()
            return grads[0], dict(zip(self.names, grads[1:]))
        finally:
            self.release()


def capture(h, p, c, *, generation, guard=None):
    """Return exact selected R-body delta (including outer norm), one-use cache."""
    import mlx.core as mx
    import hybrid
    import gdn_saved_scan as raw_saved
    if not isinstance(generation, int) or generation < 0:
        raise ValueError('Nonnegative generation required')
    if h.ndim != 2 or h.dtype != mx.float32 or any(v.dtype != mx.float32 for v in p.values()):
        raise ValueError('Selected FP32 residual and canonical FP32 masters required')
    if 'norm.weight' not in p:
        raise ValueError('Outer norm parameter required')
    if guard is not None:
        guard()
    cache = SavedLayer()
    cache.pins = _pins()
    cache.params = dict(p)
    cache.names = tuple(p)
    cache.h = h
    cache.h_bytes = h.nbytes
    cache.generation = generation
    cache.config_key = _config(c)

    def save_scan(*raw, chunk_size=64):
        if chunk_size != 64 or len(raw) != 6:
            raise ValueError('Expected selected chunk64 six-input scan')
        cache.signatures.append(_signature(raw))
        t, heads, d = raw[0].shape
        # These casts and zero initial state are exactly the native scan entry
        # operations, now evaluated once outside any enclosing transform.
        inputs = tuple(x.astype(mx.float32) for x in raw)
        scan = raw_saved.capture(
            *inputs, mx.zeros((heads, d, d), mx.float32), generation=generation)
        cache.scans.append(scan)
        return scan.outputs[0]
    try:
        delta = _clone(save_scan)(hybrid.norm(h, p['norm.weight']), p, c, 'metal')
        if not cache.scans:
            raise RuntimeError('Selected GDN did not invoke Metal scan')
        mx.eval(delta)
        # Trim (source gdn_saved_layer_trim): the replay graph closes over
        # only _saved via _load_output/_load_states; raw input references,
        # returned outputs and identity tuples are unused after capture.
        cache.scan_bytes = []
        for scan in cache.scans:
            scan.raw = ()
            scan.outputs = ()
            scan.identity = ()
            trimmed = {**scan.bytes, 'raw_input_references': 0, 'returned_outputs': 0}
            scan.bytes = dict(trimmed)
            cache.scan_bytes.append(trimmed)
        cache.payload_bytes = sum(sum(b.values()) for b in cache.scan_bytes)
        cache.state = 'ready'
        if guard is not None:
            guard()
        return delta, cache
    except BaseException:
        cache.release()
        raise
