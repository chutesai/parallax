"""Private saved BAR statistics; original v7 arithmetic, explicit outer boundaries.

No GPU work at import. Do not call capture/vjp inside an enclosing MLX transform.
Sources and masters are immutable borrowed arrays until this one-shot cache dies.

Mac-lane copy (fine3_f7168_k10, iter16) of the source learner's
macos27/bar_saved_stats/candidate.py. The only delta is APPLE below: the
pinned bar_fused_v7.py / bar_fused_v4.py live flat beside this file in
mlx_learner/ instead of two directories up. PINS are unchanged and both
local copies match them (check_saved_bar.py).
"""
import ast
import copy
from functools import lru_cache
import hashlib
import importlib
from pathlib import Path

APPLE = Path(__file__).resolve().parent
PINS = {
    'bar_fused_v7.py': '162d27c373648e898b06fc0371088f868d2c2ee3632e62bc2e09f9dda4584480',
    'bar_fused_v4.py': '845e4b1d34dedf999a14593cfcc45804c3daaa1ca6b0959da6590292717b7f4b',
}
STAT_NAMES = ('q', 'denominator', 'radius', 'scores', 'weights')


def verify_sources():
    actual = {n: hashlib.sha256((APPLE/n).read_bytes()).hexdigest() for n in PINS}
    if actual != PINS:
        raise RuntimeError('BAR source drift')
    return actual


def _tree(filename, name, mode):
    root = ast.parse((APPLE/filename).read_text())
    original = next(n for n in root.body if isinstance(n, ast.FunctionDef) and n.name == name)
    node = copy.deepcopy(original)
    edits = []
    if mode == 'capture':
        assert isinstance(node.body[-1], ast.Return)
        before = copy.deepcopy(node.body[-1])
        node.body[-1].value = ast.Tuple(elts=[before.value, *[ast.Name(n, ast.Load()) for n in STAT_NAMES]], ctx=ast.Load())
        edits.append((len(node.body)-1, before))
    else:
        node.args.args.append(ast.arg(arg='saved'))
        counts = {}
        # Keep the entire derivative suffix, including native softmax VJP, intact.
        for i, statement in enumerate(node.body):
            if isinstance(statement, ast.Assign) and len(statement.targets) == 1 and isinstance(statement.targets[0], ast.Name):
                name = statement.targets[0].id
                if name in (*STAT_NAMES, 'score_terms'):
                    edits.append((i, copy.deepcopy(statement)))
                    statement.value = (ast.Constant(None) if name == 'score_terms' else
                                       ast.Subscript(ast.Name('saved', ast.Load()), ast.Constant(name), ast.Load()))
                    counts[name] = counts.get(name, 0)+1
        assert counts == dict.fromkeys((*STAT_NAMES, 'score_terms'), 1), counts
        if filename == 'bar_fused_v7.py':
            branch = next(n for n in node.body if isinstance(n, ast.If))
            call = branch.body[0].value
            assert isinstance(call, ast.Call) and isinstance(call.func, ast.Name) and call.func.id == 'fallback'
            # The original local import remains; route only this call to our clone.
            call.func.id = '_saved_fallback'
            call.args.append(ast.Name('saved', ast.Load()))
    restored = copy.deepcopy(node)
    for i, before in edits:
        restored.body[i] = before
    if mode != 'capture':
        restored.args.args.pop()
        if filename == 'bar_fused_v7.py':
            call = next(n for n in restored.body if isinstance(n, ast.If)).body[0].value
            call.func.id = 'fallback'
            call.args.pop()
    assert ast.dump(restored, include_attributes=False) == ast.dump(original, include_attributes=False)
    return ast.fix_missing_locations(ast.Module(body=[node], type_ignores=[])), len(edits)


def cpu_contract():
    verify_sources()
    rows = []
    for filename, name, mode in (
        ('bar_fused_v7.py', 'native_order_forward', 'capture'),
        ('bar_fused_v7.py', 'native_order_backward', 'backward'),
        ('bar_fused_v4.py', 'native_order_backward', 'backward'),
    ):
        _, edits = _tree(filename, name, mode)
        rows.append(dict(source=filename, function=name, edits=edits, reverse_ast_exact=True))
    return rows


@lru_cache(maxsize=1)
def _functions():
    verify_sources()
    built = []
    for filename, name, mode in (
        ('bar_fused_v4.py', 'native_order_backward', 'backward'),
        ('bar_fused_v7.py', 'native_order_forward', 'capture'),
        ('bar_fused_v7.py', 'native_order_backward', 'backward'),
    ):
        module = importlib.import_module(filename[:-3])
        namespace = dict(vars(module))
        if built:
            namespace['_saved_fallback'] = built[0]
        tree, _ = _tree(filename, name, mode)
        exec(compile(tree, str(Path(__file__))+'::<'+filename+':'+mode+'>', 'exec'), namespace)
        built.append(namespace.pop(name))
    return built[1], built[2]


def _admit(sources, p):
    import mlx.core as mx
    # iter172: admission extended 9 -> 10 sources (see staged_backward).
    if not 1 <= len(sources) <= 10 or set(p) != {'norm.weight', 'proj.weight'}:
        raise ValueError('Expected 1..10 sources and exactly two BAR parameters')
    shape = sources[0].shape
    if len(shape) != 2 or min(shape) < 1 or any(x.shape != shape or x.dtype != mx.float32 for x in sources):
        raise ValueError('Matching FP32 [T,D] sources required')
    if p['norm.weight'].shape != (shape[1],) or p['proj.weight'].size != shape[1] or any(x.dtype != mx.float32 for x in p.values()):
        raise ValueError('FP32 BAR weights required')


class SavedBAR:
    def __init__(self, sources, p, generation, stats):
        self.sources = tuple(sources)
        self.parameters = dict(p)
        self.generation = generation
        self.stats = stats
        self.state = 'ready'
        self.payload_bytes = sum(x.nbytes for x in stats.values())

    def release(self):
        self.sources = ()
        self.parameters = {}
        self.stats = {}
        self.state = 'released'

    def vjp(self, sources, p, dy, *, generation, guard=lambda: None):
        """Return (source-gradient tuple, parameter-gradient dict), then release."""
        import mlx.core as mx
        try:
            if type(generation) is not int or generation < 0:
                raise ValueError('Generation must be a nonnegative integer')
            if self.state != 'ready' or generation != self.generation:
                raise RuntimeError('Consumed/stale BAR cache')
            if len(sources) != len(self.sources) or any(a is not b for a, b in zip(sources, self.sources)):
                raise RuntimeError('BAR source identity changed')
            if set(p) != set(self.parameters) or any(p[k] is not self.parameters[k] for k in p):
                raise RuntimeError('BAR master identity changed')
            if dy.shape != sources[0].shape or dy.dtype != mx.float32:
                raise ValueError('BAR cotangent shape/dtype mismatch')
            self.state = 'consuming'
            guard()
            if len(sources) == 1:
                gradients = (dy,)
                parameters = {k: mx.zeros_like(v) for k, v in p.items()}
            else:
                _, backward = _functions()
                dx, dn, dp = backward(mx.stack(sources), p['norm.weight'], p['proj.weight'], dy, self.stats)
                gradients = tuple(dx[i] for i in range(len(sources)))
                parameters = {'norm.weight': dn, 'proj.weight': dp}
            mx.async_eval(gradients, parameters)
            guard()
            return gradients, parameters
        finally:
            self.release()


def capture(sources, p, *, generation, guard=lambda: None):
    """Return (evaluated output, one-shot cache); no source-stack retention."""
    import mlx.core as mx
    if type(generation) is not int or generation < 0:
        raise ValueError('Generation must be a nonnegative integer')
    _admit(sources, p)
    guard()
    if len(sources) == 1:
        output, stats = sources[0], {}
    else:
        forward, _ = _functions()
        output, *arrays = forward(mx.stack(sources), p['norm.weight'], p['proj.weight'])
        stats = dict(zip(STAT_NAMES, arrays))
    mx.eval(output, stats)
    guard()
    return output, SavedBAR(sources, p, generation, stats)
