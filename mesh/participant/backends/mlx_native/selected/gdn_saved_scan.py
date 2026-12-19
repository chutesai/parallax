"""Evaluated one-use chunk-state/innovation cache for selected stable64 GDN.

Explicit first-order API. Capture and vjp must be called outside transforms.
All mx.eval calls occur only after the raw function or mx.vjp has returned.
"""
import ast
import copy
import hashlib
import inspect
from pathlib import Path
import textwrap
import types
import mlx.core as mx
from gdn2 import metal_scan

PIN = 'f826fb7242b4f280cfba78384d4c28f686fb82e3518b5a40ffb6308d8cba4898'


def _tree():
    if hashlib.sha256(Path(metal_scan.__file__).read_bytes()).hexdigest() != PIN:
        raise RuntimeError('Selected stable64 source changed')
    return ast.parse(textwrap.dedent(inspect.getsource(metal_scan.gdn2_scan_log_metal)))


def _clone(tree, **bindings):
    ast.fix_missing_locations(tree)
    namespace = dict(metal_scan.__dict__, **bindings)
    exec(compile(tree, str(Path(__file__))+'::<pinned native AST>', 'exec'), namespace)
    return namespace['gdn2_scan_log_metal']


def _capture_scan(save):
    tree = _tree()
    node = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == 'propagate')
    original = copy.deepcopy(node)
    loop = node.body[1]
    assert isinstance(loop, ast.For)
    assert ast.unparse(loop.iter) == 'range(b)'
    # Native state must be captured before its update, innovation after solve.
    loop.body.insert(0, ast.parse('_states.append(state)').body[0])
    loop.body.insert(2, ast.parse('_innovations.append(u)').body[0])
    node.body[0:0] = ast.parse('_states=[]\n_innovations=[]').body
    native_return = node.body.pop()
    assert ast.unparse(native_return.value) == '(mx.stack(outputs), state)'
    node.body += ast.parse('_result=mx.stack(outputs)\n_save(_result,state,_states,_innovations)\nreturn _result,state').body
    # Remove only side-effect capture additions and assert original math AST.
    restored = copy.deepcopy(node)
    restored.body = restored.body[2:-3] + [native_return]
    restored.body[1].body.pop(2)
    restored.body[1].body.pop(0)
    assert ast.dump(restored, include_attributes=False) == ast.dump(original, include_attributes=False)
    return _clone(tree, _save=save)


def _replay_scan(load_output, load_states):
    tree = _tree()
    prop = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == 'propagate')
    prop.body = ast.parse('return _load_output()').body
    backward = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == 'propagate_vjp')
    index = next(i for i, n in enumerate(backward.body) if isinstance(n, ast.Assign)
                 and isinstance(n.targets[0], ast.Name) and n.targets[0].id == 'states')
    # states=[], innovations=[], forward replay loop -> evaluated saved values.
    assert ast.unparse(backward.body[index+1]) == 'innovations = []'
    assert isinstance(backward.body[index+2], ast.For)
    assert ast.unparse(backward.body[index+2].iter) == 'range(b)'
    original_tail = copy.deepcopy(backward.body[index+3:])
    backward.body[index:index+3] = ast.parse('states,innovations=_load_states()').body
    assert all(ast.dump(a, include_attributes=False) == ast.dump(b, include_attributes=False)
               for a,b in zip(backward.body[index+1:], original_tail))
    return _clone(tree, _load_output=load_output, _load_states=load_states)


def _call(scan, raw):
    return scan(*raw[:6], initial_state=raw[6], chunk_size=64, return_state=True)


# Source verification/AST generation happen once at import, not per layer/step.
_CAPTURE_TEMPLATE = _capture_scan(lambda *args: None)
_REPLAY_TEMPLATE = _replay_scan(lambda: None, lambda: None)


def _bind(template, **bindings):
    fn = types.FunctionType(template.__code__, dict(template.__globals__, **bindings),
                            template.__name__, template.__defaults__)
    fn.__kwdefaults__ = template.__kwdefaults__
    return fn


class SavedScan:
    """One generation, immutable input objects, one materialized VJP consumption.

    Owns six raw input references plus initial state for the native prefix VJP,
    saved FP32 chunk states/u, and the original propagation output bank. Call
    release on abandonment; vjp releases automatically even on failure.
    """
    def __init__(self, raw, generation):
        if generation is None: raise ValueError('Explicit generation is required')
        if len(raw) != 7 or raw[0].shape[0] < 1: raise ValueError('Seven nonempty raw inputs required')
        if any(x.dtype != mx.float32 for x in raw): raise ValueError('FP32 raw inputs required')
        self.generation = generation
        self.raw = tuple(raw)
        self.identity = tuple((id(x), x.shape, x.dtype) for x in raw)
        self.used = False
        self.released = False
        self._saved = None
        def save(output, state, states, innovations):
            if self._saved is not None: raise RuntimeError('Multiple propagate calls in one capture')
            self._saved = (output, state, tuple(states), tuple(innovations))
        self.outputs = _call(_bind(_CAPTURE_TEMPLATE, _save=save), self.raw)
        if self._saved is None: raise RuntimeError('Capture did not invoke propagate')
        # Existing outside-transform capture boundary. No lazy graph retained.
        mx.eval(self.raw, self.outputs, self._saved)
        output, state, states, innovations = self._saved
        self.bytes = dict(chunk_states=sum(x.nbytes for x in states),
                          innovations=sum(x.nbytes for x in innovations),
                          propagation_output=output.nbytes, final_state=state.nbytes,
                          raw_input_references=sum(x.nbytes for x in self.raw),
                          returned_outputs=sum(x.nbytes for x in self.outputs))
        self._scan = _bind(_REPLAY_TEMPLATE, _load_output=lambda: self._saved[:2],
                           _load_states=lambda: self._saved[2:])

    def build_vjp(self, dy, dstate, *, generation):
        """Build a first-order graph, with no eval/item/synchronization.

        May be used in a larger custom-function VJP whose caller proves the same
        immutable original input/parameter generation. The larger caller must
        release after evaluating its outer result. Never use changed primals.
        """
        if self.used or self.released: raise RuntimeError('Saved scan is one-use and has been consumed/released')
        if generation != self.generation: raise RuntimeError('Stale generation')
        if self.identity != tuple((id(x), x.shape, x.dtype) for x in self.raw):
            raise RuntimeError('Captured input identity/metadata changed')
        if any(x.shape != y.shape or x.dtype != y.dtype for x,y in zip((dy,dstate),self.outputs)):
            raise ValueError('Cotangents must match FP32 output/final-state shapes')
        self.used = True
        outputs, gradients = mx.vjp(lambda *raw: _call(self._scan,raw), list(self.raw), [dy,dstate])
        return (*outputs, *gradients)

    def vjp(self, dy, dstate, *, generation):
        try:
            result = self.build_vjp(dy,dstate,generation=generation)
            # Must stay outside the transform. All returned arrays materialized.
            mx.eval(result)
            return result
        finally:
            self.release()

    def release(self):
        self._saved = None
        self.raw = ()
        self._scan = None
        self.outputs = ()
        self.released = True


def capture(*raw, generation):
    return SavedScan(raw, generation)
