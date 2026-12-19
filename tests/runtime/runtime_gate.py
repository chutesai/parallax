"""Two readers for the fixed-order arithmetic rule (docs/ops/dynamic_fleet/CONTRACTS.md, B3.8.3).

Test support only: nothing under `mesh/` or `scripts/` imports this file, so it adds no code and no switch to
a production path. `tests/runtime/test_cross_host_gate.py` uses both parts.

1. The SOURCE reader (`scan_source`, `scan_file`, `imported_helper_findings`). It walks the syntax tree of a
   module, not its text, so it sees a call whatever the spacing or line breaks, a library imported under
   another name (`import torch as th`), a function imported by name (`from numpy import dot`), a method call
   on any object (`x.sum(dim=0)`), the `@` operator, `getattr(torch, "dot")`, and a library function stored
   under another name (`_dot = torch.dot`). Comments and docstrings are not code and are never read.
   A finding is `(file, enclosing function, source text of the node)`; an allowed entry names exactly that.

2. The RUNTIME reader (`forbid_library_reductions`). A context for tests: inside it the tensor library's and
   NumPy's reductions are wrapped, and a call on floating point values whose CALLING FRAME is a function of
   one of the watched files is written down (and raises `ForbiddenReduction`). It sees what the source
   reader cannot (a call through a variable, a helper in a module nobody listed) for the paths a test drives.
   What it cannot see: the methods and operators of `numpy.ndarray` (`a.sum()`, `a.mean()`, `a.dot(b)`,
   `a @ b`); that type is closed to assignment and its operators go straight to compiled code. Those are
   left to the source reader, which flags every `.sum(`, `.mean(`, `.dot(` and `@` it finds.
"""
from __future__ import annotations

import ast
import contextlib
import sys
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

# ---------------------------------------------------------------------------------------------------------
# 1. the source reader
# ---------------------------------------------------------------------------------------------------------

# Names of reductions whose order of additions belongs to the library (or to BLAS). A call of an attribute
# with one of these names is a finding on ANY receiver: the reader cannot know a receiver's type.
REDUCTIONS = frozenset({
    "sum", "mean", "std", "var", "prod", "norm", "dot", "vdot", "inner", "mm", "mv", "bmm", "matmul", "einsum",
    "tensordot", "addmm", "addmv", "addbmm", "baddbmm", "cosine_similarity", "cumsum", "cumprod", "median",
    "nansum", "nanmean", "nanmedian", "nanstd", "nanvar", "average", "trace", "logsumexp", "dist", "cdist",
    "pairwise_distance", "normalize", "vector_norm", "matrix_norm", "multi_dot", "chain_matmul", "renorm",
    "__matmul__", "__rmatmul__", "__imatmul__",
})
# Only a finding when reached through a library module (too common as a method name of other objects).
LIBRARY_ONLY = frozenset({"reduce", "reduceat", "accumulate"})
LIBRARIES = ("torch", "numpy")
# The standard library's `math` and `statistics` work on Python numbers one at a time in a written order
# (`math.prod` of a shape, `statistics.median` of a short list): a call on these modules is not a finding.
PLAIN_MODULES = ("math", "statistics")


@dataclass(frozen=True)
class Finding:
    file: str        # path relative to the repository
    function: str    # qualified name of the enclosing function ("Class.method"), "<module>" at top level
    text: str        # source text of the node, runs of white space written as one space
    line: int
    what: str        # which rule

    def key(self) -> tuple[str, str, str]:
        return (self.file, self.function, self.text)

    def __str__(self) -> str:
        return f"{self.file}:{self.line}: in {self.function}: {self.text[:150]}    [{self.what}]"


def _one_space(text: str) -> str:
    return " ".join(text.split())


class _Aliases:
    """What each local name stands for, when it stands for a library module or one of its functions."""

    def __init__(self, tree: ast.AST):
        self.names: dict[str, str] = {}
        self.plain: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for a in node.names:
                    if a.name in PLAIN_MODULES:
                        self.plain.add(a.asname or a.name)
                    if a.name.split(".")[0] in LIBRARIES:
                        # `import torch.linalg` binds `torch`; `import torch.linalg as la` binds the submodule
                        self.names[a.asname or a.name.split(".")[0]] = a.name if a.asname else a.name.split(".")[0]
            elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0 and node.module.split(".")[0] in LIBRARIES:
                for a in node.names:
                    self.names[a.asname or a.name] = f"{node.module}.{a.name}"

    def dotted(self, node: ast.AST) -> str | None:
        """`th.linalg.norm` -> "torch.linalg.norm" when `th` is a library; None when the base is not one."""
        parts = []
        while isinstance(node, ast.Attribute):
            parts.append(node.attr)
            node = node.value
        if isinstance(node, ast.Name) and node.id in self.names:
            return ".".join([self.names[node.id], *reversed(parts)])
        return None


def _is_float64_name(node: ast.AST | None) -> bool:
    return (isinstance(node, ast.Attribute) and node.attr in ("float64", "double")) or (
        isinstance(node, ast.Name) and node.id in ("float64", "float")) or (
        isinstance(node, ast.Constant) and node.value in ("float64", "f8", "<f8"))


def _the_written_sum(call: ast.Call, full: str | None) -> bool:
    """`np.sum(x, dtype=np.float64)`: THE reduction of the rule (NumPy's pairwise sum in double precision),
    the body of `merge.f64_dot` / `f64_norm` / `f64_sum`. Only through the NumPy module, only with the
    double precision type written in the call."""
    if full != "numpy.sum":
        return False
    return any(k.arg == "dtype" and _is_float64_name(k.value) for k in call.keywords)


def _scan_tree(tree: ast.AST, source: str, rel: str, aliases: _Aliases | None = None, only: ast.AST | None = None) -> list[Finding]:
    aliases = aliases or _Aliases(tree)
    out: list[Finding] = []
    called: set[int] = set()

    def add(node, fn, what):
        seg = ast.get_source_segment(source, node) or ast.dump(node)
        out.append(Finding(rel, fn, _one_space(seg), getattr(node, "lineno", 0), what))

    def visit(node, fn):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            inner = node.name if fn == "<module>" else f"{fn}.{node.name}"
            for child in ast.iter_child_nodes(node):
                visit(child, inner)
            return
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.MatMult):
            add(node, fn, "the @ operator: a matrix product")
        elif isinstance(node, ast.AugAssign) and isinstance(node.op, ast.MatMult):
            add(node, fn, "the @= operator: a matrix product")
        elif isinstance(node, ast.Call):
            f = node.func
            full = aliases.dotted(f)
            called.add(id(f))
            if isinstance(f, ast.Name) and f.id == "getattr" and len(node.args) >= 2:
                target = aliases.dotted(node.args[0])
                name = node.args[1]
                if isinstance(name, ast.Constant) and isinstance(name.value, str):
                    if name.value in REDUCTIONS or (target and (name.value in LIBRARY_ONLY or name.value == "linalg")):
                        add(node, fn, f"getattr(..., {name.value!r}): a reduction taken by name")
                elif target:
                    add(node, fn, "getattr of a library with a name the reader cannot know")
            elif _the_written_sum(node, full):
                pass
            elif full is not None:
                parts = full.split(".")
                if "linalg" in parts[:-1] or parts[-1] in REDUCTIONS or parts[-1] in LIBRARY_ONLY:
                    add(node, fn, f"{full}: a library reduction")
            elif isinstance(f, ast.Attribute) and f.attr in REDUCTIONS and not (
                    isinstance(f.value, ast.Name) and f.value.id in aliases.plain):
                add(node, fn, f".{f.attr}(...): a reduction method")
        elif isinstance(node, ast.Attribute) and id(node) not in called:
            full = aliases.dotted(node)
            if full is not None:
                parts = full.split(".")
                if parts[-1] in REDUCTIONS or parts[-1] in LIBRARY_ONLY or ("linalg" in parts[:-1]):
                    add(node, fn, f"{full} taken without a call (stored under another name, or passed on)")
        elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load) and id(node) not in called:
            full = aliases.names.get(node.id)
            if full and "." in full and (full.split(".")[-1] in REDUCTIONS or "linalg" in full.split(".")[1:-1]):
                add(node, fn, f"{full} (imported by name) taken without a call")
        for child in ast.iter_child_nodes(node):
            visit(child, fn)

    if only is None:
        visit(tree, "<module>")
    else:
        visit(only, "<module>")
    return out


def scan_source(source: str, rel: str = "<source>") -> list[Finding]:
    """Every library reduction in a piece of source."""
    return _scan_tree(ast.parse(source), source, rel)


def scan_file(rel: str, root: Path = ROOT) -> list[Finding]:
    return scan_source((root / rel).read_text(), rel)


def _module_file(module: str, root: Path) -> str | None:
    base = Path(*module.split("."))
    for cand in (base.with_suffix(".py"), base / "__init__.py"):
        if (root / cand).is_file():
            return cand.as_posix()
    return None


def imported_helper_findings(rel: str, checked: set[str], root: Path = ROOT, sources: dict[str, str] | None = None) -> list[tuple[str, Finding]]:
    """ONE level of imports: for each FUNCTION that the module `rel` takes from a project module that is not
    itself checked (`from mesh.x import helper`, or `import mesh.x as m` / `from mesh import x as m` and then
    `m.helper`) and uses, the reductions inside that function's own body. Returns (the name as used in
    `rel`, the finding in the other module).

    Not followed: what the helper itself calls (a second level); classes (the methods of an imported class:
    on this tree that is the expert owner's whole learning kit, about 190 nodes, none of them under the
    trunk's sealed key); a method of an object made elsewhere; names re-exported through a package
    `__init__`.
    `sources` maps a relative path to source text and stands in for the files (used by the tests)."""
    def read(r):
        if sources is not None and r in sources:
            return sources[r]
        p = root / r
        return p.read_text() if p.is_file() else None

    def locate(module):
        if sources is not None:
            for cand in (module.replace(".", "/") + ".py", module.replace(".", "/") + "/__init__.py"):
                if cand in sources:
                    return cand
        return _module_file(module, root)

    src = read(rel)
    tree = ast.parse(src)
    package = rel.rsplit("/", 1)[0].replace("/", ".")
    by_name: dict[str, tuple[str, str]] = {}      # local name -> (module, name there)
    modules: dict[str, str] = {}                  # local name -> module
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if node.level:
                up = package.split(".")
                up = up[: len(up) - (node.level - 1)]
                mod = ".".join([*up, mod] if mod else up)
            if mod.split(".")[0] not in ("mesh", "scripts"):
                continue
            for a in node.names:
                sub = locate(f"{mod}.{a.name}")
                if sub is not None:
                    modules[a.asname or a.name] = f"{mod}.{a.name}"
                else:
                    by_name[a.asname or a.name] = (mod, a.name)
        elif isinstance(node, ast.Import):
            for a in node.names:
                if a.name.split(".")[0] in ("mesh", "scripts") and a.asname:
                    modules[a.asname] = a.name
    used: set[tuple[str, str, str]] = set()        # (local text, module, name)
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load) and node.id in by_name:
            used.add((node.id, *by_name[node.id]))
        elif isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id in modules:
            used.add((f"{node.value.id}.{node.attr}", modules[node.value.id], node.attr))
    out: list[tuple[str, Finding]] = []
    cache: dict[str, tuple[ast.AST, str, _Aliases]] = {}
    for local, module, name in sorted(used):
        other = locate(module)
        if other is None or other in checked or other == rel:
            continue
        if other not in cache:
            text = read(other)
            t = ast.parse(text)
            cache[other] = (t, text, _Aliases(t))
        t, text, al = cache[other]
        for top in t.body:
            if isinstance(top, (ast.FunctionDef, ast.AsyncFunctionDef)) and top.name == name:
                for f in _scan_tree(t, text, other, al, only=top):
                    out.append((local, f))
    return out


# ---------------------------------------------------------------------------------------------------------
# 2. the runtime reader
# ---------------------------------------------------------------------------------------------------------

class ForbiddenReduction(AssertionError):
    """A library reduction on floating point values, called from a watched file."""


TORCH_FUNCTIONS = (
    "dot", "vdot", "inner", "sum", "mean", "std", "var", "norm", "matmul", "mm", "mv", "bmm", "einsum", "tensordot",
    "addmm", "addmv", "addbmm", "baddbmm", "prod", "cumsum", "cumprod", "cosine_similarity", "cdist", "dist", "trace",
    "nansum", "nanmean", "logsumexp", "std_mean", "var_mean", "chain_matmul", "renorm",
)
TENSOR_METHODS = (
    "sum", "mean", "std", "var", "norm", "dot", "vdot", "inner", "matmul", "mm", "mv", "bmm", "prod", "cumsum",
    "cumprod", "addmm", "addmv", "addbmm", "baddbmm", "addmm_", "addmv_", "addbmm_", "baddbmm_", "trace", "nansum",
    "nanmean", "logsumexp", "dist", "renorm", "__matmul__", "__rmatmul__",
)
FUNCTIONAL = ("normalize", "cosine_similarity", "pairwise_distance", "mse_loss", "l1_loss")
NUMPY_FUNCTIONS = (
    "dot", "vdot", "inner", "matmul", "einsum", "tensordot", "sum", "mean", "std", "var", "average",
    "prod", "cumsum", "cumprod", "trace", "nansum", "nanmean", "nanstd", "nanvar",
)
# Not wrapped: a median (selection by comparisons; no order of additions). The source reader still lists each one.
_MISSING = object()


def _is_float(x) -> bool | None:
    """True for floating point or complex values, False for integers and booleans, None when not an array."""
    import numpy as np
    import torch

    if isinstance(x, torch.Tensor):
        return bool(x.is_floating_point() or x.is_complex())
    if isinstance(x, np.ndarray) or isinstance(x, np.generic):
        return x.dtype.kind in "fc"
    if isinstance(x, float):
        return True
    if isinstance(x, (bool, int)):
        return False
    if isinstance(x, (list, tuple)):
        kinds = [_is_float(e) for e in x[:64]]
        if any(k for k in kinds):
            return True
        return False if kinds and all(k is False for k in kinds) else None
    return None


def _floating(args, kwargs) -> bool:
    """Whether a call works on floating point values. A call with no array argument at all (an equation
    string only, say) counts as floating: the reader must not pass what it cannot classify."""
    seen = [k for k in (_is_float(a) for a in (*args, *kwargs.values())) if k is not None]
    return any(seen) or not seen


def _written_numpy_sum(args, kwargs) -> bool:
    """`np.sum` in double precision: the rule's own reduction. Either the type is asked for in the call or
    the array already is double precision."""
    import numpy as np

    dt = kwargs.get("dtype")
    if dt is not None:
        return np.dtype(dt) == np.float64
    return bool(args) and isinstance(args[0], np.ndarray) and args[0].dtype == np.float64


@contextlib.contextmanager
def forbid_library_reductions(watched, allowed=(), root: Path = ROOT, raise_at_call: bool = True):
    """Inside the context, a library reduction on floating point values whose calling frame is a function in
    one of the `watched` files (paths relative to `root`, or absolute) is appended to the list this context
    yields, as `(file, function, name of the reduction, line)`, and raises `ForbiddenReduction` there.
    `allowed` holds `(file, function qualified name, name of the reduction)` entries that may make that one
    call (anything after the third item, a reason say, is not read; an entry of two items allows every
    reduction in the function). Integer and boolean reductions are exact and pass. The home catches exceptions at some intakes (a failed decode is a refused
    offer), so a test must assert on the yielded list, not only on the absence of an exception."""
    import numpy as np
    import torch

    files = {str((root / w).resolve()) if not Path(w).is_absolute() else str(Path(w).resolve()): str(w) for w in watched}
    allow = {(str(e[0]), str(e[1]), str(e[2]) if len(e) > 2 else None) for e in allowed}
    calls: list[tuple[str, str, str, int]] = []
    undo: list[tuple[object, str, object]] = []

    def wrap(owner, name, label, written=None):
        orig = owner.__dict__.get(name, _MISSING) if isinstance(owner, type) else getattr(owner, name, _MISSING)
        target = getattr(owner, name, None)
        if target is None or not callable(target):
            return

        def guard(*args, **kwargs):
            frame = sys._getframe(1)
            rel = files.get(frame.f_code.co_filename)
            if rel is None and frame.f_code.co_filename not in _not_watched:
                try:
                    rel = files.get(str(Path(frame.f_code.co_filename).resolve()))
                except OSError:
                    rel = None
                if rel is None:
                    _not_watched.add(frame.f_code.co_filename)
            fn = frame.f_code.co_qualname
            if rel is not None and (rel, fn, label) not in allow and (rel, fn, None) not in allow and _floating(args, kwargs) \
                    and not (written is not None and written(args, kwargs)):
                calls.append((rel, frame.f_code.co_qualname, label, frame.f_lineno))
                if raise_at_call:
                    raise ForbiddenReduction(f"{rel}:{frame.f_lineno}: {frame.f_code.co_qualname} calls {label} on floating point values")
            return target(*args, **kwargs)

        guard.__name__ = getattr(target, "__name__", name)
        guard.__wrapped__ = target
        undo.append((owner, name, orig))
        setattr(owner, name, guard)

    _not_watched: set[str] = set()
    try:
        for name in TORCH_FUNCTIONS:
            wrap(torch, name, f"torch.{name}")
        for name in dir(torch.linalg):
            if not name.startswith("_") and callable(getattr(torch.linalg, name)):
                wrap(torch.linalg, name, f"torch.linalg.{name}")
        for name in FUNCTIONAL:
            wrap(torch.nn.functional, name, f"torch.nn.functional.{name}")
        for name in TENSOR_METHODS:
            wrap(torch.Tensor, name, f"Tensor.{name}")
        for name in NUMPY_FUNCTIONS:
            wrap(np, name, f"numpy.{name}", _written_numpy_sum if name == "sum" else None)
        for name in dir(np.linalg):
            if not name.startswith("_") and callable(getattr(np.linalg, name)) and not isinstance(getattr(np.linalg, name), type):
                wrap(np.linalg, name, f"numpy.linalg.{name}")
        yield calls
    finally:
        for owner, name, orig in reversed(undo):
            if orig is _MISSING:
                delattr(owner, name)
            else:
                setattr(owner, name, orig)
