"""Load unchanged, hash-pinned research modules in a private namespace.

Their original bare imports and AST/hash checks are preserved. A module-local
import function resolves sibling imports without modifying global sys.path or
installing names such as `hybrid` in sys.modules. Device imports occur only
when a caller explicitly loads a device-dependent research module.
"""
import builtins
import hashlib
import importlib
import importlib.util
import json
from pathlib import Path
import sys
import threading
import types


ROOT = Path(__file__).parent / 'selected'
PREFIX = __package__ + '._selected'
LOCK = threading.RLock()


def verify_sources():
    manifest = json.loads((ROOT.parent / 'PROVENANCE.json').read_text())
    for row in manifest['files']:
        path = ROOT.parent / Path(row['destination']).relative_to('mesh/participant/backends/mlx_native')
        if hashlib.sha256(path.read_bytes()).hexdigest() != row['sha256']:
            raise ValueError('selected research source changed: ' + str(path))
    return len(manifest['files'])


def _local(name):
    path = ROOT.joinpath(*name.split('.'))
    return path.is_dir() or path.with_suffix('.py').is_file()


def _import_module(name, package=None):
    return load_research(name) if _local(name) else importlib.import_module(name, package)


def _imports(name, globals=None, locals=None, fromlist=(), level=0):
    if level:
        resolved = importlib.util.resolve_name('.' * level + name, globals['__package__'])
        if resolved.startswith(PREFIX + '.'):
            name = resolved[len(PREFIX) + 1:]
            level = 0
    if not level and _local(name):
        module = load_research(name)
        for part in fromlist or ():
            if part != '*' and not hasattr(module, part) and _local(name + '.' + part):
                load_research(name + '.' + part)
        return module if fromlist else load_research(name.split('.')[0])
    if not level and name == 'importlib' and not fromlist:
        proxy = types.ModuleType('importlib')
        proxy.__dict__.update(vars(importlib))
        proxy.import_module = _import_module
        return proxy
    return builtins.__import__(name, globals, locals, fromlist, level)


def load_research(name):
    with LOCK:
        if not _local(name):
            raise ImportError('not in selected source closure: ' + name)
        full = PREFIX + '.' + name
        if full in sys.modules:
            return sys.modules[full]
        verify_sources()
        if PREFIX not in sys.modules:
            package = types.ModuleType(PREFIX)
            package.__path__ = [str(ROOT)]
            package.__package__ = PREFIX
            sys.modules[PREFIX] = package
        parent, _, leaf = name.rpartition('.')
        owner = load_research(parent) if parent else sys.modules[PREFIX]
        path = ROOT.joinpath(*name.split('.'))
        module = types.ModuleType(full)
        module.__package__ = full if path.is_dir() else full.rpartition('.')[0]
        if path.is_dir():
            module.__path__ = [str(path)]
        else:
            module.__file__ = str(path.with_suffix('.py'))
        module.__builtins__ = dict(vars(builtins), __import__=_imports)
        sys.modules[full] = module
        setattr(owner, leaf, module)
        try:
            if not path.is_dir():
                exec(compile(Path(module.__file__).read_bytes(), module.__file__, 'exec'), module.__dict__)
        except BaseException:
            del sys.modules[full]
            delattr(owner, leaf)
            raise
        return module
