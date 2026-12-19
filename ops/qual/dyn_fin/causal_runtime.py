"""Launch the keyless observer with the original verified installed runtime.

Observer code remains independently inventoried qualification source. Its
mesh validators and native byte arithmetic come from the actual package,
which the original installed-byte verifier checks before any child starts.
No alternate encoder, import overlay, signing key or deadline override exists.
"""
import os
from pathlib import Path
import subprocess
import sys

from mesh.runtime.committed_reads import require
from mesh.wire.status import DynStatus as D
from ops.fleet.local_etcd import etcd_path
from ops.fleet.test_environment import _installed_cpu_package, _installed_runtime_environment
from ops.qual.dyn_fin.m1 import OwnedProcesses


MODULES = frozenset('ops.qual.dyn_fin.'+name for name in (
    'causal_check', 'causal_collect', 'causal_controller', 'causal_owner_chain', 'causal_journal',
    'causal_faa_journal', 'causal_handoff_journal', 'causal_departure_journal',
    'causal_grant_probe', 'causal_upload', 'causal_fold_journal', 'control_tamper',
    'control_stopped_trainer', 'control_peer_native', 'causal_liveness', 'causal_relay_health'))

# A new isolated interpreter imports only the external qualification package
# before selecting mesh. No package byte or loader path is modified. The
# optional source-tree fallback cannot silently replace installed byte math.
ENTRY = '''import pathlib,runpy,sys
root,source,module=sys.argv[1:4]
sys.argv=[module,*sys.argv[4:]]
sys.path.insert(0,root)
import ops.qual.dyn_fin
if any(n=='mesh' or n.startswith('mesh.') for n in sys.modules):
    raise RuntimeError('runtime imported before installed source selection')
sys.path.insert(0,source)
import mesh
from mesh.wire import cbor
if pathlib.Path(mesh.__file__).resolve()!=pathlib.Path(source,'mesh/__init__.py').resolve():
    raise RuntimeError('observer runtime is outside the verified package')
if cbor._native_container_encode is None:
    raise RuntimeError('installed native canonical byte arithmetic unavailable')
runpy.run_module(module,run_name='__main__',alter_sys=True)
'''


def installed_command(*, root, prefix, module, args):
    """Closed installed entry shared by the original role/process owners."""
    require(type(module) is str and module in MODULES
        and type(args) is list and all(type(arg) is str for arg in args), D.REFUSED_AUTH)
    root = Path(root).absolute()
    require(not any(p.is_symlink() for p in (root, *root.parents))
        and (root/'ops/qual/dyn_fin/__init__.py').is_file(), D.REFUSED_AUTH)
    prefix, _ = _installed_cpu_package(prefix)  # Original full manifest verifier.
    # -I ignores inherited Python path/loader settings. The fresh stdlib
    # launcher retains the original exact PID, cwd, env and FD guarantees.
    return [sys.executable, '-I', '-B', '-c', ENTRY,
        str(root), str(prefix/'src'), module, *args]


def start(registry, *, root, prefix, module, args, stdout=subprocess.PIPE):
    require(type(registry) is OwnedProcesses, D.REFUSED_AUTH)
    command = installed_command(root=root, prefix=prefix, module=module, args=args)
    prefix = Path(prefix).absolute()
    env = dict(os.environ) | _installed_runtime_environment(prefix, sys.executable)
    # Resolve relative launch paths before entering the installed source tree.
    env['DYN_ETCD_BIN'] = str(etcd_path(env))
    return registry.start(command, cwd=prefix/'src', env=env, stdout=stdout)
