"""Real installed-package tamper at the original staged supervisor boundary.

Construct a fresh private CPU/sim package from the original producer. A benign
source-byte change must fail its original verifier before Join/rank launch.
This component alone does not qualify the three whole-M1 process controls.
"""
import argparse
import ipaddress
import json
import os
from pathlib import Path
import shutil
import stat
import subprocess
import sys
import time

from mesh.node_supervisor.status_codes import SupervisorExit, FirstContactError, ConfigError
from mesh.runtime.committed_reads import require
from mesh.wire import cbor, ids
from mesh.wire.status import DynError, DynStatus as D
from ops.fleet import test_environment as environment
from ops.qual.dyn_fin.m1 import OwnedProcesses


SOURCE = 'src/mesh/runtime/fleet_cpu_departure.py'


def trust_mutations(root, crl_raw):
    """The two single-bit faults applied to the sealed public trust inputs."""
    crl = cbor.decode(crl_raw)
    signature = crl['sig']
    return (
        ('root.pub', bytes([root[0]^1])+root[1:], D.CERT_INVALID),
        ('crl.cbor', cbor.encode(dict(crl, sig=bytes([signature[0]^1])+signature[1:])), D.BAD_SIGNATURE),
    )


def _trust_controls(run_dir, out, oracle):
    """Exercise the original sealed-run verifier with one changed trust input."""
    from ops.fleet.artifacts.ceremony import validate_run_dir
    from ops.fleet.artifacts.layout import ArtifactError
    from ops.qual.dyn_fin.causal_artifacts import copy_public_run
    from ops.qual.dyn_fin.causal_check import read_bytes

    copy_public_run(run_dir, out, oracle)
    root = read_bytes(out/'root.pub', 32)
    crl = read_bytes(out/'crl.cbor', 128 << 10)
    cases = {}
    for name, changed, expected in trust_mutations(root, crl):
        path = out/name
        original = read_bytes(path, 128 << 10)
        require(changed != original, D.REFUSED_STATE)
        path.write_bytes(changed)
        try:
            validate_run_dir(out, now_ms=time.time_ns()//1_000_000)
        except (ArtifactError, DynError) as exc:
            status = getattr(exc.status, 'name', exc.status)
            require(status == expected.name, D.REFUSED_STATE, f'{name} tamper refused at another boundary')
        else:
            raise DynError(D.REFUSED_STATE, f'original sealed-run verifier accepted changed {name}')
        finally:
            path.write_bytes(original)
        cases[name] = dict(status=status, original_sha256=ids.sha256(original).hex(),
            changed_sha256=ids.sha256(changed).hex())
    return cases


def execute(root, out, *, run_dir, bootstrap, binary=None, installed_prefix=None):
    from ops.build import participant_macos as package
    from ops.qual.dyn_fin.cpu import local_clock_status
    from ops.qual.dyn_fin.causal_check import external_oracle, read_bytes
    from mesh.node_supervisor.seams import parse_bootstrap

    root, out, run_dir = (Path(p).absolute() for p in (root, out, run_dir))
    require((binary is None) != (installed_prefix is None), D.REFUSED_BINDING)
    require(not any(p.is_symlink() for p in (out, *out.parents)), D.REFUSED_AUTH)
    if installed_prefix is not None:
        source = Path(installed_prefix).absolute()
        require(source not in (out, *out.parents) and out not in (source, *source.parents),
            D.REFUSED_AUTH, 'tamper victim and original installation must be disjoint')
    parse_bootstrap(bootstrap)
    address = bootstrap.split('/')
    require(address[1] in ('ip4', 'ip6') and ipaddress.ip_address(address[2]).is_loopback, D.REFUSED_POLICY)
    oracle = external_oracle(run_dir)  # Exact external public root and signed CPU run.
    out.mkdir(mode=0o700)  # Refuse reuse; never mutate a caller's installation.
    trust_controls = _trust_controls(run_dir, out/'trust-control', oracle)
    prefix, volume, trust = out/'installed', out/'volume', out/'trust'
    root_pub = read_bytes(run_dir/'root.pub', 32)
    crl = read_bytes(run_dir/'crl.cbor', 128 << 10)
    if installed_prefix is None:
        binary = Path(binary).absolute()
        package.fresh_install(prefix=prefix, volume=volume, trust_dir=trust, bootstrap=bootstrap,
            root_pub=root_pub, crl=crl, image_class='sim', clock=local_clock_status,
            repo=root, pxp2p_bin=binary, ed25519_lib=binary.with_name('libpxp2p.dylib'),
            wire_math_lib=binary.with_name('libmesh_wire_math.dylib'))
    else:
        source, identity = environment._installed_cpu_package(installed_prefix)
        require([p['digest'] for p in oracle.run['packages']] == [bytes.fromhex(identity['sha256'])],
            D.REFUSED_BINDING, 'tamper victim must be the signed run package')
        # Mutate only a private byte copy. Rebuilding inside another import
        # environment can yield a different backend source inventory.
        shutil.copytree(source, prefix, symlinks=True)
        package._prepare_volume(volume)
        package._install_trust(trust, root_pub, crl)
    _, original = environment._installed_cpu_package(prefix)
    if installed_prefix is not None:
        require(original == identity, D.REFUSED_DIGEST)
    digest = 'sha256:'+package.artifact_package_digest(prefix=prefix, image_class='sim').hex()
    target = prefix/SOURCE
    before = read_bytes(target, 1 << 20)
    # LF and CR both terminate a Python source line. Only its content digest
    # changes in the manifest; the source remains valid and the size/mode match.
    mode = stat.S_IMODE(target.stat().st_mode)
    target.chmod(mode | stat.S_IWUSR)
    try:
        target.write_bytes(before.replace(b'\n', b'\r', 1))
    finally:
        target.chmod(mode)
    after = read_bytes(target, 1 << 20)
    require(before != after, D.REFUSED_STATE)
    try: environment._installed_cpu_package(prefix)
    except environment.TestEnvError as exc:
        require(isinstance(exc.__cause__, package.PackageError)
            and str(exc.__cause__) == 'corrupt package file '+SOURCE, D.REFUSED_STATE,
            'installed verifier refused an input other than the changed source')
    else: raise DynError(D.REFUSED_STATE, 'original installed-byte verifier accepted changed source')
    argv = environment._participant_argv(sys.executable, bootstrap, str(volume), 0,
        str(prefix/'bin/pxp2p'), str(out/'absent.join.token'), digest)
    env = dict(os.environ, **environment._participant_env(str(trust), digest))
    env.update(environment._installed_runtime_environment(prefix, sys.executable))
    # Keep this real child launch on posix_spawn while the caller's original
    # native/gRPC sessions are live. Only exact registered PIDs are cleaned.
    registry = OwnedProcesses()
    try:
        proc = registry.start(argv, cwd=prefix/'src', env=env, stdout=subprocess.PIPE)
        output, _ = proc.communicate(timeout=15)
        require(proc.returncode == int(SupervisorExit.CONFIG)
            and b'private package verification failed' in output, D.REFUSED_STATE,
            'tamper must reach the original staged package verifier, not another failure')
        registry.cleanup(grace_s=.1)
        require(not registry.forced_pids, D.REFUSED_STATE)
        exited = json.loads(read_bytes(volume/'supervisor_exit.json', 4096))
        require((exited['exit_class'], exited['status_name'], exited['code']) ==
            ('config', 'CONFIG', int(SupervisorExit.CONFIG)), D.REFUSED_STATE)
    finally:
        registry.cleanup(grace_s=.1)
    return dict(component_verified=True, acceptance_pass=False, whole_process_control_qualified=False,
        control='package-tamper', installed_package_sha256=original['sha256'],
        run_object_sha256=ids.sha256(oracle.run_env).hex(),
        original_source_sha256=ids.sha256(before).hex(), changed_source_sha256=ids.sha256(after).hex(),
        supervisor_pid=proc.pid, supervisor_returncode=proc.returncode,
        trust_controls=trust_controls,
        boundary='original staged supervisor package verification')


def main(argv=None):
    from ops.build.participant_macos import PackageError
    from ops.fleet.artifacts.layout import ArtifactError
    parser = argparse.ArgumentParser(allow_abbrev=False, description=__doc__)
    for flag in ('root', 'out', 'run-dir'): parser.add_argument('--'+flag, type=Path, required=True)
    victim = parser.add_mutually_exclusive_group(required=True)
    victim.add_argument('--binary', type=Path)
    victim.add_argument('--installed-prefix', type=Path)
    parser.add_argument('--bootstrap', required=True)
    args = parser.parse_args(argv)
    try:
        result = execute(args.root, args.out, run_dir=args.run_dir, bootstrap=args.bootstrap,
            binary=args.binary, installed_prefix=args.installed_prefix)
    except (DynError, OSError, ValueError, FirstContactError, ConfigError, PackageError, ArtifactError,
            environment.TestEnvError, subprocess.SubprocessError) as exc:
        print(json.dumps(dict(component_verified=False, acceptance_pass=False,
            whole_process_control_qualified=False, refusal=str(exc)[:240])))
        return 3
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == '__main__': raise SystemExit(main())
