"""Digest-covered backend package input and capability producer; device free."""
import argparse
import hashlib
import json
from pathlib import Path

from mesh.runtime.fleet_formats.tensors import pack, require
from . import frozen
from .research_loader import verify_sources


ROOT = Path(__file__).resolve().parent
TOOLCHAIN = dict(python='3.14.0', mlx='0.32.2', nanobind='2.15.0', cmake='4.1.2',
                 numpy='2.4.4', torch='2.11.0', apple_clang='21.0.0 (clang-2100.4.1.1)',
                 macos_sdk='27.2', deployment_target='27.0',
                 cpp_standard='20', architecture='arm64')


def verify_closure():
    verify_sources()
    manifest = json.loads((ROOT / 'DEPENDENCIES.json').read_text())
    require(hashlib.sha256((ROOT / 'frozen_config.json').read_bytes()).hexdigest() ==
            manifest['frozen_config_sha256'], 'frozen config changed')
    for row in manifest['files']:
        rel = Path(row['destination']).relative_to('mesh/participant/backends/mlx_native')
        require(hashlib.sha256((ROOT / rel).read_bytes()).hexdigest() == row['sha256'], 'native source changed: ' + str(rel))
    return len(manifest['files']) + verify_sources()


def source_paths(root):
    """Enumerate the checkout inputs used to stage this backend."""
    for path in sorted(root.rglob('*')):
        if not path.is_file() or any(p in ('__pycache__', 'build', 'lib') for p in path.relative_to(root).parts):
            continue
        require(not path.is_symlink(), 'package source symlink refused')
        yield path
    for name in ('mlx.py', 'mlx_model.py', 'mlx_state.py'):
        yield root.parent / name


def package_manifest():
    verify_closure()
    rows = []
    for path in source_paths(ROOT):
        require(path.is_file() and not path.is_symlink(), 'participant host source missing')
        rows.append(dict(path=path.relative_to(ROOT.parent).as_posix(), size=path.stat().st_size,
                         sha256=hashlib.sha256(path.read_bytes()).digest()))
    return dict(version=1, backend='mlx_m5', shape=frozen.SHAPE, files=rows, toolchain=TOOLCHAIN,
                compiled_modules=('_nax_direct_nn', '_nax_indexed_nn_join', '_nax_indexed_nt_lora_v1', '_deferred_seed'),
                entrypoint='mesh.participant.backends.mlx:attach', owner_eligible=False)


def installed_dependency_manifest():
    """Hash the actual provisioned build/runtime closure, without importing it.

    Called only by the granted build, never CPU plan/capability import. Versions
    alone cannot bind MLX's precompiled metallib or the libraries it links.
    """
    import importlib.metadata as metadata
    packages = {}
    for name in ('mlx', 'nanobind', 'cmake', 'numpy', 'torch'):
        distribution = metadata.distribution(name)
        require(distribution.version == TOOLCHAIN[name], 'installed dependency version differs: ' + name)
        files = []
        require(distribution.files is not None, 'installed dependency file inventory absent: ' + name)
        for entry in sorted(distribution.files, key=str):
            path = distribution.locate_file(entry)
            if path.is_file() and path.suffix != '.pyc':
                digest = hashlib.sha256()
                with path.open('rb') as stream:
                    for chunk in iter(lambda: stream.read(1 << 20), b''):
                        digest.update(chunk)
                files.append((str(entry), path.stat().st_size, digest.hexdigest()))
        packages[name] = dict(version=distribution.version, files=files)
    return packages


def capability(*, execution_profile, package_digest=None):
    require(execution_profile in ('cpu', 'sim', 'native'), 'unknown execution profile')
    digest = hashlib.sha256(pack(package_manifest())).digest()
    require(package_digest is None or package_digest == digest, 'backend package digest differs')
    return dict(capacity_class='m5max-128' if execution_profile == 'native' else None,
                backend='mlx-metal' if execution_profile == 'native' else execution_profile,
                execution_profile=execution_profile, shape_id=frozen.SHAPE, rank_count=1,
                package_digest=digest, owner_eligible=False, qualification='UNMEASURED',
                full_replica=None, residency=None, computed_cross_backend_bit_identity=False,
                canonical_base_format='pair8-logical-ternary', native_execution_format='mlx-qmm-2bit' if execution_profile == 'native' else None,
                factor_layout=('expert,rank,input', 'expert,output,rank'))


def equality_rule(*, operation, source_class, receiver_class, same_class_qualified=False,
                  canonical_recompute_certificate=None):
    """Authorization rule, not a tolerance checker or a certificate verifier.

    A certificate must be verified by the supervisor; bytes/presence alone
    never authorize. This backend intentionally offers no cross-class proof.
    """
    classes = ('spark-gb10-128', 'm5max-128')
    require(source_class in classes and receiver_class in classes, 'unknown production class')
    require(operation in ('transfer', 'gradient', 'fold-proof'), 'unknown numerical operation')
    if operation == 'transfer':
        return 'exact-received-bytes'
    if operation == 'gradient':
        return 'class-local-computation-no-equality-claim'
    require(source_class == receiver_class and same_class_qualified is True and
            canonical_recompute_certificate is None, 'fold proof needs qualified same-class execution; cross-class canonical recompute requires schema/proofs mount')
    return 'exact-complete-state-and-rank-digests'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--manifest', type=Path)
    args = parser.parse_args()
    data = pack(package_manifest())
    if args.manifest:
        with args.manifest.open('xb') as f:
            f.write(data)
    print(json.dumps(dict(source_files=verify_closure(), package_source_sha256=hashlib.sha256(data).hexdigest(),
                          toolchain=TOOLCHAIN, qualification='UNMEASURED')))


if __name__ == '__main__':
    main()
