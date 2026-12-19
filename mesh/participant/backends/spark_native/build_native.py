"""Build selected extensions from verified source on an allocated Linux slot.

No model/device initialization is needed by this build. JIT Triton kernels are
compiled by the full-shape smoke; their cache and measured binary hashes are
separate evidence from the source package digest.
"""
import argparse
import hashlib
import importlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import subprocess
import shutil

ROOT = Path(__file__).resolve().parent
PINS = dict(python='3.12', torch='2.12.1+cu130', triton='3.7.1', cuda='13.0',
            cutlass='v4.3.6', fla='0.5.2', gcc='12.3.0', arch='12.1a')
# The legacy toolchain stays explicit. This profile follows the measured
# sparkperf4 class closure; it does not change any numerical recipe.
QUALIFIED_PINS = dict(python='3.12', torch='2.13.0+cu130', triton='3.7.1', cuda='13.0',
                     cutlass='v4.3.6', fla='0.5.2', gcc='13.3.0', arch='12.1a')


def verify_source_closure(expected_source_sha256):
    from .package import source_manifest
    if (type(expected_source_sha256) is not str or len(expected_source_sha256) != 64
            or source_manifest()['sha256'] != expected_source_sha256):
        raise RuntimeError('complete backend source closure differs from independent package pin')
    return expected_source_sha256


def verify_selected_sources(root, manifest_name):
    manifest = json.loads((root/manifest_name).read_text())
    for row in manifest['files']:
        path = root/row['destination']
        if path.is_symlink() or hashlib.sha256(path.read_bytes()).hexdigest() != row['packaged_sha256']:
            raise RuntimeError('selected source differs: '+row['destination'])


def preflight(*, expected_source_sha256, profile='legacy'):
    verify_source_closure(expected_source_sha256)
    if profile not in ('legacy', 'sparkperf4'):
        raise RuntimeError('unknown native toolchain profile')
    pins = QUALIFIED_PINS if profile == 'sparkperf4' else PINS
    if platform.system() != 'Linux' or platform.machine() not in ('aarch64', 'arm64'):
        raise RuntimeError('native build requires allocated Linux ARM64/GB10 host')
    if platform.python_version_tuple()[:2] != tuple(pins['python'].split('.')):
        raise RuntimeError('Python pin differs')
    if profile == 'sparkperf4' and platform.python_version() != '3.12.3':
        raise RuntimeError('measured class requires Python 3.12.3')
    for package in ('torch', 'triton', 'flash-linear-attention'):
        key = 'fla' if package == 'flash-linear-attention' else package
        if importlib.metadata.version(package) != pins[key]: raise RuntimeError(package+' pin differs')
    cuda = Path(os.environ['CUDA_HOME']).resolve()
    nvcc = subprocess.check_output([str(cuda/'bin/nvcc'), '--version'], text=True)
    if 'release 13.0,' not in nvcc: raise RuntimeError('CUDA 13.0 required; CUDA 13.3 sparse binaries are incompatible')
    compiler = os.environ.get('CXX', 'g++')
    gcc = subprocess.check_output([compiler, '-dumpfullversion'], text=True).strip()
    if gcc != pins['gcc']: raise RuntimeError('GCC pin differs: '+gcc)
    if profile == 'sparkperf4' and subprocess.check_output(
            [os.environ.get('CC', 'gcc'), '-dumpfullversion'], text=True).strip() != pins['gcc']:
        raise RuntimeError('C compiler pin differs')
    cutlass = Path(os.environ['MESH_CUTLASS_DIR']).resolve()
    if profile == 'sparkperf4':
        inputs = json.loads(Path('/opt/parallax/build-inputs.json').read_text())
        files = {p.relative_to(cutlass).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                 for p in cutlass.rglob('*') if p.is_file() and not p.is_symlink()}
        if (cutlass != Path('/opt/parallax/share/cutlass') or not files
                or any(p.is_symlink() for p in cutlass.rglob('*'))
                or files != inputs.get('cutlass_files')
                or inputs.get('cutlass_commit') != '1afc6d355b8cb992398f17beb4425702f1d57ddd'):
            raise RuntimeError('packaged CUTLASS differs from host-verified HEAD closure')
        commit = inputs['cutlass_commit']
    else:
        version = subprocess.check_output(['git', '-C', str(cutlass), 'describe', '--tags', '--exact-match', 'HEAD'], text=True).strip()
        if version != pins['cutlass']: raise RuntimeError('CUTLASS v4.3.6 exact tag required')
        if subprocess.check_output(['git', '-C', str(cutlass), 'status', '--porcelain', '--untracked-files=no'], text=True):
            raise RuntimeError('modified CUTLASS build input')
        commit = subprocess.check_output(['git', '-C', str(cutlass), 'rev-parse', 'HEAD'], text=True).strip()
    if profile == 'sparkperf4':
        from mesh.backends.spark_gb10.package import ROOT as selected_root
        verify_selected_sources(selected_root, 'TUNED_PROVENANCE.json')
    else:
        verify_selected_sources(ROOT, 'PROVENANCE.json')
    os.environ['TORCH_CUDA_ARCH_LIST'] = pins['arch']
    os.environ['MAX_JOBS'] = '1'
    for name in list(os.environ):
        if name.startswith('SPARKNET_') and name.endswith('_PREBUILT'):
            raise RuntimeError('prebuilt research binary is not an admitted build input')
    return dict(source_sha256=expected_source_sha256, pins=dict(pins), cutlass_commit=commit, nvcc=nvcc, compiler=gcc)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--expected-source-sha256', required=True)
    parser.add_argument('--profile', choices=('legacy', 'sparkperf4'), default='legacy')
    parser.add_argument('--install-dir', type=Path)
    args = parser.parse_args()
    if args.profile == 'sparkperf4':
        from mesh.backends.spark_gb10.package import source_manifest
        report = preflight(expected_source_sha256=args.expected_source_sha256, profile=args.profile)
        report.update(class_id='spark-gb10-128', source_sha256=source_manifest()['sha256'])
        report['pins']['python'] = platform.python_version()
        report['participant_source_sha256'] = args.expected_source_sha256
        namespace = 'mesh.backends.spark_gb10.native.'
    else:
        report = preflight(expected_source_sha256=args.expected_source_sha256)
        namespace = 'mesh.participant.backends.spark_native.native.'
    if args.install_dir is not None:
        args.install_dir.mkdir(parents=True, exist_ok=False)
    binaries = {}
    names = ('fp4_expert_block_fast_sr', 'sparse_batched', 'device_backward', 'dense_batched', 'consumer_backend')
    if args.profile == 'sparkperf4':
        names += ('consumer_original',)
    for name in names:
        module = importlib.import_module(namespace+name)
        extension = module.load_extension()
        binary = Path(extension.__file__)
        if args.install_dir is not None:
            target = args.install_dir / binary.name
            shutil.copyfile(binary, target)
            binary = target
        binaries[name] = dict(sha256=hashlib.sha256(binary.read_bytes()).hexdigest(), path=str(binary),
                              extension=extension.__name__)
    report['binaries'] = binaries
    report['profile'] = args.profile
    report['format'] = 'spark-native-installed-v1'
    import torch
    if torch.cuda.is_initialized():
        raise RuntimeError('native CPU build initialized CUDA')
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True)+'\n')

if __name__ == '__main__': main()
