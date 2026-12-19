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
import time

ROOT = Path(__file__).resolve().parents[1]
PINS = dict(python='3.12', torch='2.12.1+cu130', triton='3.7.1', cuda='13.0',
            cutlass='v4.3.6', fla='0.5.2', gcc='12.3.0', arch='12.1a')
CLASS_PINS = {'spark-gb10-128': dict(PINS, python='3.12.3', torch='2.13.0+cu130', gcc='13.3.0')}


def verify_source_closure(expected_source_sha256):
    from ..package import source_manifest
    if (type(expected_source_sha256) is not str or len(expected_source_sha256) != 64
            or source_manifest()['sha256'] != expected_source_sha256):
        raise RuntimeError('complete backend source closure differs from independent package pin')
    return expected_source_sha256


def preflight(class_id=None, *, expected_source_sha256):
    verify_source_closure(expected_source_sha256)
    pins = CLASS_PINS.get(class_id, PINS).copy()
    if platform.system() != 'Linux' or platform.machine() not in ('aarch64', 'arm64'):
        raise RuntimeError('native build requires allocated Linux ARM64/GB10 host')
    python_pin = tuple(pins['python'].split('.'))
    if platform.python_version_tuple()[:len(python_pin)] != python_pin:
        raise RuntimeError('Python pin differs')
    versions = dict(python=platform.python_version())
    for package in ('torch', 'triton', 'flash-linear-attention'):
        key = 'fla' if package == 'flash-linear-attention' else package
        versions[key] = importlib.metadata.version(package)
        if versions[key] != pins[key]: raise RuntimeError(package+' pin differs: '+versions[key])
    cuda = Path(os.environ['CUDA_HOME']).resolve()
    nvcc = subprocess.check_output([str(cuda/'bin/nvcc'), '--version'], text=True)
    if 'release 13.0,' not in nvcc: raise RuntimeError('CUDA 13.0 required; CUDA 13.3 sparse binaries are incompatible')
    compiler = os.environ.get('CXX', 'g++')
    gcc = subprocess.check_output([compiler, '-dumpfullversion'], text=True).strip()
    if gcc != pins['gcc']: raise RuntimeError('GCC pin differs: '+gcc)
    cc = subprocess.check_output([os.environ.get('CC', 'gcc'), '-dumpfullversion'], text=True).strip()
    if cc != pins['gcc']: raise RuntimeError('C compiler pin differs: '+cc)
    versions.update(gcc=cc, gxx=gcc)
    cutlass = Path(os.environ['MESH_CUTLASS_DIR']).resolve()
    version = subprocess.check_output(['git', '-C', str(cutlass), 'describe', '--tags', '--exact-match', 'HEAD'], text=True).strip()
    if version != pins['cutlass']: raise RuntimeError('CUTLASS v4.3.6 exact tag required')
    if subprocess.check_output(['git', '-C', str(cutlass), 'status', '--porcelain', '--untracked-files=no'], text=True):
        raise RuntimeError('modified CUTLASS build input')
    commit = subprocess.check_output(['git', '-C', str(cutlass), 'rev-parse', 'HEAD'], text=True).strip()
    manifest = json.loads((ROOT/'TUNED_PROVENANCE.json').read_text())
    for row in manifest['files']:
        if hashlib.sha256((ROOT/row['destination']).read_bytes()).hexdigest() != row['packaged_sha256']:
            raise RuntimeError('selected source differs: '+row['destination'])
    os.environ['TORCH_CUDA_ARCH_LIST'] = pins['arch']
    os.environ['MAX_JOBS'] = '1'
    for name in list(os.environ):
        if name.startswith('SPARKNET_') and name.endswith('_PREBUILT'):
            raise RuntimeError('prebuilt research binary is not an admitted build input')
    return dict(source_sha256=expected_source_sha256, class_id=class_id, pins=pins, versions=versions, cutlass_commit=commit,
                cutlass_dir=str(cutlass), cuda_home=str(cuda), nvcc=nvcc, compiler=gcc)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--expected-source-sha256', required=True)
    parser.add_argument('--class-id', default=None)
    args = parser.parse_args()
    started = time.monotonic()
    report = preflight(args.class_id, expected_source_sha256=args.expected_source_sha256)
    print(json.dumps(dict(event='build_preflight', **report)), flush=True)
    binaries = {}
    for name in ('fp4_expert_block_fast_sr', 'sparse_batched', 'device_backward', 'dense_batched', 'consumer_backend', 'consumer_original'):
        extension_started = time.monotonic()
        print(json.dumps(dict(event='extension_start', name=name)), flush=True)
        module = importlib.import_module('mesh.backends.spark_gb10.native.'+name)
        extension = module.load_extension()
        binary = Path(extension.__file__)
        binaries[name] = dict(sha256=hashlib.sha256(binary.read_bytes()).hexdigest(), path=str(binary))
        print(json.dumps(dict(event='extension_built', name=name, seconds=time.monotonic()-extension_started)), flush=True)
    report['binaries'] = binaries
    report['build_seconds'] = time.monotonic()-started
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True)+'\n')

if __name__ == '__main__': main()
