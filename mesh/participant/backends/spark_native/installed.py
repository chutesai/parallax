"""Verify and load the OCI's source-built Spark modules before graph creation.

The OCI digest authenticates the receipt. This local integrity check grants no
hardware/class/owner eligibility and never accepts a research prebuilt path.
"""
import hashlib
import importlib
import importlib.metadata
import importlib.util
import json
from pathlib import Path
import platform
import sys

EXTENSIONS = {
    'fp4_expert_block_fast_sr': 'sparknet_fp4_expert_block_s8_fast_sr',
    'sparse_batched': 'sparknet_s12_sparse_batched',
    'device_backward': 'sparknet_s12_device_backward',
    'dense_batched': 'sparknet_s12_dense_batched',
    'consumer_backend': 'sparknet_s12_consumer_dgrad163',
    'consumer_original': 'sparknet_s12_consumer_dgrad163_original',
}


def verify(directory, *, participant_source, backend_source):
    from .build_native import QUALIFIED_PINS
    root = Path(directory)
    if root.is_symlink() or not root.is_dir():
        raise RuntimeError('native closure must be a regular directory')
    receipt = root / 'receipt.json'
    if receipt.is_symlink() or not receipt.is_file() or receipt.stat().st_size > 65536:
        raise RuntimeError('native receipt missing or oversized')
    doc = json.loads(receipt.read_bytes())
    if (doc.get('format') != 'spark-native-installed-v1' or doc.get('profile') != 'sparkperf4'
            or doc.get('class_id') != 'spark-gb10-128'
            or doc.get('participant_source_sha256') != participant_source
            or doc.get('source_sha256') != backend_source
            or doc.get('pins') != dict(QUALIFIED_PINS, python='3.12.3')
            or doc.get('compiler') != QUALIFIED_PINS['gcc']
            or doc.get('cutlass_commit') != '1afc6d355b8cb992398f17beb4425702f1d57ddd'
            or set(doc.get('binaries', {})) != set(EXTENSIONS)):
        raise RuntimeError('native receipt source/toolchain/module closure differs')
    expected = {'receipt.json'}
    for key, extension in EXTENSIONS.items():
        row = doc['binaries'][key]
        path = root / (extension + '.so')
        if row.get('extension') != extension or row.get('path') != str(path):
            raise RuntimeError('native receipt path or module differs: '+key)
        if path.is_symlink() or not path.is_file():
            raise RuntimeError('native output missing: '+key)
        with path.open('rb') as stream:
            header = stream.read(20)
            stream.seek(0)
            digest = hashlib.file_digest(stream, 'sha256').hexdigest()
        if header[:6] != b'\x7fELF\x02\x01' or header[18:20] != b'\xb7\x00':
            raise RuntimeError('native output is not little-endian ELF64 AArch64: '+key)
        if digest != row.get('sha256'):
            raise RuntimeError('native output digest differs: '+key)
        expected.add(path.name)
    if {p.name for p in root.iterdir()} != expected:
        raise RuntimeError('extra native closure input')
    return doc


def load(directory='/opt/parallax/share/spark-native', *, expected_recipe):
    """Bind only the six verified modules; no compilation or source fallback.

    The production backend mount must call this before constructing its graph,
    after independently validating its signed recipe and OCI package identity.
    """
    from .package import source_manifest
    from mesh.backends.spark_gb10.package import source_manifest as backend_manifest
    from .build_native import QUALIFIED_PINS
    from mesh.runtime.capability import SPARK_EXECUTION_RECIPES
    if type(expected_recipe) is not str or expected_recipe not in SPARK_EXECUTION_RECIPES:
        raise RuntimeError('unknown signed Spark execution recipe')
    if platform.system() != 'Linux' or platform.machine() not in ('aarch64', 'arm64'):
        raise RuntimeError('packaged native execution requires Linux ARM64')
    for name, key in (('torch', 'torch'), ('triton', 'triton'), ('flash-linear-attention', 'fla')):
        if importlib.metadata.version(name) != QUALIFIED_PINS[key]:
            raise RuntimeError('installed runtime pin differs: '+name)
    if platform.python_version() != '3.12.3':
        raise RuntimeError('installed Python patch differs from measured class')
    doc = verify(directory, participant_source=source_manifest()['sha256'],
                 backend_source=backend_manifest()['sha256'])
    import torch  # Resolve Torch shared libraries before dlopen; no device probe.
    loaded = {}
    for key, name in EXTENSIONS.items():
        if name in sys.modules:
            raise RuntimeError('native module loaded before closure verification: '+name)
        path = Path(doc['binaries'][key]['path'])
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        sys.modules[name] = module
        loaded[key] = module
    for key, module in loaded.items():
        wrapper = importlib.import_module('mesh.backends.spark_gb10.native.'+key)
        wrapper._EXT = module
        # The two consumer loaders use functools caches rather than _EXT.
        # Bind the same explicit packaged implementation for every caller.
        wrapper.load_extension = lambda *args, _module=module, **kwargs: _module
    return doc
