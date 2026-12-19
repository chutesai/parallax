"""Deterministic backend source package and unsigned native measurement producer."""
from dataclasses import asdict
import hashlib
import io
import json
from pathlib import Path
import tarfile

from mesh.runtime.fleet_formats import tensors as F
from mesh.wire import ids

ROOT = Path(__file__).resolve().parent


def load_packaged_native(*, expected_recipe, directory='/opt/parallax/share/spark-native'):
    """Verify installed source/runtime/binaries before the production graph mount."""
    from .installed import load
    return load(directory, expected_recipe=expected_recipe)


def source_manifest():
    files = {}
    for path in sorted(ROOT.rglob('*')):
        F.require(not path.is_symlink(), 'package symlink refused')
        if not path.is_file() or '__pycache__' in path.parts or path.suffix in ('.pyc', '.so', '.o'):
            continue
        if 'reference' in path.relative_to(ROOT).parts: continue
        F.require(not path.is_symlink(), 'package symlink refused')
        files[path.relative_to(ROOT).as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
    entrypoints = {}
    for name in ('spark.py', 'spark_kernels.py'):
        path = ROOT.parent/name
        F.require(path.is_file() and not path.is_symlink(), 'packaged entrypoint missing')
        entrypoints[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    encoded = F.pack(dict(files=files, entrypoints=entrypoints))
    return dict(format='spark-backend-source-v2', files=files, entrypoints=entrypoints,
                sha256=hashlib.sha256(encoded).hexdigest(),
                shape='fine3_f7168_k10', capacity_class='spark-gb10-128', qualification='UNSEALED')


def build_source_package(destination):
    manifest = source_manifest()
    path = Path(destination)
    with path.open('xb') as output, tarfile.open(fileobj=output, mode='w', format=tarfile.USTAR_FORMAT) as archive:
        contents = {'mesh/participant/backends/spark_native/'+name: (ROOT/name).read_bytes()
                    for name in manifest['files']}
        contents.update({'mesh/participant/backends/'+name: (ROOT.parent/name).read_bytes()
                         for name in manifest['entrypoints']})
        contents['SOURCE_MANIFEST.json'] = (json.dumps(manifest, sort_keys=True, indent=2)+'\n').encode()
        for name, data in sorted(contents.items()):
            entry = tarfile.TarInfo(name)
            entry.size, entry.mtime, entry.mode = len(data), 0, 0o644
            entry.uid = entry.gid = 0
            archive.addfile(entry, io.BytesIO(data))
    return dict(source_sha256=manifest['sha256'], archive_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                bytes=path.stat().st_size, qualification='UNSEALED')


def measurement(*, context, package_digest, shape_cid, before, after,
                residency_capture, microbatch_tokens, accumulation,
                measured_owner_result, owner_blocks):
    """Produce real local counters/UMA evidence. Signing belongs to supervisor.

    The merged EvidenceBinding validator explicitly admits CPU/sim only. This
    local canonical artifact deliberately cannot masquerade as that wire record.
    Owner fit and does-not-fit remain distinct; neither grants eligibility.
    """
    from mesh.node_supervisor.benchmark import Progress, ResidencyCapture
    from mesh.runtime.capability import Residency
    F.require(context.execution_profile == 'cuda', 'native measurement requires CUDA profile')
    F.require(type(package_digest) is bytes and len(package_digest) == 32 and ids.is_cid(shape_cid), 'package/shape identities required')
    F.require(type(before) is Progress and type(after) is Progress and after.tokens > before.tokens
              and after.elapsed_ns > before.elapsed_ns, 'productive progress required')
    F.require(type(residency_capture) is ResidencyCapture and type(residency_capture.residency) is Residency
              and residency_capture.full_replica is True and residency_capture.residency_basis == 'disjoint-high-water',
              'measured full-replica disjoint residency required')
    residency_capture.residency.validate()
    F.require(type(microbatch_tokens) is int and microbatch_tokens == 4096 and
              type(accumulation) is int and accumulation > 0, 'frozen batch and class accumulation required')
    F.require(measured_owner_result in ('fit', 'does-not-fit', 'unknown') and
              type(owner_blocks) is int and owner_blocks >= 0, 'explicit measured owner result required')
    F.require(measured_owner_result != 'fit' or (owner_blocks > 0 and residency_capture.residency.owner_bytes > 0),
              'owner fit needs measured owner additions')
    return F.pack(dict(format='spark-local-measurement-v1', context=asdict(context),
        package_digest=package_digest, shape_cid=shape_cid, before=asdict(before), after=asdict(after),
        residency=asdict(residency_capture.residency), microbatch_tokens=microbatch_tokens,
        accumulation=accumulation, owner_result=measured_owner_result, owner_blocks=owner_blocks,
        qualification='UNSEALED', owner_eligible=False))


def comparison_rule(source_class, receiver_class, *, independently_computed):
    """Cross-class transfer preserves bytes; computed authorization fails closed."""
    classes = {'spark-gb10-128', 'm5max-128'}
    F.require(source_class in classes and receiver_class in classes, 'unknown production class')
    if not independently_computed: return 'preserve-received-bits'
    F.require(source_class == receiver_class, 'cross-class computation requires certified canonical recomputation')
    return 'same-class-bit-equality'
