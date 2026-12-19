"""Consume package owners' manifests and original native receipts, device free."""

from dataclasses import dataclass
import json
from pathlib import Path

from mesh.wire import ids
from ops.qual.dyn_hardware.binding import VerifiedInputs, digest, require
from ops.qual.dyn_hardware.calls import _learner_commands
from ops.qual.dyn_hardware.provenance import sha256_file


def _read(path):
    path = Path(path)
    require(path.is_file() and not path.is_symlink(), 'regular package input required')
    return path.read_bytes()


def native_receipt(inputs):
    """Pin original build bytes before invoking either package producer."""
    require(type(inputs) is PackageInputs, 'typed native package inputs required')
    digest(inputs.expected_native_sha256, 'native receipt pin')
    raw = _read(Path(inputs.native_build) / 'BUILD.json')
    require(ids.sha256(raw) == inputs.expected_native_sha256, 'native build receipt differs')
    return raw


def _oci_blob(root, descriptor):
    text = descriptor.get('digest')
    require(type(text) is str and text.startswith('sha256:') and len(text) == 71 and
            all(c in '0123456789abcdef' for c in text[7:]), 'OCI SHA256 descriptor required')
    path = Path(root) / 'blobs' / 'sha256' / text[7:]
    require(path.is_file() and not path.is_symlink() and
            type(descriptor.get('size')) is int and path.stat().st_size == descriptor['size'] and
            sha256_file(path) == text[7:], 'OCI blob content differs')
    return path


def _linux_image(root, metadata, expected):
    from ops.build.participant_stage import accept_image_metadata

    actual = accept_image_metadata(metadata)
    require(actual == expected, 'OCI package differs from caller pin')
    path = Path(root) / 'blobs' / 'sha256' / actual.hex()
    raw = _read(path)
    require(ids.sha256(raw) == actual, 'OCI manifest content differs')
    manifest = json.loads(raw)
    require(manifest.get('schemaVersion') == 2 and 'config' in manifest and
            type(manifest.get('layers')) is list and bool(manifest['layers']), 'OCI image manifest required')
    config = json.loads(_read(_oci_blob(root, manifest['config'])))
    require(config.get('architecture') == 'arm64' and config.get('os') == 'linux', 'OCI class architecture differs')
    for layer in manifest['layers']:
        _oci_blob(root, layer)
    return actual


@dataclass(frozen=True)
class PackageInputs:
    class_id: str
    expected_stage_sha256: bytes
    expected_native_sha256: bytes
    native_build: Path
    # Linux: actual OCI content plus buildx metadata. Mac: installed prefix and
    # original executable inputs required by the package owner's stage_manifest.
    prefix: Path | None = None
    oci_layout: Path | None = None
    metadata: Path | None = None
    python_bin: Path | None = None
    pxp2p_bin: Path | None = None


@dataclass(frozen=True, init=False)
class BoundPackage:
    class_id: str
    package_digest: bytes
    stage_sha256: bytes
    native_sha256: bytes
    learner_argv: tuple[str, ...]
    install_argv: tuple[str, ...]

    def __init__(self, inputs, *, verified, repo):
        require(type(inputs) is PackageInputs and type(verified) is VerifiedInputs, 'typed package inputs required')
        require(inputs.class_id in verified.pins.classes, 'package class differs')
        expected = dict(verified.pins.packages)[inputs.class_id]
        digest(inputs.expected_stage_sha256, 'stage pin')
        receipt_raw = native_receipt(inputs)
        require(verified.pins.shape == 'fine3_f7168_k10' and verified.run['execution_profile'] == 'production',
                'native package requires production shape/profile')
        learners = _learner_commands(Path(repo))
        if inputs.class_id == 'spark-gb10-128':
            from ops.build import participant_stage as owner
            from mesh.participant.backends.spark_native.build_native import PINS
            from mesh.participant.backends.spark_native.package import source_manifest

            stage = owner.stage_manifest(inputs.class_id, root=Path(repo))
            require(stage['source_dirty'] is False, 'dirty package source')
            receipt = json.loads(receipt_raw)
            require(receipt.get('source_sha256') == source_manifest()['sha256'] and
                    receipt.get('pins') == PINS, 'native build source/toolchain differs')
            binaries = receipt.get('binaries')
            require(type(binaries) is dict and set(binaries) == {'fp4_expert_block_fast_sr',
                    'sparse_batched', 'device_backward', 'dense_batched', 'consumer_backend'},
                    'native binary inventory differs')
            for row in binaries.values():
                require(type(row) is dict and ids.sha256(_read(row['path'])).hex() == row.get('sha256'),
                        'native binary content differs')
            actual = _linux_image(inputs.oci_layout, json.loads(_read(inputs.metadata)), expected)
            command = owner.hardware_argv(inputs.class_id, verified.pins.shape, 'learner', rank=1)
            require(command == stage['install_argv'] and learners['spark_agrees'], 'Linux command differs')
            learner = learners['spark_command']
        else:
            from ops.build import participant_macos as owner

            # The owner validates all four modules, source, dependency closure,
            # ABI and Mach-O ranges. Preserve its original receipt bytes.
            stage = owner.stage_manifest(inputs.class_id, repo=Path(repo), native_build=inputs.native_build,
                python_bin=inputs.python_bin, pxp2p_bin=inputs.pxp2p_bin)
            require(inputs.prefix is not None, 'installed Mac prefix required')
            doc = owner.verify_prefix(inputs.prefix)
            actual = owner.artifact_package_digest(inputs.class_id, prefix=inputs.prefix)
            require(actual == bytes.fromhex(stage['sha256']) and doc['image_class'] == 'prod',
                    'installed Mac package differs from native stage')
            require(_read(Path(inputs.prefix) / 'native-build.json') == receipt_raw,
                    'installed native receipt differs')
            command = stage['install_argv']
            learner = owner.hardware_argv(inputs.class_id, verified.pins.shape, rank=1)
            require(learners['mac_agrees'] and learner == learners['mac_command'], 'Mac command differs')
        require(actual == expected, 'installed package differs from accepted run')
        require(bytes.fromhex(stage['sha256']) == inputs.expected_stage_sha256, 'current stage differs')
        for name, value in dict(class_id=inputs.class_id, package_digest=actual,
                stage_sha256=inputs.expected_stage_sha256, native_sha256=inputs.expected_native_sha256,
                learner_argv=tuple(learner), install_argv=tuple(command)).items():
            object.__setattr__(self, name, value)
