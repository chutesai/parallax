"""Inspect the final native closure from actual OCI layers, without extraction."""
import hashlib
import json
import re
from pathlib import PurePosixPath
import tarfile

DIRECTORY = 'opt/parallax/share/spark-native'
MODULES = {
    'fp4_expert_block_fast_sr': 'sparknet_fp4_expert_block_s8_fast_sr',
    'sparse_batched': 'sparknet_s12_sparse_batched',
    'device_backward': 'sparknet_s12_device_backward',
    'dense_batched': 'sparknet_s12_dense_batched',
    'consumer_backend': 'sparknet_s12_consumer_dgrad163',
    'consumer_original': 'sparknet_s12_consumer_dgrad163_original',
}


def native_closure(archive, manifest):
    files = {}
    receipt = None
    for descriptor in manifest['layers']:
        with archive.extractfile('blobs/sha256/'+descriptor['digest'][7:]) as stream:
            with tarfile.open(fileobj=stream, mode='r|*') as layer:
                for entry in layer:
                    path = str(PurePosixPath(entry.name))
                    if path.startswith('/') or '..' in PurePosixPath(path).parts:
                        raise ValueError('unsafe OCI layer path')
                    # A parent whiteout/symlink could hide the otherwise valid
                    # receipt. Refuse ambiguous closure overlays rather than
                    # accidentally treating an earlier layer as the final one.
                    if any(path == parent or path == str(PurePosixPath(parent).with_name('.wh.'+PurePosixPath(parent).name))
                           or path == parent+'/.wh..wh..opq'
                           for parent in ('opt', 'opt/parallax', 'opt/parallax/share', DIRECTORY)):
                        if not entry.isdir():
                            raise ValueError('native closure ancestor replaced')
                    if not path.startswith(DIRECTORY+'/'):
                        continue
                    if entry.isdir():
                        continue
                    if not entry.isfile() or entry.size > 512*1024**2:
                        raise ValueError('native OCI input is not a bounded regular file')
                    with layer.extractfile(entry) as binary:
                        if path == DIRECTORY+'/receipt.json':
                            if entry.size > 65536:
                                raise ValueError('native OCI receipt oversized')
                            raw = binary.read()
                            receipt = json.loads(raw)
                            digest = hashlib.sha256(raw).hexdigest()
                        else:
                            header = binary.read(20)
                            if header[:6] != b'\x7fELF\x02\x01' or header[18:20] != b'\xb7\x00':
                                raise ValueError('native OCI output is not ELF64 AArch64')
                            hasher = hashlib.sha256(header)
                            for block in iter(lambda: binary.read(1024**2), b''):
                                hasher.update(block)
                            digest = hasher.hexdigest()
                    files[path] = digest
    if (not isinstance(receipt, dict) or receipt.get('format') != 'spark-native-installed-v1'
            or receipt.get('profile') != 'sparkperf4' or receipt.get('class_id') != 'spark-gb10-128'
            or set(receipt.get('binaries', {})) != set(MODULES)
            or receipt.get('pins') != dict(python='3.12.3', torch='2.13.0+cu130', triton='3.7.1',
                cuda='13.0', cutlass='v4.3.6', fla='0.5.2', gcc='13.3.0', arch='12.1a')
            or receipt.get('compiler') != '13.3.0'
            or receipt.get('cutlass_commit') != '1afc6d355b8cb992398f17beb4425702f1d57ddd'
            or any(re.fullmatch('[0-9a-f]{64}', str(receipt.get(key))) is None
                   for key in ('source_sha256', 'participant_source_sha256'))):
        raise ValueError('final OCI native receipt/module closure missing')
    expected = {DIRECTORY+'/receipt.json'}
    for key, module in MODULES.items():
        path = DIRECTORY+'/'+module+'.so'
        row = receipt['binaries'][key]
        if row.get('path') != '/'+path or row.get('extension') != module or files.get(path) != row.get('sha256'):
            raise ValueError('final OCI native receipt/binary differs: '+key)
        expected.add(path)
    if set(files) != expected:
        raise ValueError('extra or missing final OCI native file')
    return dict(receipt_sha256=files[DIRECTORY+'/receipt.json'],
                participant_source_sha256=receipt['participant_source_sha256'],
                backend_source_sha256=receipt['source_sha256'],
                binaries={name: row['sha256'] for name, row in receipt['binaries'].items()})
