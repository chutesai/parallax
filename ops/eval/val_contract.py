"""Seal and verify validation artifacts. No model forward precedes verification.

A contract names ONE series with the trainer's definition of it:
``layout`` = "long_set" (eval/val_mix: member-pure batches, window-weighted
batch means) or "primary" (eval/val_real: file-order batches, batch mean);
``batch_size`` = the trainer's sealed eval batch size (--batch-size);
``packing`` = the packing the sealed run evaluates with: a PackedDocsConfig
document, or the string "none" (unpacked, unmasked). The primary series is
always unpacked; a long set is packed ONLY when the run trains packed (the
sealed run does not: MESH_MICROBATCH_CUDAGRAPH=1 forbids packed docs), and
ops/qual/val_parity.py refuses a contract whose packing disagrees with the
sealed release. See ops/eval/contracts/README.md.
"""
from __future__ import annotations
import hashlib
import json
import os
import re
import tempfile
import urllib.request
from pathlib import Path

LAYOUTS = ("long_set", "primary")
PACKING_NONE = "none"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def packing_config(meta):
    """The PackedDocsConfig of a contract, or None for an explicitly unpacked one."""
    from mesh.data.packed_docs import PackedDocsConfig
    packing = meta["packing"]
    if packing == PACKING_NONE:
        return None
    if not isinstance(packing, dict):
        raise ValueError('packing must be a PackedDocsConfig document or "none"')
    config = PackedDocsConfig(**packing)
    if not config.enabled:
        raise ValueError('a packed contract must have packing.enabled; unpacked contracts say packing: "none"')
    return config


REQUIRED_KEYS = ('url', 'sidecar_url', 'bytes', 'sha256', 'sidecar_sha256', 'seq_len', 'n_windows', 'layout', 'batch_size', 'packing')


def validate_contract(meta):
    if not isinstance(meta, dict):
        raise ValueError('contract must be a mapping')
    missing = [k for k in REQUIRED_KEYS if k not in meta]
    if missing:
        raise ValueError(f'contract incomplete, missing {missing}')
    for key in ('sha256', 'sidecar_sha256'):
        if not re.fullmatch('[0-9a-f]{64}', str(meta.get(key, ''))):
            raise ValueError(f'{key}: full digest required')
    if int(meta['bytes']) != int(meta['n_windows']) * (int(meta['seq_len']) + 1) * 4:
        raise ValueError('invalid validation geometry')
    if min(int(meta[k]) for k in ('bytes', 'n_windows', 'seq_len')) <= 0:
        raise ValueError('empty validation artifact')
    layout = str(meta.get('layout', ''))
    if layout not in LAYOUTS:
        raise ValueError(f'layout must be one of {LAYOUTS}')
    if int(meta.get('batch_size', 0)) < 1:
        raise ValueError('batch_size: the trainer eval batch size (>= 1) is part of the series definition')
    packed = packing_config(meta) is not None
    if layout == 'primary' and packed:
        raise ValueError('the primary series is unpacked: packing must be "none"')
    if layout == 'primary' and int(meta['n_windows']) % int(meta['batch_size']):
        raise ValueError('primary layout needs whole batches')
    for key in ('url', 'sidecar_url'):
        if not str(meta[key]).startswith(('http://', 'https://', 'file://', 'repo://')):
            raise ValueError(f'{key}: explicit artifact URL required')


def verify_bytes(meta, binary, sidecar):
    validate_contract(meta)
    if len(binary) != int(meta['bytes']) or digest(binary) != meta['sha256']:
        raise ValueError('validation size/sha256 mismatch')
    if digest(sidecar) != meta['sidecar_sha256']:
        raise ValueError('validation sidecar identity mismatch')
    doc = json.loads(sidecar)
    for key in ('bytes', 'sha256', 'seq_len', 'n_windows'):
        if doc.get(key) != meta[key]:
            raise ValueError(f'validation sidecar {key} mismatch')
    from mesh.runtime.eval_windows import parse_val_mix_sidecar
    sources = parse_val_mix_sidecar(doc, n_windows=int(meta['n_windows']))
    if len(sources) != int(meta['n_windows']):
        raise ValueError('sidecar window count mismatch')
    return sources


def _read(url, mirrors=()):
    if url.startswith('repo://'):
        root = Path(__file__).resolve().parents[2]
        path = (root / url[7:]).resolve()
        if not path.is_relative_to(root):
            raise ValueError('unsafe repo artifact URL')
        return path.read_bytes()
    errors = []
    for candidate in (url, *mirrors):
        try:
            with urllib.request.urlopen(candidate, timeout=60) as response:
                return response.read()
        except Exception as exc:  # noqa: BLE001 - the next mirror is tried; all failures are reported
            errors.append(f'{candidate}: {type(exc).__name__}: {exc}')
    raise RuntimeError('validation artifact unavailable: ' + '; '.join(errors))


def verified_artifacts(meta, cache):
    """Reverify cache hits; download to memory (primary URL, then mirrors), publish
    only after BOTH identities pass."""
    validate_contract(meta)
    cache = Path(cache)
    key = digest(json.dumps(meta, sort_keys=True).encode())
    binary_path, side_path = cache / (key + '.bin'), cache / (key + '.json')
    if binary_path.exists() and side_path.exists():
        return binary_path, verify_bytes(meta, binary_path.read_bytes(), side_path.read_bytes())
    mirrors = [str(u) for u in (meta.get('mirror_urls') or [])]
    binary = _read(meta['url'], mirrors)
    sidecar = _read(meta['sidecar_url'], [u + '.json' for u in mirrors if meta['sidecar_url'] == meta['url'] + '.json'])
    sources = verify_bytes(meta, binary, sidecar)
    cache.mkdir(parents=True, exist_ok=True)
    for path, data in ((binary_path, binary), (side_path, sidecar)):
        fd, temporary = tempfile.mkstemp(dir=cache)
        try:
            with os.fdopen(fd, 'wb') as stream:
                stream.write(data)
                stream.flush(); os.fsync(stream.fileno())   # a crash never publishes a short file
            os.replace(temporary, path)
        finally:
            Path(temporary).unlink(missing_ok=True)
    return binary_path, sources


def seal(path, url, *, seq_len, packing, layout, batch_size):
    """Both series use exactly this contract shape and sidecar identity."""
    path = Path(path)
    binary, sidecar = path.read_bytes(), Path(str(path) + '.json').read_bytes()
    meta = dict(url=url, sidecar_url=url + '.json', bytes=len(binary), sha256=digest(binary),
                sidecar_sha256=digest(sidecar), seq_len=int(seq_len),
                n_windows=len(binary) // ((int(seq_len) + 1) * 4), layout=str(layout),
                batch_size=int(batch_size), packing=packing)
    verify_bytes(meta, binary, sidecar)
    return meta


def main():
    import argparse
    from dataclasses import asdict
    from mesh.data.packed_docs import PackedDocsConfig
    ap = argparse.ArgumentParser(description='seal val_mix (long_set) + val_real (primary, unpacked) contracts with the sealed run\'s packing')
    ap.add_argument('--val-mix-packing', choices=['none', 'packed'], default='none',
                    help='the packing the sealed run evaluates with: none (this release: MESH_MICROBATCH_CUDAGRAPH=1 forbids packed docs) or packed')
    for name in ('val-mix', 'val-real'):
        ap.add_argument('--' + name, required=True)
        ap.add_argument('--' + name + '-url', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--seq-len', type=int, default=4096)
    ap.add_argument('--batch-size', type=int, default=1, help='the trainer eval batch size sealed in the wrappers (--batch-size)')
    args = ap.parse_args()
    contracts = {
        'val_mix': seal(args.val_mix, args.val_mix_url, seq_len=args.seq_len, layout='long_set', batch_size=args.batch_size,
                        packing=(PACKING_NONE if args.val_mix_packing == 'none' else asdict(PackedDocsConfig(enabled=True)))),
        'val_real': seal(args.val_real, args.val_real_url, seq_len=args.seq_len, layout='primary',
                         batch_size=args.batch_size, packing=PACKING_NONE),
    }
    Path(args.out).write_text(json.dumps(contracts, indent=2) + '\n')


if __name__ == '__main__':
    main()
