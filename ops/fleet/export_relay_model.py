#!/usr/bin/env python3
"""Offline/relay-host inference exporter. Never modifies a running trainer.

Example: python -m ops.fleet.export_relay_model --producer-config config.json
 --coverage coverage.json --output /archive/model-export
The independent coverage census must be authored from the inference model's
state_dict (including buffers), projection geometry and immutable constants.
"""
import argparse
import json
from pathlib import Path
import shutil
import tempfile

import torch

from mesh.runtime.relay_model_export import export_model, load_export, verify_faa_commit_bundle, export_compact_model, load_compact_export, verify_compact_export


def faa_identity(config):
    """The FAA identity this exporter presents: the producer's registered reader id."""
    return dict(run_id=config['run_id'], generation=config['generation'],
                node_id=int(config.get('producer_node_id', 900)), incarnation='inference-export')


def fetch_canonical_indexer_bundle(config):
    """Verified canonical indexer bundle from the FAA authority, or None when the producer config
    names no authority. Raises on an unregistered identity or an uninitialized authority."""
    if not config.get('faa_endpoint'):
        return None
    from mesh.runtime.indexer_faa_transport import FAAClient
    token = Path(config['faa_token_file']).read_text().strip()
    client = FAAClient(config['faa_endpoint'], token=token, timeout_s=120)
    try:
        status, blobs = client.call('status', dict(faa_identity(config), include_bundle=True))
        if not status.get('initialized') or len(blobs) != 1:
            raise ValueError('canonical indexer bundle unavailable')
        verify_faa_commit_bundle(blobs[0], status)
        return blobs[0]
    finally:
        client.close()


def fetch_canonical_router_bundle(config):
    """HOTPATCH 2026-09-18 relay_b: the router is FAA-owned (object 'router'); the compact export needs its canonical
    gate weights + fp32 bias, which live only in the relay_b router FAA store."""
    if config.get('router_family') == 'router_avg':
        return None
    if not config.get('faa_endpoint'):
        return None
    from mesh.runtime.indexer_faa_transport import FAAClient
    token = Path(config['faa_token_file']).read_text().strip()
    client = FAAClient(config['faa_endpoint'], token=token, timeout_s=120)
    try:
        status, blobs = client.call('status', dict(faa_identity(config), include_bundle=True, object_id='router'))
        if not status.get('initialized') or len(blobs) != 1:
            raise ValueError('canonical router bundle unavailable')
        return blobs[0]
    finally:
        client.close()


def fetch_step_clock(url, *, timeout=20.0, opener=None):
    """The data authority's served-token clock at cut time (its /status document).
    Refuses a document without an integer served_tokens: an export without the
    clock would put a hole in the bench headline, never a silent estimate."""
    import time
    import urllib.request
    opener = opener or urllib.request.urlopen
    with opener(url, timeout=timeout) as response:
        doc = json.loads(response.read().decode())
    if not isinstance(doc.get('served_tokens'), int):
        raise ValueError(f'token clock {url}: no integer served_tokens in the status document')
    return dict(tokens=int(doc['served_tokens']), served_samples=doc.get('served_samples'),
                phase_id=doc.get('phase_id'), source=str(url), fetched_at=time.time())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--producer-config', required=True)
    parser.add_argument('--coverage', required=True)
    parser.add_argument('--model-config', required=True, help='exact hash-bound model config JSON bytes')
    parser.add_argument('--constants', help='weights-only tensor file for explicitly hashed immutable buffers')
    parser.add_argument('--output', required=True)
    parser.add_argument('--compact',action='store_true',help='Keep native expert frames, no BF16 expert expansion or optimizer')
    parser.add_argument('--token-clock-url', default='', help='data authority /status URL: its served_tokens is stamped into the manifest (step_clock) at cut time; a fetch failure fails the export')
    args = parser.parse_args()
    from ops.fleet.pack_producer import production_sources, production_digest
    from mesh.runtime.pack_producer import build_pack, BuildLimits
    from mesh.runtime.trunk_syncer.install import install
    config = json.loads(Path(args.producer_config).read_text())
    coverage = json.loads(Path(args.coverage).read_text())
    if config['run_id'] != coverage['run_id'] or config['generation'] != coverage['generation']:
        raise ValueError('source/coverage generation mismatch')
    sources = production_sources(config)
    step_clock = fetch_step_clock(args.token_clock_url) if args.token_clock_url else None
    from mesh.runtime.relay_model_export import PublishedHeadSnapshot
    published = PublishedHeadSnapshot(sources["head_source"])
    # Canonical indexer bundle FIRST (start023 ledger row 79): the FAA authority refuses unregistered
    # identities, and discovering that only after a multi-GB pack build cost an hour per attempt.
    bundle = fetch_canonical_indexer_bundle(config)
    if (coverage.get('inference_policy') or {}).get('router_weight_source') == 'trunk_router_avg':
        config = dict(config, router_family='router_avg')
    router_bundle = fetch_canonical_router_bundle(config)  # HOTPATCH 2026-09-18 relay_b
    root = Path(tempfile.mkdtemp(prefix='relay-export-'))
    try:
        result = build_pack(root=root, run_id=config['run_id'], generation=config['generation'], sequence=0,
            layouts=sources['layouts'], trunk_source=sources['trunk_source'], head_source=published,
            wire_keys=sources['wire_keys'], genesis_pub=None, install_fn=install, digest_fn=production_digest,
            limits=BuildLimits(workers=2, max_bytes_per_s=float(config.get('max_mbps',64))*1e6/8,
                               disk_reserve_bytes=int(config.get('disk_reserve_gb',20))<<30),
            model_config_sha256=coverage['model_config_sha256'])
        constants = torch.load(args.constants, map_location='cpu', weights_only=True) if args.constants else None
        exporter=export_compact_model if args.compact else export_model
        manifest = exporter(pack_dir=result.directory, output=args.output, layouts=sources['layouts'],
            coverage=coverage, indexer_bundle=bundle, router_bundle=router_bundle, constants=constants,
            published_heads=published.heads, step_clock=step_clock, model_config=Path(args.model_config).read_bytes(),
            disk_reserve_bytes=int(config.get("disk_reserve_gb",20))<<30)
        # Independent parsing/digest/coverage pass, not a model-quality claim.
        verified=verify_compact_export(args.output) if args.compact else None
        count=len(verified['tensors']) if verified else len(load_export(args.output))
        print(json.dumps(dict(artifact=args.output,tensors=count,kind=manifest['artifact_kind'],payload_bytes=manifest.get('payload_bytes'))))
    finally:
        shutil.rmtree(root, ignore_errors=True)
        for name in ('trunk_source', 'head_source'):
            close = getattr(sources.get(name), 'close', None)
            if close:
                close()


if __name__ == '__main__':
    main()
