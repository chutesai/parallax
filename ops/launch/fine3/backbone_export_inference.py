#!/usr/bin/env python3
"""Convert a verified backbone checkpoint into the release tooling's inference export.

Re-verifies every SHA-256 digest, trunk state digest, and expert artifact checksum in the
backbone checkpoint, builds the authoritative MeshModel inference census, writes either
``mesh-relay-inference-export:1`` (default) or ``mesh-relay-compact-export:1`` (``--compact``),
and verifies the written inference export via ``relay_model_export.load_export`` or
``verify_compact_export``.

Usage:
  backbone_export_inference.py --checkpoint DIR --out DIR [--compact] [--attention-mode dense|sparse]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from mesh.runtime.backbone_checkpoint import (
    BackboneCheckpointError,
    export_inference_from_backbone_checkpoint,
)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", type=Path, required=True, help="Verified mesh-backbone-checkpoint:1 directory")
    ap.add_argument("--out", type=Path, required=True, help="Destination inference export directory (must not exist)")
    ap.add_argument("--compact", action="store_true", help="Write compact release export (mesh-relay-compact-export:1) instead of decoded BF16 shards (mesh-relay-inference-export:1)")
    ap.add_argument("--attention-mode", choices=("dense", "sparse"), default="dense")
    ap.add_argument("--disk-reserve-gb", type=int, default=0, help="Free disk reserve in GiB required on destination filesystem")
    ap.add_argument("--threads", type=int, default=4, help="Bound CPU threads (default 4; 0 = unbounded) so live export does not starve voters/relays")
    ap.add_argument("--nice", type=int, default=10, help="POSIX niceness increment (default 10; 0 = unchanged) so live export yields CPU to voters/relays")
    args = ap.parse_args(argv)

    try:
        res = export_inference_from_backbone_checkpoint(
            ckpt_dir=args.checkpoint,
            output_dir=args.out,
            compact=bool(args.compact),
            attention_mode=str(args.attention_mode),
            disk_reserve_bytes=int(args.disk_reserve_gb) << 30,
            threads=(int(args.threads) if int(args.threads) > 0 else None),
            nice=(int(args.nice) if int(args.nice) > 0 else None),
        )
        print("INFERENCE_EXPORT_READY " + json.dumps(res, sort_keys=True), flush=True)
        return 0
    except (BackboneCheckpointError, Exception) as exc:
        print(f"INFERENCE_EXPORT_ERROR: {exc}", file=sys.stderr, flush=True)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
