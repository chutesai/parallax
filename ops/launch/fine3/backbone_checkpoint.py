#!/usr/bin/env python3
"""Create or verify a complete, digest-verified model checkpoint from published backbone records.

Reads ONLY published records on the trusted side (verified run-object.cbor, trunk_genesis,
owner_genesis_bank, non-blocking snapshot copies of relay SQLite stores, and content-addressed
relay blobs). Never stops, slows, locks, or inspects live processes' memory, and never writes
inside the live run directory.

Usage:
  backbone_checkpoint.py create --work-dir WORK --root-pub ROOT_PUB --out DIR [--version latest|min-head|N]
  backbone_checkpoint.py verify --checkpoint DIR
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
    create_backbone_checkpoint,
    verify_backbone_checkpoint,
)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser("create", help="Create a verified backbone checkpoint from published run records")
    c.add_argument("--work-dir", type=Path, required=True, help="Live (or stopped) run work directory (read-only)")
    c.add_argument("--root-pub", type=Path, required=True, help="Pinned root public key file outside work-dir")
    c.add_argument("--out", type=Path, required=True, help="Destination checkpoint directory (must not exist, must be outside work-dir)")
    c.add_argument("--version", default="latest", help="Target trunk version: non-negative integer N, 'min-head', 'cut:<N>', or 'latest' (default)")
    c.add_argument("--expert-max-version", type=int, default=None, help="Optional cap on EVL expert version included")
    c.add_argument("--relay-dir", type=Path, action="append", default=None, help="Explicit relay volume dirs (defaults to WORK/volumes/*)")
    c.add_argument("--genesis-dir", type=Path, default=None, help="Explicit trunk_genesis directory")
    c.add_argument("--offer-store", type=Path, default=None, help="Optional check_run_trunk offer-store holding archived published blobs")
    c.add_argument("--scratch", type=Path, default=None, help="Optional scratch directory outside work-dir for SQLite snapshots")
    c.add_argument("--threads", type=int, default=4, help="Bound CPU threads (default 4; 0 = unbounded) so live drills do not starve voters/relays")
    c.add_argument("--nice", type=int, default=10, help="POSIX niceness increment (default 10; 0 = unchanged) so live drills yield CPU to voters/relays")

    v = sub.add_parser("verify", help="Verify all SHA-256 digests, trunk state hashes, and expert frames in a backbone checkpoint")
    v.add_argument("--checkpoint", type=Path, required=True, help="Backbone checkpoint directory to verify")

    args = ap.parse_args(argv)
    try:
        if args.cmd == "create":
            ver: int | str = int(args.version) if str(args.version).isdigit() else str(args.version)
            res = create_backbone_checkpoint(
                work_dir=args.work_dir,
                root_pub=args.root_pub,
                output_dir=args.out,
                version=ver,
                expert_max_version=args.expert_max_version,
                relay_dirs=args.relay_dir,
                genesis_dir=args.genesis_dir,
                offer_store=args.offer_store,
                scratch_dir=args.scratch,
                threads=(int(args.threads) if int(args.threads) > 0 else None),
                nice=(int(args.nice) if int(args.nice) > 0 else None),
            )
            summary = {
                "ok": True,
                "schema": res["schema"],
                "output_dir": res["output_dir"],
                "manifest_sha256": res["manifest_sha256"],
                "run_id": res["run_id"],
                "shape_id": res["shape_id"],
                "target_version_spec": res["target_version_spec"],
                "trunk_version_min": min(res["trunk_versions"].values()),
                "trunk_version_max": max(res["trunk_versions"].values()),
                "experts_total": len(res["experts"]),
                "expert_sources": res["expert_sources"],
                "adapters_in_published_model": res["adapters_in_published_model"],
                "files": len(res["files"]),
            }
            print("BACKBONE_CHECKPOINT_READY " + json.dumps(summary, sort_keys=True), flush=True)
            return 0
        else:
            res = verify_backbone_checkpoint(args.checkpoint)
            summary = {
                "ok": True,
                "schema": res["schema"],
                "checkpoint_dir": str(args.checkpoint.resolve()),
                "manifest_sha256": res["manifest_sha256"],
                "run_id": res["run_id"],
                "shape_id": res["shape_id"],
                "trunk_fragments": len(res["trunk"]),
                "experts": len(res["experts"]),
                "files": len(res["files"]),
            }
            print("BACKBONE_CHECKPOINT_VERIFIED " + json.dumps(summary, sort_keys=True), flush=True)
            return 0
    except (BackboneCheckpointError, Exception) as exc:
        print(f"BACKBONE_CHECKPOINT_ERROR: {exc}", file=sys.stderr, flush=True)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
