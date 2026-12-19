#!/usr/bin/env python3
"""Independent trusted ownership validator daemon process (items 5 & 6).

Each validator runs in its OWN OS process holding ONLY its OWN Ed25519 private
seed (``--seed-file``). It continuously:
  1. Verifies unsigned epoch proposals in etcd (chain continuity, non-equivocation,
     admitted + live holders, matching planned handoff / failover EVL digests,
     and old-writer liveness failure + fence records) before signing with its own key.
  2. Automatically detects dead block owners from etcd session/lease state, plans
     deterministically (zero wall clock in signed bytes), signs block-writer fence
     and failover epoch shares, and publishes once >= threshold distinct validators
     have signed.
  3. Emits a frozen-block alarm if no eligible adopter has capacity.
"""
from __future__ import annotations

import argparse
import base64
import json
import logging
import os
import signal
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from mesh.control import schema as S
from mesh.control.client import EtcdControlStore
from mesh.control.ownership_validator import OwnershipValidatorNode
from mesh.wire import cbor, envelope

logger = logging.getLogger("ownership_validator")


def _load_run_object(path: str, *, root_pub_path: str | None = None, trust_root_sha256: str | None = None) -> dict:
    from mesh.control import production_policy as _PP

    p = Path(path).resolve()
    raw = p.read_bytes()
    cg_ver = _PP.peek_cluster_genesis_version(p.parent)
    is_envelope = False
    try:
        envelope.open_envelope(raw)
        is_envelope = True
    except Exception:
        is_envelope = False
    if is_envelope or (cg_ver is not None and (cg_ver >= 3 or cg_ver < 0)):
        return _PP.verify_and_enforce_run_object_file(
            p,
            root_pub_path=(root_pub_path or None),
            trust_root_sha256=(trust_root_sha256 or None),
            env=os.environ,
            where="ownership-validator",
            as_system_exit=True,
        )
    decoded = cbor.decode(raw)
    if isinstance(decoded, dict) and "run_id" in decoded:
        return decoded
    raise ValueError(f"unsupported run object file {path}")


def _load_seed(path: str) -> bytes:
    raw = Path(path).read_bytes()
    if len(raw) == 32:
        return raw
    txt = raw.decode("utf-8").strip()
    if len(txt) == 64:
        return bytes.fromhex(txt)
    return base64.b64decode(txt)


def _ensure_single_validator_key_dir(validator_dir: Path, seed_file: Path) -> None:
    """Fail closed if a validator host directory holds more than one validator seed key."""
    if validator_dir.is_dir():
        seeds = sorted(p for p in validator_dir.glob("*.seed") if p.is_file())
        if len(seeds) > 1:
            raise SystemExit(
                f"REFUSED_POLICY: validator host dir {validator_dir} contains {len(seeds)} seed files; "
                "each validator process MUST run on its own host directory holding a single validator key"
            )
    if not seed_file.is_file():
        raise SystemExit(f"REFUSED_AUTH: validator seed file not found: {seed_file}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Independent ownership validator signing & auto-adoption daemon")
    ap.add_argument("--validator-id", required=True, help="Validator ID sealed in RunObject validator_quorum")
    ap.add_argument("--validator-dir", default="", help="Dedicated host directory for THIS single validator (key + state)")
    ap.add_argument("--seed-file", default="", help="Path to THIS validator's 32-byte Ed25519 private seed (defaults to <validator-dir>/validator.seed)")
    ap.add_argument("--run-object", required=True, help="Path to signed run-object.cbor")
    ap.add_argument("--root-pub", default="", help="Path to pinned root.pub outside the work tree")
    ap.add_argument("--trust-root-sha256", default="", help="Pinned 64-hex SHA-256 fingerprint of root.pub")
    ap.add_argument("--etcd-endpoints", required=True, help="Comma-separated etcd HTTP endpoints")
    ap.add_argument("--relay-endpoints", default="", help="Comma-separated relay gRPC endpoints for EVL/bundle digest checks")
    ap.add_argument("--state-file", default="", help="Path to persist durable non-equivocation epoch & fence ledger (defaults to <validator-dir>/validator_state.json)")
    ap.add_argument("--poll-s", type=float, default=0.5, help="Validator poll interval in seconds")
    ap.add_argument("--lease-grace-ms", type=int, default=0, help="Grace window past session fresh_until / heartbeat timeout before failover")
    ap.add_argument("--heartbeat-timeout-ms", type=int, default=None, help="Override heartbeat silence timeout in ms (defaults to RunObject timing.T_hb_max)")
    ap.add_argument("--no-auto-adopt", action="store_true", help="Disable autonomous dead-owner adoption (verify proposals only)")
    ap.add_argument("--no-admit-requests", action="store_true", help="Disable collaborative single-key open-admission voting")
    ap.add_argument("--once", action="store_true", help="Run a single validator tick and exit")
    args = ap.parse_args(argv)

    vdir = Path(args.validator_dir).resolve() if args.validator_dir else None
    if vdir is not None:
        vdir.mkdir(parents=True, exist_ok=True)
    seed_path = Path(args.seed_file).resolve() if args.seed_file else (
        (vdir / f"{args.validator_id}.seed") if (vdir is not None and (vdir / f"{args.validator_id}.seed").is_file())
        else ((vdir / "validator.seed") if vdir is not None else None)
    )
    if seed_path is None:
        raise SystemExit("REFUSED_AUTH: --seed-file or --validator-dir with validator.seed is required")
    if vdir is not None:
        _ensure_single_validator_key_dir(vdir, seed_path)
    elif not seed_path.is_file():
        raise SystemExit(f"REFUSED_AUTH: validator seed file not found: {seed_path}")

    state_path = Path(args.state_file).resolve() if args.state_file else (
        (vdir / "validator_state.json") if vdir is not None else None
    )
    if state_path is None:
        raise SystemExit("REFUSED_POLICY: --state-file or --validator-dir is required for durable non-equivocation ledger")

    logging.basicConfig(
        level=logging.INFO,
        format=f"[validator:{args.validator_id} %(asctime)s] %(levelname)s %(message)s",
    )
    run_obj = _load_run_object(
        args.run_object,
        root_pub_path=getattr(args, "root_pub", ""),
        trust_root_sha256=getattr(args, "trust_root_sha256", ""),
    )
    seed = _load_seed(str(seed_path))
    etcd_eps = [e.strip() for e in args.etcd_endpoints.split(",") if e.strip()]
    relay_eps = [e.strip() for e in args.relay_endpoints.split(",") if e.strip()]
    from mesh.runtime.backbone import tls as _btls
    _btls.set_sealed_transport_security(run_obj)
    ssl_ctx = None
    if any(ep.startswith("https://") for ep in etcd_eps) or os.environ.get("MESH_ETCD_TLS_CA"):
        ssl_ctx = _btls.make_etcd_ssl_context(
            ca_path=os.environ.get("MESH_ETCD_TLS_CA"),
            cert_path=os.environ.get("MESH_ETCD_TLS_CERT"),
            key_path=os.environ.get("MESH_ETCD_TLS_KEY"),
        )
    store = EtcdControlStore(etcd_eps, timeout=5.0, ssl_context=ssl_ctx)
    node = OwnershipValidatorNode(
        validator_id=args.validator_id,
        seed=seed,
        store=store,
        run_object=run_obj,
        relay_endpoints=relay_eps,
        auto_adopt=(not args.no_auto_adopt),
        admit_requests=(not args.no_admit_requests),
        lease_grace_ms=int(args.lease_grace_ms),
        heartbeat_timeout_ms=args.heartbeat_timeout_ms,
        state_path=state_path,
    )

    stopping = False

    def _handle_sig(_signum, _frame):
        nonlocal stopping
        stopping = True

    signal.signal(signal.SIGTERM, _handle_sig)
    signal.signal(signal.SIGINT, _handle_sig)

    print(
        f"VALIDATOR_READY {json.dumps({'validator_id': node.validator_id, 'run_id': node.run_id, 'threshold': node.threshold, 'auto_adopt': node.auto_adopt}, sort_keys=True)}",
        flush=True,
    )

    while not stopping:
        try:
            res = node.tick()
            if res.get("signed_any") or res.get("published_epoch") is not None or res.get("auto_proposed"):
                print(f"VALIDATOR_TICK {json.dumps(res, sort_keys=True)}", flush=True)
        except Exception as exc:  # noqa: BLE001
            logger.warning("validator tick error: %s", exc)
        if args.once:
            break
        time.sleep(max(0.05, float(args.poll_s)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
