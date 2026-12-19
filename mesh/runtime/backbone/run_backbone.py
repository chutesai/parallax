"""Entry point for a Mesh backbone node (CPU-only, publicly reachable).

    python -m mesh.runtime.backbone.run_backbone \
        --region relay_d --port 9500 \
        --self 192.0.2.4:9500 \
        --peer 192.0.2.3:9500=relay_c

Every backbone must be given the SAME set of endpoints (its own plus every
peer), because the round-committer choice is a stable hash over that sorted
set. A backbone started with a different view would compute a different
committer and two backbones could commit the same round differently -- so the
set is validated and logged at startup rather than trusted.
"""

from __future__ import annotations

import argparse
import logging
import os
import signal
import sys
import threading

# Parked gRPC workers need a large Python pool, but each must not spawn a
# machine-sized OpenMP/BLAS team when EVL lazily imports Torch. Apply before
# importing any service module/native library; this process is CPU-only.
_native_threads = int(os.environ.get("MESH_BACKBONE_NATIVE_THREADS", "1"))
if _native_threads < 1:
    raise ValueError("MESH_BACKBONE_NATIVE_THREADS must be positive")
for _native_env in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_native_env] = str(_native_threads)

# Prevent PyTorch's bundled mimalloc (libc10.so) from retaining per-thread and
# abandoned 28+ MiB EVL tensor segments across 100+ gRPC worker threads.
os.environ.setdefault("MIMALLOC_PURGE_DELAY", "0")
os.environ.setdefault("MIMALLOC_PURGE_DECOMMITS", "1")

from mesh.runtime.backbone.server import BackboneConfig, serve

logging.basicConfig(
    level=os.environ.get("MESH_BACKBONE_LOG", "INFO"),
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger("backbone")


def main() -> int:
    parser = argparse.ArgumentParser(description="Mesh backbone node")
    parser.add_argument("--region", required=True)
    parser.add_argument("--port", type=int, default=9500)
    parser.add_argument(
        "--self", dest="self_endpoint", required=True,
        help="publicly reachable host:port for THIS backbone",
    )
    parser.add_argument(
        "--peer", action="append", default=[],
        help="peer as host:port=region (repeatable)",
    )
    parser.add_argument("--round-deadline-s", type=float, default=None)
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--dyn-enable", action="store_true", default=os.environ.get("MESH_DYN_ENABLE", "0") == "1")
    parser.add_argument("--dyn-max-concurrency", type=int, default=None)
    parser.add_argument(
        "--run-object",
        default=None,
        help="Optional path to a sealed run-object CBOR/JSON file (selects EVL profile without relay env vars)",
    )
    parser.add_argument(
        "--production",
        action="store_true",
        help="Enforce full production launch policy on the verified RunObject",
    )
    parser.add_argument(
        "--allow-legacy-unmarked-run-object",
        action="store_true",
        help="Operator-only switch to start from an older unmarked RunObject carrying proof-only keys (logged loudly on every start; refused with --production)",
    )
    args = parser.parse_args()
    if args.production and args.allow_legacy_unmarked_run_object:
        raise SystemExit(
            "REFUSED_CONFLICTING_FLAGS: run_backbone: --allow-legacy-unmarked-run-object "
            "cannot be combined with --production"
        )
    dyn_max_concurrency = 16
    if args.dyn_enable:
        dyn_max_concurrency = (args.dyn_max_concurrency if args.dyn_max_concurrency is not None
                               else int(os.environ.get("MESH_DYN_MAX_CONCURRENCY", "16")))

    if args.dyn_enable and os.environ.get("MESH_DYN_RUN_DIR"):
        # Verify signature against pinned root/control key and apply POLICY_TABLE at relay start.
        from pathlib import Path as _Path
        from mesh.control import production_policy as _PP, scale_profile as _sp

        _run_dir = _Path(os.environ["MESH_DYN_RUN_DIR"]).resolve()
        _ro_path = _run_dir / "run-object.cbor"
        _root_pub: bytes | None = None
        _cg_ver = _PP.peek_cluster_genesis_version(_run_dir)
        _is_v3_or_prod = bool(args.production) or (_cg_ver is not None and (_cg_ver >= 3 or _cg_ver < 0))
        _env_root_hex = os.environ.get("MESH_ROOT_PUBKEY_HEX", "").strip()
        if _env_root_hex:
            _root_pub = bytes.fromhex(_env_root_hex)
        elif (
            not _is_v3_or_prod
            and not os.environ.get("MESH_ROOT_PUBKEY_PATH", "").strip()
            and not os.environ.get("MESH_ROOT_PUBKEY_FILE", "").strip()
            and not os.environ.get("MESH_TRUST_ROOT_SHA256", "").strip()
            and not os.environ.get("PARALLAX_TRUST_ROOT_SHA256", "").strip()
            and not os.environ.get("MESH_CONTROL_SERVICE_PUBKEY_HEX", "").strip()
            and not os.environ.get("MESH_TRUNK_CONTROL_PUBKEY_PATH", "").strip()
            and not (_run_dir.parent / "keys" / "control_service.pub").is_file()
            and (_run_dir / "root.pub").is_file()
            and (_run_dir / "control-service-cert.cbor").is_file()
        ):
            _root_pub = (_run_dir / "root.pub").read_bytes()
        _sp_ro = _PP.verify_and_enforce_run_object_file(
            _ro_path,
            root_pubkey=_root_pub,
            env=os.environ,
            require_production=bool(args.production),
            allow_legacy_unmarked=bool(args.allow_legacy_unmarked_run_object),
            where="run_backbone:dyn_run_dir",
            as_system_exit=True,
        )
        _sp.enforce_process_env(_sp_ro, "relay", os.environ)
        if _sp.sealed_relay_sizes(_sp_ro) is not None:
            args.workers, dyn_max_concurrency = _sp.sealed_relay_sizes(_sp_ro)

    region_endpoints = {args.region: args.self_endpoint}
    peers = []
    for entry in args.peer:
        if "=" not in entry:
            parser.error(f"--peer must be host:port=region, got {entry!r}")
        endpoint, region = entry.rsplit("=", 1)
        peers.append(endpoint)
        region_endpoints[region] = endpoint

    config = BackboneConfig(
        region=args.region,
        self_endpoint=args.self_endpoint,
        peers=tuple(peers),
        port=args.port,
        region_endpoints=region_endpoints,
        dyn_enable=args.dyn_enable,
    )
    config.allow_legacy_unmarked = bool(args.allow_legacy_unmarked_run_object)
    if args.round_deadline_s is not None:
        config.round_deadline_s = args.round_deadline_s
    if args.workers is not None:
        config.workers = args.workers
    # Dataclass field defaults are frozen at import. Re-apply the clock
    # env here so a start script's exports always win, and log them so a
    # missing export cannot silently run S=480 / grace=180 (ae18 relay_m).
    def _env_float(name: str, current: float) -> float:
        raw = os.environ.get(name)
        if raw is None or str(raw).strip() == "":
            return current
        return float(raw)

    config.csrda_deadline_s = _env_float(
        "MESH_BACKBONE_CSRDA_DEADLINE_S", config.csrda_deadline_s
    )
    config.csrda_commit_deadline_s = _env_float(
        "MESH_BACKBONE_CSRDA_COMMIT_DEADLINE_S",
        config.csrda_commit_deadline_s,
    )
    dtype = os.environ.get("MESH_BACKBONE_CSRDA_RESULT_DTYPE")
    if dtype:
        config.csrda_result_dtype = dtype.strip()

    # epsilon r27/r28 (2026-09-20): the relay's throughput ceiling under a
    # Deliver burst is the STORE-LOCK HANDOFF rate, not work -- hundreds of
    # grpc workers park on store._lock and CPython hands a contended lock to
    # the next waiter about once per GIL switch interval (5 ms default, ~200
    # acquisitions/s: the ~209 items/s plateau measured on relay_d). A shorter
    # switch interval raises the handoff rate; env-gated, off by default.
    switch_s = float(os.environ.get("MESH_BACKBONE_SWITCH_INTERVAL_S", "0") or 0)
    if switch_s > 0:
        sys.setswitchinterval(switch_s)
        logging.getLogger("mesh.runtime.backbone.run_backbone").warning(
            "GIL switch interval set to %.4f s (MESH_BACKBONE_SWITCH_INTERVAL_S)", switch_s)
    loaded_ro = None
    if args.run_object:
        from mesh.control import production_policy as _PP

        loaded_ro = _PP.verify_and_enforce_run_object_file(
            args.run_object,
            env=os.environ,
            require_production=bool(args.production),
            allow_legacy_unmarked=bool(args.allow_legacy_unmarked_run_object),
            where="run_backbone:--run-object",
            as_system_exit=True,
        )
    serve_kwargs: dict[str, object] = {
        "dyn_enable": args.dyn_enable,
        "dyn_max_concurrency": dyn_max_concurrency,
    }
    if args.dyn_enable and loaded_ro is not None:
        serve_kwargs["dyn_run_object"] = loaded_ro
    if args.allow_legacy_unmarked_run_object:
        serve_kwargs["allow_legacy_unmarked"] = True
    server, servicer = serve(config, **serve_kwargs)
    if loaded_ro is not None and not args.dyn_enable:
        servicer._sealed_evl_run_object = loaded_ro
    logger.info(
        "backbone set (sorted, must match on every node): %s", servicer.backbones
    )
    logger.info("region map: %s", region_endpoints)
    logger.info(
        "csrda_clocks S=%.0f commit=%.0f grace=%s short=%s extend=%s "
        "dtype=%s store=%s",
        config.csrda_deadline_s,
        config.csrda_commit_deadline_s
        or (
            config.csrda_deadline_s
            + min(90.0, config.csrda_deadline_s)
        ),
        os.environ.get("MESH_BACKBONE_LIVE_COMMIT_GRACE_S", "180"),
        os.environ.get("MESH_BACKBONE_LIVE_COMMIT_SHORT_S", "20"),
        os.environ.get("MESH_BACKBONE_LIVE_COMMIT_EXTEND_S", "0"),
        config.csrda_result_dtype,
        config.store_path or "none",
    )

    stop = threading.Event()
    stop_signum = [None]

    def _shutdown(signum, _frame):
        # Never call logging inside a Python signal handler (causes reentrant
        # BufferedWriter errors if a second signal arrives mid-drain).
        if stop_signum[0] is None:
            stop_signum[0] = signum
        stop.set()

    signal.signal(signal.SIGTERM, _shutdown)
    signal.signal(signal.SIGINT, _shutdown)
    runtime = getattr(getattr(servicer, 'dyn_dispatcher', None), 'context', None)
    runtime = getattr(runtime, 'relay_runtime', None)
    while not stop.wait(.25):
        if runtime is not None and runtime._stop.is_set():
            logger.error("dynamic relay stopped; draining command")
            break
    if stop_signum[0] is not None:
        logger.info("signal %s: draining", stop_signum[0])
    from mesh.runtime.backbone.dyn_relay.lifecycle import shutdown_server
    shutdown_server(server, servicer)
    logger.info("backbone stopped")
    if runtime is not None and runtime.sidecar_error is None and getattr(runtime, "authority_lost_exit", None):
        return int(runtime.authority_lost_exit)   # sealed relay_tier_policy.authority_loss_exit_s
    return 2 if runtime is not None and runtime.sidecar_error is not None else 0


if __name__ == "__main__":
    sys.exit(main())
