"""python -m mesh.node_supervisor — one bootstrap multiaddr, token via env or file."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from mesh.node_supervisor.seams import token_in_args
from mesh.node_supervisor.status_codes import ConfigError, SupervisorExit
from mesh.node_supervisor.supervisor import Dependencies, SupervisorConfig, run_supervisor


def _rejected_argv(argv: list[str]) -> int | None:
    outer = argv[:argv.index('--rank-cmd')] if '--rank-cmd' in argv else argv
    for arg in outer:
        if arg == "--token" or arg.startswith("--token="):
            print("join token must not be passed on argv", file=sys.stderr)
            return int(SupervisorExit.CONFIG)
        if arg in {"--relay", "--corpus"} or arg.startswith("--relay=") or arg.startswith("--corpus="):
            print("no configured hosts: only one bootstrap multiaddr", file=sys.stderr)
            return int(SupervisorExit.CONFIG)
    token = os.environ.get("PARALLAX_JOIN_TOKEN", "")
    if token and token_in_args(token, argv):
        print("join token must not be passed on argv", file=sys.stderr)
        return int(SupervisorExit.CONFIG)
    return None


def _env_int(name: str, default: str) -> int:
    """Integer from the environment, or `default` when the variable is unset.

    [DECISION] Called only after argparse has accepted argv, so `--help` still
    exits 0. A present non-integer is ConfigError even when the matching flag
    was passed: the contract does not say an explicit flag clears a malformed
    environment value, and ValueError here would skip SupervisorExit.CONFIG.
    """
    raw = os.environ[name] if name in os.environ else default
    try:
        return int(raw)
    except (TypeError, ValueError) as exc:
        raise ConfigError(f"{name} must be an integer") from exc


def _cli_status(exc: SystemExit) -> int:
    """Map argparse's status onto supervisor exits.

    Usage errors use status 2, which is also DynStatus.VERSION_TOO_OLD.
    Any nonzero argparse status is CONFIG. Status 0 is help.
    """
    if exc.code in (None, 0):
        return 0
    return int(SupervisorExit.CONFIG)


def parse_args(argv: list[str]) -> SupervisorConfig:
    parser = argparse.ArgumentParser(prog="mesh.node_supervisor")
    parser.add_argument("bootstrap_pos", nargs="?", default=None)
    parser.add_argument("--bootstrap", default=None)
    parser.add_argument("--bootstrap-fallback", action="append", default=[])
    parser.add_argument("--volume", default=os.environ.get("PARALLAX_VOLUME", "/var/lib/parallax"))
    # None means "flag omitted"; the environment default is applied after a
    # successful parse so a bad default cannot raise during parser construction.
    parser.add_argument("--ranks", type=int, default=None)
    parser.add_argument("--status-port", type=int, default=None)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--probe-sim-gpu", action="store_true",
                        help="explicitly allow v1 sim NVIDIA inventory probing")
    parser.add_argument("--policy-version", type=int, default=None)
    parser.add_argument("--capacity-class", default=os.environ.get("PARALLAX_CAPACITY_CLASS"))
    parser.add_argument("--backend", default=os.environ.get("PARALLAX_BACKEND"))
    # A request only. The class itself is /opt/parallax/IMAGE_CLASS.
    parser.add_argument("--image-class", default=None)
    parser.add_argument(
        "--package-digest",
        default=os.environ.get("PARALLAX_PACKAGE_DIGEST", ""),
    )
    parser.add_argument("--pxp2p", default=os.environ.get("PARALLAX_PXP2P", "/opt/parallax/bin/pxp2p"))
    parser.add_argument(
        "--trust-root-sha256",
        default=os.environ.get("PARALLAX_TRUST_ROOT_SHA256", ""),
        help="Pinned 64-hex SHA-256 fingerprint of root.pub from the join bundle",
    )
    parser.add_argument("--token-file", default=None)
    parser.add_argument("--capacity", action="append", default=[])
    parser.add_argument("--stagger", type=float, default=5.0)
    parser.add_argument("--grace", type=float, default=5.0)
    parser.add_argument("--jit-cache-tag", default=os.environ.get("MESH_JIT_CACHE_TAG", "parallax"))
    # Everything after this marker belongs to the child, including --help,
    # --steps and values that look like supervisor options. No shell parser.
    parser.add_argument("--rank-cmd", nargs=argparse.REMAINDER, default=[])
    args = parser.parse_args(argv)
    if '--rank-cmd' in argv and (not args.rank_cmd or not args.rank_cmd[0]
                               or args.rank_cmd[0].startswith('-')):
        raise ConfigError("rank command requires an executable")
    # Read even when the flag is set so a malformed variable cannot be ignored.
    rank_env = _env_int("PARALLAX_RANKS", "1")
    version_env = _env_int("PARALLAX_POLICY_VERSION", "1")
    port_env = _env_int("PARALLAX_STATUS_PORT", "8787")
    rank_count = rank_env if args.ranks is None else args.ranks
    status_port = port_env if args.status_port is None else args.status_port
    bootstrap = args.bootstrap or args.bootstrap_pos
    if args.bootstrap and args.bootstrap_pos and args.bootstrap != args.bootstrap_pos:
        raise ConfigError("two bootstrap values were provided")
    if not bootstrap:
        raise ConfigError("bootstrap multiaddr is required")
    capacity: dict[str, str] = {}
    for item in args.capacity:
        if "=" not in item:
            raise ConfigError("capacity hints are key=value")
        key, value = item.split("=", 1)
        capacity[key] = value
    cpu = bool(args.cpu or os.environ.get("PARALLAX_CPU") == "1")
    flag = args.image_class
    env_class = os.environ.get("PARALLAX_IMAGE_CLASS")
    if flag is not None and env_class is not None and flag != env_class:
        raise ConfigError("PARALLAX_IMAGE_CLASS and --image-class disagree")
    requested = flag if flag is not None else env_class
    if getattr(args, "trust_root_sha256", ""):
        os.environ["PARALLAX_TRUST_ROOT_SHA256"] = str(args.trust_root_sha256).strip().lower()
    raw_fallbacks: list[str] = []
    env_fb = os.environ.get("PARALLAX_BOOTSTRAP_FALLBACKS", "")
    if env_fb:
        raw_fallbacks.extend(x.strip() for x in env_fb.split(",") if x.strip())
    for item in args.bootstrap_fallback:
        raw_fallbacks.extend(x.strip() for x in str(item).split(",") if x.strip())
    return SupervisorConfig(
        bootstrap=bootstrap,
        bootstrap_fallbacks=tuple(dict.fromkeys(raw_fallbacks)),
        volume=Path(args.volume),
        rank_count=rank_count,
        policy_version=version_env if args.policy_version is None else args.policy_version,
        capacity_class=args.capacity_class,
        backend=args.backend,
        stagger_s=args.stagger,
        sigkill_grace_s=args.grace,
        status_port=status_port,
        package_digest=args.package_digest,
        requested_image_class=requested,
        cpu=cpu,
        probe_sim_gpu=args.probe_sim_gpu,
        rank_argv=tuple(args.rank_cmd),
        token_file=Path(args.token_file) if args.token_file else None,
        capacity=capacity,
        pxp2p_bin=Path(args.pxp2p),
        jit_cache_tag=args.jit_cache_tag,
    )


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    rejected = _rejected_argv(args)
    if rejected is not None:
        return rejected
    try:
        config = parse_args(args)
    except SystemExit as exc:
        return _cli_status(exc)
    except ConfigError as exc:
        print(str(exc), file=sys.stderr)
        return int(SupervisorExit.CONFIG)
    try:
        from mesh.node_supervisor.ranks import load_image_root_pub
        load_image_root_pub()
        return run_supervisor(config, dependencies=Dependencies.production(local_clock_only=config.cpu))
    except ConfigError as exc:
        print(str(exc), file=sys.stderr)
        return int(SupervisorExit.CONFIG)


if __name__ == "__main__":
    sys.exit(main())
