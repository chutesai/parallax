"""Plan T06 shared-SNAT, AutoNAT, multi-source, and shard-copy qualification.

    python -m ops.qual.dyn_netqual.run --all --plan-only \\
        --topology <test-only.json> --out <fresh>

Exit 0 writes a plan whose verdict is INCOMPLETE. It is not a T06 PASS.
Execute without a sealed Linux host exits nonzero and changes no namespace.
"""

from __future__ import annotations

import argparse
import platform
import sys
import time
from pathlib import Path

from ops.qual.dyn_netqual.bundle import BUNDLE_SCRIPT
from ops.qual.dyn_netqual.errors import PlanRejection
from ops.qual.dyn_netqual.jsonio import forbid_pass, write_json
from ops.qual.dyn_netqual.plan import build_manifest, result_document
from ops.qual.dyn_netqual.platform import observe
from ops.qual.dyn_netqual.provenance import REPO
from ops.qual.dyn_netqual.topology import load_topology


def parser() -> argparse.ArgumentParser:
    argp = argparse.ArgumentParser(
        prog="python -m ops.qual.dyn_netqual.run",
        description=__doc__,
    )
    argp.add_argument("--all", action="store_true", required=True, help="plan every T06 leg")
    argp.add_argument("--plan-only", action="store_true", help="write the plan and do not execute")
    argp.add_argument("--topology", type=Path, required=True)
    argp.add_argument("--out", type=Path, required=True)
    argp.add_argument("--host-seal", type=Path)
    argp.add_argument("--artifact-seal", type=Path)
    argp.add_argument("--evidence", type=Path)
    argp.add_argument("--run-object", type=Path, required=True)
    argp.add_argument("--relay-set", type=Path, required=True)
    argp.add_argument("--trust-pub", type=Path, required=True)
    argp.add_argument("--run-genesis-id", required=True)
    argp.add_argument("--run-id", required=True)
    argp.add_argument("--lineage-id", required=True)
    return argp


def _load_authority(args):
    from ops.qual.relay_authority import ProjectionRefusal, authority_from_closure

    try:
        trust = args.trust_pub.read_bytes()
        run_env = args.run_object.read_bytes()
        relay_env = args.relay_set.read_bytes()
    except OSError as exc:
        raise PlanRejection("absent", "relay closure unreadable") from exc
    binding = {
        "run_genesis_id": args.run_genesis_id,
        "run_id": args.run_id,
        "lineage_id": args.lineage_id,
    }
    try:
        authority = authority_from_closure(
            run_env, relay_env, trust=trust, run_binding=binding,
        )
    except ProjectionRefusal as exc:
        raise PlanRejection("refused", f"relay authority {exc.code}") from exc
    return authority, binding


def prepare(path: Path) -> None:
    if path.exists():
        raise PlanRejection("malformed", f"output exists: {path}")
    path.mkdir(parents=True)


def _write(out: Path, manifest: dict, result: dict, argv) -> None:
    forbid_pass(manifest)
    forbid_pass(result)
    write_json(out / "manifest.json", manifest)
    write_json(out / "result.json", result)
    write_json(out / "requests.json", manifest["requests"])
    write_json(out / "commands.json", manifest["commands"])
    write_json(out / "copy_spec.json", manifest["copy"])
    write_json(out / "handoff.json", manifest["handoff"])
    bundle = out / "bundle"
    bundle.mkdir()
    script = bundle / "run-linux.sh"
    script.write_text(BUNDLE_SCRIPT, encoding="utf-8")
    script.chmod(0o755)
    write_json(bundle / "namespace-commands.json", manifest["namespace_plan"])
    write_json(out / "invocation.json", {
        "argv": list(argv),
        "out": out.name,
        "time_unix_ns": time.time_ns(),
        "platform": platform.platform(),
        "python": sys.version,
    })


def main(argv=None) -> int:
    args = parser().parse_args(argv)
    try:
        authority, binding = _load_authority(args)
        document = load_topology(args.topology, authority, run_binding=binding)
        mode = "plan-only" if args.plan_only else "execute"
        observed = observe()
        manifest = build_manifest(
            document,
            mode=mode,
            repo=REPO,
            authority=authority,
            run_binding=binding,
            host_seal=args.host_seal,
            artifact_seal=args.artifact_seal,
            evidence_path=args.evidence,
            observed=observed,
        )
        from ops.qual.dyn_netqual.handoff import owner_handoff
        manifest['handoff'] = owner_handoff(document,
            topology_sha256=manifest['handoff']['job']['topology_sha256'],
            topology_path=args.topology.resolve())
        if manifest["mode"] == "execute":
            from ops.qual.dyn_netqual.execute import execute_locally, linux_subprocess_runner

            outcome = execute_locally(
                document,
                observed=observed,
                blockers=list(manifest["blockers"]),
                runner=linux_subprocess_runner(document),
                grant=not manifest["blockers"] and observed.get("system") == "Linux",
                authority=authority,
                run_binding=binding,
            )
            manifest["spawned"] = outcome["spawned"]
            manifest["namespaces_changed"] = outcome["namespaces_changed"]
            if outcome["spawned"]:
                manifest["stopping_cause"] = outcome["stopping_cause"]
                manifest["phase_applies_namespaces"] = False
        result = result_document(manifest)
        forbid_pass(manifest)
        forbid_pass(result)
        prepare(args.out)
    except PlanRejection as exc:
        print(f"{exc.code}: {exc}", file=sys.stderr)
        return 1 if exc.code == "stale" else 2
    except RuntimeError as exc:
        print(f"pass-guard: {exc}", file=sys.stderr)
        return 1
    try:
        _write(args.out, manifest, result, list(argv) if argv is not None else sys.argv[1:])
    except Exception:
        # A partial directory is not evidence. Leave removal to the caller only
        # when this process created it and the write failed closed.
        raise
    print(
        f"{manifest['mode']} {manifest['verdict']} t06_pass=false audit=OPEN",
        flush=True,
    )
    if manifest["mode"] == "plan-only" and manifest["stopping_cause"] == "plan-only":
        return 0
    return 2


if __name__ == "__main__":
    sys.exit(main())
