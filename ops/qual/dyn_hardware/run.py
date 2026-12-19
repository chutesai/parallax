"""Plan hardware studies. Execute stays closed until adapters and seals bind.

    python -m ops.qual.dyn_hardware.run --study all --shape fine3_f7168_k10 \\
        --classes spark-gb10-128,m5max-128 --plan-only --out <fresh>

Exit 0 is a written plan whose hardware verdict is INCOMPLETE. It is not a
hardware PASS. Exit 1 is FAIL, including a stale source or package pin.
Exit 2 is a malformed, unsupported, or blocked request.
"""

import argparse
from pathlib import Path
import platform
import sys
import time

from ops.qual.dyn_hardware.catalog import parse_studies
from ops.qual.dyn_hardware.engine import Job, build_manifest
from ops.qual.dyn_hardware.errors import PlanRejection
from ops.qual.dyn_hardware.jsonio import no_hardware_pass, write_json
from ops.qual.dyn_hardware.provenance import REPO
from ops.qual.dyn_hardware.shape import (
    PRODUCTION_CLASSES,
    parse_classes,
    parse_nodes,
    parse_roles,
    require_accelerators,
    require_rank,
    require_shape,
)


def _pairs(items, label: str) -> tuple:
    found = {}
    for item in items:
        if not isinstance(item, str) or item.count("=") != 1:
            raise PlanRejection("malformed", f"{label} must be class=value")
        name, value = item.split("=", 1)
        if name not in PRODUCTION_CLASSES:
            raise PlanRejection("malformed", f"unknown class in {label}")
        if name in found or not value or value != value.strip():
            raise PlanRejection("malformed", f"bad {label} for {name}")
        found[name] = value
    return tuple(sorted(found.items()))


def _tokens(text: str | None, label: str) -> tuple:
    if text is None:
        return ()
    if not isinstance(text, str) or not text or text != text.strip():
        raise PlanRejection("malformed", f"{label} must be a comma-separated list")
    parts = text.split(",")
    if any(part.strip() == "" or part != part.strip() for part in parts):
        raise PlanRejection("malformed", f"empty {label} token")
    return tuple(parts)


def _whole(text: str, label: str) -> int:
    if not isinstance(text, str) or not text.isdigit() or str(int(text)) != text:
        raise PlanRejection("malformed", f"{label} must be a canonical integer")
    return int(text)


def job_from_args(args, repo=REPO) -> Job:
    require_shape(args.shape)
    classes = parse_classes(args.classes)
    studies = parse_studies(args.study)
    rank = _whole(args.ranks, "ranks")
    accelerators = _whole(args.accelerators, "accelerators")
    require_rank(rank)
    require_accelerators(accelerators)
    for study in studies:
        if study == "all":
            raise PlanRejection("unsupported", "unresolved study")
    return Job(
        mode="execute" if args.execute else "plan-only",
        shape=args.shape,
        classes=classes,
        study_ids=studies,
        nodes=parse_nodes(args.nodes),
        rank=rank,
        accelerators=accelerators,
        owner_trust=args.owner_trust,
        operators=_tokens(args.operators, "operators"),
        asns=_tokens(args.asns, "asns"),
        roles=parse_roles(args.roles),
        bounds_path=args.bounds,
        run_object=args.run_object,
        packages=_pairs(args.package, "package"),
        expect_source=args.expect_source,
        expect_package=_pairs(args.expect_package, "expect-package"),
        repo=str(repo),
        trusted_root=args.trusted_root,
        accepted_crl_cid=args.accepted_crl_cid,
        head_time_unix_ms=None if args.head_time_unix_ms is None else _whole(args.head_time_unix_ms, "head-time-unix-ms"),
        crl_seq_floor=None if args.crl_seq_floor is None else _whole(args.crl_seq_floor, "crl-seq-floor"),
        now_ms=None if args.now_ms is None else _whole(args.now_ms, "now-ms"),
    )


def parser() -> argparse.ArgumentParser:
    argp = argparse.ArgumentParser(prog="ops.qual.dyn_hardware.run", description=__doc__)
    argp.add_argument("--study", required=True)
    argp.add_argument("--shape", required=True)
    argp.add_argument("--classes", required=True)
    argp.add_argument("--out", type=Path, required=True)
    mode = argp.add_mutually_exclusive_group(required=True)
    mode.add_argument("--plan-only", action="store_true")
    mode.add_argument("--execute", action="store_true")
    argp.add_argument("--nodes", default=None)
    argp.add_argument("--ranks", default="1")
    argp.add_argument("--accelerators", default="1")
    argp.add_argument("--owner-trust", default=None)
    argp.add_argument("--operators", default=None)
    argp.add_argument("--asns", default=None)
    argp.add_argument("--roles", default=None)
    argp.add_argument("--bounds", default=None)
    argp.add_argument("--run-object", default=None)
    argp.add_argument("--package", action="append", default=[])
    argp.add_argument("--expect-source", default=None)
    argp.add_argument("--expect-package", action="append", default=[])
    argp.add_argument("--trusted-root", default=None)
    argp.add_argument("--accepted-crl-cid", default=None)
    argp.add_argument("--head-time-unix-ms", default=None)
    argp.add_argument("--crl-seq-floor", default=None)
    argp.add_argument("--now-ms", default=None)
    return argp


def _result(manifest) -> dict:
    return {
        "schema": "dyn-hardware-result-v1",
        "mode": manifest["mode"],
        "verdict": manifest["verdict"],
        "hardware_pass": False,
        "stopping_cause": manifest["stopping_cause"],
        "probed_device": False,
        "audit_closure": "OPEN",
        "foundation": manifest["foundation"],
        "studies": {
            study["id"]: {
                "verdict": study["verdict"],
                "hardware_pass": False,
                "evidence_label": study["evidence_label"],
                "spawned": study["spawned"],
            }
            for study in manifest["studies"]
        },
    }


def exit_code(manifest) -> int:
    if manifest.get("hardware_pass") is True or manifest.get("verdict") == "PASS":
        return 1
    if manifest["verdict"] == "FAIL":
        return 1
    if manifest["mode"] == "plan-only" and manifest["stopping_cause"] == "plan-only":
        return 0
    return 2


def prepare(path: Path) -> None:
    if path.exists():
        raise PlanRejection("malformed", f"output exists: {path}")
    path.mkdir(parents=True)


def write_rejection(path: Path, exc: PlanRejection) -> None:
    document = {
        "schema": "dyn-hardware-result-v1",
        "verdict": "INCOMPLETE",
        "hardware_pass": False,
        "stopping_cause": exc.code,
        "message": str(exc),
        "probed_device": False,
        "audit_closure": "OPEN",
    }
    no_hardware_pass(document)
    write_json(path / "result.json", document)


def main(argv=None) -> int:
    args = parser().parse_args(argv)
    out = Path(args.out)
    created = False
    try:
        job = job_from_args(args)
        prepare(out)
        created = True
        manifest = build_manifest(job)
    except PlanRejection as exc:
        # Rejection evidence belongs only to a directory this invocation created.
        if created:
            write_rejection(out, exc)
        print(f"{exc.code}: {exc}", file=sys.stderr)
        return 1 if exc.code == "stale" else 2
    except RuntimeError as exc:
        print(f"pass-guard: {exc}", file=sys.stderr)
        return 1
    no_hardware_pass(manifest)
    result = _result(manifest)
    no_hardware_pass(result)
    write_json(out / "manifest.json", manifest)
    write_json(out / "result.json", result)
    write_json(out / "requests.json", manifest["requests"])
    write_json(out / "invocation.json", {
        "argv": list(argv) if argv is not None else sys.argv[1:],
        "out": str(out),
        "time_unix_ns": time.time_ns(),
        "platform": platform.platform(),
        "python": sys.version,
    })
    print(f"{manifest['mode']} {manifest['verdict']} hardware_pass=false", flush=True)
    return exit_code(manifest)


if __name__ == "__main__":
    sys.exit(main())
