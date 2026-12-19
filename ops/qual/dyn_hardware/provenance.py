"""Source, package, and run-object hashes. Absent inputs stay unbound."""

import hashlib
import subprocess
from pathlib import Path

from ops.qual.dyn_hardware.errors import PlanRejection

REPO = Path(__file__).resolve().parents[3]

# Interface files the plan pins. Missing owners stay in the hash as ABSENT.
INTERFACE_FILES = (
    "docs/ops/dynamic_fleet/TARGET_FREEZE_2026-11-12.md",
    "mesh/participant/boot.py",
    "mesh/node_supervisor/upgrade.py",
    "mesh/node_supervisor/supervisor.py",
    "mesh/node_supervisor/self_check.py",
    "mesh/runtime/capability.py",
    "mesh/control/services/classes.py",
    "mesh/control/services/verifier.py",
    "mesh/control/services/rollout.py",
    "mesh/control/members.py",
    "ops/qual/dyn_drills/model.py",
    "ops/qual/dyn_drills/run.py",
    "ops/build/participant_build.sh",
    "docker/participant/Dockerfile",
    "mesh/participant/backends/spark.py",
    "mesh/participant/backends/mlx.py",
    "mesh/runtime/fleet_drain.py",
    "mesh/runtime/fleet_lr.py",
    "mesh/runtime/fleet_lt.py",
    "mesh/runtime/fleet_formats/__init__.py",
    "ops/fleet/artifacts/__init__.py",
    "ops/fleet/drain.py",
    "ops/build/participant_stage.py",
    "ops/build/participant_macos.py",
    "scripts/experiment_local_parallax_c_sweep.py",
    "mesh/runtime/fleet_handoff.py",
    "mesh/runtime/dyn_ownership/handoff.py",
    "mesh/runtime/dyn_ownership/state.py",
    "mesh/runtime/promotion_adoption.py",
    "mesh/runtime/fleet_formats/adapters.py",
    "mesh/runtime/fleet_formats/consumer.py",
    "mesh/runtime/fleet_formats/identity.py",
    "mesh/runtime/fleet_formats/tensors.py",
    "mesh/participant/backends/spark_native/package.py",
    "mesh/participant/backends/spark_native/build_native.py",
    "mesh/participant/backends/mlx_native/package.py",
    "ops/fleet/artifacts/v2.py",
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def git_head(repo: Path = REPO) -> str:
    proc = subprocess.run(
        ["git", "-C", str(repo), "rev-parse", "HEAD"],
        capture_output=True, text=True, check=True,
    )
    return proc.stdout.strip()


def _runner_files(repo: Path) -> tuple[str, ...]:
    root = repo / "ops" / "qual" / "dyn_hardware"
    found = []
    for path in sorted(root.rglob("*.py")):
        found.append(str(path.relative_to(repo)))
    return tuple(found)


def source_pin(repo: Path = REPO) -> dict:
    files = {}
    for relative in sorted(set(_runner_files(repo) + INTERFACE_FILES)):
        path = repo / relative
        files[relative] = sha256_file(path) if path.is_file() else "ABSENT"
    body = "".join(f"{name}\n{files[name]}\n" for name in sorted(files))
    return {
        "head": git_head(repo),
        "sha256": sha256_text(body),
        "files": files,
        "status": "PRESENT",
    }


def _digest_pin(expected: str | None, actual: str | None) -> str:
    if expected is None:
        return "UNPINNED"
    if len(expected) != 64 or any(ch not in "0123456789abcdef" for ch in expected):
        raise PlanRejection("malformed", "expected hash must be 64 lowercase hex characters")
    if actual is None:
        return "ABSENT"
    if actual != expected:
        return "STALE"
    return "FRESH"


def package_pin(classes: tuple[str, ...], packages: dict[str, str], expected: dict[str, str]) -> dict:
    rows = {}
    stale = False
    for name in classes:
        raw = packages.get(name)
        if raw is None:
            rows[name] = {"status": "UNBOUND", "sha256": None, "pin": "UNPINNED", "verified_manifest": False}
            continue
        path = Path(raw)
        if not path.is_file():
            rows[name] = {"status": "ABSENT", "sha256": None, "pin": "ABSENT", "verified_manifest": False}
            continue
        digest = sha256_file(path)
        pin = _digest_pin(expected.get(name), digest)
        if pin == "STALE":
            stale = True
        rows[name] = {
            "status": "PRESENT",
            "sha256": digest,
            "pin": pin,
            "verified_manifest": False,
        }
    return {"classes": rows, "stale": stale, "bound": False}


def run_object_pin(path: str | None) -> dict:
    if path is None:
        return {"status": "ABSENT", "sha256": None, "verified": False}
    file = Path(path)
    if not file.is_file():
        return {"status": "ABSENT", "sha256": None, "verified": False}
    return {"status": "PRESENT", "sha256": sha256_file(file), "verified": False}
