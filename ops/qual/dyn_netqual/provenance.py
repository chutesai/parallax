"""Source, package, and run-object hashes. Absent inputs stay unbound."""

import hashlib
import subprocess
from pathlib import Path

from ops.qual.dyn_netqual.errors import PlanRejection

REPO = Path(__file__).resolve().parents[3]

INTERFACE_FILES = (
    "docs/ops/dynamic_fleet/TARGET_FREEZE_2026-11-12.md",
    "mesh/control/relay_sessions.py",
    "mesh/control/services/placement.py",
    "mesh/discovery/bootstrap.py",
    "mesh/node_supervisor/__main__.py",
    "mesh/node_supervisor/ranks.py",
    "mesh/runtime/backbone/dyn_handlers/placement.py",
    "mesh/runtime/backbone/dyn_handlers/ratelimit.py",
    "mesh/runtime/backbone/dyn_relay/attachment.py",
    "mesh/runtime/backbone/dyn_relay/head_sources.py",
    "mesh/runtime/backbone/dyn_relay/projection.py",
    "mesh/runtime/backbone/dyn_relay/runtime.py",
    "mesh/runtime/backbone/dyn_relay/sidecar.py",
    "mesh/runtime/backbone/run_backbone.py",
    "ops/qual/dyn_drills/at03.py",
    "ops/qual/dyn_drills/at29.py",
    "ops/qual/dyn_drills/at30.py",
    "pxp2p/src/parallax_bootstrap.rs",
    "pxp2p/src/parallax_node.rs",
    "pxp2p/src/parallax_trust.rs",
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
        capture_output=True, text=True, check=False,
    )
    if proc.returncode != 0:
        raise PlanRejection("absent", "git HEAD unavailable")
    return proc.stdout.strip()


def _runner_files(repo: Path) -> tuple[str, ...]:
    root = repo / "ops" / "qual" / "dyn_netqual"
    return tuple(
        str(path.relative_to(repo))
        for path in sorted(root.rglob("*"))
        if path.is_file() and path.suffix in {".py", ".json", ".sh"}
    )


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


def unbound(label: str) -> dict:
    return {"status": "ABSENT", "sha256": None, "label": label, "needs_seal": True}
