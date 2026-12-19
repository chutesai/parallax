#!/usr/bin/env python3
"""Documented build & install command for `libmesh_native`.

Builds the Rust `mesh_native` crate in release mode (`--locked` by default),
atomically installs the shared library to the ONE fixed in-tree install path
`mesh/native/libmesh_native.{dylib,so}` (never a symlink), verifies its ABI
version and SHA-256 digest through `mesh.native.load_verified_lib`, and emits
a JSON provenance record.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from mesh.native._loader import (  # noqa: E402
    ABI_VERSION,
    current_platform_tag,
    installed_lib_path,
    load_verified_lib,
)


def main() -> int:
    ap = argparse.ArgumentParser(description="Build and install libmesh_native to mesh/native/")
    ap.add_argument(
        "--target-dir",
        default=os.environ.get("CARGO_TARGET_DIR", ""),
        help="Optional cargo target directory (defaults to mesh_native/target)",
    )
    ap.add_argument(
        "--no-locked",
        action="store_true",
        help="Allow cargo to update Cargo.lock (default: --locked)",
    )
    ap.add_argument(
        "--offline",
        action="store_true",
        help="Pass --offline to cargo",
    )
    ap.add_argument(
        "--manifest-out",
        default="",
        help="Optional path to write JSON provenance record",
    )
    args = ap.parse_args()

    crate_dir = REPO_ROOT / "mesh_native"
    cmd = ["cargo", "build", "--release"]
    if not args.no_locked:
        cmd.append("--locked")
    if args.offline:
        cmd.append("--offline")

    env = os.environ.copy()
    if args.target_dir:
        target_dir = Path(args.target_dir).resolve()
        env["CARGO_TARGET_DIR"] = str(target_dir)
    else:
        target_dir = crate_dir / "target"

    proc = subprocess.run(cmd, cwd=str(crate_dir), env=env, capture_output=True, text=True)
    if proc.returncode != 0:
        sys.stderr.write(proc.stdout)
        sys.stderr.write(proc.stderr)
        return proc.returncode

    dst = installed_lib_path()
    src = target_dir / "release" / dst.name
    if not src.is_file():
        sys.stderr.write(f"expected built library at {src}, not found\n")
        return 2

    # Atomic copy to fixed in-tree install path (never a symlink)
    dst.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".libmesh_native.", dir=str(dst.parent))
    os.close(fd)
    try:
        shutil.copy2(src, tmp_name)
        os.chmod(tmp_name, 0o755)
        os.replace(tmp_name, dst)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise

    raw = dst.read_bytes()
    sha = hashlib.sha256(raw).hexdigest()

    # Self-verify through the exact sealed-policy loader
    policy = {
        "v": 1,
        "enabled": True,
        "abi_version": ABI_VERSION,
        "library_sha256": sha,
    }
    _lib, verified_sha = load_verified_lib(policy)
    assert verified_sha == sha

    rustc_ver = subprocess.check_output(["rustc", "--version"], text=True).strip()
    try:
        git_rev = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=str(REPO_ROOT), text=True, stderr=subprocess.DEVNULL
        ).strip()
    except Exception:
        git_rev = os.environ.get("MESH_NATIVE_GIT_COMMIT", "archive")
    provenance = {
        "platform": current_platform_tag(),
        "install_path": str(dst.relative_to(REPO_ROOT)),
        "sha256": sha,
        "size_bytes": len(raw),
        "abi_version": ABI_VERSION,
        "rustc_version": rustc_ver,
        "git_commit": git_rev,
        "cargo_cmd": " ".join(cmd),
    }
    out_text = json.dumps(provenance, indent=2) + "\n"
    if args.manifest_out:
        Path(args.manifest_out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.manifest_out).write_text(out_text, encoding="utf-8")
    sys.stdout.write(out_text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
