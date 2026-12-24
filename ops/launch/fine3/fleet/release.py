"""The release the deployment kit puts on every host: the exact source tree as one stamped tar (the builder
of ops/launch/fine3/release_stamp.py), the sidecar and the control store binary per architecture, and one
``release.json`` that names every digest.

    <out_dir>/mesh_release_<stamp>.tar.gz
    <out_dir>/bin/<arch>/pxp2p, <out_dir>/bin/<arch>/etcd
    <out_dir>/release.json   {stamp, tar, tar_sha256, git_sha, source_sha256, binaries: {arch: {name: {sha256, size}}}}

The kit does not compile: the sidecar is built by the operator from the SAME checkout, once per architecture
(``cd pxp2p && cargo build --release --locked``, RUN_PRODUCTION_SHAPE.md section 3), and handed in by path.
On the host the tar's digest is checked before it is unpacked, the unpacked tree is verified file by file
against its manifest, and each binary by its digest (bootstrap.py).
"""
from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path
from typing import Sequence

ARCHES = ("x86_64", "aarch64")
BINARY_NAMES = ("pxp2p", "etcd", "wire_math")
# beside the default paths of the stamped release: what `uv sync --frozen` needs on the host
EXTRA_RELEASE_PATHS = ("pyproject.toml", "uv.lock")


def sha256_file(path: Path | str) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_release(repo: Path, out_dir: Path, *, binaries: dict[str, dict[str, Path]],
                  include_paths: Sequence[str] | None = None, label: str = "") -> dict:
    """Build the release directory and return the content of its ``release.json``."""
    import sys

    repo = Path(repo).resolve()
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))
    from ops.launch.fine3 import release_stamp as RS

    out = Path(out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    paths = tuple(include_paths) if include_paths is not None else tuple(RS.DEFAULT_RELEASE_PATHS) + EXTRA_RELEASE_PATHS
    built = RS.build_stamped_release(repo, out, include_paths=paths, label=label)
    tar = Path(built["tar_path"])
    bins: dict[str, dict[str, dict]] = {}
    for arch, named in sorted((binaries or {}).items()):
        if arch not in ARCHES:
            raise ValueError(f"unknown architecture {arch!r} (known: {ARCHES})")
        for name, src in sorted(named.items()):
            if name not in BINARY_NAMES:
                raise ValueError(f"unknown binary {name!r} (known: {BINARY_NAMES})")
            src = Path(src)
            if not src.is_file():
                raise FileNotFoundError(f"{arch} {name}: {src} does not exist")
            dst = out / "bin" / arch / name
            dst.parent.mkdir(parents=True, exist_ok=True)
            if src.resolve() != dst.resolve():
                shutil.copyfile(src, dst)
            dst.chmod(0o755)
            bins.setdefault(arch, {})[name] = {"sha256": sha256_file(dst), "size": dst.stat().st_size}
    release = {
        "schema": "fine3-fleet-release:1", "stamp": built["stamp"], "tar": tar.name,
        "tar_sha256": sha256_file(tar), "tar_size": tar.stat().st_size, "git_sha": built["git_sha"],
        "source_sha256": built["source_sha256"], "file_count": built["file_count"], "binaries": bins,
    }
    (out / "release.json").write_text(json.dumps(release, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    return release


def load_release(release_dir: Path | str) -> dict:
    """``release.json`` of a release directory, with the tar and every binary checked against it."""
    d = Path(release_dir)
    release = json.loads((d / "release.json").read_text(encoding="utf-8"))
    got = sha256_file(d / release["tar"])
    if got != release["tar_sha256"]:
        raise ValueError(f"REFUSED_RELEASE_DIGEST: {release['tar']} is {got}, release.json says {release['tar_sha256']}")
    for arch, named in release.get("binaries", {}).items():
        for name, meta in named.items():
            got = sha256_file(d / "bin" / arch / name)
            if got != meta["sha256"]:
                raise ValueError(f"REFUSED_RELEASE_DIGEST: bin/{arch}/{name} is {got}, release.json says {meta['sha256']}")
    return release
