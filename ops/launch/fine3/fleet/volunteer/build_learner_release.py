#!/usr/bin/env python3
"""Build the learner package of one (operating system, architecture) and put it where the release server
of a distribution host serves it (``<var>/serve/release``).

The package holds: the stamped source tree of this checkout (ops/launch/fine3/release_stamp.py; with the
lock file of the Python environment), the sidecar binary BUILT FOR THAT ARCHITECTURE from the same checkout
(the operator gives its path; RUN_PRODUCTION_SHAPE.md section 3 builds it), the installer, the control
script, the helper, and ``MANIFEST.json`` with the SHA-256 of every file.  It writes

    mesh-learner-<os>-<arch>.tar.gz      and      mesh-learner-<os>-<arch>.tar.gz.sha256

The second file's digest is what the volunteers' command carries (volunteer/joincmd.py).  Nothing is signed
here and the release server is not trusted: the command is the trust.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import shutil
import sys
import tarfile
import tempfile
from pathlib import Path

_HERE = Path(__file__).resolve().parent
_REPO = _HERE.parents[4]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

KIT_FILES = ("install.sh", "mesh-learner", "learner_tool.py")
EXTRA_TREE_FILES = ("pyproject.toml", "uv.lock")
ARCHES = {"linux": ("aarch64", "x86_64"), "macos": ("arm64",)}


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build(*, repo_root: Path, os_name: str, arch: str, pxp2p: Path, out_dir: Path,
          include_paths: tuple[str, ...] | None = None, label: str = "", git_sha: str | None = None) -> dict:
    from ops.launch.fine3 import release_stamp as RS

    if os_name not in ARCHES or arch not in ARCHES[os_name]:
        raise SystemExit(f"REFUSED: no learner package for {os_name}/{arch} (known: {ARCHES})")
    pxp2p = Path(pxp2p)
    if not pxp2p.is_file():
        raise SystemExit(f"REFUSED_MISSING_SIDECAR: {pxp2p} does not exist. Build the sidecar for {arch} from THIS "
                         f"checkout on a machine of that architecture (cd pxp2p && cargo build --release) and give its path")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    name = f"mesh-learner-{os_name}-{arch}.tar.gz"
    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        kw = {"include_paths": include_paths} if include_paths else {}
        rel = RS.build_stamped_release(repo_root, tdp / "rel", label=label, git_sha=git_sha, **kw)
        stage = tdp / "stage"
        (stage / "tree").mkdir(parents=True)
        with tarfile.open(rel["tar_path"], "r:gz") as tf:
            tf.extractall(stage / "tree")  # noqa: S202 - the tarball was written by the call above
        RS.verify_stamped_tree(stage / "tree", expected_stamp=rel["stamp"])
        for f in EXTRA_TREE_FILES:
            if (Path(repo_root) / f).is_file():
                shutil.copyfile(Path(repo_root) / f, stage / "tree" / f)
        (stage / "bin").mkdir()
        shutil.copyfile(pxp2p, stage / "bin" / "pxp2p")
        (stage / "bin" / "pxp2p").chmod(0o755)
        for f in KIT_FILES:
            shutil.copyfile(_HERE / f, stage / f)
            (stage / f).chmod(0o755)
        (stage / "RELEASE").write_text(f"{rel['stamp']} {os_name} {arch}\n", encoding="utf-8")
        files = {str(p.relative_to(stage)): _sha(p) for p in sorted(stage.rglob("*")) if p.is_file()}
        manifest = {"schema": "mesh-learner-package:1", "stamp": rel["stamp"], "git_sha": rel["git_sha"],
                    "os": os_name, "arch": arch, "sidecar_sha256": files["bin/pxp2p"], "files": files}
        (stage / "MANIFEST.json").write_text(json.dumps(manifest, indent=1, sort_keys=True) + "\n", encoding="utf-8")
        files["MANIFEST.json"] = _sha(stage / "MANIFEST.json")
        # the same list in the form `sha256sum -c` and `shasum -a 256 -c` read (the installer runs before any Python)
        (stage / "MANIFEST.sha256").write_text("".join(f"{h}  ./{r}\n" for r, h in sorted(files.items())), encoding="utf-8")
        out = out_dir / name
        raw = io.BytesIO()
        with tarfile.open(fileobj=raw, mode="w") as tf:
            for p in sorted(stage.rglob("*")):
                if not p.is_file():
                    continue
                ti = tf.gettarinfo(str(p), arcname=str(p.relative_to(stage)))
                ti.uid = ti.gid = 0
                ti.uname = ti.gname = ""
                ti.mtime = 0
                with p.open("rb") as fh:
                    tf.addfile(ti, fh)
        with out.open("wb") as fh, gzip.GzipFile(fileobj=fh, mode="wb", mtime=0) as gz:
            gz.write(raw.getvalue())
    digest = _sha(out)
    (out_dir / (name + ".sha256")).write_text(f"{digest}  {name}\n", encoding="utf-8")
    return {"package": str(out), "name": name, "sha256": digest, "stamp": rel["stamp"], "files": len(files) + 1,
            "bytes": out.stat().st_size, "sidecar_sha256": manifest["sidecar_sha256"]}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo-root", default=str(_REPO))
    ap.add_argument("--os", dest="os_name", required=True, choices=sorted(ARCHES))
    ap.add_argument("--arch", required=True, choices=("aarch64", "arm64", "x86_64"))
    ap.add_argument("--pxp2p", required=True, help="the sidecar binary built for --arch from this checkout")
    ap.add_argument("--out-dir", required=True, help="the directory the release server serves")
    ap.add_argument("--tree-path", action="append", default=[], help="tests: tree paths to pack instead of the release's own list")
    ap.add_argument("--label", default="")
    a = ap.parse_args(argv)
    res = build(repo_root=Path(a.repo_root), os_name=a.os_name, arch=a.arch, pxp2p=Path(a.pxp2p), out_dir=Path(a.out_dir),
                include_paths=tuple(a.tree_path) or None, label=a.label)
    print(f"LEARNER_PACKAGE_WRITTEN {res['package']} sha256={res['sha256']} stamp={res['stamp']} files={res['files']} "
          f"bytes={res['bytes']} sidecar_sha256={res['sidecar_sha256'][:16]}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
