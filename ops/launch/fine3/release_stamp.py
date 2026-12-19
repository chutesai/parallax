"""Immutable stamped release packaging, verification, and cross-host version coherence.

Reuses the Lambda fleet's standing release discipline:
  - Never mutate a live checkout in-place.
  - Every release is packed into an immutable tarball with ``source_manifest.json``
    (per-file SHA-256 + aggregate ``source_sha256`` + ``git_sha``) and ``STAMP``.
  - Unpacking refuses symlinks, path traversal, or mutating an existing stamped dir.
  - Version coherence checks inspect BOTH on-disk ``STAMP`` and live running process
    stamps across every control host, failing closed on any split-version drift.
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import tarfile
from pathlib import Path
from typing import Any, Mapping, Sequence


DEFAULT_RELEASE_PATHS = (
    "mesh",
    "ops/launch/fine3",
    "ops/a1",
    "ops/fleet",
    "ops/qual",
    "ops/data",
    "ops/eval",
    "scripts",
)


class ReleaseStampError(RuntimeError):
    """Fail-closed release packaging, verification, or coherence error."""


def detect_git_sha(repo_root: Path | str) -> str:
    try:
        out = subprocess.check_output(
            ["git", "-C", str(repo_root), "rev-parse", "--short=12", "HEAD"],
            stderr=subprocess.DEVNULL,
            timeout=5.0,
        )
        return out.decode("ascii").strip()
    except Exception:
        return "nogit"


def _collect_files(repo_root: Path, include_paths: Sequence[str]) -> list[tuple[str, Path]]:
    files: list[tuple[str, Path]] = []
    for rel_base in include_paths:
        base = (repo_root / rel_base).resolve()
        if not base.exists():
            continue
        if base.is_file():
            files.append((str(Path(rel_base).as_posix()), base))
            continue
        for p in sorted(base.rglob("*")):
            if not p.is_file() or p.is_symlink():
                continue
            rel = p.relative_to(repo_root.resolve()).as_posix()
            if "__pycache__" in p.parts or rel.endswith(".pyc") or rel.endswith(".pyo"):
                continue
            files.append((rel, p))
    files.sort(key=lambda item: item[0])
    return files


def build_stamped_release(
    repo_root: Path | str,
    out_dir: Path | str,
    *,
    include_paths: Sequence[str] = DEFAULT_RELEASE_PATHS,
    git_sha: str | None = None,
    git_ref: str | None = None,
    label: str = "",
) -> dict[str, Any]:
    """Build a deterministic stamped release tarball with ``source_manifest.json`` and ``STAMP``.

    When ``git_ref`` is provided, exports that exact git commit via ``git archive``
    into a temporary staging tree and builds the release from that commit with its
    pinned 12-char SHA (enabling genuine two-commit rolling upgrades).
    """
    import tempfile

    src_repo = Path(repo_root).resolve()
    out = Path(out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    tmp_ctx = None
    if git_ref:
        eff_sha = subprocess.check_output(
            ["git", "-C", str(src_repo), "rev-parse", "--short=12", str(git_ref)],
            stderr=subprocess.DEVNULL,
            timeout=10.0,
        ).decode("ascii").strip()
        tmp_ctx = tempfile.TemporaryDirectory(prefix="fine3_rel_ref_")
        root = Path(tmp_ctx.name).resolve()
        existing_paths = [
            p for p in include_paths
            if subprocess.run(
                ["git", "-C", str(src_repo), "cat-file", "-e", f"{git_ref}:{p}"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            ).returncode == 0
        ]
        if not existing_paths:
            tmp_ctx.cleanup()
            raise ReleaseStampError(f"no include_paths present in git_ref={git_ref!r}")
        arch = subprocess.Popen(
            ["git", "-C", str(src_repo), "archive", "--format=tar", str(git_ref), *existing_paths],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        assert arch.stdout is not None
        with tarfile.open(fileobj=arch.stdout, mode="r|") as tf:
            tf.extractall(path=str(root), filter="data")
        _, err_b = arch.communicate(timeout=60.0)
        if arch.returncode != 0:
            tmp_ctx.cleanup()
            raise ReleaseStampError(f"git archive {git_ref} failed: {err_b.decode('utf-8', 'replace')}")
    else:
        root = src_repo
        eff_sha = (git_sha or detect_git_sha(root)).strip()

    try:
        collected = _collect_files(root, include_paths)
        if not collected:
            raise ReleaseStampError(f"no source files found under {root} for {include_paths}")

        file_hashes: dict[str, str] = {}
        agg = hashlib.sha256()
        for rel, fp in collected:
            digest = hashlib.sha256(fp.read_bytes()).hexdigest()
            file_hashes[rel] = digest
            agg.update(f"{rel}\0{digest}\n".encode("utf-8"))
        source_sha256 = agg.hexdigest()
        suffix = f"-{label.strip()}" if label.strip() else ""
        stamp = f"{eff_sha}-{source_sha256[:12]}{suffix}"

        manifest = {
            "schema": "fine3-release-manifest:1",
            "stamp": stamp,
            "git_sha": eff_sha,
            "source_sha256": source_sha256,
            "file_count": len(file_hashes),
            "files": file_hashes,
        }
        manifest_bytes = (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode("utf-8")
        stamp_bytes = (stamp + "\n").encode("utf-8")

        tar_path = out / f"mesh_release_{stamp}.tar.gz"
        import io

        with tarfile.open(str(tar_path), "w:gz") as tf:
            for rel, fp in collected:
                info = tf.gettarinfo(str(fp), arcname=rel)
                info.uid = 0
                info.gid = 0
                info.uname = "root"
                info.gname = "root"
                info.mtime = 0
                with fp.open("rb") as fh:
                    tf.addfile(info, fh)
            for meta_name, meta_bytes in (("source_manifest.json", manifest_bytes), ("STAMP", stamp_bytes)):
                ti = tarfile.TarInfo(name=meta_name)
                ti.size = len(meta_bytes)
                ti.mode = 0o644
                ti.mtime = 0
                tf.addfile(ti, io.BytesIO(meta_bytes))

        tar_sha256 = hashlib.sha256(tar_path.read_bytes()).hexdigest()
        return {
            "stamp": stamp,
            "git_sha": eff_sha,
            "source_sha256": source_sha256,
            "tar_path": str(tar_path),
            "tar_sha256": tar_sha256,
            "file_count": len(file_hashes),
        }
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()


def verify_stamped_tree(tree_dir: Path | str, *, expected_stamp: str | None = None) -> dict[str, Any]:
    """Verify every file SHA-256 and ``STAMP`` inside an unpacked stamped release directory."""
    tree = Path(tree_dir).resolve()
    stamp_path = tree / "STAMP"
    manifest_path = tree / "source_manifest.json"
    if not stamp_path.is_file() or not manifest_path.is_file():
        raise ReleaseStampError(f"stamped tree missing STAMP or source_manifest.json: {tree}")
    on_disk_stamp = stamp_path.read_text(encoding="utf-8").strip()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("stamp") != on_disk_stamp:
        raise ReleaseStampError(
            f"STAMP {on_disk_stamp!r} != source_manifest.json stamp {manifest.get('stamp')!r}"
        )
    if expected_stamp and on_disk_stamp != expected_stamp:
        raise ReleaseStampError(
            f"STAMP mismatch at {tree}: got {on_disk_stamp!r}, expected {expected_stamp!r}"
        )
    files = manifest.get("files") or {}
    for rel, expected_sha in files.items():
        fp = (tree / rel).resolve()
        if not fp.is_relative_to(tree) or fp.is_symlink() or not fp.is_file():
            raise ReleaseStampError(f"missing or unsafe release file {rel} in {tree}")
        actual = hashlib.sha256(fp.read_bytes()).hexdigest()
        if actual != str(expected_sha):
            raise ReleaseStampError(f"SHA-256 mismatch for {rel} in {tree}: {actual} != {expected_sha}")
    return {
        "tree_dir": str(tree),
        "stamp": on_disk_stamp,
        "git_sha": str(manifest.get("git_sha") or ""),
        "source_sha256": str(manifest.get("source_sha256") or ""),
        "file_count": len(files),
    }


def unpack_and_verify_release(
    tar_path: Path | str,
    releases_root: Path | str,
    *,
    expected_stamp: str | None = None,
) -> Path:
    """Unpack a stamped tarball into ``<releases_root>/mesh_release_<stamp>`` and verify all hashes."""
    tpath = Path(tar_path).resolve()
    rroot = Path(releases_root).resolve()
    rroot.mkdir(parents=True, exist_ok=True)

    with tarfile.open(str(tpath), "r:gz") as tf:
        members = tf.getmembers()
        for m in members:
            if m.issym() or m.islnk() or m.name.startswith("/") or ".." in Path(m.name).parts:
                raise ReleaseStampError(f"unsafe tar entry refused: {m.name!r}")
        stamp_member = tf.extractfile("STAMP")
        if stamp_member is None:
            raise ReleaseStampError(f"tarball missing STAMP: {tpath}")
        stamp = stamp_member.read().decode("utf-8").strip()
        if expected_stamp and stamp != expected_stamp:
            raise ReleaseStampError(f"tarball STAMP {stamp!r} != expected {expected_stamp!r}")
        dest = (rroot / f"mesh_release_{stamp}").resolve()
        if dest.exists():
            # Immutable tree: verify existing contents instead of mutating
            verify_stamped_tree(dest, expected_stamp=stamp)
            return dest
        tmp_dest = rroot / f".unpack_{stamp}_{os.getpid()}"
        tmp_dest.mkdir(parents=True, exist_ok=True)
        try:
            tf.extractall(path=str(tmp_dest), filter="data")
            verify_stamped_tree(tmp_dest, expected_stamp=stamp)
            tmp_dest.rename(dest)
        except BaseException:
            import shutil
            shutil.rmtree(tmp_dest, ignore_errors=True)
            raise
    return dest


def check_version_coherence(
    host_reports: Sequence[Mapping[str, Any]],
    *,
    expected_stamp: str | None = None,
    require_alive: bool = False,
) -> dict[str, Any]:
    """Fail-closed coherence gate across all control hosts (both on-disk and live running stamps)."""
    if not host_reports:
        raise ReleaseStampError("empty host_reports for version coherence check")
    stamps_seen: set[str] = set()
    mismatches: list[str] = []
    for rep in host_reports:
        host = str(rep.get("host") or "<unknown>")
        disk_s = str(rep.get("on_disk_stamp") or "").strip()
        run_s = str(rep.get("running_stamp") or "").strip()
        alive_n = int(rep.get("alive_procs", 0) or 0)
        if require_alive and alive_n <= 0:
            mismatches.append(f"{host}: zero alive processes (alive_procs={alive_n})")
            continue
        if not disk_s or not run_s:
            mismatches.append(f"{host}: missing stamp (disk={disk_s!r}, running={run_s!r}, alive={alive_n})")
            continue
        stamps_seen.add(disk_s)
        stamps_seen.add(run_s)
        if disk_s != run_s:
            mismatches.append(f"{host}: disk stamp {disk_s!r} != running stamp {run_s!r}")
        if expected_stamp and (disk_s != expected_stamp or run_s != expected_stamp):
            mismatches.append(
                f"{host}: stamp (disk={disk_s!r}, running={run_s!r}) != expected {expected_stamp!r}"
            )
    if len(stamps_seen) > 1 and not mismatches:
        mismatches.append(f"split stamps across hosts: {sorted(stamps_seen)}")
    if mismatches:
        raise ReleaseStampError("VERSION_COHERENCE_FAILED: " + "; ".join(mismatches))
    coherent_stamp = expected_stamp or next(iter(stamps_seen))
    return {
        "coherent": True,
        "stamp": coherent_stamp,
        "hosts_checked": len(host_reports),
    }
