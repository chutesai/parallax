"""Deterministic m5max-128 participant staging. No launchd and no Metal.

The installed package digest is SHA-256 of the canonical CBOR manifest of the
completed payload. Source staging is a different digest of the same closure
before the baked image class is added. Secrets, the join token, trust
material, and the node key stay outside both digests and outside the rank
environment. Source staging pins the toolchain and keeps pxp2p as crate
source. A qualified build also stages thin arm64 CPython 3.14.0, its standard
library, supervisor/rank Python dependencies and extension-module closure, the pxp2p executable, the four native
modules, and the MLX libraries those modules load, and re-hashes the dependency
receipt from the toolchain prefix. Native load commands must be package-relative
or system paths. A synthetic Mach-O is readiness only. A supplied Mach-O must
be arm64. Physical Metal execution stays H04.

The supervisor and rank import closure is staged under src/ and bound with
PYTHONPATH. Hash-pinned MLX bytes are copied unchanged. This module does not
install a launch agent, write a system prefix, import MLX, or initialize a
device. H04 still has to qualify a physical install.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
import plistlib
import re
import shutil
import stat
import struct
import subprocess
import sys
from pathlib import Path

CLASS_ID = "m5max-128"
SHAPE = "fine3_f7168_k10"
BACKEND = "mlx-metal"
ARCH = "arm64"
POLICY_VERSION = 2
RANK_COUNT = 1
_CLOCK_SOURCES = frozenset({"chrony", "ntpq", "sntp"})
_RESEARCH_MARKERS = ("/" + "Users/", "auto" + "research", "mesh-" + "df/", "mesh-" + "df2",
                       "mac_" + "lane/")
# CPython's own getpath vocabulary. A virtualenv is refused by path, not by these names.
_VENV_MARKERS = ("site-" + "packages", "pyvenv" + ".cfg")
_MARKERS = _RESEARCH_MARKERS + _VENV_MARKERS
_SECRET_MARKERS = (b"BEGIN " + b"PRIVATE KEY", b"BEGIN OPENSSH " + b"PRIVATE KEY", b"BEGIN RSA " + b"PRIVATE KEY")
_SYSTEM_PREFIXES = (
    "/opt",
    "/Library",
    "/System",
    "/usr",
    "/private/tmp",
    "/tmp",
    "/var/lib",
    "/private/var/lib",
)
_SOURCE_CACHE: dict[str, dict] = {}
_RUNTIME_PATHS: dict[str, tuple[str, ...]] = {}
_BACKEND_SOURCE_SHA256: bytes | None = None
_MLX_STAGED = "src/mesh/participant/backends/mlx_native/"
_PROVENANCE_JSON = ("DEPENDENCIES.json", "PROVENANCE.json", "ATTACH_PROVENANCE.json")
_PERSISTED_TREES = ("state/optimizer", "state/checkpoint", "dyn")
_RUNTIME_ENTRYPOINTS = (
    "mesh.node_supervisor",
    "mesh.node_supervisor.__main__",
    "mesh.participant.boot",
    "mesh.participant.production_recipe",
    "mesh.participant.backends.mlx",
    "mesh.runtime.backbone.run_backbone",
    "ops.build.participant_macos",
    "ops.fleet.artifacts.v2",
    "scripts.experiment_local_parallax_c_sweep",
)
# DynDispatcher discovers these siblings through pkgutil rather than imports.
# Seed every handler and then follow its ordinary transitive import closure.
_RUNTIME_DISCOVERY_PACKAGES = ("mesh.runtime.backbone.dyn_handlers",)
# The other production class. Its graph is not this package, and one file
# carries a research-tree marker that must not be staged.
_EXCLUDED_RUNTIME = (
    "mesh.participant.backends.spark_native",
    "mesh.backends.spark_gb10",
)
_REQUIRED_RUNTIME = (
    "src/mesh/__init__.py",
    "src/mesh/node_supervisor/__main__.py",
    "src/mesh/node_supervisor/supervisor.py",
    "src/mesh/participant/boot.py",
    "src/mesh/participant/production_recipe.py",
    "src/mesh/participant/backends/mlx.py",
    "src/mesh/participant/backends/spark.py",
    "src/mesh/runtime/fleet_provider.py",
    "src/mesh/runtime/backbone/run_backbone.py",
    "src/mesh/runtime/backbone/dyn_relay/runtime.py",
    "src/mesh/identity/keys.py",
    "src/ops/build/participant_macos.py",
    "src/ops/fleet/artifacts/v2.py",
    "src/ops/fleet/artifacts/layout.py",
    "src/scripts/experiment_local_parallax_c_sweep.py",
)
# nanobind is not kept in this repository. It is compiled into the four native
# modules, so a package that carries them also carries the nanobind licence,
# copied from the pinned package installed in the build interpreter's prefix.
_NANOBIND_LICENSE = "licenses/nanobind/LICENSE"
_IDENTITY = ("node.key", "node.seq", "launch_generation", "join.seq")
_SNTP_OFFSET = re.compile(
    r"(?<![\w.])(?P<offset>[+-](?:\d+\.\d+|\d+))(?![\w.])\s\+/-\s(?P<error>\d+\.\d+)(?![\w.])"
)
_CPU_ARM64 = 0x0100000C
_CPU_X86_64 = 0x01000007


class PackageError(Exception):
    """The package, clock, key, or state input cannot be used."""


def hardware_argv(class_id=CLASS_ID, shape=SHAPE, rank=1, role="learner"):
    """Exact MLX module argv. No device probe, path, token, or key."""
    if (
        class_id != CLASS_ID
        or shape != SHAPE
        or type(rank) is not int
        or rank != RANK_COUNT
        or role != "learner"
    ):
        raise PackageError("MLX package requires m5max-128/fine3_f7168_k10/one learner rank")
    return [
        sys.executable,
        "-m",
        "mesh.participant.backends.mlx",
        "--class-id",
        class_id,
        "--shape",
        shape,
        "--rank",
        "1",
    ]


def install_argv(image_class="prod"):
    """Installer argv. Private prefix, volume, trust, and bootstrap are required later."""
    _image_class(image_class)
    return [
        sys.executable,
        "-m",
        "ops.build.participant_macos",
        "fresh-install",
        "--image-class",
        image_class,
    ]


def stage_manifest(
    class_id=CLASS_ID,
    *,
    dest=None,
    image_class="prod",
    architecture=ARCH,
    repo=None,
    pxp2p_bin=None,
    python_bin=None,
    native_build=None,
    toolchain_prefix=None,
):
    """Return the installed digest and install argv. Optionally write ``dest``.

    ``sha256`` is 64 lowercase hex characters, the SHA-256 of the installed
    manifest. It is not the source-staging digest and not a Spark digest.
    """
    if type(class_id) is not str or class_id != CLASS_ID:
        raise PackageError("macOS package class must be m5max-128")
    image_class = _image_class(image_class)
    if architecture != ARCH:
        raise PackageError("wrong architecture")
    _require_policy()
    built = _build(repo, image_class, pxp2p_bin, python_bin, native_build, toolchain_prefix)
    if dest is not None:
        _stage_built(_private_path(Path(dest), label="prefix"), built)
    return _public_manifest(built)


def artifact_package_digest(class_id=CLASS_ID, *, image_class="prod", repo=None, prefix=None,
                            pxp2p_bin=None, python_bin=None, native_build=None,
                            toolchain_prefix=None) -> bytes:
    """32 raw bytes for packages[].digest. This is the installed package identity."""
    if prefix is not None:
        document = verify_prefix(prefix)
        if class_id != CLASS_ID or document["image_class"] != image_class:
            raise PackageError("installed package class differs")
        return hashlib.sha256(_read_nofollow(Path(prefix) / "package-manifest.cbor")).digest()
    text = stage_manifest(class_id, image_class=image_class, repo=repo,
                          pxp2p_bin=pxp2p_bin, python_bin=python_bin, native_build=native_build,
                          toolchain_prefix=toolchain_prefix)["sha256"]
    return bytes.fromhex(text)


def accept_package_digest(claimed, *, spark_digest=None, image_class="prod", repo=None) -> bytes:
    """Accept only this package's installed digest. A Spark copy is refused."""
    claimed_b = _digest_bytes(claimed, label="package digest")
    if spark_digest is not None and claimed_b == _digest_bytes(spark_digest, label="Spark digest"):
        raise PackageError("digest copied from the Spark package")
    manifest = stage_manifest(image_class=image_class, repo=repo)
    banned = {
        bytes.fromhex(manifest["source_staging_sha256"]),
        bytes.fromhex(manifest["backend_source_sha256"]),
        hashlib.sha256(_frozen_config_bytes()).digest(),
    }
    if claimed_b in banned:
        raise PackageError("config or source digest relabeled as artifact")
    actual = bytes.fromhex(manifest["sha256"])
    if claimed_b != actual:
        raise PackageError("package digest does not match the staged macOS package")
    return actual


def measure_clock(reader=None):
    """Native ClockStatus. An absent offset stays absent and is never zero."""
    from mesh.node_supervisor.self_check import ClockStatus, system_clock_status

    status = system_clock_status() if reader is None else reader()
    if not isinstance(status, ClockStatus):
        return ClockStatus(None, False, "unavailable", "invalid offset measurement")
    offset = status.offset_ms
    if offset is not None:
        if type(offset) is bool or type(offset) not in (int, float):
            return ClockStatus(None, False, status.source or "unavailable", "invalid offset measurement")
        offset = float(offset)
        if offset != offset or offset in (float("inf"), float("-inf")):
            return ClockStatus(None, False, status.source or "unavailable", "invalid offset measurement")
    uncertainty = getattr(status, "uncertainty_ms", None)
    if uncertainty is not None:
        if type(uncertainty) not in (int, float):
            return ClockStatus(offset, False, status.source or "unavailable", "invalid offset measurement")
        uncertainty = float(uncertainty)
        if uncertainty != uncertainty or uncertainty in (float("inf"), float("-inf")) or uncertainty <= 0:
            return ClockStatus(offset, False, status.source or "unavailable", "invalid offset measurement", uncertainty)
    if offset is None or status.synchronized is not True or status.error:
        return ClockStatus(
            offset,
            False,
            status.source or "unavailable",
            status.error or "no measured native clock source",
            uncertainty,
        )
    return ClockStatus(offset, True, status.source, None, uncertainty)


def parse_sntp_measurement(text: str):
    """One sntp offset line, in milliseconds. Boolean NTP state is not a measurement."""
    from mesh.node_supervisor.self_check import ClockStatus

    if type(text) is not str or not text.strip() or "\x00" in text:
        return ClockStatus(None, False, "sntp", "invalid offset measurement")
    lowered = text.lower()
    if "no server" in lowered or "unable" in lowered or "failed" in lowered:
        return ClockStatus(None, False, "sntp", "invalid offset measurement")
    found = list(_SNTP_OFFSET.finditer(text))
    if len(found) != 1:
        return ClockStatus(None, False, "sntp", "invalid offset measurement")
    try:
        offset_ms = float(found[0].group("offset")) * 1000.0
        uncertainty_ms = float(found[0].group("error")) * 1000.0
    except ValueError:
        return ClockStatus(None, False, "sntp", "invalid offset measurement")
    if (offset_ms != offset_ms or uncertainty_ms != uncertainty_ms
            or offset_ms in (float("inf"), float("-inf"))
            or uncertainty_ms in (float("inf"), float("-inf"))
            or uncertainty_ms <= 0):
        return ClockStatus(None, False, "sntp", "invalid offset measurement")
    return ClockStatus(offset_ms, True, "sntp", None, uncertainty_ms)


def launch_argv(*, bootstrap, volume, trust_dir, prefix, package_digest, image_class="prod", python=None):
    """Supervisor argv for one rank. The token and the node key are not arguments.

    The interpreter is the staged ``bin/python3`` when the package has one.
    ``launch_environment`` carries ``PYTHONPATH`` and ``PARALLAX_TRUST_DIR``.
    Executing this argv without that environment uses the host import path and
    ``/opt/parallax/trust``.
    """
    image_class = _image_class(image_class)
    _require_policy()
    _reject_bootstrap(bootstrap)
    digest = _digest_bytes(package_digest, label="package digest")
    prefix = _private_path(Path(prefix), label="prefix")
    volume = _private_path(Path(volume), label="volume")
    trust = _private_path(Path(trust_dir), label="trust")
    _disjoint(prefix, volume, "volume must stay outside the package prefix")
    _disjoint(prefix, trust, "trust material must stay outside the package prefix")
    interpreter = _bound_interpreter(prefix, python)
    rank = hardware_argv()
    rank[0] = interpreter
    argv = [
        interpreter,
        "-m",
        "mesh.node_supervisor",
        bootstrap,
        "--policy-version",
        "2",
        "--capacity-class",
        CLASS_ID,
        "--backend",
        BACKEND,
        "--ranks",
        "1",
        "--volume",
        str(volume),
        "--image-class",
        image_class,
        "--package-digest",
        "sha256:" + digest.hex(),
        "--pxp2p",
        str(prefix / "bin" / "pxp2p"),
        "--rank-cmd",
        *rank,
    ]
    _refuse_secret_argv(argv)
    return argv


def launch_environment(*, bootstrap, volume, trust_dir, prefix, package_digest, image_class="prod", python=None,
                        bind_pythonhome=None):
    """Environment that must be applied together with ``launch_argv``.

    ``PYTHONPATH`` is the staged ``src`` tree. ``PARALLAX_TRUST_DIR`` is the
    installed trust directory, never ``/opt/parallax/trust``. When the package
    contains ``lib/python3.14/os.py``, ``PYTHONHOME`` is the installed prefix.
    """
    image_class = _image_class(image_class)
    prefix_p = _private_path(Path(prefix), label="prefix")
    volume_p = _private_path(Path(volume), label="volume")
    trust = _private_path(Path(trust_dir), label="trust")
    digest = _digest_bytes(package_digest, label="package digest")
    _reject_bootstrap(bootstrap)
    interpreter = _bound_interpreter(prefix_p, python)
    src = str(prefix_p / "src")
    if bind_pythonhome is None:
        landmark = prefix_p / "lib" / "python3.14" / "os.py"
        bind_pythonhome = landmark.is_file() and not landmark.is_symlink()
    env = {
        "PYTHONPATH": src,
        "PYTHONNOUSERSITE": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        "PARALLAX_PYTHON": interpreter,
        "PARALLAX_RUNTIME_BINDING": str(prefix_p / "runtime-binding.json"),
        "PARALLAX_PACKAGE_DIGEST": "sha256:" + digest.hex(),
        "PARALLAX_TRUST_DIR": str(trust),
        "PARALLAX_VOLUME": str(volume_p),
        "PARALLAX_CAPACITY_CLASS": CLASS_ID,
        "PARALLAX_BACKEND": BACKEND,
        "PARALLAX_POLICY_VERSION": "2",
        "PARALLAX_RANKS": "1",
        "PARALLAX_IMAGE_CLASS": image_class,
        "CUDA_VISIBLE_DEVICES": "",
    }
    if bind_pythonhome:
        env["PYTHONHOME"] = str(prefix_p)
    return env


def rank_launch_env(volume, *, token: bytes = b"", secret: bytes = b""):
    """Rank environment for mlx-metal. Drops the token, key forms, and handoff FD."""
    from mesh.node_supervisor.ranks import rank_environment
    from mesh.node_supervisor.seams import secret_byte_forms, token_in_args

    env = rank_environment(
        {},
        rank=0,
        rank_count=1,
        volume=Path(volume),
        cpu=False,
        gpu_ids=(),
        jit_cache_tag="macpkg",
        extra={},
        token=token,
        secret_blobs=(secret,) if secret else (),
        backend=BACKEND,
    )
    if "PARALLAX_DYN_HANDOFF_FD" in env or "PARALLAX_JOIN_TOKEN" in env:
        raise PackageError("rank environment carries a secret or a handoff fd")
    if token and token_in_args(token, list(env.values())):
        raise PackageError("rank environment contains the join token")
    if secret and any(form in value for form in secret_byte_forms(secret) for value in env.values()):
        raise PackageError("rank environment contains the node key")
    return env


def write_plist(path, *, bootstrap, volume, trust_dir, prefix, package_digest, image_class="prod", python=None,
                bind_pythonhome=None):
    """Write a user-scoped agent plist. RunAtLoad and KeepAlive stay false."""
    path = Path(path)
    _refuse_system(path, label="plist")
    argv = launch_argv(
        bootstrap=bootstrap,
        volume=volume,
        trust_dir=trust_dir,
        prefix=prefix,
        package_digest=package_digest,
        image_class=image_class,
        python=python,
    )
    env = launch_environment(
        bootstrap=bootstrap,
        volume=volume,
        trust_dir=trust_dir,
        prefix=prefix,
        package_digest=package_digest,
        image_class=image_class,
        python=python,
        bind_pythonhome=bind_pythonhome,
    )
    volume_s = env["PARALLAX_VOLUME"]
    label = "com.parallax.participant.m5max-128." + hashlib.sha256(volume_s.encode()).hexdigest()[:12]
    payload = {
        "Label": label,
        "RunAtLoad": False,
        "KeepAlive": False,
        "AbandonProcessGroup": False,
        "ProgramArguments": argv,
        "WorkingDirectory": env["PYTHONPATH"],
        "StandardOutPath": str(Path(volume_s) / "logs" / "participant.out.log"),
        "StandardErrorPath": str(Path(volume_s) / "logs" / "participant.err.log"),
        "EnvironmentVariables": env,
    }
    blob = plistlib.dumps(payload, fmt=plistlib.FMT_XML, sort_keys=True)
    if b"PARALLAX_JOIN_TOKEN" in blob or b"BEGIN " + b"PRIVATE KEY" in blob:
        raise PackageError("plist contains a secret")
    _write_bytes(path, blob, 0o644)
    return path


def lint_plist(path):
    """Syntax-check a plist. This does not bootstrap or enable launchd."""
    completed = subprocess.run(
        ["/usr/bin/plutil", "-lint", str(path)],
        check=False,
        capture_output=True,
        text=True,
    )
    if completed.returncode != 0:
        raise PackageError("plist syntax is invalid")
    return completed.stdout.strip()


def require_private_key(path: Path) -> None:
    """node.key must be a regular 0600 file owned by this user. World-readable is refused."""
    info, _ = _open_nofollow(Path(path), label="node key")
    mode = stat.S_IMODE(info.st_mode)
    if not stat.S_ISREG(info.st_mode):
        raise PackageError("node key is not a regular file")
    if mode & 0o004:
        raise PackageError("world-readable node key")
    if mode != 0o600 or info.st_uid != os.getuid():
        raise PackageError("node key mode is not 0600")


def require_trust(trust_dir: Path) -> None:
    """root.pub and crl.cbor are regular, read-only, and not symlinks."""
    root = Path(trust_dir)
    info = root.lstat()
    if stat.S_ISLNK(info.st_mode) or not stat.S_ISDIR(info.st_mode):
        raise PackageError("trust directory is not a real directory")
    mode = stat.S_IMODE(info.st_mode)
    if mode & 0o022:
        raise PackageError("trust material is writable by group or other")
    if mode != 0o555:
        raise PackageError("trust directory mode is not 0555")
    for name, exact in (("root.pub", 32), ("crl.cbor", None)):
        target = root / name
        st, blob = _open_nofollow(target, label=name)
        if stat.S_IMODE(st.st_mode) != 0o444:
            raise PackageError("trust material is not read-only")
        if any(marker in blob for marker in _SECRET_MARKERS):
            raise PackageError("trust material contains a private key")
        if exact is not None and len(blob) != exact:
            raise PackageError("trust root must be 32 bytes")
        if exact is None and not blob:
            raise PackageError("trust CRL is missing")


def fresh_install(
    *,
    prefix,
    volume,
    trust_dir,
    bootstrap,
    root_pub: bytes,
    crl: bytes,
    image_class="prod",
    clock=None,
    repo=None,
    pxp2p_bin=None,
    python_bin=None,
    enable_launchd=False,
    native_build=None,
    toolchain_prefix=None,
    ed25519_lib=None,
    wire_math_lib=None,
):
    """Stage the package and a private volume. Does not enable launchd."""
    if enable_launchd:
        raise PackageError("a slot-granted MLX smoke does not authorize launchd installation or system configuration")
    image_class = _image_class(image_class)
    prefix_p = _private_path(Path(prefix), label="prefix")
    volume_p = _private_path(Path(volume), label="volume")
    trust_p = _private_path(Path(trust_dir), label="trust")
    _require_absent(prefix_p)
    _disjoint(prefix_p, volume_p, "volume must stay outside the package prefix")
    _disjoint(prefix_p, trust_p, "trust material must stay outside the package prefix")
    _check_public_bytes(root_pub, crl)
    clock_status, clock_class = _classify_clock(clock, image_class=image_class)
    built = _build(repo, image_class, pxp2p_bin, python_bin, native_build, toolchain_prefix,
                   ed25519_lib=ed25519_lib,wire_math_lib=wire_math_lib)
    plist = _plist_bytes(prefix_p, built, bootstrap, volume_p, trust_p, image_class)
    _prepare_volume(volume_p)
    _install_trust(trust_p, root_pub, crl)
    _stage_built(prefix_p, built)
    _write_bytes(prefix_p / "launchd" / "participant.plist", plist, 0o644)
    receipt = _receipt(built, volume_p, trust_p, image_class, clock_status, clock_class, generation=1)
    _write_bytes(prefix_p / "install-receipt.json", _json_bytes(receipt), 0o644)
    for name in ("logs", "ranks"):
        path = volume_p / name
        path.mkdir(mode=0o700, exist_ok=True)
        os.chmod(path, 0o700)
    return receipt


def upgrade(*, prefix, volume, image_class, bootstrap, trust_dir, root_pub, crl, clock=None, repo=None,
            pxp2p_bin=None, python_bin=None, enable_launchd=False, native_build=None,
            toolchain_prefix=None):
    """Replace the package with a newer digest. The node key stays in the volume."""
    if enable_launchd:
        raise PackageError("a slot-granted MLX smoke does not authorize launchd installation or system configuration")
    image_class = _image_class(image_class)
    prefix_p = _private_path(Path(prefix), label="prefix")
    volume_p = _private_path(Path(volume), label="volume")
    trust_p = _private_path(Path(trust_dir), label="trust")
    _disjoint(prefix_p, volume_p, "volume must stay outside the package prefix")
    _disjoint(prefix_p, trust_p, "trust material must stay outside the package prefix")
    _check_public_bytes(root_pub, crl)
    if trust_p.exists() or trust_p.is_symlink():
        require_trust(trust_p)
        if _read_nofollow(trust_p / "root.pub") != root_pub or _read_nofollow(trust_p / "crl.cbor") != crl:
            raise PackageError("trust material changed")
    current = _load_receipt(prefix_p)
    verify_prefix(prefix_p)
    # Bootstrap and the new plist are refused before the live payload moves.
    built = _build(repo, image_class, pxp2p_bin, python_bin, native_build, toolchain_prefix)
    plist = _plist_bytes(prefix_p, built, bootstrap, volume_p, trust_p, image_class)
    new_digest = built["package_digest"].hex()
    if new_digest in _installed_digests(prefix_p, volume_p):
        raise PackageError("refusing sequence replay of the installed package digest")
    generation = int(current["generation"]) + 1
    clock_status, clock_class = _classify_clock(clock, image_class=image_class)
    if not trust_p.exists():
        _install_trust(trust_p, root_pub, crl)
    receipt = _receipt(built, volume_p, trust_p, image_class, clock_status, clock_class,
                       generation=generation, previous=current["package_sha256"])
    _snapshot(prefix_p, volume_p, current)
    extra = set(_payload_paths(prefix_p)) | set(built["installed_files"]) | {
        "package-manifest.cbor", "source-manifest.cbor", "install-receipt.json", "launchd/participant.plist",
    }
    try:
        _replace_payload(prefix_p, built)
        _write_bytes(prefix_p / "launchd" / "participant.plist", plist, 0o644)
        _write_bytes(prefix_p / "install-receipt.json", _json_bytes(receipt), 0o644)
        verify_prefix(prefix_p)
    except Exception:
        _restore_snapshot(prefix_p, volume_p, int(current["generation"]), extra,
                          expected_digest=current["package_sha256"])
        raise
    return receipt


def rollback(*, prefix, volume):
    """Restore the previous package snapshot. A newer launch generation is a downgrade."""
    prefix_p = _private_path(Path(prefix), label="prefix")
    volume_p = _private_path(Path(volume), label="volume")
    current = _load_receipt(prefix_p)
    previous_gen = int(current["generation"]) - 1
    if previous_gen < 1:
        raise PackageError("refusing package downgrade without a snapshot")
    snap = volume_p / "package-snapshots" / str(previous_gen)
    if not snap.is_dir() or snap.is_symlink():
        raise PackageError("refusing package downgrade without a snapshot")
    _files, controls, _plist = _snapshot_preflight(
        snap, expected_digest=current.get("previous_package_sha256"), generation=previous_gen,
    )
    recorded = int(controls["launch_generation.txt"])
    live = int((volume_p / "launch_generation").read_text())
    if live > recorded:
        raise PackageError("refusing package downgrade over a newer launch generation")
    verify_prefix(prefix_p)
    _restore_snapshot(prefix_p, volume_p, previous_gen, _payload_paths(prefix_p),
                      expected_digest=current["previous_package_sha256"])
    return _load_receipt(prefix_p)


def uninstall(*, prefix, remove_state=False):
    """Remove the package prefix. The volume and trust directory are kept."""
    if remove_state:
        raise PackageError("uninstall keeps the node key and state")
    root = _private_path(Path(prefix), label="prefix")
    if (root / "node.key").exists() or (root / "node.key").is_symlink():
        raise PackageError("refusing to delete a node key inside the package prefix")
    if not (root / "package-manifest.cbor").is_file():
        raise PackageError("prefix is not an installed macOS package")
    shutil.rmtree(root)
    return {"removed": True, "state_removed": False, "launchd_enabled": False, "hardware_pass": False}


def migrate_state(src, dst):
    """Copy the production persistence closure. A lower generation or forked seq is refused.

    Identity is published only after the full source tree has been read and staged.
    A no-op requires the same generation and equal persisted bytes, not equal counters alone.
    A source snapshot that is missing or regresses dest floors is refused before any dest write.
    """
    source = _private_path(Path(src), label="source volume")
    dest = _private_path(Path(dst), label="destination volume")
    if source == dest:
        raise PackageError("source and destination volumes must differ")
    require_private_key(source / "node.key")
    src_gen = _generation(source)
    dest_has_gen = (dest / "launch_generation").exists() or (dest / "launch_generation").is_symlink()
    if dest_has_gen:
        dst_gen = _generation(dest)
        if src_gen < dst_gen:
            raise PackageError("refusing state downgrade")
        if src_gen == dst_gen and any(
            _read_nofollow(source / name) != _read_nofollow(dest / name) for name in _IDENTITY
        ):
            raise PackageError("refusing sequence replay")
        _reject_sequence_regression(source, dest)
    _reject_incarnation(source, dest)
    # Privacy failures happen before any destination write, including identity.
    src_files = _persisted_map(source, private=True)
    _preflight_head_closure(src_files)
    same_generation = dest_has_gen and src_gen == _generation(dest) and not _incarnation_advances(source, dest)
    if same_generation and src_files == _persisted_map(dest, private=False):
        return {"migrated": False, "launch_generation": src_gen}
    _reject_floor_regression(dest, src_files)
    staging = dest.with_name(dest.name + ".state-staging")
    if staging.exists() or staging.is_symlink():
        raise PackageError("staging directory already exists")
    try:
        staging.mkdir(parents=True)
        os.chmod(staging, 0o700)
        for rel, data in src_files.items():
            _publish_private(staging, rel, data)
        dest.mkdir(parents=True, exist_ok=True)
        os.chmod(dest, 0o700)
        for rel, data in src_files.items():
            if rel not in _IDENTITY:
                _publish_private(dest, rel, data)
        stale = _persisted_names(dest) - set(src_files)
        for rel in sorted(stale, key=len, reverse=True):
            if rel in _IDENTITY:
                continue
            target = dest / rel
            if target.is_symlink() or target.is_file():
                target.unlink()
        for name in _IDENTITY:
            _publish_private(dest, name, src_files[name])
        require_private_key(dest / "node.key")
    finally:
        _discard_tree(staging)
    return {"migrated": True, "launch_generation": src_gen}


def verify_prefix(prefix) -> dict:
    """Rebuild the installed manifest from payload bytes and refuse a mismatch."""
    root = Path(prefix)
    manifest = _read_nofollow(root / "package-manifest.cbor")
    receipt = _load_receipt(root)
    doc, files = _verify_tree(root, manifest, receipt_digest=bytes.fromhex(receipt["package_sha256"]))
    _verify_receipt(doc, receipt, _read_nofollow(root / "source-manifest.cbor"))
    _refuse_relabeled_artifact(manifest, doc, files)
    _refuse_external_native_loads(files)
    return doc


def _refuse_relabeled_artifact(manifest: bytes, doc, files) -> None:
    """A config, source, or backend digest is not the installed artifact."""
    digest = hashlib.sha256(manifest).digest()
    banned = [doc.get("source_staging_sha256"), doc.get("backend_source_sha256")]
    frozen = files.get(_MLX_STAGED + "frozen_config.json")
    if frozen is not None:
        banned.append(hashlib.sha256(frozen[1]).digest())
    native = files.get("native-build.json")
    if native is not None:
        source = _json_document(native[1], "native-build.json").get("source")
        if type(source) is str and re.fullmatch(r"[0-9a-f]{64}", source):
            banned.append(bytes.fromhex(source))
    if any(item == digest for item in banned):
        raise PackageError("config or source digest relabeled as artifact")


def health_report(prefix, volume, *, clock=None) -> dict:
    """Inspection only. Native execution stays unbound and hardware_pass stays false."""
    receipt = _load_receipt(prefix)
    verify_prefix(prefix)
    status, clock_class = _classify_clock(clock, image_class=receipt["image_class"])
    require_private_key(Path(volume) / "node.key")
    progress = Path(volume) / "ranks" / "rank0.progress"
    return {
        "acceptance": "INCOMPLETE",
        "hardware_pass": False,
        "launchd_enabled": False,
        "native_execution": "unbound",
        "clock_class": clock_class,
        "clock_qualified": clock_class == "qualified",
        "clock_offset_ms": None if status.offset_ms is None else status.offset_ms,
        "clock_source": status.source,
        "key_private": True,
        "package_sha256": receipt["package_sha256"],
        "source_staging_sha256": receipt["source_staging_sha256"],
        "progress": "present" if progress.is_file() else "absent",
    }


def progress_report(volume) -> dict:
    path = Path(volume) / "ranks" / "rank0.progress"
    if path.is_symlink() or not path.is_file():
        return {"status": "absent", "acceptance": "INCOMPLETE", "hardware_pass": False}
    data = _read_nofollow(path)
    return {
        "status": "present",
        "acceptance": "INCOMPLETE",
        "hardware_pass": False,
        "size": len(data),
        "sha256": hashlib.sha256(data).hexdigest(),
    }


def restart_command(*, prefix, volume, trust_dir, bootstrap, image_class="prod") -> dict:
    """Return the restart argv and the environment that must run with it.

    This does not exec the command or enable launchd. ``env`` includes
    ``PARALLAX_TRUST_DIR`` and ``PYTHONPATH`` for the staged closure. The argv
    alone selects ``/opt/parallax/trust`` and the host import path.
    """
    receipt = _load_receipt(prefix)
    argv = launch_argv(
        bootstrap=bootstrap,
        volume=volume,
        trust_dir=trust_dir,
        prefix=prefix,
        package_digest=receipt["package_sha256"],
        image_class=image_class,
    )
    env = launch_environment(
        bootstrap=bootstrap,
        volume=volume,
        trust_dir=trust_dir,
        prefix=prefix,
        package_digest=receipt["package_sha256"],
        image_class=image_class,
        python=argv[0],
    )
    return {
        "executed": False,
        "launchd_enabled": False,
        "hardware_pass": False,
        "acceptance": "INCOMPLETE",
        "argv": argv,
        "env": env,
    }


def operator_commands() -> str:
    return """# H04 commands for the m5max-128 participant package

These commands stage and inspect a private prefix. They do not install or enable launchd, do not write /opt/parallax or /Library, and do not run Metal. A slot-granted MLX smoke does not authorize system configuration. Physical fresh install, native kernels, restart, key, and clock qualification remain H04.

Qualified native build, then stage that receipt. This compiles; it does not launch Metal:
python -m ops.build.participant_macos qualified-build --python <cpython3.14> --dest <private-dir>

Fresh install:
python -m ops.build.participant_macos fresh-install --prefix <prefix> --volume <volume> --trust-dir <trust-dir> --bootstrap <multiaddr> --root-pub <file> --crl <file> --image-class prod --native-build <lib> --python-bin <cpython3.14> --pxp2p-bin <pxp2p> --toolchain-prefix <prefix>

Upgrade:
python -m ops.build.participant_macos upgrade --prefix <prefix> --volume <volume> --trust-dir <trust-dir> --bootstrap <multiaddr> --root-pub <file> --crl <file> --image-class prod

Rollback:
python -m ops.build.participant_macos rollback --prefix <prefix> --volume <volume>

Uninstall:
python -m ops.build.participant_macos uninstall --prefix <prefix>

Restart, prints the supervisor argv and the launch environment and does not exec either:
python -m ops.build.participant_macos restart --prefix <prefix> --volume <volume> --trust-dir <trust-dir> --bootstrap <multiaddr> --image-class prod

Health, INCOMPLETE until H04 measures a native clock and runs the node:
python -m ops.build.participant_macos health --prefix <prefix> --volume <volume>

Progress:
python -m ops.build.participant_macos progress --volume <volume>

The H04 supervisor argv is python -m mesh.node_supervisor <multiaddr> --policy-version 2 --capacity-class m5max-128 --backend mlx-metal --ranks 1 --volume <volume> --image-class prod --package-digest sha256:<64 hex> --pxp2p <prefix>/bin/pxp2p --rank-cmd followed by the MLX hardware_argv. Execute that argv with the printed environment. PARALLAX_TRUST_DIR is the installed trust directory; omitting it selects /opt/parallax/trust. WorkingDirectory and PYTHONPATH are <prefix>/src. When the package contains bin/python3, that binary is the supervisor and rank interpreter. When lib/python3.14/os.py is staged, PYTHONHOME is the installed prefix and that tree is the CPython standard library, its extension modules, and the non-system libraries those modules load. Qualified native modules load libmlx.dylib and libjaccl.dylib from src through @loader_path. A native load command that names an external build path is refused. runtime-binding.json records the staged import closure and, when present, the standard library. The join token stays in the private token file or PARALLAX_JOIN_TOKEN and is not an argument.

State paths under the volume, outside the package digest: node.key mode 0600, node.seq, launch_generation, join.seq, state/incarnation, state/optimizer, state/checkpoint, dyn/participant_floor.json, dyn/head_floor.json, dyn/closure, dyn/owner-rpc journals, dyn/grants, ranks/rank0.progress, logs.
Trust paths, read-only and outside the digest: <trust-dir>/root.pub and <trust-dir>/crl.cbor.
"""


def qualified_native_build(*, python, dest, repo=None, jobs=2) -> dict:
    """Compile four native modules and pxp2p, then seal a cpu-native receipt.

    This does not launch Metal, write /opt, or enable launchd. The interpreter's
    compiled prefix may be /opt/parallax/cpython-3.14.0. Staging copies that
    prefix's standard library into the installed package and binds native modules
    to MLX libraries stored beside them.
    """
    if type(jobs) is not int or jobs < 1 or jobs > 8:
        raise PackageError("native build jobs must be 1..8")
    repo_p = _repo(repo)
    py = Path(python)
    _refuse_venv(py)
    if py.is_symlink() or not py.is_file():
        raise PackageError("python interpreter must be a regular file")
    dest_p = _private_path(Path(dest), label="native build")
    _require_absent(dest_p)
    dest_p.mkdir(parents=True)
    env = os.environ.copy()
    env["FIN_TMP"] = str(dest_p)
    env["TMPDIR"] = env["TMP"] = env["TEMP"] = str(dest_p)
    env["MLX_BUILD_PYTHON"] = str(py.resolve())
    env["MESH_VERIFY_PYTHON"] = sys.executable
    env["MLX_EXPECTED_SOURCE_SHA256"] = _backend_source_digest().hex()
    env["NATIVE_BUILD_JOBS"] = str(jobs)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    prior = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = str(repo_p) if not prior else str(repo_p) + os.pathsep + prior
    _cargo_env(env)
    prefix = _qualified_runtime(py, env)
    script = repo_p / "mesh/participant/backends/mlx_native/build_native.sh"
    log_path = dest_p / "build.log"
    with log_path.open("w", encoding="utf-8") as log:
        proc = subprocess.run(
            ["bash", str(script)], cwd=repo_p, env=env,
            stdout=log, stderr=subprocess.STDOUT, check=False,
        )
        if proc.returncode != 0:
            raise PackageError("native build failed")
        pxp_built = _build_pxp2p(repo_p, dest_p, jobs=jobs, env=env, log=log)
    lib = dest_p / "native-build" / "lib"
    receipt_path = lib / "BUILD.json"
    receipt = _json_document(_read_nofollow(receipt_path), "BUILD.json")
    if receipt.get("qualification") != "cpu-native-incomplete":
        raise PackageError("native build source/toolchain/output receipt differs")
    pxp_bytes = _arm64_binary(pxp_built, label="pxp2p")
    receipt["pxp2p"] = {"sha256": hashlib.sha256(pxp_bytes).hexdigest(), "size": len(pxp_bytes)}
    receipt["qualification"] = "cpu-native"
    encoded = (json.dumps(receipt, indent=2, sort_keys=True) + "\n").encode("utf-8")
    _write_bytes(receipt_path, encoded, 0o644)
    staged_pxp = dest_p / "pxp2p"
    _write_bytes(staged_pxp, pxp_bytes, 0o755)
    _native_files, status = _native_build_files(
        lib, toolchain_prefix=prefix, python_bin=py, pxp2p_bin=staged_pxp,
    )
    if status != "qualified-cpu":
        raise PackageError("native build source/toolchain/output receipt differs")
    for child in (dest_p / "native-build").iterdir():
        if child.name != "lib" and child.is_dir() and not child.is_symlink():
            shutil.rmtree(child)
    cargo_dir = dest_p / "cargo"
    if cargo_dir.is_dir() and not cargo_dir.is_symlink():
        shutil.rmtree(cargo_dir)
    return {
        "qualification": "cpu-native",
        "native_build": str(lib),
        "python": str(py.resolve()),
        "pxp2p": str(staged_pxp),
        "toolchain_prefix": str(prefix),
        "python_sha256": receipt["python"]["sha256"],
        "pxp2p_sha256": receipt["pxp2p"]["sha256"],
        "modules": receipt["outputs"],
        "hardware_pass": False,
        "native_execution": "unbound",
        "acceptance": "INCOMPLETE",
    }


def _qualified_runtime(python: Path, env: dict) -> Path:
    """Use the private prefix when the compiled /opt prefix is not mounted."""
    home = python.resolve().parent.parent
    if (home / "lib" / "python3.14" / "os.py").is_file():
        env["PYTHONHOME"] = str(home)
        env["PYTHONNOUSERSITE"] = "1"
    proc = subprocess.run(
        [str(python), "-s", "-c", "import sys; print(sys.version_info[:3]); print(sys.prefix)"],
        env=env, capture_output=True, text=True, check=False, timeout=60,
    )
    if proc.returncode != 0:
        raise PackageError("wrong ABI")
    lines = [line.strip() for line in proc.stdout.splitlines() if line.strip()]
    if len(lines) != 2 or lines[0] != "(3, 14, 0)":
        raise PackageError("wrong ABI")
    prefix = Path(lines[1]).resolve()
    if not prefix.is_dir() or prefix.is_symlink():
        raise PackageError("native dependency receipt missing")
    return prefix


def _cargo_env(env: dict) -> None:
    """Use the caller's shared cargo home. This lane does not copy a registry."""
    cargo_home = env.get("CARGO_HOME", "")
    rustup = env.get("RUSTUP_HOME", "")
    cargo_bin = Path(cargo_home) / "bin" / "cargo" if cargo_home else None
    if cargo_bin is None or not cargo_bin.is_file() or not rustup or not Path(rustup).is_dir():
        raise PackageError("native build failed")
    env["CARGO_HOME"] = cargo_home
    env["RUSTUP_HOME"] = rustup
    env["PATH"] = str(cargo_bin.parent) + os.pathsep + env.get("PATH", "")


def _build_pxp2p(repo: Path, dest: Path, *, jobs: int, env: dict, log) -> Path:
    """Release pxp2p from the locked tree. The shared cargo home stays read-only."""
    cargo_home = env.get("CARGO_HOME", "")
    rustup = env.get("RUSTUP_HOME", "")
    flags = [
        f"--remap-path-prefix={repo}=/src",
        f"--remap-path-prefix={dest}=/build",
        "-C", "strip=symbols",
    ]
    if cargo_home:
        flags.append(f"--remap-path-prefix={cargo_home}=/cargo")
    if rustup:
        flags.append(f"--remap-path-prefix={rustup}=/rustup")
    child = dict(env)
    child["CARGO_TARGET_DIR"] = str(dest / "cargo")
    child["CARGO_BUILD_JOBS"] = str(jobs)
    child["CARGO_PROFILE_RELEASE_STRIP"] = "symbols"
    previous = child.get("RUSTFLAGS", "")
    child["RUSTFLAGS"] = (previous + " " + " ".join(flags)).strip()
    proc = subprocess.run(
        ["cargo", "build", "--locked", "--offline", "--release",
         "--manifest-path", str(repo / "pxp2p" / "Cargo.toml"),
         "--bin", "pxp2p", "-j", str(jobs)],
        cwd=repo, env=child, stdout=log, stderr=subprocess.STDOUT, check=False,
    )
    if proc.returncode != 0:
        raise PackageError("native build failed")
    binary = dest / "cargo" / "release" / "pxp2p"
    if not binary.is_file() or binary.is_symlink():
        raise PackageError("native build failed")
    strip = subprocess.run(["strip", "-x", str(binary)], check=False, capture_output=True)
    if strip.returncode != 0:
        raise PackageError("native build failed")
    return binary


def main(argv=None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if any(arg == "--token" or arg.startswith("--token=") or arg == "--enable-launchd" for arg in args):
        print("refusing secret argv or launchd installation", file=sys.stderr)
        return 1
    parser = argparse.ArgumentParser(prog="ops.build.participant_macos")
    sub = parser.add_subparsers(dest="command", required=True)
    manifest = sub.add_parser("manifest")
    manifest.add_argument("--class-id", default=CLASS_ID)
    manifest.add_argument("--image-class", default="prod")
    manifest.add_argument("--dest")
    manifest.add_argument("--pxp2p-bin")
    manifest.add_argument("--python-bin")
    manifest.add_argument("--native-build")
    manifest.add_argument("--toolchain-prefix")
    qualified = sub.add_parser("qualified-build")
    qualified.add_argument("--python", required=True)
    qualified.add_argument("--dest", required=True)
    qualified.add_argument("--jobs", type=int, default=2)
    digest = sub.add_parser("artifact-digest")
    digest.add_argument("--prefix", required=True)
    digest.add_argument("--image-class", default="prod")
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--prefix", required=True)
    common.add_argument("--volume", required=True)
    common.add_argument("--trust-dir", required=True)
    common.add_argument("--bootstrap", required=True)
    common.add_argument("--image-class", default="prod")
    fresh = sub.add_parser("fresh-install", parents=[common])
    fresh.add_argument("--root-pub", required=True)
    fresh.add_argument("--crl", required=True)
    upgrade_p = sub.add_parser("upgrade", parents=[common])
    upgrade_p.add_argument("--root-pub", required=True)
    upgrade_p.add_argument("--crl", required=True)
    for command in (fresh, upgrade_p):
        command.add_argument("--pxp2p-bin")
        command.add_argument("--python-bin")
        command.add_argument("--native-build")
        command.add_argument("--toolchain-prefix")
    roll = sub.add_parser("rollback")
    roll.add_argument("--prefix", required=True)
    roll.add_argument("--volume", required=True)
    remove = sub.add_parser("uninstall")
    remove.add_argument("--prefix", required=True)
    sub.add_parser("restart", parents=[common])
    health = sub.add_parser("health")
    health.add_argument("--prefix", required=True)
    health.add_argument("--volume", required=True)
    progress = sub.add_parser("progress")
    progress.add_argument("--volume", required=True)
    sub.add_parser("commands")
    parsed = parser.parse_args(args)
    try:
        if parsed.command == "qualified-build":
            report = qualified_native_build(python=parsed.python, dest=parsed.dest, jobs=parsed.jobs)
            _emit(report)
            return 0
        if parsed.command == "manifest":
            report = stage_manifest(parsed.class_id, image_class=parsed.image_class, dest=parsed.dest,
                                    pxp2p_bin=parsed.pxp2p_bin, python_bin=parsed.python_bin,
                                    native_build=parsed.native_build, toolchain_prefix=parsed.toolchain_prefix)
            report["hardware_pass"] = False
            _emit(report)
            return 0
        if parsed.command == "artifact-digest":
            _emit({"digest": artifact_package_digest(prefix=parsed.prefix, image_class=parsed.image_class).hex(),
                   "digest_bytes": 32, "hardware_pass": False, "acceptance": "INCOMPLETE"})
            return 0
        if parsed.command == "commands":
            sys.stdout.write(operator_commands())
            return 0
        if parsed.command == "fresh-install":
            receipt = fresh_install(
                prefix=parsed.prefix, volume=parsed.volume, trust_dir=parsed.trust_dir,
                bootstrap=parsed.bootstrap, root_pub=_read_nofollow(Path(parsed.root_pub)),
                crl=_read_nofollow(Path(parsed.crl)), image_class=parsed.image_class,
                pxp2p_bin=parsed.pxp2p_bin, python_bin=parsed.python_bin,
                native_build=parsed.native_build, toolchain_prefix=parsed.toolchain_prefix,
            )
            _emit(receipt)
            return 0 if receipt["status"] == "INSTALLED" else 2
        if parsed.command == "upgrade":
            receipt = upgrade(
                prefix=parsed.prefix, volume=parsed.volume, trust_dir=parsed.trust_dir,
                bootstrap=parsed.bootstrap, root_pub=_read_nofollow(Path(parsed.root_pub)),
                crl=_read_nofollow(Path(parsed.crl)), image_class=parsed.image_class,
                pxp2p_bin=parsed.pxp2p_bin, python_bin=parsed.python_bin,
                native_build=parsed.native_build, toolchain_prefix=parsed.toolchain_prefix,
            )
            _emit(receipt)
            return 0 if receipt["status"] == "INSTALLED" else 2
        if parsed.command == "rollback":
            _emit(rollback(prefix=parsed.prefix, volume=parsed.volume))
            return 0
        if parsed.command == "uninstall":
            _emit(uninstall(prefix=parsed.prefix))
            return 0
        if parsed.command == "restart":
            _emit(restart_command(
                prefix=parsed.prefix, volume=parsed.volume, trust_dir=parsed.trust_dir,
                bootstrap=parsed.bootstrap, image_class=parsed.image_class,
            ))
            return 2
        if parsed.command == "health":
            _emit(health_report(parsed.prefix, parsed.volume))
            return 2
        if parsed.command == "progress":
            _emit(progress_report(parsed.volume))
            return 2
    except PackageError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    raise PackageError("unknown command")


def _emit(payload) -> None:
    print(json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False))


def _build(repo, image_class, pxp2p_bin, python_bin, native_build=None, toolchain_prefix=None,
           *, ed25519_lib=None,wire_math_lib=None) -> dict:
    root = _repo(repo)
    files = _source_files(root)
    _assert_clean(files)
    runtime_sha = _check_runtime_binding(files, str(root.resolve()))
    inventory = _inventory(files, None, runtime_sha)
    files["inventory.cbor"] = (0o644, inventory)
    source_rows = _rows(files)
    source_doc = _identity_doc("source-staging", source_rows, hashlib.sha256(inventory).digest(), image_class=None)
    source_bytes = _encode(source_doc)
    installed = dict(files)
    installed["IMAGE_CLASS"] = (0o444, (image_class + "\n").encode("ascii"))
    installed_inventory = inventory
    native_mlx = "unbound"
    if native_build is not None:
        if python_bin is None or pxp2p_bin is None:
            raise PackageError("native build requires explicit Python and pxp2p binaries")
        native_files, native_mlx = _native_build_files(
            Path(native_build),
            toolchain_prefix=toolchain_prefix,
            python_bin=python_bin,
            pxp2p_bin=pxp2p_bin,
        )
        installed.update(native_files)
    if pxp2p_bin is not None:
        installed["bin/pxp2p"] = (0o755, _arm64_binary(Path(pxp2p_bin), label="pxp2p"))
    if ed25519_lib is not None:
        installed['src/mesh/wire/libpxp2p.dylib'] = (
            0o555, _arm64_binary(Path(ed25519_lib), label='ed25519', filetypes=(6,)))
    if wire_math_lib is not None:
        installed['src/mesh/wire/libmesh_wire_math.dylib'] = (
            0o555, _arm64_binary(Path(wire_math_lib),label='wire math',filetypes=(6,)))
    if python_bin is not None:
        installed["bin/python3"] = (0o755, _arm64_binary(Path(python_bin), label="python"))
        runtime = _cpython_runtime_files(Path(python_bin))
        if native_mlx == "qualified-cpu":
            if "lib/python3.14/python-dependencies.json" not in runtime:
                raise PackageError("python runtime dependency closure missing")
            if Path(python_bin).resolve().parent.parent != Path(toolchain_prefix).resolve():
                raise PackageError("python runtime dependency prefix differs from receipt")
        overlap = set(runtime) & set(installed)
        if overlap:
            raise PackageError("python standard library collides with a package path")
        installed.update(runtime)
        binding = json.loads(files["runtime-binding.json"][1])
        binding["interpreter"] = "bin/python3"
        if runtime:
            binding["pythonhome"] = "."
            binding["stdlib"] = "lib/python3.14"
            binding["runtime_file_count"] = len(runtime)
            rows = [{"path": path, "sha256": hashlib.sha256(runtime[path][1]).hexdigest()} for path in sorted(runtime)]
            binding["runtime_files_sha256"] = hashlib.sha256(_encode(rows)).hexdigest()
            dependencies = runtime.get("lib/python3.14/python-dependencies.json")
            if dependencies is not None:
                binding["python_dependencies"] = json.loads(dependencies[1])
        installed["runtime-binding.json"] = (0o644, _json_bytes(binding))
    if native_mlx == "qualified-cpu":
        # After the runtime closure checks, so a prefix without its Python
        # packages is reported as that and not as a missing licence.
        license_bytes = _nanobind_license(Path(toolchain_prefix))
        installed[_NANOBIND_LICENSE] = (0o644, license_bytes)
        license_sha = hashlib.sha256(license_bytes).digest()
        installed_inventory = _inventory(files, license_sha, runtime_sha, qualified=True)
        installed["inventory.cbor"] = (0o644, installed_inventory)
    installed_rows = _rows(installed)
    dependency = hashlib.sha256(installed_inventory).digest()
    installed_doc = _identity_doc(
        "installed-package",
        installed_rows,
        dependency,
        image_class=image_class,
        source_staging_sha256=hashlib.sha256(source_bytes).digest(),
    )
    package_bytes = _encode(installed_doc)
    return {
        "installed_files": installed,
        "source_bytes": source_bytes,
        "package_bytes": package_bytes,
        "package_digest": hashlib.sha256(package_bytes).digest(),
        "source_digest": hashlib.sha256(source_bytes).digest(),
        "content_sha256": _named_digest(installed_rows, ("path", "size", "sha256")),
        "mode_sha256": _named_digest(installed_rows, ("path", "mode")),
        "dependency_sha256": dependency,
        "backend_source_sha256": _backend_source_digest(),
        "image_class": image_class,
        "native_pxp2p": "qualified-arm64" if native_mlx == "qualified-cpu" else ("staged-arm64" if pxp2p_bin else "source"),
        "native_python": "qualified-arm64" if native_mlx == "qualified-cpu" else ("staged-arm64" if python_bin else "unbound"),
        "runtime_modules_sha256": runtime_sha,
        "native_mlx": native_mlx if native_build is not None else "unbound",
    }


def _public_manifest(built) -> dict:
    return {
        "sha256": built["package_digest"].hex(),
        "install_argv": install_argv(built["image_class"]),
        "source_staging_sha256": built["source_digest"].hex(),
        "content_sha256": built["content_sha256"].hex(),
        "mode_sha256": built["mode_sha256"].hex(),
        "dependency_sha256": built["dependency_sha256"].hex(),
        "backend_source_sha256": built["backend_source_sha256"].hex(),
        "class_id": CLASS_ID,
        "shape_id": SHAPE,
        "backend": BACKEND,
        "architecture": ARCH,
        "image_class": built["image_class"],
        "policy_version": POLICY_VERSION,
        "rank_count": RANK_COUNT,
        "native_python": built["native_python"],
        "native_mlx": built["native_mlx"],
        "native_metal": "pin-only",
        "native_pxp2p": built["native_pxp2p"],
        "runtime_modules_sha256": built["runtime_modules_sha256"].hex(),
        "launchd_enabled": False,
        "hardware_pass": False,
        "owner_eligible": False,
    }


def _source_files(repo: Path) -> dict:
    key = str(Path(repo).resolve())
    cached = _SOURCE_CACHE.get(key)
    if cached is None:
        cached = _load_source_closure(repo)
        _SOURCE_CACHE[key] = cached
    return {path: (mode, data) for path, (mode, data) in cached.items()}


def _load_source_closure(repo: Path) -> dict:
    from mesh.participant.backends.mlx_native.package import package_manifest

    files = {}
    files['src/mesh/wire/_cbor_native.c']=_load_source(repo/'mesh/wire/_cbor_native.c')
    root = repo / "mesh" / "participant" / "backends"
    for row in package_manifest()["files"]:
        rel = row["path"]
        source = root / rel
        staged = "src/mesh/participant/backends/" + rel
        files[staged] = _load_source(source)
    px_root = repo / "pxp2p"
    cargo = (px_root / "Cargo.toml").read_text(encoding="utf-8")
    if 'name = "pxp2p"' not in cargo or 'version = "0.1.0"' not in cargo or 'version = "0.56"' not in cargo:
        raise PackageError("missing pxp2p version pin")
    for rel in ("Cargo.toml", "Cargo.lock", "build.rs"):
        files["src/pxp2p/" + rel] = _load_source(px_root / rel)
    for path in sorted((px_root / "src").rglob("*.rs")):
        if ".bak" in path.name or path.is_symlink():
            raise PackageError("refusing unpacked pxp2p backup")
        files["src/pxp2p/src/" + path.relative_to(px_root / "src").as_posix()] = _load_source(path)
    if "src/pxp2p/pxdata/node.key" in files or any(path.endswith("node.key") for path in files):
        raise PackageError("secret inside the digest-covered package")
    _seal_provenance(files)
    runtime = _runtime_closure(repo)
    rels = []
    for rel, path in sorted(runtime.items()):
        staged = "src/" + rel
        files.setdefault(staged, _load_source(path))
        rels.append(staged)
    rels = tuple(sorted(set(rels)))
    for staged in _REQUIRED_RUNTIME:
        if staged not in files:
            raise PackageError("missing package file " + staged)
    if any(part in {"spark_native", "spark_gb10"} for path in files for part in path.split("/")):
        raise PackageError("refusing the spark runtime in the MLX package")
    _RUNTIME_PATHS[str(repo.resolve())] = rels
    files["runtime-binding.json"] = (0o644, _binding_bytes(files, rels, interpreter=None))
    _assert_mlx_closure(files)
    return files


def _load_source(path: Path):
    try:
        info = path.lstat()
    except OSError as exc:
        raise PackageError("missing package file " + path.name) from exc
    if stat.S_ISLNK(info.st_mode) or not stat.S_ISREG(info.st_mode):
        raise PackageError("symlink or non-file in the source closure")
    # Hash-pinned MLX inputs stay byte-for-byte. Provenance JSON is sealed later.
    data = path.read_bytes()
    mode = 0o755 if stat.S_IMODE(info.st_mode) & 0o111 else 0o644
    return mode, data


def _seal_provenance(files: dict) -> None:
    """Sanitize provenance fields once and keep the inventories that name them."""
    sealed = {}
    for name in ("DEPENDENCIES.json", "PROVENANCE.json"):
        rel = _MLX_STAGED + name
        mode, data = _provenance_bytes(files, rel)
        sealed[name] = _json_bytes(_strip(_json_document(data, name)))
        files[rel] = (mode, sealed[name])
    attach_rel = _MLX_STAGED + "ATTACH_PROVENANCE.json"
    mode, data = _provenance_bytes(files, attach_rel)
    attach = _strip(_json_document(data, "ATTACH_PROVENANCE.json"))
    adapters = attach.get("upstream_adapters")
    if not isinstance(adapters, list):
        raise PackageError("corrupt package metadata ATTACH_PROVENANCE.json")
    updated = set()
    for adapter in adapters:
        if not isinstance(adapter, dict):
            raise PackageError("corrupt package metadata ATTACH_PROVENANCE.json")
        path = adapter.get("path")
        if path in sealed:
            adapter["packaged_sha256"] = hashlib.sha256(sealed[path]).hexdigest()
            updated.add(path)
    if updated != set(sealed):
        raise PackageError("corrupt package metadata ATTACH_PROVENANCE.json")
    files[attach_rel] = (mode, _json_bytes(attach))


def _provenance_bytes(files: dict, rel: str):
    try:
        return files[rel]
    except KeyError as exc:
        raise PackageError("missing package file " + rel) from exc


def _json_document(data: bytes, name: str):
    try:
        return json.loads(data)
    except json.JSONDecodeError as exc:
        raise PackageError("corrupt package metadata " + name) from exc


def _assert_mlx_closure(files: dict) -> None:
    """Same byte checks as the staged module's verify_closure, before install."""
    deps = _json_document(_provenance_bytes(files, _MLX_STAGED + "DEPENDENCIES.json")[1], "DEPENDENCIES.json")
    frozen = _provenance_bytes(files, _MLX_STAGED + "frozen_config.json")[1]
    if hashlib.sha256(frozen).hexdigest() != deps.get("frozen_config_sha256"):
        raise PackageError("frozen config changed")
    for row in deps.get("files", ()):
        _assert_pinned(files, row, "native source changed: ")
    prov = _json_document(_provenance_bytes(files, _MLX_STAGED + "PROVENANCE.json")[1], "PROVENANCE.json")
    for row in prov.get("files", ()):
        _assert_pinned(files, row, "selected research source changed: ")


def _assert_pinned(files: dict, row, label: str) -> None:
    dest = row.get("destination")
    if type(dest) is not str:
        raise PackageError(label + "missing")
    rel = "src/" + dest
    pinned = row.get("sha256")
    if rel not in files or hashlib.sha256(files[rel][1]).hexdigest() != pinned:
        raise PackageError(label + dest)


def _runtime_closure(repo: Path) -> dict:
    pending = []
    queued = set()
    seeds=list(_RUNTIME_ENTRYPOINTS)
    for package in _RUNTIME_DISCOVERY_PACKAGES:
        directory=repo.joinpath(*package.split('.'))
        for path in sorted(directory.glob('*.py')):
            if path.name != '__init__.py':
                if path.is_symlink():
                    raise PackageError('symlink in discovered runtime package')
                seeds.append(package+'.'+path.stem)
    for seed in seeds:
        if _module_file(repo, seed) is None:
            raise PackageError("missing package file " + seed)
        _push_runtime(pending, queued, set(), seed)
    seen = set()
    found = {}
    while pending:
        name = pending.pop()
        if name in seen:
            continue
        seen.add(name)
        path = _module_file(repo, name)
        if path is None:
            continue
        rel = path.resolve().relative_to(repo.resolve()).as_posix()
        if any(part in {"spark_native", "spark_gb10"} for part in rel.split("/")):
            continue
        found[rel] = path
        try:
            tree = ast.parse(path.read_bytes())
        except SyntaxError as exc:
            raise PackageError("corrupt package file " + rel) from exc
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    _push_runtime(pending, queued, seen, alias.name)
            elif isinstance(node, ast.ImportFrom):
                for imported in _import_from_names(name, path, node):
                    _push_runtime(pending, queued, seen, imported)
    return found


def _push_runtime(pending, queued, seen, name: str) -> None:
    kept = _runtime_name(name)
    if kept is None:
        return
    parts = kept.split(".")
    for index in range(1, len(parts) + 1):
        parent = ".".join(parts[:index])
        if parent in seen or parent in queued:
            continue
        queued.add(parent)
        pending.append(parent)


def _runtime_name(name: str):
    if type(name) is not str or not (
        name == "mesh" or name.startswith("mesh.") or name == "ops"
        or name in {"ops.build", "ops.build.participant_macos", "ops.fleet"}
        or name == "ops.fleet.artifacts" or name.startswith("ops.fleet.artifacts.")
        or name in {"scripts", "scripts.experiment_local_parallax_c_sweep"}
    ):
        return None
    for prefix in _EXCLUDED_RUNTIME:
        if name == prefix or name.startswith(prefix + "."):
            return None
    return name


def _module_file(repo: Path, name: str):
    candidate = repo.joinpath(*name.split("."))
    init = candidate / "__init__.py"
    module = candidate.with_suffix(".py")
    if init.is_file() and not init.is_symlink():
        return init
    if module.is_file() and not module.is_symlink():
        return module
    return None


def _import_from_names(module_name: str, path: Path, node) -> list:
    if node.level == 0:
        base = node.module
        names = []
        if base:
            names.append(base)
            names.extend(base + "." + alias.name for alias in node.names if alias.name != "*")
        return names
    package = module_name if path.name == "__init__.py" else module_name.rpartition(".")[0]
    parts = package.split(".") if package else []
    if node.level > len(parts):
        return []
    keep = parts[: len(parts) - (node.level - 1)]
    if node.module:
        base = ".".join([*keep, *node.module.split(".")])
        return [base, *[base + "." + alias.name for alias in node.names if alias.name != "*"]]
    return [".".join([*keep, alias.name]) for alias in node.names if alias.name != "*"]


def _binding_bytes(files: dict, rels, *, interpreter) -> bytes:
    rows = _runtime_rows(files, rels)
    digest = hashlib.sha256(_encode(rows)).hexdigest()
    return _json_bytes({
        "v": 1,
        "class_id": CLASS_ID,
        "pythonpath": "src",
        "interpreter": interpreter,
        "supervisor": "mesh.node_supervisor",
        "rank": "mesh.participant.backends.mlx",
        "modules_sha256": digest,
        "module_count": len(rows),
        "modules": [{"path": row["path"], "sha256": row["sha256"].hex()} for row in rows],
    })


def _runtime_rows(files: dict, rels) -> list:
    rows = []
    for rel in rels:
        rows.append({"path": rel, "sha256": hashlib.sha256(files[rel][1]).digest()})
    return rows


def _check_runtime_binding(files: dict, repo_key: str) -> bytes:
    rels = _RUNTIME_PATHS.get(repo_key)
    if not rels or "runtime-binding.json" not in files:
        raise PackageError("missing package file runtime-binding.json")
    rows = _runtime_rows(files, rels)
    digest = hashlib.sha256(_encode(rows)).digest()
    doc = _json_document(files["runtime-binding.json"][1], "runtime-binding.json")
    if doc.get("modules_sha256") != digest.hex() or doc.get("module_count") != len(rows):
        raise PackageError("corrupt package file runtime-binding.json")
    if doc.get("interpreter") not in (None, "bin/python3"):
        raise PackageError("corrupt package file runtime-binding.json")
    if doc.get("pythonpath") != "src" or doc.get("supervisor") != "mesh.node_supervisor":
        raise PackageError("corrupt package file runtime-binding.json")
    return digest


def _strip(value, key=""):
    if isinstance(value, dict):
        cleaned = {}
        for child_key, child in value.items():
            if child_key == "source_tree":
                continue
            kept = _strip(child, child_key)
            if kept is not None:
                cleaned[child_key] = kept
        return cleaned
    if isinstance(value, list):
        return [item for item in (_strip(child, key) for child in value) if item is not None]
    if isinstance(value, str) and any(marker in value for marker in _MARKERS):
        if key == "upstream_merge":
            token = value.split()[0]
            if len(token) == 40 and all(char in "0123456789abcdef" for char in token):
                return token
        if key in {"source", "origin"}:
            return None
        raise PackageError("research-tree path in package metadata")
    return value


def _assert_clean(files: dict) -> None:
    for path, (_mode, data) in files.items():
        if path.endswith("node.key") or "pyvenv" + ".cfg" in path or ".venv" in path.split("/"):
            raise PackageError("secret or virtualenv inside the digest-covered package")
        if any(marker in data for marker in _SECRET_MARKERS):
            raise PackageError("secret inside the digest-covered package")
        try:
            text = data.decode("utf-8")
        except UnicodeDecodeError:
            continue
        # The dependency receipt and the CPython standard library name prefix-relative
        # library files. Those names are not a copied research tree or virtualenv.
        # Absolute research paths still refuse.
        if path == "native-build.json" or path.startswith("lib/python3.14/"):
            markers = _RESEARCH_MARKERS
        else:
            markers = _MARKERS
        if any(marker in text for marker in markers):
            raise PackageError("research-tree path in " + path)


def _nanobind_license(prefix: Path) -> bytes:
    """Licence text of the pinned nanobind installed in the build prefix.

    The file is found through the installed distribution's own file list, the
    same way the Python dependency closure is. A missing package, another
    version, or a package without its licence file refuses the build.
    """
    import importlib.metadata as metadata
    from packaging.utils import canonicalize_name
    from mesh.participant.backends.mlx_native.package import TOOLCHAIN

    site = prefix / "lib" / "python3.14" / ("site-" + "packages")
    found = [dist for dist in metadata.distributions(path=[str(site)])
             if dist.metadata.get("Name") and canonicalize_name(dist.metadata["Name"]) == "nanobind"]
    if len(found) != 1 or found[0].version != TOOLCHAIN["nanobind"]:
        raise PackageError("installed nanobind is missing or differs from the toolchain pin")
    dist = found[0]
    entries = [entry for entry in dist.files or ()
               if entry.name == "LICENSE" and entry.parts[0].endswith(".dist-info")]
    if len(entries) != 1:
        raise PackageError("installed nanobind has no licence file")
    path = Path(dist.locate_file(entries[0]))
    if site.resolve() not in path.resolve().parents:
        raise PackageError("installed nanobind licence is outside the build prefix")
    try:
        data = _read_nofollow(path)
    except PackageError as exc:
        raise PackageError("installed nanobind has no licence file") from exc
    if not data.strip():
        raise PackageError("installed nanobind has no licence file")
    return data


def _inventory(files, license_sha, runtime_sha: bytes, *, qualified: bool = False) -> bytes:
    from mesh.participant.backends.mlx_native.package import TOOLCHAIN

    binding = _json_document(files["runtime-binding.json"][1], "runtime-binding.json")
    pinned = "receipt" if qualified else "pin-only"
    components = [
        {"name": "python", "version": TOOLCHAIN["python"], "staged": pinned, "license": "not-vendored", "spdx": "PSF-2.0",
         **({"abi": "cpython-314"} if qualified else {})},
        {"name": "mlx", "version": TOOLCHAIN["mlx"], "staged": pinned, "license": "not-vendored", "spdx": "MIT"},
        {"name": "metal", "version": TOOLCHAIN["macos_sdk"], "staged": "pin-only", "license": "not-vendored",
         "spdx": "proprietary-not-redistributed", "deployment_target": TOOLCHAIN["deployment_target"],
         "apple_clang": TOOLCHAIN["apple_clang"]},
        {"name": "pxp2p", "version": "0.1.0", "staged": "mach-o" if qualified else "source", "license": "project-source",
         "spdx": "UNLICENSED", "libp2p": "0.56"},
        {"name": "nanobind", "version": TOOLCHAIN["nanobind"], "staged": pinned, "spdx": "BSD-3-Clause",
         **({"license": "staged", "license_path": _NANOBIND_LICENSE, "license_sha256": license_sha}
            if license_sha is not None else {"license": "not-vendored"})},
        {"name": "cmake", "version": TOOLCHAIN["cmake"], "staged": pinned, "license": "not-vendored", "spdx": "BSD-3-Clause"},
        {"name": "numpy", "version": TOOLCHAIN["numpy"], "staged": pinned, "license": "not-vendored", "spdx": "BSD-3-Clause"},
        {"name": "torch", "version": TOOLCHAIN["torch"], "staged": pinned, "license": "not-vendored", "spdx": "BSD-3-Clause"},
        {
            "name": "mesh-runtime",
            "version": "1",
            "staged": "source",
            "license": "project-source",
            "spdx": "UNLICENSED",
            "pythonpath": "src",
            "modules_sha256": runtime_sha,
            "module_count": binding["module_count"],
            "binding": "runtime-binding.json",
        },
    ]
    components.sort(key=lambda row: row["name"])
    doc = {
        "v": 1,
        "class_id": CLASS_ID,
        "architecture": ARCH,
        "venv_copied": False,
        "research_tree_paths": False,
        "components": components,
    }
    return _encode(doc)


def _rows(files: dict) -> list:
    rows = []
    for path in sorted(files):
        mode, data = files[path]
        rows.append({"path": path, "mode": mode, "size": len(data), "sha256": hashlib.sha256(data).digest()})
    return rows


def _identity_doc(kind, rows, dependency, *, image_class, source_staging_sha256=None, backend_source_sha256=None) -> dict:
    doc = {
        "v": 1,
        "kind": kind,
        "class_id": CLASS_ID,
        "shape_id": SHAPE,
        "backend": BACKEND,
        "architecture": ARCH,
        "rank_count": RANK_COUNT,
        "accelerator_count": 1,
        "policy_version": POLICY_VERSION,
        "owner_eligible": False,
        "content_sha256": _named_digest(rows, ("path", "size", "sha256")),
        "mode_sha256": _named_digest(rows, ("path", "mode")),
        "dependency_sha256": dependency,
        "backend_source_sha256": backend_source_sha256 if backend_source_sha256 is not None else _backend_source_digest(),
        "files": rows,
    }
    if image_class is not None:
        doc["image_class"] = image_class
    if source_staging_sha256 is not None:
        doc["source_staging_sha256"] = source_staging_sha256
    return doc


def _installed_bytes(doc, files) -> bytes:
    """Re-encode an installed manifest from the payload it names."""
    rows = _rows(files)
    inventory = files["inventory.cbor"][1]
    if hashlib.sha256(inventory).digest() != doc["dependency_sha256"]:
        raise PackageError("corrupt package file inventory.cbor")
    return _encode(_identity_doc(
        "installed-package",
        rows,
        doc["dependency_sha256"],
        image_class=doc["image_class"],
        source_staging_sha256=doc["source_staging_sha256"],
        backend_source_sha256=doc["backend_source_sha256"],
    ))


def _named_digest(rows, fields) -> bytes:
    slim = [{field: row[field] for field in fields} for row in rows]
    return hashlib.sha256(_encode(slim)).digest()


def _backend_source_digest() -> bytes:
    global _BACKEND_SOURCE_SHA256
    if _BACKEND_SOURCE_SHA256 is None:
        from mesh.participant.backends.mlx_native.package import package_manifest
        from mesh.runtime.fleet_formats.tensors import pack

        _BACKEND_SOURCE_SHA256 = hashlib.sha256(pack(package_manifest())).digest()
    return _BACKEND_SOURCE_SHA256


def _encode(value) -> bytes:
    from mesh.wire import cbor

    return cbor.encode(value)


def _arm64_binary(path: Path, *, label: str, filetypes=(2,)) -> bytes:
    _refuse_venv(path)
    data = _read_nofollow(path)
    _validate_macho(data, filetypes=filetypes)
    _reject_external_load_commands(data)
    if any(marker in data for marker in _SECRET_MARKERS):
        raise PackageError("secret inside the digest-covered package")
    if any(marker.encode("utf-8") in data for marker in _RESEARCH_MARKERS):
        raise PackageError("research-tree path in package binary")
    return data


_LOAD_STRING_COMMANDS = frozenset({0xC, 0xD, 0x18, 0x1F, 0x20, 0x23, 0xE, 0xF, 0x1C, 0x27})
_DEPENDENCY_COMMANDS = frozenset({0xC, 0x18, 0x1F, 0x20, 0x23})
_LOAD_PATH_PREFIXES = ("/usr/lib/", "/System/", "@executable_path", "@loader_path", "@rpath/")


def _allowed_load_path(path: str) -> bool:
    """System and package-relative load paths. An absolute build path is not."""
    if type(path) is not str or not path or "\x00" in path or ".." in path.split("/"):
        return False
    if any(marker in path for marker in _RESEARCH_MARKERS):
        return False
    return path.startswith(_LOAD_PATH_PREFIXES)


def _macho_load_entries(data: bytes) -> list:
    """Return ``(command, path)`` for load commands that carry a path string."""
    _magic, _cpu, _subtype, _kind, count, size, _flags, _reserved = struct.unpack_from("<8I", data)
    end, cursor, entries = 32 + size, 32, []
    for _ in range(count):
        cmd, length = struct.unpack_from("<II", data, cursor)
        base = cmd & 0x7FFFFFFF
        if base in _LOAD_STRING_COMMANDS:
            offset = struct.unpack_from("<I", data, cursor + 8)[0]
            blob = data[cursor + offset:cursor + length]
            entries.append((base, blob.split(b"\0", 1)[0].decode("utf-8")))
        cursor += length
        if cursor > end:
            raise PackageError("external build path in native load command")
    return entries


def _reject_external_load_commands(data: bytes) -> None:
    """Refuse a Mach-O whose load commands name a path outside the package."""
    if len(data) < 32 or struct.unpack_from("<I", data)[0] != 0xFEEDFACF:
        return
    kind = struct.unpack_from("<I", data, 12)[0]
    # Dyld loads executables, dylibs, and bundles. A relocatable object is not one.
    if kind not in (2, 6, 8):
        return
    _validate_macho(data, filetypes=(kind,))
    for _cmd, path in _macho_load_entries(data):
        if not _allowed_load_path(path):
            raise PackageError("external build path in native load command")


def _refuse_external_native_loads(files: dict) -> None:
    for _path, (_mode, data) in files.items():
        if len(data) >= 4 and data[:4] == b"\xcf\xfa\xed\xfe":
            _reject_external_load_commands(data)


def _relative_library_name(cmd: int, path: str):
    if cmd not in _DEPENDENCY_COMMANDS:
        return None
    if not (path.startswith("@rpath/") or path.startswith("@loader_path/") or path.startswith("@executable_path/")):
        return None
    name = path.rsplit("/", 1)[-1]
    if Path(name).name != name or name in (".", "..") or not (name.endswith(".dylib") or name.endswith(".so")):
        raise PackageError("external build path in native load command")
    return name


def _staged_runtime_libraries(root: Path, receipt, modules: dict) -> dict:
    """Copy the package-relative libraries named by native load commands."""
    needed = []

    def add_from(data: bytes) -> None:
        for cmd, path in _macho_load_entries(data):
            name = _relative_library_name(cmd, path)
            if name is not None and name not in needed:
                needed.append(name)

    for path, (_mode, data) in modules.items():
        if path.startswith("src/") and data[:4] == b"\xcf\xfa\xed\xfe":
            add_from(data)
    declared = receipt.get("runtime_libraries", {})
    if not isinstance(declared, dict):
        raise PackageError("native runtime library differs")
    staged = {}
    index = 0
    while index < len(needed):
        name = needed[index]
        index += 1
        row = declared.get(name)
        if not isinstance(row, dict) or set(row) != {"size", "sha256"}:
            raise PackageError("native runtime library missing" if name not in declared else "native runtime library differs")
        data = _read_nofollow(root / name)
        if type(row["size"]) is not int or row["size"] != len(data) or row["sha256"] != hashlib.sha256(data).hexdigest():
            raise PackageError("native runtime library differs")
        _reject_external_load_commands(data)
        add_from(data)
        staged["src/" + name] = (0o755, data)
    if set(declared) != set(needed):
        raise PackageError("native runtime library differs")
    return staged


def _lane_scratch() -> Path:
    raw = os.environ.get("FIN_TMP")
    path = Path(raw) if raw else Path.cwd() / ".artifacts" / "fin" / "grmacpkg"
    path.mkdir(parents=True, exist_ok=True)
    resolved = path.resolve()
    text = str(resolved)
    if text == "/tmp" or text.startswith("/tmp/") or text.startswith("/private/tmp"):
        raise PackageError("python runtime staging refused a public temp directory")
    return resolved


def _scrub_runtime_text(data: bytes, toolchain: str) -> bytes:
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        return data
    if toolchain:
        text = text.replace(toolchain, "/opt/parallax/cpython-3.14.0")
    # The marker is split so the sealed source does not contain it.
    home_prefix = "/" + "Users/"
    text = re.sub(home_prefix + r"[^\s\"']+", "/opt/parallax", text)
    return text.encode("utf-8")


def _rewrite_external_loads(binary: Path, directory: Path) -> None:
    """Point non-system absolute loads at copies beside ``binary``."""
    pending = [binary]
    done = set()
    while pending:
        current = pending.pop()
        key = str(current.resolve())
        if key in done:
            continue
        done.add(key)
        changed = False
        for _attempt in range(64):
            data = current.read_bytes()
            kind = struct.unpack_from("<I", data, 12)[0]
            _validate_macho(data, filetypes=(kind,))
            bad = [(cmd, path) for cmd, path in _macho_load_entries(data) if not _allowed_load_path(path)]
            if not bad:
                break
            cmd, path = bad[0]
            if cmd == 0x1C:
                proc = subprocess.run(
                    ["install_name_tool", "-delete_rpath", path, str(current)],
                    check=False, capture_output=True,
                )
            elif cmd == 0xD:
                proc = subprocess.run(
                    ["install_name_tool", "-id", "@loader_path/" + Path(path).name, str(current)],
                    check=False, capture_output=True,
                )
            elif cmd in _DEPENDENCY_COMMANDS:
                source = Path(path)
                if source.is_symlink() or not source.is_file():
                    if not source.is_file():
                        raise PackageError("external build path in native load command")
                name = Path(path).name
                dest = directory / name
                if not dest.exists():
                    shutil.copyfile(source.resolve(), dest)
                    os.chmod(dest, 0o755)
                    pending.append(dest)
                proc = subprocess.run(
                    ["install_name_tool", "-change", path, "@loader_path/" + name, str(current)],
                    check=False, capture_output=True,
                )
            else:
                raise PackageError("external build path in native load command")
            if proc.returncode != 0:
                raise PackageError("external build path in native load command")
            changed = True
        else:
            raise PackageError("external build path in native load command")
        if changed:
            signed = subprocess.run(
                ["codesign", "--force", "--sign", "-", str(current)],
                check=False, capture_output=True,
            )
            if signed.returncode != 0:
                raise PackageError("external build path in native load command")
        _reject_external_load_commands(current.read_bytes())


def _cpython_runtime_files(python_bin: Path) -> dict:
    """Stage CPython, the Python dependency closure, and their native libraries.

    A synthetic interpreter with no ``lib/python3.14/os.py`` landmark contributes
    nothing. The qualified prefix's library is copied, scrubbed of the build
    path, and bound to ``@loader_path`` copies of libraries such as OpenSSL.
    """
    home = Path(python_bin).resolve().parent.parent
    stdlib = home / "lib" / "python3.14"
    landmark = stdlib / "os.py"
    if not landmark.is_file() or landmark.is_symlink():
        return {}
    encodings = stdlib / "encodings" / "__init__.py"
    if not encodings.is_file() or encodings.is_symlink():
        raise PackageError("python standard library is incomplete")
    work = _lane_scratch() / "stdlib-stage"
    if work.exists() or work.is_symlink():
        shutil.rmtree(work)
    target_root = work / "lib" / "python3.14"
    skip_dirs = {"site-" + "packages", "__pycache__", "test"}
    try:
        for dirpath, dirnames, filenames in os.walk(stdlib):
            dirnames[:] = [name for name in dirnames if name not in skip_dirs]
            current = Path(dirpath).resolve()
            rel_dir = current.relative_to(stdlib.resolve())
            if rel_dir.parts[:1] and rel_dir.parts[0] in skip_dirs:
                continue
            for name in filenames:
                if name.endswith(".pyc") or name == ".DS_Store":
                    continue
                source = Path(dirpath) / name
                if source.is_symlink() or not source.is_file():
                    raise PackageError("python standard library contains a symlink")
                dest = target_root / rel_dir / name
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(source, dest)
                os.chmod(dest, 0o755 if name.endswith(".so") else 0o644)
        site = stdlib / ("site-" + "packages")
        if site.is_dir():
            versions, paths = _python_runtime_dependencies(site)
            for source in paths:
                dest = target_root / source.relative_to(stdlib)
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(source, dest)
                os.chmod(dest, 0o644)
            (target_root / "python-dependencies.json").write_bytes(_json_bytes(versions))
        for binary in sorted(target_root.rglob("*")):
            if not binary.is_file():
                continue
            with binary.open("rb") as stream:
                magic = stream.read(4)
            if magic in (b"\xca\xfe\xba\xbe", b"\xbe\xba\xfe\xca", b"\xca\xfe\xba\xbf"):
                thin = binary.with_name(binary.name + ".arm64")
                proc = subprocess.run(["lipo", str(binary), "-thin", "arm64", "-output", str(thin)],
                                      check=False, capture_output=True)
                if proc.returncode != 0:
                    raise PackageError("python runtime dependency has wrong ABI")
                thin.replace(binary)
            elif magic != b"\xcf\xfa\xed\xfe":
                continue
            try:
                _rewrite_external_loads(binary, binary.parent)
            except PackageError as exc:
                raise PackageError("python runtime dependency native loads: " +
                                   binary.relative_to(target_root).as_posix() + ": " + str(exc)) from exc
        files = {}
        toolchain = str(home.resolve())
        for path in sorted(target_root.rglob("*")):
            if path.is_symlink():
                raise PackageError("python standard library contains a symlink")
            if not path.is_file():
                continue
            data = path.read_bytes()
            rel = "lib/python3.14/" + path.relative_to(target_root).as_posix()
            if data[:4] == b"\xcf\xfa\xed\xfe":
                _reject_external_load_commands(data)
                mode = 0o755
            else:
                data = _scrub_runtime_text(data, toolchain)
                mode = 0o644
                try:
                    text = data.decode("utf-8")
                except UnicodeDecodeError:
                    text = None
                if text is not None and any(marker in text for marker in _RESEARCH_MARKERS):
                    raise PackageError("research-tree path in " + rel)
            files[rel] = (mode, data)
        if "lib/python3.14/os.py" not in files or "lib/python3.14/encodings/__init__.py" not in files:
            raise PackageError("python standard library is incomplete")
        return files
    finally:
        if work.exists() or work.is_symlink():
            shutil.rmtree(work)


def _python_runtime_dependencies(site: Path) -> tuple[dict, list[Path]]:
    """Resolve the Mac supervisor/rank wheel closure without importing MLX.

    Distribution metadata supplies transitive requirements and file inventories.
    Build-only CMake/nanobind/pip trees and Linux-only optional kernels are not
    runtime dependencies. Every selected byte is subsequently in the manifest.
    """
    import importlib.metadata as metadata
    import csv
    import io
    from packaging.markers import default_environment
    from packaging.requirements import Requirement
    from packaging.utils import canonicalize_name
    from mesh.participant.backends.mlx_native.package import TOOLCHAIN

    installed = {}
    for dist in metadata.distributions(path=[str(site)]):
        name = dist.metadata.get("Name")
        if name:
            key = canonicalize_name(name)
            if key in installed:
                raise PackageError("python runtime dependency metadata is ambiguous")
            installed[key] = dist
    environment = default_environment()
    environment.update(python_version="3.14", python_full_version="3.14.0",
                       implementation_name="cpython", implementation_version="3.14.0",
                       platform_python_implementation="CPython", sys_platform="darwin",
                       platform_system="Darwin", platform_machine="arm64", os_name="posix", extra="")
    pending = [Requirement(name) for name in ("PyNaCl", "numpy", "torch", "mlx", "grpcio", "protobuf", "loguru")]
    selected, extras, paths = {}, {}, set()
    while pending:
        requirement = pending.pop()
        key = canonicalize_name(requirement.name)
        dist = installed.get(key)
        if dist is None or not dist.version or dist.version not in requirement.specifier:
            raise PackageError("python runtime dependency missing or wrong version: " + requirement.name)
        if key in TOOLCHAIN and dist.version != TOOLCHAIN[key]:
            raise PackageError("python runtime dependency differs from toolchain: " + requirement.name)
        wanted = set(requirement.extras) | {""}
        if key in selected and wanted <= extras[key]:
            continue
        selected[key] = dist
        extras.setdefault(key, set()).update(wanted)
        for raw in dist.requires or ():
            child = Requirement(raw)
            if child.marker is None or any(child.marker.evaluate(dict(environment, extra=extra)) for extra in extras[key]):
                pending.append(child)
        record = dist.read_text("RECORD")
        if not record:
            raise PackageError("python runtime dependency file inventory missing: " + requirement.name)
        # metadata.files silently drops missing files in some Python versions.
        for entry, _digest, _size in csv.reader(io.StringIO(record)):
            source = Path(dist.locate_file(entry))
            resolved = source.resolve()
            if site.resolve() not in resolved.parents:
                # Wheel entrypoint scripts are not imported by either launcher.
                if site.parent.parent.parent.resolve() not in resolved.parents:
                    raise PackageError("python runtime dependency outside prefix")
                continue
            if source.suffix == ".pyc" or "__pycache__" in source.parts:
                continue
            if source.is_symlink() or not source.is_file():
                raise PackageError("python runtime dependency file missing or symlink: " + requirement.name)
            paths.add(source)
    return {dist.metadata["Name"]: dist.version for key, dist in sorted(selected.items())}, sorted(paths)


def _native_build_files(root: Path, *, toolchain_prefix=None, python_bin=None, pxp2p_bin=None):
    """Bind all four MLX build outputs to their original source/dependency receipt.

    A receipt without ``qualification`` is structural readiness. ``cpu-native``
    re-hashes the toolchain prefix and requires the CPython 3.14 ABI.
    """
    from mesh.participant.backends.mlx_native.package import TOOLCHAIN
    raw = _read_nofollow(root / 'BUILD.json')
    receipt = _json_document(raw, 'BUILD.json')
    modules = {'_nax_direct_nn', '_nax_indexed_nn_join', '_nax_indexed_nt_lora_v1', '_deferred_seed'}
    outputs = receipt.get('outputs')
    qualification = receipt.get('qualification')
    if qualification not in (None, 'cpu-native'):
        raise PackageError('native build source/toolchain/output receipt differs')
    if (receipt.get('source') != _backend_source_digest().hex() or receipt.get('toolchain') != TOOLCHAIN
            or not isinstance(outputs, dict) or len(outputs) != 4):
        raise PackageError('native build source/toolchain/output receipt differs')
    dependencies = receipt.get('dependencies')
    if not isinstance(dependencies, dict) or set(dependencies) != {'mlx', 'nanobind', 'cmake', 'numpy', 'torch'}:
        raise PackageError('native dependency receipt missing')
    for name, dependency in dependencies.items():
        if (not isinstance(dependency, dict) or dependency.get('version') != TOOLCHAIN[name]
                or not isinstance(dependency.get('files'), list) or not dependency['files']):
            raise PackageError('native dependency receipt differs')
        for row in dependency['files']:
            if (not isinstance(row, list) or len(row) != 3 or type(row[0]) is not str
                    or Path(row[0]).is_absolute() or '..' in Path(row[0]).parts
                    or type(row[1]) is not int or row[1] < 0
                    or type(row[2]) is not str or re.fullmatch('[0-9a-f]{64}', row[2]) is None):
                raise PackageError('native dependency file identity differs')
    qualified = qualification == 'cpu-native'
    if qualified:
        _verify_qualified_identity(receipt, python_bin=python_bin, pxp2p_bin=pxp2p_bin)
        if toolchain_prefix is None:
            raise PackageError('native dependency receipt missing')
        _verify_dependency_tree(Path(toolchain_prefix), dependencies)
    files, found = {}, set()
    for filename, digest in outputs.items():
        if (type(filename) is not str or Path(filename).name != filename or not filename.endswith('.so')
                or filename.split('.')[0] not in modules or filename.split('.')[0] in found):
            raise PackageError('native module names differ')
        found.add(filename.split('.')[0])
        data = _read_nofollow(root / filename)
        if hashlib.sha256(data).hexdigest() != digest:
            raise PackageError('native module content differs')
        _validate_macho(data, filetypes=(6, 8))
        _reject_external_load_commands(data)
        if qualified:
            if not filename.endswith('.cpython-314-darwin.so'):
                raise PackageError('wrong ABI')
            _require_macos_deployment(data)
        files['src/' + filename] = (0o755, data)
    if found != modules:
        raise PackageError('native modules incomplete')
    files.update(_staged_runtime_libraries(root, receipt, files))
    files.update(_staged_metal_assets(root, receipt))
    files['native-build.json'] = (0o644, raw)
    _assert_clean(files)
    return files, ('qualified-cpu' if qualified else 'staged-structural-only')


def _staged_metal_assets(root: Path, receipt) -> dict:
    # Older cpu-only receipts did not qualify GPU evaluation. They remain
    # readable; the full hardware smoke independently requires this inventory.
    declared = receipt.get('runtime_assets')
    if declared is None:
        return {}
    if not isinstance(declared, dict) or set(declared) != {'mlx.metallib'}:
        raise PackageError('native Metal asset inventory differs')
    row = declared['mlx.metallib']
    data = _read_nofollow(root / 'mlx.metallib')
    if (not isinstance(row, dict) or set(row) != {'size', 'sha256'}
            or type(row['size']) is not int or row['size'] <= 0 or row['size'] != len(data)
            or row['sha256'] != hashlib.sha256(data).hexdigest()
            or not data.startswith(b'MTLB')):
        raise PackageError('native Metal asset content differs')
    return {'src/mlx.metallib': (0o644, data)}


def _verify_qualified_identity(receipt, *, python_bin, pxp2p_bin) -> None:
    python = receipt.get('python')
    pxp2p = receipt.get('pxp2p')
    if not isinstance(python, dict) or not isinstance(pxp2p, dict):
        raise PackageError('wrong ABI')
    if python.get('version') != '3.14.0' or python.get('abi') != 'cpython-314':
        raise PackageError('wrong ABI')
    _require_bound_binary(python_bin, python, label='python')
    _require_bound_binary(pxp2p_bin, pxp2p, label='pxp2p')


def _require_bound_binary(path, row, *, label: str) -> None:
    if path is None:
        raise PackageError('wrong ABI')
    data = _arm64_binary(Path(path), label=label)
    if row.get('size') != len(data) or row.get('sha256') != hashlib.sha256(data).hexdigest():
        raise PackageError('wrong ABI')


def _verify_dependency_tree(prefix: Path, dependencies: dict) -> None:
    root = _private_path(prefix, label='toolchain')
    for dependency in dependencies.values():
        for rel, size, digest in dependency['files']:
            path = root / rel
            try:
                if root not in path.resolve().parents:
                    raise PackageError('native dependency receipt differs')
                data = _read_nofollow(path)
            except PackageError as exc:
                raise PackageError('native dependency receipt differs') from exc
            if len(data) != size or hashlib.sha256(data).hexdigest() != digest:
                raise PackageError('native dependency receipt differs')


def _require_macos_deployment(data: bytes) -> None:
    """The qualified module must be a macOS 27.0 thin arm64 image."""
    platform, major, minor, patch = _macho_deployment(data)
    if platform != 1 or (major, minor, patch) != (27, 0, 0):
        raise PackageError('wrong ABI')


def _macho_deployment(data: bytes):
    _magic, _cpu, _subtype, _kind, count, size, _flags, _reserved = struct.unpack_from('<8I', data)
    end, cursor, found = 32 + size, 32, None
    for _ in range(count):
        cmd, length = struct.unpack_from('<II', data, cursor)
        if (cmd & 0x7FFFFFFF) == 0x32:
            platform, minos, _sdk, ntools = struct.unpack_from('<4I', data, cursor + 8)
            if found is not None or length != 24 + 8 * ntools:
                raise PackageError('wrong ABI')
            found = (platform, minos >> 16, (minos >> 8) & 0xFF, minos & 0xFF)
        cursor += length
        if cursor > end:
            raise PackageError('wrong ABI')
    if found is None:
        raise PackageError('wrong ABI')
    return found


def _frozen_config_bytes() -> bytes:
    path = _repo(None) / 'mesh' / 'participant' / 'backends' / 'mlx_native' / 'frozen_config.json'
    return _read_nofollow(path)


def _validate_macho(data: bytes, *, filetypes=(2,)) -> None:
    """Validate a thin ARM64 executable and all supported load-command ranges.

    Unknown commands refuse: accepting their unparsed offsets would conceal
    truncated binaries. This is structural validation, not code signing or H04.
    """
    def refuse():
        raise PackageError("wrong architecture or corrupt Mach-O load bounds")

    def region(offset, size):
        if offset > len(data) or size > len(data) - offset:
            refuse()

    if len(data) < 32:
        refuse()
    magic, cpu, subtype, kind, count, size, _flags, reserved = struct.unpack_from("<8I", data)
    if (magic != 0xFEEDFACF or cpu != _CPU_ARM64 or subtype & 0xFFFFFF not in (0, 1, 2)
            or kind not in filetypes or reserved or not count or count > size // 8):
        refuse()
    region(32, size)
    end, cursor = 32 + size, 32
    executable, entries = [], []
    for _ in range(count):
        if cursor + 8 > end:
            refuse()
        cmd, length = struct.unpack_from("<II", data, cursor)
        if length < 8 or length % 8 or length > end - cursor:
            refuse()
        base = cmd & 0x7FFFFFFF
        if base == 0x19:  # segment_command_64 and section_64
            if length < 72:
                refuse()
            vmaddr, vmsize, off, extent, maximum, protection, sections, _ = struct.unpack_from("<4Q4I", data, cursor + 24)
            if (length != 72 + 80 * sections or extent > vmsize or protection & ~maximum
                    or vmaddr + vmsize > 2**64):
                refuse()
            region(off, extent)
            if protection & 4 and extent:
                executable.append((off, off + extent))
            for index in range(sections):
                section = cursor + 72 + 80 * index
                addr, amount, fileoff, align, reloc, nreloc, flags = struct.unpack_from("<2Q5I", data, section + 32)
                if addr < vmaddr or amount > vmsize or addr - vmaddr > vmsize - amount or align > 63:
                    refuse()
                if flags & 0xFF not in (1, 0xC, 0x12):  # zero-fill sections have no file bytes
                    region(fileoff, amount)
                    if fileoff < off or amount > extent or fileoff - off > extent - amount:
                        refuse()
                region(reloc, nreloc * 8)
        elif base == 0x28:  # LC_MAIN
            if length != 24:
                refuse()
            entries.append(struct.unpack_from("<Q", data, cursor + 8)[0])
        elif base == 0x2:  # LC_SYMTAB
            if length != 24:
                refuse()
            symbols, nsyms, strings, nstrings = struct.unpack_from("<4I", data, cursor + 8)
            region(symbols, nsyms * 16)
            region(strings, nstrings)
        elif base == 0xB:  # LC_DYSYMTAB
            if length != 80:
                refuse()
            values = struct.unpack_from("<18I", data, cursor + 8)
            for index, width in ((6, 8), (8, 56), (10, 4), (12, 4), (14, 8), (16, 8)):
                region(values[index], values[index + 1] * width)
        elif base == 0x22:  # LC_DYLD_INFO[_ONLY]
            if length != 48:
                refuse()
            values = struct.unpack_from("<10I", data, cursor + 8)
            for index in range(0, 10, 2):
                region(values[index], values[index + 1])
        elif base in (0x1D, 0x1E, 0x26, 0x29, 0x2B, 0x2E, 0x33, 0x34, 0x36):
            if length != 16:
                refuse()
            region(*struct.unpack_from("<2I", data, cursor + 8))
        elif base in (0xC, 0xD, 0x18, 0x1F, 0x20, 0x23, 0xE, 0xF, 0x1C, 0x27):
            minimum = 24 if base in (0xC, 0xD, 0x18, 0x1F, 0x20, 0x23) else 12
            if length < minimum:
                refuse()
            string = struct.unpack_from("<I", data, cursor + 8)[0]
            if not minimum <= string < length or b"\0" not in data[cursor + string:cursor + length]:
                refuse()
        elif base == 0x32:  # LC_BUILD_VERSION
            if (length < 24 or struct.unpack_from('<I', data, cursor + 8)[0] != 1
                    or length != 24 + 8 * struct.unpack_from("<I", data, cursor + 20)[0]):
                refuse()
        elif base in (0x1B, 0x24, 0x2A):
            if length != (24 if base == 0x1B else 16):
                refuse()
        else:
            refuse()
        cursor += length
    if (cursor != end or (kind == 2 and (len(entries) != 1 or entries[0] < end
            or not any(lo <= entries[0] < hi for lo, hi in executable))) or (kind != 2 and entries)):
        refuse()


def _refuse_venv(path: Path) -> None:
    resolved = Path(path).resolve()
    parts = set(resolved.parts)
    if ".venv" in parts or "venv" in parts or "site-" + "packages" in parts:
        raise PackageError("refusing to copy a private virtualenv")
    for parent in resolved.parents:
        if (parent / ("pyvenv" + ".cfg")).is_file():
            raise PackageError("refusing to copy a private virtualenv")


def _classify_clock(reader, *, image_class):
    from mesh.node_supervisor.self_check import ClockStatus, system_clock_status
    from mesh.node_supervisor.seams import DEFAULT_TIMING_MS

    raw = system_clock_status() if reader is None else reader()
    if not isinstance(raw, ClockStatus):
        raise PackageError("refusing clock measurement")
    offset = raw.offset_ms
    if type(offset) is bool or (offset is not None and type(offset) not in (int, float)):
        raise PackageError("refusing clock measurement")
    if offset is not None:
        value = float(offset)
        if value != value or value in (float("inf"), float("-inf")):
            raise PackageError("refusing clock measurement")
        if abs(value) > (DEFAULT_TIMING_MS["max_skew"] / 2.0):
            raise PackageError("refusing clock measurement")
    if raw.synchronized is True and (raw.source or "") not in _CLOCK_SOURCES:
        raise PackageError("refusing clock measurement")
    status = measure_clock(lambda: raw)
    error = status.error or ""
    qualified_source = status.source in _CLOCK_SOURCES
    # Exact collapse from a non-finite or boolean offset. An aggregate host
    # status keeps source "unavailable" and a longer error string, including
    # a nested tool that said "invalid", and stays incomplete.
    if error == "invalid offset measurement":
        raise PackageError("refusing clock measurement")
    if qualified_source and ("invalid" in error or "nonfinite" in error):
        raise PackageError("refusing clock measurement")
    if status.synchronized is True and not qualified_source:
        raise PackageError("refusing clock measurement")
    if qualified_source and status.synchronized is True and status.offset_ms is not None and not error:
        from mesh.node_supervisor.self_check import clock_within_bound

        if not clock_within_bound(status, DEFAULT_TIMING_MS["max_skew"]):
            raise PackageError("refusing clock measurement")
        return status, "qualified"
    if image_class == "sim":
        return status, "recorded"
    return status, "unavailable"


def _prepare_volume(volume: Path) -> None:
    volume.mkdir(parents=True, exist_ok=True)
    os.chmod(volume, 0o700)
    from mesh.identity.keys import NodeIdentity

    try:
        identity = NodeIdentity.start(volume)
    except PermissionError as exc:
        raise PackageError("world-readable node key") from exc
    generation = int(identity.launch_generation)
    del identity
    if generation < 1:
        raise PackageError("missing launch generation")
    require_private_key(volume / "node.key")
    for folder in ("optimizer", "checkpoint"):
        path = volume / "state" / folder
        path.mkdir(parents=True, exist_ok=True)
        os.chmod(volume / "state", 0o700)
        os.chmod(path, 0o700)


def _install_trust(trust: Path, root_pub: bytes, crl: bytes) -> None:
    if trust.exists():
        raise PackageError("trust directory already exists")
    trust.mkdir(parents=True)
    os.chmod(trust, 0o755)
    _write_bytes(trust / "root.pub", root_pub, 0o444)
    _write_bytes(trust / "crl.cbor", crl, 0o444)
    os.chmod(trust, 0o555)
    require_trust(trust)


def _install_trust_if_needed(trust: Path, root_pub: bytes, crl: bytes) -> None:
    if not trust.exists():
        _install_trust(trust, root_pub, crl)
        return
    require_trust(trust)
    if _read_nofollow(trust / "root.pub") != root_pub or _read_nofollow(trust / "crl.cbor") != crl:
        raise PackageError("trust material changed")


def _check_public_bytes(root_pub: bytes, crl: bytes) -> None:
    if type(root_pub) is not bytes or len(root_pub) != 32:
        raise PackageError("trust root must be 32 bytes")
    if type(crl) is not bytes or not crl:
        raise PackageError("trust CRL is missing")
    if any(marker in root_pub or marker in crl for marker in _SECRET_MARKERS):
        raise PackageError("trust material contains a private key")


def _receipt(built, volume, trust, image_class, clock_status, clock_class, *, generation, previous=None) -> dict:
    status = "INSTALLED" if clock_class in {"qualified", "recorded"} else "INCOMPLETE"
    receipt = {
        "v": 1,
        "status": status,
        "acceptance": "INCOMPLETE",
        "hardware_pass": False,
        "launchd_enabled": False,
        "native_execution": "unbound",
        "class_id": CLASS_ID,
        "image_class": image_class,
        "generation": generation,
        "package_sha256": built["package_digest"].hex(),
        "source_staging_sha256": built["source_digest"].hex(),
        "content_sha256": built["content_sha256"].hex(),
        "mode_sha256": built["mode_sha256"].hex(),
        "dependency_sha256": built["dependency_sha256"].hex(),
        "launch_generation": int((volume / "launch_generation").read_text()),
        "clock_class": clock_class,
        "clock_qualified": clock_class == "qualified",
        "clock_source": clock_status.source,
        "clock_offset_ms": None if clock_status.offset_ms is None else clock_status.offset_ms,
        "trust_root_sha256": hashlib.sha256(_read_nofollow(trust / "root.pub")).hexdigest(),
        "trust_crl_sha256": hashlib.sha256(_read_nofollow(trust / "crl.cbor")).hexdigest(),
        "owner_eligible": False,
    }
    if previous is not None:
        receipt["previous_package_sha256"] = previous
    return receipt


def _snapshot(prefix: Path, volume: Path, receipt: dict) -> None:
    snap = volume / "package-snapshots" / str(receipt["generation"])
    if snap.exists() or snap.is_symlink():
        if snap.is_symlink() or not snap.is_dir():
            raise PackageError("package snapshot already exists")
        if _read_nofollow(prefix / "package-manifest.cbor") != _read_nofollow(snap / "package-manifest.cbor"):
            raise PackageError("package snapshot already exists")
        _snapshot_preflight(snap, expected_digest=receipt["package_sha256"], generation=receipt["generation"])
        return
    snap.mkdir(parents=True)
    os.chmod(volume / "package-snapshots", 0o700)
    os.chmod(snap, 0o700)
    payload = snap / "payload"
    payload.mkdir()
    os.chmod(payload, 0o700)
    for rel in _payload_paths(prefix):
        _write_bytes(payload / rel, _read_nofollow(prefix / rel), stat.S_IMODE((prefix / rel).lstat().st_mode))
    for name in ("package-manifest.cbor", "source-manifest.cbor", "install-receipt.json"):
        _write_bytes(snap / name, _read_nofollow(prefix / name), 0o644)
    plist = prefix / "launchd" / "participant.plist"
    if plist.is_symlink():
        raise PackageError("plist refuses a symlink")
    if plist.is_file():
        _write_bytes(snap / "participant.plist", _read_nofollow(plist), 0o644)
    _write_bytes(snap / "launch_generation.txt", (volume / "launch_generation").read_bytes(), 0o600)
    controls = ["package-manifest.cbor", "source-manifest.cbor", "install-receipt.json", "launch_generation.txt"]
    if plist.is_file():
        controls.append("participant.plist")
    index = {name: hashlib.sha256(_read_nofollow(snap / name)).hexdigest() for name in controls}
    _write_bytes(snap / "snapshot-manifest.json", _json_bytes(index), 0o600)
    _snapshot_preflight(snap, expected_digest=receipt["package_sha256"], generation=receipt["generation"])


def _verify_receipt(doc, receipt, source: bytes) -> None:
    if (hashlib.sha256(source).hexdigest() != receipt["source_staging_sha256"]
            or doc.get("source_staging_sha256") != bytes.fromhex(receipt["source_staging_sha256"])
            or doc.get("image_class") != receipt["image_class"]):
        raise PackageError("corrupt package receipt")
    for field in ("content_sha256", "mode_sha256", "dependency_sha256"):
        if doc.get(field) != bytes.fromhex(receipt[field]):
            raise PackageError("corrupt package receipt")


def _snapshot_preflight(snap, *, expected_digest, generation):
    """Read and verify the entire restore input before touching its destination."""
    if not expected_digest or snap.is_symlink() or not snap.is_dir():
        raise PackageError("corrupt package snapshot")
    try:
        receipt = _load_receipt(snap)
        index = json.loads(_read_nofollow(snap / "snapshot-manifest.json"))
        required = {"package-manifest.cbor", "source-manifest.cbor", "install-receipt.json", "launch_generation.txt"}
        if not isinstance(index, dict) or set(index) not in (required, required | {"participant.plist"}):
            raise PackageError("corrupt package snapshot")
        controls = {name: _read_nofollow(snap / name) for name in index}
        if any(hashlib.sha256(data).hexdigest() != index[name] for name, data in controls.items()):
            raise PackageError("corrupt package snapshot receipt or control file")
        if receipt["package_sha256"] != expected_digest or receipt["generation"] != generation:
            raise PackageError("corrupt package snapshot receipt")
        doc, files = _verify_tree(snap / "payload", controls["package-manifest.cbor"],
                                  receipt_digest=bytes.fromhex(receipt["package_sha256"]))
        _verify_receipt(doc, receipt, controls["source-manifest.cbor"])
        if int(controls["launch_generation.txt"]) < 1:
            raise PackageError("corrupt package snapshot generation")
        plist = controls.get("participant.plist")
        if plist is not None:
            parsed = plistlib.loads(plist)
            if (not isinstance(parsed, dict)
                    or parsed.get("EnvironmentVariables", {}).get("PARALLAX_PACKAGE_DIGEST") != "sha256:" + expected_digest):
                raise PackageError("corrupt package snapshot plist")
        elif (snap / "participant.plist").exists() or (snap / "participant.plist").is_symlink():
            raise PackageError("unbound package snapshot plist")
        return files, controls, plist
    except (OSError, ValueError, TypeError, KeyError, plistlib.InvalidFileException) as exc:
        raise PackageError("corrupt package snapshot") from exc


def _replace_payload(prefix: Path, built: dict) -> None:
    old = set(_payload_paths(prefix))
    new = set(built["installed_files"])
    for rel, (mode, data) in built["installed_files"].items():
        _write_bytes(prefix / rel, data, mode)
    for rel in old - new:
        (prefix / rel).unlink()
    _write_bytes(prefix / "package-manifest.cbor", built["package_bytes"], 0o644)
    _write_bytes(prefix / "source-manifest.cbor", built["source_bytes"], 0o644)


def _payload_paths(prefix: Path):
    from mesh.wire import cbor

    doc = cbor.decode(_read_nofollow(prefix / "package-manifest.cbor"))
    return [_safe_rel(row["path"]).as_posix() for row in doc["files"]]


def _installed_digests(prefix: Path, volume: Path) -> set:
    found = {_load_receipt(prefix)["package_sha256"]}
    root = volume / "package-snapshots"
    if not root.is_dir() or root.is_symlink():
        return found
    for child in root.iterdir():
        receipt = child / "install-receipt.json"
        if not receipt.is_file() or receipt.is_symlink():
            continue
        try:
            body = json.loads(_read_nofollow(receipt))
        except (OSError, json.JSONDecodeError, PackageError):
            continue
        digest = body.get("package_sha256", "")
        if type(digest) is str and len(digest) == 64:
            found.add(digest)
    return found


def _verify_tree(root: Path, manifest: bytes, *, receipt_digest=None):
    from mesh.wire import cbor

    try:
        doc = cbor.decode(manifest)
    except Exception as exc:
        raise PackageError("corrupt package manifest") from exc
    files = {}
    for row in doc["files"]:
        rel = _safe_rel(row["path"])
        path = root / rel
        if not path.is_file() or path.is_symlink():
            raise PackageError("missing package file " + rel.as_posix())
        if root.resolve() not in path.resolve().parents:
            raise PackageError("package path escapes its prefix")
        data = _read_nofollow(path)
        if hashlib.sha256(data).digest() != row["sha256"] or len(data) != row["size"]:
            raise PackageError("corrupt package file " + rel.as_posix())
        if stat.S_IMODE(path.lstat().st_mode) != row["mode"]:
            raise PackageError("package file mode changed " + rel.as_posix())
        files[rel.as_posix()] = (row["mode"], data)
    rebuilt = _installed_bytes(doc, files)
    if rebuilt != manifest:
        raise PackageError("corrupt package manifest")
    if receipt_digest is not None and hashlib.sha256(manifest).digest() != receipt_digest:
        raise PackageError("corrupt package receipt")
    return doc, files


def _safe_rel(rel) -> Path:
    if type(rel) is not str or not rel or "\\" in rel or rel.startswith("/"):
        raise PackageError("package path escapes its prefix")
    path = Path(rel)
    if path.is_absolute() or ".." in path.parts:
        raise PackageError("package path escapes its prefix")
    return path


def _reject_sequence_regression(source: Path, dest: Path) -> None:
    if not (dest / "node.seq").is_file() or (dest / "node.seq").is_symlink():
        return
    src_peer, src_last, src_runs = _identity_counters(source)
    dst_peer, dst_last, dst_runs = _identity_counters(dest)
    if src_peer != dst_peer or src_last < dst_last:
        raise PackageError("refusing sequence replay")
    for key, value in dst_runs.items():
        if key not in src_runs or src_runs[key] < value:
            raise PackageError("refusing sequence replay")


def _identity_counters(volume: Path):
    from mesh.wire import cbor

    try:
        seq = cbor.decode(_read_nofollow(volume / "node.seq"))
        join = cbor.decode(_read_nofollow(volume / "join.seq"))
        last = seq["last_seq"]
        runs = join["sequences"]
        peer = seq["peer_id"]
        if peer != join["peer_id"] or type(last) is not int or not isinstance(runs, dict):
            raise ValueError
        if any(type(value) is not int for value in runs.values()):
            raise ValueError
    except (OSError, ValueError, KeyError, TypeError, PackageError) as exc:
        raise PackageError("refusing sequence replay") from exc
    return peer, last, runs


def _reject_floor_regression(dest: Path, src_files: dict) -> None:
    """Refuse a source snapshot that would erase dest anti-rollback floors."""
    dest_names = _persisted_names(dest)
    participant = "dyn/participant_floor.json"
    if participant in dest_names:
        dest_path = dest / participant
        if dest_path.is_symlink():
            raise PackageError("symlink in state")
        if participant not in src_files:
            raise PackageError("refusing state downgrade")
        dst_floors = _participant_floor_map(_read_nofollow(dest_path))
        src_floors = _participant_floor_map(src_files[participant])
        for genesis, floor in dst_floors.items():
            if genesis not in src_floors or src_floors[genesis] < floor:
                raise PackageError("refusing state downgrade")
    head = "dyn/head_floor.json"
    if head not in dest_names:
        return
    dest_path = dest / head
    if dest_path.is_symlink():
        raise PackageError("symlink in state")
    if head not in src_files:
        raise PackageError("refusing state downgrade")
    dst_data = _read_nofollow(dest_path)
    src_data = src_files[head]
    if _head_floor_regresses(src_data, dst_data):
        raise PackageError("refusing state downgrade")
    if _head_floor_advances(src_data, dst_data):
        return
    for name in dest_names:
        if name.startswith("dyn/closure/") and name not in src_files:
            raise PackageError("refusing state downgrade")


def _preflight_head_closure(src_files: dict) -> None:
    """Check restart bytes before writes or no-op; HeadKeeper verifies external trust on restart."""
    from mesh.control import schema
    from mesh.wire import envelope, ids
    from mesh.wire.status import DynError

    path = "dyn/head_floor.json"
    if path not in src_files:
        return
    try:
        floor = _head_floor_value(src_files[path])
        if floor is None:
            return
        if floor[0] != "r":
            raise ValueError("head floor must identify its restart envelope")

        def document(cid, record, descriptor):
            if not ids.is_cid(cid):
                raise ValueError("invalid closure CID")
            raw = src_files.get("dyn/closure/" + cid.hex())
            if raw is None or ids.cid(raw) != cid:
                raise ValueError("missing or corrupt restart closure")
            opened = envelope.open_envelope(raw, max_size=envelope.envelope_limit(record))
            return opened, descriptor.decode(opened["body"])

        head_cid = bytes.fromhex(json.loads(src_files[path])["floor"]["head_cid"])
        opened, head = document(head_cid, "control-head", schema.CONTROL_HEAD)
        if (head["run_genesis_id"], head["lineage_id"], head["lineage_generation"], head["seq"]) != floor[1:]:
            raise ValueError("head differs from its floor")
        if opened["signer_key_id"] != head["signer_key_id"]:
            raise ValueError("head signer differs from its envelope")
        _, crl = document(head["crl_cid"], "crl", schema.CRL_DOC)
        if schema.binding_of(crl) != schema.binding_of(head):
            raise ValueError("CRL differs from its head context")
    except (KeyError, TypeError, ValueError, DynError, PackageError) as exc:
        raise PackageError("refusing state downgrade: invalid head restart closure") from exc


def _participant_floor_map(data: bytes) -> dict:
    try:
        doc = json.loads(data)
    except (UnicodeError, ValueError) as exc:
        raise PackageError("refusing state downgrade") from exc
    if not isinstance(doc, dict):
        raise PackageError("refusing state downgrade")
    floors = {}
    for key, value in doc.items():
        if type(value) is not int or value < 0:
            raise PackageError("refusing state downgrade")
        floors[str(key)] = value
    return floors


def _head_floor_value(data: bytes):
    try:
        doc = json.loads(data)
    except (UnicodeError, ValueError) as exc:
        raise PackageError("refusing state downgrade") from exc
    if not isinstance(doc, dict):
        raise PackageError("refusing state downgrade")
    floor = doc.get("floor")
    if floor is None:
        return None
    if type(floor) is int and floor >= 0:
        return ("n", floor)
    if isinstance(floor, dict):
        seq = floor.get("seq")
        generation = floor.get("generation")
        if type(seq) is int and type(generation) is int and seq >= 0 and generation >= 0:
            return (
                "r",
                str(floor.get("run_genesis_id", "")),
                str(floor.get("lineage_id", "")),
                generation,
                seq,
            )
    raise PackageError("refusing state downgrade")


def _head_floor_regresses(src_data: bytes, dst_data: bytes) -> bool:
    src = _head_floor_value(src_data)
    dst = _head_floor_value(dst_data)
    if _head_rule5_regresses(src_data, dst_data, src):
        return True
    if dst is None:
        return False
    if src is None or src[0] != dst[0]:
        return True
    if src[0] == "n":
        return src[1] < dst[1]
    if src[1] != dst[1] or src[2] != dst[2]:
        return True
    if src == dst:
        try:
            if bytes.fromhex(json.loads(src_data)["floor"]["head_cid"]) != bytes.fromhex(
                json.loads(dst_data)["floor"]["head_cid"]
            ):
                return True
        except (KeyError, TypeError, ValueError) as exc:
            raise PackageError("refusing state downgrade") from exc
    return src[3] < dst[3] or src[4] < dst[4]


def _head_rule5_regresses(src_data: bytes, dst_data: bytes, src_floor) -> bool:
    from mesh.control import schema
    from mesh.control.heads import OBSERVED_HISTORY
    from mesh.wire import envelope
    from mesh.wire.status import DynError

    def records(data):
        doc = json.loads(data)
        disqualified = {bytes.fromhex(cid) for cid in doc.get("disqualified", [])}
        evidence = {(bytes.fromhex(a), bytes.fromhex(b)) for a, b in doc.get("evidence", [])}
        observed = {bytes.fromhex(env) for env in doc.get("adopted_envs", []) + doc.get("observed_envs", [])}
        observed.update(env for pair in evidence for env in pair if env)
        return disqualified, evidence, observed

    try:
        src_cids, src_evidence, src_observed = records(src_data)
        dst_cids, dst_evidence, dst_observed = records(dst_data)
        if not dst_cids <= src_cids or not dst_evidence <= src_evidence:
            return True
        for env in dst_observed - src_observed:
            head = schema.CONTROL_HEAD.decode(envelope.open_envelope(env)["body"])
            # Match HeadAcceptor's bounded ordinary observation history. Evidence never expires.
            if src_floor is not None and src_floor[0] == "r" and head["lineage_id"] == src_floor[2] \
                    and head["seq"] < src_floor[4] - OBSERVED_HISTORY:
                continue
            return True
    except (KeyError, TypeError, ValueError, DynError) as exc:
        raise PackageError("refusing state downgrade") from exc
    return False


def _head_floor_advances(src_data: bytes, dst_data: bytes) -> bool:
    src = _head_floor_value(src_data)
    dst = _head_floor_value(dst_data)
    if src is None or dst is None or src[0] != dst[0]:
        return False
    if src[0] == "n":
        return src[1] > dst[1]
    if src[1] != dst[1] or src[2] != dst[2]:
        return False
    return src[3] >= dst[3] and src[4] >= dst[4] and (src[3] > dst[3] or src[4] > dst[4])


def _reject_bootstrap(bootstrap):
    from mesh.node_supervisor.seams import parse_bootstrap
    from mesh.node_supervisor.status_codes import ConfigError

    try:
        return parse_bootstrap(bootstrap)
    except ConfigError as exc:
        raise PackageError("invalid bootstrap") from exc


def _bound_interpreter(prefix, python=None) -> str:
    if python:
        return str(python)
    staged = Path(prefix) / "bin" / "python3"
    if staged.is_symlink():
        raise PackageError("python refuses a symlink")
    if staged.is_file():
        return str(staged)
    return sys.executable


def _plist_bytes(prefix, built, bootstrap, volume, trust, image_class) -> bytes:
    """Lint the launch plist in a private sibling before the live prefix changes."""
    if "bin/python3" in built["installed_files"]:
        interpreter = str(Path(prefix) / "bin" / "python3")
    else:
        interpreter = sys.executable
    bind_pythonhome = "lib/python3.14/os.py" in built["installed_files"]
    prep = Path(prefix).with_name(Path(prefix).name + ".plist-prep")
    if prep.exists() or prep.is_symlink():
        raise PackageError("staging directory already exists")
    try:
        prep.mkdir(parents=True)
        os.chmod(prep, 0o700)
        target = prep / "participant.plist"
        write_plist(
            target,
            bootstrap=bootstrap,
            volume=volume,
            trust_dir=trust,
            prefix=prefix,
            package_digest=built["package_digest"],
            image_class=image_class,
            python=interpreter,
            bind_pythonhome=bind_pythonhome,
        )
        lint_plist(target)
        return _read_nofollow(target)
    finally:
        _discard_tree(prep)


def _restore_snapshot(prefix: Path, volume: Path, generation: int, extra_rels, *, expected_digest=None) -> None:
    """Put the previous payload and receipt back. The live tree is not verified first."""
    snap = volume / "package-snapshots" / str(generation)
    files, controls, plist = _snapshot_preflight(snap, expected_digest=expected_digest, generation=generation)
    rels = set(files)
    protected = {
        "package-manifest.cbor",
        "source-manifest.cbor",
        "install-receipt.json",
        "launchd/participant.plist",
    }
    for rel in sorted(set(extra_rels) - rels - protected, key=len, reverse=True):
        target = prefix / _safe_rel(rel)
        if target.is_symlink() or target.is_file():
            target.unlink()
    for rel, (mode, data) in files.items():
        _write_bytes(prefix / rel, data, mode)
    for name in ("package-manifest.cbor", "source-manifest.cbor", "install-receipt.json"):
        _write_bytes(prefix / name, controls[name], 0o644)
    if plist is not None:
        _write_bytes(prefix / "launchd" / "participant.plist", plist, 0o644)
    verify_prefix(prefix)


def _load_receipt(prefix) -> dict:
    try:
        receipt = json.loads(_read_nofollow(Path(prefix) / "install-receipt.json"))
    except (OSError, json.JSONDecodeError) as exc:
        raise PackageError("missing package receipt") from exc
    if (not isinstance(receipt, dict) or receipt.get("class_id") != CLASS_ID
            or type(receipt.get("generation")) is not int or receipt["generation"] < 1
            or receipt.get("image_class") not in ("prod", "sim")
            or any(type(receipt.get(field)) is not str or re.fullmatch(r"[0-9a-f]{64}", receipt[field]) is None
                   for field in ("package_sha256", "source_staging_sha256", "content_sha256", "mode_sha256", "dependency_sha256"))):
        raise PackageError("corrupt package receipt")
    return receipt


def _json_bytes(payload) -> bytes:
    return (json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode("utf-8")


def _generation(volume: Path) -> int:
    try:
        text = _read_nofollow(volume / "launch_generation").decode("ascii")
        value = int(text)
    except (OSError, UnicodeError, ValueError) as exc:
        raise PackageError("corrupt launch generation") from exc
    if text != str(value) or value < 0:
        raise PackageError("corrupt launch generation")
    return value


def _incarnation_bytes(data: bytes) -> int:
    try:
        text = data.decode("ascii").strip()
        value = int(text)
    except (UnicodeError, ValueError) as exc:
        raise PackageError("corrupt incarnation") from exc
    if value < 1:
        raise PackageError("corrupt incarnation")
    return value


def _reject_incarnation(source: Path, dest: Path) -> None:
    src_inc = source / "state" / "incarnation"
    dst_inc = dest / "state" / "incarnation"
    if src_inc.is_symlink() or dst_inc.is_symlink():
        raise PackageError("symlink in state")
    if not src_inc.exists() or not dst_inc.exists():
        return
    src_bytes = _read_nofollow(src_inc)
    dst_bytes = _read_nofollow(dst_inc)
    src_n = _incarnation_bytes(src_bytes)
    dst_n = _incarnation_bytes(dst_bytes)
    if src_n < dst_n:
        raise PackageError("refusing state downgrade")
    if src_n == dst_n and src_bytes != dst_bytes:
        raise PackageError("refusing sequence replay")


def _incarnation_advances(source: Path, dest: Path) -> bool:
    src_inc = source / "state" / "incarnation"
    dst_inc = dest / "state" / "incarnation"
    if src_inc.is_symlink() or not src_inc.is_file():
        return False
    if not dst_inc.exists():
        return True
    return _incarnation_bytes(_read_nofollow(src_inc)) > _incarnation_bytes(_read_nofollow(dst_inc))


def _persisted_map(volume: Path, *, private: bool) -> dict:
    found = {}
    for path, rel in _iter_persisted(volume):
        found[rel] = _read_state_file(path, private=private)
    for name in _IDENTITY:
        if name not in found:
            raise PackageError(name + " is missing or is not a regular file")
    return found


def _persisted_names(volume: Path) -> set:
    names = set()
    for path, rel in _iter_persisted(volume):
        names.add(rel)
        del path
    return names


def _iter_persisted(volume: Path):
    for name in _IDENTITY:
        path = volume / name
        if path.exists() or path.is_symlink():
            yield path, name
    incarnation = volume / "state" / "incarnation"
    if incarnation.exists() or incarnation.is_symlink():
        yield incarnation, "state/incarnation"
    for tree in _PERSISTED_TREES:
        root = volume / tree
        if not root.exists() and not root.is_symlink():
            continue
        if root.is_symlink():
            raise PackageError("symlink in state")
        if not root.is_dir():
            raise PackageError("state path is not a directory")
        for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
            for dirname in dirnames:
                child = Path(dirpath) / dirname
                if child.is_symlink():
                    raise PackageError("symlink in state")
            for filename in filenames:
                path = Path(dirpath) / filename
                yield path, path.relative_to(volume).as_posix()


def _read_state_file(path: Path, *, private: bool) -> bytes:
    if path.is_symlink():
        raise PackageError("symlink in state")
    info, data = _open_nofollow(path, label=path.name)
    if not stat.S_ISREG(info.st_mode):
        raise PackageError(path.name + " is missing or is not a regular file")
    if private and stat.S_IMODE(info.st_mode) & 0o077:
        if path.name == "node.key":
            raise PackageError("world-readable node key")
        raise PackageError("state file is not private")
    return data


def _publish_private(root: Path, rel: str, data: bytes) -> None:
    target = root / rel
    target.parent.mkdir(parents=True, exist_ok=True)
    os.chmod(root, 0o700)
    current = target.parent
    parents = []
    while current != root:
        parents.append(current)
        current = current.parent
    for directory in reversed(parents):
        os.chmod(directory, 0o700)
    _write_bytes(target, data, 0o600)


def _discard_tree(path: Path) -> None:
    if path.is_symlink():
        path.unlink()
        return
    if not path.exists():
        return
    for root, _dirs, files in os.walk(path):
        os.chmod(root, 0o700)
        for name in files:
            try:
                os.chmod(Path(root) / name, 0o600)
            except OSError:
                pass
    shutil.rmtree(path)


def _place_tree(root: Path, files: dict) -> None:
    root.mkdir(parents=True)
    os.chmod(root, 0o755)
    for rel, (mode, data) in files.items():
        _write_bytes(root / rel, data, mode)


def _write_bytes(path: Path, data: bytes, mode: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_symlink():
        raise PackageError(path.name + " refuses a symlink")
    if path.exists():
        # A replaced image-class file is mode 0444. The directory stays writable;
        # the file itself must be made writable for the duration of the replacement.
        try:
            os.chmod(path, stat.S_IMODE(path.stat().st_mode) | 0o200)
        except OSError as exc:
            raise PackageError("package file mode changed " + path.name) from exc
    flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW
    fd = os.open(path, flags, mode)
    try:
        view = memoryview(data)
        while view:
            wrote = os.write(fd, view)
            if wrote <= 0:
                raise PackageError("short write")
            view = view[wrote:]
        os.fchmod(fd, mode)
        os.fsync(fd)
    finally:
        os.close(fd)


def _read_nofollow(path: Path) -> bytes:
    _info, data = _open_nofollow(path, label=path.name)
    return data


def _open_nofollow(path: Path, *, label: str):
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    except OSError as exc:
        raise PackageError(label + " is missing or is not a regular file") from exc
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode):
            raise PackageError(label + " is missing or is not a regular file")
        chunks = []
        while True:
            block = os.read(fd, 1 << 20)
            if not block:
                break
            chunks.append(block)
    finally:
        os.close(fd)
    return info, b"".join(chunks)


def _digest_bytes(value, *, label: str) -> bytes:
    if type(value) is bytes:
        raw = value
    elif type(value) is str:
        text = value.strip().lower()
        if text.startswith("sha256:"):
            text = text[7:]
        try:
            raw = bytes.fromhex(text)
        except ValueError as exc:
            raise PackageError(label + " is missing") from exc
    else:
        raise PackageError(label + " is missing")
    if len(raw) != 32:
        raise PackageError(label + " is missing")
    return raw


def _image_class(value: str) -> str:
    if value not in {"prod", "sim"}:
        raise PackageError("image class must be prod or sim")
    return value


def _repo(repo) -> Path:
    if repo is None:
        return Path(__file__).resolve().parents[2]
    return Path(repo)


def _private_path(path: Path, *, label: str) -> Path:
    if ".." in path.parts:
        raise PackageError(label + " escapes its parent")
    if path.is_symlink():
        raise PackageError(label + " refuses a symlink")
    resolved = path.expanduser().resolve()
    _refuse_system(resolved, label=label)
    return resolved


def _refuse_system(path: Path, *, label: str) -> None:
    text = str(path)
    for prefix in _SYSTEM_PREFIXES:
        if text == prefix or text.startswith(prefix + os.sep):
            raise PackageError(label + " is a system path")


def _require_absent(path: Path) -> None:
    if path.exists() or path.is_symlink():
        raise PackageError("destination already exists")


def _disjoint(left: Path, right: Path, message: str) -> None:
    if left == right or left in right.parents or right in left.parents:
        raise PackageError(message)


def _stage_built(root: Path, built: dict) -> None:
    _require_absent(root)
    staging = root.with_name(root.name + ".staging")
    if staging.exists() or staging.is_symlink():
        raise PackageError("staging directory already exists")
    _place_tree(staging, built["installed_files"])
    _write_bytes(staging / "package-manifest.cbor", built["package_bytes"], 0o644)
    _write_bytes(staging / "source-manifest.cbor", built["source_bytes"], 0o644)
    os.rename(staging, root)


def _require_policy() -> None:
    from mesh.node_supervisor.seams import TargetPolicy, validate_target_policy
    from mesh.node_supervisor.status_codes import ConfigError

    try:
        validate_target_policy(TargetPolicy(POLICY_VERSION, CLASS_ID, BACKEND, RANK_COUNT, 1))
    except ConfigError as exc:
        raise PackageError("authenticated class policy was refused") from exc


def _refuse_secret_argv(argv) -> None:
    for arg in argv:
        if arg == "--token" or arg.startswith("--token=") or "BEGIN " + "PRIVATE KEY" in arg or arg == "launchctl":
            raise PackageError("refusing secret argv or launchd installation")


if __name__ == "__main__":
    sys.exit(main())
