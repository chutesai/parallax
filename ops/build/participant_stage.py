#!/usr/bin/env python3
"""Stage the Linux ARM64 spark-gb10-128 participant context.

The value this module hashes is the staged source tree. It is not an OCI
image digest. ``image_digest`` stays null until ``accept-image`` reads
``containerimage.digest`` from a real builder metadata file. Source bytes
are never relabeled as that digest.
"""

from __future__ import annotations

import argparse
import ast
import email.parser
import hashlib
import json
import os
import stat
import subprocess
import sys
import tarfile
import tomllib
import zipfile
from pathlib import Path
from typing import Mapping


ROOT = Path(__file__).resolve().parents[2]
CAPACITY_CLASS = "spark-gb10-128"
SHAPE = "fine3_f7168_k10"
ARCHITECTURE = "linux/arm64"
PROFILE = os.environ.get('MESH_SPARK_BUILD_PROFILE', 'legacy')
if PROFILE not in ('legacy', 'sparkperf4'):
    raise ValueError('unknown Spark package toolchain profile')
WHEEL_LOCK_REL = ('docker/participant/requirements-sparkperf4-wheels.lock' if PROFILE == 'sparkperf4'
                  else 'docker/participant/requirements-spark-wheels.lock')
SPARK_LOCK_REL = ('docker/participant/requirements-sparkperf4.lock' if PROFILE == 'sparkperf4'
                  else 'docker/participant/requirements-spark.lock')
DOCKERFILE_REL = ('docker/participant/Dockerfile.sparkperf4' if PROFILE == 'sparkperf4'
                  else 'docker/participant/Dockerfile')
SOURCE_PINS = ("pyproject.toml", "uv.lock", "pxp2p/Cargo.lock",
               SPARK_LOCK_REL,
               "mesh/participant/backends/spark_native/build_native.py", WHEEL_LOCK_REL)
if PROFILE == 'sparkperf4':
    SOURCE_PINS += (DOCKERFILE_REL, 'mesh/backends/spark_gb10/tools/build_native.py')
MARKER_REL = "docker/participant/IMAGE_CLASS"
CLOCK_PRODUCER = "mesh.node_supervisor.self_check.system_clock_status"
OCI_DIGEST = __import__("re").compile(r"^sha256:[0-9a-f]{64}$")
_HASH_SKIP = ("sha256", "image_digest", "source_dirty")

# These files contain a real public IPv4 literal and are not imported by the
# trainer or the supervisor. trunk_home_map stays in the closure: the trainer
# imports trunk_syncer, whose package initializer imports it.
CONTEXT_EXCLUSIONS = (
    (
        "mesh/data/streaming.py",
        "public IPv4 literal in a comment; not imported by the trainer or the supervisor",
    ),
    (
        "mesh/runtime/backbone/run_backbone.py",
        "module docstring contains historical public hosts; backbone runner is not the participant launch path",
    ),
)

SKIP_DIRECTORIES = frozenset({
    "__pycache__",
    ".git",
    ".venv",
    "pxdata",
    "reference",
    "node_modules",
})
REFUSED_NAMES = frozenset({"node.key", "id_rsa"})
REQUIRED_PATHS = (
    "mesh/node_supervisor/supervisor.py",
    "mesh/node_supervisor/self_check.py",
    "mesh/node_supervisor/seams.py",
    "mesh/participant/boot.py",
    "mesh/participant/production_recipe.py",
    "mesh/participant/backends/spark.py",
    "mesh/participant/backends/spark_kernels.py",
    "mesh/participant/backends/spark_native/package.py",
    "mesh/participant/backends/spark_native/PROVENANCE.json",
    "mesh/participant/backends/spark_native/build_native.py",
    "mesh/control/schema.py",
    "pxp2p/Cargo.toml",
    "pxp2p/Cargo.lock",
    "pxp2p/src/lib.rs",
    "pxp2p/src/main.rs",
    "scripts/experiment_local_parallax_c_sweep.py",
    "docker/participant/Dockerfile",
    "docker/participant/entrypoint.sh",
    "docker/participant/requirements-spark.lock",
    "pyproject.toml",
    "uv.lock",
    MARKER_REL,
    "ops/fleet/artifacts/v2.py",
    "ops/fleet/artifacts/layout.py",
)

PYTHON = "/opt/parallax/venv/bin/python"
TRAINER = "/opt/parallax/app/scripts/experiment_local_parallax_c_sweep.py"
VOLUME = "/var/lib/parallax"
TRUST = "/opt/parallax/trust"
PXP2P = "/opt/parallax/bin/pxp2p"
STATUS_PORT = "8787"


class PackageDigestError(Exception):
    """A packages[].digest value is absent, forged, or not 32 OCI bytes."""


def _status_codes():
    """Load ConfigError without executing the supervisor package initializer."""
    path = ROOT / "mesh" / "node_supervisor" / "status_codes.py"
    name = "_linuxpkg_status_codes"
    module = sys.modules.get(name)
    if module is None:
        import importlib.util

        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return module


ConfigError = _status_codes().ConfigError


def _image_context():
    path = ROOT / "mesh" / "node_supervisor" / "image_context.py"
    name = "_linuxpkg_image_context"
    module = sys.modules.get(name)
    if module is None:
        import importlib.util

        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return module


def spark_pins() -> dict:
    """Read build_native.PINS without importing the Spark package."""
    path = ROOT / "mesh" / "participant" / "backends" / "spark_native" / "build_native.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in tree.body:
        if not isinstance(node, ast.Assign):
            continue
        for target in node.targets:
            if isinstance(target, ast.Name) and target.id == ("QUALIFIED_PINS" if PROFILE == 'sparkperf4' else "PINS"):
                if (
                    isinstance(node.value, ast.Call)
                    and isinstance(node.value.func, ast.Name)
                    and node.value.func.id == "dict"
                    and not node.value.args
                ):
                    value = {
                        keyword.arg: ast.literal_eval(keyword.value)
                        for keyword in node.value.keywords
                    }
                else:
                    value = ast.literal_eval(node.value)
                if isinstance(value, dict):
                    return dict(value)
    raise ConfigError("spark build pins missing")


def body_sha256(body: Mapping) -> str:
    """Hex digest of the canonical stage document. Not an image digest."""
    payload = json.dumps(
        body, sort_keys=True, separators=(",", ":"), ensure_ascii=True
    ).encode("ascii") + b"\n"
    return hashlib.sha256(payload).hexdigest()


def _mode(path: Path) -> str:
    info = path.lstat()
    if stat.S_ISLNK(info.st_mode):
        raise ConfigError(f"refusing symlink in context: {path}")
    return format(stat.S_IMODE(info.st_mode), "04o")


def _record(rel: str, data: bytes, mode: str) -> dict:
    _refuse_context_bytes(rel, data)
    return {
        "path": rel,
        "mode": mode,
        "sha256": hashlib.sha256(data).hexdigest(),
        "size": len(data),
    }


def _refuse_context_bytes(rel: str, data: bytes) -> None:
    scanner = _image_context()
    if scanner._SECRET.search(data):
        raise ConfigError(f"refusing context file {rel}")
    spans = ()
    if Path(rel).name == "uv.lock":
        spans = scanner._version_spans(Path(rel), data)
    found = scanner._public_addresses(data, spans)
    if found:
        raise ConfigError(f"refusing public address in {rel}: {', '.join(found)}")


def _skip_file(rel: str, name: str) -> bool:
    if rel in {path for path, _reason in CONTEXT_EXCLUSIONS}:
        return True
    if name in {".DS_Store"} or name.startswith("._"):
        return True
    if name.endswith((".pyc", ".pyo", ".so", ".o")) or ".bak" in name:
        return True
    if rel == "px/bwchar.py" or rel.startswith("px/tests/"):
        return True
    if rel.startswith("px/") and (name.startswith("test_") or name.endswith("_test.py")):
        return True
    return False


def _refuse_name(rel: str, name: str) -> None:
    if name in REFUSED_NAMES or "id_rsa" in name:
        raise ConfigError(f"refusing secret-bearing path {rel}")


def _walk(base: Path, prefix: str) -> list[tuple[str, Path]]:
    found: list[tuple[str, Path]] = []
    if not base.is_dir():
        raise ConfigError(f"required tree missing: {prefix or base}")
    for dirpath, dirnames, filenames in os.walk(base, followlinks=False):
        current = Path(dirpath)
        kept = []
        for name in sorted(dirnames):
            child = current / name
            if child.is_symlink():
                rel = prefix + child.relative_to(base).as_posix()
                raise ConfigError(f"refusing symlink in context: {rel}")
            if name in SKIP_DIRECTORIES:
                continue
            kept.append(name)
        dirnames[:] = kept
        for name in sorted(filenames):
            path = current / name
            rel = prefix + path.relative_to(base).as_posix()
            if path.is_symlink():
                raise ConfigError(f"refusing symlink in context: {rel}")
            _refuse_name(rel, name)
            if _skip_file(rel, name):
                continue
            if not path.is_file():
                continue
            found.append((rel, path))
    return found


def _collect_files(root: Path, image_class: str) -> list[dict]:
    rows: list[tuple[str, Path | None, bytes | None, str]] = []
    for rel, path in _walk(root / "mesh", "mesh/"):
        rows.append((rel, path, None, _mode(path)))
    trainer = root / "scripts" / "experiment_local_parallax_c_sweep.py"
    if not trainer.is_file() or trainer.is_symlink():
        raise ConfigError("trainer script missing")
    rows.append((
        "scripts/experiment_local_parallax_c_sweep.py",
        trainer,
        None,
        _mode(trainer),
    ))
    px = root / "px"
    if px.is_dir():
        for rel, path in _walk(px, "px/"):
            rows.append((rel, path, None, _mode(path)))
    for name in ("pyproject.toml", "uv.lock"):
        path = root / name
        if not path.is_file() or path.is_symlink():
            raise ConfigError(f"required file missing: {name}")
        rows.append((name, path, None, _mode(path)))
    pxp2p = root / "pxp2p"
    for name in ("Cargo.toml", "Cargo.lock"):
        path = pxp2p / name
        if not path.is_file() or path.is_symlink():
            raise ConfigError(f"required file missing: pxp2p/{name}")
        rows.append((f"pxp2p/{name}", path, None, _mode(path)))
    for rel, path in _walk(pxp2p / "src", "pxp2p/src/"):
        rows.append((rel, path, None, _mode(path)))
    for name in ("Dockerfile", "entrypoint.sh", "requirements-spark.lock"):
        path = root / "docker" / "participant" / name
        if not path.is_file() or path.is_symlink():
            raise ConfigError(f"required file missing: docker/participant/{name}")
        rows.append((f"docker/participant/{name}", path, None, _mode(path)))
    if PROFILE == 'sparkperf4':
        # The reviewed tuned provenance names this baseline source too. Carry
        # its exact bytes so the existing complete provenance check can run in
        # the image; no reference module is imported or used for native builds.
        for rel in (SPARK_LOCK_REL, DOCKERFILE_REL,
                    'mesh/backends/spark_gb10/reference/census_runner.py'):
            path = root / rel
            if not path.is_file() or path.is_symlink():
                raise ConfigError('qualified package input missing: '+rel)
            rows.append((rel, path, None, _mode(path)))
    for rel, path in _walk(root / "ops/fleet/artifacts", "ops/fleet/artifacts/"):
        rows.append((rel, path, None, _mode(path)))
    for rel in ("ops/__init__.py", "ops/fleet/__init__.py"):
        if (root / rel).is_file():
            rows.append((rel, root / rel, None, _mode(root / rel)))
    marker = (image_class + "\n").encode("ascii")
    rows.append((MARKER_REL, None, marker, "0444"))

    records = []
    for rel, path, data, mode in rows:
        blob = data if data is not None else path.read_bytes()
        records.append(_record(rel, blob, mode))
    records.sort(key=lambda row: row["path"])
    present = {row["path"] for row in records}
    missing = [rel for rel in REQUIRED_PATHS if rel not in present]
    if missing:
        raise ConfigError("required package path missing: " + ", ".join(missing))
    return records


def _dependencies(lock_bytes: bytes, *, enforce: bool) -> dict:
    text = lock_bytes.decode("utf-8")
    home = "/" + "Users" + "/"
    research = "auto" + "research"
    if home in text or research in text or text.startswith("/"):
        raise ConfigError("spark lock contains an experimental absolute path")
    data = json.loads(text)
    packages = []
    for pkg in data["packages"]:
        version = str(pkg["version"])
        if any(ch in version for ch in "*?[]") or version.startswith(("/", "\\")):
            raise ConfigError("spark lock version is not a pin")
        packages.append({"name": pkg["name"], "version": version})
    packages.sort(key=lambda pkg: pkg["name"])
    pins = spark_pins()
    expected = {
        "torch": pins["torch"],
        "triton": pins["triton"],
        "flash-linear-attention": pins["fla"],
    }
    actual = {pkg["name"]: pkg["version"] for pkg in packages}
    build = data["build_inputs"]
    if enforce:
        if actual != expected:
            raise ConfigError("spark lock does not match the packaged build pins")
        if data.get("python") != pins["python"] or data.get("platform") != ARCHITECTURE:
            raise ConfigError("spark lock python or platform pin differs")
        if build.get("cuda") != pins["cuda"] or build.get("gcc") != pins["gcc"]:
            raise ConfigError("spark lock toolchain pin differs")
        if build.get("cutlass_tag") != pins["cutlass"]:
            raise ConfigError("spark lock CUTLASS tag differs")
        if build.get("torch_cuda_arch_list") != pins["arch"] or build.get("fla") != pins["fla"]:
            raise ConfigError("spark lock arch or fla pin differs")
        if build.get("cutlass_commit") is not None:
            raise ConfigError("cutlass commit stays unbound until the Linux host records it")
        if data.get("wheel_hashes") is not None:
            raise ConfigError("wheel content hashes are recorded on the Linux build host")
        if build.get("cutlass_license") != "BSD-3-Clause":
            raise ConfigError("CUTLASS license notice must be BSD-3-Clause")
    return {
        "python": data.get("python"),
        "platform": data.get("platform"),
        "packages": packages,
        "build_inputs": build,
        "indexes": data.get("indexes"),
        "wheel_hashes": data.get("wheel_hashes"),
    }


def package_commands() -> dict:
    """Exact host commands. This function does not run them."""
    build = (
        'git clone --shared --no-hardlinks . "$FIN_TMP/build-a" && '
        '(cd "$FIN_TMP/build-a" && '
        "bash ops/build/participant_build.sh --class prod --platform linux/arm64 "
        "--inputs \"$MESH_BUILD_INPUTS\" "
        "--metadata-file \"$FIN_TMP/image-a.meta\" --handoff \"$FIN_TMP/handoff-a.json\" "
        "--stage-out \"$FIN_TMP/stage-a.json\" --oci-output \"$FIN_TMP/image-a.oci.tar\")"
    )
    rebuild = (
        'git clone --shared --no-hardlinks . "$FIN_TMP/build-b" && '
        '(cd "$FIN_TMP/build-b" && '
        "bash ops/build/participant_build.sh --class prod --platform linux/arm64 "
        "--inputs \"$MESH_BUILD_INPUTS\" "
        "--metadata-file \"$FIN_TMP/image-b.meta\" --handoff \"$FIN_TMP/handoff-b.json\" "
        "--stage-out \"$FIN_TMP/stage-b.json\" --oci-output \"$FIN_TMP/image-b.oci.tar\")"
    )
    compare = (
        "python3 ops/build/participant_stage.py compare-images "
        "--first \"$FIN_TMP/image-a.meta\" --second \"$FIN_TMP/image-b.meta\" "
        "--stage \"$FIN_TMP/stage-a.json\" --second-stage \"$FIN_TMP/stage-b.json\" "
        "--first-handoff \"$FIN_TMP/handoff-a.json\" --second-handoff \"$FIN_TMP/handoff-b.json\" "
        "--first-oci \"$FIN_TMP/image-a.oci.tar\" --second-oci \"$FIN_TMP/image-b.oci.tar\""
    )
    native = (
        "python3 -m mesh.participant.backends.spark_native.build_native "
        "--profile sparkperf4 "
        "--expected-source-sha256 <independent-backend-source-sha256> "
        "--output \"$FIN_TMP/native_build.json\""
    )
    builder = (
        "docker buildx build --load --platform linux/arm64 --provenance=false "
        "--sbom=false --build-arg SOURCE_DATE_EPOCH=0 "
        "--metadata-file <metadata-file> "
        "-f <context>/docker/participant/Dockerfile "
        "-t parallax-participant:spark-gb10-128 <context>"
    )
    return {
        "preflight": [
            "uname -s must be Linux and uname -m must be aarch64 or arm64",
            "checkout the reviewed source ref with a clean tree",
            "spark-0: native ARM64 CPU only; isolated rootless buildx worker with cpuset <=8 cores and max-parallelism <=8",
            "MESH_BUILD_INPUTS contains digest-pinned prepared runtime/compiler, Rust and uv bases, complete wheels and the actual CUTLASS commit; missing inputs refuse before docker",
            "export FIN_LANE=linuxpkg",
            "export FIN_TMP=\"$PWD/.artifacts/fin/linuxpkg\"",
            "export TMPDIR=\"$FIN_TMP\"",
            "export MESH_CUTLASS_DIR to a clean checkout whose git describe --tags --exact-match HEAD is v4.3.6",
        ],
        "build": [build],
        "prepare": ['MESH_SPARK_BUILD_PROFILE=sparkperf4 python3 ops/build/participant_inputs.py --bundle "$MESH_BUILD_INPUTS" '
                    '--cutlass "$MESH_CUTLASS_DIR" --registry "$MESH_INPUT_REGISTRY"'],
        "load": ['python3 ops/build/participant_stage.py load-image --metadata "$FIN_TMP/image-a.meta" '
                 '--oci "$FIN_TMP/image-a.oci.tar" --tag parallax-participant:spark-gb10-128'],
        "rebuild": [rebuild],
        "compare": [compare],
        "native_build": [native],
        "builder": [builder],
        "h04": {
            "executed": False,
            "install_note": (
                "Run commands.load to verify OCI blobs and load into either Docker image store. "
                "The loader checks the installed tag's config ID against the OCI config. "
                "Use handoff.oci as the package digest."
            ),
            "steps": [
                "docker load or registry pull of the image id recorded in the handoff",
                "install operator root.pub mode 0444 into the trust directory mode 0755",
                "create the volume mode 0700; node.key node.seq and join.seq if present are mode 0600",
                "select the measured host clock: read-only system bus for timesyncd, or explicit chrony socket; never set PARALLAX_CLOCK_OFFSET_MS on prod",
                "start with PARALLAX_PACKAGE_DIGEST set to the OCI digest and the join token in a file",
                "restart with SIGTERM, which is the image STOPSIGNAL",
                "docker exec parallax-participant reads http://127.0.0.1:8787/health and /status",
            ],
        },
    }


def install_argv(image_class: str = "prod", *, clock_source: str = "timesyncd") -> list[str]:
    """H04 install template. Placeholders are not a digest and not a token.

    Status binds 127.0.0.1 inside the container, so the probe is ``docker exec``.
    Production requests NVIDIA devices. Simulation sets the CPU execution flag
    and does not request a GPU.
    """
    if image_class not in {"prod", "sim"}:
        raise ConfigError("image class must be prod or sim")
    argv = [
        "docker", "run", "-d",
        "--name", "parallax-participant",
        "--platform", ARCHITECTURE,
        "--stop-signal", "SIGTERM",
    ]
    if image_class == "prod":
        if clock_source not in {"timesyncd", "chrony"}:
            raise ConfigError("select timesyncd or chrony host clock")
        socket = "/run/dbus/system_bus_socket" if clock_source == "timesyncd" else "/var/run/chrony/chronyd.sock"
        argv.extend(["--gpus", "all", "--user", "10001:10001", "--cap-drop", "ALL",
                     "--security-opt", "no-new-privileges:true", "--mount",
                     f"type=bind,source={socket},target={socket},readonly"])
    else:
        argv.extend(["-e", "PARALLAX_CPU=1"])
    argv.extend([
        "-v", "<volume>:/var/lib/parallax",
        "-v", "<trust>:/opt/parallax/trust:ro",
        "-e", "PARALLAX_PACKAGE_DIGEST=<oci-digest>",
        "-e", "PARALLAX_JOIN_TOKEN_FILE=<token-file>",
        "parallax-participant:spark-gb10-128",
        "<bootstrap-multiaddr>",
    ])
    return argv


def restart_argv() -> list[str]:
    return ["docker", "restart", "--time", "30", "parallax-participant"]


def evidence_argv() -> list[str]:
    script = (
        "import json, urllib.request\n"
        "for endpoint in ('health', 'status'):\n"
        " with urllib.request.urlopen('http://127.0.0.1:8787/'+endpoint, timeout=3) as response:\n"
        "  body=response.read(1048577)\n"
        "  if len(body)>1048576: raise RuntimeError('oversize status response')\n"
        "  print(json.dumps({'endpoint':endpoint,'http_status':response.status,'body':body.decode('utf-8')},sort_keys=True))\n"
    )
    return ["docker", "exec", "parallax-participant", PYTHON, "-c", script]


def entrypoint_template() -> list[str]:
    return launch_argv(
        bootstrap="<bootstrap-multiaddr>",
        policy_version=2,
        image_class="prod",
        package_digest="<oci-digest>",
        _placeholders=True,
    )


def _refuse_wildcard(*values: str) -> None:
    for value in values:
        if "*" in value or "?" in value:
            raise ConfigError("wildcard refused")


def launch_argv(
    *,
    bootstrap: str,
    policy_version: int = 2,
    image_class: str = "prod",
    capacity_class: str = CAPACITY_CLASS,
    backend: str = "cuda",
    ranks: int = 1,
    package_digest: str,
    cpu: bool = False,
    clock_offset: str | None = None,
    volume: str = VOLUME,
    status_port: str = STATUS_PORT,
    pxp2p: str = PXP2P,
    python: str = PYTHON,
    trainer: str = TRAINER,
    v1_ranks: int | None = None,
    _placeholders: bool = False,
) -> list[str]:
    """Supervisor argv. v2 selects the packaged Spark command. v1 keeps rank 8."""
    if type(policy_version) is not int or policy_version not in (1, 2):
        raise ConfigError("unknown target policy version")
    if image_class not in {"prod", "sim"}:
        raise ConfigError("baked image class must be prod or sim")
    if type(cpu) is not bool:
        raise ConfigError("cpu flag must be a boolean")
    if type(ranks) is not int:
        raise ConfigError("rank count must be an int")
    _refuse_wildcard(bootstrap, capacity_class, backend, package_digest, str(policy_version))
    if not _placeholders:
        if not package_digest:
            raise PackageDigestError("missing OCI image digest")
        if OCI_DIGEST.fullmatch(package_digest) is None:
            raise PackageDigestError("package digest must be a 32-byte OCI sha256 digest")
    if image_class == "prod" and clock_offset is not None:
        raise ConfigError("prod clock offset injection refused")
    if image_class == "prod" and cpu:
        raise ConfigError("CPU is a sim/test execution mode only")
    common = [
        python, "-m", "mesh.node_supervisor",
        "--bootstrap", bootstrap,
        "--volume", volume,
    ]
    if policy_version == 1:
        if image_class == "prod":
            rank_text = "8"
        else:
            chosen = 8 if v1_ranks is None else v1_ranks
            if type(chosen) is not int or not 1 <= chosen <= 64:
                raise ConfigError("v1 sim rank count must be 1..64")
            rank_text = str(chosen)
        argv = common + [
            "--ranks", rank_text,
            "--status-port", status_port,
            "--policy-version", "1",
            "--package-digest", package_digest,
            "--pxp2p", pxp2p,
        ]
        if cpu:
            argv.append("--cpu")
        argv.extend(["--rank-cmd", python, trainer])
        return argv
    if ranks != 1:
        raise ConfigError("v2 rank count must be 1")
    if capacity_class != CAPACITY_CLASS or backend != "cuda":
        raise ConfigError("unknown capacity class or class/backend mismatch")
    if image_class == "sim" and not cpu:
        raise ConfigError("v2 simulation requires CPU test execution")
    argv = common + [
        "--ranks", "1",
        "--status-port", status_port,
        "--policy-version", "2",
        "--capacity-class", capacity_class,
        "--backend", backend,
        "--package-digest", package_digest,
        "--pxp2p", pxp2p,
    ]
    if cpu:
        argv.append("--cpu")
    argv.extend([
        "--rank-cmd", python, "-m", "mesh.participant.backends.spark_native",
        "--class-id", CAPACITY_CLASS,
        "--shape", SHAPE,
        "--role", "learner",
    ])
    return argv


def check_permissions(trust: Path, volume: Path) -> None:
    """Match the entrypoint mode gate: trust 0755, root.pub 0444, volume 0700."""

    def info(path: Path):
        try:
            return path.lstat()
        except OSError as exc:
            raise ConfigError(f"{path}: {exc}") from exc

    def need_dir(path: Path, mode: int) -> None:
        st = info(path)
        if stat.S_ISLNK(st.st_mode) or not stat.S_ISDIR(st.st_mode):
            raise ConfigError(f"{path}: directory required")
        got = stat.S_IMODE(st.st_mode)
        if got != mode:
            raise ConfigError(f"{path}: mode {oct(got)} != {oct(mode)}")

    def need_file(path: Path, mode: int, size: int | None) -> None:
        st = info(path)
        if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode):
            raise ConfigError(f"{path}: regular file required")
        got = stat.S_IMODE(st.st_mode)
        if got != mode:
            raise ConfigError(f"{path}: mode {oct(got)} != {oct(mode)}")
        if size is not None and st.st_size != size:
            raise ConfigError(f"{path}: size {st.st_size} != {size}")

    trust = Path(trust)
    volume = Path(volume)
    need_dir(trust, 0o755)
    need_file(trust / "root.pub", 0o444, 32)
    need_dir(volume, 0o700)
    for name in ("node.key", "node.seq", "join.seq"):
        path = volume / name
        if path.is_symlink() or path.exists():
            need_file(path, 0o600, None)


def _require_class(class_id: str) -> None:
    if class_id != CAPACITY_CLASS:
        raise ConfigError("unsupported capacity class")


def _source_identity(root: Path, source_ref: str | None, source_tree: str | None):
    proc = subprocess.run(
        ["git", "-C", str(root), "rev-parse", "--show-toplevel"],
        capture_output=True, text=True, check=False,
    )
    toplevel = Path(proc.stdout.strip()).resolve() if proc.returncode == 0 else None
    if toplevel != root.resolve():
        if not source_ref or not source_tree:
            raise ConfigError("source ref requires the git worktree root")
        return source_ref, source_tree, False
    ref = subprocess.check_output(
        ["git", "-C", str(root), "rev-parse", "HEAD"], text=True
    ).strip()
    tree = subprocess.check_output(
        ["git", "-C", str(root), "rev-parse", "HEAD^{tree}"], text=True
    ).strip()
    dirty = bool(subprocess.check_output(
        ["git", "-C", str(root), "status", "--porcelain"], text=True
    ).strip())
    return source_ref or ref, source_tree or tree, dirty


def _provenance_has_experimental_path(root: Path) -> bool:
    path = root / "mesh" / "participant" / "backends" / "spark_native" / "PROVENANCE.json"
    text = path.read_text(encoding="utf-8", errors="replace")
    # Split so this file does not itself carry an experimental absolute path.
    home = "/" + "Users" + "/"
    research = "auto" + "research"
    return home in text or research in text


def stage_manifest(
    class_id: str = CAPACITY_CLASS,
    *,
    root: Path | None = None,
    dest: Path | None = None,
    image_class: str = "prod",
    source_ref: str | None = None,
    source_tree: str | None = None,
    enforce_pins: bool = True,
) -> dict:
    """Return the staged-tree digest and install argv. ``image_digest`` is null."""
    _require_class(class_id)
    if image_class not in {"prod", "sim"}:
        raise ConfigError("image class must be prod or sim")
    root = Path(root) if root is not None else ROOT
    ref, tree, dirty = _source_identity(root, source_ref, source_tree)
    files = _collect_files(root, image_class)
    lock = next(row for row in files if row["path"] == SPARK_LOCK_REL)
    lock_path = root / SPARK_LOCK_REL
    dependencies = _dependencies(lock_path.read_bytes(), enforce=enforce_pins)
    if lock["sha256"] != hashlib.sha256(lock_path.read_bytes()).hexdigest():
        raise ConfigError("spark lock record does not match the staged bytes")
    commands = package_commands()
    body = {
        "format": "linuxpkg-stage-manifest-v1",
        "architecture": ARCHITECTURE,
        "capacity_class": class_id,
        "shape": SHAPE,
        "image_class": image_class,
        **({'toolchain_profile': PROFILE, 'native_modules_required': 6,
            'execution_recipe_id': 'spark-gb10-flex-head4096-v2'} if PROFILE == 'sparkperf4' else {}),
        "source_ref": ref,
        "source_tree": tree,
        "dependencies": dependencies,
        # The complete inventory is delivered in the verified package-inputs
        # named context. Its source lock is bound here, separately from code.
        "wheel_lock_sha256": hashlib.sha256((root / WHEEL_LOCK_REL).read_bytes()).hexdigest(),
        "entrypoint_argv": launch_argv(
            bootstrap="<bootstrap-multiaddr>",
            policy_version=2,
            image_class=image_class,
            package_digest="<oci-digest>",
            cpu=(image_class == "sim"),
            _placeholders=True,
        ),
        "install_argv": install_argv(image_class),
        "restart_argv": restart_argv(),
        "evidence_argv": evidence_argv(),
        "rank_argv": [
            PYTHON, "-m", "mesh.participant.backends.spark_native",
            "--class-id", class_id, "--shape", SHAPE, "--role", "learner",
        ],
        "files": files,
        "context_exclusions": [
            {"path": path, "reason": reason} for path, reason in CONTEXT_EXCLUSIONS
        ],
        "px_omission": "px test modules, bwchar.py, and px/tests are omitted; pxp2p/pxdata and pxp2p/tests are omitted",
        "permissions": {
            "trust_dir": "0755",
            "root_pub": "0444",
            "root_pub_bytes": 32,
            "volume_dir": "0700",
            "node_key": "0600",
            "node_seq": "0600",
            "join_seq": "0600",
        },
        "package_marker": {"path": "/opt/parallax/IMAGE_CLASS", "content": image_class + "\n", "mode": "0444"},
        "clock_producer": CLOCK_PRODUCER,
        "native_report_producer": "mesh.node_supervisor.self_check.native_hardware_report",
        "cutlass_license": {
            "staged_in_repo_manifest": False,
            "commit": None,
            "tag": "v4.3.6",
            "license": "BSD-3-Clause",
            "reason": (
                "The Linux ARM64 build host copies the BSD-3-Clause LICENSE plus "
                "include/ and tools/util/include/ from a clean MESH_CUTLASS_DIR whose "
                "git describe --tags --exact-match HEAD is v4.3.6. The commit and the "
                "compiled native hashes are recorded on that host, not forged here."
            ),
        },
        "experimental_absolute_path_in_spark_provenance": _provenance_has_experimental_path(root),
        "native_binary_hashes": None,
        "wheel_hashes": None,
        "image_digest_policy": (
            "null until a Linux ARM64 build records containerimage.digest. "
            "A stage-manifest hash is not that digest."
        ),
        "commands": commands,
    }
    digest = body_sha256(body)
    if dest is not None:
        _write_dest(root, dest, files, image_class)
    return {
        **body,
        "sha256": digest,
        "image_digest": None,
        "source_dirty": dirty,
    }


def hardware_argv(
    class_id: str = CAPACITY_CLASS,
    shape: str = SHAPE,
    role: str = "learner",
    *,
    rank: int = 1,
) -> list[str]:
    """Packaged install argv. A rejected class raises before any digest exists."""
    if (
        class_id != CAPACITY_CLASS
        or shape != SHAPE
        or role != "learner"
        or type(rank) is not int
        or rank != 1
    ):
        raise ConfigError("unsupported linux package class/shape/role/rank")
    return list(stage_manifest(class_id)["install_argv"])


def _write_dest(root: Path, dest: Path, files: list[dict], image_class: str) -> None:
    dest = Path(dest)
    if dest.exists():
        if not dest.is_dir() or any(dest.iterdir()):
            raise ConfigError("stage dest must be an empty directory")
    else:
        dest.mkdir(parents=True)
    blobs = {row["path"]: row for row in files}
    for rel, row in blobs.items():
        target = dest / rel
        if rel == MARKER_REL:
            data = (image_class + "\n").encode("ascii")
        else:
            data = (root / rel).read_bytes()
        if hashlib.sha256(data).hexdigest() != row["sha256"]:
            raise ConfigError(f"staged bytes drifted: {rel}")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
        os.chmod(target, int(row["mode"], 8))
    _image_context().scan_build_context(dest)


def context_sha256(dest: Path) -> str:
    """Hash the build directory after the host adds the CUTLASS license."""
    dest = Path(dest)
    records = []
    for dirpath, dirnames, filenames in os.walk(dest, followlinks=False):
        current = Path(dirpath)
        dirnames[:] = sorted(name for name in dirnames if name not in SKIP_DIRECTORIES
            or (PROFILE == 'sparkperf4' and name == 'reference'
                and current.relative_to(dest).as_posix() == 'mesh/backends/spark_gb10'))
        for name in sorted(filenames):
            path = current / name
            rel = path.relative_to(dest).as_posix()
            if path.is_symlink():
                raise ConfigError(f"refusing symlink in context: {rel}")
            data = path.read_bytes()
            _refuse_context_bytes(rel, data)
            records.append(_record(rel, data, _mode(path)))
    records.sort(key=lambda row: row["path"])
    return body_sha256({"format": "linuxpkg-context-sha-v1", "files": records})


def verify_cpu_builder() -> set[int]:
    """Limit the daemon doing the work, not just the docker client process."""
    name = os.environ.get('BUILDX_BUILDER')
    if not name:
        raise PackageDigestError('BUILDX_BUILDER must select an isolated <=12 CPU builder')
    builders = subprocess.check_output(
        ['docker', 'buildx', 'ls', '--format', '{{json .}}'], text=True)
    info = next((json.loads(line) for line in builders.splitlines()
                 if json.loads(line).get('Name') == name), None)
    if info is None:
        raise PackageDigestError('allocated builder is missing')
    if info['Driver'] != 'docker-container' or len(info['Nodes']) != 1:
        raise PackageDigestError('one resource-limited docker-container builder required')
    container = 'buildx_buildkit_' + info['Nodes'][0]['Name']
    config = json.loads(subprocess.check_output(
        ['docker', 'inspect', container, '--format', '{{json .HostConfig}}'], text=True))
    default_runtime = subprocess.check_output(
        ['docker', 'info', '--format', '{{.DefaultRuntime}}'], text=True).strip()
    runtime = config.get('Runtime') or default_runtime
    if (config.get('Privileged') is not False or config.get('Devices') or config.get('DeviceRequests')
            or config.get('Binds') or runtime != default_runtime or 'nvidia' in runtime.lower()
            or any(m.get('Type') == 'bind' for m in (config.get('Mounts') or []))):
        raise PackageDigestError('CPU builder requires unprivileged containers, no devices/host binds, and the default CPU runtime')
    cpus = set()
    for span in config.get('CpusetCpus', '').split(','):
        if not span:
            continue
        ends = span.split('-')
        if len(ends) > 2:
            raise PackageDigestError('invalid builder CPU set')
        start, end = int(ends[0]), int(ends[-1])
        if start < 0 or end < start or end - start > 11:
            raise PackageDigestError('builder CPU set exceeds 12 cores')
        cpus.update(range(start, end + 1))
    limit = 8 if PROFILE == 'sparkperf4' else 12
    if not 1 <= len(cpus) <= limit:
        raise PackageDigestError(f'builder CPU set must contain at most {limit} cores')
    return cpus


def _locked_wheels() -> dict:
    """The Spark closure supersedes the generic lock's different Torch recipe."""
    doc = _load_json(ROOT / WHEEL_LOCK_REL)
    if (doc.get('format') != 'linuxpkg-wheel-lock-v1' or doc.get('python') != '3.12'
            or doc.get('platform') != ARCHITECTURE or doc.get('recipe_pins') != spark_pins()
            or doc.get('pyproject_sha256') != hashlib.sha256((ROOT/'pyproject.toml').read_bytes()).hexdigest()
            or doc.get('uv_lock_sha256') != hashlib.sha256((ROOT/'uv.lock').read_bytes()).hexdigest()):
        raise PackageDigestError('stale Spark wheel lock source or recipe pins')
    if not isinstance(doc.get('wheels'), list) or not doc['wheels']:
        raise PackageDigestError('complete Spark wheel lock missing')
    return doc


def _arm64_cp312_tag(tag: str) -> bool:
    import re
    parts = tag.split('-')
    if len(parts) != 3:
        return False
    python, abi, platform = parts
    if platform != 'any' and not all(p.startswith(('manylinux', 'linux_')) and p.endswith('_aarch64')
                                     for p in platform.split('.')):
        return False
    for interpreter in python.split('.'):
        generic = re.fullmatch(r'py3([0-9]*)', interpreter)
        cpython = re.fullmatch(r'cp3([0-9]+)', interpreter)
        if generic and abi == 'none' and (not generic[1] or int(generic[1]) <= 12):
            return True
        if cpython and ((interpreter == 'cp312' and abi in ('cp312', 'none'))
                        or (abi == 'abi3' and int(cpython[1]) <= 12)):
            return True
    return False


def verify_build_inputs(bundle: Path, *, cutlass: Path, dest: Path | None = None) -> dict:
    """Validate owner-supplied ARM64 inputs; never resolve/install dependencies.

    The runtime base must already contain the locked OS/compiler inputs. Wheel
    contents are checked before staging; pip --require-hashes and pip check
    enforce the full transitive closure during the actual container build.
    """
    import re
    bundle, cutlass = Path(bundle), Path(cutlass)
    def fail(message):
        raise PackageDigestError("incomplete build inputs: " + message)
    def digest(path):
        if path.is_symlink() or not path.is_file():
            fail("missing regular input " + path.name)
        h = hashlib.sha256()
        with path.open('rb') as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b''):
                h.update(block)
        return h.hexdigest()
    doc = _load_json(bundle / "inputs.json")
    required = {'format', 'base_images', 'python', 'gcc', 'dpkg_sha256', 'pyproject_sha256',
                     'cargo_lock_sha256', 'cutlass_commit', 'wheels', 'source_pins'}
    if PROFILE == 'sparkperf4':
        required.add('cutlass_files')
    if (set(doc) not in (required, required | {'wheel_repairs'})
            or doc.get("format") != "packageend-build-inputs-v2"):
        fail("wrong format")
    images = doc.get("base_images", {})
    if set(images) != {"CUDA_IMAGE", "UV_IMAGE", "RUST_IMAGE"} or any(
        not isinstance(value, str) or re.fullmatch(r"(?:localhost:[0-9]+|[a-z0-9.-]+\.[a-z]{2,}(?::[0-9]+)?)/[a-z0-9._/-]+(?::[A-Za-z0-9._-]+)?@sha256:[0-9a-f]{64}", value) is None
        for value in images.values()
    ):
        fail("all three base images require immutable manifest digests")
    pins = spark_pins()
    if (doc.get("gcc") != pins["gcc"] or not isinstance(doc.get("python"), str)
            or re.fullmatch(r"3\.12\.[0-9]+", doc["python"]) is None
            or re.fullmatch(r"[0-9a-f]{64}", str(doc.get("dpkg_sha256"))) is None):
        fail("runtime Python/compiler/OS identity missing")
    for field, rel in (("pyproject_sha256", "pyproject.toml"), ("cargo_lock_sha256", "pxp2p/Cargo.lock")):
        if doc.get(field) != digest(ROOT / rel):
            fail("source dependency pin differs: " + rel)
    if doc.get("source_pins") != {rel: digest(ROOT / rel) for rel in SOURCE_PINS}:
        fail("source package pins differ")
    def git(*args):
        return subprocess.check_output(["git", "-C", str(cutlass), *args], text=True).strip()
    commit = git("rev-parse", "HEAD")
    if (git("describe", "--tags", "--exact-match", "HEAD") != "v4.3.6"
            or git("status", "--porcelain", "--untracked-files=all")
            or re.fullmatch(r"[0-9a-f]{40}", commit) is None or doc.get("cutlass_commit") != commit):
        fail("CUTLASS exact commit/tag/clean checkout differs")
    for rel in ("LICENSE.txt", "include/cutlass/cutlass.h", "tools/util/include/cutlass/util/host_tensor.h"):
        digest(cutlass / rel)
    # Index flags can conceal changed or missing files from git status. Compare
    # the complete copied closure to HEAD objects, independently of the index.
    tracked = set()
    listing = git('ls-tree', '-rz', '--full-tree', 'HEAD', '--',
                  'LICENSE.txt', 'include', 'tools/util/include')
    for record in listing.split('\0'):
        if not record:
            continue
        identity, rel = record.split('\t', 1)
        mode, kind, expected = identity.split()
        path = cutlass / rel
        if kind != 'blob' or mode not in ('100644', '100755') or path.is_symlink() or not path.is_file():
            fail('CUTLASS tracked closure missing or not regular')
        h = hashlib.sha1(f'blob {path.stat().st_size}\0'.encode())
        with path.open('rb') as stream:
            for block in iter(lambda: stream.read(1024**2), b''):
                h.update(block)
        if h.hexdigest() != expected or bool(path.stat().st_mode & 0o111) != (mode == '100755'):
            fail('CUTLASS bytes or executable mode differ from HEAD: ' + rel)
        tracked.add(rel)
    for base in (cutlass / "include", cutlass / "tools/util/include"):
        for path in base.rglob('*'):
            if path.is_symlink() or (path.is_file() and path.relative_to(cutlass).as_posix() not in tracked):
                fail('CUTLASS inputs contain symlinks or untracked headers')
    if PROFILE == 'sparkperf4':
        copied = {('LICENSE' if rel == 'LICENSE.txt' else rel): digest(cutlass/rel) for rel in tracked}
        if doc['cutlass_files'] != copied:
            fail('packaged CUTLASS inventory differs from verified HEAD blobs')
    def normalize(value):
        return re.sub(r"[-_.]+", "-", value).lower()
    rows = doc.get("wheels")
    if not isinstance(rows, list) or not rows:
        fail("complete wheel inventory missing")
    locked = _locked_wheels()
    if rows != locked['wheels'] or doc.get('wheel_repairs', []) != locked.get('wheel_repairs', []):
        fail('wheel inventory differs from the complete source Spark lock')
    requirements, packages, total, paths = [], {}, 0, []
    for row in rows:
        if not isinstance(row, dict) or set(row) != {'filename', 'name', 'version', 'sha256'}:
            fail("wheel inventory shape differs")
        filename = row.get("filename", "")
        if (not isinstance(filename, str) or '/' in filename or '\\' in filename
                or not filename.endswith('.whl') or filename.startswith('.')):
            fail("unsafe wheel filename")
        path = bundle / "wheels" / filename
        wheel_sha = digest(path)
        total += path.stat().st_size
        if total > 4_000_000_000 or wheel_sha != row.get("sha256"):
            fail("wheel bytes differ or exceed 4GB staging limit")
        with zipfile.ZipFile(path) as wheel:
            metadata = [n for n in wheel.namelist() if n.count('/') == 1 and n.endswith('.dist-info/METADATA')]
            if len(metadata) != 1 or wheel.getinfo(metadata[0]).file_size > 1024 * 1024:
                fail("wheel metadata missing or oversized")
            message = email.parser.BytesParser().parsebytes(wheel.read(metadata[0]))
            wheel_info = [n for n in wheel.namelist() if n.count('/') == 1 and n.endswith('.dist-info/WHEEL')]
            if len(wheel_info) != 1 or wheel.getinfo(wheel_info[0]).file_size > 1024 * 1024:
                fail('wheel tags missing or oversized')
            tags = email.parser.BytesParser().parsebytes(wheel.read(wheel_info[0])).get_all('Tag', [])
        name, version = message.get('Name', ''), message.get('Version', '')
        if (re.fullmatch(r"[A-Za-z0-9_.-]+", name) is None
                or re.fullmatch(r"[A-Za-z0-9.+_-]+", version) is None
                or name != row.get('name') or version != row.get('version') or normalize(name) in packages):
            fail("wheel metadata, pin or uniqueness differs")
        platform = filename[:-4].rsplit('-', 1)[-1]
        if not _arm64_cp312_tag('-'.join(filename[:-4].rsplit('-', 3)[-3:])):
            fail('wheel filename is not CPython 3.12 compatible')
        if platform != 'any' and not all(tag.startswith(('manylinux', 'linux_')) and tag.endswith('_aarch64') for tag in platform.split('.')):
            fail("wheel is not Linux ARM64")
        if not tags or not any(_arm64_cp312_tag(tag) for tag in tags) or any(
                tag.rsplit('-', 1)[-1] != 'any' and not all(
                    p.startswith(('manylinux', 'linux_')) and p.endswith('_aarch64')
                    for p in tag.rsplit('-', 1)[-1].split('.')) for tag in tags):
            fail('internal wheel tags differ from Linux ARM64 CPython 3.12')
        packages[normalize(name)] = version
        requirements.append(f"{name}=={version} --hash=sha256:{row['sha256']}\n")
        paths.append(path)
    project = tomllib.loads((ROOT / 'pyproject.toml').read_text())
    for requirement in project['project']['dependencies'] + project['build-system']['requires']:
        name = normalize(re.match(r"[A-Za-z0-9_.-]+", requirement)[0])
        if name not in packages:
            fail("direct runtime/build dependency missing: " + name)
    for name, version in {'torch': pins['torch'], 'triton': pins['triton'], 'flash-linear-attention': pins['fla']}.items():
        if packages.get(name) != version:
            fail("selected backend pin differs: " + name)
    if dest is not None:
        target = Path(dest) / 'build-inputs'
        if target.exists() or target.is_symlink():
            fail("build input destination already exists")
        target.mkdir()
        (target / 'wheels').mkdir()
        for path in paths:
            import shutil
            shutil.copyfile(path, target / 'wheels' / path.name)
            if digest(target / 'wheels' / path.name) != next(row['sha256'] for row in rows if row['filename'] == path.name):
                fail("wheel changed while copying")
        (target / 'inputs.json').write_text(_dump(doc))
        (target / 'requirements.txt').write_text(''.join(sorted(requirements)))
    return {**doc, 'sha256': body_sha256(doc), 'wheel_bytes': total, 'image_digest': None}


def _is_stage_document(doc: Mapping) -> bool:
    fmt = doc.get("format")
    if isinstance(fmt, str) and (
        fmt.startswith("linuxpkg-stage") or fmt.startswith("linuxpkg-context")
    ):
        return True
    return "files" in doc and "entrypoint_argv" in doc


def accept_image_metadata(doc: Mapping) -> bytes:
    """Return the 32-byte OCI manifest digest. Config digests are not accepted."""
    if not isinstance(doc, Mapping):
        raise PackageDigestError("image metadata must be an object")
    if _is_stage_document(doc):
        raise PackageDigestError("stage manifest is not an OCI image digest")
    digest = doc.get("containerimage.digest")
    if not isinstance(digest, str) or OCI_DIGEST.fullmatch(digest) is None:
        raise PackageDigestError("missing OCI image digest")
    return bytes.fromhex(digest[7:])


def artifact_package_entry(metadata: Mapping, valid_from_token: int = 0) -> dict:
    if type(valid_from_token) is not int or valid_from_token < 0:
        raise PackageDigestError("valid_from_token must be a non-negative int")
    return {
        "digest": accept_image_metadata(metadata),
        "valid_from_token": valid_from_token,
    }


def artifact_package_digest(metadata: Mapping) -> bytes:
    """Actual OCI manifest bytes for DATAEND's verify_seal(package_digest=...)."""
    return accept_image_metadata(metadata)


def verify_oci_archive(path: Path, metadata: Mapping) -> dict:
    """Verify the exported manifest, config and every layer from real OCI bytes."""
    import tarfile
    expected = 'sha256:' + accept_image_metadata(metadata).hex()
    with tarfile.open(path, 'r:') as archive:
        members = archive.getmembers()
        if len({item.name for item in members}) != len(members):
            raise PackageDigestError('duplicate OCI archive entries')
        def document(name):
            member = archive.getmember(name)
            if not member.isfile() or member.size > 4 * 1024**2:
                raise PackageDigestError('invalid OCI document')
            return json.load(archive.extractfile(member))
        if document('oci-layout') != {'imageLayoutVersion': '1.0.0'}:
            raise PackageDigestError('invalid OCI layout')
        index = document('index.json')
        if len(index['manifests']) != 1 or index['manifests'][0]['digest'] != expected:
            raise PackageDigestError('exported OCI manifest differs from builder metadata')
        blobs = {}
        for member in members:
            if not member.name.startswith('blobs/sha256/'):
                continue
            if member.isdir():
                continue
            if not member.isfile():
                raise PackageDigestError('OCI blob is not a regular file')
            digest = hashlib.file_digest(archive.extractfile(member), 'sha256').hexdigest()
            if member.name != 'blobs/sha256/' + digest:
                raise PackageDigestError('OCI blob content differs')
            blobs['sha256:' + digest] = member.size
        def descriptor(row):
            if blobs.get(row['digest']) != row['size']:
                raise PackageDigestError('OCI descriptor size or blob differs')
            return 'blobs/sha256/' + row['digest'][7:]
        manifest = document(descriptor(index['manifests'][0]))
        config = document(descriptor(manifest['config']))
        for row in manifest['layers']:
            descriptor(row)
        if config.get('os') != 'linux' or config.get('architecture') != 'arm64':
            raise PackageDigestError('exported OCI platform differs')
        result = dict(manifest_digest=expected, config_digest=manifest['config']['digest'],
                      layers=len(manifest['layers']), platform=ARCHITECTURE)
        if 'PARALLAX_SPARK_PROFILE=sparkperf4' in config.get('config', {}).get('Env', []):
            try:
                from ops.build.participant_native_oci import native_closure
            except ModuleNotFoundError:
                from participant_native_oci import native_closure
            try:
                result['native_closure'] = native_closure(archive, manifest)
            except (ValueError, KeyError, TypeError) as exc:
                raise PackageDigestError('invalid final OCI native closure: '+str(exc)) from exc
        return result


def load_oci_image(path: Path, metadata: Mapping, tag: str) -> dict:
    """Load verified OCI blobs through Docker's portable archive reader.

    Classic Docker requires manifest.json. Stream that compatibility descriptor
    with the original config/layer blobs; the OCI manifest and package digest
    remain unchanged. Nothing is extracted to the host filesystem or executed.
    """
    import io
    import re
    if re.fullmatch(r'[a-z0-9][a-z0-9./:_-]+', tag) is None:
        raise PackageDigestError('invalid local image tag')
    receipt = verify_oci_archive(path, metadata)
    with tarfile.open(path, 'r:') as source:
        manifest = json.load(source.extractfile('blobs/sha256/' + receipt['manifest_digest'][7:]))
        config_path = 'blobs/sha256/' + manifest['config']['digest'][7:]
        layers = ['blobs/sha256/' + row['digest'][7:] for row in manifest['layers']]
        descriptor = json.dumps([dict(Config=config_path, RepoTags=[tag], Layers=layers)]).encode()
        child = subprocess.Popen(['docker', 'image', 'load', '--quiet'], stdin=subprocess.PIPE,
                                 stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        try:
            with tarfile.open(fileobj=child.stdin, mode='w|') as target:
                entry = tarfile.TarInfo('manifest.json')
                entry.size = len(descriptor)
                target.addfile(entry, io.BytesIO(descriptor))
                for name in dict.fromkeys([config_path, *layers]):
                    target.addfile(source.getmember(name), source.extractfile(name))
            child.stdin.close()
            child.stdin = None
            stdout, stderr = child.communicate()
            if child.returncode:
                raise PackageDigestError('Docker image load failed: ' + stderr[-2048:].decode(errors='replace'))
        finally:
            if child.poll() is None:
                child.terminate()
            child.wait()
    installed = subprocess.check_output(['docker', 'image', 'inspect', tag, '--format', '{{.Id}}'], text=True).strip()
    if installed != receipt['config_digest']:
        raise PackageDigestError('installed image config differs from verified OCI config')
    return dict(loaded=True, tag=tag, oci=receipt['manifest_digest'], config_digest=installed)


def bind_handoff(
    stage: Mapping,
    metadata: Mapping,
    valid_from_token: int = 0,
    *,
    context_sha: str | None = None,
    build_inputs: Mapping | None = None,
    oci_descriptor: Mapping | None = None,
) -> dict:
    entry = artifact_package_entry(metadata, valid_from_token)
    oci_hex = entry["digest"].hex()
    stage_sha = stage.get("sha256")
    if not isinstance(stage_sha, str) or len(stage_sha) != 64:
        raise PackageDigestError("stage manifest sha256 missing")
    if oci_hex == stage_sha:
        raise PackageDigestError("OCI digest must not be the stage manifest digest")
    if context_sha is not None and oci_hex == context_sha:
        raise PackageDigestError("OCI digest must not be the context tree digest")
    if stage.get('source_dirty'):
        raise PackageDigestError('dirty source cannot produce a package handoff')
    if body_sha256({k: v for k, v in stage.items() if k not in _HASH_SKIP}) != stage_sha:
        raise PackageDigestError('stage manifest content differs')
    if oci_descriptor is not None and oci_descriptor.get('manifest_digest') != 'sha256:' + oci_hex:
        raise PackageDigestError('OCI archive descriptor differs')
    qualified = stage.get('toolchain_profile') == 'sparkperf4'
    if qualified and (oci_descriptor is None or not oci_descriptor.get('native_closure')):
        raise PackageDigestError('qualified prod handoff requires actual final OCI native closure')
    if build_inputs is not None:
        inputs_body = {k: v for k, v in build_inputs.items() if k not in ('sha256', 'wheel_bytes', 'image_digest')}
        if body_sha256(inputs_body) != build_inputs.get('sha256'):
            raise PackageDigestError('build input receipt content differs')
        if oci_hex == build_inputs['sha256']:
            raise PackageDigestError('OCI digest must not be the build input digest')
        staged = {row['path']: row['sha256'] for row in stage['files']}
        wheel_rel = ('docker/participant/requirements-sparkperf4-wheels.lock' if qualified
                     else 'docker/participant/requirements-spark-wheels.lock')
        pin_paths = ('pyproject.toml', 'uv.lock', 'pxp2p/Cargo.lock',
                     'docker/participant/requirements-sparkperf4.lock' if qualified else 'docker/participant/requirements-spark.lock',
                     'mesh/participant/backends/spark_native/build_native.py', wheel_rel)
        if qualified:
            pin_paths += ('docker/participant/Dockerfile.sparkperf4', 'mesh/backends/spark_gb10/tools/build_native.py')
        staged[wheel_rel] = stage.get('wheel_lock_sha256')
        if build_inputs.get('source_pins') != {rel: staged.get(rel) for rel in pin_paths}:
            raise PackageDigestError('staged source package pins differ from build inputs')
    return {
        "digest": oci_hex,
        "digest_bytes": 32,
        "valid_from_token": entry["valid_from_token"],
        "oci": "sha256:" + oci_hex,
        "stage_sha256": stage_sha,
        "context_sha256": context_sha,
        "source_ref": stage.get("source_ref"),
        "source_tree": stage.get("source_tree"),
        "build_inputs": build_inputs,
        "oci_descriptor": oci_descriptor,
    }


def compare_image_metadata(
    first: Mapping,
    second: Mapping,
    *,
    stage_sha: str | None = None,
) -> str:
    left = accept_image_metadata(first)
    right = accept_image_metadata(second)
    if stage_sha is not None and (left.hex() == stage_sha or right.hex() == stage_sha):
        raise PackageDigestError("OCI digest must not be the stage manifest digest")
    if left != right:
        raise PackageDigestError("OCI digests differ")
    return "sha256:" + left.hex()


def plan_document() -> dict:
    commands = package_commands()
    return {
        "executed": False,
        "architecture": ARCHITECTURE,
        "capacity_class": CAPACITY_CLASS,
        "image_digest": None,
        "builder": commands["builder"],
        "preflight": commands["preflight"],
        "build": commands["build"],
        "prepare": commands["prepare"],
        "load": commands["load"],
        "rebuild": commands["rebuild"],
        "compare": commands["compare"],
        "native_build": commands["native_build"],
        "h04": commands["h04"],
        "install_argv": install_argv("prod"),
        "restart_argv": restart_argv(),
        "evidence_argv": evidence_argv(),
    }


def _dump(doc: Mapping) -> str:
    return json.dumps(doc, sort_keys=True, separators=(",", ":"), ensure_ascii=True) + "\n"


def _load_json(path: Path) -> dict:
    if not path.is_file():
        raise PackageDigestError(f"incomplete: {path} missing")
    return json.loads(path.read_text(encoding="utf-8"))


def _out_outside(dest: Path, out: Path) -> None:
    dest_res = dest.resolve()
    out_res = out.resolve()
    if out_res == dest_res or dest_res in out_res.parents:
        raise ConfigError("manifest output must not be inside the build context")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="participant_stage")
    sub = parser.add_subparsers(dest="cmd", required=True)

    manifest = sub.add_parser("manifest")
    manifest.add_argument("--class-id", default=CAPACITY_CLASS)
    manifest.add_argument("--image-class", default="prod")
    manifest.add_argument("--out", type=Path)

    sub.add_parser("plan")
    sub.add_parser("verify-builder")
    load = sub.add_parser('load-image')
    load.add_argument('--metadata', type=Path, required=True)
    load.add_argument('--oci', type=Path, required=True)
    load.add_argument('--tag', required=True)

    stage = sub.add_parser("stage")
    stage.add_argument("--class-id", required=True)
    stage.add_argument("--image-class", default="prod")
    stage.add_argument("--dest", type=Path, required=True)
    stage.add_argument("--out", type=Path, required=True)

    accept = sub.add_parser("accept-image")
    accept.add_argument("--metadata", type=Path, required=True)
    accept.add_argument("--stage", type=Path, required=True)
    accept.add_argument("--context-sha", type=Path)
    accept.add_argument("--valid-from-token", type=int, default=0)
    accept.add_argument("--handoff", type=Path)
    accept.add_argument("--build-inputs", type=Path)
    accept.add_argument("--oci", type=Path)

    compare = sub.add_parser("compare-images")
    compare.add_argument("--first", type=Path, required=True)
    compare.add_argument("--second", type=Path, required=True)
    compare.add_argument("--stage", type=Path)
    compare.add_argument("--second-stage", type=Path)
    compare.add_argument("--first-handoff", type=Path)
    compare.add_argument("--second-handoff", type=Path)
    compare.add_argument("--first-oci", type=Path)
    compare.add_argument("--second-oci", type=Path)

    context = sub.add_parser("context-sha")
    context.add_argument("--dest", type=Path, required=True)
    context.add_argument("--out", type=Path, required=True)

    inputs = sub.add_parser("verify-build-inputs")
    inputs.add_argument("--bundle", type=Path, required=True)
    inputs.add_argument("--cutlass", type=Path, required=True)
    inputs.add_argument("--dest", type=Path)
    inputs.add_argument("--out", type=Path, required=True)

    args = parser.parse_args(argv)
    try:
        if args.cmd == "verify-builder":
            verify_cpu_builder()
            return 0
        if args.cmd == 'load-image':
            sys.stdout.write(_dump(load_oci_image(args.oci, _load_json(args.metadata), args.tag)))
            return 0
        if args.cmd == "plan":
            sys.stdout.write(_dump(plan_document()))
            return 0
        if args.cmd == "verify-build-inputs":
            doc = verify_build_inputs(args.bundle, cutlass=args.cutlass, dest=args.dest)
            args.out.write_text(_dump(doc), encoding="utf-8")
            return 0
        if args.cmd == "manifest":
            doc = stage_manifest(args.class_id, image_class=args.image_class)
            text = _dump(doc)
            if args.out:
                args.out.write_text(text, encoding="utf-8")
            else:
                sys.stdout.write(text)
            return 0
        if args.cmd == "stage":
            _out_outside(args.dest, args.out)
            doc = stage_manifest(
                args.class_id, dest=args.dest, image_class=args.image_class
            )
            args.out.write_text(_dump(doc), encoding="utf-8")
            return 0
        if args.cmd == "context-sha":
            _out_outside(args.dest, args.out)
            sha = context_sha256(args.dest)
            args.out.write_text(_dump({
                "format": "linuxpkg-context-sha-v1",
                "sha256": sha,
                "image_digest": None,
            }), encoding="utf-8")
            return 0
        if args.cmd == "accept-image":
            metadata = _load_json(args.metadata)
            stage_doc = _load_json(args.stage)
            context_sha = None
            if args.context_sha is not None:
                context_doc = _load_json(args.context_sha)
                context_sha = context_doc.get("sha256")
                if not isinstance(context_sha, str):
                    raise PackageDigestError("context sha missing")
            handoff = bind_handoff(
                stage_doc, metadata, args.valid_from_token, context_sha=context_sha,
                build_inputs=_load_json(args.build_inputs) if args.build_inputs is not None else None,
                oci_descriptor=verify_oci_archive(args.oci, metadata) if args.oci else None,
            )
            if args.handoff is not None:
                # Hex text is what ceremony._b32 accepts. The 32 raw bytes stay
                # in artifact_package_entry for the in-process caller.
                args.handoff.write_text(_dump(handoff), encoding="utf-8")
            sys.stdout.write(handoff["oci"] + "\n")
            return 0
        if args.cmd == "compare-images":
            if not args.first.is_file() or not args.second.is_file():
                sys.stderr.write("incomplete: metadata missing\n")
                return 2
            stage_sha = None
            if args.stage is not None:
                if not args.stage.is_file():
                    sys.stderr.write("incomplete: stage manifest missing\n")
                    return 2
                stage_sha = _load_json(args.stage).get("sha256")
            if any((args.second_stage, args.first_handoff, args.second_handoff)):
                if not all((args.stage, args.second_stage, args.first_handoff, args.second_handoff)):
                    raise PackageDigestError("both stages and handoffs required")
                left_stage, right_stage = _load_json(args.stage), _load_json(args.second_stage)
                if left_stage != right_stage or left_stage.get("source_dirty") is not False:
                    raise PackageDigestError("source stages differ or source is dirty")
                handoffs = [_load_json(p) for p in (args.first_handoff, args.second_handoff)]
                if handoffs[0] != handoffs[1]:
                    raise PackageDigestError("build handoffs differ")
                for handoff, meta in zip(handoffs, (args.first, args.second)):
                    expected = bind_handoff(left_stage, _load_json(meta), handoff.get("valid_from_token"),
                                            context_sha=handoff.get("context_sha256"),
                                            build_inputs=handoff.get("build_inputs"),
                                            oci_descriptor=handoff.get("oci_descriptor"))
                    if handoff != expected or not handoff.get("context_sha256") or not handoff.get("build_inputs"):
                        raise PackageDigestError("handoff binding incomplete or differs")
            if args.first_oci or args.second_oci:
                if not (args.first_oci and args.second_oci):
                    raise PackageDigestError('both OCI archives required')
                receipts = [verify_oci_archive(path, _load_json(meta)) for path, meta in
                            ((args.first_oci, args.first), (args.second_oci, args.second))]
                if receipts[0] != receipts[1]:
                    raise PackageDigestError('OCI exports differ')
            sys.stdout.write(compare_image_metadata(
                _load_json(args.first), _load_json(args.second), stage_sha=stage_sha
            ) + "\n")
            return 0
    except (ConfigError, PackageDigestError) as exc:
        sys.stderr.write(str(exc) + "\n")
        return 1
    except json.JSONDecodeError as exc:
        sys.stderr.write(f"incomplete: metadata is not json: {exc}\n")
        return 2
    except (OSError, KeyError, TypeError, ValueError, zipfile.BadZipFile, tarfile.TarError, subprocess.CalledProcessError) as exc:
        sys.stderr.write(f"incomplete: package input unavailable or invalid ({type(exc).__name__})\n")
        return 2
    return 2


if __name__ == "__main__":
    sys.exit(main())
