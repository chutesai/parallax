"""M1/T01 black-box CPU qualification.

    python -m ops.qual.dyn_fin.m1 --cpu --steps 4 --participants 2 \\
        --relay-count 3 --out <fresh-dir>

Black-box rule: this driver uses production subprocess commands
(production artifact CLI, ``mesh.runtime.backbone.run_backbone`` relays,
``mesh.node_supervisor`` participants running the actual trainer script).
It imports no trainer, relay, or test-helper module, installs no provider
callback, writes no control row, and passes no etcd endpoint to a trainer.

Preflight records source observations. The ordinary command builds and
verifies an installed CPU package, then starts a real production session.
Runtime refusals and missing causal evidence remain nonzero. Source and
byte-consistency checks alone never qualify T01.
"""

from __future__ import annotations

import argparse
import ast
import ctypes
import errno
import hashlib
import json
import os
import select
import shutil
import signal
import stat
import subprocess
import sys
import tempfile
import threading
import time
from contextlib import ExitStack, contextmanager
from dataclasses import asdict, dataclass, field
from functools import cache
from pathlib import Path

from ops.fleet.local_etcd import etcd_path

EXIT_OK = 0
EXIT_FAILED = 1
EXIT_CONFIG = 2
EXIT_INCOMPLETE = 3

# Unsigned source proposal aligned with artifactfix's cpu_seal. Only signed
# RunObject/recipe bytes can authorize execution of these dimensions.
FROZEN_PRODUCTION_SHAPE = "fine3_f7168_k10"
SIM_MODEL_CONFIG = {
    "execution_profile": "cpu",
    "shape_id": "fin-cpu-tiny-v1",
    "hidden": 2,
    "sequence_length": 8,
    "adapter_rank": 2,
    "vocab": 201216,
    "steps": 3,
}

TRAINER_SCRIPT = "scripts/experiment_local_parallax_c_sweep.py"
RELAY_MODULE = "mesh.runtime.backbone.run_backbone"
PARTICIPANT_MODULE = "mesh.node_supervisor"
ARTIFACT_MODULE = "ops.fleet.artifacts"
SIDECAR_MODULE = "mesh.runtime.backbone.dyn_relay.sidecar"
SOURCE_PATHS = (
    "ops/qual/dyn_fin/m1.py", TRAINER_SCRIPT,
    "mesh/runtime/backbone/run_backbone.py",
    "mesh/node_supervisor/__main__.py", "mesh/node_supervisor/ranks.py",
    "mesh/runtime/fleet_provider.py",
    "mesh/runtime/backbone/dyn_relay/runtime.py",
    "mesh/runtime/backbone/dyn_relay/config.py",
    "mesh/runtime/backbone/dyn_relay/composition.py",
    "mesh/runtime/backbone/dyn_relay/sidecar.py",
    "ops/fleet/artifacts/__main__.py", "ops/fleet/artifacts/cli.py",
    "ops/fleet/artifacts/ceremony.py", "ops/fleet/artifacts/policy.py",
    "mesh/control/schema.py", "ops/fleet/drain.py",
    "ops/fleet/artifacts/v2.py", "ops/fleet/artifacts/layout.py",
    "mesh/runtime/fleet_owner.py", "mesh/runtime/fleet_drain.py",
    "mesh/runtime/opening_provider.py", "mesh/runtime/committed_reads.py",
    "mesh/node_supervisor/rank_bridge.py", "mesh/node_supervisor/supervisor.py",
    "ops/fleet/test_environment.py", "ops/fleet/local_etcd.py", "ops/build/participant_macos.py",
    "mesh/data/tiles.py",
    "mesh/control/services/genesis_producers.py", "ops/qual/dyn_fin/cpu.py",
    # Checkout modules loaded by the installed controller's launcher,
    # campaign deadline, process owner and certified topology readers.
    "ops/qual/__init__.py", "ops/qual/dyn_fin/__init__.py",
    "ops/qual/dyn_drills/__init__.py", "ops/qual/dyn_drills/support.py",
    "ops/qual/dyn_sim/__init__.py", "ops/qual/dyn_sim/process.py", "ops/qual/dyn_sim/_exec.py",
    "ops/qual/dyn_netqual/__init__.py", "ops/qual/dyn_netqual/commands.py",
    "ops/qual/dyn_netqual/errors.py", "ops/qual/dyn_netqual/jsonio.py",
    "ops/qual/dyn_netqual/topology.py", "ops/qual/relay_authority.py",
    "ops/qual/dyn_fin/control_tamper.py",
    "ops/qual/dyn_fin/control_stopped_trainer.py",
    "ops/qual/dyn_fin/topologies/local-cpu.json",
    "pxp2p/Cargo.toml", "pxp2p/Cargo.lock", "pxp2p/build.rs",
)

# Stand-ins named by FLEET_AUDIT_r1 section 2. Detected by AST import /
# attribute scan (never substring, so this list itself cannot self-match).
PROHIBITED_IMPORT_ROOTS = ("tests", "ops.qual.dyn_sim", "ops.qual.dyn_drills")
PROHIBITED_NAMES = frozenset({
    "SinkSidecar", "ComposedRelayRuntime", "LoopbackHTTPServer",
    "_set_dyn_data_seam_provider", "_set_dyn_owner_seam_provider",
    "_set_dyn_faa_seam_provider", "_set_dyn_opening_seam_provider",
    "RankBroadcast", "run_ranks", "WorkChecks", "ByteReplicas",
    "project_relay_auth", "change_voters",
})


@dataclass(frozen=True)
class CausalStep:
    step_id: str
    description: str
    evidence: str  # byte/state result required, not an event string


CAUSAL_STEPS: tuple[CausalStep, ...] = (
    CausalStep("signed_join", "signed Join admitted",
               "join certificate bytes verify against control-service cert"),
    CausalStep("issued_grant", "grant issued by production G authority",
               "grant row bound to participant/incarnation and corpus range"),
    CausalStep("trained_parameter_change", "CPU forward/backward/optimizer step",
               "parameter bytes differ from pre-step bytes (hash)"),
    CausalStep("actual_token_complete", "grant completed with actual tokens",
               "Complete records actual productive token count > 0"),
    CausalStep("signed_upload", "contribution uploaded",
               "signed envelope verifies; payload CID matches bytes"),
    CausalStep("two_copy_receipt_fold_head", "two-copy receipt and committed fold head",
               "receipt at r=2; committed head/G advance from genesis"),
    CausalStep("second_participant_sync_install", "second participant syncs",
               "second participant installs the committed head bytes exactly"),
    CausalStep("progress_heartbeat", "progress-backed heartbeat",
               "heartbeat carries the trained progress counters, signed"),
    CausalStep("drain_handoff_leave", "operator drain, exact handoff, leave",
               "drained owner's state bytes equal adopted state; session closed"),
)


@dataclass(frozen=True)
class Capability:
    cap_id: str
    ok: bool
    detail: str
    owner: str  # receiving lane for the request when missing
    scope: str = "runtime_prerequisite"


@dataclass(frozen=True)
class Config:
    cpu: bool
    steps: int
    participants: int
    relay_count: int
    out: Path
    preflight_only: bool = False


@dataclass
class PlannedProcess:
    name: str
    argv: list[str]
    env: dict[str, str] = field(default_factory=dict)
    blocked_by: tuple[str, ...] = ()
    managed_by: str = "driver"


class ConfigError(ValueError):
    pass


def repo_root() -> Path:
    return Path(__file__).resolve().parents[3]


# ---------------------------------------------------------------- argv ---

def parse_args(argv: list[str] | None = None) -> Config:
    parser = argparse.ArgumentParser(
        prog="ops.qual.dyn_fin.m1",
        allow_abbrev=False,
        description="M1/T01 CPU qualification; incomplete mounts remain nonzero")
    parser.add_argument("--cpu", action="store_true",
                        help="required: M1 is the CPU loop only")
    parser.add_argument("--steps", type=int, default=3)
    parser.add_argument("--participants", type=int, default=2)
    parser.add_argument("--relay-count", type=int, default=3)
    parser.add_argument("--out", required=True, help="fresh output directory")
    parser.add_argument("--preflight-only", action="store_true",
                        help="stop after preflight (still incomplete if caps missing)")
    args = parser.parse_args(argv)
    cfg = Config(cpu=args.cpu, steps=args.steps, participants=args.participants,
                 relay_count=args.relay_count, out=Path(args.out).absolute(),
                 preflight_only=args.preflight_only)
    validate_config(cfg)
    return cfg


def validate_config(cfg: Config) -> None:
    if not cfg.cpu:
        raise ConfigError("--cpu is required (M1 is the CPU loop; no GPU leg)")
    if not 1 <= cfg.steps <= 1000:
        raise ConfigError(f"--steps must be in [1, 1000], got {cfg.steps}")
    if not 2 <= cfg.participants <= 8:
        raise ConfigError(
            "--participants must be in [2, 8] (bounded second-participant sync/install "
            f"cannot be observed with {cfg.participants})")
    if cfg.relay_count not in (3, 5, 7):
        raise ConfigError(
            f"--relay-count must be 3, 5 or 7 (bounded etcd voters), got {cfg.relay_count}")
    if any(p.is_symlink() for p in (cfg.out, *cfg.out.parents)):
        raise ConfigError(f"--out must be fresh, with no symlink components: {cfg.out}")
    if cfg.out.exists():
        raise ConfigError(f"--out must be fresh (existing path refused): {cfg.out}")


# ------------------------------------------------------- prohibited scan ---

def prohibited_violations(source_path: Path) -> list[str]:
    """AST scan: no test-helper imports, no provider-setter / stand-in names."""
    tree = ast.parse(source_path.read_text(encoding="utf-8"), filename=str(source_path))
    bad: list[str] = []
    def banned_name(name: str) -> bool:
        return name in PROHIBITED_NAMES or name.startswith("Fixture")

    def banned_import(name: str) -> bool:
        return any(name == root or name.startswith(root + ".")
                   for root in PROHIBITED_IMPORT_ROOTS)

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if banned_import(alias.name):
                    bad.append(f"import {alias.name}")
        elif isinstance(node, ast.ImportFrom) and node.module:
            if banned_import(node.module):
                bad.append(f"from {node.module} import ...")
            for alias in node.names:
                if banned_name(alias.name):
                    bad.append(f"imported name {alias.name}")
        elif isinstance(node, ast.Name) and banned_name(node.id):
            bad.append(f"name {node.id}")
        elif isinstance(node, ast.Attribute) and banned_name(node.attr):
            bad.append(f"attribute {node.attr}")
        elif isinstance(node, ast.Call):
            func = node.func
            name = func.id if isinstance(func, ast.Name) else getattr(func, "attr", "")
            if name in ("__import__", "import_module", "getattr"):
                for arg in node.args:
                    if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                        if banned_import(arg.value) or banned_name(arg.value):
                            bad.append(f"{name} {arg.value}")
        elif isinstance(node, ast.ClassDef):
            for base in node.bases:
                if getattr(base, "id", getattr(base, "attr", "")) == "RelayRuntime":
                    bad.append("RelayRuntime subclass")
    return bad


# ------------------------------------------------------------ preflight ---

def _read(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return ""


def _cli_literals(path: Path, method: str = "add_argument") -> set[str]:
    """Inspect one public parser, without importing it or searching a tree."""
    try:
        tree = ast.parse(_read(path), filename=str(path))
    except SyntaxError:
        return set()
    return {arg.value for node in ast.walk(tree)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
            and node.func.attr == method
            for arg in node.args if isinstance(arg, ast.Constant) and isinstance(arg.value, str)}


def _exe(path: str | None) -> bool:
    return bool(path) and os.path.isfile(path) and os.access(path, os.X_OK)


def binary_paths(env: dict[str, str]) -> dict[str, str]:
    search = env.get("PATH", "")
    return {
        "etcd": str(etcd_path(env)),
        "pxp2p": env.get("PARALLAX_PXP2P") or shutil.which("pxp2p", path=search)
                 or "/opt/parallax/bin/pxp2p",
    }


def cpu_recipe_steps(root: Path, *, requested: int = 3) -> int | None:
    """Read the literal owner seal without importing trainer/runtime code.

    This is source evidence; unknown/nonliteral recipes stay unavailable.
    """
    try:
        tree = ast.parse(_read(root / 'ops/fleet/artifacts/v2.py'))
        functions = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}
        author = functions.get('_model_documents')
        if requested == 4:
            later = functions.get('cpu_safe_point_recipe')
            if author is None or later is None or not any(isinstance(n, ast.Call)
                    and isinstance(n.func, ast.Name) and n.func.id == later.name for n in ast.walk(author)):
                return None
            for node in ast.walk(later):
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == 'update':
                    for keyword in node.keywords:
                        if keyword.arg == 'steps':
                            value = ast.literal_eval(keyword.value)
                            return value if type(value) is int and value == 4 else None
            return None
        recipe = functions.get('trainer_component_cids')
        if author is not None and recipe is not None and any(
                isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
                and n.func.id == 'cpu_three_step_recipe' for n in ast.walk(author)):
            for node in ast.walk(recipe):
                if isinstance(node, ast.Dict):
                    for key, value in zip(node.keys, node.values):
                        if isinstance(key, ast.Constant) and key.value == 'steps':
                            result = ast.literal_eval(value)
                            return result if type(result) is int and result > 0 else None
        function = next(n for n in tree.body if isinstance(n, ast.FunctionDef)
                        and n.name == 'cpu_seal')
        for node in function.body:
            if (isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'recipe'
                    for t in node.targets) and isinstance(node.value, ast.Call)
                    and isinstance(node.value.func, ast.Name) and node.value.func.id == 'dict'):
                value = next(k.value for k in node.value.keywords if k.arg == 'steps')
                result = ast.literal_eval(value)
                return result if type(result) is int and result > 0 else None
    except (SyntaxError, StopIteration, ValueError, TypeError):
        pass
    return None


def rank_argv_surface(root: Path) -> bool:
    try:
        tree = ast.parse(_read(root / 'mesh/node_supervisor/__main__.py'))
    except SyntaxError:
        return False
    return any(isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
        and n.func.attr == 'add_argument' and any(isinstance(a, ast.Constant)
        and a.value == '--rank-cmd' for a in n.args) and any(k.arg == 'nargs'
        and isinstance(k.value, ast.Attribute) and isinstance(k.value.value, ast.Name)
        and k.value.value.id == 'argparse' and k.value.attr == 'REMAINDER'
        for k in n.keywords) for n in ast.walk(tree))


def preflight(root: Path, env: dict[str, str] | None = None, *, steps: int = 3) -> list[Capability]:
    env = dict(os.environ if env is None else env)
    caps: list[Capability] = []

    binaries = binary_paths(env)
    etcd = binaries["etcd"]
    caps.append(Capability(
        "etcd_binary", _exe(etcd),
        f"etcd={etcd!r}", "merge"))

    pxp2p = binaries["pxp2p"]
    caps.append(Capability(
        "pxp2p_binary", _exe(pxp2p),
        f"pxp2p={pxp2p!r} (supervisor --pxp2p / PARALLAX_PXP2P)", "artifacts"))

    sealed_steps = cpu_recipe_steps(root, requested=steps)
    caps.append(Capability('cpu_recipe_steps', sealed_steps == steps,
        f'ops/fleet/artifacts/v2.py authorizing recipe steps={sealed_steps}; requested={steps}; '
        'unsigned overrides forbidden; source only', 'artifacts', 'source_surface'))
    caps.append(Capability('participant_rank_argv', rank_argv_surface(root),
        'nodefix merged literal argparse.REMAINDER forwarding; source only; '
        'production parser regression in fin_m1finish', 'node', 'source_surface'))

    # These are SOURCE observations, never proof of a production runtime mount.
    # No recursive searches: W2-W6 owners publish new public contracts explicitly.
    for cap_id, path, required, owner, method in (
        ("relay_cli", "mesh/runtime/backbone/run_backbone.py",
         {"--dyn-enable", "--self", "--port"}, "services", "add_argument"),
        ("participant_cli", "mesh/node_supervisor/__main__.py",
         {"--cpu", "--rank-cmd", "--ranks", "--bootstrap"}, "node", "add_argument"),
        ("artifact_cli", "ops/fleet/artifacts/cli.py",
         {"prepare", "assemble", "validate", "mint-token"}, "artifacts", "add_parser"),
        ("relay_sidecar_cli", "mesh/runtime/backbone/dyn_relay/sidecar.py",
         {"--listen-host", "--listen-port", "--run-dir", "--pxp2p"}, "relay", "add_argument"),
    ):
        available = _cli_literals(root / path, method)
        caps.append(Capability(cap_id, required <= available,
            f"{path}: source only; missing parser entries={sorted(required - available)}; "
            "runtime unverified", owner, "source_surface"))
    trainer = _read(root / TRAINER_SCRIPT)
    caps.append(Capability(
        "trainer_cpu_steps",
        '"--steps"' in trainer and '"cpu"' in trainer,
        "trainer --steps and CPU fallback source present; signed tiny main loop unverified",
        "participant", "source_surface"))

    provider = _read(root / "mesh/runtime/fleet_provider.py")
    caps.append(Capability("trainer_data_provider",
        "def install_rank_provider(" in provider and "trainer._set_dyn_data_seam_provider(provider)" in provider
        and "install_rank_provider(sys.modules[__name__], os.environ)" in trainer,
        "fleet_provider.py:install_rank_provider -> trainer main L2; source only, runtime unverified",
        "participant", "source_surface"))
    for cap_id, setter in (
            ("trainer_owner_provider", "_set_dyn_owner_seam_provider"),
            ("trainer_opening_provider", "_set_dyn_opening_seam_provider"),
            ("trainer_faa_provider", "_set_dyn_faa_seam_provider")):
        detail = ("OpeningObserve/OpeningReady duplex and durable READY handles are available; "
                  "locked trainer caller and full F readiness source remain unmounted"
                  if cap_id == 'trainer_opening_provider' else
                  f"required public production mount contract for {setter} not bound in M1; "
                  "RankFleetProvider.require_mounts refuses absent TrainerMounts; trainerfinish "
                  "transport is not capture/fold/install/READY/FAA execution")
        caps.append(Capability(
            cap_id, False,
            detail,
            "participant"))

    composition = _read(root / "mesh/runtime/backbone/dyn_relay/composition.py")
    runtime = _read(root / "mesh/runtime/backbone/dyn_relay/runtime.py")
    caps.append(Capability(
        "relay_service_composition", "class ServiceComposition:" in composition
        and "ServiceComposition(self, service_inputs)" in runtime,
        "dyn_relay/composition.py:ServiceComposition exists; default ServiceInputs "
        "still requires qualified planner/opening/FAA producers; source only", "services", "source_surface"))

    # Explicit integration blockers stay closed until the owning lane publishes
    # its contract and the driver binds it. A grep hit can never open this gate.
    for cap_id, owner, detail in (
        ("signed_cpu_sim_artifacts", "artifacts",
         "production_session binds a verified installed sim artifact to its signed RunObject; "
         "M1 has no qualified class/source bundle or automatic artifact lifecycle; "
         "requested steps must equal signed recipe"),
        ("trainer_signed_cpu_main", "participant",
         "trainer --fleet-cpu supports --steps but require_mounts refuses missing providers; "
         "v2 full main explicitly refuses missing producers; signed three- and four-step recipes supported; "
         "native C17/C18 hardware is not a prerequisite"),
        ("relay_authority_producers", "services",
         "run_backbone must construct authenticated ServiceInputs for planner/placement/opening/FAA "
         "and real G throughput/work-proof inputs; M1 supplies no callbacks"),
        ("relay_sidecar_mount", "services",
         "run_backbone owns certified sidecar lifecycle, but cold v2 elections cannot obtain "
         "the first current eligibility/head cut; three real sidecars remain unobserved"),
        ("owner_byte_producer", "owner",
         "ownerfinish producer and trainerfinish transport merged; actual numerical "
         "capture/fold/second install remains unmounted; "
         "need signed payload CID, two distinct receipt copies and committed head/G bytes"),
        ("opening_byte_producer", "opening",
         "genesis_producers.py/opening_provider.py public epoch1 own/head/READY API not bound in M1; "
         "no seeded rows or inferred TRAINING"),
        ("faa_work_producer", "faa",
         "fleet_faa.py/work_proof.py public actual-G-receipt producer not bound in M1; no WorkChecks"),
        ("operator_drain_cli", "drain",
         "ops.fleet.drain/run_lifecycle merged; supervisor.drain_lifecycle and "
         "TrainerControls.drain_source remain unmounted; "
         "need exact held-block handoff then committed departure/fence and loss of authorization"),
    ):
        caps.append(Capability(cap_id, False, detail, owner))

    caps.append(Capability('causal_observer_exports', False,
        'no production export of accepted committed cuts, productive unmasked work, exact '
        'installed full-state bytes and post-departure authorization; event strings do not qualify',
        'participant'))
    return caps


# ---------------------------------------------------------- launch plan ---

def _closure_targets(authority, run_binding, count: int) -> list[tuple[str, int]]:
    """Public relay endpoints from the caller's verified closure."""
    from ops.qual.relay_authority import RelayAuthority

    if not isinstance(authority, RelayAuthority):
        raise ConfigError("relay authority source-only")
    if not authority.matches(run_binding):
        raise ConfigError("relay authority wrong-run")
    ordered = sorted({(host, port) for _, service, host, port in authority.service_endpoints if service == "bulk"})
    if len(ordered) < count:
        raise ConfigError("relay authority endpoint")
    return ordered[:count]


def build_launch_plan(cfg: Config, *, python: str | None = None,
                      ports: list[int] | None = None,
                      env: dict[str, str] | None = None,
                      authority=None, run_binding=None) -> list[PlannedProcess]:
    """Blocked command drafts, never a claim of executable acceptance.

    Ports are illustrative, not reserved. Sidecars belong to their relay's
    lifecycle; their argv documents the published CLI, not a second launch.
    Signed recipe and mandatory production mounts still need owner closure.
    """
    env = dict(os.environ if env is None else env)
    binaries = binary_paths(env)
    py = python or sys.executable
    need = cfg.relay_count * 4 + cfg.participants
    ports = list(ports) if ports is not None else list(range(29100, 29100 + need))
    if len(ports) < need:
        raise ConfigError(f"need {need} ports, got {len(ports)}")
    if any(type(p) is not int or not 1024 <= p <= 65535 for p in ports) or len(set(ports)) != len(ports):
        raise ConfigError("ports must be unique integers in [1024, 65535]")
    it = iter(ports)
    plan: list[PlannedProcess] = []
    # Complete replacement environment: no inherited provider/PYTHONPATH/etcd
    # configuration can enter a participant or its trainer.
    base_env = {"PATH": env.get("PATH", os.defpath),
                "TMPDIR": str(cfg.out / "tmp"), "TMP": str(cfg.out / "tmp"),
                "TEMP": str(cfg.out / "tmp"), "PYTHONDONTWRITEBYTECODE": "1",
                "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "1",
                "MESH_DYN_WRITE_EVIDENCE": "0", "MESH_DYN_PROVIDER_STRICT": "1"}
    work = cfg.out / "ceremony"
    run_dir = cfg.out / "artifacts"
    for command, flags in (
        ("prepare", ["--spec", str(cfg.out / "spec.json"), "--work", str(work)]),
        ("assemble", ["--work", str(work), "--out", str(run_dir)]),
        ("validate", ["--run-dir", str(run_dir), "--now-ms", str(int(time.time() * 1000)),
                      "--seq-len", str(SIM_MODEL_CONFIG["sequence_length"])]),
    ):
        plan.append(PlannedProcess(f"artifact-{command}",
            [py, "-m", ARTIFACT_MODULE, command, *flags], dict(base_env),
            ("signed_cpu_sim_artifacts", "cpu_recipe_steps")))

    etcd_bin = binaries["etcd"] or "etcd"
    members: list[str] = []
    etcd_ports: list[tuple[int, int]] = []
    for i in range(cfg.relay_count):
        client_port, peer_port = next(it), next(it)
        etcd_ports.append((client_port, peer_port))
        members.append(f"v{i}=http://127.0.0.1:{peer_port}")
    cluster = ",".join(members)
    for i, (client_port, peer_port) in enumerate(etcd_ports):
        plan.append(PlannedProcess(f"etcd-v{i}", [
            etcd_bin, f"--name=v{i}",
            f"--data-dir={cfg.out}/etcd/v{i}",
            f"--listen-client-urls=http://127.0.0.1:{client_port}",
            f"--advertise-client-urls=http://127.0.0.1:{client_port}",
            f"--listen-peer-urls=http://127.0.0.1:{peer_port}",
            f"--initial-advertise-peer-urls=http://127.0.0.1:{peer_port}",
            f"--initial-cluster={cluster}", "--initial-cluster-state=new",
        ], dict(base_env), ("signed_cpu_sim_artifacts",)))

    relay_ports = [next(it) for _ in range(cfg.relay_count)]
    discovery_ports = [next(it) for _ in range(cfg.relay_count)]
    # Illustrative ports stay in the budget. Relay dials come from the closure.
    if len(relay_ports) != cfg.relay_count:
        raise ConfigError("ports")
    targets = _closure_targets(authority, run_binding, cfg.relay_count)
    endpoints = [f"{host}:{port}" for host, port in targets]
    for i, port in enumerate(relay_ports):
        argv = [py, "-m", RELAY_MODULE, "--region", f"relay{i}",
                "--port", str(port), "--self", endpoints[i], "--dyn-enable"]
        for j, ep in enumerate(endpoints):
            if j != i:
                argv += ["--peer", f"{ep}=relay{j}"]
        plan.append(PlannedProcess(
            f"relay{i}", argv,
            env={**base_env, "MESH_DYN_RUN_DIR": str(run_dir),
                 "MESH_DYN_NODE_VOLUME": f"{cfg.out}/relay{i}",
                 "MESH_DYN_BLOB_DIR": f"{cfg.out}/relay{i}/blobs",
                 "MESH_DYN_CONTROL_KEY": f"{work}/control.key",
                 "MESH_DYN_ETCD_ENDPOINTS": ",".join(
                     f"http://127.0.0.1:{p}" for p, _ in etcd_ports)},
            blocked_by=("signed_cpu_sim_artifacts", "relay_authority_producers",
                        "relay_sidecar_mount", "causal_observer_exports")))
        plan.append(PlannedProcess(f"sidecar{i}", [py, "-m", SIDECAR_MODULE,
            "--run-dir", str(run_dir), "--state-dir", f"{cfg.out}/relay{i}/discovery",
            "--node-key", f"{cfg.out}/relay{i}/node.key", "--listen-host", "127.0.0.1",
            "--listen-port", str(discovery_ports[i]), "--pxp2p", binaries["pxp2p"],
            "--blob-dir", f"{cfg.out}/relay{i}/blobs"], dict(base_env),
            ("signed_cpu_sim_artifacts", "relay_sidecar_mount"),
            managed_by=f"relay{i}"))

    # Peer-id suffix must come from the signed, CLI-authored relay record.
    bootstrap_host, bootstrap_port = targets[0]
    bootstrap = f"/ip4/{bootstrap_host}/tcp/{bootstrap_port}/p2p/<signed-relay-peer-id>"
    for i in range(cfg.participants):
        status_port = next(it)
        trainer_argv = [py, TRAINER_SCRIPT, "--fleet-cpu", "--output-dir",
                        f"{cfg.out}/node{i}/trainer", "--steps", str(cfg.steps)]
        argv = [py, "-m", PARTICIPANT_MODULE, "--bootstrap", bootstrap,
                "--volume", f"{cfg.out}/node{i}", "--ranks", "1",
                "--cpu", "--status-port", str(status_port),
                "--rank-cmd", *trainer_argv]
        # Zero trainer etcd: no etcd endpoint env is ever given to a node.
        plan.append(PlannedProcess(f"participant{i}", argv, env={
            **base_env, "PARALLAX_CPU": "1", "PARALLAX_PXP2P": binaries["pxp2p"],
        }, blocked_by=("cpu_recipe_steps", "signed_cpu_sim_artifacts",
                       "trainer_signed_cpu_main", "trainer_owner_provider",
                       "trainer_opening_provider", "trainer_faa_provider", "causal_observer_exports")))
    return plan


# --------------------------------------------------------- owned cleanup ---

class CleanupIncomplete(RuntimeError):
    """A failed identity probe or surviving child cannot qualify as cleanup."""


def _process_alive(pid: int) -> bool:
    try:
        return _process_identity(pid)[3] != 'Z'
    except ProcessLookupError:
        return False


@cache
def _darwin_pidinfo():
    """Bind the libproc ABI once. Each caller supplies a new kernel output buffer."""
    class BsdInfo(ctypes.Structure):
        _fields_ = [(name, ctypes.c_uint32) for name in
            ('flags', 'status', 'xstatus', 'pid', 'ppid', 'uid', 'gid', 'ruid',
             'rgid', 'svuid', 'svgid', 'reserved')] + [
            ('comm', ctypes.c_char * 16), ('name', ctypes.c_char * 32)] + [
            (name, ctypes.c_uint32) for name in ('nfiles', 'pgid', 'pjobc', 'tdev', 'tpgid')] + [
            ('nice', ctypes.c_int32), ('start_sec', ctypes.c_uint64),
            ('start_usec', ctypes.c_uint64)]
    lib = ctypes.CDLL('/usr/lib/libproc.dylib', use_errno=True)
    lib.proc_pidinfo.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_uint64,
                                 ctypes.c_void_p, ctypes.c_int]
    lib.proc_pidinfo.restype = ctypes.c_int
    return BsdInfo, lib.proc_pidinfo


def _process_identity(pid: int) -> tuple[int, int, tuple[int, ...], str]:
    """PPID, PGID, native start token, state; no one-second ps timestamp.

    Darwin layout: SDK sys/proc_info.h struct proc_bsdinfo, PROC_PIDTBSDINFO.
    Linux token: /proc/PID/stat starttime, scoped to this kernel boot.
    Unsupported platforms/probe errors fail closed before signalling.
    """
    if sys.platform == 'darwin':
        info_type, pidinfo = _darwin_pidinfo()
        row = info_type()
        # Setuid helpers such as /bin/ps deny BSDINFO while they run. Allow a
        # bounded observation window for their exit, then require ESRCH or a
        # complete identity. Persistent denial still fails closed; no denied
        # identity is ever used to signal or certify cleanup.
        for attempt in range(20):
            ctypes.set_errno(0)
            count = pidinfo(pid, 3, 0, ctypes.byref(row), ctypes.sizeof(row))
            if count == 0 and ctypes.get_errno() == errno.EPERM and attempt < 19:
                time.sleep(.01)
                continue
            break
        if count == 0 and ctypes.get_errno() in (0, errno.ESRCH, errno.ENOENT):
            raise ProcessLookupError(pid)
        if count != ctypes.sizeof(row) or row.pid != pid:
            raise CleanupIncomplete('native process identity probe failed')
        # SDK sys/proc.h: SSTOP=4, SZOMB=5. Preserve the real suspension
        # state for stopped-rank observations; it still denotes a live owned
        # process for cleanup and never supplies training authority.
        return row.ppid, row.pgid, (row.start_sec, row.start_usec), {4:'T',5:'Z'}.get(row.status,'live')
    if sys.platform.startswith('linux'):
        try:
            raw = Path(f'/proc/{pid}/stat').read_text()
        except FileNotFoundError as exc:
            raise ProcessLookupError(pid) from exc
        fields = raw[raw.rindex(')') + 2:].split()
        return int(fields[1]), int(fields[2]), (int(fields[19]),), fields[0]
    raise CleanupIncomplete('native process identity unsupported on this platform')


@cache
def _darwin_listpids():
    listpids = ctypes.CDLL('/usr/lib/libproc.dylib', use_errno=True).proc_listpids
    listpids.argtypes = [ctypes.c_uint32, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_int]
    listpids.restype = ctypes.c_int
    return listpids


def _darwin_child_pids(parent):
    # libproc's PROC_PPID_ONLY returns bytes. A full buffer may have
    # omitted a child, so grow and query again before returning candidates.
    capacity = 16
    while capacity <= 1 << 20:
        buffer = (ctypes.c_int * capacity)()
        size = ctypes.sizeof(buffer)
        ctypes.set_errno(0)
        used = _darwin_listpids()(6, parent, buffer, size)
        if (used < 0 or used > size or used % ctypes.sizeof(ctypes.c_int)
                or (used == 0 and ctypes.get_errno())):
            raise CleanupIncomplete('native child process enumeration failed')
        if used < size:
            candidates = tuple(buffer[:used // ctypes.sizeof(ctypes.c_int)])
            if any(pid <= 0 for pid in candidates):
                raise CleanupIncomplete('invalid native child process identifier')
            return candidates
        capacity *= 2
    raise CleanupIncomplete('native child process enumeration exceeded its bound')


def _process_ancestry():
    """Return a child lookup shared only within one forest observation."""
    if sys.platform == 'darwin':
        return cache(_darwin_child_pids)
    # Keep this read-only probe on posix_spawn with live gRPC threads.
    out = subprocess.check_output(['/bin/ps', '-ax', '-o', 'pid=,ppid='],
                                  text=True, timeout=2, close_fds=False)
    by_parent = {}
    for line in out.splitlines():
        pid, parent = map(int, line.split())
        by_parent.setdefault(parent, []).append(pid)
    return lambda parent: by_parent.get(parent, ())


def _signal_unreaped_child(proc, pid, sig):
    # A timed Popen.wait polls briefly under this lock. A blocking wait can
    # hold it until the child exits, including when it needs our signal to exit.
    if not proc._waitpid_lock.acquire(timeout=.05):
        return False
    try:
        if proc.returncode is not None or proc.pid != pid:
            return False
        os.kill(pid, sig)
        return True
    finally:
        proc._waitpid_lock.release()


class _ProcessHandle:
    """Creation token is captured once and compared immediately before kill."""
    def __init__(self, pid, *, child=None):
        self.pid = pid
        self.child = child
        # The ancestry watcher and the causal reader can hold this same
        # handle. Keep its exit event and descriptor lifetime together.
        self._handle_lock = threading.RLock()
        self.pidfd = None
        self.exit_queue = None
        self.exited = False
        try:
            # Open the kernel handle first. Even if a PID is reused during
            # the following metadata read, the old pidfd cannot signal it.
            if sys.platform.startswith('linux') and hasattr(os, 'pidfd_open'):
                self.pidfd = os.pidfd_open(pid)
            self.parent_pid, _, self.started, _ = _process_identity(pid)
            if sys.platform == 'darwin':
                import select
                self.exit_queue = select.kqueue()
                event = select.kevent(pid, filter=select.KQ_FILTER_PROC,
                    flags=select.KQ_EV_ADD | select.KQ_EV_ENABLE | select.KQ_EV_ONESHOT,
                    fflags=select.KQ_NOTE_EXIT)
                try:
                    self.exit_queue.control([event], 0, 0)
                except OSError as exc:
                    if exc.errno == errno.ESRCH:
                        raise ProcessLookupError(pid) from exc
                    raise
            # A pidfd can already report its original process dead while the
            # numeric PID lookup above reports the next child's birth. Such a
            # handle must never occupy that next child's cleanup entry.
            if self._exit_observed():
                raise ProcessLookupError(pid)
            # Darwin sampled birth before registering the exit observer.
            if self.exit_queue is not None and _process_identity(pid)[2] != self.started:
                raise ProcessLookupError(pid)
        except BaseException:
            self.close()
            raise

    def _exit_observed(self):
        if self.exited:
            return True
        if self.pidfd is not None:
            poller = select.poll()
            poller.register(self.pidfd, select.POLLIN)
            if poller.poll(0):
                self.exited = True
                self.close()
                return True
        if self.exit_queue is not None:
            for event in self.exit_queue.control(None, 1, 0):
                if event.flags & select.KQ_EV_ERROR:
                    raise CleanupIncomplete('Darwin exit observation failed')
                if event.ident != self.pid or not event.fflags & select.KQ_NOTE_EXIT:
                    raise CleanupIncomplete('unexpected Darwin exit event')
                self.exited = True
                self.exit_queue.close()
                self.exit_queue = None
        return self.exited

    def close(self):
        with self._handle_lock:
            if self.exit_queue is not None:
                self.exit_queue.close()
                self.exit_queue = None
            if self.pidfd is not None:
                os.close(self.pidfd)
                self.pidfd = None

    def is_running(self):
        with self._handle_lock:
            if self._exit_observed():
                return False
            if self.child is not None and self.child.returncode is not None:
                self.exited = True
                self.close()
                return False
            try:
                same_process = _process_identity(self.pid)[2] == self.started
                if not same_process:
                    self.exited = True
                    self.close()
                return same_process
            except ProcessLookupError:
                self.exited = True
                self.close()
                return False

    def status(self):
        row = _process_identity(self.pid)
        if row[2] != self.started:
            raise ProcessLookupError(self.pid)
        return row[3]

    def send_signal(self, sig):
        with self._handle_lock:
            if not self.is_running():
                return False
            if self.pidfd is not None:
                signal.pidfd_send_signal(self.pidfd, sig)
                return True
            if self.child is not None:
                return _signal_unreaped_child(self.child, self.pid, sig)
            # Darwin has no pidfd. Descendant discovery is diagnostic there;
            # production parents must reap their children through owned handles.
            raise CleanupIncomplete('stable descendant signal handle unavailable')

    def children(self, *, children_of=None):
        children = []

        def remember(handle):
            children.append(handle)
            return handle

        try:
            self.observe_children(remember, children_of=children_of)
        except BaseException:
            # A one-shot caller receives no result after a failed scan.
            for handle in children:
                handle.close()
            raise
        return children

    def observe_children(self, remember, *, children_of=None):
        """Transfer each verified handle and traverse the handle its owner retained."""
        if children_of is None:
            children_of = _process_ancestry()
        parents = {self.pid: self}
        while parents:
            next_parents = {}
            for parent, owner in parents.items():
                for pid in children_of(parent):
                    if not owner.is_running():
                        break
                    handle = None
                    try:
                        handle = _ProcessHandle(pid)
                        parent_pid, _, started, _ = _process_identity(pid)
                        if parent_pid == parent and owner.is_running():
                            if handle.started != started:
                                # The ancestry observation belongs to a later
                                # birth. Acquire its kernel handle even if the
                                # verified parent exits after that observation.
                                handle.close()
                                handle = _ProcessHandle(pid)
                                if handle.started != started:
                                    raise CleanupIncomplete('descendant changed again during birth verification')
                            next_parents[pid] = remember(handle)
                            handle = None
                    except ProcessLookupError:
                        continue
                    finally:
                        if handle is not None:
                            handle.close()
            parents = next_parents


def _observe_direct_child(proc):
    """Return (observation complete, kernel handle) for the original Popen."""
    if proc.returncode is not None:
        return True, None
    # waitpid can reap a child before its waiter publishes returncode. During
    # that interval even another direct child can have the same numeric PID.
    if proc._waitpid_lock.locked():
        return False, None
    try:
        handle = _ProcessHandle(proc.pid, child=proc)
    except ProcessLookupError:
        handle = None
        proc.poll()
    # Lookup above can overlap a wait. Commit this observation only while
    # the same Popen is still unreaped. A busy waiter is retried on a scan.
    if not proc._waitpid_lock.acquire(blocking=False):
        if handle is not None:
            handle.close()
        return False, None
    try:
        if proc.returncode is not None:
            if handle is not None:
                handle.close()
            return True, None
        if handle is None:
            raise CleanupIncomplete('cannot record owned process identity')
        if handle.parent_pid != os.getpid():
            handle.close()
            raise CleanupIncomplete('observed process is not the original direct child')
        return True, handle
    finally:
        proc._waitpid_lock.release()


class OwnedProcesses:
    """Graceful production TERM, followed by identity-checked exact-PID cleanup.

    Native process handles retain creation time and check PID reuse when
    sending signals. No PGID is signalled, including after a leader exits.
    Snapshot descendants while parents are alive, across setsid boundaries.
    The production supervisor/relay TERM handler must stop and join its own
    children; forced cleanup is recorded separately from graceful shutdown.
    This tracker cannot certify a daemon forked and reparented between scans.
    """

    def __init__(self) -> None:
        self._procs: dict[int, subprocess.Popen] = {}
        self._pending_roots: set[subprocess.Popen] = set()
        self._identities: dict = {}
        # Keep the actor attribution even after a sampled child detaches or exits.
        self._descendant_roots: dict[tuple[int, tuple[int, ...]], set[subprocess.Popen]] = {}
        self._snapshot_lock = threading.Lock()
        self._lock = threading.RLock()
        self._registration_lock = threading.RLock()
        self._stop = threading.Event()
        self._watcher: threading.Thread | None = None
        self._probe_error: BaseException | None = None
        self.forced_pids: list[int] = []

    def __enter__(self) -> OwnedProcesses:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.cleanup()

    def start(self, argv: list[str], *, cwd: Path, env: dict[str, str],
              stdout=subprocess.DEVNULL) -> subprocess.Popen:
        # The independent control client may already own live gRPC threads.
        # Popen(cwd=..., start_new_session=True) takes the parent's fork path,
        # which can block in gRPC before any Popen timeout is available. A
        # fresh stdlib-only interpreter performs the SAME setsid/chdir/FD
        # isolation, then execs the exact target in the SAME actual Popen PID.
        # Its close-on-exec error pipe preserves real launch-error semantics.
        entry = '''import errno,os,signal,sys
fd=int(sys.argv[2])
try:
    os.set_inheritable(fd,False)
    os.setsid()
    os.chdir(sys.argv[1])
    for name in os.listdir('/dev/fd'):
        other=int(name)
        if other>2 and other!=fd:
            try:os.close(other)
            except OSError as exc:
                if exc.errno!=errno.EBADF:raise
    for name in ('SIGPIPE','SIGXFZ','SIGXFSZ'):
        sig=getattr(signal,name,None)
        if sig is not None:signal.signal(sig,signal.SIG_DFL)
    os.execvpe(sys.argv[3],sys.argv[3:],os.environ)
except BaseException as exc:
    try:os.write(fd,str(exc.errno if isinstance(exc,OSError) else errno.EIO).encode('ascii'))
    finally:os._exit(127)
'''
        rfd, wfd = os.pipe()
        with ExitStack() as launch:
            launch.callback(os.close, rfd)
            try:
                os.set_inheritable(wfd, True)
                proc = subprocess.Popen([sys.executable, '-I', '-S', '-B', '-c', entry,
                    str(cwd), str(wfd), *argv], env=env, stdout=stdout,
                    stderr=subprocess.STDOUT, close_fds=False)
                # The target can already be running when the error pipe is
                # read. Retain its birth throughout the exec handshake.
                launch.enter_context(self._registration(proc))
            finally:
                os.close(wfd)
            # Local launcher resource bound only. No signed operation or
            # numeric/session watchdog receives another deadline here.
            if not select.select([rfd], [], [], 5)[0]:
                raise subprocess.TimeoutExpired(argv, 5)
            error = os.read(rfd, 64)
            if error:
                number = int(error)
                raise OSError(number, os.strerror(number), argv[0])
            return proc

    def _abort_launch(self, proc):
        # Terminate only this unreaped direct child, including when native
        # handle allocation failed. A concurrent wait owns its numeric PID
        # until it has published the status or returned without reaping it.
        if proc.poll() is not None:
            return
        for sig in (signal.SIGTERM, signal.SIGKILL):
            if not proc._waitpid_lock.acquire(timeout=5):
                raise CleanupIncomplete('concurrent wait prevented direct-child rollback')
            try:
                if proc.returncode is not None:
                    return
                try:
                    os.kill(proc.pid, sig)
                except ProcessLookupError:
                    pass
                else:
                    if sig == signal.SIGTERM:
                        self.forced_pids.append(proc.pid)
            finally:
                proc._waitpid_lock.release()
            try:
                proc.wait(timeout=5)
                return
            except subprocess.TimeoutExpired:
                if sig == signal.SIGKILL:
                    raise CleanupIncomplete('direct child survived launch rollback')

    def register(self, proc: subprocess.Popen) -> subprocess.Popen:
        with self._registration(proc):
            return proc

    @contextmanager
    def _registration(self, proc):
        # Serialize publication and rollback of a new original Popen. The
        # descendant watcher keeps its separate snapshot lock and can still
        # observe other registered actors during an aborted child teardown.
        with self._registration_lock:
            try:
                with self._lock:
                    previous = self._procs.get(proc.pid)
                    if previous is not None and previous is not proc:
                        raise CleanupIncomplete('owned process identity already registered')
                if previous is None:
                    self._register(proc)
                yield
            except BaseException:
                try:
                    self._abort_launch(proc)
                except BaseException:
                    # Preserve the original Popen and any acquired birth on
                    # an inconclusive rollback. The next cleanup can retry.
                    with self._lock:
                        if self._watcher is not None and self._watcher.ident is None:
                            self._watcher = None
                    raise
                with self._lock:
                    if self._procs.get(proc.pid) is proc:
                        self._procs.pop(proc.pid)
                        self._pending_roots.discard(proc)
                        handle = self.direct_handle(proc)
                        if handle is not None:
                            del self._identities[handle.pid, handle.started]
                            handle.close()
                    worker = self._watcher
                    if worker is not None and worker.ident is None:
                        self._watcher = None
                    elif not self._procs:
                        self._stop.set()
                        self._watcher = None
                    else:
                        worker = None  # Other original actors retain their watcher.
                if worker is not None and worker.ident is not None:
                    worker.join(timeout=2)
                    if worker.is_alive():
                        self._watcher = worker
                        raise CleanupIncomplete('registration rollback watcher did not stop')
                raise

    def direct_handle(self, proc):
        with self._lock:
            return next((handle for handle in self._identities.values() if handle.child is proc), None)

    def _observe_root(self, proc):
        complete, handle = _observe_direct_child(proc)
        if not complete:
            return
        self._pending_roots.discard(proc)
        if handle is not None:
            key = handle.pid, handle.started
            previous = self._identities.get(key)
            self._identities[key] = handle
            if previous is not None:
                previous.close()

    def _register(self, proc: subprocess.Popen) -> subprocess.Popen:
        with self._snapshot_lock, self._lock:
            self._procs[int(proc.pid)] = proc
            # Keep the original child eligible for a fresh birth observation
            # if both handle allocation and launch rollback are interrupted.
            self._pending_roots.add(proc)
            self._observe_root(proc)
        if self._watcher is None:
            self._stop.clear()
            self._watcher = threading.Thread(target=self._watch, daemon=True,
                                             name='m1-owned-processes')
            self._watcher.start()
        return proc

    def snapshot(self) -> None:
        with self._snapshot_lock:
            try:
                self._snapshot()
            except Exception as exc:
                self._probe_error = exc
                raise

    def _snapshot(self) -> None:
        with self._lock:
            for proc in tuple(self._pending_roots):
                self._observe_root(proc)
            handles = list(self._identities.values())
        children_of = None
        for handle in handles:
            try:
                if not handle.is_running():
                    continue
                roots = ((handle.child,) if handle.child is not None
                         else self._descendant_roots[handle.pid, handle.started])
                if children_of is None: children_of = _process_ancestry()
                def remember(child):
                    key = child.pid, child.started
                    with self._lock:
                        self._descendant_roots.setdefault(key, set()).update(roots)
                        retained = self._identities.setdefault(key, child)
                        if retained is not child:
                            child.close()
                        return retained

                handle.observe_children(remember, children_of=children_of)
            except ProcessLookupError:
                continue

    def _watch(self) -> None:
        while not self._stop.wait(.05):
            try:
                self.snapshot()
            except Exception as exc:
                self._probe_error = exc
                return

    @property
    def pids(self) -> tuple[int, ...]:
        return tuple(sorted(self._procs))

    def cleanup(self, grace_s: float = 5.0, *, drain_groups=()) -> list[int]:
        if self._watcher is None:
            # A retry after the watcher stopped must establish fresh liveness;
            # an old failure is not evidence that a now-reaped child is live.
            self._probe_error = None
        self._stop.set()
        if self._watcher is not None:
            self._watcher.join(timeout=2)
            if self._watcher.is_alive():
                self._probe_error = CleanupIncomplete('descendant identity watcher did not stop')
            else:
                self._watcher = None
        def snapshot():
            try:
                self.snapshot()
            except Exception as exc:
                self._probe_error = exc

        def handles():
            with self._lock:
                return list(self._identities.values())

        def live(handle):
            try:
                return handle.is_running() and handle.status() != 'Z'
            except ProcessLookupError:
                return False
            except Exception as exc:
                self._probe_error = exc
                return True  # Unknown liveness must not short circuit escalation.

        def send(handle, sig):
            if not live(handle):
                return
            try:
                # send_signal independently checks the recorded creation time.
                handle.send_signal(sig)
            except ProcessLookupError:
                return
            except Exception as exc:
                self._probe_error = exc
                # A failed OS probe cannot prevent exact direct-child cleanup.
                proc = handle.child
                if proc is not None and self._procs.get(handle.pid) is proc:
                    try:
                        _signal_unreaped_child(proc, handle.pid, sig)
                    except ProcessLookupError:
                        pass
                    except Exception as fallback_error:
                        self._probe_error = fallback_error

        def terminate_roots(procs):
            for proc in procs:
                handle = self.direct_handle(proc)
                if handle is not None:
                    send(handle, signal.SIGCONT)
                    send(handle, signal.SIGTERM)

        snapshot()
        draining = set()
        for group, grace in drain_groups:
            terminate_roots(group)
            draining.update(group)
            deadline = time.monotonic() + grace
            while any(proc.poll() is None for proc in group) and time.monotonic() < deadline:
                # These original roots can spawn or reap children during drain.
                # Keep observing while their dependencies still serve requests.
                snapshot()
                time.sleep(min(.02, max(0, deadline - time.monotonic())))
        terminate_roots(proc for proc in self._procs.values() if proc not in draining)
        deadline = time.monotonic() + max(0, grace_s)
        while time.monotonic() < deadline:
            snapshot()
            for proc in self._procs.values():
                proc.poll()
            if not any(live(h) for h in handles()):
                break
            time.sleep(min(.02, max(0, deadline - time.monotonic())))
        # Production shutdown had its full grace period. Independently owned
        # child sessions still present are now cleanup failures, never Leave.
        snapshot()
        remaining = [h for h in handles() if live(h)]
        for handle in remaining:
            self.forced_pids.append(handle.pid)
            send(handle, signal.SIGCONT)
            send(handle, signal.SIGTERM)
        end = time.monotonic() + .2
        while remaining and time.monotonic() < end:
            remaining = [h for h in remaining if live(h)]
            time.sleep(.01)
        snapshot()
        unstable_descendants = [h for h in handles() if h.child is None
                                and h.pidfd is None and live(h)]
        for handle in handles():
            if unstable_descendants and handle.child is not None and live(handle):
                # Never orphan children for which Darwin has no stable signal
                # handle. Keep this exact Popen for a subsequent parent-owned
                # shutdown/retry; report cleanup incomplete and retain scratch.
                self._probe_error = CleanupIncomplete('unmanaged descendant prevents parent reap')
                continue
            send(handle, signal.SIGKILL)
        for proc in self._procs.values():
            if unstable_descendants and proc.returncode is None:
                continue
            try:
                proc.wait(timeout=2)
            except Exception as exc:
                self._probe_error = exc
        if any(live(h) for h in handles()) or any(p.returncode is None for p in self._procs.values()):
            raise CleanupIncomplete('owned child identity changed or process survived shutdown') from self._probe_error
        probe_error = self._probe_error
        reaped = [int(p.pid) for p in self._procs.values() if p.poll() is not None]
        self._procs.clear()
        self._pending_roots.clear()
        for handle in handles():
            handle.close()
        self._identities.clear()
        with self._snapshot_lock:
            self._descendant_roots.clear()
        self._probe_error = None
        if probe_error is not None:
            raise CleanupIncomplete('descendant identity probe failed') from probe_error
        return reaped


# ---------------------------------------------------------------- hashes ---

class EvidenceError(ValueError):
    pass


def evidence_bytes(out: Path, reference: dict, *, limit: int = 128 << 20) -> bytes:
    """Bounded openat reads: no traversal, symlinks, devices, FIFOs or hash-only evidence."""
    if not isinstance(reference, dict) or not isinstance(reference.get('path'), str):
        raise EvidenceError('missing local byte reference')
    path = Path(reference['path'])
    if (not path.parts or path.is_absolute() or '..' in path.parts
            or any(p.is_symlink() for p in (out, *out.parents))):
        raise EvidenceError('evidence path must stay inside the output directory')
    digest = reference.get('sha256')
    if not isinstance(digest, str) or len(digest) != 64 or any(c not in '0123456789abcdef' for c in digest):
        raise EvidenceError('missing SHA256 byte commitment')
    descriptors = []
    try:
        directory = os.open(out, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        descriptors.append(directory)
        for part in path.parts[:-1]:
            directory = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=directory)
            descriptors.append(directory)
        fd = os.open(path.parts[-1], os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory)
        descriptors.append(fd)
        meta = os.fstat(fd)
        if not stat.S_ISREG(meta.st_mode) or not 0 < meta.st_size <= limit:
            raise EvidenceError('evidence must be a nonempty bounded regular file')
        with os.fdopen(os.dup(fd), 'rb') as handle:
            data = handle.read(limit + 1)
        if len(data) != meta.st_size or hashlib.sha256(data).hexdigest() != digest:
            raise EvidenceError('evidence bytes differ from SHA256 commitment')
        return data
    except OSError as exc:
        raise EvidenceError('evidence path unavailable or unsafe') from exc
    finally:
        for fd in reversed(descriptors):
            os.close(fd)


def verify_byte_consistency(out: Path, evidence: dict) -> None:
    """Necessary transcript checks, NOT committed authority or T01 acceptance.

    Gate must additionally validate live accepted cuts, signatures, receipt
    inclusion, productive masked-loss execution and authorization loss using
    the production consumers. Local bytes or `verified: true` cannot do that.
    """
    def require(ok, why):
        if not ok:
            raise EvidenceError(why)

    rows = evidence.get('causal_steps_observed', [])
    require(isinstance(rows, list) and all(isinstance(r, dict)
            and isinstance(r.get('step_id'), str) for r in rows), 'invalid causal rows')
    observed = {r.get('step_id'): r for r in rows}
    require(len(rows) == len(observed) == len(CAUSAL_STEPS)
            and set(observed) == {s.step_id for s in CAUSAL_STEPS}, 'missing or duplicate causal steps')
    require(all(r.get('verified') is True for r in rows), 'unverified causal step')
    change = observed['trained_parameter_change']
    before, after = (evidence_bytes(out, change.get(k)) for k in ('before', 'after'))
    require(len(before) == len(after) and before != after, 'unchanged or incompatible parameter bytes')
    for name, raw in (('before', before), ('after', after)):
        require(change.get(name + '_sha256') == hashlib.sha256(raw).hexdigest(), 'parameter hash label differs')
    complete = observed['actual_token_complete']
    tokens = complete.get('actual_tokens')
    require(type(tokens) is int and type(complete.get('productive_tokens_observed')) is int
            and tokens > 0 and tokens == complete['productive_tokens_observed'],
            'no productive unmasked token count')
    require(complete.get('grant_id') is not None and complete.get('grant_id') ==
            observed['issued_grant'].get('grant_id'), 'completion uses another grant')
    fold = observed['two_copy_receipt_fold_head']
    replicas = fold.get('receipt_relay_ids', [])
    receipts = fold.get('receipts', [])
    require(type(replicas) is list and all(isinstance(r, str) for r in replicas)
            and type(receipts) is list and fold.get('copies') == 2
            and len(replicas) == len(set(replicas)) == len(receipts) == 2,
            'exactly two independent copy receipts required')
    receipt_bytes = [evidence_bytes(out, r) for r in receipts]
    require(receipt_bytes[0] != receipt_bytes[1], 'duplicate receipt bytes')
    g0, g1 = fold.get('committed_G_before'), fold.get('committed_G_after')
    require(type(g0) is int and type(g1) is int and 0 <= g0 < g1, 'committed G did not advance')
    head = evidence_bytes(out, fold.get('head'))
    require(fold.get('head_sha256') == hashlib.sha256(head).hexdigest(), 'head hash label differs')
    sync = observed['second_participant_sync_install']
    require(sync.get('installed_head_sha256') == fold['head_sha256'], 'second learner installed another head')
    committed, installed = (evidence_bytes(out, sync.get(k)) for k in ('committed_state', 'installed_state'))
    require(committed == installed, 'installed full state differs from committed bytes')
    # Existing complete-state outer grammar: retain every component, including
    # optimizer/router/intake/lineage, before comparing exact opaque bytes.
    from mesh.wire import cbor
    from mesh.runtime.fleet_formats.adapters import COMPONENTS
    def full_state(raw):
        try:
            state = cbor.decode(raw)
        except cbor.CanonicalError as exc:
            raise EvidenceError('invalid full-state encoding') from exc
        require(type(state) is dict and set(state) == {'block', 'components'}
                and type(state['block']) is int and state['block'] >= 0
                and type(state['components']) is list and len(state['components']) == len(COMPONENTS)
                and all(type(c) is bytes and c for c in state['components']), 'incomplete full-state inventory')
    full_state(committed)
    drain = observed['drain_handoff_leave']
    drained, adopted = (evidence_bytes(out, drain.get(k)) for k in ('drained_state', 'adopted_state'))
    require(drained == adopted, 'handoff state bytes differ')
    require(drained == installed, 'handoff bytes differ from the installed E2 state')
    for key, raw in (('drained_state_sha256', drained), ('adopted_state_sha256', adopted)):
        require(drain.get(key) == hashlib.sha256(raw).hexdigest(), 'handoff hash label differs')
    require(drain.get('session_closed') is True and drain.get('departure_committed') is True
            and drain.get('training_authorized_after_departure') is False,
            'departure or authorization loss absent')

def sha256_file(path: Path) -> str | None:
    if not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def provenance_source_paths(root: Path) -> tuple[str, ...]:
    """Include the original packaged source closure and independent observers.

    The package builder owns its transitive/dynamic handler inventory. Its
    sources are still source evidence, never an installed package digest.
    Observer/control modules execute outside that package and need their own
    exact byte inventory; a new reader or fault must not escape the hash.
    """
    from ops.build.participant_macos import _runtime_closure
    from mesh.participant.backends.mlx_native.package import source_paths

    paths = set(SOURCE_PATHS) | set(_runtime_closure(root)) | {'mesh/wire/_cbor_native.c'}
    paths.update(path.relative_to(root).as_posix()
        for path in source_paths(root/'mesh/participant/backends/mlx_native'))
    paths.update(path.relative_to(root).as_posix() for path in (root/'pxp2p/src').rglob('*.rs'))
    for pattern in ('causal*.py', 'control*.py'):
        for path in (root/'ops/qual/dyn_fin').glob(pattern):
            if path.is_symlink() or not path.is_file():
                raise EvidenceError('unsafe qualification observer/control source')
            paths.add(path.relative_to(root).as_posix())
    return tuple(sorted(paths))


def _source_inventory(root, paths, blobs):
    """Hash each source once, comparing the same bytes with its committed Git blob."""
    sources = {}
    matched = blobs is not None and set(blobs) == set(paths)
    for name in paths:
        path = root / name
        if not path.is_file():
            sources[name] = None
            matched = False
            continue
        sha = hashlib.sha256()
        git_hash = None
        expected = blobs.get(name) if blobs is not None else None
        with path.open('rb') as handle:
            if expected is not None:
                header = f'blob {os.fstat(handle.fileno()).st_size}\0'.encode()
                git_hash = hashlib.new('sha1' if len(expected) == 40 else 'sha256', header)
            for chunk in iter(lambda: handle.read(1 << 20), b''):
                sha.update(chunk)
                if git_hash is not None:
                    git_hash.update(chunk)
        sources[name] = sha.hexdigest()
        if git_hash is not None and (path.is_symlink() or git_hash.hexdigest() != expected):
            matched = False
    return sources, matched


def provenance_hashes(root: Path, env: dict[str, str] | None = None) -> dict:
    env = dict(os.environ if env is None else env)
    binaries = binary_paths(env)
    head: str | None = None
    tree: str | None = None
    dirty: bool | None = None
    paths = provenance_source_paths(root)
    blobs = None
    try:
        # Provenance can be captured by the live independent controller.
        # Keep these read-only probes on posix_spawn: cwd= or PATH lookup
        # inside Popen enters parent fork hooks while real gRPC is active.
        # Git's own -C selects the SAME requested source tree. Python's
        # owned descriptors remain close-on-exec, as in ancestry probes.
        git = shutil.which('git')
        if git is None:
            raise FileNotFoundError('git source provenance unavailable')
        command = [str(Path(git).absolute()), '-C', str(root)]
        out = subprocess.run([*command, "rev-parse", "HEAD"],
                             capture_output=True, text=True, timeout=10, close_fds=False)
        head = out.stdout.strip() or None if out.returncode == 0 else None
        out = subprocess.run([*command, 'rev-parse', f'{head}^{{tree}}'],
                             capture_output=True, text=True, timeout=10, close_fds=False)
        tree = out.stdout.strip() or None if out.returncode == 0 else None
        out = subprocess.run([*command, 'status', '--porcelain=v1', '--untracked-files=all'],
                             capture_output=True, text=True, timeout=10, close_fds=False)
        # The campaign explicitly designates this private subtree for scratch.
        # All tracked changes and every other untracked path still contaminate
        # source provenance, including an untracked test/provider module.
        dirty = any(not line.startswith('?? .artifacts/fin/') for line in out.stdout.splitlines()) \
            if out.returncode == 0 else None
        if dirty is False and tree:
            listing = subprocess.run([*command, 'ls-tree', '-rz', tree, '--', *paths],
                capture_output=True, timeout=10, close_fds=False, check=True)
            blobs = {}
            for entry in listing.stdout.split(b'\0'):
                if entry:
                    meta, name = entry.split(b'\t', 1)
                    mode, kind, oid = meta.split()
                    if kind == b'blob' and mode in (b'100644', b'100755'):
                        blobs[os.fsdecode(name)] = oid.decode('ascii')
    except (OSError, subprocess.SubprocessError):
        head = tree = dirty = None
    sources, matched = _source_inventory(root, paths, blobs)
    return {
        "git_head": head,
        "git_tree": tree, "git_dirty": dirty,
        "untracked_scratch_excluded": ".artifacts/fin/",
        "source_files": sources,
        "source_files_match_git_tree": matched,
        "source_manifest_scope": "package source closure and independent M1 causal observers and controls",
        "source_manifest_sha256": hashlib.sha256(
            json.dumps(sources, sort_keys=True, separators=(",", ":")).encode()).hexdigest(),
        "driver_sha256": sha256_file(Path(__file__).resolve()),
        "trainer_sha256": sha256_file(root / TRAINER_SCRIPT),
        "relay_cli_sha256": sha256_file(root / "mesh/runtime/backbone/run_backbone.py"),
        "participant_cli_sha256": sha256_file(root / "mesh/node_supervisor/__main__.py"),
        "python_sha256": sha256_file(Path(sys.executable)),
        "etcd_sha256": sha256_file(Path(binaries["etcd"])) if binaries["etcd"] else None,
        "pxp2p_sha256": sha256_file(Path(binaries["pxp2p"])),
        # No production package or signed run has been created/executed. Never
        # present a source digest or unsigned proposal as those artifacts.
        "package_sha256": None,
        "run_object_sha256": None,
        "unavailable": {"package_sha256": "production package not staged",
                        "run_object_sha256": "independently signed M1 CPU/sim bundle absent"},
    }


# ------------------------------------------------------------------- run ---

def _publish_reports(out: Path, document: str) -> None:
    """Install both complete files, keeping the original preflight on failure."""
    with ExitStack() as rollback:
        staged = {}
        for name in ('result.json', 'preflight.json'):
            with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=out, delete=False) as handle:
                path = Path(handle.name)
                rollback.callback(path.unlink, missing_ok=True)
                handle.write(document)
            staged[name] = path
        result = out/'result.json'
        staged['result.json'].replace(result)
        rollback.callback(result.unlink, missing_ok=True)
        staged['preflight.json'].replace(out/'preflight.json')
        rollback.pop_all()


def run(argv: list[str] | None = None, *, root: Path | None = None) -> int:
    try:
        cfg = parse_args(argv)
    except ConfigError as exc:
        print(f"CONFIG ERROR: {exc}", file=sys.stderr)
        return EXIT_CONFIG
    except SystemExit as exc:  # argparse usage error / --help
        return int(exc.code or 0) if exc.code in (0, None) else EXIT_CONFIG

    root = root or repo_root()
    violations = prohibited_violations(Path(__file__).resolve())
    if violations:
        print(f"CONFIG ERROR: prohibited stand-in in driver: {violations}",
              file=sys.stderr)
        return EXIT_CONFIG

    try:
        cfg.out.mkdir(parents=True, exist_ok=False)
    except OSError as exc:
        print(f"CONFIG ERROR: cannot create fresh --out: {exc}", file=sys.stderr)
        return EXIT_CONFIG
    caps = preflight(root, steps=cfg.steps)
    try:
        plan = build_launch_plan(cfg)
    except ConfigError as exc:
        if not str(exc).startswith("relay authority"):
            print(f"CONFIG ERROR: {exc}", file=sys.stderr)
            return EXIT_CONFIG
        plan = []
    evidence = {
        "lane": "fin/m1finish", "audit": "T01/M1", "phase": "W7 continuation",
        "result": "INCOMPLETE", "acceptance_pass": False,
        "foundation_readiness": "source preflight only; scoped tests reported separately",
        "audit_completion": "OPEN: production mounts and gate causal execution required",
        "config": {**asdict(cfg), "out": str(cfg.out)},
        "sim_model_config": dict(SIM_MODEL_CONFIG, steps=cfg.steps),
        "sim_config_signed": False,
        "frozen_production_shape": FROZEN_PRODUCTION_SHAPE,
        "causal_steps_required": [asdict(s) for s in CAUSAL_STEPS],
        "causal_steps_observed": [],
        "processes_started": [],
        "capabilities": [asdict(c) for c in caps],
        "launch_plan": [asdict(p) for p in plan],
        "launch_plan_executable": False,
        "ports_reserved": False, "cpu_recipe_steps": cpu_recipe_steps(root, requested=cfg.steps),
        "hashes": provenance_hashes(root),
    }
    (cfg.out / "preflight.json").write_text(
        json.dumps(evidence, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (cfg.out / "unsigned_sim_proposal.json").write_text(
        json.dumps(evidence["sim_model_config"], indent=2, sort_keys=True) + "\n",
        encoding="utf-8")

    missing = [c for c in caps if not c.ok]
    for cap in caps:
        print(f"{'OK       ' if cap.ok else 'MISSING  '} {cap.cap_id}: "
              f"{cap.detail} (owner: {cap.owner})")
    if cfg.preflight_only and missing:
        print(f"RESULT INCOMPLETE: {len(missing)} missing "
              f"capabilit{'y' if len(missing) == 1 else 'ies'}; "
              "T01/M1 NOT PASSED (production acceptance OPEN)")
        return EXIT_INCOMPLETE
    if not cfg.preflight_only:
        from ops.qual.dyn_fin.cpu import QualifiedCpu, execute, implementation
        from mesh.node_supervisor.status_codes import ConfigError as SupervisorConfigError, FirstContactError
        from mesh.wire.status import DynError
        from ops.build.participant_macos import PackageError
        from ops.fleet.artifacts.layout import ArtifactError
        from ops.fleet.test_environment import TestEnvError
        try:
            qualified = execute(root, cfg.out, steps=cfg.steps,
                participants=cfg.participants, relay_count=cfg.relay_count)
            if type(qualified) is not QualifiedCpu or qualified.out != cfg.out.absolute():
                raise EvidenceError('independent causal authorization oracle required for this invocation')
            if qualified.implementation != implementation(evidence['hashes']):
                raise EvidenceError('committed implementation differs from preflight')
            transcript = qualified.transcript
            verify_byte_consistency(cfg.out, transcript)
            authority = transcript['baseline']
            # Keep the refusal report intact until both outputs are published.
            passed = dict(evidence, hashes=dict(evidence['hashes'], package_sha256=authority['package_sha256'],
                run_object_sha256=authority['run_object_sha256'], pxp2p_sha256=qualified.transport_sha256,
                unavailable={}))
            passed['source_preflight'] = {key: passed.pop(key) for key in
                ('capabilities', 'launch_plan', 'launch_plan_executable', 'ports_reserved', 'foundation_readiness')}
            passed.update(transcript, result='PASS', audit_completion='T01 CPU qualification passed',
                sim_config_signed=True, sim_model_config=qualified.model_config,
                cpu_recipe_steps=qualified.model_config['steps'])
            document = json.dumps(passed, indent=2, sort_keys=True)+'\n'
            if implementation(provenance_hashes(root)) != qualified.implementation:
                raise EvidenceError('committed implementation changed before verdict publication')
            _publish_reports(cfg.out, document)
        except (TestEnvError, EvidenceError, CleanupIncomplete, PackageError, ArtifactError,
                DynError, SupervisorConfigError, FirstContactError, OSError, subprocess.SubprocessError) as exc:
            evidence['runtime_refusal'] = str(exc)
            try:
                (cfg.out / 'result.json').write_text(json.dumps(evidence, indent=2, sort_keys=True)+'\n')
            except OSError as output_error:
                print(f'Unable to record refusal in result.json: {output_error}', file=sys.stderr)
            print(f'RESULT INCOMPLETE: {exc}; T01/M1 NOT PASSED')
            return EXIT_INCOMPLETE
        print('RESULT PASS: T01/M1 CPU baseline and three whole-process controls verified')
        return EXIT_OK
    print("RESULT INCOMPLETE: no causal production transcript; T01/M1 NOT PASSED")
    return EXIT_INCOMPLETE


def main() -> int:
    return run()


if __name__ == "__main__":
    # The controller imports this module by its package name. Run that same
    # module's exception handlers when invoked with python -m.
    from ops.qual.dyn_fin.m1 import main as qualification_main
    raise SystemExit(qualification_main())
