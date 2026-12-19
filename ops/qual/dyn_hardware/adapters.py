"""Request inventory for production command adapters.

Symbol presence is not a bind. ``command_bound`` stays false here; the call
receipts in ``calls.bind_calls`` are the only bind. This module does not
import those modules, so loading it cannot initialize CUDA, Metal, or MLX.
"""

import ast
from pathlib import Path

from ops.qual.dyn_hardware.provenance import REPO


def bind_current(pins, seal, run_object, *, repo=REPO, now_ms):
    """Executable artifact bind using caller pins and the actual current tree.

    Kept separate from device-free plan inventory. Native package and installed
    readback bindings are additionally required by ReleasedExecution.
    """
    from ops.qual.dyn_hardware.binding import VerifiedInputs
    from ops.qual.dyn_hardware.provenance import source_pin

    return VerifiedInputs(pins, seal, run_object,
        source_sha256=bytes.fromhex(source_pin(Path(repo))['sha256']), now_ms=now_ms)


_TREES: dict = {}


def _parsed(path: Path):
    stat = path.stat()
    key = (str(path), stat.st_mtime_ns, stat.st_size)
    tree = _TREES.get(key)
    if tree is None:
        tree = ast.parse(path.read_text(encoding="utf-8"))
        _TREES[key] = tree
    return tree


def find_symbol(path: Path, qualname: str | None) -> bool:
    if qualname is None:
        return path.is_file()
    if not path.is_file():
        return False
    try:
        tree = _parsed(path)
    except (OSError, UnicodeError, SyntaxError):
        return False
    parts = qualname.split(".")
    if len(parts) == 1:
        kinds = (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)
        for node in tree.body:
            if isinstance(node, kinds) and node.name == parts[0]:
                return True
            if isinstance(node, ast.Assign):
                for target in node.targets:
                    if isinstance(target, ast.Name) and target.id == parts[0]:
                        return True
            if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
                if node.target.id == parts[0]:
                    return True
        return False
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == parts[0]:
            return any(isinstance(child, ast.FunctionDef) and child.name == parts[1] for child in node.body)
    return False


# command_symbol is the owner function that must appear before an adapter is
# bound. Existing library classes are not that function.
REQUESTS = (
    {
        "id": "HW-SPARK-ATTACH",
        "lane": "spark",
        "file": "mesh/participant/backends/spark.py",
        "symbol": "attach",
        "line": 1,
        "command_symbol": "hardware_argv",
        "wave": "W8",
        "rule": "C17 frozen CUDA attach for spark-gb10-128, rank 1, full replica",
        "caller": "ops.qual.dyn_hardware.engine.execute_study",
        "shape": "hardware_argv(class_id='spark-gb10-128', shape='fine3_f7168_k10', rank=1) -> list[str]",
        "behavior": "Return the packaged participant argv for capture, install, fold, and train. No local optimizer fallback.",
        "negative": "Importing this module during plan-only, or a missing hardware_argv, stays UNBOUND and cannot hardware-PASS. Do not probe CUDA.",
    },
    {
        "id": "HW-MLX-ATTACH",
        "lane": "mlx",
        "file": "mesh/participant/backends/mlx.py",
        "symbol": "attach",
        "line": 1,
        "command_symbol": "hardware_argv",
        "wave": "W8",
        "rule": "C18 MLX/Metal host for m5max-128 using the frozen main recipe",
        "caller": "ops.qual.dyn_hardware.engine.execute_study",
        "shape": "hardware_argv(class_id='m5max-128', shape='fine3_f7168_k10', rank=1) -> list[str]",
        "behavior": "Return the packaged MLX argv for streamed batches, capture, install, drain, and cancel.",
        "negative": "Plan-only and CPU tests must not import mlx. A prototype optimizer or partial shape is rejected.",
    },
    {
        "id": "HW-LINUXPKG-MANIFEST",
        "lane": "linuxpkg",
        "file": "ops/build/participant_stage.py",
        "symbol": "stage_manifest",
        "line": 1,
        "command_symbol": "hardware_argv",
        "wave": "W9",
        "rule": "C38 reproducible GB10 package digest; docker/participant/Dockerfile:10 is not a seal",
        "caller": "ops.qual.dyn_hardware.engine.execute_study",
        "shape": "stage_manifest(class_id='spark-gb10-128') -> {sha256: hex64, install_argv: list[str]}",
        "behavior": "Publish the staged-tree digest and install argv. hwprep does not run participant_build.sh or docker build.",
        "negative": "Darwin refusal in ops/build/participant_build.sh:6 is not a package digest. pro6000 or an unbound digest cannot PASS install.",
    },
    {
        "id": "HW-MACPKG-MANIFEST",
        "lane": "macpkg",
        "file": "ops/build/participant_macos.py",
        "symbol": "stage_manifest",
        "line": 1,
        "command_symbol": "hardware_argv",
        "wave": "W9",
        "rule": "C39 native macOS package digest, key permissions, and restart plan",
        "caller": "ops.qual.dyn_hardware.engine.execute_study",
        "shape": "stage_manifest(class_id='m5max-128') -> {sha256: hex64, install_argv: list[str]}",
        "behavior": "Publish the m5max-128 manifest and install argv without launchd or Metal execution.",
        "negative": "A world-readable key or a digest copied from the Spark package is rejected.",
    },
    {
        "id": "HW-CLASS-LIMITS",
        "lane": "classes",
        "file": "mesh/runtime/capability.py",
        "symbol": "ClassLimits",
        "line": 30,
        "command_symbol": "sealed_target_policy",
        "wave": "W5",
        "rule": "C28 two authenticated classes; UMA counted once; no owner default",
        "caller": "ops.qual.dyn_hardware.evidence.assess",
        "shape": "sealed_target_policy(shape_cid) -> ClassPolicy with spark-gb10-128 and m5max-128 rows",
        "behavior": "Rows carry benchmark and hardware CIDs, measured rate, microbatch, accumulation, reserve, and full shared-memory accounting.",
        "negative": "cpu/sim rows, aliasing the two 128GB classes, and a missing benchmark stay owner-ineligible. class_for must not be fed invented bytes.",
    },
    {
        "id": "HW-FORMATS-EVIDENCE",
        "lane": "formats",
        "file": "mesh/runtime/fleet_formats/__init__.py",
        "symbol": "tensor_identity",
        "line": 1,
        "command_symbol": "hardware_argv",
        "wave": "W5",
        "rule": "C19 exact raw and canonical tensor identities and full state digests",
        "caller": "ops.qual.dyn_hardware.evidence.assess",
        "shape": "tensor_identity(kind) -> 32-byte digest for raw, canonical, owner state, moments, router, intake",
        "behavior": "BF16 bits preserved. Cross-class callers get a canonical recompute identity.",
        "negative": "A masters-only digest must not validate as full state. A tolerance hash must not authorize a head.",
    },
    {
        "id": "HW-ARTIFACT-SEAL",
        "lane": "artifacts",
        "file": "ops/fleet/artifacts/__init__.py",
        "symbol": "verify_seal",
        "line": 1,
        "command_symbol": "verify_seal",
        "wave": "W2",
        "rule": "Signed run-object and numeric-limit envelopes; no default seal",
        "caller": "ops.qual.dyn_hardware.bounds.read_bounds",
        "shape": "verify_seal(envelope: bytes) -> {verified: bool, shape, classes, limits, run_object_sha256, package_sha256}",
        "behavior": "Only a verified envelope can flip limits off UNSEALED. Wrong shape or class verifies false.",
        "negative": "JSON {status: SEALED} without a signature verifies false. Numbers in an unverified file are not copied into a plan.",
    },
    {
        "id": "HW-PARTICIPANT-CMD",
        "lane": "participant",
        "file": "scripts/experiment_local_parallax_c_sweep.py",
        "symbol": "main",
        "line": 29637,
        "command_symbol": "hardware_argv",
        "wave": "W8",
        "rule": "C08 production trainer command, rank 1, no secret on argv",
        "caller": "ops.qual.dyn_hardware.engine.execute_study",
        "shape": "hardware_argv(class_id, shape, role) -> list[str] with no token bytes",
        "behavior": "DynParticipantBoot at mesh/participant/boot.py:168 stays the library boot. The trainer argv is a separate published command.",
        "negative": "A join token, private key, or ssh/gcloud argument is rejected. Boot presence alone is not command_bound.",
    },
    {
        "id": "HW-DRAIN-CLI",
        "lane": "drain",
        "file": "mesh/runtime/fleet_drain.py",
        "symbol": "drain_source",
        "line": 1,
        "command_symbol": "hardware_argv",
        "wave": "W7",
        "rule": "C13 held-block drain then leave; timeout does not force release",
        "caller": "ops.qual.dyn_hardware.at19.execute",
        "shape": "drain_source(participant_id, incarnation) -> held-block drain order",
        "behavior": "ops/fleet/drain.py main drains only blocks the node holds, then stops heartbeats after handoff.",
        "negative": "A missing drain_source stays UNBOUND. A timeout must not be recorded as a clean leave or a hardware PASS.",
    },
    {
        "id": "HW-UPGRADE-HOOK",
        "lane": "rollout",
        "file": "mesh/node_supervisor/upgrade.py",
        "symbol": "UpgradeAgent.step",
        "line": 182,
        "command_symbol": "hardware_argv",
        "wave": "W9",
        "rule": "C23/C24 learner arm is not the owner wave; RolloutController.request_owner_wave:296 returns REFUSED_STATE",
        "caller": "ops.qual.dyn_hardware.phases.install",
        "shape": "hardware_argv(role, package_sha256) -> list[str] after a committed owner handoff",
        "behavior": "Bind a packaged upgrade command. UpgradeAgent.step existing is not that command. upgrade_order:303 stays REFUSED_STATE until rollout publishes the order kind.",
        "negative": "role=owner must not restart on the learner arm. A digest mismatch must not restart. Symbol presence must not hardware-PASS.",
    },
    {
        "id": "HW-LR-ACCUM",
        "lane": "lr",
        "file": "mesh/runtime/fleet_lr.py",
        "symbol": "consume_class_accumulation",
        "line": 1,
        "command_symbol": "hardware_argv",
        "wave": "W10",
        "rule": "C36 actual tokens and sealed per-class accumulation",
        "caller": "ops.qual.dyn_hardware.phases.fit",
        "shape": "consume_class_accumulation(class_id, actual_tokens: int, accumulation: int) -> None",
        "behavior": "Read accumulation from the sealed class policy via capability.accum_for. Account actual tokens.",
        "negative": "A default accumulation or a token count invented by this runner is rejected.",
    },
    {
        "id": "HW-LT-VERIFY",
        "lane": "lt",
        "file": "mesh/runtime/fleet_lt.py",
        "symbol": "canonical_result",
        "line": 1,
        "command_symbol": "hardware_argv",
        "wave": "W11",
        "rule": "C37 train versus verify isolation and canonical screened results",
        "caller": "ops.qual.dyn_hardware.phases.quality",
        "shape": "canonical_result(grant_id) -> {digest: hex64, actual_tokens: int, class_id: str}",
        "behavior": "Quality studies consume canonical screened results, not fixture losses.",
        "negative": "A fixture loss band or an unmeasured false-ejection ceiling cannot PASS H03.",
    },
    {
        "id": "HW-AT-REGISTRY",
        "lane": "stage3sim",
        "file": "ops/qual/dyn_drills/model.py",
        "symbol": "ATS",
        "line": 5,
        "command_symbol": None,
        "wave": "W11",
        "blocks_hardware_execute": False,
        "rule": "PLAN shared-file schedule: stage3sim owns model.py; hwprep must not edit it",
        "caller": "ops.qual.dyn_hardware.registry.MAPPING",
        "shape": "ATS gains AT-19 and AT-20; load_drill imports ops.qual.dyn_hardware.at19.DRILL and at20.DRILL",
        "behavior": "Register evidence labels at19-churn and at20-capacity. Do not point them at model.COMMON or a fixture gap.",
        "negative": "A three-node h05-first-smoke plan must not satisfy AT-19 or AT-20. cpu/sim is not a production node.",
    },
    {
        "id": "HW-STAGE1-REGISTRY",
        "lane": "stage1",
        "file": "ops/qual/dyn_drills/fin_stage1.py",
        "symbol": "hardware_legs",
        "line": 1,
        "command_symbol": None,
        "wave": "W8",
        "blocks_hardware_execute": False,
        "rule": "T02 CPU fault matrix stays on production processes; physical legs stay H05/AT-19",
        "caller": "ops.qual.dyn_hardware.registry.MAPPING",
        "shape": "hardware_legs() -> {h05-first-smoke, at19-churn, at20-capacity, h06-mixed-capacity}",
        "behavior": "Record the hardware runner ids as physical legs. CPU stage1 selectors do not consume those evidence files.",
        "negative": "An INCOMPLETE plan-only result must not flip a stage1 CPU case to PASS.",
    },
)


def resolve(repo: Path = REPO) -> list[dict]:
    rows = []
    for spec in REQUESTS:
        path = repo / spec["file"]
        present = find_symbol(path, spec["symbol"])
        command_name = spec["command_symbol"]
        # A present command symbol is inventory only. Calls decide the bind.
        command_present = bool(command_name) and find_symbol(path, command_name)
        rows.append({
            "id": spec["id"],
            "lane": spec["lane"],
            "file": spec["file"],
            "symbol": spec["symbol"],
            "line": spec["line"],
            "wave": spec["wave"],
            "rule": spec["rule"],
            "caller": spec["caller"],
            "shape": spec["shape"],
            "behavior": spec["behavior"],
            "negative": spec["negative"],
            "symbol_present": present,
            "command_symbol": command_name,
            "command_symbol_present": command_present,
            "command_bound": False,
            "symbol_presence_is_binding": False,
            "status": "SYMBOL" if present else "ABSENT",
            "blocks_hardware_execute": spec.get("blocks_hardware_execute", True),
        })
    return rows


def commands_bound(rows: list[dict], ids: tuple[str, ...]) -> bool:
    wanted = set(ids)
    selected = [row for row in rows if row["id"] in wanted and row["blocks_hardware_execute"]]
    return bool(selected) and all(row["command_bound"] for row in selected)
