"""Call production command and evidence functions. Import success is not a bind.

Missing or mismatched inputs stay UNBOUND. A stage digest is not an image
identity. Plan construction does not import the MLX package or torch.
"""

import ast
import sys
from pathlib import Path

from ops.qual.dyn_hardware.adapters import resolve
from ops.qual.dyn_hardware.hosts import slot_request
from ops.qual.dyn_hardware.provenance import REPO


_STAGE = {}
_HEX = frozenset("0123456789abcdef")


def _reason(exc: BaseException, repo: Path = REPO) -> str:
    text = str(exc).splitlines()[0] if str(exc) else type(exc).__name__
    text = text.replace(str(repo), "$REPO").replace(str(Path.home()), "$HOME")
    return type(exc).__name__ + ": " + text[:200]


def _try(fn):
    try:
        return {"called": True, "ok": True, "value": fn()}
    except Exception as exc:
        return {"called": True, "ok": False, "reason": _reason(exc)}


def _argv_ok(argv) -> bool:
    if not isinstance(argv, list) or not argv:
        return False
    if any(type(item) is not str or not item for item in argv):
        return False
    blob = " ".join(argv).lower()
    return "token=" not in blob and "begin private" not in blob and "begin openssh" not in blob


def _function_from_source(path: Path, name: str, namespace: dict):
    """Execute one function from a module that must not be imported whole."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    found = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == name]
    if len(found) != 1:
        raise LookupError(name + " in " + str(path))
    module = ast.Module(body=[found[0]], type_ignores=[])
    ast.fix_missing_locations(module)
    exec(compile(module, str(path), "exec"), namespace)
    return namespace[name]


def _learner_commands(repo: Path) -> dict:
    from mesh.node_supervisor.status_codes import ConfigError
    from mesh.participant.backends.mlx_native.frozen import SHAPE
    from mesh.participant.backends import spark as spark_mod
    from mesh.participant.backends.base import hardware_argv as base_argv

    mlx_argv = _function_from_source(
        repo / "mesh/participant/backends/mlx.py",
        "hardware_argv",
        {"SHAPE": SHAPE, "ConfigError": ConfigError, "sys": sys},
    )
    script_argv = _function_from_source(
        repo / "scripts/experiment_local_parallax_c_sweep.py",
        "hardware_argv",
        {},
    )
    spark = _try(lambda: spark_mod.hardware_argv("spark-gb10-128", SHAPE, "learner", rank=1))
    spark_bad = _try(lambda: spark_mod.hardware_argv("cpu", SHAPE, "learner", rank=1))
    mlx = _try(lambda: mlx_argv("m5max-128", SHAPE, rank=1, role="learner"))
    mlx_bad = _try(lambda: mlx_argv("spark-gb10-128", SHAPE, rank=1, role="learner"))
    base_spark = _try(lambda: base_argv("spark-gb10-128", SHAPE, "learner", rank=1))
    base_mac = _try(lambda: base_argv("m5max-128", SHAPE, "learner", rank=1))
    script_spark = _try(lambda: script_argv("spark-gb10-128", SHAPE, "learner", rank=1))
    script_mac = _try(lambda: script_argv("m5max-128", SHAPE, "learner", rank=1))

    def agree(rows):
        values = [row["value"] for row in rows if row["ok"]]
        return bool(values) and all(value == values[0] and _argv_ok(value) for value in values) and len(values) == len(rows)

    return {
        "spark": spark,
        "spark_negative": spark_bad,
        "mlx": mlx,
        "mlx_negative": mlx_bad,
        "spark_agrees": agree((spark, base_spark, script_spark)),
        "mac_agrees": agree((mlx, base_mac, script_mac)),
        "spark_command": spark["value"] if spark["ok"] else None,
        "mac_command": mlx["value"] if mlx["ok"] else None,
    }


def _public_stage(kind: str, fn) -> dict:
    if kind not in _STAGE:
        _STAGE[kind] = _try(fn)
    row = _STAGE[kind]
    if not row["ok"] or not isinstance(row["value"], dict):
        return {
            "called": True,
            "ok": False,
            "verified_image": False,
            "image_digest": None,
            "stage_sha256": None,
            "paths_sorted": False,
            "install_command": None,
            "hardware_pass": False,
            "reason": row.get("reason", "stage manifest refused"),
        }
    value = row["value"]
    digest = value.get("sha256")
    image = value.get("image_digest")
    files = value.get("files")
    paths = [item.get("path") for item in files] if isinstance(files, list) else None
    sorted_ok = paths is not None and paths == sorted(paths) and all(type(path) is str for path in paths)
    install = value.get("install_argv")
    source_stage = value.get("source_staging_sha256")
    digest_ok = type(digest) is str and len(digest) == 64 and all(ch in _HEX for ch in digest)
    image_ok = type(image) is str and len(image) == 64 and all(ch in _HEX for ch in image) and image != digest
    # A source or stage digest is never the verified image.
    if kind == "linux":
        verified_image = False
        image_ok = image is None
        content_ok = sorted_ok and digest_ok and _argv_ok(install)
    else:
        verified_image = False
        content_ok = digest_ok and _argv_ok(install) and source_stage != digest and value.get("native_mlx") == "unbound"
        sorted_ok = True
    return {
        "called": True,
        "ok": bool(content_ok and image_ok or (kind == "mac" and content_ok)),
        "verified_image": verified_image,
        "stage_sha256": digest if digest_ok else None,
        "source_staging_sha256": source_stage if type(source_stage) is str else None,
        "image_digest": image if image is None or image_ok else None,
        "paths_sorted": sorted_ok if kind == "linux" else None,
        "file_count": len(paths) if paths is not None else None,
        "install_command": install if _argv_ok(install) else None,
        "native_mlx": value.get("native_mlx"),
        "hardware_pass": False,
    }


def _packages(repo: Path) -> dict:
    from ops.build.participant_stage import hardware_argv as linux_argv
    from ops.build.participant_stage import stage_manifest as linux_stage
    from ops.build.participant_macos import hardware_argv as mac_argv
    from ops.build.participant_macos import stage_manifest as mac_stage

    linux = _public_stage("linux", lambda: linux_stage("spark-gb10-128"))
    mac = _public_stage("mac", lambda: mac_stage("m5max-128"))
    linux_cmd = _try(lambda: linux_argv("spark-gb10-128", "fine3_f7168_k10", "learner", rank=1))
    mac_cmd = _try(lambda: mac_argv("m5max-128", "fine3_f7168_k10", rank=1, role="learner"))
    linux_bad = _try(lambda: linux_stage("pro6000"))
    mac_bad = _try(lambda: mac_stage("spark-gb10-128"))
    if linux["ok"] and linux_cmd["ok"]:
        linux["install_matches_hardware_argv"] = linux_cmd["value"] == linux["install_command"]
        linux["ok"] = linux["install_matches_hardware_argv"] is True
    else:
        linux["install_matches_hardware_argv"] = False
    mac["learner_command"] = mac_cmd["value"] if mac_cmd["ok"] and _argv_ok(mac_cmd["value"]) else None
    linux["negative_refused"] = linux_bad["ok"] is False
    mac["negative_refused"] = mac_bad["ok"] is False
    return {"linux": linux, "mac": mac}


def _policy() -> dict:
    from mesh.runtime.capability import sealed_target_policy
    from mesh.wire import ids

    good = _try(lambda: sealed_target_policy(ids.cid(b"fine3_f7168_k10")))
    bad = _try(lambda: sealed_target_policy(b"not-a-cid"))
    # The production function refuses until issuer qualification and H01 exist.
    refused = good["ok"] is False and bad["ok"] is False
    return {
        "called": True,
        "ok": refused,
        "command_bound": False,
        "qualification": "UNSEALED",
        "reader": "absent",
        "owner_eligible": False,
        "reason": good.get("reason") if refused else "sealed_target_policy returned a policy",
        "bad_cid_refused": bad["ok"] is False,
        "hardware_pass": False,
    }


def assess_formats(tensor=None, prepared=None) -> dict:
    """Call tensor_identity and complete_state_identity. Missing input refuses."""
    from mesh.runtime.fleet_formats.adapters import COMPONENTS
    from mesh.runtime.fleet_formats.identity import complete_state_identity, tensor_identity

    missing_raw = _try(lambda: tensor_identity("raw"))
    masters = _try(lambda: tensor_identity("owner_state"))
    bare = _try(lambda: complete_state_identity(prepared if prepared is None else None))
    measured = None
    if tensor is not None:
        raw = _try(lambda: tensor_identity("raw", tensor=tensor))
        canonical = _try(lambda: tensor_identity("canonical", tensor=tensor))
        measured = {
            "raw": raw["value"].hex() if raw["ok"] and isinstance(raw["value"], (bytes, bytearray)) else None,
            "canonical": canonical["value"].hex() if canonical["ok"] and isinstance(canonical["value"], (bytes, bytearray)) else None,
            "distinct": raw["ok"] and canonical["ok"] and raw["value"] != canonical["value"],
            "dtype": getattr(tensor, "dtype", None),
        }
    state = None
    if prepared is not None:
        ident = _try(lambda: complete_state_identity(prepared))
        if ident["ok"]:
            value = ident["value"]
            names = tuple(name for name, _digest in value.components)
            state = {
                "components": len(value.components),
                "names": list(names),
                "names_match": names == COMPONENTS,
                "ranks": len(value.ranks),
                "geometry": type(value.geometry) is bytes and len(value.geometry) == 32,
                "owner_state": type(value.owner_state) is bytes and len(value.owner_state) == 32,
            }
        else:
            state = {"ok": False, "reason": ident["reason"]}
    complete_ok = bool(state and state.get("names_match") is True and state.get("components") == 12 and state.get("geometry") is True)
    return {
        "called": True,
        "missing_raw_refused": missing_raw["ok"] is False,
        "masters_only_refused": masters["ok"] is False,
        "bare_state_refused": bare["ok"] is False,
        "measured": measured,
        "state": state,
        "ok": missing_raw["ok"] is False and masters["ok"] is False and bare["ok"] is False and (prepared is None or complete_ok),
        "command_bound": False,
        "authorizes_exact_state": False,
        "hardware_pass": False,
    }


def _drain() -> dict:
    from mesh.runtime.fleet_drain import drain_source, hardware_argv

    participant = "ab" * 32
    refused = _try(lambda: drain_source(participant, 1, provider=object()))
    bad = _try(lambda: hardware_argv(participant_id="zz", incarnation=1))
    command = _try(lambda: hardware_argv(participant_id=participant, incarnation=1, timeout_s=60))
    return {
        "called": True,
        "ok": refused["ok"] is False and bad["ok"] is False and command["ok"] and _argv_ok(command["value"]),
        "provider_refused": refused["ok"] is False,
        "bad_id_refused": bad["ok"] is False,
        "command": command["value"] if command["ok"] and _argv_ok(command.get("value")) else None,
        "clean_leave": False,
        "reason": refused.get("reason"),
        "hardware_pass": False,
    }


def _upgrade(repo: Path) -> dict:
    from mesh.node_supervisor.upgrade import UpgradeAgent, hardware_argv

    digest = "cd" * 32
    command = _try(lambda: hardware_argv("learner", digest))
    bad = _try(lambda: hardware_argv("owner", "not-a-digest"))
    restarted = []

    def build():
        return UpgradeAgent(
            node_id="hwbind-owner",
            role="owner",
            journal=repo / ".artifacts" / "fin" / "hwbind" / "upgrade-unused",
            volume=repo / ".artifacts" / "fin" / "hwbind" / "upgrade-unused",
            rank_count=0,
            pull=lambda _digest: None,
            packages=lambda: {},
            clock=lambda: 0,
            restart=lambda argv, env: restarted.append((argv, env)),
        )

    agent = _try(build)
    outcome = _try(lambda: agent["value"].step(bytes.fromhex(digest), 1)) if agent["ok"] else agent
    refused = agent["ok"] and outcome["ok"] and getattr(outcome["value"], "status", None) is not None and outcome["value"].status.name == "REFUSED_STATE"
    return {
        "called": True,
        "ok": command["ok"] and _argv_ok(command["value"]) and bad["ok"] is False and refused and not restarted,
        "command": command["value"] if command["ok"] and _argv_ok(command.get("value")) else None,
        "bad_digest_refused": bad["ok"] is False,
        "owner_on_learner_arm": "REFUSED_STATE" if refused else outcome.get("reason"),
        "restarted": len(restarted),
        "committed_handoff": False,
        "hardware_pass": False,
    }


def _lr() -> dict:
    from mesh.runtime.fleet_lr import consume_class_accumulation, hardware_argv

    refused = _try(lambda: consume_class_accumulation(
        "spark-gb10-128", 0, policy=object(), before=object(), after=object(), residency=object(),
    ))
    command = _try(lambda: hardware_argv("spark-gb10-128", "fine3_f7168_k10", "learner", rank=1))
    return {
        "called": True,
        "ok": refused["ok"] is False and command["ok"] and _argv_ok(command["value"]),
        "accumulation_refused": refused["ok"] is False,
        "reason": refused.get("reason"),
        "receipt": None,
        "command": command["value"] if command["ok"] and _argv_ok(command.get("value")) else None,
        "hardware_pass": False,
    }


def _lt() -> dict:
    from contextlib import nullcontext
    from types import SimpleNamespace

    from mesh.runtime.fleet_lt import canonical_result, hardware_argv
    from mesh.runtime.fleet_provider import NativeExecution

    refused = _try(lambda: canonical_result(
        object(), work=object(), policy=object(), screen=object(), accepted_cut=object(), deadline=1,
    ))
    command = _try(lambda: hardware_argv("spark-gb10-128", "fine3_f7168_k10", "verifier", 1))
    host = SimpleNamespace(_operations=nullcontext(), _lt=None)
    host.verify = NativeExecution.verify.__get__(host)
    dispatch = _try(lambda: NativeExecution.dispatch(host, "verification", task=object()))
    separate = dispatch["ok"] is False
    return {
        "called": True,
        "ok": refused["ok"] is False and command["ok"] and _argv_ok(command["value"]) and separate,
        "canonical_result_refused": refused["ok"] is False,
        "reason": refused.get("reason"),
        "dispatch_refused": separate,
        "dispatch_reason": None if separate else "verification dispatch returned",
        "training_credit": 0,
        "command": command["value"] if command["ok"] and _argv_ok(command.get("value")) else None,
        "pins": None,
        "hardware_pass": False,
    }


def _registry() -> dict:
    from ops.qual.dyn_drills.fin_stage1 import hardware_legs as stage1_legs
    from ops.qual.dyn_drills.model import common_for, hardware_legs, load_drill

    produced = _try(hardware_legs)
    stage1 = _try(stage1_legs)
    if not produced["ok"] or not stage1["ok"]:
        return {
            "called": True,
            "ok": False,
            "reason": produced.get("reason") or stage1.get("reason"),
            "hardware_pass": False,
        }
    legs, earlier = produced["value"], stage1["value"]
    smoke = legs.get("h05-first-smoke") or {}
    at19, at20 = legs.get("at19-churn") or {}, legs.get("at20-capacity") or {}
    checks = [
        smoke.get("composition") == {"spark-gb10-128": 2, "m5max-128": 1},
        smoke.get("smoke_satisfies") is False,
        smoke.get("hardware_pass") is False,
        at19.get("minimum_trainers", 0) >= 4 and at19.get("requires_signed_size") is True,
        at20.get("minimum_trainers", 0) >= 4 and at20.get("requires_signed_size") is True,
        at19.get("smoke_satisfies") is False and at20.get("smoke_satisfies") is False,
        earlier.get("at19-churn", {}).get("evidence_label") == "at19-churn",
        earlier.get("h05-first-smoke", {}).get("cpu_acceptance") is False,
    ]
    commons = {}
    for name in ("AT-19", "AT-20", "AT-1"):
        row = _try(lambda name=name: common_for(name))
        commons[name] = list(row["value"]) if row["ok"] else None
        checks.append(row["ok"] and row["value"] == ())
    drills = {}
    for name in ("AT-19", "AT-20"):
        row = _try(lambda name=name: load_drill(name))
        if row["ok"]:
            drills[name] = {
                "loaded": True,
                "acceptance_pass": False,
                "nodes": list(row["value"].nodes),
            }
            checks.append("tests/qual/dyn_fin/" in "".join(row["value"].nodes))
        else:
            drills[name] = {"loaded": False, "reason": row["reason"], "acceptance_pass": False}
            checks.append(False)
    summary = {
        "h05": {
            "trainers": smoke.get("minimum_trainers"),
            "composition": smoke.get("composition"),
            "qualifies_at19": False,
            "qualifies_at20": False,
        },
        "at19_minimum": at19.get("minimum_trainers"),
        "at20_minimum": at20.get("minimum_trainers"),
        "signed_size": "UNSEALED",
    }
    return {
        "called": True,
        "ok": all(checks),
        "common": commons,
        "drills": drills,
        "summary": summary,
        "fixture_common_qualifies": False,
        "hardware_pass": False,
    }


def _device_modules() -> list:
    """MLX package and the torch-importing participant modules must stay unloaded.

    verify_seal, drain, LR, and LT import torch transitively. That library load
    is not a device probe and does not bind or unbind a command.
    """
    banned = []
    for name in sys.modules:
        if name == "mlx" or name.startswith("mlx."):
            banned.append(name)
        elif name == "mesh.participant.backends.mlx" or name.startswith("mesh.participant.backends.mlx."):
            banned.append(name)
        elif name == "scripts.experiment_local_parallax_c_sweep":
            banned.append(name)
    return sorted(banned)


def pins_bind(*, call_ok, source_status, package_pin, verified_image, run_status, run_verified) -> tuple[bool, str]:
    """A successful call still needs fresh source, verified image, and run pins."""
    if call_ok is not True:
        return False, "call refused or mismatched"
    gaps = []
    if source_status != "FRESH":
        gaps.append("source")
    if package_pin != "FRESH" or verified_image is not True:
        gaps.append("package-image")
    if run_status != "PRESENT" or run_verified is not True:
        gaps.append("run-object")
    if gaps:
        return False, "unbound pins: " + ",".join(gaps)
    return True, "pins matched"


def _package_pin(packages: dict, class_id: str) -> str:
    row = (packages.get("classes") or {}).get(class_id) or {}
    return row.get("pin") or "UNPINNED"


def bind_calls(repo: Path, *, source: dict, source_status: str, packages: dict, run_object: dict) -> dict:
    """Invoke every hardware command once and record the receipt."""
    learners = _learner_commands(repo)
    staged = _packages(repo)
    policy = _policy()
    formats = assess_formats()
    drain = _drain()
    upgrade = _upgrade(repo)
    lr = _lr()
    lt = _lt()
    registry = _registry()
    devices = _device_modules()
    run_status = run_object.get("status")
    run_verified = run_object.get("verified") is True
    spark_pin = _package_pin(packages, "spark-gb10-128")
    mac_pin = _package_pin(packages, "m5max-128")

    def bound(call_ok, class_id, verified_image):
        pin = spark_pin if class_id == "spark-gb10-128" else mac_pin
        ok, reason = pins_bind(
            call_ok=call_ok, source_status=source_status, package_pin=pin,
            verified_image=verified_image, run_status=run_status, run_verified=run_verified,
        )
        return ok, reason

    spark_ok, spark_reason = bound(learners["spark_agrees"] and learners["spark_negative"]["ok"] is False, "spark-gb10-128", False)
    mac_ok, mac_reason = bound(learners["mac_agrees"] and learners["mlx_negative"]["ok"] is False, "m5max-128", False)
    linux_ok, linux_reason = bound(staged["linux"]["ok"] and staged["linux"]["negative_refused"], "spark-gb10-128", staged["linux"]["verified_image"])
    macpkg_ok, macpkg_reason = bound(staged["mac"]["ok"] and staged["mac"]["negative_refused"], "m5max-128", staged["mac"]["verified_image"])
    receipts = {
        "HW-SPARK-ATTACH": {"called": True, "call_ok": learners["spark_agrees"], "command_bound": spark_ok, "reason": spark_reason, "command": learners["spark_command"], "negative_refused": learners["spark_negative"]["ok"] is False},
        "HW-MLX-ATTACH": {"called": True, "call_ok": learners["mac_agrees"], "command_bound": mac_ok, "reason": mac_reason, "command": learners["mac_command"], "negative_refused": learners["mlx_negative"]["ok"] is False},
        "HW-LINUXPKG-MANIFEST": {"called": True, "call_ok": staged["linux"]["ok"], "command_bound": linux_ok, "reason": linux_reason, **{k: staged["linux"][k] for k in ("stage_sha256", "image_digest", "verified_image", "paths_sorted", "file_count", "install_command", "negative_refused") if k in staged["linux"]}},
        "HW-MACPKG-MANIFEST": {"called": True, "call_ok": staged["mac"]["ok"], "command_bound": macpkg_ok, "reason": macpkg_reason, **{k: staged["mac"][k] for k in ("stage_sha256", "source_staging_sha256", "image_digest", "verified_image", "install_command", "learner_command", "native_mlx", "negative_refused") if k in staged["mac"]}},
        "HW-CLASS-LIMITS": policy,
        "HW-FORMATS-EVIDENCE": formats,
        "HW-ARTIFACT-SEAL": {
            "called": True,
            "call_ok": False,
            "command_bound": False,
            "reason": "verify_seal receipt is bounds.seal; unverified input stays UNSEALED",
            "hardware_pass": False,
        },
        "HW-PARTICIPANT-CMD": {"called": True, "call_ok": learners["spark_agrees"] and learners["mac_agrees"], "command_bound": False, "reason": spark_reason, "spark": learners["spark_command"], "mac": learners["mac_command"], "hardware_pass": False},
        "HW-DRAIN-CLI": drain,
        "HW-UPGRADE-HOOK": upgrade,
        "HW-LR-ACCUM": lr,
        "HW-LT-VERIFY": lt,
        "HW-AT-REGISTRY": registry,
        "HW-STAGE1-REGISTRY": {"called": registry["called"], "call_ok": registry["ok"], "command_bound": False, "reason": "stage1 hardware_legs matched the production registry" if registry["ok"] else registry.get("reason"), "hardware_pass": False},
    }
    for row in receipts.values():
        row["command_bound"] = bool(row.get("command_bound"))
        row.setdefault("hardware_pass", False)
        row["status"] = "BOUND" if row["command_bound"] else "UNBOUND"
        if devices:
            row["command_bound"] = False
            row["status"] = "UNBOUND"
            row["device_modules"] = devices
    rows = []
    for spec in resolve(repo):
        receipt = receipts[spec["id"]]
        merged = dict(spec)
        merged.update(receipt)
        merged["command_bound"] = receipt["command_bound"]
        merged["symbol_presence_is_binding"] = False
        rows.append(merged)
    stages = {
        "spark-gb10-128": {"stage_sha256": staged["linux"].get("stage_sha256"), "image_digest": staged["linux"].get("image_digest")},
        "m5max-128": {"stage_sha256": staged["mac"].get("stage_sha256"), "image_digest": None},
    }
    commands = {
        "spark-gb10-128": learners["spark_command"],
        "m5max-128": learners["mac_command"],
    }
    return {
        "rows": rows,
        "registry": registry,
        "slot_request": slot_request(source=source, commands=commands, stages=stages),
        "device_modules": devices,
        "probed_device": False,
        "hardware_pass": False,
    }
