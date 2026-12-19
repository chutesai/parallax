"""Build a deterministic plan and gate execute. Plan mode never spawns."""

from dataclasses import dataclass
import os
from pathlib import Path
import sys
import threading
import time

from ops.qual.dyn_hardware.adapters import commands_bound, find_symbol
from ops.qual.dyn_hardware.bounds import read_bounds
from ops.qual.dyn_hardware.calls import bind_calls
from ops.qual.dyn_hardware.catalog import get
from ops.qual.dyn_hardware.errors import PlanRejection
from ops.qual.dyn_hardware.evidence import assess
from ops.qual.dyn_hardware.jsonio import no_hardware_pass
from ops.qual.dyn_hardware.process import spawn_if_released, supervise
from ops.qual.dyn_hardware.provenance import REPO, package_pin, run_object_pin, source_pin
from ops.qual.dyn_hardware.shape import SHAPE, SHAPE_ID
from ops.qual.dyn_hardware.spec import EVIDENCE_SCHEMA, NUMERICS, PASS_FLAGS
from ops.qual.dyn_hardware.topology import roles_document, trainer_topology, trust_document

_CLASS_ONLY = {
    "spark-gb10-128": frozenset({"HW-SPARK-ATTACH", "HW-LINUXPKG-MANIFEST"}),
    "m5max-128": frozenset({"HW-MLX-ATTACH", "HW-MACPKG-MANIFEST"}),
}


@dataclass(frozen=True)
class Job:
    mode: str
    shape: str
    classes: tuple
    study_ids: tuple
    nodes: int | None = None
    rank: int = 1
    accelerators: int = 1
    owner_trust: str | None = None
    operators: tuple = ()
    asns: tuple = ()
    roles: tuple | None = None
    bounds_path: str | None = None
    run_object: str | None = None
    packages: tuple = ()
    expect_source: str | None = None
    expect_package: tuple = ()
    repo: str = str(REPO)
    trusted_root: str | None = None
    accepted_crl_cid: str | None = None
    head_time_unix_ms: int | None = None
    crl_seq_floor: int | None = None
    now_ms: int | None = None


def pass_allowed(flags: dict) -> bool:
    return all(flags.get(name) is True for name in PASS_FLAGS)


def _package_map(pairs: tuple) -> dict:
    return {name: path for name, path in pairs}


def _applicable(study, classes: tuple) -> tuple:
    skip = set()
    for name, ids in _CLASS_ONLY.items():
        if name not in classes:
            skip |= ids
    return tuple(item for item in study.adapter_ids if item not in skip)


def _argv(study, classes: tuple, nodes: int | None) -> list:
    argv = [
        "<python-on-eligible-host>", "-m", "ops.qual.dyn_hardware.run",
        "--study", study.id, "--shape", SHAPE_ID,
        "--classes", ",".join(classes), "--execute", "--out", "<fresh>",
    ]
    if nodes is not None and study.trainer_policy == "larger-than-smoke":
        argv.extend(["--nodes", str(nodes)])
    return argv


def _inputs(bounds, packages, run_obj, source_status, trust) -> list:
    rows = [
        {"id": "run-object", "status": run_obj["status"], "verified": False, "required": True},
        {"id": "class-bounds", "status": bounds["status"], "verified": bounds["verified"], "required": True},
        {"id": "source-pin", "status": source_status, "required": True},
        {
            "id": "owner-trust",
            "status": "DECLARATION-OK" if trust["satisfied"] else "UNSEALED",
            "required": True,
        },
    ]
    for name, row in packages["classes"].items():
        rows.append({
            "id": "package:" + name,
            "status": row["status"],
            "pin": row["pin"],
            "verified_manifest": False,
            "required": True,
        })
    return rows


def host_eligibility(repo) -> dict:
    """Never call a device probe. A future verifier stays unbound in this wave."""
    present = find_symbol(repo / "mesh/node_supervisor/host_attest.py", "verify_attestation")
    return {
        "eligible": False,
        "symbol_present": present,
        "probed_device": False,
        "reason": "host attestation verifier is unbound" if present else "host attestation interface absent",
    }


def _flags(job, study, *, adapters, bounds, packages, run_obj, source_status, trust, roles, topology, spawned, host) -> dict:
    fresh = source_status == "FRESH"
    package_rows = [packages["classes"][name] for name in job.classes]
    packages_bound = bool(package_rows) and all(
        row["pin"] == "FRESH" and row["verified_manifest"] is True for row in package_rows
    )
    label_ok = True if study.trainer_policy != "larger-than-smoke" else topology["label_distinct"] is True
    return {
        "mode_execute": job.mode == "execute",
        "seal_verified": bounds["verified"] is True,
        "host_eligible": host["eligible"] is True,
        "adapters_bound": commands_bound(adapters, _applicable(study, job.classes)),
        "packages_bound": packages_bound,
        "run_object_bound": run_obj["status"] == "PRESENT" and run_obj["verified"] is True,
        "source_fresh": fresh,
        "evidence_pass": False,
        "cleanup_ok": True if spawned is None else bool(spawned["cleanup"]["ok"]),
        "trust_ok": trust["satisfied"] is True,
        "roles_ok": roles["satisfied"] is True,
        "label_distinct": label_ok,
        "owner_eligibility_not_defaulted": True,
        "no_remote": True,
    }


def _cause(job, source_status, packages) -> tuple[str, str]:
    if source_status == "STALE":
        return "FAIL", "stale-source"
    if packages["stale"]:
        return "FAIL", "stale-package"
    if job.mode == "plan-only":
        return "INCOMPLETE", "plan-only"
    return "INCOMPLETE", "execute-blocked"


def build_study(study, job: Job, shared: dict | None = None) -> dict:
    if shared is None:
        shared = _shared(job)
    topology = trainer_topology(study, job.classes, job.nodes)
    trust = shared["trust"]
    roles = roles_document(study.required_roles, job.roles)
    verdict, cause = _cause(job, shared["source_status"], shared["packages"])
    spawned = None
    if job.mode == "execute":
        spawned = spawn_if_released(
            _argv(study, job.classes, job.nodes),
            released=False,
            timeout_s=1,
        )
    flags = _flags(
        job, study, adapters=shared["adapters"], bounds=shared["bounds"],
        packages=shared["packages"], run_obj=shared["run_object"],
        source_status=shared["source_status"], trust=trust, roles=roles,
        topology=topology, spawned=spawned, host=shared["host"],
    )
    if verdict != "FAIL" and not pass_allowed(flags):
        verdict, cause = ("INCOMPLETE", "plan-only" if job.mode == "plan-only" else "execute-blocked")
    return {
        "id": study.id,
        "evidence_label": study.evidence_label,
        "audit": list(study.audit),
        "summary": study.summary,
        "distinct_from": list(study.distinct_from),
        "verdict": verdict,
        "hardware_pass": False,
        "stopping_cause": cause,
        "stopping_rules": list(study.stopping),
        "spawned": False if spawned is None else bool(spawned["spawned"]),
        "probed_device": False,
        "argv": _argv(study, job.classes, job.nodes),
        "inputs": _inputs(shared["bounds"], shared["packages"], shared["run_object"], shared["source_status"], trust),
        "topology": topology,
        "owner_trust": trust,
        "numerics": NUMERICS,
        "roles": roles,
        "phases": [phase.public() for phase in study.phases],
        "adapters": [
            {
                "id": row["id"],
                "status": row["status"],
                "called": row.get("called", False),
                "command_bound": row["command_bound"],
            }
            for row in shared["adapters"] if row["id"] in _applicable(study, job.classes)
        ],
        "release": {
            "released": False,
            "slot_granted": False,
            "environment_is_grant": False,
            "reason": "coordinator slot is not granted; native execution pending",
            "hardware_pass": False,
        },
        "evidence_schema": EVIDENCE_SCHEMA,
        "flags": flags,
        "timeout_s": "UNSEALED",
        "h_execution_owned": False,
    }


def _hex_bytes(text: str | None, size: int, label: str) -> bytes | None:
    if text is None:
        return None
    if len(text) != size * 2 or any(ch not in "0123456789abcdef" for ch in text):
        raise PlanRejection("malformed", f"{label} must be {size * 2} lowercase hex characters")
    return bytes.fromhex(text)


def _seal_kwargs(job: Job) -> dict:
    supplied = (job.accepted_crl_cid, job.head_time_unix_ms, job.crl_seq_floor)
    if any(item is not None for item in supplied) and any(item is None for item in supplied):
        raise PlanRejection("malformed", "CRL pin needs cid, head time, and sequence floor")
    cid = _hex_bytes(job.accepted_crl_cid, 36, "accepted CRL cid")
    if cid is not None:
        from mesh.wire import ids
        if not ids.is_cid(cid):
            raise PlanRejection("malformed", "accepted CRL cid is not a CIDv1 sha256")
    return {
        "trusted_root": _hex_bytes(job.trusted_root, 32, "trusted root"),
        "accepted_crl_cid": cid,
        "head_time_unix_ms": job.head_time_unix_ms,
        "crl_seq_floor": job.crl_seq_floor,
        "now_ms": job.now_ms,
        "package_digest": None,
    }


def _shared(job: Job) -> dict:
    repo = Path(job.repo)
    pin = source_pin(repo)
    if job.expect_source is None:
        source_status = "UNPINNED"
    elif len(job.expect_source) != 64 or any(ch not in "0123456789abcdef" for ch in job.expect_source):
        raise PlanRejection("malformed", "expected source hash must be 64 lowercase hex characters")
    elif job.expect_source != pin["sha256"]:
        source_status = "STALE"
    else:
        source_status = "FRESH"
    packages = package_pin(job.classes, _package_map(job.packages), _package_map(job.expect_package))
    run_object = run_object_pin(job.run_object)
    calls = bind_calls(
        repo, source=pin, source_status=source_status, packages=packages, run_object=run_object,
    )
    return {
        "source": pin,
        "source_status": source_status,
        "packages": packages,
        "run_object": run_object,
        "bounds": read_bounds(
            job.bounds_path,
            expected_shape=job.shape,
            expected_classes=job.classes,
            expected_run_sha=run_object.get("sha256") if run_object.get("status") == "PRESENT" else None,
            **_seal_kwargs(job),
        ),
        "adapters": calls["rows"],
        "calls": calls,
        "trust": trust_document(job.owner_trust, job.operators, job.asns),
        "host": host_eligibility(repo),
    }


def _guard_token(document) -> None:
    token = os.environ.get("PARALLAX_JOIN_TOKEN")
    if not token:
        return
    from ops.qual.dyn_hardware.jsonio import canonical
    if token in canonical(document):
        from ops.qual.dyn_hardware.errors import PlanRejection
        raise PlanRejection("malformed", "secret material in plan")


def build_manifest(job: Job) -> dict:
    shared = _shared(job)
    studies = [build_study(get(study_id), job, shared) for study_id in job.study_ids]
    if any(study["verdict"] == "FAIL" for study in studies):
        verdict, cause = "FAIL", next(study["stopping_cause"] for study in studies if study["verdict"] == "FAIL")
    else:
        verdict, cause = studies[0]["verdict"], studies[0]["stopping_cause"]
    manifest = {
        "schema": "dyn-hardware-plan-v1",
        "mode": job.mode,
        "shape": SHAPE,
        "classes": list(job.classes),
        "rank_per_node": job.rank,
        "accelerators_per_node": job.accelerators,
        "owner_eligibility_default": False,
        "studies": studies,
        "requests": shared["adapters"],
        "registry": shared["calls"]["registry"],
        "slot_request": shared["calls"]["slot_request"],
        "device_modules": shared["calls"]["device_modules"],
        "provenance": {
            "head": shared["source"]["head"],
            "source_sha256": shared["source"]["sha256"],
            "source_status": shared["source_status"],
            "source_files": shared["source"]["files"],
            "packages": shared["packages"]["classes"],
            "run_object": shared["run_object"],
        },
        "bounds": shared["bounds"],
        "host": shared["host"],
        "verdict": verdict,
        "hardware_pass": False,
        "stopping_cause": cause,
        "probed_device": False,
        "audit_closure": "OPEN",
        "foundation": "plan-ready",
        "h_execution_owned": False,
    }
    _guard_token(manifest)
    no_hardware_pass(manifest)
    return manifest


def execute_study(study, job: Job, *, execution=None, cancel=None) -> dict:
    """Execute a caller-released, pinned study; absent release never spawns."""
    if execution is not None:
        from ops.qual.dyn_hardware.released import execute
        return execute(study, job, execution, cancel=cancel)
    if job.mode != "execute":
        job = Job(**{**job.__dict__, "mode": "execute", "study_ids": (study.id,)})
    document = build_study(study, job)
    no_hardware_pass(document)
    if document["verdict"] == "PASS" or document["spawned"] is True:
        raise RuntimeError("blocked execute spawned or returned PASS")
    if assess(study, {"verdict": "PASS", "host_label": "plan"}) == "PASS":
        raise RuntimeError("non-hardware host label assessed as PASS")
    return document


_CPU_BRANCHES = {
    "execute": ("import sys; sys.exit(0)", 5, None),
    "error": ("import sys; sys.exit(3)", 5, "error"),
    "timeout": ("import time; time.sleep(30)", 0.4, "timeout"),
    "cancel": ("import time; time.sleep(30)", 5, "cancelled"),
    "cleanup": (
        "import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(30)",
        0.4,
        "timeout",
    ),
}


def run_cpu_branch(name: str, *, cancel=None) -> dict:
    """Exercise one local process branch. The result is not a hardware PASS."""
    if name not in _CPU_BRANCHES:
        raise ValueError("unknown cpu control branch")
    script, timeout_s, expected = _CPU_BRANCHES[name]
    if name == "cancel" and cancel is None:
        cancel = threading.Event()

        def trip():
            time.sleep(0.15)
            cancel.set()

        threading.Thread(target=trip, daemon=True).start()
    result = supervise([sys.executable, "-c", script], timeout_s=timeout_s, cancel=cancel)
    result["branch"] = name
    result["expected_error"] = expected
    result["hardware_pass"] = False
    result["qualifies_hardware"] = False
    return result
