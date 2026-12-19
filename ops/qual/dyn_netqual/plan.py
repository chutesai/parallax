"""Assemble the T06 plan. Plan-only is readiness. Execute stays INCOMPLETE."""

from __future__ import annotations

from ops.qual.dyn_netqual.bundle import namespace_plan
from ops.qual.dyn_netqual.commands import build_commands
from ops.qual.dyn_netqual.copyplan import CLOSURE_GAPS, contract_bounds, spec
from ops.qual.dyn_netqual.errors import PlanRejection
from ops.qual.dyn_netqual.evidence import assess
from ops.qual.dyn_netqual.handoff import owner_handoff
from ops.qual.dyn_netqual.jsonio import canonical, jsonable
from ops.qual.dyn_netqual.platform import local_blockers, read_artifact_seal, read_host_seal
from ops.qual.dyn_netqual.provenance import sha256_text, source_pin, unbound
from ops.qual.dyn_netqual.requests import lane_requests


def _seal(path, digest: str):
    if path is None:
        return ["host-seal-absent"], None
    try:
        return [], read_host_seal(path, digest)
    except PlanRejection as exc:
        return [f"host-seal-{exc.code}"], None


def build_manifest(
    doc: dict, *, mode: str, repo, authority, run_binding, host_seal=None,
    artifact_seal=None, evidence_path=None, observed=None,
) -> dict:
    if mode not in ("plan-only", "execute"):
        raise PlanRejection("malformed", "mode")
    commands = build_commands(doc, repo, authority, run_binding=run_binding)
    network = namespace_plan(doc)
    bounds = contract_bounds()
    source = source_pin(repo)
    topology_sha = sha256_text(canonical(doc))
    seal_blockers, seal = _seal(host_seal, topology_sha) if mode == "execute" else ([], None)
    if mode == "plan-only":
        checked = {"binding_failures": [], "closure_gaps": list(CLOSURE_GAPS)}
        blockers = []
        stopping = "plan-only"
        label = "plan-readiness"
    else:
        checked = assess(evidence_path, doc)
        blockers = list(local_blockers(
            (observed or {}).get("system", ""),
            int((observed or {}).get("euid", 1)),
        ))
        blockers.extend(seal_blockers)
        if artifact_seal is None:
            blockers.append("artifact-seal-absent")
        else:
            try:
                read_artifact_seal(artifact_seal, topology_sha)
            except PlanRejection as exc:
                blockers.append(f"artifact-seal-{exc.code}")
        blockers.append("execution-pending")
        blockers.append("resource-budget-needs-seal")
        blockers.append("mover-live-absent")
        blockers.extend(checked["closure_gaps"])
        if evidence_path is None:
            blockers.append("evidence-absent")
        stopping = blockers[0]
        label = "execute-incomplete"
    manifest = {
        "schema": "dyn-netqual-plan-v1",
        "audit": "T06",
        "audit_closure": "OPEN",
        "t06_pass": False,
        "mode": mode,
        "verdict": "INCOMPLETE",
        "evidence_label": label,
        "stopping_cause": stopping,
        "blockers": blockers,
        "binding_failures": checked["binding_failures"],
        "closure_gaps": checked["closure_gaps"],
        "readiness": "planner" if mode == "plan-only" else "execute-refused",
        "spawned": False,
        "namespaces_changed": False,
        "sudo": False,
        "ssh": False,
        "phase_applies_namespaces": False,
        "topology_id": doc["id"],
        "topology_sha256": topology_sha,
        "source": source,
        "package": unbound("package"),
        "run_object": unbound("run-object"),
        "bounds": bounds,
        "host_requirements": {
            "os": "linux",
            "isolation": "netns",
            "accelerator": "none",
            "production_host": False,
            "eligible_host_id": None if seal is None else seal["eligible_host_id"],
            "seal_applied": False,
            "dispatch": "local-on-eligible-host",
        },
        "commands": commands,
        "namespace_plan": network,
        "copy": spec(),
        "handoff": owner_handoff(doc, topology_sha256=topology_sha),
        "requests": lane_requests(source["head"]),
        "r5_required": False,
        "owner_trust": "policy-bound",
    }
    if mode == "plan-only" and host_seal is not None:
        manifest["host_seal"] = "ignored-in-plan-only"
    if seal is not None:
        manifest["host_seal_allows_namespace"] = seal["allows_namespace"]
        manifest["namespaces_changed"] = False
    return jsonable(manifest)


def result_document(manifest: dict) -> dict:
    return {
        "schema": "dyn-netqual-result-v1",
        "mode": manifest["mode"],
        "verdict": "INCOMPLETE",
        "t06_pass": False,
        "audit": "T06",
        "audit_closure": "OPEN",
        "acceptance": "OPEN",
        "readiness": manifest["readiness"],
        "evidence_label": manifest["evidence_label"],
        "stopping_cause": manifest["stopping_cause"],
        "blockers": manifest["blockers"],
        "binding_failures": manifest["binding_failures"],
        "closure_gaps": manifest["closure_gaps"],
        "spawned": manifest["spawned"],
        "namespaces_changed": manifest["namespaces_changed"],
        "sudo": False,
        "ssh": False,
        "source_sha256": manifest["source"]["sha256"],
        "topology_sha256": manifest["topology_sha256"],
        "package_sha256": None,
        "run_object_sha256": None,
    }
