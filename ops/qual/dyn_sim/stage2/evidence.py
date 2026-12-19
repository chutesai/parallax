"""R7 evidence schema v1; qualification artifacts, never protocol records.

Reuse M's immutable output/provenance primitives. Layout is deterministic;
wall times, invocation ids and process ids describe this invocation. Fixture
sources and open rulings preclude acceptance PASS, including on green pytest.
"""
from __future__ import annotations

import hashlib
import os
from pathlib import Path

from ops.qual.dyn_drills.run import prepare_output, provenance
from ops.qual.dyn_drills.support import REPO, write_json

BUNDLE_FILES = ("invocation.json", "result.json", "budgets.json", "observations.json", "events.jsonl")


def bundle_verdict(result: dict) -> str:
    checks = result.get("checks") or {}
    budgets = result.get("budgets") or []
    if any(value is False for value in checks.values()) or any(r.get("status") == "FAIL" for r in budgets):
        return "FAIL"
    # Historical bundles include REAL Stage 1 transport observations. Neither
    # those nor a helper's green checks prove any T03 production acceptance.
    return "PARTIAL"


def prepare_bundle(out):
    path = Path(out).resolve()
    # M protects tracked files; also protect these as-yet-untracked evidence
    # destinations. This check runs BEFORE mkdir, including for new paths.
    protected = (REPO / "tests/dyn/r7/evidence", REPO / "tests/qual/dyn_sim/stage2/evidence")
    if any(path.is_relative_to(p) for p in protected) and os.environ.get("MESH_DYN_WRITE_EVIDENCE") != "1":
        raise ValueError("versioned R7 evidence requires opt-in MESH_DYN_WRITE_EVIDENCE=1")
    return prepare_output(path)


def write_bundle(out, at: str, result: dict) -> dict:
    from .run import load_stage2_drill
    out = prepare_bundle(out)
    drill = load_stage2_drill(at)
    invocation = provenance(drill)
    # M's Stage 1 source set does not include new stage2 code. Extend its
    # hashes, including tests and allocations, so review can identify dirt.
    paths = [*sorted((REPO / "ops/qual/dyn_sim/stage2").glob("*.py")),
             *sorted((REPO / "tests/qual/dyn_sim/stage2").glob("*.py")),
             REPO / "ops/qual/dyn_sim/stage2/ALLOCATIONS.json"]
    invocation["source_sha256"].update({str(p.relative_to(REPO)): hashlib.sha256(p.read_bytes()).hexdigest()
                                         for p in paths})
    invocation.update(schema_version=1, at=at, source=result.get("source"),
                      sources=result.get("sources", {}), parameters=result.get("parameters", {}))
    gaps = list(dict.fromkeys([*drill.gaps, *result.get("gaps", [])]))
    if result.get("source") != "REAL":
        gaps.append(f"protocol source is FIXTURE: {result.get('fixture')}")
    judged = dict(result, gaps=gaps)
    write_json(out / "invocation.json", invocation)
    write_json(out / "budgets.json", result.get("budgets", []))
    write_json(out / "observations.json", result)
    events = result.get("events", [])
    with (out / "events.jsonl").open("w") as handle:
        import json
        for event in events:
            handle.write(json.dumps(event, sort_keys=True, allow_nan=False) + "\n")
    row = dict(schema_version=1, at=at, verdict=bundle_verdict(judged), acceptance_pass=False,
               evidence_class="historical", source=result.get("source"),
               scenario=result.get("scenario"), gaps=gaps, metrics=result.get("metrics", {}),
               checks=result.get("checks", {}), sources=result.get("sources", {}), evidence=str(out),
               files=sorted(BUNDLE_FILES))
    write_json(out / "result.json", row)
    return row


def write_index(out, rows):
    path = Path(out) / "results.json"
    write_json(path, sorted(rows, key=lambda r: r["at"]))
    return path
