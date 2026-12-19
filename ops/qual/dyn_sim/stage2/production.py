"""T03 production command boundary. Missing producers return INCOMPLETE.

This module never constructs membership, rollout, proof, admission or class
authorities. The integrated M1 driver has no accepted-run verifier yet, and
production_session has no signed-cut observer/child-handle export. Consequently
there is deliberately no acceptance success branch on this producer cut.
The registry describes execution debt as well as foreign prerequisites.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

from ops.qual.dyn_drills.support import REPO, write_json
from ops.qual.dyn_fin import m1

REQUIRED_ATS = tuple(f"AT-32{s}" for s in "abcdf")
CLASSES = ("spark-gb10-128", "m5max-128")
SELECTOR = "tests/qual/dyn_fin/stage2/test_production.py::test_production_adapter"
NEGATIVE_SELECTOR = "tests/qual/dyn_fin/stage2/test_production.py::test_production_negative"
M1_SELECTOR = "tests/qual/dyn_fin/m1/test_e2e_cases.py::test_m1_e2e_full_production_cpu_loop"
EXIT_INCOMPLETE = 3


class IncompleteProduction(RuntimeError):
    """Missing real command/source/seal; neither a skip nor acceptance PASS."""


@dataclass(frozen=True)
class Adapter:
    at: str
    package: str
    sources: tuple[str, ...]
    actions: tuple[str, ...]
    captures: tuple[str, ...]
    negatives: tuple[str, ...]
    outstanding_legs: tuple[str, ...]
    timeout_s: int = 900
    process_limit: int = 50

    @property
    def selector(self):
        return f"{SELECTOR}[{self.at}]"


ADAPTERS = (
    Adapter("AT-32a", "R1", (
        "mesh/control/liveness.py:LivenessAggregator.submit_authenticated/tick/recover",
        "mesh/control/liveness.py:transfer_liveness/AcceptedFenceReader",
        "mesh/runtime/backbone/dyn_handlers/session.py:register",
    ), (
        "Join distinct signed rank1 participants; submit original authenticated heartbeat batches",
        "stall connected dispatcher watch; attempt stale effect; resnapshot current authenticated cut",
        "stop actual trainer while relay remains healthy; wait original heartbeat/session expiry",
        "replay identical signed heartbeat through another relay and after expiry; never renew",
        "replace members leader; attempt old leader effect; recover one ORIGINAL live relay lease",
        "change current relay eligibility/fence; transfer signed liveness under original deadline",
    ), (
        "signed_join", "original_heartbeat", "batch_receipt", "watch_before", "watch_after",
        "expiry_before", "expiry_after", "replay_receipt", "old_leader_receipt",
        "original_lease", "recovered_lease", "eligibility_cut", "fence_cut", "transfer_receipt",
        "budget_samples", "recovery_samples",
    ), ("replay", "expired", "stalled-watch", "stopped-trainer", "old-leader",
        "second-lease", "ineligible-relay", "stale-fence"), (
        "scale: 2000 distinct authenticated R1 logical clients; <=500 transport run cannot qualify",
        "coordinator/gate: measured txn/value/request/lease/recovery R-BUDGET needs seal",
    )),
    Adapter("AT-32b", "R2", (
        "mesh/control/services/rollout.py:MountedRolloutController.step/upgrade_order",
        "mesh/node_supervisor/upgrade.py:AuthenticatedUpgradeSource/UpgradeAgent.consume",
        "mesh/runtime/fleet_lr.py:upgrade_safe_point",
    ), (
        "stage two distinct executable package inventories N and N+1; verify signed package bindings",
        "publish certified upgrade order and valid_from token; consume on learner AND owner safe points",
        "run actual monotonic 120000ms canary on production commands, no accelerated test clock",
        "exact full warm transfer; rejoin at token boundary; enforce capacity floor on every wave",
        "abort/restart/rollback to original package without frozen block or stale-version commit",
    ), (
        "package_n", "package_next", "package_inventory_n", "package_inventory_next",
        "signed_order", "package_amendment", "valid_from_cut", "learner_upgrade", "owner_upgrade",
        "warm_before", "warm_after", "rejoin_receipt", "rollback_receipt", "capacity_samples",
        "canary_samples",
    ), ("same-package", "forged-order", "early-token", "short-canary", "missing-owner",
        "warm-reset", "capacity-floor", "stale-version"), (
        "gate: timed 120000ms canary and owner/learner command execution",
        "packageend/H04: native N/N+1 package install and restart qualification",
        "coordinator: health/capacity policy measured commitments needs seal",
    )),
    Adapter("AT-32c", "R3", (
        "mesh/control/services/replicas.py:CandidateProofStore.page/publish/import_promotion",
        "mesh/runtime/dyn_ownership/standby.py:CandidateShadow",
        "mesh/runtime/fleet_proofs.py:candidate_proof_conjunct/disabled_conjunct",
    ), (
        "fan out ORIGINAL assigned evidence; verify receiver assignment and authenticated cursor",
        "compare qualified same-class CPU full-state recomputation including optimizer/router/intake/lineage",
        "publish signed candidate proof BEFORE original head CAS; promote/activate under original predicates",
        "race full-state/parent/assignment/cert/policy between read and commit; refuse each stale effect",
        "retain postcommit StandbyDigest observation separately; disabled mode writes no row/field",
    ), (
        "assignment_cut", "original_evidence", "fanout_receipt", "candidate_state", "reference_state",
        "signed_candidate_proof", "precommit_cut", "commit_receipt", "promotion_receipt",
        "activation_receipt", "postcommit_digest", "disabled_cut", "race_receipts",
    ), ("full-state-race", "parent-race", "assignment-race", "cert-race", "policy-race",
        "postcommit-only", "disabled-row", "disabled-field"), (
        "H02: same-class native determinism/exact warm state; CPU comparison is protocol only",
        "H03: certified cross-backend recomputation/loss policy; no CUDA/Metal bit equality claim",
    )),
    Adapter("AT-32d", "R4", (
        "mesh/runtime/backbone/dyn_handlers/identity.py:register",
        "mesh/runtime/backbone/dyn_handlers/ratelimit.py:register",
        "mesh/control/services/admission_queue.py:DurableAdmissionQueue/ProvenWindowSource",
    ), (
        "send genuinely signed fresh-key Join flood through transport-source limiter/pre-auth/crypto/native routing",
        "observe current authenticated FIFO/reservation/probation/proven windows at original deadlines",
        "consume immutable elected revocation and SAME T03 fence; observe durable alarm source",
        "restart real relay/members command; rejoin revoked identity; prove durable denial and FIFO fairness",
    ), (
        "signed_joins", "transport_source", "limiter_receipts", "crypto_receipts", "native_routing_receipts",
        "fifo_before", "fifo_after", "probation_cut", "proven_window", "revocation_decision",
        "t03_receipt", "alarm_source", "restart_denial", "fairness_samples",
    ), ("forged-join", "source-spoof", "fifo-bypass", "deadline-reset", "probation-owner",
        "revocation-race", "restart-rejoin", "missing-alarm"), (
        "coordinator: signed sim-only flood/bucket/probation/ASN numeric values needs seal",
        "gate: production-source fairness/deadline/restart execution; no arithmetic flood count",
    )),
    Adapter("AT-32f", "R6", (
        "mesh/control/services/classes.py:TargetPolicyReader",
        "mesh/runtime/capability.py:accum_for/sealed_target_policy",
        "mesh/runtime/fleet_lr.py:AccumulationWindow.record/consume_class_accumulation",
    ), (
        "read authenticated map/caps/source/reservation for exactly Spark/CUDA and M5/MLX rank1/full replica",
        "execute actual CPU interface microsteps with authenticated accumulation; count productive masked tokens",
        "compare optimizer-commit counts with accumulation windows; zero-target batches earn no microstep",
        "capture full disjoint unified-memory components once; CPU is execution profile only",
    ), (
        "map_cut", "capability_evidence", "source_cut", "reservation_receipt", "accumulation_receipts",
        "microstep_samples", "productive_completion", "residency_capture",
    ), ("third-class", "wrong-map", "stale-source", "missing-reservation", "input-token-credit",
        "wrong-accumulation", "double-uma", "early-optimizer"), (
        "H01: measured full replica/device fit, sustained rate and caps/reserve needs seal",
        "H03: homogeneous/mixed loss; CPU interface execution never supplies device evidence",
    )),
)


def adapter_for(at: str) -> Adapter:
    if at == "AT-32e":
        raise ValueError("AT-32e EXCLUDED by owner; never a required skip/pass")
    for adapter in ADAPTERS:
        if adapter.at == at:
            return adapter
    raise ValueError(f"unknown production adapter: {at}")


def production_command(at="all", *, topology="FIN_TOPOLOGY", out="FRESH", trainers=12, negative=None):
    argv = [sys.executable, "-m", "ops.qual.dyn_sim.stage2.run", "--production", "--cpu",
            "--at", at, "--trainers", str(trainers), "--topology", str(topology), "--out", str(out)]
    if negative is not None:
        argv += ["--negative-control", negative]
    return argv


def registry_mapping() -> dict:
    """S2-REGISTRY handoff, freshly allocated; no historical Fixture* selectors."""
    rows = {}
    for a in ADAPTERS:
        rows[a.at] = dict(asdict(a), selector=a.selector,
            command=production_command(a.at), heavy=True, execution_owner="gate", scheduled=False,
            negative_controls={n: dict(selector=f"{NEGATIVE_SELECTOR}[{a.at}:{n}]",
                command=production_command(a.at, negative=n)) for n in a.negatives},
            required_inputs=["gate-proven M1 on exact clean main/package/run/root",
                "sealed topology", "current signed cuts/signatures/receipts and real tensor bytes",
                "original request identities and deadlines", "measured policy/budget seals"],
            executor_bound=False, acceptance_pass=False)
    return dict(request_id="S2-REGISTRY", owner="stage3sim",
        file="ops/qual/dyn_drills/model.py", symbols=["COMMON", "ATS", "load_drill"],
        required_ats=list(REQUIRED_ATS), excluded={"AT-32e": "EXCLUDED"},
        common=M1_SELECTOR, prerequisite_selector=M1_SELECTOR, adapters=rows,
        selectors={a.at: [a.selector] for a in ADAPTERS},
        classes=list(CLASSES), rank_count=1, full_replica=True,
        historical_drills_are_acceptance=False, acceptance_pass=False,
        execution_debt="per-AT command action executors await S2-RUN observer/handles; no positive branch")


def source_provenance() -> dict:
    paths = set(m1.SOURCE_PATHS) | {"ops/fleet/test_environment.py"}
    paths.update(str(p.relative_to(REPO)) for p in (REPO / "ops/qual/dyn_sim/stage2").glob("*.py"))
    paths.update(f"ops/qual/dyn_drills/at32{s}.py" for s in "abcdf")
    for a in ADAPTERS:
        paths.update(s.split(":", 1)[0] for s in a.sources)
    hashes = {p: m1.sha256_file(REPO / p) for p in sorted(paths)}
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=REPO, text=True, timeout=10).strip()
    return dict(git_head=git("rev-parse", "HEAD"), tree=git("rev-parse", "HEAD^{tree}"),
        dirty=bool(git("status", "--porcelain=v1", "--untracked-files=all")), source_sha256=hashes,
        source_manifest_sha256=hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest(),
        package_sha256=None, run_object_sha256=None, trusted_root_sha256=None,
        note="source hashes never substitute for executed signed package/run/cut hashes")


def execution_blockers(*, topology: Path, trainers: int) -> list[dict]:
    """Read-only source/host readiness; never proof of production execution."""
    if type(trainers) is not int or not 2 <= trainers <= 2000:
        raise ValueError("--trainers must be an integer in [2,2000]; scale owns the 2000-client result")
    from ops.fleet import test_environment as environment
    blockers = []
    try:
        environment.sealed_namespace(topology)
    except (environment.TestEnvError, OSError, ValueError, KeyError, TypeError) as exc:
        blockers.append(dict(id="S2-TOPOLOGY", owner="runnerend/gate", detail=str(exc)))
    try:
        blockers.extend(dict(id="S2-PRODUCT:" + cap.cap_id, owner=cap.owner, detail=cap.detail)
                        for cap in m1.preflight(REPO, steps=3) if not cap.ok)
    except (OSError, ValueError, ImportError) as exc:
        blockers.append(dict(id="S2-ENV", owner="merge/runnerend", detail=
            f"read-only production preflight unavailable ({type(exc).__name__}); no install/sync"))
    blockers.extend([
        dict(id="S2-RUN", owner="runnerend", detail=
            "M1 verify_gate_run accepted-run verifier and production_session signed-cut observer, "
            "exact trainer/pxp2p handles, listener handoff and N-client launch unmounted"),
        dict(id="S2-SEAL", owner="gate/coordinator", detail=
            "current package/run/root and measured budget/policy seals absent; needs seal"),
        dict(id="S2-EXEC", owner="stage2sim continuation after S2-RUN", detail=
            "per-AT production fault/action execution not bound; specs/oracles are readiness only"),
    ])
    return blockers


def require_production(*, at: str, topology: Path, trainers: int, negative=None) -> None:
    a = adapter_for(at)
    if negative is not None and negative not in a.negatives:
        raise ValueError(f"unsupported {at} negative control: {negative}")
    blockers = execution_blockers(topology=topology, trainers=trainers)
    raise IncompleteProduction("; ".join(b["id"] + ": " + b["detail"] for b in blockers))


def fresh_private_output(out: Path) -> Path:
    out = Path(out).absolute()
    if any(p.is_symlink() for p in (out, *out.parents)):
        raise ValueError("production output may not contain symlinks")
    private = REPO / ".artifacts/fin"
    if not out.is_relative_to(private) or out == private or ".." in out.parts:
        raise ValueError("production output must be fresh private scratch under this tree's .artifacts/fin/<lane>")
    fin_tmp = os.environ.get("FIN_TMP")
    if not fin_tmp or not out.is_relative_to(Path(fin_tmp).absolute()) or out == Path(fin_tmp).absolute():
        raise ValueError("production output must be a fresh child of FIN_TMP")
    out.mkdir(parents=True, exist_ok=False)
    return out


def run_production_suite(out, *, topology, trainers, ats=REQUIRED_ATS, negative=None, plan_only=False):
    ats = tuple(dict.fromkeys(ats))
    if not ats or (negative is not None and len(ats) != 1):
        raise ValueError("select at least one adapter; a negative control requires exactly one AT")
    for at in ats:
        a = adapter_for(at)
        if negative is not None and negative not in a.negatives:
            raise ValueError(f"unsupported {at} negative control: {negative}")
    blockers = execution_blockers(topology=Path(topology), trainers=trainers)
    out = fresh_private_output(Path(out))
    source = source_provenance()
    rows = []
    for at in ats:
        a = adapter_for(at)
        row = dict(at=at, source="PRODUCTION_COMMAND", verdict="INCOMPLETE", acceptance_pass=False,
            evidence_class="source-readiness-only", executed=False, plan_only=plan_only,
            requested_trainers=trainers, requested_negative=negative, blockers=blockers,
            adapter=asdict(a), provenance=source, observations=[], signatures=[], cuts=[], tensors=[], receipts=[],
            cleanup=dict(started_processes=[], survivors=[], complete=True),
            outstanding_legs=list(a.outstanding_legs))
        write_json(out / (at + ".json"), row)
        rows.append(row)
    write_json(out / "registry.json", registry_mapping())
    write_json(out / "results.json", rows)
    return rows
