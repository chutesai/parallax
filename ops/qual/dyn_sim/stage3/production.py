"""T04 command adapters and original-input inventory, never fixture authority.

The merged command producers still lack signed accepted-cut observation, real
G duplicate accounting and the productive/native graph. This cut can generate
inputs and reject bad observations; it cannot execute/qualify an AT. Missing
foreign producers and the remaining owned action executor are explicit debt.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
import sys

from ops.qual.dyn_sim.stage2.production import (
    CLASSES, IncompleteProduction, fresh_private_output, source_provenance,
)
from ops.qual.dyn_drills.support import REPO, write_json

SELECTOR = "tests/qual/dyn_fin/stage3/test_production.py::test_production_class"
NEGATIVE_SELECTOR = "tests/qual/dyn_fin/stage3/test_production.py::test_production_negative"
BASELINE_SELECTOR = "tests/qual/dyn_fin/stage3/test_production.py::test_production_honest"
M1_SELECTOR = "tests/qual/dyn_fin/stage1/test_production.py::test_production_m1_prerequisite"


@dataclass(frozen=True)
class Adapter:
    at: str
    adversary: str
    packages: tuple[str, ...]
    sources: tuple[str, ...]
    actions: tuple[str, ...]
    captures: tuple[str, ...]
    negatives: tuple[str, ...]
    honest: str
    outstanding_legs: tuple[str, ...] = (
        "H03 measured quality/false-ejection/loss bands need seal; protocol isolation cannot seal them",
    )
    timeout_s: int = 900

    @property
    def selector(self):
        return f"{SELECTOR}[{self.at}]"


_INGRESS = (
    "mesh/runtime/fleet_owner.py:OwnerTransport.prepare_upload/send",
    "mesh/runtime/backbone/dyn_handlers/publication.py:PublicationService",
    "mesh/runtime/backbone/dyn_handlers/trunk.py:TrunkRounds.contribute/fold_inputs/seal/query",
    "mesh/runtime/fleet_screen.py:FleetScreen.screen_set",
    "mesh/runtime/fleet_async.py:FleetAsync.authenticate",
)
_PACKETS = ("original_signed_packets", "payloads", "original_grants", "joined_identities",
    "authenticated_accepted_set", "canonical_screen_decisions", "terminal_receipts", "ef_before_after")


def _poison(at, name, action, negatives):
    return Adapter(at, name, ("E", "F", "G", "T2", "T5", "LT"), _INGRESS,
        ("Launch actual commands; authenticated Join and productive grant precede original E upload/F ingress",
         action, "Observe whole-set screen, one canonical weight floor, original head CAS and EF settlement"),
        _PACKETS, negatives,
        "same signed policy/cohort/codec/input batch with honest numerical contributions; real UPDATE/EF exactly once")


ADAPTERS = (
    _poison("AT-33a", "poisoned", "Send bounded anti-gradient plus seeded perturbation in actual selected codec",
        ("poisoned-input", "forged-envelope", "payload-fork")),
    _poison("AT-33a.scaled", "scaled", "Send oversized actual numerical factors; retain exact measured norm",
        ("oversized-factor", "false-norm")),
    _poison("AT-33a.sign_flipped", "sign_flipped", "Negate actual numerical factors under original grant/base",
        ("sign-flipped-factor", "wrong-base")),
    _poison("AT-33a.replayed", "replayed", "Replay original signed bytes and re-sign copied prior payload separately",
        ("exact-envelope-replay", "fresh-envelope-old-payload")),
    _poison("AT-33a.stale", "stale", "Submit signed provenance at each authenticated age including first zero-weight age",
        ("beyond-age-bound", "forged-age", "stale-source-cut")),
    Adapter("AT-33b", "malicious_owner", ("E", "I", "A1", "N", "T3"), (
        "mesh/runtime/fleet_proofs.py:candidate_proof_conjunct",
        "mesh/control/services/verifier.py:VerifierService",
        "mesh/runtime/backbone/dyn_handlers/trunk.py:TrunkRounds._full_candidate",
        "mesh/runtime/async_canonical_faa.py:AsyncCanonicalFAA",
    ), (
        "Publish full precommit signed proof with exact assignment/state/parent/policy and independent operator/ASN",
        "Race each original predicate between read and SAME CAS; reject head/FAA effect; retain sticky freeze",
        "Execute qualified same-class or certified canonical recomputation and observe guarded recompute/thaw",
    ), ("precommit_proof", "assignment_cut", "full_candidate_state", "original_parent", "policy_cut",
        "same_cas_receipts", "frozen_cut", "recompute_receipt", "thaw_receipt"),
        ("bad-signature", "assignment-race", "full-state-race", "parent-race", "policy-race",
         "postcommit-proof", "unqualified-recompute", "early-thaw"),
        "honest independent precommit proof authorizes exact full state in original CAS", (
            "H02 qualified same-class deterministic full warm state or explicitly certified canonical recomputation",
            "H03 quality/false-ejection numeric bands need seal")),
    Adapter("AT-33c", "free_rider", ("G", "N", "T3", "R4", "LT"), (
        "mesh/runtime/fleet_lt.py:LTSession/canonical_result",
        "mesh/runtime/fleet_verify.py:VerificationDispatch",
        "mesh/runtime/backbone/dyn_relay/composition.py:ElectedVerificationGrants",
        "mesh/runtime/fleet_verify.py:EjectionBridge",
    ), (
        "Issue actual duplicate verification grant against accepted original work; execute isolated canonical result",
        "Compare full training state/cursor/optimizer/capacity/FAA before and after; verification earns zero productive credit",
        "Free-rider mismatch causes immutable decision, all destination acknowledgements, T03 and restart/rejoin denial",
    ), ("duplicate_grant", "original_work", "isolated_result", "canonical_result", "verification_accounting",
        "training_state_before_after", "ejection_decision", "t03_receipt", "destination_acks", "rejoin_denial"),
        ("free-rider-result", "verification-training-credit", "verification-faa-credit", "duplicate-completion",
         "ejection-race", "restart-rejoin"),
        "honest isolated duplicate agrees; only verification counters advance once; productive state unchanged"),
    _poison("AT-33d", "equivocator", "Send two different valid signed payloads in the SAME contributor slot",
        ("same-slot-payload-fork", "cross-relay-equivocation")),
    Adapter("AT-33e", "sybil", ("B", "E0", "R4", "T4", "T6"), (
        "mesh/runtime/backbone/dyn_handlers/identity.py:register",
        "mesh/runtime/backbone/dyn_handlers/ratelimit.py:register",
        "mesh/control/services/admission_queue.py:DurableAdmissionQueue",
        "pxp2p/src/parallax_node.rs:main",
    ), (
        "Fresh identities send real signed Join with voucher/puzzle and transport-source binding",
        "Observe actual cost/queue/probation/proven policy, immutable revocation and native routing insertion",
    ), ("signed_joins", "cost_receipts", "queue_cut", "probation_cut", "native_routing_cut", "revocation_cut"),
        ("forged-join", "copied-voucher", "invalid-puzzle", "source-spoof", "unqualified-insertion"),
        "valid independent signed honest Join reaches grants and eligible native routing without false ejection"),
    Adapter("AT-33f", "eclipse", ("X1", "X2", "T4", "T6", "Q"), (
        "mesh/runtime/backbone/dyn_relay/attachment.py:Attachment",
        "mesh/discovery/bootstrap.py:validate_source_doc/FirstContact",
        "pxp2p/src/parallax_node.rs:main",
    ), (
        "Launch native pinned multisource bootstrap against our certified loopback relays",
        "Offer colluding certified operator/ASN candidates and forged/stale heads; observe actual dial/cache/router effects",
        "Lose one bootstrap; retain current-head trust, operator/ASN diversity and honest progress",
    ), ("bootstrap_sources", "current_head", "role_certificates", "native_dials", "routing_before_after",
        "operator_asn_bindings", "honest_progress"),
        ("one-operator-eclipse", "forged-source", "stale-head", "revoked-cert", "withheld-bootstrap"),
        "honest independent certified sources sustain routed work after one bootstrap loss"),
    Adapter("AT-33g", "completion_storm", ("G", "N", "T3", "R4", "LT"), (
        "mesh/runtime/fleet_lt.py:LTSession/canonical_result",
        "mesh/runtime/backbone/dyn_relay/composition.py:ElectedVerificationGrants",
        "mesh/runtime/fleet_verify.py:EjectionBridge",
    ), (
        "Dispatch real isolated duplicate work; storm original and conflicting completion identities across relay/restart",
        "Observe exact canonical result and idempotent verification ledger; zero productive tokens/cursor/FAA/capacity",
        "Observe immutable ejection decision, all T03/abandonment acknowledgements and restart rejoin denial",
    ), ("duplicate_grant", "canonical_result", "completion_receipts", "verification_accounting",
        "productive_before_after", "faa_before_after", "destination_acks", "t03_receipt", "rejoin_denial"),
        ("false-completion", "duplicate-completion", "result-fork", "training-credit", "faa-credit", "restart-rejoin"),
        "one honest canonical duplicate completes once; normal productive work still advances independently"),
    Adapter("AT-33h", "honest_async", ("F", "I", "N", "T2", "T5", "LT", "R6"), (
        "mesh/runtime/fleet_async.py:FleetAsync.authenticate/require_install",
        "mesh/runtime/fleet_screen.py:FleetScreen.screen_set",
        "mesh/runtime/fleet_lt.py:LTSession",
    ), (
        "Observe authenticated real base/head/stamp/cadence and accepted set for both classes under CPU profile",
        "Check exact Fraction staleness times base weight and ONE final floor including first zero-weight age",
        "Zero-weight original work stays accountable without install; retain original I window/prefix and retry deadline",
    ), ("signed_stamps", "base_head_cut", "class_limits", "cadence_receipts", "fraction_weights",
        "accepted_set", "screen_decisions", "install_receipts", "original_deadline"),
        ("forged-age", "beyond-bound-install", "intermediate-floor", "cadence-bypass", "prefix-gap"),
        "fresh and in-bound delayed honest cohorts progress at authenticated cadence with exact rational weights"),
    Adapter("AT-34", "partition_failure", ("T1", "A1", "E", "F", "G", "Q", "X1"), (
        "mesh/control/router.py:PartitionRouter",
        "mesh/runtime/backbone/dyn_relay/runtime.py:RelayRuntime",
        "mesh/runtime/backbone/dyn_relay/composition.py:ServiceComposition",
    ), (
        "Bootstrap actual signed registry/router with nonzero E/F homes; verify exact partition cover and route proofs",
        "Observe original partition leases/current fence bundles/current trust and actual quorum voter replacement",
        "Isolate one actual partition; unaffected partitions progress without cross-cluster transaction; heal and fence old effects",
        "Verify summed committed G clock never resets/doubles counts and nonzero-home acknowledged E/F bytes survive heal",
    ), ("signed_registry", "bootstrap_routes", "exact_cover", "partition_leases", "home_receipts",
        "fence_bundles", "current_trust", "quorum_replacement", "per_partition_clocks",
        "isolation_receipts", "heal_receipts", "unaffected_progress"),
        ("cover-gap", "cover-overlap", "stale-route", "expired-partition-lease", "stale-fence", "stale-trust",
         "lost-quorum", "isolated-partition", "heal-old-effect", "clock-double-count"),
        "all real routed partitions/nonzero E/F homes progress and summed clock matches before fault", (
            "scale owns separate 5000 distinct authenticated client gate; small protocol run never qualifies scale",
            "measured route/lease/recovery/resource R-BUDGET needs seal")),
)
REQUIRED_ATS = tuple(a.at for a in ADAPTERS)


def adapter_for(at):
    for a in ADAPTERS:
        if a.at == at:
            return a
    raise ValueError(f"unsupported Stage3 AT: {at}")


def production_command(at="all", *, topology="FIN_TOPOLOGY", out="FRESH", negative=None):
    argv = [sys.executable, "-m", "ops.qual.dyn_sim.stage3.run", "--production", "--cpu"]
    argv += ["--all"] if at == "all" else ["--at", at]
    argv += ["--topology", str(topology), "--out", str(out)]
    if negative:
        argv += ["--negative-control", negative]
    return argv


def production_selectors():
    return {a.at: [f"{BASELINE_SELECTOR}[{a.at}]", a.selector,
            *(f"{NEGATIVE_SELECTOR}[{a.at}:{n}]" for n in a.negatives)] for a in ADAPTERS}


def registry_mapping():
    return dict(common=M1_SELECTOR, selectors=production_selectors(), adapters={
        a.at: dict(asdict(a), selector=a.selector, command=production_command(a.at),
            honest_selector=f"{BASELINE_SELECTOR}[{a.at}]", executor_bound=False,
            negative_controls={n: dict(selector=f"{NEGATIVE_SELECTOR}[{a.at}:{n}]",
                command=production_command(a.at, negative=n)) for n in a.negatives},
            heavy=True, execution_owner="gate", acceptance_pass=False) for a in ADAPTERS},
        aliases={"AT-33o.1": "AT-33b", "33o.1": "AT-33b"},
        classes=list(CLASSES), rank_count=1, full_replica=True, execution_profile="cpu",
        historical_drills_are_acceptance=False, scheduled=False, acceptance_pass=False)


def execution_blockers(*, topology: Path):
    from ops.qual.dyn_sim.stage2.production import execution_blockers as stage2_blockers
    blockers = stage2_blockers(topology=topology, trainers=12)
    # Do not inherit Stage2 action-executor debt as though it were this lane's.
    blockers = [b for b in blockers if b["id"] != "S2-EXEC"]
    blockers.extend([
        dict(id="S3-RUN", owner="runnerend", detail="verified gate-M1/current signed observer, trainer/native handles and isolated link/CAS cuts absent"),
        dict(id="S3-G", owner="serviceend", detail="real duplicate verification grant/result/accounting CAS and immutable ejection source/T03 acknowledgements unmounted"),
        dict(id="S3-LT", owner="lt/ltmount/trainerend/backendend", detail="real accepted-cut/productive source, isolated native codec and committed I install graph incomplete"),
        dict(id="S3-PROOF", owner="ownerend/serviceend/verifyend", detail="full signed precommit proof/parent/assignment/policy original CAS and freeze/recompute live source still required"),
        dict(id="S3-T1", owner="serviceend/trustend", detail="real routed registry/nonzero homes/leases/current trust/voter replacement and partition failure controls need command observations"),
        dict(id="S3-SEAL", owner="hwbind/gate/coordinator", detail="numeric policies sim-only; quality/false-ejection and resource bands need seal"),
        dict(id="S3-EXEC", owner="stage3sim continuation", detail="per-class real session/action executors await above sources; no positive branch on this cut"),
    ])
    return blockers


def require_production(*, at, topology, negative=None, honest=False):
    a = adapter_for(at)
    if negative is not None and (negative not in a.negatives or honest):
        raise ValueError(f"invalid {at} negative/honest selection")
    blockers = execution_blockers(topology=Path(topology))
    raise IncompleteProduction("; ".join(b["id"] + ": " + b["detail"] for b in blockers))


def provenance():
    source = source_provenance()
    from ops.qual.dyn_fin.m1 import sha256_file
    import hashlib
    import json
    paths = source["source_sha256"]
    paths.update({str(p.relative_to(REPO)): sha256_file(p)
        for p in (REPO / "ops/qual/dyn_sim/stage3").glob("*.py")})
    paths["ops/qual/dyn_drills/model.py"] = sha256_file(REPO / "ops/qual/dyn_drills/model.py")
    source["source_manifest_sha256"] = hashlib.sha256(json.dumps(paths, sort_keys=True).encode()).hexdigest()
    return source


def run_production_suite(out, *, topology, ats=REQUIRED_ATS, negative_controls=False,
                         negative=None, honest=False, plan_only=False):
    ats = tuple(ats)
    if not ats or len(set(ats)) != len(ats):
        raise ValueError("nonempty unique Stage3 selectors required")
    if negative is not None and (len(ats) != 1 or negative_controls or honest):
        raise ValueError("one independent negative requires one AT and no other mode")
    for at in ats:
        a = adapter_for(at)
        if negative is not None and negative not in a.negatives:
            raise ValueError(f"unknown {at} negative: {negative}")
    blockers = execution_blockers(topology=Path(topology))
    source = provenance()
    out = fresh_private_output(Path(out))
    rows = []
    for at in ats:
        a = adapter_for(at)
        legs = ["honest", "enforcement", *a.negatives] if negative_controls else [negative or ("honest" if honest else "enforcement")]
        rows.append(dict(at=at, adversary=a.adversary, source="PRODUCTION_COMMAND",
            evidence_class="source-readiness-only", verdict="INCOMPLETE", executed=False,
            acceptance_pass=False, plan_only=plan_only, requested_legs=legs,
            observations=[], signatures=[], cuts=[], tensors=[], receipts=[],
            blockers=blockers, adapter=asdict(a), provenance=source,
            cleanup=dict(started_processes=[], survivors=[], complete=True)))
    write_json(out / "registry.json", registry_mapping())
    write_json(out / "results.json", rows)
    return rows
