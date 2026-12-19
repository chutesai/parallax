"""T02 Stage1 production acceptance inventory and failure oracles.

    python -m ops.qual.dyn_drills.fin_stage1 --at all --plan-only --out FRESH

This cut supplies selectors, bounded scenarios, negative oracles and exact-PID
fault mechanics. It DOES NOT supply a positive production executor: integrated
M1 cannot yet execute; testenv's live production environment and B8 sockets are
not published. Both plan and execute requests return 3/INCOMPLETE. No source
probe, unsigned transcript or runner-contract pass authorizes an acceptance.

The existing model.py/COMMON and historical drivers belong to stage3sim. The
registry_mapping() handoff replaces them without importing historical tests.
"""

from __future__ import annotations

import argparse
import ast
from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path
import signal
import subprocess
import sys

from ops.qual.dyn_fin import m1

ROOT = Path(__file__).resolve().parents[3]
EXIT_CONFIG = 2
EXIT_INCOMPLETE = 3
COMMON = "tests/qual/dyn_fin/stage1/test_production.py::test_production_m1_prerequisite"
CASE_SELECTOR = "tests/qual/dyn_fin/stage1/test_production.py::test_production_case"
M1_SELECTOR = "tests/qual/dyn_fin/m1/test_e2e_cases.py::test_m1_e2e_full_production_cpu_loop"
CLASSES = ("spark-gb10-128", "m5max-128")


class IncompleteCase(RuntimeError):
    """Missing genuine production evidence/mount. Never an acceptance pass."""


class OracleFailure(AssertionError):
    """A safety/liveness invariant failed, irrespective of reported labels."""


@dataclass(frozen=True)
class Case:
    case_id: str
    at: str
    scenario: str
    oracles: str
    failpoints: tuple[str, ...] = ()
    scope: str = "cpu"
    timeout_s: int = 900
    process_limit: int = 50
    heavy: bool = True
    cut: str = ""
    victim: str = ""

    @property
    def selector(self) -> str:
        return f"{CASE_SELECTOR}[{self.case_id}]"


def _case(at, scenario, oracles, *failpoints, scope="cpu", timeout_s=900, process_limit=50):
    return Case(at, at, scenario, oracles, failpoints, scope, timeout_s, process_limit)


# Every row of DYNAMIC_FLEET §3.2, in order. Named edge cuts distinguish the
# three session-loss states and the no-capacity/timeout retry paths; a crash
# only at state names does not cover the table.
TRANSITION_CUTS = (
    "active-start-handoff", "handoff-seal", "handoff-timeout",
    "holder-loss-active", "holder-loss-handoff", "holder-loss-sealed",
    "sealed-ready", "sealed-target-timeout",
    "orphan-assign", "orphan-no-capacity", "frozen-capacity",
    "adopting-ready", "adopting-timeout",
    "S-11b-no-capacity-frozen", "S-12-CM-13-durability-gap",
)
_BASE_CASES = (
    _case("AT-1", "full-shape 1x/2x residency on both target classes",
          "signed measured class caps/reserve; full replica; owner eligibility never defaulted",
          scope="hardware"),
    _case("AT-2", "fresh production participants with one certified bootstrap; kill each relay after discovery; bad/expired/lower-seq/wrong-image records",
          "real grants and bytes continue; bounded refusal; persisted head floors", "IP-1", "IP-8", "IP-12", "IP-13"),
    _case("AT-3", "two isolated production containers share one actual SNAT address",
          "distinct authenticated identities; real grant/corpus bytes; loopback is insufficient", scope="linux"),
    _case("AT-4", "retry identical Join then race two launch nonces for one key; wrong-key token and forged signature",
          "one live incarnation; original retry identity; bad binding/signature refused"),
    _case("AT-5", "partition owner+relay from etcd; adopt elsewhere; heal; pause real handler between predicate/effect; reorder same-term publication",
          "zero old-term commits after adoption; one active holder; stale/duplicate effect refused", "IP-3", "IP-4", "IP-16"),
    _case("AT-6", "stall production dispatcher watch with connected client; compact past its revision; attempt stale effect",
          "live dispatcher refuses stale commit; recovers only after current authenticated resnapshot", "IP-15"),
    _case("AT-7", "rank1 signed CPU policy: stop/delay rank at adoption/handoff/remap; mismatched rank descriptor",
          "whole node abort within sealed T_coll; other node PIDs unchanged; no inherited eight-rank production policy", "IP-1", "IP-2", "IP-4"),
    _case("AT-9", "production owner handoff at exact committed cut; uninterrupted same-class reference",
          "full masters/moments/adapters/counters/router/intake/lineage bytes exact; cross-class authorization requires certified recompute"),
    _case("AT-10", "same fleet: SIGKILL all owner ranks #1; SIGKILL all owner ranks #2; SIGKILL multi-block owner ranks #3; zero-block learner adopts",
          "all affected blocks ACTIVE within sealed bound; no dual holder/reset outside policy/version regression/reapplied evidence", "IP-1"),
    _case("AT-11", "SIGSTOP real owner; wait for fenced adoption; SIGCONT; replay identical signed heartbeat through second relay and after T_hb_max",
          "resumed old owner cannot commit; neither replay extends session lease or progress", "IP-2", "IP-18"),
    _case("AT-12", "supersede during live partial round; duplicate/overlap/forged set; lose commit reply and query same outcome; insufficient quorum",
          "actual numeric capture and signed provenance/EF receipts; one settlement; NOOP under quorum; exact frozen method/key and current relay RoleCert", "IP-7", "IP-11", "IP-17"),
    _case("AT-13", "kill actual G leader before and after commit; kill range holder; abandon/recover; cross multiple clock thresholds",
          "exact productive tokens; no overlapping ranges/retraining; abandoned counted once; monotone ordered clock and declared budget action", "IP-1", "IP-11"),
    _case("AT-14", "kill etcd leader/voter/quorum and recover; compact stalled watch; actual ENOSPC in bounded isolated etcd+blob volumes; attempt old-backup restore into live run",
          "no quorum commits/divergence; actual OS ENOSPC observed; restore refuses persisted-floor rollback; no fake disk-full flag", "IP-1", "IP-3", "IP-5", "IP-15", scope="cpu+isolated-filesystem"),
    _case("AT-15a", "restart same relay process in same fleet without changing placement; recover durable mailbox/trunk bytes; stale ACK",
          "placement unchanged; sequences continue; exact acknowledged bytes; stale ACK deletes nothing; no replay", "IP-1", "IP-7"),
    _case("AT-15b", "replace production relay endpoint with same certified identity using actual Q protocol; recover bytes",
          "current certificate/head/CRL and endpoint; mailbox/ownership/trunk intact; old endpoint/ACK cannot erase data", "IP-1", "IP-9"),
    _case("AT-16", "actual signed v2 opening/genesis/READY and capability; T_open_max; T_ready exclusion/replacement exhaustion; DRAINING Join",
          "no train before TRAINING; assignment starts T_ready; exhaustion stays OPENING; DRAINING refuses; no test eligibility authority"),
    _case("AT-17", "inspect actual native participant sockets, child argv/env and production admission/authority path",
          "no non-loopback trainer listener/control-store access/remote tools; genesis supplied by relays; frozen two-class rank1 policy"),
    _case("AT-18", "7200s CPU production churn 10%/10min join+leave; actual relay replacement each 30min",
          "99.5% logical heartbeat overall AND each required window; zero dual holders/stale commits/grant overlap; monotone clock; sealed recovery bounds; measured bytes against 100Mbit/s target, never cap",
          "IP-1", "IP-3", "IP-9", "IP-18", timeout_s=10800),
    _case("AT-19", "mixed target-class physical churn at >=4 trainers and signed fleet size",
          "fresh join/handoff/drain/kill/restart and sealed loss band; three-node smoke cannot qualify", scope="hardware"),
    _case("AT-20", "mixed target-class capacity above three-node smoke at signed fleet size",
          "measured full replica/load/rate/reserve/token caps; larger-size seal required; old eight-PRO wording superseded", scope="hardware"),
    _case("AT-21", "invoke retained OwnerSupervisor/AssignmentStore/finality entrypoints during real production run",
          "old authorities inert; no control row or local-clock assignment bypass"),
    _case("AT-22", "hold learner's old authenticated holder map through ownership change; submit old evidence",
          "stale evidence refused; hash router never selects an owner"),
    _case("AT-23", "send stale-term and uncommitted EVL frame through mounted production transport",
          "neither covered nor installed; real committed frame installed exactly"),
    _case("AT-23-FAA", "actual G work receipt -> signed FAA publication/version fetch/install; replay stale-term frame",
          "genuine source/work proof and two-copy FAA receipts; stale frame never covered/installed; no injected work checker"),
    _case("AT-24", "export/verify/eval/bench production processes continue after handoff then owner failover",
          "complete export closure and hashes match committed cut; eval and bench advance on real bytes", "IP-1"),
    _case("AT-25", "one certified bootstrap; discover peers; kill bootstrap; wrong PeerId/cert; forged/expired/stale/withheld records",
          "certified cache sustains work; bad records refused; withholding fails within sealed bound", "IP-1", "IP-8", "IP-13"),
    _case("AT-26", "one-operator certified eclipse plus 100 sybil routing candidates through actual discovery",
          "operator/ASN diversity retained; unqualified head and DHT insertion refused"),
    _case("AT-27", "move real payload bytes while injecting link latency/loss, saturation/refusal threshold and jitter",
          "measured live throughput/latency; SLO failover <=30s; signed hysteresis/probe budget; no jitter flap; overload redistributes", "IP-4", "IP-7", "IP-14"),
    _case("AT-28a", "replace actual etcd voter learner-add/catchup/promote/remove under production load; replace cert/CRL/endpoint; stale/skew/equivocating heads",
          "heads continue; no quorum loss; current-head trust rejects old/revoked/below-floor records; trainers unaffected", "IP-1", "IP-6", "IP-9", "IP-12", "IP-13"),
    _case("AT-28b", "same voter/certificate replacement while real placement move is in flight; crash at voter add/promote/remove",
          "heads and bytes continue; no quorum loss or trainer restart; old cert/endpoint refused", "IP-1", "IP-9", "IP-12"),
    _case("AT-29", "new relay real AutoNAT/service probe then Q copies home/mailbox/tile bytes; crash each move boundary",
          "actual network probes/copy/repair; destination bytes verified before epoch commit/remove; no participant restart", "IP-9"),
    _case("AT-30", "kill one replica after real two-copy ACK; replace and repair; kill second before ACK; double loss inside repair window; rebuild origin tiles; conflicting mailbox bytes",
          "ACKed bytes survive single loss; no duplicate apply; trunk NOOP then resumes; tiles >=2; double-loss EVL FROZEN+alarm, no rollback/unverifiable install; planned removal never degraded", "IP-9", "IP-10", "IP-17"),
    _case("AT-31", "500 real CPU clients + 6 relays: Join storm, steady state, completed churn and live registry join/leave",
          "measure txn/lease/watch/bytes/fd/memory/probe/balance against signed budgets; process restart alone is not live registry churn", timeout_s=10800, process_limit=1100),
)
CASES = (*_BASE_CASES, *(
    Case(f"AT-8-{cut}-{victim}", "AT-8",
         f"same production fleet: reach {cut}; SIGKILL {victim}; recover/retry; deliver late receipts",
         ("FROZEN with zero ACTIVE holders when no qualified capacity; alarm; no grant/install; preserved committed bytes and fence"
          if cut == 'S-11b-no-capacity-frozen' else
          "FROZEN and alarm on durability gap; no ACTIVE holder, rollback or unverifiable install; missing copies never become durable ACKs"
          if cut == 'S-12-CM-13-durability-gap' else
          "one ACTIVE holder; committed SEALED manifest wins; no permanent OPEN attempt; late receipt inert; exact recovered bytes"),
         ("IP-1", "IP-9", "IP-16"), cut=cut, victim=victim)
    for cut in TRANSITION_CUTS for victim in ("donor", "target", "planner", "relay")
))


def select_cases(at: str) -> tuple[Case, ...]:
    if at == "all":
        return CASES
    selected = tuple(c for c in CASES if c.at.lower() == at.lower())
    if not selected:
        raise ValueError(f"unsupported or unsplit Stage1 AT: {at}")
    return selected


def production_selectors() -> dict[str, list[str]]:
    return {at: [c.selector for c in CASES if c.at == at]
            for at in dict.fromkeys(c.at for c in CASES)}


def hardware_legs() -> dict:
    """HW-STAGE1-REGISTRY exact callable; device-free data, no evidence import.

    hwbind must CALL this function and bind its own authenticated study runner;
    presence of this symbol is not execution. Numeric size/bands need seal.
    """
    legs = {}
    for label, study, ats, minimum, signed_size in (
        ("h05-first-smoke", "first-run", ["AT-7", "AT-9", "AT-10", "AT-15b", "AT-24"], 3, False),
        ("at19-churn", "at19", ["AT-19"], 4, True),
        ("at20-capacity", "at20", ["AT-20"], 4, True),
        ("h06-mixed-capacity", "capacity", ["H06"], 4, True),
    ):
        legs[label] = dict(study_id=study, evidence_label=label, at=ats,
            runner_module="ops.qual.dyn_hardware.run", classes=list(CLASSES),
            shape="fine3_f7168_k10", rank_count=1, full_replica=True,
            minimum_trainers=minimum, requires_signed_size=signed_size,
            numeric_limits="UNSEALED", owner_eligibility="authenticated-policy-only",
            smoke_satisfies=False, cpu_acceptance=False, hardware_pass=False,
            execution_owner="hwbind", execution_requires="coordinator host slot + sealed inputs")
    return legs


def registry_mapping() -> dict:
    return dict(request_id="S1-REGISTRY", owner="stage3sim", file="ops/qual/dyn_drills/model.py",
        symbols=["COMMON", "ATS", "load_drill"], common=COMMON,
        prerequisite_selector=M1_SELECTOR, selectors=production_selectors(),
        hardware_legs=hardware_legs(), historical_drills_are_acceptance=False,
        full_churn_job=[sys.executable, "-m", "ops.qual.dyn_drills.run", "--at", "AT-18",
                        "--full-churn", "--duration", "7200", "--out", "FRESH"],
        scheduled=False, acceptance_pass=False,
        requirements=["same integrated main and signed CPU artifacts as gate-proven M1",
            "GATE then HEAVY; load1<12; all production cases heavy",
            "no fixture COMMON; no tests/dyn authority imports or row seeding",
            "map AT-23 EVL and AT-23-FAA separately; AT-15a/b and AT-28a/b separately",
            "AT-3 Linux SNAT and actual isolated-filesystem AT-14 remain separately labeled",
            "register hardware AT-1/19/20 without CPU COMMON as a passing physical prerequisite"])


F_REGRESSIONS = (
    ("test_B_E0_frozen_method_name_seam_is_explicit", "F-R1-B1"),
    ("test_AT12_deployable_relay_role_supersession_path", "F-R2-BE1"),
)


def owner_transport_blockers(root: Path) -> list[dict]:
    """Retain old exclusions as blockers if reintroduced; no fixture PASS claim.

    Latest merged disposition: ownerfinish ecaf15ee / merge a8dac38e; real RPC
    regressions in f/test_rpc.py replaced the prior xfail and RoleCert skip.
    Stage1 gate still owes production partials/numeric/provenance execution.
    """
    try:
        tree = ast.parse((root / "tests/dyn/f/test_rpc.py").read_text())
    except (OSError, SyntaxError, UnicodeError):
        tree = ast.Module(body=[], type_ignores=[])
    definitions = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}
    module_marks = [n.value for n in tree.body if isinstance(n, ast.Assign)
                    and any(isinstance(t, ast.Name) and t.id == "pytestmark" for t in n.targets)]
    blockers = []
    for name, request_id in F_REGRESSIONS:
        fn = definitions.get(name)
        marks = [*module_marks, *(fn.decorator_list if fn else [])]
        excluded = any(isinstance(n, ast.Attribute) and n.attr in ("skip", "skipif", "xfail")
                       for mark in marks for n in ast.walk(mark))
        excluded = excluded or any(isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
                                  and n.func.attr in ("skip", "xfail")
                                  for body in [*(fn.body if fn else []), *tree.body]
                                  if not isinstance(body, (ast.FunctionDef, ast.ClassDef))
                                  for n in ast.walk(body))
        if fn is None or excluded:
            blockers.append(dict(id=request_id, owner="owner/next serial ownerfinish window",
                detail=f"missing or excluded retained regression: {name}; AT12 remains blocked"))
    return blockers


def execution_blockers(root: Path, *, m1_evidence: Path | None = None) -> list[dict]:
    missing = [dict(id="M1:" + c.cap_id, owner=c.owner, detail=c.detail)
               for c in m1.preflight(root, steps=3) if not c.ok]
    missing.extend(owner_transport_blockers(root))
    # No gate-M1 accepted-cut verifier or live environment session exists on
    # this cut. Do not accept a JSON PASS, directory presence, signature from
    # a test-owned root, or an AST symbol as a substitute for those mounts.
    missing.extend([
        dict(id="S1-M1-PROOF", owner="m1 + gate", detail=
             "gate-proven exact-main M1 accepted-cut/signature/receipt verifier unmounted; "
             f"supplied evidence path={m1_evidence is not None}; metadata cannot qualify"),
        dict(id="S1-LIVE-ENV", owner="testenv", detail=
             "ops.fleet.test_environment live production session/handles/cut observer not published; "
             "no substitute server/provider or direct authority writes"),
        dict(id="S1-FAULT-MOUNTS", owner="services + testenv", detail=
             "B8 sealed sim failpoint/control surface for dispatcher watch/links/commit cuts unbound; "
             "actual isolated ENOSPC/old-backup restore mount unbound"),
    ])
    return missing


def require_production_prerequisites(root: Path, *, case: Case | None = None) -> None:
    blockers = execution_blockers(root)
    if case and case.scope != "cpu":
        blockers.append(dict(id="S1-EXTERNAL-LEG", owner="hwbind/netfinish/testenv",
            detail=f"{case.at} requires separately labeled {case.scope} execution"))
    raise IncompleteCase("production acceptance INCOMPLETE: " + "; ".join(
        f"{b['id']}: {b['detail']}" for b in blockers))


class FaultTarget:
    """Exact unreaped direct child only; never accept a PID from evidence JSON.

    Production testenv must own descendants and expose individual handles;
    killing a supervisor alone does not establish an all-rank AT10 kill.
    """

    def __init__(self, child: subprocess.Popen):
        if not isinstance(child, subprocess.Popen):
            raise TypeError("fault target must be an owned direct subprocess")
        if child.poll() is not None:
            raise IncompleteCase("fault target already exited")
        self.child = child
        self.identity = m1._ProcessHandle(child.pid, child=child)

    def send(self, action: int) -> None:
        if action not in (signal.SIGSTOP, signal.SIGCONT, signal.SIGKILL):
            raise ValueError("fault action must be SIGSTOP, SIGCONT or SIGKILL")
        if self.child.poll() is not None:
            raise IncompleteCase("fault target exited; no signal sent")
        if not self.identity.send_signal(action):
            raise IncompleteCase('fault target identity changed; no signal delivered')


def _uint(value, label):
    if type(value) is not int or value < 0:
        raise OracleFailure(f"invalid {label}")
    return value


def reject_faults(samples: list[dict]) -> None:
    """Negative consistency checks on observer samples; never authorize a head.

    The future production observer must verify signed, committed cuts first.
    Applications are *effect events*, not repeated observation of one row;
    grants are issued intervals, not repeated reads of the same grant.
    """
    if not samples:
        raise IncompleteCase("missing production samples")
    previous_clock = -1
    previous_owners = {}
    applications = set()
    application_effects = set()
    grants = {}
    seen_grants = {}
    for sample in samples:
        clock = _uint(sample["clock"], "clock")
        if clock < previous_clock:
            raise OracleFailure("clock regression")
        previous_clock = clock
        active = set()
        for owner in sample["owners"]:
            block = _uint(owner["block"], "block")
            term, fold = (_uint(owner[k], k) for k in ("term", "fold"))
            if block in active:
                raise OracleFailure("dual holder")
            active.add(block)
            previous = previous_owners.get(block)
            if previous:
                if term < previous[0]:
                    raise OracleFailure("term regression")
                if fold < previous[1]:
                    raise OracleFailure("fold regression")
                if owner["holder"] != previous[2] and term <= previous[0]:
                    raise OracleFailure("holder changed without term advance")
            previous_owners[block] = term, fold, owner["holder"]
        sample_applications = set()
        for receipt in sample["applications"]:
            # Snapshots repeat rows; effect events must have stable identities.
            # A distinct event for the same effect remains a duplicate effect.
            event = json.dumps(receipt, sort_keys=True)
            effect = json.dumps(receipt.get('effect', receipt), sort_keys=True) if isinstance(receipt, dict) else event
            if event in sample_applications:
                raise OracleFailure("duplicate application")
            sample_applications.add(event)
            if event in applications:
                continue
            if any(e == effect for _, e in application_effects):
                raise OracleFailure('duplicate application')
            applications.add(event)
            application_effects.add((event, effect))
        sample_grants = set()
        for grant in sample["grants"]:
            start, stop, epoch = (_uint(grant[k], k) for k in ("start", "stop", "epoch"))
            if start >= stop:
                raise OracleFailure("empty/reversed grant")
            key = grant["corpus"], epoch
            event = grant.get('grant_id', (grant['corpus'], epoch, start, stop))
            event = json.dumps(event, sort_keys=True)
            if event in sample_grants:
                raise OracleFailure('grant overlap: duplicate issuance in one snapshot')
            sample_grants.add(event)
            body = json.dumps(grant, sort_keys=True)
            if event in seen_grants:
                if seen_grants[event] != body:
                    raise OracleFailure('conflicting grant snapshot')
                continue
            seen_grants[event] = body
            intervals = grants.setdefault(key, [])
            if any(start < b and a < stop for a, b in intervals):
                raise OracleFailure("grant overlap")
            intervals.append((start, stop))


def check_recovered_bytes(root: Path, committed: dict, recovered: dict) -> None:
    """Hash/read bounded regular files with m1's openat/O_NOFOLLOW reader."""
    before = m1.evidence_bytes(root, committed)
    after = m1.evidence_bytes(root, recovered)
    import os
    if os.path.samefile(root / committed['path'], root / recovered['path']):
        raise OracleFailure('recovery references must name distinct files')
    if before != after:
        raise OracleFailure("recovered bytes differ from committed bytes")


def check_heartbeat_floor(*, duration_s: int, expected: int, received: int,
                          minimum_window_ratio: float) -> None:
    if type(duration_s) is not int or duration_s != 7200:
        raise IncompleteCase("AT18 requires the scheduled 7200s production window")
    expected, received = _uint(expected, "expected heartbeats"), _uint(received, "received heartbeats")
    if expected == 0 or received > expected:
        raise OracleFailure("invalid heartbeat population")
    if received * 1000 < expected * 995:
        raise OracleFailure("overall heartbeat floor below 99.5%")
    if (type(minimum_window_ratio) not in (int, float) or
            not math.isfinite(minimum_window_ratio) or not 0 <= minimum_window_ratio <= 1):
        raise OracleFailure("invalid heartbeat window ratio")
    if minimum_window_ratio < 0.995:
        raise OracleFailure("heartbeat window floor below 99.5%")


def _fresh_output(path: Path) -> None:
    if any(p.is_symlink() for p in (path, *path.parents)):
        raise ValueError("output may not contain symlinks")
    path.mkdir(parents=True, exist_ok=False)


def run(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--at", required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--plan-only", action="store_true")
    mode.add_argument("--execute", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--m1-evidence", type=Path)
    args = parser.parse_args(argv)
    try:
        cases = select_cases(args.at)
        _fresh_output(args.out)
    except (OSError, ValueError) as exc:
        print(f"CONFIG ERROR: {exc}", file=sys.stderr)
        return EXIT_CONFIG
    blockers = execution_blockers(ROOT, m1_evidence=args.m1_evidence)
    source = Path(__file__).read_bytes()
    result = dict(audit="T02", lane="stage1", verdict="INCOMPLETE", acceptance_pass=False,
        mode="execute" if args.execute else "plan-only", processes_started=[], faults_fired=[],
        production_executor_bound=False, blockers=blockers, cases=[{
            **asdict(c), "selector": c.selector} for c in cases], registry=registry_mapping(),
        provenance=m1.provenance_hashes(ROOT),
        runner_sha256=hashlib.sha256(source).hexdigest(),
        not_done="gate M1 and live session/fault/committed-byte mounts; final-main CPU cases; Linux/physical legs")
    (args.out / "result.json").write_text(json.dumps(result, sort_keys=True, indent=2) + "\n")
    print(f"INCOMPLETE: {len(cases)} case plans; {len(blockers)} blockers; "
          "zero production processes/faults; T02 OPEN")
    return EXIT_INCOMPLETE


if __name__ == "__main__":
    raise SystemExit(run())
