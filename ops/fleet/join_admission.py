#!/usr/bin/env python3
"""Coordinator-side late-join admission (mesh/runtime/join_admission.py).

Runs beside the start-line coordinator's supervision loop
(ops/fleet/start_line.py): while supervising, ``tick_async`` drives one
pass at a time on a daemon worker so joiner SSH work can NEVER delay owner
lease renewal (Review #2); qualification mode (``supervise=False``) runs
``tick`` synchronously. Transport-agnostic: the SSH readers/writers are
injected, so the whole protocol is unit-tested against fake hosts and
NEVER touches a machine from tests.

Per pass:
  1. Load ``<launch>/joiners/*.json`` host rows (written by
     ops/fleet/join_node.py); malformed, owner-naming or DUPLICATE-position
     rows are reported in status and skipped, never fatal.
  2. Deliver, once per host per coordinator incarnation (retried while any
     delivery fails), the decided launch documents (plan, release, commit,
     run, owner_assignment / adopter_receipts when present) and the host's
     OWN row as ``join_host.json`` (the sealed env the joiner validates
     itself against; its digest is bound into the receipt).
  3. Deliver the CURRENT owner lease to every joiner host on every pass
     (the joiners' lease path; owners' delivery stays on the main loop).
  4. Read the joiners' presence rows; for every node whose EVERY rank presents
     a valid join receipt (phase 'join', schema join_receipt:1, plan digest,
     host-row digest, runtime attestation, incarnation, fleet step within
     MESH_JOIN_STEP_TOLERANCE of the coordinator's fleet-step view -- the max
     owner heartbeat ``completed_step``; NO view = refused), seal them into
     ``joiner_receipts.json`` (sequence + 1) and deliver it to members and
     services (best effort) and to every joiner host (retried per host until
     its delivered sequence catches up; Review #6).
  5. Publish ``fleet_step``, the admitted joiners and every refusal reason
     in status (``joiners`` block) and print one ``join_admission=`` line per
     change.

The lease never depends on a joiner (``owner_lease`` rosters plan owners
only); an admitted joiner leaving is a non-event here: its heartbeats stop,
its entry stays sealed (history), nothing waits on it.

Admission state (2026-09-07, mesh/runtime/join_gating.py): every joiner
heartbeat carries ``admission`` (``hydrating`` / ``quarantine`` /
``admitted`` / ``refused``); status publishes it per node under
``joiners.admission`` and a change prints ``join_admission=state``. Sealing
the receipt is the start-line admission; a sealed joiner still trains in
quarantine until its own coverage gate admits it.

Pack gate (R5, mesh/runtime/pack_producer.py): ``pack_gate()`` (injected by
the coordinator when the plan declares a pack producer service) returns a
refusal reason while the published join pack is stale or unavailable. It is
evaluated and published (``pack.blocking``, an alarm) on every pass, but it
refuses ONLY rows whose joiner uses a pack (``MESH_JOIN_PACK_URL`` set or
``MESH_JOIN_PACK_V2=1``, D4 b129): a pack-free row hydrates from the relays and
is judged on its own coverage gate. Sealed joiners and the established fleet
are never touched. None (no producer declared) = no gate.

Fresh join step (D4): every pass re-issues each registered row with its step
keys lifted to the fleet-step view when the delivered step is more than
``refresh_steps`` (tolerance / 4) behind (``issued_row``; history persisted
under ``joiners/issued/``). A receipt is validated against the ISSUED row its
``host_sha256`` names (the row the box launched from), and its ``fleet_step``
is the step the box observes from the newest delivered row -- two fresh views.

Registration lifecycle (D4): a row never sealed, past ``expires_at`` (or
allocated_at + MESH_JOIN_ROW_TTL_S) and with no presence for
MESH_JOIN_REAP_SILENCE_S (600) is retired to ``joiners/retired/`` (reason
``expired``): no more SSH retries, its position stays tombstoned for its node
id. A sealed joiner with no presence for MESH_JOIN_DEPART_AFTER_S (3600) is
sealed ``departed`` and its row retired (reason ``departed``). A row whose
position another node id ever claimed (live, retired or sealed) is refused.

Quarantine verdicts: once every rank of a sealed joiner reports
``admission=admitted`` with the sealed incarnations, the verdict is sealed
into joiner_receipts.json (``admission.state``, sequence + 1); ``refused``
likewise. The ownership side reads it (D3: only ``admitted`` joiners adopt).

Env: MESH_JOIN_STEP_TOLERANCE (512), MESH_JOIN_ROW_TTL_S (43200) -- see
mesh/runtime/join_admission.py; MESH_JOIN_REAP_SILENCE_S (600),
MESH_JOIN_DEPART_AFTER_S (3600).
"""
from __future__ import annotations

import fcntl
import json
import os
from pathlib import Path
import threading
import time

from mesh.runtime.join_admission import (
    FLEET_STEP_NAME,
    FLEET_STEP_SCHEMA,
    ISSUED_DIR,
    JOIN_HOST_NAME,
    JOIN_PHASE,
    JOIN_RECEIPT_SCHEMA,
    JOINER_RECEIPTS_NAME,
    JOINERS_DIR,
    RETIRED_DIR,
    admitted_joiners,
    fleet_step_view,
    issued_row,
    join_step_of,
    joiner_admission_state,
    joiner_receipts_document,
    load_join_hosts,
    load_retired_join_hosts,
    replaced_member,
    reused_member_dirs,
    row_expires_at,
    step_tolerance,
    uses_join_pack,
    validate_join_host,
    validate_join_receipt,
    validate_joiner_receipts,
)
from mesh.runtime.start_line import atomic_json, digest, validate_plan

ISSUED_SCHEMA = "join_issued:1"
ISSUED_HISTORY = 256


def _env_float(name, default):
    raw = str(os.environ.get(name, "") or "").strip()
    return float(raw) if raw else float(default)

STATIC_DELIVERIES = ("plan.json", "release.json", "commit.json", "run.json")
# The coordinator's assignment documents (owner_failover._issue_lease keeps them
# in the launch dir beside the lease): delivered to every joiner host on its
# first pass and RE-delivered whenever their content changes (a new assignment
# revision, a cold adopter's receipts appearing/disappearing) -- they are not
# static launch documents (2026-09-12: they were listed as static and never
# written to the launch dir, so a joined trainer's LaunchGate waited for the
# assignment forever).
ASSIGNMENT_DELIVERIES = ("owner_assignment.json", "adopter_receipts.json")


class JoinAdmitter:
    """See the module docstring. ``read_hosts(hosts) -> (rows_by_node, errors)``
    reads presence rows from joiner hosts; ``put_hosts(name, value, hosts) ->
    errors`` writes one document to them; ``put_all(name, value) -> errors``
    writes to members + services (the coordinator's ``put``)."""

    def __init__(self, plan, output, *, read_hosts, put_hosts, put_all, now=time.time, log=print,
                 tolerance=None, pack_gate=None, reap_silence_s=None, depart_after_s=None, refresh_steps=None):
        from mesh.runtime.join_legacy import require_legacy
        require_legacy()
        self.plan = validate_plan(plan)
        self.output = Path(output)
        self.read_hosts = read_hosts
        self.put_hosts = put_hosts
        self.put_all = put_all
        self.now = now
        self.log = log
        self.pack_gate = pack_gate
        self._admission_seen: dict[str, str] = {}
        self.tolerance = step_tolerance() if tolerance is None else int(tolerance)
        # the ANCHOR row is re-issued rarely (the live fresh step rides fleet_step.json every pass): a
        # re-issue can race a box's launch (wrapper read -> preflight read), so it happens only when the
        # delivered step trails the view by > tolerance / 2 and at most once per reissue_min_interval_s
        self.refresh_steps = max(1, self.tolerance // 2) if refresh_steps is None else max(1, int(refresh_steps))
        self.reissue_min_interval_s = _env_float("MESH_JOIN_REISSUE_MIN_INTERVAL_S", 1800.0)
        self.reap_silence_s = _env_float("MESH_JOIN_REAP_SILENCE_S", 600.0) if reap_silence_s is None else float(reap_silence_s)
        self.depart_after_s = _env_float("MESH_JOIN_DEPART_AFTER_S", 3600.0) if depart_after_s is None else float(depart_after_s)
        self.started_at = float(now())
        self._last_seen: dict[str, float] = {}           # node -> last pass any presence row was read from it
        self._base_rows: dict[str, dict] = {}            # node -> validated join_node registration (the floor row)
        self._joiner_rows: dict[str, list] = {}          # node -> presence rows of the last pass (RC11 view)
        self._last_presence: dict[str, float] = {}       # node -> last pass that read real presence rows
        self._fleet_step_errors = ""
        self._delivered: set[str] = set()                 # hosts holding the static documents
        self._host_rows_delivered: dict[str, str] = {}    # host -> digest of the join_host.json row it holds
        self._receipts_delivered: dict[str, int] = {}     # host -> joiner_receipts sequence it holds
        self._amendments_delivered: dict[str, str] = {}   # host -> amendments document digest it holds
        self._assignment_delivered: dict[tuple[str, str], str] = {}   # (host, name) -> digest of the assignment doc it holds
        self._ledger_error_logged = ""
        # Every parsable joiner row with a transport (validated OR refused):
        # the amendment ledger is delivered to ALL of them, so a host whose
        # hash was just REVOKED still receives the revocation and refuses it
        # at its next boot (a rollback must reach the host it rolls back).
        self._transport_rows: dict[str, dict] = {}
        self.reused: dict[int, int] = {}                  # {replaced plan member: joiner} from VALIDATED rows
        self.status: dict = {"hosts": {}, "admitted": {}, "refused": {}, "fleet_step": None}
        self.last_status: dict = dict(self.status)
        self._worker: threading.Thread | None = None
        self._worker_lock = threading.Lock()
        path = self.output / JOINER_RECEIPTS_NAME
        self.document = validate_joiner_receipts(self.plan, json.loads(path.read_text())) if path.exists() else None

    # -- hosts ------------------------------------------------------------
    def hosts(self) -> dict[str, dict]:
        """Validated joiner host rows keyed by node id (as str); bad rows and
        rows sharing a composer position are reported under
        status['hosts'][name]['error'] and excluded."""
        out = {}
        report = {}
        by_position: dict[int, list[str]] = {}
        self._transport_rows = {}
        tombstones = self._tombstones()
        for name, row in load_join_hosts(self.output).items():
            if "error" in row:
                report[name] = {"error": row["error"]}
                continue
            if all(isinstance(row.get(k), (str, int)) for k in ("node", "ssh_target", "directory", "ranks")):
                self._transport_rows[str(row["node"])] = row
            try:
                row = validate_join_host(self.plan, row, amendments=self.ledger())
                # Live ownership (a PENDING adoption counts) is re-checked at
                # every admission tick. A row running a PATCHED hash refuses
                # when ownership is unknown (never "no owners"); a plain plan-
                # hash row keeps the plan's own owner check and only warns.
                patched = row.get("required_env", {}).get("MESH_START_LINE_SOURCE_SHA256", self.plan["source_sha256"]) != self.plan["source_sha256"]
                # A VACATED plan owner (its block handed off; WP E rolling amendment) re-enters as a
                # learner ONLY against a KNOWN live assignment that maps no slot to it: unknown
                # ownership refuses the row (never "no owners"), exactly like a patched row.
                vacated = row.get("vacated_owner") is True
                try:
                    owners = self.live_owners()
                except ValueError:
                    if patched or vacated:
                        raise
                    owners = None
                if owners is not None and int(row["node"]) in owners and not self._sealed_holder(row):
                    raise ValueError(f"node {row['node']} currently holds (or is pending to hold) a checkpoint slot in "
                                     "the live assignment: owners resume or fail over, they never join")
                # Same box, new node id -- declared (replaces_node) OR inferred (the ssh
                # target of a plan member under another id; the same map the member
                # sweep uses): a replacement is a new mechanism and never proceeds
                # blind -- live ownership must be KNOWN, and the replaced member must
                # not hold or be pending to hold a checkpoint slot (a plan learner, or
                # a dead owner whose block is already fenced/retired; never a live
                # holder: the box would be running two identities of one launch).
                replaced = replaced_member(self.plan, row)      # contradictory declaration -> ValueError
                if replaced is not None:
                    if owners is None:
                        raise ValueError(f"node {row['node']} replaces member {replaced} but live ownership is unknown: "
                                         "refused until the coordinator's assignment view is fresh")
                    if int(replaced) in owners:
                        raise ValueError(f"replaced member {replaced} still holds (or is pending to hold) a checkpoint "
                                         "slot in the live assignment: fence/retire it first")
            except ValueError as exc:
                report[name] = {"error": str(exc)}
                continue
            key = str(row["node"])
            if key in out:
                report[name] = {"error": f"duplicate join host row for node {key}"}
                continue
            owner = tombstones.get(int(row["position"]))
            if owner is not None and owner != int(row["node"]):
                report[name] = {"error": f"composer position {row['position']} belongs to node {owner} for the life "
                                         "of this launch (retired or sealed); allocate a fresh identity with "
                                         "ops/fleet/join_node.py --box-of"}
                continue
            out[key] = row
            by_position.setdefault(int(row["position"]), []).append(name)
            report[name] = {"node": row["node"], "ssh_target": row["ssh_target"], "ranks": row["ranks"],
                            "position": row["position"]}
        for position, names in by_position.items():
            if len(names) > 1:
                for name in names:                        # both refused: neither may claim the block
                    node = str(report[name]["node"])
                    out.pop(node, None)
                    report[name] = {"error": f"composer position {position} claimed by {sorted(names)}; "
                                             "re-allocate with ops/fleet/join_node.py"}
        self.status["hosts"] = report
        # ONE validated reuse map for admission AND the coordinator's member sweep
        # (ops/fleet/start_line._coordinate reads it): only rows this pass accepted
        # free a departed member's directory for a joiner's identity.
        self.reused = reused_member_dirs(self.plan, {f"n{k}": h for k, h in out.items()})
        self.status["reused_member_dirs"] = {str(k): v for k, v in self.reused.items()}
        return out

    # -- one pass ---------------------------------------------------------
    def tick_async(self, owner_rows=None) -> dict:
        """Start one pass on the worker when none is running; return the last
        COMPLETED status immediately (never blocks the caller)."""
        with self._worker_lock:
            if self._worker is not None and self._worker.is_alive():
                return dict(self.last_status)
            rows = list(owner_rows or ())
            self._worker = threading.Thread(target=self._guarded_tick, args=(rows,), name="join-admission", daemon=True)
            self._worker.start()
        return dict(self.last_status)

    def _guarded_tick(self, owner_rows) -> None:
        try:
            self.tick(owner_rows)
        except Exception as error:  # noqa: BLE001 - join admission never stops lease renewal
            self.status["error"] = f"{type(error).__name__}: {error}"
            self.last_status = {k: v for k, v in self.status.items() if not k.startswith("_")}
            self.log(f"join_admission=error {self.status['error']!r}", flush=True)

    def tick(self, owner_rows=None) -> dict:
        self.status.pop("error", None)
        base_rows = self.hosts()
        now = float(self.now())
        # RC11: the view is the max completed_step over the ACTIVE assignment's holders (plan
        # owners, adopters, admitted joiner holders -- the joiner lane's rows of the last pass),
        # never plan owners only (it degrades to None after enough failovers).
        try:
            holders = self.live_owners()
        except ValueError:
            holders = None
        self.status["fleet_step"] = fleet_step_view(
            self.plan, list(owner_rows or ()) + [r for rows in self._joiner_rows.values() for r in rows], holders=holders)
        # The pack gate is evaluated (and published) on EVERY pass, joiners or
        # not: a stale pack must be visible before anyone tries to join. It only
        # REFUSES rows whose joiner uses a pack (D4).
        pack_block = None
        if self.pack_gate is not None:
            try:
                pack_block = self.pack_gate()
            except Exception as exc:  # noqa: BLE001 - an unreachable producer BLOCKS, never crashes the tick
                pack_block = f"probe_error:{type(exc).__name__}: {str(exc)[:120]}"
            self.status["pack"] = {"blocking": pack_block is not None, "reason": pack_block or ""}
        self._base_rows = dict(base_rows)
        # Fresh join step (D4): the row every host receives is the ISSUED row (step keys lifted
        # to the fleet-step view); the floor registration stays under joiners/.
        hosts = {k: self._issue(k, b, self.status["fleet_step"]) for k, b in base_rows.items()}
        self.status["issued_steps"] = {k: join_step_of(h) for k, h in hosts.items()}
        if not hosts:
            self._deliver_amendments(dict(self._transport_rows))
            self.last_status = {k: v for k, v in self.status.items() if not k.startswith("_")}
            return dict(self.last_status)
        self._deliver_static(hosts)
        self._deliver_assignment(hosts)
        self._deliver_amendments(dict(self._transport_rows) or hosts)
        self._deliver_lease(hosts)
        self._deliver_fleet_step(hosts, self.status["fleet_step"], now)
        rows_by_node, errors = self.read_hosts(hosts)
        self._joiner_rows = {str(k): list(v or ()) for k, v in (rows_by_node or {}).items()}
        self.status["read_errors"] = dict(errors or {})
        already = admitted_joiners(self.document)
        admissions = []
        verdicts = {}
        refused = {}
        admission_states = {}
        for key, host in hosts.items():
            node = int(key)
            all_rows = list(rows_by_node.get(key) or rows_by_node.get(node) or ())
            # Review r3: silence counts only from a SUCCESSFUL read that returned nothing -- an SSH failure
            # is unknown, never evidence that the joiner left
            if all_rows or key in (errors or {}) or node in (errors or {}):
                self._last_seen[key] = now          # departure clock: unknown (read error) is never silence
            if all_rows:
                self._last_presence[key] = now      # reaper clock: only real presence keeps a row alive
            states = sorted({str(r.get("admission")) for r in all_rows if r.get("admission")})
            if states:
                admission_states[key] = states[0] if len(states) == 1 else "mixed:" + ",".join(states)
            rows = [r for r in all_rows if r.get("schema") == JOIN_RECEIPT_SCHEMA and r.get("phase") in (JOIN_PHASE, "joined")]
            entry = already.get(node)
            if entry is not None and rows and all(entry["incarnations"].get(str(r.get("rank"))) == r.get("incarnation")
                                                  for r in rows):
                verdict = self._verdict(entry, rows, host)
                if verdict is not None:
                    verdicts[node] = verdict
                continue  # sealed already (the joiner is waiting on delivery / running)
            rows = [r for r in rows if r.get("phase") == JOIN_PHASE]
            if not rows:
                continue
            if pack_block is not None and uses_join_pack(host):
                refused[key] = "pack_unavailable:" + str(pack_block)
                continue
            by_rank = {}
            try:
                digests = {str(r.get("host_sha256", "")) for r in rows}
                if len(digests) != 1:
                    raise ValueError("the node's ranks launched from different host rows")
                starts = {r.get("start_step", r.get("fleet_step")) for r in rows}
                if len(starts) != 1 or not isinstance(next(iter(starts)), int):
                    raise ValueError("the node's ranks disagree on their start step")
                launched = self._issued_candidate(key, digests.pop(), next(iter(starts)))
                if launched is None:
                    raise ValueError("join receipt was not validated against a host row this coordinator issued "
                                     "(host digest mismatch)")
                for row in rows:
                    receipt = validate_join_receipt(self.plan, row, host=launched, amendments=self.ledger(),
                                                    fleet_step=self.status["fleet_step"], tolerance=self.tolerance)
                    if receipt["rank"] in by_rank:
                        raise ValueError(f"two live receipts for rank {receipt['rank']}")
                    by_rank[receipt["rank"]] = receipt
                if set(by_rank) != set(range(host["ranks"])):
                    raise ValueError(f"{len(by_rank)}/{host['ranks']} ranks present")
            except ValueError as exc:
                refused[key] = str(exc)
                continue
            admissions.append((launched, [by_rank[r] for r in sorted(by_rank)]))
        self.status["refused"] = refused
        for key, reason in refused.items():
            if self.status.get("_last_refused", {}).get(key) != reason:
                self.log(f"join_admission=refused node={key} reason={reason!r}", flush=True)
        self.status["_last_refused"] = dict(refused)
        departed = self._departed(hosts, already, now, holders)
        for node in departed:
            verdicts[int(node)] = ("departed", None)
        verdicts = {n: v for n, v in verdicts.items() if n not in {int(h["node"]) for h, _ in admissions}}
        if admissions or verdicts:
            sequence = 1 if self.document is None else int(self.document["sequence"]) + 1
            document = joiner_receipts_document(self.plan, self.document, admissions, sequence=sequence,
                                                amendments=self.ledger(), verdicts=verdicts, now=now)
            atomic_json(self.output / JOINER_RECEIPTS_NAME, document)
            self.document = document
            errors = self.put_all(JOINER_RECEIPTS_NAME, document)     # members + services: best effort
            self.status["delivery_errors"] = dict(errors or {})
            for host, rows in admissions:
                self.log("join_admission=admitted " + json.dumps({
                    "node": host["node"], "ranks": host["ranks"], "fleet_step": max(r["fleet_step"] for r in rows),
                    "start_step": rows[0].get("start_step", rows[0]["fleet_step"]),
                    "sequence": sequence, "role": host.get("role", "learner"),
                    "composer_start": host["composer_start"]}, sort_keys=True), flush=True)
            for node, (state, step) in sorted(verdicts.items()):
                self.log("join_admission=verdict " + json.dumps({"node": node, "admission": state, "step": step,
                                                                 "sequence": sequence}, sort_keys=True), flush=True)
        for node in departed:
            self._retire_row(str(node), "departed")
            hosts.pop(str(node), None)
        self._deliver_receipts(hosts)
        reaped = self._reap(hosts, now)
        for key in reaped:
            hosts.pop(key, None)
        for key, state in admission_states.items():
            if self._admission_seen.get(key) != state:
                self._admission_seen[key] = state
                self.log(f"join_admission=state node={key} admission={state}", flush=True)
        self.status["admission"] = dict(admission_states)
        self.status["admitted"] = {str(n): {"fleet_step": e["fleet_step"], "ranks": e["ranks"], "role": e["role"],
                                            "sequence": e["admitted_sequence"],
                                            "admission": admission_states.get(str(n), ""),
                                            "verdict": joiner_admission_state(e)}
                                   for n, e in admitted_joiners(self.document).items()}
        self.status["receipts_delivered"] = dict(self._receipts_delivered)
        self.last_status = {k: v for k, v in self.status.items() if not k.startswith("_")}
        return dict(self.last_status)

    # -- identity lifecycle (D4) ------------------------------------------
    def _tombstones(self) -> dict[int, int]:
        """{position: node} of retired rows and sealed entries (never recycled to another id)."""
        owners: dict[int, int] = {}
        for row in load_retired_join_hosts(self.output):
            if type(row.get("position")) is int:
                owners.setdefault(int(row["position"]), int(row["node"]))
        for node, entry in admitted_joiners(self.document).items():
            if type(entry.get("position")) is int:
                owners[int(entry["position"])] = int(node)
        return owners

    def _issued_path(self, key) -> Path:
        return self.output / JOINERS_DIR / ISSUED_DIR / f"n{key}.json"

    def _issued_state(self, key, base) -> dict:
        path = self._issued_path(key)
        want = digest(base)
        try:
            state = json.loads(path.read_text()) if path.exists() else None
        except (OSError, ValueError):
            state = None
        if not isinstance(state, dict) or state.get("schema") != ISSUED_SCHEMA or state.get("base_sha256") != want:
            floor = join_step_of(base)
            state = {"schema": ISSUED_SCHEMA, "node": int(key), "base_sha256": want,
                     "steps": [] if floor is None else [int(floor)]}
        return state

    def _issue(self, key, base, view) -> dict:
        """The row delivered to the host: the newest issued step, lifted to ``view``
        when it trails by more than ``refresh_steps``. Deterministic in (base, step)."""
        floor = join_step_of(base)
        if floor is None:
            return base
        state = self._issued_state(key, base)
        steps = [int(s) for s in state.get("steps") or [floor]]
        current = max(steps)
        recent = float(self.now()) - float(state.get("issued_at", 0.0) or 0.0) < self.reissue_min_interval_s
        if view is not None and int(view) - current > self.refresh_steps and not recent:
            current = max(current, int(view))
            steps = (steps + [current])[-ISSUED_HISTORY:]
            if floor not in steps:
                steps = [floor] + steps[1:]
            state = dict(state, steps=steps, issued_at=float(self.now()))
            self._issued_path(key).parent.mkdir(parents=True, exist_ok=True)
            atomic_json(self._issued_path(key), state)
            self.log("join_admission=issued " + json.dumps({"node": int(key), "step": current, "floor": floor,
                                                             "fleet_step": int(view)}, sort_keys=True), flush=True)
        elif not self._issued_path(key).exists():
            self._issued_path(key).parent.mkdir(parents=True, exist_ok=True)
            atomic_json(self._issued_path(key), state)
        return issued_row(base, current)

    def _sealed_holder(self, row) -> bool:
        """D3' join-world ownership: an ADMITTED joiner (a sealed ``admitted`` verdict on a
        sealed spare id, never a plan member) that now holds or is pending to hold a slot IS an
        owner of this launch, and THIS registration row is the one it was sealed under: its row
        stays the presence / delivery lane (lease, assignment, receipts), never refused as a
        "join by an owner" -- refusing it cut the adopter off its own lease and presence (soak
        join3: required owner n5 degraded 120 s after it adopted). Any other live holder's row
        is still refused."""
        from mesh.runtime.start_line import joiner_ownership_enabled

        key = str(row.get("node"))
        if not joiner_ownership_enabled(self.plan) or key in self.plan["members"]:
            return False
        entry = admitted_joiners(self.document).get(int(key)) if self.document is not None else None
        if entry is None or joiner_admission_state(entry) != "admitted":
            return False
        return self._issued_candidate(key, str(entry.get("host_sha256", "")), entry.get("start_step"),
                                      base=row) is not None

    def _issued_candidate(self, key, host_sha256, start_step=None, *, base=None) -> dict | None:
        """The issued row the box launched from: deterministic in (registration, step),
        so it is RECONSTRUCTED from the receipt's start step (any step between the
        rendered floor and the newest step this coordinator issued) and must hash to
        ``host_sha256``. No issuance history is needed, whatever the refresh cadence.
        ``base``: the registration row to judge (default: this pass's accepted row)."""
        base = self._base_rows.get(key) if base is None else base
        if base is None:
            return None
        floor = join_step_of(base)
        if floor is None:
            return base if digest(base) == host_sha256 else None
        newest = max(int(x) for x in (self._issued_state(key, base).get("steps") or [floor]))
        steps = [int(start_step)] if start_step is not None else [newest, floor]
        for step in steps:
            if not floor <= step <= newest:
                continue
            row = issued_row(base, step)
            if digest(row) == host_sha256:
                return row
        return None

    def _verdict(self, entry, rows, host):
        """(state, step) to seal for a sealed joiner whose EVERY rank reports one
        quarantine verdict with the sealed incarnations; None = nothing new."""
        if len(rows) != int(entry["ranks"]) or {int(r.get("rank", -1)) for r in rows} != set(range(int(entry["ranks"]))):
            return None
        states = {str(r.get("admission") or "") for r in rows}
        if len(states) != 1:
            return None
        state = states.pop()
        if state not in ("admitted", "refused") or joiner_admission_state(entry) in (state, "departed"):
            return None
        steps = [int(r["completed_step"]) for r in rows if isinstance(r.get("completed_step"), int)]
        return state, (max(steps) if steps else None)

    def _departed(self, hosts, already, now, holders=None) -> list[int]:
        """Sealed joiners whose host row is live but whose host answered with NO
        presence for ``depart_after_s`` (measured from this admitter's start at the
        earliest; unreachable reads do not count). Never while ownership is unknown
        or for a node that holds / is pending to hold a slot: a holder leaves only
        through the assignment machine (retirement or positive death evidence)."""
        out = []
        if holders is None:
            return out
        for key in hosts:
            if int(key) in holders:
                continue
            entry = already.get(int(key))
            if entry is None or joiner_admission_state(entry) == "departed":
                continue
            if self._issued_candidate(key, str(entry.get("host_sha256", "")), entry.get("start_step")) is None:
                continue          # sealed under an EARLIER registration: the live row is a re-join (reaper's case)
            seen = max(self._last_seen.get(key, self.started_at), self.started_at)
            if now - seen >= self.depart_after_s:
                out.append(int(key))
        return out

    def _reap(self, hosts, now) -> list[str]:
        """Retire expired, never-sealed, silent registrations (D4)."""
        reaped = []
        sealed = admitted_joiners(self.document)
        for key in list(hosts):
            entry = sealed.get(int(key))
            if entry is not None and self._issued_candidate(key, str(entry.get("host_sha256", "")),
                                                            entry.get("start_step")) is not None:
                continue          # sealed under THIS registration: departure, not expiry, applies
            base = self._base_rows.get(key) or hosts[key]
            # Review r5: an expired row gets the silence grace from its expiry (or from its last real
            # presence, whichever is later); an unreachable box earns no extension -- it is reaped
            quiet_since = max(row_expires_at(base), self._last_presence.get(key, float("-inf")))
            if now - quiet_since < self.reap_silence_s:
                continue
            if self._retire_row(key, "expired"):
                reaped.append(key)
        return reaped

    def _retire_row(self, key, reason) -> bool:
        """Move ``joiners/n<key>.json`` to ``joiners/retired/`` under the joiners
        lock (the same lock join_node takes), only when it is still the row this
        pass judged (a concurrent re-registration wins)."""
        directory = self.output / JOINERS_DIR
        path = directory / f"n{key}.json"
        judged = self._base_rows.get(key)
        directory.mkdir(parents=True, exist_ok=True)
        with open(directory / ".lock", "a+") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            try:
                current = json.loads(path.read_text())
            except (OSError, ValueError):
                return False
            if judged is not None and current != judged:
                return False
            retired = directory / RETIRED_DIR
            retired.mkdir(parents=True, exist_ok=True)
            target = retired / f"n{key}.{int(self.now())}.{reason}.json"
            path.rename(target)
        for store in (self._host_rows_delivered, self._receipts_delivered, self._amendments_delivered):
            store.pop(key, None)
        self._delivered.discard(key)
        self._last_seen.pop(key, None)
        self._last_presence.pop(key, None)
        self.log("join_admission=retired " + json.dumps({"node": int(key), "reason": reason,
                                                         "tombstone": str(target.name)}, sort_keys=True), flush=True)
        self.status.setdefault("retired", {})[str(key)] = reason
        return True

    # -- source amendments (hot patches) --------------------------------------
    def ledger(self):
        """The launch's verified amendment ledger, re-read every use (the
        operator appends to it while the coordinator runs). A defective or
        unverifiable ledger authorizes NOTHING and is reported in status."""
        from mesh.runtime.source_amendment import AmendmentError, Ledger
        try:
            ledger = Ledger.load(self.output, self.plan)
        except (AmendmentError, ValueError, OSError) as exc:
            message = type(exc).__name__ + ": " + str(exc)[:200]
            self.status["amendments"] = {"error": message}
            if self._ledger_error_logged != message:
                self._ledger_error_logged = message
                self.log("join_admission=amendments_unverifiable " + json.dumps({"error": message}), flush=True)
            return None
        self._ledger_error_logged = ""
        self.status["amendments"] = {"sequence": ledger.next_sequence - 1,
                                     "active": [e["sequence"] for e in ledger.active_amendments()],
                                     "revoked": sorted(ledger.revoked_sequences())}
        return ledger

    def live_owners(self) -> set:
        """Raises ValueError (refusing admission) when ownership is unknown."""
        from mesh.runtime.source_amendment import AmendmentError, live_owner_nodes
        try:
            owners = live_owner_nodes(self.output)
        except AmendmentError as exc:
            self.status["live_owners"] = {"error": str(exc)[:200]}
            raise ValueError(str(exc))
        self.status["live_owners"] = {"nodes": sorted(owners)}
        return owners

    def _deliver_amendments(self, hosts):
        """Every joiner host AND every member/service holds the CURRENT ledger
        snapshot (re-delivered when the ledger changes: a new amendment or a
        revocation). Services need it too: the model-save service verifies
        terminal records written by patched nodes against it."""
        from mesh.runtime.source_amendment import DOCUMENT_NAME
        ledger = self.ledger()
        if ledger is None or not ledger.entries:
            return
        document = ledger.document()
        fingerprint = ledger.digest()
        if getattr(self, "_amendments_all_delivered", None) != fingerprint:
            errors = self.put_all(DOCUMENT_NAME, document) or {}
            if not errors:
                self._amendments_all_delivered = fingerprint
            else:
                self.status["amendment_delivery_errors"] = dict(errors)
        behind = {k: h for k, h in hosts.items() if self._amendments_delivered.get(k) != fingerprint}
        if not behind:
            return
        errors = self.put_hosts(DOCUMENT_NAME, document, behind) or {}
        failed = self._failed_hosts(errors, behind)
        for key in behind:
            if key not in failed:
                self._amendments_delivered[key] = fingerprint
        if errors:
            self.status["amendment_delivery_errors"] = dict(self.status.get("amendment_delivery_errors", {}), **errors)

    # -- deliveries ---------------------------------------------------------
    def _failed_hosts(self, errors, hosts) -> set[str]:
        errors = errors or {}
        return {key for key in hosts if any(str(e) == key or str(e).startswith(key + ":") for e in errors)}

    def _deliver_static(self, hosts):
        """The decided launch documents once per host; the host's OWN row as
        join_host.json once per ROW DIGEST (a re-run of join_node.py for the
        same node -- a re-join after a crash at a new fleet step -- produces a
        new row that must reach the box before its next boot)."""
        from mesh.runtime.start_line import digest as _digest
        fresh = {k: h for k, h in hosts.items() if k not in self._delivered}
        rows_due = {k: h for k, h in hosts.items() if self._host_rows_delivered.get(k) != _digest(h)}
        if not fresh and not rows_due:
            return
        failed: set[str] = set()
        problems = {}
        for name in STATIC_DELIVERIES:
            if not fresh:
                break
            path = self.output / name
            if name == "plan.json":
                value = self.plan
            elif path.exists():
                value = json.loads(path.read_text())
            else:
                continue
            errors = self.put_hosts(name, value, fresh) or {}
            problems.update(errors)
            failed |= self._failed_hosts(errors, fresh)
        for key in fresh:
            if key not in failed:
                self._delivered.add(key)
        for key, host in rows_due.items():
            errors = self.put_hosts(JOIN_HOST_NAME, host, {key: host}) or {}
            problems.update(errors)
            if not self._failed_hosts(errors, {key: host}):
                self._host_rows_delivered[key] = _digest(host)
        if problems:
            self.status["delivery_errors"] = dict(problems)
            self.log(f"join_admission=delivery_errors {json.dumps(problems, sort_keys=True)}", flush=True)

    def _deliver_assignment(self, hosts):
        """``owner_assignment.json`` / ``adopter_receipts.json`` from the launch dir to
        every host whose copy differs from the file's current content (first pass:
        every host; later: only when a new revision / extension was written). An
        extension file that disappeared (no cold adopter required any more) is not
        retracted -- the lease the host receives every pass names the receipts it
        expects, and the trainer's gate verifies consistency."""
        from mesh.runtime.start_line import digest as _digest
        problems = {}
        for name in ASSIGNMENT_DELIVERIES:
            path = self.output / name
            if not path.exists():
                continue
            try:
                value = json.loads(path.read_text())
            except (OSError, ValueError) as exc:
                problems[name] = f"unreadable:{type(exc).__name__}"
                continue
            want = _digest(value)
            due = {k: h for k, h in hosts.items() if self._assignment_delivered.get((k, name)) != want}
            if not due:
                continue
            errors = self.put_hosts(name, value, due) or {}
            problems.update(errors)
            failed = self._failed_hosts(errors, due)
            for key in due:
                if key not in failed:
                    self._assignment_delivered[(key, name)] = want
        if problems:
            self.status["assignment_delivery_errors"] = dict(problems)
            self.log(f"join_admission=assignment_delivery_errors {json.dumps(problems, sort_keys=True)}", flush=True)
        else:
            self.status.pop("assignment_delivery_errors", None)

    def _deliver_fleet_step(self, hosts, view, now):
        """D4 live channel (design section 9 item 4): ``fleet_step.json`` -- advisory,
        plan-bound, sequence-monotone -- on EVERY pass to every joiner host. Never read
        by LaunchGate; the joiner reports it as the fresh step of its receipt and the
        |fresh - view| tolerance here is what validates it."""
        if view is None or not hosts:
            return
        path = self.output / FLEET_STEP_NAME
        try:
            previous = json.loads(path.read_text()) if path.exists() else {}
        except (OSError, ValueError):
            previous = {}
        document = {"schema": FLEET_STEP_SCHEMA, "plan_sha256": digest(self.plan),
                    "sequence": int(previous.get("sequence", 0) or 0) + 1, "fleet_step": int(view),
                    "issued_at": float(now)}
        atomic_json(path, document)
        errors = self.put_hosts(FLEET_STEP_NAME, document, hosts) or {}
        message = json.dumps(errors, sort_keys=True) if errors else ""
        if errors:
            self.status["fleet_step_delivery_errors"] = dict(errors)
        else:
            self.status.pop("fleet_step_delivery_errors", None)
        if message != self._fleet_step_errors:
            self._fleet_step_errors = message
            if errors:
                self.log(f"join_admission=fleet_step_delivery_errors {message}", flush=True)

    def _deliver_lease(self, hosts):
        path = self.output / "owner_lease.json"
        if not path.exists():
            return
        errors = self.put_hosts("owner_lease.json", json.loads(path.read_text()), hosts) or {}
        if errors:
            self.status["lease_delivery_errors"] = dict(errors)

    def _deliver_receipts(self, hosts):
        if self.document is None:
            return
        sequence = int(self.document["sequence"])
        behind = {k: h for k, h in hosts.items() if self._receipts_delivered.get(k, 0) < sequence}
        if not behind:
            return
        errors = self.put_hosts(JOINER_RECEIPTS_NAME, self.document, behind) or {}
        failed = self._failed_hosts(errors, behind)
        for key in behind:
            if key not in failed:
                self._receipts_delivered[key] = sequence
        if errors:
            self.status["receipt_delivery_errors"] = dict(errors)
