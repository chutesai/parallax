"""Generation-bound launch barrier and required-owner presence leases.

Only the coordinator interprets UTC launch times. Participants use local monotonic
clocks, and may train only while a locally delivered owner lease is fresh. Readiness
is followed by durable arm, commit and run decisions; all required owners must ACK
run before a lease is issued. This bounds partial delivery; it is not an atomic WAN
broadcast and cannot prevent a GPU/process failing immediately after a heartbeat.

Assignment-aware leases (lease schema 3, 2026-09-07 owner-failover build)
-------------------------------------------------------------------------
A schema-2 lease demands the FULL sealed owner cohort forever, so one dead owner
holds every survivor until a human intervenes. A schema-3 lease carries
``assignment_revision``/``assignment_digest``/``required_owners``/``degraded_owners``
and is validated against a locally delivered ``owner_assignment.json`` (the relay
AssignmentStore's ACTIVE + PENDING records, delivered by the coordinator through
the same forced-command put as the lease). The gate recomputes the required set
itself (``owner_cohort``): the plan's owner cohort minus slots durably RETIRED in
the ACTIVE record, minus slots FENCED by a PENDING retirement (``degraded_owners``),
plus adopter nodes that became holders. Receipts of retired/fenced slots are not
required; an adopter's receipts come from the release when it was a launch
participant, else from an ``adopter_receipts.json`` extension delivered alongside.

Fail-closed rules: a schema-3 lease without the assignment document is refused;
a document whose digest disagrees with the lease is refused (a bounded per-process
cache tolerates the delivery order doc-then-lease); a plan/assignment disagreement
(genesis map not equal to the plan owners, holder outside the roster, pending not
chained onto active) is refused. Schema-2 leases validate exactly as before.

Chained retry (2026-09-12): a higher-term retry of a burned adoption chains onto the
burned PENDING, not onto the ACTIVE (relay rule: one PENDING slot, superseded by a
same-block adoption chained onto it). Such a PENDING is accepted only when the
document carries ``pending_chain`` -- the intermediate records, from the PENDING's
parent down to the record chained onto the ACTIVE -- and every record's digest
matches the chain (``owner_cohort(..., pending_chain=...)``). The coordinator
records every PENDING it observes (ops/fleet/owner_failover.py ``pending_chain``
receipts) and ships the chain in the document; a document without it (an older
coordinator) fails closed exactly as before, and an older trainer ignores the
field and refuses the lease exactly as before (no digest field changes).

The gate needs no flag (it accepts both schemas); the coordinator side
(ops/fleet/start_line.py, MESH_START_LINE_LEASE_SCHEMA) decides what is emitted.

Late join (2026-09-07, mesh/runtime/join_admission.py)
-------------------------------------------------------
A node may enter a RELEASED launch at the fleet's current step without a plan
change: ``validate_warmup(..., join={'fleet_step': S})`` binds the two counted
warmup steps to S instead of the plan's ``resume_step`` and REQUIRES the launch
to be decided (a joiner never re-decides a launch); ``validate_environment(...,
member=...)`` lets a joiner outside ``plan['members']`` prove the fleet-level
sealed contract (run id, generation, source sha, module origins) plus the env
its own generated wrapper sealed; ``note_progress(directory, step)`` publishes
the live completed step on every presence heartbeat so the coordinator holds a
fleet-step view (``fleet_step`` in status.json) for join admission. None of
these change a plan member's behaviour: ``join=None`` and ``member=None`` are
the historical paths, and the heartbeat carries ``completed_step`` only after
the trainer starts calling ``note_progress``.

Failover capability attestation (R3, 2026-09-07, mesh/runtime/failover_profile.py)
-----------------------------------------------------------------------------------
``ready_receipt(..., capabilities=...)`` seals the trainer's LIVE capability block
(promotion site constructed + hooks digest + adopter eligibility, install-survival
mode, GDN2 ownership policy + removed-keys digest, join hydration availability,
declared lease schema) into the readiness receipt; it rides every presence
heartbeat unchanged. ``release_document`` REQUIRES, when the plan seals
``required_capabilities`` (ops/fleet/start_line.py create under the profile), that
every member attests what its role demands and that the eligible adopter pool
(learners attesting ``adopter_eligible`` on every rank + cold ``plan['standby']``
hosts) is at least ``plan['min_adopter_pool']``; otherwise it raises
``automatic failover launch refused: <specific reason>`` and the coordinator
aborts the launch. A plan without ``required_capabilities`` (legacy) validates
exactly as before; ``capabilities=None`` emits the historical receipt.
"""
from __future__ import annotations

from mesh.runtime import threads as _mesh_threads

import hashlib
import functools
import importlib.metadata
import json
import math
import os
from pathlib import Path
import secrets
import subprocess
import sys
import threading
import time
from .boot_identity import boot_id
from .quiesce_clock import GLOBAL_QUIESCE_CLOCK

SCHEMA = 2
# Lease schema 3 = assignment-aware (module docstring). Plans, receipts, release
# and phase documents stay at SCHEMA 2.
LEASE_SCHEMA = 3
# Lease schema 4 (D3' join-world ownership, 2026-09-23): a schema-3 lease PLUS the inline
# joiner roster (``joiner_roster`` rows + ``joiner_roster_digest``). Emitted only when admitted
# joiners ride the lease (a plan sealing ``spare_ids``); every other lease stays schema 3 byte
# for byte. Older dispatchers/gates refuse it: it ships with its own generation pin.
LEASE_SCHEMA_JOINERS = 4
ASSIGNMENT_DOC_NAME = 'owner_assignment.json'
ASSIGNMENT_DOC_SCHEMA = 'owner_assignment_delivery:1'
ADOPTER_RECEIPTS_NAME = 'adopter_receipts.json'
ADOPTER_RECEIPTS_SCHEMA = 'adopter_receipts:1'
GENESIS_ASSIGNMENT_DIGEST = 'genesis'
_PRESENCE_STOPS = {}
# Additive presence-heartbeat fields (WP D): the trainer registers callables
# whose values are merged into every heartbeat-r*.json row it writes (the
# phase census reads ``phase_ack``). A callable returning None contributes
# nothing; a raising callable never kills the presence thread.
_PRESENCE_EXTRAS: dict = {}


def register_presence_extra(key: str, source) -> None:
    """Register ``source()`` -> JSON value (or None) under ``key`` in the
    presence heartbeat rows of this process; None unregisters."""
    if source is None:
        _PRESENCE_EXTRAS.pop(str(key), None)
    else:
        _PRESENCE_EXTRAS[str(key)] = source


def presence_extras() -> dict:
    out = {}
    for key, source in list(_PRESENCE_EXTRAS.items()):
        try:
            value = source()
        except Exception:  # noqa: BLE001 - the heartbeat never dies on an extra
            continue
        if value is not None:
            out[key] = value
    return out
# directory -> the live completed step (note_progress); read by the presence
# heartbeat threads (wait_after_warmup / join_admission) at every beat.
_PROGRESS = {}
# directory -> an explicit intentional hold published on the heartbeat
# (note_hold / clear_hold); hold_of() falls back to the process-global quiesce
# clock (save barrier / eval hold) so the save path needs no extra call.
_HOLDS = {}
HOLD_SCHEMA = 'heartbeat_hold:1'


def stop_presence(directory):
    """Stop local readiness heartbeat during trainer shutdown or qualification."""
    for event in _PRESENCE_STOPS.pop(str(Path(directory)), []):
        event.set()
    _PROGRESS.pop(str(Path(directory)), None)
    _HOLDS.pop(str(Path(directory)), None)


def note_progress(directory, completed_step):
    """Publish the live completed step on this process's presence heartbeat.

    Rank 0 of every box calls this once per optimizer step; the coordinator
    takes the max over OWNER heartbeats as the fleet step (join admission's
    tolerance reference and the number a joiner's wrapper is generated with).
    Never raises: a malformed value is simply not published.
    """
    try:
        _PROGRESS[str(Path(directory))] = int(completed_step)
    except (TypeError, ValueError):
        pass


def progress_of(directory):
    return _PROGRESS.get(str(Path(directory)))


def note_hold(directory, kind, *, step=None):
    """Publish an explicit intentional hold (``kind`` such as ``saving``) on this
    process's presence heartbeat until ``clear_hold``. The coordinator's
    bounded no-progress rule (ops/fleet/owner_failover.py) never declares a
    held owner stalled while the hold is fresh and younger than its bound
    (MESH_OWNER_HOLD_MAX_S); a hold is a promise to resume, not immunity.
    Never raises."""
    try:
        _HOLDS[str(Path(directory))] = {'kind': str(kind), 'since_monotonic': time.monotonic(),
                                        **({'step': int(step)} if step is not None else {})}
    except (TypeError, ValueError):
        pass


def clear_hold(directory):
    _HOLDS.pop(str(Path(directory)), None)


def hold_of(directory, *, clock=None, now=None):
    """The hold block for the heartbeat, or None when stepping is live.

    An explicit note_hold wins; otherwise an open interval on the process-global
    quiesce clock (the trainer enters it whenever stepping stops for a save
    barrier or an eval hold and exits when stepping resumes) is reported as
    kind ``quiesce``. ``age_s`` is measured on this box's monotonic clock, so the
    coordinator can bound a hold without trusting wall clocks."""
    now = time.monotonic() if now is None else now
    explicit = _HOLDS.get(str(Path(directory)))
    if explicit is not None:
        return {'schema': HOLD_SCHEMA, 'kind': explicit['kind'], 'age_s': round(max(0., now - explicit['since_monotonic']), 1),
                **({'step': explicit['step']} if 'step' in explicit else {})}
    clock = GLOBAL_QUIESCE_CLOCK if clock is None else clock
    try:
        if clock.in_quiesce():
            return {'schema': HOLD_SCHEMA, 'kind': 'quiesce', 'age_s': round(max(0., clock.open_hold_age()), 1),
                    'entries': int(getattr(clock, 'entries', 0))}
    except Exception:  # noqa: BLE001 - the heartbeat never dies on a hold probe
        return None
    return None


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def atomic_json(path, value, *, durable=True):
    """Write ``value`` as JSON via a temp file + rename (readers never see a
    partial file). ``durable=False`` skips both fsyncs: a presence heartbeat only
    needs to be complete and fresh, and on a box mid-save each fsync queues behind
    the shard writeback for minutes (start019 n11: heartbeats 115 s stale, owner
    declared missing during its own save)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + "." + secrets.token_hex(8) + ".tmp")
    try:
        with temp.open("x") as out:
            json.dump(value, out, sort_keys=True, allow_nan=False)
            out.write("\n")
            out.flush()
            if durable:
                os.fsync(out.fileno())
        os.replace(temp, path)
        if not durable:
            return
        fd = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    finally:
        temp.unlink(missing_ok=True)


def process_incarnation(pid=None):
    pid = os.getpid() if pid is None else int(pid)
    path = Path(f'/proc/{pid}/stat')
    if Path('/proc').is_dir():
        # comm can contain spaces and parentheses; field 22 follows final ')'.
        start = path.read_text().rsplit(')', 1)[1].split()[19]
    else:
        start = subprocess.check_output(['ps', '-p', str(pid), '-o', 'lstart='], text=True).strip()
        if not start:
            raise ProcessLookupError(pid)
    return f'{boot_id()}:{pid}:{start}'


@functools.lru_cache(maxsize=1)
def runtime_versions():
    """Attest loaded Torch payload once per process, independent of wheel tags.

    CUDA files are mandatory for CUDA builds, even before a context exists.
    CPU libraries support the Linux/macOS qualification environments.
    """
    import torch

    root = Path(torch.__file__).resolve().parent
    cuda = torch.version.cuda
    paths = {'_C': Path(torch._C.__file__), 'version.py': root / 'version.py'}
    if cuda is not None:
        for name in ('libtorch_cuda.so', 'libtorch_cpu.so', 'libtorch_python.so', 'libc10_cuda.so'):
            paths['lib/' + name] = root / 'lib' / name
    else:
        for name in ('libtorch_cpu', 'libtorch_python'):
            candidates = [root / 'lib' / (name + suffix) for suffix in ('.so', '.dylib', '.dll')]
            path = next((candidate for candidate in candidates if candidate.is_file()), candidates[0])
            paths['lib/' + path.name] = path
    hashes = {}
    for name, path in paths.items():
        if not path.is_file():
            raise RuntimeError('start-line missing Torch attestation file: ' + name)
        value = hashlib.sha256()
        with path.open('rb') as source:
            for block in iter(lambda: source.read(8 * 1024 * 1024), b''):
                value.update(block)
        hashes[name] = value.hexdigest()
    result = {'torch': str(torch.__version__), 'torch_cuda': str(cuda) if cuda is not None else 'cpu',
              'torch_git_version': str(torch.version.git_version), 'torch_binary_sha256': digest(hashes)}
    for package in ('triton', 'nvidia-cutlass-dsl', 'quack-kernels'):
        try:
            result[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            result[package] = 'missing'
    return result


def validate_plan(plan):
    if plan.get("schema") != SCHEMA:
        raise ValueError("start-line schema mismatch")
    for name in ("launch_id", "run_id", "generation", "source_sha256"):
        if not isinstance(plan.get(name), str) or not plan[name]:
            raise ValueError(f"start-line missing {name}")
    if len(plan["source_sha256"]) != 64 or any(c not in "0123456789abcdef" for c in plan["source_sha256"]):
        raise ValueError("start-line invalid source hash")
    if not (math.isfinite(plan["not_before"]) and math.isfinite(plan["deadline"]) and plan["not_before"] <= plan["deadline"]):
        raise ValueError("start-line invalid deadline")
    for key, default in (("participant_timeout_s", 2400), ("owner_lease_s", 90)):
        if not 1 <= float(plan.get(key, default)) <= 7200:
            raise ValueError(f"start-line invalid {key}")
    if type(plan.get('resume_step', 0)) is not int or plan.get('resume_step', 0) < 0:
        raise ValueError('start-line invalid resume step')
    if plan.get("warmup_steps") != 2:
        raise ValueError("start-line needs one eager step followed by one graph step")
    if type(plan.get("graphs_required", True)) is not bool:
        raise ValueError("start-line graphs_required must be a boolean")
    if not plan.get("members") or not any(m["role"] == "owner" for m in plan["members"].values()):
        raise ValueError("start-line needs an explicit owner cohort")
    for node, member in plan["members"].items():
        if str(int(node)) != node or int(node) < 0 or member["role"] not in ("owner", "learner") or member["ranks"] < 1:
            raise ValueError("start-line invalid member")
        if 'required_runtime' in plan and member.get('required_runtime', plan['required_runtime']) != plan['required_runtime']:
            raise ValueError('start-line fleet runtime must be uniform')
    return plan


def graphs_required(plan):
    """Whether readiness needs a captured CUDA graph (the production contract).

    ``plan["graphs_required"]`` (absent = True, byte-identical behaviour) is
    sealed into the plan digest by the launch creator; ``False`` exists for
    the CPU qualification soak (ops/qual/soak_fleet.py) where the real trainer
    runs the same start line on gloo with no graph capture. Never set it on a
    production plan.
    """
    return bool(plan.get("graphs_required", True))


def validate_warmup(plan, *, start_step, steps, capture_completed, graphs_enabled, directory=None,
                    join=None):
    """The two counted warmup steps are relative to this process launch.

    Restores use a newly staged immutable plan/launch directory. Reusing the
    genesis plan fails the restored-step binding before any optimizer work.

    ``join`` (late join, module docstring): ``{'fleet_step': S}`` binds the
    warmup to the fleet's current step S (the joiner's ``--start-step``) instead
    of the plan's resume step, and REQUIRES a released launch that was not
    aborted: a joiner enters a decided launch, it never decides one. Identity
    checks (plan schema, launch id, source sha via the plan) are unchanged.
    """
    validate_plan(plan)
    if join is not None:
        from .join_admission import validate_join_context
        join = validate_join_context(plan, join)
        if directory is not None:
            if (Path(directory) / "abort.json").exists():
                raise RuntimeError("start-line launch aborted; join refused")
            if not (Path(directory) / "release.json").exists():
                raise RuntimeError("start-line join needs a released launch (release.json absent)")
        if int(start_step) != int(join["fleet_step"]):
            raise RuntimeError("start-line join step does not match the fleet step")
    else:
        if directory is not None and any((Path(directory) / name).exists() for name in
                                          ("release.json", "commit.json", "run.json", "abort.json")):
            raise RuntimeError("start-line launch already decided; resume needs a new launch ID")
        if int(start_step) != plan.get("resume_step", 0):
            raise RuntimeError("start-line restored step does not match the fresh launch plan")
    if int(steps) <= plan["warmup_steps"]:
        raise RuntimeError("start-line needs steps beyond warmup")
    if graphs_required(plan) and (not graphs_enabled
                                  or int(capture_completed) != int(start_step) + plan["warmup_steps"]):
        raise RuntimeError("start-line needs CUDA graph capture on the second resumed step")


def ready_receipt(plan, *, node, rank, completed, graph_count, pid=None, capabilities=None):
    """``capabilities`` (module docstring, failover attestation): the trainer's
    live capability block (mesh/runtime/failover_profile.attest_capabilities);
    None = the historical receipt without the block."""
    validate_plan(plan)
    # Members plus declared cold standby hosts: a standby's receipt never enters
    # the release (release_document rosters members only) but seals its presence
    # as an adopter (adopter_receipt_document).
    member = plan_roster(plan).get(str(node))
    if not member or not 0 <= rank < member["ranks"]:
        raise ValueError("start-line rank is outside launch roster")
    if completed != plan["warmup_steps"] or (graph_count < 1 and graphs_required(plan)):
        raise ValueError("start-line requires completed warmup and a captured graph")
    versions = runtime_versions()
    for key, version in plan.get('required_runtime', member.get('required_runtime', {})).items():
        if versions.get(key) != version:
            raise ValueError(f'start-line runtime mismatch: {key}')
    receipt = {"schema": SCHEMA, "plan_sha256": digest(plan), "node": node, "rank": rank,
               "completed": completed, "global_completed": plan.get("resume_step", 0) + completed,
               "graph_count": graph_count, "gpu_synchronized": True,
               "receipt_id": secrets.token_hex(16), "pid": pid or os.getpid(),
               "incarnation": process_incarnation(pid), "runtime": versions}
    if capabilities is not None:
        if not isinstance(capabilities, dict) or not capabilities.get("schema"):
            raise ValueError("start-line capabilities attestation must be a schema-tagged dict")
        receipt["capabilities"] = json.loads(json.dumps(capabilities, sort_keys=True, allow_nan=False))
    return receipt


def release_document(plan, receipts, *, now):
    """Build the immutable arm decision from the complete declared cohort.

    Under a failover-profile plan (``plan['required_capabilities']``, module
    docstring) every member's capability attestation and the eligible adopter
    pool are REQUIRED; the release then carries ``adopter_pool``."""
    from mesh.control.services.opening import legacy_writer_cutover
    legacy_writer_cutover()  # A1 I-05 / AT-21
    validate_plan(plan)
    if not plan["not_before"] <= now <= plan["deadline"]:
        raise ValueError("start-line release outside its launch window")
    expected = {(int(n), r) for n, m in plan["members"].items() for r in range(m["ranks"])}
    by_rank = {}
    by_node = {}
    plan_hash = digest(plan)
    for receipt in receipts:
        key = (receipt["node"], receipt["rank"])
        if key in by_rank or key not in expected:
            raise ValueError("start-line duplicate or unrostered receipt")
        required = plan.get('required_runtime', plan['members'][str(key[0])].get('required_runtime', {}))
        if any(receipt.get('runtime', {}).get(name) != value for name, value in required.items()):
            raise ValueError('start-line runtime mismatch in readiness receipt')
        if (receipt.get("schema") != SCHEMA or receipt.get("plan_sha256") != plan_hash
                or receipt.get("completed") != plan["warmup_steps"]
                or receipt.get("global_completed") != plan.get("resume_step", 0) + plan["warmup_steps"]
                or (receipt.get("graph_count", 0) < 1 and graphs_required(plan))
                or receipt.get("gpu_synchronized") is not True or not receipt.get("receipt_id")
                or not receipt.get('incarnation')):
            raise ValueError("start-line invalid readiness receipt")
        by_rank[key] = receipt["receipt_id"]
        by_node.setdefault(int(key[0]), []).append(receipt)
    if set(by_rank) != expected:
        raise ValueError(f"start-line missing {len(expected - set(by_rank))} ranks")
    release = {"schema": SCHEMA, "plan_sha256": plan_hash, "released_at": now,
               "receipts": {f"{n}:{r}": token for (n, r), token in sorted(by_rank.items())}}
    if plan.get("required_capabilities"):
        # Failover profile (module docstring): refuse a launch that cannot fail
        # over automatically -- loud and specific, before any arm is recorded.
        from .failover_profile import require_capabilities
        release["adopter_pool"] = require_capabilities(plan, by_node)
    return release


def validate_release(plan, receipt, release, *, now=None):
    # now is accepted for API compatibility but is intentionally never compared
    # to coordinator timestamps. Host wall clocks need not agree.
    released = release.get('released_at', float('nan'))
    if (release.get("schema") != SCHEMA or release.get("plan_sha256") != digest(plan)
            or not plan["not_before"] <= released <= plan['deadline']
            or release.get("receipts", {}).get(f'{receipt["node"]}:{receipt["rank"]}') != receipt["receipt_id"]):
        raise ValueError("start-line release does not authorize this process")
    expected = {f"{n}:{r}" for n, m in plan["members"].items() for r in range(m["ranks"])}
    if set(release["receipts"]) != expected:
        raise ValueError("start-line release omits cohort members")


def phase_document(release, phase):
    if phase not in ('commit', 'run'):
        raise ValueError('invalid launch phase')
    return {'schema': SCHEMA, 'plan_sha256': release['plan_sha256'],
            'release_sha256': digest(release), 'phase': phase}


def plan_roster(plan):
    """Launch members plus declared cold standby hosts (``plan['standby']``).

    Standby hosts are never startup participants (no readiness receipt) but may
    become owners through adoption; the cohort rules accept them as holders.
    """
    roster = {str(n): m for n, m in plan['members'].items()}
    for node, member in (plan.get('standby') or {}).items():
        if str(node) in roster:
            raise ValueError('start-line standby host duplicates a launch member')
        roster[str(node)] = dict(member, role='learner', standby=True, cold=True)
    return roster


# Join-world ownership (D3', 2026-09-23 RCA rca_join sections 6-9): an ADMITTED joiner -- a
# sealed ``joiner_receipts.json`` entry (the coordinator's admission verdict) whose node id is
# one of the plan's SEALED spare ids (``plan['spare_ids']``, under plan_sha256) and whose
# composer block starts at ``node * node_span`` (D1': a fresh identity's position IS its node
# id) with a full block of ranks -- is an ownership-capable roster member. The roster
# extension travels INSIDE the schema-3 lease (``joiner_roster`` rows + ``joiner_roster_digest``,
# the prepare phase): every box recomputes the cohort from ``plan_roster`` plus those rows,
# validated structurally against the sealed spare set, so no second file can lag behind the
# lease. Joiner ownership is an EXPLICIT opt-in: a plan without ``spare_ids`` or without
# ``owner_loss.joiner_ownership: true`` has none and every function below behaves exactly as
# before. v13 (design rule 2026-09-23): adoption is plan-learner promotion only -- the failover
# profile seals MESH_JOINER_ADOPTION=0 on every box and ``joiner_ownership: false`` in the plan;
# joiners still register, hydrate, get admitted and train as learners under fresh spare ids.
JOINER_OWNERSHIP_KEY = 'joiner_ownership'
JOINER_RECEIPTS_DOC_NAME = 'joiner_receipts.json'
JOINER_ROW_FIELDS = ('node', 'ranks', 'composer_base', 'host_sha256', 'receipts')


def joiner_ownership_enabled(plan):
    return bool(plan.get('spare_ids')) and (plan.get('owner_loss') or {}).get(JOINER_OWNERSHIP_KEY) is True


def plan_node_span(plan):
    """Ranks (= composers) per owner block: ``owner_loss.node_span`` or the largest
    owner rank count (the coordinator's FailoverConfig rule)."""
    settings = plan.get('owner_loss') or {}
    if settings.get('node_span') is not None:
        return int(settings['node_span'])
    owners = [int(m['ranks']) for m in plan['members'].values() if m['role'] == 'owner']
    return max(owners) if owners else 0


def _hex32(token):
    return isinstance(token, str) and len(token) == 32 and all(c in '0123456789abcdef' for c in token)


def joiner_roster_rows(plan, joiners):
    """The canonical, VALIDATED joiner roster rows (sorted by node) from a sealed
    joiner_receipts document, a {node: entry} mapping, or lease rows (a list). A row
    qualifies only when the plan opts in, its node is a sealed spare id outside the plan
    roster, ``ranks == node_span``, ``composer_base == node * node_span`` and its receipts
    are exactly ``node:0..ranks-1`` with well-formed tokens; anything else is dropped (a
    lease carrying it then fails the digest/identity comparison: fail closed)."""
    if not joiners or not joiner_ownership_enabled(plan):
        return []
    sealed_source = isinstance(joiners, dict)
    if isinstance(joiners, dict) and joiners.get('schema'):
        from .join_admission import validate_joiner_receipts
        joiners = validate_joiner_receipts(plan, joiners).get('joiners') or {}
    if isinstance(joiners, dict):
        items = []
        for key, entry in joiners.items():
            if isinstance(entry, dict):
                if sealed_source and _sealed_admission(entry) != 'admitted':
                    continue   # I6: only a SEALED ``admitted`` quarantine verdict joins the roster
                items.append(dict(entry, node=int(key),
                                  composer_base=entry.get('composer_base', entry.get('composer_start'))))
    else:
        items = [dict(row) for row in joiners if isinstance(row, dict)]
    span = plan_node_span(plan)
    spares = {int(n) for n in plan.get('spare_ids') or ()}
    roster = plan_roster(plan)
    rows = {}
    for item in items:
        try:
            node, ranks, base = int(item['node']), int(item['ranks']), int(item['composer_base'])
        except (KeyError, TypeError, ValueError):
            continue
        receipts = item.get('receipts')
        if (span < 1 or node not in spares or str(node) in roster or ranks != span or base != node * span
                or not isinstance(receipts, dict)
                or set(receipts) != {f'{node}:{r}' for r in range(ranks)}
                or not all(_hex32(t) for t in receipts.values())):
            continue
        rows[node] = {'node': node, 'ranks': ranks, 'composer_base': base,
                      'host_sha256': str(item.get('host_sha256') or ''),
                      'receipts': dict(sorted(receipts.items())),
                      # coordinator-side only (never on the lease): the sealed incarnations the
                      # adopter receipts are checked against
                      **({'_incarnations': dict(item['incarnations'])} if isinstance(item.get('incarnations'), dict) else {})}
    return [rows[n] for n in sorted(rows)]


def _sealed_admission(entry):
    try:
        from .join_admission import joiner_admission_state
    except ImportError:  # an older admitter without sealed verdicts: never admitted
        return 'pending'
    return joiner_admission_state(entry)


def joiner_roster_digest(rows):
    """Digest of the lease's joiner roster rows (the ownership-relevant fields only)."""
    return digest([{k: row[k] for k in JOINER_ROW_FIELDS} for row in rows])


def joiner_row_digest(row):
    return digest({k: row[k] for k in JOINER_ROW_FIELDS})


def live_roster(plan, joiners=None):
    """``plan_roster`` plus the qualifying ADMITTED joiners (``joiner_roster_rows``).
    Joiner members carry ``joiner: True``, ``composer_base``, their sealed ``receipts`` /
    ``host_sha256`` (and ``incarnations`` when read from the sealed document); they are
    warm learners, never ``standby`` (adopter preference: standby > plan learner > joiner)."""
    roster = plan_roster(plan)
    for row in joiner_roster_rows(plan, joiners):
        roster[str(row['node'])] = {'role': 'learner', 'ranks': row['ranks'], 'joiner': True,
                                    'composer_base': row['composer_base'], 'receipts': dict(row['receipts']),
                                    'host_sha256': row['host_sha256'],
                                    'incarnations': dict(row.get('_incarnations') or {})}
    return roster


def assignment_identity(plan):
    """(run_id, generation) every relay assignment record for this plan must carry.

    The relay store is keyed by MESH_FEDERATED_RELORA_RUN_ID (sealed in the
    wrappers' required_env); ``assignment_run_id``/``assignment_generation`` plan
    keys override for qualification fleets.
    """
    run_id = str(plan.get('assignment_run_id') or '')
    if not run_id:
        for member in plan['members'].values():
            run_id = str(member.get('required_env', {}).get('MESH_FEDERATED_RELORA_RUN_ID', '') or '')
            if run_id:
                break
    return run_id or str(plan['run_id']), str(plan.get('assignment_generation') or plan['generation'])


def assignment_document(plan, active, pending, *, sequence, pending_chain=None):
    """The delivered ``owner_assignment.json``: relay ACTIVE + PENDING records.

    ``pending_chain``: the intermediate records (JSON dicts, parent-first) a
    chained-retry PENDING descends from, down to the record chained onto the
    ACTIVE; omitted when empty (a directly chained PENDING serializes exactly as
    before -- additive optional field, no digest change).
    """
    from .owner_assignment import assignment_digest
    document = {'schema': ASSIGNMENT_DOC_SCHEMA, 'plan_sha256': digest(plan), 'sequence': int(sequence),
                'active': None if active is None else active.to_json_dict(),
                'pending': None if pending is None else pending.to_json_dict(),
                'assignment_digest': GENESIS_ASSIGNMENT_DIGEST if active is None else assignment_digest(active),
                'assignment_revision': 0 if active is None else int(active.revision),
                'pending_digest': '' if pending is None else assignment_digest(pending)}
    if pending_chain:
        document['pending_chain'] = [dict(record) for record in pending_chain]
    return document


def parse_assignment_document(plan, document):
    """Validate a delivered assignment document; returns (active, pending) records."""
    from .owner_assignment import OwnerAssignment, assignment_digest
    if not isinstance(document, dict) or document.get('schema') != ASSIGNMENT_DOC_SCHEMA:
        raise ValueError('owner assignment document schema mismatch')
    if document.get('plan_sha256') != digest(plan):
        raise ValueError('owner assignment document belongs to another plan')
    active = OwnerAssignment.from_json_dict(document['active']) if document.get('active') else None
    pending = OwnerAssignment.from_json_dict(document['pending']) if document.get('pending') else None
    expected = GENESIS_ASSIGNMENT_DIGEST if active is None else assignment_digest(active)
    if document.get('assignment_digest') != expected:
        raise ValueError('owner assignment document digest mismatch')
    if document.get('assignment_revision') != (0 if active is None else int(active.revision)):
        raise ValueError('owner assignment document revision mismatch')
    if (document.get('pending_digest') or '') != ('' if pending is None else assignment_digest(pending)):
        raise ValueError('owner assignment document pending digest mismatch')
    run_id, generation = assignment_identity(plan)
    for record in (active, pending):
        if record is not None and (str(record.run_id) != run_id or str(record.generation) != generation):
            raise ValueError('owner assignment record belongs to another run or generation')
    return active, pending


# A chained retry descends from ONE burned PENDING in practice; the bound keeps a
# delivered chain (and the coordinator's per-slot receipt) small and the walk finite.
MAX_PENDING_CHAIN = 8


def _adopted_block(child, parent):
    """The ONE block ``child`` ADOPTS against ``parent`` (holder node changed, or
    un-retired) -- None when nothing/several blocks change or the change is a
    retirement (never a link of a retry chain)."""
    changed = []
    for block in range(int(child.owner_node_count())):
        moved = int(child.node_of(block)) != int(parent.node_of(block))
        retired = (block in child.retired_slot_set) != (block in parent.retired_slot_set)
        if moved or retired:
            changed.append(block)
    if len(changed) != 1:
        return None
    block = changed[0]
    if block in child.retired_slot_set and block not in parent.retired_slot_set:
        return None
    return block


def _chained_through(base, pending, pending_chain):
    """Whether ``pending`` is a legitimate CHAINED RETRY of ``base`` through
    ``pending_chain`` (record dicts, parent-first; at most MAX_PENDING_CHAIN links,
    the last chained onto ``base``): every link must parse and, for every
    child -> parent step of ``pending -> links... -> base``, satisfy the relay's
    successor checks minus the roster-layout alignment (which needs the launch
    layout the trainer gate does not hold and which the relay enforced at CAS
    time): same run/generation and owner_modulus/node_span, revision advanced by
    exactly 1, ``prev_digest`` equal to the parent's digest (the digest covers the
    whole record), activation_step never regressed -- plus the retry shape: every
    step ADOPTS the same single block (a higher-term retry re-adopts the block the
    burned PENDING adopted; never a retirement, never another block) with every
    slot term of that block strictly above the parent's (promote_block's
    ``max(term + 1, term_floor)``) and every holder and term OUTSIDE that block
    unchanged (the relay refuses a term change outside the remapped block).
    Content- and structure-bound: matching digests alone never admit a PENDING."""
    if not pending_chain:
        return False
    from .owner_assignment import OwnerAssignment, assignment_digest
    links = []
    for payload in list(pending_chain)[:MAX_PENDING_CHAIN]:
        try:
            links.append(OwnerAssignment.from_json_dict(payload))
        except Exception:  # noqa: BLE001 - unparseable link: fail closed
            return False
    sequence = [pending] + links + [base]
    block = None
    for child, parent in zip(sequence, sequence[1:]):
        if (str(child.run_id), str(child.generation)) != (str(parent.run_id), str(parent.generation)):
            return False
        if (int(child.owner_modulus), int(child.node_span)) != (int(parent.owner_modulus), int(parent.node_span)):
            return False
        if int(child.revision) != int(parent.revision) + 1:
            return False
        if str(child.prev_digest) != assignment_digest(parent):
            return False
        if int(child.activation_step) < int(parent.activation_step):
            return False
        adopted = _adopted_block(child, parent)
        if adopted is None or (block is not None and adopted != block):
            return False
        block = adopted
        inside = set(child.block_slots(block))
        if any(int(child.term_of(s)) <= int(parent.term_of(s)) for s in inside):
            return False
        for slot in range(int(child.owner_modulus)):
            if slot in inside:
                continue
            if int(child.holder_of(slot)) != int(parent.holder_of(slot)) or int(child.term_of(slot)) != int(parent.term_of(slot)):
                return False
    return True


def owner_cohort(plan, active=None, pending=None, pending_chain=None, joiners=None):
    """Required and degraded owner nodes from the plan plus relay records.

    ``required``: nodes whose receipts a lease must carry (plan owners minus RETIRED
    slots minus FENCED slots plus adopters). ``degraded``: holders of slots fenced by
    a PENDING retirement (the relay already refuses them; leases continue without
    them). ``retired_slots``/``fenced_slots``/``slot_of`` serve the coordinator.
    Fails closed on any plan/assignment disagreement.

    ``pending_chain``: a PENDING that does not chain onto the active record directly
    is accepted only as a chained retry whose lineage back to the active record is
    proven by these records (``_chained_through``); without it -- or with a chain
    that does not verify -- the historical refusal stands.

    ``joiners`` (sealed joiner_receipts document or {node: entry}): the ADMITTED joiners
    of ``live_roster`` may hold blocks when the plan opts into join-world ownership.
    """
    from .owner_assignment import assignment_digest, identity_assignment
    owners = sorted(int(n) for n, m in plan['members'].items() if m['role'] == 'owner')
    if active is None and pending is None:
        return {'required': owners, 'degraded': [], 'retired_slots': [], 'fenced_slots': [],
                'slot_of': {n: n for n in owners}, 'revision': 0}
    base = active
    if base is None:
        base = identity_assignment(run_id=pending.run_id, generation=pending.generation,
                                   owner_modulus=pending.owner_modulus, node_span=pending.node_span)
    if pending is not None and str(pending.prev_digest) != assignment_digest(base) \
            and not _chained_through(base, pending, pending_chain):
        raise ValueError('pending owner assignment does not chain onto the active record')
    roster = live_roster(plan, joiners)
    blocks = base.owner_node_count()
    if int(base.revision) == 0 and sorted(int(base.node_of(s)) for s in range(blocks)) != owners:
        raise ValueError('genesis owner assignment disagrees with the plan owner cohort')
    fenced = set(pending.retired_slot_set) - set(base.retired_slot_set) if pending is not None else set()
    required, degraded, retired, slot_of = [], [], [], {}
    for slot in range(blocks):
        node = int(base.node_of(slot))
        if slot in base.retired_slot_set:
            retired.append(slot)
            continue
        if str(node) not in roster:
            raise ValueError(f'owner assignment names node {node} outside the launch roster')
        slot_of[node] = slot
        (degraded if slot in fenced else required).append(node)
    joiner_holders = sorted(n for n in required + degraded if roster[str(n)].get('joiner'))
    return {'required': sorted(required), 'degraded': sorted(degraded), 'retired_slots': sorted(retired),
            'fenced_slots': sorted(fenced), 'slot_of': slot_of, 'revision': int(base.revision),
            'joiner_holders': joiner_holders}


DEGRADED_STATES = ('suspect', 'evidence', 'fenced')


def owner_lease(plan, release, *, sequence, assignment=None, adopter_receipts=None, declared_degraded=None,
                joiners=None):
    """A schema-2 lease (full sealed cohort) or, with ``assignment`` (a delivered
    assignment document), a schema-3 lease over the recomputed required set.

    ``declared_degraded`` ({node: state}) is the COORDINATOR'S decision under the
    failover policy: owners it currently sees no heartbeat from are excluded from
    ``required_owners`` from the first missed tick (state ``suspect`` ->
    ``evidence`` -> ``fenced``), so survivors never stall for a dead box. A gate
    verifies identity and consistency, not liveness: the declaration is echoed
    into the recomputed lease, but it may only name nodes the assignment still
    requires -- an omitted owner that is neither declared, retired, fenced nor
    replaced still refuses the lease.

    ``joiners`` (join-world ownership, ``live_roster``: the coordinator's sealed joiner
    receipts document, or a gate's copy of the lease's own ``joiner_roster`` rows): every
    qualifying admitted joiner rides the lease as a ``joiner_roster`` row bound by
    ``joiner_roster_digest`` (absent without joiners: the historical lease byte for
    byte); a joiner holding a block is required like any adopter and its tokens are its
    sealed join receipts (an ``adopter_receipts`` token that differs refuses).
    """
    from mesh.control.services.opening import legacy_writer_cutover
    legacy_writer_cutover()  # A1 I-05 / AT-21
    lease = {'schema': SCHEMA, 'plan_sha256': digest(plan), 'release_sha256': digest(release),
             'sequence': int(sequence), 'ttl_s': float(plan.get('owner_lease_s', 90))}
    if assignment is None:
        if declared_degraded:
            raise ValueError('schema-2 leases carry no degraded declaration')
        lease['owners'] = {key: token for key, token in release['receipts'].items()
                           if plan['members'][key.split(':')[0]]['role'] == 'owner'}
        return lease
    active, pending = parse_assignment_document(plan, assignment)
    cohort = owner_cohort(plan, active, pending, pending_chain=assignment.get('pending_chain'), joiners=joiners)
    declared = {}
    for node, state in dict(declared_degraded or {}).items():
        if str(int(node)) != str(node) or int(node) not in cohort['required']:
            raise ValueError(f'degraded declaration names node {node} the assignment does not require')
        if state not in DEGRADED_STATES:
            raise ValueError(f'invalid degraded state for node {node}')
        declared[str(node)] = str(state)
    required = [n for n in cohort['required'] if str(n) not in declared]
    roster = live_roster(plan, joiners)
    owners, adopted = {}, {}
    for node in required:
        member = roster[str(node)]
        for rank in range(int(member['ranks'])):
            key = f'{node}:{rank}'
            if member.get('joiner'):
                token = (member.get('receipts') or {}).get(key)
                offered = (adopter_receipts or {}).get(key)
                if token is None or (offered is not None and offered != token):
                    raise ValueError(f'joiner owner rank {key} does not present its sealed join receipt')
                adopted[key] = token
                owners[key] = token
                continue
            token = release['receipts'].get(key)
            if token is None:
                token = (adopter_receipts or {}).get(key)
                if token is None:
                    raise ValueError(f'no receipt for required owner rank {key}')
                adopted[key] = token
            owners[key] = token
    degraded_state = {str(n): 'fenced' for n in cohort['degraded']}
    degraded_state.update(declared)
    lease.update(schema=LEASE_SCHEMA, owners=owners, required_owners=required,
                 degraded_owners=sorted(int(n) for n in degraded_state), degraded_state=degraded_state,
                 declared_degraded=dict(sorted(declared.items())),
                 retired_slots=cohort['retired_slots'], fenced_slots=cohort['fenced_slots'],
                 assignment_revision=int(assignment['assignment_revision']),
                 assignment_digest=str(assignment['assignment_digest']),
                 pending_digest=str(assignment.get('pending_digest') or ''),
                 adopter_receipts=adopted)
    rows = joiner_roster_rows(plan, joiners)
    if rows:
        # the roster extension rides the lease itself (prepare phase): every box validates
        # these rows structurally and recomputes the cohort from them -- no second file
        lease['joiner_roster'] = [{k: row[k] for k in JOINER_ROW_FIELDS} for row in rows]
        lease['joiner_roster_digest'] = joiner_roster_digest(rows)
        lease['schema'] = LEASE_SCHEMA_JOINERS
    return lease


def adopter_receipt_document(plan, rows, *, node, assignment_digest, sequence, joiners=None):
    """Seal one adopter node's presence rows into ``adopter_receipts.json``.

    Validated like readiness receipts (schema, plan binding, roster rank, process
    incarnation, GPU sync, captured graph, attested runtime) minus the warmup-step
    binding: an adopter promoted mid-run never re-runs the launch warmup.

    An ADMITTED joiner (``live_roster`` with ``joiners``) presents ``join_receipt:1``
    rows: each must be exactly the sealed entry's receipt (token, incarnation and the
    host row digest the admission validated).
    """
    roster = live_roster(plan, joiners)
    member = roster.get(str(node))
    if member is None:
        raise ValueError('adopter node is outside the launch roster')
    if member.get('joiner'):
        return _joiner_adopter_receipts(plan, rows, node=node, member=member,
                                        assignment_digest=assignment_digest, sequence=sequence)
    expected = {f'{int(node)}:{r}' for r in range(int(member['ranks']))}
    plan_hash = digest(plan)
    required = plan.get('required_runtime', member.get('required_runtime', {}))
    receipts = {}
    for row in rows:
        key = f"{row.get('node')}:{row.get('rank')}"
        if key not in expected or key in receipts:
            raise ValueError('adopter receipt duplicate or outside the adopter ranks')
        if any(row.get('runtime', {}).get(name) != value for name, value in required.items()):
            raise ValueError('adopter receipt runtime mismatch')
        if (row.get('schema') != SCHEMA or row.get('plan_sha256') != plan_hash
                or row.get('graph_count', 0) < 1 or row.get('gpu_synchronized') is not True
                or not row.get('receipt_id') or not row.get('incarnation')):
            raise ValueError('adopter receipt invalid')
        receipts[key] = row['receipt_id']
    if set(receipts) != expected:
        raise ValueError(f'adopter receipts missing {len(expected - set(receipts))} ranks')
    return {'schema': ADOPTER_RECEIPTS_SCHEMA, 'plan_sha256': plan_hash, 'node': int(node),
            'assignment_digest': str(assignment_digest), 'sequence': int(sequence),
            'receipts': dict(sorted(receipts.items()))}


def _joiner_adopter_receipts(plan, rows, *, node, member, assignment_digest, sequence):
    from .join_admission import JOIN_RECEIPT_SCHEMA
    expected = {f'{int(node)}:{r}' for r in range(int(member['ranks']))}
    plan_hash = digest(plan)
    required = plan.get('required_runtime', {})
    receipts = {}
    for row in rows:
        key = f"{row.get('node')}:{row.get('rank')}"
        if key not in expected or key in receipts:
            raise ValueError('adopter receipt duplicate or outside the adopter ranks')
        if any(row.get('runtime', {}).get(name) != value for name, value in required.items()):
            raise ValueError('adopter receipt runtime mismatch')
        if (row.get('schema') != JOIN_RECEIPT_SCHEMA or row.get('plan_sha256') != plan_hash
                or row.get('graph_count', 0) < 1 or row.get('gpu_synchronized') is not True
                or not row.get('receipt_id') or not row.get('incarnation')):
            raise ValueError('joiner adopter receipt invalid')
        if (row['receipt_id'] != (member.get('receipts') or {}).get(key)
                or str(row['incarnation']) != str((member.get('incarnations') or {}).get(str(row.get('rank'))))
                or str(row.get('host_sha256') or '') != str(member.get('host_sha256') or '')):
            raise ValueError('joiner adopter receipt is not the sealed admission')
        receipts[key] = row['receipt_id']
    if set(receipts) != expected:
        raise ValueError(f'adopter receipts missing {len(expected - set(receipts))} ranks')
    return {'schema': ADOPTER_RECEIPTS_SCHEMA, 'plan_sha256': plan_hash, 'node': int(node),
            'assignment_digest': str(assignment_digest), 'sequence': int(sequence),
            'receipts': dict(sorted(receipts.items()))}


def stamp_local_delivery(value):
    return dict(value, _received_monotonic=time.monotonic(), _boot_id=boot_id())


# T7 (2026-09-19, delta n24): relay-lane lease fallback + hold telemetry knobs.
# The lane reads the lease from the relays' promotion HEAD STORE through the relay
# client the box already holds (the promotion trigger's ``get_heads``; INV-2, no
# secret on the box). The lane is OPT-IN per constructor (``lease_reader=``: only
# the trainer's long-lived gate); ``MESH_START_LINE_LEASE_RELAY=0`` switches it off.
LEASE_RELAY_ENV = 'MESH_START_LINE_LEASE_RELAY'      # '1' (default) | '0' = never read the relay lane
LEASE_FETCH_S_ENV = 'MESH_START_LINE_LEASE_FETCH_S'  # min seconds between relay reads (10)
LEASE_HEAD_SCHEMA = 'start_line_lease_head:1'
LANE_DELIVERY = 'delivery'      # the coordinator's forced-command put into the start-line dir
LANE_RELAY = 'relay_heads'      # the coordinator's put_head, read back with the promotion relay client
TELEMETRY_TOKEN = 'start_line_hold_telemetry='
TELEMETRY_INTERVAL_S = 60.0


def lease_head_key(launch_id):
    """The promotion-head-store key the coordinator publishes each lease under."""
    return f'start_line_lease:{launch_id}'


def lease_head_record(plan, lease, assignment=None, adopter_receipts=None):
    """The head record: the lease (without any receiver stamps) and, for a
    schema-3 lease, the assignment document it names and the adopter receipts
    extension it needs -- ONE record, so a reader can never see a torn set.
    ``writer_term`` = the lease sequence: the relay's term-monotonic store keeps
    the newest tick whatever order puts arrive in."""
    from mesh.control.services.opening import legacy_writer_cutover
    legacy_writer_cutover()  # A1 I-05 / AT-21
    return {'schema': LEASE_HEAD_SCHEMA, 'writer_term': int(lease['sequence']),
            'launch_id': str(plan['launch_id']), 'plan_sha256': digest(plan), 'sequence': int(lease['sequence']),
            'lease': {k: v for k, v in lease.items() if not str(k).startswith('_')},
            'assignment': None if assignment is None else dict(assignment),
            'adopter_receipts': None if adopter_receipts is None else dict(adopter_receipts)}


def lease_relay_enabled(env=None):
    env = os.environ if env is None else env
    return str(env.get(LEASE_RELAY_ENV, '1')).strip() != '0'


class _LeaseLane:
    """Relay-lane state of ONE start-line directory, shared by every LaunchGate of
    this process (module scope): one throttle, at most one read in flight, one
    candidate lease, the highest lease sequence seen on any lane, the relay-borne
    assignment documents and the read counters. Gates are also built per poll
    (``wait_after_warmup``'s release loop, joiners, soak tooling); the lane keeps
    that from multiplying reads."""

    def __init__(self):
        self.lock = threading.Lock()
        self.thread = None
        self.last = -math.inf
        self.fetched = None
        self.seen_sequence = -1      # highest sequence PROVEN issued (identity-valid copies, accepted/primed heads)
        self.assignments = {}
        self.adopter_receipts = {}   # assignment_digest -> relay-borne adopter receipts extension
        self.telemetry = dict(_NO_LANE_TELEMETRY)


_NO_LANE_TELEMETRY = {'fetch_attempts': 0, 'fetch_ok': 0, 'fetch_primed': 0, 'fetch_stale': 0, 'fetch_failures': 0,
                      'last_fetch_error': '', 'last_fetch_sequence': None}
_LEASE_LANES = {}
_LEASE_LANES_LOCK = threading.Lock()


def lease_lane_for(directory):
    key = os.path.abspath(str(directory))
    with _LEASE_LANES_LOCK:
        lane = _LEASE_LANES.get(key)
        if lane is None:
            lane = _LEASE_LANES[key] = _LeaseLane()
        return lane


_ROSTER_ACK = {}


def note_roster_ack(rows, roster_digest):
    """D3' prepare acknowledgement: the joiner roster this process last ACCEPTED in a
    validated lease rides its presence heartbeat as ``joiner_roster_ack`` = {digest,
    rows: {node: row digest}}; the coordinator names a joiner adopter only when every
    required owner box acknowledges that joiner's row (never a naming race with a box
    that could not verify it)."""
    if not rows or not roster_digest:
        _ROSTER_ACK.clear()
        return
    _ROSTER_ACK.clear()
    _ROSTER_ACK.update({'digest': str(roster_digest),
                        'rows': {str(int(row['node'])): joiner_row_digest(row) for row in rows}})


def roster_ack():
    return dict(_ROSTER_ACK) if _ROSTER_ACK else None


register_presence_extra('joiner_roster_ack', roster_ack)


class LaunchGate:
    """Fail-closed home/trainer gate. Missing/stale lease pauses work, not health RPCs.

    Lease delivery stamps the *receiver's* boot and monotonic clock. Restarting a
    home cannot rejuvenate an old lease, and UTC adjustments cannot expire one.

    T7 rank lockstep (``distributed=True``; delta n24 2026-09-19, 8 ranks): every
    rank used to check its own copy of the lease and hold/resume on its own clock;
    when the box's delivery lane stalled, the ranks aged the lease out and resumed
    4.5 s apart, and a held rank's promotion-poll collective met a resumed rank's
    save-schedule broadcast on the SAME default gloo group (size mismatch ->
    SIGABRT, box dead). Now rank 0 alone reads the files and takes the verdict
    (enter / stay / exit / timeout) once per poll, and broadcasts it on a DEDICATED
    gloo group created for the start line (never the training/promotion/save
    group): every rank leaves ``wait`` at the same loop point, so no rank can be in
    a training collective while another is held, and ``while_held`` runs the same
    number of times on every rank (see ``wait``). A rank-0 failure inside the
    verdict travels in the broadcast and is raised on every rank together (no
    follower is ever parked on the dedicated group). ``distributed=False`` (homes,
    tests, single rank) is the historical single-process gate.

    T7 lease delivery resilience (``lease_reader=``: the trainer's long-lived gate
    only; syncer / home / joiner / soak gates never read the relays): the
    coordinator's forced-command put is the delivery lane; the coordinator ALSO
    publishes every lease into the relays' promotion head store
    (``lease_head_key`` / ``lease_head_record``, ops/fleet/owner_failover.py). When
    the local copy is older than half its TTL and has not been refreshed, rank 0
    reads that head through ``lease_reader`` -- the box's existing promotion relay
    client (``RelayPromotionClient.get_heads``: the relays it already dials, INV-2,
    the same run-gated authorization as every promotion document, no secret on the
    box) -- on a background thread, rate-limited per start-line directory
    (``MESH_START_LINE_LEASE_FETCH_S``, module-scope ``_LeaseLane``). The head
    store has no clock this box may trust, so freshness is PROOF THAT THE
    COORDINATOR TICKED DURING THIS PROCESS'S LIFE: the lane's ``seen_sequence`` is
    primed by every identity-valid delivered copy (this boot or a previous one --
    an expired copy still proves its sequence was issued) and, for a lane with no
    reference at all, by the FIRST head read (prime only, no candidate); a head is
    accepted only when its sequence is strictly NEWER than that reference, and it
    is stamped as delivered at the time of the read -- under-aged by at most the
    coordinator's tick plus the read interval, never by an unbounded delay; a head
    that stops advancing (coordinator dead, relays partitioned from it) can never
    end a hold. The copy is then validated by the same body as a delivered lease
    against the LOCAL plan / release / run (a relay can never substitute a
    different release). Transient errors (RPC, decode, schema, other plan,
    malformed sequence) never count as expiry: they leave the delivery lane's
    verdict in force. Only a valid, fresh document ends a hold; only a lease that
    is expired on every lane starts one. ``lease_lane`` names the lane that
    supplied it.

    TRUST (stated, not a fix): the delivery lane needs the coordinator's
    forced-command key; the relay lane inherits the promotion head store's write
    model -- run-gated, node-unauthenticated -- so any run participant that can
    put a promotion head could also put a lease head. The lane therefore extends
    the promotion store's write trust to the owner fence (the same participants
    can already redirect adoptions through intent heads).
    """
    def __init__(self, directory, *, distributed=False, lease_reader=None, env=None):
        from mesh.control.services.opening import legacy_writer_cutover
        legacy_writer_cutover(env=env)  # A1 I-05 / AT-21
        self.directory = Path(directory)
        self.plan = validate_plan(json.loads((self.directory / 'plan.json').read_text()))
        self.reason = 'waiting for required owners'
        # (assignment_digest, pending_digest) -> delivered document. The
        # coordinator delivers the document before the lease that names it, so
        # for one delivery interval the file on disk is newer than the lease;
        # the cached prior document keeps validating the standing lease.
        self._assignment_cache = {}
        self._init_lockstep(distributed)
        self._init_state(env=env, lease_reader=lease_reader)

    def _init_lockstep(self, distributed):
        """The dedicated gloo group (``distributed=True`` on a >1-rank box)."""
        self.group = None
        self.rank = 0
        self.world_size = 1
        if distributed:
            import torch.distributed as dist
            if dist.is_initialized() and dist.get_world_size() > 1:
                # Constructed once, on EVERY rank of the box before the training
                # loop (new_group is itself collective). Its sequence numbers are
                # never shared with the training / promotion / save-schedule groups.
                self.group = dist.new_group(backend='gloo')
                self.rank = int(dist.get_rank())
                self.world_size = int(dist.get_world_size())

    def _ensure_state(self):
        """A gate built without ``__init__`` (tests substitute ``check``) gets the
        single-process defaults on first use."""
        if not hasattr(self, 'telemetry'):
            self.group, self.rank, self.world_size = None, 0, 1
            self.plan = getattr(self, 'plan', {})
            self._assignment_cache = getattr(self, '_assignment_cache', {})
            self._init_state()

    def _init_state(self, *, env=None, lease_reader=None):
        env = os.environ if env is None else env
        # ---- relay-lane lease fallback (opt-in: a reader over the box's relay client) ----
        self.lease_reader = lease_reader if (lease_reader is not None and lease_relay_enabled(env)) else None
        self.lease_lane_state = 'on' if self.lease_reader is not None else 'off'
        self.lease_fetch_s = 10.0
        if self.lease_reader is not None:   # the key is read only by a gate that can read the relays
            raw = str(env.get(LEASE_FETCH_S_ENV, '')).strip()
            self.lease_fetch_s = float(raw) if raw else 10.0
            if not math.isfinite(self.lease_fetch_s) or self.lease_fetch_s <= 0:
                raise ValueError(f'{LEASE_FETCH_S_ENV} must be finite positive')
        self._lane = lease_lane_for(self.directory) if self.lease_reader is not None else None
        # ---- telemetry (rank 0 prints; every rank mirrors the broadcast verdict) ----
        self.lease_lane = ''
        self.lease_age_s = None
        self.lease_sequence = None
        self.in_while_held = False
        self.while_held_calls = 0
        self.telemetry = {'hold_count': 0, 'held_total_s': 0.0, 'last_held_s': 0.0, 'last_reason': '',
                          'relay_reason': ''}
        self._telemetry_at = -math.inf

    # ------------------------------------------------------------ lockstep
    def _broadcast_json(self, payload):
        """Rank 0's JSON verdict to every rank on the dedicated group (an int64
        length, then the bytes: two collectives, CPU tensors)."""
        import torch
        import torch.distributed as dist
        raw = json.dumps(payload, sort_keys=True).encode('utf-8') if self.rank == 0 else b''
        header = torch.tensor([len(raw)], dtype=torch.int64)
        dist.broadcast(header, src=0, group=self.group)
        length = int(header.item())
        buf = torch.zeros(max(length, 1), dtype=torch.uint8)
        if self.rank == 0 and length:
            buf[:length] = torch.frombuffer(bytearray(raw), dtype=torch.uint8)
        dist.broadcast(buf, src=0, group=self.group)
        return json.loads(bytes(buf[:length].numpy().tobytes()).decode('utf-8'))

    def _verdict(self, start, timeout_s, now):
        """ONE decision per poll: rank 0 checks the files and owns enter / stay /
        exit AND the timeout; followers never read the files, they receive the
        verdict (and mirror reason / lane / age for their own logs). A rank-0
        failure inside the check rides in the verdict (``fatal``) and is raised on
        every rank AFTER the broadcast, never before it: an exception before the
        broadcast would park the followers on the dedicated group until torch's
        default 30-minute timeout."""
        payload = None
        failure = None
        if self.rank == 0 or self.group is None:
            try:
                ready = self.check()
            except Exception as exc:  # noqa: BLE001 - coordinated: every rank raises together
                if self.group is None:
                    raise
                failure = exc
                self.reason = f'verdict failed: {type(exc).__name__}: {str(exc)[:200]}'
                payload = {'ready': False, 'reason': self.reason, 'timed_out': False, 'lane': '', 'age': None,
                           'sequence': None, 'fatal': f'{type(exc).__name__}: {str(exc)[:200]}'}
            else:
                payload = {'ready': bool(ready), 'reason': self.reason,
                           'timed_out': bool(not ready and timeout_s is not None and now - start >= timeout_s),
                           'lane': self.lease_lane, 'age': self.lease_age_s, 'sequence': self.lease_sequence}
        if self.group is not None:
            payload = self._broadcast_json(payload)
            if self.rank != 0:
                self.reason = str(payload['reason'])
                self.lease_lane = str(payload['lane'])
                self.lease_age_s = payload['age']
                self.lease_sequence = payload['sequence']
        if payload.get('fatal'):
            # rank 0 chains the original exception (its traceback is the postmortem)
            raise RuntimeError('start-line gate verdict failed on rank 0: ' + str(payload['fatal'])) from failure
        return bool(payload['ready']), bool(payload['timed_out'])

    # ---------------------------------------------------------- documents
    def _remember_assignment(self, document, cache):
        key = (document.get('assignment_digest'), document.get('pending_digest') or '')
        cache[key] = document
        while len(cache) > 4:
            del cache[next(iter(cache))]
        return key

    def _relay_assignment(self, wanted):
        """A relay-borne assignment document for ``wanted`` (lane on only)."""
        if self._lane is None:
            return None
        with self._lane.lock:
            return self._lane.assignments.get(wanted)

    def _relay_adopter_receipts(self, assignment_digest):
        if self._lane is None:
            return None
        with self._lane.lock:
            return self._lane.adopter_receipts.get(str(assignment_digest))

    def _adopter_receipts(self, lease):
        """The adopter receipts extension a lease names: the delivered file, else
        (lane on) the relay-borne copy of exactly that assignment digest."""
        def _checked(extension):
            if (not isinstance(extension, dict) or extension.get('schema') != ADOPTER_RECEIPTS_SCHEMA
                    or extension.get('plan_sha256') != digest(self.plan)
                    or extension.get('assignment_digest') != lease.get('assignment_digest')):
                raise ValueError('adopter receipts do not match the lease')
            return extension
        try:
            return _checked(json.loads((self.directory / ADOPTER_RECEIPTS_NAME).read_text()))
        except (OSError, ValueError) as exc:
            relay_copy = self._relay_adopter_receipts(lease.get('assignment_digest'))
            if relay_copy is None:
                raise
            try:
                return _checked(relay_copy)
            except ValueError:
                raise exc

    def _assignment_document(self, lease):
        wanted = (lease.get('assignment_digest'), lease.get('pending_digest') or '')
        try:
            document = json.loads((self.directory / ASSIGNMENT_DOC_NAME).read_text())
        except (OSError, ValueError):
            # Unreadable on disk: only the relay lane's copy of EXACTLY the wanted
            # document may stand in (lane on); otherwise the historical refusal.
            relay_copy = self._relay_assignment(wanted)
            if relay_copy is None:
                raise
            return relay_copy
        key = self._remember_assignment(document, self._assignment_cache)
        if key == wanted:
            return document
        cached = self._assignment_cache.get(wanted)
        if cached is None:
            cached = self._relay_assignment(wanted)
        if cached is None:
            raise ValueError('owner assignment document does not match the lease')
        return cached

    def expected_lease(self, release, lease):
        """Recompute the lease this process would accept for ``lease['sequence']``."""
        if lease.get('schema') == SCHEMA and 'assignment_digest' not in lease:
            return owner_lease(self.plan, release, sequence=lease['sequence'])
        if lease.get('schema') not in (LEASE_SCHEMA, LEASE_SCHEMA_JOINERS):
            raise ValueError('owner lease schema mismatch')
        document = self._assignment_document(lease)
        adopters = None
        if lease.get('adopter_receipts'):
            adopters = dict(self._adopter_receipts(lease)['receipts'])
        # The degraded declaration is the coordinator's decision; it is echoed
        # into the recomputation and validated there (only assignment-required
        # nodes, known states) -- the gate never judges liveness itself.
        return owner_lease(self.plan, release, sequence=lease['sequence'],
                           assignment=document, adopter_receipts=adopters,
                           declared_degraded=lease.get('declared_degraded') or None,
                           joiners=lease.get('joiner_roster') or None)

    def _validate(self, lease, now):
        """The historical check body for ONE lease document (any lane); raises
        ValueError/KeyError/TypeError/OSError with the refusal reason, returns
        the lease age."""
        release = json.loads((self.directory / 'release.json').read_text())
        run = json.loads((self.directory / 'run.json').read_text())
        if run != phase_document(release, 'run'):
            raise ValueError('run decision mismatch')
        expected = self.expected_lease(release, lease)
        if any(lease.get(key) != value for key, value in expected.items()):
            raise ValueError('owner lease identity mismatch')
        if (lease.get('joiner_roster_digest') != expected.get('joiner_roster_digest')
                or lease.get('joiner_roster') != expected.get('joiner_roster')):
            # I5: a roster row this box cannot validate against the sealed spare set (or a
            # digest that does not match the rows): refuse, never pick a side
            raise ValueError('owner lease joiner roster mismatch')
        if not expected['owners'] or release.get('plan_sha256') != digest(self.plan):
            raise ValueError('owner roster mismatch')
        age = now - float(lease['_received_monotonic'])
        if lease['_boot_id'] != boot_id() or not 0 <= age < expected['ttl_s']:
            raise ValueError('required-owner lease expired')
        # D3' prepare ack: the roster of the lease this box just validated rides its heartbeat
        note_roster_ack(expected.get('joiner_roster') or [], expected.get('joiner_roster_digest'))
        return age

    def check(self):
        from mesh.control.services.opening import legacy_writer_cutover
        legacy_writer_cutover()  # A1 I-05 / AT-21
        self._ensure_state()
        now = time.monotonic()
        disk, disk_error = None, None
        try:
            disk = json.loads((self.directory / 'owner_lease.json').read_text())
        except (OSError, ValueError) as exc:
            disk_error = exc
            # historical read order (release, run, lease): the first unreadable
            # document names the reason, byte for byte
            try:
                json.loads((self.directory / 'release.json').read_text())
                json.loads((self.directory / 'run.json').read_text())
            except (OSError, ValueError) as first:
                disk_error = first
        reasons = {}

        def accept(lane, lease, age):
            self.reason = ''
            self.lease_lane = lane
            self.lease_age_s = round(age, 3)
            self.lease_sequence = lease.get('sequence')
            self.accepted_at = now      # monotonic time of this acceptance (a home's roster ack binds to it)
            self.accepted_assignment_revision = lease.get('assignment_revision')
            return True

        # 1. the delivery lane (its verdict primes the relay lane's reference)
        if disk is not None:
            try:
                age = self._validate(disk, now)
            except (OSError, ValueError, KeyError, TypeError) as exc:
                reasons[LANE_DELIVERY] = str(exc)
                # expired (this boot or a previous one), or refused for a document the
                # delivery lane also failed to bring: a copy bound to this plan AND
                # release still proves its sequence was issued -> the lane's reference
                self._prime(disk, bound_only=True)
            else:
                self._prime(disk)
                # the delivery copy may still be late: keep the relay lane warm
                self._fetch_if_late(disk, now)
                return accept(LANE_DELIVERY, disk, age)
        # 2. the relay lane (a refused delivery copy shields nothing: read as if absent),
        #    then judge the standing candidate
        self._fetch_if_late(None, now)
        candidate = self._candidate()
        if candidate is not None:
            try:
                age = self._validate(candidate, now)
            except (OSError, ValueError, KeyError, TypeError) as exc:
                reasons[LANE_RELAY] = str(exc)
                # an invalid relay copy must not count as "young" and suppress the next read
                self._drop_candidate(candidate)
            else:
                return accept(LANE_RELAY, candidate, age)
        # The delivery lane's refusal is the genuine one (byte-identical to the
        # historical reason); the relay lane only ever ENDS a hold.
        self.reason = reasons.get(LANE_DELIVERY, str(disk_error) if disk_error is not None else 'owner lease unavailable')
        self.telemetry['relay_reason'] = reasons.get(LANE_RELAY, '')
        self.lease_lane = ''
        self.lease_age_s = None
        self.lease_sequence = None
        # D3' prepare ack: a process whose gate holds accepts NO lease right now -- its
        # joiner-roster acknowledgement is withdrawn until a lease validates again
        note_roster_ack([], None)
        return False

    # ------------------------------------------------------ relay lane
    def _candidate(self):
        if self._lane is None:
            return None
        with self._lane.lock:
            return self._lane.fetched

    def _fetch_if_late(self, disk, now):
        try:
            self._maybe_fetch(disk, now)
        except Exception as exc:  # noqa: BLE001 - the relay lane is never fatal (thread spawn at pids.max, boot id)
            self._record_fetch_failure(f'spawn: {type(exc).__name__}: {str(exc)[:120]}', reset_thread=True)

    def _prime(self, lease, *, bound_only=False):
        """Raise the lane's reference sequence from a delivery copy: a validated one,
        or (``bound_only``) one whose plan AND release hashes bind it to this launch
        (an expired copy, or one whose assignment document never arrived, still
        proves its sequence was issued; a copy of another plan/release never does)."""
        if self._lane is None:
            return
        try:
            sequence = int(lease.get('sequence', -1))
            if bound_only:
                release = json.loads((self.directory / 'release.json').read_text())
                if lease.get('plan_sha256') != digest(self.plan) or lease.get('release_sha256') != digest(release):
                    return
        except (OSError, TypeError, ValueError, AttributeError):
            return
        with self._lane.lock:
            self._lane.seen_sequence = max(self._lane.seen_sequence, sequence)

    def _drop_candidate(self, lease):
        if self._lane is None:
            return
        with self._lane.lock:
            if self._lane.fetched is lease:
                self._lane.fetched = None

    def _record_fetch_failure(self, error, *, reset_thread=False):
        if self._lane is None:
            return
        with self._lane.lock:
            self._lane.telemetry['fetch_failures'] += 1
            self._lane.telemetry['last_fetch_error'] = error
            if reset_thread:
                self._lane.thread = None

    def _maybe_fetch(self, disk, now):
        """Start ONE background relay read (per start-line directory, process-wide)
        when the delivery lane is late: the local copy (if any) is older than
        half its TTL (or predates this boot), no valid relay copy younger than
        half the TTL is held, no read is in flight and the last attempt is older
        than the rate limit."""
        lane = self._lane
        if lane is None or self.rank != 0 or not self.plan.get('launch_id'):
            return
        ttl = float(self.plan.get('owner_lease_s', 90))
        age = math.inf
        if disk is not None:
            try:
                if disk.get('_boot_id') == boot_id():
                    age = now - float(disk['_received_monotonic'])
            except (KeyError, TypeError, ValueError):
                age = math.inf
        if age < ttl / 2:
            return
        with lane.lock:
            candidate = lane.fetched
            if candidate is not None and now - float(candidate['_received_monotonic']) < ttl / 2:
                return
            if lane.thread is not None and lane.thread.is_alive():
                return
            if now - lane.last < self.lease_fetch_s:
                return
            lane.last = now
            lane.telemetry['fetch_attempts'] += 1
            thread = _mesh_threads.Thread(target=self._fetch_lease, daemon=True, name='start-line-lease-fetch',
                                          args=(lane,))
            lane.thread = thread
            thread.start()

    def _fetch_lease(self, lane):
        """Background: ONE ``lease_reader([key])`` (the box's promotion relay client
        unions every pinned relay); the head is decoded, bound to this plan and
        launch, and accepted only when its sequence is newer than anything this box
        has seen; it is stamped as delivered NOW on this box's monotonic clock and
        boot and validated later by ``check`` like any delivery."""
        launch_id = str(self.plan['launch_id'])
        key = lease_head_key(launch_id)
        issued = time.monotonic()
        try:
            answer = self.lease_reader([key]) or {}
            raw = answer.get(key) if isinstance(answer, dict) else None
            if not raw:
                raise ValueError('no lease head on the relays')
            record = json.loads(raw) if isinstance(raw, (str, bytes)) else raw
            if not isinstance(record, dict) or record.get('schema') != LEASE_HEAD_SCHEMA:
                raise ValueError('lease head schema mismatch')
            if record.get('plan_sha256') != digest(self.plan) or str(record.get('launch_id')) != launch_id:
                raise ValueError('lease head is for another plan')
            lease = record.get('lease')
            if not isinstance(lease, dict):
                raise ValueError('lease head carries no lease')
            sequence = int(record.get('sequence', -1))
            if sequence < 1 or sequence != int(lease.get('sequence', -1)):
                raise ValueError('lease head sequence malformed')
            assignment = record.get('assignment')
            if assignment is not None and not isinstance(assignment, dict):
                raise ValueError('lease head assignment malformed')
            adopters = record.get('adopter_receipts')
            if adopters is not None and not isinstance(adopters, dict):
                raise ValueError('lease head adopter receipts malformed')
            stamped = {k: v for k, v in lease.items() if not str(k).startswith('_')}
            stamped.update(_received_monotonic=issued, _boot_id=boot_id(), _lane=LANE_RELAY)
        except Exception as exc:  # noqa: BLE001 - transient: never an expiry, never fatal
            with lane.lock:
                lane.telemetry['fetch_failures'] += 1
                lane.telemetry['last_fetch_error'] = f'{type(exc).__name__}: {str(exc)[:120]}'
            return
        with lane.lock:
            lane.telemetry['last_fetch_sequence'] = sequence
            if lane.seen_sequence < 0:
                # no reference yet (fresh boot id, a joiner without a delivery): this
                # read only PRIMES the lane; a later, strictly newer head is the proof
                # the coordinator ticked during this process's life
                lane.seen_sequence = sequence
                lane.telemetry['fetch_primed'] += 1
                lane.telemetry['last_fetch_error'] = f'lease head sequence {sequence} primed the lane'
                return
            if sequence <= lane.seen_sequence:
                # the coordinator has not issued a newer lease than this box already
                # holds: a standing head can never rejuvenate a lease
                lane.telemetry['fetch_stale'] += 1
                lane.telemetry['last_fetch_error'] = f'lease head sequence {sequence} is not newer than {lane.seen_sequence}'
                return
            lane.seen_sequence = sequence
            lane.fetched = stamped
            if assignment is not None:
                self._remember_assignment(assignment, lane.assignments)
            if adopters is not None and lease.get('assignment_digest'):
                lane.adopter_receipts[str(lease['assignment_digest'])] = adopters
                while len(lane.adopter_receipts) > 4:
                    del lane.adopter_receipts[next(iter(lane.adopter_receipts))]
            lane.telemetry['fetch_ok'] += 1
            lane.telemetry['last_fetch_error'] = ''

    def join_fetch(self, timeout_s=40.0):
        """Tests / diagnostics: wait for an in-flight relay read to finish."""
        thread = self._lane.thread if self._lane is not None else None
        if thread is not None:
            thread.join(timeout_s)
        return thread is None or not thread.is_alive()

    # ----------------------------------------------------------- telemetry
    def telemetry_row(self):
        row = dict(self.telemetry)
        if self._lane is not None:
            with self._lane.lock:
                row.update(self._lane.telemetry)
        else:
            row.update(_NO_LANE_TELEMETRY)
        row.update(rank=int(self.rank), world_size=int(self.world_size), lease_lane=self.lease_lane,
                   lease_age_s=self.lease_age_s, lease_sequence=self.lease_sequence,
                   relay_lane_state=self.lease_lane_state, while_held_calls=int(self.while_held_calls),
                   reason=self.reason)
        return row

    def telemetry_line(self):
        return TELEMETRY_TOKEN + json.dumps(self.telemetry_row(), sort_keys=True)

    def wait(self, *, timeout_s=300, log=print, log_interval_s=60, while_held=None):
        """Wait for a valid owner lease without performing training work.

        ``timeout_s=None`` explicitly preserves the live model/optimizer while an
        owner is unavailable. It never grants permission based on elapsed time;
        only ``check()`` can end the hold. Finite timeouts remain useful for
        bounded startup qualification. Process termination remains operator-owned.

        ``while_held`` (optional, default None = historical behavior): a callable
        invoked once per poll interval while the gate is held, on the caller's
        thread, with the model idle. The trainer passes its promotion-trigger
        service here so a held learner can adopt a dead owner's block (the hold
        is waiting for exactly that promotion). The callback must bound its own
        work; any exception it raises is logged and swallowed so it can never
        end or corrupt the hold, and it never grants permission (only
        ``check()`` does).

        LOCKSTEP CONTRACT (``distributed=True``): the verdict of every poll is
        rank 0's, broadcast on the dedicated group before any rank acts on it,
        so ``while_held`` is invoked the SAME number of times on every rank, at
        the same poll, and every rank finishes it before the next verdict (its
        collectives on the training group, if any, therefore line up rank for
        rank: the promotion service broadcasts its own cadence decision for
        exactly this reason, and a rank-local early return before one of its
        collectives is forbidden). ``while_held_calls`` / ``in_while_held`` let
        a test wrapper prove both properties. A finite timeout is rank 0's
        decision too: every rank raises TimeoutError at the same poll.
        """
        if timeout_s is not None and (not math.isfinite(timeout_s) or timeout_s < 0):
            raise ValueError('owner gate timeout must be finite nonnegative or None')
        if not math.isfinite(log_interval_s) or log_interval_s <= 0:
            raise ValueError('owner gate log interval must be finite positive')
        self._ensure_state()
        start = time.monotonic()
        next_log = start
        held = False

        def emit(message):
            try:
                log(message)
            except OSError:
                # A full log filesystem must not destroy a healthy model held
                # safely in RAM. The lease fence and external monitor remain on.
                pass

        def telemetry(now):
            if self.rank == 0:
                self._telemetry_at = now
                emit(self.telemetry_line())

        while True:
            now = time.monotonic()
            ready, timed_out = self._verdict(start, timeout_s, now)
            if ready:
                break
            if not held:
                held = True
                self.telemetry['hold_count'] += 1
                self.telemetry['last_reason'] = self.reason
            elapsed = now - start
            if timed_out:
                raise TimeoutError('start-line required-owner gate: ' + self.reason)
            if now >= next_log:
                emit(f'[start-line-owner-hold] elapsed_s={elapsed:.1f} reason={self.reason}')
                telemetry(now)
                next_log = now + log_interval_s
            if while_held is not None:
                self.while_held_calls += 1
                self.in_while_held = True
                try:
                    while_held()
                except Exception as exc:  # noqa: BLE001 - the hold outlives any callback failure
                    emit(f'[start-line-owner-hold] while_held_error={type(exc).__name__}: {str(exc)[:200]}')
                finally:
                    self.in_while_held = False
            time.sleep(.25)
        if held:
            held_s = time.monotonic() - start
            self.telemetry['held_total_s'] += held_s
            self.telemetry['last_held_s'] = round(held_s, 3)
            # telemetry first: the resumed line stays the hold's last line (watchers anchor on it)
            telemetry(time.monotonic())
            emit(f'[start-line-owner-resumed] held_s={held_s:.1f} lane={self.lease_lane}')
        elif now - self._telemetry_at >= TELEMETRY_INTERVAL_S:
            telemetry(now)


def validate_environment(plan, node, *, phase="entry", member=None, amendments=None):
    """Check all sealed settings and already imported source origins together.

    Run before importing training backends and again after graph capture. Backend
    dependency paths must be declared before interpreter startup; this guard does
    not excuse any environment mutation performed during compilation.

    ``member``: an explicit member record (``{'required_env': {...}}``) for a
    late joiner outside ``plan['members']`` (module docstring); None = the plan
    member for ``node``, absent = refused, exactly as before.

    ``amendments``: a VERIFIED ``source_amendment.Ledger`` (or None). The
    running source hash must be the plan's sealed hash, or a hash an active
    amendment authorizes for exactly this node and role -- and the member
    row itself must have been rendered for that hash (a patched wrapper).
    An unverifiable ledger never reaches here: loading it raises.
    """
    if member is None:
        member = plan["members"].get(str(node))
    if member is None:
        raise RuntimeError("start-line node absent from plan")
    expected = dict(member.get("required_env", {}))
    expected.update(C24_RUN_ID=plan["run_id"], MESH_FLEET_GENERATION=plan["generation"],
                    MESH_START_LINE_SOURCE_SHA256=plan["source_sha256"])
    running = os.environ.get("MESH_START_LINE_SOURCE_SHA256", "")
    problems = []
    if running and running != plan["source_sha256"]:
        from mesh.runtime.source_amendment import authorized_source
        role = member.get("role") or (plan["members"].get(str(node)) or {}).get("role") or "learner"
        if authorized_source(plan, amendments, node, role, running):
            if dict(member.get("required_env", {})).get("MESH_START_LINE_SOURCE_SHA256") != running:
                problems.append("amendment:member_row_not_rendered_for_" + running[:12])
            expected["MESH_START_LINE_SOURCE_SHA256"] = running
        else:
            problems.append("amendment:unauthorized_source_" + running[:12])
    problems += [key for key, value in expected.items() if os.environ.get(key) != value]
    if "TVM_IMPORT_PYTHON_PATH" in os.environ:
        problems.append("TVM_IMPORT_PYTHON_PATH (unqualified override)")
    configured_px = expected.get("MESH_PX_DIR")
    if configured_px:
        px = Path(configured_px).resolve()
        root = px.parent
        if Path(__file__).resolve() != root / "mesh/runtime/start_line.py":
            problems.append("module:mesh.runtime.start_line")
        px_names = {path.stem for path in px.glob("*.py")}
        for name, module in tuple(sys.modules.items()):
            wanted = root / "mesh" if name == "mesh" or name.startswith("mesh.") else (
                px if name.split(".")[0] in px_names or name == "px" or name.startswith("px.") else None)
            if wanted is None or module is None:
                continue
            origin = getattr(module, "__file__", None)
            paths = [origin] if origin else list(getattr(module, "__path__", []))
            if not paths or any(not Path(path).resolve().is_relative_to(wanted) for path in paths):
                problems.append("module:" + name)
    if problems:
        raise RuntimeError("start-line resolved environment mismatch (" + phase + "): " +
                           ", ".join(sorted(set(problems))))


def wait_after_warmup(*, directory, node, rank, completed, graph_count, synchronize, log=print,
                      capabilities=None):
    """``capabilities`` (module docstring): the trainer's live capability block
    sealed into the readiness receipt; None = the historical receipt."""
    from mesh.control.services.opening import legacy_writer_cutover
    legacy_writer_cutover()  # A1 I-05 / AT-21
    directory = Path(directory)
    plan = validate_plan(json.loads((directory / "plan.json").read_text()))
    from mesh.runtime.source_amendment import Ledger
    validate_environment(plan, node, phase="post-warmup", amendments=Ledger.load_delivered(directory, plan))
    synchronize()
    receipt = ready_receipt(plan, node=node, rank=rank, completed=completed, graph_count=graph_count,
                            capabilities=capabilities)
    atomic_json(directory / f"ready-r{rank}.json", receipt)
    state = {'phase': 'ready', 'release_sha256': None}
    # Heartbeat continues after release. A restarted rank has a new incarnation
    # and cannot renew the old process's lease. Thread is daemon-owned by trainer.
    stop = threading.Event()
    _PRESENCE_STOPS.setdefault(str(directory), []).append(stop)
    def heartbeat():
        while not stop.is_set():
            try:
                progress = progress_of(directory)
                hold = hold_of(directory)
                atomic_json(directory / f'heartbeat-r{rank}.json', dict(
                    receipt, **state, heartbeat_monotonic=time.monotonic(), boot_id=boot_id(),
                    **({'completed_step': int(progress)} if progress is not None else {}),
                    **({'hold': hold} if hold is not None else {}),
                    **presence_extras()), durable=False)
            except OSError:
                return
            stop.wait(2)
    _mesh_threads.Thread(target=heartbeat, daemon=True, name='start-line-presence').start()
    started, logged = time.monotonic(), -60.0
    while True:
        if time.monotonic() - started > float(plan.get('participant_timeout_s', 2400)):
            raise TimeoutError("start-line timed out; no further optimizer steps permitted")
        if (directory / "abort.json").exists():
            abort = json.loads((directory / "abort.json").read_text())
            if abort.get("plan_sha256") == digest(plan):
                raise RuntimeError("start-line aborted by launch coordinator")
        release_path = directory / "release.json"
        if release_path.exists():
            release = json.loads(release_path.read_text())
            validate_release(plan, receipt, release)
            state.update(phase='armed', release_sha256=digest(release))
            for phase in ('commit', 'run'):
                path = directory / f'{phase}.json'
                if not path.exists():
                    break
                if json.loads(path.read_text()) != phase_document(release, phase):
                    raise ValueError(f'start-line conflicting {phase} decision')
                state['phase'] = 'committed' if phase == 'commit' else 'running'
            if state['phase'] == 'running' and LaunchGate(directory).check():
                log(f"start_line=released node={node} rank={rank} launch={plan['launch_id']}", flush=True)
                return release
        if time.monotonic() - started - logged >= 60:
            logged = time.monotonic() - started
            log(f"start_line={state['phase']} node={node} rank={rank} graphs={graph_count} waited_s={logged:.0f}", flush=True)
        time.sleep(.25)
