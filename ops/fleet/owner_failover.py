#!/usr/bin/env python3
"""Owner-loss supervision for the start-line coordinator.

Automatic, intervention-free owner FAILOVER and planned, cooperative owner HANDOFF,
both driven through the relay AssignmentStore (ACTIVE/PENDING ``OwnerAssignment``
records plus term-monotonic promotion heads at the assignment authority). The
supervisor never launches a trainer; the adopter trainer performs the live
promotion (``mesh.runtime.promotion_executor.run_promotion``) when the store names
it, and a COLD standby is booted by the existing pack ceremony
(``ops/20260827/adopt_slot.sh``).

Lease rule (every tick, ``OwnerSupervisor.tick``): the required owner set is the
plan's owner cohort minus slots RETIRED in the ACTIVE record, minus slots FENCED by
a PENDING retirement (``degraded_owners``; the relay already refuses the old
holder), plus adopters that became holders. Under ``failover`` survivors NEVER
stall for a dead or missing owner: the lease is issued on EVERY tick the
coordinator is healthy and the assignment fresh (or within its staleness bound);
an owner with no heartbeat enters ``degraded_owners`` from the FIRST missed tick
as the coordinator's declaration (``declared_degraded`` {node: suspect|evidence|
fenced}) and leaves ``required_owners`` while degraded -- its block freezes on
its own (expert-lane owner_absent_defer), the accepted degraded mode. Every tick
with unfenced degraded owners alarms ``owner_degraded_unfenced``; past
MESH_OWNER_FENCE_OVERDUE_AFTER_S it alarms ``owner_fence_overdue`` -- leases never
stop for it. Only a cohort with NO live required owner withholds the lease
(``all_owners_missing``: nothing could train). ``hold`` keeps today's behaviour
(no lease while any required owner is missing).

Failover phases per slot (receipts under ``<output>/failover/<slot>/<phase>.json``,
each replayable after a coordinator restart; the relay store is the truth the
machine re-derives its phase from):
  suspect   -> first missing required heartbeat (clock starts)
  evidence  -> POSITIVE evidence only: heartbeats missing > failover_after_s AND a
               read-only ssh probe finds no live trainer lineage for the node, or
               the host unreachable > unreachable_after_s, or the node STALLED
               (below): alive but making no progress while the fleet advances
  fenced    -> retire CAS PENDING at the relays at activation_step = the FINALITY
               step C (below); leases continue for survivors
  retired   -> retire ACTIVE (activated at C; the relay verifies the same finality)

Finality (R1, mesh/runtime/assignment_finality.py): fencing never waits for a
training checkpoint. ``_finality_step`` returns the best available certificate,
in priority order: (a) ``checkpoint`` -- the max finalized fleet-checkpoint step
on ALL live survivors' LATEST.json (parallel read-only probes, never only the
first three); (b) ``certificate`` -- an assignment-finality certificate built from
a QUORUM (majority of the other live holders) of the survivors' ``finality_attest``
heads (installed trunk publication versions per fragment + expert keyframe
frontier at a step S), digest-bound and published as ``assignment_finality:slot=S``
before the retire CAS; the relay accepts activation at S when it verifies it
against its OWN attestation heads and, for the adoption, the adopter's evidence
frontier; (c) ``genesis`` -- step 0 while the chain never activated past step 0
(relays recreate genesis from seed). Receipts (``fenced``, ``retired``, ``proposed``,
the intent head) record ``finality = {kind, step, ...}``. Step clocks are per box
(2026-09-20 r27/r28 deadlock): an attestation is stale against ITS node's own
heartbeat step, the relay's freshness rules run on each signer's own clock and
only for cited signers, and the adoption of a retired block is exempt
from them (the block is fenced since the retirement). A retire PENDING whose
certificate the relay refuses as no longer final is re-certified at the
survivors' current step and activated there (``_recertify_retire``,
``retire_certificate_refreshed``); the adoption activates at the certified step
recovered from relay heads (receipts are only local mirrors).
Refresh attempts are limited to once per 60 seconds per slot, and fenced history
retains the latest 64 receipts. ``fence_deferred_no_finality`` carries the last certificate
build refusal (``certificate=``) and the base activation step. The live promotion adopts
from the adopter's resident bank + relay heads; the certificate only fixes the
activation point and what a restore through a generation roll must reproduce
(runbook section 7).

Stalled owners (R2): a REQUIRED owner whose best progress signal -- heartbeat
``completed_step``, its ``finality_attest`` step, the relays' last accepted write
per lane (``relay_progress:node=N``: expert mail/state, contribute, trunk
envelope/offer, apply ack, bundle) -- is unchanged for >= MESH_OWNER_STALL_AFTER_S
while the fleet's median step (the OTHER live owners' heartbeat steps) advanced by
>= MESH_OWNER_STALL_STEPS is declared ``stalled`` (evidence kind, distinct from
``lineage_dead``/``unreachable``), fenced and adopted exactly like a death. A slow
but progressing owner never fences (every advance resets the clock). An owner in
an INTENTIONAL HOLD -- its fresh heartbeat carries a ``hold`` block (save barrier /
eval hold, mesh/runtime/start_line.hold_of) -- is never declared stalled while the
hold is younger than MESH_OWNER_HOLD_MAX_S on BOTH clocks (the box's monotonic
hold age and this supervisor's own first sighting since the last advance; a
re-entered hold cannot restart the bound); when the hold ends, the no-progress
clock restarts from the hold's last sighting so the first post-save step has the
full stall_after_s to land. An owner that goes SILENT while held (its heartbeat
files starve behind the save's disk writeback, start019 n11) keeps its last hold
on the supervisor's clock (``carried``) until the same bound: silent-but-alive is
never stalled inside a bounded save, while a dead lineage or an unreachable host
is still fenced through the liveness path. A hold older than the bound stops excusing the freeze
(``owner_hold_overrun``) and the plain rule applies. Saves take 2-16 minutes per
box today (2026-09-07), so the bound is an hour by default. With
MESH_OWNER_STALL_STOP=1 the coordinator, once the fence stands, sends the
start-line STOP verb (ops/fleet/start_line.py) with the ``fenced`` receipt: the
box refuses it unless the delivered ``owner_assignment.json`` proves the slot is
fenced/retired, then SIGTERMs (SIGKILL after MESH_OWNER_STOP_GRACE_S) exactly the
lineage rooted at (run, generation, node). A stalled node that resumes is refused
on every relay lane and self-demotes at its next trigger poll.
  adopter   -> adopter chosen by READINESS (2026-09-23 slot-14 RCA, F1): among warm
               learners with fresh presence (plan learners, flagged standby first, and
               -- opt-in D3 -- admitted joiners last), eligible when the trainer's
               expert-sync attestation passes (non-fleet-wide quarantined keys, EVL
               lag, completed_step lag vs the candidates' median), ranked by
               (every rank measured the block, standby, keys behind the relay head per rank, EVL lag,
               -completed_step, node); nobody eligible -> the best one plus
               ``adopter_pool_degraded``; never an owner; a cold ``plan['standby']``
               host last. The chosen adopter keeps the slot (``_adopter_verdict``)
               while its promotion_progress head changes, while no head exists yet
               for the minted term within adopter_install_timeout_s (F2: the absence
               of a head never reselects by itself), and through up to
               adopter_retry_attempts RETRYABLE aborts (F3); it is replaced on a dead
               presence (phase_timeout_s), a non-retryable abort, exhausted retries or
               a stall. A replaced adopter stays excluded for the life of the failover
               (F4); after adopter_max_reselections ``failover_livelock`` alarms and only
               a dead presence reselects; a fully walked pool re-admits the best live
               candidate once
  proposed  -> adoption PENDING (slot -> adopter, activation_step = C + margin)
  active    -> adoption ACTIVE; the adopter joins ``required_owners``
  done
Handoff (planned maintenance, ``start_line.py handoff``): the same chain preceded by
a cooperative drain -- the intent head names the holder and the target, the holder
acknowledges ``drained`` in the store, and only then is the block fenced. A drain
timeout aborts BEFORE the fence (old map untouched).

Store-level contract with the trainer side (mesh/runtime/promotion_trigger.py is
the reference; the relay AssignmentStore is the only channel):
  * Naming the adopter = writing head ``promotion_intent:slot=<S>`` (PutPromotionHeads,
    writer_term = the block's NEW term): {"schema": "promotion_intent:1", "mode":
    "failover"|"handoff", "pending_digest": <when known, else absent>,
    "checkpoint_slot": N, "adopter_node": A, "holder_node": H, "writer_term": T,
    "failure_proof": {"dead_node": H, "kind": "positive", "detail": <probe evidence>,
    "observed_step": S}, "requested_step": C}. Handoff: the same head with mode
    handoff and no failure_proof, written at request time (the holder drains on
    it). The ADOPTER proposes the PENDING itself with its bank evidence (its
    machine's CAS); this supervisor never waits for a PENDING before naming and
    reconciles whatever PENDING/ACTIVE appears. It proposes itself only with
    ``<output>/failover/<slot>/evidence_adoption.json`` present (or
    MESH_OWNER_FAILOVER_PROPOSE_WITHOUT_EVIDENCE=1 on drill relays).
  * Drain ack written by the HOLDER (handoff): head ``holder_drained:slot=<S>`` =
    {"schema": "holder_drained:1", "node": H, "slot": N, "step": S, "digest":
    <preview/pending digest>, "writer_term": T, "warm_state": {...},
    "masters_included": true}; bound on (slot, writer_term, node).
  * Higher-term retry written by a failed adopter: head ``promotion_retry:slot=<S>``
    = {"schema": "promotion_retry:1", "against_digest", "checkpoint_slot",
    "term_floor", "node", "step"}: this supervisor names ANOTHER adopter (never the
    same node for the same against_digest) with a fresh intent whose
    writer_term >= term_floor.
  The ``owner_transition`` phase records are LOCAL receipt files only.

Flags (env overrides ``plan['owner_loss']`` keys; defaults in parentheses):
  MESH_OWNER_LOSS_POLICY=failover|hold          (failover; hold = leases only, no
                                                 automatic fence/adoption)
  MESH_OWNER_FAILOVER_AFTER_S                   (3 x owner_lease_s)
  MESH_OWNER_UNREACHABLE_AFTER_S                (3 x owner_lease_s)
  MESH_OWNER_FENCE_OVERDUE_AFTER_S              (failover + unreachable bounds + 60:
                                                 a degraded owner still unfenced
                                                 alarms owner_fence_overdue)
  MESH_OWNER_ASSIGNMENT_STALE_AFTER_S           (10 x owner_lease_s: relays
                                                 unreachable longer => no lease)
  MESH_OWNER_HANDOFF_DRAIN_TIMEOUT_S            (600)
  MESH_OWNER_FAILOVER_ACTIVATION_MARGIN_STEPS   (0; adoption activation_step = C +
                                                 margin; >0 needs a later finalized
                                                 commit before activation)
  MESH_OWNER_FAILOVER_PROPOSE_WITHOUT_EVIDENCE  (0)
  MESH_START_LINE_RELAYS                        (from any member's required_env
                                                 MESH_BACKBONE_CSRDA_RELAYS; none =>
                                                 legacy schema-2 leases, no
                                                 assignment awareness)
  MESH_START_LINE_LEASE_SCHEMA=2|3              (3 when relays are known)
  MESH_OWNER_FAILOVER_CEREMONY                  (ops/20260827/adopt_slot.sh)
  MESH_OWNER_FAILOVER_PACK_SOURCE               (tracker)
  MESH_OWNER_FINALITY_SOURCES                   (checkpoint,certificate,genesis; the
                                                 coordinator's finality ladder --
                                                 "checkpoint" alone = the pre-R1 rule)
  MESH_OWNER_FINALITY_MAX_LAG_STEPS             (96; an attestation more than this
                                                 behind the fleet step is stale)
  MESH_OWNER_FINALITY_ATTEST_STALE_S            (1800; wall-clock bound used only
                                                 when no heartbeat carries a step)
  MESH_OWNER_PROBE_WORKERS                      (16; parallel survivor probes)
  MESH_OWNER_STALL_STEPS                        (24)
  MESH_OWNER_STALL_AFTER_S                      (600)
  MESH_OWNER_STALL_STOP                         (0; 1 = STOP a fenced stalled lineage)
  MESH_OWNER_HOLD_MAX_S                         (3600; an intentional hold (save/eval)
                                                 older than this no longer defers the
                                                 stall rule)
  MESH_OWNER_STOP_GRACE_S                       (20; SIGTERM -> SIGKILL bound)
  MESH_OWNER_STOP_ATTEMPTS                      (5; bounded STOP retries)
  MESH_OWNER_ADOPTER_INSTALL_TIMEOUT_S          (max(900, 5 x phase_timeout_s); first-progress
                                                 grace and progress-stall bound of an adopter)
  MESH_OWNER_ADOPTER_MAX_QUARANTINED_KEYS       (0; non-fleet-wide quarantined keys allowed)
  MESH_OWNER_ADOPTER_MAX_EVL_LAG_S              (600)
  MESH_OWNER_ADOPTER_MAX_STEP_LAG               (256; completed_step behind the candidates' median)
  MESH_OWNER_ADOPTER_RETRY_ATTEMPTS             (3; retryable aborts before reselection)
  MESH_OWNER_ADOPTER_MAX_RESELECTIONS           (8; then failover_livelock)
``<output>/failover/failover.pause`` pauses automation (leases continue, fences stand).
Alarms: ``MESH_COORDINATOR_ALARM reason=<stable> ...`` lines, mirrored to
``<output>/failover/alarms.log``.
Eligible adopter pool (R3, ops/fleet/adopter_pool.py, additive hook at the end of
``tick``): under a failover-profile plan (``plan['min_adopter_pool']``) the live pool
of adopter-eligible learners + reachable cold standby hosts is published as
``status['adopter_pool']`` and ``adopter_pool_exhausted`` alarms while it is below
the minimum.
"""
from __future__ import annotations

import json
import os
import secrets
import shlex
import statistics
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

from mesh.runtime.assignment_finality import (
    KIND_CERTIFICATE, KIND_CHECKPOINT, KIND_GENESIS, FinalityError, attest_key, build_certificate,
    activated_key, certificate_key, certificate_step_key, parse_sources, verify_certificate)
from mesh.runtime.start_line import (
    ADOPTER_RECEIPTS_NAME, ADOPTER_RECEIPTS_SCHEMA, ASSIGNMENT_DOC_NAME, JOINER_RECEIPTS_DOC_NAME, LEASE_SCHEMA, SCHEMA,
    adopter_receipt_document, assignment_document, assignment_identity, atomic_json, digest,
    joiner_ownership_enabled, live_roster, MAX_PENDING_CHAIN, owner_cohort, owner_lease, plan_roster)
from mesh.runtime.owner_assignment import OwnerAssignment, assignment_digest, identity_assignment, promote_block

POLICIES = ('failover', 'hold')
MODES = ('failover', 'handoff')
MODE_WITHDRAWN = 'withdrawn'   # a RETRACTED intent head (trainer contract: every trainer drops the candidate)
PAUSE_FILE = 'failover.pause'
HANDOFF_REQUEST = 'handoff_request.json'
LAST_GOOD = 'assignment_last_good.json'
ALARM_LOG = 'alarms.log'
PHASES = ('suspect', 'evidence', 'handoff_intent', 'drained', 'fenced', 'retired', 'adopter',
          'ceremony', 'proposed', 'active', 'done', 'aborted')
# A completed transition's receipts, archived (never deleted) before a slot starts its
# next one: the OLD handoff_intent/evidence FIRST and the TERMINAL receipts LAST (see
# _handoff_request and _rearm_completed_slot for the crash-ordering argument).
PREVIOUS_TRANSITION_RECEIPTS = ('handoff_intent', 'evidence', 'active', 'proposed', 'adopter', 'drained', 'fenced',
                                'retired', 'ceremony', 'aborted', 'done')
EVIDENCE_KINDS = ('lineage_dead', 'unreachable', 'stalled', 'adopter_failed_after_activation')
PROGRESS_DIR = 'progress'
DEFAULT_CEREMONY = 'ops/20260827/adopt_slot.sh'
DEFAULT_CHECKPOINT_ROOT = '/opt/parallax/outputs/p10b/fleet_checkpoint'


INTENT_SCHEMA = 'promotion_intent:1'
DRAINED_SCHEMA = 'holder_drained:1'
RETRY_SCHEMA = 'promotion_retry:1'
# Trainer contract (mesh/runtime/promotion_trigger.py): the adopter's live progress for
# one attempt (writer_term = the attempt's new block term) -- a started promotion worker
# keeps its adopter selection alive past phase_timeout_s (2026-09-23 slot-0 incident).
PROGRESS_SCHEMA = 'promotion_progress:1'
PROGRESS_TERMINAL_STAGES = ('aborted', 'failed_post_commit')
# F3 (2026-09-23 slot 14): an ``aborted`` progress head is NOT terminal when the abort is
# retryable -- the relay/receiver side was not ready (relay heads unreadable /
# DEADLINE_EXCEEDED, a receiver prepare in flight, an unknown CAS outcome, attestors not
# yet published): the adopter keeps the slot for up to ``adopter_retry_attempts`` attempts
# within ``adopter_install_timeout_s`` (the trainer retries at its next step). The trainer
# stamps ``retryable`` on the head; the code list covers heads without the stamp.
RETRYABLE_ABORT_CODES = ('reconcile_error', 'reconcile_pending', 'cas_rpc_failed', 'attestations',
                         'fence_incomplete', 'evidence_failed', 'hook_error', 'cas_lost', 'assignment_base_changed')
# Adopter verdicts (``_adopter_verdict``): KEEP the chosen adopter, or reselect.
ADOPTER_KEEP_VERDICTS = ('progressing', 'awaiting_first_progress', 'retrying')
# A candidate that REFUSED the slot (a non-retryable abort, retries exhausted) is never
# re-admitted within the failover; a soft verdict (stall, no first head, a proven death)
# may be re-admitted ONCE after the walk is exhausted. Past adopter_max_reselections only
# the hard verdicts and a proven death still reselect -- every reselection excludes a node
# of a finite pool at most twice, so term_floor growth is bounded by 2 x the pool.
ADOPTER_REFUSED_VERDICTS = ('aborted_terminal', 'retries_exhausted')
ADOPTER_SOFT_VERDICTS = ('stalled', 'no_progress')
# Per-transition scratch receipts: a NEW transition of the slot starts without them (the
# F4 exclusion ledger lives exactly for the life of one failover).
TRANSITION_SCRATCH_RECEIPTS = ('unavailable_adopters', 'adopter_progress', 'adopter_unreachable',
                               'adopter_absent', 'adopter_attempts', 'adopter_probe')
ADOPTER_FENCE_SCHEMA = 'adopter_fence:1'
# The completed drain's warm state a post-retirement (failover-style) handoff intent carries
# (trainer contract, mesh/runtime/promotion_trigger.py _warm_state_for): the escrow cids per
# key, the drain-time (base, scale, checksum) per key the adopter verifies, the drained digest
# and step for the record.
WARM_INTENT_KEYS = ('warm_state', 'warm_bank', 'warm_digest', 'warm_step')


def intent_head_key(slot):
    return f'promotion_intent:slot={int(slot)}'


def drained_head_key(slot):
    return f'holder_drained:slot={int(slot)}'


def retry_head_key(slot):
    return f'promotion_retry:slot={int(slot)}'


def progress_head_key(slot):
    return f'promotion_progress:slot={int(slot)}'


def _head(client, key):
    """One parsed promotion head or None (unreadable/absent/unparseable)."""
    try:
        raw = client.get_heads([key]).get(key)
    except Exception:  # noqa: BLE001 - the caller alarms on its own cadence
        return None
    if not raw:
        return None
    try:
        record = json.loads(raw)
    except ValueError:
        return None
    return record if isinstance(record, dict) else None


# Read-only lineage/commit probe executed on a box through the coordinator's ssh
# transport: live processes whose environment carries this plan's run, generation
# and node identity, plus the finalized fleet-checkpoint pointer.
PROBE = '''import json,sys,pathlib
p=json.load(sys.stdin);want={k:str(v) for k,v in p['lineage'].items()};alive=[]
for proc in pathlib.Path('/proc').glob('[0-9]*'):
 try:
  raw=(proc/'environ').read_bytes();stat=(proc/'stat').read_text().rsplit(')',1)[1].split()
 except OSError:continue
 if stat[0]=='Z':continue
 env=dict(e.split('=',1) for e in raw.decode('utf-8','replace').split('\\0') if '=' in e)
 if all(env.get(k)==v for k,v in want.items()):alive.append(int(proc.name))
latest={}
try:latest=json.loads(pathlib.Path(p['checkpoint_root'],'LATEST.json').read_text())
except (OSError,ValueError):latest={}
wave=(latest.get('snapshot_wave') or {}).get('release') or {}
captures={str(row['identity']):int(row['payload']['local_completed_step']) for row in (latest.get('snapshot_wave') or {}).get('capture_receipts',[])}
print(json.dumps({'lineage_pids':alive,'latest_step':int(latest.get('completed_step',0) or 0),'commit_slots':latest.get('commit_slots'),'checkpoint_wave':({'run_id':wave.get('run_id'),'generation':wave.get('generation'),'wave_id':latest.get('wave_id'),'final_cid':latest.get('final_cid'),'phase':wave.get('phase'),'owner_steps':captures} if wave else None)}))
'''


def _env_or(settings, env, key, env_name, default):
    raw = env.get(env_name)
    if raw is None or raw == '':
        raw = settings.get(key, default)
    return raw


SEALED_MODULUS_ENV = 'MESH_FEDERATED_RELORA_OWNER_MODULUS'


def sealed_owner_modulus(plan):
    """The owner modulus sealed in the members' wrappers (every trainer and relay
    refuse an assignment whose owner_modulus differs from it: federated_relora_
    controller.set_owner_assignment). None when no member seals it (legacy
    plans); a ValueError when the members disagree among themselves."""
    sealed = {}
    for node, member in plan['members'].items():
        raw = str(member.get('required_env', {}).get(SEALED_MODULUS_ENV, '') or '').strip()
        if raw:
            sealed[str(node)] = int(raw)
    if not sealed:
        return None
    if len(set(sealed.values())) != 1:
        raise ValueError(f'members disagree on the sealed {SEALED_MODULUS_ENV}: {sealed}')
    return next(iter(sealed.values()))


def bound_owner_modulus(plan, *, owners, span, settings):
    """The coordinator's modulus, BOUND to the sealed one (GPU drill D 2026-09-12,
    finding 9.1 #3): ``len(owners) x node_span`` is what the genesis identity
    assignment implies, and the trainers refuse any ACTIVE record whose modulus
    differs from the sealed env -- the first promotion then fails on EVERY box
    and the coordinated fatal verdict takes the survivors down. Refuse at plan
    load instead: derived, sealed and an explicit owner_loss.owner_modulus must
    all agree."""
    derived = len(owners) * int(span)
    sealed = sealed_owner_modulus(plan)
    if sealed is not None and sealed != derived:
        raise ValueError(
            f'sealed {SEALED_MODULUS_ENV}={sealed} != len(owners) x node_span = '
            f'{len(owners)} x {span} = {derived}; the roster (owner count, ranks per owner) '
            'does not match the modulus the trainers and relays were sealed with -- '
            'fix the roster or re-seal the launch, never run the coordinator against it')
    configured = settings.get('owner_modulus')
    if configured is not None and int(configured) != derived:
        raise ValueError(
            f'owner_loss.owner_modulus={int(configured)} != len(owners) x node_span = '
            f'{len(owners)} x {span} = {derived}' + (f' (sealed {sealed})' if sealed is not None else ''))
    return derived


def relays_from_members(plan):
    """Relay endpoints sealed in the wrappers (MESH_BACKBONE_CSRDA_RELAYS: name=host:port,...).

    When a member seals MESH_BACKBONE_RELAY_IDS, the return values are relay ids,
    not dial addresses, in pin order. [DECISION] Pin order, not a re-sort: the
    coordinator shows the sealed order. Committer election sorts on its own.
    Callers that dial must resolve an authenticated service endpoint for each
    id before opening a channel.
    """
    for member in plan['members'].values():
        env = member.get('required_env', {})
        raw_ids = str(env.get('MESH_BACKBONE_RELAY_IDS', '') or '').strip()
        if raw_ids:
            from mesh.runtime.trunk_home_map import parse_relay_id_pin

            try:
                rows = parse_relay_id_pin(raw_ids)
            except ValueError as exc:
                raise ValueError(str(exc)) from exc
            return [row['relay_id'] for row in rows]
        raw = str(env.get('MESH_BACKBONE_CSRDA_RELAYS', '') or '')
        if raw:
            out = []
            for item in raw.split(','):
                item = item.strip()
                if item:
                    out.append(item.split('=', 1)[1] if '=' in item else item)
            return out
    return []


@dataclass
class FailoverConfig:
    policy: str = 'failover'
    relays: tuple = ()
    run_id: str = ''
    generation: str = ''
    lease_schema: int = LEASE_SCHEMA
    phase_timeout_s: float = 120.
    failover_after_s: float = 270.
    unreachable_after_s: float = 270.
    fence_overdue_after_s: float = 600.
    assignment_stale_after_s: float = 900.
    handoff_drain_timeout_s: float = 600.
    # A chosen adopter whose promotion_progress head keeps changing is never reselected
    # before this long without a change (an adoption of 256 keys outlives phase_timeout_s).
    adopter_install_timeout_s: float = 900.
    # F1 readiness gates (mesh/runtime/failover_profile.adopter_candidates)
    adopter_max_quarantined_keys: int = 0
    adopter_max_evl_lag_s: float = 600.
    adopter_max_step_lag: int = 256
    # F3: retryable aborts an adopter may take before it is reselected
    adopter_retry_attempts: int = 3
    # F1: how long the FIRST choice waits for a box whose every rank measured the retired
    # block (the trainers start measuring at their first poll after the retirement)
    adopter_measure_wait_s: float = 300.
    # F4: reselections of one failover before failover_livelock (then only a dead
    # presence reselects; the walk over excluded candidates restarts once exhausted)
    adopter_max_reselections: int = 8
    activation_margin_steps: int = 0
    propose_without_evidence: bool = False
    checkpoint_root: str = DEFAULT_CHECKPOINT_ROOT
    node_span: int = 8
    owner_modulus: int = 0
    node_layout: dict = field(default_factory=dict)
    ceremony_script: str = DEFAULT_CEREMONY
    pack_source: str = 'tracker'
    finality_sources: tuple = (KIND_CHECKPOINT, KIND_CERTIFICATE, KIND_GENESIS)
    finality_max_lag_steps: int = 96
    finality_attest_stale_s: float = 1800.
    probe_workers: int = 16
    stall_steps: int = 24
    stall_after_s: float = 600.
    stall_stop: bool = False
    hold_max_s: float = 3600.
    stop_grace_s: float = 20.
    stop_attempts: int = 5

    def __post_init__(self):
        if KIND_CERTIFICATE in self.finality_sources and self.activation_margin_steps != 0:
            raise ValueError('activation_margin_steps must be zero when certificate finality is enabled')

    @classmethod
    def from_plan(cls, plan, env=None):
        env = os.environ if env is None else env
        settings = dict(plan.get('owner_loss') or {})
        ttl = float(plan.get('owner_lease_s', 90))
        policy = str(_env_or(settings, env, 'policy', 'MESH_OWNER_LOSS_POLICY', 'failover')).strip().lower()
        if policy not in POLICIES:
            raise ValueError('MESH_OWNER_LOSS_POLICY must be failover or hold')
        relays = _env_or(settings, env, 'relays', 'MESH_START_LINE_RELAYS', '')
        if isinstance(relays, str):
            relays = [r.strip() for r in relays.split(',') if r.strip()]
        relays = list(relays) or relays_from_members(plan)
        run_id, generation = assignment_identity(plan)
        owners = [m for m in plan['members'].values() if m['role'] == 'owner']
        span = int(settings.get('node_span', max(int(m['ranks']) for m in owners)))
        layout = {}
        for member in plan['members'].values():
            raw = member.get('required_env', {}).get('MESH_OWNER_NODE_COMPOSER_MAP')
            if raw:
                layout = {int(k): int(v) for k, v in json.loads(raw).items()}
                break
        if not layout:
            layout = {int(n): int(n) * span for n in plan_roster(plan)}
        root = ''
        for member in plan['members'].values():
            root = str(member.get('required_env', {}).get('MESH_FLEET_CHECKPOINT_ROOT', '') or '')
            if root:
                break
        schema = int(_env_or(settings, env, 'lease_schema', 'MESH_START_LINE_LEASE_SCHEMA',
                             LEASE_SCHEMA if relays else SCHEMA))
        if schema not in (SCHEMA, LEASE_SCHEMA):
            raise ValueError('MESH_START_LINE_LEASE_SCHEMA must be 2 or 3')
        failover_after_s = float(_env_or(settings, env, 'failover_after_s', 'MESH_OWNER_FAILOVER_AFTER_S', 3 * ttl))
        unreachable_after_s = float(_env_or(settings, env, 'unreachable_after_s', 'MESH_OWNER_UNREACHABLE_AFTER_S', 3 * ttl))
        return cls(
            policy=policy, relays=tuple(relays), run_id=run_id, generation=generation, lease_schema=schema,
            phase_timeout_s=max(1., float(settings.get('phase_timeout_s', 120.))),
            failover_after_s=failover_after_s, unreachable_after_s=unreachable_after_s,
            fence_overdue_after_s=float(_env_or(settings, env, 'fence_overdue_after_s', 'MESH_OWNER_FENCE_OVERDUE_AFTER_S',
                                                failover_after_s + unreachable_after_s + 60.)),
            assignment_stale_after_s=float(_env_or(settings, env, 'assignment_stale_after_s', 'MESH_OWNER_ASSIGNMENT_STALE_AFTER_S', 10 * ttl)),
            handoff_drain_timeout_s=float(_env_or(settings, env, 'handoff_drain_timeout_s', 'MESH_OWNER_HANDOFF_DRAIN_TIMEOUT_S', 600)),
            adopter_install_timeout_s=float(_env_or(
                settings, env, 'adopter_install_timeout_s', 'MESH_OWNER_ADOPTER_INSTALL_TIMEOUT_S',
                max(900., 5. * max(1., float(settings.get('phase_timeout_s', 120.)))))),
            adopter_max_quarantined_keys=int(_env_or(settings, env, 'adopter_max_quarantined_keys',
                                                     'MESH_OWNER_ADOPTER_MAX_QUARANTINED_KEYS', 0)),
            adopter_max_evl_lag_s=float(_env_or(settings, env, 'adopter_max_evl_lag_s', 'MESH_OWNER_ADOPTER_MAX_EVL_LAG_S', 600)),
            adopter_max_step_lag=int(_env_or(settings, env, 'adopter_max_step_lag', 'MESH_OWNER_ADOPTER_MAX_STEP_LAG', 256)),
            adopter_measure_wait_s=float(_env_or(settings, env, 'adopter_measure_wait_s',
                                                 'MESH_OWNER_ADOPTER_MEASURE_WAIT_S', 300)),
            adopter_retry_attempts=max(0, int(_env_or(settings, env, 'adopter_retry_attempts',
                                                      'MESH_OWNER_ADOPTER_RETRY_ATTEMPTS', 3))),
            adopter_max_reselections=max(1, int(_env_or(settings, env, 'adopter_max_reselections',
                                                         'MESH_OWNER_ADOPTER_MAX_RESELECTIONS', 8))),
            activation_margin_steps=int(_env_or(settings, env, 'activation_margin_steps', 'MESH_OWNER_FAILOVER_ACTIVATION_MARGIN_STEPS', 0)),
            propose_without_evidence=str(_env_or(settings, env, 'propose_without_evidence', 'MESH_OWNER_FAILOVER_PROPOSE_WITHOUT_EVIDENCE', '0')) in ('1', 'True', 'true'),
            checkpoint_root=str(_env_or(settings, env, 'checkpoint_root', 'MESH_FLEET_CHECKPOINT_ROOT', root or DEFAULT_CHECKPOINT_ROOT)),
            node_span=span, owner_modulus=bound_owner_modulus(plan, owners=owners, span=span, settings=settings),
            node_layout=layout,
            ceremony_script=str(_env_or(settings, env, 'ceremony_script', 'MESH_OWNER_FAILOVER_CEREMONY', DEFAULT_CEREMONY)),
            pack_source=str(_env_or(settings, env, 'pack_source', 'MESH_OWNER_FAILOVER_PACK_SOURCE', 'tracker')),
            finality_sources=parse_sources(str(_env_or(settings, env, 'finality_sources', 'MESH_OWNER_FINALITY_SOURCES', ''))
                                           or None),
            finality_max_lag_steps=int(_env_or(settings, env, 'finality_max_lag_steps', 'MESH_OWNER_FINALITY_MAX_LAG_STEPS', 96)),
            finality_attest_stale_s=float(_env_or(settings, env, 'finality_attest_stale_s', 'MESH_OWNER_FINALITY_ATTEST_STALE_S', 1800)),
            probe_workers=max(1, int(_env_or(settings, env, 'probe_workers', 'MESH_OWNER_PROBE_WORKERS', 16))),
            stall_steps=int(_env_or(settings, env, 'stall_steps', 'MESH_OWNER_STALL_STEPS', 24)),
            stall_after_s=float(_env_or(settings, env, 'stall_after_s', 'MESH_OWNER_STALL_AFTER_S', 600)),
            stall_stop=str(_env_or(settings, env, 'stall_stop', 'MESH_OWNER_STALL_STOP', '0')) in ('1', 'True', 'true'),
            hold_max_s=float(_env_or(settings, env, 'hold_max_s', 'MESH_OWNER_HOLD_MAX_S', 3600)),
            stop_grace_s=float(_env_or(settings, env, 'stop_grace_s', 'MESH_OWNER_STOP_GRACE_S', 20)),
            stop_attempts=int(_env_or(settings, env, 'stop_attempts', 'MESH_OWNER_STOP_ATTEMPTS', 5)),
        )


class RelayAssignmentClient:
    """Assignment authority operations over any pinned relay (writes forward to the
    single durable authority server-side). Fails when no relay answers."""

    def __init__(self, run_id, relays, *, timeout_s=15.):
        from mesh.control.services import require_static_authority
        require_static_authority()  # A1 I-05 / AT-21
        if not relays:
            raise ValueError('assignment client needs >=1 relay endpoint')
        self.run_id = str(run_id)
        self.relays = list(relays)
        self.timeout_s = float(timeout_s)
        self._channels = {}

    def _stub(self, relay):
        import grpc
        from mesh.runtime.backbone import backbone_pb2_grpc as pbg
        if relay not in self._channels:
            self._channels[relay] = grpc.insecure_channel(relay)
        return pbg.BackboneStub(self._channels[relay])

    def _first(self, function):
        error = None
        for relay in self.relays:
            try:
                return function(self._stub(relay))
            except Exception as exc:  # noqa: BLE001 - try the next relay
                error = exc
        raise RuntimeError(f'no relay answered: {error!r}')

    def read(self):
        from mesh.runtime.promotion_relay import read_assignment_state
        return self._first(lambda stub: read_assignment_state(stub, self.run_id, timeout_s=self.timeout_s))

    def propose_retire(self, *, slot, activation_step, generation, owner_modulus, node_span):
        from mesh.runtime.promotion_relay import propose_block_retirement
        return self._first(lambda stub: propose_block_retirement(
            stub, self.run_id, checkpoint_slot=int(slot), activation_step=int(activation_step),
            generation=generation, owner_modulus=int(owner_modulus), node_span=int(node_span),
            timeout_s=self.timeout_s))

    def propose_adopt(self, *, slot, node, activation_step, evidence, node_layout, generation, owner_modulus, node_span,
                      retry_pending=False, term_floor=0):
        from mesh.runtime.promotion_relay import propose_block_adoption
        return self._first(lambda stub: propose_block_adoption(
            stub, self.run_id, checkpoint_slot=int(slot), new_physical_node=int(node),
            activation_step=int(activation_step), generation=generation, owner_modulus=int(owner_modulus),
            node_span=int(node_span), node_layout=dict(node_layout), evidence=evidence, timeout_s=self.timeout_s,
            retry_pending=bool(retry_pending), term_floor=int(term_floor)))

    def activate(self, *, digest, at_step):
        from mesh.runtime.promotion_relay import activate_adoption
        return self._first(lambda stub: activate_adoption(stub, self.run_id, digest=str(digest), at_step=int(at_step),
                                                           timeout_s=self.timeout_s))

    def _first_parallel(self, function, timeout_s):
        """The first relay that answers, all relays dialed at once (a hung relay costs
        ``timeout_s``, not ``timeout_s`` per relay); fails when none answers."""
        from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
        error = None
        pool = ThreadPoolExecutor(max_workers=len(self.relays), thread_name_prefix='lease-head-put')
        try:
            pending = {pool.submit(function, self._stub(relay), timeout_s) for relay in self.relays}
            while pending:
                done, pending = wait(pending, timeout=timeout_s + 1.0, return_when=FIRST_COMPLETED)
                if not done:
                    break
                for future in done:
                    try:
                        return future.result()
                    except Exception as exc:  # noqa: BLE001 - try the others
                        error = exc
        finally:
            pool.shutdown(wait=False)   # a hung relay's call finishes on its own gRPC deadline
        raise RuntimeError(f'no relay answered: {error!r}')

    def put_head(self, key, record, *, timeout_s=None):
        from mesh.runtime.backbone import backbone_pb2 as pb
        record_json = json.dumps(record, sort_keys=True)

        def call(stub, timeout):
            state = stub.PutPromotionHeads(pb.PromotionHeadPut(
                run_id=self.run_id, items=[pb.PromotionHeadItem(key=str(key), record_json=record_json)]),
                timeout=timeout)
            return {it.key: it.record_json for it in state.items}
        if timeout_s is None:
            return self._first(lambda stub: call(stub, self.timeout_s))
        return self._first_parallel(call, float(timeout_s))

    def get_heads(self, keys):
        from mesh.runtime.backbone import backbone_pb2 as pb

        def call(stub):
            state = stub.GetPromotionHeads(pb.PromotionHeadQuery(run_id=self.run_id, keys=list(keys)),
                                           timeout=self.timeout_s)
            return {it.key: it.record_json for it in state.items}
        return self._first(call)

    def get_heads_all(self, keys):
        """{relay: {key: record_json}} from EVERY relay that answers (the
        synthesized ``relay_progress`` heads are per-relay observations)."""
        from mesh.runtime.backbone import backbone_pb2 as pb
        out = {}
        for relay in self.relays:
            try:
                state = self._stub(relay).GetPromotionHeads(
                    pb.PromotionHeadQuery(run_id=self.run_id, keys=list(keys)), timeout=self.timeout_s)
                out[relay] = {it.key: it.record_json for it in state.items}
            except Exception:  # noqa: BLE001 - a silent relay contributes nothing
                continue
        return out

    def withdraw_pending(self, *, digest, directive, reason='burned_pending_standing'):
        """WITHDRAW a burned PENDING at the authority, then spread the (idempotent)
        withdrawal through EVERY relay: a mirror's monotonic install keeps a newer
        local PENDING on purpose, so only a withdrawal applied on each relay
        clears its replica. Returns the authority's decision plus ``spread``
        {relay: withdrawn|error}."""
        from mesh.runtime.promotion_relay import withdraw_pending_assignment
        first = self._first(lambda stub: withdraw_pending_assignment(
            stub, self.run_id, digest=str(digest), directive=dict(directive), reason=reason,
            requested_by='coordinator', timeout_s=self.timeout_s))
        spread = {}
        if first.get('withdrawn'):
            for relay in self.relays:
                try:
                    spread[relay] = bool(withdraw_pending_assignment(
                        self._stub(relay), self.run_id, digest=str(digest), directive=dict(directive), reason=reason,
                        requested_by='coordinator', timeout_s=self.timeout_s).get('withdrawn'))
                except Exception as exc:  # noqa: BLE001 - the authority decided; a silent mirror is retried next tick
                    spread[relay] = f'error:{exc!r}'[:160]
        return dict(first, spread=spread)

    def fence_withdraw(self, *, digest, slot, node, term_floor, proof, reason='adopter_dead'):
        """FENCE + WITHDRAW a dead adopter's PENDING without a trainer directive
        (``assignment_resolve:1`` with an ``adopter_fence:1`` abandonment): the
        authority withdraws ``digest`` iff it is still the standing PENDING, in one
        store transaction (a late activation is refused afterwards; an activation
        that won first is reported ``landed``), records ``term_floor`` as the block's
        withdrawal floor and writes ``adopter_fence:slot=S``. Then spread through
        EVERY relay (a mirror burns its replica when the authority answers burned).
        Returns {status, withdrawn, landed, spread}."""
        from mesh.runtime.promotion_relay import resolve_assignment
        directive = {'schema': ADOPTER_FENCE_SCHEMA, 'against_digest': str(digest), 'checkpoint_slot': int(slot),
                     'node': int(node), 'term_floor': int(term_floor), 'proof': dict(proof or {}),
                     'reason': str(reason)[:120], 'requested_by': 'coordinator'}
        first = self._first(lambda stub: resolve_assignment(
            stub, self.run_id, digest=str(digest), abandon=directive, requested_by='coordinator',
            timeout_s=self.timeout_s))
        status = str(first.get('status', ''))
        out = {'status': status, 'withdrawn': status == 'burned', 'landed': status in ('active', 'superseded_active'),
               'abandoned': bool(first.get('abandoned')), 'record': first, 'spread': {}}
        if out['withdrawn']:
            for relay in self.relays:
                try:
                    answer = resolve_assignment(self._stub(relay), self.run_id, digest=str(digest),
                                                requested_by='coordinator', timeout_s=self.timeout_s)
                    out['spread'][relay] = str(answer.get('status', '')) == 'burned'
                except Exception as exc:  # noqa: BLE001 - replayed next tick
                    out['spread'][relay] = f'error:{exc!r}'[:160]
        return out

    def mirror(self):
        """Best-effort fence spread: replay the standing state through every relay."""
        from mesh.runtime.promotion_relay import mirror_assignment_state
        out = {}
        for relay in self.relays:
            try:
                out[relay] = mirror_assignment_state(self._stub(relay), self.run_id, timeout_s=self.timeout_s)
            except Exception as exc:  # noqa: BLE001
                out[relay] = f'error:{exc!r}'[:160]
        return out


def default_ceremony(context):
    """Boot a COLD standby adopter through the pack ceremony (detached, bounded by its
    own waits). Returns the receipt to persist; never raises past the alarm."""
    slot, adopter, evidence = context['slot'], context['adopter'], context.get('evidence_json')
    log = Path(context['log'])
    env = dict(os.environ, ADOPT_SKIP_RETIRE='1', ADOPT_RUN_ID=context['run_id'],
               ADOPT_DEATH_EVIDENCE=context['death_evidence'], ADOPT_PACK_SOURCE=context['pack_source'])
    if evidence:
        env['ADOPT_EVIDENCE_JSON'] = str(evidence)
    command = ['bash', context['script'], str(slot), str(adopter)]
    with log.open('ab') as out:
        process = subprocess.Popen(command, env=env, stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT,
                                   start_new_session=True)
    return {'pid': process.pid, 'command': ' '.join(shlex.quote(c) for c in command), 'log': str(log)}


RECERTIFY_EVERY_S = 60.
FENCED_HISTORY_LIMIT = 64


class SlotState:
    """Durable per-slot receipts. Phase receipts are immutable once written; a
    different value for the same phase is archived to ``<phase>.history.jsonl``."""

    def __init__(self, root, slot):
        self.slot = int(slot)
        self.dir = Path(root) / str(self.slot)

    def read(self, phase):
        path = self.dir / f'{phase}.json'
        if not path.exists():
            return None
        return json.loads(path.read_text())

    def has(self, phase):
        return (self.dir / f'{phase}.json').exists()

    def write(self, phase, value, *, mutable=False):
        """Durable phase receipt. ``mutable`` state (suspect clock, head mirror)
        is overwritten in place; a receipt that changes is archived first."""
        current = self.read(phase)
        if current == value:
            return False
        if current is not None and not mutable:
            self._archive_receipt(phase, current)
        atomic_json(self.dir / f'{phase}.json', value)
        return True

    def _archive_receipt(self, phase, current):
        path = self.dir / f'{phase}.history.jsonl'
        if phase == 'fenced':
            # Bound refresh history and archives across successive failovers.
            from collections import deque
            lines = deque(maxlen=FENCED_HISTORY_LIMIT)
            if path.exists():
                with path.open() as source:
                    lines.extend(source)
            lines.append(json.dumps(current, sort_keys=True) + '\n')
            path.write_text(''.join(lines))
        else:
            with path.open('a') as out:
                out.write(json.dumps(current, sort_keys=True) + '\n')

    def record(self, phase, value):
        """Write-once observation receipt: the first observer's view stands."""
        if self.has(phase):
            return False
        atomic_json(self.dir / f'{phase}.json', value)
        return True

    def clear(self, phase):
        path = self.dir / f'{phase}.json'
        if path.exists():
            path.unlink()

    def archive(self, phase):
        """Move a phase receipt into ``<phase>.history.jsonl`` (a new transition of the
        slot starts with no stale terminal receipt; nothing is ever deleted)."""
        current = self.read(phase)
        if current is None:
            return False
        self._archive_receipt(phase, current)
        (self.dir / f'{phase}.json').unlink()
        return True

    def in_flight(self):
        return self.dir.is_dir() and not self.has('done') and not self.has('aborted') and (
            self.has('handoff_intent') or self.has('evidence') or self.has('fenced'))

    def mode(self):
        for phase in ('handoff_intent', 'evidence', 'suspect', 'fenced'):
            value = self.read(phase)
            if value and value.get('mode') in MODES:
                return value['mode']
        return 'failover'

    def node(self):
        for phase in ('handoff_intent', 'evidence', 'suspect', 'fenced'):
            value = self.read(phase)
            if value and 'node' in value:
                return int(value['node'])
            if value and 'from_node' in value:
                return int(value['from_node'])
        return None


def request_handoff(output, plan, *, slot, to_node, reason='maintenance', now=None, allow_vacated_owner=False):
    """Durably request a planned handoff; refused while one is in flight for the slot.

    ``allow_vacated_owner`` (WP E hand-back): a plan OWNER may be the target when
    it no longer holds a block (it re-entered the join door as a learner after
    its own handoff); the supervisor still validates the target against the LIVE
    cohort (never a required/degraded holder, fresh join receipts) on its tick."""
    output = Path(output)
    roster = plan_roster(plan)
    if str(to_node) not in roster or (roster[str(to_node)]['role'] == 'owner' and not allow_vacated_owner):
        raise ValueError('handoff target must be a non-owner roster member')
    state = SlotState(output / 'failover', slot)
    if state.in_flight():
        raise RuntimeError(f'a transition for slot {int(slot)} is already in flight')
    path = output / 'failover' / HANDOFF_REQUEST
    if path.exists():
        raise RuntimeError('a handoff request is already pending: ' + str(path))
    request = {'slot': int(slot), 'to_node': int(to_node), 'reason': str(reason),
               'nonce': secrets.token_hex(8), 'requested_at': float(time.time() if now is None else now)}
    atomic_json(path, request)
    return request


class OwnerSupervisor:
    """One coordinator supervision loop body (``tick``) with injectable transports.

    ``collect(plan)`` / ``put(plan, name, value)`` / ``remote(member, code, payload)``
    are the coordinator's ssh transport; ``client`` is an assignment-store client
    (``RelayAssignmentClient`` or a drill fake); ``ceremony(context)`` boots a cold
    adopter; ``clock`` supplies ``time()``. With no client the loop is exactly the
    legacy owners-only supervision (schema-2 leases).
    """

    def __init__(self, plan, release, output, config, *, collect, put, remote=None, client=None,
                 collect_standby=None, ceremony=None, clock=time, log=print, sequence=0, collect_joiners=None,
                 collect_roster_acks=None):
        from mesh.control.services import require_static_authority
        require_static_authority()  # A1 I-05 / AT-21
        self.plan, self.release, self.output, self.cfg = plan, release, Path(output), config
        self.collect, self.put, self.remote, self.client = collect, put, remote, client
        self.collect_standby = collect_standby or (lambda plan: ([], {}))
        # D3 join-world ownership: presence rows of ADMITTED joiners (the join admitter's
        # cached read -- never an SSH round trip on the lease tick). None = no joiner rows.
        self.collect_joiners = collect_joiners
        # D3' prepare acks of the ownership services (relays, trunk homes): {service: {node:
        # row digest}}; None = no service acks (joiners are then never eligible adopters)
        self.collect_roster_acks = collect_roster_acks
        self.ceremony = ceremony or default_ceremony
        self.clock, self.log = clock, log
        self.sequence = int(sequence)
        self.failover_dir = self.output / 'failover'
        self.failover_dir.mkdir(parents=True, exist_ok=True)
        self.last_good = None
        path = self.failover_dir / LAST_GOOD
        if path.exists():
            self.last_good = json.loads(path.read_text())
        self._alarmed = {}
        self._probe_cache = {}
        self.adopter_receipts = {}
        self._certificate_refusals = {}   # slot -> why the last certificate build failed (alarm detail)
        for path in self.failover_dir.glob('adopter_receipts_n*.json'):
            document = json.loads(path.read_text())
            self.adopter_receipts[int(document['node'])] = document
        self.legacy = client is None

    # ------------------------------------------------------------------ alarms
    def alarm(self, reason, *, every_s=60., **fields):
        now = self.clock.time()
        key = (reason, fields.get('slot'), fields.get('node'))
        last = self._alarmed.get(key)
        if last is not None and now - last < every_s:
            return
        self._alarmed[key] = now
        line = 'MESH_COORDINATOR_ALARM reason=' + reason + ''.join(
            f' {k}={json.dumps(v) if not isinstance(v, (int, float, str)) else v}' for k, v in sorted(fields.items()))
        self.log(line, flush=True)
        try:
            with (self.failover_dir / ALARM_LOG).open('a') as out:
                out.write(f'{now:.0f} {line}\n')
        except OSError:
            pass

    def _status(self, value):
        atomic_json(self.output / 'status.json', value)
        self.log(json.dumps(value, sort_keys=True), flush=True)
        return value

    # --------------------------------------------------------------- legacy
    def _legacy_tick(self):
        from mesh.control.services import require_static_authority
        require_static_authority()  # A1 I-05 / AT-21
        from ops.fleet.start_line import acknowledged
        rows, errors = self.collect(self.plan)
        self.last_rows = list(rows)
        errors = {k: v for k, v in errors.items() if self.plan['members'][str(k)]['role'] == 'owner'}
        if not errors and acknowledged(self.plan, self.release, rows, 'running', owners_only=True):
            self.sequence += 1
            lease = owner_lease(self.plan, self.release, sequence=self.sequence)
            atomic_json(self.output / 'owner_lease.json', lease)
            _, delivery_errors = self.put(self.plan, 'owner_lease.json', lease)
            self._publish_lease_head(lease)
            return self._status({'phase': 'running', 'sequence': self.sequence, 'delivery_errors': delivery_errors})
        return self._status({'phase': 'owner_missing', 'errors': errors, 'present_ranks': len(rows)})

    LEASE_HEAD_PUT_TIMEOUT_S = 5.

    def _publish_lease_head(self, lease, assignment=None, adopter_receipts=None):
        """T7 relay lane: the lease (and, for schema 3, its assignment document and
        adopter receipts) also ride the relays' promotion head store under
        ``lease_head_key`` -- the trainer's LaunchGate reads it back with its promotion
        relay client when the forced-command delivery to that box stalls. Best effort
        with its own short timeout (all relays dialed at once): the delivery lane stays
        primary and a tick never waits 15 s per relay on this. The STANDING record the
        store returns is compared with the one sent: a higher sequence there means a
        second coordinator instance (or a store regression) is ahead -> alarm."""
        from mesh.control.services import require_static_authority
        require_static_authority()  # A1 I-05 / AT-21
        if self.client is None:
            return
        from mesh.runtime.start_line import lease_head_key, lease_head_record
        key = lease_head_key(self.plan['launch_id'])
        record = lease_head_record(self.plan, lease, assignment, adopter_receipts)
        try:
            try:
                standing = self.client.put_head(key, record, timeout_s=self.LEASE_HEAD_PUT_TIMEOUT_S)
            except TypeError:
                standing = self.client.put_head(key, record)
        except Exception as exc:  # noqa: BLE001 - never stops lease renewal
            self.alarm('lease_head_publish_failed', detail=repr(exc)[:160], every_s=300.)
            return
        try:
            held = json.loads((standing or {}).get(key) or 'null')
            held_sequence = int((held or {}).get('sequence', -1))
        except (TypeError, ValueError):
            held_sequence = -1
        if held_sequence != int(record['sequence']):
            self.alarm('lease_head_regressed', sent=int(record['sequence']), standing=held_sequence, every_s=60.)

    # -------------------------------------------------------------- assignment
    def _read_assignment(self, now):
        try:
            active, pending = self.client.read()
        except Exception as exc:  # noqa: BLE001 - bounded staleness below
            self.alarm('assignment_unreachable', detail=repr(exc)[:160])
            if self.last_good and now - float(self.last_good['read_at']) <= self.cfg.assignment_stale_after_s:
                active = OwnerAssignment.from_json_dict(self.last_good['active']) if self.last_good.get('active') else None
                pending = OwnerAssignment.from_json_dict(self.last_good['pending']) if self.last_good.get('pending') else None
                return active, pending, False
            return None, None, None
        self.last_good = {'active': None if active is None else active.to_json_dict(),
                          'pending': None if pending is None else pending.to_json_dict(), 'read_at': now}
        atomic_json(self.failover_dir / LAST_GOOD, self.last_good)
        return active, pending, True

    def _base(self, active, pending):
        if active is not None:
            return active
        shape = pending
        if shape is not None:
            return identity_assignment(run_id=shape.run_id, generation=shape.generation,
                                       owner_modulus=shape.owner_modulus, node_span=shape.node_span)
        return identity_assignment(run_id=self.cfg.run_id, generation=self.cfg.generation,
                                   owner_modulus=self.cfg.owner_modulus, node_span=self.cfg.node_span)

    # --------------------------------------------------------------- presence
    def _node_rows(self, rows, node):
        return [r for r in rows if r.get('node') == int(node) and r.get('plan_sha256') == digest(self.plan)]

    def _present(self, rows, node, expected, *, phases=(None, 'running')):
        """All ranks of ``node`` heartbeat the exact sealed receipts in an accepted phase."""
        seen = {}
        for row in self._node_rows(rows, node):
            key = f"{row['node']}:{row['rank']}"
            if key not in expected or key in seen:
                continue
            if row.get('receipt_id') != expected[key]:
                continue
            if row.get('release_sha256') not in (None, digest(self.release)) or row.get('phase') not in phases:
                continue
            seen[key] = row['receipt_id']
        return seen == expected

    def _rejoined_receipts(self, node):
        """The ADMITTED join receipts of a plan member that re-entered through the join
        door (``<launch>/joiner_receipts.json``, sealed by the admitter): its release
        receipts died with its old incarnation, so presence -- adopter freshness and a
        required owner's liveness after it adopted -- binds to the sealed join receipts
        (2026-09-12; the lease itself keeps carrying the release tokens, which the box
        gate and the dispatcher recompute identically). None when not re-joined."""
        entry = self._admitted_joiners().get(int(node))
        if entry is None or str(node) not in self.plan['members']:
            return None
        return dict(entry.get('receipts') or {})

    def _joiner_state(self):
        """(validated joiner_receipts document or None, {node: entry}) from
        ``<launch>/joiner_receipts.json``, cached by (mtime, size)."""
        path = self.output / JOINER_RECEIPTS_DOC_NAME
        try:
            stat = path.stat()
        except OSError:
            return None, {}
        cached = getattr(self, '_joiner_receipts_cache', None)
        if cached is None or cached[0] != (stat.st_mtime_ns, stat.st_size):
            try:
                from mesh.runtime.join_admission import admitted_joiners, validate_joiner_receipts
                document = validate_joiner_receipts(self.plan, json.loads(path.read_text()))
                cached = ((stat.st_mtime_ns, stat.st_size), document, admitted_joiners(document))
            except (OSError, ValueError):
                cached = ((stat.st_mtime_ns, stat.st_size), None, {})
            self._joiner_receipts_cache = cached
        return cached[1], cached[2]

    def _admitted_joiners(self):
        return self._joiner_state()[1]

    def _joiner_document(self):
        """The sealed joiner receipts document the cohort/lease/receipts rules bind to
        under join-world ownership (D3); None when the plan does not opt in."""
        if not joiner_ownership_enabled(self.plan):
            return None
        return self._joiner_state()[0]

    def _roster(self):
        """``live_roster``: plan members + cold standby + (D3) admitted joiners."""
        return live_roster(self.plan, self._joiner_document())

    def _is_joiner(self, node):
        return bool((self._roster().get(str(int(node))) or {}).get('joiner'))

    def _member_for(self, node):
        """The transport row of ``node``: its plan/standby row, else (an admitted joiner)
        its coordinator-side join host row (``<launch>/joiners/*.json``)."""
        member = plan_roster(self.plan).get(str(int(node)))
        if member is not None:
            return member
        from mesh.runtime.join_admission import load_join_hosts
        for row in load_join_hosts(self.output).values():
            if isinstance(row, dict) and str(row.get('node')) == str(int(node)) and row.get('ssh_target'):
                return dict(row, role='learner')
        raise KeyError(f'node {int(node)} has no roster or join host row')

    def _joiner_acknowledged(self, node, cohort, rows):
        """D3' acknowledged prepare: joiner ``node`` may be NAMED as an adopter only when
        (a) every required owner box's presence heartbeat acknowledges its lease roster row
        (``joiner_roster_ack``, mesh/runtime/start_line.note_roster_ack: the box validated
        a lease carrying exactly that row) and (b) every ownership service (relays + trunk
        homes: ``owner_loss.joiner_ack_services``, default the plan's services and this
        coordinator's relays) acknowledged the same row through ``collect_roster_acks``
        (their region/holder overlay). Missing acks never stall anything: the joiner is
        simply not eligible and the pool keeps plan learners. Returns '' or the reason."""
        from mesh.runtime.start_line import joiner_row_digest, joiner_roster_rows
        rows_by_node = {int(r['node']): r for r in joiner_roster_rows(self.plan, self._joiner_document())}
        row = rows_by_node.get(int(node))
        if row is None:
            return 'joiner not in the sealed roster'
        wanted = joiner_row_digest(row)
        missing = []
        present = [o for o in cohort.get('required', ()) if self._node_rows(rows, o)]
        if not present:
            missing.append('no present owner')
        for owner in present:
            # a PRESENT holder box must have validated the lease row; an absent one validates
            # the self-contained lease itself before it may train again
            # LaunchGate.check validates the lease on the box's rank 0 (the process-local ack
            # rides that rank's heartbeat): one matching ack per box, and no rank acking a
            # DIFFERENT row for the joiner
            acks = [r.get('joiner_roster_ack') for r in self._node_rows(rows, owner)]
            acks = [a for a in acks if isinstance(a, dict)]
            if not acks or any((a.get('rows') or {}).get(str(int(node))) != wanted for a in acks):
                missing.append(f'n{int(owner)}')
        settings = self.plan.get('owner_loss') or {}
        services = settings.get('joiner_ack_services')
        if services is None:
            services = sorted(str(n) for n in (self.plan.get('services') or {})) + sorted(str(r) for r in self.cfg.relays)
        if services:
            provider = self.collect_roster_acks
            acked = {}
            if provider is not None:
                try:
                    acked = dict(provider(self.plan) or {})
                except Exception as exc:  # noqa: BLE001 - unknown = not acknowledged
                    self.alarm('joiner_roster_acks_unavailable', detail=repr(exc)[:160], every_s=300.)
            for service in services:
                if (acked.get(str(service)) or {}).get(str(int(node))) != wanted:
                    missing.append(str(service))
        if missing:
            return 'joiner roster row not acknowledged by ' + ','.join(missing[:6]) + ('...' if len(missing) > 6 else '')
        return ''

    def _release_receipts(self, node):
        rejoined = self._rejoined_receipts(node)
        if rejoined:
            return rejoined
        return {k: v for k, v in self.release['receipts'].items() if int(k.split(':')[0]) == int(node)}

    def _joined_phases(self, node):
        """Heartbeat phases a node's CURRENT receipts are presented in: a join receipt
        (re-joined plan member or D3 joiner) heartbeats phase ``joined``."""
        return ('joined',) if (self._rejoined_receipts(node) or self._is_joiner(node)) else (None, 'running')

    def _node_present(self, rows, node, expected):
        """Presence over the node's CURRENT receipts: release receipts in phase running,
        or -- for a re-joined plan member / an admitted joiner -- its sealed join receipts
        in phase joined."""
        return self._present(rows, node, expected, phases=self._joined_phases(node))

    def _adopter_receipts(self, rows, node, assignment_digest_value):
        sealed = self.adopter_receipts.get(int(node))
        phases = self._joined_phases(node)
        if sealed is not None:
            return sealed['receipts'] if self._present(rows, node, dict(sealed['receipts']), phases=phases) else None
        candidates = self._node_rows(rows, node)
        try:
            sealed = adopter_receipt_document(self.plan, candidates, node=node,
                                              assignment_digest=assignment_digest_value, sequence=self.sequence + 1,
                                              joiners=self._joiner_document())
        except ValueError as exc:
            self.alarm('adopter_receipts_incomplete', node=int(node), detail=str(exc))
            return None
        self.adopter_receipts[int(node)] = sealed
        atomic_json(self.failover_dir / f'adopter_receipts_n{int(node)}.json', sealed)
        return sealed['receipts']

    def _learner_fresh(self, rows, node):
        member = self._roster().get(str(node))
        if member is None or member.get('cold'):
            return False
        expected = dict(member.get('receipts') or {}) if member.get('joiner') else self._release_receipts(node)
        return bool(expected) and self._node_present(rows, node, expected)

    # ------------------------------------------------------------------ probe
    def probe(self, node):
        if self.remote is None:
            return {'reachable': False, 'error': 'no probe transport'}
        try:
            member = self._member_for(node)
        except KeyError as exc:
            return {'reachable': False, 'error': str(exc)[:160]}
        payload = {'lineage': {'C24_RUN_ID': self.plan['run_id'], 'MESH_FLEET_GENERATION': self.plan['generation'],
                               'C24_NODE_ID': str(int(node))}, 'checkpoint_root': self.cfg.checkpoint_root}
        try:
            result = self.remote(member, PROBE, payload)
        except Exception as exc:  # noqa: BLE001 - unreachable is a probe outcome
            return {'reachable': False, 'error': repr(exc)[:160]}
        return dict(result, reachable=True)

    # ---------------------------------------------------------------- finality
    def _checkpoint_finality(self, survivors):
        """(a) the max finalized fleet-checkpoint step visible on ALL live
        survivors' LATEST.json (parallel read-only probes); (0, None, []) = none."""
        survivors = [int(n) for n in survivors]
        self._checkpoint_wave_finality = None
        if not survivors:
            return 0, None, []
        results = {}
        with ThreadPoolExecutor(max_workers=min(self.cfg.probe_workers, len(survivors))) as pool:
            futures = {node: pool.submit(self.probe, node) for node in survivors}
            for node, future in futures.items():
                try:
                    results[node] = future.result()
                except Exception as exc:  # noqa: BLE001 - probe() already converts; belt and braces
                    results[node] = {'reachable': False, 'error': repr(exc)[:160]}
        best, slots, holders = 0, None, []
        wall_clock = {}
        for node, result in results.items():
            wave = result.get('checkpoint_wave') or {}
            if not wave:
                continue
            if (not result.get('reachable') or wave.get('phase') != 'RELEASE'
                    or wave.get('run_id') != self.plan['run_id']
                    or wave.get('generation') != self.plan['generation']
                    or not wave.get('final_cid')):
                continue
            identity = (int(wave['wave_id']), str(wave['final_cid']))
            wall_clock.setdefault(identity, []).append(node)
        if wall_clock:
            # A finalized all-owner certificate can be served by any survivor.
            # Select by wave identity; activation uses the affected owner's
            # captured step, never the root's unrelated protocol wave number.
            latest_wave = max(identity[0] for identity in wall_clock)
            choices = [identity for identity in wall_clock if identity[0] == latest_wave]
            if len(choices) != 1:
                self.alarm('checkpoint_finality_conflict', wave_id=latest_wave)
                return 0, None, []
            identity = choices[0]
            holders = sorted(wall_clock[identity])
            proof = results[holders[0]]['checkpoint_wave']
            steps = proof.get('owner_steps') or {}
            if not steps:
                return 0, None, []
            self._checkpoint_wave_finality = proof
            return min(int(step) for step in steps.values()), results[holders[0]].get('commit_slots'), holders
        if any(result.get('checkpoint_wave') for result in results.values()):
            return 0, None, []  # Never fall back to comparing owner-local steps.
        for node in survivors:
            result = results.get(node) or {}
            step = int(result.get('latest_step', 0) or 0) if result.get('reachable') else 0
            if step > best:
                best, slots, holders = step, result.get('commit_slots'), [node]
            elif step == best and step > 0:
                holders.append(node)
        return best, slots, holders

    def _heads_for(self, keys, *, strict=False):
        """{key: parsed record} from the union of every relay's answer (heads
        are authority-forwarded; ``relay_progress`` rows are per relay, merged
        lane-wise by max timestamp)."""
        getter = getattr(self.client, 'get_heads_all', None)
        answers = {}
        try:
            if getter is not None:
                answers = getter(list(keys)) or {}
            else:
                answers = {'relay': self.client.get_heads(list(keys))}
            if strict and keys and not answers:
                raise RuntimeError('no relay answered the intent serialization read')
        except Exception as exc:  # noqa: BLE001 - heads are advisory; the caller alarms
            self.alarm('heads_read_failed', detail=repr(exc)[:160])
            if strict:
                raise
            return {}
        merged = {}
        for _relay, heads in answers.items():
            for key, raw in (heads or {}).items():
                try:
                    record = json.loads(raw) if raw else None
                except ValueError:
                    if strict:
                        raise
                    continue
                if not isinstance(record, dict):
                    continue
                if str(key).startswith('relay_progress:'):
                    lanes = dict(merged.get(key, {}).get('lanes', {}))
                    for lane, ts in dict(record.get('lanes') or {}).items():
                        lanes[lane] = max(float(ts), float(lanes.get(lane, 0.)))
                    merged[key] = dict(record, lanes=lanes)
                else:
                    standing = merged.get(key)
                    if standing is None or int(record.get('writer_term', 0) or 0) >= int(standing.get('writer_term', 0) or 0):
                        merged[key] = record
        return merged

    def _fleet_step(self, rows, nodes):
        """Max heartbeat ``completed_step`` over ``nodes`` (None when no row carries one)."""
        steps = [int(r['completed_step']) for n in nodes for r in self._node_rows(rows, n) if r.get('completed_step') is not None]
        return max(steps) if steps else None

    def _certificate_finality(self, survivors, *, slot, base, rows, now):
        """(b) an assignment-finality certificate from a quorum of the live
        survivors' attestation heads, or None (alarm names why)."""
        survivors = [int(n) for n in survivors]
        if not survivors:
            return None
        heads = self._heads_for([attest_key(n) for n in survivors])
        attestations = {n: heads[attest_key(n)] for n in survivors if attest_key(n) in heads}
        if not attestations:
            self._certificate_refusals[int(slot)] = 'no_attestations'
            self.alarm('finality_no_attestations', slot=int(slot), nodes=survivors, every_s=300.)
            return None
        # Step clocks are per box (learners ~2x faster than owners, owners skewed among
        # themselves): an attestation is stale against ITS node's own heartbeat step, never
        # against the fastest survivor (r28: a majority never formed under the fleet-max rule).
        node_steps = {n: self._fleet_step(rows, [n]) for n in survivors}
        node_steps = {n: int(step) for n, step in node_steps.items() if step is not None}
        try:
            cert = build_certificate(
                run_id=self.cfg.run_id, generation=self.cfg.generation, checkpoint_slot=int(slot), base=base,
                base_digest=assignment_digest(base), attestations=attestations, live_nodes=survivors,
                writer_term=self._term(base, slot), now=now, fleet_step=self._fleet_step(rows, survivors),
                max_lag_steps=self.cfg.finality_max_lag_steps, stale_after_s=self.cfg.finality_attest_stale_s,
                node_steps=node_steps)
        except FinalityError as exc:
            self._certificate_refusals[int(slot)] = str(exc)[:240]
            self.alarm('finality_certificate_unavailable', slot=int(slot), detail=str(exc)[:240], every_s=300.)
            return None
        self._certificate_refusals.pop(int(slot), None)
        return cert

    def _finality_step(self, survivors, *, slot, base, rows, now):
        """The best available finality for fencing/adopting ``slot`` under
        ``base``: {'kind': checkpoint|certificate|genesis, 'step': S, ...} or
        None when no enabled source can certify a step (fail closed)."""
        for kind in self.cfg.finality_sources:
            if kind == KIND_CHECKPOINT:
                step, slots, holders = self._checkpoint_finality(survivors)
                if step > 0:
                    wave = getattr(self, '_checkpoint_wave_finality', None)
                    if wave is not None:
                        node = str(base.node_of(slot))
                        if node not in wave['owner_steps']:
                            continue
                        step = int(wave['owner_steps'][node])
                    if int(step) < int(base.activation_step):
                        continue  # try certificate finality against the newer parent
                    return {'kind': KIND_CHECKPOINT, 'step': int(step), 'commit_slots': slots, 'nodes': holders,
                            **({'checkpoint_wave': wave} if wave is not None else {})}
            elif kind == KIND_CERTIFICATE:
                cert = self._certificate_finality(survivors, slot=slot, base=base, rows=rows, now=now)
                if cert is not None:
                    return {'kind': KIND_CERTIFICATE, 'step': int(cert['step']), 'certificate': cert,
                            'certificate_digest': cert['digest'], 'quorum': list(cert['quorum'])}
            elif kind == KIND_GENESIS:
                if int(base.activation_step) == 0:
                    return {'kind': KIND_GENESIS, 'step': 0}
        return None

    def _publish_certificate(self, state, finality, *, force=False):
        """Publish the certificate head BEFORE the CAS that will rely on it;
        idempotent unless an authority refusal requires a forced re-put."""
        cert = finality.get('certificate')
        if not cert:
            return True
        mirror = state.read('certificate') or {}
        if not force and mirror.get('digest') == cert['digest']:
            return True
        try:
            standing = self.client.put_head(certificate_key(state.slot), cert)
        except Exception as exc:  # noqa: BLE001
            self.alarm('certificate_publish_failed', slot=state.slot, detail=repr(exc)[:160])
            return False
        stored = standing.get(certificate_key(state.slot))
        if stored not in (None, json.dumps(cert, sort_keys=True)):
            self.alarm('certificate_head_term_regression', slot=state.slot)
            return False
        # The immutable per-step copy: a later refresh of the slot head for another
        # attempt never invalidates an activation proposed under THIS step (the relay
        # falls back to it when the slot head's step differs from at_step).
        try:
            self.client.put_head(certificate_step_key(state.slot, int(cert['step'])), cert)
        except Exception as exc:  # noqa: BLE001 - the slot head stands; the copy is retried on the next publish
            self.alarm('certificate_step_copy_failed', slot=state.slot, detail=repr(exc)[:160])
            return False  # no proposal relies on it until the step copy stands (round 7 P2)
        state.write('certificate', dict(cert, published_at=self.clock.time()), mutable=True)
        return True

    def _relay_finality(self, slot, record_step, finality):
        """Recover S' and its certificate digest from relay heads after receipt loss.

        Records retain C after refresh; the relay still validates every activation
        against the record chain. Local receipts only supplement relay metadata.
        """
        heads = self._heads_for([certificate_key(slot), activated_key(slot)])
        cert = heads.get(certificate_key(slot)) or {}
        activated = heads.get(activated_key(slot)) or {}
        finality = dict(finality or {})
        if cert:
            finality = {'kind': KIND_CERTIFICATE, 'step': int(cert['step']),
                        'certificate_digest': cert['digest'], 'quorum': cert.get('quorum', []), 'certificate': cert}
        if activated and int(activated['step']) > int(finality.get('step', 0)):
            finality = {'kind': activated['kind'], 'step': int(activated['step'])}
            if activated.get('kind') == KIND_CERTIFICATE:
                finality['certificate_digest'] = (activated.get('detail') or {}).get('certificate_digest', cert.get('digest'))
        step = max(int(record_step), int(finality.get('step', 0)),
                   int(activated.get('step', 0)), int(cert.get('step', 0)))
        finality.setdefault('kind', KIND_CHECKPOINT if step > 0 else KIND_GENESIS)
        return dict(finality, step=step)

    def _finality_receipt(self, finality):
        """The compact finality record carried by receipts and the intent head."""
        out = {'kind': str(finality['kind']), 'step': int(finality['step'])}
        for key in ('certificate_digest', 'quorum', 'commit_slots', 'nodes', 'checkpoint_wave'):
            if finality.get(key) is not None:
                out[key] = finality[key]
        return out

    # ------------------------------------------------------------------ heads
    def _term(self, base, slot):
        """The block's NEXT writer term (what the next CAS advances it to)."""
        return max(int(base.term_of(s)) for s in base.block_slots(int(slot))) + 1

    def _term_of_record(self, record, slot):
        """The block's writer term AS RECORDED (a PENDING's new term)."""
        return max(int(record.term_of(s)) for s in record.block_slots(int(slot)))

    def _publish_intent(self, slot_state, *, mode, holder, adopter, writer_term, requested_step,
                        failure_proof=None, pending_digest=None, finality=None, extra=None):
        extra = dict(extra or {})
        member = self._roster().get(str(int(adopter))) or {}
        if member.get('joiner'):
            # D3: a joiner adopter's composer base rides the intent (derived: node*span);
            # survivors and the adopter verify it (promotion_trigger parse_intent_adoption)
            extra['adopter_composer_base'] = int(member['composer_base'])
        return self._publish_intent_record(slot_state, mode=mode, holder=holder, adopter=adopter,
                                           writer_term=writer_term, requested_step=requested_step,
                                           failure_proof=failure_proof, pending_digest=pending_digest,
                                           finality=finality, extra=extra)

    def _publish_intent_record(self, slot_state, *, mode, holder, adopter, writer_term, requested_step,
                               failure_proof=None, pending_digest=None, finality=None, extra=None):
        """Write the trainer-contract ``promotion_intent:slot=S`` head (exact schema
        of mesh/runtime/promotion_trigger.py) and mirror it to the local
        ``intent.json`` receipt. Idempotent: an identical head is not re-put.
        ``finality`` = {kind, step, ...}: the certificate the activation relies
        on (a ``genesis`` kind legitimizes requested_step 0 on the trainer)."""
        record = {'schema': INTENT_SCHEMA, 'mode': mode, 'checkpoint_slot': int(slot_state.slot),
                  'adopter_node': int(adopter), 'holder_node': int(holder), 'writer_term': int(writer_term),
                  'requested_step': int(requested_step)}
        if mode == 'handoff':
            handoff = slot_state.read('handoff_intent') or {}
            if handoff.get('nonce'):
                record['nonce'] = str(handoff['nonce'])   # the drain answers THIS request (holder_drained.intent_nonce)
        if pending_digest:
            record['pending_digest'] = str(pending_digest)
        if finality:
            record['finality'] = {'kind': str(finality['kind']), 'step': int(finality['step']),
                                  **({'certificate_digest': finality['certificate_digest']}
                                     if finality.get('certificate_digest') else {})}
        if mode == 'failover':
            if not failure_proof:
                raise ValueError('a failover intent needs a positive failure proof')
            record['failure_proof'] = dict(failure_proof)
        for key, value in dict(extra or {}).items():
            # the drained handoff's warm state carried by the post-retirement fallback;
            # a joiner adopter's derived composer base (D3)
            if (key in WARM_INTENT_KEYS or key == 'adopter_composer_base') and value is not None:
                record[key] = value
        mirror = slot_state.read('intent') or {}
        if {k: v for k, v in mirror.items() if k != 'published_at'} == record:
            return record
        # The mirror means "this head STANDS at the relay": written only after the relay
        # returned our record (or no standing); a failed or out-termed put leaves no mirror,
        # so the next tick publishes again instead of trusting a poisoned mirror (Review round 3 #4).
        try:
            standing = self.client.put_head(intent_head_key(slot_state.slot), record)
        except Exception as exc:  # noqa: BLE001
            self.alarm('intent_head_write_failed', slot=slot_state.slot, detail=repr(exc)[:160])
            return record
        if standing.get(intent_head_key(slot_state.slot)) not in (None, json.dumps(record, sort_keys=True)):
            self.alarm('intent_head_term_regression', slot=slot_state.slot, node=int(adopter))
            return record
        slot_state.write('intent', dict(record, published_at=self.clock.time()), mutable=True)
        return record

    def _failure_proof(self, state, observed_step, finality=None):
        """The intent's positive failure proof from the local evidence receipt.
        Under genesis finality the activation point is step 0, so the proof's
        ``observed_step`` is -1 ("before the first step"); the real observation
        (heartbeat fleet step, stall signals) stays in ``detail``."""
        evidence = state.read('evidence') or {}
        probe = evidence.get('probe') or {}
        detail = {'evidence': evidence.get('evidence'), 'first_missing_at': evidence.get('first_missing_at'),
                  'decided_at': evidence.get('decided_at'), 'reachable': probe.get('reachable'),
                  'lineage_pids': probe.get('lineage_pids'), 'error': probe.get('error'),
                  'stall': evidence.get('stall'), 'finality': finality}
        observed = int(observed_step)
        if finality and finality.get('kind') == KIND_GENESIS:
            observed = -1
        elif finality and finality.get('step') is not None:
            # The adoption activates AT the finalized step C (checkpoint/certificate finality) and
            # the trainer's escrow requires activation_step > observed_step: the failure was
            # observed BEFORE the fence at C, so the proof says C - 1 (v12 CPU soak 2026-09-12:
            # "activation step 8 not beyond the failure-proof step 8" refused every adoption).
            observed = min(observed, int(finality['step']) - 1)
        return {'dead_node': int(evidence.get('node', state.node())), 'kind': 'positive',
                'detail': json.dumps(detail, sort_keys=True), 'observed_step': observed}

    def _consume_retry(self, state, pending):
        """A failed adopter's ``promotion_retry:slot=S`` head: remember the burned
        digest/node once (``retries.json``) and drop the current adopter choice so
        ``_adopt`` names ANOTHER node with writer_term >= term_floor."""
        retry = _head(self.client, retry_head_key(state.slot))
        if not retry or retry.get('schema') != RETRY_SCHEMA or int(retry.get('checkpoint_slot', -1)) != state.slot:
            return False
        retries = state.read('retries') or {'items': []}
        against = str(retry.get('against_digest') or '')
        previous = next((item for item in retries['items'] if item['against_digest'] == against
                         and int(item['node']) == int(retry['node'])), None)
        if previous is not None:
            # Classification is monotonic even if an equal-term republish loses reason.
            if previous.get('reason') == 'finality_stale' or retry.get('reason') != 'finality_stale':
                return False
            previous['reason'] = 'finality_stale'
            state.write('retries', retries, mutable=True)
            self._exclude_unavailable_adopter(state, int(retry['node']), self.clock.time(),
                                             term_floor=int(retry.get('term_floor', 0)), reason='finality_stale')
            return True
        retries['items'].append({'against_digest': against, 'node': int(retry['node']),
                                 'term_floor': int(retry.get('term_floor', 0) or 0),
                                 'step': int(retry.get('step', 0) or 0), 'seen_at': self.clock.time(),
                                 'reason': str(retry.get('reason', ''))})
        state.write('retries', retries, mutable=True)
        # The failed choice is archived (adopter.history.jsonl) when _adopt names
        # the replacement: failed nodes are excluded there, never chosen again.
        if retry.get('reason') == 'finality_stale':
            # A freshness budget failure is not a refusal by a healthy learner.
            # Walk to the next learner, retaining soft readmission when exhausted.
            self._exclude_unavailable_adopter(state, int(retry['node']), self.clock.time(),
                                             term_floor=int(retry.get('term_floor', 0)), reason='finality_stale')
            self.alarm('adoption_finality_refresh_exhausted', slot=state.slot, node=int(retry['node']))
        self.alarm('adoption_retry_directive', slot=state.slot, node=int(retry['node']),
                   term_floor=int(retry.get('term_floor', 0) or 0), against=against[:16])
        return True

    # -------------------------------------------------------------------- tick
    def _completed_export(self, cohort, assignment_document_value, pending, now):
        """A verified canonical final artifact ends ownership supervision."""
        if pending is not None:
            return None
        from mesh.runtime.model_export_final import ack_key, receipt_key, encoded, verify_record
        import hashlib
        owners=[int(node) for node in cohort['required']]
        assignment_hash=assignment_document_value['assignment_digest']
        key=ack_key(self.plan['run_id'],self.plan['generation'],assignment_hash)
        receipt_keys={node:receipt_key(self.plan['run_id'],self.plan['generation'],node,assignment_digest=assignment_hash) for node in owners}
        heads=self._heads_for([key,*receipt_keys.values()])
        ack=heads.get(key) or {}
        if not ack:return None
        try:ack=verify_record(key,ack,run_id=self.plan['run_id'])
        except ValueError:
            self.alarm('terminal_export_ack_unauthenticated',every_s=300.)
            return None
        identity={'run_id':self.plan['run_id'],'generation':self.plan['generation'],
                  'assignment_digest':assignment_document_value['assignment_digest'],
                  'assignment_revision':assignment_document_value['assignment_revision']}
        if (ack.get('schema')!='model_export_final_ack_v1' or ack.get('verified') is not True
                or ack.get('degraded') is not False or not ack.get('artifact') or not ack.get('sha256')
                or any(ack.get(k)!=v for k,v in identity.items())):
            self.alarm('terminal_export_ack_invalid',every_s=300.)
            return None
        for node,rkey in receipt_keys.items():
            receipt=heads.get(rkey) or {}
            try:receipt=verify_record(rkey,receipt,run_id=self.plan['run_id'])
            except ValueError:
                self.alarm('terminal_export_receipt_unauthenticated',node=node,every_s=300.)
                return None
            if (receipt.get('schema')!='model_export_final_receipt_v1'
                    or receipt.get('node_id')!=node or receipt.get('owner_drained') is not True
                    or any(receipt.get(k)!=v for k,v in identity.items())
                    or (ack.get('receipt_sha256') or {}).get(str(node))!=hashlib.sha256(encoded(receipt).encode()).hexdigest()):
                self.alarm('terminal_export_owner_receipt_invalid',node=node,every_s=300.)
                return None
        complete={'phase':'complete','run_id':self.plan['run_id'],'generation':self.plan['generation'],
                  'plan_sha256':digest(self.plan),'verified_final_export':ack,'completed_at':now}
        self._terminal_complete=complete
        try:atomic_json(self.output/'run_complete.json',complete)
        except OSError as exc:self.alarm('terminal_completion_marker_write_failed',detail=str(exc)[:200])
        return complete

    def tick(self):
        from mesh.control.services import require_static_authority
        require_static_authority()  # A1 I-05 / AT-21
        self.last_rows = None  # no current presence sweep on an early return
        if self.legacy:
            return self._legacy_tick()
        complete=getattr(self,'_terminal_complete',None)
        if complete is None:
            try:complete=json.loads((self.output/'run_complete.json').read_text())
            except (OSError,ValueError):complete=None
        if complete is not None and complete.get('run_id')==self.plan['run_id'] and complete.get('generation')==self.plan['generation'] and complete.get('plan_sha256')==digest(self.plan):
            from mesh.runtime.model_export_final import ack_key,verify_record
            saved_ack=complete.get('verified_final_export') or {}
            try:
                verify_record(ack_key(self.plan['run_id'],self.plan['generation'],saved_ack.get('assignment_digest')),
                              saved_ack,run_id=self.plan['run_id'])
            except ValueError:
                complete=None
                self._terminal_complete=None
            else:return self._status(complete)
        now = self.clock.time()
        paused = (self.failover_dir / PAUSE_FILE).exists()
        active, pending, fresh = self._read_assignment(now)
        if fresh is None:
            return self._status({'phase': 'assignment_unavailable', 'checked_at': now,
                                 'stale_after_s': self.cfg.assignment_stale_after_s})
        # a chained retry (a higher-term adoption chained onto a burned PENDING) does not
        # chain onto the ACTIVE: the cohort and every trainer's lease gate verify it through
        # the intermediate records this coordinator observed (pending_chain receipts, written
        # for EVERY standing adoption PENDING -- a post-retirement one and an intent-only
        # direct one alike -- before the chain of the current PENDING is resolved)
        self._note_pending_chain(active, pending)
        chain = self._pending_chain(active, pending)
        try:
            cohort = owner_cohort(self.plan, active, pending, pending_chain=chain, joiners=self._joiner_document())
        except ValueError as exc:
            self.alarm('assignment_plan_mismatch', detail=str(exc))
            return self._status({'phase': 'assignment_plan_mismatch', 'detail': str(exc), 'checked_at': now})
        document = assignment_document(self.plan, active, pending, sequence=self.sequence + 1, pending_chain=chain)
        self._terminal_assignment_digest=document['assignment_digest']
        complete=self._completed_export(cohort,document,pending,now)
        if complete is not None:return self._status(complete)
        rows, errors = self.collect(self.plan)
        if self.plan.get('standby'):
            standby_rows, standby_errors = self.collect_standby(self.plan)
            rows = list(rows) + list(standby_rows)
            errors = dict(errors, **standby_errors)
        if self.collect_joiners is not None and joiner_ownership_enabled(self.plan):
            # D3: admitted joiners' presence (the admitter's cached rows; a joiner that
            # holds a block is required, one that does not may be named as an adopter)
            try:
                joiner_rows = list(self.collect_joiners(self.plan) or ())
            except Exception as exc:  # noqa: BLE001 - never stops lease renewal
                self.alarm('joiner_rows_unavailable', detail=repr(exc)[:160], every_s=300.)
                joiner_rows = []
            admitted = {int(n) for n in self._admitted_joiners()}
            rows = list(rows) + [r for r in joiner_rows if r.get('node') in admitted
                                 and str(r.get('node')) not in self.plan['members']]
        self.last_rows = list(rows)  # join admission reads the owners' completed_step from here
        present, missing, adopters = [], [], {}
        for node in cohort['required']:
            if str(node) in errors:
                missing.append(node)
                continue
            expected = self._release_receipts(node)
            if expected:
                (present if self._node_present(rows, node, expected) else missing).append(node)
                continue
            receipts = self._adopter_receipts(rows, node, document['assignment_digest'])
            if receipts is None:
                missing.append(node)
            else:
                present.append(node)
                adopters.update(receipts)
        self._zombie_watch(rows, cohort, active)
        status = {'checked_at': now, 'policy': self.cfg.policy, 'paused': paused, 'assignment_fresh': bool(fresh),
                  'assignment_revision': document['assignment_revision'], 'assignment_digest': document['assignment_digest'],
                  'required_owners': cohort['required'], 'degraded_owners': cohort['degraded'],
                  'retired_slots': cohort['retired_slots'], 'missing': sorted(missing),
                  'errors': {k: v for k, v in errors.items() if int(k) in cohort['required']}}
        for node in cohort['required']:
            if node not in missing:
                state = SlotState(self.failover_dir, cohort['slot_of'][node])
                suspect = state.read('suspect') or {}
                # a present holder clears ITS suspicion unless THIS holder's transition already
                # has evidence (a previous holder's archived-to-be receipts of a completed
                # transition never pin a stale suspect clock: b129 16:24 n16 one-tick blip)
                if suspect and int(suspect.get('node', -1)) == int(node) \
                        and str(suspect.get('mode', 'failover')) == 'failover' \
                        and not self._current_evidence(state, node):
                    state.clear('suspect')
        stalled = []
        if not paused and self.cfg.policy == 'failover':
            # Progress watch (R2) BEFORE liveness detection: a present-but-frozen
            # owner is declared stalled here; a silent-but-alive one consults the
            # same verdict inside _detect.
            stalled = self._stall_watch(cohort, rows, present, missing, now)
            # Detection runs BEFORE the lease decision so the declaration carries
            # this tick's state tag (suspect -> evidence -> fenced).
            for node in missing:
                self._detect(node, cohort['slot_of'][node], now)
        if self.cfg.policy == 'failover':
            # Survivors never stall for a missing owner: declare it degraded from
            # the first missed tick and lease the live cohort every tick.
            declared = {}
            for node in missing:
                state = SlotState(self.failover_dir, cohort['slot_of'][node])
                declared[str(node)] = 'evidence' if self._current_evidence(state, node) else 'suspect'
            for node in cohort['required']:
                # A stalled owner still heartbeats: it leaves required_owners
                # from its declaration on (the PENDING fence takes over).
                if node in missing:
                    continue
                state = SlotState(self.failover_dir, cohort['slot_of'][node])
                evidence = state.read('evidence') or {}
                if evidence.get('evidence') == 'stalled' and int(evidence.get('node', -1)) == int(node) \
                        and not state.has('done') and not state.has('aborted'):
                    declared[str(node)] = 'evidence'
            status['declared_degraded'] = declared
            status['stalled'] = sorted(stalled)
            if missing:
                self.alarm('owner_degraded_unfenced', every_s=0., nodes=sorted(missing))
                for node in missing:
                    suspect = SlotState(self.failover_dir, cohort['slot_of'][node]).read('suspect') or {}
                    # the clock of THIS holder only: a re-armed slot's stale record never ages it
                    if int(suspect.get('node', -1)) != int(node):
                        suspect = {}
                    since = float(suspect.get('first_missing_at', now))
                    if now - since >= self.cfg.fence_overdue_after_s:
                        self.alarm('owner_fence_overdue', slot=cohort['slot_of'][node], node=int(node),
                                   missing_s=round(now - since, 1))
            if [n for n in cohort['required'] if n not in missing and str(n) not in declared]:
                self._issue_lease(document, adopters, status, declared)
            else:
                status['phase'] = 'all_owners_missing'
                self.alarm('all_owners_missing', nodes=sorted(missing))
        elif not missing:
            self._issue_lease(document, adopters, status, {})
        else:
            status['phase'] = 'owner_missing'
        if not paused:
            self._handoff_request(cohort, rows, active, pending, now)
        status['failover'] = self._advance_all(active, pending, cohort, rows, present, now, paused)
        if self.client is not None:
            self._withdrawals_spread(now)
            self._retract_pending(now)
        # ---- R3 additive hook (ops/fleet/adopter_pool.py): live eligible adopter
        # pool from this tick's presence rows; alarms adopter_pool_exhausted under a
        # failover-profile plan, no-op for legacy plans. Never stops lease renewal.
        from ops.fleet import adopter_pool
        adopter_pool.after_tick(self, cohort, rows, errors, status)
        # ---- end R3 hook
        if 'adopter_pool' in status:
            # F1/D3: the published pool follows THIS coordinator's readiness limits and the
            # live roster (admitted joiners); ineligible learners carry their reason
            try:
                from mesh.runtime.failover_profile import live_adopter_pool
                holders = set(cohort.get('required', ())) | set(cohort.get('degraded', ()))
                status['adopter_pool'] = live_adopter_pool(
                    self.plan, list(rows), owners=holders, errors=dict(errors or {}),
                    fresh=lambda n: self._learner_fresh(rows, n), roster=self._roster(), limits=self._adopter_limits())
            except Exception as exc:  # noqa: BLE001 - never stops lease renewal
                self.alarm('adopter_pool_error', detail=repr(exc)[:200])
        ranking = getattr(self, '_last_ranking', None)
        if ranking:
            status['adopter_ranking'] = ranking
        from ops.fleet import fleet_assignment_hook
        fleet_assignment_hook.after_tick(self, status)
        return self._status(status)

    def _issue_lease(self, document, adopters, status, declared):
        from mesh.control.services import require_static_authority
        require_static_authority()  # A1 I-05 / AT-21
        self.sequence += 1
        document = dict(document, sequence=self.sequence)
        if self.cfg.lease_schema == SCHEMA:
            full = owner_lease(self.plan, self.release, sequence=self.sequence)
            wanted = owner_lease(self.plan, self.release, sequence=self.sequence, assignment=document,
                                 adopter_receipts=adopters, declared_degraded=declared or None,
                                 joiners=self._joiner_document())
            if set(full['owners']) != set(wanted['owners']):
                self.sequence -= 1
                self.alarm('lease_schema_pinned_cannot_degrade')
                status['phase'] = 'lease_schema_pinned'
                return
            lease, delivery_errors = full, {}
        else:
            lease = owner_lease(self.plan, self.release, sequence=self.sequence, assignment=document,
                                adopter_receipts=adopters, declared_degraded=declared or None,
                                joiners=self._joiner_document())
            # The delivered documents are ALSO kept in the launch dir: the join admitter
            # (ops/fleet/join_admission.py) forwards ``<launch>/owner_assignment.json`` and
            # ``adopter_receipts.json`` to JOINER hosts, which are not plan members and never
            # receive this put -- without the files a joined trainer's LaunchGate waited for
            # the assignment forever (v12 soak cold_join, 2026-09-12). Written before the put
            # so a joiner sees exactly the revision the members are leased on.
            try:
                atomic_json(self.output / ASSIGNMENT_DOC_NAME, document)
            except OSError as exc:
                self.alarm('assignment_document_write_failed', detail=str(exc)[:200])
            _, delivery_errors = self.put(self.plan, ASSIGNMENT_DOC_NAME, document)
            receipts_path = self.output / ADOPTER_RECEIPTS_NAME
            extension = None
            if adopters:
                extension = {'schema': ADOPTER_RECEIPTS_SCHEMA, 'plan_sha256': digest(self.plan),
                             'assignment_digest': document['assignment_digest'], 'sequence': self.sequence,
                             'receipts': dict(sorted(adopters.items()))}
                try:
                    atomic_json(receipts_path, extension)
                except OSError as exc:
                    self.alarm('adopter_receipts_write_failed', detail=str(exc)[:200])
                _, more = self.put(self.plan, ADOPTER_RECEIPTS_NAME, extension)
                delivery_errors = dict(delivery_errors, **more)
            elif receipts_path.exists():
                # no cold adopter is required any more: a stale extension must not reach a joiner
                try:
                    receipts_path.unlink()
                except OSError:
                    pass
        atomic_json(self.output / 'owner_lease.json', lease)
        _, more = self.put(self.plan, 'owner_lease.json', lease)
        delivery_errors = dict(delivery_errors, **more)
        self._publish_lease_head(lease, document if lease['schema'] >= LEASE_SCHEMA else None,
                                 extension if lease['schema'] >= LEASE_SCHEMA else None)
        status.update(phase='running', sequence=self.sequence, delivery_errors=delivery_errors,
                      lease_schema=lease['schema'])

    def _zombie_watch(self, rows, cohort, active):
        """Heartbeats from retired/fenced holders are never counted; alarm on them
        unless the slot changed hands cooperatively (a demoted handoff holder)."""
        dead = {}
        for node in cohort['degraded']:
            dead[node] = cohort['slot_of'][node]
        if active is not None:
            for slot in active.retired_slot_set:
                dead[int(active.node_of(slot))] = int(slot)
        # After the adoption the record no longer names the dead holder (its
        # slot moved); the durable failover receipts still do.
        for path in self.failover_dir.glob('*/evidence.json'):
            evidence = json.loads(path.read_text())
            dead.setdefault(int(evidence['node']), int(evidence['slot']))
        # ... and the ledger: a slot re-armed for its adopter's death archived the
        # previous holder's evidence (the dead original owner stays a zombie forever).
        for path in self.failover_dir.glob('*/evidence.history.jsonl'):
            for line in path.read_text().splitlines():
                try:
                    evidence = json.loads(line)
                    dead.setdefault(int(evidence['node']), int(evidence['slot']))
                except (ValueError, KeyError, TypeError):
                    continue
        live = set(cohort['required'])
        for node, slot in dead.items():
            if node in live or not self._node_rows(rows, node):
                continue
            state = SlotState(self.failover_dir, slot)
            if state.mode() == 'handoff':
                continue
            self.alarm('zombie_owner_heartbeat', slot=slot, node=node)

    # -------------------------------------------------------------- detection
    def _rearm_completed_slot(self, state, node, now):
        """A slot whose LAST transition completed (``done`` stands) and whose CURRENT
        holder -- the adopter that transition installed -- is now suspected: archive the
        completed transition's receipts to the slot's history ledger so the new suspicion
        opens a fresh machine (soak_029 side observation, 2026-09-19: ``_detect`` bailed on
        ``done`` and the overdue alarm aged the dead ORIGINAL owner's clock, so an
        adopter's death on an adopted slot was never detected within one coordinator
        incarnation). Same receipt order as a new handoff request: a crash mid-way
        leaves either a standing terminal receipt (re-armed again next tick, archiving is
        idempotent) or a clean slot. ``suspect`` is mutable state and is rewritten in
        place by the caller. Returns True when the slot was re-armed."""
        if not state.has('done'):
            return False
        previous = state.read('done') or {}
        for stale in PREVIOUS_TRANSITION_RECEIPTS:
            state.archive(stale)
        for stale in TRANSITION_SCRATCH_RECEIPTS:
            state.archive(stale)
        self.alarm('slot_rearmed_after_completed_transition', slot=state.slot, node=int(node),
                   previous_adopter=previous.get('adopter'), previous_from_node=previous.get('from_node'),
                   previous_mode=previous.get('mode'))
        return True

    @staticmethod
    def _current_evidence(state, node):
        """The evidence receipt of THIS holder's open transition, or None: a completed
        (done) or aborted transition's evidence -- or one naming a previous holder of the
        slot -- is history, never evidence against the current holder."""
        evidence = state.read('evidence') or {}
        if not evidence or int(evidence.get('node', -1)) != int(node) or state.has('done') or state.has('aborted'):
            return None
        return evidence

    def _detect(self, node, slot, now):
        state = SlotState(self.failover_dir, slot)
        if state.in_flight():
            return
        # NO re-arm here: a completed transition's receipts are archived only when THIS
        # holder actually enters evidence below (sustained absence + positive evidence).
        # A single missed heartbeat tick must never archive them (b129 16:24:03: one
        # missed n16 tick archived slot 12's done/fenced/retired receipts; watcher absence
        # never kills -- act on positive evidence only).
        suspect = state.read('suspect')
        if suspect is None or suspect.get('node') != int(node):
            state.write('suspect', {'slot': int(slot), 'node': int(node), 'first_missing_at': now, 'mode': 'failover'},
                        mutable=True)
            return
        if now - float(suspect['first_missing_at']) < self.cfg.failover_after_s:
            return
        result = self.probe(node)
        probes = list(suspect.get('probes') or [])[-8:] + [dict(result, at=now)]
        evidence, stall = None, None
        if result.get('reachable'):
            if not result.get('lineage_pids'):
                evidence = 'lineage_dead'
            else:
                # Alive but silent: never fenced on liveness alone. The bounded
                # no-progress policy (R2) decides from the progress signals.
                stall = self._stall_verdict(node, slot, now)
                if stall is not None:
                    evidence = 'stalled'
                else:
                    self.alarm('owner_silent_but_alive', slot=int(slot), node=int(node), pids=result['lineage_pids'])
                suspect.pop('first_unreachable_at', None)
        else:
            suspect.setdefault('first_unreachable_at', now)
            if now - float(suspect['first_unreachable_at']) >= self.cfg.unreachable_after_s:
                evidence = 'unreachable'
        suspect['probes'] = probes
        state.write('suspect', suspect, mutable=True)
        if evidence is None:
            return
        self._rearm_completed_slot(state, node, now)
        state.write('evidence', {'slot': int(slot), 'node': int(node), 'evidence': evidence, 'decided_at': now,
                                 'mode': 'failover', 'probe': result, 'stall': stall,
                                 'first_missing_at': suspect['first_missing_at']})
        self.alarm('owner_dead_evidence', slot=int(slot), node=int(node), evidence=evidence)

    # ---------------------------------------------------------- stall watch
    def _progress_signals(self, rows, node, heads):
        """This tick's progress signals for ``node``: heartbeat step, its
        attestation step, the relays' last accepted write per lane."""
        attest = heads.get(attest_key(node)) or {}
        relay = heads.get(f'relay_progress:node={int(node)}') or {}
        return {'hb_step': self._fleet_step(rows, [node]),
                'attest_step': int(attest['step']) if attest.get('step') is not None else None,
                'relay': {str(lane): float(ts) for lane, ts in dict(relay.get('lanes') or {}).items()}}

    def _hold_signal(self, rows, node):
        """The intentional hold this node's FRESH heartbeats report, or None. The
        largest box-measured age over its ranks wins (one rank still in the save
        barrier keeps the box held)."""
        best = None
        for row in self._node_rows(rows, node):
            hold = row.get('hold')
            if not isinstance(hold, dict):
                continue
            try:
                age = max(0., float(hold.get('age_s', 0.)))
            except (TypeError, ValueError):
                age = 0.
            if best is None or age > best['age_s']:
                best = {'kind': str(hold.get('kind', 'unknown')), 'age_s': age,
                        **({'step': int(hold['step'])} if hold.get('step') is not None else {}),
                        'rank': row.get('rank')}
        return best

    @staticmethod
    def _advanced(previous, current):
        if previous is None:
            return True
        for key in ('hb_step', 'attest_step'):
            before, after = previous.get(key), current.get(key)
            if after is not None and (before is None or int(after) > int(before)):
                return True
        before_lanes = dict(previous.get('relay') or {})
        for lane, ts in dict(current.get('relay') or {}).items():
            if float(ts) > float(before_lanes.get(lane, 0.)):
                return True
        return False

    def _progress_path(self, node):
        return self.failover_dir / PROGRESS_DIR / f'n{int(node)}.json'

    def _stall_watch(self, cohort, rows, present, missing, now):
        """Track every required owner's progress; declare ``stalled`` (evidence
        receipt) for a PRESENT owner whose signals froze for stall_after_s while
        the fleet median advanced by stall_steps. Returns the nodes declared
        this tick. Missing-but-alive owners are judged by _detect through
        _stall_verdict on the same records."""
        required = [int(n) for n in cohort['required']]
        keys = [attest_key(n) for n in required] + [f'relay_progress:node={n}' for n in required]
        from mesh.runtime.model_export_final import receipt_key
        terminal_keys={n:receipt_key(self.plan['run_id'],self.plan['generation'],n,intent=True,
                                    assignment_digest=getattr(self,'_terminal_assignment_digest',None)) for n in required}
        keys.extend(terminal_keys.values())
        heads = self._heads_for(keys) if required else {}
        self._progress_heads = heads
        declared = []
        for node in required:
            slot = cohort['slot_of'][node]
            signals = self._progress_signals(rows, node, heads)
            path = self._progress_path(node)
            previous = json.loads(path.read_text()) if path.exists() else None
            others = [n for n in required if n != node and n in present]
            fleet_steps = [int(r['completed_step']) for n in others for r in self._node_rows(rows, n)
                           if r.get('completed_step') is not None]
            fleet_median = int(statistics.median(fleet_steps)) if fleet_steps else None
            hold = self._hold_signal(rows, node)
            record = {'node': node, 'slot': int(slot), 'signals': signals, 'observed_at': now,
                      'fleet_median': fleet_median}
            terminal=heads.get(terminal_keys[node]) or {}
            if terminal:
                from mesh.runtime.model_export_final import verify_record
                try:terminal=verify_record(terminal_keys[node],terminal,run_id=self.plan['run_id'])
                except ValueError:terminal={}
            if (node in present and terminal.get('schema')=='model_export_final_intent_v1'
                    and terminal.get('run_id')==self.plan['run_id'] and terminal.get('generation')==self.plan['generation']
                    and terminal.get('node_id')==node and terminal.get('is_owner') is True
                    and int(terminal.get('completed_step',-1))==int(signals.get('hb_step') or -1)):
                record['terminal_export_present']=True
            advanced = previous is None or self._advanced(previous.get('signals'), signals)
            if advanced:
                record['changed_at'] = now
                record['fleet_median_at_change'] = fleet_median
            else:
                record['changed_at'] = float(previous.get('changed_at', now))
                record['fleet_median_at_change'] = previous.get('fleet_median_at_change')
                if record['fleet_median_at_change'] is None and fleet_median is not None:
                    record['fleet_median_at_change'] = fleet_median
            # Intentional hold accounting: first sighting since the last advance
            # (this clock, not the box's) bounds the hold; the last sighting
            # restarts the no-progress clock once the hold ends.
            if hold is not None:
                record['hold'] = hold
                first = None if (advanced or previous is None) else previous.get('hold_first_seen_at')
                record['hold_first_seen_at'] = float(first) if first is not None else now
                record['hold_last_seen_at'] = now
            elif previous is not None and previous.get('hold') is not None and not self._node_rows(rows, node):
                # The owner went silent WHILE held: a box writing 150 GB of shards
                # cannot land its (fsynced) heartbeat files, so the probe drops it
                # (n11, start019 wave). Carry the last hold forward; this clock's
                # hold_first_seen_at still bounds it (hold_max_s). A dead lineage
                # or an unreachable host is still fenced by _detect regardless.
                record['hold'] = dict(previous['hold'], carried=True)
                record['hold_first_seen_at'] = float(previous.get('hold_first_seen_at') or previous.get('hold_last_seen_at') or now)
                record['hold_last_seen_at'] = float(previous.get('hold_last_seen_at') or now)
            elif previous is not None and previous.get('hold_last_seen_at') is not None:
                record['hold_last_seen_at'] = float(previous['hold_last_seen_at'])
            atomic_json(path, record)
            if node in missing:
                continue  # liveness detection owns missing owners (it asks _stall_verdict)
            verdict = self._stall_verdict(node, slot, now, record=record)
            if verdict is None:
                continue
            state = SlotState(self.failover_dir, slot)
            if state.in_flight():
                continue
            self._rearm_completed_slot(state, node, now)
            suspect = state.read('suspect')
            if suspect is None or int(suspect.get('node', -1)) != int(node):
                state.write('suspect', {'slot': int(slot), 'node': int(node), 'first_missing_at': now,
                                        'mode': 'failover', 'stalled': True}, mutable=True)
            state.write('evidence', {'slot': int(slot), 'node': int(node), 'evidence': 'stalled', 'decided_at': now,
                                     'mode': 'failover', 'probe': None, 'stall': verdict,
                                     'first_missing_at': float(verdict['changed_at'])})
            self.alarm('owner_dead_evidence', slot=int(slot), node=int(node), evidence='stalled')
            self.alarm('owner_stalled', slot=int(slot), node=int(node), frozen_s=round(now - float(verdict['changed_at']), 1),
                       fleet_advanced=int(verdict['fleet_advanced']))
            declared.append(node)
        return declared

    def _stall_verdict(self, node, slot, now, record=None):
        """The bounded no-progress rule: signals unchanged for >= stall_after_s
        AND the fleet median advanced >= stall_steps since they last changed.
        None = not stalled (or the watch is blind: no fleet step view)."""
        if record is None:
            path = self._progress_path(node)
            if not path.exists():
                return None
            record = json.loads(path.read_text())
        changed_at = float(record.get('changed_at', now))
        hold, held_s = record.get('hold'), None
        frozen_since = changed_at
        if hold is not None and hold.get('kind')=='terminal_export' and record.get('terminal_export_present'):
            # Finished optimizer work + a durable terminal intent is not a
            # stalled trainer. Fresh presence is mandatory every tick. Actual
            # dead lineage/unreachable probes still take the _detect path.
            self.alarm('owner_awaiting_final_export',slot=int(slot),node=int(node),every_s=300.)
            return None
        if hold is not None and record.get('hold_first_seen_at') is not None:
            # A fresh intentional hold defers the rule while it is younger than
            # the bound on BOTH clocks; an overrun hold excuses nothing.
            held_s = now - float(record['hold_first_seen_at'])
            box_age = float(hold.get('age_s', 0.) or 0.)
            if held_s < float(self.cfg.hold_max_s) and box_age < float(self.cfg.hold_max_s):
                self.alarm('owner_held', slot=int(slot), node=int(node), every_s=300., kind=hold.get('kind'),
                           held_s=round(held_s, 1), box_age_s=round(box_age, 1))
                return None
            self.alarm('owner_hold_overrun', slot=int(slot), node=int(node), every_s=300., kind=hold.get('kind'),
                       held_s=round(held_s, 1), box_age_s=round(box_age, 1), bound_s=float(self.cfg.hold_max_s))
        elif record.get('hold_last_seen_at') is not None:
            # The hold ended: the first post-hold step gets the full bound to land.
            frozen_since = max(changed_at, float(record['hold_last_seen_at']))
        frozen_s = now - frozen_since
        if frozen_s < float(self.cfg.stall_after_s):
            return None
        median, at_change = record.get('fleet_median'), record.get('fleet_median_at_change')
        if median is None or at_change is None:
            self.alarm('owner_stall_watch_blind', slot=int(slot), node=int(node), every_s=300., frozen_s=round(frozen_s, 1))
            return None
        advanced = int(median) - int(at_change)
        if advanced < int(self.cfg.stall_steps):
            return None
        return {'changed_at': changed_at, 'frozen_s': round(frozen_s, 1), 'fleet_advanced': advanced,
                'fleet_median': int(median), 'signals': record.get('signals'),
                **({'hold': hold, 'held_s': round(held_s, 1)} if hold is not None else {})}

    def _maybe_stop_lineage(self, state, node, now):
        """MESH_OWNER_STALL_STOP=1: once the fence stands, ask the box (start-line
        STOP verb) to terminate exactly the lineage rooted at (run, generation,
        node); the receiver refuses without a delivered fence. Bounded retries."""
        evidence = state.read('evidence') or {}
        if not self.cfg.stall_stop or self.remote is None or evidence.get('evidence') != 'stalled':
            return
        if state.has('stop'):
            return
        fenced = state.read('fenced')
        if not fenced:
            return
        attempts = state.read('stop_attempts') or {'count': 0}
        if int(attempts['count']) >= int(self.cfg.stop_attempts):
            self.alarm('stalled_stop_gave_up', slot=state.slot, node=int(node), attempts=int(attempts['count']), every_s=600.)
            return
        from ops.fleet.start_line import STOP
        member = self._member_for(node)
        payload = {'lineage': {'C24_RUN_ID': self.plan['run_id'], 'MESH_FLEET_GENERATION': self.plan['generation'],
                               'C24_NODE_ID': str(int(node))},
                   'receipt': {k: fenced[k] for k in ('slot', 'node', 'retire_digest', 'retire_revision', 'activation_step')},
                   'directory': str(member.get('directory', '')), 'grace_s': float(self.cfg.stop_grace_s)}
        attempts['count'] = int(attempts['count']) + 1
        attempts['last_at'] = now
        state.write('stop_attempts', attempts, mutable=True)
        try:
            result = self.remote(member, STOP, payload)
        except Exception as exc:  # noqa: BLE001 - retried next tick, bounded
            self.alarm('stalled_stop_failed', slot=state.slot, node=int(node), detail=repr(exc)[:160])
            return
        if result.get('refused'):
            self.alarm('stalled_stop_refused', slot=state.slot, node=int(node), detail=str(result['refused'])[:160])
            return
        state.write('stop', dict(result, slot=state.slot, node=int(node), stopped_at=now, attempt=attempts['count']))
        self.alarm('stalled_lineage_stopped', slot=state.slot, node=int(node), terminated=result.get('terminated'),
                   killed=result.get('killed'))

    # ---------------------------------------------------------------- handoff
    def _handoff_request(self, cohort, rows, active, pending, now):
        path = self.failover_dir / HANDOFF_REQUEST
        if not path.exists():
            return
        request = json.loads(path.read_text())
        slot, to_node, nonce = int(request['slot']), int(request['to_node']), str(request['nonce'])
        state = SlotState(self.failover_dir, slot)
        intent = state.read('handoff_intent')
        if intent is not None and intent.get('nonce') == nonce:
            return  # consumed; the slot machine drives it
        if state.in_flight():
            self.alarm('handoff_in_flight', slot=slot, node=to_node)
            path.replace(path.with_name(f'handoff_request.{nonce}.rejected.json'))
            return
        base = self._base(active, pending)
        roster = plan_roster(self.plan)
        holder = {v: k for k, v in cohort['slot_of'].items()}.get(slot)
        problems = []
        if holder is None or holder not in cohort['required']:
            problems.append('slot has no live required holder')
        if str(to_node) not in roster or to_node in cohort['required'] or to_node in cohort['degraded']:
            problems.append('target is not a non-owner roster member')
        elif not roster[str(to_node)].get('cold') and not self._learner_fresh(rows, to_node):
            problems.append('target has no fresh heartbeats')
        if problems:
            self.alarm('handoff_target_invalid', slot=slot, node=to_node, detail='; '.join(problems))
            path.replace(path.with_name(f'handoff_request.{nonce}.rejected.json'))
            return
        # requested_step = C, the FINALITY step the retire will activate at
        # (checkpoint > certificate > genesis); the holder drains against it.
        # No finality yet: keep the request for a later tick (nothing published).
        survivors = [int(holder)] + [n for n in cohort['required'] if n != holder]
        finality = self._finality_step(survivors, slot=slot, base=base, rows=rows, now=now)
        if finality is None:
            self.alarm('handoff_deferred_no_finality', slot=slot, node=int(holder))
            return
        if not self._publish_certificate(state, finality):
            return
        step = int(finality['step'])
        intent = {'slot': slot, 'from_node': int(holder), 'to_node': to_node, 'nonce': nonce, 'mode': 'handoff',
                  'reason': str(request.get('reason', '')), 'published_at': now,
                  'writer_term': self._term(base, slot), 'requested_step': int(step),
                  'finality': self._finality_receipt(finality)}
        # The previous transition's receipts go to history BEFORE the new intent is persisted
        # (the intent receipt alone marks the request consumed -- Review round 3 #9), the OLD
        # handoff_intent/evidence FIRST and the TERMINAL receipts (aborted/done) LAST: a crash
        # at any point leaves a slot the next tick proceeds from -- while a terminal receipt
        # stands the slot is not in flight, once they are gone nothing is (the old intent
        # would otherwise make the slot look in flight until it timed out -- Review round 4
        # #6); archiving is idempotent (a duplicate history line at worst). ``ceremony`` is
        # a completed cold adoption's receipt: left standing it would report the next cold
        # target's ceremony as already running.
        for stale in PREVIOUS_TRANSITION_RECEIPTS:
            state.archive(stale)
        for stale in TRANSITION_SCRATCH_RECEIPTS:
            state.archive(stale)
        retracted = state.read('retracted')
        if retracted and not retracted.get('standing'):
            # the previous attempt's retraction is moot: this head supersedes it at the term
            state.write('retracted', dict(retracted, standing=True, at=now, superseded=True), mutable=True)
        state.write('handoff_intent', intent)
        self._publish_intent(state, mode='handoff', holder=int(holder), adopter=to_node,
                             writer_term=intent['writer_term'], requested_step=int(step),
                             finality=intent['finality'])
        self.alarm('handoff_drain_requested', slot=slot, node=int(holder), target=to_node)

    def _await_drain(self, state, base, now):
        intent = state.read('handoff_intent')
        if state.has('drained'):
            return True
        record = _head(self.client, drained_head_key(state.slot))
        # Trainer contract: holder_drained:1 bound on (slot, writer_term, node) -- never a
        # tombstoned (``abandoned``) drain, and, when the trainer stamped the request it
        # answered (``intent_nonce``), only THIS request's: an aborted attempt of the same
        # slot leaves the term unchanged, so a drain for it must not fence the holder again
        # without a fresh drain (Review round 3 #4). Older trainers stamp no nonce.
        bound_nonce = str((record or {}).get('intent_nonce', '') or '')
        if (record and record.get('schema') == DRAINED_SCHEMA and int(record.get('slot', -1)) == state.slot
                and int(record.get('node', -1)) == int(intent['from_node'])
                and int(record.get('writer_term', -1)) == int(intent['writer_term'])
                and not record.get('abandoned')
                and (not bound_nonce or bound_nonce == str(intent.get('nonce', '')))):
            state.write('drained', {'slot': state.slot, 'node': int(intent['from_node']), 'nonce': intent['nonce'],
                                    'writer_term': int(intent['writer_term']), 'drained_step': int(record.get('step', 0) or 0),
                                    'digest': str(record.get('digest') or ''),
                                    'warm_state_keys': sorted((record.get('warm_state') or {}).keys()),
                                    # the escrow cids + drain-time bank tuples: carried by the post-retirement
                                    # failover-style intent so the adopter still applies the warm state
                                    'warm_state': {str(k): str(v) for k, v in (record.get('warm_state') or {}).items()},
                                    'bank': {str(k): list(v) for k, v in (record.get('bank') or {}).items()},
                                    'exported_by': {str(k): int(v) for k, v in (record.get('exported_by') or {}).items()},
                                    'masters_included': bool(record.get('masters_included')), 'acked_at': now,
                                    'mode': 'handoff'})
            self.alarm('handoff_drained', slot=state.slot, node=int(intent['from_node']))
            return True
        if now - float(intent['published_at']) >= self.cfg.handoff_drain_timeout_s:
            # Abort BEFORE any CAS and RETRACT the intent: the trainers complete an
            # intent-only handoff on their own (the adopter proposes + activates once the
            # holder drained), so a head left standing after this abort let them move
            # the map minutes later while aborted.json said it was untouched (CPU soak
            # 2026-09-12). The retraction keeps the key and writer term, carries mode
            # "withdrawn" and names nobody: a drained holder abandons its drain, the
            # adopter never proposes. Written durably as ``retracted``; the head put is
            # retried every tick until the relay holds it (a later handoff of the slot
            # advances the term and supersedes it).
            # the retraction is recorded (standing False) BEFORE the abort receipt: a crash
            # in between must leave replayable work, never an aborted slot whose intent
            # still stands (Review round 2 #7)
            self._retract_intent(state, intent, now, put=False)
            state.write('aborted', {'slot': state.slot, 'reason': 'handoff_drain_timeout', 'nonce': intent['nonce'],
                                    'writer_term': int(intent['writer_term']), 'aborted_at': now, 'mode': 'handoff'})
            self._finish_request(state, 'aborted')
            self.alarm('handoff_drain_timeout', slot=state.slot, node=int(intent['from_node']))
            self._retract_intent(state, intent, now)
        return False

    def _retract_completed_intent(self, state, mode, now, *, put=True):
        """A COMPLETED transition's ``promotion_intent:slot=S`` head outlives the map
        change: every trainer parses it against the new ACTIVE (the block maps to the
        adopter now) and logs ``promotion_trigger_refused intent_holder_mismatch`` at
        every poll (owner-full soak 2026-09-12, scratchpad/soak_pf). Replace it the way
        the abort path does -- same key and writer term, mode ``withdrawn``, names
        nobody, ``reason`` = ``<mode>_complete`` -- so the trainers treat it as
        terminal; a failed put is retried every tick by ``_retract_pending`` and a later
        transition of the slot advances the term and supersedes it."""
        standing = state.read('intent') or {}
        if not standing or str(standing.get('mode', '')) == MODE_WITHDRAWN:
            return
        # the post-retirement (failover-style) head of a handoff carries no nonce: the
        # retraction names the handoff REQUEST it completed, so the retry loop
        # (_retract_pending) recognizes it as this transition's and never as superseded
        nonce = standing.get('nonce') or (state.read('handoff_intent') or {}).get('nonce', '')
        shim = {'writer_term': standing.get('writer_term'), 'requested_step': standing.get('requested_step', 0),
                'from_node': standing.get('holder_node', -1), 'nonce': nonce}
        try:
            self._retract_intent(state, shim, now, put=put, reason=f'{mode}_complete')
        except Exception as exc:  # noqa: BLE001 - the transition IS done; the retraction is retried
            self.alarm('intent_retraction_failed', slot=state.slot, detail=repr(exc)[:160])

    def _retract_intent(self, state, intent, now, *, put=True, reason='handoff_drain_timeout'):
        record = {'schema': INTENT_SCHEMA, 'mode': MODE_WITHDRAWN, 'checkpoint_slot': int(state.slot),
                  'writer_term': int(intent['writer_term']), 'requested_step': int(intent.get('requested_step', 0) or 0),
                  'holder_node': int(intent['from_node']), 'adopter_node': -1, 'nonce': str(intent.get('nonce', '') or ''),
                  'reason': str(reason)}
        if not put:
            state.write('retracted', {'slot': state.slot, 'record': record, 'standing': False, 'at': now}, mutable=True)
            return False
        try:
            standing = self.client.put_head(intent_head_key(state.slot), record)
        except Exception as exc:  # noqa: BLE001 - retried by _retract_pending below
            self.alarm('intent_retraction_failed', slot=state.slot, detail=repr(exc)[:160])
            state.write('retracted', {'slot': state.slot, 'record': record, 'standing': False, 'at': now}, mutable=True)
            return False
        held = standing.get(intent_head_key(state.slot)) == json.dumps(record, sort_keys=True)
        state.write('retracted', {'slot': state.slot, 'record': record, 'standing': bool(held), 'at': now}, mutable=True)
        if held:
            state.write('intent', dict(record, published_at=now), mutable=True)
            self.alarm('handoff_intent_retracted', slot=state.slot, node=int(intent['from_node']), writer_term=int(intent['writer_term']))
        else:
            self.alarm('intent_retraction_superseded', slot=state.slot, detail=str(standing.get(intent_head_key(state.slot)))[:160])
        return held

    def _retract_pending(self, now):
        """Retractions whose head put failed: retried every tick until the relay holds
        the record (or a higher-term intent superseded it)."""
        if not self.failover_dir.is_dir():
            return
        for path in sorted(self.failover_dir.iterdir()):
            if not path.is_dir() or not path.name.isdigit():
                continue
            state = SlotState(self.failover_dir, int(path.name))
            retracted = state.read('retracted')
            if not retracted or retracted.get('standing'):
                continue
            record = retracted.get('record') or {}
            if not record:
                continue
            # a NEWER handoff of the slot (another nonce, or a head the coordinator itself
            # published after the retraction) is never overwritten by replaying an old
            # retraction at the same term (Review round 2 #8): the retraction is superseded
            current = state.read('handoff_intent') or {}
            if current and str(current.get('nonce', '')) != str(record.get('nonce', '')) and not state.has('aborted'):
                state.write('retracted', dict(retracted, standing=True, at=now, superseded=True), mutable=True)
                continue
            try:
                head = _head(self.client, intent_head_key(state.slot)) or {}
            except Exception:  # noqa: BLE001
                head = {}
            try:
                higher = bool(head) and int(head.get('writer_term', -1)) > int(record.get('writer_term', -1))
            except (TypeError, ValueError):
                higher = False
            if higher:
                state.write('retracted', dict(retracted, standing=True, at=now, superseded=True), mutable=True)
                continue
            try:
                standing = self.client.put_head(intent_head_key(state.slot), record)
            except Exception as exc:  # noqa: BLE001
                self.alarm('intent_retraction_failed', slot=state.slot, detail=repr(exc)[:160])
                continue
            held_json = standing.get(intent_head_key(state.slot))
            held = held_json == json.dumps(record, sort_keys=True)
            superseded = False
            if not held and held_json:
                try:
                    superseded = int(json.loads(held_json).get('writer_term', -1)) > int(record.get('writer_term', -1))
                except (TypeError, ValueError):
                    superseded = False
            if held or superseded:
                state.write('retracted', dict(retracted, standing=True, at=now, superseded=superseded), mutable=True)
                if held:
                    state.write('intent', dict(record, published_at=now), mutable=True)
                    self.alarm('handoff_intent_retracted', slot=state.slot, node=int(record.get('holder_node', -1)),
                               writer_term=int(record.get('writer_term', -1)))

    def _finish_request(self, state, outcome):
        path = self.failover_dir / HANDOFF_REQUEST
        intent = state.read('handoff_intent') or {}
        if path.exists():
            request = json.loads(path.read_text())
            if request.get('nonce') == intent.get('nonce'):
                path.replace(path.with_name(f"handoff_request.{request['nonce']}.{outcome}.json"))

    # ------------------------------------------------------------ slot machine
    def _slot_phase(self, slot, node, active, pending, base):
        if pending is not None and slot in (set(pending.retired_slot_set) - set(base.retired_slot_set)):
            return 'fenced'
        if active is not None and slot in active.retired_slot_set:
            if pending is not None and slot not in pending.retired_slot_set:
                return 'proposed'
            return 'retired'
        if active is not None and node is not None and int(active.node_of(slot)) != int(node):
            return 'active'
        return 'none'

    def _advance_all(self, active, pending, cohort, rows, present, now, paused):
        report = {}
        if not self.failover_dir.is_dir():
            return report
        for path in sorted(self.failover_dir.iterdir()):
            if not path.is_dir() or not path.name.isdigit():
                continue
            state = SlotState(self.failover_dir, int(path.name))
            if state.has('aborted') and not state.has('done') and active is not None:
                # the trainers may complete an intent-only handoff on their own after the
                # coordinator aborted (the retraction reaches a box that already CAS'd too
                # late): the ACTIVE observation supersedes the abort so status/lease/receipts
                # agree with the map (never a "map untouched" claim beside a moved block)
                aborted = state.read('aborted') or {}
                intent = state.read('handoff_intent') or {}
                try:
                    holder_now = int(active.node_of(state.slot))
                except Exception:  # noqa: BLE001
                    holder_now = None
                if aborted.get('mode') == 'handoff' and intent and holder_now == int(intent.get('to_node', -1)) \
                        and holder_now != int(intent.get('from_node', -1)):
                    state.record('active', {'slot': state.slot, 'adopter': holder_now, 'mode': 'handoff',
                                            'adoption_digest': assignment_digest(active), 'revision': int(active.revision),
                                            'at_step': int(active.activation_step), 'observed_at': now, 'after_abort': True})
                    state.record('done', {'slot': state.slot, 'adopter': holder_now, 'mode': 'handoff',
                                          'from_node': int(intent['from_node']), 'completed_at': now, 'after_abort': True})
                    self.alarm('handoff_completed_after_abort', slot=state.slot, node=holder_now)
                    report[path.name] = 'done'
                    continue
            if state.has('done') or state.has('aborted') or not state.in_flight():
                if state.has('done'):
                    report[path.name] = 'done'
                elif state.has('aborted'):
                    report[path.name] = 'aborted'
                elif state.has('suspect'):
                    report[path.name] = 'suspect'
                continue
            try:
                report[path.name] = self._advance(state, active, pending, cohort, rows, present, now, paused)
            except Exception as exc:  # noqa: BLE001 - one slot must not stop the loop
                self.alarm('failover_step_error', slot=state.slot, detail=repr(exc)[:200])
                report[path.name] = 'error'
        return report

    def _phase_deadline(self, state, phase, now):
        """Durable wall budget, never renewed by coordinator restart or retries."""
        receipt = state.read('phase_deadline') or {}
        if receipt.get('phase') != phase:
            receipt = {'phase': phase, 'entered_at': now, 'deadline': now + self.cfg.phase_timeout_s}
            state.write('phase_deadline', receipt, mutable=True)
        expired = now >= float(receipt['deadline'])
        if expired:
            self.alarm('failover_phase_deadline', slot=state.slot, phase=phase,
                       age_s=now-float(receipt['entered_at']), every_s=60.)
        return expired

    def _exclude_unavailable_adopter(self, state, node, now, *, term_floor, reason='unavailable'):
        """F4: an adopter replaced in THIS failover stays excluded for the life of the
        failover (the ledger is archived only when the slot's next transition starts):
        the walk visits every eligible learner in rank order before any is re-admitted.
        Every reselection is counted; ``term_floor`` grows by one per reselection."""
        failed = state.read('unavailable_adopters') or {'nodes': {}, 'term_floor': 0}
        failed.setdefault('nodes', {})[str(node)] = now
        failed.setdefault('reasons', {})[str(node)] = str(reason)
        if str(reason) in ADOPTER_REFUSED_VERDICTS or str(reason) in ('lineage_dead', 'unreachable', 'fenced_dead'):
            # refused (or fenced dead after its CAS): never re-admitted within this failover
            refused = set(int(n) for n in failed.get('refused') or [])
            refused.add(int(node))
            failed['refused'] = sorted(refused)
        failed['term_floor'] = max(int(failed.get('term_floor', 0)), int(term_floor))
        failed['reselections'] = int(failed.get('reselections', 0)) + 1
        history = list(failed.get('history') or [])[-31:]
        history.append({'node': int(node), 'reason': str(reason), 'at': now, 'term_floor': int(failed['term_floor'])})
        failed['history'] = history
        state.write('unavailable_adopters', failed, mutable=True)
        self.alarm('adopter_reselected', slot=state.slot, node=int(node), term_floor=failed['term_floor'],
                   why=str(reason), reselections=int(failed['reselections']))
        if int(failed['reselections']) >= int(self.cfg.adopter_max_reselections):
            self.alarm('failover_livelock', slot=state.slot, reselections=int(failed['reselections']),
                       term_floor=int(failed['term_floor']),
                       detail='reselection bound reached: only a refusal or a proven death reselects from now on')

    def _advance(self, state, active, pending, cohort, rows, present, now, paused):
        base = self._base(active, pending)
        node, mode = state.node(), state.mode()
        phase = self._slot_phase(state.slot, node, active, pending, base)
        expired = self._phase_deadline(state, phase, now)
        if mode == 'handoff' and phase == 'none' and not self._await_drain(state, base, now):
            return 'draining'
        if phase == 'none':
            if paused:
                return 'paused'
            return self._fence(state, base, node, mode, cohort, present, pending, now)
        if phase == 'fenced':
            # Observation receipts are write-once: the acting pass (our own CAS)
            # or the first observer after a restart records it, never twice.
            state.record('fenced', {'slot': state.slot, 'node': int(node), 'mode': mode,
                                    'retire_digest': assignment_digest(pending), 'retire_revision': int(pending.revision),
                                    'activation_step': int(pending.activation_step), 'observed_at': now,
                                    'finality': (state.read('handoff_intent') or {}).get('finality')})
            self._maybe_stop_lineage(state, node, now)
            if paused:
                return 'paused'  # the fence stands (leases continue); nothing advances
            return self._activate_retire(state, pending, now, base=base, present=present)
        if phase == 'retired':
            fenced = state.read('fenced') or {}
            state.record('retired', {'slot': state.slot, 'node': int(node), 'mode': mode,
                                     'retire_digest': assignment_digest(active), 'retire_revision': int(active.revision),
                                     'at_step': int(active.activation_step), 'observed_at': now,
                                     'finality': fenced.get('finality')})
            self._maybe_stop_lineage(state, node, now)
            if paused:
                return 'retired_paused'
            self._consume_retry(state, None)
            return self._adopt(state, base, node, mode, cohort, rows, active, now)
        if phase == 'proposed':
            adopter = int(pending.node_of(state.slot))
            if self._consume_retry(state, pending) or self._pending_burned(pending, base):
                return self._adopt(state, base, node, mode, cohort, rows, active, now, burned=pending)
            fenced_receipt = state.read('adopter_fenced') or {}
            if fenced_receipt and str(fenced_receipt.get('digest', '')) == assignment_digest(pending) \
                    and not fenced_receipt.get('withdrawn'):
                # a fence decided earlier (provisional receipt, or the call failed): replay
                # it -- the death proof is on the receipt, never re-derived from a new probe
                return self._fence_dead_adopter(state, pending, adopter, fenced_receipt.get('proof') or {}, now)
            if expired and not self._learner_fresh(rows, adopter):
                proof = self.probe(adopter)
                # A PENDING may already be installing. Fence it only with positive death
                # evidence and never manufacture its retry directive: the dead adopter's
                # PENDING is WITHDRAWN at the authority (adopter_fence:1, atomic against a
                # late activation), then the block is adopted afresh chained onto the ACTIVE
                # retirement at a strictly higher term (2026-09-23 review P1: trainers never
                # chain a retry over a PENDING no directive names).
                if proof.get('reachable') and not proof.get('lineage_pids'):
                    return self._fence_dead_adopter(state, pending, adopter,
                                                    dict(proof, evidence='lineage_dead', observed_at=now), now)
                if not proof.get('reachable'):
                    seen = state.read('adopter_unreachable') or {}
                    if int(seen.get('node', -1)) != adopter or str(seen.get('digest', '')) != assignment_digest(pending):
                        seen = {'node': adopter, 'digest': assignment_digest(pending), 'first_at': now}
                        state.write('adopter_unreachable', seen, mutable=True)
                    if now - float(seen['first_at']) >= self.cfg.unreachable_after_s:
                        return self._fence_dead_adopter(
                            state, pending, adopter,
                            dict(proof, evidence='unreachable', first_unreachable_at=float(seen['first_at']),
                                 observed_at=now), now)
                self.alarm('adopter_unavailable_pending', slot=state.slot, node=adopter, every_s=60.)
            chosen = state.read('adopter')
            if (state.read('proposed') or {}).get('adoption_digest') != assignment_digest(pending):
                state.write('proposed', {'slot': state.slot, 'adopter': adopter, 'mode': mode,
                                         'adoption_digest': assignment_digest(pending), 'revision': int(pending.revision),
                                         'activation_step': int(pending.activation_step), 'observed_at': now}, mutable=True)
            if chosen and int(chosen['adopter']) != adopter:
                # The CAS winner is a LIVE, undirected PENDING (e.g. the first adopter won
                # while a reselected intent named another node, 2026-09-23 slot 0): the
                # winner stands. Rebind the choice and the intent to it so no other trainer
                # is invited to chain a retry over a live attempt.
                self.alarm('adopter_disagrees', slot=state.slot, node=adopter, chosen=int(chosen['adopter']))
                self._rebind_to_pending(state, pending, adopter, node, mode, now)
                return 'proposed'
            intent = state.read('intent') or {}
            if intent and int(intent.get('adopter_node', -1)) == adopter and not intent.get('pending_digest'):
                # Bind the standing intent to the PENDING the adopter proposed (the standing
                # head's own mode: a drained handoff adopts failover-style after the retirement).
                self._publish_intent(state, mode=str(intent.get('mode') or mode), holder=int(intent['holder_node']), adopter=adopter,
                                     writer_term=self._term_of_record(pending, state.slot),
                                     requested_step=int(intent['requested_step']),
                                     failure_proof=intent.get('failure_proof'),
                                     pending_digest=assignment_digest(pending), finality=intent.get('finality'),
                                     extra={k: intent[k] for k in WARM_INTENT_KEYS if k in intent})
            proposed = state.read('proposed') or {}
            verdict, detail = self._adopter_progress_verdict(
                state, adopter, float(proposed.get('proposed_at', proposed.get('observed_at', now))),
                float(self.cfg.adopter_install_timeout_s), now)
            if verdict in ('stalled', 'no_progress', 'retries_exhausted', 'aborted_terminal'):
                # Existing conditional fence races safely with activation; no trainer retry is invented.
                return self._fence_dead_adopter(state, pending, adopter,
                                               dict(detail, evidence=verdict, observed_at=now), now)
            self._refresh_pending_adoption_finality(state, pending, active, node, cohort, rows, now)
            return 'proposed'
        if phase == 'active':
            adopter = int(active.node_of(state.slot))
            failed_after = _head(self.client, retry_head_key(state.slot)) if self.client is not None else None
            if failed_after and failed_after.get('schema') == RETRY_SCHEMA \
                    and str(failed_after.get('against_digest', '')) == assignment_digest(active) \
                    and int(failed_after.get('node', -1)) == adopter:
                # The adopter failed AFTER its relay activation (its role flip tore and the
                # box shut down): the ACTIVE record names a dead owner. Never 'done' -- this
                # is an OWNER failure of the adopter, recovered by fencing/retiring its block
                # and adopting elsewhere, never by "never activated" retry semantics.
                return self._adopter_failed_after_activation(state, active, adopter, failed_after, now)
            state.record('active', {'slot': state.slot, 'adopter': adopter, 'mode': mode,
                                    'adoption_digest': assignment_digest(active), 'revision': int(active.revision),
                                    'at_step': int(active.activation_step), 'observed_at': now})
            if mode == 'handoff':
                # the retraction OBLIGATION is durable before the terminal receipt: a crash in
                # between leaves replayable work for _retract_pending (a done slot is never
                # advanced again), never a completed handoff whose head still stands
                self._retract_completed_intent(state, mode, now, put=False)
            state.record('done', {'slot': state.slot, 'adopter': adopter, 'mode': mode, 'from_node': node,
                                  'completed_at': now})
            if mode == 'handoff':
                self._finish_request(state, 'done')
            self.alarm('owner_transition_complete', slot=state.slot, node=adopter, mode=mode)
            if mode == 'handoff':
                # a completed FAILOVER keeps its head (the proof + pending binding stay
                # auditable; the trainers treat a head ACTIVE already satisfies as terminal)
                self._retract_completed_intent(state, mode, now)
            return 'done'
        return phase

    def _fence(self, state, base, node, mode, cohort, present, pending, now):
        if mode == 'failover' and not state.has('evidence'):
            return 'suspect'
        if pending is not None:
            # A standing PENDING for another block takes the relay's single PENDING slot.
            # ``burned``: its adopter abandoned it (retries.json of ITS slot names the digest)
            # -- the chain waits for a replacement adopter of THAT block; this slot's holder
            # drain (handoff) proceeds meanwhile on the trainer, only the fence waits here.
            self.alarm('pending_conflict', slot=state.slot, detail=assignment_digest(pending),
                       burned=self._pending_burned(pending, base))
            return 'blocked_pending'
        intent = state.read('handoff_intent') or {}
        if mode == 'handoff' and intent.get('finality'):
            # The holder drained against this finality step; retire at it.
            finality = dict(intent['finality'])
            step = int(finality['step'])
        else:
            survivors = [n for n in present if n != node]
            found = self._finality_step(survivors, slot=state.slot, base=base, rows=getattr(self, 'last_rows', []), now=now)
            if found is None:
                self.alarm('fence_deferred_no_finality', slot=state.slot, node=int(node),
                           sources=list(self.cfg.finality_sources),
                           certificate=self._certificate_refusals.get(int(state.slot)),
                           base_activation_step=int(base.activation_step))
                return 'fence_deferred'
            if not self._publish_certificate(state, found):
                return 'fence_deferred'
            finality, step = self._finality_receipt(found), int(found['step'])
        try:
            result = self.client.propose_retire(slot=state.slot, activation_step=step, generation=self.cfg.generation,
                                                owner_modulus=int(base.owner_modulus), node_span=int(base.node_span))
        except Exception as exc:  # noqa: BLE001
            self.alarm('retire_proposal_failed', slot=state.slot, node=int(node), detail=repr(exc)[:200])
            return 'fence_failed'
        if not result.get('won'):
            self.alarm('retire_cas_lost', slot=state.slot, node=int(node), detail=str(result.get('standing_json', ''))[:160])
            return 'fence_lost'
        state.write('fenced', {'slot': state.slot, 'node': int(node), 'mode': mode,
                               'retire_digest': result['candidate_digest'], 'retire_revision': int(result['revision']),
                               'activation_step': int(step), 'commit_slots': finality.get('commit_slots'),
                               'finality': finality, 'proposed_at': now})
        self.alarm('owner_block_fenced', slot=state.slot, node=int(node), mode=mode, activation_step=int(step),
                   finality=str(finality['kind']))
        return 'fenced'

    def _pending_burned(self, pending, base):
        """Whether the standing PENDING was abandoned by its adopter: the slot it
        moves has a ``retries.json`` item against its digest (the trainer's
        ``promotion_retry:slot=S`` directive consumed by ``_consume_retry``)."""
        try:
            digest_value = assignment_digest(pending)
            moved = [b for b, _ in pending.checkpoint_slot_to_node
                     if int(pending.node_of(b)) != int(base.node_of(b))
                     or (b in base.retired_slot_set and b not in pending.retired_slot_set)]
            for block in moved:
                retries = SlotState(self.failover_dir, int(block)).read('retries') or {'items': []}
                if any(str(item.get('against_digest', '')) == digest_value for item in retries.get('items', [])):
                    return True
        except Exception:  # noqa: BLE001 - observation only, never stops the tick
            return False
        return False

    def _note_pending_chain(self, active, pending):
        """Remember every standing adoption PENDING under the slot it adopts (an
        observation-ORDERED list of {digest, record, noted_at} in
        ``failover/<slot>/pending_chain.json``; the newest MAX_PENDING_CHAIN kept, the
        oldest observation evicted first -- a JSON object would come back key-sorted)
        so a higher-term retry chained onto a burned one can be verified back to the
        ACTIVE by the cohort and by every trainer's lease gate
        (start_line.owner_cohort). A retirement PENDING is never chained onto (the
        relay refuses retire+remap) and is not recorded; a record already noted is
        left untouched (no rewrite per tick)."""
        if pending is None:
            return
        try:
            base = self._base(active, pending)
            digest_value = assignment_digest(pending)
            adopted = [b for b, _ in pending.checkpoint_slot_to_node
                       if int(pending.node_of(b)) != int(base.node_of(b))
                       or (b in base.retired_slot_set and b not in pending.retired_slot_set)]
        except Exception:  # noqa: BLE001 - observation only, never stops the tick
            return
        for block in adopted:
            state = SlotState(self.failover_dir, int(block))
            records = list((state.read('pending_chain') or {}).get('records') or [])
            if any(item.get('digest') == digest_value for item in records):
                continue
            records.append({'digest': digest_value, 'record': pending.to_json_dict(), 'noted_at': self.clock.time()})
            state.write('pending_chain', {'records': records[-MAX_PENDING_CHAIN:]}, mutable=True)

    def _pending_chain(self, active, pending):
        """The intermediate records a chained-retry PENDING descends from (parent-first,
        down to the record chained onto the ACTIVE), from the ``pending_chain`` receipts
        written while each stood as the PENDING. [] when the PENDING chains onto the
        ACTIVE directly or the chain is not fully known (the cohort then fails closed
        exactly as before)."""
        if pending is None:
            return []
        target = assignment_digest(self._base(active, pending))
        expected = str(pending.prev_digest)
        if expected == target:
            return []
        known = {}
        if self.failover_dir.is_dir():
            for path in sorted(self.failover_dir.iterdir()):
                if path.is_dir() and path.name.isdigit():
                    receipt = SlotState(self.failover_dir, int(path.name)).read('pending_chain') or {}
                    for item in receipt.get('records') or []:
                        if isinstance(item, dict) and item.get('digest') and isinstance(item.get('record'), dict):
                            known[str(item['digest'])] = item['record']
        chain = []
        while expected in known and len(chain) < MAX_PENDING_CHAIN:
            record = known[expected]
            chain.append(record)
            expected = str(record.get('prev_digest', ''))
            if expected == target:
                return chain
        return []

    def _activate_retire(self, state, pending, now, *, base=None, present=()):
        fenced = state.read('fenced')
        try:
            self.client.activate(digest=fenced['retire_digest'], at_step=int(fenced['activation_step']))
        except Exception as exc:  # noqa: BLE001 - the relay names its fence
            self.alarm('retire_activation_refused', slot=state.slot, node=int(fenced['node']), detail=repr(exc)[:200])
            if not self._recertify_retire(state, fenced, exc, now, base=base, present=present):
                return 'fenced'
            fenced = state.read('fenced')
            try:
                self.client.activate(digest=fenced['retire_digest'], at_step=int(fenced['activation_step']))
            except Exception as exc2:  # noqa: BLE001 - next tick rebuilds again
                self.alarm('retire_activation_refused', slot=state.slot, node=int(fenced['node']), detail=repr(exc2)[:200])
                return 'fenced'
        try:
            self.client.mirror()
        except Exception:  # noqa: BLE001 - best effort spread
            pass
        return 'retire_activated'

    def _recertify_retire(self, state, fenced, refusal, now, *, base, present):
        """A standing retire PENDING whose CERTIFICATE the relay refuses as no longer
        final (``at_step_not_finalized``: its signers moved on while this coordinator
        was paused/restarted):
        rebuild the certificate from the survivors' CURRENT attestations at a step
        S' >= the PENDING's activation_step, republish it (term-monotonic head, same
        block term) and move the fenced receipt to S'. The relay accepts activation
        AT S' (>= activation_step, certificate at S'); the adoption then activates
        under the same S' (``_adopt`` reads relay heads). Returns True when the
        receipt moved. Rebuilds only certificate finality; relay boundary recovery
        also handles a refresh that selected a checkpoint."""
        if base is None or 'at_step_not_finalized' not in repr(refusal):
            return False
        finality = self._relay_finality(state.slot, fenced['activation_step'], fenced.get('finality'))
        if int(finality['step']) > int(fenced['activation_step']):
            state.write('fenced', dict(fenced, activation_step=int(finality['step']), finality=finality))
            return True  # retry the relay's standing boundary before rebuilding
        attempted = state.read('recertify_attempt') or {}
        if now - float(attempted.get('at', float('-inf'))) < RECERTIFY_EVERY_S:
            return False
        state.write('recertify_attempt', {'at': now}, mutable=True)
        absent = 'certificate:absent' in repr(refusal)
        node = int(fenced['node'])
        survivors = [int(n) for n in present if int(n) != node]
        found = self._finality_step(survivors, slot=state.slot, base=base, rows=getattr(self, 'last_rows', []), now=now)
        if found is None or str(found['kind']) not in (KIND_CERTIFICATE, KIND_CHECKPOINT):
            return False
        step = int(found['step'])
        if step < int(fenced['activation_step']):
            return False   # the relay requires at_step >= the PENDING's activation_step
        if not absent and str(found['kind']) == KIND_CERTIFICATE and found.get('certificate_digest') == finality.get('certificate_digest'):
            return False   # nothing newer to offer (the relay refused THIS certificate)
        if not self._publish_certificate(state, found, force=absent):
            return False
        receipt = self._finality_receipt(found)
        state.write('fenced', dict(fenced, activation_step=step, finality=receipt, recertified_at=now,
                                   commit_slots=receipt.get('commit_slots')))
        self.alarm('retire_certificate_refreshed', slot=state.slot, node=node, activation_step=step,
                   previous_step=int(fenced['activation_step']))
        return True

    def _adopter_limits(self):
        return {'max_quarantined_keys': int(self.cfg.adopter_max_quarantined_keys),
                'max_evl_lag_s': float(self.cfg.adopter_max_evl_lag_s),
                'max_step_lag': int(self.cfg.adopter_max_step_lag)}

    def _keys_behind(self, slot, dead_node, nodes, cohort):
        """{node: keys of block ``slot`` whose attested (base, scale) is below the
        reference} from the ``finality_attest`` heads every trainer already publishes
        (expert_frontier per block). The reference is the element-wise max over every
        attestation read (the dead holder's last one -- its own bank, i.e. the relay
        head it published -- and every live holder's and candidate's). None for a node
        without an attestation (ranked after measured ones, never gated)."""
        if self.client is None or not nodes:
            return {}
        wanted = sorted({int(n) for n in nodes} | {int(dead_node)} | {int(n) for n in cohort.get('required', ())})
        heads = self._heads_for([attest_key(n) for n in wanted])
        frontiers = {}
        for n in wanted:
            head = heads.get(attest_key(n)) or {}
            block = (head.get('expert_frontier') or {}).get(str(int(slot)))
            if isinstance(block, dict):
                frontiers[n] = {str(k): tuple(int(x) for x in v) for k, v in block.items() if isinstance(v, (list, tuple))}
        reference = {}
        for block in frontiers.values():
            for key, value in block.items():
                if key not in reference or value > reference[key]:
                    reference[key] = value
        out = {}
        for n in nodes:
            block = frontiers.get(int(n))
            if block is None or not reference:
                out[int(n)] = None
                continue
            out[int(n)] = sum(1 for key, value in reference.items() if block.get(key) is None or block[key] < value)
        return out

    def _adopter_ranking(self, cohort, rows, dead_node, exclude=(), slot=None, now=None):
        """F1: every warm candidate with its readiness verdict, best first
        (failover_profile.adopter_candidates: standby, keys behind the head, EVL lag,
        -completed_step, plan learner before joiner, node)."""
        from mesh.runtime.failover_profile import adopter_candidates
        now = self.clock.time() if now is None else now
        roster = self._roster()
        owners = set(cohort['required']) | set(cohort['degraded']) | {int(dead_node)} | {int(n) for n in exclude}
        fresh = {}
        for node_str, member in roster.items():
            n = int(node_str)
            if member.get('role') == 'learner' and not member.get('cold') and n not in owners:
                fresh[n] = self._learner_fresh(rows, n)
        behind = {}
        if slot is not None:
            behind = self._keys_behind(slot, dead_node, [n for n, ok in fresh.items() if ok], cohort)
        candidates = adopter_candidates(roster, rows, owners=owners, fresh=lambda n: fresh.get(int(n), False),
                                        slot=slot, keys_behind=behind, limits=self._adopter_limits(),
                                        require_capability=bool(self.plan.get('required_capabilities')),
                                        require_owner_capacity=bool((self.plan.get('owner_loss') or {})
                                                                    .get('require_owner_capacity')))
        for item in candidates:
            if item['joiner'] and item['eligible']:
                why = self._joiner_acknowledged(item['node'], cohort, rows)
                if why:
                    # never a naming race: a joiner is eligible only once the roster is prepared
                    item['eligible'] = False
                    item['reason'] = 'roster: ' + why
        candidates.sort(key=lambda i: (0 if i['eligible'] else 1, i['rank']))
        return candidates

    def _choose_adopter(self, cohort, rows, dead_node, exclude=(), slot=None, now=None, measure_since=None):
        roster = self._roster()
        owners = set(cohort['required']) | set(cohort['degraded']) | {int(dead_node)} | {int(n) for n in exclude}
        candidates = self._adopter_ranking(cohort, rows, dead_node, exclude=exclude, slot=slot, now=now)
        self._last_ranking = {'slot': slot, 'candidates': [
            {k: i.get(k) for k in ('node', 'eligible', 'reason', 'keys_behind_head', 'evl_lag_s', 'completed_step',
                                   'step_s', 'quarantined_excess', 'joiner', 'standby', 'rank_measured', 'rank')}
            for i in candidates]}
        eligible = [i for i in candidates if i['eligible']]
        now = self.clock.time() if now is None else now
        unmeasured = [i for i in eligible if i.get('sync') and not i.get('rank_measured')]
        if (eligible and measure_since is not None and unmeasured
                and now - float(measure_since) < float(self.cfg.adopter_measure_wait_s)):
            # F1: the trainers attest expert sync but some eligible box has not had EVERY rank
            # measure the retired block yet (the per-rank listing starts at their first poll
            # after the retirement): never name on the leader-only frontier, and never let the
            # box that merely MEASURED FIRST win over one whose measurement is a poll away
            # (soak ready2: the paced-slow learner measured first and was named) -- wait,
            # bounded; then the best available is named (adopter_pool_degraded when nobody
            # measured)
            self.alarm('adopter_awaiting_measurements', slot=slot, every_s=60.,
                       waited_s=round(now - float(measure_since), 1),
                       unmeasured=sorted(int(i['node']) for i in unmeasured))
            return {'wait': 'measurements'}
        if eligible and measure_since is not None and any(i.get('sync') for i in eligible) \
                and not any(i.get('rank_measured') for i in eligible):
            self.alarm('adopter_pool_degraded', slot=slot, node=int(eligible[0]['node']),
                       why='no eligible box measured the retired block on every rank')
        if eligible:
            best = eligible[0]
        else:
            # nobody passes the readiness gates: the best-ranked PRESENT, capable candidate
            # (a sync gate failed, never presence/capability/admission) rather than a stall
            degraded = [i for i in candidates if str(i.get('reason', '')).startswith('expert_sync:')]
            best = degraded[0] if degraded else None
            if best is not None:
                self.alarm('adopter_pool_degraded', slot=slot, node=int(best['node']), why=str(best['reason'])[:200],
                           ineligible={str(i['node']): str(i['reason'])[:80] for i in candidates})
        if best is not None:
            n = int(best['node'])
            kind = 'standby' if best['standby'] else ('joiner' if best['joiner'] else 'learner')
            out = {'adopter': n, 'cold': False, 'kind': kind,
                   'readiness': {k: best.get(k) for k in ('keys_behind_head', 'evl_lag_s', 'completed_step',
                                                          'quarantined_excess') if best.get(k) is not None}}
            if not best['eligible']:
                out['degraded'] = str(best['reason'])[:200]
            return out
        for node in sorted(int(n) for n in (self.plan.get('standby') or {})):
            if node not in owners and roster[str(node)].get('cold'):
                return {'adopter': node, 'cold': True, 'kind': 'cold_standby'}
        return None

    def _adoption_intent_fields(self, state, mode, node, active, finality):
        """(effective mode, failure proof, warm fields) of the intent that names an adopter
        for a RETIRED block. A planned handoff's cooperative phase ENDS at the retirement:
        the holder demoted there (its owner state is gone -- it refuses ``holder_not_owner``
        for any later drain request) and the retirement moved the candidate digest past
        the drained head's binding, so neither the target's adoption nor a chained retry
        can wait for a new ``holder_drained``. From the retirement on the adoption is
        FAILOVER-style: a positive proof derived from the drain + retirement, and the
        intent carries the completed drain's warm state (escrow cids + drain-time bank
        tuples) so the adopter still applies the holder's fp32 masters and optimizer rows
        for every key whose content is unchanged (runbook section 9: nothing of (1)-(3)
        is lost); without a completed drain it adopts from the relay heads alone."""
        if mode != 'handoff':
            return mode, self._failure_proof(state, int(active.activation_step), finality), {}
        drained = state.read('drained') or {}
        intent = state.read('handoff_intent') or {}
        proof = self._failure_proof(state, int(active.activation_step), finality)
        try:
            detail = json.loads(proof.get('detail') or '{}')
        except ValueError:
            detail = {'detail': proof.get('detail')}
        detail['handoff'] = {'nonce': intent.get('nonce'), 'from_node': int(node), 'to_node': intent.get('to_node'),
                             'drained': bool(drained), 'drained_step': drained.get('drained_step'),
                             'drained_digest': drained.get('digest'), 'reason': intent.get('reason'),
                             'note': 'holder drained cooperatively, then demoted at the retirement; adoption proceeds failover-style'}
        proof = dict(proof, dead_node=int(node), detail=json.dumps(detail, sort_keys=True))
        warm = {}
        if drained.get('warm_state'):
            warm = {'warm_state': dict(drained['warm_state']), 'warm_bank': dict(drained.get('bank') or {}),
                    'warm_digest': str(drained.get('digest') or ''), 'warm_step': int(drained.get('drained_step') or 0)}
        return 'failover', proof, warm

    def _withdraw_burned_pending(self, state, burned, retries, term_floor, failed):
        """No replacement adopter for a burned PENDING: WITHDRAW it at the relays (its
        digest is burned there; the single PENDING slot frees; other blocks' fences
        proceed) on the proof of the adopter's own retry directive. A client without the
        verb (an old relay set / a legacy client) keeps today's alarm."""
        digest_value = assignment_digest(burned)
        withdraw = getattr(self.client, 'withdraw_pending', None)
        item = next((i for i in retries if str(i.get('against_digest', '')) == digest_value), None)
        fenced = state.read('adopter_fenced') or {}
        if item is None and str(fenced.get('digest', '')) == digest_value and fenced.get('proof'):
            # no trainer directive, but the coordinator's own death proof of the adopter:
            # the separately validated fence path (never a fabricated retry directive)
            outcome = self._fence_dead_adopter(state, burned, int(fenced['adopter']), fenced['proof'], self.clock.time())
            return 'retired_pending_withdrawn' if outcome == 'adopter_fenced' else 'retired_no_adopter'
        if withdraw is None or item is None:
            self.alarm('burned_pending_standing', slot=state.slot, digest=digest_value[:16],
                       burned_nodes=sorted(failed), term_floor=int(term_floor),
                       detail='no withdraw verb on this client' if withdraw is None else 'no retry directive recorded')
            return 'retired_no_adopter'
        directive = {'schema': RETRY_SCHEMA, 'against_digest': digest_value, 'checkpoint_slot': int(state.slot),
                     'term_floor': int(item.get('term_floor', 0) or 0), 'node': int(item['node']),
                     'step': int(item.get('step', 0) or 0)}
        if item.get('reason') == 'finality_stale':
            directive['reason'] = 'finality_stale'
        # the receipt is provisional BEFORE the relay call (Review round 2 #9): a crash after
        # the authority committed leaves replayable spread work (the verb is idempotent);
        # a LATER burned attempt of the same slot gets its own provisional receipt (the
        # earlier, completed one goes to history) -- Review round 3 #7
        current = state.read('withdrawn') or {}
        if not current or str(current.get('digest', '')) != digest_value:
            state.write('withdrawn', {'slot': state.slot, 'digest': digest_value, 'adopter': int(item['node']),
                                      'term_floor': int(item.get('term_floor', 0) or 0), 'requested_at': self.clock.time(),
                                      'directive': directive, 'spread': {}, 'complete': False, 'provisional': True}, mutable=True)
        try:
            result = withdraw(digest=digest_value, directive=directive)
        except Exception as exc:  # noqa: BLE001 - retried on the next tick while the burned PENDING stands
            self.alarm('burned_pending_withdraw_failed', slot=state.slot, digest=digest_value[:16], detail=repr(exc)[:200])
            self.alarm('burned_pending_standing', slot=state.slot, digest=digest_value[:16],
                       burned_nodes=sorted(failed), term_floor=int(term_floor), detail='withdraw failed')
            return 'retired_no_adopter'
        if not result.get('withdrawn'):
            self.alarm('burned_pending_withdraw_refused', slot=state.slot, digest=digest_value[:16],
                       detail=str(result.get('standing_digest') or result)[:160])
            return 'retired_no_adopter'
        spread = dict(result.get('spread') or {})
        state.write('withdrawn', {'slot': state.slot, 'digest': digest_value, 'adopter': int(item['node']),
                                  'term_floor': int(item.get('term_floor', 0) or 0), 'withdrawn_at': self.clock.time(),
                                  'directive': directive, 'spread': spread, 'provisional': False,
                                  'complete': self._spread_complete(spread)}, mutable=True)
        self.alarm('burned_pending_withdrawn', slot=state.slot, digest=digest_value[:16], node=int(item['node']),
                   term_floor=int(term_floor), spread=json.dumps(spread, sort_keys=True))
        return 'retired_pending_withdrawn'

    def _spread_complete(self, spread):
        relays = list(getattr(self.client, 'relays', None) or [])
        if not relays:
            return True
        return all(spread.get(r) is True for r in relays)

    def _withdrawals_spread(self, now):
        """Withdrawals whose fan-out did not reach every relay (a mirror timed out):
        replayed every tick -- the verb is idempotent and a mirror only clears its
        replica when the withdrawal is applied THERE (its monotonic install keeps a
        newer local PENDING on purpose) -- until every pinned relay answered."""
        withdraw = getattr(self.client, 'withdraw_pending', None)
        if not self.failover_dir.is_dir():
            return
        for path in sorted(self.failover_dir.iterdir()):
            if not path.is_dir() or not path.name.isdigit():
                continue
            state = SlotState(self.failover_dir, int(path.name))
            fenced = state.read('adopter_fenced')
            if fenced and fenced.get('withdrawn') and not fenced.get('complete'):
                self._fence_respread(state, fenced, now)
            receipt = state.read('withdrawn')
            if withdraw is None or not receipt or receipt.get('complete') or not receipt.get('directive'):
                continue
            try:
                result = withdraw(digest=str(receipt['digest']), directive=dict(receipt['directive']))
            except Exception as exc:  # noqa: BLE001 - next tick
                self.alarm('burned_pending_withdraw_spread_failed', slot=state.slot, digest=str(receipt['digest'])[:16],
                           detail=repr(exc)[:160])
                continue
            spread = dict(receipt.get('spread') or {})
            for relay, verdict in dict(result.get('spread') or {}).items():
                if verdict is True or spread.get(relay) is not True:
                    spread[relay] = verdict
            complete = bool(result.get('withdrawn')) and self._spread_complete(spread)
            state.write('withdrawn', dict(receipt, spread=spread, complete=complete, respread_at=now), mutable=True)
            if complete:
                self.alarm('burned_pending_withdrawal_spread', slot=state.slot, digest=str(receipt['digest'])[:16],
                           spread=json.dumps(spread, sort_keys=True))
            else:
                self.alarm('burned_pending_withdraw_spread_incomplete', slot=state.slot, digest=str(receipt['digest'])[:16],
                           spread=json.dumps(spread, sort_keys=True))

    def _refresh_pending_adoption_finality(self, state, pending, active, node, cohort, rows, now):
        """Refresh a non-frozen certificate without changing the fenced candidate.

        The trainer retries activation at this digest-bound intent's new step.
        Its configurable activation_retry_limit bounds failures, including a
        missing survivor quorum; exhaustion alarms and soft-reselects.
        """
        intent = state.read('intent') or {}
        finality = intent.get('finality') or {}
        if (finality.get('kind') != KIND_CERTIFICATE or active is None
                or int(state.slot) not in active.retired_slot_set
                or str(pending.prev_digest) != assignment_digest(active)):
            return False
        if self._frozen_finality_usable(state.slot, active, finality):
            return False
        survivors = [int(n) for n in cohort['required'] if int(n) != int(node)]
        found = self._finality_step(survivors, slot=state.slot, base=active, rows=rows, now=now)
        if (found is None or int(found['step']) < int(pending.activation_step)
                or not self._publish_certificate(state, found)
                or not self._frozen_finality_usable(state.slot, active, found)):
            self.alarm('adoption_finality_refresh_unavailable', slot=state.slot, every_s=60.)
            return False
        self._publish_intent(state, mode=str(intent.get('mode') or 'failover'),
                             holder=int(node), adopter=int(pending.node_of(state.slot)),
                             writer_term=self._term_of_record(pending, state.slot),
                             requested_step=int(found['step']), failure_proof=intent.get('failure_proof'),
                             pending_digest=assignment_digest(pending), finality=self._finality_receipt(found),
                             extra={k: intent[k] for k in WARM_INTENT_KEYS if k in intent})
        if str((state.read('intent') or {}).get('finality', {}).get('certificate_digest', '')) != str(found.get('certificate_digest', '')):
            return False  # a refused intent write leaves the old boundary in force
        self.alarm('adoption_certificate_refreshed', slot=state.slot, step=int(found['step']),
                   pending=assignment_digest(pending)[:16], retryable=True)
        return True

    def _frozen_finality_usable(self, slot, active, finality):
        """Validate the actual certificate against the current parent. A raised
        receipt step cannot relabel an older certificate; only direct-child or
        retire-transparent ancestry is accepted by the relay."""
        if active is None or int(slot) not in active.retired_slot_set or not finality:
            return False
        try:
            step = int(finality['step'])
            if step < int(active.activation_step):
                return False
            kind = str(finality.get('kind'))
            if kind == KIND_GENESIS:
                return step == 0 and int(active.activation_step) == 0
            if kind == KIND_CHECKPOINT:
                return True
            if kind != KIND_CERTIFICATE:
                return False
            cert = finality.get('certificate') or self._heads_for([certificate_key(slot)]).get(certificate_key(slot))
            if not cert or str(cert.get('digest')) != str(finality.get('certificate_digest')):
                return False
            # Restoring the block to its recorded holder models the changed block
            # of an adoption without depending on the chosen learner's layout.
            holder = int(active.node_of(slot))
            composer_base = min(active.holder_of(s) for s in active.block_slots(int(slot)))
            candidate = promote_block(active, checkpoint_slot=int(slot), new_physical_node=holder,
                                      activation_step=step, node_layout={holder: composer_base})
            heads = self._heads_for([attest_key(n) for n in cert.get('quorum', [])])
            verify_certificate(cert, run_id=self.cfg.run_id, pending=candidate, parent=active,
                               at_step=step,
                               current_attestations={int(n): heads[attest_key(n)] for n in cert.get('quorum', [])
                                                     if attest_key(n) in heads},
                               max_lag_steps=self.cfg.finality_max_lag_steps)
            return True
        except (FinalityError, ValueError, TypeError, KeyError):
            return False

    @staticmethod
    def _abort_retryable(head):
        # Older trainers stamped these parent races non-retryable. Recognize
        # the safe codes even on those heads so a healthy learner keeps its slot.
        if str(head.get('abort_code', '') or '') in ('cas_lost', 'assignment_base_changed', 'finality_stale'):
            return True
        if head.get('retryable') is True:
            return True
        if head.get('retryable') is False:
            return False
        return str(head.get('abort_code', '') or '') in RETRYABLE_ABORT_CODES

    def _adopter_verdict(self, state, chosen, rows, now):
        """F2/F3: whether the chosen adopter keeps the slot. KEEP verdicts:
        ``progressing`` (its ``promotion_progress:slot=S`` head for the standing term
        changed within adopter_install_timeout_s), ``awaiting_first_progress`` (no head for
        the term the coordinator minted yet, within adopter_install_timeout_s of the choice:
        the ABSENCE of a head for a term this coordinator just minted never reselects
        by itself -- b129 slot 14's 17->18->19->17 livelock), ``retrying`` (a retryable
        abort, attempts within the bound and the install window). RESELECT verdicts:
        ``absent`` (a warm adopter's presence gone for phase_timeout_s), ``aborted_terminal``
        (a non-retryable abort / a post-commit failure), ``retries_exhausted``,
        ``stalled`` (the head stopped changing for adopter_install_timeout_s) and
        ``no_progress`` (no head within adopter_install_timeout_s). The stall clock and
        the absence clock are mutable receipts on the coordinator's own clock (a restart
        keeps them; trainer clocks are never compared)."""
        adopter = int(chosen['adopter'])
        chosen_at = float(chosen.get('chosen_at', now))
        window = float(self.cfg.adopter_install_timeout_s)
        absent = None
        if not chosen.get('cold'):
            absent = state.read('adopter_absent') or {}
            if self._learner_fresh(rows, adopter):
                if absent:
                    state.clear('adopter_absent')
                absent = None
            elif int(absent.get('adopter', -1)) != adopter:
                absent = {'adopter': adopter, 'since': now}
                state.write('adopter_absent', absent, mutable=True)
        verdict, detail = self._adopter_progress_verdict(state, adopter, chosen_at, window, now)
        if absent and now - float(absent['since']) >= float(self.cfg.phase_timeout_s) \
                and verdict not in ('aborted_terminal', 'retries_exhausted'):
            # Presence alone never displaces a live install: the progress head must not have
            # changed since the presence loss AND a probe must show POSITIVE death evidence
            # (reachable without the lineage, or unreachable for unreachable_after_s) --
            # watcher absence never kills.
            seen = state.read('adopter_progress') or {}
            progressed = int(seen.get('adopter', -1)) == adopter and float(seen.get('changed_at', -1.)) > float(absent['since'])
            if progressed:
                # progress while silent restarts the absence clock: a later death is proven
                # after a full unchanged interval (never pinned by one old change)
                state.write('adopter_absent', dict(absent, since=float(seen['changed_at'])), mutable=True)
            else:
                proof = self._adopter_death_proof(state, adopter, float(absent['since']), now)
                if proof == 'dead':
                    return 'absent', {'absent_s': round(now - float(absent['since']), 1)}
                if proof == 'alive':
                    self.alarm('adopter_silent_but_alive', slot=state.slot, node=adopter, every_s=300.)
        return verdict, detail

    def _adopter_death_proof(self, state, adopter, since, now):
        """'dead' | 'alive' | 'unknown' for an adopter whose presence is gone: a read-only
        lineage probe at most once per phase_timeout_s (a mutable receipt)."""
        record = state.read('adopter_probe') or {}
        if int(record.get('adopter', -1)) != int(adopter) or now - float(record.get('at', -1e18)) >= float(self.cfg.phase_timeout_s):
            result = self.probe(adopter)
            record = {'adopter': int(adopter), 'at': now, 'reachable': bool(result.get('reachable')),
                      'lineage_pids': list(result.get('lineage_pids') or []), 'error': result.get('error')}
            state.write('adopter_probe', record, mutable=True)
        if record.get('reachable'):
            return 'alive' if record.get('lineage_pids') else 'dead'
        if now - float(since) >= float(self.cfg.unreachable_after_s):
            return 'dead'
        return 'unknown'

    def _adopter_progress_verdict(self, state, adopter, chosen_at, window, now):
        head = _head(self.client, progress_head_key(state.slot)) if self.client is not None else None
        intent = state.read('intent') or {}
        term = int(intent['writer_term']) if intent and int(intent.get('adopter_node', -1)) == adopter \
            and intent.get('writer_term') is not None else None
        relevant = bool(head) and head.get('schema') == PROGRESS_SCHEMA and int(head.get('node', -1)) == adopter \
            and (term is None or int(head.get('writer_term', -1)) >= term)
        if not relevant:
            if now - chosen_at < window:
                return 'awaiting_first_progress', {'waited_s': round(now - chosen_at, 1)}
            return 'no_progress', {'waited_s': round(now - chosen_at, 1)}
        fingerprint = json.dumps(head, sort_keys=True)
        seen = state.read('adopter_progress') or {}
        if int(seen.get('adopter', -1)) != adopter or seen.get('fingerprint') != fingerprint:
            seen = {'adopter': adopter, 'fingerprint': fingerprint, 'stage': str(head.get('stage', '')),
                    'writer_term': int(head.get('writer_term', -1)),
                    'first_seen_at': float(seen.get('first_seen_at', now)) if int(seen.get('adopter', -1)) == adopter else now,
                    'changed_at': now}
            state.write('adopter_progress', seen, mutable=True)
        stage = str(head.get('stage', ''))
        detail = {'stage': stage, 'writer_term': int(head.get('writer_term', -1))}
        if stage in PROGRESS_TERMINAL_STAGES:
            if stage == 'aborted' and self._abort_retryable(head):
                if str(head.get('abort_code', '')) in ('cas_lost', 'assignment_base_changed'):
                    # Shared-map contention is not a failure of the learner. Like
                    # the trainer's retry-bound exemption, it spends no attempts;
                    # a frozen head still loses the slot under the stall window.
                    detail['abort_code'] = str(head['abort_code'])
                    if now - float(seen['changed_at']) < window:
                        return 'retrying', detail
                    return 'stalled', dict(detail, frozen_s=round(now - float(seen['changed_at']), 1))
                attempts = state.read('adopter_attempts') or {}
                if int(attempts.get('adopter', -1)) != adopter or int(attempts.get('writer_term', -1)) != int(head.get('writer_term', -1)):
                    attempts = {'adopter': adopter, 'writer_term': int(head.get('writer_term', -1)), 'attempts': []}
                token = str(head.get('attempt') or '') + '|' + str(head.get('step', ''))
                if token not in attempts['attempts']:
                    attempts['attempts'] = list(attempts['attempts'])[-63:] + [token]
                    state.write('adopter_attempts', attempts, mutable=True)
                count = len(attempts['attempts'])
                detail.update(abort_code=str(head.get('abort_code', '')), attempts=count)
                if count <= int(self.cfg.adopter_retry_attempts) and now - chosen_at < window:
                    return 'retrying', detail
                return 'retries_exhausted', detail
            detail['abort_code'] = str(head.get('abort_code', ''))
            return 'aborted_terminal', detail
        if now - float(seen['changed_at']) < window:
            return 'progressing', detail
        return 'stalled', dict(detail, frozen_s=round(now - float(seen['changed_at']), 1))

    def _rebind_to_pending(self, state, pending, adopter, node, mode, now):
        """The live PENDING's adopter becomes the chosen adopter and the intent names it,
        bound to the PENDING digest (term-monotonic: never below the standing intent)."""
        previous = state.read('adopter') or {}
        state.write('adopter', dict(previous, adopter=int(adopter), chosen_at=now, slot=state.slot, mode=mode,
                                    rebound_from=previous.get('adopter'), kind='cas_winner'))
        intent = state.read('intent') or {}
        finality = intent.get('finality') or (state.read('fenced') or {}).get('finality')
        proof = intent.get('failure_proof') or self._failure_proof(state, int(pending.activation_step), finality)
        writer_term = max(self._term_of_record(pending, state.slot), int(intent.get('writer_term', 0) or 0))
        self._publish_intent(state, mode=str(intent.get('mode') or mode), holder=int(intent.get('holder_node', node)),
                             adopter=int(adopter), writer_term=writer_term,
                             requested_step=int(pending.activation_step), failure_proof=proof,
                             pending_digest=assignment_digest(pending), finality=finality,
                             extra={k: intent[k] for k in WARM_INTENT_KEYS if k in intent})
        self.alarm('adopter_rebound_to_pending', slot=state.slot, node=int(adopter),
                   previous=previous.get('adopter'), digest=assignment_digest(pending)[:16])

    def _fence_dead_adopter(self, state, pending, adopter, proof, now):
        """FENCE + WITHDRAW a dead or progress-stalled adopter (no trainer directive
        exists): provisional receipt first (a crash after the authority committed leaves
        replayable work), then ``fence_withdraw``. ``withdrawn`` excludes the adopter at
        ``term_floor`` = the PENDING's block term + 1 (the store's withdrawal floor); the
        next tick adopts normally, chained onto the ACTIVE retirement. ``landed``: the
        adopter activated first -- nothing destructive is recorded."""
        digest_value = assignment_digest(pending)
        term_floor = self._term(pending, state.slot)
        receipt = state.read('adopter_fenced') or {}
        if str(receipt.get('digest', '')) != digest_value:
            receipt = {'slot': state.slot, 'digest': digest_value, 'adopter': int(adopter), 'term_floor': int(term_floor),
                       'proof': dict(proof or {}), 'requested_at': now, 'provisional': True, 'withdrawn': False,
                       'complete': False, 'spread': {}}
            state.write('adopter_fenced', receipt, mutable=True)
        fence = getattr(self.client, 'fence_withdraw', None)
        if fence is None:
            self.alarm('adopter_fence_unsupported', slot=state.slot, node=int(adopter), digest=digest_value[:16])
            return 'proposed'
        try:
            result = fence(digest=digest_value, slot=state.slot, node=int(adopter), term_floor=int(term_floor),
                           proof=dict(receipt.get('proof') or {}))
        except Exception as exc:  # noqa: BLE001 - replayed next tick (the receipt stands)
            self.alarm('adopter_fence_failed', slot=state.slot, node=int(adopter), digest=digest_value[:16],
                       detail=repr(exc)[:200], every_s=60.)
            return 'proposed'
        if result.get('landed'):
            state.archive('adopter_fenced')
            self.alarm('adopter_fence_lost_to_activation', slot=state.slot, node=int(adopter), digest=digest_value[:16])
            return 'proposed'
        if not result.get('withdrawn'):
            self.alarm('adopter_fence_refused', slot=state.slot, node=int(adopter), digest=digest_value[:16],
                       status=str(result.get('status')))
            return 'proposed'
        spread = dict(result.get('spread') or {})
        state.write('adopter_fenced', dict(receipt, provisional=False, withdrawn=True, withdrawn_at=now, spread=spread,
                                           complete=self._spread_complete(spread)), mutable=True)
        self._exclude_unavailable_adopter(state, int(adopter), now, term_floor=int(term_floor),
                                          reason=str((receipt.get('proof') or {}).get('evidence') or 'fenced_dead'))
        chosen = state.read('adopter')
        if chosen and int(chosen.get('adopter', -1)) == int(adopter):
            state.archive('adopter')
        self.alarm('adopter_fenced_withdrawn', slot=state.slot, node=int(adopter), digest=digest_value[:16],
                   term_floor=int(term_floor), spread=json.dumps(spread, sort_keys=True))
        return 'adopter_fenced'

    def _fence_respread(self, state, receipt, now):
        fence = getattr(self.client, 'fence_withdraw', None)
        if fence is None:
            return
        try:
            result = fence(digest=str(receipt['digest']), slot=state.slot, node=int(receipt['adopter']),
                           term_floor=int(receipt['term_floor']), proof=dict(receipt.get('proof') or {}))
        except Exception as exc:  # noqa: BLE001 - next tick
            self.alarm('adopter_fence_spread_failed', slot=state.slot, detail=repr(exc)[:160], every_s=60.)
            return
        spread = dict(receipt.get('spread') or {})
        for relay, verdict in dict(result.get('spread') or {}).items():
            if verdict is True or spread.get(relay) is not True:
                spread[relay] = verdict
        state.write('adopter_fenced', dict(receipt, spread=spread, respread_at=now,
                                           complete=bool(result.get('withdrawn')) and self._spread_complete(spread)),
                    mutable=True)

    def _adopter_failed_after_activation(self, state, active, adopter, directive, now):
        """The adopter's retry directive names the ACTIVE digest: it failed after the
        relay activation. Archive the completed transition's receipts (like
        _rearm_completed_slot) and open a NEW failover of the adopter's block with the
        directive as positive evidence -- the next ticks fence/retire the block and adopt
        elsewhere. Durable receipts: a coordinator restart continues from them."""
        for stale in PREVIOUS_TRANSITION_RECEIPTS:
            state.archive(stale)
        for stale in ('adopter_fenced', 'intent', 'phase_deadline') + TRANSITION_SCRATCH_RECEIPTS:
            state.archive(stale)
        state.write('suspect', {'slot': state.slot, 'node': int(adopter), 'first_missing_at': now, 'mode': 'failover'},
                    mutable=True)
        state.write('evidence', {'slot': state.slot, 'node': int(adopter), 'evidence': 'adopter_failed_after_activation',
                                 'decided_at': now, 'mode': 'failover', 'probe': {}, 'stall': None,
                                 'first_missing_at': now, 'directive': dict(directive),
                                 'active_digest': assignment_digest(active)})
        self.alarm('adopter_failed_after_activation', slot=state.slot, node=int(adopter),
                   digest=assignment_digest(active)[:16], term_floor=int(directive.get('term_floor', 0) or 0))
        return 'adopter_failed_after_activation'

    def _adopt(self, state, base, node, mode, cohort, rows, active, now, burned=None):
        # Selection must use the current authority, not the tick-start cohort:
        # another slot's trainer may have activated since the presence sweep.
        from mesh.control.services import require_static_authority
        require_static_authority()  # A1 I-05 / AT-21
        try:
            active, pending = self.client.read()
            self._note_pending_chain(active, pending)
            cohort = owner_cohort(self.plan, active, pending, pending_chain=self._pending_chain(active, pending),
                                  joiners=self._joiner_document())
        except Exception:
            return 'retired_awaiting_adopter'
        base = self._base(active, pending)
        phase = self._slot_phase(state.slot, node, active, pending, base)
        if phase not in ('retired', 'proposed'):
            return 'retired_awaiting_adopter'
        if phase == 'proposed':
            self._consume_retry(state, pending)
            if burned is not None or self._pending_burned(pending, base):
                burned = pending
                if getattr(self.client, 'withdraw_pending', None) is not None:
                    retries = (state.read('retries') or {}).get('items', [])
                    return self._withdraw_burned_pending(
                        state, pending, retries, max([int(i.get('term_floor', 0)) for i in retries] + [0]),
                        {int(i['node']) for i in retries})
        if phase == 'retired' and pending is not None:
            # ANOTHER block's transition is PENDING (this slot's own adoption would make
            # the phase 'proposed'). An intent published now is certified against ACTIVE
            # but its candidate chains onto that transition once it lands, so its
            # requested step regresses below the new parent and the adopter refuses
            # "activation_step regressed" (drill 2026-10-04: 86 -> 0; b139 prod: 288 -> 216).
            # Wait: once it lands, finality is re-validated against the new ACTIVE.
            self.alarm('adoption_waits_pending_transition', slot=state.slot, every_s=60.,
                       pending=assignment_digest(pending)[:16])
            return 'retired_awaiting_adopter'
        # One open retired-block intent at a time. Intents are interpreted
        # against current ACTIVE, so serializing across parent changes also
        # prevents a retirement from turning an old intent into a new contender.
        # Use relay heads (receipts can be lost after publication). Existing
        # concurrent intents drain in slot order; never publish an additional one.
        slots = list(range(base.owner_node_count()))
        try:
            heads = self._heads_for([intent_head_key(s) for s in slots], strict=True)
        except Exception:  # no authoritative intent view: do not open a contender
            return 'retired_awaiting_adopter'
        opened = []
        for slot in active.retired_slot_set:
            head = heads.get(intent_head_key(slot))
            if not head or head.get('mode') == MODE_WITHDRAWN:
                continue
            own = SlotState(self.failover_dir, int(slot))
            terminal = list((own.read('retries') or {}).get('items', []))
            for receipt in (own.read('withdrawn') or {}, own.read('adopter_fenced') or {}):
                if receipt.get('digest') and (receipt.get('withdrawn') or receipt.get('withdrawn_at') is not None):
                    terminal.append(dict(against_digest=receipt['digest'], node=receipt['adopter'],
                                         term_floor=receipt['term_floor']))
            digest = str(head.get('pending_digest') or '')
            if any((digest and item.get('against_digest') == digest) or
                   (not digest and int(item.get('node', -1)) == int(head.get('adopter_node', -2))
                    and int(head.get('writer_term', 0)) < int(item.get('term_floor', 0)))
                   for item in terminal):
                continue
            opened.append(slot)
        if burned is None and opened and (int(state.slot) not in opened or int(state.slot) != min(opened)):
            return 'retired_awaiting_adopter'
        retries = (state.read('retries') or {}).get('items', [])
        reserved = {int(n) for record in (active, pending) if record is not None
                    for _, n in record.checkpoint_slot_to_node}
        # adopters of OTHER retired slots' open intents (completed/pending adopters are
        # holders above; a stale completed head must never bar a node demoted since)
        reserved.update(int(head['adopter_node']) for s in active.retired_slot_set if int(s) != int(state.slot)
                        and (head := heads.get(intent_head_key(s))) and head.get('mode') != MODE_WITHDRAWN)
        failed = {int(item['node']) for item in retries if item.get('reason') != 'finality_stale'}
        term_floor = max([int(item.get('term_floor', 0) or 0) for item in retries] + [0])
        if state.has('adopter_hold'):
            # Operator `retire --no-adopter` (fleet_assignment CLI): keep the block
            # retired and never name an adopter until the hold file is removed.
            return 'retired_adopter_hold'
        unavailable = state.read('unavailable_adopters') or {}
        # F4: excluded for the LIFE of this failover (no time-window expiry: a 240 s window
        # made b129 slot 14 rotate 17 -> 18 -> 19 -> 17 while 20..24 were never reached)
        excluded = {int(n) for n in (unavailable.get('nodes') or {})}
        directed = set(failed)   # the trainers' own retry directives: never re-admitted
        failed.update(excluded)
        term_floor = max(term_floor, int(unavailable.get('term_floor', 0)))
        livelock = int(unavailable.get('reselections', 0)) >= int(self.cfg.adopter_max_reselections)
        chosen = state.read('adopter')
        if chosen is not None and int(chosen['adopter']) not in failed:
            verdict, detail = self._adopter_verdict(state, chosen, rows, now)
            if verdict in ADOPTER_KEEP_VERDICTS:
                if verdict == 'progressing':
                    # the promotion worker reports progress: an adoption of 256 keys outlives
                    # phase_timeout_s (2026-09-23 slot 0) -- kept until its progress stalls
                    self.alarm('adopter_installing', slot=state.slot, node=int(chosen['adopter']), every_s=60.,
                               stage=str(detail.get('stage', '')))
                elif verdict == 'retrying':
                    self.alarm('adopter_retrying', slot=state.slot, node=int(chosen['adopter']), every_s=60.,
                               abort_code=str(detail.get('abort_code', '')), attempts=int(detail.get('attempts', 0)))
            elif livelock and verdict in ADOPTER_SOFT_VERDICTS:
                # F4 termination bound: past the reselection bound a stall no longer moves the
                # slot (only a refusal or a proven death does); the term floor stops growing
                self.alarm('failover_livelock', slot=state.slot, node=int(chosen['adopter']), verdict=verdict,
                           reselections=int(unavailable.get('reselections', 0)), every_s=60.)
            else:
                # Reselect at a strictly higher term. Before a PENDING exists the intent can
                # safely name another candidate; an in-flight attempt of the old adopter sees
                # the higher-term head before its CAS and aborts (promotion_trigger pre-CAS
                # guard), and a CAS it still wins is rebound to (``adopter_rebound_to_pending``).
                old = int(chosen['adopter'])
                floor = max(self._term(active, state.slot), int((state.read('intent') or {}).get('writer_term', 0))) + 1
                self.alarm('adopter_verdict', slot=state.slot, node=old, verdict=verdict,
                           detail=json.dumps(detail, sort_keys=True)[:200])
                self._exclude_unavailable_adopter(state, old, now, term_floor=floor, reason=verdict)
                failed.add(old)
                term_floor = max(term_floor, floor)
        failed.update(reserved)
        if chosen is not None and int(chosen['adopter']) in failed:
            chosen = None
        if chosen is None:
            intent = state.read('handoff_intent')
            if mode == 'handoff' and intent is not None and int(intent['to_node']) not in failed:
                target = int(intent['to_node'])
                member = self._roster().get(str(target)) or plan_roster(self.plan)[str(target)]
                chosen = {'adopter': target, 'cold': bool(member.get('cold')), 'kind': 'handoff_target'}
            else:
                retired_at = float((state.read('retired') or {}).get('observed_at', now))
                chosen = self._choose_adopter(cohort, rows, node, exclude=failed, slot=state.slot, now=now,
                                              measure_since=retired_at)
                if chosen is not None and chosen.get('wait'):
                    return 'retired_awaiting_measurements'
                never = set(directed) | {int(n) for n in unavailable.get('refused') or []} \
                    | {int(item.get('node', -1)) for item in unavailable.get('readmitted') or []
                       if unavailable.get('reasons', {}).get(str(item.get('node', -1))) != 'finality_stale'}
                if chosen is None and excluded - never:
                    # F4: the walk is exhausted (every eligible learner was tried once in this
                    # failover): re-admit the best live SOFT-excluded one -- never a candidate
                    # that refused, never one re-admitted before -- under the livelock rule
                    chosen = self._choose_adopter(cohort, rows, node, exclude=(failed - (excluded - never)) | reserved,
                                                  slot=state.slot, now=now)
                    if chosen is not None:
                        chosen = dict(chosen, readmitted=True)
                        failed.discard(int(chosen['adopter']))
                        ledger = state.read('unavailable_adopters') or {'nodes': {}, 'term_floor': 0}
                        ledger['reselections'] = max(int(ledger.get('reselections', 0)),
                                                     int(self.cfg.adopter_max_reselections))
                        ledger['walk_exhausted_at'] = now
                        # the re-admitted node leaves the exclusion set (else the next tick would
                        # drop the choice again); it re-enters only on a dead presence
                        ledger.setdefault('nodes', {}).pop(str(int(chosen['adopter'])), None)
                        ledger.setdefault('readmitted', []).append({'node': int(chosen['adopter']), 'at': now})
                        state.write('unavailable_adopters', ledger, mutable=True)
                        self.alarm('failover_livelock', slot=state.slot, node=int(chosen['adopter']),
                                   detail='every eligible adopter was tried; re-admitting the best live one',
                                   excluded=sorted(excluded))
            if chosen is None:
                self.alarm('no_adopter_available', slot=state.slot, node=int(node))
                if burned is not None:
                    # Abandonment contract (2026-09-12): a burned PENDING (its adopter published
                    # promotion_retry:slot=S after the abort retry bound or a post-commit failure)
                    # can only be SUPERSEDED at the relay by a same-block adoption chained onto it
                    # (server r2 P0-4; a retirement chained onto it is refused as retire+remap).
                    # Trainers already treat it as gone (no attestations, holders of other blocks
                    # drain regardless), but the relay's single PENDING slot stays taken: every
                    # other block's FENCE/RETIRE waits until a replacement adopter appears -- so
                    # with none available the PENDING is WITHDRAWN (relay verb, proof = the
                    # adopter's own retry directive); the alarm stays for a client without it.
                    return self._withdraw_burned_pending(state, burned, retries, term_floor, failed)
                intent = state.read('intent') or {}
                if intent and intent.get('mode') != MODE_WITHDRAWN:
                    self._retract_intent(state, {'writer_term': intent['writer_term'],
                                                'requested_step': intent.get('requested_step', 0),
                                                'from_node': intent['holder_node']}, now,
                                         reason='no_adopter_available')
                return 'retired_no_adopter'
            if chosen.get('kind') == 'joiner':
                # D3': the cached acknowledgement snapshot made the joiner eligible; NAMING it
                # needs a FRESH one (the homes' live presence rows + the relays' identity
                # views, read now), so a home that withdrew its ack a moment ago never counts
                confirm = getattr(self.collect_roster_acks, 'confirm', None)
                why = 'no fresh acknowledgement channel' if confirm is None else ''
                if not why:
                    try:
                        confirm(self.plan)
                    except Exception as exc:  # noqa: BLE001 - unknown = not acknowledged
                        why = 'fresh acknowledgement unavailable: ' + repr(exc)[:120]
                if not why:
                    why = self._joiner_acknowledged(int(chosen['adopter']), cohort, rows)
                if why:
                    self.alarm('joiner_ack_not_fresh', slot=state.slot, node=int(chosen['adopter']), why=why[:200],
                               every_s=60.)
                    return 'retired_awaiting_roster_ack'
            chosen = dict(chosen, slot=state.slot, chosen_at=now, mode=mode)
            state.write('adopter', chosen)
        # Relay heads survive receipt loss and carry S' after a refresh while
        # ACTIVE still records C. Receipts only fill in checkpoint metadata.
        finality = self._relay_finality(
            state.slot, active.activation_step,
            (state.read('fenced') or {}).get('finality') or (state.read('retired') or {}).get('finality'))
        if not self._frozen_finality_usable(state.slot, active, finality):
            # Another block may have advanced ACTIVE during escrow. Re-certify
            # against that parent BEFORE naming the same learner for its retry.
            survivors = [int(n) for n in cohort['required'] if int(n) != int(node)]
            found = self._finality_step(survivors, slot=state.slot, base=active, rows=rows, now=now)
            if (found is None or int(found['step']) < int(active.activation_step)
                    or not self._publish_certificate(state, found)
                    or not self._frozen_finality_usable(state.slot, active, found)):
                self.alarm('adoption_finality_refresh_unavailable', slot=state.slot, every_s=60.,
                           kept_kind=str(finality.get('kind')), kept_step=int(finality.get('step', 0)))
                counts = state.read('finality_deferrals') or {'deferrals': 0, 'resolutions': 0}
                counts['deferrals'] += 1
                state.write('finality_deferrals', counts, mutable=True)
                return 'adoption_deferred_no_fresh_finality'
            finality = self._finality_receipt(found)
        counts = state.read('finality_deferrals') or {}
        if int(counts.get('deferrals', 0)) > int(counts.get('resolutions', 0)):
            counts['resolutions'] = int(counts['deferrals'])
            state.write('finality_deferrals', counts, mutable=True)
            self.alarm('adoption_finality_deferral_resolved', slot=state.slot, **counts)
        activation_step = int(finality['step']) + int(self.cfg.activation_margin_steps)
        # Naming the adopter = the trainer-contract intent head. writer_term is the
        # block's NEW term (the adoption's), never below a retry directive's floor.
        writer_term = max(self._term(burned if burned is not None else active, state.slot), term_floor)
        intent_mode, proof, warm = self._adoption_intent_fields(state, mode, node, active, finality)
        self._publish_intent(state, mode=intent_mode, holder=int(node), adopter=int(chosen['adopter']),
                             writer_term=writer_term, requested_step=activation_step, failure_proof=proof,
                             finality=finality, extra=warm)
        evidence_path = state.dir / 'evidence_adoption.json'
        if chosen.get('cold'):
            if state.has('ceremony'):
                return 'ceremony_running'
            if not evidence_path.exists():
                self.alarm('adoption_evidence_required', slot=state.slot, node=int(chosen['adopter']), path=str(evidence_path))
                return 'retired_awaiting_evidence'
            receipt = self.ceremony({'slot': state.slot, 'adopter': int(chosen['adopter']), 'dead_node': int(node),
                                     'run_id': self.cfg.run_id, 'script': self.cfg.ceremony_script,
                                     'pack_source': self.cfg.pack_source, 'evidence_json': str(evidence_path),
                                     'death_evidence': json.dumps(state.read('evidence') or state.read('drained') or {}),
                                     'log': str(state.dir / 'ceremony.log')})
            state.write('ceremony', dict(receipt, slot=state.slot, adopter=int(chosen['adopter']), started_at=now))
            self.alarm('cold_adopter_ceremony_started', slot=state.slot, node=int(chosen['adopter']))
            return 'ceremony_started'
        evidence = None
        if evidence_path.exists():
            evidence = json.loads(evidence_path.read_text())
        elif not self.cfg.propose_without_evidence:
            self.alarm('adoption_awaiting_trainer', slot=state.slot, node=int(chosen['adopter']), every_s=300.)
            return 'retired_awaiting_adopter'
        try:
            result = self.client.propose_adopt(slot=state.slot, node=int(chosen['adopter']), activation_step=activation_step,
                                               evidence=evidence, node_layout=self.cfg.node_layout,
                                               generation=self.cfg.generation, owner_modulus=int(base.owner_modulus),
                                               node_span=int(base.node_span), retry_pending=burned is not None,
                                               term_floor=term_floor)
        except Exception as exc:  # noqa: BLE001
            self.alarm('adoption_proposal_failed', slot=state.slot, node=int(chosen['adopter']), detail=repr(exc)[:200])
            return 'retired_proposal_failed'
        if not result.get('won'):
            self.alarm('adoption_cas_lost', slot=state.slot, node=int(chosen['adopter']))
            return 'retired_proposal_lost'
        state.write('proposed', {'slot': state.slot, 'adopter': int(chosen['adopter']), 'mode': mode,
                                 'adoption_digest': result['candidate_digest'], 'revision': int(result['revision']),
                                 'activation_step': activation_step, 'proposed_at': now, 'finality': finality})
        self._publish_intent(state, mode=intent_mode, holder=int(node), adopter=int(chosen['adopter']),
                             writer_term=writer_term, requested_step=activation_step, failure_proof=proof,
                             pending_digest=result['candidate_digest'], finality=finality, extra=warm)
        self.alarm('adoption_proposed', slot=state.slot, node=int(chosen['adopter']), activation_step=activation_step)
        return 'proposed'


def build_supervisor(plan, release, output, *, collect, put, remote, collect_standby=None, sequence=0, env=None,
                     collect_joiners=None, collect_roster_acks=None):
    """Production wiring: relay client from the plan/env; legacy loop without relays.
    ``collect_joiners(plan) -> rows``: the join admitter's CACHED presence rows of the
    admitted joiners (D3; never an SSH round trip on the lease tick)."""
    from mesh.control.services import require_static_authority
    require_static_authority(env=env)  # A1 I-05 / AT-21
    config = FailoverConfig.from_plan(plan, env=env)
    client = RelayAssignmentClient(config.run_id, config.relays) if config.relays else None
    return OwnerSupervisor(plan, release, output, config, collect=collect, put=put, remote=remote, client=client,
                           collect_standby=collect_standby, sequence=sequence, collect_joiners=collect_joiners,
                           collect_roster_acks=collect_roster_acks)
