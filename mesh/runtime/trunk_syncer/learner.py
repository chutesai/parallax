"""TrunkLearner: the BOX side of the Decoupled-DiLoCo-derived trunk lane
(ops/a0/SYNCER_ALGORITHM_20260904.md v6, sections 3, 6, 7, 15.3, 15.4; build
track S2 in ops/a0/SYNCER_BUILD_TRACKS_20260904.md).

Per fragment ``p`` the learner keeps a bf16 copy of the published state
``Pub_p(v)`` plus its version and digest, an fp32 error-feedback residual
``e``, the DD counters ``c_tokens`` / ``c_steps``, ONE pending offer slot and a
debt-age counter. At the fragment's scheduled boundary (``step % H == o_p``)
it encodes the raw window and the serviced residual as two provenance-
separated lanes with the validated codec (``_encode_fragment_lanes``), debits
exactly what it transmitted, and fires ONE envelope per (node, fragment,
version) carrying both merge classes. A version record resolves the pending
offer by disposition (absence == late), installs the blob into a shadow
buffer, verifies the digest and hands the buffer to the trainer, which swaps
it into every parameter alias at its model-safe point (DD overwrite).

Conventions shared with the syncer (S1b) and the transport (S3):

* Sign: the wire carries ``theta - Pub`` (the encoder's ``deltas``, the sign
  ``_apply_merged_fragment`` consumes: ``Pub' = Pub + eta * F``). The design's
  ``g = Pub - theta`` is the same quantity under DD's gradient sign.
* Fragment flat layout (``FragmentLayout``): the fragment's tensors in
  canonical view-key order (sorted keys, ``_csrda_key_order``), each slice
  flattened row-major and concatenated. ``install(pub_old, blob)`` indexes
  this vector; the digest is ``fragment_digest_of`` over the per-key slices.
* Merge classes: ``rda`` == the codec's normal lane (ordinary trunk tensors,
  UNIT-direction fresh packets: parameter units = packet * summary[0] ==
  ``LanePacket.g_norm``); ``avg`` == the sensitive lane (embed/head slices,
  router, qb targets, norms; parameter-space packets). Debt packets of both
  classes are in parameter space. Every CSRC frame carries exactly ONE
  packet per key in the ``fresh`` slot (``debt`` slot None): the ``fresh``
  frame holds the fresh packets, the ``debt`` frame the debt packets.
* Provenance separation: the fresh lane is the raw window only (the encoder's
  EF fold is off whenever ``debt_density_ratio > 0``); the debt lane is
  ``debt_offer_scale * e`` under the validated offer cap. Conservation is
  exact: ``e <- ef_beta * e + g - deq(fresh) - deq(debt)``. With the debt
  lane OFF (``MESH_TRUNK_DEBT_LANE=0`` => ``debt_density_ratio = 0``, the
  wave-2 single-lane arm, mapped identically by the syncer) the residual
  rides the fresh top-k (classic EF), the envelope's debt lane is empty and
  the same identity holds with ``deq(debt) == 0``.
* Placement: Pub / e / the encode live on ``state_device`` (``MESH_TRUNK_STATE_DEVICE``,
  None = the training device; production sets cpu); installs copy each
  fragment's slices to every alias's own device.
* Dispositions: accepted => ``e += (1 - s_debt) * deq(debt)`` per class
  (fresh is binary and fully applied); rejected or absent => full re-credit.
  The pending slot is written only by a disposition or dropped by hydrate.
* The EF identity that holds per fragment and class, with ``e0' = ef_beta *
  leak * e0`` (the pre-encode scaling), ``T_f`` / ``T_d`` the ROUND-TRIP
  decode of the CSRC bytes actually sent (the very values the syncer
  merges), and ``e1`` the residual after the disposition:
  accepted: ``e1 + T_f + s_debt * T_d == e0' + g``; rejected, late, NOOP
  or a zero installed update: ``e1 == e0' + g``. Hydrate (pending dropped,
  ``e`` zeroed) and FINAL are the documented exceptions.

Threading model (2026-09-04 n25 revision): ``on_step_completed`` runs on the
trainer thread and only SNAPSHOTS the fragment's parameter slices (bf16,
fragment-sized) into a job. Three daemon side workers share the state under
the per-fragment locks: the OFFER worker (``trunk-learner``) encodes jobs and
hands envelopes to the bounded send lane; the POLL worker
(``trunk-learner-poll``) polls records and stages installs into shadow
buffers and NEVER waits behind an upload (n25, 2026-09-04: a ~5 Mb/s uplink
queued 24 crawling sends ahead of every poll on the one side thread, the box
fell 10 versions behind on installs and trained on an island while looking
alive); the HYDRATE worker (``trunk-learner-hydrate``) runs flagged
hydrates. Sends run on ``trunk-learner-send`` helper threads through a lane
of at most ``max_inflight_sends`` concurrent uploads plus ``send_queue_max``
waiting ones (a boundary the lane cannot take is kept locally and
re-captured, never debited); the offer worker waits ``send_deadline_s`` for
an outcome, past it the debit commits as UNCERTAIN and the record settles it;
a queued send whose pending was settled meanwhile is cancelled before it
touches the uplink. A record that names an offer whose send outcome is still
unknown commits that offer's debit at record time (deferred commit), so
nothing is ever counted twice. ``uplink_throttle_after`` consecutive deadline
misses on a fragment put it in UPLINK THROTTLE until a send makes the
deadline again: debt-age forcing is suppressed (the envelope never inflates
on a thin uplink), the offer worker waits only ``throttled_send_wait_s`` per
send, every offer is counted in ``uplink_throttled`` and
``trunk_UPLINK_THROTTLED`` / ``trunk_UPLINK_RECOVERED`` lines mark the
transitions -- never a rate cap: every boundary still offers.
``install_poll_age_s_max`` / ``install_poll_stalled`` expose poll
starvation. ``poll_installs`` / ``swap_installs`` run on the trainer thread;
no side worker writes a parameter. Tests drive the same code synchronously
via ``process_once`` (polls FIRST, then offers, then hydrates when no hydrate worker runs: a
record already at the relay settles a captured window before its send is
waited on, exactly as the split workers would).

Accounting rules the lane keeps (Review reviews, 2026-09-05). A captured but
unsent window is NEVER dropped -- it stays on its refused pending
(re-captured as a superset at a later boundary, or banked by a record) and
is banked whenever the pending itself has to go (a seal, a Pub change);
only a real hydrate (``e`` zeroed) discards one. THE PRE-SCALE (``ef_beta``
x leak) IS APPLIED WHEN AN OFFER IS HANDED TO THE SEND LANE: every
dispatched offer decays the residual of its classes exactly once, whatever
its verdict (accepted, refused, abandoned) or its record disposition
(accepted, rejected, late); an offer refused BEFORE dispatch (full lane,
encode failure, hydrate flag, old incarnation) never decays. The decay
is applied under the fragment lock only once the lane thread has actually
started (a failed handoff never decays). The debit commit is the plain
``e += g - deq(fresh) - deq(debt)``; a commit made at the deadline without
a verdict (UNCERTAIN) first keeps a copy of the post-scale residual
(``pre_debit``: one fp32 fragment, only for such commits, freed by the
verdict or the record), so a verdict of "definitely unsent" restores it
bit for bit (the window goes back to theta for re-capture); an absent
record settles an uncertain offer as LATE
(``s*e0 + g``), and every interleaving of verdict and record ends in the
same ``e`` -- no retroactive correction, no tombstone, no backup. A permit
of the send lane is held at most ``send_deadline_s`` per upload: the RPC
thread is abandoned past it (``send_abandoned``; it still counts against
the lane until it returns and its verdict still settles the pending). Every
send is fenced on the RPC thread under ``_fence_lock`` (pending identity,
incarnation, hydrate flag, seal) right before ``transport.send``; a
hydrate's bump takes the same lock, publishes the new incarnation
(``on_incarnation``) and asks in-flight older RPCs to stop
(``cancel_send`` when the transport has it, through ONE bounded
per-RPC-deduplicated ``trunk-learner-cancel`` worker) BEFORE the local
reset. What the learner cannot close alone: a send fenced before a bump
whose bytes reach the relay after it (``orphan_sends_after_bump``,
``trunk_ORPHAN_SEND``): the box holds no accounting for it (the hydrate
zeroed ``e``), nothing is counted twice locally, the home must fence it by
incarnation. One live encode job per fragment, one FIFO token per fragment.
A record row that names the pending's own offer id is honoured whatever
incarnation it carries (offer ids are unique per pending).

GDN2 ownership migration fence (mesh/runtime/gdn2_migration.py): the
checkpoint payload key ``migration_epoch`` ({fragment: lane epoch}) lands on
``_migration_epoch``; a pending whose ``fragment_generation`` is below its
fragment's epoch is PRE-MIGRATION phantom work and every disposition path
(``_resolve_pending``, ``_settle_send``, ``_commit_send``,
``_encode_and_send``) settles it without re-credit, banking or un-debit
(counter ``migration_fenced_dispositions``). An empty map (every
never-migrated checkpoint, the default) fences nothing.

Training-thread install cost knobs (MFU, 2026-09-07; both default OFF)
--------------------------------------------------------------------
* ``MESH_TRUNK_INSTALL_FOREACH=1`` (``LearnerConfig.install_foreach``): the
  model-safe swap copies ``Pub_next`` into every alias slice with ONE host->
  device transfer per target device (a persistent bf16 staging vector) and
  ``torch._foreach_copy_`` per (device, dtype) group instead of one pageable
  ``.to(device, dtype)`` + ``copy_`` per view per alias; the fold-on-install
  gathers the live slices with ``_foreach_copy_`` into a persistent fp32
  staging vector and moves them to the state device in ONE transfer instead
  of one synchronous copy per view. Same bytes (bf16->fp32 is exact either
  side of the bus), same call site, same locks, same stream -- WHEN the
  parameters change is untouched (tests/runtime/test_trunk_install_foreach.py).
* ``MESH_TRUNK_FOLD_THREADS=N`` (``LearnerConfig.fold_threads``): the fold's
  ELEMENTWISE host math (``cur - ref``, ``e.add_``, ``delta.pow(2)``) runs
  under ``torch.set_num_threads(N)`` (torchrun pins the process to ONE
  intra-op thread); the ``sum`` that feeds ``fold_norm_*`` stays single-
  threaded so the metric is bitwise the single-thread value. Process-wide
  for the duration of the fold (other threads' ops in that window also get
  N threads).
Per-phase timers (always on, ``metrics()["install_copy_ms_last"]``,
``fold_ms_last``, ``fold_transfer_ms_last``) attribute the swap.
"""

from __future__ import annotations

from mesh.runtime import threads as _mesh_threads

from mesh.runtime.trunk_syncer.density import DensityPolicy

import collections
import dataclasses
import json
import logging
import math
import os
import threading
import time
import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np
import torch

from mesh.runtime.backbone import csrda_wire as wire
from mesh.runtime.canonical_root import blake
from mesh.runtime.coupled_sparse_rda import (
    CoupledSparseRDAConfig,
    TensorFragmentView,
    _BlockPacket,
    _encode_block_packet,
    _encode_fragment_lanes,
    fragment_offsets,
)
from mesh.runtime.trunk_client import STATE_MAGIC, decode_state_blob, fragment_digest_of

# S1a's wire dataclasses and S1b's install reference are written in parallel:
# import them when present, otherwise the constructor requires the caller to
# hand in equivalents (tests use local stand-ins). A broken module still
# raises loudly -- only a MISSING module falls through.
try:
    from mesh.runtime.trunk_syncer.wire import Envelope as _WireEnvelope
    from mesh.runtime.trunk_syncer.wire import LanePacket as _WireLanePacket
    from mesh.runtime.trunk_syncer.wire import cid_of as _cid_of
except ModuleNotFoundError as _exc:  # pragma: no cover - depends on S1a landing
    if _exc.name != "mesh.runtime.trunk_syncer.wire":
        raise
    _WireEnvelope = None
    _WireLanePacket = None
    _cid_of = blake
try:
    from mesh.runtime.trunk_syncer.install import install as _reference_install
except ModuleNotFoundError as _exc:  # pragma: no cover - depends on S1b landing
    if _exc.name != "mesh.runtime.trunk_syncer.install":
        raise
    _reference_install = None


from mesh.runtime.trunk_syncer import router_avg
from mesh.runtime.trunk_syncer import learner_ops as _learner_ops

logger = logging.getLogger(__name__)


def _log_event(name: str, payload: Mapping) -> None:
    """One machine-readable line on stdout (the trainer log) and the logger."""
    line = f"{name}={json.dumps(dict(payload), sort_keys=True, default=str)}"
    print(line, flush=True)
    logger.warning(line)


CLASS_RDA = "rda"
CLASS_AVG = "avg"
CLASSES = (CLASS_AVG, CLASS_RDA)   # wire order: an envelope's lanes are sorted by class
LANE_OF_CLASS = {CLASS_RDA: "normal", CLASS_AVG: "sensitive"}
WIRE_LANE_OF_CLASS = {CLASS_RDA: wire.LANE_NORMAL, CLASS_AVG: wire.LANE_SENSITIVE}

KIND_UPDATE = "UPDATE"
KIND_NOOP = "NOOP"
DISPOSITION_ACCEPTED = "accepted"
DISPOSITION_LATE = "late"

INSTALL_UPDATE = "update"
INSTALL_NOOP = "noop"
INSTALL_HYDRATE = "hydrate"
INSTALL_FINAL = "final"
REASON_FINAL = "final"
SEALED = "sealed"

# Record signatures in use: how long a term heard from an (unsigned) head and not yet seen on a signed
# record makes a learner wait (TrunkLearner._hear_head_term). One default lease period of a trunk home
# (trunk_home.DEFAULT_LEASE_TTL_S): a home that took a fragment's lease commits a record, a NOOP at
# least, within its round deadline, which is far inside one lease period; a term no record shows for a
# whole lease period is one no home is publishing under. Constants, not configuration: no host can
# lengthen the time a relay's word alone stops a fragment.
HEAD_TERM_HINT_WAIT_S = 300.0
HEAD_TERM_HINT_QUIET_MAX_S = 64 * HEAD_TERM_HINT_WAIT_S


class TrunkLearnerError(RuntimeError):
    """A learner-side contract violation (nothing was mutated)."""


class FoldError(TrunkLearnerError):
    """A fold worker or synchronous fold failure; sticky and fatal to the step thread."""

    fatal_protocol = True


class HydrateError(TrunkLearnerError):
    """A hydrate attempt could not reach a verified head state."""


class SendRefused(TrunkLearnerError):
    """Transport contract (S3): raised by ``LearnerTransport.send`` when the
    relay DEFINITELY did not accept the envelope (nothing durable happened),
    so the learner rolls the offer back without any EF debit. Any other
    exception from ``send`` is UNCERTAIN (the relay may hold the envelope):
    the debit is committed and the record's disposition settles it (absence
    == late == full re-credit). A transport may also mark its own exception
    type with ``refused = True``; ``reason == "sealed"`` means the fragment
    is FINAL on the relay (the learner stops offering and polls for the
    FINAL record)."""

    def __init__(self, reason: str = "", detail: str = "") -> None:
        super().__init__(f"{reason}: {detail}" if detail else reason)
        self.reason = str(reason)
        self.refused = True


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------


def parse_density_schedule(spec: str) -> tuple[tuple[int, float], ...]:
    """``0:0.125,4096:0.0625`` -> ((0, 0.125), (4096, 0.0625)); sorted, unique."""
    out: list[tuple[int, float]] = []
    for raw in str(spec).split(","):
        part = raw.strip()
        if not part:
            continue
        if ":" not in part:
            raise ValueError(f"density schedule entry must be start:value, got {part!r}")
        start_s, value_s = part.split(":", 1)
        start, value = int(start_s), float(value_s)
        if start < 0 or not (0.0 < value <= 1.0):
            raise ValueError(f"invalid density schedule entry {part!r}")
        out.append((start, value))
    if not out:
        raise ValueError("density schedule is empty")
    out.sort(key=lambda item: item[0])
    if len({s for s, _ in out}) != len(out):
        raise ValueError(f"density schedule has duplicate starts: {spec!r}")
    return tuple(out)


DEBT_OFFER_CAP_VALIDATED = "validated"
DEBT_OFFER_CAP_OFF = "off"
_UNCAPPED_RATIO = 1e30   # offered_debt_scale clamps fresh*ratio/debt to 1: no magnitude cap


def normalize_debt_offer_cap(value) -> str | float:
    if isinstance(value, str):
        text = value.strip().lower()
        if text in (DEBT_OFFER_CAP_VALIDATED, ""):
            return DEBT_OFFER_CAP_VALIDATED
        if text in (DEBT_OFFER_CAP_OFF, "none", "0"):
            return DEBT_OFFER_CAP_OFF
        value = float(text)
    ratio = float(value)
    if not math.isfinite(ratio) or ratio <= 0.0:
        raise ValueError(f"debt_offer_cap must be 'validated', 'off' or a positive ratio, got {value!r}")
    return ratio


def debt_offer_cap_for_memory_mode(memory_mode: str) -> str:
    """The box-side cap the syncer's memory arm needs: DD_PLAIN = no debt cap
    (design 4.5); every other arm = the validated ramp."""
    return DEBT_OFFER_CAP_OFF if str(memory_mode).strip().lower() == "dd_plain" else DEBT_OFFER_CAP_VALIDATED


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name, "").strip()
    return int(raw) if raw else int(default)


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name, "").strip()
    return float(raw) if raw else float(default)


@dataclass(frozen=True)
class LearnerConfig:
    """Box-side knobs (design section 11; env names in ``from_env``)."""

    H: int = 24                       # steps per fragment period (P == H fragments)
    tau: int = 2                      # admission slack in steps (telemetry here)
    phase: int = 0                    # fragment offset phase (``fragment_offsets``)
    density_schedule: tuple[tuple[int, float], ...] = ((0, 0.125), (4096, 0.0625))
    density_policy: bool = False
    fragment_hydrate: bool = False
    hydrate_workers: int = 1
    publication_residual: bool = False
    declare_nominal: bool = False
    debt_density_ratio: float = 0.25  # rho_debt = ratio x rho_fresh
    debt_offer_scale: float = 1.0     # rho_debt_offer: value scale of the offered debt
    # Box-side debt-offer cap (the validated encoder's ramp 0.25 -> 0.5 x
    # ||fresh|| / ||debt||): "validated" | "off" (DD_PLAIN: no debt cap) |
    # a fixed ratio x ||fresh||. Env MESH_TRUNK_DEBT_OFFER_CAP, else derived
    # from MESH_TRUNK_MEMORY (dd_plain -> off).
    debt_offer_cap: str | float = "validated"
    sensitive_density: float | None = None   # None = the schedule value (production)
    ef_beta: float = 1.0              # e <- ef_beta * e + g - sent (1 == exact conservation)
    debt_max_age: int = 16            # versions unserviced -> full-density debt offer
    debt_leak_threshold: float = 3.0  # ||e|| / ||g|| above this ...
    debt_leak_after: int = 10         # ... for this many boundaries ...
    debt_leak_decay: float = 0.9      # ... leaks e <- decay * e each boundary (last resort)
    rewarm_steps: int = 24            # LR re-warm after a hydrate; counters reset after it
    hydrate_mbps: float = 24.0        # hydrate download budget (0 = unpaced)
    hydrate_retry_s: float = 5.0      # back-off between failed hydrate attempts of a fragment
    hydrate_jitter_s: float = 0.0     # per-box random start delay of a hydrate (storm spreading)
    # Window anchoring (2026-09-04 phase-lock fix): a fragment's boundary is
    # H steps after its LAST INSTALL (NOOP or UPDATE), so a start stagger or
    # rate drift never accumulates into a permanent phase offset that keeps a
    # box late (refused stale_version) every round. The genesis window
    # (nothing installed yet) keeps the fragment offsets. Off = the original
    # ``step % H == offset`` schedule (the unit-test contract).
    # P1 changes capture timing and token accounting, never the EF arithmetic.
    terminal_drain: bool = False
    terminal_flush_wait_s: float | None = None  # default: one period plus P1 margin
    p1_partial: bool = False
    p1_margin_s: float = 2.0
    p1_phase_jitter: bool = False     # deterministic earlier-only capture, at most one step
    slack_steps: int = 0
    # Sealed fragment-coverage schedule (TRUNK_COVERAGE.md): a boundary is
    # taken only on the rounds this learner's identity is scheduled for
    # (``coverage.scheduled`` with the strata count the home stamped in the
    # record of the slot's version). Off = every boundary offers.
    coverage_spread: bool = False
    coverage_min_strata: int = 0      # sealed: the strata count of the rotation that starts at version 0
    anchor_windows: bool = False
    # At every overwrite fold theta - base into e (base = this version's
    # boundary snapshot when one exists, else Pub): the steps a box takes after
    # its boundary (round latency) and a behind box's whole local progress
    # become debt instead of being dropped. Off = the plain DD overwrite.
    fold_on_install: bool = False
    # Batched install / fold transfers and fold host threads (module
    # docstring, "Training-thread install cost knobs"); both default OFF.
    install_foreach: bool = False
    fold_threads: int = 0
    # Density schedule keyed to the fleet clock (version * H +
    # global_step_offset) instead of the box's local step: a behind box
    # switches density with the fleet, not late.
    schedule_by_version: bool = False
    global_step_offset: int = 0
    # Debt-age forcing: the debt lane is re-encoded at the class view's own
    # hq4 geometry with a DENSER top-k: max(multiplier x the normal debt
    # density, min_density), at most 1.0. value_bits / geometry never
    # change, so the syncer's identity admission and merge binding accept
    # the frame and the fresh lane is untouched. The 0.5 floor is what the
    # soak's "at least half of the residual support" criterion needs: a
    # residual that is dense on the class (every coordinate after one full
    # re-credit) cannot be half-covered by any top-k below 0.5, whatever the
    # fresh density is.
    forced_debt_density_multiplier: float = 2.0
    forced_debt_min_density: float = 0.5
    send_deadline_s: float = 30.0     # the offer worker waits this long for a send; beyond it: uncertain
    # Sealed offer_send_min_kbps (0 = off: the fixed deadline above for every offer). > 0: an offer of n
    # bytes (its frames before the compact coding) may take n * 8 / (this many kbit/s) seconds when that is
    # longer than send_deadline_s. A fixed 30 s is missed by a 22 MB offer on one stream at 0.5 percent loss
    # (about 7 Mbit/s) although the upload is making progress; the missed deadline abandons it.
    send_min_kbps: int = 0
    # Bounded send lane (n25, 2026-09-04): at most this many uploads at once
    # and this many helpers in the lane (uploading + waiting). A boundary the
    # lane cannot take is kept locally (refused, no encode, no debit:
    # re-captured at the next boundary) instead of piling one more crawling
    # upload onto a thin uplink. Not a rate cap: every boundary still offers.
    max_inflight_sends: int = 2
    send_queue_max: int = 8
    # Uplink throttle: this many CONSECUTIVE deadline misses on a fragment
    # (0 = never) mark it throttled until a send makes the deadline again:
    # no forced full-density debt lane, the offer worker waits only
    # throttled_send_wait_s per send, every offer counted in
    # ``uplink_throttled`` (metrics + trunk_UPLINK_THROTTLED log line).
    uplink_throttle_after: int = 3
    throttled_send_wait_s: float = 1.0
    poll_stall_alarm_s: float = 120.0  # metrics flag when a fragment's record poll is older than this
    hydrate_alarm_s: float = 1200.0   # metrics flag when a hydrate runs longer
    keep_blobs: int = 8               # relay retention; further behind => hydrate
    # Sealed offer_coding "compact1": lane frames are written with ascending positions inside every
    # block, which is what the upload's compact coding needs (csrc_compact.py). Same content.
    offer_canonical: bool = False
    # Sealed history_across_terms. A learner adopts the newest term it sees in a fresh head, and refuses a
    # record published under a lower term (a deposed home's publication). After a home moved, every
    # record a learner behind the move still has to install carries the old term: without this key it
    # installs none of them, asks for the same record and its blob again on every poll, and gets out only
    # when the head is more than keep_blobs versions ahead (seen on real hardware: no install in 30
    # updates, 168 GB in 17 minutes). With the key, a lower-term record at or below the version of a fresh
    # head the learner has seen is the run's history and is installed, its digests checked as always.
    history_across_terms: bool = False
    # Sealed sync_compact (compact.py). max_chain >= 2: a fragment that is two or more versions
    # behind is brought to the newest version with ONE delta composed by a mirror from the published
    # blobs, verified against the signed digest of that version (0 = every version is installed by
    # itself, as before). period_s > 0: a fragment is left where it is until this learner's own turn on
    # it comes, an offer of its own waits for its record, max_chain versions wait or period_s passed.
    sync_compact_max_chain: int = 0
    sync_compact_period_s: float = 0.0
    sync_compact_dyadic: bool = False     # ask for power-of-two aligned pieces and compose them here (compact.aligned_pieces)
    block_size: int = 4096
    value_bits: int = 4
    ramp_boundaries: int = 64         # validated debt-offer-cap ramp (keyed by version)
    poll_interval_s: float = 1.0      # side-thread record poll cadence
    multi_fragment_poll: bool = False  # opt-in via sealed policy/config: batch all fragment heads in 1 RPC (kill switch MESH_TRUNK_MULTI_FRAGMENT_POLL=0)
    poll_workers: int = 1            # direct/manual callers are synchronous; from_env enables 4
    step_s_ema_beta: float = 0.2      # EMA of the wall time per training step (Envelope.step_s)
    head_check_every_polls: int = 8   # transport.head() cadence when no record arrives
    auto_hydrate: bool = True         # the side thread runs flagged hydrates itself
    require_adapter: bool = True      # construction needs on_reset= or optimizer= (MESH_TRUNK_REQUIRE_ADAPTER=0 waives)
    # Trunk-home outage handling. Every field is OFF at its default and is set only from the sealed
    # ``legacy_trunk_home.outage`` map (mesh/control/trunk_outage.py); TRUNK_OUTAGE.md has the
    # incident each one answers.
    # A committed record published under an EARLIER home term than the one adopted from the head is
    # installed when it extends the installed chain and its term is not below the term of the record
    # already installed (terms never decrease along a committed chain). Off: any record under a term
    # below the adopted one is dropped (the fence of a superseded home), which a learner that is behind
    # across a home restart can never get past.
    replay_earlier_terms: bool = False
    # Hard cap on bytes pulled for one fragment (record blobs and absolutes) since its last staged
    # install, in percent of the fragment's own absolute size; 0 = no cap. A breach is an alarm line
    # (``trunk_FETCH_BUDGET_EXCEEDED``) and the fragment fetches nothing for ``fetch_cooldown_s``
    # (doubling per consecutive breach, at most one hour).
    fetch_budget_pct: int = 0
    fetch_cooldown_s: float = 300.0
    # A fragment whose home has committed no record for this long (and whose lease term has not
    # moved) is STALLED; all of them stalled is a trunk outage. 0 = no detection. The state and its
    # numbers are in ``health()``; entering, every five minutes while it lasts, and leaving print
    # ``trunk_OUTAGE_ALARM`` / ``trunk_OUTAGE_CLEARED``.
    stall_alarm_s: float = 0.0
    # Records flow but none has accepted an offer of this learner for this long: ``offers_unmerged``.
    unmerged_alarm_s: float = 0.0
    # > 0: an offer still unanswered when its home came back under a NEW lease term is withdrawn and
    # captured again (a larger window, a new offer id, a fresh signature, the next fragment generation
    # so that the home drops the old envelope). The returned home refuses every envelope of the older
    # term, so the offer's age does not matter (the value was an age threshold at first and is kept
    # as the switch for runs already sealed with it). 0 = off: the learner waits for the home's next
    # record to name the offer late.
    rebuild_stale_offers_s: float = 0.0
    # Sealed outage.generation_from_records. A home refuses, per fragment, every offer of a learner's
    # node:incarnation whose generation is below the highest it has seen from it (``stale_generation``).
    # A process restored from a local checkpoint holds the generations of the checkpoint, which are
    # lower than those the homes saw when the generation moved after it was written (a rebuild after a
    # change of the home's lease term, a hydrate): every offer is then refused for good. True: the
    # learner takes the generation from the homes' signed records (``_adopt_generation``) and its
    # health says ``offers_refused`` while the records refuse a fragment's offers. False: as before.
    generation_from_records: bool = False
    # Sealed legacy_trunk_home.operator_pause (operator_pause.py): the sealed operator key and the run id.
    # With them a learner that installs a verified pause record of any fragment holds its training step
    # (health ``operator_paused``, ``pause_due``) until that fragment's next record. None: no such hold.
    operator_pause_pubkey: bytes | None = None
    operator_pause_run_id: str = ""
    # Sealed outage.start_relay_majority: the protocol check at start passes with a silent minority of
    # the trunk endpoints (backbone/trunk_transport.py verify_protocol). False: every endpoint must answer.
    start_relay_majority: bool = False
    # While EVERY fragment is stalled the learner trains at most this many further steps and then
    # asks its trainer to pause (``pause_due``); 0 = keep training. See TRUNK_OUTAGE.md for why the
    # sealed value is H + tau + slack_steps.
    outage_max_local_steps: int = 0
    # Sealed legacy_trunk_home.checkpoint_free: learners write no training checkpoints, report
    # "checkpoint-free" in health, and hold offers on fresh incarnations until at least one
    # completed data grant is available to cite (eliminating guard_retry_grant_id_missing).
    checkpoint_free: bool = False
    csrda: CoupledSparseRDAConfig = field(default_factory=CoupledSparseRDAConfig)
    # Identity / placement knobs the trainer wiring routes through the config
    # (constructor keyword arguments take precedence when given).
    sensitive_names: tuple[str, ...] = ()     # parameter names of the `avg` class
    run_epoch: int = 0
    term: int = 0
    state_device: str | None = "cpu"          # Pub / e / install / encode device (design 11: cpu); None = training device

    def __post_init__(self) -> None:
        if not math.isfinite(self.p1_margin_s) or self.p1_margin_s < 0 or self.slack_steps < 0:
            raise ValueError("P1 margin and slack must be non-negative and finite")
        if self.terminal_flush_wait_s is not None and (
                not math.isfinite(self.terminal_flush_wait_s) or self.terminal_flush_wait_s < 0):
            raise ValueError("terminal flush wait must be non-negative and finite")
        if self.H < 1:
            raise ValueError("H must be >= 1")
        if self.tau < 0:
            raise ValueError("tau must be >= 0")
        # The schedule is accepted in its env form ("0:0.125,4096:0.0625"),
        # as a mapping {start: density} or as (start, density) pairs, and
        # normalized to sorted pairs (the trainer passes the env string).
        raw = self.density_schedule
        if isinstance(raw, str):
            schedule = parse_density_schedule(raw)
        elif isinstance(raw, Mapping):
            schedule = tuple(sorted((int(k), float(v)) for k, v in raw.items()))
        else:
            schedule = tuple(sorted((int(k), float(v)) for k, v in raw))
        object.__setattr__(self, "density_schedule", schedule)
        if not self.density_schedule:
            raise ValueError("density_schedule must not be empty")
        for start, value in self.density_schedule:
            if start < 0 or not (0.0 < value <= 1.0):
                raise ValueError(f"bad density schedule entry {(start, value)!r}")
        if not (0.0 <= self.debt_density_ratio <= 1.0):
            raise ValueError("debt_density_ratio must be in [0, 1]")
        if self.debt_offer_scale < 0.0:
            raise ValueError("debt_offer_scale must be >= 0")
        object.__setattr__(self, "debt_offer_cap", normalize_debt_offer_cap(self.debt_offer_cap))
        if self.sensitive_density is not None and not (0.0 < self.sensitive_density <= 1.0):
            raise ValueError("sensitive_density must be in (0, 1]")
        if not (0.0 <= self.ef_beta <= 1.0):
            raise ValueError("ef_beta must be in [0, 1]")
        if self.debt_max_age < 0 or self.debt_leak_after < 0 or self.rewarm_steps < 0:
            raise ValueError("debt_max_age, debt_leak_after, rewarm_steps must be >= 0")
        if self.debt_leak_threshold < 0.0 or not (0.0 <= self.debt_leak_decay <= 1.0):
            raise ValueError("bad leak knobs")
        if self.keep_blobs < 1:
            raise ValueError("keep_blobs must be >= 1")
        if self.poll_workers < 1:
            raise ValueError("poll_workers must be >= 1")
        if not (0.0 < self.step_s_ema_beta <= 1.0):
            raise ValueError("step_s_ema_beta must be in (0, 1]")
        if self.block_size < 1 or self.block_size > 65535:
            raise ValueError("block_size must be in [1, 65535]")
        if self.value_bits not in (2, 4, 8, 16, 32):
            raise ValueError(f"unsupported value_bits={self.value_bits}")
        if self.forced_debt_density_multiplier < 1.0:
            raise ValueError("forced_debt_density_multiplier must be >= 1")
        if not (0.0 <= self.forced_debt_min_density <= 1.0):
            raise ValueError("forced_debt_min_density must be in [0, 1]")
        if isinstance(self.send_min_kbps, bool) or int(self.send_min_kbps) < 0:
            raise ValueError("send_min_kbps must be a non-negative integer")
        if self.hydrate_retry_s < 0.0 or self.hydrate_jitter_s < 0.0 or self.send_deadline_s <= 0.0:
            raise ValueError("hydrate_retry_s, hydrate_jitter_s must be >= 0 and send_deadline_s > 0")
        if self.hydrate_workers < 1 or self.hydrate_workers > 8:
            raise ValueError('hydrate_workers must be between 1 and 8')
        if self.max_inflight_sends < 1 or self.send_queue_max < self.max_inflight_sends:
            raise ValueError("max_inflight_sends must be >= 1 and send_queue_max >= max_inflight_sends")
        if self.uplink_throttle_after < 0 or self.throttled_send_wait_s < 0.0 or self.poll_stall_alarm_s <= 0.0:
            raise ValueError("uplink_throttle_after, throttled_send_wait_s must be >= 0 and poll_stall_alarm_s > 0")
        object.__setattr__(self, "sensitive_names", tuple(sorted(str(n) for n in self.sensitive_names)))
        if self.run_epoch < 0 or self.term < 0:
            raise ValueError("run_epoch and term must be >= 0")

    @classmethod
    def from_env(cls, **overrides) -> "LearnerConfig":
        debt_lane = _env_int("MESH_TRUNK_DEBT_LANE", 1) != 0
        raw_device = os.environ.get("MESH_TRUNK_STATE_DEVICE", "cpu").strip()
        state_device = None if raw_device.lower() in ("", "none", "training") else raw_device
        raw_sensitive = os.environ.get("MESH_TRUNK_SENSITIVE_DENSITY", "").strip()
        values = dict(
            H=_env_int("MESH_TRUNK_H", 24),
            tau=_env_int("MESH_TRUNK_TAU", 2),
            density_schedule=parse_density_schedule(
                os.environ.get("MESH_TRUNK_DENSITY_SCHEDULE", "0:0.125,4096:0.0625")
            ),
            density_policy=_env_int("MESH_TRUNK_DENSITY_POLICY", 0) != 0,
            fragment_hydrate=_env_int("MESH_TRUNK_FRAGMENT_HYDRATE", 0) != 0,
            hydrate_workers=_env_int("MESH_TRUNK_HYDRATE_WORKERS", 1),
            publication_residual=_env_int("MESH_TRUNK_PUBLICATION_RESIDUAL", 0) != 0,
            declare_nominal=_env_int("MESH_TRUNK_DECLARE_NOMINAL", 0) != 0,
            # MESH_TRUNK_DEBT_LANE=0 (wave-2 single-lane EF) wins over the ratio
            debt_density_ratio=_env_float("MESH_TRUNK_DEBT_DENSITY_RATIO", 0.25) if debt_lane else 0.0,
            state_device=state_device,
            # avg follows the schedule (design 9) unless the canary pins it explicitly
            sensitive_density=float(raw_sensitive) if raw_sensitive else None,
            debt_offer_scale=_env_float("MESH_TRUNK_DEBT_OFFER_SCALE", 1.0),
            ef_beta=_env_float("MESH_TRUNK_EF_BETA", 1.0),
            debt_max_age=_env_int("MESH_TRUNK_DEBT_MAX_AGE", 16),
            debt_leak_threshold=_env_float("MESH_TRUNK_DEBT_LEAK_THRESHOLD", 3.0),
            debt_leak_decay=_env_float("MESH_TRUNK_DEBT_LEAK_DECAY", 0.9),
            debt_leak_after=_env_int("MESH_TRUNK_DEBT_LEAK_AFTER", 10),
            rewarm_steps=_env_int("MESH_TRUNK_REWARM_STEPS", 24),
            hydrate_mbps=_env_float("MESH_TRUNK_HYDRATE_MBPS", 24.0),
            keep_blobs=_env_int("MESH_TRUNK_KEEP_BLOBS", 8),
            terminal_drain=_env_int("MESH_TRUNK_TERMINAL_DRAIN", 0) != 0,
            terminal_flush_wait_s=(_env_float("MESH_TRUNK_TERMINAL_FLUSH_WAIT_S", 0.0)
                                   if os.environ.get("MESH_TRUNK_TERMINAL_FLUSH_WAIT_S", "").strip() else None),
            p1_partial=_env_int("MESH_TRUNK_P1_PARTIAL", 0) != 0,
            p1_margin_s=_env_float("MESH_TRUNK_P1_MARGIN_S", 2.0),
            p1_phase_jitter=_env_int("MESH_TRUNK_P1_PHASE_JITTER", 0) != 0,
            slack_steps=_env_int("MESH_TRUNK_SLACK_STEPS", 0),
            coverage_spread=_env_int("MESH_TRUNK_COVERAGE_SPREAD", 0) != 0,
            coverage_min_strata=_env_int("MESH_TRUNK_COVERAGE_MIN_STRATA", 0),
            anchor_windows=_env_int("MESH_TRUNK_ANCHOR_WINDOWS", 1) != 0,
            fold_on_install=_env_int("MESH_TRUNK_FOLD_ON_INSTALL", 1) != 0,
            install_foreach=_env_int("MESH_TRUNK_INSTALL_FOREACH", 0) != 0,
            fold_threads=_env_int("MESH_TRUNK_FOLD_THREADS", 0),
            schedule_by_version=_env_int("MESH_TRUNK_SCHEDULE_BY_VERSION", 1) != 0,
            global_step_offset=_env_int("MESH_TRUNK_GLOBAL_STEP_OFFSET", 0),
            require_adapter=_env_int("MESH_TRUNK_REQUIRE_ADAPTER", 1) != 0,
            forced_debt_min_density=_env_float("MESH_TRUNK_FORCED_DEBT_MIN_DENSITY", 0.5),
            send_deadline_s=_env_float("MESH_TRUNK_SEND_DEADLINE_S", 30.0),
            max_inflight_sends=_env_int("MESH_TRUNK_MAX_INFLIGHT_SENDS", 2),
            send_queue_max=_env_int("MESH_TRUNK_SEND_QUEUE_MAX", 8),
            uplink_throttle_after=_env_int("MESH_TRUNK_UPLINK_THROTTLE_AFTER", 3),
            throttled_send_wait_s=_env_float("MESH_TRUNK_THROTTLED_SEND_WAIT_S", 1.0),
            poll_stall_alarm_s=_env_float("MESH_TRUNK_POLL_STALL_ALARM_S", 120.0),
            poll_workers=_env_int("MESH_TRUNK_POLL_WORKERS", 4),
            multi_fragment_poll=_env_int("MESH_TRUNK_MULTI_FRAGMENT_POLL", 0) != 0,
            debt_offer_cap=(
                os.environ.get("MESH_TRUNK_DEBT_OFFER_CAP", "").strip()
                or debt_offer_cap_for_memory_mode(os.environ.get("MESH_TRUNK_MEMORY", "control"))
            ),
        )
        values.update(overrides)
        return cls(**values)

    @property
    def debt_lane_enabled(self) -> bool:
        return self.debt_density_ratio > 0.0

    def forced_debt_density(self, step: int, cls_name: str) -> float:
        """Density of a forced debt lane: max(multiplier x normal debt density,
        min_density), at most 1.0 (hq4 top-k, same geometry as every frame)."""
        fresh = self.densities_at(step)[cls_name]
        normal = fresh * self.debt_density_ratio
        return float(min(1.0, max(normal * self.forced_debt_density_multiplier, self.forced_debt_min_density)))

    def densities_at(self, step: int) -> dict[str, float]:
        """The fresh density actually used per class at ``step``: the schedule
        for ``rda``; ``avg`` follows it unless ``sensitive_density`` is set."""
        density = self.density_at(step)
        return {CLASS_RDA: density, CLASS_AVG: float(self.sensitive_density) if self.sensitive_density is not None else density}

    def density_at(self, step: int) -> float:
        value = self.density_schedule[0][1]
        for start, density in self.density_schedule:
            if int(step) >= start:
                value = density
        return float(value)


# ---------------------------------------------------------------------------
# Fragment flat layout
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FragmentLayout:
    """The fragment's tensors as ONE flat vector: canonical key order (sorted
    view keys), each slice flattened row-major. ``install`` indexes this
    vector; the digest is ``fragment_digest_of`` over the per-key slices."""

    fragment_id: int
    views: tuple[TensorFragmentView, ...]
    key_order: tuple[str, ...]
    offsets: tuple[int, ...]
    numels: tuple[int, ...]
    shapes: tuple[tuple[int, ...], ...]
    sensitive_keys: frozenset
    numel: int

    @classmethod
    def from_views(
        cls,
        fragment_id: int,
        views: Sequence[TensorFragmentView],
        params: Mapping[str, torch.Tensor],
        *,
        sensitive_names: Sequence[str] = (),
    ) -> "FragmentLayout":
        ordered = sorted(views, key=lambda v: v.key)
        keys = [v.key for v in ordered]
        if len(set(keys)) != len(keys):
            raise ValueError(f"fragment {fragment_id}: duplicate view keys")
        sensitive = set(sensitive_names)
        offsets: list[int] = []
        numels: list[int] = []
        shapes: list[tuple[int, ...]] = []
        sens_keys: set[str] = set()
        off = 0
        for view in ordered:
            if view.name not in params:
                raise KeyError(f"fragment {fragment_id}: missing parameter {view.name!r}")
            sel = view.select(params[view.name])
            shape = tuple(int(s) for s in sel.shape)
            n = int(sel.numel())
            if n < 1:
                raise ValueError(f"fragment {fragment_id}: empty slice {view.key!r}")
            offsets.append(off)
            numels.append(n)
            shapes.append(shape)
            if view.name in sensitive:
                sens_keys.add(view.key)
            off += n
        return cls(
            fragment_id=int(fragment_id),
            views=tuple(ordered),
            key_order=tuple(keys),
            offsets=tuple(offsets),
            numels=tuple(numels),
            shapes=tuple(shapes),
            sensitive_keys=frozenset(sens_keys),
            numel=off,
        )

    @property
    def router(self) -> bool:
        return bool(self.key_order) and all(self.class_of(k) == "router_avg" for k in self.key_order)

    def class_of(self, key: str) -> str:
        if router_avg.enabled() and router_avg.family_name(key):
            return "router_avg"
        return CLASS_AVG if key in self.sensitive_keys else CLASS_RDA

    def keys_of_class(self, cls_name: str) -> tuple[str, ...]:
        return tuple(k for k in self.key_order if self.class_of(k) == cls_name)

    def named(self, flat: torch.Tensor) -> dict[str, torch.Tensor]:
        """Per-key VIEWS into ``flat`` at the slice shapes (no copy)."""
        if int(flat.numel()) != self.numel:
            raise ValueError(f"flat vector has {flat.numel()} elements, layout needs {self.numel}")
        out: dict[str, torch.Tensor] = {}
        for key, off, n, shape in zip(self.key_order, self.offsets, self.numels, self.shapes):
            out[key] = flat[off:off + n].view(shape)
        return out

    def flatten(self, tensors: Mapping[str, torch.Tensor], *, dtype=None, device=None) -> torch.Tensor:
        """Concatenate ``tensors[key]`` (slice-shaped) into a fresh flat vector."""
        first = tensors[self.key_order[0]]
        dtype = dtype or first.dtype
        device = device or first.device
        flat = torch.empty(self.numel, dtype=dtype, device=device)
        for key, off, n, shape in zip(self.key_order, self.offsets, self.numels, self.shapes):
            t = tensors[key]
            if tuple(t.shape) != shape:
                raise ValueError(f"{key!r}: shape {tuple(t.shape)} != layout {shape}")
            flat[off:off + n].copy_(t.detach().reshape(-1).to(device=device, dtype=dtype))
        return flat

    def shim_views(self) -> list[TensorFragmentView]:
        """Views over pre-sliced per-key tensors (the async worker's own convention)."""
        return [TensorFragmentView(name=key, key_override=key) for key in self.key_order]

    def digest(self, flat: torch.Tensor) -> str:
        return fragment_digest_of(self.named(flat))


def fragment_layouts(
    fragments: Sequence[Sequence[TensorFragmentView]],
    params: Mapping[str, torch.Tensor],
    *,
    sensitive_names: Sequence[str] = (),
) -> list[FragmentLayout]:
    return [
        FragmentLayout.from_views(p, views, params, sensitive_names=sensitive_names)
        for p, views in enumerate(fragments)
    ]


# ---------------------------------------------------------------------------
# Per-fragment state
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class InstallReady:
    """A verified shadow buffer the trainer may swap in at its safe point."""

    fragment_id: int
    version: int          # the version the swap installs
    digest: str
    kind: str             # update | noop | hydrate
    ready_at: float       # monotonic seconds


@dataclass
class _PendingClass:
    fresh_idx: torch.Tensor      # flat fragment coordinates of nonzero deq(fresh)
    fresh_vals: torch.Tensor
    debt_idx: torch.Tensor
    debt_vals: torch.Tensor
    fresh_norm: float
    debt_norm: float


@dataclass
class _Pending:
    offer_id: str
    incarnation: int
    version: int
    step: int
    created_at: float
    fragment_generation: int = 0
    sent_at: float | None = None
    per_class: dict = field(default_factory=dict)   # cls -> _PendingClass
    encoded: bool = False          # set atomically WITH the EF debit (never before)
    snapshot: dict | None = None   # theta slices at the boundary until encoded (bankable)
    refused: bool = False          # definitely not sent (refusal / encode failure): re-captured or banked
    refused_reason: str = ""       # transport | encode | lane_full (lane_full retries only when the lane has room)
    inflight: bool = False         # a send helper holds the envelope (queued or uploading)
    debit: "_Debit | None" = None  # the built offer's debit, kept from dispatch until the commit
    pre_scale: dict = field(default_factory=dict)   # cls -> ef_beta x leak applied by the commit (for a revert)
    uncertain: bool = False        # committed at the deadline without a verdict (un-debit-able)
    pre_debit: "torch.Tensor | None" = None   # the post-scale residual before an UNCERTAIN commit (exact undo)
    capture_weight: tuple[int, int] | None = None  # job weight retained for drain entry
    accepted_before_drop: bool | None = None  # disposition recovered by hydrate
    captured_steps: int = 0
    captured_tokens: int = 0
    consumed_steps: int = 0
    consumed_tokens: int = 0
    envelope_steps: int = 0
    envelope_tokens: int = 0
    clamped_tokens: int = 0
    terminal_deadline: float | None = None  # persisted drain dispatch fence
    terminal_prescale: "torch.Tensor | None" = None  # exact undo before terminal dispatch
    base_digest: str = ""          # slot.digest at capture (router_avg offers name it; an install may move slot.digest first)
    term: int = 0                  # the home term the offer was built for (a later term means the home restarted)


@dataclass
class _Debit:
    """Everything the EF debit of one built offer needs, attached to the
    pending BEFORE its send is dispatched and consumed by exactly one commit:
    the offer worker's (after the send outcome, or the deadline) or the
    record path's (a record names the offer while the outcome is still
    unknown: the deferred commit)."""

    pub: torch.Tensor          # the Pub object the offer was diffed against (commit only while it is current)
    deltas: Mapping            # key -> theta - Pub (the encoder's window)
    fresh_rt: Mapping          # key -> round-trip decode of the fresh frame sent
    debt_rt: Mapping           # key -> round-trip decode of the debt frame sent
    per_class: dict            # cls -> _PendingClass (the disposition's re-credit vectors)
    raw_norms: Mapping
    e_norms: Mapping
    pre_scale: Mapping         # cls -> ef_beta x leak
    leak_fires: Mapping
    forced: Mapping
    nbytes: int
    carried_steps: int = 0
    carried_tokens: int = 0
    envelope_steps: int = 0
    envelope_tokens: int = 0
    clamped_tokens: int = 0


@dataclass
class _SendHandle:
    """The offer worker's view of one dispatched send."""

    dispatched_at: float
    done: threading.Event = field(default_factory=threading.Event)   # the lane is finished with this send (settled or abandoned)
    outcome: str = "uncertain"       # accepted | refused | sealed | uncertain | stale | cancelled
    settled: bool = False            # the RPC returned (outcome is its verdict); written under slot.lock
    committed_uncertain: bool = False   # the offer worker committed the debit before the verdict; under slot.lock
    deadline_counted: bool = False   # the miss was counted (by the waiter or the helper), never twice
    fence_reason: str = ""           # why the fence cancelled: incarnation | hydrate | sealed


@dataclass
class _Ready:
    pub_next: torch.Tensor
    version: int
    digest: str
    kind: str
    ready_at: float
    blob_bytes: int = 0
    term: int | None = None   # the term of the record this install applies (None: a hydrate)


@dataclass
class _Slot:
    layout: FragmentLayout
    pub: torch.Tensor                 # bf16 flat Pub_p(v)
    version: int
    digest: str
    e: torch.Tensor                   # fp32 flat residual
    density_policy: DensityPolicy | None = None
    fragment_generation: int = 0
    lock: threading.Lock = field(default_factory=threading.Lock)
    term: int = 0                      # the fragment's HOME term (each home leases independently)
    c_tokens: int = 0
    c_steps: int = 0
    # I6: carried weight is separate from the install-anchored live window.
    carried_steps: int = 0
    carried_tokens: int = 0
    captured_steps: int = 0
    captured_tokens: int = 0
    p1_carried_tokens_clamped: int = 0
    p1_carried_tokens_dropped: int = 0
    p1_stamp_version: int = -1
    p1_close_wall: float = 0.0
    cov_version: int = -1              # version whose record stamped the plan below (coverage_spread)
    cov_m: int = 1                     # strata count of the round that opens at ``cov_version``
    cov_rot: int = 0                   # first version of that round's rotation
    cov_salt: str | None = None        # record digest of ``cov_rot``; None = that record was never seen
    p1_generation: int = 0
    send_s_ema: float = 0.0
    pending: _Pending | None = None
    ready: _Ready | None = None
    debt_age_by_class: dict = field(default_factory=dict)     # cls -> versions since that class's debt was serviced
    leak_streak_by_class: dict = field(default_factory=dict)  # cls -> boundaries with ||e_cls||/||g_cls|| over threshold
    needs_hydrate: bool = False
    hydrate_reason: str = ""
    installs: int = 0                  # r35: installs landed on this fragment (the quantile lanes key on the family's)
    hydrating: bool = False
    hydrate_started_at: float | None = None
    hydrate_needed_since: float | None = None   # latched at the first flag, cleared on success (alarm clock)
    hydrate_retry_at: float = 0.0
    rewarm_until: int | None = None
    polls_since_head: int = 0
    head_version: int = -1             # newest head version the poll thread has seen (-1 = none yet)
    fresh_head_version: int = -1       # newest version a FRESH (not stale) head named (history_across_terms)
    # True from a start that went on without a fresh head of this fragment (sealed
    # outage.start_relay_majority, TrunkLearner._start_without_fresh_head) until one is heard.
    awaiting_start_head: bool = False
    last_g_norm: float = 0.0
    last_e_norm: float = 0.0
    last_record_at: float | None = None
    offers: int = 0
    sealed: bool = False               # FINAL seen (record or relay refusal): never offer again
    final_installed: bool = False      # the FINAL record's overwrite has been swapped in
    final_version: int | None = None
    anchored: bool = False             # an install was swapped in (anchor_windows: boundaries follow installs)
    router_captures: dict = field(default_factory=dict)      # offer_id -> absolute fp32 snapshot (router_avg)
    router_last_capture_step: int = 0                         # the router boundary is H steps after this
    router_capture_versions: dict = field(default_factory=dict)  # offer_id -> base version of that capture
    router_anchor: dict | None = None                         # the capture the next install re-applies theta against
    router_anchor_consumed: str | None = None                 # offer_id the record named accepted (dead after install)
    router_installed: torch.Tensor | None = None
    window_base: dict | None = None    # theta slices at this version's last boundary capture (fold base)
    deadline_streak: int = 0           # consecutive send deadline misses (uplink throttle at cfg.uplink_throttle_after)
    throttled_since: float | None = None
    uplink_throttled: int = 0          # offers made while throttled
    last_poll_at: float | None = None  # the last serviced record poll (install-starvation clock)
    send_s_last: float = 0.0           # dispatch -> outcome of the last finished send
    job: "_EncodeJob | None" = None    # the ONE live encode job (its snapshot) for the current pending
    order_queued: bool = False         # one token per fragment in the offer worker's FIFO
    pending_fold: object | None = None  # Future for off-thread CPU fold accumulation into slot.e
    record_term: int = 0               # the highest term of a committed record installed (never lowered)
    # The chain anchor of the term fence: the newest FRESH head the trusted side has shown for this
    # fragment (version, digest), and the committed records already verified to link to it.
    anchor_version: int = -1
    anchor_digest: str = ""
    anchor_chain: dict = field(default_factory=dict)   # version -> digest, verified against the anchor
    # Record signatures in use (the home's signature covers the record's term and the transport verified
    # it): the highest signed term this learner VERIFIED on a record of this fragment. -1: none yet. It
    # only rises, and never from a head or anything else a relay merely says. ``anchor_term`` is the
    # signed term of the records ``anchor_chain`` was verified against.
    signed_term: int = -1
    anchor_term: int = -1
    # Record signatures in use: a term heard from a HEAD (unsigned) above the term held is a hint with a
    # deadline for the fence (``TrunkLearner._hear_head_term``). ``head_hint_term`` -1: none live.
    # ``head_hint_floor``: ``term`` as it was before a head raised it. ``head_hint_misses``: hints in a
    # row that ran out with no verified record at their term; ``head_hint_quiet_until``: no new hint
    # fences the fragment before this time.
    term_from_head: bool = False       # ``term`` holds what a head said (above ``head_hint_floor``)
    head_hint_term: int = -1
    head_hint_floor: int = 0
    head_hint_until: float = 0.0
    head_hint_misses: int = 0
    head_hint_quiet_until: float = 0.0
    fetch_bytes: int = 0               # bytes pulled for this fragment since its last staged install
    fetch_breaches: int = 0            # consecutive fetch-budget breaches (cool-down doubles)
    fetch_blocked_until: float = 0.0   # no record poll and no hydrate before this time (fetch budget)
    rebuild_due: bool = False          # a stale offer was withdrawn: capture again at the next step
    superseded: dict = field(default_factory=dict)   # offer_id -> version of offers withdrawn for a rebuild

    @property
    def fragment_id(self) -> int:
        return self.layout.fragment_id

    @property
    def debt_age(self) -> int:
        """Fragment-level view (the most-serviced class): forcing decisions
        are per class (``debt_age_by_class``)."""
        ages = [self.debt_age_by_class.get(c, 0) for c in CLASSES if self.layout.keys_of_class(c)]
        return min(ages) if ages else 0

    @property
    def leak_streak(self) -> int:
        return max([self.leak_streak_by_class.get(c, 0) for c in CLASSES] or [0])


@dataclass
class _EncodeJob:
    fragment_id: int
    pending: _Pending
    snapshot: dict            # key -> parameter slice snapshot (slice-shaped)
    step: int
    c_tokens: int
    c_steps: int
    schedule_step: int = 0    # the step the density schedule is keyed to (local or fleet clock)
    density_policy: DensityPolicy | None = None
    nominal_tokens_per_step: int = 0


# ---------------------------------------------------------------------------
# Learner
# ---------------------------------------------------------------------------


def _block_packet_to_wire(packet: _BlockPacket) -> wire.Packet:
    values = packet.values.detach().cpu().numpy()
    scales = packet.scales.detach().cpu().numpy() if packet.values.dtype == torch.int8 else None
    indices = None if packet.indices is None else packet.indices.detach().cpu().numpy()
    k = packet.values.shape[1] if packet.values.ndim == 2 else packet.block_size
    return wire.Packet(sparse=not packet.dense, k=int(k), values=values, scales=scales, indices=indices)


def head_is_unknown(version: int, digest: str) -> bool:
    """S3 contract: ``head()`` answers ``(0, "")`` (known=False) for a fragment
    with no publication yet; that is "nothing published", never a fork."""
    return int(version) == 0 and not str(digest)


# Sealed ``legacy_trunk_home.quorum_hold_s`` only (``TrunkLearner.set_owner_offer_resend``): an OWNER's offer
# that no relay acknowledged is sent again while its fragment stays at the offer's version. The bounds of one
# kept offer: no re-send later than the sealed hold after the first unacknowledged verdict, at most
# ``OWNER_OFFER_RESEND_MAX`` re-sends, at least ``OWNER_OFFER_RESEND_PAUSE_S`` between the end of one and the
# start of the next, one re-send on the wire at a time for the whole box (one worker), and never more kept
# offers than fragments (one per fragment, the fragment's pending).
OWNER_OFFER_RESEND_PAUSE_S = 5.0
OWNER_OFFER_RESEND_MAX = 32
OWNER_OFFER_RESEND_PERMIT_WAIT_S = 1.0     # the send lane had no free permit: look again after this long


def _is_refusal(exc: BaseException) -> bool:
    return isinstance(exc, SendRefused) or bool(getattr(exc, "refused", False))


def _is_sealed_refusal(exc: BaseException) -> bool:
    return str(getattr(exc, "reason", "")) == SEALED


def _is_final_record(record) -> bool:
    """FINAL contract (cross-track, Review finding 4): the syncer publishes ONE
    record per fragment with kind NOOP, reason "final" and
    ``VersionRecord.final == True``; the relay seals the fragment in the same
    commit and refuses further envelopes with ``sealed``."""
    if bool(getattr(record, "final", False)):
        return True
    return str(getattr(record, "kind", "")) == KIND_NOOP and str(getattr(record, "reason", "")) == REASON_FINAL


@torch.no_grad()
def reset_optimizer_slices(optimizer, params: Mapping[str, torch.Tensor], views: Sequence[TensorFragmentView]) -> int:
    """Reset whole parameters and non-Adam sliced state safely.

    Adam has one bias-correction clock per parameter, so partial slices retain
    both moments and their clock. Zeroing only moments gives a spurious sixfold
    transient. Hydrated slices still receive the fragment displacement rewarm.
    Frozen tensors and buffers must never create optimizer facade entries.
    """
    touched = 0
    state = getattr(optimizer, "state", None)
    if state is None:
        return 0
    groups = getattr(optimizer, "param_groups", None)
    optimized = None if groups is None else {id(p) for g in groups for p in g["params"]}
    reset_master = getattr(optimizer, "reset_master_parameter_state", None)
    for view in views:
        param = params.get(view.name)
        if param is None or (optimized is not None and id(param) not in optimized):
            continue
        whole = view.start is None or view.end is None or (view.start == 0 and view.end == param.shape[-1])
        if reset_master is not None:
            # fp32 master lanes (mesh/optim/adam_fp32_master.py): a chunked big
            # master has no single state entry; the optimizer resets its
            # chunk states itself (whole views only, the Adam rule below).
            handled = reset_master(param, whole=whole)
            if handled is not None:
                touched += int(handled)
                continue
        entry = state.get(param)
        if not entry:
            continue
        adam_state = ('exp_avg' in entry and 'exp_avg_sq' in entry) or ('state1' in entry and 'state2' in entry)
        if not whole and adam_state:
            continue
        for key, value in entry.items():
            if str(key).startswith('qmap'):
                continue  # quantizer lookup tables are immutable codec state
            if torch.is_tensor(value) and tuple(value.shape) == tuple(param.shape):
                if value.dtype == torch.uint8 and key in ('state1', 'state2'):
                    codebook = entry.get('qmap' + key[-1])
                    if codebook is None:
                        raise TrunkLearnerError(f'cannot reset quantized optimizer {key} without its codebook')
                    zero_code = int(codebook.abs().argmin().item())
                    if float(codebook[zero_code]) != 0.0:
                        raise TrunkLearnerError('optimizer codebook has no exact zero')
                    view.select(value).fill_(zero_code)
                else:
                    view.select(value).zero_()
                touched += 1
            elif whole and torch.is_tensor(value):
                value.zero_()  # scalar step, Muon scales and row preconditioners
                touched += 1
            elif whole and key == 'step':
                entry[key] = 0
    return touched


def decode_frame(blob: bytes, layout: FragmentLayout, keys: Sequence[str], *, unit_scale: float | None,
                 device=None) -> dict[str, torch.Tensor]:
    """The syncer's view of one CSRC frame: per key, the dequantized packet
    (``csrda_wire.dequantize_packet``) at the slice shape, multiplied by the
    envelope's ``g_norm`` in fp32 for unit-domain (rda fresh) frames. This
    is what the learner DEBITS, so the debit is by construction the value
    the syncer merges."""
    out: dict[str, torch.Tensor] = {}
    if not blob:
        for key in keys:
            i = layout.key_order.index(key)
            out[key] = torch.zeros(layout.shapes[i], dtype=torch.float32, device=device)
        return out
    contrib = wire.decode_contribution(blob)
    if len(contrib.keys) != len(keys):
        raise TrunkLearnerError(f"frame carries {len(contrib.keys)} keys, expected {len(keys)}")
    for key, ck in zip(keys, contrib.keys):
        i = layout.key_order.index(key)
        if int(ck.numel) != int(layout.numels[i]):
            raise TrunkLearnerError(f"frame key {key!r}: numel {ck.numel} != {layout.numels[i]}")
        recon, _mask = wire.dequantize_packet(ck.fresh, numel=ck.numel, n_blocks=ck.n_blocks,
                                             block_size=contrib.block_size)
        recon = np.ascontiguousarray(recon, dtype=np.float32)
        if unit_scale is not None:
            recon = recon * np.float32(unit_scale)
        out[key] = torch.from_numpy(recon).reshape(layout.shapes[i]).to(device)
    return out


def _sparse_of(flat: torch.Tensor, offset: int) -> tuple[torch.Tensor, torch.Tensor]:
    """(flat fragment index, value) pairs of the nonzero entries of a slice."""
    v = flat.detach().reshape(-1)
    nz = torch.nonzero(v, as_tuple=False).reshape(-1)
    return nz.add(int(offset)), v[nz].to(torch.float32)


_FOLD_PARALLEL_MIN_NUMEL = 1_000_000
_FOLD_MAX_WORKERS = 4
_FOLD_POOL_LOCK = threading.Lock()
_FOLD_POOL: ThreadPoolExecutor | None = None


def _get_fold_pool():
    global _FOLD_POOL
    pool = _FOLD_POOL
    if pool is None:
        with _FOLD_POOL_LOCK:
            pool = _FOLD_POOL
            if pool is None:
                from concurrent.futures import ThreadPoolExecutor
                import atexit

                pool = ThreadPoolExecutor(
                    max_workers=_FOLD_MAX_WORKERS,
                    thread_name_prefix="trunk-fold",
                )
                atexit.register(pool.shutdown, wait=False)
                _FOLD_POOL = pool
    return pool


class _intra_op_threads:
    """``torch.set_num_threads(n)`` for the block (n <= 0: no change).
    Elementwise CPU ops are thread-count independent bit for bit; callers
    keep reductions OUTSIDE the block (MESH_TRUNK_FOLD_THREADS)."""

    def __init__(self, n: int) -> None:
        self.n = int(n)
        self.prev = None

    def __enter__(self):
        if self.n > 0:
            self.prev = torch.get_num_threads()
            torch.set_num_threads(self.n)
        return self

    def __exit__(self, *exc):
        if self.prev is not None:
            torch.set_num_threads(self.prev)
        return False


class TrunkLearner:
    """Box-side trunk lane per the S2 contract (module docstring)."""

    def __init__(
        self,
        *,
        fragments: Sequence[Sequence[TensorFragmentView]],
        params: Mapping[str, torch.Tensor],
        node_id: int,
        incarnation: int,
        is_owner: bool,
        cfg: LearnerConfig,
        transport,
        device,
        sensitive_names: Sequence[str] = (),
        aliases: Sequence[Mapping[str, torch.Tensor]] = (),
        progress_source: Mapping[str, torch.Tensor] | None = None,
        run_epoch: int | None = None,
        term: int | None = None,
        initial_version: int = 0,
        install_fn: Callable[[torch.Tensor, bytes], torch.Tensor] | None = None,
        envelope_cls=None,
        lane_packet_cls=None,
        digest_fn: Callable[[torch.Tensor, FragmentLayout], str] | None = None,
        on_reset: Callable[[int, Sequence[TensorFragmentView]], None] | None = None,
        optimizer=None,
        on_incarnation: Callable[[int], None] | None = None,
        clock: Callable[[], float] = time.monotonic,
        wall_clock: Callable[[], float] = time.time,
        sleep: Callable[[float], None] = time.sleep,
        contribution_scale: Callable[[int], float] | None = None,
    ) -> None:
        self.cfg = cfg
        self.node_id = int(node_id)
        self.is_owner = bool(is_owner)
        self.transport = transport
        # Join contribution ramp (mesh/runtime/join_hydration.ContributionRamp,
        # 2026-09-07): step -> scale in [0, 1] applied to the OFFERED window at
        # the boundary snapshot (``_scaled_snapshot``); None = identity (every
        # production box that is not a joiner).
        self._contribution_scale = contribution_scale
        # Join quarantine (mesh/runtime/join_gating.py, 2026-09-07): while the
        # predicate is true NO boundary is captured (``_maybe_offer`` skips,
        # counted ``quarantine_skips``) and an install folds NOTHING
        # (``_fold_progress`` drops the delta, counted
        # ``quarantine_folds_dropped``): nothing learned under quarantine can
        # leave the box or be banked for later credit. None = identity.
        self._offer_hold: Callable[[], bool] | None = None
        self.device = torch.device(cfg.state_device if cfg.state_device else device)
        self.run_epoch = int(cfg.run_epoch if run_epoch is None else run_epoch)
        self.term = int(cfg.term if term is None else term)
        sensitive_names = tuple(sensitive_names) or cfg.sensitive_names
        self._incarnation = int(incarnation)
        self._inc_lock = threading.Lock()
        self._install = install_fn or _reference_install
        if self._install is None:
            raise TrunkLearnerError(
                "install_fn required: mesh.runtime.trunk_syncer.install is not available"
            )
        self._envelope_cls = envelope_cls or _WireEnvelope
        # update_guards hook: the grant citation ledger shared with the data client (None unless sealed).
        self.grant_citations = None
        self._lane_packet_cls = lane_packet_cls or _WireLanePacket
        if self._envelope_cls is None or self._lane_packet_cls is None:
            raise TrunkLearnerError(
                "envelope_cls/lane_packet_cls required: mesh.runtime.trunk_syncer.wire is not available"
            )
        self._digest_fn = digest_fn or (lambda flat, layout: layout.digest(flat))
        if on_reset is None and optimizer is not None:
            primary = params

            def on_reset(fragment_id, views, _opt=optimizer, _params=primary):
                reset_optimizer_slices(_opt, _params, views)

        if on_reset is None and cfg.require_adapter:
            raise TrunkLearnerError(
                "TrunkLearner needs the trainer's optimizer adapter: pass on_reset=(fragment_id, views) -> None "
                "or optimizer=<torch optimizer over params>; every fp32 master / alias buffer goes in aliases=(...). "
                "MESH_TRUNK_REQUIRE_ADAPTER=0 waives this for harness runs only."
            )
        self._on_reset = on_reset
        self._on_incarnation = on_incarnation
        self._clock = clock
        self._wall_clock = wall_clock
        self._sleep = sleep
        self._aliases: list[Mapping[str, torch.Tensor]] = [params, *aliases]
        # PROGRESS SOURCE (fp32 masters, mesh/optim/adam_fp32_master.py): the
        # tensor a capture snapshot and a fold-on-install READ for a name.
        # ``params`` stays the layout / publication / coverage map and the
        # install target (alias 0); an optimizer-owned fp32 master, where one
        # exists, is what the box's local progress is measured from, so the
        # window delta ``master - Pub`` carries sub-ulp progress into the
        # packet / EF in fp32 instead of the bf16-rounded shadow's zero. The
        # caller hands the SAME masters in ``aliases`` so every install
        # (update after the fold, hydrate without one) re-anchors them.
        self._progress: dict[str, torch.Tensor] = dict(params)
        self._progress_names: frozenset[str] = frozenset()
        if progress_source:
            named: list[str] = []
            for name, tensor in progress_source.items():
                if name not in params:
                    continue  # masters exist for more than the trunk tensors
                if tuple(tensor.shape) != tuple(params[name].shape):
                    raise TrunkLearnerError(
                        f"progress source {name!r} shape {tuple(tensor.shape)} != parameter {tuple(params[name].shape)}"
                    )
                if not any(name in alias and alias[name] is tensor for alias in aliases):
                    raise TrunkLearnerError(
                        f"progress source {name!r} must also be an install alias, else an install "
                        "would leave the master ahead of the canonical value"
                    )
                self._progress[name] = tensor
                named.append(name)
            self._progress_names = frozenset(named)
        n = len(fragments)
        if n < 1 or n > cfg.H:
            raise ValueError(f"need 1 <= n_fragments <= H, got {n} and H={cfg.H}")
        self._offsets = fragment_offsets(n, cfg.H, phase=cfg.phase)
        layouts = fragment_layouts(fragments, params, sensitive_names=sensitive_names)
        self._slots: list[_Slot] = []
        with torch.no_grad():
            for layout in layouts:
                if layout.keys_of_class("router_avg"):
                    if not layout.router:
                        raise ValueError("router_avg must occupy a dedicated fragment")
                    if cfg.H != 24 or any(params[v.name].dtype != torch.float32 for v in layout.views):
                        raise ValueError("router_avg requires H=24 and fp32 local gates and biases")
                sliced = {v.key: v.select(params[v.name]) for v in layout.views}
                pub = layout.flatten(sliced, dtype=router_avg.wire_dtype_of(layout), device=self.device)
                self._slots.append(
                    _Slot(
                        layout=layout,
                        pub=pub,
                        version=int(initial_version),
                        digest=self._digest_fn(pub, layout),
                        e=torch.zeros(layout.numel, dtype=torch.float32, device=self.device),
                        term=self.term,
                        density_policy=(DensityPolicy(0, 0, cfg.density_at(0), cfg.densities_at(0)[CLASS_AVG])
                                        if cfg.density_policy and initial_version == 0 else None),
                    )
                )
        self._step = 0
        self._nominal_tokens_per_step = 0
        self._last_step_at: float | None = None
        self._step_s_ema: float | None = None
        self._pacing_report: tuple[float, ...] = ()
        self._pacing_cohort: float | None = None
        self._pacing_cohort_at = 0.0
        self._pacing_target_at: float | None = None
        self._pacing_offset = 0.0
        self._pacing_joining = False
        self._step_s_p50: float = 0.0
        self._step_s_p50_seen: tuple[int, int] | None = None   # (fragment, version) it came from
        # Encode work: ONE live job per fragment (``_Slot.job``, replaced by a
        # newer boundary, cleared when its pending settles) and a FIFO of
        # fragment ids for the offer worker's order.
        self._job_order: "collections.deque[int]" = collections.deque()
        self._work_lock = threading.Lock()
        self._mlock = threading.Lock()
        self._m: dict[str, float] = {
            "offers_sent": 0, "send_failures": 0, "pending_skips": 0, "install_wait_skips": 0,
            "hydrate_skips": 0, "rewarm_skips": 0, "empty_window_skips": 0, "nonfinite_windows": 0,
            "records_applied": 0, "records_ignored": 0, "accepted": 0, "rejected": 0, "late": 0,
            "dead_incarnation_rows": 0, "digest_mismatches": 0, "installs": 0,
            "install_latency_s_last": 0.0, "install_latency_s_max": 0.0, "hydrates_started": 0,
            "hydrates_completed": 0, "hydrate_failures": 0, "pending_dropped_by_hydrate": 0,
            "leak_events": 0, "full_density_debt_offers": 0, "rewarms_completed": 0,
            "bytes_sent": 0, "bytes_received": 0, "transport_errors": 0,
            "recredit_norm_last_rda": 0.0, "recredit_norm_last_avg": 0.0,
            "recredit_norm_total_rda": 0.0, "recredit_norm_total_avg": 0.0,
            "final_settles": 0, "banked_windows": 0, "send_refused": 0, "send_uncertain": 0,
            "encode_failures": 0, "records_stale": 0, "missing_class_stats": 0, "records_ignored_term": 0,
            "sealed_skips": 0, "sealed_refusals": 0, "final_installed": 0, "final_installed_at_version": 0,
            "final_pending_late": 0, "final_windows_banked": 0,
            "roundtrip_mismatches": 0, "zero_updates": 0, "protocol_violations": 0,
            "unknown_heads": 0, "hydrate_skipped_unknown_head": 0, "hydrate_retries_deferred": 0,
            "hydrate_head_moved": 0, "stale_heads": 0, "stale_mirror_rollbacks_refused": 0,
            "stale_lineage_refused": 0, "refused_recaptures": 0, "send_deadline_exceeded": 0,
            "terms_adopted": 0,
            "uplink_throttled": 0, "uplink_throttle_entries": 0, "uplink_throttle_recoveries": 0,
            "send_queue_full": 0, "send_cancelled_stale": 0, "deferred_commits": 0, "forced_debt_suppressed": 0,
            "send_s_last": 0.0, "send_s_max": 0.0, "send_mbps_last": 0.0, "install_poll_stall_events": 0,
            "send_abandoned": 0, "send_refused_late": 0, "send_cancelled_incarnation": 0, "hydrate_deferred_offers": 0,
            "stale_jobs_dropped": 0, "dropped_windows_banked": 0, "send_cancelled_hydrate": 0,
            "send_cancel_requests": 0, "orphan_sends_after_bump": 0, "accepted_after_bump": 0,
            "rows_from_older_incarnation": 0, "send_cancel_dropped": 0, "decays_applied": 0,
            "uncertain_copies_taken": 0, "migration_fenced_dispositions": 0,
            "fold_errors": 0, "fold_gather_fallbacks": 0,
        }
        if cfg.fetch_budget_pct > 0:
            self._m.update({"fetch_budget_exceeded": 0, "fetch_budget_skips": 0})
        self._outage_enabled = bool(cfg.stall_alarm_s > 0 or cfg.unmerged_alarm_s > 0
                                    or cfg.rebuild_stale_offers_s > 0 or cfg.generation_from_records
                                    or cfg.operator_pause_pubkey is not None)
        # Sealed operator_pause: fragment -> (pause seq, version of the pause record) while the newest
        # record this learner has seen of the fragment is a verified pause; fragment -> newest version seen.
        self._operator_pause_authority = None
        self._operator_paused: dict[int, tuple[int, int]] = {}
        self._operator_pause_seen_version: dict[int, int] = {}
        if cfg.operator_pause_pubkey is not None:
            from mesh.runtime.trunk_syncer import operator_pause as _operator_pause
            self._operator_pause_authority = _operator_pause.OperatorPauseAuthority(
                run_id=str(cfg.operator_pause_run_id), pubkey=bytes(cfg.operator_pause_pubkey))
            self._m.update({"operator_pause_records": 0, "operator_pause_unverified": 0})
        # Sealed generation_from_records: fragment -> rows of this learner the records refused in a row
        # (no accepted row between), and the reason of the last one. Not in a checkpoint: a new process
        # starts counting again.
        self._refused_streak: dict[int, int] = {}
        self._refused_reason: dict[int, str] = {}
        self._ops = _learner_ops.OfferOps(node=self.node_id, clock=lambda: self._clock(), unmerged_alarm_s=cfg.unmerged_alarm_s)  # operations lane: counted and said, changes nothing
        if cfg.generation_from_records:
            self._m.update({"generations_adopted": 0, "offers_refused_in_records": 0})
        self._health: dict = (
            {"state": "ok", "pause": False, "checkpoint_mode": "checkpoint-free"}
            if cfg.checkpoint_free
            else {"state": "ok", "pause": False}
        )
        self._health_since: float | None = None      # when the current non-ok state began
        self._health_alarm_at: float | None = None   # when its alarm line was last printed
        self._health_epoch: float | None = None      # the first training step (nothing is late before it)
        self._term_seen: dict[int, tuple[int, float]] = {}   # fragment -> (term, when it was first seen)
        self._last_accept_at: float | None = None
        self._first_offer_at: float | None = None
        self._last_record_step = 0
        if self._outage_enabled:
            self._m.update({"outage_alarms": 0, "stale_offers_rebuilt": 0, "superseded_offers_merged": 0})
        if cfg.replay_earlier_terms:
            self._m["records_replayed_earlier_term"] = 0
        self._last_poll = -math.inf
        self._poll_executor = None
        self._poll_futures = {}
        self._fold_async_pool = None
        self._fold_async_lock = threading.Lock()
        # Bounded to 1 in-flight fragment when opted in: real fine3_p20 fp32
        # fragments are 212.31 MiB each; sem=2 measured 574.44 MiB (0.561 GiB)
        # peak extra RSS on Mac CPU (exceeding 0.5 GiB), while sem=1 bounds it
        # to 409.88 MiB (0.400 GiB). Default OFF (0) because 7aa527197 already
        # achieves 0.746s synchronous 23-fragment fold on Spark CUDA.
        self._fold_async_sem = threading.Semaphore(1)
        self._fold_error_lock = threading.Lock()
        self._fold_error: FoldError | None = None
        self._fold_gather_fallback_logged = False
        self._async_fold_enabled = os.environ.get("MESH_TRUNK_ASYNC_FOLD", "0").strip().lower() in ("1", "true", "yes", "on")
        self._poll_cursor = 0
        self._last_download_at: float | None = None
        self._download_lock = threading.Lock()
        self._download_ready = 0.0
        self._hydrate_run_lock = threading.Lock()
        self._last_download_bytes = 0
        self._mismatch_logged: set[int] = set()
        self._sync_head: dict[int, int] = {}        # sealed sync_compact: newest version seen in a record, per fragment
        self._sync_at: dict[int, float] = {}        # ... and when the fragment was last brought to a version
        # The swap is one critical section for the whole set: a lock separate
        # from the side-thread work lock so a long encode never stalls the
        # trainer (per-fragment locks guard the state itself).
        self._swap_lock = threading.Lock()
        # Persistent staging vectors of the batched install / fold transfers
        # (MESH_TRUNK_INSTALL_FOREACH); keyed by (device, dtype).
        self._stages: dict[tuple, torch.Tensor] = {}
        self._last_swap_verified_digests: dict[int, tuple[int, str]] = {}
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._hydrate_thread: threading.Thread | None = None
        self._hydrate_lock = threading.Lock()
        self._rng = __import__("random").Random(self.node_id * 7919 + 17)
        # Bounded send lane: a helper holds one of ``_send_slots`` while it
        # uploads; ``_sends_queued`` counts helpers waiting for a slot. The
        # lane is a resource of the learner, not of a worker generation:
        # ``start`` / ``stop`` never track the helpers.
        self._send_lock = threading.Lock()
        self._send_slots = threading.Semaphore(cfg.max_inflight_sends)
        self._sends_queued = 0
        self._sends_inflight = 0
        self._sends_abandoned_live = 0   # RPC threads still running after their permit was abandoned
        self._rpc_inflight: dict[str, dict] = {}   # offer_id -> {pend, cancel_requested}, while inside transport.send
        # Sealed quorum_hold_s only (set_owner_offer_resend; 0.0 = nothing is ever kept): owner offers no relay
        # acknowledged, fragment id -> entry, under ``_send_lock``; served by ONE ``trunk-learner-resend`` worker.
        self._offer_resend_hold_s = 0.0
        self._unacked: dict[int, dict] = {}
        self._resend_thread: threading.Thread | None = None
        # ONE cancel worker: requests are queued (bounded by the in-flight
        # RPCs, one per RPC) and served in order; a blocking cancel_send
        # pins only this worker, never a permit, the lane or the hydrate.
        self._cancel_queue: "collections.deque[str]" = collections.deque()
        self._cancel_wakeup = threading.Event()
        self._cancel_thread: threading.Thread | None = None
        # The fence (pending identity, incarnation, hydrate flag, seal) and a
        # hydrate's incarnation bump are serialized by this lock: outermost,
        # ahead of slot.lock and _inc_lock.
        self._fence_lock = threading.Lock()
        self._poll_thread: threading.Thread | None = None
        self._created_at = self._clock()
        self._poll_stalled = False
        # GDN2 ownership migration stamp (mesh/runtime/gdn2_migration.py):
        # fragment -> lane epoch (fragment_generation) at the migration. A
        # pending created BELOW it is pre-migration phantom work: every
        # disposition path settles it without re-credit and never un-debits
        # it (``_pre_migration``). {} (never migrated) == production behavior.
        self._migration_epoch: dict[int, int] = {}

    def _pre_migration(self, slot: _Slot, pend: _Pending, *, record=None) -> bool:
        """A pending whose lane epoch predates the slot's migration epoch."""
        floor = self._migration_epoch.get(slot.fragment_id, 0)
        fenced = bool(floor) and int(pend.fragment_generation) < int(floor)
        if fenced and self._carrying(slot) and floor > slot.p1_generation:
            self._note_migration_disposition(slot, pend, record=record)
            if floor > slot.p1_generation:
                self._drop_carried(slot)
                slot.c_steps = slot.c_tokens = 0
                slot.p1_generation = floor
        return fenced

    # ------------------------------------------------------------------ props

    @property
    def incarnation(self) -> int:
        with self._inc_lock:
            return self._incarnation

    @property
    def fragment_ids(self) -> tuple[int, ...]:
        return tuple(s.fragment_id for s in self._slots)

    @property
    def offsets(self) -> tuple[int, ...]:
        return self._offsets

    def set_term(self, term: int, fragment_ids: Sequence[int] | None = None) -> None:
        """Set the home term of the listed fragments (all when None). Terms are
        per fragment: every home leases independently."""
        ids = self.fragment_ids if fragment_ids is None else [int(p) for p in fragment_ids]
        for p in ids:
            slot = self._slots[p]
            with slot.lock:
                slot.term = int(term)
                slot.term_from_head, slot.head_hint_term = False, -1
        if fragment_ids is None:
            self.term = int(term)

    def term_of(self, fragment_id: int) -> int:
        return self._slots[int(fragment_id)].term

    def version(self, fragment_id: int) -> int:
        return self._slots[int(fragment_id)].version

    def committed_density_policies(self) -> dict:
        """Home-committed policy currently known for each fragment."""
        out = {}
        for slot in self._slots:
            with slot.lock:
                if slot.density_policy is not None:
                    out[slot.fragment_id] = slot.density_policy.to_dict()
        return out

    def digest(self, fragment_id: int) -> str:
        return self._slots[int(fragment_id)].digest

    def pub(self, fragment_id: int) -> torch.Tensor:
        return self._slots[int(fragment_id)].pub

    def residual(self, fragment_id: int) -> torch.Tensor:
        slot = self._slots[int(fragment_id)]
        with slot.lock:
            self._await_pending_fold(slot)
            return slot.e

    def layout(self, fragment_id: int) -> FragmentLayout:
        return self._slots[int(fragment_id)].layout

    def pending_offer(self, fragment_id: int) -> tuple[str, int, int] | None:
        pend = self._slots[int(fragment_id)].pending
        return None if pend is None else (pend.offer_id, pend.incarnation, pend.version)

    def counters(self, fragment_id: int) -> tuple[int, int]:
        slot = self._slots[int(fragment_id)]
        return slot.c_tokens, slot.c_steps

    def step_s_ema(self) -> float:
        """This box's EMA of wall time per training step (Envelope.step_s); 0 until measured."""
        return float(self._step_s_ema or 0.0)

    def pacing_progress(self, step: int) -> tuple[float, float | None]:
        local = float(step) + self._pacing_offset
        age = max(0.0, self._clock() - self._pacing_cohort_at)
        if self._pacing_cohort is None or age > 1800 or self._step_s_p50 <= 0:
            return local, None
        return local, self._pacing_cohort + age / self._step_s_p50

    def observe_pacing(self, report: Mapping, step: int, *, eligible: bool = True, joining: bool = False) -> None:
        """Trainer-only complete-iteration report; joining must reflect hydrate state."""
        from .pacing import validate_pacing_wire
        if joining:
            self._pacing_joining = True
        local, cohort = self.pacing_progress(step)
        if self._pacing_joining:
            if joining or cohort is None:
                eligible = False
            else:
                self._pacing_offset = cohort - float(step)
                local = cohort
                self._pacing_joining = False
        micro = float(report.get("micro_s_ema", 0.0))
        if micro <= 0:
            return
        self._pacing_report = validate_pacing_wire((
            float(report.get("fixed_s", 0.0)), micro,
            int(report.get("reference_accum", 1)), int(report.get("samples", 0)),
            float(bool(eligible and not joining)), max(0.0, local), int(step),
        ))

    def step_s_p50(self) -> float:
        """The fleet p50 step time from the newest committed record seen
        (``record.stats["step_s_p50"]``); 0.0 until one arrives. THIS is the
        AccumAligner's target (``AccumAligner(target_step_s_ema=learner.step_s_p50, ...)``);
        local step time is never the target."""
        if self._pacing_target_at is not None and self._clock() - self._pacing_target_at > 1800:
            return 0.0
        return float(self._step_s_p50)

    def rewarm_scale(self, step: int) -> float:
        """LR multiplier for the trainer: ramps 0 -> 1 over the newest re-warm."""
        scale = 1.0
        for slot in self._slots:
            until = slot.rewarm_until
            if until is None or self.cfg.rewarm_steps <= 0:
                continue
            start = until - self.cfg.rewarm_steps
            scale = min(scale, max(0.0, min(1.0, (int(step) - start + 1) / float(self.cfg.rewarm_steps))))
        return scale

    def fragment_rewarm_scales(self, step: int) -> dict[int, float]:
        """Only recovering fragments receive an optimizer-displacement ramp."""
        result = {}
        for slot in self._slots:
            until = slot.rewarm_until
            if until is not None and self.cfg.rewarm_steps > 0:
                scale = max(0., min(1., (int(step) - until + self.cfg.rewarm_steps + 1) / self.cfg.rewarm_steps))
                if scale < 1.:
                    result[slot.fragment_id] = scale
        return result

    def _bump(self, key: str, amount: float = 1) -> None:
        with self._mlock:
            self._m[key] = self._m.get(key, 0) + amount

    def _count_container(self, blob: bytes) -> None:
        """A published blob that came through zstd (sealed publication_zstd_level) and was installed:
        counted with its bytes as they came. Without the key no blob is one and nothing is counted."""
        if bytes(blob[:4]) == b"MTZB":
            self._bump("z_blobs_installed")
            self._bump("z_blob_bytes", len(blob))

    # ---------------------------------------------------------- side thread

    def start(self) -> None:
        """Start the side workers: the OFFER worker (encode + send lane), the
        POLL worker (records + install staging: never behind an upload) and
        the HYDRATE worker (a hydrate never blocks offers, polls or
        installs). Refuses while a previous worker is alive (a timed-out stop
        keeps its reference); the workers of one start share a stop event.
        Send helpers are per envelope and are not tracked here."""
        # Run synchronously so an incompatible relay/home cannot disappear
        # into a background-worker exception counter at genesis.
        self._verify_protocol()
        if any(not f.done() for f in self._poll_futures.values()):
            raise TrunkLearnerError("trunk fragment polls are still running")
        for thread in (self._thread, self._poll_thread, self._hydrate_thread):
            if thread is not None and thread.is_alive():
                raise TrunkLearnerError("trunk-learner side thread is still running")
        stop = threading.Event()
        self._stop = stop
        self._thread = _mesh_threads.Thread(target=self._run_offers, args=(stop,), name="trunk-learner", daemon=True)
        self._poll_thread = _mesh_threads.Thread(
            target=self._run_polls, args=(stop,), name="trunk-learner-poll", daemon=True
        )
        self._hydrate_thread = _mesh_threads.Thread(
            target=self._run_hydrates, args=(stop,), name="trunk-learner-hydrate", daemon=True
        )
        self._thread.start()
        self._poll_thread.start()
        self._hydrate_thread.start()

    def stop(self, timeout_s: float = 30.0) -> bool:
        """Signal the workers and join. Returns False (keeping the thread
        references, so ``start`` keeps refusing) when one did not exit in time."""
        self._stop.set()
        ok = True
        for name in ("_thread", "_poll_thread", "_hydrate_thread"):
            thread = getattr(self, name)
            if thread is None:
                continue
            thread.join(timeout_s)
            if thread.is_alive():
                ok = False
            else:
                setattr(self, name, None)
        if self._poll_executor is not None and (self._poll_thread is None):
            self._poll_executor.shutdown(wait=False, cancel_futures=True)
            self._poll_executor = None
        for slot in self._slots:
            with slot.lock:
                fut = getattr(slot, "pending_fold", None)
                if fut is not None:
                    try:
                        fut.result()
                        slot.pending_fold = None
                    except Exception as exc:
                        self._record_fold_error(slot, exc)
        with self._fold_async_lock:
            fold_pool = self._fold_async_pool
            self._fold_async_pool = None
        if fold_pool is not None:
            fold_pool.shutdown(wait=True)
        return ok and all(f.done() for f in self._poll_futures.values())

    def _run_loop(self, stop: threading.Event, fn: Callable[[], bool]) -> None:
        while not stop.is_set():
            try:
                busy = fn()
            except Exception as exc:  # noqa: BLE001 - transport hiccups are retryable
                if getattr(exc, 'fatal_protocol', False):
                    self._fatal_protocol_error = exc
                    stop.set()
                    return
                self._bump("worker_exceptions")
                busy = False
            if not busy:
                stop.wait(max(0.005, min(self.cfg.poll_interval_s, 0.25)))

    def _run_offers(self, stop: threading.Event) -> None:
        self._run_loop(stop, self.process_offers_once)

    def _run_polls(self, stop: threading.Event) -> None:
        self._run_loop(stop, self.process_polls_once)

    def _run_hydrates(self, stop: threading.Event) -> None:
        self._run_loop(stop, self.process_hydrates_once)

    def process_hydrates_once(self) -> bool:
        """The hydrate worker's iteration (also run by ``process_once`` when no
        hydrate thread is alive): bounded concurrent fragments share one
        download budget across the box."""
        if not self.cfg.auto_hydrate:
            return False
        with self._hydrate_lock:
            ids = self.hydrate_needed()
            if not ids:
                return False
            self.run_hydrate(ids[:max(1, self.cfg.hydrate_workers)])
            return True

    def process_once(self) -> bool:
        """The synchronous driver (tests, MESH_TRUNK_LEARNER_THREAD=0): one
        poll-worker iteration FIRST (a record already at the relay settles a
        captured window -- banked, job discarded -- before its send would be
        waited on, which is what the split workers do), then one
        offer-worker iteration, then flagged hydrates when no hydrate worker
        is alive. ``_work_lock`` only guards the job order and the poll
        clock: it is never held across an encode, ``send``, ``poll_records``
        or a hydrate (per-fragment locks plus commit-time re-validation
        guard the state itself)."""
        busy = self.process_polls_once()
        busy |= self.process_offers_once()
        hydrate_thread = self._hydrate_thread
        if hydrate_thread is None or not hydrate_thread.is_alive():
            busy |= self.process_hydrates_once()
        return busy

    def process_offers_once(self) -> bool:
        """The offer worker's iteration: drain the encode jobs in boundary
        order. A fragment's live job is taken under its lock; a job whose
        pending was settled meanwhile (record, hydrate, re-capture) is gone
        already (``_settle_pending``) and its order entry is skipped."""
        busy = False
        while True:
            with self._work_lock:
                if not self._job_order:
                    break
                fid = self._job_order.popleft()
            slot = self._slots[fid]
            with slot.lock:
                slot.order_queued = False
                job = slot.job
                slot.job = None
                if job is not None and job.pending is not slot.pending:
                    job = None
                    self._bump("stale_jobs_dropped")
            if job is None:
                continue
            busy = True
            self._encode_and_send(job)
        return busy

    def _multi_fragment_poll_active(self) -> bool:
        if os.environ.get("MESH_TRUNK_MULTI_FRAGMENT_POLL", "").strip().lower() in ("0", "false", "no", "off"):
            return False
        return bool(getattr(self.cfg, "multi_fragment_poll", False)) and len(self._slots) > 1 and callable(getattr(self.transport, "batch_heads", None))

    def process_polls_once(self) -> bool:
        """The poll worker's iteration: when the poll cadence is due, poll
        every fragment's records and stage installs. Under ``multi_fragment_poll``
        issues ONE ``batch_heads`` RPC across all fragments and only pulls records
        for fragments whose head version actually advanced (limit 7.5)."""
        if self._multi_fragment_poll_active():
            return self._process_batch_poll()
        if self.cfg.poll_workers > 1:
            return self._process_concurrent_polls()
        now = self._clock()
        with self._work_lock:
            due = now - self._last_poll >= self.cfg.poll_interval_s
            if due:
                self._last_poll = now
        if not due:
            return False
        busy = False
        for slot in self._slots:
            busy |= self._poll_slot(slot)
        return busy

    def _process_batch_poll(self) -> bool:
        now = self._clock()
        with self._work_lock:
            due = now - self._last_poll >= self.cfg.poll_interval_s
            if due:
                self._last_poll = now
        if not due:
            return False
        candidates: list[_Slot] = []
        for slot in self._slots:
            with slot.lock:
                if slot.hydrating or slot.ready is not None or slot.needs_hydrate:
                    slot.last_poll_at = now
                    continue
                candidates.append(slot)
        if not candidates:
            return False
        try:
            heads = self.transport.batch_heads([s.fragment_id for s in candidates])
        except Exception as exc:  # noqa: BLE001
            if getattr(exc, 'fatal_protocol', False):
                self._fatal_protocol_error = exc
                self._stop.set()
                raise
            self._bump("transport_errors")
            return False
        busy = False
        to_fetch: list[_Slot] = []
        for slot in candidates:
            head = heads.get(slot.fragment_id)
            if head is None:
                continue
            head_v = int(head[0])
            head_sealed = bool(getattr(head, "sealed", False))
            head_stale = bool(getattr(head, "stale", False))
            with slot.lock:
                slot.last_poll_at = now
                if not head_stale:
                    self._fresh_head_heard(slot)
                    self._hear_head_term(slot, getattr(head, "term", slot.term), getattr(head, "endpoint", ""))
                    if self.cfg.history_across_terms:
                        slot.fresh_head_version = max(int(slot.fresh_head_version), head_v)
                    self._note_fresh_head(slot, head_v, head[1])
                if head_v - slot.version > int(self.cfg.keep_blobs) and not (head_sealed and head_v == slot.version):
                    if not slot.needs_hydrate and not slot.hydrating:
                        self._flag_hydrate(slot, "behind_retention")
                        busy = True
                elif head_v > slot.version or (head_sealed and not slot.final_installed):
                    to_fetch.append(slot)
        if not to_fetch:
            return busy
        if self.cfg.poll_workers > 1 and len(to_fetch) > 1:
            with self._work_lock:
                if self._poll_executor is None:
                    self._poll_executor = _mesh_threads.ThreadPoolExecutor(
                        max_workers=self.cfg.poll_workers, thread_name_prefix="trunk-fragment-poll"
                    )
                executor = self._poll_executor
            futs = [executor.submit(self._poll_slot, slot) for slot in to_fetch]
            for fut in futs:
                try:
                    busy |= bool(fut.result())
                except Exception as exc:  # noqa: BLE001
                    if getattr(exc, 'fatal_protocol', False):
                        self._fatal_protocol_error = exc
                        self._stop.set()
                        raise
                    self._bump("worker_exceptions")
        else:
            for slot in to_fetch:
                busy |= self._poll_slot(slot)
        return busy

    def _process_concurrent_polls(self) -> bool:
        """Bounded, fair polls; one stuck RPC never joins a whole-page barrier."""
        from concurrent.futures import ThreadPoolExecutor

        with self._work_lock:
            busy = False
            for fid, future in list(self._poll_futures.items()):
                if future.done():
                    try:
                        busy |= bool(future.result())
                    except Exception as exc:
                        if getattr(exc, 'fatal_protocol', False):
                            self._fatal_protocol_error = exc
                            self._stop.set()
                            raise
                        self._bump("worker_exceptions")
                    del self._poll_futures[fid]
            if self._stop.is_set():
                return busy
            now = self._clock()
            if self._poll_executor is None:
                self._poll_executor = _mesh_threads.ThreadPoolExecutor(
                    max_workers=self.cfg.poll_workers, thread_name_prefix="trunk-fragment-poll"
                )
            # Oldest-dispatched first. A full scan that skips busy partitions
            # must not wrap a cursor back to the same low-numbered fragment.
            order = getattr(self, '_poll_order', {})
            self._poll_order = order
            for slot in sorted(self._slots, key=lambda s: (order.get(s.fragment_id, -1), s.fragment_id)):
                if len(self._poll_futures) >= self.cfg.poll_workers:
                    break
                fid = slot.fragment_id
                if fid in self._poll_futures:
                    continue
                partition = getattr(self.transport, "poll_partition", None)
                if partition is not None and any(
                    partition(other) == partition(fid) for other in self._poll_futures
                ):
                    continue
                with slot.lock:
                    due = slot.last_poll_at is None or now - slot.last_poll_at >= self.cfg.poll_interval_s
                if due:
                    order[fid] = self._poll_cursor
                    self._poll_cursor += 1
                    self._poll_futures[fid] = self._poll_executor.submit(self._poll_slot, slot)
            return busy

    def _verify_protocol(self) -> None:
        if not os.environ.get('MESH_SUCCESSOR_PROFILE') or getattr(self, '_protocol_verified', False):
            return
        # Do not swallow connectivity or compatibility failures at start-up.
        # This also covers the synchronous (no background thread) trainer.
        verify = getattr(self.transport, 'verify_protocol', None)
        if verify is not None:
            if getattr(self.cfg, 'start_relay_majority', False):
                # Sealed outage.start_relay_majority: a strict majority of the endpoints must pass; the
                # others may fail only by not answering. An endpoint that answers with another protocol
                # still ends the start here.
                verify(self.fragment_ids, tolerate_silent_minority=True)
            else:
                verify(self.fragment_ids)
        # Sealed outage.start_relay_majority AND the protocol check left a silent minority of endpoints out:
        # a fragment whose home sits behind such an endpoint has no fresh head now. A strict minority of
        # the fragments may start without one (``_start_without_fresh_head``); every other case is as before.
        by_majority = bool(getattr(self.cfg, 'start_relay_majority', False)) and bool(
            getattr(self.transport, '_protocol_unverified', None))
        waiting: list[tuple[_Slot, str]] = []
        for slot in self._slots:
            try:
                head = self.transport.head(slot.fragment_id)
            except Exception as exc:  # noqa: BLE001 - judged below
                # no endpoint gave any answer for this fragment; an answer that is WRONG (another
                # protocol, a home not ready) is never taken for silence
                if (not by_majority or getattr(exc, 'fatal_protocol', False)
                        or type(exc).__name__ != 'TrunkTransportError'):
                    raise
                waiting.append((slot, f'{type(exc).__name__}: {exc}'[:160]))
                continue
            if bool(getattr(head, 'stale', False)):
                if not by_majority:
                    raise TrunkLearnerError(f'fragment {slot.fragment_id}: no fresh home handshake')
                waiting.append((slot, 'stale head'))
                continue
            with slot.lock:
                self._hear_head_term(slot, getattr(head, 'term', slot.term), getattr(head, "endpoint", ""))
                if self.cfg.history_across_terms:
                    slot.fresh_head_version = max(int(slot.fresh_head_version), int(head[0]))
                self._note_fresh_head(slot, int(head[0]), head[1])
        if waiting:
            self._start_without_fresh_head(waiting)
        self._protocol_verified = True

    def _start_without_fresh_head(self, waiting) -> None:
        """Sealed outage.start_relay_majority. ``waiting``: the fragments no endpoint has a fresh head of
        at start (their home's relay does not answer). When they are a strict MINORITY of this learner's
        fragments the start goes on: for each of them nothing is heard (no term, no anchor), no offer is
        made (``_maybe_offer`` holds it) and records are polled as for any fragment; the first FRESH
        head a poll brings (judged for the profile by the transport like every fresh answer) puts the
        fragment in the ordinary state. Half or more of the fragments without a fresh head end the start."""
        total = len(self._slots)
        names = ", ".join(str(slot.fragment_id) for slot, _why in waiting)
        if len(waiting) * 2 >= total:
            raise TrunkLearnerError(
                f'fragments {names}: no fresh home handshake ({len(waiting)} of {total}: not a minority)')
        for slot, _why in waiting:
            with slot.lock:
                slot.awaiting_start_head = True
        self._bump("start_fragments_without_fresh_head", float(len(waiting)))
        _log_event("trunk_START_WITHOUT_FRESH_HEAD", {
            "fragments": [int(slot.fragment_id) for slot, _why in waiting], "of": int(total),
            "why": sorted({why for _slot, why in waiting})[:4], "node": self.node_id})

    def _fresh_head_heard(self, slot: _Slot) -> None:
        """Under ``slot.lock``, where a fresh head has just been heard: a fragment that started without
        one (``_start_without_fresh_head``) is in the ordinary state from here on."""
        if getattr(slot, 'awaiting_start_head', False):
            slot.awaiting_start_head = False
            self._bump("start_fragments_fresh_head_arrived")
            _log_event("trunk_START_FRAGMENT_FRESH_HEAD", {"fragment": int(slot.fragment_id), "node": self.node_id})

    def on_step_completed(self, step: int, tokens_this_step: int, step_s: float | None = None) -> None:
        """Trainer thread, after the optimizer step. Folds the step's wall
        time into the ``step_s`` EMA (measured between calls unless the
        trainer passes ``step_s``), counts the step for every fragment (the
        first step AFTER ``rewarm_until`` resets the counters and is the first
        step of the new window), and at each due fragment's boundary
        snapshots its parameter slices into an encode job. Skip rule: an
        in-flight offer, an unswapped install or an active re-warm skips the
        boundary (plus hydrating / empty-window guards)."""
        fatal = getattr(self, '_fatal_protocol_error', None)
        if fatal is not None:
            raise fatal
        self.check_fold_health(join_pending=True)
        self._verify_protocol()
        step = int(step)
        self._step = step
        self._ops.tick()
        tokens = int(tokens_this_step)
        self._nominal_tokens_per_step = tokens
        now = self._clock()
        sample = float(step_s) if step_s is not None else (
            now - self._last_step_at if self._last_step_at is not None else None
        )
        self._last_step_at = now
        if sample is not None and math.isfinite(sample) and sample > 0.0:
            b = self.cfg.step_s_ema_beta
            self._step_s_ema = sample if self._step_s_ema is None else (1.0 - b) * self._step_s_ema + b * sample
        for slot in self._slots:
            with slot.lock:
                if self._carrying(slot):
                    generation = self._migration_epoch.get(slot.fragment_id, 0)
                    if generation > slot.p1_generation:
                        self._note_migration_disposition(slot, slot.pending)
                        if generation > slot.p1_generation:
                            self._drop_carried(slot)
                            slot.c_steps = slot.c_tokens = 0
                            slot.p1_generation = generation
                if slot.rewarm_until is not None and step > slot.rewarm_until:
                    slot.rewarm_until = None
                    if self._carrying(slot):
                        self._ledger_tokens(slot, max(0, slot.c_tokens - slot.captured_tokens))
                        slot.captured_steps = slot.captured_tokens = 0
                    slot.c_steps = 0
                    slot.c_tokens = 0
                    self._bump("rewarms_completed")
                slot.c_steps += 1
                slot.c_tokens += tokens
        if self._outage_enabled:
            try:
                self._outage_tick(step, now)
            except Exception as exc:  # noqa: BLE001 - watching the trunk must never end the training
                self._bump("outage_tick_errors")
                if not getattr(self, "_outage_error_logged", False):
                    self._outage_error_logged = True
                    _log_event("trunk_OUTAGE_WATCH_ERROR", {"error": f"{type(exc).__name__}: {exc}"[:300],
                                                             "step": int(step), "node": self.node_id})
        if step < 1:
            return
        H = self.cfg.H
        due = step % H
        for slot, offset in zip(self._slots, self._offsets):
            if slot.layout.router:
                # Capture-anchored: H steps after the last capture, re-tried on
                # every step while a staged install blocks it (a boundary that
                # lands on the install step is taken one step later, at the new
                # base) -- never phase-locked into losing the round.
                if step - int(slot.router_last_capture_step) < H:
                    continue
                if slot.ready is not None:
                    self._bump("router_pending_awaits_record")
                    continue
                self._maybe_offer(slot, step)
                continue
            if self.cfg.anchor_windows and slot.anchored:
                # Install-anchored: H steps after the last overwrite. Re-tried
                # every step while blocked (staged install, re-warm, hydrate)
                # so a skipped boundary is never lost; an offer in flight
                # waits for its record.
                with slot.lock:
                    pend = slot.pending
                    retry_ok = pend is None or (
                        pend.refused and not pend.encoded and step - int(pend.step) >= max(1, int(self.cfg.tau))
                        # a lane-full refusal re-snapshots only once the lane can take it
                        and (pend.refused_reason != "lane_full" or self._send_lane_has_room())
                    )
                    fire = ((slot.c_steps >= H or self._p1_due(slot) or slot.rebuild_due)
                            and slot.ready is None and retry_ok)
                if not fire:
                    continue
            elif offset != due and not slot.rebuild_due:
                if not (
                    self.cfg.checkpoint_free
                    and self.grant_citations is not None
                    and slot.c_steps >= H
                    and self.grant_citations.backlog(slot.fragment_id) >= 1
                ):
                    continue
            self._maybe_offer(slot, step)

    # ------------------------------------------------------------- outage

    def _outage_tick(self, step: int, now: float) -> None:
        """Trainer thread, once per step: withdraw offers a returned home can no longer admit, then
        judge the trunk's health (``evaluate_health``)."""
        if self._health_epoch is None:
            self._health_epoch = now
        if self.cfg.rebuild_stale_offers_s > 0 and self.cfg.fragment_hydrate:
            for slot in self._slots:
                self._maybe_rebuild(slot, now)
        self.evaluate_health(now=now)

    def _maybe_rebuild(self, slot: _Slot, now: float) -> bool:
        """An unanswered offer whose home has since come back under a higher lease term. That home
        refuses every envelope built for the older term (``stale_term``; measured on real hardware,
        drill B of TRUNK_OUTAGE.md) and, besides, any signed more than 300 s before it reads it, so
        this envelope is dead whatever its age. ``rebuild_stale_offers_s`` selects the behaviour; its
        value is not a threshold any more. Undo its debit (the window is back in the parameters and the residual), move to the next
        fragment generation (the relay then takes a second envelope for the same version and the home
        drops the older generation), and mark the fragment so that this step captures it again."""
        with slot.lock:
            pend = slot.pending
            if (pend is None or slot.layout.router or not pend.encoded or pend.sent_at is None
                    or slot.sealed or slot.hydrating or slot.needs_hydrate or slot.ready is not None
                    or pend.snapshot is None):
                # (without the boundary snapshot, e.g. a pending restored from a local checkpoint, the
                # debit cannot be undone exactly: the offer is left to the home's next record)
                return False
            age = now - pend.sent_at
            self._expire_head_hint(slot)
            if slot.term <= pend.term:
                return False
            if self._pre_migration(slot, pend):
                return False
            offer_id, term_then, version = pend.offer_id, pend.term, pend.version
            self._undo_debit(slot, pend, reason="stale_signed")
            slot.fragment_generation += 1
            slot.superseded[offer_id] = int(version)
            while len(slot.superseded) > 4:
                del slot.superseded[next(iter(slot.superseded))]
            slot.rebuild_due = True
            term_now, generation = slot.term, slot.fragment_generation
        self._bump("stale_offers_rebuilt")
        _log_event("trunk_OFFER_REBUILT", {
            "fragment": slot.fragment_id, "offer_id": offer_id, "age_s": round(age, 1), "version": version,
            "term_then": term_then, "term_now": term_now, "fragment_generation": generation, "node": self.node_id,
        })
        return True

    # A fragment whose last this many offers the signed records refused is counted as refused.
    REFUSED_STREAK_ALARM = 3

    def _adopt_generation(self, slot: _Slot, record) -> None:
        """Sealed ``generation_from_records``; under ``slot.lock``, for every verified record installed.

        The home of a fragment refuses any offer of a ``node:incarnation`` whose generation is below the
        highest it has seen from it. This process knows only the generation of its own state; when that
        state came from a local checkpoint, the homes may have seen later generations from the process
        that wrote it. The record's rows say so: a row of this identity at a generation above the
        slot's, or a row refused as ``stale_generation`` at the slot's own generation. Either moves the
        slot one past the generation named (a generation this identity has never used: the home takes
        it as the newest and drops what it still holds of the older ones). The pending offer, if any,
        carries the old generation and is settled by the existing paths (refused and captured again
        when it has not left, settled by its record otherwise).

        Also counts, per fragment, the rows of this identity that the records refused in a row."""
        own = [r for r in record.contributors
               if int(r.node_id) == self.node_id and int(r.incarnation) == int(self.incarnation)]
        if not own:
            return
        fid = slot.fragment_id
        for row in own:
            disposition = str(row.disposition)
            if disposition == DISPOSITION_ACCEPTED:
                self._refused_streak.pop(fid, None)
                self._refused_reason.pop(fid, None)
            elif disposition.startswith("rejected:") and int(row.fragment_generation) >= int(slot.fragment_generation):
                # (a row of an older generation is an envelope this process itself replaced: not a refusal
                # of what it offers now)
                self._refused_streak[fid] = self._refused_streak.get(fid, 0) + 1
                self._refused_reason[fid] = disposition.partition(":")[2]
                self._bump("offers_refused_in_records")
        held = int(slot.fragment_generation)
        seen = max(int(r.fragment_generation) for r in own)
        refused = [int(r.fragment_generation) for r in own if str(r.disposition) == "rejected:stale_generation"]
        new = held
        if seen > held:
            new = seen + 1
        if refused and max(refused) >= new:
            new = max(refused) + 1
        if new == held:
            return
        slot.fragment_generation = new
        self._bump("generations_adopted")
        _log_event("trunk_GENERATION_ADOPTED", {
            "fragment": fid, "version": int(record.version), "held": held, "seen_in_record": seen,
            "refused_stale_generation": bool(refused), "fragment_generation": new,
            "incarnation": int(self.incarnation), "node": self.node_id,
        })

    def evaluate_health(self, *, now: float | None = None) -> dict:
        """Judge the trunk from this learner's side and print the alarm lines on a change of state.

        ``state``: ``ok``; ``trunk_stalled`` (no home has committed a record or changed its lease
        term for ``stall_alarm_s`` on ANY fragment: there is no trunk to contribute to);
        ``trunk_stalled_partial`` (some fragments); ``offers_unmerged`` (records flow, none has
        accepted an offer of this learner for ``unmerged_alarm_s``). ``pause`` is true when the
        learner has trained ``outage_max_local_steps`` steps into a full stall. Called by the trainer
        thread (each step, and while paused)."""
        cfg = self.cfg
        now = self._clock() if now is None else now
        epoch = now if self._health_epoch is None else self._health_epoch
        stalled: list[int] = []
        considered = 0
        oldest_record_age = 0.0
        offers_waiting = 0
        oldest_offer_age = 0.0
        # Record signatures in use: the term a slot holds follows heads, which are unsigned (a relay
        # answering with another term each time would keep this alarm off for ever). Only the VERIFIED
        # term counts as "the home took a new lease"; it rises on a signed record of the new term.
        signed = self._signed_terms()
        for slot in self._slots:
            with slot.lock:
                fid = slot.fragment_id
                term_now = int(slot.signed_term) if signed else slot.term
                seen = self._term_seen.get(fid)
                if seen is None:
                    seen = (term_now, epoch)
                    self._term_seen[fid] = seen
                elif seen[0] != term_now:
                    seen = (term_now, now)           # the home took a new lease: it is back
                    self._term_seen[fid] = seen
                    # A returned home needs a round before its first record: the steps trained while
                    # it was away are not held against the learner a second time.
                    self._last_record_step = max(self._last_record_step, int(self._step))
                last = max(epoch, seen[1], slot.last_record_at if slot.last_record_at is not None else epoch)
                # A fragment that has had no record at all yet (the first round after a join closes up
                # to a quarter of an hour after the first update) is given three times the bound.
                bound = cfg.stall_alarm_s * (1.0 if slot.last_record_at is not None else 3.0)
                pend = slot.pending
                if pend is not None and pend.encoded:
                    offers_waiting += 1
                    oldest_offer_age = max(oldest_offer_age, now - (pend.sent_at if pend.sent_at is not None else pend.created_at))
                skip = slot.layout.router or slot.sealed
            if skip:
                continue
            considered += 1
            age = max(0.0, now - last)
            oldest_record_age = max(oldest_record_age, age)
            if cfg.stall_alarm_s > 0 and age > bound:
                stalled.append(fid)
        accept_ref = self._last_accept_at if self._last_accept_at is not None else self._first_offer_at
        accept_age = None if accept_ref is None else max(0.0, now - accept_ref)
        refused_fragments = sorted(f for f, n in self._refused_streak.items() if n >= self.REFUSED_STREAK_ALARM) \
            if cfg.generation_from_records else []
        if considered and len(stalled) == considered:
            state = "trunk_stalled"
        elif stalled:
            state = "trunk_stalled_partial"
        elif refused_fragments:
            # records flow and name this learner's offers, refused, on some fragments: not "ok", whatever
            # the other fragments accept
            state = "offers_refused"
        elif cfg.unmerged_alarm_s > 0 and accept_age is not None and accept_age > cfg.unmerged_alarm_s:
            state = "offers_unmerged"
        else:
            state = "ok"
        operator_paused = dict(self._operator_paused)
        if operator_paused:
            # sealed operator_pause: the operator's signed pause is in the chain of these fragments. Not
            # an outage and not a fault of this learner: it holds its step until the operator's resume.
            state = "operator_paused"
        steps_unmerged = max(0, int(self._step) - int(self._last_record_step))
        pause = bool(operator_paused) or bool(state == "trunk_stalled" and cfg.outage_max_local_steps > 0
                                              and steps_unmerged >= cfg.outage_max_local_steps)
        previous = self._health
        if state == "ok":
            since = None
        elif previous.get("state") == state and self._health_since is not None:
            since = self._health_since
        else:
            since = now
        health = {
            "state": state, "pause": pause, "for_s": 0.0 if since is None else round(now - since, 1),
            "fragments_stalled": len(stalled), "fragments": considered,
            "oldest_record_age_s": round(oldest_record_age, 1),
            "offers_waiting": offers_waiting, "oldest_offer_age_s": round(oldest_offer_age, 1),
            "last_accept_age_s": None if accept_age is None else round(accept_age, 1),
            "steps_since_record": steps_unmerged, "max_local_steps": int(cfg.outage_max_local_steps),
            "step": int(self._step), "node": self.node_id,
        }
        if cfg.generation_from_records:
            health["fragments_refused"] = len(refused_fragments)
            if refused_fragments:
                health["refused_reasons"] = sorted({self._refused_reason.get(f, "") for f in refused_fragments})
        if cfg.checkpoint_free:
            health["checkpoint_mode"] = "checkpoint-free"
        if operator_paused:
            health["operator_pause_seq"] = max(seq for seq, _v in operator_paused.values())
            health["fragments_paused"] = len(operator_paused)
        if operator_paused or previous.get("state") == "operator_paused":
            # its own lines, never an outage alarm: nothing is wrong with the trunk or with this machine
            if state != previous.get("state"):
                if state == "operator_paused":
                    _log_event("trunk_OPERATOR_PAUSED", health)
                else:
                    _log_event("trunk_OPERATOR_RESUMED", {"held_s": previous.get("for_s"), "now": state,
                                                          "step": int(self._step), "node": self.node_id})
                    # the hold is not held against the learner as steps without a record
                    self._last_record_step = max(self._last_record_step, int(self._step))
                self._health_alarm_at = now
                if state not in ("ok", "operator_paused"):
                    self._bump("outage_alarms")
                    _log_event("trunk_OUTAGE_ALARM", health)
            self._health_since = since
            self._health = health
            return health
        if state != previous.get("state"):
            if state == "ok":
                _log_event("trunk_OUTAGE_CLEARED", {
                    "was": previous.get("state"), "lasted_s": previous.get("for_s"),
                    "steps_since_record": previous.get("steps_since_record"), "step": int(self._step),
                    "node": self.node_id,
                })
            else:
                self._bump("outage_alarms")
                _log_event("trunk_OUTAGE_ALARM", health)
            self._health_alarm_at = now
        elif state != "ok" and (pause != bool(previous.get("pause"))
                                or now - (self._health_alarm_at or now) >= 300.0):
            _log_event("trunk_OUTAGE_ALARM", health)
            self._health_alarm_at = now
        self._health_since = since
        self._health = health
        return health

    def health(self) -> dict:
        """The last judgement of ``evaluate_health`` (``{"state": "ok", ...}`` when detection is off)."""
        out = dict(self._health)
        if self.cfg.checkpoint_free:
            out.setdefault("checkpoint_mode", "checkpoint-free")
        return out

    def ops_offers(self) -> dict:
        """What became of this learner's offers (merged, refused by reason, age of the last merge):
        counted from the records whatever the run seals; see ``learner_ops``."""
        return self._ops.snapshot()

    def pause_due(self) -> bool:
        """True when the trainer should stop taking steps until the trunk returns."""
        return bool(self._health.get("pause"))

    def reset_step_clock(self) -> None:
        """After a pause: the wait is not folded into the step-time average the homes pace by."""
        self._last_step_at = self._clock()

    def _p1_due(self, slot: _Slot) -> bool:
        if not (self.cfg.p1_partial and self.cfg.anchor_windows and slot.anchored
                and not slot.layout.router and slot.c_steps >= 1
                and slot.p1_stamp_version == slot.version):
            return False
        now = self._wall_clock()
        lead = self.step_s_ema() + slot.send_s_ema + self.cfg.p1_margin_s
        if self.cfg.p1_phase_jitter:
            lead += self._p1_phase_advance(slot, lead)
        return now + lead >= slot.p1_close_wall and now < slot.p1_close_wall

    def _p1_phase_advance(self, slot: _Slot, lead: float) -> float:
        """Stateless node/fragment/version phase; never widen a tiny window.

        Only the additional lead is capped: existing send/margin timing stays
        intact. _p1_due still requires at least one fresh local step.
        """
        step_s = self.step_s_ema()
        budget = min(step_s, max(0.0, (self.cfg.H - 1) * step_s - lead))
        key = f"p1-phase:{self.node_id}:{slot.fragment_id}:{slot.version}".encode("ascii")
        fraction = int(blake(key)[:13], 16) / float((1 << 52) - 1)
        return budget * fraction

    def _enter_terminal_flush(self) -> None:
        """A1 drain entry hook; only P1 augments training-time envelopes."""
        self._terminal_flush_active = True
        for slot in self._slots:
            with slot.lock:
                if slot.layout.router or self.cfg.p1_partial:
                    continue
                pending = slot.pending
                if pending is not None:
                    weight = pending.capture_weight
                    if slot.job is not None and slot.job.pending is pending:
                        weight = (slot.job.c_steps, slot.job.c_tokens)
                    if weight is None and pending.captured_steps:
                        weight = (pending.captured_steps, pending.captured_tokens)
                    if weight is None and slot.captured_steps:
                        weight = (slot.captured_steps, slot.captured_tokens)
                    if weight is None and pending.encoded and pending.envelope_steps:
                        weight = (pending.envelope_steps, pending.envelope_tokens)
                    if weight is None and pending.encoded:
                        # Legacy checkpoints have no capture weight. Mark the
                        # existing window accounted; only subsequent work folds.
                        weight = (slot.c_steps, slot.c_tokens)
                    if weight is not None:
                        slot.captured_steps, slot.captured_tokens = weight
                        pending.captured_steps, pending.captured_tokens = weight
                        if pending.encoded:
                            pending.envelope_steps, pending.envelope_tokens = weight

    def _carrying(self, slot: _Slot) -> bool:
        return not slot.layout.router and (self.cfg.p1_partial or getattr(self, '_terminal_flush_active', False))

    def _ledger_tokens(self, slot: _Slot, tokens: int, *, clamped: bool = False) -> None:
        # Historical conservation bucket: also includes drain-only shutdown.
        key = 'p1_carried_tokens_clamped' if clamped else 'p1_carried_tokens_dropped'
        setattr(slot, key, getattr(slot, key) + int(tokens))
        self._bump(key, int(tokens))

    def _note_migration_disposition(self, slot: _Slot, pending: _Pending | None, *, record=None) -> None:
        """Called under slot.lock; release it for the committed-record RPC.

        Revalidate the pending after the lookup, since a poll can dispose it
        and a trainer can capture another window while the lock is released.
        """
        while pending is not None and (pending.encoded or pending.inflight):
            accepted = False
            lookup = record is None
            if lookup:
                slot.lock.release()
            try:
                if lookup:
                    record = self.transport.capture_policy_record(slot.fragment_id, pending.version + 1)
                row = next((r for r in record.contributors
                            if str(r.offer_id) == pending.offer_id and int(r.node_id) == self.node_id), None)
                accepted = bool(row is not None and str(row.disposition) == DISPOSITION_ACCEPTED
                                and record.kind == KIND_UPDATE
                                and (getattr(row, 'per_class', None) or {})
                                and (record.digest != record.prev_digest
                                     or record.stats.get('pub.numerical_carry', 0.)))
                if accepted and lookup and self._signed_terms() and not self._on_current_chain(slot, record):
                    # a record read on its own (not the one being installed): believed only on the
                    # current home's chain, as in the hydrate
                    accepted = False
                    self._bump("migration_disposition_off_chain")
            except Exception:
                # The fence prevents an uncommitted offer being admitted.
                pass
            finally:
                if lookup:
                    slot.lock.acquire()
            if slot.pending is pending:
                pending.accepted_before_drop = accepted
                return
            pending = slot.pending
            record = None

    def _drop_carried(self, slot: _Slot) -> None:
        if not self._carrying(slot):
            return
        pending = slot.pending
        # A hydrate can recover the disposition before discarding the pending.
        # Unknown dispatched weight may still appear in an admitted row.
        dispatched = pending is not None and (pending.encoded or pending.inflight)
        held_tokens = slot.carried_tokens
        envelope_tokens = pending.envelope_tokens if pending is not None else 0
        if dispatched and not pending.encoded and pending.debit is not None:
            held_tokens -= pending.debit.carried_tokens
            envelope_tokens = pending.debit.envelope_tokens
            if pending.debit.clamped_tokens:
                self._ledger_tokens(slot, pending.debit.clamped_tokens, clamped=True)
        if dispatched and pending.accepted_before_drop is False:
            self._ledger_tokens(slot, envelope_tokens)
        self._ledger_tokens(slot, held_tokens
                   + max(0, slot.c_tokens - slot.captured_tokens))
        if pending is not None and not dispatched:
            self._ledger_tokens(slot, pending.captured_tokens)
        if pending is not None:
            pending.envelope_steps = pending.envelope_tokens = 0
            pending.captured_steps = pending.captured_tokens = 0
            pending.consumed_steps = pending.consumed_tokens = 0
            pending.clamped_tokens = 0
            pending.encoded = False
        slot.carried_steps = slot.carried_tokens = 0
        slot.captured_steps = slot.captured_tokens = 0

    def _coverage_turn(self, slot: _Slot) -> bool | None:
        """Sealed coverage schedule: True = this learner's turn on the slot's
        current version, False = not its turn (or it missed the start of the
        rotation), None = the plan of this version is not known yet (its
        record was not seen)."""
        from mesh.runtime.trunk_syncer import coverage as COV
        version = int(slot.version)
        if version <= 0:
            # genesis has no record: the sealed strata count, salted with the genesis digest
            strata = COV.genesis_strata(int(getattr(self.cfg, "coverage_min_strata", 0) or 0))
            if strata <= 1:
                return True
            return COV.scheduled(str(slot.digest), int(slot.fragment_id), 0, int(self.node_id), strata)
        if int(slot.cov_version) != version:
            return None
        if int(slot.cov_m) <= 1:
            return True
        if slot.cov_salt is None:
            return False
        return COV.scheduled(str(slot.cov_salt), int(slot.fragment_id), version, int(self.node_id), int(slot.cov_m))

    def _maybe_offer(self, slot: _Slot, step: int, *, terminal: bool = False) -> _Pending | None:
        if getattr(slot, 'awaiting_start_head', False):
            # started without a fresh head of this fragment (sealed outage.start_relay_majority): its
            # home's term and head are not known, so nothing is offered for it until one is heard
            self._bump("start_no_fresh_head_offer_holds")
            return None
        if (self.cfg.sync_compact_max_chain >= 2 and self.cfg.sync_compact_period_s > 0
                and not terminal and int(self._sync_head.get(slot.fragment_id, -1)) > int(slot.version)):
            # sealed sync_compact with a period: the fragment is knowingly behind the head, and the home
            # admits an offer on the head only. The poll thread brings it there when the turn comes.
            self._bump("sync_behind_skips")
            return
        if self.cfg.coverage_spread:
            with slot.lock:
                turn = self._coverage_turn(slot)
            if turn is not True:
                self._bump("coverage_unknown_skips" if turn is None else "coverage_not_scheduled_skips")
                return
        with slot.lock:
            prev = slot.pending
            if slot.layout.router and prev is not None and step - prev.step >= self.cfg.H:
                # Absolute snapshots: a boundary with an older pending always
                # re-captures at the current base. The older capture stays in
                # ``router_captures`` for the record that names it (the anchor is
                # found by offer id), and the home takes the fresher snapshot in
                # place of the older one in an open round (generation eviction)
                # or admits it next round under the lag rule.
                self._settle_pending(slot, prev)
                self._bump("router_recaptures")
                prev = None
            recapture = prev is not None and not prev.encoded and prev.refused
            if prev is not None and not recapture:
                self._bump("pending_skips")
                return
            if slot.ready is not None:
                self._bump("install_wait_skips")
                return
            if slot.hydrating or slot.needs_hydrate:
                self._bump("hydrate_skips")
                return
            if slot.rewarm_until is not None:
                self._bump("rewarm_skips")
                return
            if slot.sealed:
                self._bump("sealed_skips")
                return
            carried_steps = slot.carried_steps if terminal else 0
            carried_tokens = slot.carried_tokens if terminal else 0
            if slot.c_steps + carried_steps < 1 or slot.c_tokens + carried_tokens < 1:
                self._bump("empty_window_skips")
                return
            if self._held():
                # Join quarantine: no snapshot, no envelope; the window stays
                # in theta and is discarded by the exit re-hydrate.
                self._bump("quarantine_skips")
                return
            if self.cfg.checkpoint_free and self.grant_citations is not None:
                if self.grant_citations.backlog(slot.fragment_id) < 1:
                    self._bump("grant_citation_wait_skips")
                    return
            if recapture:
                # The previous boundary's offer never left the box (refusal,
                # encode failure, full lane, hydrate flag) and nothing was
                # installed since: its window is still inside theta, so this
                # boundary re-captures it (superset window, nothing counted
                # twice). Only HERE, once every guard passed: a refused
                # pending behind a guard keeps its window until it is
                # re-captured, banked by a record or discarded by a hydrate.
                self._settle_pending(slot, prev)
                self._bump("refused_recaptures")
            if slot.layout.router:
                slot.fragment_generation += 1  # permits another capture when a round publishes nothing
            pend = _Pending(
                offer_id=uuid.uuid4().hex,
                incarnation=self.incarnation,
                fragment_generation=slot.fragment_generation,
                version=slot.version,
                step=step,
                created_at=self._clock(),
                base_digest=slot.digest,
            )
            # Preserve capture metadata for drain entry without maintaining
            # carried counters or changing training-time envelope weights.
            if self._carrying(slot) or (self.cfg.terminal_drain and not slot.layout.router):
                pend.captured_steps, pend.captured_tokens = slot.c_steps, slot.c_tokens
                slot.captured_steps, slot.captured_tokens = slot.c_steps, slot.c_tokens
            if terminal:
                pend.terminal_deadline = self._terminal_flush_deadline
            slot.pending = pend
            with torch.no_grad():
                snapshot = self._snapshot_slot_views(slot)
            slot.window_base = snapshot
            if slot.layout.router:
                slot.router_captures[pend.offer_id] = snapshot
                slot.router_capture_versions[pend.offer_id] = int(pend.version)
                slot.router_last_capture_step = int(step)
                self._bound_router_captures(slot)
            if self._contribution_scale is not None and not slot.layout.router:
                # Joiner ramp: the OFFERED window is (theta - Pub) pulled toward
                # Pub by the scale; the window base keeps the true snapshot and
                # the unsent remainder is DROPPED (never banked into e -- banking
                # would re-credit it at full weight later). Identity at scale 1.
                snapshot = self._scaled_snapshot(slot, snapshot, step)
            pend.snapshot = snapshot
            sched_step = (
                slot.version * self.cfg.H + self.cfg.global_step_offset
                if self.cfg.schedule_by_version else step
            )
            job = _EncodeJob(
                fragment_id=slot.fragment_id,
                pending=pend,
                snapshot=snapshot,
                step=step,
                c_tokens=slot.c_tokens,
                c_steps=slot.c_steps,
                schedule_step=sched_step,
                density_policy=slot.density_policy,
                nominal_tokens_per_step=self._nominal_tokens_per_step,
            )
            if not slot.layout.router and not self._carrying(slot):
                pend.capture_weight = (job.c_steps, job.c_tokens)
            slot.job = job          # replaces any stale job of a settled pending (its snapshot is freed)
            enqueue = not slot.order_queued
            slot.order_queued = True
        if enqueue:
            with self._work_lock:
                self._job_order.append(slot.fragment_id)   # at most one token per fragment
        if terminal:
            return pend

    @torch.no_grad()
    def _scaled_snapshot(self, slot: _Slot, snapshot: dict, step: int) -> dict:
        """Under ``slot.lock``: ``Pub + scale * (theta - Pub)`` per key in the
        snapshot's dtype; the identity (same objects) at scale 1. A scale
        outside [0, 1] is a programming error and raises."""
        scale = float(self._contribution_scale(int(step)))
        if not (0.0 <= scale <= 1.0) or not math.isfinite(scale):
            raise TrunkLearnerError(f"contribution scale {scale!r} outside [0, 1]")
        with self._mlock:
            self._m["contribution_scale_last"] = scale
        if scale >= 1.0:
            return snapshot
        self._bump("contribution_scaled_offers")
        pub_named = slot.layout.named(slot.pub)
        out = {}
        for key, theta in snapshot.items():
            base = pub_named[key].to(device=theta.device, dtype=torch.float32)
            out[key] = base.add(theta.to(dtype=torch.float32).sub(base).mul_(scale)).to(dtype=theta.dtype)
        return out

    def _settle_pending(self, slot: _Slot, pend: _Pending) -> None:
        """Under ``slot.lock``: the pending is gone (record, hydrate,
        re-capture, seal). Its live job -- and the snapshot the job holds --
        goes with it; ``window_base`` keeps the snapshot for the fold."""
        if slot.pending is pend:
            slot.pending = None
        if slot.job is not None and slot.job.pending is pend:
            slot.job = None
        pend.debit = None
        pend.snapshot = None
        pend.inflight = False
        pend.pre_debit = None

    def _drop_unsent(self, slot: _Slot, pend: _Pending, *, pub: torch.Tensor | None, counter: str) -> None:
        """Under ``slot.lock``: a captured window whose pending cannot stay
        (a seal, a Pub that moved under it) is BANKED against the Pub it was
        diffed against before the pending goes -- never dropped."""
        if slot.pending is not pend:
            return
        if not pend.encoded and pend.snapshot is not None and not slot.hydrating:
            self._bank_window(slot, pend, pub=pub)
            self._bump("dropped_windows_banked")
        self._settle_pending(slot, pend)
        self._bump(counter)

    def _csrda_config(self, step: int, *, force_full_debt: bool, cfg=None) -> CoupledSparseRDAConfig:
        cfg = self.cfg if cfg is None else cfg
        density = cfg.density_at(step)
        ratio = cfg.debt_density_ratio
        if force_full_debt:
            ratio = 1.0 / density   # debt density = min(1, density * ratio) = 1
        sensitive = cfg.sensitive_density if cfg.sensitive_density is not None else density
        caps = {}
        if cfg.debt_offer_cap == DEBT_OFFER_CAP_OFF:
            caps = dict(debt_offer_cap_start=_UNCAPPED_RATIO, debt_offer_cap_end=_UNCAPPED_RATIO)
        elif cfg.debt_offer_cap != DEBT_OFFER_CAP_VALIDATED:
            caps = dict(debt_offer_cap_start=float(cfg.debt_offer_cap), debt_offer_cap_end=float(cfg.debt_offer_cap))
        return dataclasses.replace(
            cfg.csrda,
            density=density,
            debt_density_ratio=ratio,
            sensitive_density=sensitive,
            block_size=cfg.block_size,
            value_bits=cfg.value_bits,
            ramp_boundaries=cfg.ramp_boundaries,
            **caps,
        )

    @torch.no_grad()
    def _encode_and_send(self, job: _EncodeJob) -> None:
        """Boundary encode. Inputs are captured under the fragment lock and
        are immutable afterwards (the snapshot, the Pub object, the live
        residual which is only read); packets, lanes and the envelope are
        built OUTSIDE the lock as temporaries; the envelope goes to the send
        lane and the offer worker waits at most ``send_deadline_s``
        (``throttled_send_wait_s`` for a throttled fragment) for the verdict;
        then, under the lock, the EF debit and ``pending.encoded`` commit
        atomically (``_commit_send``). A definite refusal, a full send lane,
        a hydrate flag, an old incarnation or an encode failure keeps the
        pending UNENCODED with its snapshot (``refused``): a later boundary
        re-captures the window, or a record arriving first banks it into
        ``e`` -- the window is never dropped. A seal banks and drops it (the
        fragment is FINAL). A record that names the offer before the verdict
        is known commits the debit itself (``_resolve_pending``: the deferred
        commit); a verdict of "definitely unsent" after an UNCERTAIN commit
        un-debits it (``_undo_debit``)."""
        slot = self._slots[job.fragment_id]
        pend = job.pending
        terminal_deadline = pend.terminal_deadline
        if terminal_deadline is not None and self._clock() >= terminal_deadline:
            with slot.lock:
                if slot.pending is pend and slot.sealed:
                    self._drop_unsent(slot, pend, pub=None, counter="final_windows_banked")
                elif slot.pending is pend:
                    pend.refused = True
                    pend.refused_reason = "terminal_timeout"
                    pend.inflight = False
                    pend.debit = None
            return
        cfg = self.cfg
        # Terms can advance without a committed version at genesis/failover.
        # Probe before encoding, outside the slot lock; never offer term zero
        # merely because the first committed record does not exist yet.
        self._check_head(slot)
        with slot.lock:
            if slot.pending is not pend or slot.hydrating:
                return                                  # settled or discarded elsewhere
            if slot.sealed:
                self._drop_unsent(slot, pend, pub=None, counter="final_windows_banked")
                return
            if slot.needs_hydrate:
                # A hydrate is flagged but not running: keep the window on
                # its refused pending. A real hydrate discards it (e zeroed),
                # an abandoned one (unknown head) leaves it to be re-captured,
                # a record banks it. Nothing is lost either way.
                pend.refused = True
                pend.refused_reason = "hydrate_flagged"
                self._bump("hydrate_deferred_offers")
                return
            if self._pre_migration(slot, pend):
                # A pre-migration capture must never be encoded or dispatched.
                self._bump("migration_fenced_dispositions")
                self._settle_pending(slot, pend)
                return
            if pend.incarnation != self.incarnation or pend.fragment_generation != slot.fragment_generation:
                pend.refused = True                     # re-captured under the new incarnation
                pend.refused_reason = "incarnation"
                self._bump("send_cancelled_incarnation")
                return
            self._await_pending_fold(slot)
            carried_pair = (slot.carried_steps, slot.carried_tokens) if self._carrying(slot) else (0, 0)
            pub = slot.pub
            layout = slot.layout
            e_live = slot.e
            e_named = layout.named(e_live)
            throttled = self._slot_throttled(slot)
            pre_scale: dict[str, float] = {}
            leak_fires: dict[str, bool] = {}
            forced: dict[str, bool] = {}
            suppressed = 0
            for cls_name in CLASSES:
                keys = layout.keys_of_class(cls_name)
                if not keys:
                    continue
                e_cls = math.sqrt(sum(float(e_named[k].float().square().sum()) for k in keys))
                age = slot.debt_age_by_class.get(cls_name, 0)
                streak = slot.leak_streak_by_class.get(cls_name, 0)
                force = cfg.debt_lane_enabled and cfg.debt_max_age > 0 and age >= cfg.debt_max_age and e_cls > 0.0
                if force and throttled:
                    # Uplink throttle: a forced full-density debt lane is
                    # several times the envelope; on a thin uplink it would
                    # only make the miss certain. The residual keeps the
                    # debt; forcing resumes when the uplink recovers.
                    force = False
                    suppressed += 1
                forced[cls_name] = force
                leak_fires[cls_name] = cfg.debt_leak_after > 0 and streak >= cfg.debt_leak_after and e_cls > 0.0
                pre_scale[cls_name] = cfg.ef_beta * (cfg.debt_leak_decay if leak_fires[cls_name] else 1.0)
            self._expire_head_hint(slot)
            term = slot.term
            if throttled:
                slot.uplink_throttled += 1
        if suppressed:
            self._bump("forced_debt_suppressed", suppressed)
        if throttled:
            self._bump("uplink_throttled")
        if not self._send_lane_has_room():
            # The lane is full of uploads: keep the window locally (no
            # encode, no debit) and re-capture it once the lane has room,
            # rather than queue one more envelope that cannot land in time.
            self._refuse_locally(slot, pend, "lane_full")
            self._bump("send_queue_full")
            return
        try:
            built = self._build_offer(slot, pend, job, pub, e_live, pre_scale=pre_scale, forced=forced, term=term, carried_pair=carried_pair)
        except Exception:  # noqa: BLE001 - keep the window: re-captured or banked
            self._refuse_locally(slot, pend, "encode")
            self._bump("encode_failures")
            return
        if built is None:
            with slot.lock:
                if slot.pending is pend:
                    if self._carrying(slot):
                        slot.captured_steps = slot.captured_tokens = 0
                        pend.captured_steps = pend.captured_tokens = 0
                    self._settle_pending(slot, pend)   # live counters remain for a later capture
            self._bump("nonfinite_windows")
            return
        env, packets, deltas, fresh_rt, debt_rt, per_class, raw_norms, e_norms = built
        carried_steps = carried_tokens = clamped_tokens = 0
        if self._carrying(slot):
            carried_steps, carried_tokens = carried_pair
            clamped_tokens = job.c_tokens + carried_tokens - env.c_tokens
        debit = _Debit(
            pub=pub, deltas=deltas, fresh_rt=fresh_rt, debt_rt=debt_rt, per_class=per_class, raw_norms=raw_norms,
            e_norms=e_norms, pre_scale=pre_scale, leak_fires=leak_fires, forced=forced,
            nbytes=sum(len(b) for b in packets.values()),
            carried_steps=carried_steps, carried_tokens=carried_tokens,
            envelope_steps=env.c_steps, envelope_tokens=env.c_tokens, clamped_tokens=clamped_tokens,
        )
        with slot.lock:
            if slot.pending is not pend or slot.hydrating:
                return
            if self._carrying(slot):
                if self._pre_migration(slot, pend):
                    self._settle_pending(slot, pend)
                    self._bump("migration_fenced_dispositions")
                    return
                if (slot.carried_steps, slot.carried_tokens) != carried_pair:
                    pend.refused = True
                    pend.refused_reason = "carried_changed"
                    return
            if slot.sealed:
                self._drop_unsent(slot, pend, pub=pub, counter="final_windows_banked")
                return
            if slot.needs_hydrate or pend.incarnation != self.incarnation or pend.fragment_generation != slot.fragment_generation:
                # flagged (or bumped) while the encode ran unlocked: keep the
                # window on the refused pending, never dispatch it
                pend.refused = True
                pend.refused_reason = "hydrate_flagged" if slot.needs_hydrate else "incarnation"
                self._bump("hydrate_deferred_offers" if slot.needs_hydrate else "send_cancelled_incarnation")
                return
            if slot.pub is not pub:
                self._drop_unsent(slot, pend, pub=pub, counter="pub_moved_drops")
                return
            # The handoff to the lane is decided UNDER the lock: the lane
            # thread is started here, and only then the debit is attached,
            # ``inflight`` set and the pre-scale applied -- once per offer
            # that really went to the lane, whatever its verdict or
            # disposition turns out to be (module docstring). A record
            # arriving before this block sees an undispatched, undecayed
            # window (banked as is); after it, a dispatched, decayed one.
            if terminal_deadline is not None and self._clock() >= terminal_deadline:
                pend.refused = True
                pend.refused_reason = "terminal_timeout"
                return
            handle = self._dispatch_send(slot, pend, env, packets, debit.nbytes)
            if handle is None:
                pend.refused = True                 # never handed over: no decay, window kept
                pend.refused_reason = "lane_full"
                pend.inflight = False
                pend.debit = None
            else:
                pend.debit = debit
                pend.term = int(term)
                slot.rebuild_due = False       # the rebuilt offer is on its way (a full lane keeps it due)
                pend.inflight = True
                pend.refused = False
                pend.refused_reason = ""
                if pend.terminal_deadline is not None:
                    pend.terminal_prescale = slot.e.clone()
                self._apply_prescale(slot, pend, debit)
        if handle is None:
            self._bump("send_queue_full")
            return
        deadline_s = self._send_deadline_s(debit.nbytes)
        wait_s = min(deadline_s, cfg.throttled_send_wait_s) if throttled else deadline_s
        if terminal_deadline is not None:
            wait_s = min(wait_s, max(0.0, terminal_deadline - self._clock()))
        handle.done.wait(wait_s)
        # a throttled short wait leaves the deadline count to the RPC thread
        self._commit_send(slot, pend, pub, handle, count_miss=wait_s >= deadline_s)

    def _send_deadline_s(self, nbytes: int) -> float:
        """How long one offer of ``nbytes`` may take: ``send_deadline_s``, or longer for a large offer under
        the sealed ``offer_send_min_kbps`` (never shorter)."""
        base = float(self.cfg.send_deadline_s)
        kbps = int(getattr(self.cfg, "send_min_kbps", 0) or 0)
        if kbps <= 0 or int(nbytes) <= 0:
            return base
        return max(base, int(nbytes) * 8.0 / (kbps * 1000.0))

    def _refuse_locally(self, slot: _Slot, pend: _Pending, reason: str) -> None:
        """The offer never left the box: pending kept UNENCODED with its
        snapshot (re-captured at a later boundary or banked by a record)."""
        with slot.lock:
            if slot.pending is pend:
                pend.refused = True
                pend.refused_reason = reason
                pend.inflight = False
                pend.debit = None

    def _slot_throttled(self, slot: _Slot) -> bool:
        """Under ``slot.lock``: the fragment is in uplink throttle."""
        n = self.cfg.uplink_throttle_after
        return n > 0 and slot.deadline_streak >= n

    def _lane_occupancy(self) -> int:
        """Under ``_send_lock``: helpers waiting for a permit + uploading +
        RPC threads abandoned past the deadline but still on the wire."""
        return self._sends_queued + self._sends_inflight + self._sends_abandoned_live

    def _send_lane_has_room(self) -> bool:
        with self._send_lock:
            return self._lane_occupancy() < self.cfg.send_queue_max

    def _request_cancel(self, offer_id: str) -> None:
        """Ask the transport to stop an RPC when it offers ``cancel_send``
        (duck-typed; the relay client may not). One request per in-flight
        RPC (an RPC that already returned needs none), served by the single
        bounded ``trunk-learner-cancel`` worker. Never raises, never blocks."""
        if getattr(self.transport, "cancel_send", None) is None:
            return
        with self._send_lock:
            entry = self._rpc_inflight.get(offer_id)
            if entry is None or entry["cancel_requested"]:
                return                                  # gone, or already asked: deduplicated
            if len(self._cancel_queue) >= max(1, self.cfg.send_queue_max):
                self._bump("send_cancel_dropped")       # cannot happen (one per RPC); defensive bound
                return
            entry["cancel_requested"] = True
            self._cancel_queue.append(offer_id)
            worker = self._cancel_thread
            if worker is None or not worker.is_alive():
                worker = _mesh_threads.Thread(target=self._run_cancels, name="trunk-learner-cancel", daemon=True)
                self._cancel_thread = worker
                try:
                    worker.start()
                except Exception:  # noqa: BLE001
                    self._cancel_thread = None
                    self._bump("send_dispatch_failures")
        self._cancel_wakeup.set()

    def _run_cancels(self) -> None:
        """The single cancel worker: serves the queue in order, exits after
        ~60 s idle (a later request starts a fresh one under ``_send_lock``,
        so no request is ever stranded)."""
        idle = 0
        while True:
            self._cancel_wakeup.wait(1.0)
            self._cancel_wakeup.clear()
            served = False
            while True:
                with self._send_lock:
                    if not self._cancel_queue:
                        break
                    offer_id = self._cancel_queue.popleft()
                served = True
                try:
                    self.transport.cancel_send(offer_id)
                    self._bump("send_cancel_requests")
                except Exception:  # noqa: BLE001
                    self._bump("transport_errors")
            idle = 0 if served else idle + 1
            if idle >= 60:
                with self._send_lock:
                    if self._cancel_queue:
                        idle = 0
                        continue
                    if self._cancel_thread is threading.current_thread():
                        self._cancel_thread = None
                return

    def _cancel_inflight_before(self, incarnation: int) -> None:
        """After an incarnation bump: every RPC still inside ``transport.send``
        for an older incarnation is asked to stop (best effort)."""
        with self._send_lock:
            stale = [oid for oid, e in self._rpc_inflight.items() if e["pend"].incarnation < incarnation]
        for oid in stale:
            self._request_cancel(oid)

    def _fence(self, slot: _Slot, pend: _Pending) -> str:
        """Under ``_fence_lock``: the send is still wanted? "" when so, else
        the reason: stale (pending gone), incarnation (a hydrate bumped the
        box), hydrate (flagged or running), sealed."""
        with slot.lock, self._inc_lock:
            if slot.pending is not pend:
                return "stale"
            if self._incarnation != pend.incarnation or pend.fragment_generation != slot.fragment_generation:
                return "incarnation"
            if slot.needs_hydrate or slot.hydrating:
                return "hydrate"
            if slot.sealed:
                return "sealed"
            deadline = pend.terminal_deadline
            if deadline is not None and self._clock() >= deadline:
                return "terminal_timeout"
            return ""

    def _dispatch_send(self, slot: _Slot, pend: _Pending, env, packets, nbytes: int) -> _SendHandle | None:
        """Hand the envelope to the send lane (called under ``slot.lock``:
        it only touches ``_send_lock`` and starts a thread, never blocks).
        A ``trunk-learner-lane`` helper waits for one of
        ``max_inflight_sends`` permits and starts a
        ``trunk-learner-send`` RPC thread, which FENCES the send under
        ``_fence_lock`` (pending identity, incarnation, hydrate flag, seal:
        a settled pending or a hydrate's bump cancels it -- the uplink is
        never spent on an envelope nobody will merge) immediately before
        ``transport.send``. The permit is held at most ``send_deadline_s``:
        past it the RPC thread is ABANDONED (permit released,
        ``send_abandoned``, ``cancel_send`` requested when the transport
        has it); it still counts against the lane until it returns and its
        verdict, whenever it comes, settles the pending (``_settle_send``).
        None when the lane (waiting + uploading + abandoned) is at
        ``send_queue_max``."""
        with self._send_lock:
            if self._lane_occupancy() >= self.cfg.send_queue_max:
                return None
            self._sends_queued += 1
        handle = _SendHandle(dispatched_at=time.monotonic())
        rpc_done = threading.Event()
        state = {"finished": False, "abandoned": False}   # the abandon handshake, decided under _send_lock
        offer_id = str(getattr(env, "offer_id", pend.offer_id))

        def rpc() -> None:
            registered = False
            try:
                with self._fence_lock:
                    reason = self._fence(slot, pend)
                    if not reason:
                        # The decision to send is made under the fence; the
                        # bytes leave under the transport's own latency.
                        with self._send_lock:
                            self._rpc_inflight[offer_id] = {"pend": pend, "cancel_requested": False}
                        registered = True
                        started = time.monotonic()
                if reason:
                    handle.fence_reason = reason
                    if self.grant_citations is not None:  # update_guards hook: never sent, grants stay citable
                        self.grant_citations.release(offer_id)
                    self._settle_send(slot, pend, handle, "stale" if reason == "stale" else "cancelled", 0.0, 0.0, 0)
                    self._bump({"stale": "send_cancelled_stale", "incarnation": "send_cancelled_incarnation",
                                "hydrate": "send_cancelled_hydrate", "sealed": "send_cancelled_sealed",
                                "terminal_timeout": "send_cancelled_terminal_timeout"}[reason])
                    return
                refusal_text = ""
                try:
                    self.transport.send(env, packets)
                    outcome = "accepted"
                except Exception as exc:  # noqa: BLE001
                    refusal_text = str(exc)
                    if _is_sealed_refusal(exc):
                        outcome = "sealed"
                    else:
                        outcome = "refused" if _is_refusal(exc) else "uncertain"
                if self.grant_citations is not None:  # update_guards hook: a refused offer gives its grants back unless expired/reused
                    grant_unusable = any(
                        tok in refusal_text
                        for tok in ("guard_retry_grant_record_absent", "guard_retry_grant_too_old", "guard_grant_reused")
                    )
                    if outcome in ("refused", "sealed") and not grant_unusable:
                        self.grant_citations.release(offer_id)
                    else:
                        self.grant_citations.confirm(offer_id)
                finished = time.monotonic()
                self._settle_send(slot, pend, handle, outcome, finished - handle.dispatched_at, finished - started, nbytes)
                if outcome == "uncertain" and getattr(self, "_offer_resend_hold_s", 0.0) > 0.0:
                    self._keep_unacknowledged(slot, pend, handle, env, packets, nbytes)   # sealed quorum_hold_s only
            finally:
                with self._send_lock:
                    if registered:
                        self._rpc_inflight.pop(offer_id, None)
                    state["finished"] = True
                    if state["abandoned"]:            # the lane gave up on us earlier: our live count ends here
                        self._sends_abandoned_live -= 1
                rpc_done.set()

        def lane() -> None:
            self._send_slots.acquire()
            with self._send_lock:
                self._sends_queued -= 1
                self._sends_inflight += 1
            released = False
            cancel_offer = None
            try:
                try:
                    _mesh_threads.Thread(target=rpc, name="trunk-learner-send", daemon=True).start()
                except Exception:  # noqa: BLE001 - thread exhaustion: refused locally, the window is kept
                    handle.fence_reason = "dispatch"
                    self._settle_send(slot, pend, handle, "cancelled", 0.0, 0.0, 0)
                    self._bump("send_dispatch_failures")
                    return
                if not rpc_done.wait(self._send_deadline_s(nbytes)):
                    # Bounded permit hold: the RPC thread keeps running (the
                    # transport's own retry ladder bounds it) but no longer
                    # holds a permit; it still counts against the lane and
                    # its verdict settles the pending later. The occupancy
                    # moves from uploading to abandoned in ONE step and the
                    # permit is released BEFORE any cancel request.
                    with self._send_lock:
                        abandon = not state["finished"]
                        if abandon:
                            state["abandoned"] = True
                            self._sends_abandoned_live += 1
                            self._sends_inflight -= 1
                            released = True
                    if abandon:
                        self._send_slots.release()
                        self._bump("send_abandoned")
                        cancel_offer = offer_id
            finally:
                if not released:
                    with self._send_lock:
                        self._sends_inflight -= 1
                    self._send_slots.release()
                handle.done.set()
            if cancel_offer is not None:
                self._request_cancel(cancel_offer)      # never on a thread that holds a permit

        try:
            _mesh_threads.Thread(target=lane, name="trunk-learner-lane", daemon=True).start()
        except Exception:  # noqa: BLE001 - thread exhaustion: the lane counts stay balanced, the window is kept
            with self._send_lock:
                self._sends_queued -= 1
            self._bump("send_dispatch_failures")
            return None
        return handle

    def set_owner_offer_resend(self, hold_s: float) -> None:
        """Sealed ``legacy_trunk_home.quorum_hold_s`` (the caller passes the sealed value; never an environment
        variable; never called when the key is absent). The home holds a round that met its cohort for its
        owners' offers for that long, so an OWNER's offer that no relay acknowledged (the relay in front of
        the fragment's home was away for longer than the transport's own attempts) is kept and the SAME
        envelope, with the same offer id and signature, is sent again while the fragment stays at the offer's
        version. Bounds: the module constants ``OWNER_OFFER_RESEND_*``. 0 = off (the default)."""
        hold_s = float(hold_s)
        if not math.isfinite(hold_s) or hold_s < 0.0:
            raise ValueError("owner offer re-send hold must be a finite, non-negative number of seconds")
        self._offer_resend_hold_s = hold_s

    def _keep_unacknowledged(self, slot: _Slot, pend: _Pending, handle: _SendHandle, env, packets, nbytes: int) -> None:
        """RPC thread, after a send that ended without any relay's acknowledgement (sealed hold only)."""
        if not self.is_owner or pend.terminal_deadline is not None:
            return
        now = time.monotonic()
        entry = {"pend": pend, "handle": handle, "env": env, "packets": packets, "nbytes": int(nbytes), "sent": 0,
                 "deadline": now + self._offer_resend_hold_s, "next_at": now + OWNER_OFFER_RESEND_PAUSE_S}
        with self._send_lock:
            self._unacked[slot.fragment_id] = entry         # one per fragment: a newer offer replaces an older one
            worker = self._resend_thread
            if worker is None or not worker.is_alive():
                worker = _mesh_threads.Thread(target=self._run_resends, name="trunk-learner-resend", daemon=True)
                self._resend_thread = worker
                try:
                    worker.start()
                except Exception:  # noqa: BLE001 - thread exhaustion: nothing is kept, as without the key
                    self._resend_thread = None
                    self._unacked.pop(slot.fragment_id, None)
                    self._bump("send_dispatch_failures")
                    return
        self._bump("owner_offers_kept")
        logger.info("trunk learner: owner offer %s f=%d v=%d was not acknowledged; kept to send again for at most %.0f s",
                    pend.offer_id, slot.fragment_id, int(pend.version), self._offer_resend_hold_s)

    def _forget_unacknowledged(self, fragment_id: int, entry: dict, counter: str) -> None:
        with self._send_lock:
            if self._unacked.get(fragment_id) is entry:
                del self._unacked[fragment_id]
        self._bump(counter)

    def _run_resends(self) -> None:
        """The single re-send worker: the kept offer that is due first, one at a time. It sleeps until that
        offer is due (never spins), and ends when nothing is kept or the learner stops."""
        while True:
            with self._send_lock:
                if not self._unacked or self._stop.is_set():
                    self._unacked.clear()                   # a stopped learner keeps nothing
                    if self._resend_thread is threading.current_thread():
                        self._resend_thread = None
                    return
                fragment_id, entry = min(self._unacked.items(), key=lambda kv: kv[1]["next_at"])
            wait_s = entry["next_at"] - time.monotonic()
            if wait_s > 0.0:
                self._stop.wait(min(wait_s, 1.0))
                continue
            try:
                self._resend_one(fragment_id, entry)
            except Exception:  # noqa: BLE001 - the worker never spins on a broken entry
                self._forget_unacknowledged(fragment_id, entry, "worker_exceptions")

    def _resend_one(self, fragment_id: int, entry: dict) -> None:
        """One re-send of one kept offer. Every path either forgets the entry or moves its next time forward."""
        slot = self._slots[fragment_id]
        pend = entry["pend"]
        offer_id = str(getattr(entry["env"], "offer_id", pend.offer_id))
        if not self.is_owner:
            return self._forget_unacknowledged(fragment_id, entry, "owner_offer_resend_dropped_role")
        if time.monotonic() >= entry["deadline"]:
            return self._forget_unacknowledged(fragment_id, entry, "owner_offer_resend_dropped_hold_elapsed")
        if entry["sent"] >= OWNER_OFFER_RESEND_MAX:
            return self._forget_unacknowledged(fragment_id, entry, "owner_offer_resend_dropped_max")
        if not self._send_slots.acquire(blocking=False):
            entry["next_at"] = time.monotonic() + OWNER_OFFER_RESEND_PERMIT_WAIT_S   # the uplink is busy with new offers
            return
        with self._send_lock:
            self._sends_inflight += 1
        registered = False
        try:
            with self._fence_lock:
                # The same fence as a first send (pending identity, incarnation, hydrate, seal), and the
                # fragment must still be at the version the offer was built for.
                reason = self._fence(slot, pend)
                if not reason:
                    with slot.lock:
                        if int(slot.version) != int(pend.version):
                            reason = "version"
                if not reason:
                    with self._send_lock:
                        self._rpc_inflight[offer_id] = {"pend": pend, "cancel_requested": False}
                    registered = True
            if reason:
                # acknowledged through a record, or the round closed without it, or a hydrate / a seal
                return self._forget_unacknowledged(fragment_id, entry, "owner_offer_resend_dropped_moved_on")
            entry["sent"] += 1
            self._bump("owner_offer_resends")
            started = time.monotonic()
            try:
                self.transport.send(entry["env"], entry["packets"])
            except Exception as exc:  # noqa: BLE001
                if _is_refusal(exc) or _is_sealed_refusal(exc):
                    # A relay answered and will not take it (the home moved on, a seal): nothing more to
                    # send. The pending stays as it is and the next record settles it, as without the key
                    # (a refusal now does not prove that an earlier attempt never arrived).
                    logger.info("trunk learner: kept owner offer %s f=%d v=%d refused at re-send %d (%s); dropped",
                                offer_id, fragment_id, int(pend.version), entry["sent"], getattr(exc, "reason", exc))
                    return self._forget_unacknowledged(fragment_id, entry, "owner_offer_resend_refused")
                entry["next_at"] = time.monotonic() + OWNER_OFFER_RESEND_PAUSE_S
                return
            took = time.monotonic() - started
            self._settle_send(slot, pend, entry["handle"], "accepted", took, took, entry["nbytes"])
            self._forget_unacknowledged(fragment_id, entry, "owner_offer_resends_acknowledged")
            logger.info("trunk learner: kept owner offer %s f=%d v=%d acknowledged at re-send %d",
                        offer_id, fragment_id, int(pend.version), entry["sent"])
        finally:
            with self._send_lock:
                if registered:
                    self._rpc_inflight.pop(offer_id, None)
                self._sends_inflight -= 1
            self._send_slots.release()

    def _grow_streak(self, slot: _Slot) -> None:
        """Under ``slot.lock``: one more consecutive deadline miss; enter the
        uplink throttle at the threshold (logged once per streak)."""
        slot.deadline_streak += 1
        n = self.cfg.uplink_throttle_after
        if n > 0 and slot.deadline_streak == n:
            slot.throttled_since = self._clock()
            self._bump("uplink_throttle_entries")
            _log_event("trunk_UPLINK_THROTTLED", {
                "fragment": slot.fragment_id, "streak": slot.deadline_streak, "version": slot.version,
                "send_deadline_s": self.cfg.send_deadline_s, "send_s_last": slot.send_s_last, "node": self.node_id,
            })

    def _settle_send(self, slot: _Slot, pend: _Pending, handle: _SendHandle, outcome: str,
                     total_s: float, upload_s: float, nbytes: int) -> None:
        """The lane's verdict for one send (RPC thread after ``transport.send``
        returned or raised; lane helper for a fenced cancel), under
        ``slot.lock``: publish the outcome for the offer worker, uplink
        telemetry, the deadline streak (dispatch -> verdict within the
        deadline ends it and the throttle; beyond it is a miss unless the
        waiter already counted it) and, when the offer worker had already
        committed the debit as UNCERTAIN and the verdict is "definitely
        unsent", the revert."""
        fenced = outcome in ("stale", "cancelled")
        mbps = nbytes * 8.0 / (upload_s * 1e6) if upload_s > 0.0 else 0.0
        if not fenced:
            with self._mlock:
                self._m["send_s_last"] = total_s
                self._m["send_s_max"] = max(self._m.get("send_s_max", 0.0), total_s)
                self._m["send_mbps_last"] = mbps
        counted = False
        with slot.lock:
            handle.outcome = outcome
            handle.settled = True
            if not fenced:
                slot.send_s_last = total_s
                if self.cfg.p1_partial:
                    beta = self.cfg.step_s_ema_beta
                    slot.send_s_ema = (1.0 - beta) * slot.send_s_ema + beta * total_s
                if total_s <= self._send_deadline_s(nbytes):
                    if self._slot_throttled(slot):
                        self._bump("uplink_throttle_recoveries")
                        _log_event("trunk_UPLINK_RECOVERED", {
                            "fragment": slot.fragment_id, "streak": slot.deadline_streak, "version": slot.version,
                            "send_s": total_s, "send_mbps": mbps, "node": self.node_id,
                        })
                    slot.deadline_streak = 0
                    slot.throttled_since = None
                elif not handle.deadline_counted:
                    handle.deadline_counted = True
                    self._grow_streak(slot)
                    counted = True
            if outcome == "accepted":
                with self._inc_lock:
                    moved = self._incarnation != pend.incarnation or pend.fragment_generation != slot.fragment_generation
                if moved:
                    self._bump("accepted_after_bump")
                if slot.pending is pend and not moved:
                    # the relay has it: absent from a record it is LATE (the
                    # design identity s*e0 + g), never "unsent"
                    pend.uncertain = False
                    pend.pre_debit = None
                    if pend.terminal_deadline is not None:
                        pend.terminal_prescale = None
                elif moved:
                    # Fenced before a hydrate bump, landed after it: the box
                    # holds no accounting for this envelope any more (e was
                    # zeroed, the pending dropped); the home must fence it
                    # by incarnation. Counted and alarmed.
                    self._bump("orphan_sends_after_bump")
                    _log_event("trunk_ORPHAN_SEND", {
                        "fragment": slot.fragment_id, "offer_id": pend.offer_id, "incarnation": pend.incarnation,
                        "current_incarnation": self.incarnation, "version": pend.version, "node": self.node_id,
                    })
            if (handle.committed_uncertain and slot.pending is pend and pend.encoded and pend.uncertain
                    and outcome in ("refused", "sealed", "cancelled")):
                if self._pre_migration(slot, pend):
                    # A late refusal callback for a pre-migration offer must
                    # not restore its discarded (phantom) debit into ``e``.
                    self._bump("migration_fenced_dispositions")
                    self._settle_pending(slot, pend)
                    return
                # Definitely unsent after an UNCERTAIN commit: the window goes
                # back to theta (refused, re-captured); the dispatch's decay
                # stands (once per dispatched offer, see the module docstring).
                self._undo_debit(slot, pend, reason="transport" if outcome == "refused" else ((handle.fence_reason or outcome) if pend.terminal_deadline is not None else outcome))
                self._bump("send_refused_late")
                self._ops.note_send_refused(slot.fragment_id, outcome)
                if outcome == "sealed":
                    slot.sealed = True
                    self._drop_unsent(slot, pend, pub=None, counter="sealed_refusals")
        if counted:
            self._bump("send_deadline_exceeded")

    def _commit_send(self, slot: _Slot, pend: _Pending, pub: torch.Tensor, handle: _SendHandle, *,
                     count_miss: bool) -> None:
        """Offer worker, after its wait: under the lock take the lane's
        verdict when it is in (``handle.settled``), else commit as UNCERTAIN
        (the record settles it; a later definite verdict reverts it), and
        re-validate the slot -- unless the record path already committed
        (deferred commit) or settled the pending (a record, a hydrate)."""
        uncertain = False
        with slot.lock:
            outcome = handle.outcome if handle.settled else "uncertain"
            if outcome == "uncertain":
                handle.committed_uncertain = True
                if count_miss and not handle.deadline_counted:
                    handle.deadline_counted = True
                    self._grow_streak(slot)
                    uncertain = True
            if slot.pending is not pend or slot.hydrating:
                return                              # settled elsewhere (record, hydrate, seal)
            if pend.encoded:
                return                              # committed by the record path (deferred commit)
            if self._pre_migration(slot, pend):
                # An old-generation retry landing after the migration: never
                # debited, never banked (the window is phantom work).
                self._bump("migration_fenced_dispositions")
                self._settle_pending(slot, pend)
                return
            if slot.pub is not pub:
                self._drop_unsent(slot, pend, pub=pub, counter="pub_moved_drops")
                return
            if outcome == "sealed":
                slot.sealed = True
                self._drop_unsent(slot, pend, pub=None, counter="sealed_refusals")
                return
            if outcome in ("refused", "stale", "cancelled"):
                self._await_pending_fold(slot)
                if pend.terminal_prescale is not None and outcome in ("stale", "cancelled"):
                    slot.e.copy_(pend.terminal_prescale)
                    pend.terminal_prescale = None
                pend.refused = True                 # window kept: re-capture or bank
                pend.refused_reason = (handle.fence_reason or "incarnation") if outcome == "cancelled" else "transport"
                pend.inflight = False
                pend.debit = None
                self._bump("send_refused")
                self._ops.note_send_refused(slot.fragment_id, pend.refused_reason or outcome)
                return
            self._await_pending_fold(slot)
            if outcome == "uncertain" and not handle.settled:
                # deadline, RPC still on the wire: keep the post-scale
                # residual so a later "definitely unsent" verdict restores
                # it bit for bit (an RPC that already returned "uncertain"
                # can never refuse later: no copy)
                pend.pre_debit = slot.e.clone()
                self._bump("uncertain_copies_taken")
            self._apply_debit(slot, pend)
            pend.uncertain = outcome == "uncertain"   # after the commit: un-debit-able until a verdict or a record
        if uncertain:
            self._bump("send_deadline_exceeded")
        if outcome == "uncertain":
            self._bump("send_uncertain")

    @torch.no_grad()
    def _apply_prescale(self, slot: _Slot, pend: _Pending, d: "_Debit") -> None:
        """Under ``slot.lock``, when the offer is handed to the lane: the
        per-class pre-scale (``ef_beta`` x leak) and the events it implies.
        Applied exactly once per dispatched offer, never reverted."""
        self._await_pending_fold(slot)
        layout = slot.layout
        e_named = layout.named(slot.e)
        for fired in d.leak_fires.values():
            if fired:
                self._bump("leak_events")
        if any(d.forced.values()):
            self._bump("full_density_debt_offers")
        decayed = False
        for cls_name, scale in d.pre_scale.items():
            if scale != 1.0:
                for key in layout.keys_of_class(cls_name):
                    e_named[key].mul_(scale)
                decayed = True
        if decayed:
            self._bump("decays_applied")
        pend.pre_scale = dict(d.pre_scale)

    @torch.no_grad()
    def _apply_debit(self, slot: _Slot, pend: _Pending) -> None:
        """Under ``slot.lock``, exactly once per built offer: exact
        conservation with the ROUND-TRIP decode of the bytes sent (what the
        syncer merges), ``e += g - deq(fresh) - deq(debt)`` (the pre-scale
        was applied at the dispatch), committed atomically with ``encoded``.
        The boundary snapshot stays on the pending (it is ``window_base``
        anyway) so an UNCERTAIN commit can be un-debited."""
        d = pend.debit
        if d is None:
            raise TrunkLearnerError(f"fragment {slot.fragment_id}: commit without a built debit")
        self._await_pending_fold(slot)
        cfg = self.cfg
        layout = slot.layout
        e_named = layout.named(slot.e)
        for key in layout.key_order:
            e_named[key].add_(d.deltas[key]).sub_(d.fresh_rt[key]).sub_(d.debt_rt[key])
        if self._carrying(slot):
            # I6: the debit and disposition share this once-only token commit.
            slot.carried_steps -= d.carried_steps
            slot.carried_tokens -= d.carried_tokens
            pend.consumed_steps, pend.consumed_tokens = d.carried_steps, d.carried_tokens
            pend.envelope_steps, pend.envelope_tokens = d.envelope_steps, d.envelope_tokens
            pend.clamped_tokens = d.clamped_tokens
            if d.clamped_tokens:
                self._ledger_tokens(slot, d.clamped_tokens, clamped=True)
        if self.cfg.terminal_drain and not slot.layout.router and not self._carrying(slot):
            pend.envelope_steps, pend.envelope_tokens = d.envelope_steps, d.envelope_tokens
        pend.per_class = d.per_class
        pend.uncertain = False
        pend.encoded = True
        pend.refused = False
        pend.refused_reason = ""
        pend.debit = None
        pend.sent_at = self._clock()
        if self._first_offer_at is None:
            self._first_offer_at = pend.sent_at
        g_norm = math.sqrt(sum(v * v for v in d.raw_norms.values()))
        slot.last_g_norm = g_norm
        slot.last_e_norm = float(slot.e.norm())
        for cls_name in d.per_class:
            g_cls = d.raw_norms.get(LANE_OF_CLASS[cls_name], 0.0)
            e_cls = d.e_norms.get(cls_name, 0.0)
            over = cfg.debt_leak_threshold > 0.0 and g_cls > 0.0 and e_cls / g_cls > cfg.debt_leak_threshold
            slot.leak_streak_by_class[cls_name] = slot.leak_streak_by_class.get(cls_name, 0) + 1 if over else 0
        slot.offers += 1
        self._bump("offers_sent")
        self._ops.note_sent()
        self._bump("bytes_sent", d.nbytes)

    @torch.no_grad()
    def _undo_debit(self, slot: _Slot, pend: _Pending, *, reason: str) -> None:
        """Under ``slot.lock``: undo an UNCERTAIN commit whose send turned out
        definitely unsent: restore the post-scale residual kept at the
        commit (``pre_debit``, bit-exact; ``e`` has no other writer while
        the pending is live). The dispatch's pre-scale stands. The pending
        is refused again, snapshot kept: re-captured at the next boundary
        or banked by a record. The leak streak bookkeeping of the commit is
        left as is. Without the copy (cannot happen) the arithmetic undo
        ``e -= g - deq(fresh) - deq(debt)`` is exact up to fp32 rounding."""
        self._await_pending_fold(slot)
        layout = slot.layout
        e_flat = slot.e
        if pend.pre_debit is not None:
            e_flat.copy_(pend.pre_debit)
            pend.pre_debit = None
        else:
            self._bump("undo_without_copy")
            for pc in pend.per_class.values():
                idx = torch.cat([pc.fresh_idx, pc.debt_idx])
                vals = torch.cat([pc.fresh_vals, pc.debt_vals])
                if idx.numel():
                    e_flat.index_add_(0, idx, vals)
            snapshot = pend.snapshot
            if snapshot is not None:
                e_named = layout.named(e_flat)
                pub_named = layout.named(slot.pub)
                for key in layout.key_order:
                    e_named[key].sub_(snapshot[key].float().sub(pub_named[key].float()))
        if reason in ("terminal_timeout", "sealed", "hydrate", "incarnation") and pend.terminal_prescale is not None:
            e_flat.copy_(pend.terminal_prescale)
            pend.terminal_prescale = None
        if self._carrying(slot):
            slot.carried_steps += pend.consumed_steps
            slot.carried_tokens += pend.consumed_tokens
            if pend.clamped_tokens:
                self._ledger_tokens(slot, -pend.clamped_tokens, clamped=True)
            pend.consumed_steps = pend.consumed_tokens = pend.clamped_tokens = 0
            pend.envelope_steps = pend.envelope_tokens = 0
        pend.per_class = {}
        pend.uncertain = False
        pend.encoded = False
        pend.refused = True
        pend.refused_reason = reason
        pend.inflight = False
        pend.sent_at = None
        slot.last_e_norm = float(e_flat.norm())

    @torch.no_grad()
    def _build_offer(self, slot: _Slot, pend: _Pending, job: _EncodeJob, pub: torch.Tensor, e_live: torch.Tensor,
                     *, pre_scale: Mapping[str, float], forced: Mapping[str, bool], term: int, carried_pair: tuple[int, int] | None = None):
        """Pure function of its inputs (no state mutation): encoder run,
        CSRC frames, ROUND-TRIP decode of those frames (the debit vectors and
        the per-class sparse re-credit vectors), lanes, envelope. Returns None
        for a non-finite window. ``e_live`` is only read; ``pre_scale`` and
        ``forced`` are per class. Supply ``carried_pair`` from a locked snapshot,
        or hold ``slot.lock`` when omitting it."""
        cfg = self.cfg
        if slot.layout.router:
            layout = slot.layout
            value = layout.flatten(job.snapshot, dtype=router_avg.wire_dtype_of(layout), device="cpu")
            env_args = dict(run_epoch=self.run_epoch, term=term, fragment_id=slot.fragment_id,
                            version=pend.version, node_id=self.node_id, incarnation=pend.incarnation,
                            offer_id=pend.offer_id)
            blob = router_avg.encode(value, **env_args, keys=list(layout.key_order))
            lane = self._lane_packet_cls(cls="router_avg", g_norm=float(value.float().norm()), e_norm=0.,
                                         fresh_cid=_cid_of(blob), debt_cid="", fresh_bytes=len(blob), debt_bytes=0)
            steps = min(job.c_steps, cfg.H)
            # The base is the CAPTURE-time (version, digest) pair: a record applied
            # between capture and build moves slot.digest, and the home judges a
            # one-version-old snapshot against its previous digest (the lag rule).
            router_kwargs = dict(c_steps=steps, c_tokens=max(1, int(job.c_tokens * steps / max(1, job.c_steps))))
            if self.grant_citations is not None:  # update_guards hook: cite completed grants, clamp the claim
                from mesh.guards.grant_citation import cited_envelope_fields
                router_kwargs.update(cited_envelope_fields(
                    self.grant_citations, slot.fragment_id, offer_id=pend.offer_id,
                    claimed_tokens=router_kwargs["c_tokens"], claimed_steps=router_kwargs["c_steps"]))
            env = self._envelope_cls(**env_args, **router_kwargs,
                base_digest=pend.base_digest or slot.digest, lanes=(lane,), step_s=self.step_s_ema(),
                fragment_generation=pend.fragment_generation,
                nominal_tokens_per_step=job.nominal_tokens_per_step, nominal_sequence=job.step)
            zero = {k: torch.zeros_like(v, dtype=torch.float32) for k, v in job.snapshot.items()}
            return env, {("router_avg", "fresh"): blob}, zero, zero, zero, {}, {}, {}
        if cfg.density_policy:
            policy = job.density_policy
            if policy is None or policy.effective_version > pend.version:
                raise TrunkLearnerError('capture has no committed density policy')
            cfg = dataclasses.replace(cfg, density_schedule=((0, policy.rda),), sensitive_density=policy.avg)
        layout = slot.layout
        pub_named = layout.named(pub)
        e_named = layout.named(e_live)
        # the debt lane is offered from the per-class scaled residual; a
        # scale of 1 everywhere reads the live views (the encoder never writes)
        scales = {c: pre_scale.get(c, 1.0) * cfg.debt_offer_scale for c in CLASSES}
        if all(v == 1.0 for v in scales.values()):
            debts = e_named
        else:
            debts = {k: e_named[k].mul(scales[layout.class_of(k)]) for k in layout.key_order}
        zero = torch.zeros((), dtype=torch.float32, device=self.device)
        # The encoder requires momentum buffers for its alignment telemetry;
        # the box holds none (outer memory lives on the syncer, and no
        # momentum lane exists on the wire).
        momentum = {k: zero.expand(v.shape) for k, v in e_named.items()}
        densities = cfg.densities_at(job.schedule_step)
        enc = _encode_fragment_lanes(
            parameters=job.snapshot,
            fragment_views=layout.shim_views(),
            sensitive_names=layout.sensitive_keys,
            references=pub_named,
            debts=debts,
            momentum_buffers=momentum,
            boundary_index=pend.version + 1,
            config=self._csrda_config(job.schedule_step, force_full_debt=False, cfg=cfg),
        )
        raw_norms = {lane: float(t) for lane, t in enc.raw_norms.items()}
        if not all(math.isfinite(v) for v in raw_norms.values()):
            return None
        lanes = []
        packets: dict[tuple[str, str], bytes] = {}
        per_class: dict[str, _PendingClass] = {}
        fresh_rt: dict[str, torch.Tensor] = {}
        debt_rt: dict[str, torch.Tensor] = {}
        e_norms: dict[str, float] = {}
        mismatches = 0
        for cls_name in CLASSES:
            keys = layout.keys_of_class(cls_name)
            if not keys:
                continue
            lane = LANE_OF_CLASS[cls_name]
            summary = self._summary(enc, lane, keys)
            fresh_bytes = self._csrc(slot, enc, keys, cls_name, summary, debt=False, version=pend.version)
            cls_forced = bool(forced.get(cls_name)) and lane in enc.debt_offer_scales
            if cls_forced:
                # Debt-age forcing for THIS class: the same (capped) residual
                # at a denser top-k, at the class view's own hq4 geometry
                # (value_bits / geometry hash unchanged: admissible), the
                # fresh lane untouched.
                override = {}
                scale = enc.debt_offer_scales[lane]
                density_forced = cfg.forced_debt_density(job.schedule_step, cls_name)
                for key in keys:
                    key_density = (1.0 if key.split('::', 1)[0] in cfg.csrda.dense_sensitive_names
                                   else density_forced)
                    override[key] = _encode_block_packet(
                        debts[key].float().mul(scale), density=key_density, block_size=cfg.block_size,
                        value_bits=cfg.value_bits,
                    )
                debt_bytes = self._csrc(slot, enc, keys, cls_name, summary, debt=True, version=pend.version,
                                        packets_override=override)
            else:
                debt_bytes = self._csrc(slot, enc, keys, cls_name, summary, debt=True, version=pend.version)
            # Round trip: debit exactly what the syncer will decode and scale.
            g_norm = raw_norms.get(lane, 0.0)
            fresh_dec = decode_frame(fresh_bytes, layout, keys,
                                     unit_scale=g_norm if cls_name == CLASS_RDA else None, device=self.device)
            debt_dec = decode_frame(debt_bytes, layout, keys, unit_scale=None, device=self.device)
            fresh_idx, fresh_vals, debt_idx, debt_vals = [], [], [], []
            e_sq = 0.0
            for key in keys:
                off = layout.offsets[layout.key_order.index(key)]
                fresh_rt[key] = fresh_dec[key]
                debt_rt[key] = debt_dec[key]
                # the encoder's reconstruction is pinned bit-identical to the
                # wire decode; count (never trust) any divergence (a forced
                # class is re-encoded, so only fresh is compared then)
                if not torch.equal(fresh_dec[key], enc.local_fresh_transmitted[key]) or (
                    not cls_forced and not torch.equal(debt_dec[key], enc.local_debt_transmitted[key])
                ):
                    mismatches += 1
                i, v = _sparse_of(fresh_dec[key], off)
                fresh_idx.append(i)
                fresh_vals.append(v)
                i, v = _sparse_of(debt_dec[key], off)
                debt_idx.append(i)
                debt_vals.append(v)
                e_next = (
                    e_named[key].float().mul(pre_scale.get(cls_name, 1.0)).add_(enc.deltas[key])
                    .sub_(fresh_dec[key]).sub_(debt_dec[key])
                )
                e_sq += float(e_next.square().sum())
            e_norms[cls_name] = math.sqrt(e_sq)
            fresh_idx_t, fresh_vals_t = torch.cat(fresh_idx), torch.cat(fresh_vals)
            debt_idx_t, debt_vals_t = torch.cat(debt_idx), torch.cat(debt_vals)
            per_class[cls_name] = _PendingClass(
                fresh_idx=fresh_idx_t, fresh_vals=fresh_vals_t, debt_idx=debt_idx_t, debt_vals=debt_vals_t,
                fresh_norm=float(fresh_vals_t.norm()), debt_norm=float(debt_vals_t.norm()),
            )
            fresh_cid = _cid_of(fresh_bytes)
            debt_cid = _cid_of(debt_bytes) if debt_bytes else ""
            packets[(cls_name, "fresh")] = fresh_bytes
            if debt_bytes:
                packets[(cls_name, "debt")] = debt_bytes
            lane_kwargs = dict(
                cls=cls_name, g_norm=g_norm, e_norm=e_norms[cls_name],
                fresh_cid=fresh_cid, debt_cid=debt_cid, fresh_bytes=len(fresh_bytes), debt_bytes=len(debt_bytes),
            )
            # per-class density on the lane (S1a field): the syncer stages r0
            # per class from the density actually used, not the envelope's
            lane_declared = getattr(self._lane_packet_cls, "__dataclass_fields__", None)
            if lane_declared is None or "density" in lane_declared:
                lane_kwargs["density"] = float(densities[cls_name])
            lanes.append(self._lane_packet_cls(**lane_kwargs))
        # Every class the fragment holds is on the wire, every window: a
        # zero window is a zero packet with g_norm 0, never an absent lane.
        expected = {c for c in CLASSES if layout.keys_of_class(c)}
        if {lane.cls for lane in lanes} != expected:
            raise TrunkLearnerError(
                f"fragment {slot.fragment_id}: lanes {sorted(x.cls for x in lanes)} != {sorted(expected)}"
            )
        env_steps, env_tokens = int(job.c_steps), int(job.c_tokens)
        if self._carrying(slot):
            if carried_pair is None:
                carried_pair = (slot.carried_steps, slot.carried_tokens)
            env_steps += carried_pair[0]
            env_tokens += carried_pair[1]
            bound = cfg.H + cfg.tau + cfg.slack_steps
            if env_steps > bound:
                env_tokens = env_tokens * bound // env_steps
                env_steps = bound
        env_kwargs = dict(
            run_epoch=self.run_epoch, term=int(term), fragment_id=slot.fragment_id, version=pend.version,
            node_id=self.node_id, incarnation=pend.incarnation, offer_id=pend.offer_id,
            c_tokens=env_tokens, c_steps=env_steps, base_digest=slot.digest,
            lanes=tuple(sorted(lanes, key=lambda lane: lane.cls)),
        )
        if cfg.density_policy:
            env_kwargs['density_epoch'] = job.density_policy.epoch
        if cfg.fragment_hydrate:
            env_kwargs['fragment_generation'] = pend.fragment_generation
        if cfg.declare_nominal:
            env_kwargs['nominal_tokens_per_step'] = job.nominal_tokens_per_step
            env_kwargs['nominal_sequence'] = job.step
        # step_s (this box's EMA of wall time per step) and density (the
        # fresh density used at this boundary; the wire carries ONE value:
        # the rda class's, which equals avg's unless sensitive_density is
        # pinned -- then metrics carry the per-class truth): sent once the
        # wire declares the fields (S1a), omitted until then.
        declared = getattr(self._envelope_cls, "__dataclass_fields__", None)
        for name, value in (("step_s", self.step_s_ema()), ("density", float(densities[CLASS_RDA]))):
            if declared is None or name in declared:
                env_kwargs[name] = value
        if self._pacing_report and (declared is None or "pacing" in declared):
            env_kwargs["pacing"] = self._pacing_report
        if self.grant_citations is not None:  # update_guards hook: cite completed grants, clamp the claim
            from mesh.guards.grant_citation import cited_envelope_fields
            env_kwargs.update(cited_envelope_fields(
                self.grant_citations, slot.fragment_id, offer_id=pend.offer_id,
                claimed_tokens=env_tokens, claimed_steps=env_steps))
        if getattr(self, "state_commitment_fn", None) is not None:  # sealed spot_state_commitment hook: 64 hex characters naming the learner's state at the start of this window (mesh/guards/spot_commit.py)
            env_kwargs["state_root"] = str(self.state_commitment_fn(slot.fragment_id, pend))
        if getattr(self, "data_span_fn", None) is not None:  # sealed spot_data_span hook: the batches this window trained on, inside what the learner signs (mesh/guards/spot_span.py)
            env_kwargs.update(self.data_span_fn(slot.fragment_id, job, pend, c_steps=env_kwargs["c_steps"], c_tokens=env_kwargs["c_tokens"]))
        env = self._envelope_cls(**env_kwargs)
        self._last_densities = dict(densities)
        if mismatches:
            self._bump("roundtrip_mismatches", mismatches)
        return env, packets, enc.deltas, fresh_rt, debt_rt, per_class, raw_norms, e_norms

    def _summary(self, enc, lane: str, keys: Sequence[str]) -> np.ndarray:
        """Production summary layout: slot 0 = this class's raw window norm,
        slot 1 = its sparse (transmitted) norm, slots 2-7 = alignment cosines
        (normal then sensitive), sanitized. For ``rda`` slot 0 is NORMATIVE
        (unit-direction packets scale by it); for ``avg`` it is telemetry."""
        zero = torch.zeros((), dtype=torch.float32)
        summary = np.zeros(8, dtype=np.float32)
        summary[0] = float(enc.raw_norms.get(lane, zero))
        if lane == "normal":
            summary[1] = float(enc.normal_sparse_norm)
        else:
            summary[1] = math.sqrt(
                sum(float(enc.fresh_packets[k].reconstruction.float().square().sum()) for k in keys)
            )
        for lane_index, lane_name in enumerate(("normal", "sensitive")):
            alignment = enc.local_alignment.get(lane_name, {})
            for offset, name in enumerate(("raw_momentum_cos", "raw_debt_cos", "debt_momentum_cos")):
                summary[2 + 3 * lane_index + offset] = float(alignment.get(name, zero))
        summary[2:] = np.nan_to_num(summary[2:], nan=0.0, posinf=0.0, neginf=0.0)
        return summary

    def _csrc(self, slot: _Slot, enc, keys: Sequence[str], cls_name: str, summary: np.ndarray, *, debt: bool,
              version: int, packets_override: Mapping[str, _BlockPacket] | None = None,
              value_bits: int | None = None) -> bytes:
        cfg = self.cfg
        layout = slot.layout
        source = packets_override if packets_override is not None else (enc.debt_packets if debt else enc.fresh_packets)
        value_bits = int(cfg.value_bits if value_bits is None else value_bits)
        contribution_keys = []
        for key in keys:
            packet = source.get(key)
            if packet is None:
                return b""
            contribution_keys.append(
                wire.ContributionKey(
                    numel=int(packet.numel),
                    n_blocks=int(packet.n_blocks),
                    lane=WIRE_LANE_OF_CLASS[cls_name],
                    fresh=(wire.sorted_packet(_block_packet_to_wire(packet)) if cfg.offer_canonical
                           else _block_packet_to_wire(packet)),
                    debt=None,
                )
            )
        geometry = wire.geometry_hash(
            [(key, int(layout.numels[layout.key_order.index(key)]), WIRE_LANE_OF_CLASS[cls_name]) for key in keys],
            block_size=cfg.block_size,
            value_bits=value_bits,
        )
        semantic = wire.semantic_hash({"encoder": "trunk-learner-v1", "cls": cls_name, "lane": "debt" if debt else "fresh"})
        try:
            ref_hash = int(slot.digest[:16], 16)
        except ValueError:
            ref_hash = 0
        return wire.encode_contribution(
            wire.Contribution(
                fragment_id=int(slot.fragment_id),
                boundary_index=int(version + 1),
                box_id=int(self.node_id),
                geometry_hash=geometry,
                semantic_hash=semantic,
                topology_digest=0,
                ref_hash=ref_hash,
                summary=summary,
                block_size=int(cfg.block_size),
                value_bits=value_bits,
                keys=contribution_keys,
                applied_seq=int(version),
            )
        )

    # --------------------------------------------------------------- records

    def _fetch_budget_bytes(self, slot: _Slot) -> int:
        """The fetch cap of one fragment in bytes (0 = none): ``fetch_budget_pct`` percent of the
        fragment's own absolute (every element at the wire width)."""
        pct = int(self.cfg.fetch_budget_pct)
        if pct <= 0:
            return 0
        esize = torch.empty((), dtype=router_avg.wire_dtype_of(slot.layout)).element_size()
        return pct * int(slot.layout.numel) * int(esize) // 100

    def _fetch_blocked(self, slot: _Slot) -> bool:
        """Under ``slot.lock``: the fragment is inside a fetch cool-down."""
        return self.cfg.fetch_budget_pct > 0 and self._clock() < slot.fetch_blocked_until

    def _note_fetch(self, slot: _Slot, nbytes: int) -> None:
        """Count bytes pulled for a fragment (a record blob, an absolute, a hydrate suffix). The count
        starts again at every staged install, so a catch-up that makes progress never reaches the cap;
        a loop that downloads and installs nothing does, once, and from then on fetches once per
        cool-down (5, 10, 20, 40, 60 minutes at the default) until something installs."""
        budget = self._fetch_budget_bytes(slot)
        if budget <= 0 or nbytes <= 0:
            return
        with slot.lock:
            slot.fetch_bytes += int(nbytes)
            if slot.fetch_bytes <= budget:
                return
            fetched = slot.fetch_bytes
            # The count stays at the cap until an install is staged: after the cool-down ONE more fetch
            # is allowed, and if that installs nothing either, the next cool-down is twice as long.
            slot.fetch_bytes = budget
            slot.fetch_breaches += 1
            cooldown = min(3600.0, float(self.cfg.fetch_cooldown_s) * (2 ** (slot.fetch_breaches - 1)))
            slot.fetch_blocked_until = self._clock() + cooldown
            breaches, version, head, reason = slot.fetch_breaches, slot.version, slot.head_version, slot.hydrate_reason
        self._bump("fetch_budget_exceeded")
        _log_event("trunk_FETCH_BUDGET_EXCEEDED", {
            "fragment": slot.fragment_id, "fetched_bytes": fetched, "budget_bytes": budget,
            "cooldown_s": cooldown, "consecutive": breaches, "version": version, "head_version": head,
            "hydrate_reason": reason, "node": self.node_id,
        })

    def _poll_slot(self, slot: _Slot) -> bool:
        with slot.lock:
            if slot.hydrating or slot.ready is not None or slot.needs_hydrate:
                slot.last_poll_at = self._clock()   # serviced: nothing to fetch behind a staged install / hydrate
                return False
            if self._fetch_blocked(slot):
                slot.last_poll_at = self._clock()   # serviced: this fragment waits out its fetch cool-down
                self._bump("fetch_budget_skips")
                return False
            version, pub, digest = slot.version, slot.pub, slot.digest
            # A seal seen in a hydrate suffix (or the relay's refusal) with the
            # FINAL overwrite not yet installed: the FINAL record sits AT the
            # box's version, so ask one version back (S3: poll_records serves
            # every record with version > since, the head record included).
            since = version - 1 if (slot.sealed and not slot.final_installed and version >= 1) else version
        if (self.cfg.sync_compact_max_chain >= 2 and since == version
                and getattr(self.transport, "dist_fetcher", None) is not None):
            handled = self._poll_compact(slot, version, pub, digest)
            if handled is not None:
                return handled
        try:
            poll = getattr(self.transport, "poll_next_record", self.transport.poll_records)
            records = poll(slot.fragment_id, since)
        except Exception:  # noqa: BLE001
            self._bump("transport_errors")
            return False
        with slot.lock:
            slot.last_poll_at = self._clock()
        self._note_fetch(slot, sum(len(b) for _r, b in records if b))
        nxt = None
        newer = []
        final_here = None
        for record, blob in records:
            rv = int(record.version)
            if rv == version + 1:
                nxt = (record, blob)
            elif rv > version + 1:
                newer.append(rv)
            elif rv == version and _is_final_record(record):
                final_here = record
        if newer and (max(newer) - version) > int(self.cfg.keep_blobs) and final_here is None:
            # Cold join / long absence: the head is beyond retention, so replaying
            # the chain one record per poll would take hours (r3 joiners: 18
            # installs in 15 min against a head of 32). Hydrate from the newest
            # absolute instead, exactly as _check_head does when no record arrives.
            with slot.lock:
                if slot.version == version and not slot.needs_hydrate and not slot.hydrating:
                    self._flag_hydrate(slot, "behind_retention")
            return True
        if nxt is None and final_here is not None:
            # Already at the FINAL version (a hydrate landed on the sealed
            # head): install the FINAL record's overwrite from Pub itself.
            return self._apply_record(slot, final_here, None, expect_version=version - 1, expect_pub=pub,
                                      expect_digest=digest, at_version=True)
        if nxt is None:
            if newer:
                with slot.lock:
                    if slot.version == version:
                        self._flag_hydrate(slot, "retention_gap")
                return True
            with slot.lock:
                slot.polls_since_head += 1
                due = slot.polls_since_head >= max(1, self.cfg.head_check_every_polls)
                if due:
                    slot.polls_since_head = 0
            if due:
                self._check_head(slot)
            return False
        record, blob = nxt
        return self._apply_record(slot, record, blob, expect_version=version, expect_pub=pub, expect_digest=digest)

    # ------------------------------------------------- sealed sync_compact

    def _poll_compact(self, slot: _Slot, version: int, pub: torch.Tensor, digest: str) -> bool | None:
        """One poll of a fragment under sealed sync_compact (the router fragment too: its versions compose
        when the home publishes them as deltas, sealed router_delta; every record's bookkeeping runs in
        order, so the anchor of the install is the one the LAST record gives, as it would be after the
        last of k single installs). Reads the records above the installed
        version WITHOUT blobs. Returns True / False when the poll is done (a chain was installed with one
        composed delta; nothing new; or the fragment is left where it is for now), None when the poll
        goes on as before (one record or one blob to read, a chain no mirror composes, a FINAL record, a
        gap, an earlier term: every case the single-record path already handles)."""
        now = self._clock()
        limit = int(self.cfg.sync_compact_max_chain)
        try:
            items = self.transport.poll_records(slot.fragment_id, version, max_records=limit, include_blobs=False)
        except Exception:  # noqa: BLE001
            self._bump("transport_errors")
            return False
        with slot.lock:
            slot.last_poll_at = now
            slot_term = int(slot.term)
        if not items:
            self._sync_at[slot.fragment_id] = now       # at the newest version: the period counts from here
            with slot.lock:
                slot.polls_since_head += 1
                due = slot.polls_since_head >= max(1, self.cfg.head_check_every_polls)
                if due:
                    slot.polls_since_head = 0
            if due:
                self._check_head(slot)
            return False
        chain, expect, prev = [], version + 1, digest
        for record, _none in sorted(items, key=lambda it: int(it[0].version)):
            if (int(record.version) != expect or _is_final_record(record) or str(record.prev_digest) != prev
                    or int(getattr(record, "run_epoch", self.run_epoch)) != self.run_epoch
                    or int(getattr(record, "term", slot_term)) != slot_term):
                break
            chain.append(record)
            expect, prev = expect + 1, str(record.digest)
        if not chain:
            return None
        newest = int(chain[-1].version)
        if newest > int(self._sync_head.get(slot.fragment_id, -1)):
            self._sync_head[slot.fragment_id] = newest
            with slot.lock:
                slot.last_record_at = now          # the home publishes: not a stall, whatever is installed
        # A chain without a blob (no-op versions only: rounds the home closed without an offer) is never left
        # waiting: nothing is saved by it, and a fragment known to be behind takes no offer of this learner
        # (a hardware run: a learner that started after such versions offered for the first time 26 minutes late).
        has_blob = any(str(r.kind) == KIND_UPDATE and r.blob_cid for r in chain)
        if self.cfg.sync_compact_period_s > 0 and has_blob and not self._sync_due(slot, chain, now):
            self._bump("sync_deferred_polls")
            return False
        updates = [r for r in chain if str(r.kind) == KIND_UPDATE and r.blob_cid]
        if len(updates) < 2:
            return None                             # one blob at most: the single-record path reads it
        from mesh.runtime.trunk_syncer import compact as _compact
        sources: list[str] = []
        try:
            if self.cfg.sync_compact_dyadic:
                blob, sources, wire_bytes = _compact.fetch_aligned(self.transport, chain, version, max_numel=int(pub.numel()))
                self._bump("sync_compact_pieces", len(_compact.aligned_pieces(version, newest)))
            else:
                blob, source = _compact.fetch_for_records(self.transport, updates)
                sources, wire_bytes = ([source] if source else []), (len(blob) if blob else 0)
        except Exception:  # noqa: BLE001 - composing is a saving, never a requirement
            blob, wire_bytes = None, 0
        if blob is None:
            self._bump("sync_compact_unavailable")
            if wire_bytes:
                self._bump("bytes_wasted", wire_bytes)
            return None
        self._note_fetch(slot, wire_bytes)
        try:
            pub_next = self._install(pub, blob)
            got = self._digest_fn(pub_next, slot.layout)
        except Exception:  # noqa: BLE001 - malformed bytes from a mirror
            pub_next, got = None, ""
        if got != str(chain[-1].digest):
            # not the state the home signed: the mirror composed wrongly or lies. Nothing is installed;
            # the chain is read blob by blob, each checked against its own record, as before.
            self._bump("sync_compact_refused")
            self._bump("bytes_wasted", wire_bytes)
            for _src in sources:                 # (with aligned pieces: every mirror that composed one of them)
                try:
                    _compact.report_bad(self.transport.dist_fetcher, _src, wire_bytes)
                except Exception:  # noqa: BLE001
                    pass
            return None
        with slot.lock:
            if (slot.version != version or slot.pub is not pub or slot.hydrating or slot.ready is not None
                    or slot.needs_hydrate or int(slot.term) != slot_term):
                self._bump("records_stale")
                return False
            for record in chain:
                self._note_record_stats(slot, record)
                carry = bool(getattr(record, 'stats', {}).get('pub.numerical_carry', 0.))
                if carry and not self.cfg.publication_residual:
                    raise TrunkLearnerError('home uses numerical carry but learner capability is disabled')
                # an UPDATE whose digest is its predecessor's installed no change (see _apply_record)
                zero = (str(record.kind) == KIND_UPDATE and bool(record.blob_cid) and not slot.layout.router
                        and str(record.digest) == str(record.prev_digest))
                if zero:
                    self._bump("zero_updates")
                self._resolve_pending(slot, record, final=False, zero_update=zero and not carry)
                self._ops.note_record(slot.fragment_id, record, self.node_id, self.incarnation)
                if self.cfg.generation_from_records:
                    self._adopt_generation(slot, record)
                self._bump("records_applied")
            slot.last_record_at = now
            slot.ready = _Ready(
                pub_next=pub_next, version=newest, digest=got, kind=INSTALL_UPDATE, ready_at=now,
                blob_bytes=wire_bytes, term=slot_term,
            )
            slot.fetch_bytes = 0
            slot.fetch_breaches = 0
            self._last_record_step = self._step
        self._sync_at[slot.fragment_id] = now
        self._bump("bytes_received", wire_bytes)
        self._count_container(blob)
        self._bump("sync_compact_installs")
        self._bump("sync_compact_versions", len(chain))
        return True

    def _sync_due(self, slot: _Slot, chain: list, now: float) -> bool:
        """Sealed sync_compact with a period: whether the fragment is brought to the newest version of
        ``chain`` NOW. Yes when an offer of this learner waits for its record; when the chain is as long
        as a mirror composes; when the period has passed since the last install; and when the round
        that opens at the newest version is this learner's turn (it must hold that version to offer)."""
        with slot.lock:
            if slot.pending is not None:
                return True
            cov = (int(slot.cov_version), int(slot.cov_m), int(slot.cov_rot), slot.cov_salt)
        if len(chain) >= int(self.cfg.sync_compact_max_chain):
            return True
        last = self._sync_at.get(slot.fragment_id)
        if last is None:
            last = self._sync_at[slot.fragment_id] = now       # the period starts when the fragment first falls behind
        if now - last >= float(self.cfg.sync_compact_period_s):
            return True
        if not self.cfg.coverage_spread:
            # no rotation: every boundary is a turn. Due one step before the window is full (the router
            # fragment's boundary is H steps after its last capture).
            with slot.lock:
                if slot.layout.router:
                    return int(self._step) - int(slot.router_last_capture_step) >= int(self.cfg.H) - 1
                return int(slot.c_steps) >= int(self.cfg.H) - 1
        from mesh.runtime.trunk_syncer import coverage as COV
        cov_version, strata, start, salt = cov
        for record in chain:                                    # the plan each record stamps (_note_coverage_stamp)
            rec_version = int(record.version)
            m, rot = COV.plan_from_stats(getattr(record, "stats", None), rec_version)
            if rot == rec_version:
                salt = str(record.digest)
            elif not (rot == start and salt is not None and cov_version >= rot):
                salt = None
            cov_version, strata, start = rec_version, m, rot
        if strata <= 1:
            return True
        if salt is None:
            return False
        return bool(COV.scheduled(str(salt), int(slot.fragment_id), cov_version, int(self.node_id), int(strata)))

    def _check_head(self, slot: _Slot) -> None:
        try:
            head = self.transport.head(slot.fragment_id)
            head_version, head_digest = head
            if not bool(getattr(head, "stale", False)):
                with slot.lock:
                    self._fresh_head_heard(slot)
                    self._hear_head_term(slot, getattr(head, "term", slot.term), getattr(head, "endpoint", ""))
                    if self.cfg.history_across_terms:
                        slot.fresh_head_version = max(int(slot.fresh_head_version), int(head_version))
                    self._note_fresh_head(slot, int(head_version), head_digest)
        except Exception as exc:  # noqa: BLE001
            if getattr(exc, 'fatal_protocol', False):
                raise
            self._bump("transport_errors")
            return
        head_version = int(head_version)
        if head_is_unknown(head_version, head_digest):
            # Nothing published yet (or a relay still recovering its state):
            # keep offering at version 0 against the genesis digest.
            self._bump("unknown_heads")
            return
        with slot.lock:
            slot.head_version = max(int(slot.head_version), head_version)
            if slot.hydrating or slot.needs_hydrate:
                return
            if head_version < slot.version:
                # A head BEHIND the installed version is a stale mirror, never
                # a reason to roll back: alarm, ask the transport for another
                # relay, keep going.
                self._note_stale_head(slot, head_version)
                return
            if head_version == slot.version and str(head_digest) != slot.digest:
                self._flag_hydrate(slot, "fork")
            elif head_version - slot.version > self.cfg.keep_blobs:
                self._flag_hydrate(slot, "behind_retention")

    def _note_stale_head(self, slot: _Slot, head_version: int) -> None:
        self._bump("stale_heads")
        with self._mlock:
            self._m["stale_mirror_alarm"] = 1
        hook = getattr(self.transport, "on_stale_head", None)
        if hook is not None:
            try:
                hook(slot.fragment_id, int(head_version), int(slot.version))
            except Exception:  # noqa: BLE001
                self._bump("transport_errors")

    @staticmethod
    def _note_coverage_stamp(slot, record) -> None:
        """Sealed coverage schedule: remember the plan the record of
        ``record.version`` stamps for the round that opens at that version.
        The salt of a rotation is the digest of its first record, so a learner
        that was not there when the rotation started has none and sits it out
        (the home would not schedule it either)."""
        from mesh.runtime.trunk_syncer import coverage as COV
        digest = getattr(record, "digest", None)
        if digest is None:
            return                     # a policy shim, not a committed record
        rec_version = int(getattr(record, "version", -1))
        if rec_version < int(slot.cov_version):
            return
        strata, start = COV.plan_from_stats(getattr(record, "stats", None), rec_version)
        if start == rec_version:
            salt = str(digest)
        elif start == int(slot.cov_rot) and slot.cov_salt is not None and int(slot.cov_version) >= start:
            salt = slot.cov_salt
        else:
            salt = None
        slot.cov_version, slot.cov_m, slot.cov_rot, slot.cov_salt = rec_version, strata, start, salt

    def _note_operator_pause(self, slot: _Slot, record) -> None:
        """Sealed operator_pause; for every committed record seen. The newest record of a fragment decides:
        a pause record that carries the sealed operator key's signature of its pause statement puts the
        fragment on hold; any later record (the operator's resume, or whatever follows) ends it. A pause
        mark that does not verify is counted and holds nothing: only the operator can hold a learner."""
        from mesh.runtime.trunk_syncer import operator_pause as _operator_pause
        fid, version = int(slot.fragment_id), int(record.version)
        if version <= self._operator_pause_seen_version.get(fid, -1):
            return
        self._operator_pause_seen_version[fid] = version
        was = self._operator_paused.pop(fid, None)
        if _operator_pause.is_pause_record(record):
            if self._operator_pause_authority.verify_record(record):
                seq = int(_operator_pause.record_seq(record) or 0)
                self._operator_paused[fid] = (seq, version)
                self._bump("operator_pause_records")
                if was is None:
                    _log_event("trunk_OPERATOR_PAUSE_RECORD", {"fragment": fid, "version": version, "seq": seq, "node": self.node_id})
            else:
                self._bump("operator_pause_unverified")
                _log_event("trunk_OPERATOR_PAUSE_UNVERIFIED", {"fragment": fid, "version": version, "node": self.node_id})
        elif was is not None:
            _log_event("trunk_OPERATOR_PAUSE_ENDED", {"fragment": fid, "version": version, "seq": was[0],
                                                      "reason": str(getattr(record, "reason", "")), "node": self.node_id})

    def _note_record_stats(self, slot: _Slot, record) -> None:
        """Every committed record seen (poll or hydrate suffix) may carry the
        fleet p50 step time; the newest one is the aligner's target."""
        stats = getattr(record, "stats", None)
        if self._operator_pause_authority is not None:
            self._note_operator_pause(slot, record)
        if self.cfg.coverage_spread:
            self._note_coverage_stamp(slot, record)
        if self.cfg.p1_partial and not slot.layout.router:
            slot.p1_stamp_version = -1
            slot.p1_close_wall = 0.0
            if isinstance(stats, Mapping) and 'p1.hard_s' in stats and 'p1.close_wall' in stats:
                slot.p1_stamp_version = int(record.version)
                slot.p1_close_wall = float(stats['p1.close_wall'])
        if not isinstance(stats, Mapping):
            return
        if slot.layout.router:
            with self._mlock:
                self._m.update({k: float(v) for k, v in stats.items() if k.startswith("router_avg.")})
        if self.cfg.density_policy:
            policy = DensityPolicy.from_stats(stats, version=int(record.version))
            if policy is None:
                raise TrunkLearnerError('committed record lacks required density policy')
            if slot.density_policy and policy.epoch < slot.density_policy.epoch:
                raise TrunkLearnerError('committed density policy regressed')
            if slot.density_policy and policy.epoch == slot.density_policy.epoch and policy != slot.density_policy:
                raise TrunkLearnerError('committed density policy fork')
            slot.density_policy = policy
        if stats.get("pacing_capacity_valid") == 0:
            self._step_s_p50 = 0.0
            self._pacing_cohort = None
            return
        if stats.get("pacing_capacity_valid") == 1:
            self._pacing_target_at = self._clock()
        cohort = stats.get("pacing_cohort_progress")
        if cohort is not None and math.isfinite(float(cohort)) and float(cohort) >= 0:
            if self._pacing_cohort is None or float(cohort) > self._pacing_cohort:
                self._pacing_cohort = float(cohort)
                self._pacing_cohort_at = self._clock()
        value = stats.get("step_s_p50")
        if value is None:
            return
        try:
            value = float(value)
        except (TypeError, ValueError):
            return
        if math.isfinite(value) and value > 0.0:
            self._step_s_p50 = value
            self._step_s_p50_seen = (slot.fragment_id, int(record.version))

    def _is_history(self, slot: _Slot, record) -> bool:
        """Sealed history_across_terms: whether ``record`` is part of the history a fresh head has already
        vouched for (its version is at or below the newest version a fresh head named for this fragment).
        Such a record may carry a term below the slot's: it was committed before the home moved. A record
        ABOVE every fresh head with a lower term stays refused, with or without the key."""
        return bool(self.cfg.history_across_terms) and int(record.version) <= int(getattr(slot, "fresh_head_version", -1))

    def _signed_terms(self) -> bool:
        """Whether record signatures are in use: the transport verifies, on every record it returns, the
        signature of a registered home key over the whole record INCLUDING its term (trunk auth with
        registered home keys). Then the term of a record is a fact a home signed, and the term rule below
        believes nothing else: not a head, not a field a relay could have rewritten. With no trunk
        signatures configured this is False and the fence is the one of the unsigned mode, unchanged.
        Not a switch: it follows from the keys the run sealed, so a launch cannot leave it off."""
        verified = getattr(self.transport, "record_terms_verified", None)
        try:
            return callable(verified) and verified() is True
        except Exception:  # noqa: BLE001
            return False

    def _fence_term(self, slot: _Slot) -> int:
        """Under ``slot.lock``. The term a record must carry to be the CURRENT home's: the highest of the
        verified signed term held and the term heard from heads. A head is unsigned: hearing a higher
        term from one can only make this learner refuse more (wait for a signed record of that term),
        it never makes a record installable, and only for a bounded time (``_hear_head_term``): a head
        term whose wait ran out no longer counts. Without record signatures ``signed_term`` stays -1."""
        self._expire_head_hint(slot)
        held = int(slot.term)
        if slot.term_from_head and slot.head_hint_term < 0:
            held = int(slot.head_hint_floor)       # what a head said is an address for offers, not a fence
        return max(held, int(slot.signed_term))

    def _hear_head_term(self, slot: _Slot, head_term, endpoint: str = "") -> None:
        """Under ``slot.lock``. The ONE place a head's term reaches a slot.

        No record signatures: the head is the trusted side's word and the term held follows it (as before).

        Record signatures in use: a head is unsigned, any relay can write any term into it. A term above
        the one held does two things, and neither for ever:

        * it is the term the learner ADDRESSES its offers to (``slot.term``; a home that took a fragment
          over has no record yet and merges only offers made for its term). A wrong address costs a
          refused offer. The address follows the latest fresh head once nothing fences it, so a relay
          that lied once is corrected by the next honest head;
        * it is a HINT WITH A DEADLINE for the fence (``_fence_term``): while it is live no record of a
          lower term is installed as current (after a real failover that keeps a mirror that is behind,
          or a relay holding a deposed home's signed records, from feeding the old term's publications).
          It ends when a record with a VERIFIED signature at that term or above arrives
          (``_note_signed_record``): the term is then held for good, by the signature. Or
          ``HEAD_TERM_HINT_WAIT_S`` passes without one: the fence goes back to the term held before (never
          below a verified one), the transport is asked to use other relays, and no new hint fences this
          fragment for ``HEAD_TERM_HINT_WAIT_S * 2**(misses-1)`` (at most ``HEAD_TERM_HINT_QUIET_MAX_S``).
          One forged head therefore stops a fragment for one wait, and a relay repeating it on every
          poll for one wait per quiet period, ever more rarely.

        A live hint is never extended: a higher term heard meanwhile replaces the term, not the deadline."""
        try:
            head_term = int(head_term)
        except (TypeError, ValueError):
            return
        if not self._signed_terms():
            slot.term = max(slot.term, head_term)
            return
        granted = getattr(self.transport, "terms_granted", None)
        if callable(granted) and granted() is True:
            # Sealed legacy_trunk_home.signed_terms: a term is a validator-signed grant, shown with the
            # records signed under it. A head's bare number proves nothing and is not waited for at all.
            verified = getattr(self.transport, "granted_term", None)
            granted_term = int(verified(slot.fragment_id)) if callable(verified) else 0
            if granted_term > int(slot.signed_term):
                # the validators' grant of that term came with a head (or a page) and verified: the term
                # is a fact now, before any record signed under it; what a mirror behind the takeover
                # still serves at the earlier term is no longer current
                slot.signed_term = granted_term
                slot.term = max(int(slot.term), granted_term)
                self._bump("granted_terms_adopted")
            said = getattr(self.transport, "note_term_refusal", None)
            if head_term > max(int(slot.signed_term), int(slot.record_term)):
                # (not said by the relay's name: an honest relay that does not hold the grant yet names
                #  the new term in its head too; the number is simply not believed)
                self._bump("head_terms_ignored_without_grant")
            elif 0 < head_term < int(slot.signed_term) and int(slot.signed_term) == granted_term:
                self._bump("head_terms_stale")
                self._leave_relay_of_stale_term(slot, head_term, endpoint=endpoint)
            return
        now = self._clock()
        self._expire_head_hint(slot, now)
        live = slot.head_hint_term >= 0
        base = max(int(slot.head_hint_floor) if slot.term_from_head else int(slot.term),
                   int(slot.signed_term), int(slot.record_term))
        if head_term <= base:
            if slot.term_from_head and not live:
                slot.term, slot.term_from_head = base, False    # no head names a higher term any more
            return
        if live:
            if head_term > int(slot.term):
                slot.term = slot.head_hint_term = head_term
            return
        if not slot.term_from_head:
            slot.head_hint_floor = int(slot.term)
            slot.term_from_head = True
        slot.term = head_term                                   # the address of offers: the latest head
        if now < slot.head_hint_quiet_until:
            self._bump("head_term_hints_ignored")
            return
        slot.head_hint_term = head_term
        slot.head_hint_until = now + HEAD_TERM_HINT_WAIT_S
        self._bump("head_term_hints")

    def _leave_relay_of_stale_term(self, slot: _Slot, term: int, *, endpoint: str = "", served_a_record: bool = False) -> None:
        """Sealed ``legacy_trunk_home.signed_terms`` only. A relay named, in a head or by handing out a
        record, a term BELOW the one the validators granted (this learner verified the grant): a mirror
        behind a takeover, or a relay that goes on naming the deposed home. Nothing of the lower term is
        current here (the fence is the granted term). It is said by the relay's name
        (``trunk_TERM_REFUSED``, reason ``stale_term``), at most once a minute per relay and fragment,
        and when it is said the reads move to the other relays: without that a relay that keeps handing
        out the deposed home's records holds the learner on them for as long as it answers."""
        granted = getattr(self.transport, "terms_granted", None)
        said = getattr(self.transport, "note_term_refusal", None)
        if not (callable(granted) and callable(said)):
            return
        try:
            if granted() is not True:
                return
            granted_term = int(self.transport.granted_term(slot.fragment_id))
            if not 0 < int(term) < granted_term:
                return
            if not endpoint:
                served = getattr(self.transport, "served_by", None)
                endpoint = served(slot.fragment_id) if callable(served) else ""
            what = "handed out a record signed at" if served_a_record else "names in its head"
            avoid = getattr(self.transport, "avoid_relay", None)
            if callable(avoid) and endpoint:
                avoid(endpoint)                    # the fragment's reads go to the other relays for a while
            if said(endpoint, slot.fragment_id, "stale_term",
                    f"the relay {what} term {int(term)}, below the granted term {granted_term}: the home of that "
                    "term no longer holds the fragment"):
                other = getattr(self.transport, "use_other_relays", None)
                if callable(other):
                    other(slot.fragment_id)
        except Exception:  # noqa: BLE001 - saying it must never cost the learner its poll
            self._bump("transport_errors")

    def _expire_head_hint(self, slot: _Slot, now: float | None = None) -> None:
        """Under ``slot.lock``. Settle what a head said: confirmed by a verified record (then the record
        holds the term), or a hint whose wait ran out (see ``_hear_head_term``). Idempotent; called
        before every read of the term."""
        if not slot.term_from_head:
            return
        if int(slot.signed_term) >= int(slot.term):
            slot.term_from_head = False
            slot.head_hint_term = -1
            slot.head_hint_misses = 0
            slot.head_hint_quiet_until = 0.0
            return
        slot.head_hint_floor = max(int(slot.head_hint_floor), int(slot.signed_term), int(slot.record_term))
        hint = int(slot.head_hint_term)
        if hint < 0:
            return
        now = self._clock() if now is None else now
        if now < slot.head_hint_until:
            return
        slot.head_hint_term = -1
        slot.head_hint_misses = min(int(slot.head_hint_misses) + 1, 32)
        quiet = min(HEAD_TERM_HINT_QUIET_MAX_S, HEAD_TERM_HINT_WAIT_S * (2 ** (slot.head_hint_misses - 1)))
        slot.head_hint_quiet_until = now + quiet
        self._bump("head_term_hints_expired")
        _log_event("trunk_HEAD_TERM_HINT_EXPIRED", {
            "fragment": slot.fragment_id, "head_term": hint, "back_to_term": self._fence_term(slot),
            "waited_s": HEAD_TERM_HINT_WAIT_S, "misses": slot.head_hint_misses, "quiet_s": quiet,
            "node": self.node_id,
        })
        other = getattr(self.transport, "use_other_relays", None)
        if callable(other):
            try:
                other(slot.fragment_id)
            except Exception:  # noqa: BLE001
                self._bump("transport_errors")

    def _note_signed_record(self, slot: _Slot, record) -> None:
        """Under ``slot.lock``; record signatures in use, ``record`` came from the transport (its signed
        term is verified). The ONLY place the held term rises. A record signed at the current term is an
        anchor of the chain rule: what links to it, digest by digest, is the history that home built on."""
        if int(getattr(record, "run_epoch", self.run_epoch)) != self.run_epoch:
            return
        if int(getattr(record, "fragment_id", slot.fragment_id)) != int(slot.fragment_id):
            return
        term, version, digest = int(record.term), int(record.version), str(record.digest)
        if term > int(slot.signed_term):
            slot.signed_term = term
            self._bump("signed_terms_adopted")
        if term != self._fence_term(slot):
            return
        if int(slot.anchor_term) != term or slot.anchor_chain.get(version, digest) != digest:
            # a new current term, or two records of one term and version (never from one honest home):
            # nothing verified against the earlier anchor is kept
            slot.anchor_chain = {}
        slot.anchor_term = term
        slot.anchor_chain[version] = digest
        if version >= int(slot.anchor_version):
            slot.anchor_version, slot.anchor_digest = version, digest
        if len(slot.anchor_chain) > 4 * max(8, 4 * int(self.cfg.keep_blobs)):
            floor = int(slot.version)
            slot.anchor_chain = {v: d for v, d in slot.anchor_chain.items() if v >= floor}

    def _term_rule(self, slot: _Slot, record, term: int, *, at_version: bool) -> str:
        """Under ``slot.lock``. THE term rule, evaluated from the slot as it is at this moment (before
        the unlocked install and again after it).

        ``current``: the record's term is the term this learner holds for the fragment. With record
        signatures in use that term is the record's VERIFIED signed term, and the term held was raised
        only by verified records (and, to refuse more, by heads).
        ``refused``: a lower term and no sealed catch-up option admits it.
        ``history``: a lower term, admitted by an option, and on the chain of the anchor.
        ``unanchored``: a lower term, admitted by an option, not (yet) shown to be on that chain.
        Only ``current`` and ``history`` are ever installed."""
        if term >= self._fence_term(slot):
            return "current"
        if not self._term_allowed(slot, record, term, at_version=at_version):
            return "refused"
        return "history" if self._term_anchor_holds(slot, record) else "unanchored"

    def _note_fresh_head(self, slot: _Slot, head_version: int, head_digest) -> None:
        """Under ``slot.lock``. Remember the newest fresh head as the anchor of the term fence. A fresh
        head that contradicts a digest verified earlier (another lineage) drops what was verified.
        With record signatures in use a head anchors NOTHING (it is unsigned: a relay can forge it)."""
        if self._signed_terms():
            return
        head_version, head_digest = int(head_version), str(head_digest)
        if head_is_unknown(head_version, head_digest) or not head_digest:
            return
        known = slot.anchor_chain.get(head_version)
        if known is not None and known != head_digest:
            slot.anchor_chain = {}
        if head_version >= int(slot.anchor_version):
            if head_version == int(slot.anchor_version) and head_digest != slot.anchor_digest:
                slot.anchor_chain = {}
            slot.anchor_version, slot.anchor_digest = head_version, head_digest

    def _term_allowed(self, slot: _Slot, record, term: int, *, at_version: bool) -> bool:
        """Under ``slot.lock``. Whether a sealed catch-up option lets a record of a term below the slot's
        be CONSIDERED at all. It is installed only if ``_term_anchored`` also holds."""
        if self._is_history(slot, record):
            return True
        return bool(self.cfg.replay_earlier_terms) and term >= int(slot.record_term) and not at_version

    def _term_anchor_holds(self, slot: _Slot, record) -> bool:
        """Under ``slot.lock``. The record is on the chain of the anchor the learner holds: the fresh head
        (no record signatures), or a record with a verified signature at the current term."""
        version, digest = int(record.version), str(record.digest)
        if self._signed_terms():
            return (int(slot.anchor_term) == self._fence_term(slot) and int(slot.anchor_term) == int(slot.signed_term)
                    and slot.anchor_chain.get(version) == digest)
        if version > int(slot.anchor_version) or not slot.anchor_digest:
            return False
        if version == int(slot.anchor_version):
            return digest == slot.anchor_digest
        return slot.anchor_chain.get(version) == digest

    def _term_anchored(self, slot: _Slot, record) -> bool:
        """The term fence for a record published under a term BELOW the one this learner adopted.

        Trust model. A home key stays an authorized signer after its home was replaced, so a signature
        proves that A home wrote the record, never that the home of the CURRENT term did. What tells the
        committed history of earlier terms from the publication of a deposed home is the chain: the
        trusted side (the relay answering with a fresh, not stale, head) names one head version and
        digest, and history is exactly the records that link, digest by digest, to that head. A
        lower-term record is therefore installed only when its version is at or below a fresh head and
        (a) it IS that head (same digest) or (b) the committed records above it lead from its digest to
        the head's digest. No option waives this. A record above every fresh head, or on another
        lineage, is refused. Called WITHOUT the slot lock (it may read the head and record metadata).

        With record signatures in use the trusted side is not the relay: the anchor is a record with a
        VERIFIED signature at the learner's current term (``_term_anchored_signed``), never a head."""
        if self._signed_terms():
            return self._term_anchored_signed(slot, record)
        p, version, digest = slot.fragment_id, int(record.version), str(record.digest)
        with slot.lock:
            if self._term_anchor_holds(slot, record):
                return True
            anchor_version = int(slot.anchor_version)
        if anchor_version < version:
            # No fresh head at or above this version yet: ask once (a stale answer anchors nothing).
            try:
                head = self.transport.head(p)
            except Exception as exc:  # noqa: BLE001
                if getattr(exc, 'fatal_protocol', False):
                    raise
                self._bump("transport_errors")
                return False
            if not bool(getattr(head, "stale", False)):
                with slot.lock:
                    self._fresh_head_heard(slot)
                    self._hear_head_term(slot, getattr(head, "term", slot.term), getattr(head, "endpoint", ""))
                    if self.cfg.history_across_terms:
                        slot.fresh_head_version = max(int(slot.fresh_head_version), int(head[0]))
                    self._note_fresh_head(slot, int(head[0]), head[1])
        with slot.lock:
            anchor_version, anchor_digest = int(slot.anchor_version), slot.anchor_digest
            if self._term_anchor_holds(slot, record):
                return True
        if anchor_version <= version or not anchor_digest:
            return False
        if anchor_version - version > max(8, 4 * int(self.cfg.keep_blobs)):
            return False               # far beyond retention: the learner hydrates onto the head instead
        try:
            try:
                above = self.transport.poll_records(p, version, include_blobs=False)
            except TypeError:
                above = self.transport.poll_records(p, version)
        except Exception as exc:  # noqa: BLE001
            if getattr(exc, 'fatal_protocol', False):
                raise
            self._bump("transport_errors")
            return False
        chain = {version: digest}
        cursor_version, cursor_digest = version, digest
        for nxt, _blob in sorted(above, key=lambda rb: int(rb[0].version)):
            nv = int(nxt.version)
            if nv <= cursor_version:
                continue
            if nv != cursor_version + 1 or str(nxt.prev_digest) != cursor_digest:
                return False
            cursor_version, cursor_digest = nv, str(nxt.digest)
            chain[nv] = cursor_digest
            if nv >= anchor_version:
                break
        if cursor_version != anchor_version or cursor_digest != anchor_digest:
            return False
        with slot.lock:
            if int(slot.anchor_version) < anchor_version or (
                    int(slot.anchor_version) == anchor_version and slot.anchor_digest != anchor_digest):
                return False
            slot.anchor_chain = {v: d for v, d in chain.items() if v > int(slot.version) - 1}
            return self._term_anchor_holds(slot, record)

    def _term_anchored_signed(self, slot: _Slot, record) -> bool:
        """The chain rule with record signatures in use. A record of a lower signed term is history only
        if the committed records above it lead, version by version and digest by digest, from its digest
        to a record whose signature at the learner's CURRENT term was verified: the home of that term
        built on it. A deposed home's record has no such record above it, whatever head a relay shows;
        until one exists the learner waits. Called WITHOUT the slot lock (it reads record metadata)."""
        p, version, digest = slot.fragment_id, int(record.version), str(record.digest)
        with slot.lock:
            if self._term_anchor_holds(slot, record):
                return True
        limit = max(8, 4 * int(self.cfg.keep_blobs))
        try:
            above = self.transport.poll_records(p, version, max_records=limit, include_blobs=False)
        except Exception as exc:  # noqa: BLE001
            if getattr(exc, 'fatal_protocol', False):
                raise
            self._bump("transport_errors")
            return False
        chain = {version: digest}
        linked = []
        cursor_version, cursor_digest = version, digest
        for nxt, _blob in sorted(above, key=lambda rb: int(rb[0].version)):
            nv = int(nxt.version)
            if nv <= cursor_version:
                continue
            if nv != cursor_version + 1 or str(nxt.prev_digest) != cursor_digest:
                break
            cursor_version, cursor_digest = nv, str(nxt.digest)
            chain[nv] = cursor_digest
            linked.append(nxt)
        with slot.lock:
            for nxt in linked:
                self._note_signed_record(slot, nxt)        # may raise the held term; anchors at that term
            current = self._fence_term(slot)
            if int(slot.anchor_term) != current or int(slot.signed_term) != current:
                return False
            top = max((int(n.version) for n in linked
                       if int(n.term) == current and slot.anchor_chain.get(int(n.version)) == str(n.digest)),
                      default=None)
            if top is None:
                return False
            for v, d in chain.items():
                if v <= top:
                    if slot.anchor_chain.get(v, d) != d:
                        return False
                    slot.anchor_chain[v] = d
            return self._term_anchor_holds(slot, record)

    def _on_current_chain(self, slot: _Slot, record, replayed=()) -> bool:
        """Record signatures in use; called WITHOUT the slot lock. Whether ``record`` (its signature by a
        registered home key verified by the transport) belongs to the chain of the term this learner
        holds, and not to a deposed home's: it is one of the records a hydrate just replayed (they link,
        digest by digest, to the record the hydrate lands on), or it is signed at the verified current
        term, or the committed records above it link it to a record signed at that term."""
        version, digest = int(record.version), str(record.digest)
        if any(int(r.version) == version and str(r.digest) == digest for r in replayed):
            return True
        with slot.lock:
            current = self._fence_term(slot)
            if int(getattr(record, "term", -1)) == current and int(slot.signed_term) == current:
                return True
        return self._term_anchored_signed(slot, record)

    def _flag_hydrate(self, slot: _Slot, reason: str) -> None:
        if not slot.needs_hydrate:
            slot.needs_hydrate = True
            slot.hydrate_reason = reason
            if slot.hydrate_needed_since is None:
                slot.hydrate_needed_since = self._clock()   # latched until the hydrate succeeds
                _log_event("trunk_HYDRATE", {
                    "fragment": slot.fragment_id, "reason": reason, "version": slot.version,
                    "needed_since": slot.hydrate_needed_since, "node": self.node_id,
                })
            self._bump(f"hydrate_flag_{reason}")

    def _apply_record(self, slot: _Slot, record, blob: bytes | None, *, expect_version: int,
                      expect_pub: torch.Tensor, expect_digest: str, at_version: bool = False) -> bool:
        """Install into a shadow buffer OUTSIDE the lock from the captured
        (version, Pub, digest); then under the lock re-validate that the slot
        is unchanged, check the digest, apply the disposition and stage.
        ``at_version``: the record IS the box's current version (FINAL seen
        after a hydrate onto the sealed head): no chain check, overwrite only."""
        now = self._clock()
        final = _is_final_record(record)
        if int(getattr(record, "run_epoch", self.run_epoch)) != self.run_epoch:
            self._bump("records_ignored")
            return False
        term = int(getattr(record, "term", slot.term))
        with slot.lock:
            if self._signed_terms():
                # the record came from the transport: a registered home signed it, term included
                self._note_signed_record(slot, record)
            verdict = self._term_rule(slot, record, term, at_version=at_version)
            earlier_term = verdict != "current"
        if verdict == "refused":
            self._bump("records_ignored_term")     # a lower-term (pre-failover) publication of THIS home is fenced off
            self._leave_relay_of_stale_term(slot, term, served_a_record=True)
            return False
        if int(record.version) <= slot.version and not at_version:
            self._bump("records_stale")            # never regress: a mirror behind the box
            return False
        if earlier_term and not self._term_anchored(slot, record):
            # Not on the chain of any fresh head: a deposed home's publication or another lineage. Refused
            # before the digest checks, so it can neither be installed nor cost the learner a hydrate.
            self._bump("records_ignored_term")
            self._bump("records_ignored_term_unanchored")
            return False
        if not at_version and str(record.prev_digest) != expect_digest:
            with slot.lock:
                if slot.version == expect_version:
                    self._bump("digest_mismatches")
                    self._flag_hydrate(slot, "prev_digest")
            return False
        kind = str(record.kind)
        is_update = kind == KIND_UPDATE and bool(record.blob_cid) and not final
        if is_update and blob is None:
            with slot.lock:
                self._flag_hydrate(slot, "missing_blob")
            return False
        zero_update = False
        if is_update:
            pub_next = self._install(expect_pub, blob)
            digest = self._digest_fn(pub_next, slot.layout)
            self._bump("bytes_received", len(blob))
            self._count_container(blob)
            install_kind = INSTALL_UPDATE
            if digest == expect_digest:
                # An UPDATE that installs no change (exact cancellation, or
                # hq4/bf16 rounding the whole update to zero): nothing of any
                # packet reached Pub, so every disposition is a full re-credit.
                # The syncer contract is to publish such rounds as NOOP.
                zero_update = True
        else:
            pub_next = expect_pub
            digest = expect_digest
            install_kind = INSTALL_NOOP
        with slot.lock:
            current = expect_version + 1 if at_version else expect_version
            if (slot.version != current or slot.pub is not expect_pub or slot.hydrating
                    or slot.ready is not None or slot.needs_hydrate):
                self._bump("records_stale")
                return False
            # The whole predicate again, from the slot as it is NOW (the install ran unlocked): a record of
            # a lower term needs an option that admits it and the chain anchor, both evaluated here.
            verdict_now = self._term_rule(slot, record, term, at_version=at_version)
            earlier_now = verdict_now != "current"
            history_now = earlier_now and self._is_history(slot, record)
            if earlier_now and not (earlier_term and verdict_now == "history"):
                self._bump("records_ignored_term")   # the home's term moved while the install ran unlocked
                return False
            if history_now:
                self._bump("records_installed_across_terms")   # sealed history_across_terms: the run's history
            elif earlier_now:
                # Committed history of an earlier term of this home: it extends the installed digest
                # (checked above), its own digest is checked below, and no installed record carries a
                # higher term. The adopted head term is left as it is.
                self._bump("records_replayed_earlier_term")
            if term > slot.term:
                slot.term = term                   # this fragment's home moved to a new term
                slot.term_from_head, slot.head_hint_term = False, -1
                self._bump("terms_adopted")
            # Digest check BEFORE the disposition: a mismatch leaves the
            # pending slot to the hydrate (dropped without re-credit, e zeroed).
            if digest != str(record.digest):
                self._bump("digest_mismatches")
                if slot.fragment_id not in self._mismatch_logged:
                    self._mismatch_logged.add(slot.fragment_id)
                    _log_event("trunk_DIGEST_MISMATCH", {
                        "fragment": slot.fragment_id, "version": int(record.version), "expected": str(record.digest),
                        "got": digest, "installed_on": str(self.device), "incarnation": self.incarnation,
                        "node": self.node_id,
                    })
                self._flag_hydrate(slot, "digest")
                return False
            self._note_record_stats(slot, record)
            if slot.layout.router:
                zero_update = False
            if zero_update:
                self._bump("zero_updates")
            numerical_carry = bool(getattr(record, 'stats', {}).get('pub.numerical_carry', 0.))
            if numerical_carry and not self.cfg.publication_residual:
                raise TrunkLearnerError('home uses numerical carry but learner capability is disabled')
            self._resolve_pending(slot, record, final=final, zero_update=zero_update and not numerical_carry)
            self._ops.note_record(slot.fragment_id, record, self.node_id, self.incarnation)
            if self.cfg.generation_from_records:
                self._adopt_generation(slot, record)
            if final:
                slot.sealed = True
                slot.final_version = int(record.version)
                install_kind = INSTALL_FINAL
                if at_version:
                    self._bump("final_installed_at_version")
            slot.last_record_at = now
            slot.ready = _Ready(
                pub_next=pub_next, version=int(record.version), digest=digest, kind=install_kind,
                ready_at=now, blob_bytes=len(blob) if blob else 0, term=term,
            )
            slot.fetch_bytes = 0
            slot.fetch_breaches = 0
            self._last_record_step = self._step
            self._bump("records_applied")
            return True

    def _resolve_pending(self, slot: _Slot, record, *, final: bool = False, zero_update: bool = False) -> None:
        """Dispositions as usual -- ALSO on the FINAL record: a pending it does
        not name is settled as late (full re-credit) and an unencoded window
        is banked, so the conservation identity closes end to end (the
        residual is dead after the seal, the accounting is not); both are
        counted (``final_pending_late`` / ``final_windows_banked``).
        ``zero_update``: the installed change was empty, every disposition is
        a full re-credit."""
        pend = slot.pending
        if slot.layout.router:
            # Absolute snapshots (router_avg): no debt, no re-credit. The install
            # re-applies theta's post-capture work against the ANCHOR: the capture
            # this record accepted, else -- the S3 lag rule (base = current or
            # current-1) -- an in-flight capture at this record's base, which the
            # home may still admit next round; it stays pending and moves with the
            # parameters at the install. Anything older is late: installed over.
            accepted = next((r for r in record.contributors
                             if int(r.node_id) == self.node_id and str(r.disposition) == DISPOSITION_ACCEPTED), None)
            consumed = str(accepted.offer_id) if accepted is not None else None
            if accepted is not None:
                self._last_accept_at = self._clock()
            anchor = slot.router_captures.get(consumed) if consumed is not None else None
            # A row the home judged and did not accept (evicted by a fresher
            # capture, refused) names a capture no later record can consume.
            dead = {str(r.offer_id) for r in record.contributors
                    if int(r.node_id) == self.node_id and str(r.disposition) != DISPOSITION_ACCEPTED}
            for offer_id in dead:
                if slot.router_captures.pop(offer_id, None) is not None:
                    slot.router_capture_versions.pop(offer_id, None)
                    self._bump("router_captures_rejected")
            if pend is not None:
                lagging = (pend.offer_id != consumed and pend.offer_id not in dead and not pend.refused
                           and int(pend.version) == int(record.version) - 1)
                if lagging:
                    if anchor is None:
                        anchor = slot.router_captures.get(pend.offer_id)
                    self._bump("router_pending_lagging")
                else:
                    self._settle_pending(slot, pend)
            slot.router_anchor = anchor
            slot.router_anchor_consumed = consumed
            return
        row = None
        superseded_merged = False
        for contributor in record.contributors:
            if int(contributor.node_id) != self.node_id:
                continue
            if pend is not None and str(contributor.offer_id) == pend.offer_id:
                # The pending's OWN offer (ids are unique per pending): its
                # disposition, whatever incarnation the row carries -- a
                # hydrate of another fragment bumps the box incarnation
                # without touching this pending, and ignoring the row would
                # turn an accepted offer into a full re-credit (double count).
                row = contributor
                if int(contributor.incarnation) != pend.incarnation:
                    self._bump("rows_from_older_incarnation")
            else:
                # A row for this node that names no live pending (a dropped
                # offer of a dead incarnation, or a duplicate): ignored.
                self._bump("dead_incarnation_rows")
                if (slot.superseded and str(contributor.offer_id) in slot.superseded
                        and str(contributor.disposition) == DISPOSITION_ACCEPTED):
                    superseded_merged = True
        if slot.superseded:
            for offer_id in [o for o, v in slot.superseded.items() if int(v) < int(record.version)]:
                del slot.superseded[offer_id]
        if superseded_merged:
            # The home merged an offer this learner had withdrawn and rebuilt (it was not as stale as
            # the learner judged). The window it carried is in Pub now and also in the local
            # accounting: no arithmetic here can be trusted, so the fragment starts again from the
            # published state (pending dropped, residual zeroed by the hydrate). Counted and logged.
            self._bump("superseded_offers_merged")
            self._flag_hydrate(slot, "superseded_offer_merged")
        if pend is None:
            self._age_debt(slot, serviced=set())
            return
        if self._pre_migration(slot, pend, record=record):
            # A pre-migration pending (its lane epoch is below the migration
            # stamp) names discarded phantom work: a late duplicate
            # disposition / old-generation record must neither re-credit nor
            # bank it. Settled without touching ``e``; counted.
            self._bump("migration_fenced_dispositions")
            self._settle_pending(slot, pend)
            self._age_debt(slot, serviced=set())
            return
        if not pend.encoded and pend.inflight and row is not None and pend.debit is not None and pend.debit.pub is slot.pub:
            # The record names an offer whose send outcome the offer worker
            # has not seen yet (polls no longer wait behind sends): the
            # envelope reached the relay, so its debit commits HERE,
            # atomically with the disposition below -- and the offer worker's
            # later commit sees ``encoded`` and does nothing.
            self._apply_debit(slot, pend)
            self._bump("deferred_commits")
        if not pend.encoded:
            if final:
                self._bump("final_windows_banked")
            # The window never reached this round: a boundary fired while the
            # poll RPC was in flight, the send was refused / never dispatched,
            # or it is still queued or uploading and the round closed without
            # it. Nothing was debited: bank the snapshot's window into e
            # against the Pub it was diffed against (the same accounting as
            # an excluded boundary), so the overwrite below loses nothing and
            # nothing is counted twice. A helper still holding this pending's
            # envelope cancels it (the pending is gone) or is refused by the
            # relay as stale.
            self._bank_window(slot, pend)
            self._settle_pending(slot, pend)
            self._age_debt(slot, serviced=set())
            return
        if final and row is None:
            self._bump("final_pending_late")     # settled below as late: full re-credit
        self._await_pending_fold(slot)
        serviced: set[str] = set()
        e_flat = slot.e
        if row is None:
            disposition = DISPOSITION_LATE
        else:
            disposition = str(row.disposition)
        accepted = disposition == DISPOSITION_ACCEPTED
        if accepted and not (getattr(row, "per_class", None) or {}):
            # An accepted row with no class accounting at all violates the
            # wire (accepted rows account for every class they sent): treat
            # the whole row as rejected -- full re-credit -- and count it.
            accepted = False
            disposition = "rejected:protocol"
            self._bump("protocol_violations")
        if zero_update:
            accepted = False
            disposition = "rejected:zero_update"
        if self._carrying(slot) and not accepted:
            slot.carried_steps += pend.envelope_steps
            slot.carried_tokens += pend.envelope_tokens
        for cls_name, pc in pend.per_class.items():
            if accepted:
                per_class = getattr(row, "per_class", None) or {}
                stats = per_class.get(cls_name) if isinstance(per_class, Mapping) else None
                if stats is not None and "s_debt" in stats:
                    s_debt = min(1.0, max(0.0, float(stats["s_debt"])))
                else:
                    # An accepted row without this class's accounting never
                    # claims the debt was applied: re-credit it in full
                    # (fresh stays binary/applied). Records are required to
                    # carry per_class for every lane of the envelope.
                    s_debt = 0.0
                    self._bump("missing_class_stats")
                credit_vals = pc.debt_vals.mul(1.0 - s_debt)
                credit_idx = pc.debt_idx
                if s_debt > 0.0 and pc.debt_norm > 0.0:
                    serviced.add(cls_name)
            else:
                credit_idx = torch.cat([pc.fresh_idx, pc.debt_idx])
                credit_vals = torch.cat([pc.fresh_vals, pc.debt_vals])
            if credit_idx.numel():
                e_flat.index_add_(0, credit_idx, credit_vals)
            norm = float(credit_vals.norm()) if credit_vals.numel() else 0.0
            with self._mlock:
                self._m[f"recredit_norm_last_{cls_name}"] = norm
                self._m[f"recredit_norm_total_{cls_name}"] = self._m.get(f"recredit_norm_total_{cls_name}", 0.0) + norm
        age = self._clock() - pend.created_at
        with self._mlock:
            self._m["pending_age_s_last"] = age
            self._m["pending_age_s_max"] = max(self._m.get("pending_age_s_max", 0.0), age)
            key = "accepted" if accepted else ("late" if disposition == DISPOSITION_LATE else "rejected")
            self._m[key] = self._m.get(key, 0) + 1
        if accepted:
            self._last_accept_at = self._clock()
        self._settle_pending(slot, pend)
        self._age_debt(slot, serviced=serviced)

    def _age_debt(self, slot: _Slot, *, serviced: set) -> None:
        """Per class: a version passed; reset only the classes whose debt was
        actually applied (s_debt > 0 on a non-empty debt lane)."""
        for cls_name in CLASSES:
            if not slot.layout.keys_of_class(cls_name):
                continue
            slot.debt_age_by_class[cls_name] = 0 if cls_name in serviced else slot.debt_age_by_class.get(cls_name, 0) + 1

    @torch.no_grad()
    def _bank_window(self, slot: _Slot, pend: _Pending, *, pub: torch.Tensor | None = None) -> None:
        """Under ``slot.lock``: fold an unsent boundary window (snapshot - Pub)
        into the residual, against the Pub the snapshot was diffed against
        (``pub``; the slot's when None). Idempotent (the snapshot is consumed)."""
        if slot.layout.router:
            return  # absolute parameter snapshots never create displacement debt
        snapshot = pend.snapshot
        if not snapshot:
            return
        pend.snapshot = None
        if self._carrying(slot):
            slot.carried_steps += pend.captured_steps
            slot.carried_tokens += pend.captured_tokens
        self._await_pending_fold(slot)
        e_named = slot.layout.named(slot.e)
        pub_named = slot.layout.named(slot.pub if pub is None else pub)
        for key in slot.layout.key_order:
            # out of place: fp32 params make .float() a view and the snapshot
            # is still the fold base of this version (window_base)
            e_named[key].add_(snapshot[key].float() - pub_named[key].float())
        self._bump("banked_windows")

    def _get_fold_async_pool(self):
        pool = self._fold_async_pool
        if pool is None:
            with self._fold_async_lock:
                pool = self._fold_async_pool
                if pool is None:
                    from concurrent.futures import ThreadPoolExecutor
                    pool = ThreadPoolExecutor(
                        max_workers=2,
                        thread_name_prefix="trunk-fold-async",
                    )
                    self._fold_async_pool = pool
        return pool

    def _record_fold_error(self, slot: _Slot, exc: BaseException) -> FoldError:
        """Latch a fold failure permanently so every subsequent dependent step
        point raises it even if a background worker joined the future first."""
        if isinstance(exc, FoldError):
            err = exc
        else:
            err = FoldError(
                f"fragment {int(slot.fragment_id)}: fold failed: {type(exc).__name__}: {exc}"
            )
            err.__cause__ = exc
        with self._fold_error_lock:
            if self._fold_error is None:
                self._fold_error = err
                self._fatal_protocol_error = err
                self._stop.set()
                self._bump("fold_errors")
            return self._fold_error

    def _note_fold_gather_fallback(self, slot: _Slot, exc: Exception) -> None:
        self._bump("fold_gather_fallbacks")
        if not self._fold_gather_fallback_logged:
            self._fold_gather_fallback_logged = True
            msg = " ".join(str(exc).splitlines()).strip()
            reason = f"{type(exc).__name__}: {msg}" if msg else type(exc).__name__
            line = f"FOLD_GATHER_FALLBACK reason={reason} fragment_id={int(slot.fragment_id)}"
            print(line, flush=True)
            logger.warning(line)

    def check_fold_health(self, *, join_pending: bool = False) -> None:
        """Raise the sticky ``FoldError`` if any fold has failed.

        When ``join_pending=True``, joins all in-flight fold futures across all
        slots before returning so no dependent step point (optimizer update,
        trunk install, checkpoint, or install journal) can observe a half-folded
        state or miss an in-flight fold error.
        """
        err = self._fold_error
        if err is not None:
            raise err
        if join_pending:
            for slot in self._slots:
                with slot.lock:
                    self._await_pending_fold(slot)
        else:
            for slot in self._slots:
                fut = getattr(slot, "pending_fold", None)
                if fut is not None and fut.done():
                    with slot.lock:
                        self._await_pending_fold(slot)
        err = self._fold_error
        if err is not None:
            raise err

    def _await_pending_fold(self, slot: _Slot) -> None:
        """Join any off-thread CPU fold accumulating into ``slot.e``.

        Safe to call while holding ``slot.lock``: ``_finish_fold_cpu`` never
        acquires ``slot.lock`` and owns exclusive write access to ``slot.e``
        only while ``slot.pending_fold`` is set. Never clears ``slot.pending_fold``
        before the future succeeds; any failure is latched on ``self._fold_error``
        and re-raised on every subsequent join or health check.
        """
        fut = getattr(slot, "pending_fold", None)
        if fut is not None:
            try:
                fut.result()
            except Exception as exc:
                err = self._record_fold_error(slot, exc)
                raise err from exc
            slot.pending_fold = None
        err = self._fold_error
        if err is not None:
            raise err

    @torch.no_grad()
    def _capture_fold_inputs(self, slot: _Slot) -> tuple[dict[str, torch.Tensor], bool]:
        """Capture the fragment's live parameter slices into a fresh buffer on
        ``self.device`` before ``swap_installs`` overwrites the aliases.
        Returns ``(cur_named, cross_device_transfer)``."""
        layout = slot.layout
        views = layout.views
        if not views:
            return {}, False
        selects = [view.select(self._progress[view.name]).detach() for view in views]
        src_device = selects[0].device
        src_dtype = selects[0].dtype
        if src_device != self.device and all(s.device == src_device for s in selects):
            try:
                if all(s.dtype == src_dtype for s in selects):
                    dev_stage = self._stage_for(src_device, src_dtype, layout.numel)
                    named_stage = layout.named(dev_stage)
                    torch._foreach_copy_([named_stage[view.key] for view in views], selects)
                else:
                    dev_stage = self._stage_for(src_device, torch.float32, layout.numel)
                    self._foreach_copy_grouped(layout, selects, dev_stage)
                flat_cpu = dev_stage.to(device=self.device, copy=True)
                return layout.named(flat_cpu), True
            except Exception as exc:
                self._note_fold_gather_fallback(slot, exc)
        transferred = any(sel.device != self.device for sel in selects)
        return {
            view.key: sel.to(device=self.device, copy=True)
            for view, sel in zip(views, selects)
        }, transferred

    @torch.no_grad()
    def _finish_fold_cpu(
        self,
        slot: _Slot,
        *,
        cur_named: dict[str, torch.Tensor] | None,
        cur_owned_scratch: bool = False,
        base: dict[str, torch.Tensor] | None,
        pub: torch.Tensor | None,
        scale: float,
        t0: float,
        transfer_ms: float,
        release_sem: bool = False,
    ) -> None:
        """Accumulate captured ``cur - ref`` into ``slot.e`` and update fold metrics.

        Never acquires ``slot.lock`` so callers holding ``slot.lock`` can safely
        join this work via ``_await_pending_fold(slot)``.
        """
        try:
            e_named = slot.layout.named(slot.e)
            pub_named = slot.layout.named(pub) if base is None else None
            threads = int(self.cfg.fold_threads)
            views = slot.layout.views
            norm_sq = 0.0

            def _fold_one_view(view: TensorFragmentView) -> float:
                if cur_named is None:
                    cur_src = view.select(self._progress[view.name]).detach()
                    cur_f = (
                        cur_src.to(device=self.device, dtype=torch.float32, copy=True)
                        if cur_src.dtype == torch.float32 and cur_src.device == self.device
                        else cur_src.to(device=self.device).float()
                    )
                else:
                    cur_src = cur_named[view.key]
                    if cur_src.dtype == torch.float32:
                        # Each view is a disjoint slice of a single-use staging/capture
                        # buffer owned by this fold; mutating in-place avoids
                        # allocating/copying a full fp32 clone per fragment.
                        cur_f = cur_src if cur_owned_scratch else cur_src.clone()
                    else:
                        cur_f = cur_src.float()
                ref_src = base[view.key] if base is not None else pub_named[view.key]
                ref_f = ref_src.float()
                with _intra_op_threads(threads):
                    # Elementwise only inside the block (thread-count independent);
                    # in-place sub_/mul_/pow_ eliminates the third fp32 allocation.
                    cur_f.sub_(ref_f)
                    del ref_f
                    if scale < 1.0:
                        cur_f.mul_(scale)
                    e_named[view.key].add_(cur_f)
                    cur_f.pow_(2)
                return float(cur_f.sum())   # reduction: exact per-view sum

            if (
                self.device.type == "cpu"
                and threads <= 0
                and len(views) > 1
                and slot.layout.numel >= _FOLD_PARALLEL_MIN_NUMEL
            ):
                # Each view touches a disjoint slice of slot.e and runs its own
                # per-view torch.sum() without mutating global torch threads; summing
                # per-view floats in views order is bitwise identical to serial.
                pool = _get_fold_pool()
                for view_norm_sq in pool.map(_fold_one_view, views):
                    norm_sq += view_norm_sq
            else:
                for view in views:
                    norm_sq += _fold_one_view(view)
            with self._mlock:
                self._m["folds"] = self._m.get("folds", 0) + 1
                self._m["fold_norm_last"] = math.sqrt(norm_sq)
                self._m["fold_norm_total"] = self._m.get("fold_norm_total", 0.0) + math.sqrt(norm_sq)
                if scale < 1.0:
                    self._m["contribution_scaled_folds"] = self._m.get("contribution_scaled_folds", 0) + 1
                self._m["fold_ms_last"] = (time.perf_counter() - t0) * 1000.0
                self._m["fold_transfer_ms_last"] = transfer_ms
        except Exception as exc:
            raise self._record_fold_error(slot, exc) from exc
        finally:
            if release_sem:
                self._fold_async_sem.release()

    @torch.no_grad()
    def _fold_progress(self, slot: _Slot, *, async_offload: bool = False) -> None:
        """Under ``slot.lock`` at the overwrite, BEFORE Pub_next is copied
        in: fold theta - base into e. base = this version's last boundary
        snapshot (its window up to the snapshot is already accounted: sent,
        banked or re-credited), else Pub (no boundary this version: the whole
        local progress, e.g. a box catching up). Nothing a box computed is
        dropped by an overwrite; the debt caps pace how fast it lands."""
        self._await_pending_fold(slot)
        t0 = time.perf_counter()
        if self._held():
            self._drop_carried(slot)
            # Join quarantine: an install lands but the local delta is NOT
            # banked -- nothing computed under quarantine is credited later.
            self._bump("quarantine_folds_dropped")
            with self._mlock:
                self._m["fold_norm_last"] = 0.0
            return
        if self._carrying(slot):
            slot.carried_steps += max(0, slot.c_steps - slot.captured_steps)
            slot.carried_tokens += max(0, slot.c_tokens - slot.captured_tokens)
        base = slot.window_base
        pub = slot.pub if base is None else None
        # Join contribution ramp: folded progress is NEW outward work and is
        # scaled exactly like a boundary offer (the remainder dropped), so the
        # ramp cannot be bypassed through the fold/debt lane (Review #10).
        scale = 1.0
        if self._contribution_scale is not None:
            scale = float(self._contribution_scale(int(self._step)))
            if not (0.0 <= scale <= 1.0) or not math.isfinite(scale):
                raise TrunkLearnerError(f"contribution scale {scale!r} outside [0, 1]")
        if async_offload and self._async_fold_enabled and self.device.type == "cpu":
            self._fold_async_sem.acquire()
            try:
                cur_named, transferred = self._capture_fold_inputs(slot)
                transfer_ms = (time.perf_counter() - t0) * 1000.0 if transferred else 0.0
                pool = self._get_fold_async_pool()
                slot.pending_fold = pool.submit(
                    self._finish_fold_cpu,
                    slot,
                    cur_named=cur_named,
                    cur_owned_scratch=True,
                    base=base,
                    pub=pub,
                    scale=scale,
                    t0=t0,
                    transfer_ms=transfer_ms,
                    release_sem=True,
                )
            except BaseException:
                self._fold_async_sem.release()
                raise
            return
        cur_named = None
        cur_owned_scratch = False
        transfer_ms = 0.0
        if self.cfg.install_foreach or self._needs_cross_device_gather(slot):
            # ONE fused gather on the calling thread into persistent staging
            # vectors + ONE DtoH transfer to self.device, avoiding per-view
            # synchronous transfers and multi-thread CUDA driver lock contention
            # inside the CPU trunk-fold pool even when install_foreach=False.
            try:
                cur_named = self._gather_current_native(slot)
                if cur_named is not None:
                    cur_owned_scratch = True
                    transfer_ms = (time.perf_counter() - t0) * 1000.0
            except Exception as exc:
                self._note_fold_gather_fallback(slot, exc)
                cur_named = None
                cur_owned_scratch = False
        self._finish_fold_cpu(
            slot,
            cur_named=cur_named,
            cur_owned_scratch=cur_owned_scratch,
            base=base,
            pub=pub,
            scale=scale,
            t0=t0,
            transfer_ms=transfer_ms,
            release_sem=False,
        )

    # ------------------------------------------- batched transfers (flag) --
    def _stage_for(self, device: torch.device, dtype: torch.dtype, numel: int) -> torch.Tensor:
        """Persistent per-(device, dtype) staging vector, grown to the
        largest fragment seen (MESH_TRUNK_INSTALL_FOREACH). Training thread
        only; reused install after install on the same stream."""
        key = (torch.device(device), dtype)
        stage = self._stages.get(key)
        if stage is None or stage.numel() < numel:
            stage = torch.empty(int(numel), dtype=dtype, device=key[0])
            self._stages[key] = stage
        return stage[:int(numel)]

    @torch.no_grad()
    def _snapshot_slot_views(self, slot: _Slot) -> dict[str, torch.Tensor]:
        """Snapshot a fragment's live parameter slices onto ``self.device``.

        When ``install_foreach`` is enabled and parameters live on another
        device (e.g. CUDA -> CPU), gather all same-dtype views into one device
        staging vector via ``_foreach_copy_`` and issue ONE transfer instead of
        one synchronous copy per view. Output tensors are bitwise identical.
        """
        views = slot.layout.views
        if self.cfg.install_foreach and views:
            selects = [view.select(self._progress[view.name]).detach() for view in views]
            src_device = selects[0].device
            src_dtype = selects[0].dtype
            if (
                src_device != self.device
                and all(s.device == src_device and s.dtype == src_dtype for s in selects)
            ):
                stage = self._stage_for(src_device, src_dtype, slot.layout.numel)
                named_stage = slot.layout.named(stage)
                torch._foreach_copy_([named_stage[v.key] for v in views], selects)
                flat_dst = stage.to(device=self.device, copy=True)
                return slot.layout.named(flat_dst)
        snapshot = {}
        for view in views:
            sel = view.select(self._progress[view.name])
            snapshot[view.key] = sel.detach().to(device=self.device, copy=True)
        return snapshot

    def _needs_cross_device_gather(self, slot: _Slot) -> bool:
        """True when ``slot``'s progress tensors live on a different device than
        ``self.device`` (e.g. CUDA params with CPU state_device)."""
        views = slot.layout.views
        if not views:
            return False
        return self._progress[views[0].name].device != self.device

    @staticmethod
    def _foreach_copy_grouped(
        layout: FragmentLayout,
        selects: Sequence[torch.Tensor],
        dst_stage: torch.Tensor,
    ) -> None:
        """Copy ``selects`` into contiguous ``dst_stage`` via ``torch._foreach_copy_``,
        grouping by source dtype so mixed-dtype fragments issue at most one call per dtype."""
        named_stage = layout.named(dst_stage)
        by_dtype: dict[torch.dtype, tuple[list[torch.Tensor], list[torch.Tensor]]] = {}
        for view, sel in zip(layout.views, selects):
            grp = by_dtype.get(sel.dtype)
            if grp is None:
                grp = by_dtype[sel.dtype] = ([], [])
            grp[0].append(named_stage[view.key])
            grp[1].append(sel)
        for dsts, srcs in by_dtype.values():
            torch._foreach_copy_(dsts, srcs)

    @torch.no_grad()
    def _gather_current_native(self, slot: _Slot) -> dict[str, torch.Tensor] | None:
        """Gather a fragment's live slices (alias 0) onto ``self.device`` in one
        batched transfer, keeping native parameter dtype (e.g. bf16 -> half the
        GPU->CPU transfer bytes and reusing persistent staging vectors) when all
        views share the same device and dtype. Falls back to ``_gather_current_fp32``
        for mixed-dtype fragments. Returns None when already on ``self.device``."""
        layout = slot.layout
        selects = [view.select(self._progress[view.name]).detach() for view in layout.views]
        if not selects:
            return None
        src_device = selects[0].device
        if src_device == self.device:
            return None
        src_dtype = selects[0].dtype
        if all(s.device == src_device and s.dtype == src_dtype for s in selects):
            dev_stage = self._stage_for(src_device, src_dtype, layout.numel)
            named_stage = layout.named(dev_stage)
            torch._foreach_copy_([named_stage[view.key] for view in layout.views], selects)
            cpu_stage = self._stage_for(self.device, src_dtype, layout.numel)
            cpu_stage.copy_(dev_stage)
            return layout.named(cpu_stage)
        return self._gather_current_fp32(slot)

    @torch.no_grad()
    def _gather_current_fp32(self, slot: _Slot) -> dict[str, torch.Tensor] | None:
        """The fragment's live slices (alias 0) as fp32 views on the state
        device: ``_foreach_copy_`` grouped by source dtype into a persistent
        staging vector (exact upcast on the parameters' device), then ONE
        transfer into a persistent state-device buffer. Returns None when the
        parameters already live on the state device or span multiple devices."""
        layout = slot.layout
        selects = [view.select(self._progress[view.name]).detach() for view in layout.views]
        if not selects:
            return None
        src_device = selects[0].device
        if src_device == self.device or not all(s.device == src_device for s in selects):
            return None
        stage = self._stage_for(src_device, torch.float32, layout.numel)
        self._foreach_copy_grouped(layout, selects, stage)
        cpu_stage = self._stage_for(self.device, torch.float32, layout.numel)
        cpu_stage.copy_(stage)
        return layout.named(cpu_stage)

    @staticmethod
    def _raw_bits_view(t: torch.Tensor) -> torch.Tensor:
        if t.dtype in (torch.bfloat16, torch.float16):
            tt = t if t.is_contiguous() else t.contiguous()
            return tt.view(torch.int16)
        if t.dtype == torch.float32:
            tt = t if t.is_contiguous() else t.contiguous()
            return tt.view(torch.int32)
        return t if t.is_contiguous() else t.contiguous()

    @classmethod
    def _record_bits_match(
        cls,
        live: torch.Tensor,
        ref: torch.Tensor,
        dev_mismatches: dict[torch.device, torch.Tensor],
    ) -> bool:
        """Compare ``live`` and ``ref`` raw bits with zero per-view CUDA syncs.

        Returns False immediately on CPU mismatch or shape/dtype mismatch.
        On non-CPU devices (e.g. CUDA), accumulates into ``dev_mismatches[dev]``
        so the caller performs at most ONE device-to-host sync across all views
        and fragments.
        """
        if live.dtype != ref.dtype or live.shape != ref.shape:
            return False
        lb = cls._raw_bits_view(live)
        rb = cls._raw_bits_view(ref)
        if lb.device.type == "cpu":
            return bool(torch.equal(lb, rb))
        mismatch = (lb != rb).any()
        prev = dev_mismatches.get(lb.device)
        dev_mismatches[lb.device] = mismatch if prev is None else (prev | mismatch)
        return True

    @torch.no_grad()
    def _install_foreach(
        self,
        slot: _Slot,
        pub_next: torch.Tensor,
        *,
        verify_mismatches: dict[torch.device, torch.Tensor] | None = None,
    ) -> bool:
        """Batched form of the per-view alias copy in ``swap_installs``
        (MESH_TRUNK_INSTALL_FOREACH): ONE transfer of ``pub_next`` per
        target device into a staging vector, then ``_foreach_copy_`` per
        (device, dtype) group -- the same ``copy_`` with the same bf16->
        target-dtype conversion, issued once. Called under ``slot.lock``
        inside the swap critical section, on the training thread.

        When ``verify_mismatches`` is provided for a non-router slot, verifies
        primary-alias (``self._aliases[0]``) raw bits against the already-staged
        ``src_flat`` right after ``_foreach_copy_`` without a second transfer or
        per-view CUDA sync.
        """
        layout = slot.layout
        groups: dict[tuple, tuple[list, list]] = {}
        primary = self._aliases[0] if self._aliases else None
        primary_checks: list[tuple[torch.device, torch.Tensor, str]] = []
        do_verify = verify_mismatches is not None and not layout.router and primary is not None
        for view in layout.views:
            for alias in self._aliases:
                if view.name not in alias:
                    continue
                target = view.select(alias[view.name])
                key = (target.device, target.dtype)
                entry = groups.get(key)
                if entry is None:
                    entry = groups[key] = ([], [])
                entry[0].append(target)
                entry[1].append(view.key)
                if do_verify and alias is primary:
                    primary_checks.append((target.device, target, view.key))
        named_by_device: dict = {}
        for (device, _dtype), (targets, keys) in groups.items():
            named = named_by_device.get(device)
            if named is None:
                if device == pub_next.device:
                    src_flat = pub_next
                else:
                    src_flat = self._stage_for(device, pub_next.dtype, layout.numel)
                    src_flat.copy_(pub_next)
                named = named_by_device[device] = layout.named(src_flat)
            torch._foreach_copy_(targets, [named[k] for k in keys])
        if not do_verify:
            return False
        wire_dtype = pub_next.dtype
        for device, target, vkey in primary_checks:
            live = target.detach()
            if live.dtype != wire_dtype:
                live = live.to(dtype=wire_dtype)
            if not self._record_bits_match(live, named_by_device[device][vkey], verify_mismatches):
                return False
        return len(primary_checks) == len(layout.views)

    # -------------------------------------------------------------- installs

    def poll_installs(self) -> list[InstallReady]:
        out = []
        for slot in self._slots:
            with slot.lock:
                ready = slot.ready
                if ready is None:
                    continue
                out.append(
                    InstallReady(
                        fragment_id=slot.fragment_id,
                        version=ready.version,
                        digest=ready.digest,
                        kind=ready.kind,
                        ready_at=ready.ready_at,
                    )
                )
        return out

    def _bound_router_captures(self, slot: _Slot) -> None:
        """Under ``slot.lock``: a record can still name at most two of this
        box's captures -- the pending one and the previous boundary's (one
        admitted offer per node per open round, plus the lag round) -- and only
        while their base is current or current-1. Everything else is dead and
        released here, so sub-quorum rounds, a lost lease or a relay outage never
        accumulate 19 MB snapshots (counted: ``router_captures_dropped``)."""
        floor = int(slot.version) - 1
        keep = [oid for oid in slot.router_captures
                if slot.router_capture_versions.get(oid, -1) >= floor][-2:]
        if slot.pending is not None and slot.pending.offer_id in slot.router_captures and slot.pending.offer_id not in keep:
            keep = keep[-1:] + [slot.pending.offer_id]
        dropped = len(slot.router_captures) - len(keep)
        if dropped:
            slot.router_captures = {oid: slot.router_captures[oid] for oid in keep}
            slot.router_capture_versions = {oid: slot.router_capture_versions[oid] for oid in keep}
            self._bump("router_captures_dropped", dropped)

    @torch.no_grad()
    def family_install_count(self) -> int:
        """r35: installs landed on the router family fragment (0 without a family fragment)."""
        total = 0
        for slot in getattr(self, "_slots", ()):
            if getattr(slot.layout, "router", False):
                total += int(getattr(slot, "installs", 0))
        return total

    def _move_router_captures(self, slot: _Slot, staged: "_Ready", shifted: bool) -> None:
        """Under ``slot.lock``, after a router_avg install: the anchor-move rule
        for absolute snapshots. A capture the home may still admit (base >=
        installed version - 1, not the one this record consumed) moves by the
        same shift the parameters took (Pub_new - anchor), so its later install
        re-applies exactly the work done since that capture; every other capture
        is dead. An install without an anchor (hydrate, late box) keeps none."""
        keep: dict = {}
        if shifted and staged.kind == INSTALL_UPDATE and slot.router_anchor is not None:
            named_next = slot.layout.named(staged.pub_next)
            floor = int(staged.version) - 1
            for offer_id, snapshot in slot.router_captures.items():
                if offer_id == slot.router_anchor_consumed or slot.router_capture_versions.get(offer_id, -1) < floor:
                    continue
                keep[offer_id] = {
                    key: value + (named_next[key].to(device=value.device, dtype=torch.float32)
                                  - slot.router_anchor[key].to(device=value.device, dtype=torch.float32))
                    for key, value in snapshot.items()
                }
        elif slot.pending is not None and slot.pending.offer_id in slot.router_captures:
            # No anchor to move against: the pending capture cannot be re-applied.
            self._settle_pending(slot, slot.pending)
            self._bump("router_pending_dropped")
        slot.router_captures = keep
        slot.router_capture_versions = {k: v for k, v in slot.router_capture_versions.items() if k in keep}

    @torch.no_grad()
    def swap_installs(
        self,
        ready: Sequence[InstallReady],
        *,
        verify_bits: bool = False,
    ) -> list[InstallReady]:
        """Trainer thread, at the model-safe point. Swaps every listed
        fragment's slice of every alias in ONE critical section, then the
        DD overwrite bookkeeping: Pub := Pub_next, version, counters reset.
        Returns the items that were actually installed (a superseded or
        replaced ``ready`` item is skipped and NOT returned): the node fan-out
        and every install counter must follow this list, never ``ready``
        (r35 review: followers counted installs the leader skipped)."""
        self.check_fold_health(join_pending=True)
        now = self._clock()
        installed: list[InstallReady] = []
        fold_ns = 0
        self._last_swap_verified_digests = {}
        verify_mismatches: dict[torch.device, torch.Tensor] | None = {} if verify_bits else None
        verified_candidates: list[tuple[int, int, str]] = []
        with self._swap_lock:
            for item in ready:
                slot = self._slots[int(item.fragment_id)]
                with slot.lock:
                    staged = slot.ready
                    if staged is None or staged.version != item.version or staged.digest != item.digest:
                        continue
                    # the returned metadata describes what was INSTALLED (a hydrate may have replaced an
                    # update at the same version/digest between poll and swap): followers fan out on it
                    installed.append(item if getattr(item, "kind", None) == getattr(staged, "kind", None)
                                     else dataclasses.replace(item, kind=staged.kind))
                    router_delta = None
                    if slot.layout.router:
                        if staged.kind == INSTALL_UPDATE and slot.router_anchor is not None:
                            router_delta = {v.key: v.select(self._progress[v.name]).detach().float().clone()
                                            - slot.router_anchor[v.key].to(self._progress[v.name].device).float()
                                            for v in slot.layout.views}
                    fold_on_install = self.cfg.fold_on_install or (
                        self.cfg.terminal_drain and getattr(self, '_terminal_flush_active', False))
                    if not slot.layout.router and fold_on_install and staged.kind != INSTALL_HYDRATE:
                        _t_fold = time.perf_counter_ns()
                        self._fold_progress(slot, async_offload=True)
                        fold_ns += time.perf_counter_ns() - _t_fold
                    if self._carrying(slot) and not fold_on_install and staged.kind != INSTALL_HYDRATE:
                        self._ledger_tokens(slot, max(0, slot.c_tokens - slot.captured_tokens))
                    if staged.kind == INSTALL_HYDRATE:
                        self._drop_carried(slot)
                    if self._carrying(slot) or self.cfg.terminal_drain:
                        slot.captured_steps = slot.captured_tokens = 0
                    slot.window_base = None
                    _t_copy = time.perf_counter()
                    slot_verified = False
                    if self.cfg.install_foreach:
                        slot_verified = self._install_foreach(
                            slot,
                            staged.pub_next,
                            verify_mismatches=verify_mismatches,
                        )
                    else:
                        named = slot.layout.named(staged.pub_next)
                        primary = self._aliases[0] if self._aliases else None
                        all_ok = bool(verify_bits and not slot.layout.router and primary is not None)
                        checked = 0
                        wire_dtype = staged.pub_next.dtype
                        for view in slot.layout.views:
                            src = named[view.key]
                            for alias in self._aliases:
                                if view.name not in alias:
                                    continue
                                target = view.select(alias[view.name])
                                src_cast = src.to(device=target.device, dtype=target.dtype)
                                target.copy_(src_cast)
                                if all_ok and alias is primary and verify_mismatches is not None:
                                    live = target.detach()
                                    if live.dtype != wire_dtype:
                                        live = live.to(dtype=wire_dtype)
                                    ref_w = src_cast if src_cast.dtype == wire_dtype else src.to(device=target.device, dtype=wire_dtype)
                                    if self._record_bits_match(live, ref_w, verify_mismatches):
                                        checked += 1
                                    else:
                                        all_ok = False
                        slot_verified = bool(all_ok and checked == len(slot.layout.views))
                    if slot.layout.router:
                        if router_delta is not None:
                            seen_targets = set()
                            for view in slot.layout.views:
                                for alias in self._aliases:
                                    if view.name in alias and id(alias[view.name]) not in seen_targets:
                                        target = view.select(alias[view.name])
                                        target.add_(router_delta[view.key].to(target.device))
                                        seen_targets.add(id(alias[view.name]))
                        slot.router_installed = slot.layout.flatten(
                            {v.key: v.select(self._progress[v.name]) for v in slot.layout.views},
                            dtype=torch.float32, device="cpu")
                        self._move_router_captures(slot, staged, router_delta is not None)
                        slot.router_anchor = None
                        slot.router_anchor_consumed = None
                    with self._mlock:
                        self._m["install_copy_ms_last"] = (time.perf_counter() - _t_copy) * 1000.0
                    slot.pub = staged.pub_next
                    slot.version = staged.version
                    slot.digest = staged.digest
                    # Never lowered: a hydrate that replayed no record (term unknown) keeps the term held.
                    slot.record_term = max(int(slot.record_term), int(staged.term) if staged.term is not None else 0)
                    if slot_verified:
                        verified_candidates.append((int(slot.fragment_id), int(staged.version), str(staged.digest)))
                    slot.c_tokens = 0
                    slot.c_steps = 0
                    slot.ready = None
                    slot.anchored = True
                    if staged.kind == INSTALL_FINAL:
                        slot.final_installed = True
                        slot.final_version = staged.version
                        self._bump("final_installed")
                    if staged.kind == INSTALL_HYDRATE:
                        if slot.pending is not None:
                            self._settle_pending(slot, slot.pending)
                            self._bump("pending_dropped_by_hydrate")
                        slot.job = None
                        self._await_pending_fold(slot)
                        slot.e.zero_()
                        slot.debt_age_by_class.clear()
                        slot.leak_streak_by_class.clear()
                        slot.hydrating = False
                        slot.hydrate_started_at = None
                        slot.hydrate_needed_since = None
                        slot.needs_hydrate = False
                        slot.hydrate_reason = ""
                        slot.rewarm_until = self._step + self.cfg.rewarm_steps if self.cfg.rewarm_steps > 0 and not slot.layout.router else None
                        if self._on_reset is not None and not slot.layout.router:
                            self._on_reset(slot.fragment_id, slot.layout.views)
                        self._bump("hydrates_completed")
                    latency = now - staged.ready_at
                    slot.installs += 1
                    with self._mlock:
                        self._m["installs"] += 1
                        self._m["install_latency_s_last"] = latency
                        self._m["install_latency_s_max"] = max(self._m["install_latency_s_max"], latency)
            if verify_bits and verified_candidates:
                any_dev_mismatch = (
                    any(bool(flag.item()) for flag in verify_mismatches.values())
                    if verify_mismatches
                    else False
                )
                if not any_dev_mismatch:
                    self._last_swap_verified_digests = {
                        fid: (ver, dig) for fid, ver, dig in verified_candidates
                    }

        self._last_swap_fold_ns = fold_ns
        return installed

    def hydrate_needed(self) -> list[int]:
        now = self._clock()
        out = []
        for slot in self._slots:
            with slot.lock:
                if slot.needs_hydrate and not slot.hydrating:
                    if now < slot.hydrate_retry_at:
                        self._bump("hydrate_retries_deferred")
                        continue
                    if self._fetch_blocked(slot):
                        self._bump("fetch_budget_skips")
                        continue
                    out.append(slot.fragment_id)
        return out

    def request_hydrate(self, fragment_ids: Sequence[int] | None = None, reason: str = "requested") -> None:
        """Flag fragments for hydrate (join: all fragments)."""
        ids = self.fragment_ids if fragment_ids is None else [int(p) for p in fragment_ids]
        for p in ids:
            slot = self._slots[p]
            with slot.lock:
                self._flag_hydrate(slot, reason)

    def run_hydrate(self, fragment_ids: Sequence[int]) -> int:
        # One recovery batch at a time, with bounded parallel downloads within
        # it. Concurrent callers leave flags pending for the next worker pass.
        if not self._hydrate_run_lock.acquire(blocking=False):
            return 0
        try:
            return self._run_hydrate(tuple(dict.fromkeys(fragment_ids)))
        finally:
            self._hydrate_run_lock.release()

    def _run_hydrate(self, fragment_ids: Sequence[int]) -> int:
        """Fence old sends, then validate into a shadow buffer. EF and the
        pending window are retained on failed downloads; destructive recovery
        bookkeeping commits only with the trainer's INSTALL_HYDRATE swap."""
        ids = []
        for p in (int(x) for x in fragment_ids):
            slot = self._slots[p]
            try:
                head_version, head_digest = self.transport.head(p)
            except Exception:  # noqa: BLE001
                self._bump("transport_errors")
                with slot.lock:
                    slot.hydrate_retry_at = self._clock() + self.cfg.hydrate_retry_s
                continue
            if head_is_unknown(head_version, head_digest):
                # No publication to hydrate from: a box at genesis is already
                # at head; no incarnation bump, no pending drop, no re-warm.
                with slot.lock:
                    slot.needs_hydrate = False
                    slot.hydrate_reason = ""
                self._bump("hydrate_skipped_unknown_head")
                continue
            ids.append(p)
        if not ids:
            return 0
        now = self._clock()
        with self._fence_lock:
            # Serialized with every send fence: a send decided before this
            # point carries the old incarnation (the home fences it), one
            # decided after sees the bump and cancels itself.
            with self._inc_lock:
                if not self.cfg.fragment_hydrate:
                    self._incarnation += 1
                incarnation = self._incarnation
        # Publish the new incarnation and ask in-flight older RPCs to stop
        # BEFORE the local reset: the shortest possible window for an old
        # envelope to land unnoticed.
        if self._on_incarnation is not None and not self.cfg.fragment_hydrate:
            self._on_incarnation(incarnation)
        if not self.cfg.fragment_hydrate:
            self._cancel_inflight_before(incarnation)
        with self._fence_lock:
            for p in ids:
                slot = self._slots[p]
                with slot.lock:
                    if self.cfg.fragment_hydrate:
                        slot.fragment_generation += 1
                    if slot.pending is not None:
                        self._request_cancel(slot.pending.offer_id)
                    slot.ready = None
                    slot.hydrating = True
                    slot.needs_hydrate = False
                    slot.hydrate_started_at = now
                    if slot.hydrate_needed_since is None:
                        slot.hydrate_needed_since = now
                self._bump("hydrates_started")
        if self.cfg.hydrate_jitter_s > 0.0:
            self._sleep(self._rng.uniform(0.0, self.cfg.hydrate_jitter_s))   # spread a fleet-wide hydrate storm
        def download(p) -> int:
            slot = self._slots[p]
            try:
                self._hydrate_one(slot)
                return 1
            except Exception as exc:  # noqa: BLE001 - retried after the back-off
                self._bump("hydrate_failures")
                with slot.lock:
                    slot.hydrating = False
                    slot.needs_hydrate = True
                    slot.hydrate_reason = "retry"
                    slot.hydrate_retry_at = self._clock() + self.cfg.hydrate_retry_s
                    since = slot.hydrate_needed_since
                _log_event("trunk_HYDRATE_FAILED", {
                    "fragment": slot.fragment_id, "error": str(exc)[:200], "version": slot.version,
                    "needed_since": since, "node": self.node_id,
                })
                return 0
        if self.cfg.hydrate_workers == 1:
            return sum(download(p) for p in ids)
        from concurrent.futures import ThreadPoolExecutor
        with _mesh_threads.ThreadPoolExecutor(max_workers=self.cfg.hydrate_workers, thread_name_prefix='trunk-hydrate-fetch') as pool:
            return sum(pool.map(download, ids))

    def set_hydrate_unpaced(self, unpaced: bool) -> bool:
        """Lift (True) or restore (False) the ``hydrate_mbps`` budget; returns the
        previous setting. Joiner-only (mesh/runtime/join_hydration.hydrate_trunk,
        D5 2026-09-23): the budget protects a TRAINING box's bandwidth, and a
        joiner before arming has no training to protect -- at 12 Mbit/s its
        pre-arm trunk pull was capped at ~1.35 GB per 900 s. The debt of an
        unpaced transfer is never charged to later paced ones."""
        previous = bool(getattr(self, "_hydrate_unpaced", False))
        with self._download_lock:
            self._hydrate_unpaced = bool(unpaced)
            if not unpaced:
                self._download_ready = min(self._download_ready, self._clock())
        return previous

    def _hydrate_budget_mbps(self) -> float:
        return 0.0 if getattr(self, "_hydrate_unpaced", False) else float(self.cfg.hydrate_mbps)

    def _pace_before(self) -> None:
        """Sleep, BEFORE the next transfer, the budget debt of the previous one
        (``hydrate_mbps``): the average hydrate rate never exceeds the budget."""
        mbps = self._hydrate_budget_mbps()
        if mbps <= 0.0:
            return
        with self._download_lock:
            delay = max(0., self._download_ready - self._clock())
        if delay:
            self._sleep(delay)

    def _note_download(self, nbytes: int) -> None:
        with self._download_lock:
            self._last_download_at = self._clock()
            self._last_download_bytes = int(nbytes)
            mbps = self._hydrate_budget_mbps()
            if mbps > 0:
                self._download_ready = max(self._download_ready, self._last_download_at) + nbytes * 8 / (mbps * 1e6)
        self._bump("bytes_received", int(nbytes))

    def _decode_absolute(self, slot: _Slot, blob: bytes) -> torch.Tensor:
        """Absolute encodings accepted (contract with S1a/S3): (a) a trunk
        state blob (``MTS1``) with one bf16 entry per layout key at the slice
        shapes; (b) a trunk state blob with a SINGLE bf16 entry (any name,
        e.g. the checkpoint's ``"pub"``) of the fragment's flat numel;
        (c) raw bf16 bytes of the flat vector. dtype / shape / numel are
        validated here and the digest is always recomputed from the bytes."""
        layout = slot.layout
        dtype = router_avg.wire_dtype_of(layout)   # r35: fp32 for a quantile router family fragment
        if bytes(blob[:4]) == b"MTZB":
            # sealed publication_zstd_level: the relay served the absolute through zstd. Unwrapped under
            # the bound of this fragment before anything of the declared size is allocated; what is
            # inside is then read, checked and digested exactly as an absolute always is.
            from mesh.runtime.trunk_syncer import zblob as _zb
            try:
                blob = _zb.unwrap(blob, numel=int(layout.numel))
            except _zb.ZBlobError as exc:
                raise HydrateError(f"compressed absolute refused: {exc}") from exc
        if blob[:4] == STATE_MAGIC:
            fid, tensors = decode_state_blob(blob)
            if int(fid) != int(layout.fragment_id):
                raise HydrateError(f"absolute names fragment {fid}, expected {layout.fragment_id}")
            if all(k in tensors for k in layout.key_order):
                for key, shape in zip(layout.key_order, layout.shapes):
                    t = tensors[key]
                    if t.dtype != dtype or tuple(t.shape) != shape:
                        raise HydrateError(f"absolute entry {key!r}: {t.dtype} {tuple(t.shape)} != {dtype} {shape}")
                return layout.flatten(tensors, dtype=dtype, device=self.device)
            if len(tensors) == 1:
                (t,) = tensors.values()
                if t.dtype != dtype or int(t.numel()) != layout.numel:
                    raise HydrateError(f"absolute single entry: {t.dtype} numel {t.numel()} != {dtype} {layout.numel}")
                return t.detach().reshape(-1).clone().to(self.device)
            missing = [k for k in layout.key_order if k not in tensors]
            raise HydrateError(f"absolute lacks keys {missing[:3]}")
        esize = torch.empty((), dtype=dtype).element_size()
        if len(blob) != layout.numel * esize:
            raise HydrateError(f"absolute has {len(blob)} bytes, expected {layout.numel * esize} ({dtype})")
        if dtype is torch.bfloat16:
            flat = torch.frombuffer(bytearray(blob), dtype=torch.int16).view(torch.bfloat16)
        else:
            flat = torch.frombuffer(bytearray(blob), dtype=dtype)
        return flat.clone().to(self.device)

    def set_hydrate_rpc_policy(self, policy: dict | None) -> dict | None:
        """Install (or clear with None) the blob-read policy the HYDRATE workers run under
        (join D5: ``{stall_s, progress, max_s}`` -> ``transport.blob_policy``, entered on each
        worker thread only, never on the poll thread); returns the previous policy."""
        previous = getattr(self, "_hydrate_rpc_policy", None)
        self._hydrate_rpc_policy = dict(policy) if policy else None
        return previous

    def _hydrate_one(self, slot: _Slot) -> None:
        policy = getattr(self, "_hydrate_rpc_policy", None)
        scope = getattr(self.transport, "blob_policy", None) if policy else None
        if not callable(scope):
            return self._hydrate_one_inner(slot)
        with scope(**policy):
            return self._hydrate_one_inner(slot)

    def _hydrate_one_inner(self, slot: _Slot) -> None:
        """Absolute once, then the retained suffix; re-read the head after
        every replay and keep replaying until no newer head is observed.
        Bounded by retention: a head that outruns the replay drops the
        suffix out of retention, the gap raises, and the next attempt
        starts from a fresh absolute."""
        p = slot.fragment_id
        from types import SimpleNamespace
        policy_slot = SimpleNamespace(fragment_id=p, density_policy=None, layout=slot.layout,
                                      p1_stamp_version=-1, p1_close_wall=0.0,
                                      cov_version=-1, cov_m=1, cov_rot=0, cov_salt=None)
        final_seen = False
        hydrated_term: int | None = None       # the highest term among the records this hydrate replayed
        signed = self._signed_terms()
        replayed: list = []                    # record signatures in use: the records this hydrate replayed
        with slot.lock:
            installed_version, installed_digest, reason = slot.version, slot.digest, slot.hydrate_reason
            drop_pending = slot.pending if self._carrying(slot) else None
        fork_reasons = ("digest", "prev_digest", "fork", "final_fork", "requested", "retry")
        head_version, _head_digest = self.transport.head(p)
        head_version = int(head_version)
        if head_version < installed_version:
            # A stale mirror can never roll the box back.
            self._note_stale_head(slot, head_version)
            self._bump("stale_mirror_rollbacks_refused")
            raise HydrateError(f"fragment {p}: head {head_version} is behind the installed {installed_version}")
        if head_version > installed_version and reason not in fork_reasons:
            # A healthy box that is merely behind: the chain served must EXTEND
            # its installed state (record installed+1 names its digest), else
            # this relay serves a foreign lineage.
            if hasattr(self.transport, 'capture_policy_record'):
                nxt = self.transport.capture_policy_record(p, installed_version + 1)
            else:
                records = self.transport.poll_records(p, installed_version)
                nxt = next((r for r, _b in records if int(r.version) == installed_version + 1), None)
            if nxt is not None and str(nxt.prev_digest) != installed_digest:
                self._bump("stale_lineage_refused")
                with self._mlock:
                    self._m["stale_mirror_alarm"] = 1
                raise HydrateError(f"fragment {p}: served chain does not extend the installed digest")
        self._pace_before()
        version, blob = self.transport.fetch_absolute(p, head_version)
        version = int(version)
        if version > head_version:
            raise HydrateError(f"absolute {version} is beyond head {head_version}")
        if self.cfg.density_policy or self.cfg.p1_partial or self.cfg.coverage_spread:
            if version == 0:
                policy_slot.density_policy = DensityPolicy(0, 0, self.cfg.density_at(0),
                                                     self.cfg.densities_at(0)[CLASS_AVG])
            else:
                record = self.transport.capture_policy_record(p, version)
                self._note_record_stats(policy_slot, record)
        self._note_download(len(blob))
        self._note_fetch(slot, len(blob))
        flat = self._decode_absolute(slot, blob)
        digest = self._digest_fn(flat, slot.layout)
        rounds = 0
        while True:
            while version < head_version:
                self._pace_before()
                records = self.transport.poll_records(p, version)
                self._note_download(sum(len(b) for _r, b in records if b))
                self._note_fetch(slot, sum(len(b) for _r, b in records if b))
                progressed = False
                for record, rblob in records:
                    candidate_version = int(record.version)
                    if candidate_version <= version:
                        continue
                    # A page may contain committed records newer than the
                    # initial head probe. Validate and consume each once; the
                    # final head read confirms the complete replay.
                    if candidate_version != version + 1:
                        raise HydrateError(f"fragment {p}: no record for version {version + 1} (retention)")
                    if str(record.prev_digest) != digest:
                        raise HydrateError(f"fragment {p}: prev_digest mismatch at {version + 1}")
                    if str(record.kind) == KIND_UPDATE and bool(record.blob_cid):
                        if rblob is None:
                            raise HydrateError(f"fragment {p}: blob {version + 1} not served")
                        flat = self._install(flat, rblob)
                        digest = self._digest_fn(flat, slot.layout)
                        self._count_container(rblob)
                    if digest != str(record.digest):
                        raise HydrateError(f"fragment {p}: digest mismatch at {version + 1}")
                    self._note_record_stats(policy_slot, record)
                    if _is_final_record(record):
                        final_seen = True
                    record_term = getattr(record, "term", None)
                    if record_term is not None:
                        hydrated_term = max(int(record_term), hydrated_term if hydrated_term is not None else 0)
                    if signed:
                        replayed.append(record)
                    version = candidate_version
                    progressed = True
                if not progressed:
                    raise HydrateError(f"fragment {p}: no record for version {version + 1} (retention)")
            new_head, new_digest = self.transport.head(p)
            new_head = int(new_head)
            if new_head == version:
                if digest != str(new_digest):
                    raise HydrateError(f"fragment {p}: head digest mismatch at {version}")
                break
            if new_head < version:
                self._note_stale_head(slot, new_head)
                raise HydrateError(f"fragment {p}: head rolled back to {new_head} during hydrate")
            head_version = new_head
            rounds += 1
            self._bump("hydrate_head_moved")
            if rounds > max(8, 4 * self.cfg.keep_blobs):
                raise HydrateError(f"fragment {p}: head kept moving during hydrate")
        landed = None
        if signed:
            # The absolute and the head are whatever the relay served. What makes the hydrated state one a
            # home published is a record with a verified signature for exactly this version and digest;
            # the term rule is then applied to that record under the slot lock below.
            landed = replayed[-1] if replayed and int(replayed[-1].version) == version else None
            if landed is None and version > 0:
                at_head = self.transport.poll_records(p, version - 1, max_records=1, include_blobs=False)
                landed = next((r for r, _b in at_head if int(r.version) == version), None)
                if landed is not None:
                    replayed.append(landed)
                    hydrated_term = max(int(landed.term), hydrated_term if hydrated_term is not None else 0)
            if version > 0 and (landed is None or str(landed.digest) != digest
                                or int(getattr(landed, "run_epoch", self.run_epoch)) != self.run_epoch):
                self._bump("hydrate_refused_term")
                raise HydrateError(f"fragment {p}: no signed record for the hydrated version {version}")
            if version == 0 and (installed_version != 0 or digest != installed_digest):
                self._bump("hydrate_refused_term")
                raise HydrateError(f"fragment {p}: an unsigned version 0 that is not this learner's genesis")
        drop_accepted = None
        if drop_pending is not None and version > drop_pending.version:
            try:
                disposition_record = self.transport.capture_policy_record(p, drop_pending.version + 1)
                row = next((r for r in disposition_record.contributors
                            if str(r.offer_id) == drop_pending.offer_id and int(r.node_id) == self.node_id), None)
                drop_accepted = bool(row is not None and str(row.disposition) == DISPOSITION_ACCEPTED
                                     and disposition_record.kind == KIND_UPDATE
                                     and (getattr(row, 'per_class', None) or {})
                                     and (disposition_record.digest != disposition_record.prev_digest
                                          or disposition_record.stats.get('pub.numerical_carry', 0.)))
            except Exception:  # no retained record can admit this old offer
                drop_accepted = False
            if signed and drop_accepted:
                # "It was merged" is believed only from the chain this hydrate landed on. The record just
                # read is signed by A registered home key, which a deposed home's still is: a relay can
                # answer with the version that home signed on its own, where the offer has another fate.
                with slot.lock:
                    for seen in replayed:
                        self._note_signed_record(slot, seen)
                if not self._on_current_chain(slot, disposition_record, replayed):
                    drop_accepted = False          # as when no record is served: not shown to be merged
                    self._bump("hydrate_disposition_off_chain")
        with slot.lock:
            if not slot.hydrating:
                return
            if version < slot.version:
                self._bump("stale_mirror_rollbacks_refused")
                raise HydrateError(f"fragment {p}: hydrate landed at {version} below the installed {slot.version}")
            if signed and landed is not None:
                # The term rule for a hydrate: it lands only on a record signed at the term this learner
                # holds (which the records it replayed may just have raised). A lower term is a deposed
                # home's chain or a stale relay: wait for a record of the current term.
                for seen in replayed:
                    self._note_signed_record(slot, seen)
                if int(landed.term) != self._fence_term(slot):
                    self._bump("hydrate_refused_term")
                    raise HydrateError(
                        f"fragment {p}: hydrated version {version} is signed at term {int(landed.term)}, "
                        f"below the current term {self._fence_term(slot)}")
            # only a hydrate that lands says anything about the offer it drops (nothing above this line
            # changes the slot or its pending offer)
            if slot.pending is drop_pending and drop_pending is not None:
                drop_pending.accepted_before_drop = drop_accepted
            if self.cfg.density_policy:
                # Publish capture policy together with the validated hydrate.
                # A failed suffix replay must not leave the live slot in a
                # future policy epoch that makes its next retry regress.
                self._note_record_stats(slot, SimpleNamespace(version=version, stats=policy_slot.density_policy.stats()))
            if self.cfg.p1_partial:
                slot.p1_stamp_version = policy_slot.p1_stamp_version
                slot.p1_close_wall = policy_slot.p1_close_wall
            if self.cfg.coverage_spread:
                # the strata count of the hydrated version comes from ITS record (never from the policy shim above)
                slot.cov_version = int(policy_slot.cov_version)
                slot.cov_m = int(policy_slot.cov_m)
                slot.cov_rot = int(policy_slot.cov_rot)
                slot.cov_salt = policy_slot.cov_salt
            if final_seen:
                slot.sealed = True
            slot.ready = _Ready(
                pub_next=flat, version=version, digest=digest, kind=INSTALL_HYDRATE,
                ready_at=self._clock(), blob_bytes=len(blob), term=hydrated_term,
            )
            slot.fetch_bytes = 0
            slot.fetch_breaches = 0

    # ------------------------------------------------------------- settle

    def terminal_flush(self, *, timeout_s: float | None = None) -> None:
        """Once per run, offer each non-router tail within one period.

        Encoded/UNCERTAIN pending offers retain their slot until a record and
        install. Dispatch is fenced at the deadline; all flush-owned workers
        are joined before FINAL polling. Cleanup can overrun that deadline if
        an encoder or record transport call blocks.
        """
        if not self.cfg.terminal_drain or getattr(self, '_terminal_flush_started', False):
            return
        self._terminal_flush_started = True
        self._enter_terminal_flush()
        wait = self.cfg.terminal_flush_wait_s
        if wait is None:
            wait = self.cfg.H * self.step_s_ema() + self.cfg.p1_margin_s
        if timeout_s is not None:
            wait = max(0.0, float(timeout_s))
        started_at = self._clock()
        deadline = started_at + wait
        self._terminal_flush_deadline = deadline
        remaining = {s.fragment_id for s in self._slots if not s.layout.router and not s.sealed}
        attempted: dict[int, _Pending] = {}
        stop = threading.Event()
        workers = []
        if wait > 0:
            # Encode independent fragments in parallel, within the existing lane cap.
            offer_workers = max(1, self.cfg.max_inflight_sends)
            targets = [(self._poll_thread, self._run_polls, "trunk-terminal-polls")]
            targets += [(self._thread if i == 0 else None, self._run_offers,
                         "trunk-terminal-offers") for i in range(offer_workers)]
            for existing, target, name in targets:
                if existing is None:
                    worker = _mesh_threads.Thread(target=target, args=(stop,), name=name, daemon=True)
                    workers.append(worker)
                    worker.start()
        interval = 0.01
        try:
            for _ in range(max(1, math.ceil(wait / interval))):
                if self._clock() >= deadline or not remaining:
                    break
                for worker in workers:
                    worker.join(timeout=0.001)
                ready = self.poll_installs()
                if ready:
                    self.swap_installs(ready)
                for slot in self._slots:
                    p = slot.fragment_id
                    if p not in remaining:
                        continue
                    with slot.lock:
                        if slot.sealed:
                            remaining.remove(p)
                            continue
                        if p in attempted:
                            pend = attempted[p]
                            if pend.encoded:
                                remaining.remove(p)
                                continue
                            if slot.pending is pend and not pend.refused:
                                continue
                            # A local failure or a bank before encode did not send.
                            del attempted[p]
                        pend = slot.pending
                        if (slot.ready is not None or slot.hydrating or slot.needs_hydrate
                                or (pend is not None and (pend.encoded or pend.inflight or not pend.refused))):
                            continue
                    created = self._maybe_offer(slot, self._step, terminal=True)
                    if created is not None:
                        with slot.lock:
                            if not created.refused or created.encoded:
                                attempted[p] = created
                self._sleep(interval)
        finally:
            stop.set()
            for worker in workers:
                worker.join()

        # Observe only after flush-owned workers have joined; logging must not
        # consume the dispatch budget. Elapsed time includes worker cleanup.
        waited_s = float(max(0.0, self._clock() - started_at))
        bound_s = float(wait)
        events = []
        for slot in self._slots:
            if slot.layout.router:
                continue
            with slot.lock:
                attempt = attempted.get(slot.fragment_id)
                offered = bool(attempt is not None and attempt.encoded)
                pending = slot.pending
                if offered:
                    outcome = 'offered'
                elif slot.sealed:
                    outcome = 'sealed'
                elif pending is attempt and attempt is not None and not attempt.refused:
                    # The primary OFFER worker is not flush-owned or joined.
                    # Its encode/send can still be running before the fence.
                    outcome = 'in_flight_at_bound'
                elif pending is not None and (pending.encoded or pending.inflight or not pending.refused):
                    outcome = 'pending_kept'
                elif slot.ready is not None:
                    outcome = 'blocked:install_wait'
                elif slot.hydrating or slot.needs_hydrate:
                    outcome = 'blocked:hydrate'
                elif slot.rewarm_until is not None:
                    outcome = 'blocked:rewarm'
                elif slot.c_steps + slot.carried_steps < 1 or slot.c_tokens + slot.carried_tokens < 1:
                    outcome = 'nothing_to_offer'
                elif self._held():
                    outcome = 'blocked:quarantine'
                else:
                    outcome = 'deadline'
                events.append({'fragment': slot.fragment_id, 'outcome': outcome,
                               'offered': offered, 'waited_s': waited_s, 'bound_s': bound_s})
        # Reconcile the reporting remainder from these same snapshots, rather
        # than the polling loop's earlier state. A join can finish an offer;
        # empty/sealed fragments have no offer left to wait for. Do not reread
        # live slots: the primary worker may still be changing them.
        remaining = {event['fragment'] for event in events
                     if event['outcome'] not in ('offered', 'sealed', 'nothing_to_offer')}
        deadline_hit = bool(remaining and waited_s >= bound_s)
        summary = {
            'fragments': len(events),
            'offered': sum(event['offered'] for event in events),
            'pending_kept': sum(event['outcome'] == 'pending_kept' for event in events),
            'deadline_hit': deadline_hit, 'waited_s': waited_s, 'bound_s': bound_s,
        }
        for event in events:
            try:
                _log_event('trunk_terminal_flush', event)
            except Exception:  # Logging must never interrupt FINAL settling.
                self._bump('terminal_flush_log_failures')
        try:
            _log_event('trunk_terminal_flush_summary', summary)
        except Exception:
            self._bump('terminal_flush_log_failures')

    def final_settle(self, *, timeout_s: float = 600.0, poll_s: float = 0.02,
                     max_polls: int | None = None) -> dict[int, str]:
        """End of run (trainer thread). Polls (and swaps here) until every
        fragment has installed the syncer's FINAL record -- the overwrite
        ``theta := Pub`` that runs on it makes the live bytes identical on
        every box with the same digest -- and returns the digest vector.
        There is no local end-of-run state: offers stop per fragment only
        when its FINAL record or the relay's ``sealed`` refusal is seen."""
        if self.cfg.terminal_drain:
            self.terminal_flush()
        self._bump("final_settles")
        deadline = self._clock() + timeout_s
        # Bounded even under an injected clock with a no-op sleep: the
        # iteration budget (default timeout_s / poll_s, at least 1) raises.
        budget = int(max_polls) if max_polls is not None else max(1, int(timeout_s / max(poll_s, 1e-9)))
        polls = 0
        while True:
            polls += 1
            if polls > budget:
                raise TimeoutError("final_settle: poll budget exhausted before every FINAL record was installed")
            if self._thread is None:
                self.process_once()
            ready = self.poll_installs()
            if ready:
                self.swap_installs(ready)
            done = True
            for slot in self._slots:
                with slot.lock:
                    settled = (slot.final_installed and slot.ready is None and not slot.hydrating
                               and not slot.needs_hydrate and slot.pending is None)
                    idle = (not slot.final_installed and slot.ready is None and not slot.hydrating
                            and not slot.needs_hydrate and slot.pending is None and slot.version >= 1)
                if not settled:
                    done = False
                    if idle and not slot.sealed:
                        # Possibly already AT the FINAL version (hydrated onto the
                        # sealed head without its suffix): look one version back.
                        with slot.lock:
                            slot.sealed = True
                        self._poll_slot(slot)
                        with slot.lock:
                            if not slot.final_installed and slot.ready is None:
                                slot.sealed = False
            if done:
                # A learner can observe FINAL while still completing its
                # last local iteration. Re-anchor again at actual shutdown;
                # merely seeing final_installed does not prove live tensors
                # still equal the publication after subsequent optimizer work.
                with self._swap_lock, torch.no_grad():
                    for slot in self._slots:
                        with slot.lock:
                            self._await_pending_fold(slot)
                            before = slot.e.clone() if self.cfg.terminal_drain else None
                            held_tokens = slot.carried_tokens
                            dropped_before = slot.p1_carried_tokens_dropped
                            self._fold_progress(slot)
                            if self.cfg.terminal_drain:
                                discarded_tokens = (held_tokens if self._held() else slot.carried_tokens)
                                after = slot.layout.named(slot.e)
                                delta = slot.layout.named(slot.e - before)
                                ledger = {}
                                for cls in sorted({slot.layout.class_of(k) for k in slot.layout.key_order}):
                                    keys = slot.layout.keys_of_class(cls)
                                    if keys:
                                        ledger[cls] = {
                                            "final_residual_norm": math.sqrt(sum(float(after[k].float().square().sum()) for k in keys)),
                                            "final_discarded_norm": math.sqrt(sum(float(delta[k].float().square().sum()) for k in keys)),
                                        }
                                if not hasattr(self, '_final_discarded'):
                                    self._final_discarded = {}
                                self._final_discarded[slot.fragment_id] = ledger
                                if not hasattr(self, '_final_discarded_tokens'):
                                    self._final_discarded_tokens = {}
                                self._final_discarded_tokens[slot.fragment_id] = discarded_tokens
                                _log_event("trunk_final_discarded", {"fragment": slot.fragment_id, "classes": ledger, "final_discarded_tokens": discarded_tokens})
                                self._ledger_tokens(slot, max(0, discarded_tokens - (slot.p1_carried_tokens_dropped - dropped_before)))
                                slot.carried_steps = slot.carried_tokens = 0
                            if self._carrying(slot):
                                slot.c_steps = slot.c_tokens = 0
                                slot.captured_steps = slot.captured_tokens = 0
                            slot.window_base = None
                            self._install_foreach(slot, slot.pub)
                return {s.fragment_id: s.digest for s in self._slots}
            if self._clock() > deadline:
                raise TimeoutError("final_settle: not every fragment has installed its FINAL record")
            self._sleep(poll_s)

    def set_owner_role(self, is_owner: bool) -> None:
        """Live role flip (promotion_trigger): the box's role in the trunk
        lane follows the ACTIVE owner assignment. The learner's own
        behaviour is role-blind (the relay-side syncer roster weights the
        offer); this keeps the box's advertised role and metrics honest.
        Takes effect for offers built after the call (the next window)."""
        self.is_owner = bool(is_owner)

    def set_offer_hold(self, hold: Callable[[], bool] | None) -> None:
        """Install / clear the join-quarantine hold (constructor comment).
        Takes effect at the next boundary / install."""
        self._offer_hold = hold

    def _held(self) -> bool:
        hold = self._offer_hold
        return hold is not None and bool(hold())

    def metrics(self) -> dict:
        for slot in self._slots:
            with slot.lock:
                self._await_pending_fold(slot)
        now = self._clock()
        with self._mlock:
            out: dict = dict(self._m)
        out["incarnation"] = self.incarnation
        out["ops_offers"] = self._ops.snapshot()
        out["step"] = self._step
        out["progress_source_tensors"] = len(self._progress_names)
        out["step_s_ema"] = self.step_s_ema()
        out["step_s_p50"] = self.step_s_p50()
        out["step_s_p50_seen"] = self._step_s_p50_seen
        out["is_owner"] = self.is_owner
        per_fragment: dict[int, dict] = {}
        pending_age_max = 0.0
        debt_age_max = 0
        hydrating = 0
        hydrate_alarm = False
        poll_age_max = 0.0
        throttled_fragments = 0
        streak_max = 0
        debt_age_class_max = 0
        final_installed = 0
        rewarm_active = False
        for slot in self._slots:
            with slot.lock:
                pend_age = 0.0 if slot.pending is None else now - slot.pending.created_at
                pending_age_max = max(pending_age_max, pend_age)
                debt_age_class_max = max(debt_age_class_max, max(slot.debt_age_by_class.values(), default=0))
                final_installed += int(slot.final_installed)
                rewarm_active |= slot.rewarm_until is not None
                last_poll = self._created_at if slot.last_poll_at is None else slot.last_poll_at
                poll_age = max(0.0, now - last_poll)
                poll_age_max = max(poll_age_max, poll_age)
                streak_max = max(streak_max, slot.deadline_streak)
                slot_throttled = self._slot_throttled(slot)
                throttled_fragments += int(slot_throttled)
                debt_age_max = max(debt_age_max, slot.debt_age)
                if slot.hydrating:
                    hydrating += 1
                since = slot.hydrate_needed_since
                if since is not None and (slot.hydrate_reason == 'retry' or now - since > self.cfg.hydrate_alarm_s):
                    hydrate_alarm = True       # latched at the first flag: retries never reset it
                per_fragment[slot.fragment_id] = {
                    **({key: {cls: row[key] for cls, row in self._final_discarded[slot.fragment_id].items()}
                        for key in ("final_residual_norm", "final_discarded_norm")}
                       if slot.fragment_id in getattr(self, "_final_discarded", {}) else {}),
                    **({"final_discarded_tokens": self._final_discarded_tokens[slot.fragment_id]}
                       if slot.fragment_id in getattr(self, "_final_discarded_tokens", {}) else {}),
                    **({'carried_steps': slot.carried_steps, 'carried_tokens': slot.carried_tokens,
                        'p1_carried_tokens_clamped': slot.p1_carried_tokens_clamped,
                        'p1_carried_tokens_dropped': slot.p1_carried_tokens_dropped}
                       if self._carrying(slot) else {}),
                    "version": slot.version,
                    "digest": slot.digest,
                    "pending": slot.pending is not None,
                    "pending_age_s": pend_age,
                    "ready": slot.ready is not None,
                    "debt_age": slot.debt_age,
                    "debt_age_by_class": dict(slot.debt_age_by_class),
                    "leak_streak": slot.leak_streak,
                    "leak_streak_by_class": dict(slot.leak_streak_by_class),
                    "term": slot.term,
                    "hydrate_needed_since": slot.hydrate_needed_since,
                    "g_norm": slot.last_g_norm,
                    "e_norm": slot.last_e_norm,
                    "hydrating": slot.hydrating,
                    "needs_hydrate": slot.needs_hydrate,
                    "hydrate_reason": slot.hydrate_reason,
                    "rewarm_until": slot.rewarm_until,
                    "c_tokens": slot.c_tokens,
                    "c_steps": slot.c_steps,
                    "offers": slot.offers,
                    "sealed": slot.sealed,
                    "final_installed": slot.final_installed,
                    "final_version": slot.final_version,
                    "poll_age_s": poll_age,
                    "deadline_streak": slot.deadline_streak,
                    "uplink_throttled": slot_throttled,
                    "uplink_throttled_offers": slot.uplink_throttled,
                    "throttled_since": slot.throttled_since,
                    "send_s_last": slot.send_s_last,
                    "uncertain_copy": slot.pending is not None and slot.pending.pre_debit is not None,
                }
        out["pending_age_s_current_max"] = pending_age_max
        # Install-poll starvation (n25): the oldest serviced record poll over
        # the fragments; the flag latches per stall episode into a counter.
        out["install_poll_age_s_max"] = poll_age_max
        stalled = poll_age_max > self.cfg.poll_stall_alarm_s
        out["install_poll_stalled"] = int(stalled)
        with self._mlock:
            if stalled and not self._poll_stalled:
                self._m["install_poll_stall_events"] = self._m.get("install_poll_stall_events", 0) + 1
            self._poll_stalled = stalled
            out["install_poll_stall_events"] = self._m.get("install_poll_stall_events", 0)
        out["uplink_throttled_fragments"] = throttled_fragments
        out["send_deadline_streak_max"] = streak_max
        with self._send_lock:
            out["sends_inflight"] = self._sends_inflight
            out["sends_queued"] = self._sends_queued
            out["send_lane_full"] = int(self._lane_occupancy() >= self.cfg.send_queue_max)
            out["sends_abandoned_live"] = self._sends_abandoned_live
            out["rpcs_inflight"] = len(self._rpc_inflight)
            out["cancel_queue_depth"] = len(self._cancel_queue)
        with self._work_lock:
            out["encode_jobs_queued"] = len(self._job_order)
        out["debt_age_max"] = debt_age_class_max
        out["final_installed_fragments"] = final_installed
        out["densities_used"] = dict(getattr(self, "_last_densities", {}))
        out["hydrating_fragments"] = hydrating
        out["hydrate_alarm"] = hydrate_alarm
        out["rewarm_active"] = rewarm_active
        out["fragments"] = per_fragment
        if self._outage_enabled:
            out["health"] = dict(self._health)
        return out
