"""Manual runtime controls via a disk file (``RuntimeControls``).

An operator drops ONE JSON document on every host and the running trainers
(``scripts/experiment_local_parallax_c_sweep.py``, rank 0 of every box) and
the trunk HOME syncers (``mesh/runtime/trunk_syncer/syncer.py``) pick it up
without a restart.  The pattern is ``mesh/runtime/save_schedule.py``'s:
rank 0 polls, validates and broadcasts; every other rank installs exactly
the bytes rank 0 accepted; nothing here can raise into the step loop.

File contract
-------------
Path: ``MESH_RUNTIME_CONTROLS_FILE`` if set, else
``<output dir>/runtime_controls.json`` on a trainer (the ``--output-dir``
where ``rank000.jsonl`` lands) and ``<state dir>/runtime_controls.json`` on
a syncer (``MESH_TRUNK_SYNCER_STATE_DIR``); no directory at all = disabled.
Resolved ONCE at construction.  The file MUST live on local disk (a hung
network lookup on rank 0 would hold every rank of the box in the header
broadcast).

::

    {
      "schema": 1,
      "sequence": 7,                       # strictly increasing per host
      "issued_at": "2026-09-07T12:00:00Z", # optional; required with ttl_s
      "note": "why",                       # optional
      "entries": {
        "outer_momentum":     {"mu": 0.5, "floor": null, "force_apply": true,
                               "reset": false, "expires_step": null, "ttl_s": 3600},
        "outer_momentum_avg": {...same fields...},
        "checkpoint":         {"request_step": 46080, "expires_step": 46080},
        "governor":           {"hold_ahead_steps": 64, "accum_target_multiplier": null,
                               "accum_freeze": null, "pause": false, "ttl_s": 900},
        "log":                {"log_every": 1, "extra_keys": ["trunk/settled_through"]}
        "expert_repair":      {"force_keyframe": ["owner:12"], "resync": ["moe3.expert99"], "ttl_s": 900}
      }
    }

* ``schema`` must be 1; ``sequence`` a positive integer.  A document whose
  sequence is not STRICTLY greater than the last accepted one is IGNORED
  (``runtime_controls_REJECTED reason=non_monotonic_sequence``), so a stale
  file re-landing (rsync, a late scp) can never re-apply an old control.
* Every entry may carry ``expires_step`` (inactive once ``step >
  expires_step``) and/or ``ttl_s`` (inactive once ``now > issued_at +
  ttl_s``; ``issued_at`` must then parse as ISO-8601).  The syncer has no
  absolute step: it honours ``ttl_s`` only and logs once that
  ``expires_step`` is not evaluable there.  Prefer ``ttl_s`` for anything
  that must clear on its own.
* An INVALID document (bad JSON, unknown key, wrong type, out-of-range
  value, > MAX_FILE_BYTES, nesting > MAX_JSON_DEPTH) is ignored as a WHOLE
  -- never partially applied, never a crash -- with one
  ``runtime_controls_INVALID`` line per distinct file version.
* A file that disappears after it was accepted CLEARS every entry
  (``runtime_controls_file_cleared``); the accepted sequence stays the
  floor for the process lifetime.  The ops tool's ``clear --all`` writes an
  empty ``entries`` document with a higher sequence instead (preferred: it
  is acknowledged like any other document); ``clear --entry NAME`` and
  ``set`` (2026-09-16) MERGE: they re-write the fleet's current document
  with only the named entries removed/replaced and the sequence bumped, so
  every applier treats an entry whose VALUES did not change as unchanged
  (keyed by value, never by sequence: no re-application, no log line).
* Inert when no file exists: no entry, no override, training math
  bit-identical (a test asserts the syncer's outer step is unchanged).

Entries
-------
``outer_momentum`` / ``outer_momentum_avg`` (HOME syncer only; the trunk
``rda`` class and the ``avg`` class): a DIAGNOSTIC OVERRIDE of the outer
momentum in ``mesh/runtime/trunk_syncer/outer.py``.  ``mu`` replaces the
ramped momentum ceiling ``mu_max``; ``floor`` raises the EXPOSED momentum
to at least ``floor x ||F||`` (never the stored velocity: no windup);
``force_apply`` sets the alignment gate to 1 and, on a cancelled /
direction-cancelled round (``||F|| = 0``), exposes ``M = mu_eff x u``
capped at the class's fresh-norm EMA x the momentum cap ratio (normally a
cancelled round exposes nothing and decays the velocity: to 0 in the
coupled arms, by the fixed mu in ``dd_plain``); ``reset``
zeroes the class velocity ONCE per document sequence (idempotent: the
syncer remembers the sequence it applied in the committed record);
``cap_mult`` (0 < x <= 8, null = inert) multiplies the coupled momentum cap
ratio (``control`` / ``candidate`` / ``ef_only``: the ramped
``momentum_cap`` x ||F||, or x the fresh-norm EMA on a forced cancelled
round) for BOTH the exposed M and the stored velocity (no windup), so an
operator can step the cap 0.75 -> 1.5 -> 3 x ||F|| on the next version.
The debt offer cap and the combined stale cap are NOT scaled; the stale
cap only rate-limits the debt given M, so a larger M leaves less room for
debt (s_debt drops, the box re-credits the rest).  ``dd_plain`` has no
momentum cap except the forced cancelled-round one, which it scales too.  The
override never touches a correctness guard: a non-finite update still
halts (``nonfinite``), the aggregate/cumulative bounds still halt, fenced
or stale contributions stay rejected at admission (the override only sees
the merged result), and the settlement identity ``D = eta (F + Dd' + M)``
with ``s_debt`` = the applied debt fraction is preserved.  Every applied
override is logged ``runtime_controls_override=outer_momentum ...`` at
EVERY application (not only on change) so a diagnostic left on is visible
in every version's log, and the pins are recorded in the version record
so replay reproduces the exact same state.
DIAGNOSIS, NOT REPAIR: the momentum gate looked dead on start012 because
two owners folded the same expert (double ownership).  Fixing that
ownership precedes any judgement of the momentum gate; this knob exists to
measure the gate's contribution while the ownership fix lands, never to
paper over it.

``checkpoint``: ``{"request_step": S}`` schedules ONE extra fleet save at
absolute step S (a positive multiple of 512) by feeding the EXISTING
save-schedule machinery: rank 0 atomically rewrites
``<output dir>/save_schedule.json`` with the entries ``[(S, S), (S + 512,
N)]`` (``N`` = the cadence otherwise in force at ``S + 512``), so every
"is this a save step" / presave-fence decision goes through
``SaveSchedule`` exactly as for a cadence change.  The ops tool computes
``S`` = fleet max step + margin (default 1536) rounded up to 512 so every
box agrees; the trainer rejects a request closer than
``CHECKPOINT_MIN_LEAD_STEPS`` (``runtime_controls_checkpoint_REJECTED``)
or already in the past.  Applied once per (sequence, S).

``governor``: runtime pacing overrides so laggards catch up.
``hold_ahead_steps``: a box whose step exceeds ``fleet_min +
hold_ahead_steps`` (fleet_min = the slowest FRESH owner peer in the
step-skew governor's table, own box excluded, same owner filter) holds at
the model-safe boundary (loop top, between optimizer steps: no training
work, quiesce clock entered) until it is within the bound, cleared or
expired.  ``pause``: hold THIS box unconditionally until cleared or
expired (``ttl_s``; ``expires_step`` cannot clear a pause because the
step does not advance while held).  ``accum_target_multiplier`` scales
the accumulation aligner's target step time (``MESH_ACCUM_ALIGN=1``:
< 1 on a slow box = fewer micro-batches = shorter steps);
``accum_freeze`` pins the micro-batch count.  Both are unavailable
without the aligner (``runtime_controls_governor_unavailable``): without
it the count is baked into captured CUDA graphs.

``log``: ``log_every`` overrides ``--log-every`` on rank 0 (the launch
value is restored when the entry clears); ``extra_keys`` prints
``runtime_controls_extra={...}`` with those row keys after every step
line.

``family_lr`` (trainer only): ``{"gdn2_tiny": 0.5, "attention": 2.0}``.
Input aliases recurrent_tiny/recurrent_matrix (also @N for LR) resolve to
gdn2_tiny/gdn2_matrix for LR and gdn2_tiny/gdn2 for clip. Clip also accepts
gdn2_matrix as an alias of gdn2. Reports and sealed schemas keep canonical keys.
Families: gdn2_tiny, gdn2_matrix, attention (including MSA indexers), shared,
latent, router, head. Each live field defaults to 1.0, with bounds (0, 4]:
positive preserves update direction, 4 caps amplification while permitting
arbitrarily small positive reductions. Documents replace the complete entry;
omitted fields mean 1.0, clear/expiry restores all live fields to 1.0.
``push_runtime_controls.py set --family-lr FAMILY=X`` (repeatable) merges
fields over still-active family_lr values, so editing one leaves others alone.
Expiry is entry-wide; a field edit retains the carried deadline unless a new
expiry is supplied. Static family groups require MESH_LAMBDA_SEAL=1.
Rank-0 read/broadcast is shared with lr; rank 0 logs
``runtime_controls_family_lr step=... family=... multiplier=...`` on changes.
MESH_GDN2_TINY_LR_MULT is a sealed base (unset = 1; seal bounds (0, 1]);
Scoped keys gdn2_tiny@N and gdn2_matrix@N use the MODEL layers.N index,
which must be an R layer of the built model (trainer install refuses otherwise).
Effective scale = min(4, live[F] * live[F@N] * sealed[F]); each live factor
defaults to 1, sealed[F] is 1 except the tiny base. Routed experts have no
family multiplier. Under the seal, groups are split statically by family and
additionally by layer for GDN2 at construction; controls never regroup them.
The all-1 path preserves historical per-parameter LR and step arithmetic.
Checkpoint/join token_lr persists live values and sealed_tiny. Scoped values
are saved and logged on rank 0 and exposed as lr_family/F@N only when the scoped live value
differs from 1. For example: ``set --family-lr gdn2_tiny@40=0.5``.
Scoped keys are refused off-seal, including explicit neutral scoped keys.
Rows expose lr_family/<family> when controls are active or values non-neutral.
When existing static ratios differ within a family (layer0/logit scale), the
canonical key is the minimum effective LR and lr_family/<family>/max gives
the maximum. Checkpoint sealed-tiny values must match the launch seal.

``wd`` (trainer only): ``{"multiplier": x}``, x in (0, 4], scales each
decayed optimizer group and ReLoRA base/adapter coefficient from its sealed
value. Zero-decay groups remain zero; clear/expiry restores sealed WD exactly.
The cap limits sealed WD 0.1 to 0.4; it permits reductions and forbids negative
decay. A write is an owner decision recorded in this controls document/log.
Rank 0 reads and broadcasts the document; every rank installs and logs
``runtime_controls_wd step=... multiplier=...`` on changes. The row carries
``runtime_controls.wd_multiplier``. LR multiplier m never changes WD.
On the lambda seal, lr.expert_multiplier must be absent/null or 1.0.

``lr`` (trainer only, 2026-09-14): ``{"multiplier": 0.7}`` scales the
SCHEDULED learning rate on every rank of every box that installs the
document -- applied inside the trainer's one scheduled-LR function, so
the main optimizer, the Muon per-boundary rates, the surrogate mirrors and
the ReLoRA overrides all follow through the same path (a family's own
``mesh_lr_mult`` still multiplies on top).  ``multiplier`` is in
``(0, LR_MULTIPLIER_MAX]``; 1.0 or a cleared/expired entry restores the
sealed schedule exactly (the schedule itself is never rewritten: warm-up,
plateau and token-keyed step-downs compute as sealed and are scaled by the
multiplier; inside the terminal anneal the multiplier scales the ENTRY
level H only and the absolute floor ``lr_min_ratio x peak`` is never
scaled -- ``LR = floor + (m*H - floor) * decay(T)``, docs/ops/
LR_SCHEDULE_NEXT_RUN.md, 2026-09-16).  Logged ``runtime_controls_lr step=...
multiplier=...`` on every change and carried in the row as
``runtime_controls.lr_multiplier``.  This is the operator's live LR knob;
an LR change that must survive a restart still belongs in the sealed
schedule of the next generation.
  Two more fields (2026-09-14): ``expert_multiplier`` scales ONLY the expert
lane (routed/shared expert families and the federated-ReLoRA adapter and
owner-master steps) on top of ``multiplier`` -- the second LR knob; and a
schedule OVERRIDE ``{"shape": "cosine"|"linear", "horizon_tokens": H,
"min_ratio": R}``: from the step it is applied, the sealed decay is replaced
by a cosine (or linear) ramp from the LR the schedule produced at that
step down to ``R x peak`` at the global token clock reading ``H`` (H may
exceed the run's configured budget: "a cosine that would end at 0.15x peak
at 6T tokens" while the run is 1.25T), warm-up and join ramps untouched,
``multiplier`` still applied last; clearing/expiring the entry restores the
sealed schedule exactly.  ``runtime_controls.expert_lr_multiplier`` and
``runtime_controls.lr_shape_active`` are carried in the row.

``density`` (trainers AND trunk home syncers, 2026-09-16): ``{"rda": 0.25,
"avg": null}`` is a NEW COMMITTED trunk sync density policy
(mesh/runtime/trunk_syncer/density.py) applied at the NEXT trunk boundary.
On a home syncer the entry stages ``configure_density(rda, avg)``: the
pending policy is announced by the next not-yet-built committed record and
captures based on that record pin it; an in-flight publication and every
already-captured offer keep the policy they were captured under (never
mid-capture, never retroactive).  ``avg`` null keeps the current ``avg``
class density.  On a trainer the entry is latched and committed at the
next trunk boundary of the sealed fragment schedule
(``post_step_sparseloco_current_density`` follows it; the legacy
non-syncer csrda path captures at it) -- logged ``runtime_controls_density
step=... sequence=... density=...`` on rank 0.  A cleared/expired entry
restores the sealed density schedule at the next boundary (the home
re-stages the schedule value for its head version).  Policy changes never
reset outer momentum.  ``rda`` is required, both in ``(0, 1]``.

``expert_repair`` (trainer only, 2026-09-09): LIVE expert-lane repair,
applied ONCE per document sequence on every rank of the box.
``force_keyframe`` selectors make the OWNER of each selected key mint a
fresh repair keyframe at head+1 through the fenced repair pump (a
consumer stuck on a forked or poisoned version jumps forward to it);
``resync`` selectors make a LEARNER drop its poison/repair debt for the
key, report it as unknown (version -1) to the relay so the absolute head
is served, and accept that next keyframe whatever version/checksum it
carries.  Selectors: ``all``, ``owner:<node>`` or ``moe<L>.expert<E>``
(at most ``MAX_REPAIR_SELECTORS``).  Owners ignore ``resync`` for their
own keys and non-owners ignore ``force_keyframe``.  Logged as
``runtime_controls_expert_repair step=... force_keyframe=<n>/<m>
resync=<n>/<m>``; ``runtime_controls_expert_repair_unavailable`` when the
trainer has no expert lane.

Fleet consistency
-----------------
The document is per host; ``ops/fleet/push_runtime_controls.py`` writes
the SAME bytes to every selected host atomically (tmp + rename) and
``show`` collects each host's last ``runtime_controls_applied`` line.
Within a box only rank 0 reads the file (``MESH_RUNTIME_CONTROLS_POLL_EVERY``
steps, default 1); every poll step all ranks join one int64 broadcast
``[version, flag, nbytes]`` and, iff a change is flagged, one uint8
broadcast of the accepted FILE BYTES (every rank parses the identical
bytes) followed by one SUM all-reduce of install status; rank 0 logs
``runtime_controls_broadcast_done ... acked=<n>/<world>`` and re-sends
(bounded) while a rank is behind.  Every decision that touches a
collective (the hold, the frozen micro count) is nevertheless a RANK-0
VERDICT broadcast as a tensor at the point of use, so ranks can never
desynchronize a collective on a document-install failure.
``MESH_RUNTIME_CONTROLS_BROADCAST=0`` (or world size 1) makes every rank
poll its own file.

Every change of the ACTIVE entry set (accept, expiry, clear) logs
``runtime_controls_applied=<json>`` with ``sequence`` and ``step``; the
per-step row carries ``runtime_controls.sequence`` and
``runtime_controls.active_entries``.
"""
from __future__ import annotations

import hashlib
import json
import re
import math
import os
import threading
import time
from dataclasses import dataclass, field, fields
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping

from mesh.runtime.save_schedule import (
    STEP_ALIGN,
    check_json_depth,
    document_digest,
    validate_effective_from_step,
)

SCHEMA_VERSION = 1
DEFAULT_FILENAME = "runtime_controls.json"
ENV_FILE = "MESH_RUNTIME_CONTROLS_FILE"
ENV_POLL_EVERY = "MESH_RUNTIME_CONTROLS_POLL_EVERY"
ENV_BROADCAST = "MESH_RUNTIME_CONTROLS_BROADCAST"
DEFAULT_POLL_EVERY = 1
MAX_FILE_BYTES = 16 * 1024
MAX_JSON_DEPTH = 6
MAX_REBROADCAST_ATTEMPTS = 8
MAX_EXTRA_KEYS = 32
MAX_KEY_LEN = 128
MAX_SEQUENCE = 1 << 40
MAX_STEP = 1 << 40
# A checkpoint request closer than this to the requesting box's step is
# refused: with ~150 steps of owner skew, a 16-step schedule poll and the
# presave fences (8 + 6 steps) a closer S would be a late accept on some box.
CHECKPOINT_MIN_LEAD_STEPS = 256
# Momentum override ranges (an operator typo must never become a 10x step).
MU_MAX = 0.99
FLOOR_MAX = 4.0
CAP_MULT_MAX = 8.0
ACCUM_MULTIPLIER_MAX = 4.0
# Live LR multiplier range: a step-down is < 1; > 1 is allowed for a deliberate
# re-warm but capped so a typo cannot become a 10x learning rate.
LR_MULTIPLIER_MAX = 4.0
LR_SHAPES = ("cosine", "linear")

ENTRY_OUTER_MOMENTUM = "outer_momentum"
ENTRY_OUTER_MOMENTUM_AVG = "outer_momentum_avg"
ENTRY_CHECKPOINT = "checkpoint"
ENTRY_GOVERNOR = "governor"
ENTRY_LOG = "log"
ENTRY_EXPERT_REPAIR = "expert_repair"
ENTRY_LR = "lr"
ENTRY_WD = "wd"
ENTRY_FAMILY_LR = "family_lr"
# At sealed WD=0.1 this caps the coefficient at 0.4, while permitting
# reductions without turning decay off or reversing its sign.
WD_MULTIPLIER_MAX = 4.0
ENTRY_ADAPTER_LR = "adapter_lr"
ENTRY_MERGE_WEIGHTING = "merge_weighting"
ENTRY_FLEET_CORRECTION_SCALE = "fleet_correction_scale"
# Fold balance (owner_full_control_variate folds, trainer only): the owner-
# adapter subtraction coefficient and the fleet-term optimizer, separately
# from `fleet_correction_scale` (which now scales the fleet term alone once
# either is set). Bounds shared with the FederatedReLoRAConfig validation.
ENTRY_FOLD_BALANCE = "fold_balance"
FLEET_CORRECTION_SCALE_MAX = 32.0
FLEET_MUON_BALANCE_MAX = 8.0
OWNER_SUBTRACTION_COEF_MAX = 2.0
FLEET_UPDATE_OPTIMIZERS = ("linear", "muon")
# Fold coverage (trainer only): the reference cohort size in merged rows for
# the thin-cohort fleet-step scale min(1, n_eff / ref_rows), n_eff = 1 / the
# largest normalized merge weight (= the row count for equal weights; under
# sqrt_assignment a full cohort's n_eff sits below its row count); 0 = off.
# Overrides the sealed MESH_FEDERATED_RELORA_FOLD_REF_ROWS; `clear --entry
# fold_coverage` restores the sealed value.
ENTRY_FOLD_COVERAGE = "fold_coverage"
FOLD_REF_ROWS_MAX = 4096
ENTRY_HEAD_POLICY = "head_policy"
ENTRY_NORM_CLIP = "norm_clip"
ENTRY_DENSITY = "density"
ENTRY_CLIP = "clip"
ENTRY_PROFILE = "profile"
ENTRY_FOLD_CADENCE = "fold_cadence"
ENTRY_TERNARY_HYSTERESIS = "ternary_hysteresis"
# Same bound as mesh.model.federated_relora.TERNARY_HYSTERESIS_MAX (kept
# literal here: this module is imported by torch-free tooling).
TERNARY_HYSTERESIS_MAX = 0.5
ENTRY_LS_REFRESH = "ls_refresh"
ENTRY_SUPPORT_DECAY = "support_decay"
# T8 (NEXT.md 5A): learner-side adapter mechanism switches. Read by the
# federated ReLoRA adapter optimizer from the trainer's installed document
# (no expiry: `clear --entry` restores the sealed launch value).
ENTRY_ADAPTER_RESEED = "adapter_reseed"
ENTRY_ADAPTER_GRAD_CORRECTION = "adapter_grad_correction"
ADAPTER_RESEED_MODES = ("ga", "zero_b")
ADAPTER_GRAD_CORRECTION_MODES = ("lorapro", "none")
# r37 A6: the expert-lane optimizer lap cadence (trainer only). `every` = K
# training steps per lap (1..OWNER_STEP_EVERY_MAX); applied by the optimizer
# when its CURRENT accumulation window closes, never mid-window. Sealed
# value (MESH_FEDERATED_RELORA_OWNER_STEP_EVERY, default 1) restored on clear.
ENTRY_OWNER_STEP_EVERY = "owner_step_every"
OWNER_STEP_EVERY_MAX = 16
# expert_repair selectors: "all", "owner:<node>" or one wire key
# ("moe<L>.expert<E>"); bounded so a document stays under MAX_FILE_BYTES
# and a typo cannot expand into a fleet-wide keyframe storm.
MAX_REPAIR_SELECTORS = 512
_REPAIR_SELECTOR_RE = re.compile(r"^(all|owner:\d{1,4}|moe\d{1,4}\.expert\d{1,6})$")

# Wire shapes (int64 header, uint8 payload of the file bytes).
# [DECISION] Slots 3..5 carry the sequence floor and both order floors.
# FLAG_CLEAR has no view body, and FLAG_REPLACE's view omits an order the
# withdrawn head dropped, so those floors would otherwise stay behind on a
# follower that missed the previous payload. Followers only raise a floor.
# The file source never reads these slots; its FLAG_CLEAR still has nbytes 0.
HEADER_LEN = 6  # [version, flag, nbytes, sequence_floor, order_floor, wildcard_floor]
FLAG_NONE = 0
FLAG_PAYLOAD = 1
FLAG_CLEAR = 2
# Rank 0 could not READ the controls (every stat/read attempt of the first
# poll failed): the ranks keep whatever they applied (a restored live
# override included) instead of treating "no document" as a clear, and the
# next poll step retries. Never sent once a read or a definitive absence
# (FileNotFound) has been observed.
FLAG_UNREAD = 3
# A pulled withdraw and a later view both arrived before this poll. Followers
# drop the pulled acceptance, then install the payload. The file source never
# sends this. FLAG_CLEAR stays the file-disappearance signal and a pulled
# withdraw whose end state is empty.
FLAG_REPLACE = 4
PAYLOAD_BYTES = MAX_FILE_BYTES
# [DECISION] A TrainerView carries every control value and can exceed the
# broadcast buffer. Rank 0 accepts up to the envelope default (64 KiB), then
# broadcasts the accepted controls view, still capped at PAYLOAD_BYTES.
TRAINER_VIEW_BYTES = 64 * 1024

_COMMON_FIELDS = ("expires_step", "ttl_s")


class ControlsError(ValueError):
    """The controls document is malformed; the whole document is ignored."""


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value: object) -> bool:
    return (isinstance(value, (int, float)) and not isinstance(value, bool)
            and math.isfinite(float(value)))


def _opt_int(raw: Mapping, key: str, *, minimum: int, maximum: int = MAX_STEP, where: str) -> int | None:
    value = raw.get(key)
    if value is None:
        return None
    if not _is_int(value):
        raise ControlsError(f"{where}.{key} must be an integer or null, got {value!r}")
    if int(value) < minimum or int(value) > maximum:
        raise ControlsError(f"{where}.{key} must be in [{minimum}, {maximum}], got {value}")
    return int(value)


def _opt_float(raw: Mapping, key: str, *, low: float, high: float, low_open: bool = False, where: str) -> float | None:
    value = raw.get(key)
    if value is None:
        return None
    if not _is_number(value):
        raise ControlsError(f"{where}.{key} must be a finite number or null, got {value!r}")
    v = float(value)
    if v > high or v < low or (low_open and v <= low):
        raise ControlsError(f"{where}.{key} must be in {'(' if low_open else '['}{low}, {high}], got {v}")
    return v


def _bool(raw: Mapping, key: str, *, where: str) -> bool:
    value = raw.get(key, False)
    if not isinstance(value, bool):
        raise ControlsError(f"{where}.{key} must be a boolean, got {value!r}")
    return value


def _check_keys(raw: Mapping, allowed: tuple[str, ...], *, where: str) -> None:
    if not isinstance(raw, Mapping):
        raise ControlsError(f"{where} must be a JSON object")
    unknown = set(raw) - set(allowed) - set(_COMMON_FIELDS)
    if unknown:
        raise ControlsError(f"{where} has unknown keys {sorted(unknown)}")


def parse_issued_at(value: str) -> float | None:
    """ISO-8601 (``Z`` or an offset; naive = UTC) -> epoch seconds; None
    when empty; ControlsError when unparsable."""
    text = str(value or "").strip()
    if not text:
        return None
    if text.endswith("Z") or text.endswith("z"):
        text = text[:-1] + "+00:00"
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError as exc:
        raise ControlsError(f"issued_at is not ISO-8601: {value!r}") from exc
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.timestamp()


@dataclass(frozen=True)
class _Expiring:
    expires_step: int | None = None
    ttl_s: float | None = None

    def active(self, *, step: int | None, now: float | None, issued_at: float | None) -> bool:
        if self.expires_step is not None and step is not None and int(step) > int(self.expires_step):
            return False
        if self.ttl_s is not None and now is not None and issued_at is not None:
            if float(now) > float(issued_at) + float(self.ttl_s):
                return False
        return True


@dataclass(frozen=True)
class OuterMomentumControl(_Expiring):
    mu: float | None = None
    floor: float | None = None
    force_apply: bool = False
    reset: bool = False
    cap_mult: float | None = None

    @property
    def overrides(self) -> bool:
        return (self.mu is not None or self.floor is not None or self.force_apply or self.reset
                or self.cap_mult is not None)


@dataclass(frozen=True)
class CheckpointControl(_Expiring):
    request_step: int = 0


@dataclass(frozen=True)
class GovernorControl(_Expiring):
    hold_ahead_steps: int | None = None
    accum_target_multiplier: float | None = None
    accum_freeze: int | None = None
    pause: bool = False


@dataclass(frozen=True)
class ProfileControl(_Expiring):
    steps: int = 1


@dataclass(frozen=True)
class LogControl(_Expiring):
    log_every: int | None = None
    extra_keys: tuple[str, ...] = ()


@dataclass(frozen=True)
class ExpertRepairControl(_Expiring):
    """Live expert-lane repair (trainer only, applied once per document
    sequence on every rank of the box).

    ``force_keyframe``: selectors of keys whose OWNER mints a fresh repair
    keyframe at head+1 through the one fenced minting path
    (``schedule_repair_keyframe``); non-owners ignore them.
    ``resync``: selectors of keys whose LEARNER-side receiver drops its
    poison/repair debt and staged tail, reports the key as unknown
    (version -1) to the relay so the absolute head is served, and accepts
    the next keyframe for it whatever version/checksum it carries
    (``AsyncExpertStateReceiver.force_reroot``); owners of the key ignore
    them.  Selectors: ``all`` | ``owner:<node>`` | ``moe<L>.expert<E>``.
    """
    force_keyframe: tuple[str, ...] = ()
    resync: tuple[str, ...] = ()

    def overrides(self) -> bool:
        return bool(self.force_keyframe or self.resync)


@dataclass(frozen=True)
class LRControl(_Expiring):
    """Live learning-rate control (trainer only).  ``multiplier`` scales the
    scheduled LR on every consumer of the trainer's scheduled-LR function;
    ``expert_multiplier`` scales only the expert lane on top; ``shape`` +
    ``horizon_tokens`` (+ ``min_ratio``) replace the sealed decay from the
    step of application with a cosine/linear ramp to ``min_ratio x peak`` at
    ``horizon_tokens``.  None (or a cleared/expired entry) means the sealed
    schedule."""
    multiplier: float | None = None
    expert_multiplier: float | None = None
    shape: str | None = None
    horizon_tokens: float | None = None
    min_ratio: float | None = None

    @property
    def overrides(self) -> bool:
        return ((self.multiplier is not None and float(self.multiplier) != 1.0)
                or (self.expert_multiplier is not None and float(self.expert_multiplier) != 1.0)
                or self.shape is not None)


LR_FAMILY_ALIASES = {"recurrent_tiny": "gdn2_tiny", "recurrent_matrix": "gdn2_matrix"}
CLIP_FAMILY_ALIASES = {
    "recurrent_tiny": "gdn2_tiny", "recurrent_matrix": "gdn2", "gdn2_matrix": "gdn2",
}


def _canonical_family_controls(raw, aliases, *, where, scoped=False):
    """Normalize input aliases only; persisted specs and reports stay canonical."""
    result = {}
    for key, value in raw.items():
        family, sep, layer = key.partition("@") if scoped else (key, "", "")
        canonical = aliases.get(family, family) + sep + layer
        if canonical in result:
            raise ControlsError(f"{where}: duplicate family aliases for {canonical}")
        result[canonical] = value
    return result


@dataclass(frozen=True)
class FamilyLRControl(_Expiring):
    gdn2_tiny: float | None = None
    gdn2_matrix: float | None = None
    attention: float | None = None
    shared: float | None = None
    latent: float | None = None
    router: float | None = None
    head: float | None = None

    scoped: Mapping[str, float] = field(default_factory=dict)

    def multipliers(self):
        from mesh.runtime.family_lr import FAMILIES
        return {**{f: getattr(self, f) for f in FAMILIES if getattr(self, f) is not None}, **self.scoped}


@dataclass(frozen=True)
class WDControl(_Expiring):
    multiplier: float = 1.0


@dataclass(frozen=True)
class NormClipControl(_Expiring):
    multiplier: float = 3.0


@dataclass(frozen=True)
class HeadPolicyControl(_Expiring):
    restart_every_tokens: int = 16_000_000_000
    rewarm_min_updates: int = 16
    policy_version: int = 1


@dataclass(frozen=True)
class FleetCorrectionControl(_Expiring):
    scale: float = 1.25


@dataclass(frozen=True)
class FoldBalanceControl(_Expiring):
    """Live fold balance; a field left None keeps the sealed value.
    ``owner_coefficient``: c in owner_target + s * fleet_mean - c *
    owner_adapter (0..2). ``fleet_optimizer``: linear | muon.
    ``muon_balance``: fleet step norm / owner movement norm per matrix
    under muon (0 < b <= FLEET_MUON_BALANCE_MAX)."""
    owner_coefficient: float | None = None
    fleet_optimizer: str | None = None
    muon_balance: float | None = None


@dataclass(frozen=True)
class FoldCoverageControl(_Expiring):
    """Live thin-cohort coverage reference: the fleet term is scaled by
    min(1, n_eff / ref_rows), n_eff = 1 / largest normalized merge weight;
    0 turns it off (0..FOLD_REF_ROWS_MAX)."""
    ref_rows: int = 0


@dataclass(frozen=True)
class MergeWeightingControl(_Expiring):
    mode: str = "sqrt"


@dataclass(frozen=True)
class AdapterLRControl(_Expiring):
    """Absolute adapter-to-lane ratio (0.1..2.5) replacing the sealed value
    (1.0 = the lane LR, NEXT section 5/5A) at each box's next step; never
    multiplied by it."""
    ratio: float = 1.0


@dataclass(frozen=True)
class OwnerStepEveryControl(_Expiring):
    """r37 A6: the expert-lane optimizer lap runs every ``every`` training
    steps (1..OWNER_STEP_EVERY_MAX) on the mean gradient of the window,
    replacing the sealed value. The optimizer latches it and applies it when
    its CURRENT accumulation window closes (the next lap), never mid-window;
    a cleared/expired entry restores the sealed value the same way."""
    every: int = 1


@dataclass(frozen=True)
class TrunkDensityControl(_Expiring):
    """Live trunk sync density (trainers and home syncers).  ``rda`` is the
    new committed capture density for the ``rda`` class; ``avg`` the
    sensitive class (None = keep the current ``avg``).  Applied at the next
    trunk boundary as a new density policy epoch; a cleared/expired entry
    restores the sealed schedule."""
    rda: float | None = None
    avg: float | None = None

    @property
    def overrides(self) -> bool:
        return self.rda is not None or self.avg is not None


@dataclass(frozen=True)
class ClipControl(_Expiring):
    """Live per-family gradient clip. Each family field is the canonical
    ``spec_to_dict`` object (or None to keep that family's seal). ``specs``
    re-parses those dicts from the torch-free spec module."""
    gdn2_tiny: dict | None = None
    gdn2: dict | None = None
    attention: dict | None = None
    shared: dict | None = None
    latent: dict | None = None
    router: dict | None = None
    residual_control: dict | None = None
    tied_head: dict | None = None

    @property
    def overrides(self) -> bool:
        return any(
            getattr(self, family) is not None
            for family in (
                "gdn2_tiny", "gdn2", "attention", "shared", "latent", "router",
                "residual_control", "tied_head",
            )
        )

    def specs(self) -> dict:
        from mesh.runtime.family_clip_spec import CLIP_FAMILIES, parse_family_spec

        out = {}
        for family in CLIP_FAMILIES:
            raw = getattr(self, family)
            if raw is not None:
                out[family] = parse_family_spec(family, raw, f"entries.clip.{family}")
        return out


@dataclass(frozen=True)
class TernaryHysteresisControl(_Expiring):
    margin: float = 0.0625
    policy_version: int = 1


@dataclass(frozen=True)
class LSRefreshControl(_Expiring):
    enabled: bool = True
    bound: float = 0.01


@dataclass(frozen=True)
class SupportDecayControl(_Expiring):
    enabled: bool = False
    rate: float = 0.0001


@dataclass(frozen=True)
class AdapterReseedControl(_Expiring):
    """Live LoRA-GA reseed switch (trainer adapter optimizer): ``mode`` is
    ``ga`` (gradient-aligned reseed at every head restart) or ``zero_b``
    (the seeded init); read at each reset boundary. On a ``zero_b``-sealed
    process a live ``ga`` allocates the restart-size sample bank at the next
    reset and the trainer evicts its captured micro-batch graphs once so the
    sampling kernels are captured (``relora_ga_lazy_enabled_total``)."""
    mode: str = "ga"


@dataclass(frozen=True)
class AdapterGradCorrectionControl(_Expiring):
    """Live LoRA-Pro factor-gradient correction switch (trainer adapter
    optimizer): ``mode`` is ``lorapro`` or ``none``; read at each box's next
    adapter step."""
    mode: str = "lorapro"


@dataclass(frozen=True)
class FoldCadenceControl(_Expiring):
    fold_every_tokens: int = 1_000_000_000
    min_steps: int = 26
    policy_version: int = 0
    activate_at_tokens: int = 0
    publish_tokens: int = 0
    old_policy_version: int = 0
    old_origin_tokens: int = 0
    old_window_tokens: int = 0
    phase: str = "commit"


ENTRY_TYPES: Mapping[str, type] = {
    ENTRY_SUPPORT_DECAY: SupportDecayControl,
    ENTRY_LS_REFRESH: LSRefreshControl,
    ENTRY_NORM_CLIP: NormClipControl,
    ENTRY_HEAD_POLICY: HeadPolicyControl,
    ENTRY_FLEET_CORRECTION_SCALE: FleetCorrectionControl,
    ENTRY_FOLD_BALANCE: FoldBalanceControl,
    ENTRY_FOLD_COVERAGE: FoldCoverageControl,
    ENTRY_MERGE_WEIGHTING: MergeWeightingControl,
    ENTRY_ADAPTER_LR: AdapterLRControl,
    ENTRY_OWNER_STEP_EVERY: OwnerStepEveryControl,
    ENTRY_TERNARY_HYSTERESIS: TernaryHysteresisControl,
    ENTRY_ADAPTER_RESEED: AdapterReseedControl,
    ENTRY_ADAPTER_GRAD_CORRECTION: AdapterGradCorrectionControl,
    ENTRY_FOLD_CADENCE: FoldCadenceControl,
    ENTRY_OUTER_MOMENTUM: OuterMomentumControl,
    ENTRY_OUTER_MOMENTUM_AVG: OuterMomentumControl,
    ENTRY_CHECKPOINT: CheckpointControl,
    ENTRY_GOVERNOR: GovernorControl,
    ENTRY_LOG: LogControl,
    ENTRY_PROFILE: ProfileControl,
    ENTRY_EXPERT_REPAIR: ExpertRepairControl,
    ENTRY_LR: LRControl,
    ENTRY_WD: WDControl,
    ENTRY_FAMILY_LR: FamilyLRControl,
    ENTRY_DENSITY: TrunkDensityControl,
    ENTRY_CLIP: ClipControl,
}


def _repair_selectors(raw: Mapping, key: str, *, where: str) -> tuple[str, ...]:
    values = raw.get(key, [])
    if values is None:
        return ()
    if not isinstance(values, list) or len(values) > MAX_REPAIR_SELECTORS:
        raise ControlsError(
            f"{where}.{key} must be a list of at most {MAX_REPAIR_SELECTORS} selectors"
        )
    out: list[str] = []
    for value in values:
        if not isinstance(value, str) or not _REPAIR_SELECTOR_RE.match(value):
            raise ControlsError(
                f"{where}.{key} entries must be 'all', 'owner:<node>' or 'moe<L>.expert<E>', got {value!r}"
            )
        if value not in out:
            out.append(value)
    return tuple(out)


def _parse_common(raw: Mapping, *, where: str) -> dict:
    return {
        "expires_step": _opt_int(raw, "expires_step", minimum=0, where=where),
        "ttl_s": _opt_float(raw, "ttl_s", low=0.0, high=float(365 * 86400), low_open=True, where=where),
    }


def parse_entry(name: str, raw: object) -> Any:
    """Validate one entry; the value type follows ``name``."""
    if name not in ENTRY_TYPES:
        raise ControlsError(f"unknown entry {name!r}")
    if not isinstance(raw, Mapping):
        raise ControlsError(f"entries.{name} must be a JSON object")
    where = f"entries.{name}"
    if name in (ENTRY_OUTER_MOMENTUM, ENTRY_OUTER_MOMENTUM_AVG):
        _check_keys(raw, ("mu", "floor", "force_apply", "reset", "cap_mult"), where=where)
        return OuterMomentumControl(
            mu=_opt_float(raw, "mu", low=0.0, high=MU_MAX, where=where),
            floor=_opt_float(raw, "floor", low=0.0, high=FLOOR_MAX, where=where),
            force_apply=_bool(raw, "force_apply", where=where),
            reset=_bool(raw, "reset", where=where),
            cap_mult=_opt_float(raw, "cap_mult", low=0.0, high=CAP_MULT_MAX, low_open=True, where=where),
            **_parse_common(raw, where=where),
        )
    if name == ENTRY_PROFILE:
        _check_keys(raw, ("steps",), where=where)
        steps = _opt_int(raw, "steps", minimum=1, maximum=1000, where=where)
        if steps is None:
            raise ControlsError(f"{where}.steps is required")
        return ProfileControl(steps=steps, **_parse_common(raw, where=where))
    if name == ENTRY_CHECKPOINT:
        _check_keys(raw, ("request_step",), where=where)
        step = raw.get("request_step")
        if not _is_int(step):
            raise ControlsError(f"{where}.request_step must be an integer, got {step!r}")
        try:
            step = validate_effective_from_step(step)
        except ValueError as exc:
            raise ControlsError(f"{where}.request_step: {exc}") from exc
        return CheckpointControl(request_step=int(step), **_parse_common(raw, where=where))
    if name == ENTRY_GOVERNOR:
        _check_keys(raw, ("hold_ahead_steps", "accum_target_multiplier", "accum_freeze", "pause"), where=where)
        return GovernorControl(
            hold_ahead_steps=_opt_int(raw, "hold_ahead_steps", minimum=1, where=where),
            accum_target_multiplier=_opt_float(
                raw, "accum_target_multiplier", low=0.0, high=ACCUM_MULTIPLIER_MAX, low_open=True, where=where,
            ),
            accum_freeze=_opt_int(raw, "accum_freeze", minimum=1, maximum=4096, where=where),
            pause=_bool(raw, "pause", where=where),
            **_parse_common(raw, where=where),
        )
    if name == ENTRY_EXPERT_REPAIR:
        _check_keys(raw, ("force_keyframe", "resync"), where=where)
        return ExpertRepairControl(
            force_keyframe=_repair_selectors(raw, "force_keyframe", where=where),
            resync=_repair_selectors(raw, "resync", where=where),
            **_parse_common(raw, where=where),
        )
    if name == ENTRY_NORM_CLIP:
        _check_keys(raw, ("multiplier",), where=where)
        multiplier = _opt_float(raw, "multiplier", low=2.0, high=5.0, where=where)
        if multiplier is None:
            raise ControlsError(f"{where}: multiplier is required")
        return NormClipControl(multiplier=multiplier, **_parse_common(raw, where=where))
    if name == ENTRY_HEAD_POLICY:
        _check_keys(raw, ("restart_every_tokens", "rewarm_min_updates", "policy_version"), where=where)
        period = _opt_int(raw, "restart_every_tokens", minimum=8_000_000_000, maximum=32_000_000_000, where=where)
        floor = _opt_int(raw, "rewarm_min_updates", minimum=8, maximum=64, where=where)
        version = _opt_int(raw, "policy_version", minimum=1, maximum=MAX_SEQUENCE, where=where)
        if period is None or floor is None or version is None:
            raise ControlsError(f"{where}: period, rewarm_min_updates and policy_version required")
        return HeadPolicyControl(restart_every_tokens=period, rewarm_min_updates=floor,
                                 policy_version=version, **_parse_common(raw, where=where))
    if name == ENTRY_FLEET_CORRECTION_SCALE:
        _check_keys(raw, ("scale",), where=where)
        scale = _opt_float(raw, "scale", low=1.0, high=FLEET_CORRECTION_SCALE_MAX, where=where)
        if scale is None:
            raise ControlsError(f"{where}: scale is required")
        return FleetCorrectionControl(scale=scale, **_parse_common(raw, where=where))
    if name == ENTRY_FOLD_BALANCE:
        _check_keys(raw, ("owner_coefficient", "fleet_optimizer", "muon_balance"), where=where)
        coefficient = _opt_float(raw, "owner_coefficient", low=0.0, high=OWNER_SUBTRACTION_COEF_MAX, where=where)
        optimizer = raw.get("fleet_optimizer")
        if optimizer is not None and optimizer not in FLEET_UPDATE_OPTIMIZERS:
            raise ControlsError(f"{where}: fleet_optimizer must be one of {FLEET_UPDATE_OPTIMIZERS}")
        balance = _opt_float(raw, "muon_balance", low=0.0, high=FLEET_MUON_BALANCE_MAX, low_open=True, where=where)
        if coefficient is None and optimizer is None and balance is None:
            raise ControlsError(f"{where}: at least one field is required")
        return FoldBalanceControl(owner_coefficient=coefficient, fleet_optimizer=optimizer,
                                  muon_balance=balance, **_parse_common(raw, where=where))
    if name == ENTRY_FOLD_COVERAGE:
        _check_keys(raw, ("ref_rows",), where=where)
        ref_rows = _opt_int(raw, "ref_rows", minimum=0, maximum=FOLD_REF_ROWS_MAX, where=where)
        if ref_rows is None:
            raise ControlsError(f"{where}: ref_rows is required")
        return FoldCoverageControl(ref_rows=ref_rows, **_parse_common(raw, where=where))
    if name == ENTRY_MERGE_WEIGHTING:
        _check_keys(raw, ("mode",), where=where)
        if raw.get("mode") not in ("uniform", "sqrt", "assignment"):
            raise ControlsError(f"{where}: mode must be uniform, sqrt, or assignment")
        return MergeWeightingControl(mode=raw["mode"], **_parse_common(raw, where=where))
    if name == ENTRY_ADAPTER_LR:
        _check_keys(raw, ("ratio",), where=where)
        ratio = _opt_float(raw, "ratio", low=0.1, high=2.5, where=where)
        if ratio is None:
            raise ControlsError(f"{where}: ratio is required")
        return AdapterLRControl(ratio=ratio, **_parse_common(raw, where=where))
    if name == ENTRY_OWNER_STEP_EVERY:
        _check_keys(raw, ("every",), where=where)
        every = _opt_int(raw, "every", minimum=1, maximum=OWNER_STEP_EVERY_MAX, where=where)
        if every is None:
            raise ControlsError(f"{where}: every is required")
        return OwnerStepEveryControl(every=every, **_parse_common(raw, where=where))
    if name == ENTRY_FAMILY_LR:
        raw = _canonical_family_controls(raw, LR_FAMILY_ALIASES, where=where, scoped=True)
        from mesh.runtime.family_lr import parse_family_key
        values, scoped = {}, {}
        for family in set(raw) - set(_COMMON_FIELDS):
            try:
                _, layer = parse_family_key(family)
            except ValueError as exc:
                raise ControlsError(f"{where}: {exc}") from exc
            value = _opt_float(raw, family, low=0.0, high=4.0, low_open=True, where=where)
            if value is None:
                raise ControlsError(f"{where}: {family} requires a number")
            (values if layer is None else scoped)[family] = value
        return FamilyLRControl(**values, scoped=scoped, **_parse_common(raw, where=where))
    if name == ENTRY_WD:
        _check_keys(raw, ("multiplier",), where=where)
        multiplier = _opt_float(raw, "multiplier", low=0.0, high=WD_MULTIPLIER_MAX, low_open=True, where=where)
        if multiplier is None:
            raise ControlsError(f"{where}: multiplier is required")
        return WDControl(multiplier=multiplier, **_parse_common(raw, where=where))
    if name == ENTRY_LR:
        from mesh.runtime.lambda_lr import refuse_live_override
        from mesh.runtime.lambda_seal import LambdaSealRefusal
        try:
            refuse_live_override(raw)
        except LambdaSealRefusal as exc:
            raise ControlsError(str(exc)) from exc
        _check_keys(raw, ("multiplier", "expert_multiplier", "shape", "horizon_tokens", "min_ratio"), where=where)
        shape = raw.get("shape")
        if shape is not None and shape not in LR_SHAPES:
            raise ControlsError(f"{where}: shape must be one of {LR_SHAPES}, got {shape!r}")
        horizon = _opt_float(raw, "horizon_tokens", low=0.0, high=1e18, low_open=True, where=where)
        min_ratio = _opt_float(raw, "min_ratio", low=0.0, high=1.0, where=where)
        if shape is not None and horizon is None:
            raise ControlsError(f"{where}: shape requires horizon_tokens")
        if shape is None and (horizon is not None or min_ratio is not None):
            raise ControlsError(f"{where}: horizon_tokens/min_ratio require a shape")
        return LRControl(
            multiplier=_opt_float(raw, "multiplier", low=0.0, high=LR_MULTIPLIER_MAX, low_open=True, where=where),
            expert_multiplier=_opt_float(raw, "expert_multiplier", low=0.0, high=LR_MULTIPLIER_MAX, low_open=True, where=where),
            shape=(str(shape) if shape is not None else None), horizon_tokens=horizon, min_ratio=min_ratio,
            **_parse_common(raw, where=where),
        )
    if name == ENTRY_DENSITY:
        _check_keys(raw, ("rda", "avg"), where=where)
        rda = _opt_float(raw, "rda", low=0.0, high=1.0, low_open=True, where=where)
        avg = _opt_float(raw, "avg", low=0.0, high=1.0, low_open=True, where=where)
        if rda is None:
            raise ControlsError(f"{where}: rda is required (avg alone cannot stage a density policy)")
        return TrunkDensityControl(rda=rda, avg=avg, **_parse_common(raw, where=where))
    if name == ENTRY_TERNARY_HYSTERESIS:
        _check_keys(raw, ("margin", "policy_version"), where=where)
        margin = raw.get("margin")
        version = _opt_int(raw, "policy_version", minimum=1, maximum=MAX_SEQUENCE, where=where)
        if not _is_number(margin) or margin < 0 or version is None:
            raise ControlsError(f"{where} requires a finite non-negative margin and positive policy_version")
        if margin > TERNARY_HYSTERESIS_MAX:
            raise ControlsError(
                f"{where}: margin {margin} exceeds {TERNARY_HYSTERESIS_MAX}; the incumbent bonus "
                "applies to the pair support AND the element band, and a band wider than "
                "alpha_row freezes the support (NEXT.md §6.4)"
            )
        if raw.get("ttl_s") is not None or raw.get("expires_step") is not None:
            raise ControlsError("ternary_hysteresis cannot expire; clear restores the sealed margin")
        return TernaryHysteresisControl(margin=float(margin), policy_version=version)
    if name == ENTRY_LS_REFRESH:
        _check_keys(raw, ("enabled", "bound"), where=where)
        if type(raw.get('enabled')) is not bool:
            raise ControlsError('ls_refresh requires enabled=true or false')
        bound = raw.get('bound', 0.01)
        if not _is_number(bound) or not 0 <= bound <= 0.01:
            raise ControlsError('ls_refresh bound must be finite and in [0, 0.01]')
        if raw.get('ttl_s') is not None or raw.get('expires_step') is not None:
            raise ControlsError('ls_refresh cannot expire; clear restores the sealed policy')
        return LSRefreshControl(enabled=raw['enabled'], bound=float(bound))
    if name == ENTRY_SUPPORT_DECAY:
        _check_keys(raw, ('enabled', 'rate'), where=where)
        rate = raw.get('rate', .0001)
        if type(raw.get('enabled')) is not bool or not _is_number(rate) or not 0 <= rate <= .01:
            raise ControlsError('support_decay requires boolean enabled and rate in [0, .01]')
        if raw.get('ttl_s') is not None or raw.get('expires_step') is not None:
            raise ControlsError('support_decay cannot expire; clear restores the sealed policy')
        return SupportDecayControl(enabled=raw['enabled'], rate=float(rate))
    if name in (ENTRY_ADAPTER_RESEED, ENTRY_ADAPTER_GRAD_CORRECTION):
        _check_keys(raw, ("mode",), where=where)
        allowed = ADAPTER_RESEED_MODES if name == ENTRY_ADAPTER_RESEED else ADAPTER_GRAD_CORRECTION_MODES
        mode = raw.get("mode")
        if not isinstance(mode, str) or mode not in allowed:
            raise ControlsError(f"{where}.mode must be one of {allowed}, got {mode!r}")
        if raw.get("ttl_s") is not None or raw.get("expires_step") is not None:
            raise ControlsError(f"{name} cannot expire; clear restores the sealed mode")
        control_type = ENTRY_TYPES[name]
        return control_type(mode=mode)
    if name == ENTRY_FOLD_CADENCE:
        from mesh.runtime.fold_cadence import FoldPolicy, validate_activation
        names = ("fold_every_tokens", "min_steps", "policy_version", "activate_at_tokens",
                 "publish_tokens", "old_policy_version", "old_origin_tokens", "old_window_tokens")
        _check_keys(raw, (*names, "phase"), where=where)
        if raw.get("phase", "commit") not in ("prepare", "commit"):
            raise ControlsError("fold_cadence phase must be prepare or commit")
        if raw.get("ttl_s") is not None or raw.get("expires_step") is not None:
            raise ControlsError("fold_cadence cannot expire; clear requires a coordinated new version")
        if any(type(raw.get(n)) is not int or raw[n] < 0 for n in names):
            raise ControlsError("fold_cadence requires integer policy and publish/old-schedule witness fields")
        try:
            policy = FoldPolicy(**{n: raw[n] for n in FoldPolicy.__dataclass_fields__})
            validate_activation(policy, old_version=raw["old_policy_version"], old_origin=raw["old_origin_tokens"],
                                old_cadence=raw["old_window_tokens"], publish_tokens=raw["publish_tokens"])
        except ValueError as exc:
            raise ControlsError(str(exc)) from exc
        return FoldCadenceControl(**{n: raw[n] for n in names}, phase=raw.get("phase", "commit"))
    if name == ENTRY_CLIP:
        raw = _canonical_family_controls(raw, CLIP_FAMILY_ALIASES, where=where)
        from mesh.runtime.family_clip_spec import CLIP_FAMILIES, FamilyClipError, parse_clip_mapping, spec_to_dict
        _check_keys(raw, CLIP_FAMILIES + ("expires_step", "ttl_s"), where=where)
        body = {key: value for key, value in raw.items() if key not in ("expires_step", "ttl_s")}
        try:
            parsed = parse_clip_mapping(body, where)
        except FamilyClipError as exc:
            message = str(exc)
            if where not in message:
                message = f"{where}: {message}"
            raise ControlsError(message) from exc
        if not parsed:
            raise ControlsError(f"{where}: at least one family is required")
        fields = {family: None for family in CLIP_FAMILIES}
        for family, spec in parsed.items():
            fields[family] = spec_to_dict(spec, family)
        return ClipControl(**fields, **_parse_common(raw, where=where))
    _check_keys(raw, ("log_every", "extra_keys"), where=where)
    keys = raw.get("extra_keys", [])
    if not isinstance(keys, list) or len(keys) > MAX_EXTRA_KEYS:
        raise ControlsError(f"{where}.extra_keys must be a list of at most {MAX_EXTRA_KEYS} strings")
    for k in keys:
        if not isinstance(k, str) or not k or len(k) > MAX_KEY_LEN:
            raise ControlsError(f"{where}.extra_keys entries must be non-empty strings (<= {MAX_KEY_LEN} chars)")
    return LogControl(
        log_every=_opt_int(raw, "log_every", minimum=0, maximum=1 << 20, where=where),
        extra_keys=tuple(str(k) for k in keys),
        **_parse_common(raw, where=where),
    )


@dataclass(frozen=True)
class ControlsDocument:
    sequence: int
    issued_at: str = ""
    note: str = ""
    entries: Mapping[str, Any] = field(default_factory=dict)

    @property
    def issued_at_epoch(self) -> float | None:
        return parse_issued_at(self.issued_at)

    def active_entries(self, *, step: int | None, now: float | None) -> dict[str, Any]:
        issued = self.issued_at_epoch
        return {
            name: entry for name, entry in self.entries.items()
            if entry.active(step=step, now=now, issued_at=issued)
        }

    def to_dict(self) -> dict:
        out: dict = {"schema": SCHEMA_VERSION, "sequence": int(self.sequence)}
        if self.issued_at:
            out["issued_at"] = str(self.issued_at)
        if self.note:
            out["note"] = str(self.note)
        out["entries"] = {name: entry_to_dict(entry) for name, entry in sorted(self.entries.items())}
        return out


def entry_to_dict(entry: Any) -> dict:
    """Explicit-field rendering (nulls kept, so a reader sees every knob)."""
    out: dict = {}
    for f in fields(entry):
        value = getattr(entry, f.name)
        if isinstance(entry, FamilyLRControl) and f.name == "scoped":
            out.update(value)
            continue
        if isinstance(entry, FamilyLRControl) and value is None and f.name not in ("expires_step", "ttl_s"):
            continue
        if isinstance(value, tuple):
            value = list(value)
        out[f.name] = value
    return out


def parse_controls_document(document: object) -> ControlsDocument:
    if not isinstance(document, Mapping):
        raise ControlsError("controls document must be a JSON object")
    unknown = set(document) - {"schema", "sequence", "issued_at", "note", "entries"}
    if unknown:
        raise ControlsError(f"document has unknown keys {sorted(unknown)}")
    schema = document.get("schema")
    if not _is_int(schema) or int(schema) != SCHEMA_VERSION:
        raise ControlsError(f"schema must be {SCHEMA_VERSION}, got {schema!r}")
    sequence = document.get("sequence")
    if not _is_int(sequence) or int(sequence) < 1 or int(sequence) > MAX_SEQUENCE:
        raise ControlsError(f"sequence must be a positive integer (<= {MAX_SEQUENCE}), got {sequence!r}")
    issued_at = document.get("issued_at", "")
    if not isinstance(issued_at, str):
        raise ControlsError("issued_at must be a string")
    issued_epoch = parse_issued_at(issued_at)
    note = document.get("note", "")
    if not isinstance(note, str) or len(note) > 1024:
        raise ControlsError("note must be a string of at most 1024 characters")
    raw_entries = document.get("entries")
    if not isinstance(raw_entries, Mapping):
        raise ControlsError("entries must be a JSON object")
    entries: dict[str, Any] = {}
    for name, raw in raw_entries.items():
        entry = parse_entry(str(name), raw)
        if entry.ttl_s is not None and issued_epoch is None:
            raise ControlsError(f"entries.{name}.ttl_s needs a parseable issued_at")
        entries[str(name)] = entry
    return ControlsDocument(sequence=int(sequence), issued_at=issued_at, note=note, entries=entries)


def parse_controls_text(text: str | bytes) -> ControlsDocument:
    if len(text) > MAX_FILE_BYTES:
        raise ControlsError(f"file too large ({len(text)} bytes > {MAX_FILE_BYTES})")
    try:
        check_json_depth(text, MAX_JSON_DEPTH)
    except ValueError as exc:
        raise ControlsError(str(exc)) from exc
    try:
        document = json.loads(text)
    except (TypeError, ValueError, RecursionError) as exc:
        raise ControlsError(f"not valid JSON: {exc}") from exc
    return parse_controls_document(document)


def render_controls(document: ControlsDocument | Mapping) -> str:
    """Canonical file text (what the ops tool writes); re-validated."""
    if isinstance(document, ControlsDocument):
        payload = document.to_dict()
    else:
        payload = dict(document)
    parse_controls_document(payload)
    text = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    if len(text.encode("utf-8")) > MAX_FILE_BYTES:
        raise ControlsError("rendered document exceeds MAX_FILE_BYTES")
    return text


def pack_pulled_document(document: ControlsDocument) -> tuple[dict, bytes]:
    """Values map plus the rendered JSON bytes for one T-44 ``document`` control.

    [DECISION] The canonical control map cannot be the entries object: B1.2 has
    no float and no null. ``entries_json`` is the UTF-8 JSON object of entries only.
    """
    from mesh.control.controls import document_values_map

    text = render_controls(document)
    canon = parse_controls_text(text)
    entries_json = json.dumps(
        {name: entry_to_dict(entry) for name, entry in sorted(canon.entries.items())},
        sort_keys=True, separators=(",", ":"),
    ).encode()
    return document_values_map(canon.issued_at, canon.note, entries_json), text.encode()


def _looks_like_json(raw: bytes) -> bool:
    return raw.lstrip().startswith(b"{")


class PulledControlsSource:
    """Bytes the session package got from the relay. Rank 0 stores them; poll validates.

    The bytes are a controls view, or a TrainerView body, or a trainer-view envelope
    (C-RC2-13). ``apply_pulled`` stores them and does not validate. ``withdraw`` drops
    them. Both take effect on the next poll.

    ``consume`` and ``withdraw`` share one lock. ``consume`` calls ``install(view_bytes)``
    while holding it, so validation and the full apply finish before ``withdraw`` can
    run, and after ``withdraw`` returns no install of the dropped view can start or
    still be in flight.

    [DECISION] Dyn mode is this object attached to RuntimeControls. With it absent,
    the file source is the only source. ``install`` must not call back into this
    source: the lock is not re-entrant. The queued bytes are consumed only after
    ``install`` returns; an exception leaves them queued.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._bytes: bytes | None = None
        self._epoch = 0
        self._withdraw_epoch = 0
        self._consumed_epoch = 0

    def apply_pulled(self, view_bytes: object) -> None:
        try:
            if not isinstance(view_bytes, (bytes, bytearray)):
                return
            data = bytes(view_bytes)
            with self._lock:
                # A repeat of the view that is already the latest event is not a new pull.
                # After withdraw the stored bytes are gone, so the same view is new again.
                if self._bytes is not None and data == self._bytes and self._epoch > self._withdraw_epoch:
                    return
                self._bytes = data
                self._epoch += 1
        except (KeyboardInterrupt, SystemExit):
            raise
        except BaseException:
            return

    def withdraw(self) -> None:
        """Drop the stored view. Idempotent while a withdraw is already the latest event.

        Holds the same lock as ``consume``. An in-flight ``install`` finishes first.
        After this returns, no ``install`` is in flight and a later ``consume`` does
        not hand out the dropped bytes. The next poll clears the accepted document
        and orders. A later ``apply_pulled`` is merged after that clear, including
        when both land before the poll runs.
        """
        with self._lock:
            if self._bytes is None and self._withdraw_epoch == self._epoch:
                return
            self._bytes = None
            self._epoch += 1
            self._withdraw_epoch = self._epoch

    def consume(self, install: Callable[[bytes], object]) -> bool:
        """Call ``install(view_bytes)`` while holding this source's lock.

        ``install`` validates and applies the queued view (document, orders, and
        broadcast bookkeeping) before it returns. A withdraw that is still the
        latest event does not call ``install``. A view stored after that withdraw
        does. Returns True when ``install`` was called.
        """
        with self._lock:
            if self._bytes is None or self._epoch == self._consumed_epoch:
                return False
            raw = bytes(self._bytes)
            epoch = self._epoch
            install(raw)
            self._consumed_epoch = epoch
            return True

    def snapshot(self) -> tuple[int, bytes | None]:
        with self._lock:
            return self._epoch, None if self._bytes is None else bytes(self._bytes)

    def changes_since(self, epoch: int) -> tuple[int, bool, bytes | None]:
        """Events after ``epoch``: ``(epoch, withdrew, view)``.

        ``withdrew`` is true when ``withdraw`` ran after ``epoch``. ``view`` is the bytes
        stored after that withdraw, or None when withdraw is still the latest event.
        """
        with self._lock:
            seen = int(epoch)
            if self._epoch == seen:
                return self._epoch, False, None
            view = None if self._bytes is None else bytes(self._bytes)
            return self._epoch, self._withdraw_epoch > seen, view


@dataclass(frozen=True)
class _Interpreted:
    doc: ControlsDocument | None
    effective: int
    doc_term: int
    order: dict | None
    wildcard: dict | None
    run_id: str
    participant_id: str
    document_element: dict | None
    order_bytes: bytes | None
    wildcard_bytes: bytes | None


def _order_applies(order: dict | None, *, participant_id: str | None, incarnation: int | None,
                   participant_term: int | None, now_ms: int) -> bool:
    """Select one order for this trainer (T-45, B3.3, PX-05).

    [DECISION] A specific order applies only when participant id, incarnation, and
    source participant_term all match the accepted identity. ``*`` applies to every
    trainer when its incarnation is 0; that row's participant_term is the wildcard
    source, not this trainer's term. Incarnation 0 on any other id does not apply.
    """
    if not order:
        return False
    action = order.get("action")
    if action not in ("drain", "stop", "rejoin", "upgrade"):
        return False
    if action == "upgrade" and (order.get("v") != 2 or order.get("participant_id") == "*"):
        return False
    try:
        expiry = int(order.get("expiry_unix_ms", 0))
        inc = int(order.get("incarnation"))
        source_term = int(order.get("participant_term"))
        target = order.get("participant_id")
    except (TypeError, ValueError):
        return False
    if isinstance(order.get("incarnation"), bool) or isinstance(order.get("participant_term"), bool):
        return False
    if expiry <= now_ms or not isinstance(target, str):
        return False
    if target == "*":
        return inc == 0
    if inc == 0 or participant_id is None or incarnation is None or participant_term is None:
        return False
    return target == participant_id and inc == int(incarnation) and source_term == int(participant_term)


def _order_term(order: dict | None) -> int:
    if not order:
        return 0
    try:
        return int(order.get("term", 0))
    except (TypeError, ValueError):
        return 0


def describe_entries(entries: Mapping[str, Any]) -> dict:
    return {name: entry_to_dict(entry) for name, entry in sorted(entries.items())}


# --------------------------------------------------------------------------
# checkpoint request planning (pure): feeds SaveSchedule entries
# --------------------------------------------------------------------------


def plan_checkpoint_entries(request_step: int, current_entries, default_save_every: int, *, enabled: bool | None = None):
    """Entries that make ``request_step`` a save step under the piecewise
    cadence, restoring the cadence otherwise in force at ``S + 512``.

    Returns the new sorted entry list, or None when ``S`` is already a save
    step (nothing to do) or saves are off (default 0, a learner).
    """
    from mesh.runtime.save_schedule import ScheduleEntry, is_save_step, parse_schedule_document, save_every_at

    s = int(validate_effective_from_step(request_step))
    default = int(default_save_every)
    if enabled is False or (default <= 0 and enabled is not True):
        return None
    entries = list(current_entries)
    if is_save_step(s, entries, default, enabled=enabled):
        return None
    restore_at = s + STEP_ALIGN
    restore_n = save_every_at(restore_at, entries, default, enabled=enabled)
    by_step = {int(e.effective_from_step): e for e in entries}
    by_step[s] = ScheduleEntry(s, s, "runtime_controls checkpoint request")
    if restore_at not in by_step:
        by_step[restore_at] = ScheduleEntry(restore_at, restore_n, "runtime_controls restore cadence")
    merged = sorted(by_step.values())
    parse_schedule_document({
        "schema": 1,
        "entries": [{"effective_from_step": e.effective_from_step, "save_every": e.save_every, "note": e.note}
                    for e in merged],
    })
    return merged


# --------------------------------------------------------------------------
# per-process state with file polling
# --------------------------------------------------------------------------


def _default_log(line: str) -> None:
    print(line, flush=True)


class RuntimeControls:
    """Per-process view of the controls document with file polling.

    Construct once (``from_env``), call ``sync_across_ranks`` (trainer) or
    ``safe_poll`` (syncer) at ONE point of the loop, then read
    ``active(step)``.  ``poll`` never raises.
    """

    def __init__(
        self,
        controls_file: str | os.PathLike | None,
        *,
        rank: int | None = None,
        log: Callable[[str], None] = _default_log,
        poll_every: int = DEFAULT_POLL_EVERY,
        clock: Callable[[], float] = time.time,
        step_aware: bool = True,
        pulled: PulledControlsSource | None = None,
        token_clock: Callable[[], int] | None = None,
        participant_id: str | None = None,
        incarnation: int | None = None,
        participant_term: int | None = None,
        active_filter: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
    ) -> None:
        self._file = Path(controls_file) if controls_file else None
        self._pulled = pulled
        self._token_clock = token_clock
        self._rank = rank
        self._log = log
        self._poll_every = max(1, int(poll_every))
        self._clock = clock
        self._step_aware = bool(step_aware)
        self._active_filter = active_filter
        self._doc: ControlsDocument | None = None
        self._raw: bytes = b""
        self._digest = ""
        self._sequence = 0  # floor: last accepted sequence
        self._version = 0  # increments on every accepted change / clear
        self._signature: tuple[int, int, int] | None = None
        self._invalid_signature: tuple[int, int, int] | None = None
        self._first_poll_done = False
        self._last_poll_step: int | None = None
        self._seen_file = False
        self._polls = 0
        self._log_failures = 0
        self._poll_failures_logged: set[str] = set()
        self._expiry_step_logged = False
        self._last_applied_key: tuple | None = None
        self._rebroadcast_pending = False
        self._rebroadcast_attempts = 0
        self._buffers: dict | None = None
        self._buffers_key: str | None = None
        self._pending_flag = FLAG_NONE
        self._broadcast_due = False
        # Rank 0 cleared a pulled acceptance that followers have not fully acked.
        # A later merge stays FLAG_REPLACE until that clear or replace is acked,
        # so a follower still holding the withdrawn orders drops them first.
        self._clear_unacked = False
        self._last_broadcast_flag = FLAG_NONE
        # True while the document state is UNKNOWN (first poll's reads all
        # failed); cleared by the next successful stat or a FileNotFound.
        self._read_unconfirmed = False
        # Set on every rank when a governor hold releases: the next loop-top
        # sync is a poll step regardless of ``step % poll_every`` so a document
        # rank 0 accepted during its step-less hold polls reaches every rank
        # before training resumes (Review round-4: rank-local multipliers).
        self._force_sync_once = False
        # [DECISION] Document term, the specific order term, and the wildcard order
        # term advance independently. A higher document does not roll an order
        # backward, and a higher wildcard term does not hide a newer specific order.
        # A missing control or order does not clear one already accepted.
        self._pull_generation = 0
        self._pull_key: tuple[int, int, int, int] = (0, 0, 0, 0)
        self._order: dict | None = None
        self._wildcard_order: dict | None = None
        # Highest order term accepted. Withdraw drops the order and keeps the floor,
        # so a lower term cannot return and the same term can be installed again.
        self._order_floor = 0
        self._wildcard_floor = 0
        self._document_effective = 0
        # Canonical pieces of the accepted view. Broadcast bytes are the merge of these,
        # never the last incoming view (a newer order must not drop an older document).
        self._view_run_id: str | None = None
        self._view_participant_id: str | None = None
        self._accepted_controls: dict[str, dict] = {}
        self._accepted_order_bytes: bytes | None = None
        self._accepted_wildcard_bytes: bytes | None = None
        self._participant_id: str | None = None
        self._incarnation: int | None = None
        self._participant_term: int | None = None
        if participant_id is not None or incarnation is not None or participant_term is not None:
            self.bind_participant(participant_id, incarnation, participant_term)

    @property
    def read_unconfirmed(self) -> bool:
        return bool(self._read_unconfirmed)

    def force_next_sync(self) -> None:
        self._force_sync_once = True

    @classmethod
    def from_env(
        cls,
        base_dir: str | os.PathLike | None,
        *,
        env: Mapping[str, str] | None = None,
        rank: int | None = None,
        log: Callable[[str], None] = _default_log,
        step_aware: bool = True,
    ) -> "RuntimeControls":
        env = os.environ if env is None else env
        override = str(env.get(ENV_FILE, "") or "").strip()
        if override:
            path: Path | None = Path(override)
        elif base_dir:
            path = Path(base_dir) / DEFAULT_FILENAME
        else:
            path = None
        try:
            poll_every = int(str(env.get(ENV_POLL_EVERY, DEFAULT_POLL_EVERY)).strip() or DEFAULT_POLL_EVERY)
        except ValueError:
            poll_every = DEFAULT_POLL_EVERY
        return cls(path, rank=rank, log=log, poll_every=poll_every, step_aware=step_aware)

    # -- properties ----------------------------------------------------------

    @property
    def controls_file(self) -> Path | None:
        return self._file

    @property
    def enabled(self) -> bool:
        return self._file is not None or self._pulled is not None

    @property
    def poll_every(self) -> int:
        return self._poll_every

    @property
    def document(self) -> ControlsDocument | None:
        return self._doc

    @property
    def sequence(self) -> int:
        return self._sequence

    @property
    def version(self) -> int:
        return self._version

    @property
    def digest(self) -> str:
        return self._digest

    @property
    def raw(self) -> bytes:
        return self._raw

    @property
    def order(self) -> dict | None:
        return self._order

    @property
    def wildcard_order(self) -> dict | None:
        return self._wildcard_order

    def bind_participant(self, participant_id: object, incarnation: object, participant_term: object) -> None:
        """Identity the session accepted. Specific orders match it exactly."""
        if not isinstance(participant_id, str) or not participant_id:
            raise ControlsError("participant_id is required")
        if isinstance(incarnation, bool) or isinstance(participant_term, bool):
            raise ControlsError("incarnation and participant_term must be integers")
        if not isinstance(incarnation, int) or not isinstance(participant_term, int):
            raise ControlsError("incarnation and participant_term must be integers")
        if incarnation < 0 or participant_term < 0:
            raise ControlsError("incarnation and participant_term must be uints")
        self._participant_id = participant_id
        self._incarnation = incarnation
        self._participant_term = participant_term

    @property
    def order_action(self) -> str | None:
        """Live drain/stop/rejoin for this participant. Unknown actions are ignored (B3.3.3)."""
        now_ms = int(self._clock() * 1000)
        for candidate in (self._order, self._wildcard_order):
            if _order_applies(
                candidate, participant_id=self._participant_id, incarnation=self._incarnation,
                participant_term=self._participant_term, now_ms=now_ms,
            ):
                return str(candidate["action"])
        return None

    def apply_pulled(self, view_bytes: object) -> None:
        """Store relay bytes. No-op unless a PulledControlsSource was attached. Never raises."""
        if self._pulled is None:
            return
        self._pulled.apply_pulled(view_bytes)

    def pulled_order(self) -> tuple[str, bytes] | None:
        """Delivery hint; the consumer must compare a live authenticated cut.

        File controls and an action string cannot authorize a handoff. Return
        copied canonical bytes, including the original replay ID and expiry.
        """
        if self._pulled is None or self._read_unconfirmed or self._view_run_id is None:
            return None
        from mesh.control.controls import ORDER
        now_ms = int(self._clock() * 1000)
        for candidate in (self._order, self._wildcard_order):
            if _order_applies(candidate, participant_id=self._participant_id,
                              incarnation=self._incarnation, participant_term=self._participant_term,
                              now_ms=now_ms):
                return self._view_run_id, ORDER.encode(candidate)
        return None

    def withdraw(self) -> None:
        """The pulled view is no longer authority. No-op without a pull source.

        Takes effect on the next ``poll``, which is what rank 0 broadcasts.
        Idempotent. Does not stat or clear the static file.
        """
        if self._pulled is None:
            return
        self._pulled.withdraw()

    def active(self, step: int | None = None, now: float | None = None) -> dict[str, Any]:
        """Non-expired, consumer-approved entries at ``step`` / ``now``.

        A consumer's active_filter also governs applied logs and metrics;
        the parsed document remains intact for diagnostics.
        """
        if self._doc is None:
            return {}
        # [DECISION] effective_tokens is an allocation-token boundary (T-44 / PX-05).
        # With no token clock the reading is 0, so a future boundary stays inert.
        # The file source has no token boundary.
        if self._pulled is not None and not self._tokens_reached():
            return {}
        if now is None:
            now = self._clock()
        if not self._step_aware:
            step = None
        active = self._doc.active_entries(step=step, now=now)
        return self._active_filter(active) if self._active_filter is not None else active

    def step_metrics(self, step: int | None = None) -> dict[str, float]:
        active = self.active(step)
        out = {
            "runtime_controls.sequence": float(self._sequence),
            "runtime_controls.active_entries": float(len(active)),
        }
        for name in ENTRY_TYPES:
            out[f"runtime_controls.{name}_active"] = 1.0 if name in active else 0.0
        return out

    # -- logging ---------------------------------------------------------------

    def _tag(self, step: int | None) -> str:
        parts = []
        if step is not None:
            parts.append(f"step={int(step)}")
        if self._rank is not None:
            parts.append(f"rank={int(self._rank)}")
        return " ".join(parts)

    def _safe_log(self, line: str) -> None:
        try:
            self._log(line)
        except (KeyboardInterrupt, SystemExit):
            raise
        except BaseException:  # noqa: BLE001 - telemetry must never unwind a rank
            self._log_failures += 1

    def note_applied(self, step: int | None = None, *, extra: Mapping[str, Any] | None = None) -> bool:
        """Log ``runtime_controls_applied=<json>`` when the ACTIVE set
        changed since the last call (accept, expiry, clear).  Returns True
        when a line was logged."""
        active = self.active(step)
        key = (self._version, tuple(sorted(active)), self._sequence)
        if key == self._last_applied_key:
            return False
        if self._last_applied_key is None and self._version == 0 and not active:
            self._last_applied_key = key  # inert from the start: nothing to announce
            return False
        self._last_applied_key = key
        payload = {
            "sequence": int(self._sequence),
            "version": int(self._version),
            "step": None if step is None else int(step),
            "doc": self._digest or "-",
            "active": describe_entries(active),
            "file": str(self._file),
        }
        if self._rank is not None:
            payload["rank"] = int(self._rank)
        if extra:
            payload.update(dict(extra))
        self._safe_log("runtime_controls_applied=" + json.dumps(payload, sort_keys=True, separators=(",", ":")))
        return True

    def note_expiry_step_unavailable(self) -> None:
        """Syncer: ``expires_step`` cannot be evaluated (no absolute step)."""
        if self._expiry_step_logged or self._doc is None:
            return
        if any(e.expires_step is not None for e in self._doc.entries.values()):
            self._expiry_step_logged = True
            self._safe_log(
                f"runtime_controls_expiry_step_unavailable {self._tag(None)} sequence={self._sequence} "
                "(this process has no absolute step: expires_step is ignored here; use ttl_s)"
            )

    # -- polling -----------------------------------------------------------------

    def _read_bounded(self) -> bytes:
        with open(self._file, "rb") as handle:
            return handle.read(MAX_FILE_BYTES + 1)

    def _accept(self, doc: ControlsDocument | None, raw: bytes, step: int | None, *, cleared: bool) -> None:
        self._doc = doc
        self._raw = raw
        self._digest = document_digest(raw) if raw else ""
        if doc is not None:
            self._sequence = int(doc.sequence)
        self._version += 1
        self._expiry_step_logged = False
        self._broadcast_due = True
        if cleared:
            self._safe_log(
                f"runtime_controls_file_cleared {self._tag(step)} version={self._version} "
                f"sequence_floor={self._sequence} file={self._file} (every entry cleared)"
            )
        else:
            assert doc is not None
            self._safe_log(
                f"runtime_controls_changed {self._tag(step)} version={self._version} sequence={doc.sequence} "
                f"doc={self._digest} entries={json.dumps(sorted(doc.entries), separators=(',', ':'))} "
                f"note={json.dumps(doc.note)} file={self._file}"
            )

    def _interpret_pulled(self, raw: bytes) -> _Interpreted:
        from mesh.control.controls import DOCUMENT_NAME, open_trainer_view, parse_controls_view, parsed_view_from_trainer
        from mesh.wire import ids
        from mesh.wire.status import DynError

        # [DECISION] The incoming ceiling is TRAINER_VIEW_BYTES and is applied
        # before any decode. A TrainerView is then verified. A controls view is
        # still capped at PAYLOAD_BYTES. Rank 0 broadcasts encode_accepted_view
        # of the accepted components, which stays at PAYLOAD_BYTES.
        if len(raw) > TRAINER_VIEW_BYTES:
            raise ControlsError(f"pulled view is {len(raw)} bytes > {TRAINER_VIEW_BYTES}")
        if open_trainer_view(raw) is not None:
            try:
                view = parsed_view_from_trainer(raw)
            except DynError as exc:
                raise ControlsError(str(exc)) from exc
        else:
            if len(raw) > PAYLOAD_BYTES:
                raise ControlsError(f"pulled view is {len(raw)} bytes > {PAYLOAD_BYTES}")
            try:
                view = parse_controls_view(raw)
            except DynError as exc:
                raise ControlsError(str(exc)) from exc
        doc = None
        effective = 0
        doc_term = 0
        for control in view.controls:
            if control.name != DOCUMENT_NAME:
                continue
            values = control.values
            if set(values) != {"entries_json", "issued_at", "note"}:
                raise ControlsError("document control values map is malformed")
            entries_json = values["entries_json"]
            issued_at = values["issued_at"]
            note = values["note"]
            if not isinstance(entries_json, (bytes, bytearray)) or not isinstance(issued_at, str) or not isinstance(note, str):
                raise ControlsError("document control values map is malformed")
            try:
                entries = json.loads(entries_json)
            except (TypeError, ValueError) as exc:
                raise ControlsError(f"entries_json: {exc}") from exc
            payload: dict = {"schema": SCHEMA_VERSION, "sequence": int(control.term), "entries": entries}
            if issued_at:
                payload["issued_at"] = issued_at
            if note:
                payload["note"] = note
            rendered = render_controls(payload)
            rendered_cid = ids.cid(rendered.encode())
            values_cid = ids.cid(control.values_bytes)
            if bytes(control.document_cid) not in (rendered_cid, values_cid):
                raise ControlsError("document_cid does not match the rendered document or the values bytes")
            doc = parse_controls_text(rendered)
            if int(doc.sequence) != int(control.term):
                raise ControlsError("document sequence does not equal the control term")
            effective = int(control.effective_tokens)
            doc_term = int(control.term)
            from mesh.control.controls import control_view_element
            try:
                document_element = control_view_element(control.row_bytes, control.values_bytes)
            except DynError as exc:
                raise ControlsError(str(exc)) from exc
            break
        else:
            document_element = None
        from mesh.control.controls import ORDER
        try:
            order_bytes = None if view.order is None else ORDER.encode(view.order)
            wildcard_bytes = None if view.wildcard_order is None else ORDER.encode(view.wildcard_order)
        except DynError as exc:
            raise ControlsError(str(exc)) from exc
        return _Interpreted(
            doc, effective, doc_term, view.order, view.wildcard_order, view.run_id, view.participant_id,
            document_element, order_bytes, wildcard_bytes,
        )

    def _tokens_reached(self) -> bool:
        if self._document_effective <= 0:
            return True
        if self._token_clock is None:
            return False
        try:
            return int(self._token_clock()) >= int(self._document_effective)
        except (KeyboardInterrupt, SystemExit):
            raise
        except BaseException:
            return False

    def _take_order(self, incoming: dict | None, held: dict | None, floor: int) -> tuple[dict | None, bool]:
        """Higher term replaces. Below ``floor`` stays out. The same term while held stays.

        [DECISION] Withdraw drops the order object and keeps the floor. The same
        term then installs again, because nothing is held. A lower term does not.
        """
        if incoming is None or _order_term(incoming) < int(floor):
            return held, False
        if held is not None and _order_term(incoming) <= _order_term(held):
            return held, False
        return incoming, True

    def _merge_pulled(self, parsed: _Interpreted, raw: bytes, step: int | None, *, version: int | None) -> str:
        """Apply one view. Returns ``changed``, ``regressed``, ``stale``, or ``oversize``.

        [DECISION] Each of document term, specific order term, and wildcard order
        term moves only forward. Equal document term with different bytes does not
        replace the held document. Absence does not clear a held document or order.
        [DECISION] A merge whose canonical bytes exceed ``PAYLOAD_BYTES`` is not
        accepted. Each incoming view can fit the broadcast buffer while the merge
        does not. Rank 0 keeps the previous accepted bytes so it does not diverge
        from ranks that would reject the oversized payload.
        """
        changed = False
        regressed = False
        # [DECISION] Rolled back if the merged encoding does not fit the broadcast buffer.
        held = (
            self._doc, self._sequence, self._document_effective, dict(self._accepted_controls),
            self._order, self._wildcard_order, self._accepted_order_bytes, self._accepted_wildcard_bytes,
            self._view_run_id, self._view_participant_id, self._order_floor, self._wildcard_floor,
        )
        if parsed.doc is not None:
            same_term = self._doc is not None and parsed.doc_term == self._sequence
            if parsed.doc_term < self._sequence or (same_term and parsed.doc.to_dict() != self._doc.to_dict()):
                pass
            elif same_term:
                pass
            elif self._doc is not None and parsed.doc_term > self._sequence and parsed.effective < self._document_effective:
                regressed = True
            else:
                self._doc = parsed.doc
                self._sequence = int(parsed.doc.sequence)
                self._document_effective = int(parsed.effective)
                if parsed.document_element is not None:
                    self._accepted_controls[parsed.document_element["name"]] = parsed.document_element
                changed = True
        order, order_changed = self._take_order(parsed.order, self._order, self._order_floor)
        wildcard, wild_changed = self._take_order(parsed.wildcard, self._wildcard_order, self._wildcard_floor)
        if order_changed:
            self._accepted_order_bytes = parsed.order_bytes
            self._order_floor = _order_term(order)
        if wild_changed:
            self._accepted_wildcard_bytes = parsed.wildcard_bytes
            self._wildcard_floor = _order_term(wildcard)
        if order_changed or wild_changed:
            self._order = order
            self._wildcard_order = wildcard
            changed = True
        if changed:
            if self._view_run_id is None:
                self._view_run_id = parsed.run_id
                self._view_participant_id = parsed.participant_id
            merged = self._serialize_accepted()
            if len(merged) > PAYLOAD_BYTES:
                (self._doc, self._sequence, self._document_effective, self._accepted_controls,
                 self._order, self._wildcard_order, self._accepted_order_bytes,
                 self._accepted_wildcard_bytes, self._view_run_id, self._view_participant_id,
                 self._order_floor, self._wildcard_floor) = held
                return "oversize"
            self._raw = merged
            self._digest = document_digest(self._raw)
            self._expiry_step_logged = False
            self._pull_key = (
                self._sequence, self._document_effective, _order_term(self._order), _order_term(self._wildcard_order),
            )
            if version is None:
                self._version += 1
                self._broadcast_due = True
                # A withdraw followers have not acked must clear them before this
                # merge. A plain payload would keep their pre-withdraw orders.
                self._pending_flag = FLAG_REPLACE if self._clear_unacked else FLAG_PAYLOAD
                self._safe_log(
                    f"runtime_controls_changed {self._tag(step)} version={self._version} sequence={self._sequence} "
                    f"doc={self._digest} order={self.order_action or '-'} "
                    f"entries={json.dumps(sorted(self._doc.entries) if self._doc is not None else [], separators=(',', ':'))}"
                )
            else:
                self._version = int(version)
                self._safe_log(
                    f"runtime_controls_installed {self._tag(step)} version={self._version} sequence={self._sequence} "
                    f"doc={self._digest} order={self.order_action or '-'} "
                    f"entries={json.dumps(sorted(self._doc.entries) if self._doc is not None else [], separators=(',', ':'))}"
                )
            return "changed"
        if version is not None:
            self._version = int(version)
        return "regressed" if regressed else "stale"

    def _pulled_view_held(self) -> bool:
        return (
            self._doc is not None
            or self._order is not None
            or self._wildcard_order is not None
            or bool(self._accepted_controls)
            or self._accepted_order_bytes is not None
            or self._accepted_wildcard_bytes is not None
            or self._raw != b""
        )

    def _clear_pulled_view(self) -> None:
        """Drop the accepted pulled document and both orders.

        [DECISION] B4.6 rule 5: a withdrawn head is not authority for controls or
        orders. The sequence floor stays, as it does when a controls file
        disappears, so a lower document term cannot return. The held document is
        gone, so the next apply of that same term installs. Each order floor stays
        with the sequence floor: the same order term installs again and a lower
        one does not. ``effective_tokens`` belongs to the dropped document. The
        participant bind and the sticky view ``run_id`` / ``participant_id`` stay.
        """
        self._doc = None
        self._raw = b""
        self._digest = ""
        self._document_effective = 0
        self._order = None
        self._wildcard_order = None
        self._accepted_controls = {}
        self._accepted_order_bytes = None
        self._accepted_wildcard_bytes = None
        self._pull_key = (0, 0, 0, 0)
        self._expiry_step_logged = False

    def _install_withdraw(self, step: int | None, *, version: int | None = None) -> bool:
        """Clear pulled acceptance. Rank 0 bumps the version; a follower adopts ``version``."""
        already = not self._pulled_view_held()
        if version is None and already:
            return False
        self._clear_pulled_view()
        if version is None:
            self._version += 1
            self._broadcast_due = True
            self._pending_flag = FLAG_CLEAR
            self._clear_unacked = True
            self._safe_log(
                f"runtime_controls_withdrawn {self._tag(step)} version={self._version} "
                f"sequence_floor={self._sequence} (pulled controls and orders dropped)"
            )
            return True
        self._version = int(version)
        self._safe_log(
            f"runtime_controls_installed {self._tag(step)} version={self._version} cleared=1 withdrawn=1 "
            f"sequence_floor={self._sequence}"
        )
        return not already

    def _capture_acceptance(self) -> tuple:
        """Post-clear acceptance. A failed replacement view restores this, not the pre-poll document."""
        return (
            self._doc, self._raw, self._digest, self._sequence, self._version,
            self._pending_flag, self._broadcast_due, self._pull_key,
            self._order, self._wildcard_order, self._document_effective,
            self._view_run_id, self._view_participant_id, dict(self._accepted_controls),
            self._accepted_order_bytes, self._accepted_wildcard_bytes,
            self._order_floor, self._wildcard_floor, self._expiry_step_logged,
            self._clear_unacked,
        )

    def _restore_acceptance(self, snap: tuple) -> None:
        (self._doc, self._raw, self._digest, self._sequence, self._version,
         self._pending_flag, self._broadcast_due, self._pull_key,
         self._order, self._wildcard_order, self._document_effective,
         self._view_run_id, self._view_participant_id, self._accepted_controls,
         self._accepted_order_bytes, self._accepted_wildcard_bytes,
         self._order_floor, self._wildcard_floor, self._expiry_step_logged,
         self._clear_unacked) = snap

    def _raise_floors(self, sequence: int, order_floor: int, wildcard_floor: int) -> None:
        """Raise floors to rank 0's header values. Never lowers one.

        [DECISION] A follower that missed the payload still learns the floor on
        FLAG_CLEAR / FLAG_REPLACE. A lower term then stays rejected on every rank.
        """
        if int(sequence) > int(self._sequence):
            self._sequence = int(sequence)
        if int(order_floor) > int(self._order_floor):
            self._order_floor = int(order_floor)
        if int(wildcard_floor) > int(self._wildcard_floor):
            self._wildcard_floor = int(wildcard_floor)

    def _serialize_accepted(self) -> bytes:
        """Canonical bytes of every accepted component, not the last incoming view."""
        from mesh.control.controls import encode_accepted_view

        if self._view_run_id is None or self._view_participant_id is None:
            return b""
        from mesh.wire.status import DynError

        try:
            return encode_accepted_view(
                self._view_run_id, self._view_participant_id, list(self._accepted_controls.values()),
                order=self._accepted_order_bytes, wildcard_order=self._accepted_wildcard_bytes,
            )
        except DynError as exc:
            raise ControlsError(str(exc)) from exc

    def _source_withdraw_pending(self, source: object) -> bool:
        """True when this source has withdrawn since the generation we last acked.

        Read only while that source's lock is held (inside ``consume``), or when
        no other thread mutates the source.
        """
        withdraw_epoch = getattr(source, "_withdraw_epoch", None)
        if type(withdraw_epoch) is not int:
            return False
        return withdraw_epoch > self._pull_generation

    def _ack_source_epoch(self, source: object) -> None:
        epoch_now = getattr(source, "_epoch", None)
        if type(epoch_now) is int and epoch_now > self._pull_generation:
            self._pull_generation = epoch_now

    def _read_pulled_event(self) -> tuple[int, bool, bytes | None]:
        """Queued event for a source that has no ``consume``.

        [DECISION] ``changes_since`` is the round-7 read (withdraw bit + view).
        A source with only ``snapshot`` has no withdraw bit: a new epoch is a view.
        The static file path does not come here.
        """
        source = self._pulled
        assert source is not None
        changes = getattr(source, "changes_since", None)
        if callable(changes):
            epoch, withdrew, view = changes(self._pull_generation)
            return int(epoch), bool(withdrew), view
        epoch, raw = source.snapshot()
        epoch = int(epoch)
        if epoch == self._pull_generation:
            return epoch, False, None
        return epoch, False, raw

    def _install_consumed_bytes(self, raw: bytes, step: int | None, *, cleared: bool) -> bool:
        """Validate ``raw`` and apply it. True when the merged view changed the acceptance.

        Broadcast bookkeeping finishes before this returns. A failure after a clear
        keeps the cleared acceptance. The caller ORs its own ``cleared`` flag into
        the poll result.
        """
        baseline = self._capture_acceptance() if cleared else None
        try:
            parsed = self._interpret_pulled(raw)
            if self._view_run_id is not None and (
                parsed.run_id != self._view_run_id or parsed.participant_id != self._view_participant_id
            ):
                raise ControlsError("view run_id or participant_id does not match the accepted view")
        except (KeyboardInterrupt, SystemExit):
            raise
        except ControlsError as exc:
            self._safe_log(
                f"runtime_controls_INVALID {self._tag(step)} reason={exc} "
                f"(view ignored; sequence={self._sequence})"
            )
            return False
        except BaseException as exc:
            if baseline is None:
                raise
            self._restore_acceptance(baseline)
            self._safe_log(
                f"runtime_controls_poll_FAILED {self._tag(step)} file={self._file} "
                f"err={type(exc).__name__}: {str(exc)[:120]} (withdrawn state kept; view ignored)"
            )
            return False
        try:
            status = self._merge_pulled(parsed, raw, step, version=None)
        except (KeyboardInterrupt, SystemExit):
            raise
        except BaseException as exc:
            if baseline is None:
                raise
            self._restore_acceptance(baseline)
            self._safe_log(
                f"runtime_controls_poll_FAILED {self._tag(step)} file={self._file} "
                f"err={type(exc).__name__}: {str(exc)[:120]} (withdrawn state kept; view ignored)"
            )
            return False
        if status == "changed" and (cleared or self._clear_unacked):
            # Followers may still hold the pre-withdraw orders, including when
            # the clear and this view were polled separately and the clear has
            # not been acknowledged yet.
            self._pending_flag = FLAG_REPLACE
            self._broadcast_due = True
            return True
        if status == "changed":
            return True
        if status == "oversize":
            self._safe_log(
                f"runtime_controls_INVALID {self._tag(step)} reason=merged_view_exceeds_{PAYLOAD_BYTES} "
                f"(view ignored; sequence={self._sequence})"
            )
            return False
        if status == "regressed":
            self._safe_log(
                f"runtime_controls_INVALID {self._tag(step)} reason=effective_tokens_regressed "
                f"got={parsed.effective} held={self._document_effective} (document ignored)"
            )
            return False
        if not cleared:
            self._safe_log(
                f"runtime_controls_REJECTED {self._tag(step)} reason=non_monotonic_sequence "
                f"got={parsed.doc_term} floor={self._sequence} (document ignored)"
            )
        return False

    def _poll_pulled_changes(self, step: int | None) -> bool:
        """Read-then-install for a source with no ``consume``. The static file path is elsewhere.

        [DECISION] A withdraw observed in this read clears first. A view stored
        after that withdraw is then merged against the empty acceptance, so an
        order the withdrawn head had installed cannot survive a newer view that
        omits it. Both events can land before one poll. The bytes are copied out
        before the apply; a source that can withdraw concurrently must provide
        ``consume`` so the apply holds its lock.
        """
        assert self._pulled is not None
        epoch, withdrew, raw = self._read_pulled_event()
        if epoch == self._pull_generation:
            return False
        self._pull_generation = epoch
        cleared = False
        if withdrew:
            cleared = self._install_withdraw(step)
        if raw is None:
            return cleared
        return self._install_consumed_bytes(raw, step, cleared=cleared) or cleared

    def _poll_pulled_consume(self, step: int | None) -> bool:
        """Install through ``source.consume`` so validate+apply share the source lock.

        [DECISION] A pending withdraw clears before the merge, including when the
        install callback itself observes the withdraw under the source lock. A view
        that arrives after that withdraw is merged onto the cleared acceptance.
        After the callback returns, a withdraw that won the lock is applied before
        this poll returns, and one later queued view is consumed with it, so rank 0
        broadcasts the post-withdraw acceptance.
        """
        source = self._pulled
        assert source is not None
        consume = source.consume
        # Parent withdraw state (PulledControlsSource.withdraw / L1's _h_withdraw).
        # A source whose consume is the only queue does not have to implement this.
        changes = getattr(source, "changes_since", None)
        if callable(changes):
            _epoch, withdrew, _view = changes(self._pull_generation)
        else:
            withdrew = False
        cleared = False
        if withdrew:
            cleared = self._install_withdraw(step)
        changed = False

        def install(raw: bytes) -> bool:
            nonlocal changed, cleared
            applied = False
            if self._source_withdraw_pending(source):
                if self._install_withdraw(step):
                    cleared = True
                    applied = True
            if self._install_consumed_bytes(raw, step, cleared=cleared):
                changed = True
                applied = True
            self._ack_source_epoch(source)
            # True when this callback changed the acceptance. A source that ignores
            # the result (L1 marks the generation consumed because install returned
            # at all) still drops a rejected view. An exception is not an apply.
            return applied

        consumed = bool(consume(install))
        try:
            # A withdraw that took the lock after ``install`` returned, or a view that
            # landed in that window, still belongs to this poll. One extra consume is
            # enough: ``consume`` itself will not call ``install`` for a dropped view.
            if not callable(changes):
                return bool(cleared or changed)
            epoch2, withdrew2, view2 = changes(self._pull_generation)
            if withdrew2 and view2 is None:
                if self._install_withdraw(step):
                    cleared = True
                self._pull_generation = epoch2
            elif withdrew2 and view2 is not None:
                if self._install_withdraw(step):
                    cleared = True
                if consume(install):
                    consumed = True
                elif self._pull_generation < epoch2:
                    epoch3, withdrew3, view3 = changes(self._pull_generation)
                    if view3 is None and withdrew3:
                        self._pull_generation = epoch3
            elif not consumed and not changed and epoch2 != self._pull_generation and not withdrew2:
                self._pull_generation = epoch2
        except (KeyboardInterrupt, SystemExit):
            raise
        except BaseException as exc:
            # [DECISION] consume has already retired the queued bytes. Raising here
            # would make safe_poll restore the pre-poll acceptance and lose that
            # view until some later source event. Keep the apply.
            self._safe_log(
                f"runtime_controls_poll_FAILED {self._tag(step)} file={self._file} "
                f"err={type(exc).__name__}: {str(exc)[:120]} (consumed view kept)"
            )
        return bool(cleared or changed)

    def _poll_pulled(self, step: int | None) -> bool:
        if step is not None:
            step = int(step)
            if self._last_poll_step == step:
                return False
            if self._first_poll_done and step % self._poll_every != 0:
                return False
            self._last_poll_step = step
        self._first_poll_done = True
        self._polls += 1
        assert self._pulled is not None
        if callable(getattr(self._pulled, "consume", None)):
            return self._poll_pulled_consume(step)
        return self._poll_pulled_changes(step)

    def poll(self, step: int | None = None) -> bool:
        """Re-read the file if it changed; True when the held document
        changed (accepted or cleared).  Stat cadence: first call, then when
        ``step % poll_every == 0`` (step-less callers poll every call)."""
        if self._pulled is not None:
            return self._poll_pulled(step)
        if self._file is None:
            return False
        if step is not None:
            step = int(step)
            if self._last_poll_step == step:
                return False
            if self._first_poll_done and step % self._poll_every != 0:
                return False
            self._last_poll_step = step
        first_poll = not self._first_poll_done
        self._first_poll_done = True
        self._polls += 1
        # The FIRST poll of a process decides whether a restored live override
        # survives (an absent document is a clear): a transient stat error
        # there is retried instead of being read as "no document".
        attempts = 3 if first_poll else 1
        stat = None
        for attempt in range(attempts):
            try:
                stat = os.stat(self._file)
                break
            except FileNotFoundError:
                self._read_unconfirmed = False  # a definitive absence
                if self._seen_file:
                    self._seen_file = False
                    self._signature = None
                    self._invalid_signature = None
                    if self._doc is not None:
                        self._accept(None, b"", step, cleared=True)
                        self._pending_flag = FLAG_CLEAR
                        return True
                return False
            except OSError as exc:
                if attempt + 1 < attempts:
                    time.sleep(0.2)
                    continue
                if first_poll or self._read_unconfirmed:
                    self._read_unconfirmed = True  # stays UNCONFIRMED until a document is read or absence confirmed
                self._safe_log(f"runtime_controls_stat_FAILED {self._tag(step)} file={self._file} "
                               f"error={type(exc).__name__}: {exc}"
                               + (" (document state UNCONFIRMED: applied controls kept)" if self._read_unconfirmed else ""))
                return False
        assert stat is not None
        signature = (int(stat.st_mtime_ns), int(stat.st_size), int(stat.st_ino))
        if signature == self._signature or signature == self._invalid_signature:
            self._read_unconfirmed = False  # a signature we have READ before: the state is known
            return False
        try:
            if int(stat.st_size) > MAX_FILE_BYTES:
                raise ControlsError(f"file too large ({int(stat.st_size)} bytes > {MAX_FILE_BYTES})")
            raw = self._read_bounded()
            doc = parse_controls_text(raw)
        except ControlsError as exc:
            self._invalid_signature = signature
            self._read_unconfirmed = False  # read (and rejected): the state is known
            self._safe_log(f"runtime_controls_INVALID {self._tag(step)} file={self._file} reason={exc} "
                           f"(file ignored; sequence={self._sequence})")
            return False
        except OSError as exc:
            if first_poll or self._read_unconfirmed:
                self._read_unconfirmed = True  # a stat that succeeded does not confirm a document: the READ does
            self._safe_log(f"runtime_controls_read_FAILED {self._tag(step)} file={self._file} "
                           f"error={type(exc).__name__}: {exc}"
                           + (" (document state UNCONFIRMED: applied controls kept)" if self._read_unconfirmed else ""))
            return False
        self._read_unconfirmed = False  # the document was read (accepted, rejected or unchanged: its state is known)
        self._seen_file = True
        self._invalid_signature = None
        if int(doc.sequence) <= int(self._sequence):
            self._invalid_signature = signature
            self._safe_log(
                f"runtime_controls_REJECTED {self._tag(step)} reason=non_monotonic_sequence "
                f"got={doc.sequence} floor={self._sequence} file={self._file} (document ignored)"
            )
            return False
        self._signature = signature
        self._accept(doc, raw, step, cleared=False)
        self._pending_flag = FLAG_PAYLOAD
        return True

    def safe_poll(self, step: int | None = None) -> bool:
        """``poll`` that can NEVER unwind the caller; a failure restores the
        pre-call state and logs once per distinct error."""
        snapshot = (self._doc, self._raw, self._digest, self._sequence, self._version,
                    self._signature, self._invalid_signature, self._seen_file, self._pending_flag,
                    self._broadcast_due, self._pull_generation, self._pull_key, self._order,
                    self._wildcard_order, self._document_effective, self._view_run_id,
                    self._view_participant_id, dict(self._accepted_controls), self._accepted_order_bytes,
                    self._accepted_wildcard_bytes, self._order_floor, self._wildcard_floor,
                    self._clear_unacked)
        try:
            return bool(self.poll(step))
        except (KeyboardInterrupt, SystemExit):
            raise
        except BaseException as exc:  # noqa: BLE001 - see docstring
            (self._doc, self._raw, self._digest, self._sequence, self._version,
             self._signature, self._invalid_signature, self._seen_file, self._pending_flag,
             self._broadcast_due, self._pull_generation, self._pull_key, self._order,
             self._wildcard_order, self._document_effective, self._view_run_id,
             self._view_participant_id, self._accepted_controls, self._accepted_order_bytes,
             self._accepted_wildcard_bytes, self._order_floor, self._wildcard_floor,
             self._clear_unacked) = snapshot
            key = f"{type(exc).__name__}: {str(exc)[:120]}"
            if key not in self._poll_failures_logged:
                if len(self._poll_failures_logged) >= 64:
                    self._poll_failures_logged.clear()
                self._poll_failures_logged.add(key)
                self._safe_log(f"runtime_controls_poll_FAILED {self._tag(step)} file={self._file} err={key} "
                               "(treated as unchanged)")
            return False

    # -- broadcast receivers ------------------------------------------------------

    def install_bytes(self, raw: bytes, version: int, *, step: int | None = None) -> None:
        """Adopt rank 0's accepted FILE BYTES verbatim (re-parsed here, the
        same validation as the file; monotonicity was rank 0's check)."""
        raw = bytes(raw)
        if not _looks_like_json(raw):
            status = self._merge_pulled(self._interpret_pulled(raw), raw, step, version=int(version))
            if status == "oversize":
                raise ControlsError(f"merged view exceeds {PAYLOAD_BYTES}")
            return
        doc = parse_controls_text(raw)
        self._doc = doc
        self._raw = bytes(raw)
        self._digest = document_digest(self._raw)
        self._sequence = int(doc.sequence)
        self._version = int(version)
        self._expiry_step_logged = False
        self._safe_log(
            f"runtime_controls_installed {self._tag(step)} version={self._version} sequence={doc.sequence} "
            f"doc={self._digest} entries={json.dumps(sorted(doc.entries), separators=(',', ':'))}"
        )

    def install_clear(self, version: int, *, step: int | None = None) -> None:
        if self._pulled is not None:
            self._install_withdraw(step, version=int(version))
            return
        self._doc = None
        self._raw = b""
        self._digest = ""
        self._version = int(version)
        self._safe_log(f"runtime_controls_installed {self._tag(step)} version={self._version} cleared=1 "
                       f"sequence_floor={self._sequence}")

    def adopt_version(self, version: int) -> None:
        self._version = int(version)

    # -- rank-0 broadcast bookkeeping -----------------------------------------------

    def buffers(self, device=None) -> dict:
        key = str(device)
        if self._buffers is None or self._buffers_key != key:
            import torch

            self._buffers = {
                "header": torch.zeros(HEADER_LEN, dtype=torch.int64, device=device),
                "payload": torch.zeros(PAYLOAD_BYTES, dtype=torch.uint8, device=device),
                "ack": torch.zeros(1, dtype=torch.int64, device=device),
                "stage": torch.zeros(PAYLOAD_BYTES, dtype=torch.uint8),
            }
            self._buffers_key = key
        return self._buffers

    def prepare_payload(self, step: int, payload) -> tuple[bool, int, int]:
        """Rank 0 before the header broadcast: poll and stage this step's
        payload.  Returns ``(changed, flag, nbytes)``; never raises."""
        changed = self.safe_poll(step)
        flag = FLAG_NONE
        if changed or self._broadcast_due:
            # `_broadcast_due` covers a document accepted by a step-less poll
            # (inside a governor hold): it still rides the next loop-top sync.
            flag = self._pending_flag
            changed = True
        elif self._rebroadcast_pending:
            # Resend the flag that was not fully acked. Recomputing it from the
            # held document would turn a post-withdraw replace into a plain merge,
            # and a follower that still has the old order would keep it.
            # A pulled view with no document still rebroadcasts as payload while
            # those bytes are held. FLAG_CLEAR stays the file-disappearance signal
            # and the signal for an empty pulled acceptance.
            flag = self._pending_flag
            if flag not in (FLAG_PAYLOAD, FLAG_CLEAR, FLAG_REPLACE):
                if self._pulled is not None and self._raw:
                    flag = FLAG_PAYLOAD
                else:
                    flag = FLAG_CLEAR if self._doc is None else FLAG_PAYLOAD
        if flag == FLAG_NONE and self._read_unconfirmed:
            return False, FLAG_UNREAD, 0
        if flag == FLAG_NONE:
            return False, FLAG_NONE, 0
        if self._clear_unacked and flag == FLAG_PAYLOAD:
            flag = FLAG_REPLACE
            self._pending_flag = FLAG_REPLACE
        self._last_broadcast_flag = flag
        self._broadcast_due = False
        nbytes = 0
        if flag in (FLAG_PAYLOAD, FLAG_REPLACE):
            try:
                import torch

                raw = self._raw
                if len(raw) > PAYLOAD_BYTES:
                    raise ControlsError(f"document bytes {len(raw)} exceed the wire buffer {PAYLOAD_BYTES}")
                stage = self.buffers(payload.device)["stage"]
                stage.zero_()
                if raw:
                    stage[: len(raw)].copy_(torch.frombuffer(bytearray(raw), dtype=torch.uint8))
                payload.copy_(stage)
                nbytes = len(raw)
            except (KeyboardInterrupt, SystemExit):
                raise
            except BaseException as exc:  # noqa: BLE001 - header must still run
                self._safe_log(f"runtime_controls_encode_FAILED step={int(step)} rank=0 "
                               f"err={type(exc).__name__}: {str(exc)[:120]} (retried next poll)")
                self._rebroadcast_pending = True
                return False, FLAG_NONE, 0
        return changed, flag, nbytes

    def note_ack(self, step: int, acked: int, world_size: int) -> None:
        acked, world_size = int(acked), int(world_size)
        self._safe_log(
            f"runtime_controls_broadcast_done step={int(step)} rank=0 version={self._version} "
            f"sequence={self._sequence} doc={self._digest or '-'} acked={acked}/{world_size}"
        )
        if acked >= world_size:
            if self._last_broadcast_flag in (FLAG_CLEAR, FLAG_REPLACE):
                self._clear_unacked = False
            self._rebroadcast_pending = False
            self._rebroadcast_attempts = 0
            return
        self._rebroadcast_attempts += 1
        if self._rebroadcast_attempts > MAX_REBROADCAST_ATTEMPTS:
            self._rebroadcast_pending = False
            self._rebroadcast_attempts = 0
            self._safe_log(
                f"runtime_controls_rebroadcast_EXHAUSTED step={int(step)} rank=0 version={self._version} "
                f"acked={acked}/{world_size} attempts={MAX_REBROADCAST_ATTEMPTS} "
                "(a rank never installed the document; collective decisions stay rank-0 verdicts)"
            )
            return
        self._rebroadcast_pending = True
        self._safe_log(
            f"runtime_controls_rebroadcast_PENDING step={int(step)} rank=0 version={self._version} "
            f"acked={acked}/{world_size} attempt={self._rebroadcast_attempts}/{MAX_REBROADCAST_ATTEMPTS}"
        )


def broadcast_enabled(env: Mapping[str, str] | None = None) -> bool:
    env = os.environ if env is None else env
    return str(env.get(ENV_BROADCAST, "1")).strip() != "0"


def sync_across_ranks(
    controls: RuntimeControls,
    step: int,
    *,
    rank: int,
    world_size: int,
    device=None,
    group=None,
    broadcast: bool = True,
) -> bool:
    """Loop-top controls sync; True when THIS rank's document changed.

    Same collective invariant as ``save_schedule.sync_across_ranks``: on a
    poll step every rank joins the header broadcast; iff a payload/clear is
    flagged, every rank joins the payload broadcast and the ack all-reduce;
    every rank-local operation in between is wrapped so no rank can skip a
    collective.  Non-poll steps run no collective on any rank (pure step
    arithmetic, uniform by construction).
    """
    if not controls.enabled:
        return False
    if not broadcast or int(world_size) <= 1:
        return controls.safe_poll(step)
    step = int(step)
    if controls._first_poll_done and step % controls.poll_every != 0 and not controls._force_sync_once:
        return False
    controls._force_sync_once = False
    import torch.distributed as dist

    from mesh.runtime.host_pre_collectives import cpu_controls_enabled, broadcast_fixed_packet
    merged_packet = cpu_controls_enabled(group)
    if merged_packet:
        device = "cpu"
    buffers = controls.buffers(device)
    header, payload, ack = buffers["header"], buffers["payload"], buffers["ack"]
    changed = False
    flag = FLAG_NONE
    nbytes = 0
    if int(rank) == 0:
        # The first sync of a process is a poll step on EVERY rank regardless
        # of ``step % poll_every`` -- so rank 0's reader must run BEFORE the
        # first-poll flag is raised (Review round-3 #7: raising it first made
        # ``poll()`` skip the read on a resume at a non-multiple step, and the
        # empty document then cleared a restored LR override on every rank).
        changed, flag, nbytes = controls.prepare_payload(step, payload)
        header[0] = int(controls.version)
        header[1] = int(flag)
        header[2] = int(nbytes)
        header[3] = int(controls._sequence)
        header[4] = int(controls._order_floor)
        header[5] = int(controls._wildcard_floor)
    controls._first_poll_done = True
    if merged_packet:
        broadcast_fixed_packet(buffers, group=group)
    else:
        dist.broadcast(header, src=0, group=group)
    version, flag, nbytes, seq_floor, order_floor, wild_floor = (int(v) for v in header.tolist())
    if int(rank) != 0:
        controls._read_unconfirmed = flag == FLAG_UNREAD
    if flag in (FLAG_NONE, FLAG_UNREAD):
        return changed
    if flag in (FLAG_PAYLOAD, FLAG_REPLACE):
        if not merged_packet:
            dist.broadcast(payload, src=0, group=group)
    status = 1
    installed = False
    if int(rank) != 0:
        try:
            if flag == FLAG_CLEAR:
                # An order-only acceptance has no document. The version still moves,
                # and a pulled follower must drop the order even when the document
                # was already absent.
                held_pulled = (
                    controls.document is not None
                    or controls.order is not None
                    or controls.wildcard_order is not None
                    or controls.raw != b""
                    or controls.version != version
                )
                if controls._pulled is not None:
                    if held_pulled:
                        controls.install_clear(version, step=step)
                        installed = True
                    else:
                        controls.adopt_version(version)
                    controls._raise_floors(seq_floor, order_floor, wild_floor)
                elif held_pulled:
                    controls.install_clear(version, step=step)
                    installed = True
                else:
                    controls.adopt_version(version)
            elif flag == FLAG_REPLACE:
                controls.install_clear(version, step=step)
                if controls._pulled is not None:
                    controls._raise_floors(seq_floor, order_floor, wild_floor)
                if nbytes:
                    raw = bytes(payload[:nbytes].cpu().numpy().tobytes())
                    controls.install_bytes(raw, version, step=step)
                installed = True
            else:
                raw = bytes(payload[:nbytes].cpu().numpy().tobytes())
                if raw == controls.raw and controls.document is not None:
                    controls.adopt_version(version)
                else:
                    controls.install_bytes(raw, version, step=step)
                    installed = True
        except (KeyboardInterrupt, SystemExit):
            raise
        except BaseException as exc:  # noqa: BLE001 - reach the all-reduce
            status = 0
            kept = "previous document kept"
            if flag == FLAG_REPLACE and not controls._pulled_view_held():
                kept = "withdrawn acceptance kept"
            controls._safe_log(
                f"runtime_controls_install_FAILED step={step} rank={int(rank)} version={version} "
                f"held_version={controls.version} err={type(exc).__name__}: {str(exc)[:160]} "
                f"({kept}; rank 0 will re-broadcast)"
            )
    ack.fill_(status)
    dist.all_reduce(ack, op=dist.ReduceOp.SUM, group=group)
    if int(rank) == 0:
        controls.note_ack(step, int(ack.item()), int(world_size))
        return changed
    return installed


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()
