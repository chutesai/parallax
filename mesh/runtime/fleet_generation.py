"""Fleet-generation epoch fencing for the evidence and state lanes.

The failure this closes (rollback-resume poisoning, measured +0.35 nats)
------------------------------------------------------------------------
A fleet trains past step N, dies, and the barrier resumes it from the step-N
checkpoint. The relay mailboxes still hold evidence and expert-state
artifacts captured on the ABANDONED timeline -- same run_id, produced from
model states the rolled-back fleet never had. Nothing in the artifact
identity distinguished the two timelines, so those artifacts passed the
(run_id, membership_epoch) manifest checks and installed onto the rolled-back
model, corrupting it.

The fix is identity, not plumbing: every fleet barrier already agrees on one
launch_id fleet-wide before any trainer starts (px/fleet_supervisor.py).
Deriving membership_epoch from that generation id makes cross-generation
artifacts fail the EXISTING validation everywhere it already runs -- the
evidence inbox, the owner fold path, the state-artifact prepare path, and
the pre-reduce cohort checks -- with no new wire fields.

Resolution precedence (resolve_membership_epoch):
  1. MESH_FEDERATED_RELORA_MEMBERSHIP_EPOCH, when set: the operator's
     explicit epoch always wins (existing behavior, used by tests and
     manual bring-up).
  2. When MESH_FEDERATED_RELORA_EPOCH_FENCE=1: the first 8 hex digits of
     the fleet generation id (MESH_FLEET_GENERATION, exported by the fleet
     supervisor from the barrier's launch_id; MESH_FLEET_LAUNCH_ID accepted
     as a fallback for older supervisors). Missing generation id is a hard
     error -- one node silently falling back to epoch 0 would split-brain
     the fence.
  3. Otherwise 0 (the historical default; fence off changes nothing).

Every component that embeds or validates membership_epoch must source it
from this module so the whole trainer agrees on one value per process.
"""

from __future__ import annotations

import os
import re

MEMBERSHIP_EPOCH_ENV = "MESH_FEDERATED_RELORA_MEMBERSHIP_EPOCH"
EPOCH_FENCE_ENV = "MESH_FEDERATED_RELORA_EPOCH_FENCE"
FLEET_GENERATION_ENV = "MESH_FLEET_GENERATION"
_LEGACY_GENERATION_ENV = "MESH_FLEET_LAUNCH_ID"
RESUME_RUN_ID_ENV = "MESH_FEDERATED_RELORA_RESUME_RUN_ID"
RESUME_STEP_ENV = "MESH_FEDERATED_RELORA_RESUME_STEP"


def resume_run_id() -> str:
    """Predecessor run id a cross-run checkpoint is allowed to carry.

    Stage transitions (scripts/stage_transition.py) resume run B from run
    A's checkpoint; the async-lane loaders reject a foreign run id unless
    the operator DECLARED the expectation via this env (finding #13). Empty
    means no cross-run resume is expected -- the strict historical check.
    """
    return os.environ.get(RESUME_RUN_ID_ENV, "").strip()


def resume_step() -> int | None:
    """The declared predecessor cut (completed step) a resume roll restores.

    The wrapper generator emits this next to RESUME_RUN_ID_ENV whenever its
    RESUME_STEP > 0 -- on owners AND join-form learners. The join-pack
    currentness gate (mesh/runtime/join_pack.py) admits the declared
    predecessor's pack ONLY at exactly this step (51f2 resume-roll
    incident, 2026-09-03). ``None`` means no cut is declared (unset, empty
    or 0). A set-but-unparseable or negative value is a configuration
    fault and raises ValueError instead of silently declaring nothing --
    which would only strand every joiner in the exit-96 retry ladder.
    """
    raw = os.environ.get(RESUME_STEP_ENV, "").strip()
    if not raw:
        return None
    try:
        value = int(raw)
    except ValueError as error:
        raise ValueError(
            f"{RESUME_STEP_ENV}={raw!r} is not an integer completed step"
        ) from error
    if value < 0:
        raise ValueError(f"{RESUME_STEP_ENV}={raw!r} must be >= 0")
    return value or None


def epoch_fence_enabled() -> bool:
    """Whether generation-derived membership epochs are switched on.

    Default OFF: existing single-generation launches and every current test
    keep their explicit-or-zero epochs untouched.
    """

    return os.environ.get(EPOCH_FENCE_ENV, "0").strip() == "1"


def fleet_generation_id() -> str:
    """The barrier-agreed generation id for this launch, or '' outside one.

    Both aliases set to DIFFERENT values is a configuration fault, not a
    tie to break silently: whichever this function preferred, some other
    component (or node) might read the other, and a split epoch is exactly
    what the fence exists to prevent.
    """

    primary = os.environ.get(FLEET_GENERATION_ENV, "").strip()
    legacy = os.environ.get(_LEGACY_GENERATION_ENV, "").strip()
    if primary and legacy and primary != legacy:
        raise RuntimeError(
            f"{FLEET_GENERATION_ENV}={primary!r} disagrees with "
            f"{_LEGACY_GENERATION_ENV}={legacy!r}; refusing to pick one"
        )
    return primary or legacy


def membership_epoch_from_generation(generation: str) -> int:
    """Fold a generation id (32-hex blake2s launch_id) into a 32-bit epoch.

    The manifest field is a non-negative integer everywhere it is validated,
    and the backbone wire header carries it as uint64, so the first 8 hex
    digits (32 bits) fit every lane. Collision odds between the dying and
    the resuming generation are 2**-32 per restart -- and a collision merely
    restores the pre-fence behavior for that one restart.

    The WHOLE id must be plain hexadecimal, not just the folded prefix:
    int(_, 16) alone would accept signs, underscores, and 0x prefixes, and
    a value that is "valid enough" on one node but hand-mangled on another
    is a split epoch. Fail closed on anything but a real launch_id shape.
    """

    generation = generation.strip()
    if not re.fullmatch(r"[0-9a-fA-F]{8,}", generation):
        raise ValueError(
            f"fleet generation id {generation!r} is not a plain hexadecimal "
            "string of at least 8 digits"
        )
    return int(generation[:8], 16)


def resolve_membership_epoch() -> int:
    """The one membership epoch this trainer process embeds AND validates."""

    explicit = os.environ.get(MEMBERSHIP_EPOCH_ENV, "").strip()
    if explicit:
        return int(explicit)
    if not epoch_fence_enabled():
        return 0
    generation = fleet_generation_id()
    if not generation:
        raise RuntimeError(
            f"{EPOCH_FENCE_ENV}=1 but neither {FLEET_GENERATION_ENV} nor "
            f"{_LEGACY_GENERATION_ENV} is set; refusing to guess an epoch. "
            "Launch under the fleet supervisor (which exports the barrier's "
            f"launch_id) or set {MEMBERSHIP_EPOCH_ENV} explicitly."
        )
    return membership_epoch_from_generation(generation)


ROUND_NS_V2_ENV = "MESH_PX_ROUND_NS_V2"


def round_ns_v2_enabled() -> bool:
    """Whether cross-box round namespaces drop g<start_step> (b018 v2).

    g<start_step> in round identity partitioned b017: entrants whose
    --start-step differed from the residents' landed in a disjoint
    namespace, so every tree/mean plane on every joiner starved silently
    (applied=0, "NOT crossing boxes") while csrda and the owner-fold lane
    looked healthy. STATELESS_FLEET.md section 4.3 and the round-3 review
    findings (Review-5, F7) pin the rule: NO g<start_step> anywhere in
    cross-box round identity -- the barrier-agreed launch generation alone
    scopes it. Relaunch tombstones stay fenced (the generation id is fresh
    every launch, the very property the g<step> component was added for),
    and entrants at ANY start step rendezvous because round ids are
    already step-derived where boundary alignment matters (tree_plane.py:
    step // every + 1).

    Default ON as of b018: the DERIVED namespace is start_step-free.
    This is a GENERATION-BOUNDARY protocol change -- it ships with a
    fresh fleet generation (every box relaunches on this code behind new
    wrappers), never mid-run: two derivations inside one generation
    re-create exactly the b017 partition this removes. The flag must be
    uniform FLEET-WIDE or not set at all -- a mixed fleet splits into a
    v2 and a legacy namespace, the same partition class. Setting
    MESH_PX_ROUND_NS_V2=0 is the legacy interop pin, ONLY for a box that
    must rejoin a pre-b018 generation whose residents still key
    g<start_step> namespaces (the b017-era wrappers additionally pin
    MESH_PX_ROUND_NS verbatim, which beats both derivations). Every
    namespace construction site must source the gate from here so one
    process never mixes v2 and legacy identity.
    """

    # FAIL-CLOSED PARSING (Review final review B17). Exactly three shapes
    # are legal:
    #   * unset or set-but-EMPTY -> the default (v2 ON). An env-file line
    #     clobbered to `MESH_PX_ROUND_NS_V2=` (the c16 fold-starvation
    #     clobber class -- c32borealis.env stomped quorum values exactly
    #     this way) must not silently flip one box to legacy identity and
    #     partition the fleet.
    #   * "1" -> v2 ON (explicit pin of the default).
    #   * "0" -> legacy interop (pre-b018 g<start_step> namespaces).
    # ANY other value is a configuration fault and refuses to boot: the
    # earlier lenient parse treated "true"/"yes"/typos as legacy, so one
    # mangled export silently re-created the exact b017 partition this
    # gate exists to remove. Namespace identity is never guessed.
    value = os.environ.get(ROUND_NS_V2_ENV, "").strip()
    if value in ("", "1"):
        return True
    if value == "0":
        return False
    raise SystemExit(
        f"{ROUND_NS_V2_ENV}={value!r} is not a valid round-namespace "
        'selector: use "1" (v2, the b018 default; unset/empty also mean '
        'this) or "0" (legacy pre-b018 interop). Any other value would '
        "silently partition the fleet's round namespace, so it refuses."
    )


LIVE_GENERATION_FILE_ENV = "MESH_LIVE_GENERATION_FILE"

_live_gen_cache: dict[str, object] = {"path": "", "mtime": -1.0, "value": ""}


def live_fleet_generation() -> str:
    """The generation a RELAY currently admits, resolved file-first.

    Why a file and not just the env var
    -----------------------------------
    The relay-side stale-generation NACK (fabric/adapter.py `_register`,
    backbone/server.py `_drop_foreign_generation_runs`) compares a trainer's
    run_id against the relay's notion of the live generation. Sourcing that
    from the process environment alone produced two production failures:

    1. ae45 (2026-08-22): the trainer generation was rolled to ae45 while all
       three relays still carried ae44 in the environment they were launched
       with hours earlier. Every rank on every node was NACKed
       `stale_generation` during Register and the whole fleet died at startup
       before step 0. Rolling the pin required bouncing the relays, which is
       exactly the operation that is unsafe while a fleet is up.
    2. The relay supervisor (bb_supervisor.sh) respawns a dead syncer WITHOUT
       the operator's shell environment, so an auto-restarted relay silently
       lost the pin entirely -- disabling the gate that exists to stop the
       ae36 zombie-JOIN flood. Hand-launched and respawned relays disagreed.

    A file fixes both: the launcher writes the generation to every relay
    before trainers start (no bounce, no restart window), and the value
    survives respawn because it does not live in a process environment.

    Resolution:
      1. MESH_LIVE_GENERATION_FILE, when set AND the file holds a non-empty
         value: the file wins. It is re-read when its mtime changes.
      2. Otherwise MESH_FLEET_GENERATION / MESH_FLEET_LAUNCH_ID (unchanged
         behavior for trainers and for any relay without the file).

    A configured-but-unreadable file falls back to the last value this
    process successfully read, and only then to the environment. Reverting
    to a stale env pin the moment a file read blips would NACK a healthy
    live fleet, which is a worse failure than briefly admitting an old one.
    """

    path = os.environ.get(LIVE_GENERATION_FILE_ENV, "").strip()
    if path:
        try:
            mtime = os.path.getmtime(path)
            if path != _live_gen_cache["path"] or mtime != _live_gen_cache["mtime"]:
                with open(path, encoding="utf-8") as handle:
                    value = handle.read().strip()
                _live_gen_cache["path"] = path
                _live_gen_cache["mtime"] = mtime
                _live_gen_cache["value"] = value
            cached = str(_live_gen_cache["value"] or "")
            if cached:
                return cached
        except OSError:
            cached = str(_live_gen_cache["value"] or "")
            if cached and _live_gen_cache["path"] == path:
                return cached
    return fleet_generation_id()


def run_id_matches_generation(run_id: str, generation: str) -> bool:
    """Canonical generation-identity test for a run id.

    Run ids are '<tag>-<generation>' (e.g. p8b-51e920260827b011) or the
    bare generation. The historical substring test (`live not in rid`)
    mis-classified prefix-related generations (b01 vs b010 vs b011) and
    let arbitrary containment stand in for identity — one of the b010
    relay-wedge ingredients. Exact suffix/equality only.
    """
    if not run_id or not generation:
        return False
    return run_id == generation or run_id.endswith("-" + generation)
