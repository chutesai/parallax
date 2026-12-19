"""A0 master-tracker executable (Review final review B4; STATELESS_FLEET §5/§7).

``python -m mesh.tracker.daemon --tap-dir D --state-dir S --genesis
pkg.module:callable [--run-id R] [--once|--dry-run]`` is the tracker
PROCESS: it

  1. pins the numeric ABI FIRST (`pin_numeric_abi`, before any applier
     construction or tensor work -- the appliers verify-don't-set);
  2. constructs appliers from the expected-genesis loader (the ``--genesis``
     dotted callable returns ``{"csrda": ..., "expert": ..., "tree": ...}``,
     each optional, plus an optional ``"run_id"`` -- code+data supplied by
     ops, never guessed here; ``mesh.tracker.genesis:production_genesis``
     is the production loader, built from the SAME env surface the trainer
     wrappers export);
  2b. RUN FENCE (A0 flip item 4a): the daemon is constructed with the ONE
     expected run id (``--run-id``, or the genesis loader's ``run_id``) and
     REFUSES -- counted + alarmed, zero state change -- every segment whose
     name carries a different run and every record whose header run
     differs, BEFORE routing. A tracker fed a foreign run's journal must
     scream, never merge two histories;
  3. ingests SEALED journal segments from the tap directory using the tap's
     OWN reader (`read_segment_verified`/`tap_segments`/`parse_segment_name`
     -- read-only import, one implementation of the record format).
     COMPLETE CONSUMPTION (Review r3 A0 flip 2): a sealed segment either
     ingests WHOLE or holds its cursor -- a corrupt/torn tail (bytes past
     the last complete record), a foreign-run record, a payload parse
     failure, or a routing exception all stop the pass at that record
     with an alarm naming its index; the cursor never advances over a
     partially-consumed segment, and re-ingestion of the already-applied
     prefix after the operator repairs the file is idempotent through
     the B7 settled-digest maps. Routing:
       csrda DATA      -> csrda_applier.submit (the CSRR bytes carry their
                          own fragment/boundary identity)
       csrda TERMINAL  -> csrda_applier.submit_terminal (fragment/boundary
                          parsed from the round key via the wire module's
                          `parse_round_key_fb`)
       mail state DATA -> expert_applier.apply (state_batch frames unpacked
                          with the existing batch reader)
       CATALOG         -> cross-checked against the tracker's own head
                          state (authority ORDERING lives in the tap's
                          catalog shadow -- Review B8 -- not here)
       MISS            -> counted + alarmed: a MISS is a permanent,
                          unreplayable hole in decided history
       ASSIGNMENT      -> deliberate labeled cut (C6): finalize roots at
                          the old assignment revision, advance the csrda
                          applier's RootIdentity assignment_revision,
                          continue (no state discard)
       TREE_RESULT     -> tree_applier.submit (Track B: the tap journals
                          every relay-committed tree-plane RESULT on lane
                          "tree" with its apply identity -- plane /
                          fragment / round / relay dtype -- and the
                          applier verifies the dtype against its pinned
                          wire codec, fail-closed). Anchor / halt /
                          equivocation discipline mirrors csrda: pre-
                          anchor records skip as already-applied history,
                          beyond-halt records HOLD the segment, decided
                          refusals consume. Lane-"tree" TERMINALs
                          (tombstone / poison) settle as the fleet's
                          legal ``terminal-skip``; "expired" is telemetry.
                          LEGACY PATH: segments written BEFORE the tree-
                          capable relay deploy carry the same bytes as
                          lane-"round" DATA / TERMINAL records; those are
                          routed by KEY (``parse_tree_round_key``) with
                          no dtype identity, counted
                          ``tree.legacy_round_lane``. A pass that has
                          consumed zero tree records stamps the explicit
                          ``tree_lane: "no-records"`` state
                          (``TREE_LANE_NO_RECORDS``) into the roots JSONL
                          and the stats line (item 4c) and alarms at
                          every root emission -- a consumer reads the
                          state, not just alarms. UNROUTED tree records
                          (no tree applier, or a plane outside the
                          constructed roster) are HELD in place, never
                          consumed (Review Track B r1): the segment reports
                          the "unrouted" outcome, mints no durable cursor,
                          and a durable walked-while-off marker keeps it
                          from re-reading until a tree applier exists --
                          which drops the marker at start and replays;
  4. keeps a durable ingest cursor per SOURCE-RELAY segment stream --
     (relay, run, lane), the identity the tap's B3b segment names carry --
     and only FULLY-ingested segments advance it, so a crash mid-segment
     replays the whole segment and the appliers' B7 settled-digest maps
     absorb the redelivery idempotently (the same maps that dedup
     overlapping forwarder segments);
  5. self-checkpoints periodically (applier state_dicts + ingest cursors,
     atomic tmp+rename, all-or-nothing: a pending-gap refusal from any
     applier skips the WHOLE checkpoint loudly rather than persisting
     cursors ahead of unsettled state) and loads that checkpoint on start;
  6. emits Level-2 roots periodically to a local JSONL
     (``<state-dir>/roots.jsonl``) -- A0 publication is log + telemetry;
     the out-of-band wire step is later;
  7. drains gracefully on SIGTERM/SIGINT: finish the current segment, final
     checkpoint, final root line. ``--once`` performs one full
     scan/checkpoint/emit cycle for tests and cron-style operation.

Equivocations (a DIFFERENT payload for decided history) are counted and
alarmed distinctly from refusals -- they mean a committed-stream fork, the
one thing a passive tracker must never paper over.

Checkpoint lineage (Review r3 #3). Every self-checkpoint's whole-file
sha256 is written into the roots JSONL line the daemon emits right after
saving it (``checkpoint_digest``), and ``load_on_start`` refuses a
checkpoint whose sha256 is neither of the daemon's OWN last TWO recorded
digests; a match on the PREVIOUS record is accepted only when the
checkpoint's saved ingest cursors, durable counters (alarms included)
and expert horizon are none of them behind the last record's (the crash
window leaves them equal; an older checkpoint restored over the current
one is behind on at least one and refuses). The roots append is fsynced so
the window between the save and its record is the ``os.replace`` alone.
THREAT MODEL: file-system trust. The state dir is the daemon's
private working set; the digest defends against operator error and
lineage mix-ups (a checkpoint copied in from another state dir, a
hand-edited or partially restored file, a torn write) -- it is a public
hash, not a secret, and does NOT defend against a deliberate forger with
write access to both files. Nothing here pretends otherwise.

GENERATION ROLL RESUME (``RollSpec``; env contract in mesh/tracker/
genesis.py, runbook ops/a0/TRACKER_ROLL_RUNBOOK.md). A fleet RESUME ROLL
stops generation G1 (run ``p8b-G1``) right after a wave save at step S
and resumes every trainer from that step-S fleet checkpoint under a new
generation G2 (run ``p8b-G2``), apply chains constructed at 0. The
tracker follows it DELIBERATELY, fail-closed, and only when the operator
declares it (``MESH_TRACKER_ROLL_FROM_RUN_ID`` + ``_FROM_GENERATION`` +
``_FROM_STATE_DIR`` + ``_CUT_STEP``, consumed by the production genesis
loader and returned as ``appliers["roll"]``). The appliers are then
CONSTRUCTED under the OLD identity (G1 labels, G1 run id / epoch on the
expert lane) with every lane's halt ceiling at the cut -- csrda
``last_elapsed_boundary(S)`` per fragment, expert ``halt_step == S``,
tree ``genesis_cursors(S)`` per lane -- derived by the trainer's own
round laws, and the daemon, started under the NEW run fence over a
PRISTINE state dir:

  1. refuses if its own state dir already holds a checkpoint, roots
     or hole ledger (a roll runs once, over a fresh dir; restart the
     rolled daemon WITHOUT the knob), or if any lane lacks a ceiling;
  2. loads the OLD run's checkpoint from the old state dir under the
     same lineage rules (sha256 against the OLD roots.jsonl's last two
     digests, crash-window tolerance, schema fence) and refuses unless
     its ``run_id`` is the declared old run; every lane the checkpoint
     carries must be constructed and vice versa (no fresh lanes across
     a roll);
  3. refuses if any lane is already PAST the cut (a csrda cursor above
     its cut boundary, an installed expert row that activated after
     the cut step, a tree cursor above its cut round): the daemon keeps
     only ONE checkpoint file (the last two digests are recorded, the
     file is the newest), so the operator must roll from an earlier
     copy -- there is nothing to rewind to here;
  4. replays the OLD run's sealed tap segments ONCE, from the old
     checkpoint's ingest cursors, fenced to the OLD run id (segments
     of the NEW run are deferred, never alarmed); records beyond the
     ceilings HOLD exactly like a Phase C compare cut (counted
     ``roll.<lane>_cut_dropped``: they are the fleet's post-save steps
     the resume discards -- never applied, never holes);
  5. refuses unless every csrda fragment and every tree lane then sits
     EXACTLY at its cut (a cursor behind it means segments are missing
     -- not enough evidence -- and a roll never guesses), and the
     expert bank is complete;
  6. emits one roots line AT the cut under the old labels
     (``roll.phase == "at-cut"``), then rolls every applier through its
     own ``load_state_dict(generation_roll=True, ...)`` (csrda apply
     chains reset to 0 at the cut, Merkle books rebuilt under G2, the
     expert lane adopting the new run id + membership epoch and
     dropping its run-scoped identity histories), lifts the ceilings,
     DROPS the old run's ingest cursors / walked-while-off markers /
     mail-relay census (the new run's segments are a NEW stream: relay
     state is purged at the roll and segment names carry the run id;
     the old cursors are kept only inside the roll record, as
     history), carries counters, alarms, holes and tree accounting
     forward exactly like a restart, and writes the first checkpoint
     of the new state dir, whose roots line -- and every line after
     it -- carries the auditable ``roll`` record (old run id, old
     generation, cut step, old checkpoint digest, per-lane cut
     ceilings, cursors before/after the replay, drops).
Without the knob nothing above runs and the restart path is unchanged.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import importlib
import json
import logging
import os
import signal
import sys
import threading
import time

import torch

from mesh.runtime.backbone.csrda_wire import parse_round_key_fb
from mesh.runtime.backbone.journal_tap import (
    RTYPE_ASSIGNMENT,
    RTYPE_CATALOG,
    RTYPE_DATA,
    RTYPE_MISS,
    RTYPE_TERMINAL,
    RTYPE_TREE_RESULT,
    _safe as _safe_name,  # the ONE segment-name component encoder
    parse_segment_name,
    parse_tree_round_key,  # the ONE tree-plane round-key classifier
    read_segment_verified,
    tap_segments,
)
from mesh.tracker.csrda_applier import (
    TERMINAL_KINDS,
    BeyondHaltError,
    EquivocationError,
    RefHashForkError,
    TrackerReplayError,
)
from mesh.tracker.expert_applier import (
    ExpertBeyondHaltError,
    ExpertChainError,
    ExpertEquivocationError,
    ExpertRepairRequiredError,
    ExpertVersionGapError,
)
from mesh.tracker.roots import pin_numeric_abi
from mesh.tracker.tree_applier import (
    TreeBeyondHaltError,
    TreeEquivocationError,
    TreeReplayError,
)

logger = logging.getLogger(__name__)

CHECKPOINT_SCHEMA = 2  # 2: run_id joined the checkpoint identity (item 4a)
CHECKPOINT_NAME = "tracker_checkpoint.pt"
ROOTS_NAME = "roots.jsonl"
# Review r3 A0 flip 5: the durable hole ledger. Permanent unreplayable
# holes -- MISS records AND expired-before-DATA terminals -- are keyed
# (lane, key, reason), deduped, appended to this JSONL in the state dir
# the moment they are seen (fsync'd; independent of the torch
# checkpoint, which pending-gap refusals can block), reloaded at every
# start, and surfaced in the roots JSONL as ``holes_total``. A one-shot
# RAM alarm is not an account of decided-history loss; this is.
HOLES_NAME = "holes.jsonl"

# Item 4c: the tree lane's EXPLICIT state constant. Until a tree RESULT
# record has actually been CONSUMED, every roots JSONL line and stats
# line carries ``tree_lane: "no-records"`` -- a consumer that reads the
# roots must see the absence as DATA, not infer it from per-emission
# alarms. The two honest causes are (a) the ingest holds only traffic
# captured before the tree-capable relay deploy (Track B) with no tree
# keys on lane "round" either, or (b) the tap's "tree" counters are
# silent on the relays -- the alarm text names both. Once a record
# ingests the field flips to "journaled". ``TREE_LANE_UNAVAILABLE`` is
# the pre-Track-B name of the same state, kept as an alias.
TREE_LANE_NO_RECORDS = "no-records"
TREE_LANE_UNAVAILABLE = TREE_LANE_NO_RECORDS
TREE_LANE_JOURNALED = "journaled"
# Track C hand-off: the tree lane's model-key layout sidecar (the
# pack_export.parse_tree_layout document), written beside every
# checkpoint when the tree applier carries a layout.
TREE_LAYOUT_NAME = "tree_layout.json"
# Segment streams that can carry tree-plane records: the dedicated lane
# (post-deploy relays) and the legacy "round" lane (pre-deploy relays
# journal tree keys as plain round DATA/TERMINAL).
_TREE_BEARING_LANES = ("tree", "round")

# EXPERT_VERSION_LOG.md A3: owners publish keyframes as their own mail kind
# ("state_keyframe": single frames the relay evicts LAST) -- the frame is a
# plain ExpertStateArtifact keyframe, applied exactly like a "state" row.
_STATE_MAIL_KINDS = ("state", "state_batch", "state_keyframe")

# Generation roll replay (module docstring, step 4): counters whose delta
# over the ONE replay pass must be zero -- any of these means the old
# run's tail is not clean evidence and the roll refuses. Beyond-cut holds
# (``*.halt_held``), new-run deferral and foreign-run SEGMENTS (never
# touched, e.g. an older run's backlog) are the only tolerated non-
# consumption outcomes.
_ROLL_REPLAY_FAULTS = (
    "segments.scan_errors", "segments.unparseable", "segments.read_errors",
    "segments.corrupt_tail", "segments.seq_gaps", "segments.unrouted_held",
    "records.foreign_run", "records.route_errors", "records.unconsumed",
    "records.unrouted_held", "records.unknown_rtype",
    "mail.batch_unpack_failures", "catalog.unparseable",
    "catalog.entry_unparseable", "catalog.checksum_mismatches",
    "csrda.terminal_unparseable", "csrda.refused", "csrda.equivocations",
    "csrda.ref_hash_forks", "csrda.ref_hash_reset_suspected",
    "csrda.expired_before_data", "csrda.miss",
    "expert.refused", "expert.equivocations", "expert.version_gaps",
    "expert.repair_required", "mail.miss",
    "tree.unparseable", "tree.terminal_unparseable", "tree.refused",
    "tree.equivocations", "tree.expired_before_data", "tree.miss",
    "round.miss", "assignment.unparseable", "assignment.regressed",
    "assignment.lane_skew", "roll.assignment_in_replay",
    "holes.recorded", "holes.ledger_write_errors",
)


def _file_sha256(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 22), b""):
            digest.update(block)
    return digest.hexdigest()


class DaemonStateError(RuntimeError):
    """The daemon's own checkpoint could not be restored against genesis."""


@dataclasses.dataclass(frozen=True)
class RollSpec:
    """The operator's declaration of a generation roll resume (module
    docstring). Every field is REQUIRED and cross-checked against the
    constructed appliers and the old checkpoint before anything loads;
    ``from_mapping`` refuses partial or malformed declarations."""

    from_run_id: str
    from_generation: str
    from_state_dir: str
    cut_step: int
    to_generation: str
    # Expert-lane membership epochs (the epoch fence folds the generation
    # into the epoch, so a generation roll is an epoch roll too); 0/0 when
    # the fence is off and no explicit epoch is pinned.
    from_membership_epoch: int
    to_membership_epoch: int

    def __post_init__(self) -> None:
        for name in ("from_run_id", "from_generation", "from_state_dir", "to_generation"):
            if not str(getattr(self, name) or "").strip():
                raise DaemonStateError(f"roll spec field {name} must be non-empty")
        if int(self.cut_step) < 1:
            raise DaemonStateError(
                f"roll spec cut_step must be a positive completed step, got "
                f"{self.cut_step!r}"
            )
        if str(self.from_generation) == str(self.to_generation):
            raise DaemonStateError(
                f"roll spec from_generation == to_generation "
                f"({self.to_generation!r}); a generation roll needs a NEW "
                "generation"
            )
        if int(self.from_membership_epoch) < 0 or int(self.to_membership_epoch) < 0:
            raise DaemonStateError("roll spec membership epochs must be non-negative")

    @classmethod
    def from_mapping(cls, raw) -> "RollSpec":
        if not isinstance(raw, dict):
            raise DaemonStateError(
                f"roll spec must be a mapping, got {type(raw).__name__}"
            )
        wanted = {f.name for f in dataclasses.fields(cls)}
        unknown = set(raw) - wanted
        missing = wanted - set(raw)
        if unknown or missing:
            raise DaemonStateError(
                f"roll spec keys: missing {sorted(missing)}, unknown "
                f"{sorted(unknown)}"
            )
        try:
            return cls(
                from_run_id=str(raw["from_run_id"]),
                from_generation=str(raw["from_generation"]),
                from_state_dir=str(raw["from_state_dir"]),
                cut_step=int(raw["cut_step"]),
                to_generation=str(raw["to_generation"]),
                from_membership_epoch=int(raw["from_membership_epoch"]),
                to_membership_epoch=int(raw["to_membership_epoch"]),
            )
        except (TypeError, ValueError) as exc:
            raise DaemonStateError(f"roll spec is malformed: {exc}") from exc

    def as_dict(self) -> dict:
        return dataclasses.asdict(self)


def load_genesis(spec: str) -> dict:
    """Resolve ``module.path:callable`` and build the applier set.

    The callable is the EXPECTED-GENESIS loader: it returns a dict with any
    of the keys {"csrda", "expert", "tree"} mapped to constructed appliers.
    It runs strictly AFTER `pin_numeric_abi` (appliers refuse an unpinned
    process), so a genesis loader can never construct under a forked ABI.
    """
    module_name, sep, attr = str(spec).partition(":")
    if not sep or not module_name or not attr:
        raise ValueError(
            f"--genesis must be 'module.path:callable', got {spec!r}"
        )
    module = importlib.import_module(module_name)
    builder = getattr(module, attr)
    appliers = builder()
    if not isinstance(appliers, dict):
        raise ValueError("genesis callable must return a dict of appliers")
    # "run_id" (item 4a): the loader may carry the expected run identity
    # alongside the appliers so ops wire ONE source of truth. "roll": the
    # generation-roll declaration (module docstring), built by the loader
    # from the SAME env surface so the appliers it constructed and the
    # roll the daemon performs can never disagree.
    # "genesis_lineage": the identity of the ancestor generation whose
    # files seeded construction (a rolled daemon's restarts) -- the daemon
    # refuses a fresh start under it.
    unknown = set(appliers) - {
        "csrda", "expert", "tree", "run_id", "roll", "genesis_lineage",
    }
    if unknown:
        raise ValueError(f"genesis returned unknown applier lanes {sorted(unknown)}")
    if not any(appliers.get(k) is not None for k in ("csrda", "expert", "tree")):
        raise ValueError("genesis constructed no appliers at all")
    if appliers.get("roll") is not None and not isinstance(appliers["roll"], (dict, RollSpec)):
        raise ValueError("genesis 'roll' must be a mapping or RollSpec")
    if appliers.get("genesis_lineage") is not None and not isinstance(
        appliers["genesis_lineage"], dict
    ):
        raise ValueError("genesis 'genesis_lineage' must be a mapping")
    return appliers


class TrackerDaemon:
    """Segment ingester + applier driver + self-checkpointer + root emitter."""

    def __init__(
        self,
        *,
        tap_dir: str,
        state_dir: str,
        run_id: str,
        csrda=None,
        expert=None,
        tree=None,
        poll_s: float = 2.0,
        checkpoint_every_s: float = 300.0,
        roots_every_s: float = 60.0,
        roll: "RollSpec | dict | None" = None,
        genesis_lineage: dict | None = None,
    ) -> None:
        self.tap_dir = os.path.abspath(str(tap_dir))
        self.state_dir = os.path.abspath(str(state_dir))
        # Generation roll resume (module docstring): the operator's
        # declaration, consumed ONCE by load_on_start over a pristine
        # state dir. None = the ordinary restart path, byte for byte.
        self.roll: RollSpec | None = (
            None if roll is None
            else roll if isinstance(roll, RollSpec)
            else RollSpec.from_mapping(roll)
        )
        # Genesis lineage: {"generation", "run_id"} of the ancestor whose
        # genesis files seeded construction (genesis.py env contract). A
        # daemon built from an ancestor's genesis under a later label has
        # NO legitimate fresh start: load_on_start refuses one.
        self.genesis_lineage: dict | None = None
        if genesis_lineage is not None:
            lineage = dict(genesis_lineage)
            if not str(lineage.get("generation") or "") or not str(lineage.get("run_id") or ""):
                raise DaemonStateError(
                    "genesis_lineage needs non-empty 'generation' and 'run_id'"
                )
            self.genesis_lineage = {
                "generation": str(lineage["generation"]),
                "run_id": str(lineage["run_id"]),
            }
        # The auditable record of the roll this state dir was born from
        # (persisted in the checkpoint, stamped on every roots line).
        self.roll_record: dict | None = None
        # Item 4a RUN FENCE: the ONE run this daemon may ingest. Required
        # -- a run-less daemon fed two runs' segments would happily merge
        # forked histories. Segment names (their generation component)
        # and record headers (their "run" field) are both fenced against
        # it before any routing.
        self.run_id = str(run_id)
        if not self.run_id:
            raise ValueError(
                "TrackerDaemon requires the expected run_id (item 4a run "
                "fence); pass --run-id or have the genesis loader return it"
            )
        os.makedirs(self.state_dir, exist_ok=True)
        self.csrda = csrda
        self.expert = expert
        self.tree = tree
        self.poll_s = float(poll_s)
        self.checkpoint_every_s = float(checkpoint_every_s)
        self.roots_every_s = float(roots_every_s)

        # (relay, run, lane) -> highest FULLY-ingested segment seq: the
        # per-source-relay ingest cursor over the tap's B3b segment names.
        self.cursors: dict[tuple[str, str, str], int] = {}
        self.counters: dict[str, int] = {}
        # Permanent unreplayable holes, keyed (lane, key, reason) and
        # DEDUPED (held cursors re-scan segments; a hole must count
        # once). Durable via the append-only ledger (flip 5): loaded
        # here so holes survive restarts even when the torch checkpoint
        # was pending-gap-blocked and never written.
        self.holes: set[tuple[str, str, str]] = set()
        self.tree_records = 0
        # Tree planes seen in the journal that the constructed tree
        # applier does not cover (deliberate lane subset, or a plane the
        # genesis file omitted): consumed, counted, surfaced as DATA.
        self._tree_unrouted_planes: set[str] = set()
        self.alarms = 0
        # Phase C compare cut: set by the csrda/tree routes when a record
        # was held (not consumed) because it sits beyond the halt
        # ceiling; _ingest_segment reads-and-clears it to hold QUIETLY.
        self._halt_hold = False
        # Track B (Review r1 finding): a tree record with NO applier for it
        # (csrda-only daemon, or a plane outside MESH_TRACKER_TREE_PLANES)
        # is HELD, never consumed -- consuming it would advance the
        # durable (relay, run, lane) cursor and a tree lane enabled LATER
        # on this state dir would silently skip its post-anchor journal.
        # The route sets this flag; _ingest_segment reads-and-clears it,
        # skips the record in place and reports the "unrouted" outcome,
        # under which the segment never mints a durable cursor while the
        # per-source walk continues (the halt shape, stage 6).
        self._unrouted_hold = False
        # Per-source "walked while its lane was OFF" marker: the highest
        # seq walked with unrouted tree records. Durable (checkpointed) so
        # a csrda-only daemon does not re-read every held tree/round
        # segment on every pass or restart -- and DROPPED at start for the
        # tree-bearing streams whenever a tree applier IS constructed, so
        # enabling the lane (or widening its plane roster) on the same
        # state dir replays those segments from the durable cursor.
        self.unrouted_walked: dict[tuple[str, str, str], int] = {}
        self._load_hole_ledger()  # needs counters/alarms initialized
        # True only while the generation roll replays the OLD run: the
        # routes then HOLD every record that has no cut coordinate
        # (assignment cuts) instead of consuming it.
        self._roll_replay = False
        self._stop = threading.Event()
        self._last_checkpoint = 0.0
        self._last_roots = 0.0
        # sha256 of the checkpoint file this process last wrote or loaded
        # ("" before either); stamped into every roots line.
        self._checkpoint_digest = ""
        # Relays that have contributed at least one mail-lane segment to
        # this run (consumed or not): `expert.ingest_seq` is the min over
        # THESE, so a relay whose segments are seen but not yet consumed
        # reads -1, never "caught up" by omission (Review r7 #6). Durable.
        self._mail_relays_seen: set[str] = set()

    def _tree_roster_id(self) -> str:
        """Identity of the constructed tree plane roster ("" = lane off):
        the roster the walked-while-off markers are minted under (Review
        Track B r2 P2). Markers are dropped at start ONLY when this
        differs from the persisted one -- a same-roster restart keeps
        them, so covered history is never replayed into the settled
        window's refusal."""
        if self.tree is None:
            return ""
        digest = getattr(self.tree, "roster_digest", b"")
        return digest.hex() if isinstance(digest, (bytes, bytearray)) else str(digest)

    # ------------------------------------------------------------ plumbing --
    @property
    def checkpoint_path(self) -> str:
        return os.path.join(self.state_dir, CHECKPOINT_NAME)

    @property
    def roots_path(self) -> str:
        return os.path.join(self.state_dir, ROOTS_NAME)

    @property
    def holes_path(self) -> str:
        return os.path.join(self.state_dir, HOLES_NAME)

    def _load_hole_ledger(self, path: str | None = None) -> None:
        """Reload the durable hole ledger (flip 5). Unparseable lines
        (a torn final append) are skipped with a counter, never fatal.
        ``path`` (default: this state dir's ledger) lets the generation
        roll merge the OLD state dir's ledger, which may be ahead of the
        old checkpoint."""
        try:
            with open(path or self.holes_path, encoding="utf-8") as handle:
                lines = handle.readlines()
        except FileNotFoundError:
            return
        except OSError as exc:
            self._bump("holes.ledger_read_errors")
            self._alarm(f"hole ledger read failed: {exc!r}")
            return
        for line in lines:
            line = line.strip()
            if not line:
                continue
            try:
                entry = json.loads(line)
                self.holes.add((
                    str(entry["lane"]), str(entry["key"]),
                    str(entry["reason"]),
                ))
            except (KeyError, TypeError, ValueError):
                self._bump("holes.ledger_torn_lines")

    def _record_hole(self, lane: str, key: str, reason: str) -> bool:
        """Record one permanent hole: dedup in RAM, append+fsync to the
        ledger file (flip 5). Returns True iff the hole is NEW. A ledger
        write failure alarms but keeps the RAM entry -- the checkpoint's
        copy is the (weaker) fallback durability."""
        hole = (str(lane), str(key), str(reason))
        if hole in self.holes:
            self._bump("holes.duplicate_sightings")
            return False
        # DURABLE-BEFORE-DEDUP (Review r4 A0 blocker): adding to the RAM
        # set before a successful append permanently suppressed retries
        # -- the first failed write consumed the hole forever. Append +
        # fsync FIRST; only a durable ledger entry earns the dedup slot.
        # On failure the caller-side record is NOT consumed (return
        # False after alarming) so the next sighting retries the write.
        line = json.dumps(
            {"lane": hole[0], "key": hole[1], "reason": hole[2],
             "ts": round(time.time(), 3)},
            sort_keys=True,
        ) + "\n"
        first_file = not os.path.exists(self.holes_path)
        try:
            with open(self.holes_path, "a", encoding="utf-8") as handle:
                pos = handle.tell()
                try:
                    handle.write(line)
                    handle.flush()
                    os.fsync(handle.fileno())
                except OSError:
                    # Review r5: a torn partial line + a later successful
                    # append concatenate into one malformed line that
                    # reload SKIPS — losing BOTH holes. Truncate back to
                    # the pre-write length durably before retrying later.
                    try:
                        handle.truncate(pos)
                        handle.flush()
                        os.fsync(handle.fileno())
                    except OSError:
                        pass  # reload's torn-tail skip is the fallback
                    raise
            if first_file:
                # Parent-directory fsync so the file itself survives a
                # crash right after creation (same contract as the tap).
                dfd = os.open(os.path.dirname(self.holes_path) or ".",
                              os.O_RDONLY)
                try:
                    os.fsync(dfd)
                finally:
                    os.close(dfd)
        except OSError as exc:
            self._bump("holes.ledger_write_errors")
            self._alarm(f"hole ledger append failed (will retry): {exc!r}")
            return False
        self.holes.add(hole)
        self._bump("holes.recorded")
        return True

    def _bump(self, name: str, value: int = 1) -> None:
        self.counters[name] = self.counters.get(name, 0) + int(value)

    def _alarm(self, message: str) -> None:
        self.alarms += 1
        self._bump("alarms")
        logger.warning("TRACKER-ALARM: %s", message)

    # ------------------------------------------------------------- restart --
    def load_on_start(self) -> bool:
        """Restore the self-checkpoint if one exists. Refuses LOUDLY when
        the saved state does not match the constructed genesis -- a silent
        fresh start over a mismatched checkpoint would fork history.

        With a ``RollSpec`` declared (module docstring) this is instead
        the ONE-TIME generation roll resume over a pristine state dir;
        it returns True once the old run has been replayed to the cut,
        every lane rolled and the first checkpoint written."""
        if self.roll is not None:
            self._perform_roll(self.roll)
            return True
        path = self.checkpoint_path
        if not os.path.exists(path):
            if self.genesis_lineage is not None:
                # Whatever the labels say (Review roll r1 #9: an ancestor
                # label could be forced through MESH_TRACKER_GENERATION),
                # a daemon built from an ANCESTOR's genesis has no fresh
                # start: its step-0 state is never a later generation's.
                raise DaemonStateError(
                    "lanes were constructed from the genesis of ancestor "
                    f"generation {self.genesis_lineage['generation']!r} "
                    f"(run {self.genesis_lineage['run_id']!r}), but "
                    f"{self.state_dir} holds no {CHECKPOINT_NAME}: an "
                    "ancestor's step-0 state is never a fresh start for a "
                    "later generation -- perform the roll "
                    "(MESH_TRACKER_ROLL_*) or restore this daemon's checkpoint"
                )
            return False
        state, actual = self._verify_checkpoint_lineage(path, self.roots_path)
        # A rolled checkpoint names the run it rolled TO and, through its
        # nested records, the ancestor it descends from; both must be this
        # daemon's (Review roll r1 #11).
        self._verify_roll_chain(
            state.get("roll"), to_run_id=str(state.get("run_id", "")),
            to_generation=None, lineage=self.genesis_lineage,
            what="own checkpoint",
        )
        self._checkpoint_digest = actual
        # Item 4a: the checkpoint's run identity must match the fence --
        # resuming another run's cursors would silently splice histories.
        saved_run = str(state.get("run_id", ""))
        if saved_run != self.run_id:
            raise DaemonStateError(
                f"daemon checkpoint belongs to run {saved_run!r}, this "
                f"daemon is fenced to {self.run_id!r}"
            )
        appliers = dict(state.get("appliers") or {})
        fresh_lanes: list[str] = []
        for name, applier in (
            ("csrda", self.csrda), ("expert", self.expert), ("tree", self.tree)
        ):
            saved = appliers.get(name)
            if saved is None:
                if applier is not None:
                    # Configured now, absent then: fresh lane, not an error.
                    # Counted AFTER the counters restore below (a bump here
                    # was overwritten by the checkpoint's counters).
                    fresh_lanes.append(name)
                continue
            if applier is None:
                raise DaemonStateError(
                    f"checkpoint carries {name} applier state but no {name} "
                    "applier was constructed; refusing a silent lane drop"
                )
            applier.load_state_dict(saved)
        self._restore_daemon_state(state)
        for name in fresh_lanes:
            self._bump(f"{name}.fresh_lane_on_resume")
        self._drop_unrouted_markers_on_roster_change(str(state.get("unrouted_roster", "")))
        self._bump("restarts")
        return True

    def _verify_checkpoint_lineage(self, path: str, roots_path: str) -> tuple[dict, str]:
        """Load ``path`` only if the roots JSONL at ``roots_path`` names it
        (module docstring: one of the last two recorded digests, the
        previous one tolerated for the crash window alone) and its schema
        is this daemon's. Returns ``(state, sha256)``. Shared by the
        ordinary restart (own state dir) and the generation roll (the OLD
        run's state dir) -- one lineage law."""
        # Lineage (module docstring): the file must be the one this
        # daemon's own last roots record names.
        actual = _file_sha256(path)
        recorded = self._recorded_checkpoint_digests(roots_path)
        if not recorded:
            raise DaemonStateError(
                f"checkpoint {path} has no checkpoint_digest in {roots_path}; "
                "a checkpoint this daemon never recorded (foreign state dir, "
                "or a crash between the save and its roots line) never loads"
            )
        if actual not in recorded:
            raise DaemonStateError(
                f"checkpoint {path} sha256 {actual[:16]} is neither of the "
                f"daemon's last two recorded checkpoint_digests "
                f"{[d[:16] for d in recorded]}; the file is not one this daemon "
                "wrote (edited, torn, or copied in)"
            )
        state = torch.load(path, weights_only=True)
        if int(state.get("schema", -1)) != CHECKPOINT_SCHEMA:
            raise DaemonStateError(
                f"unsupported daemon checkpoint schema {state.get('schema')}"
            )
        if actual != recorded[0]:
            # Matched only the PREVIOUS record: the file is older than the
            # daemon's newest record. Tolerated for the crash window only
            # -- its saved cursors must not be BEHIND the last roots line's
            # (an older checkpoint restored over the current one is;
            # Review r7 MEDIUM).
            last_line = self._last_roots_line(roots_path) or {}
            line_cursors = {
                str(k): int(v)
                for k, v in dict(last_line.get("segment_cursors") or {}).items()
            }
            saved_cursors = {
                f"{relay}|{run}|{lane}": int(seq)
                for relay, run, lane, seq in list(state.get("cursors") or [])
            }
            behind = {
                stream: (saved_cursors.get(stream, -1), seq)
                for stream, seq in line_cursors.items()
                if saved_cursors.get(stream, -1) < seq
            }
            # Cursors alone are not enough (Review r7 #8): a segment with an
            # alarm AND a halt-held frame stays unconsumed, so a red
            # checkpoint and the clean one before it share cursors. The
            # durable counters (alarms included) and the expert lane's
            # horizon must not be behind the last record either.
            line_counters = {
                str(k): int(v)
                for k, v in dict(last_line.get("counters") or {}).items()
            }
            saved_counters = {
                str(k): int(v) for k, v in dict(state.get("counters") or {}).items()
            }
            # `checkpoint.*` / `roots.*` are the save/emit bookkeeping bumped
            # AFTER the state dict is built and before its roots line is
            # written, so a line is structurally one ahead of the file it
            # names on those; every other counter must not be behind.
            behind_counters = {
                name: (saved_counters.get(name, 0), value)
                for name, value in line_counters.items()
                if saved_counters.get(name, 0) < value
                and not name.startswith(("checkpoint.", "roots."))
            }
            line_alarms = max(
                int(last_line.get("alarms", 0) or 0), line_counters.get("alarms", 0)
            )
            if saved_counters.get("alarms", 0) < line_alarms:
                behind_counters["alarms"] = (saved_counters.get("alarms", 0), line_alarms)
            saved_expert = dict(dict(state.get("appliers") or {}).get("expert") or {})
            line_horizon = int(dict(last_line.get("expert") or {}).get("horizon", 0) or 0)
            saved_horizon = int(saved_expert.get("horizon", 0) or 0)
            if saved_expert and saved_horizon < line_horizon:
                behind_counters["expert.horizon"] = (saved_horizon, line_horizon)
            if behind or behind_counters:
                raise DaemonStateError(
                    f"checkpoint {path} matches only the daemon's previous "
                    f"recorded digest and is BEHIND the last roots record: "
                    f"cursors {dict(list(behind.items())[:3])}, counters/alarms/"
                    f"horizon {dict(list(behind_counters.items())[:3])} -- an "
                    "older checkpoint restored over the current one never "
                    "loads; only the crash window (equal cursors, counters, "
                    "alarms and horizon) is tolerated"
                )
        return state, actual

    def _restore_daemon_state(self, state: dict) -> None:
        """Adopt the daemon-level state of a verified checkpoint: ingest
        cursors, durable counters + alarm total, mail-relay census,
        walked-while-off markers, holes, tree accounting, roll record.
        The applier state dicts are the caller's business."""
        self.cursors = {
            (str(relay), str(run), str(lane)): int(seq)
            for relay, run, lane, seq in list(state.get("cursors") or [])
        }
        self.counters = {
            str(k): int(v) for k, v in dict(state.get("counters") or {}).items()
        }
        # The alarm TOTAL is durable (counters["alarms"]); the roots line's
        # `alarms` must be that cumulative value after a restart, never a
        # per-process count that hides historical alarms (Review r5 M1).
        self.alarms = max(int(self.alarms), int(self.counters.get("alarms", 0)))
        self._mail_relays_seen |= {
            str(r) for r in list(state.get("mail_relays_seen") or [])
        }
        # Track B: restore the walked-while-lane-off markers (the roster
        # change drop is the caller's, after any fresh-lane accounting).
        self.unrouted_walked = {
            (str(relay), str(run), str(lane)): int(seq)
            for relay, run, lane, seq in list(state.get("unrouted_walked") or [])
        }
        # Flip 5: the checkpoint's hole list MERGES into the ledger-
        # loaded set (union, deduped) -- either side may lag the other
        # (ledger appends survive pending-gap-blocked checkpoints;
        # a pre-ledger checkpoint predates the file).
        self.holes.update(
            (str(lane), str(key), str(reason))
            for lane, key, reason in list(state.get("holes") or [])
        )
        self.tree_records = int(state.get("tree_records", 0))
        self._tree_unrouted_planes.update(
            str(p) for p in list(state.get("tree_unrouted_planes") or [])
        )
        saved_roll = state.get("roll")
        self.roll_record = dict(saved_roll) if isinstance(saved_roll, dict) else None

    def _drop_unrouted_markers_on_roster_change(self, saved_roster: str) -> None:
        """Track B: DROP the tree-bearing walked-while-off markers when a
        tree applier exists now under a DIFFERENT roster -- those
        segments hold tree records this daemon can consume, and the
        durable cursor still sits BEFORE them, so they replay (the
        already-applied prefix dedups through the B7 settled windows)."""
        if saved_roster != self._tree_roster_id():
            # The tree roster CHANGED (lane enabled, or a different plane
            # set): the markers were minted under a roster that could not
            # route these segments' tree records -- drop them so the held
            # segments replay from the durable cursor. A SAME-roster
            # restart keeps them (Review Track B r2 P2).
            dropped = [
                source for source in self.unrouted_walked
                if source[2] in _TREE_BEARING_LANES
            ]
            for source in dropped:
                del self.unrouted_walked[source]
            if dropped:
                self._bump("tree.unrouted_markers_dropped", len(dropped))
                logger.info(
                    "tracker-daemon tree roster changed (%r -> %r): dropping "
                    "%d walked-while-off marker(s) %s; held tree segments "
                    "replay from the durable cursor",
                    saved_roster[:16], self._tree_roster_id()[:16],
                    len(dropped), sorted("|".join(s) for s in dropped),
                )

    # ---------------------------------------------------------- roll resume --
    @staticmethod
    def _refuse_roll(message: str) -> None:
        raise DaemonStateError(f"generation roll refused: {message}")

    @staticmethod
    def _verify_roll_chain(
        record, *, to_run_id: str, to_generation: str | None,
        lineage: dict | None, what: str,
    ) -> None:
        """A checkpoint's ``roll`` record (None for a genesis start) must
        be a well-formed chain whose latest destination is the checkpoint's
        own identity and whose ultimate ancestor is the declared genesis
        lineage (when one is declared); a genesis start under a declared
        lineage must BE that lineage. Refuses otherwise."""
        if record is None:
            return
        if not isinstance(record, dict):
            raise DaemonStateError(f"{what}: roll record is not a mapping")
        wanted = ("from_run_id", "from_generation", "to_run_id", "to_generation",
                  "cut_step", "from_checkpoint_digest")
        missing = [k for k in wanted if not str(record.get(k, "") or "")]
        if missing or str(record.get("phase")) != "rolled":
            raise DaemonStateError(
                f"{what}: roll record is malformed (missing {missing}, phase "
                f"{record.get('phase')!r})"
            )
        if str(record["to_run_id"]) != str(to_run_id) or (
            to_generation is not None
            and str(record["to_generation"]) != str(to_generation)
        ):
            raise DaemonStateError(
                f"{what}: roll record rolled TO {record['to_run_id']!r}/"
                f"{record['to_generation']!r} but the checkpoint is run "
                f"{to_run_id!r}" + (f"/{to_generation!r}" if to_generation else "")
            )
        # Walk the chain: every nested record must roll TO its child's
        # FROM identity; the innermost FROM is the ancestry root.
        depth, node = 0, record
        while True:
            previous = node.get("previous_roll")
            if previous is None:
                break
            depth += 1
            if depth > 64 or not isinstance(previous, dict):
                raise DaemonStateError(f"{what}: roll chain is malformed")
            if (
                str(previous.get("to_run_id")) != str(node["from_run_id"])
                or str(previous.get("to_generation")) != str(node["from_generation"])
                or str(previous.get("phase")) != "rolled"
            ):
                raise DaemonStateError(
                    f"{what}: roll chain breaks at depth {depth}: "
                    f"{previous.get('to_run_id')!r} -> expected "
                    f"{node['from_run_id']!r}"
                )
            node = previous
        if lineage is not None and (
            str(node["from_run_id"]) != str(lineage["run_id"])
            or str(node["from_generation"]) != str(lineage["generation"])
        ):
            raise DaemonStateError(
                f"{what}: roll chain descends from {node['from_run_id']!r}/"
                f"{node['from_generation']!r} but the declared genesis "
                f"lineage is {lineage['run_id']!r}/{lineage['generation']!r}"
            )

    def _lanes(self) -> list[tuple[str, object]]:
        return [
            (name, applier)
            for name, applier in (
                ("csrda", self.csrda), ("expert", self.expert), ("tree", self.tree)
            )
            if applier is not None
        ]

    def _perform_roll(self, spec: RollSpec) -> None:
        """The ONE-TIME generation roll resume (module docstring): old
        checkpoint -> replay the old run to the cut -> roll every lane ->
        lift the ceilings -> first checkpoint of the new state dir. Every
        ambiguity refuses BEFORE anything durable lands in the new state
        dir (the replay may append the hole ledger for old-run MISS
        records it meets; a refused roll leaves in-RAM applier state
        partially replayed, so the process exits and the operator retries
        over a fresh state dir)."""
        refuse = self._refuse_roll
        # 1. A pristine own state dir, a distinct old one, a new run fence.
        old_dir = os.path.abspath(str(spec.from_state_dir))
        if old_dir == self.state_dir:
            refuse(
                f"roll source state dir {old_dir} is this daemon's own state "
                "dir; a roll always lands in a NEW state dir"
            )
        if not os.path.isdir(old_dir):
            refuse(f"roll source state dir {old_dir} does not exist")
        present = [
            name for name in (CHECKPOINT_NAME, ROOTS_NAME, HOLES_NAME)
            if os.path.exists(os.path.join(self.state_dir, name))
        ]
        if present:
            refuse(
                f"state dir {self.state_dir} already holds {present}; a roll "
                "runs ONCE over a pristine state dir -- restart the rolled "
                "daemon WITHOUT the MESH_TRACKER_ROLL_* knobs, or point the "
                "roll at a fresh state dir"
            )
        if str(spec.from_run_id) == self.run_id:
            refuse(
                f"the daemon's run fence {self.run_id!r} equals the roll "
                "source run id; the resumed generation carries a NEW run id"
            )
        lanes = self._lanes()
        if not lanes:
            refuse("no applier lane is constructed")
        # 2. Every constructed lane under the OLD identity, ceilings at
        #    the cut (derived by the genesis from the cut step).
        for name, applier in lanes:
            if str(applier.generation) != str(spec.from_generation):
                refuse(
                    f"{name} applier was constructed under generation "
                    f"{applier.generation!r} but the roll source is "
                    f"{spec.from_generation!r}; a roll constructs every lane "
                    "under the OLD identity (MESH_TRACKER_ROLL_FROM_GENERATION) "
                    "and rolls it to the new one"
                )
        csrda_cut: dict[int, int] = {}
        if self.csrda is not None:
            csrda_cut = {int(f): int(b) for f, b in self.csrda.halts().items()}
            unset = sorted(f for f, b in csrda_cut.items() if b <= 0)
            if unset:
                refuse(
                    f"csrda fragments {unset[:8]} carry no halt ceiling; the "
                    f"roll cut step {spec.cut_step} must be the applier's halt "
                    "on EVERY fragment (last_elapsed_boundary(cut) -- the "
                    "genesis derives it from MESH_TRACKER_ROLL_CUT_STEP)"
                )
            if str(getattr(self.csrda, "ref_hash_mode", "off")) == "off":
                refuse(
                    "csrda ref_hash_mode is 'off'; a roll replays the old run's "
                    "tail and resets the apply chains, so the live tripwire "
                    "must be able to prove the stream (alarm or refuse mode)"
                )
            if getattr(self.csrda, "operator_skip_rounds", None):
                refuse(
                    "csrda operator skips (MESH_TRACKER_SKIP_ROUNDS) are "
                    "declared; a roll never manufactures the cut from skipped "
                    "boundaries -- unset them"
                )
        expert_cut = 0
        if self.expert is not None:
            if str(self.expert.run_id) != str(spec.from_run_id):
                refuse(
                    f"expert applier was constructed under run "
                    f"{self.expert.run_id!r} but the roll source run is "
                    f"{spec.from_run_id!r}"
                )
            if int(self.expert.membership_epoch) != int(spec.from_membership_epoch):
                refuse(
                    f"expert applier membership epoch {self.expert.membership_epoch} "
                    f"!= the roll source epoch {spec.from_membership_epoch}"
                )
            if self.expert.halt_targets():
                refuse(
                    "expert applier carries per-key halt targets "
                    "(MESH_TRACKER_EXPERT_HALT_BANKS); a roll cut is a step, "
                    "never an S1 version cut"
                )
            expert_cut = int(self.expert.halt_step)
            if expert_cut != int(spec.cut_step):
                refuse(
                    f"expert applier halt_step {expert_cut} != roll cut step "
                    f"{spec.cut_step}"
                )
        tree_cut: dict[tuple[str, int], int] = {}
        if self.tree is not None:
            tree_cut = {key: int(r) for key, r in self.tree.halts().items()}
            unset_lanes = sorted(f"{p}|{f}" for (p, f), r in tree_cut.items() if r <= 0)
            if unset_lanes:
                refuse(
                    f"tree lanes {unset_lanes[:8]} carry no halt ceiling; the "
                    "roll cut must be every lane's halt (genesis_cursors(cut))"
                )
            if getattr(self.tree, "operator_skip_rounds", None):
                refuse(
                    "tree operator skips (MESH_TRACKER_TREE_SKIP_ROUNDS) are "
                    "declared; a roll never manufactures the cut from skipped "
                    "rounds -- unset them"
                )
        # 3. The OLD run's checkpoint under the SAME lineage law, against
        #    the OLD state dir's roots.
        old_ckpt = os.path.join(old_dir, CHECKPOINT_NAME)
        old_roots = os.path.join(old_dir, ROOTS_NAME)
        if not os.path.exists(old_ckpt):
            refuse(f"roll source state dir {old_dir} holds no {CHECKPOINT_NAME}")
        try:
            state, old_digest = self._verify_checkpoint_lineage(old_ckpt, old_roots)
        except DaemonStateError as exc:
            refuse(f"roll source lineage: {exc}")
        saved_run = str(state.get("run_id", ""))
        if saved_run != str(spec.from_run_id):
            refuse(
                f"roll source checkpoint belongs to run {saved_run!r}, the "
                f"declared roll source run is {spec.from_run_id!r}"
            )
        saved_appliers = dict(state.get("appliers") or {})
        for name in ("csrda", "expert", "tree"):
            saved = saved_appliers.get(name)
            constructed = getattr(self, name) is not None
            if saved is None and constructed:
                refuse(
                    f"{name} lane is constructed but the roll source "
                    f"checkpoint carries no {name} state; a roll never starts "
                    "a lane fresh (its genesis would sit at step 0 while the "
                    "fleet resumes at the cut)"
                )
            if saved is not None and not constructed:
                refuse(
                    f"roll source checkpoint carries {name} state but no "
                    f"{name} applier was constructed; refusing a silent lane drop"
                )
        for name, _applier in lanes:
            saved_gen = str(dict(saved_appliers[name]).get("generation", ""))
            if saved_gen != str(spec.from_generation):
                refuse(
                    f"roll source checkpoint's {name} state is generation "
                    f"{saved_gen!r}, the declared roll source is "
                    f"{spec.from_generation!r}"
                )
        # 4. Load under the OLD identity (no roll yet): each applier
        #    verifies schema, anchors, roster, topology and ABI itself.
        for name, applier in lanes:
            try:
                applier.load_state_dict(saved_appliers[name])
            except Exception as exc:  # noqa: BLE001 - precise refusal below
                refuse(f"{name} applier refused the roll source checkpoint: {exc}")
        # 5. Never PAST the cut: there is nothing to rewind to.
        past: list[str] = []
        if self.csrda is not None:
            for f, cur in sorted(self.csrda.cursors().items()):
                if int(cur) > csrda_cut[int(f)]:
                    past.append(f"csrda f{f} cursor {cur} > cut boundary {csrda_cut[int(f)]}")
        expert_activation_max = 0
        expert_horizon_before = 0
        if self.expert is not None:
            expert_activation_max = int(self.expert.activation_step_max())
            expert_horizon_before = int(getattr(self.expert, "horizon", 0))
            if expert_activation_max > int(spec.cut_step):
                past.append(
                    f"expert installed activation_step_max {expert_activation_max} "
                    f"> cut step {spec.cut_step}"
                )
            if expert_horizon_before > int(spec.cut_step):
                # The horizon is MONOTONIC over every installed/held
                # artifact (activation steps per key are not): it is the
                # proof that something activated past the cut even when a
                # later, lower-activation row hides it (Review roll r1 #7).
                past.append(
                    f"expert horizon {expert_horizon_before} > cut step "
                    f"{spec.cut_step}"
                )
            broken = self.expert.repair_required()
            if broken:
                refuse(
                    f"expert keys {list(broken)[:6]} are repair-required in the "
                    "roll source (their patch chain broke; the bank is not the "
                    "fleet's); a roll never carries a broken lane -- re-seed "
                    "the expert lane instead"
                )
        if self.tree is not None:
            for key, cur in sorted(self.tree.cursors().items()):
                if int(cur) > tree_cut[key]:
                    past.append(
                        f"tree {key[0]}|{key[1]} cursor {cur} > cut round {tree_cut[key]}"
                    )
        if past:
            refuse(
                f"roll source checkpoint {old_ckpt} (sha256 {old_digest[:16]}) "
                f"is PAST the cut: {past[:6]}{'...' if len(past) > 6 else ''}. "
                "The daemon keeps ONE checkpoint file (its roots.jsonl records "
                "the last two digests, but only the newest file exists), so "
                "roll from an EARLIER copy of the old daemon's checkpoint "
                "(one saved at or before the cut) -- a tracker never rewinds"
            )
        # 6. Daemon-level state: cursors (old run only), counters, alarms,
        #    holes, tree accounting; a previous roll's record nests.
        self._restore_daemon_state(state)
        previous_roll = self.roll_record
        # Provenance (Review roll r1 #11): a source that itself rolled must
        # have rolled TO the declared source identity, and the whole chain
        # must descend from the declared genesis lineage; a source that
        # never rolled must BE the lineage.
        try:
            self._verify_roll_chain(
                previous_roll, to_run_id=str(spec.from_run_id),
                to_generation=str(spec.from_generation),
                lineage=self.genesis_lineage, what="roll source checkpoint",
            )
        except DaemonStateError as exc:
            refuse(str(exc))
        if previous_roll is None and self.genesis_lineage is not None and (
            str(self.genesis_lineage["run_id"]) != str(spec.from_run_id)
            or str(self.genesis_lineage["generation"]) != str(spec.from_generation)
        ):
            refuse(
                "the roll source never rolled, so it must BE the declared "
                f"genesis lineage {self.genesis_lineage['run_id']!r}/"
                f"{self.genesis_lineage['generation']!r}, not "
                f"{spec.from_run_id!r}/{spec.from_generation!r}"
            )
        # A tracker that ever PROVED a fork (alarm mode counts and
        # continues) is not the fleet's stream; resetting its chains at
        # the cut would erase the only evidence (Review roll r1 #1).
        historical_forks = int(self.counters.get("csrda.ref_hash_forks", 0))
        if historical_forks:
            refuse(
                f"the roll source counted {historical_forks} csrda apply-chain "
                "fork(s) over its life (csrda.ref_hash_forks); its state is "
                "provably not the fleet's committed stream and a roll never "
                "papers that over -- re-seed the tracker instead"
            )
        # The OLD state dir's hole ledger may be AHEAD of its checkpoint
        # (ledger appends survive blocked checkpoints): merge it (#12).
        holes_before = len(self.holes)
        self._load_hole_ledger(os.path.join(old_dir, HOLES_NAME))
        holes_carried = len(self.holes)
        old_safe = _safe_name(spec.from_run_id)
        foreign = sorted("|".join(s) for s in self.cursors if s[1] != old_safe)
        foreign += sorted("|".join(s) for s in self.unrouted_walked if s[1] != old_safe)
        if foreign:
            refuse(
                "roll source checkpoint carries ingest cursors / markers for "
                f"runs other than {spec.from_run_id!r}: {foreign[:4]}"
            )
        self._drop_unrouted_markers_on_roster_change(str(state.get("unrouted_roster", "")))
        cursors_before = {
            "|".join(source): int(seq) for source, seq in sorted(self.cursors.items())
        }
        csrda_before = (
            {str(f): int(c) for f, c in sorted(self.csrda.cursors().items())}
            if self.csrda is not None else {}
        )
        tree_before = (
            {f"{p}|{f}": int(c) for (p, f), c in sorted(self.tree.cursors().items())}
            if self.tree is not None else {}
        )
        # 7. Replay the OLD run's sealed segments ONCE from those cursors,
        #    fenced to the old run; the NEW run's segments defer quietly.
        #    Beyond-cut records hold under the ceilings (never applied).
        #    The replay is a TRANSACTION (Review roll r1 #3/#4/#5): every
        #    outcome other than normal consumption, new-run deferral and a
        #    beyond-cut hold refuses the roll -- a read/parse failure, a
        #    sequence gap, a smuggled foreign record, a decided refusal or
        #    equivocation, a proven fork or reset suspicion, a new hole, an
        #    assignment cut that cannot be placed, a lane-off hold.
        watch = (
            "segments.ingested", "segments.seq_gaps", "segments.halt_held",
            "segments.deferred", "segments.foreign_run", "records.total",
            "alarms", "csrda.applied", "csrda.halt_held", "expert.applied",
            "expert.halt_held", "tree.applied", "tree.halt_held",
        ) + _ROLL_REPLAY_FAULTS
        before = {k: int(self.counters.get(k, 0)) for k in watch}
        self._roll_replay = True
        try:
            self.scan_once(
                expected_run=str(spec.from_run_id),
                deferred_runs=frozenset({self.run_id}),
            )
        finally:
            self._roll_replay = False
        delta = {k: int(self.counters.get(k, 0)) - before[k] for k in watch}
        faults = {k: delta[k] for k in _ROLL_REPLAY_FAULTS if delta[k]}
        if faults:
            refuse(
                "the old run's replay was not clean -- every outcome other "
                "than normal consumption, new-run deferral and a beyond-cut "
                f"hold refuses a roll: {faults} (the log names each record); "
                "repair the tap (or re-seed) and retry over a fresh state dir"
            )
        # 8. EXACTLY at the cut on every fragment / lane, bank complete.
        short: list[str] = []
        if self.csrda is not None:
            for f, cur in sorted(self.csrda.cursors().items()):
                pending = self.csrda.pending_boundaries(int(f))
                if int(cur) != csrda_cut[int(f)] or pending:
                    short.append(
                        f"csrda f{f} cursor {cur} != cut {csrda_cut[int(f)]}"
                        + (f" (pending {list(pending)[:4]})" if pending else "")
                    )
        if self.tree is not None:
            for key, cur in sorted(self.tree.cursors().items()):
                if int(cur) != tree_cut[key]:
                    short.append(
                        f"tree {key[0]}|{key[1]} cursor {cur} != cut {tree_cut[key]}"
                    )
        if self.expert is not None and not self.expert.is_complete():
            short.append(
                f"expert bank incomplete: {len(self.expert.missing_keys())} "
                "roster key(s) without state"
            )
        if self.expert is not None:
            held_below = self.expert.held_at_or_below(int(spec.cut_step))
            if held_below:
                # A held artifact that activated AT or BEFORE the cut is
                # one the fleet's step-S bank contains and this bank does
                # not (only a ceiling above S could have held it) -- never
                # discard it silently with the run's identities (#7).
                short.append(
                    f"expert artifacts held at/below the cut: "
                    f"{dict(list(held_below.items())[:4])}"
                )
        if short:
            refuse(
                "after replaying the old run's sealed segments the lanes are "
                f"NOT at the cut: {short[:8]}{'...' if len(short) > 8 else ''}. "
                f"The replay ingested {delta['segments.ingested']} segment(s), "
                f"met {delta['segments.seq_gaps']} sequence gap(s), held "
                f"{delta['segments.halt_held']} beyond-cut segment(s) and raised "
                f"{delta['alarms']} alarm(s) (see the log). A cursor behind its "
                "cut means sealed segments are MISSING from the tap -- not "
                "enough evidence; forward the old run's remaining journal "
                "(never guess) and retry over a fresh state dir"
            )
        # 9. One roots line AT the cut under the OLD labels, then the roll.
        record: dict = {
            "phase": "at-cut",
            "ts": round(time.time(), 3),
            "from_run_id": str(spec.from_run_id),
            "from_generation": str(spec.from_generation),
            "from_state_dir": old_dir,
            "from_checkpoint_digest": old_digest,
            "from_membership_epoch": int(spec.from_membership_epoch),
            "cut_step": int(spec.cut_step),
            "to_run_id": self.run_id,
            "to_generation": str(spec.to_generation),
            "to_membership_epoch": int(spec.to_membership_epoch),
            "from_cursors": cursors_before,
            "csrda": {
                "cut_boundaries": {str(f): int(b) for f, b in sorted(csrda_cut.items())},
                "cursors_before_replay": csrda_before,
                "cut_dropped": delta["csrda.halt_held"],
                "replay_applied": delta["csrda.applied"],
            } if self.csrda is not None else None,
            "expert": {
                "cut_step": expert_cut,
                # Before the replay (the past-the-cut check's inputs); the
                # post-roll installed-only values are added after the roll.
                "activation_step_max_before_replay": expert_activation_max,
                "horizon_before_replay": expert_horizon_before,
                "cut_dropped": delta["expert.halt_held"],
                "replay_applied": delta["expert.applied"],
            } if self.expert is not None else None,
            "tree": {
                "cut_rounds": {f"{p}|{f}": int(r) for (p, f), r in sorted(tree_cut.items())},
                "cursors_before_replay": tree_before,
                "cut_dropped": delta["tree.halt_held"],
                "replay_applied": delta["tree.applied"],
            } if self.tree is not None else None,
            "replay": {k: v for k, v in delta.items() if k.startswith(("segments.", "records.", "alarms"))},
        }
        record["holes_carried"] = holes_carried
        record["holes_from_ledger"] = holes_carried - holes_before
        if previous_roll:
            record["previous_roll"] = dict(previous_roll)
        # Capture every lane's at-cut state dict BEFORE anything is
        # written: a pending-gap refusal must precede the at-cut line.
        at_cut_states: dict[str, dict] = {}
        for name, applier in lanes:
            try:
                at_cut_states[name] = applier.state_dict()
            except Exception as exc:  # noqa: BLE001 - pending-gap refusal
                refuse(f"{name} applier refused to checkpoint at the cut: {exc}")
        self.roll_record = record
        # The at-cut line names NO checkpoint (the old digest is the
        # record's from_checkpoint_digest, never this dir's lineage) and
        # carries the OLD run id: its roots are the old generation's.
        self._checkpoint_digest = ""
        self.emit_roots(force=True, run_label=str(spec.from_run_id))
        # 10. Roll every lane through its OWN roll path (chains to 0,
        #     books rebuilt, expert run id + epoch adopted).
        for name, applier in lanes:
            kwargs: dict = {"generation_roll": True, "new_generation": str(spec.to_generation)}
            if name == "expert":
                kwargs["new_run_id"] = self.run_id
                kwargs["new_membership_epoch"] = int(spec.to_membership_epoch)
            try:
                applier.load_state_dict(at_cut_states[name], **kwargs)
            except Exception as exc:  # noqa: BLE001 - precise refusal below
                refuse(f"{name} applier refused the generation roll: {exc}")
        for name, applier in lanes:
            if str(applier.generation) != str(spec.to_generation):
                refuse(f"{name} applier did not adopt generation {spec.to_generation!r}")
        if self.csrda is not None:
            chains = self.csrda.apply_chains()
            if any(c != 0 for c in chains.values()):
                refuse(f"csrda apply chains are not 0 after the roll: {chains}")
            if {int(f): int(c) for f, c in self.csrda.cursors().items()} != csrda_cut:
                refuse("csrda cursors moved during the roll")
        if self.expert is not None:
            if (
                str(self.expert.run_id) != self.run_id
                or int(self.expert.membership_epoch) != int(spec.to_membership_epoch)
            ):
                refuse("expert applier did not adopt the new run id / membership epoch")
            # Installed rows only, after the run-id roll dropped the held
            # (post-cut) identities: what the new run's lineage proves.
            record["expert"]["activation_step_max"] = int(self.expert.activation_step_max())
            record["expert"]["horizon"] = int(self.expert.horizon)
            if record["expert"]["activation_step_max"] > int(spec.cut_step):
                refuse("expert bank moved past the cut during the roll")
        if self.tree is not None and {
            key: int(c) for key, c in self.tree.cursors().items()
        } != tree_cut:
            refuse("tree cursors moved during the roll")
        # 11. Lift the ceilings (runtime levers) so the new run applies
        #     past the cut; 12. drop the old run's ingest streams.
        lifted = {
            "csrda": self.csrda.lift_halts() if self.csrda is not None else {},
            "expert": self.expert.lift_halt_step() if self.expert is not None else 0,
            "tree": self.tree.lift_halts() if self.tree is not None else {},
        }
        record["from_cursors_after_replay"] = {
            "|".join(source): int(seq) for source, seq in sorted(self.cursors.items())
        }
        record["from_unrouted_walked"] = {
            "|".join(source): int(seq)
            for source, seq in sorted(self.unrouted_walked.items())
        }
        record["from_mail_relays_seen"] = sorted(self._mail_relays_seen)
        self.cursors = {}
        self.unrouted_walked = {}
        self._mail_relays_seen = set()
        record["phase"] = "rolled"
        record["rolled_ts"] = round(time.time(), 3)
        self.roll_record = record
        self._bump("roll.performed")
        for lane_name in ("csrda", "expert", "tree"):
            block = record.get(lane_name)
            if block and int(block["cut_dropped"]):
                self._bump(f"roll.{lane_name}_cut_dropped", int(block["cut_dropped"]))
        self._bump("restarts")
        logger.info(
            "tracker-daemon GENERATION ROLL %s/%s -> %s/%s at cut step %d from "
            "%s (sha256 %s): replay %s; csrda cut %s dropped %s; expert cut %s "
            "activation_max %s dropped %s; tree cut %s dropped %s; lifted %s; "
            "old-run cursors %s dropped from the ingest state",
            spec.from_run_id, spec.from_generation, self.run_id,
            spec.to_generation, int(spec.cut_step), old_ckpt, old_digest[:16],
            record["replay"],
            (record.get("csrda") or {}).get("cut_boundaries"),
            (record.get("csrda") or {}).get("cut_dropped"),
            (record.get("expert") or {}).get("cut_step"),
            (record.get("expert") or {}).get("activation_step_max_before_replay"),
            (record.get("expert") or {}).get("cut_dropped"),
            (record.get("tree") or {}).get("cut_rounds"),
            (record.get("tree") or {}).get("cut_dropped"),
            {k: (v if isinstance(v, int) else len(v)) for k, v in lifted.items()},
            record["from_cursors_after_replay"],
        )
        # 13. The first checkpoint of the new state dir (its roots line
        #     carries the record). Not durable = not rolled.
        if not self.save_checkpoint(force=True):
            refuse(
                "the first checkpoint after the roll was not written (see the "
                "alarm above); nothing durable was produced -- fix the cause "
                "and retry over a fresh state dir"
            )

    def save_checkpoint(self, force: bool = False) -> bool:
        now = time.monotonic()
        if not force and now - self._last_checkpoint < self.checkpoint_every_s:
            return False
        self._last_checkpoint = now
        appliers: dict = {}
        for name, applier in (
            ("csrda", self.csrda), ("expert", self.expert), ("tree", self.tree)
        ):
            if applier is None:
                appliers[name] = None
                continue
            try:
                appliers[name] = applier.state_dict()
            except Exception as exc:  # noqa: BLE001 - pending-gap refusals
                # All-or-nothing: persisting cursors past state an applier
                # refused to settle would lose decided history on restart.
                self._bump("checkpoint.blocked")
                self._alarm(
                    f"self-checkpoint blocked: {name} applier refused "
                    f"state_dict ({exc}); nothing was saved"
                )
                return False
        state = {
            "schema": CHECKPOINT_SCHEMA,
            "run_id": self.run_id,
            "cursors": [
                [relay, run, lane, int(seq)]
                for (relay, run, lane), seq in sorted(self.cursors.items())
            ],
            "counters": dict(self.counters),
            "holes": [list(hole) for hole in sorted(self.holes)],
            "tree_records": int(self.tree_records),
            # Track B: per-source walked-while-lane-off markers (see
            # __init__); never a cursor, dropped at start for tree-bearing
            # streams once a tree applier exists.
            "unrouted_walked": [
                [relay, run, lane, int(seq)]
                for (relay, run, lane), seq in sorted(self.unrouted_walked.items())
            ],
            # The tree roster the markers above were minted under.
            "unrouted_roster": self._tree_roster_id(),
            # Track B: planes seen but not covered by the tree applier --
            # durable, so the roots line reports them after a restart too.
            "tree_unrouted_planes": sorted(self._tree_unrouted_planes),
            # Relays that contributed mail-lane segments (expert.ingest_seq).
            "mail_relays_seen": sorted(self._mail_relays_seen),
            "appliers": appliers,
        }
        if self.roll_record:
            # Generation roll lineage (module docstring): the record of the
            # roll this state dir was born from. Absent for a genesis start
            # (the ordinary checkpoint is byte-for-byte what it was).
            state["roll"] = dict(self.roll_record)
        tmp = self.checkpoint_path + ".tmp"
        torch.save(state, tmp)
        os.replace(tmp, self.checkpoint_path)
        self._bump("checkpoint.saved")
        self._write_tree_layout_sidecar()
        # Lineage: record the file's sha256 in a roots line RIGHT AFTER the
        # save (module docstring) so load_on_start can cross-check it.
        self._checkpoint_digest = _file_sha256(self.checkpoint_path)
        self.emit_roots(force=True)
        return True

    def _last_roots_line(self, roots_path: str | None = None) -> dict | None:
        """The newest parseable roots line (None when absent)."""
        try:
            with open(roots_path or self.roots_path, encoding="utf-8") as handle:
                lines = handle.readlines()
        except OSError:
            return None
        for raw in reversed(lines):
            raw = raw.strip()
            if not raw:
                continue
            try:
                entry = json.loads(raw)
            except ValueError:
                continue
            if isinstance(entry, dict):
                return entry
        return None

    def _recorded_checkpoint_digests(self, roots_path: str | None = None) -> list[str]:
        """The distinct ``checkpoint_digest`` values of the LAST TWO roots
        lines carrying one (newest first; empty when the roots file is
        absent or never recorded a save). Two, not one: a periodic roots
        line written after a save but before a torn tail, or a rotated
        newest line, must not refuse the checkpoint the line before it
        names (Review r5 M2)."""
        try:
            with open(roots_path or self.roots_path, encoding="utf-8") as handle:
                lines = handle.readlines()
        except OSError:
            return []
        digests: list[str] = []
        for raw in reversed(lines):
            raw = raw.strip()
            if not raw:
                continue
            try:
                entry = json.loads(raw)
            except ValueError:
                continue
            digest = str(entry.get("checkpoint_digest", "") or "")
            if digest and digest not in digests:
                digests.append(digest)
            if len(digests) == 2:
                break
        return digests

    @property
    def tree_layout_path(self) -> str:
        return os.path.join(self.state_dir, TREE_LAYOUT_NAME)

    def _write_tree_layout_sidecar(self) -> None:
        """Track C hand-off: the tree lane's model-key layout as a JSON
        sidecar beside the checkpoint (``tree_layout.json``, the exact
        document pack_export.parse_tree_layout reads; also embedded in the
        checkpoint under ``appliers.tree.layout``). Atomic tmp+rename;
        absent when the tree applier carries no layout."""
        payload_fn = getattr(self.tree, "layout_payload", None)
        payload = payload_fn() if callable(payload_fn) else None
        if not payload:
            return
        tmp = self.tree_layout_path + ".tmp"
        try:
            with open(tmp, "w", encoding="utf-8") as handle:
                json.dump(payload, handle, sort_keys=True, indent=1)
                handle.write("\n")
            os.replace(tmp, self.tree_layout_path)
        except OSError as exc:
            self._bump("tree.layout_sidecar_errors")
            self._alarm(f"tree layout sidecar write failed: {exc!r}")

    # --------------------------------------------------------------- roots --
    def emit_roots(self, force: bool = False, *, run_label: str | None = None) -> bool:
        """``run_label`` overrides the line's ``run`` field for the ONE
        at-cut line a generation roll emits under the OLD labels."""
        now = time.monotonic()
        if not force and now - self._last_roots < self.roots_every_s:
            return False
        self._last_roots = now
        # Item 4c: the tree lane's availability is explicit STATE in every
        # roots line (and the stats line below), not something a consumer
        # must reconstruct from alarms. "no-records" is the documented
        # constant for "zero tree RESULT records consumed so far".
        tree_lane = (
            TREE_LANE_JOURNALED if self.tree_records > 0
            else TREE_LANE_NO_RECORDS
        )
        line: dict = {
            "ts": round(time.time(), 3),
            "run": self.run_id if run_label is None else str(run_label),
            "roots": {},
            "tree_lane": tree_lane,
            "segment_cursors": {
                f"{relay}|{run}|{lane}": int(seq)
                for (relay, run, lane), seq in sorted(self.cursors.items())
            },
            # Track B: streams walked past with unrouted tree records
            # (their durable cursor sits BEFORE these seqs by design).
            "segment_unrouted_walked": {
                f"{relay}|{run}|{lane}": int(seq)
                for (relay, run, lane), seq in sorted(self.unrouted_walked.items())
            },
            "holes": len(self.holes),
            # Flip 5: the durable, deduped, restart-carried hole count
            # (the ledger's account of permanent decided-history loss).
            "holes_total": len(self.holes),
            "alarms": int(self.alarms),
            "counters": dict(self.counters),
            # Lineage: sha256 of the checkpoint file as of this line.
            "checkpoint_digest": self._checkpoint_digest,
        }
        if self.roll_record:
            # Generation roll lineage (module docstring): every line of a
            # rolled state dir names the roll it descends from.
            line["roll"] = dict(self.roll_record)
        if self.csrda is not None:
            line["roots"]["csrda"] = self.csrda.root()
            _anchors_fn = getattr(self.csrda, "anchors", None)
            _anchors = dict(_anchors_fn()) if callable(_anchors_fn) else {}
            _anchor_max = max(_anchors.values(), default=0)
            _pre_anchor = int(getattr(self.csrda, "pre_anchor_skipped", 0))
            line["csrda"] = {
                "cursors": {
                    str(fid): int(cur)
                    for fid, cur in sorted(self.csrda.cursors().items())
                },
                "idempotent": int(self.csrda.idempotent_redeliveries),
                # C6: the revision every csrda leaf identity is currently
                # labeled under (advances at journaled assignment cuts).
                "assignment_revision": int(
                    getattr(self.csrda, "assignment_revision", 0)
                ),
                # Phase C mid-run genesis anchor state (0/0 = step-0
                # genesis): consumers read this as DATA, like tree_lane.
                "anchor_max": int(_anchor_max),
                "pre_anchor_skipped": _pre_anchor,
                # Phase C compare cut: nonzero halt_max means the lane is
                # deliberately frozen at that boundary; halt_held counts
                # the held (re-scanned) records above the ceiling.
                "halt_max": int(
                    max(
                        (getattr(self.csrda, "halts", dict)() or {}).values(),
                        default=0,
                    )
                    if callable(getattr(self.csrda, "halts", None))
                    else 0
                ),
                "halt_held": int(self.counters.get("csrda.halt_held", 0)),
                # Stage 6: relay tombstone skips (fleet-legal gap skips)
                # and operator-decreed skips, both explicit DATA.
                "tombstone_skipped": int(
                    self.counters.get("csrda.tombstone_skipped", 0)
                ),
                "operator_skipped": int(
                    getattr(self.csrda, "operator_skips_applied", 0)
                ),
            }
            if (
                _anchor_max > 0
                and _pre_anchor > 0
                and not any(
                    int(cur) > int(_anchors.get(fid, 0))
                    for fid, cur in self.csrda.cursors().items()
                )
            ):
                # Fail-closed loudness: an anchor at/above the stream's
                # newest round skips EVERYTHING and the tracker idles
                # while looking alive. Alarm every emission until a
                # post-anchor round actually applies.
                self._bump("csrda.anchor_ahead_of_stream_emissions")
                self._alarm(
                    "ANCHORED CSRDA LANE HAS APPLIED NOTHING: "
                    f"{_pre_anchor} pre-anchor round(s) skipped, zero "
                    "post-anchor rounds applied -- if "
                    "MESH_TRACKER_ANCHOR_STEP exceeds the journaled "
                    "stream head the tracker is silently idle; verify "
                    "the anchor step against the newest segments"
                )
        if self.expert is not None:
            line["roots"]["expert"] = self.expert.root()
            _e_anchors_fn = getattr(self.expert, "anchors", None)
            _e_anchors = dict(_e_anchors_fn()) if callable(_e_anchors_fn) else {}
            _e_halts_fn = getattr(self.expert, "halts", None)
            _e_halts = dict(_e_halts_fn()) if callable(_e_halts_fn) else {}
            _e_versions_fn = getattr(self.expert, "versions", None)
            _e_versions = (
                dict(_e_versions_fn()) if callable(_e_versions_fn) else {}
            )
            _e_pre_anchor = int(getattr(self.expert, "pre_anchor_skipped", 0))
            _e_repairs = int(getattr(self.expert, "anchor_repairs", 0))
            _mail_cursors = {
                str(relay): int(seq)
                for (relay, _run, lane), seq in self.cursors.items()
                if lane == "mail"
            }
            _relays_seen = sorted(self._mail_relays_seen | set(_mail_cursors))
            line["expert"] = {
                "complete": bool(self.expert.is_complete()),
                "missing": len(self.expert.missing_keys()),
                "idempotent": int(self.expert.idempotent_redeliveries),
                # Phase C mid-run genesis anchor state (0/0 = step-0
                # genesis): consumers read this as DATA, like tree_lane.
                "anchored_keys": len(_e_anchors),
                "anchor_max": int(max(_e_anchors.values(), default=0)),
                "pre_anchor_skipped": _e_pre_anchor,
                "anchor_repairs": _e_repairs,
                # Phase C compare cut: per-key version ceilings (from the
                # S1 snapshot) and/or an activation-step ceiling; halt_held
                # counts the held (re-scanned) artifacts above them.
                "halt_keys": len(_e_halts),
                "halt_max": int(max(_e_halts.values(), default=0)),
                "halt_step": int(getattr(self.expert, "halt_step", 0)),
                "halt_held": int(self.counters.get("expert.halt_held", 0)),
                "version_min": int(min(_e_versions.values(), default=0)),
                "version_max": int(max(_e_versions.values(), default=0)),
                # Frozen-at-halt indicator: every halted key's installed
                # state EQUALS its (version, checksum) target -- content-
                # aware (the "done" condition of a compare pass).
                "at_halt": bool(
                    getattr(self.expert, "at_halt", lambda: False)()
                ),
                # Ingestion HORIZON (boot/adoption cut): the max
                # activation_step among artifacts INSTALLED or HELD by a
                # halt ceiling (both proven ingested; duplicates, skips and
                # refusals never move it); activation_step_max is the
                # newest INSTALLED row's step (a halt_step cut must sit at
                # or above it; per-key steps are
                # ``appliers.expert.activation_steps`` in the checkpoint).
                "horizon": int(getattr(self.expert, "horizon", 0)),
                "activation_step_max": int(
                    getattr(self.expert, "activation_step_max", lambda: 0)()
                ),
                # The mail-lane segment sequence this daemon has CONSUMED
                # through (its durable cursor), per relay that has
                # contributed a mail segment to this run (-1 = seen, none
                # consumed yet), and the min over THOSE relays. WHAT IT
                # PROVES: on every relay listed in `mail_relays_seen`, the
                # mail lane consumed a contiguous segment prefix through
                # that seq (halt-held and gapped segments never mint a
                # cursor). It proves nothing about a relay that has never
                # contributed a segment: the drill compares
                # `mail_relays_seen` against its expected relay roster.
                "ingest_seq": min(
                    (_mail_cursors.get(relay, -1) for relay in _relays_seen),
                    default=-1,
                ) if _relays_seen else -1,
                "ingest_seq_by_relay": {
                    relay: _mail_cursors.get(relay, -1) for relay in _relays_seen
                },
                "mail_relays_seen": list(_relays_seen),
                # Keys whose patch chain broke and await a keyframe repair
                # (live repair_required); patches for them are dropped.
                "repair_required": len(
                    getattr(self.expert, "repair_required", tuple)()
                ),
            }
            if (
                _e_anchors
                and _e_pre_anchor > 0
                and _e_repairs == 0
                and not any(
                    int(_e_versions.get(key, -1)) > int(anchor)
                    for key, anchor in _e_anchors.items()
                )
            ):
                # Fail-closed loudness (the csrda twin): an anchor at/above
                # the journal's newest versions skips EVERYTHING and the
                # lane idles while looking alive.
                self._bump("expert.anchor_ahead_of_stream_emissions")
                self._alarm(
                    "ANCHORED EXPERT LANE HAS APPLIED NOTHING: "
                    f"{_e_pre_anchor} pre-anchor artifact(s) skipped, zero "
                    "post-anchor installs -- if the genesis snapshot is "
                    "AHEAD of the journaled mail the tracker is silently "
                    "idle; verify MESH_TRACKER_GENESIS_BANKS against the "
                    "newest mail segments"
                )
        if self.tree is not None:
            line["roots"]["tree"] = self.tree.root()
            gap = self.tree_records == 0
            _t_anchors = dict(self.tree.anchors())
            _t_anchor_max = max(_t_anchors.values(), default=0)
            _t_pre_anchor = int(self.tree.pre_anchor_skipped)
            _t_cursors = dict(self.tree.cursors())
            line["tree"] = {
                "records": int(self.tree_records),
                "gap": gap,
                "lane": tree_lane,
                "nonfinite_skips": int(self.tree.nonfinite_skips),
                "idempotent": int(self.tree.idempotent_redeliveries),
                # Track B: per-(plane, fragment) cursors and the Phase C
                # anchor / halt state, all explicit DATA like csrda's.
                "cursors": {
                    f"{plane}|{frag}": int(cur)
                    for (plane, frag), cur in sorted(_t_cursors.items())
                },
                "anchors": {
                    f"{plane}|{frag}": int(a)
                    for (plane, frag), a in sorted(_t_anchors.items())
                },
                "anchor_max": int(_t_anchor_max),
                "pre_anchor_skipped": _t_pre_anchor,
                # Per-lane halt ceilings (the runbook's "cursors == halts"
                # done-condition reads these), plus the scalar max.
                "halts": {
                    f"{plane}|{frag}": int(h)
                    for (plane, frag), h in sorted(self.tree.halts().items())
                },
                "halt_max": int(max(self.tree.halts().values(), default=0)),
                "halt_held": int(self.counters.get("tree.halt_held", 0)),
                "refused": int(self.counters.get("tree.refused", 0)),
                "equivocations": int(
                    self.counters.get("tree.equivocations", 0)
                ),
                "tombstone_skipped": int(
                    self.counters.get("tree.tombstone_skipped", 0)
                ),
                "operator_skipped": int(self.tree.operator_skips_applied),
                "legacy_round_lane": int(
                    self.counters.get("tree.legacy_round_lane", 0)
                ),
                "unrouted_planes": sorted(self._tree_unrouted_planes),
                "wire_dtype": str(self.tree.wire_dtype),
                # C6: the revision every tree leaf identity is labeled
                # under (advances with csrda at journaled assignment cuts).
                "assignment_revision": int(self.tree.assignment_revision),
            }
            if gap:
                # Accounted LOUDLY every emission: with zero tree records
                # consumed the tree root covers genesis only and must
                # never be read as replay coverage.
                self._bump("tree.gap_emissions")
                self._alarm(
                    "TREE LANE GAP: zero tree RESULT records ingested -- "
                    "either the ingest holds only segments captured before "
                    "the tree-capable relay deploy (no tree keys on lane "
                    "'round' either) or the relays' tap 'tree' counters "
                    "are silent; the tree root covers genesis state only"
                )
            elif (
                _t_anchor_max > 0
                and _t_pre_anchor > 0
                and not any(
                    int(cur) > int(_t_anchors.get(key, 0))
                    for key, cur in _t_cursors.items()
                )
            ):
                # Same fail-closed loudness as csrda: an anchor at/above
                # the stream head skips everything and idles silently.
                self._bump("tree.anchor_ahead_of_stream_emissions")
                self._alarm(
                    "ANCHORED TREE LANE HAS APPLIED NOTHING: "
                    f"{_t_pre_anchor} pre-anchor round(s) skipped, zero "
                    "post-anchor rounds applied -- verify "
                    "MESH_TRACKER_ANCHOR_STEP against the newest tree "
                    "segments"
                )
        with open(self.roots_path, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(line, sort_keys=True) + "\n")
            # Lineage (module docstring): the line naming a just-saved
            # checkpoint must be durable before the daemon moves on, or a
            # crash here would leave a good checkpoint that load_on_start
            # refuses as unnamed. fsync is the simpler of the two options
            # (the other: accept a next-to-last line's digest on load).
            handle.flush()
            os.fsync(handle.fileno())
        # Item 4c: the compact stats line carries the explicit tree-lane
        # state too (log consumers grep this, not the JSONL).
        logger.info(
            "tracker-daemon stats %s",
            json.dumps(
                {
                    "run": self.run_id,
                    "tree_lane": tree_lane,
                    "holes": len(self.holes),
                    "holes_total": len(self.holes),
                    "alarms": int(self.alarms),
                    "segments": {
                        f"{relay}|{run}|{lane}": int(seq)
                        for (relay, run, lane), seq in sorted(
                            self.cursors.items()
                        )
                    },
                },
                sort_keys=True,
                separators=(",", ":"),
            ),
        )
        self._bump("roots.emitted")
        return True

    # -------------------------------------------------------------- ingest --
    def scan_once(
        self,
        *,
        expected_run: str | None = None,
        deferred_runs: frozenset[str] = frozenset(),
    ) -> int:
        """One full pass over sealed segments; returns segments ingested.

        ``expected_run`` (default: the daemon's fence) is the ONE run this
        pass ingests; ``deferred_runs`` are runs whose segments are
        skipped QUIETLY (counted ``segments.deferred``, no alarm, no
        cursor) -- only the generation-roll replay uses either, to walk
        the OLD run's stream while the NEW run's segments already land."""
        fence_run = self.run_id if expected_run is None else str(expected_run)
        try:
            paths = tap_segments(self.tap_dir, include_open=False)
        except OSError as exc:
            self._bump("segments.scan_errors")
            self._alarm(f"tap directory scan failed: {exc!r}")
            return 0
        by_source: dict[tuple[str, str, str], list] = {}
        expected_run = _safe_name(fence_run)
        deferred = {_safe_name(run) for run in deferred_runs}
        for path in paths:
            meta = parse_segment_name(path)
            if meta is None:
                self._bump("segments.unparseable")
                self._alarm(f"unparseable segment name {os.path.basename(path)}")
                continue
            # parse_segment_name labels the second component "generation";
            # the tap writes the RUN id there (_open_segment). The relay
            # component (B3b) is the source identity.
            if str(meta["generation"]) != expected_run:
                if str(meta["generation"]) in deferred:
                    # Roll replay: the NEW run's stream waits for the
                    # rolled daemon; quiet, no cursor, no alarm.
                    self._bump("segments.deferred")
                    continue
                # Item 4a RUN FENCE, segment level: a foreign run's
                # segment never ingests, never mints a cursor, never
                # touches state -- counted + alarmed, retried loudly
                # every scan until an operator removes it.
                self._bump("segments.foreign_run")
                self._alarm(
                    f"segment {os.path.basename(path)} carries run "
                    f"{meta['generation']!r}; this daemon is fenced to "
                    f"{fence_run!r} -- REFUSED"
                )
                continue
            source = (
                str(meta["relay"]), str(meta["generation"]), str(meta["lane"])
            )
            if source[2] == "mail":
                self._mail_relays_seen.add(source[0])
            by_source.setdefault(source, []).append((int(meta["seq"]), path))
        ingested = 0
        # The catalog lane ingests LAST within a scan: CATALOG records are
        # a cross-CHECK of head state materialized from the data lanes,
        # and lexicographic ordering would otherwise run it first.
        for source in sorted(
            by_source, key=lambda s: (s[2] == "catalog", s)
        ):
            # `position` is the durable cursor plus any halt-held
            # segments this pass walked THROUGH (stage 6): a halt-held
            # segment never advances the durable cursor (it re-ingests
            # whole once the halt lifts), but LATER segments of the
            # source must still scan -- pre-halt records for starved
            # fragments land BEHIND other fragments' post-halt traffic,
            # and a hard break here wedged their cursors just short of
            # the halt (the live 18-23 shape).
            position = self.cursors.get(source, -1)
            # The durable cursor may only cover a FULLY-ingested prefix:
            # once a halt-held segment is walked through, later segments
            # still scan (position advances) but never mint a cursor --
            # advancing past the held segment would orphan its beyond-
            # halt records forever once the halt lifts.
            durable_ok = True
            # Review Track B r2 P2: the walked-while-off marker means
            # "walked while this source had unrouted content" -- it must
            # also cover fully-consumed covered-only segments that FOLLOW
            # a held one (they cannot mint a cursor either), or that suffix
            # is re-read every poll. A halt hold is different: nothing
            # after it is marked (halt-held segments must replay whole).
            unrouted_seen = False
            halt_seen = False
            for seq, path in sorted(by_source[source]):
                if seq <= position:
                    # Overlapping redelivery of an already-ingested segment
                    # (forwarder A/B overlap): the cursor absorbs it whole.
                    self._bump("segments.skipped_by_cursor")
                    continue
                if seq > position + 1:
                    # HOLD, never hop (Review convergence item 1): advancing
                    # the cursor over a gap makes a late-arriving earlier
                    # seq `skipped_by_cursor` FOREVER (forwarder per-dest
                    # failures can land N without N-1). Alarm and retry
                    # next scan; the hole either heals (forwarder retry /
                    # crash-tail seal upstream) or stays a loud permanent
                    # alarm — it is never silently skipped.
                    self._bump("segments.seq_gaps", seq - position - 1)
                    self._alarm(
                        f"segment sequence gap on "
                        f"{'|'.join(source)}: cursor {position} -> seq {seq} "
                        "(missing sealed segments upstream); HOLDING"
                    )
                    break  # later seqs of this source wait behind the gap
                if seq <= self.unrouted_walked.get(source, -1):
                    # Track B: walked before with its tree records
                    # unrouted under this SAME roster (a roster change
                    # drops these markers at start) -- skip the read, keep
                    # walking, never mint a cursor.
                    self._bump("segments.unrouted_cached")
                    durable_ok = False
                    unrouted_seen = True
                    position = seq
                    continue
                outcome = self._ingest_segment(path, expected_run=fence_run)
                if outcome is True:
                    if durable_ok:
                        self.cursors[source] = seq
                    elif unrouted_seen and not halt_seen:
                        # Fully consumed, behind an unrouted hold: extend
                        # the marker so this covered-only suffix is not
                        # re-read on every poll (P2).
                        if seq > self.unrouted_walked.get(source, -1):
                            self.unrouted_walked[source] = seq
                        self._bump("segments.unrouted_walked_suffix")
                    position = seq
                    ingested += 1
                elif outcome == "halt":
                    durable_ok = False
                    halt_seen = True
                    # Deliberate compare-cut hold: every consumable (<=
                    # halt) record in the segment WAS consumed; the
                    # segment itself re-ingests after the halt lifts
                    # (idempotent through the B7 settled windows). Keep
                    # walking so later pre-halt records still land.
                    self._bump("segments.halt_held")
                    position = seq
                elif outcome == "unrouted":
                    durable_ok = False
                    unrouted_seen = True
                    # Track B: tree records with no applier were HELD in
                    # place, every other record consumed. Remember the
                    # walk (durably) so the segment is not re-read while
                    # the roster stays the same; a daemon constructed with
                    # a different tree roster drops the marker and replays.
                    self._bump("segments.unrouted_held")
                    if not halt_seen and seq > self.unrouted_walked.get(source, -1):
                        self.unrouted_walked[source] = seq
                    position = seq
                else:
                    # Failed read / non-halt hold: hold the cursor and
                    # retry next scan — advancing would orphan the
                    # segment permanently.
                    break
        # Stage 6: settle head-contiguous operator-decreed skips
        # (MESH_TRACKER_SKIP_ROUNDS) -- a fragment whose only missing
        # boundaries are skips gets no traffic to trigger its drain. This
        # is THE settle point for both lanes: the appliers never settle at
        # construction (a construction-time settle ran BEFORE
        # load_on_start and made a checkpoint at the skip's head read as
        # stale), so a restart settles here after the restore and a fresh
        # state dir settles here on its first pass.
        settle = getattr(self.csrda, "settle_operator_skips", None)
        if settle is not None:
            skipped = int(settle())
            if skipped:
                self._bump("csrda.operator_skipped", skipped)
        # Track B: the tree hatch (MESH_TRACKER_TREE_SKIP_ROUNDS) settles
        # the same way -- a lane whose only missing rounds are operator
        # skips gets no traffic to trigger its drain.
        settle_tree = getattr(self.tree, "settle_operator_skips", None)
        if settle_tree is not None:
            skipped = int(settle_tree())
            if skipped:
                self._bump("tree.operator_skipped", skipped)
        return ingested

    def _ingest_segment(self, path: str, *, expected_run: str | None = None) -> bool:
        """Ingest ONE sealed segment COMPLETELY, or hold (r3 A0 flip 2).

        Returns True only when EVERY record was consumed. Any
        record-level failure -- a corrupt/torn tail, a foreign-run
        record, a payload parse failure, a routing exception -- stops
        the pass AT that record with an alarm naming its index and
        returns False: the caller holds the cursor and the whole segment
        re-ingests on a later scan (idempotent for the already-applied
        prefix via the appliers' settled-digest maps), so partial
        ingestion can never become permanent. Deliberate, DECIDED
        refusals inside the appliers (equivocations, stale/refused
        artifacts) are consumed outcomes, not failures -- they alarm and
        the pass continues.

        Stage 6 third outcome: the string "halt" -- one or more records
        sat beyond the compare-cut halt ceiling (skipped, counted), every
        OTHER record was consumed, and the caller must hold the cursor
        WITHOUT breaking the source walk (the segment replays whole once
        the halt lifts; later segments still scan)."""
        name = os.path.basename(path)
        fence_run = self.run_id if expected_run is None else str(expected_run)
        halt_held = False
        unrouted_held = False
        try:
            records, torn_bytes = read_segment_verified(path)
        except OSError as exc:
            self._bump("segments.read_errors")
            self._alarm(f"segment read failed for {path}: {exc!r}")
            return False
        if torn_bytes:
            # A sealed segment is complete checksummed records BY
            # CONSTRUCTION (seal + crash-tail recovery both truncate to
            # the complete prefix): trailing bytes mean post-seal
            # corruption, and silently treating the valid prefix as the
            # whole segment is exactly the partial-ingestion bug.
            self._bump("segments.corrupt_tail")
            self._alarm(
                f"segment {name} carries {torn_bytes} byte(s) past its "
                "last complete record (corrupt tail); cursor HELD until "
                "the file is repaired or replaced"
            )
            return False
        for index, (rtype, header, payload) in enumerate(records):
            self._bump("records.total")
            header = dict(header or {})
            # Item 4a RUN FENCE, record level, BEFORE routing: a record
            # whose header run differs from the expected run (a frame
            # smuggled into a well-named segment) is refused with zero
            # state change. Records with no run field at all (the tap
            # writes one on every lane record) refuse the same way --
            # and HOLD the cursor (flip 2): the segment is not fully
            # consumable as decided history.
            record_run = str(header.get("run", ""))
            if record_run != fence_run:
                self._bump("records.foreign_run")
                self._alarm(
                    f"record {index} of {name} carries run "
                    f"{record_run!r}; this daemon is fenced to "
                    f"{fence_run!r} -- REFUSED before routing; cursor "
                    "HELD"
                )
                return False
            try:
                routed = self._route(int(rtype), header, payload)
            except Exception as exc:  # noqa: BLE001 - hold, never skip
                self._bump("records.route_errors")
                self._alarm(
                    f"record {index} of {name} failed to route "
                    f"({exc!r}); cursor HELD for complete re-ingestion"
                )
                return False
            if not routed:
                if getattr(self, "_halt_hold", False):
                    # Phase C compare cut: a requested freeze, not a
                    # failure -- skip JUST this record and keep consuming
                    # the segment (stage 6: pre-halt records for starved
                    # fragments sit BEHIND post-halt traffic in the same
                    # stream; an immediate hold starved them of
                    # settlement). The segment stays un-ingested
                    # ("halt" outcome) so it replays whole after the
                    # halt lifts.
                    self._halt_hold = False
                    self._bump("records.halt_held")
                    halt_held = True
                    continue
                if getattr(self, "_unrouted_hold", False):
                    # Track B: a tree record with no applier -- held in
                    # place (never consumed), the rest of the segment
                    # still consumed; the segment never mints a durable
                    # cursor ("unrouted" outcome) so a later tree-capable
                    # daemon on this state dir replays it.
                    self._unrouted_hold = False
                    self._bump("records.unrouted_held")
                    unrouted_held = True
                    continue
                self._bump("records.unconsumed")
                self._alarm(
                    f"record {index} of {name} could not be consumed; "
                    "cursor HELD for complete re-ingestion"
                )
                return False
        if halt_held:
            # A halt hold outranks the unrouted hold: the segment must
            # re-ingest whole once the halt lifts (never cached).
            return "halt"
        if unrouted_held:
            return "unrouted"
        self._bump("segments.ingested")
        return True

    def _route(self, rtype: int, header: dict, payload: bytes) -> bool:
        """True iff the record was CONSUMED (applied, idempotently
        redelivered, or refused by a decided applier law). False = a
        record-level failure the caller must hold the cursor on."""
        lane = str(header.get("lane", ""))
        if rtype == RTYPE_DATA:
            if lane == "csrda":
                return self._csrda_data(payload)
            if lane == "mail":
                return self._mail_data(header, payload)
            if lane == "round":
                # Track B LEGACY PATH: relays that predate the tree-capable
                # tap journal tree-plane RESULTs as plain lane-"round" DATA
                # (same committed bytes, no dtype/contributor identity).
                # Route by the ONE key classifier so pre-deploy segments
                # still materialize; counted distinctly.
                parsed = parse_tree_round_key(str(header.get("key", "")))
                if parsed is not None:
                    self._bump("tree.legacy_round_lane")
                    return self._tree_result(
                        dict(header, lane="tree", **parsed), payload,
                        legacy=True,
                    )
            self._bump(f"{lane or 'unknown'}.data_ignored")
            return True
        if rtype == RTYPE_TERMINAL:
            if lane == "tree":
                return self._tree_terminal(header)
            if lane == "round":
                parsed = parse_tree_round_key(str(header.get("key", "")))
                if parsed is not None:
                    self._bump("tree.legacy_round_lane")
                    return self._tree_terminal(
                        dict(header, lane="tree", **parsed)
                    )
            return self._terminal(header)
        if rtype == RTYPE_MISS:
            return self._miss(header)
        if rtype == RTYPE_CATALOG:
            return self._catalog(payload)
        if rtype == RTYPE_TREE_RESULT:
            return self._tree_result(header, payload)
        if rtype == RTYPE_ASSIGNMENT:
            return self._assignment(header)
        # Forward compatibility: unknown types are the reader-caller's
        # dispatch problem (read_segment docstring) -- count, keep going.
        self._bump("records.unknown_rtype")
        return True

    def _assignment(self, header: dict) -> bool:
        """Owner-assignment revision change (C6): a DELIBERATE LABELED
        CUT, not a discard.

        The tap journals the authority's real PENDING->ACTIVE flip
        (server.ActivateAssignment post-commit). On a HIGHER revision the
        daemon finalizes roots AT the old revision (forced emission),
        advances the csrda applier's RootIdentity assignment_revision
        (every fragment leaf relabels), emits the first post-cut roots
        line, and continues — csrda/tree replay state is
        revision-independent and the expert lane already fences per-slot
        via manifest (term, revision) pairs, so nothing is dropped. An
        equal revision is an idempotent redelivery; a LOWER one is a
        redelivered pre-cut record — counted + alarmed and CONSUMED (a
        decided refusal: re-ingesting the segment cannot change it), the
        label never moves backwards."""
        try:
            revision = int(header.get("revision"))
        except (TypeError, ValueError):
            self._bump("assignment.unparseable")
            self._alarm(
                f"assignment record without an integer revision: {header}"
            )
            return False
        digest = str(header.get("digest", ""))
        # Every lane that carries the RootIdentity label advances in ONE
        # place and ONE order (owner-adoption follow-up): the csrda lane
        # AND the tree lane -- a pack export binds the adoption revision
        # on both, and the adoption ceremony's freeze check must be able
        # to bind the tree lane too, not csrda alone.
        labeled = [
            (name, applier)
            for name, applier in (("csrda", self.csrda), ("tree", self.tree))
            if applier is not None
        ]
        if not labeled:
            # No labeled lane configured: nothing carries the global
            # revision label; account the record and move on.
            self._bump("assignment.unrouted")
            return True
        revisions = {name: int(a.assignment_revision) for name, a in labeled}
        current = max(revisions.values())
        if len(set(revisions.values())) > 1:
            # The lanes should never disagree (both start from the same
            # MESH_TRACKER_ASSIGNMENT_REVISION and advance together); a
            # skew is loud DATA, and the cut below re-aligns every lane
            # at the journaled revision.
            self._bump("assignment.lane_skew")
            self._alarm(
                f"assignment labels disagree across lanes before the cut: "
                f"{revisions} (journaled {revision})"
            )
        if revision == current:
            self._bump("assignment.idempotent")
            return True
        if revision < current:
            self._bump("assignment.regressed")
            self._alarm(
                f"assignment record regresses revision {current} -> "
                f"{revision} (digest {digest[:16]}); refusing — revisions "
                "only advance within a generation"
            )
            return True  # decided refusal: re-ingesting cannot change it
        if self._roll_replay:
            # Generation roll replay: an assignment cut carries no step
            # coordinate, so it cannot be placed relative to the roll
            # cut. HELD (never consumed); the roll refuses on it.
            self._bump("roll.assignment_in_replay")
            self._alarm(
                f"assignment revision cut {current} -> {revision} (digest "
                f"{digest[:16]}) in the old run's un-ingested tail cannot be "
                "placed relative to the roll cut; HELD"
            )
            return False
        # Finalize roots AT the old revision before relabeling (the cut
        # boundary is explicit in the roots JSONL: last old-revision line
        # then first new-revision line, both forced), then advance EVERY
        # labeled lane, then the first new-revision line.
        self.emit_roots(force=True)
        for _name, applier in labeled:
            applier.advance_assignment_revision(revision)
        self._bump("assignment.revision_cuts")
        logger.info(
            "tracker-daemon assignment revision cut %d -> %d (digest %s) "
            "on lanes %s",
            current, revision, digest[:16], [name for name, _ in labeled],
        )
        self.emit_roots(force=True)
        return True

    def _csrda_data(self, payload: bytes) -> bool:
        if self.csrda is None:
            self._bump("csrda.unrouted")
            return True  # deliberate lane-off configuration, not failure
        before = self.csrda.idempotent_redeliveries
        before_anchor = getattr(self.csrda, "pre_anchor_skipped", 0)
        before_verified = getattr(self.csrda, "ref_hash_verified", 0)
        before_unverifiable = getattr(self.csrda, "ref_hash_unverifiable", 0)
        before_forks = getattr(self.csrda, "ref_hash_forks", 0)
        before_adopted = getattr(self.csrda, "ref_hash_adopted", 0)
        before_reset = getattr(self.csrda, "ref_hash_reset_suspected", 0)
        before_no_owner = getattr(self.csrda, "ref_hash_no_owner_votes", 0)
        try:
            applied = self.csrda.submit(payload)
        except RefHashForkError as exc:
            # Live tripwire: the tracker PROVABLY did not fold the fleet's
            # committed stream (the owner plurality's apply chain disagrees
            # with the tracker's). The record is refused before any
            # mutation and the lane stops advancing here (fail closed) --
            # the loudest alarm the daemon has; nothing downstream (packs,
            # adoption) may be minted from this state until an operator
            # re-seeds. HELD, never consumed (Review/Review tripwire r1 #3):
            # the segment cursor stays put so the record re-ingests on
            # every pass and after a restart -- a consumed refusal at the
            # ingest tail would have persisted the cursor past it and
            # wedged the fragment permanently. Alarmed once per record.
            self._bump("csrda.ref_hash_forks")
            self._bump("csrda.refused")
            self._halt_hold = True
            fork_key = str(exc)[:160]
            seen = getattr(self, "_fork_alarmed", None)
            if seen is None:
                seen = self._fork_alarmed = set()
            if fork_key not in seen:
                seen.add(fork_key)
                self._alarm(f"csrda APPLY-CHAIN FORK (tracker != fleet), HOLDING: {exc}")
            return False  # hold the cursor: re-ingests until resolved
        except BeyondHaltError:
            # Phase C compare cut: NOT a decided outcome -- hold the
            # segment cursor so the record re-ingests once the halt is
            # lifted. Counted, deliberately not alarmed (the halt is a
            # requested freeze, re-scans re-count it every pass).
            self._bump("csrda.halt_held")
            self._halt_hold = True
            return False
        except EquivocationError as exc:
            self._bump("csrda.equivocations")
            self._alarm(f"csrda equivocation: {exc}")
            return True  # decided refusal: re-ingesting cannot change it
        except TrackerReplayError as exc:
            self._bump("csrda.refused")
            self._alarm(f"csrda record refused: {exc}")
            return True  # decided refusal
        self._bump("csrda.records")
        self._bump("csrda.applied", applied)
        # Live ref-hash tripwire bookkeeping (csrda_applier): rounds proven
        # byte-identical to the fleet vs rounds with no comparable
        # contributor; forks under "alarm" mode surface here too.
        verified_now = getattr(self.csrda, "ref_hash_verified", 0) - before_verified
        if verified_now > 0:
            self._bump("csrda.ref_hash_verified", verified_now)
        unverifiable_now = (
            getattr(self.csrda, "ref_hash_unverifiable", 0) - before_unverifiable
        )
        if unverifiable_now > 0:
            self._bump("csrda.ref_hash_unverifiable", unverifiable_now)
        forks_now = getattr(self.csrda, "ref_hash_forks", 0) - before_forks
        if forks_now > 0:
            self._bump("csrda.ref_hash_forks", forks_now)
            self._alarm(
                "csrda APPLY-CHAIN FORK counted (alarm mode, lane continued): "
                f"{getattr(self.csrda, 'last_ref_hash_fork', '')}"
            )
        adopted_now = getattr(self.csrda, "ref_hash_adopted", 0) - before_adopted
        if adopted_now > 0:
            self._bump("csrda.ref_hash_adopted", adopted_now)
        reset_now = (
            getattr(self.csrda, "ref_hash_reset_suspected", 0) - before_reset
        )
        if reset_now > 0:
            self._bump("csrda.ref_hash_reset_suspected", reset_now)
            self._alarm(
                "csrda APPLY-CHAIN RESET SUSPECTED (owner plurality reports "
                "chain 0; a fleet resume / roll? declare it via "
                "MESH_TRACKER_CHAIN_RESET_STEPS): "
                f"{getattr(self.csrda, 'last_ref_hash_fork', '')}"
            )
        no_owner_now = (
            getattr(self.csrda, "ref_hash_no_owner_votes", 0) - before_no_owner
        )
        if no_owner_now > 0:
            self._bump("csrda.ref_hash_no_owner_votes", no_owner_now)
        if self.csrda.idempotent_redeliveries > before:
            self._bump("csrda.idempotent")
        if getattr(self.csrda, "pre_anchor_skipped", 0) > before_anchor:
            # Phase C anchor: pre-genesis history skipped as
            # already-applied -- counted, never alarmed, never a hole.
            self._bump("csrda.pre_anchor_skipped")
        return True

    def _terminal(self, header: dict) -> bool:
        lane = str(header.get("lane", ""))
        if lane != "csrda":
            self._bump(f"{lane or 'unknown'}.terminal_ignored")
            return True
        if self.csrda is None:
            self._bump("csrda.unrouted")
            return True
        kind = str(header.get("kind", ""))
        reason = str(header.get("reason", ""))
        if kind == "expired":
            # Review convergence item 2: serving-store GC (`ttl`/`budget`
            # expiry) journals an `expired` terminal for a round whose
            # DATA was ALREADY teed at commit — feeding it to
            # submit_terminal forges an equivocation (a fake fork
            # signal), or, if the DATA was a MISS, silently settles a
            # round the live fleet applied. Expiry of a committed result
            # is SERVING telemetry, not a stream decision: count it, and
            # record a durable hole if we never saw the DATA. This
            # branch is ALSO the decode-compat path for old segments now
            # that "expired" left the applier's TERMINAL_KINDS (Review r3
            # residual): the daemon alone still understands the kind.
            self._bump("csrda.expired_telemetry")
            parsed_exp = parse_round_key_fb(str(header.get("key", "")))
            if parsed_exp is not None and self.csrda is not None:
                frag, boundary = parsed_exp
                halt = self._csrda_halt(frag)
                if halt and boundary > halt:
                    # Beyond the compare/roll cut: the DATA it names is
                    # held too, so this is no hole yet -- HELD like every
                    # beyond-halt record (re-evaluated once the halt lifts).
                    self._bump("csrda.expired_beyond_halt")
                    self._halt_hold = True
                    return False
                if boundary > self.csrda.cursors().get(frag, 0):
                    self._bump("csrda.expired_before_data")
                    # Flip 5: a permanent hole enters the durable keyed
                    # ledger, not just a one-shot RAM alarm. (If a
                    # redelivery later lands the DATA, the ledger entry
                    # stands as the record that the store expired first.)
                    _h_key = str(header.get("key", ""))
                    _h_reason = f"expired-before-data:{reason}"
                    if (
                        not self._record_hole("csrda", _h_key, _h_reason)
                        and ("csrda", _h_key, _h_reason) not in self.holes
                    ):
                        return False  # ledger failed; hold + retry
                    self._alarm(
                        "csrda round expired on the serving store BEFORE "
                        f"its DATA reached the journal (frag={frag} "
                        f"boundary={boundary} reason={reason!r}) — "
                        "permanent hole unless a redelivery lands"
                    )
            return True
        parsed = parse_round_key_fb(str(header.get("key", "")))
        if parsed is None or kind not in TERMINAL_KINDS:
            # Flip 2: an unparseable terminal is a parse failure of
            # decided history — hold the cursor, never advance past it.
            self._bump("csrda.terminal_unparseable")
            self._alarm(
                f"unroutable csrda terminal record key={header.get('key')!r} "
                f"kind={kind!r}"
            )
            return False
        before = self.csrda.idempotent_redeliveries
        before_anchor = getattr(self.csrda, "pre_anchor_skipped", 0)
        try:
            settled = self.csrda.submit_terminal(parsed[0], parsed[1], kind)
        except BeyondHaltError:
            self._bump("csrda.halt_held")
            self._halt_hold = True
            return False  # hold: re-ingests once the halt is lifted
        except EquivocationError as exc:
            self._bump("csrda.equivocations")
            self._alarm(f"csrda terminal equivocation: {exc}")
            return True  # decided refusal
        except TrackerReplayError as exc:
            self._bump("csrda.refused")
            self._alarm(f"csrda terminal refused: {exc}")
            return True  # decided refusal
        self._bump("csrda.terminals")
        self._bump("csrda.applied", settled)
        if kind == "terminal":
            # Stage 6: the relay's durable tombstone (put_tombstone,
            # store.py:1789-1835 -- never-born gap skips, fence wins)
            # journals kind="terminal"; count these distinctly as the
            # fleet's legal round skip. NEVER a hole, never an alarm.
            self._bump("csrda.tombstone_skipped")
        if self.csrda.idempotent_redeliveries > before:
            self._bump("csrda.idempotent")
        if getattr(self.csrda, "pre_anchor_skipped", 0) > before_anchor:
            self._bump("csrda.pre_anchor_skipped")
        return True

    def _csrda_halt(self, fragment: int) -> int:
        """The csrda fragment's halt ceiling (0 = none)."""
        halts = getattr(self.csrda, "halts", None)
        if not callable(halts):
            return 0
        return int((halts() or {}).get(int(fragment), 0) or 0)

    def _tree_halt(self, plane: str, fragment: int) -> int:
        """The tree lane's halt ceiling (0 = none)."""
        halts = getattr(self.tree, "halts", None)
        if not callable(halts):
            return 0
        return int((halts() or {}).get((str(plane), int(fragment)), 0) or 0)

    def _beyond_halt(self, lane: str, key: str) -> bool:
        """True iff ``key`` names a csrda boundary / tree round beyond its
        lane's halt ceiling (a Phase C compare cut or a roll cut): such a
        MISS / expiry is not decided history yet -- the round's DATA holds
        too -- and is HELD, never a hole (Review roll r1 #5)."""
        if lane == "csrda" and self.csrda is not None:
            parsed = parse_round_key_fb(key)
            if parsed is not None:
                frag, boundary = parsed
                halt = self._csrda_halt(frag)
                return bool(halt and int(boundary) > halt)
        if lane in _TREE_BEARING_LANES and self.tree is not None:
            parsed_tree = parse_tree_round_key(key)
            if parsed_tree is not None:
                halt = self._tree_halt(parsed_tree["plane"], parsed_tree["fragment"])
                return bool(halt and int(parsed_tree["round"]) > halt)
        return False

    def _miss(self, header: dict) -> bool:
        lane = str(header.get("lane", "")) or "unknown"
        key = str(header.get("key", ""))
        reason = str(header.get("miss", ""))
        if self._beyond_halt(lane, key):
            self._bump(f"{lane}.miss_beyond_halt")
            self._halt_hold = True
            return False
        self._bump(f"{lane}.miss")
        # Flip 5 + Review r4: durable keyed ledger (deduped — held cursors
        # re-scan segments and forwarder overlap redelivers MISS records).
        # CONSUMPTION FOLLOWS DURABILITY: a failed ledger append returns
        # False, the segment ingest holds the cursor, and the next scan
        # retries — the hole can never be silently swallowed. A duplicate
        # sighting (already durably recorded) consumes without re-writing.
        hole_tuple = (str(lane), str(key), str(reason))
        recorded = self._record_hole(lane, key, reason)
        if not recorded and hole_tuple not in self.holes:
            return False  # ledger write failed; retry on next scan
        self._alarm(
            f"journal MISS on lane {lane}: key={key!r} reason={reason!r} -- "
            "that record is a permanent, unreplayable hole in decided history"
        )
        return True

    def _mail_data(self, header: dict, payload: bytes) -> bool:
        kind = str(header.get("kind", ""))
        if kind not in _STATE_MAIL_KINDS:
            self._bump("mail.other_ignored")
            return True
        if self.expert is None:
            self._bump("mail.unrouted")
            return True  # deliberate lane-off configuration
        frames: tuple = (payload,)
        if kind == "state_batch":
            try:
                from mesh.runtime.federated_relora_state_batch import (
                    unpack_state_batch,
                )

                frames = tuple(f for _idem, f in unpack_state_batch(payload))
            except Exception as exc:  # noqa: BLE001 - malformed batch
                # Flip 2: a parse failure of journaled bytes holds the
                # cursor — silently completing the segment would make
                # the batch's frames a permanent partial-ingestion loss.
                self._bump("mail.batch_unpack_failures")
                self._alarm(f"state batch unpack failed: {exc!r}")
                return False
        held = False
        for frame in frames:
            before = self.expert.idempotent_redeliveries
            before_anchor = getattr(self.expert, "pre_anchor_skipped", 0)
            before_repairs = getattr(self.expert, "anchor_repairs", 0)
            before_stale = getattr(self.expert, "stale_skipped", 0)
            before_unknown = getattr(self.expert, "stale_unknown", 0)
            try:
                self.expert.apply(bytes(frame))
            except ExpertBeyondHaltError:
                # Phase C compare cut: NOT a decided outcome -- the record
                # re-ingests once the halt lifts. EVERY other frame of a
                # batch is still processed (a batch mixes keys; holding
                # the whole batch on one key's ceiling would starve the
                # others' pre-halt installs), then the record as a whole
                # is reported un-consumed so the segment replays later.
                # Counted, deliberately not alarmed.
                self._bump("expert.halt_held")
                held = True
                continue
            except ExpertEquivocationError as exc:
                self._bump("expert.equivocations")
                self._alarm(f"expert equivocation: {exc}")
                continue
            except ExpertRepairRequiredError as exc:
                # Live's repair_required drop: consumed (the patch can
                # never install), counted distinctly, alarmed.
                self._bump("expert.repair_required")
                self._alarm(f"expert patch dropped, repair required: {exc}")
                continue
            except ExpertVersionGapError as exc:
                # At replay time a version gap is journal LOSS, never
                # transit skew (expert_applier module contract).
                self._bump("expert.version_gaps")
                self._alarm(f"expert version gap (journal loss): {exc}")
                continue
            except ExpertChainError as exc:
                self._bump("expert.refused")
                self._alarm(f"expert artifact refused: {exc}")
                continue
            if self.expert.idempotent_redeliveries > before:
                self._bump("expert.idempotent")
            elif getattr(self.expert, "pre_anchor_skipped", 0) > before_anchor:
                # Phase C anchor: pre-genesis history skipped as
                # already-applied -- counted, never alarmed, never a hole.
                self._bump("expert.pre_anchor_skipped")
            elif getattr(self.expert, "stale_skipped", 0) > before_stale:
                # Stale-behind redelivery (an evicted identity, an
                # overlapping old segment): live's duplicate /
                # stale_keyframes silent skip -- counted, never alarmed,
                # never a repair (Review r5).
                self._bump("expert.stale_skipped")
                if getattr(self.expert, "stale_unknown", 0) > before_unknown:
                    # A DIFFERENT artifact for superseded history:
                    # telemetry only (it can install nowhere).
                    self._bump("expert.stale_unknown")
            else:
                self._bump("expert.applied")
                if getattr(self.expert, "anchor_repairs", 0) > before_repairs:
                    self._bump("expert.anchor_repairs")
        if held:
            self._halt_hold = True
            return False
        return True

    def _catalog(self, payload: bytes) -> bool:
        """Cross-check the tap's catalog shadow against OUR head state.

        Authority ORDERING inside the shadow is the tap's concern (Review
        B8 lives in journal_tap); the tracker-side check is divergence
        detection: a catalog head whose checksum differs from the replayed
        state AT THE SAME VERSION is a real alarm, ahead/behind versions
        are ordinary snapshot skew and only counted.
        """
        if self.expert is None:
            self._bump("catalog.unrouted")
            return True
        try:
            heads = json.loads(bytes(payload).decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            # Flip 2: parse failure of journaled bytes holds the cursor.
            self._bump("catalog.unparseable")
            self._alarm(f"catalog record unparseable: {exc!r}")
            return False
        self._bump("catalog.records")
        installed = set(self.expert.keys())
        for wire_key, entry in sorted(dict(heads).items()):
            try:
                version = int(entry.get("version", -1))
                checksum = str(entry.get("checksum", ""))
            except (AttributeError, TypeError, ValueError):
                # Flip 2: the tap writes entries as dicts by
                # construction — a malformed one is corruption, and the
                # record has not been fully consumed. Hold.
                self._bump("catalog.entry_unparseable")
                self._alarm(
                    f"catalog entry for {wire_key!r} unparseable; "
                    "cursor HELD"
                )
                return False
            if wire_key not in installed:
                self._bump("catalog.keys_unknown")
                continue
            mine_version = self.expert.version(wire_key)
            if version == mine_version:
                if checksum != self.expert.checksum(wire_key):
                    self._bump("catalog.checksum_mismatches")
                    self._alarm(
                        f"catalog head diverges from replayed state for "
                        f"{wire_key} at v{version} (checksum mismatch)"
                    )
                else:
                    self._bump("catalog.agree")
            elif version > mine_version:
                self._bump("catalog.ahead")
            else:
                self._bump("catalog.behind")
        return True

    def _tree_identity(self, header: dict) -> tuple[str, int, int] | None:
        """(plane, fragment, round) from a tree record header; the tap
        writes the parsed key (journal_tap._tree_identity), the legacy
        round-lane path merges ``parse_tree_round_key`` in. Falls back to
        parsing the key itself so a header missing the fields still
        routes; None (hold) only when nothing identifies the round."""
        plane = header.get("plane")
        fragment = header.get("fragment")
        round_index = header.get("round")
        if plane in (None, "") or fragment in (None, -1) or round_index in (
            None, -1
        ):
            parsed = parse_tree_round_key(str(header.get("key", "")))
            if parsed is None:
                return None
            plane, fragment, round_index = (
                parsed["plane"], parsed["fragment"], parsed["round"]
            )
        try:
            return str(plane), int(fragment), int(round_index)
        except (TypeError, ValueError):
            return None

    def _tree_result(
        self, header: dict, payload: bytes, *, legacy: bool = False
    ) -> bool:
        """RTYPE_TREE_RESULT routing (Track B): header carries the apply
        identity (plane / fragment / round / relay dtype), payload is the
        committed RESULT wire bytes. ``tree_records`` counts CONSUMED
        records only (flip 2: a held segment re-scans every pass;
        counting sightings would inflate it and flip the tree-lane state
        on data that never ingested). ``legacy`` marks a lane-"round"
        DATA record routed by key: no dtype identity is available, so the
        applier's byte-length geometry check is the only (exact) guard."""
        if self.tree is None:
            # Lane-off daemon (csrda-only / expert-only): HELD, never
            # consumed (Review Track B r1) -- consuming would advance the
            # durable cursor past tree journal a later tree-capable daemon
            # on this state dir needs. The unrouted hold keeps the
            # per-source walk going and the segment un-cursored.
            self._bump("tree.unrouted")
            self._unrouted_hold = True
            return False
        identity = self._tree_identity(header)
        if identity is None:
            # Flip 2: unidentifiable decided history holds the cursor.
            self._bump("tree.unparseable")
            self._alarm(f"tree RESULT record missing routing fields: {header}")
            return False
        plane, fragment, round_index = identity
        if not self.tree.has_lane(plane, fragment):
            # A plane/fragment the genesis did not cover (a
            # MESH_TRACKER_TREE_PLANES subset or an omission): surfaced as
            # DATA in the roots line and HELD the same way, so widening
            # the roster later on this state dir replays it.
            self._tree_unrouted_planes.add(f"{plane}|{fragment}")
            self._bump("tree.plane_unrouted")
            self._unrouted_hold = True
            return False
        # The missing-label exemption applies ONLY to the explicit legacy
        # route (Review Track B r1): a lane-"tree" record without its relay
        # dtype is malformed identity and refuses inside the applier.
        dtype = None if legacy else header.get("dtype")
        before = self.tree.idempotent_redeliveries
        before_anchor = int(self.tree.pre_anchor_skipped)
        try:
            applied = self.tree.submit(
                plane, fragment, round_index, payload, dtype=dtype,
                require_label=not legacy,
            )
        except TreeBeyondHaltError:
            # Phase C compare cut: NOT a decided outcome -- hold the
            # segment cursor so the record re-ingests once the halt is
            # lifted (counted, deliberately not alarmed).
            self._bump("tree.halt_held")
            self._halt_hold = True
            return False
        except TreeEquivocationError as exc:
            self.tree_records += 1
            self._bump("tree.records")
            self._bump("tree.equivocations")
            self._alarm(f"tree equivocation: {exc}")
            return True  # decided refusal
        except TreeReplayError as exc:
            self.tree_records += 1
            self._bump("tree.records")
            self._bump("tree.refused")
            self._alarm(f"tree record refused: {exc}")
            return True  # decided refusal
        self.tree_records += 1
        self._bump("tree.records")
        self._bump("tree.applied", applied)
        if self.tree.idempotent_redeliveries > before:
            self._bump("tree.idempotent")
        if int(self.tree.pre_anchor_skipped) > before_anchor:
            # Phase C anchor: pre-genesis history skipped as
            # already-applied -- counted, never alarmed, never a hole.
            self._bump("tree.pre_anchor_skipped")
        return True

    def _tree_terminal(self, header: dict) -> bool:
        """Lane-"tree" TERMINAL routing (Track B): a tombstone (empty /
        never_born / fence) or poison settles the round as the fleet's
        legal ``terminal-skip`` (px/tree_plane.py: a terminal result is a
        structural drop, the delta rides forward -- nothing applies on any
        box). "expired" is serving telemetry exactly as on csrda: a
        committed tree RESULT was already teed at commit; expiry of a
        never-teed round is a durable hole."""
        if self.tree is None:
            # Held, never consumed (see _tree_result).
            self._bump("tree.unrouted")
            self._unrouted_hold = True
            return False
        kind = str(header.get("kind", ""))
        reason = str(header.get("reason", ""))
        identity = self._tree_identity(header)
        if identity is None:
            self._bump("tree.terminal_unparseable")
            self._alarm(
                f"unroutable tree terminal record key={header.get('key')!r} "
                f"kind={kind!r}"
            )
            return False
        plane, fragment, round_index = identity
        if not self.tree.has_lane(plane, fragment):
            self._tree_unrouted_planes.add(f"{plane}|{fragment}")
            self._bump("tree.plane_unrouted")
            self._unrouted_hold = True
            return False
        if kind == "expired":
            self._bump("tree.expired_telemetry")
            halt = self._tree_halt(plane, fragment)
            if halt and round_index > halt:
                # Beyond the compare/roll cut: HELD, never a hole yet.
                self._bump("tree.expired_beyond_halt")
                self._halt_hold = True
                return False
            if round_index > self.tree.cursors().get((plane, fragment), 0):
                self._bump("tree.expired_before_data")
                _h_key = str(header.get("key", ""))
                _h_reason = f"expired-before-data:{reason}"
                if (
                    not self._record_hole("tree", _h_key, _h_reason)
                    and ("tree", _h_key, _h_reason) not in self.holes
                ):
                    return False  # ledger failed; hold + retry
                self._alarm(
                    "tree round expired on the serving store BEFORE its "
                    f"RESULT reached the journal (plane={plane} "
                    f"fragment={fragment} round={round_index} "
                    f"reason={reason!r}) -- permanent hole unless a "
                    "redelivery lands"
                )
            return True
        if kind not in ("terminal", "poison"):
            self._bump("tree.terminal_unparseable")
            self._alarm(
                f"unroutable tree terminal kind={kind!r} "
                f"key={header.get('key')!r}"
            )
            return False
        before = self.tree.idempotent_redeliveries
        before_anchor = int(self.tree.pre_anchor_skipped)
        try:
            settled = self.tree.submit_skip(
                plane, fragment, round_index, "terminal-skip"
            )
        except TreeBeyondHaltError:
            self._bump("tree.halt_held")
            self._halt_hold = True
            return False
        except TreeEquivocationError as exc:
            self._bump("tree.equivocations")
            self._alarm(f"tree terminal equivocation: {exc}")
            return True  # decided refusal
        except TreeReplayError as exc:
            self._bump("tree.refused")
            self._alarm(f"tree terminal refused: {exc}")
            return True  # decided refusal
        self._bump("tree.terminals")
        self._bump("tree.applied", settled)
        if kind == "terminal":
            # The relay's durable tombstone (put_tombstone -> tap): the
            # fleet's legal round skip. NEVER a hole, never an alarm.
            self._bump("tree.tombstone_skipped")
        if self.tree.idempotent_redeliveries > before:
            self._bump("tree.idempotent")
        if int(self.tree.pre_anchor_skipped) > before_anchor:
            self._bump("tree.pre_anchor_skipped")
        return True

    # ----------------------------------------------------------- lifecycle --
    def stop(self) -> None:
        self._stop.set()

    def run_once(self) -> None:
        """One full scan + forced root emission + forced checkpoint."""
        self.scan_once()
        self.emit_roots(force=True)
        self.save_checkpoint(force=True)

    def run(self) -> None:
        def _handler(signum, _frame):
            logger.info("tracker daemon received signal %s; draining", signum)
            self._stop.set()

        signal.signal(signal.SIGTERM, _handler)
        signal.signal(signal.SIGINT, _handler)
        while not self._stop.is_set():
            self.scan_once()
            self.save_checkpoint()
            self.emit_roots()
            self._stop.wait(self.poll_s)
        # Graceful drain: pick up whatever sealed while stopping, then the
        # final checkpoint + root line.
        self.scan_once()
        self.emit_roots(force=True)
        self.save_checkpoint(force=True)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m mesh.tracker.daemon",
        description="A0 master-tracker daemon: replay sealed journal "
        "segments through the imported apply laws.",
    )
    parser.add_argument("--tap-dir", required=True,
                        help="journal tap segment directory (read-only)")
    parser.add_argument("--state-dir", required=True,
                        help="daemon state directory (checkpoint + roots.jsonl)")
    parser.add_argument("--genesis", required=True,
                        help="expected-genesis loader, 'module.path:callable'")
    parser.add_argument("--run-id", default="",
                        help="expected run id (item 4a run fence); may "
                             "instead come from the genesis loader's "
                             "'run_id' key -- one of the two is REQUIRED")
    parser.add_argument("--once", action="store_true",
                        help="single scan/emit/checkpoint cycle, then exit")
    parser.add_argument("--dry-run", action="store_true",
                        help="construct everything (ABI pin, genesis, "
                             "daemon) and print the identity JSON -- "
                             "generation/run, ABI fingerprint, roster "
                             "digests -- WITHOUT ingesting, checkpointing "
                             "or emitting; then exit 0")
    parser.add_argument("--poll-s", type=float, default=2.0)
    parser.add_argument("--checkpoint-every-s", type=float, default=300.0)
    parser.add_argument("--roots-every-s", type=float, default=60.0)
    args = parser.parse_args(argv)

    # ABI FIRST (Review A0 #11 / Review A0 #9): the process main is the ONE
    # place that pins; every applier construction below merely verifies.
    fingerprint = pin_numeric_abi()
    appliers = load_genesis(args.genesis)
    run_id = str(args.run_id or appliers.get("run_id") or "")
    if (
        args.run_id and appliers.get("run_id")
        and str(args.run_id) != str(appliers["run_id"])
        and (appliers.get("roll") is not None or appliers.get("genesis_lineage") is not None)
    ):
        # A roll / lineage launch validated the run id against the
        # generation inside the genesis; the CLI may not override it
        # (Review roll r1 #10).
        raise DaemonStateError(
            f"--run-id {args.run_id!r} disagrees with the genesis loader's "
            f"{appliers['run_id']!r} under a generation roll / lineage; the "
            "genesis env is the one source of truth"
        )
    daemon = TrackerDaemon(
        tap_dir=args.tap_dir,
        state_dir=args.state_dir,
        run_id=run_id,
        csrda=appliers.get("csrda"),
        expert=appliers.get("expert"),
        tree=appliers.get("tree"),
        poll_s=args.poll_s,
        checkpoint_every_s=args.checkpoint_every_s,
        roots_every_s=args.roots_every_s,
        # Generation roll resume: declared by the genesis loader from the
        # MESH_TRACKER_ROLL_* env (module docstring); None otherwise.
        roll=appliers.get("roll"),
        genesis_lineage=appliers.get("genesis_lineage"),
    )
    if args.dry_run:
        # Item 4b: identity-only construction proof. No segment is read,
        # no checkpoint loaded or written, no root emitted.
        identity: dict = {
            "run_id": daemon.run_id,
            "tap_dir": daemon.tap_dir,
            "state_dir": daemon.state_dir,
            "abi": dict(fingerprint),
            "lanes": sorted(
                k for k in ("csrda", "expert", "tree") if appliers.get(k)
            ),
        }
        if daemon.genesis_lineage is not None:
            identity["genesis_lineage"] = dict(daemon.genesis_lineage)
        if daemon.roll is not None:
            # Roll preflight: the declaration plus the cheap facts the
            # roll will check (old checkpoint present + its recorded
            # lineage digests, own state dir pristine) -- nothing loads.
            old_dir = os.path.abspath(daemon.roll.from_state_dir)
            identity["roll"] = dict(
                daemon.roll.as_dict(),
                from_checkpoint_present=os.path.exists(
                    os.path.join(old_dir, CHECKPOINT_NAME)
                ),
                from_recorded_digests=[
                    d[:16] for d in daemon._recorded_checkpoint_digests(
                        os.path.join(old_dir, ROOTS_NAME)
                    )
                ],
                own_state_dir_pristine=not any(
                    os.path.exists(os.path.join(daemon.state_dir, name))
                    for name in (CHECKPOINT_NAME, ROOTS_NAME, HOLES_NAME)
                ),
            )
        if daemon.csrda is not None:
            _anchors_fn = getattr(daemon.csrda, "anchors", None)
            _anchors = dict(_anchors_fn()) if callable(_anchors_fn) else {}
            identity["csrda"] = {
                "generation": daemon.csrda.generation,
                "roster_digest": daemon.csrda.roster_digest.hex(),
                "assignment_revision": int(
                    daemon.csrda.assignment_revision
                ),
                # Phase C: the mid-run genesis anchor is construction
                # identity -- ops verify it in the dry run before the
                # first ingest.
                "anchor_min": min(_anchors.values(), default=0),
                "anchor_max": max(_anchors.values(), default=0),
                "operator_skips": sum(
                    len(v)
                    for v in getattr(
                        daemon.csrda, "operator_skip_rounds", {}
                    ).values()
                ),
                "halt_max": max(
                    (
                        dict(getattr(daemon.csrda, "halts", dict)() or {})
                        if callable(getattr(daemon.csrda, "halts", None))
                        else {}
                    ).values(),
                    default=0,
                ),
            }
        if daemon.expert is not None:
            _e_anchors = dict(getattr(daemon.expert, "anchors", dict)() or {})
            _e_halts = dict(getattr(daemon.expert, "halts", dict)() or {})
            identity["expert"] = {
                "generation": daemon.expert.generation,
                "run_id": daemon.expert.run_id,
                "membership_epoch": int(daemon.expert.membership_epoch),
                "roster_digest": daemon.expert.roster_digest.hex(),
                "expected_keys": len(daemon.expert.expected_keys),
                "contributor_count": int(daemon.expert.contributor_count),
                "alpha_count": int(daemon.expert.alpha_count),
                "carry_count": int(daemon.expert.carry_count),
                # Phase C: the mid-run genesis anchors and compare cut are
                # construction identity -- ops verify them in the dry run
                # before the first ingest.
                "anchored_keys": len(_e_anchors),
                "anchor_min": min(_e_anchors.values(), default=0),
                "anchor_max": max(_e_anchors.values(), default=0),
                "halt_keys": len(_e_halts),
                "halt_max": max(_e_halts.values(), default=0),
                "halt_step": int(getattr(daemon.expert, "halt_step", 0)),
                # Merkle root over the seeded leaves (cheap); the pack-
                # style bank_root re-encodes every keyframe and belongs
                # to the compare tool, not a preflight.
                "root": daemon.expert.root(),
            }
        if daemon.tree is not None:
            _t_anchors = dict(daemon.tree.anchors())
            identity["tree"] = {
                "generation": daemon.tree.generation,
                "roster_digest": daemon.tree.roster_digest.hex(),
                "lanes": sorted(
                    f"{plane}|{frag}" for plane, frag in daemon.tree.cursors()
                ),
                "wire_dtype": str(daemon.tree.wire_dtype),
                "assignment_revision": int(daemon.tree.assignment_revision),
                # Phase C: anchor / halt are construction identity -- ops
                # verify them in the dry run before the first ingest.
                "anchors": {
                    f"{plane}|{frag}": int(a)
                    for (plane, frag), a in sorted(_t_anchors.items())
                },
                "anchor_min": min(_t_anchors.values(), default=0),
                "anchor_max": max(_t_anchors.values(), default=0),
                "halts": {
                    f"{plane}|{frag}": int(h)
                    for (plane, frag), h in sorted(daemon.tree.halts().items())
                },
                "halt_max": max(daemon.tree.halts().values(), default=0),
                "operator_skips": sum(
                    len(v) for v in daemon.tree.operator_skip_rounds.values()
                ),
            }
        print(json.dumps(identity, sort_keys=True))
        return 0
    resumed = daemon.load_on_start()
    logger.info(
        "tracker daemon up tap=%s state=%s run=%s lanes=%s resumed=%s abi=%s "
        "rolled_from=%s",
        daemon.tap_dir, daemon.state_dir, daemon.run_id,
        sorted(k for k in ("csrda", "expert", "tree") if appliers.get(k)),
        resumed, fingerprint,
        (daemon.roll_record or {}).get("from_run_id"),
    )
    if args.once:
        daemon.run_once()
    else:
        daemon.run()
    return 0


if __name__ == "__main__":
    sys.exit(main())
