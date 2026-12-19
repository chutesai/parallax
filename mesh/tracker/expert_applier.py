"""Tracker-side expert bank applier (STATELESS_FLEET.md §§2, 4.5 shadow; P7).

Applies FRS2 expert patch/keyframe artifacts to a materialized bank using the
EXISTING receiver apply path:

  * artifact framing/verification -- `ExpertStateArtifact` (payload sha256)
  * decode + content checksum      -- `decode_federated_expert_state`
    (which verifies `federated_expert_state_checksum` of the installed
    state, the one implementation of the expert content hash), with the
    SAME expectation set the live receiver passes
    (mesh/model/federated_relora_async.py:2698-2708: codec, alpha count,
    carry count, contributor count)
  * version/checksum sequencing    -- the same fencing the live
    `AsyncExpertStateReceiver.stage` runs
    (mesh/runtime/async_expert_state.py:993-1049): a patch installs only
    when its (base_version, base_checksum) equal the ACTIVE state; a
    keyframe is an independent repair root that supersedes anything older
    -- INCLUDING an equal-version keyframe whose checksum differs
    (async_expert_state.py:1018-1042), the owner-repair path. Only a
    keyframe strictly behind the active version, or an exact duplicate of
    the active state, refuses as stale.

Ordering caveat (Review A0 #6): the journal head catalog is the eventual
authority on which artifact is canonical at a version. In A0 the tracker is
last-writer-wins over the journaled arrival order -- an equal-version repair
keyframe REPLACES the installed state, it does not fork it.

LIVE DIVERGENCE, INTENTIONAL (2026-09-03, 51f2 fork fix): live receivers
now REFUSE an equal-version keyframe whose checksum differs
(async_expert_state.py stage(): `same_version_content_conflicts`, then
repair debt), and owners mint every repair keyframe at base+1
(federated_relora_async.encode_keyframe), so a fixed producer never emits
the equal-version case. The tracker keeps the replace rule on purpose: its
bank must match the PRODUCER's own block rows bitwise, and a journaled
equal-version frame can only come from a pre-fix producer whose bank holds
those bytes. A bumped repair (kind keyframe, new_version = slot + 1, SAME
checksum as the slot) passes every gate below as an ordinary forward root.

Where the live receiver HOLDS a not-yet-applicable patch for its
predecessor, the tracker -- a journal replayer fed decided history in order
-- refuses loudly instead: a gap in the version chain at replay time means
journal loss, never transit skew.

Authority fencing (Review A0 #7): each slot retains the manifest's
(writer_term, assignment_revision) B5 pair (async_expert_state.py:74-81);
an artifact whose writer_term is BELOW the slot's current term is the
zombie-owner fence and refuses; the Level-2 leaf binds both values. The
bank is constructed with an EXPECTED ROSTER (genesis catalog): artifacts
for unknown experts refuse exactly like the live receiver
(async_expert_state.py:997-998), and a root over an incomplete bank is
explicitly flagged, never silently rooted over a subset.

Retry vs equivocation (Review final review B7): a (wire_key, version) ->
identity-history map classifies resubmissions using the LIVE receiver's
identity law verbatim (async_expert_state.py:999-1006 `_known`):
identity = manifest.idempotency_key, bound to manifest.payload_sha256. A
known identity with the same payload digest is idempotent redelivery
(accepted silently, whatever bytes framed it -- a noncanonical JSON
reframing of an installed artifact is the SAME artifact); a known
identity with a DIFFERENT payload digest is the live `identity_conflicts`
drop (first writer wins, never installed; the tracker refuses it loudly);
an unknown identity at a settled version raises ExpertEquivocationError
-- except the live receiver's legal equal-version repair keyframe, which
installs. Same-generation rollback does not exist; rewind = generation
roll + journal cut (load_state_dict(generation_roll=True,
new_generation=...)).

Identity is recorded at STAGING, exactly where live records `_known`
(async_expert_state.py:1043): after the structural/sequencing gates admit
the artifact and BEFORE decode + the prepare-time laws. A prepare-time
refusal therefore leaves the identity known (a later reuse of that
identity with another payload is a conflict on both sides) and -- as on
live, whose prepare failure runs `_invalidate_patch_tail`
(async_expert_state.py:1339-1348) -- sets the key's REPAIR-REQUIRED flag.

Repair-required (async_expert_state.py:989, :1007-1017): a FORWARD gap
(unknown identity, new_version > installed, base != slot -- live
continuous AND resumed boxes both invalidate the tail there) or a
prepare/decode failure at staging sets the key's flag; while it is set
every patch refuses (ExpertRepairRequiredError, live's `repair_required`
drop) until a keyframe INSTALLS for that key (equal-version different
checksum, or a higher version), which clears it. STALE-BEHIND artifacts
-- new_version STRICTLY below the installed version (an old patch or
keyframe redelivered after its identity left SETTLED_WINDOW, or an
overlapping old segment), plus an unknown-identity keyframe AT the
installed version whose checksum EQUALS the active state (live's
`stale_keyframes` exact-duplicate drop, :1018-1024) -- are live's silent
skip: counted ``stale_skipped``, never a repair, never an alarm (Review r5:
the producer never repairs for them, so a hold would strand the tracker
behind the producer). AT the installed version, an unknown-identity
keyframe whose checksum DIFFERS is the equal-version repair root
(installs), and an unknown-identity PATCH is the B7 fork (refused). See
LIVE_CONSUMER_DIVERGENCE in `apply` for where live consumers themselves
disagree (continuous vs resumed box) and which side the tracker follows:
the PRODUCER's bank (the owner's own block rows) is what the tracker must
match bitwise at a commit boundary.

Authority ordering (Review final review B8): head acceptance fences the
FULL live tuple -- membership epoch (pinned equal at construction),
(writer_term, assignment_revision) lexicographic B5 pair, then the
version/checksum sequencing rules -- and the codec identity mirrors the
live receiver's refusal (federated_relora_async.py:2671).

Bank roots reuse `bank_root_of` over `BankEntry` keyframes built by
`encode_bank_keyframe` (mesh/runtime/join_pack.py), so a tracker bank and a
directly-constructed pack bank agree byte-for-byte on the same state.

Mid-run genesis ANCHOR + HALT (Phase C, the csrda_applier pattern):
``genesis_bank`` seeds every slot from a committed bank snapshot at S0
(mesh/tracker/bank_snapshot.py; checksums re-verified through the ONE
content hash, fail-closed). Each seeded slot's version is that key's
ANCHOR: journaled artifacts at a LOWER version are pre-genesis history the
S0 box already contains and are skipped as already-applied -- counted
``pre_anchor_skipped``, never holes, never equivocations, identity (run /
epoch / codec / roster) still verified. At the anchor version itself the
tracker behaves exactly like a box RESUMED from S0 (async_expert_state.py:
1018-1042): an equal-version keyframe whose checksum DIFFERS is the owner
repair root and installs (counted ``anchor_repairs``); anything else at or
below the anchor skips. The first post-anchor patch must extend the
seeded slot (base version AND base checksum) -- that is the real fidelity
check; a mismatch is the loud version-gap refusal, not a silent fork.

``halt_versions`` (per key, from the S1 snapshot) and ``halt_step`` (an
activation-step ceiling: the live receiver never installs an artifact
before its ``activation_step``, async_expert_state.py:1410-1425) freeze
the bank for compare: an artifact beyond either ceiling raises
ExpertBeyondHaltError, which the daemon maps to a HOLD (nothing consumed,
nothing lost; re-ingests once the halt lifts). Neither halt is checkpoint
identity; the anchors ARE (a checkpoint under different anchors never
loads). ``halt_step`` is a ceiling on NEW artifacts only: it never
rewinds an already-installed row, so a step-coherent cut at step S must
be chosen >= the max installed ``activation_step`` (``activation_steps``
per key in the checkpoint; the boot drill auto-advances to it).

HORIZON: ``horizon`` is the max ``manifest.activation_step`` among the
artifacts this applier has INSTALLED or HELD by a halt ceiling (both
proven ingested), starting at the S0 cut step. Refused, decode-failed,
skipped and duplicate artifacts never move it (an inflated
activation_step on a redelivered duplicate is not ingestion). Persisted
in the checkpoint and emitted on every roots line as ``expert.horizon``.
WHAT IT PROVES, exactly: ``horizon >= S`` proves that the anchor is >= S
or that at least ONE installed/held artifact activated at >= S -- the
lane has reached S; it does NOT prove every key or every artifact
through S was observed. The drill's freeze verdict is ``at_halt`` +
the bitwise compare + the roots gate; the horizon and the daemon's
per-relay ``expert.ingest_seq_by_relay`` (contiguous mail-lane
consumption per relay SEEN) are its lag evidence, never the verdict.
"""

from __future__ import annotations

import logging
import re
from collections import OrderedDict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

import torch

from mesh.runtime.async_expert_state import (
    ExpertStateArtifact,
    ExpertStateError,
    ExpertStateManifest,
)
from mesh.runtime.federated_relora_state import (
    FederatedExpertStateError,
    decode_federated_expert_state,
    federated_expert_state_checksum,
)
from mesh.runtime.join_pack import (
    WIRE_KEY_RE,
    BankEntry,
    bank_root_of,
    bank_row_binding,
    encode_bank_keyframe,
)
from mesh.tracker.roots import (
    MerkleRootBook,
    RootIdentity,
    abi_digest,
    expert_leaf,
    require_pinned_abi,
    roster_digest,
)

logger = logging.getLogger(__name__)

# Semantic fingerprint for expert leaves: the FRS2 codec identity.
_EXPERT_SEMANTIC = 2

# The one supported codec, mirrored from the live receiver's refusal at
# mesh/model/federated_relora_async.py:50 + :2671 ("unsupported federated
# ReLoRA state codec"). A literal, not an import: federated_relora_async
# pulls the full model runtime, which a syncer-side replayer must not.
# Codec identity validation is B8's tracker-side mirror of that refusal.
_CODEC = "federated-relora-state-v2"

# B7: settled-identity map, keyed by (wire_key, version). Each entry is
# the identity HISTORY of every artifact installed at that (key, version):
# {manifest.idempotency_key: manifest.payload_sha256}, insertion-ordered
# (the last one is the active install) -- EXACTLY the live receiver's
# `_known` map (async_expert_state.py:999-1006 / :1043) partitioned by the
# (key, version) the idempotency key already names. An entry is NEVER
# truncated: every identity ever installed at a version stays known, so a
# redelivery of an EARLIER equal-version repair (A -> B -> ... -> A again)
# is idempotent, never a rollback to A, however many repairs sit between.
#
# Retention bound. The live receiver's `_known` is unbounded for the life
# of its process and EMPTY after a restart, when a box relies on the
# version/checksum rules alone. The tracker keeps at most SETTLED_WINDOW
# (key, version) entries and evicts ONLY entries strictly BELOW their
# key's installed version, oldest first -- never the entry at the
# installed version. An evicted identity can never re-admit: the version
# rules refuse every patch and keyframe below the installed version
# regardless of history (and the anchor gate skips at/below the anchor),
# so eviction only downgrades a far-back redelivery from "idempotent" to
# a loud stale refusal, exactly what a restarted live box would do with
# its empty `_known`.
SETTLED_WINDOW = 1 << 16

# 5: bank rows carry their schema-10 per-key BINDING (join_pack.
#    bank_row_binding) and restore re-proves binding + code geometry;
#    settled entries are live identities (idempotency_key -> payload
#    sha256) instead of frame-byte digests; restore refuses a checkpoint
#    behind the live slot's identity history.
# 6: settled entries carry the identity STATE (identities are recorded at
#    staging, live :1043): 0 = staged (admitted; decode/prepare refused or
#    pending), 1 = installed, 2 = held by a halt ceiling (known, so a
#    same-identity other-payload conflicts; its replay still installs once
#    the halt lifts); per-key repair_required set and the anchor step
#    joined the checkpoint; every restored identity must be well-formed
#    (the live idempotency-key shape for THIS run/epoch/key/version + a
#    64-hex payload sha).
# 7: a HELD entry carries the FIRST staged manifest (wire dict): its replay
#    is re-evaluated with that manifest (live keeps the first staging
#    decision, :999-1006), so a reframed activation_step / metadata can
#    never cross an active halt or alter the install. Older schemas never
#    load.
CHECKPOINT_SCHEMA = 7

_STAGED = 0
_INSTALLED = 1
_HELD = 2
_IDENTITY_STATES = (_STAGED, _INSTALLED, _HELD)
# Monotonic order of identity states: a held identity may become staged
# or installed, a staged one installed; never the reverse.
_STATE_RANK = {_HELD: 0, _STAGED: 1, _INSTALLED: 2}

# The live idempotency-key shape (async_expert_state.py:116-125):
# run:epoch:wire_key:base:new:update_id[:t<term>].
_IDENTITY_RE = re.compile(
    r"^(?P<run>[^:]+):(?P<epoch>\d+):(?P<key>moe\d+\.expert\d+):"
    r"(?P<base>-?\d+):(?P<new>\d+):(?P<uid>.+?)(?::t(?P<term>\d+))?$"
)
_SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")


class ExpertChainError(RuntimeError):
    """An expert artifact violated the tracker's install contract."""


class ExpertVersionGapError(ExpertChainError):
    """The artifact's base does not extend the installed chain (gap/loss)."""


class ExpertEquivocationError(ExpertChainError):
    """A DIFFERENT artifact arrived for an already-settled (key, version).

    B7: a resubmission with a known identity (idempotency_key) and the same
    payload sha256 is idempotent redelivery (accepted silently); a known
    identity with another payload is the live `identity_conflicts` drop
    (async_expert_state.py:1001-1004, never installed); an unknown
    identity claiming a settled version is a fork of decided history --
    except the live receiver's ONE legal different-payload case, the
    equal-version owner-repair keyframe (async_expert_state.py:1026-1037),
    which still installs.
    """


class ExpertBeyondHaltError(ExpertChainError):
    """An artifact beyond the configured halt ceiling (Phase C compare cut).

    NOT a refusal of decided history: the daemon maps this to a HOLD --
    the segment cursor stays put and the record re-ingests once the halt
    is lifted. Nothing is consumed, nothing is lost; the halt only freezes
    the bank at an exact per-key version (and/or activation step) so it
    can be compared against a fleet checkpoint cut there."""


class ExpertRepairRequiredError(ExpertChainError):
    """A patch arrived while the key's REPAIR-REQUIRED flag is set.

    Live (async_expert_state.py:1007-1010) drops every patch for a key
    whose chain broke (base mismatch, :1011-1017; prepare failure,
    :1339-1348) until a keyframe repairs it (:1040-1042). The tracker
    refuses loudly (counted ``repair_required_drops``), never installs,
    and clears the flag when a keyframe INSTALLS at >= the slot version."""


def _row_binding(key: str, version: int, checksum: str) -> str:
    """The schema-10 per-key row binding (join_pack.bank_row_binding =
    sha256 over runtime ordinal | expert id | version | state checksum,
    federated_relora.py:10407-10427) for THIS wire key."""
    match = WIRE_KEY_RE.fullmatch(str(key))
    if match is None:
        raise ValueError(f"{key!r} is not a wire key")
    return bank_row_binding(
        int(match.group(1)), int(match.group(2)), int(version), str(checksum)
    )


@dataclass
class _ExpertSlot:
    codes: torch.Tensor
    alphas: torch.Tensor
    carry: torch.Tensor
    scale_version: int
    version: int
    checksum: str
    last_restart_version: int
    writer_term: int
    assignment_revision: int
    # The installed artifact's manifest.activation_step (a genesis row:
    # the S0 cut step -- it activated at or before it). Persisted per key
    # as ``activation_steps`` so a boot/adoption cut can be step-coherent.
    scale_rows: tuple[int, int] | None = None
    activation_step: int = 0
    restart_rewarm_steps: int = 0


class ExpertBankApplier:
    """Materializes one expert bank by replaying committed FRS2 artifacts."""

    def __init__(
        self,
        *,
        generation: str,
        run_id: str,
        membership_epoch: int,
        contributor_count: int,
        expected_keys: Iterable[str],
        alpha_count: int,
        carry_count: int,
        lane: str = "expert",
        genesis_bank: Mapping[str, Mapping] | None = None,
        halt_targets: Mapping[str, tuple[int, str]] | None = None,
        halt_step: int = 0,
        code_numel: int | None = None,
        anchor_step: int = 0,
        scale_rows: tuple[int, int] | None = None,
    ) -> None:
        if not generation or not run_id:
            raise ValueError("tracker needs generation and run identities")
        if int(contributor_count) < 0:
            raise ValueError("contributor_count must be non-negative")
        if int(alpha_count) < 1 or int(carry_count) < 0:
            raise ValueError("alpha_count/carry_count geometry is invalid")
        if int(halt_step) < 0:
            raise ValueError("halt_step must be non-negative")
        if int(anchor_step) < 0:
            raise ValueError("anchor_step must be non-negative")
        if int(anchor_step) and not genesis_bank:
            raise ValueError("anchor_step is only meaningful with a genesis bank")
        # Phase C: the committed step the genesis snapshot was cut at (0 =
        # step-0 genesis). The ONLY use: a journaled keyframe that activated
        # at or before it, with the seeded (version, checksum), is the
        # keyframe every box that ran through S0 already installed -- its
        # identity is recorded at the pre-anchor skip (see `apply`).
        self.anchor_step = int(anchor_step)
        # Ingestion horizon (module docstring): max activation_step among
        # artifacts INSTALLED or HELD, from the S0 cut onward.
        self.horizon = int(anchor_step)
        # Live repair-required flags (async_expert_state.py:989): keys whose
        # patch chain broke; patches refuse until a keyframe repairs.
        self._repair_required: set[str] = set()
        self.repair_required_drops = 0
        # Stale-behind artifacts silently skipped (live duplicate /
        # stale_keyframes): counted, never alarmed, never a repair.
        self.stale_skipped = 0
        # Of those, the ones whose settled bucket survived and did NOT hold
        # their identity: a different artifact for superseded history --
        # telemetry only (the decision is eviction-independent).
        self.stale_unknown = 0
        # Seed-matching identities recorded at the pre-anchor skip (every
        # distinct one; > 1 per key is logged).
        self.seed_identities_recorded = 0
        self._seed_identities: dict[str, int] = {}
        if code_numel is not None and int(code_numel) < 1:
            raise ValueError("code_numel must be positive when declared")
        # Live prepare-time geometry (federated_relora.py:8653-8658): the
        # code payload must be consumed EXACTLY -- matrix_count *
        # matrix_numel codes per expert. Declared from the genesis snapshot
        # geometry; a roster-only genesis may leave it None, in which case
        # the FIRST installed artifact pins it (the bank is homogeneous) and
        # every later artifact must match. Never silently accept a length
        # change mid-run.
        self.code_numel: int | None = int(code_numel) if code_numel is not None else None
        self.generation = str(generation)
        self.run_id = str(run_id)
        self.membership_epoch = int(membership_epoch)
        self.contributor_count = int(contributor_count)
        # Live decode expectations (federated_relora_async.py:2705-2707:
        # runtime.matrix_count / runtime.packed_carry_width() /
        # self.world_size). The tracker takes them from the genesis config.
        self.alpha_count = int(alpha_count)
        self.carry_count = int(carry_count)
        # T2 row-scale format of the lane (FRS3: (up rows, down rows)), None
        # for the two-scalar FRS2 lane. Declared by the genesis geometry or
        # adopted from the first seeded row; every decode expects it.
        self.scale_rows = tuple(int(n) for n in scale_rows) if scale_rows else None
        if self.scale_rows is not None and sum(self.scale_rows) != self.alpha_count:
            raise ValueError("scale_rows must sum to alpha_count")
        # "Declared" is tracked apart from `scale_rows is None` (which is also
        # the FRS2 lane): an undeclared lane adopts the format of its FIRST
        # row (seeded, restored or applied) and refuses every later frame of
        # the other format, so a mixed bank can never be stored (T2 review
        # r3 I1). Only the constructor argument or that first row sets it.
        self._scale_format_declared = self.scale_rows is not None
        self.lane = str(lane)
        # #7 expected roster: the exhaustive genesis catalog of expert wire
        # keys. The bank root is only comparable when every expert here has
        # installed state; a subset root is explicitly flagged incomplete.
        self.expected_keys = frozenset(str(k) for k in expected_keys)
        if not self.expected_keys:
            raise ValueError("expected roster must name at least one expert")
        # #11: pin the numeric environment and fingerprint it.
        self.abi_fingerprint = require_pinned_abi()
        self._abi = abi_digest(self.abi_fingerprint)
        self._bank: dict[str, _ExpertSlot] = {}
        # B6: the expected-roster digest binds into the aggregate root
        # header (in addition to the incomplete-root flag): appliers over
        # different rosters never produce comparable roots.
        self.roster_digest = roster_digest(self.expected_keys)
        self._book = MerkleRootBook(header=self.roster_digest)
        # B7: settled-identity map, (wire_key, version) -> the identity
        # HISTORY {idempotency_key: (payload_sha256, state, held_manifest)}
        # of every artifact known at that version (live `_known`), oldest
        # first; state is _STAGED / _INSTALLED / _HELD (the last installed
        # one is the active install); held_manifest is the FIRST staged
        # manifest's wire dict while HELD, else None. See SETTLED_WINDOW.
        self._settled: OrderedDict[
            tuple[str, int], dict[str, tuple[str, int, dict | None]]
        ] = OrderedDict()
        self.idempotent_redeliveries = 0
        # Phase C anchor telemetry: artifacts at/below a seeded slot's
        # version, skipped as already-applied pre-genesis history; and the
        # live-legal equal-version repair keyframes INSTALLED at the anchor
        # (counted only on install -- a held/refused repair never counts,
        # or it would mask the daemon's idle alarm).
        self.pre_anchor_skipped = 0
        self.anchor_repairs = 0
        # Phase C halt ceiling telemetry (held upstream, never consumed).
        self.halt_deferred = 0
        self.halt_step = int(halt_step)
        # Anchors bind (version, checksum) of every seeded slot: the
        # genesis IDENTITY, not just a version number.
        self._anchors: dict[str, tuple[int, str]] = {}
        # Halt targets bind (version, checksum): the exact S1 BYTE state per
        # key. Presence in the map is the ceiling -- a target of version 0
        # (a never-folded expert) is a real ceiling, never "disabled".
        self._halts: dict[str, tuple[int, str]] = {}
        for key, target in dict(halt_targets or {}).items():
            key = str(key)
            if key not in self.expected_keys:
                raise ValueError(
                    f"halt_targets names {key!r} outside the expected roster"
                )
            try:
                version, checksum = target
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"halt target for {key!r} must be (version, checksum)"
                ) from exc
            if int(version) < 0 or not str(checksum):
                raise ValueError(
                    "halt targets need a non-negative version and a checksum"
                )
            self._halts[key] = (int(version), str(checksum))
        self.genesis_root: str = ""
        self._genesis_leaf_inputs: dict[str, tuple] = {}
        if genesis_bank:
            self._install_genesis(genesis_bank)
            # The seeded bank's Level-2 root, BEFORE any apply: checkpoint
            # identity together with the per-key anchors.
            self.genesis_root = self._book.root()
        for key, (ceiling, _checksum) in self._halts.items():
            anchor = self._anchors.get(key)
            if anchor is not None and ceiling < anchor[0]:
                raise ValueError(
                    f"halt version {ceiling} for {key} is below its genesis "
                    f"anchor {anchor[0]}; a halt can never rewind a seeded slot"
                )

    def _install_genesis(self, genesis_bank: Mapping[str, Mapping]) -> None:
        """Seed slots from a committed bank snapshot (Phase C genesis).

        Fail-closed identity: every key must be on the roster; codes are
        flat int8 CPU at ``code_numel``, alphas fp32 at ``alpha_count``,
        carry bf16 at ``carry_count``; the recorded checksum must REPRODUCE
        through the one content hash (a torn/tampered/mis-indexed snapshot
        refuses); and the row's schema-10 BINDING
        (``join_pack.bank_row_binding`` = sha256 over runtime ordinal,
        expert id, version, state checksum -- federated_relora.py:
        10407-10427) must reproduce for THIS wire key, so two valid rows
        swapped between experts refuse. The seeded (version, checksum)
        becomes the key's anchor.
        """
        for key, spec in genesis_bank.items():
            key = str(key)
            if key not in self.expected_keys:
                raise ValueError(
                    f"genesis bank carries {key!r} outside the expected roster"
                )
            slot = self._validate_row(key, spec, origin="genesis bank slot")
            self._bank[key] = slot
            self._anchors[key] = (slot.version, slot.checksum)
            # The seeded leaf INPUTS (metadata only): a generation roll
            # re-mints ``genesis_root`` under the new label from these,
            # so the rolled checkpoint's proof equals what a restart
            # constructed from the same bank under that label computes.
            self._genesis_leaf_inputs[key] = (
                slot.checksum, int(slot.version), int(slot.scale_version),
                int(slot.last_restart_version), int(slot.writer_term),
                int(slot.assignment_revision),
            )
            self._refresh_leaf(key)

    def _genesis_root_under(self, generation: str) -> str:
        """The seeded bank's Level-2 root as ``_install_genesis`` minted it,
        relabeled under ``generation`` (leaf identities are generation-
        scoped). "" without a seeded bank."""
        if not self._genesis_leaf_inputs:
            return ""
        book = MerkleRootBook(header=self.roster_digest)
        for key, (checksum, version, scale_version, last_restart, term, revision) in (
            self._genesis_leaf_inputs.items()
        ):
            identity = RootIdentity(
                generation=str(generation), lane=self.lane, fragment=key,
                cursor=int(version), semantic=_EXPERT_SEMANTIC,
                assignment_revision=int(revision), abi=int(self._abi),
            )
            book.update_leaf(identity.leaf_id(), expert_leaf(
                identity, state_checksum=checksum, version=version,
                scale_version=scale_version, last_restart_version=last_restart,
                writer_term=term,
            ))
        return book.root()

    def _validate_row(
        self, key: str, spec: Mapping, *, origin: str
    ) -> _ExpertSlot:
        """Fail-closed row proof shared by genesis seeding and checkpoint
        restore (the two paths that install rows WITHOUT an artifact):
        wire-key binding for THIS key, CPU tensors at the lane geometry
        (codes at ``code_numel``, alphas at ``alpha_count``, carry at
        ``carry_count``), non-negative metadata, and the recorded checksum
        reproduced through the ONE content hash. Raises ValueError."""
        try:
            codes = spec["codes"]
            alphas = spec["alphas"]
            carry = spec["carry"]
            scale_version = int(spec["scale_version"])
            version = int(spec["version"])
            checksum = str(spec["checksum"])
            binding = str(spec["binding"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"{origin} {key!r} is malformed: {exc}") from exc
        try:
            expected_binding = _row_binding(key, version, checksum)
        except ValueError as exc:
            raise ValueError(f"{origin} key {key!r} is not a wire key") from exc
        if binding != expected_binding:
            raise ValueError(
                f"{origin} {key!r} binding does not reproduce for this expert "
                "identity (row swapped between wire keys, or metadata from "
                "another snapshot)"
            )
        row_scale_rows = tuple(int(n) for n in spec["scale_rows"]) if spec.get("scale_rows") else None
        if not self._scale_format_declared and not self._bank:
            # Adopt the format from the first row of an undeclared lane
            # (FRS2 rows adopt the two-scalar format explicitly).
            if row_scale_rows is not None and sum(row_scale_rows) != self.alpha_count:
                raise ValueError(f"{origin} {key!r} scale_rows do not sum to alpha_count")
            self.scale_rows = row_scale_rows
            self._scale_format_declared = True
        if row_scale_rows != self.scale_rows:
            raise ValueError(
                f"{origin} {key!r} scale format {row_scale_rows} differs from the "
                f"lane's {self.scale_rows} (one scale format per generation)"
            )
        for name, tensor in (("codes", codes), ("alphas", alphas), ("carry", carry)):
            if not isinstance(tensor, torch.Tensor) or tensor.device.type != "cpu":
                raise ValueError(f"{origin} {key!r} {name} must be a CPU tensor")
        codes = codes.detach().to(torch.int8).reshape(-1).clone()
        alphas = alphas.detach().to(torch.float32).reshape(-1).clone()
        carry = carry.detach().to(torch.bfloat16).reshape(-1).clone()
        if int(codes.numel()) < 1:
            # Never pin (or accept) an empty code payload -- a forged
            # checkpoint declaring code_numel=0 must not seed zero.
            raise ValueError(f"{origin} {key!r} carries an empty code payload")
        self._check_code_numel(key, int(codes.numel()))
        if int(alphas.numel()) != self.alpha_count:
            raise ValueError(
                f"{origin} {key!r} has {int(alphas.numel())} alphas, the lane "
                f"expects {self.alpha_count}"
            )
        if int(carry.numel()) != self.carry_count:
            raise ValueError(
                f"{origin} {key!r} has {int(carry.numel())} carry values, the "
                f"lane expects {self.carry_count}"
            )
        if version < 0 or scale_version < 0:
            raise ValueError(f"{origin} {key!r} versions must be >= 0")
        try:
            actual = federated_expert_state_checksum(
                codes, alphas, carry, scale_version=scale_version,
                scale_rows=row_scale_rows,
            )
        except FederatedExpertStateError as exc:
            raise ValueError(f"{origin} {key!r} content is invalid: {exc}") from exc
        if actual != checksum:
            raise ValueError(
                f"{origin} {key!r} content does not reproduce its recorded "
                f"checksum ({actual[:12]} != {checksum[:12]})"
            )
        slot = _ExpertSlot(
            codes=codes,
            scale_rows=row_scale_rows,
            alphas=alphas,
            carry=carry,
            scale_version=scale_version,
            version=version,
            checksum=checksum,
            last_restart_version=int(spec.get("last_restart_version", 0)),
            restart_rewarm_steps=int(spec.get("restart_rewarm_steps", 0)),
            writer_term=int(spec.get("writer_term", 0)),
            assignment_revision=int(spec.get("assignment_revision", 0)),
            # A genesis row activated at or before the S0 cut (its exact
            # step is not in the snapshot); a restored row carries its own.
            activation_step=int(spec.get("activation_step", self.anchor_step)),
        )
        if (
            slot.last_restart_version < 0
            or slot.restart_rewarm_steps < 0
            or slot.writer_term < 0
            or slot.assignment_revision < 0
            or slot.activation_step < 0
        ):
            raise ValueError(f"{origin} {key!r} metadata must be non-negative")
        return slot

    def _check_code_numel(self, key: str, numel: int) -> None:
        """Live prepare-time geometry (federated_relora.py:8653-8658): the
        code payload is consumed EXACTLY. Pinned by declaration or by the
        first installed row; every later row must match."""
        if self.code_numel is None:
            if numel < 1:
                raise ValueError(f"expert {key} carries an empty code payload")
            self.code_numel = int(numel)
            return
        if int(numel) != self.code_numel:
            raise ValueError(
                f"expert {key} code payload has {numel} codes, the lane "
                f"expects {self.code_numel} (matrix_count x matrix_numel); "
                "the live install refuses this ('code payload was not "
                "consumed exactly')"
            )

    # ------------------------------------------------------------- install --
    def apply(self, artifact: ExpertStateArtifact | bytes) -> str:
        """Install one artifact; returns the expert wire key. Loud on any
        version gap, checksum mismatch, or stale delivery -- never skips.
        A redelivery of an installed artifact's IDENTITY (idempotency_key +
        payload sha256, the live `_known` law) is accepted silently (B7
        idempotency) whatever bytes frame it; a DIFFERENT artifact claiming
        a settled (key, version) raises ExpertEquivocationError unless it
        is the live receiver's legal equal-version repair keyframe."""
        if isinstance(artifact, (bytes, bytearray, memoryview)):
            try:
                artifact = ExpertStateArtifact.from_bytes(bytes(artifact))
            except ExpertStateError as exc:
                raise ExpertChainError(f"malformed expert artifact: {exc}") from exc
        manifest = artifact.manifest
        if manifest.run_id != self.run_id:
            raise ExpertChainError(
                f"artifact run {manifest.run_id!r} != tracker run "
                f"{self.run_id!r}"
            )
        if int(manifest.membership_epoch) != self.membership_epoch:
            raise ExpertChainError(
                f"artifact membership epoch {manifest.membership_epoch} != "
                f"tracker epoch {self.membership_epoch}"
            )
        # Live codec fence (federated_relora_async.py:2671).
        if manifest.codec != _CODEC:
            raise ExpertChainError(
                f"unsupported federated ReLoRA state codec {manifest.codec!r}"
            )
        key = manifest.key.wire_key
        # Live roster fence (async_expert_state.py:997-998: "artifact
        # targets unknown expert").
        if key not in self.expected_keys:
            raise ExpertChainError(
                f"artifact targets expert {key} outside the expected roster"
            )
        slot = self._bank.get(key)
        new_version = int(manifest.new_version)
        # B7 identity FIRST -- the live receiver's `_known` law verbatim
        # (async_expert_state.py:999-1006): identity = idempotency_key,
        # bound to payload_sha256. A known identity with the same payload
        # digest is a duplicate of ANY artifact ever installed at this
        # (key, version) -- including an EARLIER equal-version repair
        # superseded since -- and changes nothing, whatever bytes framed it
        # (a noncanonical JSON reframing is the same artifact). A known
        # identity with a DIFFERENT payload digest is live's
        # `identity_conflicts` (:1001-1004): first writer wins, the second
        # encode is dropped and never installed -- the tracker refuses it
        # loudly (a journal carrying two payloads under one identity is a
        # decided-history fork), same outcome, louder. Checked before the
        # anchor and halt gates so a redelivered pre-anchor repair or a
        # redelivered at-target install can never be re-classified.
        identity = manifest.idempotency_key
        payload_digest = manifest.payload_sha256
        history = self._settled.get((key, new_version))
        known_entry = history.get(identity) if history is not None else None
        if known_entry is not None:
            known, state, held_manifest = known_entry
            if known != payload_digest:
                raise ExpertEquivocationError(
                    f"expert {key} identity conflict at v{new_version}: "
                    f"identity {identity!r} is known with payload "
                    f"{known[:12]}, this delivery carries {payload_digest[:12]} "
                    "(live drops it as identity_conflicts; never installed)"
                )
            if state != _HELD:
                # Installed, or staged then refused at decode/prepare: live's
                # `_known` duplicate either way -- silently dropped.
                self.idempotent_redeliveries += 1
                return key
            # A HELD identity (recorded before the halt decision so a
            # same-identity other-payload conflicts, exactly as live's
            # `_known` records an activation-delayed artifact at :1043):
            # its replay goes through the gates again and INSTALLS once
            # the halt has lifted (or holds again) -- never a duplicate,
            # never twice. Live keeps the FIRST staging decision
            # (:999-1006), so the gates are re-evaluated with the RECORDED
            # manifest and the replayed (byte-identical) payload: a
            # reframed activation_step / metadata can never cross an
            # active halt or alter what installs (Review r7 #2).
            if held_manifest is not None:
                try:
                    manifest = ExpertStateManifest.from_wire_dict(held_manifest)
                    artifact = ExpertStateArtifact(manifest=manifest, payload=artifact.payload)
                except ExpertStateError as exc:
                    raise ExpertChainError(
                        f"held manifest for {identity!r} is unusable: {exc}"
                    ) from exc
                new_version = int(manifest.new_version)
        repair_at_anchor = False
        anchor = self._anchors.get(key)
        if anchor is not None and new_version <= anchor[0]:
            # Phase C anchor: pre-genesis history the S0 snapshot already
            # holds. The ONE live-legal exception at the anchor version
            # is the owner repair keyframe whose checksum differs from the
            # ACTIVE state (async_expert_state.py:1026-1037) -- a box
            # resumed from S0 would install it, so the tracker does too.
            # Counted as a repair only once it actually INSTALLS below.
            repair_at_anchor = (
                new_version == anchor[0]
                and manifest.kind == "keyframe"
                and slot is not None
                and manifest.new_checksum != slot.checksum
            )
            if not repair_at_anchor:
                self.pre_anchor_skipped += 1
                if (
                    self.anchor_step
                    and new_version == anchor[0]
                    and manifest.kind == "keyframe"
                    and manifest.new_checksum == anchor[1]
                    and int(manifest.activation_step) <= self.anchor_step
                ):
                    # The keyframe that PRODUCED the seeded state: version
                    # AND checksum equal the anchor AND it activated at or
                    # before the S0 commit step (live never installs
                    # before activation_step, :1410-1425, so nothing
                    # activating later can be inside the S0 bytes). It was
                    # observed on the wire (journaled), never synthesized.
                    # Every box that ran through S0 installed it and holds
                    # its identity in `_known` (:1043); the PRODUCER moved
                    # past it with the repair B. Recorded so its later
                    # redelivery is a duplicate here -- the producer's
                    # state B -- never a second repair back to A. A
                    # keyframe with the seed's bytes but a LATER activation
                    # (an unrelated identity D published after S0) is NOT
                    # recorded: D is new producer output, and after B both
                    # live box kinds install it as a repair (checksum
                    # differs from the active B), so the tracker does too.
                    #
                    # LIVE_CONSUMER_DIVERGENCE: seed keyframe A (activated
                    # <= S0) journaled; anchor repair B installs; A is
                    # redelivered. Continuous box: A in `_known` ->
                    # duplicate -> stays at B (== producer). Box RESUMED
                    # from S0: `_known` empty; :1018-1024 dropped A as a
                    # duplicate-of-active BEFORE :1043 recorded it, so on
                    # redelivery A is unknown, version == active, checksum
                    # != B -> equal-version repair root -> the box returns
                    # to A while the producer is at B. The tracker follows
                    # the producer (stays at B).
                    #
                    # Matching is by (version, checksum, activation <=
                    # S0), which is NOT unique: several distinct identities
                    # can carry the seed's bytes before the cut (Review r5
                    # #8). ALL of them are recorded -- any of them
                    # redelivered is a duplicate of the seed -- and a count
                    # > 1 per key is logged. LIVE_CONSUMER_DIVERGENCE: for
                    # a second such identity D live (any box kind) dropped
                    # D as stale-of-active without recording it, so after B
                    # a redelivered D returns that box to A's bytes while
                    # the producer is at B; the tracker stays at B.
                    self._record_identity(
                        key, new_version, identity, payload_digest, state=_INSTALLED
                    )
                    self.seed_identities_recorded += 1
                    count = self._seed_identities.get(key, 0) + 1
                    self._seed_identities[key] = count
                    if count > 1:
                        logger.info(
                            "tracker expert %s: %d distinct seed-matching "
                            "identities recorded at the anchor skip",
                            key, count,
                        )
                return key
        # Phase C halt ceilings: held upstream, never consumed. Checked
        # BEFORE the B7 window so a held record leaves no trace. The
        # target binds (version, checksum) -- the exact S1 BYTE state:
        # anything ABOVE the target version holds; at the target version,
        # once the slot IS the target, any artifact that would change its
        # content (an equal-version repair with another checksum) holds
        # too, or the frozen bank would drift while "at halt". Artifacts
        # that move a below-target slot toward/onto the target still
        # apply. A version-0 target is a real ceiling.
        target = self._halts.get(key)
        if target is not None:
            target_version, target_checksum = target
            at_target = (
                slot is not None
                and slot.version == target_version
                and slot.checksum == target_checksum
            )
            if new_version > target_version or (
                new_version == target_version
                and at_target
                and manifest.new_checksum != target_checksum
            ):
                self._hold(key, new_version, identity, payload_digest, manifest)
                raise ExpertBeyondHaltError(
                    f"expert {key} v{new_version}/{manifest.new_checksum[:12]} "
                    f"is beyond the halt target v{target_version}/"
                    f"{target_checksum[:12]}; held for a later pass"
                )
        if self.halt_step and int(manifest.activation_step) > self.halt_step:
            self._hold(key, new_version, identity, payload_digest, manifest)
            raise ExpertBeyondHaltError(
                f"expert {key} v{new_version} activates at step "
                f"{manifest.activation_step}, beyond the halt step "
                f"{self.halt_step}; held for a later pass"
            )
        if slot is not None and new_version < slot.version:
            # STALE-BEHIND (patch or keyframe; Review r5 / Review r5 M4): an
            # artifact behind the installed version is live's duplicate
            # (continuous box, :1000-1006) or `stale_keyframes` drop
            # (:1018-1024) -- silently skipped, counted, never a repair,
            # and decided here INDEPENDENTLY of whether its settled bucket
            # survived SETTLED_WINDOW eviction. A surviving bucket that does
            # not hold this identity means a DIFFERENT artifact for
            # superseded history: telemetry (`stale_unknown`), no alarm --
            # it can install nowhere and the producer never repairs for it.
            #
            # LIVE_CONSUMER_DIVERGENCE: patch P(v_k -> v_k+1) installed
            # long ago is redelivered. Continuous box: P in `_known` ->
            # duplicate -> keeps applying the producer's later patches
            # (== the producer). Box RESUMED from a checkpoint: `_known`
            # empty, so it reprocesses P as a base mismatch (:1011-1017)
            # -> repair_required -> drops the producer's later patches
            # until an owner keyframe that nothing requests. The tracker
            # follows the CONTINUOUS box here (Review r5 adjudication).
            self.stale_skipped += 1
            if history is not None:
                self.stale_unknown += 1
            return key
        if (
            slot is not None
            and new_version == slot.version
            and manifest.kind == "keyframe"
            and manifest.new_checksum == slot.checksum
        ):
            # An unknown-identity keyframe AT the installed version whose
            # checksum EQUALS the active state: live's exact-duplicate
            # `stale_keyframes` drop (:1018-1024) -- silent, counted, never
            # a repair, never an install, never a clear (Review r7 #1). A
            # DIFFERENT checksum here is the equal-version repair root
            # (installs below); a PATCH here is the B7 fork (refused).
            self.stale_skipped += 1
            if history is not None:
                self.stale_unknown += 1
            return key
        # B7 retry-vs-equivocation gate, keyed by (key, version): an
        # UNKNOWN identity claiming a SETTLED version (one with an
        # installed identity; staged-only identities never settle a
        # version) is a fork (ExpertEquivocationError), with ONE
        # live-legal exception: the equal-version owner-repair keyframe
        # whose checksum differs from the ACTIVE state
        # (async_expert_state.py:1026-1037) falls through to the normal
        # sequencing below and installs.
        if history is not None and any(
            state == _INSTALLED for _d, state, _m in history.values()
        ):
            repair = (
                manifest.kind == "keyframe"
                and slot is not None
                and new_version == slot.version
                and manifest.new_checksum != slot.checksum
            )
            if not repair:
                raise ExpertEquivocationError(
                    f"expert {key} equivocation at v{manifest.new_version}: "
                    "a DIFFERENT artifact arrived for a settled version "
                    "(decided-history fork)"
                )
        # #7/B8 authority ordering: membership epoch is pinned equal above;
        # within it the (writer_term, assignment_revision) B5 pair orders
        # lexicographically -- the FULL live tuple (membership epoch,
        # writer_term, assignment_revision, version; version rules follow
        # below). writer_term below the slot's term is the zombie-owner
        # fence (async_expert_state.py:74-81: "Receivers drop frames whose
        # term is BELOW the slot's current term"); an equal term with a
        # LOWER assignment revision is a stale-assignment writer and
        # refuses the same way.
        if slot is not None and (
            int(manifest.writer_term),
            int(manifest.assignment_revision),
        ) < (slot.writer_term, slot.assignment_revision):
            raise ExpertChainError(
                f"zombie-owner artifact for {key}: authority "
                f"(term {manifest.writer_term}, revision "
                f"{manifest.assignment_revision}) < slot "
                f"(term {slot.writer_term}, revision "
                f"{slot.assignment_revision})"
            )
        if manifest.kind == "patch":
            if slot is None:
                raise ExpertVersionGapError(
                    f"patch for {key} with no installed base; a keyframe "
                    "must root the chain"
                )
            if int(manifest.new_version) == slot.version:
                # An unknown-identity PATCH at the installed version is the
                # B7 fork (module docstring) -- reachable whenever the
                # (key, version) history is gone (SETTLED_WINDOW eviction,
                # a run-id roll): refuse loudly, never a silent skip.
                raise ExpertEquivocationError(
                    f"expert {key} equivocation at v{manifest.new_version}: "
                    "an unknown patch identity claims the installed version "
                    "(decided-history fork)"
                )
            if int(manifest.new_version) < slot.version:
                # Unreachable in practice (behind was skipped above):
                # belt-and-braces silent skip.
                self.stale_skipped += 1
                return key
            if key in self._repair_required:
                # Live :1007-1010: while repair is required every patch is
                # dropped (no identity recorded) until a keyframe repairs.
                self.repair_required_drops += 1
                raise ExpertRepairRequiredError(
                    f"patch for {key} v{manifest.new_version} refused: the "
                    "chain broke earlier and repair is required; only an "
                    "installed keyframe for this key can clear it"
                )
            if history is not None and any(
                st == _HELD and ident != identity
                for ident, (_d, st, _m) in history.items()
            ):
                # A HELD artifact RESERVES live's staged tail (:1045: the
                # tail advances at staging, before activation): a
                # DIFFERENT patch for the same target version has a base
                # behind that tail -> live's base mismatch ->
                # `_invalidate_patch_tail` + repair_required (which also
                # discards the held one; its later replay drops the same
                # way here). Review r7 #2.
                self._repair_required.add(key)
                raise ExpertVersionGapError(
                    f"patch for {key} v{manifest.new_version} arrives while "
                    "another artifact is HELD at that version: the staged tail "
                    "is reserved, so this base is a mismatch; repair now required"
                )
            if (
                int(manifest.base_version) != slot.version
                or manifest.base_checksum != slot.checksum
            ):
                # FORWARD gap: the live receiver's applicability fence
                # (async_expert_state.py:1011-1017: base version AND base
                # checksum must equal the tail; the tracker installs
                # immediately, so tail == active). An unknown identity
                # ahead of the slot whose base is not the slot is a lost or
                # forged link on EVERY live box -- continuous and resumed
                # alike run `_invalidate_patch_tail` and set
                # repair_required, so following patches drop until a
                # keyframe repairs. Loud, and the flag is set as live does.
                self._repair_required.add(key)
                raise ExpertVersionGapError(
                    f"patch for {key} does not extend the installed chain: "
                    f"base v{manifest.base_version}/{manifest.base_checksum[:12]} "
                    f"vs installed v{slot.version}/{slot.checksum[:12]}; repair "
                    "now required"
                )
            old_codes = slot.codes
            expected_base = slot.version
        elif manifest.kind == "keyframe":
            if int(manifest.base_version) != -1:
                raise ExpertChainError("keyframes must use base version -1")
            if slot is not None and int(manifest.new_version) < slot.version:
                # Unreachable in practice (behind was skipped above):
                # belt-and-braces silent skip.
                self.stale_skipped += 1
                return key
            if slot is not None and (
                int(manifest.new_version) == slot.version
                and manifest.new_checksum == slot.checksum
            ):
                # The LIVE stale predicate's other half
                # (async_expert_state.py:1018-1024): an exact duplicate of
                # the active state. (Post-anchor the B7 equivocation gate
                # above already catches an unknown identity here; this is
                # the belt-and-braces refusal.) An EQUAL-version keyframe
                # whose checksum DIFFERS is accepted below as an owner
                # repair root (async_expert_state.py:1026-1037) --
                # rejecting it "as stale" by version alone would pin the
                # wrong base forever. Last-writer-wins in A0 (the journal
                # head catalog is the eventual authority; see module
                # docstring).
                raise ExpertChainError(
                    f"stale keyframe for {key}: v{manifest.new_version} is "
                    f"behind or duplicates installed "
                    f"v{slot.version}/{slot.checksum[:12]}"
                )
            # A keyframe decodes against zeros internally; old codes only
            # supply the device.
            old_codes = (
                slot.codes if slot is not None else torch.empty(0, dtype=torch.int8)
            )
            expected_base = -1
        else:  # pragma: no cover - manifest validation already refuses
            raise ExpertChainError(
                f"unsupported artifact kind {manifest.kind!r}"
            )
        # STAGING POINT -- live records `_known[identity]` here
        # (async_expert_state.py:1043), after the sequencing gates admitted
        # the artifact and BEFORE decode + the prepare-time laws. Recorded
        # as staged (not installed): a prepare-time refusal below leaves
        # the identity known, so a later reuse of it with another payload
        # is an identity conflict on both sides, never an install.
        self._record_identity(key, new_version, identity, payload_digest, state=_STAGED)
        try:
            decoded = decode_federated_expert_state(
                artifact.payload,
                old_codes,
                expected_kind=manifest.kind,
                expected_base_version=expected_base,
                expected_new_version=int(manifest.new_version),
                expected_state_checksum=manifest.new_checksum,
                # The live receiver's geometry expectations
                # (federated_relora_async.py:2705-2707).
                expected_alpha_count=self.alpha_count,
                expected_scale_rows=self.scale_rows,
                expected_carry_count=self.carry_count,
                expected_contributor_count=self.contributor_count,
            )
        except Exception as exc:  # noqa: BLE001 - ANY decode failure of journaled bytes
            # Live decodes inside prepare; a failure there -- the codec's
            # own FederatedExpertStateError OR anything the inner ternary
            # deserializer raises (Review r5 #1) -- is a prepare failure:
            # `_invalidate_patch_tail` + repair_required
            # (async_expert_state.py:1339-1348). The identity stays known
            # (staged), so a replay is live's duplicate, never a re-decode.
            self._repair_required.add(key)
            raise ExpertChainError(
                f"expert state decode failed for {key}: {exc!r}; repair now "
                "required"
            ) from exc
        # One scale format per generation: adopt it from the FIRST frame an
        # undeclared empty lane applies, then compare every frame against the
        # lane's format -- None (FRS2) included -- so a keyframe of the other
        # format can never be stored beside the lane's rows (T2 review r3 I1;
        # a live box always decodes with its declared runtime.scale_rows).
        if not self._scale_format_declared and not self._bank:
            if decoded.scale_rows is not None and sum(decoded.scale_rows) != self.alpha_count:
                self._repair_required.add(key)
                raise ExpertChainError(
                    f"expert {key} scale_rows {decoded.scale_rows} do not sum to the "
                    f"lane's alpha_count {self.alpha_count}"
                )
            self.scale_rows = decoded.scale_rows
            self._scale_format_declared = True
        if decoded.scale_rows != self.scale_rows:
            self._repair_required.add(key)
            raise ExpertChainError(
                f"expert {key} scale format {decoded.scale_rows} differs from the "
                f"lane's {self.scale_rows} (one scale format per generation); "
                "repair now required"
            )
        # Live PREPARE-TIME validation, mirrored from
        # federated_relora.py:8653-8658 (code payload consumed exactly) and
        # :8735-8804 (version/scale progression; the async install calls
        # prepare_code_install with advance_versions=True and
        # allow_version_jump = (kind == "keyframe"), federated_relora_async
        # .py:2749-2756):
        #   patch     -> new_version == installed + 1 exactly, and
        #                installed.scale <= scale <= installed.scale + 1;
        #   keyframe  -> new_version >= installed (already fenced above),
        #                scale >= installed.scale.
        # The decoder proves the checksum; these are the install-side laws
        # a live box refuses BEFORE mutating its bank, so the tracker must
        # refuse them too or it materializes states no consumer holds.
        # A prepare-time refusal is live's prepare FAILURE
        # (async_expert_state.py:1339-1348): the identity stays known (it
        # was recorded at staging above) and the key needs repair.
        try:
            self._check_code_numel(key, int(decoded.codes.numel()))
        except ValueError as exc:
            self._repair_required.add(key)
            raise ExpertChainError(f"{exc}; repair now required") from exc
        decoded_scale = int(decoded.scale_version)
        if slot is not None:
            if manifest.kind == "patch":
                if new_version != slot.version + 1:
                    self._repair_required.add(key)
                    raise ExpertChainError(
                        f"base version jump for {key}: patch v{new_version} "
                        f"over installed v{slot.version} (live expects "
                        f"exactly v{slot.version + 1}); repair now required"
                    )
                if not (slot.scale_version <= decoded_scale <= slot.scale_version + 1):
                    self._repair_required.add(key)
                    raise ExpertChainError(
                        f"scale version jump for {key}: patch scale "
                        f"{decoded_scale} over installed scale "
                        f"{slot.scale_version} (live allows only +0/+1); "
                        "repair now required"
                    )
            elif decoded_scale < slot.scale_version:
                self._repair_required.add(key)
                raise ExpertChainError(
                    f"scale version jump for {key}: keyframe scale "
                    f"{decoded_scale} < installed scale {slot.scale_version} "
                    "(live refuses a scale regression); repair now required"
                )
        # last_restart_version is durable protocol state (§2): the watermark
        # only advances.
        watermark = max(
            slot.last_restart_version if slot is not None else 0,
            int(manifest.last_restart_version),
        )
        self._bank[key] = _ExpertSlot(
            codes=decoded.codes,
            scale_rows=decoded.scale_rows,
            alphas=decoded.alphas,
            carry=decoded.carry,
            scale_version=int(decoded.scale_version),
            version=int(manifest.new_version),
            checksum=decoded.state_checksum,
            last_restart_version=watermark,
            restart_rewarm_steps=(slot.restart_rewarm_steps
                if slot is not None and slot.last_restart_version > manifest.last_restart_version
                else manifest.restart_rewarm_steps),
            writer_term=int(manifest.writer_term),
            assignment_revision=int(manifest.assignment_revision),
            activation_step=int(manifest.activation_step),
        )
        if repair_at_anchor:
            self.anchor_repairs += 1
        if manifest.kind == "keyframe":
            # Live :1040-1042: an admitted keyframe repairs the chain.
            self._repair_required.discard(key)
        # B7: the staged identity is now INSTALLED at this (key, version)
        # (a repair keyframe supersedes the active state, last-writer-wins,
        # but the earlier identity stays known so its redelivery is
        # idempotent, never a rollback).
        self._record_identity(key, new_version, identity, payload_digest, state=_INSTALLED)
        # Horizon: an INSTALLED artifact is proven ingested.
        self.horizon = max(self.horizon, int(manifest.activation_step))
        self._refresh_leaf(key)
        return key

    def _hold(self, key: str, version: int, identity: str, digest: str, manifest) -> None:
        """A halt ceiling holds this artifact: record its identity as HELD
        BEFORE the hold (live's `_known` records an activation-delayed
        artifact at staging, :1043, so a same-identity other-payload in
        the same batch conflicts instead of installing -- Review r5 #1),
        and advance the horizon (held-by-halt is proven ingested)."""
        self.halt_deferred += 1
        self._record_identity(
            key, version, identity, digest, state=_HELD,
            held_manifest=manifest.to_wire_dict(),
        )
        self.horizon = max(self.horizon, int(manifest.activation_step))

    def _record_identity(
        self,
        key: str,
        version: int,
        identity: str,
        payload_digest: str,
        *,
        state: int,
        held_manifest: dict | None = None,
    ) -> None:
        """Record one live identity in the (key, version) history (never
        truncated; the state only ever advances HELD -> STAGED ->
        INSTALLED, and the held manifest is kept only while HELD -- the
        FIRST one recorded wins) and apply the SETTLED_WINDOW retention
        rule: evict only entries strictly below their key's installed
        version, oldest first -- an entry at the installed version is
        never evicted."""
        entry = (key, int(version))
        history = self._settled.get(entry)
        if history is None:
            history = {}
            self._settled[entry] = history
        previous = history.get(str(identity))
        if previous is not None and _STATE_RANK[previous[1]] > _STATE_RANK[state]:
            state = previous[1]
        if state == _HELD:
            if previous is not None and previous[2] is not None:
                held_manifest = previous[2]  # the first staging decision
        else:
            held_manifest = None
        history[str(identity)] = (str(payload_digest), int(state), held_manifest)
        self._settled.move_to_end(entry)
        if len(self._settled) <= SETTLED_WINDOW:
            return
        installed = {k: slot.version for k, slot in self._bank.items()}
        evictable = [
            old for old in self._settled
            if old[1] < installed.get(old[0], -1)
        ]
        for old in evictable:
            if len(self._settled) <= SETTLED_WINDOW:
                break
            del self._settled[old]

    # ------------------------------------------------------------- reading --
    def version(self, key: str) -> int:
        return self._bank[key].version

    def checksum(self, key: str) -> str:
        return self._bank[key].checksum

    def last_restart_version(self, key: str) -> int:
        return self._bank[key].last_restart_version

    def writer_term(self, key: str) -> int:
        return self._bank[key].writer_term

    def assignment_revision(self, key: str) -> int:
        return self._bank[key].assignment_revision

    def keys(self) -> tuple[str, ...]:
        return tuple(sorted(self._bank))

    def versions(self) -> dict[str, int]:
        """Installed version per expert (the per-key cursor)."""
        return {key: slot.version for key, slot in self._bank.items()}

    def anchors(self) -> dict[str, int]:
        """Per-key mid-run genesis anchor VERSIONS (empty = step-0 genesis)."""
        return {key: version for key, (version, _c) in self._anchors.items()}

    def anchor_targets(self) -> dict[str, tuple[int, str]]:
        """Per-key seeded (version, checksum) -- the genesis identity."""
        return dict(self._anchors)

    def halts(self) -> dict[str, int]:
        """Per-key halt version ceilings (empty = no version compare cut)."""
        return {key: version for key, (version, _c) in self._halts.items()}

    def repair_required(self) -> tuple[str, ...]:
        """Keys whose patch chain broke and await a keyframe repair."""
        return tuple(sorted(self._repair_required))

    def activation_steps(self) -> dict[str, int]:
        """Per key: the installed artifact's activation_step (a genesis
        row: the S0 cut step). The boot/adoption cut reads this as
        ``expert.activation_steps``."""
        return {key: int(slot.activation_step) for key, slot in self._bank.items()}

    def activation_step_max(self) -> int:
        """The newest installed activation step: a halt_step cut must be
        chosen at or above it (halt_step never rewinds installed rows)."""
        return max((int(s.activation_step) for s in self._bank.values()), default=0)

    def _validate_identity(
        self, key: str, version: int, identity: str, digest: str
    ) -> None:
        """A restored identity must be the live idempotency-key shape for
        THIS run / epoch / key / version with a 64-hex payload sha -- an
        arbitrary string can never pad a history (Review r3 #3)."""
        match = _IDENTITY_RE.fullmatch(str(identity))
        if match is None:
            raise ValueError(f"identity {identity!r} is not an idempotency key")
        if (
            match.group("run") != self.run_id
            or int(match.group("epoch")) != self.membership_epoch
            or match.group("key") != key
            or int(match.group("new")) != int(version)
        ):
            raise ValueError(
                f"identity {identity!r} does not name run {self.run_id!r} / "
                f"epoch {self.membership_epoch} / {key} v{version}"
            )
        base = int(match.group("base"))
        if base not in (-1, int(version) - 1):
            # Shape: a keyframe identity carries base -1, a patch identity
            # base new-1 (live's prepare law); anything else is padding.
            raise ValueError(
                f"identity {identity!r} base {base} is neither a keyframe (-1) "
                f"nor the patch base v{int(version) - 1}"
            )
        if not _SHA256_HEX_RE.fullmatch(str(digest)):
            raise ValueError(f"identity {identity!r} payload digest is malformed")

    @staticmethod
    def _is_keyframe_identity(identity: str) -> bool:
        match = _IDENTITY_RE.fullmatch(str(identity))
        return match is not None and int(match.group("base")) == -1

    def halt_targets(self) -> dict[str, tuple[int, str]]:
        """Per-key halt (version, checksum) targets -- the S1 byte state."""
        return dict(self._halts)

    def held_at_or_below(self, step: int) -> dict[str, list[tuple[int, int]]]:
        """Per key, the (version, activation_step) of every identity HELD
        by a halt ceiling whose recorded manifest activated at or before
        ``step`` -- artifacts a step-``step`` cut should have installed but
        did not (a version-target hold, or a hold from an earlier, lower
        ceiling). Empty when every held artifact activated after ``step``."""
        out: dict[str, list[tuple[int, int]]] = {}
        for (key, version), history in self._settled.items():
            for _identity, (_digest, state, held) in history.items():
                if state != _HELD or not isinstance(held, Mapping):
                    continue
                activation = int(held.get("activation_step", 0) or 0)
                if activation <= int(step):
                    out.setdefault(key, []).append((int(version), activation))
        return out

    def lift_halt_step(self) -> int:
        """Clear the activation-step halt ceiling in place and return the
        ceiling lifted (0 when none was set). ``halt_step`` is a runtime
        lever, never checkpoint identity (module docstring); the daemon's
        generation-roll resume lifts it after replaying the old run to
        the cut. The per-key version targets (``halt_targets``) are a
        different lever and are left untouched -- a roll refuses them
        up front."""
        lifted = int(self.halt_step)
        self.halt_step = 0
        return lifted

    def at_halt(self) -> bool:
        """True iff a version cut is configured and EVERY halted key's
        installed state equals its (version, checksum) target -- the
        content-aware "frozen at S1" condition."""
        if not self._halts:
            return False
        for key, (version, checksum) in self._halts.items():
            slot = self._bank.get(key)
            if slot is None or slot.version != version or slot.checksum != checksum:
                return False
        return True

    def missing_keys(self) -> tuple[str, ...]:
        """Roster experts with no installed state yet (#7)."""
        return tuple(sorted(self.expected_keys.difference(self._bank)))

    def is_complete(self) -> bool:
        return not self.missing_keys()

    def bank_entries(self) -> dict[str, BankEntry]:
        """The materialized bank as pack keyframes (join_pack framing)."""
        entries: dict[str, BankEntry] = {}
        for key in sorted(self._bank):
            slot = self._bank[key]
            entries[key] = encode_bank_keyframe(
                slot.codes,
                slot.alphas,
                slot.carry,
                base_version=slot.version,
                scale_version=slot.scale_version,
                scale_rows=slot.scale_rows,
                contributor_count=self.contributor_count,
            )
        return entries

    def _flag_incomplete(self, root: str) -> str:
        """#7: a root over a subset is structurally distinct -- it can never
        compare equal to a complete bank root by accident."""
        missing = self.missing_keys()
        if missing:
            return f"incomplete:{len(missing)}:{root}"
        return root

    def bank_root(self) -> str:
        return self._flag_incomplete(bank_root_of(self.bank_entries()))

    # -------------------------------------------------------------- roots ---
    def _identity(self, key: str) -> RootIdentity:
        slot = self._bank[key]
        return RootIdentity(
            generation=self.generation,
            lane=self.lane,
            fragment=key,
            cursor=int(slot.version),
            semantic=_EXPERT_SEMANTIC,
            assignment_revision=int(slot.assignment_revision),
            abi=int(self._abi),
        )

    def _refresh_leaf(self, key: str) -> bytes:
        slot = self._bank[key]
        identity = self._identity(key)
        leaf = expert_leaf(
            identity,
            state_checksum=slot.checksum,
            version=slot.version,
            scale_version=slot.scale_version,
            last_restart_version=slot.last_restart_version,
            writer_term=slot.writer_term,
        )
        self._book.update_leaf(identity.leaf_id(), leaf)
        return leaf

    def leaf(self, key: str) -> bytes:
        return self._book.leaf(self._identity(key).leaf_id())

    def root(self) -> str:
        return self._flag_incomplete(self._book.root())

    # -------------------------------------------------------- self-ckpt -----
    def state_dict(self) -> dict:
        return {
            "schema": CHECKPOINT_SCHEMA,
            "generation": self.generation,
            "lane": self.lane,
            "run_id": self.run_id,
            "membership_epoch": self.membership_epoch,
            "contributor_count": self.contributor_count,
            "alpha_count": self.alpha_count,
            "carry_count": self.carry_count,
            "expected_keys": sorted(self.expected_keys),
            "abi": dict(self.abi_fingerprint),
            # Live prepare-time geometry pin (None until the first install
            # under a roster-only genesis).
            "code_numel": self.code_numel,
            # Phase C anchor identity: the (version, checksum) each seeded
            # slot was cut at PLUS the seeded bank's Level-2 root (empty /
            # "" = step-0 genesis). Halts are deliberately NOT here: a
            # runtime lever, not checkpoint identity.
            "anchors": {
                key: [int(version), str(checksum)]
                for key, (version, checksum) in sorted(self._anchors.items())
            },
            "genesis_root": str(self.genesis_root),
            "anchor_step": int(self.anchor_step),
            # Ingestion horizon + per-key installed activation steps (the
            # boot/adoption cut consumes these as expert.horizon /
            # expert.activation_steps).
            "horizon": int(self.horizon),
            "activation_steps": self.activation_steps(),
            "pre_anchor_skipped": int(self.pre_anchor_skipped),
            "anchor_repairs": int(self.anchor_repairs),
            "repair_required_drops": int(self.repair_required_drops),
            "stale_skipped": int(self.stale_skipped),
            "stale_unknown": int(self.stale_unknown),
            "seed_identities_recorded": int(self.seed_identities_recorded),
            "seed_identities": dict(self._seed_identities),
            # Live repair-required flags (protocol state, §2).
            "repair_required": sorted(self._repair_required),
            # B7: settled-identity histories (insertion-ordered list so the
            # eviction order survives restart): per (key, version) the
            # live identities [idempotency_key, payload_sha256, state,
            # held_manifest] (state: 0 staged, 1 installed, 2 held; the
            # manifest wire dict only while held) in staging order.
            "settled": [
                [
                    key,
                    int(version),
                    [
                        [identity, digest, int(state), held]
                        for identity, (digest, state, held) in history.items()
                    ],
                ]
                for (key, version), history in self._settled.items()
            ],
            "bank": {
                key: {
                    "codes": slot.codes.detach().clone(),
                    "alphas": slot.alphas.detach().clone(),
                    **({"scale_rows": slot.scale_rows} if slot.scale_rows else {}),
                    "carry": slot.carry.detach().clone(),
                    "scale_version": int(slot.scale_version),
                    "version": int(slot.version),
                    "checksum": str(slot.checksum),
                    # Schema-10 per-key binding: restore re-proves the row
                    # belongs to THIS wire key (rows swapped between keys
                    # refuse), exactly like a genesis snapshot row.
                    "binding": _row_binding(key, slot.version, slot.checksum),
                    "last_restart_version": int(slot.last_restart_version),
                    "restart_rewarm_steps": int(slot.restart_rewarm_steps),
                    "writer_term": int(slot.writer_term),
                    "assignment_revision": int(slot.assignment_revision),
                    "activation_step": int(slot.activation_step),
                }
                for key, slot in self._bank.items()
            },
        }

    def load_state_dict(
        self,
        state: Mapping,
        *,
        generation_roll: bool = False,
        new_generation: str | None = None,
        new_run_id: str | None = None,
        new_membership_epoch: int | None = None,
    ) -> None:
        """Restore a self-checkpoint.

        Rewinding installed versions/watermarks never happens within one
        generation (B7b); deliberate rewind is a generation roll + journal
        cut: ``generation_roll=True`` plus a differing ``new_generation``
        (STATELESS_FLEET §6).

        RUN-ID ROLL (the fleet's resume roll: the wrappers stamp
        ``p8b-<generation>`` as the run id, so a new generation IS a new
        run id, and the epoch fence folds the generation into the
        membership epoch): ``new_run_id`` / ``new_membership_epoch`` may
        accompany ``generation_roll=True``. The checkpoint is restored and
        verified under the CURRENT (old) run identity -- its settled
        identity histories are old-run idempotency keys
        (``run:epoch:key:base:new:uid``) -- and only then does the
        applier adopt the new identity. Because those histories are
        run-scoped, a run-id roll DROPS them: no artifact of the new run
        can ever carry an old-run identity, and every install decision
        the version/checksum rules make is history-independent (the
        SETTLED_WINDOW eviction contract above). Bank rows, horizon,
        repair-required flags and anchors carry over unchanged: they are
        the bank the resumed fleet restores at the cut.
        """
        if generation_roll:
            if not new_generation or str(new_generation) == self.generation:
                raise ExpertChainError(
                    "a generation roll requires a NEW generation id "
                    f"different from the current {self.generation!r} "
                    "(STATELESS_FLEET §6: rollback = generation roll + "
                    "journal cut)"
                )
            if new_run_id is not None and (
                not str(new_run_id) or str(new_run_id) == self.run_id
            ):
                raise ExpertChainError(
                    "a run-id roll requires a NEW run id different from the "
                    f"current {self.run_id!r} (pass None to keep the run id)"
                )
            if new_membership_epoch is not None and int(new_membership_epoch) < 0:
                raise ExpertChainError("new_membership_epoch must be non-negative")
        elif new_generation is not None:
            raise ExpertChainError(
                "new_generation is only meaningful with generation_roll=True"
            )
        elif new_run_id is not None or new_membership_epoch is not None:
            raise ExpertChainError(
                "new_run_id / new_membership_epoch are only meaningful with "
                "generation_roll=True"
            )
        if int(state.get("schema", -1)) != CHECKPOINT_SCHEMA:
            raise ExpertChainError(
                f"unsupported expert checkpoint schema {state.get('schema')}"
            )
        if (
            str(state.get("generation")) != self.generation
            or str(state.get("run_id")) != self.run_id
            or int(state.get("membership_epoch", -1)) != self.membership_epoch
            or int(state.get("contributor_count", -1)) != self.contributor_count
            or int(state.get("alpha_count", -1)) != self.alpha_count
            or int(state.get("carry_count", -1)) != self.carry_count
        ):
            raise ExpertChainError("expert checkpoint identity mismatch")
        if sorted(state.get("expected_keys") or []) != sorted(self.expected_keys):
            raise ExpertChainError("expert checkpoint roster mismatch")
        saved_abi = dict(state.get("abi") or {})
        if saved_abi != self.abi_fingerprint:
            raise ExpertChainError(
                f"expert checkpoint numeric ABI mismatch: saved {saved_abi} "
                f"!= current {self.abi_fingerprint}"
            )
        # Phase C anchor identity: a checkpoint written under DIFFERENT
        # genesis anchors never loads -- the two trackers replay different
        # history suffixes over different genesis bases. A pre-anchor
        # checkpoint (no "anchors" key) parses as empty, so an anchored
        # construction refuses it fail-closed, and vice versa.
        saved_anchors = {
            str(key): (int(value[0]), str(value[1]))
            for key, value in dict(state.get("anchors") or {}).items()
        }
        if saved_anchors != self._anchors:
            raise ExpertChainError(
                "expert checkpoint anchor mismatch: saved "
                f"{len(saved_anchors)} anchored key(s) vs constructed "
                f"{len(self._anchors)} (mismatched genesis versions/checksums)"
            )
        if str(state.get("genesis_root", "")) != self.genesis_root:
            raise ExpertChainError(
                "expert checkpoint genesis root mismatch: the seeded bank "
                "this checkpoint was cut over is not the constructed one"
            )
        if int(state.get("anchor_step", 0)) != self.anchor_step:
            raise ExpertChainError(
                f"expert checkpoint anchor step {state.get('anchor_step')} != "
                f"constructed {self.anchor_step}"
            )
        saved_numel = state.get("code_numel")
        if saved_numel is not None and int(saved_numel) < 1:
            raise ExpertChainError(
                f"expert checkpoint declares code_numel {saved_numel}; a bank "
                "row can never be empty"
            )
        if (
            saved_numel is not None
            and self.code_numel is not None
            and int(saved_numel) != self.code_numel
        ):
            raise ExpertChainError(
                f"expert checkpoint code_numel {saved_numel} != constructed "
                f"{self.code_numel}"
            )
        # B7: parse the settled identity histories (their saved order is
        # the eviction order) BEFORE the bank, so the identity-history
        # guard below can read them. Every identity must be WELL-FORMED
        # for this run/epoch/key/version (Review r3 #3: an arbitrary string
        # could pad a history into a "later" superset).
        saved_settled: OrderedDict[
            tuple[str, int], dict[str, tuple[str, int, dict | None]]
        ] = OrderedDict()
        try:
            for key, version, history in list(state.get("settled") or []):
                key = str(key)
                version = int(version)
                if key not in self.expected_keys:
                    raise ValueError(f"settled entry for {key!r} outside the roster")
                entry: dict[str, tuple[str, int, dict | None]] = {}
                for identity, digest, ident_state, held in list(history):
                    identity = str(identity)
                    digest = str(digest)
                    if int(ident_state) not in _IDENTITY_STATES:
                        raise ValueError("identity state must be 0 (staged) / 1 (installed) / 2 (held)")
                    self._validate_identity(key, version, identity, digest)
                    if int(ident_state) == _HELD:
                        if not isinstance(held, Mapping):
                            raise ValueError(f"held identity {identity!r} carries no manifest")
                        held_manifest = ExpertStateManifest.from_wire_dict(held)
                        if (
                            held_manifest.idempotency_key != identity
                            or held_manifest.payload_sha256 != digest
                        ):
                            raise ValueError(
                                f"held manifest for {identity!r} names another artifact"
                            )
                        held = dict(held)
                    elif held is not None:
                        raise ValueError(f"identity {identity!r} is not held but carries a manifest")
                    entry[identity] = (digest, int(ident_state), held)
                saved_settled[(key, version)] = entry
        except (TypeError, ValueError, ExpertStateError) as exc:
            raise ExpertChainError(
                f"expert checkpoint settled histories are malformed: {exc}"
            ) from exc
        saved_repair = {str(k) for k in list(state.get("repair_required") or [])}
        if not saved_repair <= self.expected_keys:
            raise ExpertChainError(
                "expert checkpoint repair_required names keys outside the roster"
            )
        bank = dict(state.get("bank") or {})
        restored: dict[str, _ExpertSlot] = {}
        # Row proof (schema 5): the SAME fail-closed law as a genesis row
        # -- per-key binding (a row swapped between wire keys refuses),
        # code_numel / alpha_count / carry_count geometry, and the checksum
        # reproduced through the ONE content hash. `_check_code_numel` pins
        # the lane geometry from the constructed value, else the saved
        # value, else the first restored row; a probe copy is validated
        # first so a refused load leaves this applier's pin untouched.
        pinned_numel = self.code_numel
        if pinned_numel is None and saved_numel is not None:
            pinned_numel = int(saved_numel)
        probe_numel = pinned_numel
        for key, entry in bank.items():
            key = str(key)
            if key not in self.expected_keys:
                raise ExpertChainError(
                    f"expert checkpoint carries {key} outside the roster"
                )
            try:
                self.code_numel = probe_numel
                slot = self._validate_row(key, entry, origin="expert checkpoint row")
                probe_numel = self.code_numel
            except ValueError as exc:
                raise ExpertChainError(str(exc)) from exc
            finally:
                self.code_numel = pinned_numel
            restored[key] = slot
        # Monotonic guard (#9/B7b): a checkpoint that rewinds any installed
        # version/watermark never loads within one generation; deliberate
        # rewind is a generation roll + journal cut.
        if not generation_roll:
            for key, current in self._bank.items():
                saved = restored.get(key)
                saved_version = saved.version if saved is not None else -1
                saved_mark = (
                    saved.last_restart_version if saved is not None else -1
                )
                if (
                    saved_version < current.version
                    or saved_mark < current.last_restart_version
                ):
                    raise ExpertChainError(
                        f"stale expert checkpoint: {key} "
                        f"v{saved_version} < installed v{current.version} "
                        "(or restart watermark rewinds); older state never "
                        "loads within one generation -- rewind deliberately "
                        "via generation_roll=True with a new_generation id"
                    )
                if saved is None or saved.version != current.version:
                    continue
                # Identity-history guard (Review r2 #2): at an EQUAL version
                # the checkpoint must know every identity this tracker has
                # already installed there -- a checkpoint cut before an
                # equal-version repair (A@v2 over an active B@v2) would
                # otherwise replace the bank with the superseded state,
                # the same-generation rollback that does not exist.
                live_ids = self._settled.get((key, current.version), {})
                saved_ids = saved_settled.get((key, current.version), {})
                behind = [
                    identity for identity, (digest, ident_state, _m) in live_ids.items()
                    if saved_ids.get(identity) is None
                    or saved_ids[identity][0] != digest
                    or _STATE_RANK[saved_ids[identity][1]] < _STATE_RANK[ident_state]
                ]
                if behind:
                    raise ExpertChainError(
                        f"stale expert checkpoint: {key} v{current.version} "
                        f"checkpoint lacks {len(behind)} identity(ies) this "
                        "tracker already staged/installed at that version (e.g. "
                        f"{behind[0]!r}); a checkpoint behind the live slot's "
                        "identity history never loads within one generation"
                    )
                live_installed = {
                    i for i, (_d, st, _m) in live_ids.items() if st == _INSTALLED
                }
                saved_installed = {
                    i for i, (_d, st, _m) in saved_ids.items() if st == _INSTALLED
                }
                extra_installed = saved_installed - live_installed
                if saved.checksum != current.checksum and not (
                    saved_installed > live_installed
                    # Only an equal-version REPAIR KEYFRAME can change the
                    # content at a version (a patch identity at v installs
                    # v from v-1, never over v): the extra identities
                    # explaining the change must include a keyframe-shaped
                    # one (base -1) -- patch-shaped padding explains nothing.
                    and any(self._is_keyframe_identity(i) for i in extra_installed)
                ):
                    raise ExpertChainError(
                        f"inconsistent expert checkpoint: {key} v{current.version} "
                        f"content {saved.checksum[:12]} differs from installed "
                        f"{current.checksum[:12]} without a later INSTALLED "
                        "keyframe identity at that version explaining it"
                    )
        saved_steps = {
            str(k): int(v) for k, v in dict(state.get("activation_steps") or {}).items()
        }
        if saved_steps != {k: s.activation_step for k, s in restored.items()}:
            raise ExpertChainError(
                "expert checkpoint activation_steps disagree with its bank rows"
            )
        self._bank = restored
        self.horizon = max(int(state.get("horizon", 0)), self.anchor_step)
        if self.code_numel is None:
            self.code_numel = probe_numel
        self.pre_anchor_skipped = int(state.get("pre_anchor_skipped", 0))
        self.anchor_repairs = int(state.get("anchor_repairs", 0))
        self.repair_required_drops = int(state.get("repair_required_drops", 0))
        self.stale_skipped = int(state.get("stale_skipped", 0))
        self.stale_unknown = int(state.get("stale_unknown", 0))
        self.seed_identities_recorded = int(state.get("seed_identities_recorded", 0))
        self._seed_identities = {
            str(k): int(v) for k, v in dict(state.get("seed_identities") or {}).items()
        }
        self._repair_required = saved_repair
        self._settled = saved_settled
        if generation_roll:
            # B7b: adopt the NEW generation identity; leaves and roots are
            # generation-scoped, so pre-roll and post-roll roots never
            # compare equal.
            self.generation = str(new_generation)
            # The seeded bank's proof is generation-scoped: re-mint it
            # under the new label so a restart constructed from the same
            # genesis bank under that label accepts the rolled checkpoint
            # (Review roll r1 #2).
            self.genesis_root = self._genesis_root_under(self.generation)
            if new_run_id is not None:
                # Run-id roll (docstring): the settled identity histories
                # were validated above under the OLD run id and are
                # run-scoped -- drop them, then adopt the new identity.
                dropped = len(self._settled)
                self._settled = OrderedDict()
                # The horizon counted HELD artifacts as ingested (module
                # docstring); their identities are gone with the run, so
                # the new run's horizon is what the INSTALLED rows prove
                # (never below the anchor step).
                held_horizon = int(self.horizon)
                self.horizon = max(self.anchor_step, self.activation_step_max())
                logger.info(
                    "expert applier run-id roll %r -> %r: dropped %d "
                    "run-scoped settled identity histories; horizon %d -> %d "
                    "(installed rows only); bank rows and %d repair-required "
                    "flag(s) carry over",
                    self.run_id, str(new_run_id), dropped, held_horizon,
                    int(self.horizon), len(self._repair_required),
                )
                self.run_id = str(new_run_id)
            if new_membership_epoch is not None:
                self.membership_epoch = int(new_membership_epoch)
        self._book = MerkleRootBook(header=self.roster_digest)
        for key in restored:
            self._refresh_leaf(key)

    def save(self, path) -> None:
        torch.save(self.state_dict(), str(path))

    def load(
        self,
        path,
        *,
        generation_roll: bool = False,
        new_generation: str | None = None,
    ) -> None:
        self.load_state_dict(
            torch.load(str(path), weights_only=True),
            generation_roll=generation_roll,
            new_generation=new_generation,
        )


def expert_root_of_state(state: Mapping) -> str:
    """The Level-2 expert root of a checkpointed applier state, recomputed
    from its rows exactly as ``_refresh_leaf`` builds it (roster-digest
    header, per-key RootIdentity leaves through the roots module) -- the
    comparator's binding check between a loaded checkpoint and the roots
    line it reads counters from (Review r5 #6). Flagged ``incomplete:``
    like ``root()``."""
    expected = frozenset(str(k) for k in list(state.get("expected_keys") or []))
    if not expected:
        raise ValueError("expert state declares no expected_keys roster")
    abi = abi_digest(dict(state.get("abi") or {}))
    book = MerkleRootBook(header=roster_digest(expected))
    bank = dict(state.get("bank") or {})
    for key, row in bank.items():
        identity = RootIdentity(
            generation=str(state["generation"]),
            lane=str(state.get("lane", "expert")),
            fragment=str(key),
            cursor=int(row["version"]),
            semantic=_EXPERT_SEMANTIC,
            assignment_revision=int(row["assignment_revision"]),
            abi=int(abi),
        )
        leaf = expert_leaf(
            identity,
            state_checksum=str(row["checksum"]),
            version=int(row["version"]),
            scale_version=int(row["scale_version"]),
            last_restart_version=int(row["last_restart_version"]),
            writer_term=int(row["writer_term"]),
        )
        book.update_leaf(identity.leaf_id(), leaf)
    root = book.root()
    missing = expected.difference(str(k) for k in bank)
    return f"incomplete:{len(missing)}:{root}" if missing else root
