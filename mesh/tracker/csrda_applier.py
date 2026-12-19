"""Tracker-side csrda replay applier (STATELESS_FLEET.md §§2, 5; P7).

Consumes committed CSRR result blobs and advances (references, outer
momentum) EXACTLY as a box does, by importing the trainer's own apply code:

  * `_csrda_merged_from_result` -- the §2.2 consumer math over committed bytes
  * `_apply_merged_fragment`   -- the §2.1 step-4 apply (CSRDA_APPLY_ABI)

Nothing algebraic is reimplemented here. The tracker is a PURE CONSUMER: it
never Contributes on any lane (a zero-weight Contribute would poison the
merge accounting), so its local delta is identically zero -- `parameters` IS
the reference store (aliased), which makes every apply take the exclusion
shape (`included=False`, zero transmitted reconstructions) that the pinned
§2.3 invariant guarantees advances replicated refs/momentum bit-identically
to every live box that consumed the same committed bytes.

Dtype contract (Review r3 N3): references are stored at the LIVE ref dtype --
live trainers clone refs from bf16 params (px/outer_backbone.py:161-164) --
and momentum is fp32. An fp32-ref tracker would NEVER match live trainers.
Compute is CPU fp32 (`apply_device` is pinned "cpu" in the semantic fields).

Ordering contract: results apply strictly in boundary order per fragment. A
gap is never skipped -- csrda applies may never skip a committed round -- so
out-of-order delivery buffers until the missing boundary arrives, and
`require_settled` reports a gap loudly instead of jumping the cursor.
Boundaries the relay settled WITHOUT a payload (terminal/poison; GC
"expired" is daemon-side telemetry, never a settled decision)
advance through `submit_terminal`, mirroring live replay's settled-terminal
semantics (coupled_sparse_rda.py:2191-2198: the cursor never jumps, it
advances through the contiguous decided prefix, terminal skips durably
justified).

Retry vs equivocation (Review final review B7): every settled boundary keeps
a bounded window of record digests. An exact byte-identical resubmission is
idempotent redelivery (forwarder/failover replays) and is accepted
silently; a DIFFERENT payload at a settled boundary raises the distinct
EquivocationError. Same-generation rollback does not exist: loading older
state requires a generation roll (load_state_dict(generation_roll=True,
new_generation=...), STATELESS_FLEET §6).

Root identity (Review final review B6): the constructor takes the active
``assignment_revision`` (default 0 = pre-assignment genesis) bound into
every leaf identity, and binds a blake2b digest of the sorted expected
(fragment, key) roster into the aggregate root header -- two trackers
constructed over different subsets never produce comparable roots.

Numeric ABI (Review A0 #11): __init__ pins torch to 1 intra-op + 1 inter-op
thread (pin_numeric_abi() called by the PROCESS MAIN; __init__ only
verifies via require_pinned_abi()) -- the parallel fp32 reductions in the
imported algebra (coupled_sparse_rda.py:888/902) are thread-count-dependent
-- and embeds the fingerprint digest in every RootIdentity and the full
fingerprint in state_dict().
"""

from __future__ import annotations

import hashlib
from collections import OrderedDict
from collections.abc import Mapping, Sequence

import torch

from mesh.runtime.backbone import csrda_wire as wire
from mesh.runtime.coupled_sparse_rda import (
    CoupledSparseRDAConfig,
    TensorFragmentView,
    _apply_merged_fragment,
    _csrda_key_order,
    _csrda_merged_from_result,
    _csrda_ref_hash,
    _encode_fragment_lanes,
    csrda_semantic_fields,
)
from mesh.tracker.roots import (
    MerkleRootBook,
    RootIdentity,
    abi_digest,
    csrda_fragment_leaf,
    require_pinned_abi,
    roster_digest,
)

CHECKPOINT_SCHEMA = 3

_CHAIN_DOMAIN = b"mesh-tracker-csrda-chain-v1"
_SETTLED_DOMAIN = b"mesh-tracker-csrda-settled-v1"

# B7: settled-record digest window per fragment. Cursors are DENSE here, so
# a bounded trailing window is a complete redelivery memory for any sane
# forwarder/failover overlap; a resubmission older than the window refuses
# as plain settled history (never silently re-applies either way).
SETTLED_WINDOW = 4096

# Relay decisions that settle a boundary without a committed payload.
# "expired" was REMOVED (Review r3 tracked residual): serving-store GC
# expiry is never a settled stream decision — the daemon routes journaled
# `expired` terminals as telemetry (durable-hole ledger when the DATA
# never arrived) BEFORE this list is consulted, which is also the decode-
# compat path for old segments that still carry the kind. Feeding expiry
# here either forged an equivocation (DATA already applied) or silently
# settled a round the live fleet applied. Old checkpoints whose settled
# `decisions` maps carry "expired" still load (load_state_dict does not
# re-validate historical kinds).
TERMINAL_KINDS = ("terminal", "poison")

# Pending-entry tags: a buffered committed payload vs a buffered terminal
# decision. Both drain through the same contiguous-prefix loop.
_PENDING_BLOB = "blob"
_PENDING_DECISION = "decision"

# Operator-decreed skip (stage 6, MESH_TRACKER_SKIP_ROUNDS): settles a
# boundary with NO journaled evidence -- the retroactive escape hatch for
# rounds tombstoned before tombstone journaling reached the fleet. A
# distinct decision kind so chains/decisions record the provenance
# honestly (an operator assertion, not relay evidence). Real records
# always win: a buffered committed payload settles first, and a REAL
# record arriving AFTER the skip settled raises the loud B7 equivocation.
OPERATOR_SKIP_KIND = "operator-skip"


class TrackerReplayError(RuntimeError):
    """A committed blob violated the tracker's replay contract."""


class CursorGapError(TrackerReplayError):
    """A required boundary is missing from the contiguous decided prefix."""


class PendingGapError(TrackerReplayError):
    """Refused to checkpoint while undecided gaps are buffered (#9)."""


class EquivocationError(TrackerReplayError):
    """A DIFFERENT payload arrived for an already-decided boundary (B7).

    Distinct from plain rejection on purpose: an exact byte-identical
    resubmission is idempotent redelivery (forwarders and failover replays
    require it and are accepted silently); a different payload at the same
    settled cursor is a FORK of committed history and must alarm as one.
    """


class BeyondHaltError(TrackerReplayError):
    """A record beyond the configured halt ceiling (Phase C compare cut).

    NOT a refusal of decided history: the daemon maps this to a HOLD --
    the segment cursor stays put and the record re-ingests once the halt
    is lifted (or on a later pass of a re-run without the halt). Nothing
    is consumed, nothing is lost; the halt only freezes the applier's
    state at an exact boundary so it can be compared against a fleet
    checkpoint cut at the same step."""


class RefHashForkError(TrackerReplayError):
    """The tracker's APPLIED STREAM is provably not the fleet's (live tripwire).

    Every committed CSRR carries, per contributing box, the box's
    ``ref_hash`` at its settled watermark ``applied_seq``. In production
    that field is NOT a digest of reference bytes: the async producer
    stamps the box's APPLY-DIGEST CHAIN (csrda_client.apply_chain, v36):
    ``chain_b = blake2b8(chain_{b-1} || b"f{frag}b{b}" || blake2b8(result
    bytes))``, folded ONCE per applied boundary in boundary order at the
    confirm seam, starting from 0 at generation start / resume, and left
    untouched by durably fenced (terminal / tombstoned) boundaries. The
    relay arbitrates fleet-side forks on the same value
    (``same_seq_ref_cohort_ok``). The applier folds the identical chain
    over the identical journal bytes it applies, remembers it per
    watermark, and compares against every contributor that reports a
    watermark it can answer for. A disagreement means the tracker did
    not consume the fleet's committed stream (a missing, extra, reordered
    or byte-different round): under the default ``refuse`` mode the
    record is refused BEFORE any state mutates, the lane stops advancing
    (fail closed) and the daemon alarms.

    What it proves: the tracker folded exactly the fleet's committed
    byte stream in the fleet's order. What it does NOT prove: that the
    fold arithmetic produced the same reference bytes (a same-stream,
    different-math tracker -- e.g. wrong momentum genesis -- passes this
    check); that remains the S1 shard compare's job (runbook §2d)."""


def apply_chain_step(prev: int, fragment_id: int, boundary: int, raw: bytes) -> int:
    """One link of the trainer's apply-digest chain -- byte-for-byte the
    formula in csrda_client.BackboneCsrdaMerge._fold_chain_links /
    _stash_chain_link (kept identical by test_ref_hash_tripwire's
    cross-check against that code)."""
    digest8 = hashlib.blake2b(bytes(raw), digest_size=8).digest()
    digest = hashlib.blake2b(digest_size=8)
    digest.update(int(prev).to_bytes(8, "little"))
    digest.update(f"f{int(fragment_id)}b{int(boundary)}".encode())
    digest.update(digest8)
    return int.from_bytes(digest.digest(), "little")


# Ring of own per-watermark chain values kept per fragment (seq -> u64).
# Contributors under drain pipelining can uniformly carry an older
# watermark than boundary-1 (coupled_sparse_rda.py:2131-2139), so the
# applier must be able to answer for a window of recent watermarks.
REF_HASH_WINDOW = 256
REF_HASH_MODES = ("off", "alarm", "refuse")


def _settled_digest(data: bytes) -> bytes:
    """blake2b identity of one settled record's bytes (B7)."""
    return hashlib.blake2b(
        _SETTLED_DOMAIN + bytes(data), digest_size=32
    ).digest()


def canonical_dtype_str(value) -> str:
    """Validate + canonicalize a torch dtype string ('torch.float32').

    The semantic fingerprint carries ``str(tensor.dtype)`` verbatim
    (coupled_sparse_rda.py:2074), so declared dtypes must round-trip
    through a REAL torch.dtype and come back in that exact format --
    a typo'd string would mint a hash that matches nothing, silently."""
    name = str(value).strip()
    if name.startswith("torch."):
        name = name[len("torch."):]
    dtype = getattr(torch, name, None)
    if not isinstance(dtype, torch.dtype):
        raise ValueError(f"{value!r} is not a torch dtype")
    return str(dtype)


def _decision_marker(kind: str, boundary: int) -> bytes:
    """Canonical bytes of a payload-less decision (chained AND digested)."""
    return f"decision|{kind}|{int(boundary)}".encode("utf-8")


class _FragmentState:
    __slots__ = (
        "fragment_id",
        "views",
        "key_order",
        "geometry_hash",
        "semantic_hash",
        "semantic_hash_ffo",
        "semantic_hash_keys",
        "semantic_hash_keys_ffo",
        "cursor",
        "anchor",
        "halt",
        "chain",
        "pending",
        "decisions",
        "settled",
        "key_geometry",
        "operator_skips",
        "apply_chain",
        "chain_marks",
    )

    def __init__(
        self,
        fragment_id,
        views,
        key_order,
        geometry_hash,
        semantic_hash,
        semantic_hash_ffo,
        chain,
        anchor=0,
        halt=0,
        key_geometry=(),
        semantic_hash_keys=0,
        semantic_hash_keys_ffo=0,
        operator_skips=(),
    ):
        self.fragment_id = int(fragment_id)
        self.views = list(views)
        self.key_order = list(key_order)
        self.geometry_hash = int(geometry_hash)
        self.semantic_hash = int(semantic_hash)
        # The force_fresh_only=True variant of the same semantic identity:
        # force_fresh_only IS in csrda_semantic_fields
        # (coupled_sparse_rda.py:1895) and varies per committed round, so
        # each round's flag is decoded by matching the result's semantic
        # hash against both variants (#8).
        self.semantic_hash_ffo = int(semantic_hash_ffo)
        # ASYNC-PRODUCER convention variants (stage-4 live finding): the
        # production rounds are minted by AsyncCoupledSparseRDA, whose
        # shadow rename passes the collective a PER-FRAGMENT SENSITIVE
        # KEY set -- not the global name set
        # (async_coupled_sparse_rda.py:381-393 builds shadow_sensitive
        # from view.key; :485-498 hands it to the collective, which
        # fingerprints ``tuple(sorted(sensitive_names))``,
        # coupled_sparse_rda.py:1896). Direct-call producers (the G0
        # fixture harness) fingerprint the NAME set. The applier accepts
        # BOTH conventions; ffo decodes from whichever variant matched.
        self.semantic_hash_keys = int(semantic_hash_keys)
        self.semantic_hash_keys_ffo = int(semantic_hash_keys_ffo)
        # Mid-run genesis anchor (Phase C): boundaries <= anchor are
        # PRE-GENESIS history, already folded into the genesis
        # references/momentum the applier was constructed with. The
        # cursor starts settled at the anchor; pre-anchor records are
        # skipped as already-applied -- never holes, never equivocations.
        if int(anchor) < 0:
            raise ValueError("fragment anchor must be non-negative")
        self.anchor = int(anchor)
        # Halt ceiling (0 = none): boundaries ABOVE it raise
        # BeyondHaltError -- held upstream, never consumed -- so the
        # applier's state freezes exactly at the ceiling for a compare.
        if int(halt) != 0 and int(halt) < int(anchor):
            raise ValueError("fragment halt must be >= its anchor")
        self.halt = int(halt)
        self.cursor = int(anchor)
        # Retained for diagnostics (scripts/tracker_semantic_diag.py):
        # the exact (key, numel, lane, param_dtype, ref_dtype) tuples the
        # semantic hash was minted over.
        self.key_geometry = tuple(key_geometry)
        # Operator-decreed skips (stage 6): boundaries the drain may
        # settle WITHOUT journaled evidence. Real records always win.
        self.operator_skips = frozenset(int(b) for b in operator_skips)
        self.chain = bytes(chain)
        # boundary -> (_PENDING_BLOB, raw bytes, decoded result, digest)
        #          |  (_PENDING_DECISION, kind, digest)
        self.pending: dict[int, tuple] = {}
        # Settled decision record, boundary -> "committed" | terminal kind.
        self.decisions: dict[int, str] = {}
        # B7: settled-record digest window, boundary -> blake2b(record
        # bytes). Boundaries settle densely, so insertion order == boundary
        # order and the OrderedDict trims oldest-first.
        self.settled: OrderedDict[int, bytes] = OrderedDict()
        # Live apply-chain tripwire (RefHashForkError): the trainer's
        # apply-digest chain as of the cursor. 0 at a step-0 genesis (the
        # fleet's own start value); None for a mid-run genesis, whose
        # chain is ADOPTED from the first unanimous same-watermark cohort
        # and verified from there on. Persisted in the checkpoint.
        self.apply_chain: int | None = 0 if self.anchor == 0 else None
        # settled watermark -> chain value as of that watermark (ring).
        self.chain_marks: OrderedDict[int, int] = OrderedDict()
        if self.apply_chain is not None:
            self.chain_marks[self.cursor] = self.apply_chain


class CsrdaTrackerApplier:
    """Replays committed CSRR streams into a canonical (refs, momentum) base."""

    def __init__(
        self,
        *,
        generation: str,
        references: Mapping[str, torch.Tensor],
        fragment_views: Sequence[Sequence[TensorFragmentView]],
        sensitive_names: frozenset[str],
        config: CoupledSparseRDAConfig,
        topology_digest: int,
        lane: str = "csrda",
        assignment_revision: int = 0,
        momentum: Mapping[str, torch.Tensor] | None = None,
        anchor_boundaries: Mapping[int, int] | None = None,
        halt_boundaries: Mapping[int, int] | None = None,
        param_dtypes: Mapping[str, str] | str | None = None,
        skip_boundaries: Mapping[int, object] | None = None,
        ref_hash_mode: str = "refuse",
        owner_world: int | None = None,
        chain_reset_boundaries: Sequence[int] | None = None,
    ) -> None:
        # Live ref-hash tripwire (RefHashForkError): "refuse" (default)
        # refuses a record whose same-watermark contributors disagree with
        # the tracker's own ref hash; "alarm" counts and continues
        # (diagnostics only); "off" skips the check entirely.
        if str(ref_hash_mode) not in REF_HASH_MODES:
            raise ValueError(
                f"ref_hash_mode must be one of {REF_HASH_MODES}, got "
                f"{ref_hash_mode!r}"
            )
        self.ref_hash_mode = str(ref_hash_mode)
        # Rounds whose contributors (>=1 at a watermark the tracker can
        # answer for) ALL agreed with the tracker's own ref hash.
        self.ref_hash_verified = 0
        # Contributor entries individually matched (sum over rounds).
        self.ref_hash_boxes_verified = 0
        # Rounds with no contributor at a watermark the ring holds (wire v1
        # records, pipelining beyond the window, or a watermark the tracker
        # skipped over) -- honest "no proof this round", never a pass.
        self.ref_hash_unverifiable = 0
        # Rounds that PROVED a fork (raised under "refuse", counted under
        # "alarm").
        self.ref_hash_forks = 0
        self.last_ref_hash_fork: str | None = None
        # Mid-run genesis / legacy checkpoint: chain seeds ADOPTED from a
        # unanimous same-watermark OWNER cohort of >= 2 votes (an
        # attestation, not a proof; every later round is then verified).
        self.ref_hash_adopted = 0
        # Rounds whose electorate plurality reported chain 0 at a
        # watermark where the tracker holds a nonzero chain: the fleet's
        # fresh-root signature (trainers reset chains to 0 at construction
        # -- a fleet resume / generation roll), NEVER a fork claim.
        self.ref_hash_reset_suspected = 0
        # Rounds with no owner vote at all (learner-only cohorts never
        # arbitrate -- the relay's own rule).
        self.ref_hash_no_owner_votes = 0
        # OWNER ELECTORATE (csrda_client.verify_replay_ref_hash, relay
        # _csrda_expected_boxes): only box ids < owner_world arbitrate;
        # learners, mid-generation joiners and re-entrant owners carry a
        # different chain root by construction and must never fork the
        # tracker. None = every contributor counts (fixtures / a fleet
        # with no learners); "refuse" mode in production REQUIRES it.
        if owner_world is not None and int(owner_world) < 1:
            raise ValueError("owner_world must be a positive box count")
        self.owner_world = None if owner_world is None else int(owner_world)
        # Operator-declared fleet chain resets (a resume from a shared
        # checkpoint at boundary S restarts every trainer's chain at 0
        # with the settled watermark S): the tracker's chain becomes 0
        # when it passes S.
        self.chain_reset_boundaries = frozenset(
            int(b) for b in (chain_reset_boundaries or ())
        )
        if any(b < 0 for b in self.chain_reset_boundaries):
            raise ValueError("chain_reset_boundaries must be non-negative")
        # B6: the active assignment revision this tracker's state is
        # accounted under, bound into EVERY leaf identity. The default 0 is
        # documented as "pre-assignment genesis" -- a fleet that has never
        # run an assignment CAS. Roots produced under different revisions
        # never compare equal.
        if int(assignment_revision) < 0:
            raise ValueError("assignment_revision must be non-negative")
        self.assignment_revision = int(assignment_revision)
        config.validate()
        if config.pull_lr < 1.0:
            # Same contract `_csrda_merge_exchange` enforces: exclusion
            # accounting is derived at the normative pull.
            raise ValueError("csrda tracker replay requires pull_lr == 1.0")
        if not (1 <= config.block_size <= 65535):
            raise ValueError("csrda wire requires block_size <= 65535")
        if not generation:
            raise ValueError("tracker needs a generation identity")
        self.generation = str(generation)
        self.lane = str(lane)
        self.config = config
        self.sensitive_names = frozenset(sensitive_names)
        self.topology_digest = int(topology_digest)
        # #11: pin the numeric environment FIRST -- before any tensor work --
        # and fingerprint it into every leaf identity and checkpoint.
        self.abi_fingerprint = require_pinned_abi()
        self._abi = abi_digest(self.abi_fingerprint)

        # References at the LIVE ref dtype, CPU-pinned (apply_device "cpu").
        self.references: dict[str, torch.Tensor] = {}
        for name, tensor in references.items():
            if tensor.device.type != "cpu":
                raise ValueError(
                    f"tracker state must be CPU-resident, {name!r} is on "
                    f"{tensor.device}"
                )
            self.references[name] = tensor.detach().clone()
        # The tracker never contributes, so its local delta is identically
        # zero: `parameters` IS the reference store. `_apply_merged_fragment`
        # then writes ref and param the same value at the same dtype -- the
        # trainer's own snap-to-ref at pull_lr == 1.0.
        self._parameters = self.references
        # Momentum genesis. Step-0 genesis starts at zero (the live boxes'
        # own construction, px/outer_backbone.py:169-172). A MID-RUN
        # genesis (anchor > 0, Phase C) MUST seed the live fp32 outer
        # momentum instead: momentum is folded into every applied
        # correction (coupled_sparse_rda.py:1363-1377, the alignment-gated
        # momentum contribution), so a zero-momentum mid-run tracker
        # forks from the fleet on its first post-anchor apply.
        if momentum is None:
            self.momentum = {
                name: torch.zeros_like(ref, dtype=torch.float32)
                for name, ref in self.references.items()
            }
        else:
            if set(momentum) != set(self.references):
                raise ValueError(
                    "genesis momentum coverage must equal the references "
                    f"(missing {sorted(set(self.references) - set(momentum))[:5]}, "
                    f"extra {sorted(set(momentum) - set(self.references))[:5]})"
                )
            self.momentum = {}
            for name, tensor in momentum.items():
                if (
                    not isinstance(tensor, torch.Tensor)
                    or tensor.device.type != "cpu"
                    or tensor.dtype != torch.float32
                    or tuple(tensor.shape) != tuple(self.references[name].shape)
                ):
                    raise ValueError(
                        f"genesis momentum {name!r} must be a CPU fp32 "
                        "tensor at the reference shape (the replicated-"
                        "state ABI)"
                    )
                self.momentum[name] = tensor.detach().clone()
        # Debt is LOCAL-only state and the tracker is a permanent
        # non-contributor: like the fetch-only follower contract, its debt
        # store is meaningless and is kept at exact zero (it shapes nothing
        # and never ships). Zeroed after every apply below.
        self._debts = {
            name: torch.zeros_like(ref, dtype=torch.float32)
            for name, ref in self.references.items()
        }

        self._fragments: dict[int, _FragmentState] = {}
        self.last_metrics: dict[int, dict] = {}
        # B7 telemetry: exact byte-identical resubmissions of decided
        # history, accepted silently (forwarder/failover redelivery).
        self.idempotent_redeliveries = 0
        # Phase C anchor telemetry: records whose boundary predates the
        # mid-run genesis anchor, skipped as already-applied history.
        self.pre_anchor_skipped = 0
        anchors = {
            int(fid): int(value)
            for fid, value in dict(anchor_boundaries or {}).items()
        }
        unknown_anchors = set(anchors) - set(range(len(fragment_views)))
        if unknown_anchors:
            raise ValueError(
                f"anchor_boundaries names unknown fragments "
                f"{sorted(unknown_anchors)}"
            )
        if any(value < 0 for value in anchors.values()):
            raise ValueError("anchor boundaries must be non-negative")
        # Halt ceiling (Phase C compare cut): boundaries above halt hold
        # upstream (BeyondHaltError), so the state freezes exactly at the
        # ceiling. A runtime lever, deliberately NOT checkpoint identity:
        # a checkpoint saved while halted simply carries cursors at the
        # ceiling and continues cleanly in an unhalted restart.
        self.halt_deferred = 0
        halts = {
            int(fid): int(value)
            for fid, value in dict(halt_boundaries or {}).items()
        }
        unknown_halts = set(halts) - set(range(len(fragment_views)))
        if unknown_halts:
            raise ValueError(
                f"halt_boundaries names unknown fragments "
                f"{sorted(unknown_halts)}"
            )
        if any(value < 0 for value in halts.values()):
            raise ValueError("halt boundaries must be non-negative")
        # Operator-decreed skips (stage 6, the MESH_TRACKER_SKIP_ROUNDS
        # escape hatch): boundary sets per fragment the drain settles
        # WITHOUT journaled evidence -- for rounds tombstoned before
        # tombstone journaling existed. Fail-closed: unknown fragments,
        # pre/at-anchor boundaries (already genesis history) and
        # beyond-halt boundaries refuse at construction.
        self.operator_skips_applied = 0
        skips: dict[int, frozenset[int]] = {}
        for fid, values in dict(skip_boundaries or {}).items():
            fid = int(fid)
            if fid not in set(range(len(fragment_views))):
                raise ValueError(
                    f"skip_boundaries names unknown fragment {fid}"
                )
            rounds = frozenset(int(b) for b in values)
            if any(b < 1 for b in rounds):
                raise ValueError("skip boundaries must be one-based")
            anchor = anchors.get(fid, 0)
            if any(b <= anchor for b in rounds):
                raise ValueError(
                    f"fragment {fid} operator skip at/below its anchor "
                    f"{anchor}: pre-genesis history never needs skipping"
                )
            halt = halts.get(fid, 0)
            if halt and any(b > halt for b in rounds):
                raise ValueError(
                    f"fragment {fid} operator skip beyond its halt {halt} "
                    "refused: skips may never reach past the compare cut"
                )
            skips[fid] = rounds
        # Introspection surface (dry-run identity, diagnostics).
        self.operator_skip_rounds = dict(skips)
        # Declared param-dtype source for the semantic fingerprint. The
        # LIVE trainer fingerprints (param_dtype, ref_dtype) per key from
        # its CPU shadow parameters and its references
        # (coupled_sparse_rda.py:2069-2078) -- under rda_cpu_f32 those
        # are fp32 shadows over bf16 refs. The tracker has no shadow
        # params, so the pairing is DECLARED here: a uniform dtype string
        # applies to every key; a mapping overrides per key (unknown
        # names refuse); names absent from the mapping fall back to the
        # ref dtype (the historical params-alias-refs behavior, which
        # also remains the default when nothing is declared).
        self.param_dtypes: dict[str, str] = {}
        if isinstance(param_dtypes, str):
            uniform = canonical_dtype_str(param_dtypes)
            self.param_dtypes = {name: uniform for name in self.references}
        elif param_dtypes is not None:
            for name, value in dict(param_dtypes).items():
                if name not in self.references:
                    raise ValueError(
                        f"param_dtypes names unknown tensor {name!r}"
                    )
                self.param_dtypes[str(name)] = canonical_dtype_str(value)
        # B6: expected-roster digest over the sorted (fragment, key) set
        # supplied at construction, bound into the aggregate root header.
        self.roster_digest = roster_digest(
            f"{int(fragment_id)}:{view.key}"
            for fragment_id, views in enumerate(fragment_views)
            for view in views
        )
        self._book = MerkleRootBook(header=self.roster_digest)
        for fragment_id, views in enumerate(fragment_views):
            views = list(views)
            if not views:
                raise ValueError(f"fragment {fragment_id} has no views")
            key_order = _csrda_key_order(views)
            for view in views:
                if view.name not in self.references:
                    raise KeyError(
                        f"fragment {fragment_id} references unknown tensor "
                        f"{view.name!r}"
                    )
            # Mirror of the expectation construction in
            # `_csrda_merge_exchange` (geometry + semantic identity,
            # coupled_sparse_rda.py:2069-2078). param_dtype comes from
            # the DECLARED source above (the trainer fingerprints its
            # CPU shadow params -- fp32 under rda_cpu_f32); with nothing
            # declared it falls back to the ref dtype (params aliased to
            # refs). A wrong pairing forks here LOUDLY as a semantic-hash
            # refusal, never silently.
            key_geometry = tuple(
                (
                    view.key,
                    int(view.select(self.references[view.name]).numel()),
                    (
                        wire.LANE_SENSITIVE
                        if view.name in self.sensitive_names
                        else wire.LANE_NORMAL
                    ),
                    self.param_dtypes.get(
                        view.name, str(self.references[view.name].dtype)
                    ),
                    str(self.references[view.name].dtype),
                )
                for view in views
            )
            geometry = wire.geometry_hash(
                [(key, numel, lane) for key, numel, lane, _pd, _rd in key_geometry],
                block_size=config.block_size,
                value_bits=config.value_bits,
            )
            # ALL FOUR variants of the semantic identity: force_fresh_only
            # is a per-round semantic field (coupled_sparse_rda.py:1895),
            # never hardcoded (#8), and the sensitive_names FIELD depends
            # on the PRODUCER CONVENTION (stage-4 live finding): the
            # production async wrapper fingerprints the per-fragment
            # sensitive KEY set (async_coupled_sparse_rda.py:381-393 +
            # 485-498), while a direct collective call fingerprints the
            # global NAME set. Lanes and geometry are identical either
            # way; a round's actual (convention, ffo) is recovered by
            # matching its committed semantic_hash against the four.
            sensitive_keys = frozenset(
                view.key
                for view in views
                if view.name in self.sensitive_names
            )
            semantic_variants = []
            for fields_sensitive in (self.sensitive_names, sensitive_keys):
                for ffo in (False, True):
                    semantic_variants.append(
                        wire.semantic_hash(
                            csrda_semantic_fields(
                                config=config,
                                force_fresh_only=ffo,
                                sensitive_names=fields_sensitive,
                                key_geometry=key_geometry,
                                param_dtype="per-key",
                                ref_dtype="per-key",
                            )
                        )
                    )
            anchor = anchors.get(fragment_id, 0)
            state = _FragmentState(
                fragment_id,
                views,
                key_order,
                geometry,
                semantic_variants[0],
                semantic_variants[1],
                self._genesis_chain(fragment_id, anchor=anchor),
                anchor=anchor,
                halt=halts.get(fragment_id, 0),
                key_geometry=key_geometry,
                semantic_hash_keys=semantic_variants[2],
                semantic_hash_keys_ffo=semantic_variants[3],
                operator_skips=skips.get(fragment_id, ()),
            )
            self._fragments[fragment_id] = state
            self._refresh_leaf(state)
        # Operator skips are NOT settled here (the tree lane's Review Track
        # B r1 P1 twin): a construction-time settle advanced the cursor
        # past a checkpoint's saved cursor (checkpoint at anchor R, skip
        # configured at R+1 -- the only hatch for a round tombstoned
        # before tombstone journaling existed) and load_state_dict then
        # refused the saved R as "stale", so the restart was impossible
        # exactly when the hatch was needed. The owner (the daemon, in the
        # scan pass after load_on_start) calls settle_operator_skips();
        # direct users call it after any restore. No traffic is needed
        # for the settle, so nothing wedges.

    # ------------------------------------------------------------ identity --
    def _genesis_chain(self, fragment_id: int, *, anchor: int = 0) -> bytes:
        digest = hashlib.blake2b(digest_size=32)
        digest.update(_CHAIN_DOMAIN)
        digest.update(self.generation.encode("utf-8"))
        digest.update(int(fragment_id).to_bytes(8, "little"))
        if int(anchor) != 0:
            # Mid-run genesis: the chain lineage starts AT the anchor and
            # says so. anchor == 0 keeps the historical chain bytes
            # exactly (step-0 genesis checkpoints stay loadable).
            digest.update(b"anchor")
            digest.update(int(anchor).to_bytes(8, "little"))
        return digest.digest()

    def _identity(self, state: _FragmentState) -> RootIdentity:
        return RootIdentity(
            generation=self.generation,
            lane=self.lane,
            fragment=str(state.fragment_id),
            cursor=int(state.cursor),
            semantic=int(state.semantic_hash),
            # B6: constructor-supplied (0 = pre-assignment genesis).
            assignment_revision=self.assignment_revision,
            abi=int(self._abi),
        )

    def _fragment_slices(self, state: _FragmentState):
        refs = {
            view.key: view.select(self.references[view.name])
            for view in state.views
        }
        moms = {
            view.key: view.select(self.momentum[view.name])
            for view in state.views
        }
        return refs, moms

    def _refresh_leaf(self, state: _FragmentState) -> bytes:
        refs, moms = self._fragment_slices(state)
        leaf = csrda_fragment_leaf(
            self._identity(state),
            key_order=state.key_order,
            references=refs,
            momentum=moms,
        )
        self._book.update_leaf(self._identity(state).leaf_id(), leaf)
        return leaf

    # ------------------------------------------------------------ consume ---
    def submit(self, blob: bytes) -> int:
        """Buffer one committed CSRR blob; apply every now-contiguous round.

        Returns the number of boundaries applied (0 when the blob only fills
        the reorder buffer, or when it is an exact byte-identical redelivery
        of already-decided history, accepted silently -- B7). A DIFFERENT
        payload at a decided boundary raises EquivocationError; decided
        history otherwise never re-applies.
        """
        raw = bytes(blob)
        try:
            result = wire.decode_result(raw)
        except wire.CsrdaWireError as exc:
            raise TrackerReplayError(f"malformed CSRR blob: {exc}") from exc
        state = self._fragments.get(int(result.fragment_id))
        if state is None:
            raise TrackerReplayError(
                f"blob addresses unknown fragment {result.fragment_id}"
            )
        boundary = int(result.boundary_index)
        if 1 <= boundary <= state.anchor:
            # Phase C anchor: pre-genesis history, already folded into the
            # genesis references/momentum. Identity still verifies (a
            # foreign-config stream must scream even pre-anchor), then the
            # record is skipped as already-applied -- counted, never a
            # hole, never an equivocation.
            self._verify_round_identity(state, result)
            self.pre_anchor_skipped += 1
            return 0
        if state.halt and boundary > state.halt:
            self.halt_deferred += 1
            raise BeyondHaltError(
                f"fragment {state.fragment_id} boundary {boundary} is beyond "
                f"the halt ceiling {state.halt}; held for a later pass"
            )
        digest = _settled_digest(raw)
        if self._admit(state, boundary, digest) == "duplicate":
            return 0
        self._verify_round_identity(state, result)
        state.pending[boundary] = (_PENDING_BLOB, raw, result, digest)
        return self._drain(state)

    def submit_terminal(self, fragment_id: int, boundary: int, kind: str) -> int:
        """Record a relay decision that settled `boundary` WITHOUT a payload.

        `kind` is one of TERMINAL_KINDS ({terminal, poison}; "expired" is
        telemetry, routed daemon-side — see TERMINAL_KINDS). The
        cursor advances through the decision exactly like live replay's
        settled-terminal semantics (coupled_sparse_rda.py:2191-2198: the
        contiguous decided prefix includes durably-justified terminal
        skips), state is untouched, the decision is durably recorded, and
        committed payloads AFTER the terminal boundary proceed normally.
        Returns the number of boundaries settled (0 while buffering, or on
        an exact idempotent redelivery of the same decision -- B7).
        """
        kind = str(kind)
        if kind not in TERMINAL_KINDS:
            raise TrackerReplayError(
                f"unknown terminal decision kind {kind!r}; expected one of "
                f"{TERMINAL_KINDS}"
            )
        state = self._fragments.get(int(fragment_id))
        if state is None:
            raise TrackerReplayError(
                f"decision addresses unknown fragment {fragment_id}"
            )
        boundary = int(boundary)
        if 1 <= boundary <= state.anchor:
            # Pre-anchor decision: pre-genesis history (see submit).
            self.pre_anchor_skipped += 1
            return 0
        if state.halt and boundary > state.halt:
            self.halt_deferred += 1
            raise BeyondHaltError(
                f"fragment {state.fragment_id} terminal at boundary "
                f"{boundary} is beyond the halt ceiling {state.halt}; held"
            )
        digest = _settled_digest(_decision_marker(kind, boundary))
        if self._admit(state, boundary, digest) == "duplicate":
            return 0
        state.pending[boundary] = (_PENDING_DECISION, kind, digest)
        return self._drain(state)

    def _admit(self, state: _FragmentState, boundary: int, digest: bytes) -> str:
        """B7 retry-vs-equivocation gate. Returns "new" | "duplicate".

        An EXACT duplicate of a decided (settled or buffered) record is
        idempotent redelivery -- forwarder/failover replays require it --
        and is accepted silently. A DIFFERENT payload at the same boundary
        is a fork of committed history: EquivocationError, never a plain
        rejection. Only a resubmission older than the bounded settled
        window falls back to the plain settled-history refusal.
        """
        if boundary < 1:
            raise TrackerReplayError("boundary_index must be one-based")
        if boundary <= state.cursor:
            settled = state.settled.get(boundary)
            if settled is not None:
                if settled == digest:
                    self.idempotent_redeliveries += 1
                    return "duplicate"
                raise EquivocationError(
                    f"fragment {state.fragment_id} boundary {boundary} "
                    "equivocation: a DIFFERENT record arrived for settled "
                    "history (committed-stream fork)"
                )
            raise TrackerReplayError(
                f"fragment {state.fragment_id} boundary {boundary} is already "
                f"settled (cursor {state.cursor}) and older than the "
                f"{SETTLED_WINDOW}-record settled window; committed history "
                "never re-applies"
            )
        pending = state.pending.get(boundary)
        if pending is not None:
            if pending[-1] == digest:
                self.idempotent_redeliveries += 1
                return "duplicate"
            raise EquivocationError(
                f"fragment {state.fragment_id} boundary {boundary} "
                "equivocation: a DIFFERENT record arrived for a buffered "
                "boundary (committed-stream fork)"
            )
        return "new"

    def _record_settled(self, state: _FragmentState, boundary: int, digest: bytes) -> None:
        state.settled[boundary] = digest
        while len(state.settled) > SETTLED_WINDOW:
            state.settled.popitem(last=False)

    def _drain(self, state: _FragmentState) -> int:
        applied = 0
        while True:
            next_boundary = state.cursor + 1
            if next_boundary in state.pending:
                # A REAL record always wins over an operator skip for the
                # same boundary (the hatch covers ABSENT evidence only).
                entry = state.pending.pop(next_boundary)
                if entry[0] == _PENDING_BLOB:
                    self._apply(state, next_boundary, entry[1], entry[2])
                else:
                    self._settle_decision(state, next_boundary, entry[1])
                self._record_settled(state, next_boundary, entry[-1])
                applied += 1
                continue
            if next_boundary in state.operator_skips:
                # Stage 6 escape hatch: settle the boundary as an
                # operator-decreed skip -- chained and recorded under its
                # own kind, counted, NEVER a hole or equivocation. A real
                # record arriving later hits the settled window and
                # raises the loud B7 equivocation (the operator asserted
                # wrongly -- that must scream).
                self._settle_decision(state, next_boundary, OPERATOR_SKIP_KIND)
                self._record_settled(
                    state,
                    next_boundary,
                    _settled_digest(
                        _decision_marker(OPERATOR_SKIP_KIND, next_boundary)
                    ),
                )
                self.operator_skips_applied += 1
                applied += 1
                continue
            break
        return applied

    def settle_operator_skips(self) -> int:
        """Settle every head-contiguous operator-decreed skip (stage 6).

        Drains run on submits; a fragment whose ONLY missing boundaries
        are operator skips would otherwise wait forever for traffic that
        never comes. Construction never settles (see __init__): the
        daemon calls this once per scan pass -- AFTER load_on_start on a
        restart, on the first pass of a fresh state dir -- and direct
        users call it after any restore. Idempotent; returns the number
        of boundaries settled."""
        return sum(self._drain(state) for state in self._fragments.values())

    def _round_force_fresh_only(self, state: _FragmentState, result) -> bool:
        """Decode the round's force_fresh_only flag from its semantic hash.

        The flag is one of csrda_semantic_fields
        (coupled_sparse_rda.py:1895); the committed hash therefore encodes
        it, and matching against both precomputed variants recovers it
        per round (#8) instead of hardcoding False.
        """
        semantic = int(result.semantic_hash)
        if semantic in (state.semantic_hash, state.semantic_hash_keys):
            return False
        if semantic in (
            state.semantic_hash_ffo, state.semantic_hash_keys_ffo
        ):
            return True
        raise TrackerReplayError(
            f"fragment {state.fragment_id} semantic hash mismatch "
            "(apply ABI / config / dtype / sensitive-convention "
            "disagreement; run scripts/tracker_semantic_diag.py)"
        )

    def _verify_round_identity(self, state: _FragmentState, result) -> None:
        if int(result.geometry_hash) != state.geometry_hash:
            raise TrackerReplayError(
                f"fragment {state.fragment_id} geometry hash mismatch"
            )
        # Raises on a hash matching neither force_fresh_only variant.
        self._round_force_fresh_only(state, result)
        if int(result.topology_digest) != self.topology_digest:
            raise TrackerReplayError(
                f"fragment {state.fragment_id} topology digest mismatch"
            )

    def _settle_decision(self, state: _FragmentState, boundary: int, kind: str) -> None:
        # A payload-less decision leaves the references untouched, so the
        # watermark it settles carries the SAME ref hash as the previous
        # one -- propagate it so contributors reporting this watermark
        # stay verifiable (a missing entry would only downgrade to
        # "unverifiable", never a false fork).
        # A payload-less decision is a durably fenced boundary: the fleet
        # folds nothing into its chain for it (csrda_client
        # _fold_chain_links skips boundaries with no link), so the chain
        # carries over unchanged and answers for this watermark too.
        if state.apply_chain is not None:
            self._remember_chain(state, boundary, state.apply_chain)
            self._apply_operator_reset(state, boundary)
        state.cursor = boundary
        chain = hashlib.blake2b(digest_size=32)
        chain.update(_CHAIN_DOMAIN)
        chain.update(state.chain)
        # Domain-separated from payload bytes: every committed CSRR blob
        # starts with the wire magic, never with this marker.
        chain.update(_decision_marker(kind, boundary))
        state.chain = chain.digest()
        state.decisions[boundary] = kind
        self._refresh_leaf(state)

    @staticmethod
    def _remember_chain(state: _FragmentState, seq: int, value: int) -> None:
        state.chain_marks[int(seq)] = int(value)
        while len(state.chain_marks) > REF_HASH_WINDOW:
            state.chain_marks.popitem(last=False)

    def apply_chains(self) -> dict[int, int | None]:
        """Per-fragment apply-digest chain as of the cursor (None = not yet
        adopted for a mid-run genesis)."""
        return {fid: state.apply_chain for fid, state in self._fragments.items()}

    def _advance_apply_chain(self, state: _FragmentState, boundary: int, raw: bytes) -> None:
        if state.apply_chain is None:
            return
        state.apply_chain = apply_chain_step(
            state.apply_chain, state.fragment_id, boundary, raw
        )
        self._remember_chain(state, boundary, state.apply_chain)
        self._apply_operator_reset(state, boundary)

    def _apply_operator_reset(self, state: _FragmentState, boundary: int) -> None:
        """Operator-declared fleet chain reset at `boundary` (a resume from
        a shared checkpoint restarts every trainer's chain at 0 with the
        settled watermark = boundary): the tracker's chain becomes 0 as of
        that watermark."""
        if int(boundary) in self.chain_reset_boundaries:
            state.apply_chain = 0
            self._remember_chain(state, boundary, 0)

    def own_ref_hash(self, fragment_id: int) -> int:
        """The trainer's exact ``_csrda_ref_hash`` over this fragment's
        CURRENT references (== the hash the fleet reports at the cursor's
        watermark). Diagnostics / tests; the apply path computes it from
        the encode it already performs."""
        state = self._fragments[int(fragment_id)]
        refs, _moms = self._fragment_slices(state)

        class _Enc:
            ref_views = refs

        return int(_csrda_ref_hash(_Enc(), state.key_order))

    def _verify_apply_chain(self, state: _FragmentState, boundary: int, result) -> None:
        """Live tripwire (RefHashForkError): prove, per round, that this
        tracker folded exactly the fleet's committed stream.

        Each contributor's (applied_seq, ref_hash) pair is the box's apply
        chain at ITS settled watermark; it is checked against the ring
        entry for that watermark. Contributors at watermarks the ring does
        not hold are skipped (never a fork claim without proof); a round
        with no comparable contributor counts as unverifiable. A fragment
        whose chain is unknown (mid-run genesis) ADOPTS the unanimous
        chain of the contributors sitting exactly at its cursor."""
        if self.ref_hash_mode == "off":
            return
        seqs = getattr(result, "applied_seqs", None)
        hashes = getattr(result, "ref_hashes", None)
        if seqs is None or hashes is None or len(hashes) == 0 or len(seqs) != len(hashes):
            self.ref_hash_unverifiable += 1
            return
        box_ids = getattr(result, "box_ids", None)
        # ELECTORATE: owners only (box id < owner_world) when the roster is
        # declared -- the trainer's and the relay's own rule. Learners /
        # joiners / re-entrants never arbitrate.
        electorate = list(range(len(hashes)))
        if self.owner_world is not None:
            if box_ids is None or len(box_ids) != len(hashes):
                self.ref_hash_unverifiable += 1
                return
            electorate = [i for i in electorate if int(box_ids[i]) < self.owner_world]
            if not electorate:
                self.ref_hash_no_owner_votes += 1
                self.ref_hash_unverifiable += 1
                return
        # Votes per watermark: seq -> {chain: count}.
        votes: dict[int, dict[int, int]] = {}
        for i in electorate:
            tally = votes.setdefault(int(seqs[i]), {})
            tally[int(hashes[i])] = tally.get(int(hashes[i]), 0) + 1
        if state.apply_chain is None:
            # Adoption (mid-run genesis / legacy checkpoint): a UNANIMOUS
            # electorate of >= 2 votes sitting exactly at the cursor seeds
            # the chain. Singletons and split votes never seed.
            tally = votes.get(state.cursor, {})
            if len(tally) == 1 and next(iter(tally.values())) >= 2:
                state.apply_chain = next(iter(tally))
                self._remember_chain(state, state.cursor, state.apply_chain)
                self.ref_hash_adopted += 1
            else:
                self.ref_hash_unverifiable += 1
            return
        compared = 0
        boxes = 0
        forks: list[str] = []
        for seq, tally in sorted(votes.items()):
            expect = state.chain_marks.get(seq)
            if expect is None:
                continue  # a watermark the ring cannot answer for
            # Plurality with a unique winner (csrda_client.verify_replay_
            # ref_hash); a tie carries no verdict.
            ranked = sorted(tally.items(), key=lambda kv: (-kv[1], kv[0]))
            if len(ranked) > 1 and ranked[0][1] == ranked[1][1]:
                continue
            winner, count = ranked[0]
            if winner == 0 and expect != 0:
                # Fresh-root signature: every trainer constructs its chain
                # at 0 (fleet resume / generation roll). Never a fork;
                # counted and alarmed by the daemon so the operator can
                # declare the reset boundary (MESH_TRACKER_CHAIN_RESET_STEPS).
                self.ref_hash_reset_suspected += 1
                self.last_ref_hash_fork = (
                    f"APPLY-CHAIN RESET SUSPECTED fragment {state.fragment_id} "
                    f"boundary {boundary}: {count} owner vote(s) at watermark {seq} "
                    f"report chain 0 while the tracker holds {expect:016x}"
                )
                continue
            compared += 1
            boxes += count
            if winner != expect:
                forks.append(
                    f"seq={seq} owners={count} fleet={winner:016x} tracker={expect:016x}"
                )
        if compared == 0:
            self.ref_hash_unverifiable += 1
            return
        if forks:
            self.ref_hash_forks += 1
            message = (
                f"APPLY-CHAIN FORK fragment {state.fragment_id} boundary {boundary}: "
                f"the owner plurality at {len(forks)}/{compared} watermark(s) disagrees "
                "with the tracker's apply chain -- the tracker did NOT fold the "
                f"fleet's committed stream ({'; '.join(forks[:4])}"
                f"{'; ...' if len(forks) > 4 else ''})"
            )
            self.last_ref_hash_fork = message
            if self.ref_hash_mode == "refuse":
                raise RefHashForkError(message)
            return
        self.ref_hash_verified += 1
        self.ref_hash_boxes_verified += boxes

    def _apply(self, state: _FragmentState, boundary: int, raw: bytes, result) -> None:
        enc = _encode_fragment_lanes(
            parameters=self._parameters,
            fragment_views=state.views,
            sensitive_names=self.sensitive_names,
            references=self.references,
            debts=self._debts,
            momentum_buffers=self.momentum,
            boundary_index=boundary,
            config=self.config,
            # Replay/excluded shape: no packets, exact-zero transmitted
            # reconstructions -- the trainer's own ordered-replay call.
            encode_packets=False,
        )
        # Live tripwire BEFORE any mutation: a proven fork refuses here and
        # leaves references, momentum, cursor and chain untouched.
        self._verify_apply_chain(state, boundary, result)
        merged = _csrda_merged_from_result(
            result,
            enc,
            key_order=state.key_order,
            config=self.config,
            boundary_index=boundary,
        )
        metrics = _apply_merged_fragment(
            enc,
            fragment_views=state.views,
            fresh_merged=merged[0],
            debt_merged=merged[1],
            rda_metrics=merged[2],
            peer_alignment_stats=merged[3],
            boundary_index=boundary,
            config=self.config,
            # Per-round, decoded from the committed semantic hash (#8) --
            # a fresh-only round replays as a fresh-only apply.
            force_fresh_only=self._round_force_fresh_only(state, result),
            debt_pressure_ages=None,
            included=False,
        )
        # Permanent-non-contributor debt discard (the fetch-only follower
        # contract): banked exclusion drift shapes nothing here. With
        # aliased params the delta is exactly zero anyway; this pins the
        # invariant against any nonzero momentum-debt-credit configuration.
        for key in state.key_order:
            enc.debt_views[key].zero_()
        state.cursor = boundary
        chain = hashlib.blake2b(digest_size=32)
        chain.update(_CHAIN_DOMAIN)
        chain.update(state.chain)
        chain.update(raw)
        state.chain = chain.digest()
        self._advance_apply_chain(state, boundary, raw)
        state.decisions[boundary] = "committed"
        self.last_metrics[state.fragment_id] = metrics
        self._refresh_leaf(state)

    # ------------------------------------------------------------- fencing --
    def require_settled(self, fragment_id: int, boundary: int) -> None:
        """Raise CursorGapError naming the missing boundaries, never skip."""
        state = self._fragments[int(fragment_id)]
        if state.cursor >= int(boundary):
            return
        missing = [
            b
            for b in range(state.cursor + 1, int(boundary) + 1)
            if b not in state.pending
        ]
        raise CursorGapError(
            f"fragment {fragment_id} settled through {state.cursor}, "
            f"boundary {boundary} requires missing committed rounds "
            f"{missing[:8]}{'...' if len(missing) > 8 else ''}"
        )

    def cursors(self) -> dict[int, int]:
        return {fid: state.cursor for fid, state in self._fragments.items()}

    def anchors(self) -> dict[int, int]:
        """Per-fragment mid-run genesis anchors (all zero = step-0 genesis)."""
        return {fid: state.anchor for fid, state in self._fragments.items()}

    def halts(self) -> dict[int, int]:
        """Per-fragment halt ceilings (all zero = no compare cut)."""
        return {fid: state.halt for fid, state in self._fragments.items()}

    def lift_halts(self) -> dict[int, int]:
        """Clear every fragment's halt ceiling in place and return the
        ceilings that were lifted ({} when none was set).

        The halt is a RUNTIME lever, never checkpoint identity (see
        __init__): lifting it in-process is exactly what an unhalted
        restart over the same checkpoint does. Used by the daemon's
        generation-roll resume, which replays the old run up to the cut
        under the ceiling and then continues the new run past it.
        Refuses while any round is buffered (a pending gap under the
        ceiling is unsettled state the lift must not paper over)."""
        gapped = {
            fid: sorted(state.pending)
            for fid, state in self._fragments.items()
            if state.pending
        }
        if gapped:
            raise PendingGapError(
                "refusing to lift halt ceilings while undecided gaps are "
                f"buffered: {gapped}"
            )
        lifted = {
            fid: int(state.halt)
            for fid, state in self._fragments.items()
            if state.halt
        }
        for state in self._fragments.values():
            state.halt = 0
        return lifted

    def pending_boundaries(self, fragment_id: int) -> tuple[int, ...]:
        return tuple(sorted(self._fragments[int(fragment_id)].pending))

    def decisions(self, fragment_id: int) -> dict[int, str]:
        """Settled decision record: boundary -> 'committed' | terminal kind."""
        return dict(self._fragments[int(fragment_id)].decisions)

    def input_chain(self, fragment_id: int) -> bytes:
        """Level-1 input-continuity chain: blake2b over committed bytes."""
        return self._fragments[int(fragment_id)].chain

    def fragment_leaf(self, fragment_id: int) -> bytes:
        state = self._fragments[int(fragment_id)]
        return self._book.leaf(self._identity(state).leaf_id())

    def recompute_fragment_leaf(self, fragment_id: int) -> bytes:
        """Recompute the dirty leaf from current state (the incremental op)."""
        return self._refresh_leaf(self._fragments[int(fragment_id)])

    def root(self) -> str:
        return self._book.root()

    def advance_assignment_revision(self, revision: int) -> bool:
        """Deliberate labeled cut (C6): adopt a HIGHER active assignment
        revision mid-run and relabel every fragment leaf under it.

        Driven by the daemon's RTYPE_ASSIGNMENT ingest (the tap journals
        the authority's real PENDING->ACTIVE flip). NO state discard:
        csrda replay state is revision-independent — only the
        RootIdentity label changes, so pre-cut and post-cut roots never
        compare equal. Regression refuses (a stale/replayed record must
        never relabel roots backwards); equal revision is an idempotent
        no-op. Returns True when the revision actually advanced."""
        revision = int(revision)
        if revision < self.assignment_revision:
            raise TrackerReplayError(
                f"assignment revision regression: journaled {revision} < "
                f"current {self.assignment_revision}; revisions only "
                "ever advance within a generation"
            )
        if revision == self.assignment_revision:
            return False
        self.assignment_revision = revision
        for state in self._fragments.values():
            self._refresh_leaf(state)
        return True

    # -------------------------------------------------------- self-ckpt -----
    def state_dict(self) -> dict:
        # #9 refuse-with-flag contract: a checkpoint that silently drops
        # buffered committed records would lose decided history across
        # restart. Saving refuses LOUDLY while any gap exists; drain (or
        # settle terminals) first.
        gapped = {
            fid: sorted(state.pending)
            for fid, state in self._fragments.items()
            if state.pending
        }
        if gapped:
            raise PendingGapError(
                "refusing to checkpoint while undecided gaps are buffered "
                f"(pending_gap flag): {gapped}; settle the missing "
                "boundaries first"
            )
        return {
            "schema": CHECKPOINT_SCHEMA,
            "generation": self.generation,
            "lane": self.lane,
            "abi": dict(self.abi_fingerprint),
            # B6 identity completeness: revision + expected-roster digest.
            "assignment_revision": self.assignment_revision,
            "roster_digest": self.roster_digest.hex(),
            "semantic_hashes": {
                fid: state.semantic_hash for fid, state in self._fragments.items()
            },
            "geometry_hashes": {
                fid: state.geometry_hash for fid, state in self._fragments.items()
            },
            "topology_digest": self.topology_digest,
            "references": {
                name: tensor.detach().clone()
                for name, tensor in self.references.items()
            },
            "momentum": {
                name: tensor.detach().clone()
                for name, tensor in self.momentum.items()
            },
            "cursors": {
                fid: int(state.cursor) for fid, state in self._fragments.items()
            },
            # Phase C anchor identity: which boundary each fragment's
            # genesis was settled through (all zero = step-0 genesis; old
            # checkpoints without the key load as all-zero).
            "anchors": {
                fid: int(state.anchor) for fid, state in self._fragments.items()
            },
            "pre_anchor_skipped": int(self.pre_anchor_skipped),
            "chains": {
                fid: state.chain.hex() for fid, state in self._fragments.items()
            },
            # Live apply-chain tripwire state (the trainer's chain as of the
            # cursor; None = mid-run genesis not yet adopted). Old
            # checkpoints without the key load as None and re-adopt.
            "apply_chains": {
                fid: state.apply_chain for fid, state in self._fragments.items()
            },
            "decisions": {
                fid: dict(state.decisions)
                for fid, state in self._fragments.items()
            },
            # B7: the settled-record digest window survives restart, so
            # redelivery-vs-equivocation classification does too.
            "settled_digests": {
                fid: {
                    int(b): digest.hex()
                    for b, digest in state.settled.items()
                }
                for fid, state in self._fragments.items()
            },
        }

    def load_state_dict(
        self,
        state: Mapping,
        *,
        generation_roll: bool = False,
        new_generation: str | None = None,
    ) -> None:
        """Restore a self-checkpoint.

        Loading OLDER state within the same generation is ALWAYS refused
        (B7b). Deliberate rewind is a GENERATION ROLL (STATELESS_FLEET §6:
        rollback = generation roll + journal cut): pass
        ``generation_roll=True`` plus a ``new_generation`` id that differs
        from the current one; on success the tracker continues under the
        new generation identity, so pre-roll and post-roll roots are never
        comparable.
        """
        if generation_roll:
            if not new_generation or str(new_generation) == self.generation:
                raise TrackerReplayError(
                    "a generation roll requires a NEW generation id "
                    f"different from the current {self.generation!r} "
                    "(STATELESS_FLEET §6: rollback = generation roll + "
                    "journal cut)"
                )
        elif new_generation is not None:
            raise TrackerReplayError(
                "new_generation is only meaningful with generation_roll=True"
            )
        if int(state.get("schema", -1)) != CHECKPOINT_SCHEMA:
            raise TrackerReplayError(
                f"unsupported tracker checkpoint schema {state.get('schema')}"
            )
        if str(state.get("generation")) != self.generation or str(
            state.get("lane")
        ) != self.lane:
            raise TrackerReplayError(
                "tracker checkpoint generation/lane mismatch"
            )
        if int(state.get("topology_digest", -1)) != self.topology_digest:
            raise TrackerReplayError("tracker checkpoint topology mismatch")
        # B6: revision and roster are part of the checkpoint identity.
        # C6 refinement: a checkpoint saved AHEAD of the constructed
        # (genesis) revision is legal — journaled RTYPE_ASSIGNMENT cuts
        # advance the revision after construction, and the segments that
        # carried them sit BEHIND the saved ingest cursors (they will
        # not replay). Adopt the saved revision; a checkpoint BEHIND the
        # constructed revision still refuses (mismatched genesis).
        _saved_rev = int(state.get("assignment_revision", -1))
        if _saved_rev < self.assignment_revision:
            raise TrackerReplayError(
                "tracker checkpoint assignment revision mismatch: saved "
                f"{state.get('assignment_revision')} < constructed "
                f"{self.assignment_revision}"
            )
        if _saved_rev > self.assignment_revision:
            # Leaves are refreshed at the end of this restore, so the
            # relabel lands exactly once.
            self.assignment_revision = _saved_rev
        if str(state.get("roster_digest")) != self.roster_digest.hex():
            raise TrackerReplayError(
                "tracker checkpoint expected-roster mismatch"
            )
        # #11: a checkpoint written under a different numeric ABI (torch
        # build, thread config, platform) is not bitwise-continuable.
        saved_abi = dict(state.get("abi") or {})
        if saved_abi != self.abi_fingerprint:
            raise TrackerReplayError(
                f"tracker checkpoint numeric ABI mismatch: saved {saved_abi} "
                f"!= current {self.abi_fingerprint}"
            )
        # Phase C anchor identity: a checkpoint written under a DIFFERENT
        # mid-run genesis anchor never loads -- the two trackers replay
        # different history suffixes over different genesis bases. A
        # pre-anchor checkpoint (no "anchors" key) parses as all-zero, so
        # an anchored construction refuses it fail-closed.
        saved_anchors = {
            int(fid): int(value)
            for fid, value in dict(state.get("anchors") or {}).items()
        }
        for fid, frag in self._fragments.items():
            if saved_anchors.get(fid, 0) != frag.anchor:
                raise TrackerReplayError(
                    f"tracker checkpoint anchor mismatch: fragment {fid} "
                    f"saved anchor {saved_anchors.get(fid, 0)} != "
                    f"constructed {frag.anchor} (mismatched genesis)"
                )
        for fid, frag in self._fragments.items():
            if int(state["semantic_hashes"][fid]) != frag.semantic_hash:
                raise TrackerReplayError(
                    f"fragment {fid} semantic hash changed across restart"
                )
            if int(state["geometry_hashes"][fid]) != frag.geometry_hash:
                raise TrackerReplayError(
                    f"fragment {fid} geometry hash changed across restart"
                )
            if frag.pending:
                raise TrackerReplayError(
                    "cannot restore over buffered undecided rounds"
                )
            # #9 monotonic guard: an OLDER checkpoint never loads within
            # the SAME generation (B7b). Deliberate rewind is a generation
            # roll + journal cut (STATELESS_FLEET §6).
            if int(state["cursors"][fid]) < frag.cursor and not generation_roll:
                raise TrackerReplayError(
                    f"stale checkpoint: fragment {fid} cursor "
                    f"{state['cursors'][fid]} < settled {frag.cursor}; "
                    "older state never loads within one generation -- "
                    "rewind deliberately via generation_roll=True with a "
                    "new_generation id"
                )
        if set(state["references"]) != set(self.references) or set(
            state["momentum"]
        ) != set(self.references):
            raise TrackerReplayError("tracker checkpoint tensor roster mismatch")
        for name, ref in self.references.items():
            saved = state["references"][name]
            if saved.dtype != ref.dtype or saved.shape != ref.shape:
                raise TrackerReplayError(
                    f"reference {name!r} dtype/shape changed across restart"
                )
            # #9: momentum gets the SAME dtype/shape fencing references
            # have. The replicated-state ABI is fp32 momentum; a bf16
            # momentum silently upcast by copy_ would fork the recurrence.
            saved_mom = state["momentum"][name]
            mom = self.momentum[name]
            if saved_mom.dtype != mom.dtype or saved_mom.shape != mom.shape:
                raise TrackerReplayError(
                    f"momentum {name!r} dtype/shape changed across restart "
                    f"({saved_mom.dtype}/{tuple(saved_mom.shape)} vs "
                    f"{mom.dtype}/{tuple(mom.shape)}); never silently upcast"
                )
        for name, ref in self.references.items():
            ref.copy_(state["references"][name])
            self.momentum[name].copy_(state["momentum"][name])
        if generation_roll:
            # B7b: the roll happens ONLY once the restore is committed to
            # succeed -- leaves refresh below under the NEW identity, so
            # rolled roots never compare against pre-roll roots. The book
            # is rebuilt: leaf ids are generation-scoped and the old
            # generation's leaves must not linger in the aggregate.
            self.generation = str(new_generation)
            self._book = MerkleRootBook(header=self.roster_digest)
        self.pre_anchor_skipped = int(state.get("pre_anchor_skipped", 0))
        saved_decisions = state.get("decisions") or {}
        saved_settled = state.get("settled_digests") or {}
        saved_apply_chains = state.get("apply_chains")
        for fid, frag in self._fragments.items():
            frag.cursor = int(state["cursors"][fid])
            frag.chain = bytes.fromhex(state["chains"][fid])
            # Apply-chain tripwire: restore the chain as of the cursor; a
            # checkpoint predating the key (or a mid-run genesis that never
            # adopted) restarts as unknown and re-adopts from the fleet.
            saved_chain = None
            if isinstance(saved_apply_chains, Mapping):
                saved_chain = saved_apply_chains.get(fid)
            frag.apply_chain = int(saved_chain) if saved_chain is not None else None
            if generation_roll:
                # A generation roll restarts every trainer from a shared
                # checkpoint with a fresh chain root (csrda_client
                # constructs chains at 0); the tracker's chain as of the
                # roll cut is 0 too.
                frag.apply_chain = 0
            frag.chain_marks = OrderedDict()
            if frag.apply_chain is not None:
                frag.chain_marks[frag.cursor] = frag.apply_chain
            frag.decisions = {
                int(b): str(kind)
                for b, kind in dict(saved_decisions.get(fid, {})).items()
            }
            frag.settled = OrderedDict(
                (int(b), bytes.fromhex(digest))
                for b, digest in sorted(
                    dict(saved_settled.get(fid, {})).items(),
                    key=lambda item: int(item[0]),
                )
            )
            self._refresh_leaf(frag)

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
