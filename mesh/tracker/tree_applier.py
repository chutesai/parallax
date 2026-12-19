"""Tracker-side tree-lane replay applier (STATELESS_FLEET.md §§2, 5; P7).

Maintains the tree lanes' reference trajectory by applying committed RESULT
wire bytes -- the canonical bf16 wire bytes every peer decodes -- through
the REAL production decode: ``mesh.runtime.backbone.client._from_wire``,
the one-line wrapper over ``aggregate.decode_payload`` that
``BackboneCollective.all_reduce_mean`` (client.py:701-768, the transport
every production tree plane rides) hands to ``TreeMeanPlane._apply_mean``
(px/tree_plane.py:525-590). The wire bytes are the tracker's canonical
choice because two wire-bytes appliers match bitwise, while the live
root's private fp32 mean does not survive the wire (see the G0
wire-vs-fp32 fixture). The px gossip ``TreeCollective._await_partials``
decode is byte-for-byte the same codec (bf16 bits reinterpreted, exact)
and tests pin the two transports' agreement.

The apply is the EXCLUDED path: ``refs += decoded mean`` -- exactly
``self.references[name].add_(mean.to(...))`` in ``_apply_mean``, which
updates references by the plain committed mean regardless of the round's
inclusion verdict (inclusion only shapes the PARAM correction, which is
trainer-private state the tracker never holds). References are fp32 (the
plane clones them fp32 at construction, tree_plane.py:157-160), so the
per-element fp32 add is thread-count independent and bitwise reproducible.

REFERENCE LAYOUT (one implementation, ``flatten_plane_references``): a
plane fragment's reference is the concatenation of its parameters'
flattened references in SORTED name order -- the order ``_reduce_fragment``
puts on the wire (``torch.cat([deltas[n].reshape(-1) for n in
sorted(deltas)])``, tree_plane.py:635) and slices the result back by
(:639-644). The tracker keys state by (plane, fragment) over that flat
vector.

ROUND LAW (``settled_round_horizon``): round ids are step-derived --
``round_id = completed // every + 1`` for a fragment due at
``completed % every == fragment % every`` (tree_plane.py:235-248), enqueued
by ``maybe_sync(completed)`` (c_sweep:37049) BEFORE the same step's
checkpoint drain request (c_sweep:39978), so at a committed step S the
plane's persisted ``round[f]`` (its enqueue watermark) equals the highest
due round at or below S; the horizon is computed through the plane's OWN
``due``/``round_id`` methods on a duck host, never re-derived. Note the
structural absence of round 1 for fragments due at ``completed % every ==
0``: ``completed`` starts at 1, so their first enqueued round is 2 and the
horizon at step 0 is 1 (the cursor starts settled there).

A tree round the relay settled without a result advances through
`submit_skip` with a recorded decision -- {terminal-skip, never-submitted}
-- so a skipped round can never silently block, and never silently jump,
the per-(plane, fragment) cursor. Operator-decreed skips (the
MESH_TRACKER_TREE_SKIP_ROUNDS hatch, kind ``operator-skip``) settle rounds
with ABSENT evidence exactly like the csrda hatch: a real record always
wins, one arriving after the skip settled raises the loud B7 equivocation.

TREE NONFINITE LAW (Review final review B5): the LIVE `_apply_mean`
(px/tree_plane.py:524-565, gen fb15f008) gates the committed mean BEFORE
it touches live state -- a nonfinite decoded mean is SKIPPED: metrics
bump, the round is simply not applied, prior references stay
authoritative. The tracker mirrors that law exactly: a nonfinite decoded
RESULT settles as a recorded ``nonfinite-skip`` DECISION -- references
bitwise untouched, cursor advanced as a decision, later rounds proceed --
never as an apply. Two appliers over the same committed bytes reach the
SAME skip decision (the mean is the committed fleet artifact), matching
every live box.

Phase C anchor + halt (mirrors csrda_applier): a mid-run genesis starts
each (plane, fragment) cursor at its ANCHOR round (rounds at or below it
are pre-genesis history already folded into the genesis references --
skipped as already-applied, counted ``pre_anchor_skipped``, never holes
or equivocations); a HALT ceiling raises TreeBeyondHaltError for rounds
above it (held upstream, never consumed) so the state freezes exactly at
a compare cut. The anchor is checkpoint identity (bound into the genesis
chain); the halt is a runtime lever.

Retry vs equivocation (Review final review B7): every settled round keeps a
bounded window of record digests; an exact byte-identical resubmission is
accepted silently as idempotent redelivery, a different payload at a
settled round raises TreeEquivocationError. Root identity (B6): the
constructor takes the active ``assignment_revision`` (default 0 =
pre-assignment genesis) bound into every leaf identity, and binds a digest
of the sorted expected (plane, fragment) roster into the aggregate root
header.

Ordering, restart, and numeric-ABI contracts mirror the csrda applier: a
gap buffers and refuses loudly (never skips), checkpoints refuse while
undecided gaps are buffered, loading older state within one generation is
always refused (deliberate rewind = generation roll + journal cut,
``load_state_dict(generation_roll=True, new_generation=...)``), and
process main pins torch threads; __init__ verifies (require_pinned_abi)
the fingerprint embedded in every leaf identity and checkpoint (#11).
"""

from __future__ import annotations

import hashlib
import sys
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from pathlib import Path

import torch

from mesh.tracker.roots import (
    MerkleRootBook,
    RootIdentity,
    abi_digest,
    require_pinned_abi,
    roster_digest,
    tree_leaf,
)

CHECKPOINT_SCHEMA = 2

_CHAIN_DOMAIN = b"mesh-tracker-tree-chain-v1"
_SETTLED_DOMAIN = b"mesh-tracker-tree-settled-v1"

# B7: settled-record digest window per (plane, fragment); rounds settle
# densely, so a bounded trailing window is a complete redelivery memory.
SETTLED_WINDOW = 4096

# Decision vocabulary. "committed" is recorded by a payload apply; the two
# skip kinds mirror the relay's no-result settlements: a round that reached
# a terminal decision, and a round the plane never submitted to at all.
SKIP_KINDS = ("terminal-skip", "never-submitted")

# B5: the applier's OWN decision for a delivered-but-nonfinite committed
# mean, mirroring live `_apply_mean`'s pre-mutation skip. NOT in
# SKIP_KINDS: it is never submitted from outside.
NONFINITE_SKIP = "nonfinite-skip"

# Operator-decreed skip (MESH_TRACKER_TREE_SKIP_ROUNDS): settled by the
# drain with ABSENT journaled evidence, under its own chained kind.
OPERATOR_SKIP_KIND = "operator-skip"

# Leaf semantic fingerprints: the tree wire codec identity per dtype. Two
# appliers decoding different wire dtypes must never produce comparable
# roots (px/tree_collective.py:46-57: every node in a fleet must agree).
_TREE_SEMANTIC = {"bf16": 3, "fp32": 4}

# Applier wire-dtype name -> the backbone codec label the relay stamps on
# a committed result (``rnd.dtype``: the FIRST contribution's header dtype,
# i.e. BackboneCollective.wire_dtype, "bf16" | "f32") and every fetcher
# decodes by (client.py:735/760 ``_from_wire(blob, self.wire_dtype)``).
_CODEC_DTYPE = {"bf16": "bf16", "fp32": "f32"}
_ELEMENT_BYTES = {"bf16": 2, "fp32": 4}

_PENDING_BLOB = "blob"
_PENDING_DECISION = "decision"


class TreeReplayError(RuntimeError):
    """A committed tree record violated the tracker's replay contract."""


class TreeCursorGapError(TreeReplayError):
    """A required round is missing from the contiguous decided prefix."""


class TreePendingGapError(TreeReplayError):
    """Refused to checkpoint while undecided gaps are buffered (#9)."""


class TreeEquivocationError(TreeReplayError):
    """A DIFFERENT payload arrived for an already-decided round (B7)."""


class TreeBeyondHaltError(TreeReplayError):
    """A round beyond the halt ceiling was offered: HELD upstream (the
    daemon keeps the segment cursor), never consumed, never a decision."""


def _settled_digest(data: bytes) -> bytes:
    """blake2b identity of one settled record's bytes (B7)."""
    return hashlib.blake2b(
        _SETTLED_DOMAIN + bytes(data), digest_size=32
    ).digest()


def _decision_marker(kind: str, round_index: int) -> bytes:
    return f"decision|{kind}|{int(round_index)}".encode("utf-8")


def _px_dir() -> str:
    return str(Path(__file__).resolve().parents[2] / "px")


def _load_tree_collective():
    """Import the REAL px tree collective (P7: no codec reimplementation).

    The deployed layout puts the px dir on sys.path (`import
    tree_collective` works directly, the way px modules import each other);
    in-repo, fall back to inserting the sibling px directory, mirroring the
    G0 fixture's loader.
    """
    try:
        import tree_collective
    except ImportError:
        px_dir = _px_dir()
        if px_dir not in sys.path:
            sys.path.insert(0, px_dir)
        import tree_collective
    return tree_collective


def _load_tree_plane():
    """Import the REAL px tree plane (its round law is the ONE law)."""
    try:
        import tree_plane
    except ImportError:
        px_dir = _px_dir()
        if px_dir not in sys.path:
            sys.path.insert(0, px_dir)
        import tree_plane
    return tree_plane


def _load_wire_decoder():
    """The production RESULT decoder: ``client._from_wire`` (the numpy
    codec ``aggregate.decode_payload`` behind ``BackboneCollective``).
    Imported lazily so a torch-only host fails LOUDLY at construction,
    never with a silently different codec."""
    from mesh.runtime.backbone.client import _from_wire

    return _from_wire


class _RoundLawHost:
    """Duck host for the unbound ``TreeMeanPlane.due`` / ``round_id``
    methods: they read only ``every`` and ``fragments``."""

    __slots__ = ("every", "fragments")

    def __init__(self, every: int, fragments: int):
        self.every = int(every)
        self.fragments = int(fragments)


def _round_law(every: int, fragments: int):
    if int(every) < 1 or int(fragments) < 1:
        raise ValueError("every and fragments must be >= 1")
    return _load_tree_plane().TreeMeanPlane, _RoundLawHost(every, fragments)


def settled_round_horizon(
    step: int, *, every: int, fragments: int
) -> dict[int, int]:
    """Per-fragment highest round id ENQUEUED by a plane whose last
    ``maybe_sync`` ran at completed step ``step`` -- exactly the plane's
    persisted ``round`` watermark (``_enqueue_due``, tree_plane.py:272-277;
    0 when no due step has occurred in ``[1, step]``, the fresh-plane
    value). Computed through the REAL plane methods (``TreeMeanPlane.due``
    and ``round_id`` on a duck host), never re-derived.
    """
    if int(step) < 0:
        raise ValueError("step must be >= 0")
    plane_cls, host = _round_law(every, fragments)
    horizon: dict[int, int] = {}
    for fragment in range(int(fragments)):
        settled = 0
        # ``every`` consecutive completed steps cover every fragment's
        # residue exactly once; walk down from ``step`` (completed >= 1).
        for completed in range(int(step), max(int(step) - int(every), 0), -1):
            if fragment in plane_cls.due(host, completed):
                settled = int(plane_cls.round_id(host, fragment, completed))
                break
        horizon[fragment] = settled
    return horizon


def first_round_ids(*, every: int, fragments: int) -> dict[int, int]:
    """Per-fragment round id of the FIRST round that can ever exist: the
    round of the first due completed step >= 1. A fragment due at
    ``completed % every == 0`` never sees round 1 (``completed`` starts at
    1, so its first round is 2); the tracker's cursor must start at
    ``first - 1`` or it waits forever for a round no relay ever births."""
    plane_cls, host = _round_law(every, fragments)
    out: dict[int, int] = {}
    for fragment in range(int(fragments)):
        first_due = next(
            c for c in range(1, int(every) + 1)
            if fragment in plane_cls.due(host, c)
        )
        out[fragment] = int(plane_cls.round_id(host, fragment, first_due))
    return out


def genesis_cursors(step: int, *, every: int, fragments: int) -> dict[int, int]:
    """The tracker cursor for a genesis cut at completed step ``step``:
    every round at or below it is decided history. ``max(persisted
    watermark, first_round - 1)`` -- the watermark once the plane has
    enqueued, the structural floor before that."""
    horizon = settled_round_horizon(step, every=every, fragments=fragments)
    first = first_round_ids(every=every, fragments=fragments)
    return {f: max(horizon[f], first[f] - 1) for f in horizon}


def flatten_plane_references(
    references: Mapping[str, torch.Tensor],
    fragment_names: Sequence[Sequence[str]],
) -> dict[int, torch.Tensor]:
    """{fragment: flat fp32 reference} in the plane's wire layout.

    Mirrors ``_reduce_fragment`` (tree_plane.py:635): the fragment's
    names in SORTED order, each reference flattened, concatenated. The
    plane's references are fp32 by construction; anything else refuses
    (a bf16 genesis could never match a live trajectory).
    """
    out: dict[int, torch.Tensor] = {}
    for fragment, names in enumerate(fragment_names):
        names = [str(n) for n in names]
        if not names:
            continue
        pieces = []
        for name in sorted(names):
            if name not in references:
                raise KeyError(
                    f"fragment {fragment} names {name!r} which the "
                    "references do not cover"
                )
            tensor = references[name]
            if tensor.dtype != torch.float32:
                raise ValueError(
                    f"tree reference {name!r} is {tensor.dtype}; live tree "
                    "references are fp32 (px/tree_plane.py:157-160)"
                )
            pieces.append(tensor.detach().cpu().reshape(-1))
        out[fragment] = torch.cat(pieces).contiguous().clone()
    return out


def build_tree_layout(
    fragment_names: Sequence[Sequence[str]],
    shapes: Mapping[str, Sequence[int]],
    model_dtypes: Mapping[str, str],
) -> dict[tuple[int, ...], tuple[dict, ...]]:
    """Per-fragment ordered layout entries ``{name, shape, dtype}`` in the
    flat wire order (sorted names) -- the map the pack exporter
    (mesh/tracker/pack_export.py ``parse_tree_layout``) slices a tracker
    tree reference back into model keys with. ``dtype`` is the MODEL
    parameter dtype of that key (the cast target: the live
    ``_apply_mean`` writes params at ``params[name].dtype``,
    tree_plane.py:585-590, while references stay fp32)."""
    out: dict = {}
    for fragment, names in enumerate(fragment_names):
        names = [str(n) for n in names]
        if not names:
            continue
        entries = []
        for name in sorted(names):
            dtype = str(model_dtypes[name])
            if not dtype.startswith("torch.") or not hasattr(
                torch, dtype[len("torch."):]
            ):
                raise ValueError(
                    f"tree layout {name!r} model dtype {dtype!r} is not a "
                    "torch dtype string"
                )
            entries.append({
                "name": name,
                "shape": [int(d) for d in shapes[name]],
                "dtype": dtype,
            })
        out[fragment] = tuple(entries)
    return out


def _validate_layout_entries(entries, *, numel: int, lane: str) -> tuple[dict, ...]:
    parsed: list[dict] = []
    total = 0
    for raw in entries:
        try:
            entry = {
                "name": str(raw["name"]),
                "shape": [int(d) for d in raw["shape"]],
                "dtype": str(raw["dtype"]),
            }
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"tree layout lane {lane!r} entry {raw!r}: {exc}") from exc
        count = 1
        for dim in entry["shape"]:
            count *= dim
        total += count
        parsed.append(entry)
    names = [e["name"] for e in parsed]
    if names != sorted(names) or len(set(names)) != len(names):
        raise ValueError(
            f"tree layout lane {lane!r} names must be sorted and unique "
            "(the live plane concatenates sorted(names))"
        )
    if total != int(numel):
        raise ValueError(
            f"tree layout lane {lane!r} covers {total} elements, the "
            f"reference holds {numel}"
        )
    return tuple(parsed)


def unflatten_plane_references(
    flat: torch.Tensor,
    names: Sequence[str],
    shapes: Mapping[str, Sequence[int]],
) -> dict[str, torch.Tensor]:
    """Inverse of one fragment's ``flatten_plane_references`` slice."""
    out: dict[str, torch.Tensor] = {}
    offset = 0
    for name in sorted(str(n) for n in names):
        shape = tuple(int(d) for d in shapes[name])
        count = 1
        for dim in shape:
            count *= dim
        out[name] = flat[offset : offset + count].reshape(shape).clone()
        offset += count
    if offset != flat.numel():
        raise ValueError(
            f"flat reference holds {flat.numel()} elements, the names "
            f"account for {offset}"
        )
    return out


class _PlaneState:
    __slots__ = (
        "plane", "fragment", "cursor", "anchor", "halt", "chain", "pending",
        "decisions", "settled", "operator_skips",
    )

    def __init__(
        self,
        plane: str,
        fragment: int,
        chain: bytes,
        *,
        anchor: int = 0,
        halt: int = 0,
        operator_skips=(),
    ):
        self.plane = str(plane)
        self.fragment = int(fragment)
        if int(anchor) < 0:
            raise ValueError("tree anchor must be non-negative")
        self.anchor = int(anchor)
        if int(halt) != 0 and int(halt) < int(anchor):
            raise ValueError("tree halt must be >= its anchor")
        self.halt = int(halt)
        # Mid-run genesis: the cursor starts settled AT the anchor.
        self.cursor = int(anchor)
        self.chain = bytes(chain)
        self.operator_skips = frozenset(int(r) for r in operator_skips)
        # round -> (_PENDING_BLOB, raw, digest) | (_PENDING_DECISION, kind, digest)
        self.pending: dict[int, tuple] = {}
        # Settled record: round -> "committed" | skip kind | NONFINITE_SKIP.
        self.decisions: dict[int, str] = {}
        # B7: settled-record digest window, round -> blake2b(record bytes).
        self.settled: OrderedDict[int, bytes] = OrderedDict()


class TreeTrackerApplier:
    """Replays committed tree RESULT streams into per-plane references."""

    def __init__(
        self,
        *,
        generation: str,
        references: Mapping[tuple[str, int], torch.Tensor],
        lane: str = "tree",
        assignment_revision: int = 0,
        anchor_rounds: Mapping[tuple[str, int], int] | None = None,
        halt_rounds: Mapping[tuple[str, int], int] | None = None,
        skip_rounds: Mapping[tuple[str, int], object] | None = None,
        layout: Mapping[tuple[str, int], Sequence[Mapping]] | None = None,
    ) -> None:
        if not generation:
            raise ValueError("tracker needs a generation identity")
        if not references:
            raise ValueError("tree tracker needs at least one (plane, fragment)")
        # Track C hand-off: the per-lane model-key layout (ordered
        # {name, shape, dtype} in the flat wire order) rides the checkpoint
        # so the pack exporter never needs an operator-written --tree-layout.
        self.layout: dict[tuple[str, int], tuple[dict, ...]] = {}
        for (plane, fragment), entries in dict(layout or {}).items():
            key = (str(plane), int(fragment))
            if key not in references:
                raise ValueError(f"layout names unknown tree lane {key}")
            self.layout[key] = _validate_layout_entries(
                entries, numel=int(references[key].numel()),
                lane=f"{key[0]}|{key[1]}",
            )
        # B6: constructor-supplied active assignment revision (default 0 =
        # pre-assignment genesis), bound into every leaf identity.
        if int(assignment_revision) < 0:
            raise ValueError("assignment_revision must be non-negative")
        self.assignment_revision = int(assignment_revision)
        self.generation = str(generation)
        self.lane = str(lane)
        # #11: pin the numeric environment FIRST and fingerprint it.
        self.abi_fingerprint = require_pinned_abi()
        self._abi = abi_digest(self.abi_fingerprint)
        self._tc = _load_tree_collective()
        self._from_wire = _load_wire_decoder()
        # Pin the wire codec identity at construction; a mid-run env flip
        # (MESH_PX_TREE_WIRE_DTYPE) forks loudly at the next decode.
        self.wire_dtype = self._wire_dtype_name()
        self.references: dict[tuple[str, int], torch.Tensor] = {}
        self._planes: dict[tuple[str, int], _PlaneState] = {}
        # B5 telemetry: nonfinite committed means settled as skip decisions
        # (mirrors the live `{plane}_nonfinite_skipped` metric).
        self.nonfinite_skips = 0
        # B7 telemetry: byte-identical resubmissions accepted silently.
        self.idempotent_redeliveries = 0
        # Phase C telemetry: pre-anchor records skipped as already-applied
        # history; beyond-halt offers held upstream; operator skips settled.
        self.pre_anchor_skipped = 0
        self.halt_deferred = 0
        self.operator_skips_applied = 0
        keys = {(str(plane), int(fragment)) for plane, fragment in references}
        anchors = {
            (str(p), int(f)): int(v)
            for (p, f), v in dict(anchor_rounds or {}).items()
        }
        unknown = set(anchors) - keys
        if unknown:
            raise ValueError(
                f"anchor_rounds names unknown tree lanes {sorted(unknown)}"
            )
        if any(v < 0 for v in anchors.values()):
            raise ValueError("anchor rounds must be non-negative")
        halts = {
            (str(p), int(f)): int(v)
            for (p, f), v in dict(halt_rounds or {}).items()
        }
        unknown = set(halts) - keys
        if unknown:
            raise ValueError(
                f"halt_rounds names unknown tree lanes {sorted(unknown)}"
            )
        if any(v < 0 for v in halts.values()):
            raise ValueError("halt rounds must be non-negative")
        skips: dict[tuple[str, int], frozenset[int]] = {}
        for (p, f), values in dict(skip_rounds or {}).items():
            key = (str(p), int(f))
            if key not in keys:
                raise ValueError(f"skip_rounds names unknown tree lane {key}")
            rounds = frozenset(int(r) for r in values)
            if any(r < 1 for r in rounds):
                raise ValueError("skip rounds must be one-based")
            anchor = anchors.get(key, 0)
            if any(r <= anchor for r in rounds):
                raise ValueError(
                    f"tree lane {key} operator skip at/below its anchor "
                    f"{anchor}: pre-genesis history never needs skipping"
                )
            halt = halts.get(key, 0)
            if halt and any(r > halt for r in rounds):
                raise ValueError(
                    f"tree lane {key} operator skip beyond its halt {halt} "
                    "refused: skips may never reach past the compare cut"
                )
            skips[key] = rounds
        self.operator_skip_rounds = dict(skips)
        # B6: expected-roster digest over the sorted (plane, fragment) set.
        self.roster_digest = roster_digest(
            f"{plane}|{int(fragment)}" for plane, fragment in references
        )
        self._book = MerkleRootBook(header=self.roster_digest)
        for (plane, fragment), tensor in references.items():
            if tensor.device.type != "cpu":
                raise ValueError(
                    f"tracker state must be CPU-resident, "
                    f"({plane}, {fragment}) is on {tensor.device}"
                )
            if tensor.dtype != torch.float32:
                # The live plane holds references fp32 (tree_plane.py:
                # 157-160) and adds the decoded mean at that dtype; a
                # tracker at any other dtype could never match a live
                # trajectory (Review Track B r1).
                raise ValueError(
                    f"tree reference ({plane}, {fragment}) is {tensor.dtype}; "
                    "live tree references are fp32"
                )
            key = (str(plane), int(fragment))
            self.references[key] = tensor.detach().clone()
            anchor = anchors.get(key, 0)
            state = _PlaneState(
                key[0], key[1], self._genesis_chain(*key, anchor=anchor),
                anchor=anchor, halt=halts.get(key, 0),
                operator_skips=skips.get(key, ()),
            )
            self._planes[key] = state
            self._refresh_leaf(state)
        # Operator skips are NOT settled here (Review Track B r1 P1): a
        # construction-time settle advanced the cursor past a checkpoint's
        # saved cursor and made restore refuse it as stale -- the ONLY
        # never-born hatch for tree rounds broke every restart. The owner
        # (the daemon, after load_on_start) calls settle_operator_skips()
        # once per scan pass; direct users call it after any restore.

    # ------------------------------------------------------------ identity --
    def _wire_dtype_name(self) -> str:
        return (
            "bf16"
            if self._tc._wire_dtype() is torch.bfloat16
            else "fp32"
        )

    @property
    def codec_dtype(self) -> str:
        """The backbone codec label this applier decodes by ("bf16"|"f32")."""
        return _CODEC_DTYPE[self.wire_dtype]

    def _genesis_chain(self, plane: str, fragment: int, *, anchor: int = 0) -> bytes:
        digest = hashlib.blake2b(digest_size=32)
        digest.update(_CHAIN_DOMAIN)
        digest.update(self.generation.encode("utf-8"))
        raw = plane.encode("utf-8")
        digest.update(len(raw).to_bytes(4, "little"))
        digest.update(raw)
        digest.update(int(fragment).to_bytes(8, "little"))
        if int(anchor) != 0:
            # Mid-run genesis: the chain lineage starts AT the anchor and
            # says so. anchor == 0 keeps the historical chain bytes exactly
            # (step-0 genesis checkpoints stay loadable).
            digest.update(b"anchor")
            digest.update(int(anchor).to_bytes(8, "little"))
        return digest.digest()

    def _identity(self, state: _PlaneState) -> RootIdentity:
        return RootIdentity(
            generation=self.generation,
            lane=self.lane,
            fragment=f"{state.plane}|{state.fragment}",
            cursor=int(state.cursor),
            semantic=_TREE_SEMANTIC[self.wire_dtype],
            # B6: constructor-supplied (0 = pre-assignment genesis).
            assignment_revision=self.assignment_revision,
            abi=int(self._abi),
        )

    def _refresh_leaf(self, state: _PlaneState) -> bytes:
        identity = self._identity(state)
        leaf = tree_leaf(
            identity,
            reference=self.references[(state.plane, state.fragment)],
        )
        self._book.update_leaf(identity.leaf_id(), leaf)
        return leaf

    # ------------------------------------------------------------ consume ---
    def has_lane(self, plane: str, fragment: int) -> bool:
        return (str(plane), int(fragment)) in self._planes

    def _state(self, plane: str, fragment: int) -> _PlaneState:
        state = self._planes.get((str(plane), int(fragment)))
        if state is None:
            raise TreeReplayError(
                f"record addresses unknown tree lane ({plane}, {fragment})"
            )
        return state

    def _admit(self, state: _PlaneState, round_index: int, digest: bytes) -> str:
        """B7 retry-vs-equivocation gate. Returns "new" | "duplicate".

        An EXACT duplicate of a decided (settled or buffered) record is
        idempotent redelivery and is accepted silently; a DIFFERENT payload
        at the same round is a fork -- TreeEquivocationError, never plain
        rejection. Older than the settled window falls back to the plain
        settled-history refusal.
        """
        if round_index < 1:
            raise TreeReplayError("round_index must be one-based")
        if round_index <= state.cursor:
            settled = state.settled.get(round_index)
            if settled is not None:
                if settled == digest:
                    self.idempotent_redeliveries += 1
                    return "duplicate"
                raise TreeEquivocationError(
                    f"tree lane ({state.plane}, {state.fragment}) round "
                    f"{round_index} equivocation: a DIFFERENT record arrived "
                    "for settled history (committed-stream fork)"
                )
            raise TreeReplayError(
                f"tree lane ({state.plane}, {state.fragment}) round "
                f"{round_index} is already settled (cursor {state.cursor}) "
                f"and older than the {SETTLED_WINDOW}-record settled window; "
                "committed history never re-applies"
            )
        pending = state.pending.get(round_index)
        if pending is not None:
            if pending[-1] == digest:
                self.idempotent_redeliveries += 1
                return "duplicate"
            raise TreeEquivocationError(
                f"tree lane ({state.plane}, {state.fragment}) round "
                f"{round_index} equivocation: a DIFFERENT record arrived for "
                "a buffered round (committed-stream fork)"
            )
        return "new"

    def _record_settled(self, state: _PlaneState, round_index: int, digest: bytes) -> None:
        state.settled[round_index] = digest
        while len(state.settled) > SETTLED_WINDOW:
            state.settled.popitem(last=False)

    def _gate_anchor_halt(self, state: _PlaneState, round_index: int, what: str) -> bool:
        """Phase C gates shared by payload and decision submits. Returns
        True when the round is PRE-ANCHOR (caller returns 0, counted);
        raises TreeBeyondHaltError above the halt ceiling."""
        if 1 <= round_index <= state.anchor:
            # Pre-genesis history, already folded into the genesis refs:
            # skipped as already-applied -- counted, never a hole, never
            # an equivocation.
            self.pre_anchor_skipped += 1
            return True
        if state.halt and round_index > state.halt:
            self.halt_deferred += 1
            raise TreeBeyondHaltError(
                f"tree lane ({state.plane}, {state.fragment}) {what} at "
                f"round {round_index} is beyond the halt ceiling "
                f"{state.halt}; held for a later pass"
            )
        return False

    def submit(
        self,
        plane: str,
        fragment: int,
        round_index: int,
        blob: bytes,
        *,
        dtype: str | None = None,
        require_label: bool = False,
    ) -> int:
        """Buffer one committed RESULT wire blob; apply the contiguous prefix.

        ``dtype``: the relay's result dtype label from the journal header
        ("bf16" | "f32"). When given it MUST equal this applier's pinned
        codec dtype -- a mismatch is a wire-identity refusal (fail-closed),
        never a silent re-interpretation. ``require_label=True`` (the
        daemon's setting for every lane-"tree" record, whose header the
        tap always stamps) REFUSES an absent/empty label as malformed
        identity; only the daemon's explicit legacy lane-"round" route
        passes ``require_label=False`` (those records carry no label; the
        byte-length geometry check remains the exact guard).

        Returns the number of rounds settled (0 while buffering a gap, on
        an exact idempotent redelivery of decided history -- B7 -- or for
        a pre-anchor record skipped as already-applied history).
        """
        state = self._state(plane, fragment)
        round_index = int(round_index)
        if require_label and not (dtype is not None and str(dtype)):
            raise TreeReplayError(
                f"tree lane ({state.plane}, {state.fragment}) round "
                f"{round_index} RESULT carries no relay dtype label; only "
                "the legacy round-lane route may omit it"
            )
        if dtype is not None and str(dtype) and str(dtype) != self.codec_dtype:
            raise TreeReplayError(
                f"tree lane ({state.plane}, {state.fragment}) round "
                f"{round_index} RESULT dtype {dtype!r} != this applier's "
                f"pinned wire codec {self.codec_dtype!r} "
                "(MESH_PX_TREE_WIRE_DTYPE); every node in a fleet must agree"
            )
        raw = bytes(blob)
        ref = self.references[(state.plane, state.fragment)]
        expected = ref.numel() * _ELEMENT_BYTES[self.wire_dtype]
        if len(raw) != expected:
            raise TreeReplayError(
                f"tree lane ({state.plane}, {state.fragment}) RESULT carries "
                f"{len(raw)} bytes, geometry requires {expected}"
            )
        if self._gate_anchor_halt(state, round_index, "RESULT"):
            return 0
        digest = _settled_digest(raw)
        if self._admit(state, round_index, digest) == "duplicate":
            return 0
        state.pending[round_index] = (_PENDING_BLOB, raw, digest)
        return self._drain(state)

    def submit_skip(
        self, plane: str, fragment: int, round_index: int, kind: str
    ) -> int:
        """Record a round settled WITHOUT a committed result.

        `kind` is one of SKIP_KINDS ({terminal-skip, never-submitted}). The
        cursor advances with a durable decision, references are untouched,
        and results after the skipped round proceed normally.
        """
        kind = str(kind)
        if kind not in SKIP_KINDS:
            raise TreeReplayError(
                f"unknown skip decision kind {kind!r}; expected one of "
                f"{SKIP_KINDS}"
            )
        state = self._state(plane, fragment)
        round_index = int(round_index)
        if self._gate_anchor_halt(state, round_index, f"{kind} decision"):
            return 0
        digest = _settled_digest(_decision_marker(kind, round_index))
        if self._admit(state, round_index, digest) == "duplicate":
            return 0
        state.pending[round_index] = (_PENDING_DECISION, kind, digest)
        return self._drain(state)

    def _drain(self, state: _PlaneState) -> int:
        applied = 0
        while True:
            next_round = state.cursor + 1
            if next_round in state.pending:
                # A REAL record always wins over an operator skip for the
                # same round (the hatch covers ABSENT evidence only).
                entry = state.pending.pop(next_round)
                if entry[0] == _PENDING_BLOB:
                    self._apply(state, next_round, entry[1])
                else:
                    self._settle_decision(state, next_round, entry[1])
                self._record_settled(state, next_round, entry[-1])
                applied += 1
                continue
            if next_round in state.operator_skips:
                # Operator hatch: settle the round as an operator-decreed
                # skip -- chained and recorded under its own kind, counted,
                # NEVER a hole or equivocation. A real record arriving
                # later hits the settled window and raises the loud B7
                # equivocation (the operator asserted wrongly -- scream).
                self._settle_decision(state, next_round, OPERATOR_SKIP_KIND)
                self._record_settled(
                    state,
                    next_round,
                    _settled_digest(
                        _decision_marker(OPERATOR_SKIP_KIND, next_round)
                    ),
                )
                self.operator_skips_applied += 1
                applied += 1
                continue
            break
        return applied

    def settle_operator_skips(self) -> int:
        """Settle every head-contiguous operator-decreed skip. Drains run
        on submits; a lane whose ONLY missing rounds are operator skips
        would otherwise wait forever for traffic that never comes. The
        daemon calls this once per scan pass; idempotent."""
        return sum(self._drain(state) for state in self._planes.values())

    def _decode(self, state: _PlaneState, raw: bytes) -> torch.Tensor:
        if self._wire_dtype_name() != self.wire_dtype:
            raise TreeReplayError(
                "MESH_PX_TREE_WIRE_DTYPE changed under a live tracker "
                f"(pinned {self.wire_dtype}); every node in a fleet must "
                "agree on the wire dtype"
            )
        ref = self.references[(state.plane, state.fragment)]
        # THE production decode (client.py:760): wire bytes -> fp32 flat
        # through the backbone's own numpy codec. Exact for bf16 (bits
        # reinterpreted), identical to the px gossip decode.
        decoded = self._from_wire(raw, self.codec_dtype)
        if decoded.numel() != ref.numel():
            # Mirrors the live numel guard (client.py:761-765).
            raise TreeReplayError(
                f"backbone RESULT decodes to {decoded.numel()} elements for "
                f"tree lane ({state.plane}, {state.fragment}), expected "
                f"{ref.numel()}"
            )
        return decoded

    def _apply(self, state: _PlaneState, round_index: int, raw: bytes) -> None:
        decoded = self._decode(state, raw)
        # THE LIVE TREE NONFINITE LAW (B5), mirrored from px/tree_plane.py
        # `_apply_mean` (lines 524-565, gen fb15f008: one NaN row from one
        # GPU killed a healthy 32-GPU fleet): the committed mean is gated
        # BEFORE it touches state -- `add_()` of a NaN correction is
        # unrecoverable. Live semantics on skip: metrics bump, the round is
        # simply not applied, prior references stay authoritative, and
        # every box reaches the SAME decision because the mean is the
        # committed fleet artifact. Here that is a recorded
        # ``nonfinite-skip`` DECISION: references bitwise untouched, the
        # cursor advances as a decision (never an apply), and later rounds
        # proceed normally. The chain binds BOTH the decision marker and
        # the raw bytes, so a skipped round's input continuity still covers
        # the record that was delivered.
        if not torch.isfinite(decoded).all():
            self.nonfinite_skips += 1
            state.cursor = round_index
            chain = hashlib.blake2b(digest_size=32)
            chain.update(_CHAIN_DOMAIN)
            chain.update(state.chain)
            chain.update(_decision_marker(NONFINITE_SKIP, round_index))
            chain.update(raw)
            state.chain = chain.digest()
            state.decisions[round_index] = NONFINITE_SKIP
            self._refresh_leaf(state)
            return
        ref = self.references[(state.plane, state.fragment)]
        # The reference trajectory -- the excluded path: refs += decoded
        # committed mean, at the reference's stored dtype (the live
        # `references[name].add_(mean.to(device, dtype))`).
        ref.add_(decoded.reshape(ref.shape).to(ref.dtype))
        state.cursor = round_index
        chain = hashlib.blake2b(digest_size=32)
        chain.update(_CHAIN_DOMAIN)
        chain.update(state.chain)
        chain.update(raw)
        state.chain = chain.digest()
        state.decisions[round_index] = "committed"
        self._refresh_leaf(state)

    def _settle_decision(self, state: _PlaneState, round_index: int, kind: str) -> None:
        state.cursor = round_index
        chain = hashlib.blake2b(digest_size=32)
        chain.update(_CHAIN_DOMAIN)
        chain.update(state.chain)
        chain.update(_decision_marker(kind, round_index))
        state.chain = chain.digest()
        state.decisions[round_index] = kind
        self._refresh_leaf(state)

    # ------------------------------------------------------------- fencing --
    def require_settled(self, plane: str, fragment: int, round_index: int) -> None:
        """Raise TreeCursorGapError naming missing rounds, never skip."""
        state = self._state(plane, fragment)
        if state.cursor >= int(round_index):
            return
        missing = [
            r
            for r in range(state.cursor + 1, int(round_index) + 1)
            if r not in state.pending
        ]
        raise TreeCursorGapError(
            f"tree lane ({plane}, {fragment}) settled through {state.cursor}, "
            f"round {round_index} requires missing committed rounds "
            f"{missing[:8]}{'...' if len(missing) > 8 else ''}"
        )

    def cursors(self) -> dict[tuple[str, int], int]:
        return {key: state.cursor for key, state in self._planes.items()}

    def anchors(self) -> dict[tuple[str, int], int]:
        """Per-lane mid-run genesis anchors (all zero = step-0 genesis)."""
        return {key: state.anchor for key, state in self._planes.items()}

    def halts(self) -> dict[tuple[str, int], int]:
        """Per-lane halt ceilings (all zero = no compare cut)."""
        return {key: state.halt for key, state in self._planes.items()}

    def lift_halts(self) -> dict[tuple[str, int], int]:
        """Clear every (plane, fragment) halt ceiling in place and return
        the ceilings lifted ({} when none was set). The halt is a runtime
        lever, never checkpoint identity (module docstring); the daemon's
        generation-roll resume lifts it after replaying the old run to
        the cut. Refuses while any round is buffered."""
        gapped = {
            self._key_str(key): sorted(state.pending)
            for key, state in self._planes.items()
            if state.pending
        }
        if gapped:
            raise TreePendingGapError(
                "refusing to lift halt ceilings while undecided gaps are "
                f"buffered: {gapped}"
            )
        lifted = {
            key: int(state.halt)
            for key, state in self._planes.items()
            if state.halt
        }
        for state in self._planes.values():
            state.halt = 0
        return lifted

    def pending_rounds(self, plane: str, fragment: int) -> tuple[int, ...]:
        return tuple(sorted(self._state(plane, fragment).pending))

    def decisions(self, plane: str, fragment: int) -> dict[int, str]:
        return dict(self._state(plane, fragment).decisions)

    def input_chain(self, plane: str, fragment: int) -> bytes:
        return self._state(plane, fragment).chain

    def lane_leaf(self, plane: str, fragment: int) -> bytes:
        state = self._state(plane, fragment)
        return self._book.leaf(self._identity(state).leaf_id())

    def root(self) -> str:
        return self._book.root()

    def advance_assignment_revision(self, revision: int) -> bool:
        """Deliberate labeled cut (C6): adopt a HIGHER active assignment
        revision mid-run and relabel every (plane, fragment) leaf under it
        -- the tree twin of ``CsrdaTrackerApplier.advance_assignment_revision``
        (owner-adoption follow-up: the pack export binds the adoption
        revision on EVERY lane, and the daemon advances both lanes in one
        place, old-revision roots line -> advance -> new-revision line).
        NO state discard: tree replay state is revision-independent; only
        the RootIdentity label changes, so pre-cut and post-cut roots never
        compare equal. Regression refuses; an equal revision is an
        idempotent no-op. Returns True when the revision advanced."""
        revision = int(revision)
        if revision < self.assignment_revision:
            raise TreeReplayError(
                f"tree assignment revision regression: journaled {revision} "
                f"< current {self.assignment_revision}; revisions only ever "
                "advance within a generation"
            )
        if revision == self.assignment_revision:
            return False
        self.assignment_revision = revision
        for state in self._planes.values():
            self._refresh_leaf(state)
        return True

    def layout_payload(self) -> dict | None:
        """``{"planes": {"plane|fragment": [{name, shape, dtype}, ...]}}`` --
        the EXACT document ``pack_export.parse_tree_layout`` accepts; None
        when the applier was constructed without a layout."""
        if not self.layout:
            return None
        return {
            "planes": {
                self._key_str(key): [dict(e) for e in entries]
                for key, entries in sorted(self.layout.items())
            }
        }

    # -------------------------------------------------------- self-ckpt -----
    @staticmethod
    def _key_str(key: tuple[str, int]) -> str:
        return f"{key[0]}|{key[1]}"

    def state_dict(self) -> dict:
        gapped = {
            self._key_str(key): sorted(state.pending)
            for key, state in self._planes.items()
            if state.pending
        }
        if gapped:
            raise TreePendingGapError(
                "refusing to checkpoint while undecided gaps are buffered "
                f"(pending_gap flag): {gapped}; settle the missing rounds "
                "first"
            )
        return {
            "schema": CHECKPOINT_SCHEMA,
            "generation": self.generation,
            "lane": self.lane,
            "wire_dtype": self.wire_dtype,
            "abi": dict(self.abi_fingerprint),
            # B6 identity completeness: revision + expected-roster digest.
            "assignment_revision": self.assignment_revision,
            "roster_digest": self.roster_digest.hex(),
            "references": {
                self._key_str(key): tensor.detach().clone()
                for key, tensor in self.references.items()
            },
            "cursors": {
                self._key_str(key): int(state.cursor)
                for key, state in self._planes.items()
            },
            # Phase C anchor identity (all zero = step-0 genesis; older
            # checkpoints without the key load as all-zero).
            "anchors": {
                self._key_str(key): int(state.anchor)
                for key, state in self._planes.items()
            },
            "pre_anchor_skipped": int(self.pre_anchor_skipped),
            # Track C: the model-key layout, in pack_export's own shape
            # (absent when constructed without one).
            "layout": self.layout_payload(),
            "chains": {
                self._key_str(key): state.chain.hex()
                for key, state in self._planes.items()
            },
            "decisions": {
                self._key_str(key): dict(state.decisions)
                for key, state in self._planes.items()
            },
            # B7: the settled-record digest window survives restart.
            "settled_digests": {
                self._key_str(key): {
                    int(r): digest.hex()
                    for r, digest in state.settled.items()
                }
                for key, state in self._planes.items()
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

        Older state never loads within one generation (B7b); deliberate
        rewind is a generation roll + journal cut: pass
        ``generation_roll=True`` and a differing ``new_generation``
        (STATELESS_FLEET §6).
        """
        if generation_roll:
            if not new_generation or str(new_generation) == self.generation:
                raise TreeReplayError(
                    "a generation roll requires a NEW generation id "
                    f"different from the current {self.generation!r} "
                    "(STATELESS_FLEET §6: rollback = generation roll + "
                    "journal cut)"
                )
        elif new_generation is not None:
            raise TreeReplayError(
                "new_generation is only meaningful with generation_roll=True"
            )
        if int(state.get("schema", -1)) != CHECKPOINT_SCHEMA:
            raise TreeReplayError(
                f"unsupported tree checkpoint schema {state.get('schema')}"
            )
        if str(state.get("generation")) != self.generation or str(
            state.get("lane")
        ) != self.lane:
            raise TreeReplayError("tree checkpoint generation/lane mismatch")
        # B6: revision and roster are part of the checkpoint identity.
        # C6 refinement (as csrda): a checkpoint saved AHEAD of the
        # constructed (genesis) revision is legal -- journaled
        # RTYPE_ASSIGNMENT cuts advance the label after construction and
        # the segments that carried them sit BEHIND the saved ingest
        # cursors (they will not replay) -- adopt it; a checkpoint BEHIND
        # the constructed revision still refuses (mismatched genesis).
        _saved_rev = int(state.get("assignment_revision", -1))
        if _saved_rev < self.assignment_revision:
            raise TreeReplayError(
                "tree checkpoint assignment revision mismatch: saved "
                f"{state.get('assignment_revision')} < constructed "
                f"{self.assignment_revision}"
            )
        if _saved_rev > self.assignment_revision:
            # Leaves refresh at the end of this restore under the label.
            self.assignment_revision = _saved_rev
        if str(state.get("roster_digest")) != self.roster_digest.hex():
            raise TreeReplayError("tree checkpoint expected-roster mismatch")
        if str(state.get("wire_dtype")) != self.wire_dtype:
            raise TreeReplayError(
                f"tree checkpoint wire dtype {state.get('wire_dtype')!r} != "
                f"pinned {self.wire_dtype!r}"
            )
        saved_abi = dict(state.get("abi") or {})
        if saved_abi != self.abi_fingerprint:
            raise TreeReplayError(
                f"tree checkpoint numeric ABI mismatch: saved {saved_abi} "
                f"!= current {self.abi_fingerprint}"
            )
        keys = {self._key_str(key): key for key in self._planes}
        if set(state["references"]) != set(keys):
            raise TreeReplayError("tree checkpoint lane roster mismatch")
        # Phase C anchor identity: a checkpoint written under a DIFFERENT
        # mid-run genesis anchor never loads -- the two trackers replay
        # different history suffixes over different genesis bases. A
        # pre-anchor checkpoint (no "anchors" key) parses as all-zero.
        saved_anchors = dict(state.get("anchors") or {})
        for key_str, key in keys.items():
            plane_state = self._planes[key]
            if int(saved_anchors.get(key_str, 0)) != plane_state.anchor:
                raise TreeReplayError(
                    f"tree checkpoint anchor mismatch: lane {key_str} saved "
                    f"anchor {saved_anchors.get(key_str, 0)} != constructed "
                    f"{plane_state.anchor} (mismatched genesis)"
                )
            if plane_state.pending:
                raise TreeReplayError(
                    "cannot restore over buffered undecided rounds"
                )
            saved = state["references"][key_str]
            ref = self.references[key]
            if saved.dtype != ref.dtype or saved.shape != ref.shape:
                raise TreeReplayError(
                    f"tree reference {key_str!r} dtype/shape changed across "
                    "restart"
                )
            if (
                int(state["cursors"][key_str]) < plane_state.cursor
                and not generation_roll
            ):
                raise TreeReplayError(
                    f"stale checkpoint: tree lane {key_str} cursor "
                    f"{state['cursors'][key_str]} < settled "
                    f"{plane_state.cursor}; older state never loads within "
                    "one generation -- rewind deliberately via "
                    "generation_roll=True with a new_generation id"
                )
        saved_layout = state.get("layout")
        if isinstance(saved_layout, Mapping) and saved_layout.get("planes"):
            restored: dict[tuple[str, int], tuple[dict, ...]] = {}
            for key_str, entries in dict(saved_layout["planes"]).items():
                key = keys.get(str(key_str))
                if key is None:
                    raise TreeReplayError(
                        f"tree checkpoint layout names unknown lane {key_str!r}"
                    )
                try:
                    restored[key] = _validate_layout_entries(
                        entries, numel=int(self.references[key].numel()),
                        lane=str(key_str),
                    )
                except ValueError as exc:
                    raise TreeReplayError(f"tree checkpoint layout: {exc}") from exc
            if self.layout and restored != self.layout:
                raise TreeReplayError(
                    "tree checkpoint layout differs from the constructed "
                    "layout (model-key roster/shape/dtype changed across "
                    "restart)"
                )
            self.layout = restored
        if generation_roll:
            # B7b: adopt the NEW generation identity; leaf ids are
            # generation-scoped, so the book is rebuilt and rolled roots
            # never compare against pre-roll roots.
            self.generation = str(new_generation)
            self._book = MerkleRootBook(header=self.roster_digest)
        self.pre_anchor_skipped = int(state.get("pre_anchor_skipped", 0))
        saved_decisions = state.get("decisions") or {}
        saved_settled = state.get("settled_digests") or {}
        for key_str, key in keys.items():
            self.references[key].copy_(state["references"][key_str])
            plane_state = self._planes[key]
            plane_state.cursor = int(state["cursors"][key_str])
            plane_state.chain = bytes.fromhex(state["chains"][key_str])
            plane_state.decisions = {
                int(r): str(kind)
                for r, kind in dict(saved_decisions.get(key_str, {})).items()
            }
            plane_state.settled = OrderedDict(
                (int(r), bytes.fromhex(digest))
                for r, digest in sorted(
                    dict(saved_settled.get(key_str, {})).items(),
                    key=lambda item: int(item[0]),
                )
            )
            self._refresh_leaf(plane_state)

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
