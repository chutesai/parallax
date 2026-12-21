"""Trunk syncer wire types (track S1a, design of record
`ops/a0/SYNCER_ALGORITHM_20260904.md` v6 sections 2, 3, 4.6; layout
`ops/a0/SYNCER_BUILD_TRACKS_20260904.md`).

Torch-free and dependency-free on purpose: the relay (a torch-free
servicer) routes `Envelope`s and mirrors `VersionRecord`s / `Checkpoint`s,
the learner builds and consumes them, the syncer produces them, and an
offline verifier replays them. Every type is frozen, validated on
construction and (de)serializes through `canonical_root.canonical_json`,
so one value has exactly one byte form and one hash everywhere.

Vocabulary
  LanePacket     one merge class ("rda" | "avg") inside an envelope: the raw
                 window norm and post-debit residual norm (telemetry) plus the
                 content ids and sizes of the fresh and debt CSRC blobs.
  Envelope       ONE per (node, fragment, version), both classes inside. Its
                 `version` is the Pub version the box holds (admission is
                 EXACT), `base_digest` that Pub's digest; `step_s` the box's
                 EMA wall time per training step (0 = unreported) and
                 `density` the fresh density it used (review round 3).
  Contributor    one row of a VersionRecord (canonical order: sorted node_id):
                 disposition "accepted" (fresh fully applied, debt applied at
                 1 - s_debt per class) or "rejected:<reason>" (full re-credit).
                 A late offer is ABSENT; absence == late on the box. Rows
                 carry the envelope's step_s / density so replay rebuilds the
                 exact envelopes.
  VersionRecord  the transition (p, v -> v+1): UPDATE (blob under blob_cid) or
                 NOOP (reason quorum | cohort | halt | final; digest == prev_digest).
                 A NOOP still CONSUMES the version: the box advances v_i and
                 re-credits; its Pub bytes do not change.
  Checkpoint     per fragment every A versions: content ids of Pub / u /
                 controller state plus run_epoch, roster_epoch and the ingest
                 cursor; replay = checkpoint + records + packets. (The
                 momentum-lane residual r is gone since round 3: the outer
                 update is published as one dense hq4 blob.)
  cid_of         content address of a payload; the same convention as
                 `backbone.store.BlobStore.cid_of` ("b2:" + blake2b-256 hex)
                 so relays store packets and blobs under the id the envelope
                 or record names.
"""
from __future__ import annotations

import copy
import hashlib
import math
from dataclasses import dataclass
from typing import Mapping, Sequence

from mesh.runtime.canonical_root import blake, canonical_json
from mesh.runtime.trunk_home_map import home_map_binding, validate_home_map_binding

CLS_RDA = "rda"
CLS_AVG = "avg"
CLASSES = (CLS_RDA, CLS_AVG)

LANE_FRESH = "fresh"
LANE_DEBT = "debt"
LANE_KINDS = (LANE_FRESH, LANE_DEBT)

KIND_UPDATE = "UPDATE"
KIND_NOOP = "NOOP"
KINDS = (KIND_UPDATE, KIND_NOOP)

REASON_NONE = ""
REASON_QUORUM = "quorum"
REASON_COHORT = "cohort"
REASON_HALT = "halt"
REASON_FINAL = "final"   # end-of-run settle: the home publishes a FINAL version and refuses offers (design 15.4)
# The record that reopens a fragment its home's circuit breaker stopped: written only by a run that seals
# legacy_trunk_home.halt_resume_pubkey, and only with the operator's signed statement (halt_resume.py).
REASON_RESUME = "resume"
NOOP_REASONS = (REASON_QUORUM, REASON_COHORT, REASON_HALT, REASON_FINAL, REASON_RESUME)

ACCEPTED = "accepted"
REJECTED_PREFIX = "rejected:"

# The per-class statistics every contributor row carries (section 4.6).
PER_CLASS_KEYS = ("g_norm", "e_norm", "n_used", "s_debt")

# Section 4.6: how the syncer reduced the cohort. Every record names it so a
# verifier knows which arithmetic order reproduces the digest.
REDUCTION = "sequential-fp32/sorted-node-id/topk-tiebreak-lowest-index"


class WireError(ValueError):
    """A wire value that violates its own invariants."""


def cid_of(payload: bytes) -> str:
    """Content id of a packet / blob / checkpoint payload (see module doc)."""
    return "b2:" + hashlib.blake2b(bytes(payload), digest_size=32).hexdigest()


def rejected(reason: str) -> str:
    """The disposition string for a refusal."""
    reason = str(reason)
    if not reason or ":" in reason:
        raise WireError(f"bad rejection reason {reason!r}")
    return REJECTED_PREFIX + reason


def rejection_reason(disposition: str) -> str | None:
    """The reason inside a "rejected:<reason>" disposition; None if accepted."""
    if disposition == ACCEPTED:
        return None
    return disposition[len(REJECTED_PREFIX):]


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------

class _FrozenMap(dict):
    """Read-only mapping for record metadata: mutation raises; deep copies
    and pickles come back as plain dicts."""

    def _blocked(self, *a, **k):
        raise TypeError("wire mappings are frozen")

    __setitem__ = __delitem__ = update = pop = popitem = clear = setdefault = _blocked  # type: ignore[assignment]

    def __deepcopy__(self, memo):
        return copy.deepcopy(dict(self), memo)

    def __reduce__(self):
        return (dict, (dict(self),))


def _int(value, name: str, *, minimum: int) -> int:
    try:
        out = int(value)
    except (TypeError, ValueError) as exc:
        raise WireError(f"{name} must be an integer, got {value!r}") from exc
    if isinstance(value, float) and not float(value).is_integer():
        raise WireError(f"{name} must be an integer, got {value!r}")
    if out < minimum:
        raise WireError(f"{name} must be >= {minimum}, got {out}")
    return out


def _finite(value, name: str, *, nonneg: bool = True) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError) as exc:
        raise WireError(f"{name} must be a number, got {value!r}") from exc
    if not math.isfinite(out):
        raise WireError(f"{name} must be finite, got {out!r}")
    if nonneg and out < 0.0:
        raise WireError(f"{name} must be non-negative, got {out!r}")
    return out


def _str(value, name: str, *, allow_empty: bool = False) -> str:
    if not isinstance(value, str):
        raise WireError(f"{name} must be a string, got {type(value).__name__}")
    if not value and not allow_empty:
        raise WireError(f"{name} must not be empty")
    return value


def _freeze_stats(mapping, name: str) -> _FrozenMap:
    """Flat {str: finite float} mapping, keys sorted (canonical)."""
    if not isinstance(mapping, Mapping):
        raise WireError(f"{name} must be a mapping")
    out = {}
    for key in sorted(mapping):
        out[_str(key, f"{name} key")] = _finite(mapping[key], f"{name}[{key!r}]", nonneg=False)
    return _FrozenMap(out)


# --------------------------------------------------------------------------
# LanePacket
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class LanePacket:
    """One merge class inside an envelope."""
    cls: str
    g_norm: float           # raw window norm ||g|| (telemetry; CONTROL's radial target)
    e_norm: float           # post-debit residual norm ||e||
    fresh_cid: str          # CSRC blob content id (cid_of the bytes)
    debt_cid: str           # "" when the debt lane is off
    fresh_bytes: int
    debt_bytes: int

    def __post_init__(self) -> None:
        s = object.__setattr__
        cls = _str(self.cls, "cls")
        if cls not in (*CLASSES, "router_avg"):
            raise WireError(f"unknown merge class {cls!r}")
        s(self, "cls", cls)
        s(self, "g_norm", _finite(self.g_norm, "g_norm"))
        s(self, "e_norm", _finite(self.e_norm, "e_norm"))
        s(self, "fresh_cid", _str(self.fresh_cid, "fresh_cid"))
        s(self, "debt_cid", _str(self.debt_cid, "debt_cid", allow_empty=True))
        # an EMPTY fresh packet (norm 0) is legal: it still names its cid
        s(self, "fresh_bytes", _int(self.fresh_bytes, "fresh_bytes", minimum=0))
        s(self, "debt_bytes", _int(self.debt_bytes, "debt_bytes", minimum=0))
        if (self.debt_cid == "") != (self.debt_bytes == 0):
            raise WireError("debt_cid is empty exactly when debt_bytes is 0")

    @property
    def has_debt(self) -> bool:
        return self.debt_cid != ""

    def to_dict(self) -> dict:
        return {
            "cls": self.cls, "g_norm": float(self.g_norm), "e_norm": float(self.e_norm),
            "fresh_cid": self.fresh_cid, "debt_cid": self.debt_cid,
            "fresh_bytes": int(self.fresh_bytes), "debt_bytes": int(self.debt_bytes),
        }

    @classmethod
    def from_dict(cls, d: Mapping) -> "LanePacket":
        try:
            return cls(
                cls=d["cls"], g_norm=d["g_norm"], e_norm=d["e_norm"],
                fresh_cid=d["fresh_cid"], debt_cid=d.get("debt_cid", ""),
                fresh_bytes=d["fresh_bytes"], debt_bytes=d.get("debt_bytes", 0),
            )
        except KeyError as exc:
            raise WireError(f"LanePacket missing field {exc.args[0]!r}") from exc


# --------------------------------------------------------------------------
# Envelope
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class Envelope:
    """ONE per (node, fragment, version); carries both classes. `term` is the
    lease term of the fragment's HOME (each relay home mints its own terms):
    a box stamps the term it learned from that fragment's records, never a
    fleet-global term (review finding 2)."""
    run_epoch: int
    term: int               # the fragment's HOME term
    fragment_id: int
    version: int            # the Pub version the box holds (EXACT match at admission)
    node_id: int
    incarnation: int
    offer_id: str
    c_tokens: int
    c_steps: int
    base_digest: str        # digest of Pub(version) the window was diffed against
    lanes: tuple[LanePacket, ...]
    step_s: float = 0.0     # the box's EMA wall time per training step; 0 == unreported
    density: float = 0.0    # the fresh density the box used (0 == unreported)
    density_epoch: int = -1  # -1 = legacy encoder; otherwise committed capture-policy epoch
    fragment_generation: int = 0  # local hydrate fence within a process incarnation
    nominal_tokens_per_step: int = 0  # explicit current batch declaration, not an admission ceiling
    nominal_sequence: int = 0
    pacing: tuple[float, ...] = ()  # v1 complete-iteration capacity report
    grant_ids: tuple[str, ...] = ()  # completed data-authority range_ids bound into signed preimage
    state_root: str = ""    # sealed update_guards.spot_state_commitment: 64 hex characters, the learner's commitment to its local state at the start of the window ("" = none: the envelope is byte for byte as before)
    data_span: str = ""     # sealed update_guards.spot_data_span: canonical text naming the batches the window trained on (mesh/guards/spot_span.py; "" = none: the envelope is byte for byte as before)

    def __post_init__(self) -> None:
        s = object.__setattr__
        s(self, "run_epoch", _int(self.run_epoch, "run_epoch", minimum=0))
        s(self, "term", _int(self.term, "term", minimum=0))
        s(self, "fragment_id", _int(self.fragment_id, "fragment_id", minimum=0))
        s(self, "version", _int(self.version, "version", minimum=0))
        s(self, "node_id", _int(self.node_id, "node_id", minimum=0))
        s(self, "incarnation", _int(self.incarnation, "incarnation", minimum=0))
        s(self, "offer_id", _str(self.offer_id, "offer_id"))
        s(self, "c_tokens", _int(self.c_tokens, "c_tokens", minimum=0))
        s(self, "c_steps", _int(self.c_steps, "c_steps", minimum=1))
        s(self, "base_digest", _str(self.base_digest, "base_digest"))
        s(self, "step_s", _finite(self.step_s, "step_s"))
        s(self, "density", _finite(self.density, "density"))
        s(self, "density_epoch", _int(self.density_epoch, "density_epoch", minimum=-1))
        s(self, "fragment_generation", _int(self.fragment_generation, "fragment_generation", minimum=0))
        s(self, "nominal_tokens_per_step", _int(self.nominal_tokens_per_step, "nominal_tokens_per_step", minimum=0))
        s(self, "nominal_sequence", _int(self.nominal_sequence, "nominal_sequence", minimum=0))
        from .pacing import validate_pacing_wire
        try:
            s(self, "pacing", validate_pacing_wire(self.pacing))
        except (TypeError, ValueError) as exc:
            raise WireError(str(exc)) from exc
        if self.density > 1.0:
            raise WireError("density must be in [0, 1]")
        gids = tuple(_str(g, "grant_id") for g in (self.grant_ids or ()))
        if len(gids) > 64:
            raise WireError(f"too many grant_ids ({len(gids)} > 64)")
        if len(set(gids)) != len(gids):
            raise WireError("duplicate grant_ids in envelope")
        s(self, "grant_ids", gids)
        root = self.state_root
        if not isinstance(root, str) or (root and (len(root) != 64 or any(c not in "0123456789abcdef" for c in root))):
            raise WireError("state_root must be empty or 64 lowercase hex characters")
        if self.data_span != "":
            from mesh.guards.spot_span import SpanError, validate_wire
            try:
                validate_wire(self.data_span)
            except SpanError as exc:
                raise WireError(f"data_span: {exc}") from exc
        lanes = tuple(self.lanes)
        if not lanes:
            raise WireError("an envelope carries at least one lane")
        for lane in lanes:
            if not isinstance(lane, LanePacket):
                raise WireError("lanes must be LanePacket values")
        names = [lane.cls for lane in lanes]
        if names != sorted(names) or len(set(names)) != len(names):
            raise WireError("lanes must be sorted by class and unique")
        s(self, "lanes", lanes)

    @property
    def slot(self) -> tuple[int, int, int, int]:
        """The (node, incarnation, fragment, version) key: one envelope per
        slot; a newer incarnation of the node is a new slot (it replaces the
        older incarnation's envelope within an open round)."""
        base = (self.node_id, self.incarnation, self.fragment_id, self.version)
        return base + (self.fragment_generation,) if self.fragment_generation else base

    @property
    def classes(self) -> tuple[str, ...]:
        return tuple(lane.cls for lane in self.lanes)

    def lane(self, cls: str) -> LanePacket | None:
        for lane in self.lanes:
            if lane.cls == cls:
                return lane
        return None

    def to_dict(self) -> dict:
        return {
            **home_map_binding(self.run_epoch),
            "run_epoch": int(self.run_epoch), "term": int(self.term),
            "fragment_id": int(self.fragment_id), "version": int(self.version),
            "node_id": int(self.node_id), "incarnation": int(self.incarnation),
            "offer_id": self.offer_id, "c_tokens": int(self.c_tokens), "c_steps": int(self.c_steps),
            "base_digest": self.base_digest,
            "lanes": [lane.to_dict() for lane in self.lanes],
            "step_s": float(self.step_s), "density": float(self.density),
            **({"pacing": list(self.pacing)} if self.pacing else {}),
            **({"density_epoch": int(self.density_epoch)} if self.density_epoch >= 0 else {}),
            **({"fragment_generation": self.fragment_generation} if self.fragment_generation else {}),
            **({"nominal_tokens_per_step": self.nominal_tokens_per_step, "nominal_sequence": self.nominal_sequence}
               if self.nominal_tokens_per_step else {}),
            **({"grant_ids": list(self.grant_ids)} if self.grant_ids else {}),
            **({"state_root": self.state_root} if self.state_root else {}),
            **({"data_span": self.data_span} if self.data_span else {}),
        }

    @classmethod
    def from_dict(cls, d: Mapping) -> "Envelope":
        validate_home_map_binding(d)
        try:
            return cls(
                run_epoch=d["run_epoch"], term=d["term"], fragment_id=d["fragment_id"],
                version=d["version"], node_id=d["node_id"], incarnation=d["incarnation"],
                offer_id=d["offer_id"], c_tokens=d["c_tokens"], c_steps=d["c_steps"],
                base_digest=d["base_digest"],
                lanes=tuple(LanePacket.from_dict(x) for x in d["lanes"]),
                step_s=d.get("step_s", 0.0), density=d.get("density", 0.0),
                density_epoch=d.get("density_epoch", -1),
                fragment_generation=d.get("fragment_generation", 0),
                nominal_tokens_per_step=d.get("nominal_tokens_per_step", 0),
                nominal_sequence=d.get("nominal_sequence", 0),
                pacing=tuple(d.get("pacing", ())),
                grant_ids=tuple(d.get("grant_ids", ())),
                state_root=d.get("state_root", ""),
                data_span=d.get("data_span", ""),
            )
        except KeyError as exc:
            raise WireError(f"Envelope missing field {exc.args[0]!r}") from exc

    def canonical_bytes(self) -> bytes:
        return canonical_json(self.to_dict())

    @property
    def hash(self) -> str:
        return blake(self.canonical_bytes())


# --------------------------------------------------------------------------
# Contributor / VersionRecord
# --------------------------------------------------------------------------

def _freeze_per_class(mapping, name: str) -> _FrozenMap:
    if not isinstance(mapping, Mapping):
        raise WireError(f"{name} must be a mapping")
    out = {}
    for cls in sorted(mapping):
        if cls not in (*CLASSES, "router_avg"):
            raise WireError(f"{name}: unknown merge class {cls!r}")
        stats = _freeze_stats(mapping[cls], f"{name}[{cls!r}]")
        missing = [k for k in PER_CLASS_KEYS if k not in stats]
        if missing:
            raise WireError(f"{name}[{cls!r}] missing {missing}")
        for key in ("g_norm", "e_norm", "n_used"):
            if stats[key] < 0.0:
                raise WireError(f"{name}[{cls!r}].{key} must be non-negative")
        if not 0.0 <= stats["s_debt"] <= 1.0:
            raise WireError(f"{name}[{cls!r}].s_debt must be in [0, 1]")
        # the update guards' pins, when a row carries them: only values the guards can produce (a clip scale
        # never enlarges, a weight is never negative, a router snapshot's share of the mean is at most all of it)
        if "guard_clip_scale" in stats and not 0.0 < stats["guard_clip_scale"] <= 1.0:
            raise WireError(f"{name}[{cls!r}].guard_clip_scale must be in (0, 1]")
        if "guard_weight" in stats and not 0.0 <= stats["guard_weight"] < float("inf"):
            raise WireError(f"{name}[{cls!r}].guard_weight must be finite and non-negative")
        if "guard_router_weight" in stats and not 0.0 <= stats["guard_router_weight"] <= 1.0:
            raise WireError(f"{name}[{cls!r}].guard_router_weight must be in [0, 1]")
        if "guard_ramp_rounds" in stats and not (0.0 <= stats["guard_ramp_rounds"] < 2.0 ** 31 and float(stats["guard_ramp_rounds"]).is_integer()):
            raise WireError(f"{name}[{cls!r}].guard_ramp_rounds must be a non-negative whole number")
        for _scale_key in ("guard_rep_scale", "guard_intake_scale"):
            if _scale_key in stats and not 0.0 < stats[_scale_key] <= 1.0:
                raise WireError(f"{name}[{cls!r}].{_scale_key} must be in (0, 1]")
        if "guard_cohort" in stats and stats["guard_cohort"] != 1.0:
            raise WireError(f"{name}[{cls!r}].guard_cohort must be 1 when present")
        out[cls] = stats
    return _FrozenMap(out)


@dataclass(frozen=True)
class Contributor:
    """One row of a VersionRecord (canonical order: sorted node_id)."""
    node_id: int
    incarnation: int
    offer_id: str
    c_tokens: int
    c_steps: int
    weight: float
    per_class: Mapping[str, Mapping[str, float]]   # cls -> {g_norm, e_norm, n_used, s_debt}
    disposition: str                                # "accepted" | "rejected:<reason>"
    step_s: float = 0.0                             # as reported in the envelope
    density: float = 0.0
    fragment_generation: int = 0

    def __post_init__(self) -> None:
        s = object.__setattr__
        s(self, "node_id", _int(self.node_id, "node_id", minimum=0))
        s(self, "incarnation", _int(self.incarnation, "incarnation", minimum=0))
        s(self, "offer_id", _str(self.offer_id, "offer_id"))
        s(self, "c_tokens", _int(self.c_tokens, "c_tokens", minimum=0))
        s(self, "c_steps", _int(self.c_steps, "c_steps", minimum=1))
        s(self, "weight", _finite(self.weight, "weight"))
        s(self, "fragment_generation", _int(self.fragment_generation, "fragment_generation", minimum=0))
        s(self, "step_s", _finite(self.step_s, "step_s"))
        s(self, "density", _finite(self.density, "density"))
        if self.density > 1.0:
            raise WireError("density must be in [0, 1]")
        s(self, "per_class", _freeze_per_class(self.per_class, "per_class"))
        disp = _str(self.disposition, "disposition")
        if disp != ACCEPTED:
            if not disp.startswith(REJECTED_PREFIX) or len(disp) == len(REJECTED_PREFIX):
                raise WireError(f"bad disposition {disp!r}")
            if self.weight != 0.0:
                raise WireError("a rejected contributor carries weight 0")
        else:
            if self.weight <= 0.0:
                raise WireError("an accepted contributor carries a positive weight")
            if not self.per_class:
                raise WireError("an accepted contributor accounts for every class it sent")
        s(self, "disposition", disp)

    @property
    def accepted(self) -> bool:
        return self.disposition == ACCEPTED

    @property
    def reason(self) -> str | None:
        return rejection_reason(self.disposition)

    @property
    def sort_key(self) -> tuple[int, int, str]:
        return (self.node_id, self.incarnation, self.offer_id)

    def to_dict(self) -> dict:
        return {
            "node_id": int(self.node_id), "incarnation": int(self.incarnation),
            "offer_id": self.offer_id, "c_tokens": int(self.c_tokens), "c_steps": int(self.c_steps),
            "weight": float(self.weight),
            "per_class": {cls: dict(stats) for cls, stats in self.per_class.items()},
            "disposition": self.disposition,
            "step_s": float(self.step_s), "density": float(self.density),
            **({"fragment_generation": self.fragment_generation} if self.fragment_generation else {}),
        }

    @classmethod
    def from_dict(cls, d: Mapping) -> "Contributor":
        try:
            return cls(
                node_id=d["node_id"], incarnation=d["incarnation"], offer_id=d["offer_id"],
                c_tokens=d["c_tokens"], c_steps=d["c_steps"], weight=d["weight"],
                per_class=d["per_class"], disposition=d["disposition"],
                step_s=d.get("step_s", 0.0), density=d.get("density", 0.0),
                fragment_generation=d.get("fragment_generation", 0),
            )
        except KeyError as exc:
            raise WireError(f"Contributor missing field {exc.args[0]!r}") from exc


@dataclass(frozen=True)
class VersionRecord:
    """The transition (p, v -> v+1). `term` is the HOME's lease term that
    committed it (per home, independent across the four relays); a box
    tracks the term per fragment from these records."""
    run_epoch: int
    term: int               # the fragment's HOME term
    fragment_id: int
    version: int            # the NEW version (>= 1)
    kind: str               # UPDATE | NOOP
    reason: str             # "" | quorum | cohort | halt
    digest: str             # digest of Pub(version)
    prev_digest: str        # digest of Pub(version - 1)
    blob_cid: str           # "" for NOOP
    contributors: tuple[Contributor, ...]
    stats: Mapping[str, float]
    reduction: str
    code_version: str
    env_digest: str
    final: bool = False     # the fragment's FINAL record: NOOP reason final; the relay seals the fragment

    def __post_init__(self) -> None:
        s = object.__setattr__
        s(self, "final", bool(self.final))
        s(self, "run_epoch", _int(self.run_epoch, "run_epoch", minimum=0))
        s(self, "term", _int(self.term, "term", minimum=0))
        s(self, "fragment_id", _int(self.fragment_id, "fragment_id", minimum=0))
        s(self, "version", _int(self.version, "version", minimum=1))
        kind = _str(self.kind, "kind")
        if kind not in KINDS:
            raise WireError(f"bad record kind {kind!r}")
        s(self, "kind", kind)
        reason = _str(self.reason, "reason", allow_empty=True)
        s(self, "reason", reason)
        s(self, "digest", _str(self.digest, "digest"))
        s(self, "prev_digest", _str(self.prev_digest, "prev_digest"))
        s(self, "blob_cid", _str(self.blob_cid, "blob_cid", allow_empty=True))
        rows = tuple(self.contributors)
        for row in rows:
            if not isinstance(row, Contributor):
                raise WireError("contributors must be Contributor values")
        keys = [row.sort_key for row in rows]
        if keys != sorted(keys):
            raise WireError("contributors must be sorted by (node_id, incarnation, offer_id)")
        offers = [row.offer_id for row in rows]
        if len(set(offers)) != len(offers):
            raise WireError("contributors must name distinct offer ids")
        # Every accepted row accounts for the SAME class set (the fragment's
        # layout): a row missing a class would let the box default that
        # class's debt to "fully applied" and silently lose its re-credit.
        class_sets = {tuple(sorted(row.per_class)) for row in rows if row.accepted}
        if len(class_sets) > 1:
            raise WireError(f"accepted contributors disagree on the class set: {sorted(class_sets)}")
        s(self, "contributors", rows)
        s(self, "stats", _freeze_stats(self.stats, "stats"))
        s(self, "reduction", _str(self.reduction, "reduction"))
        s(self, "code_version", _str(self.code_version, "code_version"))
        s(self, "env_digest", _str(self.env_digest, "env_digest"))
        if kind == KIND_NOOP:
            if reason not in NOOP_REASONS:
                raise WireError(f"a NOOP names its reason (one of {NOOP_REASONS}), got {reason!r}")
            if self.digest != self.prev_digest:
                raise WireError("a NOOP does not change the digest")
            if self.blob_cid:
                raise WireError("a NOOP has no blob")
            if any(row.accepted for row in rows):
                raise WireError("a NOOP rejects every contributor")
            if reason == REASON_FINAL:
                s(self, "final", True)      # reason "final" IS the seal; the flag follows (relay does the same)
            elif self.final:
                raise WireError("final is set only on the NOOP with reason final")
        else:
            if self.final:
                raise WireError("a FINAL record is a NOOP")
            if reason:
                raise WireError("an UPDATE carries no reason")
            if not self.blob_cid:
                raise WireError("an UPDATE names its blob")
            if not any(row.accepted for row in rows):
                raise WireError("an UPDATE has at least one accepted contributor")

    @property
    def is_noop(self) -> bool:
        return self.kind == KIND_NOOP

    def accepted(self) -> tuple[Contributor, ...]:
        return tuple(row for row in self.contributors if row.accepted)

    def disposition_of(self, offer_id: str, incarnation: int) -> Contributor | None:
        """The row for (offer_id, incarnation); None == late (absent)."""
        for row in self.contributors:
            if row.offer_id == offer_id and row.incarnation == int(incarnation):
                return row
        return None

    def to_dict(self) -> dict:
        return {
            **home_map_binding(self.run_epoch),
            "run_epoch": int(self.run_epoch), "term": int(self.term),
            "fragment_id": int(self.fragment_id), "version": int(self.version),
            "kind": self.kind, "reason": self.reason,
            "digest": self.digest, "prev_digest": self.prev_digest, "blob_cid": self.blob_cid,
            "contributors": [row.to_dict() for row in self.contributors],
            "stats": dict(self.stats),
            "reduction": self.reduction, "code_version": self.code_version,
            "env_digest": self.env_digest, "final": bool(self.final),
        }

    @classmethod
    def from_dict(cls, d: Mapping) -> "VersionRecord":
        validate_home_map_binding(d)
        try:
            return cls(
                run_epoch=d["run_epoch"], term=d["term"], fragment_id=d["fragment_id"],
                version=d["version"], kind=d["kind"], reason=d.get("reason", ""),
                digest=d["digest"], prev_digest=d["prev_digest"], blob_cid=d.get("blob_cid", ""),
                contributors=tuple(Contributor.from_dict(x) for x in d.get("contributors", ())),
                stats=d.get("stats", {}), reduction=d["reduction"],
                code_version=d["code_version"], env_digest=d["env_digest"],
                final=bool(d.get("final", False)),
            )
        except KeyError as exc:
            raise WireError(f"VersionRecord missing field {exc.args[0]!r}") from exc

    def canonical_bytes(self) -> bytes:
        return canonical_json(self.to_dict())

    @property
    def hash(self) -> str:
        return blake(self.canonical_bytes())


# --------------------------------------------------------------------------
# Checkpoint
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class Checkpoint:
    """Per fragment, every A versions; replicated to all relays. `ingest_seq`
    is the highest relay envelope sequence for this fragment the syncer had
    ingested when it took the checkpoint: every envelope at or below it is
    accounted for by records up to `version` or was dropped, so a restart
    resumes pulling from min(ingest_seq) over its home fragments (stale
    re-pulls are refused by exact-version admission)."""
    fragment_id: int
    version: int
    term: int
    run_epoch: int
    roster_epoch: int
    ingest_seq: int
    pub_cid: str
    u_cid: str
    controller_cid: str
    digest: str             # digest of Pub(version) == the record digest
    env_digest: str
    meta_cid: str = ""      # safety + config-history payload ("meta"): RMS window, halts/stopped/sealed, epochs

    def __post_init__(self) -> None:
        s = object.__setattr__
        for name in ("fragment_id", "version", "term", "run_epoch", "roster_epoch", "ingest_seq"):
            s(self, name, _int(getattr(self, name), name, minimum=0))
        for name in ("pub_cid", "u_cid", "controller_cid", "digest", "env_digest"):
            s(self, name, _str(getattr(self, name), name))
        s(self, "meta_cid", _str(self.meta_cid, "meta_cid", allow_empty=True))

    @property
    def cids(self) -> tuple[str, ...]:
        base = (self.pub_cid, self.u_cid, self.controller_cid)
        return base + ((self.meta_cid,) if self.meta_cid else ())

    def to_dict(self) -> dict:
        return {
            "fragment_id": int(self.fragment_id), "version": int(self.version), "term": int(self.term),
            **home_map_binding(self.run_epoch),
            "run_epoch": int(self.run_epoch), "roster_epoch": int(self.roster_epoch),
            "ingest_seq": int(self.ingest_seq),
            "pub_cid": self.pub_cid, "u_cid": self.u_cid, "controller_cid": self.controller_cid,
            "digest": self.digest, "env_digest": self.env_digest, "meta_cid": self.meta_cid,
        }

    @classmethod
    def from_dict(cls, d: Mapping) -> "Checkpoint":
        validate_home_map_binding(d)
        try:
            return cls(**{k: d[k] for k in cls.__dataclass_fields__ if k != "meta_cid"}, meta_cid=str(d.get("meta_cid", "") or ""))
        except KeyError as exc:
            raise WireError(f"Checkpoint missing field {exc.args[0]!r}") from exc

    def canonical_bytes(self) -> bytes:
        return canonical_json(self.to_dict())

    @property
    def hash(self) -> str:
        return blake(self.canonical_bytes())


def sort_contributors(rows: Sequence[Contributor]) -> tuple[Contributor, ...]:
    """Canonical row order: sorted node_id (ties: incarnation, offer_id)."""
    return tuple(sorted(rows, key=lambda r: r.sort_key))
