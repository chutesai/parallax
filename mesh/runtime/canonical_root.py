"""Canonical shared-state definitions for the trunk contract (M0, 2026-09-04).

These are the DEFINITIONS every other piece builds on (NEXT_RUN_CONTRACT
section 10, review round 4 item 1): canonical serialization, record hash,
the global shared-state root, offer binding and fixed bounds. Torch-free,
dependency-free, deterministic: the same inputs must hash identically on a
relay, a trainer and an offline verifier.

Vocabulary
  fragment        one of F trunk fragments (F = MESH_PX_OUTER_FRAGMENTS)
  seq             dense per-fragment sequence number of the canonical chain
                  (1-based; NOOP records consume a seq too)
  fragment_digest blake2b-128 hex of the fragment's canonical post-state
                  bytes after applying record `seq`
  GlobalRoot      the full shared dependency root a node references: every
                  fragment's (seq, digest), every enabled plane's
                  (version, cid), the indexer bundle cid, run/config/roster
                  epochs. Offers are pinned to a GlobalRoot hash, never to a
                  single fragment's base (round-4 item 1.2).
  ChainRecord     one canonical transition of one fragment: UPDATE (cid of
                  the canonical delta bytes + post digest) or NOOP (no
                  transition; post digest == pre digest), with predecessor
                  hash, base root hash, authority term, contributor set and
                  aggregation metadata. Records are content-addressed; the
                  chain is a hash chain per fragment.
  OfferBinding    what a contribution carries: run/authority epoch and term,
                  fragment, base root hash, roster epoch, node id and
                  incarnation, offer id, capture step, payload digest.
  Bounds          offline-declared limits an offer/aggregate must satisfy
                  (never cohort-relative: round-4 item 1.5).
"""
from __future__ import annotations

import hashlib
import copy
import json
import math
from dataclasses import dataclass, field, asdict
from typing import Mapping, Sequence

DIGEST_BYTES = 16


def blake(data: bytes) -> str:
    return hashlib.blake2b(data, digest_size=DIGEST_BYTES).hexdigest()


def canonical_json(obj) -> bytes:
    """Deterministic JSON: sorted keys, no whitespace, no NaN/Infinity."""
    return json.dumps(
        obj, sort_keys=True, separators=(",", ":"), allow_nan=False, ensure_ascii=True
    ).encode("utf-8")


def tensor_digest(raw: bytes, *, dtype: str, shape: Sequence[int]) -> str:
    """Digest of a tensor's canonical bytes: dtype and shape are part of the
    identity (the same bytes as a different dtype are a different state)."""
    head = canonical_json({"dtype": str(dtype), "shape": [int(s) for s in shape]})
    h = hashlib.blake2b(digest_size=DIGEST_BYTES)
    h.update(head)
    h.update(b"\x00")
    h.update(raw)
    return h.hexdigest()


def fragment_state_digest(entries: Sequence[tuple[str, str]]) -> str:
    """Digest of a fragment's post-state from its (name, tensor_digest)
    entries; order-independent (sorted by name), so any layout yields one
    digest for one state."""
    return blake(canonical_json(sorted((str(n), str(d)) for n, d in entries)))


@dataclass(frozen=True)
class GlobalRoot:
    run_epoch: int
    config_digest: str
    roster_epoch: int
    fragments: tuple[tuple[int, str], ...]     # (seq, fragment_digest) per fragment id, dense 0..F-1
    planes: tuple[tuple[str, int, str], ...]   # (plane, version, cid), sorted by plane
    indexer_cid: str

    def __post_init__(self) -> None:
        if self.run_epoch < 0 or self.roster_epoch < 0:
            raise ValueError("epochs must be non-negative")
        if not self.fragments:
            raise ValueError("a root needs at least one fragment")
        for seq, dig in self.fragments:
            if int(seq) < 0 or len(str(dig)) != 2 * DIGEST_BYTES:
                raise ValueError(f"bad fragment entry {(seq, dig)!r}")
        names = [p for p, _, _ in self.planes]
        if names != sorted(names) or len(set(names)) != len(names):
            raise ValueError("planes must be sorted and unique")

    def to_dict(self) -> dict:
        return {
            "run_epoch": int(self.run_epoch),
            "config_digest": str(self.config_digest),
            "roster_epoch": int(self.roster_epoch),
            "fragments": [[int(s), str(d)] for s, d in self.fragments],
            "planes": [[str(p), int(v), str(c)] for p, v, c in self.planes],
            "indexer_cid": str(self.indexer_cid),
        }

    @classmethod
    def from_dict(cls, d: Mapping) -> "GlobalRoot":
        return cls(
            run_epoch=int(d["run_epoch"]), config_digest=str(d["config_digest"]),
            roster_epoch=int(d["roster_epoch"]),
            fragments=tuple((int(s), str(g)) for s, g in d["fragments"]),
            planes=tuple((str(p), int(v), str(c)) for p, v, c in d.get("planes", ())),
            indexer_cid=str(d.get("indexer_cid", "")),
        )

    def canonical_bytes(self) -> bytes:
        return canonical_json(self.to_dict())

    @property
    def hash(self) -> str:
        return blake(self.canonical_bytes())

    def fragment_seq(self, fragment_id: int) -> int:
        return int(self.fragments[int(fragment_id)][0])

    def fragment_digest(self, fragment_id: int) -> str:
        return str(self.fragments[int(fragment_id)][1])

    def advanced(self, fragment_id: int, *, seq: int, digest: str) -> "GlobalRoot":
        """The root after one fragment transition (seq must be exactly +1)."""
        cur_seq = self.fragment_seq(fragment_id)
        if int(seq) != cur_seq + 1:
            raise ValueError(f"fragment {fragment_id}: seq {seq} is not {cur_seq}+1")
        frags = list(self.fragments)
        frags[int(fragment_id)] = (int(seq), str(digest))
        return GlobalRoot(
            run_epoch=self.run_epoch, config_digest=self.config_digest,
            roster_epoch=self.roster_epoch, fragments=tuple(frags),
            planes=self.planes, indexer_cid=self.indexer_cid,
        )


UPDATE = "UPDATE"
NOOP = "NOOP"
GENESIS_PREV = "0" * (2 * DIGEST_BYTES)



class _FrozenDict(dict):
    """Read-only dict for record metadata: mutation raises, deep copies and
    pickles come back as plain dicts (so `dataclasses.asdict` works)."""

    def _blocked(self, *a, **k):
        raise TypeError("ChainRecord.aggregation is frozen")

    __setitem__ = __delitem__ = update = pop = popitem = clear = setdefault = _blocked  # type: ignore[assignment]

    def __deepcopy__(self, memo):
        return copy.deepcopy(dict(self), memo)

    def __reduce__(self):
        return (dict, (dict(self),))


@dataclass(frozen=True)
class ChainRecord:
    run_epoch: int
    fragment_id: int
    seq: int
    kind: str                       # UPDATE | NOOP
    term: int                       # authority term that appended it
    prev_hash: str                  # hash of record seq-1 of this fragment (GENESIS_PREV for seq 1)
    base_root_hash: str             # GlobalRoot hash every included offer was pinned to
    pre_digest: str                 # fragment digest before the transition
    post_digest: str                # fragment digest after (== pre for NOOP)
    delta_cid: str = ""             # canonical delta bytes (UPDATE only)
    delta_digest: str = ""          # blake of the delta bytes (UPDATE only)
    contributors: tuple[int, ...] = ()      # node ids, sorted (UPDATE)
    offer_ids: tuple[str, ...] = ()         # sorted (UPDATE)
    aggregation: Mapping[str, object] = field(default_factory=dict)  # deterministic metadata (weights, codec, bounds id)
    reason: str = ""                # NOOP reason (abandoned | pause | quorum | halt)

    def __post_init__(self) -> None:
        # Freeze the metadata so nothing can change between linkage
        # validation and hashing (Review r5 #7); values must be canonical-JSON
        # encodable, which is checked here rather than at hash time.
        frozen = _FrozenDict(json.loads(canonical_json(dict(self.aggregation))))
        object.__setattr__(self, "aggregation", frozen)
        object.__setattr__(self, "contributors", tuple(int(c) for c in self.contributors))
        object.__setattr__(self, "offer_ids", tuple(str(o) for o in self.offer_ids))
        if self.kind not in (UPDATE, NOOP):
            raise ValueError(f"bad record kind {self.kind!r}")
        if self.seq < 1:
            raise ValueError("seq is 1-based")
        if self.kind == NOOP and self.post_digest != self.pre_digest:
            raise ValueError("a NOOP does not change the fragment digest")
        if self.kind == UPDATE and (not self.delta_cid or not self.delta_digest):
            raise ValueError("an UPDATE carries its delta cid and digest")
        if self.kind == UPDATE and not self.contributors:
            raise ValueError("an UPDATE names its contributors")
        if tuple(sorted(self.contributors)) != tuple(self.contributors):
            raise ValueError("contributors must be sorted")
        if tuple(sorted(self.offer_ids)) != tuple(self.offer_ids):
            raise ValueError("offer ids must be sorted")

    def to_dict(self) -> dict:
        d = asdict(self)
        d["contributors"] = [int(c) for c in self.contributors]
        d["offer_ids"] = [str(o) for o in self.offer_ids]
        d["aggregation"] = dict(self.aggregation)
        return d

    @classmethod
    def from_dict(cls, d: Mapping) -> "ChainRecord":
        return cls(
            run_epoch=int(d["run_epoch"]), fragment_id=int(d["fragment_id"]), seq=int(d["seq"]),
            kind=str(d["kind"]), term=int(d["term"]), prev_hash=str(d["prev_hash"]),
            base_root_hash=str(d["base_root_hash"]), pre_digest=str(d["pre_digest"]),
            post_digest=str(d["post_digest"]), delta_cid=str(d.get("delta_cid", "")),
            delta_digest=str(d.get("delta_digest", "")),
            contributors=tuple(int(c) for c in d.get("contributors", ())),
            offer_ids=tuple(str(o) for o in d.get("offer_ids", ())),
            aggregation=dict(d.get("aggregation", {})), reason=str(d.get("reason", "")),
        )

    def canonical_bytes(self) -> bytes:
        return canonical_json(self.to_dict())

    @property
    def hash(self) -> str:
        return blake(self.canonical_bytes())


def verify_chain(
    records: Sequence[ChainRecord],
    *,
    prev_hash: str = GENESIS_PREV,
    prev_post: str | None = None,
    expect_seq: int | None = None,
) -> None:
    """Raise if `records` (one fragment, ascending seq) is not one hash chain
    with contiguous seqs and matching pre/post digests.

    Anchoring a mid-chain suffix (a catch-up from an applied cursor): pass
    the cursor record's `hash` as `prev_hash`, its `post_digest` as
    `prev_post` and `cursor_seq + 1` as `expect_seq`; the first suffix
    record must then chain from exactly that cursor. The defaults verify a
    chain from genesis."""
    for r in records:
        if expect_seq is None:
            expect_seq = r.seq
        if r.seq != expect_seq:
            raise ValueError(f"fragment {r.fragment_id}: seq {r.seq} != expected {expect_seq}")
        if r.prev_hash != prev_hash:
            raise ValueError(f"fragment {r.fragment_id} seq {r.seq}: prev_hash mismatch")
        if prev_post is not None and r.pre_digest != prev_post:
            raise ValueError(f"fragment {r.fragment_id} seq {r.seq}: pre_digest != previous post_digest")
        prev_hash = r.hash
        prev_post = r.post_digest
        expect_seq += 1


@dataclass(frozen=True)
class OfferBinding:
    run_epoch: int
    term: int
    fragment_id: int
    base_root_hash: str
    roster_epoch: int
    node_id: int
    incarnation: int
    offer_id: str
    capture_step: int
    payload_digest: str
    payload_bytes: int

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Mapping) -> "OfferBinding":
        return cls(**{k: (int(v) if k in ("run_epoch", "term", "fragment_id", "roster_epoch", "node_id", "incarnation", "capture_step", "payload_bytes") else str(v)) for k, v in d.items() if k in cls.__dataclass_fields__})

    def canonical_bytes(self) -> bytes:
        return canonical_json(self.to_dict())

    @property
    def hash(self) -> str:
        return blake(self.canonical_bytes())


@dataclass(frozen=True)
class Bounds:
    """Offline-declared admission and aggregate bounds. Every limit is an
    absolute number fixed before launch; nothing here is computed from the
    cohort being judged."""
    bounds_id: str
    max_offer_age_seqs: int = 1             # an offer must be pinned to the CURRENT root
    max_offer_rms: float = float("inf")     # RMS of the delta payload (per fragment)
    max_offer_abs: float = float("inf")     # max |element|
    max_aggregate_rms: float = float("inf")
    max_aggregate_abs: float = float("inf")
    max_cumulative_rms: float = float("inf")   # over the last `cumulative_window` records
    cumulative_window: int = 24
    min_quorum_owners: int = 1

    def to_dict(self) -> dict:
        d = asdict(self)
        for k, v in list(d.items()):
            if isinstance(v, float) and not math.isfinite(v):
                d[k] = "inf" if v > 0 else "-inf"   # canonical_json forbids NaN/Infinity
        return d

    @property
    def hash(self) -> str:
        return blake(canonical_json(self.to_dict()))


@dataclass(frozen=True)
class Member:
    """Roster entry: owners and learners are both members. Owners count for
    quorum; every member's admitted offer enters the weighted mean at its
    `weight` (learner evidence is used, it is never excluded by role)."""
    incarnation: int
    weight: float = 1.0
    owner: bool = False


@dataclass(frozen=True)
class Admission:
    ok: bool
    reason: str      # admitted | wrong_root | wrong_epoch | stale_term | not_member | stale_incarnation | duplicate | too_old | nonfinite | rms_bound | abs_bound | zero_weight
    weight: float = 0.0


def admit_offer(
    offer: OfferBinding, *, current_root: GlobalRoot, term: int,
    roster: Mapping[int, Member], seen_offer_ids: set, bounds: Bounds,
    payload_stats: Mapping[str, float],
) -> Admission:
    """The single admission predicate (round-4 section 3): roster member
    (owner OR learner: learner evidence is used), fresh incarnation, exact
    global root, current term, not a duplicate, finite, within absolute
    bounds. The admitted offer carries the member's role weight for the
    weighted mean; quorum is the caller's concern and counts owners only.
    `payload_stats` carries "rms", "max_abs" and "finite" computed from the
    decoded delta by the caller."""
    if offer.run_epoch != current_root.run_epoch:
        return Admission(False, "wrong_epoch")
    if offer.term != term:
        return Admission(False, "stale_term")
    member = roster.get(offer.node_id)
    if member is None:
        return Admission(False, "not_member")
    if int(member.incarnation) != int(offer.incarnation):
        return Admission(False, "stale_incarnation")
    if float(member.weight) <= 0.0:
        return Admission(False, "zero_weight")
    if offer.roster_epoch != current_root.roster_epoch:
        return Admission(False, "wrong_epoch")
    if offer.base_root_hash != current_root.hash:
        return Admission(False, "wrong_root")
    if offer.offer_id in seen_offer_ids:
        return Admission(False, "duplicate")
    if not bool(payload_stats.get("finite", False)):
        return Admission(False, "nonfinite")
    try:
        rms = float(payload_stats["rms"])
        max_abs = float(payload_stats["max_abs"])
    except (KeyError, TypeError, ValueError):
        return Admission(False, "nonfinite")   # statistics are mandatory
    if not (math.isfinite(rms) and math.isfinite(max_abs)) or rms < 0.0 or max_abs < 0.0:
        return Admission(False, "nonfinite")   # NaN compares false against every bound
    if rms > bounds.max_offer_rms:
        return Admission(False, "rms_bound")
    if max_abs > bounds.max_offer_abs:
        return Admission(False, "abs_bound")
    return Admission(True, "admitted", float(member.weight))
