"""Hierarchical merge: node-local -> regional -> global, with inclusion.

Linear families (exact mean) contract through a tree. Every trainer
sends one contribution to its regional syncer; regionals exchange one
partial; every trainer fetches one result. Download is O(1) in C.

Non-linear families (coupled Sparse-RDA) cannot pre-reduce: each peer
must be unit-normalized before averaging. Regionals still gather, but
the committer sees individuals. The inclusion set is the same contract
either way: a contributor can ask "was my digest in this result?" and
apply the matching correction.

Canonical (sorted-region) order is load-bearing. Arrival-order sums
diverge in the last bits across relays, and the two halves of the
fleet then train different references forever.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from mesh.runtime.backbone.aggregate import (
    Accumulator,
    MergeError,
    combine_regions,
)
from mesh.runtime.fabric.digest import (
    contrib_digest,
    inclusion_of,
    pack_digests,
    unpack_digests,
)


@dataclass(frozen=True)
class RegionPartial:
    region: str
    accumulator: Accumulator

    @property
    def included_digests(self) -> bytes:
        return self.accumulator.included_blob()

    def to_bytes(self) -> bytes:
        return self.accumulator.to_partial_bytes()

    @classmethod
    def from_bytes(cls, region: str, raw: bytes) -> "RegionPartial":
        return cls(region=region, accumulator=Accumulator.from_partial_bytes(raw))


@dataclass(frozen=True)
class CommittedResult:
    mean: np.ndarray
    weight: float
    contributors: tuple[int, ...]
    included_digests: bytes
    round_key: str
    terminal: bool = True

    def includes(self, digest: bytes) -> bool:
        return inclusion_of(digest, self.included_digests)

    def apply(self, own: np.ndarray, *, included: bool) -> np.ndarray:
        return apply_correction(own, self.mean, included=included)


def apply_correction(
    own: np.ndarray, mean: np.ndarray, *, included: bool
) -> np.ndarray:
    """The two opposite corrections, now distinguishable.

    Included: the caller's mass is already in the mean, so apply
    ``mean - own``. Excluded or lost: apply ``mean`` and keep ``own``
    in (param - reference) as error feedback for the next window.
    """
    own_arr = np.asarray(own, dtype=np.float32)
    mean_arr = np.asarray(mean, dtype=np.float32)
    if own_arr.shape != mean_arr.shape:
        raise MergeError(
            f"own shape {own_arr.shape} does not match mean {mean_arr.shape}"
        )
    if included:
        return mean_arr - own_arr
    return mean_arr.copy()


class HierarchicalReducer:
    """One collective round, split by region, committed once.

    Contributions are identified by ``(composer_id, contrib_digest)``.
    A retry with the same digest is the lost-ack path (not folded
    twice). A different digest for an already-folded composer is
    ``ContributionIdentityChanged`` -- never silently subtract a newer
    snapshot from an older result.
    """

    def __init__(self, numel: int, *, round_key: str = "") -> None:
        self.numel = int(numel)
        self.round_key = round_key
        self._regions: dict[str, Accumulator] = {}
        self._committed: CommittedResult | None = None
        self._tombstoned = False

    @property
    def committed(self) -> CommittedResult | None:
        return self._committed

    @property
    def tombstoned(self) -> bool:
        return self._tombstoned

    def contribute(
        self,
        region: str,
        composer_id: int,
        values,
        *,
        weight: float = 1.0,
        digest: bytes = b"",
        round_key: str = "",
    ) -> bytes:
        if self._tombstoned:
            raise MergeError("round is tombstoned; INCLUDED=false terminal=true")
        if self._committed is not None:
            raise MergeError("round already committed")
        acc = self._regions.get(region)
        if acc is None:
            acc = Accumulator.empty(self.numel)
            self._regions[region] = acc
        payload = np.ascontiguousarray(np.asarray(values, dtype=np.float32))
        digest_bytes = digest or contrib_digest(
            payload.tobytes(),
            round_key=round_key or self.round_key,
            composer_id=composer_id,
        )
        acc.add(
            payload,
            weight=weight,
            composer_id=composer_id,
            contrib_digest=digest_bytes,
        )
        return digest_bytes

    def regional_partial(self, region: str) -> RegionPartial:
        acc = self._regions.get(region)
        if acc is None:
            raise MergeError(f"no contributions from region {region!r}")
        return RegionPartial(region=region, accumulator=acc)

    def absorb_partial(self, partial: RegionPartial) -> None:
        if self._tombstoned or self._committed is not None:
            raise MergeError("cannot absorb into a terminal round")
        existing = self._regions.get(partial.region)
        if existing is None:
            self._regions[partial.region] = Accumulator.from_partial_bytes(
                partial.to_bytes()
            )
            return
        existing.absorb_partial(partial.accumulator)

    def commit(self) -> CommittedResult:
        if self._tombstoned:
            raise MergeError("round is tombstoned")
        if self._committed is not None:
            return self._committed
        if not self._regions:
            raise MergeError("cannot commit an empty round")
        combined = combine_regions(self._regions, numel=self.numel)
        blob = combined.included_blob()
        result = CommittedResult(
            mean=combined.mean(),
            weight=float(combined.weight),
            contributors=tuple(sorted(combined.contributors)),
            included_digests=blob,
            round_key=self.round_key,
            terminal=True,
        )
        self._committed = result
        return result

    def tombstone(self) -> None:
        """A committed key stays terminal after result GC.

        Late Contribute cannot reopen a GC'd round and recompute a
        different mean. The client applies the excluded branch.
        """
        self._tombstoned = True

    def inclusion_of(self, digest: bytes) -> bool:
        if self._committed is None:
            return False
        return self._committed.includes(digest)
