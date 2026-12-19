"""Merge math for the backbone. Exactness and determinism live here.

**numpy only, deliberately.** The backbone is a CPU aggregator that computes
weighted sums; it has no business dragging in a 2 GB deep-learning framework.
Keeping it torch-free means a backbone node is "a CPU box with numpy and
grpcio" -- which is the difference between a fleet anyone can add capacity to
and one that needs a bespoke install. The GPU-side client keeps torch and
converts at the boundary.

Two properties carry the whole design, and both are easy to lose silently:

1. **One committed result per round key.** Every participant must apply the
   SAME bytes. A merge that returned a slightly different tensor to a late
   joiner would desynchronise references across the fleet, and nothing would
   raise -- the shapes are right and training continues, drifting.

2. **Bit-identical results on independent backbones.** Each backbone folds its
   own region, then the regions are combined. Floating point addition is not
   associative, so combining in arrival order would give the Relay_c backbone
   and the Relay_d backbone results differing in the last bits -- and their
   clients would then hold different references forever. Partials are always
   combined in canonical (sorted) order, never arrival order.

Accumulation is fp32 regardless of the wire dtype: contributions arrive in
bf16 to halve WAN bytes, but summing bf16 in bf16 loses ~3 decimal digits by
the twentieth contributor. The rounding that matters is applied once, on the
way back out.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass, field

import numpy as np

_PARTIAL_MAGIC = 0x4D42_5031  # "MBP1"
_PARTIAL_HEADER = struct.Struct("<IQdI")  # magic, numel, weight, contributors


class MergeError(RuntimeError):
    """Raised when a contribution cannot be folded into a round."""


class DuplicateContribution(MergeError):
    """A composer contributed to the same round twice."""

    def __init__(self, composer_id: int) -> None:
        super().__init__(f"composer {composer_id} already contributed")
        self.composer_id = int(composer_id)


class ContributionIdentityChanged(MergeError):
    """Same composer, different snapshot -- never fold the new bytes.

    A retry must reuse the original snapshot+digest. Accepting a different
    digest would subtract a newer local delta from an older mean and erase
    intervening training. The sender keeps the new delta as error feedback.
    """

    def __init__(self, composer_id: int) -> None:
        super().__init__(
            f"contribution_identity_changed: composer {composer_id} "
            "retried with a different digest"
        )
        self.composer_id = int(composer_id)


_DIGEST_MAGIC = 0x4D42_4431  # "MBD1"
_DIGEST_HEADER = struct.Struct("<II")  # magic, count


def _bf16_to_f32(raw: np.ndarray) -> np.ndarray:
    """bfloat16 bits -> float32. bf16 is just fp32 with the low 16 bits cut."""
    wide = raw.astype(np.uint32) << 16
    return wide.view(np.float32)


def _f32_to_bf16(values: np.ndarray) -> np.ndarray:
    """float32 -> bfloat16 bits, round-to-nearest-EVEN.

    Truncation would be simpler and is what a naive implementation does, but
    it biases every value toward zero, and the bias accumulates over a long
    run because the same rounding is applied to every round. Matching torch's
    rounding also keeps the backbone's output identical to what a torch-side
    encoder would have produced, so a client can verify the merge locally.
    """
    bits = np.ascontiguousarray(values, dtype=np.float32).view(np.uint32)
    # NaN must stay NaN rather than rounding into an infinity.
    is_nan = (bits & 0x7FFF_FFFF) > 0x7F80_0000
    rounding_bias = ((bits >> 16) & 1) + 0x7FFF
    out = ((bits + rounding_bias) >> 16).astype(np.uint16)
    if np.any(is_nan):
        out = np.where(is_nan, np.uint16(0x7FC0), out)
    return out


def decode_payload(payload: bytes, dtype: str) -> np.ndarray:
    """Wire bytes -> float32 array (or uint8 for the opaque "u8" dtype)."""
    if dtype == "u8":
        # Opaque bytes, verbatim. The gdn2c canonical lane ships an
        # ALREADY-PACKED byte buffer (bf16 factors + framing); widening each
        # byte to a float32 quadrupled every gdn2c byte on the wire in both
        # directions. The hub never does arithmetic on gather packets, so
        # bytes stay bytes.
        return np.frombuffer(payload, dtype=np.uint8)
    if dtype == "f32":
        if len(payload) % 4:
            raise MergeError(
                f"payload of {len(payload)} bytes is not whole f32 elements"
            )
        # Read-only view, deliberately NOT copied. Every consumer reads it
        # (accumulator sums allocate their own output; gather stores it
        # verbatim), and the view pins `payload` -- the same bytes either
        # way. For an outer-lane packet this saves a full payload-sized copy
        # on the hot commit path.
        return np.frombuffer(payload, dtype=np.float32)
    if dtype == "bf16":
        if len(payload) % 2:
            raise MergeError(
                f"payload of {len(payload)} bytes is not whole bf16 elements"
            )
        return _bf16_to_f32(np.frombuffer(payload, dtype=np.uint16))
    if dtype == "f16":
        if len(payload) % 2:
            raise MergeError(
                f"payload of {len(payload)} bytes is not whole f16 elements"
            )
        return np.frombuffer(payload, dtype=np.float16).astype(np.float32)
    raise MergeError(f"unsupported contribution dtype {dtype!r}")


def encode_payload(values: np.ndarray, dtype: str) -> bytes:
    """float32 array -> wire bytes in the requested dtype."""
    if dtype == "u8":
        # Opaque bytes. Values may arrive as uint8 (native) or as float32
        # holding integral 0..255 (a packet decoded by an older peer's f32
        # widening); both round-trip exactly.
        return np.ascontiguousarray(values, dtype=np.uint8).tobytes()
    values = np.ascontiguousarray(values, dtype=np.float32)
    if dtype == "f32":
        return values.tobytes()
    if dtype == "bf16":
        return _f32_to_bf16(values).tobytes()
    if dtype == "f16":
        return values.astype(np.float16).tobytes()
    raise MergeError(f"unsupported result dtype {dtype!r}")


@dataclass
class Accumulator:
    """Running weighted sum for one round key.

    Holds sum(w_i * x_i) and sum(w_i). The mean is only formed at commit time,
    so a partial can be shipped and combined without ever dividing early --
    dividing in stages would make the result depend on how contributors
    happened to be grouped across regions.
    """

    numel: int
    total: np.ndarray = field(repr=False)
    weight: float = 0.0
    contributors: set = field(default_factory=set)
    digests: dict = field(default_factory=dict)

    @classmethod
    def empty(cls, numel: int) -> "Accumulator":
        return cls(numel=numel, total=np.zeros(numel, dtype=np.float32))

    def included_blob(self) -> bytes:
        """Exact set of 32-byte digests, composer-id order. Empty if none."""
        items = [
            bytes(self.digests[cid])
            for cid in sorted(self.digests)
            if self.digests.get(cid)
        ]
        for item in items:
            if len(item) != 32:
                raise MergeError(f"contrib digest must be 32 bytes, got {len(item)}")
        return b"".join(items)

    def _record_digest(self, composer_id: int, contrib_digest: bytes | None) -> None:
        if composer_id in self.contributors:
            existing = bytes(self.digests.get(composer_id) or b"")
            incoming = bytes(contrib_digest or b"")
            if incoming and existing and incoming != existing:
                raise ContributionIdentityChanged(composer_id)
            raise DuplicateContribution(composer_id)
        if contrib_digest:
            digest = bytes(contrib_digest)
            if len(digest) != 32:
                raise MergeError(
                    f"contrib digest must be 32 bytes, got {len(digest)}"
                )
            self.digests[int(composer_id)] = digest

    def add(
        self,
        values,
        *,
        weight: float,
        composer_id: int,
        contrib_digest: bytes | None = None,
    ) -> None:
        # Coerce rather than demand ndarray. A torch tensor arrives here from
        # any caller that has torch loaded, and `tensor.size` is a METHOD --
        # so a bare `values.size` silently compares a bound method to an int
        # and reports nonsense. asarray goes through __array__ and gives one
        # code path for both.
        values = np.asarray(values, dtype=np.float32)
        if values.size != self.numel:
            raise MergeError(
                f"contribution has {values.size} elements, round expects "
                f"{self.numel}"
            )
        if not np.isfinite(weight) or weight < 0.0:
            raise MergeError(
                f"contribution weight must be finite and >= 0, got {weight}"
            )
        self._record_digest(composer_id, contrib_digest)
        self.total += values * np.float32(weight)
        self.weight += float(weight)
        self.contributors.add(int(composer_id))

    def absorb_partial(self, other: "Accumulator") -> None:
        """Fold another region's partial in. Caller enforces canonical order."""
        if other.numel != self.numel:
            raise MergeError(
                f"partial has {other.numel} elements, round expects {self.numel}"
            )
        overlap = self.contributors & other.contributors
        if overlap:
            raise MergeError(
                f"partial double-counts composers {sorted(overlap)[:8]}"
            )
        for composer_id, digest in other.digests.items():
            existing = bytes(self.digests.get(composer_id) or b"")
            incoming = bytes(digest or b"")
            if existing and incoming and existing != incoming:
                raise ContributionIdentityChanged(composer_id)
            if incoming:
                self.digests[int(composer_id)] = incoming
        self.total += other.total
        self.weight += other.weight
        self.contributors |= other.contributors

    def mean(self) -> np.ndarray:
        if self.weight <= 0.0:
            raise MergeError("cannot form a mean with zero total weight")
        return self.total / np.float32(self.weight)

    def release_payloads(self) -> None:
        """Free the fp32 sum once the round is terminal (committed/fenced).

        Contributor identity and weight survive -- post-commit acks report
        them -- but the array serves no further purpose: terminal rounds
        refuse folds and ship no partials. Without this, every committed
        round pinned its full fp32 sum until count-cap eviction, which is
        how the 2026-08-09 relay_d relay reached 130 GB RSS. A post-release
        fold would broadcast-fail loudly (size-0 total), and is unreachable
        because terminality is checked first under the round lock.
        """
        self.total = np.zeros(0, dtype=np.float32)

    def to_partial_bytes(self) -> bytes:
        """Serialize as a region partial: fp32 sum + weight + contributor ids.

        Contributor ids travel so the far side can reject a double count
        rather than quietly producing a mean over a multiset.
        """
        ids = sorted(self.contributors)
        head = _PARTIAL_HEADER.pack(
            _PARTIAL_MAGIC, self.numel, self.weight, len(ids)
        )
        body = (
            head
            + struct.pack(f"<{len(ids)}I", *ids)
            + np.ascontiguousarray(self.total, dtype=np.float32).tobytes()
        )
        digest_ids = [cid for cid in ids if self.digests.get(cid)]
        if not digest_ids:
            return body
        trailer = _DIGEST_HEADER.pack(_DIGEST_MAGIC, len(digest_ids))
        for cid in digest_ids:
            digest = bytes(self.digests[cid])
            if len(digest) != 32:
                raise MergeError(
                    f"contrib digest must be 32 bytes, got {len(digest)}"
                )
            trailer += struct.pack("<I", int(cid)) + digest
        return body + trailer

    @classmethod
    def from_partial_bytes(cls, raw: bytes) -> "Accumulator":
        if len(raw) < _PARTIAL_HEADER.size:
            raise MergeError("truncated partial header")
        magic, numel, weight, count = _PARTIAL_HEADER.unpack_from(raw, 0)
        if magic != _PARTIAL_MAGIC:
            raise MergeError("not a backbone partial frame")
        offset = _PARTIAL_HEADER.size
        ids = struct.unpack_from(f"<{count}I", raw, offset)
        offset += 4 * count
        expected = int(numel) * 4
        body = raw[offset : offset + expected]
        if len(body) != expected:
            raise MergeError(
                f"partial body is {len(body)} bytes, expected {expected}"
            )
        trailer = raw[offset + expected :]
        digests: dict = {}
        if trailer:
            if len(trailer) < _DIGEST_HEADER.size:
                raise MergeError("truncated digest trailer")
            dmagic, dcount = _DIGEST_HEADER.unpack_from(trailer, 0)
            if dmagic != _DIGEST_MAGIC:
                raise MergeError("partial has trailing bytes that are not digests")
            cursor = _DIGEST_HEADER.size
            for _ in range(int(dcount)):
                if cursor + 4 + 32 > len(trailer):
                    raise MergeError("truncated digest trailer entry")
                (composer_id,) = struct.unpack_from("<I", trailer, cursor)
                cursor += 4
                digests[int(composer_id)] = trailer[cursor : cursor + 32]
                cursor += 32
            if cursor != len(trailer):
                raise MergeError("digest trailer has trailing garbage")
        return cls(
            numel=int(numel),
            total=np.frombuffer(body, dtype=np.float32).copy(),
            weight=float(weight),
            contributors={int(i) for i in ids},
            digests=digests,
        )


def combine_regions(partials: dict, *, numel: int) -> Accumulator:
    """Combine regional partials in CANONICAL (sorted-region) order.

    Every backbone runs this over the same inputs, so every backbone gets a
    bit-identical sum -- which is what lets both serve a result their clients
    can apply interchangeably. Summing in arrival order instead would make
    Relay_c's answer differ from Relay_d's in the low bits, and the two halves
    of the fleet would drift apart with nothing to show for it.
    """
    combined = Accumulator.empty(numel)
    for region in sorted(partials):
        combined.absorb_partial(partials[region])
    return combined


# ---------------------------------------------------------------------------
# Consensus-tempered sparse RDA -- the backbone's SECOND merge mode.
#
# The tree families merge with a weighted mean, which is linear and therefore
# trivially hub-aggregatable. The backbone lane does not: coupled Sparse-RDA
# normalizes each peer's direction, averages the UNIT directions, and rescales
# by a capped amplification. That is a reduction, but a non-linear one, so it
# cannot ride the mean path.
#
# Historically that forced a second transport (px all_gather) alongside the
# backbone, and running two sync paths in production is exactly the failure
# mode we are eliminating: two codepaths, two failure surfaces, and a fleet
# that can be half-converged with nothing raising. So the merge moves HERE,
# to the one place that already holds every peer's contribution.
#
# What stays on the trainer: error feedback / debt, momentum, top-k selection
# and the reference. Those are per-node state and must not be centralized --
# only the cross-node reduction belongs at the hub.
#
# This implementation is a faithful port of
# `mesh.runtime.coupled_sparse_rda.consensus_tempered_rda`, and
# `tests/runtime/test_backbone_rda.py` pins it against that torch original.
# A drift between them would not raise: shapes stay right and training simply
# takes a slightly wrong outer step, forever.
# ---------------------------------------------------------------------------

_SPARSE_MAGIC = 0x4D42_5352  # "MBSR"
_SPARSE_HEADER = struct.Struct("<IQQd")  # magic, numel, nnz, exact_norm


def encode_sparse(
    indices: np.ndarray, values: np.ndarray, *, numel: int, exact_norm: float
) -> bytes:
    """Sparse direction on the wire: int32 indices + fp32 values + its norm.

    `exact_norm` is the norm of the DENSE delta before selection, not of the
    surviving values: the merge rescales the consensus direction by the mean
    exact norm, so shipping the post-selection norm would silently shrink
    every outer step by the fraction top-k dropped.
    """
    indices = np.ascontiguousarray(indices, dtype=np.int32)
    values = np.ascontiguousarray(values, dtype=np.float32)
    if indices.size != values.size:
        raise MergeError(
            f"sparse contribution has {indices.size} indices and "
            f"{values.size} values"
        )
    head = _SPARSE_HEADER.pack(
        _SPARSE_MAGIC, int(numel), int(indices.size), float(exact_norm)
    )
    return head + indices.tobytes() + values.tobytes()


def decode_sparse(raw: bytes):
    if len(raw) < _SPARSE_HEADER.size:
        raise MergeError("truncated sparse header")
    magic, numel, nnz, exact_norm = _SPARSE_HEADER.unpack_from(raw, 0)
    if magic != _SPARSE_MAGIC:
        raise MergeError("not a sparse contribution frame")
    offset = _SPARSE_HEADER.size
    idx_bytes = 4 * nnz
    val_bytes = 4 * nnz
    if len(raw) != offset + idx_bytes + val_bytes:
        raise MergeError(
            f"sparse body is {len(raw) - offset} bytes, expected "
            f"{idx_bytes + val_bytes}"
        )
    indices = np.frombuffer(raw, dtype=np.int32, count=nnz, offset=offset)
    values = np.frombuffer(
        raw, dtype=np.float32, count=nnz, offset=offset + idx_bytes
    )
    return {
        "numel": int(numel),
        "indices": indices,
        "values": values,
        "exact_norm": float(exact_norm),
    }


def consensus_tempered_rda(
    peer_directions: np.ndarray, exact_norms: np.ndarray, *,
    max_amplification: float,
):
    """RDA with a cap on amplification over the ordinary mean direction.

    Each peer is unit-normalized AFTER compression, so a peer that quantized
    harder does not lose influence. Amplification is 1/consensus: when peers
    agree the mean unit vector is long and little boost is needed; when they
    disagree it is short and the cap prevents amplifying disagreement into a
    large step.
    """
    directions = np.asarray(peer_directions, dtype=np.float32)
    if directions.ndim != 2:
        raise MergeError("peer_directions must have shape [peers, values]")
    exact_norms = np.asarray(exact_norms, dtype=np.float32).reshape(-1)
    if exact_norms.size != directions.shape[0]:
        raise MergeError("exact_norms must contain one scalar per peer")
    if max_amplification < 1.0:
        raise MergeError("max_amplification must be >= 1")

    eps = np.finfo(np.float32).tiny
    norms = np.linalg.norm(directions, axis=1)
    nonzero = norms > 0
    zero = np.zeros(directions.shape[1], dtype=np.float32)
    metrics = {
        "direction_consensus": 0.0,
        "rda_requested_amplification": 0.0,
        "rda_accepted_amplification": 0.0,
        "rda_output_norm": 0.0,
    }
    if not bool(nonzero.any()):
        return zero, metrics

    # Mean over the CONTRIBUTING peers only: a peer that sent nothing must not
    # dilute the direction toward zero (which would make the fleet look more
    # divided than it is and trigger spurious amplification).
    unit = directions[nonzero] / np.maximum(norms[nonzero], eps)[:, None]
    unit_mean = unit.mean(axis=0)
    consensus = float(np.linalg.norm(unit_mean))
    metrics["direction_consensus"] = consensus
    if consensus <= 1e-12:
        return zero, metrics

    requested = 1.0 / consensus
    accepted = min(requested, float(max_amplification))
    mean_norm = float(exact_norms.mean())
    merged = (unit_mean * np.float32(mean_norm * accepted)).astype(np.float32)
    metrics["rda_requested_amplification"] = requested
    metrics["rda_accepted_amplification"] = accepted
    metrics["rda_output_norm"] = float(np.linalg.norm(merged))
    return merged, metrics


class SparseRDAAccumulator:
    """Collects peers' sparse directions for one round, merges at commit.

    Unlike the mean accumulator this CANNOT fold incrementally: the merge
    normalizes each peer before averaging, so every contribution has to be
    retained until the round closes. That is the price of a non-linear merge,
    and it is bounded -- one sparse vector per participant per open round.
    """

    def __init__(self, numel: int, *, max_amplification: float) -> None:
        self.numel = int(numel)
        self.max_amplification = float(max_amplification)
        self.contributions: dict = {}
        self.digests: dict = {}
        # Set by release_payloads: contributor identity outlives the data.
        self._released_contributors: set | None = None

    @property
    def contributors(self) -> set:
        if self._released_contributors is not None:
            return set(self._released_contributors)
        return set(self.contributions)

    @property
    def weight(self) -> float:
        # Present so the round bookkeeping can treat both merge modes alike.
        return float(len(self.contributors))

    def included_blob(self) -> bytes:
        items = [
            bytes(self.digests[cid])
            for cid in sorted(self.digests)
            if self.digests.get(cid)
        ]
        return b"".join(items)

    def add(
        self,
        decoded: dict,
        *,
        composer_id: int,
        contrib_digest: bytes | None = None,
    ) -> None:
        if decoded["numel"] != self.numel:
            raise MergeError(
                f"sparse contribution spans {decoded['numel']} elements, "
                f"round expects {self.numel}"
            )
        incoming = bytes(contrib_digest or decoded.get("contrib_digest") or b"")
        if composer_id in self.contributions:
            existing = bytes(self.digests.get(composer_id) or b"")
            if incoming and existing and incoming != existing:
                raise ContributionIdentityChanged(composer_id)
            raise DuplicateContribution(composer_id)
        if incoming:
            if len(incoming) != 32:
                raise MergeError(
                    f"contrib digest must be 32 bytes, got {len(incoming)}"
                )
            self.digests[int(composer_id)] = incoming
        self.contributions[int(composer_id)] = decoded

    def absorb(self, other: "SparseRDAAccumulator") -> None:
        overlap = self.contributors & other.contributors
        if overlap:
            raise MergeError(
                f"partial double-counts composers {sorted(overlap)[:8]}"
            )
        self.contributions.update(other.contributions)
        self.digests.update(other.digests)

    def release_payloads(self) -> None:
        """Drop the retained sparse directions once the round is terminal.

        Same contract as Accumulator.release_payloads: identity and weight
        stay for post-commit bookkeeping, the data goes."""
        self._released_contributors = set(self.contributions)
        self.contributions.clear()

    def merge(self):
        if not self.contributions:
            raise MergeError("cannot merge an empty RDA round")
        # Densify in CANONICAL composer order so the stacked matrix -- and
        # therefore every float op below it -- is identical on any backbone
        # that computes this round.
        order = sorted(self.contributions)
        dense = np.zeros((len(order), self.numel), dtype=np.float32)
        norms = np.empty(len(order), dtype=np.float32)
        for row, composer_id in enumerate(order):
            item = self.contributions[composer_id]
            dense[row, item["indices"]] = item["values"]
            norms[row] = item["exact_norm"]
        return consensus_tempered_rda(
            dense, norms, max_amplification=self.max_amplification
        )

    def to_partial_bytes(self) -> bytes:
        """Region partial: every contribution, so the committer sees them all.

        A non-linear merge cannot be pre-reduced per region -- normalizing a
        regional average first would give a different answer than normalizing
        each peer. So a partial carries the raw set.
        """
        blobs = []
        for composer_id in sorted(self.contributions):
            item = self.contributions[composer_id]
            body = encode_sparse(
                item["indices"], item["values"],
                numel=item["numel"], exact_norm=item["exact_norm"],
            )
            blobs.append(struct.pack("<II", composer_id, len(body)) + body)
        return struct.pack("<Id", self.numel, self.max_amplification) + b"".join(blobs)

    @classmethod
    def from_partial_bytes(cls, raw: bytes) -> "SparseRDAAccumulator":
        numel, max_amp = struct.unpack_from("<Id", raw, 0)
        out = cls(int(numel), max_amplification=float(max_amp))
        offset = struct.calcsize("<Id")
        while offset < len(raw):
            composer_id, length = struct.unpack_from("<II", raw, offset)
            offset += 8
            out.contributions[int(composer_id)] = decode_sparse(
                raw[offset : offset + length]
            )
            offset += length
        return out


class GatherAccumulator:
    """Verbatim all-gather: every peer's packet, returned in RANK order.

    Some merges cannot be performed at the hub without re-implementing them,
    and re-implementing a merge is how silent divergence gets introduced. The
    backbone lane's coupled Sparse-RDA already has a battle-tested local
    implementation, so this mode moves the TRANSPORT only and leaves the
    algebra exactly where it is -- which is what makes "one transport" a
    low-risk change rather than a rewrite.

    Rank order is load-bearing: peer weights are indexed positionally
    downstream, so returning peers in arrival order would silently apply the
    wrong weight to each peer.

    Cost, stated plainly: download grows with participant count, unlike the
    aggregating modes. Fine at a handful of nodes; `SparseRDAAccumulator` is
    the O(1) path when that stops being true.
    """

    def __init__(self, numel: int) -> None:
        self.numel = int(numel)
        self.packets: dict = {}
        self.digests: dict = {}
        # Set by release_payloads: contributor identity outlives the data.
        self._released_contributors: set | None = None

    @property
    def contributors(self) -> set:
        if self._released_contributors is not None:
            return set(self._released_contributors)
        return set(self.packets)

    @property
    def weight(self) -> float:
        return float(len(self.contributors))

    def included_blob(self) -> bytes:
        items = [
            bytes(self.digests[cid])
            for cid in sorted(self.digests)
            if self.digests.get(cid)
        ]
        return b"".join(items)

    def add(
        self,
        values,
        *,
        composer_id: int,
        contrib_digest: bytes | None = None,
    ) -> None:
        # Preserve uint8 packets verbatim (opaque "u8" wire); everything else
        # is coerced to f32 as before. Widening opaque bytes to f32 here
        # would silently re-quadruple the committed blob.
        values = np.asarray(values)
        if values.dtype != np.uint8:
            values = np.asarray(values, dtype=np.float32)
        if values.size != self.numel:
            raise MergeError(
                f"gather packet has {values.size} elements, round expects "
                f"{self.numel}"
            )
        if composer_id in self.packets:
            existing = bytes(self.digests.get(composer_id) or b"")
            incoming = bytes(contrib_digest or b"")
            if incoming and existing and incoming != existing:
                raise ContributionIdentityChanged(composer_id)
            raise DuplicateContribution(composer_id)
        if contrib_digest:
            digest = bytes(contrib_digest)
            if len(digest) != 32:
                raise MergeError(
                    f"contrib digest must be 32 bytes, got {len(digest)}"
                )
            self.digests[int(composer_id)] = digest
        self.packets[int(composer_id)] = values

    def absorb(self, other: "GatherAccumulator") -> None:
        if int(other.numel) != int(self.numel):
            # A partial from a mismatched round geometry would concatenate
            # wrong-sized slots into the committed result and every client's
            # positional slicing would silently misalign.
            raise MergeError(
                f"partial has numel {other.numel}, round expects {self.numel}"
            )
        overlap = self.contributors & other.contributors
        if overlap:
            raise MergeError(
                f"partial double-counts composers {sorted(overlap)[:8]}"
            )
        self.packets.update(other.packets)
        self.digests.update(getattr(other, "digests", {}))

    def release_payloads(self) -> None:
        """Drop the gathered packets once the round is terminal.

        Load-bearing for RAM: each packet is a numpy VIEW pinning the full
        contribution payload it arrived in, so a committed outer-lane round
        held every peer's multi-MB packet alive on top of the committed
        wire. Identity and weight stay for post-commit acks."""
        self._released_contributors = set(self.packets)
        self.packets.clear()

    def to_wire(self, dtype: str | None = None) -> bytes:
        """Concatenate in composer order: [peers * numel] in the round dtype.

        Two copies (concatenate + tobytes), not three: the old
        `.astype(np.float32)` after the concatenate re-copied the ENTIRE
        stacked result even when it was already f32 -- for an outer-lane
        round that was hundreds of MB of pure waste on the hot commit path.
        copy=False keeps the no-op a no-op while still coercing if a non-f32
        packet ever sneaks in.

        `dtype` is the ROUND's declared wire dtype. "u8" emits raw bytes.
        Coercion between uint8 and f32-holding-bytes is exact in both
        directions (values are integral 0..255 by construction), so a
        mixed-version round -- one peer widening, one shipping raw -- still
        commits bit-identical logical bytes.
        """
        if not self.packets:
            raise MergeError("cannot gather an empty round")
        target = np.uint8 if dtype == "u8" else np.float32
        stacked = np.concatenate(
            [self.packets[c] for c in sorted(self.packets)]
        ).astype(target, copy=False)
        return stacked.tobytes()

    def to_partial_bytes(self) -> bytes:
        head = struct.pack("<II", self.numel, len(self.packets))
        # The partial frame is width-inferred on the receiving relay, so it
        # must be UNIFORM. A mixed-version round (one peer's packet decoded
        # as u8, another widened to f32) would otherwise serialize at mixed
        # widths and be undecodable -- the whole region's contribution
        # silently excluded. Upcasting u8 to f32 is exact (byte values),
        # so mixed sets ship at width 4 and pure sets keep their width.
        widths = {p.dtype.itemsize for p in self.packets.values()}
        upcast = len(widths) > 1

        def _packet(c):
            packet = self.packets[c]
            if upcast and packet.dtype == np.uint8:
                packet = packet.astype(np.float32)
            return packet.tobytes()

        body = b"".join(
            struct.pack("<I", c) + _packet(c) for c in sorted(self.packets)
        )
        return head + body

    @classmethod
    def from_partial_bytes(cls, raw: bytes) -> "GatherAccumulator":
        numel, count = struct.unpack_from("<II", raw, 0)
        out = cls(int(numel))
        offset = struct.calcsize("<II")
        # The partial header predates the "u8" wire and carries no dtype, so
        # the element width is inferred from the byte count: every packet is
        # `numel` elements of one itemsize plus a 4-byte composer id. Only
        # widths 1 (u8) and 4 (f32) exist for gather partials; anything else
        # is corruption and must refuse rather than misalign every slot.
        itemsize = 4
        if count and numel:
            body = len(raw) - offset - 4 * count
            if body == count * numel:
                itemsize = 1
            elif body != count * numel * 4:
                raise MergeError(
                    f"gather partial of {len(raw)} bytes does not frame "
                    f"{count} packets of {numel} elements at width 1 or 4"
                )
        packet_dtype = np.uint8 if itemsize == 1 else np.float32
        for _ in range(count):
            (composer_id,) = struct.unpack_from("<I", raw, offset)
            offset += 4
            # View, not copy: every packet view pins the same `raw` blob the
            # partial arrived in, so memory held is identical -- but the old
            # per-packet .copy() duplicated the entire partial once over.
            # Packets are read-only downstream (concatenate/tobytes).
            out.packets[int(composer_id)] = np.frombuffer(
                raw, dtype=packet_dtype, count=numel, offset=offset
            )
            offset += numel * itemsize
        return out
