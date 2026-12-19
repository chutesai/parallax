"""Duplicate and near-duplicate cross-identity detector (Item 2e).

Detects:
  1. Bit-exact vector duplicates across distinct identities (free-riders copying
     an honest learner's payload or Sybils submitting identical updates) within
     the same round or replayed from the last `duplicate_window_rounds` rounds.
  2. Perturbed near-duplicate colluder/Sybil clusters whose pairwise cosine
     similarity in an O(size) CountSketch meets `near_dup_cosine` (e.g. 0.995)
     and whose cluster size exceeds `near_dup_max_cluster_size`.

Complexity: O(nnz) digest + sketch per offer, plus one tiny `(K, 256) @ (256, K)`
Gram multiply (`< 0.5 ms` at `K = 256`). Zero model evaluations.
"""
from __future__ import annotations

import hashlib
from collections import deque
from typing import Any, Mapping, Sequence

import numpy as np

from mesh.control.update_guards import UpdateGuardsPolicy
from mesh.guards import GuardVerdict
from mesh.guards.direction import _sketch_sparse_offer, fixed_order_gram

_DEDUP_SKETCH_DIM = 256


def _sparse_content_digest(pos: np.ndarray, vals: np.ndarray) -> bytes:
    h = hashlib.blake2b(digest_size=16)
    p = np.ascontiguousarray(pos, dtype=np.int64)
    v = np.ascontiguousarray(vals, dtype=np.float32)
    h.update(p.tobytes())
    h.update(b"\x00")
    h.update(v.tobytes())
    return h.digest()


def _dense_content_digest(vec: np.ndarray) -> bytes:
    h = hashlib.blake2b(digest_size=16)
    v = np.ascontiguousarray(vec, dtype=np.float32)
    h.update(v.tobytes())
    return h.digest()


class DuplicateDetector:
    """Cross-identity exact-duplicate, cross-round replay, and near-duplicate cluster guard."""

    def __init__(self, policy: UpdateGuardsPolicy) -> None:
        self.policy = policy
        # scope -> deque[(round_id, dict[digest, identity])]
        self._history: dict[str, deque[tuple[int, dict[bytes, str]]]] = {}

    def _recent_digests(self, scope: str, round_id: int) -> dict[bytes, tuple[int, str]]:
        hist = self._history.get(scope)
        if not hist:
            return {}
        out: dict[bytes, tuple[int, str]] = {}
        min_r = int(round_id) - int(self.policy.duplicate_window_rounds)
        for r_id, dmap in hist:
            if r_id >= min_r and r_id < int(round_id):
                for dig, ident in dmap.items():
                    out[dig] = (r_id, ident)
        return out

    def _record_round(self, scope: str, round_id: int, digests: dict[bytes, str]) -> None:
        dq = self._history.get(scope)
        if dq is None:
            dq = deque(maxlen=max(1, int(self.policy.duplicate_window_rounds) + 1))
            self._history[scope] = dq
        dq.append((int(round_id), digests))

    def _screen_sketches(
        self,
        scope: str,
        round_id: int,
        offer_ids: list[str],
        identities: list[str],
        digests: list[bytes],
        sketches: np.ndarray,
        *,
        pure: bool = False,
        grant_times_ms: Mapping[str, int] | Sequence[int] | None = None,
    ) -> tuple[dict[str, GuardVerdict], dict[str, float], dict[bytes, str]]:
        k = len(offer_ids)
        if not self.policy.duplicate_guard_enabled or k == 0:
            return (
                {oid: GuardVerdict.allow() for oid in offer_ids},
                {"exact_dups": 0.0, "replays": 0.0, "colluder_clusters": 0.0},
                {},
            )

        # Resolve per-offer signed grant/arrival timestamp so lower node_id NEVER beats first-seen!
        if isinstance(grant_times_ms, Mapping):
            ts_list = [int(grant_times_ms.get(oid, i)) for i, oid in enumerate(offer_ids)]
        elif grant_times_ms is not None and len(grant_times_ms) == k:
            ts_list = [int(t) for t in grant_times_ms]
        else:
            ts_list = list(range(k))

        verdicts: dict[str, GuardVerdict] = {oid: GuardVerdict.allow() for oid in offer_ids}
        recent = self._recent_digests(scope, round_id)
        replays = 0
        exact_dups = 0
        colluder_clusters = 0

        # 1. Cross-round exact replay check + within-round first-seen-by-grant-time exact dup handling
        active_indices: list[int] = []
        by_digest: dict[bytes, list[int]] = {}
        for idx in range(k):
            oid, ident, dig = offer_ids[idx], identities[idx], digests[idx]
            if dig in recent:
                prev_r, prev_ident = recent[dig]
                replays += 1
                verdicts[oid] = GuardVerdict.reject(
                    f"guard_replay_dup:matches_r{prev_r}_id_{prev_ident}",
                    details={"matched_round": prev_r, "matched_identity": prev_ident},
                )
                continue
            by_digest.setdefault(dig, []).append(idx)

        exact_action = getattr(self.policy, "exact_dup_action", "flag_and_downweight")
        for dig, idxs in by_digest.items():
            # Sort group by (signed_grant_time_ms, arrival_index, offer_id) — NEVER by node_id!
            ordered = sorted(idxs, key=lambda i: (ts_list[i], i, offer_ids[i]))
            winner_idx = ordered[0]
            winner_ident = identities[winner_idx]
            distinct_later = [i for i in ordered[1:] if identities[i] != winner_ident]
            if not distinct_later:
                for i in ordered:
                    active_indices.append(i)
                continue

            exact_dups += len(distinct_later)
            if exact_action == "reject_later":
                active_indices.append(winner_idx)
                for i in ordered[1:]:
                    if identities[i] == winner_ident:
                        active_indices.append(i)
                    else:
                        verdicts[offer_ids[i]] = GuardVerdict.reject(
                            f"guard_exact_dup:matches_id_{winner_ident}",
                            details={
                                "matched_offer": offer_ids[winner_idx],
                                "matched_identity": winner_ident,
                                "exact_dup_flagged": True,
                            },
                        )
            else:
                # Default H1a anti-framing rule: first-seen by grant time wins (weight=1.0),
                # BOTH winner and copiers are flagged, NEITHER is auto-rejected or struck,
                # and later copiers are downweighted so copying earns negligible weight.
                verdicts[offer_ids[winner_idx]] = GuardVerdict.allow(
                    weight_scale=1.0,
                    details={
                        "exact_dup_flagged": True,
                        "dup_winner": True,
                        "dup_copies": len(distinct_later),
                    },
                )
                active_indices.append(winner_idx)
                for rank, i in enumerate(ordered[1:], start=1):
                    if identities[i] == winner_ident:
                        active_indices.append(i)
                    else:
                        verdicts[offer_ids[i]] = GuardVerdict.allow(
                            weight_scale=0.05,
                            details={
                                "exact_dup_flagged": True,
                                "dup_winner": False,
                                "dup_rank": rank,
                                "matched_offer": offer_ids[winner_idx],
                                "matched_identity": winner_ident,
                            },
                        )
                        active_indices.append(i)

        # 2. Near-duplicate cluster detection via normalized CountSketch Gram matrix
        m = len(active_indices)
        if m >= 2:
            sub = sketches[active_indices].astype(np.float64)
            norms = np.linalg.norm(sub, axis=1)
            nz = norms > 1e-12
            unit = np.zeros_like(sub)
            unit[nz] = sub[nz] / norms[nz, None]
            gram = fixed_order_gram(unit)   # fixed order: decides reject and weight
            thresh = float(self.policy.near_dup_cosine)

            # Union-Find over active_indices for pairs of distinct identities with cos >= thresh
            parent = list(range(m))

            def _find(x: int) -> int:
                while parent[x] != x:
                    parent[x] = parent[parent[x]]
                    x = parent[x]
                return x

            def _union(a: int, b: int) -> None:
                ra, rb = _find(a), _find(b)
                if ra != rb:
                    parent[rb] = ra

            for i in range(m):
                if not nz[i]:
                    continue
                row = gram[i]
                # Vectorized neighbor scan
                nbrs = np.nonzero(row[i + 1 :] >= thresh)[0] + (i + 1)
                for j in nbrs:
                    if nz[j] and identities[active_indices[i]] != identities[active_indices[j]]:
                        _union(i, int(j))

            clusters: dict[int, list[int]] = {}
            for i in range(m):
                clusters.setdefault(_find(i), []).append(i)

            max_c = int(self.policy.near_dup_max_cluster_size)
            action = self.policy.near_dup_action
            for members in clusters.values():
                if len(members) > max_c:
                    colluder_clusters += 1
                    c_size = len(members)
                    for local_i in members:
                        orig_idx = active_indices[local_i]
                        oid = offer_ids[orig_idx]
                        prev_w = float(verdicts[oid].weight_scale)
                        prev_det = dict(verdicts[oid].details)
                        if action == "reject_cluster":
                            verdicts[oid] = GuardVerdict.reject(
                                f"guard_near_dup_cluster:size_{c_size}>{max_c}",
                                details={**prev_det, "cluster_size": c_size},
                            )
                        elif action == "downweight_cluster":
                            verdicts[oid] = GuardVerdict.allow(
                                weight_scale=min(prev_w, 1.0 / float(c_size)),
                                details={**prev_det, "cluster_size": c_size, "downweighted": True},
                            )
                        else:
                            verdicts[oid] = GuardVerdict.allow(
                                weight_scale=prev_w,
                                details={**prev_det, "cluster_size": c_size, "near_dup_flagged": True},
                            )

        # Record accepted non-zero digests into rolling history (unless pure preview)
        accepted_digests = {
            digests[idx]: identities[idx]
            for idx in active_indices
            if verdicts[offer_ids[idx]].ok
        }
        if accepted_digests and not pure:
            self._record_round(scope, round_id, accepted_digests)

        return verdicts, {
            "exact_dups": float(exact_dups),
            "replays": float(replays),
            "colluder_clusters": float(colluder_clusters),
        }, accepted_digests

    def observe_round_digests(self, scope: str, round_id: int, accepted_digests: Mapping[bytes, str]) -> None:
        if accepted_digests:
            self._record_round(scope, int(round_id), dict(accepted_digests))

    def to_state_dict(self, *, fragment_id: int | None = None) -> dict[str, Any]:
        out: dict[str, list[dict[str, Any]]] = {}
        for scope, dq in sorted(self._history.items()):
            if fragment_id is not None and scope.startswith("trunk:"):
                parts = scope.split(":")
                if len(parts) >= 2 and parts[1].isdigit() and int(parts[1]) != int(fragment_id):
                    continue
            out[scope] = [
                {"round_id": int(r_id), "digests": {dig.hex(): str(ident) for dig, ident in sorted(dmap.items())}}
                for r_id, dmap in dq
            ]
        return {"history": out}

    def load_state_dict(self, data: Mapping[str, Any] | None, *, merge: bool = False) -> None:
        if not isinstance(data, Mapping):
            return
        hist = data.get("history")
        if not isinstance(hist, Mapping):
            return
        if not merge:
            self._history.clear()
        maxlen = max(1, int(self.policy.duplicate_window_rounds) + 1)
        for scope, items in hist.items():
            if not isinstance(items, list):
                continue
            dq = self._history.get(scope) if merge else None
            if dq is None:
                dq = deque(maxlen=maxlen)
                self._history[scope] = dq
            existing_rounds = {r for r, _ in dq}
            for entry in items:
                if not isinstance(entry, Mapping):
                    continue
                rid = int(entry.get("round_id", 0))
                if rid in existing_rounds:
                    continue
                dmap = {bytes.fromhex(str(k)): str(v) for k, v in (entry.get("digests") or {}).items()}
                dq.append((rid, dmap))
                existing_rounds.add(rid)

    def screen_sparse_round(
        self,
        scope: str,
        *,
        round_id: int,
        offers: Mapping[str, tuple[str, np.ndarray, np.ndarray]],
        numel: int,
        pure: bool = False,
        grant_times_ms: Mapping[str, int] | Sequence[int] | None = None,
    ) -> tuple[dict[str, GuardVerdict], dict[str, float]]:
        """Screen sparse offers `{offer_id: (identity, pos, vals)}`."""
        verdicts, stats, _ = self.screen_sparse_round_with_digests(
            scope, round_id=round_id, offers=offers, numel=numel, pure=pure, grant_times_ms=grant_times_ms,
        )
        return verdicts, stats

    def screen_sparse_round_with_digests(
        self,
        scope: str,
        *,
        round_id: int,
        offers: Mapping[str, tuple[str, np.ndarray, np.ndarray]],
        numel: int,
        pure: bool = False,
        grant_times_ms: Mapping[str, int] | Sequence[int] | None = None,
    ) -> tuple[dict[str, GuardVerdict], dict[str, float], dict[bytes, str]]:
        offer_ids = list(offers.keys())
        identities: list[str] = []
        digests: list[bytes] = []
        dim = min(int(numel), _DEDUP_SKETCH_DIM)
        sketches = np.empty((len(offer_ids), dim), dtype=np.float32)
        for i, oid in enumerate(offer_ids):
            ident, pos, vals = offers[oid]
            identities.append(str(ident))
            digests.append(_sparse_content_digest(pos, vals))
            sketches[i] = _sketch_sparse_offer(pos, vals, numel=int(numel), dim=dim)
        return self._screen_sketches(
            scope, round_id, offer_ids, identities, digests, sketches, pure=pure, grant_times_ms=grant_times_ms,
        )

    def screen_precomputed_round(
        self,
        scope: str,
        *,
        round_id: int,
        offer_ids: list[str],
        identities: list[str],
        digests: list[bytes],
        sketches: np.ndarray,
        pure: bool = False,
        grant_times_ms: Mapping[str, int] | Sequence[int] | None = None,
    ) -> tuple[dict[str, GuardVerdict], dict[str, float], dict[bytes, str]]:
        """Screen pre-extracted `(digest, sketch)` arrays in O(1) memory per offer."""
        return self._screen_sketches(
            scope, round_id, offer_ids, identities, digests, sketches, pure=pure, grant_times_ms=grant_times_ms,
        )

    def screen_dense_round(
        self,
        scope: str,
        *,
        round_id: int,
        offers: Mapping[str, tuple[str, np.ndarray]],
        pure: bool = False,
        grant_times_ms: Mapping[str, int] | Sequence[int] | None = None,
    ) -> tuple[dict[str, GuardVerdict], dict[str, float]]:
        """Screen dense offers `{offer_id: (identity, vec)}`."""
        offer_ids = list(offers.keys())
        if not offer_ids:
            return {}, {"exact_dups": 0.0, "replays": 0.0, "colluder_clusters": 0.0}
        first_v = np.asarray(offers[offer_ids[0]][1], dtype=np.float32).reshape(-1)
        d = first_v.size
        dim = min(d, _DEDUP_SKETCH_DIM)
        idx_arr = np.arange(d, dtype=np.int64) if d > dim else None
        identities: list[str] = []
        digests: list[bytes] = []
        sketches = np.empty((len(offer_ids), dim), dtype=np.float32)
        for i, oid in enumerate(offer_ids):
            ident, vec = offers[oid]
            v = np.asarray(vec, dtype=np.float32).reshape(-1)
            identities.append(str(ident))
            digests.append(_dense_content_digest(v))
            if idx_arr is None:
                sketches[i] = v
            else:
                sketches[i] = _sketch_sparse_offer(idx_arr, v, numel=d, dim=dim)
        verdicts, stats, _ = self._screen_sketches(
            scope, round_id, offer_ids, identities, digests, sketches, pure=pure, grant_times_ms=grant_times_ms,
        )
        return verdicts, stats
