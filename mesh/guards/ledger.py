"""Layer 2 per-round contributor ledger & post-hoc un-merge / rollback (COORDINATOR_DIRECTION.md).

Records, for each merged `(fragment_id, version, cls)`, the exact list of
accepted contributor offers `(identity, offer_id, weight, clip_scale, cid,
nbytes, base_digest, merged_digest)` so any malicious identity detected after
the fact (e.g. by Layer 3 loss probe or Layer 4 audit) can be cleanly un-merged
from a round or rolled back deterministically.
"""
from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np


@dataclass(frozen=True)
class LedgerEntry:
    identity: str
    offer_id: str
    weight: float
    clip_scale: float
    fresh_cid: str
    debt_cid: str
    nbytes: int


@dataclass
class RoundContributionLedger:
    fragment_id: int
    version: int
    cls: str
    base_digest: str
    merged_digest: str
    entries: list[LedgerEntry] = field(default_factory=list)

    def identities(self) -> set[str]:
        return {e.identity for e in self.entries}

    def total_weight(self, *, exclude: set[str] | None = None) -> float:
        ex = exclude or set()
        return float(sum(e.weight for e in self.entries if e.identity not in ex))

    def to_dict(self) -> dict[str, Any]:
        return {
            "fragment_id": int(self.fragment_id),
            "version": int(self.version),
            "cls": str(self.cls),
            "base_digest": str(self.base_digest),
            "merged_digest": str(self.merged_digest),
            "entries": [asdict(e) for e in self.entries],
        }


class ContributionLedgerStore:
    """Bounded per-round contributor ledger supporting post-hoc un-merge & disk persistence."""

    def __init__(self, *, max_retained_rounds: int = 128, path: Path | None = None) -> None:
        self.max_retained_rounds = max(1, int(max_retained_rounds))
        self.path = Path(path) if path is not None else None
        # (fragment_id, version, cls) -> RoundContributionLedger
        self._rounds: dict[tuple[int, int, str], RoundContributionLedger] = {}
        # identity -> list[(fragment_id, version, cls)]
        self._by_identity: dict[str, list[tuple[int, int, str]]] = {}

    def record_round(self, ledger: RoundContributionLedger) -> None:
        key = (int(ledger.fragment_id), int(ledger.version), str(ledger.cls))
        self._rounds[key] = ledger
        for e in ledger.entries:
            self._by_identity.setdefault(e.identity, []).append(key)
        # Evict oldest rounds beyond retention window for this (fragment_id, cls)
        same_stream = sorted(
            [k for k in self._rounds if k[0] == key[0] and k[2] == key[2]],
            key=lambda k: k[1],
        )
        while len(same_stream) > self.max_retained_rounds:
            old_k = same_stream.pop(0)
            old_l = self._rounds.pop(old_k, None)
            if old_l is not None:
                for e in old_l.entries:
                    lst = self._by_identity.get(e.identity)
                    if lst and old_k in lst:
                        lst.remove(old_k)
        if self.path is not None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(ledger.to_dict(), sort_keys=True) + "\n")

    def get_round(self, fragment_id: int, version: int, cls: str) -> RoundContributionLedger | None:
        return self._rounds.get((int(fragment_id), int(version), str(cls)))

    def rounds_touched_by(self, identity: str) -> list[tuple[int, int, str]]:
        return list(self._by_identity.get(str(identity), ()))

    def to_state_dict(self, *, fragment_id: int | None = None, max_rounds_per_stream: int = 32) -> dict[str, Any]:
        by_stream: dict[tuple[int, str], list[RoundContributionLedger]] = {}
        for (fid, _ver, cls), led in self._rounds.items():
            if fragment_id is not None and int(fid) != int(fragment_id):
                continue
            by_stream.setdefault((int(fid), str(cls)), []).append(led)
        out: list[dict[str, Any]] = []
        for skey in sorted(by_stream):
            leds = sorted(by_stream[skey], key=lambda x: int(x.version))[-max(1, int(max_rounds_per_stream)):]
            for led in leds:
                out.append(led.to_dict())
        return {"rounds": out}

    def load_state_dict(self, data: Mapping[str, Any] | None, *, merge: bool = False) -> None:
        if not isinstance(data, Mapping):
            return
        rounds = data.get("rounds")
        if not isinstance(rounds, list):
            return
        if not merge:
            self._rounds.clear()
            self._by_identity.clear()
        for item in rounds:
            if not isinstance(item, Mapping):
                continue
            entries = [
                LedgerEntry(
                    identity=str(e["identity"]),
                    offer_id=str(e["offer_id"]),
                    weight=float(e["weight"]),
                    clip_scale=float(e["clip_scale"]),
                    fresh_cid=str(e["fresh_cid"]),
                    debt_cid=str(e["debt_cid"]),
                    nbytes=int(e["nbytes"]),
                )
                for e in (item.get("entries") or ())
                if isinstance(e, Mapping)
            ]
            led = RoundContributionLedger(
                fragment_id=int(item["fragment_id"]),
                version=int(item["version"]),
                cls=str(item["cls"]),
                base_digest=str(item.get("base_digest", "")),
                merged_digest=str(item.get("merged_digest", "")),
                entries=entries,
            )
            key = (led.fragment_id, led.version, led.cls)
            if merge and key in self._rounds:
                continue
            # Avoid rewriting append-only file when reloading state
            saved_path = self.path
            self.path = None
            try:
                self.record_round(led)
            finally:
                self.path = saved_path


def unmerge_linear_sparse_round(
    *,
    merged_mean: np.ndarray,
    ledger: RoundContributionLedger,
    exclude_identities: set[str],
    fetch_sparse: Callable[[LedgerEntry], tuple[np.ndarray, np.ndarray]],
) -> tuple[np.ndarray, dict[str, Any]]:
    """Exact post-hoc un-merge of `exclude_identities` ONLY for a linear weighted mean.

    LIMITATION (explicit):
      This algebraic subtraction is exact ONLY for the linear weighted mean (the
      `avg` lane's `Qbar` in `weighted_mean` or `norm_clipped_mean` mode). It is
      NOT valid for:
        - the nonlinear `rda` lane (unit-direction mean scaled by radial target),
        - `trimmed_mean` or `coord_median` robust estimators,
        - outer-step momentum / `mass` / bf16 publication rounding, or
        - subsequent rounds already computed on top of the affected base version.
      For exact rollback across RDA, momentum, trimmed/median aggregation, and
      multi-round histories, use `plan_replay_rollback()` to republish from the
      last clean version before the contributor and replay honest offers from
      the ledger through canonical `merge_class -> outer_step -> publish`.
    """
    w_all = ledger.total_weight()
    bad_entries = [e for e in ledger.entries if e.identity in exclude_identities]
    if not bad_entries:
        return merged_mean.copy(), {"removed_entries": 0, "remaining_weight": w_all}
    w_bad = float(sum(e.weight for e in bad_entries))
    w_rem = w_all - w_bad
    if w_rem <= 1e-12:
        return np.zeros_like(merged_mean, dtype=np.float32), {
            "removed_entries": len(bad_entries),
            "remaining_weight": 0.0,
            "full_rollback": True,
        }

    acc = merged_mean.astype(np.float64) * w_all
    for e in bad_entries:
        pos, vals = fetch_sparse(e)
        if pos.size:
            np.add.at(acc, pos.astype(np.int64), -(vals.astype(np.float64) * (e.weight * e.clip_scale)))
    clean = (acc / w_rem).astype(np.float32)
    return clean, {
        "removed_entries": len(bad_entries),
        "remaining_weight": w_rem,
        "full_rollback": False,
    }


def launch_shape_ledger_storage_cost(
    *,
    n_fragments: int = 24,
    params_per_fragment: int = 56_000_000,
    density: float = 0.0625,
    cohort_size: int = 256,
    retain_rounds: int = 64,
    bytes_per_entry_metadata: int = 160,
) -> dict[str, float]:
    """Compute exact metadata + CSRC blob retention storage cost for un-merge at launch shape."""
    # Metadata ledger only (JSON/CBOR per entry)
    entries_per_round_all_frags = n_fragments * cohort_size
    meta_bytes_per_round = entries_per_round_all_frags * bytes_per_entry_metadata
    meta_retained_mb = (meta_bytes_per_round * retain_rounds) / (1024.0 ** 2)

    # CSRC hq4 sparse offer payload size per offer (~2.5 bytes per nonzero: 2B u16 index + 0.5B int4 value)
    nnz_per_offer = params_per_fragment * density
    csrc_bytes_per_offer = nnz_per_offer * 2.5
    blob_gb_per_round_per_frag = (csrc_bytes_per_offer * cohort_size) / (1024.0 ** 3)
    blob_gb_per_round_all_frags = blob_gb_per_round_per_frag * n_fragments
    blob_tb_retained = (blob_gb_per_round_all_frags * retain_rounds) / 1024.0

    return {
        "metadata_mb_per_round_all_24_frags": round(meta_bytes_per_round / (1024.0 ** 2), 3),
        "metadata_mb_retained_64_rounds": round(meta_retained_mb, 2),
        "csrc_mb_per_offer_56m_d00625": round(csrc_bytes_per_offer / (1024.0 ** 2), 2),
        "blob_gb_per_round_per_frag": round(blob_gb_per_round_per_frag, 2),
        "blob_gb_per_round_all_24_frags": round(blob_gb_per_round_all_frags, 1),
        "blob_tb_retained_64_rounds": round(blob_tb_retained, 2),
    }


@dataclass(frozen=True)
class ReplayRollbackPlan:
    """Exact rollback plan: republish from the last clean version before the contributor,
    replaying honest offers from the ledger through canonical merge_class -> outer_step -> publish."""

    fragment_id: int
    cls: str
    exclude_identities: tuple[str, ...]
    rollback_to_version: int
    rollback_base_digest: str
    rounds_to_replay: tuple[int, ...]
    honest_offers_by_version: dict[int, tuple[str, ...]]
    excluded_offers_by_version: dict[int, tuple[str, ...]]
    total_honest_offers_to_replay: int
    total_honest_bytes_to_fetch: int


def plan_replay_rollback(
    store: ContributionLedgerStore,
    *,
    fragment_id: int,
    cls: str,
    exclude_identities: set[str],
    current_version: int,
) -> ReplayRollbackPlan:
    """Compute the exact rollback point and honest-offer replay list from the ledger.

    Finds the earliest retained version `v_bad <= current_version` where any
    identity in `exclude_identities` contributed to `(fragment_id, cls)`, sets
    `rollback_to_version = v_bad - 1` (the last clean version before the
    contributor), and enumerates every honest offer from `v_bad .. current_version`
    to replay through the canonical syncer pipeline.
    """
    ex = {str(x) for x in exclude_identities}
    fid = int(fragment_id)
    cls_s = str(cls)
    cur_v = int(current_version)

    # Scan retained versions in ascending order
    versions_present: list[int] = []
    for (f, v, c) in store._rounds:
        if f == fid and c == cls_s and v <= cur_v:
            versions_present.append(v)
    versions_present.sort()

    first_bad_v: int | None = None
    for v in versions_present:
        led = store.get_round(fid, v, cls_s)
        if led is not None and (led.identities() & ex):
            first_bad_v = v
            break

    if first_bad_v is None:
        cur_led = store.get_round(fid, cur_v, cls_s)
        return ReplayRollbackPlan(
            fragment_id=fid,
            cls=cls_s,
            exclude_identities=tuple(sorted(ex)),
            rollback_to_version=cur_v,
            rollback_base_digest=(cur_led.merged_digest if cur_led is not None else ""),
            rounds_to_replay=(),
            honest_offers_by_version={},
            excluded_offers_by_version={},
            total_honest_offers_to_replay=0,
            total_honest_bytes_to_fetch=0,
        )

    rollback_v = max(0, first_bad_v - 1)
    first_bad_led = store.get_round(fid, first_bad_v, cls_s)
    prev_led = store.get_round(fid, rollback_v, cls_s)
    base_dig = (
        prev_led.merged_digest
        if (prev_led is not None and prev_led.merged_digest)
        else (first_bad_led.base_digest if first_bad_led is not None else "")
    )

    rounds_to_replay: list[int] = []
    honest_by_v: dict[int, tuple[str, ...]] = {}
    excluded_by_v: dict[int, tuple[str, ...]] = {}
    total_offers = 0
    total_bytes = 0
    for v in versions_present:
        if v < first_bad_v:
            continue
        led = store.get_round(fid, v, cls_s)
        if led is None:
            continue
        rounds_to_replay.append(v)
        hon = [e for e in led.entries if e.identity not in ex]
        bad = [e for e in led.entries if e.identity in ex]
        honest_by_v[v] = tuple(e.offer_id for e in hon)
        excluded_by_v[v] = tuple(e.offer_id for e in bad)
        total_offers += len(hon)
        total_bytes += sum(int(e.nbytes) for e in hon)

    return ReplayRollbackPlan(
        fragment_id=fid,
        cls=cls_s,
        exclude_identities=tuple(sorted(ex)),
        rollback_to_version=rollback_v,
        rollback_base_digest=base_dig,
        rounds_to_replay=tuple(rounds_to_replay),
        honest_offers_by_version=honest_by_v,
        excluded_offers_by_version=excluded_by_v,
        total_honest_offers_to_replay=total_offers,
        total_honest_bytes_to_fetch=total_bytes,
    )


def rollback_replay_cost(
    *,
    rounds_to_replay: int,
    cohort_size: int = 256,
    merge_wall_s_per_round: float = 12.0,
    blob_gb_per_round_per_frag: float = 2.09,
) -> dict[str, Any]:
    """Cost summary for exact rollback via republish + ledger replay vs linear-only un-merge."""
    r = max(0, int(rounds_to_replay))
    return {
        "method": "republish_from_last_clean_version_and_replay_honest_offers_from_ledger",
        "rounds_to_replay": r,
        "cohort_size": int(cohort_size),
        "exact_for_nonlinear_rda_and_momentum": True,
        "linear_unmerge_exact_only_for_linear_mean": True,
        "estimated_replay_wall_s_per_fragment": round(r * float(merge_wall_s_per_round), 2),
        "required_retained_blob_gb_per_fragment": round(r * float(blob_gb_per_round_per_frag), 2),
        "requires_checkpoint_at_rollback_version": True,
    }
