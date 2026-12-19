"""Deterministic capacity-class-aware expert block assignment planner (s56_own).

Assigns logical expert blocks ``0..B-1`` across heterogeneous fleets of size
``N = 1..1,000`` (e.g. ``spark-gb10-128`` and ``m5max-128``):
  - Exactly ONE authoritative writer per active block per epoch.
  - Up to ``K`` (default 2) deterministic non-writing hot-standby replicas per block.
  - Strictly ``O(B)`` control-plane footprint: ``composer_map`` carries only active
    writers and standbys, never ``O(N)`` pure learners.
  - Minimal churn on join/leave: unaffected blocks retain their incumbent writer
    and fencing term.
"""
from __future__ import annotations

import hashlib
import math
import threading
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

_ADMIT_VERIFY_CACHE_LOCK = threading.Lock()
_ADMIT_VERIFY_CACHE: dict[tuple[str, str, bytes], dict[str, Any]] = {}
_REVOKE_VERIFY_CACHE: dict[tuple[str, str, bytes], dict[str, Any]] = {}
_MAX_ADMIT_CACHE = 8192

from mesh.control import open_admission as OA
from mesh.control import schema as S
from mesh.control.ownership_epoch import (
    GENESIS_PREV_EPOCH_DIGEST,
    MAX_STANDBYS_PER_BLOCK,
    ZERO_STATE_DIGEST,
    VerifiedOwnershipEpoch,
)
from mesh.wire import cbor
from mesh.wire.status import DynError, DynStatus as D

RELAY_OBS_PREFIX = "relay-obs/"
DOMAIN_TIEBREAK = b"parallax/owner-tiebreak/v1\x00"


@dataclass(frozen=True)
class PromotionPolicy:
    """Relay-observed evidence promotion policy with churn damping.

    Eligibility and block capacity are derived strictly from relay-observed
    telemetry (session age, completed grants, measured transfer rate, flap
    count) — never from self-declared capacity_class strings.
    """

    min_session_age_ms: int = 30_000
    min_completed_grants: int = 1
    min_bytes_per_s: float = 1_000_000.0
    default_max_blocks_per_identity: int = 1
    multi_block_bytes_per_s_step: float = 100_000_000.0
    min_multi_block_grants: int = 4
    max_flaps: int = 2
    min_incumbent_tenure_epochs: int = 2
    hysteresis_score_ratio: float = 1.25


DEFAULT_PROMOTION_POLICY = PromotionPolicy()


def publish_relay_observation(
    store: Any,
    run_object: Mapping[str, Any],
    *,
    participant_id: str,
    incarnation: int,
    session_opened_ms: int,
    completed_grants: int,
    measured_bytes_per_s: float,
    flap_count: int = 0,
    observed_unix_ms: int = 0,
    relay_id: str = "",
) -> int:
    """Persist relay-observed performance evidence for ``participant_id`` in etcd."""
    mpart = S.Partition(str(run_object["run_id"]), "members")
    doc = {
        "v": 1,
        "participant_id": str(participant_id),
        "incarnation": int(incarnation),
        "session_opened_ms": int(session_opened_ms),
        "completed_grants": max(0, int(completed_grants)),
        "measured_bytes_per_s": max(0, int(measured_bytes_per_s)),
        "flap_count": max(0, int(flap_count)),
        "observed_unix_ms": int(observed_unix_ms),
        "relay_id": str(relay_id),
    }
    key = mpart.key(f"{RELAY_OBS_PREFIX}{participant_id}")
    raw = cbor.encode(doc)
    if hasattr(store, "put"):
        return int(store.put(key, raw))
    from mesh.control.client import Put

    res = store.txn([], [Put(key, raw)])
    return int(res.revision)


def record_relay_observation(
    store: Any,
    run_object: Mapping[str, Any],
    *,
    participant_id: str,
    incarnation: int,
    completed_grants_delta: int = 0,
    measured_bytes_per_s: float = 0.0,
    session_opened_ms: int = 0,
    flap_count_delta: int = 0,
    observed_unix_ms: int = 0,
    relay_id: str = "",
) -> int:
    """Read-merge-write relay-observed promotion telemetry for ``participant_id``.

    Monotonically accumulates ``completed_grants``, keeps earliest ``session_opened_ms``,
    smooths positive ``measured_bytes_per_s`` with an EWMA (preserving prior rate when a
    grant-only update passes 0.0), and increments ``flap_count`` on incarnation bumps or
    explicit deltas.
    """
    import time as _time

    now_ms = int(observed_unix_ms) if int(observed_unix_ms) > 0 else int(_time.time() * 1000)
    mpart = S.Partition(str(run_object["run_id"]), "members")
    key = mpart.key(f"{RELAY_OBS_PREFIX}{participant_id}")
    prev: dict[str, Any] = {}
    try:
        row, _ = store.get(key)
        if row is not None:
            dec = cbor.decode(row.value, max_size=4096)
            if isinstance(dec, dict):
                prev = dec
    except Exception:
        prev = {}

    prev_inc = int(prev.get("incarnation") or 0)
    cur_inc = max(prev_inc, int(incarnation))
    auto_flap = 1 if (int(flap_count_delta) == 0 and prev_inc > 0 and int(incarnation) > prev_inc) else 0
    prev_opened = int(prev.get("session_opened_ms") or 0)
    cand_opened = int(session_opened_ms) if int(session_opened_ms) > 0 else now_ms
    eff_opened = min(prev_opened, cand_opened) if prev_opened > 0 else cand_opened
    prev_grants = int(prev.get("completed_grants") or 0)
    eff_grants = prev_grants + max(0, int(completed_grants_delta))
    prev_bps = float(prev.get("measured_bytes_per_s") or 0.0)
    sample_bps = max(0.0, float(measured_bytes_per_s))
    if sample_bps > 0.0:
        eff_bps = sample_bps if prev_bps <= 0.0 else (0.5 * prev_bps + 0.5 * sample_bps)
    else:
        eff_bps = prev_bps
    eff_flaps = int(prev.get("flap_count") or 0) + max(0, int(flap_count_delta)) + auto_flap
    return publish_relay_observation(
        store,
        run_object,
        participant_id=str(participant_id),
        incarnation=cur_inc,
        session_opened_ms=eff_opened,
        completed_grants=eff_grants,
        measured_bytes_per_s=eff_bps,
        flap_count=eff_flaps,
        observed_unix_ms=now_ms,
        relay_id=str(relay_id or prev.get("relay_id") or ""),
    )


@dataclass(frozen=True)
class ClassProfile:
    """Legacy capacity-class record (retained only for schema compatibility)."""

    weight: float
    max_blocks: int
    priority: int


CLASS_PROFILES: dict[str, ClassProfile] = {
    "spark-gb10-128": ClassProfile(weight=1.0, max_blocks=1, priority=0),
    "m5max-128": ClassProfile(weight=1.0, max_blocks=1, priority=0),
}
DEFAULT_CLASS_PROFILE = ClassProfile(weight=1.0, max_blocks=1, priority=0)


@dataclass(frozen=True)
class CandidateNode:
    """One live participant with relay-observed evidence for owner promotion."""

    participant_id: str
    incarnation: int
    composer_id: int
    capacity_class: str
    operator_id: str = ""
    owner_eligible: bool = True
    max_blocks_override: int | None = None
    session_age_ms: int = 0
    completed_grants: int = 0
    measured_bytes_per_s: float = 0.0
    flap_count: int = 0
    held_since_epoch: int = -1
    observed_at_ms: int = 0

    def profile(self, profiles: Mapping[str, ClassProfile] | None = None) -> ClassProfile:
        table = profiles if profiles is not None else CLASS_PROFILES
        base = table.get(self.capacity_class, DEFAULT_CLASS_PROFILE)
        if self.max_blocks_override is not None:
            return ClassProfile(
                weight=base.weight,
                max_blocks=max(0, int(self.max_blocks_override)),
                priority=base.priority,
            )
        return base


def observed_score(node: CandidateNode) -> float:
    """Relay-observed performance score (never uses self-declared capacity_class)."""
    return max(0.0, float(node.measured_bytes_per_s))


def is_promotion_eligible(
    node: CandidateNode,
    policy: PromotionPolicy | None = None,
) -> bool:
    """Return True iff relay-observed evidence qualifies ``node`` for block ownership."""
    pol = policy if policy is not None else DEFAULT_PROMOTION_POLICY
    if not bool(node.owner_eligible):
        return False
    if int(node.flap_count) >= int(pol.max_flaps):
        return False
    if int(node.session_age_ms) < int(pol.min_session_age_ms):
        return False
    if int(node.completed_grants) < int(pol.min_completed_grants):
        return False
    if float(node.measured_bytes_per_s) < float(pol.min_bytes_per_s):
        return False
    return True


def effective_max_blocks(
    run_object: Mapping[str, Any] | None,
    node: CandidateNode,
    profiles: Mapping[str, ClassProfile] | None = None,
    *,
    policy: PromotionPolicy | None = None,
) -> int:
    """Return per-identity block cap: 1 by default, scaling ONLY from relay-observed
    capacity evidence, and always bounded by sealed ``ownership_epochs.max_blocks_per_node``."""
    pol = policy if policy is not None else DEFAULT_PROMOTION_POLICY
    if not is_promotion_eligible(node, pol):
        return 0
    cap = max(1, int(pol.default_max_blocks_per_identity))
    step = float(pol.multi_block_bytes_per_s_step)
    if (
        step > 0.0
        and float(node.measured_bytes_per_s) >= step
        and int(node.completed_grants) >= int(pol.min_multi_block_grants)
        and int(node.session_age_ms) >= int(pol.min_session_age_ms)
    ):
        cap = max(cap, int(float(node.measured_bytes_per_s) // step))
    if node.max_blocks_override is not None:
        cap = min(cap, max(0, int(node.max_blocks_override)))
    if isinstance(run_object, Mapping):
        oe = run_object.get("ownership_epochs")
        if isinstance(oe, Mapping) and isinstance(oe.get("max_blocks_per_node"), int):
            cap = min(cap, max(0, int(oe["max_blocks_per_node"])))
    return max(0, cap)


def _tiebreak_digest(
    run_object: Mapping[str, Any] | None,
    previous: VerifiedOwnershipEpoch | None,
    participant_id: str,
) -> bytes:
    """Non-choosable deterministic tie-breaker bound to run_genesis_id and prev_epoch_digest."""
    gid = str((run_object or {}).get("run_genesis_id") or "")
    prev_dig = GENESIS_PREV_EPOCH_DIGEST if previous is None else bytes(previous.body_digest)
    next_ep = 0 if previous is None else int(previous.epoch) + 1
    return hashlib.sha256(
        DOMAIN_TIEBREAK
        + gid.encode("ascii")
        + prev_dig
        + int(next_ep).to_bytes(8, "big")
        + str(participant_id).encode("ascii")
    ).digest()


def _node_sort_key(
    node: CandidateNode,
    profiles: Mapping[str, ClassProfile] | None = None,
    *,
    run_object: Mapping[str, Any] | None = None,
    previous: VerifiedOwnershipEpoch | None = None,
) -> tuple:
    return (
        -observed_score(node),
        -int(node.completed_grants),
        _tiebreak_digest(run_object, previous, node.participant_id),
        int(node.incarnation),
        int(node.composer_id),
    )


def _compute_target_quotas(
    n_blocks: int,
    eligible: Sequence[CandidateNode],
    profiles: Mapping[str, ClassProfile] | None = None,
    *,
    caps_override: Mapping[str, int] | None = None,
    run_object: Mapping[str, Any] | None = None,
    previous: VerifiedOwnershipEpoch | None = None,
) -> dict[str, int]:
    """Deterministic evidence-weighted integer block quotas summing to ``min(n_blocks, total_cap)``."""
    if not eligible or n_blocks <= 0:
        return {}
    ordered = sorted(
        eligible,
        key=lambda n: _node_sort_key(n, profiles, run_object=run_object, previous=previous),
    )
    caps = {
        n.participant_id: (
            int(caps_override[n.participant_id])
            if caps_override is not None and n.participant_id in caps_override
            else 1
        )
        for n in ordered
    }
    weights = {n.participant_id: max(1.0, observed_score(n) / 1_000_000.0) for n in ordered}
    total_cap = sum(caps.values())
    target_total = min(n_blocks, total_cap)
    if target_total <= 0:
        return {n.participant_id: 0 for n in ordered}

    # If there are >= target_total eligible nodes with cap >= 1, pick top target_total by priority/weight/pid.
    positive_cap = [n for n in ordered if caps[n.participant_id] >= 1]
    if len(positive_cap) >= target_total:
        quotas = {n.participant_id: 0 for n in ordered}
        for n in positive_cap[:target_total]:
            quotas[n.participant_id] = 1
        return quotas

    # Otherwise distribute target_total blocks proportionally to weight, respecting caps iteratively.
    quotas = {n.participant_id: 0 for n in ordered}
    remaining = target_total
    active = [n for n in positive_cap]
    while remaining > 0 and active:
        w_sum = sum(weights[n.participant_id] for n in active)
        raw = {n.participant_id: remaining * (weights[n.participant_id] / w_sum) for n in active}
        capped_any = False
        for n in list(active):
            pid = n.participant_id
            avail = caps[pid] - quotas[pid]
            if raw[pid] >= avail:
                quotas[pid] += avail
                remaining -= avail
                active.remove(n)
                capped_any = True
        if capped_any:
            continue
        floors = {n.participant_id: min(caps[n.participant_id] - quotas[n.participant_id], int(math.floor(raw[n.participant_id]))) for n in active}
        for n in active:
            quotas[n.participant_id] += floors[n.participant_id]
            remaining -= floors[n.participant_id]
        if remaining > 0:
            rem_order = sorted(
                [n for n in active if quotas[n.participant_id] < caps[n.participant_id]],
                key=lambda n: (
                    -(raw[n.participant_id] - floors[n.participant_id]),
                    _node_sort_key(n, profiles, run_object=run_object, previous=previous),
                ),
            )
            for n in rem_order[:remaining]:
                quotas[n.participant_id] += 1
                remaining -= 1
        break
    return quotas


def _select_standbys(
    block: int,
    writer: CandidateNode | None,
    eligible: Sequence[CandidateNode],
    standby_load: dict[str, int],
    *,
    standby_count: int,
    profiles: Mapping[str, ClassProfile] | None = None,
    run_object: Mapping[str, Any] | None = None,
    previous: VerifiedOwnershipEpoch | None = None,
) -> list[dict[str, Any]]:
    if standby_count <= 0 or not eligible:
        return []
    writer_pid = writer.participant_id if writer is not None else ""
    writer_op = writer.operator_id if writer is not None else ""
    writer_cls = writer.capacity_class if writer is not None else ""
    pool = [n for n in eligible if n.participant_id != writer_pid]
    if not pool:
        return []

    chosen: list[CandidateNode] = []
    chosen_ops: set[str] = {writer_op} if writer_op else set()
    for _ in range(min(standby_count, len(pool))):
        ranked = sorted(
            [n for n in pool if n not in chosen],
            key=lambda n: (
                1 if (n.operator_id and n.operator_id in chosen_ops) else 0,
                1 if (writer_cls and n.capacity_class == writer_cls) else 0,
                standby_load.get(n.participant_id, 0),
                _node_sort_key(n, profiles, run_object=run_object, previous=previous),
                (block + int(n.composer_id)) % max(1, len(pool)),
            ),
        )
        pick = ranked[0]
        chosen.append(pick)
        standby_load[pick.participant_id] = standby_load.get(pick.participant_id, 0) + 1
        if pick.operator_id:
            chosen_ops.add(pick.operator_id)
    return [
        {
            "participant_id": n.participant_id,
            "incarnation": int(n.incarnation),
            "composer_id": int(n.composer_id),
        }
        for n in chosen
    ]


def plan_ownership_epoch(
    run_object: Mapping[str, Any],
    candidates: Iterable[CandidateNode],
    *,
    previous: VerifiedOwnershipEpoch | None = None,
    effective_head_seq: int = 0,
    created_unix_ms: int | None = None,
    dead_pids: Iterable[str] = (),
    promote_pids: Iterable[str] = (),
    rebalance: bool = False,
    planned_blocks: Iterable[int] = (),
    handoff_digests: Mapping[int, bytes] | None = None,
    standby_count: int = 2,
    class_profiles: Mapping[str, ClassProfile] | None = None,
    promotion_policy: PromotionPolicy | None = None,
) -> dict[str, Any]:
    """Deterministically plan the next ``OwnershipEpochBody`` for ``run_object``."""
    pol = promotion_policy if promotion_policy is not None else DEFAULT_PROMOTION_POLICY
    geom = run_object.get("geometry")
    if not isinstance(geom, Mapping) or type(geom.get("B")) is not int or geom["B"] < 1:
        raise DynError(D.REFUSED_BINDING, "RunObject geometry.B invalid")
    n_blocks = int(geom["B"])
    rank_count = int(run_object.get("rank_count", 1))
    if rank_count != 1:
        raise DynError(D.REFUSED_POLICY, "ownership planner currently supports rank_count == 1")
    standby_k = max(0, min(int(standby_count), MAX_STANDBYS_PER_BLOCK))
    dead_set = {str(p) for p in dead_pids}
    promote_list = list(dict.fromkeys(str(p) for p in promote_pids if str(p) not in dead_set))
    planned_set = {int(b) for b in planned_blocks}
    digests = {int(k): bytes(v) for k, v in (handoff_digests or {}).items()}

    # Deduplicate live candidates deterministically by participant_id (highest incarnation wins).
    by_pid: dict[str, CandidateNode] = {}
    for node in candidates:
        if node.participant_id in dead_set:
            continue
        prev_n = by_pid.get(node.participant_id)
        if prev_n is None or int(node.incarnation) > int(prev_n.incarnation):
            by_pid[node.participant_id] = node

    eligible = sorted(
        [n for n in by_pid.values() if effective_max_blocks(run_object, n, class_profiles, policy=pol) > 0],
        key=lambda n: _node_sort_key(n, class_profiles, run_object=run_object, previous=previous),
    )
    eligible_by_pid = {n.participant_id: n for n in eligible}
    caps = {n.participant_id: effective_max_blocks(run_object, n, class_profiles, policy=pol) for n in eligible}
    quotas = _compute_target_quotas(
        n_blocks,
        eligible,
        class_profiles,
        caps_override=caps,
        run_object=run_object,
        previous=previous,
    )

    # Current assignment map: block -> CandidateNode | None
    assigned: dict[int, CandidateNode | None] = {b: None for b in range(n_blocks)}
    prev_writer_by_block: dict[int, tuple[str, int, int, str]] = {}
    prev_term_by_block: dict[int, int] = {b: 1 for b in range(n_blocks)}
    prev_standbys_by_block: dict[int, list[str]] = {b: [] for b in range(n_blocks)}
    load: dict[str, int] = {n.participant_id: 0 for n in eligible}

    if previous is not None:
        for brow in previous.blocks:
            b = int(brow["block"])
            prev_term_by_block[b] = int(brow["term"])
            prev_writer_by_block[b] = (
                str(brow["state"]),
                str(brow["writer_pid"]),
                int(brow["writer_inc"]),
                int(brow["writer_composer_id"]),
            )
            prev_standbys_by_block[b] = [str(sb["participant_id"]) for sb in brow["standbys"]]
            if brow["state"] == "ACTIVE":
                wpid = str(brow["writer_pid"])
                cand = eligible_by_pid.get(wpid)
                if cand is not None and load[wpid] < caps[wpid]:
                    assigned[b] = cand
                    load[wpid] += 1

    # Step 1: Fill any unassigned blocks (unowned FROZEN blocks, or failover of dead owners).
    for b in range(n_blocks):
        if assigned[b] is not None:
            continue
        chosen: CandidateNode | None = None
        # Prefer ranked live standbys that are still under target quota first;
        # then any under-quota live node (so newly joined open-admission standbys
        # with load=0 absorb orphaned blocks before overloading existing owners);
        # then over-quota ranked standbys; then any node under hard cap.
        for sb_pid in prev_standbys_by_block[b]:
            cand = eligible_by_pid.get(sb_pid)
            if cand is not None and load[sb_pid] < quotas.get(sb_pid, 0):
                chosen = cand
                break
        if chosen is None:
            under_quota = [n for n in eligible if load[n.participant_id] < quotas.get(n.participant_id, 0)]
            if under_quota:
                chosen = min(
                    under_quota,
                    key=lambda n: (
                        load[n.participant_id] / max(1.0, observed_score(n) / 1_000_000.0),
                        load[n.participant_id],
                        _node_sort_key(n, class_profiles, run_object=run_object, previous=previous),
                    ),
                )
        if chosen is None:
            for sb_pid in prev_standbys_by_block[b]:
                cand = eligible_by_pid.get(sb_pid)
                if cand is not None and load[sb_pid] < caps[sb_pid]:
                    chosen = cand
                    break
        if chosen is None:
            pool = [n for n in eligible if load[n.participant_id] < caps[n.participant_id]]
            if pool:
                chosen = min(
                    pool,
                    key=lambda n: (
                        load[n.participant_id] / max(1.0, observed_score(n) / 1_000_000.0),
                        load[n.participant_id],
                        _node_sort_key(n, class_profiles, run_object=run_object, previous=previous),
                    ),
                )
        if chosen is not None:
            assigned[b] = chosen
            load[chosen.participant_id] += 1

    # Step 2: Explicit joiner promotion (promote_pids) with minimal churn.
    for target_pid in promote_list:
        target = eligible_by_pid.get(target_pid)
        if target is None:
            continue
        desired = max(1, quotas.get(target_pid, 1))
        desired = min(desired, caps[target_pid])
        while load[target_pid] < desired:
            # Find a donor currently holding blocks (preferring over-quota, then highest load/weight, not another promoted pid).
            donors = [
                n for n in eligible
                if n.participant_id != target_pid and load[n.participant_id] > 0
                and (n.participant_id not in promote_list or load[n.participant_id] > quotas.get(n.participant_id, 1))
            ]
            if not donors:
                break
            donor = max(
                donors,
                key=lambda n: (
                    1 if load[n.participant_id] > quotas.get(n.participant_id, 0) else 0,
                    load[n.participant_id] / max(1.0, observed_score(n) / 1_000_000.0),
                    load[n.participant_id],
                    _tiebreak_digest(run_object, previous, n.participant_id),
                ),
            )
            # Pick highest-numbered block from donor for deterministic tie-breaking.
            donor_blocks = sorted([b for b, w in assigned.items() if w is not None and w.participant_id == donor.participant_id], reverse=True)
            if not donor_blocks:
                break
            move_b = donor_blocks[0]
            assigned[move_b] = target
            load[donor.participant_id] -= 1
            load[target_pid] += 1

    # Step 3: Optional minimal-churn rebalance with minimum tenure & hysteresis damping.
    if rebalance and previous is not None:
        next_ep_idx = int(previous.epoch) + 1
        for target in eligible:
            tpid = target.participant_id
            t_score = observed_score(target)
            while load[tpid] < quotas.get(tpid, 0):
                over = []
                for n in eligible:
                    if load[n.participant_id] <= quotas.get(n.participant_id, 0):
                        continue
                    over_hard_cap = load[n.participant_id] > caps[n.participant_id]
                    if not over_hard_cap:
                        # Minimum incumbent tenure damping.
                        if (
                            n.held_since_epoch >= 0
                            and (next_ep_idx - int(n.held_since_epoch)) < int(pol.min_incumbent_tenure_epochs)
                        ):
                            continue
                        # Hysteresis: require challenger score >= incumbent score * margin.
                        d_score = observed_score(n)
                        if d_score > 0.0 and t_score < d_score * float(pol.hysteresis_score_ratio):
                            continue
                    over.append(n)
                if not over:
                    break
                donor = max(
                    over,
                    key=lambda n: (
                        load[n.participant_id] - quotas.get(n.participant_id, 0),
                        load[n.participant_id],
                        _tiebreak_digest(run_object, previous, n.participant_id),
                    ),
                )
                donor_blocks = sorted([b for b, w in assigned.items() if w is not None and w.participant_id == donor.participant_id], reverse=True)
                if not donor_blocks:
                    break
                move_b = donor_blocks[0]
                assigned[move_b] = target
                load[donor.participant_id] -= 1
                load[tpid] += 1

    # Step 4: Build blocks and O(B) composer_map.
    standby_load: dict[str, int] = {}
    referenced: dict[tuple[str, int], int] = {}
    blocks_out: list[dict[str, Any]] = []
    for b in range(n_blocks):
        writer = assigned[b]
        standbys = _select_standbys(
            b,
            writer,
            eligible,
            standby_load,
            standby_count=standby_k,
            profiles=class_profiles,
            run_object=run_object,
            previous=previous,
        )
        for sb in standbys:
            referenced[(sb["participant_id"], int(sb["incarnation"]))] = int(sb["composer_id"])
        if writer is not None:
            referenced[(writer.participant_id, int(writer.incarnation))] = int(writer.composer_id)
            cur_state = "ACTIVE"
            cur_pid = writer.participant_id
            cur_inc = int(writer.incarnation)
            cur_cid = int(writer.composer_id)
        else:
            cur_state = "FROZEN"
            cur_pid = ""
            cur_inc = 0
            cur_cid = 0

        if previous is None:
            term = 1
            handoff_mode = "genesis"
            h_digest = digests.get(b, ZERO_STATE_DIGEST)
        else:
            old_tuple = prev_writer_by_block[b]
            new_tuple = (cur_state, cur_pid, cur_inc, cur_cid)
            if new_tuple == old_tuple:
                term = prev_term_by_block[b]
                handoff_mode = "retain"
                h_digest = ZERO_STATE_DIGEST
            else:
                term = prev_term_by_block[b] + 1
                old_pid = old_tuple[1]
                old_alive = old_tuple[0] == "ACTIVE" and old_pid not in dead_set and old_pid in by_pid
                if b in planned_set and old_alive and cur_state == "ACTIVE":
                    handoff_mode = "planned"
                else:
                    handoff_mode = "failover"
                h_digest = digests.get(b, ZERO_STATE_DIGEST)

        blocks_out.append({
            "block": b,
            "writer_pid": cur_pid,
            "writer_inc": cur_inc,
            "writer_composer_id": cur_cid,
            "term": term,
            "state": cur_state,
            "standbys": standbys,
            "handoff_mode": handoff_mode,
            "handoff_state_digest": h_digest,
        })

    composer_map = [
        {"participant_id": pid, "incarnation": inc, "composers": [cid]}
        for (pid, inc), cid in sorted(referenced.items())
    ]

    epoch_num = 0 if previous is None else int(previous.epoch) + 1
    det_created_ms = (
        int(created_unix_ms)
        if created_unix_ms is not None
        else max(1, int(effective_head_seq) * 1000 + epoch_num + 1)
    )
    return {
        "v": 1,
        "run_genesis_id": run_object["run_genesis_id"],
        "run_id": run_object["run_id"],
        "lineage_id": run_object["lineage_id"],
        "epoch": epoch_num,
        "prev_epoch_digest": GENESIS_PREV_EPOCH_DIGEST if previous is None else previous.body_digest,
        "effective_head_seq": int(effective_head_seq),
        "created_unix_ms": det_created_ms,
        "blocks": blocks_out,
        "composer_map": composer_map,
    }


def candidates_from_control_store(
    store: Any,
    run_object: Mapping[str, Any],
    *,
    now_ms: int | None = None,
    lease_grace_ms: int = 0,
    heartbeat_timeout_ms: int | None = None,
    revision: int | None = None,
) -> tuple[list[CandidateNode], set[str], dict[str, dict[str, Any]]]:
    """Build deterministic live candidates + dead participant set from etcd control state.

    Reads ``members/0/part/*``, ``members/0/sess/*``, ``members/0/fence/*``, and
    open-admission records/revocations (via ``mesh.control.open_admission``).

    Returns ``(live_candidates, dead_pids, liveness_by_pid)`` where:
      - ``live_candidates``: sorted admitted participants with an active, non-expired session lease
        and recent heartbeat (``progress_observed_at`` within ``heartbeat_timeout_ms``).
      - ``dead_pids``: registered participants whose session lease vanished/expired, heartbeat
        timed out, or who were fenced/revoked.
      - ``liveness_by_pid``: diagnostic dict per participant_id (`alive`, `reason`, `fresh_until`,
        `progress_observed_at`, `incarnation`, `composer_id`).
    """
    import time as _time
    from mesh.control import members as M

    cur_ms = int(now_ms) if now_ms is not None else int(_time.time() * 1000)
    eff_hb_timeout: int | None = heartbeat_timeout_ms
    if eff_hb_timeout is None:
        timing = run_object.get("timing")
        if isinstance(timing, Mapping) and isinstance(timing.get("T_hb_max"), int) and int(timing["T_hb_max"]) > 0:
            eff_hb_timeout = int(timing["T_hb_max"])
    mpart = S.Partition(str(run_object["run_id"]), "members")

    def _prefix(suf: str):
        key = mpart.key(suf)
        if revision is not None:
            try:
                return store.range_prefix(key, revision=revision)
            except TypeError:
                return store.range_prefix(key)
        return store.range_prefix(key)

    part_rows, rev = _prefix("part/")
    sess_rows, _ = _prefix("sess/")
    fence_rows, _ = _prefix("fence/")
    obs_rows, _ = _prefix(RELAY_OBS_PREFIX)

    relay_obs_by_pid: dict[str, dict[str, Any]] = {}
    for orow in obs_rows:
        try:
            odoc = cbor.decode(orow.value, max_size=4096)
            if isinstance(odoc, dict) and odoc.get("participant_id"):
                relay_obs_by_pid[str(odoc["participant_id"])] = odoc
        except Exception:
            continue

    sessions: dict[str, dict[str, Any]] = {}
    for row in sess_rows:
        try:
            sess = M.SESSION_RECORD.decode(row.value)
            sessions[str(sess["participant_id"])] = dict(sess)
        except Exception:
            continue

    fenced_idents: dict[tuple[str, int], tuple[str, int]] = {}
    for row in fence_rows:
        try:
            frec = M.FENCE_RECORD.decode(row.value)
            fenced_idents[(str(frec["participant_id"]), int(frec["incarnation"]))] = (
                str(frec.get("reason") or ""),
                int(frec.get("fenced_unix_ms") or 0),
            )
        except Exception:
            continue

    oa_enabled = OA.is_enabled(dict(run_object))
    admit_raw_by_pid: dict[str, bytes] = {}
    revoke_raw_by_pid: dict[str, bytes] = {}
    if oa_enabled:
        admit_prefix = mpart.key(f"{OA.PREFIX_ADMIT}/")
        revoke_prefix = mpart.key(f"{OA.PREFIX_REVOKE}/")
        admit_rows, _ = _prefix(f"{OA.PREFIX_ADMIT}/")
        revoke_rows, _ = _prefix(f"{OA.PREFIX_REVOKE}/")
        for arow in admit_rows:
            k = str(arow.key)
            if k.startswith(admit_prefix):
                admit_raw_by_pid[k[len(admit_prefix):]] = bytes(arow.value)
        for rrow in revoke_rows:
            k = str(rrow.key)
            if k.startswith(revoke_prefix):
                revoke_raw_by_pid[k[len(revoke_prefix):]] = bytes(rrow.value)

    run_id_str = str(run_object["run_id"])

    def _verify_bulk_admission(
        pid_v: str,
        inc_v: int,
        *,
        node_pubkey: bytes | None = None,
    ) -> tuple[bool, str, dict[str, Any] | None]:
        """Verify revocation + cached Ed25519 admission signature + dynamic expiry/bounds with 0 store.get calls."""
        if not oa_enabled:
            return True, "ok", None
        rev_raw = revoke_raw_by_pid.get(pid_v)
        if rev_raw is not None:
            r_dig = hashlib.sha256(rev_raw).digest()
            r_key = (run_id_str, pid_v, r_dig)
            with _ADMIT_VERIFY_CACHE_LOCK:
                rev_doc = _REVOKE_VERIFY_CACHE.get(r_key)
            if rev_doc is None:
                try:
                    rev_doc = OA.verify_revocation_record(rev_raw, run_object=dict(run_object), participant_id=pid_v)
                except DynError:
                    return False, "revoked", None
                with _ADMIT_VERIFY_CACHE_LOCK:
                    if len(_REVOKE_VERIFY_CACHE) >= _MAX_ADMIT_CACHE:
                        _REVOKE_VERIFY_CACHE.clear()
                    _REVOKE_VERIFY_CACHE[r_key] = rev_doc
            if int(inc_v) >= int(rev_doc["min_incarnation"]):
                return False, "revoked", None

        adm_raw = admit_raw_by_pid.get(pid_v)
        if adm_raw is None:
            return False, f"admission_failed:{D.REFUSED_CAPACITY.name}", None
        a_dig = hashlib.sha256(adm_raw).digest()
        a_key = (run_id_str, pid_v, a_dig)
        with _ADMIT_VERIFY_CACHE_LOCK:
            adm_doc = _ADMIT_VERIFY_CACHE.get(a_key)
        if adm_doc is None:
            try:
                # Verify Ed25519 validator quorum signatures once per immutable admission record bytes
                # (check dynamic expiry/incarnation/pubkey below on every tick).
                adm_doc = OA.verify_admission_record(
                    adm_raw,
                    run_object=dict(run_object),
                    participant_id=pid_v,
                    now_ms=cur_ms,
                )
            except DynError as exc:
                return False, f"admission_failed:{exc.status.name}", None
            with _ADMIT_VERIFY_CACHE_LOCK:
                if len(_ADMIT_VERIFY_CACHE) >= _MAX_ADMIT_CACHE:
                    _ADMIT_VERIFY_CACHE.clear()
                _ADMIT_VERIFY_CACHE[a_key] = adm_doc
        # Always enforce dynamic bounds on every tick even on signature cache hit!
        if not (int(adm_doc["incarnation_min"]) <= int(inc_v) <= int(adm_doc["incarnation_max"])):
            return False, f"admission_failed:{D.REFUSED_CAPACITY.name}", None
        if int(cur_ms) >= int(adm_doc["expires_at_ms"]):
            return False, f"admission_failed:{D.REFUSED_AUTH.name}", None
        if node_pubkey is not None and bytes(adm_doc["node_pubkey"]) != bytes(node_pubkey):
            return False, f"admission_failed:{D.REFUSED_AUTH.name}", None
        return True, "ok", adm_doc

    live: list[CandidateNode] = []
    dead: set[str] = set()
    info: dict[str, dict[str, Any]] = {}

    for row in part_rows:
        try:
            part = M.PARTICIPANT_RECORD.decode(row.value)
        except Exception:
            continue
        pid = str(part["participant_id"])
        inc = int(part["incarnation"])
        cid = int(part["composer_base"])
        cclass = str(part["capacity_class"])
        status = str(part["status"])
        eligible = bool(part.get("owner_eligibility", True))

        # Check admission & revocation via bulk prefix scan + signature cache (0 per-node etcd gets).
        admitted_ok, admit_reason, _adm_doc = _verify_bulk_admission(
            pid, inc, node_pubkey=bytes(part["node_pubkey"])
        )

        # Under open admission, any admitted participant's owner eligibility is
        # determined by its capacity class profile (max_blocks > 0), not the
        # legacy genesis qualification receipt flag (which is False for open joiners).
        if oa_enabled and admitted_ok:
            eligible = True

        sess = sessions.get(pid)
        fence_info = fenced_idents.get((pid, inc))
        is_fenced = fence_info is not None
        fence_reason = fence_info[0] if fence_info is not None else ""
        fence_ts_ms = fence_info[1] if fence_info is not None else 0
        fresh_until = int(sess["fresh_until"]) if sess is not None else 0
        progress_observed_at = int(sess.get("progress_observed_at") or 0) if sess is not None else 0
        admitted_unix_ms = int(part.get("admitted_unix_ms") or 0)
        sess_inc_match = sess is not None and int(sess["incarnation"]) == inc
        hb_stale = (
            eff_hb_timeout is not None
            and eff_hb_timeout > 0
            and progress_observed_at > 0
            and cur_ms > (progress_observed_at + int(eff_hb_timeout) + int(lease_grace_ms))
        )
        alive = (
            admitted_ok
            and status == "live"
            and not is_fenced
            and sess is not None
            and sess_inc_match
            and cur_ms <= (fresh_until + int(lease_grace_ms))
            and not hb_stale
        )
        join_grace_ms = int(eff_hb_timeout if (eff_hb_timeout is not None and eff_hb_timeout > 0) else 30_000) + int(
            lease_grace_ms
        )
        supersede_in_progress = (
            is_fenced
            and fence_reason == "supersede"
            and fence_ts_ms > 0
            and cur_ms <= (fence_ts_ms + join_grace_ms)
        )
        restarting_within_grace = (
            not alive
            and admitted_ok
            and not hb_stale
            and (
                supersede_in_progress
                or (
                    not is_fenced
                    and sess is not None
                    and int(sess["incarnation"]) < inc
                    and (
                        (admitted_unix_ms > 0 and cur_ms <= admitted_unix_ms + join_grace_ms)
                        or cur_ms <= fresh_until + int(lease_grace_ms)
                    )
                )
            )
        )
        if not admitted_ok:
            reason = admit_reason
        elif restarting_within_grace:
            reason = "restarting"
        elif is_fenced:
            reason = "member_fenced"
        elif status != "live":
            reason = f"status_{status}"
        elif sess is None or not sess_inc_match:
            reason = "lease_expired"
        elif cur_ms > (fresh_until + int(lease_grace_ms)):
            reason = "lease_expired"
        elif hb_stale:
            reason = "heartbeat_timeout"
        else:
            reason = "alive"

        obs = relay_obs_by_pid.get(pid) or {}
        obs_opened = int(obs.get("session_opened_ms") or admitted_unix_ms or 0)
        sess_age = max(0, cur_ms - obs_opened) if obs_opened > 0 else 0
        c_grants = int(obs.get("completed_grants") or 0)
        m_bps = float(obs.get("measured_bytes_per_s") or 0.0)
        f_cnt = int(obs.get("flap_count") or 0)
        obs_at = int(obs.get("observed_unix_ms") or 0)

        info[pid] = {
            "participant_id": pid,
            "incarnation": inc,
            "composer_id": cid,
            "capacity_class": cclass,
            "owner_eligible": eligible,
            "alive": alive,
            "reason": reason,
            "fresh_until": fresh_until,
            "progress_observed_at": progress_observed_at,
            "session_age_ms": sess_age,
            "completed_grants": c_grants,
            "measured_bytes_per_s": m_bps,
            "flap_count": f_cnt,
        }
        if alive:
            live.append(
                CandidateNode(
                    participant_id=pid,
                    incarnation=inc,
                    composer_id=cid,
                    capacity_class=cclass,
                    owner_eligible=eligible,
                    session_age_ms=sess_age,
                    completed_grants=c_grants,
                    measured_bytes_per_s=m_bps,
                    flap_count=f_cnt,
                    observed_at_ms=obs_at,
                )
            )
        elif not restarting_within_grace:
            dead.add(pid)

    # Also discover learner-tier joiners (members/0/learner-session/* + learner-vouch/*)
    # so two-tier runs do not exclude learner-tier participants from owner promotion.
    seen_pids = set(info.keys())
    try:
        from mesh.control import learner_tier as _LT
        from mesh.runtime.backbone.trunk_auth import node_id_for_pubkey as _nid_for_pub
        from mesh.wire import cbor as _cbor

        lsess_rows, _ = _prefix(f"{_LT.PREFIX_LEARNER_SESSION}/")
        if lsess_rows:
            lvouch_rows, _ = _prefix(f"{_LT.PREFIX_LEARNER_VOUCH}/")
            lfence_rows, _ = _prefix(f"{_LT.PREFIX_LEARNER_FENCE}/")
            ldep_rows, _ = _prefix(f"{_LT.PREFIX_LEARNER_DEPARTED}/")

            # Index relay vouch expiry by relay_peer_id bytes.
            vouch_expires_by_relay: dict[bytes, int] = {}
            for vrow in lvouch_rows:
                try:
                    env_v = _cbor.decode(vrow.value, max_size=_LT.MAX_VOUCH_BYTES)
                    if isinstance(env_v, dict) and isinstance(env_v.get("payload"), (bytes, bytearray)):
                        vpay = _cbor.decode(bytes(env_v["payload"]), max_size=_LT.MAX_VOUCH_BYTES)
                        if isinstance(vpay, dict) and isinstance(vpay.get("relay_peer_id"), (bytes, bytearray)):
                            rpeer_b = bytes(vpay["relay_peer_id"])
                            exp_ms = int(vpay.get("expires_unix_ms") or 0)
                            if exp_ms > vouch_expires_by_relay.get(rpeer_b, 0):
                                vouch_expires_by_relay[rpeer_b] = exp_ms
                except Exception:
                    continue

            lfenced_set: set[tuple[str, int]] = set()
            for frow in lfence_rows:
                parts_k = str(frow.key).split("/")
                if len(parts_k) >= 2:
                    try:
                        lfenced_set.add((parts_k[-2], int(parts_k[-1])))
                    except ValueError:
                        pass

            ldeparted_set: set[tuple[str, int]] = set()
            for drow in ldep_rows:
                parts_k = str(drow.key).split("/")
                if len(parts_k) >= 2:
                    try:
                        ldeparted_set.add((parts_k[-2], int(parts_k[-1])))
                    except ValueError:
                        pass

            lt_policy = run_object.get("learner_tier") if isinstance(run_object.get("learner_tier"), Mapping) else None
            lt_lease_ms = int((lt_policy or {}).get("session_lease_ms", _LT.DEFAULT_SESSION_LEASE_MS))

            for lrow in lsess_rows:
                try:
                    lsess = _cbor.decode(lrow.value, max_size=4096)
                except Exception:
                    continue
                if not isinstance(lsess, dict):
                    continue
                pid = str(lsess.get("participant_id") or "")
                if not pid or pid in seen_pids:
                    continue
                inc = int(lsess.get("incarnation") or 0)
                if inc < 1:
                    continue
                opened_ms = int(lsess.get("opened_unix_ms") or 0)
                rpeer_b = bytes(lsess.get("relay_peer_id") or b"")

                node_pub = b""
                cclass = "spark-gb10-128"
                admitted_ok, admit_reason, adm_rec = _verify_bulk_admission(pid, inc)
                if admitted_ok and adm_rec is not None:
                    node_pub = bytes(adm_rec["node_pubkey"])
                    cclass = str(adm_rec["capacity_class"])

                is_lfenced = (pid, inc) in lfenced_set
                is_ldeparted = (pid, inc) in ldeparted_set
                vouch_exp = vouch_expires_by_relay.get(rpeer_b, 0)
                vouch_alive = True
                if vouch_expires_by_relay or (lt_policy and lt_policy.get("enabled")):
                    vouch_alive = vouch_exp > 0 and cur_ms <= (vouch_exp + int(lease_grace_ms))
                cid = ((int(_nid_for_pub(node_pub)) % 800_000) + 1) if len(node_pub) == 32 else (
                    (int(pid[:8], 16) % 800_000) + 1
                )
                alive = admitted_ok and not is_lfenced and not is_ldeparted and vouch_alive
                if not admitted_ok:
                    reason = admit_reason
                elif is_ldeparted:
                    reason = "learner_departed"
                elif is_lfenced:
                    reason = "learner_fenced"
                elif not vouch_alive:
                    reason = "relay_vouch_expired"
                else:
                    reason = "alive"

                obs = relay_obs_by_pid.get(pid) or {}
                obs_opened = int(obs.get("session_opened_ms") or opened_ms or 0)
                sess_age = max(0, cur_ms - obs_opened) if obs_opened > 0 else 0
                c_grants = int(obs.get("completed_grants") or 0)
                m_bps = float(obs.get("measured_bytes_per_s") or 0.0)
                f_cnt = int(obs.get("flap_count") or 0)
                obs_at = int(obs.get("observed_unix_ms") or 0)

                info[pid] = {
                    "participant_id": pid,
                    "incarnation": inc,
                    "composer_id": cid,
                    "capacity_class": cclass,
                    "owner_eligible": bool(admitted_ok),
                    "alive": alive,
                    "reason": reason,
                    "tier": "learner",
                    "opened_unix_ms": opened_ms,
                    "fresh_until": vouch_exp if vouch_exp > 0 else (opened_ms + lt_lease_ms),
                    "progress_observed_at": opened_ms,
                    "session_age_ms": sess_age,
                    "completed_grants": c_grants,
                    "measured_bytes_per_s": m_bps,
                    "flap_count": f_cnt,
                }
                if alive:
                    live.append(
                        CandidateNode(
                            participant_id=pid,
                            incarnation=inc,
                            composer_id=cid,
                            capacity_class=cclass,
                            owner_eligible=True,
                            session_age_ms=sess_age,
                            completed_grants=c_grants,
                            measured_bytes_per_s=m_bps,
                            flap_count=f_cnt,
                            observed_at_ms=obs_at,
                        )
                    )
                else:
                    dead.add(pid)
    except Exception:
        pass

    live.sort(key=lambda n: (n.participant_id, int(n.incarnation)))
    return live, dead, info
