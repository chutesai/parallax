"""Nonblocking step-boundary controller for WAN federated ReLoRA.

Transport callbacks are deliberately injected. Production can bind them to the
authenticated HTTP client/service; tests can use an in-process relay. GPU
encoding, network I/O, state decoding, and packed-row preparation stay off the
learner step. Only authoritative owner folding and ready-state activation run
at the explicit safe-boundary ``poll`` call.
"""

from __future__ import annotations

from mesh.runtime import threads as _mesh_threads

import contextlib
import math
import os
import threading
import time

from mesh.runtime import perf_trace as _perf_trace
from dataclasses import asdict, dataclass
from enum import Enum

from mesh.model.federated_relora_async import PendingOwnerFold
from typing import Callable, Mapping, NamedTuple

import torch

from mesh.model.federated_relora_async import (
    FederatedReLoRAAsyncBridge,
    LocalHeadSnapshot,
    PreparedLocalHeadEvidence,
)
from mesh.runtime.async_expert_state import (
    AsyncExpertStatePublisher,
    AsyncExpertStateReceiver,
    CompositeByteTokenBucket,
    ExpertStateArtifact,
    ExpertStateKey,
    StepByteTokenBucket,
    WallClockByteTokenBucket,
)
from mesh.runtime.deferred_transport import DeferredTransport
from mesh.runtime.active_assignment import (
    is_owner_composer as _is_owner_composer,
)
from mesh.runtime.active_assignment import (
    owner_node_ids as _owner_node_ids,
)
from mesh.runtime.active_assignment import (
    publishing_owner as _physical_owner_of,
)
from mesh.runtime.active_assignment import (
    writer_term_for_expert as _writer_term_for_expert,
)
from mesh.runtime.owner_modulus import (
    expert_owner,
    owner_modulus,
    owner_node_count,
)
from mesh.runtime.federated_relora_evidence import (
    FederatedHeadEvidence,
    FederatedHeadEvidenceInbox,
)


# start023 row 99: boot-purge horizon for the prereduce spool (process start).
_PROCESS_STARTED_AT = time.time()


def _fold_steps_from_tokens(tokens: int, tokens_per_step_ref: int) -> int:
    """round(tokens / tokens_per_step_ref), never below 1 -- the trainer's
    _fold_cadence_steps_from_tokens rule (scripts/experiment_local_parallax_
    c_sweep.py), reproduced here so the controller has no trainer import."""
    return max(1, int(round(float(int(tokens)) / float(int(tokens_per_step_ref)))))


def _env_number(environ: Mapping[str, str], key: str, cast):
    raw = environ.get(key)
    if raw is None or str(raw).strip() == "":
        return None
    try:
        value = cast(str(raw).strip())
    except (TypeError, ValueError):
        return None
    return value if value >= 0 else None


def relora_fold_deadline_steps(
    config,
    *,
    accum_now: int = 0,
    environ: "Mapping[str, str] | None" = None,
) -> dict[str, int]:
    """The fold quorum GRACE and deadline SLACK for this box right now, in
    steps (docs/ops/FOLD_CADENCE_TOKENS.md, section h).

    Both were step-fixed (``MESH_FEDERATED_RELORA_QUORUM_GRACE_STEPS`` = 8,
    ``MESH_FEDERATED_RELORA_FOLD_DEADLINE_SLACK_STEPS`` = 16) while the fold
    cadence is keyed to tokens, so at accum 80 they take 4x the tokens and
    wall they take at accum 20.  Two token-denominated forms, in precedence
    order, each falling back to the next when unset or underivable:

    * ``..._QUORUM_GRACE_TOKENS`` / ``..._FOLD_DEADLINE_SLACK_TOKENS``:
      fleet tokens -> steps at the cadence reference count exactly the way
      the trainer derives ``fold_every`` from ``--fold-every-tokens``
      (round(tokens / tokens_per_step_ref), >= 1), then re-expressed at the
      live accumulation count by the WP4 rule (``scaled_cadence_steps``).
      Needs ``config.tokens_per_step_ref`` > 0 (token-keyed cadence).
    * ``..._QUORUM_GRACE_WINDOW_FRAC`` / ``..._FOLD_DEADLINE_SLACK_WINDOW_FRAC``:
      a fraction of the LIVE fold window (``fold_every`` at the live count),
      round(frac x window), >= 0.
    * the step knobs (defaults 8 / 16): byte-identical when nothing is set.

    Returns ``{"grace_steps", "slack_steps", "window_steps", "grace_source",
    "slack_source"}`` (sources: ``tokens`` | ``window_frac`` | ``steps``)."""
    env = os.environ if environ is None else environ
    from mesh.model.federated_relora import scaled_cadence_steps

    ref = int(getattr(config, "cadence_accum_ref", 0) or 0)
    per_step_ref = int(getattr(config, "tokens_per_step_ref", 0) or 0)
    now = int(accum_now or 0)
    base_window = max(1, int(getattr(config, "fold_every", 32) or 32))
    from mesh.runtime.fold_cadence import stage_schedule
    window = stage_schedule(config, now)["cadence_steps"]
    grace_steps = _env_number(env, "MESH_FEDERATED_RELORA_QUORUM_GRACE_STEPS", int)
    slack_steps = _env_number(env, "MESH_FEDERATED_RELORA_FOLD_DEADLINE_SLACK_STEPS", int)
    grace_steps = 8 if grace_steps is None else int(grace_steps)
    slack_steps = 16 if slack_steps is None else int(slack_steps)
    out = {
        "grace_steps": grace_steps, "slack_steps": slack_steps, "window_steps": int(window),
        "grace_source": "steps", "slack_source": "steps",
    }
    for name, tokens_key, frac_key in (
        ("grace", "MESH_FEDERATED_RELORA_QUORUM_GRACE_TOKENS", "MESH_FEDERATED_RELORA_QUORUM_GRACE_WINDOW_FRAC"),
        ("slack", "MESH_FEDERATED_RELORA_FOLD_DEADLINE_SLACK_TOKENS", "MESH_FEDERATED_RELORA_FOLD_DEADLINE_SLACK_WINDOW_FRAC"),
    ):
        tokens = _env_number(env, tokens_key, float)
        if tokens is not None and tokens > 0 and per_step_ref > 0:
            steps_ref = _fold_steps_from_tokens(int(tokens), per_step_ref)
            out[f"{name}_steps"] = int(scaled_cadence_steps(steps_ref, ref, now))
            out[f"{name}_source"] = "tokens"
            continue
        frac = _env_number(env, frac_key, float)
        if frac is not None:
            out[f"{name}_steps"] = max(0, int(round(float(frac) * float(window))))
            out[f"{name}_source"] = "window_frac"
    return out


def relora_quorum_policy(world_size: int) -> dict[str, int]:
    """C=32 fold thresholds. QUORUM_MIN=32 used to disable grace
    (`32 < 32`) and then deep-age folded at min_participants=1, which is
    how aa26-aa28 dropped 12-24 composers of real work as lag-1 after
    the first fold. Full quorum still folds immediately; a high partial
    (default 75%) may fold after grace; deep-age never drops below that
    floor; a last-resort age unsticks a truly dead cohort.
    """
    world = max(1, int(world_size))
    k_min = int(os.environ.get("MESH_FEDERATED_RELORA_QUORUM_MIN", "0") or 0)
    grace_steps = int(
        os.environ.get("MESH_FEDERATED_RELORA_QUORUM_GRACE_STEPS", "8") or 8
    )
    deep_cadences = int(
        os.environ.get("MESH_FEDERATED_RELORA_DEEP_AGE_CADENCES", "6") or 6
    )
    last_resort_cadences = int(
        os.environ.get("MESH_FEDERATED_RELORA_LAST_RESORT_CADENCES", "12")
        or 12
    )
    straggler_extra = int(
        os.environ.get("MESH_FEDERATED_RELORA_STRAGGLER_STEPS", "32") or 32
    )
    three_quarter = max(1, (world * 3) // 4)
    grace_raw = os.environ.get("MESH_FEDERATED_RELORA_QUORUM_GRACE_MIN")
    if grace_raw is not None and str(grace_raw).strip() != "":
        grace_min = int(grace_raw)
    elif k_min >= world and world >= 8:
        grace_min = three_quarter
    elif 0 < k_min < world:
        grace_min = k_min
    else:
        grace_min = 0
    deep_raw = os.environ.get("MESH_FEDERATED_RELORA_DEEP_AGE_MIN")
    if deep_raw is not None and str(deep_raw).strip() != "":
        deep_min = int(deep_raw)
    elif grace_min > 0:
        deep_min = grace_min
    elif world >= 32:
        deep_min = three_quarter
    else:
        deep_min = 1
    return {
        "k_min": max(0, k_min),
        "grace_min": max(0, min(grace_min, world)),
        "grace_steps": max(0, grace_steps),
        "deep_cadences": max(1, deep_cadences),
        "deep_min": max(1, min(deep_min, world)),
        "last_resort_cadences": max(deep_cadences, last_resort_cadences),
        "straggler_extra": max(0, straggler_extra),
    }


def relora_v2_node_coverage(
    *,
    have_ids: set[int],
    live_nodes: set[int],
    world_size: int,
    node_span: int,
    quorum_frac: float,
    owner_nodes: int | None = None,
    owner_node_ids: frozenset[int] | set[int] | None = None,
) -> dict[str, object]:
    """Node-granular v2 quorum.

    Composer-level counting made C=32 island-fold: 8 local ranks on the
    owner box satisfied QUORUM_FRAC=0.12 of 32 composers, the owner
    advanced tens of base versions without remote evidence, and lag-expired
    drops ate the WAN cohort (ae27: 20k+ drops, surr/real gap). Expected
    contributors are live NODES; a box cannot quorum with itself.

    ``owner_nodes`` (GLOBAL_FLEET_PLAN.md learner contract): when the roster
    contains learner nodes, quorum is computed on the OWNER node subset only
    (node id < owner_nodes) — an ephemeral learner must never be expected,
    waited for, or counted toward quorum. Learner evidence still folds in
    opportunistically at the fold itself; here it is reported as
    ``learner_present_nodes`` telemetry only.
    """
    span = max(1, int(node_span))
    world = max(1, int(world_size))
    world_nodes = max(1, (world + span - 1) // span)
    present_all = {int(cid) // span for cid in have_ids}
    live_all = {int(node) for node in live_nodes}
    if owner_node_ids is not None:
        # B5 assignment-aware cohort: the owner set is HOLDER MEMBERSHIP,
        # not a numeric prefix — after a promotion the replacement
        # holder's node (id >= owner_nodes) must count toward quorum and
        # the dead node must stop being expected. Identity era passes
        # None here and keeps the historical prefix arithmetic.
        members = {int(n) for n in owner_node_ids}
        present = present_all & members
        live = live_all & members
        world_nodes = min(world_nodes, max(1, len(members)))
    elif owner_nodes is not None:
        bound = max(1, int(owner_nodes))
        present = {n for n in present_all if n < bound}
        live = {n for n in live_all if n < bound}
        world_nodes = min(world_nodes, bound)
    else:
        present = present_all
        live = live_all
    expected = max(1, len(live)) if live else world_nodes
    frac = min(1.0, max(0.0, float(quorum_frac)))
    needed = max(1, math.ceil(frac * expected))
    return {
        "present_nodes": present,
        "live_nodes": live,
        "have_nodes": len(present),
        "expected_nodes": int(expected),
        "quorum_needed": int(needed),
        "missing_live": len(live - present),
        "multi_node": world > span,
        "learner_present_nodes": len(present_all - present),
    }


QUORUM_POLICY_ENV = "MESH_FEDERATED_RELORA_QUORUM_POLICY"
QUORUM_POLICY_PRESENT = "present"
QUORUM_POLICY_OWNER_COVERAGE = "owner_coverage"
_QUORUM_POLICIES = (QUORUM_POLICY_PRESENT, QUORUM_POLICY_OWNER_COVERAGE)


def relora_quorum_policy_name() -> str:
    """Commit-time cohort policy for v2 owner folds (read at call time).

    ``owner_coverage`` (DEFAULT; user directive 2026-09-03: training
    continues on owner coverage alone): the bar is the OWNER-role
    composers whose rows the fold actually took -- every one of them must
    admit (a wrong-base owner row refuses the fold and schedules its
    repair keyframe); learner rows are optional contributors that fold
    when admissible and are dropped otherwise, never blocking.

    ``present`` (historical, explicit rollback): the numeric bar is EVERY
    contributor present in the inbox ring when the trigger fires -- "all
    present must admit or the fold aborts". Any row excluded at commit (a
    dead learner's stale row, a forked sender, a re-anchor row whose
    lineage checksum disagrees) sinks the fold, and three aborts queue a
    self-heal keyframe fence. With the 51f2 learner fleet down this
    starved every owner (owned_worst 609, self-heal storm) although all
    80 owner composers had valid rows -- which is why it is no longer the
    default.
    """
    raw = (
        os.environ.get(QUORUM_POLICY_ENV, QUORUM_POLICY_OWNER_COVERAGE)
        .strip()
        .lower()
        or QUORUM_POLICY_OWNER_COVERAGE
    )
    if raw not in _QUORUM_POLICIES:
        raise ValueError(
            f"{QUORUM_POLICY_ENV}={raw!r} must be one of {_QUORUM_POLICIES}"
        )
    return raw


def relora_owner_coverage_required(
    *,
    have_ids: set[int] | frozenset[int],
    is_owner,
) -> frozenset[int]:
    """Composer ids a fold MUST admit under ``owner_coverage``.

    Pure: the owner-role members of ``have_ids`` -- the participant ids of
    the roster ``take_multi()`` ACTUALLY returned (flat rows: the slot id;
    node rows: their participants). Derived post-take, never from a
    pre-take inbox snapshot, so a row arriving between the two cannot sit
    in the roster while escaping the bar (Review r1 #2). No liveness term:
    every owner row in the roster is demanded, whatever its node's
    heartbeat says -- a dead node's row is either valid (folded) or is
    rejected and EVICTED on the abort (every commit-time exclusion is now
    terminal by identity or a checksum reject), so it costs at most one
    attempt and can never wedge the key; a newly-live node's row is never
    mistaken for optional (Review r1 #2b).

    Node-level completeness (which owner nodes must have shipped at all)
    stays the trigger's job -- full / quorum-after-grace / deadline
    straggler -- so a live node whose composers have not captured yet is
    not demanded here. Learners (``is_owner`` False) are never required:
    absent or dead composers cannot block a fold.
    """
    return frozenset(int(cid) for cid in have_ids if is_owner(int(cid)))


def relora_roster_participants(roster) -> set[int]:
    """Participant ids carried by a take_multi() roster."""
    ids: set[int] = set()
    for artifact in roster:
        if artifact is None:
            continue
        parts = artifact.manifest.participants
        if parts:
            ids.update(int(p) for p in parts)
        else:
            ids.add(int(artifact.manifest.composer_id))
    return ids


def relora_fold_effective_min(
    *,
    have: int,
    full_quorum: int,
    grace_min: int,
    grace_elapsed: bool,
    age: int,
    deep_age: int,
    deep_min: int,
    last_resort_age: int,
    missing_live: int,
    straggler_extra_elapsed: bool,
) -> int | None:
    """Return min_participants to fold with, or None to keep waiting."""
    if have < 1 or full_quorum < 1:
        return None
    if have >= full_quorum:
        return int(full_quorum)
    # A live node (fresh heartbeat / evidence) is still coming. Folding
    # 24/32 while they are live is the aa31 QUALITY-LOSS path. Wait until
    # they arrive or drop out of the live set (stale heartbeat).
    if int(missing_live) > 0:
        return None
    _ = straggler_extra_elapsed
    if grace_min > 0 and have >= grace_min and grace_elapsed:
        return int(grace_min)
    if int(age) > int(deep_age) and deep_min > 0 and have >= deep_min:
        return int(deep_min)
    if int(age) > int(last_resort_age) and have >= max(int(deep_min), 1):
        return int(have)
    return None


class NodePrereduceEFStore:
    """Matrix-domain error-feedback residuals for pre-reduced evidence rows.

    Owned by the prereduce LEADER only. One active residual and at most one
    pending candidate per (key, base_version). A residual is a list of
    per-projection factor pairs (B_e [out,k], A_e [k,in]) in bf16 -- it is
    the part of G = dM + E_prev that this node's SHIPPED quantised row did
    not carry, kept factored at rank k (k = 2r captures the quantiser
    exactly; see federated_relora_prereduce.build_node_evidence).

    Why matrix-domain: the owner applies the node row as b @ a. A residual
    in FACTOR coordinates lands in next window's unrelated SVD basis and the
    bilinear product turns it into noise (measured worse than no EF, 20/20
    seeds). This store therefore never holds packed-row vectors.

    Lifetime:
      consumed (owner folded it)  -> promote candidate, re-key to new base
      delivery fail / rejected    -> keep active, discard candidate
      base_version bump w/o carry -> orphaned (keyed by version; gc bounds it)
      re-anchor / invalidate      -> drop
      resume                      -> persisted via state_dict
    Memory: 2 projections x 2 x k x (d_in+inter) x 2 B x 4096 keys ~ 1.37 GB
    host RAM at k=2r for the production shape. Never on the training thread.
    """

    def __init__(self) -> None:
        self._active: dict[tuple, list] = {}
        self._pending: dict[tuple, tuple[str, list]] = {}

    @staticmethod
    def _k(key, base_version: int) -> tuple:
        return (str(key), int(base_version))

    def residual_for(self, key, base_version: int):
        """Residual pairs for the encoder, or None to stay bf16.

        FAIL-SAFE: hq4 engages ONLY once this key has a COMMITTED residual,
        i.e. one ship -> owner-consume -> carry-forward cycle has closed.
        The first row per key ships bf16 (one uncompensated window per key
        at most). If the consume hook is ever miswired, every row stays
        bf16 -- the old safe behaviour -- never uncompensated hq4.
        """
        return self._active.get(self._k(key, base_version))

    @staticmethod
    def empty_residual(n_proj: int):
        """An explicit empty residual: engages the codec with E = 0."""
        import torch

        z = torch.zeros(0)
        return [(z, z) for _ in range(int(n_proj))]

    def stage(
        self, key, base_version: int, identity: str, next_pairs,
        signature: dict | None = None,
    ) -> None:
        """Record the residual candidate for a just-shipped row.

        `signature` = {participant: snapshot_sequence} for the shipped node
        row (Review review 2, P0 #2). A consume is attributed to THIS row only
        when the fold's contribution_sequences carry exactly these pairs --
        identity, not version guessing. Without it the owner's own flat row,
        or a different node row at the same base, could promote this
        candidate for a row the owner never applied.
        """
        if next_pairs is None:
            return
        self._pending[self._k(key, base_version)] = (
            str(identity),
            [(b.detach().cpu(), a.detach().cpu()) for b, a in next_pairs],
            dict(signature or {}),
        )

    def commit(
        self, key, base_version: int, identity: str | None = None,
        *, next_base_version: int | None = None, lag: int = 0,
        consumed: dict | None = None,
    ) -> bool:
        """Promote the pending residual for (key, base) -- or, when the owner
        folded a RE-ANCHORED row, for the nearest older base within `lag`.

        Review review 2, Q5: the residual is staged at the evidence row's
        base_version but the consume event reports new_version-1. Those
        differ exactly when re-anchor fired (the row was built against an
        older base), so a strict key lookup missed on the one path re-anchor
        exists for and I1 silently stayed bf16 there. Search down the ring.
        """
        k = None
        cand = None
        for back in range(0, int(lag) + 1):
            kk = self._k(key, int(base_version) - back)
            c = self._pending.get(kk)
            if c is None:
                continue
            # IDENTITY MATCH: every participant this row carried must
            # appear in the fold with the exact sequence we shipped.
            # FAIL CLOSED (Review review 3, blocker 5): the check used to run
            # only `if consumed is not None`, and BOTH apply-path hooks fall
            # back to consumed=None on any bookkeeping exception. A staged
            # signed candidate then committed with no identity evidence at
            # all -- the exact "only the exact ACK promotes" contract this
            # store exists to enforce. A stored signature with no consumed
            # map is unverifiable, so it must NOT promote.
            sig = c[2] if len(c) > 2 else {}
            if sig:
                if consumed is None:
                    continue
                if any(
                    int(consumed.get(int(p), -1)) != int(seq)
                    for p, seq in sig.items()
                ):
                    continue
            k, cand = kk, c
            break
        if cand is None:
            return False
        if identity is not None and cand[0] != str(identity):
            return False
        self._pending.pop(k, None)
        target = self._k(key, next_base_version) if next_base_version is not None else k
        self._active[target] = cand[1]
        if target != k:
            self._active.pop(k, None)
        return True

    def discard_pending(self, key, base_version: int) -> None:
        self._pending.pop(self._k(key, base_version), None)

    def drop(self, key, base_version: int | None = None) -> None:
        if base_version is None:
            sk = str(key)
            for d in (self._active, self._pending):
                for kk in [x for x in d if x[0] == sk]:
                    d.pop(kk, None)
            return
        k = self._k(key, base_version)
        self._active.pop(k, None)
        self._pending.pop(k, None)

    def gc(self, current_versions: dict, keep_lag: int = 4) -> int:
        dropped = 0
        for d in (self._active, self._pending):
            for k in list(d):
                cur = current_versions.get(k[0])
                if cur is not None and k[1] < int(cur) - int(keep_lag):
                    d.pop(k, None)
                    dropped += 1
        return dropped

    def state_dict(self) -> dict:
        return {
            "schema": 2,
            "active": {
                f"{k[0]}@{k[1]}": [(b, a) for b, a in pairs]
                for k, pairs in self._active.items()
            },
        }

    def load_state_dict(self, sd: dict) -> None:
        import torch

        self._active.clear()
        self._pending.clear()
        if not sd or int(sd.get("schema", 0)) != 2:
            return  # schema-1 (factor-space) residuals are WRONG; start clean
        for name, pairs in sd.get("active", {}).items():
            key, _, ver = name.rpartition("@")
            try:
                self._active[(key, int(ver))] = [
                    (torch.as_tensor(b), torch.as_tensor(a)) for b, a in pairs
                ]
            except (TypeError, ValueError):
                continue

    def telemetry(self) -> dict:

        l2 = []
        for pairs in self._active.values():
            e = 0.0
            for b, a in pairs:
                if b.numel() and a.numel():
                    e += float((b.float() @ a.float()).norm()) ** 2
            l2.append(e ** 0.5)
        l2 = l2 or [0.0]
        return {
            "prereduce_ef_active_keys": float(len(self._active)),
            "prereduce_ef_pending_keys": float(len(self._pending)),
            "prereduce_ef_l2_max": max(l2),
            "prereduce_ef_l2_mean": sum(l2) / len(l2),
        }


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, str(default)) or default)
    except (TypeError, ValueError):
        return int(default)


def _repair_head_min_age_steps() -> int:
    """Steps a repair/reset keyframe at the head gets to be DELIVERED before a
    further strike may mint another version (start023 row 76; default = the
    fold cadence). Bounds version inflation from a slow consumer to one
    version per window while keeping the missed-keyframe recovery path."""
    return max(0, _env_int("MESH_FEDERATED_RELORA_REPAIR_HEAD_MIN_AGE_STEPS", 150))


def _repair_defer_min_steps() -> int:
    """Step floor before a deferred repair mint may reset a key's lineage
    (start023 row 87); 0 disables the floor (polls only)."""
    try:
        return max(0, int(os.environ.get("MESH_FEDERATED_RELORA_REPAIR_DEFER_MIN_STEPS", "32") or 0))
    except ValueError:
        return 32


def _repair_defer_max_polls() -> int:
    """Polls a repair mint may wait on the pending-state probe before the
    key's lineage is reset instead (start022 fence-loop postmortem)."""
    return max(1, _env_int("MESH_FEDERATED_RELORA_REPAIR_DEFER_MAX_POLLS", 32))


def _refence_backoff_steps() -> int:
    return max(0, _env_int("MESH_FEDERATED_RELORA_KEYFRAME_REFENCE_BACKOFF_STEPS", 64))


def _lineage_reset_cooldown_s() -> float:
    try:
        return max(0.0, float(os.environ.get("MESH_FEDERATED_RELORA_LINEAGE_RESET_COOLDOWN_S", "600") or 600))
    except (TypeError, ValueError):
        return 600.0


def _wrong_base_reset_folds() -> int:
    return max(1, _env_int("MESH_FEDERATED_RELORA_WRONG_BASE_RESET_FOLDS", 2))


def _wrong_base_reset_senders() -> int:
    return max(1, _env_int("MESH_FEDERATED_RELORA_WRONG_BASE_RESET_SENDERS", 2))


def _lift_repair_fence_for(controller, key, why: str) -> None:
    """The fold fence for ``key`` ends (2026-09-09: at publisher HAND-OFF --
    the publisher's 1e6 priority already orders the keyframe ahead of later
    patches; waiting for consumer confirmation is what froze keys for 513
    steps). Module-level so stub controllers in tests keep working."""
    blocked = getattr(controller, "_resume_keyframe_blocked", None)
    metrics = getattr(controller, "_metrics", None)
    if blocked is not None and key in blocked:
        blocked.discard(key)
        if metrics is not None:
            metrics[f"repair_fence_lifted_{why}"] = (
                metrics.get(f"repair_fence_lifted_{why}", 0.0) + 1.0
            )
        if why == "handoff":
            # start023 row 98/101: the publisher is alive. The fence TTL
            # audit only expires fences when NO hand-off happened for a
            # whole TTL (a stalled publisher), not while a boot queue of
            # 32 keyframes is still draining at 15 s each.
            try:
                controller._last_fence_handoff_step = int(
                    getattr(controller, "_poll_step_highwater", 0) or 0
                )
            except Exception:  # noqa: BLE001 - stub controllers in tests
                pass
    since = getattr(controller, "_resume_keyframe_fence_since", None)
    if since is not None:
        since.pop(key, None)
    warned = getattr(controller, "_fence_warned", None)
    if warned is not None:
        warned.discard(key)


def _box_leader_evidence_active_for(controller) -> bool:
    """WP11: whether the adapter optimizer runs leader-only evidence under
    box sync. Tolerates any controller-like object (the prereduce dispatch
    predicates are also bound onto bare stubs in tests): no bridge /
    coordinator / optimizer -> False."""
    optimizer = getattr(
        getattr(getattr(controller, "bridge", None), "coordinator", None),
        "optimizer",
        None,
    )
    fn = getattr(optimizer, "_box_leader_evidence_active", None)
    if fn is None:
        return False
    try:
        return bool(fn())
    except Exception:  # noqa: BLE001 - a stand-in optimizer never blocks dispatch
        return False


def _publish_repair_artifact_for(controller, key, artifact, completed_step: int) -> str:
    """Hand a minted repair/reset keyframe to the publisher: "published",
    "known" (already offered, same bytes) or "carried" (queue pressure: the
    frame is kept for the next poll). The fold fence lifts on hand-off for
    the first two."""
    self = controller
    identity = artifact.manifest.idempotency_key
    # Encode succeeded: the back-off is over (round-5 M4). Left in
    # place it kept the key "outstanding" forever after delivery.
    _retry_after_map = getattr(self, "_resume_keyframe_retry_after", None)
    if _retry_after_map:
        _retry_after_map.pop(key, None)
    try:
        accepted = self.state_publisher.enqueue(
            artifact,
            # Review round-2 #1: keyframes must leave the queue BEFORE
            # any later patch for the same key -- a patch landing first
            # at a behind-consumer is refused into repair and its
            # mailbox row acked away. Fold patches use assignment
            # counts as priority; this dominates them.
            priority=1e6,
            deadline_step=(
                int(completed_step) + self.config.publish_deadline_steps
            ),
        )
    except Exception as _enqueue_error:  # noqa: BLE001 - r33 round 5: a raising enqueue never
        # escapes the poll; the frame is carried and the repair deadline / encode ladder bounds it
        self._metrics["repair_publish_exceptions"] = self._metrics.get("repair_publish_exceptions", 0.0) + 1.0
        _safe_print(f"REPAIR_PUBLISH_EXCEPTION key={key.wire_key}: {_enqueue_error!r} (contained, carried)", flush=True)
        accepted = False
    if not accepted:
        if (
            self.state_publisher._known.get(identity)
            == artifact.manifest.payload_sha256
        ):
            # Already offered (same version). Track its identity so
            # the completion poll can still release the fold fence.
            self._resume_keyframe_inflight[identity] = key
            self._note_latest_repair_identity(key, identity)
            _lift_repair_fence_for(self, key, "handoff")
            return "known"
        # Queue pressure: retry on a later poll. The artifact is
        # already minted (version advanced, self-staged); carry it
        # so the retry publishes THIS frame instead of minting
        # another version for nothing.
        carry = getattr(self, "_resume_keyframe_carry", None)
        if carry is None:
            carry = self._resume_keyframe_carry = {}
        carry[key] = artifact
        return "carried"
    self._pending_state_publish[identity] = artifact
    self._resume_keyframe_inflight[identity] = key
    self._note_latest_repair_identity(key, identity)
    _retries = getattr(self, "_resume_keyframe_retries", None)
    if _retries:
        _retries.pop(key, None)
    _hk = getattr(controller, "_head_keyframe_step", None)
    if _hk is None:
        _hk = controller._head_keyframe_step = {}
    _hk[key] = int(completed_step)
    self._metrics["resume_keyframes_published"] = (
        self._metrics.get("resume_keyframes_published", 0.0) + 1.0
    )
    _lift_repair_fence_for(self, key, "handoff")
    return "published"


def _within_refence_backoff_for(controller, key) -> bool:
    """True while ``key`` must not be re-fenced (a fence TTL just lifted)."""
    after = (getattr(controller, "_refence_after", None) or {}).get(key)
    if after is None:
        return False
    return int(getattr(controller, "_poll_step_highwater", 0) or 0) < int(after)


def _repair_lock_for(controller) -> "threading.Lock":
    """The controller's repair-handoff lock, attached lazily.

    Module-level (not a method) so the pump/handoff paths keep working when
    tests drive them on a bare namespace stub, and so a controller built
    before this field existed still gets one lock, exactly once.
    """
    lock = getattr(controller, "_repair_request_lock", None)
    if lock is None:
        lock = threading.Lock()
        try:
            controller._repair_request_lock = lock
        except Exception:  # noqa: BLE001 - immutable stub: unshared lock
            pass
    return lock


def _repair_inflight_latest_for(controller, key) -> bool:
    """Whether the LATEST repair attempt for ``key`` is still in flight.

    Shared by _repair_outstanding and _fence_queued_repair (round-5 M5):
    obsolete older identities (superseded by a newer attempt that already
    completed) count for nothing -- their completion is ignored by
    _release_resume_keyframe_fence, so treating them as live work would
    dedup new requests and re-arm a fence nobody releases. Module-level so
    the fence keeps working on a bare namespace stub.
    """
    inflight = getattr(controller, "_resume_keyframe_inflight", None) or {}
    latest = (getattr(controller, "_resume_keyframe_latest", None) or {}).get(key)
    for identity, in_key in inflight.items():
        if in_key == key and (latest is None or latest == identity):
            return True
    return False


def _release_pending_gate_if_last_for(controller, key) -> None:
    """Release the shared per-key pending gate only when no LIVE sibling
    handle for the key remains (round-4 L10, round-5 M7). Handles retained
    past an activation are not gate owners: the gate belongs to the newer
    capture that succeeded them. Module-level so the terminal paths keep
    working when tests drive them on a bare namespace stub."""
    held = getattr(controller, "_prepared_uploads_retained", None) or ()
    for other_identity, other in controller._prepared_uploads.items():
        if other.snapshot.key == key and other_identity not in held:
            return
    # A capture still with the prepare worker owns the gate too (round-6
    # M8): `_captured` holds single snapshots or batch tuples. Only a
    # capture the receiver has NOT activated past counts (round-7/8 M8):
    # the activation signal is the receiver's committed active version --
    # never the runtime base, which owners advance synchronously at fold
    # commit and keyframe mint long before activation -- and while an
    # activation is still pending for the key every capture is live.
    captured = getattr(controller, "_captured", None) or {}
    if captured:
        receiver = getattr(controller, "state_receiver", None)
        pending = False
        activated = None
        try:
            if receiver is not None:
                pending = bool(receiver.has_pending_state(key))
                activated = (getattr(receiver, "active_versions", None) or {}).get(
                    key
                )
        except Exception:  # noqa: BLE001 - unknown -> treat as live
            pending, activated = True, None
        for entry in captured.values():
            members = entry if isinstance(entry, tuple) else (entry,)
            for member in members:
                if getattr(member, "key", None) != key:
                    continue
                if (
                    pending
                    or activated is None
                    or int(getattr(member, "base_version", 0)) >= int(activated)
                ):
                    return
    controller._pending_keys.discard(key)


def _drop_prepared_upload_for(controller, identity: str):
    """Terminal removal of one prepared upload: handle, retained membership,
    bridge snapshot, and the pending gate (sibling-aware). One helper for
    every terminal path (round-5 M7/L8)."""
    prepared = controller._prepared_uploads.pop(identity, None)
    held = getattr(controller, "_prepared_uploads_retained", None)
    if held:
        held.discard(identity)
    if prepared is None:
        return None
    controller.bridge.discard_local_snapshot(prepared.snapshot)
    _release_pending_gate_if_last_for(controller, prepared.snapshot.key)
    return prepared


def _resolve_pending_fold_before_reset_for(controller, key, reason: str) -> str:
    """Review round 4 (#3): a lineage reset retires the key's cohort, so a
    deferred fold still in flight for it is ROLLED BACK before the reset
    takes effect (the reset then publishes the pre-fold masters); its worker
    ticket is dropped, its evidence is not re-offered (the reset purges it).
    An escaped transaction is resolved the same way. Stub-tolerant like the
    other reset helpers: every attribute is optional."""
    pending_map = getattr(controller, "_pending_owner_folds_map", None)
    bridge = getattr(controller, "bridge", None)
    entry = pending_map.get(key) if pending_map else None   # r33 round 10: peek; popped only after a hand-off
    outcome = "none"   # r33 round 6: explicit -- "rolled_back" when a transaction was resolved
    if entry is not None:
        pending_fold, _ctx = entry
        pipeline = getattr(controller, "_fold_pipeline_obj", None)
        if pipeline is not None:
            pipeline.forget(key)   # its worker result is dropped, the key stays submittable
        issued = getattr(_ctx, "result", None)
        if issued is not None and getattr(issued, "artifact", None) is not None:
            # r33 round 8: the tail already ISSUED (and possibly enqueued/published) its artifact:
            # its number may have been observed -- never roll the masters back or retract the
            # floors. The entry leaves the map; the artifact stays with the publisher (queued for
            # retry when nothing tracks it yet).
            outcome = "issued"
            artifact = issued.artifact
            idem = getattr(getattr(artifact, "manifest", None), "idempotency_key", None)
            tracked = idem in (getattr(controller, "_pending_state_publish", None) or {})
            buffered = any(
                getattr(getattr(a, "manifest", None), "idempotency_key", None) == idem
                for a, _t in (getattr(controller, "_state_batch_buffer", None) or ())
            )
            delivered = idem in (getattr(controller, "_delivered_publications", None) or ())
            queue_retry = getattr(controller, "_queue_publish_retry", None)
            metrics = getattr(controller, "_metrics", None)
            if idem is not None and not tracked and not buffered and not delivered and queue_retry is not None:
                try:
                    step = int(getattr(controller, "_poll_step_highwater", 0) or 0)
                    queue_retry(artifact, priority=1.0, deadline_step=step + int(getattr(getattr(controller, "config", None), "publish_deadline_steps", 256)),
                                step=step, kind="fold")
                except Exception as retain_error:  # noqa: BLE001 - r33 round 10: ownership stays with
                    # the entry until the hand-off succeeds (the next attempt retries it)
                    if metrics is not None:
                        metrics["fold_tail_retention_failures"] = metrics.get("fold_tail_retention_failures", 0.0) + 1.0
                    _safe_print(f"FOLD_TAIL_RETENTION_FAILED key={getattr(key, 'wire_key', key)}: {retain_error!r}; entry kept", flush=True)
                    return "issued_retained"
            pending_map.pop(key, None)
            if metrics is not None:
                metrics["fold_tail_issued_kept_on_reset"] = metrics.get("fold_tail_issued_kept_on_reset", 0.0) + 1.0
            return outcome
        rollback = getattr(bridge, "rollback_deferred_fold", None)
        open_keys_probe = getattr(bridge, "open_fold_transaction_keys", None)
        try:
            txn_open = open_keys_probe is None or key in tuple(open_keys_probe() or ())
        except Exception:  # noqa: BLE001
            txn_open = False
        if not txn_open:
            # r33 round 9: the tail finished (transaction closed) but its result never reached the
            # entry: the artifact is issued and lost -- NEVER roll back a closed transaction
            pending_map.pop(key, None)
            outcome = "issued_lost"
            metrics = getattr(controller, "_metrics", None)
            if metrics is not None:
                metrics["fold_tail_issued_lost_on_reset"] = metrics.get("fold_tail_issued_lost_on_reset", 0.0) + 1.0
            _safe_print(f"FOLD_TAIL_ISSUED_LOST key={getattr(key, 'wire_key', key)}: closed transaction without a result; masters kept", flush=True)
            return outcome
        if rollback is not None:
            rollback(pending_fold, f"lineage reset ({reason})")   # raises => the entry stays (still open)
            outcome = str(getattr(pending_fold, "recovery", None) or "rolled_back")   # "discarded" when the lineage moved
        pending_map.pop(key, None)
        metrics = getattr(controller, "_metrics", None)
        if metrics is not None:
            metrics["fold_tail_rolled_back_for_reset"] = (
                metrics.get("fold_tail_rolled_back_for_reset", 0.0) + 1.0
            )
    open_keys = getattr(bridge, "open_fold_transaction_keys", None)
    resolve = getattr(bridge, "resolve_open_fold_transaction", None)
    if open_keys is None or resolve is None:
        return outcome
    keys = tuple(open_keys())   # a failing registry probe raises: the caller treats it as unresolved
    if key in keys:
        open_txn = getattr(bridge, "open_fold_transaction", lambda _k: None)(key)
        resolve(key, f"lineage reset ({reason})")
        outcome = str(getattr(open_txn, "recovery", None) or "rolled_back")
    return outcome


def _repair_state_key_for(controller, repair_key):
    """(runtime_index, expert_id) as the coordinator's repair sets carry it -> ExpertStateKey.
    Module-level (stub-tolerant like the other helpers): works on any object with a bridge."""
    if isinstance(repair_key, ExpertStateKey):
        return repair_key
    try:
        runtime_index, expert_id = repair_key
        runtime = controller.bridge.coordinator.runtimes[int(runtime_index)]
        return ExpertStateKey(int(runtime.layer_ordinal), int(expert_id))
    except Exception:  # noqa: BLE001 - an unmappable entry is skipped, never raised
        return None


def _reanchor_lag_limit(policy=None) -> int:
    """Versions of lag the OWNER will still admit (`0 < row_lag <= limit`).

    Sender-side cleanup must use the same limit the owner admission path
    uses, or an uploaded row is destroyed before re-anchor can fold it.

    With a sealed expert profile the value is the profile's.  With nothing
    sealed it is what the base commit reads: the process environment.
    """
    from mesh.runtime.legacy_expert_profile import DEFAULT_EXPERT_LANE_POLICY

    if policy is not None and policy is not DEFAULT_EXPERT_LANE_POLICY:
        return max(0, int(getattr(policy, "reanchor_lag", 2)))
    import os as _os

    try:
        return max(
            0,
            int(_os.environ.get("MESH_FEDERATED_RELORA_REANCHOR_LAG", "2") or 2),
        )
    except (TypeError, ValueError):
        return 2


@dataclass(frozen=True)

class FederatedReLoRAControllerConfig:
    evidence_bytes_per_step: float
    state_bytes_per_step: float
    evidence_burst_bytes: int = 256 << 20
    state_burst_bytes: int = 256 << 20
    evidence_borrow_bytes: int = 0
    state_borrow_bytes: int = 0
    service_bytes_per_second: float = 0.0
    service_burst_bytes: int = 0
    service_borrow_bytes: int = 0
    activation_delay_steps: int = 4
    upload_deadline_steps: int = 256
    publish_deadline_steps: int = 256
    evidence_quorum: int = 0
    max_capture_per_poll: int = 64
    max_owner_folds_per_poll: int = 32
    max_prepare_pending: int = 2
    max_publish_pending: int = 4
    max_publish_workers: int = 4
    max_queue_bytes: int = 512 << 20

    def __post_init__(self) -> None:
        if self.evidence_bytes_per_step <= 0.0 or self.state_bytes_per_step <= 0.0:
            raise ValueError("controller byte rates must be positive")
        if self.evidence_burst_bytes < 1 or self.state_burst_bytes < 1:
            raise ValueError("controller burst capacities must be positive")
        if self.evidence_borrow_bytes < 0 or self.state_borrow_bytes < 0:
            raise ValueError("controller byte debt limits must be non-negative")
        if (
            self.service_bytes_per_second < 0.0
            or not math.isfinite(self.service_bytes_per_second)
            or self.service_borrow_bytes < 0
        ):
            raise ValueError("controller service byte budget is invalid")
        if self.service_bytes_per_second > 0.0:
            if self.service_burst_bytes < 1:
                raise ValueError(
                    "enabled service byte budget requires positive burst capacity"
                )
        elif self.service_burst_bytes != 0 or self.service_borrow_bytes != 0:
            raise ValueError(
                "disabled service byte budget cannot configure burst or debt"
            )
        if self.activation_delay_steps < 1:
            raise ValueError("controller activation delay must be positive")
        if self.upload_deadline_steps < 1 or self.publish_deadline_steps < 1:
            raise ValueError("controller deadlines must be positive")
        if self.evidence_quorum < 0:
            raise ValueError("controller evidence quorum must be non-negative")
        if (
            self.max_capture_per_poll < 1
            or self.max_owner_folds_per_poll < 1
            or self.max_prepare_pending < 1
            or self.max_publish_pending < 1
            or self.max_publish_workers < 1
            or self.max_queue_bytes < 1
        ):
            raise ValueError("controller queue and poll limits must be positive")


# Fleet-constant modulus for capture ranking. Any value works as long as it is
# the SAME on every composer and larger than the key roster, so distinct keys
# rarely collide; it must never be derived from local state.


class _CaptureSelection(NamedTuple):
    """One poll's capture decision: owner-grouped entries in capture order.

    R37 A2. `rotation` is the owner-ordered list the pack/submit phase
    walks, `own_keys` the composer's own-column reservation inside it,
    `layer_count` the owner-cursor modulus and `scanned` how many due
    candidates the build examined (`capture_due_scanned`).
    """

    rotation: list
    own_keys: set
    layer_count: int
    scanned: int

_CAPTURE_RANK_MODULUS = 8192

# Evidence sampling: how many NON-OWNER composers contribute evidence per
# fold of each key. 0 (default) = census, every composer every fold. With a
# positive k, a deterministic cohort of k non-owner composers -- a pure
# function of (layer, expert, base_version, world_size), identical on every
# composer -- captures each version; the cohort rotates every fold because
# the base_version advances. The owner ALWAYS participates (its row is
# structural under owner_full_control_variate). Non-sampled composers skip
# the key while BUILDING the due list, so no capture budget is burned.
# Deploy note: set MESH_FEDERATED_RELORA_EVIDENCE_QUORUM to k+1 and
# MESH_FEDERATED_RELORA_QUORUM_MIN below it (e.g. sample 8 -> quorum 9,
# min 6); the census-sized defaults would otherwise never see a full cohort.
def _evidence_sample(policy=None) -> int:
    """Configured evidence contributor sample size k (0 = off): the sealed profile's
    when one is sealed; with nothing sealed what the base commit reads, the process
    environment, at call time."""
    from mesh.runtime.legacy_expert_profile import DEFAULT_EXPERT_LANE_POLICY

    if policy is not None and policy is not DEFAULT_EXPERT_LANE_POLICY:
        return max(0, int(getattr(policy, "sample_k", 0)))
    return int(
        os.environ.get("MESH_FEDERATED_RELORA_EVIDENCE_SAMPLE", "0")
    )


def _sealed_evidence_sample(policy=None) -> int:
    """The sample size of a SEALED expert profile; 0 when nothing is sealed.  For
    behaviour the base commit does not have (it must stay off without a sealed profile)."""
    from mesh.runtime.legacy_expert_profile import DEFAULT_EXPERT_LANE_POLICY

    if policy is None or policy is DEFAULT_EXPERT_LANE_POLICY:
        return 0
    return max(0, int(getattr(policy, "sample_k", 0)))


# Fraction of each poll's capture budget reserved for keys this composer OWNS.
# Owned rows need no rendezvous -- they are produced locally -- while peer
# evidence does, so the remainder still follows the fleet-identical prefix.
#
# Sizing: the owner-side demand is roster/world_size/fold_every keys per step
# (~3/step at C=24 with 2,240 keys folding every 32), so a few slots suffice.
# The original 0.5 was measured actively harmful at C=24: it halved the shared
# rendezvous prefix, which halved the tiling rate of the capture beam, and the
# val_surr-vs-real gap DOUBLED (+0.31 -> +2.35 nats) while owned_due sat at 0.
_OWNER_CAPTURE_RESERVE = float(
    os.environ.get("MESH_FEDERATED_RELORA_OWNER_CAPTURE_RESERVE", "0.05")
)

# Fold-32 = one owner shard per step. Every composer captures the SAME
# owner's due keys (expert_id % C == step % C), the owner folds them,
# and one state_batch ships the whole 1/C slice. The 8192-slot tiled
# prefix was a workaround for mixed-owner polls that could not cover
# the roster inside one fold; owner-phase makes that unnecessary.
# Set MESH_RELORA_OWNER_PHASE=0 to restore the tiled prefix.
_OWNER_PHASE = os.environ.get("MESH_RELORA_OWNER_PHASE", "1") == "1"


def _remap_kept_roster_slots(
    kept_rows: Sequence[FederatedHeadEvidence | None],
    *,
    world_size: int,
) -> tuple[FederatedHeadEvidence | None, ...]:
    """Restore world_size-indexed slot layout expected by ``commit_evidence_cohort``."""
    slots: list[FederatedHeadEvidence | None] = [None] * max(0, int(world_size))
    for ev in kept_rows:
        if ev is None:
            continue
        cid = int(ev.manifest.composer_id)
        if 0 <= cid < len(slots):
            slots[cid] = ev
    return tuple(slots)


def owner_phase_modulus(world_size: int) -> int:
    """How many owners the capture phase walks over.

    Trusted owner hosts sealed (the learner's entry installed the slot count,
    ``active_assignment.owner_host_slots``): the owners are the slots, expert e
    belongs to slot e % slots, and the walk is over the slots.  Otherwise the
    ownership modulus, as before.  A learner's ``world_size`` is not a number of
    owners: under the learner tier it is the learner's leased composer id plus
    one (16,385 and up), and with it as the modulus expert e was in phase at
    step e and then not again for 16,385 steps, so a learner whose first
    capture is due at step 32 captured nothing at all."""
    from mesh.runtime.active_assignment import owner_host_slots as _owner_host_slots

    slots = int(_owner_host_slots())
    return slots if slots > 0 else owner_modulus(world_size)


def owner_phase_id(completed_step: int, world_size: int) -> int:
    # Phase cycle = ownership modulus, not roster size: with learners in the
    # roster (GLOBAL_FLEET_PLAN.md) the owner of eid is eid % modulus, and the
    # phase walk must visit exactly the owner ids or 1/(world/modulus) of all
    # phases would capture nothing.
    return int(completed_step) % owner_phase_modulus(world_size)


def expert_in_owner_phase(
    expert_id: int, completed_step: int, world_size: int
) -> bool:
    modulus = owner_phase_modulus(world_size)
    return int(expert_id) % modulus == int(completed_step) % modulus


def _evidence_requeue_cap() -> int | None:
    """Requeue cycles before an undeliverable evidence artifact fails back.

    <1 disables the cap (state-publisher semantics: requeue forever).
    """
    import os

    value = int(
        os.environ.get("MESH_FEDERATED_RELORA_EVIDENCE_REQUEUE_CAP", "2")
    )
    return None if value < 1 else value


def _state_requeue_cap() -> int | None:
    """Requeue cycles before an undeliverable AUTHORITATIVE artifact fails back.

    Historically unlimited ("the only copy of its version"), which turned a
    permanently dead peer into an invisible forever-requeue. Receivers
    version-fence and the resume/repair keyframes re-root broken chains, so
    a bounded, LOUD failure is strictly safer than a silent infinite one.
    <1 disables the cap.
    """
    import os

    value = int(
        os.environ.get("MESH_FEDERATED_RELORA_STATE_REQUEUE_CAP", "64")
    )
    return None if value < 1 else value


class _NullLock:
    """Stand-in when an inbox exposes no lock, so drain code stays uniform."""

    def __enter__(self):
        return self

    def __exit__(self, *_exc) -> bool:
        return False


@dataclass
class _FoldCommitContext:
    """Loop locals the fold phase's post-commit actions need, carried for a
    tail deferred to the background fold pipeline (WP1)."""

    runtime: object
    expert_id: int
    assignment_total: object
    trigger_mode: str
    roster: tuple = ()  # the cohort's evidence rows (re-offered on a rollback)
    allowed_versions: tuple = ()
    outcome: object = None  # the worker outcome once taken (kept until the commit succeeds)
    result: object = None  # the issued AsyncOwnerFoldResult once finish_pending_fold succeeded
    commit_attempts: int = 0
    window_boundary: int | None = None
    close_reason: str | None = None
    expected_token_share: float | None = None
    intake_watermark: int | None = None
    folded_evidence_keys: frozenset[str] | None = None


@dataclass(frozen=True)
class FederatedReLoRAControllerPoll:
    activated: tuple[object, ...]
    metrics: dict[str, float]


class _EvidenceBatchArtifact:
    """Adapter so a batch rides the existing publisher (budget, retry, dedup).

    The publisher reads MANY manifest fields (source_step, membership_epoch,
    key, base_version, new_version, payload_sha256, ...) for its bookkeeping --
    a hand-picked shim missed  and crashed every rank. The proxy
    DELEGATES every unknown attribute to the first frame's real manifest, so
    transport bookkeeping sees representative values and only the identity is
    batch-specific. Assuming the interface instead of reading it is what broke
    the first attempt; the fallthrough makes the next unread field a non-event.
    """

    class _ManifestProxy:
        __slots__ = ("_first", "idempotency_key")

        def __init__(self, first, identity: str) -> None:
            object.__setattr__(self, "_first", first)
            object.__setattr__(self, "idempotency_key", identity)

        def __getattr__(self, name):
            return getattr(object.__getattribute__(self, "_first"), name)

    def __init__(self, items) -> None:
        import hashlib as _hashlib

        self.items = tuple(items)
        if not self.items:
            raise ValueError("empty evidence batch")
        first = self.items[0].encoded.artifact.manifest
        # Identity binds EVERY member, exactly like _StateBatchArtifact:
        # first+count let [A,B] and [A,C] alias at the publisher's dedup
        # map, silently discarding the second batch (Review consolidated
        # finding #7).
        membership = _hashlib.blake2b(
            "\n".join(
                item.encoded.artifact.manifest.idempotency_key
                for item in self.items
            ).encode("utf-8"),
            digest_size=8,
        ).hexdigest()
        self.manifest = self._ManifestProxy(
            first,
            f"evb:{first.composer_id}:{first.idempotency_key}:"
            f"{len(self.items)}:{membership}",
        )
        self.wire_bytes = sum(
            int(item.encoded.artifact.wire_bytes) for item in self.items
        )
        # WS-B F3: queue budgets count the serialize-once cache when present
        # (resident == wire when the flag is off, so accounting is unchanged).
        self.resident_bytes = sum(
            int(
                getattr(
                    item.encoded.artifact,
                    "resident_bytes",
                    item.encoded.artifact.wire_bytes,
                )
            )
            for item in self.items
        )

    @property
    def artifacts(self):
        return tuple(item.encoded.artifact for item in self.items)


class _StateBatchArtifact:
    """Several fold-state artifacts riding the publisher as ONE queue item.

    WS-B F4 (MESH_BACKBONE_STATE_BATCH=1): mirrors `_EvidenceBatchArtifact`
    -- the manifest proxy delegates every unread field to the first member's
    real manifest so the publisher's bookkeeping (source_step, sha, versions,
    never-fail requeue) sees representative values, while the identity is
    batch-specific. Dispatch unpacks it into `send_state_batch` (one fan-out
    Deliver RPC) or falls back to per-artifact sends.
    """

    class _ManifestProxy:
        __slots__ = ("_first", "idempotency_key")

        def __init__(self, first, identity: str) -> None:
            object.__setattr__(self, "_first", first)
            object.__setattr__(self, "idempotency_key", identity)

        def __getattr__(self, name):
            return getattr(object.__getattribute__(self, "_first"), name)

    def __init__(self, artifacts) -> None:
        import hashlib as _hashlib

        from mesh.runtime.federated_relora_state_batch import (
            packed_batch_size,
        )

        self.items = tuple(artifacts)
        if not self.items:
            raise ValueError("empty state batch")
        first = self.items[0].manifest
        # Identity binds EVERY member, not first+count: [A,B] and [A,C]
        # must never collide at the publisher's dedup map or the relay's
        # (Review WS-B review).
        membership = _hashlib.blake2b(
            "\n".join(
                a.manifest.idempotency_key for a in self.items
            ).encode("utf-8"),
            digest_size=8,
        ).hexdigest()
        self.manifest = self._ManifestProxy(
            first,
            f"stb:{first.idempotency_key}+{len(self.items)}:{membership}",
        )
        # Wire bytes = the PACKED container size (header + per-item length
        # prefixes + idempotency keys + frames), so byte buckets charge
        # what actually crosses the wire.
        self.wire_bytes = packed_batch_size(
            (a.manifest.idempotency_key, int(a.wire_bytes))
            for a in self.items
        )
        self.resident_bytes = sum(
            int(getattr(a, "resident_bytes", None) or a.wire_bytes)
            for a in self.items
        )

    @property
    def artifacts(self):
        return self.items


# Publisher chunk bound is 64 MiB; slice state batches well below it so the
# container overhead (per-item lengths + idempotency keys) can never trip
# the frame cap on the wire.
_STATE_BATCH_MAX_BYTES = 48 << 20


@dataclass
class _PrereducedCohort:
    """A worker-built node row awaiting on-thread revalidation (WS-B F1)."""

    key: ExpertStateKey
    base_version: int
    membership_epoch: int
    encoded: object  # EncodedFederatedHeadEvidence
    telemetry: dict
    member_paths: tuple
    claim_path: object
    claim_token: str
    next_residual: object = None  # matrix-domain residual pairs for this ship


# Promotion freeze stash bound (receive_state): frames held for frozen keys
# during one promotion window. A window spans one bounded transaction; a
# block is at most node_span slots x MoE layers of keys, each with a few
# frames in flight, so 4096 is generous. Overflow raises (fail closed).
_PROMOTION_STASH_LIMIT = 4096


class EvidenceDisposition(str, Enum):
    """Terminal intake outcomes; DynError is a refusal and must retain the batch.

    Values remain string-compatible with existing transports. DROPPED is the
    A2-10 no-capacity outcome, never evidence admission or a trainer withdrawal.
    Fold-policy negotiation retains its existing mapping response.
    """

    ADMITTED = "admitted"
    DUPLICATE = "duplicate"
    DRAINING = "draining"
    DROPPED = "dropped"


class OrphanFreezePolicy:
    """ORPHAN FREEZE (USER 2026-09-12), the fleet-wide contract:

      owner block loses its publisher  ->  every box freezes the block's
      adapters on its installed base (B zero, anchors re-rooted, no capture,
      no optimizer update, re-asserted every step)  ->  the box keeps
      installing the authority's publications while frozen (EVL sync plus an
      explicit head-store pull for keys behind the listed head, so lagging
      receivers converge on the SAME published base)  ->  the block gets a
      replacement owner (active record) AND that replacement's publication
      is installed on THIS receiver (writer term of the installed row >= the
      block's new term, or a version newer than the one seen at adoption)
      ->  the adapters restart ReLoRA-style (moments + counters reset = the
      configured re-warm, capture due one cadence out).

    Triggers, per owner block: ``retired`` (active record, no adopter),
    ``fenced`` (PENDING retirement: the owner is dead/fenced while
    ownership is still formally active), ``silent`` (no publication
    installed for ANY key of the block for MESH_ORPHAN_SILENCE_STEPS steps,
    after the block published at least once; covers a paused coordinator, a
    failed failover, a stalled owner). Experts THIS composer owns are never
    frozen. Evaluated every 24 steps on every rank, identically (same
    installed record, same pending snapshot, same receiver state per box).
    Duck-typed on ``controller.bridge.coordinator`` and
    ``controller.state_receiver`` (tests run it without a fleet)."""

    def __init__(self, controller, *, log=print, silence_steps: int | None = None,
                 hydrate_every_polls: int | None = None):
        self.controller = controller
        self.log = log
        self.silence_steps = int(os.environ.get("MESH_ORPHAN_SILENCE_STEPS", "1024") or 0) \
            if silence_steps is None else int(silence_steps)
        self.hydrate_every_polls = int(os.environ.get("MESH_ORPHAN_HYDRATE_EVERY_POLLS", "10") or 10) \
            if hydrate_every_polls is None else int(hydrate_every_polls)
        self._first_step: int | None = None
        self._polls = 0
        self._last_version: dict[ExpertStateKey, int] = {}
        self._last_change_step: dict[ExpertStateKey, int] = {}
        self._pins: dict[ExpertStateKey, dict] = {}
        self._last_hydrate_poll = -10**9
        self.last_blocks: dict[int, str] = {}

    # ---- inputs ----
    def _receiver(self):
        return getattr(self.controller, "state_receiver", None)

    def _pending(self):
        provider = getattr(self.controller, "orphan_pending_provider", None)
        if provider is None:
            return None
        try:
            return provider()
        except Exception:  # noqa: BLE001 - a pending snapshot is advisory
            return None

    def _owned(self, expert_id: int, *, layer_index=None) -> bool:
        try:
            kwargs = {} if layer_index is None else {"layer_index": layer_index}
            return _physical_owner_of(int(expert_id), self.controller.world_size, **kwargs) == self.controller.composer_id
        except Exception:  # noqa: BLE001 - a retired slot may not resolve; never ours
            return False

    def _note_versions(self, keys, completed_step: int) -> None:
        receiver = self._receiver()
        versions = getattr(receiver, "active_versions", None) if receiver is not None else None
        if not isinstance(versions, dict):
            return
        for key in keys:
            version = int(versions.get(key, 0))
            if key not in self._last_version:
                self._last_version[key] = version
                self._last_change_step[key] = int(completed_step) if version > 0 else -1
            elif version != self._last_version[key]:
                self._last_version[key] = version
                self._last_change_step[key] = int(completed_step)

    def _silent_blocks(self, keys_by_block: dict[int, list], completed_step: int) -> set[int]:
        if self.silence_steps <= 0 or self._first_step is None:
            return set()
        if int(completed_step) - self._first_step < self.silence_steps:
            return set()   # the box itself has not been up long enough to judge silence
        silent: set[int] = set()
        for block, keys in keys_by_block.items():
            if not keys or max(self._last_version.get(k, 0) for k in keys) <= 0:
                continue   # never published: the genesis window, not an orphan
            if all(int(completed_step) - self._last_change_step.get(k, -1) >= self.silence_steps for k in keys):
                silent.add(block)
        return silent

    def _replacement_installed(self, key: ExpertStateKey, record) -> bool:
        """The replacement owner's publication reached THIS receiver: after a
        promotion (the block's term moved) the installed row must carry the
        new writer term; otherwise (the same owner resumed after silence, or
        no term bookkeeping) any version newer than the one resident at the
        freeze. A harness without a receiver releases on assignment recovery."""
        receiver = self._receiver()
        if receiver is None:
            return True
        pin = self._pins.get(key) or {}
        versions = getattr(receiver, "active_versions", {}) or {}
        terms = getattr(receiver, "active_terms", {}) or {}
        from mesh.runtime.active_assignment import expert_owner_slot
        from mesh.runtime.owner_assignment import BlockAssignment
        try:
            required_term = (record.own(record.geometry.block_of(key.expert_id, key.layer_index))["term"]
                             if isinstance(record, BlockAssignment) else
                             int(record.term_of(expert_owner_slot(key.expert_id, int(record.owner_modulus)))))
        except Exception:  # noqa: BLE001
            required_term = 0
        if required_term > 0:
            return int(terms.get(key, 0)) >= required_term
        resident = pin.get("resident_version")
        return resident is not None and int(versions.get(key, 0)) > int(resident)

    # ---- the policy ----
    def evaluate(self, completed_step: int) -> dict:
        from mesh.runtime.active_assignment import active_assignment, expert_block, orphan_blocks
        from mesh.runtime.owner_assignment import BlockAssignment
        completed_step = int(completed_step)
        if self._first_step is None:
            self._first_step = completed_step
        self._polls += 1
        controller = self.controller
        coordinator = controller.bridge.coordinator
        record = active_assignment()
        runtimes = list(coordinator.runtimes)
        n_experts = int(runtimes[0].n_experts) if runtimes else 0
        keys_by_block: dict[int, list] = {}
        if record is not None:
            for runtime in runtimes:
                for eid in range(n_experts):
                    keys_by_block.setdefault(expert_block(eid, record, layer_index=runtime.layer_ordinal), []).append(ExpertStateKey(runtime.layer_ordinal, eid))
        self._note_versions([k for ks in keys_by_block.values() for k in ks], completed_step)
        silent = self._silent_blocks(keys_by_block, completed_step) if record is not None else set()
        blocks = orphan_blocks(record, pending=self._pending(), silent_blocks=silent) if record is not None else {}
        orphan_keys = frozenset(key for block, keys in keys_by_block.items() if block in blocks for key in keys
                                if not self._owned(key.expert_id, layer_index=(key.layer_index
                                                  if isinstance(record, BlockAssignment) else None)))
        frozen_events = unfrozen_events = 0
        total_frozen = awaiting = 0
        newly_frozen_keys: list[ExpertStateKey] = []
        receiver = self._receiver()
        versions = getattr(receiver, "active_versions", None) if receiver is not None else None
        batched_masks = None
        frozen_after = []
        if os.environ.get("MESH_RELORA_BATCH_FROZEN_READS", "0") == "1":
            from mesh.runtime.host_staging import BatchedReadback
            if not hasattr(self, "_frozen_readback"):
                self._frozen_readback = BatchedReadback()
            batched_masks = self._frozen_readback.read([rt.frozen_experts for rt in runtimes])
        for runtime_index, runtime in enumerate(runtimes):
            orphan_ids = {key.expert_id for key in orphan_keys if key.layer_index == runtime.layer_ordinal}
            mask = runtime.frozen_experts if batched_masks is None else batched_masks[runtime_index]
            currently = {int(e) for e in mask.nonzero(as_tuple=True)[0].tolist()}
            after = set(currently)
            to_freeze = sorted(orphan_ids - currently)
            if to_freeze:
                newly = coordinator.freeze_orphaned_experts(runtime_index, to_freeze, completed_step=completed_step)
                pending_keys = getattr(controller, "_pending_keys", None)
                for eid in newly:
                    key = ExpertStateKey(runtime.layer_ordinal, int(eid))
                    if pending_keys is not None:
                        pending_keys.discard(key)
                    resident = int(versions.get(key, 0)) if isinstance(versions, dict) else None
                    self._pins[key] = {"resident_version": resident, "frozen_step": completed_step,
                                       "reason": blocks.get(expert_block(eid, record, layer_index=runtime.layer_ordinal), "?")}
                    newly_frozen_keys.append(key)
                after.update(newly)
                frozen_events += len(newly)
                if newly:
                    reasons = sorted({self._pins[ExpertStateKey(runtime.layer_ordinal, int(e))]["reason"] for e in newly})
                    self.log(f"[orphan-freeze] step={completed_step} layer={runtime.layer_ordinal} frozen={len(newly)} "
                             f"experts={newly[:8]}{'...' if len(newly) > 8 else ''} reason={','.join(reasons)}", flush=True)
            # release: block has a publishing owner again AND its publication reached this receiver
            release: list[int] = []
            for eid in sorted(currently - orphan_ids):
                key = ExpertStateKey(runtime.layer_ordinal, int(eid))
                if key not in self._pins:
                    # frozen mask restored from a checkpoint (pins are process-local): the
                    # resident version NOW is the baseline a newer publication must beat
                    self._pins[key] = {"resident_version": int(versions.get(key, 0)) if isinstance(versions, dict) else None,
                                       "frozen_step": None, "reason": "restored"}
                if self._replacement_installed(key, record):
                    release.append(int(eid))
                else:
                    awaiting += 1
            if release:
                freed = coordinator.unfreeze_orphaned_experts(runtime_index, release, completed_step=completed_step)
                for eid in freed:
                    self._pins.pop(ExpertStateKey(runtime.layer_ordinal, int(eid)), None)
                after.difference_update(freed)
                unfrozen_events += len(freed)
                if freed:
                    self.log(f"[orphan-unfreeze] step={completed_step} layer={runtime.layer_ordinal} released={len(freed)} "
                             f"experts={freed[:8]}{'...' if len(freed) > 8 else ''} reason=replacement_publication_installed", flush=True)
            frozen_after.append(after)
            total_frozen += int(runtime.frozen_experts.sum().item()) if batched_masks is None else len(after)
        self.last_blocks = dict(blocks)
        # hydrate frozen keys toward the authority's head (bounded cadence; never on the training thread)
        hydrate = getattr(controller, "orphan_hydrate", None)
        if hydrate is not None and total_frozen and (newly_frozen_keys or self._polls - self._last_hydrate_poll >= self.hydrate_every_polls):
            frozen_keys = [ExpertStateKey(rt.layer_ordinal, int(e)) for i, rt in enumerate(runtimes)
                           for e in (rt.frozen_experts.nonzero(as_tuple=True)[0].tolist()
                                     if batched_masks is None else sorted(frozen_after[i]))]
            try:
                hydrate(frozen_keys)
                self._last_hydrate_poll = self._polls
            except Exception as exc:  # noqa: BLE001 - hydration is best effort; the freeze stands
                self.log(f"[orphan-freeze] hydrate_error={type(exc).__name__}: {str(exc)[:160]}", flush=True)
        metrics = getattr(controller, "_metrics", None)
        if metrics is not None:
            metrics["orphaned_experts_frozen"] = float(total_frozen)
            metrics["orphan_freeze_events"] = metrics.get("orphan_freeze_events", 0.0) + float(frozen_events)
            metrics["orphan_unfreeze_events"] = metrics.get("orphan_unfreeze_events", 0.0) + float(unfrozen_events)
            metrics["orphan_blocks"] = float(len(blocks))
            metrics["orphan_awaiting_replacement"] = float(awaiting)
            for reason in ("retired", "fenced", "silent"):
                metrics[f"orphan_blocks_{reason}"] = float(sum(1 for r in blocks.values() if r == reason))
        return {"frozen_total": total_frozen, "frozen_now": frozen_events, "unfrozen_now": unfrozen_events,
                "blocks": dict(blocks), "awaiting_replacement": awaiting}


def apply_orphan_policy(controller, completed_step: int, *, log=print) -> dict:
    """One policy poll (every 24 steps, every rank). The policy object lives
    on the controller (``_orphan_policy``); harness controllers get one on
    first use."""
    policy = getattr(controller, "_orphan_policy", None)
    if policy is None:
        policy = OrphanFreezePolicy(controller, log=log)
        try:
            controller._orphan_policy = policy
        except Exception:  # noqa: BLE001 - immutable fakes
            pass
    return policy.evaluate(int(completed_step))


def hydrate_frozen_keys(controller, keys, *, source, run_id: str, log=print) -> dict:
    """Pull the authority's keyframe head for every frozen key whose installed
    version is BEHIND the listed head, verify it and stage it through the
    controller's normal intake (``receive_state``): lagging receivers converge
    on the same published base while frozen. Returns counts; never raises
    past a logged line."""
    from mesh.runtime.join_hydration import verify_keyframe_frame
    receiver = getattr(controller, "state_receiver", None)
    versions = getattr(receiver, "active_versions", {}) if receiver is not None else {}
    by_wire = {k.wire_key: k for k in keys}
    counts = {"listed": 0, "behind": 0, "staged": 0, "failed": 0}
    try:
        heads = source.list_heads(sorted(by_wire))
    except Exception as exc:  # noqa: BLE001
        log(f"[orphan-freeze] hydrate list_error={type(exc).__name__}: {str(exc)[:160]}", flush=True)
        return counts
    for head in heads:
        key = by_wire.get(head.wire_key)
        if key is None:
            continue
        counts["listed"] += 1
        if int(getattr(head, "version", 0)) <= int(versions.get(key, 0)):
            continue
        counts["behind"] += 1
        try:
            fetched = source.fetch_head(head.wire_key)
            if fetched is None:
                counts["failed"] += 1
                continue
            item, payload = fetched
            artifact = verify_keyframe_frame(payload, item, run_id=run_id)
            if controller.receive_state(artifact):
                counts["staged"] += 1
            else:
                counts["failed"] += 1
        except Exception as exc:  # noqa: BLE001
            counts["failed"] += 1
            log(f"[orphan-freeze] hydrate key={head.wire_key} error={type(exc).__name__}: {str(exc)[:120]}", flush=True)
    log(f"[orphan-freeze] hydrate listed={counts['listed']} behind={counts['behind']} staged={counts['staged']} failed={counts['failed']}", flush=True)
    return counts


def make_orphan_hydrator(controller, connection, *, log=print):
    """The trainer's hook: a callable(keys) that runs ``hydrate_frozen_keys``
    on a daemon thread against the relay head store (MESH_JOIN_KEYFRAME_RELAY,
    else MESH_EVL_RELAY, else the connection endpoint); one run at a time.
    None when no head source is configured (reported)."""
    from mesh.runtime.join_boot import keyframe_head_source
    source = keyframe_head_source(connection, log=log)
    if source is None:
        return None
    run_id = str(getattr(connection, "run_id", "") or "")
    lock = threading.Lock()

    def _hydrate(keys):
        if not lock.acquire(blocking=False):
            return
        def _run():
            try:
                hydrate_frozen_keys(controller, list(keys), source=source, run_id=run_id, log=log)
            finally:
                lock.release()
        _mesh_threads.Thread(target=_run, name="orphan-hydrate", daemon=True).start()
    return _hydrate


from mesh.model.federated_relora_resilience import KeyResilience


class FederatedReLoRAAsyncController(KeyResilience):
    """Drive one composer's evidence and state planes without global barriers."""

    def decode_owner_model(self, raw):
        """Preflight every actual owner keyframe before any model mutation.

        Trainerfinish mounts this at the accepted L3 install safe point. Use
        the real bridge's FRS3/empty-or-factored-carry/layout/checksum decoder.
        """
        from mesh.wire import cbor
        rows = cbor.decode(raw)
        if type(rows) is not list or not rows:
            raise ValueError('owner model requires keyframe rows')
        result, seen = [], set()
        for row in rows:
            key = row['layer'], row['expert']
            if key in seen:
                raise ValueError('duplicate owner model expert')
            seen.add(key)
            index = next((i for i, r in enumerate(self.bridge.coordinator.runtimes) if r.layer_ordinal == key[0]), None)
            if index is None:
                raise ValueError('owner model names unknown layer')
            result.append(self.bridge.decode_owner_keyframe(row, runtime_index=index, expert_id=key[1]))
        return tuple(result)

    def __init__(
        self,
        bridge: FederatedReLoRAAsyncBridge,
        *,
        config: FederatedReLoRAControllerConfig,
        send_evidence: Callable[[FederatedHeadEvidence], object],
        send_state: Callable[[ExpertStateArtifact], object],
        expert_lane_policy=None,
    ) -> None:
        from mesh.runtime.legacy_expert_profile import extract_expert_lane_policy

        self.bridge = bridge
        _pol = (
            extract_expert_lane_policy(expert_lane_policy)
            if expert_lane_policy is not None
            else extract_expert_lane_policy(getattr(bridge, "_expert_policy", None))
        )
        self._expert_policy = _pol
        if getattr(bridge, "_expert_policy", None) is None or expert_lane_policy is not None:
            try:
                bridge._expert_policy = _pol
            except Exception:  # noqa: BLE001
                pass
        # R37 A2: the capture staging pool is sized from the capture budget
        # (one slot per key a poll may pack); the bridge further caps it at
        # the most experts registered on one runtime (one capture call packs
        # one runtime), so its host-memory bound is
        # min(max_capture_per_poll, per-runtime experts) * packed_width *
        # itemsize per buffer.
        try:
            bridge.capture_pool_slots = int(config.max_capture_per_poll)
        except Exception:  # noqa: BLE001 - telemetry sizing never blocks init
            pass
        # ORPHAN FREEZE (USER 2026-09-12): policy object + trainer-wired hooks
        # (pending-assignment snapshot provider, head-store hydrator).
        self._orphan_policy = None
        self.orphan_pending_provider = None
        self.orphan_hydrate = None
        self.apply_orphan_policy = lambda completed_step, _self=self: apply_orphan_policy(_self, completed_step)
        self.config = config
        self.composer_id = bridge.composer_id
        self.world_size = bridge.world_size
        quorum = config.evidence_quorum or self.world_size
        if bool(self._expert_policy.open_fleet_sparse_fold):
            if quorum < 1:
                raise ValueError("controller evidence quorum must be positive")
        elif not 1 <= quorum <= self.world_size:
            raise ValueError("controller evidence quorum exceeds the fleet")
        self.evidence_quorum = quorum
        # Fail at boot on a typo'd policy, not at the first fold poll. The
        # fold path re-reads the env at call time (same laziness as every
        # other fold knob, so tests can flip it live).
        self.quorum_policy = relora_quorum_policy_name()
        _runtimes = list(getattr(bridge.coordinator, "runtimes", ()) or ())
        self.evidence_inbox = FederatedHeadEvidenceInbox(
            run_id=bridge.run_id,
            membership_epoch=bridge.membership_epoch,
            world_size=self.world_size,
            # rsLoRA (2026-09-21): rows trained under the other product scaling are foreign
            adapter_scaling=(_runtimes[0].config.adapter_scaling if _runtimes else "classic"),
            open_fleet=bool(self._expert_policy.open_fleet_sparse_fold),
        )
        self._evidence_step_bucket = StepByteTokenBucket(
            refill_bytes_per_step=config.evidence_bytes_per_step,
            capacity_bytes=config.evidence_burst_bytes,
            borrow_bytes=config.evidence_borrow_bytes,
        )
        self._state_step_bucket = StepByteTokenBucket(
            refill_bytes_per_step=config.state_bytes_per_step,
            capacity_bytes=config.state_burst_bytes,
            borrow_bytes=config.state_borrow_bytes,
        )
        self._service_bucket = (
            WallClockByteTokenBucket(
                refill_bytes_per_second=config.service_bytes_per_second,
                capacity_bytes=config.service_burst_bytes,
                borrow_bytes=config.service_borrow_bytes,
            )
            if config.service_bytes_per_second > 0.0
            else None
        )
        service_lock = threading.RLock()
        evidence_bucket = (
            CompositeByteTokenBucket(
                self._evidence_step_bucket,
                self._service_bucket,
                lock=service_lock,
            )
            if self._service_bucket is not None
            else self._evidence_step_bucket
        )
        state_bucket = (
            CompositeByteTokenBucket(
                self._state_step_bucket,
                self._service_bucket,
                lock=service_lock,
            )
            if self._service_bucket is not None
            else self._state_step_bucket
        )
        # D1b node pre-reduce: local-node delta rows detour through a
        # /dev/shm spool where the node leader averages them into ONE
        # rank-r row per node before the WAN (see federated_relora_prereduce).
        self._send_evidence_raw = send_evidence
        self._prereduce_enabled = (
            os.environ.get("MESH_FEDERATED_RELORA_NODE_PREREDUCE", "0") == "1"
        )
        if (
            self._prereduce_enabled
            and os.environ.get("MESH_TIER1_LEADER_CAPTURE", "0") == "1"
        ):
            # Under leader capture there is exactly ONE capturer per node:
            # "average the node's rows into one" aggregates nothing, but its
            # spool still absorbed every artifact, deferred it a full window
            # behind the leader node row, and (aac7-aad0) starved owner
            # inboxes to ~10 receipts per 277 steps. Auto-disable and say so.
            self._prereduce_enabled = False
            _safe_print(
                "federated_relora: node prereduce auto-disabled under "
                "tier-1 leader capture (single capturer per node -- the "
                "spool is a pure latency/starvation tax)",
                flush=True,
            )
        self._prereduce_span = max(
            1,
            int(
                os.environ.get(
                    "MESH_FEDERATED_RELORA_NODE_SPAN",
                    os.environ.get("LOCAL_WORLD_SIZE", "8"),
                )
            ),
        )
        self._prereduce_grace_s = float(
            os.environ.get("MESH_FEDERATED_RELORA_PREREDUCE_GRACE_S", "30")
        )
        # Epoch-scoped subdirectory, ALWAYS -- even under an explicit env
        # override. /dev/shm outlives the trainer process, so a run_id-only
        # spool let rows captured by an abandoned generation be folded into
        # a node row re-stamped with THIS generation's epoch, laundering
        # them straight through the identity fence. Scoping the directory by
        # epoch makes cross-generation mixing impossible by construction;
        # build_node_evidence() additionally validates cohort identity as a
        # backstop, and the periodic cleanup prunes dead generations' dirs.
        self._prereduce_dir = os.path.join(
            os.environ.get(
                "MESH_FEDERATED_RELORA_PREREDUCE_DIR",
                f"/dev/shm/mesh_evidence_prereduce/{bridge.run_id}",
            ),
            f"e{bridge.membership_epoch}",
        )
        # start023 ledger row 99: run id + epoch are identical across from-zero
        # restarts of one generation, so rows a PREVIOUS process spooled here
        # (captured against versions this run never had) were built into node
        # rows at boot. Purge everything that predates this process.
        try:
            from mesh.runtime.federated_relora_prereduce import (
                spool_cleanup as _spool_cleanup_at_boot,
            )

            # Horizon = this process's start (module import), with a 30 s
            # margin: rows a previous process left are older than that; rows
            # THIS process spooled (several controllers per process in tests,
            # later layers in production) are never touched.
            self._prereduce_boot_purged = int(
                _spool_cleanup_at_boot(
                    self._prereduce_dir,
                    max_age_s=max(0.0, time.time() - _PROCESS_STARTED_AT + 30.0),
                )
            )
        except Exception:  # noqa: BLE001 - a missing dir is the common case
            self._prereduce_boot_purged = 0
        if self._prereduce_boot_purged:
            _safe_print(
                "[prereduce] purged "
                f"{self._prereduce_boot_purged} spool rows of a previous "
                "process at boot (start023 row 99)",
                flush=True,
            )
        _node_start = (
            self.composer_id // self._prereduce_span
        ) * self._prereduce_span
        self._prereduce_leader = self.composer_id == _node_start
        self._prereduce_cleanup_at = 0.0
        # LOCAL EVIDENCE FLOOR: an artifact whose OWNER lives on this box
        # never rides the WAN. The dispatch writes its wire frame into
        # this epoch-scoped /dev/shm inbox and the owner's controller
        # ingests it through receive_evidence() on its next poll — the
        # same intake, sequencing and dedup as a WAN arrival. Before
        # this, a node's own evidence round-tripped publish→relay
        # mailbox→poll like everyone else's (the aa32/arms starvation
        # signature: owners missing their OWN composers' rows). Same
        # run+epoch scoping as the prereduce spool, so cross-generation
        # mixing is impossible by construction.
        self._local_floor_enabled = (
            os.environ.get("MESH_FEDERATED_RELORA_LOCAL_FLOOR", "1") or "1"
        ) not in ("0", "false", "no")
        # Generation-scoped (not just epoch-scoped): membership_epoch is a
        # roster hash and REPEATS across relaunches, and shm outlives
        # trainers — un-scoped, a crashed launch's floor frames would
        # replay into its successor (and leak between tests).
        try:
            from mesh.runtime.fleet_generation import fleet_generation_id

            _floor_gen = str(fleet_generation_id() or "")[:12] or "nogen"
        except Exception:  # noqa: BLE001
            _floor_gen = "nogen"
        self._local_floor_base = os.path.join(
            os.path.dirname(self._prereduce_dir),
            f"e{bridge.membership_epoch}-{_floor_gen}-floor",
        )
        # Fresh controller = fresh inbox: frames addressed to this
        # composer from any previous incarnation are stale by definition.
        # Same-generation siblings cannot have written yet (evidence
        # publishing starts after step 1, well past every rank's init).
        try:
            import shutil as _shutil

            _shutil.rmtree(
                os.path.join(
                    self._local_floor_base, str(int(self.composer_id))
                ),
                ignore_errors=True,
            )
        except Exception:  # noqa: BLE001
            pass
        self.evidence_publisher = AsyncExpertStatePublisher(
            send=self._dispatch_evidence_send,
            bucket=evidence_bucket,
            max_pending=config.max_publish_pending,
            max_workers=config.max_publish_workers,
            max_queue_bytes=config.max_queue_bytes,
            # Evidence is REGENERABLE, so never-fail's endless requeue is the
            # wrong policy here: an undeliverable artifact re-offers the same
            # announcement forever while its live-upload entry pins the key
            # as pending and blocks the fresh capture that would get through.
            # Cap the cycles and fail back; _poll_evidence_publisher discards
            # the snapshot, frees the key, and the next cadence recaptures.
            # The state publisher below keeps unlimited requeues: authoritative
            # state is the only copy of its version and must never be dropped.
            never_fail_requeue_cap=_evidence_requeue_cap(),
            # Deadline-expired evidence must fail back like any terminal
            # failure: silent expiry left snapshots/pending keys (and
            # prereduce spools + claims) pinned forever while the dedup map
            # blocked an identical rebuild (findings #5/#6).
            report_expired=True,
        )
        # WS-B F4 (MESH_BACKBONE_STATE_BATCH=1): pack the fold poll's state
        # artifacts into one fan-out Deliver RPC each. Capability is probed
        # on BOTH sides -- this client flag AND the relay's -- and any relay
        # NACK falls back to per-artifact sends. Default OFF: the publisher
        # is wired straight to `send_state`, byte-identical to history.
        self._send_state_raw = send_state
        self._fold_ack_meta: dict[str, tuple[int | None, frozenset[str] | None]] = {}
        self.restart_drain_lane = None
        if os.environ.get("MESH_FEDERATED_RELORA_RESTART_DRAIN", "0") == "1":
            from mesh.runtime.relora_restart_drain import RestartDrainLane
            self.restart_drain_lane = RestartDrainLane(self)
            self.bridge.restart_drain_lane = self.restart_drain_lane
        self._state_batch_enabled = (
            os.environ.get("MESH_BACKBONE_STATE_BATCH", "0") == "1"
        )
        self._state_batch_buffer: list = []
        # A batch must be admissible by EVERY byte bucket it will meet: a
        # slice larger than a bucket's burst+borrow ceiling can never
        # reserve and would sit until it silently expired (Review WS-B
        # review). Individually oversized artifacts still ride as singles,
        # exactly the legacy exposure.
        _state_caps = [
            int(config.state_burst_bytes) + int(config.state_borrow_bytes)
        ]
        if config.service_bytes_per_second > 0.0:
            _state_caps.append(
                int(config.service_burst_bytes)
                + int(config.service_borrow_bytes)
            )
        self._state_batch_admission_cap = max(1, min(_state_caps))
        self.state_publisher = AsyncExpertStatePublisher(
            # Straight to `send_state` as at the base commit, unless batching is on or a
            # sealed expert profile defers evidence acknowledgement (the dispatcher then
            # carries each fold's acknowledgement marks to the transport).
            send=(
                self._dispatch_state_send
                if (
                    self._state_batch_enabled
                    or bool(getattr(self._expert_policy, "defer_evidence_ack", False))
                    or bool(getattr(getattr(send_state, "__self__", None), "_defer_evidence_ack", False))
                )
                else send_state
            ),
            bucket=state_bucket,
            max_pending=config.max_publish_pending,
            max_workers=config.max_publish_workers,
            max_queue_bytes=config.max_queue_bytes,
            # Bounded requeues + reported expiry (round-3 #5): silent expiry
            # discarded artifacts while the resume-keyframe fence waited on a
            # completion that could never come, and unlimited requeues made a
            # dead peer an invisible forever-loop. Failures surface in
            # _poll_state_publisher, which releases bookkeeping and fences
            # loudly instead of raising.
            never_fail_requeue_cap=_state_requeue_cap(),
            report_expired=True,
        )
        versions, checksums = bridge.active_roster()
        state_device = bridge.coordinator.runtimes[0].state.device
        self._state_prepare_stream = (
            torch.cuda.Stream(device=state_device)
            if state_device.type == "cuda"
            else None
        )
        # Default priority: CUDA has no below-default lane (LOWER value =
        # HIGHER priority; 0 is already the floor), so a side stream can at
        # best compete fairly with training kernels. priority=-1 had it
        # backwards -- it PROMOTED capture over forward/backward.
        self._evidence_prepare_stream = (
            torch.cuda.Stream(device=state_device)
            if state_device.type == "cuda"
            else None
        )
        # Deferred capture exit-fence (overlapped-poll mode): E2 waits are
        # stashed here and enqueued by fence_deferred_capture() at the
        # trainer's join site -- BEFORE optimizer.step's adapter writes.
        self._defer_capture_fence = False
        self._deferred_capture_events: list = []
        self._deferred_capture_lock = threading.Lock()
        # Async poll lane (mesh/model/federated_relora_poll_lane.py): the
        # lane runs the overlapped poll with ITS OWN stream current, so the
        # capture scope's record_stream target must be the TRAINING stream
        # (where fold-time count reads and acks consume the snapshots), not
        # the current one. Set by the lane for the duration of a poll.
        self._capture_consumer_stream = None
        # Invoked right after the capture phase of a poll; the lane uses it
        # to release the trainer's pre-optimizer wait without waiting for
        # the poll's tail phases.
        self._capture_phase_done_hook = None
        self.state_receiver = AsyncExpertStateReceiver(
            active_versions=versions,
            active_checksums=checksums,
            prepare=lambda artifact: bridge.prepare_artifact(
                artifact,
                stream=self._state_prepare_stream,
            ),
            prepare_many=(
                (
                    lambda artifacts: bridge.prepare_receiver_state_many(
                        artifacts,
                        stream=self._state_prepare_stream,
                    )
                )
                if getattr(bridge, "prepare_receiver_state_many", None)
                is not None
                else None
            ),
            apply=bridge.apply_receiver_state,
            apply_many=getattr(bridge, "apply_receiver_state_many", None),
            is_ready=bridge.is_ready,
            max_pending=config.max_prepare_pending,
        )
        self.state_receiver.activation_filter = self._key_state_allowed
        # Review round-14 P1: the owner's publication lineage follows the
        # lineage its bank holds for the key (a restored / re-dispatched
        # owner must not stamp lineage 0 under a reset it inherited).
        bridge.lineage_provider = lambda key: int(self.state_receiver.floors(key)[1])
        # start023 row 94: own keys activate first (see AsyncExpertStateReceiver.priority_keys).
        try:
            self.state_receiver.priority_keys = {
                key for key in versions
                if _physical_owner_of(key.expert_id, self.world_size, layer_index=key.layer_index) == self.composer_id
            }
        except Exception:  # noqa: BLE001 - ordering hint only
            self.state_receiver.priority_keys = set()
        # Repair keyframes mint a NEW version and advance the owner's
        # coordinator synchronously (bridge.encode_keyframe); the owner's own
        # receiver must stage them exactly as it stages every committed fold
        # artifact (see _fold_ready_owner_evidence) so its tail/active
        # bookkeeping follows the coordinator.
        bridge.owner_keyframe_sink = self.state_receiver.stage
        # Owner-side repair requests from the bridge (watermark refusal,
        # beyond-ring lag strikes) go through the one scheduling door.
        bridge.repair_request_sink = self.schedule_repair_keyframe
        # Accepted re-root identities (operator resync / higher writer term)
        # let the bridge's prepare/commit same-version fences admit exactly
        # the artifact the receiver accepted.
        bridge.reroot_check = getattr(
            self.state_receiver, "reroot_identity_matches", None
        )
        self.evidence_prepare: DeferredTransport[PreparedLocalHeadEvidence] = (
            DeferredTransport(
                "federated-relora-evidence-prepare",
                max_pending=config.max_prepare_pending,
            )
        )
        # WS-B F1 (MESH_FEDERATED_RELORA_PREREDUCE_WORKER=1): the leader's
        # spool scan + QR/SVD cohort build move onto a dedicated worker,
        # mirroring the evidence-prepare transport above. The training
        # thread only enqueues scan requests and applies completed cohort
        # results (with on-thread epoch/version revalidation before
        # shipping). Default OFF: prereduce stays fully on-thread.
        self._prereduce_worker_enabled = (
            self._prereduce_enabled
            and os.environ.get(
                "MESH_FEDERATED_RELORA_PREREDUCE_WORKER", "0"
            )
            == "1"
        )
        self.prereduce_transport: DeferredTransport[object] | None = (
            DeferredTransport(
                "federated-relora-prereduce",
                max_pending=1,
            )
            if (self._prereduce_worker_enabled and self._prereduce_leader)
            else None
        )
        # Scan-decode cache, owned by the single prereduce worker thread.
        self._prereduce_scan_cache: dict = {}
        # Built cohorts awaiting on-thread revalidation + publisher admission
        # (kept across polls when the publisher queue is momentarily full).
        self._prereduce_ready: list = []
        # Node rows handed to the evidence publisher whose member spool
        # files + build claim are retained until WAN completion (finding #5:
        # deleting them at admission let a silent expiry lose the cohort).
        # identity -> {"paths", "claim", "token", "telemetry", "cohort"}.
        self._prereduce_shipped: dict[str, dict] = {}
        # Node-level EF for pre-reduced rows (2026-08-23). Enables hq4 on the
        # node row (168 KiB -> ~43 KiB, the largest WAN lane) with
        # compensation instead of the bf16 hardcode. Env-gated so the first
        # generation can A/B it; default ON because bf16 node rows are the
        # reason the 20 Mbps target was unreachable.
        # Matrix-domain node-row EF (2026-08-23). The earlier FACTOR-space
        # design was disabled after review + simulation showed it worsened
        # the owner-applied matrix error. This is the corrected design:
        # the residual is E = G - b_q a_q kept factored at rank 2r (exact
        # for the quantiser). Simulated on ReLoRA-shaped deltas: bf16 0.2675,
        # hq4 no-EF 0.2773, hq4 + this 0.2693. Default ON. Fail-safe: the
        # first row per key ships bf16 until one consume cycle closes.
        self._prereduce_ef_enabled = (
            os.environ.get("MESH_FEDERATED_RELORA_PREREDUCE_EF", "1") == "1"
        )
        self._prereduce_ef = NodePrereduceEFStore()
        self.bridge.on_evidence_retired = self._on_evidence_retired
        # The bridge fires this on every committed state artifact.
        try:
            self.bridge.on_node_row_consumed = self._on_node_row_consumed
        except Exception:  # noqa: BLE001
            pass
        # The coordinator fires this on a ReLoRA head restart.
        try:
            self.bridge.coordinator.on_heads_restarted = self._on_heads_restarted
        except Exception:  # noqa: BLE001
            pass
        # Batch wrapper identity -> member identities, so a terminal batch
        # failure can release every member's snapshot/pending key
        # (finding #6: the publisher reports the WRAPPER id).
        self._evidence_batch_members: dict[str, tuple[str, ...]] = {}
        # Owned keys still owed a post-resume repair keyframe (finding #2).
        self._resume_keyframe_keys: list[ExpertStateKey] = []
        # EXPERT_VERSION_LOG.md genesis census (MESH_FEDERATED_RELORA_GENESIS_CENSUS):
        # armed once per process at the first mutating poll; a checkpoint
        # load marks it satisfied (the resume census covers every owned key).
        self._genesis_census_armed = False
        # Delivery fence for those keyframes: a key stays here from resume
        # until its keyframe LEAVES the publisher (poll-confirmed), and owner
        # folds for it are deferred meanwhile. Without this, a fold's patch
        # N -> N+1 can overtake the repair keyframe through the reordering
        # publisher workers, get refused into repair at a consumer still on
        # N-1 (mailbox row acked away), and the late keyframe then repairs
        # only to N -- the consumer is wedged one version behind forever.
        self._resume_keyframe_blocked: set[ExpertStateKey] = set()
        # identity -> key for keyframes handed to the publisher, so the
        # publisher completion poll can release the fence.
        self._resume_keyframe_inflight: dict[str, ExpertStateKey] = {}
        # Repair-scheduling transients (Review 51f2 r3 #5/#6), all owned by
        # the mutating poll thread: cross-thread requests land in the deque
        # and are adopted by the pump; the LATEST published identity per
        # key is the only completion allowed to release its fence; encode
        # failures back off per key instead of abandoning the repair.
        import collections as _collections

        self._repair_request_queue: "_collections.deque[ExpertStateKey]" = (
            _collections.deque()
        )
        # Cross-thread handoff guard (Review b019 round-4 H3): the transport
        # poller appends while the poll thread drains and QUERIES; deque
        # membership iterates and raises "mutated during iteration". Every
        # append/pop/query goes through this lock, with a key set for O(1)
        # dedup and membership.
        self._repair_request_lock = threading.Lock()
        self._repair_requested_keys: set[ExpertStateKey] = set()
        self._resume_keyframe_latest: dict[ExpertStateKey, str] = {}
        self._resume_keyframe_retry_after: dict[ExpertStateKey, int] = {}
        self._resume_keyframe_retries: dict[ExpertStateKey, int] = {}
        self._resume_keyframe_carry: dict[ExpertStateKey, object] = {}
        # Liveness bookkeeping (round-3 #2/#5): first-seen step per fenced
        # key and per repair-barrier key, stamped lazily on the first poll
        # that observes them. The fence orders keyframe-vs-patch and the
        # barrier quarantines wrong-base evidence -- neither may become a
        # silent liveness hostage to a dead owner.
        self._resume_keyframe_fence_since: dict[ExpertStateKey, int] = {}
        self._repair_barrier_since: dict[tuple[int, int], int] = {}
        self._repair_liveness_alerted_at = 0
        # Lineage resets (2026-09-09, start022 fence-loop postmortem): the
        # detectors below (fence TTL, re-fence, deferred repair mint,
        # wrong-base cohort streak) and the manual expert_repair control
        # all call trigger_lineage_reset -> encode_keyframe(lineage_reset)
        # -> _publish_repair_artifact; per-key cooldown; the fence lifts at
        # publisher hand-off, never on consumer confirmation.
        self._lineage_reset_last: dict[ExpertStateKey, float] = {}
        self._refence_after: dict[ExpertStateKey, int] = {}
        self._repair_deferral_counts: dict[ExpertStateKey, int] = {}
        self._wrong_base_streaks: dict[ExpertStateKey, list] = {}
        self._fence_warned: set[ExpertStateKey] = set()
        # Wrapper identity -> member identities for batched state sends
        # (round-4 #4): terminal failures report the wrapper, the pending
        # map is keyed by members.
        self._state_batch_members: dict[str, tuple[str, ...]] = {}
        # Consecutive terminal publish failures per key (round-4 #4a). Past
        # MESH_FEDERATED_RELORA_STATE_FAILURE_STREAK the owner schedules an
        # authoritative repair keyframe through the resume pump -- the
        # backbone lane has no consumer-side repair request, so a dropped
        # ordinary patch would otherwise pin its consumers in
        # repair_required forever.
        self._state_failure_streaks: dict[ExpertStateKey, int] = {}
        self._captured: dict[str, LocalHeadSnapshot] = {}
        # Eagerly constructed (Review review 7, G1): lazy worker-side init
        # raced -- two first drops could build competing deques and lose an
        # identity forever.
        from collections import deque as _deque

        self._dropped_unspoolable = _deque()
        self._prepared_uploads: dict[str, PreparedLocalHeadEvidence] = {}
        self._pending_keys: set[ExpertStateKey] = set()
        # B5 live promotion trigger (mesh/runtime/promotion_trigger.py):
        # keys frozen for a promotion window (inbound state stashed, no
        # capture), the stash itself, the highest writer term observed per
        # key (bank binding for the promotion snapshot) and the forced
        # head-reset watermark stamped per key.
        self._promotion_frozen_keys: set[ExpertStateKey] = set()
        self._promotion_stash: list[ExpertStateArtifact] = []
        self._bank_writer_terms: dict[ExpertStateKey, int] = {}
        self._promotion_restart_watermarks: dict[ExpertStateKey, int] = {}
        # When each pending key was first seen by the refresh sweep. NOT
        # serialized, deliberately: after a resume the sweep re-stamps every
        # restored key at the resume step, which is exactly the grace a
        # crash-orphaned key should get before its slot is reclaimed.
        self._pending_since: dict[ExpertStateKey, int] = {}
        # Consecutive terminal prepare failures per key (in-memory only). At
        # MESH_FEDERATED_RELORA_PREPARE_ZOMBIE_LIMIT (default 3) the key is
        # force-released from every bookkeeping structure and re-armed due:
        # a deterministically failing prepare must never keep holding a
        # pending slot, whatever put it in that state (c32allon 2026-08-08).
        self._prepare_failure_streaks: dict[ExpertStateKey, int] = {}
        self._last_activation_step: dict[ExpertStateKey, int] = {}
        self._pending_state_publish: dict[str, ExpertStateArtifact] = {}
        self._metrics: dict[str, float] = {}
        self._lag1_seen: dict[tuple, int] = {}
        self._checkpoint_draining = False
        # Set for the whole drain. Activation is the ONLY writer of
        # authoritative state into the runtimes, so freezing it -- not emptying
        # every async queue -- is what makes a checkpoint safe to serialize.
        self._activation_frozen = False
        self._checkpoint_latched = False
        self._poll_step_highwater = 0
        self._last_age_pause_step = -1
        self._reported_state_errors: set = set()  # reasons and (key, reason) pairs
        self._stale_alarm_next = 0.0
        self._drain_started_at: float | None = None
        # Coherent fence release (c32allon 2026-08-08): when the bridge
        # fences off a cross-generation checkpoint it clears ITS snapshot
        # store, and every controller-side bookkeeping entry referencing
        # those snapshots becomes a zombie that pins capture headroom until
        # the pending cap wedges the evidence pipeline. Drop them together.
        _add_fence_listener = getattr(bridge, "add_fence_listener", None)
        if _add_fence_listener is not None:
            _add_fence_listener(self._on_bridge_fence)

    def receive_evidence(
        self,
        _worker_id: int,
        artifact: FederatedHeadEvidence,
        *,
        ownership_context=None,
    ) -> EvidenceDisposition | Mapping[str, object]:
        from mesh.runtime.active_assignment import active_assignment
        from mesh.runtime.owner_assignment import BlockAssignment
        from mesh.wire.status import DynError, DynStatus

        placement = active_assignment()
        if isinstance(placement, BlockAssignment):
            if ownership_context is None:
                resolver = getattr(self, "_legacy_expert_ownership_context", None)
                if callable(resolver):
                    ownership_context = resolver(artifact, placement)
            disposition = placement.validate_evidence_route(
                layer_index=artifact.manifest.key.layer_index,
                expert_id=artifact.manifest.key.expert_id,
                composer_id=self.composer_id, context=ownership_context)
            if disposition == "dropped":
                return EvidenceDisposition.DROPPED
            guard = getattr(self, "block_evidence_guard", None)
            if guard is None or guard(artifact, ownership_context, placement) is not True:
                raise DynError(DynStatus.REFUSED_AUTH, "committed block evidence authorization required")
        lane = getattr(self, "restart_drain_lane", None)
        if lane is not None:
            if artifact.manifest.run_id != self.bridge.run_id or artifact.manifest.membership_epoch != self.bridge.membership_epoch:
                raise ValueError("retiring evidence belongs to a different run/epoch")
            terminal = lane.receive_retiring(artifact)
            if terminal is not None and terminal != "intake":
                return EvidenceDisposition(terminal)
        else:
            terminal = None
        if self._drain_intake_closed():
            self._metrics["evidence_refused_draining"] = (
                self._metrics.get("evidence_refused_draining", 0.0) + 1.0
            )
            return EvidenceDisposition.DRAINING
        if terminal is None and int(getattr(getattr(artifact, "manifest", None), "retiring_epoch", -1)) >= 0:
            # An identified final of a head this box holds no record for
            # (process restart after the terminal record, a joiner, lane
            # OFF): dead-head work, never ordinary intake. 'duplicate' is
            # the inert answer: the sender evicts it, nothing is replayed.
            self._metrics["evidence_refused_retiring"] = (
                self._metrics.get("evidence_refused_retiring", 0.0) + 1.0
            )
            return EvidenceDisposition.DUPLICATE
        from mesh.runtime.fold_cadence import policy_state
        policy = policy_state(getattr(getattr(self, "bridge", None), "coordinator", None))
        response = None
        if policy is not None:
            if artifact.manifest.run_id != self.bridge.run_id or artifact.manifest.membership_epoch != self.bridge.membership_epoch:
                raise ValueError("fold policy evidence belongs to a different run/epoch")
            response = policy.owner_response(getattr(artifact.manifest, "fold_policy_version", 0),
                                             self.bridge.coordinator.fold_clock_tokens(),
                                             capture_tokens=artifact.manifest.fleet_capture_tokens)
            response.update(run_id=self.bridge.run_id, membership_epoch=self.bridge.membership_epoch,
                            expert_id=artifact.manifest.key.expert_id,
                            layer_index=artifact.manifest.key.layer_index)
            if response["status"] != "accepted":
                self._metrics["fold_policy_mismatch"] = self._metrics.get("fold_policy_mismatch", 0) + 1
                return response
            rt = self.bridge._runtime_for(artifact.manifest.key)[2]
            if artifact.manifest.fold_window_index < 0:
                raise ValueError("fleet fold evidence has no window stamp; mixed step/fleet-clock lanes are unsupported")
            from mesh.runtime.fold_cadence import fleet_clock, stage_schedule
            clock = fleet_clock(rt)
            duration = stage_schedule(rt.config, rt.cadence_accum_now)["window_tokens"]
            manifest = artifact.manifest
            phase = clock.phase(manifest.key.expert_id, rt.config, layer_ordinal=rt.layer_ordinal)
            # Use the immutable policy history returned by acceptance. The
            # training thread may have observed activation but not installed
            # its origin yet; old rounds also retain their original grid.
            accepted_policy = next(p for p in response["fold_cadence"]["policies"]
                                   if p["policy_version"] == manifest.fold_policy_version)
            expected_origin = accepted_policy["activate_at_tokens"] + phase * manifest.fold_window_tokens // clock.phase_modulus
            if manifest.fold_window_origin != expected_origin:
                raise ValueError("fleet fold evidence phase origin differs from the owner's sealed grid")
            if clock.observed and abs(artifact.manifest.fleet_capture_tokens - clock.tokens) > duration:
                count = self._metrics.get("fold_clock_skew_packets", 0) + 1
                self._metrics["fold_clock_skew_packets"] = count
                if count == 1 or count % 100 == 0:
                    _safe_print(f"fold_clock_DRIFT owner_tokens={clock.tokens} capture_tokens={artifact.manifest.fleet_capture_tokens} "
                          f"tolerance_tokens={duration} window_index={artifact.manifest.fold_window_index} "
                          "check authority reachability or packet backlog", flush=True)
        recovery_states = getattr(self, "_key_recovery_states", {})
        recovery = recovery_states.get(artifact.manifest.key) if recovery_states else None
        if recovery is not None and recovery.state == "QUARANTINED" and (
            recovery.activation < 0 or int(artifact.manifest.base_version) != recovery.activation
        ):
            self._metrics["quarantine_evidence_fenced"] = self._metrics.get("quarantine_evidence_fenced", 0.) + 1
            return EvidenceDisposition.DUPLICATE
        _ug = getattr(self, "update_guards", None)
        if _ug is not None and not _ug.check_intake(artifact, authenticated_identity=getattr(artifact, "_guard_authenticated_identity", None)).ok:
            self._metrics["guard_evidence_rejected"] = self._metrics.get("guard_evidence_rejected", 0.) + 1
            return EvidenceDisposition.DUPLICATE
        accepted = self.evidence_inbox.offer(artifact)
        if accepted and hasattr(self, "_key_evidence"):
            self._key_evidence(artifact.manifest)
        # ae90 postmortem instrumentation: the evidence RX seam was fully
        # dark -- relay mail delivered+acked while owners sat at nodes=1/4
        # for hours with no trainer-side story. Census every 200 offers:
        # local vs remote source composers and the base_version spread
        # (available() buckets by (key, base_version); a version split
        # between local and remote rows makes quorum unreachable while
        # every delivery "works").
        try:
            _rx = getattr(self, "_evidence_rx_census", None)
            if _rx is None:
                _rx = self._evidence_rx_census = {
                    "n": 0, "local": 0, "remote": 0, "vers": set(),
                    "remote_cids": set(),
                }
            _rx["n"] += 1
            _src = int(artifact.manifest.composer_id)
            _span = max(1, int(os.environ.get(
                "MESH_FEDERATED_RELORA_NODE_SPAN", "8"
            )))
            if _src // _span == int(self.composer_id) // _span:
                _rx["local"] += 1
            else:
                _rx["remote"] += 1
                _rx["remote_cids"].add(_src)
                _rx["remote_acc"] = _rx.get("remote_acc", 0) + (
                    1 if accepted else 0
                )
            _rx["vers"].add(int(getattr(
                artifact.manifest, "base_version", -1
            )))
            if _rx["n"] % 200 == 0:
                _safe_print(
                    "evidence_rx_census "
                    f"n={_rx['n']} local={_rx['local']} "
                    f"remote={_rx['remote']} "
                    f"remote_accepted={_rx.get('remote_acc', 0)} "
                    f"remote_cids={sorted(_rx['remote_cids'])[:8]} "
                    f"base_versions={sorted(_rx['vers'])[:8]}",
                    flush=True,
                )
                _rx["vers"].clear()
        except Exception:  # noqa: BLE001 - census only
            pass
        # Passive fleet-step observation: every peer artifact stamps the
        # sender's training step. This is the skew governor's signal -- the
        # p2p clock topic proved undeliverable across NAT'd boxes
        # (2026-08-08), while evidence flows continuously by construction.
        # Stamped only AFTER the inbox validated run/epoch identity (a
        # foreign-generation artifact raises there and must not skew
        # pacing), and a lower step is accepted once the stored entry has
        # gone stale for a short window -- an abandoned pre-rollback future
        # step must not blind the governor to fresh post-rollback
        # observations (Review consolidated finding #17).
        manifest = artifact.manifest
        node_span = max(1, int(os.environ.get(
            "MESH_FEDERATED_RELORA_NODE_SPAN", "8"
        )))
        self._note_peer_step(
            int(manifest.composer_id) // node_span,
            int(manifest.source_step),
            int(getattr(manifest, "source_wall_ms", 0) or 0),
        )
        if not accepted:
            # Exact idempotency-key AND content match -- dedup, not loss
            # (every other rejection raises). Still counted: an unexplained
            # rise means the publish retry path is duplicating work.
            self._metrics["evidence_duplicate_offers"] = (
                self._metrics.get("evidence_duplicate_offers", 0.0) + 1.0
            )
            if isinstance(response, dict):
                response = dict(response)
                response["admitted"] = False
        return response if response is not None else (EvidenceDisposition.ADMITTED if accepted else EvidenceDisposition.DUPLICATE)

    def owns_evidence_key(self, key: ExpertStateKey) -> bool:
        """Return True iff this composer currently owns ``key`` for folding/publishing."""
        locs = getattr(self.bridge, "_locations", None)
        if locs is not None and key not in locs:
            return False
        try:
            item_owner = _physical_owner_of(
                int(key.expert_id),
                int(self.world_size),
                layer_index=int(key.layer_index),
            )
        except Exception:  # noqa: BLE001
            return False
        return int(item_owner) == int(self.composer_id)

    def _attached_expert_mesh(self):
        mesh = getattr(self, "_expert_mesh", None)
        if mesh is not None:
            return mesh
        send = getattr(self, "_send_state_raw", None)
        owner_obj = getattr(send, "__self__", None)
        if owner_obj is None:
            return None
        if hasattr(owner_obj, "evidence_received_watermark") and hasattr(owner_obj, "release_evidence_ack"):
            return owner_obj
        inner = getattr(owner_obj, "mesh", None)
        if inner is not None and hasattr(inner, "evidence_received_watermark"):
            return inner
        return None

    def _evidence_intake_watermark(self) -> int | None:
        mesh = self._attached_expert_mesh()
        if mesh is None:
            return None
        fn = getattr(mesh, "evidence_received_watermark", None)
        if not callable(fn):
            return None
        try:
            return int(fn())
        except Exception:  # noqa: BLE001
            return None

    # A fold that took its rows out of the inbox holds them until its publish
    # releases them by exact identity.  This bound only ends the hold of a
    # fold that was abandoned without releasing or restoring its rows.
    _ACK_INFLIGHT_MAX_S = 1800.0

    def _mark_evidence_ack_inflight(self, idempotency_keys) -> None:
        marks = getattr(self, "_ack_inflight", None)
        if marks is None:
            marks = self._ack_inflight = {}
        now = time.monotonic()
        for ik in idempotency_keys:
            marks[str(ik)] = now

    def evidence_ack_held_keys(self) -> frozenset[str]:
        """Identities of evidence rows whose mailbox acknowledgement must wait:
        rows still in the inbox and rows inside a fold that has not published."""
        inbox = self.evidence_inbox
        with inbox._lock:
            held = set(inbox.held_idempotency_keys())
            marks = getattr(self, "_ack_inflight", None)
            if marks:
                cutoff = time.monotonic() - float(self._ACK_INFLIGHT_MAX_S)
                expired = [ik for ik, t in marks.items() if t < cutoff]
                for ik in expired:
                    marks.pop(ik, None)
                if expired:
                    self._metrics["deferred_ack_inflight_expired"] = (
                        self._metrics.get("deferred_ack_inflight_expired", 0.0) + float(len(expired))
                    )
                held.update(marks.keys())
        return frozenset(held)

    def forget_evidence_ack_inflight(self, still_pending) -> None:
        """Drop fold marks for rows the mesh no longer tracks as pending."""
        marks = getattr(self, "_ack_inflight", None)
        if not marks:
            return
        keep = set(still_pending)
        for ik in [ik for ik in marks if ik not in keep]:
            marks.pop(ik, None)

    def reconcile_deferred_evidence_acks(self) -> int:
        """Release pending mailbox rows this owner no longer holds anywhere.

        Called on the fold thread between folds, so no fold is between taking
        its rows and marking them.  A row that is neither in the inbox nor in
        an unpublished fold was dropped by a rule (replaced by a newer row from
        the same contributor, out of the version window, retired) and can
        never be folded here: keeping it pending would pin the owner's
        acknowledgement for the whole mailbox.
        """
        mesh = self._attached_expert_mesh()
        if mesh is None or not getattr(mesh, "_defer_evidence_ack", False):
            return 0
        fn = getattr(mesh, "reconcile_deferred_evidence_acks", None)
        if not callable(fn):
            return 0
        now = time.monotonic()
        if now - float(getattr(self, "_ack_reconcile_at", 0.0)) < 0.25:
            return 0
        self._ack_reconcile_at = now
        try:
            released = int(fn())
        except Exception:  # noqa: BLE001 - never break the fold loop
            return 0
        if released:
            self._metrics["deferred_ack_released_not_held"] = (
                self._metrics.get("deferred_ack_released_not_held", 0.0) + float(released)
            )
        return released

    def _release_deferred_evidence_acks(
        self,
        key: ExpertStateKey,
        *,
        artifacts=None,
        through_base_version: int | None = None,
    ) -> None:
        mesh = self._attached_expert_mesh()
        if mesh is None or not getattr(mesh, "_defer_evidence_ack", False):
            return
        rel = getattr(mesh, "release_evidence_ack", None)
        if not callable(rel):
            return
        try:
            if artifacts is not None:
                idems = frozenset(
                    str(a.manifest.idempotency_key)
                    for a in artifacts
                    if a is not None and getattr(getattr(a, "manifest", None), "idempotency_key", None)
                )
                if idems:
                    rel(key.wire_key, idempotency_keys=idems)
            elif through_base_version is not None:
                rel(key.wire_key, through_base_version=int(through_base_version))
        except Exception:  # noqa: BLE001
            pass

    def receive_fold_policy_response(self, response) -> None:
        """Transport threads stage only CPU policy state; training applies it."""
        from mesh.runtime.fold_cadence import policy_state
        state = policy_state(self.bridge.coordinator)
        if state is None:
            return
        if isinstance(response, (list, tuple)):
            for item in response:
                self.receive_fold_policy_response(item)
        elif isinstance(response, dict):
            if response.get("run_id", self.bridge.run_id) != self.bridge.run_id:
                raise ValueError("fold policy response belongs to a different run")
            if response.get("membership_epoch", self.bridge.membership_epoch) != self.bridge.membership_epoch:
                raise ValueError("fold policy response belongs to a different epoch")
            if "fold_cadence" in response:
                state.adopt_owner(response)
                self.persist_fold_policy()
            for name in ("receipt", "results", "receipts"):
                if name in response:
                    self.receive_fold_policy_response(response[name])

    def persist_fold_policy(self) -> None:
        from mesh.runtime.fold_cadence import policy_state
        state = policy_state(self.bridge.coordinator)
        path = getattr(self, "fold_policy_state_path", None)
        if state is not None and path is not None:
            durable = state.state_dict()
            rt = self.bridge.coordinator.runtimes[0]
            signature = (repr(durable), getattr(rt, "cadence_accum_now", 0))
            if getattr(self, "_fold_policy_persisted", None) == signature:
                return
            from dataclasses import asdict
            from mesh.runtime.fold_cadence import write_runtime_state
            write_runtime_state(path, {"run_id": self.bridge.run_id, "fold_cadence": durable,
                                      "config": asdict(rt.config), "accum": getattr(rt, "cadence_accum_now", 0),
                                      "fleet_tokens": self.bridge.coordinator.fold_clock_tokens(),
                                      "publish_deadline_steps": int(os.environ.get("MESH_FEDERATED_RELORA_PUBLISH_DEADLINE_STEPS", "256")),
                                      "reanchor_lag": _reanchor_lag_limit()})
            self._fold_policy_persisted = signature

    def configure_fold_policy(self, entry, step: int) -> None:
        from mesh.runtime.fold_cadence import policy_state
        state = policy_state(self.bridge.coordinator)
        if state is None:
            raise ValueError("fold_cadence live control requires a sealed token reference")
        rt = self.bridge.coordinator.runtimes[0]
        from dataclasses import replace
        from mesh.runtime.fold_cadence import stage_schedule
        proposed = replace(rt.config, fold_every_tokens=entry["fold_every_tokens"], fold_min_steps=entry["min_steps"],
                           fold_every=max(1, round(entry["fold_every_tokens"] / rt.config.tokens_per_step_ref)))
        deadline = int(os.environ.get("MESH_FEDERATED_RELORA_PUBLISH_DEADLINE_STEPS", "256"))
        for accum in (rt.config.cadence_stage_counts or (rt.config.cadence_accum_ref,)):
            schedule = stage_schedule(proposed, accum)
            lag = schedule["reanchor_versions"] or _reanchor_lag_limit()
            if deadline < 2 * lag * schedule["cadence_steps"]:
                raise ValueError(f"fold_cadence publish deadline {deadline} too short at accum {accum}")
        state.stage(entry, rt.config, getattr(rt, "cadence_accum_now", 0) or rt.config.cadence_accum_ref)
        self.persist_fold_policy()

    def advance_fold_policy(self, step: int) -> None:
        from mesh.runtime.fold_cadence import policy_version, policy_state
        coord = self.bridge.coordinator
        previous = getattr(self, "_fold_policy_applied_version", 0)
        state = policy_state(coord)
        if state is not None:
            step = coord.fold_clock_tokens()
        ready = state is None or state.ready(step)
        if ready and not getattr(self, "_fold_policy_ready", True):
            coord._fold_policy_applied = None  # delayed commit rejoins the common grid
        self._fold_policy_ready = ready
        coord.fold_policy_tokens = step
        coord.apply_fold_policy(step)
        active = policy_version(coord)
        self._fold_policy_applied_version = active
        if active != previous:
            # Valid pre-activation captures remain deliverable to unfinished
            # rounds (or carry within their epoch). Only late, stale-policy
            # captures release their gates for recapture on the new grid.
            for key, captured in tuple(self._captured.items()):
                members = captured if isinstance(captured, tuple) else (captured,)
                if any(not state.accepts_capture(snap.fold_policy_version, snap.fleet_capture_tokens) for snap in members):
                    self._captured.pop(key)
                    for snap in members:
                        self.bridge.discard_local_snapshot(snap)
                        _release_pending_gate_if_last_for(self, snap.key)
            for identity, prepared in tuple(self._prepared_uploads.items()):
                if not state.accepts_capture(prepared.snapshot.fold_policy_version, prepared.snapshot.fleet_capture_tokens):
                    _drop_prepared_upload_for(self, identity)
            self.persist_fold_policy()

    def fold_policy_ready(self, step: int) -> bool:
        from mesh.runtime.fold_cadence import policy_state
        state = policy_state(getattr(getattr(self, "bridge", None), "coordinator", None))
        return state is None or state.ready(self.bridge.coordinator.fold_clock_tokens())

    def quorum_policy_banner(self) -> str:
        """Effective v2 fold-quorum rule, for the startup banner."""
        policy = relora_quorum_policy_name()
        node_span = max(
            1,
            int(os.environ.get("MESH_FEDERATED_RELORA_NODE_SPAN", "8") or 8),
        )
        owners = int(owner_modulus(self.world_size))
        owner_nodes = int(owner_node_count(self.world_size, node_span))
        if policy == QUORUM_POLICY_OWNER_COVERAGE:
            return (
                f"{policy}(owners={owners}/{self.world_size} on "
                f"{owner_nodes} nodes; every present owner row on a live "
                "owner node must admit; learners optional, never block)"
            )
        return (
            f"{policy}(every contributor present at trigger must admit; "
            f"world={self.world_size} owners={owners})"
        )

    def _note_learner_forks(
        self, key: ExpertStateKey, required_participants: frozenset[int]
    ) -> None:
        """Repair ladder for OPTIONAL rows rejected as wrong-base.

        Under owner_coverage a learner whose bank forked never aborts a
        fold, so the abort-side self-heal counter never sees it. Its
        primary repair is consumer-side: the fold's patch fails its base
        checksum at the receiver, which pins the key in _repair_required
        and requests a keyframe from this owner (federated_relora_px
        _drain_state). This ladder is the owner-side fallback: after
        MESH_FEDERATED_RELORA_LEARNER_FORK_STRIKES (default 3) successful
        folds that rejected a non-required sender for this key, queue a
        repair keyframe through the same FENCED path every repair uses:
        the fence orders the keyframe ahead of later patches (an unfenced
        frame let a patch overtake it and strand a behind-learner one
        version back -- Review r2 #4b) and keeps the mint guard from
        deferring it behind a stream of fresh folds (r2 #4a). The fence is
        bounded: it lifts when the keyframe leaves the publisher
        (priority 1e6) or at KEYFRAME_FENCE_TTL_STEPS.
        """
        rejected = getattr(
            self.bridge, "last_checksum_rejected_participants", None
        )
        if not rejected:
            return
        optional = {int(c) for c in rejected} - set(required_participants)
        if not optional:
            return
        self._metrics["learner_wrong_base_rejects"] = (
            self._metrics.get("learner_wrong_base_rejects", 0.0)
            + float(len(optional))
        )
        counts = getattr(self, "_learner_fork_counts", None)
        if counts is None:
            counts = self._learner_fork_counts = {}
        counts[key] = counts.get(key, 0) + 1
        strikes = int(
            os.environ.get("MESH_FEDERATED_RELORA_LEARNER_FORK_STRIKES", "3")
            or 3
        )
        if (
            os.environ.get("MESH_FEDERATED_RELORA_KEYFRAME_SELF_HEAL", "0")
            != "1"
            or counts[key] < max(1, strikes)
        ):
            return
        counts[key] = 0
        # DEFERRED, not queued here (Review 51f2 r3 #5): this call runs on
        # the success path, BEFORE the fold's own patch P(v+1) is enqueued.
        # A keyframe queued now is minted at v+2 with priority 1e6 and can
        # overtake P(v+1) on the wire -- a remote that installs K(v+2)
        # first then refuses the late patch, drops back into repair and
        # loses the patch's ACK vector. The pump below queues (and fences)
        # the repair only once no state artifact for this key is still
        # queued, in flight or awaiting delivery confirmation.
        due = getattr(self, "_learner_repair_due", None)
        if due is None:
            due = self._learner_repair_due = set()
        if key not in due:
            due.add(key)
            # Fence NOW, queue later (Review 51f2 r4 #3): with the key still
            # foldable, every poll could enqueue another same-key patch and
            # keep "outstanding" true forever, starving the repair. The
            # fence stops new folds; the already-enqueued patch drains; the
            # pump then queues the keyframe behind it. Bounded by the fence
            # TTL like every other repair fence.
            self._resume_keyframe_blocked.add(key)
            self._learner_repair_optional = getattr(
                self, "_learner_repair_optional", {}
            )
            self._learner_repair_optional[key] = sorted(optional)
            _safe_print(
                "[keyframe-self-heal] repair keyframe DUE for "
                f"{key.wire_key} after {strikes} folds rejecting wrong-base "
                f"rows from optional senders {sorted(optional)}; queued "
                "once this key's pending patch has left the publisher",
                flush=True,
            )

    def _state_publish_outstanding(self, key: ExpertStateKey) -> bool:
        """Whether any state artifact for ``key`` has not finished publishing."""

        def _names(candidate) -> bool:
            artifact = getattr(candidate, "artifact", candidate)
            manifest = getattr(artifact, "manifest", None)
            if manifest is not None and getattr(manifest, "key", None) == key:
                return True
            # A state BATCH exposes only its first member's key on the
            # wrapper manifest; walk the members (Review 51f2 r4 #4).
            for member in getattr(artifact, "items", ()) or ():
                member_manifest = getattr(member, "manifest", None)
                if (
                    member_manifest is not None
                    and getattr(member_manifest, "key", None) == key
                ):
                    return True
            return False

        for artifact in list(self._pending_state_publish.values()):
            if _names(artifact):
                return True
        for entry in list(getattr(self, "_state_batch_buffer", ())):
            if _names(entry[0] if isinstance(entry, tuple) else entry):
                return True
        for entry in list((getattr(self, "_publish_retries", None) or {}).values()):   # r33 round 12
            if _names(entry.get("artifact")):
                return True
        for entry in list(getattr(self, "_orphaned_artifacts", None) or ()):
            if _names(entry[0]):
                return True
        publisher = getattr(self, "state_publisher", None)
        for item in list(getattr(publisher, "_queue", ()) or ()):
            if _names(item):
                return True
        for item in list((getattr(publisher, "_inflight", {}) or {}).values()):
            if _names(item):
                return True
        return False

    def _pump_learner_repairs(self) -> None:
        """Queue due optional-sender repairs whose triggering patch is out."""
        due = getattr(self, "_learner_repair_due", None)
        if not due:
            return
        for key in list(due):
            if self._state_publish_outstanding(key):
                continue
            due.discard(key)
            outcome = self._fence_queued_repair(key)
            self._metrics["learner_fork_keyframes"] = (
                self._metrics.get("learner_fork_keyframes", 0.0) + 1.0
            )
            optional = getattr(self, "_learner_repair_optional", {}).pop(
                key, []
            )
            _safe_print(
                "[keyframe-self-heal] scheduling repair keyframe for "
                f"{key.wire_key} (optional senders {optional} forked; "
                f"{outcome})",
                flush=True,
            )

    def _live_evidence_nodes(self, completed_step: int) -> set[int]:
        """Nodes that have published evidence or heartbeats recently.

        A live node missing from this key's cohort is a straggler, not a
        corpse. Folding without them is how lag-1 QUALITY-LOSS fires.
        """
        if any(
            rt.config.fold_every_tokens for rt in self.bridge.coordinator.runtimes
        ):
            # Sender stamps already reject out-of-order packets and clamp
            # future clocks. Local step distance says nothing about liveness
            # when boxes train at different rates. All consumers use this
            # same bounded wall-clock view, including stale-evidence repair.
            horizon = float(os.environ.get(
                "MESH_FEDERATED_RELORA_LIVE_STALE_SECONDS", "120"
            ) or 120)
            if not math.isfinite(horizon) or horizon <= 0:
                raise ValueError("LIVE_STALE_SECONDS must be finite and positive")
            return set(self.peer_fleet_steps(
                fresh_s=horizon, rows=self.peer_step_rows()
            ))
        stale = int(
            os.environ.get("MESH_FEDERATED_RELORA_LIVE_STALE_STEPS", "64")
            or 64
        )
        live: set[int] = set()
        for node, rec in getattr(self, "_peer_source_steps", {}).items():
            try:
                last_step = int(rec[0])
            except (TypeError, ValueError, IndexError):
                continue
            if int(completed_step) - last_step <= stale:
                live.add(int(node))
        return live

    def _note_peer_step(
        self, peer_node: int, step: int, stamp_ms: int
    ) -> None:
        """Stamp one fleet-step observation into the governor's store.

        ONE store, two feeders: evidence artifacts (the original passive
        signal) and step heartbeats (fix D -- evidence first publishes at
        ~fold_start+fold_every ~= step 130, so the governor was BLIND for
        the whole early window; gen-14 measured a 69-step spread at step
        ~170 with governor=10 configured, and the fast box gridlocked at
        236 on rounds minted 15+ boundaries ahead). Identical stamp-ordered
        semantics for both: sender-encode-time clock (atlas-f phantom-skew
        fix), future-clamp, rate learning, and the legacy unstamped
        arrival-time fallback.
        """
        try:
            peer_steps = self._peer_source_steps
        except AttributeError:
            peer_steps = self._peer_source_steps = {}
        now = time.time()
        step = int(step)
        stamp_ms = int(stamp_ms or 0)
        previous = peer_steps.get(peer_node, (0, 0.0))
        if stamp_ms > 0:
            # Transport-delay-immune clock (atlas-f phantom-skew fix): the
            # observation is timed by the SENDER's encode stamp, so relay
            # backlog ages the observation into "no fresh view" instead of
            # faking "peer is behind". Updates are STAMP-ordered -- a
            # post-rollback lower step carries a newer stamp and lands
            # immediately (no 30 s arrival-staleness overwrite window), and
            # a delayed older publish can never regress a fresher one.
            stamp = min(stamp_ms / 1000.0, now)  # future-clamp: clock skew
            previous_stamp = float(previous[1])
            if stamp > previous_stamp:
                previous_rate = (
                    float(previous[2]) if len(previous) > 2 else 0.0
                )
                if previous_stamp > 0.0 and step > int(previous[0]):
                    rate = (step - int(previous[0])) / (
                        stamp - previous_stamp
                    )
                    # Clamp: a step rate outside (0, 10]/s is bookkeeping
                    # noise (rollback, duplicate flush), not pace.
                    rate = min(max(rate, 0.0), 10.0)
                else:
                    rate = previous_rate
                peer_steps[peer_node] = (step, stamp, rate)
        elif step >= previous[0] or (now - float(previous[1])) >= 30.0:
            # Legacy unstamped sender: arrival-time semantics, unchanged.
            peer_steps[peer_node] = (step, now)

    def observe_peer_step(
        self, *, node: int, step: int, stamp_ms: int = 0
    ) -> None:
        """Public heartbeat intake (fix D): the transport's mailbox poller
        feeds (node, step, stamp) rows here from step 0, no evidence
        required. Fail-open semantics are the store's own: entries age out
        of peer_fleet_steps on freshness, a missing heartbeat never stalls
        anyone."""
        self._note_peer_step(int(node), int(step), int(stamp_ms or 0))

    def peer_step_rows(self) -> dict[int, tuple]:
        """One consistent snapshot of the stamped peer-step table (shallow
        copy; atomic under the GIL) for callers that must derive several
        views from the SAME rows -- the governor's fresh / recent /
        last-known / estimate views (51f1 Review r3: two separate reads let
        a row landing in between mis-classify one step). Pass it back as
        ``rows=`` to peer_fleet_steps / peer_fleet_step_estimates."""
        try:
            return dict(self._peer_source_steps)
        except AttributeError:
            return {}

    def peer_fleet_steps(
        self, *, fresh_s: float = 120.0, rows=None
    ) -> dict[int, int]:
        """Latest observed training step per peer NODE, from evidence stamps.

        Only entries observed within `fresh_s` count: a dead box must fall
        out of the governor's view (its absence is the supervisor's problem,
        not pacing's). ``rows``: an explicit peer_step_rows() snapshot
        (default: the live table). Malformed rows (None step/stamp) are
        absent, never a raise into the trainer's fail-open.
        """
        if rows is None:
            try:
                rows = self._peer_source_steps
            except AttributeError:
                return {}
        cutoff = time.time() - float(fresh_s)
        steps: dict[int, int] = {}
        for node, entry in rows.items():
            try:
                if float(entry[1]) >= cutoff:
                    steps[node] = int(entry[0])
            except (TypeError, ValueError, IndexError):
                continue
        return steps

    def peer_fleet_step_estimates(
        self,
        *,
        max_age_s: float = 600.0,
        extrapolation_cap_s: float = 60.0,
        rows=None,
    ) -> dict[int, int]:
        """First-order NOW-estimates per peer node from stamped observations.

        ``last_step + elapsed x observed_rate`` (rate learned between the
        last two stamp-ordered observations, elapsed capped) -- for the
        governor's absolute-ceiling branch, where comparing the local step
        against a peer's LAST REPORT inflates the gap by exactly the
        transport backlog the fleet clock exists to ignore. Unstamped
        (legacy) entries extrapolate with rate 0, i.e. their raw step.
        ``rows``: an explicit peer_step_rows() snapshot (default: the live
        table); malformed rows are absent, never a raise.
        """
        if rows is None:
            try:
                rows = self._peer_source_steps
            except AttributeError:
                return {}
        now = time.time()
        cutoff = now - float(max_age_s)
        estimates: dict[int, int] = {}
        for node, entry in rows.items():
            try:
                stamp = float(entry[1])
                if stamp < cutoff:
                    continue
                rate = float(entry[2]) if len(entry) > 2 else 0.0
                elapsed = min(
                    max(now - stamp, 0.0), float(extrapolation_cap_s)
                )
                estimates[node] = int(entry[0]) + int(elapsed * rate)
            except (TypeError, ValueError, IndexError):
                continue
        return estimates

    def set_owner_assignment(self, record) -> None:
        """Install the ACTIVE owner assignment as this process's routing
        truth (B5). Called by the trainer when it fetches/activates an
        assignment; every ROUTING/OWNERSHIP site in this module resolves
        through the process registry, so the flip is atomic for all of
        them. Validates the record against this controller's launch
        identity — an assignment digested under a different modulus would
        remap every expert."""
        from mesh.runtime.active_assignment import install_active_assignment
        from mesh.runtime.owner_assignment import BlockAssignment

        if record is None:
            return
        if isinstance(record, BlockAssignment):
            if getattr(self, "_pending_owner_folds", {}):
                from mesh.wire.status import DynError, DynStatus
                raise DynError(DynStatus.REFUSED_STATE, "settle pending owner folds before installing block placement")
            install_active_assignment(record)
            self._metrics["owner_assignment_revision"] = float(record.revision)
            return
        if int(record.owner_modulus) != owner_modulus(self.world_size):
            raise ValueError(
                f"assignment owner_modulus {record.owner_modulus} != launch "
                f"modulus {owner_modulus(self.world_size)}"
            )
        install_active_assignment(record)
        self._metrics["owner_assignment_revision"] = float(record.revision)

    # ---- B5 live promotion trigger seams --------------------------------

    @property
    def promotion_frozen_keys(self) -> frozenset:
        return frozenset(self._promotion_frozen_keys)

    def freeze_promotion_keys(self, keys) -> int:
        """Step-1 local freeze for a promotion window: no capture for
        ``keys`` and inbound state for them is stashed (not applied, not
        dropped) until ``unfreeze_promotion_keys``. Idempotent."""
        before = len(self._promotion_frozen_keys)
        for key in keys:
            self._promotion_frozen_keys.add(key)
        return len(self._promotion_frozen_keys) - before

    def unfreeze_promotion_keys(self) -> int:
        """Lift the promotion freeze and replay the stash through
        ``receive_state`` (old-term frames die at the writer-term fence
        once the new assignment is installed). Returns frames replayed."""
        self._promotion_frozen_keys.clear()
        stash, self._promotion_stash = self._promotion_stash, []
        replayed = 0
        for artifact in stash:
            try:
                self.receive_state(artifact)
            except Exception as exc:  # noqa: BLE001 - one bad frame must not strand the rest
                self._metrics["state_promotion_replay_errors"] = (
                    self._metrics.get("state_promotion_replay_errors", 0.0) + 1.0
                )
                _safe_print(
                    "promotion_stash_replay_ERROR="
                    f"{{'key': '{artifact.manifest.key.wire_key}', "
                    f"'error': '{repr(exc)[:160]}'}}",
                    flush=True,
                )
                continue
            replayed += 1
        return replayed

    def bank_writer_term(self, key) -> int:
        """Highest writer term observed on inbound state for ``key`` (0 in
        the identity era). The promotion snapshot binds the resident bank
        tuple to it."""
        return int(self._bank_writer_terms.get(key, 0))

    def reset_promotion_key_state(self, keys, *, watermark: int) -> frozenset:
        """Controller half of the forced head-generation reset (promotion
        REQUIRED_RESET_DOMAINS): drop captured snapshots, prepared evidence
        (with its matrix-domain residuals), refusal/repair state and every
        queued inbound evidence row for ``keys``; stamp the reset
        watermark. Returns the domains this cleared."""
        cleared = set()
        for key in keys:
            self._pending_keys.discard(key)
            self._captured.pop(key, None)
            cleared.add("snapshots")
            for identity in [
                ident
                for ident, prepared in self._prepared_uploads.items()
                if getattr(prepared, "key", None) == key
            ]:
                self._prepared_uploads.pop(identity, None)
            cleared.add("prepared_evidence")
            cleared.add("residuals")
            self._resume_keyframe_blocked.discard(key)
            due = getattr(self, "_learner_repair_due", None)
            if due is not None:
                due.discard(key)
            optional = getattr(self, "_learner_repair_optional", None)
            if optional is not None:
                optional.pop(key, None)
            cleared.add("refusal_state")
            try:
                self.evidence_inbox.purge_key(key, max_base_version=1 << 62)
                self._release_deferred_evidence_acks(key, through_base_version=1 << 62)
            except Exception as exc:  # noqa: BLE001 - surface, never strand the reset
                self._metrics["evidence_purge_failures"] = self._metrics.get("evidence_purge_failures", 0.0) + 1.0
                _safe_print(f"EVIDENCE_PURGE_FAILED key={key.wire_key}: {exc!r} (contained)", flush=True)
            self._promotion_restart_watermarks[key] = int(watermark)
        return frozenset(cleared)

    def purge_evidence_for_keys(self, keys) -> int:
        """Drop queued inbound evidence for ``keys`` (holder demotion)."""
        removed = 0
        for key in keys:
            removed += int(
                self.evidence_inbox.purge_key(key, max_base_version=1 << 62)
            )
            self._release_deferred_evidence_acks(key, through_base_version=1 << 62)
        return removed

    def publish_promotion_keyframe(self, artifact, *, completed_step: int) -> None:
        """Publish one promotion keyframe (bridge.encode_promotion_keyframe)
        through the authoritative state lane and self-stage it into this
        owner's receiver exactly like a fold artifact / repair keyframe.
        A queue refusal is fatal (the frame is the only copy of that
        version until the escrowed replica is re-published)."""
        identity = artifact.manifest.idempotency_key
        _fatal = False
        try:
            accepted = self.state_publisher.enqueue(
                artifact,
                priority=1.0,
                deadline_step=int(completed_step) + self.config.publish_deadline_steps,
            )
        except Exception as _enqueue_error:  # noqa: BLE001 - r33 round 5: contained, fast-failed
            accepted, _fatal = False, True
            _safe_print(f"PROMOTION_ENQUEUE_EXCEPTION {identity}: {_enqueue_error!r} (contained)", flush=True)
        if not accepted:
            # r33 round 3: retried every poll (bounded), never raised
            self._queue_publish_retry(artifact, priority=1e6, deadline_step=int(completed_step) + self.config.publish_deadline_steps,
                                      step=int(completed_step), kind="promotion", fatal=_fatal)
            return
        self._pending_state_publish[identity] = artifact
        try:
            _staged = self.state_receiver.stage(artifact)
        except Exception as _stage_error:  # noqa: BLE001
            _staged = False
            _safe_print(f"PROMOTION_SELF_STAGE_FAILED {identity}: {_stage_error!r} (contained)", flush=True)
        if _staged is False:
            self._metrics["promotion_keyframe_self_stage_refused"] = (
                self._metrics.get("promotion_keyframe_self_stage_refused", 0.0)
                + 1.0
            )
        self._metrics["promotion_keyframes_published"] = (
            self._metrics.get("promotion_keyframes_published", 0.0) + 1.0
        )

    def receive_state(self, artifact: ExpertStateArtifact) -> bool:
        # Drain refusal first: it must not require inspecting the artifact
        # (and a refused sender retries, which is right during a drain).
        if self._drain_intake_closed():
            self._metrics["state_refused_draining"] = (
                self._metrics.get("state_refused_draining", 0.0) + 1.0
            )
            return False
        manifest = artifact.manifest
        if not self._key_state_allowed(manifest):
            self._metrics["quarantine_state_fenced"] = self._metrics.get("quarantine_state_fenced", 0.) + 1
            return False

        if (
            manifest.run_id != self.bridge.run_id
            or manifest.membership_epoch != self.bridge.membership_epoch
        ):
            # Reject foreign-identity state SYNCHRONOUSLY, mirroring the
            # evidence lane's inbox.offer(). Deferring this to the bridge's
            # prepare stage let a stale-generation artifact sit staged in the
            # receiver -- blocking checkpoint restore ("cannot load ... over
            # pending work") -- and its late rejection marked the key
            # repair_required, a repair the backbone lane has no request
            # path for.
            #
            # A DROP, never a raise (c32-atlas-e 2026-08-09): relays retain
            # prior generations' mail for the same run_id, so a relaunched
            # fleet replays the dead generation's whole state stream into
            # this check -- the raise cost one full logger.exception
            # traceback PER ITEM at the backbone poller (a storm of
            # hundreds), even though the poller acked and advanced. With
            # intake open, returning False is consumption: the poller acks
            # and the mailbox moves past the stale item.
            self._metrics["state_identity_mismatch_drops"] = (
                self._metrics.get("state_identity_mismatch_drops", 0.0) + 1.0
            )
            count = self._metrics["state_identity_mismatch_drops"]
            if count <= 8.0 or count % 500.0 == 0.0:
                _safe_print(
                    "state_identity_mismatch_drop="
                    f"{{'count': {int(count)}, "
                    f"'run': '{manifest.run_id}', "
                    f"'epoch': {manifest.membership_epoch}, "
                    f"'expected_run': '{self.bridge.run_id}', "
                    f"'expected_epoch': {self.bridge.membership_epoch}}}",
                    flush=True,
                )
            return False
        expected_term = _writer_term_for_expert(
            manifest.key.expert_id,
            self.world_size,
            layer_index=manifest.key.layer_index,
        )
        in_term = int(getattr(manifest, "writer_term", 0))
        if in_term < expected_term:
            # Under dynamic ownership epochs (BlockAssignment), a newly-joined or
            # restarted learner hydrating from the relay's authenticated EVL may
            # receive an expert whose latest relay fold is still from an earlier
            # term (before the new-term owner folded that key). Allow monotonic
            # cold hydration strictly while our local bank has not yet reached
            # expected_term AND (in_term >= local_term) AND (in_ver > local_ver).
            allow_cold_hydration = False
            if bool(getattr(self, "dynamic_ownership_epochs_active", False)):
                from mesh.runtime.active_assignment import active_assignment as _cur_active_assignment
                from mesh.runtime.owner_assignment import BlockAssignment as _BlockAssignment

                if isinstance(_cur_active_assignment(), _BlockAssignment):
                    try:
                        _, _eid_h, _rt_h = self.bridge._runtime_for(manifest.key)
                        local_v = int(_rt_h.base_versions[_eid_h])
                        local_t = int(self.bank_writer_term(manifest.key))
                        in_v = int(getattr(manifest, "new_version", 0))
                        if (
                            in_term > 0
                            and local_t < expected_term
                            and in_term >= local_t
                            and in_v > local_v
                        ):
                            allow_cold_hydration = True
                    except Exception:  # noqa: BLE001
                        allow_cold_hydration = False
            if not allow_cold_hydration:
                # B5 zombie fence: the slot's holder changed and its writer
                # term advanced through assignment CAS; this frame was
                # published under the OLD term (a resurrected dead owner, or
                # a delayed pre-promotion publish). Same drop-not-raise
                # rationale as the identity gate above. Identity era: every
                # term is 0, this never fires.
                self._metrics["state_stale_term_drops"] = (
                    self._metrics.get("state_stale_term_drops", 0.0) + 1.0
                )
                count = self._metrics["state_stale_term_drops"]
                if count <= 8.0 or count % 500.0 == 0.0:
                    _safe_print(
                        "state_stale_term_drop="
                        f"{{'count': {int(count)}, "
                        f"'key': '{manifest.key.wire_key}', "
                        f"'term': {in_term}, "
                        f"'expected_term': {expected_term}}}",
                        flush=True,
                    )
                return False
        if getattr(manifest, "fold_cadence", None) is not None:
            self.receive_fold_policy_response({"fold_cadence": manifest.fold_cadence})
            self.fold_policy_hydrated = True
        if getattr(manifest, "fleet_fold_clock", None) is not None:
            from mesh.runtime.fold_cadence import fleet_clock
            _, eid, rt = self.bridge._runtime_for(manifest.key)
            clock = fleet_clock(rt)
            saved = manifest.fleet_fold_clock
            # A relay-durable clock (EVL replay, expert_log._durable_fleet_clock)
            # keeps only restart_drains / head_policies: no phase_modulus, no
            # tokens. Only a LIVE clock (phase_modulus > 0) is judged against the
            # local fold grid; a durable one carries no grid to disagree with.
            # (r25 2026-09-20: every EVL install was refused as "mixed fold
            # grids" once boxes drained the relay log instead of the live path.)
            saved_modulus = int(saved.get("phase_modulus", 0) or 0)
            if saved_modulus and saved_modulus != clock.phase_modulus:
                raise ValueError("fold phase modulus differs on join; mixed fold grids are unsupported")
            if not clock.observed and saved_modulus and saved.get("tokens") is not None:
                clock.tokens = max(clock.tokens, int(saved["tokens"]))
                clock.origin = int(saved.get("origin", 0))
                # Joiners cannot recapture the owner's already covered past.
                clock.captured.setdefault(eid, clock.tokens)
            for name in ("closed", "restarted"):
                value = saved.get(name, {}).get(str(eid), saved.get(name, {}).get(eid, 0))
                getattr(clock, name)[eid] = max(getattr(clock, name).get(eid, 0), int(value))
        _terms = getattr(self, "_bank_writer_terms", None)
        if _terms is not None:
            _seen_term = int(getattr(manifest, "writer_term", 0))
            if _seen_term > int(_terms.get(manifest.key, 0)):
                _terms[manifest.key] = _seen_term
        if manifest.key in getattr(self, "_promotion_frozen_keys", ()):
            # Promotion freeze (B5 step 1): the block's keys are being
            # adopted on this node; hold inbound state for them until the
            # transaction resolves (replayed on unfreeze, and old-term
            # frames then die at the fence above). Bounded: an overflowing
            # stash is an integrity violation, never a silent drop.
            if len(self._promotion_stash) >= _PROMOTION_STASH_LIMIT:
                raise RuntimeError(
                    "promotion freeze stash overflow: "
                    f"{len(self._promotion_stash)} frames held for "
                    f"{len(self._promotion_frozen_keys)} frozen keys"
                )
            self._promotion_stash.append(artifact)
            self._metrics["state_promotion_stashed"] = (
                self._metrics.get("state_promotion_stashed", 0.0) + 1.0
            )
            return True
        if (
            manifest.kind == "keyframe"
            and self.bridge.coordinator.unrepaired_offnode_keys
            and manifest.new_version
            == self.state_receiver.active_versions.get(manifest.key)
            and manifest.new_checksum
            == self.state_receiver.active_checksums.get(manifest.key)
        ):
            # The owner's authoritative state EQUALS our local bank: the
            # legacy resume did not actually diverge this key (e.g. it never
            # folded past its seed). The receiver discards the keyframe as an
            # exact duplicate, so no install will ever fire to clear the
            # repair barrier -- clear it here: repair is satisfied by proof
            # of equality, and the adapters trained against this (correct)
            # base are fine.
            runtime_index, expert_id, _runtime = self.bridge._runtime_for(
                manifest.key
            )
            repair_key = (runtime_index, expert_id)
            if repair_key in self.bridge.coordinator.unrepaired_offnode_keys:
                self.bridge.coordinator.unrepaired_offnode_keys.discard(
                    repair_key
                )
                self._metrics["repair_satisfied_by_equal_keyframe"] = (
                    self._metrics.get(
                        "repair_satisfied_by_equal_keyframe", 0.0
                    )
                    + 1.0
                )
        return self.state_receiver.stage(artifact)

    def _drain_intake_closed(self) -> bool:
        """Whether a drain has stopped accepting inbound peer work.

        Quiescence requires `evidence_inbox.pending_count == 0` and the state
        receiver's queues at zero, but BOTH have a live network producer:
        composers reach the checkpoint barrier at different times, so whoever
        is still training keeps feeding whoever is draining. Emptying those
        queues at the barrier cannot win a race against a producer that never
        stopped -- they refill and quiescence is unreachable by construction.
        That is what wedged the 08040530 run at step 500: the abandon fired
        once per rank, released 181 local keys and 57-108 inbound
        contributions each, and the drain still never converged.

        Intake closes in the SECOND phase only, on the same grace clock that
        triggers the abandon. The first phase matters: work already in flight
        when the barrier hit usually has a reachable cohort, and refusing it
        immediately would strand the sender's publisher retrying forever --
        trading this wedge for a different one.

        Refusing is not discarding. The sender's publisher keeps the artifact
        and retries, so a refused offer is redelivered after resume; that is
        the same "due again after resume" contract the local abandon relies
        on. What must never happen is ACCEPTING and then dropping it.
        """
        if not self._checkpoint_draining:
            return False
        import os as _os_i
        import time as _time_i

        started = self._drain_started_at
        if started is None:
            return False
        grace = float(
            _os_i.environ.get("MESH_FEDERATED_RELORA_DRAIN_GRACE_SECONDS", "120")
        )
        return (_time_i.monotonic() - started) >= grace

    def _key_for_snapshot(self, snapshot: LocalHeadSnapshot) -> str:
        return (
            f"{snapshot.key.wire_key}:{snapshot.base_version}:"
            f"{snapshot.sequence}"
        )

    def _owner_age_for_recovery(self, runtime, expert_id: int, completed_step: int) -> int:
        """Token folds awaiting their declared activation need training to resume."""
        age = int(completed_step) - int(runtime.last_fold_steps[expert_id])
        if not runtime.config.fold_every_tokens:
            return age
        key = ExpertStateKey(runtime.layer_ordinal, expert_id)
        pending = getattr(self, "_age_pending_owner_activations", {})
        activation = pending.get(key)
        if activation is not None:
            version, due_step = activation
            if (
                int(runtime.base_versions[expert_id]) < version
                and int(completed_step) < due_step
                and self.state_receiver.floors(key)[0] >= version
            ):
                return 0
            # Due, installed, or invalidated state cannot excuse a stalled
            # pipeline. This credit is bounded by the real activation step.
            pending.pop(key, None)
        return age

    def _govern_base_age(
        self, completed_step: int, *, mutate: bool = True
    ) -> None:
        """Keep the canonical base fresh with brief, USEFUL pauses.

        Prevention, not punishment: past the soft threshold the training
        thread pauses at this model-safe boundary and actively pumps the fold
        pipeline until age recovers (with hysteresis) or a bounded budget
        elapses. A pause that made progress just resumes -- slow is not
        broken. Only an owner-side pipeline that made NO progress with the
        whole machine to itself, past the hard cap, raises. Consumer-side
        staleness (a peer's owner being slow or gone) warns and continues:
        stalling this node would punish the healthy fleet, and nothing is
        discarded -- adapters keep learning, evidence keeps accumulating.
        """
        # Preserve the step-keyed governor body from 8c852c3 verbatim.
        if any(rt.config.fold_every_tokens for rt in self.bridge.coordinator.runtimes):
            return self._govern_token_base_age(completed_step, mutate=mutate)

        import os as _os
        import time as _time

        owned_ages: list = []
        consumer_ages: list = []
        fold_every = 32
        for runtime in self.bridge.coordinator.runtimes:
            fold_every = runtime.fold_cadence(getattr(self, "_poll_step_highwater", 0))
            for expert_id in range(runtime.n_experts):
                key = ExpertStateKey(runtime.layer_ordinal, expert_id)
                if _physical_owner_of(expert_id, self.world_size, layer_index=runtime.layer_ordinal) == self.composer_id:
                    started = int(runtime.last_fold_steps[expert_id])
                    if started > 0:
                        owned_ages.append(int(completed_step) - started)
                else:
                    seen = self._last_activation_step.get(key)
                    if seen is not None:
                        consumer_ages.append(int(completed_step) - seen)
        if owned_ages:
            self._metrics["base_age_max_steps"] = float(max(owned_ages))
            self._metrics["base_age_mean_steps"] = float(
                sum(owned_ages) / len(owned_ages)
            )
        if consumer_ages:
            self._metrics["consumer_age_max_steps"] = float(max(consumer_ages))
            self._metrics["consumer_age_mean_steps"] = float(
                sum(consumer_ages) / len(consumer_ages)
            )

        soft = int(
            _os.environ.get(
                "MESH_FEDERATED_RELORA_AGE_SOFT_STEPS", str(4 * fold_every)
            )
        )
        resume = int(
            _os.environ.get(
                "MESH_FEDERATED_RELORA_AGE_RESUME_STEPS", str(2 * fold_every)
            )
        )
        hard = int(
            _os.environ.get(
                "MESH_FEDERATED_RELORA_MAX_BASE_AGE_STEPS",
                str(20 * fold_every),
            )
        )
        budget_s = float(
            _os.environ.get("MESH_FEDERATED_RELORA_AGE_PAUSE_BUDGET_S", "45")
        )
        # WS-B F5 (MESH_FEDERATED_RELORA_AGE_PAUSE_V2=1): the on-thread pump
        # is capped at 5 s. The long pause treated the SYMPTOM -- by the time
        # age breached, the backlog already existed and the training thread
        # paid for it in one lump. V2 pairs this hard cap with admission
        # coupling in `_capture_due`: when the publish queue is deep, capture
        # skips the poll, so the arrival rate falls to the service rate
        # BEFORE age ever breaches. Default OFF: 45 s budget unchanged.
        age_pause_v2 = (
            _os.environ.get("MESH_FEDERATED_RELORA_AGE_PAUSE_V2", "0") == "1"
        )
        operator_budget_s = budget_s
        if age_pause_v2 and budget_s > 5.0:
            budget_s = 5.0
        owned_worst_now = max(owned_ages) if owned_ages else 0
        consumer_worst_now = max(consumer_ages) if consumer_ages else 0
        worst = max(owned_worst_now, consumer_worst_now)
        if soft <= 0:
            return

        # Never pump during a checkpoint drain. Capture is deliberately
        # stopped fleet-wide for the drain, so ages RISE by construction and
        # the pipeline this loop exists to advance is intentionally quiesced:
        # it would spend its whole budget doing work that cannot possibly
        # help, on the critical path of the checkpoint. Measured at the
        # step-500 gate: a full 45s pause (`paused_s: 45.0`) burned while the
        # drain was waiting on WAN rounds.
        if self._checkpoint_draining:
            self._metrics["age_pause_skipped_draining"] = (
                self._metrics.get("age_pause_skipped_draining", 0.0) + 1.0
            )
            return

        # The pause is gated on OWNER-side age alone. Pumping this composer's
        # pipeline can only advance keys THIS composer folds; consumer-side
        # staleness means a PEER owes us state over the WAN, and no amount of
        # local pumping produces it. The docstring above has always said so --
        # "stalling this node would punish the healthy fleet" -- but the gate
        # used max(owned, consumer), so a WAN hiccup made every poll burn the
        # full budget waiting for bytes that could not arrive. Measured: a
        # 300 s px stall turned into a 289 s TRAINING stall (host_tail_ms
        # 283,802 at step 276), because six poll sites each paid 45 s. That
        # single step cost ~42 steps of throughput and dragged mean step time
        # from 7.0 s to 11.2 s.
        if owned_worst_now <= soft:
            # Healthy owner-side ages clear the v2 wedge-evidence clock: a
            # breach that RECOVERED must not leave stale no-progress time
            # counting toward a later verdict.
            if age_pause_v2 and getattr(self, "_age_v2_stall_s", 0.0):
                self._age_v2_stall_s = 0.0
                self._metrics["age_pause_v2_stall_s"] = 0.0
            if consumer_worst_now > soft:
                self._metrics["consumer_age_no_pause"] = (
                    self._metrics.get("consumer_age_no_pause", 0.0) + 1.0
                )
            return

        # Review round-2 blocker (ae65): the pump below calls
        # _fold_ready_owner_evidence and _activate_ready_state -- model
        # mutations. Under the overlapped poll (mutate=False) it MUST NOT
        # run: folds/installs landing mid-step is the exact tear the
        # poll-mutation split exists to prevent. The boundary's
        # poll_mutations runs the governor with mutations allowed, so an
        # age breach still pauses and pumps at the model-safe boundary.
        if not mutate:
            self._metrics["age_pause_deferred_overlap"] = (
                self._metrics.get("age_pause_deferred_overlap", 0.0) + 1.0
            )
            return

        # One pause per step, however many call sites poll. Six sites poll the
        # controller with different watermarks (see poll()'s clamp); without
        # this, a single stalled step could pay the budget six times over.
        if self._last_age_pause_step == int(completed_step):
            self._metrics["age_pause_suppressed"] = (
                self._metrics.get("age_pause_suppressed", 0.0) + 1.0
            )
            return
        self._last_age_pause_step = int(completed_step)

        # STUCK-PUMP BACKOFF (2026-08-25, ae82 postmortem): the V2-capped
        # pump ran 165 CONSECUTIVE boundaries at its full 5 s cap without
        # owned_worst improving -- a permanent ~40% throughput tax. Local
        # capture pumping cannot fold an expert whose REMOTE cohort rows
        # are missing; past a streak of no-progress pumps the stall is a
        # lane problem, so back off to every 8th boundary and name the
        # stuck experts loudly instead of masking the stall with GPU tax.
        # "Stuck" = worst owned age STRICTLY climbing: with no folds landing
        # every age advances +1 per boundary, so a climb means the worst
        # expert has not folded. Flat or falling means SOME fold landed
        # (folding the worst drops it to the next-worst age) -- counting
        # those as stuck (the old `>= prev - 1`) punished real progress.
        _prev_worst = getattr(self, "_age_pump_last_worst", None)
        if _prev_worst is not None and owned_worst_now > _prev_worst:
            self._age_pump_stuck_streak = (
                getattr(self, "_age_pump_stuck_streak", 0) + 1
            )
        else:
            self._age_pump_stuck_streak = 0
        self._age_pump_last_worst = owned_worst_now
        _streak = self._age_pump_stuck_streak
        self._metrics["age_pump_stuck_streak"] = float(_streak)
        # Alarm on the streak alone -- NOT inside the step-phase-gated
        # backoff arm below. streak and step advance together and 64 % 8
        # == 0, so nesting the alarm under `step % 8 != 0` could phase-lock
        # it silent forever.
        if _streak >= 8 and _streak % 64 == 8:
            _worst3 = []
            for runtime_index, runtime in enumerate(
                self.bridge.coordinator.runtimes
            ):
                for expert_id in range(int(runtime.n_experts)):
                    if _physical_owner_of(expert_id, self.world_size, layer_index=runtime.layer_ordinal) != self.composer_id:
                        continue
                    started = int(runtime.last_fold_steps[expert_id])
                    if started > 0:
                        _worst3.append(
                            (
                                int(completed_step) - started,
                                runtime_index,
                                expert_id,
                            )
                        )
            _worst3.sort(reverse=True)
            _safe_print(
                "age_pump_STUCK: owned_worst="
                f"{owned_worst_now} streak={_streak}; pumping cannot "
                "fold these (remote cohort likely missing): "
                + ", ".join(
                    f"rt{ri}/e{eid}@{age}" for age, ri, eid in _worst3[:3]
                ),
                flush=True,
            )
        if _streak >= 8 and int(completed_step) % 8 != 0:
            self._metrics["age_pump_backed_off"] = (
                self._metrics.get("age_pump_backed_off", 0.0) + 1.0
            )
            return
        # ---- brief pause, actively pumping the pipeline -------------------
        started_at = _time.monotonic()
        initial_worst = owned_worst_now
        if age_pause_v2:
            self._metrics["age_pause_v2_capped"] = (
                self._metrics.get("age_pause_v2_capped", 0.0) + 1.0
            )
        while _time.monotonic() - started_at < budget_s:
            self._poll_guard("govern_capture_due", lambda: self._capture_due(completed_step))
            self._poll_guard("govern_poll_evidence_prepare", lambda: self._poll_evidence_prepare(completed_step))
            self._poll_guard("poll_evidence_publisher", lambda: self._poll_evidence_publisher(completed_step))
            self._poll_guard("govern_poll_evidence_prereduce", lambda: self._poll_evidence_prereduce(completed_step))
            self._poll_guard("govern_fold_ready_owner_evidence", lambda: self._fold_ready_owner_evidence(completed_step))
            self._poll_guard("poll_state_publisher", lambda: self._poll_state_publisher(completed_step))
            self._poll_guard("activate_ready_state", lambda: self._activate_ready_state(completed_step))
            owned_worst = 0
            for runtime in self.bridge.coordinator.runtimes:
                for expert_id in range(runtime.n_experts):
                    if _physical_owner_of(expert_id, self.world_size, layer_index=runtime.layer_ordinal) != self.composer_id:
                        continue
                    started = int(runtime.last_fold_steps[expert_id])
                    if started > 0:
                        owned_worst = max(
                            owned_worst, int(completed_step) - started
                        )
            # Exit on OWNER-side recovery only, matching the gate above: a
            # peer's outstanding state is not something this loop can produce,
            # so folding it into the exit test would hold the thread for the
            # whole budget every time a peer is slow.
            worst = owned_worst
            if worst <= resume:
                break
            _time.sleep(0.05)
        paused = _time.monotonic() - started_at
        self._metrics["age_pauses"] = self._metrics.get("age_pauses", 0.0) + 1.0
        self._metrics["age_pause_seconds"] = (
            self._metrics.get("age_pause_seconds", 0.0) + paused
        )
        if worst <= resume:
            return

        improved = worst < initial_worst
        owned_breach = owned_ages and max(owned_ages) > hard
        # The raise is justified ONLY by a real attempt: the whole budget with
        # the machine to itself and ZERO progress on keys THIS composer folds
        # means the local pipeline is wedged, not slow. With a zero pause
        # budget no attempt was ever made, `improved` is vacuously False, and
        # raising on that killed a healthy 24-composer fleet at step 660 --
        # the pipeline was merely lagging, and the operator had explicitly
        # traded pauses away for throughput. No attempt, no verdict: warn.
        attempted = budget_s > 0.0
        # Under v2 a single capped 5 s window is NOT enough evidence for the
        # wedge verdict -- a healthy fold round can legitimately take longer
        # than that. Accumulate consecutive no-progress pause time and only
        # raise once it reaches the same scale the legacy 45 s diagnosis
        # used; any progress resets the clock.
        wedge_evidence = True
        if age_pause_v2:
            if owned_breach and not improved:
                self._age_v2_stall_s = (
                    getattr(self, "_age_v2_stall_s", 0.0) + paused
                )
            else:
                self._age_v2_stall_s = 0.0
            self._metrics["age_pause_v2_stall_s"] = float(
                self._age_v2_stall_s
            )
            wedge_evidence = self._age_v2_stall_s >= max(
                45.0, operator_budget_s
            )
        if owned_breach and attempted and not improved and mutate:
            self._sweep_key_recovery(completed_step)
        if owned_breach and not attempted:
            self._metrics["age_hard_breach_unpaused"] = (
                self._metrics.get("age_hard_breach_unpaused", 0.0) + 1.0
            )
        # Consumer-side (or improving owner-side): warn at bounded frequency
        # and CONTINUE. A slow peer owner must not stall this node; eviction
        # is a separate mechanism, and nothing is being discarded meanwhile.
        warn_count = self._metrics.get("age_warned", 0.0)
        if warn_count < 1.0 or warn_count % 25.0 == 0.0:
            _safe_print(
                "relora_age_warning="
                f"{{'worst': {worst}, "
                f"'owned_worst': {max(owned_ages) if owned_ages else 0}, "
                f"'hard': {hard}, 'improved': {bool(improved)}, "
                f"'paused_s': {paused:.1f}, "
                f"'attempted': {bool(budget_s > 0.0)}}}",
                flush=True,
            )
            # Name the tail: the worst-aged OWNED experts and which pipeline
            # container is holding each (the stuck cohort of 2026-08-20 was
            # invisible precisely because the aggregate hid WHO and WHERE).
            try:
                aged: list = []
                for _ri, _rt in enumerate(self.bridge.coordinator.runtimes):
                    for _eid in range(_rt.n_experts):
                        if _physical_owner_of(_eid, self.world_size, layer_index=_rt.layer_ordinal) != self.composer_id:
                            continue
                        _age = int(completed_step) - int(
                            _rt.last_fold_steps[_eid]
                        )
                        aged.append((_age, _ri, _eid))
                aged.sort(reverse=True)
                _cap_keys = set()
                for _snap in self._captured.values():
                    for _s in (
                        _snap if isinstance(_snap, tuple) else (_snap,)
                    ):
                        _cap_keys.add(_s.key)
                _prep_keys = {
                    _p.snapshot.key for _p in self._prepared_uploads.values()
                }
                _rows = []
                for _age, _ri, _eid in aged[:3]:
                    _key = ExpertStateKey(
                        self.bridge.coordinator.runtimes[_ri].layer_ordinal,
                        _eid,
                    )
                    _rows.append(
                        f"{_key.wire_key}:age={_age}"
                        f":pend={int(_key in self._pending_keys)}"
                        f":cap={int(_key in _cap_keys)}"
                        f":prep={int(_key in _prep_keys)}"
                        f":stamp={self._pending_since.get(_key, -1)}"
                    )
                _safe_print(
                    "relora_age_tail " + " ".join(_rows), flush=True
                )
            except Exception as _exc:  # noqa: BLE001 - diagnostics only
                _safe_print(f"relora_age_tail_err {_exc!r}", flush=True)
        self._metrics["age_warned"] = warn_count + 1.0

    def _govern_token_base_age(
        self, completed_step: int, *, mutate: bool = True
    ) -> None:
        """Pump token folds with bounded activation credit and per-key stall evidence.

        Keep this separate so the step-keyed governor remains unchanged.
        Only recovery of a particular owner key clears its diagnostic clock;
        other keys must still get their full opportunity to recover or fail.
        """
        import os as _os
        import time as _time

        owned_ages: list = []
        owned_recovery_ages: dict[ExpertStateKey, int] = {}
        owned_fold_steps: dict[ExpertStateKey, int] = {}
        consumer_ages: list = []
        fold_every = 32
        for runtime in self.bridge.coordinator.runtimes:
            fold_every = runtime.fold_cadence(getattr(self, "_poll_step_highwater", 0))
            for expert_id in range(runtime.n_experts):
                key = ExpertStateKey(runtime.layer_ordinal, expert_id)
                if self._key_quarantined(key):
                    continue
                if _physical_owner_of(expert_id, self.world_size, layer_index=runtime.layer_ordinal) == self.composer_id:
                    started = int(runtime.last_fold_steps[expert_id])
                    if started >= 0:
                        owned_ages.append(int(completed_step) - started)
                        owned_recovery_ages[key] = self._owner_age_for_recovery(
                            runtime, expert_id, completed_step
                        )
                        owned_fold_steps[key] = started
                else:
                    seen = self._last_activation_step.get(key)
                    if seen is not None:
                        consumer_ages.append(int(completed_step) - seen)
        if owned_ages:
            self._metrics["base_age_max_steps"] = float(max(owned_ages))
            self._metrics["base_age_mean_steps"] = float(
                sum(owned_ages) / len(owned_ages)
            )
        if consumer_ages:
            self._metrics["consumer_age_max_steps"] = float(max(consumer_ages))
            self._metrics["consumer_age_mean_steps"] = float(
                sum(consumer_ages) / len(consumer_ages)
            )

        soft = int(
            _os.environ.get(
                "MESH_FEDERATED_RELORA_AGE_SOFT_STEPS", str(4 * fold_every)
            )
        )
        resume = int(
            _os.environ.get(
                "MESH_FEDERATED_RELORA_AGE_RESUME_STEPS", str(2 * fold_every)
            )
        )
        hard = int(
            _os.environ.get(
                "MESH_FEDERATED_RELORA_MAX_BASE_AGE_STEPS",
                str(20 * fold_every),
            )
        )
        budget_s = float(
            _os.environ.get("MESH_FEDERATED_RELORA_AGE_PAUSE_BUDGET_S", "45")
        )
        # V2 bounds each pause; the operator budget still governs the verdict.
        age_pause_v2 = (
            _os.environ.get("MESH_FEDERATED_RELORA_AGE_PAUSE_V2", "0") == "1"
        )
        operator_budget_s = budget_s
        if age_pause_v2 and budget_s > 5.0:
            budget_s = 5.0
        # Keep base-age telemetry tied to installs. Only token-mode recovery
        # credits a committed fold that is staged for future activation.
        owned_worst_now = max(owned_recovery_ages.values(), default=0)
        consumer_worst_now = max(consumer_ages) if consumer_ages else 0
        worst = max(owned_worst_now, consumer_worst_now)
        if soft <= 0:
            return

        # Recovery belongs to a key. A fold or activation on another key
        # cannot clear this key's accumulated no-progress pause time.
        stalls = getattr(self, "_age_v2_stall_by_key", {})
        previous_folds = getattr(self, "_age_owner_fold_steps", {})
        for key in tuple(stalls):
            if (
                key not in owned_recovery_ages
                or owned_recovery_ages[key] <= soft
                or owned_fold_steps[key] != previous_folds.get(key, owned_fold_steps[key])
            ):
                stalls.pop(key, None)
        self._age_v2_stall_by_key = stalls
        self._age_owner_fold_steps = owned_fold_steps
        self._metrics["age_pause_v2_stall_s"] = max(stalls.values(), default=0.0)

        # Drains intentionally stop capture, so pumping cannot recover age.
        if self._checkpoint_draining:
            self._metrics["age_pause_skipped_draining"] = (
                self._metrics.get("age_pause_skipped_draining", 0.0) + 1.0
            )
            return

        # Local pumping cannot recover consumer-side staleness.
        if owned_worst_now <= soft:
            if consumer_worst_now > soft:
                self._metrics["consumer_age_no_pause"] = (
                    self._metrics.get("consumer_age_no_pause", 0.0) + 1.0
                )
            return

        # Folds and installs require a model-safe boundary.
        if not mutate:
            self._metrics["age_pause_deferred_overlap"] = (
                self._metrics.get("age_pause_deferred_overlap", 0.0) + 1.0
            )
            return

        # One pause per step, however many call sites poll. Six sites poll the
        # controller with different watermarks (see poll()'s clamp); without
        # this, a single stalled step could pay the budget six times over.
        if self._last_age_pause_step == int(completed_step):
            self._metrics["age_pause_suppressed"] = (
                self._metrics.get("age_pause_suppressed", 0.0) + 1.0
            )
            return
        self._last_age_pause_step = int(completed_step)

        # Keep the bounded backoff and STUCK diagnostics for missing cohorts.
        _prev_worst = getattr(self, "_age_pump_last_worst", None)
        if _prev_worst is not None and owned_worst_now > _prev_worst:
            self._age_pump_stuck_streak = (
                getattr(self, "_age_pump_stuck_streak", 0) + 1
            )
        else:
            self._age_pump_stuck_streak = 0
        self._age_pump_last_worst = owned_worst_now
        _streak = self._age_pump_stuck_streak
        self._metrics["age_pump_stuck_streak"] = float(_streak)
        # Alarm outside the backoff arm to avoid phase-locking it silent.
        if _streak >= 8 and _streak % 64 == 8:
            _worst3 = []
            for runtime_index, runtime in enumerate(
                self.bridge.coordinator.runtimes
            ):
                for expert_id in range(int(runtime.n_experts)):
                    if _physical_owner_of(expert_id, self.world_size, layer_index=runtime.layer_ordinal) != self.composer_id:
                        continue
                    started = int(runtime.last_fold_steps[expert_id])
                    if started >= 0:
                        _worst3.append(
                            (
                                int(completed_step) - started,
                                runtime_index,
                                expert_id,
                            )
                        )
            _worst3.sort(reverse=True)
            _safe_print(
                "age_pump_STUCK: owned_worst="
                f"{owned_worst_now} streak={_streak}; pumping cannot "
                "fold these (remote cohort likely missing): "
                + ", ".join(
                    f"rt{ri}/e{eid}@{age}" for age, ri, eid in _worst3[:3]
                ),
                flush=True,
            )
        if _streak >= 8 and int(completed_step) % 8 != 0:
            self._metrics["age_pump_backed_off"] = (
                self._metrics.get("age_pump_backed_off", 0.0) + 1.0
            )
            return
        # ---- brief pause, actively pumping the pipeline -------------------
        started_at = _time.monotonic()
        initial_worst = owned_worst_now
        recovery_ages = dict(owned_recovery_ages)
        if age_pause_v2:
            self._metrics["age_pause_v2_capped"] = (
                self._metrics.get("age_pause_v2_capped", 0.0) + 1.0
            )
        while _time.monotonic() - started_at < budget_s:
            self._poll_guard("govern_token_capture_due", lambda: self._capture_due(completed_step))
            self._poll_guard("govern_token_poll_evidence_prepare", lambda: self._poll_evidence_prepare(completed_step, allow_current_step=True))
            self._poll_guard("poll_evidence_publisher", lambda: self._poll_evidence_publisher(completed_step))
            self._poll_guard("govern_poll_evidence_prereduce", lambda: self._poll_evidence_prereduce(completed_step))
            self._poll_guard("govern_token_fold_ready_owner_evidence", lambda: self._fold_ready_owner_evidence(completed_step))
            self._poll_guard("poll_state_publisher", lambda: self._poll_state_publisher(completed_step))
            self._poll_guard("activate_ready_state", lambda: self._activate_ready_state(completed_step))
            recovery_ages = {}
            for runtime in self.bridge.coordinator.runtimes:
                for expert_id in range(runtime.n_experts):
                    if _physical_owner_of(expert_id, self.world_size, layer_index=runtime.layer_ordinal) != self.composer_id:
                        continue
                    started = int(runtime.last_fold_steps[expert_id])
                    if started >= 0:
                        key = ExpertStateKey(runtime.layer_ordinal, expert_id)
                        if self._key_quarantined(key):
                            continue
                        recovery_ages[key] = self._owner_age_for_recovery(
                            runtime, expert_id, completed_step
                        )
            # Exit on OWNER-side recovery only, matching the gate above: a
            # peer's outstanding state is not something this loop can produce,
            # so folding it into the exit test would hold the thread for the
            # whole budget every time a peer is slow.
            worst = max(recovery_ages.values(), default=0)
            # A staged fold credits only its own key. Keep pumping for
            # unrecovered keys so recurring healthy folds cannot starve
            # their diagnostic budget with immediate, zero-time exits.
            if worst <= resume:
                break
            _time.sleep(0.05)
        paused = _time.monotonic() - started_at
        self._metrics["age_pauses"] = self._metrics.get("age_pauses", 0.0) + 1.0
        self._metrics["age_pause_seconds"] = (
            self._metrics.get("age_pause_seconds", 0.0) + paused
        )
        improved = worst < initial_worst
        owned_breach = owned_ages and max(owned_ages) > hard
        attempted = budget_s > 0.0
        wedged = []
        for key, initial_age in owned_recovery_ages.items():
            age = recovery_ages.get(key, 0)
            key_improved = age < initial_age
            if age <= soft or key_improved:
                stalls.pop(key, None)
            elif age > hard and attempted:
                # Charge only time actually spent trying to recover THIS
                # expert. The max metric is telemetry, never a shared clock.
                if age_pause_v2:
                    stalls[key] = stalls.get(key, 0.0) + paused
                if not age_pause_v2 or stalls[key] >= max(45.0, operator_budget_s):
                    wedged.append((key, age))
        self._metrics["age_pause_v2_stall_s"] = max(stalls.values(), default=0.0)
        if wedged and mutate:
            self._sweep_key_recovery(completed_step)
        if worst <= resume:
            return

        if owned_breach and not attempted:
            self._metrics["age_hard_breach_unpaused"] = (
                self._metrics.get("age_hard_breach_unpaused", 0.0) + 1.0
            )
        # Consumer-side (or improving owner-side): warn at bounded frequency
        # and CONTINUE. A slow peer owner must not stall this node; eviction
        # is a separate mechanism, and nothing is being discarded meanwhile.
        warn_count = self._metrics.get("age_warned", 0.0)
        if warn_count < 1.0 or warn_count % 25.0 == 0.0:
            _safe_print(
                "relora_age_warning="
                f"{{'worst': {worst}, "
                f"'owned_worst': {max(owned_ages) if owned_ages else 0}, "
                f"'hard': {hard}, 'improved': {bool(improved)}, "
                f"'paused_s': {paused:.1f}, "
                f"'attempted': {bool(budget_s > 0.0)}}}",
                flush=True,
            )
            # Name the tail: the worst-aged OWNED experts and which pipeline
            # container is holding each (the stuck cohort of 2026-08-20 was
            # invisible precisely because the aggregate hid WHO and WHERE).
            try:
                aged: list = []
                for _ri, _rt in enumerate(self.bridge.coordinator.runtimes):
                    for _eid in range(_rt.n_experts):
                        if _physical_owner_of(_eid, self.world_size, layer_index=_rt.layer_ordinal) != self.composer_id:
                            continue
                        _age = int(completed_step) - int(
                            _rt.last_fold_steps[_eid]
                        )
                        aged.append((_age, _ri, _eid))
                aged.sort(reverse=True)
                _cap_keys = set()
                for _snap in self._captured.values():
                    for _s in (
                        _snap if isinstance(_snap, tuple) else (_snap,)
                    ):
                        _cap_keys.add(_s.key)
                _prep_keys = {
                    _p.snapshot.key for _p in self._prepared_uploads.values()
                }
                _rows = []
                for _age, _ri, _eid in aged[:3]:
                    _key = ExpertStateKey(
                        self.bridge.coordinator.runtimes[_ri].layer_ordinal,
                        _eid,
                    )
                    _rows.append(
                        f"{_key.wire_key}:age={_age}"
                        f":pend={int(_key in self._pending_keys)}"
                        f":cap={int(_key in _cap_keys)}"
                        f":prep={int(_key in _prep_keys)}"
                        f":stamp={self._pending_since.get(_key, -1)}"
                    )
                _safe_print(
                    "relora_age_tail " + " ".join(_rows), flush=True
                )
            except Exception as _exc:  # noqa: BLE001 - diagnostics only
                _safe_print(f"relora_age_tail_err {_exc!r}", flush=True)
        self._metrics["age_warned"] = warn_count + 1.0

    def _release_own_rows_behind_live_base(self, step: int) -> int:
        """start023 rows 104-106 (2026-09-10): an OWN evidence row captured
        against a base the live version has since passed can never fold
        (the fold admits rows at the current base and the re-anchor ring
        only), yet its pending gate blocked the owner's own re-capture until
        the row's artifact activated -- which, behind a deep receive queue,
        was hundreds of steps, so the owner's fresh row never existed and
        every fold deferred `owner_absent`. Release the gate as soon as
        every live row for the key is behind the runtime base and the gate
        has had the activation delay to clear on its own. The stale
        prepared upload retires through its own expiry; the owner captures
        a fresh row against the current base on its next due poll."""
        if not self._pending_keys:
            return 0
        grace = int(getattr(self.config, "activation_delay_steps", 4)) + 2
        released = 0
        for key in tuple(self._pending_keys):
            if _physical_owner_of(key.expert_id, self.world_size, layer_index=key.layer_index) != self.composer_id:
                continue
            stamp = self._pending_since.get(key)
            if stamp is None:
                self._pending_since[key] = int(step)
                continue
            if int(step) - int(stamp) < grace:
                continue
            try:
                _ri, _eid, runtime = self.bridge._runtime_for(key)
                live = int(runtime.base_versions[_eid])
            except Exception:  # noqa: BLE001 - unknown key or no runtime: leave it
                continue
            bases: list[int] = []
            for entry in self._captured.values():
                for member in (entry if isinstance(entry, tuple) else (entry,)):
                    if getattr(member, "key", None) == key:
                        bases.append(int(getattr(member, "base_version", live)))
            for prepared in self._prepared_uploads.values():
                snap = getattr(prepared, "snapshot", None)
                if snap is not None and getattr(snap, "key", None) == key:
                    bases.append(int(getattr(snap, "base_version", live)))
            if bases and max(bases) >= live:
                continue
            self._pending_keys.discard(key)
            self._pending_since.pop(key, None)
            released += 1
        if released:
            self._metrics["pending_own_rows_released_behind_base"] = (
                self._metrics.get("pending_own_rows_released_behind_base", 0.0) + float(released)
            )
            logs = self._metrics.get("pending_own_release_logs", 0.0)
            if logs < 1.0 or logs % 25.0 == 0.0:
                _safe_print(
                    f"pending_own_release step={step} freed={released}: own evidence rows "
                    "captured against a base the live version has passed; recapturing "
                    "against the current base.",
                    flush=True,
                )
            self._metrics["pending_own_release_logs"] = logs + 1.0
        return released

    def _refresh_wedged_pending(self, completed_step: int) -> None:
        """Reclaim pending keys whose evidence can no longer arrive anywhere.

        A pending key retires only when authoritative state for it activates,
        and activation needs the owner to assemble a quorum. The outbound
        publisher queue is NOT part of the checkpoint, so every crash strands
        keys in a permanent per-key deadlock: this composer restored
        `pending` (so it never recaptures), its evidence died in the old
        process's queue (so the owner never reaches quorum), and the fold that
        would retire the key can never happen. Eighteen restarts accumulated a
        starved cohort whose base age climbed +1/step to the hard cap --
        quorum xray showed the fingerprint directly (n=1/24 at version 0,
        hundreds of steps old).

        The sweep frees exactly that population: pending longer than the
        refresh window with NO live local pipeline entry. A key still held in
        `_captured` or `_prepared_uploads` is retrying delivery and stays
        gated -- its own 256-step deadlines already own that case, and
        refreshing it would double-capture the snapshot. A late duplicate
        from a refreshed key is harmless: the owner inbox dedups by
        (key, version, composer) and version skew hits the stale-discard
        path.

        Timing is per-composer and deliberately uncoordinated: the freed key
        re-enters the deterministic capture ranking, which is the rendezvous
        mechanism. Do NOT sort or gate this by observed age -- age ordering
        was tried and reverted because local ages diverge across composers
        and the cohort never meets (see _capture_due_batched).
        """
        import os as _os

        refresh_after = int(
            _os.environ.get(
                "MESH_FEDERATED_RELORA_PENDING_REFRESH_STEPS", "128"
            )
        )
        if refresh_after > 0:
            # F-A2 (start035 quarantine RCA): every learner capture hold must
            # release BEFORE the owner's first recovery threshold (3 fold
            # cadences), or one lost row keeps a key at nodes=1 until the
            # owner fences it. The pending refresh is clamped to ONE cadence
            # and the prepared-upload expiry below (2x) to two -- derived
            # from the same fold_cadence the census uses; the env can only
            # lower them.
            refresh_after = min(
                refresh_after, self._capture_hold_cadence(int(completed_step))
            )
        # Retained handles are swept BEFORE the no-pending early return
        # (round-4 M6): with nothing pending this sweep is the only path
        # that can still retire them.
        self._sweep_retained_prepared_uploads()
        self._release_own_rows_behind_live_base(int(completed_step))
        if refresh_after <= 0 or not self._pending_keys:
            self._pending_since.clear()
            return
        # Prune stamps for keys that retired since the last sweep, so a
        # retire-then-recapture gets a fresh clock, then adopt newcomers
        # (including checkpoint-restored keys, which arrive with no stamp).
        self._pending_since = {
            key: stamp
            for key, stamp in self._pending_since.items()
            if key in self._pending_keys
        }
        step = int(completed_step)
        # Expire wedged PREPARED uploads (2026-08-20 relora_age_tail
        # finding): a successfully-published entry is popped only when
        # state ACTIVATION for its key arrives. For a composer's OWN keys
        # whose fold never assembles, activation never comes — the entry
        # sits forever, its key counts as "live" below, and the wedge
        # sweep can never free it (ages then climb +1/step: the
        # pend=1,cap=0,prep=1 cohort). Retire entries after 2x the
        # refresh window; the key re-enters deterministic capture.
        since = getattr(self, "_prepared_upload_since", None)
        if since is None:
            since = self._prepared_upload_since = {}
        for _ident in tuple(since.keys()):
            if _ident not in self._prepared_uploads:
                since.pop(_ident, None)
        prep_expired = 0
        for _ident, _prepared in tuple(self._prepared_uploads.items()):
            born = since.get(_ident)
            if born is None:
                since[_ident] = step
                continue
            if step - born < refresh_after * 2:
                continue
            if not self._expire_prepared_upload(_ident, _prepared):
                # Publisher still holds it (round-3 M1): not ours to end.
                continue
            since.pop(_ident, None)
            prep_expired += 1
        if prep_expired:
            self._metrics["prepared_uploads_expired"] = (
                self._metrics.get("prepared_uploads_expired", 0.0)
                + float(prep_expired)
            )
            _safe_print(
                f"prepared_upload_expire step={step} freed={prep_expired} "
                f"after={refresh_after * 2} steps -- activation never "
                "arrived for these keys; recapturing fresh.",
                flush=True,
            )
        stuck: list = []
        for key in self._pending_keys:
            stamp = self._pending_since.get(key)
            if stamp is None:
                self._pending_since[key] = step
            elif step - stamp >= refresh_after:
                stuck.append(key)
        if not stuck:
            return
        # A `_captured` entry with no matching prepare-transport job can never
        # be popped by the ready/failed path again -- it is bookkeeping with
        # no worker behind it. The live-exemption below would shield its
        # member keys forever (the c32allon zombie: fence-orphaned entries
        # kept "live" by nothing), so reclaim any such entry that is wedging
        # a stuck key before computing the exemption set.
        stuck_set = set(stuck)
        inflight = set(self.evidence_prepare.pending_keys())
        for entry_key, snapshot in tuple(self._captured.items()):
            if entry_key in inflight:
                continue
            members = (
                snapshot if isinstance(snapshot, tuple) else (snapshot,)
            )
            if not any(snap.key in stuck_set for snap in members):
                continue
            self._captured.pop(entry_key, None)
            for snap in members:
                self.bridge.discard_local_snapshot(snap)
                self._release_zombie_key(snap.key, step)
        live: set = set()
        for snapshot in self._captured.values():
            for snap in (
                snapshot if isinstance(snapshot, tuple) else (snapshot,)
            ):
                live.add(snap.key)
        for prepared in self._prepared_uploads.values():
            live.add(prepared.snapshot.key)
        refreshed = []
        for key in stuck:
            if key in live or key not in self._pending_keys:
                continue
            self._pending_keys.discard(key)
            self._pending_since.pop(key, None)
            refreshed.append(key)
        if not refreshed:
            return
        self._metrics["pending_refreshed"] = (
            self._metrics.get("pending_refreshed", 0.0) + float(len(refreshed))
        )
        logs = self._metrics.get("pending_refresh_logs", 0.0)
        if logs < 1.0 or logs % 25.0 == 0.0:
            _safe_print(
                f"pending_refresh step={step} freed={len(refreshed)} "
                f"oldest_stamp_age={refresh_after} "
                f"keys={[k.wire_key for k in refreshed[:4]]} -- evidence for "
                "these keys was lost (crash-orphaned or undeliverable); "
                "recapturing fresh at the current version.",
                flush=True,
            )
        self._metrics["pending_refresh_logs"] = logs + 1.0

    @contextlib.contextmanager
    def _capture_stream_scope(self):
        """Run the capture packs on the evidence-prepare stream, fenced.

        `poll_capture_ms` tracked `pollgpu_capture_ms` almost 1:1 because the
        pack/clone/checksum-D2H ops enqueued on the DEFAULT stream: every
        blocking read waited out the full backward queue of the step that
        just finished. On the side stream they wait only on E1 (everything
        the default stream had enqueued at capture-lap start -- which
        includes this poll's fold/activate writes), so the same reads
        complete against an idle stream.

        Ordering both ways is explicit, never implicit:
          E1: side stream reads happen AFTER all prior default-stream writes
              (this poll's fold/activate installs included).
          E2: the default stream's NEXT writes (the following step's adapter
              optimizer) happen after the packs' reads -- a GPU-side wait
              enqueued before this method returns, so no host block and no
              torn snapshot rows.
        Prepare jobs consume the packed tensors on this SAME stream, so
        their ordering is by stream position, strictly after the packs.

        Same thread as graph capture (the poll runs post-step on the
        training thread), so no CAPTURE_GATE interaction is added here.
        Kill switch: MESH_FEDERATED_RELORA_CAPTURE_SIDESTREAM=0.
        """
        stream = self._evidence_prepare_stream
        if (
            stream is None
            or os.environ.get(
                "MESH_FEDERATED_RELORA_CAPTURE_SIDESTREAM", "1"
            ) != "1"
        ):
            yield
            return
        ready = torch.cuda.Event()
        outer = torch.cuda.current_stream()
        ready.record(outer)
        stream.wait_event(ready)
        # Published for capture_local_head callers inside the scope: snapshot
        # tensors allocated on the side stream are LATER consumed on the
        # outer (default) stream (fold-time count reads, ack paths), and the
        # caching allocator frees them by side-stream order alone unless the
        # consumer stream is recorded on them -- reuse-under-pending-read is
        # the torn-buffer class this scope must not introduce.
        # Under the async poll lane the current stream is the LANE stream;
        # the consumers still run on the training stream, so the lane
        # publishes it explicitly (E1 above stays on the current stream:
        # the lane stream already waited on the training stream at submit).
        _consumer = getattr(self, "_capture_consumer_stream", None)
        self._capture_outer_stream = (
            _consumer if _consumer is not None else outer
        )
        try:
            with torch.cuda.stream(stream):
                yield
        finally:
            self._capture_outer_stream = None
            done = torch.cuda.Event()
            done.record(stream)
            if getattr(self, "_defer_capture_fence", False):
                # OVERLAPPED poll (2026-08-25 MFU fix): enqueueing E2 here
                # lands the wait mid-forward/backward on the SHARED default
                # stream and stalls training kernels behind the capture
                # packs (+0.5-1.2 s on capture-touched steps -- the exact
                # contention the overlap was meant to remove). Forward/
                # backward only READ adapters, so concurrency with capture
                # reads is safe; the writes E2 exists to fence (optimizer
                # adapter updates, fold installs) all happen after the
                # trainer's join site, where fence_deferred_capture()
                # enqueues this event -- by then capture has usually long
                # finished and the wait costs ~nothing.
                with self._deferred_capture_lock:
                    self._deferred_capture_events.append(done)
            else:
                outer.wait_event(done)

    def set_evidence_hold(self, hold) -> None:
        """Join quarantine (mesh/runtime/join_gating.py, 2026-09-07): while
        ``hold()`` is true no expert evidence is CAPTURED on this composer
        (``_capture_due_batched`` returns before any snapshot; counted
        ``capture_skipped_quarantine``), so nothing learned through partial
        state can reach an owner fold. None = identity (every production
        box that is not a joiner)."""
        self._evidence_hold = hold

    def _capture_due_batched(self, completed_step: int, owned_only: bool = False) -> None:
        """Capture ALL due experts, one prepare job and one publish per OWNER.

        The per-key path pays ~200ms of fixed cost per artifact against a
        schedule needing ~75/step; measured throughput was 0.65/step and each
        expert folded every ~3,700 steps instead of every 32. Grouping by
        destination owner turns the whole boundary into ~world_size jobs.

        WP7 (2026-09-14) sub-phase timers (cumulative ms in `_metrics`, like
        the poll laps): `capture_build_ms` (the due list: pure Python),
        `capture_pack_ms` (device gathers + D2H, inside the stream scope),
        `capture_submit_ms` (owner grouping + prepare submits),
        `capture_keys` / `capture_runtime_batches` (counts). With
        MESH_FEDERATED_RELORA_CAPTURE_BATCH_PACK=1 (default) the snapshots of
        all due keys of a runtime are gathered with ONE pack + ONE D2H per
        tensor (`bridge.capture_local_heads`) instead of ~4 blocking round
        trips per key; =0 keeps the per-key `capture_local_head` calls.

        R37 A2 (2026-09-21): the build phase lives in `_capture_selection`
        so the selection can be diffed against the pre-A2 algorithm key for
        key (tests/test_r37_capture_fast_scan.py); the timers and every
        ordering rule are unchanged.
        """
        import os as _os
        import time as _time_cap

        _cap_t0 = _time_cap.perf_counter()
        # The evidence hold (join quarantine) short-circuits HERE, before any
        # other attribute of the controller is touched: the pre-A2 contract
        # (tests/runtime/test_join_gating.py drives this method on a stub that
        # carries only the hold and the metrics) -- `_capture_selection`
        # re-checks it for its own direct callers.
        _hold = getattr(self, "_evidence_hold", None)
        if _hold is not None and bool(_hold()):
            self._metrics["capture_skipped_quarantine"] = (
                self._metrics.get("capture_skipped_quarantine", 0.0) + 1.0
            )
            return
        selection = self._capture_selection(completed_step, owned_only=owned_only)
        if selection is None:
            # Quarantine hold / zero budget: no build time is attributed
            # (pre-A2 behaviour -- those returns preceded the timer write).
            return
        _rotation = selection.rotation
        own_keys = selection.own_keys
        layer_count = selection.layer_count
        _cap_t1 = _time_cap.perf_counter()
        self._metrics["capture_build_ms"] = (
            self._metrics.get("capture_build_ms", 0.0) + (_cap_t1 - _cap_t0) * 1000.0
        )
        _batch_pack = (
            _os.environ.get("MESH_FEDERATED_RELORA_CAPTURE_BATCH_PACK", "1") == "1"
        )
        _pool_stats = getattr(self.bridge, "capture_pool_stats", None) or {}
        _pool_wait0 = float(_pool_stats.get("wait_ms", 0.0))
        _pool_fb0 = float(_pool_stats.get("fallbacks", 0.0))
        with self._capture_stream_scope():
            _pre: dict = {}
            if _batch_pack and _rotation:
                # WP7: one gather + one D2H per runtime for ALL due keys of
                # this poll, in entry order; the owner loop below consumes
                # the snapshots in the exact order the per-key path created
                # them (sequences are per key, so the order across keys is
                # immaterial to identity).
                _by_runtime: dict = {}
                for _owner, _entries in _rotation:
                    for _ri, _eid, _key in _entries:
                        _by_runtime.setdefault(int(_ri), []).append(int(_eid))
                for _ri, _eids in _by_runtime.items():
                    _snaps = self.bridge.capture_local_heads(
                        runtime_index=_ri, expert_ids=_eids
                    )
                    for _eid, _snap in zip(_eids, _snaps, strict=True):
                        _pre[(_ri, _eid)] = _snap
                self._metrics["capture_runtime_batches"] = (
                    self._metrics.get("capture_runtime_batches", 0.0)
                    + float(len(_by_runtime))
                )
            _cap_t2 = _time_cap.perf_counter()
            _fallback_ms = 0.0
            for owner, entries in _rotation:
                snapshots = []
                for runtime_index, expert_id, key in entries:
                    # Reset-blocked keys were filtered at grouping time
                    # (same thread), so every entry here captures -- the
                    # batch identity (snapshots[0]) and the strict rewind
                    # zip below rely on it.
                    _snapshot = _pre.pop((int(runtime_index), int(expert_id)), None)
                    if _snapshot is None:
                        # kill switch / fallback: per-key capture, still
                        # accounted as pack time (not submit time)
                        _fb_t0 = _time_cap.perf_counter()
                        _snapshot = self.bridge.capture_local_head(
                            runtime_index=runtime_index,
                            expert_id=expert_id,
                        )
                        _fallback_ms += (_time_cap.perf_counter() - _fb_t0) * 1000.0
                    _outer = getattr(self, "_capture_outer_stream", None)
                    if _outer is not None and _snapshot.factor_rows.is_cuda:
                        # Side-stream allocations, outer-stream consumers
                        # (ack/fold count reads long after this poll): tell
                        # the allocator so a free never re-issues the block
                        # under a pending outer-stream read. Host-resident
                        # snapshots (SNAPSHOT_DEVICE=cpu) need no stream
                        # fencing — record_stream on a CPU tensor raises
                        # NotImplementedError (av3 step-31 deaths,
                        # 2026-08-18).
                        _snapshot.factor_rows.record_stream(_outer)
                        _snapshot.assignment_counts.record_stream(_outer)
                        _snapshot.total_assignment_counts.record_stream(
                            _outer
                        )
                    snapshots.append((key, _snapshot))
                    # Cadence anchors HERE: the next capture is due fold_every
                    # steps after this one, not after this round's activation.
                    _runtime = self.bridge.coordinator.runtimes[runtime_index]
                    if not _runtime.config.fold_every_tokens:
                        from mesh.model.federated_relora import next_capture_step
                        _runtime.next_fold_steps[expert_id] = next_capture_step(_runtime, expert_id, completed_step)
                batch_key = (
                    f"evb:{owner}:{completed_step}:"
                    f"{snapshots[0][1].sequence}:{len(snapshots)}"
                )
                payload_bytes = sum(
                    int(s.factor_rows.numel() * s.factor_rows.element_size())
                    for _k, s in snapshots
                )

                def _prepare_batch(snaps=tuple(snapshots), step=completed_step):
                    return self.bridge.prepare_local_evidence_group(
                        [snapshot for _key, snapshot in snaps],
                        source_step=step,
                        stream=self._evidence_prepare_stream,
                    )

                submitted = self.evidence_prepare.submit(
                    key=batch_key,
                    source_step=completed_step,
                    source_epoch=self.bridge.membership_epoch,
                    deadline_step=(
                        completed_step + self.config.upload_deadline_steps
                    ),
                    payload_bytes=payload_bytes,
                    fn=_prepare_batch,
                    reserved=any(key in own_keys for _ri, _ei, key in entries),
                    metadata={
                        "batch_owner": owner, "batch_size": len(snapshots),
                    },
                )
                if not submitted:
                    for (runtime_index, expert_id, _k2), (_key, snapshot) in zip(
                        entries, snapshots, strict=True
                    ):
                        self.bridge.discard_local_snapshot(snapshot)
                        # The capture-time schedule assumed this evidence
                        # entered the pipeline; it did not, so the key is due
                        # again now.
                        self.bridge.coordinator.runtimes[
                            runtime_index
                        ].next_fold_steps[expert_id] = int(completed_step)
                    continue
                self._captured[batch_key] = tuple(s for _k, s in snapshots)
                if any(key in own_keys for _ri, _ei, key in entries):
                    self._owner_capture_cursor = (entries[-1][0] + 1) % layer_count
                from mesh.runtime.fold_cadence import fleet_clock
                for _key, snap in snapshots:
                    rt = self.bridge.coordinator.runtimes[snap.runtime_index]
                    if rt.config.fold_every_tokens:
                        fleet_clock(rt).captured[snap.expert_id] = snap.fleet_capture_tokens
                for key, _snapshot in snapshots:
                    self._pending_keys.add(key)
                    self._record_cohort_captured_version(key, int(_snapshot.base_version))
                # Token-keyed cadence accounting: the capture anchor is also
                # the evidence-token mark (one device op per layer runtime,
                # only for evidence that actually entered the pipeline).
                _marks: dict[int, list[int]] = {}
                for _ri, _ei, _k3 in entries:
                    _marks.setdefault(int(_ri), []).append(int(_ei))
                for _ri, _eids in _marks.items():
                    _mark = getattr(
                        self.bridge.coordinator.runtimes[_ri], "mark_fold_tokens", None
                    )
                    if _mark is not None:
                        _mark(_eids)
                self._metrics["captured"] = (
                    self._metrics.get("captured", 0.0) + float(len(snapshots))
                )
                self._metrics["evidence_batches"] = (
                    self._metrics.get("evidence_batches", 0.0) + 1.0
                )
        _cap_t3 = _time_cap.perf_counter()
        self._metrics["capture_pack_ms"] = (
            self._metrics.get("capture_pack_ms", 0.0)
            + (_cap_t2 - _cap_t1) * 1000.0 + _fallback_ms
        )
        self._metrics["capture_submit_ms"] = (
            self._metrics.get("capture_submit_ms", 0.0)
            + (_cap_t3 - _cap_t2) * 1000.0 - _fallback_ms
        )
        self._metrics["capture_keys"] = (
            self._metrics.get("capture_keys", 0.0)
            + float(sum(len(_entries) for _owner, _entries in _rotation))
        )
        # R37 A2 pool telemetry, always present so a dashboard never has to
        # tell "off" from "missing": `capture_pack_wait_ms` is the lane's
        # single event wait behind the staged D2H copies (already inside
        # capture_pack_ms), `capture_pool_fallbacks` counts tensors that had
        # to take the old blocking `.cpu()` because no slot was free.
        _pool_stats = getattr(self.bridge, "capture_pool_stats", None) or {}
        self._metrics["capture_pack_wait_ms"] = (
            self._metrics.get("capture_pack_wait_ms", 0.0)
            + float(_pool_stats.get("wait_ms", 0.0))
            - _pool_wait0
        )
        self._metrics["capture_pool_fallbacks"] = (
            self._metrics.get("capture_pool_fallbacks", 0.0)
            + float(_pool_stats.get("fallbacks", 0.0))
            - _pool_fb0
        )

    def _capture_selection(
        self, completed_step: int, owned_only: bool = False
    ) -> "_CaptureSelection | None":
        """Which keys this poll captures, grouped by owner, in capture order.

        R37 A2 build fast path. The selection algorithm is UNCHANGED -- same
        filters in the same order, same metrics, same sort keys, same
        reservation and the same truncation -- but the per-expert host work
        it used to pay is gone:

          * `runtime.due_experts()` is vectorised (see
            FederatedReLoRALayerRuntime.due_experts): the pre-A2 loop read
            `frozen_experts[e]` one element at a time from a CUDA tensor,
            i.e. one blocking D2H per expert per poll (E*layers of them), and
            in token mode re-derived `stage_schedule()` per expert. It also
            short-circuits in O(1) for a runtime with nothing due.
          * the scalar tensor reads inside the candidate loop
            (`base_versions[e]`, `last_fold_steps[e]`) are hoisted to ONE
            `.tolist()` per runtime, and the loop invariants
            (`_capture_admission_owned_only`, `unrepaired_offnode_keys`,
            `reset_capture_blocked`, world/composer ids) are bound once.

        Returns None for the two pre-A2 early exits that record no build
        time (evidence hold, zero budget).
        """
        import os as _os

        hold = getattr(self, "_evidence_hold", None)
        if hold is not None and bool(hold()):
            self._metrics["capture_skipped_quarantine"] = (
                self._metrics.get("capture_skipped_quarantine", 0.0) + 1.0
            )
            return None
        self._refresh_wedged_pending(completed_step)
        remaining = self.config.max_capture_per_poll
        if remaining <= 0:
            return None
        peer_headroom = min(remaining, self._capture_headroom())
        # Own-column snapshots have a separate bounded reservation (at most
        # max_capture_per_poll keys); peers retain their ordinary credits.
        # ASYNC_EXPERT_LANE_V2 §2.2: per-owner-lane in-flight bound. The
        # global pending cap alone lets one slow/wedged owner lane absorb
        # the entire budget and starve every other lane's admission (the
        # ~2048-plateau saturation of 2026-08-17). Credits are simply the
        # complement of the lane's current pending population; they return
        # when installs retire pending keys. Admission per lane can then
        # never outrun that lane's service rate by more than the bound.
        lane_cap = int(
            _os.environ.get(
                "MESH_FEDERATED_RELORA_MAX_PENDING_PER_LANE", "0"
            )
            or 0
        )
        if lane_cap <= 0:
            global_cap = int(
                _os.environ.get(
                    "MESH_FEDERATED_RELORA_MAX_PENDING_KEYS", "256"
                )
                or 256
            )
            lane_cap = max(
                8, global_cap // owner_phase_modulus(self.world_size)
            )
        # A lane is an owner: the sealed owner slot count where the learner's entry installed
        # owner slots, else the ownership modulus as before (``owner_phase_modulus``).  A
        # learner's ``world_size`` is not a number of owners (under the learner tier: its leased
        # composer id plus one), and with it every expert id was a lane and a batch of its own.
        _lane_modulus = owner_phase_modulus(self.world_size)
        lane_pending: dict[int, int] = {}
        for pending_key in self._pending_keys:
            lane = int(pending_key.expert_id) % _lane_modulus
            lane_pending[lane] = lane_pending.get(lane, 0) + 1
        due: list = []
        phase_owner = owner_phase_id(completed_step, self.world_size)
        _phase_modulus = owner_phase_modulus(self.world_size)
        # Loop invariants, bound once (identical values, no per-key lookup).
        _world = self.world_size
        _me = self.composer_id
        _pending = self._pending_keys
        _promotion_frozen = self._promotion_frozen_keys
        _coordinator = self.bridge.coordinator
        _runtimes = _coordinator.runtimes
        _unrepaired = _coordinator.unrepaired_offnode_keys
        _reset_blocked = self.bridge.reset_capture_blocked
        _owned_only_admission = bool(
            getattr(self, "_capture_admission_owned_only", False)
        )
        # A learner under trusted owner hosts with a sealed expert lane of its own
        # (mesh/runtime/expert_learner_lane.py) captures every due expert: the owner-phase walk is
        # over the ownership modulus, which for such a learner is its own composer id plus one.
        _phase_off = bool(getattr(self, "_capture_owner_phase_off", False))
        _scanned = 0
        for runtime_index, runtime in enumerate(_runtimes):
            due_ids = runtime.due_experts(completed_step)
            if not due_ids:
                # Nothing due in this layer: no tolist(), no cadence read.
                continue
            _scanned += len(due_ids)
            cadence = runtime.fold_cadence(completed_step)
            _token_mode = bool(runtime.config.fold_every_tokens)
            _layer = runtime.layer_ordinal
            # ONE host read per runtime instead of one per candidate: both
            # tensors are CPU-resident and only this poll reads them here.
            _base_versions = runtime.base_versions.tolist()
            _last_folds = runtime.last_fold_steps.tolist()
            for expert_id in due_ids:
                # Owner comparison must ride the same modulus as
                # owner_phase_id: `eid % world` against a modulus-cycled
                # phase id would silently exclude every expert whose raw id
                # exceeds the modulus from capture (owner-phase starvation).
                if not _token_mode and _OWNER_PHASE and not _phase_off and int(expert_id) % _phase_modulus != phase_owner:
                    # counted: a due expert that waits for its owner's phase (every composer captures one
                    # owner's experts a step) must be told apart from a learner with nothing due
                    self._metrics["capture_waiting_owner_phase"] = (
                        self._metrics.get("capture_waiting_owner_phase", 0.0) + 1.0
                    )
                    continue
                key = ExpertStateKey(_layer, expert_id)
                if _physical_owner_of(expert_id, _world, layer_index=key.layer_index) < 0:
                    # A2-10: no capture/queue for nonpublishing blocks; other
                    # blocks and verified cached forward state keep running.
                    self._note_capture_gate(key, "block_inactive", completed_step)
                    continue
                if self._key_quarantined(key) or key in _pending:
                    self._note_capture_gate(
                        key,
                        "quarantined" if self._key_quarantined(key) else "pending",
                        completed_step,
                    )
                    continue
                if _owned_only_admission and _physical_owner_of(expert_id, _world, layer_index=key.layer_index) != _me:
                    continue
                if self._box_evidence_skip(runtime, expert_id, key):
                    self._note_capture_gate(key, "box_skip", completed_step)
                    continue
                if key in _promotion_frozen:
                    self._metrics["capture_promotion_frozen"] = (
                        self._metrics.get("capture_promotion_frozen", 0.0) + 1.0
                    )
                    self._note_capture_gate(key, "promotion_frozen", completed_step)
                    continue
                if _reset_blocked(key):
                    # Filtered BEFORE the lane check/debit (Review ae65 r10
                    # #5): a blocked key must not consume lane credit, or
                    # at lane_cap=1 it starves the unblocked key behind it.
                    self._metrics["capture_reset_blocked"] = (
                        self._metrics.get("capture_reset_blocked", 0.0) + 1.0
                    )
                    self._note_capture_gate(key, "reset", completed_step)
                    continue
                if self._capture_delta_inflight_blocked(key):
                    # Same placement rule: no lane credit for a waiting key.
                    self._metrics["capture_delta_inflight_blocked"] = (
                        self._metrics.get("capture_delta_inflight_blocked", 0.0)
                        + 1.0
                    )
                    self._note_capture_gate(key, "delta_pin", completed_step)
                    continue
                _lane = int(expert_id) % _lane_modulus
                own_token_key = _token_mode and (
                    _physical_owner_of(expert_id, _world, layer_index=key.layer_index) == _me)
                if not own_token_key and lane_pending.get(_lane, 0) >= lane_cap:
                    self._metrics["capture_lane_backpressure"] = (
                        self._metrics.get("capture_lane_backpressure", 0.0)
                        + 1.0
                    )
                    self._note_capture_gate(key, "backpressure", completed_step)
                    continue
                if (
                    runtime_index,
                    expert_id,
                ) in _unrepaired:
                    # Legacy resume left this key's bank at seed
                    # quantization; adapters trained against it are
                    # wrong-base evidence. Capture resumes at the first
                    # authoritative install (owner keyframe).
                    self._metrics["capture_skipped_unrepaired"] = (
                        self._metrics.get("capture_skipped_unrepaired", 0.0)
                        + 1.0
                    )
                    self._note_capture_gate(key, "unrepaired", completed_step)
                    continue
                if not self._in_evidence_cohort(
                    _layer,
                    expert_id,
                    int(_base_versions[expert_id]),
                ):
                    continue
                if self._should_skip_already_captured_cohort_version(
                    key,
                    base_version=int(_base_versions[expert_id]),
                    owner_id=_physical_owner_of(expert_id, _world, layer_index=_layer),
                ):
                    self._metrics["capture_skipped_already_contributed_version"] = (
                        self._metrics.get("capture_skipped_already_contributed_version", 0.0)
                        + 1.0
                    )
                    continue
                # phase dispersion: a never-captured key waits for its hash
                # slot within the cadence window. Without this, start-step
                # alignment makes every key due in ONE burst and the
                # capture-anchored cadence preserves that convoy forever --
                # measured as owner-ordered cohort completion (box-A always
                # first, box-C always last) compounding into a 6x fold-rate
                # asymmetry. Dispersed, the fleet flows ~keys/cadence per
                # step and cohorts complete in a step or two.
                last_fold_step = int(_last_folds[expert_id])
                age = int(completed_step) - last_fold_step
                self._record_capture_age(age, last_fold_step)
                # NO phase gate here. Deterministic ordering below is the
                # rendezvous mechanism and a strictly better one: every
                # composer sorts the same list the same way and takes the same
                # prefix, with no timing constraint at all. Gating on a slot as
                # WELL only throttles -- a slot holds ~78 due keys against ~35
                # capture capacity, so whatever loses that race waits a full
                # cadence for its next chance. Measured, that cut folds to
                # 225/400 steps against 658 for the ungated runs and put the
                # loss trajectory ~1.7% behind at step 430.
                due.append((age, runtime_index, expert_id, key))
                # Optimistic within-poll debit: over-counts entries the
                # budget truncates below, which only errs conservative.
                lane_pending[_lane] = lane_pending.get(_lane, 0) + 1
        self._metrics["capture_due_scanned"] = (
            self._metrics.get("capture_due_scanned", 0.0) + float(_scanned)
        )
        span = _CAPTURE_RANK_MODULUS
        roster_size = sum(
            runtime.n_experts for runtime in _runtimes
        )
        reserve_slots = max(
            1, int(self.config.max_capture_per_poll * _OWNER_CAPTURE_RESERVE)
        )
        shared_budget = max(1, self.config.max_capture_per_poll - reserve_slots)
        stride = max(1, (span * shared_budget) // max(1, roster_size)) | 1
        if _OWNER_PHASE:
            # One owner shard this step. Sort is fleet-identical; the
            # budget should cover the whole slice (384 > 160 at E160/C32).
            due.sort(key=lambda item: (item[3].layer_index, item[2]))
        else:
            rotation = (int(completed_step) * stride) % span
            due.sort(
                key=lambda item: (
                    (self._capture_phase(item[3].layer_index, item[2], span) + rotation)
                    % span,
                    item[3].layer_index,
                    item[2],
                )
            )
        # Reserve BEFORE key truncation, including owner-phase token mode.
        # Rotate layers independently of the fixed expert/phase ordering.
        owned = [item for item in due if
                 _runtimes[item[1]].config.fold_every_tokens
                 and _physical_owner_of(item[2], _world, layer_index=item[3].layer_index) == _me]
        layer_count = max(1, len(_runtimes))
        cursor = getattr(self, "_owner_capture_cursor", 0)
        owned.sort(key=lambda item: ((item[1] - cursor) % layer_count, item[2]))
        own_keys = {item[3] for item in owned}
        due = owned + [item for item in due if item[3] not in own_keys]
        if owned_only:
            # closed admission: the reservation only (bounded by reserve_slots); peers wait
            due = owned
            remaining = min(remaining, reserve_slots)
            peer_headroom = 0
            self._metrics["capture_owner_reserved_under_backpressure"] = (
                self._metrics.get("capture_owner_reserved_under_backpressure", 0.0) + 1.0
            )
        if int(completed_step) % 100 == 0 and due:
            _safe_print(
                f"capture_xray step={completed_step} due={len(due)} "
                f"pending={len(self._pending_keys)} "
                f"owned_due={sum(1 for it in due if _physical_owner_of(it[2], _world, layer_index=it[3].layer_index) == _me)} "
                f"max_age={max(it[0] for it in due)} "
                f"never_folded={sum(1 for it in due if it[0] >= int(completed_step))} "
                f"stride={stride}",
                flush=True,
            )
        groups: dict = {}
        for age, runtime_index, expert_id, key in due:
            if remaining <= 0:
                break
            if key not in own_keys:
                if peer_headroom <= 0:
                    continue
                peer_headroom -= 1
            # Reset-blocked keys were filtered before any credit debit.
            owner = int(expert_id) % _lane_modulus
            groups.setdefault(owner, []).append((runtime_index, expert_id, key))
            remaining -= 1
        _rotation = sorted(
            groups.items(),
            key=lambda kv: (
                _physical_owner_of(kv[1][0][1], _world, layer_index=kv[1][0][2].layer_index) != _me,
                (kv[0] + int(completed_step)) % _lane_modulus,
            ),
        )
        return _CaptureSelection(
            rotation=_rotation,
            own_keys=own_keys,
            layer_count=layer_count,
            scanned=_scanned,
        )

    def _observed_cycle_steps(self) -> float:
        """EMA of how many steps a key actually waits between captures.

        Seeded at 0 so the nominal-cadence floor governs until there is real
        evidence, and updated only from keys that have folded before -- a
        never-folded key's age is measured from step 0 and would inflate this
        into uselessness, the same trap the bypass itself fell into.
        """
        return float(getattr(self, "_cycle_ema", 0.0))

    def _record_capture_age(self, age: int, last_fold_step: int) -> None:
        if int(last_fold_step) <= 0 or age < 0:
            return
        prior = float(getattr(self, "_cycle_ema", 0.0))
        self._cycle_ema = age if prior <= 0.0 else 0.98 * prior + 0.02 * age
        self._metrics["capture_cycle_steps_est"] = float(self._cycle_ema)

    def _filter_and_subsample_owner_roster(self, key, base_version: int, roster):
        """Verify contributor cohort membership and deterministically cap peer rows to O(k).

        Returns ``(kept_roster, unselected_valid_rows, rejected_non_cohort_rows)``.
        - When ``MESH_FEDERATED_RELORA_EVIDENCE_SAMPLE > 0`` and
          ``MESH_FEDERATED_RELORA_OWNER_VERIFY_COHORT != "0"`` (default ON), non-owner
          submissions outside the deterministic cohort for ``(key, ev.base_version)``
          are rejected so a learner cannot bypass contributor sampling.
        - Valid peer rows above ``MESH_FEDERATED_RELORA_OWNER_MAX_CONTRIBUTORS`` are
          returned in ``unselected_valid_rows`` rather than silently destroyed so the
          caller can restore them on fold deferral or explicitly account for them.
        """
        from mesh.runtime.expert_sync_scale import (
            owner_max_contributors,
            select_evidence_contributors,
        )
        from mesh.runtime.legacy_expert_profile import extract_expert_lane_policy

        if not roster:
            return tuple(), tuple(), tuple()
        present = [ev for ev in roster if ev is not None]
        if not present:
            return tuple(), tuple(), tuple()

        pol = extract_expert_lane_policy(getattr(self, "_expert_policy", None))
        verify_cohort = bool(pol.sample_k > 0 and pol.owner_verify_cohort)
        owner_cid = int(self.composer_id)
        valid_rows = []
        rejected_rows = []
        for ev in present:
            cid = int(ev.manifest.composer_id)
            if verify_cohort and cid != owner_cid:
                ev_base = int(getattr(ev.manifest, "base_version", base_version))
                if not FederatedReLoRAAsyncController._composer_in_evidence_cohort(
                    self, int(key.layer_index), int(key.expert_id), ev_base, cid,
                ):
                    rejected_rows.append(ev)
                    continue
            valid_rows.append(ev)

        if rejected_rows:
            self._metrics["owner_evidence_non_cohort_rejected"] = (
                self._metrics.get("owner_evidence_non_cohort_rejected", 0.0)
                + float(len(rejected_rows))
            )

        max_peers = owner_max_contributors(pol)
        if max_peers <= 0 or len(valid_rows) <= max_peers + 1:
            return tuple(valid_rows), tuple(), tuple(rejected_rows)

        try:
            min_clients = max(
                1,
                int(os.environ.get("MESH_FEDERATED_RELORA_ROBUST_MERGE_MIN_CLIENTS", "4") or 4),
            )
        except ValueError:
            min_clients = 4
        by_cid = {}
        for ev in valid_rows:
            cid = int(ev.manifest.composer_id)
            by_cid[cid] = ev
        chosen_ids = select_evidence_contributors(
            by_cid.keys(),
            owner_id=owner_cid,
            layer_ordinal=int(key.layer_index),
            expert_id=int(key.expert_id),
            base_version=int(base_version),
            max_peers=max_peers,
            min_clients_floor=min_clients,
        )
        chosen_set = set(chosen_ids)
        kept = tuple(by_cid[cid] for cid in chosen_ids)
        unselected = tuple(ev for ev in valid_rows if int(ev.manifest.composer_id) not in chosen_set)
        if unselected:
            self._metrics["owner_evidence_subsampled_dropped"] = (
                self._metrics.get("owner_evidence_subsampled_dropped", 0.0) + float(len(unselected))
            )
            self._metrics["owner_evidence_subsampled_kept"] = (
                self._metrics.get("owner_evidence_subsampled_kept", 0.0) + float(len(kept))
            )
        return kept, unselected, tuple(rejected_rows)

    def _subsample_owner_roster(self, key, base_version: int, roster):
        """Compatibility wrapper returning the kept roster after cohort verify + O(k) cap."""
        kept, _unselected, _rejected = FederatedReLoRAAsyncController._filter_and_subsample_owner_roster(
            self, key, base_version, roster,
        )
        return kept

    def _composer_in_evidence_cohort(
        self, layer_ordinal: int, expert_id: int, base_version: int, composer_id: int
    ) -> bool:
        """Whether ``composer_id`` is in the deterministic evidence cohort for ``(key, base_version)``."""
        from mesh.runtime.expert_sync_scale import (
            hash_sample_cohort_member,
            resolve_sampling_fleet_size,
        )
        from mesh.runtime.legacy_expert_profile import extract_expert_lane_policy

        from mesh.runtime.legacy_expert_profile import DEFAULT_EXPERT_LANE_POLICY

        pol = extract_expert_lane_policy(getattr(self, "_expert_policy", None))
        if bool(getattr(pol, "census", False)):
            # The cohort is drawn from the validators' signed census of live learners
            # (mesh/runtime/expert_census.py), not from this composer's world size.
            return FederatedReLoRAAsyncController._census_cohort_member(
                self, pol, layer_ordinal, expert_id, base_version, composer_id)
        # Nothing sealed: the base commit's cohort (sample size from the process
        # environment, the roster's own size, the first k of the hash ranking).
        unsealed = pol is DEFAULT_EXPERT_LANE_POLICY
        k = _evidence_sample(None) if unsealed else int(pol.sample_k)
        world = max(1, int(getattr(self, "world_size", 1))) if unsealed else resolve_sampling_fleet_size(
            pol, fallback_world_size=max(1, int(getattr(self, "world_size", 1)))
        )
        if k <= 0 or k >= world - 1:
            return True
        owner = _physical_owner_of(expert_id, world, layer_index=layer_ordinal)
        cid = int(composer_id)
        if cid == owner:
            return True
        sample_mode = "rank" if unsealed else str(pol.sample_mode or "hash_prob").strip().lower()
        if not unsealed and (cid < 0 or cid >= world or sample_mode == "hash_prob"):
            return hash_sample_cohort_member(
                layer_ordinal=layer_ordinal,
                expert_id=expert_id,
                base_version=base_version,
                composer_id=cid,
                owner_id=owner,
                sample_k=k,
                fleet_size=world,
            )
        import hashlib as _hashlib

        seed = f"{layer_ordinal}:{expert_id}:{base_version}".encode()

        def _rank_of(composer: int) -> int:
            digest = _hashlib.blake2b(
                seed + composer.to_bytes(4, "big"), digest_size=8
            ).digest()
            return int.from_bytes(digest, "big")

        cohort = sorted(
            (c for c in range(world) if c != owner), key=_rank_of
        )[:k]
        return cid in cohort

    def _census_cohort_member(self, pol, layer_ordinal: int, expert_id: int, base_version: int, composer_id: int) -> bool:
        """A learner's own answer under a sealed census.  ``expert_census_provider`` (set by the
        binding: the census records the learner's relays showed it, verified against the sealed
        validator quorum) gives the newest census; while there is none everybody is in, as
        without the key.  The learner's count of a version's re-draws starts at the first census
        epoch at which it considered the version (``expert_census.LearnerCohortBook``)."""
        from mesh.runtime import expert_census as _EC

        rule = _EC.census_policy(pol)
        if rule is None:
            return True
        book = getattr(self, "_census_cohort_book", None)
        if book is None or book.rule != rule:
            book = self._census_cohort_book = _EC.LearnerCohortBook(rule)
        provider = getattr(self, "expert_census_provider", None)
        census = None
        if callable(provider):
            try:
                census = provider()
            except Exception:  # noqa: BLE001 - no census is "everybody", never a failed step
                census = None
        return book.member(census, layer_ordinal=int(layer_ordinal), expert_id=int(expert_id),
                           base_version=int(base_version), composer_id=int(composer_id))

    def _in_evidence_cohort(
        self, layer_ordinal: int, expert_id: int, base_version: int
    ) -> bool:
        """Whether THIS composer contributes evidence for this key version.

        A due expert this composer is not sampled for is counted
        (``capture_skipped_not_in_cohort``) and, while this composer has never been
        sampled for anything, said in the log: a learner that captures nothing because
        of the sampling must not look like a learner with nothing to do."""
        took = FederatedReLoRAAsyncController._composer_in_evidence_cohort(
            self, layer_ordinal, expert_id, base_version, int(self.composer_id),
        )
        metrics = getattr(self, "_metrics", None)
        if not isinstance(metrics, dict):
            return took
        if took:
            metrics["capture_in_cohort"] = metrics.get("capture_in_cohort", 0.0) + 1.0
            return True
        skipped = metrics["capture_skipped_not_in_cohort"] = metrics.get("capture_skipped_not_in_cohort", 0.0) + 1.0
        if not metrics.get("capture_in_cohort", 0.0) and (skipped == 1.0 or skipped % 256.0 == 0.0):
            import json

            _safe_print(
                "evidence_cohort_never_sampled=" + json.dumps({
                    "composer_id": int(self.composer_id), "due_and_not_sampled": int(skipped),
                    "sampling": FederatedReLoRAAsyncController._evidence_sampling_summary(self),
                }, sort_keys=True))
        return False

    def _evidence_sampling_summary(self) -> dict:
        """The sampling this composer applies to its own captures (for the log)."""
        from mesh.runtime.expert_sync_scale import resolve_sampling_fleet_size
        from mesh.runtime.legacy_expert_profile import DEFAULT_EXPERT_LANE_POLICY, extract_expert_lane_policy

        pol = extract_expert_lane_policy(getattr(self, "_expert_policy", None))
        world = max(1, int(getattr(self, "world_size", 1)))
        if bool(getattr(pol, "census", False)):
            from mesh.runtime import expert_census as _EC

            provider = getattr(self, "expert_census_provider", None)
            try:
                census = provider() if callable(provider) else None
            except Exception:  # noqa: BLE001
                census = None
            book = getattr(self, "_census_cohort_book", None)
            out = _EC.census_summary(_EC.census_policy(pol), census)
            out.update({"fleet_size": int(getattr(census, "learners", 0) or 0), "fleet_size_from": "census",
                        "census_provider": bool(callable(provider)),
                        "asked_without_a_census": int(getattr(book, "without_a_census", 0) or 0)})
            return out
        if pol is DEFAULT_EXPERT_LANE_POLICY:
            k, fleet, source = _evidence_sample(None), world, "world_size"
        else:
            k, fleet = int(pol.sample_k), resolve_sampling_fleet_size(pol, fallback_world_size=world)
            source = ("sealed_fleet_size" if pol.sample_fleet_size else
                      "owner_slots" if fleet != world or int(getattr(pol, "owner_host_slots", 0) or 0) == fleet
                      else "world_size")
        return {"sample_k": int(k), "fleet_size": int(fleet), "fleet_size_from": source,
                "census": bool(k <= 0 or k >= fleet - 1)}

    def _should_skip_already_captured_cohort_version(
        self, key, *, base_version: int, owner_id: int
    ) -> bool:
        """Under sampled cohort mode (sample_k > 0), a non-owner learner contributes
        at most once per (key, base_version) so deferred cold experts never re-upload
        stale duplicate evidence while waiting for the next version promotion."""
        if _sealed_evidence_sample(getattr(self, "_expert_policy", None)) <= 0:
            return False
        if int(owner_id) == int(self.composer_id):
            return False
        rec = getattr(self, "_cohort_captured_version", None)
        if not rec:
            return False
        return rec.get(key) == int(base_version)

    def _record_cohort_captured_version(self, key, base_version: int) -> None:
        if _sealed_evidence_sample(getattr(self, "_expert_policy", None)) <= 0:
            return
        rec = getattr(self, "_cohort_captured_version", None)
        if rec is None:
            rec = {}
            self._cohort_captured_version = rec
        rec[key] = int(base_version)

    @staticmethod
    def _capture_phase(layer_ordinal: int, expert_id: int, cadence: int) -> int:
        """The step phase, mod cadence, at which every composer captures a key.

        Both coprime-ish multipliers matter: keying on expert_id alone puts all
        32 layers of an expert in one slot, which re-creates the convoy this
        exists to break.
        """
        if cadence < 1:
            return 0
        return (int(expert_id) * 7919 + int(layer_ordinal) * 104729) % cadence

    def _capture_phase_open(
        self,
        layer_ordinal: int,
        expert_id: int,
        cadence: int,
        completed_step: int,
        last_fold_step: int,
    ) -> bool:
        """Whether this key may be captured now.

        A fold is an N-way RENDEZVOUS: the owner can only merge once every
        composer has captured the SAME key at the SAME base version. Choosing
        by locally observed age makes that choice local, so the orderings drift
        apart and cohorts stall -- measured at 16-17 of 24 participants, with a
        whole node absent from 40 of 40 sampled cohorts, holding the effective
        fold cadence at ~62 steps against a configured 32. Nothing was slow:
        all three nodes shipped within 0.4% of the same evidence bytes.

        Deriving the capture step from the KEY instead makes every composer
        pick the same key on the same step with no coordination traffic. This
        was already used to disperse the first capture; the bug was letting
        steady state fall back to local age.

        Badly overdue keys bypass the phase so a missed slot cannot cost a
        whole extra cadence, and starvation stays bounded. That bypass applies
        ONLY to keys that have folded before: a never-folded key has
        last_fold_step 0, so its "age" is just the step number and every such
        key looks maximally overdue from step 2*cadence onward. Measured, that
        fired 82,714 times and swallowed the phase gate entirely -- capture
        fell back to local age ordering (the bug this exists to fix) while ALSO
        capturing off-phase, which skewed base versions and discarded live
        contributions at lag 1. A key that has never folded is not late; it is
        waiting its turn.
        """
        if cadence < 1:
            return True
        import os as _os

        if _os.environ.get("MESH_FEDERATED_RELORA_CAPTURE_PHASE", "1") == "0":
            # Operator escape hatch: fall back to pure age-ordered capture.
            # Keeps a bad schedule from being unrecoverable without a rebuild.
            return True
        overdue = max(
            1,
            int(
                _os.environ.get(
                    "MESH_FEDERATED_RELORA_PHASE_OVERDUE_CADENCES", "2"
                )
            ),
        )
        age = int(completed_step) - int(last_fold_step)
        # Measure the bypass against the cycle the fleet can ACTUALLY sustain,
        # not the configured one. With ~2,500 keys and ~35 captures/step at
        # cadence 32, one window admits ~1,120 captures -- less than half the
        # roster -- so a 2x32=64 step bypass is shorter than any real fold
        # cycle and every folded key is permanently "overdue". Measured, that
        # let the gate loosen from 232 bypasses at step 128 to ~34,000 by step
        # 459. The observed age at capture is the honest scale here; it tracks
        # whatever throughput the fleet has, so the bypass stays an exception
        # instead of becoming the rule.
        floor = overdue * max(1, int(cadence))
        window = max(floor, int(overdue * self._observed_cycle_steps()))
        if int(last_fold_step) > 0 and age > window:
            self._metrics["capture_phase_overdue"] = (
                self._metrics.get("capture_phase_overdue", 0.0) + 1.0
            )
            return True
        return int(completed_step) % cadence == self._capture_phase(
            layer_ordinal, expert_id, cadence
        )

    def _capture_headroom(self) -> int:
        """How many more keys may be captured before snapshots must stop.

        A captured key holds a cloned factor-row tensor on the GPU until
        authoritative state for that expert activates and retires it. That is
        correct while the state plane flows, and unbounded when it does not:
        a stalled receive plane took pending keys past 2,000 and ~4 GB of
        snapshots, which is what actually exhausted the 32 GB cards -- the
        backbone allocation that raised the OutOfMemoryError merely happened
        to be the next one requested.

        Capture therefore yields to the ceiling instead of the mesh dying.
        Progress on already-pending keys continues, and capture resumes on its
        own as soon as activations start retiring snapshots again.
        """
        import os as _os

        cap = int(_os.environ.get("MESH_FEDERATED_RELORA_MAX_PENDING_KEYS", "256"))
        if cap <= 0:
            return self.config.max_capture_per_poll
        headroom = cap - len(self._pending_keys)
        if headroom <= 0:
            self._metrics["capture_pending_backpressure"] = (
                self._metrics.get("capture_pending_backpressure", 0.0) + 1.0
            )
            return 0
        return headroom

    def _capture_admission_open(self) -> bool:
        """WS-B F5 admission coupling (MESH_FEDERATED_RELORA_AGE_PAUSE_V2=1).

        When the evidence publisher's backlog (queued + in flight) exceeds
        the threshold, capture skips this poll: the capture cadence slows
        until arrival <= service, so backlog -- and the age pause that
        exists to burn it down -- stops building in the first place.
        Default OFF: always open, byte-identical admission.
        """
        import os as _os

        # ASYNC_EXPERT_LANE_V2 §2.2: service-coupled admission is the
        # default under the v2 fold trigger -- capture cadence slows until
        # arrival <= service so backlog cannot build. The legacy trigger
        # keeps the historical opt-in default.
        _admission_default = (
            "1"
            if _os.environ.get(
                "MESH_FEDERATED_RELORA_FOLD_TRIGGER", "v2"
            ).strip().lower()
            != "legacy"
            else "0"
        )
        if (
            _os.environ.get(
                "MESH_FEDERATED_RELORA_AGE_PAUSE_V2", _admission_default
            )
            != "1"
        ):
            return True
        threshold = int(
            _os.environ.get(
                "MESH_FEDERATED_RELORA_AGE_PAUSE_QUEUE_MAX", "8"
            )
        )
        if threshold <= 0:
            return True
        # Finding #18: admission must see the real ARTIFACT backlog, not
        # container count -- an evidence batch collapses many rows into one
        # queue item, and prereduce counts a row "sent" the moment it hits
        # the local spool. backlog_artifacts expands batch members; the
        # spool count adds rows durably on this node's floor but not yet
        # across the WAN.
        depth = int(self.evidence_publisher.backlog_artifacts)
        if self._prereduce_enabled:
            try:
                from pathlib import Path as _Path

                depth += sum(
                    1 for _ in _Path(self._prereduce_dir).glob("*.fhe")
                )
            except OSError:
                pass
        if depth <= threshold:
            return True
        self._metrics["capture_admission_skips"] = (
            self._metrics.get("capture_admission_skips", 0.0) + 1.0
        )
        self._metrics["capture_admission_depth_max"] = max(
            self._metrics.get("capture_admission_depth_max", 0.0),
            float(depth),
        )
        return False

    def _capture_due(self, completed_step: int) -> None:
        lane = getattr(self, "restart_drain_lane", None)
        if lane is not None:
            lane.poll(completed_step)
        if not FederatedReLoRAAsyncController.fold_policy_ready(self, completed_step):
            return
        import os as _os

        # Tier-1 hybrid (ASYNC_EXPERT_LANE_V2): after intra-node adapter
        # consensus, every rank on the node holds identical adapters, so
        # only the node leader ships evidence — the async lane sees ONE
        # composer per node, dividing per-key pipeline load by node span.
        if _os.environ.get("MESH_TIER1_LEADER_CAPTURE", "0") == "1":
            _span = int(_os.environ.get("MESH_TIER1_NODE_SPAN", "8") or 8)
            if int(self.composer_id) % max(1, _span) != 0:
                return
        if not self._capture_admission_open():
            # r33 round 2: publisher backlog throttles PEER capture (arrival <= service), but the
            # composer's own column keeps its bounded reservation: an owner starved of its own
            # capture is the 2026-09-20 cascade.
            if _os.environ.get("MESH_FEDERATED_RELORA_BATCH_EVIDENCE", "1") == "1":
                return self._capture_due_batched(completed_step, owned_only=True)
            self._capture_admission_owned_only = True   # legacy path: peers wait, own column proceeds
        else:
            self._capture_admission_owned_only = False
        if _os.environ.get("MESH_FEDERATED_RELORA_BATCH_EVIDENCE", "1") == "1":
            return self._capture_due_batched(completed_step)
        self._refresh_wedged_pending(completed_step)
        remaining = self.config.max_capture_per_poll
        if remaining <= 0:
            return
        # r33 (unbatched capture reservation): the composer's OWN column keeps a bounded
        # reservation beyond the pending headroom, exactly like the batched path (an owner
        # starved of its own capture by peer backlog is the 2026-09-20 cascade); peers use the
        # headroom only, and none of it under closed admission.
        reserve_slots = max(1, int(self.config.max_capture_per_poll * _OWNER_CAPTURE_RESERVE))
        own_remaining = min(remaining, reserve_slots)
        peer_remaining = 0 if getattr(self, "_capture_admission_owned_only", False) else min(
            remaining, self._capture_headroom())
        if own_remaining <= 0 and peer_remaining <= 0:
            return
        # the own column is visited FIRST so its reservation can never be consumed by earlier peers;
        # the total never exceeds max_capture_per_poll (Review follow-up: the loop guard below)
        _due_order = []
        for runtime_index, runtime in enumerate(self.bridge.coordinator.runtimes):
            for expert_id in runtime.due_experts(completed_step):
                _due_order.append((runtime_index, runtime, expert_id))
        _due_order.sort(key=lambda t: 0 if _physical_owner_of(t[2], self.world_size, layer_index=t[1].layer_ordinal) == self.composer_id else 1)
        for runtime_index, runtime, expert_id in _due_order:
            if True:
                if _physical_owner_of(expert_id, self.world_size, layer_index=runtime.layer_ordinal) < 0:
                    key = ExpertStateKey(runtime.layer_ordinal, expert_id)
                    self._note_capture_gate(key, "block_inactive", completed_step)
                    continue
                if remaining <= 0 or (own_remaining <= 0 and peer_remaining <= 0):
                    return
                _own_column = _physical_owner_of(expert_id, self.world_size, layer_index=runtime.layer_ordinal) == self.composer_id
                if (not _own_column) and peer_remaining <= 0:
                    _why = ("capture_admission_deferred_peer"
                            if getattr(self, "_capture_admission_owned_only", False)
                            else "capture_headroom_deferred_peer")
                    self._metrics[_why] = self._metrics.get(_why, 0.0) + 1.0
                    continue
                if not runtime.config.fold_every_tokens and _OWNER_PHASE and not getattr(
                    self, "_capture_owner_phase_off", False
                ) and not expert_in_owner_phase(
                    expert_id, completed_step, self.world_size
                ):
                    self._metrics["capture_waiting_owner_phase"] = (
                        self._metrics.get("capture_waiting_owner_phase", 0.0) + 1.0
                    )
                    continue
                key = ExpertStateKey(runtime.layer_ordinal, expert_id)
                if self._key_quarantined(key) or key in self._pending_keys:
                    self._note_capture_gate(
                        key,
                        "quarantined" if self._key_quarantined(key) else "pending",
                        completed_step,
                    )
                    continue
                if getattr(self, "_capture_admission_owned_only", False) and _physical_owner_of(expert_id, self.world_size, layer_index=runtime.layer_ordinal) != self.composer_id:
                    # r33 round 4: closed admission on the legacy path too -- peers wait, the
                    # composer's own column keeps its reservation (same rule as the batched path)
                    self._metrics["capture_admission_deferred_peer"] = (
                        self._metrics.get("capture_admission_deferred_peer", 0.0) + 1.0
                    )
                    continue
                if self._box_evidence_skip(runtime, expert_id, key):
                    self._note_capture_gate(key, "box_skip", completed_step)
                    continue
                if (
                    runtime_index,
                    expert_id,
                ) in self.bridge.coordinator.unrepaired_offnode_keys:
                    # Same barrier as the batched path: no evidence from a
                    # seed-reverted bank.
                    self._metrics["capture_skipped_unrepaired"] = (
                        self._metrics.get("capture_skipped_unrepaired", 0.0)
                        + 1.0
                    )
                    self._note_capture_gate(key, "unrepaired", completed_step)
                    continue
                # The batched path relies on deterministic ORDERING rather than
                # a phase gate; this path has no cross-composer ordering to
                # offer, so it keeps the gate. Both must agree about who folds
                # together, and batched evidence is the production default.
                if not runtime.config.fold_every_tokens and not self._capture_phase_open(
                    runtime.layer_ordinal,
                    expert_id,
                    runtime.fold_cadence(completed_step),
                    completed_step,
                    int(runtime.last_fold_steps[expert_id]),
                ):
                    continue
                if key in self._promotion_frozen_keys:
                    self._metrics["capture_promotion_frozen"] = (
                        self._metrics.get("capture_promotion_frozen", 0.0) + 1.0
                    )
                    self._note_capture_gate(key, "promotion_frozen", completed_step)
                    continue
                if self.bridge.reset_capture_blocked(key):
                    # Same reset-safety skip as the batched path.
                    self._metrics["capture_reset_blocked"] = (
                        self._metrics.get("capture_reset_blocked", 0.0) + 1.0
                    )
                    self._note_capture_gate(key, "reset", completed_step)
                    continue
                if self._capture_delta_inflight_blocked(key):
                    self._metrics["capture_delta_inflight_blocked"] = (
                        self._metrics.get("capture_delta_inflight_blocked", 0.0)
                        + 1.0
                    )
                    self._note_capture_gate(key, "delta_pin", completed_step)
                    continue
                snapshot = self.bridge.capture_local_head(
                    runtime_index=runtime_index,
                    expert_id=expert_id,
                )
                prepare_key = self._key_for_snapshot(snapshot)
                submitted = self.evidence_prepare.submit(
                    key=prepare_key,
                    source_step=completed_step,
                    source_epoch=self.bridge.membership_epoch,
                    deadline_step=(
                        completed_step + self.config.upload_deadline_steps
                    ),
                    payload_bytes=int(
                        snapshot.factor_rows.numel()
                        * snapshot.factor_rows.element_size()
                    ),
                    fn=lambda snapshot=snapshot, step=completed_step: (
                        self.bridge.prepare_local_evidence(
                            snapshot,
                            source_step=step,
                            stream=self._evidence_prepare_stream,
                        )
                    ),
                    metadata={
                        "layer_index": key.layer_index,
                        "expert_id": key.expert_id,
                        "base_version": snapshot.base_version,
                        "sequence": snapshot.sequence,
                    },
                )
                if not submitted:
                    self.bridge.discard_local_snapshot(snapshot)
                    return
                self._captured[prepare_key] = snapshot
                if runtime.config.fold_every_tokens:
                    from mesh.runtime.fold_cadence import fleet_clock
                    fleet_clock(runtime).captured[expert_id] = snapshot.fleet_capture_tokens
                self._pending_keys.add(key)
                # NOT a watchdog progress stamp (review finding #4): the
                # TTL refresh re-captures even when installs are dead, so
                # counting capture as progress silences the watchdog in
                # exactly the 900-step stall it exists to catch. Progress =
                # installs retiring pending keys, or owner folds.
                if _own_column and own_remaining > 0:
                    own_remaining -= 1
                    self._metrics["capture_owner_reserved"] = self._metrics.get("capture_owner_reserved", 0.0) + 1.0
                else:
                    peer_remaining -= 1
                remaining -= 1
                self._metrics["captured"] = self._metrics.get("captured", 0.0) + 1.0

    def _poll_evidence_prepare(
        self, completed_step: int, *, allow_current_step: bool = False
    ) -> None:
        # A capture's prepare may finish between capture and this poll's
        # tail, especially while the trainer runs its optimizer alongside
        # the poll lane. Token captures become publishable on the NEXT
        # step: identical boundary inputs must not fold a window one step
        # earlier just because its encoder won that race. Checkpoint drains
        # and the model-safe age recovery pump stay at a fixed step: both
        # must harvest current-step captures to make progress.
        token_mode = any(
            rt.config.fold_every_tokens for rt in self.bridge.coordinator.runtimes
        )
        if token_mode and not (self._checkpoint_draining or allow_current_step):
            ready, failed = self.evidence_prepare.poll(
                completed_step=completed_step, source_step_before=completed_step,
            )
        else:
            ready, failed = self.evidence_prepare.poll(completed_step=completed_step)
        for result in ready:
            snapshot = self._captured.pop(result.key, None)
            if snapshot is None:
                # A fence or drain abandon released this capture while its
                # prepare job was still in the transport (in flight, or
                # completed and awaiting harvest). The snapshots were
                # discarded with the bookkeeping and the prepared result
                # references a store that no longer holds them, so drop it.
                # The failed path below has tolerated exactly this since the
                # drain-abandon fix; the ready path crashed with a KeyError
                # instead (Review fencefix review, finding 1).
                self._metrics["prepare_stale_harvests"] = (
                    self._metrics.get("prepare_stale_harvests", 0.0) + 1.0
                )
                continue
            members = snapshot if isinstance(snapshot, tuple) else (snapshot,)
            from mesh.runtime.fold_cadence import policy_state
            coord = getattr(self.bridge, "coordinator", None)
            state = policy_state(coord)
            if state is not None and any(
                not state.accepts_capture(snap.fold_policy_version, snap.fleet_capture_tokens) for snap in members
            ):
                for snap in members:
                    self.bridge.discard_local_snapshot(snap)
                    _release_pending_gate_if_last_for(self, snap.key)
                self._metrics["prepare_stale_harvests"] = self._metrics.get("prepare_stale_harvests", 0.0) + 1.0
                continue
            for snap in members:
                self._prepare_failure_streaks.pop(snap.key, None)
            prepared = result.value
            if isinstance(prepared, tuple):
                # Batched prepare: publish the whole owner-group as ONE
                # artifact. The container is split back into per-key frames on
                # the receiving side, so inbox/quorum semantics are unchanged.
                batch = _EvidenceBatchArtifact(prepared)
                accepted = self.evidence_publisher.enqueue(
                    batch,
                    priority=float(len(prepared)),
                    deadline_step=(
                        completed_step + self.config.upload_deadline_steps
                    ),
                )
                if accepted:
                    members = tuple(
                        item.encoded.artifact.manifest.idempotency_key
                        for item in prepared
                    )
                    # Terminal batch failures report the WRAPPER identity;
                    # this map lets that release every member (finding #6).
                    self._evidence_batch_members[
                        batch.manifest.idempotency_key
                    ] = members
                    for item in prepared:
                        _ident = item.encoded.artifact.manifest.idempotency_key
                        self._prepared_uploads[_ident] = item
                        self._note_harvested_handle(_ident, item)
                else:
                    for item, snap in zip(prepared, snapshot, strict=True):
                        self.bridge.discard_local_snapshot(snap)
                        _release_pending_gate_if_last_for(self, snap.key)
                    self._metrics["evidence_publish_rejected"] = (
                        self._metrics.get("evidence_publish_rejected", 0.0) + 1.0
                    )
                continue
            identity = prepared.encoded.artifact.manifest.idempotency_key
            accepted = self.evidence_publisher.enqueue(
                prepared.encoded.artifact,
                priority=float(max(1, int(snapshot.assignment_counts[0]))),
                deadline_step=(
                    completed_step + self.config.upload_deadline_steps
                ),
            )
            if not accepted:
                self.bridge.discard_local_snapshot(snapshot)
                _release_pending_gate_if_last_for(self, snapshot.key)
                self._metrics["evidence_queue_rejected"] = (
                    self._metrics.get("evidence_queue_rejected", 0.0) + 1.0
                )
                continue
            self._prepared_uploads[identity] = prepared
            self._note_harvested_handle(identity, prepared)
        for key, _error in failed:
            # A checkpoint abandon clears `_captured` while prepare jobs are
            # still in flight, so by the time one fails its key may legitimately
            # be gone. A bare pop() raised KeyError here and took the process
            # down -- the abandon was releasing the snapshot already, so there
            # is nothing left to release and nothing to report.
            snapshot = self._captured.pop(key, None)
            if snapshot is None:
                self._metrics["evidence_prepare_failed_abandoned"] = (
                    self._metrics.get("evidence_prepare_failed_abandoned", 0.0)
                    + 1.0
                )
                continue
            # A batched prepare stores a TUPLE of snapshots; a single failure
            # must release every member or those keys stay pending forever --
            # the exact starvation this batching exists to fix.
            members = snapshot if isinstance(snapshot, tuple) else (snapshot,)
            for snap in members:
                self.bridge.discard_local_snapshot(snap)
                _release_pending_gate_if_last_for(self, snap.key)
            self._metrics["evidence_prepare_failed"] = (
                self._metrics.get("evidence_prepare_failed", 0.0) + 1.0
            )
            for snap in members:
                self._note_prepare_failure(snap.key, completed_step)

    def _poll_evidence_publisher(self, completed_step: int) -> None:
        completed, failed = self.evidence_publisher.poll(
            completed_step=completed_step
        )
        # Review review 6, F2: a drop enqueued between an early drain and
        # this poll let the SAME identity's completion commit a row that was
        # never sent (spool-dropped sends still report True). A completion
        # visible in THIS poll implies its send returned BEFORE the poll --
        # and the worker enqueues the drop before returning -- so a snapshot
        # of the queue taken here provably covers every dropped identity
        # whose completion we are about to process.
        _dropped_now = set(getattr(self, "_dropped_unspoolable", ()) or ())
        for result in completed:
            if isinstance(result.artifact, _EvidenceBatchArtifact):
                self._evidence_batch_members.pop(
                    result.artifact.manifest.idempotency_key, None
                )
                for item in result.artifact.items:
                    ident = item.encoded.artifact.manifest.idempotency_key
                    if ident in _dropped_now:
                        # Same phantom-commit guard as the single path: a
                        # spool-dropped member of a batch was never sent.
                        continue
                    got = self._prepared_uploads.get(ident)
                    if got is not None:
                        if (
                            self.bridge.commit_local_evidence_upload(got)
                            is False
                        ):
                            self._metrics["evidence_commit_unknown"] = (
                                self._metrics.get("evidence_commit_unknown", 0.0)
                                + 1.0
                            )
                            self._prepared_uploads.pop(ident, None)
                        _retire = getattr(
                            self, "_retire_if_activation_retained", None
                        )
                        if _retire is not None:
                            _retire(ident)
                continue
            identity = result.artifact.manifest.idempotency_key
            if identity in _dropped_now:
                # Spool-dropped, never actually sent: committing the upload
                # would leave a phantom uploaded row that no owner will ever
                # consume. The drain below does the cleanup.
                continue
            if self._finalize_prereduce_ship(identity, delivered=True):
                continue
            prepared = self._prepared_uploads.get(identity)
            if prepared is not None:
                if (
                    self.bridge.commit_local_evidence_upload(prepared)
                    is False
                ):
                    self._metrics["evidence_commit_unknown"] = (
                        self._metrics.get("evidence_commit_unknown", 0.0)
                        + 1.0
                    )
                    # Snapshot already gone: nothing can use this handle.
                    self._prepared_uploads.pop(identity, None)
                _retire = getattr(self, "_retire_if_activation_retained", None)
                if _retire is not None:
                    _retire(identity)
        for identity in failed:
            if self._finalize_prereduce_ship(identity, delivered=False):
                continue
            members = self._evidence_batch_members.pop(identity, None)
            if members is not None:
                # Terminal failure of a BATCH: release every member, or the
                # snapshots/pending keys stay live forever and the stuck-key
                # sweep never reclaims them (finding #6).
                for member_identity in members:
                    _drop_prepared_upload_for(self, member_identity)
                self._metrics["evidence_publish_failed"] = (
                    self._metrics.get("evidence_publish_failed", 0.0)
                    + float(len(members))
                )
                continue
            _drop_prepared_upload_for(self, identity)
            self._metrics["evidence_publish_failed"] = (
                self._metrics.get("evidence_publish_failed", 0.0) + 1.0
            )

        self._drain_dropped_unspoolable()

    def _capture_delta_inflight_blocked(self, key) -> bool:
        """Under node prereduce, hold a non-owner key whose delta is in flight.

        b019 reset-loop fix (2026-09-05). A capture with a delta still
        unacked ships a plain ABSOLUTE (`use_delta` requires no delta in
        flight). Under prereduce that absolute goes DIRECT (absolutes never
        spool) and lands on an owner slot the previous node row staled --
        at best a zero-contribution re-anchor that drops this window's
        increment, at worst (arriving before the node row) a ledger advance
        that evicts the whole node row. Waiting costs nothing but latency:
        the head keeps the full increment and the next delta, captured
        after the ACK, is cumulative. The pin is released by the ACK or by
        the row's eviction (re-anchor ring), so the wait is bounded.
        Owner-side keys and non-prereduce fleets keep the old behaviour --
        their absolute lands on a fresh slot and folds exactly.
        """
        if not getattr(self, "_prereduce_enabled", False):
            return False
        if (
            _physical_owner_of(key.expert_id, self.world_size, layer_index=key.layer_index)
            == self.composer_id
        ):
            return False
        probe = getattr(self.bridge, "delta_in_flight", None)
        if probe is None:
            return False
        return bool(probe(key))

    def _fold_every_steps(self) -> int:
        try:
            runtimes = self.bridge.coordinator.runtimes
            return runtimes[0].fold_cadence(getattr(self, "_poll_step_highwater", 0))
        except Exception:  # noqa: BLE001 - telemetry-grade default
            return 32

    def _boundary_drop_grace_steps(self) -> int:
        """Steps after the first dead-base drop before a (key, base) timer
        escalates (default 4 x fold_every)."""
        try:
            raw = os.environ.get(
                "MESH_FEDERATED_RELORA_BOUNDARY_DROP_GRACE_STEPS", ""
            )
            return max(1, int(raw)) if raw else 4 * self._fold_every_steps()
        except (TypeError, ValueError):
            return 4 * self._fold_every_steps()

    def _lag_repair_relatch_steps(self) -> int:
        """Steps a per-base repair latch holds before strikes may start over
        (default 8 x fold_every; Review b019 round-2 #4)."""
        try:
            raw = os.environ.get(
                "MESH_FEDERATED_RELORA_LAG_REPAIR_RELATCH_STEPS", ""
            )
            return max(1, int(raw)) if raw else 8 * self._fold_every_steps()
        except (TypeError, ValueError):
            return 8 * self._fold_every_steps()

    def _export_boundary_drop_timers(self) -> list:
        timers = getattr(self, "_boundary_drop_timers", None) or {}
        return [
            (
                key.layer_index,
                key.expert_id,
                int(base),
                int(entry.get("first", 0)),
                sorted(int(c) for c in entry.get("senders", ())),
                (
                    int(entry["requested_at"])
                    if entry.get("requested_at") is not None
                    else -1
                ),
                int(entry.get("attempts", 0)),
            )
            for (key, base), entry in timers.items()
        ]

    def _import_boundary_drop_timers(self, payload) -> None:
        timers: dict = {}
        for row in payload or ():
            layer_index, expert_id, base, first, senders = row[:5]
            requested_at = int(row[5]) if len(row) > 5 else -1
            attempts = int(row[6]) if len(row) > 6 else 0
            timers[(ExpertStateKey(int(layer_index), int(expert_id)), int(base))] = {
                "first": int(first),
                "senders": set(int(c) for c in senders),
                "requested_at": requested_at if requested_at >= 0 else None,
                "attempts": attempts,
            }
        self._boundary_drop_timers = timers

    def _repair_outstanding(self, key) -> bool:
        """Whether a repair keyframe for ``key`` is anywhere in the scheduler.

        Round-4 H3/M7: membership in the cross-thread handoff is read under
        its lock (never by iterating the deque); the pump's own queue,
        encode back-off and carried frames count as outstanding; and only
        the LATEST in-flight identity for the key counts -- an obsolete
        older attempt must not suppress future repairs forever.
        """
        with _repair_lock_for(self):
            if key in (getattr(self, "_repair_requested_keys", None) or ()):
                return True
        if key in (getattr(self, "_resume_keyframe_keys", None) or ()):
            return True
        if key in (getattr(self, "_resume_keyframe_carry", None) or {}):
            return True
        # Encode back-off is NOT outstanding work by itself (round-5 M4):
        # a key in back-off is still in the pump queue above; a stale entry
        # left by a later success must not pin the key forever.
        if key in getattr(self, "_resume_keyframe_blocked", ()):
            return True
        return _repair_inflight_latest_for(self, key)

    def _repair_inflight_latest(self, key) -> bool:
        return _repair_inflight_latest_for(self, key)

    def _retry_pinned_restarts(self) -> int:
        """Re-execute failed coordinated restarts FIRST in a mutating poll.

        Round-5 M2: repair pumping and activation both move versions; a
        pinned retry must run before them so its cleanup is anchored to
        the failed install (the pin carries that version regardless).
        """
        pins = getattr(self.bridge, "_restart_epoch_pins", None)
        if not pins:
            return 0
        done = 0
        for key in tuple(pins):
            if self._key_quarantined(key):
                continue
            if self.bridge.retry_pinned_restart(key):
                done += 1
                self._metrics["restart_retry_completed"] = (
                    self._metrics.get("restart_retry_completed", 0.0) + 1.0
                )
        return done

    def _repair_latch_age_from(self, key, requested_at: int) -> int:
        """Step a repair latch ages from: the later of its request and the
        last delivered repair for the key (round-3 M4)."""
        done = getattr(self, "_repair_completed_step", None) or {}
        return max(int(requested_at), int(done.get(key, -1)))

    def _credit_boundary_healing(self, key, roster) -> None:
        """Settle restart-boundary debt for senders folding above the floor.

        Review b019 round-3 H2: healing was inferred at maturity from rows
        still in the inbox, so a sender whose current-base row had already
        been FOLDED during the grace looked unhealed and earned a repair.
        Any row from a sender at a base at/above the ring floor -- taken
        for a fold, refused or not -- proves it installed the boundary.
        """
        timers = getattr(self, "_boundary_drop_timers", None)
        if not timers:
            return
        floor = int(getattr(self.bridge, "_lineage_floor", {}).get(key, 0) or 0)
        healed: set[int] = set()
        for artifact in roster or ():
            if artifact is None:
                continue
            manifest = artifact.manifest
            if int(manifest.base_version) < floor:
                continue
            healed.add(int(manifest.composer_id))
            healed.update(int(p) for p in getattr(manifest, "participants", ()))
        if not healed:
            return
        for (t_key, base), entry in list(timers.items()):
            if t_key != key:
                continue
            senders = entry.get("senders")
            if not senders:
                continue
            senders.difference_update(healed)
            if not senders:
                timers.pop((t_key, base), None)
                self._metrics["evidence_restart_boundary_healed"] = (
                    self._metrics.get("evidence_restart_boundary_healed", 0.0)
                    + 1.0
                )

    def _sweep_boundary_drop_timers(self, completed_step: int) -> None:
        """Mature restart-boundary drop timers from the owner's own poll.

        Review b019 round-2 #3 / round-3 H2-H3-M3-M4. A timer starts when
        dead-base rows are first dropped for (key, base) and records their
        senders. Debt is settled as senders show up at/above the ring floor
        (credited when their rows are taken for a fold, or seen in the
        inbox here). Past the grace, with debt remaining:
          * liveness UNKNOWN (no heartbeat census yet, e.g. right after a
            resume): defer -- never resolve as dead on an empty census;
          * none of the debtors' nodes live: drop the timer;
          * otherwise ESCALATE: one fenced, bumped repair keyframe request
            (the scheduler dedups). The timer is KEPT with the request
            step; while that repair is queued/in flight it stays latched,
            and after the relatch window (aged from delivery) a still-
            unhealed live debtor earns another request.
        """
        timers = getattr(self, "_boundary_drop_timers", None)
        if not timers:
            return
        grace = self._boundary_drop_grace_steps()
        relatch = self._lag_repair_relatch_steps()
        node_span = max(
            1, int(os.environ.get("MESH_FEDERATED_RELORA_NODE_SPAN", "8") or 8)
        )
        live_now = None
        available = None
        for (key, base), entry in list(timers.items()):
            first = int(entry.get("first", completed_step))
            if int(completed_step) - first <= grace:
                continue
            senders = set(int(c) for c in entry.get("senders", ()))
            floor = int(
                getattr(self.bridge, "_lineage_floor", {}).get(key, 0) or 0
            )
            if available is None:
                available = tuple(self.evidence_inbox.available())
            seen: set[int] = set()
            for k2, b2 in available:
                if k2 == key and int(b2) >= floor:
                    seen.update(
                        int(c)
                        for c in self.evidence_inbox.contributor_ids(
                            key, base_version=int(b2)
                        )
                    )
            senders -= seen
            entry["senders"] = senders
            if not senders:
                timers.pop((key, base), None)
                self._metrics["evidence_restart_boundary_healed"] = (
                    self._metrics.get("evidence_restart_boundary_healed", 0.0)
                    + 1.0
                )
                continue
            if live_now is None:
                live_now = set(self._live_evidence_nodes(int(completed_step)))
            if not live_now:
                # Liveness unknown (round-3 M3): no census yet -- defer.
                continue
            if not ({int(c) // node_span for c in senders} & live_now):
                timers.pop((key, base), None)
                self._metrics["evidence_restart_boundary_dead_senders"] = (
                    self._metrics.get(
                        "evidence_restart_boundary_dead_senders", 0.0
                    )
                    + 1.0
                )
                continue
            requested_at = entry.get("requested_at")
            _done = int(
                (getattr(self, "_repair_completed_step", None) or {}).get(
                    key, -1
                )
            )
            if requested_at is None and _done >= first:
                # A repair delivered AFTER this debt began covers it
                # (round-4 M8): latch from that delivery instead of minting
                # another bumped keyframe on top of it.
                entry["requested_at"] = int(_done)
                requested_at = int(_done)
                self._metrics["evidence_restart_boundary_covered_by_repair"] = (
                    self._metrics.get(
                        "evidence_restart_boundary_covered_by_repair", 0.0
                    )
                    + 1.0
                )
            if self._repair_outstanding(key):
                # Any repair already on its way for this key covers it.
                continue
            if requested_at is not None and (
                int(completed_step)
                - self._repair_latch_age_from(key, int(requested_at))
                <= relatch
            ):
                continue
            entry["requested_at"] = int(completed_step)
            entry["attempts"] = int(entry.get("attempts", 0)) + 1
            self._metrics["evidence_restart_boundary_escalations"] = (
                self._metrics.get("evidence_restart_boundary_escalations", 0.0)
                + 1.0
            )
            _safe_print(
                "[restart-boundary-evidence] "
                f"{key.wire_key}: sender(s) {sorted(senders)} never "
                f"showed up above the ring floor v{floor} within "
                f"{int(completed_step) - first} steps of their dead base "
                f"v{int(base)} drop (grace {grace}, attempt "
                f"{int(entry['attempts'])}); requesting a repair keyframe.",
                flush=True,
            )
            self.schedule_repair_keyframe(key)

    def _box_leader_evidence_active(self) -> bool:
        """WP11: adapter box sync with leader-only evidence (the optimizer's
        contract): rows the box holds bit-identically are shipped once, by
        the box's leader, as flat rows carrying the box's participants."""
        return _box_leader_evidence_active_for(self)

    def _note_capture_gate(self, key, reason: str, completed_step: int) -> None:
        """Per-key capture-gate telemetry (F-A2): which hold keeps a DUE key
        from capturing, and since when. `_print_capture_hold_xray` reports
        keys held past one cadence -- the evidence gap that left the 10
        start035 keys at nodes=1 had no per-key trail at all."""
        gates = getattr(self, "_capture_gates", None)
        if gates is None:
            gates = self._capture_gates = {}
        step = int(completed_step)
        entry = gates.get(key)
        if entry is None or entry[0] != reason:
            gates[key] = [reason, step, step]
        else:
            entry[2] = step

    def _print_capture_hold_xray(self, completed_step: int) -> None:
        gates = getattr(self, "_capture_gates", None)
        if not gates:
            self._metrics["capture_hold_over_cadence"] = 0.0
            return
        step = int(completed_step)
        cadence = self._capture_hold_cadence(step)
        for key in [k for k, e in gates.items() if step - int(e[2]) > cadence]:
            gates.pop(key, None)   # no longer blocked (captured or not due)
        held = sorted(
            (
                (step - int(entry[1]), key, entry[0])
                for key, entry in gates.items()
                if step - int(entry[1]) > cadence and step - int(entry[2]) <= 1
            ),
            key=lambda item: -item[0],
        )
        self._metrics["capture_hold_over_cadence"] = float(len(held))
        if not held or step - int(getattr(self, "_capture_xray_step", -(10**9))) < 100:
            return
        self._capture_xray_step = step
        reasons: dict = {}
        for _age, _key, reason in held:
            reasons[reason] = reasons.get(reason, 0) + 1
        _safe_print(
            f"capture_hold_xray step={step} cadence={cadence} held={len(held)} "
            f"by_reason={reasons} oldest="
            + ",".join(f"{key.wire_key}:{reason}:{age}" for age, key, reason in held[:8]),
            flush=True,
        )

    def _capture_hold_cadence(self, completed_step: int) -> int:
        """One fold cadence in steps (the census's clock) -- the unit every
        learner capture hold is bounded by (F-A2)."""
        runtimes = getattr(self.bridge.coordinator, "runtimes", ()) or ()
        cadences = [
            max(1, int(runtime.fold_cadence(int(completed_step))))
            for runtime in runtimes
        ]
        return min(cadences) if cadences else 1 << 30

    _WIRE_REFERENCE_TELEMETRY_KEYS = (
        "delta_pins_expired",
        "retired_row_acks",
        "consumed_delta_reference_gone",
        "consumed_delta_reference_moved",
        "consumed_row_generation_changed",
        "stale_ack_newer_reference_kept",
        "reference_invalidation_retired_rows",
        "reference_gone_anchor_skipped",
    )

    def _print_wire_reference_telemetry(self, completed_step: int) -> None:
        """Periodic wire-reference ACK line (F5 / OOM RCA F1): the pin-expiry
        and retired/gone-reference ACK counters, plus any post-commit stage
        errors. Printed when a counter moved, at most every 100 steps."""
        stats = getattr(self.bridge, "_wire_stats", None) or {}
        values = {
            name: float(stats.get(name, 0.0))
            for name in self._WIRE_REFERENCE_TELEMETRY_KEYS
        }
        values.update(
            {
                name: float(value)
                for name, value in stats.items()
                if str(name).startswith("post_commit_stage_errors_")
            }
        )
        last = getattr(self, "_wire_ref_telemetry_last", None)
        last_step = int(getattr(self, "_wire_ref_telemetry_step", -(10**9)))
        if values == last or int(completed_step) - last_step < 100:
            return
        self._wire_ref_telemetry_last = dict(values)
        self._wire_ref_telemetry_step = int(completed_step)
        _safe_print(
            f"wire_ref_acks step={int(completed_step)} "
            + " ".join(f"{name}={int(value)}" for name, value in values.items()),
            flush=True,
        )

    def _box_evidence_skip(self, runtime, expert_id: int, key) -> bool:
        """WP11: True when this rank must not capture this row -- adapter box
        sync holds it bit-identical on every rank of the box and another rank
        is its leader. Counted once per key per base version (the leader
        captures the row about once per install cycle), on the optimizer
        (relora_adapter_evidence_skipped_rows) and here. A head frozen by a
        restart drain (NEXT section 5 phase 2) ships only its identified final
        capture through the drain lane, never ordinary evidence."""
        if expert_id in getattr(runtime, "drain_frozen", ()):
            return True
        optimizer = getattr(self.bridge.coordinator, "optimizer", None)
        skip = getattr(optimizer, "box_evidence_skip", None)
        if skip is None or not skip(runtime, expert_id):
            return False
        marks = getattr(self, "_box_evidence_skip_marks", None)
        if marks is None:
            marks = self._box_evidence_skip_marks = {}
        version = int(runtime.base_versions[expert_id])
        if marks.get(key) != version:
            marks[key] = version
            # the owner may re-anchor/stale this rank's slot through the
            # leader's box row (Review round 6 #1): the next row this rank
            # ships for the key must be a lossless absolute
            # F5: through the bridge helper, which retires this key's
            # in-flight delta snapshots before dropping the reference -- a
            # flat delta the owner still folds must ACK as a resync, not
            # crash advancing a reference that no longer exists.
            _invalidate = getattr(self.bridge, "invalidate_wire_reference", None)
            if _invalidate is not None:
                _invalidate(key)
            else:
                _invalidate = getattr(
                    runtime, "invalidate_factor_wire_reference", None
                )
                if _invalidate is not None:
                    _invalidate([int(expert_id)])
            note = getattr(optimizer, "note_box_evidence", None)
            if note is not None:
                note(skipped_rows=1)
            self._metrics["capture_box_leader_skipped"] = (
                self._metrics.get("capture_box_leader_skipped", 0.0) + 1.0
            )
        return True

    def _should_drop_unspoolable_delta(self, artifact) -> bool:
        """A non-owner FACTOR delta under prereduce that failed to spool.

        Direct-shipping it is never sound: against a fresh owner slot it
        would fold fine, but against a stale one (any node-row-consumed
        member -- the steady state) the owner must refuse it, and the
        refusal costs a fold abort round-trip. Dropping is uniformly safe:
        the head retains the full increment and re-ships through the
        leader's spool next window.
        """
        if not self._prereduce_enabled:
            return False
        if _box_leader_evidence_active_for(self):
            # WP11: nothing detours through the spool under leader-only
            # evidence, so nothing is "unspoolable" -- flat rows ship direct
            return False
        manifest = getattr(artifact, "manifest", None)
        if manifest is None or manifest.semantics != "delta":
            return False
        return _physical_owner_of(manifest.key.expert_id, self.world_size, layer_index=manifest.key.layer_index) != self.composer_id

    def _drop_unspoolable_delta(self, artifact) -> None:
        """Queue one dropped delta for MAIN-THREAD bookkeeping.

        Review review 5, D3: this runs on the PUBLISHER WORKER thread (the
        send callable), but `_prepared_uploads`/`_pending_keys` are iterated
        by the training thread -- a worker-side discard() during those
        iterations is a `Set changed size during iteration` crash. The
        worker only appends to a queue (GIL-atomic); the poll loop applies
        the bookkeeping on the owning thread.
        """
        _queue = getattr(self, "_dropped_unspoolable", None)
        if _queue is None:
            from collections import deque

            _queue = self._dropped_unspoolable = deque()
        _queue.append(str(artifact.manifest.idempotency_key))

    def _drain_dropped_unspoolable(self) -> None:
        """Main-thread half of the unspoolable-delta drop (review 5, D3).

        Also the STARVATION ALARM: a persistently failing spool means every
        non-owner delta on this rank is captured, dropped, and recaptured --
        the process stays heartbeat-live while its composers contribute
        nothing (the local /dev/shm floor or the leader scan is broken).
        Never a fail-stop (a kill here would execute a healthy fleet for one
        rank's tmpfs); LOUD and escalating instead, on the same cadence the
        drops occur.
        """
        _queue = getattr(self, "_dropped_unspoolable", None)
        if not _queue:
            return
        # NEVER swap the container (Review review 6, F2): a worker holding
        # the old reference across a swap appends into a detached list and
        # the cleanup is lost forever. One deque, popleft-until-empty --
        # both ends are GIL-atomic and the object identity never changes.
        drained = []
        while True:
            try:
                drained.append(_queue.popleft())
            except IndexError:
                break
        if not drained:
            return
        for identity in drained:
            _drop_prepared_upload_for(self, identity)
        total = self._metrics.get(
            "prereduce_direct_delta_dropped", 0.0
        ) + float(len(drained))
        self._metrics["prereduce_direct_delta_dropped"] = total
        if total <= 5.0 or total % 256.0 < float(len(drained)):
            _safe_print(
                "[prereduce] spool unavailable; dropped "
                f"{len(drained)} non-owner delta(s) for recapture "
                f"(total {total:.0f}). Persistent growth here means this "
                "rank's evidence lane is STARVING -- check /dev/shm and the "
                "leader spool scan.",
                flush=True,
            )

    def _dispatch_evidence_send(self, payload):
        """Publisher dispatch: spool local-node delta rows, send the rest.

        Batches keep riding the mesh's batch endpoint; artifacts absorbed by
        the pre-reduce spool are durably on the node leader's floor and count
        as sent (the leader's node row carries them across the WAN).
        """
        send = self._send_evidence_raw
        if isinstance(payload, _EvidenceBatchArtifact):
            artifacts = list(payload.artifacts)
            batched = True
        else:
            artifacts = [payload]
            batched = False
        direct = [
            artifact
            for artifact in artifacts
            if not self._maybe_spool_for_prereduce(artifact)
        ]
        if not direct:
            return True
        # NEVER SHIP A NON-OWNER FACTOR DELTA DIRECT UNDER PREREDUCE
        # (review 4, Q1+Q2 -- this replaced the review-3 singleton
        # conversion). Once a composer has been consumed inside a node row
        # its owner-side slot is stale, and a plain factor delta is
        # uninterpretable there (the owner applies the bilinear product,
        # dropping the cross terms -- 99.9% rel error). The review-3 answer
        # converted the row to a singleton matrix row at dispatch, but the
        # actual-builder probe showed that discards a ~10% rank tail with no
        # EF carry (the leader's node lane compensates with its residual
        # store; a dispatch-time singleton cannot), and a lost-response retry
        # of the same snapshot could land BOTH the singleton and a spooled
        # aggregate -- a double count. DROP instead, with the same cleanup
        # the publish-failure path uses: the local head still contains
        # everything (the delta lane's reference only advances on consume),
        # so the next capture re-ships the full increment through the
        # leader's spool -- with EF, one window late, nothing lost.
        kept = []
        for artifact in direct:
            if self._should_drop_unspoolable_delta(artifact):
                self._drop_unspoolable_delta(artifact)
            else:
                kept.append(artifact)
        direct = kept
        if not direct:
            return True
        if self._local_floor_enabled:
            # Local-owner artifacts (node rows, absolutes, own-rows alike)
            # land on the shm floor instead of the WAN. A floor-write
            # failure falls back to the WAN path — the floor is an
            # optimization, never a loss lane. Batch-level completion
            # bookkeeping still covers floored members.
            remaining = [
                artifact
                for artifact in direct
                if not self._local_floor_write(artifact)
            ]
            if not remaining:
                return True
            direct = remaining
        mesh = getattr(send, "__self__", None)
        if batched and mesh is not None and hasattr(
            mesh, "send_evidence_batch"
        ):
            result = mesh.send_evidence_batch(direct)
        elif batched:
            result = [send(artifact) for artifact in direct]
        else:
            result = send(direct[0])
        from mesh.runtime.fold_cadence import policy_state
        if policy_state(self.bridge.coordinator) is not None:
            self.receive_fold_policy_response(result)
        return result

    def _dispatch_state_send(self, payload):
        """State publisher dispatch carrying per-fold deferred-ACK watermarks
        and optional batching (WS-B F4).

        Batches ride the mesh's batch endpoint when the transport offers
        one; otherwise (tests, legacy transports) they unwrap into the raw
        per-artifact send, which is the identity-preserving fallback.
        """
        send = self._send_state_raw
        ack_meta_map = getattr(self, "_fold_ack_meta", None)

        def _send_single(artifact):
            ak = getattr(getattr(artifact, "manifest", None), "idempotency_key", None)
            meta = ack_meta_map.get(ak) if (ack_meta_map is not None and ak is not None) else None
            if meta is not None:
                wm, folded_keys = meta
                try:
                    out = send(
                        artifact,
                        commit_through_sequence=wm,
                        folded_evidence_keys=folded_keys,
                    )
                except TypeError:
                    out = send(artifact)
                ack_meta_map.pop(ak, None)
                return out
            return send(artifact)

        if isinstance(payload, _StateBatchArtifact):
            mesh = getattr(send, "__self__", None)
            if mesh is not None and not hasattr(mesh, "send_state_batch"):
                mesh = getattr(mesh, "mesh", None)
            if mesh is not None and hasattr(mesh, "send_state_batch"):
                items = list(payload.items)
                seq_map: dict[str, int | None] = {}
                keys_map: dict[str, frozenset[str] | None] = {}
                if ack_meta_map:
                    for art in items:
                        ak = getattr(getattr(art, "manifest", None), "idempotency_key", None)
                        if ak is not None and ak in ack_meta_map:
                            wm, fks = ack_meta_map[ak]
                            seq_map[ak] = wm
                            keys_map[ak] = fks
                if seq_map or keys_map:
                    try:
                        out = mesh.send_state_batch(
                            items,
                            commit_through_sequences=seq_map,
                            folded_evidence_keys_by_artifact=keys_map,
                        )
                    except TypeError:
                        out = mesh.send_state_batch(items)
                    for ak in seq_map:
                        ack_meta_map.pop(ak, None)
                    return out
                return mesh.send_state_batch(items)
            return [_send_single(artifact) for artifact in payload.items]
        return _send_single(payload)

    def _flush_state_batches(self, completed_step: int) -> None:
        """Enqueue this poll's fold-state artifacts, batched per RPC."""
        buffer = self._state_batch_buffer
        if not buffer:
            return
        # r33 round 12/13: a member that already has an owner (pending with the publisher,
        # delivered, queued for retry, or accepted in flight) never regroups into a fresh
        # wrapper -- that republished it. The filter runs BEFORE the buffer is detached and is
        # itself guarded: a failure here leaves the buffer exactly as it was.
        try:
            _delivered = getattr(self, "_delivered_publications", None) or ()
            _retries = getattr(self, "_publish_retries", None) or {}
            _accepted = getattr(self, "_accepted_publications", None) or set()
            _owned = lambda a: (a.manifest.idempotency_key in self._pending_state_publish
                                or a.manifest.idempotency_key in _delivered
                                or a.manifest.idempotency_key in _retries
                                or a.manifest.idempotency_key in _accepted)
            _kept = [e for e in buffer if not _owned(e[0])]
            _n_skipped = len(buffer) - len(_kept)
            self._state_batch_buffer = []
            buffer = _kept
            if _n_skipped:
                try:
                    self._metrics["state_batch_members_already_owned"] = (
                        self._metrics.get("state_batch_members_already_owned", 0.0) + float(_n_skipped))
                except Exception:  # noqa: BLE001
                    pass
        except Exception as _filter_error:  # noqa: BLE001
            try:
                self._metrics["state_batch_flush_failures"] = self._metrics.get("state_batch_flush_failures", 0.0) + 1.0
                _safe_print(f"STATE_BATCH_FILTER_FAILED: {_filter_error!r} (buffer untouched)", flush=True)
            except Exception:  # noqa: BLE001
                pass
            return
        from mesh.runtime.federated_relora_state_batch import (
            HEADER_BYTES,
            ITEM_PREFIX_BYTES,
        )

        slice_cap = min(
            _STATE_BATCH_MAX_BYTES, self._state_batch_admission_cap
        )
        while buffer:
            popped: list = []
            _handed_off = False   # r33 round 12: set the moment the publisher accepted the group
            try:
                group: list = []
                total = HEADER_BYTES
                priority = 1
                while buffer:
                    artifact, assignment_total = buffer[0]
                    size = (
                        int(artifact.wire_bytes)
                        + ITEM_PREFIX_BYTES
                        + len(
                            artifact.manifest.idempotency_key.encode("utf-8")
                        )
                    )
                    if group and total + size > slice_cap:
                        break
                    popped.append(buffer.pop(0))
                    group.append(artifact)
                    total += size
                    priority = max(priority, int(assignment_total))
                payload = (
                    group[0] if len(group) == 1 else _StateBatchArtifact(group)
                )
                _fatal = False
                try:
                    accepted = self.state_publisher.enqueue(
                        payload,
                        priority=float(max(1, priority)),
                        deadline_step=(
                            int(completed_step) + self.config.publish_deadline_steps
                        ),
                    )
                except Exception as _enqueue_error:  # noqa: BLE001 - r33 round 5: contained, fast-failed
                    accepted, _fatal = False, True
                    _safe_print(f"BATCH_ENQUEUE_EXCEPTION members={len(group)}: {_enqueue_error!r} (contained)", flush=True)
                if not accepted:
                    # r33 round 3: the queue refused a batch of committed folds; retry each member
                    # (bounded; the key quarantines past the bound), never raise
                    for member in group:
                        self._queue_publish_retry(member, priority=float(max(1, priority)),
                                                  deadline_step=int(completed_step) + self.config.publish_deadline_steps,
                                                  step=int(completed_step), kind="batch", fatal=_fatal)
                    continue
                _handed_off = True
                # r33 round 13: the publisher owns the bytes now. Registration (wrapper membership
                # + pending map) is an OBLIGATION: a failure is queued for the next pump
                # (_registration_retry) so a terminal wrapper outcome can always reach its members
                _members = tuple(artifact.manifest.idempotency_key for artifact in group)
                _wrapper_id = payload.manifest.idempotency_key
                self._note_accepted_publications(_members)
                try:
                    self._register_batch_publication(_wrapper_id, _members, group)
                except Exception as _reg_error:  # noqa: BLE001
                    _pending_reg = getattr(self, "_registration_retry", None)
                    if _pending_reg is None:
                        _pending_reg = self._registration_retry = []
                    _pending_reg.append((_wrapper_id, _members, tuple(group)))
                    try:
                        self._metrics["state_batch_registration_failures"] = (
                            self._metrics.get("state_batch_registration_failures", 0.0) + 1.0)
                        _safe_print(f"STATE_BATCH_REGISTRATION_FAILED wrapper={_wrapper_id}: {_reg_error!r} (retried next pump)", flush=True)
                    except Exception:  # noqa: BLE001
                        pass

            except Exception as _flush_error:  # noqa: BLE001 - r33 round 11/12: ownership until hand-off --
                # an UNACCEPTED group in flight and the unprocessed remainder go back to the buffer
                # (front); an accepted group stays with the publisher; nothing committed is orphaned
                _back = ([] if _handed_off else list(popped)) + list(buffer)
                self._state_batch_buffer = _back + list(self._state_batch_buffer)
                self._metrics["state_batch_flush_failures"] = self._metrics.get("state_batch_flush_failures", 0.0) + 1.0
                try:
                    _safe_print(f"STATE_BATCH_FLUSH_FAILED members={len(popped)} handed_off={_handed_off} remaining={len(buffer)}: {_flush_error!r} (kept)", flush=True)
                except Exception:  # noqa: BLE001
                    pass
                return
    def _register_batch_publication(self, wrapper_id: str, members: tuple, group) -> None:
        """Wrapper membership (terminal wrapper outcomes reach their members) + pending map."""
        if len(group) > 1:
            # The publisher reports the WRAPPER identity on terminal failure while the pending
            # map is keyed by MEMBERS; without this map the members leak forever (round-4 #4).
            self._state_batch_members[wrapper_id] = tuple(members)
        for artifact in group:
            self._pending_state_publish[artifact.manifest.idempotency_key] = artifact

    def _note_accepted_publications(self, identities) -> None:
        """r33 round 13: identities the publisher ACCEPTED and has not resolved yet (in flight).
        A retry for one of them is never re-enqueued individually."""
        accepted = getattr(self, "_accepted_publications", None)
        if accepted is None:
            accepted = self._accepted_publications = set()
        for identity in identities:
            accepted.add(identity)

    def _forget_accepted_publications(self, identities) -> None:
        accepted = getattr(self, "_accepted_publications", None)
        if accepted:
            for identity in identities:
                accepted.discard(identity)

    def _local_floor_owner(self, artifact) -> int | None:
        """Owner composer id iff the artifact's owner lives on this box."""
        if not self._local_floor_enabled:
            return None
        manifest = getattr(artifact, "manifest", None)
        key = getattr(manifest, "key", None)
        if key is None:
            return None
        owner = _physical_owner_of(key.expert_id, max(1, int(self.world_size)), layer_index=key.layer_index)
        span = max(1, int(self._prereduce_span))
        if owner // span != int(self.composer_id) // span:
            return None
        return owner

    def _local_floor_write(self, artifact) -> bool:
        owner = self._local_floor_owner(artifact)
        if owner is None:
            return False
        if (
            owner == self.composer_id
            and self.bridge._runtime_for(artifact.manifest.key)[2].config.fold_every_tokens
            and not self._drain_intake_closed()
        ):
            # Token evidence uses the same inbox admission as WAN delivery.
            # Legacy step-keyed evidence must retain the spool boundary:
            # publication after the last floor scan waits for another poll.
            response = self.receive_evidence(self.composer_id, artifact)
            if response != "draining":
                self.receive_fold_policy_response(response)
                return True
        import tempfile as _tf

        try:
            frame = artifact.to_bytes()
            directory = os.path.join(self._local_floor_base, str(int(owner)))
            os.makedirs(directory, exist_ok=True)
            ident = str(artifact.manifest.idempotency_key).replace(
                "/", "_"
            ).replace(":", "_")
            fd, tmp = _tf.mkstemp(dir=directory, suffix=".tmp")
            with os.fdopen(fd, "wb") as fh:
                fh.write(frame)
            os.replace(tmp, os.path.join(directory, f"{ident}.evb"))
            self._metrics["evidence_local_floor_shipped"] = (
                self._metrics.get("evidence_local_floor_shipped", 0.0) + 1.0
            )
            return True
        except Exception:  # noqa: BLE001 - WAN fallback, never a loss lane
            self._metrics["evidence_local_floor_errors"] = (
                self._metrics.get("evidence_local_floor_errors", 0.0) + 1.0
            )
            return False

    def _poll_local_evidence_floor(self, completed_step: int) -> None:
        """Ingest floor frames addressed to THIS composer (same intake as
        a WAN arrival: receive_evidence handles sequencing and dedup)."""
        if not self._local_floor_enabled:
            return
        # Keep the persisted byte-bucket clock honest: floored traffic
        # never reaches the publisher's reserve path, but a checkpoint
        # written during a drain must still carry the drain-ahead clock
        # (the resume clamp seeds from it -- "byte-bucket step cannot
        # move backwards" killed every rank of the first C24 resume).
        try:
            bucket = getattr(self.evidence_publisher, "bucket", None)
            if bucket is not None:
                bucket.reserve(0, completed_step=int(completed_step))
        except Exception:  # noqa: BLE001
            pass
        directory = os.path.join(
            self._local_floor_base, str(int(self.composer_id))
        )
        try:
            names = os.listdir(directory)
        except FileNotFoundError:
            return
        if not names:
            return
        from mesh.runtime.federated_relora_evidence import (
            FederatedHeadEvidence,
        )

        handled = 0
        for name in sorted(names):
            if handled >= 64:
                break
            path = os.path.join(directory, name)
            if not name.endswith(".evb"):
                # Orphaned tmp from a writer that died mid-rename.
                try:
                    if time.time() - os.path.getmtime(path) > 300.0:
                        os.unlink(path)
                except OSError:
                    pass
                continue
            try:
                with open(path, "rb") as fh:
                    frame = fh.read()
                artifact = FederatedHeadEvidence.from_bytes(frame)
            except Exception:  # noqa: BLE001 - poison must not wedge the floor
                self._metrics["evidence_local_floor_decode_errors"] = (
                    self._metrics.get(
                        "evidence_local_floor_decode_errors", 0.0
                    )
                    + 1.0
                )
                try:
                    os.unlink(path)
                except OSError:
                    pass
                continue
            outcome = self.receive_evidence(0, artifact)
            if outcome == "draining":
                # Intake closed: leave every frame for the next poll.
                break
            try:
                os.unlink(path)
            except OSError:
                pass
            handled += 1
        if handled:
            self._metrics["evidence_local_floor_received"] = (
                self._metrics.get("evidence_local_floor_received", 0.0)
                + float(handled)
            )

    def _maybe_spool_for_prereduce(self, artifact) -> bool:
        if not self._prereduce_enabled:
            return False
        if _box_leader_evidence_active_for(self):
            # WP11: box rows (one per box, already the box's mean) and the
            # ranks' disagreeing rows ship flat; the spool would only wait a
            # grace window for members that never come
            return False
        manifest = getattr(artifact, "manifest", None)
        if manifest is None or manifest.semantics != "delta":
            # Absolute (bootstrap/resync) and node rows always go direct.
            return False
        if _physical_owner_of(manifest.key.expert_id, self.world_size, layer_index=manifest.key.layer_index) == self.composer_id:
            # The owner's own row is structural for owner-CV and local anyway.
            return False
        # Runs on the evidence-PUBLISH worker thread (send= callable).
        # Defense in depth, NOT the root cause of the 2026-08-08 recapture
        # crash: factor-wire references are CPU-resident today
        # (_ensure_factor_wire_reference pins device="cpu"), so the staged
        # fence below is event-free and the fallback conversion is CPU->CPU.
        # The gate matters only if the reference row ever becomes
        # device-resident -- then reference_bytes() fences a real D2H with
        # event.synchronize() on this thread, which would invalidate a
        # capture running in capture_error_mode=global. Gate ONLY those
        # conversion points; the /dev/shm writes and bookkeeping stay
        # outside (capture_gate.py: never hold the gate over non-CUDA work).
        from mesh.runtime.capture_gate import CAPTURE_GATE

        try:
            _ri, expert_id, runtime = self.bridge._runtime_for(manifest.key)
            reference, sequence = runtime.factor_wire_reference_state(
                expert_id
            )
            if reference is None or sequence != manifest.anchor_sequence:
                # Reference moved between encode and dispatch; ship direct
                # and let the owner validate.
                return False
            staged = None
            if getattr(self, "_prereduce_worker_enabled", False):
                # WS-B F3b: the prepare worker staged the reference row
                # bytes on its own stream; commit them here behind the
                # staged event fence instead of a default-stream D2H.
                prepared = getattr(self, "_prepared_uploads", {}).get(
                    manifest.idempotency_key
                )
                candidate = getattr(prepared, "spool_reference", None)
                if candidate is not None and int(candidate.sequence) == int(
                    manifest.anchor_sequence
                ):
                    staged = candidate
            if staged is not None:
                from mesh.runtime.federated_relora_prereduce import (
                    spool_write_staged,
                )

                with CAPTURE_GATE.background():
                    reference_bytes = staged.reference_bytes()  # event fence
                # Recheck AFTER the fence: an activation may have advanced
                # the reference while the D2H landed. A moved reference
                # ships direct, exactly like the pre-fence check.
                _ref_after, sequence_after = (
                    runtime.factor_wire_reference_state(expert_id)
                )
                if int(sequence_after) != int(manifest.anchor_sequence):
                    return False
                spool_write_staged(
                    self._prereduce_dir,
                    artifact,
                    reference_bytes,
                )
                self._metrics["prereduce_spool_staged"] = (
                    self._metrics.get("prereduce_spool_staged", 0.0) + 1.0
                )
            else:
                from mesh.runtime.federated_relora_prereduce import (
                    spool_write_staged as _spool_write_staged,
                )

                # spool_write's internal conversion is the (potential) D2H;
                # perform it under the gate, then commit plain CPU bytes.
                with CAPTURE_GATE.background():
                    reference_bytes = (
                        reference.detach()
                        .reshape(-1)
                        .to("cpu", torch.bfloat16)
                        .contiguous()
                        .view(torch.uint8)
                        .numpy()
                        .tobytes()
                    )
                _spool_write_staged(
                    self._prereduce_dir, artifact, reference_bytes
                )
        except Exception as error:
            self._metrics["prereduce_spool_errors"] = (
                self._metrics.get("prereduce_spool_errors", 0.0) + 1.0
            )
            if self._metrics["prereduce_spool_errors"] <= 5.0:
                _safe_print(
                    f"[prereduce] spool failed, sending direct: {error!r}",
                    flush=True,
                )
            return False
        self._metrics["prereduce_spooled_rows"] = (
            self._metrics.get("prereduce_spooled_rows", 0.0) + 1.0
        )
        return True

    def _prereduce_expected(self, key, base_version: int) -> set[int]:
        """Local composers whose delta rows the leader should wait for."""
        span = self._prereduce_span
        node_start = (self.composer_id // span) * span
        owner = _physical_owner_of(key.expert_id, self.world_size, layer_index=key.layer_index)
        _ri, _eid, runtime = self.bridge._runtime_for(key)
        expected: set[int] = set()
        for composer in range(
            node_start, min(node_start + span, self.world_size)
        ):
            if composer == owner:
                continue
            if _evidence_sample(getattr(self, "_expert_policy", None)) > 0:
                import types as _types

                stub = _types.SimpleNamespace(
                    composer_id=composer,
                    world_size=self.world_size,
                    _expert_policy=getattr(self, "_expert_policy", None),
                )
                if not FederatedReLoRAAsyncController._in_evidence_cohort(
                    stub,
                    runtime.layer_ordinal,
                    key.expert_id,
                    int(base_version),
                ):
                    continue
            expected.add(composer)
        return expected

    def _record_prereduce_ship(self, telemetry: Mapping[str, float]) -> None:
        self._metrics["prereduce_rows_shipped"] = (
            self._metrics.get("prereduce_rows_shipped", 0.0) + 1.0
        )
        self._metrics["prereduce_rows_absorbed"] = (
            self._metrics.get("prereduce_rows_absorbed", 0.0)
            + telemetry["prereduce_members"]
        )
        self._metrics["prereduce_truncation_rel_err_max"] = max(
            self._metrics.get("prereduce_truncation_rel_err_max", 0.0),
            telemetry["prereduce_truncation_rel_err"],
        )
        self._metrics["prereduce_bytes_saved"] = (
            self._metrics.get("prereduce_bytes_saved", 0.0)
            + telemetry["prereduce_input_bytes"]
            - telemetry["prereduce_row_bytes"]
        )

    def _current_policy_spool_entries(self, entries):
        """Keep valid historical captures through policy activation.

        Future-policy rows may arrive from a box already at activation;
        leave them on disk until this box reaches that policy too.
        """
        from mesh.runtime.fold_cadence import policy_state, policy_version
        coord = self.bridge.coordinator
        state = policy_state(coord)
        if state is None:
            return entries
        active = policy_version(coord)
        current = []
        for entry in entries:
            manifest = entry.artifact.manifest
            version = manifest.fold_policy_version
            if version > active or not state.ready(manifest.fleet_capture_tokens):
                continue
            if not state.accepts_capture(version, manifest.fleet_capture_tokens):
                entry.path.unlink(missing_ok=True)
            else:
                current.append(entry)
        if current:
            def window(entry):
                m = entry.artifact.manifest
                return (m.fold_window_origin + m.fold_window_index * m.fold_window_tokens,
                        m.fold_window_origin, m.fold_window_tokens, m.fold_window_index)
            oldest = min(window(e) for e in current)
            current = [e for e in current if window(e) == oldest]
        return current

    def _register_prereduce_ship(self, cohort_key, base_version, *,
                                 identity, member_paths, claim_path,
                                 claim_token, telemetry, next_ef=None,
                                 signature=None) -> None:
        """Track a node row from publisher admission to WAN completion.

        Finding #5: member spool files and the build claim are released only
        when the publisher confirms delivery (or fails terminally), never at
        admission -- a queued row can still expire.
        """
        self._prereduce_shipped[identity] = {
            "cohort": (cohort_key, int(base_version)),
            "paths": tuple(member_paths),
            "claim": claim_path,
            "token": claim_token,
            "telemetry": dict(telemetry),
            "signature": dict(signature or {}),
        }
        if self._prereduce_ef_enabled and next_ef is not None:
            self._prereduce_ef.stage(
                cohort_key, int(base_version), identity, next_ef,
                signature=signature,
            )

    def _on_heads_restarted(
        self, layer_ordinal: int, expert_ids, max_base_version: int | None = None
    ) -> None:
        """ReLoRA restart: state describing the dead head generation dies too.

        Extended for the coordinated ASYNC restart (2026-08-23): besides the
        node-EF residuals, the owner's evidence inbox may hold rows captured
        against the pre-restart head. A pre-restart ABSOLUTE is the dangerous
        one -- the restart pops the owner factor anchor, so consuming it
        would fold the entire dead head into the fresh master. Purge them,
        version-bounded so post-restart rows racing in survive.
        """
        for eid in expert_ids:
            key = ExpertStateKey(int(layer_ordinal), int(eid))
            if self._prereduce_ef_enabled:
                self._prereduce_ef.drop(key)
            if max_base_version is not None:
                removed = self.evidence_inbox.purge_key(
                    key, max_base_version=int(max_base_version)
                )
                self._release_deferred_evidence_acks(
                    key, through_base_version=int(max_base_version)
                )
                if removed:
                    self._metrics["relora_restart_inbox_purged"] = (
                        self._metrics.get("relora_restart_inbox_purged", 0.0)
                        + float(removed)
                    )

    def _on_node_row_consumed(
        self,
        key,
        base_version: int,
        new_version: int | None = None,
        *,
        participated: bool = True,
        consumed: dict | None = None,
    ) -> None:
        """A fold for `key` was applied. Commit the pending residual ONLY if
        this node's row was actually in it; otherwise discard the candidate
        (the owner never applied that row, so its quant-error is not owed).
        The active residual is untouched either way; on a miss the NEXT row
        is built with whatever was last committed -- or bf16 if nothing.
        """
        if not self._prereduce_ef_enabled:
            return
        if not participated:
            self._prereduce_ef.discard_pending(key, int(base_version))
            self._metrics["prereduce_ef_missed_folds"] = (
                self._metrics.get("prereduce_ef_missed_folds", 0.0) + 1.0
            )
            return
        if self._prereduce_ef.commit(
            key, int(base_version), next_base_version=new_version,
            lag=self.bridge.reanchor_lag_limit(key), consumed=consumed,
        ):
            self._metrics["prereduce_ef_commits"] = (
                self._metrics.get("prereduce_ef_commits", 0.0) + 1.0
            )
        # The base advanced: residual for the OLD version is now committed
        # and keyed to it; nothing else to drop -- the next row for the new
        # version starts from a fresh residual (by key design).

    def _finalize_prereduce_ship(self, identity: str, *, delivered: bool) -> bool:
        """Resolve one WAN-shipped prereduce node row (finding #5).

        Delivered: the members are folded into the shipped row -- delete the
        spool files and release the claim. Failed/expired: KEEP the files so
        a later scan rebuilds the cohort (the publisher forgot the identity
        on terminal failure, so the rebuild re-enqueues cleanly); only the
        claim is released.
        """
        entry = self._prereduce_shipped.pop(identity, None)
        if entry is None:
            return False
        from mesh.runtime.federated_relora_prereduce import release_claim

        if delivered:
            for path in entry["paths"]:
                path.unlink(missing_ok=True)
            self._record_prereduce_ship(entry["telemetry"])
        else:
            self._metrics["prereduce_ship_failed"] = (
                self._metrics.get("prereduce_ship_failed", 0.0) + 1.0
            )
            # Row never reached the owner: its candidate residual is void.
            # The active residual stays, so the next row re-compensates.
            ck, cv = entry["cohort"]
            self._prereduce_ef.discard_pending(ck, cv)
        if entry["claim"] is not None:
            release_claim(entry["claim"], entry["token"])
        return True

    def _prereduce_scan_and_build(self, completed_step: int) -> list:
        """Worker-side spool scan + cohort builds (WS-B F1; worker thread).

        Gating decisions here (version, grace, expected membership) are
        best-effort reads of live state; the training thread revalidates
        epoch and base version before shipping, so a mid-build version
        advance costs one dropped build, never a wrong fold.

        CPU-ONLY INVARIANT: this worker must issue no CUDA. The spool rows,
        `runtime.base_versions`, and the QR/SVD node-row build are all
        CPU-resident, and the build can run for a long time -- so it is
        deliberately NOT under CAPTURE_GATE.background() (a long CPU hold
        would stall graph captures for nothing, see capture_gate.py). If this
        ever grows a CUDA section, gate THAT section. Pinned by
        tests/runtime/test_capture_gate_worker_wiring.py.
        """
        import time as _time

        from mesh.runtime.federated_relora_prereduce import (
            claim_cohort,
            spool_cleanup,
            spool_cleanup_siblings,
            spool_scan_cached,
        )

        now = _time.time()
        if now >= self._prereduce_cleanup_at:
            self._prereduce_cleanup_at = now + 300.0
            spool_cleanup(self._prereduce_dir, max_age_s=900.0)
            # Dead generations' epoch-scoped spool dirs would otherwise
            # accumulate in /dev/shm forever (each relaunch is a new epoch).
            spool_cleanup_siblings(self._prereduce_dir, max_age_s=900.0)
        groups = spool_scan_cached(
            self._prereduce_dir, self._prereduce_scan_cache
        )
        _jobs: list = []
        # Cohorts already admitted to the publisher keep their spool files
        # until WAN completion (finding #5); do not rebuild them meanwhile.
        shipped_cohorts = {
            entry["cohort"]
            for entry in list(self._prereduce_shipped.values())
        }
        for (key, base_version), entries in groups.items():
            entries = self._current_policy_spool_entries(entries)
            if not entries:
                continue
            if (key, int(base_version)) in shipped_cohorts:
                continue
            _ri, expert_id, runtime = self.bridge._runtime_for(key)
            current_version = int(runtime.base_versions[expert_id])
            if int(base_version) != current_version:
                _lag = current_version - int(base_version)
                if 0 < _lag <= self.bridge.reanchor_lag_limit(key):
                    # STILL ADMISSIBLE. The owner folds a row up to
                    # REANCHOR_LAG versions behind, so "can never fold" was
                    # wrong for exactly the window re-anchor exists to cover.
                    # Dropping it here forced the senders to re-capture as
                    # lossless bf16 ABSOLUTES, which bypass prereduce -- 91.6%
                    # of measured evidence bytes on the wire. Keep the cohort
                    # and let the build/ship path carry it.
                    self._metrics["prereduce_reanchor_kept"] = (
                        self._metrics.get("prereduce_reanchor_kept", 0.0)
                        + float(len(entries))
                    )
                else:
                    if int(base_version) < current_version:
                        # Beyond the lag: genuinely unfoldable.
                        for entry in entries:
                            entry.path.unlink(missing_ok=True)
                        self._metrics["prereduce_stale_dropped"] = (
                            self._metrics.get("prereduce_stale_dropped", 0.0)
                            + float(len(entries))
                        )
                    continue
            expected = self._prereduce_expected(key, int(base_version))
            present = {
                entry.artifact.manifest.composer_id for entry in entries
            }
            oldest = min(entry.spooled_at for entry in entries)
            if not expected <= present and (
                now - oldest
            ) < self._prereduce_grace_s:
                continue
            claimed = claim_cohort(
                self._prereduce_dir, key, int(base_version)
            )
            if claimed is None:
                # Another build of this cohort is (or recently was) in
                # flight -- a crashed worker's claim expires by TTL.
                self._metrics["prereduce_claim_skips"] = (
                    self._metrics.get("prereduce_claim_skips", 0.0) + 1.0
                )
                continue
            claim, token = claimed
            _node_res = None
            if self._prereduce_ef_enabled:
                _node_res = self._prereduce_ef.residual_for(key, int(base_version))
            _jobs.append(
                (key, int(base_version), entries, claim, token, _node_res,
                 runtime)
            )
        return self._prereduce_build_jobs(_jobs, completed_step)

    def _prereduce_build_jobs(self, _jobs, completed_step):
        """Parallel cohort builds (2026-08-25 emission fix): the serial
        QR-SVD loop emitted ~85 node rows per window against 4096 keys —
        a measured ~50x supply shortfall that starved evidence quorum
        fleet-wide (ae83-ae98) while every transport stage was healthy.
        Gating/claiming stays serial above; the CPU-only builds fan out
        here (torch CPU kernels release the GIL). WORKERS=1 reproduces
        the old serial behavior exactly.
        """
        import time as _time
        from concurrent.futures import ThreadPoolExecutor

        from mesh.runtime.federated_relora_evidence import (
            FederatedHeadEvidenceError,
        )
        from mesh.runtime.federated_relora_prereduce import (
            build_node_evidence,
            release_claim,
        )

        built: list[_PrereducedCohort] = []
        if not _jobs:
            return built
        _workers = max(
            1,
            int(os.environ.get(
                "MESH_FEDERATED_RELORA_PREREDUCE_WORKERS", "8"
            ) or 1),
        )

        def _build_one(job):
            key, base_version, entries, claim, token, _node_res, runtime = job
            try:
                encoded, telemetry, _next_res = build_node_evidence(
                    entries,
                    runtime,
                    adapter_scaling=runtime.config.adapter_scaling,
                    run_id=self.bridge.run_id,
                    membership_epoch=self.bridge.membership_epoch,
                    source_step=int(completed_step),
                    codec=runtime.config.factor_wire_format,
                    block_size=int(runtime.config.factor_wire_block_size),
                    rotation_seed=int(
                        runtime.config.factor_wire_rotation_seed
                    ),
                    weighting=runtime.config.merge_weighting,
                    matrix_residual=_node_res,
                    residual_rank=2 * int(runtime.rank),
                )
            except FederatedHeadEvidenceError as error:
                # Domain error: the cohort data itself is bad -- drop it.
                for entry in entries:
                    entry.path.unlink(missing_ok=True)
                release_claim(claim, token)
                return ("domain_error", error)
            except Exception as error:  # noqa: BLE001
                # Transient failure (OOM, torch runtime): keep the spool
                # files for a later retry, release the claim -- one bad
                # cohort must not fail the whole scan (Review WS-B review).
                release_claim(claim, token)
                return ("transient_error", error)
            return (
                "ok",
                _PrereducedCohort(
                    key=key,
                    base_version=int(base_version),
                    membership_epoch=int(self.bridge.membership_epoch),
                    encoded=encoded,
                    telemetry=dict(telemetry),
                    # ONLY the members actually folded into the node row
                    # (round-4 #2): the checksum majority gate may drop a
                    # correct minority, whose spool rows must survive for
                    # the next build instead of being deleted with the ship.
                    member_paths=tuple(
                        entry.path
                        for entry in entries
                        if entry.artifact.manifest.composer_id
                        in encoded.artifact.manifest.participants
                    ),
                    claim_path=claim,
                    claim_token=token,
                    next_residual=_next_res,
                ),
            )

        _t0 = _time.time()
        if _workers == 1 or len(_jobs) == 1:
            _results = [_build_one(job) for job in _jobs]
        else:
            with _mesh_threads.ThreadPoolExecutor(
                max_workers=min(_workers, len(_jobs)),
                thread_name_prefix="prereduce-build",
            ) as _pool:
                _results = list(_pool.map(_build_one, _jobs))
        for _res in _results:
            if _res[0] == "ok":
                built.append(_res[1])
                continue
            self._metrics["prereduce_build_errors"] = (
                self._metrics.get("prereduce_build_errors", 0.0) + 1.0
            )
            if self._metrics["prereduce_build_errors"] <= 5.0:
                _kind = (
                    "dropped" if _res[0] == "domain_error"
                    else "retained for retry"
                )
                _safe_print(
                    f"[prereduce] build failed, cohort {_kind}: "
                    f"{_res[1]!r}",
                    flush=True,
                )
        _n = getattr(self, "_prereduce_bench_n", 0) + len(_jobs)
        self._prereduce_bench_n = _n
        if _n <= 200 or _n % 500 < len(_jobs):
            _safe_print(
                "prereduce_build_bench "
                f"jobs={len(_jobs)} built={len(built)} "
                f"workers={_workers} wall_ms={(_time.time()-_t0)*1000:.0f}",
                flush=True,
            )
        return built

    def _poll_evidence_prereduce_worker(self, completed_step: int) -> None:
        """Training-thread half of the off-thread prereduce (WS-B F1)."""
        from mesh.runtime.federated_relora_prereduce import (
            claim_is_held,
            refresh_claim,
            release_claim,
        )

        transport = self.prereduce_transport
        assert transport is not None
        ready, failed = transport.poll(completed_step=completed_step)
        for _key, error in failed:
            self._metrics["prereduce_worker_errors"] = (
                self._metrics.get("prereduce_worker_errors", 0.0) + 1.0
            )
            if self._metrics["prereduce_worker_errors"] <= 5.0:
                _safe_print(
                    f"[prereduce] worker scan failed: {error!r}",
                    flush=True,
                )
        for result in ready:
            self._prereduce_ready.extend(result.value)

        # Apply completed cohorts: revalidate on-thread, then ship.
        retained: list[_PrereducedCohort] = []
        for cohort in self._prereduce_ready:
            # Ownership check first: if this cohort's claim TTL-expired and
            # a rerun scan retook it, the new build owns the cohort -- and
            # shipping ours as well would double-weight its participants at
            # the owner fold (Review WS-B review). Drop ours; the files
            # belong to the new holder.
            if not claim_is_held(cohort.claim_path, cohort.claim_token):
                self._metrics["prereduce_claim_lost"] = (
                    self._metrics.get("prereduce_claim_lost", 0.0) + 1.0
                )
                continue
            stale = cohort.membership_epoch != int(
                self.bridge.membership_epoch
            )
            from mesh.runtime.fold_cadence import policy_state
            state = policy_state(self.bridge.coordinator)
            if state is not None:
                manifest = cohort.encoded.artifact.manifest
                stale = stale or not state.accepts_capture(manifest.fold_policy_version, manifest.fleet_capture_tokens)
            if not stale:
                _ri, expert_id, runtime = self.bridge._runtime_for(
                    cohort.key
                )
                _cur = int(runtime.base_versions[expert_id])
                _lag = _cur - int(cohort.base_version)
                # Re-anchor aware (Review review 2026-08-23, blocker 1): the
                # scan/build gates now KEEP an in-lag cohort, and sender
                # snapshot retention blocks the old bf16-absolute recapture.
                # If this ship-time check unlinked the in-lag row, it would
                # vanish from both the spool and the WAN -- the 91.6% absolute
                # flood returning as a silent hole. Same predicate as the
                # scan gates: stale only past the re-anchor ring.
                stale = not (0 <= _lag <= self.bridge.reanchor_lag_limit(cohort.key))
            if stale:
                # The base moved past the ring (or the generation changed)
                # between build and ship: the row can no longer fold. Senders
                # were never consumed, so their next capture covers it.
                for path in cohort.member_paths:
                    path.unlink(missing_ok=True)
                release_claim(cohort.claim_path, cohort.claim_token)
                self._metrics["prereduce_stale_dropped"] = (
                    self._metrics.get("prereduce_stale_dropped", 0.0)
                    + float(cohort.telemetry["prereduce_members"])
                )
                continue
            accepted = self.evidence_publisher.enqueue(
                cohort.encoded.artifact,
                priority=float(cohort.telemetry["prereduce_members"]),
                deadline_step=(
                    int(completed_step) + self.config.publish_deadline_steps
                ),
            )
            if not accepted:
                manifest = cohort.encoded.artifact.manifest
                if (
                    self.evidence_publisher._known.get(
                        manifest.idempotency_key
                    )
                    == manifest.payload_sha256
                ):
                    # Duplicate of a row the publisher already owns (an
                    # identical rebuild), NOT queue pressure: retrying
                    # forever would pin it in _prereduce_ready (Review WS-B
                    # review). The first copy carries the cohort -- and now
                    # also owns the member files until its WAN completion
                    # (finding #5), so only this build's claim is dropped.
                    release_claim(cohort.claim_path, cohort.claim_token)
                    self._metrics["prereduce_duplicate_drops"] = (
                        self._metrics.get("prereduce_duplicate_drops", 0.0)
                        + 1.0
                    )
                    continue
                # Queue full: keep the built row; next poll retries the
                # enqueue. Refresh the claim so a long publisher stall
                # cannot TTL-expire it under us.
                refresh_claim(cohort.claim_path, cohort.claim_token)
                retained.append(cohort)
                continue
            # Admitted, NOT delivered: files + claim are released by
            # _finalize_prereduce_ship on WAN completion (finding #5).
            self._register_prereduce_ship(
                cohort.key,
                cohort.base_version,
                identity=cohort.encoded.artifact.manifest.idempotency_key,
                member_paths=cohort.member_paths,
                claim_path=cohort.claim_path,
                claim_token=cohort.claim_token,
                telemetry=cohort.telemetry,
                next_ef=getattr(cohort, "next_residual", None),
                signature=dict(zip(
                    (int(p) for p in cohort.encoded.artifact.manifest.participants),
                    (int(q) for q in cohort.encoded.artifact.manifest.participant_sequences),
                )),
            )
            refresh_claim(cohort.claim_path, cohort.claim_token)
        self._prereduce_ready = retained

        # Claims of admitted-but-undelivered rows must outlive the publish
        # queue: without the refresh a >TTL WAN stall lets a rerun scan
        # retake the cohort mid-flight (finding #5). The member FILES need
        # the same protection from the 900s spool_cleanup (Review round-2
        # #8): touch them so age-based cleanup never collects the recovery
        # copies of an in-flight row.
        #
        # The refreshes ride the SCAN JOB, not the training thread: with a
        # deep in-flight set this loop was a per-step syscall storm inside
        # poll_prereduce_ms (T1 attribution). The tuple snapshot is taken
        # here under the poll thread (the dict is poll-thread-owned), so the
        # worker touches only immutable paths/tokens; cadence is unchanged
        # in practice (one scan per poll, single-flight), and a skipped scan
        # skips at most one ~6 s refresh against a 900 s cleanup horizon.
        _shipped_refresh = tuple(
            (entry["claim"], entry["token"], tuple(entry["paths"]))
            for entry in self._prereduce_shipped.values()
        )

        # One scan job in flight at a time; none during a checkpoint drain
        # (capture is quiesced fleet-wide, so a scan can only churn).
        if self._checkpoint_draining or transport.pending_count > 0:
            # LIVENESS FALLBACK (Review T1 finding #2): the refresh normally
            # rides the scan job, but a long checkpoint drain or a wedged
            # scan suppresses submissions for many polls -- long enough for
            # the 900 s cleanup or the claim TTL to collect recovery copies
            # of rows still in the publisher. Refresh on-thread at a slow,
            # time-gated cadence instead of every poll: liveness without the
            # per-step syscall storm this relocation removed.
            import time as _time_t

            now = _time_t.monotonic()
            if now >= getattr(self, "_prereduce_shipped_refresh_at", 0.0):
                self._prereduce_shipped_refresh_at = now + 60.0
                import os as _os_t

                for _claim, _token, _paths in _shipped_refresh:
                    if _claim is not None:
                        refresh_claim(_claim, _token)
                    for _path in _paths:
                        try:
                            _os_t.utime(_path)
                        except OSError:
                            pass
            return
        step = int(completed_step)

        def _refresh_then_scan(
            step=step, shipped=_shipped_refresh
        ):
            import os as _os_t

            for claim, token, paths in shipped:
                if claim is not None:
                    refresh_claim(claim, token)
                for path in paths:
                    try:
                        _os_t.utime(path)
                    except OSError:
                        pass
            return self._prereduce_scan_and_build(step)

        transport.submit(
            key="prereduce-scan",
            source_step=step,
            source_epoch=self.bridge.membership_epoch,
            deadline_step=step + self.config.publish_deadline_steps,
            payload_bytes=0,
            fn=_refresh_then_scan,
        )

    def _poll_evidence_prereduce(self, completed_step: int) -> None:
        _perf_trace.event(
            "prereduce_cohort", int(completed_step), "scan_start"
        )
        if not (self._prereduce_enabled and self._prereduce_leader):
            return
        if self.prereduce_transport is not None:
            return self._poll_evidence_prereduce_worker(completed_step)
        import time as _time

        from mesh.runtime.federated_relora_evidence import (
            FederatedHeadEvidenceError,
        )
        from mesh.runtime.federated_relora_prereduce import (
            build_node_evidence,
            spool_cleanup,
            spool_scan,
        )

        now = _time.time()
        if now >= self._prereduce_cleanup_at:
            self._prereduce_cleanup_at = now + 300.0
            # Shipped-pending member files must survive age cleanup (Review
            # round-2 #8): they are the recovery copies for a WAN row still
            # in the publisher.
            import os as _os_t

            for entry in self._prereduce_shipped.values():
                for path in entry["paths"]:
                    try:
                        _os_t.utime(path)
                    except OSError:
                        pass
            spool_cleanup(self._prereduce_dir, max_age_s=900.0)
            # Dead generations' epoch-scoped spool dirs would otherwise
            # accumulate in /dev/shm forever (each relaunch is a new epoch).
            from mesh.runtime.federated_relora_prereduce import (
                spool_cleanup_siblings,
            )

            spool_cleanup_siblings(self._prereduce_dir, max_age_s=900.0)
        groups = spool_scan(self._prereduce_dir)
        # Cohorts already admitted to the publisher keep their spool files
        # until WAN completion (finding #5); skip them, or every poll
        # rebuilds an identical row that dedups at the publisher.
        shipped_cohorts = {
            entry["cohort"] for entry in self._prereduce_shipped.values()
        }
        for (key, base_version), entries in groups.items():
            entries = self._current_policy_spool_entries(entries)
            if not entries:
                continue
            if (key, int(base_version)) in shipped_cohorts:
                continue
            _ri, expert_id, runtime = self.bridge._runtime_for(key)
            current_version = int(runtime.base_versions[expert_id])
            if int(base_version) != current_version:
                _lag = current_version - int(base_version)
                if 0 < _lag <= self.bridge.reanchor_lag_limit(key):
                    # STILL ADMISSIBLE. The owner folds a row up to
                    # REANCHOR_LAG versions behind, so "can never fold" was
                    # wrong for exactly the window re-anchor exists to cover.
                    # Dropping it here forced the senders to re-capture as
                    # lossless bf16 ABSOLUTES, which bypass prereduce -- 91.6%
                    # of measured evidence bytes on the wire. Keep the cohort
                    # and let the build/ship path carry it.
                    self._metrics["prereduce_reanchor_kept"] = (
                        self._metrics.get("prereduce_reanchor_kept", 0.0)
                        + float(len(entries))
                    )
                else:
                    if int(base_version) < current_version:
                        # Beyond the lag: genuinely unfoldable.
                        for entry in entries:
                            entry.path.unlink(missing_ok=True)
                        self._metrics["prereduce_stale_dropped"] = (
                            self._metrics.get("prereduce_stale_dropped", 0.0)
                            + float(len(entries))
                        )
                    continue
            expected = self._prereduce_expected(key, int(base_version))
            present = {
                entry.artifact.manifest.composer_id for entry in entries
            }
            oldest = min(entry.spooled_at for entry in entries)
            if not expected <= present and (
                now - oldest
            ) < self._prereduce_grace_s:
                continue
            try:
                _node_res = None
                if self._prereduce_ef_enabled:
                    _node_res = self._prereduce_ef.residual_for(key, int(base_version))
                encoded, telemetry, _next_res = build_node_evidence(
                    entries,
                    runtime,
                    adapter_scaling=runtime.config.adapter_scaling,
                    run_id=self.bridge.run_id,
                    membership_epoch=self.bridge.membership_epoch,
                    source_step=int(completed_step),
                    codec=runtime.config.factor_wire_format,
                    block_size=int(runtime.config.factor_wire_block_size),
                    rotation_seed=int(
                        runtime.config.factor_wire_rotation_seed
                    ),
                    weighting=runtime.config.merge_weighting,
                    matrix_residual=_node_res,
                    residual_rank=2 * int(runtime.rank),
                )
            except FederatedHeadEvidenceError as error:
                for entry in entries:
                    entry.path.unlink(missing_ok=True)
                self._metrics["prereduce_build_errors"] = (
                    self._metrics.get("prereduce_build_errors", 0.0) + 1.0
                )
                if self._metrics["prereduce_build_errors"] <= 5.0:
                    _safe_print(
                        "[prereduce] build failed, cohort dropped: "
                        f"{error!r}",
                        flush=True,
                    )
                continue
            accepted = self.evidence_publisher.enqueue(
                encoded.artifact,
                priority=float(telemetry["prereduce_members"]),
                deadline_step=(
                    int(completed_step) + self.config.publish_deadline_steps
                ),
            )
            if not accepted:
                # Queue full or duplicate: leave the files; next poll
                # retries (or the in-flight copy resolves them).
                continue
            # Admitted, NOT delivered: files are released by
            # _finalize_prereduce_ship on WAN completion (finding #5).
            # Register ONLY the members folded into the shipped row
            # (round-4 #2): a checksum-dropped minority's spool rows must
            # survive for the next build.
            self._register_prereduce_ship(
                key,
                int(base_version),
                identity=encoded.artifact.manifest.idempotency_key,
                member_paths=tuple(
                    entry.path
                    for entry in entries
                    if entry.artifact.manifest.composer_id
                    in encoded.artifact.manifest.participants
                ),
                claim_path=None,
                claim_token=None,
                telemetry=telemetry,
                next_ef=_next_res,
                signature=dict(zip(
                    (int(p) for p in encoded.artifact.manifest.participants),
                    (int(q) for q in encoded.artifact.manifest.participant_sequences),
                )),
            )

    def _on_evidence_retired(self, key, retired):
        """Release capture handles and the matching node residual candidate.

        The bridge has discarded only the terminal snapshots; the live
        head, assignment counts and consumed delta reference are unchanged.
        """
        for identity, prepared in tuple(self._prepared_uploads.items()):
            s = prepared.snapshot
            if s.key == key and (s.fold_policy_version, s.base_version, self.composer_id, s.sequence) in retired:
                self._prepared_uploads.pop(identity, None)
                getattr(self, "_prepared_uploads_retained", set()).discard(identity)
        _release_pending_gate_if_last_for(self, key)
        # Node leaders may not themselves be a participant. Match every
        # retired member against the candidate's signature at its base.
        for _, base, composer, sequence in retired:
            k = self._prereduce_ef._k(key, base)
            candidate = self._prereduce_ef._pending.get(k)
            if candidate and len(candidate) > 2 and candidate[2].get(composer) == sequence:
                self._prereduce_ef.discard_pending(key, base)
        for identity, ship in tuple(self._prereduce_shipped.items()):
            ship_key, base = ship["cohort"]
            if ship_key == key and any(
                b == base and ship.get("signature", {}).get(cid) == seq
                for _, b, cid, seq in retired
            ):
                # The owner has terminally resolved this WAN row even if
                # its transport completion is still racing the state lane.
                self._finalize_prereduce_ship(identity, delivered=True)

    def _confirm_policy_retirement_publication(self, artifact):
        saved = (artifact.manifest.fleet_fold_clock or {}).get("retired_evidence", {})
        key = artifact.manifest.key
        records = saved.get(str(key.expert_id), saved.get(key.expert_id, ()))
        if not records:
            return
        from mesh.runtime.fold_cadence import fleet_clock
        clock = fleet_clock(self.bridge._runtime_for(key)[2])
        if set(clock.retired_evidence.get(key.expert_id, ())) <= set(map(tuple, records)):
            clock.retirement_pending.pop(key.expert_id, None)

    def _retire_old_policy_evidence(self, key, version):
        from mesh.runtime.fold_cadence import fleet_clock
        clock = fleet_clock(self.bridge._runtime_for(key)[2])

        def record(manifest):
            participants = (zip(manifest.participants, manifest.participant_sequences)
                            if manifest.participants else
                            ((manifest.composer_id, manifest.snapshot_sequence),))
            records = clock.retired_evidence.setdefault(key.expert_id, [])
            for composer, sequence in participants:
                row = (manifest.fold_policy_version, manifest.base_version, int(composer), int(sequence))
                if row not in records:
                    records.append(row)
            # Durable work: the repair pump publishes without waiting for
            # quorum, including when an older repair is already in flight.
            clock.retirement_pending[key.expert_id] = len(records)

        rows, assignments = self.evidence_inbox.retire_key_policies_before(key, version, on_retire=record)
        if rows:
            for name, value in (("fold_policy_retired_rows", rows),
                                ("fold_policy_retired_tokens", assignments)):
                self._metrics[name] = self._metrics.get(name, 0) + value

    def _carry_expired_round(
        self, key, runtime, clock, window_boundary, window_policy,
        waited, v2_grace, deadline_slack,
    ) -> None:
        """Reopen an expired round without losing same-policy evidence or stall age."""
        from mesh.runtime.fold_cadence import policy_version

        expert_id = key.expert_id
        _, current_boundary, _ = clock.key_window(
            expert_id, runtime.config, runtime.cadence_accum_now,
            layer_ordinal=runtime.layer_ordinal,
        )
        if current_boundary > window_boundary and waited >= max(v2_grace, deadline_slack):
            # Carry within an epoch only. An expired old-policy round cannot
            # borrow new-policy quorum: retire its mass before the new epoch.
            active_policy = policy_version(self.bridge.coordinator)
            if window_policy != active_policy:
                self._retire_old_policy_evidence(key, active_policy)
                clock.stall_since.pop(expert_id, None)
            clock.closed[expert_id] = window_boundary
            clock.rounds.pop(expert_id, None)
            clock.round_durations.pop(expert_id, None)
            clock.round_indices.pop(expert_id, None)
            clock.round_policies.pop(expert_id, None)
            self._metrics["fold_windows_carried_no_quorum"] = (
                self._metrics.get("fold_windows_carried_no_quorum", 0) + 1
            )

    def _queue_publish_retry(self, artifact, *, priority: float, deadline_step: int, step: int, kind: str = "fold",
                             fatal: bool = False) -> None:
        """Never raises (r33 round 11): an issued artifact always keeps an owner. A failure inside the
        bookkeeping stashes the artifact (`_orphaned_artifacts`); the pump adopts the stash first."""
        try:
            self._queue_publish_retry_inner(artifact, priority=priority, deadline_step=deadline_step, step=step,
                                            kind=kind, fatal=fatal)
        except Exception as error:  # noqa: BLE001
            stash = getattr(self, "_orphaned_artifacts", None)
            if stash is None:
                stash = self._orphaned_artifacts = []
            stash.append((artifact, priority, deadline_step, step, kind, fatal))   # raw: conversions happen at adoption
            try:
                self._metrics["publish_retry_stashed"] = self._metrics.get("publish_retry_stashed", 0.0) + 1.0
                _safe_print(f"PUBLISH_RETRY_STASHED: {error!r} (artifact kept in the orphan stash)", flush=True)
            except Exception:  # noqa: BLE001 - telemetry never decides ownership
                pass

    def _queue_publish_retry_inner(self, artifact, *, priority: float, deadline_step: int, step: int, kind: str = "fold",
                                   fatal: bool = False) -> None:
        retries = getattr(self, "_publish_retries", None)
        if retries is None:
            retries = self._publish_retries = {}
        idem = artifact.manifest.idempotency_key
        entry = retries.get(idem)
        if entry is None:
            retries[idem] = {"artifact": artifact, "priority": float(priority), "deadline_step": int(deadline_step),
                             "attempts": 1, "first_step": int(step), "kind": str(kind)}
            entry = retries[idem]
        else:
            entry["attempts"] += 1
        if fatal:
            # a RAISING enqueue is deterministic (oversized artifact, bad deadline): no amount of
            # retrying helps -- the next pump quarantines the key, loudly, never raised
            entry["attempts"] = max(int(entry["attempts"]), int(os.environ.get("MESH_FEDERATED_RELORA_PUBLISH_RETRY_POLLS", "64") or 64))
            self._metrics["publish_enqueue_exception"] = self._metrics.get("publish_enqueue_exception", 0.0) + 1.0
        self._metrics["publish_enqueue_refused"] = self._metrics.get("publish_enqueue_refused", 0.0) + 1.0

    def _pump_publish_retries(self, completed_step: int) -> int:
        """Retry refused publications (bounded: MESH_FEDERATED_RELORA_PUBLISH_RETRY_POLLS, default 64 polls,
        then the key is quarantined and the artifact dropped with a loud metric)."""
        _cleanup = getattr(self, "_cleanup_retry", None)
        if _cleanup:
            # r33 round 16/17: member cleanups whose recovery callback failed are retried here; a
            # retry that fails again stays queued (never dropped)
            self._cleanup_retry = []
            _still = []
            for _member_identity in _cleanup:
                try:
                    _release_failed_publication_for(self, _member_identity)
                except Exception:  # noqa: BLE001
                    _still.append(_member_identity)
            self._cleanup_retry = _still + [m for m in (getattr(self, "_cleanup_retry", None) or []) if m not in _still]
        _completion = getattr(self, "_completion_retry", None)
        if _completion:
            # r33 round 17: delivered members whose bookkeeping failed: delivery record, accepted
            # forget, pending pop and the idempotent callbacks are re-run; a failure keeps the member
            self._completion_retry = []
            _still_c = []
            for _member in _completion:
                try:
                    # ownership steps AND the idempotent callbacks must all succeed (r33 round 18:
                    # a callback failing again keeps the member queued, never drops it)
                    _mi = _member.manifest.idempotency_key
                    self._note_delivered_publication(_mi)
                    self._forget_accepted_publications((_mi,))
                    self._pending_state_publish.pop(_mi, None)
                    self._confirm_policy_retirement_publication(_member)
                    self._release_resume_keyframe_fence(_mi)
                    self._state_failure_streaks.pop(_member.manifest.key, None)
                except Exception:  # noqa: BLE001
                    _still_c.append(_member)
            self._completion_retry = _still_c + [m for m in (getattr(self, "_completion_retry", None) or []) if not any(m is x for x in _still_c)]
        _forgets = getattr(self, "_forget_retry", None)
        if _forgets:
            # r33 round 18: accepted-forget steps that raised are retried (pure set discards)
            self._forget_retry = []
            _still_f = []
            for _ids in _forgets:
                try:
                    self._forget_accepted_publications(_ids)
                except Exception:  # noqa: BLE001
                    _still_f.append(_ids)
            self._forget_retry = _still_f + list(getattr(self, "_forget_retry", None) or [])
        _activation = getattr(self, "_activation_retry", None)
        if _activation:
            # r33 round 17/18: activations whose bookkeeping failed after the receiver consumed
            # them are replayed with their ORIGINAL step and only the steps not yet done
            self._activation_retry = []
            _still_a = []
            for _entry in _activation:
                try:
                    _manifest, _orig_step, _done = _entry
                    self._activation_bookkeeping(_manifest, int(_orig_step), _done)
                except Exception:  # noqa: BLE001
                    _still_a.append(_entry)
            self._activation_retry = _still_a + [e for e in (getattr(self, "_activation_retry", None) or []) if not any(e is x for x in _still_a)]
        _pending_reg = getattr(self, "_registration_retry", None)
        if _pending_reg:
            # r33 round 13: registration obligations left by an accepted batch whose bookkeeping failed
            _still = []
            for _wrapper_id, _members, _group in _pending_reg:
                try:
                    self._register_batch_publication(_wrapper_id, _members, _group)
                except Exception:  # noqa: BLE001
                    _still.append((_wrapper_id, _members, _group))
            self._registration_retry = _still
        stash = getattr(self, "_orphaned_artifacts", None)
        if stash:
            # r33 round 12/13: adopt in ORDER, one entry at a time, removing an entry only after
            # its hand-off; the first failure stops adoption (same-key publication order is kept):
            # that entry and the whole suffix stay stashed for the next pump
            _remaining = list(stash)
            while _remaining:
                _entry = _remaining[0]
                try:
                    _art, _prio, _dl, _step, _kind, _fatal = _entry
                    self._queue_publish_retry_inner(_art, priority=_prio, deadline_step=_dl, step=_step, kind=_kind, fatal=_fatal)
                except Exception:  # noqa: BLE001
                    try:
                        self._metrics["publish_retry_adoption_failures"] = self._metrics.get("publish_retry_adoption_failures", 0.0) + 1.0
                    except Exception:  # noqa: BLE001
                        pass
                    break
                _remaining.pop(0)
            self._orphaned_artifacts = _remaining
        retries = getattr(self, "_publish_retries", None)
        if not retries:
            return 0
        import time as _time
        bound = int(os.environ.get("MESH_FEDERATED_RELORA_PUBLISH_RETRY_POLLS", "64") or 64)
        done = 0
        for idem, entry in list(retries.items()):
            artifact = entry["artifact"]
            _buffered = any(
                getattr(getattr(a, "manifest", None), "idempotency_key", None) == idem
                for a, _t in (getattr(self, "_state_batch_buffer", None) or ())
            )
            _batched = any(idem in members for members in (getattr(self, "_state_batch_members", None) or {}).values())
            if idem in (getattr(self, "_delivered_publications", None) or ()):
                retries.pop(idem, None)
                self._metrics["publish_retry_delivered"] = self._metrics.get("publish_retry_delivered", 0.0) + 1.0
                done += 1
                continue
            if idem in (getattr(self, "_accepted_publications", None) or ()):
                # r33 round 13: accepted and in flight (single or inside a wrapper): not a retry
                retries.pop(idem, None)
                self._metrics["publish_retry_inflight"] = self._metrics.get("publish_retry_inflight", 0.0) + 1.0
                done += 1
                continue
            if _buffered or _batched:
                # r33 round 9: the artifact is on its way inside a batch (buffered for the next
                # flush, or a member of a wrapper the publisher already holds): delivery, not a
                # duplicate individual publication
                retries.pop(idem, None)
                self._metrics["publish_retry_batched"] = self._metrics.get("publish_retry_batched", 0.0) + 1.0
                done += 1
                continue
            _known = (getattr(self.state_publisher, "_known", None) or {}).get(idem)
            if _known is not None and _known == getattr(artifact.manifest, "payload_sha256", None):
                # r33 round 5: the SAME bytes are already with the publisher (a batch flush or an
                # earlier enqueue won the race): that is a delivered retry, never a duplicate
                retries.pop(idem, None)
                # (no pending registration here: the enqueue that won registered it, or delivery
                # already completed and cleaned it -- a phantom entry would never complete)
                self._metrics["publish_retry_already_known"] = self._metrics.get("publish_retry_already_known", 0.0) + 1.0
                if entry.get("kind") == "promotion":
                    try:
                        _staged = self.state_receiver.stage(artifact)
                    except Exception as _stage_error:  # noqa: BLE001
                        _staged = False
                        _safe_print(f"PROMOTION_SELF_STAGE_FAILED {idem}: {_stage_error!r} (contained)", flush=True)
                    if _staged is False:
                        self._metrics["promotion_keyframe_self_stage_refused"] = (
                            self._metrics.get("promotion_keyframe_self_stage_refused", 0.0) + 1.0)
                done += 1
                continue
            if int(entry["attempts"]) >= bound:
                accepted = False
            else:
                try:
                    accepted = self.state_publisher.enqueue(artifact, priority=entry["priority"],
                                                            deadline_step=max(int(entry["deadline_step"]), int(completed_step) + 1))
                except Exception as _enqueue_error:  # noqa: BLE001 - a raising enqueue is a contract violation
                    accepted = False
                    entry["attempts"] = bound
                    self._metrics["publish_enqueue_exception"] = self._metrics.get("publish_enqueue_exception", 0.0) + 1.0
                    _safe_print(f"PUBLISH_ENQUEUE_EXCEPTION key={getattr(artifact.manifest.key, 'wire_key', artifact.manifest.key)}: "
                          f"{_enqueue_error!r} (contained)", flush=True)
            if accepted:
                retries.pop(idem, None)
                done += 1
                self._note_accepted_publications((idem,))
                self._metrics["publish_retry_succeeded"] = self._metrics.get("publish_retry_succeeded", 0.0) + 1.0
                # r33 round 4: a retried publication finishes the accepted path's bookkeeping --
                # tracked for terminal-failure escalation, and a promotion keyframe self-stages
                self._pending_state_publish[idem] = artifact
                if entry.get("kind") == "promotion":
                    try:
                        staged = self.state_receiver.stage(artifact)
                    except Exception as _stage_error:  # noqa: BLE001
                        staged = False
                        _safe_print(f"PROMOTION_SELF_STAGE_FAILED {idem}: {_stage_error!r} (contained)", flush=True)
                    if staged is False:
                        self._metrics["promotion_keyframe_self_stage_refused"] = (
                            self._metrics.get("promotion_keyframe_self_stage_refused", 0.0) + 1.0)
                    self._metrics["promotion_keyframes_published"] = (
                        self._metrics.get("promotion_keyframes_published", 0.0) + 1.0)
                continue
            entry["attempts"] += 1
            if entry["attempts"] > bound:
                key = artifact.manifest.key
                try:   # r33 round 12: same-key supersession -- a newer version is already live/issued
                    _ver = int(getattr(artifact.manifest, "new_version", -1))
                    _superseded = _ver >= 0 and int(self.bridge.issued_floor(key)) > _ver
                except Exception:  # noqa: BLE001
                    _superseded = False
                if _superseded:
                    # r33 round 13/14: a newer version being issued does not prove any consumer holds
                    # this one's base chain -- the key gets an explicit repair obligation (a fenced
                    # keyframe re-roots every consumer). The entry is released ONLY once the repair
                    # request was accepted; otherwise it stays (attempts pinned) for the next pump.
                    _request = getattr(self.bridge, "_request_repair", None)
                    try:
                        _requested = bool(_request(key, "publish_retry_exhausted_superseded")) if _request is not None else False
                    except Exception:  # noqa: BLE001
                        _requested = False
                    if not _requested:
                        entry["attempts"] = bound
                        self._metrics["publish_retry_superseded_repair_pending"] = (
                            self._metrics.get("publish_retry_superseded_repair_pending", 0.0) + 1.0)
                        continue
                    retries.pop(idem, None)
                    self._pending_state_publish.pop(idem, None)
                    self._metrics["publish_retry_superseded_repair"] = self._metrics.get("publish_retry_superseded_repair", 0.0) + 1.0
                    try:
                        _safe_print(f"PUBLISH_RETRY_SUPERSEDED key={getattr(key, 'wire_key', key)} v{_ver}: repair requested (no quarantine)", flush=True)
                    except Exception:  # noqa: BLE001
                        pass
                    continue
                retries.pop(idem, None)
                self._pending_state_publish.pop(idem, None)
                record = self._key_recovery().get(key)
                if record is None:
                    from mesh.model.federated_relora_resilience import KeyRecovery
                    record = self._key_recovery()[key] = KeyRecovery(last_step=int(entry["first_step"]), last_at=_time.time())
                if record.state != "QUARANTINED":
                    record.reason = "publish_refused"
                    self._quarantine_key_safely(key, record, int(completed_step), _time.time())
                self._metrics["publish_retry_quarantined"] = self._metrics.get("publish_retry_quarantined", 0.0) + 1.0
                _safe_print(f"PUBLISH_REFUSED key={getattr(key, 'wire_key', key)} attempts={entry['attempts']} -> quarantined (no raise)", flush=True)
        return done

    def _fold_ready_owner_evidence(self, completed_step: int) -> None:
        if getattr(getattr(self, "_expert_mesh", None), "_defer_evidence_ack", False):
            FederatedReLoRAAsyncController.reconcile_deferred_evidence_acks(self)
        if not FederatedReLoRAAsyncController.fold_policy_ready(self, completed_step):
            return
        self._pump_publish_retries(int(completed_step))
        folded = 0
        attempts = 0
        self.fold_pipeline()  # WP1: constructed on first use (env-gated), None when off
        # Failed commits (checksum shortfall) were unbounded: the success
        # counter never advanced, so a fleet-wide base-checksum fork made
        # every poll re-run up to #owned_keys expensive failing commits and
        # the training loop never regained control (ae08/ae09 step-40 wedge).
        max_attempts = min(8, max(1, int(self.config.max_owner_folds_per_poll)))
        cooldowns = getattr(self, "_shortfall_cooldowns", None)
        if cooldowns is None:
            cooldowns = self._shortfall_cooldowns = {}
        cooldown_steps = int(
            os.environ.get(
                "MESH_FEDERATED_RELORA_SHORTFALL_COOLDOWN_STEPS", "8"
            )
            or 8
        )
        # Owner-side maturation of restart-boundary drop timers (round-2
        # #3): independent of whether any row is in the inbox this poll.
        self._sweep_boundary_drop_timers(int(completed_step))
        if not getattr(self, "_init_checksum_probe_done", False) and (
            # Diagnostic bisect switch for the resume-boot rank fatal:
            # the same unpack path runs again at the first owner fold, so
            # skipping the probe localizes probe-vs-fold without changing
            # anything beyond the probe telemetry.
            os.environ.get("MESH_FEDERATED_RELORA_INIT_PROBE", "1") == "1"
        ):
            self._init_checksum_probe_done = True
            try:
                import hashlib as _hl

                from mesh.model.federated_relora import _FoldItem as _FI

                for _probe_expert in (0, 1, 2):
                    _st = self.bridge.read_authoritative_state(
                        runtime_index=0, expert_id=_probe_expert, force_checksum=True
                    )
                    _rt = self.bridge.coordinator.runtimes[0]
                    _codes, _alphas = self.bridge.coordinator._current_codes_and_alphas(
                        [_FI(0, _probe_expert)]
                    )
                    _carry = _rt.pack_carry_rows([_probe_expert])[0]

                    def _h(_t):
                        return _hl.sha256(
                            _t.detach().to("cpu").contiguous().float().numpy().tobytes()
                        ).hexdigest()[:12]

                    _safe_print(
                        "base_checksum_probe layer=0 "
                        f"expert={_probe_expert} v={_st.base_version} "
                        f"checksum={_st.checksum[:16]} "
                        f"codes={_h(_codes)} alphas={_h(_alphas)} "
                        f"carry={_h(_carry)} carry_numel={_carry.numel()}",
                        flush=True,
                    )
            except Exception as _probe_err:  # noqa: BLE001
                _safe_print(f"base_checksum_probe FAILED: {_probe_err!r}", flush=True)
        # ASYNC_EXPERT_LANE_V2: "v2" (default) folds on quorum-or-deadline
        # with lag-tolerant re-anchoring; "legacy" keeps the grace/deep-age/
        # last-resort ladder and the stale-drop path for one generation of
        # rollback safety.
        trigger_mode = (
            os.environ.get("MESH_FEDERATED_RELORA_FOLD_TRIGGER", "v2")
            .strip()
            .lower()
        )
        if trigger_mode == "legacy" and any(rt.config.fold_every_tokens for rt in self.bridge.coordinator.runtimes):
            raise ValueError("fleet-token fold windows require the v2 owner trigger")
        v2_processed: set = set()
        # Commit-time cohort policy (see relora_quorum_policy_name): read
        # per poll like every other fold knob.
        quorum_policy = relora_quorum_policy_name()
        # Optional-sender repairs whose triggering patch has now left the
        # publisher get queued (and fenced) before this poll's folds.
        self._pump_learner_repairs()
        # Background fold pipeline (WP1): tails deferred at an earlier
        # boundary are issued/staged here first -- the same model-safe point
        # the synchronous fold stages at, one boundary later.
        folded += self._commit_ready_owner_folds(completed_step)
        for key, base_version in self.evidence_inbox.available():
            roster = None
            result = None
            allowed_versions = None
            _committed = False
            _round_existed_before = None
            try:
                coordinator = self.bridge.coordinator
                if getattr(coordinator, '_handoff_stopped_slots', None):
                    from mesh.model.federated_relora import _FoldItem
                    ri, eid, _ = self.bridge._runtime_for(key)
                    if not coordinator._fold_item_allowed(_FoldItem(ri, eid)):
                        continue
                if self._key_quarantined(key):
                    continue
                if folded >= self.config.max_owner_folds_per_poll:
                    break
                if attempts >= max_attempts:
                    self._metrics["fold_attempt_budget_breaks"] = (
                        self._metrics.get("fold_attempt_budget_breaks", 0.0) + 1.0
                    )
                    break
                if cooldowns.get(key, -1) > completed_step:
                    continue
                try:
                    runtime_index, expert_id, runtime = self.bridge._runtime_for(key)
                    try:
                        from mesh.runtime.fold_cadence import fleet_clock as _fc_probe
                        _round_existed_before = int(expert_id) in _fc_probe(runtime).rounds
                    except Exception:  # noqa: BLE001
                        _round_existed_before = None
                except Exception as _lookup_error:  # noqa: BLE001 - r33 round 6: a key the bridge cannot
                    # place is a key-local failure (cooldown, second one quarantines), never a raise
                    cooldowns[key] = int(completed_step) + cooldown_steps
                    self._key_failure(key, int(completed_step), _lookup_error)
                    continue
                lane = getattr(self, "restart_drain_lane", None)
                if lane is not None and lane.blocked(key):
                    continue
                item_owner = _physical_owner_of(expert_id, self.world_size, layer_index=key.layer_index)
                if item_owner != self.composer_id:
                    continue
                if key in (getattr(self, "_quiesced_handoff_keys", None) or ()):
                    self._key_wait(key, "ownership_handoff_quiesced")
                    continue
                if key in self._pending_owner_folds:
                    self._key_wait(key, "pending_fold_tail")
                    # Its previous fold's tail has not committed yet (background
                    # pipeline): the version reservation fence is still up, the
                    # evidence keeps accumulating, the fold runs after the commit.
                    self._metrics["fold_tail_pending_deferrals"] = (
                        self._metrics.get("fold_tail_pending_deferrals", 0.0) + 1.0
                    )
                    continue
                if key in (getattr(self.bridge, "_restart_epoch_pins", None) or {}):
                    # A coordinated restart for this key FAILED midway (round-4
                    # H2): the lineage ring may still hold pre-restart bases and
                    # the head is quarantined. Retry it in place (idempotent
                    # under the epoch pin); fold only once it has completed.
                    if not self.bridge.retry_pinned_restart(key):
                        self._key_wait(key, "pinned_restart_retry")
                        self._metrics["restart_pending_fold_deferrals"] = (
                            self._metrics.get("restart_pending_fold_deferrals", 0.0)
                            + 1.0
                        )
                        continue
                    self._metrics["restart_retried_before_fold"] = (
                        self._metrics.get("restart_retried_before_fold", 0.0) + 1.0
                    )
                if key in self._resume_keyframe_blocked:
                    self._key_wait(key, "resume_repair_fence")
                    # Delivery fence: this key's post-resume repair keyframe has
                    # not left the publisher yet. A fold now would emit a patch
                    # that can overtake the keyframe and wedge behind-consumers
                    # one version back (patch refused into repair, keyframe then
                    # repairs only to the pre-fold version). Evidence keeps
                    # accumulating in the inbox; the fold runs one poll after
                    # delivery confirms.
                    self._metrics["resume_fence_fold_deferrals"] = (
                        self._metrics.get("resume_fence_fold_deferrals", 0.0) + 1.0
                    )
                    continue
                current_version = int(runtime.base_versions[expert_id])
                window_boundary = None
                window_policy = None
                if runtime.config.fold_every_tokens:
                    from mesh.runtime.fold_cadence import fleet_clock, policy_state, policy_version
                    clock = fleet_clock(runtime)
                    window_index, window_boundary, window_duration = clock.key_window(
                        expert_id, runtime.config, runtime.cadence_accum_now, layer_ordinal=runtime.layer_ordinal)
                    if not clock.observed:
                        self._key_wait(key, "fleet_clock_unavailable")
                        continue
                    if expert_id not in clock.rounds:
                        window_policy = policy_version(self.bridge.coordinator)
                        self._retire_old_policy_evidence(key, window_policy)
                        if window_index < 0 or window_boundary <= clock.closed.get(expert_id, 0):
                            continue
                        boundary = self.evidence_inbox.ready_window(
                            key, window_boundary, fold_policy_version=window_policy)
                        if boundary is None:
                            self._key_wait(key, "no_evidence_window")
                            continue
                        clock.rounds[expert_id] = boundary
                        clock.round_durations[expert_id] = window_duration
                        clock.round_indices[expert_id] = window_index
                        clock.round_policies[expert_id] = window_policy
                    window_boundary = clock.rounds[expert_id]
                    window_duration = clock.round_durations.get(expert_id, window_duration)
                    window_index = clock.round_indices.get(expert_id, window_index)
                    # Older checkpoints lack the policy pin. The saved boundary
                    # belongs to the policy active there, even after activation.
                    state = policy_state(self.bridge.coordinator)
                    window_policy = clock.round_policies.setdefault(
                        expert_id, state.at(window_boundary).policy_version if state else 0)
                    self._retire_old_policy_evidence(key, window_policy)
                    self.evidence_inbox.activate_window(
                        key, window_boundary, fold_policy_version=window_policy)
                node_span = max(
                    1,
                    int(os.environ.get("MESH_FEDERATED_RELORA_NODE_SPAN", "8") or 8),
                )
                # owner_coverage: the composer ids the commit MUST admit (None
                # under the historical policy = numeric bar only).
                required_participants: frozenset[int] | None = None
                if trigger_mode != "legacy":
                    # ---- ASYNC_EXPERT_LANE_V2 admission ----------------------
                    if key in v2_processed:
                        continue
                    if base_version > current_version:
                        self._key_wait(key, "future_base")
                        # Rows for a base this owner has not activated yet
                        # (post-resume repair in flight): wait, do not drop.
                        continue
                    reanchor_limit = self.bridge.reanchor_lag_limit(key)
                    lineage = getattr(self.bridge, "_base_lineage", {}).get(
                        key, []
                    )
                    allowed_versions = tuple(
                        sorted(
                            {
                                int(version)
                                for version, _checksum in lineage
                                if 0
                                < current_version - int(version)
                                <= reanchor_limit
                            }
                        )
                    ) + (current_version,)
                    if base_version not in allowed_versions:
                        # RESTART-BOUNDARY EVIDENCE (b019 second churn source,
                        # 2026-09-05). The coordinated ReLoRA restart POPS the
                        # key's lineage ring at install (bridge
                        # _apply_restart_after_install: pre-restart bases must
                        # never re-anchor -- they describe dead heads). For the
                        # next few versions the ring therefore lacks every
                        # pre-boundary base, so a sender that simply has not
                        # installed the boundary artifact yet -- ONE version
                        # behind, well inside REANCHOR_LAG -- looked "beyond the
                        # ring" here: held while live, struck three polls in a
                        # row, and answered with a REPAIR KEYFRAME. n3 minted
                        # 1,456 of them (470 at base v3 / current v4, the
                        # RESTART_EVERY=4 boundary), each a version bump with no
                        # fold that pushed every learner further behind and fed
                        # the lag evictions that started the head-reset loop.
                        #
                        # A pre-boundary row inside the lag window is not lag:
                        # the boundary artifact is already in the sender's EVL
                        # stream and its own install restarts its head. The row
                        # can never fold (dead-head evidence, exactly what the
                        # restart's inbox purge removed for rows that had
                        # already arrived). Drop it, count it, no strike, no
                        # repair. Beyond the lag window the existing
                        # hold/strike/repair closure still applies -- a sender
                        # stuck on a frozen base still gets its bumped root.
                        # The LINEAGE FLOOR is the version whose install popped
                        # the ring (Review b019 review #3): keyed off the floor,
                        # not the boundary, so a base AT a deferred boundary
                        # (repair v3->v4 skipped the restart; the v4->v5 fold
                        # executed it) is recognised as dead too.
                        _lineage_floor = int(
                            getattr(self.bridge, "_lineage_floor", {}).get(
                                key, 0
                            )
                            or 0
                        )
                        if (
                            int(base_version) < _lineage_floor
                            and 0
                            < current_version - int(base_version)
                            <= reanchor_limit
                        ):
                            # Dead-head rows are ALWAYS dropped here. The bounded
                            # escalation (Review b019 round-2 #3) lives in
                            # _sweep_boundary_drop_timers: one timer per
                            # (key, base) starts at the first drop, remembers
                            # the senders, matures on STEPS since that first
                            # drop regardless of further rows (a production
                            # learner stays pending-gated after a dropped
                            # upload and may never send another), runs from the
                            # owner's own poll, and is checkpointed.
                            dropped = self.evidence_inbox.take(
                                key,
                                base_version=base_version,
                                min_participants=1,
                            )
                            self._release_deferred_evidence_acks(key, artifacts=dropped)
                            lost = sum(
                                1 for artifact in dropped if artifact is not None
                            )
                            # Senders from the rows ACTUALLY removed (round-3
                            # M2): a poller-thread row landing between a
                            # pre-take query and take() would be dropped
                            # without debt. Node rows expand to participants.
                            _senders: set[int] = set()
                            for _art in dropped:
                                if _art is None:
                                    continue
                                _m = _art.manifest
                                _senders.add(int(_m.composer_id))
                                _senders.update(
                                    int(p) for p in getattr(_m, "participants", ())
                                )
                            if lost:
                                _timers = getattr(
                                    self, "_boundary_drop_timers", None
                                )
                                if _timers is None:
                                    _timers = self._boundary_drop_timers = {}
                                _entry = _timers.get((key, int(base_version)))
                                if _entry is None:
                                    _timers[(key, int(base_version))] = {
                                        "first": int(completed_step),
                                        "senders": set(_senders),
                                    }
                                else:
                                    _entry["senders"].update(_senders)
                                self._metrics["evidence_restart_boundary_dropped"] = (
                                    self._metrics.get(
                                        "evidence_restart_boundary_dropped", 0.0
                                    )
                                    + float(lost)
                                )
                                self._metrics[
                                    "evidence_restart_boundary_events"
                                ] = (
                                    self._metrics.get(
                                        "evidence_restart_boundary_events", 0.0
                                    )
                                    + 1.0
                                )
                                total = self._metrics[
                                    "evidence_restart_boundary_dropped"
                                ]
                                if total <= float(lost) or total >= getattr(
                                    self, "_restart_boundary_alarm_next", 0.0
                                ):
                                    self._restart_boundary_alarm_next = (
                                        total + 100.0
                                    )
                                    _safe_print(
                                        "[restart-boundary-evidence] released "
                                        f"{lost} contribution(s) for "
                                        f"{key.wire_key}: base v{base_version} "
                                        "is below the ReLoRA restart ring floor "
                                        f"v{_lineage_floor} (current "
                                        f"v{current_version}); dead-head rows, "
                                        "senders recapture after installing the "
                                        f"boundary. Total {int(total)}.",
                                        flush=True,
                                    )
                            continue
                        # Beyond the re-anchor ring. Destroying a LIVE sender's
                        # row is how ae27 dropped 20k contributions: the owner
                        # island-folded to v60+ while remotes still held v0, then
                        # `take()` threw the WAN cohort away. Hold while that
                        # sender's node is live so a recapture against the current
                        # base can still land. Silent/dead nodes expire as before.
                        stale_ids = self.evidence_inbox.contributor_ids(
                            key, base_version=int(base_version)
                        )
                        stale_nodes = {
                            int(cid) // node_span for cid in stale_ids
                        }
                        live_now = self._live_evidence_nodes(int(completed_step))
                        if stale_nodes & live_now:
                            held = len(stale_ids)
                            self._metrics["evidence_lag_held_live"] = (
                                self._metrics.get("evidence_lag_held_live", 0.0)
                                + float(held)
                            )
                            # Liveness closure for a LIVE beyond-ring sender
                            # (Review 51f2 r4 (c)): a consumer that missed one
                            # keyframe sits in repair debt, keeps capturing
                            # against its frozen base, and once that base
                            # leaves the ring its rows are held HERE forever --
                            # never reaching the bridge's lag-strike path, never
                            # a wrong-base shortfall -- so nothing would ever
                            # mint the strictly higher root it waits for. Strike
                            # once per poll per (key, stale base); at the
                            # configured count request ONE fenced, bumped repair
                            # keyframe for that stale base (the scheduler dedups
                            # queued/in-flight repairs; a re-rooted sender
                            # recaptures against the new base and its old row
                            # expires with it).
                            _lag_strikes = getattr(self, "_lag_strike_counts", None)
                            if _lag_strikes is None:
                                _lag_strikes = self._lag_strike_counts = {}
                            _strike_key = (key, int(base_version))
                            _first_seen = _lag_strikes.setdefault(
                                (_strike_key, "first"), int(completed_step)
                            )
                            _requested_at = _lag_strikes.get(
                                (_strike_key, "requested")
                            )
                            _done = int(
                                (
                                    getattr(self, "_repair_completed_step", None)
                                    or {}
                                ).get(key, -1)
                            )
                            if _requested_at is None and _done >= int(_first_seen):
                                # A repair delivered since this stale base was
                                # first observed covers it (round-4 M8): latch
                                # from that delivery, do not strike.
                                _lag_strikes[(_strike_key, "requested")] = int(_done)
                                _requested_at = int(_done)
                                self._metrics["lag_strikes_covered_by_repair"] = (
                                    self._metrics.get(
                                        "lag_strikes_covered_by_repair", 0.0
                                    )
                                    + 1.0
                                )
                            if self._repair_outstanding(key):
                                # Repair queued/in flight (round-3 M4): stay
                                # latched, do not strike or age the window.
                                continue
                            if _requested_at is not None and (
                                int(completed_step)
                                - self._repair_latch_age_from(key, _requested_at)
                                > self._lag_repair_relatch_steps()
                            ):
                                # RELATCH (Review b019 round-2 #4): the per-base
                                # latch was permanent, so a learner that missed
                                # or rejected the one repair keyframe could never
                                # trigger another. Past the relatch window the
                                # strikes start over; a still-held row earns a
                                # second (deduped, fenced) repair.
                                _lag_strikes.pop((_strike_key, "requested"), None)
                                _lag_strikes[_strike_key] = 0
                                # The stale base is observed afresh from here:
                                # only a repair delivered AFTER this point may
                                # cover it again (round-4 M8 relatch pairing).
                                _lag_strikes[(_strike_key, "first")] = int(
                                    completed_step
                                )
                                _requested_at = None
                                self._metrics["lag_strike_relatches"] = (
                                    self._metrics.get("lag_strike_relatches", 0.0)
                                    + 1.0
                                )
                            if _requested_at is None:
                                _lag_strikes[_strike_key] = (
                                    _lag_strikes.get(_strike_key, 0) + 1
                                )
                                _lag_threshold = max(
                                    1,
                                    int(
                                        os.environ.get(
                                            "MESH_FEDERATED_RELORA_LAG_REPAIR_STRIKES",
                                            "3",
                                        )
                                        or 3
                                    ),
                                )
                                if _lag_strikes[_strike_key] >= _lag_threshold:
                                    _lag_strikes[(_strike_key, "requested")] = int(
                                        completed_step
                                    )
                                    self._metrics["lag_strike_repair_requests"] = (
                                        self._metrics.get(
                                            "lag_strike_repair_requests", 0.0
                                        )
                                        + 1.0
                                    )
                                    _safe_print(
                                        "[keyframe-self-heal] requesting repair "
                                        f"keyframe for {key.wire_key}: live "
                                        f"sender(s) {sorted(int(c) for c in stale_ids)} "
                                        f"still capture against base v{base_version} "
                                        f"beyond the ring (current v{current_version}, "
                                        f"{_lag_strikes[_strike_key]} strikes)",
                                        flush=True,
                                    )
                                    self.schedule_repair_keyframe(key)
                            continue
                        dropped = self.evidence_inbox.take(
                            key,
                            base_version=base_version,
                            min_participants=1,
                        )
                        self._release_deferred_evidence_acks(key, artifacts=dropped)
                        lost = sum(
                            1 for artifact in dropped if artifact is not None
                        )
                        if lost:
                            self._metrics["evidence_lag_expired"] = (
                                self._metrics.get("evidence_lag_expired", 0.0)
                                + float(lost)
                            )
                            self._metrics["evidence_lag_expired_events"] = (
                                self._metrics.get(
                                    "evidence_lag_expired_events", 0.0
                                )
                                + 1.0
                            )
                            total = self._metrics["evidence_lag_expired"]
                            if total <= float(lost) or total >= getattr(
                                self, "_lag_expired_alarm_next", 0.0
                            ):
                                self._lag_expired_alarm_next = total + 100.0
                                _safe_print(
                                    "[lag-expired-evidence] released "
                                    f"{lost} contribution(s) for "
                                    f"{key.wire_key}: base v{base_version} "
                                    f"vs current v{current_version} exceeds "
                                    f"re-anchor ring ({reanchor_limit}). "
                                    "Senders re-ship; total "
                                    f"{int(total)}.",
                                    flush=True,
                                )
                        continue
                    v2_processed.add(key)
                elif base_version < current_version:
                    # Lag-1 rows are late arrivals of the fold we just did.
                    # Destroying them throws away real work (aa26: 1758 drops).
                    # Hold one cadence so a still-in-flight same-base cohort
                    # can be consumed; lag >= 2 is a true wrong-base snapshot.
                    lag = int(current_version) - int(base_version)
                    hold_steps = int(
                        os.environ.get(
                            "MESH_FEDERATED_RELORA_STALE_HOLD_STEPS", "48"
                        )
                        or 48
                    )
                    if lag == 1 and hold_steps > 0:
                        seen_key = (key, int(base_version))
                        first = self._lag1_seen.setdefault(
                            seen_key, int(completed_step)
                        )
                        if int(completed_step) - int(first) < hold_steps:
                            self._metrics["stale_evidence_held"] = (
                                self._metrics.get("stale_evidence_held", 0.0)
                                + 1.0
                            )
                            continue
                        self._lag1_seen.pop(seen_key, None)
                    # Evidence captured against a base this expert has already
                    # moved past. It CANNOT be folded -- the factor row is a delta
                    # relative to that older base -- so dropping it is correct.
                    # But dropping it silently is not: a composer's work
                    # disappears with nothing to show it happened. Count the
                    # artefacts, and how stale they were, so the failure is
                    # visible before it is expensive.
                    dropped = self.evidence_inbox.take(
                        key,
                        base_version=base_version,
                        min_participants=1,
                    )
                    self._release_deferred_evidence_acks(key, artifacts=dropped)
                    lost = sum(1 for artifact in dropped if artifact is not None)
                    if lost:
                        self._metrics["stale_evidence_discarded"] = (
                            self._metrics.get("stale_evidence_discarded", 0.0)
                            + float(lost)
                        )
                        self._metrics["stale_evidence_discard_events"] = (
                            self._metrics.get("stale_evidence_discard_events", 0.0)
                            + 1.0
                        )
                        # How many base versions behind the loser was. A rising
                        # lag means composers are falling further behind, which is
                        # the condition under which this starts costing quality.
                        self._metrics["stale_evidence_max_version_lag"] = max(
                            self._metrics.get(
                                "stale_evidence_max_version_lag", 0.0
                            ),
                            float(current_version - base_version),
                        )
                        # This is the ONLY path that silently costs quality: a
                        # composer's real work, correctly computed and delivered,
                        # thrown away for arriving late. A counter alone is not
                        # enough -- the split_code_install outage proved a plane
                        # can fail totally while every dashboard reads normal --
                        # so say it out loud the first time and then periodically.
                        total = self._metrics["stale_evidence_discarded"]
                        if total <= float(lost) or total >= self._stale_alarm_next:
                            self._stale_alarm_next = total + 100.0
                            _safe_print(
                                "[QUALITY-LOSS stale-evidence] dropped "
                                f"{lost} contribution(s) for {key.wire_key}: "
                                f"captured against base v{base_version}, expert "
                                f"is now v{current_version} "
                                f"(lag {current_version - base_version}). "
                                f"Total dropped this run: {int(total)}.",
                                flush=True,
                            )
                    continue
                if trigger_mode == "legacy" and base_version != current_version:
                    continue
                if trigger_mode != "legacy":
                    have_ids = self.evidence_inbox.contributor_ids_multi(
                        key, base_versions=allowed_versions, max_boundary_tokens=window_boundary,
                        fold_policy_version=window_policy,
                    )
                else:
                    allowed_versions = (int(current_version),)
                    have_ids = self.evidence_inbox.contributor_ids(
                        key, base_version=base_version
                    )
                policy = relora_quorum_policy(self.world_size)
                have_n = len(have_ids)
                present_nodes = {int(cid) // node_span for cid in have_ids}
                live_nodes = self._live_evidence_nodes(int(completed_step))
                missing_live = len(live_nodes - present_nodes)
                tracker = getattr(self, "_quorum_grace", None)
                if tracker is None:
                    tracker = self._quorum_grace = {}
                tracker_version = (
                    int(current_version)
                    if trigger_mode != "legacy"
                    else int(base_version)
                )
                grace_entry = tracker.get(key)
                if grace_entry is None or grace_entry[0] != tracker_version:
                    tracker[key] = (tracker_version, int(completed_step))
                    waited = 0
                else:
                    waited = int(completed_step) - int(grace_entry[1])
                last_fold = int(runtime.last_fold_steps[expert_id])
                age = int(completed_step) - max(0, last_fold)
                cadence = runtime.fold_cadence(completed_step)
                if window_boundary is not None:
                    # A round belongs to the fleet boundary, not the owner's
                    # base version or the first packet's arrival/local step.
                    waited = max(0, clock.tokens - window_boundary)
                    cadence = window_duration
                    stall_since = clock.stall_since.setdefault(
                        expert_id, max(0, window_boundary - cadence)
                    )
                    age = max(0, clock.tokens - stall_since)
                    self._metrics["fold_window_index"] = float(window_index)
                    self._metrics["fold_window_policy_version"] = float(window_policy)
                    phase = clock.phase(expert_id, runtime.config, layer_ordinal=runtime.layer_ordinal)
                    self._metrics["fold_window_phase"] = float(phase)
                    self._metrics["fold_window_phase_modulus"] = float(clock.phase_modulus)
                    self._metrics["fold_window_phase_tokens"] = float(phase * window_duration // clock.phase_modulus)
                    self._metrics["fold_window_origin"] = float(window_boundary - window_index * window_duration)
                    self._metrics["fold_window_boundary_tokens"] = float(window_boundary)
                    self._metrics["fold_window_layer"] = float(runtime.layer_ordinal)
                    self._metrics["fold_window_expert"] = float(expert_id)
                    self._metrics["fold_window_contributors"] = float(have_n)
                    counts = getattr(self, "_fleet_window_contributors", None)
                    if counts is None:
                        counts = self._fleet_window_contributors = {}
                    counts[(window_boundary, key)] = have_n
                    for identity in tuple(counts):
                        if identity[0] < clock.tokens - 4 * window_duration:
                            counts.pop(identity)
                deep_age = cadence * int(policy["deep_cadences"])
                last_resort_age = cadence * int(policy["last_resort_cadences"])
                if trigger_mode != "legacy":
                    # ---- ASYNC_EXPERT_LANE_V2 §2.3: quorum-or-deadline -------
                    # Node-granular. Composer counting + QUORUM_FRAC=0.12 let the
                    # owner box's 8 local ranks satisfy "quorum" alone (ae27),
                    # advancing the base faster than the re-anchor ring and
                    # discarding remote evidence. Live NODES are the unit;
                    # deadline must not fire while a live remote node is missing
                    # (R5). Vacuous empty live set still cannot count as full.
                    quorum_frac = float(
                        os.environ.get(
                            "MESH_FEDERATED_RELORA_QUORUM_FRAC", "0.75"
                        )
                        or 0.75
                    )
                    # grace / slack: step knobs by default, token- or window-
                    # denominated when the FOLD_CADENCE_TOKENS section-h knobs are
                    # set (derived per box at the live accumulation count).
                    _deadline_steps = relora_fold_deadline_steps(
                        runtime.config,
                        accum_now=int(getattr(runtime, "cadence_accum_now", 0) or 0),
                    )
                    v2_grace = int(_deadline_steps["grace_steps"])
                    deadline_slack = int(_deadline_steps["slack_steps"])
                    if window_boundary is not None:
                        from mesh.runtime.fold_cadence import deadline_tokens
                        v2_grace, deadline_slack = deadline_tokens(runtime.config, runtime.cadence_accum_now, window=window_duration)
                    _owner_ids_fn = getattr(self, "_legacy_owner_node_ids_fn", None)
                    _owner_ids = (
                        _owner_ids_fn() if callable(_owner_ids_fn) else _owner_node_ids()
                    )
                    coverage = relora_v2_node_coverage(
                        have_ids=have_ids,
                        live_nodes=live_nodes,
                        world_size=self.world_size,
                        node_span=node_span,
                        quorum_frac=quorum_frac,
                        owner_nodes=owner_node_count(self.world_size, node_span),
                        owner_node_ids=_owner_ids,
                    )
                    have_nodes = int(coverage["have_nodes"])
                    quorum_needed = int(coverage["quorum_needed"])
                    missing_live = int(coverage["missing_live"])
                    multi_node = bool(coverage["multi_node"])
                    fold_deadline = cadence + max(0, deadline_slack)
                    hard_cadences = int(
                        os.environ.get(
                            "MESH_FEDERATED_RELORA_FOLD_HARD_CADENCES", "3"
                        )
                        or 3
                    )
                    hard_deadline = cadence * max(2, hard_cadences)
                    straggler_ok = (
                        have_nodes >= 2 and age >= hard_deadline
                    )
                    _open_fleet_learner_cohort = (
                        bool(self._expert_policy.open_fleet_sparse_fold)
                        and runtime.config.merge_rule != "owner_full_control_variate"
                        and not any(
                            _is_owner_composer(int(c), self.world_size)
                            for c in have_ids
                        )
                    )
                    if (
                        _open_fleet_learner_cohort
                        and have_n >= max(1, int(self.evidence_quorum))
                    ):
                        fold_path = "open_fleet_quorum"
                    elif (
                        live_nodes
                        and missing_live == 0
                        and have_nodes >= quorum_needed
                    ):
                        fold_path = "full"
                    elif have_nodes >= quorum_needed and waited >= v2_grace:
                        fold_path = "quorum"
                    elif (
                        age >= fold_deadline
                        and have_n >= 1
                        and (
                            not multi_node
                            or not live_nodes
                            or missing_live == 0
                            or straggler_ok
                        )
                    ):
                        # Deadline is the unstick for a silent/dead cohort, not
                        # a license to island-fold while live remotes exist.
                        #
                        # ae44 fix: the old condition repeated `missing_live == 0`
                        # -- the SAME test that gates fold_path "full" -- so the
                        # deadline could never fire in the only situation it
                        # exists for (a heartbeat-live node that has not shipped
                        # evidence for THIS key). Measured effect: 87-92% of keys
                        # blocked, ages 129-214 steps (4-7 windows), AGE_PAUSE_V2
                        # burning 5s of every step on 3 of 4 boxes (MFU 0.61 ->
                        # 0.30), and unconsumed evidence re-anchoring on the wire
                        # until relora_evidence_batch RX hit 3.8-4.8 GB/box
                        # (~4-7x the ~132MB/window the recipe needs).
                        #
                        # `straggler_ok` keeps R5 intact: a genuine multi-node
                        # cohort (>=2 distinct nodes, never the owner's box
                        # alone) folds once the base is HARD_CADENCES windows
                        # stale, and the missing node's evidence re-anchors into
                        # the next window instead of being discarded. Island
                        # folds (have_nodes == 1 while remotes are live) remain
                        # forbidden at every age.
                        fold_path = (
                            "deadline_straggler"
                            if (straggler_ok and missing_live > 0)
                            else "deadline"
                        )
                    else:
                        if window_boundary is not None:
                            self._carry_expired_round(
                                key, runtime, clock, window_boundary, window_policy,
                                waited, v2_grace, deadline_slack,
                            )
                        if (
                            int(completed_step) % 25 == 0
                            and self._metrics.get("quorum_xray_lines", 0.0)
                            < 400.0
                        ):
                            self._metrics["quorum_xray_lines"] = (
                                self._metrics.get("quorum_xray_lines", 0.0)
                                + 1.0
                            )
                            _safe_print(
                                f"quorum_xray step={completed_step} "
                                f"key={key.wire_key} ver={current_version} "
                                f"n={have_n}/{quorum_needed} "
                                f"nodes={have_nodes}/{coverage['expected_nodes']} "
                                f"missing_live={missing_live} age={age} "
                                f"waited={waited} "
                                f"hard={hard_deadline} "
                                f"ring={len(allowed_versions) - 1}",
                                flush=True,
                            )
                        continue
                    if window_boundary is None:
                        self._metrics[f"fold_trigger_{fold_path}"] = (
                            self._metrics.get(f"fold_trigger_{fold_path}", 0.0)
                            + 1.0
                        )
                    if (
                        quorum_policy == QUORUM_POLICY_OWNER_COVERAGE
                        and not _open_fleet_learner_cohort
                        and not any(
                            _is_owner_composer(int(c), self.world_size)
                            for c in have_ids
                        )
                    ):
                        # No owner-role row present at all (the trigger saw an
                        # owner NODE, e.g. a promoted holder whose role this
                        # box cannot resolve yet). Folding learner rows alone
                        # would island the key: defer. The required set itself
                        # is derived from the roster take_multi() returns,
                        # below -- never from this pre-take snapshot.
                        self._key_wait(key, "no_owner_role_rows")
                        self._metrics["owner_coverage_no_owner_rows"] = (
                            self._metrics.get("owner_coverage_no_owner_rows", 0.0)
                            + 1.0
                        )
                        continue
                # 51f2 (2026-09-03): with the learner fleet down, the historical
                # bar (`have_n`, everything present) let a dead learner's
                # stale/forked row abort every fold of a key whose 80 owner rows
                # were all valid, and three aborts fenced the key behind a
                # self-heal keyframe. Under owner_coverage the NUMERIC bar is 1
                # and the commit enforces the owner SET (required_participants,
                # computed post-take below): every owner row in the roster must
                # admit; learners fold when admissible and never block.
                effective_min = (
                    (
                        1
                        if quorum_policy == QUORUM_POLICY_OWNER_COVERAGE
                        else max(1, have_n)
                    )
                    if trigger_mode != "legacy"
                    else relora_fold_effective_min(
                        have=have_n,
                    full_quorum=self.evidence_quorum,
                    grace_min=int(policy["grace_min"]),
                    grace_elapsed=waited >= int(policy["grace_steps"]),
                    age=age,
                    deep_age=deep_age,
                    deep_min=int(policy["deep_min"]),
                    last_resort_age=last_resort_age,
                    missing_live=missing_live,
                        straggler_extra_elapsed=waited
                        >= (
                            int(policy["grace_steps"])
                            + int(policy["straggler_extra"])
                        ),
                    )
                )
                if effective_min is None:
                    if (
                        int(completed_step) % 25 == 0
                        and self._metrics.get("quorum_xray_lines", 0.0) < 400.0
                    ):
                        other_versions = {}
                        with self.evidence_inbox._lock:
                            for (k2, b2, cid) in self.evidence_inbox._artifacts:
                                if k2 == key and b2 != int(base_version):
                                    other_versions[cid] = b2
                        self._metrics["quorum_xray_lines"] = (
                            self._metrics.get("quorum_xray_lines", 0.0) + 1.0
                        )
                        _safe_print(
                            f"quorum_xray step={completed_step} "
                            f"key={key.wire_key} ver={base_version} "
                            f"n={have_n}/{self.evidence_quorum} "
                            f"have={sorted(have_ids)} "
                            f"missing_live={missing_live} "
                            f"age={age} waited={waited} "
                            f"other_ver={other_versions}",
                            flush=True,
                        )
                    continue
                tracker.pop(key, None)
                if trigger_mode != "legacy":
                    pass
                elif have_n >= self.evidence_quorum:
                    pass
                elif effective_min == int(policy["grace_min"]):
                    self._metrics["quorum_grace_folds"] = (
                        self._metrics.get("quorum_grace_folds", 0.0) + 1.0
                    )
                elif age > last_resort_age and have_n < int(policy["deep_min"]):
                    self._metrics["last_resort_folds"] = (
                        self._metrics.get("last_resort_folds", 0.0) + 1.0
                    )
                else:
                    self._metrics["deep_age_floor_folds"] = (
                        self._metrics.get("deep_age_floor_folds", 0.0) + 1.0
                    )
                # KNOWN-REFUSED headroom (Review review 4, Q3). A composer with
                # an undelivered -2 for this key is deterministically dropped
                # inside commit_evidence_cohort (immutable anchor mismatch), but
                # the quorum policy above counted its row in `have`. Requiring it
                # in min_participants makes every attempt abort at validation,
                # the abort blocks the very artifact that would deliver the -2,
                # and the pair livelocks (probed by the reviewer: two consecutive
                # attempts, result_is_none=True, pending_refusals={1}). Lower the
                # bar by the refused rows actually present so the healthy rest
                # folds and the artifact carries the -2 that heals the sender.
                _pend_ref = getattr(self.bridge, "_pending_refusals", None)
                _refused_present = 0
                if _pend_ref:
                    _refused_here = _pend_ref.get(key)
                    if _refused_here:
                        _refused_present = len(
                            set(int(i) for i in _refused_here)
                            & set(int(i) for i in have_ids)
                        )
                if _refused_present:
                    # Numeric headroom only. Under owner_coverage the bar is
                    # already 1 and the owner SET is what the commit enforces:
                    # a refused composer's deterministic desync drop is a
                    # terminal non-fork eviction the bridge exempts from the
                    # set on its own (never by composer id -- a fresh wrong-
                    # base row from the same composer still refuses; Review r1
                    # #3), so nothing is waived here.
                    effective_min = max(1, int(effective_min) - _refused_present)
                    self._metrics["quorum_refused_headroom"] = (
                        self._metrics.get("quorum_refused_headroom", 0.0)
                        + float(_refused_present)
                    )
                if runtime.config.merge_rule == "owner_full_control_variate":
                    # The owner's OWN row is structural for this merge rule: the
                    # fold raises without it. k-of-n can reach quorum on peer
                    # evidence alone, and that raise killed the trainer -- costing
                    # the box a full restart from step 0, which is why overnight
                    # runs never got deep. Defer instead. The row is produced
                    # locally (not a WAN dependency). A later local capture can
                    # land in a future token window at this same base version;
                    # carry expired rounds so that row can become admissible.
                    _owner_versions = (
                        tuple(int(v) for v in allowed_versions)
                        if trigger_mode != "legacy"
                        else (int(base_version),)
                    )
                    with self.evidence_inbox._lock:
                        _owner_present = any(
                            k2 == key
                            and b2 in _owner_versions
                            and cid == self.composer_id
                            for (k2, b2, cid) in self.evidence_inbox._artifacts
                        )
                    _absent_keys = getattr(self, "_owner_absent_keys", None)
                    if _absent_keys is None:
                        _absent_keys = self._owner_absent_keys = set()
                    if _owner_present:
                        _absent_keys.discard(key)
                    if not _owner_present:
                        # start023 row 71: the fold is waiting on THIS composer's own
                        # capture (due FOLD_EVERY steps after the last one), not on a
                        # poisoned artifact; the repair-mint detector must not reset
                        # the lineage meanwhile (a reset re-bases the key and strands
                        # the owner's row again: the 13:30Z reset storm on n10-n15).
                        _absent_keys.add(key)
                        self._key_wait(key, "missing_owner_row")
                        self._metrics["quorum_owner_absent_deferrals"] = (
                            self._metrics.get("quorum_owner_absent_deferrals", 0.0)
                            + 1.0
                        )
                        if (
                            int(completed_step) % 50 == 0
                            and self._metrics.get("owner_absent_xray_lines", 0.0)
                            < 100.0
                        ):
                            self._metrics["owner_absent_xray_lines"] = (
                                self._metrics.get("owner_absent_xray_lines", 0.0)
                                + 1.0
                            )
                            _safe_print(
                                "owner_absent_defer step="
                                f"{completed_step} key={key.wire_key} "
                                f"ver={base_version} owner={self.composer_id}",
                                flush=True,
                            )
                        if window_boundary is not None:
                            self._carry_expired_round(
                                key, runtime, clock, window_boundary, window_policy,
                                waited, v2_grace, deadline_slack,
                            )
                        continue
                if trigger_mode != "legacy":
                    assignment_total = self.evidence_inbox.assignment_total_multi(
                        key,
                        base_versions=allowed_versions,
                        max_boundary_tokens=window_boundary,
                        fold_policy_version=window_policy,
                    )
                else:
                    assignment_total = self.evidence_inbox.assignment_total(
                        key,
                        base_version=base_version,
                    )
                minimum = int(runtime.config.fold_min_global_assignments)
                stale = (
                    int(runtime.config.fold_max_staleness_steps) > 0
                    and completed_step - int(runtime.last_fold_steps[expert_id])
                    >= int(runtime.config.fold_max_staleness_steps)
                )
                if minimum > 0 and assignment_total < minimum and not stale:
                    self._key_wait(key, "assignment_minimum")
                    continue
                _intake_watermark = self._evidence_intake_watermark()
                if trigger_mode != "legacy":
                    roster = self.evidence_inbox.take_multi(
                        key,
                        base_versions=allowed_versions,
                        min_participants=effective_min,
                        max_boundary_tokens=window_boundary,
                        fold_policy_version=window_policy,
                    )
                else:
                    roster = self.evidence_inbox.take(
                        key,
                        base_version=base_version,
                        min_participants=effective_min,
                    )
                if not roster:
                    self._key_wait(key, "empty_roster")
                    continue
                _kept_rows, _unselected_valid, _rejected_non_cohort = (
                    self._filter_and_subsample_owner_roster(key, int(base_version), roster)
                )
                if _rejected_non_cohort:
                    self._release_deferred_evidence_acks(key, artifacts=_rejected_non_cohort)
                if len(_kept_rows) < effective_min:
                    if _kept_rows or _unselected_valid:
                        self.evidence_inbox.restore(
                            tuple(a for a in (*_kept_rows, *_unselected_valid) if a is not None),
                            current_base_version=int(runtime.base_versions[expert_id]),
                            allowed_versions=tuple(int(v) for v in allowed_versions),
                        )
                    self._key_wait(key, "cohort_below_min")
                    continue
                if bool(self._expert_policy.open_fleet_sparse_fold):
                    # Open fleet: contributors are keyed by identity, not by a
                    # dense slot below the sealed world size; keep the kept rows.
                    roster = tuple(_kept_rows)
                else:
                    roster = _remap_kept_roster_slots(_kept_rows, world_size=self.world_size)
                # A sender whose above-floor row is being folded has installed
                # the boundary: settle its restart-boundary debt NOW (round-3
                # H2) -- the sweep cannot infer it later from an inbox the
                # fold just emptied.
                self._credit_boundary_healing(key, roster)
                if (
                    quorum_policy == QUORUM_POLICY_OWNER_COVERAGE
                    and trigger_mode != "legacy"
                ):
                    # The required set is the owner-role participants of the
                    # roster we ACTUALLY hold (post-take): a row that landed
                    # between the trigger snapshot and take_multi() is in the
                    # roster and therefore in the bar (Review r1 #2).
                    _roster_ids = relora_roster_participants(roster)
                    required_participants = relora_owner_coverage_required(
                        have_ids=_roster_ids,
                        is_owner=lambda cid: _is_owner_composer(
                            int(cid), self.world_size
                        ),
                    )
                    self._metrics["owner_coverage_optional_rows"] = (
                        self._metrics.get("owner_coverage_optional_rows", 0.0)
                        + float(len(_roster_ids - required_participants))
                    )
                    if not required_participants:
                        if bool(self._expert_policy.open_fleet_sparse_fold) and runtime.config.merge_rule != "owner_full_control_variate":
                            required_participants = None
                        else:
                            # Raced to a learner-only roster: give it back (including
                            # unselected valid rows) and defer.
                            self.evidence_inbox.restore(
                                tuple(a for a in (*roster, *_unselected_valid) if a is not None),
                                current_base_version=int(
                                    runtime.base_versions[expert_id]
                                ),
                                allowed_versions=tuple(
                                    int(v) for v in allowed_versions
                                ),
                            )
                            self._key_wait(key, "no_owner_role_rows")
                            self._metrics["owner_coverage_no_owner_rows"] = (
                                self._metrics.get("owner_coverage_no_owner_rows", 0.0)
                                + 1.0
                            )
                            continue
                _next_version = (
                    int(current_version) + 1
                    if trigger_mode != "legacy"
                    else int(base_version) + 1
                )
                # v11 soak (2026-09-10): the owner's own previous fold is ISSUED
                # (watermark) but has not landed in the live base yet -- its
                # activation is due this very step and the poll lane may not have
                # applied it before the trigger (fold cadence == activation
                # delay). The bridge would REFUSE the fold below the watermark
                # (loud, evidence restored); defer quietly instead: the base
                # lands on the next poll and the same evidence folds then. Never
                # a discarded fold.
                _issued_floor_fn = getattr(self.bridge, "issued_floor", None)
                if _issued_floor_fn is not None:
                    try:
                        _issued_wm = int(_issued_floor_fn(key))
                    except Exception:  # noqa: BLE001 - no watermark, no deferral
                        _issued_wm = -1
                    _live_base = int(runtime.base_versions[expert_id])
                    if _issued_wm > _live_base:
                        self._key_wait(key, "issued_uninstalled_base")
                        self.evidence_inbox.restore(
                            tuple(a for a in (*roster, *_unselected_valid) if a is not None),
                            current_base_version=_live_base,
                            allowed_versions=tuple(
                                int(v) for v in allowed_versions
                            ),
                        )
                        self._metrics["fold_deferred_own_pending_activation"] = (
                            self._metrics.get("fold_deferred_own_pending_activation", 0.0)
                            + 1.0
                        )
                        continue
                # Account explicitly for cap-unselected valid rows: preserve any
                # targeting a version newer than base_version, and count retired ones.
                if _unselected_valid:
                    _newer_unselected = tuple(
                        a for a in _unselected_valid
                        if int(getattr(a.manifest, "base_version", base_version)) > int(base_version)
                    )
                    if _newer_unselected:
                        self.evidence_inbox.restore(
                            _newer_unselected,
                            current_base_version=int(runtime.base_versions[expert_id]),
                            allowed_versions=tuple(int(v) for v in allowed_versions),
                        )
                    _retired_rows = tuple(
                        a for a in _unselected_valid
                        if int(getattr(a.manifest, "base_version", base_version)) <= int(base_version)
                    )
                    _retired_cnt = len(_retired_rows)
                    if _retired_cnt > 0:
                        self._release_deferred_evidence_acks(key, artifacts=_retired_rows)
                        self._metrics["owner_evidence_cap_unselected_retired"] = (
                            self._metrics.get("owner_evidence_cap_unselected_retired", 0.0)
                            + float(_retired_cnt)
                        )
                _folded_evidence_keys = frozenset(
                    str(a.manifest.idempotency_key)
                    for a in roster
                    if a is not None and getattr(getattr(a, "manifest", None), "idempotency_key", None)
                )
                if _folded_evidence_keys and getattr(
                    getattr(self, "_expert_mesh", None), "_defer_evidence_ack", False
                ):
                    FederatedReLoRAAsyncController._mark_evidence_ack_inflight(self, _folded_evidence_keys)
                attempts += 1
                _base_before_commit = int(runtime.base_versions[expert_id])
                _gen_before_commit = int(getattr(self.bridge, "apply_generation", lambda _k: 0)(key))
                _open_fn = getattr(self.bridge, "open_fold_transaction_keys", None)
                try:
                    _txn_before_commit = bool(_open_fn is not None and key in tuple(_open_fn() or ()))
                except Exception:  # noqa: BLE001
                    _txn_before_commit = False
                if getattr(self, "dynamic_ownership_epochs_active", False):
                    _offered_ev_cnt = sum(1 for _a in roster if _a is not None)
                    _safe_print(
                        f"OWNER_FOLD_START key={key.wire_key} composer={self.composer_id} "
                        f"step={int(completed_step)} offered_evidence={_offered_ev_cnt}",
                        flush=True,
                    )
                    _on_start_hook = getattr(self, "_on_owner_fold_start", None)
                    if callable(_on_start_hook):
                        _on_start_hook(key, int(completed_step), _offered_ev_cnt)
                try:
                    result = self.bridge.commit_evidence_cohort(
                        key=key,
                        evidence=roster,
                        source_step=completed_step,
                        activation_step=(
                            completed_step + self.config.activation_delay_steps
                        ),
                        update_id=(
                            f"owner{self.composer_id}-step{completed_step}-"
                            f"{key.wire_key}-v{_next_version}"
                        ),
                        min_participants=effective_min,
                        required_participants=required_participants,
                    )
                except Exception as _commit_error:  # noqa: BLE001 - r33 round 3: a key-local failure never escapes
                    # Resolve whatever the bridge left behind (an escaped transaction rolls back:
                    # masters, anchors and reservation restored), then give the cohort's rows back
                    # to the inbox: unlike a lineage reset nothing purges them, so the key refolds
                    # them after its cooldown (a second failure quarantines the key instead).
                    _resolved = True
                    _outcome = "none"
                    try:
                        _outcome = str(self._resolve_pending_fold_before_reset(
                            key, f"commit exception {type(_commit_error).__name__}") or "none")
                    except Exception as _resolve_error:  # noqa: BLE001
                        _resolved = False
                        self._metrics["fold_commit_rollback_failed"] = self._metrics.get("fold_commit_rollback_failed", 0.0) + 1.0
                        _safe_print(f"FOLD_COMMIT_ROLLBACK_FAILED key={key.wire_key}: {_resolve_error!r} (contained)", flush=True)
                    try:
                        _still_open = bool(_open_fn is not None and key in tuple(_open_fn() or ()))
                    except Exception:  # noqa: BLE001
                        _still_open = True   # unknown = treat as open (never re-offer)
                    _base_moved = int(runtime.base_versions[expert_id]) != _base_before_commit
                    _gen_moved = int(getattr(self.bridge, "apply_generation", lambda _k: 0)(key)) != _gen_before_commit
                    # r33 round 6: the masters provably did not move when EITHER the apply generation is
                    # unchanged (nothing was written) OR the transaction registered before the apply was
                    # rolled back (explicit outcome from the resolve, both paths carry one now)
                    _rolled_back = bool(_resolved and _outcome == "rolled_back" and not _still_open)
                    _discarded = bool(_resolved and _outcome == "discarded")
                    _untouched = _resolved and not _still_open and not _base_moved and not _discarded and (not _gen_moved or _rolled_back)
                    if _untouched:
                        # the rows go back ONLY when the masters provably did not move; otherwise
                        # re-offering could apply them twice
                        try:
                            self.evidence_inbox.restore(
                                tuple(a for a in roster if a is not None),
                                current_base_version=int(runtime.base_versions[expert_id]),
                                allowed_versions=tuple(int(v) for v in allowed_versions),
                            )
                        except Exception as _restore_error:  # noqa: BLE001
                            self._metrics["fold_commit_evidence_lost"] = self._metrics.get("fold_commit_evidence_lost", 0.0) + 1.0
                            _safe_print(f"FOLD_COMMIT_EVIDENCE_LOST key={key.wire_key}: {_restore_error!r}", flush=True)
                        cooldowns[key] = int(completed_step) + cooldown_steps
                        self._key_failure(key, int(completed_step), _commit_error)
                    elif _discarded:
                        # the lineage was replaced under the fold (a reset re-rooted the key): the rows
                        # belong to the retired lineage -- retired with it, no quarantine (r33 round 7)
                        self._metrics["fold_commit_lineage_replaced"] = (
                            self._metrics.get("fold_commit_lineage_replaced", 0.0) + float(sum(1 for a in roster if a is not None)))
                        cooldowns[key] = int(completed_step) + cooldown_steps   # r33 round 8: not a failure of the NEW lineage
                    else:
                        # the masters' state is unknown (rollback failed, transaction left open, or moved
                        # outside any transaction): the rows are retired (never re-applied) and the key
                        # is quarantined, loudly. r33 round 7: NO lineage-reset re-root here -- the reset
                        # keyframe encodes the installed bank, not the applied masters, so it would
                        # publish pre-fold content under a new lineage. With the transaction on both
                        # paths this branch is a defensive fallback, not a recovery path.
                        import time as _time
                        self._metrics["fold_commit_evidence_retired"] = (
                            self._metrics.get("fold_commit_evidence_retired", 0.0) + float(sum(1 for a in roster if a is not None)))
                        cooldowns[key] = int(completed_step) + cooldown_steps
                        record = self._key_failure(key, int(completed_step), _commit_error)
                        _safe_print(f"FOLD_COMMIT_MASTERS_UNKNOWN key={key.wire_key}: resolved={_resolved} open={_still_open} "
                              f"base_moved={_base_moved} generation_moved={_gen_moved} outcome={_outcome}: quarantined", flush=True)
                        if record is not None and record.state != "QUARANTINED":
                            record.reason = "commit_failed_masters_unknown"
                            self._quarantine_key_safely(key, record, int(completed_step), _time.time())
                    continue
                _committed = True   # the commit owns the rows from here: the guard below never re-offers them
                if required_participants is not None and result is not None:
                    # Optional (learner) rows rejected as wrong-base never abort
                    # under owner_coverage, so they need their own repair
                    # ladder (Review r1 #4): strikes per key, fenced keyframe.
                    # Success path only: on an abort the owner-fork path above
                    # owns the fence (Review r2 #4c).
                    self._note_learner_forks(key, required_participants)
                if isinstance(result, PendingOwnerFold):
                    # Masters applied, tail on the background pipeline: the
                    # artifact is issued and staged at a later boundary
                    # (_commit_ready_owner_folds). Counted as a fold there.
                    self._pending_owner_folds[key] = (
                        result,
                        _FoldCommitContext(
                            runtime=runtime,
                            expert_id=int(expert_id),
                            assignment_total=assignment_total,
                            trigger_mode=trigger_mode,
                            roster=tuple(roster),
                            allowed_versions=tuple(int(v) for v in allowed_versions),
                            window_boundary=window_boundary,
                            close_reason=fold_path if window_boundary is not None else None,
                            expected_token_share=(
                                window_duration * runtime.fold_token_share
                                if window_boundary is not None
                                and hasattr(runtime, "fold_token_share") else None
                            ),
                            intake_watermark=_intake_watermark,
                            folded_evidence_keys=_folded_evidence_keys,
                        ),
                    )
                    self._metrics["fold_tail_deferred"] = (
                        self._metrics.get("fold_tail_deferred", 0.0) + 1.0
                    )
                    continue
                if result is None and bool(getattr(self.bridge, "last_admit_deferred", False)):
                    # r37 A3: this cohort was not classified at all -- its `fold_admit`
                    # ticket is in the sidecar. Give every row back and retry on the NEXT
                    # poll with the ticket's decisions: no cooldown (a shortfall fence would
                    # turn a ~60 ms saving into an 8-step fold delay), no shortfall or
                    # self-heal accounting, no row rejected, no version reserved.
                    self._key_wait(key, "fold_admit_ticket_pending")
                    _fold_abort = getattr(self.bridge, "fold_aborted", None)
                    if _fold_abort is not None:
                        _fold_abort(key)
                    try:
                        self.evidence_inbox.restore(
                            tuple(a for a in roster if a is not None),
                            current_base_version=int(runtime.base_versions[expert_id]),
                            allowed_versions=tuple(int(v) for v in allowed_versions),
                        )
                    except Exception as _defer_restore_error:  # noqa: BLE001
                        self._metrics["fold_admit_defer_evidence_lost"] = (
                            self._metrics.get("fold_admit_defer_evidence_lost", 0.0) + 1.0)
                        _safe_print(
                            f"FOLD_ADMIT_DEFER_RESTORE_FAILED key={key.wire_key}: "
                            f"{_defer_restore_error!r}", flush=True)
                    self._metrics["fold_admit_deferrals"] = (
                        self._metrics.get("fold_admit_deferrals", 0.0) + 1.0
                    )
                    continue
                if result is None:
                    self._key_wait(key, "refused_nonfinite_or_desynchronized_cohort")
                    # A refused fold never published: release its version
                    # reservation and fold fence (idempotent; the bridge already
                    # cleared them on its own refusal paths).
                    _fold_abort = getattr(self.bridge, "fold_aborted", None)
                    if _fold_abort is not None:
                        _fold_abort(key)
                    # Review review 2, P0 #4: restore on EVERY abort, not only the
                    # two flagged cases. take_multi() is destructive; any other
                    # None (post-validation quorum shortfall, anchor desync
                    # below quorum, non-finite skip) used to lose the healthy
                    # rows owner-side while their senders kept them as uploaded
                    # -> cohort wedged until timeout, then routed into the
                    # stale-slot resync path. The flags below still gate the
                    # rejected-composer EXCLUSION; restoration itself is
                    # unconditional.
                    if True:
                        # Wrong-base exclusions dropped the cohort below quorum.
                        # The take() above was destructive: without re-offering,
                        # the HEALTHY members' rows are gone, their senders keep
                        # live uploads that exempt their keys from the pending
                        # refresh, and the key wedges under full quorum forever
                        # (round-4 #2). Give the healthy rows back to the inbox;
                        # the grace/deep-age quorum paths fold them once the
                        # stale sender repairs (or without it).
                        rejected = getattr(
                            self.bridge, "last_checksum_rejected_composers", set()
                        )
                        # Terminally undecodable aggregates (Review review 3,
                        # blocker 4): a node row whose PARTICIPANT anchors
                        # desynced can never be folded -- its members' references
                        # cannot be un-mixed. Restoring it made every retry drop
                        # it and abort again, so no artifact was ever published
                        # and the queued -2 refusals never reached the senders
                        # that had to resync. Evict by exact identity; healthy
                        # members re-spool into a fresh node row.
                        _terminal = getattr(
                            self.bridge, "last_desync_rejected_rows", set()
                        ) or set()
                        # restore(), not offer(): the identities are already in
                        # the inbox's dedup map, so offer() returns False and
                        # the healthy cohort silently vanishes (round-5 #2).
                        # current_base_version is the no-restore-after-fold
                        # assertion hook (round-6 #1): the fold FAILED here so
                        # the live version still equals the roster's, and any
                        # row from another version is dropped, not reinserted.
                        _evicted_rows = tuple(
                            artifact
                            for artifact in roster
                            if artifact is not None
                            and (
                                artifact.manifest.composer_id in rejected
                                or str(artifact.manifest.idempotency_key) in _terminal
                            )
                        )
                        if _evicted_rows:
                            self._release_deferred_evidence_acks(key, artifacts=_evicted_rows)
                        released = self.evidence_inbox.restore(
                            tuple(
                                artifact
                                for artifact in roster
                                if artifact is not None
                                and artifact.manifest.composer_id not in rejected
                                and str(artifact.manifest.idempotency_key)
                                not in _terminal
                            ),
                            current_base_version=int(
                                runtime.base_versions[expert_id]
                            ),
                            # P1 #6: the exact ring take_multi() admitted from,
                            # so valid in-lag re-anchor rows are restored too.
                            allowed_versions=tuple(int(v) for v in allowed_versions),
                        )
                        self._metrics["cohort_released_for_refresh"] = (
                            self._metrics.get("cohort_released_for_refresh", 0.0)
                            + float(released)
                        )
                        cooldowns[key] = completed_step + cooldown_steps
                        # Self-heal: repeated wrong-base shortfalls mean remote
                        # senders hold a forked bank for this key and can only
                        # re-align via the repair primitive — the owner's full
                        # keyframe. The publication pump existed but only ran
                        # post-resume; without this trigger a fork at any point
                        # rejects all WAN evidence forever (ae09 islanding).
                        #
                        # The counter is a FORK detector, so it advances only
                        # when this attempt actually rejected a wrong-base /
                        # unstamped row (bridge.last_cohort_checksum_shortfall).
                        # A shortfall made of absent composers, desynced
                        # anchors or overlap drops is not a fork (51f2: the
                        # storm of self-heal fences was fired by exactly those).
                        # Under owner_coverage a learner-only reject never
                        # aborts, so an abort WITH checksum rejects counts only
                        # when an OWNER-role sender was among the rejected.
                        shortfalls = getattr(self, "_shortfall_counts", None)
                        if shortfalls is None:
                            shortfalls = self._shortfall_counts = {}
                        _wrong_base = bool(
                            getattr(
                                self.bridge, "last_cohort_checksum_shortfall", False
                            )
                        )
                        if _wrong_base and required_participants is not None:
                            # Per PARTICIPANT, not per slot: a node row's slot
                            # composer is one member of many.
                            _rej_parts = getattr(
                                self.bridge,
                                "last_checksum_rejected_participants",
                                None,
                            )
                            if _rej_parts is None:
                                _rej_parts = rejected
                            _wrong_base = any(
                                _is_owner_composer(int(c), self.world_size)
                                for c in _rej_parts
                            )
                        _streaks = getattr(self, "_wrong_base_streaks", None)
                        if _streaks is None:
                            _streaks = self._wrong_base_streaks = {}
                        if _wrong_base:
                            shortfalls[key] = shortfalls.get(key, 0) + 1
                            # Lineage-reset detector (2026-09-09): >= N distinct
                            # senders wrong-base over M consecutive aborted folds
                            # means the fleet holds another lineage for the key.
                            _parts = getattr(
                                self.bridge, "last_checksum_rejected_participants", None
                            ) or rejected
                            _entry = _streaks.setdefault(key, [0, set()])
                            _entry[0] += 1
                            _entry[1].update(int(c) for c in _parts)
                            if (
                                _entry[0] >= _wrong_base_reset_folds()
                                and len(_entry[1]) >= _wrong_base_reset_senders()
                            ):
                                _streaks.pop(key, None)
                                self.trigger_lineage_reset(
                                    key, "wrong_base_cohort",
                                    completed_step=int(completed_step),
                                )
                        else:
                            _streaks.pop(key, None)
                            self._metrics["shortfall_without_wrong_base"] = (
                                self._metrics.get(
                                    "shortfall_without_wrong_base", 0.0
                                )
                                + 1.0
                            )
                        _missing_required = getattr(
                            self.bridge, "last_cohort_missing_required", None
                        )
                        if _missing_required:
                            self._metrics["owner_coverage_refusals"] = (
                                self._metrics.get("owner_coverage_refusals", 0.0)
                                + 1.0
                            )
                            if self._metrics["owner_coverage_refusals"] <= 8.0 or (
                                int(self._metrics["owner_coverage_refusals"]) % 100
                                == 0
                            ):
                                _safe_print(
                                    "[owner-coverage] fold refused for "
                                    f"{key.wire_key} v{current_version}: owner "
                                    f"rows {sorted(_missing_required)} not "
                                    "admitted (wrong-base rejected="
                                    f"{sorted(int(c) for c in rejected)}, "
                                    f"desync/terminal={len(_terminal)}); "
                                    f"total {int(self._metrics['owner_coverage_refusals'])}",
                                    flush=True,
                                )
                        # Strike threshold. Historical: 3 (any composer).
                        # owner_coverage: an OWNER-role wrong-base reject is a
                        # deterministic fork of a box that holds masters, and
                        # the fold proceeds without that box from the next
                        # window on (its row was evicted) -- so repair it at
                        # the FIRST strike (Review r2 #1): the fenced keyframe
                        # leaves the publisher within a poll or two and the
                        # forked owner re-roots before its next capture.
                        _fork_strikes = (
                            max(
                                1,
                                int(
                                    os.environ.get(
                                        "MESH_FEDERATED_RELORA_OWNER_FORK_STRIKES",
                                        "1",
                                    )
                                    or 1
                                ),
                            )
                            if required_participants is not None
                            else 3
                        )
                        if (
                            os.environ.get(
                                "MESH_FEDERATED_RELORA_KEYFRAME_SELF_HEAL", "0"
                            )
                            == "1"
                            # Gated on THIS attempt being a wrong-base shortfall
                            # and reset once scheduled (Review 51f2 r3 #3): a
                            # stale count from an already-repaired fork must
                            # never let a later non-fork abort fence a key.
                            and _wrong_base
                            and shortfalls.get(key, 0) >= _fork_strikes
                        ):
                            _strikes_seen = shortfalls[key]
                            shortfalls[key] = 0
                            # Same overtake hazard as resume repair: a fold
                            # committed while the keyframe is queued can outrun
                            # it and wedge consumers one version back -- so the
                            # repair is queued AND fenced, and a repair already
                            # queued WITHOUT a fence (optional-learner ladder
                            # whose fence the TTL lifted) is re-fenced here: an
                            # owner-role fork must never ride unfenced (Review
                            # 51f2 r2 #4).
                            if self._fence_queued_repair(key) == "queued":
                                _safe_print(
                                    "[keyframe-self-heal] scheduling repair "
                                    f"keyframe for {key.wire_key} after "
                                    f"{_strikes_seen} wrong-base cohort "
                                    f"shortfall(s) (threshold {_fork_strikes})",
                                    flush=True,
                                )
                        continue
                    # Non-finite skip propagated up from the fold: this expert
                    # keeps its previous authoritative state this round, the
                    # consumed evidence re-offers via sender error feedback, and
                    # the run continues. Crashing here punished 23 healthy
                    # composers for one bad merge.
                    continue
                try:
                    self._after_owner_fold_committed(
                        key,
                        result.artifact,
                        runtime=runtime,
                        expert_id=int(expert_id),
                        assignment_total=(
                            result.accepted_assignment_total
                            if window_boundary is not None else assignment_total
                        ),
                        completed_step=int(completed_step),
                        trigger_mode=trigger_mode,
                        window_boundary=window_boundary,
                        close_reason=fold_path if window_boundary is not None else None,
                        expected_token_share=(
                            window_duration * runtime.fold_token_share
                            if window_boundary is not None
                            and hasattr(runtime, "fold_token_share") else None
                        ),
                        intake_watermark=_intake_watermark,
                        folded_evidence_keys=_folded_evidence_keys,
                    )
                    if getattr(self, "dynamic_ownership_epochs_active", False):
                        _folded_n = int(
                            getattr(result, "admitted_participants", 0)
                            or getattr(result, "participant_count", 0)
                            or sum(1 for _a in roster if _a is not None)
                        )
                        self._metrics["dynamic_evidence_folds_completed"] = (
                            self._metrics.get("dynamic_evidence_folds_completed", 0.0) + 1.0
                        )
                        self._metrics["dynamic_evidence_items_folded"] = (
                            self._metrics.get("dynamic_evidence_items_folded", 0.0) + float(_folded_n)
                        )
                        _safe_print(
                            f"OWNER_EVIDENCE_FOLD_COMMITTED key={key.wire_key} composer={self.composer_id} "
                            f"step={int(completed_step)} evidence_items={_folded_n} "
                            f"new_version={int(result.artifact.manifest.new_version)}",
                            flush=True,
                        )
                except Exception as _after_error:  # noqa: BLE001 - r33 round 4: the fold IS committed
                    # (masters advanced, artifact issued): never lose the artifact, never raise
                    self._metrics["fold_after_commit_failures"] = self._metrics.get("fold_after_commit_failures", 0.0) + 1.0
                    _art = result.artifact
                    _idem = getattr(getattr(_art, "manifest", None), "idempotency_key", None)
                    _buffered = any(
                        getattr(getattr(a, "manifest", None), "idempotency_key", None) == _idem
                        for a, _t in (getattr(self, "_state_batch_buffer", None) or ())
                    )
                    if _idem is not None and _idem not in self._pending_state_publish and not _buffered:
                        self._queue_publish_retry(_art, priority=float(max(1, assignment_total or 1)),
                                                  deadline_step=int(completed_step) + self.config.publish_deadline_steps,
                                                  step=int(completed_step), kind="fold")
                    _safe_print(f"FOLD_AFTER_COMMIT_FAILED key={key.wire_key}: {_after_error!r} (artifact kept for retry)", flush=True)
                    self._key_failure(key, int(completed_step), _after_error)
                    continue
                folded += 1
            except Exception as _key_error:  # noqa: BLE001 - r33 round 7/8: the WHOLE per-key body is
                # key-local: window setup, take, admission, commit and bookkeeping. Rows taken and
                # not committed go back to the inbox (with their admitted versions); a committed
                # result is never lost (artifact -> retry queue; an unregistered deferred fold ->
                # its open transaction rolls back and the rows return); the key cools down.
                _rows = () if _committed else tuple(a for a in (roster or ()) if a is not None)
                _charge = True
                if _committed and result is not None:
                    if isinstance(result, PendingOwnerFold):
                        if key not in self._pending_owner_folds:
                            try:
                                _rb_outcome = str(self._resolve_pending_fold_before_reset(key, "fold body failed after a deferred apply") or "none")
                            except Exception as _rb_error:  # noqa: BLE001
                                _rb_outcome = "failed"
                                _safe_print(f"FOLD_KEY_ROLLBACK_FAILED key={key.wire_key}: {_rb_error!r} (contained)", flush=True)
                            if _rb_outcome == "rolled_back":
                                _rows = tuple(a for a in (roster or ()) if a is not None)
                            elif _rb_outcome == "discarded":
                                _charge = False   # the lineage moved under the fold: not the new lineage's failure
                            else:
                                import time as _time
                                _rec = self._key_failure(key, int(completed_step), _key_error)
                                if _rec is not None and _rec.state != "QUARANTINED":
                                    _rec.reason = "commit_failed_masters_unknown"
                                    self._quarantine_key_safely(key, _rec, int(completed_step), _time.time())
                    else:
                        _art = getattr(result, "artifact", None)
                        _idem = getattr(getattr(_art, "manifest", None), "idempotency_key", None)
                        _buffered = any(
                            getattr(getattr(a, "manifest", None), "idempotency_key", None) == _idem
                            for a, _t in (getattr(self, "_state_batch_buffer", None) or ())
                        )
                        if _art is not None and _idem is not None and _idem not in self._pending_state_publish and not _buffered:
                            self._queue_publish_retry(_art, priority=1.0,
                                                      deadline_step=int(completed_step) + self.config.publish_deadline_steps,
                                                      step=int(completed_step), kind="fold")
                            self._metrics["fold_key_artifact_kept"] = self._metrics.get("fold_key_artifact_kept", 0.0) + 1.0
                if _rows:
                    try:
                        _kw = {"current_base_version": int(runtime.base_versions[expert_id])}
                        if allowed_versions is not None:
                            _kw["allowed_versions"] = tuple(int(v) for v in allowed_versions)   # lagged rows survive
                        self.evidence_inbox.restore(_rows, **_kw)
                    except Exception as _restore_error:  # noqa: BLE001
                        self._metrics["fold_key_evidence_lost"] = self._metrics.get("fold_key_evidence_lost", 0.0) + 1.0
                        _safe_print(f"FOLD_KEY_EVIDENCE_LOST key={key.wire_key}: {_restore_error!r}", flush=True)
                if not _committed and _round_existed_before is False:
                    # an incompletely created window leaves no half tuple behind
                    try:
                        from mesh.runtime.fold_cadence import fleet_clock as _fc_clean
                        _clk = _fc_clean(runtime)
                        if int(expert_id) in _clk.rounds:
                            for _store in (_clk.rounds, _clk.round_durations, _clk.round_indices, _clk.round_policies):
                                _store.pop(int(expert_id), None)
                    except Exception:  # noqa: BLE001
                        pass
                self._metrics["fold_key_body_failures"] = self._metrics.get("fold_key_body_failures", 0.0) + 1.0
                cooldowns[key] = int(completed_step) + cooldown_steps
                if _charge:
                    self._key_failure(key, int(completed_step), _key_error)
                continue
        if self._state_batch_enabled:
            self._flush_state_batches(completed_step)

    def _after_owner_fold_committed(
        self,
        key: ExpertStateKey,
        artifact,
        *,
        runtime,
        expert_id: int,
        assignment_total,
        completed_step: int,
        trigger_mode: str,
        window_boundary: int | None = None,
        close_reason: str | None = None,
        expected_token_share: float | None = None,
        intake_watermark: int | None = None,
        folded_evidence_keys: frozenset[str] | None = None,
    ) -> None:
        """Everything the fold phase does once an owner fold has an artifact:
        publish (or batch), self-stage, release the fold fence, bookkeeping.
        Shared by the synchronous fold and the background pipeline's commit
        (WP1) -- same actions, same order."""
        identity = artifact.manifest.idempotency_key
        if intake_watermark is not None or folded_evidence_keys is not None:
            meta_map = getattr(self, "_fold_ack_meta", None)
            if meta_map is None:
                meta_map = self._fold_ack_meta = {}
            meta_map[str(identity)] = (intake_watermark, folded_evidence_keys)
        if (
            window_boundary is not None
            and getattr(self, "_recorded_fold_closes", {}).get(key) == identity
        ):
            return
        # Owner fold committed: watchdog progress (review finding #4 —
        # an owner making folds is a live pipeline even before the
        # installs land back on this composer).
        self._pipeline_progress_step = int(completed_step)
        queued = None
        if window_boundary is not None:
            queued = getattr(self, "_queued_token_fold_publications", None)
            if queued is None:
                queued = self._queued_token_fold_publications = {}
        already_queued = (
            (queued is not None and queued.get(key) == identity)
            # r33 round 10: the same protection in non-token mode -- a re-commit after a bookkeeping
            # failure never buffers/enqueues an identity the publisher already has or delivered
            or identity in self._pending_state_publish
            or identity in (getattr(self, "_delivered_publications", None) or ())
            or any(getattr(getattr(a, "manifest", None), "idempotency_key", None) == identity
                   for a, _t in (getattr(self, "_state_batch_buffer", None) or ()))
        )
        if already_queued:
            # Delivery can finish between retries and remove the pending
            # publication. Keep enqueue progress until bookkeeping succeeds.
            pass
        elif self._state_batch_enabled:
            # WS-B F4: collect this poll's fold-state artifacts and
            # flush them as batches after the loop -- fewer fan-out
            # RPCs, same per-artifact staging and pending bookkeeping.
            self._state_batch_buffer.append((artifact, assignment_total))
        else:
            # A token-fold retry may have enqueued successfully before staging
            # raised. The publisher rejects duplicate identities; reuse that
            # pending publication and finish staging/bookkeeping instead.
            _fatal = False
            try:
                accepted = self.state_publisher.enqueue(
                    artifact,
                    priority=float(max(1, assignment_total)),
                    deadline_step=(
                        completed_step + self.config.publish_deadline_steps
                    ),
                )
            except Exception as _enqueue_error:  # noqa: BLE001 - r33 round 5: contained, fast-failed
                accepted, _fatal = False, True
                _safe_print(f"FOLD_ENQUEUE_EXCEPTION key={key.wire_key}: {_enqueue_error!r} (contained)", flush=True)
            if not accepted:
                # r33 round 2: the queue is full/refusing; the fold IS committed (masters advanced),
                # so keep the artifact and retry the enqueue every poll; a key refused past the
                # bound is quarantined (its base stays fenced), never raised into training.
                self._queue_publish_retry(artifact, priority=float(max(1, assignment_total)),
                                          deadline_step=int(completed_step + self.config.publish_deadline_steps),
                                          step=int(completed_step), fatal=_fatal)
            self._pending_state_publish[
                artifact.manifest.idempotency_key
            ] = artifact
        if queued is not None:
            queued[key] = identity
        # stage the owner's own artifact immediately: the local copy is
        # authoritative the moment the fold commits. Waiting for remote
        # fan-out completion wedged this key in _pending_keys whenever one
        # WAN leg was persistently slow (the job requeues forever), which
        # silenced the owner's OWN evidence and froze the 24-quorum at 23.
        try:
            staged = self.state_receiver.stage(artifact)
        except Exception as _stage_error:  # noqa: BLE001 - r33 round 5: the publication is already
            # queued/buffered; a failed self-stage is counted (the receiver's repair path covers it)
            staged = False
            self._metrics["fold_self_stage_failures"] = self._metrics.get("fold_self_stage_failures", 0.0) + 1.0
            _safe_print(f"FOLD_SELF_STAGE_FAILED key={key.wire_key}: {_stage_error!r} (contained)", flush=True)
        if runtime.config.fold_every_tokens and staged:
            pending = getattr(self, "_age_pending_owner_activations", None)
            if pending is None:
                pending = self._age_pending_owner_activations = {}
            pending[key] = (
                int(artifact.manifest.new_version),
                int(artifact.manifest.activation_step),
            )
        # The staged-state fence (has_pending_state) now covers the key:
        # release the bridge's fold-in-progress fence without a gap.
        _fold_done = getattr(self.bridge, "fold_finished", None)
        if _fold_done is not None:
            _fold_done(key)
        _streaks = getattr(self, "_wrong_base_streaks", None)
        if _streaks:
            _streaks.pop(key, None)
        self._pending_keys.add(key)
        if window_boundary is None:
            self._metrics["owner_folds"] = (
                self._metrics.get("owner_folds", 0.0) + 1.0
            )
        if trigger_mode != "legacy":
            # Ring-inadmissible leftover rows would occupy available()
            # forever after a real fold. Drop them only now that the
            # current cohort committed -- never as a substitute for
            # waiting on live senders.
            _new_ver = int(runtime.base_versions[expert_id])
            _limit = self.bridge.reanchor_lag_limit(key)
            for _iver in [
                ver
                for ikey, ver in self.evidence_inbox.available()
                if ikey == key and _new_ver - int(ver) > _limit
            ]:
                _leftover_dropped = self.evidence_inbox.take(
                    key,
                    base_version=int(_iver),
                    min_participants=1,
                )
                self._release_deferred_evidence_acks(key, artifacts=_leftover_dropped)
        if window_boundary is not None:
            from mesh.runtime.fold_cadence import fleet_clock
            clock = fleet_clock(runtime)
            clock.closed[expert_id] = max(clock.closed.get(expert_id, 0), window_boundary)
            clock.rounds.pop(expert_id, None)
            clock.round_durations.pop(expert_id, None)
            clock.round_indices.pop(expert_id, None)
            clock.round_policies.pop(expert_id, None)
            clock.stall_since.pop(expert_id, None)
            recorded = getattr(self, "_recorded_fold_closes", None)
            if recorded is None:
                recorded = self._recorded_fold_closes = {}
            self._metrics["owner_folds"] = (
                self._metrics.get("owner_folds", 0.0) + 1.0
            )
            for name in (f"fold_trigger_{close_reason}", f"fold_close_{close_reason}"):
                self._metrics[name] = self._metrics.get(name, 0.0) + 1.0
            self._metrics["fold_accepted_tokens"] = (
                self._metrics.get("fold_accepted_tokens", 0.0) + assignment_total
            )
            if expected_token_share is not None and expected_token_share > 0:
                self._metrics["fold_expected_tokens"] = (
                    self._metrics.get("fold_expected_tokens", 0.0) + expected_token_share
                )
                # Keep a matched numerator if some runtimes lack routing metadata.
                self._metrics["fold_fraction_accepted_tokens"] = (
                    self._metrics.get("fold_fraction_accepted_tokens", 0.0) + assignment_total
                )
                self._metrics["fold_accepted_token_fraction"] = (
                    self._metrics["fold_fraction_accepted_tokens"] / self._metrics["fold_expected_tokens"]
                )
                self._metrics["fold_last_accepted_token_fraction"] = assignment_total / expected_token_share
            recorded[key] = identity
        self._metrics["owner_fold_assignments"] = (
            self._metrics.get("owner_fold_assignments", 0.0)
            + assignment_total
        )
        if queued is not None:
            queued.pop(key, None)
        self._key_folded(key, completed_step, checksum=str(getattr(getattr(artifact, "manifest", None), "new_checksum", "") or ""))

    # ---- background fold pipeline (WP1, 2026-09-14) -------------------------

    @property
    def _pending_owner_folds(self) -> dict:
        pending = getattr(self, "_pending_owner_folds_map", None)
        if pending is None:
            pending = self._pending_owner_folds_map = {}
        return pending

    def fold_pipeline(self):
        """The bounded background fold pipeline, constructed on first use from
        MESH_FEDERATED_RELORA_FOLD_PIPELINE=1 (default off: every fold stays
        synchronous, byte for byte the shipped behaviour). Staleness bound
        MESH_FEDERATED_RELORA_FOLD_PIPELINE_MAX_AGE_STEPS (default 2 fold
        cadences). None when off or after it poisoned itself."""
        if hasattr(self, "_fold_pipeline_obj"):
            pipeline = self._fold_pipeline_obj
            return pipeline if (pipeline is not None and pipeline.enabled) else None
        self._fold_pipeline_obj = None
        sidecar = os.environ.get("MESH_FEDERATED_RELORA_FOLD_SIDECAR", "0") == "1"
        if not sidecar and os.environ.get("MESH_FEDERATED_RELORA_FOLD_PIPELINE", "0") != "1":
            return None
        if sidecar:
            # r34: the tail runs in a separate PROCESS (no GIL contention with the step)
            from mesh.model.federated_relora_fold_sidecar import FoldSidecarPipeline as FoldPipeline
        else:
            from mesh.model.federated_relora_fold_pipeline import FoldPipeline

        try:
            cadence = max(1, int(self._fold_every_steps()))
        except Exception:  # noqa: BLE001 - default cadence
            cadence = 150
        max_age = int(
            os.environ.get("MESH_FEDERATED_RELORA_FOLD_PIPELINE_MAX_AGE_STEPS", "0") or 0
        ) or 2 * cadence
        pipeline = FoldPipeline(max_age_steps=max_age, log=lambda m: _safe_print(m, flush=True))
        self._fold_pipeline_obj = pipeline
        self.bridge.enable_fold_pipeline(pipeline)
        _safe_print(
            f"[fold-pipeline] enabled ({'sidecar process' if sidecar else 'thread'}): owner fold tails (requantize + encode) run "
            f"off the training thread; staleness bound {max_age} steps",
            flush=True,
        )
        return pipeline

    def _commit_ready_owner_folds(
        self, completed_step: int, *, wait: bool = False, timeout_s: float | None = None
    ) -> int:
        """Training thread, model-safe boundary: issue + stage every finished
        deferred tail (FIFO). ``wait`` blocks for unfinished tails (checkpoint
        and terminal drains). A stale result (base moved, age over the
        bound) or a worker failure abandons the fold (reservation released,
        repair requested); a failure also poisons the pipeline so every later
        fold runs synchronously, logged once. Returns the number committed."""
        pending = self._pending_owner_folds
        # r37 A3: the same FIFO also carries the bridge's fold_admit tickets. Keep draining
        # while any is in flight even with no tail pending, or an admit result is stranded
        # behind the head of the queue and its key defers forever.
        _admit_pending = getattr(self.bridge, "admit_tickets_pending", None)
        _admit_in_flight = int(_admit_pending() if _admit_pending is not None else 0)
        if not pending and not _admit_in_flight:
            # Round 4: a transaction that escaped the commit (exception after
            # the masters moved) has no controller entry -- resolve it here.
            self._resolve_escaped_fold_transactions("post-apply failure escaped the commit")
            return 0
        self.fold_pipeline()  # ensure constructed (a resume may carry no pipeline yet)
        pipeline = getattr(self, "_fold_pipeline_obj", None)
        if pipeline is None:
            # No pipeline (never enabled in this process): nothing can finish
            # these tails on a worker -- retry them synchronously or roll back.
            committed = 0
            from mesh.model.federated_relora_fold_pipeline import FoldOutcome as _FoldOutcome

            for key, (pending_fold, ctx) in list(pending.items()):
                if ctx.outcome is None and ctx.result is None:
                    ctx.outcome = _FoldOutcome(
                        ticket=None, status="unfinished", reason="no pipeline to finish the tail"
                    )
                committed += self._process_fold_outcome(key, pending_fold, ctx, completed_step)
            _abandon = getattr(self.bridge, "abandon_admit_tickets", None)
            if _abandon is not None and _admit_in_flight:
                # No pipeline left to finish them: the keys fold admission synchronously.
                _abandon("no_pipeline")
            if committed and self._state_batch_enabled:
                self._flush_state_batches(completed_step)
            return committed

        def _live_base_of(key):
            _ri, _eid, _rt = self.bridge._runtime_for(getattr(key, "key", key))
            return int(_rt.base_versions[_eid])

        committed = 0
        # Review round 5 (#3): outcomes are consumed ONE AT A TIME. An entry
        # keeps its taken outcome (and its issued result) until its commit
        # succeeds, so a commit exception on one key retries that key on the
        # next call and never strands the tickets behind it (they stay in
        # the pipeline, untaken). First the entries whose commit raised
        # earlier, then new outcomes.
        for key, (pending_fold, ctx) in list(pending.items()):
            if ctx.outcome is None and ctx.result is None:
                continue
            committed += self._process_fold_outcome(key, pending_fold, ctx, completed_step)
        while True:
            outcomes = pipeline.take(
                step=int(completed_step), live_base_of=_live_base_of, wait=wait, timeout_s=timeout_s, limit=1
            )
            if not outcomes:
                break
            outcome = outcomes[0]
            key = outcome.ticket.key
            _deliver = getattr(self.bridge, "deliver_admit_outcome", None)
            if _deliver is not None and _deliver(outcome):
                # r37 A3: an ADMIT ticket -- its decisions go to the bridge, not here.
                self._metrics["fold_admit_outcomes"] = (
                    self._metrics.get("fold_admit_outcomes", 0.0) + 1.0
                )
                continue
            entry = pending.get(key)
            if entry is None:
                self._metrics["fold_tail_orphan_results"] = (
                    self._metrics.get("fold_tail_orphan_results", 0.0) + 1.0
                )
                continue
            pending_fold, ctx = entry
            ctx.outcome = outcome
            committed += self._process_fold_outcome(key, pending_fold, ctx, completed_step)
        self._resolve_escaped_fold_transactions("post-apply failure escaped the commit")
        if committed and self._state_batch_enabled:
            self._flush_state_batches(completed_step)
        return committed

    def _process_fold_outcome(self, key, pending_fold, ctx, completed_step: int) -> int:
        """Commit one taken outcome (issue + publish/stage) or recover it. The
        controller entry is dropped only once this returns; on an exception
        the entry keeps its outcome/result and is retried on the next call;
        a second failure stops retrying and resolves the transaction
        (rollback/discard) if it is still open -- an issued-but-unstaged
        artifact is left to the repair path, loudly."""
        pending = self._pending_owner_folds
        if ctx.outcome is not None and ctx.outcome.status == "timeout":
            import time as _time
            try:
                self._resolve_pending_fold_before_reset(key, "fold tail deadline")
            except Exception as _rb_error:  # noqa: BLE001 - r33 round 4: a failed rollback is a
                # quarantine (masters unknown), never a raise and never a re-offer
                self._metrics["fold_tail_timeout_rollback_failed"] = self._metrics.get("fold_tail_timeout_rollback_failed", 0.) + 1
                _safe_print(f"FOLD_TAIL_TIMEOUT_ROLLBACK_FAILED key={key.wire_key}: {_rb_error!r} (contained)", flush=True)
                pending.pop(key, None)
                record = self._key_timeout(key, int(completed_step))
                if record is not None and record.state != "QUARANTINED":
                    record.reason = "pending_fold_tail_timeout_rollback_failed"
                    self._quarantine_key_safely(key, record, int(completed_step), _time.time())
                return 0
            try:
                self.evidence_inbox.restore(ctx.roster, allowed_versions=ctx.allowed_versions)
            except Exception as _restore_error:  # noqa: BLE001
                self._metrics["fold_tail_timeout_evidence_lost"] = self._metrics.get("fold_tail_timeout_evidence_lost", 0.) + 1
                _safe_print(f"FOLD_TAIL_TIMEOUT_EVIDENCE_LOST key={key.wire_key}: {_restore_error!r}", flush=True)
            self._metrics["fold_tail_timeouts"] = self._metrics.get("fold_tail_timeouts", 0.) + 1
            # r33 round 2: fence the key for a cooldown (no immediate synchronous re-fold on the
            # training thread) and count the deadline; a second one quarantines the key
            cooldowns = getattr(self, "_shortfall_cooldowns", None)
            if cooldowns is None:
                cooldowns = self._shortfall_cooldowns = {}
            cooldown_steps = int(os.environ.get("MESH_FEDERATED_RELORA_TIMEOUT_COOLDOWN_STEPS", "0") or 0) or max(8, int(self._fold_every_steps()))
            cooldowns[key] = int(completed_step) + cooldown_steps
            record = self._key_timeout(key, int(completed_step))
            if self.fold_pipeline() is None and record is not None and record.state != "QUARANTINED":
                # no bounded worker is left to retry this tail off the training thread: isolate it
                record.reason = "pending_fold_tail_timeout_no_worker"
                self._quarantine_key_safely(key, record, int(completed_step), _time.time())
            return 0
        ctx.commit_attempts += 1
        try:
            if ctx.result is None:
                outcome = ctx.outcome
                if outcome.status != "ok":
                    self._metrics[f"fold_tail_{outcome.status}"] = (
                        self._metrics.get(f"fold_tail_{outcome.status}", 0.0) + 1.0
                    )
                    if outcome.status == "error" and not getattr(self, "_fold_pipeline_failure_logged", False):
                        self._fold_pipeline_failure_logged = True
                        _safe_print(
                            "[fold-pipeline] DISABLED after a worker failure "
                            f"({outcome.reason}); owner folds continue synchronously",
                            flush=True,
                        )
                    result = self._recover_deferred_fold(
                        key, pending_fold, ctx, f"{outcome.status}: {outcome.reason}", completed_step
                    )
                    if result is None:
                        pending.pop(key, None)   # rolled back / discarded: nothing to publish
                        return 0
                else:
                    result = self.bridge.finish_pending_fold(pending_fold, outcome.result)
                    if result is None:
                        self._metrics["fold_tail_refused_at_commit"] = (
                            self._metrics.get("fold_tail_refused_at_commit", 0.0) + 1.0
                        )
                        result = self._recover_deferred_fold(
                            key, pending_fold, ctx, "artifact issuance refused at commit", completed_step
                        )
                        if result is None:
                            pending.pop(key, None)
                            return 0
                # Issued (normal or recovered): kept on the entry until the
                # publication below succeeds (Review round 6).
                ctx.result = result
            self._after_owner_fold_committed(
                key,
                ctx.result.artifact,
                runtime=ctx.runtime,
                expert_id=ctx.expert_id,
                assignment_total=(
                    ctx.result.accepted_assignment_total
                    if ctx.window_boundary is not None else ctx.assignment_total
                ),
                completed_step=int(completed_step),
                trigger_mode=ctx.trigger_mode,
                window_boundary=ctx.window_boundary,
                close_reason=ctx.close_reason,
                expected_token_share=ctx.expected_token_share,
                intake_watermark=ctx.intake_watermark,
                folded_evidence_keys=ctx.folded_evidence_keys,
            )
        except Exception as error:
            self._metrics["fold_tail_commit_exceptions"] = (
                self._metrics.get("fold_tail_commit_exceptions", 0.0) + 1.0
            )
            if ctx.commit_attempts >= 2:
                _kept = getattr(getattr(ctx, "result", None), "artifact", None)
                _kept_idem = getattr(getattr(_kept, "manifest", None), "idempotency_key", None)
                if _kept is not None and _kept_idem is not None and _kept_idem not in self._pending_state_publish \
                        and _kept_idem not in (getattr(self, "_delivered_publications", None) or ()) and not any(
                    getattr(getattr(a, "manifest", None), "idempotency_key", None) == _kept_idem
                    for a, _t in (getattr(self, "_state_batch_buffer", None) or ())
                ):
                    # r33 round 9/10: an issued artifact is never lost with its entry -- it rides the
                    # publish retry queue (the pump quarantines the key when it cannot be delivered);
                    # the entry keeps ownership until the hand-off succeeds
                    try:
                        self._queue_publish_retry(_kept, priority=1.0,
                                                  deadline_step=int(completed_step) + self.config.publish_deadline_steps,
                                                  step=int(completed_step), kind="fold")
                    except Exception as _retain_error:  # noqa: BLE001
                        self._metrics["fold_tail_retention_failures"] = self._metrics.get("fold_tail_retention_failures", 0.0) + 1.0
                        _safe_print(f"FOLD_TAIL_RETENTION_FAILED key={key.wire_key}: {_retain_error!r}; entry kept", flush=True)
                        return 0
                    self._metrics["fold_tail_artifact_kept_after_two_failures"] = (
                        self._metrics.get("fold_tail_artifact_kept_after_two_failures", 0.0) + 1.0)
                pending.pop(key, None)
                if key in self._open_fold_transactions():
                    try:
                        self.bridge.resolve_open_fold_transaction(key, f"commit failed twice: {error!r}")
                    except Exception as resolve_error:  # noqa: BLE001 - stays open, blocks readiness
                        _safe_print(
                            f"[fold-pipeline] fold for {key.wire_key} could not be resolved after two "
                            f"commit failures ({resolve_error!r}); checkpoint readiness stays refused",
                            flush=True,
                        )
                else:
                    self._metrics["fold_tail_issued_unstaged"] = (
                        self._metrics.get("fold_tail_issued_unstaged", 0.0) + 1.0
                    )
                    _safe_print(
                        f"[fold-pipeline] fold for {key.wire_key} issued its artifact but its "
                        f"publication failed twice ({error!r}); the repair path re-roots the key",
                        flush=True,
                    )
                    _request = getattr(self.bridge, "_request_repair", None)
                    if _request is not None:
                        _request(key, "fold_publication_failed")
                self._key_failure(key, int(completed_step), error)
                self._key_failure(key, int(completed_step), error)   # two commit failures = quarantine
            else:
                self._key_failure(key, int(completed_step), error)
            return 0   # r33 round 3: contained; the entry is retried once, then resolved (rollback/discard)
        pending.pop(key, None)
        return 1

    def _open_fold_transactions(self) -> tuple:
        probe = getattr(self.bridge, "open_fold_transaction_keys", None)
        if probe is None:
            return ()
        try:
            return tuple(probe())
        except Exception:  # noqa: BLE001 - a broken probe must not unblock a checkpoint
            return ("<unknown>",)

    def _resolve_escaped_fold_transactions(self, reason: str) -> int:
        """Review round 4 (#3): transactions the bridge holds open with no
        controller entry -- the commit raised after the masters moved. Roll
        them back (or discard on a replaced lineage) so readiness can be
        granted again; an unrecoverable one stays open and keeps blocking."""
        resolved = 0
        for key in self._open_fold_transactions():
            if key in self._pending_owner_folds or key == "<unknown>":
                continue
            try:
                self.bridge.resolve_open_fold_transaction(key, reason)
                resolved += 1
            except Exception as error:  # noqa: BLE001 - stays open, keeps blocking readiness
                _safe_print(
                    "[fold-pipeline] escaped fold transaction for "
                    f"{getattr(key, 'wire_key', key)} could not be resolved: {error!r}; "
                    "checkpoint readiness stays refused",
                    flush=True,
                )
        if resolved:
            self._metrics["fold_tail_escaped_resolved"] = (
                self._metrics.get("fold_tail_escaped_resolved", 0.0) + float(resolved)
            )
        return resolved

    def _resolve_pending_fold_before_reset(self, key, reason: str) -> None:
        """Review round 4 (#3): a lineage reset retires the key's cohort, so a
        fold still in flight for it is ROLLED BACK before the reset takes
        effect (the reset then publishes the pre-fold masters); its evidence
        is not re-offered (the reset purges it) and its worker result, if
        any, becomes an orphan. Never lets a retired cohort's ACKs or
        rollback state reach the new lineage."""
        self._pending_owner_folds  # materialize the map for the helper
        return _resolve_pending_fold_before_reset_for(self, key, reason)

    def _recover_deferred_fold(self, key, pending_fold, ctx, reason: str, completed_step: int):
        """Review round 2 (#3 PARTIAL): a deferred tail that failed, went
        stale or was refused at issuance never leaves the masters advanced
        with no artifact. The bridge RETRIES the tail synchronously against
        the live masters (one attempt) -- on success the fold is published
        and staged like any other (returns 1) -- or ROLLS BACK the fold
        (masters, decay product, momentum, anchors, staged target,
        reservation restored); then the cohort's evidence rows go back to
        the inbox so the same evidence folds again (returns 0). Runs on the
        training thread inside the readiness / drain path, so no checkpoint
        is serialized over an unrecovered fold."""
        result = self.bridge.recover_deferred_fold_tail(pending_fold, reason)
        if result is not None:
            # Review round 6: NOT published here -- the caller stores it on the
            # entry (ctx.result) and publishes through the same guarded path
            # as a normal commit, so a publication failure retries / flags.
            self._metrics["fold_tail_retried"] = (
                self._metrics.get("fold_tail_retried", 0.0) + 1.0
            )
            return result
        if getattr(pending_fold, "recovery", "") == "discarded":
            # Replaced lineage: the reset purged the cohort; nothing to re-offer.
            self._metrics["fold_tail_discarded"] = (
                self._metrics.get("fold_tail_discarded", 0.0) + 1.0
            )
            return None
        self._metrics["fold_tail_rolled_back"] = (
            self._metrics.get("fold_tail_rolled_back", 0.0) + 1.0
        )
        rows = tuple(a for a in (ctx.roster or ()) if a is not None)
        if rows:
            _ri, _eid, _rt = self.bridge._runtime_for(key)
            released = self.evidence_inbox.restore(
                rows,
                current_base_version=int(_rt.base_versions[_eid]),
                allowed_versions=tuple(int(v) for v in (ctx.allowed_versions or ())),
            )
            self._metrics["cohort_released_for_refresh"] = (
                self._metrics.get("cohort_released_for_refresh", 0.0) + float(released)
            )
        return None

    def quiesce_handoff_keys(self, keys) -> None:
        """Pause new owner folds for keys currently being exported in a planned handoff."""
        q = getattr(self, "_quiesced_handoff_keys", None)
        if q is None:
            q = self._quiesced_handoff_keys = set()
        for k in keys:
            q.add(k)

    def clear_quiesced_handoff_keys(self, keys=None) -> None:
        """Release planned-handoff fold quiesce for ``keys`` (or all keys when None)."""
        q = getattr(self, "_quiesced_handoff_keys", None)
        if not q:
            return
        if keys is None:
            q.clear()
        else:
            for k in keys:
                q.discard(k)

    def drain_fold_pipeline(self, completed_step: int, *, timeout_s: float = 30.0) -> int:
        """Commit every deferred tail, blocking up to ``timeout_s`` and saying
        why every 5 s. A tail still pending at the timeout is NOT abandoned
        (Review integrated review #3, P1: its masters moved and nothing
        serializes it -- abandoning before a terminal export or a fleet
        snapshot loses the fold); the drain raises TimeoutError and the
        caller's terminal path fails loudly."""
        import time as _drain_time

        deadline = _drain_time.monotonic() + float(timeout_s)
        committed = 0
        while True:
            remaining = deadline - _drain_time.monotonic()
            committed += self._commit_ready_owner_folds(
                int(completed_step), wait=True, timeout_s=max(0.05, min(5.0, remaining))
            )
            open_txns = self._open_fold_transactions()
            if not self._pending_owner_folds and not open_txns:
                return committed
            if _drain_time.monotonic() >= deadline:
                keys = sorted(k.wire_key for k in self._pending_owner_folds)
                open_keys = sorted(str(getattr(k, "wire_key", k)) for k in open_txns)
                self._metrics["fold_tail_drain_timeouts"] = (
                    self._metrics.get("fold_tail_drain_timeouts", 0.0) + 1.0
                )
                raise TimeoutError(
                    f"fold pipeline drain timed out after {float(timeout_s):.0f}s with "
                    f"{len(keys)} pending fold tail(s) {keys} and {len(open_keys)} open fold "
                    f"transaction(s) {open_keys}; the fold is neither abandoned nor checkpointable"
                )
            self._note_checkpoint_blocked_on_fold_tail()

    def _note_checkpoint_blocked_on_fold_tail(self) -> None:
        """Count every readiness/drain check blocked by a pending fold tail and
        log the reason at most every 5 s (keys, ages in steps, pipeline state)."""
        import time as _blk_time

        self._metrics["checkpoint_blocked_on_fold_tail"] = (
            self._metrics.get("checkpoint_blocked_on_fold_tail", 0.0) + 1.0
        )
        now = _blk_time.monotonic()
        last = getattr(self, "_fold_tail_block_logged_at", None)
        if last is not None and now - float(last) < 5.0:
            return
        self._fold_tail_block_logged_at = now
        self._metrics["checkpoint_blocked_on_fold_tail_logs"] = (
            self._metrics.get("checkpoint_blocked_on_fold_tail_logs", 0.0) + 1.0
        )
        pipeline = getattr(self, "_fold_pipeline_obj", None)
        highwater = int(self._poll_step_highwater)
        ages = {
            k.wire_key: highwater - int(getattr(getattr(p, "ticket", None), "submitted_step", highwater))
            for k, (p, _ctx) in self._pending_owner_folds.items()
        }
        open_txns = [getattr(k, "wire_key", k) for k in self._open_fold_transactions()]
        _safe_print(
            "[fold-pipeline] checkpoint readiness BLOCKED by "
            f"{len(ages)} pending fold tail(s) (key: age in steps) {ages} and "
            f"{len(open_txns)} open fold transaction(s) {open_txns}; pipeline "
            f"enabled={pipeline.enabled if pipeline is not None else None} "
            f"failure={pipeline.failure if pipeline is not None else None} "
            f"worker_pending={pipeline.pending_count() if pipeline is not None else 0}; "
            "the checkpoint waits for the tail to commit (never latches over it)",
            flush=True,
        )

    def _arm_genesis_census(self) -> int:
        """Genesis census (EXPERT_VERSION_LOG.md, user-decided): under
        MESH_FEDERATED_RELORA_GENESIS_CENSUS=1 an owner queues EVERY owned
        key into the resume-keyframe pump at its first mutating poll, so a
        v0 keyframe per owned key is published (paced by the pump budget and
        the state byte bucket, never a burst) and the relays' replica banks
        are seeded. Wire-free genesis publishes nothing otherwise, so the
        first patch of every expert parked on an empty relay bank.

        Exactly once per process: a checkpoint load sets the armed flag
        itself (its resume census already covers every owned key), so a
        resume never queues the census twice. Returns the number queued.
        """
        if getattr(self, "_genesis_census_armed", False):
            return 0
        self._genesis_census_armed = True
        if os.environ.get("MESH_FEDERATED_RELORA_GENESIS_CENSUS", "0") != "1":
            return 0
        queue = getattr(self, "_resume_keyframe_keys", None)
        if queue is None:
            queue = self._resume_keyframe_keys = []
        inflight = set(getattr(self, "_resume_keyframe_inflight", {}).values())
        already = set(queue) | inflight
        owned = [
            key
            for key in self.bridge._locations
            if _physical_owner_of(key.expert_id, self.world_size, layer_index=key.layer_index) == self.composer_id
            and key not in already
        ]
        if not owned:
            return 0
        queue.extend(owned)
        # Same fence as the resume census: owner folds wait per key until
        # its keyframe is poll-confirmed out of the publisher, so no fold
        # patch can overtake the v0 root on the wire.
        blocked = getattr(self, "_resume_keyframe_blocked", None)
        if blocked is None:
            blocked = self._resume_keyframe_blocked = set()
        blocked.update(owned)
        self._metrics["genesis_census_keyframes"] = (
            self._metrics.get("genesis_census_keyframes", 0.0) + float(len(owned))
        )
        _safe_print(
            f"[genesis-census] scheduling {len(owned)} owned-key v0 keyframe(s) "
            "for publication (relay replica banks seed from them; owner folds "
            "fenced per key until delivery)",
            flush=True,
        )
        return len(owned)

    def _pump_resume_keyframes(self, completed_step: int) -> None:
        """Feed post-resume owner repair keyframes to the publisher (#2).

        A few per poll: encode_keyframe reads authoritative state (cheap,
        no recompute), and the publisher's byte bucket paces the wire; the
        bound here only caps per-poll encode latency.
        """
        from mesh.runtime.fold_cadence import fleet_clock
        retirement_keys = set()
        coord = getattr(self.bridge, "coordinator", None)
        for runtime in getattr(coord, "runtimes", ()):
            if not runtime.config.fold_every_tokens:
                continue
            for eid in tuple(fleet_clock(runtime).retirement_pending):
                key = ExpertStateKey(runtime.layer_ordinal, eid)
                retirement_keys.add(key)
                if not self._repair_outstanding(key):
                    self.schedule_repair_keyframe(key)
        budget = 8
        # Review round-2 #2: the state queue is bounded and an owner fold
        # RAISES if its enqueue is refused -- keyframes must never crowd it.
        # Pump only into ample headroom; the rest waits for a later poll.
        publisher = self.state_publisher
        if (
            len(publisher._queue) * 2 >= publisher.max_queue_items
            or publisher._queued_bytes * 2 >= publisher.max_queue_bytes
        ):
            return
        # Cross-thread repair requests (schedule_repair_keyframe from a
        # transport poller) land in a deque and are adopted HERE, on the
        # poll thread, so the LIFO below is only ever mutated by this
        # thread (Review 51f2 review #2: a foreign append between the peek
        # and the pop popped the wrong key).
        requests = getattr(self, "_repair_request_queue", None)
        while requests:
            try:
                with _repair_lock_for(self):
                    requested = requests.popleft()
                    if requested not in requests:  # last copy: under the lock
                        getattr(self, "_repair_requested_keys", set()).discard(
                            requested
                        )
            except IndexError:
                break
            outcome = self._fence_queued_repair(requested)
            if outcome != "queued":
                # "fenced"/"inflight": already covered; "upgraded": the
                # queued repair was unfenced and is fenced now.
                self._metrics["requested_repair_keyframes_deduped"] = (
                    self._metrics.get("requested_repair_keyframes_deduped", 0.0)
                    + 1.0
                )
        deferred_pending: list = []
        backoff_skipped: set = set()
        pinned_skipped: set = set()
        while self._resume_keyframe_keys and budget > 0:
            key = self._resume_keyframe_keys[-1]
            if getattr(self, "_key_quarantined", lambda _key: False)(key) and key not in (
                getattr(self, "_resume_keyframe_carry", None) or {}
            ):
                # A CARRIED frame for a quarantined key is its F-A1 fence
                # (minted, publication backpressured): publish it; only
                # fresh repair MINTS are skipped while the key is fenced.
                self._resume_keyframe_keys.pop()
                continue
            if key in (getattr(self.bridge, "_restart_epoch_pins", None) or {}):
                # Coordinated restart mid-retry (round-6 H2): minting a bump
                # now would advertise a watermark below the pending
                # boundary. Wait at the front of the list, like a back-off.
                if key in pinned_skipped:
                    break
                pinned_skipped.add(key)
                self._resume_keyframe_keys.pop()
                self._resume_keyframe_keys.insert(0, key)
                self._metrics["resume_keyframes_pinned_deferred"] = (
                    self._metrics.get("resume_keyframes_pinned_deferred", 0.0)
                    + 1.0
                )
                continue
            # Encode-failure backoff (Review 51f2 r3 #2): a key whose last
            # encode failed waits out its backoff at the FRONT of the list;
            # seeing it again in this pass means every key is waiting.
            _retry_after = getattr(self, "_resume_keyframe_retry_after", None)
            if _retry_after and _retry_after.get(key, -1) > int(completed_step):
                if key in backoff_skipped:
                    break
                backoff_skipped.add(key)
                self._resume_keyframe_keys.pop()
                self._resume_keyframe_keys.insert(0, key)
                continue
            # Ownership re-validation at mint time (Review 51f2 review #3):
            # the key was scheduled under an earlier assignment; if the
            # active assignment moved it to another composer since, this
            # process must not mint (bump + self-stage + publish) for it.
            if _physical_owner_of(key.expert_id, self.world_size, layer_index=key.layer_index) != self.composer_id:
                self._resume_keyframe_keys.pop()
                self._resume_keyframe_blocked.discard(key)
                self._resume_keyframe_fence_since.pop(key, None)
                carry = getattr(self, "_resume_keyframe_carry", None)
                if carry:
                    carry.pop(key, None)
                self._metrics["resume_keyframe_dropped_not_owner"] = (
                    self._metrics.get("resume_keyframe_dropped_not_owner", 0.0)
                    + 1.0
                )
                _safe_print(
                    "[resume-keyframes] dropping scheduled repair for "
                    f"{key.wire_key}: this composer no longer owns it",
                    flush=True,
                )
                continue
            # Version-bump mint guard (51f2 fork fix): encode_keyframe claims
            # coordinator_version + 1. While this owner's OWN fold artifact
            # for the key is staged but not yet activated, the coordinator
            # still reads the pre-fold version and a keyframe minted now
            # would claim the fold's version with pre-fold bytes -- the
            # same-version conflict every receiver now refuses. Wait for
            # the activation (next mutating poll); folds stay fenced.
            receiver = getattr(self, "state_receiver", None)
            _pending_probe = getattr(receiver, "has_pending_state", None)
            _fold_probe = getattr(self.bridge, "fold_in_progress", None)
            # Review round-9 P1: a CARRIED artifact is already minted; the
            # mint guard below exists to avoid minting over pending own state
            # and must not hold a publish-only retry (it stayed behind the
            # guard until the cooldown let a SECOND reset mint over it).
            _carry_map = getattr(self, "_resume_keyframe_carry", None)
            _carried = _carry_map.get(key) if _carry_map else None
            if _carried is None and (
                (_pending_probe is not None and _pending_probe(key))
                or (_fold_probe is not None and _fold_probe(key))
            ):
                self._resume_keyframe_keys.pop()
                self._metrics["resume_keyframe_deferred_pending_activation"] = (
                    self._metrics.get(
                        "resume_keyframe_deferred_pending_activation", 0.0
                    )
                    + 1.0
                )
                # Bounded deferral (2026-09-09): a pending artifact that never
                # activates (a refused/unsubmittable own fold) kept the mint
                # deferred forever, the fold fence up until its TTL, and the
                # key frozen in a TTL/re-fence loop. Past
                # MESH_FEDERATED_RELORA_REPAIR_DEFER_MAX_POLLS the key's
                # lineage is RESET: the keyframe mints now (the pending
                # artifact is superseded) and the fence lifts at hand-off.
                _counts = getattr(self, "_repair_deferral_counts", None)
                if _counts is None:
                    _counts = self._repair_deferral_counts = {}
                if _fold_probe is not None and _fold_probe(key):
                    # start023 rows 104-106 (2026-09-10): the pending state is
                    # this owner's OWN fold artifact. Escalating past
                    # MAX_POLLS reset the lineage from the PRE-fold content
                    # (v12 keyframes carrying the v10 checksum on 68 keys,
                    # then every key on n13/n14 each cycle) and discarded the
                    # fold the fleet had already received. Never reset over
                    # our own fold: keep deferring; the receiver activates it
                    # within its delay (receiver-clock activation, own keys
                    # prepared first) and the bridge clears a genuinely lost
                    # own install after FOLD_FENCE_MAX_S, after which the
                    # ordinary deferral/reset path resumes.
                    self._metrics["resume_keyframe_deferred_own_fold"] = (
                        self._metrics.get("resume_keyframe_deferred_own_fold", 0.0) + 1.0
                    )
                    deferred_pending.append(key)
                    continue
                _absent_now = getattr(self, "_owner_absent_keys", None)
                if _absent_now and key in _absent_now:
                    # Waiting on our own capture (row 71): keep deferring, never reset.
                    self._metrics["resume_keyframe_deferred_owner_absent"] = (
                        self._metrics.get("resume_keyframe_deferred_owner_absent", 0.0) + 1.0
                    )
                    deferred_pending.append(key)
                    continue
                _counts[key] = _counts.get(key, 0) + 1
                # start023 row 87: polls are not a clock -- the poll lane runs
                # several times per step, so 32 polls could expire inside the
                # 4-step activation delay of the owner's OWN fold artifact and
                # reset a healthy key (n15: 16 resets / 1,247 deferrals in 250
                # steps). Require a STEP floor as well (default 32 steps, env
                # MESH_FEDERATED_RELORA_REPAIR_DEFER_MIN_STEPS; 0 = polls only).
                _first = getattr(self, "_repair_deferral_first_step", None)
                if _first is None:
                    _first = self._repair_deferral_first_step = {}
                _first.setdefault(key, int(completed_step))
                _waited_steps = int(completed_step) - int(_first[key])
                if (
                    _counts[key] > _repair_defer_max_polls()
                    and _waited_steps >= _repair_defer_min_steps()
                ):
                    _counts.pop(key, None)
                    _first.pop(key, None)
                    _reset = getattr(self, "trigger_lineage_reset", None)
                    if _reset is not None and _reset(
                        key, "deferred_mint", completed_step=int(completed_step)
                    ):
                        continue
                deferred_pending.append(key)
                continue
            carry = getattr(self, "_resume_keyframe_carry", None)
            artifact = carry.pop(key, None) if carry else None
            _head_probe = getattr(self.bridge, "head_is_keyframe", None)
            _head_steps = getattr(self, "_head_keyframe_step", None)
            _head_age = (
                int(completed_step) - int(_head_steps.get(key, -10**9))
                if _head_steps and key in _head_steps else 10**9
            )
            if (key not in retirement_keys
                    and artifact is None and _head_probe is not None and _head_probe(key)
                    and _head_age < _repair_head_min_age_steps()):
                # start023 row 76: the head already IS a repair/reset keyframe this
                # owner published; a lagging sender needs that frame delivered,
                # not head+1 (each extra version pushed every learner's rows out
                # of the ring and starved quorum on n9-n15). Drop the request and
                # release the fence; the relay serves the head.
                self._resume_keyframe_keys.pop()
                self._metrics["resume_keyframe_dedup_head_keyframe"] = (
                    self._metrics.get("resume_keyframe_dedup_head_keyframe", 0.0) + 1.0
                )
                _lift_repair_fence_for(self, key, "head_keyframe")
                continue
            try:
                if artifact is None:
                    artifact = self.bridge.encode_keyframe(key.wire_key)
            except Exception as error:  # noqa: BLE001
                # Encode failures may be transient (allocator pressure).
                # A repair is MANDATORY (Review 51f2 r3 #2): never abandon
                # it and never release its fold fence -- back off per key
                # (2^n polls, capped) and keep retrying; past the attempt
                # cap the process fails loudly rather than leave the key's
                # consumers silently unrepaired behind a lifted fence.
                retries = getattr(self, "_resume_keyframe_retries", None)
                if retries is None:
                    retries = self._resume_keyframe_retries = {}
                count = retries.get(key, 0) + 1
                retries[key] = count
                self._metrics["resume_keyframe_errors"] = (
                    self._metrics.get("resume_keyframe_errors", 0.0) + 1.0
                )
                if self._metrics["resume_keyframe_errors"] <= 5.0 or count % 8 == 0:
                    _safe_print(
                        "[resume-keyframes] encode failed for "
                        f"{key.wire_key} (attempt {count}): {error!r}",
                        flush=True,
                    )
                max_attempts = max(
                    1,
                    int(
                        os.environ.get(
                            "MESH_FEDERATED_RELORA_REPAIR_ENCODE_MAX_ATTEMPTS",
                            "32",
                        )
                        or 32
                    ),
                )
                if count >= max_attempts:
                    # r33 round 3: the mandatory repair is not abandoned -- the key is quarantined
                    # (its fence and base floor stay) and alarmed; training continues
                    import time as _time
                    _ledger = getattr(self, "_key_recovery", None)          # stub-tolerant (r33 round 21)
                    _quarantine = getattr(self, "_quarantine_key_safely", None)
                    if _ledger is not None and _quarantine is not None:
                        record = _ledger().get(key)
                        if record is None:
                            from mesh.model.federated_relora_resilience import KeyRecovery
                            record = _ledger()[key] = KeyRecovery(last_step=int(completed_step), last_at=_time.time())
                        if record.state != "QUARANTINED":
                            record.reason = "repair_encode_exhausted"
                            _quarantine(key, record, int(completed_step), _time.time())
                    self._metrics["repair_encode_quarantined"] = self._metrics.get("repair_encode_quarantined", 0.0) + 1.0
                    _safe_print(f"[resume-keyframes] repair keyframe for {key.wire_key} failed to encode {count} times: quarantined (no raise)", flush=True)
                    # the key leaves the pump's list here (quarantined keys are skipped anyway; a
                    # stub without a ledger must not loop on it forever)
                    if self._resume_keyframe_keys and self._resume_keyframe_keys[-1] == key:
                        self._resume_keyframe_keys.pop()
                    continue
                _retry_after = getattr(self, "_resume_keyframe_retry_after", None)
                if _retry_after is None:
                    _retry_after = self._resume_keyframe_retry_after = {}
                _retry_after[key] = int(completed_step) + min(2 ** count, 64)
                # Rotate to the front; break so this poll does not spin.
                self._resume_keyframe_keys.pop()
                self._resume_keyframe_keys.insert(0, key)
                break
            outcome = _publish_repair_artifact_for(self, key, artifact, int(completed_step))
            if outcome == "carried":
                # Queue pressure: retry on a later poll with the carried frame.
                break
            self._resume_keyframe_keys.pop()
            _counts = getattr(self, "_repair_deferral_counts", None)
            if _counts:
                _counts.pop(key, None)
            if outcome == "published":
                budget -= 1
        if deferred_pending:
            # Front of the list: the pump consumes the tail, so these wait
            # for every other scheduled key and come back after activation.
            # Never twice: a carried reset may have re-queued its key already.
            self._resume_keyframe_keys[0:0] = [
                k for k in deferred_pending if k not in self._resume_keyframe_keys
            ]

    def _lift_repair_fence(self, key: ExpertStateKey, why: str) -> None:
        _lift_repair_fence_for(self, key, why)

    def _publish_repair_artifact(
        self, key: ExpertStateKey, artifact, completed_step: int
    ) -> str:
        return _publish_repair_artifact_for(self, key, artifact, completed_step)

    def _within_refence_backoff(self, key: ExpertStateKey) -> bool:
        return _within_refence_backoff_for(self, key)

    def trigger_lineage_reset(
        self,
        key: ExpertStateKey,
        reason: str,
        *,
        manual: bool = False,
        completed_step: int | None = None,
    ) -> bool:
        """Reset ``key``'s lineage (2026-09-09): publish the owner's CURRENT
        state as a keyframe at head+1 with a bumped lineage epoch and a
        forced head restart, through the normal repair publication path.
        Every receiver adopts it unconditionally (poison, repair debt,
        pending evidence and adapter/EF/anchor state for the key die) and
        re-anchors; the relay snapshots it. Detectors: fence TTL, re-fence,
        a repair mint deferred past MESH_FEDERATED_RELORA_REPAIR_DEFER_MAX_POLLS,
        a wrong-base cohort from >= N distinct live senders over M
        consecutive folds; the manual expert_repair control (reason
        "manual") bypasses the per-key cooldown
        (MESH_FEDERATED_RELORA_LINEAGE_RESET_COOLDOWN_S, default 600).
        Returns True when a reset keyframe was minted."""
        if _physical_owner_of(key.expert_id, self.world_size, layer_index=key.layer_index) != self.composer_id:
            return False
        now = time.time()
        last_map = getattr(self, "_lineage_reset_last", None)
        if last_map is None:
            last_map = self._lineage_reset_last = {}
        last = last_map.get(key)
        if not manual and last is not None and now - float(last) < _lineage_reset_cooldown_s():
            self._metrics["lineage_resets_suppressed"] = (
                self._metrics.get("lineage_resets_suppressed", 0.0) + 1.0
            )
            return False
        if not manual:
            # rows 104-106: a reset publishes the owner's CURRENT bank as the
            # new root and invalidates the pending own artifact, so a reset
            # while this owner's own fold is still pending discards that fold
            # for the whole fleet. Refuse; the detector re-fires once the
            # fold has activated (or the bridge cleared a lost fence).
            _fold_probe = getattr(getattr(self, "bridge", None), "fold_in_progress", None)
            try:
                _own_fold_pending = bool(_fold_probe(key)) if _fold_probe is not None else False
            except Exception:  # noqa: BLE001 - probe failure never blocks the reset
                _own_fold_pending = False
            if _own_fold_pending:
                self._metrics["lineage_resets_refused_own_fold_pending"] = (
                    self._metrics.get("lineage_resets_refused_own_fold_pending", 0.0) + 1.0
                )
                return False
        step = int(completed_step) if completed_step is not None else int(
            getattr(self, "_poll_step_highwater", 0) or 0
        )
        # Review round 4 (#3): the manual path bypasses the own-fold refusal
        # above, so a deferred fold tail still pending for the key is
        # resolved (rolled back) BEFORE the reset takes effect; an escaped
        # transaction likewise. Nothing of the retired cohort survives.
        try:
            _resolve_pending_fold_before_reset_for(self, key, str(reason))
        except Exception as _resolve_error:  # noqa: BLE001 - r33 round 5: a reset over an
            # unresolvable fold is refused, never raised (the caller's ladder continues)
            self._metrics["lineage_resets_refused_unresolved_fold"] = (
                self._metrics.get("lineage_resets_refused_unresolved_fold", 0.0) + 1.0)
            _safe_print(f"LINEAGE_RESET_REFUSED key={key.wire_key}: pending fold unresolved ({_resolve_error!r})", flush=True)
            return False
        # Review round-7 P2: mint FIRST. A transient encode failure must leave
        # the fence, the queued repair and the pending state exactly as they
        # were, so the next audit retries; only a minted reset supersedes them.
        # Review round-9 P1: the owner's OWN receiver may hold or have staged a
        # version/lineage above the bridge's counters (received state from a
        # previous process); a reset below them is refused by the self-stage.
        _floors = getattr(self.state_receiver, "floors", None)
        try:
            _vf, _lf = _floors(key) if _floors is not None else (None, None)
        except Exception:  # noqa: BLE001 - unknown key: no floor
            _vf, _lf = None, None
        try:
            artifact = self.bridge.encode_keyframe(
                key.wire_key, lineage_reset=True, reason=str(reason),
                version_floor=_vf, lineage_floor=_lf, require_self_stage=True,
            )
        except Exception as error:  # noqa: BLE001 - transient encode failure or self-stage refusal
            self._metrics["lineage_reset_errors"] = (
                self._metrics.get("lineage_reset_errors", 0.0) + 1.0
            )
            if type(error).__name__ == "OwnerSelfStageRefused":
                self._metrics["lineage_reset_self_stage_refused"] = (
                    self._metrics.get("lineage_reset_self_stage_refused", 0.0) + 1.0
                )
            _safe_print(
                f"[lineage-reset] encode FAILED for {key.wire_key} "
                f"(reason={reason}): {error!r}",
                flush=True,
            )
            return False
        # The reset supersedes every scheduled/queued repair for the key
        # and the fence that waited on it.
        _lift_repair_fence_for(self, key, "reset")
        queue = getattr(self, "_resume_keyframe_keys", None)
        if queue:
            self._resume_keyframe_keys = [k for k in queue if k != key]
        for name in ("_resume_keyframe_carry", "_repair_deferral_counts",
                     "_repair_deferral_first_step",
                     "_resume_keyframe_retry_after", "_resume_keyframe_retries",
                     "_learner_repair_optional"):
            mapping = getattr(self, name, None)
            if mapping:
                mapping.pop(key, None)
        due = getattr(self, "_learner_repair_due", None)
        if due:
            due.discard(key)
        with _repair_lock_for(self):
            requested = getattr(self, "_repair_requested_keys", None)
            if requested:
                requested.discard(key)
        # Review round-8 P1: NO whole-key invalidation here. encode_keyframe
        # already self-staged the reset through the receiver, and a keyframe
        # with a strictly higher lineage epoch re-roots the key in stage()
        # (_accept_reroot drops the old tail, poison and repair debt
        # atomically). Invalidating afterwards threw the freshly staged reset
        # away and left its dedup identity behind.
        outcome = _publish_repair_artifact_for(self, key, artifact, step)
        last_map[key] = now
        # start023 row 71: the reset advanced the base without a fold, so the
        # owner's own evidence row (structural under owner_full_control_variate)
        # is stale for every allowed version until the next capture, which the
        # cadence would schedule FOLD_EVERY steps out. Make it due now, and stop
        # treating the key as owner-absent (the next capture re-derives that).
        try:
            _ri, _expert_id, _runtime = self.bridge._runtime_for(key)
            del _ri
            _runtime.next_fold_steps[_expert_id] = 0
        except Exception:  # noqa: BLE001 - bookkeeping only, never block the reset
            pass
        _absent_after = getattr(self, "_owner_absent_keys", None)
        if _absent_after:
            _absent_after.discard(key)
        self._metrics["lineage_resets"] = self._metrics.get("lineage_resets", 0.0) + 1.0
        self._metrics[f"lineage_resets_{reason}"] = (
            self._metrics.get(f"lineage_resets_{reason}", 0.0) + 1.0
        )
        count = int(self._metrics["lineage_resets"])
        if count <= 32 or count % 100 == 0:
            manifest = artifact.manifest
            _safe_print(
                f"[lineage-reset] {key.wire_key} v{int(manifest.new_version)} "
                f"epoch={int(getattr(manifest, 'lineage_epoch', 0))} reason={reason} "
                f"manual={manual} outcome={outcome} step={step} total={count}",
                flush=True,
            )
        if outcome == "carried":
            # Review round-8 P1: publisher backpressure. The minted reset sits in
            # _resume_keyframe_carry and the pump publishes it WITHOUT
            # re-minting -- but only for a key it still visits, and the
            # fence must hold until the hand-off. Report "not done" so the
            # audit keeps its fence and arms no backoff.
            if key not in self._resume_keyframe_keys:
                self._resume_keyframe_keys.append(key)
            blocked = getattr(self, "_resume_keyframe_blocked", None)
            if blocked is None:
                blocked = self._resume_keyframe_blocked = set()
            blocked.add(key)
            since = getattr(self, "_resume_keyframe_fence_since", None)
            if since is None:
                since = self._resume_keyframe_fence_since = {}
            since.setdefault(key, int(step))
            self._metrics["lineage_resets_carried"] = (
                self._metrics.get("lineage_resets_carried", 0.0) + 1.0
            )
            return False
        return True

    def schedule_repair_keyframe(self, key: ExpertStateKey) -> bool:
        """Schedule an owner repair keyframe for ``key`` through the pump.

        The ONE minting path: the pump runs on the poll thread, applies the
        pending-activation guard, fences folds for the key until delivery,
        and self-stages the frame. Transports that field peer repair
        requests on their own poller thread (federated_relora_px) must
        route here rather than encode directly -- a concurrent mint races
        the training thread's fold for the same version. Returns False when
        this composer is not the owner or a repair is already scheduled or
        in flight.
        """
        if _physical_owner_of(key.expert_id, self.world_size, layer_index=key.layer_index) != self.composer_id:
            return False
        # APPEND-ONLY hand-off (Review 51f2 r3 #5): this may run on a
        # transport poller thread, so it reads and writes NO queue/fence
        # state -- deque.append is atomic. The pump adopts the request on
        # the mutating poll thread through _fence_queued_repair, which
        # dedups against queued/inflight work and upgrades an unfenced
        # queued repair to fenced. Every caller (bridge sinks, px, the
        # poll thread itself) uses this one door.
        requests = getattr(self, "_repair_request_queue", None)
        if requests is None:
            import collections as _collections

            requests = self._repair_request_queue = _collections.deque()
        with _repair_lock_for(self):
            # Append-only handoff (the pump dedups at adoption); the key set
            # is a membership INDEX so _repair_outstanding never iterates
            # the deque (round-4 H3).
            requested = getattr(self, "_repair_requested_keys", None)
            if requested is None:
                requested = self._repair_requested_keys = set()
            requests.append(key)
            requested.add(key)
        self._metrics["requested_repair_keyframes"] = (
            self._metrics.get("requested_repair_keyframes", 0.0) + 1.0
        )
        return True

    def _repair_lock(self):
        return _repair_lock_for(self)

    def _note_latest_repair_identity(
        self, key: ExpertStateKey, identity: str
    ) -> None:
        latest = getattr(self, "_resume_keyframe_latest", None)
        if latest is None:
            latest = self._resume_keyframe_latest = {}
        latest[key] = identity

    def _fence_queued_repair(self, key: ExpertStateKey) -> str:
        """Ensure a repair for ``key`` is queued AND fenced.

        Returns "queued" (newly scheduled + fenced), "upgraded" (was queued
        without a fence -- e.g. the fence TTL lifted before it minted -- and
        is fenced now), "fenced" (already queued and fenced) or "inflight"
        (a minted frame is out for delivery; its completion releases the
        fence). Every self-heal path that finds the key already queued
        must call this instead of returning: a required-owner fork
        surfacing behind an optional-learner repair must never stay
        unfenced (Review 51f2 r2 #4).
        """
        queue = getattr(self, "_resume_keyframe_keys", None)
        if queue is None:
            queue = self._resume_keyframe_keys = []
        if _repair_inflight_latest_for(self, key):
            # A minted frame is already handed to the publisher (its 1e6
            # priority orders it ahead of any later patch). 2026-09-09: the
            # fence no longer waits for consumer confirmation, so an
            # in-flight repair never re-arms it (the re-arm was the second
            # half of the start022 fence loop); counted only.
            self._metrics["repair_requests_inflight_dedup"] = (
                self._metrics.get("repair_requests_inflight_dedup", 0.0) + 1.0
            )
            return "inflight"
        if key in queue:
            if key in self._resume_keyframe_blocked:
                return "fenced"
            # A re-fence right after a TTL release is the start022 loop
            # (fence -> TTL -> fold -> wrong-base -> re-fence, 513 steps
            # each): inside the backoff window the repair stays queued but
            # UNFENCED; otherwise the key's lineage is reset now.
            if _within_refence_backoff_for(self, key):
                self._metrics["refence_backoff_skipped"] = (
                    self._metrics.get("refence_backoff_skipped", 0.0) + 1.0
                )
                return "backoff"
            _reset = getattr(self, "trigger_lineage_reset", None)
            if _reset is not None and _reset(key, "refence"):
                return "reset"
            self._resume_keyframe_blocked.add(key)
            self._metrics["repair_fence_upgrades"] = (
                self._metrics.get("repair_fence_upgrades", 0.0) + 1.0
            )
            _safe_print(
                "[keyframe-self-heal] re-fencing queued repair keyframe for "
                f"{key.wire_key} (owner-role fork behind an unfenced repair)",
                flush=True,
            )
            return "upgraded"
        queue.append(key)
        if _within_refence_backoff_for(self, key):
            self._metrics["refence_backoff_skipped"] = (
                self._metrics.get("refence_backoff_skipped", 0.0) + 1.0
            )
            return "queued_unfenced"
        self._resume_keyframe_blocked.add(key)
        return "queued"

    def _on_repair_publish_failed(self, key, identity: str) -> bool:
        """A repair keyframe's publication expired/failed (round-6 H4).

        Latest-only, mirroring _release_resume_keyframe_fence: an obsolete
        older attempt's failure is ignored (its newer successor owns the
        key). A LATEST failure goes back through _fence_queued_repair so the
        fold fence is re-armed (the TTL may have lifted it) and the key is
        requeued exactly once -- never appended raw. Returns True when the
        key was requeued.
        """
        latest = (getattr(self, "_resume_keyframe_latest", None) or {}).get(key)
        if latest is not None and latest != identity:
            self._metrics["keyframe_stale_publish_failures"] = (
                self._metrics.get("keyframe_stale_publish_failures", 0.0) + 1.0
            )
            return False
        outcome = self._fence_queued_repair(key)
        self._metrics[f"keyframe_publish_failed_{outcome}"] = (
            self._metrics.get(f"keyframe_publish_failed_{outcome}", 0.0) + 1.0
        )
        return True

    def _release_resume_keyframe_fence(self, identity: str) -> None:
        key = self._resume_keyframe_inflight.pop(identity, None)
        try:   # r33 round 18: a failure after the pop restores the entry so a replay is not a no-op
            _release_resume_keyframe_fence_body_for(self, identity, key)
        except Exception:
            if key is not None:
                self._resume_keyframe_inflight.setdefault(identity, key)
            raise

    def _release_resume_keyframe_fence_body(self, identity: str, key) -> None:
        _release_resume_keyframe_fence_body_for(self, identity, key)

    def _repair_state_key(self, repair_key):
        """(runtime_index, expert_id) as the coordinator's repair sets carry it -> ExpertStateKey."""
        return _repair_state_key_for(self, repair_key)

    def _audit_repair_liveness(self, completed_step: int) -> None:
        """Age the resume fences and the legacy repair barrier, loudly.

        Both mechanisms trade progress for correctness per key; a dead owner
        must surface as an alert (and optionally a deadline action), never as
        keys silently frozen forever. Fresh schema-10 runs arm neither.
        """
        completed_step = int(completed_step)
        self._metrics["fenced_keys"] = float(len(self._resume_keyframe_blocked))
        if self._resume_keyframe_blocked:
            ttl = int(
                os.environ.get(
                    "MESH_FEDERATED_RELORA_KEYFRAME_FENCE_TTL_STEPS", "32"
                )
            )
            warn_after = int(
                os.environ.get("MESH_FEDERATED_RELORA_KEYFRAME_FENCE_WARN_STEPS", "64")
                or 64
            )
            warned = getattr(self, "_fence_warned", None)
            if warned is None:
                warned = self._fence_warned = set()
            for key in list(self._resume_keyframe_blocked):
                if getattr(self, "_key_quarantined", lambda _key: False)(key):
                    continue
                since = self._resume_keyframe_fence_since.setdefault(
                    key, completed_step
                )
                if warn_after > 0 and completed_step - since > warn_after and key not in warned:
                    warned.add(key)
                    self._metrics["fence_overdue_keys"] = (
                        self._metrics.get("fence_overdue_keys", 0.0) + 1.0
                    )
                    _safe_print(
                        f"[resume-keyframes] key {key.wire_key} fenced for "
                        f"{completed_step - since} steps (> {warn_after})",
                        flush=True,
                    )
                _last_handoff = int(getattr(self, "_last_fence_handoff_step", -1) or -1)
                _publisher_stalled = _last_handoff < 0 or completed_step - _last_handoff > ttl
                if ttl > 0 and completed_step - since > ttl and not _publisher_stalled:
                    # start023 row 98: the queue is draining (a hand-off
                    # landed within the last TTL steps); this key is simply
                    # behind others in the publisher. Keep the fence; the
                    # warn line above already names it. Counted once per
                    # (key, step): the audit runs twice per step under the
                    # overlapped cycle (Review round-4 P3).
                    _seen = getattr(self, "_fence_ttl_live_deferred_at", None)
                    if _seen is None:
                        _seen = self._fence_ttl_live_deferred_at = {}
                    if _seen.get(key) != int(completed_step):
                        _seen[key] = int(completed_step)
                        self._metrics["keyframe_fence_ttl_deferred_live_publisher"] = (
                            self._metrics.get("keyframe_fence_ttl_deferred_live_publisher", 0.0) + 1.0
                        )
                    continue
                if ttl > 0 and completed_step - since > ttl and not getattr(self, "_poll_mutating", True):
                    # Review round-2 P1 (2026-09-10): expiring the fence
                    # resets the lineage (a mint that moves the runtime's
                    # base/scale versions and invalidates receiver state),
                    # which is a MUTATING action; never do it from an
                    # overlapped poll(mutate=False). The next mutating poll
                    # (every step) runs this audit again and expires it.
                    self._metrics["keyframe_fence_ttl_deferred_nonmutating"] = (
                        self._metrics.get("keyframe_fence_ttl_deferred_nonmutating", 0.0) + 1.0
                    )
                    continue
                if ttl > 0 and completed_step - since > ttl:
                    # Review round-5 P2: the expiry releases the fence, sets
                    # the re-fence backoff and THEN resets the lineage; the
                    # reset is refused while this owner's own fold is
                    # pending (row 106 guard), which would leave the key
                    # unfenced with no reset and a backoff blocking fresh
                    # repairs. Check the guard's condition FIRST and keep
                    # deferring (counted) until the own fold has activated.
                    _fold_probe = getattr(getattr(self, "bridge", None), "fold_in_progress", None)
                    try:
                        _own_fold_pending = bool(_fold_probe(key)) if _fold_probe is not None else False
                    except Exception:  # noqa: BLE001 - probe failure never blocks expiry
                        _own_fold_pending = False
                    if _own_fold_pending:
                        self._metrics["keyframe_fence_ttl_deferred_own_fold"] = (
                            self._metrics.get("keyframe_fence_ttl_deferred_own_fold", 0.0) + 1.0
                        )
                        continue
                if ttl > 0 and completed_step - since > ttl:
                    # The fence orders keyframe-vs-patch; past the TTL the
                    # ordering benefit is gone and holding folds any longer
                    # only freezes the key. A consumer the release leaves
                    # one version behind (patch refused into repair before
                    # the keyframe lands) is healed by the owner's NEXT
                    # bumped repair keyframe -- its wrong-base evidence
                    # trips the self-heal shortfall path (same-version
                    # keyframes no longer exist; 51f2 fix).
                    #
                    # Review round-6 P2: for a key THIS composer owns the
                    # expiry IS the lineage reset; attempt it FIRST and only
                    # release the fence / arm the re-fence backoff when it
                    # minted. A refusal (cooldown, guard) keeps the fence
                    # and the repair request, counted, and is retried on
                    # the next mutating audit. A key this composer does not
                    # own (learner repair fence) has no reset to make: it
                    # is released as before.
                    _reset = getattr(self, "trigger_lineage_reset", None)
                    _own_key = _physical_owner_of(
                        key.expert_id, int(getattr(self, "world_size", 1) or 1),
                        layer_index=key.layer_index,
                    ) == int(getattr(self, "composer_id", 0) or 0)
                    if _own_key and _reset is not None:
                        _outcome = _reset(key, "fence_ttl", completed_step=completed_step)
                        if _outcome is False:
                            self._metrics["keyframe_fence_ttl_deferred_reset_refused"] = (
                                self._metrics.get("keyframe_fence_ttl_deferred_reset_refused", 0.0) + 1.0
                            )
                            continue
                    self._resume_keyframe_blocked.discard(key)
                    self._resume_keyframe_fence_since.pop(key, None)
                    warned.discard(key)
                    self._metrics["keyframe_fence_expired"] = (
                        self._metrics.get("keyframe_fence_expired", 0.0) + 1.0
                    )
                    _safe_print(
                        "[resume-keyframes] fence TTL expired for "
                        f"{key.wire_key} after {completed_step - since} "
                        "steps without publisher hand-off; releasing "
                        "its fold fence"
                        + (" (lineage reset minted)" if _own_key else ""),
                        flush=True,
                    )
                    # No re-fence for a while (the loop).
                    refence = getattr(self, "_refence_after", None)
                    if refence is None:
                        refence = self._refence_after = {}
                    refence[key] = completed_step + _refence_backoff_steps()
        else:
            self._resume_keyframe_fence_since.clear()
        unrepaired = self.bridge.coordinator.unrepaired_offnode_keys
        if not unrepaired:
            self._repair_barrier_since.clear()
            return
        for repair_key in unrepaired:
            self._repair_barrier_since.setdefault(repair_key, completed_step)
        oldest_age = max(
            completed_step - since
            for repair_key, since in self._repair_barrier_since.items()
            if repair_key in unrepaired
        )
        self._metrics["repair_barrier_blocked_keys"] = float(len(unrepaired))
        self._metrics["repair_barrier_oldest_age_steps"] = float(oldest_age)
        deadline = int(
            os.environ.get(
                "MESH_FEDERATED_RELORA_REPAIR_DEADLINE_STEPS", "1024"
            )
        )
        overdue = deadline > 0 and oldest_age > deadline
        if overdue and (
            os.environ.get(
                "MESH_FEDERATED_RELORA_REPAIR_DEADLINE_MODE", "alert"
            ).strip().lower()
            == "fail"
        ):
            # r33 round 2: never abort the box for keys whose owner keyframes never
            # arrived; quarantine them (bounded, alarmed, thawed on a real install)
            import time as _time
            quarantined = 0
            if not getattr(self, "_poll_mutating", True) or getattr(self, "_activation_frozen", False):
                return   # r33 round 3: quarantine only at a model-safe (mutating, unfrozen) poll
            for repair_key in sorted(unrepaired, key=str):
                key_age = completed_step - self._repair_barrier_since.get(repair_key, completed_step)
                if key_age <= deadline:
                    continue   # per-key age: only keys past the deadline
                # r33 round 4: unrepaired_offnode_keys holds (runtime_index, expert_id) tuples;
                # the recovery ledger is keyed by ExpertStateKey
                state_key = _repair_state_key_for(self, repair_key)
                if state_key is None:
                    continue
                record = self._key_recovery().get(state_key)
                if record is None:
                    from mesh.model.federated_relora_resilience import KeyRecovery
                    record = self._key_recovery()[state_key] = KeyRecovery(last_step=int(completed_step) - int(key_age), last_at=_time.time())
                if record.state != "QUARANTINED":
                    record.reason = "repair_deadline"
                    self._quarantine_key_safely(state_key, record, int(completed_step), _time.time())
                    # F-B1: an off-node (non-owned) key is never fenced on a
                    # learner -- it gets a targeted resync instead.
                    if record.state == "QUARANTINED":
                        quarantined += 1
            self._metrics["repair_deadline_quarantined"] = self._metrics.get("repair_deadline_quarantined", 0.0) + float(quarantined)
            _safe_print(
                f"REPAIR_DEADLINE quarantined={quarantined} unrepaired={len(unrepaired)} oldest_age={oldest_age} "
                f"deadline={deadline}: their owner keyframes never arrived (no raise)",
                flush=True,
            )
        if completed_step - self._repair_liveness_alerted_at >= 100:
            self._repair_liveness_alerted_at = completed_step
            stale = sorted(
                repair_key
                for repair_key, since in self._repair_barrier_since.items()
                if repair_key in unrepaired
                and completed_step - since > min(100, deadline or 100)
            )
            if stale:
                _safe_print(
                    "[repair-barrier] "
                    f"{len(unrepaired)} key(s) still blocked from "
                    f"folds/evidence (oldest {oldest_age} steps"
                    f"{', OVERDUE' if overdue else ''}); waiting on owner "
                    f"keyframes for e.g. {stale[:8]}",
                    flush=True,
                )

    def _note_delivered_publication(self, identity: str) -> None:
        """r33 round 10: bounded history of delivered identities (singles and batch members) so a
        late retry (reset / second-failure retention / non-token re-commit) never republishes."""
        delivered = getattr(self, "_delivered_publications", None)
        if delivered is None:
            from collections import OrderedDict
            delivered = self._delivered_publications = OrderedDict()
        delivered[identity] = True
        # eviction never drops an identity a retry entry still references (a late retry could
        # otherwise republish it); those rotate to the back. The retry bound (64 polls) is far
        # shorter than 16384 fold identities, so a pinned identity leaves within that bound.
        if len(delivered) > 16384:
            pinned = set(getattr(self, "_publish_retries", None) or {})
            for _entry in (getattr(self, "_orphaned_artifacts", None) or ()):
                try:
                    pinned.add(_entry[0].manifest.idempotency_key)
                except Exception:  # noqa: BLE001
                    pass
            for _a, _t in (getattr(self, "_state_batch_buffer", None) or ()):
                try:
                    pinned.add(_a.manifest.idempotency_key)
                except Exception:  # noqa: BLE001
                    pass
            spins = 0
            while len(delivered) > 16384 and spins < 256:
                oldest, _v = delivered.popitem(last=False)
                if oldest in pinned:
                    delivered[oldest] = True   # still referenced by an owner: rotate, never drop
                    spins += 1

    def _poll_state_publisher(self, completed_step: int) -> None:
        # Snapshot drains may run their control watermark ahead of training.
        # Direct publisher drains must obey the same monotonicity as poll().
        completed_step = max(int(completed_step), int(getattr(self, "_poll_step_highwater", 0)),
                             int(getattr(getattr(self, "_state_step_bucket", None), "last_step", 0)))
        if hasattr(self, "_terminal_control_origin"):
            completed_step = self._terminal_control_step(completed_step)
        self._poll_step_highwater = completed_step
        completed, failed = self.state_publisher.poll(completed_step=completed_step)
        for result in completed:
            # r33 round 11: the publisher has consumed this completion -- record delivery FIRST,
            # then run the per-item bookkeeping in isolation (one member's failure never skips the
            # others or a later result), and drop the batch membership LAST
            try:
                _final_id = result.artifact.manifest.idempotency_key
                # r33 round 16: the terminal obligation for this identity is void FIRST, before any
                # fallible member bookkeeping (a registration replay can never resurrect it)
                _reg = getattr(self, "_registration_retry", None)
                if _reg:
                    self._registration_retry = [o for o in _reg if o[0] != _final_id]
                if _final_id in getattr(self, "_final_master_publications", {}):
                    self._final_master_acked.add(_final_id)
                items = list(result.artifact.items) if isinstance(result.artifact, _StateBatchArtifact) else [result.artifact]
                for member in items:
                    try:   # per member: one failure never skips the others' delivery record
                        member_identity = member.manifest.idempotency_key
                        _note = getattr(self, "_note_delivered_publication", None)
                        if _note is not None:
                            _note(member_identity)
                        _forget = getattr(self, "_forget_accepted_publications", None)
                        if _forget is not None:
                            _forget((member_identity,))
                        self._pending_state_publish.pop(member_identity, None)
                    except Exception as _rec_error:  # noqa: BLE001
                        try:   # r33 round 17: the member's delivery bookkeeping is retried by the pump
                            _cr = getattr(self, "_completion_retry", None)
                            if _cr is None:
                                _cr = self._completion_retry = []
                            _cr.append(member)
                            self._metrics["publication_completion_record_failures"] = (
                                self._metrics.get("publication_completion_record_failures", 0.0) + 1.0)
                        except Exception:  # noqa: BLE001
                            pass
                for member in items:
                    member_identity = member.manifest.idempotency_key
                    for _name, _fn in (
                        ("retirement", lambda m=member: self._confirm_policy_retirement_publication(m)),
                        ("fence", lambda mi=member_identity: self._release_resume_keyframe_fence(mi)),
                        ("streak", lambda m=member: self._state_failure_streaks.pop(m.manifest.key, None)),
                    ):
                        try:
                            _fn()
                        except Exception as _cb_error:  # noqa: BLE001
                            try:   # r33 round 17: retried by the pump (all three callbacks are idempotent)
                                _cr = getattr(self, "_completion_retry", None)
                                if _cr is None:
                                    _cr = self._completion_retry = []
                                if not any(m is member for m in _cr):
                                    _cr.append(member)
                                self._metrics["publication_completion_callback_failures"] = (
                                    self._metrics.get("publication_completion_callback_failures", 0.0) + 1.0)
                                _safe_print(f"PUBLICATION_COMPLETION_{_name.upper()}_FAILED {member_identity}: {_cb_error!r} (retried)", flush=True)
                            except Exception:  # noqa: BLE001 - diagnostics never skip a member
                                pass
                _wid = result.artifact.manifest.idempotency_key
                if isinstance(result.artifact, _StateBatchArtifact):
                    self._state_batch_members.pop(_wid, None)
            except Exception as _result_error:  # noqa: BLE001
                try:
                    self._metrics["publication_completion_failures"] = self._metrics.get("publication_completion_failures", 0.0) + 1.0
                    _safe_print(f"PUBLICATION_COMPLETION_FAILED: {_result_error!r} (contained)", flush=True)
                except Exception:  # noqa: BLE001 - diagnostics never skip a result
                    pass
        _final_failed = set(failed).intersection(getattr(self, "_final_master_publications", {}))
        for identity in failed:
            if identity in _final_failed:
                self._pending_state_publish.pop(identity, None)
                continue   # the final-save rejection is raised AFTER every ordinary outcome is cleaned
            try:   # r33 round 14: one identity's cleanup failure never strands the others
                _release_failed_publication_for(self, identity)
            except Exception as _fail_error:  # noqa: BLE001
                try:   # r33 round 17: the identity's cleanup is retried by the pump
                    _cr = getattr(self, "_cleanup_retry", None)
                    if _cr is None:
                        _cr = self._cleanup_retry = []
                    if identity not in _cr:
                        _cr.append(identity)
                    self._metrics["publication_failure_cleanup_failures"] = (
                        self._metrics.get("publication_failure_cleanup_failures", 0.0) + 1.0)
                    _safe_print(f"PUBLICATION_FAILURE_CLEANUP_FAILED {identity}: {_fail_error!r} (retried)", flush=True)
                except Exception:  # noqa: BLE001
                    pass
        if _final_failed:
            raise RuntimeError("terminal owner publication failed; no final-save ACK is permitted")

    def _release_failed_publication(self, identity: str) -> None:
        _release_failed_publication_for(self, identity)


    def _escalate_state_failure(self, key: ExpertStateKey) -> None:
        """Schedule a live repair keyframe after repeated terminal drops.

        A terminally dropped ordinary patch leaves its consumers in
        repair_required with no backbone request path back; the resume
        keyframe pump already exists and budget-paces, so past a streak it
        doubles as the general repair path (round-4 #4a).
        """
        if _physical_owner_of(key.expert_id, self.world_size, layer_index=key.layer_index) != self.composer_id:
            return  # only the owner's keyframe is authoritative
        streak = self._state_failure_streaks.get(key, 0) + 1
        self._state_failure_streaks[key] = streak
        threshold = max(
            1,
            int(
                os.environ.get(
                    "MESH_FEDERATED_RELORA_STATE_FAILURE_STREAK", "3"
                )
            ),
        )
        if streak < threshold:
            return
        self._state_failure_streaks.pop(key, None)
        if key in self._resume_keyframe_keys:
            # Already queued: fence it if the TTL lifted the fence
            # (Review 51f2 r2 #4); never leave a repair unfenced.
            self._fence_queued_repair(key)
            return
        if key in self._resume_keyframe_blocked:
            return  # a repair keyframe is already in flight
        # APPEND: the pump consumes the TAIL, so this is front-of-line.
        self._resume_keyframe_keys.append(key)
        self._resume_keyframe_blocked.add(key)
        self._metrics["state_failure_repair_keyframes"] = (
            self._metrics.get("state_failure_repair_keyframes", 0.0) + 1.0
        )
        _safe_print(
            "[state-publish-terminal] scheduling live repair keyframe for "
            f"{key.wire_key} after {streak} consecutive terminal drops; "
            "folds fenced until delivery (TTL backstop applies)",
            flush=True,
        )

    def _activate_ready_state(self, completed_step: int) -> tuple[object, ...]:
        if self._activation_frozen:
            # Applying authoritative state mid-serialization is the one way a
            # checkpoint can actually tear. Ready artifacts stay queued in the
            # receiver and activate on the next poll after the checkpoint
            # completes -- deferred by a few hundred milliseconds, not lost.
            self._metrics["activation_frozen_polls"] = (
                self._metrics.get("activation_frozen_polls", 0.0) + 1.0
            )
            return ()
        activated = self.state_receiver.poll(
            completed_step=completed_step,
            training_step=getattr(self, "_training_step_hint", None),
        )
        for manifest in activated:
            _done: set = set()
            try:   # r33 round 6: one key's bookkeeping failure never loses the others' activations
                self._activation_bookkeeping(manifest, int(completed_step), _done)
            except Exception as error:  # noqa: BLE001
                try:   # r33 round 17/18: the receiver consumed this activation -- the steps not yet
                    # done are replayed with THIS step (never the pump's), each exactly once
                    _ar = getattr(self, "_activation_retry", None)
                    if _ar is None:
                        _ar = self._activation_retry = []
                    _ar.append((manifest, int(completed_step), _done))
                    self._metrics["activation_bookkeeping_failures"] = self._metrics.get("activation_bookkeeping_failures", 0.0) + 1.0
                    _safe_print(f"ACTIVATION_BOOKKEEPING_FAILED key={manifest.key.wire_key}: {error!r} (retried)", flush=True)
                except Exception:  # noqa: BLE001
                    pass
        return tuple(activated)

    def _activation_bookkeeping(self, manifest, completed_step: int, done: set | None = None) -> None:
        """Per-activation bookkeeping (r33 round 17/18/19): the non-fallible steps run first and
        are never replayed; each fallible step runs exactly once (`done` records it), always with
        the activation's ORIGINAL step. Scheduling is generation-checked: a replay re-schedules
        only if the key's schedule state is exactly what the failed attempt saw (a newer capture
        or activation in between wins and the replay skips), so mark_fold_tokens can never
        overwrite newer assignment totals and a newer capture's pending key is never cleared."""
        done = set() if done is None else done
        # r33 round 23: every activation of a key gets a serial at its FIRST (non-fallible) step;
        # the key remembers the latest serial. A replay whose serial is no longer the latest is
        # overtaken (any newer activation: later step, newer version, or a same-step same-version
        # re-root) and must not touch the newer recovery/installation record.
        _serials = getattr(self, "_activation_serial_latest", None)
        if _serials is None:
            _serials = self._activation_serial_latest = {}
        _my_serial = next((d[1] for d in done if isinstance(d, tuple) and d[0] == "serial"), None)
        if "pending" not in done:
            self._activation_serial_next = int(getattr(self, "_activation_serial_next", 0)) + 1
            _my_serial = self._activation_serial_next
            _serials[manifest.key] = _my_serial
            done.add(("serial", _my_serial))
            self._pending_keys.discard(manifest.key)
            self._pipeline_progress_step = int(completed_step)
            done.add("pending")
        _versions = getattr(self, "_last_activation_version", None)
        if _versions is None:
            _versions = self._last_activation_version = {}
        _newest = _versions.get(manifest.key)
        _this_version = int(getattr(manifest, "new_version", -1))
        _fresh = self._last_activation_step.get(manifest.key)
        # serial mismatch = any newer activation (incl. same-step same-version re-root); the
        # step/version predicates remain as belt and braces for replays without a serial
        _overtaken = (
            (_my_serial is not None and _serials.get(manifest.key) != _my_serial)
            or (_fresh is not None and int(_fresh) > int(completed_step))
            or (_newest is not None and _this_version >= 0 and int(_newest) > _this_version)
        )
        runtime_index, expert_id, runtime = self.bridge._runtime_for(manifest.key)
        del runtime_index
        if "schedule" not in done:
            snapshot = self._schedule_snapshot(runtime, int(expert_id))
            seen = next((d for d in done if isinstance(d, tuple) and d[0] == "sched_snapshot"), None)
            if seen is not None and seen[1] != snapshot:
                # newer schedule state landed since the failed attempt: the replay must not touch it
                self._metrics["activation_schedule_replay_skipped"] = (
                    self._metrics.get("activation_schedule_replay_skipped", 0.0) + 1.0)
                done.add("schedule")
            else:
                if seen is None:
                    done.add(("sched_snapshot", snapshot))
                runtime.schedule_next_fold(expert_id, completed_step)
                done.add("schedule")
        if "freshness" not in done:
            # Consumer-side age: when did we last APPLY authoritative state for this key. For
            # non-owned keys this is the freshness of the base we train adapters against.
            # r33 round 20: monotonic -- a replay of an older activation never rewinds a newer one
            _cur = self._last_activation_step.get(manifest.key)
            if _cur is None or int(_cur) <= int(completed_step):
                self._last_activation_step[manifest.key] = int(completed_step)
            if _this_version >= 0 and (_newest is None or _this_version >= int(_newest)):
                _versions[manifest.key] = _this_version
            done.add("freshness")
        if "installed" not in done:
            if _overtaken:
                self._metrics["activation_installed_replay_skipped"] = (
                    self._metrics.get("activation_installed_replay_skipped", 0.0) + 1.0)
            else:
                self._key_installed(manifest, completed_step)
            done.add("installed")
        if "retire" not in done:
            self._retire_prepared_uploads_for_key(manifest.key)
            done.add("retire")

    @staticmethod
    def _schedule_snapshot(runtime, expert_id: int) -> tuple:
        """The key's schedule state a scheduling attempt observes (r33 round 19)."""
        try:
            last = int(runtime.last_fold_steps[expert_id])
        except Exception:  # noqa: BLE001
            last = -1
        try:
            nxt = int(runtime.next_fold_steps[expert_id])
        except Exception:  # noqa: BLE001
            nxt = -1
        captured = None
        try:
            if runtime.config.fold_every_tokens:
                from mesh.runtime.fold_cadence import fleet_clock
                captured = fleet_clock(runtime).captured.get(int(expert_id))
        except Exception:  # noqa: BLE001
            captured = None
        return (last, nxt, captured)

    def _retire_prepared_uploads_for_key(self, key) -> int:
        """Drop the controller's handles for a key's uploads the publisher has
        already resolved; KEEP the ones still pending publication.

        Review b019 round-3 H1: an overtaking activation used to pop every
        handle for the key. The bridge retains a pending-publish snapshot
        (upload token) across that install, but the publisher's later
        success/failure callback then found no `PreparedLocalHeadEvidence`
        -- neither commit nor discard ran, the token and delta pin stayed
        live, and the capture gate held the key until the ring evicted it.
        """
        retired = 0
        held = getattr(self, "_prepared_uploads_retained", None)
        if held is None:
            held = self._prepared_uploads_retained = set()
        for identity, prepared in tuple(self._prepared_uploads.items()):
            if prepared.snapshot.key != key:
                continue
            if self.bridge.snapshot_pending_publish(prepared.snapshot):
                # Remembered so the publisher's completion retires it
                # (round-4 M6): activation for this key has already passed,
                # so nothing else would.
                held.add(identity)
                self._metrics["prepared_uploads_retained_pending"] = (
                    self._metrics.get("prepared_uploads_retained_pending", 0.0)
                    + 1.0
                )
                continue
            self._prepared_uploads.pop(identity, None)
            held.discard(identity)
            retired += 1
        return retired

    def _retire_if_activation_retained(self, identity: str) -> None:
        """A handle kept past its key's activation goes when the publisher
        is done with it (round-4 M6); otherwise it lingered until the next
        activation for the key -- indefinitely for a quiet key, and through
        every checkpoint drain (is_quiescent false until the deadline)."""
        held = getattr(self, "_prepared_uploads_retained", None)
        if held and identity in held:
            held.discard(identity)
            prepared = self._prepared_uploads.pop(identity, None)
            if prepared is not None:
                # Never assume activation released the gate (round-6 M7):
                # sibling-aware release is a no-op when a live capture owns
                # it and correct when nothing does.
                _release_pending_gate_if_last_for(self, prepared.snapshot.key)

    def _sweep_retained_prepared_uploads(self) -> int:
        """Backstop for retained handles whose publisher token is gone."""
        held = getattr(self, "_prepared_uploads_retained", None)
        if not held:
            return 0
        swept = 0
        for identity in tuple(held):
            prepared = self._prepared_uploads.get(identity)
            if prepared is None:
                held.discard(identity)
                continue
            if self.bridge.snapshot_pending_publish(prepared.snapshot):
                continue
            held.discard(identity)
            self._prepared_uploads.pop(identity, None)
            swept += 1
        return swept

    def _expire_prepared_upload(self, identity: str, prepared) -> bool:
        """TTL for a wedged prepared upload (round-3 M1).

        Only the publisher's own resolution may end a live upload: an entry
        whose row the publisher still holds (pending-publish) is kept, and
        a snapshot the bridge still tracks (delivered, awaiting ACK or ring
        eviction) is never discarded from here -- discarding it released
        the delta pin while the row could still be delivered or folded.
        The handle itself is retired once the publisher is done with it;
        the key re-enters capture either way.
        """
        if self.bridge.snapshot_pending_publish(prepared.snapshot):
            return False
        self._prepared_uploads.pop(identity, None)
        getattr(self, "_prepared_uploads_retained", set()).discard(identity)
        self._release_pending_gate_if_last(prepared.snapshot.key)
        return True

    def _release_pending_gate_if_last(self, key) -> None:
        _release_pending_gate_if_last_for(self, key)

    def _drop_prepared_upload(self, identity: str):
        return _drop_prepared_upload_for(self, identity)

    def _note_harvested_handle(self, identity: str, prepared) -> None:
        """Mark a freshly harvested handle as activation-retained when an
        activation for its key already passed between capture and harvest
        (round-5 M6): the key's base moved past the snapshot's base while
        the publisher still holds the row, so no later activation would
        retire it -- its completion must."""
        try:
            snapshot = prepared.snapshot
            # ACTIVATION is the signal (round-6 M7), not the runtime base:
            # owners advance base_versions synchronously at fold commit and
            # keyframe mint, long before the receiver activates.
            captured_at = int(prepared.encoded.artifact.manifest.source_step)
            activated_at = int(self._last_activation_step.get(snapshot.key, -1))
            if activated_at >= captured_at and self.bridge.snapshot_pending_publish(
                snapshot
            ):
                held = getattr(self, "_prepared_uploads_retained", None)
                if held is None:
                    held = self._prepared_uploads_retained = set()
                held.add(identity)
                self._metrics["prepared_uploads_retained_at_harvest"] = (
                    self._metrics.get("prepared_uploads_retained_at_harvest", 0.0)
                    + 1.0
                )
        except Exception:  # noqa: BLE001 - bookkeeping never fails a harvest
            pass

    def poll(
        self, *, completed_step: int, mutate: bool = True, training_step: int | None = None
    ) -> FederatedReLoRAControllerPoll:
        """Advance all background planes at one explicit model-safe boundary.

        `mutate=False` (the overlapped-poll mode, ae65 postmortem / Review
        blocking #3) runs ONLY the phases that never write live model state:
        governance, captures, evidence prepare/publish, prereduce, state
        publish. The two phases that mutate the authoritative bank --
        `_activate_ready_state` (receiver installs + coordinated restarts)
        and `_fold_ready_owner_evidence` (owner folds) -- are skipped; the
        caller MUST run `poll_mutations` at a model-safe boundary (after
        optimizer + Tier-1, no concurrent forward) to land them. Running the
        full poll concurrently with a training step tears the model: installs
        change expert bases mid-forward and restarts reset heads between the
        backward and the optimizer step that consumes its gradients.

        mutate=False additionally DEFERS the capture scope's exit fence
        (E2): the caller MUST call `fence_deferred_capture()` on the
        training thread after joining the overlapped worker and BEFORE
        optimizer.step -- see _capture_stream_scope.
        """


        if not mutate:
            self._defer_capture_fence = True
        try:
            # Receiver-clock activation (rows 104-108): the checkpoint drain
            # polls at a lookahead watermark and passes the REAL step here so
            # arrivals during the drain are stamped with it (receiver.poll).
            # Always the UNCLAMPED caller step (Review round-2 P2): _poll_body
            # clamps completed_step to its high-water mark, and after a
            # drain that clamp would otherwise become the arrival clock for
            # every normal poll until training caught up with the watermark.
            self._training_step_hint = int(
                completed_step if training_step is None else training_step
            )
            self._poll_mutating = bool(mutate)
            from mesh.runtime.host_profile import lane_profile
            with lane_profile():
                return self._poll_body(completed_step=completed_step, mutate=mutate)
        finally:
            if not mutate:
                self._defer_capture_fence = False


    def fence_deferred_capture(self) -> None:
        """Enqueue the deferred capture exit-fences on the CALLER's stream.

        Must run on the training thread after joining the overlapped poll
        worker and before optimizer.step (the first adapter WRITER after
        the capture reads). Idempotent; a no-op when nothing was deferred
        or on CPU deployments.
        """
        with self._deferred_capture_lock:
            events, self._deferred_capture_events = (
                self._deferred_capture_events, []
            )
        if not events:
            return
        stream = torch.cuda.current_stream()
        for event in events:
            stream.wait_event(event)

    def _poll_guard(self, name: str, fn):
        """r33 round 6: a poll sub-phase never raises into the training thread; a failure is
        counted (poll_step_failures, poll_step_failures_<name>) and printed with a 60 s cadence."""
        try:
            return fn()
        except Exception as error:  # noqa: BLE001
            try:   # the guard's own bookkeeping/diagnostics never raise
                import time as _time
                self._metrics["poll_step_failures"] = self._metrics.get("poll_step_failures", 0.0) + 1.0
                self._metrics[f"poll_step_failures_{name}"] = self._metrics.get(f"poll_step_failures_{name}", 0.0) + 1.0
                alarms = getattr(self, "_poll_guard_alarm_at", None)
                if alarms is None:
                    alarms = self._poll_guard_alarm_at = {}
                now = _time.time()
                if now - alarms.get(name, 0.0) >= 60.0:
                    alarms[name] = now
                    _safe_print(f"POLL_STEP_FAILED phase={name}: {error!r} (contained)", flush=True)
            except Exception:  # noqa: BLE001
                pass
            return None

    def _poll_body(
        self, *, completed_step: int, mutate: bool
    ) -> FederatedReLoRAControllerPoll:
        import time as _time

        _m = self._metrics

        # The controller's clock must never run backwards. Six call sites poll
        # with different watermarks: normal training passes `completed`, while
        # the checkpoint drain deliberately runs ahead at
        # `completed + activation_delay_steps + 2` so queued state can retire.
        # When the checkpoint finishes and training resumes at `completed + 1`,
        # that is BELOW the watermark the drain already used, and the byte
        # bucket rejects it -- "byte-bucket step cannot move backwards" killed
        # every rank at step 500.
        #
        # This was unreachable while the drain never completed; fixing the
        # barrier exposed it. Clamping here fixes all six call sites at once,
        # which matters because they legitimately disagree about the step and
        # always will. Ages computed against the clamped value can overstate by
        # at most the drain lookahead, which is a few steps.
        step = int(completed_step)
        if step < self._poll_step_highwater:
            _m["poll_step_clamped"] = _m.get("poll_step_clamped", 0.0) + 1.0
            step = self._poll_step_highwater
        else:
            self._poll_step_highwater = step
        completed_step = step

        # No abandon-on-grace here any more. It existed solely to force
        # `is_quiescent` true so the checkpoint barrier could pass, and it paid
        # for that by discarding ~181 captured-but-unfolded keys per composer
        # per checkpoint -- real fold work, thrown away every 500 steps. Now
        # that `checkpoint_ready` has a deadline and activation is frozen for
        # the drain, the barrier passes on its own and that evidence survives
        # to fold normally after the checkpoint. `_abandon_pending_for_checkpoint`
        # is kept for an explicit hard quiesce, but nothing calls it on a timer.

        def _lap_impl(name: str, since: float) -> float:
            now = _time.perf_counter()
            _m[name] = _m.get(name, 0.0) + (now - since) * 1000.0
            return now

        def _lap(name: str, since: float) -> float:
            try:   # r33 round 15: diagnostics never abort a poll
                return _lap_impl(name, since)
            except Exception:  # noqa: BLE001
                return since

        # GPU attribution: events recorded around each phase, harvested next
        # poll (a full training step later, so query() is effectively always
        # true) -- accumulates real device time without ever blocking.
        _cuda = torch.cuda.is_available()
        _reuse_events = os.environ.get("MESH_RELORA_REUSE_POLL_EVENTS", "0") == "1"
        _prev_events = getattr(self, "_poll_gpu_events", None)
        _reusable = {}
        if _cuda and _prev_events:
            harvested = True
            for _name, _ev0, _ev1 in _prev_events:
                try:
                    _m["pollgpu_event_queries"] = _m.get("pollgpu_event_queries", 0.0) + 1.0
                except Exception:  # noqa: BLE001
                    pass
                try:   # r33 round 16: profiling never aborts a poll
                    _ready = bool(_ev1.query())
                except Exception:  # noqa: BLE001
                    _ready = False
                if not _ready:
                    harvested = False
                    break
            if harvested:
                for _name, _ev0, _ev1 in _prev_events:
                    _m[f"pollgpu_{_name}_ms"] = _m.get(
                        f"pollgpu_{_name}_ms", 0.0
                    ) + (self._poll_guard("gpu_elapsed", lambda: _ev0.elapsed_time(_ev1)) or 0.0)
                _m["pollgpu_polls"] = _m.get("pollgpu_polls", 0.0) + 1.0
                if _reuse_events:
                    _reusable = {_name: (_ev0, _ev1) for _name, _ev0, _ev1 in _prev_events}
                self._poll_gpu_events = None

        _events: list = []

        def _gpu_lap_impl(name: str):
            if not _cuda or (_reuse_events and getattr(self, "_poll_gpu_events", None)):
                return
            if name in _reusable:
                _ev0, _ev1 = _reusable.pop(name)
            else:
                _ev0 = torch.cuda.Event(enable_timing=True)
                _ev1 = torch.cuda.Event(enable_timing=True)
                _m["pollgpu_event_allocations"] = _m.get("pollgpu_event_allocations", 0.0) + 2.0
            _events.append((name, _ev0, _ev1))
            return (_ev0, _ev1)

        def _gpu_lap(name: str):
            try:   # r33 round 15: diagnostics never abort a poll
                return _gpu_lap_impl(name)
            except Exception:  # noqa: BLE001
                return None

        try:
            _t = _time.perf_counter()
        except Exception:  # noqa: BLE001
            _t = 0.0
        # The pump MUTATES authoritative metadata (encode_keyframe advances
        # the owner's version and self-stages): mutating polls only. In
        # overlapped mode (mutate=False) it runs from poll_mutations at the
        # model-safe boundary instead (Review 51f2 review #6).
        if mutate:
            self._poll_guard("sweep_key_recovery", lambda: self._sweep_key_recovery(completed_step))
            self._poll_guard("retry_pinned_restarts", self._retry_pinned_restarts)
            self._poll_guard("arm_genesis_census", self._arm_genesis_census)
        if mutate and (
            self._resume_keyframe_keys
            or getattr(self, "_repair_request_queue", None)
        ):
            self._poll_guard("pump_resume_keyframes", lambda: self._pump_resume_keyframes(completed_step))
        self._poll_guard("audit_repair_liveness", lambda: self._audit_repair_liveness(completed_step))
        _pair = _gpu_lap("govern")
        if _pair is not None:
            self._poll_guard("gpu_record", _pair[0].record)
        self._poll_guard("govern_base_age", lambda: self._govern_base_age(completed_step, mutate=mutate))
        _t = _lap("poll_govern_ms", _t)
        if _pair is not None:
            self._poll_guard("gpu_record", _pair[1].record)
        self._poll_guard("poll_local_evidence_floor", lambda: self._poll_local_evidence_floor(completed_step))
        _t = _lap("poll_floor_ms", _t)
        self._poll_guard("poll_evidence_prepare", lambda: self._poll_evidence_prepare(completed_step))
        _t = _lap("poll_evprep_ms", _t)
        self._poll_guard("poll_evidence_publisher", lambda: self._poll_evidence_publisher(completed_step))
        _t = _lap("poll_evpub_ms", _t)
        self._poll_guard("poll_evidence_prereduce", lambda: self._poll_evidence_prereduce(completed_step))
        _t = _lap("poll_prereduce_ms", _t)
        _pair = _gpu_lap("statepub")
        if _pair is not None:
            self._poll_guard("gpu_record", _pair[0].record)
        self._poll_guard("poll_state_publisher", lambda: self._poll_state_publisher(completed_step))
        _t = _lap("poll_statepub_ms", _t)
        if _pair is not None:
            self._poll_guard("gpu_record", _pair[1].record)
        _pair = _gpu_lap("activate")
        if _pair is not None:
            self._poll_guard("gpu_record", _pair[0].record)
        activated: tuple = ()
        if mutate:
            activated = self._poll_guard("activate_ready_state", lambda: self._activate_ready_state(completed_step)) or ()
        _t = _lap("poll_activate_ms", _t)
        if mutate and self._prereduce_ef_enabled and (int(completed_step) % 16 == 0):
            # Bound the residual store (Review review 2, blocker 3): residuals
            # are keyed by (key, base_version); orphans past the re-anchor
            # ring can never be read again. Cheap dict sweep, every 16 steps.
            try:
                _cur = {}
                for _rt in self.bridge.coordinator.runtimes:
                    for _eid in range(int(_rt.n_experts)):
                        _cur[str(ExpertStateKey(_rt.layer_ordinal, _eid))] = int(
                            _rt.base_versions[_eid]
                        )
                _dropped = self._prereduce_ef.gc(_cur, keep_lag=max([_reanchor_lag_limit()] + [self.bridge.reanchor_lag_limit(k) for k in self.bridge._locations]))
                if _dropped:
                    self._metrics["prereduce_ef_gc_dropped"] = (
                        self._metrics.get("prereduce_ef_gc_dropped", 0.0) + float(_dropped)
                    )
            except Exception:  # noqa: BLE001 -- housekeeping must not kill a poll
                pass
        if _pair is not None:
            self._poll_guard("gpu_record", _pair[1].record)
        _pair = _gpu_lap("fold")
        if _pair is not None:
            self._poll_guard("gpu_record", _pair[0].record)
        if mutate:
            self._poll_guard("fold_ready_owner_evidence", lambda: self._fold_ready_owner_evidence(completed_step))
            self._poll_guard("retry_incomplete_resets", self._retry_incomplete_resets)
        _t = _lap("poll_fold_ms", _t)
        if _pair is not None:
            self._poll_guard("gpu_record", _pair[1].record)
        _pair = _gpu_lap("capture")
        if _pair is not None:
            self._poll_guard("gpu_record", _pair[0].record)
        if not self._checkpoint_draining:
            self._poll_guard("capture_due", lambda: self._capture_due(completed_step))
        _t = _lap("poll_capture_ms", _t)
        if _pair is not None:
            self._poll_guard("gpu_record", _pair[1].record)
        # Capture milestone (async poll lane): every capture read of this
        # poll is enqueued and its exit fences are stashed, so the trainer
        # may fence + run optimizer.step while the tail below continues.
        _hook = getattr(self, "_capture_phase_done_hook", None)
        if _hook is not None:
            self._poll_guard("capture_phase_done_hook", _hook)
        self._poll_guard("poll_local_evidence_floor", lambda: self._poll_local_evidence_floor(completed_step))
        self._poll_guard("poll_evidence_prepare", lambda: self._poll_evidence_prepare(completed_step))
        self._poll_guard("poll_evidence_publisher", lambda: self._poll_evidence_publisher(completed_step))
        self._poll_guard("poll_state_publisher", lambda: self._poll_state_publisher(completed_step))
        _t = _lap("poll_tail_ms", _t)
        _m["poll_calls"] = _m.get("poll_calls", 0.0) + 1.0
        # ASYNC_EXPERT_LANE_V2 §2.6: pipeline liveness watchdog. The
        # 2026-08-17 collapse ran for ~900 steps with a saturated pending
        # set and zero capture/install progress while every dashboard read
        # normal. If keys are in flight and NOTHING has moved for the
        # window, say so loudly, count it, and clear the wait trackers so
        # a stuck grace/hold state cannot be the reason.
        _watchdog_steps = int(
            os.environ.get(
                "MESH_FEDERATED_RELORA_PIPELINE_WATCHDOG_STEPS", "64"
            )
            or 0
        )
        if _watchdog_steps > 0 and self._pending_keys:
            _progress = int(getattr(self, "_pipeline_progress_step", -1))
            if _progress < 0:
                self._pipeline_progress_step = int(completed_step)
            elif int(completed_step) - _progress >= _watchdog_steps:
                self._pipeline_progress_step = int(completed_step)
                _m["capture_pipeline_stalled"] = (
                    _m.get("capture_pipeline_stalled", 0.0) + 1.0
                )
                # Do NOT clear _quorum_grace here (review finding #4):
                # resetting `waited` would DELAY a cohort one step from
                # quorum by a full grace window. The deadline term already
                # unsticks folds regardless of grace state; this alarm's
                # job is visibility, not surgery.
                getattr(self, "_lag1_seen", {}).clear()
                self._poll_guard("watchdog_print", lambda: _safe_print(
                    "[pipeline-watchdog] no install/fold progress for "
                    f"{int(completed_step) - _progress} steps with "
                    f"{len(self._pending_keys)} pending key(s) at step "
                    f"{completed_step}",
                    flush=True,
                ))
        if _cuda and _events:
            self._poll_gpu_events = _events
        metrics = dict(self._metrics)
        try:   # r33 round 16: a metrics provider never aborts a poll result
            metrics.update(
                {
                    f"evidence_publish_{key}": value
                    for key, value in self.evidence_publisher.metrics().items()
                }
            )
        except Exception:  # noqa: BLE001
            pass
        for _prefix, _provider in (("state_publish_", self.state_publisher.metrics),
                                   ("state_receive_", self.state_receiver.metrics)):
            try:   # r33 round 17: a metrics provider never aborts a poll result
                metrics.update({f"{_prefix}{key}": value for key, value in _provider().items()})
            except Exception:  # noqa: BLE001
                pass
        metrics["pending_experts"] = float(len(self._pending_keys))
        # State-prepare failures were counted but their reasons were only ever
        # kept in an in-memory ring, so a plane failing 95% of its prepares
        # looked exactly like a plane doing nothing. Print each distinct reason
        # once per poll that it recurs.
        _errors = getattr(self.state_receiver, "recent_errors", None)
        if _errors is not None:
          def _report_recent_errors():   # r33 round 14: diagnostics, guarded
              # Deduplicated by (key, reason), not by reason alone (quarantine
              # RCA F-A2): one fleet-wide reason used to hide WHICH keys hit
              # it. Bounded: past 256 distinct pairs only new reasons print.
              seen: set = set()
              for _key, reason in _errors():
                  pair = (str(_key), str(reason))
                  if pair in seen:
                      continue
                  seen.add(pair)
                  if pair in self._reported_state_errors:
                      continue
                  if (
                      len(self._reported_state_errors) >= 256
                      and reason in self._reported_state_errors
                  ):
                      continue
                  self._reported_state_errors.add(pair)
                  self._reported_state_errors.add(reason)
                  _safe_print(
                      f"[state-prepare-failure] {_key}: {reason}",
                      flush=True,
                  )
          self._poll_guard("report_recent_errors", _report_recent_errors)
        # Fold-QUALITY stats accumulate on the bridge (commit_evidence_cohort);
        # without this merge they are collected and never seen -- which is how
        # a starved fold pipeline ran invisibly for hours in the first place.
        for name, value in getattr(self.bridge, "_prepare_stats", {}).items():
            metrics[name] = float(value)
        _fp = getattr(self, "_fold_pipeline_obj", None)
        if _fp is not None:
            for name, value in _fp.metrics().items():
                metrics[name] = float(value)
        metrics["fold_tail_pending"] = float(len(self._pending_owner_folds))
        for name in ("robust_merge_clipped", "robust_merge_considered", "robust_merge_bypass_undersized", "robust_merge_bypass_zero_median"):
            metrics[name] = float(getattr(self.bridge.coordinator, name, 0))
        metrics["robust_merge_clip_rate"] = metrics["robust_merge_clipped"] / max(1, metrics["robust_merge_considered"])
        _drain_lane = getattr(self, "restart_drain_lane", None)
        if _drain_lane is not None:
            metrics.update(_drain_lane.metrics())
        for name, value in getattr(self.bridge, "_fold_quality", {}).items():
            metrics[name] = float(value)
        # Token-keyed cadence telemetry (empty unless a token control is on).
        _fold_tokens = getattr(self.bridge.coordinator, "fold_token_metrics", None)
        from mesh.runtime.fold_cadence import policy_state, policy_version
        _policy = policy_state(self.bridge.coordinator)
        if _policy is not None:
            metrics["fold_policy_version"] = float(policy_version(self.bridge.coordinator))
            metrics["fold_policy_mismatch"] = float(_policy.mismatches)
        if _fold_tokens is not None:
            for name, value in _fold_tokens().items():
                metrics[name] = float(value)
        # These include completed/retried/failed restart counters. Log lines
        # are sampled and cannot serve as a count of executed boundaries.
        for name, value in tuple(getattr(self.bridge, "_wire_stats", {}).items()):
            metrics[name] = float(value)
        self._poll_guard(
            "wire_ref_telemetry",
            lambda: self._print_wire_reference_telemetry(int(completed_step)),
        )
        self._poll_guard(
            "capture_hold_xray",
            lambda: self._print_capture_hold_xray(int(completed_step)),
        )
        metrics["capture_hold_over_cadence"] = float(
            self._metrics.get("capture_hold_over_cadence", 0.0)
        )
        applied = tuple(getattr(self.bridge, "_restart_applied_versions", {}).values())
        metrics["relora_restart_applied_keys"] = float(sum(int(v) > 0 for v in applied))
        metrics["relora_restart_applied_version_max"] = float(max(applied, default=0))
        metrics["relora_restart_pending_retries"] = float(len(getattr(self.bridge, "_restart_epoch_pins", {})))
        metrics["evidence_prepare_pending"] = float(
            self.evidence_prepare.pending_count
        )
        if self.prereduce_transport is not None:
            metrics.update(
                {
                    f"prereduce_worker_{key}": value
                    for key, value in self.prereduce_transport.metrics().items()
                }
            )
            metrics["prereduce_ready_pending"] = float(
                len(self._prereduce_ready)
            )
        metrics["checkpoint_draining"] = float(self._checkpoint_draining)
        metrics["checkpoint_ready"] = float(self.checkpoint_ready)
        if self._service_bucket is not None:
            service_state = self._service_bucket.state_dict()
            metrics.update(
                {
                    "service_rate_bytes_per_second": (
                        self.config.service_bytes_per_second
                    ),
                    "service_balance_bytes": float(service_state["balance"]),
                    "service_admitted_bytes": float(
                        service_state["admitted_bytes"]
                    ),
                    "service_deferred_offers": float(
                        service_state["deferred_offers"]
                    ),
                }
            )
        return FederatedReLoRAControllerPoll(
            activated=activated,
            metrics=metrics,
        )

    def _retry_incomplete_resets(self) -> None:
        """Retry stuck wrong-base/RESET_HEAD resets at a mutation boundary.

        A swallowed mid-reset exception leaves the expert
        capture-quarantined with nothing scheduled to finish the job
        (Review ae65 r9 #3). The reset is idempotent; a completed retry
        clears the quarantine, a failed one keeps it. Runs from BOTH
        mutating paths -- poll_mutations AND full poll(mutate=True)
        (inline/eval/checkpoint/final drains, Review r10 #4).
        """
        _m = self._metrics
        for _ri, _rt in enumerate(self.bridge.coordinator.runtimes):
            _stuck = getattr(_rt, "reset_incomplete", None)
            if not _stuck:
                continue
            from mesh.model.federated_relora import _FoldItem as _RFI

            for _eid in sorted(_stuck):
                _key = ExpertStateKey(int(_rt.layer_ordinal), int(_eid))
                if _key in (
                    getattr(self.bridge, "_restart_epoch_pins", None) or {}
                ):
                    # A coordinated restart mid-retry owns this quarantine
                    # (round-4 H2): the wrong-base reset is a DIFFERENT
                    # protocol (zero head, anchor_reset marker) and would
                    # clear it without finishing the restart cleanup. Retry
                    # the RESTART instead; only it may release the key.
                    if self.bridge.retry_pinned_restart(_key):
                        _m["restart_retry_completed"] = (
                            _m.get("restart_retry_completed", 0.0) + 1.0
                        )
                    else:
                        _m["reset_incomplete_restart_pending"] = (
                            _m.get("reset_incomplete_restart_pending", 0.0)
                            + 1.0
                        )
                    continue
                try:
                    self.bridge.coordinator._reset_wrong_base_adapters(
                        _RFI(int(_ri), int(_eid))
                    )
                    _m["reset_incomplete_retried"] = (
                        _m.get("reset_incomplete_retried", 0.0) + 1.0
                    )
                except Exception:  # noqa: BLE001 - stays quarantined
                    _m["reset_incomplete_retry_failed"] = (
                        _m.get("reset_incomplete_retry_failed", 0.0) + 1.0
                    )

    def poll_mutations(
        self, *, completed_step: int, training_step: int | None = None
    ) -> FederatedReLoRAControllerPoll:
        """Run ONLY the model-mutating poll phases at a model-safe boundary.

        The counterpart of `poll(mutate=False)`: receiver-state activation
        (installs + coordinated restarts) and owner folds, followed by a
        publisher flush so a boundary fold's artifacts ship immediately
        instead of waiting for the next overlapped poll. Must run on the
        training thread with no concurrent forward/backward/optimizer --
        installs change expert bases and restarts reset heads, so running
        them anywhere else tears the model (ae65 postmortem, Review blocking
        finding #3).
        """
        # Belt for the deferred capture fence (primary call is the
        # trainer's join site): mutations WRITE adapters and must never
        # overtake in-flight capture reads.
        import os as _bt_os
        import time as _bt_time

        try:
            _bt0 = _bt_time.perf_counter()
        except Exception:  # noqa: BLE001
            _bt0 = 0.0
        self.fence_deferred_capture()
        if torch.cuda.is_available() and (
            _bt_os.environ.get("MESH_RELORA_MUTATE_FENCE_SYNC", "0") == "1"
        ):
            # Diagnostic only (default OFF): a host-side device sync makes
            # capture-backlog wall time visible in mutate_fence_wait_ms,
            # but it also serializes every boundary and blames unrelated
            # in-flight GPU work on the fence. Correctness never needs it:
            # the enqueued cross-stream wait already orders adapter writes
            # after in-flight capture reads.
            torch.cuda.synchronize()
        _bt_fence_ms = 0.0
        try:   # r33 round 18
            _bt_fence_ms = (_bt_time.perf_counter() - _bt0) * 1000.0
            self._metrics["mutate_fence_wait_ms"] = (
                self._metrics.get("mutate_fence_wait_ms", 0.0) + _bt_fence_ms
            )
        except Exception:  # noqa: BLE001
            pass
        if _bt_fence_ms > 1000.0:
            self._poll_guard("slow_fence_print", lambda: _safe_print(
                f"mutate_fence_wait_ms={_bt_fence_ms:.0f}",
                flush=True,
            ))
        import time as _time

        _m = self._metrics
        self._training_step_hint = int(
            completed_step if training_step is None else training_step
        )
        self._poll_mutating = True
        step = int(completed_step)
        if step < self._poll_step_highwater:
            _m["poll_step_clamped"] = _m.get("poll_step_clamped", 0.0) + 1.0
            step = self._poll_step_highwater
        else:
            self._poll_step_highwater = step
        completed_step = step

        def _lap_impl(name: str, since: float) -> float:
            now = _time.perf_counter()
            _m[name] = _m.get(name, 0.0) + (now - since) * 1000.0
            return now

        def _lap(name: str, since: float) -> float:
            try:   # r33 round 15: diagnostics never abort a poll
                return _lap_impl(name, since)
            except Exception:  # noqa: BLE001
                return since

        try:
            _t = _time.perf_counter()
        except Exception:  # noqa: BLE001
            _t = 0.0
        # Pin (factors, counts) at THIS boundary before anything below can
        # capture: the governor's pump calls _capture_due synchronously, and
        # a pump capture against the previous boundary's pin rebinds
        # current factors to stale counts (Review ae65 r3 #1). Head resets
        # inside the pump re-sync their own experts' pins (reset_rows /
        # _reset_wrong_base_adapters).
        for _rt_pin in self.bridge.coordinator.runtimes:
            _rt_pin.snapshot_capture_counts()
        # Repair-keyframe minting advances the owner's authoritative
        # version and self-stages (mutation of protocol state): at the
        # boundary, same as the governor below, never in the overlapped
        # poll (Review 51f2 review #6). Same position as in _poll_body.
        self._poll_guard("sweep_key_recovery", lambda: self._sweep_key_recovery(completed_step))
        self._poll_guard("retry_pinned_restarts", self._retry_pinned_restarts)
        self._poll_guard("arm_genesis_census", self._arm_genesis_census)
        if self._resume_keyframe_keys or getattr(
            self, "_repair_request_queue", None
        ):
            self._poll_guard("pump_resume_keyframes", lambda: self._pump_resume_keyframes(completed_step))
        # Review round-3 P1 / round-4 P1: the fence audit's TTL expiry is a
        # mutating action deferred out of poll(mutate=False); in the
        # overlapped cycle THIS is the mutating boundary, so it runs here
        # UNCONDITIONALLY (a fenced key can exist with both repair queues
        # empty while its triggering patch is still outstanding).
        self._poll_guard("audit_repair_liveness", lambda: self._audit_repair_liveness(completed_step))
        # The age governor's pause+pump is mutation work (it folds and
        # activates); it runs HERE, at the boundary, never in the
        # overlapped poll (Review round-2 blocker).
        self._poll_guard("govern_base_age", lambda: self._govern_base_age(completed_step))
        _t = _lap("poll_govern_ms", _t)
        activated = self._poll_guard("activate_ready_state", lambda: self._activate_ready_state(completed_step)) or ()
        _t = _lap("poll_activate_ms", _t)
        if self._prereduce_ef_enabled and (int(completed_step) % 16 == 0):
            try:
                _cur = {}
                for _rt in self.bridge.coordinator.runtimes:
                    for _eid in range(int(_rt.n_experts)):
                        _cur[str(ExpertStateKey(_rt.layer_ordinal, _eid))] = int(
                            _rt.base_versions[_eid]
                        )
                _dropped = self._prereduce_ef.gc(
                    _cur, keep_lag=max([_reanchor_lag_limit()] + [self.bridge.reanchor_lag_limit(k) for k in self.bridge._locations])
                )
                if _dropped:
                    self._metrics["prereduce_ef_gc_dropped"] = (
                        self._metrics.get("prereduce_ef_gc_dropped", 0.0)
                        + float(_dropped)
                    )
            except Exception:  # noqa: BLE001 -- housekeeping must not kill a poll
                pass
        self._poll_guard("fold_ready_owner_evidence", lambda: self._fold_ready_owner_evidence(completed_step))
        _t = _lap("poll_fold_ms", _t)
        self._poll_guard("retry_incomplete_resets", self._retry_incomplete_resets)
        self._poll_guard("poll_evidence_publisher", lambda: self._poll_evidence_publisher(completed_step))
        self._poll_guard("poll_state_publisher", lambda: self._poll_state_publisher(completed_step))
        # Re-pin AFTER the mutating phases too: activation's acks rewrote
        # window counts (window = live - consumed), and the next overlapped
        # capture runs before the next boundary -- it must see post-ack
        # counts, not the entry pin (Review r4 residual).
        for _rt_pin in self.bridge.coordinator.runtimes:
            _rt_pin.snapshot_capture_counts()
        _t = _lap("poll_mutation_flush_ms", _t)
        _m["poll_mutation_calls"] = _m.get("poll_mutation_calls", 0.0) + 1.0
        return FederatedReLoRAControllerPoll(
            activated=activated,
            metrics=dict(self._metrics),
        )

    def request_checkpoint_drain(self) -> None:
        """Stop new captures while already-admitted work drains in background."""

        if not self._checkpoint_draining:
            import time as _time

            self._checkpoint_draining = True
            self._drain_started_at = _time.monotonic()
            self._metrics["checkpoint_drain_requests"] = (
                self._metrics.get("checkpoint_drain_requests", 0.0) + 1.0
            )

    def _terminal_control_step(self, source_step: int) -> int:
        """A stopped export advances budget time, never its artifact source step.

        One control tick per elapsed second is bounded independently of poll
        frequency. The existing wall-clock service bucket remains in force.
        Origin/highwater survive retries so neither byte budget can regress.
        """
        import time as _time
        now = float(getattr(self, "_terminal_control_clock", _time.monotonic)())
        floor = max(int(source_step), int(getattr(self, "_poll_step_highwater", 0)),
                    int(getattr(getattr(self, "_state_step_bucket", None), "last_step", 0)))
        if not hasattr(self, "_terminal_control_origin"):
            self._terminal_control_origin = (now, floor)
        started, initial = self._terminal_control_origin
        value = max(floor, int(initial) + int(max(0.0, now - started)))
        self._poll_step_highwater = value
        return value

    def flush_final_owner_masters(self, completed_step: int, *, timeout_s: float = 180.0) -> None:
        """Publish every stopped owner's latest full-rank work, then require ACKs.

        Caller must have joined the poll lane and latched checkpoint draining.
        Unfolded peer evidence is excluded, never falsely acknowledged. This
        path must not be used for a checkpoint after which training continues.
        """
        import time as _time
        if not self._checkpoint_draining or not self._activation_frozen:
            raise RuntimeError("final owner flush requires the model-safe activation latch")
        if getattr(self, "_promotion_frozen_keys", ()):
            raise RuntimeError("final owner flush during pending promotion")
        deadline = _time.monotonic() + float(timeout_s)
        # Deferred fold tails must issue before the terminal masters export
        # (the fold-in-progress fence would refuse the terminal artifact).
        self.drain_fold_pipeline(int(completed_step), timeout_s=min(30.0, float(timeout_s)))
        self._terminal_control_step(int(completed_step))
        artifacts = getattr(self, "_final_master_publications", None)
        if artifacts is None:
            artifacts = self._final_master_publications = {}
            self._final_master_acked = set()
        # A terminal epoch can observe a committed adoption/demotion. Only
        # changed ownership terms lose their prior delivery obligations.
        from mesh.runtime.active_assignment import writer_term_for_expert
        from mesh.model.federated_relora import _FoldItem
        superseded = []
        for identity, artifact in artifacts.items():
            key = artifact.manifest.key
            ri, eid, _ = self.bridge._runtime_for(key)
            current_term = writer_term_for_expert(
                eid, self.bridge.world_size, layer_index=key.layer_index
            )
            if current_term < int(artifact.manifest.writer_term):
                raise RuntimeError("terminal publication writer term regressed")
            if (self.bridge.coordinator._owner(_FoldItem(ri, eid)) != self.composer_id
                    or current_term != int(artifact.manifest.writer_term)):
                superseded.append(identity)
        if superseded:
            self.state_publisher.discard_fenced(superseded)
            for identity in superseded:
                artifacts.pop(identity, None)
                self._final_master_acked.discard(identity)
                self._pending_state_publish.pop(identity, None)
        for key in self.bridge._locations:
            runtime_index, expert_id, _ = self.bridge._runtime_for(key)
            from mesh.model.federated_relora import _FoldItem
            if self.bridge.coordinator._owner(_FoldItem(runtime_index, expert_id)) != self.composer_id:
                continue
            artifact = self.bridge.terminal_owner_master_artifact(key, completed_step=int(completed_step))
            identity = artifact.manifest.idempotency_key
            artifacts[identity] = artifact
            # Verification purpose (r37 integration review): the terminal publication
            # is gated on the bank matching the artifact it just published.
            current = self.bridge.read_authoritative_state(runtime_index=runtime_index, expert_id=expert_id, force_checksum=True)
            if current.base_version != artifact.manifest.new_version or current.checksum != artifact.manifest.new_checksum:
                if current.base_version >= artifact.manifest.new_version:
                    raise RuntimeError("terminal owner publication was superseded while stopped")
                prepared = self.bridge.prepare_artifact(artifact)
                while not self.bridge.is_ready(prepared):
                    if _time.monotonic() >= deadline:
                        raise TimeoutError("terminal owner master prepare timed out")
                    _time.sleep(0.001)
                self.bridge.apply_prepared(prepared)
            if identity in self._final_master_acked or identity in self._pending_state_publish:
                continue
            while not self.state_publisher.enqueue(artifact, priority=1.0,
                    deadline_step=self._terminal_control_step(int(completed_step))+self.config.publish_deadline_steps):
                self._poll_state_publisher(int(completed_step))
                if _time.monotonic() >= deadline:
                    raise TimeoutError("terminal owner publication queue full")
                _time.sleep(0.01)
            self._pending_state_publish[identity] = artifact
        while set(artifacts) - self._final_master_acked:
            self._poll_state_publisher(int(completed_step))
            if _time.monotonic() >= deadline:
                raise TimeoutError("terminal owner publications not acknowledged")
            _time.sleep(0.01)
        self._metrics["final_owner_master_keys"] = float(len(artifacts))

    def freeze_for_fleet_snapshot(self, completed_step: int, *, timeout_s: float = 180.0) -> None:
        """Model-safe owner HOLD: no future fold/publication crosses the cut.

        The caller has joined its poll lane and stopped optimizer steps. Drain
        admitted work through ordinary bookkeeping, latch activation, then
        flush already-generated owner publications before acknowledging HOLD.
        Incoming evidence may queue, but cannot change masters while held.
        """
        import time as _snapshot_time
        deadline = _snapshot_time.monotonic() + float(timeout_s)
        self.drain_fold_pipeline(int(completed_step), timeout_s=min(30.0, float(timeout_s)))
        self.request_checkpoint_drain()
        while not self.checkpoint_ready:
            if _snapshot_time.monotonic() >= deadline:
                raise TimeoutError("expert snapshot activation drain timed out")
            self.poll(completed_step=int(completed_step))
            _snapshot_time.sleep(0.01)
        self.bridge.coordinator._fence_owner_masters()
        while True:
            # Do NOT call poll_mutations after the activation latch: that
            # also performs owner folds. Only finish existing publications.
            self._poll_state_publisher(int(completed_step))
            metrics = self.state_publisher.metrics()
            if not self._pending_state_publish and not metrics.get("queue_items", 0) and not metrics.get("inflight", 0):
                return
            if _snapshot_time.monotonic() >= deadline:
                raise TimeoutError("expert snapshot publication drain timed out")
            _snapshot_time.sleep(0.01)

    def cancel_fleet_snapshot(self) -> None:
        """Release an aborted HOLD without dropping queued evidence/work."""
        self._checkpoint_draining = False
        self._activation_frozen = False
        self._checkpoint_latched = False
        self._drain_started_at = None

    def _note_prepare_failure(
        self, key: ExpertStateKey, completed_step: int
    ) -> None:
        """Track consecutive terminal prepare failures; release at the limit.

        The normal failure path already discards the snapshot and the pending
        slot, but a key whose prepare fails DETERMINISTICALLY re-enters
        capture and fails again on every cycle -- holding a pending slot for
        a full cadence each time and never producing evidence. After
        MESH_FEDERATED_RELORA_PREPARE_ZOMBIE_LIMIT (default 3) consecutive
        terminal failures the key is force-released from every bookkeeping
        structure and re-armed due, so this class can never wedge capture
        regardless of how the key got there (c32allon 2026-08-08).
        """
        import os as _os

        limit = int(
            _os.environ.get(
                "MESH_FEDERATED_RELORA_PREPARE_ZOMBIE_LIMIT", "3"
            )
        )
        if limit <= 0:
            self._prepare_failure_streaks.pop(key, None)
            return
        streak = int(self._prepare_failure_streaks.get(key, 0)) + 1
        if streak < limit:
            self._prepare_failure_streaks[key] = streak
            return
        self._prepare_failure_streaks.pop(key, None)
        self._release_zombie_key(key, completed_step)

    def _release_zombie_key(
        self, key: ExpertStateKey, completed_step: int
    ) -> None:
        """Force-release one key from every capture bookkeeping structure.

        Pending slot, refresh stamp, failure streak, any orphaned `_captured`
        entry and any prepared-upload entry are dropped and the key is
        re-armed due at `completed_step`. Counted as
        `prepare_zombie_releases`; authoritative state is never touched --
        the cost is one fresh capture at the current version.
        """
        self._pending_keys.discard(key)
        self._pending_since.pop(key, None)
        self._prepare_failure_streaks.pop(key, None)
        # Any orphaned _captured entry still holding this key goes with it.
        # An entry with an in-flight (or completed-but-unharvested) prepare
        # job is left alone so the harvest paths stay paired with it; the
        # stale-harvest guard covers anything released underneath a job.
        # Batch siblings share the dead entry, so they are released and
        # re-armed too -- without the zombie counter, they are collateral
        # and immediately re-capturable.
        inflight = set(self.evidence_prepare.pending_keys())
        for entry_key, snapshot in tuple(self._captured.items()):
            if entry_key in inflight:
                continue
            members = (
                snapshot if isinstance(snapshot, tuple) else (snapshot,)
            )
            if not any(snap.key == key for snap in members):
                continue
            self._captured.pop(entry_key, None)
            for snap in members:
                self.bridge.discard_local_snapshot(snap)
                if snap.key == key:
                    continue
                self._pending_keys.discard(snap.key)
                self._pending_since.pop(snap.key, None)
                self._prepare_failure_streaks.pop(snap.key, None)
                try:
                    _sib_index, sib_expert, sib_runtime = (
                        self.bridge._runtime_for(snap.key)
                    )
                except Exception:  # noqa: BLE001
                    continue
                del _sib_index
                sib_runtime.next_fold_steps[sib_expert] = int(completed_step)
        for identity, prepared in tuple(self._prepared_uploads.items()):
            if prepared.snapshot.key == key:
                self.bridge.discard_local_snapshot(prepared.snapshot)
                self._prepared_uploads.pop(identity, None)
        try:
            runtime_index, expert_id, runtime = self.bridge._runtime_for(key)
        except Exception:  # noqa: BLE001
            pass
        else:
            del runtime_index
            # Due again immediately: the capture-time schedule assumed this
            # evidence entered the pipeline, and it never will.
            runtime.next_fold_steps[expert_id] = int(completed_step)
        count = self._metrics.get("prepare_zombie_releases", 0.0) + 1.0
        self._metrics["prepare_zombie_releases"] = count
        if count <= 1.0 or count % 25.0 == 0.0:
            _safe_print(
                f"prepare_zombie_release step={completed_step} "
                f"key={key.wire_key} total={count:.0f} -- capture "
                "bookkeeping for this key was unrecoverable (terminal "
                "prepare failures or orphaned entries); released and due "
                "for fresh re-capture at the current version.",
                flush=True,
            )

    def _release_capture_bookkeeping(self) -> int:
        """Drop every captured-but-unfolded bookkeeping entry, re-arm keys.

        Shared by the checkpoint-drain abandon path and the epoch-fence
        listener. These are local evidence offers awaiting a fold, not
        authoritative state: nothing has been committed against them, so
        dropping them costs one re-capture per key and nothing else.
        """
        for snapshot in tuple(self._captured.values()):
            for snap in (
                snapshot if isinstance(snapshot, tuple) else (snapshot,)
            ):
                self.bridge.discard_local_snapshot(snap)
        for prepared in tuple(self._prepared_uploads.values()):
            self.bridge.discard_local_snapshot(prepared.snapshot)
        self._captured.clear()
        self._prepared_uploads.clear()
        self._evidence_batch_members.clear()
        pending = tuple(self._pending_keys)
        for key in pending:
            try:
                runtime_index, expert_id, runtime = self.bridge._runtime_for(
                    key
                )
            except Exception:  # noqa: BLE001
                continue
            del runtime_index
            # Due again immediately: the capture schedule must not treat an
            # abandoned key as though it had just folded.
            runtime.next_fold_steps[expert_id] = 0
        self._pending_keys.clear()
        self._pending_since.clear()
        self._prepare_failure_streaks.clear()
        return len(pending)

    def _on_bridge_fence(self) -> None:
        """The bridge fenced off a cross-generation checkpoint at load.

        Its snapshot store is gone, so any controller-side entry referencing
        it would be a zombie: prepare jobs for those snapshots fail forever,
        the refresh valve exempts them as "live", and the pending cap
        throttles capture to nothing (the c32allon 2026-08-08 wedge shape:
        due unable to drain, owner_absent deferrals climbing, base ages
        rising +1/step).

        DEFENSE-IN-DEPTH, not the production load-bearing fix: on the
        production restore path this listener always fires over EMPTY
        bookkeeping -- load_state_dict() enforces quiescence before the
        bridge restores, and the launcher restores before attaching the
        controller to the mesh, so a saturated-bookkeeping fence cannot
        occur there. It matters for in-process re-fences and direct
        bridge.load_state_dict() callers, and must therefore be safe on
        empty or partial state. The wedge class itself is closed by the
        zombie valve (_note_prepare_failure/_release_zombie_key and the
        orphaned-entry sweep in _refresh_wedged_pending).
        """
        if not (
            self._captured
            or self._prepared_uploads
            or self._pending_keys
            or self._pending_state_publish
        ):
            # Nothing live -- the production restore path lands here. The
            # auxiliary maps still must not survive the fence: a stale
            # failure streak or refresh stamp would misattribute the new
            # generation's first cycles to dead-generation history.
            self._pending_since.clear()
            self._prepare_failure_streaks.clear()
            self._evidence_batch_members.clear()
            return
        captured = len(self._captured)
        prepared = len(self._prepared_uploads)
        # Dead-generation owner artifacts: peers reject their epoch anyway.
        publishes = len(self._pending_state_publish)
        self._pending_state_publish.clear()
        released = self._release_capture_bookkeeping()
        self._metrics["fence_abandoned_pending"] = (
            self._metrics.get("fence_abandoned_pending", 0.0)
            + float(released)
        )
        _safe_print(
            f"[epoch-fence] released {released} pending key(s), {captured} "
            f"captured entr(ies), {prepared} prepared upload(s) and "
            f"{publishes} queued state publish(es) orphaned by the bridge "
            "fence; all keys are due for immediate re-capture.",
            flush=True,
        )

    def _abandon_pending_for_checkpoint(self) -> int:
        """Release captured-but-unfolded evidence so a drain can finish.

        A pending key clears only when authoritative state for it activates,
        and that needs a full cross-composer cohort. A drain stops capture on
        EVERY node at once, so any key whose cohort is still short can never
        complete -- the drain then spins until its timeout and raises, which
        is how a healthy 500-step run died with 256 keys pending.

        These snapshots are local evidence awaiting a fold, not authoritative
        state: nothing has been committed against them. Dropping them and
        re-arming the key costs one re-capture after resume and makes
        quiescence reachable. The alternative is not "keep the work", it is
        "no checkpoint at all".
        """
        inbox = getattr(self.evidence_inbox, "_artifacts", None)
        inbound = 0
        if inbox:
            # Peer evidence for keys that can no longer fold. Every node
            # abandons at the same barrier, so nothing inbound has a cohort to
            # land in and this would sit here forever -- the same unsatisfiable
            # quiescence condition as the local half, which is exactly the
            # trap I fell into by fixing only the local side. Peers re-arm the
            # same keys, so this is regenerated after resume, not lost.
            with getattr(self.evidence_inbox, "_lock", _NullLock()):
                inbound = len(inbox)
                inbox.clear()
        # Owner artifacts still awaiting publisher completion. The publisher
        # retries forever by design, so the drain must not wait on a peer that
        # is itself mid-drain; the artifact is already staged locally and
        # durable in the checkpoint.
        publishes = len(self._pending_state_publish)
        self._pending_state_publish.clear()
        if not (
            self._pending_keys
            or self._captured
            or self._prepared_uploads
            or inbound
            or publishes
        ):
            return 0
        if inbound or publishes:
            self._metrics["checkpoint_abandoned_inbound"] = (
                self._metrics.get("checkpoint_abandoned_inbound", 0.0)
                + float(inbound)
            )
            self._metrics["checkpoint_abandoned_publishes"] = (
                self._metrics.get("checkpoint_abandoned_publishes", 0.0)
                + float(publishes)
            )
        released = self._release_capture_bookkeeping()
        self._metrics["checkpoint_abandoned_pending"] = (
            self._metrics.get("checkpoint_abandoned_pending", 0.0)
            + float(released)
        )
        _safe_print(
            f"[checkpoint-drain] abandoned {released} captured-but-unfolded "
            f"key(s), {inbound} inbound peer contribution(s) and {publishes} "
            "in-flight publish(es) so the drain can complete; all are due "
            "again after resume. No authoritative state was affected.",
            flush=True,
        )
        return released + inbound + publishes

    @property
    def is_quiescent(self) -> bool:
        evidence_publish = self.evidence_publisher.metrics()
        state_publish = self.state_publisher.metrics()
        state_receive = self.state_receiver.metrics()
        return (
            self.evidence_prepare.pending_count == 0
            and evidence_publish["queue_items"] == 0.0
            and evidence_publish["inflight"] == 0.0
            and state_publish["queue_items"] == 0.0
            and state_publish["inflight"] == 0.0
            and state_receive["queued"] == 0.0
            and state_receive["inflight"] == 0.0
            and state_receive["ready"] == 0.0
            and state_receive.get("applying", 0.0) == 0.0
            and state_receive.get("rollback_pending", 0.0) == 0.0          # r33 round 34: a retained rollback is pending work
            and not self._captured
            and not self._prepared_uploads
            and not self._pending_owner_folds
            and not self._open_fold_transactions()
            and not self._pending_keys
            and not self._pending_state_publish
            and not (getattr(self, "_publish_retries", None) or {})       # r33 round 12: retry and
            and not (getattr(self, "_orphaned_artifacts", None) or [])    # stash obligations are pending work
            and not (getattr(self, "_state_batch_buffer", None) or [])
            and not (getattr(self, "_registration_retry", None) or [])    # r33 round 14
            and not (getattr(self, "_accepted_publications", None) or set())
            and not (getattr(self, "_completion_retry", None) or [])      # r33 round 18: bookkeeping
            and not (getattr(self, "_cleanup_retry", None) or [])         # obligations are pending work
            and not (getattr(self, "_activation_retry", None) or [])
            and not (getattr(self, "_forget_retry", None) or [])
            and self.evidence_inbox.pending_count == 0
            and self.bridge.pending_snapshot_count == 0
            and self.bridge.pending_prepared_evidence_count == 0
            # WS-B F1 (finding #8): a running scan/build, a built-but-
            # unshipped cohort, or an admitted-but-undelivered node row is
            # live prereduce work; quiescence must not report clean over it.
            and (
                self.prereduce_transport is None
                or self.prereduce_transport.pending_count == 0
            )
            and not self._prereduce_ready
            and not self._prereduce_shipped
            # NOTE: _resume_keyframe_keys is deliberately NOT a conjunct:
            # keyframes are re-derived from live authoritative state on
            # every resume, so an unpumped backlog is not pending work a
            # checkpoint could lose. Once pumped, the publisher queue
            # conjuncts above cover them.
        )

    @property
    def checkpoint_ready(self) -> bool:
        """Whether this composer can be checkpointed now.

        This used to be `draining and is_quiescent`, and the trainer MIN-
        all-reduces it across every composer -- so all 24 had to be
        simultaneously quiescent. `is_quiescent` has ~15 conjuncts and three of
        them (the evidence inbox, the state receiver's queues, the publisher's
        inflight set) are fed by peers on other boxes. Composers reach the
        checkpoint step at slightly different times, so somebody is always
        still publishing into somebody else. The joint probability of all 24
        being empty at one instant is essentially zero, and it gets WORSE as
        the fleet grows -- the opposite of what a permissionless design needs.
        That is the 500-step stall, and it is why fixing individual conjuncts
        never worked: each patch emptied one queue while a live producer
        refilled another.

        Quiescence was never the requirement. The requirement is that nothing
        writes authoritative state into the runtimes while they serialize, and
        `_activate_ready_state` is the only writer. Freezing it -- done for the
        whole drain -- makes a checkpoint safe at ANY moment, which turns the
        deadline below from a failure into an ordinary outcome.

        Quiescence is still preferred: a quiet checkpoint leaves less work to
        redo after resume, so a healthy fleet that settles quickly still takes
        the fast path. It is simply no longer a precondition.
        """
        if not self._checkpoint_draining:
            return False
        # Readiness LATCHES. Freezing activation can only push the async queues
        # away from empty, so an unlatched check would report ready, freeze,
        # observe its own queues fill, and report not-ready again -- flapping
        # forever against the fleet-wide MIN reduce. Readiness is monotonic
        # within a drain; the latch says so.
        if self._checkpoint_latched:
            return True
        if self._pending_owner_folds or self._open_fold_transactions():
            # Background fold pipeline (WP1): a tail deferred at the last
            # boundary is issued + staged here so the checkpoint never sees
            # applied masters without their artifact (a resume would fold the
            # same evidence twice). Cheap: the tail is milliseconds of CPU.
            # Round 4: an ESCAPED transaction (exception after the masters
            # moved) is resolved here too (rollback / discard).
            self._commit_ready_owner_folds(int(self._poll_step_highwater), wait=True, timeout_s=5.0)
            if self._pending_owner_folds or self._open_fold_transactions():
                # Review integrated review #3 (P1, 2026-09-14): readiness may
                # NOT latch over a pending fold tail. Its masters already
                # moved and its artifact is not issued, and neither the
                # controller nor the bridge serializes that state, so a
                # checkpoint taken here loses the fold across a resume. Block
                # -- the drain loop keeps polling, a finished tail commits on
                # the next call (milliseconds of CPU), a poisoned worker
                # surfaces through take() as an abandoned fold and unblocks --
                # and say why every 5 s. The grace deadline below never
                # bypasses this: it is evaluated only once no tail is pending.
                self._note_checkpoint_blocked_on_fold_tail()
                return False
        ready_by_quiescence = self.is_quiescent
        if not ready_by_quiescence:
            import os as _os_r
            import time as _time_r

            started = self._drain_started_at
            if started is None:
                return False
            deadline = float(
                _os_r.environ.get(
                    "MESH_FEDERATED_RELORA_DRAIN_GRACE_SECONDS", "120"
                )
            )
            if (_time_r.monotonic() - started) < deadline:
                return False
            self._metrics["checkpoint_ready_via_deadline"] = (
                self._metrics.get("checkpoint_ready_via_deadline", 0.0) + 1.0
            )
        # Freeze only now, at the serialization window -- NOT for the whole
        # drain. Freezing earlier blocks activation, activation is what clears
        # pending keys, and clearing pending keys is what produces quiescence:
        # an early freeze makes the fast path unreachable and forces every
        # healthy checkpoint to wait out the full deadline.
        self._checkpoint_latched = True
        self._activation_frozen = True
        return True

    def state_dict(self) -> dict[str, object]:
        if not (self._activation_frozen or self.is_quiescent):
            # Deliberately NOT `is_quiescent`. What makes this serialization
            # safe is that activation -- the only writer of authoritative state
            # into the runtimes -- is frozen. Queued inbound evidence is
            # serialized below rather than required to be absent, and queued
            # inbound state is re-published by its owner after resume.
            raise RuntimeError(
                "asynchronous federated ReLoRA checkpoint requires a frozen "
                "activation path; call request_checkpoint_drain() first"
            )
        return {
            "schema_version": 1,
            "config": asdict(self.config),
            "composer_id": self.composer_id,
            "world_size": self.world_size,
            "evidence_quorum": self.evidence_quorum,
            "bridge": self.bridge.state_dict(),
            "evidence_inbox": self.evidence_inbox.state_dict(),
            "evidence_bucket": self._evidence_step_bucket.state_dict(),
            "state_bucket": self._state_step_bucket.state_dict(),
            "service_bucket": (
                self._service_bucket.state_dict()
                if self._service_bucket is not None
                else None
            ),
            "metrics": dict(self._metrics),
            **({"recorded_fold_closes": [
                (key.layer_index, key.expert_id, identity)
                for key, identity in self._recorded_fold_closes.items()
            ]} if hasattr(self, "_recorded_fold_closes") else {}),
            "prereduce_ef": self._prereduce_ef.state_dict(),
            # Restart-boundary drop timers (Review b019 round-2 #3): a timer
            # that was maturing at save time must still escalate after a
            # resume, or a stuck sender's heal waits for a second boundary.
            "key_recovery": self._export_key_recovery(),
            "boundary_drop_timers": self._export_boundary_drop_timers(),
            "repair_completed_steps": [
                (key.layer_index, key.expert_id, int(step))
                for key, step in (
                    getattr(self, "_repair_completed_step", None) or {}
                ).items()
            ],
        }

    def load_state_dict(self, state: Mapping[str, object]) -> None:
        if int(state.get("schema_version", 0)) != 1:
            raise RuntimeError(
                "unsupported asynchronous federated ReLoRA checkpoint schema"
            )
        saved_config = dict(state["config"])
        current_config = asdict(self.config)
        # Publisher parallelism only controls host-side delivery concurrency.
        # It has no model, optimizer, byte-budget, or ordering state and must
        # remain tunable when recovering an older checkpoint.
        saved_config.pop("max_publish_workers", None)
        current_config.pop("max_publish_workers", None)
        if (
            saved_config != current_config
            or int(state["composer_id"]) != self.composer_id
            or int(state["world_size"]) != self.world_size
            or int(state["evidence_quorum"]) != self.evidence_quorum
        ):
            raise RuntimeError(
                "asynchronous federated ReLoRA checkpoint configuration mismatch"
            )
        if not self.is_quiescent:
            raise RuntimeError(
                "cannot load asynchronous federated ReLoRA over pending work"
            )
        self.bridge.load_state_dict(state["bridge"])
        self._import_key_recovery(state.get("key_recovery", ()))
        self.evidence_inbox.load_state_dict(state["evidence_inbox"])
        self._evidence_step_bucket.load_state_dict(state["evidence_bucket"])
        self._state_step_bucket.load_state_dict(state["state_bucket"])
        # Node-row EF must survive resume: zero-on-resume is the 2026-08-07
        # uncompensated-quantisation regression for one fold window.
        self._prereduce_ef.load_state_dict(state.get("prereduce_ef") or {})
        service_state = state.get("service_bucket")
        if (service_state is None) != (self._service_bucket is None):
            raise RuntimeError(
                "asynchronous federated ReLoRA service budget mismatch"
            )
        if self._service_bucket is not None:
            self._service_bucket.load_state_dict(service_state)
        # The poll clamp's high-water mark is in-memory only, but the step
        # buckets' `last_step` is persisted -- and the checkpoint drain polls
        # AHEAD of the completed step, so a checkpoint written during the
        # drain stores bucket clocks a few steps past the step training
        # resumes from. A fresh process starts its high-water at zero, polls
        # at the resume step, and the bucket tripwire ("byte-bucket step
        # cannot move backwards") kills every rank -- this is exactly how
        # every resume from the first step-500 fleet checkpoint died. Seed
        # the clamp from the restored bucket clocks so the first post-resume
        # poll clamps up, exactly as the live process did after its drain.
        self._poll_step_highwater = max(
            self._poll_step_highwater,
            int(self._evidence_step_bucket.last_step),
            int(self._state_step_bucket.last_step),
        )
        self._metrics = {
            str(key): float(value)
            for key, value in dict(state.get("metrics", {})).items()
        }
        if "recorded_fold_closes" in state or hasattr(self, "_recorded_fold_closes"):
            self._recorded_fold_closes = {
                ExpertStateKey(int(layer), int(expert)): str(identity)
                for layer, expert, identity in state.get("recorded_fold_closes", ())
            }
        self.__dict__.pop("_queued_token_fold_publications", None)
        self._import_boundary_drop_timers(
            state.get("boundary_drop_timers") or ()
        )
        self._checkpoint_draining = False
        self._activation_frozen = False
        self._checkpoint_latched = False
        # Repair transients describe PRE-LOAD state and versions: discard
        # every one of them unconditionally before the blanket/torn/
        # watermark repair work below is rebuilt (Review 51f2 r3 #6) --
        # including with MESH_FEDERATED_RELORA_RESUME_KEYFRAMES=0.
        self._resume_keyframe_keys = []
        self._resume_keyframe_blocked = set()
        self._resume_keyframe_inflight = {}
        self._resume_keyframe_carry = {}
        self._resume_keyframe_retries = {}
        self._resume_keyframe_retry_after = {}
        self._resume_keyframe_fence_since = {}
        self._resume_keyframe_latest = {}
        # A resume runs the blanket owned-key census below; the genesis
        # census must never queue the same keys a second time.
        self._genesis_census_armed = True
        _requests = getattr(self, "_repair_request_queue", None)
        if _requests is not None:
            with _repair_lock_for(self):
                _requests.clear()
                getattr(self, "_repair_requested_keys", set()).clear()
        # Delivery stamps describe pre-load repairs; the checkpoint carries
        # the ones that matter for latch aging (round-4 M9).
        self._repair_completed_step = {
            ExpertStateKey(int(li), int(ei)): int(step)
            for li, ei, step in state.get("repair_completed_steps") or ()
        }
        # Owner keyframe re-anchor (finding #2): a deadline-latched,
        # nonquiescent checkpoint can save this owner at state v+1 while a
        # consumer saved/resumed at v, and the in-flight v -> v+1 patch does
        # not survive the restart (queued publishes are not serialized;
        # epoch fencing additionally drops old-epoch queued state). The next
        # owner patch would base on v+1 and pin every such consumer in
        # repair_required -- a repair the backbone lane has no request path
        # for. Publishing a keyframe for every owned key after resume
        # re-roots any broken chain: keyframes version-jump on consumers
        # that need them and are dropped as stale_keyframes by consumers
        # that do not. Paced by the normal state byte budget; disable with
        # MESH_FEDERATED_RELORA_RESUME_KEYFRAMES=0.
        if (
            os.environ.get("MESH_FEDERATED_RELORA_RESUME_KEYFRAMES", "1")
            == "1"
        ):
            self._resume_keyframe_keys = [
                key
                for key in self.bridge._locations
                if _physical_owner_of(key.expert_id, self.world_size, layer_index=key.layer_index) == self.composer_id
            ]
            # Fence owner folds per key until its repair keyframe is
            # poll-confirmed out of the publisher (finding: publisher
            # workers reorder; a fold patch overtaking the keyframe wedges
            # behind-consumers one version back).
            self._resume_keyframe_blocked = set(self._resume_keyframe_keys)
            self._resume_keyframe_inflight = {}
            # A frame minted before this load describes pre-load state and
            # a pre-load version; never publish it after the load.
            self._resume_keyframe_carry = {}
            if self._resume_keyframe_keys:
                _safe_print(
                    "[resume-keyframes] scheduling "
                    f"{len(self._resume_keyframe_keys)} owned-key repair "
                    "keyframe(s) for post-resume publication "
                    "(owner folds fenced per key until delivery)",
                    flush=True,
                )
        # MANDATORY repair debt (Review 51f2 review #8): owned rows whose
        # master rebuild did not reproduce the saved live-bank bytes are
        # re-rooted at base+1 whether or not the blanket resume pump is
        # enabled -- consumers hold the pre-save bytes under this version,
        # and the next fold patch would strand every one of them.
        _torn = [
            key
            for key in self.bridge._locations
            if (self.bridge._locations[key][0], key.expert_id)
            in set(
                getattr(
                    self.bridge.coordinator,
                    "owner_row_rebuild_mismatch_keys",
                    (),
                )
            )
            and _physical_owner_of(key.expert_id, self.world_size, layer_index=key.layer_index)
            == self.composer_id
            and key not in self._resume_keyframe_keys
        ]
        if _torn:
            self._resume_keyframe_keys.extend(_torn)
            self._resume_keyframe_blocked.update(_torn)
            self._metrics["resume_keyframes_forced_torn_rows"] = float(
                len(_torn)
            )
            _safe_print(
                "[resume-keyframes] FORCING repair keyframes for "
                f"{len(_torn)} owned row(s) whose master rebuild differs "
                "from the saved live bank (torn save); folds fenced per key "
                "until delivery",
                flush=True,
            )

        # r33 round 11/13: every nested load succeeded -- only now does the process-local
        # delivered-identity history / orphan stash start fresh with the loaded state (a nested
        # rejection above leaves both intact)
        self._delivered_publications = None
        self._orphaned_artifacts = []
        self._accepted_publications = set()
        self._registration_retry = []

    def complete_checkpoint(self) -> None:
        if not self.checkpoint_ready:
            raise RuntimeError(
                "cannot complete asynchronous checkpoint before drain"
            )
        self._checkpoint_draining = False
        self._activation_frozen = False
        self._checkpoint_latched = False
        self._metrics["checkpoints_completed"] = (
            self._metrics.get("checkpoints_completed", 0.0) + 1.0
        )

    def close(self) -> None:
        pipeline = getattr(self, "_fold_pipeline_obj", None)
        if pipeline is not None:
            try:
                pipeline.close(timeout_s=5.0)
            except Exception:  # noqa: BLE001
                pass
        self.evidence_prepare.close(drain=False)
        if self.prereduce_transport is not None:
            # Harvest any COMPLETED scan before discarding the transport
            # (Review round-2 #10): its built cohorts hold durable claims not
            # yet visible in _prereduce_ready; dropping the future would
            # strand them until the claim TTL. A scan still running when
            # close() fires keeps its claims until TTL -- unavoidable.
            try:
                ready, _failed = self.prereduce_transport.poll(
                    completed_step=int(self._poll_step_highwater)
                )
                for result in ready:
                    self._prereduce_ready.extend(result.value)
            except Exception:  # noqa: BLE001
                pass
            self.prereduce_transport.close(drain=False)
        # Release durable prereduce claims (finding #8): a non-draining
        # shutdown otherwise leaves them on disk and the restarted process
        # skips those cohorts until the 300s claim TTL expires. Spool files
        # stay -- the restart's scan rebuilds and re-ships them.
        if self._prereduce_ready or self._prereduce_shipped:
            from mesh.runtime.federated_relora_prereduce import release_claim

            for cohort in self._prereduce_ready:
                try:
                    release_claim(cohort.claim_path, cohort.claim_token)
                except Exception:  # noqa: BLE001
                    pass
            self._prereduce_ready = []
            for entry in self._prereduce_shipped.values():
                if entry["claim"] is None:
                    continue
                try:
                    release_claim(entry["claim"], entry["token"])
                except Exception:  # noqa: BLE001
                    pass
            self._prereduce_shipped.clear()
        self.evidence_publisher.close()
        self.state_publisher.close()
        self.state_receiver.close()

def _release_failed_publication_for(self, identity: str) -> None:
    """Terminal failure bookkeeping for one publication identity (module-level: stub-tolerant
    like the other helpers; `self` is any controller-shaped object)."""
    if True:
        if True:
            # Terminal (deadline expiry, or the bounded requeue cap): release
            # the bookkeeping LOUDLY instead of raising -- the old raise
            # turned one dead peer into a fleet death, and silent expiry
            # (report_expired=False) leaked _pending_state_publish entries
            # and held the resume-keyframe fence hostage forever. Receivers
            # version-fence, and repair keyframes re-root any broken chain.
            member_identities = self._state_batch_members.pop(identity, None)
            # r33 round 14/15: the registration obligation for this identity is void from here
            # whatever its progress (partial registration included); its artifact group backs
            # the recovery bookkeeping when no pending entry exists
            _obligation_artifacts: dict = {}
            _reg = getattr(self, "_registration_retry", None)
            if _reg:
                for _o in _reg:
                    if _o[0] == identity:
                        if member_identities is None:
                            member_identities = tuple(_o[1])
                        for _a in (_o[2] if len(_o) > 2 else ()):
                            try:
                                _obligation_artifacts[_a.manifest.idempotency_key] = _a
                            except Exception:  # noqa: BLE001
                                pass
                self._registration_retry = [o for o in _reg if o[0] != identity]
            _forget = getattr(self, "_forget_accepted_publications", None)   # r33 round 13 (stub-tolerant)
            if _forget is not None:
                try:   # r33 round 17/18: inside the containment; a failure is retried by the pump
                    _forget((identity,) + tuple(member_identities or ()))
                except Exception:  # noqa: BLE001
                    try:
                        _fr = getattr(self, "_forget_retry", None)
                        if _fr is None:
                            _fr = self._forget_retry = []
                        _fr.append((identity,) + tuple(member_identities or ()))
                    except Exception:  # noqa: BLE001
                        pass
            batch_artifact = self._pending_state_publish.pop(identity, None)
            if member_identities is None and isinstance(
                batch_artifact, _StateBatchArtifact
            ):
                member_identities = tuple(
                    member.manifest.idempotency_key
                    for member in batch_artifact.items
                )
            for member_identity in member_identities or (identity,):
              released = None
              fence_key = None
              _popped_fence = False
              try:   # r33 round 15/16: one member's callback/diagnostic never strands the others
                released = self._pending_state_publish.pop(
                    member_identity, None
                )
                if released is None and member_identity == identity:
                    released = batch_artifact
                if released is None:
                    released = _obligation_artifacts.get(member_identity)
                fence_key = self._resume_keyframe_inflight.pop(
                    member_identity, None
                )
                _popped_fence = fence_key is not None
                was_repair = fence_key is not None
                if was_repair and not self._on_repair_publish_failed(
                    fence_key, member_identity
                ):
                    fence_key = None  # stale attempt: nothing to requeue
                if fence_key is not None:
                    self._metrics["keyframe_fence_retries"] = (
                        self._metrics.get("keyframe_fence_retries", 0.0) + 1.0
                    )
                    _safe_print(
                        "[resume-keyframes] publish EXPIRED for "
                        f"{fence_key.wire_key}; re-encoding for another "
                        "attempt (fence held, TTL backstop applies)",
                        flush=True,
                    )
                elif (
                    not was_repair
                    and released is not None
                    and not isinstance(released, _StateBatchArtifact)
                ):
                    # Repair failures -- latest or STALE -- never enter the
                    # ordinary state-failure escalation (round-7 M: several
                    # delayed obsolete attempts built a failure streak and
                    # minted a needless keyframe after the key had healed).
                    self._escalate_state_failure(released.manifest.key)
              except Exception as _member_error:  # noqa: BLE001
                # r33 round 16: the failing member keeps its ownership (pending entry and repair
                # fence restored) and a cleanup obligation the pump retries
                try:
                    if released is not None and not isinstance(released, _StateBatchArtifact):
                        self._pending_state_publish.setdefault(member_identity, released)
                    if _popped_fence and fence_key is not None:
                        self._resume_keyframe_inflight.setdefault(member_identity, fence_key)
                    _retry = getattr(self, "_cleanup_retry", None)
                    if _retry is None:
                        _retry = self._cleanup_retry = []
                    _retry.append(member_identity)
                except Exception:  # noqa: BLE001
                    pass
                try:
                    self._metrics["publication_failure_member_failures"] = (
                        self._metrics.get("publication_failure_member_failures", 0.0) + 1.0)
                    _safe_print(f"PUBLICATION_FAILURE_MEMBER_FAILED {member_identity}: {_member_error!r} (retried)", flush=True)
                except Exception:  # noqa: BLE001
                    pass
            self._metrics["state_publish_terminal_failures"] = (
                self._metrics.get("state_publish_terminal_failures", 0.0)
                + 1.0
            )
            count = self._metrics["state_publish_terminal_failures"]
            if count <= 8.0 or count % 100.0 == 0.0:
                try:
                    _safe_print(
                        "[state-publish-terminal] authoritative artifact "
                        f"{identity} expired or exhausted its requeue budget; "
                        "dropped (receivers version-fence; keyframes re-root). "
                        f"Total this run: {int(count)}.",
                        flush=True,
                    )
                except Exception:  # noqa: BLE001
                    pass


def _safe_print(*args, **kwargs) -> None:
    """Diagnostics never interrupt bookkeeping (r33 round 15/16)."""
    import builtins as _builtins
    try:
        _builtins.print(*args, **kwargs)
    except Exception:  # noqa: BLE001
        pass


def _release_resume_keyframe_fence_body_for(self, identity: str, key) -> None:
    """Fence release body (module-level: stub-tolerant like the other helpers; r33 round 18)."""
    if key is not None:
        latest = getattr(self, "_resume_keyframe_latest", {}).get(key)
        if latest is not None and latest != identity:
            # An OLDER attempt completed while a newer repair for the
            # same key is still out (fence TTL -> re-mint): only the
            # latest identity may release the fence (Review 51f2 r3 #5).
            self._metrics["resume_keyframe_stale_completions"] = (
                self._metrics.get("resume_keyframe_stale_completions", 0.0)
                + 1.0
            )
            return
        # A delivered repair satisfies any optional-sender debt still
        # marked DUE for this key (Review 51f2 r4 #5: no redundant
        # second version bump after an independent repair).
        due = getattr(self, "_learner_repair_due", None)
        if due:
            due.discard(key)
            getattr(self, "_learner_repair_optional", {}).pop(key, None)
        self._resume_keyframe_blocked.discard(key)
        self._resume_keyframe_fence_since.pop(key, None)
        # Relatch windows age from DELIVERY, not from the request
        # (round-3 M4): a repair that spent its window queued must not
        # be followed by a second one before EVL could install it.
        _done = getattr(self, "_repair_completed_step", None)
        if _done is None:
            _done = self._repair_completed_step = {}
        _done[key] = int(getattr(self, "_poll_step_highwater", 0) or 0)
        self._metrics["resume_keyframes_delivered"] = (
            self._metrics.get("resume_keyframes_delivered", 0.0) + 1.0
        )
