"""Cheap mathematical validation by trusted hosts & quantitative cost model (Item 5).

Evaluates all four candidates quantitatively:
  (a) Redundant assignment (RECOMMENDED PRIMARY — 0 trusted GPUs, <=2% fleet overhead)
  (b) Spot recomputation on a trusted reference learner
  (c) Held-out loss probes on a trusted CPU host (fine3_p20_e96_k10_f7168 cost)
  (d) Commitment + audit (intermediate microbatch step Merkle commitment + sketch)

Implements the cheapest effective validator — `RedundantAssignmentValidator`
plus lightweight `build_step_commitment` / `verify_step_commitment` — behind
the sealed `update_guards.math_validation_mode` knob, with explicit tolerance
for heterogeneous Apple Mac (MLX/CPU) vs NVIDIA Spark (CUDA) numerics.
"""
from __future__ import annotations

import base64
import hashlib
import re
import hmac
import math
from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np

from mesh.control.update_guards import UpdateGuardsPolicy
from mesh.guards import GuardVerdict
from mesh.guards.direction import _sketch_sparse_offer

_AUDIT_SKETCH_DIM = 512


def spot_recompute_gpu_hours_per_1k(
    *,
    cheat_rate: float,
    target_detect_prob: float,
    grants_per_day: int = 288,
) -> float:
    """Trusted GPU-hours per 1,000 learner-hours needed for `target_detect_prob` within 1 day.

    If each grant is independently spot-audited with probability `q`, and a
    cheater cheats on fraction `c` of grants over `G` grants/day:
        P(caught in 1 day) = 1 - (1 - q * c)^G  >=  target_detect_prob
    Solving for `q`:
        q = (1 - (1 - target_detect_prob)^(1 / G)) / c   (capped at 1.0)
    Trusted GPU-hours per 1,000 learner-hours = 1000 * q.
    """
    c = float(cheat_rate)
    p = float(target_detect_prob)
    g = max(1, int(grants_per_day))
    if c <= 0.0:
        return float("inf")
    if p <= 0.0:
        return 0.0
    if p >= 1.0:
        return 1000.0
    q_single = 1.0 - (1.0 - p) ** (1.0 / float(g))
    q = min(1.0, q_single / c)
    return 1000.0 * q


def redundant_detect_prob_in_day(
    *,
    dup_rate: float,
    cheat_rate: float,
    honest_fleet_fraction: float = 0.80,
    grants_per_day: int = 288,
) -> float:
    """Probability a cheater is caught in a disagreement within 24h under redundant assignment."""
    p_catch_one = min(1.0, max(0.0, float(dup_rate) * float(cheat_rate) * float(honest_fleet_fraction)))
    return 1.0 - (1.0 - p_catch_one) ** max(1, int(grants_per_day))


def evaluate_math_validation_candidates(
    *,
    grants_per_day: int = 288,
    dup_rate: float = 0.02,
    honest_fleet_fraction: float = 0.80,
    launch_active_params: float = 3.2e9,
    val_batch_tokens: int = 8192,
    trusted_cpu_tflops: float = 2.0,
) -> dict[str, Any]:
    """Produce quantitative cost & detection table for all 4 candidates (Item 5)."""
    spot_table: dict[str, dict[str, float]] = {}
    for c in (0.01, 0.10, 1.0):
        spot_table[f"cheat_{int(round(c*100))}pct"] = {
            "gpu_h_per_1k_for_50pct_in_24h": round(
                spot_recompute_gpu_hours_per_1k(
                    cheat_rate=c, target_detect_prob=0.50, grants_per_day=grants_per_day
                ),
                2,
            ),
            "gpu_h_per_1k_for_95pct_in_24h": round(
                spot_recompute_gpu_hours_per_1k(
                    cheat_rate=c, target_detect_prob=0.95, grants_per_day=grants_per_day
                ),
                2,
            ),
        }

    redundant_detect: dict[str, float] = {}
    for c in (0.01, 0.10, 1.0):
        redundant_detect[f"cheat_{int(round(c*100))}pct_detect_24h"] = round(
            redundant_detect_prob_in_day(
                dup_rate=dup_rate,
                cheat_rate=c,
                honest_fleet_fraction=honest_fleet_fraction,
                grants_per_day=grants_per_day,
            ),
            4,
        )

    # Held-out forward pass FLOPs ~= 2 * active_params * tokens (fine3_p20_e96_k10_f7168)
    probe_flops = 2.0 * float(launch_active_params) * float(val_batch_tokens)
    probe_cpu_s = probe_flops / (float(trusted_cpu_tflops) * 1e12)

    return {
        "redundant_assignment": {
            "trusted_gpu_hours_per_1k_learner_hours": 0.0,
            "fleet_overhead_pct": round(100.0 * float(dup_rate), 2),
            "trusted_cpu_ms_per_pair": 2.0,
            "detection_in_24h": redundant_detect,
            "needs_trusted_gpu": False,
        },
        "spot_recomputation": {
            "grants_per_day": int(grants_per_day),
            "needs_trusted_gpu": True,
            "table": spot_table,
            "budget_20_gpu_h_per_1k_meets_95pct_for": "cheat_rate >= ~52% only (100% cheat costs 10.3 GPU-h/1k)",
        },
        "held_out_loss_probe": {
            "needs_trusted_gpu": False,
            "launch_active_params": float(launch_active_params),
            "val_batch_tokens": int(val_batch_tokens),
            "probe_tflops": round(probe_flops / 1e12, 2),
            "estimated_cpu_seconds_per_probe": round(probe_cpu_s, 1),
            "estimated_cpu_ram_gb": 42.0,
            "per_learner_feasible": False,
            "per_round_circuit_breaker_feasible": True,
        },
        "commitment_audit": {
            "needs_trusted_gpu": False,
            "wire_overhead_bytes_per_offer": 2112,  # 64B root + 512*4B sketch
            "audit_speedup_factor_H24": 4.8,        # binary search log2(24) ~ 5 steps vs 24
        },
        "recommendation": (
            "Primary: (a) Redundant assignment at p_dup=0.02 (0 trusted GPUs, <=2% fleet compute, "
            "99.0% 24h catch on always-cheaters, <2ms CPU comparison, Mac-vs-CUDA tolerant) paired "
            "with (d) lightweight step commitment+sketch audit; escalate only disputed pairs to a "
            "single targeted (b) spot recomputation (<0.1% GPU-h) when exact attribution is required."
        ),
    }


@dataclass(frozen=True)
class RedundantComparisonResult:
    grant_id: str
    identity_a: str
    identity_b: str
    agreed: bool
    cosine: float
    rel_l2: float
    reason: str = ""
    details: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class DisputedPairRecord:
    """Recorded disagreement on a redundantly-assigned grant awaiting trusted reference attribution."""

    grant_id: str
    identity_a: str
    identity_b: str
    cosine: float
    rel_l2: float
    reason: str
    round_id: int
    sketch_a: np.ndarray
    sketch_b: np.ndarray


@dataclass(frozen=True)
class ReferenceAttributionResult:
    """Result of recomputing a disputed (or spot-sampled) grant on a trusted reference learner."""

    grant_id: str
    cheaters: tuple[str, ...]
    honest_peers: tuple[str, ...]
    peer_metrics: dict[str, dict[str, float]]
    reason: str = ""


_WINDOW_KEY = re.compile(r"^win:[0-9a-f]+:f(\d+):.*:v(\d+)$")
_SKETCH_B64 = "f32le:"


def _window_key_parts(key: str) -> tuple[int, int] | None:
    """(fragment, version) of a block-window key (``UpdateGuardsEngine._redundant_window_key``), or None."""
    m = _WINDOW_KEY.match(str(key))
    return (int(m.group(1)), int(m.group(2))) if m else None


def _sketch_floats(sketch: np.ndarray) -> list[float]:
    return [float(x) for x in sketch.tolist()]


def _pack_sketch(sketch: np.ndarray) -> str:
    """A sketch as the base64 of its little-endian float32 bytes (exact; a third of the decimal text)."""
    return _SKETCH_B64 + base64.b64encode(np.asarray(sketch, dtype="<f4").tobytes()).decode("ascii")


def _unpack_sketch(value) -> np.ndarray:
    """Either form of a saved sketch: the packed text or the list of numbers."""
    if isinstance(value, str) and value.startswith(_SKETCH_B64):
        return np.frombuffer(base64.b64decode(value[len(_SKETCH_B64):]), dtype="<f4").astype(np.float32)
    return np.asarray(value, dtype=np.float32)


class RedundantAssignmentValidator:
    """Secretly samples grants for 2-learner redundant execution, compares on CPU, and attributes disputes via reference recomputation."""

    def __init__(self, policy: UpdateGuardsPolicy, *, secret_seed: bytes) -> None:
        self.policy = policy
        self._secret = bytes(secret_seed)
        # Pending first submission for redundantly assigned grants: grant_id -> (identity, sketch)
        self._pending: dict[str, tuple[str, np.ndarray]] = {}
        # Disputed pairs awaiting trusted reference attribution: grant_id -> DisputedPairRecord
        self._disputed: dict[str, DisputedPairRecord] = {}
        # Per-identity agreement / disagreement / confirmed-cheater counters
        self.disagreements: dict[str, int] = {}
        self.agreements: dict[str, int] = {}
        self.confirmed_cheats: dict[str, int] = {}
        self.reference_checks: int = 0

    def pending_disputes(self) -> list[DisputedPairRecord]:
        return list(self._disputed.values())

    def forget_committed_windows(self, fragment_id: int, version: int) -> int:
        """Drop the pending first submissions of block windows of ``fragment_id`` at or below ``version``.

        A window key names its fragment, class and VERSION (``win:<blocks>:f<fragment>:<class>:v<version>``):
        its pair can only be an offer merged into that same version, and every offer of a version is
        observed when the version commits. Once the fragment has committed ``version`` no later offer can
        carry such a key, so the entry can never be compared: it is not state a successor needs. Keys of any
        other form (a plain grant id, when grant scope is off) are never dropped here. Returns the number
        dropped."""
        # the keys are taken in one step: another fragment's commit may add a window while this loop runs
        # (record_commit enters windows without the guard's lock; two fragments close side by side under
        # parallel_fragment_close), and a dict that grows under a loop over it ends the loop with an error
        dead = [key for key in list(self._pending)
                if (parsed := _window_key_parts(key)) is not None and parsed[0] == int(fragment_id) and parsed[1] <= int(version)]
        for key in dead:
            self._pending.pop(key, None)
        return len(dead)

    def to_state_dict(self, *, fragment_id: int | None = None, committed_version: int | None = None,
                      live_only: bool = False) -> dict[str, Any]:
        """The validator's durable state. With ``live_only`` (a fragment's checkpoint under the sealed
        ``guard_windows_live_only``): of the pending and disputed windows only those of ``fragment_id``
        (each window then stands in ONE fragment's checkpoint, not in every one), of the pending ones only
        those above ``committed_version`` (see ``forget_committed_windows``), and every sketch as its
        float32 bytes (base64) instead of a list of decimal numbers. Keys that name no fragment are kept
        whole, as before. Without ``live_only``: everything, as before."""
        if live_only:
            def mine(key: str, *, pending: bool) -> bool:
                parsed = _window_key_parts(key)
                if parsed is None:
                    return True
                if fragment_id is not None and parsed[0] != int(fragment_id):
                    return False
                return not (pending and committed_version is not None and parsed[1] <= int(committed_version))
            # both lists are taken in one step before they are filtered (see forget_committed_windows)
            pending_items = [(g, v) for g, v in list(self._pending.items()) if mine(g, pending=True)][-1024:]
            disputed_items = [(g, r) for g, r in list(self._disputed.items()) if mine(g, pending=False)][-512:]
            pack = _pack_sketch
        else:
            pending_items = list(self._pending.items())[-1024:]
            disputed_items = list(self._disputed.items())[-512:]
            pack = _sketch_floats
        return {
            "secret_hex": self._secret.hex(),
            "agreements": {str(k): int(v) for k, v in sorted(self.agreements.items())},
            "disagreements": {str(k): int(v) for k, v in sorted(self.disagreements.items())},
            "confirmed_cheats": {str(k): int(v) for k, v in sorted(self.confirmed_cheats.items())},
            "reference_checks": int(self.reference_checks),
            "pending": {
                str(gid): [str(ident), pack(sk)]
                for gid, (ident, sk) in pending_items
            },
            "disputed": {
                str(gid): {
                    "grant_id": rec.grant_id,
                    "identity_a": rec.identity_a,
                    "identity_b": rec.identity_b,
                    "cosine": float(rec.cosine),
                    "rel_l2": float(rec.rel_l2),
                    "reason": rec.reason,
                    "round_id": int(rec.round_id),
                    "sketch_a": pack(rec.sketch_a),
                    "sketch_b": pack(rec.sketch_b),
                }
                for gid, rec in disputed_items
            },
        }

    def load_state_dict(self, data: dict[str, Any] | None, *, merge: bool = False) -> None:
        if not isinstance(data, dict):
            return
        sec_hex = data.get("secret_hex")
        if isinstance(sec_hex, str) and len(sec_hex) >= 32 and not merge:
            try:
                self._secret = bytes.fromhex(sec_hex)
            except Exception:
                pass
        if not merge:
            self.agreements.clear()
            self.disagreements.clear()
            self.confirmed_cheats.clear()
            self._pending.clear()
            self._disputed.clear()
            self.reference_checks = 0
        for k, v in (data.get("agreements") or {}).items():
            self.agreements[str(k)] = max(self.agreements.get(str(k), 0), int(v)) if merge else int(v)
        for k, v in (data.get("disagreements") or {}).items():
            self.disagreements[str(k)] = max(self.disagreements.get(str(k), 0), int(v)) if merge else int(v)
        for k, v in (data.get("confirmed_cheats") or {}).items():
            self.confirmed_cheats[str(k)] = max(self.confirmed_cheats.get(str(k), 0), int(v)) if merge else int(v)
        self.reference_checks = max(self.reference_checks, int(data.get("reference_checks", 0))) if merge else int(data.get("reference_checks", 0))
        for gid, pair in (data.get("pending") or {}).items():
            if isinstance(pair, list) and len(pair) == 2:
                self._pending[str(gid)] = (str(pair[0]), _unpack_sketch(pair[1]))
        for gid, d in (data.get("disputed") or {}).items():
            if isinstance(d, dict):
                self._disputed[str(gid)] = DisputedPairRecord(
                    grant_id=str(d["grant_id"]),
                    identity_a=str(d["identity_a"]),
                    identity_b=str(d["identity_b"]),
                    cosine=float(d["cosine"]),
                    rel_l2=float(d["rel_l2"]),
                    reason=str(d.get("reason", "")),
                    round_id=int(d.get("round_id", 0)),
                    sketch_a=_unpack_sketch(d["sketch_a"]),
                    sketch_b=_unpack_sketch(d["sketch_b"]),
                )

    def should_duplicate_grant(self, grant_id: str) -> bool:
        """Secretly decide whether `grant_id` should be assigned to 2 independent learners."""
        if self.policy.math_validation_mode not in ("redundant_assignment", "redundant_and_commit"):
            return False
        rate = float(self.policy.redundant_assign_rate)
        if rate <= 0.0:
            return False
        mac = hmac.new(self._secret, str(grant_id).encode("utf-8"), hashlib.blake2b).digest()
        # Uniform in [0, 1) using top 53 bits
        u = int.from_bytes(mac[:8], "little") >> 11
        return (u / float(1 << 53)) < rate

    def _compare_sketches(
        self,
        *,
        grant_id: str,
        identity_a: str,
        sketch_a: np.ndarray,
        identity_b: str,
        sketch_b: np.ndarray,
    ) -> RedundantComparisonResult:
        a = sketch_a.astype(np.float64)
        b = sketch_b.astype(np.float64)
        na = float(np.linalg.norm(a))
        nb = float(np.linalg.norm(b))
        if not (math.isfinite(na) and math.isfinite(nb)):
            return RedundantComparisonResult(
                grant_id=grant_id, identity_a=identity_a, identity_b=identity_b,
                agreed=False, cosine=float("nan"), rel_l2=float("inf"),
                reason="math_val:nonfinite",
            )
        if na <= 1e-12 and nb <= 1e-12:
            self.agreements[identity_a] = self.agreements.get(identity_a, 0) + 1
            self.agreements[identity_b] = self.agreements.get(identity_b, 0) + 1
            return RedundantComparisonResult(
                grant_id=grant_id, identity_a=identity_a, identity_b=identity_b,
                agreed=True, cosine=1.0, rel_l2=0.0,
            )
        if na <= 1e-12 or nb <= 1e-12:
            self.disagreements[identity_a] = self.disagreements.get(identity_a, 0) + 1
            self.disagreements[identity_b] = self.disagreements.get(identity_b, 0) + 1
            return RedundantComparisonResult(
                grant_id=grant_id, identity_a=identity_a, identity_b=identity_b,
                agreed=False, cosine=0.0, rel_l2=1.0,
                reason="math_val:one_zero_update",
            )
        cos = float(np.dot(a, b) / (na * nb))
        rel_l2 = float(np.linalg.norm(a - b) / max(na, nb))
        min_cos = float(self.policy.redundant_min_cosine)
        max_rel = float(self.policy.redundant_max_rel_l2)

        if cos < min_cos:
            self.disagreements[identity_a] = self.disagreements.get(identity_a, 0) + 1
            self.disagreements[identity_b] = self.disagreements.get(identity_b, 0) + 1
            return RedundantComparisonResult(
                grant_id=grant_id, identity_a=identity_a, identity_b=identity_b,
                agreed=False, cosine=cos, rel_l2=rel_l2,
                reason=f"math_val:cosine_{cos:.4f}<{min_cos:.4f}",
            )
        if rel_l2 > max_rel:
            self.disagreements[identity_a] = self.disagreements.get(identity_a, 0) + 1
            self.disagreements[identity_b] = self.disagreements.get(identity_b, 0) + 1
            return RedundantComparisonResult(
                grant_id=grant_id, identity_a=identity_a, identity_b=identity_b,
                agreed=False, cosine=cos, rel_l2=rel_l2,
                reason=f"math_val:rel_l2_{rel_l2:.4f}>{max_rel:.4f}",
            )
        self.agreements[identity_a] = self.agreements.get(identity_a, 0) + 1
        self.agreements[identity_b] = self.agreements.get(identity_b, 0) + 1
        return RedundantComparisonResult(
            grant_id=grant_id, identity_a=identity_a, identity_b=identity_b,
            agreed=True, cosine=cos, rel_l2=rel_l2,
        )

    def compare_sparse_pair(
        self,
        *,
        grant_id: str,
        identity_a: str,
        pos_a: np.ndarray,
        vals_a: np.ndarray,
        identity_b: str,
        pos_b: np.ndarray,
        vals_b: np.ndarray,
        numel: int,
    ) -> RedundantComparisonResult:
        dim = min(int(numel), _AUDIT_SKETCH_DIM)
        sa = _sketch_sparse_offer(pos_a, vals_a, numel=int(numel), dim=dim)
        sb = _sketch_sparse_offer(pos_b, vals_b, numel=int(numel), dim=dim)
        return self._compare_sketches(
            grant_id=grant_id,
            identity_a=str(identity_a),
            sketch_a=sa,
            identity_b=str(identity_b),
            sketch_b=sb,
        )

    def observe_sketch_submission(
        self,
        *,
        grant_id: str,
        identity: str,
        sketch: np.ndarray,
        round_id: int = 0,
    ) -> RedundantComparisonResult | None:
        """Record a pre-computed CountSketch submission for a duplicated grant; queues dispute on mismatch."""
        sk = np.asarray(sketch, dtype=np.float32)
        prev = self._pending.get(grant_id)
        if prev is None:
            self._pending[grant_id] = (str(identity), sk)
            if len(self._pending) > 4096:
                self._pending.pop(next(iter(self._pending)))
            return None
        prev_id, prev_sketch = prev
        if prev_id == str(identity):
            return None
        del self._pending[grant_id]
        res = self._compare_sketches(
            grant_id=grant_id,
            identity_a=prev_id,
            sketch_a=prev_sketch,
            identity_b=str(identity),
            sketch_b=sk,
        )
        if not res.agreed:
            self._disputed[str(grant_id)] = DisputedPairRecord(
                grant_id=str(grant_id),
                identity_a=prev_id,
                identity_b=str(identity),
                cosine=float(res.cosine),
                rel_l2=float(res.rel_l2),
                reason=res.reason,
                round_id=int(round_id),
                sketch_a=prev_sketch.copy(),
                sketch_b=sk.copy(),
            )
            if len(self._disputed) > 1024:
                self._disputed.pop(next(iter(self._disputed)))
        return res

    def observe_sparse_submission(
        self,
        *,
        grant_id: str,
        identity: str,
        pos: np.ndarray,
        vals: np.ndarray,
        numel: int,
        round_id: int = 0,
    ) -> RedundantComparisonResult | None:
        """Record a submission for a duplicated grant; returns comparison result when pair completes."""
        dim = min(int(numel), _AUDIT_SKETCH_DIM)
        sketch = _sketch_sparse_offer(pos, vals, numel=int(numel), dim=dim)
        return self.observe_sketch_submission(
            grant_id=grant_id, identity=identity, sketch=sketch, round_id=round_id
        )

    def _pair_matches_reference(self, peer_sketch: np.ndarray, ref_sketch: np.ndarray) -> tuple[bool, float, float]:
        a = peer_sketch.astype(np.float64)
        b = ref_sketch.astype(np.float64)
        na = float(np.linalg.norm(a))
        nb = float(np.linalg.norm(b))
        if not (math.isfinite(na) and math.isfinite(nb)):
            return False, float("nan"), float("inf")
        if na <= 1e-12 and nb <= 1e-12:
            return True, 1.0, 0.0
        if na <= 1e-12 or nb <= 1e-12:
            return False, 0.0, 1.0
        cos = float(np.dot(a, b) / (na * nb))
        rel = float(np.linalg.norm(a - b) / max(na, nb))
        ok = (cos >= float(self.policy.redundant_min_cosine)) and (rel <= float(self.policy.redundant_max_rel_l2))
        return ok, cos, rel

    def resolve_dispute_with_reference(
        self,
        grant_id: str,
        *,
        ref_pos: np.ndarray,
        ref_vals: np.ndarray,
        numel: int,
    ) -> ReferenceAttributionResult | None:
        """Attribute a disputed duplicate pair using a trusted reference learner's recomputation.

        The honest learner in the pair matches `ref` within tolerance and receives ZERO
        penalties; only the peer(s) disagreeing with `ref` are returned in `cheaters`.
        """
        rec = self._disputed.pop(str(grant_id), None)
        if rec is None:
            return None
        dim = min(int(numel), _AUDIT_SKETCH_DIM)
        ref_sketch = _sketch_sparse_offer(ref_pos, ref_vals, numel=int(numel), dim=dim)
        self.reference_checks += 1
        ok_a, cos_a, rel_a = self._pair_matches_reference(rec.sketch_a, ref_sketch)
        ok_b, cos_b, rel_b = self._pair_matches_reference(rec.sketch_b, ref_sketch)
        cheaters: list[str] = []
        honest: list[str] = []
        if ok_a:
            honest.append(rec.identity_a)
        else:
            cheaters.append(rec.identity_a)
            self.confirmed_cheats[rec.identity_a] = self.confirmed_cheats.get(rec.identity_a, 0) + 1
        if ok_b:
            honest.append(rec.identity_b)
        else:
            cheaters.append(rec.identity_b)
            self.confirmed_cheats[rec.identity_b] = self.confirmed_cheats.get(rec.identity_b, 0) + 1
        return ReferenceAttributionResult(
            grant_id=str(grant_id),
            cheaters=tuple(cheaters),
            honest_peers=tuple(honest),
            peer_metrics={
                rec.identity_a: {"cosine": cos_a, "rel_l2": rel_a, "matched_ref": float(ok_a)},
                rec.identity_b: {"cosine": cos_b, "rel_l2": rel_b, "matched_ref": float(ok_b)},
            },
            reason="layer4_reference_attribution",
        )

    def spot_check_against_reference(
        self,
        *,
        grant_id: str,
        identity: str,
        pos: np.ndarray,
        vals: np.ndarray,
        ref_pos: np.ndarray,
        ref_vals: np.ndarray,
        numel: int,
    ) -> ReferenceAttributionResult:
        """Direct sampled recomputation check of a single learner's block against a trusted reference."""
        dim = min(int(numel), _AUDIT_SKETCH_DIM)
        sk_peer = _sketch_sparse_offer(pos, vals, numel=int(numel), dim=dim)
        sk_ref = _sketch_sparse_offer(ref_pos, ref_vals, numel=int(numel), dim=dim)
        self.reference_checks += 1
        ok, cos, rel = self._pair_matches_reference(sk_peer, sk_ref)
        ident = str(identity)
        if not ok:
            self.confirmed_cheats[ident] = self.confirmed_cheats.get(ident, 0) + 1
        return ReferenceAttributionResult(
            grant_id=str(grant_id),
            cheaters=() if ok else (ident,),
            honest_peers=(ident,) if ok else (),
            peer_metrics={ident: {"cosine": cos, "rel_l2": rel, "matched_ref": float(ok)}},
            reason="layer4_spot_reference_check",
        )


def build_step_commitment(
    *,
    grant_id: str,
    base_digest: str,
    step_digests: Sequence[str],
    pos: np.ndarray,
    vals: np.ndarray,
    numel: int,
) -> dict[str, Any]:
    """Build a compact intermediate-step + sketch commitment for cheap selective audit (option d)."""
    dim = min(int(numel), 128)
    sketch = _sketch_sparse_offer(pos, vals, numel=int(numel), dim=dim)
    sketch_q = np.round(sketch.astype(np.float64) * 1e6).astype(np.int64)
    h = hashlib.blake2b(digest_size=32)
    h.update(str(grant_id).encode("utf-8"))
    h.update(b"\x00")
    h.update(str(base_digest).encode("utf-8"))
    for sd in step_digests:
        h.update(b"\x00")
        h.update(str(sd).encode("utf-8"))
    h.update(b"\x00")
    h.update(sketch_q.tobytes())
    return {
        "v": 1,
        "grant_id": str(grant_id),
        "base_digest": str(base_digest),
        "step_digests": [str(s) for s in step_digests],
        "sketch_dim": int(dim),
        "sketch_ppm": sketch_q.tolist(),
        "root_hex": h.hexdigest(),
    }


def verify_step_commitment(
    commitment: dict[str, Any],
    *,
    grant_id: str,
    base_digest: str,
    pos: np.ndarray,
    vals: np.ndarray,
    numel: int,
    max_rel_l2: float = 1e-3,
) -> GuardVerdict:
    """Verify that a submitted update matches its committed intermediate-step root and sketch."""
    if not isinstance(commitment, dict) or commitment.get("v") != 1:
        return GuardVerdict.reject("guard_commitment:invalid_format")
    if str(commitment.get("grant_id")) != str(grant_id) or str(commitment.get("base_digest")) != str(base_digest):
        return GuardVerdict.reject("guard_commitment:binding_mismatch")
    dim = int(commitment.get("sketch_dim", 0))
    expected_dim = min(int(numel), 128)
    if dim != expected_dim:
        return GuardVerdict.reject("guard_commitment:sketch_dim_mismatch")

    step_digests = commitment.get("step_digests")
    sketch_ppm = commitment.get("sketch_ppm")
    if not isinstance(step_digests, list) or not isinstance(sketch_ppm, list) or len(sketch_ppm) != dim:
        return GuardVerdict.reject("guard_commitment:malformed_fields")

    sketch_q = np.asarray(sketch_ppm, dtype=np.int64)
    h = hashlib.blake2b(digest_size=32)
    h.update(str(grant_id).encode("utf-8"))
    h.update(b"\x00")
    h.update(str(base_digest).encode("utf-8"))
    for sd in step_digests:
        h.update(b"\x00")
        h.update(str(sd).encode("utf-8"))
    h.update(b"\x00")
    h.update(sketch_q.tobytes())
    if h.hexdigest() != str(commitment.get("root_hex")):
        return GuardVerdict.reject("guard_commitment:root_hash_mismatch")

    actual_sketch = _sketch_sparse_offer(pos, vals, numel=int(numel), dim=dim).astype(np.float64)
    committed_sketch = sketch_q.astype(np.float64) / 1e6
    denom = max(float(np.linalg.norm(committed_sketch)), float(np.linalg.norm(actual_sketch)), 1e-12)
    rel = float(np.linalg.norm(actual_sketch - committed_sketch) / denom)
    if not math.isfinite(rel) or rel > float(max_rel_l2):
        return GuardVerdict.reject(f"guard_commitment:sketch_mismatch_rel_{rel:.4f}>{max_rel_l2:.4f}")
    return GuardVerdict.allow(details={"commitment_rel_l2": rel})


class CreditEscrowLedger:
    """Layer 4 credit & weight escrow: holds work credit and weight for `1/q` blocks until audit clears.

    - Contributions enter `escrowed[identity]` keyed by `(block_seq_or_round, grant_id, credit, weight)`.
    - Credit and weight mature into `released[identity]` / `released_weight[identity]` ONLY after
      `settle_delay_rounds` (configured to `ceil(1/q)` blocks under Layer 4).
    - When redundant comparison + reference attribution confirms cheating, ALL pending escrowed
      credit and weight for that identity is slashed (`slashed[identity]` / `slashed_weight[identity]`).
    """

    def __init__(self, *, settle_delay_rounds: int = 4) -> None:
        self.settle_delay_rounds = max(1, int(settle_delay_rounds))
        # identity -> list[(round_or_block_seq, grant_id, credit, weight)]
        self._pending: dict[str, list[tuple[int, str, float, float]]] = {}
        self.released: dict[str, float] = {}
        self.slashed: dict[str, float] = {}
        self.released_weight: dict[str, float] = {}
        self.slashed_weight: dict[str, float] = {}
        self.block_counter: dict[str, int] = {}

    def deposit(
        self,
        identity: str,
        *,
        round_id: int,
        grant_id: str,
        credit: float,
        weight: float = 0.0,
    ) -> None:
        if credit <= 0.0 and weight <= 0.0:
            return
        sid = str(identity)
        self.block_counter[sid] = self.block_counter.get(sid, 0) + 1
        self._pending.setdefault(sid, []).append(
            (int(round_id), str(grant_id), max(0.0, float(credit)), max(0.0, float(weight)))
        )

    def escrowed_balance(self, identity: str) -> float:
        return float(sum(c for _, _, c, _ in self._pending.get(str(identity), ())))

    def escrowed_weight(self, identity: str) -> float:
        return float(sum(w for _, _, _, w in self._pending.get(str(identity), ())))

    def pending_block_count(self, identity: str) -> int:
        return len(self._pending.get(str(identity), ()))

    def settle(self, current_round: int, *, hold: set[str] | None = None) -> dict[str, float]:
        """Release all escrowed grants older than `settle_delay_rounds`.

        Identities in ``hold`` (a contribution in dispute or awaiting the reference machine) keep
        everything in escrow until they clear.
        """
        cutoff = int(current_round) - self.settle_delay_rounds
        newly_released: dict[str, float] = {}
        for ident, items in list(self._pending.items()):
            if hold and ident in hold:
                continue
            keep = []
            rel_c = 0.0
            rel_w = 0.0
            for r_id, gid, cred, wt in items:
                if r_id <= cutoff:
                    rel_c += cred
                    rel_w += wt
                else:
                    keep.append((r_id, gid, cred, wt))
            if rel_c > 0.0 or rel_w > 0.0:
                if rel_c > 0.0:
                    self.released[ident] = self.released.get(ident, 0.0) + rel_c
                    newly_released[ident] = rel_c
                if rel_w > 0.0:
                    self.released_weight[ident] = self.released_weight.get(ident, 0.0) + rel_w
            if keep:
                self._pending[ident] = keep
            else:
                self._pending.pop(ident, None)
        return newly_released

    def slash(self, identity: str) -> float:
        """Slash all pending escrowed credit and weight for a confirmed cheater."""
        ident = str(identity)
        items = self._pending.pop(ident, [])
        amt_c = float(sum(c for _, _, c, _ in items))
        amt_w = float(sum(w for _, _, _, w in items))
        if amt_c > 0.0:
            self.slashed[ident] = self.slashed.get(ident, 0.0) + amt_c
        if amt_w > 0.0:
            self.slashed_weight[ident] = self.slashed_weight.get(ident, 0.0) + amt_w
        return amt_c

    def to_state_dict(self) -> dict[str, Any]:
        return {
            "settle_delay_rounds": int(self.settle_delay_rounds),
            "pending": {
                str(k): [[int(r), str(g), float(c), float(w)] for (r, g, c, w) in v[-512:]]
                for k, v in sorted(self._pending.items())
            },
            "released": {str(k): float(v) for k, v in sorted(self.released.items())},
            "slashed": {str(k): float(v) for k, v in sorted(self.slashed.items())},
            "released_weight": {str(k): float(v) for k, v in sorted(self.released_weight.items())},
            "slashed_weight": {str(k): float(v) for k, v in sorted(self.slashed_weight.items())},
            "block_counter": {str(k): int(v) for k, v in sorted(self.block_counter.items())},
        }

    def load_state_dict(self, data: dict[str, Any] | None, *, merge: bool = False) -> None:
        if not isinstance(data, dict):
            return
        if not merge:
            self._pending.clear()
            self.released.clear()
            self.slashed.clear()
            self.released_weight.clear()
            self.slashed_weight.clear()
            self.block_counter.clear()
        for k, items in (data.get("pending") or {}).items():
            sk = str(k)
            parsed = [
                (int(it[0]), str(it[1]), float(it[2]), float(it[3]) if len(it) > 3 else 0.0)
                for it in (items or ())
                if len(it) >= 3
            ]
            if merge and sk in self._pending:
                self._pending[sk] = (self._pending[sk] + parsed)[-512:]
            else:
                self._pending[sk] = parsed[-512:]
        for attr in ("released", "slashed", "released_weight", "slashed_weight"):
            dst = getattr(self, attr)
            for k, v in (data.get(attr) or {}).items():
                sk = str(k)
                dst[sk] = max(dst.get(sk, 0.0), float(v)) if merge else float(v)
        for k, v in (data.get("block_counter") or {}).items():
            sk = str(k)
            self.block_counter[sk] = max(self.block_counter.get(sk, 0), int(v)) if merge else int(v)

