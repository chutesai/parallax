"""Adversary library and hostile-fleet robustness suite for the mesh simulator.

Provides real-protocol misbehaving learner actors across five adversary classes:
  - Class A (churn): silent vanish at 2/10/30% per minute, rapid flapping,
    mass 50% simultaneous exit, mass 5x simultaneous join.
  - Class B (resource abuse): connection floods and slow-loris against public
    endpoints (relay RPC, discovery, admission, corpus HTTPS), oversized and
    malformed frames, grant hoarding, quota exhaustion, tight-loop expert and
    trunk pulls.
  - Class C (protocol abuse): replayed, reordered, stale-incarnation, and
    future-dated requests; spoofed identity or session proof; offers/evidence
    naming other participants or ungranted experts; forged/zero signatures at
    every signed field; direct probes to forbidden internal endpoints (etcd,
    trunk homes, validator internal ports).
  - Class D (data poisoning): well-formed, correctly signed trunk offers and
    expert evidence carrying huge norms, NaN/Inf, all-zero, sign-flipped,
    random, colluding (1/5/20/40% of cohort), and free-rider updates.
  - Class E (sybil): single-source mass key generation attempting to exhaust
    fleet capacity, win owner promotion, or dominate cohorts.
"""
from __future__ import annotations

from mesh.sim.adversary.payloads import (
    POISON_MODES,
    AdversarialTrunkOffer,
    build_poisoned_expert_payload,
    build_poisoned_trunk_offer,
    tamper_signature_bytes,
)
from mesh.sim.adversary.robustness import (
    HonestWindowStats,
    HostileLadderVerdict,
    PoisoningImpactReport,
    compute_honest_window_grant_rates,
    evaluate_hostile_run,
    evaluate_trunk_poisoning_impact,
)

__all__ = [
    "POISON_MODES",
    "AdversarialTrunkOffer",
    "HonestWindowStats",
    "HostileLadderVerdict",
    "PoisoningImpactReport",
    "build_poisoned_expert_payload",
    "build_poisoned_trunk_offer",
    "compute_honest_window_grant_rates",
    "evaluate_hostile_run",
    "evaluate_trunk_poisoning_impact",
    "tamper_signature_bytes",
]
