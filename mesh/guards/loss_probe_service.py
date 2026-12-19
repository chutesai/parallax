"""Layer 3: the held-out loss probe as a trusted reference service.

After a merge round (every `loss_probe_every_rounds`-th round of a fragment, sealed) the trunk
home asks the reference machine how much the round's merged update improved a fixed held-out
objective. The answer is compared with the gain honest rounds were measured to give
(`loss_probe_expected_gain_ppm`, calibrated from honest-only runs):

    shortfall = 1 - gain / expected_gain

A round whose shortfall exceeds `loss_probe_max_regression_ppm` is flagged. The reference then
bisects over the round's contributors, evaluating the objective for the merge of subsets, and
blames each single contributor whose own gain falls short by `loss_probe_blame_shortfall_ppm`.
The home quarantines the blamed contributors, forfeits their escrow, raises an alarm and records
the round as needing rollback. ROLLBACK ITSELF IS NOT EXECUTED: the published version stays as
it is; see unpublished engineering notes.

With `loss_probe_expected_gain_ppm` = 0 the probe is in calibration mode: it records the gain of
every probed round and of every contributor and never flags anything. `scripts/calibrate_loss_probe.py`
turns those records into the three sealed numbers.

What the reference evaluates
----------------------------
A real backend evaluates the model on a held-out batch with and without the round's update and
re-merges subsets of the round's offers; that needs the offers (content-addressed on the relays)
and the reference learner of `mesh.guards.reference_worker`. NOT IMPLEMENTED for real backends.

The synthetic backend (every test and simulator proof) has no model. Its held-out objective is a
stated model, not a measurement of anything real: the loss falls along the all-positive
direction, so the gain of an update is its alignment with that direction,
`sum(values) / (norm * sqrt(nonzeros))`, in [-1, 1]. Honest synthetic learners draw each value
positive with probability SYNTHETIC_OBJECTIVE_BIAS when the probe is sealed (an update that
"learns"); an unbiased update is noise and a negatively biased one is a regression. Each
evaluation adds Gaussian noise (`--synthetic-eval-noise` of the reference worker), standing in
for the noise of a finite held-out batch. The home sends the three sums per contributor that
this needs, so nothing large crosses the spool.
"""

from __future__ import annotations

import hashlib
import math
from typing import Any, Mapping, Sequence

SYNTHETIC_OBJECTIVE_BIAS = 0.62  # P(value > 0) of an honest synthetic update; pairwise cosine about 0.04


def synthetic_objective_bias(run_object: Mapping[str, Any] | None) -> float:
    """The honest synthetic learner's sign bias: 0.0 unless the sealed block enables the loss probe."""
    from mesh.control import update_guards as UG

    pol = UG.UpdateGuardsPolicy.from_run_object(run_object) if run_object is not None else None
    return SYNTHETIC_OBJECTIVE_BIAS if (pol is not None and pol.loss_probe_enabled) else 0.0


class HomeLossProbe:
    """Home side: which rounds are probed, and the request for each."""

    def __init__(self, policy: Any, spool: Any) -> None:
        self.policy = policy
        self.spool = spool
        self.every = max(1, int(policy.loss_probe_every_rounds))
        self.expected_gain = float(policy.loss_probe_expected_gain)
        self.max_shortfall = float(policy.loss_probe_max_regression)
        self.blame_shortfall = float(policy.loss_probe_blame_shortfall)
        self.requests = 0
        self.rollback_marks: list[dict[str, Any]] = []

    def sampled(self, fragment_id: int, cls: str, version: int) -> bool:
        # One expected gain is sealed, and the two class lanes of a fragment do not share one (in
        # the simulator's calibration run: rda 0.211 with standard deviation 0.023 over rounds,
        # avg 0.278 with 0.105). The probe covers the main sparse lane, rda, only.
        return str(cls) == "rda" and int(version) % self.every == 0

    def capture_round(self, *, fragment_id: int, cls: str, version: int, view: Any, survivors: Sequence[Mapping[str, Any]],
                      weights: Mapping[str, float], clip_scales: Mapping[str, float], cohort: Any = None,
                      streaming_pkts: bool = False) -> dict[str, Any] | None:
        """Pure: what the reference needs to evaluate this round and subsets of it (None: not probed)."""
        if not self.sampled(fragment_id, cls, version):
            return None
        rows = []
        for it in survivors:
            st = it.get("probe_stat")
            if st is None:
                continue
            lane = it["lane"]
            rows.append({
                "identity": str(it["ident"]), "offer_id": str(it["offer_id"]), "weight": float(weights.get(it["offer_id"], 0.0)),
                "clip_scale": float(clip_scales.get(it["offer_id"], 1.0)), "fresh_cid": str(getattr(lane, "fresh_cid", "")),
                "sum": float(st[0]), "sq": float(st[1]), "nnz": int(st[2]),
            })
        if not rows:
            return None
        return {"fragment_id": int(fragment_id), "cls": str(cls), "version": int(version), "numel": int(view.numel), "contributors": rows}

    def commit_round(self, rnd: Mapping[str, Any], *, merged_digest: str) -> None:
        """The round committed: ask the reference."""
        body = dict(rnd, merged_digest=str(merged_digest), expected_gain=self.expected_gain,
                    max_shortfall=self.max_shortfall, blame_shortfall=self.blame_shortfall)
        self.spool.submit(f"probe-f{rnd['fragment_id']}-{rnd['cls']}-v{rnd['version']}", "loss_probe", body)
        self.requests += 1

    def status(self, events: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        flagged = [e for e in events if e.get("regression")]
        return {
            "mode": "calibration" if self.expected_gain <= 0.0 else "enforcing", "every_rounds": self.every,
            "requests": self.requests, "results": len(events), "rounds_flagged": len(flagged),
            "contributors_blamed": sum(len(e.get("blamed") or ()) for e in flagged),
            "rollback_marks": self.rollback_marks[-20:], "recent_flagged": [dict(e, singles=None) for e in flagged[-10:]],
        }


def _alignment(c: Mapping[str, Any]) -> float:
    denom = math.sqrt(max(float(c["sq"]), 0.0) * max(1, int(c["nnz"])))
    return float(c["sum"]) / denom if denom > 0.0 else 0.0


def synthetic_probe_answer(body: Mapping[str, Any], payload: bytes | None, *, seed: int, eval_noise: float = 0.02) -> dict[str, Any]:
    """The synthetic reference backend's held-out evaluation, with bisection on a flagged round."""
    import numpy as np

    contribs = [c for c in body.get("contributors") or () if float(c.get("weight", 0.0)) > 0.0]
    if not contribs:
        return {"ok": False, "error": "no contributors"}
    tag = f"{seed}:{body.get('fragment_id')}:{body.get('cls')}:{body.get('version')}:{body.get('merged_digest')}"
    rng = np.random.default_rng(int.from_bytes(hashlib.blake2b(tag.encode(), digest_size=8).digest(), "little"))
    evals = [0]

    def gain(subset: Sequence[Mapping[str, Any]]) -> float:
        """One held-out evaluation of the merge of ``subset`` (weighted mean of the clipped updates)."""
        evals[0] += 1
        w = sum(float(c["weight"]) for c in subset)
        g = sum(float(c["weight"]) * _alignment(c) for c in subset) / w if w > 0 else 0.0
        return float(g + rng.normal(0.0, float(eval_noise)))

    mu = float(body.get("expected_gain") or 0.0)
    g_all = gain(contribs)
    out: dict[str, Any] = {"ok": True, "backend": "synthetic", "gain": g_all, "contributors": len(contribs),
                           "fragment_id": body.get("fragment_id"), "cls": body.get("cls"), "version": body.get("version"),
                           "regression": False, "blamed": [], "identities": [str(c["identity"]) for c in contribs]}
    if mu <= 0.0:
        # Calibration mode: the gain of the round and of each contributor alone, nothing flagged.
        out["singles"] = {str(c["identity"]): gain([c]) for c in contribs}
        out["evaluations"] = evals[0]
        return out
    shortfall = 1.0 - g_all / mu
    out["shortfall"] = shortfall
    if shortfall <= float(body.get("max_shortfall", 0.02)):
        out["evaluations"] = evals[0]
        return out
    out["regression"] = True
    blame_at = mu * (1.0 - float(body.get("blame_shortfall", 0.5)))
    max_sf = float(body.get("max_shortfall", 0.02))
    blamed: list[str] = []

    def descend(subset: list) -> None:
        if len(subset) == 1:
            # Two independent evaluations must both fall short: one noisy evaluation blames nobody.
            if max(gain(subset), gain(subset)) < blame_at:
                blamed.append(str(subset[0]["identity"]))
            return
        half = len(subset) // 2
        for part in (subset[:half], subset[half:]):
            # A part is searched when it, merged alone, falls short of the honest gain.
            if 1.0 - gain(part) / mu > max_sf:
                descend(part)

    descend(sorted(contribs, key=lambda c: str(c["identity"])))
    out["blamed"] = blamed
    out["evaluations"] = evals[0]
    return out
