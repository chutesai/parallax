"""Layer 3 held-out loss probe, O(log K) contributor bisect, and rollback (COORDINATOR_DIRECTION.md).

Designed for one trusted reference DGX Spark (with exact CPU-vs-Spark cost
analysis at `fine3_p20_e96_k10_f7168`):
  1. Before committing a round's merged delta (or asynchronously right after),
     run ONE held-out validation forward pass on the reference host (`loss_after`
     vs `loss_before`).
  2. If `loss_after <= loss_before + max_regression`: round is CLEAN (cost: 1
     forward pass!).
  3. If `loss_after > loss_before + max_regression`: run binary bisect over the
     round's contributor list (`O(log2 K)` forward passes per bad contributor)
     to isolate the offending contributor(s), exclude them, and roll back to
     the clean re-merged update.
"""
from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Sequence


@dataclass(frozen=True)
class LossProbeSpec:
    """Exact specification of the Layer 3 held-out loss probe at merge."""

    shape_id: str
    total_params: int
    active_params_per_token: int
    weights_bf16_gib: float
    weights_packed_2bit_gib: float
    eval_activations_gib: float
    validation_batch_seqs: int
    seq_len: int
    validation_tokens: int
    validation_shard_policy: str
    fragments_evaluated: str
    max_regression_nats: float
    cpu_small_host_feasible: bool
    cpu_64c_256gib_bisect_feasible: bool
    reference_host: str
    before_after_protocol: str

    @classmethod
    def launch_shape_default(cls) -> "LossProbeSpec":
        """What the probe evaluates at the launch shape `fine3_p20_e96_k10_f7168`.

        Parameter count: routed ternary experts 20 layers x 96 experts x 2 matrices x 2048 x 7168
        = 56.37 billion, plus about 2.4 billion of adapters, trunk, embedding and shared experts:
        about 58.8 billion (117.6 GiB as 16-bit floats).
        """
        return cls(
            shape_id="fine3_p20_e96_k10_f7168",
            total_params=58_780_000_000,
            active_params_per_token=7_260_000_000,
            weights_bf16_gib=117.6,
            weights_packed_2bit_gib=22.085,
            eval_activations_gib=4.0,
            validation_batch_seqs=16,
            seq_len=4096,
            validation_tokens=16 * 4096,
            validation_shard_policy=(
                "A held-out validation set that the data authority never issues as training grants, "
                "known only to the trusted reference machine; the batch of 16 sequences is drawn from it "
                "by a keyed hash of the round number, so learners cannot predict or fit it."
            ),
            fragments_evaluated=(
                "The whole model with every trunk fragment at its latest published version: one probe "
                "per round period covers all fragments published in it. Expert adapter folds are not "
                "covered by this probe."
            ),
            max_regression_nats=0.02,
            cpu_small_host_feasible=False,
            cpu_64c_256gib_bisect_feasible=False,
            reference_host="one trusted machine of learner class (DGX Spark), evaluation only",
            before_after_protocol=(
                "Keep the mean cross-entropy (nats per token, 64-bit) of the previous clean state on this "
                "round's batch as loss_before: one forward pass. Apply the round's published fragment "
                "versions and evaluate the same batch: loss_after, one forward pass. The comparison is "
                "paired (same tokens), so token sampling noise cancels. If loss_after exceeds loss_before "
                "by more than the sealed threshold: binary search over the fragments published in the "
                "round, then over the contributors of the offending fragment by re-merging subsets from "
                "the round ledger; strike and forfeit the escrow of the contributors whose removal clears "
                "the regression, and emit a rollback plan. The threshold is NOT calibrated on real rounds."
            ),
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class BisectResult:
    regression_detected: bool
    loss_before: float
    loss_after_full: float
    loss_after_clean: float
    forward_passes: int
    clean_identities: tuple[str, ...]
    blamed_identities: tuple[str, ...]
    rolled_back: bool
    details: dict[str, Any] = field(default_factory=dict)


class LossProbeBisector:
    """Per-round held-out loss probe with O(log K) binary bisect and rollback."""

    def __init__(self, *, max_regression: float = 0.02, max_bisect_suspects: int = 8) -> None:
        self.max_regression = float(max_regression)
        self.max_bisect_suspects = max(1, int(max_bisect_suspects))

    def probe_and_bisect(
        self,
        *,
        identities: Sequence[str],
        loss_before: float,
        eval_subset_loss: Callable[[Sequence[str]], float],
    ) -> BisectResult:
        """Probe full cohort; on regression, binary-bisect to isolate culprit(s)."""
        ids = list(identities)
        if not ids:
            return BisectResult(
                regression_detected=False,
                loss_before=float(loss_before),
                loss_after_full=float(loss_before),
                loss_after_clean=float(loss_before),
                forward_passes=0,
                clean_identities=(),
                blamed_identities=(),
                rolled_back=False,
            )

        passes = 1
        loss_full = float(eval_subset_loss(ids))
        threshold = float(loss_before) + self.max_regression
        if math.isfinite(loss_full) and loss_full <= threshold:
            return BisectResult(
                regression_detected=False,
                loss_before=float(loss_before),
                loss_after_full=loss_full,
                loss_after_clean=loss_full,
                forward_passes=passes,
                clean_identities=tuple(ids),
                blamed_identities=(),
                rolled_back=False,
            )

        # Regression detected! Binary bisect to isolate bad subset(s).
        blamed: list[str] = []
        remaining = list(ids)

        def _is_bad(subset: list[str]) -> bool:
            nonlocal passes
            if not subset:
                return False
            passes += 1
            lv = float(eval_subset_loss(subset))
            return (not math.isfinite(lv)) or (lv > threshold)

        def _find_one_culprit(cands: list[str]) -> str | None:
            lo_list = list(cands)
            while len(lo_list) > 1:
                mid = len(lo_list) // 2
                left = lo_list[:mid]
                right = lo_list[mid:]
                if _is_bad(left):
                    lo_list = left
                elif _is_bad(right):
                    lo_list = right
                else:
                    # Neither half alone exceeds threshold (e.g. distributed subtle poison):
                    # split cannot isolate a single actor -> stop
                    return None
            return lo_list[0] if lo_list else None

        for _ in range(self.max_bisect_suspects):
            culprit = _find_one_culprit(remaining)
            if culprit is None:
                break
            blamed.append(culprit)
            remaining = [x for x in remaining if x != culprit]
            if not remaining:
                break
            passes += 1
            loss_clean = float(eval_subset_loss(remaining))
            if math.isfinite(loss_clean) and loss_clean <= threshold:
                return BisectResult(
                    regression_detected=True,
                    loss_before=float(loss_before),
                    loss_after_full=loss_full,
                    loss_after_clean=loss_clean,
                    forward_passes=passes,
                    clean_identities=tuple(remaining),
                    blamed_identities=tuple(blamed),
                    rolled_back=True,
                )

        # Fallback: full round rollback to pre-round state
        final_loss = float(loss_before) if not remaining else float(eval_subset_loss(remaining))
        if remaining:
            passes += 1
        rolled_full = (not math.isfinite(final_loss)) or (final_loss > threshold)
        return BisectResult(
            regression_detected=True,
            loss_before=float(loss_before),
            loss_after_full=loss_full,
            loss_after_clean=float(loss_before) if rolled_full else final_loss,
            forward_passes=passes,
            clean_identities=() if rolled_full else tuple(remaining),
            blamed_identities=tuple(blamed),
            rolled_back=True,
            details={"full_round_rollback": rolled_full},
        )


# Measured on the two reference machines at the launch shape `fine3_p20_e96_k10_f7168`
# (unpublished engineering notes, item 2, harness commit e48ed5a5f: ten-minute run, `--accum-rows 16`,
# 16 rows x 4,096 tokens = 65,536 tokens per update). Per-phase medians, spark-0 / spark-1.
MEASURED_TOKENS_PER_UPDATE = 16 * 4096
MEASURED_FORWARD_S_PER_UPDATE = (10.39, 10.14)
MEASURED_BACKWARD_S_PER_UPDATE = (21.91, 21.67)
MEASURED_TRAIN_TOKENS_PER_S = (1680.5, 1631.5)
MEASUREMENT_SOURCE = "unpublished engineering notes item 2 (harness e48ed5a5f), fine3_p20_e96_k10_f7168, --accum-rows 16"


def launch_shape_loss_probe_cost(
    *,
    val_tokens: int = MEASURED_TOKENS_PER_UPDATE,
    cohort_size: int = 256,
    fragments: int = 24,
    round_period_s: float = 0.0,
    total_params: float = 58.78e9,
    weights_bf16_gib: float = 117.6,
    small_cpu_host_ram_gib: float = 64.0,
) -> dict[str, Any]:
    """Cost of the layer 3 probe on ONE reference machine of learner class, at the launch shape.

    The forward time is not modelled: it is the forward phase the two reference machines measured
    while training this shape, scaled linearly in tokens when `val_tokens` differs from the
    measured 65,536 (the default needs no scaling). A training forward keeps activations for the
    backward pass, so an evaluation forward on the same tokens is not slower: the figure is an
    upper bound for evaluation on that machine. Nothing here was measured as a standalone
    evaluation pass, and the cost of re-merging a subset of contributors for a bisection step is
    NOT included (unmeasured).

    A CPU-only trusted host cannot run it: the model has about 58.8 billion parameters, 117.6 GiB
    as 16-bit floats, which does not fit a syncer or validator host, and those hosts have no
    kernels for the packed ternary experts. The design is for the one reference machine.
    """
    scale = float(val_tokens) / float(MEASURED_TOKENS_PER_UPDATE)
    fwd_lo = min(MEASURED_FORWARD_S_PER_UPDATE) * scale
    fwd_hi = max(MEASURED_FORWARD_S_PER_UPDATE) * scale
    frag_depth = int(math.ceil(math.log2(max(2, int(fragments)))))
    ident_depth = int(math.ceil(math.log2(max(2, int(cohort_size)))))
    # One probe after the round. On regression: find the fragment (binary search, one probe per
    # step), then the contributor inside it (two probes per step in the worst case: left half,
    # then right half), then one probe to confirm the cleaned round.
    bisect_best = frag_depth + ident_depth + 1
    bisect_worst = frag_depth + 2 * ident_depth + 1
    out: dict[str, Any] = {
        "shape_id": "fine3_p20_e96_k10_f7168",
        "source": MEASUREMENT_SOURCE,
        "kind": "derived from a measured training forward phase; no standalone evaluation pass was measured",
        "val_tokens": int(val_tokens),
        "scaled_from_measured_tokens": int(MEASURED_TOKENS_PER_UPDATE),
        "linear_token_scaling_applied": bool(abs(scale - 1.0) > 1e-12),
        "forward_s_per_probe": [round(fwd_lo, 2), round(fwd_hi, 2)],
        "normal_round_forward_passes": 1,
        "bisect_fragments": int(fragments),
        "bisect_cohort_size": int(cohort_size),
        "bisect_forward_passes_best": bisect_best,
        "bisect_forward_passes_worst": bisect_worst,
        "bisect_forward_s_worst": round(fwd_hi * bisect_worst, 1),
        "bisect_excludes": "re-merging each subset of contributors on the trusted home (unmeasured)",
        "total_params_billions": round(float(total_params) / 1e9, 2),
        "weights_bf16_gib": round(float(weights_bf16_gib), 1),
        "cpu_only_trusted_host_feasible": bool(float(weights_bf16_gib) < float(small_cpu_host_ram_gib)),
        "cpu_only_trusted_host_reason": (
            f"{weights_bf16_gib:.1f} GiB of 16-bit weights against a {small_cpu_host_ram_gib:.0f} GiB host, "
            "and no CPU kernels for the packed ternary experts"
        ),
        "reference_machine": "one machine of learner class (DGX Spark), evaluation only",
    }
    if round_period_s > 0.0:
        out["round_period_s"] = float(round_period_s)
        out["reference_machine_share_normal_round"] = round(fwd_hi / float(round_period_s), 4)
    return out


class LossProbeReferenceStub:
    """Caller-wired reference-machine stub for Layer 3 held-out loss probe + bisect.

    Holds a caller-supplied `eval_subset_loss(identities) -> float` callback
    (e.g. RPC to the reference DGX Spark or local small-shape PyTorch hook),
    caches `last_clean_loss` so steady-state rounds cost 1 forward pass,
    invokes `LossProbeBisector`, and tracks measured wall-clock latency and cost.
    """

    def __init__(
        self,
        *,
        max_regression: float = 0.02,
        eval_subset_loss: Callable[[Sequence[str]], float] | None = None,
        max_bisect_suspects: int = 8,
        initial_clean_loss: float | None = None,
        spec: LossProbeSpec | None = None,
    ) -> None:
        self.bisector = LossProbeBisector(
            max_regression=max_regression,
            max_bisect_suspects=max_bisect_suspects,
        )
        self.eval_subset_loss = eval_subset_loss
        self.spec = spec or LossProbeSpec.launch_shape_default()
        self.last_clean_loss: float | None = (
            float(initial_clean_loss) if initial_clean_loss is not None else None
        )
        self.probes_run: int = 0
        self.regressions_detected: int = 0
        self.total_forward_passes: int = 0
        self.last_probe_s: float = 0.0
        self.total_probe_s: float = 0.0
        self.last_result: BisectResult | None = None

    @property
    def mean_probe_s(self) -> float:
        return (self.total_probe_s / self.probes_run) if self.probes_run > 0 else 0.0

    def metrics_dict(self) -> dict[str, Any]:
        return {
            "probes_run": int(self.probes_run),
            "regressions_detected": int(self.regressions_detected),
            "total_forward_passes": int(self.total_forward_passes),
            "last_probe_s": round(float(self.last_probe_s), 6),
            "total_probe_s": round(float(self.total_probe_s), 6),
            "mean_probe_s": round(float(self.mean_probe_s), 6),
            "last_clean_loss": self.last_clean_loss,
            "shape_id": self.spec.shape_id,
        }

    def probe_round(
        self,
        *,
        identities: Sequence[str],
        loss_before: float | None = None,
    ) -> BisectResult | None:
        if self.eval_subset_loss is None:
            return None
        t0 = time.perf_counter()
        if loss_before is None:
            if self.last_clean_loss is None:
                # Cold start: measure baseline loss on empty delta once
                self.last_clean_loss = float(self.eval_subset_loss(()))
            base_loss = float(self.last_clean_loss)
        else:
            base_loss = float(loss_before)
        res = self.bisector.probe_and_bisect(
            identities=identities,
            loss_before=base_loss,
            eval_subset_loss=self.eval_subset_loss,
        )
        dt = max(0.0, time.perf_counter() - t0)
        self.last_probe_s = dt
        self.total_probe_s += dt
        self.probes_run += 1
        self.total_forward_passes += int(res.forward_passes)
        self.last_result = res
        if res.regression_detected:
            self.regressions_detected += 1
            if math.isfinite(res.loss_after_clean):
                self.last_clean_loss = float(res.loss_after_clean)
        elif math.isfinite(res.loss_after_full):
            self.last_clean_loss = float(res.loss_after_full)
        return res
