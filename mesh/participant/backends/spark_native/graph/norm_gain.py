"""fp32 RMSNorm gain vectors (``MESH_NORM_GAIN_FP32=1``; default off).

reports/p2_deepdive_20260913/norm_gains.md: the production model is built
under ``torch.set_default_dtype(torch.bfloat16)``, so every RMSNorm gain is a
bf16 parameter at exactly 1.0 that AdamW (in place, lr 4.5e-4) can never
move (a bf16 change at 1.0 needs >= 1.95e-3). With the switch on, the gain
vectors of ``mesh.participant.backends.spark_native.graph.hybrid.RMSNorm`` (layer pre-norms, ``final_norm``,
``kv_latent_norm``, the BlockAttnRes norms) and ``mesh.participant.backends.spark_native.graph.gdn2._RMSNorm``
are constructed as fp32 parameters -- byte-for-byte the path the fleet has
run for the fp32 GDN2 controls ``dt_bias`` / ``A_log`` since start012: exact
AdamW steps on the fp32 value, the trunk learner reads the parameter as-is
(sub-ulp progress goes into the packet / EF in fp32), the install copies the
bf16 Pub into it, the relay carry conserves the rest. Forward casts the gain
to the activation dtype (``gain_for``), so the fused ``rms_norm`` kernel and
the Triton BlockAttnRes kernels keep their bf16 operand and the flag-off
path is untouched (same dtype: no cast, no extra op).

Not covered here: the external GDN2 backend's ``_fast_impl.o_norm`` (sha-
pinned package) and every other bf16 AdamW tensor (routers, convs, biases,
the embedding) -- those ride the fp32 master lanes
(``MESH_ADAM_FP32_MASTER=1``, mesh/optim/adam_fp32_master.py).

ABI: the export census declares these tensors ``torch.float32`` when the
switch is on, so a new export's ``coverage_sha256`` differs from a bf16-era
one; fragment numels, the bf16 relay Pub, layouts, digests and hydrates are
unchanged. ``apply_export_init`` accepts a bf16-declared gain into an fp32
model parameter (lossless widening, ``is_norm_gain_name``).

Weight decay: ``MESH_NO_DECAY_NORM_GAINS`` (default = the fp32 switch) puts
every 1-D ``*norm.weight`` gain into the AdamW no-decay group next to
``A_log`` / ``dt_bias`` (decay at lr x wd would pull a gain of 1.0 down by
~0.2 per 10k steps at lr 2.2e-4 regardless of gradient).
"""
from __future__ import annotations

import math
import os
from collections.abc import Iterable, Mapping

import torch

NORM_GAIN_FP32_ENV = "MESH_NORM_GAIN_FP32"
NO_DECAY_UNFROZEN_ENV = "MESH_NO_DECAY_UNFROZEN"       # gains + the token embedding
NO_DECAY_NORM_GAINS_ENV = "MESH_NO_DECAY_NORM_GAINS"   # legacy alias of the same switch
ADAM_FP32_MASTER_ENV = "MESH_ADAM_FP32_MASTER"
EMBEDDING_NAME = "embed.weight"


def _on(value: str | None) -> bool:
    return str(value or "").strip().lower() in {"1", "true", "yes", "on"}


def norm_gain_fp32(env: Mapping[str, str] | None = None) -> bool:
    env = os.environ if env is None else env
    return _on(env.get(NORM_GAIN_FP32_ENV))


def norm_gain_dtype(env: Mapping[str, str] | None = None) -> torch.dtype | None:
    """The dtype to construct a gain vector with: fp32 under the switch,
    None (the ambient default dtype, bf16 in the trainer) otherwise."""
    return torch.float32 if norm_gain_fp32(env) else None


def gain_for(weight: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """The gain as a kernel operand in the activation dtype; the parameter
    itself (no op) when the dtypes already agree (the flag-off path)."""
    return weight if weight.dtype == dtype else weight.to(dtype)


def is_norm_gain_name(name: str) -> bool:
    """``layers.N.norm.weight``, ``final_norm.weight``, ``*.kv_latent_norm.
    weight``, ``block_attn_res*.norm.weight``, ``*._fast_impl.o_norm.weight``,
    ``*.g_norm.weight`` -- every 1-D RMSNorm gain the trunk carries."""
    return name.endswith("norm.weight")


def is_token_embedding_name(name: str) -> bool:
    return name == EMBEDDING_NAME or name.endswith("." + EMBEDDING_NAME)


def no_decay_unfrozen(env: Mapping[str, str] | None = None) -> bool:
    """``MESH_NO_DECAY_UNFROZEN`` (legacy alias ``MESH_NO_DECAY_NORM_GAINS``):
    an explicit value wins; unset, it follows EITHER fix switch
    (``MESH_NORM_GAIN_FP32`` or ``MESH_ADAM_FP32_MASTER``). The newly
    trainable unit-scale parameters -- the RMSNorm gains and the token
    embedding's 62% of elements at |v| >= 0.5 -- would otherwise shrink
    ~20% per 10k steps from decay alone (lr x wd every step, regardless of
    gradient)."""
    env = os.environ if env is None else env
    for key in (NO_DECAY_UNFROZEN_ENV, NO_DECAY_NORM_GAINS_ENV):
        raw = env.get(key)
        if raw is not None and str(raw).strip():
            return _on(raw)
    return norm_gain_fp32(env) or _on(env.get(ADAM_FP32_MASTER_ENV))


no_decay_norm_gains = no_decay_unfrozen  # legacy name


def norm_gain_no_decay_ids(named_parameters: Iterable[tuple[str, torch.Tensor]], env: Mapping[str, str] | None = None) -> set[int]:
    """``{id(param)}`` of the trainable parameters to exclude from weight
    decay under ``MESH_NO_DECAY_UNFROZEN``: every 1-D ``*norm.weight`` gain
    and the token embedding (``embed.weight``); empty when the switch is off."""
    if not no_decay_unfrozen(env):
        return set()
    return {
        id(p) for n, p in named_parameters
        if getattr(p, "requires_grad", False)
        and ((p.ndim == 1 and is_norm_gain_name(n)) or (p.ndim == 2 and is_token_embedding_name(n)))
    }


unfrozen_no_decay_ids = norm_gain_no_decay_ids


def is_logit_scale_name(name: str) -> bool:
    """The tied head's fp32 output scalar ``final_norm.logit_scale_log`` (WP3)."""
    return name.endswith(".logit_scale_log")


def logit_scale_no_decay_ids(named_parameters: Iterable[tuple[str, torch.Tensor]]) -> set[int]:
    """``{id(param)}`` of the output-scalar parameter: never weight-decayed
    (a decayed log-scale drifts toward temperature 1 regardless of gradient),
    independent of the MESH_NO_DECAY_* switches."""
    return {id(p) for n, p in named_parameters if getattr(p, "requires_grad", False) and is_logit_scale_name(n)}


# Logit-scale control (reports/theta_plan/theta_gradnorm_diag.md: Adam drift took
# exp(logit_scale_log) 1.66 -> 12.9 on theta and the tied head gradient grew with it).
# All three unset = the historical learnable scalar, byte-identical.
LOGIT_SCALE_LR_MULT_ENV = "MESH_LOGIT_SCALE_LR_MULT"   # AdamW LR multiplier for the scalar only (default 1.0)
LOGIT_SCALE_MAX_ENV = "MESH_LOGIT_SCALE_MAX"           # max exp(logit_scale_log) (unset = no bound)
LOGIT_SCALE_FREEZE_ENV = "MESH_LOGIT_SCALE_FREEZE"     # 1 = held at its init value: no grad, no optimizer state
LOGIT_SCALE_ENV_KEYS = (LOGIT_SCALE_LR_MULT_ENV, LOGIT_SCALE_MAX_ENV, LOGIT_SCALE_FREEZE_ENV)


class LogitScaleControl:
    """The three logit-scale knobs, parsed and validated together.

    * ``lr_mult``: the scalar's AdamW group LR = scheduled LR x lr_mult (its own
      optimizer group; 1.0 keeps it in the shared no-decay group).
    * ``max_scale``: the output scale is bounded at ``max_scale``. The forward reads
      ``exp(min(logit_scale_log, log(max_scale)))`` (so a trunk install, a resume or an
      export-init that writes a larger value can never raise the scale the loss sees),
      and the trainer clamps the parameter itself after every optimizer step.
    * ``freeze``: ``requires_grad=False`` at the init value (MESH_INIT_OUTPUT_SCALE):
      no gradient, no optimizer state; the scalar still rides the trunk ``avg`` class so
      every box and the relay export carry the same (constant) value.

    ``freeze`` excludes the other two (a frozen scalar has no LR and cannot move)."""

    __slots__ = ("lr_mult", "max_scale", "freeze")

    def __init__(self, *, lr_mult: float = 1.0, max_scale: float | None = None, freeze: bool = False) -> None:
        lr_mult = float(lr_mult)
        if not math.isfinite(lr_mult) or lr_mult <= 0.0:
            raise ValueError(f"{LOGIT_SCALE_LR_MULT_ENV} must be finite and > 0 (use {LOGIT_SCALE_FREEZE_ENV}=1 to hold it)")
        if max_scale is not None:
            max_scale = float(max_scale)
            if not math.isfinite(max_scale) or max_scale <= 0.0:
                raise ValueError(f"{LOGIT_SCALE_MAX_ENV} must be finite and > 0")
        freeze = bool(freeze)
        if freeze and (lr_mult != 1.0 or max_scale is not None):
            raise ValueError(
                f"{LOGIT_SCALE_FREEZE_ENV}=1 excludes {LOGIT_SCALE_LR_MULT_ENV} / {LOGIT_SCALE_MAX_ENV} "
                "(a frozen scalar has no LR and cannot move)")
        self.lr_mult = lr_mult
        self.max_scale = max_scale
        self.freeze = freeze

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> "LogitScaleControl":
        env = os.environ if env is None else env
        raw_mult = str(env.get(LOGIT_SCALE_LR_MULT_ENV, "") or "").strip()
        raw_max = str(env.get(LOGIT_SCALE_MAX_ENV, "") or "").strip()
        raw_freeze = str(env.get(LOGIT_SCALE_FREEZE_ENV, "") or "").strip()
        if raw_freeze not in {"", "0", "1"}:
            raise ValueError(f"{LOGIT_SCALE_FREEZE_ENV} must be 0 or 1, got {raw_freeze!r}")
        try:
            lr_mult = float(raw_mult) if raw_mult else 1.0
            max_scale = float(raw_max) if raw_max else None
        except ValueError as exc:
            raise ValueError(f"{LOGIT_SCALE_LR_MULT_ENV} / {LOGIT_SCALE_MAX_ENV} must be numbers") from exc
        return cls(lr_mult=lr_mult, max_scale=max_scale, freeze=raw_freeze == "1")

    @property
    def active(self) -> bool:
        return self.lr_mult != 1.0 or self.max_scale is not None or self.freeze

    @property
    def log_max(self) -> float | None:
        return None if self.max_scale is None else math.log(self.max_scale)

    def summary(self) -> dict:
        return {"lr_mult": self.lr_mult, "max_scale": self.max_scale, "freeze": self.freeze}


@torch.no_grad()
def clamp_logit_scale_(named_parameters: Iterable[tuple[str, torch.Tensor]], log_max: float | None,
                       extra: Iterable[torch.Tensor] = ()) -> list[torch.Tensor]:
    """Clamp every ``*.logit_scale_log`` parameter (and ``extra``: its fp32 master,
    should one exist) to ``<= log_max`` in place; no host sync. Returns the
    parameters it touched (empty when there is no bound)."""
    if log_max is None:
        return []
    touched = [p for n, p in named_parameters if is_logit_scale_name(n)]
    for t in [*touched, *extra]:
        t.clamp_(max=float(log_max))
    return touched


# Readers of a saved model (relay exports, bench lanes, export verification, the
# GGUF converter, the standalone checkpoint eval). The trunk export carries the RAW
# parameter byte-exact (bf16 wire rounding and the avg-class outer momentum can put
# it above the bound: log 3 -> 1.1016 = 3.009), so the bound travels as metadata
# (export inference_policy[LOGIT_SCALE_MAX_POLICY_KEY]) and every reader applies it.
LOGIT_SCALE_MAX_POLICY_KEY = "logit_scale_max"


def resolve_logit_scale_bound(recorded, env_max: float | None, *, source: str) -> float | None:
    """The bound a reader must apply: the ``recorded`` one (None = the save sealed
    none). A reader whose own MESH_LOGIT_SCALE_MAX (``env_max``) is set must agree
    exactly -- a save without a bound read under one, or a different bound, is
    refused (it would silently change the scale the model was trained to read)."""
    if recorded is not None:
        recorded = LogitScaleControl(max_scale=recorded).max_scale   # finite, > 0
    if env_max is not None and env_max != recorded:
        raise ValueError(
            f"{LOGIT_SCALE_MAX_ENV}={env_max} disagrees with {source} "
            f"({'no bound' if recorded is None else f'{LOGIT_SCALE_MAX_POLICY_KEY}={recorded}'}); refusing")
    return recorded


def apply_logit_scale_bound(model, recorded, *, source: str, install: bool = True) -> float | None:
    """Reconcile a loaded ``MeshModel`` with the bound its save records: the model's
    construction-time bound (the reader's env) must agree (``resolve_logit_scale_bound``);
    an unset one takes the recorded bound, so the forward reads
    ``exp(min(logit_scale_log, log max))`` exactly like the fleet. Idempotent;
    ``install=False`` validates only (the model is left untouched)."""
    has_scalar = getattr(getattr(model, "final_norm", None), "logit_scale_log", None) is not None
    bound = resolve_logit_scale_bound(recorded, getattr(model, "_logit_scale_max", None), source=source)
    if bound is not None:
        if not has_scalar:
            raise ValueError(f"{source} records {LOGIT_SCALE_MAX_POLICY_KEY}={bound} but the model has no "
                             "learnable logit scale")
        if not install:
            return bound
        model._logit_scale_max = bound
        model._logit_scale_log_max = math.log(bound)
    return bound
