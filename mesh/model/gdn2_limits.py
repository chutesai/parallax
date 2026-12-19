"""Sealed GDN2 erase ceiling and forget-gate floor.

Kappa (``parallax_trackh_8b_1b_gemmsat_v2``, NVIDIA GatedDeltaNet-2 at
85277539013f) leaves ``GDN2_BETA_MAX`` unset and ``allow_neg_eigval`` false,
so the erase gate stays in (0, 1), and leaves ``GDN2_GATE_MIN_DECAY`` unset,
so ``softplus(f + dt_bias)`` has no additive floor. Those two are already
read by the pinned Python layer (``lit_gpt/gdn2.py``) on every forward.
``MESH_GDN2_BETA_MAX`` / ``MESH_GDN2_MIN_DECAY`` are applied only when the
trainer builds a config without a saved stamp (``make_local_parallax_config``),
including pack-free joins.
The shared payload also carries ``gdn2_onorm_eps`` and
``gdn2_onorm_rms_floor`` (legacy defaults 1e-6 / 0.0). A resume
(``--init-training-checkpoint``, including join-pack boot) restores all four
controls; a missing legacy field is the historical 1.0 / 0.0, and an
ambient ``MESH_GDN2_*`` that disagrees is refused. The fast path publishes a
non-default pair into the env names the pinned layer already reads, once
per process. The mesh model re-checks those two strings once per forward,
in eager code that runs before a compiled callable is traced, retraced, or
replayed from a CUDA graph.

Not exposed here (literals in the pinned module or the Triton kernel, not
constructor arguments): ``A_log`` init ``uniform_(1, 16)``, the dt window
``log(0.001)``..``log(0.1)`` with ``clamp(min=1e-4)``, the in-kernel
``exp2`` clamp at 110, and ``chunk_gdn2``'s ``lower_bound`` (the layer call
does not pass it).
"""

from __future__ import annotations

import io
import json
import math
import os
import pickle
from collections.abc import Mapping, MutableMapping, Sequence
from dataclasses import replace
from pathlib import Path

BETA_MAX_ENV = "MESH_GDN2_BETA_MAX"
MIN_DECAY_ENV = "MESH_GDN2_MIN_DECAY"
GDN2_CONFIG_FIELDS = (
    "gdn2_beta_max", "gdn2_min_decay", "gdn2_onorm_eps", "gdn2_onorm_rms_floor",
)
RECURRENT_FIELDS = (
    "recurrent_backend", "eda_erase_rank", "eda_decay_rank", "eda_gate_lower",
    "eda_onorm_eps", "eda_scale_mode", "eda_kernel_backend",
)
GDN2_CONFIG_FIELDS += RECURRENT_FIELDS + ("pinned_swa_windows",)


def recurrent_payload(cfg=None):
    """EDA semantic stamp. Omitted for GDN2 to preserve legacy transport bytes."""
    if cfg is None:
        return {}
    if not isinstance(cfg, Mapping) and getattr(cfg, "recurrent_backend", "gdn2") == "gdn2":
        return {}
    block = saved_gdn2_fields(cfg) if isinstance(cfg, Mapping) else {key: getattr(cfg, key) for key in RECURRENT_FIELDS}
    backend = block.get("recurrent_backend", "gdn2")
    if backend not in ("gdn2", "eda"):
        raise ValueError("invalid saved recurrent_backend")
    if backend == "gdn2":
        return {}
    defaults = dict(recurrent_backend="eda", eda_erase_rank=16, eda_decay_rank=None,
                    eda_gate_lower=-5.0, eda_onorm_eps=1e-6, eda_scale_mode="dk^-0.5",
                    eda_kernel_backend="auto")
    return {key: block.get(key, value) for key, value in defaults.items()}


def recurrent_inference_payload(cfg=None):
    """Model semantics, excluding the training kernel execution pin.

    Keep recurrent_payload intact for training seals, resumes and joins.
    """
    return {key: value for key, value in recurrent_payload(cfg).items()
            if key != "eda_kernel_backend"}


def assert_recurrent_backend_env(cfg, env=None, *, check_kernel=True):
    source = os.environ if env is None else env
    saved = cfg.get("recurrent_backend", "gdn2") if isinstance(cfg, Mapping) else cfg.recurrent_backend
    requested = source.get("MESH_RECURRENT_BACKEND")
    if requested is not None and requested not in ("gdn2", "eda"):
        raise ValueError("MESH_RECURRENT_BACKEND must be gdn2 or eda")
    requested_kernel = source.get("MESH_EDA_KERNEL_BACKEND")
    if check_kernel and saved == "eda" and requested_kernel is not None:
        saved_kernel = cfg.get("eda_kernel_backend", "auto") if isinstance(cfg, Mapping) else cfg.eda_kernel_backend
        if requested_kernel != saved_kernel:
            raise RuntimeError("MESH_EDA_KERNEL_BACKEND disagrees with saved eda_kernel_backend")
    if requested is not None and requested != saved:
        raise RuntimeError(f"MESH_RECURRENT_BACKEND={requested} disagrees with saved recurrent_backend={saved}")


def apply_saved_recurrent(cfg, saved, env=None):
    block = saved_gdn2_fields(saved)
    backend = block.get("recurrent_backend", "gdn2")
    assert_recurrent_backend_env(block, env)
    if cfg.recurrent_backend == "eda" and backend == "gdn2":
        raise RuntimeError("refusing GDN2 checkpoint into EDA config; start a new generation")
    values = recurrent_payload(block) or {"recurrent_backend": "gdn2"}
    return cfg if all(getattr(cfg, key) == value for key, value in values.items()) else replace(cfg, **values)


PINNED_BETA_ENV = "GDN2_BETA_MAX"
PINNED_MIN_DECAY_ENV = "GDN2_GATE_MIN_DECAY"

# Historical kappa forward: no erase scale, no softplus floor.
KAPPA_GDN2_BETA_MAX = 1.0
KAPPA_GDN2_MIN_DECAY = 0.0

# allow_neg_eigval multiplies the erase gate by 2. Above that the pinned
# comment treats the update as no longer strictly contractive.
BETA_MAX_HI = 2.0
# The pinned dt init window is [0.001, 0.1]. A floor above 1 is not a
# small dt floor on that window.
MIN_DECAY_HI = 1.0

_PINNED_ENV_KEYS = (PINNED_BETA_ENV, PINNED_MIN_DECAY_ENV)

# First fast-layer construction wins. Later layers and the model-build check
# refuse a different pair or an env that no longer implements this one.
_RECORDED_LIMITS: tuple[float, float] | None = None
# Exact ``os.environ.get`` strings after that first publish. The forward
# guard compares these; it does not re-parse. ``None`` is a missing key.
_RECORDED_PINNED_RAW: tuple[str | None, str | None] | None = None

# Resume prefers this sibling. The checkpoint body is still authoritative
# when the sidecar and a matching JOIN_LATEST are absent, at any file size.
LIMITS_SIDECAR_SUFFIX = ".gdn2_limits.json"
_RESUME_ENV_FLAGS = ("MESH_LEARNER_JOIN", "MESH_OWNER_PROMOTE", "MESH_JOIN_ANY_STEP")


def _parse_env_float(raw: str, key: str) -> float:
    text = str(raw).strip()
    if not text:
        raise ValueError(f"{key} must be a finite float, got {raw!r}")
    try:
        value = float(text)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{key} must be a finite float, got {raw!r}") from exc
    if not math.isfinite(value):
        raise ValueError(f"{key} must be a finite float, got {raw!r}")
    return value


def validate_gdn2_limits(beta_max: float, min_decay: float) -> tuple[float, float]:
    """Refuse non-finite or out-of-range limits. Return plain floats."""
    try:
        beta = float(beta_max)
        decay = float(min_decay)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"{BETA_MAX_ENV} and {MIN_DECAY_ENV} must be finite floats, "
            f"got beta_max={beta_max!r} min_decay={min_decay!r}"
        ) from exc
    if not math.isfinite(beta) or not (0.0 < beta <= BETA_MAX_HI):
        raise ValueError(
            f"{BETA_MAX_ENV} must be in (0, {BETA_MAX_HI:g}] "
            f"(kappa erase ceiling is {KAPPA_GDN2_BETA_MAX:g}; "
            f"{BETA_MAX_HI:g} matches allow_neg_eigval), got {beta_max!r}"
        )
    if not math.isfinite(decay) or not (0.0 <= decay <= MIN_DECAY_HI):
        raise ValueError(
            f"{MIN_DECAY_ENV} must be in [0, {MIN_DECAY_HI:g}] "
            f"(additive floor on softplus(f + dt_bias); kappa is "
            f"{KAPPA_GDN2_MIN_DECAY:g}), got {min_decay!r}"
        )
    return beta, decay


def _still_kappa(value: float, kappa: float) -> bool:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return False
    return math.isfinite(number) and number == kappa


def gdn2_limits_from_env(
    beta_max: float = KAPPA_GDN2_BETA_MAX,
    min_decay: float = KAPPA_GDN2_MIN_DECAY,
    env: Mapping[str, str] | None = None,
) -> tuple[float, float]:
    """Apply ``MESH_GDN2_*`` only while the field is still the kappa default.

    Call this for a config that was just built for a new training run. An
    explicit non-default already on that config is left alone, then
    validated. Do not call it while loading a saved config: an omitted field
    and an explicit historical 1.0 / 0.0 are the same value.
    """
    source = os.environ if env is None else env
    if BETA_MAX_ENV in source and _still_kappa(beta_max, KAPPA_GDN2_BETA_MAX):
        beta_max = _parse_env_float(source[BETA_MAX_ENV], BETA_MAX_ENV)
    if MIN_DECAY_ENV in source and _still_kappa(min_decay, KAPPA_GDN2_MIN_DECAY):
        min_decay = _parse_env_float(source[MIN_DECAY_ENV], MIN_DECAY_ENV)
    return validate_gdn2_limits(beta_max, min_decay)


def resolve_training_gdn2_limits(cfg, env: Mapping[str, str] | None = None):
    """Overlay ``MESH_GDN2_*`` onto a config just built for a new training run."""
    from mesh.model.gdn2_onorm import resolve_training_onorm

    source = os.environ if env is None else env
    backend = source.get("MESH_RECURRENT_BACKEND", cfg.recurrent_backend)
    cfg = replace(cfg, recurrent_backend=backend) if backend != cfg.recurrent_backend else cfg
    if backend == "eda":
        kernel = source.get("MESH_EDA_KERNEL_BACKEND", cfg.eda_kernel_backend)
        return replace(cfg, eda_kernel_backend=kernel) if kernel != cfg.eda_kernel_backend else cfg
    cfg = resolve_training_onorm(cfg, env)
    beta, decay = gdn2_limits_from_env(cfg.gdn2_beta_max, cfg.gdn2_min_decay, env)
    if beta == cfg.gdn2_beta_max and decay == cfg.gdn2_min_decay:
        return cfg
    return replace(cfg, gdn2_beta_max=beta, gdn2_min_decay=decay)


def pinned_gdn2_limit_env(beta_max: float, min_decay: float) -> dict[str, str]:
    """Env updates the pinned layer already honors.

    Kappa defaults are omitted. A missing or zero ``GDN2_BETA_MAX`` means
    "do not scale" (``allow_neg_eigval`` false). Publishing ``1`` takes the
    ``b * beta_max`` branch. A missing or zero ``GDN2_GATE_MIN_DECAY`` both
    leave the in-kernel gate on (``_gate_eps == 0``).
    """
    beta, decay = validate_gdn2_limits(beta_max, min_decay)
    out: dict[str, str] = {}
    if beta != KAPPA_GDN2_BETA_MAX:
        out[PINNED_BETA_ENV] = format(beta, ".16g")
    if decay != KAPPA_GDN2_MIN_DECAY:
        out[PINNED_MIN_DECAY_ENV] = format(decay, ".16g")
    return out


def _parse_pinned_raw(raw: object, *, key: str | None = None) -> float:
    """Pinned forward parser: ``float(os.environ.get(key, "0") or 0)``.

    The missing-key default ``"0"`` is applied by the caller. An empty
    string is falsy and becomes 0. A whitespace-only value is truthy, and
    ``float("   ")`` raises — the same exception the pinned layer raises
    on the first forward.
    """
    try:
        return float(raw or 0)
    except (TypeError, ValueError) as exc:
        label = key or "pinned GDN2 limit"
        raise ValueError(
            f"{label}={raw!r} is not a float "
            "(the pinned layer evaluates float(raw or 0))"
        ) from exc


def _reject_unparseable_pinned_values(env: Mapping[str, str]) -> None:
    """Refuse a pinned value the NVIDIA forward cannot parse.

    Construction must fail here. Treating whitespace as inactive leaves
    the string in place, and the pinned forward then crashes on it.
    """
    for key in _PINNED_ENV_KEYS:
        if key not in env:
            continue
        _parse_pinned_raw(env[key], key=key)


def _pinned_value_active(key: str, env: Mapping[str, str]) -> bool:
    """True when ``env[key]`` would change the pinned forward versus unset.

    The layer treats a missing key, an empty string, and ``0`` as off
    (``float(raw or 0)`` is 0, and the scale / floor branch stays off).
    ``GDN2_BETA_MAX=1`` is on: it takes the scale branch. Whitespace-only
    and other non-floats raise, matching ``float(raw or 0)``.
    """
    if key not in env:
        return False
    value = _parse_pinned_raw(env[key], key=key)
    if not math.isfinite(value):
        return True
    if key == PINNED_BETA_ENV:
        return value > 0.0
    return value != 0.0


def _published_value_matches(raw: str | None, expected: str, *, key: str | None = None) -> bool:
    if raw is None:
        return False
    got = _parse_pinned_raw(raw, key=key)
    return math.isfinite(got) and got == float(expected)


def _env_implements(beta: float, decay: float, env: Mapping[str, str]) -> bool:
    spec = pinned_gdn2_limit_env(beta, decay)
    for key in _PINNED_ENV_KEYS:
        if key in spec:
            if not _published_value_matches(env.get(key), spec[key], key=key):
                return False
        elif _pinned_value_active(key, env):
            return False
    return True


def _format_pair(pair: tuple[float, float]) -> str:
    return f"{pair[0]:g}/{pair[1]:g}"


def _drift_message(pair: tuple[float, float], env: Mapping[str, str]) -> str:
    return (
        "GDN2 pinned env drifted from the process limit pair "
        f"{_format_pair(pair)}: {PINNED_BETA_ENV}={env.get(PINNED_BETA_ENV)!r} "
        f"{PINNED_MIN_DECAY_ENV}={env.get(PINNED_MIN_DECAY_ENV)!r}."
    )


def reset_process_gdn2_limits() -> None:
    """Drop the process limit pair. Test isolation only."""
    global _RECORDED_LIMITS, _RECORDED_PINNED_RAW
    _RECORDED_LIMITS = None
    _RECORDED_PINNED_RAW = None


def _remember(pair: tuple[float, float]) -> None:
    global _RECORDED_LIMITS
    _RECORDED_LIMITS = pair


def _remember_pinned_raw(env: Mapping[str, str]) -> None:
    """Record the two strings ``os.environ.get`` returns after publish."""
    global _RECORDED_PINNED_RAW
    _RECORDED_PINNED_RAW = (env.get(PINNED_BETA_ENV), env.get(PINNED_MIN_DECAY_ENV))


def _align_pinned_env(
    target: MutableMapping[str, str], beta: float, decay: float
) -> dict[str, str]:
    """Publish ``spec`` or refuse. Never delete an inherited pinned key.

    A kappa-default knob stays unpublished. An inherited active value on
    that knob (including ``GDN2_BETA_MAX=1``, which takes the scale branch)
    is refused rather than removed, even when the other knob is non-default.
    Inactive values (missing, empty, ``0``) are left in place. Spec keys are
    written only after that check, so a refusal does not publish either.
    """
    spec = pinned_gdn2_limit_env(beta, decay)
    if _env_implements(beta, decay, target):
        return spec
    if any(key not in spec and _pinned_value_active(key, target) for key in _PINNED_ENV_KEYS):
        raise RuntimeError(
            "GDN2 limit env has an inherited active key this pair does not publish "
            f"({PINNED_BETA_ENV}={target.get(PINNED_BETA_ENV)!r} "
            f"{PINNED_MIN_DECAY_ENV}={target.get(PINNED_MIN_DECAY_ENV)!r} "
            f"vs {beta:g}/{decay:g}); refusing to delete it."
        )
    for key, value in spec.items():
        target[key] = value
    return spec


def install_pinned_gdn2_limit_env(
    beta_max: float,
    min_decay: float,
    env: MutableMapping[str, str] | None = None,
) -> dict[str, str]:
    """Publish the sealed limits for a fast GDN2 layer.

    ``env is None`` (the layer constructor) locks one pair for the process.
    A later fast layer with a different pair, or an ``os.environ`` that no
    longer implements the recorded pair, raises. Kappa defaults publish
    nothing. A non-default pair also refuses, without writing, when the
    other knob is already active in the inherited env. A private ``env``
    mapping is aligned the same way but does not take or consult the
    process lock.
    """
    beta, decay = validate_gdn2_limits(beta_max, min_decay)
    target = os.environ if env is None else env
    _reject_unparseable_pinned_values(target)
    pair = (beta, decay)
    process = env is None
    if process and _RECORDED_LIMITS is not None and pair != _RECORDED_LIMITS:
        raise RuntimeError(
            "GDN2 limit pair is immutable per process: the first fast layer "
            f"recorded {_format_pair(_RECORDED_LIMITS)}, refusing {_format_pair(pair)}. "
            "Run checkpoints with different limits in separate processes."
        )
    if process and _RECORDED_LIMITS is not None and not _env_implements(beta, decay, target):
        raise RuntimeError(_drift_message(_RECORDED_LIMITS, target))
    spec = _align_pinned_env(target, beta, decay)
    if process and _RECORDED_LIMITS is None:
        _remember(pair)
        _remember_pinned_raw(target)
    return spec


def assert_process_gdn2_limits(env: Mapping[str, str] | None = None) -> None:
    """Model-build check that ``os.environ`` still implements the recorded pair.

    No fast layer has been built when nothing is recorded. The mesh wrapper
    also checks the recorded strings on every eager forward; this still
    catches a drift between constructions.
    """
    if _RECORDED_LIMITS is None:
        return
    target = os.environ if env is None else env
    _reject_unparseable_pinned_values(target)
    if _env_implements(_RECORDED_LIMITS[0], _RECORDED_LIMITS[1], target):
        return
    raise RuntimeError(_drift_message(_RECORDED_LIMITS, target))


def assert_forward_pinned_limit_strings(env: Mapping[str, str] | None = None) -> None:
    """Compare the two pinned env strings to the pair recorded at first publish.

    Two ``get`` lookups, no tensor work, no env writes. Nothing is recorded
    until the first fast layer locks the process pair. Call this from eager
    code, not from inside a compiled layer.
    """
    recorded = _RECORDED_PINNED_RAW
    if recorded is None:
        return
    source = os.environ if env is None else env
    got = (source.get(PINNED_BETA_ENV), source.get(PINNED_MIN_DECAY_ENV))
    if got == recorded:
        return
    pair = _format_pair(_RECORDED_LIMITS) if _RECORDED_LIMITS is not None else "?"
    raise RuntimeError(
        "GDN2 pinned env drifted from the process limit pair "
        f"{pair}: {PINNED_BETA_ENV}={got[0]!r} (recorded {recorded[0]!r}) "
        f"{PINNED_MIN_DECAY_ENV}={got[1]!r} (recorded {recorded[1]!r})."
    )


def guard_eager_pinned_gdn2_limits() -> None:
    """Reject a drifted pinned env before a compiled forward runs.

    One string compare per model forward or captured step. Marked
    ``torch.compiler.disable`` so Dynamo runs it eagerly on the tracing
    call and on every later call, before the rest of a compiled
    ``forward_hidden`` is traced, retraced, or replayed.
    """
    assert_forward_pinned_limit_strings()


def _mark_eager_guard(fn):
    import torch

    disable = getattr(torch.compiler, "disable", None)
    return fn if disable is None else disable(fn)


guard_eager_pinned_gdn2_limits = _mark_eager_guard(guard_eager_pinned_gdn2_limits)


def training_resume_requested(args, env: Mapping[str, str] | None = None) -> bool:
    """True for a checkpoint resume or a join-pack / pack-free join boot.

    Boots without a saved stamp read ``MESH_GDN2_*`` onto a new config.
    ``--init-training-checkpoint`` covers a normal resume and a
    join-pack boot. The join env flags cover a boot whose checkpoint path
    is not on ``args`` yet.
    """
    source = os.environ if env is None else env
    if str(getattr(args, "init_training_checkpoint", "") or "").strip():
        return True
    return any(str(source.get(key, "0")).strip() == "1" for key in _RESUME_ENV_FLAGS)


def limits_from_saved_fields(saved: Mapping[str, object] | None) -> tuple[float, float]:
    """Saved ``gdn2_beta_max`` / ``gdn2_min_decay``. Absent fields are 1.0 / 0.0.

    Accepts a checkpoint payload (``gdn2_limits`` or ``config``), a sidecar
    object, or a bare pair mapping. A payload that never stored the fields
    is the historical kappa forward.
    """
    block = saved_gdn2_fields(saved)
    return validate_gdn2_limits(
        block.get("gdn2_beta_max", KAPPA_GDN2_BETA_MAX),
        block.get("gdn2_min_decay", KAPPA_GDN2_MIN_DECAY),
    )


def saved_gdn2_fields(saved: Mapping[str, object] | None) -> dict[str, object]:
    """Use the config as fallback, with the explicit transport stamp winning."""
    if not isinstance(saved, Mapping):
        return {}
    block = dict(saved.get("config", {})) if isinstance(saved.get("config"), Mapping) else {}
    stamp = saved.get("gdn2_limits", saved)
    if isinstance(stamp, Mapping):
        for key in RECURRENT_FIELDS:
            if key in block and key in stamp and block[key] != stamp[key]:
                raise RuntimeError(f"saved recurrent stamp/config disagree on {key}")
        if "pinned_swa_windows" in block and "pinned_swa_windows" in stamp:
            config_pins = tuple(tuple(pin) for pin in block["pinned_swa_windows"])
            stamp_pins = tuple(tuple(pin) for pin in stamp["pinned_swa_windows"])
            if config_pins != stamp_pins:
                raise RuntimeError("saved SWA pin stamp/config disagree")
        block.update({key: value for key, value in stamp.items() if key in GDN2_CONFIG_FIELDS})
    return block


def controls_from_saved_fields(saved: Mapping[str, object] | None) -> tuple[float, float, float, float]:
    from mesh.model.gdn2_onorm import DEFAULT_EPS, DEFAULT_FLOOR, validate_onorm

    block = saved_gdn2_fields(saved)
    return (*limits_from_saved_fields(block), *validate_onorm(
        block.get("gdn2_onorm_eps", DEFAULT_EPS),
        block.get("gdn2_onorm_rms_floor", DEFAULT_FLOOR),
    ))


def saved_swa_pins(cfg) -> tuple[tuple[int, int], ...] | None:
    """Read config or transport pins; None means the field was never saved."""
    block = saved_gdn2_fields(cfg) if isinstance(cfg, Mapping) else cfg
    if isinstance(block, Mapping):
        if "pinned_swa_windows" not in block:
            return None
        pins = block["pinned_swa_windows"]
    else:
        pins = getattr(block, "pinned_swa_windows", None)
        if pins is None:
            return None
    if pins is None:
        raise ValueError("saved pinned_swa_windows must be a sequence, not null")
    return tuple(tuple(pin) for pin in pins)


def assert_resume_env_matches_saved(
    beta: float,
    decay: float,
    env: Mapping[str, str] | None = None,
) -> None:
    """Refuse an ambient ``MESH_GDN2_*`` that is not the saved value.

    An unset key is not a request. A present key is parsed and must equal
    the restored limit, including when that limit is the legacy 1.0 / 0.0.
    """
    source = os.environ if env is None else env
    mismatches: list[str] = []
    for key, saved_value in ((BETA_MAX_ENV, beta), (MIN_DECAY_ENV, decay)):
        if key not in source:
            continue
        got = _parse_env_float(source[key], key)
        if got != saved_value:
            mismatches.append(f"{key}={source[key]!r} vs saved {saved_value:g}")
    if mismatches:
        raise RuntimeError(
            "refusing to resume: ambient MESH_GDN2_* disagrees with the saved "
            "GDN2 limits (" + "; ".join(mismatches) + "). A resume restores "
            "gdn2_beta_max/gdn2_min_decay; absent legacy fields are 1.0/0.0."
        )


def apply_saved_gdn2_limits(cfg, saved: Mapping[str, object] | None, env: Mapping[str, str] | None = None):
    """Restore a stamp; no stamp preserves the config, including preset pins.

    A non-empty stamp without pins is only safe for legacy configs. Do not
    confuse that legacy stamp with a pack-free join's empty mapping.
    """
    from mesh.model.gdn2_onorm import assert_onorm_env

    if saved is None or not saved:
        if cfg.recurrent_backend == "gdn2":
            assert_resume_env_matches_saved(cfg.gdn2_beta_max, cfg.gdn2_min_decay, env)
            assert_onorm_env(cfg.gdn2_onorm_eps, cfg.gdn2_onorm_rms_floor, env)
        return cfg

    pins = saved_swa_pins(saved)
    if pins is None:
        from mesh.model.config import MeshModelConfig

        lambda_pattern = MeshModelConfig.parallax_trackh_8b_1b_gemmsat_lambda().hybrid_override_pattern
        if cfg.pinned_swa_windows or cfg.recurrent_backend != "gdn2" or cfg.hybrid_override_pattern == lambda_pattern:
            raise RuntimeError(
                "refusing to resume: saved stamp lacks pinned_swa_windows; "
                "legacy stamps are only valid for legacy GDN2 configs with no SWA pins"
            )
        pins = cfg.pinned_swa_windows
    cfg = apply_saved_recurrent(cfg, saved, env)
    if cfg.pinned_swa_windows != pins:
        cfg = replace(cfg, pinned_swa_windows=pins)
    if cfg.recurrent_backend == "eda":
        return cfg
    beta, decay, eps, floor = controls_from_saved_fields(saved)
    assert_resume_env_matches_saved(beta, decay, env)
    assert_onorm_env(eps, floor, env)
    values = gdn2_limits_payload(beta, decay, eps, floor)
    if all(getattr(cfg, key) == value for key, value in values.items()):
        return cfg
    return replace(cfg, **values)


def gdn2_limits_payload(
    beta_max: float, min_decay: float, onorm_eps: float = 1e-6, onorm_rms_floor: float = 0.0, *, cfg=None,
) -> dict[str, object]:
    """The sealed GDN2 controls a later resume restores."""
    from mesh.model.gdn2_onorm import validate_onorm

    beta, decay = validate_gdn2_limits(beta_max, min_decay)
    eps, floor = validate_onorm(onorm_eps, onorm_rms_floor)
    pins = saved_swa_pins(cfg)
    return {"gdn2_beta_max": beta, "gdn2_min_decay": decay,
            "gdn2_onorm_eps": eps, "gdn2_onorm_rms_floor": floor, **recurrent_payload(cfg),
            **({"pinned_swa_windows": pins} if pins or (isinstance(cfg, Mapping) and pins is not None) else {})}


def _sidecar_path(checkpoint: str | Path) -> Path:
    return Path(str(checkpoint) + LIMITS_SIDECAR_SUFFIX)


def write_gdn2_limits_sidecar(
    checkpoint: str | Path, beta_max: float, min_decay: float,
    onorm_eps: float = 1e-6, onorm_rms_floor: float = 0.0, *, cfg=None,
) -> Path:
    """Atomic JSON next to a checkpoint or join pack. Resume reads this first."""
    payload = gdn2_limits_payload(beta_max, min_decay, onorm_eps, onorm_rms_floor, cfg=cfg)
    target = _sidecar_path(checkpoint)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f"{target.name}.tmp.{os.getpid()}")
    tmp.write_text(
        json.dumps(payload, sort_keys=True)
        + "\n"
    )
    os.replace(tmp, target)
    return target


def copy_gdn2_limits_sidecar(src: str | Path, dst: str | Path) -> bool:
    """Copy a sidecar if ``src`` has one. Returns whether it existed."""
    source = _sidecar_path(src)
    if not source.is_file():
        return False
    data = json.loads(source.read_text())
    write_gdn2_limits_sidecar(dst, *controls_from_saved_fields(data), cfg=data)
    return True


def agreed_gdn2_limit_stamps(
    stamps: Sequence[Mapping[str, object] | None],
) -> tuple[float, float, float, float] | None:
    """The one control tuple, or None when every stamp is absent.

    A missing stamp is the legacy 1.0 / 0.0 / 1e-6 / 0.0. A mix of that
    and different saved controls is a refusal. Callers pass a payload ``gdn2_limits`` object
    or a sidecar object; None means neither was present.
    """
    if not any(stamp is not None for stamp in stamps):
        return None
    pins = [saved_swa_pins(stamp) for stamp in stamps]
    if any(value != pins[0] for value in pins):
        raise RuntimeError("join-pack pinned_swa_windows disagree across extracts; refusing to publish a pack")
    identities = [recurrent_payload(stamp) for stamp in stamps]
    if any(identity != identities[0] for identity in identities):
        raise RuntimeError("join-pack recurrent backend/EDA semantics disagree across extracts")
    assert_recurrent_backend_env(identities[0])
    pairs: list[tuple[float, float, float, float]] = []
    for stamp in stamps:
        if stamp is None:
            pairs.append(controls_from_saved_fields(None))
        else:
            pairs.append(controls_from_saved_fields(stamp))
    if len(set(pairs)) != 1:
        rendered = ", ".join("/".join(f"{value:g}" for value in pair) for pair in pairs)
        raise RuntimeError(
            "join-pack GDN2 limits disagree across extracts "
            f"({rendered}); refusing to publish a pack."
        )
    return pairs[0]


def limit_stamp_for_extract(
    payload: Mapping[str, object] | None, path: str | Path
) -> Mapping[str, object] | None:
    """Limits carried inside an extract, else its sidecar.

    The refresh rsyncs the extract file and not the sidecar. The payload
    field is what survives that copy. A sidecar remains the local fallback
    for an extract written before the field existed.
    """
    raw = payload.get("gdn2_limits") if isinstance(payload, Mapping) else None
    if isinstance(raw, Mapping) and (
        any(key in raw for key in GDN2_CONFIG_FIELDS)
    ):
        return raw
    side = _sidecar_path(path)
    if not side.is_file():
        return None
    try:
        data = json.loads(side.read_text())
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"{side} is not JSON") from exc
    if not isinstance(data, Mapping):
        raise RuntimeError(f"{side} must be a JSON object")
    return data


def agreed_gdn2_limits(sources: Sequence[str | Path]) -> tuple[float, float, float, float] | None:
    """The one pair carried by extract sidecars, or None when none exist."""
    stamps: list[Mapping[str, object] | None] = []
    for src in sources:
        stamps.append(limit_stamp_for_extract(None, src))
    return agreed_gdn2_limit_stamps(stamps)


def _resume_checkpoint_path(checkpoint: str) -> Path:
    text = str(checkpoint)
    if "{rank}" in text:
        rank = 0
        for key in ("RANK", "LOCAL_RANK"):
            raw = os.environ.get(key)
            if raw is not None and str(raw).strip():
                rank = int(raw)
                break
        text = text.format(rank=rank)
    return Path(text)


def _limit_metadata(payload: Mapping[str, object]) -> dict[str, object]:
    """Copy the four sealed fields and drop every tensor storage.

    ``gdn2_limits`` wins over ``config`` for keys it actually carries.
    A checkpoint with neither, and no top-level field, has established
    that the saved controls are absent. Keep a non-empty envelope for a
    non-empty legacy payload so restore still checks its missing pin field.
    """
    config = payload.get("config")
    config_fields = (
        {key: config[key] for key in GDN2_CONFIG_FIELDS if key in config}
        if isinstance(config, Mapping)
        else {}
    )
    limits = payload.get("gdn2_limits")
    if isinstance(limits, Mapping):
        limit_fields = {key: limits[key] for key in GDN2_CONFIG_FIELDS if key in limits}
        out: dict[str, object] = {}
        if config_fields:
            out["config"] = config_fields
        out["gdn2_limits"] = limit_fields
        return out
    top_fields = {key: payload[key] for key in GDN2_CONFIG_FIELDS if key in payload}
    if config_fields and top_fields:
        return {"config": config_fields, "gdn2_limits": top_fields}
    if config_fields:
        return {"config": config_fields}
    # Preserve evidence of an actual legacy checkpoint even when filtering
    # drops all its fields. It must not become the no-stamp join sentinel.
    return top_fields or ({"config": {}} if payload else {})


def _ignore_rebuild(*_args, **_kwargs):
    return None


class _MetadataUnpickler(pickle.Unpickler):
    """Rebuild a checkpoint pickle without constructing tensor storages."""

    def persistent_load(self, pid):
        return None

    def find_class(self, module, name):
        if isinstance(name, str) and name.startswith("_rebuild_"):
            return _ignore_rebuild
        return super().find_class(module, name)


def _unpickle_checkpoint_metadata(path: Path):
    """Object graph of a checkpoint, leaving every storage byte unread.

    A zip checkpoint contributes only ``data.pkl``. A legacy checkpoint
    contributes only the pickle stream that precedes the raw storage
    bytes. Callers keep ``_limit_metadata`` and drop the graph.
    """
    import zipfile

    if zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as archive:
            try:
                name = next(
                    item
                    for item in archive.namelist()
                    if item == "data.pkl" or item.endswith("/data.pkl")
                )
            except StopIteration as exc:
                raise RuntimeError(f"{path} has no checkpoint pickle") from exc
            blob = archive.read(name)
        return _MetadataUnpickler(io.BytesIO(blob), encoding="utf-8").load()

    # torch.serialization header: magic, protocol 1001, then a sys-info dict.
    # The storage bytes sit after this pickle and are never read.
    import torch.serialization as serialization

    with path.open("rb") as handle:
        magic = pickle.load(handle)
        if magic != serialization.MAGIC_NUMBER:
            raise RuntimeError(f"{path} is not a torch checkpoint")
        protocol = pickle.load(handle)
        if protocol != serialization.PROTOCOL_VERSION:
            raise RuntimeError(f"{path} has unsupported checkpoint protocol {protocol}")
        pickle.load(handle)
        return _MetadataUnpickler(handle, encoding="utf-8").load()


def _load_limit_source(path: Path):
    """Load a checkpoint without copying its tensor bytes into RAM.

    ``mmap=True`` leaves storages on disk. When mmap cannot be used
    (legacy pickle, or a torch without the keyword), the metadata reader
    unpickles the object graph and does not allocate storages. There is
    no full ``torch.load``. Callers keep only ``_limit_metadata`` and
    drop the payload. A file that cannot be read raises: absence is
    decided only after a successful load.
    """
    import torch

    last: BaseException | None = None
    for weights_only in (True, False):
        try:
            return torch.load(
                path, map_location="cpu", mmap=True, weights_only=weights_only,
            )
        except TypeError as exc:
            last = exc
            if "mmap" in str(exc):
                break
        except Exception as exc:
            last = exc
    try:
        return _unpickle_checkpoint_metadata(path)
    except Exception as exc:
        if last is not None:
            raise exc from last
        raise


def _peek_payload(path: Path) -> Mapping[str, object]:
    payload = _load_limit_source(path)
    try:
        if not isinstance(payload, Mapping):
            return {}
        return _limit_metadata(payload)
    finally:
        del payload


def _matching_join_latest_limits(path: Path) -> Mapping[str, object] | None:
    """Limits on a sibling ``JOIN_LATEST.json`` that names this checkpoint.

    The joiner already downloads that pointer next to the pack. A pointer
    for a different file is ignored. No ``gdn2_limits`` field means the
    caller should keep looking (a legacy pointer).
    """
    pointer = path.parent / "JOIN_LATEST.json"
    if not pointer.is_file():
        return None
    try:
        data = json.loads(pointer.read_text())
    except (OSError, json.JSONDecodeError, UnicodeError):
        return None
    if not isinstance(data, Mapping) or str(data.get("file") or "") != path.name:
        return None
    limits = data.get("gdn2_limits")
    if isinstance(limits, Mapping) and (
        any(key in limits for key in GDN2_CONFIG_FIELDS)
    ):
        return limits
    return None


def read_resume_gdn2_limit_payload(checkpoint: str) -> Mapping[str, object]:
    """Saved limit fields for a resume path.

    Sidecar JSON wins. A sibling ``JOIN_LATEST.json`` whose ``file`` is
    this checkpoint is next: the refresh publishes that pointer, and the
    joiner downloads it, without a separate sidecar fetch. Otherwise the
    checkpoint body is read at any size. Zip files are mmap'd; a legacy
    pickle is unpickled without materializing tensor storage. Defaults
    apply only after that read shows the fields are absent. A missing or
    unreadable path is an error.
    """
    path = _resume_checkpoint_path(checkpoint)
    side = _sidecar_path(path)
    if side.is_file():
        data = json.loads(side.read_text())
        if not isinstance(data, Mapping):
            raise ValueError(f"{side} must be a JSON object")
        return data
    pointed = _matching_join_latest_limits(path)
    if pointed is not None:
        return pointed
    if not path.is_file():
        raise FileNotFoundError(
            f"cannot restore GDN2 limits: resume checkpoint {path} is missing"
        )
    return _peek_payload(path)
