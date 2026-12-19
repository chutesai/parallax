"""Torch-free family-clip specs, parsing and the launch seal.

``family_clip`` re-exports these names. Runtime controls import this module
so a document with a ``clip`` entry parses without torch.
"""
from __future__ import annotations

import json
import math
import os
from collections.abc import Mapping
from dataclasses import dataclass

CLIP_FAMILIES = (
    "gdn2_tiny", "gdn2", "attention", "shared", "latent", "router",
    "residual_control", "tied_head",
)
MODES = ("off", "monitor", "ema_mult", "abs")
MODE_CODE = {"off": 0, "monitor": 1, "ema_mult": 2, "abs": 3}
SEAL_ENV = "MESH_FAMILY_CLIP_SEAL"
DEFAULT_MULT = 2.0
DEFAULT_RELAX_STEPS = 0
DEFAULT_RELAX_MULT = 4.0
DEFAULT_RESET_ON = "rejoin"
_MULT_MAX = 1.0e6
_RELAX_STEPS_MAX = 10_000_000


class FamilyClipError(ValueError):
    """A clip spec is not usable. The trainer turns a seal error into SystemExit."""


@dataclass(frozen=True)
class FamilyClipSpec:
    mode: str
    value: float | None
    mult: float
    relax_steps: int
    relax_mult: float
    reset_on: str


def _finite_float(
    raw: Mapping,
    key: str,
    *,
    where: str,
    low: float,
    high: float | None,
    low_open: bool = False,
) -> float:
    value = raw[key]
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise FamilyClipError(f"{where}.{key} must be a finite number, got {value!r}")
    number = float(value)
    if not math.isfinite(number):
        raise FamilyClipError(f"{where}.{key} must be finite, got {value!r}")
    if number < low or (low_open and number <= low) or (high is not None and number > high):
        raise FamilyClipError(f"{where}.{key} out of range, got {number}")
    return number


def parse_family_spec(family: str, raw: Mapping, where: str) -> FamilyClipSpec:
    """Parse one family's object. ``where`` is prefixed onto every error."""
    if family not in CLIP_FAMILIES:
        raise FamilyClipError(f"{where}: unknown family {family!r}")
    if not isinstance(raw, Mapping):
        raise FamilyClipError(f"{where} must be a JSON object")
    tiny = family == "gdn2_tiny"
    allowed = ("mode", "mult", "value", "relax_steps", "relax_mult", "reset_on") if tiny else ("mode", "value")
    unknown = sorted(set(raw) - set(allowed))
    if unknown:
        raise FamilyClipError(f"{where} has unknown keys {unknown}")
    mode = raw.get("mode", None)
    if not isinstance(mode, str):
        raise FamilyClipError(f"{where}: mode is required")
    if tiny:
        if mode == "abs":
            raise FamilyClipError(f"{where}: gdn2_tiny has no abs mode")
        if mode not in ("off", "monitor", "ema_mult"):
            raise FamilyClipError(f"{where}: mode must be off, monitor or ema_mult, got {mode!r}")
        has_mult = "mult" in raw and raw.get("mult") is not None
        has_value = "value" in raw and raw.get("value") is not None
        if has_mult and has_value:
            mult = _finite_float(raw, "mult", where=where, low=0.0, high=_MULT_MAX)
            value = _finite_float(raw, "value", where=where, low=0.0, high=_MULT_MAX)
            if mult != value:
                raise FamilyClipError(f"{where}: mult and value differ ({raw.get('mult')!r} vs {raw.get('value')!r})")
        elif has_mult:
            mult = _finite_float(raw, "mult", where=where, low=0.0, high=_MULT_MAX)
        elif has_value:
            mult = _finite_float(raw, "value", where=where, low=0.0, high=_MULT_MAX)
        else:
            mult = DEFAULT_MULT
        if "relax_steps" in raw and raw.get("relax_steps") is not None:
            steps = raw["relax_steps"]
            if isinstance(steps, bool) or not isinstance(steps, int):
                raise FamilyClipError(f"{where}.relax_steps must be an integer, got {steps!r}")
            if steps < 0 or steps > _RELAX_STEPS_MAX:
                raise FamilyClipError(f"{where}.relax_steps must be in [0, {_RELAX_STEPS_MAX}], got {steps}")
            relax_steps = int(steps)
        else:
            relax_steps = DEFAULT_RELAX_STEPS
        if "relax_mult" in raw and raw.get("relax_mult") is not None:
            relax_mult = _finite_float(raw, "relax_mult", where=where, low=0.0, high=_MULT_MAX)
        else:
            relax_mult = DEFAULT_RELAX_MULT
        reset_on = raw.get("reset_on", DEFAULT_RESET_ON)
        if reset_on not in ("rejoin", "install"):
            raise FamilyClipError(f"{where}.reset_on must be rejoin or install, got {reset_on!r}")
        return FamilyClipSpec(
            mode=mode, value=mult, mult=mult, relax_steps=relax_steps,
            relax_mult=relax_mult, reset_on=str(reset_on),
        )
    if mode not in MODES:
        raise FamilyClipError(f"{where}: mode must be one of {MODES}, got {mode!r}")
    if mode == "abs":
        if "value" not in raw or raw.get("value") is None:
            raise FamilyClipError(f"{where}: abs requires value")
        value = _finite_float(raw, "value", where=where, low=0.0, high=None, low_open=True)
    elif "value" in raw and raw.get("value") is not None:
        value = _finite_float(raw, "value", where=where, low=0.0, high=None)
    else:
        value = DEFAULT_MULT
    return FamilyClipSpec(
        mode=mode, value=value, mult=value, relax_steps=DEFAULT_RELAX_STEPS,
        relax_mult=DEFAULT_RELAX_MULT, reset_on=DEFAULT_RESET_ON,
    )


def parse_clip_mapping(raw: Mapping, where: str) -> dict[str, FamilyClipSpec]:
    """Specified families only. A null value means the family is absent."""
    if not isinstance(raw, Mapping):
        raise FamilyClipError(f"{where} must be a JSON object")
    unknown = sorted(set(raw) - set(CLIP_FAMILIES))
    if unknown:
        raise FamilyClipError(f"{where} has unknown keys {unknown}")
    out: dict[str, FamilyClipSpec] = {}
    for family in CLIP_FAMILIES:
        if family not in raw or raw[family] is None:
            continue
        out[family] = parse_family_spec(family, raw[family], f"{where}.{family}")
    return out


def spec_to_dict(spec: FamilyClipSpec, family: str) -> dict:
    """Canonical rendering. ``parse_family_spec(family, spec_to_dict(spec, family), ...)``
    returns ``spec`` (tiny stores ``mult``; other families store ``value``)."""
    if family == "gdn2_tiny":
        return {
            "mode": spec.mode,
            "mult": spec.mult,
            "relax_steps": int(spec.relax_steps),
            "relax_mult": spec.relax_mult,
            "reset_on": spec.reset_on,
        }
    return {"mode": spec.mode, "value": spec.value}


def _monitor_spec(family: str) -> FamilyClipSpec:
    return parse_family_spec(family, {"mode": "monitor"}, family)


def _default_seal() -> dict[str, FamilyClipSpec]:
    return {family: _monitor_spec(family) for family in CLIP_FAMILIES}


def seal_from_env(env: Mapping[str, str] | None = None) -> dict[str, FamilyClipSpec] | None:
    """Unset or empty -> every family monitor. ``off`` -> None (do not build).

    Any other value is a JSON object in the clip schema; families absent from
    it stay monitor. Bad JSON or a bad object raises ValueError naming
    ``SEAL_ENV`` so the trainer can turn it into SystemExit.
    """
    source = os.environ if env is None else env
    text = str(source.get(SEAL_ENV, "") or "").strip()
    if not text:
        return _default_seal()
    if text == "off":
        return None
    try:
        parsed = json.loads(text)
    except (TypeError, ValueError, RecursionError) as exc:
        raise ValueError(f"{SEAL_ENV} is not valid JSON: {exc}") from exc
    if not isinstance(parsed, Mapping):
        raise ValueError(f"{SEAL_ENV} must be a JSON object or off, got {type(parsed).__name__}")
    try:
        specified = parse_clip_mapping(parsed, SEAL_ENV)
    except FamilyClipError as exc:
        message = str(exc)
        if SEAL_ENV not in message:
            message = f"{SEAL_ENV}: {message}"
        raise ValueError(message) from exc
    seal = _default_seal()
    seal.update(specified)
    return seal


def seal_signature(seal: Mapping[str, FamilyClipSpec] | None) -> str:
    """Canonical JSON of a seal. ``None`` (``MESH_FAMILY_CLIP_SEAL=off``) is ``off``."""
    if seal is None:
        return "off"
    rendered = {
        family: spec_to_dict(seal[family], family)
        for family in CLIP_FAMILIES
        if family in seal
    }
    return json.dumps(rendered, sort_keys=True, separators=(",", ":"))


def effective_dicts(
    seal: Mapping[str, FamilyClipSpec] | None,
    live: Mapping[str, FamilyClipSpec] | None,
) -> dict | None:
    """Effective per-family ``spec_to_dict`` before a clipper exists. None seal -> None."""
    if seal is None:
        return None
    chosen = {} if live is None else live
    return {family: spec_to_dict(chosen.get(family, seal[family]), family) for family in CLIP_FAMILIES}
