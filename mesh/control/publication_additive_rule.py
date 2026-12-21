"""The sealed rule of the sparse additive publication (``legacy_trunk_home.publication_additive``): its
shape, its mode string and the fields a committed record carries. Integers and strings only.

This is everything a process needs to VALIDATE a run object that seals the key. It imports nothing
numerical: the arithmetic (``build``, ``apply``) is in ``mesh.runtime.trunk_syncer.pub_additive``, which
needs numpy and takes these names from here. Validating a run object used to import that module, so
sealing the key gave every process that reads a run object and uses no arrays (the admission service,
each validator signer) a numerical library and its pool of one thread per core
(unpublished engineering notes question 1).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

__all__ = ["MODE_PREFIX", "AdditiveError", "PublicationAdditive", "from_sealed", "is_mode",
           "mode_of_record_stats", "parse_mode", "validate_sealed"]

MODE_PREFIX = "add:"
_FORMS = (1, 2, 4)


class AdditiveError(ValueError):
    """Not a well-formed additive update for this fragment, or not a valid sealed value."""


@dataclass(frozen=True)
class PublicationAdditive:
    per_block: int                   # values published per block of 4,096, at most: 1..2048
    form: int = 1                    # 1 sign, 2 ternary, 4 four-bit
    outlier_x8: int = 0              # 0: off. 9..65536: values over (outlier_x8 / 8) * the block's median go exact
    remainder_cap_x8: int = 0        # 0: off. 1..65536: |R| <= max(keep * |R_prev|, (cap_x8 / 8) * |D|)
    remainder_keep_x256: int = 0     # with the cap: 1..255
    final_exact: int = 0             # 1: the FINAL record states the remainder (final_export.py); not part of the mode
    hot_x8: int = 0                  # 0: off. 9..65536: a block whose threshold is over (hot_x8 / 8) * the median threshold is hot
    hot_per_block: int = 0           # with hot_x8: the values a hot block publishes (per_block < it <= 2048)
    outlier_floor: int = 0           # with outlier_x8, 1: the outlier bound is measured from the block's SMALLEST selected magnitude, not the lower median

    def __post_init__(self) -> None:
        if isinstance(self.per_block, bool) or not isinstance(self.per_block, int) or not 1 <= self.per_block <= 2048:
            raise AdditiveError("publication_additive.per_block must be an integer 1..2048 (values per block of 4,096)")
        if isinstance(self.form, bool) or self.form not in _FORMS:
            raise AdditiveError("publication_additive.value_bits must be 1 (sign), 2 (ternary) or 4 (4-bit)")
        for name in ("outlier_x8", "remainder_cap_x8", "remainder_keep_x256", "hot_x8", "hot_per_block"):
            x = getattr(self, name)
            if isinstance(x, bool) or not isinstance(x, int) or x < 0:
                raise AdditiveError(f"publication_additive.{name} must be a non-negative integer")
        if bool(self.hot_x8) != bool(self.hot_per_block):
            raise AdditiveError("publication_additive.hot_x8 and hot_per_block are sealed together")
        if self.hot_x8 and not (9 <= self.hot_x8 <= 65536 and self.per_block < self.hot_per_block <= 2048):
            raise AdditiveError("publication_additive.hot_x8 must be 9..65536 and hot_per_block over per_block, at most 2048")
        if isinstance(self.final_exact, bool) or self.final_exact not in (0, 1):
            raise AdditiveError("publication_additive.final_exact must be 1 when present")
        if isinstance(self.outlier_floor, bool) or self.outlier_floor not in (0, 1):
            raise AdditiveError("publication_additive.outlier_floor must be 1 when present")
        if self.outlier_floor and not self.outlier_x8:
            raise AdditiveError("publication_additive.outlier_floor is sealed with outlier_x8 (it says what the bound is measured from)")
        if self.outlier_x8 and not 9 <= self.outlier_x8 <= 65536:
            raise AdditiveError("publication_additive.outlier_x8 must be 9..65536 (eighths of the block's median; over 1.0)")
        if bool(self.remainder_cap_x8) != bool(self.remainder_keep_x256):
            raise AdditiveError("publication_additive.remainder_cap_x8 and remainder_keep_x256 are sealed together")
        if self.remainder_cap_x8 and not (1 <= self.remainder_cap_x8 <= 65536 and 1 <= self.remainder_keep_x256 <= 255):
            raise AdditiveError("publication_additive.remainder_cap_x8 must be 1..65536 and remainder_keep_x256 1..255")

    @property
    def bounded(self) -> bool:
        """Whether any parameter of THE BOUND is sealed (none: the rule, its mode and its record are today's)."""
        return bool(self.outlier_x8 or self.remainder_cap_x8 or self.hot_x8)

    @property
    def mode(self) -> str:
        """The string the engine and a replay pass to ``publish(exact_delta=...)``: two integers for today's
        rule, five with a parameter of THE BOUND, seven with HOT BLOCKS, eight with ``outlier_floor`` (the
        two of the hot blocks are then written whether sealed or not)."""
        base = f"{MODE_PREFIX}{self.per_block}:{self.form}"
        if not self.bounded:
            return base
        base = f"{base}:{self.outlier_x8}:{self.remainder_cap_x8}:{self.remainder_keep_x256}"
        if self.outlier_floor:
            return f"{base}:{self.hot_x8}:{self.hot_per_block}:1"
        return f"{base}:{self.hot_x8}:{self.hot_per_block}" if self.hot_x8 else base

    def stats(self) -> dict[str, float]:
        """What the committed record says, so a replay and the independent checker follow it."""
        out = {"xadd": 1.0, "xadd_per_block": float(self.per_block), "xadd_form": float(self.form)}
        if self.bounded:
            out.update(xadd_outlier_x8=float(self.outlier_x8), xadd_cap_x8=float(self.remainder_cap_x8),
                       xadd_keep_x256=float(self.remainder_keep_x256))
        if self.hot_x8:
            out.update(xadd_hot_x8=float(self.hot_x8), xadd_hot_per_block=float(self.hot_per_block))
        if self.outlier_floor:
            out.update(xadd_outlier_floor=1.0)
        return out

    def to_sealed(self) -> dict:
        out = {"v": 1, "per_block": self.per_block, "value_bits": self.form}
        for name in ("outlier_x8", "remainder_cap_x8", "remainder_keep_x256", "hot_x8", "hot_per_block", "outlier_floor"):
            if getattr(self, name):
                out[name] = getattr(self, name)
        if self.final_exact:
            out["final_exact"] = 1
        return out


def is_mode(mode: Any) -> bool:
    return isinstance(mode, str) and mode.startswith(MODE_PREFIX)


def parse_mode(mode: str) -> PublicationAdditive:
    parts = str(mode)[len(MODE_PREFIX):].split(":") if is_mode(mode) else []
    if len(parts) not in (2, 5, 7, 8):
        raise AdditiveError(f"not an additive publication mode: {mode!r}")
    try:
        names = ("per_block", "form", "outlier_x8", "remainder_cap_x8", "remainder_keep_x256", "hot_x8", "hot_per_block",
                 "outlier_floor")
        rule = PublicationAdditive(**{k: int(x) for k, x in zip(names, parts)})
    except ValueError as exc:
        raise AdditiveError(f"not an additive publication mode: {mode!r}") from exc
    # (final_exact is not part of a mode: it changes no version's arithmetic, only the FINAL record)
    if rule.mode != str(mode):                 # one spelling per rule (a five-part mode with nothing sealed is not one)
        raise AdditiveError(f"not an additive publication mode: {mode!r}")
    return rule


def mode_of_record_stats(stats: Mapping[str, Any], prefix: str = "pub.") -> str:
    """The mode a committed record names, or "" when it was not an additive publication."""
    if float(stats.get(f"{prefix}xadd", 0.0) or 0.0) != 1.0:
        return ""
    return PublicationAdditive(
        int(stats[f"{prefix}xadd_per_block"]), int(stats[f"{prefix}xadd_form"]),
        int(stats.get(f"{prefix}xadd_outlier_x8", 0) or 0), int(stats.get(f"{prefix}xadd_cap_x8", 0) or 0),
        int(stats.get(f"{prefix}xadd_keep_x256", 0) or 0),
        hot_x8=int(stats.get(f"{prefix}xadd_hot_x8", 0) or 0),
        hot_per_block=int(stats.get(f"{prefix}xadd_hot_per_block", 0) or 0),
        outlier_floor=int(stats.get(f"{prefix}xadd_outlier_floor", 0) or 0)).mode


def validate_sealed(value: Any) -> PublicationAdditive:
    """The sealed map ``{v: 1, per_block: 1..2048, value_bits: 1 | 2 | 4}`` and, optional, the parameters
    of THE BOUND ``outlier_x8``, ``remainder_cap_x8``, ``remainder_keep_x256``. Integers only."""
    if not isinstance(value, Mapping):
        raise AdditiveError("publication_additive must be a map")
    unknown = sorted(set(value) - {"v", "per_block", "value_bits", "outlier_x8", "remainder_cap_x8", "remainder_keep_x256",
                                   "final_exact", "hot_x8", "hot_per_block", "outlier_floor"})
    if unknown:
        raise AdditiveError(f"publication_additive has unknown keys {unknown}")
    if value.get("v") != 1 or isinstance(value.get("v"), bool):
        raise AdditiveError("publication_additive.v must be 1")
    if "per_block" not in value or "value_bits" not in value:
        raise AdditiveError("publication_additive needs per_block and value_bits")
    extra = {k: value[k] for k in ("outlier_x8", "remainder_cap_x8", "remainder_keep_x256", "hot_x8", "hot_per_block")
             if k in value}
    for k, x in extra.items():
        if isinstance(x, bool) or not isinstance(x, int) or x < 1:
            raise AdditiveError(f"publication_additive.{k} must be a positive integer when present")
    if "final_exact" in value:
        if isinstance(value["final_exact"], bool) or value["final_exact"] != 1 or not isinstance(value["final_exact"], int):
            raise AdditiveError("publication_additive.final_exact must be 1 when present")
        extra["final_exact"] = 1
    if "outlier_floor" in value:
        if isinstance(value["outlier_floor"], bool) or value["outlier_floor"] != 1 or not isinstance(value["outlier_floor"], int):
            raise AdditiveError("publication_additive.outlier_floor must be 1 when present")
        extra["outlier_floor"] = 1
    return PublicationAdditive(value["per_block"], value["value_bits"], **extra)


def from_sealed(run_or_policy: Any) -> PublicationAdditive | None:
    """The rule a sealed run object (or its ``legacy_trunk_home`` map) selects; None when the key is absent."""
    if not isinstance(run_or_policy, Mapping):
        return None
    pol = run_or_policy.get("legacy_trunk_home") if "legacy_trunk_home" in run_or_policy else run_or_policy
    if not isinstance(pol, Mapping) or pol.get("publication_additive") is None:
        return None
    return validate_sealed(pol["publication_additive"])
