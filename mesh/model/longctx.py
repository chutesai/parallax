"""Long-context launch configuration (CONTEXT_ELONGATION.md section 8A).

One validated :class:`LongContextConfig` is built ONCE at trainer start from
the launch preset, the documented ``MESH_LONGCTX_*`` overrides and the
existing legacy knob names, then :func:`install`-ed. Forward/backward paths
read the installed object (:func:`bar_block_checkpoint_enabled`,
:func:`expert_token_chunk`, the attention hooks); they never re-read the
environment while a configuration is installed.

Baseline contract: with no preset, no ``MESH_LONGCTX_*`` override and no
legacy knob set, the resolved configuration is :func:`baseline` (the identity):
``install`` exports nothing into the environment, imports none of the feature
modules (``mesh.model.fused_rope``, ``mesh.model.index_score_tiles``,
``mesh.model.gdn2_segmented``), patches nothing and prints nothing. The 4k
production path is unchanged byte for byte.

Knob resolution, per field (highest priority first):

1. the documented production name (``MESH_LONGCTX_<KNOB>``) -- an explicit
   override, recorded as ``source=override``; the dev-only ``LONGCTX_*``
   aliases map onto the same slot and are not the API;
2. the preset value (``--longctx-preset``), ``source=preset``. A legacy name
   present in the environment with a DIFFERENT value is a conflict and the
   launch is refused (a stale ``MESH_MICROBATCH_CUDAGRAPH=1`` beside the 131k
   preset must not win silently, and neither may the preset);
3. the legacy name (``MESH_BAR_BLOCK_CHECKPOINT``, ``MESH_ACT_CHECKPOINT``,
   ``MESH_FEDERATED_RELORA_TOKEN_CHUNK``, ``MESH_GDN2_DISABLE_RECOMPUTE``,
   ...), ``source=env`` -- the pre-existing opt-in behaviour;
4. the default (off), ``source=default``.

Values that came from a preset or an override are exported into the legacy
environment names before the model is built, so readers that latch at
construction (``MESH_ACT_CHECKPOINT`` in ``MeshModel.__init__``,
``MESH_GDN2_DISABLE_RECOMPUTE`` at GDN2 load, ``MESH_MICROBATCH_CUDAGRAPH`` in
the trainer) see the effective value. ``source=env``/``default`` values are
never written back. Object-read at run time (never the environment once
installed): ``bar_block_checkpoint``, ``expert_token_chunk`` and the three
feature hooks. The companion knobs ``bar_split_outputs``,
``fuse_relu2_forward_inputs``, ``relora_recompute`` and ``offload_recompute``
keep their pre-existing environment readers (some per call, one in backward)
and rely on the one-shot export: nothing in production mutates the
environment after startup, and the receipt records the exported values.

A preset name alone never establishes activation: :func:`install` returns a
:class:`Receipt` whose ``active`` tuple lists the features that actually
loaded, and refuses (``LongContextConfigError``) any requested feature that did
not. The receipt's ``line()`` is the ``longctx_effective={...}`` stdout line
with its SHA-256, deterministic for identical inputs (no timestamps or hosts).

Documented production names (all optional; ``1``/``0`` for booleans):

===================================== ============================================ ==========
production name                       legacy alias (still honoured)                default
===================================== ============================================ ==========
MESH_LONGCTX_BAR_BLOCK_CHECKPOINT     MESH_BAR_BLOCK_CHECKPOINT                    0
MESH_LONGCTX_INNER_LAYER_CHECKPOINT   MESH_ACT_CHECKPOINT                          0
MESH_LONGCTX_GDN2_RECOMPUTE           MESH_GDN2_DISABLE_RECOMPUTE (inverted)       0
MESH_LONGCTX_GDN_SEGMENT_TOKENS       LONGCTX_GDN_SEGMENT_TOKENS (dev alias)       0 (off)
MESH_LONGCTX_EXPERT_TOKEN_CHUNK       MESH_FEDERATED_RELORA_TOKEN_CHUNK            0 (off)
MESH_LONGCTX_FUSED_ROPE               LONGCTX_FUSED_ROPE (dev alias)               0
MESH_LONGCTX_INDEX_SCORE_TILES        LONGCTX_INDEX_SCORE_TILES (dev alias, 1 -> 8) 0 (off)
MESH_LONGCTX_CUDAGRAPHS               MESH_MICROBATCH_CUDAGRAPH                    0
MESH_LONGCTX_GDN2_LIFETIME            --                                           0
MESH_LONGCTX_BAR_SPLIT_OUTPUTS        MESH_BAR_SPLIT_OUTPUTS                       0
MESH_LONGCTX_FUSE_RELU2_FORWARD_INPUTS MESH_FEDERATED_RELORA_FUSE_RELU2_FORWARD_INPUTS 0
MESH_LONGCTX_RELORA_RECOMPUTE         MESH_FEDERATED_RELORA_RECOMPUTE              full
MESH_LONGCTX_OFFLOAD_RECOMPUTE        MESH_OFFLOAD_RECOMPUTE                       full
===================================== ============================================ ==========

Presets (CONTEXT_ELONGATION.md section 6; ``--longctx-preset``): see
:data:`PRESETS`. ``MESH_LONGCTX_GDN2_LIFETIME=1`` pins the external GDN2
``chunk_gdn2.py`` to the tested lifetime-patched SHA-256
(:data:`GDN2_LIFETIME_CHUNK_SHA256`; applied by
``ops/fleet/gdn2_lifetime_patch.py``).
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import sys
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

# --------------------------------------------------------------------------
# Dependency pins (CONTEXT_ELONGATION.md section 2, "Hardware and runtime")
# --------------------------------------------------------------------------

#: SHA-256 of ``lit_gpt/gdn2_ops/chunk_gdn2.py`` in the tested lifetime
#: checkout (``GatedDeltaNet-2-lifetime``); the pinned base checkout
#: ``GatedDeltaNet-2-85277539013f`` with
#: ``ops/longctx_5090/patches/gdn2_workspace_lifetimes.patch`` applied.
GDN2_LIFETIME_CHUNK_SHA256 = (
    "eff9d58774178ba28dada95c9c525d361fee3cf00a3fc44b5092bef918092ce8"
)
#: SHA-256 of the same file BEFORE the patch (base commit 8527753, git blob
#: 1ef80b1); the patch-apply step refuses any other base.
GDN2_BASE_CHUNK_SHA256 = (
    "64cc1506765fb43d28cbed287ac87f91c7e80d1223165641804bb38c536daebf"
)
GDN2_BASE_CHUNK_GIT_BLOB = "1ef80b16ff20ecf0f73bf7c69a4e674c9b4f50b6"
GDN2_LIFETIME_CHUNK_GIT_BLOB = "10a4b53fd8e3f6bd6b19fe2bbfa8e95bfe3e1f5c"
GDN2_LIFETIME_PATCH = "ops/longctx_5090/patches/gdn2_workspace_lifetimes.patch"
#: SHA-256 of ``cut_cross_entropy/cce.py`` in the tested editable checkout
#: (Apple ml-cross-entropy b7a02791b234e187b524fb1dba6a812d521b203a). Recorded
#: in the receipt; a mismatch is reported, not refused (CCE is not a
#: long-context feature, the trainer's own CCE contract governs it).
CCE_TESTED_SHA256 = (
    "6ddd5a31b9a653a2f0b5ee0560b8de0bfe42d48523d12172c3adeb3c0da75c00"
)
TESTED_TRITON_VERSION = "3.7.1"
TESTED_TORCH_VERSION = "2.12.1+cu130"

#: Longest context any recipe in this file has completed; requesting a
#: long-context feature above it is refused (262,144 has not passed).
MAX_QUALIFIED_SEQ_LEN = 131072
#: Policy cap on accumulation (CONTEXT_ELONGATION.md section 7).
MAX_GRAD_ACCUM = 30
GDN_SEGMENT_MULTIPLE = 64
DEFAULT_INDEX_SCORE_TILE = 8
#: MESH_FEDERATED_RELORA_RECOMPUTE / MESH_OFFLOAD_RECOMPUTE accept exactly these.
RECOMPUTE_MODES = ("full", "up", "none")

FEATURE_MODULES = (
    "mesh.model.fused_rope",
    "mesh.model.index_score_tiles",
    "mesh.model.gdn2_segmented",
)


class LongContextConfigError(ValueError):
    """A requested long-context configuration cannot be honoured."""


# --------------------------------------------------------------------------
# Configuration object
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class LongContextConfig:
    seq_len: int
    preset: str | None = None
    bar_block_checkpoint: bool = False
    inner_layer_checkpoint: bool = False
    gdn2_recompute: bool = False
    gdn_segment_tokens: int = 0
    expert_token_chunk: int = 0
    fused_rope: bool = False
    index_score_tile: int = 0
    cudagraphs: bool = False
    gdn2_lifetime: bool = False
    bar_split_outputs: bool = False
    fuse_relu2_forward_inputs: bool = False
    relora_recompute: str = "full"
    offload_recompute: str = "full"

    def features(self) -> tuple[str, ...]:
        """Long-context features this configuration requests (activation
        must be confirmed by :func:`install`)."""
        out = []
        if self.gdn_segment_tokens > 0:
            out.append("gdn_segment_tokens")
        if self.fused_rope:
            out.append("fused_rope")
        if self.index_score_tile > 0:
            out.append("index_score_tile")
        if self.gdn2_lifetime:
            out.append("gdn2_lifetime")
        return tuple(out)

    def is_baseline(self) -> bool:
        return self == baseline(self.seq_len)

    def as_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


def baseline(seq_len: int) -> LongContextConfig:
    """The identity configuration: the ordinary training path."""
    return LongContextConfig(seq_len=int(seq_len))


# --------------------------------------------------------------------------
# Knob table
# --------------------------------------------------------------------------


def _parse_bool(raw: str, name: str) -> bool:
    value = raw.strip().lower()
    if value in ("1", "true", "yes", "on"):
        return True
    if value in ("0", "false", "no", "off", ""):
        return False
    raise LongContextConfigError(f"{name}={raw!r} is not a boolean (use 1/0)")


def _parse_int(raw: str, name: str) -> int:
    try:
        value = int(raw.strip())
    except ValueError as exc:
        raise LongContextConfigError(f"{name}={raw!r} is not an integer") from exc
    if value < 0:
        raise LongContextConfigError(f"{name} must be nonnegative, got {value}")
    return value


def _parse_str(raw: str, name: str) -> str:
    value = raw.strip().lower()
    if not value:
        raise LongContextConfigError(f"{name} must not be empty")
    return value


def _parse_index_tiles_alias(raw: str, name: str) -> int:
    # The dev wrapper's LONGCTX_INDEX_SCORE_TILES=1 meant "on, tile 8".
    value = _parse_int(raw, name)
    return DEFAULT_INDEX_SCORE_TILE if value == 1 else value


def _legacy_disable_recompute_decode(raw: str, name: str) -> bool:
    # MESH_GDN2_DISABLE_RECOMPUTE=1 (the historical default) means NO recompute.
    return not _parse_bool(raw, name)


def _encode_bool(value: bool) -> str:
    return "1" if value else "0"


@dataclass(frozen=True)
class Knob:
    field: str
    env: str                                   # documented production name
    parse: Callable[[str, str], Any]
    encode: Callable[[Any], str]
    legacy: str | None = None                  # legacy production name
    legacy_decode: Callable[[str, str], Any] | None = None
    legacy_encode: Callable[[Any], str] | None = None
    alias: str | None = None                   # dev-only LONGCTX_* alias
    alias_parse: Callable[[str, str], Any] | None = None

    def export_name(self) -> str:
        return self.legacy or self.env

    def export_value(self, value: Any) -> str:
        if self.legacy is not None:
            return (self.legacy_encode or self.encode)(value)
        return self.encode(value)


KNOBS: tuple[Knob, ...] = (
    Knob("bar_block_checkpoint", "MESH_LONGCTX_BAR_BLOCK_CHECKPOINT", _parse_bool, _encode_bool,
         legacy="MESH_BAR_BLOCK_CHECKPOINT"),
    Knob("inner_layer_checkpoint", "MESH_LONGCTX_INNER_LAYER_CHECKPOINT", _parse_bool, _encode_bool,
         legacy="MESH_ACT_CHECKPOINT"),
    Knob("gdn2_recompute", "MESH_LONGCTX_GDN2_RECOMPUTE", _parse_bool, _encode_bool,
         legacy="MESH_GDN2_DISABLE_RECOMPUTE", legacy_decode=_legacy_disable_recompute_decode,
         legacy_encode=lambda value: "0" if value else "1"),
    Knob("gdn_segment_tokens", "MESH_LONGCTX_GDN_SEGMENT_TOKENS", _parse_int, str,
         alias="LONGCTX_GDN_SEGMENT_TOKENS"),
    Knob("expert_token_chunk", "MESH_LONGCTX_EXPERT_TOKEN_CHUNK", _parse_int, str,
         legacy="MESH_FEDERATED_RELORA_TOKEN_CHUNK"),
    Knob("fused_rope", "MESH_LONGCTX_FUSED_ROPE", _parse_bool, _encode_bool,
         alias="LONGCTX_FUSED_ROPE"),
    Knob("index_score_tile", "MESH_LONGCTX_INDEX_SCORE_TILES", _parse_int, str,
         alias="LONGCTX_INDEX_SCORE_TILES", alias_parse=_parse_index_tiles_alias),
    Knob("cudagraphs", "MESH_LONGCTX_CUDAGRAPHS", _parse_bool, _encode_bool,
         legacy="MESH_MICROBATCH_CUDAGRAPH"),
    Knob("gdn2_lifetime", "MESH_LONGCTX_GDN2_LIFETIME", _parse_bool, _encode_bool),
    Knob("bar_split_outputs", "MESH_LONGCTX_BAR_SPLIT_OUTPUTS", _parse_bool, _encode_bool,
         legacy="MESH_BAR_SPLIT_OUTPUTS"),
    Knob("fuse_relu2_forward_inputs", "MESH_LONGCTX_FUSE_RELU2_FORWARD_INPUTS", _parse_bool, _encode_bool,
         legacy="MESH_FEDERATED_RELORA_FUSE_RELU2_FORWARD_INPUTS"),
    Knob("relora_recompute", "MESH_LONGCTX_RELORA_RECOMPUTE", _parse_str, str,
         legacy="MESH_FEDERATED_RELORA_RECOMPUTE"),
    Knob("offload_recompute", "MESH_LONGCTX_OFFLOAD_RECOMPUTE", _parse_str, str,
         legacy="MESH_OFFLOAD_RECOMPUTE"),
)
KNOB_BY_FIELD = {knob.field: knob for knob in KNOBS}
DOCUMENTED_ENV_NAMES = tuple(knob.env for knob in KNOBS)
LEGACY_ENV_NAMES = tuple(knob.legacy for knob in KNOBS if knob.legacy)
DEV_ALIASES = tuple(knob.alias for knob in KNOBS if knob.alias)


# --------------------------------------------------------------------------
# Presets (CONTEXT_ELONGATION.md section 6)
# --------------------------------------------------------------------------

_RECIPE_COMMON = dict(
    bar_block_checkpoint=True, gdn2_recompute=True, expert_token_chunk=8192,
    cudagraphs=False, bar_split_outputs=True, fuse_relu2_forward_inputs=True,
    relora_recompute="full", offload_recompute="full",
)

#: name -> (seq_len, recommended grad accum, knob values). All recipes were
#: measured at microbatch 1, eager execution, expert token tiles 8,192 and
#: ``PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True``.
PRESETS: dict[str, dict[str, Any]] = {
    # 32k fast: BAR block-only checkpointing, eager, accumulation 3
    # (8 x 32,768 x 3 = 786,432 node tokens/update, the reference budget).
    "32k": dict(seq_len=32768, grad_accum=3, **_RECIPE_COMMON,
                inner_layer_checkpoint=False, gdn_segment_tokens=0, fused_rope=False,
                index_score_tile=0, gdn2_lifetime=False),
    # 64k lower memory: nested BAR + inner-layer checkpoints (22.95 GB/GPU).
    "64k": dict(seq_len=65536, grad_accum=1, **_RECIPE_COMMON,
                inner_layer_checkpoint=True, gdn_segment_tokens=0, fused_rope=False,
                index_score_tile=0, gdn2_lifetime=False),
    # 64k fast: block-only + lifetime patch + 8,192-token GDN2 segments +
    # fused RoPE + score tiles (28.93 GB/GPU, +12.3% throughput).
    "64k-fast": dict(seq_len=65536, grad_accum=1, **_RECIPE_COMMON,
                     inner_layer_checkpoint=False, gdn_segment_tokens=8192, fused_rope=True,
                     index_score_tile=DEFAULT_INDEX_SCORE_TILE, gdn2_lifetime=True),
    # 131k fit: nested + lifetime + 8,192-token GDN2 segments + fused RoPE +
    # score tiles (29.04 GB/GPU, full BPTT on every GPU).
    "131k": dict(seq_len=131072, grad_accum=1, **_RECIPE_COMMON,
                 inner_layer_checkpoint=True, gdn_segment_tokens=8192, fused_rope=True,
                 index_score_tile=DEFAULT_INDEX_SCORE_TILE, gdn2_lifetime=True),
}
PRESET_NAMES = tuple(PRESETS)


def preset_table(name: str) -> dict[str, Any]:
    try:
        return dict(PRESETS[name])
    except KeyError:
        raise LongContextConfigError(
            f"unknown long-context preset {name!r}; choose one of {', '.join(PRESET_NAMES)}"
        ) from None


def preset_config(name: str) -> LongContextConfig:
    """The preset expanded with no environment overrides."""
    table = preset_table(name)
    table.pop("grad_accum")
    return LongContextConfig(preset=name, **table)


def preset_env(name: str) -> dict[str, str]:
    """The legacy environment entries a preset implies (what a launch wrapper
    seals so the trainer's conflict check and every construction-time latch
    agree with the preset). Documented-name-only knobs are omitted: the preset
    expands them in the trainer and the receipt records them."""
    config = preset_config(name)
    return {knob.legacy: knob.export_value(getattr(config, knob.field))
            for knob in KNOBS if knob.legacy}


# --------------------------------------------------------------------------
# Resolution
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Resolved:
    config: LongContextConfig
    sources: dict[str, str]
    exports: dict[str, str]        # legacy env entries the preset/overrides imply
    grad_accum: int | None         # the preset's recommended accumulation


def resolve(*, seq_len: int, preset: str | None, env: Mapping[str, str]) -> Resolved:
    """Resolve the configuration (pure; no imports, no environment writes)."""
    seq_len = int(seq_len)
    if seq_len <= 0:
        raise LongContextConfigError(f"--seq-len must be positive, got {seq_len}")
    table = preset_table(preset) if preset else None
    values: dict[str, Any] = {}
    sources: dict[str, str] = {}
    exports: dict[str, str] = {}
    for knob in KNOBS:
        candidates: list[tuple[str, Any]] = []
        if knob.env in env:
            candidates.append((knob.env, knob.parse(env[knob.env], knob.env)))
        if knob.alias and knob.alias in env:
            candidates.append((knob.alias, (knob.alias_parse or knob.parse)(env[knob.alias], knob.alias)))
        if len(candidates) == 2 and candidates[0][1] != candidates[1][1]:
            raise LongContextConfigError(
                f"{candidates[0][0]}={candidates[0][1]!r} disagrees with dev alias "
                f"{candidates[1][0]}={candidates[1][1]!r}; set only the production name"
            )
        legacy_value = None
        if knob.legacy and knob.legacy in env:
            legacy_value = (knob.legacy_decode or knob.parse)(env[knob.legacy], knob.legacy)
        if candidates:
            value, source = candidates[0][1], "override"
        elif table is not None and knob.field in table:
            value, source = table[knob.field], "preset"
            if legacy_value is not None and legacy_value != value:
                raise LongContextConfigError(
                    f"{knob.legacy}={env[knob.legacy]!r} conflicts with preset {preset!r} "
                    f"({knob.field}={value!r}); unset it or override deliberately with {knob.env}"
                )
        elif legacy_value is not None:
            value, source = legacy_value, "env"
        else:
            value, source = getattr(LongContextConfig, knob.field), "default"
        if source in ("override", "preset") and knob.legacy:
            # only legacy names have construction-time readers; documented-only
            # knobs live in the installed object and the receipt
            exports[knob.legacy] = knob.export_value(value)
        values[knob.field] = value
        sources[knob.field] = source
    if table is not None and seq_len != int(table["seq_len"]):
        raise LongContextConfigError(
            f"preset {preset!r} is qualified at --seq-len {table['seq_len']}, got {seq_len}; "
            "the generator seals --seq-len from the preset (pass the individual "
            "MESH_LONGCTX_* knobs without a preset for an unqualified length)"
        )
    config = LongContextConfig(seq_len=seq_len, preset=preset, **values)
    return Resolved(config=config, sources=sources, exports=exports,
                    grad_accum=int(table["grad_accum"]) if table else None)


# --------------------------------------------------------------------------
# Validation (pure)
# --------------------------------------------------------------------------


def validate(config: LongContextConfig, *, batch_size: int, grad_accum_steps: int,
             env: Mapping[str, str], grad_accum_hint: int | None = None) -> list[str]:
    """Static checks on the resolved configuration. Returns warnings; raises
    :class:`LongContextConfigError` on refusals."""
    warnings: list[str] = []
    seg = config.gdn_segment_tokens
    if seg < 0 or seg % GDN_SEGMENT_MULTIPLE:
        raise LongContextConfigError(
            f"gdn_segment_tokens must be 0 (off) or a positive multiple of "
            f"{GDN_SEGMENT_MULTIPLE}, got {seg}"
        )
    if seg > 0 and seg > config.seq_len:
        warnings.append(f"gdn_segment_tokens {seg} exceeds seq_len {config.seq_len}: "
                        "segmentation never triggers")
    if config.expert_token_chunk < 0:
        raise LongContextConfigError("expert_token_chunk must be nonnegative")
    if config.index_score_tile < 0:
        raise LongContextConfigError("index_score_tile must be nonnegative")
    for field in ("relora_recompute", "offload_recompute"):
        mode = getattr(config, field)
        if mode not in RECOMPUTE_MODES:
            raise LongContextConfigError(
                f"{field} must be one of {'|'.join(RECOMPUTE_MODES)}, got {mode!r}")
    if seg > 0 and int(batch_size) != 1:
        raise LongContextConfigError(
            f"gdn_segment_tokens={seg} requires --batch-size 1 (packed GDN2 segmentation "
            f"is batch-1 only and every recipe was measured at microbatch 1), got {batch_size}"
        )
    active = config.features()
    if config.cudagraphs and (seg > 0 or config.fused_rope or config.index_score_tile > 0):
        raise LongContextConfigError(
            "CUDA graphs (cudagraphs=1 / MESH_MICROBATCH_CUDAGRAPH=1) are not qualified with "
            f"{', '.join(f for f in active if f != 'gdn2_lifetime')}; launch eager"
        )
    if config.cudagraphs and config.bar_block_checkpoint and not config.inner_layer_checkpoint \
            and config.seq_len >= 32768:
        warnings.append("block-only BAR checkpointing with CUDA graphs OOMed at 32k "
                        "(10.76 GiB private graph pools); eager was faster and fit")
    if (config.bar_block_checkpoint or config.inner_layer_checkpoint) \
            and env.get("MESH_RECOMPUTE_GUARD", "1") == "0":
        raise LongContextConfigError(
            "MESH_RECOMPUTE_GUARD=0 with checkpoint replay would double-count "
            "forward-path accumulators (assignments, load tracking)"
        )
    if (active or config.preset) and config.seq_len > MAX_QUALIFIED_SEQ_LEN:
        raise LongContextConfigError(
            f"seq_len {config.seq_len} exceeds the longest qualified context "
            f"{MAX_QUALIFIED_SEQ_LEN} (262,144 has not passed)"
        )
    if config.preset:
        accum = int(grad_accum_steps)
        if accum < 1 or accum > MAX_GRAD_ACCUM:
            raise LongContextConfigError(
                f"--grad-accum-steps {accum} outside [1, {MAX_GRAD_ACCUM}] for preset {config.preset!r}")
        if grad_accum_hint is not None and accum != grad_accum_hint:
            warnings.append(f"preset {config.preset!r} was measured at --grad-accum-steps "
                            f"{grad_accum_hint}, launch uses {accum}")
        if grad_accum_hint is not None and env.get("MESH_ACCUM_ALIGN", "0") == "1":
            # The aligner clamps accumulation to its sealed pins on the first
            # step (a successor profile pins 20): a recipe launched under pins
            # that disagree would train at the pins, not the receipt.
            pins = {k: env[k] for k in ("MESH_ACCUM_ALIGN_FLOOR", "MESH_ACCUM_ALIGN_MAX") if k in env}
            wrong = {k: v for k, v in pins.items() if str(v).strip() != str(grad_accum_hint)}
            if wrong:
                raise LongContextConfigError(
                    f"aligner pins {wrong} disagree with preset {config.preset!r} accumulation "
                    f"{grad_accum_hint}; seal the pins (or a successor profile) at the recipe's "
                    "accumulation (PHASE_TRANSITION.md 2.9)"
                )
        if int(batch_size) != 1:
            raise LongContextConfigError(
                f"preset {config.preset!r} was measured at --batch-size 1, got {batch_size}")
        alloc = env.get("PYTORCH_CUDA_ALLOC_CONF", "")
        if "expandable_segments:True" not in alloc:
            warnings.append("PYTORCH_CUDA_ALLOC_CONF lacks expandable_segments:True "
                            "(every recipe was measured with it)")
    return warnings


# --------------------------------------------------------------------------
# Installation (side effects) and the receipt
# --------------------------------------------------------------------------

_ACTIVE: LongContextConfig | None = None
_EXPORT_BACKUP: dict[str, str | None] = {}


def active() -> LongContextConfig | None:
    return _ACTIVE


def bar_block_checkpoint_enabled() -> bool:
    """Read by ``MeshModel._forward_block_attn_res`` per forward: the installed
    configuration, or (no configuration installed: tests, other scripts) the
    legacy environment opt-in."""
    cfg = _ACTIVE
    if cfg is not None:
        return cfg.bar_block_checkpoint
    return os.environ.get("MESH_BAR_BLOCK_CHECKPOINT", "0") == "1"


def expert_token_chunk() -> int:
    """Expert MLP token tile (0 = off) for the routed offload frontend."""
    cfg = _ACTIVE
    if cfg is not None:
        return cfg.expert_token_chunk
    chunk = int(os.environ.get("MESH_FEDERATED_RELORA_TOKEN_CHUNK", "0"))
    if chunk < 0:
        raise ValueError("MESH_FEDERATED_RELORA_TOKEN_CHUNK must be nonnegative")
    return chunk


def _sha256_file(path: str) -> str:
    with open(path, "rb") as handle:
        return hashlib.sha256(handle.read()).hexdigest()


def dependency_identities(*, need_gdn2: bool) -> dict[str, Any]:
    """Runtime/dependency identities for the receipt. GDN2 is loaded (via the
    trainer's own loader) only when a GDN2 feature needs it."""
    import torch

    deps: dict[str, Any] = {
        "torch": torch.__version__,
        "torch_tested": TESTED_TORCH_VERSION,
        "cuda_available": bool(torch.cuda.is_available()),
    }
    try:
        import triton  # noqa: WPS433

        deps["triton"] = getattr(triton, "__version__", "unknown")
    except Exception as exc:  # pragma: no cover - environment dependent
        deps["triton"] = None
        deps["triton_error"] = f"{type(exc).__name__}: {exc}"
    deps["triton_tested"] = TESTED_TRITON_VERSION
    try:
        import importlib.metadata as _md

        deps["cce_version"] = _md.version("cut-cross-entropy")
    except Exception:
        deps["cce_version"] = None
    try:
        import cut_cross_entropy.cce as _cce

        deps["cce_sha256"] = _sha256_file(_cce.__file__)
    except Exception:
        deps["cce_sha256"] = None
    deps["cce_tested_sha256"] = CCE_TESTED_SHA256
    if need_gdn2:
        from mesh.model.gdn2 import chunk_gdn2_source_identity

        identity = chunk_gdn2_source_identity()
        deps["gdn2_chunk_path"] = identity["path"]
        deps["gdn2_chunk_sha256"] = identity["sha256"]
        deps["gdn2_lifetime_sha256"] = GDN2_LIFETIME_CHUNK_SHA256
    return deps


@dataclass(frozen=True)
class Receipt:
    config: LongContextConfig
    sources: dict[str, str]
    exports: dict[str, str]
    active: tuple[str, ...]
    implementations: dict[str, Any]
    dependencies: dict[str, Any]
    launch: dict[str, Any]
    warnings: tuple[str, ...]

    def effective(self) -> dict[str, Any]:
        return {
            "config": self.config.as_dict(),
            "sources": dict(self.sources),
            "exports": dict(self.exports),
            "active": list(self.active),
            "implementations": dict(self.implementations),
            "dependencies": dict(self.dependencies),
            "launch": dict(self.launch),
        }

    def effective_json(self) -> str:
        return json.dumps(self.effective(), sort_keys=True, separators=(",", ":"))

    def sha256(self) -> str:
        return hashlib.sha256(self.effective_json().encode()).hexdigest()

    def line(self) -> str:
        return f"longctx_effective={self.effective_json()} longctx_sha256={self.sha256()}"

    def is_identity(self) -> bool:
        return self.config.is_baseline() and not self.exports and not self.active


def _activate(config: LongContextConfig) -> tuple[tuple[str, ...], dict[str, Any]]:
    """Import and wire the requested feature implementations. Returns the
    features that loaded and a description of each installed implementation."""
    import torch

    active: list[str] = []
    implementations: dict[str, Any] = {}
    if config.fused_rope:
        if not torch.cuda.is_available():
            raise LongContextConfigError("fused_rope requested but CUDA is unavailable")
        try:
            from mesh.model import fused_rope as _fused_rope
        except Exception as exc:
            raise LongContextConfigError(
                f"fused_rope requested but mesh.model.fused_rope did not load: "
                f"{type(exc).__name__}: {exc}") from exc
        from mesh.model import attention as _attention

        _attention.set_fused_rope(_fused_rope.apply_rope, _fused_rope.supports)
        active.append("fused_rope")
        implementations["fused_rope"] = {"kernel": "triton", "arithmetic": "eager_product_rounding",
                                         "dtypes": [str(d) for d in _fused_rope.SUPPORTED_DTYPES]}
    if config.index_score_tile > 0:
        try:
            from mesh.model import index_score_tiles as _tiles
        except Exception as exc:
            raise LongContextConfigError(
                f"index_score_tile requested but mesh.model.index_score_tiles did not load: "
                f"{type(exc).__name__}: {exc}") from exc
        from mesh.model import attention as _attention

        _attention.set_index_score_tile(config.index_score_tile, _tiles.score_tiles)
        active.append("index_score_tile")
        implementations["index_score_tile"] = {"tile": config.index_score_tile,
                                               "probes": "unchanged", "checkpointed": True}
    if config.gdn_segment_tokens > 0:
        from mesh.model.gdn2 import install_segmentation

        try:
            detail = install_segmentation(config.gdn_segment_tokens)
        except Exception as exc:
            raise LongContextConfigError(
                f"gdn_segment_tokens={config.gdn_segment_tokens} requested but the GDN2 "
                f"segmentation did not install: {type(exc).__name__}: {exc}") from exc
        active.append("gdn_segment_tokens")
        implementations["gdn_segment_tokens"] = detail
    return tuple(active), implementations


def install(resolved: Resolved, *, batch_size: int, grad_accum_steps: int,
            env: Mapping[str, str] | None = None, export: bool = True) -> Receipt:
    """Validate, export, activate and pin. Raises :class:`LongContextConfigError`
    when a requested feature is not active or a dependency identity differs.

    ``env`` defaults to ``os.environ``; exports go to ``os.environ`` (the
    construction-time latches read it) unless ``export=False``."""
    global _ACTIVE, _EXPORT_BACKUP
    environ = os.environ if env is None else env
    config = resolved.config
    if _ACTIVE is not None:
        raise LongContextConfigError(
            "a long-context configuration is already installed in this process "
            "(one-shot at startup; tests call reset())")
    warnings = validate(config, batch_size=batch_size, grad_accum_steps=grad_accum_steps,
                        env=environ, grad_accum_hint=resolved.grad_accum)
    backup: dict[str, str | None] = {}
    if export:
        # Before any construction-time latch (MESH_ACT_CHECKPOINT in
        # MeshModel.__init__, MESH_GDN2_DISABLE_RECOMPUTE at GDN2 load, the
        # trainer's MESH_MICROBATCH_CUDAGRAPH reads) can observe the old value.
        # The GDN2 load below reads MESH_GDN2_DISABLE_RECOMPUTE, so the
        # exports must precede the dependency probe; a failure rolls them back.
        backup = {key: os.environ.get(key) for key in resolved.exports}
        for key, value in resolved.exports.items():
            os.environ[key] = value
    try:
        need_gdn2 = config.gdn_segment_tokens > 0 or config.gdn2_lifetime
        identity = config.is_baseline() and not resolved.exports
        if identity:
            # The ordinary path pins nothing: no dependency probing, no imports
            # (Triton / CCE / GDN2 load when the trainer would have loaded them).
            dependencies: dict[str, Any] = {}
        else:
            try:
                dependencies = dependency_identities(need_gdn2=need_gdn2)
            except Exception as exc:
                raise LongContextConfigError(
                    f"long-context dependency identity could not be established: "
                    f"{type(exc).__name__}: {exc}") from exc
        if config.gdn2_lifetime and dependencies.get("gdn2_chunk_sha256") != GDN2_LIFETIME_CHUNK_SHA256:
            raise LongContextConfigError(
                "gdn2_lifetime requested but the loaded chunk_gdn2.py "
                f"({dependencies.get('gdn2_chunk_path')}) has sha256 "
                f"{dependencies.get('gdn2_chunk_sha256')}, expected {GDN2_LIFETIME_CHUNK_SHA256}; "
                f"apply {GDN2_LIFETIME_PATCH} with ops/fleet/gdn2_lifetime_patch.py"
            )
        active, implementations = _activate(config)
        if config.gdn2_lifetime:
            active = (*active, "gdn2_lifetime")
            implementations["gdn2_lifetime"] = {"chunk_gdn2_sha256": GDN2_LIFETIME_CHUNK_SHA256}
        missing = [f for f in config.features() if f not in active]
        if missing:
            raise LongContextConfigError(
                f"requested long-context features did not activate: {', '.join(missing)}")
    except BaseException:
        # Failure-atomic: no partial activation, no leaked exports (a later
        # resolve would read them back as legacy settings). An installed GDN2
        # segmentation wrapper cannot be undone; the process exits anyway.
        _restore_env(backup)
        _clear_hooks()
        raise
    _ACTIVE = config
    _EXPORT_BACKUP = backup
    local_world = environ.get("LOCAL_WORLD_SIZE") or environ.get("WORLD_SIZE")
    rank_tokens = int(batch_size) * int(grad_accum_steps) * config.seq_len
    launch = {"batch_size": int(batch_size), "grad_accum_steps": int(grad_accum_steps),
              "preset_grad_accum": resolved.grad_accum,
              "rank_tokens_per_update": rank_tokens,
              "local_world_size": int(local_world) if local_world else None,
              "node_tokens_per_update": rank_tokens * int(local_world) if local_world else None}
    return Receipt(config=config, sources=dict(resolved.sources), exports=dict(resolved.exports),
                   active=tuple(active), implementations=implementations,
                   dependencies=dependencies, launch=launch, warnings=tuple(warnings))


def configure_from_launch(*, preset: str | None, seq_len: int, batch_size: int,
                          grad_accum_steps: int, env: Mapping[str, str] | None = None) -> Receipt:
    """The trainer's one call: resolve + install."""
    environ = os.environ if env is None else env
    resolved = resolve(seq_len=seq_len, preset=preset, env=environ)
    return install(resolved, batch_size=batch_size, grad_accum_steps=grad_accum_steps, env=environ)


def _restore_env(backup: Mapping[str, str | None]) -> None:
    for key, previous in backup.items():
        if previous is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = previous


def _clear_hooks() -> None:
    attention = sys.modules.get("mesh.model.attention")
    if attention is not None:
        attention.set_fused_rope(None, None)
        attention.set_index_score_tile(0, None)


def reset() -> None:
    """Uninstall the active configuration (tests): clears the attention hooks
    and restores the environment entries the install exported. An installed
    GDN2 segmentation wrapper is not undone."""
    global _ACTIVE, _EXPORT_BACKUP
    _ACTIVE = None
    _restore_env(_EXPORT_BACKUP)
    _EXPORT_BACKUP = {}
    _clear_hooks()


def feature_modules_loaded() -> tuple[str, ...]:
    return tuple(name for name in FEATURE_MODULES if name in sys.modules)
