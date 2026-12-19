"""Launch-time state registry (STATELESS_FLEET.md §3) -- A0, REPORT-ONLY.

Partitions ALL model/runtime state into four classes:

  1. ``lane-owned``         -- a live cross-box sync lane carries it (which
                               lane comes from ``family_plan.active_plan()``,
                               NEVER the static PLAN table: live remaps such
                               as gdn2->csrda must be honored at call time).
  2. ``immutable-genesis``  -- config-constant for the generation; hashed
                               into the genesis manifest (fixed LoRA
                               projections ``B_up``/``B_down`` from
                               lora_expert.OneSidedLoRAExpertMLP,
                               ``_FactoredLinear.base_weight``, and any
                               ``requires_grad=False`` parameter that is
                               config-constant, e.g. S1 frozen families).
  3. ``disposable``         -- self-healing / derived / warm-start: router
                               load stats, ``qb_beta`` (ONLY under quantile
                               mode -- classed by effective router config),
                               ``expert_bias`` frozen under quantile mode,
                               MSA sparse-readiness buffers while their gate
                               is off, RoPE/derived ``persistent=False``
                               caches, node-local surrogate heads.
  4. ``progress-protocol``  -- the §2 progress clock, cursors, assignment
                               chain, ``last_restart_version``. No
                               ``state_dict`` key lands here today; the
                               class exists for DECLARED runtime schemas.

Everything else is UNCLASSIFIED, and printing that full list is the whole
point of the exercise.

Reflection cannot discover lazy Python state (router ``_ema_initialized``
and friends), so every runtime state holder is expected to declare its own
schema via :func:`register_runtime_state`; a static seed list for the known
holders ships below, taken from STATELESS_FLEET.md §0/§2/§3.

A0 contract: :func:`report` runs report-only for one full generation and
NEVER raises -- any internal failure degrades to a printed warning. Nothing
here may gate a launch.

The name-matching predicates are REIMPLEMENTED from the live selector
functions in scripts/experiment_local_parallax_c_sweep.py (the module is a
script and cannot be imported): _is_router/_is_latent/... around lines
391-664, _is_recurrent_core_bulk/_is_msa_index/... around 1321-1389, and
_is_residual_control/_is_norm/_is_sync_partition_remainder around
5746-5804. Keep them in sync with the script; the report-only generation is
what surfaces drift.
"""

from __future__ import annotations

import json
import os

from typing import Any, Iterable, Mapping

# ---------------------------------------------------------------------------
# Classes
# ---------------------------------------------------------------------------

LANE_OWNED = "lane-owned"
IMMUTABLE_GENESIS = "immutable-genesis"
DISPOSABLE = "disposable"
PROGRESS_PROTOCOL = "progress-protocol"
UNCLASSIFIED = "unclassified"

CLASSES = (LANE_OWNED, IMMUTABLE_GENESIS, DISPOSABLE, PROGRESS_PROTOCOL)


# ---------------------------------------------------------------------------
# Selector predicates (reimplemented; see module docstring for provenance)
# ---------------------------------------------------------------------------


def _is_router(name: str) -> bool:
    return ".router." in name


def _is_latent(name: str) -> bool:
    return ".latent_down." in name or ".latent_up." in name


def _is_routed_expert(name: str) -> bool:
    return ".experts." in name and ".shared_experts." not in name


def _is_shared_expert(name: str) -> bool:
    return ".shared_experts." in name


def _is_expert_family_core(name: str) -> bool:
    return ".expert_family_cores." in name


def _is_expert(name: str) -> bool:
    return _is_routed_expert(name) or _is_shared_expert(name)


def _is_surrogate(name: str) -> bool:
    return "surrogate" in name or "_surr_" in name


def _is_embedding_or_lm_head_param(name: str) -> bool:
    return name.startswith("embed.") or name.startswith("lm_head.")


def _is_residual_control(name: str) -> bool:
    return (
        name.startswith("mhc.")
        or name.startswith("block_attn_res.")
        or name.startswith("block_attn_res_gates.")
    )


def _is_norm(name: str) -> bool:
    if _is_residual_control(name):
        return False
    return (
        name.endswith(".norm.weight")
        or name.endswith(".kv_latent_norm.weight")
        or name.startswith("final_norm.")
    )


def _is_latent_shared_mixer(name: str) -> bool:
    return ".latent_shared_mixer." in name or name.endswith(".latent_shared_gate")


def _is_atlas_memory(name: str) -> bool:
    return name.startswith("atlas_memory_addons.")


def _is_gdn2(name: str) -> bool:
    if not name.startswith("layers.") or ".latent_shared_mixer." in name:
        return False
    return (
        "._fast_impl." in name
        or ".decay_proj." in name
        or ".erase_proj." in name
        or ".write_proj." in name
    )


def _is_m2rnn(name: str) -> bool:
    return name.startswith("layers.") and ".m2rnn." in name


def _is_recurrent_addon(name: str) -> bool:
    return (
        _is_gdn2(name)
        or _is_m2rnn(name)
        or _is_latent_shared_mixer(name)
        or _is_atlas_memory(name)
    )


def _is_standalone_norm(name: str) -> bool:
    return _is_norm(name) and not _is_recurrent_addon(name)


def _is_msa_index(name: str) -> bool:
    if not name.startswith("layers."):
        return False
    return (
        ".index_q_down." in name
        or ".index_q_up." in name
        or ".index_k_down." in name
        or ".index_k_up." in name
    )


def _is_recurrent_dyn_scalar(name: str) -> bool:
    if not name.startswith("layers."):
        return False
    if ".latent_shared_mixer." in name:
        return False
    return (
        "._fast_impl.A_log" in name
        or "._fast_impl.dt_bias" in name
        or "._fast_impl.g_proj.1.bias" in name
        or "._fast_impl.o_norm." in name
        or ".m2rnn.g_norm." in name
        or ".m2rnn.decay_gate.A_log" in name
        or ".m2rnn.decay_gate.dt_bias" in name
        or name.endswith(".m2rnn.D")
        or (
            "._fast_impl." in name
            and not name.endswith(".weight")
            and "conv1d" not in name
        )
        or (
            ".m2rnn." in name
            and not name.endswith(".weight")
            and "conv1d" not in name
            and ".m2rnn.state_weight" not in name
        )
        or name.endswith(".decay_proj.bias")
        or name.endswith(".erase_proj.bias")
        or name.endswith(".write_proj.bias")
    )


def _is_recurrent_gate_fn(name: str) -> bool:
    if not name.startswith("layers."):
        return False
    if ".latent_shared_mixer." in name:
        return False
    if not name.endswith(".weight"):
        return False
    return (
        "._fast_impl.f_proj." in name
        or "._fast_impl.e_proj." in name
        or "._fast_impl.c_proj." in name
        or "._fast_impl.b_proj." in name
        or "._fast_impl.w_proj." in name
        or "._fast_impl.g_proj." in name
        or ".m2rnn.input_projection." in name
        or ".m2rnn.decay_gate." in name
        or ".decay_proj.weight" in name
        or ".erase_proj." in name
        or ".write_proj." in name
    ) and not _is_recurrent_dyn_scalar(name)


def _is_recurrent_obs(name: str) -> bool:
    if not name.startswith("layers."):
        return False
    if ".latent_shared_mixer." in name:
        return False
    if not name.endswith(".weight"):
        return False
    return (
        "._fast_impl.q_proj." in name
        or "._fast_impl.k_proj." in name
        or "._fast_impl.v_proj." in name
        or "._fast_impl.o_proj." in name
        or ".m2rnn.output_projection." in name
    ) and not _is_recurrent_dyn_scalar(name)


def _is_recurrent_transition(name: str) -> bool:
    if not name.startswith("layers."):
        return False
    if ".latent_shared_mixer." in name:
        return False
    if not name.endswith(".weight"):
        return False
    return (
        "._fast_impl.f_proj." in name
        or "._fast_impl.e_proj." in name
        or "._fast_impl.c_proj." in name
        or "._fast_impl.b_proj." in name
        or "._fast_impl.k_proj." in name
        or "._fast_impl.g_proj." in name
        or ".m2rnn.input_projection." in name
        or ".m2rnn.decay_gate." in name
        or ".decay_proj.weight" in name
        or ".erase_proj." in name
    ) and not _is_recurrent_dyn_scalar(name)


def _is_recurrent_content(name: str) -> bool:
    if not name.startswith("layers."):
        return False
    if ".latent_shared_mixer." in name:
        return False
    if not name.endswith(".weight"):
        return False
    return (
        "._fast_impl.q_proj." in name
        or "._fast_impl.v_proj." in name
        or "._fast_impl.o_proj." in name
        or "._fast_impl.w_proj." in name
        or ".m2rnn.output_projection." in name
        or ".write_proj." in name
    ) and not _is_recurrent_dyn_scalar(name)


def _is_recurrent_core_bulk(name: str) -> bool:
    if not name.startswith("layers."):
        return False
    if ".latent_shared_mixer." in name:
        return False
    return (
        ".m2rnn.state_weight" in name
        or ".m2rnn.conv1d." in name
        or "._fast_impl.q_conv1d." in name
        or "._fast_impl.k_conv1d." in name
        or "._fast_impl.v_conv1d." in name
    )


# Selectors resolvable by pure name matching. The hybrid-pattern selectors
# (sliding_attention / global_attention) need the layer-type table the
# trainer builds from the actual pattern; the registry cannot know it. That
# is fine for LANE attribution because backbone_sparse's selector union
# (sliding + global + embedding + sync_remainder + recurrent_addons) is by
# construction the complement of every tight family over trainable
# non-surrogate params -- so backbone_sparse is resolved as the catch-all
# family (the one carrying ``sync_remainder``) instead of per-selector.
_SELECTOR_FNS = {
    "router": _is_router,
    "latent": _is_latent,
    "expert": _is_expert,
    "shared_expert": _is_shared_expert,
    "expert_family_core": _is_expert_family_core,
    "embedding": _is_embedding_or_lm_head_param,
    "residual_control": _is_residual_control,
    "norm": _is_norm,
    "standalone_norm": _is_standalone_norm,
    "msa_index": _is_msa_index,
    "recurrent_addons": _is_recurrent_addon,
    "recurrent_gate_fn": _is_recurrent_gate_fn,
    "recurrent_obs": _is_recurrent_obs,
    "recurrent_transition": _is_recurrent_transition,
    "recurrent_content": _is_recurrent_content,
    "recurrent_dyn_scalar": _is_recurrent_dyn_scalar,
    "recurrent_core_bulk": _is_recurrent_core_bulk,
    "latent_shared_mixer": _is_latent_shared_mixer,
    "atlas_memory": _is_atlas_memory,
}

_CATCHALL_SELECTOR = "sync_remainder"


def _load_active_plan(warnings: list) -> tuple | None:
    """The plan in force, honoring live remaps -- NEVER the static PLAN.

    Import order mirrors the trainer's cross-box coverage guard: the bare
    ``family_plan`` module (deployed px dir on sys.path) first, the in-tree
    ``px.family_plan`` as the dev/test fallback. Report-only: a missing
    module degrades to a warning + everything lane-shaped UNCLASSIFIED.
    """
    active = None
    try:
        from family_plan import active_plan as active  # type: ignore
    except Exception:
        try:
            from px.family_plan import active_plan as active  # type: ignore
        except Exception as exc:
            warnings.append(
                f"family_plan import failed ({type(exc).__name__}: {exc}); "
                "lane resolution unavailable -- lane-shaped keys will report "
                "UNCLASSIFIED"
            )
            return None
    try:
        return tuple(active())
    except Exception as exc:  # report-only: never raise
        warnings.append(
            f"active_plan() failed ({type(exc).__name__}: {exc}); lane "
            "resolution unavailable"
        )
        return None


def _lane_for(name: str, plan: tuple | None, warnings: list) -> str | None:
    """Resolve which active_plan family (lane) claims a trainable param.

    Tight families take precedence over the catch-all sparse lane, mirroring
    MESH_PX_TIGHT_FAMILY_PRECEDENCE semantics in the trainer.
    """
    if plan is None or _is_surrogate(name):
        return None
    catchall = None
    for family in plan:
        selectors = tuple(getattr(family, "selectors", ()) or ())
        if _CATCHALL_SELECTOR in selectors:
            if catchall is None:
                catchall = family
            continue
        for selector in selectors:
            fn = _SELECTOR_FNS.get(selector)
            if fn is None:
                key = f"unknown selector {selector!r}"
                if key not in warnings:
                    warnings.append(
                        f"{key} in family {getattr(family, 'name', '?')!r} "
                        "(treated unmatched, like the coverage guard)"
                    )
                continue
            try:
                if fn(name):
                    return str(family.name)
            except Exception:
                continue
    if catchall is not None:
        return str(catchall.name)
    return None


# ---------------------------------------------------------------------------
# Model-key classification rules
# ---------------------------------------------------------------------------

# lora_expert.OneSidedLoRAExpertMLP fixed random projections (lines 117-126)
# and gdn2._FactoredLinear.base_weight: config-constant buffers seeded from a
# shared generator -- genesis-manifest material.
_GENESIS_BUFFER_LEAVES = frozenset({"B_up", "B_down", "base_weight"})

# Router load stats + QB accumulators (mesh/model/router.py registrations).
_ROUTER_STAT_LEAVES = frozenset(
    {
        "qb_beta_accum",
        "qb_beta_count",
        "expert_load_counts",
        "expert_gate_mass",
        "consecutive_underload",
        "routing_entropy",
        "activation_freq_ema",
    }
)

# Packed expert bank buffers owned by the expert lane (STATELESS_FLEET §3:
# "packed_w/alpha are buffers owned by the expert lane"; carry rides the
# bank; versions are protocol state declared runtime-side).
_EXPERT_BANK_LEAVES = frozenset({"packed_w", "alpha", "alphas", "carry"})

_EXPERT_LANE_NAME = "routed_experts"
_QB_LANE_NAME = "bar_load_qb"


def _router_mode(modules: Mapping[str, Any], key: str) -> str | None:
    """Effective load-balancing mode for the module owning ``key``."""
    prefix = key.rsplit(".", 1)[0] if "." in key else ""
    mode = getattr(modules.get(prefix), "load_balancing", None)
    if isinstance(mode, str):
        return mode
    for module in modules.values():
        mode = getattr(module, "load_balancing", None)
        if isinstance(mode, str):
            return mode
    return None


def _classify_model_key(
    name: str,
    *,
    is_param: bool,
    requires_grad: bool,
    in_state_dict: bool,
    modules: Mapping[str, Any],
    plan: tuple | None,
    warnings: list,
) -> tuple[str, str | None, str]:
    """Return (class, lane, reason) for one model state key."""
    leaf = name.rsplit(".", 1)[-1]

    if leaf in _GENESIS_BUFFER_LEAVES and not is_param:
        return (
            IMMUTABLE_GENESIS,
            None,
            "fixed projection / factored base (genesis manifest)",
        )

    if leaf == "expert_bias":
        mode = _router_mode(modules, name)
        prefix = name.rsplit(".", 1)[0] if "." in name else ""
        if mode == "adaptive_bias" and getattr(modules.get(prefix), "router_avg_family", False):
            # NEXT.md section 3: the balancing bias rides the router_avg trunk
            # family with the gates (averaged fleet-wide every H=24 round).
            return (LANE_OWNED, "trunk_router_avg", "router_avg family: averaged on the router trunk fragment")
        if mode == "adaptive_bias":
            warnings.append(
                "expert_bias under adaptive_bias mode is lane-required but "
                f"the {_QB_LANE_NAME!r} lane is NOT WIRED (empty selectors)"
            )
            return (
                LANE_OWNED,
                _QB_LANE_NAME,
                "adaptive-bias mode: lane-required by effective config",
            )
        reason = "frozen under quantile mode (effective config)"
        if mode is None:
            reason = "router mode undetermined; assumed quantile (frozen)"
        return DISPOSABLE, None, reason

    if leaf == "qb_beta":
        mode = _router_mode(modules, name)
        if mode in (None, "quantile"):
            return (
                DISPOSABLE,
                None,
                "QB dual EMA: disposable ONLY under quantile mode; re-enable "
                "requires the QB round cursor fast-forwarded (§3)",
            )
        return UNCLASSIFIED, None, f"qb_beta under mode={mode!r}"

    if leaf in _ROUTER_STAT_LEAVES:
        return DISPOSABLE, None, "router load/telemetry statistic"

    if leaf.startswith("_sparse_readiness_"):
        if os.environ.get("MESH_MSA_READINESS_GATE", "0") == "1":
            # Review A0 #16: with the gate ON this state is lane-required
            # and no lane exists; counting it disposable would leave the
            # summary falsely green. It is UNCLASSIFIED, not merely warned
            # about.
            return (
                UNCLASSIFIED,
                None,
                "MSA sparse-readiness state with MESH_MSA_READINESS_GATE=1: "
                "lane-required, no readiness lane exists (STATELESS_FLEET §3)",
            )
        return (
            DISPOSABLE,
            None,
            "MSA sparse-readiness state (disposable while the readiness "
            "gate is off)",
        )

    if _is_surrogate(name):
        return (
            DISPOSABLE,
            None,
            "node-local surrogate state (excluded from every lane by design)",
        )

    if is_param:
        if not requires_grad:
            return (
                IMMUTABLE_GENESIS,
                None,
                "requires_grad=False config-constant (S1 frozen class)",
            )
        lane = _lane_for(name, plan, warnings)
        if lane is not None:
            return LANE_OWNED, lane, "active_plan selector match"
        return UNCLASSIFIED, None, "trainable param matched no plan family"

    if _is_expert(name) and leaf in _EXPERT_BANK_LEAVES:
        return (
            LANE_OWNED,
            _EXPERT_LANE_NAME,
            "packed expert bank buffer (expert lane owns packed_w/alpha)",
        )

    if not in_state_dict:
        return (
            DISPOSABLE,
            None,
            "persistent=False derived cache (RoPE class: rebuilt from "
            "hashed construction inputs)",
        )

    return UNCLASSIFIED, None, "buffer matched no rule"


# ---------------------------------------------------------------------------
# DECLARED-RUNTIME section
# ---------------------------------------------------------------------------

# Static seed list for the known runtime state holders, per STATELESS_FLEET
# §0 (canonical base vs discarded suffix), §2 (progress clock), §3 (classes)
# and §4.7 (aux default). Holders should supersede these with their own
# register_runtime_state() declarations; identical (provider, key) wins to
# the registration.
_SEED_RUNTIME_STATE: tuple[tuple[str, str, str, str | None, str], ...] = (
    (
        "csrda",
        "references[fragment]",
        LANE_OWNED,
        "backbone_sparse",
        "canonical base: last fleet-agreed refs (bf16, live apply ABI)",
    ),
    (
        "csrda",
        "outer_momentum[fragment]",
        LANE_OWNED,
        "backbone_sparse",
        "canonical base: full fp32 outer momentum",
    ),
    (
        "csrda",
        "error_feedback_debt",
        DISPOSABLE,
        None,
        "explicit discarded suffix (EF/debt: delayed, never lost)",
    ),
    (
        "csrda",
        "live_param_delta",
        DISPOSABLE,
        None,
        "trainer live state beyond the base -- discarded suffix",
    ),
    (
        "tree",
        "references[plane]",
        LANE_OWNED,
        "tree",
        "per-plane committed references (router W6, norms/msa/scalars W24)",
    ),
    (
        "tree",
        "round_cursors[plane]",
        PROGRESS_PROTOCOL,
        None,
        "§2 cursor vector -- snapshot-carried",
    ),
    (
        "expert_banks",
        "packed_w[expert]",
        LANE_OWNED,
        _EXPERT_LANE_NAME,
        "owner-authoritative packed ternary base",
    ),
    (
        "expert_banks",
        "alpha[expert]",
        LANE_OWNED,
        _EXPERT_LANE_NAME,
        "quantizer alphas -- expert-lane buffers",
    ),
    (
        "expert_banks",
        "carry[expert]",
        LANE_OWNED,
        _EXPERT_LANE_NAME,
        "canonical carry factors ride the bank",
    ),
    (
        "expert_banks", "fold_cadence", PROGRESS_PROTOCOL, None,
        "versioned reference-token policy history; bridge checkpoint, runtime state and expert hydration",
    ),
    (
        "expert_banks",
        "versions[expert]",
        PROGRESS_PROTOCOL,
        None,
        "per-expert last_restart_version -- durable protocol state (§2)",
    ),
    (
        "qb_cross_box",
        "offset",
        DISPOSABLE,
        None,
        "aux warm-start (§4.7); committed qb_targets mean rides tree lane",
    ),
    (
        "qb_cross_box",
        "round_cursor",
        PROGRESS_PROTOCOL,
        None,
        "history-dependent; MUST fast-forward before QB re-enables (§3)",
    ),
    (
        "evidence",
        "inbox[expert]",
        DISPOSABLE,
        None,
        "composer rank-16 evidence re-arrives; retained-cohort semantics "
        "are A1 WAL scope (§4.5)",
    ),
    (
        "progress",
        "batch_ramp_identity",
        PROGRESS_PROTOCOL,
        None,
        "§2 progress clock: batch-ramp + schedule identity",
    ),
    (
        "progress",
        "step_token_lr_clock",
        PROGRESS_PROTOCOL,
        None,
        "§2 canonical progress clock (completed step, served-token/LR)",
    ),
    (
        "progress",
        "assignment_chain",
        PROGRESS_PROTOCOL,
        None,
        "§2/§3 class 4 -- snapshot-carried",
    ),
    (
        "tier1_consensus",
        "intra_node_state",
        DISPOSABLE,
        None,
        "TIER1 + pre-step-lowrank intra-node consensus (§3 class 3)",
    ),
    (
        "rng",
        "per_box_rng",
        DISPOSABLE,
        None,
        "explicit discarded suffix",
    ),
    (
        "router",
        "_ema_initialized[module]",
        DISPOSABLE,
        None,
        "lazy Python EMA warm-start flag (mesh/model/router.py:322) -- "
        "reflection cannot discover it; first forward re-seeds "
        "activation_freq_ema, so a fresh False is self-healing",
    ),
)

# Dynamic registrations: (provider, key) -> declaration dict.
_RUNTIME_REGISTRATIONS: dict[tuple[str, str], dict] = {}


def register_runtime_state(
    provider: str,
    keys: Iterable[str] | str,
    cls: str,
    *,
    lane: str | None = None,
    note: str = "",
) -> None:
    """Declare runtime-held state (schema only -- pure metadata, no
    serialization, no quiescence). Report-only: an unknown class coerces to
    UNCLASSIFIED instead of raising. Re-registering a (provider, key)
    replaces the previous declaration (and shadows the seed entry)."""
    if isinstance(keys, str):
        keys = (keys,)
    cls = str(cls)
    coerced = cls if cls in CLASSES else UNCLASSIFIED
    for key in keys:
        _RUNTIME_REGISTRATIONS[(str(provider), str(key))] = {
            "provider": str(provider),
            "key": str(key),
            "cls": coerced,
            "lane": lane,
            "note": (
                note
                if cls == coerced
                else (f"unknown class {cls!r} coerced; " + note).strip("; ")
            ),
        }


def _reset_runtime_state() -> None:
    """Test hook: drop dynamic registrations (seeds always remain)."""
    _RUNTIME_REGISTRATIONS.clear()


def _runtime_declarations() -> list[dict]:
    merged: dict[tuple[str, str], dict] = {}
    for provider, key, cls, lane, note in _SEED_RUNTIME_STATE:
        merged[(provider, key)] = {
            "provider": provider,
            "key": key,
            "cls": cls,
            "lane": lane,
            "note": note,
        }
    merged.update(_RUNTIME_REGISTRATIONS)
    return [merged[k] for k in sorted(merged)]


# ---------------------------------------------------------------------------
# The report
# ---------------------------------------------------------------------------


def _tensor_stats(value: Any) -> tuple[int, int]:
    try:
        numel = int(value.numel())
        return numel, numel * int(value.element_size())
    except Exception:
        return 0, 0


def _classify_model(model: Any, warnings: list) -> tuple[dict[str, dict], bool]:
    entries: dict[str, dict] = {}
    plan = _load_active_plan(warnings)
    try:
        modules = dict(model.named_modules())
    except Exception:
        modules = {}
    try:
        requires_grad = {
            name: bool(param.requires_grad)
            for name, param in model.named_parameters()
        }
    except Exception:
        requires_grad = {}
    # Review A0 #12: NEVER call model.state_dict() here. Production installs
    # state-dict hooks (mesh/model/moe_grouped.py:425) which execute
    # arbitrary code and synthesize per-expert view keys; the registry's
    # contract is pure metadata. Walk named_parameters() + named_buffers()
    # DIRECTLY -- neither fires state-dict hooks. Tradeoff, stated in the
    # report: hook-SYNTHESIZED keys are invisible to this walk; the module
    # count with registered hooks is surfaced below via _state_dict_hooks
    # inspection so the blind spot is never silent.
    try:
        params = {
            name: param
            for name, param in model.named_parameters()
            if param is not None
        }
    except Exception as exc:
        warnings.append(
            f"model.named_parameters() failed ({type(exc).__name__}: {exc})"
        )
        params = {}
    try:
        buffers = {
            name: buf for name, buf in model.named_buffers() if buf is not None
        }
    except Exception:
        buffers = {}
    # Persistent vs persistent=False from module metadata (the same field
    # state_dict consults), never from state_dict output.
    non_persistent: set[str] = set()
    hooked_modules = 0
    for mod_name, module in modules.items():
        prefix = f"{mod_name}." if mod_name else ""
        for buf_name in getattr(module, "_non_persistent_buffers_set", ()) or ():
            non_persistent.add(f"{prefix}{buf_name}")
        if getattr(module, "_state_dict_hooks", None) or getattr(
            module, "_state_dict_pre_hooks", None
        ):
            hooked_modules += 1
    if hooked_modules:
        warnings.append(
            "hook-synthesized state_dict keys are NOT walked (the registry "
            "reads named_parameters()/named_buffers() directly and never "
            f"executes state-dict hooks); {hooked_modules} module(s) have "
            "state-dict hooks registered (_state_dict_hooks inspection)"
        )

    # Params first (always persistent), then buffers with persistence taken
    # from module metadata -- the partition is over ALL tensor state.
    all_keys: dict[str, tuple[Any, bool]] = {}
    for name, value in params.items():
        all_keys[name] = (value, True)
    for name, value in buffers.items():
        if name not in all_keys:
            all_keys[name] = (value, name not in non_persistent)

    for name, (value, in_state_dict) in all_keys.items():
        is_param = name in requires_grad
        cls, lane, reason = _classify_model_key(
            name,
            is_param=is_param,
            requires_grad=requires_grad.get(name, False),
            in_state_dict=in_state_dict,
            modules=modules,
            plan=plan,
            warnings=warnings,
        )
        numel, nbytes = _tensor_stats(value)
        entries[name] = {
            "cls": cls,
            "lane": lane,
            "reason": reason,
            "is_param": is_param,
            "requires_grad": requires_grad.get(name, False),
            "in_state_dict": in_state_dict,
            "numel": numel,
            "bytes": nbytes,
        }

    return entries, plan is not None


def report(model: Any, *, print_fn: Any = print) -> dict:
    """Print the full launch-time state partition; return it as a dict.

    NEVER raises (A0 report-only contract): any failure degrades to a
    printed warning and a partial dict.
    """
    try:
        return _report(model, print_fn=print_fn)
    except Exception as exc:  # never past a printed warning
        try:
            print_fn(
                "state_registry: WARNING report failed (non-fatal, "
                f"report-only): {type(exc).__name__}: {exc}"
            )
        except Exception:
            pass
        return {"error": f"{type(exc).__name__}: {exc}"}


def _report(model: Any, *, print_fn: Any) -> dict:
    warnings: list = []
    entries, plan_available = _classify_model(model, warnings)
    runtime = _runtime_declarations()

    if os.environ.get("MESH_MSA_READINESS_GATE", "0") == "1" and any(
        key.rsplit(".", 1)[-1].startswith("_sparse_readiness_")
        for key in entries
    ):
        warnings.append(
            "MESH_MSA_READINESS_GATE=1: readiness state is counted "
            "UNCLASSIFIED (lane-required, no readiness lane exists); "
            "STATELESS_FLEET §3 says such arms must refuse until readiness "
            "becomes a lane (report-only this generation)"
        )

    per_class: dict[str, dict] = {
        cls: {"count": 0, "numel": 0, "bytes": 0}
        for cls in (*CLASSES, UNCLASSIFIED)
    }
    per_lane: dict[str, dict] = {}
    unclassified: list[str] = []
    for name, info in sorted(entries.items()):
        bucket = per_class[info["cls"]]
        bucket["count"] += 1
        bucket["numel"] += info["numel"]
        bucket["bytes"] += info["bytes"]
        if info["cls"] == LANE_OWNED:
            lane = str(info["lane"])
            lane_bucket = per_lane.setdefault(
                lane, {"count": 0, "numel": 0, "bytes": 0}
            )
            lane_bucket["count"] += 1
            lane_bucket["numel"] += info["numel"]
            lane_bucket["bytes"] += info["bytes"]
        elif info["cls"] == UNCLASSIFIED:
            unclassified.append(name)

    runtime_per_class: dict[str, int] = {}
    for decl in runtime:
        runtime_per_class[decl["cls"]] = runtime_per_class.get(decl["cls"], 0) + 1
    # Review A0 #13: runtime UNCLASSIFIED declarations count in the headline
    # summary -- a runtime holder declaring an unknown class must never
    # leave summary["unclassified"] falsely green at zero.
    runtime_unclassified = [
        f"{decl['provider']}.{decl['key']}"
        for decl in runtime
        if decl["cls"] == UNCLASSIFIED
    ]

    classified = sum(per_class[cls]["count"] for cls in CLASSES)
    summary = {
        "classified": classified,
        "unclassified": len(unclassified) + len(runtime_unclassified),
        "unclassified_model": len(unclassified),
        "unclassified_runtime": len(runtime_unclassified),
        "bytes": {
            cls: per_class[cls]["bytes"] for cls in (*CLASSES, UNCLASSIFIED)
        },
        "runtime_declared": len(runtime),
        "plan": "active" if plan_available else "unavailable",
    }

    print_fn(
        "==== state_registry: launch-time state partition "
        "(STATELESS_FLEET §3, A0 REPORT-ONLY) ===="
    )
    print_fn(
        f"state_registry: plan={'active_plan()' if plan_available else 'UNAVAILABLE'}"
    )
    for cls in (*CLASSES, UNCLASSIFIED):
        bucket = per_class[cls]
        print_fn(
            f"state_registry: {cls:<18} tensors={bucket['count']:<5} "
            f"elements={bucket['numel']:<12} bytes={bucket['bytes']}"
        )
    for lane in sorted(per_lane):
        bucket = per_lane[lane]
        print_fn(
            f"state_registry:   lane {lane:<18} tensors={bucket['count']:<5} "
            f"elements={bucket['numel']:<12} bytes={bucket['bytes']}"
        )
    print_fn(
        "state_registry: declared-runtime schemas "
        + json.dumps(runtime_per_class, sort_keys=True)
    )
    for decl in runtime:
        lane = f" lane={decl['lane']}" if decl["lane"] else ""
        print_fn(
            f"state_registry:   runtime {decl['provider']}.{decl['key']} -> "
            f"{decl['cls']}{lane} ({decl['note']})"
        )
    if unclassified:
        print_fn(
            f"state_registry: UNCLASSIFIED keys ({len(unclassified)}) -- "
            "the point of the exercise; classify or declare each before "
            "the fail-closed generation:"
        )
        for name in unclassified:
            info = entries[name]
            kind = "param" if info["is_param"] else "buffer"
            print_fn(
                f"state_registry:   UNCLASSIFIED {name} ({kind}, "
                f"bytes={info['bytes']}, {info['reason']})"
            )
    if runtime_unclassified:
        print_fn(
            f"state_registry: UNCLASSIFIED runtime declarations "
            f"({len(runtime_unclassified)}) -- counted in the summary:"
        )
        for name in runtime_unclassified:
            print_fn(f"state_registry:   UNCLASSIFIED runtime {name}")
    for warning in warnings:
        print_fn(f"state_registry: WARNING {warning}")
    print_fn("state_registry=" + json.dumps(summary, sort_keys=True))

    return {
        "entries": entries,
        "classes": per_class,
        "lanes": per_lane,
        "unclassified": unclassified,
        "unclassified_runtime": runtime_unclassified,
        "runtime": runtime,
        "warnings": warnings,
        "summary": summary,
        "plan_available": plan_available,
    }
