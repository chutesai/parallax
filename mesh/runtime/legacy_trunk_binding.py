"""Native Spark and MLX bindings to the legacy trunk home (TrunkLearner / TrunkClient).

This module reuses ``mesh.runtime.trunk_syncer.learner.TrunkLearner`` and
``mesh.runtime.trunk_client.TrunkClient`` unchanged. It supplies ONLY the
binding between those legacy trunk clients and the native Spark
(``spark_gb10`` / ``spark_native``, including ``optimized_recipe``) and MLX
(``MLXParticipant`` / ``ResidentSession``) learners' trunk tensors, safe
points, optimizer reset hooks, and step hooks.

Activation is strictly gated behind the authenticated run-policy choice
``trunk_authority == "legacy_home"`` validated by
``mesh.control.trunk_authority``.
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import logging
import os
import threading
import time
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch

from mesh.control import trunk_authority as _ta
from mesh.control import trunk_outage as _trunk_outage
from mesh.runtime.backbone.trunk_transport import RelayLearnerTransport


def _learner_key_ring(run_object: dict, auth_ctx: Any, participant_id: str, node_key_path: Any = None) -> Any:
    """The learner's epoch key ring under sealed content keys (content_key_service.EpochKeyRing).

    Evidence for the validators is the learner's quorum-signed admission record: the file its join
    wrote next to its node key (``admit-record.cbor``) or the one inside its session proof."""
    from mesh.control import content_keys as _content_keys
    from mesh.control.content_key_service import EpochKeyRing
    from mesh.wire import cbor as _cbor

    if auth_ctx is None or not getattr(auth_ctx, "seed", None):
        raise _content_keys.ContentKeyError(
            "REFUSED_CONTENT_KEY_NOT_ADMITTED: sealed content keys need the learner's node key (fleet_ed25519 trunk auth)")

    def _record_file() -> bytes:
        import os as _os
        for cand in (node_key_path, _os.environ.get("MESH_TRUNK_NODE_KEY_FILE"), _os.environ.get("MESH_NODE_VOLUME")):
            if not cand:
                continue
            base = Path(cand)
            path = (base if base.is_dir() else base.parent) / "admit-record.cbor"
            if path.is_file():
                return path.read_bytes()
        return b""

    asked = [0]

    def _evidence() -> bytes:
        # The record the join wrote first; a request that is refused is asked again (after the ring's
        # back-off) with the record of the session proof, then the file again, and so on.
        candidates = []
        on_file = _record_file()
        if on_file:
            candidates.append(on_file)
        provider = getattr(auth_ctx, "learner_proof_provider", None)
        try:
            proof = provider() if callable(provider) else None
            if proof:
                in_proof = bytes(_cbor.decode(bytes(proof))["admission_record_bytes"])
                if in_proof not in candidates:
                    candidates.append(in_proof)
        except Exception:  # noqa: BLE001 - no record in the proof
            pass
        if not candidates:
            return b""              # the validators refuse by name
        asked[0] += 1
        return candidates[(asked[0] - 1) % len(candidates)]

    return EpochKeyRing(run_object, role="learner", participant_id=participant_id, signer_seed=bytes(auth_ctx.seed),
                        evidence=_evidence)
from mesh.runtime.coupled_sparse_rda import (
    CoupledSparseRDAConfig,
    TensorFragmentView,
    assign_balanced_tensor_views,
)
from mesh.runtime.gdn2_scalar_names import (
    is_recurrent_core_bulk,
    is_recurrent_dyn_scalar,
)
from mesh.runtime.canonical_root import fragment_state_digest
from mesh.runtime.trunk_client import (
    TrunkClient,
    _get_digest_pool,
    _one_tensor_digest,
    fragment_digest_of,
    fragment_digests_parallel,
)
from mesh.runtime.trunk_syncer import checkpoint as _trunk_ckpt
from mesh.runtime.trunk_syncer import router_avg as _router_avg
from mesh.runtime.trunk_syncer import successor as _successor
from mesh.runtime.trunk_syncer.learner import (
    FragmentLayout,
    InstallReady,
    LearnerConfig,
    TrunkLearner,
    parse_density_schedule,
    reset_optimizer_slices,
)
from mesh.wire.status import DynError, DynStatus as D

logger = logging.getLogger(__name__)

_STAGED_JOURNAL_VERIFY_DISABLED: bool = False
_STAGED_JOURNAL_VERIFY_LOCK = threading.Lock()


def _disable_staged_journal_verify(exc: BaseException, *, fragments: int) -> None:
    """Latch off the staged ``_foreach_copy_`` read-back path for the process lifetime."""
    global _STAGED_JOURNAL_VERIFY_DISABLED
    with _STAGED_JOURNAL_VERIFY_LOCK:
        if _STAGED_JOURNAL_VERIFY_DISABLED:
            return
        _STAGED_JOURNAL_VERIFY_DISABLED = True
    msg = " ".join(str(exc).splitlines()).strip()
    reason = f"{type(exc).__name__}: {msg}" if msg else type(exc).__name__
    logger.warning(
        "JOURNAL_VERIFY_FALLBACK reason=%s fragments=%d",
        reason,
        int(fragments),
    )

__all__ = [
    "is_sensitive_trunk_name",
    "dense_sensitive_trunk_names",
    "mlx_to_canonical_name",
    "canonical_to_mlx_name",
    "extract_spark_trunk_params",
    "extract_mlx_trunk_params",
    "build_trunk_fragments",
    "learner_config_from_policy",
    "reset_spark_optimizer_slices",
    "reset_mlx_optimizer_slices",
    "LegacyTrunkAdapter",
    "SparkLegacyTrunkAdapter",
    "MLXLegacyTrunkAdapter",
    "LegacyTrunkClientAdapter",
    "attach_legacy_trunk_adapter",
]


# ---------------------------------------------------------------------------
# Canonical naming & classification shared between Spark and MLX
# ---------------------------------------------------------------------------

def mlx_to_canonical_name(name: str) -> str:
    """Map an MLX ResidentSession parameter name to the canonical Spark/PyTorch name."""
    if name.endswith(".shared_up.weight"):
        return name[:-len(".shared_up.weight")] + ".shared_experts.0.up_proj.weight"
    if name.endswith(".shared_down.weight"):
        return name[:-len(".shared_down.weight")] + ".shared_experts.0.down_proj.weight"
    return name


def canonical_to_mlx_name(name: str) -> str:
    """Inverse of ``mlx_to_canonical_name``."""
    if name.endswith(".shared_experts.0.up_proj.weight"):
        return name[:-len(".shared_experts.0.up_proj.weight")] + ".shared_up.weight"
    if name.endswith(".shared_experts.0.down_proj.weight"):
        return name[:-len(".shared_experts.0.down_proj.weight")] + ".shared_down.weight"
    return name


def is_sensitive_trunk_name(name: str) -> bool:
    """Classify a canonical trunk parameter as sensitive (``avg`` merge class).

    Matches the lambda trunk recipe: embeddings / lm_head, standalone norms
    (including ``*_norm.weight`` such as ``o_norm`` and ``kv_latent_norm``),
    residual-control scalars, routers, quantile betas, indexer projections, and
    recurrent dynamic scalars / depthwise conv1d weights (matching
    ``gdn2_scalar_names`` exactly).
    """
    low = str(name)
    if is_recurrent_dyn_scalar(low) or is_recurrent_core_bulk(low):
        return True
    if (
        low == "embed.weight"
        or low == "lm_head.weight"
        or low.endswith(".embed.weight")
        or low.endswith(".lm_head.weight")
        or "tok_embeddings" in low
    ):
        return True
    if (
        low == "final_norm.weight"
        or low.endswith(".norm.weight")
        or low.endswith("_norm.weight")
        or low.endswith("_norm.bias")
        or ".norm." in low
        or "rmsnorm" in low
    ):
        return True
    if "block_attn_res" in low or "logit_scale" in low:
        return True
    if _router_avg.family_name(low) or ".router." in low:
        return True
    if ".index_" in low:
        return True
    if (
        low.endswith(".A_log")
        or low.endswith(".dt_bias")
        or low.endswith(".D")
        or ".conv1d." in low
        or ".q_conv1d." in low
        or ".k_conv1d." in low
        or ".v_conv1d." in low
        or "._fast_impl.A_log" in low
        or "._fast_impl.dt_bias" in low
        or "._fast_impl.conv" in low
    ):
        return True
    return False


def dense_sensitive_trunk_names(params: Mapping[str, Any]) -> tuple[str, ...]:
    """Return canonical parameter names that must ride the dense (density=1.0)
    ``avg`` sub-lane under ``MESH_GDN2_SCALAR_SYNC=trunk_avg``."""
    return tuple(
        sorted(
            name
            for name in params
            if is_recurrent_dyn_scalar(str(name)) or is_recurrent_core_bulk(str(name))
        )
    )


# ---------------------------------------------------------------------------
# Trunk parameter extraction & balanced fragment partitioning
# ---------------------------------------------------------------------------

def _unwrap_spark_components(target: Any) -> tuple[Any, Any, Any, Any]:
    """Return ``(backend_or_native, bindings, model, trunk_optimizer)``.

    Supports:
    - real ``SparkAttachment`` (``.backend`` -> ``SparkBackend`` -> ``.bindings``)
    - real ``SparkBackend`` (``.bindings``, ``._safe_point``, ``.require_optimizer_boundary``)
    - legacy ``.native`` wrapper objects
    - direct ``LearnerBindings``
    """
    native = getattr(target, "backend", None)
    if native is None:
        native = getattr(target, "native", target)
    bindings = getattr(native, "bindings", None)
    if bindings is None and hasattr(target, "model") and hasattr(target, "state_objects"):
        bindings = target
        native = target
    if bindings is not None:
        model = bindings.model
        opt = None
        state_objects = getattr(bindings, "state_objects", None) or {}
        if "trunk_optimizer" in state_objects:
            opt = state_objects["trunk_optimizer"]
        elif hasattr(bindings, "trunk_optimizer"):
            opt = bindings.trunk_optimizer
        if hasattr(opt, "optimizer"):
            opt = opt.optimizer
        return native, bindings, model, opt
    raise TypeError(f"unsupported Spark learner target: {type(target).__name__}")


def _append_install_journal_records(
    journal_path: Path | None,
    install_history: list[dict[str, Any]],
    records: Sequence[dict[str, Any]],
) -> None:
    """Append install records with bounded in-memory history and size-rotated JSONL file."""
    install_history.extend(records)
    max_hist_raw = os.environ.get("MESH_TRUNK_INSTALL_HISTORY_MAX", "4096").strip()
    max_hist = max(0, int(max_hist_raw)) if max_hist_raw else 4096
    if max_hist > 0 and len(install_history) > max_hist:
        if hasattr(install_history, "popleft"):
            while len(install_history) > max_hist:
                install_history.popleft()
        else:
            del install_history[:-max_hist]
    if journal_path is None:
        return
    jp = Path(journal_path)
    jp.parent.mkdir(parents=True, exist_ok=True)
    max_bytes_raw = os.environ.get("MESH_TRUNK_JOURNAL_MAX_BYTES", str(16 << 20)).strip()
    max_bytes = max(0, int(max_bytes_raw)) if max_bytes_raw else (16 << 20)
    if max_bytes > 0 and jp.is_file():
        try:
            if jp.stat().st_size >= max_bytes:
                os.replace(jp, jp.with_name(f"{jp.name}.1"))
        except OSError:
            pass
    with jp.open("a", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, sort_keys=True) + "\n")
        fh.flush()
        os.fsync(fh.fileno())


def _spark_coordinator(bindings: Any) -> Any:
    numerics = getattr(bindings, "numerics", None)
    bridge = getattr(numerics, "bridge", None)
    coord = getattr(bridge, "coordinator", None)
    if coord is not None:
        return coord
    state_objects = getattr(bindings, "state_objects", None) or {}
    coord = state_objects.get("coordinator")
    if coord is not None:
        if not hasattr(coord, "runtimes") and hasattr(coord, "coordinator"):
            return coord.coordinator
        return coord
    coord = getattr(bindings, "coordinator", None)
    if coord is not None and not hasattr(coord, "runtimes") and hasattr(coord, "coordinator"):
        return coord.coordinator
    return coord


def _spark_adapter_param_ids(bindings: Any) -> set[int]:
    ids_set: set[int] = set()
    coordinator = _spark_coordinator(bindings)
    if coordinator is not None:
        for rt in getattr(coordinator, "runtimes", ()) or ():
            for p in getattr(rt, "parameters", ()) or ():
                ids_set.add(id(p))
    return ids_set


def _trunk_optimizer_param_ids(trunk_opt: Any) -> set[int]:
    ids_set: set[int] = set()
    if trunk_opt is None:
        return ids_set
    if hasattr(trunk_opt, "optimizer"):
        trunk_opt = trunk_opt.optimizer
    muon_ids = getattr(trunk_opt, "muon_parameter_ids", None)
    if muon_ids is not None:
        ids_set.update(int(pid) for pid in muon_ids)
    for obj in (trunk_opt, getattr(trunk_opt, "adamw", None), getattr(trunk_opt, "muon", None)):
        if obj is None:
            continue
        for attr in ("param_groups", "outer_param_groups"):
            groups = getattr(obj, attr, None)
            if groups:
                for group in groups:
                    for p in group.get("params", ()):
                        ids_set.add(id(p))
    return ids_set


def extract_spark_trunk_params(
    model: torch.nn.Module,
    *,
    adapter_ids: Sequence[int] | set[int] = (),
    router_family: bool = False,
) -> dict[str, torch.Tensor]:
    """Extract canonical trunk parameters from a native Spark model.

    Excludes expert adapter parameters (owned by the expert lane) and duplicate
    tied tensor aliases (PyTorch's ``named_parameters()`` deduplicates tied
    ``embed.weight`` / ``lm_head.weight``). Includes ``router.qb_beta`` buffers
    when ``router_family=True``, and includes ``router.expert_bias`` only on
    non-quantile router layers (quantile routers never read or update
    ``expert_bias``, keeping Spark and MLX fragment-23 layouts identical).
    """
    excluded = set(adapter_ids)
    seen_ids: set[int] = set()
    params: dict[str, torch.Tensor] = {}
    quantile_router_prefixes: set[str] = set()
    if router_family:
        for bname, _buf in model.named_buffers():
            if _router_avg.beta_name(bname) and bname.endswith("router.qb_beta"):
                quantile_router_prefixes.add(bname[: -len("router.qb_beta")])
    for name, param in model.named_parameters():
        pid = id(param)
        if pid in excluded or pid in seen_ids:
            continue
        if ".packed." in name or (".experts." in name and ".shared_experts." not in name):
            continue
        if getattr(param, "_router_faa_owned", False):
            continue
        if router_family and _router_avg.bias_name(name):
            prefix = name[: -len("router.expert_bias")] if name.endswith("router.expert_bias") else ""
            if prefix in quantile_router_prefixes:
                continue
            params[name] = param
            seen_ids.add(pid)
            continue
        if not param.requires_grad:
            continue
        params[name] = param
        seen_ids.add(pid)
    if router_family:
        for name, buf in model.named_buffers():
            if _router_avg.beta_name(name) and id(buf) not in seen_ids:
                params[name] = buf
                seen_ids.add(id(buf))
    if not params:
        raise ValueError("no trunk parameters found on Spark model")
    return params


def _mlx_array_to_torch_cpu(arr: Any) -> torch.Tensor:
    """Bit-preserving conversion of an MLX array (or numpy/torch tensor) to CPU torch.Tensor."""
    if torch.is_tensor(arr):
        return arr.detach().to(device="cpu").contiguous().clone()
    try:
        import mlx.core as mx  # type: ignore[import-not-found]
    except ModuleNotFoundError:
        mx = None
    if mx is not None and isinstance(arr, mx.array):
        mx.eval(arr)
        raw = mx.contiguous(arr).view(mx.uint8)
        mx.eval(raw)
        dtype_name = str(arr.dtype).split(".")[-1]
        torch_dtype = getattr(torch, dtype_name, None)
        if torch_dtype is None:
            raise TypeError(f"unsupported MLX dtype for trunk binding: {arr.dtype}")
        # One copy, straight out of the device array's memory (it was three: bytes, a
        # bytearray of them, then the clone; 4.6 GiB of scratch for the embedding alone).
        host = torch.from_numpy(np.asarray(raw).reshape(-1))
        if torch_dtype in (torch.bfloat16, torch.float16):
            t = host.view(torch.int16).view(torch_dtype)
        else:
            t = host.view(torch_dtype)
        return t.reshape(tuple(int(s) for s in arr.shape)).clone()
    np_arr = np.ascontiguousarray(np.asarray(arr))
    return torch.from_numpy(np_arr.copy())


def _torch_cpu_to_mlx_array(tensor: torch.Tensor, template: Any) -> Any:
    """Bit-preserving conversion of a CPU torch.Tensor back to the template's array type."""
    cpu = tensor.detach().to(device="cpu").contiguous()
    if torch.is_tensor(template):
        return cpu.to(device=template.device, dtype=template.dtype).clone()
    try:
        import mlx.core as mx  # type: ignore[import-not-found]
    except ModuleNotFoundError:
        mx = None
    if mx is not None and isinstance(template, mx.array):
        target_dtype_name = str(template.dtype).split(".")[-1]
        torch_dtype = getattr(torch, target_dtype_name)
        casted = cpu.to(dtype=torch_dtype).contiguous()
        # The device array copies the bytes it is given: no host copies before it.
        arr = mx.array(casted.reshape(-1).view(torch.uint8).numpy()).view(template.dtype)
        return arr.reshape(tuple(int(s) for s in template.shape))
    return np.ascontiguousarray(cpu.numpy(), dtype=np.asarray(template).dtype)


def _unwrap_mlx_session(target: Any) -> tuple[Any, Any]:
    """Return ``(participant_or_none, session)``."""
    if hasattr(target, "_ensure_session") and callable(target._ensure_session):
        return target, target._ensure_session()
    if hasattr(target, "_session") and target._session is not None:
        return target, target._session
    if hasattr(target, "model") and hasattr(target.model, "params"):
        return None, target
    raise TypeError(f"unsupported MLX learner target: {type(target).__name__}")


def extract_mlx_trunk_params(
    session: Any,
    *,
    router_family: bool = False,
) -> tuple[dict[str, torch.Tensor], dict[str, str], dict[str, int]]:
    """Build CPU torch shadow tensors from an MLX ``ResidentSession``.

    Returns ``(shadow_params, canonical_to_mlx_param, canonical_to_beta_layer)``.
    """
    shadow: dict[str, torch.Tensor] = {}
    canon_to_mlx: dict[str, str] = {}
    canon_to_beta: dict[str, int] = {}
    for mlx_name in sorted(session.model.params):
        if ".experts." in mlx_name:
            continue
        canon = mlx_to_canonical_name(mlx_name)
        t = _mlx_array_to_torch_cpu(session.model.params[mlx_name])
        if router_family and _router_avg.family_name(canon) and t.dtype != torch.float32:
            t = t.float()
        shadow[canon] = t
        canon_to_mlx[canon] = mlx_name
    if router_family:
        beta_map = getattr(session.model, "beta", None) or {}
        for layer_idx in sorted(beta_map):
            canon = f"layers.{int(layer_idx)}.router.qb_beta"
            t = _mlx_array_to_torch_cpu(beta_map[layer_idx])
            if t.dtype != torch.float32:
                t = t.float()
            shadow[canon] = t
            canon_to_beta[canon] = int(layer_idx)
    if not shadow:
        raise ValueError("no trunk parameters found on MLX session")
    return shadow, canon_to_mlx, canon_to_beta


def build_trunk_fragments(
    params: Mapping[str, torch.Tensor],
    *,
    n_fragments: int,
    sensitive_names: Sequence[str] | None = None,
    router_family: bool = False,
) -> tuple[list[list[TensorFragmentView]], tuple[str, ...]]:
    """Partition ``params`` into balanced ``TensorFragmentView`` lists.

    Uses ``assign_balanced_tensor_views`` (the legacy trunk partitioner). When
    ``router_family=True`` and router gate parameters exist, isolates all
    ``router_avg`` members into the dedicated last fragment (matching lambda's
    fragment 23 convention).
    """
    n_frags = int(n_fragments)
    if n_frags < 1:
        raise ValueError(f"n_fragments must be >= 1, got {n_frags}")
    if sensitive_names is None:
        sens = tuple(sorted(name for name in params if is_sensitive_trunk_name(name)))
    else:
        sens = tuple(sorted(set(sensitive_names)))

    router_names = [name for name in sorted(params) if _router_avg.family_name(name)]
    has_router_gates = any(_router_avg.gate_name(n) for n in router_names)
    use_router_frag = bool(router_family and has_router_gates)
    if use_router_frag:
        if n_frags < 2:
            raise ValueError("router_family requires n_fragments >= 2")
        main_params = {k: v for k, v in params.items() if not _router_avg.family_name(k)}
        main_shapes = {k: tuple(int(s) for s in v.shape) for k, v in main_params.items()}
        split_names = [
            k for k, shape in sorted(main_shapes.items())
            if (k in ("embed.weight", "lm_head.weight") or k.endswith(".embed.weight"))
            and len(shape) >= 2 and shape[-1] >= (n_frags - 1)
        ]
        main_frags = assign_balanced_tensor_views(
            main_shapes,
            n_fragments=n_frags - 1,
            split_last_dim_names=split_names,
        )
        fragments = [sorted(list(vs), key=lambda v: v.key) for vs in main_frags]
        router_views = sorted([TensorFragmentView(name=n) for n in router_names], key=lambda v: v.key)
        fragments.append(router_views)
    else:
        param_shapes = {k: tuple(int(s) for s in v.shape) for k, v in params.items()}
        split_names = [
            k for k, shape in sorted(param_shapes.items())
            if (k in ("embed.weight", "lm_head.weight") or k.endswith(".embed.weight"))
            and len(shape) >= 2 and shape[-1] >= n_frags
        ]
        raw_frags = assign_balanced_tensor_views(
            param_shapes,
            n_fragments=n_frags,
            split_last_dim_names=split_names,
        )
        fragments = [sorted(list(vs), key=lambda v: v.key) for vs in raw_frags]
    # Drop any trailing empty fragments only if a tiny synthetic model has fewer
    # elements than fragments? No: keep exact count and validate non-empty so
    # syncer and learner layouts match identically.
    for idx, views in enumerate(fragments):
        if not views:
            raise ValueError(f"fragment {idx} is empty; reduce n_fragments ({n_frags}) for this model")
    return fragments, sens


# ---------------------------------------------------------------------------
# Policy -> LearnerConfig translation
# ---------------------------------------------------------------------------

def _apply_policy_process_env(policy: Mapping[str, Any]) -> dict[str, str]:
    """Export process-lifetime trunk syncer env vars required by ``TrunkLearner`` and ``FragmentLayout``.

    Unlike a scoped override, ``FragmentLayout.class_of`` / ``router_avg.enabled()``
    and ``TrunkLearner._verify_protocol()`` read these variables on every step.
    They therefore remain set for the lifetime of the learner process.
    """
    applied: dict[str, str] = {}
    profile = str(policy.get("successor_profile", "") or "").strip()
    if profile:
        os.environ["MESH_SUCCESSOR_PROFILE"] = profile
        applied["MESH_SUCCESSOR_PROFILE"] = profile
        box_pins = _successor.pins("box", profile=profile)
        for key in (
            "MESH_TRUNK_MEMORY",
            "MESH_TRUNK_RADIAL_TARGET",
            "MESH_TRUNK_RDA_CAP_REF",
            "MESH_TRUNK_RDA_AMP",
            "MESH_TRUNK_OUTER_LR",
            "MESH_TRUNK_WEIGHT_QUALITY_EXP",
            "MESH_TRUNK_R0_TRACK_ALPHA",
            "MESH_TRUNK_DENSITY_POLICY",
            "MESH_TRUNK_PUBLICATION_RESIDUAL",
            "MESH_TRUNK_DECLARE_NOMINAL",
            "MESH_TRUNK_FRAGMENT_HYDRATE",
            "MESH_TRUNK_POLL_WORKERS",
            "MESH_TRUNK_HYDRATE_WORKERS",
            "MESH_TRUNK_HYDRATE_MBPS",
            "MESH_TRUNK_DEBT_MAX_AGE",
            "MESH_TRUNK_DEBT_LEAK_THRESHOLD",
            "MESH_TRUNK_DEBT_LEAK_DECAY",
            "MESH_TRUNK_DEBT_LEAK_AFTER",
            "MESH_TRUNK_KEEP_BLOBS",
            "MESH_TRUNK_REWARM_STEPS",
        ):
            if key in box_pins:
                os.environ[key] = str(box_pins[key])
                applied[key] = str(box_pins[key])
    router_val = "1" if bool(policy.get("router_family", False)) else "0"
    os.environ["MESH_TRUNK_ROUTER_FAMILY"] = router_val
    applied["MESH_TRUNK_ROUTER_FAMILY"] = router_val

    gdn2_sync = str(policy.get("gdn2_scalar_sync", "") or "").strip()
    if not gdn2_sync and profile:
        gdn2_sync = str(_successor.pins("box", profile=profile).get("MESH_GDN2_SCALAR_SYNC", "trunk_avg"))
    if gdn2_sync == "trunk_avg":
        os.environ["MESH_GDN2_SCALAR_SYNC"] = "trunk_avg"
        applied["MESH_GDN2_SCALAR_SYNC"] = "trunk_avg"
    elif gdn2_sync == "off":
        os.environ["MESH_GDN2_SCALAR_SYNC"] = "off"
        applied["MESH_GDN2_SCALAR_SYNC"] = "off"

    relays_list = [str(r).strip() for r in (policy.get("relays") or ()) if str(r).strip()]
    if relays_list:
        relays_val = ",".join(relays_list)
        os.environ["MESH_TRUNK_RELAYS"] = relays_val
        applied["MESH_TRUNK_RELAYS"] = relays_val

    home_map = str(policy.get("home_map", "") or "").strip()
    if home_map:
        os.environ["MESH_TRUNK_HOME_MAP"] = home_map
        applied["MESH_TRUNK_HOME_MAP"] = home_map
    return applied


def _say_operator_hold(since_wall: float, waited_s: float, *, ended: bool = False) -> None:
    """Sealed operator_pause: the plain line for the person at the machine while the learner holds for the
    operator's pause (once a minute), and one when it ends. Through the volunteer's message module when
    this tree has it, else a line of the same form. Never raises into the training loop."""
    try:
        try:
            from mesh.node_supervisor import volunteer_says as _says
        except ImportError:
            _says = None
        if _says is not None:
            _says.set_output(lambda text: print(text, flush=True))
            if ended:
                _says.resumed("operator_pause")
            else:
                _says.holding("operator_pause", float(since_wall), None)
            return
        if ended:
            print(f"LEARNER: resumed: the operators resumed the run after {int(waited_s // 60)} min; training continues.", flush=True)
        else:
            print(f"LEARNER: holding: the operators paused the whole run ({int(waited_s // 60)} min ago). Nothing is wrong "
                  "with your machine; it keeps its place and continues by itself when they resume.", flush=True)
    except Exception:  # noqa: BLE001 - a line for a person, never a fault of the step
        pass


def _operator_pause_learner_fields(policy: Mapping[str, Any]) -> dict:
    """Sealed legacy_trunk_home.operator_pause: the operator key and run id the learner verifies a pause
    record with ({} when the run does not seal it)."""
    from mesh.runtime.trunk_syncer import operator_pause as _operator_pause
    return _operator_pause.learner_fields(policy)


def learner_config_from_policy(
    policy: Mapping[str, Any],
    *,
    sensitive_names: Sequence[str] = (),
    dense_sensitive_names: Sequence[str] = (),
) -> LearnerConfig:
    """Build a ``LearnerConfig`` from the authenticated ``legacy_trunk_home`` policy.

    When ``successor_profile`` is declared (e.g. ``eight-bee-successor-v4``),
    lambda's sealed ``successor.pins('box', profile)`` supplies the authoritative
    defaults for every box knob unless explicitly pinned in ``policy``.
    """
    profile = str(policy.get("successor_profile", "") or "").strip()
    box_pins = _successor.pins("box", profile=profile) if profile else {}

    def _pin_int(key: str, env_key: str, default: int) -> int:
        if key in policy:
            return int(policy[key])
        if env_key in box_pins:
            return int(box_pins[env_key])
        return int(default)

    def _pin_float(key: str, env_key: str, default: float) -> float:
        if key in policy:
            return float(policy[key])
        if env_key in box_pins:
            return float(box_pins[env_key])
        return float(default)

    def _pin_bool(key: str, env_key: str, default: bool) -> bool:
        if key in policy:
            return bool(policy[key])
        if env_key in box_pins:
            return str(box_pins[env_key]).strip() not in ("0", "", "false", "False")
        return bool(default)

    H = _pin_int("H", "MESH_TRUNK_H", 24)
    tau = _pin_int("tau", "MESH_TRUNK_TAU", 2)
    run_epoch = int(policy.get("run_epoch", 0))
    sched_str = str(
        policy.get(
            "density_schedule",
            box_pins.get("MESH_TRUNK_DENSITY_SCHEDULE", "0:0.125"),
        )
    )
    density_schedule = parse_density_schedule(sched_str)
    sensitive_density = _pin_float("sensitive_density", "MESH_TRUNK_SENSITIVE_DENSITY", 0.125)
    debt_lane = _pin_bool("debt_lane", "MESH_TRUNK_DEBT_LANE", True)
    debt_density_ratio = _pin_float("debt_density_ratio", "MESH_TRUNK_DEBT_DENSITY_RATIO", 0.25) if debt_lane else 0.0
    debt_offer_scale = _pin_float("debt_offer_scale", "MESH_TRUNK_DEBT_OFFER_SCALE", 1.0)
    ef_beta = _pin_float("ef_beta", "MESH_TRUNK_EF_BETA", 1.0)
    state_device_choice = str(policy.get("state_device", "cpu"))
    state_device = "cpu" if state_device_choice == "cpu" else None
    keep_blobs = _pin_int("keep_blobs", "MESH_TRUNK_KEEP_BLOBS", 8)
    rewarm_steps = _pin_int("rewarm_steps", "MESH_TRUNK_REWARM_STEPS", 24)
    anchor_windows = _pin_bool("anchor_windows", "MESH_TRUNK_ANCHOR_WINDOWS", True)
    fold_on_install = _pin_bool("fold_on_install", "MESH_TRUNK_FOLD_ON_INSTALL", True)
    schedule_by_version = _pin_bool("schedule_by_version", "MESH_TRUNK_SCHEDULE_BY_VERSION", True)
    density_policy = _pin_bool("density_policy", "MESH_TRUNK_DENSITY_POLICY", bool(profile))
    publication_residual = _pin_bool("publication_residual", "MESH_TRUNK_PUBLICATION_RESIDUAL", bool(profile))
    declare_nominal = _pin_bool("declare_nominal", "MESH_TRUNK_DECLARE_NOMINAL", bool(profile))
    fragment_hydrate = _pin_bool("fragment_hydrate", "MESH_TRUNK_FRAGMENT_HYDRATE", bool(profile))
    poll_workers = _pin_int("poll_workers", "MESH_TRUNK_POLL_WORKERS", 4 if profile else 1)
    hydrate_workers = _pin_int("hydrate_workers", "MESH_TRUNK_HYDRATE_WORKERS", 2 if profile else 1)
    hydrate_mbps = _pin_float("hydrate_mbps", "MESH_TRUNK_HYDRATE_MBPS", 24.0)
    debt_max_age = _pin_int("debt_max_age", "MESH_TRUNK_DEBT_MAX_AGE", 16)
    debt_leak_threshold = _pin_float("debt_leak_threshold", "MESH_TRUNK_DEBT_LEAK_THRESHOLD", 3.0)
    debt_leak_decay = _pin_float("debt_leak_decay", "MESH_TRUNK_DEBT_LEAK_DECAY", 0.9)
    debt_leak_after = _pin_int("debt_leak_after", "MESH_TRUNK_DEBT_LEAK_AFTER", 10)
    p1_partial = bool(policy.get("p1_partial", False if profile else True))
    slack_steps = int(policy.get("slack_steps", 0 if profile else 24))
    install_foreach = _pin_bool("install_foreach", "MESH_TRUNK_INSTALL_FOREACH", False)
    fold_threads = _pin_int("fold_threads", "MESH_TRUNK_FOLD_THREADS", 0)
    poll_interval_s = float(policy.get("poll_interval_ms", 1000)) / 1000.0
    multi_fragment_poll = bool(policy.get("multi_fragment_poll", False))
    mem_mode = str(policy.get("memory", box_pins.get("MESH_TRUNK_MEMORY", "candidate")))
    from mesh.runtime.trunk_syncer.learner import debt_offer_cap_for_memory_mode
    debt_offer_cap = debt_offer_cap_for_memory_mode(mem_mode)
    csrda_cfg = CoupledSparseRDAConfig(
        dense_sensitive_names=tuple(sorted(set(str(n) for n in dense_sensitive_names))),
    )
    return LearnerConfig(
        H=H,
        tau=tau,
        density_schedule=density_schedule,
        density_policy=density_policy,
        fragment_hydrate=fragment_hydrate,
        hydrate_workers=hydrate_workers,
        hydrate_mbps=hydrate_mbps,
        publication_residual=publication_residual,
        declare_nominal=declare_nominal,
        debt_density_ratio=debt_density_ratio,
        debt_offer_scale=debt_offer_scale,
        debt_offer_cap=debt_offer_cap,
        sensitive_density=sensitive_density,
        ef_beta=ef_beta,
        debt_max_age=debt_max_age,
        debt_leak_threshold=debt_leak_threshold,
        debt_leak_decay=debt_leak_decay,
        debt_leak_after=debt_leak_after,
        keep_blobs=keep_blobs,
        offer_canonical=(str(policy.get("offer_coding", "") or "") == "compact1"),
        history_across_terms=bool(policy.get("history_across_terms", False)),
        send_min_kbps=int(policy.get("offer_send_min_kbps", 0) or 0),
        sync_compact_max_chain=int((policy.get("sync_compact") or {}).get("max_chain", 0) or 0),
        sync_compact_period_s=float((policy.get("sync_compact") or {}).get("period_s", 0) or 0),
        sync_compact_dyadic=bool(int((policy.get("sync_compact") or {}).get("dyadic", 0) or 0)),
        rewarm_steps=rewarm_steps,
        anchor_windows=anchor_windows,
        fold_on_install=fold_on_install,
        schedule_by_version=schedule_by_version,
        p1_partial=p1_partial,
        slack_steps=slack_steps,
        coverage_spread=bool(policy.get("coverage_spread", False)),
        coverage_min_strata=int(policy.get("coverage_min_strata", 0) or 0),
        install_foreach=install_foreach,
        fold_threads=fold_threads,
        poll_interval_s=poll_interval_s,
        multi_fragment_poll=multi_fragment_poll,
        poll_workers=poll_workers,
        sensitive_names=tuple(sensitive_names),
        csrda=csrda_cfg,
        run_epoch=run_epoch,
        state_device=state_device,
        require_adapter=True,
        checkpoint_free=bool(policy.get("checkpoint_free", False)),
        **_trunk_outage.learner_fields(policy),
        **_operator_pause_learner_fields(policy),
    )


# ---------------------------------------------------------------------------
# Optimizer reset hooks (Spark AdamW/HybridMuonAdamW and MLX MainOptimizer)
# ---------------------------------------------------------------------------

@torch.no_grad()
def reset_spark_optimizer_slices(
    optimizer: Any,
    params: Mapping[str, torch.Tensor],
    views: Sequence[TensorFragmentView],
) -> int:
    """Reset trunk optimizer state for hydrated fragment views on Spark.

    Supports both plain ``torch.optim.AdamW`` and ``HybridMuonAdamW`` (which
    splits state across ``optimizer.adamw`` and ``optimizer.muon``).
    """
    if optimizer is None:
        return 0
    if hasattr(optimizer, "optimizer"):
        optimizer = optimizer.optimizer
    touched = 0
    # 1. Plain torch optimizer or HybridMuonAdamW's AdamW half
    adam_opt = getattr(optimizer, "adamw", None)
    if adam_opt is not None:
        touched += reset_optimizer_slices(adam_opt, params, views)
    elif getattr(optimizer, "state", None) is not None and hasattr(optimizer, "param_groups"):
        touched += reset_optimizer_slices(optimizer, params, views)

    # 2. HybridMuonAdamW's BatchedMuon half
    muon_opt = getattr(optimizer, "muon", None)
    muon_state = getattr(muon_opt, "state", None) if muon_opt is not None else None
    if isinstance(muon_state, Mapping):
        for view in views:
            param = params.get(view.name)
            if param is None:
                continue
            entry = muon_state.get(param) or muon_state.get(id(param))
            if not isinstance(entry, dict):
                continue
            whole = view.start is None and view.end is None
            for key, value in list(entry.items()):
                if torch.is_tensor(value) and tuple(value.shape) == tuple(param.shape):
                    view.select(value).zero_()
                    touched += 1
                elif whole and torch.is_tensor(value):
                    if "scale" in str(key).lower():
                        value.fill_(1.0)
                    else:
                        value.zero_()
                    touched += 1
                elif whole and key == "step":
                    entry[key] = 0
                    touched += 1
    return touched


def reset_mlx_optimizer_slices(
    session: Any,
    canon_to_mlx: Mapping[str, str],
    views: Sequence[TensorFragmentView],
) -> int:
    """Reset MLX ``ResidentSession.optimizer_state`` slots for hydrated views."""
    opt_state = getattr(session, "optimizer_state", None)
    if not isinstance(opt_state, dict):
        return 0
    try:
        import mlx.core as mx  # type: ignore[import-not-found]
    except ModuleNotFoundError:
        mx = None
    touched = 0
    for view in views:
        mlx_name = canon_to_mlx.get(view.name)
        if not mlx_name or mlx_name not in opt_state:
            continue
        entry = opt_state[mlx_name]
        if not isinstance(entry, dict):
            continue
        whole = view.start is None and view.end is None
        updated = dict(entry)
        for key, value in entry.items():
            if mx is not None and isinstance(value, mx.array):
                if whole:
                    updated[key] = mx.zeros_like(value)
                    touched += 1
                elif value.ndim >= 1 and value.shape[-1] >= (view.end or 0):
                    # Slice zeroing along last dim via CPU round-trip (rare hydrate path)
                    t = _mlx_array_to_torch_cpu(value)
                    view.select(t).zero_()
                    updated[key] = _torch_cpu_to_mlx_array(t, value)
                    touched += 1
            elif isinstance(value, tuple) and whole:
                # int8 Muon block scales tuple -> reset to ones
                if mx is not None:
                    updated[key] = tuple(mx.ones_like(s) if isinstance(s, mx.array) else s for s in value)
                else:
                    updated[key] = tuple(np.ones_like(s) if isinstance(s, np.ndarray) else s for s in value)
                touched += 1
            elif isinstance(value, np.ndarray):
                if whole:
                    arr = value.copy()
                    arr.fill(0)
                    updated[key] = arr
                    touched += 1
                elif value.ndim >= 1 and value.shape[-1] >= (view.end or 0):
                    arr = value.copy()
                    arr[..., view.start:view.end] = 0
                    updated[key] = arr
                    touched += 1
            elif torch.is_tensor(value):
                if whole:
                    t = value.clone()
                    t.zero_()
                    updated[key] = t
                    touched += 1
                elif value.ndim >= 1 and value.shape[-1] >= (view.end or 0):
                    t = value.clone()
                    view.select(t).zero_()
                    updated[key] = t
                    touched += 1
            elif whole and key == "step":
                updated[key] = 0
                touched += 1
        opt_state[mlx_name] = updated
    return touched


# ---------------------------------------------------------------------------
# Base adapter + Spark & MLX implementations over TrunkLearner (unchanged)
# ---------------------------------------------------------------------------

class LegacyTrunkAdapter:
    """Common lifecycle and inspection surface for native legacy-trunk adapters."""

    def __init__(
        self,
        *,
        learner: TrunkLearner,
        transport: Any,
        run_id: str,
        run_epoch: int,
        owns_transport: bool = False,
        router_family: bool = False,
        install_journal_path: str | os.PathLike | None = None,
        checkpoint_path: str | os.PathLike | None = None,
        checkpoint_every_steps: int = 0,
        max_install_history: int = 1024,
        live_digest_compare: bool = False,
    ) -> None:
        self.learner = learner
        self.transport = transport
        self.run_id = str(run_id)
        self.run_epoch = int(run_epoch)
        self.n_fragments = len(learner.fragment_ids) if hasattr(learner, "fragment_ids") else len(learner._slots)
        self._owns_transport = bool(owns_transport)
        self.router_family = bool(router_family)
        self._live_digest_compare = bool(live_digest_compare)
        self._install_journal_path = Path(install_journal_path) if install_journal_path else None
        self._checkpoint_path = Path(checkpoint_path) if checkpoint_path else None
        self._checkpoint_every_steps = max(0, int(checkpoint_every_steps))
        self._started = False
        self._stopped = False
        self._lock = threading.RLock()
        self.installs_applied = 0
        self.steps_notified = 0
        self.last_step = 0
        self.install_history: deque[dict[str, Any]] = deque(maxlen=max(1, int(max_install_history)))
        self._last_step_t: float | None = None

    def start(self) -> None:
        with self._lock:
            if not self._started and not self._stopped:
                self.learner.start()
                self._started = True

    def stop(self, *, drain: bool = False) -> None:
        with self._lock:
            if self._stopped:
                return
            self._stopped = True
        try:
            if drain:
                try:
                    self.learner.terminal_flush()
                except Exception:
                    pass
            self.learner.stop()
        finally:
            if self._owns_transport and hasattr(self.transport, "close"):
                self.transport.close()

    def process_once(self) -> bool:
        """Drive one synchronous poll/offer/hydrate cycle (used in tests and step loops)."""
        return bool(self.learner.process_once())

    def hydrate_needed(self) -> list[int]:
        return list(self.learner.hydrate_needed())

    def run_hydrate(self, fragment_ids: Sequence[int] | None = None) -> int:
        ids = self.learner.hydrate_needed() if fragment_ids is None else list(fragment_ids)
        if not ids:
            return 0
        uniq = list(dict.fromkeys(int(x) for x in ids))
        res = self.learner.run_hydrate(uniq)
        if res is not None:
            return int(res)
        hydrated = 0
        for p in uniq:
            slot = self.learner._slots[p]
            with slot.lock:
                if slot.ready is not None and getattr(slot.ready, "kind", None) == "hydrate":
                    hydrated += 1
        return hydrated

    def pub_digests(self) -> dict[int, str]:
        return {p: str(self.learner.digest(p)) for p in range(self.n_fragments)}

    def versions(self) -> dict[int, int]:
        return {p: int(self.learner.version(p)) for p in range(self.n_fragments)}

    def _transport_key_counters(self) -> dict[str, int]:
        """What this learner did under the sealed transport keys: published containers installed
        (publication_zstd_level) and offer frames uploaded in the compact coding (offer_coding).
        Empty when it did none of it, so a run without the keys logs what it always logged."""
        with self.learner._mlock:
            installed = int(self.learner._m.get("z_blobs_installed", 0))
            container_bytes = int(self.learner._m.get("z_blob_bytes", 0))
        sent = getattr(self.learner.transport, "metrics", None)
        sent = sent if isinstance(sent, dict) else {}
        compact = int(sent.get("send_frames_compact", 0))
        as_built = int(sent.get("send_frames_as_built", 0))
        if not (installed or compact or as_built):
            return {}
        return {
            "z_blobs_installed": installed,
            "z_blob_bytes": container_bytes,
            "offer_frames_compact": compact,
            "offer_frames_as_built": as_built,
            "offer_bytes_as_built": int(sent.get("send_bytes_as_built", 0)),
            "offer_bytes_on_wire": int(sent.get("send_bytes_on_wire", 0)),
        }

    def metrics(self) -> dict[str, float]:
        out = dict(self.learner.metrics())
        out["adapter_installs_applied"] = float(self.installs_applied)
        out["adapter_steps_notified"] = float(self.steps_notified)
        return out

    def export_genesis(self, out_dir: str | os.PathLike) -> Path:
        """Export genesis ``manifest.json`` + ``pub_NNN.bf16`` files for ``run_syncer_home.py``."""
        from ops.a1.genesis_manifest import export_from_learner

        return Path(export_from_learner(
            self.learner,
            str(out_dir),
            run_id=self.run_id,
            run_epoch=self.run_epoch,
        ))

    def snapshot_state(self, *, lock_timeout_s: float = 30.0) -> dict[str, Any]:
        """Capture model-safe TrunkLearner Pub/EF/pending/version state."""
        return _trunk_ckpt.snapshot(self.learner, lock_timeout_s=lock_timeout_s)

    def estimate_state_bytes(self) -> int:
        """Approximate Pub+EF tensor bytes for bounded-RAM staging selection."""
        total = 0
        for slot in getattr(self.learner, "_slots", ()):
            for attr in ("pub", "e"):
                t = getattr(slot, attr, None)
                if isinstance(t, torch.Tensor):
                    total += int(t.numel() * t.element_size())
        return total

    def save_checkpoint_streaming(self, path: str | os.PathLike, *, lock_timeout_s: float = 30.0) -> Path:
        """Stream TrunkLearner state to disk one storage at a time (bounded extra RAM)."""
        return _trunk_ckpt.save_streaming(self.learner, path, lock_timeout_s=lock_timeout_s)

    def restore_state(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        """Transactionally restore TrunkLearner state before worker threads start."""
        admitted = int(self.learner.incarnation)
        info = _trunk_ckpt.restore(self.learner, dict(payload))
        if admitted > int(self.learner.incarnation):
            with self.learner._inc_lock:
                self.learner._incarnation = admitted
        return info

    def save_checkpoint(self, path: str | os.PathLike | None = None) -> Path:
        """Atomically persist TrunkLearner state to ``path`` (temp file + fsync + replace)."""
        target = Path(path) if path is not None else self._checkpoint_path
        if target is None:
            raise ValueError("checkpoint path not configured")
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = self.snapshot_state()
        tmp = target.parent / f".{target.name}.{os.getpid()}.{time.time_ns()}.tmp"
        torch.save(payload, tmp)
        with tmp.open("rb") as fh:
            os.fsync(fh.fileno())
        os.replace(tmp, target)
        return target

    def load_checkpoint(self, path: str | os.PathLike | None = None) -> dict[str, Any]:
        """Load and transactionally restore TrunkLearner state from ``path``."""
        target = Path(path) if path is not None else self._checkpoint_path
        if target is None or not target.is_file():
            raise FileNotFoundError(f"trunk learner checkpoint not found: {target}")
        with target.open("rb") as fh:
            payload = torch.load(fh, map_location="cpu", weights_only=False)
            if hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED"):
                try:
                    os.posix_fadvise(fh.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
                except OSError:
                    pass
        return self.restore_state(payload)

    # -- trunk outage (sealed ``legacy_trunk_home.outage``; inert without it) ----------------------

    def _housekeeping_refusals(self) -> list[dict[str, Any]]:
        """Collect any unresolved housekeeping refusals (checkpoint low-disk/write refusal, blob cache refusal)."""
        refs: list[dict[str, Any]] = []
        seen: set[int] = set()
        for obj in (
            getattr(self, "_async_checkpoint_writer", None),
            getattr(self, "_blob_cache", None),
            getattr(getattr(self, "transport", None), "_cache", None),
        ):
            if obj is None or id(obj) in seen:
                continue
            seen.add(id(obj))
            fn = getattr(obj, "housekeeping_refusals", None)
            if callable(fn):
                try:
                    for item in fn() or ():
                        if isinstance(item, dict):
                            refs.append(dict(item))
                except Exception:  # noqa: BLE001
                    pass
        return refs

    def trunk_health(self) -> dict[str, Any] | None:
        """The learner's judgement of the trunk, or None when neither outage policy, checkpoint-free mode,
        nor any housekeeping refusal is active."""
        _cf = bool(getattr(getattr(self.learner, "cfg", None), "checkpoint_free", False))
        refs = self._housekeeping_refusals()
        if not getattr(self.learner, "_outage_enabled", False) and not _cf and not refs:
            return None
        out = dict(self.learner.health())
        if refs:
            out["housekeeping_refusals"] = refs
        return out

    def _report_trunk_health(self) -> None:
        """One ``LEARNER_HEALTH`` line whenever the state, pause request, or housekeeping refusals change:
        the line the supervisor's status endpoint and the fleet monitor read."""
        health = self.trunk_health()
        if health is None:
            return
        ref_key = tuple(
            (str(r.get("kind") or ""), str(r.get("reason") or ""))
            for r in (health.get("housekeeping_refusals") or ())
        )
        key = (health.get("state"), bool(health.get("pause")), ref_key)
        if key != getattr(self, "_reported_health", ("ok", False, ())):
            self._reported_health = key
            payload: dict[str, Any] = {"trunk": health}
            if getattr(getattr(self.learner, "cfg", None), "checkpoint_free", False):
                payload["checkpoint_mode"] = "checkpoint-free"
            print(f"LEARNER_HEALTH {json.dumps(payload, sort_keys=True)}", flush=True)

    def _pause_while_trunk_is_gone(self, step: int, *, swap: Callable[[], Any], sleep_s: float = 1.0) -> float:
        """The learner has trained its sealed number of steps into a full trunk outage: take no further
        step until a home is back (a committed record, or a new lease term). The trainer thread waits
        here, at its safe point, installing whatever arrives; one ``trunk_PAUSED`` line per minute.
        Returns the seconds waited (0.0 when no pause was due)."""
        pause_due = getattr(self.learner, "pause_due", None)
        if not callable(pause_due) or not pause_due():
            return 0.0
        started = time.monotonic()
        started_wall = time.time()
        operator_hold = False
        last_line = 0.0
        self._report_trunk_health()
        while not self._stopped:
            waited = time.monotonic() - started
            if waited - last_line >= 60.0 or last_line == 0.0:
                last_line = max(waited, 1e-9)
                print(f"trunk_PAUSED {json.dumps({'step': int(step), 'waited_s': round(waited, 1), 'health': self.learner.health()}, sort_keys=True)}", flush=True)
                if self.learner.health().get("state") == "operator_paused":
                    operator_hold = True
                    _say_operator_hold(started_wall, waited)
            time.sleep(float(sleep_s))
            swap()
            self.learner.evaluate_health()
            if not pause_due():
                break
        waited = time.monotonic() - started
        print(f"trunk_RESUMED {json.dumps({'step': int(step), 'paused_s': round(waited, 1), 'health': self.learner.health()}, sort_keys=True)}", flush=True)
        if operator_hold:
            _say_operator_hold(started_wall, waited, ended=True)
        self._report_trunk_health()
        self._last_step_t = time.monotonic()      # the pause is not a slow training step
        return waited

    def pause_while_trunk_is_gone(self, step: int) -> float:
        """Called by the training loop AFTER a step is fully accounted (where a local checkpoint is
        taken), never inside the step's deadline: wait while the learner's pause is due. Returns the
        seconds waited."""
        swap = getattr(self, "swap_ready_installs", None)
        waited = self._pause_while_trunk_is_gone(
            int(step), swap=(lambda: swap(step=int(step))) if callable(swap) else (lambda: None))
        if waited:
            self.learner.reset_step_clock()
        return waited

    def check_fold_health(self, *, join_pending: bool = False) -> None:
        """Raise any sticky fold-worker error before dependent step work."""
        fn = getattr(self.learner, "check_fold_health", None)
        if callable(fn):
            fn(join_pending=join_pending)

    def catchup_from_live_fleet(
        self,
        *,
        step: int | None = None,
        timeout_s: float = 30.0,
        max_rounds: int = 4,
    ) -> dict[str, Any]:
        """Advance trunk + shared-expert fragments to live home heads before step 1 on rejoin.

        Controlled by ``MESH_REJOIN_LIVE_FLEET_CATCHUP`` (default OFF). Non-fatal on
        transient transport errors so normal background polling still proceeds.
        """
        raw_sw = os.environ.get("MESH_REJOIN_LIVE_FLEET_CATCHUP", "0").strip().lower()
        enabled = raw_sw not in ("0", "false", "no", "off", "")
        t0 = time.monotonic()
        v_before = self.versions()
        if not enabled:
            summary = {
                "enabled": False,
                "fragments_advanced": 0,
                "installs_applied": 0,
                "hydrated_fragments": 0,
                "versions_before_max": max(v_before.values(), default=0),
                "versions_after_max": max(v_before.values(), default=0),
                "elapsed_s": 0.0,
                "error": None,
            }
            print(f"REJOIN_LIVE_FLEET_CATCHUP {json.dumps(summary, sort_keys=True)}", flush=True)
            return summary

        deadline = t0 + max(1.0, float(timeout_s))
        total_installed = 0
        total_hydrated = 0
        swap_fn = getattr(self, "swap_ready_installs", None)
        use_poll_only = (
            type(self).process_once is LegacyTrunkAdapter.process_once
            and hasattr(self, "learner")
            and hasattr(self.learner, "process_polls_once")
        )
        for _ in range(max(1, int(max_rounds))):
            if time.monotonic() >= deadline:
                break
            if use_poll_only:
                with self.learner._work_lock:
                    self.learner._last_poll = -1e18
                progressed = bool(self.learner.process_polls_once())
            else:
                progressed = bool(self.process_once())
            needed = self.hydrate_needed()
            if needed:
                hydrated = int(self.run_hydrate(needed))
                total_hydrated += hydrated
                progressed = progressed or (hydrated > 0)
            if callable(swap_fn):
                installed = swap_fn(step=step)
                total_installed += len(installed)
                progressed = progressed or bool(installed)
            self.check_fold_health(join_pending=True)
            if not progressed:
                break

        v_after = self.versions()
        advanced = sum(1 for fid, v in v_after.items() if int(v) > int(v_before.get(fid, 0)))
        summary = {
            "enabled": True,
            "fragments_advanced": int(advanced),
            "installs_applied": int(total_installed),
            "hydrated_fragments": int(total_hydrated),
            "versions_before_max": max(v_before.values(), default=0),
            "versions_after_max": max(v_after.values(), default=0),
            "elapsed_s": round(time.monotonic() - t0, 3),
            "error": None,
        }
        print(f"REJOIN_LIVE_FLEET_CATCHUP {json.dumps(summary, sort_keys=True)}", flush=True)
        return summary

    def rewarm_scale(self, step: int) -> float:
        """Current post-hydrate LR re-warm multiplier (0..1) from ``TrunkLearner``."""
        self.check_fold_health(join_pending=True)
        return float(self.learner.rewarm_scale(int(step)))

    def _record_install_journal(
        self,
        step: int,
        installed: Sequence[InstallReady],
        *,
        phase_timer: Any = None,
    ) -> None:
        if not installed:
            return
        self.check_fold_health(join_pending=False)
        ts_ns = time.time_ns()
        records = []
        t_verify = phase_timer.start() if phase_timer is not None else 0
        try:
            live_digs = self._verified_live_digests_batch(installed)
            for item, live_dig in zip(installed, live_digs):
                fid = int(item.fragment_id)
                layout = self.learner.layout(fid)
                is_router = bool(getattr(layout, "router", False))
                rec = {
                    "step": int(step),
                    "fragment_id": fid,
                    "version": int(item.version),
                    "digest": str(item.digest),
                    "kind": str(getattr(item, "kind", "update")),
                    "router": is_router,
                    "ts_ns": ts_ns,
                }
                if live_dig is not None:
                    rec["live_digest"] = str(live_dig)
                records.append(rec)
        finally:
            if phase_timer is not None:
                phase_timer.stop("journal_verify", t_verify)
        # Never record an install journal entry if any fold failed (joins any
        # in-flight off-thread fold that overlapped with journal_verify above).
        self.check_fold_health(join_pending=True)
        t_fsync = phase_timer.start() if phase_timer is not None else 0
        _append_install_journal_records(self._install_journal_path, self.install_history, records)
        if self._install_journal_path is not None and phase_timer is not None:
            phase_timer.stop("journal_fsync", t_fsync)

    def _verified_live_digests_batch(
        self,
        installed: Sequence[InstallReady],
    ) -> list[str | None]:
        out: list[str | None] = []
        for item in installed:
            fid = int(item.fragment_id)
            layout = self.learner.layout(fid)
            is_router = bool(getattr(layout, "router", False))
            out.append(
                self._verified_live_digest(
                    fid,
                    str(item.digest),
                    router=is_router,
                    version=int(item.version),
                )
            )
        return out

    def _verified_live_digest(
        self,
        fragment_id: int,
        expected_digest: str,
        *,
        router: bool = False,
        version: int | None = None,
    ) -> str | None:
        return self.live_digest(fragment_id)

    def live_digest(self, fragment_id: int) -> str | None:
        return None

    def live_digests(self) -> dict[int, str]:
        raise NotImplementedError

    def after_optimizer_step(
        self,
        step: int,
        tokens_this_step: int,
        *,
        step_s: float | None = None,
        phase_timer: Any = None,
    ) -> list[InstallReady]:
        raise NotImplementedError


class SparkLegacyTrunkAdapter(LegacyTrunkAdapter):
    """Bind a native Spark learner (``spark_gb10`` / ``spark_native``) to ``TrunkLearner``."""

    def __init__(
        self,
        target: Any,
        *,
        node_id: int,
        incarnation: int,
        is_owner: bool,
        cfg: LearnerConfig,
        transport: Any,
        n_fragments: int,
        run_id: str,
        router_family: bool = False,
        dense_sensitive_sync: bool | None = None,
        owns_transport: bool = False,
        initial_version: int = 0,
        on_incarnation: Callable[[int], None] | None = None,
        install_journal_path: str | os.PathLike | None = None,
        checkpoint_path: str | os.PathLike | None = None,
        checkpoint_every_steps: int = 0,
        max_install_history: int = 1024,
        live_digest_compare: bool = False,
    ) -> None:
        import dataclasses

        native, bindings, model, trunk_opt = _unwrap_spark_components(target)
        self._native = native
        self._bindings = bindings
        self._model = model
        self._trunk_optimizer = trunk_opt
        self._optimized_recipe = bool(getattr(bindings, "optimized_recipe", False))

        adapter_ids = _spark_adapter_param_ids(bindings)
        self.params = extract_spark_trunk_params(
            model,
            adapter_ids=adapter_ids,
            router_family=router_family,
        )
        # Verify synced differentiable parameter set equals trunk optimizer's
        # differentiable parameter set (prevents adapter leakage or missed trunk tensors).
        opt_ids = _trunk_optimizer_param_ids(trunk_opt)
        if opt_ids:
            diff_synced = {
                id(p)
                for p in self.params.values()
                if isinstance(p, torch.nn.Parameter) and p.requires_grad
            }
            opt_grad_ids = {
                id(p)
                for _n, p in model.named_parameters()
                if p.requires_grad
                and id(p) in opt_ids
                and not getattr(p, "_router_faa_owned", False)
            }
            if diff_synced != opt_grad_ids:
                by_id = {id(p): n for n, p in model.named_parameters()}
                extra = sorted(by_id.get(pid, str(pid)) for pid in (diff_synced - opt_grad_ids))
                missing = sorted(by_id.get(pid, str(pid)) for pid in (opt_grad_ids - diff_synced))
                raise ValueError(
                    f"Spark trunk synced parameters disagree with trunk_optimizer "
                    f"(extra={extra[:8]}, missing={missing[:8]})"
                )

        fragments, sensitive_names = build_trunk_fragments(
            self.params,
            n_fragments=n_fragments,
            router_family=router_family,
        )
        self.fragments = fragments
        self.sensitive_names = sensitive_names
        first_param = next(iter(self.params.values()))
        param_device = first_param.device

        use_dense_scalars = (
            os.environ.get("MESH_GDN2_SCALAR_SYNC") == "trunk_avg"
            if dense_sensitive_sync is None
            else bool(dense_sensitive_sync)
        )
        if use_dense_scalars:
            os.environ["MESH_GDN2_SCALAR_SYNC"] = "trunk_avg"
            dense_names = dense_sensitive_trunk_names(self.params)
            if dense_names and not cfg.csrda.dense_sensitive_names:
                cfg = dataclasses.replace(
                    cfg,
                    sensitive_names=tuple(sensitive_names),
                    csrda=dataclasses.replace(cfg.csrda, dense_sensitive_names=dense_names),
                )
        elif not cfg.sensitive_names:
            cfg = dataclasses.replace(cfg, sensitive_names=tuple(sensitive_names))
        self.dense_sensitive_names = tuple(cfg.csrda.dense_sensitive_names)

        def _on_reset(fragment_id: int, views: Sequence[TensorFragmentView]) -> None:
            reset_spark_optimizer_slices(self._trunk_optimizer, self.params, views)

        # Keep MESH_TRUNK_ROUTER_FAMILY set for the process lifetime because
        # FragmentLayout.class_of / .router read router_avg.enabled() on every step.
        os.environ["MESH_TRUNK_ROUTER_FAMILY"] = "1" if router_family else "0"
        learner = TrunkLearner(
            fragments=fragments,
            params=self.params,
            node_id=node_id,
            incarnation=incarnation,
            is_owner=is_owner,
            cfg=cfg,
            transport=transport,
            device=param_device,
            sensitive_names=sensitive_names,
            run_epoch=cfg.run_epoch,
            initial_version=initial_version,
            on_reset=_on_reset,
            on_incarnation=on_incarnation,
        )

        super().__init__(
            learner=learner,
            transport=transport,
            run_id=run_id,
            run_epoch=cfg.run_epoch,
            owns_transport=owns_transport,
            router_family=router_family,
            install_journal_path=install_journal_path,
            checkpoint_path=checkpoint_path,
            checkpoint_every_steps=checkpoint_every_steps,
            max_install_history=max_install_history,
            live_digest_compare=live_digest_compare,
        )
        opt_step = getattr(self._bindings, "optimizer_step", None)
        if callable(opt_step):
            try:
                setattr(opt_step, "trunk_rewarm_scale", self.rewarm_scale)
            except (AttributeError, TypeError):
                pass

    def stop(self, *, drain: bool = False) -> None:
        opt_step = getattr(self._bindings, "optimizer_step", None)
        if callable(opt_step) and getattr(opt_step, "trunk_rewarm_scale", None) == self.rewarm_scale:
            try:
                setattr(opt_step, "trunk_rewarm_scale", None)
            except (AttributeError, TypeError):
                pass
        super().stop(drain=drain)

    def _safe_point_ctx(self):
        sp = getattr(self._native, "_safe_point", None)
        return sp() if callable(sp) else contextlib.nullcontext()

    def _after_trunk_overwrite(self) -> None:
        if self._optimized_recipe and str(getattr(self._bindings, "device", "cuda")).startswith("cuda") and torch.cuda.is_available():
            from mesh.participant.backends.spark_native import optimized_recipe as opt_rec

            opt_rec.clear_step_caches()
        head = getattr(self._bindings, "bounded_head", None)
        if head is not None and hasattr(head, "invalidate"):
            head.invalidate()

    def swap_ready_installs(self, *, step: int | None = None, phase_timer: Any = None) -> list[InstallReady]:
        t_poll = phase_timer.start() if phase_timer is not None else 0
        ready = self.learner.poll_installs()
        if phase_timer is not None:
            phase_timer.stop("trunk_poll_install", t_poll)
        if not ready:
            return []
        with self._safe_point_ctx():
            req_boundary = getattr(self._native, "require_optimizer_boundary", None)
            if callable(req_boundary):
                req_boundary()
            t_swap = phase_timer.start(cuda=True) if phase_timer is not None else 0
            installed = self.learner.swap_installs(
                ready,
                verify_bits=bool(getattr(self, "_live_digest_compare", False)),
            )
            if installed:
                self._after_trunk_overwrite()
            if phase_timer is not None:
                swap_ns = phase_timer.elapsed_ns(t_swap, cuda=True)
                fold_ns = int(getattr(self.learner, "_last_swap_fold_ns", 0))
                phase_timer.add_ns("fold", min(fold_ns, swap_ns))
                phase_timer.add_ns("trunk_poll_install", max(0, swap_ns - fold_ns))
            if installed:
                self.installs_applied += len(installed)
                self._record_install_journal(
                    self.last_step if step is None else int(step),
                    installed,
                    phase_timer=phase_timer,
                )
        return list(installed)

    def after_optimizer_step(
        self,
        step: int,
        tokens_this_step: int,
        *,
        step_s: float | None = None,
        phase_timer: Any = None,
    ) -> list[InstallReady]:
        now = time.monotonic()
        if step_s is None and self._last_step_t is not None:
            step_s = max(1e-6, now - self._last_step_t)
        self._last_step_t = now
        self.last_step = int(step)
        t_offer = phase_timer.start(cuda=True) if phase_timer is not None else 0
        self.learner.on_step_completed(int(step), int(tokens_this_step), step_s=step_s)
        if phase_timer is not None:
            phase_timer.stop("trunk_offer_build", t_offer, cuda=True)
        self.steps_notified += 1
        installed = self.swap_ready_installs(step=int(step), phase_timer=phase_timer)
        self._report_trunk_health()
        scale = self.rewarm_scale(int(step))
        if installed or (int(step) % 10 == 0):
            t_log = phase_timer.start() if phase_timer is not None else 0
            rec = {
                "step": int(step),
                "tokens_this_step": int(tokens_this_step),
                "installs_applied": int(self.installs_applied),
                "rewarm_scale": round(float(scale), 6),
                "versions": self.versions(),
                "installed": [
                    {
                        "fragment_id": int(it.fragment_id),
                        "version": int(it.version),
                        "digest": str(it.digest),
                        "kind": str(getattr(it, "kind", "update")),
                    }
                    for it in installed
                ],
                "pub_digests": self.pub_digests(),
            }
            keys_seen = self._transport_key_counters()
            if keys_seen:
                rec["transport_keys"] = keys_seen
            health = self.trunk_health()
            if health is not None:
                rec["health"] = health
            print(f"LEGACY_TRUNK_STEP {json.dumps(rec, sort_keys=True)}", flush=True)
            if phase_timer is not None:
                phase_timer.stop("logging", t_log)
        if (
            self._checkpoint_every_steps > 0
            and self._checkpoint_path is not None
            and int(step) > 0
            and (int(step) % self._checkpoint_every_steps) == 0
        ):
            t_ckpt = phase_timer.start() if phase_timer is not None else 0
            self.save_checkpoint()
            if phase_timer is not None:
                phase_timer.stop("checkpoint", t_ckpt)
        return installed

    @staticmethod
    def _bits_equal(a: torch.Tensor, b: torch.Tensor) -> bool:
        if a.dtype != b.dtype or a.shape != b.shape:
            return False
        if a.dtype in (torch.bfloat16, torch.float16):
            aa = a if a.is_contiguous() else a.contiguous()
            bb = b if b.is_contiguous() else b.contiguous()
            return bool(torch.equal(aa.view(torch.int16), bb.view(torch.int16)))
        if a.dtype == torch.float32:
            aa = a if a.is_contiguous() else a.contiguous()
            bb = b if b.is_contiguous() else b.contiguous()
            return bool(torch.equal(aa.view(torch.int32), bb.view(torch.int32)))
        return bool(torch.equal(a, b))

    @torch.no_grad()
    def _verified_live_digest(
        self,
        fragment_id: int,
        expected_digest: str,
        *,
        router: bool = False,
        version: int | None = None,
    ) -> str:
        """Verify live parameter slices match ``slot.pub`` bit-for-bit on-device.

        For non-router fragments right after ``swap_installs``, comparing live
        parameter bits against the already-verified ``slot.pub`` (whose digest
        equals ``expected_digest``) proves ``live_digest == expected_digest``
        without copying the whole fragment back to CPU and running blake2b.
        When ``swap_installs(verify_bits=True)`` already verified every primary
        alias bit inline against its staged ``pub_next`` buffer, the one-shot
        token is consumed here without a second CPU->GPU copy or per-view sync.
        Any single-bit mismatch falls back to the full ``live_digest`` compute.
        """
        fid = int(fragment_id)
        verified_map = getattr(self.learner, "_last_swap_verified_digests", None)
        inline_token = verified_map.pop(fid, None) if isinstance(verified_map, dict) else None
        if router or not getattr(self, "_live_digest_compare", False):
            return self.live_digest(fid)
        slot = self.learner._slots[fid]
        with slot.lock:
            pub = slot.pub
            slot_digest = str(slot.digest)
            layout = slot.layout
        if slot_digest != expected_digest:
            return self.live_digest(fid)
        if version is not None and inline_token == (int(version), expected_digest):
            return expected_digest
        wire_dtype = _router_avg.wire_dtype_of(layout)
        named_by_dev: dict[torch.device, dict[str, torch.Tensor]] = {}
        dev_mismatches: dict[torch.device, torch.Tensor] = {}
        for view in layout.views:
            live = view.select(self.params[view.name]).detach()
            if live.dtype != wire_dtype:
                live = live.to(dtype=wire_dtype)
            dev = live.device
            named = named_by_dev.get(dev)
            if named is None:
                if pub.device == dev and pub.dtype == wire_dtype:
                    src_flat = pub
                else:
                    stage = self.learner._stage_for(dev, wire_dtype, layout.numel)
                    stage.copy_(pub.to(dtype=wire_dtype) if pub.dtype != wire_dtype else pub)
                    src_flat = stage
                named = named_by_dev[dev] = layout.named(src_flat)
            if dev.type == "cpu":
                if not self._bits_equal(live, named[view.key]):
                    return self.live_digest(fid)
            else:
                if not TrunkLearner._record_bits_match(live, named[view.key], dev_mismatches):
                    return self.live_digest(fid)
        if dev_mismatches and any(bool(flag.item()) for flag in dev_mismatches.values()):
            return self.live_digest(fid)
        return expected_digest

    @torch.no_grad()
    def _verified_live_digests_batch(
        self,
        installed: Sequence[InstallReady],
    ) -> list[str | None]:
        """Verify a batch of installed fragments from their destination tensors.

        When ``live_digest_compare`` is OFF (the independent default) and more
        than one fragment was installed in the same update, hashes the installed
        destination bytes in parallel on GIL-released blake2b worker threads
        (pipelined with batched ``_foreach_copy_`` GPU->CPU staging on non-CPU
        devices) and joins all worker threads strictly before returning.
        """
        n = len(installed)
        if n == 0:
            return []
        if n == 1:
            item = installed[0]
            fid = int(item.fragment_id)
            layout = self.learner.layout(fid)
            is_router = bool(getattr(layout, "router", False))
            return [
                self._verified_live_digest(
                    fid,
                    str(item.digest),
                    router=is_router,
                    version=int(item.version),
                )
            ]

        results: list[str | None] = [None] * n
        use_compare = bool(getattr(self, "_live_digest_compare", False))
        cpu_batch: list[tuple[int, dict[str, torch.Tensor]]] = []
        dev_groups: dict[tuple[torch.device, torch.dtype], list[tuple[int, Any, list[torch.Tensor]]]] = {}
        fallback_items: list[tuple[int, int]] = []

        for idx, item in enumerate(installed):
            fid = int(item.fragment_id)
            layout = self.learner.layout(fid)
            is_router = bool(getattr(layout, "router", False))
            if use_compare and not is_router:
                results[idx] = self._verified_live_digest(
                    fid,
                    str(item.digest),
                    router=False,
                    version=int(item.version),
                )
                continue
            # Independent verification: read the installed destination tensors now
            # (strictly after swap_installs and _after_trunk_overwrite).
            verified_map = getattr(self.learner, "_last_swap_verified_digests", None)
            if isinstance(verified_map, dict):
                verified_map.pop(fid, None)
            wire_dtype = _router_avg.wire_dtype_of(layout)
            views = layout.views
            selects = [v.select(self.params[v.name]).detach() for v in views]
            if not selects:
                results[idx] = self.live_digest(fid)
                continue
            first_dev = selects[0].device
            if first_dev.type == "cpu" and all(s.device.type == "cpu" for s in selects):
                named_cpu = {
                    v.key: (s if s.dtype == wire_dtype else s.to(dtype=wire_dtype))
                    for v, s in zip(views, selects)
                }
                cpu_batch.append((idx, named_cpu))
            elif (
                not _STAGED_JOURNAL_VERIFY_DISABLED
                and self._can_stage_views_on_device(selects)
            ):
                dev_groups.setdefault((first_dev, wire_dtype), []).append((idx, layout, selects))
            else:
                fallback_items.append((idx, fid))

        if cpu_batch:
            digs = fragment_digests_parallel([named for _, named in cpu_batch])
            for (idx, _), dig in zip(cpu_batch, digs):
                results[idx] = dig

        if dev_groups:
            total_dev_frags = sum(len(g) for g in dev_groups.values())
            try:
                pool = _get_digest_pool()
                for (dev, wire_dtype), group in dev_groups.items():
                    if len(group) == 1:
                        idx, layout, selects = group[0]
                        dev_stage = self.learner._stage_for(dev, wire_dtype, layout.numel)
                        self._stage_views_to_device(layout, selects, dev_stage)
                        cpu_stage = self.learner._stage_for(torch.device("cpu"), wire_dtype, layout.numel)
                        cpu_stage.copy_(dev_stage)
                        results[idx] = layout.digest(cpu_stage)
                        continue
                    # Double-buffered CPU ring (slot 0 reuses persistent cpu stage; slot 1 is transient)
                    # pipelines batched GPU->CPU read-back with GIL-released blake2b worker threads.
                    max_numel = max(int(layout.numel) for _, layout, _ in group)
                    ring_bufs = [
                        self.learner._stage_for(torch.device("cpu"), wire_dtype, max_numel),
                        torch.empty(max_numel, dtype=wire_dtype, device="cpu"),
                    ]
                    ring_pending: list[tuple[int, list[Any]] | None] = [None, None]
                    try:
                        for step_i, (idx, layout, selects) in enumerate(group):
                            slot_i = step_i & 1
                            prev = ring_pending[slot_i]
                            if prev is not None:
                                prev_idx, prev_futs = prev
                                results[prev_idx] = fragment_state_digest([f.result() for f in prev_futs])
                                ring_pending[slot_i] = None
                            dev_stage = self.learner._stage_for(dev, wire_dtype, layout.numel)
                            self._stage_views_to_device(layout, selects, dev_stage)
                            cpu_view = ring_bufs[slot_i][:layout.numel]
                            cpu_view.copy_(dev_stage)
                            named_cpu = layout.named(cpu_view)
                            futs = [pool.submit(_one_tensor_digest, it) for it in named_cpu.items()]
                            ring_pending[slot_i] = (idx, futs)
                        for pending in ring_pending:
                            if pending is not None:
                                prev_idx, prev_futs = pending
                                results[prev_idx] = fragment_state_digest([f.result() for f in prev_futs])
                    finally:
                        # Ensure all worker threads have finished reading transient buffers before freeing.
                        for pending in ring_pending:
                            if pending is not None:
                                for fut in pending[1]:
                                    try:
                                        fut.result()
                                    except Exception:
                                        pass
                        ring_bufs.clear()
            except Exception as exc:
                _disable_staged_journal_verify(exc, fragments=total_dev_frags)
                for (_dev, wire_dtype), group in dev_groups.items():
                    for idx, layout, selects in group:
                        results[idx] = self._serial_flatten_digest(layout, selects, wire_dtype)

        for idx, fid in fallback_items:
            results[idx] = self.live_digest(fid)

        return results

    @staticmethod
    def _can_stage_views_on_device(selects: Sequence[torch.Tensor]) -> bool:
        """True when all views live on the same non-CPU device (any source dtype,
        including fp32 master parameters with bf16 wire_dtype or mixed dtypes)."""
        if not selects:
            return False
        first_dev = selects[0].device
        return first_dev.type != "cpu" and all(s.device == first_dev for s in selects)

    @staticmethod
    def _stage_views_to_device(
        layout: FragmentLayout,
        selects: Sequence[torch.Tensor],
        dev_stage: torch.Tensor,
    ) -> None:
        """Copy ``selects`` into contiguous ``dev_stage`` via ``torch._foreach_copy_``,
        grouped by source dtype so fp32 master weights and mixed-dtype fragments cast
        to ``wire_dtype`` on-device before a single DtoH transfer."""
        named_stage = layout.named(dev_stage)
        by_dtype: dict[torch.dtype, tuple[list[torch.Tensor], list[torch.Tensor]]] = {}
        for v, s in zip(layout.views, selects):
            grp = by_dtype.get(s.dtype)
            if grp is None:
                grp = by_dtype[s.dtype] = ([], [])
            grp[0].append(named_stage[v.key])
            grp[1].append(s)
        for dsts, srcs in by_dtype.values():
            torch._foreach_copy_(dsts, srcs)

    @staticmethod
    def _serial_flatten_digest(
        layout: FragmentLayout,
        selects: Sequence[torch.Tensor],
        wire_dtype: torch.dtype,
    ) -> str:
        sliced = {v.key: s for v, s in zip(layout.views, selects)}
        flat = layout.flatten(sliced, dtype=wire_dtype, device="cpu")
        return layout.digest(flat)

    @torch.no_grad()
    def live_digest(self, fragment_id: int) -> str:
        layout = self.learner.layout(int(fragment_id))
        wire_dtype = _router_avg.wire_dtype_of(layout)
        views = layout.views
        selects = [v.select(self.params[v.name]).detach() for v in views]
        if selects:
            first_dev = selects[0].device
            if first_dev.type == "cpu" and all(s.device.type == "cpu" for s in selects):
                named_cpu = {
                    v.key: (s if s.dtype == wire_dtype else s.to(dtype=wire_dtype))
                    for v, s in zip(views, selects)
                }
                return fragment_digest_of(named_cpu)
            if (
                not _STAGED_JOURNAL_VERIFY_DISABLED
                and self._can_stage_views_on_device(selects)
            ):
                try:
                    dev_stage = self.learner._stage_for(first_dev, wire_dtype, layout.numel)
                    self._stage_views_to_device(layout, selects, dev_stage)
                    cpu_stage = self.learner._stage_for(torch.device("cpu"), wire_dtype, layout.numel)
                    cpu_stage.copy_(dev_stage)
                    return layout.digest(cpu_stage)
                except Exception as exc:
                    _disable_staged_journal_verify(exc, fragments=1)
        return self._serial_flatten_digest(layout, selects, wire_dtype)

    @torch.no_grad()
    def live_digests(self) -> dict[int, str]:
        return {p: self.live_digest(p) for p in range(self.n_fragments)}


class MLXLegacyTrunkAdapter(LegacyTrunkAdapter):
    """Bind a native MLX learner (``MLXParticipant`` / ``ResidentSession``) to ``TrunkLearner``."""

    def __init__(
        self,
        target: Any,
        *,
        node_id: int,
        incarnation: int,
        is_owner: bool,
        cfg: LearnerConfig,
        transport: Any,
        n_fragments: int,
        run_id: str,
        router_family: bool = False,
        dense_sensitive_sync: bool | None = None,
        owns_transport: bool = False,
        initial_version: int = 0,
        on_incarnation: Callable[[int], None] | None = None,
        install_journal_path: str | os.PathLike | None = None,
        checkpoint_path: str | os.PathLike | None = None,
        checkpoint_every_steps: int = 0,
        max_install_history: int = 1024,
    ) -> None:
        import dataclasses

        participant, session = _unwrap_mlx_session(target)
        self._participant = participant
        self._session = session

        shadow, canon_to_mlx, canon_to_beta = extract_mlx_trunk_params(
            session,
            router_family=router_family,
        )
        self.shadow = shadow
        self._canon_to_mlx = canon_to_mlx
        self._canon_to_beta = canon_to_beta
        fragments, sensitive_names = build_trunk_fragments(
            self.shadow,
            n_fragments=n_fragments,
            router_family=router_family,
        )
        self.fragments = fragments
        self.sensitive_names = sensitive_names

        use_dense_scalars = (
            os.environ.get("MESH_GDN2_SCALAR_SYNC") == "trunk_avg"
            if dense_sensitive_sync is None
            else bool(dense_sensitive_sync)
        )
        if use_dense_scalars:
            os.environ["MESH_GDN2_SCALAR_SYNC"] = "trunk_avg"
            dense_names = dense_sensitive_trunk_names(self.shadow)
            if dense_names and not cfg.csrda.dense_sensitive_names:
                cfg = dataclasses.replace(
                    cfg,
                    sensitive_names=tuple(sensitive_names),
                    csrda=dataclasses.replace(cfg.csrda, dense_sensitive_names=dense_names),
                )
        elif not cfg.sensitive_names:
            cfg = dataclasses.replace(cfg, sensitive_names=tuple(sensitive_names))
        self.dense_sensitive_names = tuple(cfg.csrda.dense_sensitive_names)
        self.pull_calls = 0
        self.pull_tensors_copied = 0
        self.pull_tensors_viewed = 0
        # Views instead of copies need every install to refresh its fragment first (it then gets
        # memory of its own): that is what fold_on_install does.  Without it the shadow stays the
        # copy it always was.
        self.shadow_zero_copy = False
        self._shadow_views: set[str] = set()

        def _on_reset(fragment_id: int, views: Sequence[TensorFragmentView]) -> None:
            reset_mlx_optimizer_slices(self._session, self._canon_to_mlx, views)

        # Keep MESH_TRUNK_ROUTER_FAMILY set for the process lifetime so
        # FragmentLayout.class_of / .router read it on every step.
        os.environ["MESH_TRUNK_ROUTER_FAMILY"] = "1" if router_family else "0"
        learner = TrunkLearner(
            fragments=fragments,
            params=self.shadow,
            node_id=node_id,
            incarnation=incarnation,
            is_owner=is_owner,
            cfg=cfg,
            transport=transport,
            device=torch.device("cpu"),
            sensitive_names=sensitive_names,
            run_epoch=cfg.run_epoch,
            initial_version=initial_version,
            on_reset=_on_reset,
            on_incarnation=on_incarnation,
        )

        super().__init__(
            learner=learner,
            transport=transport,
            run_id=run_id,
            run_epoch=cfg.run_epoch,
            owns_transport=owns_transport,
            router_family=router_family,
            install_journal_path=install_journal_path,
            checkpoint_path=checkpoint_path,
            checkpoint_every_steps=checkpoint_every_steps,
            max_install_history=max_install_history,
        )
        if bool(cfg.fold_on_install) and len(getattr(learner, "_aliases", ())) == 1:
            self.shadow_zero_copy = True
            self.pull_from_mlx()

    def _participant_lock_ctx(self):
        lock = getattr(self._participant, "_lock", None)
        return lock if lock is not None else contextlib.nullcontext()

    def _commit_guard_ctx(self):
        guard = getattr(self._participant, "_commit_guard", None)
        if not callable(guard):
            guard = getattr(self._session, "_commit_guard", None)
        return guard() if callable(guard) else contextlib.nullcontext()

    @staticmethod
    def _host_view_of(arr: Any, like: torch.Tensor) -> torch.Tensor | None:
        """A torch tensor over the device array's own memory (no copy), or None when the array cannot
        stand in for ``like`` as it is.  The tensor keeps the array alive; device arrays are never
        changed in place by the session (an update makes a new array), so the tensor is a fixed
        picture of the parameter at this moment."""
        try:
            import mlx.core as mx  # type: ignore[import-not-found]
        except ModuleNotFoundError:
            return None
        if not isinstance(arr, mx.array) or arr.dtype != mx.float32 or like.dtype != torch.float32:
            return None
        if tuple(int(s) for s in arr.shape) != tuple(like.shape):
            return None
        mx.eval(arr)
        host = np.asarray(arr)
        if host.dtype != np.float32 or host.flags.owndata or not host.flags.writeable:
            return None
        return torch.from_numpy(host)

    @torch.no_grad()
    def pull_from_mlx(self, names: Sequence[str] | None = None, *, writable: bool = False) -> None:
        """Bring the shadow tensors of ``names`` up to the live MLX trunk arrays.

        Without ``shadow_zero_copy`` (and always for ``writable``): the bytes are copied, as in
        every release so far.  With it, a shadow tensor that is only read becomes a view of the
        device array's memory: on this hardware that is the same bytes without a second 4.7 GiB
        of them.  ``writable`` (an install is about to write the fragment) gives the tensor memory
        of its own, so a view is never written through."""
        target_names = list(self.shadow) if names is None else list(dict.fromkeys(names))
        if not target_names:
            return
        self.pull_calls += 1
        for canon in target_names:
            if canon in self._canon_to_mlx:
                arr = self._session.model.params[self._canon_to_mlx[canon]]
            elif canon in self._canon_to_beta:
                arr = self._session.model.beta[self._canon_to_beta[canon]]
            else:
                continue
            dst = self.shadow[canon]
            if self.shadow_zero_copy and not writable:
                view = self._host_view_of(arr, dst)
                if view is not None:
                    dst.set_(view)
                    self._shadow_views.add(canon)
                    self.pull_tensors_viewed += 1
                    continue
            src = _mlx_array_to_torch_cpu(arr).to(dtype=dst.dtype)
            if canon in self._shadow_views:
                # The tensor is a view of a device array: give it this fresh copy as its memory
                # (copying INTO it would write the device array).
                dst.set_(src)
                self._shadow_views.discard(canon)
            else:
                dst.copy_(src)
            self.pull_tensors_copied += 1

    def _due_fragment_names(self, step: int) -> list[str]:
        """Return canonical parameter names belonging ONLY to fragments due at ``step``."""
        step = int(step)
        if step < 1:
            return []
        H = int(self.learner.cfg.H)
        due = step % H
        names: list[str] = []
        for slot, offset in zip(self.learner._slots, self.learner._offsets):
            need = False
            with slot.lock:
                if slot.layout.router:
                    need = (step - int(slot.router_last_capture_step) >= H) and (slot.ready is None)
                elif self.learner.cfg.anchor_windows and slot.anchored:
                    # on_step_completed increments c_steps by 1 before checking >= H
                    next_c_steps = int(slot.c_steps) + 1
                    p1_due = self.learner._p1_due(slot) if hasattr(self.learner, "_p1_due") else False
                    need = (next_c_steps >= H or p1_due) and (slot.ready is None)
                else:
                    need = offset == due
            if need:
                names.extend(v.name for v in slot.layout.views)
        return list(dict.fromkeys(names))

    @torch.no_grad()
    def push_to_mlx(self, names: Sequence[str]) -> None:
        """Atomically publish updated CPU shadow tensors back into ``session.model.params``."""
        touched_params: dict[str, Any] = {}
        touched_beta: dict[int, Any] = {}
        eval_items: list[Any] = []
        for canon in set(names):
            if canon in self._canon_to_mlx:
                mlx_name = self._canon_to_mlx[canon]
                template = self._session.model.params[mlx_name]
                arr = _torch_cpu_to_mlx_array(self.shadow[canon], template)
                touched_params[mlx_name] = arr
                eval_items.append(arr)
            elif canon in self._canon_to_beta:
                layer_idx = self._canon_to_beta[canon]
                template = self._session.model.beta[layer_idx]
                arr = _torch_cpu_to_mlx_array(self.shadow[canon], template)
                touched_beta[layer_idx] = arr
                eval_items.append(arr)
        if not touched_params and not touched_beta:
            return
        try:
            import mlx.core as mx  # type: ignore[import-not-found]
        except ModuleNotFoundError:
            mx = None
        if mx is not None:
            mx_items = [x for x in eval_items if isinstance(x, mx.array)]
            if mx_items:
                mx.eval(*mx_items)
        with self._commit_guard_ctx():
            if touched_params:
                next_params = dict(self._session.model.params)
                next_params.update(touched_params)
                self._session.model.params = next_params
            if touched_beta:
                next_beta = dict(self._session.model.beta)
                next_beta.update(touched_beta)
                self._session.model.beta = next_beta

    def swap_ready_installs(self, *, step: int | None = None, phase_timer: Any = None) -> list[InstallReady]:
        t_poll = phase_timer.start() if phase_timer is not None else 0
        ready = self.learner.poll_installs()
        if phase_timer is not None:
            phase_timer.stop("trunk_poll_install", t_poll)
        if not ready:
            return []
        with self._participant_lock_ctx():
            t_swap = phase_timer.start() if phase_timer is not None else 0
            # Pull ONLY the fragments being installed (needed for fold_on_install
            # delta calculation before overwrite); never copy the entire trunk.
            ready_names: list[str] = []
            for item in ready:
                layout = self.learner.layout(item.fragment_id)
                ready_names.extend(v.name for v in layout.views)
            if self.learner.cfg.fold_on_install and ready_names:
                self.pull_from_mlx(ready_names, writable=True)
            installed = self.learner.swap_installs(ready)
            if installed:
                touched: list[str] = []
                for item in installed:
                    layout = self.learner.layout(item.fragment_id)
                    touched.extend(v.name for v in layout.views)
                self.push_to_mlx(touched)
            if self.shadow_zero_copy and ready_names:
                # The install is in the session's arrays now: back to views of them.
                self.pull_from_mlx(ready_names)
            if phase_timer is not None:
                swap_ns = phase_timer.elapsed_ns(t_swap, cuda=True)
                fold_ns = int(getattr(self.learner, "_last_swap_fold_ns", 0))
                phase_timer.add_ns("fold", min(fold_ns, swap_ns))
                phase_timer.add_ns("trunk_poll_install", max(0, swap_ns - fold_ns))
            if installed:
                self.installs_applied += len(installed)
                self._record_install_journal(
                    self.last_step if step is None else int(step),
                    installed,
                    phase_timer=phase_timer,
                )
        return list(installed)

    def after_optimizer_step(
        self,
        step: int,
        tokens_this_step: int,
        *,
        step_s: float | None = None,
        phase_timer: Any = None,
    ) -> list[InstallReady]:
        now = time.monotonic()
        if step_s is None and self._last_step_t is not None:
            step_s = max(1e-6, now - self._last_step_t)
        self._last_step_t = now
        self.last_step = int(step)
        with self._participant_lock_ctx():
            t_offer = phase_timer.start() if phase_timer is not None else 0
            if self.shadow_zero_copy:
                # Views cost nothing to refresh, and a view left on an older array would keep
                # that array (a whole superseded parameter) alive: all of them, every step.
                self.pull_from_mlx()
            else:
                due_names = self._due_fragment_names(int(step))
                if due_names:
                    self.pull_from_mlx(due_names)
            self.learner.on_step_completed(int(step), int(tokens_this_step), step_s=step_s)
            if phase_timer is not None:
                phase_timer.stop("trunk_offer_build", t_offer)
            self.steps_notified += 1
        installed = self.swap_ready_installs(step=int(step), phase_timer=phase_timer)
        self._report_trunk_health()
        if (
            self._checkpoint_every_steps > 0
            and self._checkpoint_path is not None
            and int(step) > 0
            and (int(step) % self._checkpoint_every_steps) == 0
        ):
            t_ckpt = phase_timer.start() if phase_timer is not None else 0
            self.save_checkpoint()
            if phase_timer is not None:
                phase_timer.stop("checkpoint", t_ckpt)
        return installed

    @torch.no_grad()
    def live_digest(self, fragment_id: int) -> str:
        with self._participant_lock_ctx():
            self.pull_from_mlx()
            layout = self.learner.layout(int(fragment_id))
            sliced = {v.key: v.select(self.shadow[v.name]) for v in layout.views}
            flat = layout.flatten(sliced, dtype=_router_avg.wire_dtype_of(layout), device="cpu")
            return layout.digest(flat)

    @torch.no_grad()
    def live_digests(self) -> dict[int, str]:
        with self._participant_lock_ctx():
            self.pull_from_mlx()
            out: dict[int, str] = {}
            for p in range(self.n_fragments):
                layout = self.learner.layout(p)
                sliced = {v.key: v.select(self.shadow[v.name]) for v in layout.views}
                flat = layout.flatten(sliced, dtype=_router_avg.wire_dtype_of(layout), device="cpu")
                out[p] = layout.digest(flat)
            return out


# ---------------------------------------------------------------------------
# TrunkClient binding (reuses mesh.runtime.trunk_client.TrunkClient unchanged)
# ---------------------------------------------------------------------------

class LegacyTrunkClientAdapter:
    """Bind a native Spark or MLX learner to ``TrunkClient`` (unchanged)."""

    def __init__(
        self,
        target: Any,
        *,
        backend: str,
        journal_dir: str | os.PathLike,
        node_id: int,
        incarnation: int,
        run_epoch: int,
        config_digest: str,
        roster_epoch: int,
        n_fragments: int,
        config: CoupledSparseRDAConfig | None = None,
        fetch_root=None,
        require_pinned_numeric_abi: bool = False,
    ) -> None:
        self.backend = str(backend)
        self._target = target
        self._is_spark = self.backend == "cuda"
        if self._is_spark:
            native, bindings, model, _opt = _unwrap_spark_components(target)
            self._native = native
            self._bindings = bindings
            self._live_params = extract_spark_trunk_params(
                model,
                adapter_ids=_spark_adapter_param_ids(bindings),
                router_family=False,
            )
            self.references = {
                k: t.detach().to(device="cpu").contiguous().clone()
                for k, t in self._live_params.items()
            }
            self._mlx_session = None
            self._mlx_participant = None
            self._canon_to_mlx: dict[str, str] = {}
        else:
            participant, session = _unwrap_mlx_session(target)
            self._native = None
            self._bindings = None
            self._live_params = {}
            self._mlx_participant = participant
            self._mlx_session = session
            shadow, canon_to_mlx, _ = extract_mlx_trunk_params(session, router_family=False)
            self.references = shadow
            self._canon_to_mlx = canon_to_mlx

        fragments, sensitive_names = build_trunk_fragments(
            self.references,
            n_fragments=n_fragments,
            router_family=False,
        )
        self.fragments = fragments
        self.sensitive_names = sensitive_names
        self.installs_applied = 0

        def _on_installed(fragment_id: int, transition) -> None:
            self._apply_fragment_to_native(fragment_id)
            self.installs_applied += 1

        self.client = TrunkClient(
            journal_dir,
            node_id=node_id,
            incarnation=incarnation,
            run_epoch=run_epoch,
            config_digest=config_digest,
            roster_epoch=roster_epoch,
            fragment_views=fragments,
            references=self.references,
            config=config or CoupledSparseRDAConfig(pull_lr=1.0),
            sensitive_names=sensitive_names,
            fetch_root=fetch_root,
            on_installed=_on_installed,
            require_pinned_numeric_abi=require_pinned_numeric_abi,
        )

    @torch.no_grad()
    def _apply_fragment_to_native(self, fragment_id: int) -> None:
        views = self.fragments[int(fragment_id)]
        if self._is_spark:
            sp = getattr(self._native, "_safe_point", None)
            ctx = sp() if callable(sp) else contextlib.nullcontext()
            with ctx:
                for view in views:
                    src = view.select(self.references[view.name])
                    dst = view.select(self._live_params[view.name])
                    dst.copy_(src.to(device=dst.device, dtype=dst.dtype))
                if bool(getattr(self._bindings, "optimized_recipe", False)):
                    from mesh.participant.backends.spark_native import optimized_recipe as opt_rec

                    opt_rec.clear_step_caches()
        else:
            lock = getattr(self._mlx_participant, "_lock", None) or getattr(self._mlx_session, "_lock", None)
            guard = getattr(self._mlx_participant, "_commit_guard", None)
            if not callable(guard):
                guard = getattr(self._mlx_session, "_commit_guard", None)
            with (lock if lock is not None else contextlib.nullcontext()):
                touched: dict[str, Any] = {}
                for view in views:
                    mlx_name = self._canon_to_mlx[view.name]
                    template = self._mlx_session.model.params[mlx_name]
                    touched[mlx_name] = _torch_cpu_to_mlx_array(self.references[view.name], template)
                with (guard() if callable(guard) else contextlib.nullcontext()):
                    next_params = dict(self._mlx_session.model.params)
                    next_params.update(touched)
                    self._mlx_session.model.params = next_params

    def close(self) -> None:
        self.client.close()


# ---------------------------------------------------------------------------
# Authenticated policy-gated factory
# ---------------------------------------------------------------------------

def _node_id_from_participant(participant_id: str | int) -> int:
    if isinstance(participant_id, int) and participant_id >= 0:
        return int(participant_id)
    text = str(participant_id).strip()
    if text.isdigit():
        return int(text)
    digest = hashlib.blake2b(text.encode("utf-8"), digest_size=4).digest()
    return int.from_bytes(digest, "big") & 0x7FFFFFFF


def attach_legacy_trunk_adapter(
    target: Any,
    *,
    backend: str,
    run_object: Mapping[str, Any],
    participant_id: str | int,
    incarnation: int,
    is_owner: bool = True,
    transport: Any = None,
    start: bool = True,
    on_incarnation: Callable[[int], None] | None = None,
    install_journal_path: str | os.PathLike | None = None,
    checkpoint_path: str | os.PathLike | None = None,
    node_key_path: str | os.PathLike | None = None,
    join_token_path: str | os.PathLike | None = None,
    control_store: Any = None,
    open_admission_reader: Any = None,
    learner_proof_provider: Any = None,
    swarm_control_file: str | os.PathLike | None = None,
    dist_bootstrap: Sequence[str] | None = None,
    dist_store_dir: str | os.PathLike | None = None,
    dist_trusted_only: bool = False,
    dist_own_url: str = "",
    relay_set_provider: Callable[[], Mapping[str, Any] | None] | None = None,
    published_blob_cache_dir: str | os.PathLike | None = None,
) -> SparkLegacyTrunkAdapter | MLXLegacyTrunkAdapter:
    """Attach a native Spark or MLX learner to the legacy trunk home.

    ``relay_set_provider`` (used only by a run that seals ``legacy_trunk_home.relay_ids``): returns
    the relay set of the newest signed head the learner verified; the trunk transport then sends to
    every ACTIVE relay of that set instead of the sealed list (mesh.runtime.trunk_seats).

    Fails closed with ``DynError(REFUSED_POLICY)`` unless the authenticated
    ``run_object`` explicitly declares ``trunk_authority == "legacy_home"``
    with a valid ``legacy_trunk_home`` configuration block.
    """
    if not _ta.legacy_trunk_home_enabled(dict(run_object)):
        raise DynError(
            D.REFUSED_POLICY,
            "legacy trunk adapter requires authenticated trunk_authority == 'legacy_home'",
        )
    policy = _ta.validate(dict(run_object))
    applied_env = _apply_policy_process_env(policy)
    node_id = _node_id_from_participant(participant_id)
    run_id = str(policy["run_id"])
    n_fragments = int(policy.get("n_fragments", 24))
    router_family = bool(policy.get("router_family", False))
    gdn2_sync = str(applied_env.get("MESH_GDN2_SCALAR_SYNC", "off")) == "trunk_avg"
    cfg = learner_config_from_policy(policy)
    checkpoint_every = int(policy.get("checkpoint_every_steps", 0))
    live_digest_compare = bool(policy.get("live_digest_compare", False))

    owns_transport = False
    if transport is None:
        relays = tuple(str(r) for r in policy["relays"])
        auth_ctx = None
        if str(policy.get("auth_mode", "fleet_ed25519")) == "fleet_ed25519":
            from mesh.control import open_admission as _OA_ltb
            from mesh.runtime.backbone import trunk_auth as _trunk_auth
            auth_ctx = _trunk_auth.LearnerTrunkAuth.from_runtime(
                run_id=run_id,
                participant_id=str(participant_id),
                node_id=node_id,
                policy=policy,
                node_key_path=node_key_path,
                join_token_path=join_token_path,
                run_object=dict(run_object),
                open_admission_reader=open_admission_reader,
                control_store=control_store,
                learner_proof_provider=learner_proof_provider,
                participant_incarnation=(int(incarnation) if _OA_ltb.is_enabled(run_object) else None),
            )
            if auth_ctx.open_admission_reader is not None:
                auth_ctx.verify_self_admission(incarnation=int(incarnation))
        # the run's sealed keepalive for the trunk lane's channels (relay_tier_policy.wide_area), if any
        from mesh.control import wide_area as _wide_area
        from mesh.runtime.backbone import trunk_transport as _trunk_transport
        _trunk_transport.use_keepalive(_wide_area.keepalive_options(run_object))
        transport = RelayLearnerTransport(
            relays,
            run_id=run_id,
            node_id=node_id,
            start=True,
            blocking=True,
            auth=auth_ctx,
        )
        from mesh.runtime import trunk_seats as _trunk_seats
        if _trunk_seats.enabled(dict(run_object)) and relay_set_provider is None:
            # no head keeper in this process: the quorum-signed bootstrap record, when the run seals one
            relay_set_provider = _trunk_seats.bootstrap_relay_set(dict(run_object), relays)
        if _trunk_seats.enabled(dict(run_object)) and relay_set_provider is not None:
            _seat_dir = _trunk_seats.SeatDirectory(dict(run_object), relay_set=relay_set_provider, poll_s=2.0)
            from mesh.runtime.backbone.trunk_transport import endpoint_order_for as _order
            transport.use_seats(source=lambda _d=_seat_dir, _n=node_id: _order(_d.endpoints(), _n, prefer_local=False))
        # Sealed relay_tier_policy.wide_area.relay_band_ms: the trunk lane reads from and sends to the relays
        # nearest by this learner's own measurement at its start (mesh/participant/relay_latency.py), instead
        # of every relay in an order by node id. Measured once here: the periodic measurement and the move
        # back to a nearer relay are not wired into this process (unpublished engineering notes).
        from mesh.participant import relay_latency as _relay_latency
        _latency = _relay_latency.for_run(dict(run_object), key=str(int(node_id)).encode())
        if _latency is not None:
            _keep = int(_wide_area.value(dict(run_object), "nearest_relays") or 3)
            _all = (lambda _d=_seat_dir: list(_d.endpoints())) if (
                _trunk_seats.enabled(dict(run_object)) and relay_set_provider is not None) else (lambda: list(relays))
            try:
                transport.adopt_channels(_relay_latency.measure_endpoints(
                    _latency, _all(), parallel=int(_wide_area.value(dict(run_object), "join_fanout") or 8),
                    keep=lambda order: order[:_keep]))
                transport.use_seats(source=lambda: _latency.order(_all())[:_keep])
            except Exception:  # noqa: BLE001 - no measurement: the order by node id, as without the key
                logger.warning("relay round trips could not be measured; relays in the order by node id", exc_info=True)
        # sealed offer_coding: the upload's coding (the frames and the envelope are built as always)
        transport.offer_coding = str(policy.get("offer_coding", "") or "")
        transport.accept_zstd_absolute = int(policy.get("publication_zstd_level", 0) or 0) > 0   # sealed: absolutes through zstd
        from mesh.control import content_keys as _content_keys
        if _content_keys.policy_from_run_object(run_object)["mode"] == "required":
            # sealed transport_security.content_keys: relays serve this learner sealed envelopes. Its hybrid key
            # is made here, in memory; epoch keys are asked for through the sealed gateway with its admission
            # record as evidence, signed with its node key, and are never written anywhere.
            transport.content_keys = _learner_key_ring(dict(run_object), auth_ctx, str(participant_id), node_key_path)
        if isinstance(policy.get("relay_egress_budget"), dict):
            transport.reader_id = str(int(node_id))      # sealed relay_egress_budget: name this node on reads
        _swarm_control = str(swarm_control_file or "")
        if isinstance(policy.get("trunk_swarm"), dict) and _swarm_control:
            # sealed trunk_swarm: published blobs through the peer process of this host (swarm_peer.py); the
            # training process itself still dials only its relays and loopback. Without the sealed key the
            # control file is ignored.
            from mesh.runtime.trunk_syncer.swarm_peer import LocalSwarmPeer, SwarmBlobTransport
            transport = SwarmBlobTransport(transport, LocalSwarmPeer(_swarm_control).fetch)
        if isinstance(policy.get("dist_mirrors"), dict) and dist_bootstrap:
            # sealed dist_mirrors (dist.py): published blobs by outbound HTTP from the operator's mirrors, each
            # checked against the content id of its home-signed record; the relay for whatever the mirrors do
            # not deliver. This process opens connections and never listens. Without the sealed key the
            # addresses are ignored.
            from mesh.runtime.trunk_syncer import dist as _dist
            # volunteer mirrors (sealed dist_mirrors.volunteers): the learner's key signs its complaints and byte
            # counts; dist_trusted_only is the learner's own choice never to dial a volunteer; dist_store_dir is
            # where verified blobs are written for the serve process the participant may run beside this one
            _identity = ({"seed": bytes(auth_ctx.seed), "participant_id": str(participant_id), "incarnation": int(incarnation)}
                         if auth_ctx is not None and getattr(auth_ctx, "seed", None) else None)
            _fetcher = _dist.learner_fetcher(policy["dist_mirrors"], run_id=run_id, node_id=node_id,
                                             bootstrap=[str(u) for u in dist_bootstrap], identity=_identity,
                                             trusted_only=bool(dist_trusted_only), store_dir=dist_store_dir, own_url=str(dist_own_url or ""))
            if _fetcher is not None:
                transport = _dist.MirrorBlobTransport(transport, _fetcher)
        if bool(policy.get("checkpoint_free", False)) and published_blob_cache_dir:
            from mesh.runtime.published_blob_cache import CachedTrunkBlobTransport, PublishedBlobCache
            transport = CachedTrunkBlobTransport(transport, PublishedBlobCache(published_blob_cache_dir))
        owns_transport = True

    if backend == "cuda":
        adapter: SparkLegacyTrunkAdapter | MLXLegacyTrunkAdapter = SparkLegacyTrunkAdapter(
            target,
            node_id=node_id,
            incarnation=int(incarnation),
            is_owner=bool(is_owner),
            cfg=cfg,
            transport=transport,
            n_fragments=n_fragments,
            run_id=run_id,
            router_family=router_family,
            dense_sensitive_sync=gdn2_sync,
            owns_transport=owns_transport,
            on_incarnation=on_incarnation,
            install_journal_path=install_journal_path,
            checkpoint_path=checkpoint_path,
            checkpoint_every_steps=checkpoint_every,
            live_digest_compare=live_digest_compare,
        )
    elif backend == "mlx-metal":
        adapter = MLXLegacyTrunkAdapter(
            target,
            node_id=node_id,
            incarnation=int(incarnation),
            is_owner=bool(is_owner),
            cfg=cfg,
            transport=transport,
            n_fragments=n_fragments,
            run_id=run_id,
            router_family=router_family,
            dense_sensitive_sync=gdn2_sync,
            owns_transport=owns_transport,
            on_incarnation=on_incarnation,
            install_journal_path=install_journal_path,
            checkpoint_path=checkpoint_path,
            checkpoint_every_steps=checkpoint_every,
        )
    else:
        raise DynError(D.REFUSED_POLICY, f"unsupported backend for legacy trunk home: {backend!r}")
    # update_guards hook: offers cite the grants the data client completed (None unless sealed).
    from mesh.guards.grant_citation import ledger_for as _citation_ledger_for
    adapter.learner.grant_citations = _citation_ledger_for(dict(run_object), str(participant_id), int(incarnation))
    from mesh.guards.spot_commit import attach_native_state_commitment as _spot_commit; _spot_commit(adapter, dict(run_object))  # update_guards hook: sealed spot_state_commitment (key absent: nothing attached)
    from mesh.guards.spot_span import attach_native as _spot_span; _spot_span(adapter, dict(run_object), str(participant_id), int(incarnation))  # update_guards hook: sealed spot_data_span (key absent: nothing attached)
    from mesh.guards.spot_window import attach_native_audit as _spot_audit; _spot_audit(adapter, dict(run_object), str(participant_id), int(incarnation))  # update_guards hook: sealed spot_data_span + spot_audit_every (either absent: nothing attached)
    from mesh.guards.spot_window_mlx import attach_mlx_audit as _spot_audit_mlx; _spot_audit_mlx(adapter, dict(run_object), str(participant_id), int(incarnation))  # the same sealed keys, the Mac (MLX) adapter only (either key absent, or the torch adapter: nothing attached)
    _quorum_hold_s = float(policy.get("quorum_hold_s", 0.0) or 0.0)
    if _quorum_hold_s > 0.0:
        # sealed quorum_hold_s: the home holds a round for its owners, so an owner's offer that no relay
        # acknowledged is sent again (the same envelope) for at most that long. Key absent: never called.
        adapter.learner.set_owner_offer_resend(_quorum_hold_s)

    restored_info = None
    if not bool(policy.get("checkpoint_free", False)) and checkpoint_path is not None and Path(checkpoint_path).is_file():
        try:
            restored_info = adapter.load_checkpoint(checkpoint_path)
        except Exception as _refusal:  # noqa: BLE001 - re-raised below, as before, unless the learner chose the fallback
            from mesh.runtime import local_checkpoint_fallback as _ckpt_fallback
            _line = _ckpt_fallback.refused_by_restore(checkpoint_path, _refusal)
            if _line is None:
                raise
            # learner-local ckpt_fallback_previous: the directory is set aside and latest.json names the checkpoint
            # before it; this process has already read the model from the refused one, so it ends as retryable
            raise DynError(D.RETRY_UNAVAILABLE,
                           "local checkpoint refused by the trunk restore and set aside; the next start uses "
                           f"{_line.get('fallback_dir') or 'no local checkpoint'}") from _refusal

    effective_summary = {
        "backend": backend,
        "run_id": run_id,
        "participant_id": str(participant_id),
        "node_id": node_id,
        "incarnation": int(incarnation),
        "n_fragments": n_fragments,
        "H": int(adapter.learner.cfg.H),
        "tau": int(adapter.learner.cfg.tau),
        "density_schedule": list(adapter.learner.cfg.density_schedule),
        "sensitive_density": adapter.learner.cfg.sensitive_density,
        "density_policy": bool(adapter.learner.cfg.density_policy),
        "publication_residual": bool(adapter.learner.cfg.publication_residual),
        "declare_nominal": bool(adapter.learner.cfg.declare_nominal),
        "fragment_hydrate": bool(adapter.learner.cfg.fragment_hydrate),
        "anchor_windows": bool(adapter.learner.cfg.anchor_windows),
        "fold_on_install": bool(adapter.learner.cfg.fold_on_install),
        "schedule_by_version": bool(adapter.learner.cfg.schedule_by_version),
        "p1_partial": bool(adapter.learner.cfg.p1_partial),
        "install_foreach": bool(adapter.learner.cfg.install_foreach),
        "fold_threads": int(adapter.learner.cfg.fold_threads),
        "live_digest_compare": bool(live_digest_compare),
        "poll_workers": int(adapter.learner.cfg.poll_workers),
        "hydrate_workers": int(adapter.learner.cfg.hydrate_workers),
        "router_family": bool(router_family),
        "router_env_live": os.environ.get("MESH_TRUNK_ROUTER_FAMILY"),
        "router_fragment_active": bool(any(adapter.learner.layout(p).router for p in range(adapter.n_fragments))),
        "gdn2_scalar_sync": os.environ.get("MESH_GDN2_SCALAR_SYNC"),
        "dense_sensitive_count": len(adapter.dense_sensitive_names),
        "successor_profile": os.environ.get("MESH_SUCCESSOR_PROFILE", ""),
        "successor_config_sha256": (
            _successor.expected_config_sha256()
            if os.environ.get("MESH_SUCCESSOR_PROFILE")
            else ""
        ),
        "auth_mode": str(policy.get("auth_mode", "fleet_ed25519")),
        "install_mode": str(policy.get("install_mode", "async_unordered")),
        "checkpoint_free": bool(adapter.learner.cfg.checkpoint_free),
        "restored_trunk_checkpoint": restored_info,
    }
    logger.info("LEGACY_TRUNK_EFFECTIVE_CONFIG %s", json.dumps(effective_summary, sort_keys=True))
    print(f"LEGACY_TRUNK_EFFECTIVE_CONFIG {json.dumps(effective_summary, sort_keys=True)}", flush=True)
    if bool(adapter.learner.cfg.checkpoint_free):
        _cf_health = {"checkpoint_mode": "checkpoint-free", "trunk": adapter.learner.health()}
        print(f"LEARNER_HEALTH {json.dumps(_cf_health, sort_keys=True)}", flush=True)

    if start:
        adapter.start()
    return adapter
