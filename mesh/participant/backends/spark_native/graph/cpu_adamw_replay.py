"""Single-pass CPU AdamW replay for canonical frozen-window expert updates."""

from __future__ import annotations

import math
import os
import sys
import threading
from hashlib import sha256
from pathlib import Path
from collections.abc import Callable, Sequence
from functools import lru_cache

import torch


_COMPILE_LOCK = threading.Lock()
_WARMED_EVENT_COUNTS: set[int] = set()
_FUSION_FAILED = False
_CPP_LOAD_LOCK = threading.Lock()
_CPP_EXTENSION = None
_CPP_FAILED = False


def make_functional_replay(events: int) -> Callable:
    """Return an event-specialized, functional AdamW replay graph.

    Every element remains in a CPU register through all logical optimizer
    events. Inductor can therefore read master/m/v/grad once and write the
    three updated state tensors once instead of streaming them per event.
    """
    if events < 1:
        raise ValueError("events must be positive")

    def replay(
        master: torch.Tensor,
        m: torch.Tensor,
        v: torch.Tensor,
        grad: torch.Tensor,
        decay_factors: torch.Tensor,
        update_scales: torch.Tensor,
        sqrt_bias_correction2: torch.Tensor,
        beta1: torch.Tensor,
        beta2: torch.Tensor,
        eps: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        master_out = master
        m_out = m
        v_out = v
        for j in range(events):
            master_out = master_out * decay_factors[j]
            m_out = m_out * beta1 + grad * (1.0 - beta1)
            v_out = v_out * beta2 + grad.square() * (1.0 - beta2)
            denom = v_out.sqrt() / sqrt_bias_correction2[j] + eps
            master_out = master_out + update_scales[j] * (m_out / denom)
        return master_out, m_out, v_out

    return replay


@lru_cache(maxsize=16)
def _compiled_replay(events: int) -> Callable:
    return torch.compile(
        make_functional_replay(events),
        fullgraph=True,
        dynamic=True,
    )


@lru_cache(maxsize=2048)
def _replay_coefficients(
    lrs: tuple[float, ...],
    step: float,
    beta1: float,
    beta2: float,
    eps: float,
    weight_decay: float,
) -> tuple[torch.Tensor, ...]:
    decay_factors = torch.tensor(
        [1.0 - lr * weight_decay for lr in lrs], dtype=torch.float32
    )
    update_scales = torch.tensor(
        [
            -lr / (1.0 - beta1 ** (step + j + 1.0))
            for j, lr in enumerate(lrs)
        ],
        dtype=torch.float32,
    )
    sqrt_bias_correction2 = torch.tensor(
        [math.sqrt(1.0 - beta2 ** (step + j + 1.0)) for j in range(len(lrs))],
        dtype=torch.float32,
    )
    scalars = tuple(
        torch.tensor(value, dtype=torch.float32) for value in (beta1, beta2, eps)
    )
    return decay_factors, update_scales, sqrt_bias_correction2, *scalars


def fused_adamw_replay_(
    master: torch.Tensor,
    m: torch.Tensor,
    v: torch.Tensor,
    grad: torch.Tensor,
    *,
    lrs: Sequence[float],
    step: float,
    betas: tuple[float, float],
    eps: float,
    weight_decay: float,
) -> bool:
    """Apply logical AdamW events in place through one fused CPU pass.

    Returns False without mutating inputs when fusion is disabled, unsupported,
    or compilation fails. The caller can then execute its eager reference path.
    """
    global _FUSION_FAILED

    if os.environ.get("MESH_OFFLOAD_FUSED_REPLAY", "0") != "1" or _FUSION_FAILED:
        return False
    tensors = (master, m, v, grad)
    if not lrs or any(t.device.type != "cpu" for t in tensors):
        return False
    if any(t.dtype != torch.float32 or not t.is_contiguous() for t in tensors):
        return False
    if any(t.numel() != master.numel() for t in tensors[1:]):
        return False

    event_count = len(lrs)
    beta1, beta2 = float(betas[0]), float(betas[1])
    coefficients = _replay_coefficients(
        tuple(float(lr) for lr in lrs),
        float(step),
        beta1,
        beta2,
        float(eps),
        float(weight_decay),
    )
    flat_inputs = tuple(t.reshape(-1) for t in tensors)

    try:
        if event_count not in _WARMED_EVENT_COUNTS:
            with _COMPILE_LOCK:
                if event_count not in _WARMED_EVENT_COUNTS:
                    outputs = _compiled_replay(event_count)(*flat_inputs, *coefficients)
                    _WARMED_EVENT_COUNTS.add(event_count)
                else:
                    outputs = _compiled_replay(event_count)(*flat_inputs, *coefficients)
        else:
            outputs = _compiled_replay(event_count)(*flat_inputs, *coefficients)
    except Exception:  # noqa: BLE001 - eager caller is the correctness fallback
        _FUSION_FAILED = True
        return False

    master.copy_(outputs[0].view_as(master))
    m.copy_(outputs[1].view_as(m))
    v.copy_(outputs[2].view_as(v))
    return True


def _load_cpp_extension():
    global _CPP_EXTENSION, _CPP_FAILED
    if _CPP_EXTENSION is not None:
        return _CPP_EXTENSION
    if _CPP_FAILED:
        return None
    with _CPP_LOAD_LOCK:
        if _CPP_EXTENSION is not None:
            return _CPP_EXTENSION
        if _CPP_FAILED:
            return None
        try:
            from torch.utils.cpp_extension import load

            source = Path(__file__).with_name("csrc") / "cpu_adamw_replay.cpp"
            digest = sha256(source.read_bytes()).hexdigest()[:12]
            interpreter_bin = str(Path(sys.prefix) / "bin")
            path_entries = os.environ.get("PATH", "").split(os.pathsep)
            if interpreter_bin not in path_entries:
                os.environ["PATH"] = os.pathsep.join((interpreter_bin, *path_entries))
            _CPP_EXTENSION = load(
                name=f"mesh_cpu_adamw_replay_{digest}",
                sources=[str(source)],
                extra_cflags=["-O3", "-march=native", "-fopenmp", "-ffp-contract=off"],
                extra_ldflags=["-fopenmp"],
                verbose=os.environ.get("MESH_OFFLOAD_CPP_REPLAY_VERBOSE", "0") == "1",
            )
        except Exception as exc:  # noqa: BLE001 - eager replay remains authoritative
            if os.environ.get("MESH_OFFLOAD_CPP_REPLAY_VERBOSE", "0") == "1":
                print(f"native CPU AdamW replay extension failed: {exc}", flush=True)
            _CPP_FAILED = True
            return None
    return _CPP_EXTENSION


def preload_cpp_replay() -> bool:
    """Build/load the native replay extension before timed training begins."""
    if os.environ.get("MESH_OFFLOAD_CPP_REPLAY", "0") != "1":
        return False
    return _load_cpp_extension() is not None


def cpp_adamw_replay_(
    master: torch.Tensor,
    m: torch.Tensor,
    v: torch.Tensor,
    grad: torch.Tensor,
    *,
    lrs: Sequence[float],
    step: float,
    betas: tuple[float, float],
    eps: float,
    weight_decay: float,
) -> bool:
    """Run allocation-free replay through the native CPU extension."""
    if os.environ.get("MESH_OFFLOAD_CPP_REPLAY", "0") != "1":
        return False
    tensors = (master, m, v, grad)
    if not lrs or any(t.device.type != "cpu" for t in tensors):
        return False
    if any(t.dtype != torch.float32 or not t.is_contiguous() for t in tensors):
        return False
    if any(t.numel() != master.numel() for t in tensors[1:]):
        return False

    extension = _load_cpp_extension()
    if extension is None:
        return False
    beta1, beta2 = float(betas[0]), float(betas[1])
    coefficients = _replay_coefficients(
        tuple(float(lr) for lr in lrs),
        float(step),
        beta1,
        beta2,
        float(eps),
        float(weight_decay),
    )
    threads = max(1, int(os.environ.get("MESH_OFFLOAD_CPP_REPLAY_THREADS", "1") or 1))
    try:
        extension.adamw_replay_(
            master,
            m,
            v,
            grad,
            coefficients[0],
            coefficients[1],
            coefficients[2],
            beta1,
            beta2,
            float(eps),
            threads,
        )
    except Exception:  # noqa: BLE001 - eager replay remains authoritative
        return False
    return True
