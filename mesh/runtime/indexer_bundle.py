"""Leader-exact attention-indexer bundle (2026-09-04, 51f5 post-mortem R3).

The MSA block-selection indexer is four factorized projections per global
attention layer (``index_q_down/up``, ``index_k_down/up``). Averaging those
factor pairs across boxes is destructive (``UV == (UR)(R^-1 V)``: the
factors are not identifiable, and ``mean(U)·mean(V) != mean(UV)``), which is
exactly the owner-only index-KL spike measured on 51f5. So the fleet runs
ONE indexer: a lease-holding owner publishes its trained factors as an
absolute bundle every window; every box installs the bundle verbatim into
the ACTIVE factors used for block selection, and keeps training its own
shadow copy (the nn.Linear parameters) against the shared attention so a
failover leader starts warm. Absolute state is idempotent and hole-tolerant:
a box that misses a window simply installs the next one.

Wire format (``indexer_bundle_v1``): one UTF-8 JSON header line followed by
the concatenated raw tensor bytes in header order::

    {"schema": "indexer_bundle_v1", "dtype": "torch.bfloat16", "step": S,
     "term": T, "entries": [[name, [shape...], numel], ...],
     "checksum": "<blake2b-128 hex of the raw bytes>"}\n<raw bytes>

Torch-free parsing of the header is deliberate (relays never import torch).
"""
from __future__ import annotations

import hashlib
import json
import math
from typing import Iterable

import torch

SCHEMA = "indexer_bundle_v1"
FACTOR_NAMES = ("index_q_down", "index_q_up", "index_k_down", "index_k_up")
# Reserved Expert-Version-Log key namespace for bundles: layer indices at or
# above this base are bundle channels, never experts (``moe1000000.expert0``
# parses under the existing wire-key rule and rides replication untouched).
BUNDLE_LAYER_BASE = 1_000_000
INDEXER_CHANNEL = "msa_indexer"
INDEXER_CHANNEL_ORDINAL = 0


class IndexerBundleError(ValueError):
    pass


def bundle_layer_index(ordinal: int = INDEXER_CHANNEL_ORDINAL) -> int:
    return BUNDLE_LAYER_BASE + int(ordinal)


def is_bundle_layer_index(layer_index: int) -> bool:
    return int(layer_index) >= BUNDLE_LAYER_BASE


def indexer_layers(model: torch.nn.Module) -> list[tuple[str, torch.nn.Module]]:
    """(module prefix, module) for every layer carrying the four factors."""
    out = []
    for prefix, module in model.named_modules():
        if all(hasattr(module, f) for f in FACTOR_NAMES) and hasattr(
            module, "install_indexer_factors"
        ):
            out.append((prefix, module))
    return out


def _entries(model: torch.nn.Module, *, shadow: bool) -> list[tuple[str, torch.Tensor]]:
    items: list[tuple[str, torch.Tensor]] = []
    for prefix, module in indexer_layers(model):
        factors = module.export_indexer_factors(shadow=shadow)
        for name in FACTOR_NAMES:
            key = f"{prefix}.{name}.weight" if prefix else f"{name}.weight"
            items.append((key, factors[name]))
    return items


def pack_bundle(
    model: torch.nn.Module, *, step: int, term: int, shadow: bool = True
) -> bytes:
    """Serialize the model's indexer factors (shadow = the trained params,
    which is what a leader publishes) into one bundle payload."""
    items = _entries(model, shadow=shadow)
    if not items:
        raise IndexerBundleError("model carries no indexer factors")
    dtype = items[0][1].dtype
    chunks: list[bytes] = []
    entries = []
    for name, tensor in items:
        if tensor.dtype != dtype:
            raise IndexerBundleError(f"mixed indexer dtypes: {name} is {tensor.dtype}, bundle {dtype}")
        raw = tensor.detach().contiguous().cpu().view(torch.uint8).numpy().tobytes() if tensor.dtype == torch.bfloat16 else tensor.detach().contiguous().cpu().numpy().tobytes()
        chunks.append(raw)
        entries.append([name, list(tensor.shape), int(tensor.numel())])
    body = b"".join(chunks)
    header = {
        "schema": SCHEMA,
        "dtype": str(dtype),
        "step": int(step),
        "term": int(term),
        "entries": entries,
        "checksum": hashlib.blake2b(body, digest_size=16).hexdigest(),
    }
    return json.dumps(header, separators=(",", ":")).encode("utf-8") + b"\n" + body


def parse_header(payload: bytes) -> tuple[dict, int]:
    """Torch-free header parse: (header, body offset)."""
    nl = payload.find(b"\n")
    if nl < 0:
        raise IndexerBundleError("bundle has no header line")
    try:
        header = json.loads(payload[:nl].decode("utf-8"))
    except Exception as exc:  # noqa: BLE001
        raise IndexerBundleError(f"bundle header unparseable: {exc}") from exc
    if not isinstance(header, dict):
        raise IndexerBundleError('bundle header must be an object')
    if header.get("schema") != SCHEMA:
        raise IndexerBundleError(f"bundle schema {header.get('schema')!r} != {SCHEMA}")
    return header, nl + 1


_DTYPES = {
    "torch.bfloat16": (torch.bfloat16, 2),
    "torch.float16": (torch.float16, 2),
    "torch.float32": (torch.float32, 4),
}


def unpack_bundle(payload: bytes) -> tuple[dict, dict[str, torch.Tensor]]:
    header, off = parse_header(payload)
    for key in ("term", "step"):
        value = header.get(key)
        if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value <= 0xFFFFFFFF:
            raise IndexerBundleError(f"invalid bundle {key}: {value!r}")
    body = payload[off:]
    if hashlib.blake2b(body, digest_size=16).hexdigest() != header.get("checksum"):
        raise IndexerBundleError("bundle checksum mismatch")
    if header.get("dtype") not in _DTYPES:
        raise IndexerBundleError(f"unsupported bundle dtype {header.get('dtype')!r}")
    dtype, itemsize = _DTYPES[header["dtype"]]
    tensors: dict[str, torch.Tensor] = {}
    pos = 0
    entries = header.get('entries')
    if not isinstance(entries, list) or not entries:
        raise IndexerBundleError('bundle entries must be a nonempty list')
    for entry in entries:
        if not isinstance(entry, list) or len(entry) != 3:
            raise IndexerBundleError('malformed bundle entry')
        name, shape, numel = entry
        if (not isinstance(name, str) or not name or not isinstance(shape, list)
                or any(isinstance(s, bool) or not isinstance(s, int) or s <= 0 for s in shape)
                or isinstance(numel, bool) or not isinstance(numel, int) or numel <= 0
                or math.prod(shape) != numel):
            raise IndexerBundleError('invalid bundle entry geometry')
        if name in tensors:
            raise IndexerBundleError(f"duplicate bundle entry {name}")
        nbytes = int(numel) * itemsize
        raw = body[pos:pos + nbytes]
        if len(raw) != nbytes:
            raise IndexerBundleError(f"bundle truncated at {name}")
        pos += nbytes
        buf = torch.frombuffer(bytearray(raw), dtype=torch.uint8)
        tensors[name] = buf.view(dtype).reshape([int(s) for s in shape]).clone()
    if pos != len(body):
        raise IndexerBundleError("bundle has trailing bytes")
    return header, tensors


@torch.no_grad()
def install_bundle(
    model: torch.nn.Module, payload: bytes, *, reset_shadow: bool,
    minimum_version: tuple[int, int] | None = None,
) -> dict:
    """Install a bundle into every indexer layer's ACTIVE factors (and, when
    ``reset_shadow``, into the trained params too -- followers do this so a
    failover leader carries at most one window of private drift). Atomic
    per model: shapes and names are verified for ALL layers before any copy.
    Returns the header."""
    header, tensors = unpack_bundle(payload)
    plan = []
    for prefix, module in indexer_layers(model):
        factors = {}
        for name in FACTOR_NAMES:
            key = f"{prefix}.{name}.weight" if prefix else f"{name}.weight"
            if key not in tensors:
                raise IndexerBundleError(f"bundle lacks {key}")
            want = getattr(module, name).weight.shape
            if tuple(tensors[key].shape) != tuple(want):
                raise IndexerBundleError(f"{key}: bundle shape {tuple(tensors[key].shape)} != model {tuple(want)}")
            factors[name] = tensors[key]
        plan.append((module, factors))
    expected = {f"{p}.{name}.weight" if p else f"{name}.weight"
                for p, _ in indexer_layers(model) for name in FACTOR_NAMES}
    extra = set(tensors) - expected
    if extra:
        raise IndexerBundleError(f"bundle carries unknown entries {sorted(extra)}")
    for module, factors in plan:
        # A checkpoint's identity belongs to its old relay incarnation. The
        # trainer supplies the last successfully installed identity in THIS
        # lane session; standalone callers retain the strict buffer fence.
        previous = minimum_version if minimum_version is not None else (
            int(module._indexer_active_term), int(module._indexer_active_step))
        if (header['term'], header['step']) < previous:
            raise IndexerBundleError('ACTIVE bundle version regressed')
        for name, value in factors.items():
            if not torch.isfinite(value.to(dtype=getattr(module, name).weight.dtype)).all():
                raise IndexerBundleError(f"nonfinite bundle factor {name}")
    for module, factors in plan:
        module.install_indexer_factors(factors, reset_shadow=reset_shadow)
        module._indexer_active_valid.fill_(True)
        module._indexer_active_term.fill_(int(header["term"]))
        module._indexer_active_step.fill_(int(header["step"]))
    return header


@torch.no_grad()
def reset_shadow_from_active(model: torch.nn.Module, optimizer=None) -> None:
    """Re-anchor follower shadows on every local rank at the safe point.

    Optimizer steps are outside the micro-batch CUDA graph. Removing only these
    parameters' state lets AdamW (including quantized backends) initialize valid
    zero history; zeroing arbitrary quantized state bytes is not equivalent.
    """
    optimizers = optimizer if isinstance(optimizer, (tuple, list)) else (optimizer,)
    for _, module in indexer_layers(model):
        for name in FACTOR_NAMES:
            parameter = getattr(module, name).weight
            parameter.copy_(getattr(module, f"{name}_active"))
            for opt in optimizers:
                state = getattr(opt, "state", None)
                if state is not None:
                    state.pop(parameter, None)
