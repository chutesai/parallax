"""Lossless bidirectional checkpoint interchange between Spark (CUDA/PyTorch) and Mac (MLX).

Translates every training state object without pickle, float re-quantization, or
silent approximation:
  - Dense trunk FP32 master parameters (explicitly aliasing shared expert names)
  - Routed-expert LoRA adapters (up_A, up_B, dn_A, dn_B <-> a_up, b_up, a_dn, b_dn)
  - Packed 2-bit ternary expert banks and FP32 scales (Spark main-ternary2 / int8 <-> MLX pack2 uint32)
  - Quantile router beta vectors (Spark layers.{i}.router.qb_beta <-> MLX router/{i})
  - Trunk optimizer state (HybridMuonAdamW int8/fp32 momentum + block scales + AdamW m/v/step)
  - Adapter optimizer state (EX-18 per-expert AdamW m/v/step)
  - Step/token counters, shape config, authority/context, and SR run seed

No MLX import occurs when running Spark-only paths, and no CUDA probe occurs on CPU/Mac.
"""
from __future__ import annotations

from copy import deepcopy
import hashlib
import math
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np

from mesh.participant.backends.mlx_native import frozen
from mesh.participant.backends.mlx_native.checkpoint import CHUNK_ELEMENTS, Record
from mesh.runtime.fleet_formats import tensors as F
from mesh.wire import ids

INTERCHANGE_FORMAT = 'mesh-cross-backend-ckpt-v1'
CHUNK_BYTES = 4 << 20  # 4 MiB content-addressed chunk bound

_ADAPTER_MLX_TO_SPARK = {
    'up_A': 'a_up',
    'up_B': 'b_up',
    'dn_A': 'a_dn',
    'dn_B': 'b_dn',
}
_ADAPTER_SPARK_TO_MLX = {v: k for k, v in _ADAPTER_MLX_TO_SPARK.items()}


# ---------------------------------------------------------------------------
# Parameter Name & 2-Bit Ternary Codecs (bit-exact bijections)
# ---------------------------------------------------------------------------

def mlx_to_spark_name(name: str) -> str:
    """Map canonical MLX parameter name to Spark MeshModel / Fine3Model name."""
    return frozen.source_name(name)


def spark_to_mlx_name(name: str) -> str:
    """Map Spark MeshModel / Fine3Model parameter name to canonical MLX name."""
    if '.shared_experts.0.up_proj.' in name:
        return name.replace('.shared_experts.0.up_proj.', '.shared_up.')
    if '.shared_experts.0.down_proj.' in name:
        return name.replace('.shared_experts.0.down_proj.', '.shared_down.')
    return name


def moe_layer_positions(pattern: str) -> tuple[int, ...]:
    """Return sorted model layer indices whose pattern character is 'E'."""
    return tuple(i for i, ch in enumerate(pattern) if ch == 'E')


def int8_to_mlx_words(codes_i8: np.ndarray) -> np.ndarray:
    """Pack logical int8 {-1, 0, +1} [..., K] (K % 16 == 0) into MLX uint32 [..., K//16]."""
    arr = np.ascontiguousarray(codes_i8, dtype=np.int8)
    F.require(arr.ndim >= 2 and arr.shape[-1] % 16 == 0, 'MLX pack2 requires K divisible by 16')
    F.require(bool(np.all((arr >= -1) & (arr <= 1))), 'non-ternary code outside {-1, 0, +1}')
    codes = (arr.astype(np.int16) + 1).astype(np.uint32)
    codes = codes.reshape(*arr.shape[:-1], arr.shape[-1] // 16, 16)
    shifts = (2 * np.arange(16, dtype=np.uint32))
    return np.bitwise_or.reduce(codes << shifts, axis=-1).astype(np.uint32, copy=False)


def mlx_words_to_int8(words_u32: np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
    """Unpack MLX uint32 [..., K//16] words into logical int8 {-1, 0, +1} of exact ``shape``."""
    words = np.ascontiguousarray(words_u32, dtype=np.uint32)
    F.require(len(shape) >= 2 and shape[-1] % 16 == 0, 'MLX unpack2 requires K divisible by 16')
    F.require(words.shape == (*shape[:-1], shape[-1] // 16), 'MLX packed word shape mismatch')
    shifts = (2 * np.arange(16, dtype=np.uint32))
    raw = ((words[..., None] >> shifts) & np.uint32(3)).astype(np.int8)
    F.require(bool(np.all(raw <= 2)), 'invalid MLX 2-bit ternary code (3)')
    return (raw - np.int8(1)).reshape(shape)


def int8_to_spark_ternary2(codes_i8: np.ndarray) -> np.ndarray:
    """Pack logical int8 {-1, 0, +1} into Spark flat uint8 main-ternary2 (0->0, +1->1, -1->2)."""
    flat = np.ascontiguousarray(codes_i8, dtype=np.int8).reshape(-1)
    F.require(bool(np.all((flat >= -1) & (flat <= 1))), 'non-ternary code outside {-1, 0, +1}')
    n = flat.size
    if n == 0:
        return np.empty((0,), dtype=np.uint8)
    pad = (-n) % 4
    if pad:
        flat = np.pad(flat, (0, pad), constant_values=0)
    vals = flat.reshape(-1, 4)
    c = np.where(vals > 0, 1, np.where(vals < 0, 2, 0)).astype(np.uint8)
    return (c[:, 0] | (c[:, 1] << 2) | (c[:, 2] << 4) | (c[:, 3] << 6)).astype(np.uint8, copy=False)


def spark_ternary2_to_int8(packed_u8: np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
    """Unpack Spark flat uint8 main-ternary2 (0->0, 1->+1, 2->-1) into int8 ``shape``."""
    numel = math.prod(shape)
    packed = np.ascontiguousarray(packed_u8, dtype=np.uint8).reshape(-1)
    F.require(packed.size * 4 >= numel, 'Spark main-ternary2 payload too small for target shape')
    if numel == 0:
        return np.empty(shape, dtype=np.int8)
    n_bytes = (numel + 3) // 4
    b = packed[:n_bytes]
    c = np.stack([(b >> (2 * k)) & np.uint8(3) for k in range(4)], axis=-1).reshape(-1)[:numel]
    F.require(bool(np.all(c <= 2)), 'invalid Spark main-ternary2 code (3)')
    out = np.where(c == 1, 1, np.where(c == 2, -1, 0)).astype(np.int8)
    return out.reshape(shape)


# ---------------------------------------------------------------------------
# Content-addressed Tensor Chunk I/O (pickle-free, IEEE-754 exact)
# ---------------------------------------------------------------------------

def _np_dtype_name(arr: np.ndarray) -> str:
    name = str(arr.dtype)
    if name in F.ITEMSIZE:
        return name
    if arr.dtype == np.uint32:
        return 'uint32'
    raise ValueError(f'unsupported interchange dtype: {arr.dtype}')


def _write_chunked_bytes(directory: Path, dtype: str, shape: tuple[int, ...], raw_bytes: bytes) -> dict:
    """Write ``raw_bytes`` as <= 4 MiB content-addressed TensorBytes chunks."""
    wire_dtype = 'int32' if dtype == 'uint32' else dtype
    itemsize = F.ITEMSIZE[wire_dtype]
    numel = math.prod(shape)
    F.require(len(raw_bytes) == numel * itemsize, f'tensor byte length mismatch for {dtype}{shape}')
    per_chunk = max(1, CHUNK_BYTES // itemsize)
    chunks = []
    for start in range(0, numel, per_chunk):
        end = min(numel, start + per_chunk)
        part_bytes = raw_bytes[start * itemsize : end * itemsize]
        tb = F.TensorBytes(wire_dtype, (end - start,), part_bytes)
        encoded = F.pack(tb)
        digest = hashlib.sha256(encoded).hexdigest()
        path = directory / digest
        if not path.exists():
            path.write_bytes(encoded)
        chunks.append(digest)
    return {'dtype': dtype, 'shape': tuple(int(s) for s in shape), 'chunks': tuple(chunks)}


def _read_chunked_bytes(directory: Path, desc: Mapping[str, Any]) -> tuple[str, tuple[int, ...], bytes]:
    dtype = str(desc['dtype'])
    wire_dtype = 'int32' if dtype == 'uint32' else dtype
    shape = tuple(int(s) for s in desc['shape'])
    itemsize = F.ITEMSIZE[wire_dtype]
    expected_bytes = math.prod(shape) * itemsize
    parts = []
    received = 0
    for digest in desc['chunks']:
        F.require(type(digest) is str and len(digest) == 64, 'invalid chunk digest')
        raw = (directory / digest).read_bytes()
        F.require(hashlib.sha256(raw).hexdigest() == digest, 'interchange chunk digest mismatch')
        tb = F.unpack(raw)
        F.require(type(tb) is F.TensorBytes and tb.dtype == wire_dtype and len(tb.shape) == 1,
                  'interchange chunk layout mismatch')
        parts.append(tb.data)
        received += len(tb.data)
    F.require(received == expected_bytes, 'interchange tensor byte length mismatch')
    return dtype, shape, b''.join(parts)


def _tensor_to_raw_le(tensor) -> tuple[str, tuple[int, ...], bytes]:
    """Extract (dtype_name, shape, little-endian raw bytes) from torch.Tensor or np.ndarray."""
    if isinstance(tensor, np.ndarray):
        arr = np.ascontiguousarray(tensor)
        if arr.dtype.byteorder == '>':
            arr = arr.astype(arr.dtype.newbyteorder('<'))
        return _np_dtype_name(arr), tuple(int(s) for s in arr.shape), arr.tobytes()
    import torch
    F.require(isinstance(tensor, torch.Tensor), f'expected tensor or ndarray, got {type(tensor).__name__}')
    t = tensor.detach().cpu().contiguous()
    dtype = str(t.dtype).removeprefix('torch.')
    shape = tuple(int(s) for s in t.shape)
    if t.numel() == 0:
        return dtype, shape, b''
    raw = t.reshape(-1).view(torch.uint8).numpy().tobytes()
    return dtype, shape, raw


def _raw_le_to_torch(dtype: str, shape: tuple[int, ...], raw: bytes, *, device='cpu'):
    import torch
    tdtype = getattr(torch, dtype)
    if not raw:
        return torch.empty(shape, dtype=tdtype, device=device)
    out = torch.frombuffer(bytearray(raw), dtype=tdtype).reshape(shape).clone()
    return out.to(device=device)


def _raw_le_to_numpy(dtype: str, shape: tuple[int, ...], raw: bytes) -> np.ndarray:
    F.require(dtype != 'bfloat16', 'bfloat16 requires raw bytes or torch/mlx view, not numpy')
    np_dt = np.dtype('<' + np.dtype(dtype).char) if np.dtype(dtype).itemsize > 1 else np.dtype(dtype)
    return np.frombuffer(raw, dtype=np_dt).reshape(shape).copy()


def _mlx_array_to_raw_le(arr) -> tuple[str, tuple[int, ...], bytes]:
    import mlx.core as mx
    types = (
        ('float32', mx.float32), ('float16', mx.float16), ('bfloat16', mx.bfloat16),
        ('int8', mx.int8), ('int16', mx.int16), ('int32', mx.int32), ('int64', mx.int64),
        ('uint8', mx.uint8), ('uint32', mx.uint32), ('bool', mx.bool_),
    )
    dtype = next(name for name, dt in types if arr.dtype == dt)
    shape = tuple(int(s) for s in arr.shape)
    raw_u8 = mx.contiguous(arr).reshape(-1).view(mx.uint8)
    mx.eval(raw_u8)
    return dtype, shape, np.asarray(raw_u8).tobytes()


def _raw_le_to_mlx(dtype: str, shape: tuple[int, ...], raw: bytes):
    import mlx.core as mx
    if dtype == 'uint32':
        raw_arr = mx.array(np.frombuffer(raw, dtype=np.uint8).copy())
        return raw_arr.view(mx.uint32).reshape(shape)
    dt = getattr(mx, 'bool_' if dtype == 'bool' else dtype)
    raw_arr = mx.array(np.frombuffer(raw, dtype=np.uint8).copy())
    return raw_arr.view(dt).reshape(shape)


# ---------------------------------------------------------------------------
# Portable Bundle Representation
# ---------------------------------------------------------------------------

def _write_portable_manifest(directory: Path, payload: dict) -> bytes:
    encoded = F.pack(payload)
    (directory / 'interchange_manifest.cbor').write_bytes(encoded)
    return encoded


def read_portable_manifest(directory: str | Path) -> dict:
    directory = Path(directory)
    raw = (directory / 'interchange_manifest.cbor').read_bytes()
    manifest = F.unpack(raw)
    F.require(type(manifest) is dict and manifest.get('format') == INTERCHANGE_FORMAT,
              'unsupported or corrupt cross-backend checkpoint manifest')
    return manifest


def portable_digest(directory: str | Path) -> bytes:
    return ids.sha256((Path(directory) / 'interchange_manifest.cbor').read_bytes())


# ---------------------------------------------------------------------------
# Live Spark <-> Portable Bundle
# ---------------------------------------------------------------------------

def _extract_spark_optimizer_state(
    model,
    *,
    trunk_optimizer=None,
    adapter_optimizer=None,
    coordinator=None,
    pattern: str,
) -> dict[str, dict[str, Any]]:
    """Extract canonical name-keyed optimizer states from Spark HybridMuonAdamW + adapter AdamW."""
    import torch
    out: dict[str, dict[str, Any]] = {}
    if trunk_optimizer is not None:
        param_to_name = {id(p): spark_to_mlx_name(n) for n, p in model.named_parameters()}
        # HybridMuonAdamW exposes .muon and .adamw
        if hasattr(trunk_optimizer, 'muon') and hasattr(trunk_optimizer, 'adamw'):
            muon_sd = trunk_optimizer.muon.state_dict()
            for spark_name, st in muon_sd.get('states', {}).items():
                mlx_name = spark_to_mlx_name(spark_name)
                row: dict[str, Any] = {
                    'family': 'normuon' if muon_sd.get('variant') == 'normuon' else 'scaled_muon',
                    'moment_dtype': muon_sd.get('momentum_dtype', 'int8'),
                    'block_size': int(muon_sd.get('state_block_size', 2048)),
                    'step': st['step'],
                }
                if 'muon_momentum_q' in st:
                    row['m'] = st['muon_momentum_q']
                    row['scales'] = st['muon_momentum_scales']
                elif 'muon_momentum' in st:
                    row['m'] = st['muon_momentum']
                if 'normuon_second_moment' in st:
                    row['v'] = st['normuon_second_moment']
                out[mlx_name] = row
            adamw = trunk_optimizer.adamw
            if adamw is not None:
                for group in adamw.param_groups:
                    for p in group['params']:
                        mlx_name = param_to_name.get(id(p))
                        if mlx_name is None:
                            continue
                        st = adamw.state.get(p)
                        if not st:
                            continue
                        step_val = st.get('step', torch.zeros((), dtype=torch.int64))
                        if not isinstance(step_val, torch.Tensor):
                            step_val = torch.tensor(int(step_val), dtype=torch.int64)
                        out[mlx_name] = {
                            'family': 'adamw',
                            'moment_dtype': 'fp32',
                            'step': step_val.to(torch.int64),
                            'm': st['exp_avg'].to(torch.float32),
                            'v': st['exp_avg_sq'].to(torch.float32),
                        }
        else:
            # Plain torch.optim.AdamW
            for group in trunk_optimizer.param_groups:
                for p in group['params']:
                    mlx_name = param_to_name.get(id(p))
                    if mlx_name is None:
                        continue
                    st = trunk_optimizer.state.get(p)
                    if not st:
                        continue
                    step_val = st.get('step', torch.zeros((), dtype=torch.int64))
                    if not isinstance(step_val, torch.Tensor):
                        step_val = torch.tensor(int(step_val), dtype=torch.int64)
                    out[mlx_name] = {
                        'family': 'adamw',
                        'moment_dtype': 'fp32',
                        'step': step_val.to(torch.int64),
                        'm': st['exp_avg'].to(torch.float32),
                        'v': st['exp_avg_sq'].to(torch.float32),
                    }

    if adapter_optimizer is not None and coordinator is not None:
        positions = moe_layer_positions(pattern)
        for moe_idx, runtime in enumerate(coordinator.runtimes):
            pos = positions[moe_idx]
            for spark_factor, p in zip(runtime.factor_names, runtime.parameters, strict=True):
                mlx_factor = _ADAPTER_SPARK_TO_MLX[spark_factor]
                mlx_name = f'layers.{pos}.experts.{mlx_factor}'
                st = adapter_optimizer.state.get(p)
                if not st:
                    continue
                step_t = st.get('step')
                if step_t is None:
                    step_t = torch.zeros((p.shape[0],), dtype=torch.int32)
                elif not isinstance(step_t, torch.Tensor):
                    step_t = torch.full((p.shape[0],), int(step_t), dtype=torch.int32)
                elif step_t.ndim == 0:
                    step_t = step_t.expand(p.shape[0]).clone()
                out[mlx_name] = {
                    'family': 'adapter_adamw',
                    'moment_dtype': 'fp32',
                    'step': step_t.to(torch.int32),
                    'm': st['exp_avg'].to(torch.float32),
                    'v': st['exp_avg_sq'].to(torch.float32),
                }
    return out


def export_spark_state_to_portable(
    model,
    *,
    shape_id: str,
    config: Mapping[str, Any],
    out_dir: str | Path,
    banks: Mapping[int, Mapping[str, Any]] | None = None,
    coordinator=None,
    trunk_optimizer=None,
    adapter_optimizer=None,
    steps: int = 0,
    productive_tokens: int = 0,
    input_tokens: int = 0,
    sr_run_seed: int | None = None,
    authority: bytes = b'portable-v1',
) -> Path:
    """Export a Spark PyTorch model + ternary banks + optimizers into a portable bundle."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = dict(config)
    pattern = str(cfg['hybrid_override_pattern'])
    positions = moe_layer_positions(pattern)
    n_experts = int(cfg['n_routed_experts'])
    z = int(cfg['moe_latent_dim'])
    f_dim = int(cfg['moe_intermediate_size'])

    # 1. Model dense trunk params & router betas
    import torch
    params_meta: dict[str, dict] = {}
    router_meta: dict[int, dict] = {}
    adapter_meta: dict[str, dict] = {}

    for spark_name, param in sorted(model.named_parameters()):
        if ('.packed.' in spark_name
                or '.experts.' in spark_name
                or spark_name.endswith('.router.expert_bias')):
            continue
        mlx_name = spark_to_mlx_name(spark_name)
        dt, sh, raw = _tensor_to_raw_le(param.detach().to(dtype=torch.float32))
        params_meta[mlx_name] = _write_chunked_bytes(out_dir, dt, sh, raw)

    for spark_name, buf in sorted(model.named_buffers()):
        if spark_name.endswith('.router.qb_beta'):
            layer_idx = int(spark_name.split('.')[1])
            dt, sh, raw = _tensor_to_raw_le(buf.detach().to(dtype=torch.float32))
            router_meta[layer_idx] = _write_chunked_bytes(out_dir, dt, sh, raw)

    # 2. Adapter factors + ternary expert banks
    banks_meta: dict[int, dict] = {}
    if coordinator is not None:
        from mesh.participant.backends.spark_native.checkpoint import LogicalBankCheckpoint
        for moe_idx, runtime in enumerate(coordinator.runtimes):
            pos = positions[moe_idx]
            for spark_factor, p in zip(runtime.factor_names, runtime.parameters, strict=True):
                mlx_factor = _ADAPTER_SPARK_TO_MLX[spark_factor]
                mlx_name = f'layers.{pos}.experts.{mlx_factor}'
                dt, sh, raw = _tensor_to_raw_le(p.to(dtype=__import__('torch').float32))
                adapter_meta[mlx_name] = _write_chunked_bytes(out_dir, dt, sh, raw)
            bank_sd = LogicalBankCheckpoint(runtime.state).state_dict()
            up_i8 = (
                spark_ternary2_to_int8(bank_sd['up'].detach().cpu().numpy(), (n_experts, f_dim, z))
                if bank_sd['encoding'] == 'main-ternary2'
                else bank_sd['up'].detach().cpu().numpy().astype(np.int8, copy=False)
            )
            dn_i8 = (
                spark_ternary2_to_int8(bank_sd['down'].detach().cpu().numpy(), (n_experts, z, f_dim))
                if bank_sd['encoding'] == 'main-ternary2'
                else bank_sd['down'].detach().cpu().numpy().astype(np.int8, copy=False)
            )
            up_scales = bank_sd['up_scales'].detach().cpu().to(dtype=__import__('torch').float32).numpy()
            dn_scales = bank_sd['down_scales'].detach().cpu().to(dtype=__import__('torch').float32).numpy()
            banks_meta[pos] = {
                'up_codes': _write_chunked_bytes(out_dir, 'int8', up_i8.shape, up_i8.tobytes()),
                'dn_codes': _write_chunked_bytes(out_dir, 'int8', dn_i8.shape, dn_i8.tobytes()),
                'up_scales': _write_chunked_bytes(out_dir, 'float32', up_scales.shape, up_scales.astype('<f4').tobytes()),
                'dn_scales': _write_chunked_bytes(out_dir, 'float32', dn_scales.shape, dn_scales.astype('<f4').tobytes()),
            }
    elif banks is not None:
        for pos, b in sorted(banks.items()):
            for mlx_factor in frozen.FACTORS:
                if mlx_factor in b:
                    mlx_name = f'layers.{pos}.experts.{mlx_factor}'
                    dt, sh, raw = _tensor_to_raw_le(b[mlx_factor])
                    adapter_meta[mlx_name] = _write_chunked_bytes(out_dir, dt, sh, raw)
            if b.get('encoding') == 'main-ternary2':
                up_i8 = spark_ternary2_to_int8(np.asarray(b['up']), (n_experts, f_dim, z))
                dn_i8 = spark_ternary2_to_int8(np.asarray(b['down']), (n_experts, z, f_dim))
            else:
                up_i8 = np.ascontiguousarray(np.asarray(b['up']), dtype=np.int8)
                dn_i8 = np.ascontiguousarray(np.asarray(b['down']), dtype=np.int8)
            up_scales = np.ascontiguousarray(np.asarray(b['up_scales']), dtype='<f4')
            dn_scales = np.ascontiguousarray(np.asarray(b['dn_scales']), dtype='<f4')
            banks_meta[pos] = {
                'up_codes': _write_chunked_bytes(out_dir, 'int8', up_i8.shape, up_i8.tobytes()),
                'dn_codes': _write_chunked_bytes(out_dir, 'int8', dn_i8.shape, dn_i8.tobytes()),
                'up_scales': _write_chunked_bytes(out_dir, 'float32', up_scales.shape, up_scales.tobytes()),
                'dn_scales': _write_chunked_bytes(out_dir, 'float32', dn_scales.shape, dn_scales.tobytes()),
            }

    params_meta.update(adapter_meta)

    # 3. Optimizer states
    opt_raw = _extract_spark_optimizer_state(
        model,
        trunk_optimizer=trunk_optimizer,
        adapter_optimizer=adapter_optimizer,
        coordinator=coordinator,
        pattern=pattern,
    )
    opt_meta: dict[str, dict] = {}
    for name, st in sorted(opt_raw.items()):
        entry: dict[str, Any] = {'family': st['family'], 'moment_dtype': st['moment_dtype']}
        if 'block_size' in st:
            entry['block_size'] = int(st['block_size'])
        for field in ('step', 'm', 'v', 'scales'):
            if field in st and st[field] is not None:
                dt, sh, raw = _tensor_to_raw_le(st[field])
                entry[field] = _write_chunked_bytes(out_dir, dt, sh, raw)
        opt_meta[name] = entry

    manifest = {
        'format': INTERCHANGE_FORMAT,
        'source_backend': 'spark',
        'shape_id': shape_id,
        'config': cfg,
        'authority': authority,
        'counters': {
            'steps': int(steps),
            'productive_tokens': int(productive_tokens),
            'input_tokens': int(input_tokens),
        },
        'sr_run_seed': sr_run_seed,
        'params': params_meta,
        'routers': router_meta,
        'banks': banks_meta,
        'optimizer': opt_meta,
    }
    _write_portable_manifest(out_dir, manifest)
    return out_dir


def load_portable_into_spark(
    portable_dir: str | Path,
    model,
    *,
    coordinator=None,
    trunk_optimizer=None,
    adapter_optimizer=None,
    banks_out: dict[int, dict] | None = None,
) -> dict[str, Any]:
    """Load a portable bundle (written on Mac or Spark) into a live Spark PyTorch model."""
    import torch
    portable_dir = Path(portable_dir)
    manifest = read_portable_manifest(portable_dir)
    cfg = manifest['config']
    pattern = str(cfg['hybrid_override_pattern'])
    positions = moe_layer_positions(pattern)

    # 1. Model dense trunk params & router betas
    model_sd = dict(model.named_parameters())
    model_bufs = dict(model.named_buffers())
    with torch.no_grad():
        for mlx_name, desc in manifest['params'].items():
            if '.experts.' in mlx_name:
                continue
            spark_name = mlx_to_spark_name(mlx_name)
            F.require(spark_name in model_sd, f'Spark model missing parameter {spark_name}')
            dt, sh, raw = _read_chunked_bytes(portable_dir, desc)
            target = model_sd[spark_name]
            src = _raw_le_to_torch(dt, sh, raw, device=target.device)
            F.require(tuple(src.shape) == tuple(target.shape), f'shape mismatch on {spark_name}')
            target.copy_(src.to(dtype=target.dtype))
        for pos_key, desc in manifest['routers'].items():
            pos = int(pos_key)
            buf_name = f'layers.{pos}.router.qb_beta'
            if buf_name in model_bufs:
                dt, sh, raw = _read_chunked_bytes(portable_dir, desc)
                target = model_bufs[buf_name]
                src = _raw_le_to_torch(dt, sh, raw, device=target.device)
                target.copy_(src.to(dtype=target.dtype))

    # 2. Adapter factors & ternary banks
    if coordinator is not None:
        with torch.no_grad():
            for moe_idx, runtime in enumerate(coordinator.runtimes):
                pos = positions[moe_idx]
                for spark_factor, p in zip(runtime.factor_names, runtime.parameters, strict=True):
                    mlx_factor = _ADAPTER_SPARK_TO_MLX[spark_factor]
                    mlx_name = f'layers.{pos}.experts.{mlx_factor}'
                    F.require(mlx_name in manifest['params'], f'portable bundle missing adapter {mlx_name}')
                    dt, sh, raw = _read_chunked_bytes(portable_dir, manifest['params'][mlx_name])
                    src = _raw_le_to_torch(dt, sh, raw, device=p.device)
                    F.require(tuple(src.shape) == tuple(p.shape), f'adapter shape mismatch on {mlx_name}')
                    p.copy_(src.to(dtype=p.dtype))
                b_desc = manifest['banks'][pos]
                _, up_sh, up_raw = _read_chunked_bytes(portable_dir, b_desc['up_codes'])
                _, dn_sh, dn_raw = _read_chunked_bytes(portable_dir, b_desc['dn_codes'])
                _, us_sh, us_raw = _read_chunked_bytes(portable_dir, b_desc['up_scales'])
                _, ds_sh, ds_raw = _read_chunked_bytes(portable_dir, b_desc['dn_scales'])
                up_i8 = _raw_le_to_numpy('int8', up_sh, up_raw)
                dn_i8 = _raw_le_to_numpy('int8', dn_sh, dn_raw)
                up_s = _raw_le_to_torch('float32', us_sh, us_raw, device=runtime.state.a_up.device)
                dn_s = _raw_le_to_torch('float32', ds_sh, ds_raw, device=runtime.state.a_dn.device)
                runtime.state.a_up.copy_(up_s)
                runtime.state.a_dn.copy_(dn_s)
                if runtime.state._packed_source_up is not None:
                    p_up = torch.from_numpy(int8_to_spark_ternary2(up_i8)).to(runtime.state._packed_source_up.device)
                    p_dn = torch.from_numpy(int8_to_spark_ternary2(dn_i8)).to(runtime.state._packed_source_dn.device)
                    runtime.state._packed_source_up.copy_(p_up)
                    runtime.state._packed_source_dn.copy_(p_dn)
                else:
                    runtime.state.t_up.copy_(torch.from_numpy(up_i8).to(runtime.state.t_up.device))
                    runtime.state.t_dn.copy_(torch.from_numpy(dn_i8).to(runtime.state.t_dn.device))
    elif banks_out is not None:
        for pos_key, b_desc in manifest['banks'].items():
            pos = int(pos_key)
            _, up_sh, up_raw = _read_chunked_bytes(portable_dir, b_desc['up_codes'])
            _, dn_sh, dn_raw = _read_chunked_bytes(portable_dir, b_desc['dn_codes'])
            _, us_sh, us_raw = _read_chunked_bytes(portable_dir, b_desc['up_scales'])
            _, ds_sh, ds_raw = _read_chunked_bytes(portable_dir, b_desc['dn_scales'])
            entry = {
                'up': _raw_le_to_numpy('int8', up_sh, up_raw),
                'down': _raw_le_to_numpy('int8', dn_sh, dn_raw),
                'up_scales': _raw_le_to_numpy('float32', us_sh, us_raw),
                'dn_scales': _raw_le_to_numpy('float32', ds_sh, ds_raw),
            }
            for mlx_factor in frozen.FACTORS:
                mlx_name = f'layers.{pos}.experts.{mlx_factor}'
                if mlx_name in manifest['params']:
                    dt, sh, raw = _read_chunked_bytes(portable_dir, manifest['params'][mlx_name])
                    entry[mlx_factor] = _raw_le_to_torch(dt, sh, raw)
            banks_out[pos] = entry

    # 3. Optimizer states
    opt_meta = manifest.get('optimizer', {})
    if trunk_optimizer is not None and opt_meta:
        param_to_name = {id(p): spark_to_mlx_name(n) for n, p in model.named_parameters()}
        if hasattr(trunk_optimizer, 'muon') and hasattr(trunk_optimizer, 'adamw'):
            muon = trunk_optimizer.muon
            muon_states = {}
            for spec in muon.plan.specs:
                mlx_name = spark_to_mlx_name(spec.name)
                if mlx_name not in opt_meta:
                    continue
                entry = opt_meta[mlx_name]
                st: dict[str, Any] = {}
                dt, sh, raw = _read_chunked_bytes(portable_dir, entry['step'])
                st['step'] = _raw_le_to_torch(dt, sh, raw, device=spec.parameter.device).to(torch.int64)
                dt_m, sh_m, raw_m = _read_chunked_bytes(portable_dir, entry['m'])
                m_t = _raw_le_to_torch(dt_m, sh_m, raw_m, device=spec.parameter.device)
                if muon.momentum_dtype == 'int8':
                    st['muon_momentum_q'] = m_t.to(torch.int8)
                    dt_s, sh_s, raw_s = _read_chunked_bytes(portable_dir, entry['scales'])
                    st['muon_momentum_scales'] = _raw_le_to_torch(dt_s, sh_s, raw_s, device=spec.parameter.device)
                else:
                    st['muon_momentum'] = m_t.to(torch.float32)
                if 'v' in entry:
                    dt_v, sh_v, raw_v = _read_chunked_bytes(portable_dir, entry['v'])
                    st['normuon_second_moment'] = _raw_le_to_torch(dt_v, sh_v, raw_v, device=spec.parameter.device)
                muon_states[spec.name] = st
            muon.load_state_dict({
                'version': 2,
                'variant': muon.variant,
                'normuon_beta2': muon.normuon_beta2,
                'normuon_eps': muon.normuon_eps,
                'momentum_dtype': muon.momentum_dtype,
                'state_block_size': muon.state_block_size,
                'states': muon_states,
            })
            if trunk_optimizer.adamw is not None:
                for group in trunk_optimizer.adamw.param_groups:
                    for p in group['params']:
                        mlx_name = param_to_name.get(id(p))
                        if mlx_name not in opt_meta:
                            continue
                        entry = opt_meta[mlx_name]
                        dt_s, sh_s, raw_s = _read_chunked_bytes(portable_dir, entry['step'])
                        dt_m, sh_m, raw_m = _read_chunked_bytes(portable_dir, entry['m'])
                        dt_v, sh_v, raw_v = _read_chunked_bytes(portable_dir, entry['v'])
                        trunk_optimizer.adamw.state[p] = {
                            'step': _raw_le_to_torch(dt_s, sh_s, raw_s, device='cpu').to(torch.float32),
                            'exp_avg': _raw_le_to_torch(dt_m, sh_m, raw_m, device=p.device).to(p.dtype),
                            'exp_avg_sq': _raw_le_to_torch(dt_v, sh_v, raw_v, device=p.device).to(p.dtype),
                        }
        else:
            for group in trunk_optimizer.param_groups:
                for p in group['params']:
                    mlx_name = param_to_name.get(id(p))
                    if mlx_name not in opt_meta:
                        continue
                    entry = opt_meta[mlx_name]
                    dt_s, sh_s, raw_s = _read_chunked_bytes(portable_dir, entry['step'])
                    dt_m, sh_m, raw_m = _read_chunked_bytes(portable_dir, entry['m'])
                    dt_v, sh_v, raw_v = _read_chunked_bytes(portable_dir, entry['v'])
                    trunk_optimizer.state[p] = {
                        'step': _raw_le_to_torch(dt_s, sh_s, raw_s, device='cpu').to(torch.float32),
                        'exp_avg': _raw_le_to_torch(dt_m, sh_m, raw_m, device=p.device).to(p.dtype),
                        'exp_avg_sq': _raw_le_to_torch(dt_v, sh_v, raw_v, device=p.device).to(p.dtype),
                    }

    if adapter_optimizer is not None and coordinator is not None and opt_meta:
        for moe_idx, runtime in enumerate(coordinator.runtimes):
            pos = positions[moe_idx]
            for spark_factor, p in zip(runtime.factor_names, runtime.parameters, strict=True):
                mlx_factor = _ADAPTER_SPARK_TO_MLX[spark_factor]
                mlx_name = f'layers.{pos}.experts.{mlx_factor}'
                if mlx_name not in opt_meta:
                    continue
                entry = opt_meta[mlx_name]
                dt_s, sh_s, raw_s = _read_chunked_bytes(portable_dir, entry['step'])
                dt_m, sh_m, raw_m = _read_chunked_bytes(portable_dir, entry['m'])
                dt_v, sh_v, raw_v = _read_chunked_bytes(portable_dir, entry['v'])
                adapter_optimizer.state[p] = {
                    'step': _raw_le_to_torch(dt_s, sh_s, raw_s, device=p.device).to(torch.int32),
                    'exp_avg': _raw_le_to_torch(dt_m, sh_m, raw_m, device=p.device).to(torch.float32),
                    'exp_avg_sq': _raw_le_to_torch(dt_v, sh_v, raw_v, device=p.device).to(torch.float32),
                }

    return manifest


# ---------------------------------------------------------------------------
# Live MLX <-> Portable Bundle (works on both MLX CPU and MLX Metal)
# ---------------------------------------------------------------------------

def _mlx_scales_to_vec(alpha, n_experts: int) -> np.ndarray:
    if isinstance(alpha, (tuple, list)):
        arr = np.asarray(alpha, dtype='<f4')
        F.require(arr.shape == (n_experts,), 'per-expert scale length mismatch')
        return arr
    return np.full((n_experts,), float(alpha), dtype='<f4')


def export_mlx_model_to_portable(
    model,
    *,
    shape_id: str,
    config: Mapping[str, Any],
    out_dir: str | Path,
    optimizer_state: Mapping[str, Mapping[str, Any]] | None = None,
    recipe: Mapping[str, Any] | None = None,
    steps: int = 0,
    productive_tokens: int = 0,
    input_tokens: int = 0,
    sr_run_seed: int | None = None,
    authority: bytes = b'portable-v1',
) -> Path:
    """Export an MLX AppleHybrid model (+ optional MainOptimizer state) to a portable bundle."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = dict(config)
    n_experts = int(cfg['n_routed_experts'])
    z = int(cfg['moe_latent_dim'])
    f_dim = int(cfg['moe_intermediate_size'])

    params_meta: dict[str, dict] = {}
    for name, arr in sorted(model.params.items()):
        dt, sh, raw = _mlx_array_to_raw_le(arr)
        params_meta[name] = _write_chunked_bytes(out_dir, dt, sh, raw)

    router_meta: dict[int, dict] = {}
    for pos, beta in sorted(model.beta.items()):
        dt, sh, raw = _mlx_array_to_raw_le(beta)
        router_meta[int(pos)] = _write_chunked_bytes(out_dir, dt, sh, raw)

    banks_meta: dict[int, dict] = {}
    for pos, layer in sorted(model.experts.items()):
        _, up_w_sh, up_w_raw = _mlx_array_to_raw_le(layer.up.words)
        _, dn_w_sh, dn_w_raw = _mlx_array_to_raw_le(layer.dn.words)
        up_words = np.frombuffer(up_w_raw, dtype='<u4').reshape(up_w_sh)
        dn_words = np.frombuffer(dn_w_raw, dtype='<u4').reshape(dn_w_sh)
        up_i8 = mlx_words_to_int8(up_words, (n_experts, f_dim, z))
        dn_i8 = mlx_words_to_int8(dn_words, (n_experts, z, f_dim))
        up_scales = _mlx_scales_to_vec(layer.up.alpha, n_experts)
        dn_scales = _mlx_scales_to_vec(layer.dn.alpha, n_experts)
        banks_meta[int(pos)] = {
            'up_codes': _write_chunked_bytes(out_dir, 'int8', up_i8.shape, up_i8.tobytes()),
            'dn_codes': _write_chunked_bytes(out_dir, 'int8', dn_i8.shape, dn_i8.tobytes()),
            'up_scales': _write_chunked_bytes(out_dir, 'float32', up_scales.shape, up_scales.tobytes()),
            'dn_scales': _write_chunked_bytes(out_dir, 'float32', dn_scales.shape, dn_scales.tobytes()),
        }

    opt_meta: dict[str, dict] = {}
    if optimizer_state is not None:
        groups = (recipe or {}).get('groups', {})
        for name, st in sorted(optimizer_state.items()):
            g = groups.get(name, {})
            entry: dict[str, Any] = {
                'family': g.get('algorithm', 'adapter_adamw' if '.experts.' in name else 'adamw'),
                'moment_dtype': g.get('moment_dtype', 'fp32'),
            }
            if 'block_size' in g:
                entry['block_size'] = int(g['block_size'])
            for field in ('step', 'm', 'v'):
                if field in st and st[field] is not None:
                    dt, sh, raw = _mlx_array_to_raw_le(st[field])
                    entry[field] = _write_chunked_bytes(out_dir, dt, sh, raw)
            if 'scales' in st and st['scales'] is not None:
                sc = st['scales']
                if isinstance(sc, tuple):
                    # Pack per-unit 1D scale vectors into 2D [num_units, max_blocks] matching Spark BatchedMuon.
                    vecs = [np.frombuffer(_mlx_array_to_raw_le(v)[2], dtype='<f4') for v in sc]
                    max_b = max(v.size for v in vecs)
                    mat = np.zeros((len(vecs), max_b), dtype='<f4')
                    for i, v in enumerate(vecs):
                        mat[i, : v.size] = v
                    entry['scales'] = _write_chunked_bytes(out_dir, 'float32', mat.shape, mat.tobytes())
                else:
                    dt, sh, raw = _mlx_array_to_raw_le(sc)
                    entry['scales'] = _write_chunked_bytes(out_dir, dt, sh, raw)
            opt_meta[name] = entry

    manifest = {
        'format': INTERCHANGE_FORMAT,
        'source_backend': 'mlx',
        'shape_id': shape_id,
        'config': cfg,
        'authority': authority,
        'counters': {
            'steps': int(steps),
            'productive_tokens': int(productive_tokens),
            'input_tokens': int(input_tokens),
        },
        'sr_run_seed': sr_run_seed,
        'params': params_meta,
        'routers': router_meta,
        'banks': banks_meta,
        'optimizer': opt_meta,
    }
    _write_portable_manifest(out_dir, manifest)
    return out_dir


def export_mlx_session_to_portable(session, out_dir: str | Path) -> Path:
    """Export a live ResidentSession into a portable bundle."""
    return export_mlx_model_to_portable(
        session.model,
        shape_id=str(session.config.get('shape_id', frozen.SHAPE)),
        config=session.config,
        out_dir=out_dir,
        optimizer_state=session.optimizer_state,
        recipe=session.recipe,
        steps=session.counters['steps'],
        productive_tokens=session.counters['productive_tokens'],
        input_tokens=session.counters['input_tokens'],
        sr_run_seed=getattr(session, '_sr_run_seed', None),
        authority=session.authority,
    )


def load_portable_into_mlx_model(
    portable_dir: str | Path,
    model,
    *,
    optimizer_state: dict[str, dict[str, Any]] | None = None,
    recipe: Mapping[str, Any] | None = None,
    retain_up_transpose: bool = True,
    use_nax_banks: bool = False,
) -> dict[str, Any]:
    """Load a portable bundle (written on Spark or Mac) into a live MLX AppleHybrid model."""
    import mlx.core as mx
    from mesh.participant.backends.mlx_native.research_loader import load_research

    portable_dir = Path(portable_dir)
    manifest = read_portable_manifest(portable_dir)
    ternary = load_research('ternary')
    packing = load_research('packing')

    for name, desc in manifest['params'].items():
        F.require(name in model.params, f'MLX model missing parameter {name}')
        dt, sh, raw = _read_chunked_bytes(portable_dir, desc)
        arr = _raw_le_to_mlx(dt, sh, raw)
        F.require(tuple(int(s) for s in arr.shape) == tuple(int(s) for s in model.params[name].shape),
                  f'MLX parameter shape mismatch on {name}')
        model.params[name] = arr
    mx.eval(model.params)

    for pos_key, desc in manifest['routers'].items():
        pos = int(pos_key)
        dt, sh, raw = _read_chunked_bytes(portable_dir, desc)
        model.beta[pos] = _raw_le_to_mlx(dt, sh, raw)
    mx.eval(model.beta)

    for pos_key, b_desc in manifest['banks'].items():
        pos = int(pos_key)
        _, up_sh, up_raw = _read_chunked_bytes(portable_dir, b_desc['up_codes'])
        _, dn_sh, dn_raw = _read_chunked_bytes(portable_dir, b_desc['dn_codes'])
        _, us_sh, us_raw = _read_chunked_bytes(portable_dir, b_desc['up_scales'])
        _, ds_sh, ds_raw = _read_chunked_bytes(portable_dir, b_desc['dn_scales'])
        up_words = mx.array(int8_to_mlx_words(_raw_le_to_numpy('int8', up_sh, up_raw)), dtype=mx.uint32)
        dn_words = mx.array(int8_to_mlx_words(_raw_le_to_numpy('int8', dn_sh, dn_raw)), dtype=mx.uint32)
        up_scales = _raw_le_to_numpy('float32', us_sh, us_raw)
        dn_scales = _raw_le_to_numpy('float32', ds_sh, ds_raw)
        uniform_up = bool(np.all(up_scales == up_scales[0]))
        uniform_dn = bool(np.all(dn_scales == dn_scales[0]))

        def _build_proj(words, scales_vec, uniform, retain_t):
            if uniform:
                alpha = float(scales_vec[0])
                p = ternary.TernaryProjection(words, alpha)
                p.words = words
                full = p.scales.shape
                p.scales = mx.broadcast_to(mx.full(full[1:], alpha, mx.bfloat16), full)
                p.biases = mx.broadcast_to(mx.full(full[1:], -alpha, mx.bfloat16), full)
                p.jit_transpose = not retain_t
                if retain_t:
                    tw = packing.transpose2(words)
                    p.transpose_words = tw
                    tshape = (*tw.shape[:-1], tw.shape[-1] // 4)
                    p.transpose_scales = mx.broadcast_to(mx.full(tshape[1:], alpha, mx.bfloat16), tshape)
                    p.transpose_biases = mx.broadcast_to(mx.full(tshape[1:], -alpha, mx.bfloat16), tshape)
                mx.eval(p.arrays())
                return p
            from mesh.participant.backends.mlx_native.projections import FP32ScaleProjection
            return FP32ScaleProjection(words, tuple(float(x) for x in scales_vec), retain_transpose=retain_t)

        up_proj = _build_proj(up_words, up_scales, uniform_up, retain_up_transpose and not use_nax_banks)
        dn_proj = _build_proj(dn_words, dn_scales, uniform_dn, False)
        layer = ternary.AppleExpertLayer(up_proj, dn_proj, {}, metal_routing=True)
        if use_nax_banks:
            from mesh.participant.backends.mlx_native import nax_grouped_experts
            nax_grouped_experts.ensure_nax_banks(layer)
        model.experts[pos] = layer

    opt_meta = manifest.get('optimizer', {})
    if optimizer_state is not None and opt_meta:
        groups = (recipe or {}).get('groups', {})
        for name, entry in opt_meta.items():
            if name not in optimizer_state:
                continue
            target = optimizer_state[name]
            g = groups.get(name, {})
            for field in ('step', 'm', 'v'):
                if field in entry and field in target:
                    dt, sh, raw = _read_chunked_bytes(portable_dir, entry[field])
                    arr = _raw_le_to_mlx(dt, sh, raw)
                    if field == 'step' and arr.dtype != target['step'].dtype:
                        arr = arr.astype(target['step'].dtype)
                    target[field] = arr
            if 'scales' in entry and 'scales' in target:
                dt, sh, raw = _read_chunked_bytes(portable_dir, entry['scales'])
                if isinstance(target['scales'], tuple):
                    mat = _raw_le_to_numpy(dt, sh, raw)
                    units = g.get('units', ())
                    block_size = int(g.get('block_size', entry.get('block_size', 2048)))
                    cols = int(model.params[name].shape[1])
                    restored = []
                    for i, (a, b) in enumerate(units):
                        n_blocks = ((b - a) * cols + block_size - 1) // block_size
                        restored.append(mx.array(mat[i, :n_blocks].copy(), dtype=mx.float32))
                    target['scales'] = tuple(restored)
                else:
                    target['scales'] = _raw_le_to_mlx(dt, sh, raw)
        mx.eval(optimizer_state)

    return manifest


def load_portable_into_mlx_session(portable_dir: str | Path, session) -> dict[str, Any]:
    """Load a portable bundle into a live ResidentSession and update its counters."""
    manifest = load_portable_into_mlx_model(
        portable_dir,
        session.model,
        optimizer_state=session.optimizer_state,
        recipe=session.recipe,
        retain_up_transpose=not getattr(session, 'optimized_recipe', False),
        use_nax_banks=getattr(session, 'optimized_recipe', False),
    )
    session.optimizer.validate_state(session.model.params, session.optimizer_state)
    session.counters = dict(manifest['counters'])
    session._refresh_warm()
    return manifest


# ---------------------------------------------------------------------------
# Offline File-to-File Conversion: Spark spark-local-chunks-v1 <-> MLX Records
# ---------------------------------------------------------------------------

def mlx_records_to_portable(records: Iterable[Record], out_dir: str | Path) -> Path:
    """Convert an MLX Record stream (from ResidentSession.checkpoint_records) to a portable bundle."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    header = None
    chunks: dict[str, list[bytes]] = {}
    for rec in records:
        if rec.name == 'header':
            header = F.unpack(rec.payload)
            continue
        name, _offset = rec.name.rsplit('@', 1)
        tb = F.unpack(rec.payload)
        chunks.setdefault(name, []).append(tb.data)
    F.require(header is not None, 'MLX checkpoint stream missing header')
    cfg = dict(header['config'])
    n_experts = int(cfg['n_routed_experts'])
    z = int(cfg['moe_latent_dim'])
    f_dim = int(cfg['moe_intermediate_size'])
    arrays = header['arrays']
    groups = header['recipe']['groups']

    def _raw_of(arr_name: str) -> tuple[str, tuple[int, ...], bytes]:
        dt, sh = arrays[arr_name]
        return dt, tuple(int(s) for s in sh), b''.join(chunks[arr_name])

    params_meta: dict[str, dict] = {}
    router_meta: dict[int, dict] = {}
    banks_meta: dict[int, dict] = {}
    opt_meta: dict[str, dict] = {}

    for arr_name in sorted(arrays):
        if arr_name.startswith('param/'):
            p_name = arr_name[6:]
            dt, sh, raw = _raw_of(arr_name)
            params_meta[p_name] = _write_chunked_bytes(out_dir, dt, sh, raw)
        elif arr_name.startswith('router/'):
            pos = int(arr_name.split('/', 1)[1])
            dt, sh, raw = _raw_of(arr_name)
            router_meta[pos] = _write_chunked_bytes(out_dir, dt, sh, raw)

    for pos, (a_up, a_dn) in sorted(header['scales'].items()):
        pos_i = int(pos)
        _, up_sh, up_raw = _raw_of(f'bank/{pos_i}/up')
        _, dn_sh, dn_raw = _raw_of(f'bank/{pos_i}/down')
        up_i8 = mlx_words_to_int8(np.frombuffer(up_raw, dtype='<u4').reshape(up_sh), (n_experts, f_dim, z))
        dn_i8 = mlx_words_to_int8(np.frombuffer(dn_raw, dtype='<u4').reshape(dn_sh), (n_experts, z, f_dim))
        up_s = _mlx_scales_to_vec(a_up, n_experts)
        dn_s = _mlx_scales_to_vec(a_dn, n_experts)
        banks_meta[pos_i] = {
            'up_codes': _write_chunked_bytes(out_dir, 'int8', up_i8.shape, up_i8.tobytes()),
            'dn_codes': _write_chunked_bytes(out_dir, 'int8', dn_i8.shape, dn_i8.tobytes()),
            'up_scales': _write_chunked_bytes(out_dir, 'float32', up_s.shape, up_s.tobytes()),
            'dn_scales': _write_chunked_bytes(out_dir, 'float32', dn_s.shape, dn_s.tobytes()),
        }

    for p_name, g in sorted(groups.items()):
        entry: dict[str, Any] = {
            'family': g['algorithm'],
            'moment_dtype': g['moment_dtype'],
            'block_size': int(g['block_size']),
        }
        for field in ('step', 'm', 'v'):
            key = f'optim/{p_name}/{field}'
            if key in arrays:
                dt, sh, raw = _raw_of(key)
                entry[field] = _write_chunked_bytes(out_dir, dt, sh, raw)
        if f'optim/{p_name}/scales' in arrays:
            dt, sh, raw = _raw_of(f'optim/{p_name}/scales')
            entry['scales'] = _write_chunked_bytes(out_dir, dt, sh, raw)
        elif f'optim/{p_name}/scales/0' in arrays:
            vecs = []
            i = 0
            while f'optim/{p_name}/scales/{i}' in arrays:
                _, _, raw = _raw_of(f'optim/{p_name}/scales/{i}')
                vecs.append(np.frombuffer(raw, dtype='<f4'))
                i += 1
            max_b = max(v.size for v in vecs)
            mat = np.zeros((len(vecs), max_b), dtype='<f4')
            for idx, v in enumerate(vecs):
                mat[idx, : v.size] = v
            entry['scales'] = _write_chunked_bytes(out_dir, 'float32', mat.shape, mat.tobytes())
        opt_meta[p_name] = entry

    manifest = {
        'format': INTERCHANGE_FORMAT,
        'source_backend': 'mlx-records',
        'shape_id': str(cfg.get('shape_id', frozen.SHAPE)),
        'config': cfg,
        'authority': header['authority'],
        'counters': dict(header['counters']),
        'sr_run_seed': None,
        'params': params_meta,
        'routers': router_meta,
        'banks': banks_meta,
        'optimizer': opt_meta,
    }
    _write_portable_manifest(out_dir, manifest)
    return out_dir


def spark_bundle_to_portable(
    spark_dir: str | Path,
    out_dir: str | Path,
    *,
    shape_id: str,
    config: Mapping[str, Any],
) -> Path:
    """Convert an offline Spark `spark-local-chunks-v1` checkpoint directory to a portable bundle."""
    from mesh.participant.backends.spark_native.checkpoint import CheckpointBundle, _decode

    bundle = CheckpointBundle.open(spark_dir)
    row = F.unpack(bundle.manifest)
    F.require(row.get('format') == 'spark-local-chunks-v1', 'expected spark-local-chunks-v1 bundle')
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = dict(config)
    pattern = str(cfg['hybrid_override_pattern'])
    positions = moe_layer_positions(pattern)
    n_experts = int(cfg['n_routed_experts'])
    z = int(cfg['moe_latent_dim'])
    f_dim = int(cfg['moe_intermediate_size'])

    state = row['state']
    params_meta: dict[str, dict] = {}
    router_meta: dict[int, dict] = {}
    for spark_name, ref in sorted(state['model'].items()):
        if spark_name.endswith('.router.qb_beta'):
            pos = int(spark_name.split('.')[1])
            t = _decode(ref, bundle)
            dt, sh, raw = _tensor_to_raw_le(t)
            router_meta[pos] = _write_chunked_bytes(out_dir, dt, sh, raw)
            continue
        if ('.rope.' in spark_name
                or '.router.activation_freq_ema' in spark_name
                or '.router.consecutive_underload' in spark_name
                or '.router.expert_gate_mass' in spark_name
                or '.router.expert_load_counts' in spark_name
                or '.router.expert_bias' in spark_name
                or '.packed.' in spark_name
                or '.experts.' in spark_name):
            continue
        mlx_name = spark_to_mlx_name(spark_name)
        t = _decode(ref, bundle)
        dt, sh, raw = _tensor_to_raw_le(t)
        params_meta[mlx_name] = _write_chunked_bytes(out_dir, dt, sh, raw)

    banks_meta: dict[int, dict] = {}
    for moe_idx, pos in enumerate(positions):
        rt_key = f'runtime_{moe_idx}'
        if rt_key in state:
            rt_sd = _decode(state[rt_key], bundle)
            for spark_factor, mlx_factor in _ADAPTER_SPARK_TO_MLX.items():
                if spark_factor in rt_sd:
                    dt, sh, raw = _tensor_to_raw_le(rt_sd[spark_factor])
                    params_meta[f'layers.{pos}.experts.{mlx_factor}'] = _write_chunked_bytes(out_dir, dt, sh, raw)
        bk_key = f'bank_{moe_idx}'
        if bk_key in state:
            bk_sd = _decode(state[bk_key], bundle)
            if bk_sd['encoding'] == 'main-ternary2':
                up_i8 = spark_ternary2_to_int8(bk_sd['up'].numpy(), (n_experts, f_dim, z))
                dn_i8 = spark_ternary2_to_int8(bk_sd['down'].numpy(), (n_experts, z, f_dim))
            else:
                up_i8 = bk_sd['up'].numpy().astype(np.int8, copy=False)
                dn_i8 = bk_sd['down'].numpy().astype(np.int8, copy=False)
            up_s = bk_sd['up_scales'].numpy().astype('<f4', copy=False)
            dn_s = bk_sd['down_scales'].numpy().astype('<f4', copy=False)
            banks_meta[pos] = {
                'up_codes': _write_chunked_bytes(out_dir, 'int8', up_i8.shape, up_i8.tobytes()),
                'dn_codes': _write_chunked_bytes(out_dir, 'int8', dn_i8.shape, dn_i8.tobytes()),
                'up_scales': _write_chunked_bytes(out_dir, 'float32', up_s.shape, up_s.tobytes()),
                'dn_scales': _write_chunked_bytes(out_dir, 'float32', dn_s.shape, dn_s.tobytes()),
            }

    sr_seed = None
    if 'sr_state' in state and isinstance(state['sr_state'], dict):
        sr_seed = state['sr_state'].get('run_seed')

    manifest = {
        'format': INTERCHANGE_FORMAT,
        'source_backend': 'spark-bundle',
        'shape_id': shape_id,
        'config': cfg,
        'authority': bundle.digest,
        'counters': {
            'steps': int(row['steps']),
            'productive_tokens': int(row['tokens']),
            'input_tokens': int(row['tokens']),
        },
        'sr_run_seed': sr_seed,
        'params': params_meta,
        'routers': router_meta,
        'banks': banks_meta,
        'optimizer': {},
    }
    _write_portable_manifest(out_dir, manifest)
    return out_dir
