"""Expert bank state of an MLX learner: the codes live once, packed, in the device bank.

The expert lane's per-layer state (``OffloadedExpertState``) was built on the Mac from a full
int8 copy of every expert's ternary codes on the host: one byte per code beside the device
bank's two bits per code (52.5 GiB beside 13.1 GiB at the launch shape).  On Apple hardware the
device bank is ordinary process memory, so that copy holds nothing the bank does not.

``MLXBankExpertState`` is the same state object with no host bank.  A reader asks for the exact
int8 rows of some experts and gets them unpacked from the device bank at that moment; an install
is kept, packed, in a small overlay until the learner's training thread writes it into the
device bank at the next optimizer boundary (the same boundary at which the previous code copied
the row to the device).  Values are bit for bit those of the int8 bank it replaces: the tests
compare every row both ways.

Reads never run a device operation: they copy bytes out of an already evaluated array through
its buffer, so a coordinator thread may read while the training thread computes.  Only
``flush_row`` touches the device, and only the training thread calls it.
"""
from __future__ import annotations

import threading

import numpy as np
import torch

from mesh.model.moe_offload import OffloadedExpertState, PreparedTernaryRows

# Device bank byte -> its four codes.  The bank's two-bit code is 0 -> 0, 1 -> +1, 3 -> -1
# (2 never occurs and decodes to 0, as in the device kernels' reference unpacker).
_CODE = np.array([0, 1, 0, -1], dtype=np.int8)
_BYTE_TO_CODES = np.stack([_CODE[(np.arange(256) >> s) & 3] for s in (0, 2, 4, 6)], axis=-1).astype(np.int8)
_BYTE_TO_CODES.setflags(write=False)


# The same table read as one little-endian int32 per byte: a single gather writes four codes.
_BYTE_TO_CODES32 = np.ascontiguousarray(_BYTE_TO_CODES).view('<i4').reshape(256)
_BYTE_TO_CODES32.setflags(write=False)


def unpack_bank_rows(packed_u8: np.ndarray) -> np.ndarray:
    """[..., R, C/4] bank bytes -> [..., R, C] int8 codes in {-1, 0, +1}."""
    raw = np.asarray(packed_u8, dtype=np.uint8)
    return _BYTE_TO_CODES32[raw].view(np.int8).reshape(*raw.shape[:-1], raw.shape[-1] * 4)


def _transposed(codes: np.ndarray, block: int = 64) -> np.ndarray:
    """A contiguous transpose of a 2-D code array, copied in row blocks (seven times faster at the
    launch width than a plain strided copy, which misses the cache on every element)."""
    out = np.empty((codes.shape[1], codes.shape[0]), dtype=codes.dtype)
    for start in range(0, codes.shape[0], block):
        out[:, start:start + block] = codes[start:start + block].T
    return out


def pack_bank_rows(codes_i8: np.ndarray) -> np.ndarray:
    """[..., R, C] int8 codes in {-1, 0, +1} -> [..., R, C/4] bank bytes (host only, no device call)."""
    arr = np.ascontiguousarray(codes_i8, dtype=np.int8)
    if arr.shape[-1] % 4:
        raise ValueError(f'bank rows need a width divisible by four, got {arr.shape}')
    if arr.size and (int(arr.min()) < -1 or int(arr.max()) > 1):
        raise ValueError('bank rows hold codes outside {-1, 0, +1}')
    enc = (arr & np.int8(3)).astype(np.uint8)  # -1 -> 3, 0 -> 0, +1 -> 1
    enc = enc.reshape(*arr.shape[:-1], arr.shape[-1] // 4, 4)
    return (enc[..., 0] | (enc[..., 1] << np.uint8(2)) | (enc[..., 2] << np.uint8(4))
            | (enc[..., 3] << np.uint8(6))).astype(np.uint8)


_NUMPY_OF = {torch.float32: np.float32, torch.int8: np.int8, torch.uint8: np.uint8, torch.int64: np.int64,
             torch.int32: np.int32, torch.bfloat16: np.int16, torch.float16: np.int16}


def lazy_zeros(shape, dtype=torch.float32) -> torch.Tensor:
    """A tensor of zeros that takes memory only where it is written.

    ``torch.zeros`` writes its zeros, so a large tensor is resident whether it is ever used or not.
    This one is an anonymous mapping: the operating system supplies each page, zero-filled, when it
    is first written.  It is an ordinary writable CPU tensor that owns its memory; the mapping goes
    when the tensor does.  Small tensors, and dtypes without a host equivalent, are plain zeros."""
    import mmap
    shape = tuple(int(n) for n in shape)
    count = int(np.prod(shape)) if shape else 1
    host_dtype = _NUMPY_OF.get(dtype)
    nbytes = count * (np.dtype(host_dtype).itemsize if host_dtype is not None else 0)
    if host_dtype is None or nbytes < (4 << 20):
        return torch.zeros(shape, dtype=dtype)
    mapping = mmap.mmap(-1, nbytes)
    tensor = torch.from_numpy(np.frombuffer(mapping, dtype=host_dtype, count=count))
    if dtype in (torch.bfloat16, torch.float16):
        tensor = tensor.view(dtype)
    return tensor.reshape(shape)


def lazy_zeros_like(tensor: torch.Tensor, dtype=None) -> torch.Tensor:
    """``torch.zeros_like`` for a CPU tensor, through :func:`lazy_zeros`."""
    if tensor.device.type != 'cpu':
        return torch.zeros_like(tensor, dtype=dtype)
    return lazy_zeros(tensor.shape, tensor.dtype if dtype is None else dtype)


def _host_view(device_array) -> np.ndarray:
    """A host view of an evaluated device array (shared memory on Apple hardware; no copy)."""
    return np.asarray(device_array)


def read_device_bank_projection(expert_layer, expert_id: int, projection: str) -> np.ndarray:
    """One expert's int8 codes of one projection, read from the device bank: 'up' [inter, d_in] or
    'down' [d_in, inter]."""
    eid = int(expert_id)
    if hasattr(expert_layer, '_nax_up_int2b'):
        if projection == 'up':
            return np.ascontiguousarray(unpack_bank_rows(_host_view(expert_layer._nax_up_int2b)[eid]))
        return _transposed(unpack_bank_rows(_host_view(expert_layer._nax_dn_t_int2b)[eid]))
    # A layer that has not run yet still holds the loader's words: 16 codes per uint32, code + 1.
    proj = expert_layer.up if projection == 'up' else expert_layer.dn
    u32 = np.asarray(_host_view(proj.words)[eid], dtype=np.uint32)
    shifts = 2 * np.arange(16, dtype=np.uint32)
    vals = ((u32[..., None] >> shifts) & np.uint32(3)).astype(np.int8) - np.int8(1)
    return np.ascontiguousarray(vals.reshape(u32.shape[0], u32.shape[1] * 16))


def read_device_bank_row(expert_layer, expert_id: int) -> tuple[np.ndarray, np.ndarray]:
    """(up [inter, d_in], down [d_in, inter]) int8 codes of one expert, read from the device bank."""
    return (read_device_bank_projection(expert_layer, expert_id, 'up'),
            read_device_bank_projection(expert_layer, expert_id, 'down'))


class MLXBankExpertState(OffloadedExpertState):
    """``OffloadedExpertState`` whose exact codes are the MLX layer's device bank."""

    def __init__(self, *, layer_key: str, expert_layer, n_experts: int, inter: int, d_in: int,
                 a_up: torch.Tensor, a_dn: torch.Tensor, masters_up: dict, masters_dn: dict,
                 owned_lids: set[int]) -> None:
        super().__init__(
            layer_key=layer_key,
            expert_ids=list(range(int(n_experts))),
            n_routed_experts=int(n_experts),
            # Zero rows: the geometry is read from the shape, no code is stored here.
            t_up=torch.empty(0, int(inter), int(d_in), dtype=torch.int8),
            t_dn=torch.empty(0, int(d_in), int(inter), dtype=torch.int8),
            a_up=a_up,
            a_dn=a_dn,
            masters_up=masters_up,
            masters_dn=masters_dn,
            train_wgrads=False,
            owned_lids=set(owned_lids),
            need_step_buffers=False,
        )
        # The base class zero-fills two staging rows for an owner's uploads (the size of one expert
        # each); a learner that owns nothing never writes them.
        self.upload_up = lazy_zeros(self.upload_up.shape, self.upload_up.dtype)
        self.upload_dn = lazy_zeros(self.upload_dn.shape, self.upload_dn.dtype)
        self._mlx_layer = expert_layer
        # lid -> (up bank bytes [inter, d_in/4], down bank bytes in the device's transposed layout
        # [inter, d_in/4]): rows installed since the training thread last wrote the device bank.
        self._pending_rows: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        self._pending_lock = threading.Lock()
        self.bank_rows_read = 0
        self.bank_rows_flushed = 0

    # The base class asks this before touching its int8 banks; here they do not exist.
    @property
    def has_compact_fp4_source(self) -> bool:
        return True

    def compact_fp4_source(self) -> None:
        return None

    def pending_local_ids(self) -> list[int]:
        with self._pending_lock:
            return sorted(self._pending_rows)

    def _projection(self, lid: int, projection: str) -> np.ndarray:
        with self._pending_lock:
            pending = self._pending_rows.get(int(lid))
        self.bank_rows_read += 1
        if pending is not None:
            if projection == 'up':
                return np.ascontiguousarray(unpack_bank_rows(pending[0]))
            return _transposed(unpack_bank_rows(pending[1]))
        return read_device_bank_projection(self._mlx_layer, self.expert_ids[int(lid)], projection)

    def ternary_rows(self, local_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.ternary_projection_rows(local_ids, 'up'), self.ternary_projection_rows(local_ids, 'down')

    def ternary_projection_rows(self, local_ids: torch.Tensor, projection: str) -> torch.Tensor:
        if projection not in ('up', 'down'):
            raise ValueError(f'unknown or unavailable expert projection {projection!r}')
        local_ids = local_ids.to(device='cpu', dtype=torch.long)
        self._assert_row_ids(local_ids)
        n = int(local_ids.numel())
        shape = (self.inter, self.d_in) if projection == 'up' else (self.d_in, self.inter)
        out = torch.empty(n, *shape, dtype=torch.int8)
        for i, lid in enumerate(local_ids.tolist()):
            out[i].copy_(torch.from_numpy(self._projection(lid, projection)))
        return out

    @torch.no_grad()
    def commit_prepared_ternary_rows(self, prepared: PreparedTernaryRows, *, require_ready: bool = True) -> bool:
        if require_ready and not prepared.is_ready():
            return False
        local_ids = prepared.local_ids.to(device='cpu', dtype=torch.long).tolist()
        up = prepared.raw_up.detach().to(device='cpu', dtype=torch.int8).numpy()
        dn = prepared.raw_dn.detach().to(device='cpu', dtype=torch.int8).numpy()
        if up.shape != (len(local_ids), self.inter, self.d_in) or dn.shape != (len(local_ids), self.d_in, self.inter):
            raise ValueError('prepared expert rows have the wrong shape')
        rows = {int(lid): (pack_bank_rows(up[i]), pack_bank_rows(_transposed(dn[i])))
                for i, lid in enumerate(local_ids)}
        with self._pending_lock:
            self._pending_rows.update(rows)
        # Readers that cache per-row results key them on the version of the state's tensors.
        self.t_up.zero_()
        self.t_dn.zero_()
        self._sparse_fp4_epoch += 1
        return True

    def flush_row(self, lid: int, *, alpha_up: float, alpha_dn: float) -> bool:
        """Training thread only: write one expert's scales, and its pending codes if any, to the device.

        Returns True when codes were written."""
        import mlx.core as mx
        from mesh.participant.backends.mlx_native import nax_grouped_experts as nax
        with self._pending_lock:
            pending = self._pending_rows.get(int(lid))
        eid = self.expert_ids[int(lid)]
        layer = self._mlx_layer
        if pending is None and hasattr(layer, '_nax_up_int2b'):
            # The device bank already holds this expert's codes: only the scales can differ.
            layer._nax_up_alpha = layer._nax_up_alpha.at[eid].add(
                mx.array(float(alpha_up), dtype=mx.float32) - layer._nax_up_alpha[eid])
            layer._nax_dn_alpha = layer._nax_dn_alpha.at[eid].add(
                mx.array(float(alpha_dn), dtype=mx.float32) - layer._nax_dn_alpha[eid])
            mx.eval(layer._nax_up_alpha, layer._nax_dn_alpha)
            nax.clear_adapter_bf16_cache()
            return False
        if pending is None:
            up_i8, dn_i8 = read_device_bank_row(layer, eid)
        else:
            up_i8 = np.ascontiguousarray(unpack_bank_rows(pending[0]))
            dn_i8 = _transposed(unpack_bank_rows(pending[1]))
        nax.update_nax_expert_row(layer, eid, up_i8, dn_i8, float(alpha_up), float(alpha_dn))
        if pending is None:
            return False
        with self._pending_lock:
            # A newer install of the same row that arrived meanwhile stays pending.
            if self._pending_rows.get(int(lid)) is pending:
                del self._pending_rows[int(lid)]
        self.bank_rows_flushed += 1
        return True


def read_device_bank_scales(expert_layer, n_experts: int) -> tuple[np.ndarray, np.ndarray]:
    """Per-expert (up, down) scales of an MLX expert layer as float32 vectors."""
    import mlx.core as mx

    def vec(value):
        if isinstance(value, mx.array):
            mx.eval(value)
            arr = np.asarray(value, dtype=np.float32)
            return np.array(arr if arr.ndim == 1 else np.full((n_experts,), float(arr), dtype=np.float32))
        if isinstance(value, (tuple, list)):
            return np.asarray([float(v) for v in value], dtype=np.float32)
        return np.full((n_experts,), float(value), dtype=np.float32)

    if hasattr(expert_layer, '_nax_up_int2b'):
        return vec(expert_layer._nax_up_alpha), vec(expert_layer._nax_dn_alpha)
    return vec(expert_layer.up.alpha), vec(expert_layer.dn.alpha)


def device_bank_geometry(expert_layer) -> tuple[int, int, int]:
    """(experts, inter, d_in) of an MLX expert layer's bank."""
    if hasattr(expert_layer, '_nax_up_int2b'):
        e, f, z4 = (int(x) for x in expert_layer._nax_up_int2b.shape)
        return e, f, z4 * 4
    e, f, z16 = (int(x) for x in expert_layer.up.words.shape)
    return e, f, z16 * 16
