"""MLX dense trunk contribution interface matching Spark's the trunksync lane & the legacytrunk lane contracts.

Provides uniform trunk tensors out, sealed fragment result in, and optimizer reset
hooks for MLXParticipant / ResidentSession (and CPU-testable sessions) using the
exact canonical Spark parameter namespace so mixed Spark + Mac fleets hash identical
fragment layouts and digests.

Compatible with:
  - the trunksync lane DenseTrunkAdapter protocol:
      named_dense_params(), read_into_mirror(), write_from_mirror(),
      reset_optimizer_slices(), is_live_alias()
  - the legacytrunk lane / mesh.runtime.trunk_syncer (TrunkLearner + install):
      export_fragment_tensors(), install_sealed_fragment()
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import torch

from mesh.participant.backends.checkpoint_interchange import (
    mlx_to_spark_name,
    spark_to_mlx_name,
)
from mesh.runtime.coupled_sparse_rda import TensorFragmentView
from mesh.runtime.fleet_formats import tensors as F
from mesh.runtime.trunk_syncer.install import install as install_trunk_blob
from mesh.runtime.trunk_client import fragment_digest_of
from mesh.wire import ids


def _tensor_bytes_to_torch(tb: F.TensorBytes) -> torch.Tensor:
    tdtype = getattr(torch, tb.dtype)
    if not tb.data:
        return torch.empty(tb.shape, dtype=tdtype)
    return torch.frombuffer(bytearray(tb.data), dtype=tdtype).reshape(tb.shape).clone()


def _torch_to_tensor_bytes(tensor: torch.Tensor, *, expected_dtype: str = 'float32') -> F.TensorBytes:
    t = tensor.detach().cpu().contiguous()
    if expected_dtype:
        tdtype = getattr(torch, expected_dtype)
        if t.dtype != tdtype:
            t = t.to(dtype=tdtype)
    dtype = str(t.dtype).removeprefix('torch.')
    shape = tuple(int(s) for s in t.shape)
    raw = b'' if t.numel() == 0 else t.reshape(-1).view(torch.uint8).numpy().tobytes()
    return F.TensorBytes(dtype, shape, raw)


def _view_slice_tuple(shape: tuple[int, ...], view: TensorFragmentView) -> tuple[slice, ...]:
    """Build an N-D slice tuple for ``view`` (last dimension for TensorFragmentView, or whole tensor)."""
    start = getattr(view, 'start', None)
    end = getattr(view, 'end', None)
    if start is None or end is None:
        return tuple(slice(None) for _ in shape)
    axis = getattr(view, 'axis', -1)
    ax = len(shape) - 1 if axis is None else int(axis)
    if ax < 0:
        ax += len(shape)
    F.require(0 <= ax < len(shape), f'invalid fragment view axis {axis} for shape {shape}')
    F.require(0 <= int(start) <= int(end) <= shape[ax],
              f'invalid fragment view range [{start}:{end}] for axis {ax} of shape {shape}')
    return tuple(slice(int(start), int(end)) if i == ax else slice(None) for i in range(len(shape)))


def _zero_array_slice_xp(arr, slc: tuple[slice, ...], xp):
    """Return a copy of ``arr`` with ``slc`` zeroed, supporting both NumPy and MLX arrays."""
    if xp.__name__ == 'numpy':
        out = arr.copy()
        out[slc] = 0
        return out
    mask = np.ones(tuple(int(s) for s in arr.shape), dtype=bool)
    mask[slc] = False
    mask_mx = xp.array(mask)
    return xp.where(mask_mx, arr, xp.zeros_like(arr))


def reset_optimizer_state_views(
    optimizer_state: dict[str, dict[str, Any]],
    recipe: Mapping[str, Any],
    specs: Mapping[str, F.TensorSpec],
    views: Sequence[TensorFragmentView],
    *,
    xp,
) -> int:
    """Reset MLX MainOptimizer state for touched fragment views (whole OR sliced).

    Supports FP32 AdamW, int8_bf16 AdamW, FP32 Muon, int8 blockwise Muon (with
    per-unit tuple scales), and NorMuon. Preserves MainOptimizer.validate_state
    invariants (e.g. non-zero positive scales for untouched blocks, unit scale
    for fully zeroed blocks) and never touches `.experts.` adapter states.
    """
    groups = recipe.get('groups', {})
    touched = 0
    for view in views:
        mlx_name = spark_to_mlx_name(view.name)
        if '.experts.' in mlx_name or mlx_name not in optimizer_state or mlx_name not in specs:
            continue
        entry = optimizer_state[mlx_name]
        g = groups.get(mlx_name)
        if not isinstance(entry, dict) or not isinstance(g, dict):
            continue
        spec = specs[mlx_name]
        shape = tuple(int(s) for s in spec.shape)
        slc = _view_slice_tuple(shape, view)
        whole = all(s == slice(None) or (s.start == 0 and s.stop == dim) for s, dim in zip(slc, shape))

        algo = g['algorithm']
        muon = algo in ('scaled_muon', 'normuon')
        if whole:
            if 'm' in entry:
                entry['m'] = xp.zeros(entry['m'].shape, dtype=entry['m'].dtype)
                touched += 1
            if 'v' in entry:
                entry['v'] = xp.zeros(entry['v'].shape, dtype=entry['v'].dtype)
                touched += 1
            if 'scales' in entry:
                if isinstance(entry['scales'], tuple):
                    entry['scales'] = tuple(xp.ones(sc.shape, dtype=sc.dtype) for sc in entry['scales'])
                    touched += len(entry['scales'])
                else:
                    entry['scales'] = xp.ones(entry['scales'].shape, dtype=entry['scales'].dtype)
                    touched += 1
        else:
            if 'm' in entry:
                entry['m'] = _zero_array_slice_xp(entry['m'], slc, xp)
                touched += 1
            if 'v' in entry:
                v_shape = tuple(int(s) for s in entry['v'].shape)
                if v_shape == shape:
                    entry['v'] = _zero_array_slice_xp(entry['v'], slc, xp)
                    touched += 1
                elif algo == 'normuon' and len(v_shape) == 2 and v_shape[0] == shape[0] and v_shape[1] == 1:
                    # NorMuon second moment is per-row [R, 1]; reset touched rows if row-sliced.
                    row_slc = (slc[0], slice(None))
                    entry['v'] = _zero_array_slice_xp(entry['v'], row_slc, xp)
                    touched += 1
            if muon and g.get('moment_dtype') == 'int8' and isinstance(entry.get('scales'), tuple):
                # Recompute block scales for any unit whose quantized m slice was zeroed:
                # if an entire block is now 0, reset its scale to 1.0; otherwise retain existing scale.
                block_size = int(g['block_size'])
                cols = shape[1]
                m_np = np.asarray(entry['m'])
                new_scales = []
                for (a, b), sc in zip(g['units'], entry['scales'], strict=True):
                    sc_np = np.asarray(sc).copy()
                    unit_flat = m_np[a:b].reshape(-1)
                    pad = (-unit_flat.size) % block_size
                    if pad:
                        unit_flat = np.pad(unit_flat, (0, pad))
                    blocks = unit_flat.reshape(-1, block_size)
                    zero_blocks = np.all(blocks == 0, axis=-1)
                    sc_np[zero_blocks] = 1.0
                    new_scales.append(sc_np if xp.__name__ == 'numpy' else xp.array(sc_np, dtype=sc.dtype))
                entry['scales'] = tuple(new_scales)
                touched += len(new_scales)

        if xp.__name__ == 'mlx.core':
            vals = [v for k, v in entry.items() if k != 'step']
            xp.eval(vals)
    return touched


class MLXTrunkContributionInterface:
    """Backend-neutral trunk sync adapter for MLXParticipant / ResidentSession.

    Matches SparkDenseTrunkAdapter (the trunksync lane) and SparkLegacyTrunkAdapter
    (the legacytrunk lane) while enforcing MLXParticipant's safe-point lock,
    optimizer-boundary checks, canonical Spark-compatible tensor naming,
    pre-commit digest verification, and whole+sliced optimizer reset hooks.
    """

    def __init__(self, participant: Any, *, include_router_beta: bool = True) -> None:
        self.participant = participant
        self.include_router_beta = bool(include_router_beta)
        self._mirror: dict[str, torch.Tensor] = {}
        self._dtypes: dict[str, str] = {}
        self._init_mirror()

    def _init_mirror(self) -> None:
        captured = self.participant.capture_trunk_tensors(
            include_router_beta=self.include_router_beta,
            canonical_names=True,
        )
        for name, tb in sorted(captured.items()):
            F.require('.experts.' not in name, f'routed expert leaked into trunk interface: {name}')
            self._dtypes[name] = tb.dtype
            self._mirror[name] = _tensor_bytes_to_torch(tb)

    def is_live_alias(self) -> bool:
        return False

    def named_dense_params(self) -> dict[str, torch.Tensor]:
        return self._mirror

    @torch.no_grad()
    def read_into_mirror(self, mirror: dict[str, torch.Tensor]) -> None:
        """Capture current live MLX dense trunk tensors into CPU torch mirror."""
        captured = self.participant.capture_trunk_tensors(
            include_router_beta=self.include_router_beta,
            canonical_names=True,
        )
        for name, tb in captured.items():
            if name in mirror:
                cpu_t = _tensor_bytes_to_torch(tb)
                mirror[name].copy_(cpu_t.to(dtype=mirror[name].dtype))

    @torch.no_grad()
    def export_fragment_tensors(self, views: Sequence[TensorFragmentView]) -> dict[str, torch.Tensor]:
        """Trunk tensors out: capture live MLX state and return per-view CPU slices."""
        self.read_into_mirror(self._mirror)
        return {
            view.key: view.select(self._mirror[view.name]).detach().clone()
            for view in views
        }

    @torch.no_grad()
    def write_from_mirror(
        self,
        mirror: Mapping[str, torch.Tensor],
        views: Sequence[TensorFragmentView],
        *,
        expected_digest: bytes | None = None,
    ) -> int:
        """Sealed result in: apply updated fragment slices from mirror into live MLX state."""
        touched_names = sorted({view.name for view in views})
        # Refresh mirror for touched tensors so untouched slices of partially-sliced
        # parameters remain bit-exact against live MLX state.
        current = self.participant.capture_trunk_tensors(
            include_router_beta=self.include_router_beta,
            canonical_names=True,
        )
        updates: dict[str, F.TensorBytes] = {}
        for name in touched_names:
            F.require(name in current, f'unknown trunk tensor {name}')
            merged = _tensor_bytes_to_torch(current[name])
            for view in views:
                if view.name != name:
                    continue
                src = view.select(mirror[name])
                dst = view.select(merged)
                dst.copy_(src.to(device=dst.device, dtype=dst.dtype))
            self._mirror[name].copy_(merged.to(dtype=self._mirror[name].dtype))
            updates[name] = _torch_to_tensor_bytes(merged, expected_dtype=self._dtypes[name])
        return self.participant.install_trunk_result(updates, expected_digest=expected_digest)

    @torch.no_grad()
    def install_sealed_fragment(
        self,
        fragment_id: int,
        layout: Any,
        pub_old: torch.Tensor,
        blob: bytes,
        *,
        expected_digest: str | None = None,
        reset_optimizer: bool = True,
    ) -> tuple[torch.Tensor, str, int]:
        """Decode & verify a sealed trunk fragment blob, install it into MLX, and run optimizer hooks.

        Reuses ``mesh.runtime.trunk_syncer.install.install`` verbatim so the exact
        byte/bf16 arithmetic and fragment digest match Spark bit-for-bit.
        """
        pub_next = install_trunk_blob(pub_old, blob)
        views = layout.views
        # Build named slice dict matching FragmentLayout canonical key order for fragment_digest_of
        named_slices: dict[str, torch.Tensor] = {}
        offset = 0
        for view in views:
            shape = tuple(view.select(self._mirror[view.name]).shape)
            n = int(np.prod(shape)) if shape else 1
            named_slices[view.key] = pub_next[offset : offset + n].reshape(shape)
            offset += n
        F.require(offset == int(pub_next.numel()), 'sealed trunk fragment flat length mismatch')
        digest = fragment_digest_of(named_slices)
        if expected_digest is not None:
            F.require(digest == expected_digest,
                      f'sealed trunk fragment {fragment_id} digest mismatch: {digest} != {expected_digest}')

        # Copy verified slices into mirror and commit atomically into live MLX state
        for view in views:
            dst = view.select(self._mirror[view.name])
            src = named_slices[view.key]
            dst.copy_(src.to(device=dst.device, dtype=dst.dtype))

        self.write_from_mirror(self._mirror, views)
        reset_count = self.reset_optimizer_slices(fragment_id, views) if reset_optimizer else 0
        return pub_next, digest, reset_count

    def reset_optimizer_slices(self, fragment_id: int, views: Sequence[TensorFragmentView]) -> int:
        """Optimizer hooks: reset MLX trunk optimizer moments for the installed fragment views."""
        return self.participant.reset_trunk_optimizer_slices(views)
