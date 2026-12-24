"""Attach selected learner execution to existing main adapter parameters.

This selects no initializer or optimizer. DenseReferenceBackend is bounded to
tiny CPU tests; tuned.py assembles the full-shape native execution. The packed
learner changes reduction/rounding order and needs hardware calibration.
"""


def attach_packed_runtime(runtime, frozen_backend):
    """Alias the current main a/b banks in their original [expert,out,in] axes.

    FrozenBackend.forward/backward are local execution callbacks, not wire
    codecs. Native packing must be built from the verified logical pair8 state.
    """
    from mesh.runtime.fleet_formats.tensors import require
    from .learner.packed import PackedExpertLayer

    require(not runtime.has_gate and runtime.config.scale == 1.0,
            'selected packed kernel supports ReLU2 and unit adapter scale only')
    layer = PackedExpertLayer(runtime.n_experts, runtime.d_in, runtime.inter, runtime.rank,
        frozen_backend, device=runtime.a_up.device, require_all_active=False, initialize=False)
    for name, value in dict(up_A=runtime.a_up, up_B=runtime.b_up,
                            dn_A=runtime.a_dn, dn_B=runtime.b_dn).items():
        setattr(layer, name, value)
    return layer


def cpu_reference_backend(up_codes, down_codes, up_scales, down_scales):
    import torch
    from mesh.runtime.fleet_formats.tensors import require
    from .learner.packed import DenseReferenceBackend

    require(all(v.device.type == 'cpu' for v in (up_codes, down_codes, up_scales, down_scales)),
            'dense oracle is CPU only')
    require(up_codes.numel() + down_codes.numel() <= 1_000_000, 'tiny oracle size exceeded')
    require(up_codes.dtype == down_codes.dtype == torch.int8 and up_codes.ndim == down_codes.ndim == 3,
            'logical expert-major int8 matrices required')
    require(all(bool(((v >= -1) & (v <= 1)).all()) for v in (up_codes, down_codes)),
            'native FP4 payload is not a logical ternary matrix')
    require(up_scales.dtype == down_scales.dtype == torch.float32 and
            up_scales.shape == down_scales.shape == (up_codes.shape[0],), 'scalar FP32 expert scales required')
    require(all(bool(torch.isfinite(v).all()) and bool((v > 0).all()) for v in (up_scales, down_scales)),
            'finite positive scales required')
    require(down_codes.shape == (up_codes.shape[0], up_codes.shape[2], up_codes.shape[1]),
            'up/down axes differ')
    return DenseReferenceBackend(up_codes.float() * up_scales[:, None, None],
                                 down_codes.float() * down_scales[:, None, None])


def cpu_ternary_backend(up_codes, down_codes, up_scales, down_scales):
    """Memory-bounded CPU ternary backend for shapes above the 1M-element dense test oracle cap."""
    import torch
    from mesh.runtime.fleet_formats.tensors import require
    from .learner.packed import TernaryCpuBackend

    require(all(v.device.type == 'cpu' for v in (up_codes, down_codes, up_scales, down_scales)),
            'cpu ternary backend is CPU only')
    require(up_codes.dtype == down_codes.dtype == torch.int8 and up_codes.ndim == down_codes.ndim == 3,
            'logical expert-major int8 matrices required')
    require(all(bool(((v >= -1) & (v <= 1)).all()) for v in (up_codes, down_codes)),
            'native FP4 payload is not a logical ternary matrix')
    require(up_scales.dtype == down_scales.dtype == torch.float32 and
            up_scales.shape == down_scales.shape == (up_codes.shape[0],), 'scalar FP32 expert scales required')
    require(all(bool(torch.isfinite(v).all()) and bool((v > 0).all()) for v in (up_scales, down_scales)),
            'finite positive scales required')
    require(down_codes.shape == (up_codes.shape[0], up_codes.shape[2], up_codes.shape[1]),
            'up/down axes differ')
    return TernaryCpuBackend(up_codes, down_codes, up_scales, down_scales)


def native_fine3_bindings(**kwargs):
    """Lazy full tuned graph/main-optimizer binding."""
    from .tuned import native_fine3_bindings as bind
    return bind(**kwargs)
