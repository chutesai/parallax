"""shared_expert_output_scale must reach every shared-expert merge.

The expert-parallel and same-latent merges already multiply by the scale.
The full-width / private-latent merge in ``MoELayer._forward_impl`` has to
do the same multiply, and a scale of 1.0 has to stay bitwise-identical to
the unscaled add (the multiply is an exact identity; the other merges do
not special-case 1.0). Bitwise checks compare an integer view of the
storage (``int16`` for bf16, ``int32`` for fp32). ``torch.equal`` on the
float dtype treats -0.0 as +0.0 and is false for every NaN.
"""

from __future__ import annotations

import os
import tempfile
from contextlib import contextmanager, nullcontext

import pytest
import torch
import torch.distributed as dist

from mesh.model.moe import MoELayer

_BASE = dict(
    d_model=8,
    n_routed_experts=4,
    num_experts_per_tok=2,
    moe_intermediate_size=6,
    shared_expert_intermediate_size=4,
)

# Full-width shared experts read and write d_model. With a routed latent they
# are added after latent_up (the production merge). shared_latent keeps a
# private projection pair. routed_latent joins the routed branch in latent
# space, before the single latent_up.
CONFIGS = [
    ("full_width", {}),
    ("full_width_post_latent_up", {"latent_dim": 4}),
    ("shared_latent", {"shared_latent_dim": 4}),
    (
        "routed_latent",
        {"latent_dim": 4, "shared_expert_use_routed_latent": True},
    ),
]

# 0.5 and 2.0 are exact power-of-two scales, so they commute through a
# bias-free projection. 0.3 does not, and distinguishes scale-after-up
# from scale-before-up.
SCALES = [0.0, 0.3, 0.5, 2.0]

# Production shared-expert merge widths: one full-d_model shared expert,
# added after latent_up (shared_expert_use_routed_latent is false and there
# is no private shared latent). The routed bank and the expert hidden size
# are reduced so the CPU GEMMs stay tiny; they do not move the scale site.
_PRODUCTION_WIDTH = dict(
    d_model=1152,
    n_routed_experts=2,
    num_experts_per_tok=1,
    moe_intermediate_size=8,
    shared_expert_intermediate_size=8,
    latent_dim=384,
    shared_expert_use_routed_latent=False,
    shared_latent_dim=None,
)

# Same categories in both dtypes: ±0, subnormals, smallest normals,
# finite extremes, ±inf. NaN payloads are omitted on purpose; the multiply
# test documents why.
_NON_NAN_EXTREME_BITS = {
    torch.bfloat16: [
        0x0000,  # +0
        0x8000,  # -0
        0x0001,  # smallest positive subnormal
        0x007F,  # largest positive subnormal
        0x8001,  # negative subnormal
        0x807F,  # largest-magnitude negative subnormal
        0x0080,  # smallest positive normal
        0x8080,  # smallest-magnitude negative normal
        0x7F7F,  # maximum finite
        0xFF7F,  # most negative finite
        0x7F80,  # +inf
        0xFF80,  # -inf
    ],
    torch.float32: [
        0x00000000,
        0x80000000,
        0x00000001,
        0x007FFFFF,
        0x80000001,
        0x807FFFFF,
        0x00800000,
        0x80800000,
        0x7F7FFFFF,
        0xFF7FFFFF,
        0x7F800000,
        0xFF800000,
    ],
}


def _layer(scale: float, n_shared: int, **kwargs) -> MoELayer:
    # kwargs override _BASE so a production-width config can replace d_model.
    params = {**_BASE, **kwargs}
    return MoELayer(
        n_shared_experts=n_shared,
        shared_expert_output_scale=scale,
        **params,
    )


def _matched_pair(seed: int, scale: float, kwargs: dict) -> tuple[MoELayer, MoELayer]:
    """Shared layer and a routed-only layer with the same routed weights."""
    torch.manual_seed(seed)
    shared = _layer(scale, 1, **kwargs)
    torch.manual_seed(seed)
    bare = _layer(1.0, 0, **kwargs)
    bare_sd = bare.state_dict()
    for key, value in shared.state_dict().items():
        if key in bare_sd:
            assert torch.equal(value, bare_sd[key]), key
    return shared, bare


def _enable_ep(layer: MoELayer) -> None:
    n = layer.n_routed_experts
    layer.expert_parallel_group = dist.group.WORLD
    layer._ep_real_expert_ids = list(range(n))
    layer._ep_local_expert_ids = list(range(n))
    layer._ep_expert_to_rank_list = [0] * n


@contextmanager
def _single_process_gloo():
    """World-of-one gloo group. Does not touch a process group it did not create."""
    if dist.is_initialized():
        raise RuntimeError("expert-parallel scale test needs a process group it can own")
    fd, path = tempfile.mkstemp(prefix="moe-ep-scale-")
    os.close(fd)
    try:
        dist.init_process_group(
            "gloo",
            init_method=f"file://{path}",
            rank=0,
            world_size=1,
        )
        try:
            yield
        finally:
            if dist.is_initialized():
                dist.destroy_process_group()
    finally:
        try:
            os.remove(path)
        except FileNotFoundError:
            pass


def _capture_forward(layer: MoELayer, x: torch.Tensor):
    """Run one forward and record the tensors that meet at the shared merge."""
    parts: dict[str, torch.Tensor | int] = {"shared_calls": 0}
    orig_cores = layer._merge_expert_family_cores
    orig_shared = layer._forward_shared_experts

    def cores(routed, expert_input, indices, weights):
        out = orig_cores(routed, expert_input, indices, weights)
        parts["routed"] = out.detach().clone()
        return out

    def shared(x_shared):
        out = orig_shared(x_shared)
        parts["shared_calls"] = int(parts["shared_calls"]) + 1
        parts["shared_raw"] = out.detach().clone()
        return out

    layer._merge_expert_family_cores = cores
    layer._forward_shared_experts = shared
    try:
        with torch.no_grad():
            output = layer(x)
    finally:
        layer._merge_expert_family_cores = orig_cores
        layer._forward_shared_experts = orig_shared
    return output, parts


def _merge_reference(
    layer: MoELayer,
    x: torch.Tensor,
    parts: dict,
    scale: float | None,
) -> torch.Tensor:
    """Rebuild the merge.

    ``scale is None`` is the historical unscaled add. A float scale is the
    multiply used by every current merge site.
    """
    batch, seq_len, _ = x.shape
    routed = parts["routed"]
    shared_raw = parts["shared_raw"]
    if layer.shared_expert_use_routed_latent:
        merged = routed + shared_raw if scale is None else routed + shared_raw * scale
        merged = layer._apply_latent_shared_mixer(merged, batch, seq_len)
        out = layer.latent_up(merged)
    else:
        if layer.latent_dim is not None:
            routed = layer._apply_latent_shared_mixer(routed, batch, seq_len)
            routed = layer.latent_up(routed)
        shared = shared_raw
        if layer.shared_latent_dim is not None:
            shared = layer.shared_latent_up(shared_raw)
        out = routed + shared if scale is None else routed + shared * scale
    return x + out.reshape(batch, seq_len, x.shape[-1])


def _wrong_projection_side(
    layer: MoELayer,
    x: torch.Tensor,
    parts: dict,
    scale: float,
) -> torch.Tensor | None:
    """Scale on the other side of the projection from the production merge.

    Full-width shared experts have no projection to swap. Returns None then.
    """
    if layer.shared_latent_dim is None and not layer.shared_expert_use_routed_latent:
        return None
    batch, seq_len, _ = x.shape
    routed = parts["routed"]
    shared_raw = parts["shared_raw"]
    if layer.shared_expert_use_routed_latent:
        # Production scales in latent space, then latent_up. The swapped
        # order projects each branch and scales the shared branch after.
        out = layer.latent_up(routed) + layer.latent_up(shared_raw) * scale
    else:
        if layer.latent_dim is not None:
            routed = layer._apply_latent_shared_mixer(routed, batch, seq_len)
            routed = layer.latent_up(routed)
        out = routed + layer.shared_latent_up(shared_raw * scale)
    return x + out.reshape(batch, seq_len, x.shape[-1])


def _prepare(ep: bool, scale: float, kwargs: dict, seed: int = 0):
    shared, bare = _matched_pair(seed, scale, kwargs)
    if ep:
        _enable_ep(shared)
        _enable_ep(bare)
    torch.manual_seed(1000 + seed)
    x = torch.randn(2, 3, _BASE["d_model"])
    return shared, bare, x


def _raw_bits(t: torch.Tensor) -> torch.Tensor:
    """Integer view of a bf16 or fp32 tensor (``int16`` / ``int32``)."""
    if t.dtype == torch.bfloat16:
        return t.contiguous().view(torch.int16)
    if t.dtype == torch.float32:
        return t.contiguous().view(torch.int32)
    raise AssertionError(f"no integer bit view for {t.dtype}")


def _assert_same_bits(actual: torch.Tensor, expected: torch.Tensor) -> None:
    """Fail unless every floating-point bit matches, including the sign of zero."""
    assert actual.shape == expected.shape, (actual.shape, expected.shape)
    assert actual.dtype == expected.dtype, (actual.dtype, expected.dtype)
    got = _raw_bits(actual)
    ref = _raw_bits(expected)
    if torch.equal(got, ref):
        return
    mismatch = (got != ref).nonzero(as_tuple=False)
    coords = mismatch[0].tolist()
    mask = (1 << (16 if actual.dtype == torch.bfloat16 else 32)) - 1
    got_bits = int(got[tuple(coords)]) & mask
    ref_bits = int(ref[tuple(coords)]) & mask
    raise AssertionError(
        f"bit mismatch at {coords}: dtype={actual.dtype} "
        f"got={got_bits:#x} expected={ref_bits:#x} "
        f"n_mismatch={mismatch.shape[0]}"
    )


def _tensor_from_raw_bits(bits: list[int], dtype: torch.dtype) -> torch.Tensor:
    if dtype == torch.bfloat16:
        stored = [b if b < 0x8000 else b - 0x10000 for b in bits]
        view_dtype = torch.int16
    elif dtype == torch.float32:
        stored = [b if b < 0x80000000 else b - 0x100000000 for b in bits]
        view_dtype = torch.int32
    else:
        raise AssertionError(f"no raw-bit constructor for {dtype}")
    values = torch.tensor(stored, dtype=view_dtype).view(dtype)
    assert torch.equal(_raw_bits(values), torch.tensor(stored, dtype=view_dtype))
    return values


@pytest.mark.parametrize("name,kwargs", CONFIGS, ids=[name for name, _ in CONFIGS])
@pytest.mark.parametrize("ep", [False, True], ids=["forward", "expert_parallel"])
def test_scale_one_is_bitwise_identical_to_the_unscaled_add(name, kwargs, ep) -> None:
    del name
    context = _single_process_gloo() if ep else nullcontext()
    with context:
        layer, _, x = _prepare(ep, 1.0, kwargs)
        output, parts = _capture_forward(layer, x)
        assert parts["shared_calls"] == 1
        unscaled = _merge_reference(layer, x, parts, scale=None)
        explicit = _merge_reference(layer, x, parts, scale=1.0)
        _assert_same_bits(output, unscaled)
        _assert_same_bits(output, explicit)
        _assert_same_bits(unscaled, explicit)


@pytest.mark.parametrize("name,kwargs", CONFIGS, ids=[name for name, _ in CONFIGS])
@pytest.mark.parametrize("ep", [False, True], ids=["forward", "expert_parallel"])
@pytest.mark.parametrize("scale", SCALES)
def test_scale_reaches_the_merged_output(name, kwargs, ep, scale) -> None:
    del name
    context = _single_process_gloo() if ep else nullcontext()
    with context:
        layer, bare, x = _prepare(ep, 1.0, kwargs, seed=1)
        with torch.no_grad():
            routed_only = bare(x)
            unit, _ = _capture_forward(layer, x)
        layer.shared_expert_output_scale = scale
        scaled, parts = _capture_forward(layer, x)
        assert parts["shared_calls"] == 1
        # The live forward matches the scaled merge exactly.
        reference = _merge_reference(layer, x, parts, scale=scale)
        assert torch.equal(scaled, reference)
        wrong_side = _wrong_projection_side(layer, x, parts, scale)
        if wrong_side is not None and not torch.equal(wrong_side, reference):
            assert not torch.equal(scaled, wrong_side)
        # output - routed-only == s * (unit shared contribution).
        delta = scaled - routed_only
        expected = scale * (unit - routed_only)
        assert torch.allclose(delta, expected, rtol=1e-5, atol=1e-5), (
            (delta - expected).abs().max().item()
        )


@pytest.mark.parametrize("name,kwargs", CONFIGS, ids=[name for name, _ in CONFIGS])
@pytest.mark.parametrize("ep", [False, True], ids=["forward", "expert_parallel"])
def test_scale_zero_matches_the_layer_without_shared_experts(name, kwargs, ep) -> None:
    del name
    context = _single_process_gloo() if ep else nullcontext()
    with context:
        layer, bare, x = _prepare(ep, 0.0, kwargs, seed=2)
        with torch.no_grad():
            assert torch.equal(layer(x), bare(x))


@pytest.mark.parametrize(
    "name,kwargs",
    [
        ("full_width_post_latent_up", {"latent_dim": 4}),
        ("shared_latent", {"shared_latent_dim": 4}),
        (
            "routed_latent",
            {"latent_dim": 4, "shared_expert_use_routed_latent": True},
        ),
    ],
)
def test_bf16_scale_one_is_bitwise_identical_and_nondyadic_scale_is_placed(
    name, kwargs
) -> None:
    del name
    layer, bare, x = _prepare(False, 1.0, kwargs, seed=5)
    layer = layer.to(torch.bfloat16)
    bare = bare.to(torch.bfloat16)
    x = x.to(torch.bfloat16)
    output, parts = _capture_forward(layer, x)
    _assert_same_bits(output, _merge_reference(layer, x, parts, scale=None))
    with torch.no_grad():
        routed_only = bare(x)
    layer.shared_expert_output_scale = 0.0
    zeroed, _ = _capture_forward(layer, x)
    assert torch.equal(zeroed, routed_only)
    layer.shared_expert_output_scale = 0.3
    scaled, parts = _capture_forward(layer, x)
    reference = _merge_reference(layer, x, parts, scale=0.3)
    assert torch.equal(scaled, reference)
    if layer.shared_latent_dim is not None or layer.shared_expert_use_routed_latent:
        wrong_side = _wrong_projection_side(layer, x, parts, 0.3)
        assert wrong_side is not None
        assert not torch.equal(wrong_side, reference)
        assert not torch.equal(scaled, wrong_side)


def test_shared_surrogate_output_is_scaled_on_the_full_width_path() -> None:
    """Non-owned shared surrogates return through the same post-projection merge.

    Routed surrogates are removed so dispatch stays on the float32 CPU loop.
    The real shared expert is zeroed; a nonzero shared activation has to come
    from the surrogate.
    """
    torch.manual_seed(3)
    layer = _layer(1.0, 1, latent_dim=4)
    layer.install_surrogates(
        owned_experts=set(range(layer.n_routed_experts)),
        owned_shared=set(),
        surrogate_rank=2,
        shared_surrogate_rank=2,
    )
    layer._surrogates = None
    layer._cal_capture_enabled = False
    with torch.no_grad():
        layer.shared_experts[0].down_proj.weight.zero_()
        layer._shared_surr_W_down_buf.normal_()
        layer._shared_surr_W_up_buf.normal_()
    torch.manual_seed(4)
    x = torch.randn(2, 3, _BASE["d_model"])
    output, parts = _capture_forward(layer, x)
    assert parts["shared_calls"] == 1
    assert torch.count_nonzero(parts["shared_raw"]) > 0
    _assert_same_bits(output, _merge_reference(layer, x, parts, scale=None))
    layer.shared_expert_output_scale = 0.5
    scaled, parts = _capture_forward(layer, x)
    assert torch.equal(scaled, _merge_reference(layer, x, parts, scale=0.5))
    layer.shared_expert_output_scale = 0.0
    zeroed, parts = _capture_forward(layer, x)
    assert torch.equal(zeroed, _merge_reference(layer, x, parts, scale=0.0))
    assert not torch.equal(output, scaled)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32], ids=["bf16", "fp32"])
def test_scale_one_multiply_preserves_raw_bits_of_non_nan_extremes(dtype) -> None:
    """``x * 1.0`` keeps the raw bits of every non-NaN value the scale can meet.

    NaN payloads are excluded. IEEE 754 does not require a multiply to keep a
    NaN's sign or payload: a signaling NaN is quieted, and the remaining bits
    are implementation-defined. PyTorch's bf16 and fp32 multiply may
    canonicalize those payloads (bf16 can collapse distinct NaNs, sign
    included, to one quiet NaN; fp32 sets the quiet bit on a signaling NaN).
    ``torch.equal`` cannot witness a NaN match either, because NaN compares
    unequal to itself, and it also treats -0.0 as +0.0. The merge scale is a
    Python float. Checked here, element by element, are the values whose
    bit-exact identity is not obvious: signed zeros, subnormals, infinities,
    and finite extremes.
    """
    values = _tensor_from_raw_bits(_NON_NAN_EXTREME_BITS[dtype], dtype)
    # Same multiply as ``shared_out * self.shared_expert_output_scale``.
    scaled = values * float(1.0)
    assert scaled.dtype == dtype
    got = _raw_bits(scaled)
    ref = _raw_bits(values)
    mismatch = (got != ref).nonzero(as_tuple=False)
    if mismatch.numel() != 0:
        coords = mismatch[0].tolist()
        mask = (1 << (16 if dtype == torch.bfloat16 else 32)) - 1
        raise AssertionError(
            f"{dtype} x * 1.0 bit mismatch at {coords}: "
            f"got={int(got[tuple(coords)]) & mask:#x} "
            f"expected={int(ref[tuple(coords)]) & mask:#x} "
            f"n_mismatch={mismatch.shape[0]}"
        )


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32], ids=["bf16", "fp32"])
def test_production_width_shared_merge_scale(dtype) -> None:
    """Full d_model shared expert at the production latent width.

    d_model 1152, latent 384, shared expert on the residual stream
    (``shared_expert_use_routed_latent=False``, ``shared_latent_dim=None``,
    one shared expert). Scale 1.0 matches the historical unscaled add on
    raw bits. For s in {0, 1/2, 2} the live output matches
    ``routed + s * shared`` on raw bits, and that shared term matches s
    times the scale-1 shared vector. Scale 0 also matches the routed-only
    layer on raw bits. Batch and sequence are 1 and 2 so the CPU matmuls
    stay small.
    """
    layer, bare = _matched_pair(11, 1.0, _PRODUCTION_WIDTH)
    assert layer.d_model == 1152
    assert layer.latent_dim == 384
    assert layer.shared_latent_dim is None
    assert layer.shared_expert_use_routed_latent is False
    assert layer.n_shared_experts == 1
    assert layer.n_routed_experts == 2
    layer = layer.to(dtype)
    bare = bare.to(dtype)
    torch.manual_seed(12)
    x = torch.randn(1, 2, layer.d_model).to(dtype)
    output, parts = _capture_forward(layer, x)
    assert parts["shared_calls"] == 1
    _assert_same_bits(output, _merge_reference(layer, x, parts, scale=None))
    _assert_same_bits(output, _merge_reference(layer, x, parts, scale=1.0))
    unit_shared = parts["shared_raw"]
    assert torch.count_nonzero(unit_shared) > 0
    with torch.no_grad():
        routed_only = bare(x)
    for scale in (0.0, 0.5, 2.0):
        layer.shared_expert_output_scale = scale
        scaled, parts = _capture_forward(layer, x)
        assert parts["shared_calls"] == 1
        shared = parts["shared_raw"]
        # Same shared activation as scale 1. The merge multiplies it by s.
        _assert_same_bits(shared, unit_shared)
        _assert_same_bits(shared * scale, scale * (unit_shared * float(1.0)))
        _assert_same_bits(scaled, _merge_reference(layer, x, parts, scale=scale))
        if scale == 0.0:
            _assert_same_bits(scaled, routed_only)
