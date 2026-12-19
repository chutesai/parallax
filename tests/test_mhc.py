import torch

from mesh.model.mhc import (
    ManifoldConstrainedHyperConnection,
    ManifoldConstrainedHyperConnectionHead,
)


def _reference_split_sinkhorn(
    mixes: torch.Tensor,
    scale: torch.Tensor,
    base: torch.Tensor,
    n_streams: int,
    sinkhorn_iters: int,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    pre = torch.sigmoid(mixes[..., :n_streams] * scale[0] + base[:n_streams]) + eps
    post = 2 * torch.sigmoid(
        mixes[..., n_streams : 2 * n_streams] * scale[1] + base[n_streams : 2 * n_streams]
    )
    comb = mixes[..., 2 * n_streams :].reshape(*mixes.shape[:-1], n_streams, n_streams) * scale[
        2
    ] + base[2 * n_streams :].reshape(n_streams, n_streams)
    comb = comb.softmax(dim=-1) + eps
    comb = comb / (comb.sum(dim=-2, keepdim=True) + eps)
    for _ in range(sinkhorn_iters - 1):
        comb = comb / (comb.sum(dim=-1, keepdim=True) + eps)
        comb = comb / (comb.sum(dim=-2, keepdim=True) + eps)
    return pre, post, comb


def test_mhc_registers_projection_up_front() -> None:
    mhc = ManifoldConstrainedHyperConnection(n_streams=4, d_model=8)

    assert mhc.hc_fn is not None
    assert mhc.hc_fn.weight.shape == ((2 + 4) * 4, 4 * 8)


def test_mhc_initial_state_matches_plain_residual() -> None:
    torch.manual_seed(0)
    mhc = ManifoldConstrainedHyperConnection(n_streams=4, d_model=8)
    x = torch.randn(2, 3, 8)
    streams = x.unsqueeze(0).expand(4, *x.shape).contiguous()
    delta = torch.randn_like(x)

    h = mhc.pre(streams)
    out = mhc.post(streams, delta)

    torch.testing.assert_close(h, x, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(
        out,
        (x + delta).unsqueeze(0).expand_as(out),
        atol=1e-4,
        rtol=1e-4,
    )


def test_mhc_deepseek_init_matches_reference_zero_base() -> None:
    torch.manual_seed(0)
    mhc = ManifoldConstrainedHyperConnection(
        n_streams=4,
        d_model=8,
        init_mode="deepseek",
    )

    assert mhc.hc_fn is not None
    assert mhc.hc_fn.weight.std() > 0
    torch.testing.assert_close(mhc.hc_base, torch.zeros_like(mhc.hc_base))
    torch.testing.assert_close(mhc.hc_scale, torch.ones_like(mhc.hc_scale))


def test_mhc_combination_is_doubly_stochastic() -> None:
    torch.manual_seed(1)
    mhc = ManifoldConstrainedHyperConnection(n_streams=4, d_model=8)
    streams = torch.randn(4, 2, 3, 8)

    _ = mhc.pre(streams)
    assert mhc._cached_comb is not None
    comb = mhc._cached_comb

    torch.testing.assert_close(
        comb.sum(dim=-1),
        torch.ones_like(comb.sum(dim=-1)),
        atol=1e-5,
        rtol=1e-5,
    )
    torch.testing.assert_close(
        comb.sum(dim=-2),
        torch.ones_like(comb.sum(dim=-2)),
        atol=1e-5,
        rtol=1e-5,
    )


def test_mhc_split_sinkhorn_matches_deepseek_reference_formula() -> None:
    torch.manual_seed(3)
    mhc = ManifoldConstrainedHyperConnection(n_streams=4, d_model=8)
    mixes = torch.randn(2, 3, (2 + 4) * 4)

    ours = mhc._split_sinkhorn(mixes)
    ref = _reference_split_sinkhorn(
        mixes,
        mhc.hc_scale,
        mhc.hc_base,
        mhc.n_streams,
        mhc.sinkhorn_iters,
        mhc.eps,
    )

    for got, expected in zip(ours, ref):
        torch.testing.assert_close(got, expected, atol=1e-6, rtol=1e-6)


def test_mhc_head_initial_state_matches_stream_mean() -> None:
    torch.manual_seed(2)
    head = ManifoldConstrainedHyperConnectionHead(n_streams=4, d_model=8)
    streams = torch.randn(4, 2, 3, 8)

    out = head(streams)

    torch.testing.assert_close(out, streams.mean(dim=0), atol=1e-6, rtol=1e-6)


def test_mhc_head_deepseek_init_matches_reference_zero_base() -> None:
    torch.manual_seed(0)
    head = ManifoldConstrainedHyperConnectionHead(
        n_streams=4,
        d_model=8,
        init_mode="deepseek",
    )

    assert head.hc_fn is not None
    assert head.hc_fn.weight.std() > 0
    torch.testing.assert_close(head.hc_base, torch.zeros_like(head.hc_base))
    torch.testing.assert_close(head.hc_scale, torch.ones_like(head.hc_scale))
