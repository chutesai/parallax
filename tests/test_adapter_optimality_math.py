"""T8 (NEXT.md 5A) pure-math references: LoRA-GA aligned factors, LoRA-Pro
factor-gradient correction, owner-side factor diversity. CPU, float32/64,
small shapes."""
from __future__ import annotations

import math

import pytest
import torch

from mesh.model.adapter_diversity import factor_stack_diversity
from mesh.model.adapter_reseed import (
    GA_ROW_SCALE,
    anchor_signature,
    first_fold_alignment,
    gradient_aligned_factors,
    gradient_aligned_factors_batched,
    rank_r_projection,
    top_singular_directions,
    top_singular_directions_batched,
)
from mesh.model.lora_pro import (
    equivalent_update,
    lora_pro_correct,
    low_rank_projection,
)


@pytest.mark.parametrize("shape", [(24, 10), (10, 24), (16, 16)])
def test_top_singular_directions_match_torch_svd(shape):
    g = torch.randn(*shape, generator=torch.Generator().manual_seed(1))
    u, sigma, v = top_singular_directions(g, 3)
    ref_u, ref_s, ref_vh = torch.linalg.svd(g, full_matrices=False)
    torch.testing.assert_close(sigma, ref_s[:3], rtol=1e-4, atol=1e-4)
    # Subspaces agree up to sign per column.
    for k in range(3):
        assert abs(float(u[:, k] @ ref_u[:, k])) > 0.999
        assert abs(float(v[:, k] @ ref_vh[k])) > 0.999
    torch.testing.assert_close(u * sigma @ v.T, ref_u[:, :3] * ref_s[:3] @ ref_vh[:3], rtol=1e-3, atol=1e-3)


def test_aligned_init_is_energy_matched_and_spans_the_top_row_space():
    """GA-A: A = GA_ROW_SCALE V_r^T, B = 0. |A|_F equals the expected |A|_F of
    the legacy zero_b uniform init (r/3); the plain first product update
    s gB A (gB = s G A^T) is proportional to P_r(G) (row space exact); under
    AdamW only the row space survives (sign(gB) A still lies in span(V_r))."""
    torch.manual_seed(3)
    m, n, r, s = 12, 9, 4, 2.0
    g = torch.randn(m, n, dtype=torch.float64).float()
    a_init, us, sigma = gradient_aligned_factors(g, r)
    assert a_init.shape == (r, n) and us.shape == (m, r)
    torch.testing.assert_close(a_init @ a_init.T, torch.eye(r) * GA_ROW_SCALE**2, rtol=1e-4, atol=1e-5)
    assert abs(float(a_init.norm()) ** 2 - r / 3.0) < 1e-4
    legacy = torch.empty(20000, r, n).uniform_(-1 / math.sqrt(n), 1 / math.sqrt(n))
    assert abs(float(legacy.flatten(1).square().sum(dim=1).mean()) - r / 3.0) < 2e-2
    gb = s * g @ a_init.T
    update = s * gb @ a_init
    proj = rank_r_projection(us, a_init)
    torch.testing.assert_close(update, (s * GA_ROW_SCALE) ** 2 * proj, rtol=1e-4, atol=1e-4)
    u_ref, s_ref, vh_ref = torch.linalg.svd(g, full_matrices=False)
    torch.testing.assert_close(proj, u_ref[:, :r] * s_ref[:r] @ vh_ref[:r], rtol=1e-3, atol=1e-3)
    # AdamW first step: sign(gB) A -- row space exact, column side distorted.
    adam_update = torch.sign(gb) @ a_init
    residual = adam_update - adam_update @ vh_ref[:r].T @ vh_ref[:r]
    assert float(residual.norm()) < 1e-4
    assert float((adam_update - proj / proj.norm() * adam_update.norm()).norm()) > 1e-2
    # batched == per-row
    stack = torch.randn(3, m, n)
    a_b, us_b, sig_b = gradient_aligned_factors_batched(stack, r)
    for i in range(3):
        a_i, us_i, sig_i = gradient_aligned_factors(stack[i], r)
        torch.testing.assert_close(a_b[i], a_i)
        torch.testing.assert_close(us_b[i], us_i)
        torch.testing.assert_close(sig_b[i], sig_i)
    u_b, _s_b, v_b = top_singular_directions_batched(stack, r)
    assert u_b.shape == (3, m, r) and v_b.shape == (3, n, r)
    sig = anchor_signature(a_init)
    assert sig.shape == (2,) and torch.equal(sig, anchor_signature(a_init.clone()))
    assert not torch.equal(sig, anchor_signature(a_init + 1e-3))


def test_first_fold_alignment_cosine_matches_dense_reference():
    torch.manual_seed(5)
    m, n, r, s = 10, 7, 3, 1.0
    g = torch.randn(m, n)
    a0, us, _ = gradient_aligned_factors(g, r)
    # Head moved: B took a DESCENT step along -gB (positive alignment), A drifted a bit.
    b = -0.1 * (s * g @ a0.T) + 0.01 * torch.randn(m, r)
    a = a0 + 0.05 * torch.randn(r, n)
    cos = first_fold_alignment(a, b, a0, us, s)
    delta = s * b @ a
    proj = -rank_r_projection(us, a0)  # the projected descent direction
    ref = float((delta * proj).sum() / (delta.norm() * proj.norm()))
    assert abs(cos - ref) < 1e-5
    assert cos > 0.5
    assert first_fold_alignment(a0, torch.zeros(m, r), a0, us, s) == 0.0


def test_gradient_aligned_factors_rejects_bad_rank_and_scale():
    g = torch.randn(6, 5)
    with pytest.raises(ValueError):
        gradient_aligned_factors(g, 6)
    with pytest.raises(ValueError):
        gradient_aligned_factors_batched(g, 2)


@pytest.mark.parametrize("scale", [1.0, 0.5])
def test_lora_pro_product_update_is_the_low_rank_projection(scale):
    """s (B gA' + gB' A) == P_B g + (I - P_B) g P_A for full-rank factors,
    independent of X; and the Sylvester X satisfies its equation."""
    torch.manual_seed(11)
    e, m, n, r = 3, 9, 7, 3
    a = torch.randn(e, r, n, dtype=torch.float64)
    b = torch.randn(e, m, r, dtype=torch.float64)
    g = torch.randn(e, m, n, dtype=torch.float64)
    ga = scale * b.transpose(1, 2) @ g
    gb = scale * g @ a.transpose(1, 2)
    ga_pro, gb_pro, ok = lora_pro_correct(ga.float(), gb.float(), a.float(), b.float(), scale=scale, eps=1e-10)
    assert bool(ok.all())
    got = equivalent_update(ga_pro, gb_pro, a.float(), b.float(), scale=scale).double()
    want = low_rank_projection(g, a, b)
    torch.testing.assert_close(got, want, rtol=1e-3, atol=1e-3)
    # Recover X from gA' and check the Sylvester equation (float64 replay).
    btb = b.transpose(1, 2) @ b
    aat = a @ a.transpose(1, 2)
    ga_plain = torch.linalg.solve(btb, ga) / (scale * scale)
    x = torch.linalg.lstsq(a.transpose(1, 2), (ga_pro.double() - ga_plain).transpose(1, 2)).solution.transpose(1, 2)
    lhs = btb @ x + x @ aat
    rhs = -(ga_plain @ a.transpose(1, 2))
    torch.testing.assert_close(lhs, rhs, rtol=1e-2, atol=1e-2)


def test_lora_pro_zero_b_head_is_finite_and_only_rescales_gb():
    """Fresh zero_b head: gA is exactly zero; the correction is finite thanks
    to the eps guard and gB' = gB (A A^T + eps)^{-1} / s^2."""
    torch.manual_seed(2)
    e, m, n, r = 2, 8, 6, 2
    a = torch.randn(e, r, n)
    b = torch.zeros(e, m, r)
    g = torch.randn(e, m, n)
    ga = b.transpose(1, 2) @ g
    gb = g @ a.transpose(1, 2)
    ga_pro, gb_pro, ok = lora_pro_correct(ga, gb, a, b, scale=1.0, eps=1e-8)
    assert bool(ok.all())
    assert torch.equal(ga_pro, torch.zeros_like(ga_pro))
    want = torch.linalg.solve(a @ a.transpose(1, 2) + 1e-8 * torch.eye(r), gb.transpose(1, 2)).transpose(1, 2)
    torch.testing.assert_close(gb_pro, want, rtol=1e-4, atol=1e-5)
    # Orthonormal-row A (the GA init at s=1): gB' == gB.
    q, _ = torch.linalg.qr(torch.randn(n, r))
    a_orth = q.T.unsqueeze(0).expand(e, r, n).contiguous()
    gb2 = g @ a_orth.transpose(1, 2)
    _, gb2_pro, _ = lora_pro_correct(torch.zeros_like(ga), gb2, a_orth, b, scale=1.0, eps=1e-8)
    torch.testing.assert_close(gb2_pro, gb2, rtol=1e-4, atol=1e-5)


def test_lora_pro_nonfinite_rows_fall_back_to_raw():
    e, m, n, r = 2, 5, 4, 2
    a = torch.randn(e, r, n)
    b = torch.randn(e, m, r)
    ga = torch.randn(e, r, n)
    gb = torch.randn(e, m, r)
    ga[1, 0, 0] = float("nan")
    ga_pro, gb_pro, ok = lora_pro_correct(ga, gb, a, b, scale=1.0)
    assert ok.tolist() == [True, False]
    torch.testing.assert_close(ga_pro[1], ga[1], equal_nan=True)
    torch.testing.assert_close(gb_pro[1], gb[1])
    assert bool(torch.isfinite(ga_pro[0]).all())


def test_factor_stack_diversity_identical_vs_orthogonal_subspaces():
    r, d = 4, 40
    base = torch.linalg.qr(torch.randn(d, 3 * r, generator=torch.Generator().manual_seed(9)))[0]
    same = base[:, :r].T.unsqueeze(0).expand(3, r, d).contiguous()
    stats = factor_stack_diversity(same)
    assert stats["learners"] == 3.0
    assert abs(stats["effective_rank"] - r) < 1e-3
    assert stats["mean_principal_angle"] < 1e-2  # fp32 acos near 1
    diverse = torch.stack([base[:, k * r:(k + 1) * r].T for k in range(3)])
    stats = factor_stack_diversity(diverse)
    assert abs(stats["effective_rank"] - 3 * r) < 1e-3
    assert abs(stats["mean_principal_angle"] - math.pi / 2) < 1e-4
    single = factor_stack_diversity(diverse[:1])
    assert math.isnan(single["mean_principal_angle"]) and abs(single["effective_rank"] - r) < 1e-3
    zero = factor_stack_diversity(torch.zeros(2, r, d))
    assert zero["effective_rank"] == 0.0
    assert factor_stack_diversity(torch.zeros(0, r, d))["learners"] == 0.0
