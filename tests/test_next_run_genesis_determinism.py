"""WP13 (2026-09-14): the next run's genesis is a deterministic CPU init -- the relays' trunk_genesis and n0's export are
verified against reference hashes, so two seeded constructions of the v2 preset's ARCHITECTURE (tied embedding + fp32
logit scalar + unit final gain + zero-init shared expert + adaptive-bias router) must be bit-identical, and the tied
alias must be one tensor (never two independently initialised ones). The tiny geometry keeps the test fast; the
preset itself is checked for its identity fields only (the full 7.8B build belongs on the hub)."""
from __future__ import annotations

import pathlib
import sys
from dataclasses import replace

import torch

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO_ROOT))

from mesh.model.config import MeshModelConfig  # noqa: E402
from mesh.model.hybrid import MeshModel  # noqa: E402


def _tiny_v2() -> MeshModelConfig:
    """The v2 preset's feature set on a tiny geometry (same fields the production preset switches on)."""
    v2 = MeshModelConfig.parallax_trackh_11b_1b_gemmsat()  # the launch preset (128 = the fallback, same fields)
    return replace(
        MeshModelConfig.tiny(),
        hybrid_override_pattern="ME*E",
        d_model=64,
        n_routed_experts=8,
        num_experts_per_tok=2,
        moe_intermediate_size=32,
        vocab_size=256,
        max_seq_len=64,
        tie_word_embeddings=v2.tie_word_embeddings,
        logit_scale_learnable=v2.logit_scale_learnable,
        final_norm_unit_gain=v2.final_norm_unit_gain,
        moe_router_fp32=v2.moe_router_fp32,
        moe_router_z_loss_coef=v2.moe_router_z_loss_coef,
        moe_router_load_balancing=v2.moe_router_load_balancing,
        n_shared_experts=v2.n_shared_experts,
        shared_expert_intermediate_size=v2.shared_expert_intermediate_size,
        shared_latent_dim=v2.shared_latent_dim,
        shared_expert_use_routed_latent=v2.shared_expert_use_routed_latent,
        shared_expert_output_scale=v2.shared_expert_output_scale,
        shared_expert_zero_init_output=v2.shared_expert_zero_init_output,
    )


def _build(seed: int) -> MeshModel:
    torch.manual_seed(seed)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        return MeshModel(_tiny_v2(), use_mamba_stub=True)


def test_launch_presets_identity_fields():
    for name, experts in (("parallax_trackh_11b_1b_gemmsat", 192), ("parallax_trackh_8b_1b_gemmsat_v2", 128)):
        cfg = getattr(MeshModelConfig, name)()
        assert cfg.n_routed_experts == experts and cfg.num_experts_per_tok == 12, name
        _check_identity(cfg)


def _check_identity(cfg: MeshModelConfig) -> None:
    assert cfg.tie_word_embeddings and cfg.logit_scale_learnable and cfg.final_norm_unit_gain
    assert cfg.moe_router_fp32 and cfg.moe_router_z_loss_coef == 1e-4
    assert cfg.moe_router_load_balancing == "adaptive_bias"
    assert cfg.n_shared_experts == 1 and cfg.shared_expert_zero_init_output
    base = MeshModelConfig.parallax_trackh_7b8_1b_gemmsat()
    assert (cfg.d_model, cfg.moe_latent_dim, cfg.moe_intermediate_size) == (base.d_model, base.moe_latent_dim, base.moe_intermediate_size)


def test_seeded_genesis_is_bit_identical_across_two_constructions():
    a, b = _build(20260914), _build(20260914)
    sa, sb = a.state_dict(), b.state_dict()
    assert list(sa) == list(sb)
    for name in sa:
        assert torch.equal(sa[name], sb[name]), name
    c = _build(20260915)
    assert any(not torch.equal(sa[n], t) for n, t in c.state_dict().items()), "a different seed must change the init"


def test_tied_head_is_one_tensor_and_shared_expert_starts_as_a_no_op():
    m = _build(20260914)
    named = dict(m.named_parameters())
    embed = [n for n in named if n.endswith("embed_tokens.weight") or n.endswith("embed.weight") or n == "embed.weight"]
    heads = [n for n in named if "lm_head" in n]
    assert embed, list(named)[:5]
    assert not heads, f"tied model must not register an independent lm_head parameter: {heads}"
    shared_down = [t for n, t in named.items() if ".shared_experts." in n and ("down" in n or "w2" in n or "out" in n)]
    assert shared_down and all(float(t.abs().max()) == 0.0 for t in shared_down), "shared expert output must be zero-init"
    logit = [t for n, t in named.items() if "logit_scale" in n]
    assert logit and all(t.dtype == torch.float32 and float(t.abs().max()) == 0.0 for t in logit), "logit scalar log = 0 at init (scale 1)"
