"""ops/experiments/hashab: the half-depth A/B preset ``parallax_trackh_half_hashab`` (mesh/model/config.py).

The preset is the sealed next-run shape (``parallax_trackh_8b_1b_gemmsat_v2``: d_model 1152, latent 384, 128
experts top-12 + 1 shared, tied head, fp32 router) with every other (mixer, MoE) PAIR of the 64-layer pattern
kept: 32 layers, 9 GDN2 / 4 SWA / 3 MSA mixers on the even layers, 16 MoE layers on the odd ones, layer 0 = the
original GDN2 layer 0. Nothing else may differ from the sealed preset."""
from __future__ import annotations

import pathlib
import sys
from dataclasses import asdict, replace

import pytest
import torch

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO_ROOT))

from mesh.model.config import MeshModelConfig  # noqa: E402
from mesh.model.hybrid import MeshModel  # noqa: E402

FULL = "REREWERE*EREWERERE*EWEREREWE*EREREWERE*EREWERERE*EWEREREWE*ERERE"
HALF = "REWE*EWEREWERE*ERERERERE*EREWERE"


def test_half_pattern_is_every_other_pair_of_the_sealed_pattern():
    full = MeshModelConfig.parallax_trackh_8b_1b_gemmsat_v2()
    half = MeshModelConfig.parallax_trackh_half_hashab()
    assert full.hybrid_override_pattern == FULL and full.n_layers == 64
    assert half.hybrid_override_pattern == HALF and half.n_layers == 32
    pairs = [FULL[i:i + 2] for i in range(0, 64, 2)]
    assert "".join(pairs[0::2]) == HALF
    # the layer-pattern counts and the MoE-on-odd-layers rule
    assert (half.n_gdn2_layers, half.n_sliding_attention_layers, half.n_global_attention_layers) == (9, 4, 3)
    assert (full.n_gdn2_layers, full.n_sliding_attention_layers, full.n_global_attention_layers) == (18, 8, 6)
    assert half.n_moe_layers == 16 and full.n_moe_layers == 32
    assert all(HALF[i] == "E" for i in range(1, 32, 2)) and all(HALF[i] != "E" for i in range(0, 32, 2))
    assert HALF[0] == "R" == FULL[0]          # layer 0 stays the first GDN2 block
    assert half.n_mamba_layers == 0 and half.n_dense_ffn_layers == 0


def test_every_other_field_equals_the_sealed_preset():
    full = asdict(MeshModelConfig.parallax_trackh_8b_1b_gemmsat_v2())
    half = asdict(MeshModelConfig.parallax_trackh_half_hashab())
    diff = {k for k in full if full[k] != half[k]}
    assert diff == {"hybrid_override_pattern"}
    h = MeshModelConfig.parallax_trackh_half_hashab()
    assert (h.d_model, h.moe_latent_dim, h.moe_intermediate_size) == (1152, 384, 2304)
    assert (h.n_routed_experts, h.num_experts_per_tok, h.n_shared_experts) == (128, 12, 1)
    assert h.tie_word_embeddings and h.logit_scale_learnable and h.final_norm_unit_gain
    assert h.moe_router_fp32 and h.moe_router_load_balancing == "adaptive_bias"
    assert h.moe_router_selection_mode == "global_topk"     # the router mode is an argv choice per arm, not a preset field
    assert h.global_attention_type == "msa" and h.sliding_attention_type == "gqa"
    assert h.vocab_size == 128384 and h.expert_ternary


def test_param_counts_are_the_half_stack():
    full = MeshModelConfig.parallax_trackh_8b_1b_gemmsat_v2().count_params()
    half = MeshModelConfig.parallax_trackh_half_hashab().count_params()
    assert half["moe_routed"] * 2 == full["moe_routed"]
    assert half["moe_shared"] * 2 == full["moe_shared"]
    assert half["gdn2"] * 2 == full["gdn2"] and half["attention"] * 2 == full["attention"]
    assert half["embed"] == full["embed"] and half["lm_head"] == 0 and half["head_scalar"] == 1
    # Fast GDN2 layer is 8,569,865 (was 1,161 short: wrapper pre-norm 1,152,
    # g_proj bias 1,152, A_log 9 instead of key_dim 1,152). Half has 9 of them.
    assert half["total"] == 3_982_496_082 and half["active"] == 698_356_050
    assert full["total"] == 7_817_090_339 and full["active"] == 1_248_810_275


def test_preset_builds_on_cpu_at_tiny_vocab_and_matches_the_census():
    """The exact preset (all widths, all 32 layers) at a tiny vocab on the meta device -- the real construction
    code, no weights materialised -- and its parameter census against count_params(reference)."""
    cfg = replace(MeshModelConfig.parallax_trackh_half_hashab(), vocab_size=256, max_seq_len=64)
    old = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    try:
        with torch.device("meta"):
            model = MeshModel(cfg)
    finally:
        torch.set_default_dtype(old)
    assert len(model.layers) == 32
    census = sum(p.numel() for p in model.parameters())
    est = cfg.count_params(gdn2_backend="reference")
    assert est["total"] == census
    routed = sum(p.numel() for n, p in model.named_parameters() if ".experts." in n and ".shared_experts." not in n)
    assert routed == 16 * 128 * 2 * 384 * 2304


@pytest.mark.parametrize("seed", [0])
def test_half_pattern_forward_on_cpu(seed):
    """A real CPU instantiation + forward of the half pattern at reduced widths (same 32-layer pattern, same layer
    kinds, small d_model / expert bank): the layer stack itself runs, including the shared expert and tied head."""
    base = MeshModelConfig.parallax_trackh_half_hashab()
    cfg = replace(
        base, d_model=64, vocab_size=256, max_seq_len=64, n_q_heads=4, n_kv_heads=2, head_dim=16,
        gdn2_n_heads=2, gdn2_head_dim=32, n_routed_experts=8, num_experts_per_tok=2, moe_latent_dim=16,
        moe_intermediate_size=32, msa_index_warmup_steps=10_000, mla_kv_latent_dim=None, global_attention_type="gqa",
        sliding_window_size=16,
    )
    assert cfg.hybrid_override_pattern == HALF
    torch.manual_seed(seed)
    model = MeshModel(cfg).eval()
    assert len(model.layers) == 32 and model.lm_head.weight is model.embed.weight
    g = torch.Generator().manual_seed(seed + 1)
    ids = torch.randint(0, cfg.vocab_size, (2, 16), generator=g)
    with torch.no_grad():
        out = model(ids)
    assert out.shape == (2, 16, cfg.vocab_size) and torch.isfinite(out.float()).all()
