import pytest
import torch

from mesh.model.attention import DeepSeekHCAAttentionLayer
from mesh.model.config import MeshModelConfig
from mesh.model.deepseek_v4_streamed import streamed_sparse_attention
from mesh.model.hybrid import MeshModel


def _deepseek_window_idxs(window_size: int, bsz: int, seqlen: int) -> torch.Tensor:
    base = torch.arange(seqlen).unsqueeze(1)
    matrix = (base - window_size + 1).clamp(0) + torch.arange(min(seqlen, window_size))
    matrix = torch.where(matrix > base, -1, matrix)
    return matrix.unsqueeze(0).expand(bsz, -1, -1)


def _deepseek_compress_idxs(
    ratio: int,
    bsz: int,
    seqlen: int,
    offset: int,
) -> torch.Tensor:
    matrix = torch.arange(seqlen // ratio).repeat(seqlen, 1)
    mask = matrix >= torch.arange(1, seqlen + 1).unsqueeze(1) // ratio
    matrix = torch.where(mask, -1, matrix + offset)
    return matrix.unsqueeze(0).expand(bsz, -1, -1)


def _reference_hca_forward(layer: DeepSeekHCAAttentionLayer, x: torch.Tensor) -> torch.Tensor:
    residual = x
    x = layer.norm(x)
    batch, seq_len, _ = x.shape
    positions = torch.arange(seq_len, device=x.device, dtype=torch.long)

    q = layer.q_up_proj(layer.q_norm(layer.q_down_proj(x))).view(
        batch,
        seq_len,
        layer.n_q_heads,
        layer.head_dim,
    )
    q = q * torch.rsqrt(q.float().square().mean(-1, keepdim=True) + layer.norm_eps)
    q = q.to(dtype=x.dtype)
    q = layer._apply_partial_rope(q.transpose(1, 2), positions).transpose(1, 2)

    raw_kv = layer.raw_kv_norm(layer.raw_kv_proj(x))
    raw_kv = layer._apply_partial_rope(raw_kv, positions)

    ratio = layer.compress_ratio
    n_blocks = seq_len // ratio
    if n_blocks:
        cutoff = n_blocks * ratio
        kv_comp = layer.compress_kv_proj(x[:, :cutoff]).view(
            batch,
            n_blocks,
            ratio,
            layer.head_dim,
        )
        score = (
            layer.compress_gate_proj(x[:, :cutoff])
            .float()
            .view(
                batch,
                n_blocks,
                ratio,
                layer.head_dim,
            )
        )
        score = score + layer.compress_ape.to(x.device).view(
            1,
            1,
            ratio,
            layer.head_dim,
        )
        comp_kv = (kv_comp.float() * score.softmax(dim=2)).sum(dim=2).to(x.dtype)
        comp_kv = layer.compress_norm(comp_kv)
        comp_pos = torch.arange(0, cutoff, ratio, device=x.device, dtype=torch.long)
        comp_kv = layer._apply_partial_rope(comp_kv, comp_pos)
    else:
        comp_kv = x.new_empty(batch, 0, layer.head_dim)

    kv = torch.cat([raw_kv, comp_kv], dim=1)
    win = _deepseek_window_idxs(layer.local_window_size, batch, seq_len).to(x.device)
    if comp_kv.size(1):
        comp = _deepseek_compress_idxs(ratio, batch, seq_len, seq_len).to(x.device)
        idxs = torch.cat([win, comp], dim=-1)
    else:
        idxs = win
    valid = idxs >= 0
    gather_idxs = idxs.clamp_min(0)
    gathered = kv[:, gather_idxs[0]].view(
        batch,
        seq_len,
        gather_idxs.size(-1),
        layer.head_dim,
    )
    scores = torch.einsum("bthd,btkd->bhtk", q, gathered)
    scores = scores * (layer.head_dim**-0.5)
    scores = scores.masked_fill(
        ~valid.view(batch, 1, seq_len, valid.size(-1)),
        torch.finfo(scores.dtype).min,
    )
    sink = layer.attn_sink.to(x.device, dtype=scores.dtype).view(
        1,
        layer.n_q_heads,
        1,
        1,
    )
    scores = torch.cat(
        [scores, sink.expand(batch, layer.n_q_heads, seq_len, 1)],
        dim=-1,
    )
    weights = scores.softmax(dim=-1)[..., :-1].to(x.dtype)
    attn_out = torch.einsum("bhtk,btkd->bhtd", weights, gathered)
    return layer._project_output(residual, positions, attn_out)


def _reference_csa_forward(layer: DeepSeekHCAAttentionLayer, x: torch.Tensor) -> torch.Tensor:
    residual = x
    x = layer.norm(x)
    batch, seq_len, _ = x.shape
    positions = torch.arange(seq_len, device=x.device, dtype=torch.long)

    q_residual = layer.q_norm(layer.q_down_proj(x))
    q = layer.q_up_proj(q_residual).view(
        batch,
        seq_len,
        layer.n_q_heads,
        layer.head_dim,
    )
    q = q * torch.rsqrt(q.float().square().mean(-1, keepdim=True) + layer.norm_eps)
    q = q.to(dtype=x.dtype)
    q = layer._apply_partial_rope(q.transpose(1, 2), positions).transpose(1, 2)

    raw_kv = layer.raw_kv_norm(layer.raw_kv_proj(x))
    raw_kv = layer._apply_partial_rope(raw_kv, positions)
    comp_kv, _ = layer._compress_csa(x)
    index_kv, _ = layer._compress_indexer(x)
    comp_topk, comp_valid = layer._csa_compressed_indices(x, q_residual, index_kv)
    local_idxs, local_valid = layer._batched_attention_indices(
        seq_len,
        0,
        batch,
        x.device,
    )
    if comp_topk.size(-1):
        comp_topk = comp_topk + seq_len
        comp_topk = comp_topk.masked_fill(~comp_valid, -1)
    idxs = torch.cat([local_idxs, comp_topk], dim=-1)
    valid = torch.cat([local_valid, comp_valid], dim=-1)
    kv = torch.cat([raw_kv, comp_kv], dim=1)
    gathered = kv[torch.arange(batch, device=x.device).view(batch, 1, 1), idxs.clamp_min(0)]
    scores = torch.einsum("bthd,btkd->bhtk", q, gathered)
    scores = scores * (layer.head_dim**-0.5)
    scores = scores.masked_fill(~valid.unsqueeze(1), torch.finfo(scores.dtype).min)
    sink = layer.attn_sink.to(x.device, dtype=scores.dtype).view(
        1,
        layer.n_q_heads,
        1,
        1,
    )
    scores = torch.cat(
        [scores, sink.expand(batch, layer.n_q_heads, seq_len, 1)],
        dim=-1,
    )
    weights = scores.softmax(dim=-1)[..., :-1].to(x.dtype)
    attn_out = torch.einsum("bhtk,btkd->bhtd", weights, gathered)
    return layer._project_output(residual, positions, attn_out)


def test_deepseek_hca_shape_and_backward() -> None:
    torch.manual_seed(0)
    layer = DeepSeekHCAAttentionLayer(
        d_model=16,
        n_q_heads=4,
        head_dim=4,
        compress_ratio=4,
        local_window_size=2,
        q_lora_rank=8,
        o_lora_rank=4,
        o_groups=2,
        rope_head_dim=4,
        max_seq_len=16,
    )
    x = torch.randn(2, 9, 16, requires_grad=True)

    y = layer(x)
    y.square().mean().backward()

    assert y.shape == x.shape
    assert x.grad is not None
    assert layer.compress_gate_proj.weight.grad is not None
    assert layer.wo_b.weight.grad is not None


def test_deepseek_hca_compressed_visibility_mask() -> None:
    layer = DeepSeekHCAAttentionLayer(
        d_model=16,
        n_q_heads=4,
        head_dim=4,
        compress_ratio=4,
        local_window_size=2,
        q_lora_rank=8,
        o_lora_rank=4,
        o_groups=2,
        rope_head_dim=4,
        max_seq_len=16,
    )

    mask = layer._attention_mask(seq_len=10, n_compressed=2, device=torch.device("cpu"))

    assert mask.shape == (10, 12)
    assert mask[0, 0]
    assert not mask[0, 1]
    assert mask[3, 10]  # first compressed block becomes visible at token 3.
    assert not mask[2, 10]
    assert mask[7, 11]  # second compressed block becomes visible at token 7.
    assert not mask[6, 11]


def test_deepseek_hca_indices_match_official_reference() -> None:
    layer = DeepSeekHCAAttentionLayer(
        d_model=16,
        n_q_heads=4,
        head_dim=4,
        compress_ratio=4,
        local_window_size=3,
        q_lora_rank=8,
        o_lora_rank=4,
        o_groups=2,
        rope_head_dim=4,
        max_seq_len=16,
    )

    idxs, valid = layer._attention_indices(seq_len=10, n_compressed=2, device=torch.device("cpu"))
    ours = idxs.masked_fill(~valid, -1)
    ref = torch.cat(
        [
            _deepseek_window_idxs(3, 1, 10).squeeze(0),
            _deepseek_compress_idxs(4, 1, 10, 10).squeeze(0),
        ],
        dim=-1,
    )

    torch.testing.assert_close(ours, ref)


def test_deepseek_hca_forward_matches_reference_equations() -> None:
    torch.manual_seed(3)
    layer = DeepSeekHCAAttentionLayer(
        d_model=16,
        n_q_heads=4,
        head_dim=4,
        compress_ratio=4,
        local_window_size=3,
        q_lora_rank=8,
        o_lora_rank=4,
        o_groups=2,
        rope_head_dim=4,
        max_seq_len=16,
        use_tilelang=False,
    )
    x = torch.randn(2, 10, 16)

    y = layer(x)
    ref = _reference_hca_forward(layer, x)

    torch.testing.assert_close(y, ref, atol=1e-6, rtol=1e-6)


def test_deepseek_hca_decode_cache_matches_prefill() -> None:
    torch.manual_seed(4)
    layer = DeepSeekHCAAttentionLayer(
        d_model=16,
        n_q_heads=4,
        head_dim=4,
        compress_ratio=4,
        local_window_size=3,
        q_lora_rank=8,
        o_lora_rank=4,
        o_groups=2,
        rope_head_dim=4,
        max_seq_len=16,
        use_tilelang=False,
    )
    x = torch.randn(2, 10, 16)

    prefill = layer(x)
    cache = layer.init_decode_cache()
    decoded = torch.cat(
        [layer.forward_step(x[:, i : i + 1], cache) for i in range(x.size(1))], dim=1
    )

    torch.testing.assert_close(decoded, prefill, atol=1e-5, rtol=1e-5)


def test_deepseek_csa_shape_backward_and_indexer() -> None:
    torch.manual_seed(7)
    layer = DeepSeekHCAAttentionLayer(
        d_model=16,
        n_q_heads=4,
        head_dim=4,
        compress_ratio=4,
        local_window_size=3,
        q_lora_rank=8,
        o_lora_rank=4,
        o_groups=2,
        rope_head_dim=4,
        max_seq_len=16,
        compression_type="csa",
        index_n_heads=3,
        index_head_dim=4,
        index_topk=2,
        use_tilelang=False,
    )
    x = torch.randn(2, 10, 16, requires_grad=True)

    y = layer(x)
    y.square().mean().backward()

    assert y.shape == x.shape
    assert x.grad is not None
    assert layer.compress_kv_proj.weight.grad is not None
    assert layer.compress_gate_proj.weight.grad is not None


def test_deepseek_csa_forward_matches_reference_equations() -> None:
    torch.manual_seed(8)
    layer = DeepSeekHCAAttentionLayer(
        d_model=16,
        n_q_heads=4,
        head_dim=4,
        compress_ratio=4,
        local_window_size=3,
        q_lora_rank=8,
        o_lora_rank=4,
        o_groups=2,
        rope_head_dim=4,
        max_seq_len=16,
        compression_type="csa",
        index_n_heads=3,
        index_head_dim=4,
        index_topk=2,
        use_tilelang=False,
    )
    x = torch.randn(2, 10, 16)

    y = layer(x)
    ref = _reference_csa_forward(layer, x)

    torch.testing.assert_close(y, ref, atol=1e-6, rtol=1e-6)


def test_deepseek_streamed_sparse_attention_matches_materialized_reference() -> None:
    torch.manual_seed(12)
    batch, seq_len, n_heads, head_dim, n_kv, topk = 2, 9, 4, 4, 13, 5
    q = torch.randn(batch, seq_len, n_heads, head_dim)
    kv = torch.randn(batch, n_kv, head_dim)
    sink = torch.randn(n_heads)
    idx = torch.randint(0, n_kv, (batch, seq_len, topk))
    idx[:, :, 0] = -1

    got = streamed_sparse_attention(
        q,
        kv,
        sink,
        idx,
        query_chunk_size=3,
    ).transpose(1, 2)

    valid = idx >= 0
    gathered = kv[torch.arange(batch).view(batch, 1, 1), idx.clamp_min(0)]
    scores = torch.einsum("bshd,bskd->bshk", q, gathered) * (head_dim**-0.5)
    scores = scores.masked_fill(~valid.unsqueeze(2), torch.finfo(scores.dtype).min)
    scores = torch.cat(
        [scores, sink.view(1, 1, n_heads, 1).expand(batch, seq_len, n_heads, 1)],
        dim=-1,
    )
    weights = scores.softmax(dim=-1)[..., :-1]
    ref = torch.einsum("bshk,bskd->bshd", weights, gathered)

    torch.testing.assert_close(got, ref)


def test_deepseek_csa_decode_cache_matches_prefill() -> None:
    torch.manual_seed(10)
    layer = DeepSeekHCAAttentionLayer(
        d_model=16,
        n_q_heads=4,
        head_dim=4,
        compress_ratio=4,
        local_window_size=3,
        q_lora_rank=8,
        o_lora_rank=4,
        o_groups=2,
        rope_head_dim=4,
        max_seq_len=16,
        compression_type="csa",
        index_n_heads=3,
        index_head_dim=4,
        index_topk=2,
        use_tilelang=False,
    )
    x = torch.randn(2, 10, 16)

    prefill = layer(x)
    cache = layer.init_decode_cache()
    decoded = torch.cat(
        [layer.forward_step(x[:, i : i + 1], cache) for i in range(x.size(1))], dim=1
    )

    torch.testing.assert_close(decoded, prefill, atol=1e-5, rtol=1e-5)


def test_deepseek_csa_indexer_respects_causality() -> None:
    torch.manual_seed(9)
    layer = DeepSeekHCAAttentionLayer(
        d_model=16,
        n_q_heads=4,
        head_dim=4,
        compress_ratio=4,
        local_window_size=3,
        q_lora_rank=8,
        o_lora_rank=4,
        o_groups=2,
        rope_head_dim=4,
        max_seq_len=16,
        compression_type="csa",
        index_n_heads=3,
        index_head_dim=4,
        index_topk=3,
        use_tilelang=False,
    )
    x = torch.randn(1, 10, 16)
    x_norm = layer.norm(x)
    q_residual = layer.q_norm(layer.q_down_proj(x_norm))
    index_kv, _ = layer._compress_indexer(x_norm)
    idxs, valid = layer._csa_compressed_indices(x_norm, q_residual, index_kv)
    thresholds = ((torch.arange(10) + 1) // 4).view(1, 10, 1)

    assert idxs.shape == (1, 10, 2)
    assert torch.all(idxs[valid] < thresholds.expand_as(idxs)[valid])
    assert not valid[0, 2].any()
    assert valid[0, 3, 0]


def test_deepseek_csa_chunked_indexer_matches_unchunked() -> None:
    torch.manual_seed(11)
    layer = DeepSeekHCAAttentionLayer(
        d_model=16,
        n_q_heads=4,
        head_dim=4,
        compress_ratio=2,
        local_window_size=3,
        q_lora_rank=8,
        o_lora_rank=4,
        o_groups=2,
        rope_head_dim=4,
        max_seq_len=16,
        compression_type="csa",
        index_n_heads=3,
        index_head_dim=4,
        index_topk=3,
        index_chunk_size=1024,
        use_tilelang=False,
    )
    x = torch.randn(1, 10, 16)
    x_norm = layer.norm(x)
    q_residual = layer.q_norm(layer.q_down_proj(x_norm))
    index_kv, _ = layer._compress_indexer(x_norm)

    layer.index_chunk_size = 1024
    idxs_full, valid_full = layer._csa_compressed_indices(x_norm, q_residual, index_kv)
    layer.index_chunk_size = 1
    idxs_chunked, valid_chunked = layer._csa_compressed_indices(x_norm, q_residual, index_kv)

    torch.testing.assert_close(valid_chunked, valid_full)
    for b in range(idxs_full.size(0)):
        for t in range(idxs_full.size(1)):
            full_set = sorted(idxs_full[b, t][valid_full[b, t]].tolist())
            chunked_set = sorted(idxs_chunked[b, t][valid_chunked[b, t]].tolist())
            assert chunked_set == full_set


def test_deepseek_hca_handles_packed_batches_per_document() -> None:
    layer = DeepSeekHCAAttentionLayer(
        d_model=16,
        n_q_heads=4,
        head_dim=4,
        compress_ratio=4,
        local_window_size=2,
        q_lora_rank=8,
        o_lora_rank=4,
        o_groups=2,
        rope_head_dim=4,
        max_seq_len=16,
    )
    x = torch.randn(1, 8, 16, requires_grad=True)

    y = layer(x, cu_seqlens=torch.tensor([0, 3, 8]), max_seqlen=5)
    y.sum().backward()

    assert y.shape == x.shape
    assert x.grad is not None


def test_deepseek_hca_rejects_external_masks() -> None:
    layer = DeepSeekHCAAttentionLayer(
        d_model=16,
        n_q_heads=4,
        head_dim=4,
        compress_ratio=4,
        local_window_size=2,
        q_lora_rank=8,
        o_lora_rank=4,
        o_groups=2,
        rope_head_dim=4,
        max_seq_len=16,
    )
    x = torch.randn(1, 8, 16)

    with pytest.raises(NotImplementedError):
        layer(x, attn_mask=torch.ones(1, 1, 8, 8, dtype=torch.bool))


def test_hybrid_factory_builds_hca_global_attention() -> None:
    cfg = MeshModelConfig(
        vocab_size=128,
        d_model=16,
        hybrid_override_pattern="*D",
        n_q_heads=4,
        n_kv_heads=1,
        head_dim=4,
        max_seq_len=16,
        dense_intermediate_size=32,
        global_attention_type="hca",
        hca_compress_ratio=4,
        hca_local_window_size=2,
        hca_q_lora_rank=8,
        hca_o_lora_rank=4,
        hca_o_groups=2,
        hca_rope_head_dim=4,
    )
    model = MeshModel(cfg)

    assert isinstance(model.layers[0], DeepSeekHCAAttentionLayer)
    y = model(torch.randint(0, cfg.vocab_size, (2, 8)))
    assert y.shape == (2, 8, cfg.vocab_size)


def test_hybrid_factory_builds_csa_global_attention() -> None:
    cfg = MeshModelConfig(
        vocab_size=128,
        d_model=16,
        hybrid_override_pattern="*D",
        n_q_heads=4,
        n_kv_heads=1,
        head_dim=4,
        max_seq_len=16,
        dense_intermediate_size=32,
        global_attention_type="csa",
        hca_local_window_size=2,
        hca_q_lora_rank=8,
        hca_o_lora_rank=4,
        hca_o_groups=2,
        hca_rope_head_dim=4,
        csa_compress_ratio=4,
        csa_index_n_heads=3,
        csa_index_head_dim=4,
        csa_index_topk=2,
    )
    model = MeshModel(cfg)

    assert isinstance(model.layers[0], DeepSeekHCAAttentionLayer)
    assert model.layers[0].compression_type == "csa"
    y = model(torch.randint(0, cfg.vocab_size, (2, 8)))
    assert y.shape == (2, 8, cfg.vocab_size)


def test_hybrid_factory_builds_mixed_csa_hca_global_schedule() -> None:
    cfg = MeshModelConfig(
        vocab_size=128,
        d_model=16,
        hybrid_override_pattern="*D*D*D",
        n_q_heads=4,
        n_kv_heads=1,
        head_dim=4,
        max_seq_len=16,
        dense_intermediate_size=32,
        global_attention_type="hca",
        global_attention_schedule="csa,hca",
        hca_local_window_size=2,
        hca_q_lora_rank=8,
        hca_o_lora_rank=4,
        hca_o_groups=2,
        hca_rope_head_dim=4,
        csa_compress_ratio=4,
        csa_index_n_heads=3,
        csa_index_head_dim=4,
        csa_index_topk=2,
    )
    model = MeshModel(cfg)

    assert isinstance(model.layers[0], DeepSeekHCAAttentionLayer)
    assert isinstance(model.layers[2], DeepSeekHCAAttentionLayer)
    assert isinstance(model.layers[4], DeepSeekHCAAttentionLayer)
    assert model.layers[0].compression_type == "csa"
    assert model.layers[2].compression_type == "hca"
    assert model.layers[4].compression_type == "csa"


def test_prod_hca_50_25_25_preset_ratio() -> None:
    cfg = MeshModelConfig.parallax_105b_gdn2_hca_50_25_25()

    assert cfg.hybrid_override_pattern.count("R") == 16
    assert cfg.hybrid_override_pattern.count("W") == 8
    assert cfg.hybrid_override_pattern.count("*") == 8
    assert cfg.global_attention_type == "hca"
    assert cfg.sliding_attention_type == "gqa"
    assert cfg.hca_compress_ratio == 128
    assert cfg.hca_local_window_size == 128
    assert cfg.count_params()["attention"] > 0
    assert cfg.use_block_attn_res
    assert not cfg.use_mhc
    assert cfg.mhc_init_mode == "deepseek"
