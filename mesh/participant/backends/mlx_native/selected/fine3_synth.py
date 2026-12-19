"""Synthetic random constructor for fine3_f7168_k10 on the MLX learner copy.

Builds an AppleHybrid instance (via __new__, like the original common-checkpoint
loader) from the census config in tree/integration/candidates.json: FP32 master
params in the learner's canonical names/shapes (enumerated from the compact-80B
GGUF the original loader reads), a resident pair48 ternary bank packed as MLX
2-bit QMM words (bank_words), rank-`rank` adapters with the learner's init
scales, and the census shared expert. No checkpoint or fleet I/O.
"""
import numpy as np
import os
import mlx.core as mx
from hybrid import AppleHybrid
from ternary import AppleExpertLayer, TernaryProjection
from bank_words import make_words

UP_ALPHA = 1 / 32   # ~1/sqrt(K*density) for K=2048 at pair48 density 1/2
DN_ALPHA = 1 / 64   # K=7168


def _param(rng, shape, std):
    return mx.array(rng.normal(0, std, size=shape).astype(np.float32))


def _ones(shape):
    return mx.ones(shape, mx.float32)


def _share_scale_planes(proj):
    # iter67 (re-price of iter34): the ternary scale/bias planes are
    # expert-invariant by construction (scalar alpha), yet stored dense
    # [E, N, K/64] = 3.61 GiB over the 44 frozen projections, and every
    # bucket scale gather reads distinct cold planes. Replace each dense
    # plane with one [N, K/64] plane broadcast over the expert axis
    # (expert stride 0, same full shape, bit-identical values).
    full = proj.scales.shape
    plane = full[1:]
    proj.scales = mx.broadcast_to(mx.full(plane, proj.alpha, mx.bfloat16), full)
    proj.biases = mx.broadcast_to(mx.full(plane, -proj.alpha, mx.bfloat16), full)


def _attach_transpose_bank(proj):
    # iter125: precompute this projection's packed transpose once at build
    # so its dgrad takes bounded_experts' gather_qmm transpose branch
    # instead of re-running transpose2(words[ids]) per bucket per step.
    # transpose2 is per-expert independent, so bank rows are bit-identical
    # to the per-bucket JIT transposes it replaces. Scale/bias planes use
    # the iter67 shared-plane form (scalar alpha, bit-identical values to
    # the TernaryProjection dense fill for transpose_words).
    from packing import transpose2
    tw = transpose2(proj.words)
    proj.transpose_words = tw
    full = (*tw.shape[:-1], tw.shape[-1] // 4)
    plane = full[1:]
    proj.transpose_scales = mx.broadcast_to(mx.full(plane, proj.alpha, mx.bfloat16), full)
    proj.transpose_biases = mx.broadcast_to(mx.full(plane, -proj.alpha, mx.bfloat16), full)
    proj.jit_transpose = False


def build_fine3(cfg, rank=32, *, gdn_backend="metal", jit_transpose=True,
                metal_routing=True, dequant_gemm=False, memory_guard=None):
    cfg = dict(cfg)
    cfg.setdefault("doc_tokens", 1024)
    model = AppleHybrid.__new__(AppleHybrid)
    model.c = cfg
    model.pattern = cfg["hybrid_override_pattern"]
    model.checkpoint = True
    model.gdn_backend = gdn_backend
    model.params, model.experts, model.beta = {}, {}, {}
    # Compact bucket dispatch (bounded_experts): the dense routes() plan pads
    # every expert to the hottest expert's count. At random init the router
    # is heavily skewed (iter8: mean 427 assignments/expert, max ~4,000), so
    # dense padded rows reached ~9x the 40,960 real assignments and the
    # per-layer transient alone spiked MLX peak to 106.6 GiB at ~48 GiB
    # active. Compact buckets bound padded rows to assignments + 63*active.
    # bounded_experts requires the Metal dispatch/combine + native QMM path;
    # the CPU smoke configuration (dequant_gemm) keeps the dense routes() plan.
    model.expert_buckets = bool(metal_routing and not dequant_gemm)
    model.expert_capacity_mode = "compact"
    # iter10: retain evaluated expert pre-activations/outputs from the staged
    # forward (saved_expert_layer/core) so the staged backward skips the
    # frozen QMM forward replay inside bounded_experts.bank_vjp. Requires the
    # bucket dispatch above (staged_backward enforces it); the CPU-smoke
    # configuration keeps the recompute path.
    model.save_expert_activations = model.expert_buckets
    # iter109: saved GDN scan states for the 12 R bodies
    # (gdn_saved_layer/gdn_saved_scan, ported from the source learner's
    # qualified macos27 candidates; bit-exact). Metal scan only; the
    # CPU-smoke configuration keeps the mx.vjp replay path.
    model.save_gdn_activations = bool(model.expert_buckets and gdn_backend == "metal")
    # E round 2 retains eight R bodies and all W/MSA bodies. The remaining
    # R bodies use B's saved scan. Full retention exceeded the 80 GiB pool.
    retain = model.expert_buckets and os.environ.get("MAC_STRUCTURAL_RETAIN") == "1"
    model.retained_mixers = "W*" if retain else ""
    model.retained_recurrent_layers = ()
    if retain:
        count = int(os.environ.get("MAC_STRUCTURAL_RETAIN_R_COUNT", "8"))
        if not 0 <= count <= 8:
            raise ValueError('Retention above eight R bodies refused: no headroom below 80 GiB')
        if os.environ.get("MAC_STRUCTURAL_STREAM_UP") != "1":
            raise ValueError('Retention requires streamed up transposes to fit memory budget')
        model.retained_recurrent_layers = tuple(i for i,k in enumerate(model.pattern) if k=='R')[:count]
    if os.environ.get('MAC_STRUCTURAL_R3_FUSED_R')=='1':
        if not model.expert_buckets or gdn_backend!='metal':
            raise ValueError('Experimental recurrent body requires the standard Metal driver')
        if any(os.environ.get(flag)!='1' for flag in ('MAC_STRUCTURAL_STREAM_UP',
                'MAC_STRUCTURAL_R3_COLUMN','MAC_STRUCTURAL_R3_FUSED_PREFIX')):
            raise ValueError('Fused recurrent body requires explicit column/prefix flags and streamed up transposes')
        spacing=int(os.environ.get('MAC_STRUCTURAL_R3_CHECKPOINT','8'))
        limits={8:5,16:6,32:7}
        count=int(os.environ.get('MAC_STRUCTURAL_R3_R_COUNT',str(limits.get(spacing,0))))
        if spacing not in limits or not 1<=count<=limits[spacing]:
            raise ValueError('Recurrent retention policy exceeds the conservative optimizer-state memory forecast')
        position=os.environ.get('MAC_STRUCTURAL_R3_R_POSITION','last')
        if position not in ('first','last'):raise ValueError('Recurrent position must be first or last')
        indices=tuple(i for i,k in enumerate(model.pattern) if k=='R')
        model.retained_recurrent_layers=indices[:count] if position=='first' else indices[-count:]
    model.streamed_up_transpose = (model.expert_buckets and
        os.environ.get("MAC_STRUCTURAL_STREAM_UP") == "1")
    # iter11: BAR (block-attention-residual) on the source learner's v6
    # native-order fused kernels (bar_fused_v6 + bar_fused_v4 pointwise
    # backward; byte-exact vs native hybrid.bar in the source's 40-case
    # component gate, ~1.3x on staged fwd+VJP at 4096x2048). Metal kernels
    # require the GPU configuration, so this follows the same gate as the
    # bucket dispatch; the CPU-smoke configuration keeps native BAR.
    # Fan-in above 9 sources (layers 41-43, head BAR) falls back to the
    # native expression inside bar_fused_v6.bar.
    # iter16: saved BAR statistics on the v7 kernels (bar_saved_stats +
    # bar_fused_v7, copied from the source learner; its reduced gate is
    # bit-exact and its full runs cut BAR backward 2.17 -> 1.35 s).
    # staged_backward captures the statistics in the forward for the
    # 2..9-source layers and calls the v7 backward directly; v6 stays
    # the fallback for layers 0/41-43 and the final head BAR.
    # iter17: the saved capture's denominator/radius/scores come from
    # the source learner's fused RMS/score kernel (bar_rms_scores;
    # bit-exact vs the iter16 statistic sequence at S2..9/T4096/D2048,
    # capture+VJP 1.21-1.31x in its component gate). SavedBAR/v7
    # backward unchanged.
    model.bar_backend = ("native-order-fused-v7-saved-rms-da" if model.expert_buckets
                         else "native")
    # iter13: 1024-row head chunks (head_configurable, copied byte-identical
    # from the source learner; staged_backward already dispatches on
    # model.head_chunk). At 64 rows the head VJP runs 64 chunks/step, each
    # paying a full [201216,2048] FP32 dw-accumulator read+write (1.65 GB)
    # on top of the GEMMs; 1024 rows cuts that to 4 chunks. The source's
    # head-chunk study (V=128384, cached64 1.283 s -> 1024 0.377 s) prices
    # this at ~3.4x on the head bucket; ours measured 2.17 s in iter11.
    # Numerics: dx/loss are chunk-invariant up to fp32 sum order, but the
    # bf16 dw round point moves from 64-row to 1024-row partials (source
    # gate: dw rel-L2 4e-4 vs cached64) -- a different, qualified recipe.
    # CPU-smoke keeps the 64-row staged_head path.
    model.head_chunk = 1024 if model.expert_buckets else 64

    d = cfg["d_model"]
    V = cfg["vocab_size"]
    nh, kv, hd = cfg["n_q_heads"], cfg["n_kv_heads"], cfg["head_dim"]
    mhd, mlat = cfg["msa_head_dim"], cfg["msa_kv_latent_dim"]
    gh, gd = cfg["gdn2_n_heads"], cfg["gdn2_head_dim"]
    E, f, z = cfg["n_routed_experts"], cfg["moe_intermediate_size"], cfg["moe_latent_dim"]
    sf = cfg.get("shared_expert_intermediate_size") or 4096

    rng = np.random.default_rng(1234)
    model.params["embed.weight"] = _param(rng, (V, d), d ** -0.5)
    model.params["final_norm.weight"] = _ones((d,))
    model.params["block_attn_res_head.norm.weight"] = _ones((d,))
    model.params["block_attn_res_head.proj.weight"] = _param(rng, (1, d), .02)
    mx.eval(model.params)

    mi = 0
    for i, kind in enumerate(model.pattern):
        if memory_guard is not None:
            memory_guard()
        p = {}
        p[f"block_attn_res.{i}.norm.weight"] = _ones((d,))
        p[f"block_attn_res.{i}.proj.weight"] = _param(rng, (1, d), .02)
        pre = f"layers.{i}."
        p[pre + "norm.weight"] = _ones((d,))
        if kind == "R":
            q = pre + "_fast_impl."
            for name in ("q", "k", "v"):
                p[q + name + "_proj.weight"] = _param(rng, (gh * gd, d), .02)
                taps = rng.normal(0, .01, size=(gh * gd, 1, 4)).astype(np.float32)
                taps[..., 3] += 1.0  # current-token tap; silu(conv) ~ silu(raw) at init
                p[q + name + "_conv1d.weight"] = mx.array(taps)
            p[q + "f_proj.0.weight"] = _param(rng, (gd, d), .02)
            p[q + "f_proj.1.weight"] = _param(rng, (gh * gd, gd), .01)
            p[q + "g_proj.0.weight"] = _param(rng, (gd, d), .02)
            p[q + "g_proj.1.weight"] = _param(rng, (gh * gd, gd), .01)
            p[q + "g_proj.1.bias"] = mx.zeros((gh * gd,), mx.float32)
            p[q + "b_proj.weight"] = _param(rng, (gh * gd, d), .02)
            p[q + "w_proj.weight"] = _param(rng, (gh * gd, d), .02)
            p[q + "o_proj.weight"] = _param(rng, (d, gh * gd), .02)
            p[q + "o_norm.weight"] = _ones((gd,))
            p[q + "dt_bias"] = mx.full((gh * gd,), -1.0, mx.float32)
            p[q + "A_log"] = mx.array(np.log(np.linspace(1, 4, gh)).astype(np.float32))
        elif kind == "W":
            p[pre + "q_proj.weight"] = _param(rng, (nh * hd, d), .02)
            p[pre + "k_proj.weight"] = _param(rng, (kv * hd, d), .02)
            p[pre + "v_proj.weight"] = _param(rng, (kv * hd, d), .02)
            p[pre + "o_proj.weight"] = _param(rng, (d, nh * hd), .02)
        elif kind == "*":
            p[pre + "q_proj.weight"] = _param(rng, (nh * mhd, d), .02)
            p[pre + "kv_down_proj.weight"] = _param(rng, (mlat, d), .02)
            p[pre + "kv_latent_norm.weight"] = _ones((mlat,))
            p[pre + "k_up_proj.weight"] = _param(rng, (kv * mhd, mlat), .02)
            p[pre + "v_up_proj.weight"] = _param(rng, (kv * mhd, mlat), .02)
            p[pre + "o_proj.weight"] = _param(rng, (d, nh * mhd), .02)
            p[pre + "index_q_down.weight"] = _param(rng, (mlat, d), .02)
            p[pre + "index_q_up.weight"] = _param(rng, (kv * mhd, mlat), .02)
            p[pre + "index_k_down.weight"] = _param(rng, (mlat, d), .02)
            p[pre + "index_k_up.weight"] = _param(rng, (mhd, mlat), .02)
        elif kind == "E":
            p[pre + "latent_down.weight"] = _param(rng, (z, d), .02)
            p[pre + "latent_up.weight"] = _param(rng, (d, z), .02)
            p[pre + "router.gate.weight"] = _param(rng, (E, z), .02)
            if cfg.get("n_shared_experts", 0):
                p[pre + "shared_up.weight"] = _param(rng, (sf, d), .02)
                p[pre + "shared_down.weight"] = _param(rng, (d, sf), .01)
            bank_rng = np.random.default_rng(900 + mi * E)
            up = TernaryProjection(np.concatenate(make_words(bank_rng, E, f, z)), UP_ALPHA)
            dn = TernaryProjection(np.concatenate(make_words(bank_rng, E, z, f)), DN_ALPHA)
            for proj in (up, dn):
                proj.jit_transpose = jit_transpose
                proj.dequant_gemm = dequant_gemm
                _share_scale_planes(proj)
                mx.eval(proj.arrays())
            if jit_transpose:
                # iter125: up projection only (dn stays JIT-transpose);
                # one bank is +7.2 GiB, both would breach the 85 GiB cap.
                if model.streamed_up_transpose:
                    up.streamed_transpose = True
                else:
                    _attach_transpose_bank(up)
                    mx.eval(up.arrays())
            adapter_rng = np.random.default_rng(5000 + mi)
            adapters = {name: mx.array(adapter_rng.normal(0, std, size=shape).astype(np.float32))
                        for name, shape, std in [
                            ("up_A", (E, rank, z), .01), ("up_B", (E, f, rank), .001),
                            ("dn_A", (E, rank, f), .01), ("dn_B", (E, z, rank), .001)]}
            p.update({f"{pre}experts.{name}": value for name, value in adapters.items()})
            layer = AppleExpertLayer(up, dn, adapters, metal_routing=metal_routing)
            layer.params = {}  # canonical masters live only in model.params
            model.experts[i] = layer
            model.beta[i] = mx.zeros((E,), mx.float32)
            mx.eval(model.beta[i])
            mi += 1
        else:
            raise ValueError(f"unknown pattern kind {kind!r}")
        model.params.update(p)
        mx.eval(p)
    return model
