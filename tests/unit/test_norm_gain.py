"""fp32 RMSNorm gains (MESH_NORM_GAIN_FP32, mesh/model/norm_gain.py, WP K).

* Off (default): every gain is constructed in the ambient default dtype
  (bf16 under the trainer's window) and the forward is the historical one --
  no cast, no extra op (the live tree stays byte-identical).
* On: hybrid.RMSNorm / gdn2._RMSNorm / BlockAttnRes.norm gains are fp32
  parameters, the forward casts them to the activation dtype, the outputs
  equal the bf16-gain outputs bit for bit while the values are
  bf16-representable, and in-place AdamW at lr 4.5e-4 moves them.
* The no-decay switch follows the fp32 switch and selects exactly the 1-D
  ``*norm.weight`` vectors; the MoE surrogate buffers keep the construction
  dtype; export-init accepts a bf16-declared gain into the fp32 parameter
  (lossless widening) and still refuses every other dtype difference.
"""
from __future__ import annotations

import pytest
import torch
from torch import nn

from mesh.model import norm_gain
from mesh.model.block_attn_res import BlockAttnRes
from mesh.model.gdn2 import _RMSNorm
from mesh.model.hybrid import RMSNorm


def _under_bf16(build):
    prev = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    try:
        return build()
    finally:
        torch.set_default_dtype(prev)


@pytest.mark.parametrize("cls", [RMSNorm, _RMSNorm])
def test_flag_off_is_the_ambient_dtype_and_flag_on_is_fp32(monkeypatch, cls):
    monkeypatch.delenv(norm_gain.NORM_GAIN_FP32_ENV, raising=False)
    off = _under_bf16(lambda: cls(16))
    assert off.weight.dtype == torch.bfloat16
    assert cls(16).weight.dtype == torch.float32          # ambient fp32 outside the window
    monkeypatch.setenv(norm_gain.NORM_GAIN_FP32_ENV, "1")
    on = _under_bf16(lambda: cls(16))
    assert on.weight.dtype == torch.float32
    assert torch.equal(on.weight.detach(), torch.ones(16))
    x = torch.randn(3, 16, dtype=torch.bfloat16)
    assert torch.equal(on(x), off(x))                      # bit-identical while bf16-representable
    assert on(x).dtype == torch.bfloat16
    with torch.no_grad():
        on.weight.add_(4.5e-4)                             # a sub-ulp change: visible in fp32 ...
        off.weight.add_(4.5e-4)                            # ... rounded away in bf16
    assert torch.equal(on.weight.detach(), torch.full((16,), 1.00045))
    assert torch.equal(off.weight.detach().float(), torch.ones(16))
    assert torch.equal(on(x), off(x))                      # the cast forward still uses bf16(gain)


def test_gain_for_is_a_no_op_when_dtypes_agree():
    w = torch.ones(4, dtype=torch.bfloat16)
    assert norm_gain.gain_for(w, torch.bfloat16) is w
    assert norm_gain.gain_for(torch.ones(4), torch.bfloat16).dtype == torch.bfloat16


def test_block_attn_res_fp32_gain_forward_matches_bf16_gain(monkeypatch):
    monkeypatch.delenv(norm_gain.NORM_GAIN_FP32_ENV, raising=False)
    torch.manual_seed(3)
    off = _under_bf16(lambda: BlockAttnRes(32))
    monkeypatch.setenv(norm_gain.NORM_GAIN_FP32_ENV, "1")
    on = _under_bf16(lambda: BlockAttnRes(32))
    assert on.norm.weight.dtype == torch.float32 and off.norm.weight.dtype == torch.bfloat16
    with torch.no_grad():
        off.proj.weight.normal_(0.0, 0.15)
        on.proj.weight.copy_(off.proj.weight)
        gains = torch.empty(32).uniform_(0.75, 1.25).to(torch.bfloat16)
        off.norm.weight.copy_(gains)
        on.norm.weight.copy_(gains.float())
    sources = [torch.randn(2, 5, 32, dtype=torch.bfloat16) for _ in range(3)]
    assert torch.equal(on(sources), off(sources))
    a = on.attend_stats(sources)
    b = off.attend_stats(sources)
    assert all(torch.equal(x, y) for x, y in zip(a, b))
    w, m, d = BlockAttnRes.batched_inter_stats([on, on], sources)
    w2, m2, d2 = BlockAttnRes.batched_inter_stats([off, off], sources)
    torch.testing.assert_close(w, w2)
    torch.testing.assert_close(m, m2)
    torch.testing.assert_close(d, d2)


def test_fp32_gain_moves_under_in_place_adamw_and_bf16_gain_does_not(monkeypatch):
    monkeypatch.delenv(norm_gain.NORM_GAIN_FP32_ENV, raising=False)
    off = _under_bf16(lambda: RMSNorm(8))
    monkeypatch.setenv(norm_gain.NORM_GAIN_FP32_ENV, "1")
    on = _under_bf16(lambda: RMSNorm(8))
    x = torch.randn(16, 8, dtype=torch.bfloat16)
    opts = [torch.optim.AdamW(m.parameters(), lr=4.5e-4, weight_decay=0.0) for m in (off, on)]
    for _ in range(24):
        for m, o in zip((off, on), opts):
            o.zero_grad()
            m(x).float().pow(2).mean().backward()
            o.step()
    assert torch.equal(off.weight.detach().float(), torch.ones(8))          # the defect
    assert not torch.equal(on.weight.detach(), torch.ones(8))                # the fix
    assert (on.weight.detach() - 1.0).abs().max() < 24 * 4.5e-4 * 1.01


class _Toy(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.embed = nn.Embedding(8, 4)
        self.layers = nn.ModuleList([nn.ModuleDict({"norm": RMSNorm(4), "kv_latent_norm": RMSNorm(4)})])
        self.block_attn_res = nn.ModuleList([BlockAttnRes(4)])
        self.final_norm = RMSNorm(4)
        self.lin = nn.Linear(4, 4)
        self.dt_bias = nn.Parameter(torch.zeros(4))


def test_no_decay_ids_follow_the_switches_and_select_gains_plus_embedding(monkeypatch):
    for key in (norm_gain.NORM_GAIN_FP32_ENV, norm_gain.NO_DECAY_NORM_GAINS_ENV, norm_gain.NO_DECAY_UNFROZEN_ENV, norm_gain.ADAM_FP32_MASTER_ENV):
        monkeypatch.delenv(key, raising=False)
    model = _Toy()
    gains = {"layers.0.norm.weight", "layers.0.kv_latent_norm.weight", "block_attn_res.0.norm.weight", "final_norm.weight"}
    unfrozen = gains | {"embed.weight"}

    def selected():
        ids = norm_gain.norm_gain_no_decay_ids(model.named_parameters())
        return {n for n, p in model.named_parameters() if id(p) in ids}

    assert selected() == set()                                                # both fix switches off
    monkeypatch.setenv(norm_gain.NORM_GAIN_FP32_ENV, "1")
    assert selected() == unfrozen                                             # follows the gain switch ...
    monkeypatch.delenv(norm_gain.NORM_GAIN_FP32_ENV)
    monkeypatch.setenv(norm_gain.ADAM_FP32_MASTER_ENV, "1")
    assert selected() == unfrozen                                             # ... and the master switch
    monkeypatch.setenv(norm_gain.NO_DECAY_UNFROZEN_ENV, "0")                 # explicit override wins
    assert selected() == set()
    monkeypatch.delenv(norm_gain.NO_DECAY_UNFROZEN_ENV)
    monkeypatch.setenv(norm_gain.NO_DECAY_NORM_GAINS_ENV, "0")               # legacy alias, same switch
    assert selected() == set()
    monkeypatch.delenv(norm_gain.ADAM_FP32_MASTER_ENV)
    monkeypatch.setenv(norm_gain.NO_DECAY_NORM_GAINS_ENV, "1")
    assert selected() == unfrozen
    # never a matrix other than the token embedding, never a GDN2 scalar / projection
    assert "lin.weight" not in selected() and "lin.bias" not in selected() and "dt_bias" not in selected()
    assert norm_gain.is_token_embedding_name("embed.weight") and not norm_gain.is_token_embedding_name("lm_head.weight")
    assert norm_gain.is_norm_gain_name("layers.2._fast_impl.o_norm.weight")
    assert norm_gain.is_norm_gain_name("block_attn_res_head.norm.weight")
    assert not norm_gain.is_norm_gain_name("block_attn_res.0.proj.weight")
    assert not norm_gain.is_norm_gain_name("layers.2._fast_impl.dt_bias")


def test_moe_surrogate_buffers_keep_the_construction_dtype(monkeypatch):
    monkeypatch.setenv(norm_gain.NORM_GAIN_FP32_ENV, "1")
    import inspect

    from mesh.model import moe

    src = inspect.getsource(moe)
    assert "_dtype = torch.get_default_dtype()" in src and "_dtype = self.norm.weight.dtype" not in src


def test_export_init_widening_accepts_bf16_gain_spec_only():
    from mesh.runtime.export_init import ExportInitError

    # the exact predicate apply_to_model uses (kept next to the ABI check)
    def check(name, target_dtype, spec_dtype, shape_ok=True):
        from mesh.model.norm_gain import is_norm_gain_name

        widening = shape_ok and target_dtype == "torch.float32" and spec_dtype == "torch.bfloat16" and is_norm_gain_name(name)
        if not widening:
            raise ExportInitError("abi")

    check("layers.3.norm.weight", "torch.float32", "torch.bfloat16")
    check("final_norm.weight", "torch.float32", "torch.bfloat16")
    with pytest.raises(ExportInitError):
        check("layers.3.norm.weight", "torch.bfloat16", "torch.float32")   # narrowing: refused
    with pytest.raises(ExportInitError):
        check("layers.3.q_proj.weight", "torch.float32", "torch.bfloat16")  # not a gain: refused
    with pytest.raises(ExportInitError):
        check("layers.3.norm.weight", "torch.float32", "torch.bfloat16", shape_ok=False)
