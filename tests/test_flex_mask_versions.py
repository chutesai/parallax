"""Eager FlexAttention mask reads must never mutate autograd-saved tensors.

Regression lock for the fleet-killing in-place bug (2026-08-17): FlexAttention's
backward saves the BlockMask's int tensors, and the shared "live" mask used for
CUDA-graph replay is retargeted with ``copy_`` — bumping tensor versions. When
eager callers were routed through that retargeting path, every W-layer call
bumped the shared buffers, so with >=2 sliding-window layers the earlier
layer's backward died with "modified by an inplace operation ... IntTensor
[1, 1, N]] is at version V; expected V-1". Compiled frames only dodged it until
ReLoRA restart/rewarm guard churn exceeded the dynamo recompile limit and fell
back to eager (arms aa9e/aa9f/aab0 died at ~step 119).

The contract locked here: ``flex_live_window_mask`` in eager returns the
immutable per-(seq_len, window) cached mask, and retargeting the live mask
never touches those cached masks.
"""

import pytest
import torch

from mesh.model import attention as attention_mod

pytestmark = pytest.mark.skipif(
    not attention_mod.HAS_FLEX_ATTENTION, reason="FlexAttention unavailable"
)

_SEQ = 256


def _mask_versions(mask) -> list[int]:
    return [
        int(t._version)
        for t in (mask.kv_num_blocks, mask.kv_indices)
        if torch.is_tensor(t)
    ]


def test_eager_reads_are_immutable_and_cached() -> None:
    device = torch.device("cpu")
    short = attention_mod.flex_live_window_mask(
        device=device, seq_len=_SEQ, window=128
    )
    versions = _mask_versions(short)

    wide = attention_mod.flex_live_window_mask(
        device=device, seq_len=_SEQ, window=_SEQ
    )
    again = attention_mod.flex_live_window_mask(
        device=device, seq_len=_SEQ, window=128
    )

    assert wide is not short
    assert again is short
    assert _mask_versions(short) == versions


def test_live_retarget_never_touches_eager_masks() -> None:
    device = torch.device("cpu")
    eager_mask = attention_mod.flex_live_window_mask(
        device=device, seq_len=_SEQ, window=128
    )
    versions = _mask_versions(eager_mask)

    live = attention_mod.flex_dynamic_window_mask(
        device=device, seq_len=_SEQ, window=_SEQ
    )
    attention_mod.flex_dynamic_window_mask(device=device, seq_len=_SEQ, window=128)

    assert live is not eager_mask
    assert _mask_versions(eager_mask) == versions


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="FlexAttention backward needs CUDA"
)
def test_two_layer_backward_survives_window_flip() -> None:
    from torch.nn.attention.flex_attention import flex_attention

    device = torch.device("cuda")
    shape = (1, 2, _SEQ, 16)
    q1, k1, v1 = (
        torch.randn(shape, device=device, requires_grad=True) for _ in range(3)
    )
    q2, k2, v2 = (
        torch.randn(shape, device=device, requires_grad=True) for _ in range(3)
    )

    mask_a = attention_mod.flex_live_window_mask(
        device=device, seq_len=_SEQ, window=128
    )
    out1 = flex_attention(q1, k1, v1, block_mask=mask_a)
    mask_b = attention_mod.flex_live_window_mask(
        device=device, seq_len=_SEQ, window=_SEQ
    )
    out2 = flex_attention(q2, k2, v2, block_mask=mask_b)

    # Pre-fix, mask_b's retarget bumped mask_a's saved int tensors and this
    # backward raised the in-place-modification RuntimeError.
    (out1.sum() + out2.sum()).backward()
    assert q1.grad is not None and q2.grad is not None
