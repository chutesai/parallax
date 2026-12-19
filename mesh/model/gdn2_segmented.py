"""Differentiable temporal segmentation of the GDN2 chunk kernel.

Production entrypoint for the long-context recipe (CONTEXT_ELONGATION.md
section 4, "GDN2 workspace lifetime and temporal segmentation"). The wrapped
kernel processes ``segment_tokens``-token segments under activation
checkpointing and carries the recurrent state between segments **with its
autograd history intact**: this is full backpropagation through time, not
truncated BPTT, and no sequence piece moves to another GPU.

Neither attention sequence lengths nor GDN2 document boundaries change. The
underlying kernel keeps its own 64-token WY chunks, so the segment length must
be a positive multiple of 64. The packed-document kernel family is preserved
(``cu_seqlens`` documents are segmented individually with their own incoming
state); packed mode requires batch 1; ``return_intermediate_states`` is
unsupported.

Installed by :func:`mesh.model.longctx.install` through
:func:`mesh.model.gdn2.install_segmentation`; never active unless the launch
configuration requests ``gdn_segment_tokens > 0``.
"""

from __future__ import annotations

import functools

import torch
from torch.utils.checkpoint import checkpoint

KERNEL_CHUNK_TOKENS = 64


def validate_segment_tokens(segment_tokens: int) -> int:
    segment_tokens = int(segment_tokens)
    if segment_tokens <= 0 or segment_tokens % KERNEL_CHUNK_TOKENS:
        raise ValueError(
            "GDN2 segment length must be a positive multiple of "
            f"{KERNEL_CHUNK_TOKENS}, got {segment_tokens}"
        )
    return segment_tokens


def segmented_gdn2(fn, segment_tokens: int, *, capture_policy=None, bind_policy=None):
    """Wrap ``fn`` (a ``chunk_gdn2``-compatible callable) with segmentation.

    ``capture_policy()`` is called once per forward and its value is handed to
    ``bind_policy(value)`` (a context manager) around every segment call,
    including the checkpoint REPLAY on the autograd thread. The GDN2 layer's
    forced-recompute policy is a contextvar set only around the forward call;
    without re-binding it the replay would ask the kernel for different saved
    intermediates than the forward did (CheckpointError)."""

    segment_tokens = validate_segment_tokens(segment_tokens)

    @functools.wraps(fn)
    def wrapped(q, k, v, g, b, w, **kwargs):
        if q.shape[1] <= segment_tokens:
            return fn(q, k, v, g, b, w, **kwargs)
        policy = capture_policy() if capture_policy is not None else None
        options = dict(kwargs)
        if options.get("return_intermediate_states", False):
            raise ValueError("Segmented GDN2 does not export intermediate states")
        cu = options.pop("cu_seqlens", None)
        cu_cpu = options.pop("cu_seqlens_cpu", None)
        initial = options.pop("initial_state", None)
        return_final = options.pop("output_final_state", False)
        if cu is None:
            bounds = [0, q.shape[1]]
        else:
            if q.shape[0] != 1:
                raise ValueError("Packed GDN2 requires batch size 1")
            bounds = (cu_cpu if cu_cpu is not None else cu.cpu()).tolist()
            if bounds[0] != 0 or bounds[-1] != q.shape[1] or any(
                a >= z for a, z in zip(bounds, bounds[1:])
            ):
                raise ValueError("Invalid packed GDN2 boundaries")
            if initial is not None and initial.shape[0] != len(bounds) - 1:
                raise ValueError("Initial state count differs from document count")

        def body(qs, ks, vs, gs, bs, ws, state):
            # Preserve the packed kernel family as well as document semantics;
            # forcing packed documents through the regular CUDA path changes
            # rounding relative to the original packed Triton implementation.
            packed_options = {}
            if cu is not None:
                local_cpu = torch.tensor([0, qs.shape[1]], dtype=cu.dtype)
                packed_options = dict(
                    cu_seqlens=local_cpu.to(qs.device), cu_seqlens_cpu=local_cpu
                )
            if bind_policy is None:
                return fn(
                    qs, ks, vs, gs, bs, ws,
                    initial_state=state, output_final_state=True,
                    **packed_options, **options,
                )
            with bind_policy(policy):
                return fn(
                    qs, ks, vs, gs, bs, ws,
                    initial_state=state, output_final_state=True,
                    **packed_options, **options,
                )

        outputs, finals = [], []
        for doc, (begin, end) in enumerate(zip(bounds, bounds[1:])):
            state = initial if cu is None else (
                None if initial is None else initial[doc:doc + 1]
            )
            for start in range(begin, end, segment_tokens):
                stop = min(start + segment_tokens, end)
                inputs = [x[:, start:stop] for x in (q, k, v, g, b, w)]
                if torch.is_grad_enabled():
                    out, state = checkpoint(body, *inputs, state, use_reentrant=False)
                else:
                    out, state = body(*inputs, state)
                # The carry stays attached: full BPTT, not TBPTT.
                outputs.append(out)
            finals.append(state)
        final = torch.cat(finals, dim=0) if return_final else None
        return torch.cat(outputs, dim=1), final

    wrapped._mesh_segment_tokens = segment_tokens  # type: ignore[attr-defined]
    wrapped._mesh_segmented_inner = fn  # type: ignore[attr-defined]
    return wrapped
