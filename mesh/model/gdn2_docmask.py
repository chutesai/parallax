"""Runtime adapters for the unmodified GDN2/FLA varlen implementation.

Patches and document context are process globals: one training forward per
process at a time is assumed, including its backward or graph replay. The
trainer runs forwards on a single thread; overlapping forwards are unsupported.
"""
from __future__ import annotations

import functools
import inspect
import sys

_INSTALLED = False


def install_patches() -> None:
    """Rebind imports by identity; leave ordinary FLA calls untouched."""
    global _INSTALLED
    if _INSTALLED:
        return
    import fla.ops.utils.index as index
    from fla.modules.convolution import ShortConvolution
    from causal_conv1d import causal_conv1d_fn

    original = index.prepare_chunk_indices
    if not getattr(original, '_mesh_docmask', False):
        @functools.wraps(original)
        def provider(cu_seqlens, chunk_size, *args, **kwargs):
            chunks = getattr(cu_seqlens, '_mesh_chunk_indices', None)
            if chunks is not None:
                if chunk_size != 64:
                    raise RuntimeError('MESH_DOCMASK GDN2 requires chunk size 64')
                return chunks
            return original(cu_seqlens, chunk_size, *args, **kwargs)
        provider._mesh_docmask = True
        provider._mesh_original = original
    else:
        provider = original
        original = provider._mesh_original
    for name, module in list(sys.modules.items()):
        if module is not None and name.split('.')[0] in {'fla', 'lit_gpt'}:
            if vars(module).get('prepare_chunk_indices') is original:
                module.prepare_chunk_indices = provider

    forward = ShortConvolution.forward
    if getattr(forward, '_mesh_docmask', False):
        _INSTALLED = True
        return
    signature = inspect.signature(forward)

    @functools.wraps(forward)
    def conv(self, x, *args, **kwargs):
        bound = signature.bind(self, x, *args, **kwargs)
        cu = bound.arguments.get('cu_seqlens')
        seq_idx = getattr(cu, '_mesh_seq_idx', None)
        if seq_idx is None:
            return forward(self, x, *args, **kwargs)
        if (bound.arguments.get('cache') is not None
                or bound.arguments.get('output_final_state', False)
                or bound.arguments.get('mask') is not None
                or bound.arguments.get('residual') is not None):
            raise RuntimeError('MESH_DOCMASK GDN2 supports stateless unmasked short convolution')
        # causal_conv1d seq_idx requires int32 (B,T) and channel-last strides
        # for the (B,D,T) input. x is made contiguous before transposing.
        y = causal_conv1d_fn(x.contiguous().transpose(1, 2),
                            self.weight[:, 0, :], self.bias,
                            seq_idx=seq_idx, activation=self.activation)
        return y.transpose(1, 2), None
    conv._mesh_docmask = True
    ShortConvolution.forward = conv
    _INSTALLED = True
