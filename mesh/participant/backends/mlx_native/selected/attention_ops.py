"""Bounded-memory SDPA training wrapper for the Apple bring-up.

Checkpoint each query tile separately so MLX's generic attention VJP cannot
retain a [32,4096,4096] dense score-gradient tensor. SWA additionally slices the
key range. MSA uses the exact sparse mask but still performs masked dense work;
a genuinely block-sparse Metal backward remains a performance optimization.
"""
import mlx.core as mx


def bounded_sdpa(q,k,v,mask,scale,query_chunk=128,window=None):
    # iter161: the sole caller (hybrid.attention) passes causal masks on
    # both paths, so keys >= end are masked for every query in
    # [start,end). Slice them off instead of scoring them; MSA
    # (window=None) previously scored the full key axis in every tile.
    pieces=[]
    for start in range(0,q.shape[-2],query_chunk):
        end=min(q.shape[-2],start+query_chunk)
        first=max(0,start-window+1) if window is not None else 0
        last=end
        local_mask=mask[...,start:end,first:last]
        def tile(q,k,v,_mask=local_mask):
            return mx.fast.scaled_dot_product_attention(q,k,v,scale=scale,mask=_mask)
        pieces.append(mx.checkpoint(tile)(q[...,start:end,:],k[...,first:last,:],v[...,first:last,:]))
    return mx.concatenate(pieces,axis=-2)
