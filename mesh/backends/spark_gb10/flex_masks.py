"""Exact causal-window BlockMask metadata without length-specialized programs."""
import torch
from torch.nn.attention.flex_attention import BlockMask


def sliding_window_mask(*, device, seq_len, window):
    """Construct the same eight tensors as create_block_mask, including tails.

    A tile is nonempty exactly when its query interval intersects the key
    interval extended by the causal window. It is full only when every pair
    is visible and neither interval includes the builder's padded tail.
    Stable true-first indices preserve the original kernel traversal order.
    No token or attention operand is padded, and no reduction is changed.
    """
    if seq_len < 1 or window < 1:
        raise ValueError('positive sequence and window required')
    block = 128
    tiles = (seq_len+block-1)//block
    partial, full = [], []
    for qi in range(tiles):
        qa, qb = qi*block, min((qi+1)*block, seq_len)-1
        partial_row, full_row = [], []
        for ki in range(tiles):
            ka, kb = ki*block, min((ki+1)*block, seq_len)-1
            any_visible = ka <= qb and kb > qa-window
            all_visible = (qa >= kb and ka > qb-window and
                           qb-qa == block-1 and kb-ka == block-1)
            partial_row.append(any_visible and not all_visible)
            full_row.append(all_visible)
        partial.append(partial_row)
        full.append(full_row)

    def ordered(rows):
        counts = torch.tensor([sum(row) for row in rows], dtype=torch.int32).view(1, 1, tiles)
        indices = torch.tensor([sorted(range(tiles), key=lambda k: not row[k]) for row in rows],
                               dtype=torch.int32).view(1, 1, tiles, tiles)
        return counts, indices

    def mask_mod(_batch, _head, q_idx, kv_idx):
        return (kv_idx <= q_idx) & (kv_idx > q_idx-window)

    pc, pi = ordered(partial)
    fc, fi = ordered(full)
    # Build the inverse fields through the same public constructor as PyTorch.
    return BlockMask.from_kv_blocks(pc, pi, fc, fi, BLOCK_SIZE=block,
        mask_mod=mask_mod, seq_lengths=(seq_len, seq_len)).to(device)


def warm_flex_shapes(model):
    """Compile the finite singleton/tail/full-block geometry classes once.

    Standalone zero tensors exercise forward and backward without touching
    parameters, optimizer state or RNG. Singleton and one-tile masks are
    separate symbolic-shape classes; later real documents can contain either.
    """
    from .graph.attention import _run_compiled_flex_attention, _flex_sliding_window_mask
    device=model.embed.weight.device
    geometries={(layer.n_q_heads,layer.n_kv_heads,layer.head_dim,int(layer.sliding_window_size))
                for layer in model.layers if getattr(layer,'sliding_window_size',None) is not None}
    lengths=(1,2,127,128,129,256,4096)
    devices=[int(device.index or 0)] if device.type=='cuda' else []
    with (torch.random.fork_rng(devices=devices), torch.enable_grad(),
          torch.autocast(device.type,dtype=torch.bfloat16,cache_enabled=False)):
        # FLA imports Transformers and registers its pytree output types.
        # Dynamo guards that registry's size: importing FLA at the first
        # document stage otherwise invalidates every signature warmed here.
        if any(getattr(layer,'backend',None)=='fla_kda_2t' for layer in model.layers):
            from .graph.eda_kernels import _load_chunk_kda
            _load_chunk_kda()
        if device.type=='cuda':
            from .graph.hybrid import RMSNorm
            # Cover equal-to-one and alignment classes of both the row
            # count and rows-per-program, including the final DW reduction.
            # These gains and gradients are independent of the real model.
            norm=RMSNorm(model.embed.weight.shape[-1]).to(device)
            for rows in (1,2,16,257,512,3841,4096):
                x=torch.zeros((1,rows,norm.weight.numel()),dtype=torch.float32,
                              device=device,requires_grad=True)
                y=norm(x)
                y.backward(torch.zeros_like(y))
                norm.zero_grad(set_to_none=True)
                del x,y
            del norm
        if device.type=='cuda':
            from .graph.attention import RoPE
            rope_geometries=set()
            for layer in model.layers:
                if getattr(layer,'rope',None) is None:
                    continue
                heads={layer.n_q_heads,layer.n_kv_heads}
                if hasattr(layer,'index_k_up'):
                    heads.add(1)
                rope_geometries.update((h,layer.head_dim) for h in heads)
            for heads,dim in sorted(rope_geometries):
                rope=RoPE(dim,max_seq_len=max(lengths)).to(device)
                for length in lengths:
                    source=torch.zeros((1,length,heads,dim),dtype=torch.bfloat16,
                                       device=device,requires_grad=True)
                    out=rope(source.transpose(1,2))
                    out.backward(torch.zeros_like(out))
                    del source,out
                del rope
        from .flex_policy import reference_reductions
        with reference_reductions():
            for hq,hkv,dim,window in sorted(geometries):
                for length in lengths:
                    q=torch.zeros((1,hq,length,dim),dtype=torch.bfloat16,device=device,requires_grad=True)
                    k=torch.zeros((1,hkv,length,dim),dtype=torch.bfloat16,device=device,requires_grad=True)
                    source=torch.zeros((1,length,hkv,dim),dtype=torch.bfloat16,device=device,requires_grad=True)
                    v=source.transpose(1,2)
                    mask=_flex_sliding_window_mask(device=device,seq_len=length,window=window)
                    out=_run_compiled_flex_attention(q,k,v,block_mask=mask,enable_gqa=True)
                    out.backward(torch.zeros_like(out))
                    del q,k,source,v,out
    if device.type=='cuda':
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
    return dict(geometries=len(geometries),lengths=lengths)
