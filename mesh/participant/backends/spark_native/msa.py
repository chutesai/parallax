"""Deterministic inverse of the selected MSA top-k block map.

Qstat consumes block-major CSR rows with batch as the minor axis, local
query indices in increasing order, and one fixed-capacity slab per KV head.
The unused suffix is -1. No external MSA checkout or scheduling binary.
"""
def build_k2q_csr(q2k, cu_q, cu_k, block, *, total_k, max_seqlen_k,
                  max_seqlen_q, total_rows, qhead_per_kv, return_schedule=False):
    import torch
    from mesh.runtime.fleet_formats.tensors import require
    require(not return_schedule, 'only the packaged qstat path is selected')
    length = max_seqlen_q
    require(length == max_seqlen_k and length > 0 and total_k % length == 0,
            'fixed document geometry required')
    batch = total_k // length
    expected = torch.arange(0, total_k+1, length, device=q2k.device, dtype=torch.int32)
    require(torch.equal(cu_q, expected) and torch.equal(cu_k, expected), 'MSA offsets differ')
    blocks = (length+block-1)//block
    require(total_rows == blocks*batch and q2k.ndim == 3 and q2k.shape[1] == total_k,
            'MSA block map geometry differs')
    heads, _, topk = q2k.shape
    query = torch.arange(total_k, device=q2k.device).repeat_interleave(topk)
    block_ids = q2k.long().reshape(heads, -1)
    require(bool(((block_ids >= -1) & (block_ids < blocks)).all()), 'MSA block out of range')
    keys = block_ids*batch + (query//length)[None, :]
    keys = torch.where(block_ids >= 0, keys, total_rows)
    order = keys.argsort(dim=1, stable=True)
    sorted_keys = keys.gather(1, order)
    values = (query % length).expand(heads, -1).gather(1, order)
    values = torch.where(sorted_keys < total_rows, values, -1).to(torch.int32)
    counts = torch.zeros((heads, total_rows+1), device=q2k.device, dtype=torch.int32)
    counts.scatter_add_(1, keys, torch.ones_like(keys, dtype=torch.int32))
    row_ptr = torch.cat((counts.new_zeros((heads, 1)), counts[:, :total_rows].cumsum(1)), dim=1).int()
    return row_ptr.contiguous(), values.contiguous()
