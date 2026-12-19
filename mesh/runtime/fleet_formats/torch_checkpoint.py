"""Shared bit-preserving chunk tree for local PyTorch checkpoint roots.

The original Spark marker and canonical tensor grammar are retained verbatim.
This is local integrity storage, never a fleet authorization or wire codec.
"""
from mesh.wire import ids
import math
from mesh.runtime.fleet_formats import tensors as F
from mesh.runtime.fleet_formats.torch_tensors import capture_tensor, materialize_tree

CHUNK = 8*1024*1024
REF = '__spark_checkpoint_tensor_v1__'

def _tree(value, put, *, chunk_bytes=CHUNK, encode_chunk=None, digest_chunk=None):
    import torch
    if encode_chunk is None:
        encode_chunk = F.pack
    if digest_chunk is None:
        digest_chunk = ids.sha256
    if isinstance(value, torch.Tensor):
        flat = value.detach().contiguous().reshape(-1)
        F.require(type(chunk_bytes) is int and chunk_bytes > 0, 'positive checkpoint chunk size required')
        per_chunk = max(1, chunk_bytes//value.element_size())
        chunks = []
        for start in range(0, flat.numel(), per_chunk):
            part = flat[start:start+per_chunk]
            spec = F.TensorSpec('chunk', str(part.dtype).removeprefix('torch.'), tuple(part.shape), ('element',))
            raw = encode_chunk(capture_tensor(part, source_spec=spec, expected_spec=spec))
            digest = digest_chunk(raw).hex()
            put(digest, raw)
            chunks.append(digest)
        return {REF: (str(value.dtype).removeprefix('torch.'), tuple(value.shape), tuple(chunks))}
    if isinstance(value, dict):
        F.require(REF not in value, 'reserved checkpoint marker collision')
        return {k: _tree(v, put, chunk_bytes=chunk_bytes, encode_chunk=encode_chunk, digest_chunk=digest_chunk)
                for k, v in value.items()}
    if type(value) in (list, tuple, set):
        return type(value)(_tree(v, put, chunk_bytes=chunk_bytes, encode_chunk=encode_chunk, digest_chunk=digest_chunk)
                           for v in value)
    return value


def _decode(value, bundle):
    import torch
    if type(value) is dict and set(value) == {REF}:
        dtype, shape, hashes = value[REF]
        result = torch.empty(shape, dtype=getattr(torch, dtype))
        offset = 0
        for digest in hashes:
            part = materialize_tree(F.unpack(bundle.get(digest)))
            F.require(part.dtype == result.dtype and part.ndim == 1 and offset+part.numel() <= result.numel(), 'checkpoint chunk layout differs')
            result.reshape(-1)[offset:offset+part.numel()].copy_(part)
            offset += part.numel()
        F.require(offset == math.prod(shape), 'checkpoint tensor length differs')
        return result
    if type(value) is dict: return {k: _decode(v, bundle) for k, v in value.items()}
    if type(value) in (list, tuple): return type(value)(_decode(v, bundle) for v in value)
    if type(value) is set: return {_decode(v, bundle) for v in value}
    return value


def _validate(value, bundle):
    if type(value) is dict and set(value) == {REF}:
        dtype, shape, chunks = value[REF]
        F.require(type(dtype) is str and type(shape) is tuple and all(type(n) is int and n >= 0 for n in shape), 'checkpoint tensor shape differs')
        count = 0
        for digest in chunks:
            part = F.unpack(bundle.get(digest))
            F.require(type(part) is F.TensorBytes and part.dtype == dtype and len(part.shape) == 1,
                      'checkpoint chunk schema differs')
            count += part.shape[0]
        F.require(count == math.prod(shape), 'checkpoint chunk inventory differs')
    elif type(value) is dict:
        for item in value.values(): _validate(item, bundle)
    elif type(value) in (tuple, list, set):
        for item in value: _validate(item, bundle)

