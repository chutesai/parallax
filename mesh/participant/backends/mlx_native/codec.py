"""Main factor-row layout and FHE codec, bounded to one real expert row.

Only codec byte production lives here. Supervisor owns assignment proofs,
provenance/signature, freeze, immutable retry identity and EF settlement.
"""
from dataclasses import dataclass
from mesh.runtime.fleet_formats.tensors import TensorBytes, require
from .frozen import FACTORS


@dataclass(frozen=True)
class CanonicalExpert:
    identity: object
    checksum: str
    codes: dict
    pair8: dict
    scales: TensorBytes
    factors: dict
    carry: TensorBytes


def canonical_expert(capture, layout):
    """Map named ExpertCapture to fixed projection roles with explicit axes."""
    from .state import ExpertCapture, ExpertLayout
    require(type(capture) is ExpertCapture and type(layout) is ExpertLayout and
            capture.identity == layout.identity and capture.checksum == layout.checksum,
            'capture receiver identity differs')
    for n, axes in ((layout.up, ('output', 'input')), (layout.down, ('output', 'input')),
                    (layout.up_a, ('rank', 'input')), (layout.up_b, ('output', 'rank')),
                    (layout.down_a, ('rank', 'input')), (layout.down_b, ('output', 'rank'))):
        require(capture.specs[n].axes == axes, 'canonical capture axes differ')
    return CanonicalExpert(capture.identity, capture.checksum,
        {'up': capture.codes[layout.up], 'down': capture.codes[layout.down]},
        {'up': capture.pair8[layout.up], 'down': capture.pair8[layout.down]}, capture.scales,
        dict(zip(FACTORS, (capture.factors[n] for n in layout.factors), strict=True)), capture.carry)


def pair8_bytes(codes, *, chunk_codes=1 << 19):
    """Bound main packer's int64 scratch while preserving its exact bitstream.

    Every non-final chunk is 64-code aligned (8 groups * 9 bits = 9 bytes),
    so no intermediate padding is introduced. This calls the current codec;
    it does not implement a second encoder.
    """
    import torch
    from mesh.runtime.fleet_owner import pair8_pack
    require(type(codes) is bytes and len(codes) % 8 == 0, 'pair8 logical bytes must be group aligned')
    require(type(chunk_codes) is int and chunk_codes > 0 and chunk_codes % 64 == 0,
            'pair8 staging must be 64-code aligned')
    result = []
    for start in range(0, len(codes), chunk_codes):
        chunk = codes[start:start+chunk_codes]
        a = torch.frombuffer(bytearray(chunk), dtype=torch.int8)
        require(bool(((a == -1) | (a == 0) | (a == 1)).all()), 'pair8 code alphabet differs')
        result.append(pair8_pack(chunk))
    payload = b''.join(result)
    require(len(payload) == (len(codes)//8*9+7)//8, 'pair8 staged length differs')
    return payload


def factor_row(factors, *, rank=32, width=2048, hidden=7168):
    import torch
    shapes = ((rank, width), (hidden, rank), (rank, hidden), (width, rank))
    require(type(factors) is dict and set(factors) == set(FACTORS), 'factor namespace differs')
    values = []
    for n, shape in zip(FACTORS, shapes, strict=True):
        t = factors[n]
        require(type(t) is TensorBytes and t.dtype in ('float32', 'bfloat16') and t.shape == shape,
                'factor axes/shape/dtype differ: ' + n)
        dtype = torch.float32 if t.dtype == 'float32' else torch.bfloat16
        values.append(torch.frombuffer(bytearray(t.data), dtype=dtype).reshape(-1))
    # Main FederatedReLoRALayerRuntime.parameters and pack_factor_rows order:
    # up A, up B, down A, down B. No B transpose and no factor product.
    return torch.cat(values).contiguous()


def split_factor_row(row, *, rank=32, width=2048, hidden=7168):
    import torch
    shapes = ((rank, width), (hidden, rank), (rank, hidden), (width, rank))
    require(row.ndim == 1 and row.numel() == 2*rank*(width+hidden) and
            row.dtype in (torch.float32, torch.bfloat16), 'sent decoder factor row differs')
    out, offset = {}, 0
    for n, shape in zip(FACTORS, shapes, strict=True):
        length = shape[0] * shape[1]
        value = row[offset:offset+length].contiguous()
        out[n] = TensorBytes('float32' if value.dtype == torch.float32 else 'bfloat16', shape,
                             value.view(torch.uint8).numpy().tobytes())
        offset += length
    return out


def encode(factors, *, metadata, codec, error_feedback=None, rank=32, width=2048, hidden=7168):
    from mesh.runtime.federated_relora_evidence import encode_federated_head_evidence
    require(codec in ('bf16', 'hq4', 'i8'), 'unknown main factor codec')
    row = factor_row(factors, rank=rank, width=width, hidden=hidden)
    # Call the current encoder, including its sent reconstruction and EF.
    return encode_federated_head_evidence(row, codec=codec, error_feedback=error_feedback, **metadata)


def decode(artifact, *, rank=32, width=2048, hidden=7168):
    from mesh.runtime.federated_relora_evidence import FederatedHeadEvidence
    require(type(artifact) is FederatedHeadEvidence, 'validated FHE artifact required')
    return split_factor_row(artifact.decode_factor_row(device='cpu'), rank=rank, width=width, hidden=hidden)
