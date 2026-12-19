"""CORPUS-F1: lossless LE-u32 token conversion without padding or accounting."""

from dataclasses import dataclass
import struct

from .tensors import TensorBytes, require


@dataclass(frozen=True)
class TokenTensors:
    inputs: TensorBytes
    targets: TensorBytes
    mask: TensorBytes
    actual_tokens: int
    input_tokens: int
    slot_capacity: int
    batch_id: int
    parts: tuple


def convert_token_batch(batch, *, expected_identity) -> TokenTensors:
    from mesh.data.fleet_stream import CorpusIdentity, TokenBatch

    require(type(batch) is TokenBatch and type(expected_identity) is CorpusIdentity,
            'sealed token batch and configured corpus identity required')
    expected_identity.validate()
    require((batch.tokenizer, batch.vocab, batch.seq_len) ==
            (expected_identity.tokenizer, expected_identity.vocab, expected_identity.seq_len),
            'tokenizer/vocabulary/sequence differs from receiver')
    require(all(type(n) is int for n in (batch.rows, batch.seq_len, batch.input_tokens,
            batch.actual_tokens, batch.slot_capacity, batch.batch_id)), 'integer batch dimensions/counts required')
    count = batch.rows * batch.seq_len
    require(batch.rows > 0 and batch.seq_len > 0 and batch.batch_id > 0
            and batch.input_tokens == count and count <= batch.slot_capacity
            and batch.slot_capacity % batch.seq_len == 0, 'batch size/accounting differs')
    require(type(batch.inputs) is bytes and type(batch.targets) is bytes and type(batch.mask) is bytes
            and len(batch.inputs) == len(batch.targets) == count * 4 and len(batch.mask) == count,
            'exact LE-u32 inputs/targets and byte mask required')
    require(all(v in (0, 1) for v in batch.mask) and sum(batch.mask) == batch.actual_tokens,
            'actual tokens must match the supplied trained-target mask')
    require(type(batch.parts) is tuple, 'sealed part provenance required')

    def widen(raw):
        # Explicit zero extension retains every u32 value; no signed int32 cast,
        # truncation, padding, sequence counting or sealed-part token recount.
        values = tuple(v for (v,) in struct.iter_unpack('<I', raw))
        require(all(v < expected_identity.vocab for v in values), 'token outside configured vocabulary')
        return TensorBytes('int64', (batch.rows, batch.seq_len),
                           b''.join(v.to_bytes(8, 'little') for v in values))

    return TokenTensors(widen(batch.inputs), widen(batch.targets),
        TensorBytes('bool', (batch.rows, batch.seq_len), batch.mask), batch.actual_tokens,
        batch.input_tokens, batch.slot_capacity, batch.batch_id, batch.parts)
