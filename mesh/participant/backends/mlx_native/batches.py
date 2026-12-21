"""Explicit document context over CORPUS-F1; no local token source or cursor."""
from dataclasses import dataclass
import struct

from mesh.runtime.fleet_formats import convert_token_batch
from mesh.runtime.fleet_formats.tensors import require
from mesh.runtime.fleet_formats.tensors import pack
from mesh.wire import ids


@dataclass(frozen=True)
class DocumentBatch:
    """Lengths partition each row, in order, with no fixed document size.

    Rows are independent context windows. A document longer than a window has
    one segment in each row; this interface does not carry hidden/KV state
    between windows. Internal boundaries MUST come from corpus metadata, not
    token values, part boundaries, or guesses from the loss mask.
    """
    tokens: object
    lengths: tuple[tuple[int, ...], ...]

    def convert(self, identity):
        converted = convert_token_batch(self.tokens, expected_identity=identity)
        require(type(self.lengths) is tuple and len(self.lengths) == self.tokens.rows,
                'explicit document lengths required for every row')
        for row, lengths in enumerate(self.lengths):
            require(type(lengths) is tuple and lengths and
                    all(type(n) is int and n > 0 for n in lengths) and
                    sum(lengths) == self.tokens.seq_len, 'document lengths must cover the row')
            end = row * self.tokens.seq_len
            for length in lengths[:-1]:
                end += length
                require(self.tokens.mask[end - 1] == 0, 'cross-document target must be masked')
        return converted

    def segments(self):
        """(flat start, length); usable by CPU and native engines alike."""
        start = 0
        for row in self.lengths:
            for length in row:
                yield start, length
                start += length

    def arrays(self):
        # CPU reference helper; CORPUS-F1 validation precedes this call.
        return (tuple(v[0] for v in struct.iter_unpack('<I', self.tokens.inputs)),
                tuple(v[0] for v in struct.iter_unpack('<I', self.tokens.targets)),
                tuple(self.tokens.mask))


def fold_into_vocabulary(inputs, labels, mask, *, vocab_size, corpus_vocab):
    """Token ids as a shape whose vocabulary is SMALLER than the corpus's sees them: positions outside the
    mask become 0, every id is taken modulo the shape's vocabulary. The same rule, in the same order, as the
    Spark backend's (mesh/backends/spark_gb10/tuned.py); only the small development shapes are smaller.
    Without it the 512-row embedding of the small shape was indexed with production ids and the first forward
    pass returned a non-finite loss. A shape with the corpus's vocabulary gets its tuples back untouched."""
    size = int(vocab_size)
    if size >= int(corpus_vocab):
        return inputs, labels
    return (tuple((value if keep else 0) % size for value, keep in zip(inputs, mask, strict=True)),
            tuple((value if keep else 0) % size for value, keep in zip(labels, mask, strict=True)))


@dataclass(frozen=True)
class DocumentMetadata:
    """Local supervisor binding until corpus mounts authenticated doc offsets.

    expected_digest must come from the authenticated provider, independently
    of this object. An adjacent self-hash is never accepted as authority.
    """
    batch_digest: bytes
    lengths: tuple[tuple[int, ...], ...]

    @staticmethod
    def batch_digest_for(batch):
        return ids.sha256(pack(dict(batch_id=batch.batch_id, inputs=batch.inputs,
            targets=batch.targets, mask=batch.mask, rows=batch.rows, seq_len=batch.seq_len,
            input_tokens=batch.input_tokens, actual_tokens=batch.actual_tokens,
            slot_capacity=batch.slot_capacity, parts=batch.parts,
            tokenizer=batch.tokenizer, vocab=batch.vocab)))

    def to_bytes(self):
        return pack(dict(version=1, batch_digest=self.batch_digest, lengths=self.lengths))

    def bind(self, batch, *, expected_digest, identity):
        require(type(expected_digest) is bytes and len(expected_digest) == 32 and
                ids.sha256(self.to_bytes()) == expected_digest, 'document metadata authority differs')
        require(self.batch_digest == self.batch_digest_for(batch), 'document metadata batch/mask/parts differ')
        result = DocumentBatch(batch, self.lengths)
        result.convert(identity)
        return result
