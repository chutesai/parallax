"""Receiver-side document metadata; supplied by the authenticated corpus mount."""
from dataclasses import dataclass
from mesh.runtime.fleet_formats.tensors import require


@dataclass(frozen=True)
class DocumentLayout:
    batch_id: int
    rows: int
    sequence: int
    starts: tuple

    def validate(self, batch):
        require((self.batch_id, self.rows, self.sequence) ==
                (batch.batch_id, batch.rows, batch.seq_len), 'document metadata belongs to another batch')
        require(type(self.starts) is tuple and len(self.starts) == self.rows, 'one document layout per row required')
        for row, starts in enumerate(self.starts):
            require(type(starts) is tuple and starts and starts[0] == 0 and
                    all(type(v) is int and 0 <= v < self.sequence for v in starts) and
                    tuple(sorted(set(starts))) == starts, 'strict row-relative document starts required')
            for start in starts[1:]:
                require(batch.mask[row*self.sequence+start-1] == 0,
                        'cross-document target must be masked')
        return self

    def spans(self):
        for row, starts in enumerate(self.starts):
            for start, end in zip(starts, starts[1:]+(self.sequence,)):
                yield row, start, end

    @classmethod
    def from_lengths(cls, batch, row_lengths):
        """Convert already authenticated lengths; never infer boundaries from token IDs."""
        require(len(row_lengths) == batch.rows, 'document row inventory differs')
        starts = []
        for lengths in row_lengths:
            require(lengths and all(type(n) is int and n > 0 for n in lengths) and
                    sum(lengths) == batch.seq_len, 'document lengths must cover the row exactly')
            offsets, offset = [], 0
            for length in lengths:
                offsets.append(offset)
                offset += length
            starts.append(tuple(offsets))
        return cls(batch.batch_id, batch.rows, batch.seq_len, tuple(starts)).validate(batch)
