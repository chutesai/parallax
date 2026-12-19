"""Real FleetStream with accepted document boundaries for both native hosts."""
from bisect import bisect_right

from mesh.control import schema as S
from mesh.data.fleet_stream import FleetStream
from mesh.runtime.join_control_pack import require
from mesh.wire import ids
from mesh.wire.status import DynStatus as D


class NativeDocumentLayout:
    """Pure coordinates from the independently accepted document source."""
    def __init__(self, document_source, *, run, manifest, member_table):
        source = S.validate_document_source(document_source)
        require(S.binding_of(source) == S.binding_of(run) and
            source['manifest_cid'] == manifest.cid and
            source['member_table_cid'] == member_table.cid, D.REFUSED_BINDING)
        from mesh.data.tiles import _tokenizer_cid
        require(source['tokenizer_cid'] == _tokenizer_cid(), D.REFUSED_BINDING)
        tiles = manifest.body['tiles']
        starts, cursor = [], 0
        for tile in tiles:
            starts.append(cursor)
            cursor += tile['token_count']
        require(source['total_tokens'] == cursor, D.REFUSED_BINDING)
        self.tile_starts = tuple(starts)
        self.tile_counts = tuple(tile['token_count'] for tile in tiles)
        self.ends = tuple(row['token_start']+row['token_count'] for row in source['documents'])
        self.starts = tuple(row['token_start'] for row in source['documents'])
        # Every document must remain inside one sealed raw member. Multiple
        # documents in that member must name that SAME independently sealed CID.
        docs = source['documents']
        index = 0
        for member in member_table.body['members']:
            lo = starts[member['tile_start']]
            hi = starts[member['tile_end']] if member['tile_end'] < len(starts) else cursor
            member_docs = []
            while index < len(docs) and docs[index]['token_start'] < hi:
                row = docs[index]
                require(lo <= row['token_start'] and row['token_start']+row['token_count'] <= hi,
                        D.REFUSED_BINDING)
                member_docs.append(row)
                index += 1
            require(member_docs and len({row['member_cid'] for row in member_docs}) == 1,
                    D.REFUSED_BINDING)
        require(index == len(docs), D.REFUSED_BINDING)

    def mask(self, visit, within, mask):
        """Mask a verified sample by its absolute visit and in-tile offset."""
        valid_mask = (
            (type(mask) is bytearray and bool(mask) and (mask.count(0) + mask.count(1) == len(mask)))
            or (type(mask) is list and bool(mask) and all(type(n) is int and n in (0, 1) for n in mask))
        )
        require(type(visit) is int and visit >= 0 and type(within) is int and within >= 0 and
            valid_mask and
            within+len(mask) <= self.tile_counts[visit % len(self.tile_starts)], D.REFUSED_BINDING)
        start = self.tile_starts[visit % len(self.tile_starts)] + within
        end = start + len(mask)
        doc = bisect_right(self.ends, start)
        require(doc < len(self.ends) and self.starts[doc] <= start, D.REFUSED_BINDING)
        lengths, offset = [], start
        while offset < end:
            stop = min(end, self.ends[doc])
            require(stop > offset, D.REFUSED_BINDING)
            lengths.append(stop-offset)
            if stop == self.ends[doc]:
                mask[stop-start-1] = 0
                if stop < end:
                    doc += 1
                    require(doc < len(self.ends) and self.starts[doc] == stop, D.REFUSED_BINDING)
            offset = stop
        return tuple(lengths)


class NativeDocumentStream(FleetStream):
    """Original grant stream, with authenticated document masks and coordinates.

    Origins identify the actual held part/sample before native math. They are
    preparation inputs for the independent supervisor reader, never work or
    completion evidence, and cannot create a second stream cursor.
    """
    def __init__(self, *, document_source, input_journal=None, **kwargs):
        super().__init__(**kwargs)
        self.input_journal = None
        self.numerical_journal = None
        if input_journal is not None:self.bind_input_journal(input_journal)
        self.layout = NativeDocumentLayout(document_source, run=self.run_object,
            manifest=self.manifest, member_table=self.member_table)
        self._sample_lengths = []
        self._sample_origins = []
        self._document_batch = None
        self._input_batch = None

    @classmethod
    def from_rank(cls, inputs, *, document_source, state_path, batch_rows):
        from mesh.data.fleet_stream import CorpusIdentity
        from mesh.data.tiles import CorpusMemberTable
        from mesh.data.trainer import TrainerDataClient
        client = TrainerDataClient(inputs.participant_id, inputs.incarnation, inputs.run_object,
            inputs.manifest, inputs.transport, lookup_range=inputs.lookup_range, state_path=state_path)
        return cls(document_source=document_source, client=client, manifest=inputs.manifest,
            member_table=CorpusMemberTable(inputs.member_table.signed, inputs.member_table.resolver),
            run_object=inputs.run_object, source=inputs.corpus_source, identity=CorpusIdentity.production(),
            batch_rows=batch_rows)

    def bind_input_journal(self, journal):
        from mesh.runtime.fleet_native_input_journal import NativeInputJournal
        require(type(journal) is NativeInputJournal and self.input_journal is None and
            self._batch_seq == 0 and self._outstanding is None and
            journal.run == S.RUN_OBJECTS.encode(self.run_object), D.REFUSED_BINDING)
        journal._check()
        self.input_journal = journal

    def bind_numerical_journal(self, journal):
        from mesh.runtime.fleet_native_numerical_journal import NativeNumericalJournal
        require(type(journal) is NativeNumericalJournal and journal.inputs is self.input_journal and
            (self.numerical_journal is None or self.numerical_journal.closed) and
            self._outstanding is None, D.REFUSED_BINDING)
        journal._check()
        self.numerical_journal = journal

    def _next_sample(self):
        sample = super()._next_sample()
        if sample is None:
            return None
        inputs, targets, mask, part = sample
        # Base FleetStream has just advanced its actual per-part sample index.
        # On the final sample it clears _part but retains _part_sample.
        row = self._part_sample-1
        require(0 <= row < part['n_samples'], D.REFUSED_STATE)
        self._sample_lengths.append(self.layout.mask(part['visit'],
            part['token_offset'] + row*self.identity.seq_len, mask))
        self._sample_origins.append(dict(
            range_id=part['range_id'],
            part=part['part'],
            sample=row,
            visit=part['visit'],
            tile_part=part['tile_part'],
        ))
        return inputs, targets, mask, part

    def pull(self):
        if self.numerical_journal is not None:
            self.numerical_journal.before_pull()
        if self.input_journal is not None:
            self.input_journal.before_pull()
        self._sample_lengths = []
        self._sample_origins = []
        batch = super().pull()
        if batch is not None:
            require(len(self._sample_lengths) == len(self._sample_origins) == batch.rows, D.REFUSED_STATE)
            self._document_batch = batch, tuple(self._sample_lengths)
            self._input_batch = batch, tuple(dict(row) for row in self._sample_origins)
            if self.input_journal is not None:
                try:
                    self.input_journal.prepare(self.input_observation(batch))
                except BaseException as exc:
                    self._fault = exc
                    raise
            if self.numerical_journal is not None:
                try:
                    self.numerical_journal.prepare(batch)
                except BaseException as exc:
                    self._fault = exc
                    raise
        return batch

    def note_trained(self, batch):
        observation = self.input_observation(batch)
        super().note_trained(batch)
        if self.input_journal is not None:
            try:
                self.input_journal.acknowledge(observation)
            except BaseException as exc:
                self._fault = exc
                raise

    def snapshot_cursor(self, *, tile_dir=None) -> dict:
        cursor = super().snapshot_cursor(tile_dir=tile_dir)
        cursor['last_origins'] = list(self._input_batch[1]) if self._input_batch is not None else []
        return cursor

    def input_observation(self, batch):
        """Name actual sample coordinates; the supervisor must reconstruct them.

        Copy before the next pull. No local hash, ACK or note_trained call
        establishes that device math executed or authorizes productive work.
        """
        from mesh.participant.backends.mlx_native.batches import DocumentMetadata
        require(self._input_batch is not None and self._input_batch[0] is batch,
                D.REFUSED_BINDING)
        return dict(v=1, batch_id=batch.batch_id, batch_digest=DocumentMetadata.batch_digest_for(batch),
            rows=batch.rows, slot_capacity=batch.slot_capacity,
            samples=[dict(row) for row in self._input_batch[1]])

    def documents(self, batch):
        from mesh.participant.backends.mlx_native.batches import DocumentMetadata
        require(self._document_batch is not None and self._document_batch[0] is batch,
                D.REFUSED_BINDING)
        metadata = DocumentMetadata(DocumentMetadata.batch_digest_for(batch), self._document_batch[1])
        # This digest binds metadata derived above from an independently
        # accepted source. It is not authorization from a received self-hash.
        return metadata, ids.sha256(metadata.to_bytes())

    def spark_documents(self, batch):
        from mesh.backends.spark_gb10.documents import DocumentLayout
        metadata, _ = self.documents(batch)
        return DocumentLayout.from_lengths(batch, metadata.lengths)
