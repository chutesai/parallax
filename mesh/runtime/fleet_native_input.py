"""Reconstruct native batch inputs from ORIGINAL grants, corpus and documents.

This is a pure supervisor query. The rank's digest/coordinates select bytes;
they never authenticate a mask, an unmasked count or completed device work.
Even a successful result supplies no numerical result, productive-work row,
probation credit, contribution admission or E/F/FAA/install authority.
"""
from collections import OrderedDict
from dataclasses import dataclass
import struct

from mesh.control import schema as S, txn as T
from mesh.data import grants as G
from mesh.data.fleet_stream import TokenBatch
from mesh.data.grants import RANGE
from mesh.data.tiles import verify_le_u32_tile
from mesh.participant.backends.mlx_native.batches import DocumentMetadata
from mesh.runtime.committed_reads import ReadBudget
from mesh.runtime.fleet_native_artifacts import SupervisorNativeArtifacts
from mesh.runtime.fleet_native_documents import NativeDocumentLayout
from mesh.runtime.fleet_native_grant_reads import read_grant_cut
from mesh.runtime.fleet_native_initial import payload
from mesh.runtime.fleet_native_window import reader_for
from mesh.runtime.join_control_pack import require
from mesh.wire import cbor, ids
from mesh.wire.status import DynError, DynStatus as D


OPERATION = 'NativeBatchInputs'


@dataclass(frozen=True, init=False)
class NativeReplayInput:
    """Exact original replay operands, with no numerical/admission authority.

    An independent qualified numerical worker can consume these actual bytes
    instead of reconstructing a batch from rank counters or a claimed digest.
    Recheck repeats the original qualified G/corpus/document reader under the
    SAME deadline. A new current head cannot replace an operand or its source.
    """
    batch: object
    documents: object
    _receipt: bytes
    _fleet: object
    _observation: bytes
    _deadline: float
    _cancel: object

    def __init__(self):
        raise DynError(D.REFUSED_AUTH, 'use original native input reconstruction')

    @property
    def receipt(self):
        return cbor.decode(self._receipt)

    def recheck(self):
        current = reconstruct(self._fleet, cbor.decode(self._observation),
            deadline=self._deadline, cancel=self._cancel)
        original, fresh = self.receipt, current.receipt
        require(current.batch == self.batch and current.documents == self.documents and
            all(fresh[key] == original[key] for key in
                ('export_cid', 'document_cid', 'grant_cids')), D.REFUSED_DIGEST,
            'numerical replay operands differ from their original native source')
        return current


def validate_observation(body):
    require(type(body) is dict and set(body) ==
        {'v', 'batch_id', 'batch_digest', 'rows', 'slot_capacity', 'samples'} and
        type(body['v']) is int and body['v'] == 1 and
        type(body['batch_id']) is int and 0 < body['batch_id'] <= (1 << 64)-1 and
        type(body['batch_digest']) is bytes and len(body['batch_digest']) == 32 and
        type(body['rows']) is int and body['rows'] > 0 and
        type(body['slot_capacity']) is int and body['slot_capacity'] > 0 and
        type(body['samples']) is list and len(body['samples']) == body['rows'], D.REFUSED_BINDING)
    for origin in body['samples']:
        require(type(origin) is dict and set(origin) == {'range_id', 'part', 'sample'} and
            ids.is_hex32(origin['range_id']) and type(origin['part']) is int and origin['part'] >= 0 and
            type(origin['sample']) is int and origin['sample'] >= 0, D.REFUSED_BINDING)


def request(fleet, body, *, deadline, cancel):
    return reconstruct(fleet, body, deadline=deadline, cancel=cancel).receipt


def reconstruct(fleet, body, *, deadline, cancel):
    """Bounded current native source + exact original G input receipts.

    The original sealed part may span several optimizer batches. Callers must
    retain their batch's coordinates and wait for that ORIGINAL part's real
    Complete. This read never completes it, invents a receipt or advances a
    stream cursor. Replaying a read confers no additional credit.
    """
    budget = ReadBudget(deadline, cancel)
    budget.check()
    validate_observation(body)
    require(fleet.journal.same_boot, D.UNKNOWN_COMMIT)
    # Reuse the ORIGINAL native source/qualification/session/fence reader.
    # This is never a CPU measurement or an integer throughput callback.
    cut = read_grant_cut(fleet, budget, qualify=True)
    reader = reader_for(fleet, cut)
    limits = reader.assess(reader.subject.capacity_class)
    root, _, export = SupervisorNativeArtifacts(fleet)._source(cut)
    fetch = getattr(fleet.learner, 'corpus_source', None)
    require(callable(fetch), D.RETRY_UNAVAILABLE, 'original relay corpus source unavailable')
    batch, documents, answer = _operands(cut, body, limits=limits, root=root, export=export, fetch=fetch)
    cut._participant_fences()
    cut._check_current()
    fleet.learner._check()
    budget.check()
    result = object.__new__(NativeReplayInput)
    for key, value in dict(batch=batch, documents=documents,
        _receipt=cbor.encode(answer), _fleet=fleet, _observation=cbor.encode(body),
        _deadline=deadline, _cancel=cancel).items():
        object.__setattr__(result, key, value)
    return result


def _operands(cut, body, *, limits, root, export, fetch):
    from mesh.runtime.committed_reads import CommittedReadCut
    require(type(cut) is CommittedReadCut, D.REFUSED_AUTH)
    validate_observation(body)
    budget, run = cut.budget, cut._run
    deadline, cancel = budget.deadline, budget.cancel
    seq = run['model']['sequence_length']
    require(seq == 4096 and body['slot_capacity'] == limits.microbatch_tokens and
        body['rows']*seq <= body['slot_capacity'] and body['rows']*seq*9 <= S.BULK_BYTES,
        D.REFUSED_LIMIT)
    document_cid = export['descriptor'].get('documents')
    require(ids.is_cid(document_cid), D.RETRY_UNAVAILABLE,
            'accepted native document source is required for numerical input verification')
    source = payload(export, document_cid, cut.blob)
    S.validate_document_source(source)
    manifest = cut.corpus_manifest()
    table = cut.corpus_members(source['member_table_cid'], seq_len=seq)
    layout = NativeDocumentLayout(source, run=run, manifest=manifest, member_table=table)
    require(callable(fetch), D.RETRY_UNAVAILABLE, 'original relay corpus source unavailable')
    # Two original bounded tiles suffice for a sample and its lookahead.
    tiles = OrderedDict()
    def tile(visit):
        budget.check()
        spec = manifest.tile(visit)
        require(0 < spec['token_count']*4 <= S.BULK_BYTES, D.REFUSED_LIMIT)
        cid = spec['cid']
        if cid not in tiles:
            raw = fetch(cid, spec['token_count'], deadline=deadline, cancel=cancel)
            budget.check()
            tiles[cid] = verify_le_u32_tile(spec, raw, vocab=201216)
            while len(tiles) > 2:
                tiles.popitem(last=False)
        tiles.move_to_end(cid)
        return tiles[cid]

    grants, completed, part_counts = {}, {}, OrderedDict()
    seen, previous, samples, lengths = set(), None, [], []
    for origin in body['samples']:
        budget.check()
        rid, part, sample = origin['range_id'], origin['part'], origin['sample']
        identity = rid, part, sample
        require(identity not in seen, D.REFUSED_DUPLICATE)
        seen.add(identity)
        if rid not in grants:
            grant = cut.issued_range(rid)
            require((grant['participant_id'], grant['incarnation']) ==
                (cut.participant_id, cut.incarnation), D.WRONG_INCARNATION)
            parts = manifest.parts(grant['visit_interval'])
            require(len(parts) == grant['part_count'] and
                sum(p['tokens'] for p in parts) == grant['token_count'], D.REFUSED_RECEIPT)
            grants[rid] = grant, parts
        grant, parts = grants[rid]
        require(part < len(parts) and parts[part]['tokens'] % seq == 0 and
                sample < parts[part]['tokens']//seq, D.REFUSED_BINDING)
        order = grant['request_seq'], part, sample
        # Every row came from the original FIFO stream. No missing sample
        # inside this batch, reordered part, duplicate cover or aliased G ID.
        if previous is not None:
            old_rid, old_part, old_sample, old_order = previous
            require(order > old_order, D.REFUSED_PREDECESSOR)
            if rid == old_rid and part == old_part:
                require(sample == old_sample+1, D.REFUSED_PREDECESSOR)
            else:
                old_parts = grants[old_rid][1]
                require(old_sample+1 == old_parts[old_part]['tokens']//seq and sample == 0 and
                    (part == old_part+1 if rid == old_rid else
                     old_part+1 == len(old_parts) and part == 0), D.REFUSED_PREDECESSOR)
        previous = rid, part, sample, order
        key = rid, part
        if key not in completed:
            work = cut.terminal_work(rid, [part])
            require(work.grant_raw == RANGE.encode(grant) and
                work.completed_input_tokens == parts[part]['tokens'], D.REFUSED_RECEIPT)
            # Retain the original native receipt reader's contradiction
            # checks as well as terminal_work's full original receipt proof.
            live = cut._rows.get(('grants','0',S.rest('part',rid,part)))
            index = cut._rows.get(('grants','0',S.rest('completion-index',rid,part)))
            require(not (live is not None and index is not None), D.REFUSED_RECEIPT)
            if live is not None:
                require(G.PART.decode(live) == dict(v=1,range_id=rid,part=part,
                    tokens=parts[part]['tokens']), D.REFUSED_RECEIPT)
            if index is not None:
                received = G.COMPLETION.decode(index)
                complete = dict(range_id=rid,part=part,tokens=parts[part]['tokens'])
                complete['payload_hash'] = T.payload_hash(complete)
                require(S.binding_of(received) == cut.binding and received['result'] == 'OK' and
                    all(received[k] == complete[k] for k in ('range_id','part','tokens')) and
                    received['payload_hash'] == complete['payload_hash'], D.REFUSED_RECEIPT)
            completed[key] = work
            part_counts[key] = [parts[part]['tokens'], 0]
        part_counts[key][1] += 1
        spec = parts[part]
        visit, tile_part = spec['tile_index'], spec['tile_part']
        original_tile = manifest.tile(visit)
        within = sum(original_tile['part_tokens'][:tile_part]) + sample*seq
        raw = tile(visit)
        require((within+seq)*4 <= len(raw), D.REFUSED_DIGEST)
        inputs = raw[within*4:(within+seq)*4]
        if within+seq < original_tile['token_count']:
            tail, masked = raw[(within+seq)*4:(within+seq+1)*4], False
        elif table.next_tile(visit, manifest) is not None:
            tail, masked = tile(visit+1)[:4], False
        else:
            tail, masked = struct.pack('<I', 0), True
        mask = [1]*(seq-1) + [0 if masked else 1]
        lengths.append(layout.mask(visit, within, mask))
        samples.append((inputs, inputs[4:]+tail, bytes(mask)))

    mask = b''.join(row[2] for row in samples)
    batch = TokenBatch(body['batch_id'], b''.join(row[0] for row in samples),
        b''.join(row[1] for row in samples), mask, body['rows'], seq, body['rows']*seq,
        sum(mask), body['slot_capacity'], tuple((rid, part, n, count)
            for (rid, part), (n, count) in part_counts.items()), 'o200k-d1', 201216)
    require(DocumentMetadata.batch_digest_for(batch) == body['batch_digest'], D.REFUSED_DIGEST,
            'native input, target, mask or original granted coordinates differ')
    # The response binds evidence BYTES, not a claimed elapsed time, numerical
    # state digest, local ACK or signature supplied by the rank.
    answer = dict(v=1, batch_id=batch.batch_id, batch_digest=body['batch_digest'],
        input_tokens=batch.input_tokens, unmasked_input_positions=batch.actual_tokens,
        mask=mask, document_lengths=tuple(lengths), source_head_cid=cut.head_cid,
        export_cid=root, document_cid=document_cid,
        grant_cids=[ids.cid(RANGE.encode(g)) for g, _ in grants.values()],
        completion_source_cids=[row.cid for work in completed.values() for row in work.records[1:]])
    return batch, DocumentMetadata(body['batch_digest'], tuple(lengths)), answer
