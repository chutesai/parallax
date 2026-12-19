"""Read G completion facts from an authenticated, current source cut.

G's v1 Complete counts sealed input tokens, including masked targets. It does
not commit unmasked productive tokens, FAA sequence/base/RNG, or measured norm.
CompletionEvidence therefore cannot implement FaaAdmissionChecks or authorize
FAA admission. The services-local productive-work import is an owner request.
No participant claim or local CompletedTokens telemetry fills that gap.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

from mesh.control import schema as S, txn as T
from mesh.control import members as M
from mesh.data.grants import RANGE, PART, COMPLETION
from mesh.runtime.committed_reads import CommittedReadCut
from mesh.wire import cbor, envelope, ids
from mesh.wire.status import DynError, DynStatus as D


def require(ok, status, detail):
    if not ok:
        raise DynError(status, detail)


def _optional(cut, key, schema):
    try:
        return cut.record('grants', key, schema)
    except DynError as exc:
        if exc.status != D.REFUSED_STATE:
            raise
        # Only stable absence from the complete accepted source is optional.
        # Unavailable reads cannot exclude a live/archive completion fork.
        return None


@dataclass(frozen=True, init=False)
class CompletionEvidence:
    """Immutable completion facts, deliberately named completed_input_tokens.

    Keep exact source rows for a future schema-approved import. Readers pin
    the accepted head and source revision/digest; a bare row hash is no proof.
    A terminal/pruned range without its issue proof is unavailable, never
    reconstructed from a trainer's claim or inferred from completion totals.
    """
    participant_id: str
    incarnation: int
    range_id: str
    parts: tuple[int, ...]
    completed_input_tokens: int
    head_cid: bytes
    source_revision: int
    source_digest: bytes
    binding_bytes: bytes
    rows: tuple[tuple[str, bytes], ...]

    def __init__(self):
        raise DynError(D.REFUSED_AUTH, 'use CompletionEvidence.from_cut')

    @classmethod
    def from_cut(cls, cut, range_id, parts):
        require(type(cut) is CommittedReadCut, D.REFUSED_AUTH, 'authenticated G source cut required')
        require(ids.is_hex32(range_id), D.RECORD_REJECTED, 'invalid grant identity')
        require(type(parts) in (list, tuple) and bool(parts)
                and all(type(p) is int and p >= 0 for p in parts)
                and len(set(parts)) == len(parts), D.RECORD_REJECTED, 'invalid or repeated grant parts')
        # Verification and async need their versioned grant/work-set binding.
        require(not any(k in cut._run for k in ('verification_policy', 'async_policy')),
                D.REFUSED_POLICY, 'enabled verification/async work producer unavailable')
        key = 'range/' + range_id
        grant_read = cut.record('grants', key, RANGE)
        grant = grant_read.value
        require(grant['range_id'] == range_id and (grant['participant_id'], grant['incarnation']) ==
                (cut.participant_id, cut.incarnation), D.WRONG_INCARNATION, 'grant owner differs')
        require(grant['state'] == 'OUTSTANDING', D.REFUSED_STATE, 'grant not current')
        require(0 < grant['part_count'] <= cut._run['max_parts_per_range']
                and all(p < grant['part_count'] for p in parts), D.REFUSED_LIMIT, 'grant part cap differs')
        interval = grant['visit_interval']
        require(type(interval.get('tile_start')) is int and type(interval.get('tile_end')) is int
                and 0 < interval['tile_end'] - interval['tile_start'] <= cut._run['max_parts_per_range'],
                D.REFUSED_LIMIT, 'grant interval exceeds sealed part cap')
        manifest = cut.corpus_manifest()
        sealed = manifest.parts(interval)
        require(ids.cid(cbor.encode(sealed)) == grant['tile_parts_cid']
                and len(sealed) == grant['part_count']
                and sum(p['tokens'] for p in sealed) == grant['token_count'],
                D.REFUSED_DIGEST, 'grant differs from authenticated corpus parts')
        rows = [(key, grant_read.raw)]
        total = 0
        for part in sorted(parts):
            pk, ck = S.rest('part', range_id, part), S.rest('completion-index', range_id, part)
            live, archived = _optional(cut, pk, PART), _optional(cut, ck, COMPLETION)
            require((live is None) != (archived is None), D.REFUSED_RECEIPT,
                    'G completion absent or forked between live/archive')
            body = dict(range_id=range_id, part=part, tokens=sealed[part]['tokens'])
            report = dict(body, payload_hash=T.payload_hash(body))
            if live is not None:
                require(live.value == dict(v=1, **body), D.REFUSED_DIGEST, 'G live part differs')
                q = T.q_key('complete', range_id, part)
                opk = S.rest('op', q)
                receipt_read = cut.record('grants', opk, S.OPERATION_RECEIPT)
                receipt = receipt_read.value
                semantic = {k: receipt[k] for k in ('q', 'payload_hash', 'result', 'affected_keys')}
                require(S.binding_of(receipt) == cut.binding and receipt['q'] == q
                        and receipt['result'] == 'OK' and pk in receipt['affected_keys']
                        and receipt['payload_hash'] == T.payload_hash(report)
                        and receipt['decision_digest'] == ids.sha256(cbor.encode(semantic)),
                        D.REFUSED_RECEIPT, 'G completion receipt context/effect differs')
                rows.extend(((pk, live.raw), (opk, receipt_read.raw)))
            else:
                value = archived.value
                require(S.binding_of(value) == cut.binding
                        and all(value[k] == v for k, v in report.items()) and value['result'] == 'OK',
                        D.REFUSED_RECEIPT, 'G archived completion context/effect differs')
                rows.append((ck, archived.raw))
            total += body['tokens']
        require(0 < total <= grant['token_count'] - grant['remaining_tokens'],
                D.REFUSED_RECEIPT, 'G completed tokens exceed grant accounting')
        cut._check_current()
        obj = object.__new__(cls)
        values = dict(participant_id=cut.participant_id, incarnation=cut.incarnation,
            range_id=range_id, parts=tuple(sorted(parts)), completed_input_tokens=total,
            head_cid=cut.head_cid, source_revision=grant_read.proof.revision,
            source_digest=grant_read.proof.digest, binding_bytes=cbor.encode(cut.binding), rows=tuple(rows))
        for name, value in values.items():
            object.__setattr__(obj, name, value)
        return obj


class ProductiveWorkChecks:
    """Consume G's T-58 import; never issue work or promote input-token facts.

    work_key is the services producer's exact allocated import key selector.
    measure_norm decodes the existing numerical packet codec on the qualified
    backend. Both ports are required. Import/cursor/dependency/policy and live
    identity rows are compared in the caller's original T-24/T-25 transaction.
    The G producer still owns the grant, completion and assignment attestations.
    """
    def __init__(self, *, read_blob, work_key, measure_norm, signed_work=None, clock_ms=None):
        require(all(callable(f) for f in (read_blob, work_key, measure_norm)),
                D.RETRY_UNAVAILABLE, 'productive G source/decoder unavailable')
        self.read_blob, self.work_key, self.measure_norm = read_blob, work_key, measure_norm
        self.signed_work, self.clock_ms = signed_work, clock_ms

    def read_keys(self, request):
        key = self.work_key(request)
        require(type(key) is str and key.startswith('productive-work/') and len(key.split('/')) > 1,
                D.REFUSED_BINDING, 'productive work import key differs')
        pid, inc = request['participant_id'], request['incarnation']
        return [key, 'source/' + key, 'policy', S.rest('auth', pid, inc),
                S.rest('pterm', pid), S.rest('fence', pid, inc)]

    def evidence(self, reads, tx, request, raw, *, measured_work=None):
        require(isinstance(reads, T.Reads) and isinstance(tx, T.Txn) and tx.p == reads.partition
                and tx.p.domain == 'services', D.REFUSED_BINDING, 'FAA work must use services home')
        keys = self.read_keys(request)
        require(all(tx.p.key(k) in reads.rows for k in keys), D.REFUSED_RECEIPT,
                'FAA work cut omits a dependency/absence row')
        row, cursor = reads.get(keys[0]), reads.decoded(keys[1], M.PROJECTION_CURSOR)
        require(row is not None and cursor is not None and reads.get('policy') is not None,
                D.REFUSED_RECEIPT, 'productive G import/policy absent')
        work = S.validate_productive_work(S.PRODUCTIVE_WORK_EVIDENCES.decode(row.value))
        require(ids.cid(row.value) == request['work_cid'] and ids.sha256(row.value) == request['work_digest'],
                D.REFUSED_DIGEST, 'productive G import differs from original request')
        require(S.binding_of(work) == S.binding_of(request) and work['policy_cid'] == ids.cid(reads.get('policy').value),
                D.REFUSED_POLICY, 'productive G policy/lineage differs')
        require((cursor['source_lineage'], cursor['source_generation'], cursor['source_revision'],
                 cursor['floor_generation'], cursor['dependencies']) ==
                (work['lineage_id'], work['source_generation'], work['source_revision'],
                 work['source_generation'], work['dependencies']), D.REFUSED_PREDECESSOR,
                'productive G import cursor differs')
        require(all(work[k] == request[k] for k in ('name', 'participant_id', 'incarnation', 'seq',
                    'base_version', 'rng_context')) and
                (work['payload_cid'], work['payload_digest']) == (request['packet_cid'], request['packet_digest']),
                D.REFUSED_BINDING, 'productive G identity/base/payload differs')
        require(work['work_class'] == 'training' and
                0 < work['productive_unmasked_tokens'] == request['actual_tokens'],
                D.REFUSED_BINDING, 'verification/input-token work cannot receive FAA credit')
        from mesh.runtime.indexer_faa_authority import _blob
        dependencies = cbor.decode(_blob(self.read_blob, work['dependencies']))
        S.dependency_vector_bytes(dependencies)
        require({work[k] for k in ('grant_cid', 'completion_cid', 'assignment_cid', 'payload_cid') if k in work}
                <= {d['cid'] for d in dependencies}, D.REFUSED_RECEIPT, 'productive G dependencies incomplete')
        for dependency in dependencies:
            _blob(self.read_blob, dependency['cid'])
        if work['v'] == 2:
            require(callable(self.signed_work) and callable(self.clock_ms), D.RETRY_UNAVAILABLE,
                    'signed measured productive source and authenticated clock unavailable')
            # A producer that already obtained the original signed work from
            # its actual compared certificate row can supply those bytes.
            # They remain untrusted input to the SAME full signature/body,
            # mask, dependency and original deadline checks below.
            signed=self.signed_work(request) if measured_work is None else measured_work
            validate_measured_work(work, row.value, signed,
                                   read_blob=self.read_blob, now_ms=self.clock_ms())
        require(type(raw) is bytes and ids.cid(raw) == work['payload_cid']
                and ids.sha256(raw) == work['payload_digest'], D.REFUSED_DIGEST, 'productive packet differs')
        measured = self.measure_norm(work['name'], raw)
        require(type(measured) is float and math.isfinite(measured) and measured >= 0
                and cbor.f64be(measured) == work['norm'],
                D.REFUSED_POLICY, 'productive G measured norm differs')
        ak, pk, fk = keys[-3:]
        auth, pt = reads.decoded(ak, M.AUTH_KEY), reads.decoded(pk, M.PARTICIPANT_TERM)
        require(auth is not None and pt is not None and reads.get(fk) is None and reads.get(ak).lease > 0
                and (auth['participant_id'], auth['incarnation'], auth['participant_term'], auth['lease_id']) ==
                    (request['participant_id'], request['incarnation'], pt['participant_term'], str(reads.get(ak).lease))
                and (pt['participant_id'], pt['incarnation'], pt['status'], pt['role'], pt['effect_scope']) ==
                    (request['participant_id'], request['incarnation'], 'live', 'trainer', 'participant'),
                D.REFUSED_AUTH, 'productive contributor absent/fenced/stale')
        for key in keys:
            tx.row(key, reads.get(key))
        tx.lease(ak, reads.get(ak).lease)
        return work


def validate_measured_work(work, raw, signed, *, read_blob, now_ms):
    """Independent producer signature plus actual mask bytes; no Complete credit."""
    S.PRODUCTIVE_WORK_EVIDENCE_V2.validate(work)
    verified = envelope.verify('productive-work-evidence', signed, work['producer_pubkey'])
    require(verified.body_bytes == raw, D.REFUSED_SIGNATURE, 'measured work signature/body differs')
    require(type(now_ms) is int and now_ms < work['original_deadline_unix_ms'],
            D.REFUSED_DEADLINE, 'original measured work deadline elapsed')
    mask = read_blob(work['measurement_cid'])
    require(type(mask) is bytes and ids.cid(mask) == work['measurement_cid']
            and len(mask) == work['input_tokens'] and set(mask) <= {0, 1}
            and sum(mask) == work['productive_unmasked_tokens'],
            D.REFUSED_DIGEST, 'measured productive mask/count differs')
    dependencies = read_blob(work['dependency_vector_cid'])
    require(type(dependencies) is bytes and ids.cid(dependencies) == work['dependency_vector_cid'],
            D.REFUSED_RECEIPT, 'measured work dependency vector differs')
    S.dependency_vector_bytes(cbor.decode(dependencies))
    return work
