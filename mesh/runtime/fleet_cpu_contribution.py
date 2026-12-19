"""Signed CPU numerical contribution, backed by the complete original G chain.

The numerical payload is the existing bounded full-state representation, not a
new optimizer or tensor codec. The ordinary trunk-contribution envelope binds
its metadata. This preparation is not an E accepted set, T2/T5 source import,
two-copy receipt or permission to install/open/train.
"""
import math
import struct
import time
from contextlib import contextmanager
from contextvars import ContextVar

import numpy as np

from mesh.control import members as M, schema as S
from mesh.participant.backends.cpu import _bytes
from mesh.participant.backends.cpu_owner import CpuOwnerState
from mesh.runtime import fleet_cpu_state as C, fleet_state_pages as P
from mesh.runtime.backbone.dyn_handlers.trunk import CONTRIBUTION
from mesh.runtime.committed_reads import ReadBudget
from mesh.runtime.fleet_cpu_capture import verify_capture, verify_capture_with_head, stage_capture
from mesh.runtime.fleet_formats.adapters import load_block
from mesh.runtime.fleet_state_transfer import _bounded_statements
from mesh.runtime.join_control_pack import require
from mesh.runtime.promotion_adoption import BlockInstallState
from mesh.wire import cbor, envelope, ids
from mesh.wire.status import DynStatus as D


PAYLOAD = S.CPU_TRAINED_CONTRIBUTION
_decoded = ContextVar('cpu_contribution_decode',default=None)


@contextmanager
def decoded_scope():
    """One E builder shares immutable decoding, never authorization results.

    The original signed payload and exact RunObject identify the full CID
    closure. Every caller still rechecks its own member/lease/fence/source,
    replay, policy and ORIGINAL deadline. No cache survives this builder.
    """
    token = _decoded.set({})
    try:yield
    finally:_decoded.reset(token)


def restored_candidate(run,recipe_raw,state,head_bytes):
    """Pure exact restore shared only within one original verification call.

    Every consumer still repeats its own live cut, G/receipt, source, package,
    lease, fence and original deadline checks. This cache contains neither a
    report nor an authorization. Its private backend is only read, never
    stepped or installed, and its key contains every original full state byte.
    """
    def restore():
        return CpuOwnerState.restore_fresh(run,recipe_raw,state,head_bytes)
    cached=_decoded.get()
    if cached is None:return restore()
    # The frozen state compares its sealed geometry, block and complete
    # component bytes. A lookup needs no additional full-state encoding.
    key=('physical-state',S.RUN_OBJECTS.encode(run),recipe_raw,state,head_bytes)
    if key not in cached:cached[key]=restore()
    return cached[key]


def decode_payload(raw, *, run, fetch, include_vector=True):
    cached = _decoded.get()
    if cached is None:return _decode_payload(raw,run=run,fetch=fetch,include_vector=include_vector)
    key = (raw,S.RUN_OBJECTS.encode(run),include_vector)
    if key not in cached:cached[key] = _decode_payload(raw,run=run,fetch=fetch,include_vector=include_vector)
    return cached[key]


def _contribution_norm(delta):
    coefficients = np.frombuffer(delta, dtype='=f4')
    require(coefficients.size and np.isfinite(coefficients).all(), D.REFUSED_DIGEST)
    # Every finite FP32 square is exact in binary64. Sum those same terms
    # in their original order with fsum to preserve the signed norm bytes.
    squared = np.square(coefficients, dtype=np.float64)
    norm = math.sqrt(math.fsum(memoryview(squared)))
    require(math.isfinite(norm) and norm > 0, D.REFUSED_DIGEST)
    return norm


def _decode_payload(raw, *, run, fetch, include_vector=True):
    """Read all original pages; restore/read back the original CPU optimizer."""
    value = PAYLOAD.decode(raw)
    require(S.binding_of(value) == S.binding_of(run),D.WRONG_RUN)
    descriptor = P.describe(value['model'],run_object=run,block=0,term=1,fold_seq=2)
    require(descriptor is not None and (descriptor['term'],descriptor['fold_seq']) == (1,2),
        D.REFUSED_PREDECESSOR)
    data,_ = P.read(descriptor,fetch,run_object=run,collect=True, retain_pages=False)
    state = load_block(data,geometry=C.geometry(run),block=0,expected_digest=descriptor['state_digest'],
        state_type=BlockInstallState)
    candidate=restored_candidate(run,fetch(run['model']['recipe_cid']),state,value['base_head'])
    delta = candidate.contribution()  # Original CPU backend's numerical codec.
    # The signer and its closing verifier need the exact norm. Only a fold
    # consumer needs a second, boxed representation of all FP32 coefficients.
    norm = _contribution_norm(delta)
    vector = struct.unpack(f'={len(delta) // 4}f', delta) if include_vector else None
    require(ids.sha256(_bytes(candidate.generator.get_state())) == value['rng_context']
        and candidate.work_digest() == value['numerical_digest'],D.REFUSED_DIGEST)
    return value,state,candidate,vector,norm


def metadata(cut, value, report, norm):
    """One final three-step packet; every productive grant is named in payload."""
    _,recipe = C.seal(cut._run)
    require(report['capture_seq'] == recipe['steps'] == len(value['range_ids']),D.REFUSED_PREDECESSOR)
    require(all(report[k] == value[k] for k in ('numerical_digest','work_cids','completion_cids')),
        D.REFUSED_RECEIPT)
    require(report['base_head_digest'] == ids.sha256(value['base_head']),D.REFUSED_PREDECESSOR)
    require(type(value['original_deadline_unix_ms']) is int
        and time.time_ns()//1_000_000 < value['original_deadline_unix_ms'],D.REFUSED_DEADLINE)
    payload = PAYLOAD.encode(value)
    return CONTRIBUTION.validate(dict(v=1,**cut.binding,frag=0,version=2,base_version=1,
        grant_id=value['range_ids'][-1],participant_id=cut.participant_id,incarnation=cut.incarnation,
        sequence=1,actual_tokens=report['productive_unmasked_tokens'],staleness=0,
        rng_context=value['rng_context'],norm=cbor.f64be(norm),payload_cid=ids.cid(payload),
        payload_digest=ids.sha256(payload)))


def verify_contribution(cut, signed, payload, *, fetch):
    """Independent signature/full-state/current G verification at ONE real cut.

    The final range_id selects the envelope identity; it does not supply the
    total credit. That total is checked against ALL ordered signed G results
    and their original full Complete receipts by verify_capture.
    """
    member = cut.current_participant(cut.participant_id).value
    body = CONTRIBUTION.decode(envelope.verify('trunk-contribution',signed,member['node_pubkey']).body_bytes)
    value,state,_,_,norm = decode_payload(payload,run=cut._run,fetch=fetch,include_vector=False)
    report = verify_capture(cut,state,value['range_ids'])
    require(body == metadata(cut,value,report,norm),D.REFUSED_BINDING)
    cut._participant_fences()
    cut._check_current()
    return report


def supervisor_prepare(fleet, body, *, deadline, cancel):
    """Sign once, after full physical capture/G verification; journal exact bytes."""
    # As in E's original accepted-set builder, share only immutable payload
    # decoding within THIS request. The first preparation and closing verifier
    # still perform their separate current G/member/source/deadline checks.
    with cbor.decoding_scope(),decoded_scope():
        return _supervisor_prepare(fleet,body,deadline=deadline,cancel=cancel)


def _supervisor_prepare(fleet, body, *, deadline, cancel):
    fields={'model','range_ids','original_deadline_unix_ms'}
    require(type(body) is dict and set(body) in (fields,fields|{'source_export_cid'}),
        D.REFUSED_BINDING)
    if 'source_export_cid' in body:require(ids.is_cid(body['source_export_cid']),D.REFUSED_BINDING)
    require(fleet.journal.same_boot,D.UNKNOWN_COMMIT)
    run = fleet.learner.run_object
    require('cpu_ownership' in run,D.REFUSED_POLICY)
    original = cbor.encode(dict(body,deadline=cbor.f64be(deadline)))
    budget = ReadBudget(deadline,cancel)
    with budget.locked(fleet._lock), budget.locked(fleet.journal.lock):
        db = fleet.journal.db
        with _bounded_statements(db, deadline, cancel) as execute:
            # The first execution of this DDL can leave SQLite needing the
            # writer on its next execution too. A retained replay only reads.
            schema = execute("SELECT 1 FROM sqlite_master WHERE type='table' "
                             "AND name='trainer_cpu_contribution'").fetchone()
            if schema is None:
                execute('CREATE TABLE IF NOT EXISTS trainer_cpu_contribution '
                        '(sequence INTEGER PRIMARY KEY, request BLOB NOT NULL, reply BLOB NOT NULL)')
            saved = execute('SELECT request,reply FROM trainer_cpu_contribution WHERE sequence=1').fetchone()
        if saved is not None:
            require(saved[0] == original,D.PAYLOAD_FORK,'CPU contribution retry changed original bytes/deadline')
            reply = cbor.decode(saved[1])
        else:
            reply = None
        cut = fleet.reads.cut(deadline=deadline,cancel=cancel)
        require(S.RUN_OBJECTS.encode(cut._run) == S.RUN_OBJECTS.encode(run),D.WRONG_RUN)
        def fetch(cid):
            if cid == run['model']['recipe_cid']:
                return cut.blob(cid)
            return fleet.state_pages.read(cid,deadline=deadline,cancel=cancel)
        if reply is None:
            # A named native checkpoint must exist on this exact cut before
            # restoring the numerical state or issuing its first signature.
            # The immutable transcripts are local to this original request.
            from mesh.runtime import cpu_contribution_evidence as evidence
            export_cid = body.get('source_export_cid')
            reads = None if export_cid is None else evidence.checkpoint_reads(fleet, cut, export_cid)
            raw = fleet.state_pages.assemble(body['model'],block=0,deadline=deadline,cancel=cancel)
            descriptor = P.descriptor_schema(run).decode(body['model'])
            state = load_block(raw,geometry=C.geometry(run),block=0,expected_digest=descriptor['state_digest'],
                state_type=BlockInstallState)
            # Sign the exact E1 bytes from the verified capture. The closing
            # verifier independently opens the base and the full G chain again.
            report,base_head = verify_capture_with_head(cut,state,body['range_ids'])
            # A signed operation cannot have a lifetime beyond its ORIGINAL
            # monotonic request budget. The rank supplies this wall deadline
            # once; retry never refreshes either clock domain.
            now = time.time_ns()//1_000_000
            require(type(body['original_deadline_unix_ms']) is int and
                now < body['original_deadline_unix_ms'] <= now+min(run['limits']['rpc_submit_deadline_ms'],
                    math.ceil((deadline-time.monotonic())*1000)),
                D.REFUSED_DEADLINE)
            values,_ = C.validate(state,run)
            rng = values[0,0]['restart_book']['rng'].data
            value = dict(v=1,**cut.binding,model=body['model'],range_ids=body['range_ids'],
                base_head=base_head,numerical_digest=report['numerical_digest'],
                work_cids=report['work_cids'],completion_cids=report['completion_cids'],
                rng_context=ids.sha256(rng),original_deadline_unix_ms=body['original_deadline_unix_ms'])
            payload = PAYLOAD.encode(value)
            _,_,_,_,norm = decode_payload(payload,run=run,fetch=fetch,include_vector=False)
            packet = CONTRIBUTION.encode(metadata(cut,value,report,norm))
            cut._participant_fences()
            cut._check_current()
            # The signed payload's wall expiry can precede the transport
            # deadline. Preparing its metadata and closing the live cut
            # still spend that original allocation before the first signature.
            require(time.time_ns()//1_000_000 < value['original_deadline_unix_ms'],D.REFUSED_DEADLINE)
            signed = envelope.sign('trunk-contribution',packet,fleet.learner.identity.seed)
            reply = dict(signed=signed,payload=payload,capture=report)
        # A durable reply still needs today's original member/session/package,
        # E base and ALL G evidence. No cached preparation grants authority.
        report = verify_contribution(cut,reply['signed'],reply['payload'],fetch=fetch)
        require(all(report[k] == reply['capture'][k] for k in report if k != 'source_head_cid'),D.REFUSED_DIGEST)
        cut._participant_fences()
        cut._check_current()
        require(time.monotonic() < deadline and not (cancel and cancel.is_set()),D.REFUSED_DEADLINE)
        if saved is None:
            if reads is None:
                retained = evidence.source(fleet, cut, reply['payload'], deadline=deadline, cancel=cancel)
            else:
                # Re-read the physical pages and close the live cut after the
                # independent verification of the signed contribution.
                retained = evidence.collect_source(fleet, cut, reply['payload'], reads, deadline=deadline, cancel=cancel)
            encoded_reply, source_cid = cbor.encode(reply), ids.cid(retained)
            # Reserving SQLite's writer can outlast either Python lock's
            # acquisition. The pair still belongs to the original live cut.
            with _bounded_statements(db, cut.budget.deadline, cut.budget.cancel) as execute:
                execute('BEGIN IMMEDIATE')
                try:
                    cut._participant_fences()
                    cut._check_current()
                    execute('CREATE TABLE IF NOT EXISTS trainer_cpu_contribution_source '
                            '(sequence INTEGER PRIMARY KEY,export_cid BLOB NOT NULL,raw BLOB NOT NULL)')
                    execute('INSERT INTO trainer_cpu_contribution VALUES (?,?,?)', (1, original, encoded_reply))
                    execute('INSERT INTO trainer_cpu_contribution_source VALUES (?,?,?)', (1, source_cid, retained))
                    if P.policy(run)['v'] >= 2:
                        fleet.state_pages.release_in_transaction(execute, body['model'], 'contribution')
                    cut._participant_fences()
                    cut._check_current()
                    execute('COMMIT')
                except BaseException:
                    db.execute('ROLLBACK')
                    raise
        # A committed preparation keeps its exact original identity even if
        # source advancement or caller expiry now prevents a current reply.
        if saved is not None and P.policy(run)['v'] >= 2:
            fleet.state_pages.forget(body['model'], owner='contribution', budget=budget)
        expiry = PAYLOAD.decode(reply['payload'])['original_deadline_unix_ms']
        budget.check()
        cut._participant_fences();cut._check_current()
        budget.check()
        require(time.time_ns()//1_000_000 < expiry, D.REFUSED_DEADLINE)
        return reply


def supervisor_pending(fleet, body, *, deadline, cancel):
    """Expose retained operation identity only; returning a packet needs recheck."""
    require(body == {},D.REFUSED_BINDING)
    budget = ReadBudget(deadline,cancel)
    with budget.locked(fleet._lock), budget.locked(fleet.journal.lock):
        db = fleet.journal.db
        with _bounded_statements(db, deadline, cancel) as execute:
            exists = execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='trainer_cpu_contribution'").fetchone()
            saved = None if exists is None else execute(
                'SELECT request FROM trainer_cpu_contribution WHERE sequence=1').fetchone()
        if saved is None:
            budget.check()
            return dict(pending=[])
        request = cbor.decode(saved[0])
        original_deadline = request.pop('deadline')
        budget.check()
        return dict(pending=[dict(body=request,deadline=original_deadline)])


def prepare_contribution(fleet,owner,range_ids,*,deadline,source_export_cid=None):
    """Actual trainer safe point; full double capture precedes supervisor signing."""
    require(type(owner) is CpuOwnerState,D.REFUSED_BINDING)
    saved = fleet.client.request('CpuContributionPending',{},deadline=deadline)['pending']
    require(type(saved) is list and len(saved) <= 1,D.REFUSED_BINDING)
    pending = saved[0] if saved else None
    expected_model = None
    if pending is not None:
        original = cbor.from_f64be(pending['deadline'])
        require(time.monotonic() < original,D.UNKNOWN_COMMIT,'original CPU contribution budget expired')
        require(deadline >= original,D.REFUSED_DEADLINE,'attempt cannot replace the original operation budget')
        deadline = original
        body = pending['body']
        expected_model = body['model']
        require(type(expected_model) is bytes and body['range_ids'] == range_ids, D.PAYLOAD_FORK,
            'CPU contribution retry changed original work')
        require(source_export_cid is None or body.get('source_export_cid') == source_export_cid, D.PAYLOAD_FORK)
    # Pending recovery above selects the exact original allocation. Spend it
    # at this outer wait too, before entering stage_capture's bounded lock.
    budget = ReadBudget(deadline, fleet.client.endpoint.cancel)
    with budget.locked(owner.backend._lock):
        # Compare the double physical capture before inventory can pin pages for a forked retry.
        first,model = stage_capture(fleet,owner,deadline=deadline,purpose='contribution',expected_model=expected_model)
        if pending is None:
            # This instant is retained in the supervisor request. Replay
            # recovers it through Pending rather than recomputing either clock.
            wall = time.time_ns()//1_000_000+max(0,int((deadline-time.monotonic())*1000))
            body = dict(model=model,range_ids=range_ids,original_deadline_unix_ms=wall)
            if source_export_cid is not None:body['source_export_cid']=source_export_cid
        reply = fleet.client.request('CpuContributionPrepare',body,deadline=deadline)
        require(reply['capture']['state_digest'] == first.state_digest and
            reply['capture']['numerical_digest'] == owner.backend.work_digest(),D.REFUSED_DIGEST)
        budget.check()
        require(time.time_ns() // 1_000_000 < body['original_deadline_unix_ms'], D.REFUSED_DEADLINE)
        return reply
