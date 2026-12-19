"""Closed native work inventory required before departure can prove absence.

The optional signed departure protocol exports ORIGINAL services/G work rows,
including in-flight slots. Old inventories stay unchanged. This decoder checks
their own submit/assignment/result receipts; it cannot grant numerical credit.
"""
from mesh.control import members as M, schema as S, txn as T
from mesh.control import native_replay_job as J
from mesh.control.native_departure_policy import validate, exports
from mesh.runtime.join_control_pack import require
from mesh.wire import cbor, envelope, ids
from mesh.wire.status import DynStatus as D


def validate_source(element, run, source_rows):
    from mesh.data.native_verification import NativeVerificationWork, receipt_body
    validate(run)
    domain, key, raw = (element[k] for k in ('domain','k','row'))
    require(element['partition'] == '0' and exports(run,domain,key) and type(source_rows) is list,
        D.REFUSED_BINDING)
    rows = {(e['domain'],e['partition'],e['k']):e['row'] for e in source_rows}
    require(len(rows) == len(source_rows), D.REFUSED_DUPLICATE)
    def get(d,k):
        value = rows.get((d,'0',k))
        require(type(value) is bytes, D.REFUSED_RECEIPT, 'original native work source row missing')
        return value
    def member(pid):
        value = M.PARTICIPANT_RECORD.decode(get('members',S.rest('part',pid)))
        require(value['participant_id'] == ids.participant_id(value['node_pubkey']) == pid, D.REFUSED_SIGNATURE)
        return value
    def receipt(d,kind,job,payload,affected):
        q = T.q_key(kind,job['participant_id'],job['incarnation'],job['sequence'])
        value = receipt_body(get(d,'op/'+q),q,run,affected)
        require(value['payload_hash'] == T.payload_hash(payload), D.REFUSED_RECEIPT)
        return get(d,'op/'+q)
    def replay(context_raw):
        context = cbor.decode(context_raw)
        require(type(context) is dict and set(context) == {'job','join_certificate','worker_join_certificate'} and
            all(type(v) is bytes and 0 < len(v) <= S.CONTROL_BYTES for v in context.values()), D.REFUSED_BINDING)
        body = J.job(envelope.open_envelope(context['job'])['_body'],run)
        envelope.verify(J.JOB,context['job'],member(body['participant_id'])['node_pubkey'])
        original_key = S.rest('native-replay-job',body['participant_id'],body['incarnation'],body['sequence'])
        require(get('services',original_key) == context_raw, D.PAYLOAD_FORK)
        receipt('services','native-replay-submit',body,dict(kind='native-replay-submit',**context),original_key)
        return context,body
    def assigned(value_raw):
        value = cbor.decode(value_raw)
        require(type(value) is dict and set(value) == {'request','assignment'} and
            all(type(v) is bytes and v for v in value.values()), D.REFUSED_BINDING)
        context = cbor.decode(value['request'])
        require(type(context) is dict and all(k in context for k in
            ('job','join_certificate','worker_join_certificate')), D.REFUSED_BINDING)
        job = J.job(envelope.open_envelope(context['job'])['_body'],run)
        envelope.verify(J.JOB,context['job'],member(job['participant_id'])['node_pubkey'])
        q = T.q_key('native-verification-issue',job['participant_id'],job['incarnation'],job['sequence'])
        original_key = S.rest('native-verification-assignment',job['participant_id'],job['incarnation'],job['sequence'])
        require(get('grants',original_key) == value_raw, D.PAYLOAD_FORK)
        authorization = get('grants','op/'+q)
        work = NativeVerificationWork(value['request'],value['assignment'],authorization)
        a = work.validate(run)
        receipt('grants','native-verification-issue',job,dict(request=value['request']),original_key)
        return work,a,context
    def reference(value_raw, name):
        value = cbor.decode(value_raw)
        require(type(value) is dict, D.REFUSED_BINDING)
        return ids.cid(value.get(name,b''))
    if domain == 'services':
        if key.startswith('native-replay-slot/'):
            value = cbor.decode(raw)
            require(type(value) is dict and set(value) == {'job_cid'} and ids.is_cid(value['job_cid']), D.REFUSED_BINDING)
            matches = [v for (d,p,k),v in rows.items() if (d,p) == ('services','0') and
                k.startswith('native-replay-job/') and reference(v,'job') == value['job_cid']]
            require(len(matches) == 1, D.REFUSED_RECEIPT)
            _,job = replay(matches[0])
            require(key == S.rest('native-replay-slot',job['worker_pid'],job['worker_inc']) and
                ('services','0',S.rest('native-replay-observation',job['participant_id'],job['incarnation'],job['sequence']))
                    not in rows, D.REFUSED_PREDECESSOR)
        elif key.startswith('native-replay-job/'):
            _,job = replay(raw)
            require(key == S.rest('native-replay-job',job['participant_id'],job['incarnation'],job['sequence']),
                D.REFUSED_BINDING)
        else:
            parts = key.split('/')
            require(len(parts) == 4 and parts[-1].isdecimal(), D.REFUSED_BINDING)
            context,job = replay(get('services','native-replay-job/'+'/'.join(parts[1:])))
            J.observation(envelope.verify(J.OBSERVATION,raw,member(job['worker_pid'])['node_pubkey']).body,context['job'])
            require(key == S.rest('native-replay-observation',job['participant_id'],job['incarnation'],job['sequence']),
                D.REFUSED_BINDING)
            receipt('services','native-replay-result',job,dict(kind='native-replay-result',observation=raw,**context),key)
    else:
        if key.startswith(('native-verification-slot/','native-verification-subject/')):
            value = cbor.decode(raw)
            require(type(value) is dict and set(value) == {'assignment_cid'} and
                ids.is_cid(value['assignment_cid']), D.REFUSED_BINDING)
            matches = [v for (d,p,k),v in rows.items() if (d,p) == ('grants','0') and
                k.startswith('native-verification-assignment/') and
                reference(v,'assignment') == value['assignment_cid']]
            require(len(matches) == 1, D.REFUSED_RECEIPT)
            _,a,_ = assigned(matches[0])
            worker = key.startswith('native-verification-slot/')
            expected = S.rest('native-verification-slot',a['verifier_pid'],a['verifier_inc']) if worker else \
                S.rest('native-verification-subject',a['participant_id'],a['incarnation'])
            require(key == expected and (not worker or
                ('grants','0',S.rest('native-verification-result',a['participant_id'],a['incarnation'],a['sequence']))
                    not in rows), D.REFUSED_PREDECESSOR)
        elif key.startswith('native-verification-assignment/'):
            _,a,_ = assigned(raw)
            require(key == S.rest('native-verification-assignment',a['participant_id'],a['incarnation'],a['sequence']),
                D.REFUSED_BINDING)
        else:
            value = cbor.decode(raw)
            require(type(value) is dict and set(value) == {'v',*S.binding_of(run),'assignment','authorization','observation'}
                and type(value['v']) is int and value['v'] == 1 and S.binding_of(value) == S.binding_of(run),
                D.REFUSED_BINDING)
            parts = key.split('/')
            require(len(parts) == 4 and parts[-1].isdecimal(), D.REFUSED_BINDING)
            work,a,context = assigned(get('grants','native-verification-assignment/'+'/'.join(parts[1:])))
            require(value['assignment'] == work.assignment and value['authorization'] == work.authorization and
                key == S.rest('native-verification-result',a['participant_id'],a['incarnation'],a['sequence']),
                D.REFUSED_BINDING)
            observed = J.observation(envelope.verify(J.OBSERVATION,value['observation'],
                member(a['verifier_pid'])['node_pubkey']).body,context['job'])
            require(observed['before'] == a['before'] and observed['batch_digest'] == a['batch_digest'] and
                observed['actual_tokens'] == sum(a['mask']), D.REFUSED_DIGEST)
            receipt('grants','native-verification-complete',a,dict(work=work.encode(),result=value['observation']),key)
