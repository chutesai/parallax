"""The original productive masks and terminal G inputs for a native N contribution."""
from mesh.control.native_training_source import SOURCE
from mesh.runtime.join_control_pack import require
from mesh.wire import ids
from mesh.wire.status import DynStatus as D


def measure(cut, source, assignment, job, observed, effect, *, retain=None):
    """The caller has verified this services T58, signed training and independent G result."""
    mask = assignment['mask']
    require(len(mask) == assignment['input_tokens'] == job['batch']['rows'] * 4096
            and sum(mask) == observed['actual_tokens'], D.REFUSED_DIGEST)
    parts = {}
    for sample in job['batch']['samples']:
        parts.setdefault(sample['range_id'], set()).add(sample['part'])
    receipts = {}
    for rid, indices in parts.items():
        cut.budget.check()
        work = cut.terminal_work(rid, sorted(indices))
        require(work.head_cid == cut.head_cid, D.HEAD_BELOW_FLOOR)
        require(len(work.records) == 1 + len(indices), D.REFUSED_RECEIPT)
        if retain is not None:
            retain(work.grant_raw)
            for receipt in work.records[1:]:
                retain(receipt.raw)
        for part, receipt in zip(sorted(indices), work.records[1:], strict=True):
            receipts[rid, part] = dict(range_id=rid, part=part, grant=ids.cid(work.grant_raw),
                                       complete=ids.cid(receipt.raw))
    order = dict.fromkeys((sample['range_id'], sample['part']) for sample in job['batch']['samples'])
    terminals = [receipts[key] for key in order]
    require(terminals, D.REFUSED_RECEIPT)
    return dict(v=1, job=assignment['job_cid'], sequence=source['sequence'], mask=ids.cid(mask),
                input_tokens=len(mask), actual_tokens=observed['actual_tokens'], terminals=terminals,
                source_head=source['source_head_cid'], source_vector=source['source_vector_cid'],
                services_source=ids.cid(SOURCE.encode(source)), training=source['training_cid'],
                receipt=ids.cid(effect.raw), expires=job['expiry_unix_ms'])


def verify(origin, receipt, inputs, signed_job, sequence):
    from mesh.wire import envelope

    validate(origin)
    job = envelope.open_envelope(signed_job)['_body']
    require(origin['receipt'] == ids.cid(receipt['receipt']) and origin['training'] == receipt['training_cid']
            and origin['job'] == receipt['job_cid'] == ids.cid(signed_job)
            and type(origin['sequence']) is int and origin['sequence'] == job['sequence'] == sequence
            and type(origin['expires']) is int and origin['expires'] == job['expiry_unix_ms']
            and inputs['batch_digest'] == job['batch']['batch_digest']
            and origin['mask'] == ids.cid(inputs['mask'])
            and type(origin['input_tokens']) is int and origin['input_tokens'] == len(inputs['mask'])
            and type(origin['actual_tokens']) is int and origin['actual_tokens'] == sum(inputs['mask']),
            D.REFUSED_DIGEST)
    parts = list(dict.fromkeys((item['range_id'], item['part']) for item in job['batch']['samples']))
    rows = origin['terminals']
    require([(r['range_id'], r['part']) for r in rows] == parts
            and list(dict.fromkeys(r['grant'] for r in rows)) == inputs['grant_cids']
            and [r['complete'] for r in rows] == inputs['completion_source_cids'], D.REFUSED_RECEIPT)


def validate(origin):
    fields = {'v', 'job', 'sequence', 'mask', 'input_tokens', 'actual_tokens', 'terminals',
              'source_head', 'source_vector', 'services_source', 'training', 'receipt', 'expires'}
    require(type(origin) is dict and set(origin) == fields and type(origin['v']) is int and origin['v'] == 1
            and all(ids.is_cid(origin[key]) for key in
                    ('job','mask','source_head','source_vector','services_source','training','receipt'))
            and type(origin['sequence']) is int and origin['sequence'] > 0 and type(origin['expires']) is int
            and origin['expires'] > 0 and type(origin['input_tokens']) is int and type(origin['actual_tokens']) is int
            and 0 <= origin['actual_tokens'] <= origin['input_tokens'] <= 16 * 4096
            and type(origin['terminals']) is list and 0 < len(origin['terminals']) <= 16, D.REFUSED_DIGEST)
    for part in origin['terminals']:
        require(type(part) is dict and set(part) == {'range_id','part','grant','complete'}
                and ids.is_hex32(part['range_id']) and type(part['part']) is int and part['part'] >= 0
                and ids.is_cid(part['grant']) and ids.is_cid(part['complete']), D.REFUSED_RECEIPT)
