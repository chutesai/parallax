"""Retain the signed measurement and issuer documents cited by a native member."""
from mesh.control import schema as S
from mesh.runtime.join_control_pack import require
from mesh.wire import cbor, envelope, ids
from mesh.wire.status import DynStatus as D


def dependencies(row, run, fetch, *, current_policy_cid=None):
    documents = {}

    def add(cid, name):
        if cid in documents:
            previous, raw = documents[cid]
            require(previous == name, D.REFUSED_BINDING)
            return raw
        raw = fetch(cid)
        require(raw is not None, D.RETRY_UNAVAILABLE)
        require(type(raw) is bytes and ids.cid(raw) == cid, D.REFUSED_DIGEST)
        require(len(raw) <= S.BULK_BYTES, D.REFUSED_LIMIT)
        documents[cid] = name, raw
        return raw

    source = S.OWNER_CAPABILITY_SOURCE.decode(row['row'])
    require(row['k'] == 'owner-evidence/' + source['participant_id'] and
            S.binding_of(source) == S.binding_of(run) and
            source['capability_limits_cid'] == run['capability_limits'], D.REFUSED_BINDING)

    vector_objects(source['dependencies'], run, add)
    signed = add(source['evidence_cid'], 'owner-capability-evidence')
    require(ids.sha256(signed) == source['evidence_digest'], D.REFUSED_DIGEST)
    if current_policy_cid is not None:
        policy_raw = add(source['policy_cid'], 'policy-copy')
        require(S.binding_of(S.POLICY_COPIES.decode(policy_raw)) == S.binding_of(run), D.WRONG_RUN)
    return documents


def vector_objects(root, run, add):
    def vector(cid):
        entries = cbor.decode(add(cid, 'source-dependency-vector'))
        S.dependency_vector_bytes(entries)
        return {(item['cid'], item['record']) for item in entries}

    dependencies = vector(root)
    for cid, name in sorted(dependencies):
        raw = add(cid, name)
        if name == 'qualified-issuer-source':
            issuer = S.QUALIFIED_ISSUER_SOURCE.decode(envelope.open_envelope(raw)['body'])
            require(S.binding_of(issuer) == S.binding_of(run), D.WRONG_RUN)
            for nested_cid, label in sorted(vector(issuer['dependencies'])):
                add(nested_cid, label)
