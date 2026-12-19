"""Explicit first-run native retirement protocol, with no bootstrap trust."""
from mesh.runtime.join_control_pack import require
from mesh.wire.status import DynStatus as D


POLICY = dict(v=1, mode='original-native-drain-departure-v1')
BOUNDED_POLICY = dict(v=2, mode='original-native-drain-source-clock-v2')
WORK_PREFIXES = {
    'services': ('native-replay-job/', 'native-replay-slot/', 'native-replay-observation/'),
    'grants': ('native-verification-subject/', 'native-verification-slot/',
        'native-verification-assignment/', 'native-verification-result/'),
}


def exports(run, domain, key):
    """Signed inventory selector; owning decoders authenticate every row."""
    value = run.get('native_departure') if type(run) is dict else None
    return (type(value) is dict and type(value.get('v')) is int and value in (POLICY, BOUNDED_POLICY) and
        key.startswith(WORK_PREFIXES.get(domain, ())))


def validate(run):
    from mesh.control import schema as S
    value = run.get('native_departure')
    require(type(value) is dict and set(value) == set(POLICY) and
        type(value.get('v')) is int and value in (POLICY, BOUNDED_POLICY) and
        run.get('execution_profile') == 'production' and run.get('rank_count') == 1 and
        S.is_native_owner_layout(run) and
        run.get('state_paging', {}).get('v') == 4 and
        'cpu_execution' not in run and 'cpu_ownership' not in run, D.REFUSED_POLICY)
    return value


def optional(run):
    if 'native_departure' in run:
        validate(run)


def new_work(run, policy, read, subjects):
    """A signed drain closes NEW dispatch while original completions remain.

    Call only in the original issuance CAS's source scope. Its existing policy,
    head, lease and fence compares must remain in that same transaction. A
    receipt-first retry does not enter this gate or create a replacement job.
    """
    if 'native_departure' not in run:
        return
    selected = validate(run)
    require(policy.get('native_departure') == selected, D.REFUSED_POLICY)
    from mesh.control.controls import ORDER
    from mesh.wire import cbor
    orders = cbor.decode(read(policy['orders_cid']))
    cbor.check_iarray(orders, ('participant_id',))
    for order in orders:
        ORDER.validate(order)
        if order['action'] in ('drain','stop'):
            require(order['participant_id'] != '*' and not any(
                (order['participant_id'],order['incarnation']) == subject for subject in subjects),
                D.REFUSED_STATE, 'original native drain closes new work dispatch')


def original_assignment(authority, work, request, original, current):
    """Recheck an ALREADY issued roster after a policy-only source advance.

    The original receipt pins the same signed job/manifest and issued work.
    Only the source snapshot revision can differ. Every original own row,
    geometry, run and composer binding must still match, and the caller keeps
    all current owner/capability/head/lease/fence compares in its completion CAS.
    """
    from mesh.control import txn as T, schema as S
    from mesh.data.native_verification import NativeVerificationWork, receipt
    from mesh.runtime.owner_assignment import BlockAssignment
    from mesh.wire import cbor
    validate(authority.ro)
    require(type(work) is NativeVerificationWork and work.request == request, D.REFUSED_RECEIPT)
    a = work.validate(authority.ro)
    key = S.rest('native-verification-assignment',a['participant_id'],a['incarnation'],a['sequence'])
    q = T.q_key('native-verification-issue',a['participant_id'],a['incarnation'],a['sequence'])
    row,_ = authority.store.get(authority.p.key(key))
    issued,_ = authority.store.get(authority.p.key('op/'+q))
    require(row is not None and row.value == cbor.encode(dict(request=work.request,assignment=work.assignment))
        and issued is not None and issued.value == work.authorization, D.REFUSED_RECEIPT)
    out = receipt(issued,q,dict(request=work.request),authority.binding,key)
    require(out.ok, out.status)
    previous = BlockAssignment.from_bytes(original)
    require(0 < previous.revision <= current.revision and
        previous.binding == current.binding == S.binding_of(authority.ro) and
        previous.geometry == current.geometry and previous.composer_map == current.composer_map and
        all(previous.own(block) == current.own(block) for block in current.geometry.blocks),
        D.REFUSED_PREDECESSOR, 'issued native work cannot follow a changed original owner roster')
