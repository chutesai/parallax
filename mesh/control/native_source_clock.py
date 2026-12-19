"""Signed native departure v2: atomic source-change synchronization.

Every Q-governed mutation of the protected original source rows stamps a small
partition-local clock in the SAME transaction. It is metadata, not a new
receipt or source authority. A retiring reader checks the full original source
and compares the clock's MOD and bytes (or absence) in its members effect.
Old departure/CPU/v1 transactions retain their exact operation sets.
"""
from mesh.control import schema as S
from mesh.control.client import Put
from mesh.control.native_departure_policy import BOUNDED_POLICY
from mesh.runtime.join_control_pack import require
from mesh.wire import cbor, ids
from mesh.wire.status import DynStatus as D


KEY = 'native-source-clock'
DOMAINS = ('ownership', 'grants', 'services')
CLOCK = S.Schema(KEY, (S.F('v', S.UINT), *S.context_fields(),
    S.F('run_object_cid', S.CID), S.F('writes_digest', S.DIGEST)), version=1)
PROTECTED = {
    'ownership': ('own/', 'xfer/', 'head/', 'ready/', 'receipt/', 'terminal-slot/', 'fence/',
        'src/member/', 'source/member/'),
    'grants': ('range/', 'grant-index/', 'native-verification-', 'native-canonical-checkpoint/',
        'op/native-verification-', 'op/native-checkpoint.', 'native-training/',
        'native-training-progress/', 'native-training-commitment/',
        'op/native-training.', 'op/native-training-commit.', 'fence/'),
    'services': ('native-replay-job/', 'native-replay-slot/', 'native-replay-observation/',
        'op/native-replay-', 'fence/'),
}


def protected(domain, key):
    # The head publisher itself changes heads/current AFTER exporting its source
    # revision. That metadata cannot advance this semantic source clock.
    return key == 'policy' or key.startswith(PROTECTED.get(domain, ()))


def configure(tx, policy):
    if policy.get('native_departure') == BOUNDED_POLICY and tx.p.domain in DOMAINS:
        # POLICY_COPIES already validates the closed version and production
        # selection. The original Q/route/genesis/CAS checks still apply.
        tx._native_source_clock = dict(v=1, **S.binding_of(policy),
            run_object_cid=policy['run_object_cid'])


def finalize(tx):
    binding = getattr(tx, '_native_source_clock', None)
    if binding is None or not tx.success:
        return
    original = [o for o in tx.success if o.key != tx.p.key(KEY)]
    if not any(protected(tx.p.domain, S.Partition.suffix_of(tx.p, op.key)) for op in original):
        return
    for op in original:
        if isinstance(op, Put) and protected(tx.p.domain, S.Partition.suffix_of(tx.p, op.key)):
            require(op.lease == 0, D.REFUSED_AUTH, 'native persistent sources cannot expire outside their effect')
    writes = [dict(kind='put', key=o.key, value=o.value, lease=o.lease) if isinstance(o, Put) else
        dict(kind='delete', key=o.key, **({} if o.range_end is None else dict(range_end=o.range_end)))
        for o in original]
    value = CLOCK.encode(dict(binding, writes_digest=ids.sha256(cbor.encode(writes))))
    markers = [i for i, op in enumerate(tx.success) if op.key == tx.p.key(KEY)]
    if markers:
        require(len(markers) == 1, D.REFUSED_BINDING)
        tx.success[markers[0]] = Put(tx.p.key(KEY), value)
    else:
        tx.put(KEY, value)


def conjoin(tx, runtime, cut):
    """Validate the original COMPLETE sources, then pin their live clocks.

    Current keys and clocks are read at ONE actual physical revision, including
    absent clocks before the first version-two source mutation. Deletion of a
    persistent row is also a stamped mutation. Lease-backed auth is separately
    compared by the caller; no source lease can replace its original predicate.
    """
    from mesh.control import txn as T
    from mesh.control.native_departure_policy import validate
    require(validate(runtime.ro) == BOUNDED_POLICY, D.REFUSED_POLICY)
    parts = [S.Partition(runtime.ro['run_id'], s['domain'], s['partition'])
        for s in cut._sources if s['domain'] in DOMAINS]
    clocks, revision = runtime.store.get_many([p.key(KEY) for p in parts])
    for p in parts:
        cut.budget.check()
        source = cut._source(p.domain, p.partition)
        rows, actual_revision = runtime.store.range_prefix(p.prefix, revision=revision)
        require(actual_revision == revision, D.HEAD_BELOW_FLOOR)
        current = {p.suffix_of(row.key):row for row in rows}
        expected = {k:raw for (d,home,k),raw in cut._rows.items() if (d,home) == (p.domain,p.partition)}
        for key, raw in expected.items():
            if not protected(p.domain, key):
                continue
            row = current.get(key)
            require(row is not None and row.value == raw and row.mod_revision <= source['revision'],
                D.HEAD_BELOW_FLOOR, 'native original source changed: '+p.label+'/'+key)
            require(row.lease == 0, D.REFUSED_AUTH)
        require({k for k in current if protected(p.domain, k)} ==
            {k for k in expected if protected(p.domain, k)}, D.HEAD_BELOW_FLOOR,
            'native original source inventory changed')
        row = clocks[p.key(KEY)]
        if row is not None:
            value = CLOCK.decode(row.value)
            require(S.binding_of(value) == cut.binding and row.lease == 0 and
                value['run_object_cid'] == ids.cid(runtime.plan.run_object_env) and
                row.mod_revision <= source['revision'], D.HEAD_BELOW_FLOOR)
        tx.compares.extend(T.Txn(p).row(KEY, row).compares)
    cut.budget.check()
