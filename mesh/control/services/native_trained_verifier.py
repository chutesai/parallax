"""Original replicas election for the first trained native fold (E sequence two)."""
import time

from mesh.control import schema as S, txn as T
from mesh.control.services.native_initial_verifier import selection
from mesh.runtime.join_control_pack import require
from mesh.wire import ids
from mesh.wire.status import DynStatus as D


def keys(run_cid, block):
    q = T.q_key('native-trained-verifier', run_cid.hex(), block, 1, 2)
    return (S.rest('proof-trained-assignment', block, 1, 2),
            S.rest('proof-trained-assignment-source', block, 1, 2), 'op/'+q)


def receipt(reads, initial, block, parent, assignment, context):
    """Authenticate the independent immutable cohort, including same-byte replacements."""
    ak, sk, rk = keys(initial.run_cid, block)
    a, s = reads.get(ak), reads.get(sk)
    require(a is not None and s is not None and (a.value, s.value) == (assignment, context),
            D.REFUSED_RECEIPT)
    phash = _check_receipt(initial.run, (ak, sk, rk), ids.cid(parent), assignment, context,
                           reads.decoded(rk, S.OPERATION_RECEIPT))
    if type(reads) is T.Reads:
        rev = reads.get(rk).create_revision
        require(all(row.lease == 0 and row.version == 1 and row.create_revision == row.mod_revision == rev
                    for row in (a, s, reads.get(rk))), D.REFUSED_RECEIPT)
    return phash


def _check_receipt(run, paths, parent_cid, assignment, context, stored):
    ak, sk, rk = paths
    phash = T.payload_hash(dict(parent_cid=parent_cid, assignment=assignment, source=context))
    require(stored is not None and S.binding_of(stored) == S.binding_of(run)
            and (stored['q'], stored['payload_hash'], stored['result']) == (rk[3:], phash, 'OK')
            and {ak, sk} <= set(stored['affected_keys'])
            and stored['decision_digest'] == T.payload_hash({k: stored[k] for k in
                ('q', 'payload_hash', 'result', 'affected_keys')}), D.REFUSED_RECEIPT)
    return phash


def validate_source(element, run, records):
    from mesh.runtime.native_first_proof import PUBLICATION_TIME, time_key
    require(element['domain'] == 'ownership' and element['partition'] == '0'
            and run.get('native_initialization', {}).get('v') == 3 and 'native_fold_round' in run
            and records is not None, D.REFUSED_POLICY)
    path = element['k'].split('/')
    n_blocks = int((run.get('geometry') or {}).get('B', 128))
    require(len(path) == 4 and path[1].isascii() and path[1].isdigit() and
            len(path[1]) <= 4 and str(int(path[1])) == path[1] and int(path[1]) < max(128, n_blocks), D.REFUSED_BINDING)
    block = int(path[1])
    rows = {r['k']: r['row'] for r in records if (r['domain'], r['partition']) == ('ownership', '0')}
    require(time_key(block) in rows, D.REFUSED_RECEIPT)
    stamp = PUBLICATION_TIME.decode(rows[time_key(block)])
    paths = keys(stamp['run_object_cid'], block)
    ak, sk, rk = paths
    require(stamp['v'] == 2 and S.binding_of(stamp) == S.binding_of(run) and stamp['block'] == block
            and element['k'] in (ak, sk) and all(k in rows for k in paths), D.REFUSED_RECEIPT)
    assignment = S.ASSIGNMENT_EVIDENCE.decode(rows[ak])
    context = S.ASSIGNMENT_CUT.decode(rows[sk])
    owner = run['native_initialization']['owners'][block]
    verifier = next((v for v in run['native_initialization']['owners']
                     if v['participant_id'] == assignment['verifier_pid'] and v['incarnation'] == assignment['verifier_inc']), None)
    require(verifier is not None and S.binding_of(assignment) == S.binding_of(context) == S.binding_of(run)
            and (assignment['owner_pid'], assignment['owner_inc'], assignment['owner_operator'], assignment['owner_asn'])
                == tuple(owner[k] for k in ('participant_id', 'incarnation', 'operator_id', 'asn'))
            and verifier['participant_id'] != owner['participant_id'] and verifier['operator_id'] != owner['operator_id']
            and verifier['asn'] != owner['asn'] and verifier['participant_id'] in run['verification_policy']['trusted_verifiers']
            and (assignment['verifier_operator'], assignment['verifier_asn']) == (verifier['operator_id'], verifier['asn'])
            and assignment['source_cid'] == ids.cid(rows[sk]) and assignment['policy_cid'] == ids.cid(S.RUN_OBJECTS.encode(run))
            and assignment['object_id'] == context['object_id'] == str(block) and assignment['term'] == context['term'] == 1
            and (context['kind'], context['sequence'], context['role'], context['generation'], context['verifier_class'])
                == ('fold', 2, 'verifier', run['standby_policy']['standby_generation'], run['recompute_policy']['canonical_class']),
            D.REFUSED_BINDING)
    _check_receipt(run, paths, ids.CID_PREFIX + stamp['head_digest'], rows[ak], rows[sk], S.OPERATION_RECEIPT.decode(rows[rk]))


def assign(actor, block):
    end = time.monotonic() + actor.initial.run['limits']['rpc_query_deadline_ms'] / 1000
    with actor.store.request_deadline(end):
        return _assign(actor, block)


def _assign(actor, block):
    from mesh.control.native_fold_policy import recipient
    from mesh.runtime.backbone.dyn_handlers.publication import HEAD, OWN
    from mesh.runtime.fleet_native_verified_base import read as verified_base, keys as base_keys
    from mesh.runtime.native_ready_publication import keys as member_keys
    initial, service = actor.initial, actor.service
    verifier, assignment, context = selection(initial, block, sequence=2)
    pid, inc = verifier['participant_id'], verifier['incarnation']
    owner = initial.owners[block]
    ak, sk, rk = keys(initial.run_cid, block)
    relay_b, ok, xk = (S.rest(prefix, block) for prefix in ('head', 'own', 'xfer'))
    prior = T.read(actor.store, actor.p, [relay_b, ak, sk, rk])
    require(prior.get(relay_b) is not None, D.RETRY_UNAVAILABLE)
    parent = prior.get(relay_b).value
    head = HEAD.decode(parent)
    require((head['block'], head['term'], head['fold_seq']) == (block, 1, 1), D.REFUSED_PREDECESSOR)
    if prior.get(rk) is not None:
        phash = receipt(prior, initial, block, parent, assignment, context)
        return T._receipt_outcome(prior.get(rk), phash, prior.revision)
    phash = T.payload_hash(dict(parent_cid=ids.cid(parent), assignment=assignment, source=context))
    scope = T.q_key('native-trained-verifier', block)
    replay = S.rest('replay', 'index', scope)
    read_keys = (*base_keys(service, head), *member_keys(pid), *member_keys(owner['participant_id']),
                 *service.auth_keys(pid, inc), *service.auth_keys(owner['participant_id'], owner['incarnation']),
                 rk, ak, sk, xk, replay)

    def build(reads):
        tx = initial.home_transaction(service, reads, actor.guard, role='replicas', trained_verifier=True)
        own = reads.decoded(ok, OWN)
        require(own is not None and (own['block'], own['term'], own['state'], own['holder_pid'], own['holder_inc'])
                == (block, 1, 'ACTIVE', owner['participant_id'], owner['incarnation'])
                and reads.get(xk) is None and reads.get(relay_b) is not None and reads.get(relay_b).value == parent,
                D.REFUSED_PREDECESSOR)
        holder = initial.authorize(service, tx, reads, block)
        member = initial.authorize(service, tx, reads, verifier['block'])
        recipient(initial.run, initial.fetch, participant_id=pid, incarnation=inc,
                  package_digest=member['package_digest'], capacity_class=member['capacity_class'])
        verified_base(service, tx, reads, parent, publisher_pubkey=holder['node_pubkey'])
        tx.absent(xk).absent(ak).absent(sk).put(ak, assignment).put(sk, context)
        tx.charge_replay(scope, reads.get(replay), live_window=initial.run['replay_window_keys'],
                         source_lineage=initial.run['lineage_id'])
        tx.receipt(rk[3:], phash, 'OK', S.binding_of(initial.run))
        tx.compares[:] = list(dict.fromkeys(tx.compares))
        return tx

    return T.commit(actor.store, actor.p, q=rk[3:], phash=phash, read_suffixes=tuple(dict.fromkeys(read_keys)),
                    build=build, attempts=1)
