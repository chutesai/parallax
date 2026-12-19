"""Read and verify original operations in an authenticated snapshot."""
from mesh.control import schema as S, txn as T
from mesh.runtime.committed_reads import require
from mesh.wire.status import DynStatus as D


def committed_receipt_bytes(rows, domain_name, partition_name, q, transaction, *, revision=None):
    # A T63 archive preserves the original receipt bytes. Look in the same
    # signed snapshot for both locations and require a single decision.
    live_key = S.rest('op', q)
    archive = S.rest('replay', 'archive', T.archive_bucket(q)) + '/'
    matches = []
    for (domain, partition, key), raw in rows.items():
        if (domain, partition) != (domain_name, partition_name):
            continue
        if key == live_key:
            matches.append(raw)
        elif key.startswith(archive):
            for entry in T.decode_archive_page(raw):
                if entry['q'] == q:
                    require(revision is None or entry['revision'] == revision, D.REFUSED_RECEIPT,
                        f'{transaction} archived revision differs from imported acknowledgement')
                    matches.append(entry['receipt'])
    require(len(matches) == 1, D.REFUSED_RECEIPT, f'expected one committed {transaction} receipt')
    return matches[0]


def verify_receipt_effects(raw, binding, q, digest, affected, transaction):
    receipt = S.OPERATION_RECEIPT.decode(raw)
    require(S.binding_of(receipt) == binding and receipt['q'] == q
        and receipt['result'] == 'OK' and receipt['payload_hash'] == digest
        and affected.issubset(receipt['affected_keys'])
        and receipt['decision_digest'] == T.payload_hash({k: receipt[k] for k in
            ('q', 'payload_hash', 'result', 'affected_keys')}),
        D.REFUSED_RECEIPT, f'{transaction} receipt differs from the original operation')
    return receipt
