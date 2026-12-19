"""Import the actual successor readbacks under the same authority as the original prepared state."""
from types import SimpleNamespace

from mesh.control import schema as S, txn as T
from mesh.control.native_faa_paging import productive_version
from mesh.runtime.backbone.dyn_handlers.publication import faa_receipt_set, RECEIPT_SET
from mesh.runtime.indexer_faa_authority import _verify_copy_commitments
from mesh.runtime.join_control_pack import require
from mesh.runtime.native_faa_round_replica import verify_preparation
from mesh.runtime.native_training_reads import pin_local_versions
from mesh.wire import ids
from mesh.wire.status import DynStatus as D


def decision(name, metadata, receipts, subject):
    version = RECEIPT_SET.decode(receipts)['version']
    return (T.q_key('native-faa-round-import', name, version),
            T.payload_hash(dict(name=name, metadata=metadata, receipt_set=receipts,
                                participant_id=subject[0], incarnation=subject[1])))


def import_copies(issuer, service, ctx, metadata, receipts, budget):
    name, source = issuer.name, issuer.source
    runtime, home = source.r, source.p
    require(type(metadata) is bytes and len(metadata) <= S.CONTROL_BYTES and type(receipts) is list
            and len(receipts) == 2, D.REFUSED_BINDING)
    copies = faa_receipt_set(runtime.ro, metadata, receipts)
    version = productive_version(runtime.ro, copies['version'])
    require(copies['object_id'] == name, D.REFUSED_BINDING)
    raw = RECEIPT_SET.encode(copies)
    subject = ctx.participant_id, ctx.incarnation
    q, digest = decision(name, metadata, raw, subject)
    scope = 'native-faa-round-import.'+name
    replay = 'replay/index/'+scope
    rk = f'receipt/faa/{name}/{version}'
    replica_keys = [S.rest('relay-copy', peer) for peer in copies['replica_ids']]
    def build(reads):
        def receive(verified, parts, index, current, owner):
            require(subject == owner and ids.participant_id(ctx.signer_key) == subject[0], D.REFUSED_ROLE)
            tx = issuer.authority(budget, committed=True)._base_tx(reads)
            tx.compares.extend(current())
            service.authorize(tx, reads, *subject)
            service._package(reads, ctx.package_digest)
            class Rows:
                def get(self, k):
                    return SimpleNamespace(value=raw) if k == rk else reads.get(k)
            _verify_copy_commitments(Rows(), name=name, version=version, record=verified.body,
                                     binding=S.binding_of(runtime.ro), read_blob=runtime._publication_blob)
            for k in replica_keys:
                tx.row(k, reads.get(k))
            tx.absent(rk).put(rk, raw)
            tx.charge_replay(scope, reads.get(replay), live_window=runtime.ro['replay_window_keys'],
                             source_lineage=runtime.ro['lineage_id'])
            tx.receipt(q, digest, 'OK', runtime.ro)
            pin_local_versions(tx, reads)
            budget.check()
            return tx
        return verify_preparation(source, metadata, budget=budget, copy=receive)
    keys = ['policy', issuer.guard.suffix, rk, replay, *replica_keys, *service.auth_keys(*subject)]
    with runtime.store.request_deadline(budget.deadline), runtime.store.request_cancellation(budget.cancel):
        return T.commit(runtime.store, home, q=q, phash=digest, read_suffixes=keys, build=build, attempts=1,
                        deadline=budget.deadline)
