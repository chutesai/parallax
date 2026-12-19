"""Full accepted F/FAA/READY sources pinned in the original T-46.G CAS."""
import time
from dataclasses import dataclass
from types import SimpleNamespace

from mesh.control import members as M,schema as S, txn as T
from mesh.control.client import Cmp
from mesh.control.services.genesis_producers import GenesisProducers
from mesh.runtime.backbone.dyn_handlers import publication as E
from mesh.runtime.cpu_trunk_seed import pin_rows, seed_q, snapshots, same_cluster
from mesh.runtime.join_control_pack import require
from mesh.wire import envelope, ids
from mesh.wire.status import DynStatus as D


@dataclass(frozen=True)
class CpuReadinessCut:
    source: object
    proof_cid: bytes
    compares: tuple
    training_started_unix_ms: int


class CpuReadinessSources:
    def __init__(self, runtime, ownership):
        same_cluster(runtime)
        self.r, self.ownership = runtime, ownership

    def faa_genesis_committed(self, store, run_id, name):
        from mesh.runtime.indexer_faa_authority import faa_genesis_committed, FaaContracts
        require(store is self.r.store and run_id == self.r.ro['run_id'], D.WRONG_RUN)
        deadline = time.monotonic() + self.r.ro['limits']['rpc_query_deadline_ms'] / 1000
        with store.request_deadline(deadline):
            return faa_genesis_committed(store, run_id, name, read_blob=self.r._publication_blob,
                contracts=FaaContracts.from_control(2))

    def __call__(self, signed, body):
        from mesh.runtime.backbone.dyn_relay.composition import RelayReadKeeper
        from mesh.runtime.committed_reads import CommittedReads
        r = self.r
        deadline = time.monotonic() + r.ro['limits']['rpc_query_deadline_ms'] / 1000
        with r._head_lock, r.store.request_deadline(deadline):
            keeper = RelayReadKeeper(r)
            pid = r.ro['cpu_ownership']['initial_holder']
            cut = CommittedReads(keeper, fetch=r.sink.required_get)._cut(binding=r.binding,
                participant_id=pid, incarnation=1, deadline=deadline)
            reads = SimpleNamespace(keeper=keeper, binding=r.binding, participant_id=pid, incarnation=1)
            sources = GenesisProducers(reads, trunk_readiness=snapshots)
            require(S.binding_of(body) == cut.binding and body == S.READINESS_PROOF.decode(envelope.verify(
                'readiness-proof', signed, r.plan.control_service_pubkey).body_bytes)
                and body['source_vector_digest'] == ids.sha256(cut.blob(cut._bundle['source_vector_cid'])),
                D.REFUSED_RECEIPT, 'readiness proof is not the current accepted source cut')
            sources.opening_inputs(cut)
            sources.validate_readiness(cut, signed)
            keys = [('members', '0', 'pterm/' + pid), ('members', '0', 'part/' + pid)]
            # Exact source inventory of the owning validators above. These
            # are live original quorum rows, not fabricated snapshot MODs.
            for entry in body['entries']:
                block, home = entry['block'], cut._home(entry['block'])
                ready = S.ownership_schema('ready', r.ro).decode(envelope.open_envelope(
                    cut.blob(entry['ready_cid']))['body'])
                key = S.rest('receipt', 'ready', block, ready['attempt_id'])
                receipt = cut.record('ownership', key, E.RECEIPT_SET).value
                keys += [('ownership', home, k) for k in (f'own/{block}', f'head/{block}',
                    S.rest('ready', block, ready['attempt_id']), key,
                    'assignment/0/1', 'op/' + T.q_key('genesis-assignment', 0, 1),
                    'cpu-owner-bootstrap', 'op/' + T.q_key('cpu-owner-bootstrap', ids.cid(self.ownership.raw).hex()))]
                keys += [('ownership', home, S.rest('relay-copy', peer)) for peer in receipt['replica_ids']]
            keys += [('services', '0', k) for k in ('opening-source',
                'op/' + T.q_key('opening-source', ids.cid(self.ownership.policy.signed).hex()))]
            for name in ('indexer', 'router'):
                require(self.faa_genesis_committed(r.store, r.ro['run_id'], name), D.REFUSED_RECEIPT,
                    'original full FAA genesis outcome/receipt unavailable')
                record = cut.record('services', 'faa/' + name, S.FAA_RECORD_V2).value
                key = S.rest('receipt', 'faa', name, record['version'])
                receipt = cut.record('services', key, E.RECEIPT_SET).value
                keys += [('services', '0', k) for k in ('faa/' + name, key)]
                keys += [('services', '0', S.rest('relay-copy', peer)) for peer in receipt['replica_ids']]
                genesis_key = S.rest('receipt', 'faa', name, 0)
                genesis = cut.record('services', genesis_key, E.RECEIPT_SET).value
                keys += [('services', '0', k) for k in (genesis_key, S.rest('faa-outcome', name, 0))]
                keys += [('services', '0', S.rest('relay-copy', peer)) for peer in genesis['replica_ids']]
            keys += [('placement', '0', k) for k in ('cpu-trunk-seed/0', 'home/0', 'trunk-head/0',
                'trunk-parent/0', 'op/' + seed_q(r.ro))]
            keys.append(('ownership', '0', 'receipt/fold/' + E.fold_q(pid, 1, 0, 0)))
            # Q belongs to the effect partition and the independently used
            # CPU authorization partition. The complete accepted head still
            # validates all six coherent policy copies. No effect here uses
            # the other copies as a second policy authority.
            keys += [('services', '0', 'policy'), ('placement', '0', 'policy')]
            for source in cut._sources:
                keys.extend((source['domain'], source['partition'], k) for k in
                    (S.rest('fence', pid, 1),))
            compares = list(pin_rows(cut, r.store, keys))
            p = S.Partition(r.ro['run_id'], 'placement')
            original = T.read(r.store, p, ['policy', *self.ownership.keys(pid, 1)])
            authority = T.Txn(p)
            self.ownership.authorize(authority, original, r.ro, pid, 1, now_ms=r.clock())
            key=S.rest('src','member',pid)
            source=cut.record('placement',key,M.SOURCE_MEMBER)
            row=original.get(key)
            require(row is not None and row.value == source.raw
                and row.mod_revision <= source.proof.revision and source.value['heartbeat_seq'] > 0,
                D.REFUSED_PREDECESSOR)
            # The ORIGINAL R1 producer sets fresh_until=received+session_ttl;
            # T-07 carries those exact bytes in this already-conjoined source.
            # Derive the fixed time from the proof's source vector, without
            # adding a second authority or repricing a lost outcome's budget.
            started=source.value['fresh_until']-r.ro['timing']['session_ttl']
            require(0 < started <= r.clock() and r.clock()-started <=
                r.ro['timing']['T_hb_max']+r.ro['timing']['max_skew'],D.REFUSED_DEADLINE)
            compares.extend(authority.compares)
            pointer, _ = r.store.get(r.services_partition.key('heads/current'))
            require(pointer is not None, D.HEAD_BELOW_FLOOR)
            index = S.HEADS_CURRENT.decode(pointer.value)
            require((index['seq'], index['lineage_id'], index['body_cid']) ==
                (cut._head['seq'], cut.binding['lineage_id'], ids.cid(S.CONTROL_HEAD.encode(cut._head))),
                D.HEAD_BELOW_FLOOR)
            compares.extend((Cmp(pointer.key, 'MOD', 'EQUAL', pointer.mod_revision),
                Cmp(pointer.key, 'VALUE', 'EQUAL', pointer.value)))
            cut._check_current()
            return CpuReadinessCut(self,ids.cid(signed),tuple(dict.fromkeys(compares)),started)
