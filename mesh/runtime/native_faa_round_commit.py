"""T25 inputs reopened from the original proof, prepared numerical state and both successor copies."""
from dataclasses import dataclass, replace
import time

from mesh.control import schema as S, txn as T
from mesh.runtime import native_faa_round_staging as staging
from mesh.runtime.backbone.dyn_handlers.publication import PublicationService
from mesh.runtime.join_control_pack import require
from mesh.runtime.native_faa_assignment import topology
from mesh.runtime.native_faa_round_assignment import next_version
from mesh.runtime.native_faa_round_bundle import aggregate_root_bytes
from mesh.runtime.native_faa_round_import import decision
from mesh.runtime.native_faa_round_inputs import _read
from mesh.wire import cbor, ids
from mesh.wire.status import DynStatus as D


def outputs(name, version):
    return (f'aggregation/{name}/{version}', 'root/aggregation/'+name,
            f'faa/{name}/{version-1}', f'root/faa/{name}/{version-1}')


@dataclass(frozen=True)
class NativeRound:
    source: object
    compares: tuple
    stage: bytes
    expiry_ms: int

    def conjoin(self, tx, reads, authority, prepared):
        name = authority.name
        version = next_version(authority.ro, name, prepared.proof.inputs.parent_bytes)
        original = reads.get(staging.key(name, version))
        require(self.source is authority.canonical_source and original is not None and original.value == self.stage
                and authority.store is self.source.r.store and self.source.r.clock() < self.expiry_ms,
                D.REFUSED_PREDECESSOR)
        staged = staging.STAGED.decode(self.stage)
        require(staged['record'] == prepared.record and staged['metadata'] == prepared.signed_metadata and
                staged['proof_digest'] == prepared.verifier_digest, D.REFUSED_DIGEST)
        tx.compares.extend(self.compares)
        aggregate_key, root, base, prior_root = outputs(name, version)
        for key in (aggregate_key, base, prior_root):
            require(reads.partition.key(key) in reads.rows and reads.get(key) is None, D.REFUSED_PREDECESSOR)
            tx.absent(key)
        previous = reads.get(root)
        require(reads.partition.key(root) in reads.rows, D.REFUSED_PREDECESSOR)
        if version == 1:
            require(previous is None, D.REFUSED_PREDECESSOR)
        else:
            prior_stage = reads.decoded(staging.key(name, version-1), staging.STAGED)
            require(prior_stage is not None and prior_stage['record'] == prepared.proof.inputs.parent_bytes and
                    previous is not None and previous.lease == 0 and previous.version == version-1 and
                    previous.value == aggregate_root_bytes(name, version-1, prior_stage['aggregation']),
                    D.REFUSED_PREDECESSOR)
            archive = f'{root}/{version-1}'
            require(reads.partition.key(archive) in reads.rows and reads.get(archive) is None,
                    D.REFUSED_PREDECESSOR)
            tx.absent(archive).put(archive, previous.value)
        aggregate = staged['aggregation']
        tx.row(root, previous).put(aggregate_key, aggregate).put(root, aggregate_root_bytes(name, version, aggregate))
        old_root = reads.get(authority.rk)
        require(old_root is not None, D.REFUSED_RECEIPT)
        tx.row(authority.rk, old_root).put(prior_root, old_root.value).put(base, prepared.proof.inputs.parent_bytes)


def prepare(kernel, authority, budget):
    from mesh.control.services.native_initial_verifier import faa_selection
    from mesh.runtime.fleet_faa import PreparedFaaCommit
    issuer, name = kernel.issuer, kernel.name
    initial = topology(issuer.source, budget)
    parent = kernel.r.store.get(kernel.p.key(authority.fk))[0]
    require(parent is not None, D.REFUSED_PREDECESSOR)
    version = next_version(initial.run, name, parent.value)
    chosen, assignment, _ = faa_selection(initial, name, sequence=version)
    roles = S.ASSIGNMENT_EVIDENCE.decode(assignment)
    owner = (roles['owner_pid'],roles['owner_inc'])
    auth = [k for pid, inc in (owner,(chosen['participant_id'],chosen['incarnation'])) for k in
            PublicationService.auth_keys(pid,inc)]
    stage_key = staging.key(name, version)
    stage_op = 'op/'+T.q_key('native-faa-round-stage', name, version)
    pair = f'receipt/faa/{name}/{version}'
    pair_op = 'op/'+T.q_key('native-faa-round-import', name, version)
    sources = outputs(name, version)
    if version > 1:
        sources += (staging.key(name, version-1), f'root/aggregation/{name}/{version-1}')
    keys = [*staging.proof_keys(name, version),stage_key,stage_op,pair,pair_op,'policy','route','genesis',authority.ik,*auth,*sources]
    reads = T.read(kernel.r.store, kernel.p, keys)
    require(reads.get(authority.fk) == parent, D.REFUSED_PREDECESSOR)
    stored = reads.get(stage_key)
    require(stored is not None, D.REFUSED_RECEIPT)
    stage = staging.STAGED.decode(stored.value)
    record = staging.accepted(initial.run, stage, reads.decoded(stage_op, S.OPERATION_RECEIPT))
    require(record['version'] == version and record['source_cid'] == ids.cid(parent.value), D.REFUSED_PREDECESSOR)
    copies = reads.get(pair)
    operation = reads.decoded(pair_op, S.OPERATION_RECEIPT)
    require(copies is not None and operation is not None, D.REFUSED_RECEIPT)
    q, digest = decision(name, stage['metadata'], copies.value, owner)
    require(S.binding_of(operation) == S.binding_of(initial.run) and
            (operation['q'],operation['payload_hash'],operation['result']) == (q,digest,'OK') and
            pair in operation['affected_keys'] and operation['decision_digest'] ==
            T.payload_hash({k:operation[k] for k in ('q','payload_hash','result','affected_keys')}), D.REFUSED_RECEIPT)
    for key, op in ((stage_key,stage_op),(pair,pair_op)):
        source, original = reads.get(key), reads.get(op)
        require(all(row is not None and row.lease == 0 and row.version == 1 and
                    row.mod_revision == row.create_revision == source.create_revision for row in (source,original)),
                D.REFUSED_RECEIPT)
    from mesh.runtime.native_faa_round_bundle import proposal_schema
    descriptor = proposal_schema(initial.run, version).decode(stage['proposal'])
    def seal(tx, measured, fresh):
        proof, _ = staging.retained(reads, initial, name, measured)
        require(stage['proof_digest'] == ids.sha256(proof.signed_proof) and measured.expiry_ms == stage['expiry_unix_ms']
                and record['state_cid'] == ids.cid(measured.state) and measured.queue == reads.get(authority.ik).value,
                D.REFUSED_PREDECESSOR)
        require(all(stage[k] == fresh[k] for k in fresh), D.REFUSED_DIGEST)
        raw_queue = cbor.decode(kernel.read(S.FAA_PENDING_V2.decode(measured.queue)['entries_cid']))
        selected = tuple(raw_queue[:kernel.r.ro['limits']['faa_contributor_batch']])
        retained = (stage_key, stage_op, pair_op)
        proof = replace(proof, source_rows=proof.source_rows+tuple((k,reads.get(k)) for k in retained))
        # This context belongs only to this constructed proposal. All its
        # physical versions, leases and election predicates reach the T25 CAS.
        live = NativeRound(kernel, tuple(tx.compares), stored.value, measured.expiry_ms)
        end = min(budget.deadline, time.monotonic()+(measured.expiry_ms-kernel.r.clock())/1000)
        originals = tuple((k,reads.get(k)) for k in (authority.ik,authority.fk,'route','genesis','policy',*sources))
        return PreparedFaaCommit(measured.state, stage['record'], stage['outcome'],
            kernel.pending(reads,tuple(raw_queue[len(selected):])), stage['metadata'],
            tuple(descriptor['requests']), selected, originals, proof, end, screened=measured.canonical,
            aggregation_key=stage_key, verifier_digest=stage['proof_digest'], native_round=live)
    return _read(issuer, subject=(chosen['participant_id'],chosen['incarnation']), budget=budget, calculate=True,
                 preparing=True, seal=seal)
