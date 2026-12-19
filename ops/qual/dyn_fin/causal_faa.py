"""Independent full canonical FAA1 physical-install component consumer.

This consumes original signed authority/receipts and installer provenance,
then independently replays the original G/T2/T5/full optimizer result.
It does not alone qualify the complete M1 trace.
"""
import time
from types import SimpleNamespace

from mesh.control import projection as P,schema as S
from mesh.runtime.committed_reads import require
from mesh.runtime import cpu_lifecycle as L
from mesh.runtime.fleet_proofs import FaaSnapshot
from mesh.runtime.indexer_faa_authority import _verify_receipts
from mesh.wire import envelope,ids
from mesh.wire.status import DynStatus as D


def signed_readback(oracle, signed, participant_id, head_cid):
    run = oracle.run
    subject=next((s for s in run['cpu_execution']['subjects'] if s['participant_id']==participant_id),None)
    require(subject is not None,D.REFUSED_AUTH)
    body=S.CPU_FAA_INSTALL.decode(envelope.verify('cpu-faa-install',signed,subject['node_pubkey']).body_bytes)
    require(S.binding_of(body)==S.binding_of(run) and body['source_head_cid']==head_cid
        and (body['participant_id'],body['incarnation'],body['run_object_cid'])==
            (participant_id,1,ids.cid(oracle.run_env)),D.REFUSED_BINDING)
    return subject, body


def check_install_time(run, subject, observed_ms, head_ms):
    require(observed_ms >= head_ms - run['timing']['max_skew'], D.HEAD_SKEW,
        'install predates its signed source head')
    measurement = S.CPU_EXECUTION_MEASUREMENT.decode(envelope.verify('cpu-execution-measurement',
        subject['measurement'], subject['node_pubkey']).body_bytes)
    require(measurement['not_before_unix_ms'] <= observed_ms < measurement['expiry_unix_ms']
        and observed_ms <= time.time_ns()//1_000_000 + run['timing']['max_skew'], D.REFUSED_DEADLINE)


def check_installed_bytes(run, body, record, metadata, raw, control_key):
    expected=S.FAA_STATE_METADATA.validate({f.name:record[f.name] if f.name!='v' else 2
        for f in S.FAA_STATE_METADATA.fields})
    actual=S.FAA_STATE_METADATA.decode(envelope.verify('faa-state',metadata,
        control_key).body_bytes)
    require(actual==expected and body['metadata_cid']==ids.cid(metadata),D.REFUSED_BINDING)
    require(type(raw) is bytes and 0<len(raw)<=S.BULK_BYTES
        and ids.cid(raw)==body['state_cid']==record['state_cid']
        and ids.sha256(raw)==body['state_digest']==record['state_digest'],D.REFUSED_DIGEST)
    physical=FaaSnapshot(body['name'],raw)
    require((physical.run_id,physical.lineage_id,physical.version)==
        (run['run_id'],run['lineage_id'],1),D.REFUSED_BINDING)


def verify_settlement(run, name, record, state, service_row, fetch):
    """Resolve the canonical proposal, outcome and both fsync receipts on this signed cut."""
    from mesh.runtime.backbone.dyn_handlers.publication import RECEIPT_SET

    proposal = S.CPU_FAA_ROUND_PROPOSAL.decode(fetch(record['proposal_cid']))
    require((proposal['name'], proposal['version'], proposal['parent_cid'], proposal['state_cid'],
        proposal['accepted_set_cid']) == (name, 1, record['source_cid'], record['state_cid'],
        record['accepted_set_cid']), D.REFUSED_BINDING)
    aggregate = service_row('aggregation/'+name+'/1', S.FAA_AGGREGATION_SET)
    require(ids.cid(aggregate) == proposal['aggregation_cid']
        and any(entry['weight'] > 0 for entry in S.FAA_AGGREGATION_SET.decode(aggregate)['entries']),
        D.REFUSED_RECEIPT)

    class ReceiptRows:
        def get(self, key):
            schema = RECEIPT_SET if key.startswith('receipt/') else P.SOURCE_COPY
            return SimpleNamespace(value=service_row(key, schema))

    _verify_receipts(ReceiptRows(), name=name, version=1, record=record, binding=S.binding_of(run),
        read_blob=lambda cid: state if cid == record['state_cid'] else fetch(cid), raw=state)
    outcome = S.FAA_OUTCOME_V2.decode(service_row('faa-outcome/'+name+'/1', S.FAA_OUTCOME_V2))
    require(all(outcome[k] == record[k] for k in ('name', 'version', 'round', 'cohort_digest',
        'proposal_cid', 'proposal_digest', 'source_cid', 'dependencies', 'accepted_set_cid',
        'accepted_set_digest', 'accepted_count', 'settlement'))
        and outcome['accepted_count'] == len(run['cpu_execution']['subjects'])
        and outcome['excluded_count'] == 0, D.REFUSED_RECEIPT)


def verify(oracle,checked,signed,metadata,raw,*,participant_id,deadline):
    run=oracle.run
    L.work_policy(run)
    require((participant_id,1) in checked.native_subjects,D.REFUSED_AUTH)
    subject, body = signed_readback(oracle, signed, participant_id, checked.head_cid)
    cut=oracle.committed_cut(checked,participant_id=participant_id,incarnation=1,deadline=deadline)
    check_install_time(run, subject, body['observed_unix_ms'], cut._head['time_unix_ms'])
    name=body['name']
    row=cut.record('services','faa/'+name,S.FAA_RECORD_V2)
    record=row.value
    require((record['term'],record['version'],record['settlement'])==(2,1,'canonical')
        and ids.sha256(row.raw)==body['record_digest'],D.REFUSED_PREDECESSOR)
    check_installed_bytes(run, body, record, metadata, raw,
        lambda kid: cut.keeper.trust.control_service_key(cut.binding['lineage_id'], kid))
    def service_row(key, schema):
        return cut.record('services', key, schema).raw

    verify_settlement(run, name, record, raw, service_row, cut.blob)
    from ops.qual.dyn_fin.causal_faa_replay import verify as verify_numerical
    numerical=verify_numerical(oracle,checked,name=name,participant_id=participant_id,deadline=deadline)
    require(numerical['state']==raw,D.REFUSED_DIGEST)
    cut._participant_fences();cut._check_current()
    require(time.monotonic()<deadline,D.REFUSED_DEADLINE)
    return dict(participant_id=participant_id,name=name,state=raw,record=row.raw,
        metadata=metadata,signed=signed,source_head_cid=checked.head_cid,
        weights=numerical['weights'],parent_cid=numerical['parent_cid'])
