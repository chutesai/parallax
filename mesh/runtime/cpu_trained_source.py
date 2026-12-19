"""Read the pinned E state from a current, live CPU handoff target cut.

This is a forward-state reader (A2-03/04), not an opening holder or READY
authorization. GenesisProducers keeps its original ACTIVE-only behavior.
"""
import time
from dataclasses import dataclass

from mesh.control import projection as P, schema as S
from mesh.control.services.genesis_producers import GenesisProducers
from mesh.runtime import cpu_handoff as H
from mesh.runtime.backbone.dyn_handlers import publication as E
from mesh.runtime.committed_reads import ReadBudget, require
from mesh.runtime.fleet_cpu_capture import _live_cut
from mesh.wire import cbor, ids
from mesh.wire.status import DynStatus as D


@dataclass(frozen=True)
class _TargetBudget(ReadBudget):
    expiry_unix_ms: int = 0

    def check(self):
        super().check()
        require(time.time_ns()//1_000_000 < self.expiry_unix_ms, D.REFUSED_DEADLINE)


def current_target_state(reads, cut, *, deadline):
    """Full original E/I proof for this target, under the shorter authority.

    Return the exact state, this request's narrowed end and the authenticated
    wall expiry. Later physical readback/reporting keeps its own original
    allocation capped by that SAME expiry, never another workflow lifetime.
    """
    with cbor.decoding_scope():
        return _current_target_state(reads, cut, deadline=deadline)


def _current_target_state(reads, cut, *, deadline):
    GenesisProducers(reads).check(cut)
    run = _live_cut(cut)
    require(run['v'] == 2 and run['cpu_execution']['v'] == 2
        and run['execution_profile'] in ('cpu', 'sim'), D.REFUSED_POLICY)
    own, head = cut.ownership(0), cut.head(0)
    home = cut._home(0)
    require(own.value['state'] in ('HANDOFF', 'SEALED'), D.REFUSED_STATE)
    x = cut.record('ownership', 'xfer/0', S.ownership_schema('xfer', run), partition=home).value
    donor = run['cpu_ownership']['initial_holder']
    require(x['kind'] == 'handoff' and x['status'] == 'OPEN' and x['attempt_active']
        and (x['from_pid'], x['from_inc']) == (donor, 1)
        and (x['to_pid'], x['to_inc']) == (cut.participant_id, cut.incarnation)
        and cut.participant_id != donor and cut.incarnation == 1, D.REFUSED_AUTH)
    require((own.value['holder_pid'], own.value['holder_inc']) == (donor, 1)
        and own.value['xfer_attempt'] == x['attempt_id']
        and own.value['term'] == x['expected_own_term']
        and head.value['term'] == 1 and x['cut_fold_seq'] == head.value['fold_seq']
        and (x.get('head_digest') == ids.sha256(head.raw) if own.value['state'] == 'HANDOFF'
            else x.get('head_digest', ids.sha256(head.raw)) == ids.sha256(head.raw))
        and x['rank_count'] == run['rank_count'], D.REFUSED_TERM)
    signed = cut._rows.get(('ownership', home, 'safe-point/0'))
    require(type(signed) is bytes and ids.sha256(signed)[:16].hex() == x['attempt_id'], D.REFUSED_ATTEMPT)
    # Verify the donor envelope before letting its wall authority narrow the
    # request. The full original verifier below repeats it with every byte.
    from mesh.wire import envelope
    point = S.CPU_HANDOFF_SAFE_POINT.decode(envelope.verify('cpu-handoff-safe-point', signed,
        H.subject(run, donor)['node_pubkey']).body_bytes)
    require((point['participant_id'], point['incarnation'], point['target_pid'], point['target_inc'], point['own_term'])
        == (donor, 1, cut.participant_id, cut.incarnation, 1), D.REFUSED_AUTH)
    target = H.subject(run, cut.participant_id)
    measurement = S.CPU_EXECUTION_MEASUREMENT.decode(envelope.verify('cpu-execution-measurement',
        target['measurement'], target['node_pubkey']).body_bytes)
    member = cut.current_participant(cut.participant_id).value
    require((member['node_pubkey'], member['package_digest']) ==
        (target['node_pubkey'], measurement['package_digest']), D.REFUSED_BINDING)
    expiry = min(point['original_deadline_unix_ms'], x['deadline_unix_ms'], measurement['expiry_unix_ms'])
    now = time.time_ns()//1_000_000
    require(measurement['not_before_unix_ms'] <= now < expiry, D.REFUSED_DEADLINE)
    deadline = min(deadline, cut.budget.deadline, time.monotonic()+(expiry-now)/1000)
    # This is a request-local cut. Narrow its original end/cancellation;
    # every existing blob/current/signing guard now also checks the actual
    # signed wall expiry, including suspension or a wall-clock step.
    cut.budget = _TargetBudget(deadline, cut.budget.cancel, expiry)
    point, state, _ = H.verify(signed, run=run, own=own.value, head_raw=head.raw,
        fetch=cut.blob, now_ms=now, retain_pages=False)
    if own.value['state'] == 'SEALED':
        require(own.value['retained_manifest_cid'] == x['manifest_cid'] == ids.cid(point['manifest']),
            D.REFUSED_ATTEMPT)
        # SEALED additionally has the original committed manifest copies.
        # Do not synthesize etcd rows/MODs from a signed snapshot revision.
        from types import SimpleNamespace
        from mesh.runtime.dyn_ownership.receipts import validate_set
        class Copies:
            def get(self, key):
                raw = cut._rows.get(('ownership', home, key))
                if raw is None: return None
                P.SOURCE_COPY.decode(raw)
                return SimpleNamespace(value=raw)
        receipt = cut.record('ownership', S.rest('receipt', 'manifest', 0, x['attempt_id']),
            E.RECEIPT_SET, partition=home).raw
        manifest = S.ownership_schema('handoff-manifest', run).decode(envelope.open_envelope(point['manifest'])['body'])
        validate_set(Copies(), receipt_set=receipt, binding=cut.binding, kind='manifest', block=0,
            attempt_id=x['attempt_id'], raw=point['manifest'], body=manifest, read_blob=cut.blob)
    # The unchanged E head retains its original two-domain durability proof,
    # independently of the handoff's later manifest/READY copies.
    # E retains its receipt as an inline signed-source row. It need not also
    # be a separately delivered blob (the independent cut reader resolves
    # these same original row bytes by CID). Never manufacture a receipt.
    inline = [raw for (d, p, key), raw in cut._rows.items()
        if d == 'ownership' and p == home and key.startswith('receipt/fold/')
        and ids.cid(raw) == head.value['durability_receipts']]
    require(len(inline) <= 1, D.REFUSED_DUPLICATE)
    receipt_raw = inline[0] if inline else cut.blob(head.value['durability_receipts'])
    receipt = E.RECEIPT_SET.decode(receipt_raw)
    relays = {r['peer_id']:r for r in cut.current_relays(receipt['replica_ids'], exact=True)}
    def replica(peer):
        copy = cut.record('ownership', S.rest('relay-copy', peer), P.SOURCE_COPY, partition=home).value
        require(copy['copy_kind'] == 'relay' and copy['source_domain'] == 'relays'
            and copy['source_lineage'] == run['lineage_id']
            and copy['decision_digest'] == E.source_copy_digest(copy), D.REFUSED_RECEIPT)
        raw = cut.blob(copy['payload_cid'])
        require(ids.sha256(raw) == copy['payload_digest'], D.REFUSED_DIGEST)
        relay = S.RELAY_RECORD.decode(raw)
        require(relay == relays[peer] and relay['status'] == 'active', D.REFUSED_RECEIPT)
        return relay
    E.validate_fold_receipts(receipt_raw, binding=cut.binding, partition=home, q=receipt['q'],
        heads=[head.value], frames=[cut.blob(cid) for cid in head.value['frame_cids']], replica=replica)
    cut._participant_fences(); cut._check_current()
    ReadBudget(deadline, cut.budget.cancel).check()
    require(time.time_ns()//1_000_000 < expiry, D.REFUSED_DEADLINE)
    return state, head.raw, deadline, expiry
