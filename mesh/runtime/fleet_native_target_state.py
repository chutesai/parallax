"""Current native target bytes after the original completed I handoff.

This reader reuses the original manifest, READY and both two-copy proofs.
It grants no opening, numerical, publication or installation permission.
The predecessor E frame keeps its original publisher and term; receiving
those exact bytes never re-signs it under the target's identity.
"""
from mesh.control import schema as S
from mesh.runtime.backbone.dyn_handlers import publication as E
from mesh.runtime.committed_reads import CommittedReadCut
from mesh.runtime.dyn_ownership.exact import validate_exact_state
from mesh.runtime.fleet_drain import verify_handoff_completion
from mesh.runtime.fleet_native_handoff import geometry
from mesh.runtime.join_control_pack import require
from mesh.runtime.promotion_adoption import verify_block_manifest, verify_committed_frames
from mesh.wire import cbor, ids
from mesh.wire.status import DynStatus as D


def selected(cut, block):
    """Select only the distinct completed-handoff source, never failover."""
    require(type(cut) is CommittedReadCut, D.REFUSED_AUTH)
    return completed_handoff(cut, block, cut.ownership(block).value, cut.head(block).value)


def completed_handoff(cut, block, own, head):
    """Choose the source reader. The reader validates its original authority."""
    if own['state'] != 'ACTIVE' or own['term'] == head['term']:
        return False
    key = ('ownership', cut._home(block), f'xfer/{block}')
    if key not in cut._rows:
        return False
    x = cut.record('ownership', key[2], S.ownership_schema('xfer', cut._run), partition=key[1]).value
    return x['kind'] == 'handoff' and x['status'] == 'DONE' and not x['attempt_active']


def read(cut, block):
    """Read one ACTIVE target, retaining the entire original E/I closure.

    The caller owns the accepted cut and its original deadline/cancellation.
    No historical cut, local checkpoint, receipt digest or availability flag
    can substitute for the current target, source rows and full state bytes.
    """
    require(type(cut) is CommittedReadCut, D.REFUSED_AUTH)
    own = cut.ownership(block).value
    require((own['holder_pid'], own['holder_inc']) == (cut.participant_id, cut.incarnation),
        D.REFUSED_ATTEMPT)
    actual, head, _ = _verified_handoff(cut, block)
    return actual, head


def observe(cut, block):
    """Prove the donor and unchanged E head at release, from any live reader."""
    _, head, transfer = _verified_handoff(cut, block)
    return head, transfer


def _verified_handoff(cut, block):
    require(type(cut) is CommittedReadCut, D.REFUSED_AUTH)
    run = cut._run
    g = geometry(run)
    require(type(block) is int and block in g.blocks, D.REFUSED_BINDING)
    cut.budget.check()
    cut._participant_fences(); cut._check_current()
    require(cut.policy().value['run_status'] == 'TRAINING', D.REFUSED_STATE)
    own, head = cut.ownership(block), cut.head(block)
    x = cut.record('ownership', f'xfer/{block}', S.ownership_schema('xfer', run),
        partition=cut._home(block)).value
    require(x['block'] == block and own.value['state'] == 'ACTIVE' and x['kind'] == 'handoff' and
        x['status'] == 'DONE' and not x['attempt_active'] and
        (own.value['holder_pid'], own.value['holder_inc']) ==
        (x['to_pid'], x['to_inc']) and
        (x['from_pid'], x['from_inc']) != (x['to_pid'], x['to_inc']) and
        own.value['term'] == x['expected_own_term']+1 and
        head.value['term'] < x['expected_own_term'] and
        x['cut_fold_seq'] == head.value['fold_seq'] and x['rank_count'] == g.rank_count and
        own.value.get('retained_manifest_cid') == x.get('manifest_cid') and
        'xfer_attempt' not in own.value, D.REFUSED_ATTEMPT)
    from mesh.runtime.native_departure import _member
    donor = _member(cut, x['from_pid'], x['from_inc'], live=False)
    target = _member(cut, x['to_pid'], x['to_inc'], live=True)
    fence = S.rest('fence', x['to_pid'], x['to_inc'])
    require(all((source['domain'], source['partition'], fence) not in cut._rows for source in cut._sources),
        D.REFUSED_AUTH)
    from mesh.control import members as M
    term = cut.record('members', 'pterm/'+x['to_pid'], M.PARTICIPANT_TERM).value
    require(term['participant_term'] == x['destination_term'] == target['term'], D.REFUSED_TERM)
    # The unchanged production verifier reads every component/page, donor and
    # target signature, positional rank and BOTH fsynced replica receipt sets.
    verify_handoff_completion(cut, block, x, cut._home(block), participant_id=x['from_pid'],
        binding=cut.binding, geometry=g, run=run)
    raw = cut.blob(x['manifest_cid'])
    manifest = verify_block_manifest(raw, donor['node_pubkey'], binding=cut.binding,
        geometry=g, block=block, term=head.value['term'], cut_fold_seq=head.value['fold_seq'],
        consumed_vector_cid=head.value['consumed_vector_cid'], run_object=run)
    actual = manifest.load(cut.blob)
    validate_exact_state(actual, head_bytes=head.raw, binding=cut.binding, run_object=run)
    require(actual.state_digest == x['state_digest'] and
        ids.sha256(cbor.encode(list(actual.rank_digests()))) == x['ready_digest'], D.REFUSED_DIGEST)
    # An accepted I manifest cannot replace the independent original E bytes.
    payloads = verify_committed_frames(head.raw, binding=cut.binding, pubkey=donor['node_pubkey'],
        block=block, fetch_blob=cut.blob)
    require(len(payloads) == 1, D.REFUSED_RECEIPT)
    from mesh.runtime import fleet_state_pages as P
    from mesh.runtime.fleet_native_pages import state
    from mesh.runtime.fleet_native_state import pin
    model = E._payload(payloads[0])['model']
    doc = P.describe(model, run_object=run, block=block,
        term=head.value['term'], fold_seq=head.value['fold_seq'])
    require(doc is not None and doc['v'] == 5, D.REFUSED_POLICY)
    original, _ = P.read(doc, cut.blob, run_object=run, deadline=cut.budget.deadline,
        cancel=cut.budget.cancel, collect=True, retain_pages=False)
    require(pin(state(original, run, block), run, head.raw).to_bytes() == actual.to_bytes(),
        D.REFUSED_DIGEST, 'completed native handoff differs from its original E publisher')
    require(_member(cut, x['to_pid'], x['to_inc'], live=True) == target, D.REFUSED_AUTH)
    cut._participant_fences(); cut._check_current(); cut.budget.check()
    return actual, head, x
