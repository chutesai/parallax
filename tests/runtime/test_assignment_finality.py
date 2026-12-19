"""mesh/runtime/assignment_finality.py: the certificate algebra shared by the
coordinator, the relay and the trainer."""
from __future__ import annotations

import pytest

from mesh.runtime.assignment_finality import (
    ATTEST_SCHEMA,
    DEFAULT_SOURCES,
    FinalityError,
    adopter_frontier_ok,
    block_of_reason,
    build_certificate,
    certificate_digest,
    changed_block,
    eligible_nodes,
    genesis_ok,
    node_of_composer,
    parse_sources,
    quorum_required,
    retirement_reason,
    verify_certificate,
)
from mesh.runtime.owner_assignment import assignment_digest, identity_assignment, promote_block, retire_block

RUN, GEN = 'r', 'g'


def _identity():
    return identity_assignment(run_id=RUN, generation=GEN, owner_modulus=8, node_span=2)


def _attest(node, step, *, base, frontier=None, trunk=None, digest=None):
    return {'schema': ATTEST_SCHEMA, 'node': node, 'step': step, 'run_id': RUN, 'generation': GEN,
            'assignment_digest': digest or assignment_digest(base), 'assignment_revision': base.revision,
            'trunk_versions': trunk if trunk is not None else {'0': step // 24},
            'expert_frontier': {'2': frontier or {'moe0.expert2': [3, 1], 'moe0.expert6': [3, 1]}},
            'issued_at': 100.0, 'writer_term': step}


def test_sources_parse_in_priority_order_and_refuse_unknown_names():
    assert parse_sources(None) == ('checkpoint', 'certificate', 'genesis') == parse_sources(DEFAULT_SOURCES)
    assert parse_sources('genesis, checkpoint') == ('checkpoint', 'genesis')
    with pytest.raises(ValueError, match='unknown finality source'):
        parse_sources('checkpoint,ledger')


def test_changed_block_eligibility_and_quorum():
    ident = _identity()
    retired = retire_block(ident, checkpoint_slot=2, activation_step=0)
    adopted = promote_block(retired, checkpoint_slot=2, new_physical_node=5, activation_step=0)
    assert changed_block(retired, ident) == 2 and changed_block(adopted, retired) == 2
    assert changed_block(ident, ident) is None
    assert eligible_nodes(ident, 2) == [0, 1, 3] and eligible_nodes(retired, 1) == [0, 3]
    assert quorum_required([0, 1, 3]) == 2 and quorum_required([0]) == 1 and quorum_required([]) == 1
    assert retirement_reason(3, 9) == 'promotion:3:block=9' and block_of_reason('promotion:3:block=9') == 9
    assert block_of_reason('promotion:3') is None
    assert node_of_composer(73, node_span=8, layout={18: 72, 0: 0}) == 18 and node_of_composer(73, node_span=8, layout=None) == 9


def test_certificate_picks_the_most_advanced_quorum_and_the_min_frontier():
    ident = _identity()
    attestations = {
        0: _attest(0, 480, base=ident, frontier={'moe0.expert2': [4, 2], 'moe0.expert6': [3, 1]}),
        1: _attest(1, 456, base=ident, frontier={'moe0.expert2': [3, 2], 'moe0.expert6': [5, 1]}),
        3: _attest(3, 400, base=ident),
    }
    cert = build_certificate(run_id=RUN, generation=GEN, checkpoint_slot=2, base=ident, base_digest=assignment_digest(ident),
                             attestations=attestations, live_nodes=[0, 1, 3], writer_term=1, now=200.0, fleet_step=500)
    assert cert['quorum'] == [0, 1] and cert['step'] == 456 and cert['quorum_required'] == 2 and cert['eligible'] == [0, 1, 3]
    assert cert['frontier']['expert_frontier'] == {'moe0.expert2': [3, 2], 'moe0.expert6': [3, 1]}
    assert cert['frontier']['trunk_versions'] == {'0': 19}
    assert cert['digest'] == certificate_digest(cert) and cert['writer_term'] == 1
    parsed = verify_certificate(cert, run_id=RUN, pending=retire_block(ident, checkpoint_slot=2, activation_step=456),
                                parent=ident, at_step=456, current_attestations=attestations)
    assert parsed['slot'] == 2 and parsed['quorum'] == [0, 1] and parsed['frontier']['moe0.expert2'] == [3, 2]
    # Refusals at build time: a non-eligible or non-live node, a foreign base,
    # a stale step, a step regressing the base's activation step.
    with pytest.raises(FinalityError, match='quorum 1/2'):
        build_certificate(run_id=RUN, generation=GEN, checkpoint_slot=2, base=ident, base_digest=assignment_digest(ident),
                          attestations={0: attestations[0], 2: _attest(2, 480, base=ident)}, live_nodes=[0, 2],
                          writer_term=1, now=200.0)
    with pytest.raises(FinalityError, match='not_live'):
        build_certificate(run_id=RUN, generation=GEN, checkpoint_slot=2, base=ident, base_digest=assignment_digest(ident),
                          attestations={0: attestations[0], 1: attestations[1]}, live_nodes=[0], writer_term=1, now=200.0)
    with pytest.raises(FinalityError, match='base_digest'):
        build_certificate(run_id=RUN, generation=GEN, checkpoint_slot=2, base=ident, base_digest='other',
                          attestations=attestations, live_nodes=[0, 1, 3], writer_term=1, now=200.0)
    with pytest.raises(FinalityError, match='stale_step'):
        build_certificate(run_id=RUN, generation=GEN, checkpoint_slot=2, base=ident, base_digest=assignment_digest(ident),
                          attestations=attestations, live_nodes=[0, 1, 3], writer_term=1, now=200.0, fleet_step=900)
    with pytest.raises(FinalityError, match='stale_wallclock'):
        build_certificate(run_id=RUN, generation=GEN, checkpoint_slot=2, base=ident, base_digest=assignment_digest(ident),
                          attestations=attestations, live_nodes=[0, 1, 3], writer_term=1, now=5000.0, stale_after_s=1800)
    later = retire_block(ident, checkpoint_slot=1, activation_step=600)
    adopted = promote_block(later, checkpoint_slot=1, new_physical_node=5, activation_step=600)
    with pytest.raises(FinalityError, match='regresses'):
        build_certificate(run_id=RUN, generation=GEN, checkpoint_slot=2, base=adopted, base_digest=assignment_digest(adopted),
                          attestations={n: _attest(n, 480, base=adopted) for n in (0, 3, 5)}, live_nodes=[0, 3, 5],
                          writer_term=1, now=200.0)


def test_verify_retire_transparent_base_and_adopter_frontier():
    ident = _identity()
    attestations = {n: _attest(n, 480, base=ident) for n in (0, 1, 3)}
    cert = build_certificate(run_id=RUN, generation=GEN, checkpoint_slot=2, base=ident, base_digest=assignment_digest(ident),
                             attestations=attestations, live_nodes=[0, 1, 3], writer_term=1, now=200.0)
    retired = retire_block(ident, checkpoint_slot=2, activation_step=480)
    adopted = promote_block(retired, checkpoint_slot=2, new_physical_node=5, activation_step=480)
    verify_certificate(cert, run_id=RUN, pending=retired, parent=ident, at_step=480, current_attestations=attestations)
    parsed = verify_certificate(cert, run_id=RUN, pending=adopted, parent=retired, at_step=480, current_attestations=attestations)
    assert adopter_frontier_ok({'keys': {k: {'candidate': [3, 1, 'c']} for k in parsed['frontier']}}, parsed['frontier']) == ''
    assert adopter_frontier_ok({'keys': {k: {'candidate': [9, 9, 'c']} for k in parsed['frontier']}}, parsed['frontier']) == ''
    assert adopter_frontier_ok({'keys': {'moe0.expert2': {'candidate': [3, 1, 'c']}}}, parsed['frontier']).startswith('adopter_frontier_missing')
    assert adopter_frontier_ok({'keys': {k: {'candidate': [2, 1, 'c']} for k in parsed['frontier']}}, parsed['frontier']).startswith('adopter_frontier_below')
    # Another slot's adoption cannot ride this certificate; neither can a
    # different run/generation or a wrong-step activation.
    other = promote_block(retire_block(ident, checkpoint_slot=1, activation_step=480), checkpoint_slot=1, new_physical_node=5,
                          activation_step=480)
    with pytest.raises(FinalityError, match='certificate_slot'):
        verify_certificate(cert, run_id=RUN, pending=other, parent=retire_block(ident, checkpoint_slot=1, activation_step=480),
                           at_step=480, current_attestations=attestations)
    with pytest.raises(FinalityError, match='certificate_run_id'):
        verify_certificate(cert, run_id='x', pending=retired, parent=ident, at_step=480, current_attestations=attestations)
    with pytest.raises(FinalityError, match='certificate_step'):
        verify_certificate(cert, run_id=RUN, pending=retired, parent=ident, at_step=479, current_attestations=attestations)
    assert cert['quorum'] == [0, 1]  # ties broken by node id; node 3 is eligible but not cited
    with pytest.raises(FinalityError, match='attestation_missing:1'):
        verify_certificate(cert, run_id=RUN, pending=retired, parent=ident, at_step=480,
                           current_attestations={0: attestations[0], 3: attestations[3]})
    behind = {**attestations, 1: _attest(1, 470, base=ident)}
    with pytest.raises(FinalityError, match='attestation_behind:1'):
        verify_certificate(cert, run_id=RUN, pending=retired, parent=ident, at_step=480, current_attestations=behind)
    assert genesis_ok(retire_block(ident, checkpoint_slot=2, activation_step=0), ident, 0)
    assert not genesis_ok(retired, ident, 480) and not genesis_ok(adopted, retired, 0)
