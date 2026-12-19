"""Unequal accumulation must change admitted token mass exactly once."""
from dataclasses import replace
import pytest

from mesh.runtime.trunk_syncer.admission import contributor_weight, ThroughputClass
from mesh.runtime.trunk_syncer.merge import w_full_from_roster
from mesh.runtime.trunk_syncer import successor
from tests.runtime import test_trunk_syncer_s1a as h


def test_q0_weights_real_tokens_not_last_batch_or_nominal_capacity():
    q = float(successor.pins('home')['MESH_TRUNK_WEIGHT_QUALITY_EXP'])
    assert q == 0
    s, _, _, _ = h.build(lc=h.loop_cfg(weight_quality_exp=q, declare_nominal=True))
    s.start()
    opening_mass = s._round_w_full[0]
    # Node2 changes accumulation within its window: the latest declared
    # nominal is 10, but 360 tokens of actual work are due, not 24*10.
    tokens = {1: 24*30, 2: 12*20+12*10, 3: 24*24}
    nominals = {1: 30, 2: 10, 3: 24}
    for node in tokens:
        version, digest = s.head(0)
        env, packets = h.make_env(node, version, digest, tokens=tokens[node])
        env = replace(env, nominal_tokens_per_step=nominals[node], nominal_sequence=24)
        assert s.intake(env, packets) == 'admitted'
        assert s.intake(env, packets) != 'admitted'
    version, digest = s.head(0)
    invalid, packets = h.make_env(4, version, digest, tokens=24*101)
    invalid = replace(invalid, nominal_tokens_per_step=101, nominal_sequence=24)
    assert s.intake(invalid, packets) != 'admitted'
    assert s._round_w_full[0] == opening_mass  # no mid-round denominator rewrite
    admitted = list(s._rounds[0].admitted.values())
    assert len(admitted) == 3
    assert {a.env.node_id: a.weight for a in admitted} == tokens
    assert s._frag_w_full[0] == 24*(30+10+24+100)  # absent node still costs mass
    records = s.tick()
    rows = [r for r in records[0].contributors if r.disposition == 'accepted']
    assert sum(r.weight for r in rows) == sum(tokens.values())


def test_nominal_mass_excludes_spares_and_uses_same_q_and_role_policy():
    roster = h.roster_owners(1, learners=(2, 3))
    capacity = {1: ThroughputClass(100, nominal_tokens_per_step=30),
                2: ThroughputClass(100, nominal_tokens_per_step=15),
                3: ThroughputClass(1000, active_for_mass=False)}
    expected = contributor_weight(24*30, 24, 1, quality_exp=0)
    expected += contributor_weight(24*15, 24, .5, quality_exp=0)
    assert w_full_from_roster(roster, capacity, H=24, quality_exp=0, learner_weight=.5) == expected
    assert contributor_weight(360, 24, 1, quality_exp=0) / contributor_weight(720, 24, 1, quality_exp=0) == pytest.approx(.5)
