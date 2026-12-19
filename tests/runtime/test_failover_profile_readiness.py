"""F1 adopter readiness (mesh/runtime/failover_profile.adopter_candidates, 2026-09-23 slot-14
RCA part C): the ranking/eligibility rules on hand-built heartbeat rows."""
from mesh.runtime.failover_profile import adopter_candidates, node_expert_sync

ROSTER = {str(n): {'role': 'learner', 'ranks': 2} for n in (3, 4, 5)}
ROSTER['0'] = {'role': 'owner', 'ranks': 2}


def rows(node, *, step=1000, **sync):
    block = {'schema': 'expert_sync:1', 'quarantined_total': 0, 'quarantined_by_block': {}, 'keys_behind_head': {}}
    block.update(sync)
    return [{'node': node, 'rank': r, 'completed_step': step, 'expert_sync': dict(block)} for r in range(2)]


def ranked(all_rows, **kw):
    return {i['node']: i for i in adopter_candidates(ROSTER, all_rows, owners=[0], slot=1, require_capability=False, **kw)}


def test_shared_quarantine_identities_never_disqualify_but_equal_counts_do():
    shared = ['0:9', '1:9', '2:9']
    same = rows(3, quarantined_by_block={'1': 3}, quarantined_keys={'1': shared}) \
        + rows(4, quarantined_by_block={'1': 3}, quarantined_keys={'1': shared}) \
        + rows(5, quarantined_by_block={'1': 3}, quarantined_keys={'1': shared})
    assert all(i['eligible'] for i in ranked(same).values())            # a fleet-wide quarantine
    different = rows(3, quarantined_by_block={'1': 3}, quarantined_keys={'1': ['0:9', '1:9', '2:9']}) \
        + rows(4, quarantined_by_block={'1': 3}, quarantined_keys={'1': ['0:1', '1:1', '2:1']}) \
        + rows(5, quarantined_by_block={'1': 3}, quarantined_keys={'1': ['0:2', '1:2', '2:2']})
    verdicts = ranked(different)
    assert not any(i['eligible'] for i in verdicts.values())             # equal COUNTS, different keys
    assert all('quarantined_keys=3>0' in i['reason'] for i in verdicts.values())
    # without identities every quarantined key counts (no count-floor subtraction)
    counts = rows(3, quarantined_by_block={'1': 2}) + rows(4, quarantined_by_block={'1': 2}) + rows(5)
    verdicts = ranked(counts)
    assert verdicts[5]['eligible'] and not verdicts[3]['eligible'] and not verdicts[4]['eligible']


def test_the_worst_rank_wins_and_the_leader_frontier_never_ranks():
    follower_behind = rows(3, step=1200) + rows(4, step=1100) + rows(5, step=1000)
    for row in follower_behind:
        row['expert_sync']['keys_behind_head'] = {'1': 0}
    follower_behind[1]['expert_sync']['keys_behind_head'] = {'1': 40}     # rank 1 of node 3 behind
    follower_behind[4]['expert_sync']['keys_behind_head'] = {'1': 7}
    verdicts = ranked(follower_behind, keys_behind={3: 0, 4: 0, 5: 0})   # the leader-only attest says 0
    assert verdicts[3]['keys_behind_head'] == 40 and verdicts[5]['keys_behind_head'] == 7
    order = [i['node'] for i in adopter_candidates(ROSTER, follower_behind, owners=[0], slot=1,
                                                    require_capability=False, keys_behind={3: 0, 4: 0, 5: 0})]
    assert order == [4, 5, 3]


def test_capacity_refusal_is_a_hard_gate():
    capacity = {'ok': False, 'reason': 'insufficient_checkpoint_capacity'}
    all_rows = rows(3, capacity=capacity) + rows(4, evl_lag_s=9999.) + rows(5, evl_lag_s=9999.)
    verdicts = ranked(all_rows)
    assert verdicts[3]['reason'] == 'capacity: insufficient_checkpoint_capacity' and not verdicts[3]['eligible']
    assert node_expert_sync(rows(3, capacity=capacity))['capacity_ok'] is False
    assert node_expert_sync(rows(3, capacity={'ok': True}))['capacity_ok'] is True
    assert node_expert_sync(rows(3))['capacity_ok'] is None


def test_joiner_needs_admission_and_its_own_eligibility_flag():
    roster = dict(ROSTER, **{'25': {'role': 'learner', 'ranks': 2, 'joiner': True}})
    joiner = [{'node': 25, 'rank': r, 'completed_step': 2000, 'admission': 'quarantine',
               'expert_sync': {'schema': 'expert_sync:1', 'adopter_eligible': True, 'capacity': {'ok': True}}}
              for r in range(2)]
    verdicts = {i['node']: i for i in adopter_candidates(roster, joiner, owners=[0], slot=1)}
    assert verdicts[25]['reason'] == 'joiner not admitted: quarantine'
    for row in joiner:
        row['admission'] = 'admitted'
    verdicts = {i['node']: i for i in adopter_candidates(roster, joiner, owners=[0], slot=1)}
    assert verdicts[25]['eligible']
    joiner[0]['expert_sync']['adopter_eligible'] = False
    verdicts = {i['node']: i for i in adopter_candidates(roster, joiner, owners=[0], slot=1)}
    assert not verdicts[25]['eligible'] and 'adopter_eligible' in verdicts[25]['reason']


def test_keys_behind_is_unknown_unless_every_rank_measured_the_block():
    partial = rows(3, step=1200) + rows(4, step=1100) + rows(5, step=1000)
    partial[0]['expert_sync']['keys_behind_head'] = {'1': 0}             # only rank 0 of node 3 measured
    verdicts = ranked(partial, keys_behind={3: 0, 4: 0, 5: 0})
    assert verdicts[3]['keys_behind_head'] is None                       # partial: unknown
    assert verdicts[4]['keys_behind_head'] is None                       # nobody measured: unknown (no attest fallback)
    for row in partial[2:4]:
        row['expert_sync']['keys_behind_head'] = {'1': 3}                # node 4: both ranks measured
    verdicts = ranked(partial, keys_behind={3: 0, 4: 0, 5: 0})
    assert verdicts[4]['keys_behind_head'] == 3
    legacy = [{'node': 5, 'rank': r, 'completed_step': 1000} for r in range(2)]
    assert ranked(legacy, keys_behind={5: 2})[5]['keys_behind_head'] is None       # telemetry only


def test_required_owner_capacity_gates_every_candidate():
    ok = rows(3, capacity={'ok': True}) + rows(4) + rows(5, capacity={'ok': None})
    verdicts = {i['node']: i for i in adopter_candidates(ROSTER, ok, owners=[0], slot=1, require_capability=False,
                                                         require_owner_capacity=True)}
    assert verdicts[3]['eligible'] and not verdicts[4]['eligible'] and not verdicts[5]['eligible']


def test_one_rank_capacity_proof_never_stands_for_the_box():
    box = rows(3, capacity={'ok': True})
    del box[1]['expert_sync']['capacity']                                  # rank 1 has no verdict
    verdicts = {i['node']: i for i in adopter_candidates(ROSTER, box + rows(4, capacity={'ok': True}), owners=[0],
                                                         slot=1, require_capability=False, require_owner_capacity=True)}
    assert not verdicts[3]['eligible'] and verdicts[4]['eligible']


def test_an_unmeasured_box_never_ranks_ahead_of_a_fully_measured_one():
    measured = rows(3, step=1000, keys_behind_head={'1': 5})             # every rank measured: 5 behind
    unmeasured = rows(4, step=1200)                                        # nobody measured: attest says 0
    order = [i['node'] for i in adopter_candidates(ROSTER, measured + unmeasured, owners=[0], slot=1,
                                                    require_capability=False, keys_behind={3: 5, 4: 0})]
    assert order.index(3) < order.index(4)


def test_measurement_ranks_ahead_of_the_standby_preference():
    roster = dict(ROSTER, **{'4': {'role': 'learner', 'ranks': 2, 'standby': True}})
    both = rows(3, keys_behind_head={'1': 0}) + rows(4)
    order = [i['node'] for i in adopter_candidates(roster, both, owners=[0], slot=1, require_capability=False)]
    assert order.index(3) < order.index(4)
