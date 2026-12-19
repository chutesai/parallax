"""The learner and the owner slot that verifies its rows compute the evidence cohort from the same fleet size.

Found by running the production-shape document with the learner tier sealed: no owner slot folded anything, no
relay refused anything and no learner sent anything.  The document's expert profile seals evidence sampling
(16 contributors a version, ``hash_prob``) and no fleet size.  The owner slot (and the relay) then take the
sealed owner slot count as the fleet size, under which every learner is in every cohort.  The learner took
its own ``world_size``, and under the learner tier that is its leased composer id plus one (16,385 and up):
it admitted itself to a cohort with probability 16 in 16,384 and captured nothing, without a line or a
counter.  Without the tier its composer id was 4 or 5 and the same code happened to give a census.
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from mesh.control import learner_tier as LT
from mesh.model.federated_relora_controller import FederatedReLoRAAsyncController as Controller
from mesh.runtime import active_assignment as AA
from mesh.runtime.expert_sync_scale import hash_sample_cohort_member, resolve_sampling_fleet_size
from mesh.runtime.legacy_expert_profile import extract_expert_lane_policy, scale_1k_expert_lane_config

SLOTS = 4
LAYERS, EXPERTS, VERSIONS = 2, 8, 8


@pytest.fixture()
def owner_slots():
    AA.install_owner_host_slots(SLOTS)
    yield
    AA.install_owner_host_slots(0)


def _policy(**kw):
    # the profile the production-shape document seals (ops/launch/fine3/prodshape_ctl.py, build_template)
    return extract_expert_lane_policy(
        scale_1k_expert_lane_config(open_fleet_sparse_fold=True, poll_auth=True, owner_host_slots=SLOTS, **kw))


def _learner(pol, composer_id: int):
    # what the kit's native host gives the learner's controller: world_size = max(..., composer id + 1)
    return SimpleNamespace(_expert_policy=pol, world_size=int(composer_id) + 1, composer_id=int(composer_id), _metrics={})


def _owner_slot_takes(pol, slot: int, layer: int, expert: int, version: int, composer_id: int) -> bool:
    # mesh/runtime/expert_owner_host.py, _offer: the slot's own check of a row's cohort
    fleet = resolve_sampling_fleet_size(pol, fallback_world_size=SLOTS)
    return int(pol.sample_k) >= fleet - 1 or hash_sample_cohort_member(
        layer_ordinal=layer, expert_id=expert, base_version=version, composer_id=composer_id,
        owner_id=slot, sample_k=int(pol.sample_k), fleet_size=fleet)


def _keys():
    return [(l, e, v) for l in range(LAYERS) for e in range(EXPERTS) for v in range(VERSIONS)]


@pytest.mark.parametrize("composer_id", [LT.TIER_COMPOSER_BASE_START, LT.TIER_COMPOSER_BASE_START + 1, 20_000, 989_999])
def test_a_learner_of_the_tier_is_in_every_cohort_its_owner_slot_would_take(owner_slots, composer_id):
    pol = _policy()
    assert pol.sample_k == 16 and pol.sample_fleet_size is None
    me = _learner(pol, composer_id)
    learner_says = [Controller._composer_in_evidence_cohort(me, l, e, v, composer_id) for l, e, v in _keys()]
    owner_says = [_owner_slot_takes(pol, e % SLOTS, l, e, v, composer_id) for l, e, v in _keys()]
    assert all(owner_says), "the slot takes every learner's row when no fleet size is sealed (16 >= 4 - 1)"
    assert learner_says == owner_says, (
        f"a learner with composer id {composer_id} captures for {sum(learner_says)} of {len(learner_says)} "
        f"(expert, version) pairs; its owner slot would take {sum(owner_says)}")


@pytest.mark.parametrize("composer_id", [4, 5])
def test_a_learner_without_the_tier_is_where_it_was(owner_slots, composer_id):
    pol = _policy()
    me = _learner(pol, composer_id)
    assert all(Controller._composer_in_evidence_cohort(me, l, e, v, composer_id) for l, e, v in _keys())


@pytest.mark.parametrize("composer_id", [4, LT.TIER_COMPOSER_BASE_START, 20_000])
def test_a_sealed_fleet_size_is_the_fleet_size_of_both(owner_slots, composer_id):
    pol = _policy(sample_fleet_size=64)
    me = _learner(pol, composer_id)
    learner_says = [Controller._composer_in_evidence_cohort(me, l, e, v, composer_id) for l, e, v in _keys()]
    owner_says = [_owner_slot_takes(pol, e % SLOTS, l, e, v, composer_id) for l, e, v in _keys()]
    assert learner_says == owner_says


def test_without_owner_hosting_the_fallback_is_the_callers_as_before():
    pol = extract_expert_lane_policy(scale_1k_expert_lane_config())
    assert pol.owner_host_slots == 0
    for world in (1, 5, 24, 16_385):
        assert resolve_sampling_fleet_size(pol, fallback_world_size=world) == world
    assert resolve_sampling_fleet_size(None, fallback_world_size=7) == 7


def test_a_due_expert_the_learner_is_not_sampled_for_is_counted(owner_slots):
    # sampling that excludes a learner is by design where a fleet size is sealed; it is counted, never silent
    pol = _policy(sample_fleet_size=100_000)
    me = _learner(pol, 20_000)
    took = [Controller._in_evidence_cohort(me, l, e, v) for l, e, v in _keys()]
    assert not all(took)
    assert me._metrics.get("capture_skipped_not_in_cohort", 0.0) == float(took.count(False))


# ---- the owner-phase walk (the second gate the same run showed, an unpublished measurement/)
@pytest.mark.parametrize("composer_id", [LT.TIER_COMPOSER_BASE_START, LT.TIER_COMPOSER_BASE_START + 1, 20_000])
def test_a_learner_of_the_tier_reaches_every_experts_phase_within_one_round_of_the_owner_slots(owner_slots, composer_id):
    """In step mode every composer captures one owner's experts a step: expert e at the steps whose number
    equals e modulo the ownership modulus.  Under trusted owner hosts the owners are the slots.  A learner of
    the tier took its world size (its leased composer id plus one) as the modulus: expert e was in phase at
    step e and then not again for 16,385 steps, and the first capture is due at step 32."""
    from mesh.model.federated_relora_controller import expert_in_owner_phase, owner_phase_id

    world = composer_id + 1
    for expert in range(EXPERTS):
        hits = [s for s in range(32, 32 + SLOTS) if expert_in_owner_phase(expert, s, world)]
        assert len(hits) == 1, f"expert {expert} is in phase at steps {hits} of 32..{32 + SLOTS - 1} for world size {world}"
        assert owner_phase_id(hits[0], world) == expert % SLOTS == AA.physical_owner(expert, world)


def test_without_owner_hosting_the_phase_walk_is_the_ownership_modulus_as_before(monkeypatch):
    from mesh.model.federated_relora_controller import expert_in_owner_phase, owner_phase_id
    from mesh.runtime.owner_modulus import owner_modulus

    monkeypatch.delenv("MESH_FEDERATED_RELORA_OWNER_MODULUS", raising=False)
    owner_modulus.cache_clear()
    assert AA.owner_host_slots() == 0
    for world in (1, 6, 24):
        for step in range(0, 50):
            assert owner_phase_id(step, world) == step % world
            for expert in range(EXPERTS):
                assert expert_in_owner_phase(expert, step, world) == (expert % world == step % world)
