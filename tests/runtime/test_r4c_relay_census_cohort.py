"""The census cohort rule at a relay's evidence ingress: never stricter than the owner slot
(mesh/runtime/backbone/evidence_cohort_census.py; the coordinator's item 4 of the continuation).

Before: in a run that draws its cohorts from the signed learner census the relay refused nothing for the
cohort (`_evidence_cohort_member` answered None), so a hostile learner had every relay store and deliver
rows for every expert from the first second.

The census module is the census lane's (branch the census lane). Where this tree does not hold it yet, the
test reads it from that branch's pushed head, as it is, and skips when the branch is not there.
"""
from __future__ import annotations

import importlib.util
import random
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from mesh.runtime.backbone import evidence_cohort_census as ECC

REPO = Path(__file__).resolve().parents[2]


def _census_module(tmp):
    try:
        from mesh.runtime import expert_census as mod
        return mod
    except ImportError:
        pass
    got = subprocess.run(["git", "-C", str(REPO), "show", "the census lane:mesh/runtime/expert_census.py"],
                         capture_output=True, timeout=30)
    if got.returncode != 0 or not got.stdout:
        pytest.skip("the census lane's module is neither in this tree nor on the census lane here")
    path = Path(tmp) / "expert_census_of_the_census_lane.py"
    path.write_bytes(got.stdout)
    spec = importlib.util.spec_from_file_location("expert_census_of_the_census_lane", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def EC(tmp_path_factory):
    return _census_module(tmp_path_factory.mktemp("census"))


def _rule(EC):
    return EC.CensusPolicy(sample_k=16, oversample_milli=2000, redraw_epochs=2, epoch_s=30)


def test_property_the_relay_admits_every_row_the_slot_admits(EC):
    """Random versions, learners, censuses and delays: whenever the SLOT's own rule admits a row (at its
    census, one epoch later or the same, with up to half or double the learners, whatever epoch it made
    the version at), the relay's bound admitted it."""
    rule = _rule(EC)
    rng = random.Random(20261218)
    admitted_by_slot = refused_by_relay = 0
    for _ in range(40_000):
        learners = rng.choice([8, 40, 200, 1000, 5000])
        epoch_r = rng.randint(1, 40)
        prev = max(1, int(learners * rng.choice([0.9, 1.0, 1.12])))
        relay_census = EC.Census("r", epoch_r, learners, prev, 1, 1)
        start = rng.randint(1, epoch_r)                                  # the slot made the version at some earlier epoch
        epoch_s = epoch_r + rng.choice([0, 0, 1])                        # the row reaches the slot now or an epoch later
        slot_learners = learners if epoch_s == epoch_r else max(1, int(learners * rng.choice([0.5, 0.88, 1.0, 1.13, 2.0])))
        slot_census = EC.Census("r", epoch_s, slot_learners, learners if epoch_s != epoch_r else prev, 1, 2)
        book = EC.SlotCohortBook(rule)
        e, v, c = rng.randrange(64), rng.randint(1, 9), rng.getrandbits(31)
        book.note_version("k", v, start)
        slot_ok, _w = book.admits(slot_census, wire_key="k", layer_ordinal=0, expert_id=e, base_version=v, composer_id=c)
        relay_ok = ECC.relay_cohort_member(EC, rule, relay_census, layer_ordinal=0, expert_id=e, base_version=v, composer_id=c)
        if slot_ok:
            admitted_by_slot += 1
            assert relay_ok is True, (learners, epoch_r, start, epoch_s, slot_learners, e, v, c)
        elif relay_ok is False:
            refused_by_relay += 1
    assert admitted_by_slot > 5_000 and refused_by_relay > 500, (admitted_by_slot, refused_by_relay)


def test_in_the_first_epochs_the_relay_refuses_most_of_a_flood_and_later_none(EC):
    rule = _rule(EC)
    flood = [(e, c) for e in range(64) for c in range(100, 120)]

    def refused(epoch, start_epoch=None):
        census = EC.Census("r", epoch, 1000, 1000, 1, 1)
        return sum(1 for e, c in flood if ECC.relay_cohort_member(EC, rule, census, layer_ordinal=0, expert_id=e, base_version=3,
                                                                  composer_id=c, start_epoch=start_epoch) is False)

    assert refused(1) > 0.8 * len(flood)                                 # 1,000 learners, 32 expected a version, two slacks
    bites = ECC.epochs_the_relay_rule_bites(EC, rule, 1000)
    assert bites == 7 and refused(bites) > 0 and refused(bites + 1) == 0 and refused(200) == 0   # the run's first 7 census epochs
    # with the version's start epoch known (not carried in a signed head today) it bites at any epoch of the run
    assert refused(200, start_epoch=199) > 0.8 * len(flood)
    assert ECC.epochs_the_relay_rule_bites(EC, rule, 20) == 0            # a fleet at or under the cohort: everybody is in


def test_no_census_yet_or_no_module_or_no_view_is_no_rule(EC, monkeypatch):
    rule = _rule(EC)
    for census in (None, EC.Census("r"), EC.Census("r", 0, 500, 0, 0, 0)):
        assert ECC.relay_cohort_member(EC, rule, census, layer_ordinal=0, expert_id=1, base_version=1, composer_id=5) is None

    from mesh.runtime.backbone.server import BackboneServicer

    sv = object.__new__(BackboneServicer)
    manifest = SimpleNamespace(key=SimpleNamespace(layer_index=0, expert_id=1), base_version=3, composer_id=105)
    # the relay's servicer: with the census module and a view it answers by the rule; without a view, None
    monkeypatch.setitem(sys.modules, "mesh.runtime.expert_census", EC)
    import mesh.runtime as _rt
    monkeypatch.setattr(_rt, "expert_census", EC, raising=False)
    monkeypatch.setattr(EC, "census_policy", lambda ro: rule)
    sv._sealed_run_object = lambda: {"run_id": "r"}
    assert sv._evidence_census_cohort_member("r", manifest) is None      # this relay holds no census view
    sv._expert_census_view = lambda run_id: SimpleNamespace(current=lambda: EC.Census("r", 1, 1000, 1000, 1, 1))
    want = ECC.relay_cohort_member(EC, rule, EC.Census("r", 1, 1000, 1000, 1, 1), layer_ordinal=0, expert_id=1, base_version=3, composer_id=105)
    assert want is not None and sv._evidence_census_cohort_member("r", manifest) is want
    sv._expert_census_view = lambda run_id: SimpleNamespace(current=lambda: EC.Census("r"))
    assert sv._evidence_census_cohort_member("r", manifest) is None      # no census issued yet
