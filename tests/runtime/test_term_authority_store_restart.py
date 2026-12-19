"""The term authority across a control store restart, and across the LOSS of the control store.

Real store binary (three members), three validators each in its own process with its durable
record file, homes in their own processes.

- Store stopped and started with its data: the grant is still there, its holder keeps its term,
  another home gets the next term.
- Store data LOST (every member's data directory emptied; an empty store answers at the same
  addresses): no term is handed out a second time, because a validator's floor is its own record
  file, not the store. The validators' address records are lost with the store, so a home finds no
  validator (no term at all) until each validator announces its address again (here: the validator
  processes are restarted, which is when they announce).
- Store lost AND two of the three validators' record files lost: nobody can know what those two
  signed, so there is no term at all until the operator gives them a floor; a term already granted
  is not granted again. One file lost: that validator learns the floors from the other two.
"""
from __future__ import annotations

import os

import pytest

from mesh.runtime import trunk_term_grant as TG
from tests.runtime.test_term_authority_signed_grants import World

VALIDATORS = ("val-0", "val-1", "val-2")


@pytest.fixture
def world(tmp_path):
    w = World(tmp_path)
    try:
        yield w
    finally:
        w.close()


def _restart_validators(world, *, forget=()):
    for vid in VALIDATORS:
        world.stop_signer(vid)
    for vid in forget:
        os.remove(world.tmp / vid / "terms.json")
    for vid in VALIDATORS:
        world.start_signer(vid)


def test_store_restarted_with_its_data_keeps_every_grant(world):
    f = 7
    g1 = world.home(101, f)
    assert g1["term"] == 1
    world.restart_store()
    cur, _raw, _mod = TG.read_grant(world.store, world.ro, f)
    assert cur is not None and (cur["term"], cur["holder_id"]) == (1, 101)
    assert world.home(101, f)["term"] == 1                      # the holder keeps its term
    g2 = world.home(102, f)
    assert (g2["term"], g2["holder_id"]) == (2, 102)            # another home: the next term, never term 1
    assert {(g["term"], g["holder_id"]) for g in world.logged(f)} == {(1, 101), (2, 102)}


def test_store_lost_no_term_is_granted_twice_while_the_validators_keep_their_records(world):
    f = 8
    assert world.home(101, f)["term"] == 1
    assert world.home(102, f)["term"] == 2
    world.restart_store(lose_data=True)
    assert TG.read_grant(world.store, world.ro, f) == (None, None, 0)
    assert TG.read_signer_urls(world.store, world.ro) == {}     # the validators' addresses went with the store
    # (the homes of this file are handed the validators' addresses; a real home reads them from the store
    #  and so has no term until the validators announce again, which a restart of each does)
    _restart_validators(world)
    assert sorted(TG.read_signer_urls(world.store, world.ro)) == list(VALIDATORS)
    g = world.home(103, f)
    assert (g.get("term"), g.get("holder_id")) == (3, 103), g  # above everything granted before the loss
    back = world.home(101, f)
    assert back.get("term") == 4, back                          # the first holder does not get term 1 back


def test_store_lost_and_two_of_three_validators_lose_their_records_no_term_is_granted_twice(world):
    """A validator that starts without its record file does not sign from zero: it needs the floors of
    the other validators (enough of them that one remembers any grant it may have signed) or a floor
    file from the operator. With two of three files gone nobody can know what those two signed, so
    there is NO term until the operator says where to go on from."""
    f = 9
    assert world.home(101, f)["term"] == 1
    world.restart_store(lose_data=True)
    _restart_validators(world, forget=("val-0", "val-1"))
    g = world.home(102, f)
    assert "raw" not in g and "error" in g, f"a term was granted by validators that forgot what they signed: {g}"
    assert world.logged(f) == []
    # the operator gives the two validators a floor (every term up to 1 counts as used), one after the other
    for vid in ("val-0", "val-1"):
        world.stop_signer(vid)
        world.operator_floor(vid, 1)
        world.start_signer(vid)
    g = world.home(102, f)
    assert (g.get("term"), g.get("holder_id")) == (2, 102), g       # on from above the floor: never term 1 again


def test_one_validator_without_its_file_learns_the_floors_from_the_others(world):
    f = 10
    assert world.home(101, f)["term"] == 1
    assert world.home(102, f)["term"] == 2
    world.restart_store(lose_data=True)
    _restart_validators(world, forget=("val-2",))
    # val-2 asked val-0 and val-1 and holds their floors now: it refuses terms 1 and 2 like they do
    refused = world.relay_attacker(f, "replay_claim", *world.captured_claim(101, f, 2))
    assert [r["code"] for r in refused["replay"]] == [409, 409, 409], refused
    g = world.home(103, f)
    assert (g.get("term"), g.get("holder_id")) == (3, 103), g


def test_a_validator_never_starts_signing_without_a_record_or_a_floor(world, tmp_path):
    """First start included: the record file is made by the operator's step, not by the signer."""
    world.stop_signer("val-0")
    os.remove(world.tmp / "val-0" / "terms.json")
    world.start_signer("val-0")
    world.stop_signer("val-1")
    world.stop_signer("val-2")                      # nobody to learn floors from
    out = world.relay_attacker(11, "floors")       # the lone validator tells a caller with no sealed key nothing
    assert out["floors"] == [{"code": 403}], out
    g = world.home(101, 11)
    assert "raw" not in g and "error" in g, g
