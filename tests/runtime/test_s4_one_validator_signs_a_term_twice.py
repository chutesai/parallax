"""Third review, S4 part 1: ONE compromised validator of three signs one term over to two homes.

This cannot be PREVENTED with two of three, and the first test shows it still happens: two quorums
of two share one validator, and when that one signs both, each home holds a grant that verifies.
Preventing it takes three of four (the decision is the owner's: unpublished engineering notes).

What this round adds is that the split is DETECTED by every party that comes to see both sides, and
that the fragment is then STOPPED instead of split:

* each grant names the grant it follows, and an honest validator signs a claim only when it can
  verify that predecessor; a validator remembers (on disk) the newest verified grant it has seen;
* a validator that sees a second, different grant of a term it has seen one of, a home that finds
  another grant of its own term in the store, a relay's or learner's grant book shown both: each
  raises the alarm ``TRUNK_TERM_SPLIT``, serves nothing of the fragment from that term on, and
  (with a store client) writes the two grants as evidence that proves itself;
* every other validator, relay and learner that reads the evidence stops the fragment too.

Before, nobody noticed: the home that could not publish its grant took the store's grant of the
same term for "the same grant", both homes went on, a reader shown the second grant refused it
and went on believing the first.

Real here: validators val-0 and val-1 are honest processes with their own seed files; val-2 is
the COMPROMISED validator: a separate process holding val-2's real seed that signs every claim
and answers term 0 (tests/runtime/_term_liar.py, ``equivocator``). The homes are honest
processes with their own keys; each reaches the compromised validator and ONE honest one (the
attacker chooses who can reach whom). A separate process with only store credentials (what a
compromised relay has) deletes the first grant's rows. The test process holds no validator key;
its grant book is a reader's.
"""
from __future__ import annotations

import json
import subprocess
import sys
import time

import pytest

from mesh.runtime import trunk_term_grant as TG
from tests.runtime.test_term_authority_signed_grants import HERE, World, _env
from tests.runtime.test_s5_term_answers_signed_and_quorum_backed import _home, _liar

F = 5


@pytest.fixture
def world(tmp_path):
    w = World(tmp_path)
    try:
        yield w
    finally:
        w.close()


def _delete_grant_rows(world, fragment: int) -> None:
    code = ("import sys\nfrom mesh.control.client import Delete, EtcdControlStore\n"
            "s = EtcdControlStore([e for e in sys.argv[1].split(',') if e], timeout=5.0)\n"
            "assert s.txn([], [Delete(k) for k in sys.argv[2:]]).succeeded\n")
    keys = [TG.GRANT_KEY.format(run_id=world.run_id, fragment=fragment),
            TG.GRANT_LOG_KEY.format(run_id=world.run_id, fragment=fragment, term=1)]
    res = subprocess.run([sys.executable, "-c", code, world.endpoints, *keys], env=_env(), capture_output=True,
                         text=True, timeout=60)
    assert res.returncode == 0, res.stderr[-2000:]


def _split_world(world):
    """The attack: (F, 1) granted to home 101 by {val-0, val-2} and to home 102 by {val-1, val-2}."""
    world.stop_signer("val-2")
    _proc, bad = _liar(world, "equivocator", world.tmp / "val-2", "val-2", world.ro_path, world.endpoints)
    side_a = f"val-0={world.urls['val-0']},val-2={bad}"
    side_b = f"val-1={world.urls['val-1']},val-2={bad}"
    a = _home(world, 101, [F], side_a, rounds=2)            # the claim, and the home again (val-0 sees its grant)
    assert [x.get("term") for x in a] == [1, 1] and a[0]["holder_id"] == 101, a
    _delete_grant_rows(world, F)                            # a relay with store credentials hides the first grant
    b = _home(world, 102, [F], side_b)
    return a[0], b[0], side_a, side_b


def test_with_two_of_three_one_validator_still_grants_one_term_to_two_homes(world):
    a, b, _sa, _sb = _split_world(world)
    assert b.get("term") == 1 and b.get("holder_id") == 102, b
    ga = TG.verify_grant(bytes.fromhex(a["raw"]), world.ro, fragment=F)
    gb = TG.verify_grant(bytes.fromhex(b["raw"]), world.ro, fragment=F)
    assert (ga["term"], gb["term"]) == (1, 1) and ga["holder_id"] != gb["holder_id"]
    assert set(ga["signers"]) == {"val-0", "val-2"} and set(gb["signers"]) == {"val-1", "val-2"}


def test_a_reader_shown_both_grants_stops_the_fragment_and_holds_the_evidence(world):
    a, b, _sa, _sb = _split_world(world)
    raw_a, raw_b = bytes.fromhex(a["raw"]), bytes.fromhex(b["raw"])
    book = TG.GrantBook(world.ro)
    ga = book.offer(raw_a)
    assert book.allows(F, 1, ga["home_pubkey"])
    with pytest.raises(Exception) as err:
        book.offer(raw_b)
    assert "TRUNK_TERM_SPLIT" in str(err.value), err.value
    assert not book.allows(F, 1, ga["home_pubkey"]), "the reader goes on believing one side of a split term"
    assert not book.allows(F, 1, world.home_pubs[102])
    term, x, y = book.split(F)
    assert term == 1 and {x, y} == {raw_a, raw_b}
    found = TG.verify_split(TG.split_evidence(raw_a, raw_b), world.ro, fragment=F)
    assert found is not None and found["term"] == 1
    # evidence cannot be made up: two copies of one grant, or grants of two terms that follow each other, prove nothing
    assert TG.verify_split(TG.split_evidence(raw_a, raw_a), world.ro) is None
    other = world.home(103, F + 1)
    assert TG.verify_split(TG.split_evidence(raw_a, bytes.fromhex(other["raw"])), world.ro) is None
    # another fragment is untouched
    book.offer(bytes.fromhex(other["raw"]))
    assert book.allows(F + 1, 1, world.home_pubs[103]) and book.split(F + 1) is None


def test_the_validators_and_both_homes_stop_and_the_evidence_is_in_the_store(world):
    a, b, side_a, side_b = _split_world(world)
    assert b.get("term") == 1, b                              # the split happened
    # home 101 comes to renew: val-0 remembers the grant it saw for (F, 1) and now reads another one
    back_a = _home(world, 101, [F], side_a)[0]
    assert "error" in back_a, f"the first home goes on after its term was granted to another home too: {back_a}"
    found = TG.read_split(world.store, world.ro, F)
    assert found is not None and found["term"] == 1, "nobody wrote down that term 1 was granted twice"
    state = json.loads((world.tmp / "val-0" / "terms.json").read_text())
    assert str(F) in state.get("split", {}), state.get("split")
    # the other side: val-1 reads the evidence and stops as well; home 102 leads nothing either
    back_b = _home(world, 102, [F], side_b)[0]
    assert "error" in back_b, f"the second home goes on: {back_b}"
    # nobody is granted a further term of the stopped fragment, by any pair of validators
    third = _home(world, 103, [F], f"val-0={world.urls['val-0']},val-1={world.urls['val-1']}")[0]
    assert "error" in third, third
    # a reader that only ever saw ONE side learns of the split from the store
    book = TG.GrantBook(world.ro)
    ga = book.offer(bytes.fromhex(a["raw"]))
    assert book.allows(F, 1, ga["home_pubkey"])
    book.refresh_from_store(world.store, F)
    assert not book.allows(F, 1, ga["home_pubkey"]) and book.split(F)[0] == 1
    # and the honest validators still serve every other fragment
    ok = _home(world, 103, [F + 2], f"val-0={world.urls['val-0']},val-1={world.urls['val-1']}")[0]
    assert ok.get("term") == 1 and ok.get("holder_id") == 103, ok


def test_a_grant_names_the_grant_it_follows_and_a_validator_checks_it(world):
    first = world.home(101, 8)
    second = world.home(102, 8)
    g1 = TG.verify_grant(bytes.fromhex(first["raw"]), world.ro, fragment=8)
    g2 = TG.verify_grant(bytes.fromhex(second["raw"]), world.ro, fragment=8)
    assert (g1["prev_term"], g1["prev_sha256"]) == (0, TG.NO_PREV)
    assert (g2["term"], g2["prev_term"], g2["prev_sha256"]) == (2, 1, g1["payload_sha256"])
    # a claim that names no predecessor, or one nobody can verify, is refused by every validator
    refused = world.relay_attacker(8, "replay_claim", *world.captured_claim(103, 8, 3))
    assert [r["code"] for r in refused["replay"]] == [409, 409, 409], refused
    # a reader that holds grant 1 and is shown a grant of term 2 following ANOTHER grant of term 1: a split
    book = TG.GrantBook(world.ro)
    book.offer(bytes.fromhex(first["raw"]))
    book.offer(bytes.fromhex(second["raw"]))                 # the honest chain: fine
    assert book.term(8) == 2 and book.split(8) is None


def test_a_validator_signs_one_claim_a_term_also_for_the_same_home(world):
    """What makes the evidence sound: an honest validator signs ONE payload a (fragment, term). It used
    to sign a second, different claim of a term for the home it had signed that term over to (with the
    store's row gone, where the predecessor rule does not see the first): two grants of one term with
    different payloads could then exist without any validator being at fault."""
    first = world.home(101, 10)
    assert first.get("term") == 1 and first.get("holder_id") == 101, first
    _delete_grant_rows(world, 10)
    replay = world.relay_attacker(10, "replay_claim", *world.captured_claim(101, 10, 1))   # another claim, same term
    assert [r["code"] for r in replay["replay"]] == [409, 409, 409], replay
