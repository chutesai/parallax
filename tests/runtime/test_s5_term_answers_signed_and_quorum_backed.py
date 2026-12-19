"""Third review, S5 (and S4 part 2): the validators' answers about terms are signed, one validator's
word stops no home, the listener serves under slow callers, and a lying validator cannot use up a
recovering validator's terms.

What was wrong:

* A home asked each validator ``GET /v1/term?fragment=N`` over plain HTTP, got an UNSIGNED number
  and took the HIGHEST of them: one party between a home and one validator, or one validator that
  lies, answered 2**53-1 and every home's next claim and renewal was refused (a claim even went
  one above it: out of range, for good).
* The listener was a thread per connection with eight places and a five second read: a caller
  with no key holding eight requests open took them all.
* A validator that lost its record file took the HIGHEST floor any other validator stated: one
  liar stating 2**53-1 left it refusing every term for ever.

Now: the question is signed by the sealed key of who asks (a home; for floors, a validator) and
the answer by the validator, bound to the asker's nonce (``current_statement``,
``verify_term_statement``); a home leads at a term only when a QUORUM of validators answers at or
below it (``quorum_affirms``) and claims one above what a quorum knows (``quorum_known_term``);
the listener is the admission service's bounded server with a class and a per-address bound for
signing and for questions; recovered floors are cut at ``MAX_TERM_STEP`` above what the answers
agree on and the store's signed grants prove.

The limit, stated (unpublished engineering notes, term authority): with two of three, quorums share ONE
validator. A validator that lies DOWNWARDS about a grant it co-signed can hide that grant from a
deposed home, and one that signs the same term for two homes splits it (S4 part 1): that needs
three of four.

Real here: every validator is its own process with its own seed file
(tests/runtime/_term_signer_proc.py), the control store is the real binary, every home is
its own process with its own key (tests/runtime/_term_home_proc.py). The attackers are
separate processes (tests/runtime/_term_liar.py): a party in between holds no key; the
compromised validator holds ONE validator's seed, as that word means.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import pytest

from mesh.runtime import trunk_term_grant as TG
from mesh.wire import cbor
from tests.runtime.test_term_authority_signed_grants import HERE, World, _env

MAX_TERM = (1 << 53) - 1


@pytest.fixture
def world(tmp_path):
    w = World(tmp_path)
    try:
        yield w
    finally:
        w.close()


def _liar(world, *argv) -> tuple[subprocess.Popen, str]:
    proc = subprocess.Popen([sys.executable, str(HERE / "_term_liar.py"), *[str(a) for a in argv]], env=_env(),
                            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    world.table.add(proc, ["term-liar", *[str(a) for a in argv[:2]]], f"term-liar-{time.time_ns()}")
    line = proc.stdout.readline()
    assert line.strip(), proc.stderr.read()[-2000:] if proc.poll() is not None else "no line"
    return proc, line.split()[-1]


def _home(world, holder: int, fragments, urls: str, rounds: int = 1, timeout: float = 120.0) -> list[dict]:
    out = subprocess.run(
        [sys.executable, str(HERE / "_term_home_proc.py"), str(world.ro_path), world.endpoints, str(holder),
         str(world.home_seed_files[holder]), urls, ",".join(str(f) for f in fragments), str(rounds), repr(time.time())],
        env=_env(), capture_output=True, text=True, timeout=timeout)
    assert out.returncode == 0, out.stderr[-3000:]
    return [json.loads(line) for line in out.stdout.splitlines() if line.strip()]


def test_a_party_between_a_home_and_one_validator_cannot_stop_the_home(world):
    _proc, between = _liar(world, "mitm", world.urls["val-2"])
    urls = f"val-0={world.urls['val-0']},val-1={world.urls['val-1']},val-2={between}"
    first = _home(world, 101, [4], urls)[0]
    assert first.get("term") == 1 and first.get("holder_id") == 101, (
        f"one forged answer on one validator's link stopped the claim: {first}")
    again = _home(world, 101, [4], urls)[0]              # the home again (a restart): it keeps its term
    assert again.get("term") == 1, again
    other = _home(world, 102, [4], urls)[0]              # a takeover is the NEXT term, not one after 2**53-1
    assert other.get("term") == 2 and other.get("holder_id") == 102, other


def test_one_validator_that_answers_the_highest_term_with_its_real_key_stops_nobody(world):
    world.stop_signer("val-2")
    _proc, liar_url = _liar(world, "validator", world.tmp / "val-2", "val-2", world.ro_path, world.endpoints)
    urls = f"val-0={world.urls['val-0']},val-1={world.urls['val-1']},val-2={liar_url}"
    lines = _home(world, 101, [6, 7], urls, rounds=2)
    assert [(x.get("fragment"), x.get("term")) for x in lines] == [(6, 1), (7, 1), (6, 1), (7, 1)], (
        f"one validator answering 2**53-1 (validly signed) stopped a home: {lines}")
    # nothing went near the end of the term space
    for f in (6, 7):
        cur, _raw, _mod = TG.read_grant(world.store, world.ro, f)
        assert cur is not None and cur["term"] == 1 and set(cur["signers"]) == {"val-0", "val-1"}


def test_the_listener_serves_a_home_while_one_address_holds_many_requests_that_never_end(world):
    slow = subprocess.Popen([sys.executable, str(HERE / "_term_liar.py"), "slow", world.url_list(), "24", "25"],
                            env=_env(), stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    world.table.add(slow, ["term-slow"], f"term-slow-{time.time_ns()}")
    assert slow.stdout.readline().strip() == "HOLDING"
    time.sleep(1.0)
    got = []
    for i in range(3):                                   # three claims while the requests are held
        got.append(world.home(101 + i, 9))
        time.sleep(1.0)
    assert [g.get("term") for g in got] == [1, 2, 3], f"slow callers with no key kept the homes out: {got}"
    slow.wait(timeout=60)


def test_no_answer_without_a_sealed_askers_signature_and_no_unsigned_term_answer(world):
    url = world.urls["val-0"]
    with pytest.raises(urllib.error.HTTPError) as err:
        urllib.request.urlopen(f"{url}/v1/term?fragment=0", timeout=5.0)
    assert err.value.code == 404, "the unsigned term answer still exists"
    from nacl.signing import SigningKey

    nonce = os.urandom(16)
    stranger = TG.signed_ask(world.ro, what="term", who="101", seed=bytes(SigningKey.generate()), fragment=0, nonce=nonce)
    with pytest.raises(urllib.error.HTTPError) as err:
        TG._post_cbor(f"{url}/v1/term", stranger, timeout_s=5.0, limit=1024)
    assert err.value.code == 403
    seed = world.home_seed_files[101].read_bytes()
    raw = TG._post_cbor(f"{url}/v1/term", TG.signed_ask(world.ro, what="term", who="101", seed=seed, fragment=0, nonce=nonce),
                        timeout_s=5.0, limit=1024)
    assert TG.verify_term_statement(raw, world.ro, validator_id="val-0", fragment=0, nonce=nonce) == 0
    for kw in (dict(validator_id="val-1", fragment=0, nonce=nonce), dict(validator_id="val-0", fragment=1, nonce=nonce),
               dict(validator_id="val-0", fragment=0, nonce=os.urandom(16))):
        with pytest.raises(Exception):                   # another validator, another fragment, another question
            TG.verify_term_statement(raw, world.ro, **kw)
    # a home's key does not ask for floors, and a statement cannot be changed on the way
    with pytest.raises(urllib.error.HTTPError) as err:
        TG._post_cbor(f"{url}/v1/floors", TG.signed_ask(world.ro, what="floors", who="101", seed=seed, fragment=0, nonce=nonce),
                      timeout_s=5.0, limit=1 << 20)
    assert err.value.code == 403
    doc = cbor.decode(raw)
    forged = cbor.encode({"payload": dict(doc["payload"], term=MAX_TERM), "sig": doc["sig"]})
    with pytest.raises(Exception):
        TG.verify_term_statement(forged, world.ro, validator_id="val-0", fragment=0, nonce=nonce)


def test_a_validator_that_lies_about_its_floors_cannot_use_up_a_recovering_validators_terms(world):
    assert world.home(101, 12).get("term") == 1          # one real grant: (12, 1)
    world.stop_signer("val-2")
    _proc, _liar_url = _liar(world, "validator", world.tmp / "val-2", "val-2", world.ro_path, world.endpoints)
    world.stop_signer("val-0")
    os.remove(world.tmp / "val-0" / "terms.json")        # val-0 lost its record: it learns floors from val-1 and the liar
    world.start_signer("val-0")
    urls = f"val-0={world.urls['val-0']},val-1={world.urls['val-1']}"
    deadline = time.time() + 40.0
    got: dict = {}
    while time.time() < deadline:
        got = _home(world, 102, [12], urls)[0]
        if "term" in got:
            break
        time.sleep(1.0)
    state = json.loads((world.tmp / "val-0" / "terms.json").read_text()) if (world.tmp / "val-0" / "terms.json").exists() else {}
    assert got.get("holder_id") == 102 and 2 <= got.get("term", 0) <= 1 + TG.MAX_TERM_STEP // 2 + 13, (
        f"the recovering validator refuses every term after one validator stated 2**53-1: {got}; its record: "
        f"min_term={state.get('min_term')}")
    assert int(state.get("min_term", 0)) <= 1 + TG.MAX_TERM_STEP // 2          # a lie costs half a step of 2**53


def test_what_a_quorum_backs():
    known, affirms = TG.quorum_known_term, TG.quorum_affirms
    # one validator lying upwards moves nothing
    assert known([MAX_TERM, 7, 7], 2) == 7 and affirms([MAX_TERM, 7, 7], 2, 7)
    assert known([MAX_TERM, 7], 2) == 7 and not affirms([MAX_TERM, 7], 2, 7)      # two answers: no quorum affirms 7
    # a later grant (9, signed by two) is never affirmed away by validators that crash or are behind:
    # at most one validator is outside its signers
    assert not affirms([9, 7], 2, 7) and not affirms([9, 9, 7], 2, 7) and not affirms([9], 2, 7)
    assert known([9, 9, 7], 2) == 9 and known([9, 7], 2) == 7 and known([9], 2) == 0
    assert affirms([7, 7], 2, 7) and affirms([7, 3, 0], 2, 7)
    # the lowest term a quorum of the answering validators would sign: one naming 2**53-1 is outvoted
    nxt = TG.quorum_next_term
    assert nxt([3, 3, MAX_TERM], 2) == 3 and nxt([3, 900, MAX_TERM], 2) == 900 and nxt([MAX_TERM], 2) == 0
