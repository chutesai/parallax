"""One compromised relay must not get two homes to sign at one term.

The hole (second review, section 4; first on the list of unfixed criticals): the relay that
answers a home's lease call names the term. With the term row of the control store
(``legacy_trunk_home.relay_ids``, mesh/runtime/trunk_seats.py) it is still the relay that claims
the row and the relay's answer that the home believes, so a relay that simply answers "granted,
term 5" to two homes has two honest homes signing records at term 5, and both signatures pass the
check every learner and every other relay applies to a record.

Closed by sealed ``legacy_trunk_home.signed_terms`` (mesh/runtime/trunk_term_grant.py): the home
takes the relay's term as a proposal and leads only once a quorum of validators has signed that
(fragment, term) over to ITS sealed key; a quorum signs a term for one home.

Real and separate: the control store binary, three validators each in its own process, the
compromised relay in its own process on its own listener (it holds no home key and no validator
key), and two homes, each its own process, taking the lease through the real home transport and
signing with the real home key. Records are judged here by ``verify_relayed_record``, the one
function a learner or a home uses for a record taken from a relay.
"""
from __future__ import annotations

import json
import subprocess
import sys
import time

import pytest

from mesh.runtime import trunk_term_grant as TG
from mesh.runtime.backbone.trunk_auth import TrunkAuthError, verify_relayed_record
from tests.runtime.test_term_authority_signed_grants import HERE, RUN_ID, World, _env

FRAGMENTS = (1, 3)


@pytest.fixture
def world(tmp_path):
    w = World(tmp_path)
    try:
        yield w
    finally:
        w.close()


def _lying_relay(world, term: int) -> tuple[subprocess.Popen, str]:
    proc = subprocess.Popen([sys.executable, str(HERE / "_term_lying_relay.py"), str(term)], env=_env(),
                            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    world.table.add(proc, ["lying-relay", str(term)], f"lying-relay-{term}-{time.time_ns()}")
    line = proc.stdout.readline()
    assert line.startswith("ADDR "), (line, proc.stderr.read()[-2000:] if proc.poll() is not None else "")
    return proc, line.split()[1]


def _home_argv(world, addr: str, holder: int) -> list[str]:
    return [sys.executable, str(HERE / "_term_home_lease_proc.py"), addr, str(world.ro_path), str(holder),
            str(world.home_seed_files[holder]), world.endpoints, world.url_list(), ",".join(str(f) for f in FRAGMENTS)]


def _homes(world, addr: str, holders) -> dict[int, dict]:
    procs = {h: subprocess.Popen(_home_argv(world, addr, h), env=_env(), stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                 text=True) for h in holders}
    out = {}
    for h, proc in procs.items():
        world.table.add(proc, ["home-lease", str(h)], f"home-lease-{h}-{time.time_ns()}")
    for h, proc in procs.items():
        stdout, stderr = proc.communicate(timeout=180)
        assert proc.returncode == 0, stderr[-3000:]
        out[h] = json.loads(stdout.strip().splitlines()[-1])
    return out


def _believed(world, answers) -> dict[tuple[int, int], set[int]]:
    """(fragment, term) -> the homes whose signed record at that term a learner would believe."""
    keys = {int(h): pub for h, pub in world.home_pubs.items()}
    seen: dict[tuple[int, int], set[int]] = {}
    for holder, ans in answers.items():
        for f, item in (ans.get("proofs") or {}).items():
            rec, proof = item["record"], item["proof"]
            try:
                term = verify_relayed_record(run_id=RUN_ID, home_pubkeys=keys, record=rec,
                                             proofs_by_key={f"{rec['fragment_id']}:{rec['version']}": proof})
            except TrunkAuthError:
                continue
            seen.setdefault((int(f), int(term)), set()).add(int(holder))
    return seen


def _home_twice(world, addr: str, holder: int):
    """A home process that leases, and renews when a line arrives on its stdin."""
    proc = subprocess.Popen(_home_argv(world, addr, holder) + ["renew"], env=_env(), stdin=subprocess.PIPE,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    world.table.add(proc, ["home-lease-twice", str(holder)], f"home-lease-twice-{holder}-{time.time_ns()}")
    first = json.loads(proc.stdout.readline())

    def renew() -> dict:
        proc.stdin.write("\n")
        proc.stdin.flush()
        out, err = proc.communicate(timeout=120)
        assert proc.returncode == 0, err[-3000:]
        return json.loads(out.strip().splitlines()[-1])

    return first, renew


# Since the third review (S6) the number a relay answers a lease call with decides nothing: a relay says
# whether the lease is this home's, the validators say at which term (the next one after what a quorum
# of them knows). The three scenes below are the second review's, with the outcomes of that rule: a relay
# that lets two homes through gets two homes at two DIFFERENT terms, of which the lower stops at its next
# renewal; never two homes at one term.

def test_a_relay_that_tells_two_homes_one_term_never_gets_two_homes_at_one_term(world):
    _proc, addr = _lying_relay(world, 5)
    (a1, renew_a), (a2, renew_b) = _home_twice(world, addr, 101), _home_twice(world, addr, 102)
    answers = {101: a1, 102: a2}
    believed = _believed(world, answers)
    shared = {k: v for k, v in believed.items() if len(v) > 1}
    assert not shared, f"two homes signed at one term and both records verify: {shared}"
    terms = {h: a.get("term") for h, a in answers.items() if a["leads"]}
    assert 5 not in terms.values(), f"a home leads at the number the relay named: {answers}"
    assert len(set(terms.values())) == len(terms), terms              # each home that leads has its own term
    after = {101: renew_a(), 102: renew_b()}
    still = [h for h, a in after.items() if a["leads"]]
    assert len(still) == 1, f"after one renewal exactly the home of the newest grant leads: {after}"
    winner, loser = still[0], ({101, 102} - set(still)).pop()
    assert after[loser]["reason"].startswith("term_not_granted"), after[loser]
    for f in FRAGMENTS:
        cur, _raw, _mod = TG.read_grant(world.store, world.ro, f)
        assert cur is not None and (cur["term"], cur["holder_id"]) == (after[winner]["term"], winner)


def test_a_relay_that_keeps_its_own_number_gets_no_home(world):
    """A relay that does not run the lease at the term the validators granted is a relay this home
    does not lead through (it would refuse the home's records, or lie about them)."""
    proc = subprocess.Popen([sys.executable, str(HERE / "_term_lying_relay.py"), "5", "stubborn"], env=_env(),
                            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    world.table.add(proc, ["lying-relay", "5", "stubborn"], f"lying-relay-stubborn-{time.time_ns()}")
    addr = proc.stdout.readline().split()[1]
    answers = _homes(world, addr, (101, 102))
    assert [a["leads"] for a in answers.values()] == [False, False], answers
    assert all(a["reason"].startswith("relay_not_at_granted_term") for a in answers.values()), answers
    assert not _believed(world, answers)


def test_a_takeover_is_a_higher_term_and_the_deposed_home_stops_leading(world):
    _p5, addr5 = _lying_relay(world, 5)
    first, renew_first = _home_twice(world, addr5, 101)
    assert first["leads"] and first["term"] == 1, first
    # a relay gives the lease to home 102: the next term, from the validators
    second = _homes(world, addr5, (102,))[102]
    assert second["leads"] and second["term"] == 2, second
    # home 101 renews (its relay never learned, or lies): a quorum no longer affirms its term
    back = renew_first()
    assert back["leads"] is False and back["reason"].startswith("term_not_granted"), back
    believed = _believed(world, {101: first, 102: second})
    assert believed == {(1, 1): {101}, (3, 1): {101}, (1, 2): {102}, (3, 2): {102}}


def test_a_relay_naming_a_term_far_ahead_costs_nothing(world):
    """A relay that burned terms, or lies high: the home's term is the next one all the same (before
    the third review a home took the relay's number: 2**62 there stopped the fragment for good)."""
    _p, addr = _lying_relay(world, 1 << 62)
    got = _homes(world, addr, (101,))[101]
    assert got["leads"] and got["term"] == 1, got
    _p2, addr2 = _lying_relay(world, 1_000_001)
    nxt = _homes(world, addr2, (102,))[102]
    assert nxt["leads"] and nxt["term"] == 2, nxt
