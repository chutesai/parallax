"""Sealed signed terms, one validator host that does not answer (a firewall that drops, a hung process):
what a home's lease renewal costs.

At every renewal a home asks the validators whether a quorum still affirms its term, for each fragment of
its lease. Before this lane it asked EVERY validator again for EVERY fragment: one validator that lets
each question run into its 5 s bound cost a home with eight fragments 40 s per renewal, twice the renewal
period of a 60 s lease. Now a validator that failed to answer one question is not asked again for the
other fragments of the SAME renewal (the next renewal asks it again): one bound per renewal.

A unit of the home's term hook: the validators here are three stand-ins that count their calls (the
rule under test is the hook's own loop; no signature is involved in an affirmation count).
"""
from __future__ import annotations

from mesh.runtime import trunk_term_grant as TG


class _Validator:
    def __init__(self, answer: int | None) -> None:
        self.answer, self.asked = answer, 0

    def __call__(self, *_a, **_k):                       # the claim path, not used here
        raise AssertionError("no claim is made in this test")

    def current(self, fragment: int) -> int:
        self.asked += 1
        if self.answer is None:
            raise TimeoutError("no answer")
        return self.answer


class _Store:
    def get(self, _key):
        return None, 0


def _claimer(monkeypatch, validators, *, held: int = 1, fragments=range(8)):
    ro = {"run_id": "r", "legacy_trunk_home": {"signed_terms": True, "home_pubkeys": {"100": "11" * 32}}}
    monkeypatch.setattr(TG, "_validators", lambda _ro: ({f"v{i}": b"" for i in range(len(validators))}, len(validators) // 2 + 1))
    claimer = TG.HomeTermClaimer(_Store(), ro, holder_id=100, home_seed=b"\x01" * 32, ask=list(validators))
    claimer.grants.update({int(f): b"grant" for f in fragments})
    monkeypatch.setattr(TG, "verify_grant", lambda raw, _ro, fragment=None, **_k: {"term": held, "fragment": fragment})
    return claimer


def test_a_validator_that_does_not_answer_is_asked_once_a_renewal_not_once_a_fragment(monkeypatch):
    silent, a, b = _Validator(None), _Validator(1), _Validator(1)
    claimer = _claimer(monkeypatch, [silent, a, b])
    assert claimer(list(range(8)), 1) == 1                # two of three affirm term 1: the home keeps it
    assert (a.asked, b.asked) == (8, 8)
    assert silent.asked == 1, f"the silent validator was asked {silent.asked} times in one renewal"
    assert claimer(list(range(8)), 1) == 1                # the next renewal asks it again (it may be back)
    assert silent.asked == 2


def test_the_quorum_rule_is_unchanged(monkeypatch):
    import pytest

    # two of three silent: no term without the authority
    claimer = _claimer(monkeypatch, [_Validator(None), _Validator(None), _Validator(1)])
    with pytest.raises(TG.TermRefused, match="only 1 of the 2 validators needed answered"):
        claimer(list(range(8)), 1)
    # a quorum knows a later term: deposed, grants forgotten
    claimer = _claimer(monkeypatch, [_Validator(2), _Validator(2), _Validator(1)])
    with pytest.raises(TG.TermRefused, match="no longer puts it at term 1"):
        claimer(list(range(8)), 1)
    assert claimer.grants == {}
