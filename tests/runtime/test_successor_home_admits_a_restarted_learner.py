"""A trunk home that starts after a learner was restarted must still admit that learner to its roster.

Met on the first production run on hardware (a hardware run, 2026-12-18): the learner was stopped and started again
from its local checkpoint (19:54Z: same key, a new admission, participant incarnation 2 in its member record;
its trunk state restored from the checkpoint keeps the TRUNK incarnation 1 in every offer envelope), then trunk
home 1 was killed (20:29:45Z) and its launcher started a successor. The two homes that had admitted the
learner before its restart went on taking its offers. The successor refused every offer to its eight
fragments, `trunk_auto_learner_refused:not_live`, for good: its roster guard compared the member record's
incarnation (2) with the offer ENVELOPE's incarnation (1). The offer's signed author header states the
participant incarnation (2), and the author check, which runs first on the same offer, had already found the
member live under it.

Without the learner tier (open admission, member rows) the roster guard now judges the member row under the
participant incarnation that the author check verified for that node and envelope incarnation. An offer whose
author was not verified is judged as before (the envelope's incarnation: fail closed)."""
from __future__ import annotations

from types import SimpleNamespace

import ops.a1.run_syncer_home as RH


def _home():
    home = object.__new__(RH.Home)
    calls = []

    def member_check(node_id, incarnation, *, pubkey=None):
        calls.append((int(node_id), int(incarnation)))
        return None if int(incarnation) == 2 else "not_live"       # the member record says incarnation 2
    home._check_auto_admit_node = member_check
    home._oa_run_object = {"run_id": "aa" * 16}
    return home, calls


def test_the_roster_guard_uses_the_participant_incarnation_the_author_check_verified(monkeypatch):
    home, calls = _home()
    monkeypatch.setattr(RH, "verify_offer_author_signature",
                        lambda env, packets, auth, **kw: (None, {"node_id": 1193395796, "incarnation": 2, "pub": b"\x01" * 32}))
    env = SimpleNamespace(node_id=1193395796, incarnation=1, _learner_auth={"x": "y"})
    assert home._check_offer_author(env, {}) is None                    # the author check: live under incarnation 2
    assert calls == [(1193395796, 2)]
    # the syncer's roster guard is called with the envelope's incarnation (1)
    assert home._check_auto_admit_envelope_node(1193395796, 1) is None
    assert calls[-1] == (1193395796, 2), "the roster guard judged the member row under the envelope's incarnation"


def test_an_offer_whose_author_was_not_verified_is_judged_as_before(monkeypatch):
    home, calls = _home()
    assert home._check_auto_admit_envelope_node(1193395796, 1) == "not_live"
    assert calls == [(1193395796, 1)]
    # a refused author check registers nothing
    monkeypatch.setattr(RH, "verify_offer_author_signature", lambda env, packets, auth, **kw: ("bad_signature", None))
    env = SimpleNamespace(node_id=1193395796, incarnation=1, _learner_auth={})
    assert home._check_offer_author(env, {}) == "bad_signature"
    assert home._check_auto_admit_envelope_node(1193395796, 1) == "not_live"


def test_another_node_or_another_envelope_incarnation_is_not_covered(monkeypatch):
    home, calls = _home()
    monkeypatch.setattr(RH, "verify_offer_author_signature",
                        lambda env, packets, auth, **kw: (None, {"node_id": 7, "incarnation": 2, "pub": b"\x01" * 32}))
    assert home._check_offer_author(SimpleNamespace(node_id=7, incarnation=1, _learner_auth={}), {}) is None
    assert home._check_auto_admit_envelope_node(8, 1) == "not_live"       # another node
    assert home._check_auto_admit_envelope_node(7, 3) == "not_live"       # another envelope incarnation of the node
    assert calls[-2:] == [(8, 1), (7, 3)]
