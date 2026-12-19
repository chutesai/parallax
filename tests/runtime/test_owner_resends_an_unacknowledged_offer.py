"""The simulator's owner and an offer no relay acknowledged (1,024 rung: a quorum NOOP with the hold sealed).

Seen in four of five rungs of the sixth shift: the relay in front of one fragment's home is killed; both owners'
offers for that fragment end "gave up after 3 attempts (home_unreachable)" within a second; the owner's sweep
visits the fragment again only for the NEXT version, so the home held the round open for 120 s (sealed
``legacy_trunk_home.quorum_hold_s``) for an offer that was never sent again, and closed it as a quorum NOOP.

With the hold sealed the owner keeps such an offer and sends the same envelope again on the following steps
while the fragment is still at that version. Without the key nothing is kept (behaviour as before).
"""
from __future__ import annotations

import threading
from collections import Counter
from types import SimpleNamespace

import pytest

from mesh.runtime.backbone.trunk_transport import TrunkSendRefused, TrunkTransportError
from mesh.sim import expert_owner as EO


class _Transport:
    """Stands in for the relay transport only: the owner's rule is what is tested."""

    def __init__(self, outcomes):
        self.outcomes = list(outcomes)
        self.sent = []
        self.records = []           # what poll_records returns next

    def send(self, env, packets):
        self.sent.append((env, packets))
        out = self.outcomes.pop(0) if self.outcomes else "ok"
        if out == "unreachable":
            raise TrunkTransportError("send x: no acknowledgement after 3 attempts (home_unreachable)")
        if out == "stale":
            raise TrunkSendRefused("stale_version", {})

    def poll_records(self, fid, since):
        out, self.records = self.records, []
        return out


def _owner(monkeypatch, *, hold):
    cls = next(v for v in vars(EO).values() if isinstance(v, type) and hasattr(v, "_submit_fragment"))
    o = object.__new__(cls)
    o.owner_index = 0
    o.layouts = {3: SimpleNamespace(is_router_fragment=False)}
    o._frag_version = {3: 0}
    o._frag_digest = {3: "d0"}
    o._frag_term = {3: 1}
    o.seed, o.participant_id, o.node_id, o.incarnation, o.run_epoch = b"s" * 32, "p", 7, 1, 0
    o.step_time_s, o.tokens_per_step = 10.0, 4096
    o._lock = threading.Lock()
    o.trunk_offers_sent = o.trunk_offers_accepted = o.trunk_installs = 0
    o.refusals, o.submissions, o.errors = Counter(), [], []
    o.install_journal, o.signed_receipts = [], []
    o._run_object = {"legacy_trunk_home": ({"quorum_hold_s": "120.0"} if hold else {})}
    o._objective_kwargs = lambda: {}
    built = []

    def fake_build(**kw):
        b = SimpleNamespace(envelope=("env", kw["version"], kw["step"]), packets={("c", "k"): b"x"}, metadata={})
        built.append(b)
        return b

    monkeypatch.setattr(EO, "build_trunk_offer", fake_build)
    return o, built


def test_with_the_hold_sealed_an_unacknowledged_owner_offer_is_sent_again_until_acknowledged(monkeypatch):
    o, built = _owner(monkeypatch, hold=True)
    tr = _Transport(["unreachable", "unreachable", "ok"])
    o._submit_fragment(tr, 3, step=21, H=24, density=0.125, debt_ratio=0.25)
    assert o.trunk_offers_accepted == 0 and len(tr.sent) == 1
    assert hasattr(o, "_resend_unacknowledged"), "the owner has no way to send an unacknowledged offer again"
    o._resend_unacknowledged(tr)                       # next step: the relay is still down
    assert o.trunk_offers_accepted == 0 and len(tr.sent) == 2
    o._resend_unacknowledged(tr)                       # the step after: acknowledged
    assert o.trunk_offers_accepted == 1 and len(tr.sent) == 3
    assert tr.sent[0] == tr.sent[1] == tr.sent[2], "the SAME envelope is sent again, never a new one"
    assert len(built) == 1
    o._resend_unacknowledged(tr)                       # nothing is left to send
    assert len(tr.sent) == 3
    o._submit_fragment(tr, 3, step=22, H=24, density=0.125, debt_ratio=0.25)
    assert len(tr.sent) == 3, "an acknowledged version is not offered twice"


def test_the_offer_is_dropped_once_the_fragment_moved_on_or_the_relay_refused_it(monkeypatch):
    o, _ = _owner(monkeypatch, hold=True)
    tr = _Transport(["unreachable"])
    o._submit_fragment(tr, 3, step=21, H=24, density=0.125, debt_ratio=0.25)
    o._frag_version[3] = 1                             # the round closed without it
    o._resend_unacknowledged(tr)
    assert len(tr.sent) == 1 and not o._unacked
    o, _ = _owner(monkeypatch, hold=True)
    tr = _Transport(["unreachable", "stale"])
    o._submit_fragment(tr, 3, step=21, H=24, density=0.125, debt_ratio=0.25)
    o._resend_unacknowledged(tr)
    assert len(tr.sent) == 2 and not o._unacked and o.refusals["owner_trunk:stale_version"] == 1
    o._resend_unacknowledged(tr)
    assert len(tr.sent) == 2


def test_without_the_sealed_hold_nothing_is_kept(monkeypatch):
    o, _ = _owner(monkeypatch, hold=False)
    tr = _Transport(["unreachable"])
    o._submit_fragment(tr, 3, step=21, H=24, density=0.125, debt_ratio=0.25)
    assert not getattr(o, "_unacked", None)
    assert o.refusals["owner_trunk_rpc:TrunkTransportError"] == 1 and len(tr.sent) == 1
