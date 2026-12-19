"""A version the relay collected between its plan and the learner's fetch costs one expert one round.

Seen at 256 learners at launch shape (an unpublished measurement):
101 of 183 reporting learners had their last round end in ``blob_not_found``.  A version larger than
the relay's inline limit is named by content id and fetched with a second call; the relay keeps two
snapshots of an expert, so a version superseded twice while a slow pull is under way is gone.  The
pull raised, the round ended without evidence, and the next round started the same way.
"""
from __future__ import annotations

from types import SimpleNamespace

import grpc
import pytest

from mesh.sim.kit_expert_learner import KitExpertLearner


class _Gone(grpc.RpcError):
    def __str__(self):
        return 'status = StatusCode.NOT_FOUND details = "blob_not_found:b2:970e"'


class _Stub:
    def __init__(self, gone, broken=()):
        self.gone, self.broken, self.calls = set(gone), set(broken), 0

    def SyncExperts(self, req, timeout=None, metadata=None):
        self.calls += 1
        have = {h.wire_key: h.version for h in req.have}
        items = [SimpleNamespace(wire_key=wk, payload=b"", cid=f"b2:{wk}", new_version=1, new_checksum=f"c-{wk}")
                 for wk, v in sorted(have.items()) if v < 1]
        yield SimpleNamespace(done=False, truncated=False, items=items)
        yield SimpleNamespace(done=True, truncated=False, items=[])

    def FetchBlob(self, req, timeout=None):
        wk = req.cid[3:]
        if wk in self.broken:
            raise RuntimeError("connection reset")
        if wk in self.gone:
            self.gone.discard(wk)          # the next plan names a version the relay still holds
            raise _Gone()
        yield SimpleNamespace(payload=b"x" * 1000)


def _learner(stub):
    pol = SimpleNamespace(sample_k=0, sample_fleet_size=0, evidence_codec="x", evidence_semantics="y")
    return KitExpertLearner(stub=stub, run_id="r", composer_id=7, seed=b"\x01" * 32, participant_id="p", incarnation=1,
                            proof_fn=lambda: b"", policy=pol, layers=1, experts=4, d_in=8, inter=8, rank=2, slots=2,
                            decode=False)


KEYS = [f"moe0.expert{e}" for e in range(4)]


def test_a_collected_version_does_not_end_the_pull_and_is_taken_in_the_same_call_series():
    stub = _Stub(gone={"moe0.expert1", "moe0.expert2"})
    kel = _learner(stub)
    got = kel.sync(keys=KEYS)
    assert sorted(kel.versions) == KEYS and got == 4       # the two that were gone came with the next plan
    assert kel.stats["versions_gone_before_fetch"] == 2 and stub.calls == 2


def test_any_other_fetch_error_still_ends_the_pull():
    kel = _learner(_Stub(gone=(), broken={"moe0.expert2"}))
    with pytest.raises(RuntimeError):
        kel.sync(keys=KEYS)
    assert sorted(kel.versions) == KEYS[:2]


class _SlowStub:
    """A relay under load: every page is short, marked incomplete, and carries a newer version."""

    def __init__(self):
        self.calls = 0

    def SyncExperts(self, req, timeout=None, metadata=None):
        import time as _t

        self.calls += 1
        _t.sleep(0.05)
        have = {h.wire_key: h.version for h in req.have}
        held = sorted(k for k, v in have.items() if v >= 0)      # never the expert the learner lacks
        wk = held[self.calls % len(held)]
        item = SimpleNamespace(wire_key=wk, payload=b"y" * 100, cid="", new_version=have[wk] + 1, new_checksum=f"c{self.calls}")
        yield SimpleNamespace(done=False, truncated=False, items=[item])
        yield SimpleNamespace(done=True, truncated=True, items=[])


def test_a_learner_that_holds_everything_stops_pulling_after_its_budget_and_goes_on_to_contribute():
    stub = _SlowStub()
    kel = _learner(stub)
    kel.versions = {wk: (0, "c") for wk in KEYS}
    kel.sync(keys=KEYS, budget_s=0.2)
    assert 4 <= stub.calls <= 8 and kel.stats["pulls_cut_at_budget"] == 1
    # a learner that still lacks an expert keeps pulling
    stub2 = _SlowStub()
    kel2 = _learner(stub2)
    kel2.versions = {wk: (0, "c") for wk in KEYS[:3]}
    kel2.sync(keys=KEYS, budget_s=0.2, rounds=12)
    assert stub2.calls >= 5
