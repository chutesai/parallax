"""A delivery whose call failed without an answer may have been stored by the relay all the same.

Seen at 256 learners (an unpublished measurement): the independent check reported one
folded row that no learner had a signed record of (``FOLDED_EVIDENCE_NO_LEARNER_SIGNED``; the earlier
session's ``launch_takeover_leavers_84bb75a`` shows the same).  The simulated learner wrote its signed
record of a row only after it had seen the relay's acceptance.
"""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

from mesh.sim.kit_expert_learner import KitExpertLearner


class _Stub:
    """A relay whose answer to a delivery never arrives (it did read the delivery)."""

    def __init__(self, fail: bool):
        self.fail, self.received = fail, []

    def Deliver(self, frames, timeout=None):
        self.received.append(b"".join(bytes(f.payload) for f in frames))
        if self.fail:
            raise TimeoutError("deadline exceeded")
        return SimpleNamespace(accepted=False, duplicate=False, error="learner_evidence_refused:missing_signed_rpc_auth")


def _learner(tmp_path: Path, stub) -> KitExpertLearner:
    pol = SimpleNamespace(sample_k=0, sample_fleet_size=0, evidence_codec="bf16", evidence_semantics="absolute")
    kel = KitExpertLearner(stub=stub, run_id="ab" * 16, composer_id=20_007, seed=b"\x01" * 32, participant_id="cd" * 32,
                           incarnation=1, proof_fn=lambda: b"", policy=pol, layers=1, experts=4, d_in=8, inter=8, rank=2,
                           slots=2, decode=False, record_path=tmp_path / "l.evidence.jsonl")
    kel.versions["moe0.expert1"] = (0, "c" * 64)
    return kel


def _signed(tmp_path: Path) -> list[dict]:
    return [json.loads(line) for line in (tmp_path / "l.signed.jsonl").read_text().splitlines() if line.strip()]


def test_a_row_whose_delivery_got_no_answer_has_its_learners_signed_record(tmp_path: Path):
    stub = _Stub(fail=True)
    kel = _learner(tmp_path, stub)
    assert kel.contribute([(0, 1)]) == 0
    kel.close()
    assert len(stub.received) == 1 and kel.stats["deliver_errors"] == 1
    recs = _signed(tmp_path)
    assert len(recs) == 1 and recs[0]["participant_id"] == "cd" * 32
    # the evidence record still says the learner saw no acceptance
    ev = [json.loads(line) for line in (tmp_path / "l.evidence.jsonl").read_text().splitlines()]
    assert [e["accepted"] for e in ev] == [False]


def test_a_row_the_relay_refused_has_none(tmp_path: Path):
    kel = _learner(tmp_path, _Stub(fail=False))
    assert kel.contribute([(0, 1)]) == 0
    kel.close()
    assert _signed(tmp_path) == []


class _EndsOnTheSecondDelivery:
    """A relay that accepts the first delivery; the learner's process ends during the second."""

    def __init__(self):
        self.received = []

    def Deliver(self, frames, timeout=None):
        self.received.append(b"".join(bytes(f.payload) for f in frames))
        if len(self.received) >= 2:
            raise KeyboardInterrupt("the learner is being stopped")
        return SimpleNamespace(accepted=True, duplicate=False, error="")


def test_a_row_accepted_for_one_slot_is_recorded_before_the_next_slots_delivery(tmp_path: Path):
    """Seen at 256 learners (an unpublished measurement): one folded row
    without its learner's record.  The records of a round were written after the deliveries to ALL
    its slots; a learner that ended between two deliveries had its first slot's rows stored."""
    stub = _EndsOnTheSecondDelivery()
    kel = _learner(tmp_path, stub)
    kel.versions["moe0.expert0"] = (0, "d" * 64)            # expert 0 is slot 0's, expert 1 slot 1's
    try:
        kel.contribute([(0, 0), (0, 1)])
    except KeyboardInterrupt:
        pass
    kel.close()
    assert len(stub.received) == 2
    assert len(_signed(tmp_path)) == 1
