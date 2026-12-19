"""An evidence row that is refused or dropped is counted by reason and said in a log, at the relay and at
the owner slot.

While the production-shape document folded nothing with the learner tier sealed, every role reported healthy:
a relay counts its refusals but wrote neither a line nor a file, and an owner slot dropped a row that is
outside its cohort (or for an expert it does not hold) with a counter in memory that reached no file and no
line.  (In that run the rows were never made: the learner's own two gates are in
tests/runtime/test_evidence_cohort_fleet_size.py.)
"""
from __future__ import annotations

import logging
import threading
from types import SimpleNamespace

from mesh.model.federated_relora_controller import EvidenceDisposition
from mesh.runtime import expert_owner_host as EOH
from mesh.runtime.async_expert_state import ExpertStateKey
from mesh.runtime.backbone import backbone_pb2 as pb
from mesh.runtime.backbone.server import BackboneServicer
from mesh.runtime.legacy_expert_profile import extract_expert_lane_policy, scale_1k_expert_lane_config


def _relay():
    return SimpleNamespace(_metrics_lock=threading.Lock(), _metrics={},
                           _REFUSAL_REASON_TOKEN=BackboneServicer._REFUSAL_REASON_TOKEN,
                           _REFUSAL_REASONS_KEPT=BackboneServicer._REFUSAL_REASONS_KEPT)


def test_a_relay_counts_a_refused_item_by_reason_and_says_the_first(caplog):
    relay = _relay()
    say = BackboneServicer._say_mailbox_refusal
    with caplog.at_level(logging.WARNING, logger="mesh.runtime.backbone.server"):
        for _ in range(3):
            ack = pb.DeliverAck(accepted=False, error="learner_evidence_refused:signer_composer_mismatch:header=16384")
            assert say(relay, ack, leg="deliver") is ack          # the answer to the sender is not changed
        say(relay, pb.DeliverAck(accepted=False, error="retryable:block_unowned:owner_slot_unassigned"), leg="deliver")
        say(relay, pb.DeliverAck(accepted=True), leg="deliver")
    assert relay._metrics == {
        "mailbox_refused.learner_evidence_refused.signer_composer_mismatch": 3.0,
        "mailbox_refused.retryable.block_unowned": 1.0,
    }
    lines = [r.getMessage() for r in caplog.records if "MAILBOX_ITEM_REFUSED" in r.getMessage()]
    assert lines == [
        "MAILBOX_ITEM_REFUSED reason=learner_evidence_refused.signer_composer_mismatch count=1 leg=deliver",
        "MAILBOX_ITEM_REFUSED reason=retryable.block_unowned count=1 leg=deliver",
    ]


def test_what_a_caller_wrote_is_neither_a_counter_name_nor_a_line(caplog):
    relay = _relay()
    say = BackboneServicer._say_mailbox_refusal
    with caplog.at_level(logging.WARNING, logger="mesh.runtime.backbone.server"):
        say(relay, pb.DeliverAck(accepted=False, error="kind_not_accepted:'EVIL\\nLINE 1234'"), leg="deliver")
        say(relay, pb.DeliverAck(accepted=False, error="Truncated item: 3 != 4"), leg="relay")
        for i in range(200):   # many different reasons: the table is bounded
            word = "".join(chr(97 + (i // 26 ** k) % 26) for k in range(3))
            say(relay, pb.DeliverAck(accepted=False, error=f"x{word}:y"), leg="deliver")
    assert "mailbox_refused.kind_not_accepted" in relay._metrics and "mailbox_refused.other" in relay._metrics
    assert len([k for k in relay._metrics if k.startswith("mailbox_refused.")]) <= BackboneServicer._REFUSAL_REASONS_KEPT + 1
    assert not any("EVIL" in r.getMessage() or "1234" in r.getMessage() for r in caplog.records)


def _slot_worker(**policy_kw):
    w = SimpleNamespace(slot=0, slots=4, non_cohort_refused=0, _replaying=False, window=None, _recent_folded={},
                        policy=extract_expert_lane_policy(scale_1k_expert_lane_config(owner_host_slots=4, poll_auth=True, **policy_kw)))
    w._count_dropped_row = lambda *a, **k: EOH.SlotWorker._count_dropped_row(w, *a, **k)
    return w


def _row(layer: int, expert: int, composer_id: int, base_version: int = 0):
    return SimpleNamespace(manifest=SimpleNamespace(key=ExpertStateKey(layer, expert), composer_id=composer_id,
                                                    base_version=base_version, idempotency_key="k", snapshot_sequence=0))


def test_an_owner_slot_counts_and_says_a_row_for_an_expert_it_does_not_hold(capsys):
    w = _slot_worker()

    def not_mine(_key):
        raise KeyError("not this slot's expert")

    w._local_key = not_mine
    assert EOH.SlotWorker._offer(w, 0, _row(0, 1, 16384)) is EvidenceDisposition.DROPPED
    assert w.rows_dropped_by_reason == {"not_this_slots_expert": 1}
    out = capsys.readouterr().out
    assert "OWNER_EVIDENCE_ROW_DROPPED reason=not_this_slots_expert count=1 expert=moe0.expert1 composer_id=16384" in out


def test_an_owner_slot_counts_and_says_a_row_outside_its_cohort(capsys):
    # a sealed fleet size far above the sample: nearly every composer is outside a version's cohort
    w = _slot_worker(sample_fleet_size=1_000_000)
    w._local_key = lambda key: key
    dropped = 0
    for composer_id in range(16384, 16384 + 300):
        if EOH.SlotWorker._offer(w, 0, _row(0, 0, composer_id), check_cohort=True) is EvidenceDisposition.DROPPED:
            dropped += 1
        else:
            break   # a composer inside the cohort would go on into the kit, which this stand-in does not have
    assert dropped >= 256 and w.rows_dropped_by_reason == {"outside_the_cohort": dropped} and w.non_cohort_refused == dropped
    lines = [ln for ln in capsys.readouterr().out.splitlines() if "OWNER_EVIDENCE_ROW_DROPPED" in ln]
    assert len(lines) == 2 and "count=1 " in lines[0] and "count=256 " in lines[1]      # the first and every 256th
    assert "reason=outside_the_cohort" in lines[0] and "sample_k=16 fleet_size=1000000" in lines[0]
