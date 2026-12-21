"""Audit 3.2 place 3, the part the tier lane left: a row an owner slot drops at its expert's
window (the sender's waiting row for that expert is newer) was returned as DROPPED with no count
and no line.  Now it is counted (``rows_dropped_by_reason``, the name the tier lane's status line
exports) and said in the slot's log with the expert and the sender.  The real ``SlotWorker._offer``
and the real window queue; the worker around them is the stand-in the tier lane's test uses."""
from __future__ import annotations

from types import SimpleNamespace

from mesh.model.federated_relora_controller import EvidenceDisposition
from mesh.runtime import expert_owner_host as EOH
from mesh.runtime import expert_owner_host_queue as Q
from mesh.runtime.async_expert_state import ExpertStateKey
from mesh.runtime.legacy_expert_profile import extract_expert_lane_policy, scale_1k_expert_lane_config
from mesh.runtime.said import parse_line


def _worker():
    policy = extract_expert_lane_policy(scale_1k_expert_lane_config(owner_host_slots=4, poll_auth=True))
    window = Q.ExpertWindowQueue(Q.WindowPolicy(window_s=60.0, rows=8, min_interval_s=0.0, max_rows=32))
    w = SimpleNamespace(slot=2, slots=4, non_cohort_refused=0, _replaying=False, window=window, _recent_folded={},
                        _window_in_flight={}, duplicates_of_folded_rows=0, policy=policy)
    w._local_key = lambda key: key
    return w


def _row(composer_id: int, sequence: int, ident: str):
    return SimpleNamespace(manifest=SimpleNamespace(
        key=ExpertStateKey(0, 3), composer_id=composer_id, base_version=5, idempotency_key=ident,
        snapshot_sequence=sequence))


def test_a_row_dropped_at_the_window_is_counted_and_said(capsys):
    w = _worker()
    offer = lambda row: EOH.SlotWorker._offer(w, 0, row, check_cohort=False)  # noqa: E731
    assert offer(_row(16390, 7, "new")) is EvidenceDisposition.ADMITTED
    for i in range(5):       # older rows of the same sender for the same expert: dropped
        assert offer(_row(16390, 1 + i, f"old-{i}")) is EvidenceDisposition.DROPPED
    assert w.rows_dropped_by_reason == {"window_stale": 5}
    lines = [parse_line(ln) for ln in capsys.readouterr().out.splitlines() if "OPS_SAID" in ln]
    assert len(lines) == 1, lines                       # five drops, one line
    row = lines[0]
    assert row["role"] == "owner_slot" and row["kind"] == "dropped" and row["reason"] == "window_stale"
    assert row["who"] == "composer16390" and "slot=2" in row["detail"] and "expert=moe0.expert3" in row["detail"], row
    assert "base_version=5" in row["detail"]
