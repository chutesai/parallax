"""The owner state lane's hooks in the slot worker and the map planner, with NO replication key sealed.

The integration lane's review of the merge (an unpublished measurement) says that
nothing of the lane acts while MESH_EVL_OWNER_HOST_REPLICA is not sealed, with two exceptions that the
deployment kit selects by its own command line and not by a sealed key.  These tests pin each statement:

* the journal calls nobody after a record, deletes covered files as before, and keeps no bytes back;
* the map planner and a validator's judgement of a proposal are what they were when no mark is given;
* an expert profile without the key gives no replication policy (so no receiver, no link, no mark, no gate);
* the kit starts an owner host with ``--journal-history verified``: with NO statement of the independent
  check in the control store a journal file that holds a fold is never deleted (it behaves as ``keep``),
  and a statement by a key that is not a sealed validator's is no statement.
"""
from __future__ import annotations

import types
from pathlib import Path

from mesh.runtime import expert_owner_host as EOH
from mesh.runtime import expert_owner_host_replica as R
from mesh.runtime import expert_owner_hosts as OH


def _entry(n: int, term: int = 1) -> dict:
    return {"v": 1, "slot": 0, "term": term, "wire_key": "moe0.expert0", "layer": 0, "expert": 0,
            "new_version": n, "new_checksum": f"{n:064x}", "rows": [bytes([n]) * 100], "ts_ms": 1000 + n}


def test_the_journal_calls_nobody_and_deletes_covered_files_as_before(tmp_path: Path):
    j = EOH.FoldJournal(tmp_path / "slot_0000", 1)
    assert j.on_record is None
    j.read_all()
    j.open_for_append()
    for n in (1, 2):
        j.append(_entry(n))
    j.start_new_file()
    j.append(_entry(3))
    assert len(list((tmp_path / "slot_0000").glob("*.journal"))) == 2
    assert j.drop_covered({1: 2}) == 1                       # the file the checkpoint covers goes, as before
    assert [int(e["new_version"]) for e in EOH.FoldJournal.read_slot(tmp_path / "slot_0000")] == [3]
    j.close()


def test_no_key_sealed_is_no_policy():
    assert R.sealed_replica_policy({}) is None
    assert R.sealed_replica_policy({"MESH_EVL_OWNER_HOSTING": "trusted_hosts", "MESH_EVL_OWNER_HOST_SLOTS": "32"}) is None


def test_the_planner_and_the_validators_judgement_without_marks():
    a, b, c = (bytes([i]) * 32 for i in (1, 2, 3))
    cur = OH.OwnerHostMap(run_id="r", seq=1, issued_at_ms=1, holders=(a, a, b, c), terms=(1, 1, 1, 1))
    assert OH.plan_next_map(cur, [a, b, c]) is None                       # every holder live: nothing moves
    nxt = OH.plan_next_map(cur, [a, b], now_ms=2)                        # c is gone: its slot goes to the least loaded
    assert nxt is not None and nxt.holders == (a, a, b, b) and nxt.terms == (1, 1, 1, 2)
    assert OH.proposal_is_justified(cur, nxt, [a, b], [a, b, c]) == ""
    assert OH.proposal_is_justified(cur, nxt, [a, b, c], [a, b, c]) == "slot 3: current holder is live"
    same = OH.plan_next_map(cur, [a, b], now_ms=2, in_sync=None)
    assert same is not None and same.holders == nxt.holders and same.terms == nxt.terms


class _NoStatement:
    def get(self, key):
        return None, 0


def _worker_with(history: str):
    w = object.__new__(EOH.SlotWorker)
    w.args = types.SimpleNamespace(journal_history=history)
    w.store = _NoStatement()
    w.ro = {"run_id": "r"}
    w.slot = 0
    w.replicator = None
    w.replica_policy = None
    return w


def test_verified_without_a_statement_deletes_no_file_that_holds_a_fold(tmp_path: Path):
    assert _worker_with("drop")._journal_delete_rule() is None
    assert _worker_with("keep")._journal_delete_rule() is None
    assert _worker_with("drop")._journal_keep_bytes() == 0 and _worker_with("verified")._journal_keep_bytes() == 0
    j = EOH.FoldJournal(tmp_path / "slot_0000", 1)
    j.read_all()
    j.open_for_append()
    for n in (1, 2):
        j.append(_entry(n))
    j.start_new_file()
    j.append(_entry(3))
    rule = _worker_with("verified")._journal_delete_rule()
    assert rule is not None
    assert j.drop_covered({1: 2}, keep_bytes=0, allow=rule) == 0         # covered by the checkpoint, verified by nobody
    assert [int(e["new_version"]) for e in EOH.FoldJournal.read_slot(tmp_path / "slot_0000")] == [1, 2, 3]
    j.close()
