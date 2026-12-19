"""The owner host's fold journal: crash in the middle of a record, and a holder that lost the slot."""
from __future__ import annotations

from pathlib import Path

from mesh.runtime.expert_owner_host import FoldJournal


def _entry(n: int, term: int = 1) -> dict:
    return {"v": 1, "slot": 0, "term": term, "wire_key": "moe0.expert0", "layer": 0, "expert": 0,
            "new_version": n, "new_checksum": f"{n:064x}", "rows": [bytes([n]) * 100], "ts_ms": 1000 + n}


def _versions(entries) -> list[int]:
    return [int(e["new_version"]) for e in entries]


def test_torn_last_record_is_dropped_and_appending_continues(tmp_path: Path):
    slot = tmp_path / "slot_0000"
    j = FoldJournal(slot, 1)
    assert j.read_all() == []
    j.open_for_append()
    for n in (1, 2, 3):
        j.append(_entry(n))
    j.close()
    whole = j.path.read_bytes()
    assert _versions(FoldJournal(slot, 1).read_all()) == [1, 2, 3]

    # The host died while writing the third record.
    j.path.write_bytes(whole[:-37])
    j2 = FoldJournal(slot, 1)
    assert _versions(j2.read_all()) == [1, 2]
    j2.open_for_append()
    j2.append(_entry(3))
    j2.close()
    assert _versions(FoldJournal(slot, 1).read_all()) == [1, 2, 3]

    # A flipped byte inside a record ends the readable journal at that record.
    raw = bytearray(j.path.read_bytes())
    raw[len(raw) // 2] ^= 0xFF
    j.path.write_bytes(bytes(raw))
    got = _versions(FoldJournal(slot, 1).read_all())
    assert got in ([], [1], [1, 2]) and got != [1, 2, 3]


def test_an_entry_a_deposed_holder_appends_after_it_was_replaced_counts_for_nobody(tmp_path: Path):
    slot = tmp_path / "slot_0001"
    old = FoldJournal(slot, 1)
    old.read_all()
    old.open_for_append()
    old.append(_entry(1, 1))
    old.append(_entry(2, 1))

    # The slot moves.  The new holder replays what is there (two entries) and seals that count.
    new = FoldJournal(slot, 2)
    assert _versions(new.read_all()) == [1, 2]
    new.open_for_append()

    # The old holder has not noticed yet and journals one more fold (it can no longer publish it).
    old.append(_entry(3, 1))
    old.close()

    new.append(_entry(3, 2))
    new.append(_entry(4, 2))
    new.close()

    # A third holder, and anyone reading the slot, sees the new holder's version 3, not the deposed one's.
    third = FoldJournal(slot, 3)
    got = third.read_all()
    assert _versions(got) == [1, 2, 3, 4]
    assert [int(e["term"]) for e in got] == [1, 1, 2, 2]
    assert _versions(FoldJournal.read_slot(slot)) == [1, 2, 3, 4]

    # The same holder restarting at its own term replays everything of its term.
    again = FoldJournal(slot, 2)
    assert _versions(again.read_all()) == [1, 2, 3, 4]
    again.open_for_append()
    again.append(_entry(5, 2))
    again.close()
    assert _versions(FoldJournal.read_slot(slot)) == [1, 2, 3, 4, 5]
