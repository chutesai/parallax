"""Every offer whose span starts at an anchor says the expert rows held at the reset.

Run c2 (real processes, an unpublished measurement): 4 audit units were answered
`expert_versions_not_said_by_the_offer`. Only the FIRST offer after an anchor carried the rows (`v`) of the
expert versions the learner held at the reset; once one offer of the window had been accepted, a later
fragment's offer of the same window (its span still starts at the anchor: it is replayed from the reset) was
signed without them, and a validator process that had not replayed the first offer could not set its stack.

This file tests the learner's journal and the segment's rules only. The validator's side of the change is one
condition (`RunReplay._window` reads the rows when the segment's anchor is the span's first step); the
in-process fleets of this lane capture all offers of a window at one boundary and do not produce the case, so
that line is NOT covered by a test that failed first.

Before the change: an unpublished measurement.
"""
from __future__ import annotations

import pytest

ROWS = [[0, 3, 7, 7, "ab" * 8], [1, 5, 2, 2, "cd" * 8]]
MARKER = (4, 2, 0, 11, 12, 13)


def _journal():
    from mesh.guards.spot_chain import Journal

    j = Journal("run", 5, 1)
    j.start(9, MARKER, ROWS)                       # anchor: first step 9
    j.note_capture(10, 3, "a1" * 16)
    for t in (9, 10):
        j.close_step(t, "3f50624dd2f1a9fc", "00" * 16)
    j.note_accepted("a1" * 16)                     # one offer of the anchor window is accepted (boundary 10)
    j.note_capture(12, 8, "b2" * 16)
    for t in (11, 12):
        j.close_step(t, "3f50624dd2f1a9fc", "00" * 16)
    return j


def test_a_later_offer_of_the_anchor_window_says_the_rows() -> None:
    from mesh.guards.spot_chain import validate

    seg = _journal().segment(12, 9, None)          # fragment 8's offer: captured after step 12, its span starts at the anchor
    assert seg is not None and seg["a"] == 9 and seg["p"] == 10, seg
    assert seg.get("v") == ROWS, seg
    assert validate(seg)["v"] == ROWS


def test_an_offer_that_does_not_start_at_the_anchor_does_not_carry_them() -> None:
    class Log:
        def span(self, n, end_step=None):
            raise AssertionError("no batches before the span are needed here")

    j = _journal()
    j.note_accepted("b2" * 16)
    j.note_capture(14, 3, "c3" * 16)
    for t in (13, 14):
        j.close_step(t, "3f50624dd2f1a9fc", "00" * 16)
    seg = j.segment(14, 13, Log())
    assert seg is not None and seg["p"] == 12 and "v" not in seg, seg


def test_rows_that_are_not_sorted_are_refused() -> None:
    from mesh.guards.spot_chain import ChainError, validate

    seg = dict(_journal().segment(12, 9, None))
    validate(seg)
    seg["v"] = list(reversed(ROWS))
    with pytest.raises(ChainError, match="v_not_sorted"):
        validate(seg)
