"""Audit 3.2 place 4: an offer the trunk home refuses for a reason that is no guard's is counted
by reason AND said in the home's log with the learner and the fragment (one line a reason a
minute).  The home is the real syncer pulling from the real relay home object."""
from __future__ import annotations

import logging
from pathlib import Path

from mesh.runtime.said import parse_line
from mesh.runtime.said_hooks import said_snapshot
from tests.runtime.test_m4_no_decode_before_auth_and_bounded_rejections import _fleet, _send


def _lines(caplog):
    out = []
    for rec in caplog.records:
        got = parse_line(rec.getMessage())
        if got is not None:
            out.append(got)
    return out


def test_refused_offers_are_said_by_reason_with_the_learner_and_the_fragment(tmp_path: Path, monkeypatch, caplog):
    home, syncer, now, fid, views = _fleet(tmp_path, monkeypatch, decode_workers=1)
    with caplog.at_level(logging.WARNING, logger="mesh.runtime.trunk_syncer.syncer"):
        _send(home, syncer, fid, views, 1, seed=1)
        for i in range(40):
            _send(home, syncer, fid, views, 500 + i, seed=10 + i)                      # not members
        _send(home, syncer, fid, views, 2, seed=30, run_epoch=9, fragment_generation=1, offer_id="other-epoch")
        syncer.tick(now=now[0])
    assert syncer.metrics["trunk_refused:not_member"] == 40
    lines = _lines(caplog)
    by_reason = {}
    for row in lines:
        by_reason.setdefault(row["reason"], []).append(row)
    # forty refusals of one reason: ONE line, the counter holds the forty
    assert len(by_reason["not_member"]) == 1, lines
    first = by_reason["not_member"][0]
    assert first["role"] == "home" and first["kind"] == "refused" and first["place"] == "trunk_offer"
    assert first["who"].endswith("node500.inc1") and f"fragment={fid}" in first["detail"]
    snap = said_snapshot(syncer)["trunk_offer"]
    assert snap["not_member"] == 40
    # the member's offer for another run epoch: its own reason, its own line, the member named
    other = [r for reason, rows in by_reason.items() if reason != "not_member" for r in rows]
    assert len(other) == 1 and "node2.inc1" in other[0]["who"], lines
    assert syncer.metrics[f"trunk_refused:{other[0]['reason']}"] == 1
    assert sum(snap.values()) == syncer.metrics["trunk_refused"]
