"""Audit 3.2 place 5: the relay's trunk intake caps.  An offer turned away because the home's
backlog is full (``home_busy``) or because its learner has used its allowance for the round
(``learner_limit_exceeded``) moved a counter in memory and wrote no line.  Now each is said in the
relay's log by reason with the learner and the fragment.  The home object is the relay's real one
over a real store; the offers are submitted the way the relay's RPC handler submits them."""
from __future__ import annotations

import logging
from pathlib import Path

from mesh.runtime.said import parse_line
from tests.runtime.test_m4_no_decode_before_auth_and_bounded_rejections import _fleet
from tests.runtime.test_trunk_durable_takeover import _make_offer


def _offer(syncer, fid, views, node, seed):
    return _make_offer(fragment_id=fid, version=syncer.state(fid).version, node_id=node, incarnation=1,
                       base_digest=syncer.state(fid).digest, views=views, term=syncer.term, seed=seed)


def _rows(caplog):
    return [r for r in (parse_line(rec.getMessage()) for rec in caplog.records) if r is not None]


def test_intake_cap_refusals_are_said_with_the_learner_and_the_fragment(tmp_path: Path, monkeypatch, caplog):
    home, syncer, _now, fid, views = _fleet(tmp_path, monkeypatch, decode_workers=1)
    run_id = syncer.transport.run_id
    with caplog.at_level(logging.WARNING, logger="mesh.runtime.backbone.trunk_home"):
        # the per-learner allowance of a round: one offer a learner, a second one is over it
        home.max_inc_per_learner_round = 1
        env, pkts = _offer(syncer, fid, views, 1, seed=1)
        assert home.submit_envelope(run_id, env, pkts)["accepted"] is True
        for i in range(6):
            from dataclasses import replace
            env2, pkts2 = _offer(syncer, fid, views, 1, seed=20 + i)
            env2 = replace(env2, incarnation=2 + i, offer_id=f"again-{i}")
            ack = home.submit_envelope(run_id, env2, pkts2)
            if ack["accepted"] is False and ack["reason"] == "learner_limit_exceeded":
                break
        assert ack["accepted"] is False and ack["reason"] == "learner_limit_exceeded", ack
        # the home's backlog cap: a cap of one byte of waiting offers is reached by any offer
        home.max_inc_per_learner_round = 0
        home.max_pending_bytes = 1
        for n in (2, 3, 2, 3):
            env3, pkts3 = _offer(syncer, fid, views, n, seed=40 + n)
            busy = home.submit_envelope(run_id, env3, pkts3)
            assert busy == {**busy, "accepted": False, "reason": "home_busy"}, busy
    assert home.metrics["env_refused_home_busy"] == 4
    rows = {r["reason"]: r for r in _rows(caplog)}
    lines = [r for r in _rows(caplog) if r["reason"] == "env_refused_home_busy"]
    assert len(lines) == 1, lines                         # four refusals, one line
    assert lines[0]["role"] == "relay" and lines[0]["place"] == "trunk_intake"
    assert lines[0]["who"] == "node2.inc1" and f"fragment={fid}" in lines[0]["detail"], lines
    limit = rows["env_refused_learner_limit"]
    assert limit["who"].startswith("node1.inc") and f"fragment={fid}" in limit["detail"], limit
