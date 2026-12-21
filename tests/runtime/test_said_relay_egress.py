"""Audit 3.2 place 8: a read the relay refuses over the sealed egress budget.  One alarm an hour
was logged at the first crossing; every refusal after it only moved an in-memory counter, so
honest learners locked out for the rest of the hour left no line.  Now the refusals are said (at
most one line a minute) with the budget key of the caller.  Real relay server, a separate reader
process."""
from __future__ import annotations

import logging
import os

from mesh.runtime.said import parse_line
from tests.runtime.test_h5_absolute_compression_and_egress import _reader, relay  # noqa: F401 - the fixture


def test_reads_refused_over_the_egress_budget_are_said_with_the_caller(relay, caplog):  # noqa: F811
    raw = os.urandom(900_000)
    relay.attach({"relay_egress_budget": {"v": 1, "mib_per_learner_hour": 1, "mib_per_address_hour": 1, "refuse": True}})
    relay.put(raw)
    with caplog.at_level(logging.WARNING, logger="mesh.runtime.backbone.server"):
        out = _reader(relay.endpoint, streams=1, rounds=8)
    assert out["refused"] >= 5, out
    counted = relay.svc._metrics["trunk_egress_budget_refused"]
    assert counted == out["refused"]
    rows = [r for r in (parse_line(rec.getMessage()) for rec in caplog.records)
            if r is not None and r["reason"] == "trunk_egress_budget_refused"]
    assert len(rows) == 1, rows                      # many refusals, one line a minute
    assert rows[0]["role"] == "relay" and rows[0]["who"].startswith("egress_budget:") and "ipv4:127.0.0.1" in rows[0]["who"], rows
