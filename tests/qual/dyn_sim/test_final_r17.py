"""AT-31 evidence must preserve holes and independently replay the budget rates."""
import json

from ops.qual.dyn_sim import real_sim
from ops.qual.dyn_sim.metrics import control_measurements
from tests.qual.dyn_sim.test_round7 import _DelayFleet


def test_at31_retained_samples_replay_rates_without_erasing_a_hole(tmp_path):
    samples = [
        (100.0 + i * 10, [None], None if i == 3 else 100 + i * 10,
         {"revision_unix": 101.0 + i * 10, "worker_progress": [None]})
        for i in range(7)
    ]
    for sample in samples:
        real_sim.retain_sample(tmp_path, sample)
    replay = [json.loads(line) for line in (tmp_path / "samples.jsonl").read_text().splitlines()]
    assert control_measurements(replay) == control_measurements(samples)
    measured = control_measurements(replay)
    assert measured["control_write_txn_per_s"] == 1.0
    assert measured["control_write_txn_per_s_burst_60s"] is None
    assert replay[3][2] is None
    assert replay[3][3]["worker_progress"] == [None]


def test_at31_evidence_retains_validated_worker_counters_and_host_load(monkeypatch):
    fleet = _DelayFleet(lambda seconds: None, 0, 0)
    fleet.arm(scrape=0, revision=0, lsof=0)
    progress = {"heartbeats_ok": 40, "heartbeats_fail": 2, "progress_unix": 100.0}
    monkeypatch.setattr(real_sim, "read_worker_progress", lambda *args, **kwargs: progress)
    monkeypatch.setattr(real_sim, "_foreign_fds", lambda pid: 4)
    monkeypatch.setattr(real_sim, "rss_bytes", lambda pid: 4096)
    monkeypatch.setattr(real_sim.os, "getloadavg", lambda: (2.0, 3.0, 4.0))
    sample = real_sim.collect_sample(fleet, [{"path": "unused", "proc": None}], run_nonce="run")
    assert sample[3]["worker_progress"] == [progress]
    assert sample[3]["loadavg"] == [2.0, 3.0, 4.0]
