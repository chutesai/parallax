"""Unit tests for simulator client+server grant wall-time profiler aggregation."""
from __future__ import annotations

import json

from mesh.sim.report import sample_grant_profile_logs, summarize_grant_traces


def test_summarize_grant_traces():
    traces = [
        {
            "e2e_ms": 10000.0,
            "issue_wall_ms": 200.0,
            "issue_rpc_ok_ms": 150.0,
            "issue_rpc_fail_ms": 50.0,
            "issue_attempts": 2,
            "corpus_fetch_verify_ms": 100.0,
            "complete_wall_ms": 9700.0,
            "complete_rpc_ok_ms": 400.0,
            "complete_rpc_fail_ms": 5000.0,
            "complete_rpc_unknown_commit_ms": 5000.0,
            "complete_backoff_ms": 1500.0,
            "complete_hb_ms": 20.0,
            "complete_inter_step_wait_ms": 2780.0,
            "complete_attempts": 5,
            "complete_unknown_commits": 1,
            "complete_other_refusals": 0,
        },
        {
            "e2e_ms": 2000.0,
            "issue_wall_ms": 100.0,
            "issue_rpc_ok_ms": 100.0,
            "issue_rpc_fail_ms": 0.0,
            "issue_attempts": 1,
            "corpus_fetch_verify_ms": 100.0,
            "complete_wall_ms": 1800.0,
            "complete_rpc_ok_ms": 1800.0,
            "complete_rpc_fail_ms": 0.0,
            "complete_rpc_unknown_commit_ms": 0.0,
            "complete_backoff_ms": 0.0,
            "complete_hb_ms": 10.0,
            "complete_inter_step_wait_ms": 0.0,
            "complete_attempts": 4,
            "complete_unknown_commits": 0,
            "complete_other_refusals": 0,
        },
    ]
    s = summarize_grant_traces(traces)
    assert s["count"] == 2
    assert s["means_ms"]["e2e_ms"] == 6000.0
    assert s["means_ms"]["complete_rpc_unknown_commit_ms"] == 2500.0
    assert s["shares_of_e2e_pct"]["complete_wall_ms"] == round(100.0 * 5750.0 / 6000.0, 2)
    assert s["avg_complete_unknown_commits"] == 0.5


def test_sample_grant_profile_logs(tmp_path):
    log_file = tmp_path / "relay-0.log"
    snap = {"pid": 1234, "elapsed_s": 10.0, "metrics": {"complete.queue_wait_ms": {"p50_ms": 412.5}}, "counters": {"cas_retry": 9}}
    log_file.write_text(
        "\n".join([
            "2026-12-15 WARNING g.complete returned UNKNOWN_COMMIT stage=batch elapsed_s=4.991",
            "2026-12-15 WARNING g.issue local returned REFUSED_AUTH elapsed_s=0.012",
            "2026-12-15 WARNING GRANT_PROFILE_JSON " + json.dumps(snap),
        ]) + "\n",
        encoding="utf-8",
    )
    out = sample_grant_profile_logs(tmp_path)
    assert "relay-0" in out["server_snapshots"]
    assert out["server_snapshots"]["relay-0"]["counters"]["cas_retry"] == 9
    assert out["relay_warnings_ms"]["g.complete:batch:UNKNOWN_COMMIT"]["p50"] == 4991.0
    assert out["relay_warnings_ms"]["g.issue:local:REFUSED_AUTH"]["count"] == 1
