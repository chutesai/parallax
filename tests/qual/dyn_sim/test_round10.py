"""C-RC2-28: reject a bad interval hidden by a good aggregate, retain tails."""
from ops.qual.dyn_sim import report


def sample(t, ok, fail, docs=True):
    progress = [{"heartbeats_ok": ok, "heartbeats_fail": fail}]
    return [t, [], 0, {"resource_unix": t, "worker_progress": progress if docs else [None]}]


def test_c_rc2_28_bad_restart_window_is_not_hidden_by_aggregate():
    windows = report.heartbeat_windows(
        [sample(0, 0, 0), sample(10, 999, 1), sample(20, 1098, 2)],
        workers=1, final_ok=1098, final_fail=2,
    )
    assert 1098 / 1100 > .995
    assert [w["pass"] for w in windows] == [None, True, False, None]


def test_c_rc2_28_missing_snapshot_and_shutdown_keep_every_attempt():
    windows = report.heartbeat_windows(
        [sample(0, 0, 0), sample(10, 100, 0), sample(20, 0, 0, False)],
        workers=1, final_ok=100, final_fail=1,
    )
    assert sum(w["ok"] for w in windows) == 100
    assert sum(w["fail"] for w in windows) == 1
    assert windows[-1]["pass"] is False


def test_c_rc2_28_counter_rewind_cannot_qualify():
    windows = report.heartbeat_windows(
        [sample(0, 10, 0), sample(10, 9, 0)], workers=1, final_ok=10, final_fail=0,
    )
    assert windows[1]["pass"] is False


def test_c_rc2_28_join_floor_offered_rate_and_observed_admission():
    samples = [sample(0, 0, 0), sample(100, 1000, 0), sample(180, 2000, 0)]
    for s in samples:
        s[3]["relay_counters"] = {"r0": {"admission_slots": 16}}
    base = dict(trainers=500, workers=1, duration_s=180, join_ok=475,
                heartbeats_ok=2000, heartbeats_fail=0, relay_restart={"old_pid": 1, "new_pid": 2,
                    "down_started_unix": 90, "back_unix": 98},
                relays=["r0"], interrupted_by=None, startup_error=None,
                worker_pids_alive=[], fleet_pids_alive=[], budget_failures=[])
    items = [{"index": i, "start_delay": i / 20} for i in range(500)]
    # Only the first outcome is an initial Join; churn cannot rescue a shortfall.
    base["join_outcomes"] = {str(i): [dict(result=0 if i < 475 else "deadline",
        started_unix=1, finished_unix=2), dict(result=0)] for i in range(500)}
    assert report.qualification(base, samples, items)["status"] == "PASS"
    assert report.qualification({**base, "join_ok": 474}, samples, items)["status"] == "FAIL"
    slow = [{**item, "start_delay": item["index"] / 19} for item in items]
    assert report.qualification(base, samples, slow)["status"] == "FAIL"
    samples[1][3]["relay_counters"]["r0"]["admission_slots"] = 500
    assert report.qualification(base, samples, items)["status"] == "FAIL"


def test_c_rc2_28_join_after_unchanged_deadline_is_not_counted():
    base = dict(trainers=500, workers=1, duration_s=180, join_ok=500,
                heartbeats_ok=1, heartbeats_fail=0, relays=[])
    base["join_outcomes"] = {str(i): [dict(result=0, started_unix=1, finished_unix=182)]
                             for i in range(500)}
    result = report.qualification(base, [sample(0, 1, 0)],
                                  [{"index": i, "start_delay": i / 20} for i in range(500)])
    assert result["joined_within_deadline"] == 0
    assert result["status"] == "FAIL"
