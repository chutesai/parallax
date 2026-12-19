"""B7.4 budgets at 2,000; S-7 preserves AT-31 seals unchanged.

Resource limits are inherited from S. Estimates are capacity reservations,
never measurements or proof that a host fits. [RULING-PENDING T-2] host counts;
[RULING-PENDING R-1] AT-32 control-write and delta-value seals.

relay_heartbeats_per_s in fixtures is offered load (initial accepts / T_hb),
not a relay measurement. The real gate must use the summed delta of relay-side
Heartbeat OK counters from diagnostics /v1/counters -> rpc_statuses (method
suffix /Heartbeat, status 0), divided by the interval. Deduplicate forwarding
and exclude IDEMPOTENT_REPLAY (33); split process/reset generations as S's
relay_bytes does. Never populate it from client counts. Until that reduction
is integrated, analyze_real_report leaves it absent (fails closed).
"""
from ops.qual.dyn_sim.budgets import (
    AT31_BUDGETS, FD_PER_RELAY, FD_PER_TRAINER, RSS_PER_RELAY, RSS_PER_TRAINER,
    check_budgets,
)
from ops.qual.dyn_sim.fleet import load_fixtures

TARGET_TRAINERS = 2000
LOCAL_MAX_TRAINERS = 500
HOST_SPLIT = {"GH-A": 0, "GH-B": 1000, "GH-C": 1000}
LOGICAL_FLOOR = 0.995  # STAGE23 §1.1 / C-RC2-31
HEARTBEATS_PER_S_AT_TARGET = 400  # STAGE23 §1.1, not pending R-1


def sealed_run_object():
    """Use the same sealed fixture RunObject as RealFleet; no second defaults."""
    return load_fixtures().run_object_body()


EXPIRY_MAX_S = sealed_run_object()["timing"]["session_ttl"] / 1000
_STAGE2_ROWS = [
    dict(metric="logical_heartbeat_min_window_rate", op=">=", limit=LOGICAL_FLOOR,
         todo="AT-32a / C-RC2-31: EVERY logical window, including fault"),
    dict(metric="relay_heartbeats_per_s", op=">=", limit=HEARTBEATS_PER_S_AT_TARGET,
         todo="AT-32a: 400 hb/s actually terminated on relays at 2,000; not offered load"),
    dict(metric="trainer_stop_expiry_s", op="<=", limit=EXPIRY_MAX_S, todo="AT-32a / C3"),
    dict(metric="double_owner_intervals", op="==", limit=0, todo="AT-32a / T-10 CAS"),
    dict(metric="replay_accepted", op="==", limit=0, todo="AT-32a: replay cannot renew freshness"),
    dict(metric="at32_control_write_txn_per_s", op="<=", limit=None, todo="[RULING-PENDING R-1]"),
    dict(metric="liveness_delta_value_bytes_max", op="<=", limit=None, todo="[RULING-PENDING R-1]"),
    dict(metric="stale_version_commits", op="==", limit=0, todo="AT-32b: after valid_from"),
    dict(metric="evidence_double_applied", op="==", limit=0, todo="AT-32c"),
    dict(metric="admission_queue_depth_max", op="<=", limit=None, todo="[RULING-PENDING R-5] runner parameter"),
    dict(metric="young_outstanding_ranges_max", op="<=", limit=1, todo="AT-32d / N-25"),
    dict(metric="young_fleet_lead_fraction", op="<=", limit=0.10, todo="AT-32d / N-27"),
    dict(metric="trainers_per_host", op="<=", limit=None, proposed=1000, todo="[RULING-PENDING T-2]"),
]
AT32_BUDGETS = [*AT31_BUDGETS, *_STAGE2_ROWS]


def check_budgets2(metrics, *, measured_only=False):
    """No measurement on a required sealed row FAILs, as in Stage 1.

    Sub-scenarios may explicitly select their measured rows. Their missing
    acceptance criteria must remain in gaps; they cannot claim AT PASS.
    """
    table = [r for r in AT32_BUDGETS if r["metric"] in metrics] if measured_only else AT32_BUDGETS
    return check_budgets(metrics, table=table)


def per_host_estimate(trainers_per_host):
    if type(trainers_per_host) is not int or trainers_per_host < 0:
        raise ValueError("trainers_per_host must be a non-negative integer")
    return dict(trainers_per_host=trainers_per_host, fd_trainers=trainers_per_host * FD_PER_TRAINER,
                rss_trainers_bytes=trainers_per_host * RSS_PER_TRAINER,
                fd_per_relay=FD_PER_RELAY, rss_per_relay_bytes=RSS_PER_RELAY,
                status="CAPACITY PLAN; [RULING-PENDING T-2]; NOT MEASURED")
