"""2,000-trainer Stage 2 topology over the Stage 1 ``RealFleet`` (R7).

``RealFleet`` (ops/qual/dyn_sim/fleet.py) is read, never edited: 3 etcd
voters + 6 relays (3 voters) on loopback. This module only *plans* scale
on top of it: worker counts, the GH-A/GH-B/GH-C host split, and per-host
fd/RSS estimates from the sealed B7.4 per-node budgets. Locally the plan
is capped at 500 trainers (AT-31 proved); 2,000 is gate-host work and a
plan at that size must say so instead of launching.
"""
from __future__ import annotations

from dataclasses import dataclass

from ops.qual.dyn_sim.budgets import FD_PER_RELAY, FD_PER_TRAINER, RSS_PER_RELAY, RSS_PER_TRAINER
from ops.qual.dyn_sim.fleet import ETCD_COUNT, RELAY_COUNT, VOTER_COUNT

from .budgets2 import HOST_SPLIT, LOCAL_MAX_TRAINERS, TARGET_TRAINERS

__all__ = ["Fleet2Plan", "plan_fleet2", "sim_argv", "TRAINERS_PER_WORKER"]

# AT-31 ran 500 trainers over a handful of worker processes; 125/worker
# keeps one worker's fd need (125*16=2000) far under typical soft limits.
TRAINERS_PER_WORKER = 125


@dataclass(frozen=True)
class Fleet2Plan:
    trainers: int
    relays: int
    relay_voters: int
    etcd_voters: int
    workers: int
    local: bool
    host_split: dict
    fd_estimate: int
    rss_estimate_bytes: int

    def to_dict(self) -> dict:
        return {
            "trainers": self.trainers, "relays": self.relays,
            "relay_voters": self.relay_voters, "etcd_voters": self.etcd_voters,
            "workers": self.workers, "local": self.local,
            "host_split": dict(self.host_split),
            "fd_estimate": self.fd_estimate,
            "rss_estimate_bytes": self.rss_estimate_bytes,
            "scale_claim": (
                "local (<=500, AT-31-proven host class)" if self.local
                else "gate-host plan only (GH-A etcd+relays, GH-B/GH-C 1,000 each); not a local pass claim"
            ),
        }


def plan_fleet2(trainers: int = TARGET_TRAINERS, *, local: bool = False) -> Fleet2Plan:
    """Plan a Stage 2 fleet. ``local=True`` refuses >500 trainers.

    Workers follow ``TRAINERS_PER_WORKER``; fds/RSS are the sealed B7.4
    per-node budgets multiplied out (trainers + relays), so a host that
    cannot meet the estimate is visible before anything launches.
    """
    if type(trainers) is not int:
        raise ValueError("trainers must be an integer")
    if trainers <= 0:
        raise ValueError("trainers must be positive")
    if local and trainers > LOCAL_MAX_TRAINERS:
        raise ValueError(
            f"local scale is capped at {LOCAL_MAX_TRAINERS} trainers (AT-31 proven); "
            f"{trainers} is gate-host work"
        )
    workers = max(1, -(-trainers // TRAINERS_PER_WORKER))
    if local:
        split = {"local": trainers}
    elif trainers == TARGET_TRAINERS:
        split = dict(HOST_SPLIT)
    else:
        split = {"GH-B+GH-C (split unsealed)": trainers}
    return Fleet2Plan(
        trainers=trainers, relays=RELAY_COUNT, relay_voters=VOTER_COUNT,
        etcd_voters=ETCD_COUNT, workers=workers, local=local, host_split=split,
        fd_estimate=trainers * FD_PER_TRAINER + RELAY_COUNT * FD_PER_RELAY,
        rss_estimate_bytes=trainers * RSS_PER_TRAINER + RELAY_COUNT * RSS_PER_RELAY,
    )


def sim_argv(plan: Fleet2Plan, out: str, *, duration: float = 80.0,
             relay_restart_after: float = 35.0, relay_down_s: float = 5.0,
             heartbeat_s: float | None = None, join_rate: str = "20/s",
             churn_per_hour: str = "10%") -> list[str]:
    """Argv for the Stage 1 real-backend sim CLI under this plan.

    Refuses non-local plans: the 2,000 argv is shipped to the gate hosts,
    never executed on the Mac.
    """
    if not plan.local:
        raise ValueError("non-local plan: ship this argv to the gate hosts, do not run it locally")
    from .budgets2 import sealed_run_object
    heartbeat_s = sealed_run_object()["timing"]["T_hb"] / 1000 if heartbeat_s is None else heartbeat_s
    return [
        "--backend", "real",
        "--trainers", str(plan.trainers),
        "--workers", str(plan.workers),
        "--join-rate", join_rate,
        "--churn-per-hour", churn_per_hour,
        "--heartbeat-s", str(heartbeat_s),
        "--duration", str(duration),
        "--relay-restart-after", str(relay_restart_after),
        "--relay-down-s", str(relay_down_s),
        "--synthetic-payload-bytes", "0",
        "--out", str(out),
    ]


def gate_worker_layout():
    """Disjoint stable trainer ids for GH-B/C. Data transport is gate work.

    RealFleet launches local loopback endpoints. The manifest describes the
    host split; it does not pretend that its loopback addresses are usable
    across hosts. Gate host mounts/discovery must be supplied before launch.
    """
    rows, first = [], 0
    for host, trainers in HOST_SPLIT.items():
        for offset in range(0, trainers, TRAINERS_PER_WORKER):
            count = min(TRAINERS_PER_WORKER, trainers - offset)
            rows.append(dict(host=host, worker=len(rows), start=first + offset,
                             stop=first + offset + count, trainers=count))
        first += trainers
    return rows
