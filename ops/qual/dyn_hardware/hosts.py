"""Per-host smoke and later-study commands. Nothing here is a slot grant.

Reachability is not permission to run. A coordinator grant is not an
environment variable and is not inferred from a host string.
"""

import sys

from ops.qual.dyn_hardware.shape import SHAPE_ID


# Planner stop ceiling for a short smoke. It is not a sealed duration.
SHORT_SMOKE_CEILING_S = 120

HOSTS = (
    {
        "id": "spark-1",
        "class_id": "spark-gb10-128",
        "user": "parallax",
        "host": "spark-1",
        "address": None,
        "address_authority": "run-object",
        "lane_role": "shared-throughput",
        "node_role": "learner",
    },
    {
        "id": "spark-0",
        "class_id": "spark-gb10-128",
        "user": "parallax",
        "host": "spark-0",
        "address": None,
        "address_authority": "run-object",
        "lane_role": "training-arm-home-copy",
        "node_role": "learner",
    },
    {
        "id": "m5max",
        "class_id": "m5max-128",
        "user": "local",
        "host": "mac-m5-max-128gb",
        "address": None,
        "address_authority": "run-object",
        "lane_role": "gpu-host",
        "node_role": "learner",
    },
)

_STOP = (
    "Stop at the ceiling or on the first seal, pin, or cleanup failure.",
    "Signal only the exact child PID and the descendants observed under it.",
    "SIGTERM, then SIGKILL if that PID is still the same start identity.",
    "Do not pkill, and do not signal workloads already on the host.",
    "Do not change the host tree or displace the shared throughput lane.",
)

_CLEANUP = (
    "Write only a fresh directory supplied for this slot.",
    "Delete that directory after retaining the small result manifest.",
    "Reap the exact owned PIDs before releasing the host.",
    "A failed reap is INCOMPLETE and is not a hardware PASS.",
)


def _later(study: str, nodes: int) -> list:
    return [
        sys.executable, "-m", "ops.qual.dyn_hardware.run",
        "--study", study, "--shape", SHAPE_ID,
        "--classes", "spark-gb10-128,m5max-128",
        "--nodes", str(nodes), "--ranks", "1", "--accelerators", "1",
        "--execute", "--out", "FRESH",
    ]


def slot_request(*, source: dict, commands: dict, stages: dict) -> dict:
    """Exact commands and stop rules. granted stays false in this lane."""
    hosts = []
    for spec in HOSTS:
        command = commands.get(spec["class_id"])
        stage = stages.get(spec["class_id"]) or {}
        hosts.append({
            "id": spec["id"],
            "class_id": spec["class_id"],
            "user": spec["user"],
            "host": spec["host"],
            "address": spec["address"],
            "address_authority": spec["address_authority"],
            "lane_role": spec["lane_role"],
            "node_role": spec["node_role"],
            "granted": False,
            "reachable_is_grant": False,
            "research_tree_runtime": False,
            "command": command,
            "duration_ceiling_s": SHORT_SMOKE_CEILING_S,
            "duration_seal": "UNSEALED",
            "peak_memory": "UNSEALED",
            "stop": list(_STOP),
            "cleanup": list(_CLEANUP),
            "evidence_required": {
                "source_sha256": source.get("sha256"),
                "source_head": source.get("head"),
                "stage_sha256": stage.get("stage_sha256"),
                "image_digest": stage.get("image_digest"),
                "verified_image": False,
                "run_object": "ABSENT",
                "limits": "UNSEALED",
                "h01_h06": "OPEN",
            },
            "hardware_pass": False,
        })
    return {
        "schema": "dyn-hardware-slot-request-v1",
        "granted": False,
        "native_execution": "PENDING",
        "authorizes_long_study": False,
        "authorizes_h01_h06": False,
        "probed_device": False,
        "hardware_pass": False,
        "hosts": hosts,
        "later_study": {
            "granted": False,
            "minimum_trainers": 4,
            "smoke_trainers": 3,
            "smoke_satisfies_at19": False,
            "smoke_satisfies_at20": False,
            "numeric_limits": "UNSEALED",
            "commands": {
                "at19": _later("at19", 4),
                "at20": _later("at20", 4),
                "capacity": _later("capacity", 4),
            },
        },
    }
