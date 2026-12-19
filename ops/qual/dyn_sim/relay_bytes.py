"""Read R0's loopback diagnostics; retain reset-safe application-byte evidence."""
from __future__ import annotations

import json
import urllib.request

from ops.qual.dyn_sim.metrics import BURST_WINDOW_S, MAX_SAMPLE_GAP_S, population_number, sliding_max_rate

SOURCE = "relay_grpc_serialized_messages"


def _valid(row):
    if not isinstance(row, dict) or row.get("source") != SOURCE:
        return False
    for key in ("pid", "reset_generation", "started_unix_ms", "sample_unix_ms",
                "sample_monotonic_ns", "ingress_bytes", "egress_bytes"):
        if type(row.get(key)) is not int or row[key] < 0:
            return False
    return all(isinstance(row.get(k), str) and row[k] for k in ("peer_id", "process_generation"))


def read_counter(relay):
    """GET only, to a live owned relay; stale descriptors and bad samples are holes."""
    if getattr(relay, "proc", None) is None or relay.proc.poll() is not None:
        return None
    volume = getattr(relay, "volume", None)
    if volume is None:
        return None
    try:
        descriptor = json.loads((volume / "control-state" / "diagnostics.json").read_text())
        host, port = descriptor["api"].rsplit(":", 1)
        if host != "127.0.0.1" or not 0 < int(port) < 65536:
            return None
        with urllib.request.urlopen(f"http://{host}:{int(port)}/v1/counters", timeout=1) as reply:
            row = json.loads(reply.read())
        if not _valid(row) or row["pid"] != relay.pid or row["peer_id"] != relay.peer_id.hex():
            return None
        return row
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return None


def measure(samples, relays):
    """Hottest per-relay 60s rate; every relay needs a complete qualifying span.

    [DECISION] R0 counts serialized gRPC messages, including relay forwarding.
    This is application throughput, excluding HTTP/2/TLS/TCP and diagnostics.
    Use each counter's monotonic timestamp. Process/reset/identity changes,
    rewinds, missing samples and >30s gaps split intervals; never stitch a
    restarted relay's counters or substitute client traffic. A later complete
    60s span can qualify, as with existing S counter reductions.
    """
    per_relay = {}
    for relay in relays:
        series = {direction: [] for direction in ("ingress", "egress")}
        previous = None
        for sample in samples:
            row = sample[3].get("relay_counters", {}).get(relay) if len(sample) > 3 else None
            if not _valid(row):
                for points in series.values():
                    points.append(None)
                previous = None
                continue
            identity = tuple(row[k] for k in ("peer_id", "pid", "process_generation", "reset_generation", "started_unix_ms"))
            stamp = row["sample_monotonic_ns"] / 1e9
            for direction, points in series.items():
                value = row[direction + "_bytes"]
                if previous is not None:
                    old_identity, old_stamp, old_row = previous
                    if identity != old_identity or stamp <= old_stamp or value < old_row[direction + "_bytes"]:
                        points.append(None)
                points.append((stamp, value))
            previous = identity, stamp, row
        per_relay[relay] = {
            direction + "_bytes_per_s": sliding_max_rate(points, BURST_WINDOW_S, max_gap=MAX_SAMPLE_GAP_S)
            for direction, points in series.items()
        }
    result = {"per_relay": per_relay}
    for direction in ("ingress", "egress"):
        result[f"relay_{direction}_bytes_per_s"] = population_number(
            [row[direction + "_bytes_per_s"] for row in per_relay.values()], "max",
        )
    return result
