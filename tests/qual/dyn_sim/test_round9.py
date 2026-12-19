"""AT-31 relay diagnostic collection and reset-safe, per-relay byte rates."""
import json
from types import SimpleNamespace

import pytest

from ops.qual.dyn_sim import relay_bytes


def point(t, count, *, generation="a", reset=0, pid=42, peer="ab"):
    return dict(peer_id=peer, pid=pid, process_generation=generation,
                reset_generation=reset, started_unix_ms=1,
                sample_unix_ms=int(t * 1000), sample_monotonic_ns=int(t * 1e9),
                ingress_bytes=count, egress_bytes=count * 2,
                source="relay_grpc_serialized_messages")


def samples(rows):
    return [(i * 10, [], None, {"relay_counters": row}) for i, row in enumerate(rows)]


def test_at31_hottest_relay_is_not_a_cluster_sum():
    rows = [{"r0": point(t, t * 10), "r1": point(t, t * 7, peer="cd")}
            for t in range(0, 71, 10)]
    result = relay_bytes.measure(samples(rows), ["r0", "r1"])
    assert result["relay_ingress_bytes_per_s"] == 10
    assert result["relay_egress_bytes_per_s"] == 20
    assert result["per_relay"]["r1"]["ingress_bytes_per_s"] == 7


@pytest.mark.parametrize("change", ["generation", "reset", "pid", "peer", "rewind", "missing", "gap"])
def test_at31_a_reset_or_missing_sample_cannot_bridge_a_60s_window(change):
    rows = [{"r0": point(t, t * 10)} for t in range(0, 71, 10)]
    p = rows[3]["r0"]
    if change == "generation":
        p["process_generation"] = "b"
    elif change == "reset":
        p["reset_generation"] = 1
    elif change == "pid":
        p["pid"] = 43
    elif change == "peer":
        p["peer_id"] = "cd"
    elif change == "rewind":
        p["ingress_bytes"] = 1
    elif change == "missing":
        rows[3]["r0"] = None
    else:
        p["sample_monotonic_ns"] += int(100e9)
    result = relay_bytes.measure(samples(rows), ["r0"])
    assert result["relay_ingress_bytes_per_s"] is None


def test_at31_later_complete_span_qualifies_after_a_restart():
    rows = [{"r0": point(t, t * 10)} for t in range(0, 141, 10)]
    for row in rows[4:]:
        row["r0"]["process_generation"] = "b"
        row["r0"]["pid"] = 43
    assert relay_bytes.measure(samples(rows), ["r0"])["relay_ingress_bytes_per_s"] == 10
    assert relay_bytes.measure(samples(rows), ["r0", "absent"])["relay_ingress_bytes_per_s"] is None


def test_at31_collector_reads_get_and_rejects_stale_pid_and_nonloopback(tmp_path, monkeypatch):
    volume = tmp_path / "relay"
    state = volume / "control-state"
    state.mkdir(parents=True)
    descriptor = state / "diagnostics.json"
    descriptor.write_text(json.dumps({"api": "127.0.0.1:12345"}))
    relay = SimpleNamespace(volume=volume, pid=42, peer_id=bytes.fromhex("ab"),
                            proc=SimpleNamespace(poll=lambda: None))
    calls = []

    class Reply:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def read(self):
            return json.dumps(point(1, 10)).encode()

    def get(url, timeout):
        calls.append(url)
        return Reply()

    monkeypatch.setattr(relay_bytes.urllib.request, "urlopen", get)
    assert relay_bytes.read_counter(relay)["ingress_bytes"] == 10
    assert calls == ["http://127.0.0.1:12345/v1/counters"]
    relay.pid = 43
    assert relay_bytes.read_counter(relay) is None
    descriptor.write_text(json.dumps({"api": "example.com:12345"}))
    assert relay_bytes.read_counter(relay) is None
    assert len(calls) == 2
