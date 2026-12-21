"""Audit 3.2 place 2: what a relay refuses is counted AND said in the relay's log.  Every counter
of the relay whose name says refused, rejected or dropped writes the rate-limited line; the places
the audit names (registration, lanes with no caller, home-only reads) also name the caller.  Two
real relay servers under a sealed relay policy; the caller is a separate client."""
from __future__ import annotations

import logging

import grpc
import pytest

from mesh.runtime.backbone import backbone_pb2 as pb
from mesh.runtime.said import parse_line
from tests.runtime.test_private_reads_and_closed_lanes import cluster  # noqa: F401 - the fixture
from tests.runtime.test_s98_relay_rpc_auth import RUN_ID


def _rows(caplog, reason_prefix):
    out = []
    for rec in caplog.records:
        got = parse_line(rec.getMessage())
        if got is not None and str(got["reason"]).startswith(reason_prefix):
            out.append(got)
    return out


def test_relay_refusals_are_said_with_the_caller(cluster, caplog):  # noqa: F811
    stub, svc = cluster.stub0, cluster.svc0
    with caplog.at_level(logging.WARNING, logger="mesh.runtime.backbone.server"):
        # a home-only read without the home's signature, five times
        for _ in range(5):
            with pytest.raises(grpc.RpcError):
                stub.TrunkCheckpointState(
                    pb.TrunkCheckpointStateRequest(run_id=RUN_ID, fragment_id=0, version=-1), timeout=5.0)
        # a lane that has no caller authentication
        with pytest.raises(grpc.RpcError):
            stub.EscrowKeyframe(pb.EscrowRequest(run_id=RUN_ID, key="k1", payload=b"P" * 64, binding_json="{}"), timeout=5.0)
        # a registration that claims to be a relay's copy and proves nothing
        answer = stub.Register(pb.MembershipRequest(run_id=RUN_ID, composer_id=77, world_size=4, relayed=True), timeout=5.0)
        assert not answer.accepted
    assert svc._metrics["trunk_private_read_refused"] == 5

    reads = _rows(caplog, "trunk_private_read_refused")
    assert len(reads) == 1, reads            # five refusals, one line; the counter has the five
    assert reads[0]["role"] == "relay" and reads[0]["place"] == "relay" and reads[0]["count"] == 1
    assert "ipv" in reads[0]["who"] and "TrunkCheckpointState" in reads[0]["who"], reads[0]

    lanes = _rows(caplog, "unauthenticated_lane_refused")      # the total and the per-lane counter
    assert sorted(r["reason"] for r in lanes) == [
        "unauthenticated_lane_refused", "unauthenticated_lane_refused:EscrowKeyframe"], lanes
    assert any("EscrowKeyframe@ipv" in r["who"] for r in lanes), lanes

    regs = _rows(caplog, "register_refused_relay_caller")
    assert len(regs) == 1 and regs[0]["who"].startswith("composer77@"), regs

    # the same numbers reach the relay's health table (nothing new to scrape)
    health = stub.Health(pb.HealthRequest(), timeout=5.0)
    table = dict(health.metrics)
    assert table["trunk_private_read_refused"] == 5.0 and table["register_refused_relay_caller"] == 1.0


def test_dispatcher_and_admission_queue_counters_reach_the_health_table(cluster):  # noqa: F811
    """What the signed-request dispatcher and the classed admission controller refuse is in no
    other counter of the health table: their said-counters are merged into it."""
    from types import SimpleNamespace

    from mesh.runtime import said_hooks

    svc = cluster.svc0
    dispatcher = svc.dyn_dispatcher
    said_hooks._dyn_say(dispatcher, ("DynJoin", "Join", b"", 0.0, "198.51.100.7"), "REFUSED_AUTH")
    dispatcher._admission = SimpleNamespace()
    said_hooks.relay_admission_busy(dispatcher._admission, "join", "addr:198.51.100.7", "mesh.dyn.v1.DynJoin", "Join")
    table = dict(cluster.stub0.Health(pb.HealthRequest(), timeout=5.0).metrics)
    assert table["said.dyn.DynJoin.Join:REFUSED_AUTH"] == 1.0
    assert table["said.admission_queue.busy:join"] == 1.0


def test_blob_store_size_is_a_gauge_and_fast_growth_is_said(cluster, caplog, monkeypatch):  # noqa: F811
    """Audit 3.2 place 14: mirrored blobs that were never released grew a relay's disk by gigabytes
    an hour with no number anywhere.  The relay's blob store size (a number the store already
    keeps in memory) is a gauge of the health table with its growth over the last hour, and growth
    above the bound is said."""
    import logging

    from mesh.runtime import said_hooks

    svc, stub = cluster.svc0, cluster.stub0
    clock = [1_000_000.0]
    monkeypatch.setattr(said_hooks, "_wall", lambda: clock[0])
    monkeypatch.setattr(said_hooks, "BLOB_GROWTH_SAID_BYTES_PER_HOUR", 1 << 20)
    table = dict(stub.Health(pb.HealthRequest(), timeout=5.0).metrics)
    start = table["blob_store_bytes"]
    assert start == float(svc.store.blobs.size_bytes()) and table["blob_store_growth_bytes_hour"] == 0.0
    with caplog.at_level(logging.WARNING, logger="mesh.runtime.backbone.server"):
        for i in range(3):
            svc.store.blobs.put(bytes([i]) * (1 << 20))          # three MiB in half an hour
        clock[0] += 1800.0
        table = dict(stub.Health(pb.HealthRequest(), timeout=5.0).metrics)
    assert table["blob_store_bytes"] == start + 3 * (1 << 20)
    assert table["blob_store_growth_bytes_hour"] == 2 * 3 * (1 << 20)      # 3 MiB in half an hour
    rows = [r for r in (parse_line(rec.getMessage()) for rec in caplog.records) if r is not None and r["place"] == "disk"]
    assert len(rows) == 1 and rows[0]["kind"] == "degraded" and rows[0]["reason"] == "blob_store_growing", rows
    assert "bytes_per_hour=6291456" in rows[0]["detail"] and f"blob_store_bytes={int(start) + 3 * (1 << 20)}" in rows[0]["detail"]
