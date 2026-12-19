"""WAN collectives over fabric, no gRPC channel on the trainer."""

from __future__ import annotations

import threading
import time

import torch

from mesh.runtime.backbone.client import BackboneCollective, BackboneConnection
from mesh.runtime.backbone.server import BackboneConfig, BackboneServicer
from mesh.runtime.fabric.adapter import ServicerAdapter
from mesh.runtime.fabric.bus import InProcessBus
from mesh.runtime.fabric.identity import NodeIdentity, Role, new_peer_id
from mesh.runtime.fabric.transport import InProcessFabric


def _ident(role: Role, node_id: int, composers=()) -> NodeIdentity:
    return NodeIdentity(
        node_id=node_id,
        peer_id=new_peer_id(f"{role.value}-{node_id}".encode()),
        role=role,
        region="solo",
        composers=composers,
        weight=1.0,
    )


def test_mean_over_fabric_is_bit_identical_and_opens_no_grpc():
    fabric = InProcessFabric()
    blobs: dict = {}
    lock = threading.Lock()
    sync_id = _ident(Role.SYNCER, 100)
    t0_id = _ident(Role.TRAINER, 0, (0,))
    t1_id = _ident(Role.TRAINER, 1, (1,))
    sync_ep = fabric.attach(sync_id)
    e0 = fabric.attach(t0_id)
    e1 = fabric.attach(t1_id)
    sbus = InProcessBus(fabric, sync_ep, blobs=blobs, blob_lock=lock)
    b0 = InProcessBus(fabric, e0, blobs=blobs, blob_lock=lock)
    b1 = InProcessBus(fabric, e1, blobs=blobs, blob_lock=lock)

    config = BackboneConfig(
        region="solo",
        self_endpoint="solo",
        peers=(),
        port=0,
        round_deadline_s=5.0,
    )
    servicer = BackboneServicer(config)
    adapter = ServicerAdapter(sbus, servicer)
    stop = threading.Event()

    def pump():
        while not stop.is_set():
            adapter.pump(max_messages=32)
            time.sleep(0.002)

    threading.Thread(target=pump, daemon=True).start()
    try:
        c0 = BackboneConnection(
            endpoint="fabric",
            run_id="run",
            composer_id=0,
            node_id=0,
            weight=1.0,
            region="solo",
            world_size=2,
            node_count=2,
            bus=b0,
        )
        c1 = BackboneConnection(
            endpoint="fabric",
            run_id="run",
            composer_id=1,
            node_id=1,
            weight=1.0,
            region="solo",
            world_size=2,
            node_count=2,
            bus=b1,
        )
        assert c0.channel is None
        assert c1.channel is None
        colls = [
            BackboneCollective(c0, wire_dtype="f32", deadline_s=10),
            BackboneCollective(c1, wire_dtype="f32", deadline_s=10),
        ]
        xs = [torch.ones(32), torch.ones(32) * 3]
        out: dict[int, torch.Tensor] = {}

        def go(i):
            out[i] = colls[i].all_reduce_mean(
                xs[i], weight=1.0, round_key="fabric-mean-r1"
            )

        threads = [threading.Thread(target=go, args=(i,)) for i in (0, 1)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=15)
        assert sorted(out) == [0, 1]
        torch.testing.assert_close(out[0], torch.full((32,), 2.0))
        torch.testing.assert_close(out[1], torch.full((32,), 2.0))
        assert colls[0].last_inclusion is True
        assert c0.channel is None
    finally:
        stop.set()
        try:
            c0.close()
            c1.close()
        except Exception:
            pass


def test_exchange_partial_and_relay_deliver_over_fabric():
    """Two syncers exchange a partial and a mailbox relay without gRPC."""
    from mesh.runtime.backbone import backbone_pb2 as pb

    fabric = InProcessFabric()
    blobs: dict = {}
    lock = threading.Lock()

    def sid(node_id: int, region: str) -> NodeIdentity:
        return NodeIdentity(
            node_id=node_id,
            peer_id=new_peer_id(f"sync-{region}".encode()),
            role=Role.SYNCER,
            region=region,
            composers=(),
            weight=1.0,
        )

    o_id = sid(100, "relay_d")
    f_id = sid(101, "relay_c")
    o_ep = fabric.attach(o_id)
    f_ep = fabric.attach(f_id)
    o_bus = InProcessBus(fabric, o_ep, blobs=blobs, blob_lock=lock)
    f_bus = InProcessBus(fabric, f_ep, blobs=blobs, blob_lock=lock)
    peers = {"relay_d:9500": o_id.peer_id, "relay_c:9500": f_id.peer_id}
    o_svc = BackboneServicer(
        BackboneConfig(
            region="relay_d",
            self_endpoint="relay_d:9500",
            peers=("relay_c:9500",),
            port=0,
            region_endpoints={"relay_d": "relay_d:9500", "relay_c": "relay_c:9500"},
            round_deadline_s=5.0,
            peer_timeout_s=5.0,
            peer_retries=2,
        )
    )
    f_svc = BackboneServicer(
        BackboneConfig(
            region="relay_c",
            self_endpoint="relay_c:9500",
            peers=("relay_d:9500",),
            port=0,
            region_endpoints={"relay_d": "relay_d:9500", "relay_c": "relay_c:9500"},
            round_deadline_s=5.0,
            peer_timeout_s=5.0,
            peer_retries=2,
        )
    )
    o_svc.fabric_bus = o_bus
    f_svc.fabric_bus = f_bus
    o_svc.fabric_peers = peers
    f_svc.fabric_peers = peers
    o_ad = ServicerAdapter(o_bus, o_svc)
    f_ad = ServicerAdapter(f_bus, f_svc)
    stop = threading.Event()

    def pump(adapter):
        while not stop.is_set():
            adapter.pump(max_messages=32)
            time.sleep(0.002)

    # Separate pumps: ExchangePartial on relay_c may ship back to relay_d.
    threading.Thread(target=pump, args=(o_ad,), daemon=True).start()
    threading.Thread(target=pump, args=(f_ad,), daemon=True).start()
    try:
        import numpy as np

        from mesh.runtime.backbone.aggregate import Accumulator
        from mesh.runtime.fabric.digest import contrib_digest

        values = np.ones(8, dtype=np.float32)
        acc = Accumulator.empty(8)
        digest = contrib_digest(values.tobytes(), round_key="rk-fabric-partial", composer_id=0)
        acc.add(values, weight=1.0, composer_id=0, contrib_digest=digest)
        blob = acc.to_partial_bytes()
        o_svc._ship_partial(
            "run",
            "rk-fabric-partial",
            "relay_c:9500",
            blob,
            8,
            "f32",
            "mean",
        )
        assert o_svc._metrics.get("partials_shipped", 0.0) == 1.0, o_svc._metrics
        header = pb.Header(
            run_id="run",
            dest_composer=1,
            kind="evidence",
            total_bytes=len(blob),
            idempotency_key="relay-1",
        )
        ack = o_svc._relay(header, blob, "relay_c")
        assert ack.accepted, getattr(ack, "error", "")
    finally:
        stop.set()


def test_resolve_fabric_peer_maps_host_port(monkeypatch):
    from mesh.runtime.fabric.stub import resolve_fabric_peer

    monkeypatch.setenv(
        "MESH_FABRIC_PEERS",
        "192.0.2.4:9500=12D3KooWAAA,192.0.2.3:9500=12D3KooWBBB",
    )
    assert resolve_fabric_peer("192.0.2.3:9500") == "12D3KooWBBB"
    assert resolve_fabric_peer("192.0.2.4:9500") == "12D3KooWAAA"


def test_fabric_enabled_flag(monkeypatch):
    from mesh.runtime.fabric.flags import fabric_wan_enabled

    monkeypatch.delenv("MESH_FABRIC", raising=False)
    monkeypatch.delenv("MESH_BACKBONE_GRPC", raising=False)
    assert fabric_wan_enabled() is False
    monkeypatch.setenv("MESH_FABRIC", "1")
    assert fabric_wan_enabled() is True
    monkeypatch.setenv("MESH_BACKBONE_GRPC", "1")
    assert fabric_wan_enabled() is False
