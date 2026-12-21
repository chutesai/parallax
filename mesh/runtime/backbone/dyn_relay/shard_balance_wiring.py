"""What a relay runtime hands the sealed grant shard balance (mesh.control.services.shard_balance).

Read-only views of the runtime: the active relays of the adopted relay set, the grant shard leader rows
of the control store (one range read), a bounded ping of another relay over the relay-to-relay channel
the grant forwarder already uses, the shards this process leads, and the grant requests it has admitted.
"""
from __future__ import annotations

import logging
import time

from mesh.control import schema as S
from mesh.control.services.shard_balance import PROBE_S, ShardBalance

log = logging.getLogger(__name__)


def _relay_entries(runtime):
    adopted = getattr(getattr(runtime, "acceptor", None), "adopted", None)
    relay_set = getattr(adopted, "relay_set", None)
    if isinstance(relay_set, dict):
        return [e for e in relay_set.get("entries", ()) if e.get("status") == "active"]
    return []


def active_relays(runtime):
    entries = _relay_entries(runtime)
    if entries:
        return sorted(bytes(e["peer_id"]) for e in entries)
    return sorted(bytes(p) for p in getattr(runtime, "relays", {}) or {})


def shard_leaders(runtime, shard_count: int):
    from mesh.data.grants import grant_shard_service_name
    p = S.Partition(runtime.binding["run_id"], "grants", "0")
    names = {grant_shard_service_name(s): s for s in range(int(shard_count))}
    rows, _ = runtime.store.range_prefix(p.key("svc/"))
    out = {}
    for row in rows:
        if not row.lease:
            continue
        rec = S.LEADER_RECORD.decode(row.value)
        shard = names.get(rec["service"])
        if shard is not None and rec["partition"] == "0":
            out[shard] = bytes(rec["principal_peer_id"])
    return out


def relay_reachable(runtime, peer: bytes, *, timeout_s: float = PROBE_S) -> bool:
    """One ping of ``peer`` on the relay-to-relay channel within ``timeout_s`` (connectivity only)."""
    import grpc
    from .failover import channel_for
    from .forward import grpc_target, select_bulk_endpoint
    entries = _relay_entries(runtime)
    local = next((e for e in entries if bytes(e["peer_id"]) == bytes(runtime.node.peer_id)), None)
    remote = next((e for e in entries if bytes(e["peer_id"]) == bytes(peer)), None)
    if local is None or remote is None:
        return False
    endpoint = select_bulk_endpoint(local, remote, configured_network_ids=runtime.config.backend_network_ids)
    transport = channel_for(runtime, grpc_target(endpoint))
    from .failover import probe_floor_s      # latency lane hook: the sealed probe time for relays in other regions
    deadline = time.monotonic() + max(float(timeout_s), probe_floor_s(runtime))
    try:
        with transport.borrow() as failed:
            try:
                return bool(transport.probe(deadline))
            except (grpc.FutureTimeoutError, grpc.RpcError):
                return bool(transport.refresh(failed, deadline, probe=True))
    except (grpc.FutureTimeoutError, grpc.RpcError):
        return False


def heads_leader(runtime):
    """Peer id of the relay that leads the heads service now (its leader row in the control store), or None."""
    from mesh.wire import cbor
    sp = S.Partition(runtime.binding["run_id"], "services")
    row, _ = runtime.store.get(sp.key(S.svc_key("heads", sp)))
    if row is None or not row.lease:
        return None
    rec = cbor.decode(row.value)
    peer = rec.get("principal_peer_id") if isinstance(rec, dict) else None
    return bytes(peer) if peer else None


def relay_shard_balance(runtime, data_services: dict, block, *, shard_count: int, preferred_shard: int) -> ShardBalance:
    def led():
        return {s for s, svc in data_services.items() if svc.lead is not None and not svc.lead.lost}

    def in_flight():
        drain = getattr(runtime, "_grant_drain", None)
        if drain is None:
            return set()
        with drain.condition:
            return set(drain.local_active)

    from mesh.control import scale_profile as _scale_profile
    control_only = _scale_profile.control_relays_dedicated(getattr(runtime, "ro", None))

    def shard_relays():
        relays = active_relays(runtime)
        if control_only:      # sealed dedicated control relays lead no shard: they are no relay to hand one to
            voters = getattr(runtime, "voters", {})
            relays = [p for p in relays if p not in voters]
        return relays

    return ShardBalance(
        block, shard_count=shard_count, local_peer=runtime.node.peer_id, preferred_shard=preferred_shard,
        relays_fn=shard_relays, leaders_fn=lambda: shard_leaders(runtime, shard_count),
        reachable_fn=lambda peer: relay_reachable(runtime, peer), led_fn=led, in_flight_fn=in_flight,
        other_work_fn=lambda: 1 if runtime.node.peer_id in getattr(runtime, "voters", {}) else 0,
        heads_leader_fn=lambda: heads_leader(runtime))
