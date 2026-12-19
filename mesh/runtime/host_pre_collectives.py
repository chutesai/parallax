"""Opt-in fixed-size control packets on the existing gloo group."""
import os

import torch
import torch.distributed as dist


_group_modes = {}


def cpu_controls_enabled(group=None):
    """Negotiate once on every gloo rank, even when the local flag is absent.

    The process-group object keys the sealed mode, so a new distributed run
    negotiates again. Optional packet shape must never depend on a local env.
    """
    requested = os.environ.get("MESH_HOST_PRE_CPU_COLLECTIVES", "0") == "1"
    if not dist.is_initialized():
        return False
    if dist.get_backend(group) != "gloo":
        return False
    group = dist.group.WORLD if group is None else group
    if group not in _group_modes:
        votes = [None] * dist.get_world_size(group)
        dist.all_gather_object(votes, requested, group=group)
        _group_modes[group] = all(votes)
    return _group_modes[group]


def broadcast_fixed_packet(buffers, *, group=None):
    """Merge header and fixed-capacity payload into one persistent byte wire.

    Acks stay after installation; a hold verdict stays after control application.
    Sending the bounded payload also on unchanged steps avoids a second broadcast.
    """
    header, payload = buffers["header"], buffers["payload"]
    header_bytes = header.view(torch.uint8).reshape(-1)
    payload_bytes = payload.view(torch.uint8).reshape(-1)
    size = header_bytes.numel() + payload_bytes.numel()
    wire = buffers.get("combined")
    if wire is None:
        wire = buffers["combined"] = torch.empty(size, dtype=torch.uint8, device="cpu")
    if dist.get_rank(group) == 0:
        wire[:header_bytes.numel()].copy_(header_bytes)
        wire[header_bytes.numel():].copy_(payload_bytes)
    dist.broadcast(wire, src=0, group=group)
    header_bytes.copy_(wire[:header_bytes.numel()])
    payload_bytes.copy_(wire[header_bytes.numel():])
