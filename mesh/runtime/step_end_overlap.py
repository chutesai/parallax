"""Debug-only sequence audit on the existing payload group."""
import hashlib
import json

import torch
import torch.distributed as dist


def collective_sequence_hash(sequence, *, step):
    return hashlib.sha256(json.dumps([int(step), sequence], separators=(",", ":"),
                                     sort_keys=True).encode()).digest()


def check_collective_sequence(sequence, *, group, device, step):
    digest = collective_sequence_hash(sequence, step=step)
    # Gloo cannot gather CUDA tensors. NCCL cannot gather CPU tensors.
    where = device if dist.get_backend(group) == "nccl" else "cpu"
    wire = torch.tensor(list(digest), dtype=torch.uint8, device=where)
    gathered = [torch.empty_like(wire) for _ in range(dist.get_world_size(group))]
    dist.all_gather(gathered, wire, group=group)
    if any(not torch.equal(wire, peer) for peer in gathered):
        raise AssertionError(f"step-end collective sequence differs at step {step}")


def record_phase_tensors(value, stream):
    """Protect tensors allocated on the launch stream and consumed by step()."""
    if isinstance(value, torch.Tensor):
        if value.device.type == "cuda":
            value.record_stream(stream)
    elif isinstance(value, dict):
        for item in value.values():
            record_phase_tensors(item, stream)
    elif isinstance(value, (list, tuple)):
        for item in value:
            record_phase_tensors(item, stream)
