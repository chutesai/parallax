"""Parallel master-conversion inject: parity with the serial path."""
import os

import torch

from mesh.model.moe_offload import export_expert_weights_into_state_dict


class _State:
    def __init__(self, n):
        self.expert_ids = list(range(n))
        self.masters_up = {
            i: torch.randn(64, 32, dtype=torch.float32) for i in range(n)
        }
        self.masters_dn = {
            i: torch.randn(32, 64, dtype=torch.float32) for i in range(n)
        }


def test_parallel_matches_serial(monkeypatch):
    torch.manual_seed(7)
    state = _State(16)
    serial: dict = {}
    monkeypatch.setenv("MESH_SAVE_EXPORT_THREADS", "1")
    n1 = export_expert_weights_into_state_dict([(3, state)], serial)
    parallel: dict = {}
    monkeypatch.setenv("MESH_SAVE_EXPORT_THREADS", "8")
    n2 = export_expert_weights_into_state_dict([(3, state)], parallel)
    assert n1 == n2 == 32
    assert serial.keys() == parallel.keys()
    for key in serial:
        assert serial[key].dtype == torch.bfloat16
        assert torch.equal(serial[key], parallel[key]), key


def test_unowned_masters_skipped(monkeypatch):
    state = _State(4)
    del state.masters_up[2]
    out: dict = {}
    monkeypatch.setenv("MESH_SAVE_EXPORT_THREADS", "8")
    n = export_expert_weights_into_state_dict([(0, state)], out)
    assert n == 6  # expert 2 skipped
    assert "layers.0.experts.2.up_proj.weight" not in out
