"""Parity: the async fragment worker must reproduce the sync collective.

The worker runs the UNCHANGED `coupled_sparse_rda_collective` against a
CPU snapshot of the fragment's parameter slice, with lane state passed as
live views, and the parameter pull applied afterward as a delta. With no
training between submit and apply, the result must be EXACTLY the sync
path's: same params, same references, same debts, same momentum, and
per-slice keys (debt_pressure_ages) must stay keyed on the original slice.
"""

import os
import socket
from pathlib import Path

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from dataclasses import replace

from mesh.runtime.coupled_sparse_rda import (
    AsyncCoupledFragmentWorker,
    CoupledSparseRDAConfig,
    TensorFragmentView,
    coupled_sparse_rda_collective,
)


def _config() -> CoupledSparseRDAConfig:
    return CoupledSparseRDAConfig(
        density=1.0,
        debt_density_ratio=0.25,
        sensitive_density=1.0,
        block_size=4,
        value_bits=32,
        outer_lr=1.0,
        momentum_start=0.2,
        momentum_end=0.7,
        rda_max_amplification_start=1.0,
        rda_max_amplification_end=1.0,
    )


def _worker(rank: int, init_file: str) -> None:
    interface_names = {name for _index, name in socket.if_nameindex()}
    loopback = "lo0" if "lo0" in interface_names else "lo"
    os.environ.setdefault("GLOO_SOCKET_IFNAME", loopback)
    dist.init_process_group(
        "gloo", init_method=f"file://{init_file}", rank=rank, world_size=2
    )
    try:
        torch.manual_seed(1234 + rank)
        base = torch.randn(3, 8)
        view = TensorFragmentView("w", start=0, end=4)

        # ---- sync twin -----------------------------------------------------
        p_sync = base.clone()
        refs_s = {"w": torch.zeros_like(p_sync)}
        ef_s = {"w": torch.zeros_like(p_sync)}
        mom_s = {"w": torch.zeros_like(p_sync)}
        ages_s = {view.key: 3}
        coupled_sparse_rda_collective(
            parameters={"w": p_sync},
            fragment_views=[view],
            sensitive_names=frozenset(),
            group=dist.group.WORLD,
            references=refs_s,
            debts=ef_s,
            momentum_buffers=mom_s,
            debt_pressure_ages=ages_s,
            boundary_index=1,
            config=_config(),
        )
        dist.barrier()

        # ---- async worker path --------------------------------------------
        # requires_grad=True: production applies land on VIEWS of live
        # nn.Parameters, where an in-place add outside no_grad raises
        # ("a view of a leaf Variable...") -- the crash that killed rank0 at
        # the first csrda boundary on 2026-08-06. The sync path masks it
        # because the collective runs under no_grad internally.
        p_async = base.clone().requires_grad_(True)
        refs_a = {"w": torch.zeros_like(p_async)}
        ef_a = {"w": torch.zeros_like(p_async)}
        mom_a = {"w": torch.zeros_like(p_async)}
        ages_a = {view.key: 3}
        live = view.select(p_async)
        snap = live.detach().to("cpu", torch.float32, copy=True)
        worker = AsyncCoupledFragmentWorker()
        worker.submit(
            {
                "fragment_id": 0,
                "before": {"w": snap.clone()},
                "applies": {"w": live},
                "kwargs": dict(
                    parameters={"w": snap},
                    fragment_views=[
                        replace(view, start=None, end=None, key_override=view.key)
                    ],
                    sensitive_names=frozenset(),
                    group=dist.group.WORLD,
                    references={"w": view.select(refs_a["w"])},
                    debts={"w": view.select(ef_a["w"])},
                    momentum_buffers={"w": view.select(mom_a["w"])},
                    debt_pressure_ages=ages_a,
                    boundary_index=1,
                    config=_config(),
                ),
            }
        )
        applied = worker.drain()
        assert len(applied) == 1, "exactly one result must apply on drain"

        torch.testing.assert_close(p_async, p_sync)
        torch.testing.assert_close(refs_a["w"], refs_s["w"])
        torch.testing.assert_close(ef_a["w"], ef_s["w"])
        torch.testing.assert_close(mom_a["w"], mom_s["w"])
        assert set(ages_a) == {view.key}, (
            "per-slice age keys must survive the shim: " f"{sorted(ages_a)}"
        )
        assert ages_a[view.key] == ages_s[view.key]
        # Untouched columns [4:8] must be byte-identical to the base.
        torch.testing.assert_close(p_async[..., 4:], base[..., 4:])
    finally:
        dist.destroy_process_group()


def test_async_worker_matches_sync_collective(tmp_path: Path) -> None:
    init_file = tmp_path / "gloo-init-async-worker"
    mp.spawn(_worker, args=(str(init_file),), nprocs=2, join=True)
