"""Failing-first tests for Commit 4: dedup owner_service RPCs and eliminate per-step CUDA syncs."""
from __future__ import annotations

import inspect
from types import SimpleNamespace
from unittest import mock

import pytest
import torch

from mesh.model.lora_pro import lora_pro_correct


def test_lora_pro_correct_avoids_bool_host_sync_and_is_bit_exact():
    torch.manual_seed(0)
    e, r, m, n = 4, 8, 16, 12
    ga = torch.randn(e, r, n)
    gb = torch.randn(e, m, r)
    a = torch.randn(e, r, n)
    b = torch.randn(e, m, r)

    # Also test non-finite fallback on expert 1
    ga_bad = ga.clone()
    ga_bad[1, 0, 0] = float("nan")

    # Ensure source no longer contains `bool(ok.all())` host sync branch
    src = inspect.getsource(lora_pro_correct)
    assert "bool(ok.all())" not in src, "lora_pro_correct must not trigger a per-layer CUDA host sync via bool(ok.all())"

    ga_p, gb_p, ok = lora_pro_correct(ga, gb, a, b, scale=1.0, eps=1e-6)
    assert bool(ok.all())
    assert torch.isfinite(ga_p).all() and torch.isfinite(gb_p).all()

    ga_p2, gb_p2, ok2 = lora_pro_correct(ga_bad, gb, a, b, scale=1.0, eps=1e-6)
    assert not bool(ok2[1])
    assert bool(ok2[0]) and bool(ok2[2]) and bool(ok2[3])
    # Fallback row retains exact raw gradients
    assert torch.equal(gb_p2[1], gb[1])


def test_native_rank_host_does_not_call_owner_service_twice_per_turn():
    from mesh.runtime.fleet_native_drain import NativeOwnerService
    from mesh.runtime.fleet_native_host import NativeRankHost

    sig = inspect.signature(NativeOwnerService.training)
    assert "skip_owner_service" in sig.parameters, "NativeOwnerService.training must accept skip_owner_service"

    # Verify a real NativeOwnerService instance wired as mount.owner_service and mount.service
    # only invokes __call__ ONCE per NativeRankHost.turn()!
    call_count = 0

    class _CountingOwnerService(NativeOwnerService):
        def __init__(self):
            self.departure_complete = False
            self.fleet = SimpleNamespace(run={})
            self.handoffs = SimpleNamespace(workflows={})
            self.bootstrap = SimpleNamespace(local_resumed=True)
            self.sender = None

        def continue_departure(self, execution):
            return False

        def __call__(self, execution):
            nonlocal call_count
            call_count += 1
            return False

    svc = _CountingOwnerService()
    host = object.__new__(NativeRankHost)
    host._closed = False
    host._trains = True
    host.training_source = None
    host.fleet = SimpleNamespace(
        client=SimpleNamespace(endpoint=SimpleNamespace(cancel=SimpleNamespace(is_set=lambda: False, wait=lambda _: False))),
        require_mounts=lambda: None,
    )
    host.inputs = SimpleNamespace(fence_source=lambda: None)
    host.mount = SimpleNamespace(owner_service=svc, service=svc.training)
    host.execution = SimpleNamespace(
        dispatch=lambda kind, **kw: SimpleNamespace(status="ready"),
    )

    assert host.turn() is True
    assert call_count == 1, f"owner_service called {call_count} times in a single turn (expected 1)"


def test_spark_backend_loss_check_uses_single_item_sync():
    from mesh.backends.spark_gb10 import backend as gb10_backend
    from mesh.participant.backends.spark_native import backend as native_backend

    for mod in (gb10_backend, native_backend):
        src = inspect.getsource(mod.SparkBackend.step)
        assert "bool(torch.isfinite(loss_sum))" not in src, (
            f"{mod.__name__}.SparkBackend.step must use single .item() + math.isfinite instead of double sync"
        )


def test_tuned_qb_beta_count_hoists_item_syncs():
    from mesh.backends.spark_gb10 import tuned as gb10_tuned
    from mesh.participant.backends.spark_native import tuned as native_tuned

    for mod in (gb10_tuned, native_tuned):
        src = inspect.getsource(mod.native_fine3_bindings)
        assert "router.qb_beta_count.item()" not in src, (
            f"{mod.__name__}.native_fine3_bindings must hoist per-layer qb_beta_count.item() into one stacked read"
        )
