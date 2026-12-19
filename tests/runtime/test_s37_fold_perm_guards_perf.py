"""Failing-first tests for S37 Item 5: async off-thread fold, batched PermissionCheck, and guard dedup.

Proves:
1. TrunkLearner.swap_installs() offloads CPU FP32 fold accumulation off the step thread
   (returning immediately after live capture + alias overwrite) while preserving 100%
   bit-identical slot.e and fold_norm_last once awaited by metrics()/state_dict()/offer/stop.
2. permission(inputs) executes Permission + Fence + Clock in ONE SupervisorJoinService
   'PermissionCheck' IPC round-trip (1 RPC instead of 3) while failing closed identically
   on hold/withdraw (REFUSED_STATE) and fence (REFUSED_AUTH), and honoring monkeypatched
   individual sources.
3. NativeExecution.step() in legacy_home mode does not duplicate window.check_progress()
   right before window.record() inside exec_post_guards (2 NativeClassCheck calls per step
   instead of 3), while still failing closed on any window refusal.
"""
from __future__ import annotations

import threading
import time
from types import SimpleNamespace
from unittest import mock

import pytest
import torch

from mesh.runtime import fleet_provider as FP
from mesh.runtime.coupled_sparse_rda import CoupledSparseRDAConfig, assign_balanced_tensor_views
from mesh.runtime.join_provider import RankDataProvider, SupervisorJoinService
from mesh.runtime.trunk_syncer import learner as L
from mesh.wire.status import DynError, DynStatus as D


def _make_trunk_learner(n_views: int = 4, rows: int = 256, cols: int = 256, *, install_foreach: bool = False):
    torch.manual_seed(123)
    params = {
        f"layer.{i}.weight": torch.randn(rows, cols, dtype=torch.bfloat16)
        for i in range(n_views)
    }
    fragments = assign_balanced_tensor_views(
        {k: tuple(v.shape) for k, v in params.items()},
        n_fragments=1,
    )
    cfg = L.LearnerConfig(
        H=2,
        tau=1,
        fold_on_install=True,
        anchor_windows=True,
        install_foreach=install_foreach,
        fold_threads=0,
        state_device="cpu",
        csrda=CoupledSparseRDAConfig(),
        require_adapter=False,
    )

    class _DummyTransport:
        def start(self): pass
        def stop(self): pass
        def poll_records(self, *a, **k): return []

    learner = L.TrunkLearner(
        fragments=fragments,
        params=params,
        node_id=1,
        incarnation=1,
        is_owner=True,
        cfg=cfg,
        transport=_DummyTransport(),
        device="cpu",
    )
    return learner, params


def test_swap_installs_offloads_fold_cpu_work_and_is_bit_exact(monkeypatch):
    # Default must be MESH_TRUNK_ASYNC_FOLD=0 (sync) to stay <= 0.5 GiB extra RSS at p20.
    monkeypatch.delenv("MESH_TRUNK_ASYNC_FOLD", raising=False)
    learner_sync, params_sync = _make_trunk_learner(n_views=4, rows=256, cols=256, install_foreach=False)
    assert learner_sync._async_fold_enabled is False

    # Opt-in MESH_TRUNK_ASYNC_FOLD=1 offloads CPU fold with semaphore bounded to 1.
    monkeypatch.setenv("MESH_TRUNK_ASYNC_FOLD", "1")
    learner_async, params_async = _make_trunk_learner(n_views=4, rows=256, cols=256, install_foreach=False)
    assert learner_async._async_fold_enabled is True
    assert learner_async._fold_async_sem._value == 1

    torch.manual_seed(99)
    delta = {k: torch.randn_like(v) * 0.05 for k, v in params_sync.items()}
    with torch.no_grad():
        for k in params_sync:
            params_sync[k].add_(delta[k])
            params_async[k].add_(delta[k])

    slot_s = learner_sync._slots[0]
    slot_a = learner_async._slots[0]
    pub_next = slot_s.pub.clone() + 0.01

    # Sync reference via direct _fold_progress
    with slot_s.lock:
        learner_sync._fold_progress(slot_s)
    expected_e = slot_s.e.clone()
    expected_norm = learner_sync.metrics()["fold_norm_last"]

    # Stage an INSTALL_UPDATE on learner_async and inject a slow fold compute delay
    # to prove swap_installs() returns off the step thread before CPU fold finishes.
    staged = L._Ready(
        version=slot_a.version + 1,
        digest="a" * 64,
        pub_next=pub_next,
        kind=L.INSTALL_UPDATE,
        ready_at=time.monotonic(),
    )
    slot_a.ready = staged
    ready_item = L.InstallReady(
        fragment_id=0,
        version=staged.version,
        digest=staged.digest,
        kind=L.INSTALL_UPDATE,
        ready_at=staged.ready_at,
    )

    assert hasattr(learner_async, "_await_pending_fold"), "TrunkLearner must expose _await_pending_fold for off-thread fold"

    orig_finish = learner_async._finish_fold_cpu

    def slow_finish(*args, **kwargs):
        time.sleep(0.08)
        return orig_finish(*args, **kwargs)

    learner_async._finish_fold_cpu = slow_finish
    try:
        t0 = time.perf_counter()
        installed = learner_async.swap_installs([ready_item])
        swap_s = time.perf_counter() - t0
        assert len(installed) == 1
        assert swap_s < 0.05, f"swap_installs blocked on CPU fold ({swap_s:.4f}s >= 0.05s)"

        # metrics() / _await_pending_fold MUST join the background fold and produce bit-exact slot.e & norm!
        m = learner_async.metrics()
        assert m["fold_norm_last"] == expected_norm
        assert torch.equal(slot_a.e.view(torch.int32), expected_e.view(torch.int32))
    finally:
        learner_async.stop()


def test_permission_batches_three_checks_into_one_ipc_and_fails_closed():
    ops_called: list[str] = []
    state = {"reason": None, "revoke_id": None, "clock": {"revision": 1, "clock_seq": 1, "served": 65536}}

    class _FakeGate:
        def __init__(self):
            self.revoked = False
            self.fence = None

        def permission_reason(self):
            return state["reason"]

    from contextlib import nullcontext

    class _FakeLearner:
        def __init__(self):
            self.closed = False
            self.gate = _FakeGate()
            self._lock = threading.RLock()
            self._wire = SimpleNamespace(scope=lambda **kw: nullcontext())
            self._clock_source = lambda: dict(state["clock"])
            self.run_object = {"v": 2, "limits": {"rpc_query_deadline_ms": 5000, "rpc_submit_deadline_ms": 5000}}

        def _check(self):
            if self.gate.revoked or self.gate.fence is not None:
                raise DynError(D.REFUSED_AUTH, "fenced")

        def _read_clock(self, fn):
            return fn()

    learner = _FakeLearner()
    svc = object.__new__(SupervisorJoinService)
    svc.learner = learner
    svc.fleet = None
    svc.cpu_issued_ranges = None
    svc.member_table_env = None
    svc._read_budget_s = 5.0
    svc._submit_budget_s = 5.0
    svc._control_lock = threading.RLock()
    svc._issue_withdrawn = False
    svc._request_scope = SimpleNamespace(deadline=None, cancel=None)
    svc._permission = lambda: {"reason": state["reason"]}
    svc._fence = lambda: {
        "revoke_id": state["revoke_id"],
        "status": int(D.REFUSED_AUTH if state["revoke_id"] is not None else D.OK),
    }

    from mesh.wire import cbor as _cbor

    def fake_request(op, body, *, deadline=None):
        ops_called.append(op)
        reply = svc.request(op, body, deadline=deadline)
        # RankBridge encodes every supervisor reply with canonical CBOR (no None values allowed).
        if op == "PermissionCheck":
            return _cbor.decode(_cbor.encode(reply))
        return reply

    # Build a minimal RankDataProvider-like inputs object via the real bundle helper.
    inputs = SimpleNamespace(
        permission_source=lambda: fake_request("Permission", {})["reason"],
        fence_source=lambda: fake_request("Fence", {})["revoke_id"],
        clock_source=lambda: fake_request("Clock", {}),
    )
    RankDataProvider._attach_permission_bundle(
        inputs,
        call_fn=lambda op, body, dl: fake_request(op, body, deadline=dl),
        authorization_read=lambda obs: obs(time.monotonic() + 5.0),
    )

    # 1. Happy path: MUST use ONE 'PermissionCheck' RPC instead of 3 separate RPCs!
    ops_called.clear()
    clk = FP.permission(inputs)
    assert clk == state["clock"]
    assert ops_called == ["PermissionCheck"], f"expected 1 batched PermissionCheck RPC, got {ops_called}"

    # 2. Hold/withdraw MUST fail closed with REFUSED_STATE.
    state["reason"] = ("hold", "operator-hold")
    with pytest.raises(DynError) as exc:
        FP.permission(inputs)
    assert exc.value.status == D.REFUSED_STATE
    state["reason"] = None

    # 3. Fence MUST fail closed with REFUSED_AUTH.
    state["revoke_id"] = "ab" * 16
    with pytest.raises(DynError) as exc:
        FP.permission(inputs)
    assert exc.value.status == D.REFUSED_AUTH
    state["revoke_id"] = None

    # 4. If a test overrides inputs.fence_source, permission() MUST honor the override!
    inputs.fence_source = lambda: "cd" * 16
    with pytest.raises(DynError) as exc:
        FP.permission(inputs)
    assert exc.value.status == D.REFUSED_AUTH


def test_exec_post_guards_does_not_duplicate_window_check_before_record():
    from mesh.node_supervisor.benchmark import Progress

    check_progress_calls = 0
    record_calls = 0
    cur_tokens = [0]

    class _FakeWindow:
        def __init__(self):
            self.progress = Progress(0, 1)
            self.binding = None
            self.failed = False

        def check_progress(self):
            nonlocal check_progress_calls
            check_progress_calls += 1

        def check_boundary(self):
            self.check_progress()

        def record(self, actual_tokens, *, before, after, optimizer_committed):
            nonlocal record_calls
            record_calls += 1
            self.progress = after

        def abort(self):
            self.failed = True

    class _FakeBackend:
        def __init__(self):
            self.backend = SimpleNamespace(_phase_timer=None)
            self._steps = 0

        def health(self):
            return {"phase": "ready", "optimizer_steps": self._steps, "tainted": False, "fault": None}

        def progress(self):
            return Progress(cur_tokens[0], 10 + cur_tokens[0])

        def step(self):
            self._steps += 1
            cur_tokens[0] += 65536
            return SimpleNamespace(actual_tokens=65536, optimizer_applied=True, status="ready", batch_id=self._steps)

    ex = object.__new__(FP.NativeExecution)
    ex.spark = True
    ex._operations = threading.RLock()
    ex._lock = threading.RLock()
    ex._closed = threading.Event()
    ex._lt = None
    ex._asynchronous = None
    ex._productive = None
    ex._numerical = None
    ex._trunk_adapter = None
    ex._expert_adapter = None
    ex._checkpoint_hook = None
    ex._backend = _FakeBackend()
    ex.window = _FakeWindow()
    ex.inputs = SimpleNamespace(
        run_object={},
        permission_source=lambda: None,
        fence_source=lambda: None,
        clock_source=lambda: {"revision": 1, "clock_seq": 1, "served": 65536},
    )
    ex._require_mounts = lambda: None
    ex._report = lambda **kw: None

    res = ex.step()
    assert res.optimizer_applied is True
    assert check_progress_calls == 1, f"expected 1 check_progress (pre-guard only), got {check_progress_calls}"
    assert record_calls == 1, f"expected 1 window.record (post-guard), got {record_calls}"
