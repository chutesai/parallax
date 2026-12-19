"""Tests for S39 Item 1 (H1): sticky fatal fold errors across all four dependent
step points and FOLD_GATHER_FALLBACK logging/counter on batched gather exception.

Verifies by injection:
1. Mid-fold failure on the async fold worker is sticky (never consumed by the
   first joiner, never downgraded by background _run_loop workers or checkpoint
   hooks) and raises FoldError on the step thread at every dependent point:
   (a) before the next optimizer update reads the folded state
       (NativeExecution.step, LegacyTrunkAdapter.rewarm_scale, on_step_completed)
   (b) before any trunk install (swap_installs on another fragment)
   (c) before any checkpoint captures it (trunk_checkpoint.snapshot AND the
       checkpoint hook / NativeExecution checkpoint path — no checkpoint is
       ever written or promoted over a half-folded state)
   (d) before any journal record (_record_install_journal / swap_ready_installs)
2. In 7aa527197's batched gather (_fold_progress), an exception in
   _gather_current_native emits ONE log line ``FOLD_GATHER_FALLBACK reason=...``,
   bumps ``fold_gather_fallbacks``, and completes bit-identically via fallback.
"""
from __future__ import annotations

import logging
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest
import torch

from mesh.node_supervisor.benchmark import Progress
from mesh.runtime import fleet_provider as FP
from mesh.runtime.async_checkpoint import AsyncLocalCheckpointWriter
from mesh.runtime.coupled_sparse_rda import CoupledSparseRDAConfig, assign_balanced_tensor_views
from mesh.runtime.legacy_trunk_binding import LegacyTrunkAdapter
from mesh.runtime.trunk_syncer import checkpoint as trunk_ckpt
from mesh.runtime.trunk_syncer import learner as L


def _make_two_fragment_learner(*, async_fold: bool = True):
    torch.manual_seed(3901)
    params = {
        f"layer.{i}.weight": torch.randn(32, 32, dtype=torch.bfloat16)
        for i in range(8)
    }
    fragments = assign_balanced_tensor_views(
        {k: tuple(v.shape) for k, v in params.items()},
        n_fragments=2,
    )
    cfg = L.LearnerConfig(
        H=2,
        tau=1,
        fold_on_install=True,
        anchor_windows=True,
        install_foreach=False,
        fold_threads=0,
        state_device="cpu",
        csrda=CoupledSparseRDAConfig(),
        require_adapter=False,
    )

    class _DummyTransport:
        run_id = "s39-fold-test"

        def start(self):
            pass

        def stop(self):
            pass

        def poll_records(self, *a, **k):
            return []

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
    learner._async_fold_enabled = async_fold
    return learner, params


def _stage_install(learner: L.TrunkLearner, fid: int, delta_val: float = 0.05) -> L.InstallReady:
    slot = learner._slots[fid]
    pub_next = slot.pub.clone() + delta_val
    staged = L._Ready(
        version=slot.version + 1,
        digest=f"{fid:064x}",
        pub_next=pub_next,
        kind=L.INSTALL_UPDATE,
        ready_at=time.monotonic(),
    )
    slot.ready = staged
    return L.InstallReady(
        fragment_id=fid,
        version=staged.version,
        digest=staged.digest,
        kind=L.INSTALL_UPDATE,
        ready_at=staged.ready_at,
    )


def _inject_mid_fold_failure(learner: L.TrunkLearner, slot_idx: int = 0, *, delay_s: float = 0.0):
    """Trigger an async fold on ``slot_idx`` that partially folds 2 views then raises."""
    with torch.no_grad():
        for p in learner._progress.values():
            p.add_(0.02)
    item = _stage_install(learner, slot_idx)
    orig_finish = learner._finish_fold_cpu
    fail_done = threading.Event()

    def _failing_finish(slot, **kwargs):
        if delay_s > 0:
            time.sleep(delay_s)
        # Partially fold half the views into slot.e, then crash (simulating OOM/RuntimeError)
        try:
            e_named = slot.layout.named(slot.e)
            for v in slot.layout.views[: max(1, len(slot.layout.views) // 2)]:
                e_named[v.key].add_(1.0)
            raise RuntimeError("injected_mid_fold_oom")
        except Exception as exc:
            err = learner._record_fold_error(slot, exc)
            fail_done.set()
            raise err from exc
        finally:
            if kwargs.get("release_sem"):
                learner._fold_async_sem.release()

    learner._finish_fold_cpu = _failing_finish
    installed = learner.swap_installs([item])
    learner._finish_fold_cpu = orig_finish
    return installed, fail_done


def _make_minimal_adapter(learner: L.TrunkLearner, journal_path: Path | None = None) -> LegacyTrunkAdapter:
    class _TestAdapter(LegacyTrunkAdapter):
        def _verified_live_digests_batch(self, installed):
            return [str(it.digest) for it in installed]

    return _TestAdapter(
        learner=learner,
        transport=learner.transport,
        run_id="s39-fold-test",
        run_epoch=1,
        owns_transport=False,
        install_journal_path=journal_path,
    )


def test_fold_error_sticky_after_background_worker_join_and_raises_before_optimizer_update():
    """Point 1: even if a background _run_loop consumer joins the failed fold first,
    worker_exceptions is NOT bumped, the error stays sticky, and the step thread
    raises FoldError before the next optimizer update reads folded state."""
    learner, _params = _make_two_fragment_learner(async_fold=True)
    try:
        installed, fail_done = _inject_mid_fold_failure(learner, slot_idx=0)
        assert len(installed) == 1
        assert fail_done.wait(timeout=5.0)

        # Simulate a background worker joining slot 0 FIRST via _run_loop.
        stop_ev = threading.Event()

        def _bg_consumer() -> bool:
            with learner._slots[0].lock:
                learner._await_pending_fold(learner._slots[0])
            return False

        learner._run_loop(stop_ev, _bg_consumer)
        assert stop_ev.is_set(), "background _run_loop must stop on fatal FoldError"
        assert learner._m.get("worker_exceptions", 0) == 0, "FoldError must NOT be downgraded to worker_exceptions"
        assert learner._m.get("folds", 0) == 0
        assert learner._m["fold_errors"] == 1
        assert learner._slots[0].pending_fold is not None, "pending_fold must not be cleared on failure"

        adapter = _make_minimal_adapter(learner)

        # (1a) NativeExecution.step() must raise FoldError BEFORE calling backend.step()!
        backend_step_calls = 0

        class _FakeWindow:
            progress = Progress(0, 1)
            binding = None

            def check_progress(self):
                pass

            def abort(self):
                pass

        class _FakeBackend:
            backend = SimpleNamespace(_phase_timer=None)

            def health(self):
                return {"phase": "ready", "optimizer_steps": 0, "tainted": False, "fault": None}

            def progress(self):
                return Progress(0, 1)

            def step(self):
                nonlocal backend_step_calls
                backend_step_calls += 1
                raise AssertionError("backend.step() must never run after a fold failure")

        ex = object.__new__(FP.NativeExecution)
        ex.spark = True
        ex._operations = threading.RLock()
        ex._lock = threading.RLock()
        ex._closed = threading.Event()
        ex._lt = None
        ex._asynchronous = None
        ex._productive = None
        ex._numerical = None
        ex._trunk_adapter = adapter
        ex._expert_adapter = None
        ex._checkpoint_hook = None
        ex._backend = _FakeBackend()
        ex.window = _FakeWindow()
        ex.inputs = SimpleNamespace(
            run_object={},
            permission_source=lambda: None,
            fence_source=lambda: None,
            clock_source=lambda: {"revision": 1, "clock_seq": 1, "served": 0},
        )
        ex._require_mounts = lambda: None
        ex._report = lambda **kw: None

        with pytest.raises(L.FoldError, match="injected_mid_fold_oom"):
            ex.step()
        assert backend_step_calls == 0

        # (1b) rewarm_scale (called by optimizer_step right before weight mutation) must raise!
        with pytest.raises(L.FoldError, match="injected_mid_fold_oom"):
            adapter.rewarm_scale(1)

        # (1c) on_step_completed must raise!
        with pytest.raises(L.FoldError, match="injected_mid_fold_oom"):
            learner.on_step_completed(1, 1024)
    finally:
        learner.stop()


def test_fold_error_raises_before_any_subsequent_trunk_install():
    """Point 2: after slot 0's fold fails (and even after another thread joins it),
    swap_installs for slot 1 raises FoldError BEFORE touching slot 1."""
    learner, params = _make_two_fragment_learner(async_fold=True)
    try:
        _installed, fail_done = _inject_mid_fold_failure(learner, slot_idx=0)
        assert fail_done.wait(timeout=5.0)

        # First consumer joins and observes the error.
        with pytest.raises(L.FoldError):
            with learner._slots[0].lock:
                learner._await_pending_fold(learner._slots[0])

        # Stage an install on a DIFFERENT slot (slot 1) and record its pre-install state.
        slot1 = learner._slots[1]
        v1_before = slot1.version
        weights_before = {k: v.clone() for k, v in params.items()}
        item1 = _stage_install(learner, 1, delta_val=0.25)

        with pytest.raises(L.FoldError, match="injected_mid_fold_oom"):
            learner.swap_installs([item1])

        assert slot1.version == v1_before, "slot 1 version must not advance after fold error"
        assert slot1.ready is not None, "slot 1 staged install must remain untouched"
        for k, before_t in weights_before.items():
            assert torch.equal(params[k], before_t), f"param {k} must not be overwritten after fold error"
    finally:
        learner.stop()


def test_fold_error_blocks_checkpoint_capture_and_propagates_through_hook(tmp_path: Path):
    """Point 3: checkpoint.snapshot() AND the checkpoint hook / NativeExecution path
    refuse to capture a half-folded state, write NO promoted checkpoint, and raise
    FoldError on the step thread (never downgraded to a checkpoint alert)."""
    learner, _params = _make_two_fragment_learner(async_fold=True)
    ckpt_root = tmp_path / "ckpts"
    writer = AsyncLocalCheckpointWriter(root_dir=ckpt_root, min_free_bytes=0, keep_count=2)
    try:
        _installed, fail_done = _inject_mid_fold_failure(learner, slot_idx=0)
        assert fail_done.wait(timeout=5.0)

        # (3a) Direct trunk_ckpt.snapshot() refuses half-folded state.
        with pytest.raises(L.FoldError, match="injected_mid_fold_oom"):
            trunk_ckpt.snapshot(learner)

        # (3b) Simulate the exact fleet_native_export.py checkpoint hook + NativeExecution.step catch.
        adapter = _make_minimal_adapter(learner)

        def _hook_like_export(step: int, tokens: int) -> None:
            if not writer.begin(step=step, tokens=tokens):
                return
            try:
                # Even if check_fold_health before begin were skipped and failure surfaced
                # inside snapshot_state(), fatal_protocol must abort AND re-raise.
                _ = adapter.snapshot_state()
                raise AssertionError("snapshot_state() must raise FoldError")
            except Exception as exc:
                writer.abort(f"capture_error:{type(exc).__name__}:{exc}")
                if getattr(exc, "fatal_protocol", False):
                    raise

        # NativeExecution.step's checkpoint hook catch must ALSO re-raise fatal_protocol!
        ex = object.__new__(FP.NativeExecution)
        ex.spark = True
        ex._operations = threading.RLock()
        ex._lock = threading.RLock()
        ex._closed = threading.Event()
        ex._lt = None
        ex._asynchronous = None
        ex._productive = None
        ex._numerical = None
        ex._trunk_adapter = None  # let step reach the checkpoint hook directly to test hook propagation
        ex._expert_adapter = None
        ex._checkpoint_hook = _hook_like_export

        class _FakeWindow:
            progress = Progress(0, 1)
            binding = None

            def check_progress(self):
                pass

            def record(self, *a, **kw):
                self.progress = kw["after"]

            def abort(self):
                pass

        class _FakeBackend:
            backend = SimpleNamespace(_phase_timer=None)
            _steps = 0

            def health(self):
                return {"phase": "ready", "optimizer_steps": self._steps, "tainted": False, "fault": None}

            def progress(self):
                return Progress(self._steps * 64, 1 + self._steps * 64)

            def step(self):
                self._steps += 1
                return SimpleNamespace(actual_tokens=64, optimizer_applied=True, status="ready", batch_id=1)

        ex._backend = _FakeBackend()
        ex.window = _FakeWindow()
        ex.inputs = SimpleNamespace(
            run_object={},
            permission_source=lambda: None,
            fence_source=lambda: None,
            clock_source=lambda: {"revision": 1, "clock_seq": 1, "served": 0},
        )
        ex._require_mounts = lambda: None
        ex._report = lambda **kw: None

        with pytest.raises(L.FoldError, match="injected_mid_fold_oom"):
            ex.step()

        writer.close()
        assert not (ckpt_root / "latest.json").exists(), "half-folded checkpoint must NEVER be promoted"
        assert list(ckpt_root.glob("step_*")) == [], "aborted half-folded checkpoint dir must be cleaned up"
    finally:
        writer.close()
        learner.stop()


def test_fold_error_raises_before_any_journal_record(tmp_path: Path):
    """Point 4: _record_install_journal raises FoldError BEFORE writing to
    install_history or trunk_install_journal.jsonl — both when already failed
    and when an in-flight async fold fails during journal_verify."""
    learner, _params = _make_two_fragment_learner(async_fold=True)
    journal_path = tmp_path / "trunk_install_journal.jsonl"
    try:
        adapter = _make_minimal_adapter(learner, journal_path=journal_path)
        # Inject an async fold that fails 20ms after swap_installs returns (while journal runs).
        installed, _fail_done = _inject_mid_fold_failure(learner, slot_idx=0, delay_s=0.02)
        assert len(installed) == 1

        with pytest.raises(L.FoldError, match="injected_mid_fold_oom"):
            adapter._record_install_journal(step=1, installed=installed)

        assert list(adapter.install_history) == [], "no in-memory journal record may be written on fold failure"
        assert not journal_path.exists(), "no on-disk journal record may be written on fold failure"
    finally:
        learner.stop()


def test_batched_gather_fallback_logs_one_line_and_bumps_counter(caplog, capsys):
    """In 7aa527197's batched gather (_fold_progress), an exception in
    _gather_current_native must emit ONE line ``FOLD_GATHER_FALLBACK reason=...``,
    bump ``fold_gather_fallbacks``, and still produce bit-identical slot.e."""
    learner, params = _make_two_fragment_learner(async_fold=False)
    learner_ref, params_ref = _make_two_fragment_learner(async_fold=False)
    try:
        torch.manual_seed(3909)
        with torch.no_grad():
            for k in params:
                d = torch.randn_like(params[k]) * 0.05
                params[k].add_(d)
                params_ref[k].add_(d)

        slot = learner._slots[0]
        slot_ref = learner_ref._slots[0]
        with slot_ref.lock:
            learner_ref._fold_progress(slot_ref)
        expected_e = slot_ref.e.clone()
        expected_norm = learner_ref.metrics()["fold_norm_last"]

        assert learner.metrics()["fold_gather_fallbacks"] == 0
        caplog.set_level(logging.WARNING, logger=L.logger.name)
        capsys.readouterr()

        with mock.patch.object(learner, "_needs_cross_device_gather", return_value=True), \
             mock.patch.object(learner, "_gather_current_native", side_effect=RuntimeError("cuda_stage_boom")):
            with slot.lock:
                learner._fold_progress(slot)

        assert learner.metrics()["fold_gather_fallbacks"] == 1
        assert torch.equal(slot.e.view(torch.int32), expected_e.view(torch.int32))
        assert learner.metrics()["fold_norm_last"] == expected_norm

        out = capsys.readouterr().out
        fallback_lines = [ln for ln in out.splitlines() if "FOLD_GATHER_FALLBACK" in ln]
        assert len(fallback_lines) == 1, f"expected exactly 1 FOLD_GATHER_FALLBACK stdout line, got {fallback_lines!r}"
        assert "reason=RuntimeError: cuda_stage_boom" in fallback_lines[0]
        log_matches = [r.getMessage() for r in caplog.records if "FOLD_GATHER_FALLBACK" in r.getMessage()]
        assert len(log_matches) == 1

        # Second fallback bumps counter to 2 without spamming additional log lines.
        with mock.patch.object(learner, "_needs_cross_device_gather", return_value=True), \
             mock.patch.object(learner, "_gather_current_native", side_effect=RuntimeError("cuda_stage_boom_2")):
            with slot.lock:
                learner._fold_progress(slot)

        assert learner.metrics()["fold_gather_fallbacks"] == 2
        out2 = capsys.readouterr().out
        assert "FOLD_GATHER_FALLBACK" not in out2
    finally:
        learner.stop()
        learner_ref.stop()
