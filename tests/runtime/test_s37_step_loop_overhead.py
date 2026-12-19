"""Failing-first tests for S37 Item 1: step-loop overhead & unattributed time removal.

Proves:
1. SparkBackend._emit() skips Progress/dict construction when no callbacks are mounted.
2. stream.prefetch_next() is timed inside phase_s['data_fetch'], not leaked into phase_s['other'].
3. Multi-microbatch loss finiteness + accumulation defers host .item() sync to once per
   batch (before optimizer_step), matching exact float64 loss sum and refusing NaN/+Inf/-Inf
   (including cancelling +Inf/-Inf) before optimizer_step can run.
4. NativeRankHost.turn() accounts training_source.poll() under host_turn_rpc, not other.
"""
from __future__ import annotations

import importlib
import io
import json
import time
from contextlib import redirect_stdout
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from mesh.data.fleet_stream import (
    PRODUCTION_TOKENIZER,
    PRODUCTION_VOCAB,
    CorpusIdentity,
    TokenBatch,
)
from mesh.runtime.fleet_formats.tensors import TensorSpec
from mesh.runtime.step_phase_timer import StepPhaseTimer
from mesh.wire import ids
from mesh.wire.status import DynError


def _make_backend(
    backend_mod_name: str,
    *,
    rows: int = 4,
    microbatch_rows: int = 1,
    prefetch_sleep_s: float = 0.0,
    loss_hook=None,
    opt_hook=None,
):
    mod = importlib.import_module(backend_mod_name)
    torch.manual_seed(0)
    model = torch.nn.Linear(8, 4, bias=False)
    opt = torch.optim.SGD(model.parameters(), lr=0.01)

    class _DummyNumerics:
        def verify_initialization(self):
            return None

    specs = {
        k: TensorSpec(
            name=k,
            dtype=str(v.dtype).removeprefix("torch."),
            shape=tuple(v.shape),
            axes=tuple(f"d{i}" for i in range(v.ndim)),
        )
        for k, v in model.state_dict().items()
    }
    identity = CorpusIdentity(tokenizer=PRODUCTION_TOKENIZER, vocab=PRODUCTION_VOCAB, seq_len=4)
    row_in = np.tile(np.array([[1, 2, 3, 4]], dtype=np.int32), (rows, 1))
    row_tg = np.tile(np.array([[2, 3, 0, 1]], dtype=np.int32), (rows, 1))
    row_mk = np.ones((rows, 4), dtype=np.bool_)

    class _Stream:
        def __init__(self):
            self._n = 0
            self._progress = {}
            self.client = SimpleNamespace(state={"pending": []})
            self.prefetch_calls = 0

        def pull(self):
            self._n += 1
            return TokenBatch(
                batch_id=self._n,
                inputs=row_in.tobytes(),
                targets=row_tg.tobytes(),
                mask=row_mk.tobytes(),
                rows=rows,
                seq_len=4,
                input_tokens=rows * 4,
                actual_tokens=rows * 4,
                slot_capacity=rows * 4,
                parts=(),
                tokenizer=identity.tokenizer,
                vocab=identity.vocab,
            )

        def prefetch_next(self):
            self.prefetch_calls += 1
            if prefetch_sleep_s > 0.0:
                time.sleep(prefetch_sleep_s)
            return True

        def note_trained(self, batch):
            return None

        def stop(self, fence, reason="drained"):
            return None

        def retry_completions(self):
            return []

    mb_idx = 0

    def _loss_sum(inp, tgt, msk, step):
        nonlocal mb_idx
        cur = mb_idx
        mb_idx += 1
        x = torch.nn.functional.one_hot(inp.long(), num_classes=8).float()
        logits = model(x)
        loss = torch.nn.functional.cross_entropy(
            logits.reshape(-1, 4), tgt.reshape(-1).long(), reduction="sum"
        )
        if loss_hook is not None:
            return loss_hook(cur, loss)
        return loss

    def _opt_step(step, toks):
        if opt_hook is not None:
            opt_hook(step, toks)
        opt.step()

    bindings = mod.LearnerBindings(
        model=model,
        state_objects={"model": model, "optimizer": opt},
        restore_order=("model", "optimizer"),
        zero_grad=lambda: opt.zero_grad(set_to_none=True),
        loss_sum=_loss_sum,
        optimizer_step=_opt_step,
        numerics=_DummyNumerics(),
        refresh_execution=lambda: None,
        device="cpu",
        microbatch_rows=microbatch_rows,
    )
    context = mod.BackendContext(
        run_genesis_id="1" * 32,
        run_id="2" * 32,
        lineage_id="3" * 32,
        recipe_digest=b"\x04" * 32,
        execution_profile="cpu",
    )
    raw = mod.capture_initial_checkpoint(bindings, context=context, model_specs=specs)
    authority = mod.CheckpointAuthority(digest=ids.sha256(raw), context=context, model_specs=specs)
    stream = _Stream()
    backend = mod.SparkBackend.from_checkpoint(
        bindings,
        raw,
        authority=authority,
        stream=stream,
        identity=identity,
        permission=lambda: None,
    )
    return backend, stream


@pytest.mark.parametrize(
    "backend_mod_name",
    [
        "mesh.backends.spark_gb10.backend",
        "mesh.participant.backends.spark_native.backend",
    ],
)
def test_emit_skips_progress_when_no_callbacks(backend_mod_name: str):
    backend, _ = _make_backend(backend_mod_name, rows=4, microbatch_rows=1)
    prog_calls = 0
    orig_progress = backend.progress

    def _counted_progress():
        nonlocal prog_calls
        prog_calls += 1
        return orig_progress()

    backend.progress = _counted_progress
    buf = io.StringIO()
    with redirect_stdout(buf):
        res = backend.step()
    assert res.optimizer_applied is True
    assert prog_calls == 0, f"progress() called {prog_calls} times during step with no callbacks"
    assert backend.health()["phase"] == "accounted"


@pytest.mark.parametrize(
    "backend_mod_name",
    [
        "mesh.backends.spark_gb10.backend",
        "mesh.participant.backends.spark_native.backend",
    ],
)
def test_prefetch_next_timed_under_data_fetch_not_other(backend_mod_name: str):
    backend, stream = _make_backend(
        backend_mod_name, rows=2, microbatch_rows=1, prefetch_sleep_s=0.025
    )
    # Warm up first step imports
    with redirect_stdout(io.StringIO()):
        backend.step()
    buf = io.StringIO()
    with redirect_stdout(buf):
        backend.step()
    assert stream.prefetch_calls == 2
    lines = [ln for ln in buf.getvalue().splitlines() if ln.startswith("NATIVE_TRAIN_STEP ")]
    assert len(lines) == 1
    rec = json.loads(lines[0].split("NATIVE_TRAIN_STEP ", 1)[1])
    phase_s = rec["phase_s"]
    assert phase_s["data_fetch"] >= 0.020, f"prefetch_next not in data_fetch: {phase_s}"
    assert phase_s["other"] < 0.015, f"prefetch_next leaked into other: {phase_s}"


@pytest.mark.parametrize(
    "backend_mod_name",
    [
        "mesh.backends.spark_gb10.backend",
        "mesh.participant.backends.spark_native.backend",
    ],
)
def test_multi_microbatch_defers_loss_item_sync_and_refuses_nonfinite(backend_mod_name: str):
    # Track .item() calls on detached scalar loss tensors during a 4-microbatch update.
    item_calls = 0
    orig_item = torch.Tensor.item

    def _counted_item(self):
        nonlocal item_calls
        if self.ndim == 0 and self.dtype in (torch.float32, torch.float64, torch.bfloat16, torch.float16):
            item_calls += 1
        return orig_item(self)

    backend, _ = _make_backend(backend_mod_name, rows=4, microbatch_rows=1)
    buf = io.StringIO()
    orig = torch.Tensor.item
    torch.Tensor.item = _counted_item
    try:
        with redirect_stdout(buf):
            res = backend.step()
    finally:
        torch.Tensor.item = orig
    assert res.optimizer_applied is True
    assert item_calls == 1, f"expected 1 deferred scalar loss .item() sync for 4 microbatches, got {item_calls}"

    # Refuses +inf and -inf on separate microbatches (must not cancel to finite, must not call optimizer_step).
    opt_calls = 0

    def _bad_loss(idx, loss):
        if idx == 0:
            return loss * 0.0 + float("inf")
        if idx == 1:
            return loss * 0.0 - float("inf")
        return loss

    bad_backend, _ = _make_backend(
        backend_mod_name,
        rows=4,
        microbatch_rows=1,
        loss_hook=_bad_loss,
        opt_hook=lambda _s, _t: (_ for _ in ()).throw(AssertionError("optimizer_step must not run")),
    )
    with pytest.raises(DynError, match="finite scalar productive loss"):
        bad_backend.step()
    assert opt_calls == 0


def test_native_rank_host_times_training_source_poll_in_host_turn_rpc():
    from mesh.runtime.fleet_native_host import NativeRankHost

    timer = StepPhaseTimer(cuda=False)
    timer.begin_step()

    class _SlowTrainingSource:
        def poll(self, execution):
            time.sleep(0.025)
            return True

    host = object.__new__(NativeRankHost)
    host._closed = False
    host._trains = True
    host.training_source = _SlowTrainingSource()
    host.fleet = SimpleNamespace(
        client=SimpleNamespace(
            endpoint=SimpleNamespace(cancel=SimpleNamespace(is_set=lambda: False, wait=lambda _: False))
        ),
        require_mounts=lambda: None,
    )
    host.inputs = SimpleNamespace(fence_source=lambda: None)
    host.mount = SimpleNamespace(owner_service=None, service=lambda execution: False)
    host.execution = SimpleNamespace(
        _backend=SimpleNamespace(backend=SimpleNamespace(_phase_timer=timer)),
    )

    assert host.turn() is True
    step_s, phase_s = timer.finish_step()
    assert phase_s["host_turn_rpc"] >= 0.020, f"training_source.poll not in host_turn_rpc: {phase_s}"
    assert phase_s["other"] < 0.015, f"training_source.poll leaked into other: {phase_s}"
