"""Failing-first tests for Deliverable 2: splitting `other` into named sub-timers."""
from __future__ import annotations

import io
import json
import time
from contextlib import redirect_stdout
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from mesh.runtime.step_phase_timer import PHASE_NAMES, StepPhaseTimer


REQUIRED_OTHER_SUBTIMERS = (
    "host_turn_rpc",
    "exec_pre_guards",
    "permission_check",
    "mem_reclaim",
    "exec_post_guards",
    "exec_publish",
)


def test_phase_names_include_other_subtimers():
    for name in REQUIRED_OTHER_SUBTIMERS:
        assert name in PHASE_NAMES, f"missing sub-timer {name!r} in PHASE_NAMES"
    assert PHASE_NAMES[-1] == "other"


@pytest.mark.parametrize(
    "backend_mod_name",
    [
        "mesh.backends.spark_gb10.backend",
        "mesh.participant.backends.spark_native.backend",
    ],
)
def test_spark_backend_times_permission_check_out_of_other(backend_mod_name: str):
    import importlib
    from mesh.data.fleet_stream import CorpusIdentity, PRODUCTION_TOKENIZER, PRODUCTION_VOCAB, TokenBatch
    from mesh.runtime.fleet_formats.tensors import TensorSpec
    from mesh.wire import ids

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
    row_in = np.array([[1, 2, 3, 4]], dtype=np.int32)
    row_tg = np.array([[2, 3, 0, 1]], dtype=np.int32)
    row_mk = np.array([[1, 1, 1, 1]], dtype=np.bool_)

    class _OneShotStream:
        def __init__(self):
            self._n = 0
            self._progress = {}
            self.client = SimpleNamespace(state={"pending": []})

        def pull(self):
            self._n += 1
            return TokenBatch(
                batch_id=self._n,
                inputs=row_in.tobytes(),
                targets=row_tg.tobytes(),
                mask=row_mk.tobytes(),
                rows=1,
                seq_len=4,
                input_tokens=4,
                actual_tokens=4,
                slot_capacity=4,
                parts=(),
                tokenizer=identity.tokenizer,
                vocab=identity.vocab,
            )

        def note_trained(self, batch):
            return None

        def stop(self, fence, reason="drained"):
            return None

        def retry_completions(self):
            return []

    def _loss_sum(inp, tgt, msk, step):
        x = torch.nn.functional.one_hot(inp.long(), num_classes=8).float()
        logits = model(x)
        return torch.nn.functional.cross_entropy(logits.reshape(-1, 4), tgt.reshape(-1).long(), reduction="sum")

    def _opt_step(step, toks):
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

    perm_calls = 0

    def slow_permission():
        nonlocal perm_calls
        perm_calls += 1
        time.sleep(0.005)

    backend = mod.SparkBackend.from_checkpoint(
        bindings,
        raw,
        authority=authority,
        stream=_OneShotStream(),
        identity=identity,
        permission=slow_permission,
    )
    importlib.import_module("mesh.runtime.fleet_native_faa_samples")
    if backend_mod_name == "mesh.backends.spark_gb10.backend":
        importlib.import_module("mesh.backends.spark_gb10.faa_samples")
    buf = io.StringIO()
    with redirect_stdout(buf):
        res = backend.step()
    assert res.optimizer_applied is True
    assert perm_calls >= 3
    lines = [l for l in buf.getvalue().splitlines() if l.startswith("NATIVE_TRAIN_STEP ")]
    assert len(lines) == 1
    rec = json.loads(lines[0].split("NATIVE_TRAIN_STEP ", 1)[1])
    phase_s = rec["phase_s"]
    assert phase_s.get("permission_check", 0.0) >= 0.015, f"permission_check not timed: {phase_s}"
    assert phase_s["other"] < 0.015, f"permission_check leaked into other: {phase_s}"
    assert abs(sum(phase_s.values()) - rec["step_s"]) < 1e-6


def test_step_phase_timer_overhead_with_subtimers_stays_under_point_one_percent():
    timer = StepPhaseTimer(cuda=False)
    iterations = 1000
    t0 = time.perf_counter()
    for _ in range(iterations):
        timer.begin_step()
        for name in PHASE_NAMES[:-1]:
            ts = timer.start()
            timer.stop(name, ts)
        timer.finish_step()
    per_step_s = (time.perf_counter() - t0) / iterations
    assert per_step_s < 0.0001, f"timer overhead too high: {per_step_s*1e6:.2f} us/step"
