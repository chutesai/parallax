"""Tests for per-phase wall timers emitted in NATIVE_TRAIN_STEP."""
from __future__ import annotations

import io
import json
import time
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from mesh.runtime.step_phase_timer import PHASE_NAMES, StepPhaseTimer, cuda_sync_enabled


def test_phase_timer_sum_equals_step_s_and_all_keys_present():
    timer = StepPhaseTimer(cuda=False)
    timer.begin_step()

    for phase, sleep_s in (
        ("data_fetch", 0.002),
        ("forward", 0.003),
        ("backward", 0.004),
        ("optimizer", 0.002),
        ("trunk_offer_build", 0.001),
        ("trunk_poll_install", 0.001),
        ("fold", 0.001),
        ("journal_fsync", 0.001),
        ("expert_sync", 0.002),
        ("checkpoint", 0.001),
        ("logging", 0.001),
    ):
        t0 = timer.start()
        time.sleep(sleep_s)
        timer.stop(phase, t0)

    time.sleep(0.002)  # unmeasured work -> lands in "other"
    step_s, phase_s = timer.finish_step()

    assert set(phase_s.keys()) == set(PHASE_NAMES)
    assert all(v >= 0.0 for v in phase_s.values())
    assert abs(sum(phase_s.values()) - step_s) < 1e-6
    assert phase_s["forward"] >= 0.002
    assert phase_s["backward"] >= 0.003
    assert phase_s["other"] >= 0.001


def test_phase_timer_cuda_sync_default_off_and_env_switch_on(monkeypatch):
    monkeypatch.delenv("MESH_STEP_PHASE_CUDA_SYNC", raising=False)
    assert not cuda_sync_enabled()

    sync_calls = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: sync_calls.append(1))

    timer = StepPhaseTimer(cuda=True)
    timer.begin_step()
    t0 = timer.start(cuda=True)
    timer.stop("forward", t0, cuda=True)
    t1 = timer.start(cuda=True)
    timer.stop("backward", t1, cuda=True)
    timer.finish_step()
    assert sync_calls == [], "default mode must add zero CUDA synchronizations"

    monkeypatch.setenv("MESH_STEP_PHASE_CUDA_SYNC", "1")
    assert cuda_sync_enabled()
    timer.begin_step()
    t0 = timer.start(cuda=True)
    timer.stop("forward", t0, cuda=True)
    t1 = timer.start(cuda=False)
    timer.stop("data_fetch", t1, cuda=False)
    timer.finish_step()
    assert len(sync_calls) == 2, "CUDA phase must sync at start and stop when env switch is enabled"


def test_phase_timer_overhead_under_point_one_percent():
    timer = StepPhaseTimer(cuda=False)
    iterations = 1000
    t_all = time.perf_counter()
    for _ in range(iterations):
        timer.begin_step()
        for name in PHASE_NAMES[:-1]:
            t0 = timer.start(cuda=False)
            timer.stop(name, t0, cuda=False)
        timer.finish_step()
    elapsed = time.perf_counter() - t_all
    per_step_s = elapsed / iterations
    # Even against a 50ms CPU step, overhead must be well below 0.1% (<50us).
    assert per_step_s < 0.0001, f"timer overhead too high: {per_step_s*1e6:.2f} us/step"


def test_trunk_adapter_populates_phase_timer(tmp_path: Path):
    from mesh.runtime.coupled_sparse_rda import CoupledSparseRDAConfig
    from mesh.runtime.legacy_trunk_binding import SparkLegacyTrunkAdapter
    from mesh.runtime.trunk_syncer import learner as L

    torch.manual_seed(0)
    model = torch.nn.Sequential(
        torch.nn.Linear(16, 16, bias=False),
        torch.nn.Linear(16, 16, bias=False),
    )
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    bindings = SimpleNamespace(
        model=model,
        device="cpu",
        optimized_recipe=False,
        state_objects={"model": model, "trunk_optimizer": SimpleNamespace(optimizer=opt)},
        optimizer_step=lambda step, toks: None,
    )
    native = SimpleNamespace(backend=SimpleNamespace(bindings=bindings, require_optimizer_boundary=lambda: None))

    class _DummyTransport:
        def start(self):
            pass

        def stop(self):
            pass

        def poll_records(self, *a, **k):
            return []

    cfg = L.LearnerConfig(
        H=2,
        tau=1,
        fold_on_install=True,
        anchor_windows=True,
        poll_interval_s=0.01,
        state_device="cpu",
        csrda=CoupledSparseRDAConfig(),
        require_adapter=False,
    )
    journal_path = tmp_path / "trunk_install_journal.jsonl"
    adapter = SparkLegacyTrunkAdapter(
        native,
        node_id=1,
        incarnation=1,
        is_owner=True,
        cfg=cfg,
        transport=_DummyTransport(),
        n_fragments=2,
        run_id="0" * 32,
        router_family=False,
        dense_sensitive_sync=False,
        install_journal_path=journal_path,
    )
    try:
        # Mutate weights and stage a verified ready install for fragment 0
        with torch.no_grad():
            for p in model.parameters():
                p.add_(0.05)
        slot = adapter.learner._slots[0]
        pub_next = (torch.randn(slot.layout.numel) * 0.1).to(torch.bfloat16)
        with slot.lock:
            slot.window_base = {
                v.key: v.select(adapter.learner._aliases[0][v.name]).detach().clone()
                for v in slot.layout.views
            }
            slot.ready = L._Ready(
                pub_next=pub_next,
                version=1,
                digest=slot.layout.digest(pub_next),
                kind=L.INSTALL_UPDATE,
                ready_at=time.monotonic(),
            )

        timer = StepPhaseTimer(cuda=False)
        timer.begin_step()
        buf = io.StringIO()
        with redirect_stdout(buf):
            installed = adapter.after_optimizer_step(1, 128, phase_timer=timer)
        step_s, phase_s = timer.finish_step()

        assert len(installed) == 1
        assert set(phase_s.keys()) == set(PHASE_NAMES)
        assert abs(sum(phase_s.values()) - step_s) < 1e-6
        assert phase_s["trunk_offer_build"] > 0.0
        assert phase_s["trunk_poll_install"] > 0.0
        assert phase_s["fold"] > 0.0
        assert phase_s["journal_fsync"] > 0.0
        assert phase_s["logging"] > 0.0
        assert journal_path.is_file()
        assert "LEGACY_TRUNK_STEP " in buf.getvalue()
    finally:
        adapter.stop()


@pytest.mark.parametrize(
    "backend_mod_name",
    [
        "mesh.backends.spark_gb10.backend",
        "mesh.participant.backends.spark_native.backend",
    ],
)
def test_spark_backend_emits_phase_s_in_native_train_step(backend_mod_name: str):
    import importlib
    import numpy as np

    mod = importlib.import_module(backend_mod_name)
    from mesh.data.fleet_stream import CorpusIdentity, PRODUCTION_TOKENIZER, PRODUCTION_VOCAB, TokenBatch
    from mesh.runtime.fleet_formats.tensors import TensorSpec

    torch.manual_seed(42)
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

    def loss_sum(inputs, targets, mask, step):
        x = torch.nn.functional.one_hot(inputs.long(), num_classes=8).float()
        logits = model(x)
        return torch.nn.functional.cross_entropy(logits.reshape(-1, 4), targets.reshape(-1).long(), reduction="sum")

    def optimizer_step(step, actual_tokens):
        opt.step()

    bindings = mod.LearnerBindings(
        model=model,
        state_objects={"model": model, "optimizer": opt},
        restore_order=("model", "optimizer"),
        zero_grad=lambda: opt.zero_grad(set_to_none=True),
        loss_sum=loss_sum,
        optimizer_step=optimizer_step,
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
    from mesh.wire import ids

    authority = mod.CheckpointAuthority(digest=ids.sha256(raw), context=context, model_specs=specs)
    backend = mod.SparkBackend.from_checkpoint(
        bindings,
        raw,
        authority=authority,
        stream=_OneShotStream(),
        identity=identity,
        permission=lambda: None,
    )

    buf = io.StringIO()
    with redirect_stdout(buf):
        res = backend.step()
    assert res.optimizer_applied is True
    lines = [ln for ln in buf.getvalue().splitlines() if ln.startswith("NATIVE_TRAIN_STEP ")]
    assert len(lines) == 1
    rec = json.loads(lines[0].split("NATIVE_TRAIN_STEP ", 1)[1])
    assert "phase_s" in rec
    phase_s = rec["phase_s"]
    assert set(phase_s.keys()) == set(PHASE_NAMES)
    assert all(v >= 0.0 for v in phase_s.values())
    assert abs(sum(phase_s.values()) - rec["step_s"]) < 1e-6
    assert phase_s["data_fetch"] >= 0.0
    assert phase_s["forward"] > 0.0
    assert phase_s["backward"] > 0.0
    assert phase_s["optimizer"] > 0.0
