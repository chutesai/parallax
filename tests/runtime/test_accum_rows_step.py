"""Failing-first tests for Deliverable 1: --accum-rows gradient accumulation in the fleet learner."""
from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
import struct

import pytest
import torch
import torch.nn as nn

from mesh.backends.spark_gb10.backend import (
    CheckpointAuthority,
    LearnerBindings,
    SparkBackend,
    capture_initial_checkpoint,
)
from mesh.backends.spark_gb10.recipes import SPARK_DEFAULT_RECIPE
from mesh.data.fleet_stream import (
    CorpusIdentity,
    FleetStream,
    PRODUCTION_TOKENIZER,
    PRODUCTION_VOCAB,
    TokenBatch,
)
from mesh.runtime.fleet_formats import tensors as F
from mesh.runtime.fleet_formats.spark_checkpoint import BackendContext
from mesh.runtime.step_phase_timer import PHASE_NAMES
from mesh.wire import ids


class _TinyModel(nn.Module):
    def __init__(self, vocab: int = 32, dim: int = 16, *, tie_weights: bool = False):
        super().__init__()
        self.embed = nn.Embedding(vocab, dim)
        self.hidden = nn.Linear(dim, dim, bias=False)
        self.proj = nn.Linear(dim, vocab, bias=False)
        if tie_weights:
            self.proj.weight = self.embed.weight

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(torch.tanh(self.hidden(self.embed(x))))


class _CpuCompactEmbedBank:
    """CPU mirror of ``CompactGradient`` enforcing exact per-row capacity & commit semantics."""

    def __init__(self, weight: torch.Tensor):
        self.weight = weight
        self.bank: torch.Tensor | None = None
        self.capacity = 0
        self.max_capacity_seen = 0
        self.begin_calls = 0
        self.commit_calls = 0

    def begin(self, capacity: int) -> None:
        self.capacity = int(capacity)
        self.max_capacity_seen = max(self.max_capacity_seen, self.capacity)
        self.begin_calls += 1
        self.bank = torch.zeros_like(self.weight, dtype=torch.float32)

    def add(self, grad: torch.Tensor) -> None:
        assert self.bank is not None
        self.bank.add_(grad.float())

    def commit(self, destination: torch.Tensor) -> None:
        assert self.bank is not None
        destination.add_(self.bank)
        self.bank = None
        self.commit_calls += 1


class _DummyNumerics:
    def verify_initialization(self) -> None:
        pass


class _StubStream:
    def __init__(self, batches: list[TokenBatch], origins: list[list[dict]]):
        self._batches = list(batches)
        self._origins = list(origins)
        self._idx = 0
        self.trained: list[TokenBatch] = []
        self._progress: dict = {}
        self.client = type("Client", (), {"state": {"pending": []}})()
        self._input_batch = None
        self.source_retry_total = 0

    def pull(self) -> TokenBatch | None:
        if self._idx >= len(self._batches):
            return None
        b = self._batches[self._idx]
        self._input_batch = (b, tuple(self._origins[self._idx]))
        self._idx += 1
        return b

    def note_trained(self, batch: TokenBatch) -> None:
        self.trained.append(batch)

    def stop(self, fence_id: str, *, reason: str) -> dict:
        return {"reason": reason, "fence_id": fence_id}

    def retry_completions(self) -> list:
        return []


def _make_token_batch(
    batch_id: int,
    rows: list[tuple[list[int], list[int], list[int]]],
    *,
    vocab: int = PRODUCTION_VOCAB,
) -> TokenBatch:
    seq = len(rows[0][0])
    count = len(rows)
    ins = bytearray(count * seq * 4)
    tgt = bytearray(count * seq * 4)
    msk = bytearray(count * seq)
    actual = 0
    for r_idx, (x_row, y_row, m_row) in enumerate(rows):
        for i in range(seq):
            at = r_idx * seq + i
            struct.pack_into("<I", ins, at * 4, x_row[i])
            struct.pack_into("<I", tgt, at * 4, y_row[i])
            msk[at] = m_row[i]
            actual += m_row[i]
    return TokenBatch(
        batch_id=batch_id,
        inputs=bytes(ins),
        targets=bytes(tgt),
        mask=bytes(msk),
        rows=count,
        seq_len=seq,
        input_tokens=count * seq,
        actual_tokens=actual,
        slot_capacity=count * seq,
        parts=(("00" * 16, batch_id - 1, count * seq, count),),
        tokenizer=PRODUCTION_TOKENIZER,
        vocab=vocab,
    )


def _build_backend(
    *,
    model: _TinyModel,
    stream: _StubStream,
    microbatch_rows: int,
    fail_on_sub_idx: int | None = None,
    identity: CorpusIdentity,
    use_adamw: bool = False,
    max_grad_norm: float | None = None,
    compact_bank: _CpuCompactEmbedBank | None = None,
    wrong_scale_multiplier: float = 1.0,
):
    opt: torch.optim.Optimizer = (
        torch.optim.AdamW(model.parameters(), lr=1e-2, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.01)
        if use_adamw
        else torch.optim.SGD(model.parameters(), lr=0.1)
    )
    events: dict[str, int] = {
        "zero_grad": 0,
        "loss_sum": 0,
        "finish_microbatch": 0,
        "after_backward": 0,
        "optimizer_step": 0,
    }
    seen_shapes: list[tuple[int, ...]] = []
    opt_tokens: list[int] = []
    pending_head_grad: list[torch.Tensor | None] = [None]
    captured_grads: dict[str, torch.Tensor] = {}

    def zero_grad() -> None:
        events["zero_grad"] += 1
        opt.zero_grad(set_to_none=True)
        pending_head_grad[0] = None
        if compact_bank is not None:
            compact_bank.bank = None

    def loss_sum(x: torch.Tensor, y: torch.Tensor, m: torch.Tensor, step: int) -> torch.Tensor:
        sub_call = events["loss_sum"]
        events["loss_sum"] += 1
        seen_shapes.append(tuple(x.shape))
        if fail_on_sub_idx is not None and sub_call == fail_on_sub_idx:
            raise RuntimeError("simulated mid-window kill")
        if compact_bank is not None:
            compact_bank.begin(int(x.shape[0] * x.shape[1]))
            if pending_head_grad[0] is None:
                pending_head_grad[0] = torch.zeros_like(model.embed.weight, dtype=torch.float32)
        logits = model(x)
        loss = nn.functional.cross_entropy(
            logits.reshape(-1, logits.shape[-1]),
            y.reshape(-1),
            reduction="none",
        )
        return (loss * m.reshape(-1).float()).sum() * float(wrong_scale_multiplier)

    def finish_microbatch() -> None:
        events["finish_microbatch"] += 1
        if compact_bank is not None and model.embed.weight.grad is not None:
            compact_bank.add(model.embed.weight.grad)
            compact_bank.commit(pending_head_grad[0])
            model.embed.weight.grad = None

    def after_backward() -> None:
        events["after_backward"] += 1
        if compact_bank is not None and pending_head_grad[0] is not None:
            model.embed.weight.grad = pending_head_grad[0].clone()

    def optimizer_step(step: int, actual_tokens: int) -> None:
        events["optimizer_step"] += 1
        opt_tokens.append(int(actual_tokens))
        captured_grads.clear()
        for n, p in model.named_parameters():
            if p.grad is not None:
                captured_grads[n] = p.grad.detach().clone()
        if max_grad_norm is not None:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
        opt.step()

    bindings = LearnerBindings(
        model=model,
        state_objects={"model": model, "optimizer": opt},
        restore_order=("model", "optimizer"),
        zero_grad=zero_grad,
        loss_sum=loss_sum,
        optimizer_step=optimizer_step,
        numerics=_DummyNumerics(),
        refresh_execution=lambda: None,
        device="cpu",
        accumulation=1,
        microbatch_rows=microbatch_rows,
        finish_microbatch=finish_microbatch,
        after_backward=after_backward,
    )
    ctx = BackendContext(
        run_genesis_id="11" * 16,
        run_id="22" * 16,
        lineage_id="33" * 16,
        recipe_digest=b"\x44" * 32,
        execution_profile="cpu",
        execution_recipe_id=SPARK_DEFAULT_RECIPE,
    )
    specs = {
        name: F.TensorSpec(
            name,
            str(t.dtype).replace("torch.", ""),
            tuple(t.shape),
            tuple(f"d{i}" for i in range(t.ndim)),
        )
        for name, t in model.state_dict().items()
    }
    raw = capture_initial_checkpoint(bindings, context=ctx, model_specs=specs)
    auth = CheckpointAuthority(digest=ids.sha256(raw), context=ctx, model_specs=specs)
    backend = SparkBackend.from_checkpoint(
        bindings,
        raw,
        authority=auth,
        stream=stream,
        identity=identity,
        permission=lambda: {"served": 0, "clock_seq": 1},
    )
    backend._test_captured_grads = captured_grads
    return backend, events, seen_shapes, opt_tokens


def test_spark_backend_accum_rows_single_update_and_n1_byte_identical(capsys):
    identity = CorpusIdentity(PRODUCTION_TOKENIZER, PRODUCTION_VOCAB, 8)
    row_data = [
        ([1, 2, 3, 4, 5, 6, 7, 8], [2, 3, 4, 5, 6, 7, 8, 9], [1, 1, 1, 1, 1, 1, 1, 1]),
        ([9, 10, 11, 12, 13, 14, 15, 16], [10, 11, 12, 13, 14, 15, 16, 17], [1, 1, 1, 0, 1, 1, 1, 1]),
        ([2, 4, 6, 8, 10, 12, 14, 16], [3, 5, 7, 9, 11, 13, 15, 17], [1, 1, 1, 1, 1, 1, 0, 1]),
        ([3, 5, 7, 9, 11, 13, 15, 17], [4, 6, 8, 10, 12, 14, 16, 18], [1, 0, 1, 1, 1, 1, 1, 1]),
    ]

    # N=1: byte-identical NATIVE_TRAIN_STEP schema (no extra 'rows' key)
    torch.manual_seed(7)
    m1 = _TinyModel()
    b1 = _make_token_batch(1, [row_data[0]])
    s1 = _StubStream([b1], [[{"range_id": "aa" * 16, "part": 0, "sample": 0, "visit": 0, "tile_part": 0}]])
    be1, ev1, sh1, ot1 = _build_backend(model=m1, stream=s1, microbatch_rows=1, identity=identity)
    res1 = be1.step()
    assert res1.optimizer_applied is True
    out1 = [ln for ln in capsys.readouterr().out.splitlines() if ln.startswith("NATIVE_TRAIN_STEP ")]
    assert len(out1) == 1
    rec1 = json.loads(out1[0].split("NATIVE_TRAIN_STEP ", 1)[1])
    assert "rows" not in rec1
    assert rec1["tokens"] == 8
    assert rec1["window_tokens"] == 8
    assert sh1 == [(1, 8)]
    assert ev1 == {"zero_grad": 1, "loss_sum": 1, "finish_microbatch": 1, "after_backward": 1, "optimizer_step": 1}

    # N=4 with microbatch_rows=1: 4 single-row fwd/bwd -> ONE update, ONE NATIVE_TRAIN_STEP with rows=4
    torch.manual_seed(7)
    m4 = _TinyModel()
    b4 = _make_token_batch(1, row_data)
    origins4 = [{"range_id": "aa" * 16, "part": 0, "sample": i, "visit": 0, "tile_part": 0} for i in range(4)]
    s4 = _StubStream([b4], [origins4])
    be4, ev4, sh4, ot4 = _build_backend(model=m4, stream=s4, microbatch_rows=1, identity=identity)
    res4 = be4.step()
    assert res4.optimizer_applied is True
    assert res4.actual_tokens == 29  # 8 + 7 + 7 + 7
    assert ev4 == {"zero_grad": 1, "loss_sum": 4, "finish_microbatch": 4, "after_backward": 1, "optimizer_step": 1}
    assert sh4 == [(1, 8), (1, 8), (1, 8), (1, 8)]
    assert ot4 == [29]
    assert len(s4.trained) == 1 and s4.trained[0] is b4

    out4 = [ln for ln in capsys.readouterr().out.splitlines() if ln.startswith("NATIVE_TRAIN_STEP ")]
    assert len(out4) == 1
    rec4 = json.loads(out4[0].split("NATIVE_TRAIN_STEP ", 1)[1])
    assert rec4["rows"] == 4
    assert rec4["tokens"] == 29
    assert rec4["window_tokens"] == 29
    assert set(rec4["phase_s"]) == set(PHASE_NAMES)
    assert abs(sum(rec4["phase_s"].values()) - rec4["step_s"]) < 1e-5


def _independent_4row_reference(
    row_data: list[tuple[list[int], list[int], list[int]]],
    *,
    seed: int = 123,
    max_grad_norm: float = 10.0,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    """Pure PyTorch single 4-row reference update independent of SparkBackend."""
    torch.manual_seed(seed)
    m = _TinyModel(tie_weights=True)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-2, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.01)
    x = torch.tensor([r[0] for r in row_data], dtype=torch.long)
    y = torch.tensor([r[1] for r in row_data], dtype=torch.long)
    mask = torch.tensor([r[2] for r in row_data], dtype=torch.float32)
    logits = m(x)
    per_tok = nn.functional.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1), reduction="none")
    mean_loss = (per_tok * mask.reshape(-1)).sum() / mask.sum()
    mean_loss.backward()
    grads = {n: p.grad.detach().clone() for n, p in m.named_parameters() if p.grad is not None}
    torch.nn.utils.clip_grad_norm_(m.parameters(), max_grad_norm)
    opt.step()
    params = {n: p.detach().clone() for n, p in m.named_parameters()}
    return grads, params


def _assert_accum_parity_against_reference(
    *,
    capsys: pytest.CaptureFixture[str],
    loss_scale_mode: str = "mean",
) -> None:
    identity = CorpusIdentity(PRODUCTION_TOKENIZER, PRODUCTION_VOCAB, 8)
    row_data = [
        ([1, 2, 3, 4, 5, 6, 7, 8], [2, 3, 4, 5, 6, 7, 8, 9], [1, 1, 1, 1, 1, 1, 1, 1]),
        ([9, 10, 11, 12, 13, 14, 15, 16], [10, 11, 12, 13, 14, 15, 16, 17], [1, 1, 1, 0, 1, 1, 1, 1]),
        ([2, 4, 6, 8, 10, 12, 14, 16], [3, 5, 7, 9, 11, 13, 15, 17], [1, 1, 1, 1, 1, 1, 0, 1]),
        ([3, 5, 7, 9, 11, 13, 15, 17], [4, 6, 8, 10, 12, 14, 16, 18], [1, 0, 1, 1, 1, 1, 1, 1]),
    ]
    total_unmasked = sum(sum(r[2]) for r in row_data)
    assert total_unmasked == 29
    batch = _make_token_batch(1, row_data)
    origins = [{"range_id": "aa" * 16, "part": 0, "sample": i, "visit": 0, "tile_part": 0} for i in range(4)]

    # Independent pure-PyTorch reference (no SparkBackend).
    ref_grads, ref_params = _independent_4row_reference(row_data, seed=123, max_grad_norm=10.0)

    # Single 4-row batch in SparkBackend.
    torch.manual_seed(123)
    m_single = _TinyModel(tie_weights=True)
    be_single, _, _, _ = _build_backend(
        model=m_single,
        stream=_StubStream([batch], [origins]),
        microbatch_rows=4,
        identity=identity,
        use_adamw=True,
        max_grad_norm=10.0,
    )
    capsys.readouterr()
    be_single.step()
    single_logs = [ln for ln in capsys.readouterr().out.splitlines() if ln.startswith("NATIVE_TRAIN_STEP ")]
    assert len(single_logs) == 1
    assert json.loads(single_logs[0].split("NATIVE_TRAIN_STEP ", 1)[1])["rows"] == 4

    # Accumulated: 4 single-row microbatches with tied-embedding compact bank commit.
    # For the negative mutation check, 'sum' multiplies loss by total_unmasked (undoing mean scaling).
    scale_mult = float(total_unmasked) if loss_scale_mode == "sum" else 1.0
    torch.manual_seed(123)
    m_acc = _TinyModel(tie_weights=True)
    bank = _CpuCompactEmbedBank(m_acc.embed.weight)
    be_acc, ev_acc, sh_acc, _ = _build_backend(
        model=m_acc,
        stream=_StubStream([batch], [origins]),
        microbatch_rows=1,
        identity=identity,
        use_adamw=True,
        max_grad_norm=10.0,
        compact_bank=bank,
        wrong_scale_multiplier=scale_mult,
    )
    be_acc.step()
    acc_logs = [ln for ln in capsys.readouterr().out.splitlines() if ln.startswith("NATIVE_TRAIN_STEP ")]
    assert len(acc_logs) == 1
    acc_rec = json.loads(acc_logs[0].split("NATIVE_TRAIN_STEP ", 1)[1])
    assert acc_rec["rows"] == 4
    assert ev_acc == {"zero_grad": 1, "loss_sum": 4, "finish_microbatch": 4, "after_backward": 1, "optimizer_step": 1}
    assert sh_acc == [(1, 8), (1, 8), (1, 8), (1, 8)]
    assert bank.begin_calls == 4 and bank.commit_calls == 4
    assert bank.max_capacity_seen == 8  # capped to 1 microbatch row

    for name, p_acc in m_acc.named_parameters():
        g_acc = be_acc._test_captured_grads[name]
        g_single = be_single._test_captured_grads[name]
        g_ref = ref_grads[name]
        p_single = dict(m_single.named_parameters())[name]
        p_ref = ref_params[name]
        assert float((g_acc - g_ref).abs().max().item()) < 1e-6, f"grad mismatch vs independent ref on {name}"
        assert float((g_acc - g_single).abs().max().item()) < 1e-6, f"grad mismatch vs single 4-row batch on {name}"
        assert float((p_acc - p_ref).abs().max().item()) < 1e-6, f"param mismatch vs independent ref on {name}"
        assert float((p_acc - p_single).abs().max().item()) < 1e-6, f"param mismatch vs single 4-row batch on {name}"


def test_accum_rows_exact_mean_gradient_matches_independent_reference_and_rejects_sum_scaling(capsys):
    # Correct token-weighted mean scaling passes exact parity against independent 4-row reference.
    _assert_accum_parity_against_reference(capsys=capsys, loss_scale_mode="mean")

    # Deliberately wrong loss scaling (sum instead of mean) MUST fail the parity assertion!
    with pytest.raises(AssertionError, match="mismatch"):
        _assert_accum_parity_against_reference(capsys=capsys, loss_scale_mode="sum")


def test_mid_window_abort_does_not_commit_or_advance_data_pos_and_recovers_cleanly(capsys):
    identity = CorpusIdentity(PRODUCTION_TOKENIZER, PRODUCTION_VOCAB, 8)
    row_data = [
        ([1, 2, 3, 4, 5, 6, 7, 8], [2, 3, 4, 5, 6, 7, 8, 9], [1] * 8),
        ([9, 10, 11, 12, 13, 14, 15, 16], [10, 11, 12, 13, 14, 15, 16, 17], [1] * 8),
        ([2, 4, 6, 8, 10, 12, 14, 16], [3, 5, 7, 9, 11, 13, 15, 17], [1] * 8),
        ([3, 5, 7, 9, 11, 13, 15, 17], [4, 6, 8, 10, 12, 14, 16, 18], [1] * 8),
    ]
    batch = _make_token_batch(1, row_data)
    origins = [{"range_id": "aa" * 16, "part": 0, "sample": i, "visit": 0, "tile_part": 0} for i in range(4)]

    torch.manual_seed(99)
    m_fail = _TinyModel(tie_weights=True)
    bank_fail = _CpuCompactEmbedBank(m_fail.embed.weight)
    init_params = {n: p.detach().clone() for n, p in m_fail.named_parameters()}
    s_fail = _StubStream([batch], [origins])
    be_fail, ev_fail, _, _ = _build_backend(
        model=m_fail,
        stream=s_fail,
        microbatch_rows=1,
        fail_on_sub_idx=2,
        identity=identity,
        use_adamw=True,
        max_grad_norm=1.0,
        compact_bank=bank_fail,
    )
    capsys.readouterr()
    with pytest.raises(RuntimeError, match="simulated mid-window kill"):
        be_fail.step()

    assert ev_fail["loss_sum"] == 3  # failed on row 2 (0-indexed)
    assert ev_fail["optimizer_step"] == 0
    assert s_fail.trained == []
    assert be_fail.health()["optimizer_steps"] == 0
    assert be_fail.progress().tokens == 0
    assert "NATIVE_TRAIN_STEP " not in capsys.readouterr().out
    # Weights must be untouched after mid-window abort.
    for n, p in m_fail.named_parameters():
        assert torch.equal(p.detach(), init_params[n])

    # Clean restart from the same pre-window checkpoint on the same 4-row batch must match unbroken reference.
    _, ref_params = _independent_4row_reference(row_data, seed=99, max_grad_norm=10.0)
    torch.manual_seed(99)
    m_rec = _TinyModel(tie_weights=True)
    bank_rec = _CpuCompactEmbedBank(m_rec.embed.weight)
    be_rec, _, _, _ = _build_backend(
        model=m_rec,
        stream=_StubStream([batch], [origins]),
        microbatch_rows=1,
        identity=identity,
        use_adamw=True,
        max_grad_norm=10.0,
        compact_bank=bank_rec,
    )
    be_rec.step()
    rec_logs = [ln for ln in capsys.readouterr().out.splitlines() if ln.startswith("NATIVE_TRAIN_STEP ")]
    assert len(rec_logs) == 1
    assert json.loads(rec_logs[0].split("NATIVE_TRAIN_STEP ", 1)[1])["rows"] == 4
    for n, p in m_rec.named_parameters():
        assert float((p.detach() - ref_params[n]).abs().max().item()) < 1e-6


def test_mount_batch_rows_cross_check_and_runobject_backend_launch_argv():
    from types import SimpleNamespace
    from mesh.participant.backends import base as base_backend
    from mesh.runtime import fleet_native_export as fne
    from mesh.wire.status import DynError, DynStatus as D

    # 1. Mount cross-check (F4 & F10): validates batch_rows == microbatch_rows * accum_rows
    #    including when accum_rows == 1 and microbatch_rows is explicitly set (catches qualify=16 / finalize=1 mismatch!).
    assert fne._validate_accum_batch_rows(batch_rows=16, accum_rows=16, microbatch_rows=1) == 1
    assert fne._validate_accum_batch_rows(batch_rows=16, accum_rows=16, microbatch_rows=None) == 1
    assert fne._validate_accum_batch_rows(batch_rows=1, accum_rows=1, microbatch_rows=1) == 1
    assert fne._validate_accum_batch_rows(batch_rows=2, accum_rows=1, microbatch_rows=None) is None

    for bad_kw in [
        dict(batch_rows=16, accum_rows=1, microbatch_rows=1),
        dict(batch_rows=4, accum_rows=16, microbatch_rows=1),
        dict(batch_rows=16, accum_rows=8, microbatch_rows=1),
        dict(batch_rows=16, accum_rows=0, microbatch_rows=1),
        dict(batch_rows=16, accum_rows=16, microbatch_rows=0),
    ]:
        with pytest.raises(DynError) as exc_info:
            fne._validate_accum_batch_rows(**bad_kw)
        assert exc_info.value.status == D.REFUSED_POLICY

    # 2. select_backend builds hardware argv directly from authenticated RunObject legacy_trunk_home.
    from mesh.node_supervisor.seams import TargetPolicy

    def _make_launch(accum_rows: int | None, microbatch_rows: int | None):
        lth = {"v": 1, "run_id": "22" * 16, "relays": ["127.0.0.1:9001"]}
        if accum_rows is not None:
            lth["accum_rows"] = accum_rows
        if microbatch_rows is not None:
            lth["microbatch_rows"] = microbatch_rows
        ro = {
            "v": 2,
            "rank_count": 1,
            "execution_profile": "production",
            "allowed_capacity_classes": ["spark-gb10-128"],
            "run_genesis_id": "11" * 16,
            "run_id": "22" * 16,
            "lineage_id": "33" * 16,
            "trunk_authority": "legacy_home",
            "legacy_trunk_home": lth,
            "model": {
                "shape_id": "fine3_p20_e96_k10_f7168",
                "optimized_recipe": True,
                "ordered_reductions": False,
            },
        }
        cert = {
            "run_genesis_id": "11" * 16,
            "run_id": "22" * 16,
            "lineage_id": "33" * 16,
            "participant_id": "spark-0",
            "incarnation": 1,
            "capacity_class": "spark-gb10-128",
            "role": "learner",
        }
        session = SimpleNamespace(
            keeper=SimpleNamespace(current=lambda: SimpleNamespace(run_object=ro)),
            join=SimpleNamespace(certificate=cert),
        )
        result = SimpleNamespace(
            _participant_session=session,
            run_genesis_id="11" * 16,
            run_id="22" * 16,
            lineage_id="33" * 16,
            participant_id="spark-0",
            incarnation=1,
            rank_env={"CUDA_VISIBLE_DEVICES": "0"},
        )
        policy = TargetPolicy(2, "spark-gb10-128", "cuda", 1, 1)
        return base_backend.select_backend(policy, result)

    launch_16 = _make_launch(16, 1)
    assert "--accum-rows" in launch_16.argv
    assert launch_16.argv[launch_16.argv.index("--accum-rows") + 1] == "16"
    assert "--microbatch-rows" in launch_16.argv
    assert launch_16.argv[launch_16.argv.index("--microbatch-rows") + 1] == "1"

    launch_1 = _make_launch(None, None)
    assert "--accum-rows" not in launch_1.argv
    assert "--microbatch-rows" not in launch_1.argv


def test_fleet_stream_multi_row_pull_dedups_same_tile():
    """Pulling N=4 rows from one production tile must call source ONCE for that tile, not 4 times."""
    from tests.runtime.test_data_fetch_prefetch import _build_synthetic_stream

    stream, source_calls, _ = _build_synthetic_stream(
        n_tiles=4, samples_per_tile=4, execution_profile="production"
    )
    stream.batch_rows = 4
    batch1 = stream.pull()
    assert batch1 is not None and batch1.rows == 4
    # Part 0 covers tile 0 (samples 0..3) and sample 3 peeks tile 1 token 0 => 2 tile fetches, NOT 5.
    assert len(source_calls) == 2, f"expected 2 tile fetches (tile 0 + boundary tile 1), got {len(source_calls)}"
    stream.prefetch_next()
    stream.note_trained(batch1)
    # Wait for background prefetch to complete and verify pull() hits prefetch with 0 extra sync misses.
    import time
    time.sleep(0.05)
    after_prefetch = len(source_calls)
    batch2 = stream.pull()
    assert batch2 is not None and batch2.rows == 4
    assert len(source_calls) == after_prefetch, (
        f"expected 0 synchronous misses on prefetched 4-row pull, got {len(source_calls) - after_prefetch}"
    )
    stream.note_trained(batch2)
    stream.cancel_prefetch(shutdown=True)


def test_cli_and_policy_plumbing_for_accum_rows():
    from mesh.control import trunk_authority as TA
    from mesh.participant.backends import base as base_backend, spark as spark_backend
    from mesh.participant.backends.spark_native import qualify as spark_qualify

    # Default accum_rows=1 must stay identical to pre-change hardware_argv
    argv_n1 = spark_backend.hardware_argv(
        "spark-gb10-128", "fine3_p20_e96_k10_f7168", "learner",
        optimized_recipe=True, trunk_authority="legacy_home",
    )
    assert "--accum-rows" not in argv_n1

    argv_n16 = spark_backend.hardware_argv(
        "spark-gb10-128", "fine3_p20_e96_k10_f7168", "learner",
        optimized_recipe=True, trunk_authority="legacy_home", accum_rows=16,
    )
    assert "--accum-rows" in argv_n16 and argv_n16[argv_n16.index("--accum-rows") + 1] == "16"

    base_argv_n16 = base_backend.hardware_argv(
        "spark-gb10-128", "fine3_p20_e96_k10_f7168", "learner",
        optimized_recipe=True, trunk_authority="legacy_home", accum_rows=16,
    )
    assert base_argv_n16 == argv_n16

    # RunObject legacy_trunk_home schema accepts accum_rows & microbatch_rows and refuses <= 0
    run_ok = {
        "execution_profile": "production",
        "trunk_authority": "legacy_home",
        "legacy_trunk_home": {
            "v": 1,
            "run_id": "11" * 16,
            "relays": ["127.0.0.1:9001"],
            "accum_rows": 16,
            "microbatch_rows": 1,
        },
    }
    TA.validate(run_ok)
    run_bad = {
        "execution_profile": "production",
        "trunk_authority": "legacy_home",
        "legacy_trunk_home": {
            "v": 1,
            "run_id": "11" * 16,
            "relays": ["127.0.0.1:9001"],
            "accum_rows": 0,
        },
    }
    with pytest.raises(Exception):
        TA.validate(run_bad)

    # qualify.py parser accepts --accum-rows
    parser = spark_qualify.build_parser()
    parsed = parser.parse_args([
        "--run-genesis-id", "11" * 16,
        "--run-id", "22" * 16,
        "--lineage-id", "33" * 16,
        "--shape", "fine3_p20_e96_k10_f7168",
        "--shape-cid", "sha256:" + "aa" * 32,
        "--package-digest", "bb" * 32,
        "--node-pubkey-file", "/dev/null",
        "--microbatch-rows", "1",
        "--accum-rows", "16",
        "--out-dir", "/tmp/q",
    ])
    assert parsed.accum_rows == 16
    assert parsed.microbatch_rows == 1


def test_timeouts_watching_step_progress_at_least_120s():
    from mesh.node_supervisor.seams import DEFAULT_TIMING_MS
    from ops.fleet.artifacts.layout import STAGE1_TIMING
    from ops.launch.fine3.timing import compute_bootstrap_timing

    assert DEFAULT_TIMING_MS["T_rank"] >= 120_000
    assert DEFAULT_TIMING_MS["T_coll"] >= 120_000
    assert STAGE1_TIMING["T_rank"] >= 120_000
    assert STAGE1_TIMING["T_coll"] >= 120_000
    assert DEFAULT_TIMING_MS["T_hb"] < DEFAULT_TIMING_MS["T_hb_max"] < DEFAULT_TIMING_MS["T_rank"] <= DEFAULT_TIMING_MS["T_coll"] < DEFAULT_TIMING_MS["session_ttl"] - DEFAULT_TIMING_MS["T_reconnect"]

    derived = compute_bootstrap_timing(export_bytes=1 << 20, max_block_state_bytes=0)
    assert derived["timing"]["T_rank"] >= 120_000
    assert derived["limits"]["rpc_query_deadline_ms"] >= 120_000
    assert derived["limits"]["rpc_submit_deadline_ms"] >= 120_000

    single_tmpl = Path(__file__).resolve().parents[2] / "ops/launch/fine3/templates/fine3_p20_e96_k10_f7168_single_node.json"
    single_cfg = json.loads(single_tmpl.read_text(encoding="utf-8"))
    assert int(single_cfg["timing"]["T_observe"]) >= 120_000
    assert int(single_cfg["timing"]["T_rank"]) >= 120_000
