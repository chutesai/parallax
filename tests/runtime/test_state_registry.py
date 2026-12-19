"""Launch-time state registry (STATELESS_FLEET §3) -- A0 report-only.

The registry must partition every state_dict key + named buffer into
lane-owned / immutable-genesis / disposable / progress-protocol, surface the
full UNCLASSIFIED remainder, and NEVER raise -- on empty modules, on weird
extra-state modules, on anything.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from mesh.runtime import state_registry


class _Router(nn.Module):
    """Mirrors mesh/model/router.py registrations that matter here."""

    def __init__(self, load_balancing: str = "quantile"):
        super().__init__()
        self.load_balancing = load_balancing
        # Frozen selection-only bias (requires_grad=False, quantile mode).
        self.expert_bias = nn.Parameter(torch.zeros(4), requires_grad=False)
        self.register_buffer("qb_beta", torch.zeros(4))
        self.register_buffer(
            "expert_load_counts", torch.zeros(4), persistent=False
        )


class _Expert(nn.Module):
    def __init__(self):
        super().__init__()
        # Packed ternary bank buffers (mesh/model/packed_ternary.py).
        self.register_buffer("packed_w", torch.zeros(8, dtype=torch.uint8))
        self.register_buffer("alpha", torch.ones(2))
        # Fixed LoRA projection (lora_expert.py:117-126 pattern).
        self.register_buffer("B_up", torch.randn(4, 2))
        self.up_proj = nn.Linear(4, 8, bias=False)


class _MoE(nn.Module):
    def __init__(self):
        super().__init__()
        self.router = _Router()
        self.experts = nn.ModuleList([_Expert()])


class _Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.moe = _MoE()


class _Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList([_Block()])
        # residual_control selector -> norms_residual family.
        self.block_attn_res = nn.Linear(4, 4, bias=False)
        # embedding selector -> backbone_sparse catch-all.
        self.embed = nn.Embedding(16, 4)
        # Frozen config-constant param -> immutable-genesis.
        self.frozen_gate = nn.Parameter(torch.zeros(2), requires_grad=False)
        # persistent=False derived cache (RoPE class) -> disposable.
        self.register_buffer("rope_cos", torch.zeros(3), persistent=False)
        # The oddball: a persistent buffer no rule knows -> UNCLASSIFIED.
        self.register_buffer("oddball_state", torch.zeros(3))


def _silent(*args, **kwargs):
    pass


def test_partition_classes():
    result = state_registry.report(_Tiny(), print_fn=_silent)
    entries = result["entries"]

    assert result["plan_available"] is True

    bias = entries["layers.0.moe.router.expert_bias"]
    assert bias["cls"] == state_registry.DISPOSABLE
    assert bias["requires_grad"] is False

    assert (
        entries["layers.0.moe.router.qb_beta"]["cls"]
        == state_registry.DISPOSABLE
    )
    load = entries["layers.0.moe.router.expert_load_counts"]
    assert load["cls"] == state_registry.DISPOSABLE
    assert load["in_state_dict"] is False

    res = entries["block_attn_res.weight"]
    assert res["cls"] == state_registry.LANE_OWNED
    assert res["lane"] == "norms_residual"

    packed = entries["layers.0.moe.experts.0.packed_w"]
    assert packed["cls"] == state_registry.LANE_OWNED
    assert packed["lane"] == "routed_experts"
    assert (
        entries["layers.0.moe.experts.0.alpha"]["lane"] == "routed_experts"
    )
    assert (
        entries["layers.0.moe.experts.0.up_proj.weight"]["lane"]
        == "routed_experts"
    )

    assert (
        entries["layers.0.moe.experts.0.B_up"]["cls"]
        == state_registry.IMMUTABLE_GENESIS
    )
    assert entries["frozen_gate"]["cls"] == state_registry.IMMUTABLE_GENESIS

    emb = entries["embed.weight"]
    assert emb["cls"] == state_registry.LANE_OWNED
    assert emb["lane"] == "backbone_sparse"

    assert entries["rope_cos"]["cls"] == state_registry.DISPOSABLE

    # The whole point of the exercise: the oddball is surfaced, not lost.
    assert "oddball_state" in result["unclassified"]
    assert entries["oddball_state"]["cls"] == state_registry.UNCLASSIFIED
    assert result["summary"]["unclassified"] >= 1
    assert result["summary"]["classified"] >= 1


def test_summary_line_stable_grep(capsys):
    state_registry.report(_Tiny())
    out = capsys.readouterr().out
    assert "state_registry={" in out
    assert "UNCLASSIFIED oddball_state" in out


def test_report_never_raises_on_empty_module():
    result = state_registry.report(nn.Module(), print_fn=_silent)
    assert result["summary"]["classified"] == 0
    assert result["summary"]["unclassified"] == 0


def test_report_never_raises_on_weird_modules():
    class _ExtraState(nn.Module):
        def get_extra_state(self):
            return {"lazy": 1}

        def set_extra_state(self, state):
            pass

    class _Hostile(nn.Module):
        def state_dict(self, *args, **kwargs):  # noqa: D102
            raise RuntimeError("hostile state_dict")

    for module in (_ExtraState(), _Hostile(), None):
        result = state_registry.report(module, print_fn=_silent)
        assert isinstance(result, dict)


def test_runtime_declarations_seeded_and_registrable():
    state_registry._reset_runtime_state()
    result = state_registry.report(nn.Module(), print_fn=_silent)
    seeded = {(d["provider"], d["key"]): d for d in result["runtime"]}
    assert (
        seeded[("csrda", "outer_momentum[fragment]")]["cls"]
        == state_registry.LANE_OWNED
    )
    assert (
        seeded[("expert_banks", "versions[expert]")]["cls"]
        == state_registry.PROGRESS_PROTOCOL
    )
    assert (
        seeded[("evidence", "inbox[expert]")]["cls"]
        == state_registry.DISPOSABLE
    )
    assert (
        seeded[("progress", "batch_ramp_identity")]["cls"]
        == state_registry.PROGRESS_PROTOCOL
    )

    # The known lazy-state example (Review A0 #13): router _ema_initialized
    # (mesh/model/router.py:322) is seeded disposable so the runtime
    # section exercises the reflection-invisible class honestly.
    assert (
        seeded[("router", "_ema_initialized[module]")]["cls"]
        == state_registry.DISPOSABLE
    )

    state_registry.register_runtime_state(
        "my_holder", ("thing_a", "thing_b"), state_registry.DISPOSABLE
    )
    # Unknown class coerces instead of raising (report-only contract).
    state_registry.register_runtime_state(
        "my_holder", "thing_c", "not-a-class"
    )
    result = state_registry.report(nn.Module(), print_fn=_silent)
    declared = {(d["provider"], d["key"]): d for d in result["runtime"]}
    assert (
        declared[("my_holder", "thing_a")]["cls"] == state_registry.DISPOSABLE
    )
    assert (
        declared[("my_holder", "thing_c")]["cls"]
        == state_registry.UNCLASSIFIED
    )
    state_registry._reset_runtime_state()


def test_runtime_unclassified_counts_in_summary(capsys):
    """Review A0 #13: a runtime UNCLASSIFIED declaration must be included in
    summary["unclassified"] -- never a falsely-green zero."""
    state_registry._reset_runtime_state()
    try:
        clean = state_registry.report(nn.Module(), print_fn=_silent)
        assert clean["summary"]["unclassified"] == 0

        state_registry.register_runtime_state(
            "my_holder", "mystery_state", "not-a-class"
        )
        result = state_registry.report(nn.Module())
        out = capsys.readouterr().out
        assert result["summary"]["unclassified"] == 1
        assert result["summary"]["unclassified_runtime"] == 1
        assert result["summary"]["unclassified_model"] == 0
        assert result["unclassified_runtime"] == ["my_holder.mystery_state"]
        # The printed summary line reflects it too.
        assert '"unclassified": 1' in out
        assert "UNCLASSIFIED runtime my_holder.mystery_state" in out

        # Model + runtime unclassifieds sum.
        result = state_registry.report(_Tiny(), print_fn=_silent)
        assert result["summary"]["unclassified"] == (
            len(result["unclassified"]) + 1
        )
    finally:
        state_registry._reset_runtime_state()


class _MsaGated(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("_sparse_readiness_hits", torch.zeros(4))


def test_msa_readiness_unclassified_when_gate_on(monkeypatch):
    """Review A0 #16: with MESH_MSA_READINESS_GATE=1 readiness buffers count
    UNCLASSIFIED in the summary, not disposable-plus-warning."""
    monkeypatch.delenv("MESH_MSA_READINESS_GATE", raising=False)
    off = state_registry.report(_MsaGated(), print_fn=_silent)
    assert (
        off["entries"]["_sparse_readiness_hits"]["cls"]
        == state_registry.DISPOSABLE
    )
    assert off["summary"]["unclassified"] == 0

    monkeypatch.setenv("MESH_MSA_READINESS_GATE", "1")
    on = state_registry.report(_MsaGated(), print_fn=_silent)
    assert (
        on["entries"]["_sparse_readiness_hits"]["cls"]
        == state_registry.UNCLASSIFIED
    )
    assert "_sparse_readiness_hits" in on["unclassified"]
    assert on["summary"]["unclassified"] >= 1
    assert any("MESH_MSA_READINESS_GATE=1" in w for w in on["warnings"])


def test_state_dict_hooks_never_execute_and_are_counted():
    """Review A0 #12: discovery walks named_parameters()/named_buffers()
    directly -- state-dict hooks (mesh/model/moe_grouped.py:425 class) are
    NEVER executed, and modules carrying them are counted in the report."""
    calls: list = []

    def _hostile_hook(module, state_dict, prefix, local_metadata):
        calls.append(prefix)
        raise RuntimeError("state-dict hook side effect")

    model = _Tiny()
    model.layers[0].register_state_dict_post_hook(_hostile_hook)
    result = state_registry.report(model, print_fn=_silent)

    # The hook never fired: pure-metadata discovery.
    assert calls == []
    # The partition still covers the real tensor state.
    assert "oddball_state" in result["unclassified"]
    assert "layers.0.moe.experts.0.packed_w" in result["entries"]
    # The blind spot is surfaced: hook-synthesized keys are not walked, and
    # the module count with registered hooks is reported.
    assert any(
        "hook-synthesized" in w and "1 module(s)" in w
        for w in result["warnings"]
    )
