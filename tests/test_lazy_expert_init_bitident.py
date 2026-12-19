"""`lazy_expert_init` must not change a single initialised bit.

HISTORY — why this file is written the way it is.

An earlier version of this gate called ``MeshModel(cfg)`` directly for both the
eager and the lazy model. That passes vacuously. ``nn.Linear`` resolves its
dtype from ``torch.get_default_dtype()`` *at construction time*, and the real
caller (``scripts/experiment_local_parallax_c_sweep.py``) constructs the model
inside a ``set_default_dtype(torch.bfloat16)`` window that it restores *before*
the deferred experts are materialised. A gate that never enters that window
builds both models in float32, so the two agree trivially and the gate reports
success while the only difference that matters goes unobserved. Measured on the
107B geometry, the unpinned lazy path diverged on 288 of 288 expert tensors and
moved ~0.17% of quantised trits.

So: every case here constructs through an explicit dtype window, and
``test_lazy_matches_eager_inside_dtype_window`` is the one that actually guards
the production sequence. Do not "simplify" it back to a bare ``MeshModel(cfg)``.
"""

from __future__ import annotations

import contextlib
from dataclasses import replace

import pytest
import torch

from mesh.model.config import MeshModelConfig
from mesh.model.hybrid import MeshModel
from mesh.model.moe import MoELayer


def _cfg() -> MeshModelConfig:
    return replace(
        MeshModelConfig.tiny(),
        hybrid_override_pattern="MEME*EMEM",
        d_model=64,
        n_routed_experts=8,
        num_experts_per_tok=2,
        moe_intermediate_size=32,
        vocab_size=256,
        max_seq_len=128,
    )


def _swiglu_cfg() -> MeshModelConfig:
    """Three-matrix latent experts — the 107B production expert shape."""
    return replace(_cfg(), expert_activation="swiglu", moe_latent_dim=32)


@contextlib.contextmanager
def _default_dtype(dtype: torch.dtype):
    prev = torch.get_default_dtype()
    torch.set_default_dtype(dtype)
    try:
        yield
    finally:
        torch.set_default_dtype(prev)


def _bits(t: torch.Tensor) -> torch.Tensor:
    """Raw-bit view.

    Several buffers initialise to float('nan') unconditionally, and NaN != NaN,
    so torch.equal reports a false mismatch on them. Compare bits, not values.
    """
    flat = t.reshape(-1)
    if flat.dtype.is_floating_point and flat.numel():
        return flat.view(torch.uint8)
    return flat


def _build_eager(cfg: MeshModelConfig, build_dtype: torch.dtype) -> MeshModel:
    with _default_dtype(build_dtype):
        torch.manual_seed(1234)
        return MeshModel(cfg, use_mamba_stub=True)


def _build_lazy(
    cfg: MeshModelConfig,
    build_dtype: torch.dtype,
    materialize_dtype: torch.dtype,
) -> tuple[MeshModel, int]:
    """Construct inside `build_dtype`, materialise under `materialize_dtype`.

    Passing a materialize_dtype different from build_dtype reproduces the
    production sequence, where the construction window is already closed by the
    time install-time materialisation runs.
    """
    with _default_dtype(build_dtype):
        torch.manual_seed(1234)
        model = MeshModel(
            cfg,
            use_mamba_stub=True,
            lazy_expert_init=True,
        )
    with _default_dtype(materialize_dtype):
        built = sum(
            m.materialize_experts() for m in model.modules() if isinstance(m, MoELayer)
        )
    return model, built


def _diff(a: MeshModel, b: MeshModel) -> list[tuple[str, str]]:
    pa, pb = dict(a.named_parameters()), dict(b.named_parameters())
    ba, bb = dict(a.named_buffers()), dict(b.named_buffers())
    assert set(pa) == set(pb), sorted(set(pa) ^ set(pb))[:6]
    assert set(ba) == set(bb), sorted(set(ba) ^ set(bb))[:6]
    bad: list[tuple[str, str]] = []
    for name, src, dst in [(n, pa[n], pb[n]) for n in pa] + [
        (n, ba[n], bb[n]) for n in ba
    ]:
        if src.shape != dst.shape:
            bad.append((name, f"shape {tuple(src.shape)} != {tuple(dst.shape)}"))
        elif src.dtype != dst.dtype:
            bad.append((name, f"dtype {src.dtype} != {dst.dtype}"))
        elif not torch.equal(_bits(src.data), _bits(dst.data)):
            bad.append((name, "bits"))
    return bad


@pytest.mark.parametrize("cfg_fn", [_cfg, _swiglu_cfg], ids=["relu2", "swiglu_latent"])
@pytest.mark.parametrize(
    "build_dtype", [torch.float32, torch.bfloat16], ids=["fp32", "bf16"]
)
def test_lazy_matches_eager_inside_dtype_window(cfg_fn, build_dtype):
    """The production sequence: build inside a dtype window, materialise after.

    materialize_dtype is deliberately float32 regardless of build_dtype, which
    is exactly what c_sweep does — it restores the default dtype before install
    runs. The layer must pin the construction-time dtype for this to hold.
    """
    cfg = cfg_fn()
    eager = _build_eager(cfg, build_dtype)
    lazy, built = _build_lazy(cfg, build_dtype, materialize_dtype=torch.float32)
    assert built > 0, "no experts were deferred; the lazy path did not engage"
    expert_tensors = [n for n, _ in lazy.named_parameters() if ".experts." in n]
    assert expert_tensors, "no expert tensors in the comparison"
    assert all(
        p.dtype is build_dtype for n, p in lazy.named_parameters() if ".experts." in n
    ), "materialised experts did not inherit the construction-time dtype"
    assert not _diff(eager, lazy), _diff(eager, lazy)[:8]


def test_no_experts_left_unmaterialised():
    model, _ = _build_lazy(_cfg(), torch.bfloat16, torch.float32)
    leftover = [
        (id(m), i)
        for m in model.modules()
        if isinstance(m, MoELayer)
        for i, e in enumerate(m.experts)
        if e is None
    ]
    assert not leftover, f"{len(leftover)} experts still None after materialisation"


def test_materialize_is_idempotent():
    model, first = _build_lazy(_cfg(), torch.bfloat16, torch.float32)
    again = sum(
        m.materialize_experts() for m in model.modules() if isinstance(m, MoELayer)
    )
    assert first > 0 and again == 0


def test_eager_path_has_no_lazy_state():
    """Default is OFF and leaves no trace on the stock path."""
    eager = _build_eager(_cfg(), torch.bfloat16)
    for m in eager.modules():
        if isinstance(m, MoELayer):
            assert not hasattr(m, "_lazy_pending")
            assert not hasattr(m, "_expert_recipe")
            assert m.materialize_experts() == 0
            assert all(e is not None for e in m.experts)


def test_owned_experts_shard_is_respected_under_lazy():
    """A sparse composer shard must defer only the experts it owns."""
    cfg = _cfg()
    owned = {0, 3, 5}
    with _default_dtype(torch.bfloat16):
        torch.manual_seed(1234)
        eager = MeshModel(cfg, use_mamba_stub=True, owned_experts=owned)
    with _default_dtype(torch.bfloat16):
        torch.manual_seed(1234)
        lazy = MeshModel(
            cfg,
            use_mamba_stub=True,
            owned_experts=owned,
            lazy_expert_init=True,
        )
    with _default_dtype(torch.float32):
        for m in lazy.modules():
            if isinstance(m, MoELayer):
                m.materialize_experts()
    for m in lazy.modules():
        if isinstance(m, MoELayer):
            present = {i for i, e in enumerate(m.experts) if e is not None}
            assert present == owned
    assert not _diff(eager, lazy)


def test_quantized_stacks_match(tmp_path):
    """The bit that actually reaches training: identical int8 trits + alphas.

    install_expert_offload quantises from `w.detach().float().cpu()` with
    alpha = mean(|W|) and a hard round/clamp, so a dtype difference invisible in
    a casual value comparison flips trits. Compare the stacks themselves.
    """
    from mesh.model.moe_offload import install_expert_offload

    def stacks(model):
        out = []
        moe_i = 0
        for layer in model.modules():
            if not isinstance(layer, MoELayer):
                continue
            eids = [i for i, e in enumerate(layer.experts) if e is not None]
            st = install_expert_offload(
                layer,
                layer_key=f"moe{moe_i}",
                expert_ids=eids,
                device=torch.device("cpu"),
                train_wgrads=False,
                need_step_buffers=False,
            )
            out.append(
                (
                    st.t_up.clone(),
                    st.t_dn.clone(),
                    st.a_up.clone(),
                    st.a_dn.clone(),
                )
            )
            moe_i += 1
        return out

    eager_stacks = stacks(_build_eager(_cfg(), torch.bfloat16))
    lazy_model, _ = _build_lazy(_cfg(), torch.bfloat16, materialize_dtype=torch.float32)
    lazy_stacks = stacks(lazy_model)

    assert len(eager_stacks) == len(lazy_stacks) > 0
    for i, (a, b) in enumerate(zip(eager_stacks, lazy_stacks)):
        for name, x, y in zip(("t_up", "t_dn", "a_up", "a_dn"), a, b):
            assert torch.equal(x, y), f"moe{i}.{name} differs"


def test_offload_recovers_roster_from_fully_deferred_layer():
    """Production callers historically enumerated only non-None experts.

    A fully lazy layer therefore reaches install with an empty list. Offload
    must recover the deferred roster before constructing its packed stacks.
    """
    from mesh.model.moe_offload import (
        install_expert_offload,
        stage_model_keep_experts_cpu,
    )

    cfg = replace(_cfg(), hybrid_override_pattern="E")
    with _default_dtype(torch.bfloat16):
        torch.manual_seed(1234)
        model = MeshModel(cfg, lazy_expert_init=True)
    layer = next(m for m in model.modules() if isinstance(m, MoELayer))
    materialized_ids = [i for i, expert in enumerate(layer.experts) if expert is not None]
    assert materialized_ids == []
    # CONTRACT UPDATE (2026-08-23 burn-down): staging no longer force-
    # materializes deferred experts -- a fully lazy layer holds no expert
    # tensors to keep on CPU (that is the point of lazy init), so the keep
    # count is 0. The load-bearing property -- install recovers the FULL
    # deferred roster before building its packed stacks -- is asserted
    # below on install_expert_offload itself.
    assert stage_model_keep_experts_cpu(model, [layer], torch.device("cpu")) == 0

    state = install_expert_offload(
        layer,
        layer_key="moe0",
        expert_ids=materialized_ids,
        device=torch.device("cpu"),
        train_wgrads=False,
        need_step_buffers=False,
    )

    assert state.expert_ids == list(range(cfg.n_routed_experts))
    assert state.t_up.shape[0] == cfg.n_routed_experts
    assert not layer._lazy_pending
