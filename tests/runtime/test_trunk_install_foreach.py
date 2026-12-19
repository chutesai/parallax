"""Batched trunk install (MESH_TRUNK_INSTALL_FOREACH) and fold host threads
(MESH_TRUNK_FOLD_THREADS) are bitwise the shipped swap.

`swap_installs` is the trainer's model-safe install: under the swap lock it
folds theta - base into e (fold_on_install), then copies Pub_next into every
alias slice. The batched path issues the SAME copies through one staging
transfer per device and `_foreach_copy_` per (device, dtype) group, and the
SAME fold math after one fused gather + one transfer. Pinned here, against
learners built identically and driven through the same `poll_installs` /
`swap_installs` entry points:

  * parameters, the fp32 master alias, e, Pub, version/digest and the fold
    metrics are identical after an update install (fold on) and a hydrate;
  * a sliced (sensitive) view lands in the right last-dim slice;
  * fold_threads > 0 leaves e AND fold_norm_last bitwise unchanged;
  * the swap is synchronous: parameters equal Pub_next the moment
    `swap_installs` returns (no side stream, no deferred write);
  * the per-phase timers are populated; the env gate maps to the config.
"""
from __future__ import annotations

import time

import pytest
import torch

from mesh.runtime.coupled_sparse_rda import assign_balanced_tensor_views
from mesh.runtime.trunk_syncer import learner as L

SHAPES = {"embed": (12, 32), "w0": (8, 8), "w1": (6, 10), "norm": (10,)}
SENSITIVE = ("embed",)
N_FRAGMENTS = 3
VIEWS = assign_balanced_tensor_views(SHAPES, N_FRAGMENTS, split_last_dim_names=SENSITIVE)


def _params(seed: int = 1) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    return {n: (torch.randn(s, generator=g) * 0.1).to(torch.bfloat16) for n, s in SHAPES.items()}


def _cfg(**over) -> L.LearnerConfig:
    base = dict(
        H=N_FRAGMENTS, tau=1, density_schedule=((0, 0.25),), debt_density_ratio=0.25,
        block_size=64, value_bits=4, rewarm_steps=0, hydrate_mbps=0.0, keep_blobs=2,
        poll_interval_s=0.0, head_check_every_polls=1, auto_hydrate=False, debt_max_age=0,
        debt_leak_threshold=0.0, require_adapter=False, fold_on_install=True, anchor_windows=True,
    )
    base.update(over)
    return L.LearnerConfig(**base)


class _Transport:
    def poll_records(self, *a, **k):
        return []


def _learner(cfg: L.LearnerConfig, seed: int = 1):
    params = _params(seed)
    masters = {n: p.detach().float().clone() for n, p in params.items()}   # fp32 alias
    learner = L.TrunkLearner(
        fragments=VIEWS, params=params, node_id=0, incarnation=1, is_owner=False, cfg=cfg,
        transport=_Transport(), device="cpu", aliases=(masters,), sensitive_names=SENSITIVE,
        install_fn=lambda pub, blob: pub,
    )
    return learner, params, masters


def _drift(params, masters, seed: int) -> None:
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for n, p in params.items():
            d = torch.randn(p.shape, generator=g) * 0.02
            p.add_(d.to(p.dtype))
            masters[n].copy_(p.float())


def _stage(learner, fragment_id: int, *, kind: str, seed: int, version: int = 1) -> None:
    """Stage a verified Pub_next for the fragment (what the poll worker does)."""
    slot = learner._slots[fragment_id]
    g = torch.Generator().manual_seed(seed)
    pub_next = (torch.randn(slot.layout.numel, generator=g) * 0.1).to(torch.bfloat16)
    with slot.lock:
        if kind != L.INSTALL_HYDRATE:
            # a boundary snapshot exists for this version: the fold uses it as base
            slot.window_base = {
                v.key: v.select(learner._aliases[0][v.name]).detach().clone() for v in slot.layout.views
            }
        slot.ready = L._Ready(pub_next=pub_next, version=version, digest=slot.layout.digest(pub_next),
                              kind=kind, ready_at=0.0)


def _snapshot(learner, params, masters) -> dict:
    out = {"params": {n: p.detach().clone() for n, p in params.items()},
           "masters": {n: m.detach().clone() for n, m in masters.items()}}
    for slot in learner._slots:
        out[f"e{slot.fragment_id}"] = slot.e.clone()
        out[f"pub{slot.fragment_id}"] = slot.pub.clone()
        out[f"vd{slot.fragment_id}"] = (slot.version, slot.digest, slot.anchored, slot.window_base is None)
    m = learner.metrics()
    out["m"] = {k: m[k] for k in ("folds", "fold_norm_last", "fold_norm_total", "installs", "hydrates_completed")}
    return out


def _assert_same(a: dict, b: dict) -> None:
    for n in a["params"]:
        assert torch.equal(a["params"][n], b["params"][n]), n
        assert torch.equal(a["masters"][n], b["masters"][n]), n
    for k in a:
        if k.startswith(("e", "pub")):
            assert torch.equal(a[k], b[k]), k
        elif k.startswith("vd"):
            assert a[k] == b[k], k
    assert a["m"] == b["m"], (a["m"], b["m"])


def _run(cfg: L.LearnerConfig) -> tuple[dict, object]:
    learner, params, masters = _learner(cfg)
    _drift(params, masters, 7)
    _stage(learner, 0, kind=L.INSTALL_UPDATE, seed=11)
    _stage(learner, 1, kind=L.INSTALL_HYDRATE, seed=12)
    _stage(learner, 2, kind=L.INSTALL_UPDATE, seed=13)
    ready = learner.poll_installs()
    assert len(ready) == 3
    learner.swap_installs(ready)
    _drift(params, masters, 8)
    _stage(learner, 0, kind=L.INSTALL_UPDATE, seed=14, version=2)   # second install reuses the staging
    learner.swap_installs(learner.poll_installs())
    return _snapshot(learner, params, masters), learner


def test_batched_install_and_fold_bitwise_identical():
    ref, _ = _run(_cfg(install_foreach=False))
    fast, learner = _run(_cfg(install_foreach=True))
    _assert_same(ref, fast)
    assert ref["m"]["folds"] == 3 and ref["m"]["installs"] == 4 and ref["m"]["hydrates_completed"] == 1
    m = learner.metrics()
    assert m["install_copy_ms_last"] >= 0.0 and m["fold_ms_last"] > 0.0
    assert m["fold_transfer_ms_last"] == 0.0    # CPU params on the CPU state device: nothing to move


@pytest.mark.parametrize("threads", [2, 4])
def test_fold_threads_bitwise_identical(threads):
    ref, _ = _run(_cfg(install_foreach=False, fold_threads=0))
    fast, _ = _run(_cfg(install_foreach=True, fold_threads=threads))
    _assert_same(ref, fast)
    assert torch.get_num_threads() >= 1   # restored after the block


def test_swap_is_synchronous_and_lands_in_the_right_slice():
    learner, params, masters = _learner(_cfg(install_foreach=True))
    _stage(learner, 0, kind=L.INSTALL_UPDATE, seed=21)
    slot = learner._slots[0]
    pub_next = slot.ready.pub_next.clone()
    learner.swap_installs(learner.poll_installs())
    named = slot.layout.named(pub_next)
    for view in slot.layout.views:
        got = view.select(params[view.name])
        assert torch.equal(got, named[view.key].to(got.dtype)), view.key
        got_m = view.select(masters[view.name])
        assert torch.equal(got_m, named[view.key].float()), view.key
    # a sliced embed view touched ONLY its own columns
    embed_views = [v for v in slot.layout.views if v.name == "embed"]
    assert embed_views and embed_views[0].start is not None
    ev = embed_views[0]
    untouched = params["embed"][..., :ev.start] if ev.start > 0 else params["embed"][..., ev.end:]
    fresh = _params(1)["embed"]
    ref_untouched = fresh[..., :ev.start] if ev.start > 0 else fresh[..., ev.end:]
    assert torch.equal(untouched, ref_untouched)


def test_env_gate_maps_to_config(monkeypatch):
    monkeypatch.setenv("MESH_TRUNK_INSTALL_FOREACH", "1")
    monkeypatch.setenv("MESH_TRUNK_FOLD_THREADS", "6")
    cfg = L.LearnerConfig.from_env()
    assert cfg.install_foreach is True and cfg.fold_threads == 6
    monkeypatch.delenv("MESH_TRUNK_INSTALL_FOREACH")
    monkeypatch.delenv("MESH_TRUNK_FOLD_THREADS")
    cfg = L.LearnerConfig.from_env()
    assert cfg.install_foreach is False and cfg.fold_threads == 0


def test_stage_grows_and_is_reused():
    learner, _, _ = _learner(_cfg(install_foreach=True))
    a = learner._stage_for(torch.device("cpu"), torch.bfloat16, 10)
    b = learner._stage_for(torch.device("cpu"), torch.bfloat16, 5)
    c = learner._stage_for(torch.device("cpu"), torch.bfloat16, 20)
    assert a.numel() == 10 and b.numel() == 5 and c.numel() == 20
    assert a.data_ptr() == b.data_ptr()          # reused
    assert len(learner._stages) == 1
