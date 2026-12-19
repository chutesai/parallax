"""The lean fold's requantization gives the kit's codes and scales, bit for bit.

``mesh/runtime/expert_owner_host_requant.py`` against the kit's ``requantize_masters`` on inputs
built to hit every tie the pair selection and the element band can meet; then two real slot
workers, one plain and one lean, over twelve folds of one expert (a scale update at the eighth).
"""
from __future__ import annotations

import argparse
import math
import struct
import time
from pathlib import Path

import numpy as np
import pytest
import torch

import mesh.model.federated_relora as kit
from mesh.runtime import expert_owner_host as EOH
from mesh.runtime import expert_owner_host_merge as SM
from mesh.runtime import expert_owner_host_requant as RQ
from mesh.runtime import expert_owner_hosts as OH
from mesh.runtime.async_expert_state import ExpertStateKey
from mesh.runtime.federated_relora_evidence import encode_federated_head_evidence
from mesh.runtime.legacy_expert_profile import scale_1k_expert_lane_config

H = 0.0625


def _f32(x: float) -> float:
    return struct.unpack("f", struct.pack("f", x))[0]


def _master(gen, rows, cols, alpha, kind):
    """Masters with many exact ties: a few distinct magnitudes, zeros, the band's thresholds."""
    n = rows * cols
    if kind == "gauss":
        return torch.randn((rows, cols), generator=gen) * alpha
    lo, hi = alpha * ((1.0 - H) / 2.0), alpha * ((1.0 + H) / 2.0)
    levels = [0.0, -0.0, _f32(lo), _f32(hi), np.nextafter(np.float32(lo), np.float32(0)).item(),
              np.nextafter(np.float32(hi), np.float32(1)).item(), alpha * 0.5, alpha, alpha * 1.5, alpha * 0.75,
              alpha * 3.0, alpha * 0.25]
    if kind == "few":
        levels = [0.0, alpha, alpha * 1.5]
    if kind == "inf":
        levels = levels + [float("inf")]
    table = torch.tensor(levels, dtype=torch.float32)
    values = table[torch.randint(0, len(levels), (n,), generator=gen)]
    signs = torch.randint(0, 2, (n,), generator=gen).float() * 2 - 1
    return (values * signs).reshape(rows, cols)


def _prior(gen, n, kind):
    """Previous codes: legal 2:4 support, or (legacy) any number of nonzero pairs, or none."""
    codes = torch.randint(-1, 2, (n // 8, 4, 2), generator=gen).to(torch.int8)
    if kind == "legal":
        keep = torch.rand((n // 8, 4), generator=gen).argsort(dim=1)[:, :2]
        mask = torch.zeros((n // 8, 4), dtype=torch.bool).scatter_(1, keep, True)
        codes = codes * mask[:, :, None]
    elif kind == "zero":
        codes = torch.zeros_like(codes)
    return codes.reshape(-1)


def _call(fn, masters, alphas, prior, *, fold_number, permit=True, hysteresis=H, policy=None, scale_policy="macro_ema"):
    return fn([m.clone() for m in masters], list(alphas), scale_policy=scale_policy, scale_ema=0.9,
              scale_update_every=8, fold_number=fold_number, permit_scale_update=permit, ternary_24=True,
              previous_codes=None if prior is None else prior.clone(), hysteresis=hysteresis, policy=policy)


def _lean(counters):
    def fn(masters, old_alphas, **kw):
        return RQ.lean_requantize_masters(masters, old_alphas, kit_function=kit.requantize_masters,
                                          counters=counters, **kw)
    return fn


def _same(a, b):
    assert len(a[0]) == len(b[0]) and len(a[1]) == len(b[1])
    for x, y in zip(a[0], b[0], strict=True):
        assert x.dtype == y.dtype == torch.int8 and x.shape == y.shape
        assert torch.equal(x, y), f"{int((x != y).sum())} codes differ"
    for x, y in zip(a[1], b[1], strict=True):
        assert type(x) is type(y) is float
        assert struct.pack("d", x) == struct.pack("d", y)
    assert a[2]["scale_changed"] == b[2]["scale_changed"]
    assert a[2]["fold_hysteresis_margin"] == b[2]["fold_hysteresis_margin"]


@pytest.mark.parametrize("threads", [1, 2])
def test_the_lean_requantization_equals_the_kits_bit_for_bit(threads):
    before = torch.get_num_threads()
    torch.set_num_threads(threads)
    try:
        counters: dict = {}
        lean = _lean(counters)
        cases = refused = 0
        for seed in range(40):
            gen = torch.Generator().manual_seed(9000 + seed)
            shapes = [(64, 128), (128, 64)] if seed % 4 else [(256, 512), (512, 256)]   # the larger: 32,768 groups
            for kind in ("gauss", "ties", "few", "inf"):
                for prior_kind in ("legal", "legacy", "zero"):
                    alphas = [1.0 / 64.0, 0.037 + 0.001 * seed]
                    masters = [_master(gen, r, c, a, kind) for (r, c), a in zip(shapes, alphas)]
                    prior = _prior(gen, sum(m.numel() for m in masters), prior_kind)
                    for kw in (dict(fold_number=3), dict(fold_number=8), dict(fold_number=16, permit=False),
                               dict(fold_number=5, scale_policy="dynamic"), dict(fold_number=5, hysteresis=0.5)):
                        try:
                            want = _call(kit.requantize_masters, masters, alphas, prior, **kw)
                        except ValueError:
                            # an infinite master at a scale update: the kit refuses the scale; so must this
                            assert kind == "inf"
                            with pytest.raises(ValueError):
                                _call(lean, masters, alphas, prior, **kw)
                            refused += 1
                            continue
                        _same(want, _call(lean, masters, alphas, prior, **kw))
                        cases += 1
        assert cases + refused == 40 * 4 * 3 * 5 and refused == 40 * 3 * 2
        # every one of them was computed here; only the refused ones were handed to the kit
        assert counters == {"requantized_lean": cases, "requantized_by_the_kit": refused}
    finally:
        torch.set_num_threads(before)


def test_every_order_of_scores_and_incumbents_in_a_group_gives_the_kits_two_pairs():
    """All 3**4 patterns of equal, lower and higher scores times all 2**4 incumbencies (and the
    same with an infinite score): the comparison rule and the kit's two stable sorts agree."""
    for levels in ([0.0, 1.0, 2.0], [0.0, 1.0, float("inf")], [-0.0, 0.0, 1.0]):
        scores, incs = [], []
        for a in range(81):
            digits = [(a // 3 ** k) % 3 for k in range(4)]
            for b in range(16):
                scores.append([levels[d] for d in digits])
                incs.append([bool((b >> k) & 1) for k in range(4)])
        score = torch.tensor(scores, dtype=torch.float32)
        incumbent = torch.tensor(incs)
        priority = incumbent.to(torch.int8).argsort(dim=-1, descending=True, stable=True)
        ranked = score.gather(-1, priority).argsort(dim=-1, descending=True, stable=True)
        order = priority.gather(-1, ranked)
        want = torch.zeros_like(score, dtype=torch.bool)
        want.scatter_(-1, order[:, :2], True)
        got = RQ._top_two_of_four(score, incumbent)
        assert torch.equal(want, got)
        assert bool((got.sum(-1) == 2).all())


def test_what_is_not_covered_goes_to_the_kit_unchanged():
    gen = torch.Generator().manual_seed(77)
    masters = [_master(gen, 64, 64, 1 / 64, "ties"), _master(gen, 64, 64, 1 / 32, "gauss")]
    alphas = [1 / 64, 1 / 32]
    prior = _prior(gen, 2 * 64 * 64, "legal")
    counters: dict = {}
    lean = _lean(counters)

    def by_the_kit(**kw):
        n = counters.get("requantized_by_the_kit", 0)
        a = _call(kit.requantize_masters, kw.pop("masters", masters), kw.pop("alphas", alphas), kw.pop("prior", prior), **kw)
        return a, n

    # no hysteresis; no previous codes
    for kw in (dict(fold_number=3, hysteresis=0.0), dict(fold_number=3, prior=None, hysteresis=0.0)):
        a, n = by_the_kit(**dict(kw))
        kw2 = dict(kw)
        b = _call(lean, masters, alphas, kw2.pop("prior", prior), **kw2)
        _same(a, b)
        assert counters["requantized_by_the_kit"] == n + 1 and "quant_near_zero_mass" in b[2]
    # a master with a value that is not a number: the kit's own result, whatever it is
    bad = [masters[0].clone(), masters[1]]
    bad[0][3, 5] = float("nan")
    n = counters["requantized_by_the_kit"]
    a = _call(kit.requantize_masters, bad, alphas, prior, fold_number=3)
    b = _call(lean, bad, alphas, prior, fold_number=3)
    _same(a, b)
    assert counters["requantized_by_the_kit"] == n + 1
    # per-row scales (a tensor of scales)
    rows = [torch.full((64,), 1 / 64), torch.full((64,), 1 / 32)]
    n = counters["requantized_by_the_kit"]
    a = kit.requantize_masters([m.clone() for m in masters], [r.clone() for r in rows], scale_policy="macro_ema",
                               scale_ema=0.9, scale_update_every=8, fold_number=3, permit_scale_update=True,
                               ternary_24=True, previous_codes=prior.clone(), hysteresis=H, policy=None)
    b = lean([m.clone() for m in masters], [r.clone() for r in rows], scale_policy="macro_ema",
             scale_ema=0.9, scale_update_every=8, fold_number=3, permit_scale_update=True,
             ternary_24=True, previous_codes=prior.clone(), hysteresis=H, policy=None)
    for x, y in zip(a[0], b[0], strict=True):
        assert torch.equal(x, y)
    for x, y in zip(a[1], b[1], strict=True):
        assert torch.equal(x, y)
    assert counters["requantized_by_the_kit"] == n + 1
    # a policy with the least-squares refresh
    from mesh.model.quantizer_policy import QuantizerPolicy

    n = counters["requantized_by_the_kit"]
    _call(lean, masters, alphas, prior, fold_number=3, policy=QuantizerPolicy(ls_refresh=True, ls_bound=0.01, support_decay=0.0))
    assert counters["requantized_by_the_kit"] == n + 1
    # and the slot's own policy is covered
    n = counters.get("requantized_lean", 0)
    out = _call(lean, masters, alphas, prior, fold_number=3, policy=QuantizerPolicy(ls_refresh=False, ls_bound=0.01, support_decay=0.0))
    assert counters["requantized_lean"] == n + 1
    assert math.isnan(out[2]["quant_residual_norm"]) and math.isnan(out[2]["master_norm"])
    assert "fold_flip_total" not in out[2] and "quant_near_threshold_frac" not in out[2]


SLOTS, SLOT, WIRE_EXPERT = 2, 1, 5


def _worker(tmp_path: Path, monkeypatch, *, name: str, merge: str, lean: bool) -> EOH.SlotWorker:
    cfg = scale_1k_expert_lane_config(sample_k=0, owner_host_slots=SLOTS, poll_auth=True, reanchor_lag=3)
    cfg["env"]["MESH_EVL_OWNER_HOST_QUORUM"] = "6"
    if lean:
        cfg["env"][SM.SEALED_FOLD_LEAN] = "1"
    ro = {"run_id": "cd" * 16, "model": {"shape_id": "fine3_p2_e8_k2_d128_cpu", "adapter_rank": 8},
          "legacy_trunk_home": {"relays": ["127.0.0.1:1"], "expert_lane_config": cfg}}
    monkeypatch.setattr(OH, "_load_run_object", lambda _p, **_kw: ro)
    w = EOH.SlotWorker(argparse.Namespace(
        slot=SLOT, term=1, state_dir=str(tmp_path / name / "state"), work_dir=str(tmp_path / name / "work"),
        run_object="unused", etcd="127.0.0.1:1", relay="127.0.0.1:1", relay_region="r0",
        host_key_dir=str(tmp_path / name / "key"), threads=1, status_period_s=2.0, replay_fold_timeout_s=30.0,
        checkpoint_every_folds=0, checkpoint_every_s=0.0, journal_history="keep", merge=merge,
    ))
    w.build()
    w.replay_journal()
    w.journal.open_for_append()
    return w


def test_a_lean_and_a_kit_slot_worker_make_the_same_twelve_versions_across_a_scale_update(tmp_path: Path, monkeypatch):
    a = _worker(tmp_path, monkeypatch, name="kit", merge="kit", lean=False)
    b = _worker(tmp_path, monkeypatch, name="lean", merge="stream", lean=True)
    try:
        width = 2 * a.shape["rank"] * (a.shape["inter"] + a.shape["d_in"])
        j = (WIRE_EXPERT - SLOT) // SLOTS
        scales_seen = set()
        for version in range(12):
            st = a._state(0, WIRE_EXPERT)
            assert st.checksum == b._state(0, WIRE_EXPERT).checksum, version
            for n in range(6):
                gen = torch.Generator().manual_seed(n * 31 + version)
                vec = (torch.randn(width, generator=gen) * 0.8).to(torch.bfloat16)
                art = encode_federated_head_evidence(
                    vec, run_id=a.run_id, membership_epoch=0, key=ExpertStateKey(0, WIRE_EXPERT), composer_id=20_000 + n,
                    base_version=version, base_checksum=st.checksum, snapshot_sequence=version + 1, source_step=version + 1,
                    assignment_count=100 + n, total_assignment_count=100 + n, codec=a.policy.evidence_codec,
                    semantics=a.policy.evidence_semantics, adapter_scaling="rslora",
                ).artifact
                for w in (a, b):
                    assert "admitted" in str(EOH._ControllerView(w).receive_evidence(20_000 + n, art)).lower()
            for w in (a, b):
                w.step += 1
                seen, bumped, dl = len(w.folds), time.monotonic(), time.monotonic() + 30
                while time.monotonic() < dl and int(w._state(0, WIRE_EXPERT, checksum=False).base_version) <= version:
                    if len(w.folds) > seen or time.monotonic() - bumped >= 0.3:
                        seen, bumped = len(w.folds), time.monotonic()
                        w.step += 1
                    w._drive()
                    time.sleep(0.005)
                assert int(w._state(0, WIRE_EXPERT).base_version) == version + 1
            sa, sb = a._state(0, WIRE_EXPERT), b._state(0, WIRE_EXPERT)
            assert sa.checksum == sb.checksum and torch.equal(sa.codes, sb.codes), version
            # the published version of this fold, byte for byte
            pa = a._replay_artifacts.get(f"moe0.expert{WIRE_EXPERT}")
            pb = b._replay_artifacts.get(f"moe0.expert{WIRE_EXPERT}")
            assert pa is not None and pb is not None and pa.to_bytes() == pb.to_bytes(), version
            for name in ("masters_up", "masters_dn"):
                x, y = getattr(a.runtimes[0].state, name)[j], getattr(b.runtimes[0].state, name)[j]
                assert np.array_equal(x.numpy().view(np.uint32), y.numpy().view(np.uint32)), (name, version)
            for name in ("a_up", "a_dn"):
                x, y = getattr(a.runtimes[0].state, name)[j], getattr(b.runtimes[0].state, name)[j]
                assert torch.equal(x, y), (name, version)
                scales_seen.add((name, float(x)))
        assert len(scales_seen) > 2                       # the scales did change (the eighth fold)
        counters = b.bridge.coordinator._lean_fold_counters
        assert counters.get("requantized_lean", 0) >= 12 and "requantized_by_the_kit" not in counters, counters
        assert kit.requantize_masters.__module__ == "mesh.model.federated_relora"      # back in place
    finally:
        for w in (a, b):
            w.controller.close()
            w.journal.close()
