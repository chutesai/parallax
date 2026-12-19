"""Failing-first tests for Commit 1 (84fa67ae8 fixed): trunk install/fold/offer/live-digest hot path."""
from __future__ import annotations

import time
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest
import torch

from mesh.control import trunk_authority as ta
from mesh.runtime import trunk_client
from mesh.runtime.canonical_root import fragment_state_digest, tensor_digest
from mesh.runtime.coupled_sparse_rda import CoupledSparseRDAConfig, assign_balanced_tensor_views
from mesh.runtime.legacy_trunk_binding import (
    SparkLegacyTrunkAdapter,
    learner_config_from_policy,
)
from mesh.runtime.trunk_syncer import learner as L
from mesh.wire.status import DynError


def test_learner_config_from_policy_preserves_defaults_and_validates_signed_keys():
    # Default policy must preserve pre-commit behaviour: fold_threads=0, install_foreach=False.
    cfg = learner_config_from_policy({})
    assert cfg.fold_threads == 0
    assert cfg.install_foreach is False

    # Permitted signed policy keys must pass trunk_authority.validate()
    policy = ta.lambda_profile_policy(
        run_id="test-fold-threads-key",
        relays=["127.0.0.1:9999"],
        install_mode="safe_point_journaled",
        auth_mode="fleet_ed25519",
    )
    policy["fold_threads"] = 4
    policy["live_digest_compare"] = True
    validated = ta.validate({"trunk_authority": ta.LEGACY_HOME, "legacy_trunk_home": policy})
    assert validated["fold_threads"] == 4
    assert validated["live_digest_compare"] is True

    cfg_on = learner_config_from_policy(validated)
    assert cfg_on.fold_threads == 4

    # Invalid values must fail closed in validate()
    bad_ft = dict(policy, fold_threads=-1)
    with pytest.raises(DynError):
        ta.validate({"trunk_authority": ta.LEGACY_HOME, "legacy_trunk_home": bad_ft})
    bad_ft_bool = dict(policy, fold_threads=True)
    with pytest.raises(DynError):
        ta.validate({"trunk_authority": ta.LEGACY_HOME, "legacy_trunk_home": bad_ft_bool})
    bad_ldc = dict(policy, live_digest_compare="yes")
    with pytest.raises(DynError):
        ta.validate({"trunk_authority": ta.LEGACY_HOME, "legacy_trunk_home": bad_ldc})


def test_fold_does_not_touch_torch_num_threads_when_fold_threads_is_zero():
    shapes = {"w0": (16, 16)}
    views = assign_balanced_tensor_views(shapes, 1)

    def _run_fold(fold_threads: int) -> list[int]:
        g = torch.Generator().manual_seed(7)
        params = {"w0": (torch.randn(16, 16, generator=g) * 0.1).to(torch.bfloat16)}

        class _T:
            def poll_records(self, *a, **k):
                return []

        cfg = L.LearnerConfig(
            H=2,
            tau=1,
            fold_on_install=True,
            anchor_windows=True,
            install_foreach=False,
            fold_threads=fold_threads,
            state_device="cpu",
            csrda=CoupledSparseRDAConfig(),
            require_adapter=False,
        )
        learner = L.TrunkLearner(
            fragments=views,
            params=params,
            node_id=1,
            incarnation=1,
            is_owner=False,
            cfg=cfg,
            transport=_T(),
            device="cpu",
            install_fn=lambda pub, blob: pub,
        )
        with torch.no_grad():
            params["w0"].add_(torch.full_like(params["w0"], 0.05))
        calls: list[int] = []
        real_set = torch.set_num_threads

        def spy_set(n: int) -> None:
            calls.append(int(n))
            real_set(n)

        with mock.patch("torch.set_num_threads", side_effect=spy_set):
            learner._fold_progress(learner._slots[0])
        return calls

    assert _run_fold(0) == [], "fold_threads=0 must never call process-wide torch.set_num_threads"
    calls_on = _run_fold(2)
    assert calls_on and calls_on[0] == 2


def test_fragment_digest_zero_copy_bit_exact_across_dtypes_and_ranks():
    torch.manual_seed(7)
    tensors = {
        "bf16_2d": torch.randn(32, 64, dtype=torch.bfloat16),
        "fp16_1d": torch.randn(17, dtype=torch.float16),
        "fp32_scalar": torch.tensor(3.25, dtype=torch.float32),
        "fp32_3d": torch.randn(2, 3, 4, dtype=torch.float32),
        "bf16_empty": torch.empty(0, dtype=torch.bfloat16),
    }
    expected = fragment_state_digest([
        (name, tensor_digest(trunk_client.tensor_bytes(t), dtype=str(t.dtype), shape=tuple(t.shape)))
        for name, t in tensors.items()
    ])
    with mock.patch.object(
        trunk_client,
        "tensor_bytes",
        side_effect=AssertionError("fragment_digest_of must hash zero-copy without tensor_bytes allocation"),
    ):
        actual = trunk_client.fragment_digest_of(tensors)
    assert actual == expected


def _make_spark_adapter(tmp_path: Path, *, live_digest_compare: bool | None = None):
    torch.manual_seed(11)
    model = torch.nn.Sequential(
        torch.nn.Linear(32, 32, bias=False),
        torch.nn.Linear(32, 32, bias=False),
    )
    with torch.no_grad():
        for p in model.parameters():
            p.data = p.data.to(torch.bfloat16)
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
        install_foreach=True,
        fold_threads=0,
        state_device="cpu",
        csrda=CoupledSparseRDAConfig(),
        require_adapter=False,
    )
    journal_path = tmp_path / f"trunk_install_journal_{live_digest_compare}.jsonl"
    kwargs = {}
    if live_digest_compare is not None:
        kwargs["live_digest_compare"] = live_digest_compare
    return SparkLegacyTrunkAdapter(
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
        **kwargs,
    )


def test_install_journal_live_digest_default_independent_and_corruption_refusal(tmp_path: Path):
    # 1. Default adapter (live_digest_compare=False) MUST run independent live_digest hash
    adapter_default = _make_spark_adapter(tmp_path)
    try:
        slot = adapter_default.learner._slots[0]
        pub_next = (torch.randn(slot.layout.numel) * 0.1).to(torch.bfloat16)
        expected_digest = slot.layout.digest(pub_next)
        with slot.lock:
            slot.window_base = {
                v.key: v.select(adapter_default.learner._aliases[0][v.name]).detach().clone()
                for v in slot.layout.views
            }
            slot.ready = L._Ready(
                pub_next=pub_next,
                version=1,
                digest=expected_digest,
                kind=L.INSTALL_UPDATE,
                ready_at=time.monotonic(),
            )
        calls = 0
        orig_live_digest = adapter_default.live_digest

        def spy_live_digest(fid: int) -> str:
            nonlocal calls
            calls += 1
            return orig_live_digest(fid)

        with mock.patch.object(adapter_default, "live_digest", side_effect=spy_live_digest):
            installed = adapter_default.swap_ready_installs(step=1)
        assert len(installed) == 1
        assert calls == 1, "default mode must compute independent live_digest hash"
        assert adapter_default.install_history[-1]["live_digest"] == expected_digest

        # Corrupt one element in the live tensor -> independent hash refuses (digest mismatch)
        first_view = slot.layout.views[0]
        live_slice = first_view.select(adapter_default.params[first_view.name])
        with torch.no_grad():
            live_slice.view(torch.int16).reshape(-1)[0] ^= 1
        corrupted_ind = adapter_default._verified_live_digest(0, expected_digest)
        assert corrupted_ind != expected_digest
        assert corrupted_ind == orig_live_digest(0)

        # Even if slot.pub were ALSO corrupted identically, independent hash still catches it
        with torch.no_grad():
            slot.layout.named(slot.pub)[first_view.key].view(torch.int16).reshape(-1)[0] ^= 1
        assert adapter_default._verified_live_digest(0, expected_digest) != expected_digest
    finally:
        adapter_default.stop()

    # 2. Opt-in adapter (live_digest_compare=True) avoids full rehash on happy path
    #    and STILL refuses when any single element/bit of the live tensor is corrupted.
    adapter_fast = _make_spark_adapter(tmp_path, live_digest_compare=True)
    try:
        slot = adapter_fast.learner._slots[0]
        pub_next = (torch.randn(slot.layout.numel) * 0.1).to(torch.bfloat16)
        expected_digest = slot.layout.digest(pub_next)
        with slot.lock:
            slot.window_base = {
                v.key: v.select(adapter_fast.learner._aliases[0][v.name]).detach().clone()
                for v in slot.layout.views
            }
            slot.ready = L._Ready(
                pub_next=pub_next,
                version=1,
                digest=expected_digest,
                kind=L.INSTALL_UPDATE,
                ready_at=time.monotonic(),
            )
        with mock.patch.object(
            adapter_fast,
            "live_digest",
            side_effect=AssertionError("live_digest_compare=True must verify bit-equality without full rehash"),
        ):
            installed = adapter_fast.swap_ready_installs(step=1)
        assert len(installed) == 1
        assert adapter_fast.install_history[-1]["live_digest"] == expected_digest
        assert adapter_fast.live_digest(0) == expected_digest

        # Corrupt one element in the live tensor -> fast compare MUST refuse and return real live_digest
        first_view = slot.layout.views[0]
        live_slice = first_view.select(adapter_fast.params[first_view.name])
        with torch.no_grad():
            live_slice.view(torch.int16).reshape(-1)[0] ^= 1
        corrupted_fast = adapter_fast._verified_live_digest(0, expected_digest)
        assert corrupted_fast != expected_digest
        assert corrupted_fast == adapter_fast.live_digest(0)
    finally:
        adapter_fast.stop()


def test_fold_and_offer_batched_bitwise_identical():
    shapes = {"embed": (32, 64), "w0": (32, 32), "w1": (16, 32)}
    views = assign_balanced_tensor_views(shapes, 2, split_last_dim_names=("embed",))

    def _make(install_foreach: bool, fold_threads: int):
        g = torch.Generator().manual_seed(123)
        params = {n: (torch.randn(s, generator=g) * 0.1).to(torch.bfloat16) for n, s in shapes.items()}

        class _T:
            def poll_records(self, *a, **k):
                return []

        cfg = L.LearnerConfig(
            H=2,
            tau=1,
            fold_on_install=True,
            anchor_windows=True,
            install_foreach=install_foreach,
            fold_threads=fold_threads,
            state_device="cpu",
            csrda=CoupledSparseRDAConfig(),
            require_adapter=False,
        )
        learner = L.TrunkLearner(
            fragments=views,
            params=params,
            node_id=1,
            incarnation=1,
            is_owner=False,
            cfg=cfg,
            transport=_T(),
            device="cpu",
            sensitive_names=("embed",),
            install_fn=lambda pub, blob: pub,
        )
        return learner, params

    ref, ref_p = _make(False, 0)
    opt, opt_p = _make(True, 2)

    g = torch.Generator().manual_seed(456)
    with torch.no_grad():
        for name in shapes:
            d = (torch.randn(shapes[name], generator=g) * 0.05).to(torch.bfloat16)
            ref_p[name].add_(d)
            opt_p[name].add_(d)

    ref.on_step_completed(2, 128)
    opt.on_step_completed(2, 128)

    # Check offer snapshots are bitwise identical
    for fid in range(2):
        r_wb = ref._slots[fid].window_base
        o_wb = opt._slots[fid].window_base
        assert (r_wb is None) == (o_wb is None)
        if r_wb is not None:
            for k in r_wb:
                assert torch.equal(r_wb[k].view(torch.int16), o_wb[k].view(torch.int16))

    # Stage identical update and swap
    for fid in range(2):
        g2 = torch.Generator().manual_seed(789 + fid)
        pub_next = (torch.randn(ref._slots[fid].layout.numel, generator=g2) * 0.1).to(torch.bfloat16)
        dig = ref._slots[fid].layout.digest(pub_next)
        for lrn in (ref, opt):
            slot = lrn._slots[fid]
            with slot.lock:
                slot.ready = L._Ready(pub_next=pub_next.clone(), version=1, digest=dig, kind=L.INSTALL_UPDATE, ready_at=0.0)

    ref.swap_installs(ref.poll_installs())
    opt.swap_installs(opt.poll_installs())

    for fid in range(2):
        assert torch.equal(ref._slots[fid].e, opt._slots[fid].e)
        assert ref.digest(fid) == opt.digest(fid)
    assert ref.metrics()["fold_norm_last"] == opt.metrics()["fold_norm_last"]
