"""Unit tests for the legacy trunk home run-policy gate and native Spark/MLX adapters."""
from __future__ import annotations

import copy
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from mesh.control import schema as S
from mesh.control import trunk_authority as ta
from mesh.node_supervisor.status_codes import ConfigError
from mesh.participant.backends import base as backend_base
from mesh.participant.backends import mlx as mlx_backend
from mesh.participant.backends import spark as spark_backend
from mesh.runtime.coupled_sparse_rda import CoupledSparseRDAConfig
from mesh.runtime.legacy_trunk_binding import (
    LegacyTrunkClientAdapter,
    MLXLegacyTrunkAdapter,
    SparkLegacyTrunkAdapter,
    attach_legacy_trunk_adapter,
    build_trunk_fragments,
    canonical_to_mlx_name,
    extract_mlx_trunk_params,
    extract_spark_trunk_params,
    learner_config_from_policy,
    mlx_to_canonical_name,
    reset_mlx_optimizer_slices,
    reset_spark_optimizer_slices,
)
from mesh.runtime.trunk_client import encode_state_blob
from mesh.runtime.trunk_syncer.learner import LearnerConfig
from mesh.wire.status import DynError, DynStatus as D


class _SmallNativeModel(torch.nn.Module):
    """Minimal model matching Fine3Model trunk + adapter parameter naming."""

    def __init__(self, d: int = 32, h: int = 64, vocab: int = 64):
        super().__init__()
        self.embed = torch.nn.Embedding(vocab, d)
        self.lm_head = torch.nn.Linear(d, vocab, bias=False)
        self.lm_head.weight = self.embed.weight  # tied like Fine3Model
        self.layers = torch.nn.ModuleList([torch.nn.Module()])
        self.layers[0].norm = torch.nn.LayerNorm(d, elementwise_affine=True)
        self.layers[0].q_proj = torch.nn.Linear(d, d, bias=False)
        self.layers[0].k_proj = torch.nn.Linear(d, d, bias=False)
        self.layers[0].shared_experts = torch.nn.ModuleList([torch.nn.Module()])
        self.layers[0].shared_experts[0].up_proj = torch.nn.Linear(d, h, bias=False)
        self.layers[0].shared_experts[0].down_proj = torch.nn.Linear(h, d, bias=False)
        self.layers[0].router = torch.nn.Module()
        self.layers[0].router.gate = torch.nn.Linear(d, 4, bias=False)
        self.layers[0].router.expert_bias = torch.nn.Parameter(torch.zeros(4), requires_grad=False)
        self.layers[0].router.register_buffer("qb_beta", torch.zeros(4))
        self.layers[0].packed = torch.nn.Module()
        self.layers[0].packed.up_A = torch.nn.Parameter(torch.zeros(4, 4, d))
        self.final_norm = torch.nn.LayerNorm(d, elementwise_affine=True)


class _DummySparkTarget:
    def __init__(self, model: torch.nn.Module, optimizer, *, optimized_recipe: bool = True):
        self.model = model
        self.optimized_recipe = optimized_recipe
        self.state_objects = {"trunk_optimizer": optimizer}
        self.coordinator = SimpleNamespace(runtimes=[])
        self.bindings = self
        self.native = self
        self.boundary_checks = 0

    def require_optimizer_boundary(self):
        self.boundary_checks += 1


class _DummyMLXSession:
    """CPU-runnable MLX ResidentSession double matching exact naming & immutable swap."""

    def __init__(self, model: _SmallNativeModel):
        params = {}
        for name, p in model.named_parameters():
            if ".packed." in name or not p.requires_grad:
                continue
            mlx_name = canonical_to_mlx_name(name)
            params[mlx_name] = p.detach().cpu().numpy().copy()
        params["layers.0.experts.up_A"] = np.zeros((4, 4, 32), dtype=np.float32)
        self.model = SimpleNamespace(params=params, beta={0: np.zeros(4, dtype=np.float32)})
        self.optimizer_state = {
            k: {
                "m": np.ones_like(v),
                "v": np.ones_like(v),
                "step": np.array(5, dtype=np.int64),
            }
            for k, v in params.items()
        }
        self._lock = None
        self.commits = 0

    def _commit_guard(self):
        session = self

        class _Ctx:
            def __enter__(self):
                session.commits += 1
                return self

            def __exit__(self, *exc):
                return False

        return _Ctx()


class _NullTransport:
    def send(self, env, packets):
        return None

    def fetch_records(self, fragment_id, since_version, with_blobs=True):
        return []

    def head(self, fragment_id):
        return None

    def fetch_absolute(self, fragment_id, version=None):
        raise RuntimeError("unused")


def _sample_legacy_policy(**overrides):
    cfg = {
        "v": 1,
        "run_id": "test-legacy-run",
        "relays": ["127.0.0.1:9500"],
        "n_fragments": 4,
        "H": 4,
        "tau": 1,
        "density_schedule": "0:0.125",
        "sensitive_density": "0.125",
        "router_family": False,
        "anchor_windows": True,
        "fold_on_install": True,
        "schedule_by_version": True,
        "p1_partial": False,
    }
    cfg.update(overrides)
    return cfg


def test_trunk_authority_policy_validation():
    assert ta.optional({}) is None
    assert S.trunk_authority_of({}) is None
    assert S.legacy_trunk_home_enabled({}) is False

    # Config without trunk_authority must fail closed
    with pytest.raises(DynError) as exc:
        ta.optional({"legacy_trunk_home": _sample_legacy_policy()})
    assert exc.value.status == D.REFUSED_POLICY

    # trunk_authority without legacy_trunk_home must fail closed
    with pytest.raises(DynError) as exc:
        ta.optional({"trunk_authority": "legacy_home"})
    assert exc.value.status == D.REFUSED_POLICY

    # Valid run policy
    ro = {"trunk_authority": "legacy_home", "legacy_trunk_home": _sample_legacy_policy()}
    assert S.trunk_authority_of(ro) == "legacy_home"
    assert S.legacy_trunk_home_enabled(ro) is True

    # Unknown fields rejected
    bad = copy.deepcopy(ro)
    bad["legacy_trunk_home"]["bogus"] = 1
    with pytest.raises(DynError) as exc:
        ta.optional(bad)
    assert exc.value.status == D.REFUSED_POLICY

    # router_family requires n_fragments >= 2
    bad2 = copy.deepcopy(ro)
    bad2["legacy_trunk_home"]["router_family"] = True
    bad2["legacy_trunk_home"]["n_fragments"] = 1
    with pytest.raises(DynError) as exc:
        ta.optional(bad2)
    assert exc.value.status == D.REFUSED_POLICY


def test_hardware_argv_and_select_backend_threading():
    # Default argv unchanged (no --trunk-authority)
    default_spark = backend_base.hardware_argv(
        "spark-gb10-128", "fine3_p12_e64_k6_f14080", optimized_recipe=True
    )
    assert "--trunk-authority" not in default_spark

    legacy_spark = backend_base.hardware_argv(
        "spark-gb10-128", "fine3_p12_e64_k6_f14080",
        optimized_recipe=True, trunk_authority="legacy_home",
    )
    assert legacy_spark[-2:] == ["--trunk-authority", "legacy_home"]
    assert legacy_spark == spark_backend.hardware_argv(
        "spark-gb10-128", "fine3_p12_e64_k6_f14080",
        optimized_recipe=True, trunk_authority="legacy_home",
    )

    legacy_mlx = backend_base.hardware_argv(
        "m5max-128", "fine3_f7168_k10", trunk_authority="legacy_home"
    )
    assert legacy_mlx[-2:] == ["--trunk-authority", "legacy_home"]
    assert legacy_mlx == mlx_backend.hardware_argv(
        "m5max-128", "fine3_f7168_k10", trunk_authority="legacy_home"
    )

    with pytest.raises(ConfigError):
        backend_base.hardware_argv("spark-gb10-128", "fine3_f7168_k10", trunk_authority="bogus")


def test_attach_fails_closed_without_authenticated_policy():
    model = _SmallNativeModel()
    opt = torch.optim.AdamW([p for n, p in model.named_parameters() if p.requires_grad and ".packed." not in n], lr=1e-3)
    spark_target = _DummySparkTarget(model, opt, optimized_recipe=True)
    with pytest.raises(DynError) as exc:
        attach_legacy_trunk_adapter(
            spark_target,
            backend="cuda",
            run_object={},
            participant_id="0",
            incarnation=1,
            transport=_NullTransport(),
            start=False,
        )
    assert exc.value.status == D.REFUSED_POLICY


def test_spark_and_mlx_share_identical_canonical_layouts_and_digests():
    torch.manual_seed(7)
    model = _SmallNativeModel()
    opt = torch.optim.AdamW([p for n, p in model.named_parameters() if p.requires_grad and ".packed." not in n], lr=1e-3)
    spark_target = _DummySparkTarget(model, opt, optimized_recipe=True)
    mlx_session = _DummyMLXSession(model)

    ro = {
        "trunk_authority": "legacy_home",
        "legacy_trunk_home": _sample_legacy_policy(n_fragments=4, H=4),
    }
    spark_adapter = attach_legacy_trunk_adapter(
        spark_target, backend="cuda", run_object=ro,
        participant_id="0", incarnation=1, transport=_NullTransport(), start=False,
    )
    mlx_adapter = attach_legacy_trunk_adapter(
        mlx_session, backend="mlx-metal", run_object=ro,
        participant_id="1", incarnation=1, transport=_NullTransport(), start=False,
    )

    assert set(spark_adapter.params) == set(mlx_adapter.shadow)
    assert "layers.0.shared_experts.0.up_proj.weight" in mlx_adapter.shadow
    assert mlx_to_canonical_name("layers.0.shared_up.weight") == "layers.0.shared_experts.0.up_proj.weight"
    assert canonical_to_mlx_name("layers.0.shared_experts.0.down_proj.weight") == "layers.0.shared_down.weight"
    assert spark_adapter.pub_digests() == mlx_adapter.pub_digests()
    assert spark_adapter.live_digests() == mlx_adapter.live_digests()

    # Verify optimizer reset hooks zero optimizer state on hydrate
    for p in model.parameters():
        if p.requires_grad:
            p.grad = torch.ones_like(p)
    opt.step()
    touched_spark = reset_spark_optimizer_slices(opt, spark_adapter.params, spark_adapter.fragments[0])
    assert touched_spark > 0
    touched_mlx = reset_mlx_optimizer_slices(mlx_session, mlx_adapter._canon_to_mlx, mlx_adapter.fragments[0])
    assert touched_mlx > 0


def test_legacy_trunk_client_adapter_applies_composed_state_to_spark_and_mlx(tmp_path):
    torch.manual_seed(11)
    model = _SmallNativeModel()
    opt = torch.optim.AdamW([p for n, p in model.named_parameters() if p.requires_grad and ".packed." not in n], lr=1e-3)
    spark_target = _DummySparkTarget(model, opt, optimized_recipe=False)
    mlx_session = _DummyMLXSession(model)

    spark_client = LegacyTrunkClientAdapter(
        spark_target,
        backend="cuda",
        journal_dir=tmp_path / "spark_journal",
        node_id=0,
        incarnation=1,
        run_epoch=0,
        config_digest="cfg-test",
        roster_epoch=0,
        n_fragments=2,
        config=CoupledSparseRDAConfig(pull_lr=1.0),
        require_pinned_numeric_abi=False,
    )
    mlx_client = LegacyTrunkClientAdapter(
        mlx_session,
        backend="mlx-metal",
        journal_dir=tmp_path / "mlx_journal",
        node_id=1,
        incarnation=1,
        run_epoch=0,
        config_digest="cfg-test",
        roster_epoch=0,
        n_fragments=2,
        config=CoupledSparseRDAConfig(pull_lr=1.0),
        require_pinned_numeric_abi=False,
    )
    try:
        assert spark_client.client.root.hash == mlx_client.client.root.hash
        # Build a composed state payload for fragment 0 with shifted weights
        from mesh.runtime.trunk_client import ComposedPayload
        from mesh.runtime.canonical_root import ChainRecord, UPDATE, GENESIS_PREV, blake

        st0 = spark_client.client._states[0].clone()
        for k in st0.references:
            st0.references[k].add_(0.25)
        blob = encode_state_blob(0, st0.tensors())
        new_digest = st0.digest()
        pre_digest = spark_client.client._states[0].digest()
        rec = ChainRecord(
            run_epoch=0,
            fragment_id=0,
            seq=1,
            kind=UPDATE,
            term=0,
            prev_hash=GENESIS_PREV,
            base_root_hash=spark_client.client.root.hash,
            pre_digest=pre_digest,
            post_digest=new_digest,
            delta_cid="cid-composed",
            delta_digest=blake(b"composed"),
            contributors=(0,),
            offer_ids=("offer-1",),
            aggregation={"mode": "csrda"},
            reason="ok",
        )
        spark_client.client.apply_composed(0, [rec], blob)
        mlx_client.client.apply_composed(0, [rec], blob)
        assert spark_client.installs_applied == 1
        assert mlx_client.installs_applied == 1
        assert spark_client.client.root.hash == mlx_client.client.root.hash
        assert mlx_session.commits >= 1
        # Verify MLX live params match Spark live params bit-for-bit after install
        for canon, sp in spark_client._live_params.items():
            mx_arr = mlx_session.model.params[canonical_to_mlx_name(canon)]
            np.testing.assert_allclose(sp.detach().cpu().numpy(), mx_arr, rtol=0.0, atol=0.0)
    finally:
        spark_client.close()
        mlx_client.close()


def test_select_backend_threads_trunk_authority_from_authenticated_run_object():
    from mesh.node_supervisor.seams import TargetPolicy

    policy = TargetPolicy(
        version=2,
        capacity_class="spark-gb10-128",
        backend="cuda",
        rank_count=1,
        accelerator_count=1,
    )
    ro = {
        "v": 2,
        "run_genesis_id": "1" * 64,
        "run_id": "2" * 64,
        "lineage_id": "3" * 64,
        "rank_count": 1,
        "execution_profile": "production",
        "allowed_capacity_classes": ["spark-gb10-128"],
        "model": {
            "shape_id": "fine3_p12_e64_k6_f14080",
            "optimized_recipe": True,
            "ordered_reductions": False,
        },
        "trunk_authority": "legacy_home",
        "legacy_trunk_home": _sample_legacy_policy(),
    }
    cert = {
        "capacity_class": "spark-gb10-128",
        "run_genesis_id": "1" * 64,
        "run_id": "2" * 64,
        "lineage_id": "3" * 64,
        "participant_id": "a" * 64,
        "incarnation": 1,
    }
    session = SimpleNamespace(
        keeper=SimpleNamespace(current=lambda: SimpleNamespace(run_object=ro)),
        join=SimpleNamespace(certificate=cert),
    )
    result = SimpleNamespace(
        _participant_session=session,
        run_genesis_id="1" * 64,
        run_id="2" * 64,
        lineage_id="3" * 64,
        participant_id="a" * 64,
        incarnation=1,
        rank_env={"MESH_TEST": "1"},
    )
    launch = backend_base.select_backend(policy, result)
    assert "--optimized-recipe" in launch.argv
    assert "--trunk-authority" in launch.argv
    idx = launch.argv.index("--trunk-authority")
    assert launch.argv[idx + 1] == "legacy_home"

    # Without trunk_authority, the flag is omitted so legacy_home cannot activate by accident
    ro_default = copy.deepcopy(ro)
    ro_default.pop("trunk_authority")
    ro_default.pop("legacy_trunk_home")
    session_default = SimpleNamespace(
        keeper=SimpleNamespace(current=lambda: SimpleNamespace(run_object=ro_default)),
        join=SimpleNamespace(certificate=cert),
    )
    result_default = SimpleNamespace(**{**result.__dict__, "_participant_session": session_default})
    launch_default = backend_base.select_backend(policy, result_default)
    assert "--trunk-authority" not in launch_default.argv
