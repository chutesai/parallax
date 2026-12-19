"""Comprehensive Session-12 verification tests for the legacy trunk home launch path.

Covers:
  - P0-1: Real SparkAttachment + SparkBackend + LearnerBindings unwrap & safe-point lock.
  - P1-1: Full lambda sealed successor profile (eight-bee-successor-v4), dense GDN2 scalar sync.
  - P1-2: Router family ON across steps (process-lifetime env, RAVG1 packets, Spark/MLX parity).
  - P1-4: Learner TrunkLearner checkpoint snapshot/restore + multi-relay home checkpoint/restart.
  - P1-5: Fail-closed Ed25519 fleet authentication for submits, leases/re-claims, and installs.
  - P1-6: Real MLX (CPU device) partial-pull perf fix and Mac-Spark digest equality after installs.
  - P1-7: Fail-closed refusal of incompatible replay/ordered modes + safe-point install journal.
  - P1-8: Real SparkAttachment + LearnerBindings expert adapter unwrap.
  - P2:   Adapter-exclusion optimizer ID assertion & sensitive-name class parity.
"""
from __future__ import annotations

import json
import os
import socket
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from mesh.control import trunk_authority as ta
from mesh.data.fleet_stream import CorpusIdentity
from mesh.node_supervisor.node_key import create_node_key
from mesh.participant.backends.spark import SparkAttachment
from mesh.participant.backends.spark_native.backend import (
    BackendContext,
    CheckpointAuthority,
    LearnerBindings,
    SparkBackend,
    capture_initial_checkpoint,
)
from mesh.runtime.backbone.server import BackboneConfig, serve
from mesh.runtime.backbone.trunk_auth import (
    HomeTrunkAuth,
    LearnerTrunkAuth,
    node_id_for_pubkey,
    write_ed25519_keypair,
)
from mesh.runtime.backbone.trunk_transport import (
    RelayLearnerTransport,
    RelaySyncerTransport,
    TrunkRefused,
    TrunkSendRefused,
    TrunkTransportError,
)
from mesh.runtime.fleet_formats.tensors import TensorSpec
from mesh.runtime.legacy_expert_binding import _unwrap_spark_expert_components
from mesh.runtime.legacy_trunk_binding import (
    MLXLegacyTrunkAdapter,
    SparkLegacyTrunkAdapter,
    _unwrap_spark_components,
    attach_legacy_trunk_adapter,
    dense_sensitive_trunk_names,
    is_sensitive_trunk_name,
)
from mesh.runtime.trunk_syncer import router_avg, successor
from mesh.runtime.canonical_root import Member
from mesh.runtime.trunk_syncer.merge import SyncerConfig
from mesh.runtime.trunk_syncer.syncer import FragmentSyncState, SyncerLoopConfig, TrunkSyncer
from mesh.wire import ids
from mesh.wire.status import DynError, DynStatus as D


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


class _ToyNativeFine3(torch.nn.Module):
    """Tiny native-layout module with GDN2 scalars, conv1d, norms, quantile router, shared experts, and packed adapters."""

    def __init__(self, d: int = 32, vocab: int = 64, n_experts: int = 4) -> None:
        super().__init__()
        self.embed = torch.nn.Embedding(vocab, d)
        self.final_norm = torch.nn.LayerNorm(d, bias=False)
        self.layers = torch.nn.ModuleList([torch.nn.Module(), torch.nn.Module()])

        # Layer 0: GDN2 / EDA recurrent block + norms
        l0 = self.layers[0]
        l0.norm = torch.nn.LayerNorm(d, bias=False)
        l0.kv_latent_norm = torch.nn.LayerNorm(d, bias=False)
        fi = torch.nn.Module()
        fi.A_log = torch.nn.Parameter(torch.randn(4) * 0.1)
        fi.dt_bias = torch.nn.Parameter(torch.randn(d) * 0.1)
        fi.o_norm = torch.nn.LayerNorm(d, bias=False)
        fi.q_conv1d = torch.nn.Conv1d(d, d, 4, groups=d, bias=False)
        fi.k_conv1d = torch.nn.Conv1d(d, d, 4, groups=d, bias=False)
        fi.v_conv1d = torch.nn.Conv1d(d, d, 4, groups=d, bias=False)
        fi.q_proj = torch.nn.Linear(d, d, bias=False)
        fi.o_proj = torch.nn.Linear(d, d, bias=False)
        fi.b_proj = torch.nn.Linear(d, 4, bias=True)
        l0._fast_impl = fi

        # Layer 1: MoE layer with quantile router + shared experts + packed expert adapter
        l1 = self.layers[1]
        l1.norm = torch.nn.LayerNorm(d, bias=False)
        l1.latent_down = torch.nn.Linear(d, d, bias=False)
        l1.latent_up = torch.nn.Linear(d, d, bias=False)
        r = torch.nn.Module()
        r.gate = torch.nn.Linear(d, n_experts, bias=False)
        r.expert_bias = torch.nn.Parameter(torch.zeros(n_experts), requires_grad=False)
        r.register_buffer("qb_beta", torch.linspace(-0.2, 0.2, n_experts, dtype=torch.float32))
        l1.router = r
        se = torch.nn.Module()
        se.up_proj = torch.nn.Linear(d, d * 2, bias=False)
        se.down_proj = torch.nn.Linear(d * 2, d, bias=False)
        l1.shared_experts = torch.nn.ModuleList([se])
        packed = torch.nn.Module()
        packed.up_A = torch.nn.Parameter(torch.randn(n_experts, 4, d) * 0.01)
        l1.packed = packed


class _DummyStateObj:
    def __init__(self, state: dict | None = None) -> None:
        self._state = dict(state or {})

    def state_dict(self) -> dict:
        return dict(self._state)

    def load_state_dict(self, state: dict) -> None:
        self._state = dict(state)


class _DummyNumerics:
    def __init__(self, bridge) -> None:
        self.bridge = bridge

    def verify_initialization(self) -> None:
        return None


class _DummyStream:
    def pull(self):
        return None

    def note_trained(self, *a, **kw):
        return None

    def stop(self):
        return None

    def retry_completions(self):
        return []


def _build_real_spark_attachment(model: _ToyNativeFine3) -> tuple[SparkAttachment, torch.optim.Optimizer, object]:
    """Construct a REAL LearnerBindings + REAL SparkBackend + REAL SparkAttachment."""
    adapter_params = [model.layers[1].packed.up_A]
    trunk_params = [p for n, p in model.named_parameters() if p.requires_grad and ".packed." not in n]
    trunk_opt = torch.optim.AdamW(trunk_params, lr=1e-3)
    adapter_opt = torch.optim.AdamW(adapter_params, lr=1e-3)

    runtime = SimpleNamespace(parameters=tuple(adapter_params), n_experts=4, base_versions=[0]*4, scale_versions=[0]*4)
    coordinator = SimpleNamespace(
        runtimes=(runtime,),
        composer_id=0,
        world_size=2,
        state_dict=lambda: {"c": 1},
        load_state_dict=lambda s: None,
    )
    bridge = SimpleNamespace(
        coordinator=coordinator,
        membership_epoch=0,
        state_dict=lambda: {"b": 1},
        load_state_dict=lambda s: None,
    )
    numerics = _DummyNumerics(bridge)
    state_objects = {
        "model": model,
        "optimizer": adapter_opt,
        "trunk_optimizer": trunk_opt,
        "coordinator": coordinator,
        "bridge": bridge,
    }
    restore_order = ("coordinator", "model", "optimizer", "trunk_optimizer", "bridge")
    bindings = LearnerBindings(
        model=model,
        state_objects=state_objects,
        restore_order=restore_order,
        zero_grad=lambda: None,
        loss_sum=lambda *a: torch.tensor(0.0),
        optimizer_step=lambda *a: None,
        numerics=numerics,
        refresh_execution=lambda: None,
        device="cpu",
        accumulation=1,
        optimized_recipe=True,
    )
    ctx = BackendContext(
        run_genesis_id="1" * 32,
        run_id="2" * 32,
        lineage_id="3" * 32,
        recipe_digest=b"\xab" * 32,
        shape_id="fine3_p20_e96_k10_f7168",
        capacity_class="spark-gb10-128",
        execution_profile="sim",
        optimized_recipe=True,
    )
    specs = {
        name: TensorSpec(name, str(t.dtype).removeprefix("torch."), tuple(t.shape), tuple(f"d{i}" for i in range(t.ndim)))
        for name, t in model.state_dict().items()
    }
    raw = capture_initial_checkpoint(bindings, context=ctx, model_specs=specs)
    authority = CheckpointAuthority(context=ctx, digest=ids.sha256(raw), model_specs=specs)
    backend = SparkBackend.from_checkpoint(
        bindings,
        raw,
        authority=authority,
        stream=_DummyStream(),
        identity=CorpusIdentity.production(),
        permission=lambda: None,
    )
    attachment = SparkAttachment(backend)
    return attachment, trunk_opt, bindings


def test_real_spark_attachment_unwrap_and_safe_point_and_expert_unwrap():
    """P0-1 + P1-8 + P2: real SparkAttachment and real LearnerBindings attach cleanly."""
    torch.manual_seed(11)
    model = _ToyNativeFine3()
    attachment, trunk_opt, bindings = _build_real_spark_attachment(model)

    native, unwrapped_bindings, unwrapped_model, unwrapped_opt = _unwrap_spark_components(attachment)
    assert native is attachment.backend
    assert unwrapped_bindings is bindings
    assert unwrapped_model is model
    assert unwrapped_opt is trunk_opt

    # Expert unwrap also works on real SparkAttachment + real LearnerBindings
    e_native, e_bindings, e_coord, e_bridge = _unwrap_spark_expert_components(attachment)
    assert e_native is attachment.backend
    assert e_bindings is bindings
    assert e_coord is bindings.state_objects["coordinator"]
    assert e_bridge is bindings.state_objects["bridge"]

    # Attach SparkLegacyTrunkAdapter on real SparkAttachment with router_family + GDN2 scalar sync
    ro = {
        "trunk_authority": "legacy_home",
        "legacy_trunk_home": ta.lambda_profile_policy(
            run_id="test-real-spark",
            relays=["127.0.0.1:9999"],
            auth_mode="none",
        ),
    }
    ro["legacy_trunk_home"]["n_fragments"] = 4
    ro["legacy_trunk_home"]["H"] = 24

    class _NoopTransport:
        run_id = "test-real-spark"
        def send(self, *a, **kw): pass
        def poll_records(self, *a, **kw): return []
        def head(self, *a, **kw): return SimpleNamespace(version=0, digest="", known=False, stale=False, term=0)
        def fetch_absolute(self, *a, **kw): raise RuntimeError("unused")
        def verify_protocol(self, *a, **kw): pass

    adapter = attach_legacy_trunk_adapter(
        attachment,
        backend="cuda",
        run_object=ro,
        participant_id="0",
        incarnation=1,
        transport=_NoopTransport(),
        start=False,
    )
    # P1-2: MESH_TRUNK_ROUTER_FAMILY stays '1' AFTER __init__ and fragment 3 is router_avg
    assert os.environ.get("MESH_TRUNK_ROUTER_FAMILY") == "1"
    assert router_avg.enabled() is True
    assert adapter.learner.layout(3).router is True
    assert "layers.1.router.gate.weight" in adapter.params
    assert "layers.1.router.qb_beta" in adapter.params
    # Quantile router excludes unused expert_bias so Spark and MLX layouts match
    assert "layers.1.router.expert_bias" not in adapter.params
    # P2: adapter excluded & dense GDN2 scalars populated
    assert "layers.1.packed.up_A" not in adapter.params
    assert is_sensitive_trunk_name("layers.0.kv_latent_norm.weight")
    assert is_sensitive_trunk_name("layers.0._fast_impl.o_norm.weight")
    assert is_sensitive_trunk_name("layers.0._fast_impl.q_conv1d.weight")
    assert is_sensitive_trunk_name("layers.0._fast_impl.b_proj.bias")
    assert "layers.0._fast_impl.q_conv1d.weight" in adapter.dense_sensitive_names
    assert "layers.0._fast_impl.o_norm.weight" in adapter.dense_sensitive_names
    assert adapter.learner.cfg.density_policy is True
    assert adapter.learner.cfg.publication_residual is True
    assert adapter.learner.cfg.declare_nominal is True
    assert adapter.learner.cfg.fragment_hydrate is True
    assert adapter.learner.cfg.poll_workers == 4
    assert adapter.learner.cfg.hydrate_workers == 2
    assert adapter.learner.cfg.install_foreach is False

    # Safe-point lock is really exercised
    with adapter._safe_point_ctx():
        assert attachment.backend._lock.locked() is True
    assert attachment.backend._lock.locked() is False


def test_ordered_and_replay_policy_refusals():
    """P1-7: fail closed on incompatible dynamic-fleet replay/ordered modes."""
    base_policy = ta.lambda_profile_policy(
        run_id="test-replay-refusal",
        relays=["127.0.0.1:9999"],
        install_mode="async_unordered",
        auth_mode="fleet_ed25519",
    )
    for bad_key in ("verification_policy", "native_replay_inputs", "native_replay_workers", "native_numerical_work"):
        ro = {
            "execution_profile": "production",
            "trunk_authority": "legacy_home",
            "legacy_trunk_home": dict(base_policy),
            bad_key: {"v": 1},
        }
        with pytest.raises(DynError) as exc:
            ta.validate(ro)
        assert exc.value.status == D.REFUSED_POLICY

    # ordered_reductions=True with async_unordered refused
    ro_ord_bad = {
        "execution_profile": "production",
        "model": {"ordered_reductions": True},
        "trunk_authority": "legacy_home",
        "legacy_trunk_home": dict(base_policy, install_mode="async_unordered"),
    }
    with pytest.raises(DynError) as exc:
        ta.validate(ro_ord_bad)
    assert exc.value.status == D.REFUSED_POLICY

    # ordered_reductions=True with safe_point_journaled accepted
    ro_ord_ok = {
        "execution_profile": "production",
        "model": {"ordered_reductions": True},
        "trunk_authority": "legacy_home",
        "legacy_trunk_home": dict(base_policy, install_mode="safe_point_journaled"),
    }
    assert ta.validate(ro_ord_ok)["install_mode"] == "safe_point_journaled"

    # production with auth_mode="none" refused
    ro_noauth = {
        "execution_profile": "production",
        "trunk_authority": "legacy_home",
        "legacy_trunk_home": dict(base_policy, auth_mode="none"),
    }
    with pytest.raises(DynError) as exc:
        ta.validate(ro_noauth)
    assert exc.value.status == D.REFUSED_POLICY


def test_ed25519_trunk_trust_and_real_mlx_spark_digest_sync_and_restart(tmp_path: Path, monkeypatch):
    """P1-4 + P1-5 + P1-6 + P1-2: Real gRPC backbone + Ed25519 auth + real MLX (CPU) + Spark sync + restarts."""
    mx = pytest.importorskip("mlx.core")
    mx.set_default_device(mx.cpu)

    run_id = "s12-mlx-spark-auth"
    port0 = _free_port()
    port1 = _free_port()
    port2 = _free_port()
    ep0 = f"127.0.0.1:{port0}"
    ep1 = f"127.0.0.1:{port1}"
    ep2 = f"127.0.0.1:{port2}"

    # Provision real Ed25519 keys for 2 learners (Spark + Mac MLX), 1 unauthorized rogue, and 1 trunk home
    spark_vol = tmp_path / "spark_vol"
    mlx_vol = tmp_path / "mlx_vol"
    rogue_vol = tmp_path / "rogue_vol"
    spark_vol.mkdir()
    mlx_vol.mkdir()
    rogue_vol.mkdir()
    spark_key = create_node_key(spark_vol)
    mlx_key = create_node_key(mlx_vol)
    rogue_key = create_node_key(rogue_vol)
    spark_pid = ids.participant_id(spark_key.public_key)
    mlx_pid = ids.participant_id(mlx_key.public_key)
    spark_nid = node_id_for_pubkey(spark_key.public_key)
    mlx_nid = node_id_for_pubkey(mlx_key.public_key)

    home_key_path = tmp_path / "home0.key"
    home_seed, home_pub = write_ed25519_keypair(home_key_path)
    holder_id = 100

    # Write relay trunk auth file (admitted fleet nodes + authorized home key, fail-closed)
    auth_file = tmp_path / "trunk_auth.json"
    auth_file.write_text(
        json.dumps(
            {
                "require_auth": True,
                "admitted_nodes": {
                    str(spark_nid): {"participant_id": spark_pid, "pubkey_hex": spark_key.public_key.hex()},
                    str(mlx_nid): {"participant_id": mlx_pid, "pubkey_hex": mlx_key.public_key.hex()},
                },
                "home_pubkeys": {str(holder_id): home_pub.hex()},
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    # Start 3 real gRPC backbone relays (ep0 = home, ep1 + ep2 = 2 replicas -> lambda's exact CKPT_MIN_REPLICAS=2!)
    home_map_str = ",".join(f"{p}={ep0}" for p in range(24))
    monkeypatch.setenv("MESH_TRUNK_AUTH_FILE", str(auth_file))
    monkeypatch.setenv("MESH_TRUNK_AUTH_REQUIRED", "1")
    monkeypatch.setenv("MESH_TRUNK_HOME_MAP", home_map_str)
    monkeypatch.setenv("MESH_DYN_LISTEN_HOST", "127.0.0.1")
    monkeypatch.delenv("MESH_CHECKPOINT_WALL_CLOCK", raising=False)

    reg_eps = {"r0": ep0, "r1": ep1, "r2": ep2}
    cfg0 = BackboneConfig(
        region="r0", self_endpoint=ep0, peers=(ep1, ep2), port=port0,
        region_endpoints=reg_eps, store_path=str(tmp_path / "relay0.sqlite"),
    )
    cfg1 = BackboneConfig(
        region="r1", self_endpoint=ep1, peers=(ep0, ep2), port=port1,
        region_endpoints=reg_eps, store_path=str(tmp_path / "relay1.sqlite"),
    )
    cfg2 = BackboneConfig(
        region="r2", self_endpoint=ep2, peers=(ep0, ep1), port=port2,
        region_endpoints=reg_eps, store_path=str(tmp_path / "relay2.sqlite"),
    )
    srv0, svc0 = serve(cfg0)
    srv1, svc1 = serve(cfg1)
    srv2, svc2 = serve(cfg2)

    # Export lambda's exact sealed profile env vars for the home + learners (ZERO overrides of sealed pins!)
    home_pins = successor.pins("home", profile=successor.PROFILE)
    for k, v in home_pins.items():
        monkeypatch.setenv(k, v)
    monkeypatch.setenv("MESH_TRUNK_RUN_ID", run_id)
    monkeypatch.setenv("MESH_TRUNK_ROUTER_FAMILY", "1")
    monkeypatch.setenv("MESH_TRUNK_SMALL_FLEET_COHORT", "1")
    monkeypatch.setenv("MESH_TRUNK_HOME_KEY_FILE", str(home_key_path))

    try:
        # Build identical initial weights on Spark (real SparkAttachment) and Mac (real MLX arrays!)
        torch.manual_seed(42)
        spark_model = _ToyNativeFine3()
        spark_attach, _spark_opt, _spark_bindings = _build_real_spark_attachment(spark_model)

        # Build real MLX session with exact same initial weights in mx.array (bfloat16 / float32)!
        mlx_params = {}
        for name, p in spark_model.named_parameters():
            if ".packed." in name or not p.requires_grad:
                continue
            mlx_name = (
                name.replace(".shared_experts.0.up_proj.weight", ".shared_up.weight")
                .replace(".shared_experts.0.down_proj.weight", ".shared_down.weight")
            )
            arr_f32 = p.detach().cpu().float().numpy()
            mx_dtype = mx.float32 if "router.gate.weight" in mlx_name else mx.bfloat16
            mlx_params[mlx_name] = mx.array(arr_f32, dtype=mx_dtype)
        mlx_beta = {1: mx.array(spark_model.layers[1].router.qb_beta.detach().cpu().numpy(), dtype=mx.float32)}
        mx.eval(*mlx_params.values(), *mlx_beta.values())
        mlx_session = SimpleNamespace(
            model=SimpleNamespace(params=mlx_params, beta=mlx_beta),
            optimizer_state={},
        )

        # Signed policy block (lambda's exact sealed profile: H=24, CKPT_MIN_REPLICAS=2, router_family=True, GDN2 scalar sync=trunk_avg)
        policy = ta.lambda_profile_policy(
            run_id=run_id,
            relays=[ep0, ep1, ep2],
            home_map=home_map_str,
            home_pubkeys={str(holder_id): home_pub.hex()},
            router_family=True,
            expert_lane=False,
            small_fleet_cohort=True,
            install_mode="safe_point_journaled",
            auth_mode="fleet_ed25519",
        )
        policy["n_fragments"] = 4
        policy["poll_interval_ms"] = 10
        ro = {"execution_profile": "production", "trunk_authority": "legacy_home", "legacy_trunk_home": policy}

        # --- Trust test 1: unauthorized TrunkLease / reclaim refused fail-closed ---
        unauth_home_t = RelaySyncerTransport(
            [ep0], run_id=run_id, holder_id=holder_id, auth=None,
        )
        # Force no auth on unauth_home_t (bypass from_env)
        unauth_home_t._home_auth = None
        with pytest.raises(Exception) as lease_exc:
            unauth_home_t.lease([0, 1, 2, 3])
        assert "auth_rejected" in str(lease_exc.value)
        unauth_home_t.close()

        # Start real authenticated TrunkSyncer on ep0 (replicates checkpoints to ep1!)
        spark_adapter = attach_legacy_trunk_adapter(
            spark_attach,
            backend="cuda",
            run_object=ro,
            participant_id=spark_pid,
            incarnation=1,
            start=False,
            install_journal_path=tmp_path / "spark_journal.jsonl",
            checkpoint_path=tmp_path / "spark_trunk_ckpt.pt",
            node_key_path=spark_vol / "node.key",
        )
        mlx_adapter = attach_legacy_trunk_adapter(
            mlx_session,
            backend="mlx-metal",
            run_object=ro,
            participant_id=mlx_pid,
            incarnation=1,
            start=False,
            install_journal_path=tmp_path / "mlx_journal.jsonl",
            node_key_path=mlx_vol / "node.key",
        )

        # Genesis digests MUST be bit-identical between Spark (PyTorch) and Mac (real MLX) across all 4 fragments (incl. router_avg frag 3)!
        assert spark_adapter.pub_digests() == mlx_adapter.pub_digests()
        assert spark_adapter.live_digests() == mlx_adapter.live_digests()
        assert spark_adapter.learner.layout(3).router is True
        assert mlx_adapter.learner.layout(3).router is True

        # Export genesis from Spark learner & boot real TrunkSyncer with authenticated HomeTrunkAuth
        genesis_dir = tmp_path / "genesis"
        spark_adapter.export_genesis(genesis_dir)
        from ops.a1 import genesis_manifest as gm
        manifest = gm.load_manifest(str(genesis_dir))
        digests = gm.manifest_digests(manifest)
        views = {p: gm.class_views_of(manifest, p) for p in range(4)}
        syncer_cfg = SyncerConfig.from_env()
        loop_cfg = SyncerLoopConfig.from_env()
        roster_doc = {
            "roster_epoch": 0,
            "members": {
                str(spark_nid): {"owner": True, "max_tokens_per_step": 4096, "incarnation": 1},
                str(mlx_nid): {"owner": True, "max_tokens_per_step": 4096, "incarnation": 1},
            },
        }
        roster, throughput, _re = gm.roster_from_doc(roster_doc)
        home_auth = HomeTrunkAuth(run_id=run_id, holder_id=holder_id, seed=home_seed, pubkey=home_pub)
        home_transport = RelaySyncerTransport([ep0], run_id=run_id, holder_id=holder_id, auth=home_auth)
        home_transport.register_genesis(digests)
        bounds = gm.load_bounds(None)
        states = {
            p: FragmentSyncState.genesis(p, gm.load_pub(manifest, p, verify=True),
                                         classes=gm.layout_of(manifest, p).classes, digest=digests[p], views=views[p])
            for p in range(4)
        }
        syncer = TrunkSyncer(
            transport=home_transport, states=states, roster=roster, throughput=throughput,
            bounds=bounds, run_epoch=0, cfg=syncer_cfg, loop_cfg=loop_cfg, views=views,
        )
        syncer.start()

        # --- Trust test 2: spoofed node_id / unauthorized learner submit refused fail-closed ---
        rogue_auth = LearnerTrunkAuth(
            run_id=run_id,
            participant_id=ids.participant_id(rogue_key.public_key),
            node_id=node_id_for_pubkey(rogue_key.public_key),
            seed=rogue_key.seed,
            pubkey=rogue_key.public_key,
            home_pubkeys={str(holder_id): home_pub},
        )
        rogue_transport = RelayLearnerTransport([ep0], run_id=run_id, node_id=rogue_auth.node_id, blocking=True, auth=rogue_auth)
        from mesh.runtime.trunk_home_map import home_map_binding
        fake_env = {
            "run_epoch": 0, "term": syncer.term, "fragment_id": 0, "version": 0,
            "node_id": rogue_auth.node_id, "incarnation": 1, "offer_id": "rogue-offer-1",
            "step": 1, "tokens": 4096, "c_tokens": 4096, "c_steps": 1, "step_s": 0.1, "base_digest": digests[0],
            "lanes": [{"cls": "rda", "g_norm": 1.0, "e_norm": 0.0, "fresh_cid": "a" * 64, "fresh_bytes": 4, "has_debt": False, "debt_cid": "", "debt_bytes": 0}],
            **home_map_binding(0),
        }
        with pytest.raises(TrunkSendRefused) as send_exc:
            rogue_transport.send(fake_env, {("rda", "fresh"): b"1234"})
        assert "auth_rejected" in str(send_exc.value)
        rogue_transport.close()

        # --- Run 26 steps synchronously (1 full H=24 cycle) on both Spark (PyTorch) and Mac (real MLX CPU) ---
        total_mlx_tensors = len(mlx_adapter.shadow)
        mlx_adapter.pull_calls = 0
        mlx_adapter.pull_tensors_copied = 0
        for step in range(1, 27):
            # Apply distinct local updates on Spark and on MLX
            with torch.no_grad():
                for n, p in spark_adapter.params.items():
                    p.add_(0.002 * step)
            next_p = {k: v + mx.array(0.001 * step, dtype=v.dtype) for k, v in mlx_session.model.params.items()}
            next_b = {k: v + mx.array(0.0005 * step, dtype=v.dtype) for k, v in mlx_session.model.beta.items()}
            mx.eval(*next_p.values(), *next_b.values())
            mlx_session.model.params = next_p
            mlx_session.model.beta = next_b

            spark_adapter.after_optimizer_step(step, 4096, step_s=0.1)
            mlx_adapter.after_optimizer_step(step, 4096, step_s=0.1)
            # Drive offers -> home syncer -> polls/installs
            spark_adapter.process_once()
            mlx_adapter.process_once()
            syncer.tick()
            spark_adapter.process_once()
            mlx_adapter.process_once()
            spark_adapter.swap_ready_installs(step=step)
            mlx_adapter.swap_ready_installs(step=step)

        # Close any open rounds cleanly and drain installs (poll_workers=4 runs polls on executor threads)
        for i in range(40):
            syncer.tick(now=time.monotonic() + 200.0 + i * 5.0)
            spark_adapter.process_once()
            mlx_adapter.process_once()
            time.sleep(0.03)
            spark_adapter.process_once()
            mlx_adapter.process_once()
            spark_adapter.swap_ready_installs(step=26)
            mlx_adapter.swap_ready_installs(step=26)
            if all(v >= 1 for v in spark_adapter.versions().values()) and all(v >= 1 for v in mlx_adapter.versions().values()):
                break

        # P1-6 perf verification: MLX did NOT copy the full trunk every step!
        assert mlx_adapter.pull_tensors_copied < total_mlx_tensors * 26 // 2

        # Every fragment (including router_avg fragment 3!) advanced >= v1 and digests match bit-for-bit!
        assert all(v >= 1 for v in spark_adapter.versions().values()), (
            spark_adapter.versions(), mlx_adapter.versions(), spark_adapter.metrics(), syncer.status()
        )
        assert spark_adapter.versions() == mlx_adapter.versions()
        assert spark_adapter.pub_digests() == mlx_adapter.pub_digests()
        print(
            "MLX_SPARK_DIGEST_EQUALITY "
            + json.dumps(
                {
                    "spark_versions": spark_adapter.versions(),
                    "mlx_versions": mlx_adapter.versions(),
                    "spark_digests": spark_adapter.pub_digests(),
                    "mlx_digests": mlx_adapter.pub_digests(),
                    "digests_equal": spark_adapter.pub_digests() == mlx_adapter.pub_digests(),
                    "mlx_pull_tensors_copied": mlx_adapter.pull_tensors_copied,
                    "mlx_naive_full_trunk_copies": total_mlx_tensors * 26,
                },
                sort_keys=True,
            ),
            flush=True,
        )
        assert (tmp_path / "spark_journal.jsonl").is_file()
        assert (tmp_path / "mlx_journal.jsonl").is_file()

        # --- P1-4: Learner TrunkLearner checkpoint save & restore ---
        saved_ckpt = spark_adapter.save_checkpoint()
        assert saved_ckpt.is_file()
        saved_versions = spark_adapter.versions()
        saved_digests = spark_adapter.pub_digests()
        spark_adapter.stop()

        restarted_spark = attach_legacy_trunk_adapter(
            spark_attach,
            backend="cuda",
            run_object=ro,
            participant_id=spark_pid,
            incarnation=2,
            start=False,
            checkpoint_path=saved_ckpt,
            node_key_path=spark_vol / "node.key",
        )
        assert restarted_spark.versions() == saved_versions
        assert restarted_spark.pub_digests() == saved_digests
        restarted_spark.stop()

        # --- Verify fail-closed home-signature verification on fetch ---
        wrong_home_pub = write_ed25519_keypair(tmp_path / "wrong_home.key")[1]
        bad_verify_auth = LearnerTrunkAuth.from_runtime(
            run_id=run_id,
            participant_id=spark_pid,
            node_id=spark_nid,
            policy={"home_pubkeys": {str(holder_id): wrong_home_pub.hex()}},
            node_key_path=spark_vol / "node.key",
        )
        bad_verify_transport = RelayLearnerTransport(
            [ep0],
            run_id=run_id,
            node_id=spark_nid,
            auth=bad_verify_auth,
        )
        try:
            with pytest.raises(TrunkTransportError, match="auth_rejected"):
                bad_verify_transport.poll_records(0, 0)
        finally:
            bad_verify_transport.close()

        # --- P1-4: Home restart from replicated relay checkpoint (without releasing lease) ---
        for p in range(4):
            syncer.checkpoint_now(p)
        # Wait briefly for async replication to reach lambda's exact CKPT_MIN_REPLICAS=2!
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            states_rep = [home_transport.checkpoint_state(p) for p in range(4)]
            if all(int(st.get("replicas", 0)) >= 2 for st in states_rep):
                break
            time.sleep(0.05)
        for p in range(4):
            st_rep = home_transport.checkpoint_state(p)
            assert int(st_rep.get("replicas", 0)) >= 2, (p, st_rep)
        home_transport.close()
        home_transport2 = RelaySyncerTransport([ep0], run_id=run_id, holder_id=holder_id, auth=home_auth)
        from ops.a1.run_syncer_home import HomeConfig, build_states
        monkeypatch.setenv("MESH_TRUNK_RUN_ID", run_id)
        monkeypatch.setenv("MESH_TRUNK_RELAYS", f"r0={ep0},r1={ep1},r2={ep2}")
        monkeypatch.setenv("MESH_TRUNK_SELF_RELAY", ep0)
        monkeypatch.setenv("MESH_TRUNK_DIAL", ep0)
        monkeypatch.setenv("MESH_TRUNK_GENESIS_DIR", str(genesis_dir))
        roster_file = tmp_path / "roster.json"
        roster_file.write_text(json.dumps(roster_doc), encoding="utf-8")
        monkeypatch.setenv("MESH_TRUNK_SYNCER_ROSTER", str(roster_file))
        monkeypatch.setenv("MESH_TRUNK_FRAGMENTS", "24")
        hcfg = HomeConfig()
        from mesh.runtime.trunk_syncer.syncer import Bounds
        resumed_states, _seqs, origins = build_states(
            hcfg, home_transport2, manifest, [0, 1, 2, 3],
            syncer_cfg=syncer_cfg, bounds=Bounds(bounds_id="s12-test"), views=views, resume="require",
        )
        assert all(orig.startswith("resume:ckpt@v") for orig in origins.values()), origins
        for p in range(4):
            assert int(resumed_states[p].version) == saved_versions[p]
            assert str(resumed_states[p].digest) == saved_digests[p]
        print(
            "MLX_SPARK_HOME_RESTART "
            + json.dumps(
                {
                    "origins": origins,
                    "resumed_versions": {str(p): int(resumed_states[p].version) for p in range(4)},
                    "resumed_digests": {str(p): str(resumed_states[p].digest) for p in range(4)},
                    "matches_learners": all(str(resumed_states[p].digest) == saved_digests[p] for p in range(4)),
                },
                sort_keys=True,
            ),
            flush=True,
        )
        home_transport2.close()
        mlx_adapter.stop()
    finally:
        srv0.stop(grace=0).wait()
        srv1.stop(grace=0).wait()
        srv2.stop(grace=0).wait()
        svc0.shutdown()
        svc1.shutdown()
        svc2.shutdown()


def test_native_bootstrap_local_resumed_fail_closed(tmp_path: Path):
    """Verify local checkpoint resume fails closed outside legacy_home TRAINING state."""
    import threading
    from mesh.runtime.fleet_native_bootstrap import NativeBootstrap

    cancel = threading.Event()
    calls = []

    class _FakeClient:
        def __init__(self, obs):
            self._obs = obs
            self.endpoint = SimpleNamespace(cancel=cancel)

        def request(self, op, body, deadline=None):
            calls.append((op, body))
            if op == "OpeningObserve":
                return self._obs
            if op == "NativeReport":
                return {}
            raise AssertionError(f"unexpected op {op}")

    base_run = {
        "timing": {"T_ready": 60_000, "T_open_max": 60_000},
        "trunk_authority": "dynamic_fleet",
    }
    inputs_dyn = SimpleNamespace(run_object=base_run, participant_id="p0", incarnation=1)
    boot_dyn = NativeBootstrap(SimpleNamespace(client=_FakeClient({})), inputs_dyn, b"src", tmp_path / "s", local_resumed=True)
    with pytest.raises(DynError) as exc1:
        boot_dyn.attach(lambda: None)
    assert exc1.value.status == D.REFUSED_POLICY

    legacy_run = {
        "execution_profile": "production",
        "timing": {"T_ready": 60_000, "T_open_max": 60_000},
        "trunk_authority": "legacy_home",
        "legacy_trunk_home": ta.lambda_profile_policy(
            run_id="r-resume-test",
            relays=["127.0.0.1:10001"],
            home_map=",".join(f"{i}=127.0.0.1:10001" for i in range(24)),
        ),
    }
    inputs_leg = SimpleNamespace(run_object=legacy_run, participant_id="p0", incarnation=1)
    boot_opening = NativeBootstrap(
        SimpleNamespace(client=_FakeClient({"run_status": "OPENING", "run_object": legacy_run, "participant_id": "p0", "incarnation": 1, "assignment": b""})),
        inputs_leg, b"src", tmp_path / "s", local_resumed=True,
    )
    with pytest.raises(DynError) as exc2:
        boot_opening.attach(lambda: None)
    assert exc2.value.status == D.REFUSED_STATE
