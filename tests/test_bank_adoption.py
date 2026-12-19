"""B5 candidate-side bank adoption: prepare/commit/abort on a live learner.

Covers the physical half of a promotion — the piece the machine's
install_locally hook drives: state-level master staging (moe_offload),
runtime owner-structure rebind (federated_relora :759 latch + every
derived structure), optimizer row remap (cold adopted rows), coordinator
transaction semantics, the AdoptionInstaller ordering contract, the
geometry-roster derivation (Review r2 P0-8), and the csrda role flip.
"""
import os

import pytest
import torch

from mesh.model.federated_relora import (
    FederatedReLoRAAdamW,
    FederatedReLoRAConfig,
    FederatedReLoRACoordinator,
    FederatedReLoRALayerRuntime,
    reconstruct_owner_masters,
)
from mesh.runtime.owner_modulus import reset_cache


@pytest.fixture(autouse=True)
def _clean_modulus(monkeypatch):
    monkeypatch.delenv("MESH_FEDERATED_RELORA_OWNER_MODULUS", raising=False)
    monkeypatch.delenv("MESH_OFFLOAD_OWNER_MASTER_DEVICE", raising=False)
    reset_cache()
    yield
    reset_cache()


class _State:
    """Minimal offload-state double (the prepare_ternary_rows shim class:
    reality drops non-owned masters, so this one does too)."""

    def __init__(self, *, n_experts=8, d_in=3, inter=4, owned=()):
        self.expert_ids = list(range(n_experts))
        self.n_routed_experts = n_experts
        self.train_wgrads = False
        self.d_in, self.inter = d_in, inter
        self.device = torch.device("cpu")
        self.expert_activation = "relu2"
        self.g2l = torch.arange(n_experts, dtype=torch.long)
        self.lid_of = {expert_id: expert_id for expert_id in self.expert_ids}
        generator = torch.Generator().manual_seed(11)
        self.t_up = torch.randint(
            -1, 2, (n_experts, inter, d_in), generator=generator,
            dtype=torch.int8,
        )
        self.t_dn = torch.randint(
            -1, 2, (n_experts, d_in, inter), generator=generator,
            dtype=torch.int8,
        )
        self.a_up = torch.full((n_experts,), 0.25)
        self.a_dn = torch.full((n_experts,), 0.20)
        self.t_gate = None
        self.a_gate = None
        self.masters_up = {
            e: self.t_up[e].float() * self.a_up[e] for e in owned
        }
        self.masters_dn = {
            e: self.t_dn[e].float() * self.a_dn[e] for e in owned
        }
        self.masters_gate = {}
        self.owned_lids = set(owned)


def _runtime(*, composer_id, world_size=10, owned=(), carry_rank=0):
    state = _State(owned=owned)
    return FederatedReLoRALayerRuntime(
        state=state,
        layer_ordinal=0,
        composer_id=composer_id,
        world_size=world_size,
        config=FederatedReLoRAConfig(
            rank=2,
            alpha=2.0,
            fold_start_step=1,
            fold_every=1,
            late_fold_every=1,
            merge_rule="owner_full_control_variate",
            canonical_carry_rank=carry_rank,
        ),
    )


def _coordinator(runtime):
    return FederatedReLoRACoordinator(
        [runtime],
        FederatedReLoRAAdamW([runtime], runtime.config),
        composer_id=runtime.composer_id,
        world_size=runtime.world_size,
    )


def test_learner_adopts_block_and_every_derived_structure_rebinds():
    runtime = _runtime(composer_id=12)  # learner: owns nothing
    coordinator = _coordinator(runtime)
    assert runtime.owner_expert_ids == []
    assert runtime.owner_grad_up.shape[0] == 0

    adopted = [(0, 5), (0, 6)]
    summary = coordinator.prepare_owner_adoption(adopted)
    assert summary["experts"] == 2
    # prepare is invisible
    assert runtime.owner_expert_ids == []
    assert 5 not in runtime.state.masters_up

    committed = coordinator.commit_owner_adoption()
    assert committed == {0: [5, 6]}
    # every __init__-derived structure (:759 audit)
    assert runtime.owner_expert_ids == [5, 6]
    assert runtime.owner_local_ids == [5, 6]
    assert runtime.owner_local_ids_tensor.tolist() == [5, 6]
    assert runtime.owner_grad_up.shape == (2, runtime.inter, runtime.d_in)
    assert runtime.owner_grad_dn.shape == (2, runtime.d_in, runtime.inter)
    assert runtime.owner_grad_touched.shape == (2,)
    assert not bool(runtime.owner_grad_touched.any())
    assert runtime.owner_grad_output_ids.tolist() == [0, 1]
    # masters are views shared with the state (the bank aliasing invariant)
    for bank_views, bank in zip(
        runtime.owner_masters_by_projection,
        (runtime.state.masters_up, runtime.state.masters_dn),
        strict=True,
    ):
        for local_id, view in zip(runtime.owner_local_ids, bank_views):
            assert view is bank[local_id]
    # content == codes x alpha (no carry configured), NO requantize
    torch.testing.assert_close(
        runtime.state.masters_up[5],
        runtime.state.t_up[5].float() * runtime.state.a_up[5],
    )
    assert runtime.state.owned_lids == {5, 6}
    # cold owner optimizer: no opt rows manufactured
    assert not coordinator.optimizer.owner_muon_state
    # pre-window anchors recorded for the adopted keys
    assert (0, 5) in coordinator.owner_master_anchors
    assert (0, 6) in coordinator.owner_master_anchors


def test_abort_leaves_zero_trace_and_double_prepare_refused():
    runtime = _runtime(composer_id=12)
    coordinator = _coordinator(runtime)
    coordinator.prepare_owner_adoption([(0, 3)])
    with pytest.raises(RuntimeError, match="already prepared"):
        coordinator.prepare_owner_adoption([(0, 4)])
    coordinator.abort_owner_adoption()
    assert runtime.owner_expert_ids == []
    assert runtime.state.masters_up == {}
    assert getattr(runtime.state, "_adoption_staged", None) is None
    with pytest.raises(RuntimeError, match="no owner adoption"):
        coordinator.commit_owner_adoption()
    # a fresh prepare works after the abort
    coordinator.prepare_owner_adoption([(0, 4)])
    coordinator.commit_owner_adoption()
    assert runtime.owner_expert_ids == [4]


def test_already_owned_and_mid_accumulation_refusals():
    runtime = _runtime(composer_id=2, owned=(2,))  # owns expert 2
    coordinator = _coordinator(runtime)
    with pytest.raises(RuntimeError, match="already owned"):
        coordinator.prepare_owner_adoption([(0, 2)])
    coordinator.prepare_owner_adoption([(0, 5)])
    runtime.owner_grad_touched[0] = True  # gradient in flight
    with pytest.raises(RuntimeError, match="mid-accumulation"):
        coordinator.commit_owner_adoption()
    runtime.owner_grad_touched[0] = False
    coordinator.commit_owner_adoption()
    assert runtime.owner_expert_ids == [2, 5]


def test_optimizer_rows_remap_survivors_keep_momentum_adopted_cold():
    runtime = _runtime(composer_id=2, owned=(2,))
    coordinator = _coordinator(runtime)
    optimizer = coordinator.optimizer
    momentum = torch.arange(
        runtime.inter * runtime.d_in, dtype=torch.float32
    ).reshape(1, -1)
    optimizer.owner_muon_state[(id(runtime), "up")] = {
        "step": torch.tensor([7], dtype=torch.int64),
        "momentum": momentum.clone(),
    }
    coordinator.prepare_owner_adoption([(0, 5)])
    coordinator.commit_owner_adoption()
    state = optimizer.owner_muon_state[(id(runtime), "up")]
    assert state["step"].tolist() == [7, 0]  # expert 2 kept, expert 5 cold
    torch.testing.assert_close(state["momentum"][0], momentum[0])
    assert not bool(state["momentum"][1].any())


def test_carry_reconstruction_matches_consumer_content():
    runtime = _runtime(composer_id=12, carry_rank=2)
    runtime.carry_b_up[5] = torch.randn_like(runtime.carry_b_up[5])
    runtime.carry_a_up[5] = torch.randn_like(runtime.carry_a_up[5])
    runtime.carry_b_dn[5] = torch.randn_like(runtime.carry_b_dn[5])
    runtime.carry_a_dn[5] = torch.randn_like(runtime.carry_a_dn[5])
    masters = reconstruct_owner_masters(runtime, 5)
    state = runtime.state
    torch.testing.assert_close(
        masters["up"],
        state.t_up[5].float() * state.a_up[5]
        + runtime.carry_b_up[5].float() @ runtime.carry_a_up[5].float(),
    )
    torch.testing.assert_close(
        masters["down"],
        state.t_dn[5].float() * state.a_dn[5]
        + runtime.carry_b_dn[5].float() @ runtime.carry_a_dn[5].float(),
    )


def test_installer_orders_prepare_commit_and_aborts_on_failure():
    from mesh.runtime.promotion import PromotionError
    from mesh.runtime.promotion_adoption import AdoptionInstaller

    class _Spec:
        def __init__(self, key):
            self.key = key

    class _FakeRuntime:
        def __init__(self):
            self.state = type(
                "S", (), {"lid_of": {5: 5, 6: 6}, "masters_up": {},
                          "masters_dn": {}, "masters_gate": {}},
            )()
            self.has_gate = False

    class _FakeCoordinator:
        def __init__(self, fail_commit=False):
            self.runtimes = [_FakeRuntime()]
            self.calls = []
            self.fail_commit = fail_commit

        def prepare_owner_adoption(self, adopted):
            self.calls.append(("prepare", tuple(adopted)))
            return {"experts": len(adopted), "bytes": 0}

        def commit_owner_adoption(self):
            self.calls.append(("commit",))
            if self.fail_commit:
                raise RuntimeError("boom")
            return {}

        def abort_owner_adoption(self):
            self.calls.append(("abort",))

    fake = _FakeCoordinator()
    installer = AdoptionInstaller(
        fake,
        resolve_key=lambda key: (0, int(key.split("expert")[1])),
        completed_step=lambda: 2304,
    )
    report = installer.install_locally([_Spec("expert5"), _Spec("expert6")])
    assert [c[0] for c in fake.calls] == ["prepare", "commit"]
    assert report.completed_step == 2304
    assert report.installed_keys == ("expert5", "expert6")
    assert report.owner_buffers_bound and report.all_ranks_agree

    failing = _FakeCoordinator(fail_commit=True)
    installer = AdoptionInstaller(
        failing,
        resolve_key=lambda key: (0, int(key.split("expert")[1])),
        completed_step=lambda: 2304,
    )
    with pytest.raises(RuntimeError, match="boom"):
        installer.install_locally([_Spec("expert5"), _Spec("expert6")])
    assert [c[0] for c in failing.calls] == ["prepare", "commit", "abort"]

    # geometry hole (r2 P0-8): 2 runtimes but keys only cover runtime 0
    two = _FakeCoordinator()
    two.runtimes = [_FakeRuntime(), _FakeRuntime()]
    installer = AdoptionInstaller(
        two,
        resolve_key=lambda key: (0, int(key.split("expert")[1])),
        completed_step=lambda: 2304,
    )
    with pytest.raises(PromotionError, match="full block universe"):
        installer.install_locally([_Spec("expert5"), _Spec("expert6")])
    assert two.calls[-1] == ("abort",)


def test_block_roster_derives_from_geometry():
    from mesh.runtime.promotion_adoption import derive_block_roster

    runtime = _runtime(composer_id=12)
    coordinator = _coordinator(runtime)
    roster = derive_block_roster(
        coordinator, [6, 5], lambda ri, e: f"moe{ri}.expert{e}"
    )
    assert roster == ("moe0.expert5", "moe0.expert6")
    with pytest.raises(ValueError, match="absent"):
        derive_block_roster(coordinator, [99], lambda ri, e: "")


def test_csrda_role_flip(monkeypatch):
    from mesh.runtime.backbone.csrda_client import (
        CsrdaFatalError,
        transition_to_owner_role,
    )

    monkeypatch.setenv("MESH_PX_CSRDA_OPPORTUNISTIC", "1")
    monkeypatch.setenv("MESH_PX_CSRDA_FETCH_ONLY", "0")

    class _Old:
        _passive_terminality = True
        closed = False

        def close(self):
            self.closed = True

    class _Conn:
        weight = 0.0
        registered = 0

        def register(self):
            self.registered += 1

    class _New:
        _passive_terminality = False
        _rank = 9

    old, conn = _Old(), _Conn()
    new = transition_to_owner_role(
        old, connection=conn, owner_rank=9, build_owner_client=lambda: _New()
    )
    assert old.closed
    assert conn.weight == 1.0 and conn.registered == 1
    assert os.environ["MESH_PX_CSRDA_OPPORTUNISTIC"] == "0"
    assert os.environ["MESH_OWNER_PROMOTE"] == "1"
    assert new._rank == 9

    # an ARBITRATING client must never be flipped
    class _Active:
        _passive_terminality = False

    with pytest.raises(CsrdaFatalError, match="passive"):
        transition_to_owner_role(
            _Active(), connection=conn, owner_rank=9,
            build_owner_client=lambda: _New(),
        )

    # a rebuild that stays passive is refused
    class _StillPassive:
        _passive_terminality = True
        _rank = 9

    with pytest.raises(CsrdaFatalError, match="still passive"):
        transition_to_owner_role(
            _Old(), connection=conn, owner_rank=9,
            build_owner_client=lambda: _StillPassive(),
        )
