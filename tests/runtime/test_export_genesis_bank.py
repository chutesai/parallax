"""The genesis export writes the owner slots' genesis bank when it is asked to, and only then.

The small CPU shape, the export program itself (mesh/participant/backends/spark_native/export_genesis.py)
with a sealed corpus of two members, as tests/runtime/test_s92_mlx_export_genesis_streaming.py runs it.

Shown: the bank is complete for the shape, loads under the digest the export returns, records the adapter
scale of the recipe the export seals, and holds for every expert exactly the code matrices and scales the
export draws for its learners (the same generator, the same order: one seed for every export item).
NOT shown here: that a learner started from the exported objects holds these tensors; the document runs show
it (an owner slot started from the bank accepts the learners' rows, whose base checksum is the learner's, and
the recomputation of every fold from the bank equals what the learners hold: an unpublished measurement/).
"""
from __future__ import annotations

import hashlib
from dataclasses import asdict
from pathlib import Path

import torch

from mesh.runtime import expert_owner_host_genesis as G
from tests.runtime.test_s92_mlx_export_genesis_streaming import _run_small_export  # the export's small fixture


def _export(tmp_path: Path, monkeypatch, bank_dir):
    import mesh.participant.backends.spark_native.export_genesis as EG

    if bank_dir is None:
        return _run_small_export(tmp_path, monkeypatch)
    orig = EG.export_spark_genesis

    def with_bank(**kw):
        return orig(**kw, owner_host_genesis_bank_dir=bank_dir)

    import tests.runtime.test_s92_mlx_export_genesis_streaming as S92

    monkeypatch.setattr(S92, "export_spark_genesis", with_bank)
    return _run_small_export(tmp_path, monkeypatch)


def test_the_export_writes_no_bank_unless_asked(tmp_path: Path, monkeypatch):
    res = _export(tmp_path, monkeypatch, None)
    assert "owner_host_genesis" not in res
    assert not list(tmp_path.rglob("*.genesis")) and not list(tmp_path.rglob("manifest.cbor"))


def test_the_bank_holds_the_experts_the_export_draws_and_the_recipes_adapter_scale(tmp_path: Path, monkeypatch):
    from mesh.model.federated_relora import FederatedReLoRAConfig
    from mesh.participant.backends.spark_native.qualify import _make_paired_ternary  # the generator the export uses
    from mesh.participant.backends.spark_native.optimized_recipe import shape_config

    bank_dir = tmp_path / "owner_bank"
    res = _export(tmp_path, monkeypatch, str(bank_dir))
    got = res["owner_host_genesis"]
    assert got["dir"] == str(bank_dir)
    assert got["sha256"] == hashlib.sha256((bank_dir / "manifest.cbor").read_bytes()).hexdigest()
    cfg = shape_config("fine3_p2_e8_k2_d128_cpu")
    layers, experts = cfg.hybrid_override_pattern.count("E"), int(cfg.n_routed_experts)
    inter, latent = int(cfg.moe_intermediate_size), int(cfg.moe_latent_dim or cfg.d_model)
    shape = {"layers": layers, "experts": experts, "inter": inter, "d_in": latent}
    bank = G.GenesisBank(bank_dir, sealed=got["sha256"], shape=shape)
    assert len(bank.manifest["files"]) == layers * experts
    # the adapter scale of the recipe the export seals for the learners (its FederatedReLoRAConfig)
    recipe_cfg = asdict(FederatedReLoRAConfig(rank=32, alpha=32.0))
    assert bank.adapter == {"rank": recipe_cfg["rank"], "alpha": recipe_cfg["alpha"], "scaling": recipe_cfg["adapter_scaling"]}
    assert bank.adapter == {"rank": 32, "alpha": 32.0, "scaling": "classic"}
    # the experts, drawn again as the export draws them for every export item (seed 42)
    gen = torch.Generator(device="cpu").manual_seed(42 + 7919)
    for layer in range(layers):
        up = _make_paired_ternary(experts, inter, latent, gen, device="cpu")
        down = _make_paired_ternary(experts, latent, inter, gen, device="cpu")
        for e in range(experts):
            b_up, b_dn, a_up, a_dn = bank.load(layer, e)
            assert torch.equal(b_up, up[e].to(torch.int8)) and torch.equal(b_dn, down[e].to(torch.int8)), (layer, e)
            assert (a_up, a_dn) == (1.0 / 64.0, 1.0 / 32.0)
