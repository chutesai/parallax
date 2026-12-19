"""Layer 3: what the held-out loss probe evaluates, its cost from the committed launch-shape
measurement, the bisection over contributors, and the wiring into the commit path behind the
sealed `update_guards.loss_probe_enabled`. The evaluation itself is a callback: no reference
machine service exists yet, so nothing here runs the launch-shape model.
"""
from __future__ import annotations

import math
from types import SimpleNamespace

import torch
import torch.nn as nn
import torch.nn.functional as F

from mesh.control.update_guards import default_policy, public_v1_pending_keys, public_v1_policy
from mesh.guards.engine import TrunkUpdateGuard
from mesh.guards.ledger import LedgerEntry, RoundContributionLedger
from mesh.guards.loss_probe import (
    LossProbeReferenceStub,
    LossProbeSpec,
    launch_shape_loss_probe_cost,
)
from mesh.runtime.trunk_syncer.wire import ACCEPTED, KIND_UPDATE


def _fake_commit_record(version: int, identities: list[str], digest: str = "d1"):
    contribs = [
        SimpleNamespace(node_id=ident, offer_id=f"o-v{version}-{ident}", disposition=ACCEPTED)
        for ident in identities
    ]
    return SimpleNamespace(
        version=version,
        kind=KIND_UPDATE,
        reason="cohort_full",
        digest=digest,
        contributors=contribs,
    )


def test_layer3_spec_and_cost_come_from_the_committed_launch_shape_measurement() -> None:
    spec = LossProbeSpec.launch_shape_default()
    assert spec.shape_id == "fine3_p20_e96_k10_f7168"
    assert spec.total_params >= 55_000_000_000 and spec.weights_bf16_gib > 100.0
    assert (spec.validation_batch_seqs, spec.seq_len, spec.validation_tokens) == (16, 4096, 65_536)
    assert spec.cpu_small_host_feasible is False and "Spark" in spec.reference_host
    assert "paired" in spec.before_after_protocol and "NOT calibrated" in spec.before_after_protocol

    cost = launch_shape_loss_probe_cost(round_period_s=24 * 39.7)
    # The forward time is the measured training forward phase on the two reference machines.
    assert cost["forward_s_per_probe"] == [10.14, 10.39]
    assert cost["linear_token_scaling_applied"] is False
    assert "unpublished engineering notes" in cost["source"]
    assert cost["normal_round_forward_passes"] == 1
    assert cost["bisect_forward_passes_worst"] == 5 + 2 * 8 + 1
    assert cost["bisect_forward_s_worst"] == round(10.39 * 22, 1)
    assert cost["cpu_only_trusted_host_feasible"] is False
    assert 0.0 < cost["reference_machine_share_normal_round"] < 0.02
    # A smaller batch scales linearly in tokens and says that it was scaled.
    small = launch_shape_loss_probe_cost(val_tokens=8192)
    assert small["linear_token_scaling_applied"] is True
    assert small["forward_s_per_probe"] == [round(10.14 / 8, 2), round(10.39 / 8, 2)]


def test_guard_status_says_when_the_probe_is_sealed_on_without_a_reference_machine() -> None:
    g_on = TrunkUpdateGuard.from_run_object({"update_guards": public_v1_policy(**public_v1_pending_keys("layer3_loss_probe"))})
    assert g_on is not None
    assert g_on.status_dict()["loss_probe"] == "sealed_on_but_no_reference_machine_attached"
    g_on.attach_loss_probe_stub(LossProbeReferenceStub(eval_subset_loss=lambda ids: 1.0, initial_clean_loss=1.0))
    assert g_on.status_dict()["loss_probe"] == "attached"
    g_off = TrunkUpdateGuard.from_run_object({"update_guards": default_policy()})
    assert g_off is not None and g_off.status_dict()["loss_probe"] == "off"


def test_layer3_wired_into_record_commit_behind_sealed_flag() -> None:
    ids = [f"n{i}" for i in range(16)]
    culprit = "n11"

    # 1. Sealed flag OFF (default_policy): stub attached, MUST NOT run on commit
    g_off = TrunkUpdateGuard.from_run_object({"update_guards": default_policy(loss_probe_enabled=False)})
    assert g_off is not None
    stub_off = LossProbeReferenceStub(
        max_regression=0.02,
        initial_clean_loss=2.50,
        eval_subset_loss=lambda subset: 3.10 if culprit in subset else 2.45,
    )
    g_off.attach_loss_probe_stub(stub_off)
    g_off.record_commit(0, _fake_commit_record(1, ids))
    assert stub_off.probes_run == 0
    assert g_off.last_loss_probe_result is None

    # 2. Sealed flag ON (public_v1_policy): stub runs automatically on KIND_UPDATE!
    g_on = TrunkUpdateGuard.from_run_object({"update_guards": public_v1_policy(**public_v1_pending_keys("layer3_loss_probe"))})
    assert g_on is not None
    assert g_on.policy.loss_probe_enabled is True
    stub_on = LossProbeReferenceStub(
        max_regression=g_on.policy.loss_probe_max_regression,
        initial_clean_loss=2.50,
        eval_subset_loss=lambda subset: 3.10 if culprit in subset else 2.45,
    )
    g_on.attach_loss_probe_stub(stub_on)

    # Seed escrow & ledger for round 1 (clean) and round 2 (poisoned by culprit)
    clean_ids = [x for x in ids if x != culprit]
    for ident in ids:
        g_on.escrow.deposit(ident, round_id=1, grant_id=f"g-{ident}", credit=100.0, weight=1.0)
    g_on.ledger.record_round(
        RoundContributionLedger(
            fragment_id=0, version=1, cls="rda", base_digest="d0", merged_digest="d1",
            entries=[LedgerEntry(x, f"o-v1-{x}", 1.0, 1.0, f"c1-{x}", "", 1024) for x in clean_ids],
        )
    )
    g_on.record_commit(0, _fake_commit_record(1, clean_ids, digest="d1"))
    assert stub_on.probes_run == 1
    assert stub_on.total_forward_passes == 1
    assert g_on.last_loss_probe_result is not None
    assert not g_on.last_loss_probe_result.regression_detected
    assert math.isclose(stub_on.last_clean_loss, 2.45, rel_tol=1e-6)
    assert stub_on.last_probe_s >= 0.0

    # Round 2: culprit injects subtle poison -> automatic bisect, strike + escrow slash + rollback plan!
    g_on.ledger.record_round(
        RoundContributionLedger(
            fragment_id=0, version=2, cls="rda", base_digest="d1", merged_digest="d2",
            entries=[LedgerEntry(x, f"o-v2-{x}", 1.0, 1.0, f"c2-{x}", "", 1024) for x in ids],
        )
    )
    g_on.record_commit(0, _fake_commit_record(2, ids, digest="d2"))
    res2 = g_on.last_loss_probe_result
    assert res2 is not None
    assert res2.regression_detected is True
    assert res2.blamed_identities == (culprit,)
    assert g_on.escrow.escrowed_balance(culprit) == 0.0
    assert g_on.escrow.escrowed_balance("n0") == 100.0
    assert g_on.reputation.status(culprit).rejected_count == 1
    assert g_on.reputation.status("n0").rejected_count == 0
    plan = g_on.last_loss_probe_rollback_plan
    assert plan is not None
    assert plan.rollback_to_version == 1
    assert plan.rounds_to_replay == (2,)
    assert f"o-v2-{culprit}" in plan.excluded_offers_by_version[2]


def test_layer3_real_torch_small_model_probe_and_bisect() -> None:
    """Probe and bisect on a toy model with real forward passes (a toy: not the launch shape)."""
    torch.manual_seed(42)
    vocab, d_model, seq_len = 512, 64, 64
    model = nn.Sequential(
        nn.Embedding(vocab, d_model),
        nn.Linear(d_model, d_model),
        nn.ReLU(),
        nn.Linear(d_model, vocab),
    )
    # Fixed held-out validation batch (never trained on)
    val_x = torch.randint(0, vocab, (4, seq_len))
    val_y = (val_x + 1) % vocab
    # Training batch with same underlying next-token rule
    tr_x = torch.randint(0, vocab, (8, seq_len))
    tr_y = (tr_x + 1) % vocab

    base_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

    def eval_state_loss(state_dict: dict[str, torch.Tensor]) -> float:
        model.load_state_dict(state_dict)
        with torch.no_grad():
            logits = model(val_x)
            return float(F.cross_entropy(logits.reshape(-1, vocab), val_y.reshape(-1)).item())

    loss_before = eval_state_loss(base_state)

    # Compute honest gradient update delta from real backprop
    model.load_state_dict(base_state)
    opt = torch.optim.SGD(model.parameters(), lr=0.4)
    opt.zero_grad()
    loss_tr = F.cross_entropy(model(tr_x).reshape(-1, vocab), tr_y.reshape(-1))
    loss_tr.backward()
    opt.step()
    honest_delta = {k: (v.detach() - base_state[k]) for k, v in model.state_dict().items()}

    # Build 16 learners: 15 honest (+small noise), 1 hostile poisoner (anti-gradient 25x on output head)
    ids = [f"L{i}" for i in range(16)]
    culprit = "L9"
    deltas: dict[str, dict[str, torch.Tensor]] = {}
    for i, ident in enumerate(ids):
        if ident == culprit:
            deltas[ident] = {k: (-400.0 * honest_delta[k]) for k in base_state}
        else:
            g = torch.Generator().manual_seed(100 + i)
            deltas[ident] = {
                k: honest_delta[k] + 0.02 * torch.randn(honest_delta[k].shape, generator=g) * honest_delta[k].std().clamp(min=1e-6)
                for k in base_state
            }

    def eval_subset_loss(subset: list[str] | tuple[str, ...]) -> float:
        cand = {}
        k_n = float(len(subset))
        for k in base_state:
            acc = torch.zeros_like(base_state[k])
            for ident in subset:
                acc.add_(deltas[ident][k])
            cand[k] = base_state[k] + acc / k_n
        return eval_state_loss(cand)

    stub = LossProbeReferenceStub(
        max_regression=0.02,
        initial_clean_loss=loss_before,
        eval_subset_loss=eval_subset_loss,
    )
    res = stub.probe_round(identities=ids, loss_before=loss_before)
    assert res is not None
    assert res.regression_detected is True
    assert res.blamed_identities == (culprit,)
    assert res.loss_after_clean < loss_before
    assert res.forward_passes <= 12
    assert stub.last_probe_s > 0.0
