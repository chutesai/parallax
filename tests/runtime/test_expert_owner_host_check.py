"""The independent check of owner host folds: what it accepts and what it refuses.

The folds here are made by the KIT's real owner classes in this process (the
same construction the slot worker uses); the check recomputes them from
signed evidence with the specification's NumPy fold.  The end-to-end proof
runs the same check against owner processes and learner processes.
"""
from __future__ import annotations

import hashlib
import time

import pytest
import torch
from nacl.signing import SigningKey

from mesh.model.federated_relora import (
    FederatedReLoRAAdamW,
    FederatedReLoRAConfig,
    FederatedReLoRACoordinator,
    FederatedReLoRALayerRuntime,
)
from mesh.model.federated_relora_async import FederatedReLoRAAsyncBridge
from mesh.model.federated_relora_controller import (
    FederatedReLoRAAsyncController,
    FederatedReLoRAControllerConfig,
)
from mesh.model.moe_offload import OffloadedExpertState
from mesh.runtime.async_expert_state import ExpertStateKey
from mesh.runtime.expert_fold_oracle import KitFoldSpec, sign_evidence_submission
from mesh.runtime.expert_owner_host import deterministic_genesis_codes
from mesh.runtime.expert_owner_host_check import check_owner_host_folds
from mesh.runtime.federated_relora_evidence import encode_federated_head_evidence
from mesh.runtime.federated_relora_state import decode_federated_expert_state
from mesh.runtime.legacy_expert_profile import (
    apply_expert_lane_env,
    extract_expert_lane_policy,
    scale_1k_expert_lane_config,
)

RUN_ID = "run-owner-host-check"
SLOTS, EXPERTS, INTER, D_IN, RANK = 2, 4, 32, 32, 4
KEY = ExpertStateKey(0, 0)


class _Owner:
    """The kit's owner for slot 0, built as the slot worker builds it."""

    def __init__(self, monkeypatch, *, lie: str = ""):
        elc = scale_1k_expert_lane_config(
            sample_k=0, owner_max_contributors=32, reanchor_lag=3, owner_host_slots=SLOTS,
        )
        for k, v in elc["env"].items():
            if k.startswith(("MESH_TERNARY_", "MESH_FEDERATED_RELORA_ROBUST")):
                monkeypatch.setenv(k, v)
        monkeypatch.delenv("MESH_FEDERATED_RELORA_OWNER_MODULUS", raising=False)
        self.elc = elc
        self.pol = extract_expert_lane_policy(elc)
        cfg = FederatedReLoRAConfig(
            rank=RANK, alpha=4.0, merge_rule="fleet_average", merge_weighting="sqrt_assignment",
            adapter_scaling="rslora", persistent_heads=True, factor_wire_format=self.pol.evidence_codec,
            factor_wire_semantics=self.pol.evidence_semantics, scale_policy="macro_ema",
            scale_update_every=8, scale_ema=0.9,
        )
        t_up = torch.zeros((EXPERTS, INTER, D_IN), dtype=torch.int8)
        t_dn = torch.zeros((EXPERTS, D_IN, INTER), dtype=torch.int8)
        owned = [e for e in range(EXPERTS) if e % SLOTS == 0]
        mu, md = {}, {}
        for e in owned:
            up, dn = deterministic_genesis_codes(0, e, INTER, D_IN)
            t_up[e], t_dn[e] = up, dn
            mu[e], md[e] = up.float() * 0.125, dn.float() * 0.125
        bank = OffloadedExpertState(
            layer_key="moe0", expert_ids=list(range(EXPERTS)), n_routed_experts=EXPERTS,
            t_up=t_up, t_dn=t_dn, a_up=torch.full((EXPERTS,), 0.125), a_dn=torch.full((EXPERTS,), 0.125),
            masters_up=mu, masters_dn=md, train_wgrads=False, owned_lids=set(owned), need_step_buffers=False,
        )
        self.runtime = FederatedReLoRALayerRuntime(state=bank, layer_ordinal=0, composer_id=0, world_size=SLOTS, config=cfg)
        coord = FederatedReLoRACoordinator([self.runtime], FederatedReLoRAAdamW([self.runtime], cfg), composer_id=0, world_size=SLOTS)
        self.bridge = FederatedReLoRAAsyncBridge(coord, run_id=RUN_ID, membership_epoch=0, expert_lane_policy=self.pol)
        self.published: list = []
        self.controller = FederatedReLoRAAsyncController(
            self.bridge,
            config=FederatedReLoRAControllerConfig(
                evidence_bytes_per_step=64 << 20, state_bytes_per_step=64 << 20, activation_delay_steps=1, evidence_quorum=3,
            ),
            send_evidence=lambda _e: None, send_state=lambda art, **_k: self.published.append(art),
            expert_lane_policy=self.pol,
        )
        self.controller._capture_due = lambda *a, **k: None
        self.controller._capture_due_batched = lambda *a, **k: None
        self.folds: list[dict] = []
        honest = self.bridge.commit_evidence_cohort

        def commit(*a, **k):
            roster = [x for x in k["evidence"] if x is not None]
            journalled = [str(x.manifest.idempotency_key) for x in roster]
            kw = dict(k)
            if lie and not self.folds and len(roster) >= 3:
                kw["evidence"] = tuple(self._lie(lie, roster))
            res = honest(*a, **kw)
            if res is not None:
                self.folds.append({"new_version": int(res.artifact.manifest.new_version), "evidence_ids": journalled})
            return res

        self.bridge.commit_evidence_cohort = commit
        self.step = 1

    def _lie(self, lie: str, roster):
        def reencode(like, vec):
            m = like.manifest
            return encode_federated_head_evidence(
                vec, run_id=m.run_id, membership_epoch=m.membership_epoch, key=m.key, composer_id=m.composer_id,
                base_version=m.base_version, base_checksum=m.base_checksum, snapshot_sequence=m.snapshot_sequence,
                source_step=m.source_step, assignment_count=m.assignment_count,
                total_assignment_count=m.total_assignment_count, codec=m.codec, semantics="absolute",
                adapter_scaling="rslora",
            ).artifact

        if lie == "drop_one":
            return roster[1:]
        if lie == "scale_one":
            return [reencode(roster[0], (roster[0].decode_factor_row().float() * 1000.0).to(torch.bfloat16))] + roster[1:]
        if lie == "swap_two":
            a, b = roster[0], roster[1]
            return [reencode(a, b.decode_factor_row()), reencode(b, a.decode_factor_row())] + roster[2:]
        raise AssertionError(lie)

    def state(self):
        return self.bridge.read_authoritative_state(runtime_index=0, expert_id=0, force_checksum=True)

    def fold_to(self, version: int):
        self.step += 1
        bumped = time.monotonic()
        dl = time.monotonic() + 15.0
        while time.monotonic() < dl and int(self.state().base_version) < version:
            if time.monotonic() - bumped >= 0.3:
                self.step += 1
                bumped = time.monotonic()
            self.controller._fold_ready_owner_evidence(completed_step=self.step)
            self.controller._flush_state_batches(completed_step=self.step)
            self.controller.poll(completed_step=self.step, mutate=True)
            time.sleep(0.01)
        assert int(self.state().base_version) == version


def _run(monkeypatch, *, lie: str = "", forge_extra: bool = False):
    owner = _Owner(monkeypatch, lie=lie)
    try:
        learners = []
        for i in range(4):
            sk = SigningKey(hashlib.sha256(f"check-learner-{i}".encode()).digest())
            learners.append((sk, 20_000 + i))
        pubkeys = {cid: bytes(sk.verify_key).hex() for sk, cid in learners}
        width = int(owner.runtime.packed_factor_width())
        signed: list[dict] = []
        hashes: dict[int, dict] = {20_000: {KEY.wire_key: {}}}
        codes = owner.state().codes.clone()
        hashes[20_000][KEY.wire_key]["0"] = hashlib.sha256(codes.numpy().astype("int8").tobytes()).hexdigest()
        for version in (0, 1):
            st = owner.state()
            for n, (sk, cid) in enumerate(learners):
                g = torch.Generator().manual_seed(7000 + version * 100 + n)
                common = torch.Generator().manual_seed(9000 + version)
                vec = (torch.randn(width, generator=common) * 0.8 + torch.randn(width, generator=g) * 0.25).to(torch.bfloat16)
                art = encode_federated_head_evidence(
                    vec, run_id=RUN_ID, membership_epoch=0, key=KEY, composer_id=cid, base_version=version,
                    base_checksum=st.checksum, snapshot_sequence=version + 1, source_step=version + 1,
                    assignment_count=100 + 10 * n, total_assignment_count=100 + 10 * n,
                    codec=owner.pol.evidence_codec, semantics=owner.pol.evidence_semantics, adapter_scaling="rslora",
                ).artifact
                signed.append(sign_evidence_submission(
                    signing_key=sk, run_id=RUN_ID, round_idx=0, layer=0, expert=0, composer_id=cid,
                    base_version=version, assignment_count=100 + 10 * n, codec=owner.pol.evidence_codec,
                    raw_wire_bytes=art.to_bytes(),
                ))
                owner.controller.receive_evidence(cid, art)
            n_pub = len(owner.published)
            owner.fold_to(version + 1)
            art_out = owner.published[n_pub]
            # What a learner does with a published version: decode it and hash the parameters.
            dec = decode_federated_expert_state(
                art_out.payload, codes if art_out.manifest.kind != "keyframe" else torch.empty(0, dtype=torch.int8),
                expected_kind=art_out.manifest.kind, expected_base_version=art_out.manifest.base_version,
                expected_new_version=art_out.manifest.new_version, expected_state_checksum=art_out.manifest.new_checksum,
            )
            codes = dec.codes.clone()
            hashes[20_000][KEY.wire_key][str(version + 1)] = hashlib.sha256(codes.numpy().astype("int8").tobytes()).hexdigest()
        folds = list(owner.folds)
        if forge_extra:
            folds[1] = dict(folds[1], evidence_ids=list(folds[1]["evidence_ids"]) + ["run:0:moe0.expert0:99999:1:1"])
        spec = KitFoldSpec(
            d_in=D_IN, inter=INTER, rank=RANK, has_gate=False, adapter_alpha=4.0, adapter_scaling="rslora",
            merge_weighting="sqrt_assignment", stale_lag_alpha=float(owner.pol.stale_lag_alpha),
            robust_merge_mode="norm_clip", robust_merge_multiplier=3.0, robust_merge_min_clients=4,
            outer_learning_rate=1.0, scale_policy="macro_ema", scale_update_every=8, scale_ema=0.9,
            ternary_24=True, hysteresis=0.0625, persistent_heads=True,
        )
        return check_owner_host_folds(
            spec=spec, slots=SLOTS, keys=[(0, 0), (0, 2)], folds_by_key={KEY.wire_key: folds},
            signed_records=signed, learner_pubkeys=pubkeys, learner_code_hashes=hashes,
            sample_k=0, fleet_size=4, reanchor_lag=3,
        ), signed, pubkeys, hashes, folds, spec
    finally:
        owner.controller.close()


def test_honest_owner_is_exact_and_parameters_really_change(monkeypatch):
    rep, *_ = _run(monkeypatch)
    assert rep.exact, rep.divergences
    assert rep.folds_recomputed == 2 and rep.rows_folded == 8
    assert rep.parameters_changed > 0
    assert rep.signatures_verified == 8
    assert rep.keys_checked == 2 and rep.keys_folded == 1
    assert rep.versions_compared_with_learners == 3


@pytest.mark.parametrize("lie", ["drop_one", "scale_one", "swap_two"])
def test_an_owner_that_folds_something_else_than_it_journalled_is_caught(monkeypatch, lie):
    rep, *_ = _run(monkeypatch, lie=lie)
    assert not rep.exact
    assert any(d["kind"] == "PARAMETERS_DIFFER" for d in rep.divergences), rep.divergences


def test_evidence_no_learner_signed_and_tampered_records_are_refused(monkeypatch):
    rep, *_ = _run(monkeypatch, forge_extra=True)
    assert not rep.exact
    assert any(d["kind"] == "FOLDED_EVIDENCE_NO_LEARNER_SIGNED" for d in rep.divergences)

    rep2, signed, pubkeys, hashes, folds, spec = _run(monkeypatch)
    assert rep2.exact
    # A record whose bytes were altered after signing.
    bad = [dict(r) for r in signed]
    bad[0]["wire_sha256"] = "0" * 64
    rep3 = check_owner_host_folds(
        spec=spec, slots=SLOTS, keys=[(0, 0)], folds_by_key={KEY.wire_key: folds}, signed_records=bad,
        learner_pubkeys=pubkeys, learner_code_hashes=hashes, sample_k=0, fleet_size=4, reanchor_lag=3,
    )
    assert not rep3.exact and rep3.signatures_failed == 1
    # The same evidence named in two folds.
    twice = [folds[0], dict(folds[1], evidence_ids=list(folds[0]["evidence_ids"]))]
    rep4 = check_owner_host_folds(
        spec=spec, slots=SLOTS, keys=[(0, 0)], folds_by_key={KEY.wire_key: twice}, signed_records=signed,
        learner_pubkeys=pubkeys, learner_code_hashes=hashes, sample_k=0, fleet_size=4, reanchor_lag=3,
    )
    assert not rep4.exact
    assert any(d["kind"] == "EVIDENCE_FOLDED_TWICE" for d in rep4.divergences)


def test_a_version_step_without_a_fold_must_leave_the_parameters_unchanged(monkeypatch):
    rep, signed, pubkeys, hashes, folds, spec = _run(monkeypatch)
    assert rep.exact
    wk = KEY.wire_key
    same = hashes[20_000][wk]["2"]
    stepped = list(folds) + [{"new_version": 3, "evidence_ids": [], "rekey": True}]
    args = dict(spec=spec, slots=SLOTS, keys=[(0, 0)], signed_records=signed, learner_pubkeys=pubkeys,
                sample_k=0, fleet_size=4, reanchor_lag=3)
    ok = check_owner_host_folds(
        folds_by_key={wk: stepped}, learner_code_hashes={20_000: {wk: dict(hashes[20_000][wk], **{"3": same})}}, **args)
    assert ok.exact and ok.keyframe_version_steps == 1
    # The owner used the step to slip in different parameters.
    bad = check_owner_host_folds(
        folds_by_key={wk: stepped}, learner_code_hashes={20_000: {wk: dict(hashes[20_000][wk], **{"3": "0" * 64})}}, **args)
    assert not bad.exact and any(d["kind"] == "PARAMETERS_DIFFER" for d in bad.divergences)
    # Without the step in the journal the version has no explanation.
    gap = check_owner_host_folds(
        folds_by_key={wk: list(folds)}, learner_code_hashes={20_000: {wk: dict(hashes[20_000][wk], **{"3": same})}}, **args)
    assert not gap.exact


def test_folds_across_a_version_step_without_a_fold_and_two_scale_updates_are_exact(monkeypatch):
    """A repair keyframe made by the kit itself (a version step without a fold), then folds
    through the kit's scale update (it comes with the version whose number is a multiple of 8,
    whether or not every earlier version was a fold).  The check must follow all of it."""
    owner = _Owner(monkeypatch)
    try:
        learners = [(SigningKey(hashlib.sha256(f"scale-learner-{i}".encode()).digest()), 21_000 + i) for i in range(4)]
        pubkeys = {cid: bytes(sk.verify_key).hex() for sk, cid in learners}
        width = int(owner.runtime.packed_factor_width())
        signed: list[dict] = []
        folds: list[dict] = []
        hashes = {21_000: {KEY.wire_key: {}}}

        def fold_once(seq: int) -> None:
            st = owner.state()
            version = int(st.base_version)
            for n, (sk, cid) in enumerate(learners):
                vec = (torch.randn(width, generator=torch.Generator().manual_seed(4000 + seq * 10 + n)) * 0.6).to(torch.bfloat16)
                art = encode_federated_head_evidence(
                    vec, run_id=RUN_ID, membership_epoch=0, key=KEY, composer_id=cid, base_version=version,
                    base_checksum=st.checksum, snapshot_sequence=seq, source_step=seq, assignment_count=100,
                    total_assignment_count=100, codec=owner.pol.evidence_codec, semantics=owner.pol.evidence_semantics,
                    adapter_scaling="rslora",
                ).artifact
                signed.append(sign_evidence_submission(
                    signing_key=sk, run_id=RUN_ID, round_idx=0, layer=0, expert=0, composer_id=cid, base_version=version,
                    assignment_count=100, codec=owner.pol.evidence_codec, raw_wire_bytes=art.to_bytes(),
                ))
                owner.controller.receive_evidence(cid, art)
            n_folds = len(owner.folds)
            owner.fold_to(version + 1)
            assert len(owner.folds) == n_folds + 1
            folds.append(dict(owner.folds[-1]))
            hashes[21_000][KEY.wire_key][str(version + 1)] = hashlib.sha256(
                owner.state().codes.numpy().astype("int8").tobytes()).hexdigest()

        for seq in range(1, 4):
            fold_once(seq)
        # A version step without a fold, made by the kit itself.
        before = owner.state()
        assert owner.controller.schedule_repair_keyframe(KEY)
        owner.fold_to(int(before.base_version) + 1)
        after = owner.state()
        assert torch.equal(after.codes, before.codes) and len(owner.folds) == 3
        folds.append({"new_version": int(after.base_version), "evidence_ids": [], "rekey": True})
        hashes[21_000][KEY.wire_key][str(int(after.base_version))] = hashlib.sha256(
            after.codes.numpy().astype("int8").tobytes()).hexdigest()
        # Folds 4 to 16 make versions 5 to 17, through the scale updates at versions 8 and 16.
        for seq in range(4, 17):
            fold_once(seq)
        assert [float(a) for a in owner.state().alphas.reshape(-1)] != [0.125, 0.125], "the scale never moved: the test shows nothing"
        spec = KitFoldSpec(
            d_in=D_IN, inter=INTER, rank=RANK, has_gate=False, adapter_alpha=4.0, adapter_scaling="rslora",
            merge_weighting="sqrt_assignment", stale_lag_alpha=float(owner.pol.stale_lag_alpha),
            robust_merge_mode="norm_clip", robust_merge_multiplier=3.0, robust_merge_min_clients=4,
            outer_learning_rate=1.0, scale_policy="macro_ema", scale_update_every=8, scale_ema=0.9,
            ternary_24=True, hysteresis=0.0625, persistent_heads=True,
        )
        rep = check_owner_host_folds(
            spec=spec, slots=SLOTS, keys=[(0, 0)], folds_by_key={KEY.wire_key: folds}, signed_records=signed,
            learner_pubkeys=pubkeys, learner_code_hashes=hashes, sample_k=0, fleet_size=4, reanchor_lag=3,
        )
        assert rep.folds_recomputed == 16 and rep.keyframe_version_steps == 1
        assert rep.exact, rep.divergences
    finally:
        owner.controller.close()
