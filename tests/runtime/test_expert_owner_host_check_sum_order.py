"""The order in which a fold adds its contributors is part of the fold.

The kit's owner fold merges the contributors' weighted deltas with one tensor
library call.  That call adds the rows in blocks of 16, not strictly left to
right, so from 18 contributors on its single precision result can differ in
the last bit from a left-to-right sum.  One bit is enough to change a
parameter: a master value that lands on a keep threshold of the 2:4 coding is
kept or dropped by it.  The independent check used the left-to-right sum and
reported honest folds of 22 and 32 contributors as not exact at launch shape
(4 of 29,360,128 parameters, one coding group).

The input below is the smallest found that shows it: one expert of 2,048
parameters, ONE fold of 18 contributors (17 cannot differ: one addition
commutes), found by search over seeds.  The fold is made by the kit's real
owner classes; the check must reproduce it bit for bit.
"""
from __future__ import annotations

import dataclasses
import hashlib

import numpy as np
import torch
from nacl.signing import SigningKey

from mesh.runtime.expert_fold_oracle import (
    decode_evidence_frame_independent,
    independent_kit_fold_step,
    sign_evidence_submission,
)
from mesh.runtime.expert_owner_host_check import check_owner_host_folds, genesis_state
from mesh.runtime.federated_relora_evidence import encode_federated_head_evidence
from tests.runtime.test_expert_owner_host_check import D_IN, INTER, KEY, RANK, RUN_ID, SLOTS, _Owner
from mesh.runtime.expert_fold_oracle import KitFoldSpec  # noqa: E402

SEED = 23651
CONTRIBUTORS = 18
GROUP = [1128, 1129, 1134, 1135]   # the parameters the two orders disagree on: one group of 8


def _spec(owner, **kw):
    return KitFoldSpec(
        d_in=D_IN, inter=INTER, rank=RANK, has_gate=False, adapter_alpha=4.0, adapter_scaling="rslora",
        merge_weighting="sqrt_assignment", stale_lag_alpha=float(owner.pol.stale_lag_alpha),
        robust_merge_mode="norm_clip", robust_merge_multiplier=3.0, robust_merge_min_clients=4,
        outer_learning_rate=1.0, scale_policy="macro_ema", scale_update_every=8, scale_ema=0.9,
        ternary_24=True, hysteresis=0.0625, persistent_heads=True, **kw,
    )


def _one_fold(monkeypatch, *, chunk: str | None = None):
    if chunk is not None:
        monkeypatch.setenv("MESH_FEDERATED_RELORA_OWNER_FOLD_CLIENT_CHUNK", chunk)
    else:
        monkeypatch.delenv("MESH_FEDERATED_RELORA_OWNER_FOLD_CLIENT_CHUNK", raising=False)
    owner = _Owner(monkeypatch)
    try:
        width = int(owner.runtime.packed_factor_width())
        st = owner.state()
        common = torch.randn(width, generator=torch.Generator().manual_seed(900000 + SEED)) * 0.8
        signed, pubkeys, rows = [], {}, []
        for n in range(CONTRIBUTORS):
            sk = SigningKey(hashlib.sha256(f"sum-order-learner-{n}".encode()).digest())
            cid = 20_000 + n
            pubkeys[cid] = bytes(sk.verify_key).hex()
            own = torch.randn(width, generator=torch.Generator().manual_seed(SEED * 1000 + n)) * 0.25
            art = encode_federated_head_evidence(
                (common + own).to(torch.bfloat16), run_id=RUN_ID, membership_epoch=0, key=KEY, composer_id=cid,
                base_version=0, base_checksum=st.checksum, snapshot_sequence=1, source_step=1,
                assignment_count=100 + 10 * n, total_assignment_count=100 + 10 * n,
                codec=owner.pol.evidence_codec, semantics=owner.pol.evidence_semantics, adapter_scaling="rslora",
            ).artifact
            raw = art.to_bytes()
            signed.append(sign_evidence_submission(
                signing_key=sk, run_id=RUN_ID, round_idx=0, layer=0, expert=0, composer_id=cid, base_version=0,
                assignment_count=100 + 10 * n, codec=owner.pol.evidence_codec, raw_wire_bytes=raw,
            ))
            _man, vec = decode_evidence_frame_independent(raw, prefix_elements=0)
            rows.append((cid, 0, 100 + 10 * n, vec))
            owner.controller.receive_evidence(cid, art)
        owner.fold_to(1)
        assert len(owner.folds) == 1 and len(owner.folds[0]["evidence_ids"]) == CONTRIBUTORS, owner.folds
        kit = owner.state().codes.clone().numpy().astype("int8").reshape(-1)
        return owner, kit, signed, pubkeys, rows, list(owner.folds)
    finally:
        owner.controller.close()


def _recompute(spec, rows):
    masters, codes, alphas = genesis_state(0, 0, INTER, D_IN)
    _m, codes, _a, _n = independent_kit_fold_step(
        masters=masters, prev_codes=codes, prev_alphas=alphas, anchors={}, accepted_rows=rows,
        current_version=0, spec=spec,
    )
    return np.concatenate([np.asarray(c, dtype=np.int8).reshape(-1) for c in codes])


def test_the_check_reproduces_a_kit_fold_of_eighteen_contributors_bit_for_bit(monkeypatch):
    owner, kit, signed, pubkeys, rows, folds = _one_fold(monkeypatch)
    hashes = {20_000: {KEY.wire_key: {"1": hashlib.sha256(kit.tobytes()).hexdigest()}}}
    rep = check_owner_host_folds(
        spec=_spec(owner), slots=SLOTS, keys=[(0, 0)], folds_by_key={KEY.wire_key: folds},
        signed_records=signed, learner_pubkeys=pubkeys, learner_code_hashes=hashes,
        sample_k=0, fleet_size=CONTRIBUTORS, reanchor_lag=3,
    )
    assert rep.folds_recomputed == 1 and rep.rows_folded == CONTRIBUTORS
    assert rep.exact, rep.divergences


def test_a_left_to_right_sum_gives_other_parameters_for_the_same_fold(monkeypatch):
    """What the check did before: it differs from the kit in one coding group, on this input."""
    owner, kit, _signed, _pubkeys, rows, _folds = _one_fold(monkeypatch)
    in_kit_order = _recompute(_spec(owner), rows)
    left_to_right = _recompute(dataclasses.replace(_spec(owner), merge_sum_block=0), rows)
    assert np.array_equal(in_kit_order, kit)
    assert np.nonzero(left_to_right != kit)[0].tolist() == GROUP


def test_the_kit_fold_depends_on_its_chunk_setting_and_the_check_follows_it(monkeypatch):
    """The kit's chunk setting (how many contributors it expands at once, a memory
    setting) changes the order of additions.  The check is exact only when it is
    told the same value; the sealed profile must therefore carry it or leave it
    at the default on every owner."""
    owner, kit8, _s, _p, rows, _f = _one_fold(monkeypatch, chunk="8")
    assert np.array_equal(_recompute(_spec(owner, merge_client_chunk=8), rows), kit8)
    owner, kit0, _s, _p, rows0, _f = _one_fold(monkeypatch, chunk="0")
    assert np.array_equal(_recompute(_spec(owner, merge_client_chunk=0), rows0), kit0)
