"""An expert's scale is a single precision number between folds, and the check must carry it so.

The kit stores an expert's two scales as single precision numbers.  The fold
that computes a new scale (every 8th version) uses the new value in double
precision for that one fold; every later fold reads the stored single.  The
independent check carried the double on.  From the next scale update on its
scale could then differ from the kit's in the last bit, and a master value
that lands exactly on a threshold of the coding is then coded differently.
At launch shape (29,360,128 parameters per expert) that showed within four
versions of a scale update (versions 17 to 20 of one expert in the run
launch_takeover_plain3_84bb75a); at 2,048 parameters it needs a search.

The input below was found by a search over seeds (the search recomputed every
seed with the check as it is and with the double carried on,
an unpublished measurement: about one seed in
thirty thousand differs within 24 to 33 folds; this is the earliest version
found): four learners,
one expert of 2,048 parameters, every fold made by the kit's real owner
classes.  With the double carried on the check differs from the kit at version
FIRST_DIFFERING_VERSION in four parameters (one coding group) and calls an honest owner wrong
(an unpublished measurement).

The check is told the tensor library's order of additions for the mean of the
scale update (``scale_mean_lanes``, measured on this machine): with NumPy's
mean its scale can be a rounding unit off for another reason
(tests/runtime/test_expert_owner_host_check_differential.py).
"""
from __future__ import annotations

import hashlib

import torch
from nacl.signing import SigningKey

from mesh.runtime.expert_fold_oracle import KitFoldSpec, sign_evidence_submission
from mesh.runtime.expert_owner_host_check import check_owner_host_folds
from mesh.runtime.federated_relora_evidence import encode_federated_head_evidence
from tests.runtime.test_expert_owner_host_check import D_IN, INTER, KEY, RANK, RUN_ID, SLOTS, _Owner
from tests.runtime.test_expert_owner_host_check_differential import library_mean_lanes, library_norm_lanes

SEED = 121045
FIRST_DIFFERING_VERSION = 20
LEARNERS = 4


def test_the_check_follows_the_kit_through_scale_updates_where_one_bit_of_the_scale_decides(monkeypatch):
    norm_lanes, mean_lanes = library_norm_lanes(), library_mean_lanes()
    torch.set_num_threads(1)
    owner = _Owner(monkeypatch)
    try:
        learners = [(SigningKey(hashlib.sha256(f"scale-bit-learner-{i}".encode()).digest()), 21_000 + i) for i in range(LEARNERS)]
        pubkeys = {cid: bytes(sk.verify_key).hex() for sk, cid in learners}
        width = int(owner.runtime.packed_factor_width())
        signed: list[dict] = []
        folds: list[dict] = []
        hashes: dict = {21_000: {KEY.wire_key: {}}}
        scales_seen = []
        for seq in range(1, FIRST_DIFFERING_VERSION + 1):
            st = owner.state()
            version = int(st.base_version)
            assert version == seq - 1
            for n, (sk, cid) in enumerate(learners):
                vec = (torch.randn(width, generator=torch.Generator().manual_seed(SEED * 100000 + seq * 10 + n)) * 0.6).to(torch.bfloat16)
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
            assert len(owner.folds) == n_folds + 1 and len(owner.folds[-1]["evidence_ids"]) == LEARNERS
            folds.append(dict(owner.folds[-1]))
            now = owner.state()
            hashes[21_000][KEY.wire_key][str(version + 1)] = hashlib.sha256(now.codes.numpy().astype("int8").tobytes()).hexdigest()
            scales_seen.append(tuple(float(a) for a in now.alphas.reshape(-1)))
        # The scale moved at versions 8 and 16 and nowhere else.
        moved = [v + 1 for v in range(1, len(scales_seen)) if scales_seen[v] != scales_seen[v - 1]]
        assert moved == [8, 16], moved
        spec = KitFoldSpec(
            d_in=D_IN, inter=INTER, rank=RANK, has_gate=False, adapter_alpha=4.0, adapter_scaling="rslora",
            merge_weighting="sqrt_assignment", stale_lag_alpha=float(owner.pol.stale_lag_alpha),
            robust_merge_mode="norm_clip", robust_merge_multiplier=3.0, robust_merge_min_clients=4,
            outer_learning_rate=1.0, scale_policy="macro_ema", scale_update_every=8, scale_ema=0.9,
            ternary_24=True, hysteresis=0.0625, persistent_heads=True,
            clip_norm_lanes=norm_lanes, scale_mean_lanes=mean_lanes, scale_mean_threads=1,
        )
        rep = check_owner_host_folds(
            spec=spec, slots=SLOTS, keys=[(0, 0)], folds_by_key={KEY.wire_key: folds}, signed_records=signed,
            learner_pubkeys=pubkeys, learner_code_hashes=hashes, sample_k=0, fleet_size=LEARNERS, reanchor_lag=3,
        )
        assert rep.folds_recomputed == FIRST_DIFFERING_VERSION
        assert rep.versions_compared_with_learners == FIRST_DIFFERING_VERSION
        assert rep.exact, rep.divergences
    finally:
        owner.controller.close()
