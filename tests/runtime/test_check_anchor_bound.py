"""The independent fold check restates the kit's bound on remembered contributors.

Found by the census lane's two runs at 1,024 simulated learners (an unpublished measurement): the
check's cohort part found nothing, its fold recomputation differed from what learners decoded on experts that
had passed their 15th to 23rd version, with and without the tensor library's lane count given to the check.

The kit's owner keeps, per expert, the last row of at most 256 contributors (the open-fleet sparse fold:
``federated_relora.py``, ``max_sparse = 256``, the contributor that contributed longest ago is forgotten first) and
folds a row as its difference from that contributor's remembered row.  The independent recomputation
(``expert_fold_oracle.independent_kit_fold_step``) remembered every contributor for ever.  An expert that more
than 256 different learners have contributed to, one of whom the kit has forgotten and who contributes again:
the kit folds the whole row, the recomputation folded a difference.  A sampled cohort of a large fleet gets there
within some twenty versions (16 new contributors a version); with every learner in every cohort and fewer than
256 learners an expert, as in every earlier run, never.

Here: the kit's real owner bridge and controller (the construction of tests/runtime/test_expert_owner_host_check.py)
fold 66 versions of 4 new contributors each (264 contributors), then a version to which the first four contribute
again.
"""
from __future__ import annotations

import hashlib

import torch
from nacl.signing import SigningKey

from mesh.runtime.expert_fold_oracle import KitFoldSpec, sign_evidence_submission
from mesh.runtime.expert_owner_host_check import check_owner_host_folds
from mesh.runtime.federated_relora_evidence import encode_federated_head_evidence
from mesh.runtime.federated_relora_state import decode_federated_expert_state
from tests.runtime.test_expert_owner_host_check import D_IN, INTER, KEY, RANK, RUN_ID, SLOTS, _Owner

NEW_VERSIONS = 66          # 4 new contributors each: 264, more than the kit remembers (256)


def test_the_check_forgets_a_contributor_when_the_kit_does(monkeypatch):
    owner = _Owner(monkeypatch)
    try:
        width = int(owner.runtime.packed_factor_width())
        signed: list[dict] = []
        pubkeys: dict[int, str] = {}
        keys: dict[int, SigningKey] = {}
        sequences: dict[int, int] = {}
        hashes: dict[int, dict] = {20_000: {KEY.wire_key: {}}}
        codes = owner.state().codes.clone()
        hashes[20_000][KEY.wire_key]["0"] = hashlib.sha256(codes.numpy().astype("int8").tobytes()).hexdigest()
        for version in range(NEW_VERSIONS + 1):
            st = owner.state()
            # versions 0..65: four new contributors each; version 66: the first four again
            first = 20_000 + 4 * (version if version < NEW_VERSIONS else 0)
            for n, cid in enumerate(range(first, first + 4)):
                sk = keys.setdefault(cid, SigningKey(hashlib.sha256(f"anchor-bound-learner-{cid}".encode()).digest()))
                pubkeys[cid] = bytes(sk.verify_key).hex()
                seq = sequences[cid] = sequences.get(cid, 0) + 1
                g = torch.Generator().manual_seed(7000 + version * 100 + n)
                common = torch.Generator().manual_seed(9000 + version)
                vec = (torch.randn(width, generator=common) * 0.8 + torch.randn(width, generator=g) * 0.25).to(torch.bfloat16)
                art = encode_federated_head_evidence(
                    vec, run_id=RUN_ID, membership_epoch=0, key=KEY, composer_id=cid, base_version=version,
                    base_checksum=st.checksum, snapshot_sequence=seq, source_step=version + 1,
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
            dec = decode_federated_expert_state(
                art_out.payload, codes if art_out.manifest.kind != "keyframe" else torch.empty(0, dtype=torch.int8),
                expected_kind=art_out.manifest.kind, expected_base_version=art_out.manifest.base_version,
                expected_new_version=art_out.manifest.new_version, expected_state_checksum=art_out.manifest.new_checksum,
            )
            codes = dec.codes.clone()
            hashes[20_000][KEY.wire_key][str(version + 1)] = hashlib.sha256(codes.numpy().astype("int8").tobytes()).hexdigest()
        # the kit remembers 256 of the 264 contributors: the first eight are forgotten, four of them came back
        store = owner.bridge.coordinator.sparse_owner_factor_anchors[(0, 0)]
        assert len(store) == 256 and 20_004 not in store and 20_000 in store
        spec = KitFoldSpec(
            d_in=D_IN, inter=INTER, rank=RANK, has_gate=False, adapter_alpha=4.0, adapter_scaling="rslora",
            merge_weighting="sqrt_assignment", stale_lag_alpha=float(owner.pol.stale_lag_alpha),
            robust_merge_mode="norm_clip", robust_merge_multiplier=3.0, robust_merge_min_clients=4,
            outer_learning_rate=1.0, scale_policy="macro_ema", scale_update_every=8, scale_ema=0.9,
            ternary_24=True, hysteresis=0.0625, persistent_heads=True,
        )
        rep = check_owner_host_folds(
            spec=spec, slots=SLOTS, keys=[(0, 0)], folds_by_key={KEY.wire_key: list(owner.folds)},
            signed_records=signed, learner_pubkeys=pubkeys, learner_code_hashes=hashes,
            sample_k=0, fleet_size=4, reanchor_lag=3,
        )
        assert rep.folds_recomputed == NEW_VERSIONS + 1 and rep.rows_folded == 4 * (NEW_VERSIONS + 1)
        differ = [d for d in rep.divergences if d["kind"] == "PARAMETERS_DIFFER"]
        assert rep.exact, (
            f"{len(rep.divergences)} divergences, the first at version {min((d['version'] for d in differ), default=None)}: "
            f"{rep.divergences[:2]}")
    finally:
        owner.controller.close()
