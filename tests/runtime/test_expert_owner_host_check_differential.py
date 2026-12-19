"""Randomized differential test: the independent check against the kit's real owner fold.

The independent check (``mesh.runtime.expert_owner_host_check``) was found wrong three
times, each time only by a launch-shape run: the order of additions from 18 contributors
on, the precision of the scale after a scale update, and (in the driver) keys looked up by
a composer id that changes.  Its small tests used 3, 4 or 18 contributors.  Here the kit's
real owner classes make folds over the whole range the launch shape reaches and beyond:

* 1 to 64 contributors per fold, every count at least once over the seeds (the kit merges
  in chunks of 32, each chunk summed in blocks of 16: the counts 16, 17, 18, 32, 33, 48, 49
  and 64 are the edges and are folded in every seed);
* contributors absent in some rounds, some of them up to three versions behind, with
  unequal assignment counts;
* in some folds one contributor far larger than the rest (the norm clip scales it down);
* 19 folds per seed, through the scale updates at versions 8 and 16;
* the kit's own merge and the one-contributor-at-a-time merge of a slot worker;
* three matrix shapes (32 x 32 and 96 x 32, and 512 x 512 in the last test; element counts
  are multiples of 64, as at launch shape: for other sizes the tensor library adds the last
  columns in yet another order, which the check does not restate).

Two comparisons are made for every fold:

* the check itself (``check_owner_host_folds``) on the learners' signed rows against the
  parameters the kit holds after every version;
* the check's fold step against the kit's full precision masters and its two scales, bit
  for bit.  This is the stronger one: a difference of one rounding unit changes a
  PARAMETER only where a value lands exactly on a threshold of the coding (about once in
  ten million parameters per fold, so at 2,048 parameters almost never), but it changes
  the masters at once.

THE FOURTH DEFECT, found by the first version of this file (the failure is recorded in
an unpublished measurement):
the check did not make the kit's norm clip in the kit's arithmetic.  Whenever a
contributor was clipped (its matrix more than three times the median norm: what the clip
is for, and what a hostile or broken learner produces) the check's masters differed from
the kit's in most elements by a rounding unit, at every shape, and at 524,288 parameters
it called an honest owner wrong within 6 folds (4 parameters, one coding group).  No
launch-shape run had a clipped contributor, so none showed it.  The check now restates
the clip (``KitFoldSpec.clip_norm_lanes``); the order in which the tensor library adds a
row's squares is a property of its build, measured here by ``library_norm_lanes``.

THE FIFTH, found by the master and scale comparison once the fourth was fixed: the kit's
scale update takes the mean of |master| with one library call in single precision, the
check took NumPy's mean.  The two add in different orders; after 4 of the first 6 seeds'
scale updates the check carried a scale one rounding unit away from the kit's (no
parameter differed in these seeds; at launch shape one would within a few folds, as with
the scale's precision before).  The check now restates the library's order
(``KitFoldSpec.scale_mean_lanes``).  And a fact about the KIT that the restatement
exposed: for a matrix of 32,768 elements or more that library call sums one share per
thread, so the kit's scale depends on the number of threads the owner folds with
(``test_the_kit_scale_depends_on_the_fold_thread_count_and_the_check_follows_it``).  Two
owners that fold the same evidence with one and with two threads hold different state
checksums after the first scale update
(``test_two_owners_that_fold_with_different_thread_counts_disagree_after_a_scale_update``):
the thread count is part of the fold and has to be the same on every holder of a slot.
"""
from __future__ import annotations

import dataclasses
import hashlib
import random
import time

import numpy as np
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
from mesh.runtime import expert_owner_host_merge
from mesh.runtime.async_expert_state import ExpertStateKey
from mesh.runtime.expert_fold_oracle import (
    KitFoldSpec,
    _kit_mean_abs_f32,
    _kit_row_norm_f32,
    decode_evidence_frame_independent,
    independent_kit_fold_step,
    sign_evidence_submission,
)
from mesh.runtime.expert_owner_host import deterministic_genesis_codes
from mesh.runtime.expert_owner_host_check import check_owner_host_folds, evidence_id_of_manifest, genesis_state
from mesh.runtime.federated_relora_evidence import encode_federated_head_evidence
from mesh.runtime.legacy_expert_profile import extract_expert_lane_policy, scale_1k_expert_lane_config

RUN_ID = "run-owner-host-differential"
SLOTS, EXPERTS, RANK = 2, 4, 4
KEY = ExpertStateKey(0, 0)
POOL = 64                    # learners that exist; a fold takes 1 to 64 of them
FOLDS_PER_SEED = 19          # versions 1 to 19: scale updates at 8 and 16
EDGES = (16, 17, 18, 32, 33, 48, 49, 64)
SEEDS = list(range(6))
SHAPES = {0: (32, 32), 1: (96, 32)}     # seed parity -> (inter, d_in)


def library_norm_lanes() -> int:
    """How many running sums this machine's tensor library keeps when it takes a row's norm
    (the one thing about the kit's clip that the build decides).  Measured: the candidate
    that reproduces the library's norm on every one of 60 random rows.  The owner hosts'
    build must be measured the same way before the check is run against them."""
    torch.set_num_threads(1)
    rows = [torch.randn(size, generator=torch.Generator().manual_seed(size + t)) * 0.3
            for size in (1024, 4096, 16384) for t in range(20)]
    lib = [np.float32(r.reshape(1, -1).norm(dim=1)[0].item()) for r in rows]
    fits = [lanes for lanes in (1, 2, 4, 8, 16, 32, 64)
            if all(_kit_row_norm_f32(r.numpy(), lanes) == want for r, want in zip(rows, lib))]
    if len(fits) != 1:
        pytest.fail(f"the tensor library's norm on this machine follows {fits or 'none'} of the restated orders: "
                    "the check cannot follow a clipped contributor bit for bit here")
    return fits[0]


def library_mean_lanes() -> int:
    """The same for the mean of |master| of the kit's scale update (one thread)."""
    torch.set_num_threads(1)
    rows = [torch.randn(size, generator=torch.Generator().manual_seed(size * 10 + t)) * 0.3
            for size in list(range(1, 130)) + [1024, 4096, 16384] for t in range(2)]
    lib = [np.float32(r.abs().mean().item()) for r in rows]
    fits = [lanes for lanes in (1, 2, 4, 8, 16, 32, 64)
            if all(_kit_mean_abs_f32(r.numpy(), lanes, 1) == want for r, want in zip(rows, lib))]
    if len(fits) != 1:
        pytest.fail(f"the tensor library's mean on this machine follows {fits or 'none'} of the restated orders: "
                    "the check cannot follow a scale update bit for bit here")
    return fits[0]


def contributor_counts(seed: int) -> list[int]:
    """How many contributors each of the seed's folds has.  Over the six seeds: every count
    from 1 to 64 at least once, every edge count in every seed."""
    rnd = random.Random(1000 + seed)
    spread = list(range(1, POOL + 1))
    random.Random(77).shuffle(spread)
    per_seed = (len(spread) + len(SEEDS) - 1) // len(SEEDS)          # 11 of the 64 counts
    mine = spread[seed * per_seed:(seed + 1) * per_seed]
    counts = mine + list(EDGES)
    while len(counts) < FOLDS_PER_SEED:
        counts.append(rnd.randint(1, POOL))
    rnd.shuffle(counts)
    assert len(counts) == FOLDS_PER_SEED
    return counts


def test_the_schedule_covers_every_contributor_count_and_every_edge():
    every = [c for s in SEEDS for c in contributor_counts(s)]
    assert set(every) == set(range(1, POOL + 1))
    assert all(every.count(e) >= len(SEEDS) for e in EDGES), {e: every.count(e) for e in EDGES}


class _Owner:
    """The kit's owner for slot 0, built as the slot worker builds it; up to 64 contributors a fold."""

    def __init__(self, monkeypatch, *, inter: int, d_in: int, merge: str):
        elc = scale_1k_expert_lane_config(sample_k=0, owner_max_contributors=POOL, reanchor_lag=3, owner_host_slots=SLOTS)
        for k, v in elc["env"].items():
            if k.startswith(("MESH_TERNARY_", "MESH_FEDERATED_RELORA_ROBUST")):
                monkeypatch.setenv(k, v)
        monkeypatch.delenv("MESH_FEDERATED_RELORA_OWNER_MODULUS", raising=False)
        monkeypatch.delenv("MESH_FEDERATED_RELORA_OWNER_FOLD_CLIENT_CHUNK", raising=False)
        self.pol = extract_expert_lane_policy(elc)
        cfg = FederatedReLoRAConfig(
            rank=RANK, alpha=4.0, merge_rule="fleet_average", merge_weighting="sqrt_assignment",
            adapter_scaling="rslora", persistent_heads=True, factor_wire_format=self.pol.evidence_codec,
            factor_wire_semantics=self.pol.evidence_semantics, scale_policy="macro_ema",
            scale_update_every=8, scale_ema=0.9,
        )
        t_up = torch.zeros((EXPERTS, inter, d_in), dtype=torch.int8)
        t_dn = torch.zeros((EXPERTS, d_in, inter), dtype=torch.int8)
        owned = [e for e in range(EXPERTS) if e % SLOTS == 0]
        mu, md = {}, {}
        for e in owned:
            up, dn = deterministic_genesis_codes(0, e, inter, d_in)
            t_up[e], t_dn[e] = up, dn
            mu[e], md[e] = up.float() * 0.125, dn.float() * 0.125
        bank = OffloadedExpertState(
            layer_key="moe0", expert_ids=list(range(EXPERTS)), n_routed_experts=EXPERTS,
            t_up=t_up, t_dn=t_dn, a_up=torch.full((EXPERTS,), 0.125), a_dn=torch.full((EXPERTS,), 0.125),
            masters_up=mu, masters_dn=md, train_wgrads=False, owned_lids=set(owned), need_step_buffers=False,
        )
        self.runtime = FederatedReLoRALayerRuntime(state=bank, layer_ordinal=0, composer_id=0, world_size=SLOTS, config=cfg)
        coord = FederatedReLoRACoordinator([self.runtime], FederatedReLoRAAdamW([self.runtime], cfg), composer_id=0, world_size=SLOTS)
        self.coordinator = coord
        if merge == "stream":
            expert_owner_host_merge.install(coord)
        else:
            assert merge == "kit"
        self.bridge = FederatedReLoRAAsyncBridge(coord, run_id=RUN_ID, membership_epoch=0, expert_lane_policy=self.pol)
        self.controller = FederatedReLoRAAsyncController(
            self.bridge,
            config=FederatedReLoRAControllerConfig(
                evidence_bytes_per_step=64 << 20, state_bytes_per_step=64 << 20, activation_delay_steps=1, evidence_quorum=1,
            ),
            send_evidence=lambda _e: None, send_state=lambda art, **_k: None,
            expert_lane_policy=self.pol,
        )
        self.controller._capture_due = lambda *a, **k: None
        self.controller._capture_due_batched = lambda *a, **k: None
        self.folds: list[dict] = []
        honest = self.bridge.commit_evidence_cohort

        def commit(*a, **k):
            journalled = [str(x.manifest.idempotency_key) for x in k["evidence"] if x is not None]
            res = honest(*a, **k)
            if res is not None:
                self.folds.append({"new_version": int(res.artifact.manifest.new_version), "evidence_ids": journalled})
            return res

        self.bridge.commit_evidence_cohort = commit
        self.step = 1

    def state(self):
        return self.bridge.read_authoritative_state(runtime_index=0, expert_id=0, force_checksum=True)

    def masters(self) -> list[np.ndarray]:
        """The kit's full precision masters of expert 0, as the check orders them (up, down)."""
        st = self.runtime.state
        return [st.masters_up[0].detach().clone().numpy(), st.masters_dn[0].detach().clone().numpy()]

    def fold_to(self, version: int):
        self.step += 1
        bumped = time.monotonic()
        dl = time.monotonic() + 30.0
        while time.monotonic() < dl and int(self.state().base_version) < version:
            if time.monotonic() - bumped >= 0.3:
                self.step += 1
                bumped = time.monotonic()
            self.controller._fold_ready_owner_evidence(completed_step=self.step)
            self.controller._flush_state_batches(completed_step=self.step)
            self.controller.poll(completed_step=self.step, mutate=True)
            time.sleep(0.01)
        assert int(self.state().base_version) == version


def run_case(monkeypatch, seed: int, merge: str, shape: tuple[int, int] | None = None, big_factor: float = 6.0,
             threads: int = 1) -> dict:
    """One seed: 19 folds by the kit (folding with ``threads`` threads), then the check.
    Returns what was covered and the report."""
    lanes, mean_lanes = library_norm_lanes(), library_mean_lanes()
    torch.set_num_threads(threads)
    assert torch.get_num_threads() == threads
    inter, d_in = shape or SHAPES[seed % 2]
    rnd = random.Random(seed)
    owner = _Owner(monkeypatch, inter=inter, d_in=d_in, merge=merge)
    try:
        keys = {20_000 + i: SigningKey(hashlib.sha256(f"differential-learner-{i}".encode()).digest()) for i in range(POOL)}
        pubkeys = {cid: bytes(sk.verify_key).hex() for cid, sk in keys.items()}
        width = int(owner.runtime.packed_factor_width())
        st0 = owner.state()
        checksums = {0: st0.checksum}
        hashes = {20_000: {KEY.wire_key: {"0": hashlib.sha256(st0.codes.numpy().astype("int8").tobytes()).hexdigest()}}}
        signed: list[dict] = []
        rows_by_id: dict[str, tuple] = {}
        kit_after: list[tuple] = []
        seqs: dict[int, int] = {}
        folded_counts, lagging_rows, clipped_folds = [], 0, 0
        for version, want in enumerate(contributor_counts(seed)):
            cids = sorted(rnd.sample(sorted(keys), want))
            big = rnd.choice(cids) if want >= 4 and rnd.random() < 0.35 else None
            common = torch.randn(width, generator=torch.Generator().manual_seed(seed * 7919 + version)) * 0.5
            for cid in cids:
                base = max(0, version - rnd.choice([0, 0, 0, 1, 2, 3]))
                count = rnd.randint(1, 400)
                seqs[cid] = seqs.get(cid, 0) + 1
                own = torch.randn(width, generator=torch.Generator().manual_seed((seed * 100_003 + version) * 131 + cid)) * 0.3
                vec = common + own
                if cid == big:
                    vec = vec * big_factor
                art = encode_federated_head_evidence(
                    vec.to(torch.bfloat16), run_id=RUN_ID, membership_epoch=0, key=KEY, composer_id=cid,
                    base_version=base, base_checksum=checksums[base], snapshot_sequence=seqs[cid], source_step=seqs[cid],
                    assignment_count=count, total_assignment_count=count, codec=owner.pol.evidence_codec,
                    semantics=owner.pol.evidence_semantics, adapter_scaling="rslora",
                ).artifact
                signed.append(sign_evidence_submission(
                    signing_key=keys[cid], run_id=RUN_ID, round_idx=0, layer=0, expert=0, composer_id=cid,
                    base_version=base, assignment_count=count, codec=owner.pol.evidence_codec, raw_wire_bytes=art.to_bytes(),
                ))
                man, decoded = decode_evidence_frame_independent(art.to_bytes(), prefix_elements=0)
                rows_by_id[evidence_id_of_manifest(man, KEY.wire_key)] = (cid, base, count, decoded)
                owner.controller.receive_evidence(cid, art)
                lagging_rows += int(base < version)
            n_folds = len(owner.folds)
            owner.fold_to(version + 1)
            assert len(owner.folds) == n_folds + 1, "the kit made more than one fold of one round"
            # The kit folded every contributor of the round in ONE fold: the count is what the schedule says.
            assert len(owner.folds[-1]["evidence_ids"]) == want, (len(owner.folds[-1]["evidence_ids"]), want)
            folded_counts.append(want)
            clipped_folds += int(big is not None)
            now = owner.state()
            checksums[version + 1] = now.checksum
            kit_after.append((owner.masters(), now.codes.numpy().astype("int8").reshape(-1).copy(),
                              [np.float32(a) for a in now.alphas.reshape(-1).tolist()]))
            hashes[20_000][KEY.wire_key][str(version + 1)] = hashlib.sha256(now.codes.numpy().astype("int8").tobytes()).hexdigest()
        scales = [float(a) for a in owner.state().alphas.reshape(-1)]
        assert scales != [0.125, 0.125], "the scale never moved"
        spec = KitFoldSpec(
            d_in=d_in, inter=inter, rank=RANK, has_gate=False, adapter_alpha=4.0, adapter_scaling="rslora",
            merge_weighting="sqrt_assignment", stale_lag_alpha=float(owner.pol.stale_lag_alpha),
            robust_merge_mode="norm_clip", robust_merge_multiplier=3.0, robust_merge_min_clients=4,
            outer_learning_rate=1.0, scale_policy="macro_ema", scale_update_every=8, scale_ema=0.9,
            ternary_24=True, hysteresis=0.0625, persistent_heads=True, clip_norm_lanes=lanes,
            scale_mean_lanes=mean_lanes, scale_mean_threads=threads,
        )
        rep = check_owner_host_folds(
            spec=spec, slots=SLOTS, keys=[(0, 0)], folds_by_key={KEY.wire_key: list(owner.folds)}, signed_records=signed,
            learner_pubkeys=pubkeys, learner_code_hashes=hashes, sample_k=0, fleet_size=POOL, reanchor_lag=3,
        )

        def fold_by_fold(with_spec) -> dict:
            """The check's fold step against the kit's masters, parameters and scales after every fold."""
            masters, codes, scales = genesis_state(0, 0, inter, d_in)
            anchors: dict = {}
            res = {"folds_with_other_masters": [], "folds_with_other_parameters": [], "folds_with_other_scales": [],
                   "master_elements_differing": 0}
            for n, fold in enumerate(owner.folds):
                masters, codes, scales, _changed = independent_kit_fold_step(
                    masters=masters, prev_codes=codes, prev_alphas=scales, anchors=anchors,
                    accepted_rows=[rows_by_id[e] for e in fold["evidence_ids"]], current_version=n, spec=with_spec,
                )
                kit_masters, kit_codes, kit_scales = kit_after[n]
                other = sum(int(np.count_nonzero(m != k)) for m, k in zip(masters, kit_masters))
                res["master_elements_differing"] += other
                if other:
                    res["folds_with_other_masters"].append(n + 1)
                if not np.array_equal(np.concatenate([c.reshape(-1) for c in codes]), kit_codes):
                    res["folds_with_other_parameters"].append(n + 1)
                if [np.float32(a) for a in scales] != kit_scales:
                    res["folds_with_other_scales"].append(n + 1)
            return res

        return {"seed": seed, "merge": merge, "shape": [inter, d_in], "contributors_per_fold": folded_counts,
                "lagging_rows": lagging_rows, "folds_with_a_clipped_contributor": clipped_folds,
                "rows": len(signed), "report": rep, "fold_by_fold": fold_by_fold, "norm_lanes": lanes, "mean_lanes": mean_lanes,
                "clipped_by_the_kit": int(owner.coordinator.robust_merge_clipped),
                "kit_scales": [[float(a) for a in after[2]] for after in kit_after],
                "kit_checksums": [checksums[v] for v in range(1, len(kit_after) + 1)],
                "check_again": lambda other_spec: check_owner_host_folds(
                    spec=other_spec, slots=SLOTS, keys=[(0, 0)], folds_by_key={KEY.wire_key: list(owner.folds)},
                    signed_records=signed, learner_pubkeys=pubkeys, learner_code_hashes=hashes, sample_k=0,
                    fleet_size=POOL, reanchor_lag=3),
                "spec": spec}
    finally:
        owner.controller.close()
        torch.set_num_threads(1)


@pytest.mark.parametrize("merge", ["kit", "stream"])
@pytest.mark.parametrize("seed", SEEDS)
def test_the_check_agrees_with_the_kit_fold_for_one_to_sixty_four_contributors(monkeypatch, seed, merge):
    out = run_case(monkeypatch, seed, merge)
    rep = out["report"]
    print(f"DIFFERENTIAL seed={seed} merge={merge} shape={out['shape']} contributors={out['contributors_per_fold']} "
          f"rows={out['rows']} lagging_rows={out['lagging_rows']} reanchored_in_folds={rep.rows_reanchored} "
          f"clipped_folds={out['folds_with_a_clipped_contributor']} folds_recomputed={rep.folds_recomputed} "
          f"parameters_changed={rep.parameters_changed} versions_compared={rep.versions_compared_with_learners} "
          f"divergences={len(rep.divergences)}")
    assert rep.folds_recomputed == FOLDS_PER_SEED and rep.rows_folded == out["rows"]
    assert rep.versions_compared_with_learners == FOLDS_PER_SEED + 1
    assert out["lagging_rows"] > 0 and rep.rows_reanchored > 0
    assert out["clipped_by_the_kit"] > 0, "the kit clipped nobody: the clip was not exercised"
    assert rep.exact, rep.divergences[:6]
    step = out["fold_by_fold"](out["spec"])
    print(f"DIFFERENTIAL-MASTERS seed={seed} merge={merge} norm_lanes={out['norm_lanes']} mean_lanes={out['mean_lanes']} clipped_by_the_kit={out['clipped_by_the_kit']} {step}")
    assert step == {"folds_with_other_masters": [], "folds_with_other_parameters": [], "folds_with_other_scales": [],
                    "master_elements_differing": 0}, step


def test_without_the_kit_clip_arithmetic_the_masters_differ_from_the_first_clipped_fold_on(monkeypatch):
    """What the check did before (``clip_norm_lanes=0``: NumPy's norm, the clip factor from a
    double precision division).  Small shape, seed 0: the first fold has no clipped
    contributor and is exact; from the second fold on, the first with a clipped contributor,
    its masters are not the kit's."""
    out = run_case(monkeypatch, 0, "kit")
    assert out["report"].exact
    before = out["fold_by_fold"](dataclasses.replace(out["spec"], clip_norm_lanes=0))
    print(f"DIFFERENTIAL-OLD-CLIP {before}")
    assert before["folds_with_other_masters"] == list(range(2, FOLDS_PER_SEED + 1)), before
    assert before["master_elements_differing"] > 0


def test_with_another_mean_than_the_library_s_the_scale_is_off_by_a_rounding_unit_after_a_scale_update(monkeypatch):
    """What the check did before (``scale_mean_lanes=0``: NumPy's mean of |master|).  Seed 1:
    the masters are the kit's in every fold, the scale carried from the update at version 8
    to the one at version 16 is not."""
    out = run_case(monkeypatch, 1, "kit")
    assert out["report"].exact
    before = out["fold_by_fold"](dataclasses.replace(out["spec"], scale_mean_lanes=0))
    print(f"DIFFERENTIAL-OLD-MEAN {before}")
    assert before["folds_with_other_masters"] == [] and before["folds_with_other_scales"] == list(range(8, 16)), before


def test_the_kit_scale_depends_on_the_fold_thread_count_and_the_check_follows_it():
    """The library call of the kit's scale update, on matrices of launch size divided by 56
    (262,144 elements) and of 65,536: with 2, 3, 4 and 8 threads the restated order equals the
    library's mean in every case, and the library's mean with several threads is not always
    its own mean with one.  (At launch size, 14,680,064 elements: the same, see
    an unpublished measurement; not repeated here for time.)"""
    lanes = library_mean_lanes()
    before = torch.get_num_threads()
    differs = 0
    try:
        for size in (65536, 262144):
            for t in range(6):
                m = torch.randn(size, generator=torch.Generator().manual_seed(size + 31 * t)).reshape(-1, 64) * 0.3
                torch.set_num_threads(1)
                one = np.float32(m.abs().mean().item())
                assert _kit_mean_abs_f32(m.numpy(), lanes, 1) == one
                for threads in (2, 3, 4, 8):
                    torch.set_num_threads(threads)
                    if torch.get_num_threads() != threads:
                        continue
                    lib = np.float32(m.abs().mean().item())
                    assert _kit_mean_abs_f32(m.numpy(), lanes, threads) == lib, (size, t, threads)
                    differs += int(lib != one)
    finally:
        torch.set_num_threads(before)
    print(f"DIFFERENTIAL-THREADS library means with several threads that differ from the one-thread mean: {differs} of 48")
    assert differs > 0


LARGE = (512, 512)           # 262,144 parameters per matrix, 128 times the small shape
LARGE_SEEDS = (100, 101)


def test_at_a_larger_shape_the_check_agrees_and_a_one_bit_error_in_it_would_be_seen(monkeypatch):
    """The defects found at launch shape were of one rounding unit: they change a parameter
    only where a value lands exactly on a threshold, about once in ten million parameters per
    fold.  At 2,048 parameters a random input almost never shows them; this case folds
    524,288 parameters per version.  Its power is shown, not assumed: the same folds
    recomputed with the contributors added strictly left to right (the check's first defect)
    must NOT agree with the kit, and neither must the clip as the check made it before
    (the fourth defect, which this case found: seed 101, versions 6 and 12)."""
    seen, seen_old_clip = 0, 0
    for seed in LARGE_SEEDS:
        out = run_case(monkeypatch, seed, "kit", shape=LARGE)
        rep = out["report"]
        wrong = out["check_again"](dataclasses.replace(out["spec"], merge_sum_block=0))
        old_clip = out["check_again"](dataclasses.replace(out["spec"], clip_norm_lanes=0))
        step = out["fold_by_fold"](out["spec"])
        print(f"DIFFERENTIAL-LARGE seed={seed} shape={out['shape']} contributors={out['contributors_per_fold']} "
              f"rows={out['rows']} folds_recomputed={rep.folds_recomputed} parameters_changed={rep.parameters_changed} "
              f"divergences={len(rep.divergences)} divergences_with_a_left_to_right_sum={len(wrong.divergences)} "
              f"divergences_with_the_clip_as_before={len(old_clip.divergences)} "
              f"versions_differing_with_the_clip_as_before={sorted(set(d.get('version') for d in old_clip.divergences))} "
              f"clipped_by_the_kit={out['clipped_by_the_kit']} fold_by_fold={step}")
        assert rep.folds_recomputed == FOLDS_PER_SEED and rep.exact, rep.divergences[:6]
        assert step == {"folds_with_other_masters": [], "folds_with_other_parameters": [], "folds_with_other_scales": [],
                        "master_elements_differing": 0}, step
        seen += int(not wrong.exact)
        seen_old_clip += int(not old_clip.exact)
    assert seen > 0, "a left-to-right sum agreed with the kit on every seed: this case would not see a one-bit error"
    assert seen_old_clip > 0, "the clip as the check made it before agreed with the kit on every seed"


def test_two_owners_that_fold_with_different_thread_counts_disagree_after_a_scale_update(monkeypatch):
    """The same evidence folded by the kit with one thread and with two (512 x 512, seed 101):
    the two owners hold the same state up to version 7 and different state checksums in
    versions 8 to 15, after the first scale update (one scale differs in its last bit; in this
    seed the update at version 16 rounds both to one scale again).  Each is exactly what the check recomputes when it is told
    that owner's thread count, and not what it recomputes with the other's.  So the fold thread
    count is part of the fold: every holder of a slot, and the check, must use the same one."""
    one = run_case(monkeypatch, 101, "kit", shape=LARGE, threads=1)
    two = run_case(monkeypatch, 101, "kit", shape=LARGE, threads=2)
    same = [a == b for a, b in zip(one["kit_checksums"], two["kit_checksums"])]
    print(f"DIFFERENTIAL-TWO-OWNERS versions with the same state checksum: {[v + 1 for v, s in enumerate(same) if s]} "
          f"scales at version 8: one thread {one['kit_scales'][7]}, two threads {two['kit_scales'][7]}")
    assert same[:7] == [True] * 7 and same[7:15] == [False] * 8, same
    assert one["kit_scales"][7] != two["kit_scales"][7]
    for out in (one, two):
        assert out["report"].exact, out["report"].divergences[:4]
        step = out["fold_by_fold"](out["spec"])
        assert step["master_elements_differing"] == 0 and not step["folds_with_other_scales"], step
    crossed = two["fold_by_fold"](dataclasses.replace(two["spec"], scale_mean_threads=1))
    assert crossed["folds_with_other_scales"][:1] == [8], crossed
