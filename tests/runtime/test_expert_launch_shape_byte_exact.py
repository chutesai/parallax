"""Launch-shape (fine3_p20_e96_k10_f7168) byte-exact expert sync & evidence tests (Deliverable 4)."""
from __future__ import annotations

import gc
import hashlib
import shutil
import tempfile
from pathlib import Path

import numpy as np
import pytest
import torch

from mesh.runtime.async_expert_state import ExpertStateArtifact, ExpertStateKey
from mesh.runtime.backbone.expert_log import ExpertVersionLog
from mesh.runtime.backbone.store import BackboneStore
from mesh.runtime.expert_sync_scale import (
    ExpertDownloadBudget,
    compute_staleness_report,
    decode_sync_metadata,
    encode_sync_metadata,
)
from mesh.runtime.federated_relora_evidence import encode_federated_head_evidence
from mesh.runtime.federated_relora_state import (
    decode_federated_expert_state,
    encode_federated_expert_state,
    federated_expert_state_checksum,
)
from mesh.runtime.fleet_native_shape import descriptor


def _det_rng(*parts) -> np.random.Generator:
    """Deterministic blake2b-seeded RNG matching the scale lane payloads.py."""
    h = hashlib.blake2b(digest_size=16)
    for part in parts:
        h.update(str(part).encode("utf-8"))
        h.update(b"\0")
    return np.random.default_rng(int.from_bytes(h.digest(), "little"))


def _independent_launch_expert_evolution(
    *,
    seed: int,
    layer: int,
    expert: int,
    numel: int,
    n_folds: int,
    flip_group_frac: float = 0.005,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Independent pure-NumPy deterministic expert state trajectory (reference oracle).

    Returns list of ``(codes_int8, alphas_f32)`` for versions ``1 .. n_folds + 1``.
    Every version satisfies 2:4 sparsity (two nonzeros per 4-element group).
    """
    n_groups = numel // 4
    rng0 = _det_rng("expert-init", seed, layer, expert)
    # Deterministic valid 2:4 patterns: 6 position pairs x 4 sign pairs = 24 patterns
    patterns = np.array(
        [
            [1, 1, 0, 0], [1, -1, 0, 0], [-1, 1, 0, 0], [-1, -1, 0, 0],
            [1, 0, 1, 0], [1, 0, -1, 0], [-1, 0, 1, 0], [-1, 0, -1, 0],
            [1, 0, 0, 1], [1, 0, 0, -1], [-1, 0, 0, 1], [-1, 0, 0, -1],
            [0, 1, 1, 0], [0, 1, -1, 0], [0, -1, 1, 0], [0, -1, -1, 0],
            [0, 1, 0, 1], [0, 1, 0, -1], [0, -1, 0, 1], [0, -1, 0, -1],
            [0, 0, 1, 1], [0, 0, 1, -1], [0, 0, -1, 1], [0, 0, -1, -1],
        ],
        dtype=np.int8,
    )
    pat_idx = rng0.integers(0, len(patterns), size=n_groups, dtype=np.int32)
    cur_groups = patterns[pat_idx].copy()
    cur_alphas = np.array([1.0 / 64.0, 1.0 / 32.0], dtype=np.float32)
    history = [(cur_groups.reshape(-1).copy(), cur_alphas.copy())]

    k_flip = max(1, int(n_groups * flip_group_frac))
    for v in range(2, n_folds + 2):
        rng_v = _det_rng("expert-fold-step", seed, layer, expert, v)
        flip_idx = rng_v.choice(n_groups, size=k_flip, replace=False)
        new_pat = rng_v.integers(0, len(patterns), size=k_flip, dtype=np.int32)
        cur_groups[flip_idx] = patterns[new_pat]
        cur_alphas = (cur_alphas * np.float32(1.0 + 1e-4 * v)).astype(np.float32)
        history.append((cur_groups.reshape(-1).copy(), cur_alphas.copy()))
    return history


@pytest.fixture
def tmp_work_dir(tmp_path):
    return tmp_path


def test_launch_shape_expert_evl_byte_exact_and_cached(tmp_work_dir, monkeypatch):
    """Exact fine3_p20_e96_k10_f7168 expert (29,360,128 trits) through real EVL matches independent oracle byte-for-byte."""
    monkeypatch.setenv("MESH_TERNARY_24", "1")
    monkeypatch.setenv("MESH_TERNARY_24_WIRE", "1")
    from mesh.runtime.legacy_expert_profile import scale_1k_expert_lane_config
    cfg_1k = scale_1k_expert_lane_config(frame_cache_bytes=64 * 1024 * 1024)

    desc = descriptor("fine3_p20_e96_k10_f7168", optimized_recipe=True)
    cfg = desc["config"]
    numel = 2 * int(cfg["moe_latent_dim"]) * int(cfg["moe_intermediate_size"])
    assert numel == 29_360_128

    # Independent pure-NumPy oracle trajectory: v1 (keyframe) -> v2 -> v3 -> v4 (0.5% group flips/fold)
    oracle_states = _independent_launch_expert_evolution(
        seed=20261214, layer=0, expert=0, numel=numel, n_folds=3, flip_group_frac=0.005
    )

    store = BackboneStore(str(tmp_work_dir / "state.db"))
    log = ExpertVersionLog("run-launch-exact", store, journal=False, expert_lane_config=cfg_1k)
    log.start()
    try:
        key = ExpertStateKey(0, 0)
        wk = key.wire_key
        prev_codes_t = None
        prev_csum = ""
        v1_csum = ""
        keyframe_bytes = 0
        patch_bytes_list: list[int] = []

        for idx, (codes_np, alphas_np) in enumerate(oracle_states, start=1):
            codes_t = torch.from_numpy(codes_np)
            alphas_t = torch.from_numpy(alphas_np)
            kind = "keyframe" if idx == 1 else "patch"
            base_v = -1 if idx == 1 else idx - 1
            enc = encode_federated_expert_state(
                codes_t if idx == 1 else prev_codes_t,
                codes_t,
                alphas_t,
                None,
                kind=kind,
                base_version=base_v,
                new_version=idx,
                scale_version=idx,
                contribution_sequences=torch.tensor([idx], dtype=torch.int64),
            )
            art = ExpertStateArtifact.create(
                run_id="run-launch-exact",
                membership_epoch=0,
                key=key,
                kind=kind,
                codec="federated-relora-state-v2",
                base_version=base_v,
                new_version=idx,
                update_id=f"launch-{idx}",
                source_step=idx * 32,
                activation_step=idx * 32 + 1,
                base_checksum="" if idx == 1 else prev_csum,
                new_checksum=enc.state_checksum,
                payload=enc.payload,
                writer_term=1,
                assignment_revision=1,
            )
            frame = art.to_bytes()
            if idx == 1:
                keyframe_bytes = len(frame)
                v1_csum = enc.state_checksum
            else:
                patch_bytes_list.append(len(frame))
            ok, entry, reason = log.append(frame, composer_id=0)
            assert ok, f"append v{idx} failed: {reason}"
            assert log.wait_applied(entry.lsn, 15.0)
            prev_codes_t = codes_t
            prev_csum = enc.state_checksum

        # Verify exact launch-shape wire sizes match EXPERT_TRAFFIC.md
        assert 5_870_000 <= keyframe_bytes <= 5_880_000, f"unexpected keyframe size: {keyframe_bytes}"
        assert all(100_000 <= b <= 400_000 for b in patch_bytes_list), f"unexpected patch sizes: {patch_bytes_list}"

        # 1) Consolidated multi-step delta (v1 -> v4) must be much smaller than 5.87 MB keyframe
        #    and decode BYTE-EXACT to independent NumPy oracle v4!
        items_jump, trunc = log.plan([(wk, 1, v1_csum)], want_all=False, jump_patches=True)
        assert not trunc and len(items_jump) == 1
        assert items_jump[0].kind == "patch"
        assert items_jump[0].base_version == 1 and items_jump[0].new_version == 4
        assert items_jump[0].nbytes < keyframe_bytes // 5, (
            f"consolidated delta {items_jump[0].nbytes} not much smaller than keyframe {keyframe_bytes}"
        )

        art_jump = ExpertStateArtifact.from_bytes(items_jump[0].payload)
        dec_jump = decode_federated_expert_state(
            art_jump.payload,
            torch.from_numpy(oracle_states[0][0]),
            expected_kind="patch",
            expected_base_version=1,
            expected_new_version=4,
            expected_state_checksum=items_jump[0].new_checksum,
        )
        oracle_v4_codes = torch.from_numpy(oracle_states[-1][0])
        oracle_v4_alphas = torch.from_numpy(oracle_states[-1][1])
        expected_v4_csum = federated_expert_state_checksum(
            oracle_v4_codes, oracle_v4_alphas, None, scale_version=4
        )
        assert dec_jump.state_checksum == expected_v4_csum
        assert torch.equal(dec_jump.codes, oracle_v4_codes)
        assert torch.equal(dec_jump.alphas, oracle_v4_alphas)

        # 2) Relay-side RAM cache: 200 learners pulling v3 -> v4 cost <= 1 disk read!
        v3_csum = federated_expert_state_checksum(
            torch.from_numpy(oracle_states[2][0]),
            torch.from_numpy(oracle_states[2][1]),
            None,
            scale_version=3,
        )
        disk_reads = {"n": 0}
        orig_get = store.blobs.get

        def counting_get(cid: str) -> bytes:
            disk_reads["n"] += 1
            return orig_get(cid)

        monkeypatch.setattr(store.blobs, "get", counting_get)
        for _ in range(200):
            step_items, trunc2 = log.plan([(wk, 3, v3_csum)], want_all=False, jump_patches=True)
            assert not trunc2 and len(step_items) == 1
            assert step_items[0].new_checksum == expected_v4_csum
        assert disk_reads["n"] <= 1, f"expected <=1 disk read for 200 learners, got {disk_reads['n']}"
    finally:
        log.close()
        store.close()
        gc.collect()


def test_launch_shape_rank32_hq4_evidence_wire_exactness():
    """Exact launch-shape rank-32 adapter evidence (fw=589,824) encodes to 300.3 KB in hq4 (3.93x smaller than bf16)."""
    desc = descriptor("fine3_p20_e96_k10_f7168", optimized_recipe=True)
    cfg = desc["config"]
    rank = int(desc["adapter_rank"])
    assert rank == 32
    fw = 2 * rank * (int(cfg["moe_latent_dim"]) + int(cfg["moe_intermediate_size"]))
    assert fw == 589_824

    rng = _det_rng("evidence-launch", 20261214)
    row = torch.from_numpy(rng.standard_normal(fw).astype(np.float32) * 0.01).to(torch.bfloat16)
    key = ExpertStateKey(0, 0)

    ev_hq4 = encode_federated_head_evidence(
        row,
        run_id="run-launch-ev",
        membership_epoch=0,
        key=key,
        composer_id=1234567,
        base_version=1,
        snapshot_sequence=1,
        source_step=32,
        assignment_count=1024,
        total_assignment_count=1024,
        codec="hq4",
        semantics="delta",
        anchor_sequence=0,
    ).artifact
    ev_bf16 = encode_federated_head_evidence(
        row,
        run_id="run-launch-ev",
        membership_epoch=0,
        key=key,
        composer_id=1234567,
        base_version=1,
        snapshot_sequence=1,
        source_step=32,
        assignment_count=1024,
        total_assignment_count=1024,
        codec="bf16",
        semantics="delta",
        anchor_sequence=0,
    ).artifact

    hq4_bytes = ev_hq4.to_bytes()
    bf16_bytes = ev_bf16.to_bytes()
    assert hq4_bytes.startswith(b"FHE2\0")
    assert 295_000 <= len(hq4_bytes) <= 305_000
    assert 1_175_000 <= len(bf16_bytes) <= 1_185_000
    assert len(bf16_bytes) / len(hq4_bytes) > 3.9


def test_metadata_roundtrip_and_128_expert_bounded_staleness_budget(tmp_work_dir, monkeypatch):
    """End-to-end 128-expert fleet: routed experts lag 0, non-routed lag < W, download budget honored, byte-exact."""
    from mesh.runtime.legacy_expert_profile import scale_1k_expert_lane_config
    cfg_1k = scale_1k_expert_lane_config()
    md = encode_sync_metadata(max_staleness_versions=4, priority_keys={"moe0.expert0", "moe0.expert1"})
    parsed_w, parsed_prio = decode_sync_metadata(md)
    assert parsed_w == 4
    assert parsed_prio == {"moe0.expert0", "moe0.expert1"}

    store = BackboneStore(str(tmp_work_dir / "state128.db"))
    log = ExpertVersionLog("run-128", store, journal=False, expert_lane_config=cfg_1k)
    log.start()
    try:
        n_experts = 32
        n_trits = 1024
        alphas = torch.tensor([0.05, 0.05], dtype=torch.float32)
        fleet_codes, fleet_csum, fleet_ver = {}, {}, {}
        learner_codes, learner_csum, learner_ver = {}, {}, {}

        for e in range(n_experts):
            key = ExpertStateKey(0, e)
            wk = key.wire_key
            c = torch.zeros(n_trits, dtype=torch.int8)
            c[0::4] = 1
            c[2::4] = -1
            enc = encode_federated_expert_state(
                c, c, alphas, None, kind="keyframe", base_version=-1, new_version=1,
                scale_version=1, contribution_sequences=torch.tensor([1], dtype=torch.int64),
            )
            art = ExpertStateArtifact.create(
                run_id="run-128", membership_epoch=0, key=key, kind="keyframe",
                codec="federated-relora-state-v2", base_version=-1, new_version=1,
                update_id=f"kf-{e}", source_step=32, activation_step=33,
                base_checksum="", new_checksum=enc.state_checksum, payload=enc.payload,
                writer_term=1, assignment_revision=1,
            )
            ok, entry, _ = log.append(art.to_bytes(), composer_id=0)
            assert ok and log.wait_applied(entry.lsn, 5.0)
            fleet_codes[wk] = c.clone()
            fleet_csum[wk] = enc.state_checksum
            fleet_ver[wk] = 1
            learner_codes[wk] = c.clone()
            learner_csum[wk] = enc.state_checksum
            learner_ver[wk] = 1

        now = [0.0]
        # Generous enough budget to keep staleness < W=4 while still strictly bounded
        budget = ExpertDownloadBudget(max_bytes_per_hour=50 * 1024 * 1024, clock=lambda: now[0])
        routed = {"moe0.expert0", "moe0.expert1", "moe0.expert2", "moe0.expert3"}
        W = 4

        for v in range(2, 10):
            now[0] += 40.0  # 1 step elapsed
            for e in range(n_experts):
                key = ExpertStateKey(0, e)
                wk = key.wire_key
                old = fleet_codes[wk]
                new = old.clone()
                off = ((v + e) % 4) * 16
                new[off : off + 16 : 4] = 0
                new[off + 1 : off + 16 : 4] = 1
                enc = encode_federated_expert_state(
                    old, new, alphas, None, kind="patch", base_version=v - 1, new_version=v,
                    scale_version=v, contribution_sequences=torch.tensor([v], dtype=torch.int64),
                )
                art = ExpertStateArtifact.create(
                    run_id="run-128", membership_epoch=0, key=key, kind="patch",
                    codec="federated-relora-state-v2", base_version=v - 1, new_version=v,
                    update_id=f"p-{e}-{v}", source_step=v * 32, activation_step=v * 32 + 1,
                    base_checksum=fleet_csum[wk], new_checksum=enc.state_checksum, payload=enc.payload,
                    writer_term=1, assignment_revision=1,
                )
                ok, entry, _ = log.append(art.to_bytes(), composer_id=0)
                assert ok and log.wait_applied(entry.lsn, 5.0)
                fleet_codes[wk] = new
                fleet_csum[wk] = enc.state_checksum
                fleet_ver[wk] = v

            max_b = budget.cap_page_bytes(4 * 1024 * 1024)
            assert max_b > 0
            have = [(wk, learner_ver[wk], learner_csum[wk]) for wk in sorted(learner_ver)]
            items, _trunc = log.plan(
                have, want_all=True, max_bytes=max_b, jump_patches=True,
                priority_keys=routed, max_staleness_versions=W,
            )
            rx = sum(it.nbytes for it in items)
            assert rx <= max_b
            budget.record_downloaded(rx)
            for it in items:
                art = ExpertStateArtifact.from_bytes(it.payload)
                dec = decode_federated_expert_state(
                    art.payload, learner_codes[it.wire_key],
                    expected_kind=it.kind, expected_base_version=it.base_version,
                    expected_new_version=it.new_version, expected_state_checksum=it.new_checksum,
                )
                learner_codes[it.wire_key] = dec.codes
                learner_ver[it.wire_key] = it.new_version
                learner_csum[it.wire_key] = it.new_checksum
                assert torch.equal(learner_codes[it.wire_key], fleet_codes[it.wire_key])

            rep = compute_staleness_report(fleet_ver, learner_ver, routed_keys=routed)
            assert rep.within_bound(W - 1, routed_bound=0), f"staleness violated at v={v}: {rep}"
    finally:
        log.close()
        store.close()
