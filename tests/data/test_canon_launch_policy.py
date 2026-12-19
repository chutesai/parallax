"""Tests for single authenticated data_source policy, production template enforcement,
S1/stackv3_hyg corpus facts, and signed per-member mix weights.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import struct

import numpy as np
import pytest

from mesh.control import schema as S
from mesh.data.canon_authority_state import CanonManifestStore
from mesh.data.canon_schedule import (
    PLANNED_LATE_MEMBERS,
    S1_ADMITTED_STAGE_TOKENS,
    SEALED_CORPUS_FACTS,
    WEIGHT_SCALE,
    build_stage_manifest,
)
from mesh.data.canon_trust import (
    PRODUCTION_EOS,
    TOKENIZER_SHA256,
    build_run_canon_policy,
    sign_canon_manifest,
    sign_mix_weights,
    verify_mix_weights,
)
from mesh.wire import cbor, envelope, ids
from mesh.wire.status import DynError, DynStatus as D
from ops.launch.fine3 import launch_common
from tests.data.test_canon_dataserve import _make_val_artifact, _write_synthetic_member


def test_data_source_signed_field_and_mutual_exclusivity():
    """RunObject.data_source enforces exactly one data path and rejects contradictions."""
    fake_cid = ids.CID_PREFIX + b"\x11" * 32
    fake_canon = {
        "v": 1,
        "manifest_cid": fake_cid,
        "manifest_digest": b"\x22" * 32,
        "manifest_merkle_root": b"\x33" * 32,
        "tokenizer_sha256": TOKENIZER_SHA256,
        "stage": "S1",
        "stage_tokens": S1_ADMITTED_STAGE_TOKENS,
        "val_digests": [
            {
                "name": "val_mix_s1",
                "sha256": b"\x44" * 32,
                "sidecar_sha256": b"\x55" * 32,
                "bytes": 4 * (4096 + 1) * 4,
                "seq_len": 4096,
                "n_windows": 4,
            }
        ],
    }

    assert S.data_source_of({"data_source": "canon_server", "canon_corpus": fake_canon}) == S.DATA_SOURCE_CANON_SERVER
    assert S.data_source_of({"data_source": "tile_exporter", "corpus_manifest_cid": fake_cid}) == S.DATA_SOURCE_TILE_EXPORTER

    # Both bound simultaneously -> refused
    with pytest.raises(DynError) as exc_both:
        S.data_source_of({"canon_corpus": fake_canon, "corpus_manifest_cid": fake_cid})
    assert exc_both.value.status == D.REFUSED_POLICY

    # Contradictory explicit data_source -> refused
    with pytest.raises(DynError) as exc_c1:
        S.data_source_of({"data_source": "canon_server", "corpus_manifest_cid": fake_cid})
    assert exc_c1.value.status == D.REFUSED_POLICY

    with pytest.raises(DynError) as exc_c2:
        S.data_source_of({"data_source": "tile_exporter", "canon_corpus": fake_canon})
    assert exc_c2.value.status == D.REFUSED_POLICY


def test_production_templates_support_both_canon_and_dataset_fallback(tmp_path: Path):
    """Production templates preserve --dataset (tile_exporter) fallback AND support --canon-root (canon_server)."""
    tpl_dir = launch_common.TEMPLATES_DIR
    prod_templates = []
    for tpl_path in sorted(tpl_dir.glob("*.json")):
        tpl = json.loads(tpl_path.read_text(encoding="utf-8"))
        if tpl.get("production_eligible") or S.is_production_launch_eligible(tpl["shape"]):
            prod_templates.append((tpl_path, tpl))
            assert tpl.get("data_source") is None, (
                f"production template {tpl_path.name} must not hardcode data_source so --dataset fallback stays live"
            )
            assert int((tpl.get("corpus") or {}).get("shard_tokens_per_node", 0)) == 4194304, (
                f"production template {tpl_path.name} must preserve corpus.shard_tokens_per_node for --dataset fallback"
            )
            assert int((tpl.get("canon") or {}).get("stage_tokens", 0)) == S1_ADMITTED_STAGE_TOKENS
    assert len(prod_templates) >= 3, "expected p20, p20_single_node, and p12 production templates"

    # Both --dataset and --canon-root work cleanly on production templates; passing both together is refused.
    for _tpl_path, tpl in prod_templates:
        assert launch_common._check_data_source_policy(
            tpl["shape"], tpl, canon_mode=False, dataset_provided=True
        ) == S.DATA_SOURCE_TILE_EXPORTER
        assert launch_common._check_data_source_policy(
            tpl["shape"], tpl, canon_mode=True, dataset_provided=False
        ) == S.DATA_SOURCE_CANON_SERVER
        with pytest.raises(SystemExit) as exc_both:
            launch_common._check_data_source_policy(
                tpl["shape"], tpl, canon_mode=True, dataset_provided=True
            )
        assert "REFUSED_POLICY" in str(exc_both.value)

    # A template that explicitly pins data_source="canon_server" (e.g. d128_cpu) still fails closed on --dataset.
    pinned_tpl = json.loads((tpl_dir / "fine3_p2_e8_k2_d128_cpu.json").read_text(encoding="utf-8"))
    with pytest.raises(SystemExit) as exc_pin:
        launch_common._check_data_source_policy(
            pinned_tpl["shape"], pinned_tpl, canon_mode=False, dataset_provided=True
        )
    assert "REFUSED_POLICY" in str(exc_pin.value)
    assert "tile_exporter" in str(exc_pin.value)


def test_corpus_facts_and_signed_per_member_mix_weights(tmp_path: Path):
    """Verify S1 2.537T / stackv3_hyg corpus facts and signed per-member mix weight enforcement."""
    assert S1_ADMITTED_STAGE_TOKENS == 2_537_000_000_000
    assert SEALED_CORPUS_FACTS["stackv3_hyg"] == {
        "plan_domain": "code",
        "sealed_date": "2026-12-10",
        "docs": 1_538_663_037,
        "tokens": 1_350_000_000_000,
    }
    assert PLANNED_LATE_MEMBERS["stackv3_hyg"] == ("code", 1_350_000_000_000, 0.45)

    canon_root = tmp_path / "canon"
    val_dir = tmp_path / "val"
    cidx_dir = tmp_path / "cidx"
    _write_synthetic_member(canon_root, "fwhq_sel", n_blocks=6, tokens_per_block=8192, lane="web", domain="web", seed_offset=1)
    _write_synthetic_member(canon_root, "stackv3_hyg", n_blocks=6, tokens_per_block=8192, lane="code", domain="code", seed_offset=2)
    vc = _make_val_artifact(val_dir, "val_mix_s1", n_windows=2, seq_len=4096)

    control_seed = hashlib.sha256(b"mix-weights-ctrl").digest()
    control_pub = envelope.pubkey_of_seed(control_seed)
    other_seed = hashlib.sha256(b"mix-weights-attacker").digest()
    binding = {
        "run_genesis_id": hashlib.sha256(b"mw-rg").hexdigest()[:32],
        "run_id": hashlib.sha256(b"mw-ri").hexdigest()[:32],
        "lineage_id": hashlib.sha256(b"mw-li").hexdigest()[:32],
    }

    # Sign explicit 75% / 25% per-member weights
    signed_w = sign_mix_weights(
        {"fwhq_sel": 0.75, "stackv3_hyg": 0.25},
        binding=binding,
        stage="S1",
        stage_tokens=60_000,
        seed=control_seed,
    )
    vw = verify_mix_weights(signed_w, control_pubkey=control_pub, expected_binding=binding, expected_stage="S1")
    assert vw["weights"] == {"fwhq_sel": 750_000_000, "stackv3_hyg": 250_000_000}
    assert sum(vw["weights"].values()) == WEIGHT_SCALE

    # Tampered signature or wrong signer -> refused
    bad_w = sign_mix_weights(
        {"fwhq_sel": 0.75, "stackv3_hyg": 0.25},
        binding=binding,
        stage="S1",
        stage_tokens=60_000,
        seed=other_seed,
    )
    with pytest.raises(DynError):
        verify_mix_weights(bad_w, control_pubkey=control_pub, expected_binding=binding, expected_stage="S1")

    # Build stage manifest using signed per-member weights -> exact 75/25 ratio & pinned CID/SHA256
    manifest = build_stage_manifest(
        canon_root,
        stage="S1",
        target_stage_tokens=60_000,
        val_contracts={"val_mix_s1": vc},
        seal_block_merkle=True,
        merkle_cache_dir=cidx_dir,
        signed_mix_weights_env=signed_w,
        control_pubkey=control_pub,
        expected_binding=binding,
    )
    assert manifest["mix_weights_mode"] == "signed_member_weights"
    assert manifest["mix_weights_cid"] == vw["cid"].hex()
    assert manifest["mix_weights_sha256"] == vw["sha256"].hex()
    by_m = {r["member"]: r for r in manifest["members"]}
    assert by_m["fwhq_sel"]["stage_quota_tokens"] == 45_000
    assert by_m["stackv3_hyg"]["stage_quota_tokens"] == 15_000
    assert by_m["fwhq_sel"]["weight_int"] == 750_000_000
    assert by_m["stackv3_hyg"]["weight_int"] == 250_000_000

    # Pin into RunObject.canon_corpus and verify CanonManifestStore accepts exact match & refuses tampered pin!
    man_env = sign_canon_manifest(manifest, binding=binding, seed=control_seed)
    policy = build_run_canon_policy(
        signed_manifest_env=man_env,
        manifest=manifest,
        block_server_urls=["https://127.0.0.1:9600"],
    )
    assert policy["mix_weights_cid"] == vw["cid"]
    assert policy["mix_weights_sha256"] == vw["sha256"]
    ro = {**binding, "execution_profile": "production", "data_source": S.DATA_SOURCE_CANON_SERVER, "canon_corpus": policy}
    store = CanonManifestStore(man_env, control_pub, ro, require_initial_pin=True)
    assert store.manifest["mix_weights_cid"] == vw["cid"].hex()

    # Mutate pinned mix_weights_sha256 in RunObject -> CanonManifestStore MUST refuse!
    bad_policy = dict(policy, mix_weights_sha256=b"\x99" * 32)
    bad_ro = dict(ro, canon_corpus=bad_policy)
    with pytest.raises(DynError) as exc_pin:
        CanonManifestStore(man_env, control_pub, bad_ro, require_initial_pin=True)
    assert exc_pin.value.status == D.REFUSED_DIGEST


def test_production_template_eval_cadence_and_padding_waste(tmp_path: Path):
    """Production templates keep validation cost under 2% of training tokens and padding waste under 1%."""
    tpl_dir = launch_common.TEMPLATES_DIR
    for name in (
        "fine3_p20_e96_k10_f7168.json",
        "fine3_p20_e96_k10_f7168_single_node.json",
        "fine3_p12_e64_k6_f14080.json",
    ):
        tpl = json.loads((tpl_dir / name).read_text(encoding="utf-8"))
        canon = tpl["canon"]
        eval_every = int(canon["eval_every_steps"])
        eval_win = int(canon["eval_windows_per_node"])
        bpg = int(canon["blocks_per_grant"])
        # 2 validation sets (val_mix_s1 + val_primary_s1), conservative 1 row (4096 tok) per training step:
        # eval forward token fraction = (2 * eval_win * seq_len) / (eval_every * seq_len) = 2 * eval_win / eval_every
        eval_token_fraction = (2.0 * eval_win) / float(eval_every)
        assert eval_token_fraction < 0.02, f"{name}: eval fraction {eval_token_fraction:.4f} >= 0.02"
        assert bpg == 4, f"{name}: expected blocks_per_grant=4, got {bpg}"

    # Small non-production CPU shape stays fast for acceptance
    cpu_tpl = json.loads((tpl_dir / "fine3_p2_e8_k2_d128_cpu.json").read_text(encoding="utf-8"))
    assert int(cpu_tpl["canon"]["eval_every_steps"]) <= 50
    assert int(cpu_tpl["canon"]["eval_windows_per_node"]) <= 4

    # Measure real _pack_one_batch padding waste for ~60.9k-token blocks: bpg=1 vs bpg=4
    from mesh.data.canon_stream import CanonFleetStream, CanonHttpClient, _FetchedBlock
    from mesh.data.trainer import TrainerDataClient

    def _measure_padding_fraction(bpg: int, block_sizes: list[int]) -> float:
        canon_root = tmp_path / f"canon_bpg{bpg}"
        val_dir = tmp_path / f"val_bpg{bpg}"
        cidx_dir = tmp_path / f"cidx_bpg{bpg}"
        _write_synthetic_member(canon_root, "fwhq_sel", n_blocks=2, tokens_per_block=8192, lane="web", domain="web", seed_offset=70 + bpg)
        vc = _make_val_artifact(val_dir, "val_mix_s1", n_windows=2, seq_len=4096)
        cseed = hashlib.sha256(f"pad-{bpg}".encode()).digest()
        cpub = envelope.pubkey_of_seed(cseed)
        binding = {"run_genesis_id": "a" * 32, "run_id": "b" * 32, "lineage_id": "c" * 32}
        m0 = build_stage_manifest(
            canon_root, stage="S1", target_stage_tokens=16384, member_filter=["fwhq_sel"],
            val_contracts={"val_mix_s1": vc}, seal_block_merkle=True, merkle_cache_dir=cidx_dir,
            allow_planned_late_reservation=False,
        )
        menv = sign_canon_manifest(m0, binding=binding, seed=cseed)
        pol = build_run_canon_policy(signed_manifest_env=menv, manifest=m0, block_server_urls=["https://127.0.0.1:9999"], blocks_per_grant=bpg)
        ro = {**binding, "v": 2, "execution_profile": "production", "data_source": S.DATA_SOURCE_CANON_SERVER, "canon_corpus": pol}
        ms = CanonManifestStore(menv, cpub, ro, require_initial_pin=True)
        client = TrainerDataClient("1" * 64, 1, ro, ms, lambda _m, _b: None, lookup_range=lambda _r: None, state_path=tmp_path / f"g_{bpg}.cbor")
        stream = CanonFleetStream(
            participant_id="1" * 64, incarnation=1, run_object=ro, manifest_store=ms,
            client=client, http_client=CanonHttpClient(["https://127.0.0.1:9999"]),
            control_pubkey=cpub, batch_rows=1, seq_len=4096, start_immediately=False,
        )
        try:
            rng = np.random.default_rng(999)
            blocks = []
            for gi, start in enumerate(range(0, len(block_sizes), bpg)):
                rid = f"{gi:032x}"
                for pi, ntok in enumerate(block_sizes[start : start + bpg]):
                    toks = rng.integers(10, 500, size=ntok, dtype="<u4")
                    blocks.append(_FetchedBlock(
                        range_id=rid, part_idx=pi, part_tokens=ntok,
                        member="fwhq_sel", plan_domain="web", epoch=0, rank=start + pi, block_idx=start + pi,
                        tokens=toks, doc_boundaries=[ntok], fetch_s=0.001, wire_bytes=ntok, url_used="https://127.0.0.1:9999",
                    ))
                    stream._part_queue.append({"range_id": rid, "part": pi})
            blk_iter = iter(blocks)
            def _next(*, required_range_id=None):
                # As the real method: with required_range_id (a batch being packed) never cross into another grant.
                if not stream._part_queue:
                    return None
                if required_range_id is not None and stream._part_queue[0]["range_id"] != required_range_id:
                    return None
                stream._part_queue.popleft()
                return next(blk_iter), 0
            stream._next_verified_block = _next  # type: ignore[method-assign]
            total_slots = 0
            total_real = 0
            while True:
                try:
                    prep = stream._pack_one_batch()
                except StopIteration:
                    break
                if prep is None:
                    break
                total_slots += prep.batch.slot_capacity
                total_real += prep.batch.actual_tokens
            return 1.0 - (total_real / float(total_slots))
        finally:
            stream.close()

    # Representative NAS block lengths around 60.9k tokens (40 blocks = 10 grants at bpg=4, 40 grants at bpg=1)
    size_rng = np.random.default_rng(20261211)
    sizes = [int(x) for x in size_rng.integers(56_000, 65_536, size=40)]
    pad_bpg1 = _measure_padding_fraction(1, sizes)
    pad_bpg4 = _measure_padding_fraction(4, sizes)
    assert pad_bpg1 > 0.025, f"expected bpg=1 padding waste > 2.5%, got {pad_bpg1:.4f}"
    assert pad_bpg4 < 0.01, f"expected bpg=4 padding waste < 1%, got {pad_bpg4:.4f}"
    assert pad_bpg4 < pad_bpg1 / 3.0


def test_canon_schedule_vt_never_overflows_cbor_uint64_on_tiny_s1_weights(tmp_path: Path):
    """Regression from live 85-member NAS S1 run: tiny real S1 members (weight_int ~ 1..200 out of 1e9)
    must never overflow CBOR uint64 when advancing SWRR virtual time in DataAuthority.
    """
    from mesh.data.canon_authority_state import allocate_canon_range, init_canon_sched

    canon_root = tmp_path / "canon_vt"
    val_dir = tmp_path / "val_vt"
    cidx_dir = tmp_path / "cidx_vt"
    _write_synthetic_member(canon_root, "fwhq_sel", n_blocks=4, tokens_per_block=65536, lane="web", domain="web", seed_offset=81)
    _write_synthetic_member(canon_root, "eso_modern", n_blocks=4, tokens_per_block=65536, lane="books", domain="books", seed_offset=82)
    vc = _make_val_artifact(val_dir, "val_mix_s1", n_windows=2, seq_len=4096)
    cseed = hashlib.sha256(b"vt-u64-ctrl").digest()
    cpub = envelope.pubkey_of_seed(cseed)
    binding = {"run_genesis_id": "a" * 32, "run_id": "b" * 32, "lineage_id": "c" * 32}

    # Reproduce real S1 weight ratio: dominant web member vs tiny 1e-7 member (weight_int = 100 / 1e9)
    sw = sign_mix_weights({"fwhq_sel": 0.9999999, "eso_modern": 0.0000001}, binding=binding, stage="S1", stage_tokens=2_537_000_000_000, seed=cseed)
    m0 = build_stage_manifest(
        canon_root, stage="S1", target_stage_tokens=2_537_000_000_000,
        member_filter=["fwhq_sel", "eso_modern"], val_contracts={"val_mix_s1": vc},
        seal_block_merkle=True, merkle_cache_dir=cidx_dir, allow_planned_late_reservation=False,
        signed_mix_weights_env=sw, control_pubkey=cpub, expected_binding=binding,
    )
    menv = sign_canon_manifest(m0, binding=binding, seed=cseed)
    pol = build_run_canon_policy(signed_manifest_env=menv, manifest=m0, block_server_urls=["https://127.0.0.1:9999"], blocks_per_grant=4)
    ro = {**binding, "v": 2, "execution_profile": "production", "data_source": S.DATA_SOURCE_CANON_SERVER, "canon_corpus": pol}
    ms = CanonManifestStore(menv, cpub, ro, require_initial_pin=True)

    sched = init_canon_sched(m0, binding["run_genesis_id"])
    # Reproduce exact real S1 tiny member weight_int (e.g. eso_modern / tb_pdf ~ 100 out of 1e9)
    sched["members"]["eso_modern"]["weight_int"] = 100
    sched["members"]["eso_modern"]["quota_tokens"] = 1_000_000
    sched["members"]["eso_modern"]["vt"] = 0
    sched["members"]["fwhq_sel"]["vt"] = 10**12

    new_sched, _iv, _parts, _tot = allocate_canon_range(
        sched, ms, pid="1" * 64, run_genesis_id=binding["run_genesis_id"],
        target_tokens=500_000, max_parts=60, max_range_tokens=64_000_000,
        max_part_tokens=1_000_000, lead_tokens=50_000_000, blocks_per_grant=4,
    )
    # Must encode cleanly in canonical CBOR (all integers strictly <= uint64_max)!
    raw = cbor.encode(new_sched)
    assert cbor.decode(raw)["members"]["eso_modern"]["vt"] < (1 << 64)


def test_mmap_cidx_and_stores_bound_file_descriptors(tmp_path: Path, monkeypatch):
    """Regression from live 85-member / 7,897-file NAS run under RLIMIT_NOFILE=1024:
    1) MmapCidx must close its open fd right after mmap (1 fd per instance, not 2).
    2) _ExactBlockSizeLookup must bound open .cidx caches to <= 64 (LRU).
    3) CanonCorpusStore must clamp max_cidx + max_blk_fds strictly below soft RLIMIT_NOFILE.
    """
    import resource
    from mesh.data.canon_authority_state import _ExactBlockSizeLookup
    from mesh.data.canon_index import MmapCidx, build_cidx
    from mesh.data.canon_server import CanonCorpusStore

    canon_root = tmp_path / "canon_fd"
    val_dir = tmp_path / "val_fd"
    cidx_dir = tmp_path / "cidx_fd"
    _write_synthetic_member(canon_root, "m_fd", n_blocks=4, tokens_per_block=4096, lane="web", domain="web", seed_offset=91)
    gdir = next(canon_root.rglob("index.json")).parent
    idx = json.loads((gdir / "index.json").read_text(encoding="utf-8"))
    fmeta = idx["files"][0]
    cpath = cidx_dir / "m_fd.cidx"
    build_cidx(gdir / str(fmeta["sidecar"]), cpath, expected_sidecar_sha256=str(fmeta["sidecar_sha256"]))

    def _open_fd_count() -> int:
        fd_dir = Path("/dev/fd") if Path("/dev/fd").is_dir() else Path("/proc/self/fd")
        return len(list(fd_dir.iterdir()))

    before = _open_fd_count()
    opened = [MmapCidx(cpath, expected_sidecar_sha256=str(fmeta["sidecar_sha256"])) for _ in range(16)]
    try:
        delta = _open_fd_count() - before
        assert delta <= 18, f"MmapCidx leaked extra fd per instance: opened 16, fd delta={delta}"
        assert opened[0].block_ntok(0) == 4096
    finally:
        for mm in opened:
            mm.close()

    # Check _ExactBlockSizeLookup cap <= 64
    lookup = _ExactBlockSizeLookup(canon_root, cidx_dir)
    assert getattr(lookup, "_max_cidx", 512) <= 64

    # Check CanonCorpusStore clamps max_cidx + max_blk_fds safely below soft RLIMIT_NOFILE=1024
    vc = _make_val_artifact(val_dir, "val_mix_s1", n_windows=2, seq_len=4096)
    m0 = build_stage_manifest(
        canon_root, stage="S1", target_stage_tokens=16384, member_filter=["m_fd"],
        val_contracts={"val_mix_s1": vc}, seal_block_merkle=True, merkle_cache_dir=cidx_dir,
        allow_planned_late_reservation=False,
    )
    mpath = tmp_path / "manifest.json"
    mpath.write_text(json.dumps(m0), encoding="utf-8")
    monkeypatch.setattr(resource, "getrlimit", lambda _which: (1024, 500000))
    store = CanonCorpusStore(canon_root, mpath, cidx_cache_dir=cidx_dir)
    try:
        assert store.max_cidx + store.max_blk_fds <= 800, (
            f"CanonCorpusStore FD limits ({store.max_cidx}+{store.max_blk_fds}) unsafe for RLIMIT_NOFILE=1024"
        )
    finally:
        store.close()

