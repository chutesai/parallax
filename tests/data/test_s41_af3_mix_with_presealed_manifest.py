"""Failing-first tests for Review A F3:
Passing --mix-weights-json / --canon-mix together with a pre-sealed --canon-manifest must be
refused in BOTH launch_common.py prepare AND production_launch.py (load_canon_corpus_spec /
preflight / write-lr-schedule), so revised weights can never be attested in signed launch
evidence while silently ignored by the scheduler.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess
import sys

import pytest

from mesh.data.canon_schedule import build_stage_manifest
from mesh.data.canon_trust import sign_canon_manifest
from mesh.wire import cbor, envelope
from ops.launch.fine3 import production_launch as pl
from tests.data.test_canon_dataserve import _make_val_artifact, _write_synthetic_member

REPO_ROOT = Path(__file__).resolve().parents[2]
LAUNCH_COMMON = REPO_ROOT / "ops" / "launch" / "fine3" / "launch_common.py"


def _make_two_member_presealed(tmp_path: Path):
    canon_root = tmp_path / "canon_root"
    canon_root.mkdir()
    cidx_dir = tmp_path / "cidx"
    val_dir = tmp_path / "val"
    _write_synthetic_member(canon_root, "fwhq_sel", n_blocks=6, tokens_per_block=4096, seed_offset=1)
    _write_synthetic_member(canon_root, "owm", n_blocks=6, tokens_per_block=4096, seed_offset=2)
    vc = _make_val_artifact(val_dir, "val_mix_s1", n_windows=2, seq_len=16)

    manifest = build_stage_manifest(
        canon_root,
        stage="S1",
        target_stage_tokens=12 * 4096,
        val_contracts={"val_mix_s1": vc},
        seal_block_merkle=True,
        merkle_cache_dir=cidx_dir,
        allow_planned_late_reservation=False,
    )
    assert not manifest.get("mix_weights_cid"), "pre-sealed manifest has no mix_weights_cid"
    manifest_json = tmp_path / "presealed-manifest.json"
    manifest_json.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")

    # Revised mix weights that differ sharply from the pre-sealed manifest
    revised_mix = tmp_path / "revised-mix.json"
    revised_mix.write_text(
        json.dumps({
            "stage": "S1",
            "stage_tokens": int(manifest["stage_tokens"]),
            "weights": {"fwhq_sel": 0.90, "owm": 0.10},
        }),
        encoding="utf-8",
    )
    return {
        "canon_root": canon_root,
        "cidx_dir": cidx_dir,
        "val_dir": val_dir,
        "manifest_json": manifest_json,
        "revised_mix": revised_mix,
    }


def test_af3_production_launch_refuses_mix_with_presealed_manifest(tmp_path: Path):
    art = _make_two_member_presealed(tmp_path)
    with pytest.raises(pl.PreflightRefusal, match="REFUSED_CANON_MIX_WITH_PRESEALED_MANIFEST"):
        pl.load_canon_corpus_spec(art["manifest_json"], art["revised_mix"])

    # Without --canon-mix, pre-sealed manifest succeeds cleanly using its embedded weights
    spec = pl.load_canon_corpus_spec(art["manifest_json"], None)
    assert spec["mix_source"] == "manifest_embedded"
    assert len(spec["mix_content_digest"]) == 64


def test_af3_launch_common_prepare_refuses_mix_with_presealed_manifest(tmp_path: Path):
    art = _make_two_member_presealed(tmp_path)
    work_dir = tmp_path / "work"
    cp = subprocess.run(
        [
            sys.executable,
            str(LAUNCH_COMMON),
            "prepare",
            "--work-dir", str(work_dir),
            "--shape", "fine3_p2_e8_k2_d128_cpu",
            "--canon-root", str(art["canon_root"]),
            "--val-dir", str(art["val_dir"]),
            "--cidx-cache-dir", str(art["cidx_dir"]),
            "--canon-manifest", str(art["manifest_json"]),
            "--mix-weights-json", str(art["revised_mix"]),
        ],
        capture_output=True,
        text=True,
        env={"PYTHONPATH": str(REPO_ROOT), "PATH": "/usr/bin:/bin:/usr/local/bin"},
    )
    assert cp.returncode != 0, f"prepare unexpectedly succeeded: stdout={cp.stdout}\nstderr={cp.stderr}"
    assert "REFUSED_CANON_MIX_WITH_PRESEALED_MANIFEST" in (cp.stderr + cp.stdout)
