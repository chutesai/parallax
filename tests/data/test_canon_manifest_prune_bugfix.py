"""Regression test for CanonManifestStore.prune_unlinked_cidx delegation bug."""
from __future__ import annotations

import os
from pathlib import Path

from nacl.signing import SigningKey

from mesh.data.canon_authority_state import CanonManifestStore
from mesh.data.canon_index import preseal_member_cidx
from mesh.data.canon_schedule import build_stage_manifest
from mesh.data.canon_trust import sign_canon_manifest
from tests.data.test_canon_dataserve import (
    _make_v1_canon_run_object,
    _make_val_artifact,
    _write_synthetic_member,
)


def test_canon_manifest_store_prune_unlinked_cidx_delegates(tmp_path: Path) -> None:
    canon_root = tmp_path / "canon"
    val_dir = tmp_path / "val"
    cidx_dir = tmp_path / "cidx"
    gen_dir = _write_synthetic_member(canon_root, "fwhq_sel", n_blocks=4, tokens_per_block=4096)
    import json
    idx_meta = json.loads((gen_dir / "index.json").read_text(encoding="utf-8"))
    preseal_member_cidx(gen_dir, idx_meta, cidx_dir, workers=1)
    val_c = {"val_mix_s1": _make_val_artifact(val_dir, "val_mix_s1", n_windows=2)}
    manifest = build_stage_manifest(
        canon_root,
        stage="S1",
        target_stage_tokens=4 * 4096,
        val_contracts=val_c,
        seal_block_merkle=True,
        merkle_cache_dir=cidx_dir,
        allow_planned_late_reservation=False,
    )
    ctrl_seed = os.urandom(32)
    ctrl_pub = bytes(SigningKey(ctrl_seed).verify_key)
    binding = {"run_genesis_id": "11" * 16, "run_id": "22" * 16, "lineage_id": "33" * 16}
    signed_env = sign_canon_manifest(manifest, binding=binding, seed=ctrl_seed)
    ro = _make_v1_canon_run_object(
        binding,
        ctrl_pub,
        signed_env,
        manifest,
        urls=["https://127.0.0.1:9600"],
        blocks_per_grant=2,
    )
    mstore = CanonManifestStore(
        signed_env, ctrl_pub, ro, canon_root=canon_root, cidx_cache_dir=cidx_dir
    )
    try:
        assert mstore.block_tokens("fwhq_sel", 0) == 4096
        assert len(mstore._size_lookup._cidx) == 1
        # Unlink the backing .cidx file externally and call CanonManifestStore.prune_unlinked_cidx()
        cidx_files = list(cidx_dir.rglob("*.cidx"))
        assert len(cidx_files) == 1
        cidx_files[0].unlink()
        pruned = mstore.prune_unlinked_cidx()
        assert pruned == 1
        assert len(mstore._size_lookup._cidx) == 0
    finally:
        mstore.close()
