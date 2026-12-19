"""Failing-first test for launch_common._build_kit_export_genesis_cfg corpus keys.

export_genesis.py:995 expects `corpus_manifest` and `corpus_member_table` for
non-canon (tile_exporter) runs, whereas _build_kit_export_genesis_cfg previously
only populated `manifest` and `member_table`, causing `launch_common.py finalize`
(without --export-json) to crash with KeyError: 'corpus_manifest'.
"""
from __future__ import annotations

from pathlib import Path

from ops.launch.fine3 import launch_common as lc


def test_build_kit_export_genesis_cfg_sets_corpus_manifest_and_member_table(tmp_path: Path):
    prep_info = {
        "binding": {"run_genesis_id": "11" * 16, "run_id": "22" * 16, "lineage_id": "33" * 16},
        "shape_id": "fine3_p2_e8_k2_d128_cpu",
        "total_blocks": 8,
        "participants": [],
        "open_admission": {"enabled": True},
        "corpus": {
            "manifest_path": str(tmp_path / "manifest.cbor"),
            "member_table_path": str(tmp_path / "members.cbor"),
            "members": [{"id": "m0"}],
        },
    }
    cfg = lc._build_export_config_for_prep(tmp_path, prep_info)
    assert cfg["corpus_manifest"] == str(tmp_path / "manifest.cbor")
    assert cfg["corpus_member_table"] == str(tmp_path / "members.cbor")
    assert cfg["emit_class_templates"] is True
