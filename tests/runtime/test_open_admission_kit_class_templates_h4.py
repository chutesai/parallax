"""Failing-first tests for H4: kit prepare/finalize emit class templates when open admission is sealed."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest

from ops.launch.fine3 import launch_common as lc


def test_h4_build_export_config_emits_class_templates_for_open_admission(tmp_path):
    prep_info = {
        "binding": {"run_genesis_id": "a" * 32, "run_id": "b" * 32, "lineage_id": "c" * 32},
        "shape_id": "fine3_p2_e8_k2_d128_cpu",
        "total_blocks": 2,
        "participants": [],
        "optimized_recipe": True,
        "ordered_reductions": False,
        "canon_corpus": {"signed_manifest_path": str(tmp_path / "canon_manifest.cbor")},
        "open_admission": {
            "v": 1,
            "enabled": True,
            "validators": [],
            "quorum_threshold": 2,
            "class_template_classes": ["spark-gb10-128", "m5max-128"],
        },
    }
    cfg = lc._build_export_config_for_prep(tmp_path, prep_info)
    assert cfg["emit_class_templates"] is True
    assert cfg["class_template_classes"] == ["spark-gb10-128", "m5max-128"]


def test_h4_build_export_config_does_not_emit_class_templates_for_base_run(tmp_path):
    prep_info = {
        "binding": {"run_genesis_id": "a" * 32, "run_id": "b" * 32, "lineage_id": "c" * 32},
        "shape_id": "fine3_p2_e8_k2_d128_cpu",
        "total_blocks": 2,
        "participants": [],
        "optimized_recipe": True,
        "ordered_reductions": False,
        "canon_corpus": {"signed_manifest_path": str(tmp_path / "canon_manifest.cbor")},
    }
    cfg = lc._build_export_config_for_prep(tmp_path, prep_info)
    assert not cfg.get("emit_class_templates", False)


def test_h4_finalize_parser_allows_omitting_export_json():
    # finalize should NOT require --export-json when the kit runs export_genesis itself
    parser = lc._build_arg_parser()
    args = parser.parse_args(["finalize", "--work-dir", "/tmp/w", "--pxp2p", "/bin/true"])
    assert args.export_json is None


def test_h4_finalize_rejects_open_admission_export_missing_class_templates(tmp_path):
    export_json = tmp_path / "export_meta.json"
    export_json.write_text(json.dumps({"exports": [], "class_templates": []}), encoding="utf-8")
    with pytest.raises(SystemExit, match="class_templates"):
        lc._require_open_admission_class_templates({"enabled": True}, json.loads(export_json.read_text()))
