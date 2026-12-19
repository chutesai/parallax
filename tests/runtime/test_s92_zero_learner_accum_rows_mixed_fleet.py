"""Failing-first regression tests for zero-learner open-admission runs with --accum-rows > 1
across mixed Spark (`spark-gb10-128`) and Mac (`m5max-128`) capacity classes.
"""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
import pytest

from mesh.participant.backends import base as base_backend
from mesh.participant.backends import mlx as mlx_backend
from mesh.runtime import fleet_native_export as fne
from mesh.wire.status import DynError, DynStatus as D
from ops.launch.fine3 import launch_common as lc


def test_validate_accum_batch_rows_supports_both_spark_and_mlx_window_accumulation():
    # Spark (accumulation=1): pulls batch_rows = microbatch_rows * accum_rows (16) and loops internally.
    assert fne._validate_accum_batch_rows(batch_rows=16, accum_rows=16, microbatch_rows=1) == 1
    assert fne._validate_accum_batch_rows(batch_rows=16, accum_rows=16, microbatch_rows=1, accumulation=1) == 1

    # MLX (accumulation=16): pulls batch_rows = microbatch_rows (1) per microstep and commits via GradientWindow(16).
    assert fne._validate_accum_batch_rows(batch_rows=1, accum_rows=16, microbatch_rows=1, accumulation=16) == 1
    assert fne._validate_accum_batch_rows(batch_rows=2, accum_rows=8, microbatch_rows=2, accumulation=8) == 2

    # Mismatches still fail closed!
    for bad in (
        dict(batch_rows=1, accum_rows=16, microbatch_rows=1, accumulation=1),
        dict(batch_rows=1, accum_rows=16, microbatch_rows=1, accumulation=8),
        dict(batch_rows=2, accum_rows=16, microbatch_rows=1, accumulation=16),
        dict(batch_rows=16, accum_rows=16, microbatch_rows=1, accumulation=16),
    ):
        with pytest.raises(DynError) as exc_info:
            fne._validate_accum_batch_rows(**bad)
        assert exc_info.value.status == D.REFUSED_POLICY


def test_mlx_hardware_argv_propagates_accum_rows_and_microbatch_rows():
    argv = base_backend.hardware_argv(
        "m5max-128",
        "fine3_p20_e96_k10_f7168",
        "learner",
        rank=1,
        optimized_recipe=True,
        trunk_authority="legacy_home",
        accum_rows=16,
        microbatch_rows=1,
    )
    assert "--accum-rows" in argv
    assert argv[argv.index("--accum-rows") + 1] == "16"
    assert "--microbatch-rows" in argv
    assert argv[argv.index("--microbatch-rows") + 1] == "1"

    # mlx.py's own hardware_argv helper and CLI parser must also accept these flags.
    mlx_argv = mlx_backend.hardware_argv(
        "m5max-128",
        "fine3_p20_e96_k10_f7168",
        1,
        optimized_recipe=True,
        trunk_authority="legacy_home",
        accum_rows=16,
        microbatch_rows=1,
    )
    assert "--accum-rows" in mlx_argv
    assert "--microbatch-rows" in mlx_argv


def test_zero_learner_class_floor_and_export_config_accum_rows(tmp_path: Path):
    prep_info = {
        "binding": {
            "run_genesis_id": "11" * 16,
            "run_id": "22" * 16,
            "lineage_id": "33" * 16,
        },
        "shape_id": "fine3_p20_e96_k10_f7168",
        "total_blocks": 128,
        "participants": [],
        "optimized_recipe": True,
        "ordered_reductions": False,
        "corpus": {"seq_len": 4096, "part_tokens": 65536},
        "open_admission": {
            "enabled": True,
            "allow_zero_learners": True,
            "class_template_classes": ["spark-gb10-128", "m5max-128"],
        },
    }
    cfg = lc._build_export_config_for_prep(
        tmp_path,
        prep_info,
        accumulation=1,
        accumulation_by_class={"spark-gb10-128": 1, "m5max-128": 16},
    )
    assert cfg["accumulation"] == 1
    assert cfg["accumulation_by_class"] == {"spark-gb10-128": 1, "m5max-128": 16}

    # Zero-learner class floor helper must produce Spark (microbatch_tokens=65536, accumulation=1)
    # and Mac (microbatch_tokens=4096, accumulation=16) for --accum-rows 16 --microbatch-rows 1.
    spark_mb, spark_acc, mac_mb, mac_acc = lc._zero_learner_class_step_sizing(
        seq_len=4096,
        accum_rows=16,
        microbatch_rows=1,
    )
    assert (spark_mb, spark_acc) == (65536, 1)
    assert (mac_mb, mac_acc) == (4096, 16)
    # Both classes validate cleanly against _validate_accum_batch_rows with identical 65,536 tok/update!
    assert fne._validate_accum_batch_rows(
        batch_rows=spark_mb // 4096, accum_rows=16, microbatch_rows=1, accumulation=spark_acc
    ) == 1
    assert fne._validate_accum_batch_rows(
        batch_rows=mac_mb // 4096, accum_rows=16, microbatch_rows=1, accumulation=mac_acc
    ) == 1
