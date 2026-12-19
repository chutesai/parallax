"""Failing-first tests for bounded-RAM streaming MLX genesis export (S92)."""
from __future__ import annotations

import os
from pathlib import Path
import numpy as np

from mesh.data.tiles import CorpusMember, seal_corpus
from mesh.participant.backends.mlx_native import export_genesis as mlx_eg
from mesh.backends.spark_gb10 import checkpoint as spark_ckpt
from mesh.participant.backends.spark_native.export_genesis import export_spark_genesis
from mesh.runtime import fleet_native_producer
from mesh.wire import envelope, ids


def _run_small_export(tmp_path: Path, monkeypatch) -> dict:
    binding = dict(
        run_genesis_id="11" * 16,
        run_id="22" * 16,
        lineage_id="33" * 16,
    )
    ctrl_seed = b"\x42" * 32
    spark_pub = envelope.pubkey_of_seed(b"\x11" * 32)
    mac_pub = envelope.pubkey_of_seed(b"\x22" * 32)

    rng = np.random.default_rng(1234)
    members = []
    for name in ("shard_0", "shard_1"):
        p = tmp_path / f"{name}.bin"
        arr = rng.integers(1, 512, size=(65536,), dtype=np.uint32)
        p.write_bytes(np.ascontiguousarray(arr, dtype="<u4").tobytes())
        members.append(CorpusMember(name, p, 65536))
    sealed = seal_corpus(
        members,
        binding,
        seq_len=4096,
        tile_tokens=65536,
        part_tokens=65536,
        seed=ctrl_seed,
        output_dir=tmp_path / "corpus",
    )
    return export_spark_genesis(
        run_binding=binding,
        shape_id="fine3_p2_e8_k2_d128_cpu",
        total_blocks=2,
        participants=[],
        manifest=sealed.manifest,
        member_table=sealed.member_table,
        corpus_members=members,
        objects_dir=tmp_path / "objects",
        work_dir=tmp_path / "export_work",
        accumulation=1,
        optimized_recipe=True,
        ordered_reductions=False,
        seed=42,
        emit_class_templates=True,
    )


def test_mlx_export_streams_experts_lazily_and_skips_spark_ckpt_save(tmp_path: Path, monkeypatch) -> None:
    pair8_calls = [0]
    pair8_at_producer_entry: list[int] = []
    ckpt_save_calls = [0]

    orig_pair8 = mlx_eg.pair8_bytes
    orig_mlx_prod = fleet_native_producer.mlx
    orig_ckpt_save = spark_ckpt.save

    def _wrapped_pair8(raw, *a, **kw):
        pair8_calls[0] += 1
        return orig_pair8(raw, *a, **kw)

    def _wrapped_mlx_prod(*a, **kw):
        pair8_at_producer_entry.append(pair8_calls[0])
        return orig_mlx_prod(*a, **kw)

    def _wrapped_ckpt_save(*a, **kw):
        ckpt_save_calls[0] += 1
        return orig_ckpt_save(*a, **kw)

    monkeypatch.setattr(mlx_eg, "pair8_bytes", _wrapped_pair8)
    monkeypatch.setattr(fleet_native_producer, "mlx", _wrapped_mlx_prod)
    monkeypatch.setattr(spark_ckpt, "save", _wrapped_ckpt_save)

    res = _run_small_export(tmp_path, monkeypatch)
    assert len(res["class_templates"]) == 2
    # Must NOT have eagerly packed all experts in RAM before fleet_native_producer.mlx started!
    assert pair8_at_producer_entry == [0], (
        f"pair8_bytes was called {pair8_at_producer_entry[0]} times BEFORE streaming producer started"
    )
    # All 2 layers * 8 experts * 2 matrices (up, down) must be packed during streaming.
    assert pair8_calls[0] == 2 * 8 * 2
    # spark_ckpt.save must be called ONLY once (for spark-gb10-128), NOT for m5max-128!
    assert ckpt_save_calls[0] == 1, f"expected 1 spark_ckpt.save call, got {ckpt_save_calls[0]}"
    # Bit-exact CID parity with eager implementation on the fixed seed & binding above:
    by_class = {e["capacity_class"]: str(e["cid"]) for e in res["class_templates"]}
    assert by_class["m5max-128"].startswith("01551220b78575a11f73843a"), by_class
    assert by_class["spark-gb10-128"].startswith("01551220"), by_class
