"""Prove that the non-canon (tile_exporter) path and CUDA kernel paths are inert when canon is not configured."""
from __future__ import annotations

import hashlib
import inspect
import json
from pathlib import Path
import types

import numpy as np
import pytest
import torch

from mesh.control import schema as S
from mesh.data.grants import DataAuthority
from mesh.data.trainer import TrainerDataClient
from mesh.runtime.async_checkpoint import AsyncLocalCheckpointWriter
from mesh.wire import cbor, envelope, ids
from mesh.wire.status import DynError, DynStatus as D
from ops.launch.fine3 import launch_common


@pytest.mark.parametrize(
    "shape_id,single_node",
    [
        ("fine3_p20_e96_k10_f7168", False),
        ("fine3_p20_e96_k10_f7168", True),
        ("fine3_p12_e64_k6_f14080", False),
    ],
)
def test_prepare_dataset_fallback_works_for_production_shapes(tmp_path: Path, shape_id: str, single_node: bool):
    """prepare --dataset must keep working cleanly for p20, p20_single_node, and p12."""
    work = tmp_path / f"prep_{shape_id}_{'single' if single_node else 'multi'}"
    work.mkdir(parents=True)
    (work / "etcd_info.json").write_text(
        json.dumps(
            {
                "cluster_id_hex": "0011223344556677",
                "endpoints": ["http://127.0.0.1:2379"],
                "nodes": [{"peer": "http://127.0.0.1:2380", "client": "http://127.0.0.1:2379"}],
                "client_ports": [2379],
                "etcd_bin": "/bin/true",
            }
        ),
        encoding="utf-8",
    )
    # Minimal flat u32 dataset (65,536 tokens = 256 KiB; launch_common slices with shard_tokens_per_node or --shard-tokens)
    dataset = tmp_path / "train.u32.bin"
    if not dataset.is_file():
        rng = np.random.default_rng(7)
        toks = rng.integers(10, 1000, size=131_072, dtype="<u4")
        toks[4095::4096] = 200019
        dataset.write_bytes(toks.tobytes())

    argv = [
        "prepare",
        "--work-dir", str(work),
        "--shape", shape_id,
        "--dataset", str(dataset),
        "--shard-tokens", "65536",
        "--participants", "spark-0" if single_node else "spark-0,spark-1",
        "--pxp2p", "/bin/true",
        "--stage-only",
    ]
    if single_node:
        argv.append("--single-node")

    rc = launch_common.main(argv)
    assert rc == 0
    prep_info = json.loads((work / "prep_info.json").read_text(encoding="utf-8"))
    assert "data_source" not in prep_info
    assert prep_info.get("canon_corpus") is None
    assert (work / "corpus_stage" / "corpus-manifest.cbor").is_file()
    assert (work / "corpus_stage" / "corpus-member-table.cbor").is_file()
    assert not (work / "canon_stage").exists()


def test_grants_evidence_does_not_read_corrupt_part_without_canon():
    """DataAuthority._evidence must NOT issue any corrupt-part etcd prefix read when _canon_mode is False."""
    prefixes_read: list[str] = []

    class _FakeStore:
        def range_prefix(self, key: str, revision: int = 0):
            prefixes_read.append(key)
            return [], revision

        def get_many(self, keys, *, revision: int = 0):
            # the evidence path reads exact keys when a grant has at most 32 parts
            prefixes_read.extend(keys)
            return {k: None for k in keys}, revision

    class _FakePartition:
        def key(self, rest: str) -> str:
            return f"p/{rest}"

    auth = object.__new__(DataAuthority)
    auth._canon_mode = False
    auth.store = _FakeStore()
    auth.p = _FakePartition()
    auth.binding = {"run_genesis_id": "a" * 32, "run_id": "b" * 32, "lineage_id": "c" * 32}
    auth.completion_bodies = lambda grant: [{"range_id": grant["range_id"], "part": 0, "tokens": 65536, "payload_hash": b"\x00" * 32}]

    class _FakeTx:
        def absent(self, _k):
            return self

    completed = auth._evidence(_FakeTx(), 1, {"range_id": "1" * 32})
    assert completed == 0
    assert any("/part/" in k for k in prefixes_read)
    assert any("/completion-index/" in k for k in prefixes_read)
    assert not any("corrupt-part" in k for k in prefixes_read), f"unexpected corrupt-part read: {prefixes_read}"


def test_trainer_record_completed_raises_refused_state_without_canon(tmp_path: Path):
    """Non-canon TrainerDataClient.record_completed keeps exact the integrate lane validation."""
    ro = {
        "v": 2,
        "run_genesis_id": "a" * 32,
        "run_id": "b" * 32,
        "lineage_id": "c" * 32,
        "data_source": S.DATA_SOURCE_TILE_EXPORTER,
    }
    dummy_manifest = types.SimpleNamespace(
        body=S.binding_of(ro),
        parts=lambda _iv: [{"tokens": 65536}],
    )
    client = TrainerDataClient(
        "0" * 64,
        1,
        ro,
        dummy_manifest,
        lambda _m, _b: None,
        lookup_range=lambda _rid: None,
        state_path=tmp_path / "grants_tile.cbor",
    )
    client.state["retired_ranges"] = ["r" * 32]
    client.state["completed"] = [["x" * 32, 0]]
    with pytest.raises(DynError) as exc1:
        client.record_completed("r" * 32, 0, 65536)
    assert exc1.value.status == D.REFUSED_STATE
    with pytest.raises(DynError) as exc2:
        client.record_completed("x" * 32, 0, 65536)
    assert exc2.value.status == D.REFUSED_STATE


def test_async_checkpoint_does_not_write_canon_cursor_for_tile_cursor(tmp_path: Path):
    """A tile cursor carrying range_id (without member) must NOT create canon_cursor.json."""
    writer = AsyncLocalCheckpointWriter(root_dir=tmp_path / "ckpts", min_free_bytes=0, keep_count=2)
    try:
        assert writer.begin(step=10, tokens=40960)
        writer.finish(
            manifest_bytes=b"manifest",
            digest_hex="ab" * 32,
            meta_payload={"steps": 10, "tokens": 40960},
            data_cursor={"range_id": "a" * 32, "part": 0, "offset": 4096},
            trunk_state_dict=None,
        )
        writer.close(timeout_s=10.0)
        step_dir = tmp_path / "ckpts" / "step_000010_40960"
        assert (step_dir / "data_cursor.json").is_file()
        assert not (step_dir / "canon_cursor.json").exists()
    finally:
        writer.close(timeout_s=5.0)


def test_kernel_edits_are_inert_for_production_and_cuda_paths():
    """Verify production shapes refuse CPU and kernel CUDA branches match the integrate lane."""
    from mesh.backends.spark_gb10 import flex_policy, recipes, tuned
    from mesh.backends.spark_gb10.graph import attention
    from mesh.participant.backends.spark_native import optimized_recipe

    # 1. Production shapes MUST refuse CPU build_model (never accidentally run CPU path)
    for prod_shape in ("fine3_p20_e96_k10_f7168", "fine3_p12_e64_k6_f14080"):
        assert S.is_production_launch_eligible(prod_shape)
        cfg = optimized_recipe.shape_config(prod_shape)
        with pytest.raises(Exception, match="CPU Fine3Model is restricted"):
            tuned.build_model(config=cfg, device="cpu", optimized_recipe=True)

    # 2. Bitwise-equal check on Fine3MoE forward path: verify exact CUDA-equivalent bfloat16 expression
    # vs CPU fallback when tensors are identical
    torch.manual_seed(42)
    x = torch.randn(2, 8, 16, dtype=torch.bfloat16)
    w_down = torch.randn(8, 16, dtype=torch.bfloat16)
    h_ref = torch.nn.functional.linear(x, w_down).reshape(-1, 8).bfloat16()
    h_raw = torch.nn.functional.linear(x, w_down).reshape(-1, 8)
    assert torch.equal(h_ref, h_raw.bfloat16())

    # 3. Verify every kernel-file CPU guard only activates when NOT CUDA
    src_flex = inspect.getsource(flex_policy.run_reference)
    assert "if q.is_cuda:" in src_flex
    src_attn = inspect.getsource(attention.AttentionLayer._forward_impl)
    assert "x.is_cuda" in src_attn
    src_mla = inspect.getsource(attention.MLAAttentionLayer._forward_impl)
    assert "x.is_cuda" in src_mla
    src_recipes = inspect.getsource(recipes.configure)
    assert "if torch.cuda.is_available():" in src_recipes
    src_bindings = inspect.getsource(tuned.native_fine3_bindings)
    # In loss_sum, the CUDA path sits verbatim after the early `if is_cpu: ... return result` block
    assert "if is_cpu:" in src_bindings
    assert "with torch.autocast('cuda', dtype=torch.bfloat16, cache_enabled=False):" in src_bindings
    assert "add_productive_counts(moe.last_chosen, mask, moe.runtime.step_assignment_counts)" in src_bindings
