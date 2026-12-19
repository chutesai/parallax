"""Failing-first regression test for REVIEW_second_s48 Finding R1:
capture error before trunk_state_path assignment in fleet_native_export._on_step
must not raise UnboundLocalError or wedge AsyncLocalCheckpointWriter.
"""
from __future__ import annotations

import ast
from pathlib import Path
import time
from types import SimpleNamespace

from mesh.runtime.async_checkpoint import AsyncLocalCheckpointWriter

REPO_ROOT = Path(__file__).resolve().parents[2]
EXPORT_PY = REPO_ROOT / "mesh" / "runtime" / "fleet_native_export.py"


def _extract_on_step_func(writer, backend, local_ckpt_root: Path):
    """Compile the real _should_checkpoint and _on_step defs straight from fleet_native_export.py."""
    src = EXPORT_PY.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(EXPORT_PY))
    found_defs: dict[str, ast.FunctionDef] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name in ("_should_checkpoint", "_on_step"):
            found_defs[node.name] = node
    assert "_on_step" in found_defs and "_should_checkpoint" in found_defs

    mod = ast.Module(body=[found_defs["_should_checkpoint"], found_defs["_on_step"]], type_ignores=[])
    ast.fix_missing_locations(mod)
    ns: dict[str, object] = {
        "Path": Path,
        "_time": time,
        "_os": __import__("os"),
        "S": SimpleNamespace(binding_of=lambda _ro: {"run_id": "r"}),
        "inputs": SimpleNamespace(run_object={}),
        "stream": SimpleNamespace(snapshot_cursor=lambda: {"batch_seq": 1}),
        "trunk_adapter": None,
        "writer": writer,
        "local_ckpt_root": local_ckpt_root,
        "attached_backend": SimpleNamespace(backend=backend),
        "ckpt_every_steps": 1,
        "ckpt_every_tokens": 0,
        "ckpt_every_seconds": 0.0,
        "last_ckpt": {"step": 0, "tokens": 0, "mono": 0.0},
    }
    exec(compile(mod, str(EXPORT_PY), "exec"), ns)
    return ns["_on_step"]


def test_capture_error_before_trunk_state_aborts_writer_cleanly(tmp_path: Path):
    ckpt_root = tmp_path / "local_checkpoints"
    ckpt_root.mkdir(parents=True)
    writer = AsyncLocalCheckpointWriter(
        root_dir=ckpt_root,
        min_free_bytes=0,
        keep_count=2,
    )
    try:
        calls = {"n": 0}

        class _FlakyBackend:
            def capture_checkpoint_snapshot(self):
                return None

            def checkpoint_to(self, step_dir, *, put_chunk, write_manifest=False):
                calls["n"] += 1
                if calls["n"] == 1:
                    raise RuntimeError("Boom: safe point failed")
                put_chunk("a" * 64, b"payload")
                return SimpleNamespace(manifest=b"manifest", digest=bytes.fromhex("b" * 64))

            class _SafePoint:
                def __enter__(self):
                    return self

                def __exit__(self, *args):
                    return False

            def _safe_point(self):
                return self._SafePoint()

            bindings = SimpleNamespace(
                numerics=SimpleNamespace(bridge=SimpleNamespace(coordinator=SimpleNamespace(runtimes=[])))
            )

        on_step = _extract_on_step_func(writer, _FlakyBackend(), ckpt_root)

        # Step 1: checkpoint_to raises before trunk_state_path is assigned.
        # Must NOT raise UnboundLocalError; must abort writer and return it to idle.
        on_step(1, 100)
        writer.wait_idle(timeout=5.0)
        assert writer._active is False
        assert not (ckpt_root / "step_000001_100").exists()

        # Step 2: subsequent checkpoint MUST succeed (writer is not wedged).
        on_step(2, 200)
        writer.wait_idle(timeout=5.0)
        assert writer._active is False
        assert (ckpt_root / "latest.json").is_file()
    finally:
        writer.close()
