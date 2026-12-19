"""Eval seq_len decoupling + long-window val sets (WP D, mesh/runtime/eval_windows.py)."""
from __future__ import annotations

import numpy as np
import pytest
import torch

from mesh.data.loader import TokenDataset
from mesh.data.packed_docs import EOS_TOKEN_ID, IGNORE_INDEX, PackedDocsConfig
from mesh.runtime.eval_windows import (
    LongValSet,
    LongValSpec,
    eval_val_seq_len,
    fixed_window_count,
    fixed_window_rows,
    parse_long_val_specs,
    resolve_batches,
)


def test_eval_val_seq_len_defaults_to_training_and_validates():
    assert eval_val_seq_len(4096, {}) == 4096
    assert eval_val_seq_len(32768, {"MESH_EVAL_VAL_SEQ_LEN": "4096"}) == 4096
    with pytest.raises(ValueError):
        eval_val_seq_len(4096, {"MESH_EVAL_VAL_SEQ_LEN": "x"})
    with pytest.raises(ValueError):
        eval_val_seq_len(4096, {"MESH_EVAL_VAL_SEQ_LEN": "0"})


def test_parse_long_val_specs():
    raw = ("val_32k=32768:http://10.0.1.5:9600/p3_32k/val_fixed_32k.u32.bin:16,"
           "val_131k=131072:/data/val_fixed_131k.u32.bin,"
           "val_x=8192:/tmp/x.u32.bin:0:unpacked")
    specs = parse_long_val_specs(raw, default_packed=True)
    assert [s.name for s in specs] == ["val_32k", "val_131k", "val_x"]
    assert specs[0].seq_len == 32768 and specs[0].source == "http://10.0.1.5:9600/p3_32k/val_fixed_32k.u32.bin"
    assert specs[0].batches == 16 and specs[0].packed is True and specs[0].is_url
    assert specs[1].batches == -1 and specs[1].packed is True and not specs[1].is_url
    assert specs[2].batches == 0 and specs[2].packed is False
    assert parse_long_val_specs("", default_packed=False) == []
    for bad in ("val_32k", "val_32k=abc:/x", "val_real=4096:/x", "a=1:/x,a=2:/y", "bad name=4:/x"):
        with pytest.raises(ValueError):
            parse_long_val_specs(bad)


def _write_val(tmp_path, *, seq_len: int, windows: int, seed: int = 0):
    rng = np.random.default_rng(seed)
    rows = []
    for w in range(windows):
        row = rng.integers(1, 100, size=seq_len + 1).astype(np.uint32)
        # two documents + a pad tail in every window: EOS at 5, at seq_len-4, pads after
        row[5] = EOS_TOKEN_ID
        row[seq_len - 4] = EOS_TOKEN_ID
        row[seq_len - 3:seq_len] = EOS_TOKEN_ID
        rows.append(row)
    arr = np.concatenate(rows)
    path = tmp_path / "val_fixed_t.u32.bin"
    arr.tofile(path)
    return path, rows


def test_fixed_windows_resolve_batches_and_packed_batches(tmp_path):
    seq_len, windows = 16, 6
    path, rows = _write_val(tmp_path, seq_len=seq_len, windows=windows)
    assert fixed_window_count(windows * (seq_len + 1), seq_len) == windows
    spec = LongValSpec(name="val_t", seq_len=seq_len, source=str(path), packed=True)
    ds = TokenDataset(path, seq_len=seq_len)
    assert resolve_batches(spec, n_tokens=ds.n_tokens, batch_size=2, default_batches=3) == 3
    assert resolve_batches(LongValSpec(name="v", seq_len=seq_len, source=str(path), batches=0),
                           n_tokens=ds.n_tokens, batch_size=2, default_batches=99) == 3
    with pytest.raises(ValueError):
        resolve_batches(spec, n_tokens=ds.n_tokens, batch_size=2, default_batches=4)
    got = fixed_window_rows(ds, 1, batch_size=2, seq_len=seq_len)
    assert got.shape == (2, seq_len + 1)
    assert got[0].tolist() == rows[2].astype(np.int64).tolist() and got[1].tolist() == rows[3].astype(np.int64).tolist()
    sets = LongValSet.build([spec], local_cls=TokenDataset, stream_cls=lambda urls, seq_len: None,
                            batch_size=2, default_batches=3)
    assert len(sets) == 1 and sets[0].batches == 3 and sets[0].name == "val_t" and sets[0].seq_len == seq_len
    ids, targets, cu, max_len = sets[0].batch(0, batch_size=2, packed_config=PackedDocsConfig(enabled=True))
    assert ids.shape == (2, seq_len) and cu is not None and cu.dtype == torch.int32
    assert cu.tolist() == [0, 6, 13, 16, 22, 29, 32]     # two docs + a collapsed pad run per row
    assert max_len == 7
    assert (targets[0] == IGNORE_INDEX).tolist() == [False] * 12 + [True] * 4
    # unpacked: the plain windows
    ids2, targets2, cu2, _ = sets[0].batch(0, batch_size=2, packed_config=None)
    assert cu2 is None and torch.equal(ids2, ids) and (targets2 != IGNORE_INDEX).all()
    assert torch.equal(targets2[0][:12], targets[0][:12])
