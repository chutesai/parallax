"""The pair packer of expert codes (``ternary24_wire``) in tiles: the same payload, a bounded working set.

To write the 4 MiB payload of one launch-shape expert the packer turned its 29 million codes into
64-bit integers at once: 1.3 GiB, inside every fold of an owner slot and every keyframe.  It now works
on tiles of 262,144 groups (a multiple of eight groups, which is nine whole bytes).
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from mesh.runtime.compression import ternary24_wire as T

REPO = Path(__file__).resolve().parents[2]
TILE = int(getattr(T, "_TILE_GROUPS", 8 * 32768))      # the packer's tile (the same sizes are tried on a tree without tiles)


def _reference_pack(codes: torch.Tensor) -> torch.Tensor:
    """The packer as it was (one pass over everything), kept here as the reference."""
    flat = codes.reshape(-1, 4, 2).to(torch.int64)
    pair_nz = flat.ne(0).any(dim=-1)
    order = torch.argsort(pair_nz.to(torch.int64) * -4 + torch.arange(4), dim=-1)
    sel = order[:, :2].sort(dim=-1).values
    combo = T._COMBO[sel[:, 0], sel[:, 1]]
    vals = torch.gather(flat, 1, sel.unsqueeze(-1).expand(-1, 2, 2)).reshape(-1, 4)
    trits = ((vals + 1) * T._POW3).sum(dim=-1)
    group = combo * 81 + trits
    bits = ((group.unsqueeze(-1) >> torch.arange(9)) & 1).reshape(-1)
    pad = (-bits.numel()) % 8
    if pad:
        bits = torch.cat([bits, torch.zeros(pad, dtype=bits.dtype)])
    return (bits.reshape(-1, 8) * T._BIT_POW).sum(dim=-1).to(torch.uint8)


def _codes(n_groups: int, seed: int) -> torch.Tensor:
    gen = torch.Generator().manual_seed(seed)
    t = torch.zeros((n_groups, 4, 2), dtype=torch.int8)
    keep = torch.rand((n_groups, 4), generator=gen).argsort(dim=1)[:, :2]
    vals = torch.randint(-1, 2, (n_groups, 2, 2), generator=gen).to(torch.int8)      # zeros too: fewer than two pairs
    t.scatter_(1, keep[:, :, None].expand(-1, -1, 2), vals)
    return t.reshape(-1)


@pytest.mark.parametrize("n_groups", [1, 7, 8, 1001, TILE - 1, TILE, TILE + 1,
                                      2 * TILE + 5, 3 * TILE])
def test_the_payload_is_the_same_bytes_and_unpacks_to_the_codes(n_groups):
    codes = _codes(n_groups, seed=n_groups)
    payload = T.pack_ternary24_pairs(codes)
    assert payload.dtype == torch.uint8
    assert torch.equal(payload, _reference_pack(codes))
    assert torch.equal(T.unpack_ternary24_pairs(payload, codes.numel()), codes)


def test_a_group_with_three_pairs_is_refused_in_any_tile():
    codes = _codes(2 * TILE + 3, seed=4).reshape(-1, 8)
    codes[TILE + 2] = torch.tensor([1, 0, 1, 0, 1, 0, 0, 0], dtype=torch.int8)
    with pytest.raises(ValueError, match="pair-sparse contract"):
        T.pack_ternary24_pairs(codes.reshape(-1))


def test_packing_one_launch_shape_matrix_needs_a_tile_of_working_memory(tmp_path):
    """A process of its own packs and unpacks one matrix of a launch-shape expert (7,168 x 2,048 codes)
    and reports how far its resident memory rose above what it held with the codes and the payload."""
    script = (
        "import json, resource, sys, torch\\n"
        "from mesh.runtime.compression import ternary24_wire as T\\n"
        "torch.set_num_threads(1)\\n"
        "n = 7168 * 2048 // 8\\n"
        "t = torch.zeros((n, 4, 2), dtype=torch.int8); t[:, :2, :] = 1\\n"
        "codes = t.reshape(-1).clone(); del t\\n"
        "small = T.pack_ternary24_pairs(codes[:8 * 64]); T.unpack_ternary24_pairs(small, 8 * 64)\\n"
        "scale = 1 if sys.platform == 'darwin' else 1024\\n"
        "before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * scale\\n"
        "payload = T.pack_ternary24_pairs(codes)\\n"
        "back = T.unpack_ternary24_pairs(payload, codes.numel())\\n"
        "after = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * scale\\n"
        "print('PACK ' + json.dumps({'rose': after - before, 'payload': int(payload.numel()), 'same': bool(torch.equal(back, codes))}))\\n"
    )
    out = subprocess.run([sys.executable, "-c", script.replace("\\n", "\n")], capture_output=True, text=True, timeout=300,
                         env=dict(os.environ, PYTHONPATH=str(REPO), PYTHONDONTWRITEBYTECODE="1"), cwd=str(REPO))
    lines = [ln for ln in out.stdout.splitlines() if ln.startswith("PACK ")]
    assert out.returncode == 0 and lines, (out.stdout[-500:], out.stderr[-2000:])
    r = json.loads(lines[-1][5:])
    assert r["same"] and r["payload"] == 7168 * 2048 // 8 * 9 // 8
    # the payload (2 MiB), the codes read back (14 MiB) and one tile's working arrays; before: about 1,300 MiB
    assert r["rose"] <= 200 * (1 << 20), f"{r['rose'] / (1 << 20):.0f} MiB"
