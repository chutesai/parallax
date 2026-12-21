"""Pair-sparse ternary wire codec (sm120 FP4 2:4 pattern aware).

Under MESH_TERNARY_24=1 every produced code vector satisfies the
pair-granular sparse contract: per aligned group of 8 elements (4 pairs),
at most 2 pairs are nonzero. That structure carries only
log2(C(4,2) * 3^4) = log2(486) < 9 bits per group, so dense code payloads
pack to 1.125 bits/weight instead of the 2-bit ternary wire — a 43.75%
payload reduction with exact round-trip.

Enable on the wire with MESH_TERNARY_24_WIRE=1 (both ends must run this
codec; artifacts carry codec="t24pair" so a mismatch fails loudly rather
than decoding garbage).
"""
from __future__ import annotations

import torch

# Combination id for the 2 kept pair indices (i0 < i1 in 0..3).
_COMBO = torch.full((4, 4), -1, dtype=torch.int64)
for _c, (_i, _j) in enumerate([(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]):
    _COMBO[_i, _j] = _c
_COMBO_INV = torch.tensor(
    [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)], dtype=torch.int64
)
_POW3 = torch.tensor([1, 3, 9, 27], dtype=torch.int64)
_BIT_POW = torch.tensor([1, 2, 4, 8, 16, 32, 64, 128], dtype=torch.int64)


# Groups of eight codes handled at a time by the two functions below.  Eight groups are nine whole
# bytes of payload, so a multiple of eight groups starts and ends on a byte: the payload of a tile
# is the same bytes wherever the tile stands, and the tiles' payloads in order are the payload.
# The working arrays are 64-bit (72 bytes a group and more): untiled, the 29 million codes of one
# launch-shape expert took 1.3 GiB to write a 4 MiB payload.
_TILE_GROUPS = 8 * 32768


def pack_ternary24_pairs(codes: torch.Tensor) -> torch.Tensor:
    """int8 codes in {-1,0,1}, numel % 8 == 0, pair-sparse -> uint8 payload."""
    if codes.numel() % 8:
        raise ValueError("ternary24 wire needs numel % 8 == 0")
    flat = codes.reshape(-1)
    n_groups = flat.numel() // 8
    if n_groups <= _TILE_GROUPS:
        return _pack_tile(flat)
    out = torch.empty((n_groups * 9 + 7) // 8, dtype=torch.uint8, device=codes.device)
    for g0 in range(0, n_groups, _TILE_GROUPS):
        g1 = min(n_groups, g0 + _TILE_GROUPS)
        part = _pack_tile(flat[g0 * 8:g1 * 8])
        out[g0 * 9 // 8:g0 * 9 // 8 + part.numel()] = part
    return out


def _pack_tile(codes: torch.Tensor) -> torch.Tensor:
    flat = codes.reshape(-1, 4, 2).to(torch.int64)
    pair_nz = flat.ne(0).any(dim=-1)
    n_nz = pair_nz.sum(dim=-1)
    if int(n_nz.max().item() if n_nz.numel() else 0) > 2:
        raise ValueError(
            "codes violate the pair-sparse contract (>2 nonzero pairs "
            "in an aligned group of 8) — wire codec requires "
            "MESH_TERNARY_24 enforcement"
        )
    # Deterministic selection: the (up to) 2 nonzero pairs, padded with the
    # lowest unused indices. Sorting (nonzero-first, then index) gives it.
    order = torch.argsort(
        pair_nz.to(torch.int64) * -4 + torch.arange(4, device=codes.device),
        dim=-1,
    )
    sel = order[:, :2].sort(dim=-1).values  # [G, 2], i0 < i1
    combo = _COMBO.to(codes.device)[sel[:, 0], sel[:, 1]]
    vals = torch.gather(
        flat, 1, sel.unsqueeze(-1).expand(-1, 2, 2)
    ).reshape(-1, 4)
    trits = ((vals + 1) * _POW3.to(codes.device)).sum(dim=-1)
    group = combo * 81 + trits  # 0..485
    bits = (group.unsqueeze(-1) >> torch.arange(9, device=codes.device)) & 1
    bits = bits.reshape(-1)
    pad = (-bits.numel()) % 8
    if pad:
        bits = torch.cat(
            [bits, torch.zeros(pad, dtype=bits.dtype, device=codes.device)]
        )
    return (
        (bits.reshape(-1, 8) * _BIT_POW.to(codes.device)).sum(dim=-1)
    ).to(torch.uint8)


def unpack_ternary24_pairs(payload: torch.Tensor, numel: int) -> torch.Tensor:
    """uint8 payload -> int8 codes of ``numel`` elements."""
    if numel % 8:
        raise ValueError("ternary24 wire needs numel % 8 == 0")
    n_groups = numel // 8
    if n_groups <= _TILE_GROUPS:
        return _unpack_tile(payload, numel)
    out = torch.empty(numel, dtype=torch.int8, device=payload.device)
    for g0 in range(0, n_groups, _TILE_GROUPS):
        g1 = min(n_groups, g0 + _TILE_GROUPS)
        out[g0 * 8:g1 * 8] = _unpack_tile(payload[g0 * 9 // 8:(g1 * 9 + 7) // 8], (g1 - g0) * 8)
    return out


def _unpack_tile(payload: torch.Tensor, numel: int) -> torch.Tensor:
    n_groups = numel // 8
    bits = (
        payload.to(torch.int64).unsqueeze(-1)
        >> torch.arange(8, device=payload.device)
    ) & 1
    bits = bits.reshape(-1)[: n_groups * 9].reshape(-1, 9)
    group = (bits << torch.arange(9, device=payload.device)).sum(dim=-1)
    combo = group // 81
    trits = group % 81
    sel = _COMBO_INV.to(payload.device)[combo]  # [G, 2]
    vals = (
        trits.unsqueeze(-1) // _POW3.to(payload.device) % 3
    ) - 1  # [G, 4] in {-1,0,1}
    out = torch.zeros(n_groups, 4, 2, dtype=torch.int8, device=payload.device)
    out.scatter_(
        1,
        sel.unsqueeze(-1).expand(-1, 2, 2),
        vals.reshape(-1, 2, 2).to(torch.int8),
    )
    return out.reshape(-1)[:numel]
