"""Publication install contract (design v7, section 6). S2 imports this.

    install(Pub_old, blob):
        vals_fp32 = int_to_fp32(q)             # csrda_wire hq4 decode, op 1
        vals_fp32 = vals_fp32 * scale_block    # op 2 (separate; no FMA)
        new_fp32  = fp32(Pub_old[idx]) + vals_fp32                      # op 3
        Pub_new   = Pub_old.clone(); Pub_new[idx] = bf16(new_fp32)      # RNE

Ops 1-2 are the wire decoder's own numpy statements (`csrda_wire.
_decode_result_tensor`: `raw.astype(np.float32) * scales[...]`) and always
run on the CPU; op 3 and the bf16 round-to-nearest-even are IEEE
elementwise ops that give identical bytes on CPU and CUDA. Every position
appears at most once in `idx` (checked: a duplicate would make the scatter
device-order dependent, so it is refused). The blob is the CSRR frame
`publish.py` writes (one `ResultKey` per fragment tensor in canonical key
order, `fresh` = the delta, hq4, dense).

The sign convention is the displacement one: the blob carries
`eta * (F + Dd' + M)` with `F` etc. merged from `theta - Pub`, so the
install ADDS it (see `outer.py`).
"""

from __future__ import annotations

import numpy as np
import torch

from mesh.runtime.backbone import csrda_wire as wire

__all__ = ["blob_numel", "decode_blob", "install", "install_decoded"]


def blob_numel(blob: bytes, *, max_numel: int = 1 << 26) -> int:
    """Total fragment numel the blob addresses (sum of its keys' numels). A compressed publication
    is unwrapped under the bound of a fragment of ``max_numel`` parameters."""
    from mesh.runtime.trunk_syncer import exact_delta, zblob
    if zblob.is_zblob(blob):
        blob = zblob.unwrap(blob, numel=int(max_numel))
    if exact_delta.is_exact_delta(blob):
        return exact_delta._parse(blob)[0]
    if bytes(blob[:4]) == b"MTAU":                       # sealed publication_additive (pub_additive.py)
        from mesh.runtime.trunk_syncer import pub_additive
        return pub_additive.parse(blob, max_numel=int(max_numel))[1]
    if bytes(blob[:4]) == b"MTRA":                       # sealed router_additive (router_avg.py)
        import struct
        if len(blob) < 16:
            raise wire.CsrdaWireError("truncated router additive update")
        return int(struct.unpack_from("<Q", bytes(blob[:16]), 8)[0])
    if bytes(blob[:4]) == b"MTRD":                       # sealed router_delta, fp32 family (router_avg.py)
        import struct
        if len(blob) < 16:
            raise wire.CsrdaWireError("truncated router delta")
        return int(struct.unpack_from("<Q", bytes(blob[:16]), 8)[0])
    result = wire.decode_result(bytes(blob))
    return int(sum(int(k.numel) for k in result.keys))


def decode_blob(blob: bytes) -> tuple[torch.Tensor, torch.Tensor]:
    """CSRR blob -> (idx int64 [nnz], vals fp32 [nnz]) in the fragment-flat
    vector (keys concatenated in frame order). `vals` are the codec's own
    dequantized values (`int8 -> fp32`, then `* scale`); untouched positions
    of a sparse-layout key are absent, a dense-layout key contributes every
    position (zeros included: adding an exact zero is a no-op under RNE)."""
    result = wire.decode_result(bytes(blob))
    idx_parts: list[np.ndarray] = []
    val_parts: list[np.ndarray] = []
    offset = 0
    for key in result.keys:
        tensor = key.fresh
        numel = int(key.numel)
        values = np.ascontiguousarray(tensor.values, dtype=np.float32).reshape(-1)
        touched = np.ascontiguousarray(tensor.touched, dtype=bool).reshape(-1)
        if values.size != numel or touched.size != numel:
            raise wire.CsrdaWireError("result tensor size mismatch")
        if bool(touched.all()):
            pos = np.arange(numel, dtype=np.int64)
            vals = values
        else:
            pos = np.flatnonzero(touched).astype(np.int64)
            vals = values[pos]
        idx_parts.append(pos + offset)
        val_parts.append(np.ascontiguousarray(vals, dtype=np.float32))
        offset += numel
    idx = np.concatenate(idx_parts) if idx_parts else np.zeros(0, dtype=np.int64)
    vals = np.concatenate(val_parts) if val_parts else np.zeros(0, dtype=np.float32)
    return torch.from_numpy(np.ascontiguousarray(idx)), torch.from_numpy(np.ascontiguousarray(vals))


def _check_positions(idx: torch.Tensor, numel: int) -> None:
    if idx.numel() == 0:
        return
    # One host readback for the three verdicts (three .item() calls each
    # stalled the host behind the step's queued device work, start022 row 35).
    probes = [idx.max(), idx.min()]
    if idx.numel() > 1:
        # a duplicated position would be written twice: device-order dependent
        counts = torch.zeros(numel, dtype=torch.int32, device=idx.device)
        safe = idx.clamp(0, max(numel - 1, 0))          # bounds are judged below; keep index_add_ in range
        counts.index_add_(0, safe, torch.ones(idx.numel(), dtype=torch.int32, device=idx.device))
        probes.append(counts.max().to(idx.dtype))
    values = [int(v) for v in torch.stack(probes).tolist()]
    hi, lo = values[0], values[1]
    if lo < 0 or hi >= numel:
        raise IndexError(f"blob position {hi if hi >= numel else lo} outside Pub[{numel}]")
    if idx.numel() > 1 and values[2] > 1:
        raise IndexError("blob carries a duplicated position")


def install_decoded(pub_old: torch.Tensor, idx: torch.Tensor, vals: torch.Tensor) -> torch.Tensor:
    """Op 3 + bf16 RNE on an already decoded blob (publish reuses the decode
    it did for the bounds statistics). Returns a NEW tensor; `pub_old` is
    untouched."""
    if pub_old.dtype != torch.bfloat16:
        raise TypeError(f"Pub must be bf16, got {pub_old.dtype}")
    flat_old = pub_old.detach().reshape(-1)
    device = flat_old.device
    idx_d = idx.to(device=device, dtype=torch.int64)
    vals_d = vals.to(device=device, dtype=torch.float32)
    if idx_d.numel() != vals_d.numel():
        raise ValueError("idx and vals must have one entry per carried position")
    _check_positions(idx_d, int(flat_old.numel()))
    old_fp32 = flat_old.index_select(0, idx_d).to(torch.float32)   # fp32(Pub_old[idx]) -- exact
    new_fp32 = old_fp32 + vals_d                                     # op 3: one IEEE add
    pub_new = flat_old.clone()
    pub_new.index_copy_(0, idx_d, new_fp32.to(torch.bfloat16))      # RNE, one write per position
    return pub_new.reshape(pub_old.shape)


def install(pub_old: torch.Tensor, blob: bytes) -> torch.Tensor:
    """The contract every box and the syncer run: `Pub_new = install(Pub_old, blob)`."""
    from mesh.runtime.trunk_syncer import exact_delta, zblob
    from mesh.runtime.trunk_syncer.router_avg import MAGIC, decode
    if zblob.is_zblob(blob):
        # sealed publication_zstd_level: the published blob through zstd. Bounded by the size of the
        # fragment being installed into before anything is allocated; the caller checks the digest
        # of the state this returns against the signed record, as for every blob.
        blob = zblob.unwrap(blob, numel=int(pub_old.numel()))
    if exact_delta.is_exact_delta(blob):
        # sealed exact_publication: the blob carries what the standard install changed, bit for bit
        return exact_delta.apply(pub_old, blob)
    if blob[:4] == b"MTAU":
        # sealed publication_additive: a low-bit additive update; the new state is a pure function of the
        # old state and these bytes (pub_additive.py), checked against the signed digest by the caller
        from mesh.runtime.trunk_syncer import pub_additive
        return pub_additive.apply(pub_old, blob)
    if blob[:4] == b"MTRA":
        # sealed router_additive: a sparse additive update of the gate weights, the other values exact; the
        # new state is a pure function of the old state and these bytes (router_avg.additive_apply)
        from mesh.runtime.trunk_syncer.router_avg import additive_apply
        return additive_apply(pub_old, blob)
    if blob[:4] == b"MTRD":
        # sealed router_delta: the exact bit delta of an fp32 router state (router_avg.py)
        from mesh.runtime.trunk_syncer.router_avg import bit_delta_apply
        return bit_delta_apply(pub_old, blob)
    if blob.startswith(MAGIC):
        meta, value = decode(blob)
        if not meta.get("publication") or value.numel() != pub_old.numel():
            raise ValueError("invalid router publication")
        return value.to(pub_old.device).reshape(pub_old.shape)
    idx, vals = decode_blob(blob)
    return install_decoded(pub_old, idx, vals)
