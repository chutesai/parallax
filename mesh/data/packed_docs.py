"""Packed-document samples: ``cu_seqlens`` and the loss mask from in-band EOS.

The P3 / P4 corpora (``ops/data/longctx/prepare_longctx_pack.py``, README
"Packed layout contract") are flat little-endian uint32 streams with no
header in which EVERY ``seq_len`` slot is one packed sample: the slot starts
at a document boundary, holds whole EOS-terminated documents (only documents
``>= seq_len`` are cut into full-slot chunks plus a remainder head), and an
unfillable tail is padded with EOS tokens. The dynamic-shard loader reads
sample ``i`` as tokens ``[i*seq_len, i*seq_len + seq_len + 1)`` exactly as it
does for the 4k corpora (``inputs = chunk[:-1]``, ``targets = chunk[1:]``);
the ONLY additions under ``MESH_PACKED_DOCS=1`` are the two derived arrays
below, so that attention varlen (``mesh/model/attention.py``) and the GDN2
state reset (``mesh/model/gdn2.py``) see per-document segments and the pad
tail never contributes loss.

Derivation rule (the packer's ``ops/data/longctx/u32.py::cu_seqlens_from_eos``,
reproduced here because ``ops/`` is not part of the box deploy tree; parity is
pinned by tests/data/test_packed_docs.py):

    boundaries  = [0] + [p + 1 for every position p of an EOS in the INPUT row]
                  (+ [seq_len] when the row's last token is not EOS)
    segments    = consecutive boundary pairs; a chunk of a cut document has
                  no EOS inside and is ONE segment (a segment start needs no
                  leading EOS: the sample start is always a boundary)
    pad segment = a segment of length 1 whose token is EOS (a pad run of p
                  EOS tokens is p one-token segments; the rare
                  ``len(doc) mod seq_len == 1`` remainder head is one too)
    loss mask   = target position i is IGNORED when the input token at i is
                  a pad segment (its target is another pad or the next slot's
                  head) OR the input token at i + 1 is a pad segment (its
                  target IS a pad token). Every other target is kept, the
                  EOS -> next-document-first-token transition included (the
                  P1/P2 convention, README "Loss mask policy").

Kernel-facing ``cu_seqlens`` (``collapse_pad_runs``, default ON): a run of
consecutive pad segments is merged into ONE segment before it reaches the
model. Real tokens see exactly the same segments (a pad run is always the
slot tail after the last real document's EOS, and causal attention / the
recurrent state never flow backwards), the pad tokens are loss-masked
either way, and a 300-token EOS tail no longer costs 300 varlen segments
(300 kernel launches per MSA layer). ``MESH_PACKED_DOCS_COLLAPSE_PADS=0``
feeds the packer's per-token segments unchanged.

A micro-batch of B rows is flattened row-major (row r occupies
``[r*seq_len, (r+1)*seq_len)``) and the per-row boundaries are offset by
``r*seq_len``, the same layout ``mesh/data/streaming.py`` produces for the
composer's ``PackedBatchPrefetcher``. ``cu_seqlens`` is int32 (FA2 varlen /
GDN2 packed kernels), ``max_seqlen`` the longest segment.

Flag-off identity: nothing in this module runs unless the trainer resolved
``PackedDocsConfig.enabled``; ``DynamicShardSampler.get_batch`` is untouched.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Mapping, NamedTuple, Sequence

import numpy as np
import torch

__all__ = [
    "EOS_TOKEN_ID",
    "IGNORE_INDEX",
    "PackedBatch",
    "PackedDocsConfig",
    "cu_seqlens_from_eos",
    "pad_segment_mask",
    "loss_mask_from_segments",
    "collapse_pad_runs",
    "pack_rows",
    "row_starts_are_boundaries",
]

EOS_TOKEN_ID = 128001          # Llama-3 <|end_of_text|>, the P1/P2 in-band delimiter
IGNORE_INDEX = -100            # torch cross-entropy default ignore_index


@dataclass(frozen=True)
class PackedDocsConfig:
    """The resolved packed-document configuration (one object, read at run time
    instead of the environment)."""

    enabled: bool = False
    eos_id: int = EOS_TOKEN_ID
    ignore_index: int = IGNORE_INDEX
    mask_pads: bool = True         # MESH_PACKED_DOCS_PAD_LOSS=1 keeps pad targets in the loss (diagnostics only)
    collapse_pad_runs: bool = True # MESH_PACKED_DOCS_COLLAPSE_PADS=0 keeps every pad as its own segment

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None, *, flag: bool | None = None) -> "PackedDocsConfig":
        """``MESH_PACKED_DOCS=1`` (or the trainer's ``--packed-docs`` flag) turns
        the path on; ``MESH_PACKED_DOCS_EOS`` / ``MESH_PACKED_DOCS_IGNORE_INDEX``
        / ``MESH_PACKED_DOCS_PAD_LOSS`` refine it. Default OFF."""
        env = os.environ if env is None else env
        raw = str(env.get("MESH_PACKED_DOCS", "") or "").strip().lower()
        enabled = bool(flag) if flag is not None else raw in {"1", "true", "yes", "on"}
        if raw and raw not in {"0", "1", "true", "false", "yes", "no", "on", "off"}:
            raise ValueError(f"MESH_PACKED_DOCS={raw!r}: expected 0/1")
        if flag is None and raw in {"0", "false", "no", "off"}:
            enabled = False
        eos_raw = str(env.get("MESH_PACKED_DOCS_EOS", "") or "").strip()
        ignore_raw = str(env.get("MESH_PACKED_DOCS_IGNORE_INDEX", "") or "").strip()
        pad_loss_raw = str(env.get("MESH_PACKED_DOCS_PAD_LOSS", "") or "").strip()
        collapse_raw = str(env.get("MESH_PACKED_DOCS_COLLAPSE_PADS", "") or "").strip()
        try:
            eos_id = int(eos_raw) if eos_raw else EOS_TOKEN_ID
            ignore_index = int(ignore_raw) if ignore_raw else IGNORE_INDEX
        except ValueError as exc:
            raise ValueError(f"packed docs: malformed integer knob ({exc})") from exc
        if eos_id < 0:
            raise ValueError("MESH_PACKED_DOCS_EOS must be a non-negative token id")
        if ignore_index >= 0:
            raise ValueError("MESH_PACKED_DOCS_IGNORE_INDEX must be negative (a non-vocabulary id)")
        return cls(enabled=enabled, eos_id=eos_id, ignore_index=ignore_index,
                   mask_pads=pad_loss_raw not in {"1", "true", "yes", "on"},
                   collapse_pad_runs=collapse_raw not in {"0", "false", "no", "off"})

    def as_dict(self) -> dict:
        return {"enabled": self.enabled, "eos_id": self.eos_id, "ignore_index": self.ignore_index,
                "mask_pads": self.mask_pads, "collapse_pad_runs": self.collapse_pad_runs}


class PackedBatch(NamedTuple):
    """One packed micro-batch: the 4k tensors plus the derived segment data."""

    inputs: torch.Tensor          # (B, seq_len) int64, byte-identical to get_batch()
    targets: torch.Tensor         # (B, seq_len) int64, pad-tail targets = ignore_index
    cu_seqlens: torch.Tensor      # (n_segments + 1,) int32, flattened row-major
    max_seqlen: int
    n_docs: int                   # non-pad segments in the micro-batch
    n_pad_tokens: int             # pad tokens (1-token EOS segments)
    n_masked: int                 # ignored target positions


def cu_seqlens_from_eos(row: np.ndarray | Sequence[int], *, eos_id: int = EOS_TOKEN_ID) -> list[int]:
    """Boundaries of one INPUT row (``seq_len`` tokens): the packer's rule."""
    arr = np.asarray(row)
    if arr.ndim != 1:
        raise ValueError(f"cu_seqlens_from_eos expects a 1-D row, got shape {arr.shape}")
    cu = [0]
    cu.extend(int(i) + 1 for i in np.flatnonzero(arr == int(eos_id)))
    if cu[-1] != int(arr.shape[0]):
        cu.append(int(arr.shape[0]))
    return cu


def pad_segment_mask(row: np.ndarray, cu: Sequence[int], *, eos_id: int = EOS_TOKEN_ID) -> np.ndarray:
    """Boolean (seq_len,) mask of INPUT positions that are pad segments
    (segment length 1 and token == EOS)."""
    arr = np.asarray(row)
    mask = np.zeros(arr.shape[0], dtype=bool)
    for start, end in zip(cu[:-1], cu[1:]):
        if end - start == 1 and int(arr[start]) == int(eos_id):
            mask[start] = True
    return mask


def loss_mask_from_segments(row: np.ndarray, cu: Sequence[int], *, eos_id: int = EOS_TOKEN_ID) -> np.ndarray:
    """Boolean (seq_len,) mask of TARGET positions to ignore: the position's
    input token is a pad segment, or the next input token is (its target is a
    pad). See the module docstring."""
    pads = pad_segment_mask(row, cu, eos_id=eos_id)
    ignore = pads.copy()
    if pads.shape[0] > 1:
        ignore[:-1] |= pads[1:]
    return ignore


def collapse_pad_runs(cu: Sequence[int], pads: np.ndarray) -> list[int]:
    """``cu`` with every run of consecutive pad segments merged into one
    segment (kernel-facing boundaries; see the module docstring)."""
    out = [int(cu[0])]
    prev_pad = False
    for start, end in zip(cu[:-1], cu[1:]):
        is_pad = bool(pads[start])
        if is_pad and prev_pad:
            out[-1] = int(end)      # extend the running pad segment
        else:
            out.append(int(end))
        prev_pad = is_pad
    return out


def row_starts_are_boundaries(cu_seqlens: Sequence[int] | torch.Tensor, *, batch: int, seq_len: int) -> bool:
    """True when every row start ``r * seq_len`` is a boundary of the flattened
    ``cu_seqlens`` and it spans exactly ``batch * seq_len`` tokens (the packed
    layout the model paths rely on)."""
    cu = [int(v) for v in (cu_seqlens.tolist() if torch.is_tensor(cu_seqlens) else cu_seqlens)]
    if not cu or cu[0] != 0 or cu[-1] != int(batch) * int(seq_len):
        return False
    if any(b <= a for a, b in zip(cu, cu[1:])):
        return False
    present = set(cu)
    return all((r * int(seq_len)) in present for r in range(int(batch)))


def pack_rows(chunks: Sequence[np.ndarray], config: PackedDocsConfig) -> PackedBatch:
    """Build the packed micro-batch from ``seq_len + 1``-token chunks (one per
    row, the exact arrays ``DynamicShardSampler`` reads).

    ``inputs`` / ``targets`` are produced with the same two slices the 4k path
    uses (``chunk[:-1]`` / ``chunk[1:]``), then the pad-tail targets are
    replaced by ``config.ignore_index``."""
    if not chunks:
        raise ValueError("pack_rows needs at least one row")
    seq_len = int(np.asarray(chunks[0]).shape[0]) - 1
    if seq_len <= 0:
        raise ValueError("rows must carry seq_len + 1 tokens")
    batch = len(chunks)
    inputs = np.empty((batch, seq_len), dtype=np.int64)
    targets = np.empty((batch, seq_len), dtype=np.int64)
    bounds: list[int] = [0]
    max_seg = 0
    n_docs = 0
    n_pad = 0
    n_masked = 0
    for r, raw in enumerate(chunks):
        chunk = np.asarray(raw).astype(np.int64)
        if chunk.shape != (seq_len + 1,):
            raise ValueError(f"row {r}: expected {seq_len + 1} tokens, got shape {chunk.shape}")
        inputs[r] = chunk[:-1]
        targets[r] = chunk[1:]
        cu = cu_seqlens_from_eos(inputs[r], eos_id=config.eos_id)
        pads = pad_segment_mask(inputs[r], cu, eos_id=config.eos_id)
        for start, end in zip(cu[:-1], cu[1:]):
            if not pads[start]:
                n_docs += 1
            else:
                n_pad += 1
        if config.mask_pads:
            ignore = pads.copy()
            if seq_len > 1:
                ignore[:-1] |= pads[1:]
            if ignore.any():
                targets[r][ignore] = int(config.ignore_index)
                n_masked += int(ignore.sum())
        model_cu = collapse_pad_runs(cu, pads) if config.collapse_pad_runs else list(cu)
        max_seg = max([max_seg] + [b - a for a, b in zip(model_cu[:-1], model_cu[1:])])
        offset = r * seq_len
        bounds.extend(offset + b for b in model_cu[1:])
    cu_seqlens = torch.tensor(bounds, dtype=torch.int32)
    return PackedBatch(
        inputs=torch.from_numpy(inputs), targets=torch.from_numpy(targets),
        cu_seqlens=cu_seqlens, max_seqlen=int(max_seg), n_docs=int(n_docs),
        n_pad_tokens=int(n_pad), n_masked=int(n_masked),
    )


class DocmaskBatch(NamedTuple):
    """Flat samples with independent documents; boundaries exclude row ends."""
    inputs: torch.Tensor
    targets: torch.Tensor
    doc_start: torch.Tensor
    cu_seqlens: torch.Tensor
    n_docs: int
    n_boundaries: int
    n_masked: int
    gdn2: object


def docmask_rows(chunks: Sequence[np.ndarray], *, eos_id: int = EOS_TOKEN_ID,
                 ignore_index: int = IGNORE_INDEX) -> DocmaskBatch:
    from mesh.model.doc_context import doc_start_from_cu_seqlens, gdn2_metadata, loss_enabled
    if not chunks:
        raise ValueError("docmask requires at least one row")
    seq_len = len(chunks[0]) - 1
    if seq_len < 1 or any(len(chunk) != seq_len + 1 for chunk in chunks):
        raise ValueError("docmask rows must have equal positive sequence length")
    inputs = np.stack([np.asarray(chunk[:-1], dtype=np.int64) for chunk in chunks])
    targets = np.stack([np.asarray(chunk[1:], dtype=np.int64) for chunk in chunks])
    masked = (inputs == eos_id) if loss_enabled() else np.zeros_like(inputs, dtype=bool)
    targets[masked] = ignore_index
    bounds = [0]
    for row, tokens in enumerate(inputs):
        bounds.extend(row * seq_len + b for b in cu_seqlens_from_eos(tokens, eos_id=eos_id)[1:])
    cu = torch.tensor(bounds, dtype=torch.int32)
    return DocmaskBatch(torch.from_numpy(inputs), torch.from_numpy(targets),
        doc_start_from_cu_seqlens(bounds, batch=len(chunks), seq_len=seq_len),
        cu, len(bounds) - 1, len(bounds) - 1 - len(chunks), int(masked.sum()), gdn2_metadata(bounds))


def doc_start_from_inputs(inputs: torch.Tensor, *, eos_id: int = EOS_TOKEN_ID) -> torch.Tensor:
    """Fixed-shape device helper for training calibration forwards (no labels)."""
    if inputs.dim() != 2:
        raise ValueError("docmask inputs must be (B, S)")
    positions = torch.arange(inputs.shape[1], device=inputs.device, dtype=torch.int32)
    starts = torch.zeros_like(inputs, dtype=torch.int32)
    starts[:, 1:] = torch.where(inputs[:, :-1] == eos_id, positions[None, 1:], 0)
    return starts.cummax(dim=1).values
