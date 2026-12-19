"""Batched evidence encode: one compress/decompress/D2H for a whole owner group.

py-spy on the arm showed the evidence-prepare worker at ~86% duty, 62% inside
`prepare_local_evidence` -- per-artifact hq4 encode at ~80 artifacts/step:
a Triton compress, a PYTHON-FWHT decompress for error feedback, and two
synchronous `.cpu().numpy().tobytes()` D2H transfers, each per artifact, all
holding the GIL against the training thread. Batching N rows makes each of
those ONE call: per-block quantization is row-independent, so the per-artifact
wire frames are byte-identical to the single-row path (same packed nibbles,
same norms, same sha256).

This module only does math + framing; snapshot bookkeeping stays in the
bridge. Rows must share width/codec/block_size/rotation_seed/device -- the
caller asserts uniformity and falls back to the per-item path otherwise.
"""
from __future__ import annotations

import hashlib

import torch

from mesh.runtime.compression.hq4 import hq_compress, hq_decompress
from mesh.runtime.federated_relora_evidence import (
    _CODEC_IDS,
    _CODECS,
    _PAYLOAD_HEADER,
    _PAYLOAD_MAGIC,
    EncodedFederatedHeadEvidence,
    FederatedHeadEvidence,
    FederatedHeadEvidenceError,
    FederatedHeadEvidenceManifest,
)


def encode_federated_head_evidence_rows(
    rows: torch.Tensor,
    metas: list[dict],
    *,
    run_id: str,
    membership_epoch: int,
    composer_id: int,
    source_step: int,
    codec: str = "hq4",
    block_size: int = 512,
    rotation_seed: int = 0x485134,
    error_feedback_rows: torch.Tensor | None = None,
    semantics: str = "absolute",
    adapter_scaling: str = "classic",
) -> list[EncodedFederatedHeadEvidence]:
    if codec not in _CODECS:
        raise FederatedHeadEvidenceError(f"unsupported evidence codec {codec!r}")
    if rows.dim() != 2 or rows.shape[0] != len(metas) or rows.shape[0] < 1:
        raise FederatedHeadEvidenceError("evidence batch shape mismatch")
    count, width = rows.shape
    if width < 1 or not bool(torch.isfinite(rows.float()).all()):
        raise FederatedHeadEvidenceError(
            "factor evidence must be finite and non-empty"
        )
    if block_size < 1:
        raise FederatedHeadEvidenceError("factor block size must be positive")
    if codec in {"hq4", "i8"} and (
        block_size < 2
        or block_size & (block_size - 1)
        or width % block_size
    ):
        raise FederatedHeadEvidenceError(
            "block-quantized codecs need a power-of-two block size dividing "
            "the factor width"
        )
    corrected = rows.detach().float()
    if error_feedback_rows is not None:
        if error_feedback_rows.shape != rows.shape:
            raise FederatedHeadEvidenceError("factor error-feedback shape mismatch")
        ef = error_feedback_rows.to(device=rows.device, dtype=torch.float32)
        # gen fb15f008 audit (mirror of the single-row encoder): EF folded
        # in after the finite gate and never checked — the sticky-relay
        # hole. Reset only the POISONED rows' residuals; residuals are
        # best-effort quantization corrections, discardable by design.
        ef_finite = torch.isfinite(ef).all(dim=1)
        if not bool(ef_finite.all()):
            print(
                "relora_ef_reset_nonfinite="
                f'{{"rows": {int((~ef_finite).sum().item())}, '
                f'"batch": {int(ef.shape[0])}}}',
                flush=True,
            )
            ef = torch.where(ef_finite[:, None], ef, torch.zeros_like(ef))
        corrected = corrected + ef
    if codec == "bf16":
        reconstructed = corrected.to(torch.bfloat16)
        if not bool(torch.isfinite(reconstructed.float()).all()):
            # Same overflow window as the single-row encoder: fp32 values
            # in (bf16_max, fp32_max] round UP to inf past the pre-encode
            # finiteness check (Review ae65 r11 #1 / Review r12).
            raise FederatedHeadEvidenceError(
                "factor evidence overflowed to non-finite in bf16"
            )
        packed_rows = reconstructed.contiguous().view(torch.uint8).reshape(count, -1)
        norm_counts = 0
        packed_all = packed_rows.detach().to("cpu").numpy()
        norms_all = None
    elif codec == "i8":
        blocks = corrected.reshape(-1, block_size)
        scales = blocks.abs().amax(dim=1).clamp_min(1e-12) / 127.0
        quantized = (
            torch.round(blocks / scales[:, None]).clamp(-127, 127).to(torch.int8)
        )
        reconstructed = (
            (quantized.float() * scales[:, None])
            .reshape(count, width)
            .to(torch.bfloat16)
        )
        norm_counts = width // block_size
        packed_rows = quantized.view(torch.uint8).reshape(count, -1)
        packed_all = packed_rows.detach().to("cpu", torch.uint8).numpy()
        norms_all = (
            scales.reshape(count, -1).detach().to("cpu", torch.float32).numpy()
        )
    else:
        blocks = corrected.reshape(-1, block_size)
        compressed = hq_compress(
            blocks,
            block_size,
            device=rows.device,
            bits=4,
            rotation_seed=int(rotation_seed),
            rotation_mode="triton" if rows.is_cuda else "fwht",
            return_on_device=True,
        )
        packed = compressed["packed_indices"].contiguous()
        norms = compressed["norms"].float().contiguous()
        reconstructed = (
            hq_decompress(
                {
                    "packed_indices": packed,
                    "norms": norms,
                    "bits": 4,
                    "rotation_seed": int(rotation_seed),
                    "d_model": block_size,
                    "rotation_mode": "fwht",
                },
                rows.device,
            )
            .reshape(count, width)
            .to(torch.bfloat16)
        )
        blocks_per_row = width // block_size
        norm_counts = blocks_per_row
        packed_rows = packed.reshape(count, -1)
        # ONE device-to-host transfer for the whole group, not two per row.
        packed_all = packed_rows.detach().to("cpu", torch.uint8).numpy()
        norms_all = norms.reshape(count, -1).detach().to("cpu", torch.float32).numpy()
    # Codec-independent post-reconstruction gate, mirroring the single-row
    # encoder (Review ae65 r12 #1): a poisoned checksum-valid frame would be
    # masked owner-side and falsely burden the fold; refuse at the source.
    if not bool(torch.isfinite(reconstructed.float()).all()):
        raise FederatedHeadEvidenceError(
            f"factor evidence reconstruction is non-finite under {codec}"
        )
    wire_error = corrected - reconstructed.float()
    wire_error_norms = wire_error.norm(dim=1).detach().to("cpu")
    next_error_feedback = wire_error.to(torch.bfloat16)

    import time as _time

    batch_wall_ms = int(_time.time() * 1000)
    encoded: list[EncodedFederatedHeadEvidence] = []
    for i, meta in enumerate(metas):
        packed_bytes = packed_all[i].tobytes()
        norm_bytes = norms_all[i].tobytes() if norms_all is not None else b""
        payload = (
            _PAYLOAD_HEADER.pack(
                _PAYLOAD_MAGIC,
                1,
                _CODEC_IDS[codec],
                0,
                width,
                len(packed_bytes),
                norm_counts,
            )
            + packed_bytes
            + norm_bytes
        )
        manifest = FederatedHeadEvidenceManifest(
            run_id=run_id,
            membership_epoch=int(membership_epoch),
            key=meta["key"],
            composer_id=int(composer_id),
            base_version=int(meta["base_version"]),
            snapshot_sequence=int(meta["snapshot_sequence"]),
            source_step=int(source_step),
            assignment_count=int(meta["assignment_count"]),
            total_assignment_count=int(meta["total_assignment_count"]),
            factor_width=width,
            codec=codec,
            block_size=int(block_size),
            rotation_seed=int(rotation_seed),
            payload_bytes=len(payload),
            payload_sha256=hashlib.sha256(payload).hexdigest(),
            semantics=semantics,
            adapter_scaling=adapter_scaling,
            anchor_sequence=int(meta.get("anchor_sequence", -1)),
            anchor_epoch=int(meta.get("anchor_epoch", -1)),
            # box rows (WP11): the leader's row on behalf of its box
            participants=tuple(int(p) for p in meta.get("participants", ())),
            participant_counts=tuple(
                int(c) for c in meta.get("participant_counts", ())
            ),
            base_checksum=str(meta.get("base_checksum", "")),
            fold_policy_version=int(meta.get("fold_policy_version", 0)),
            fold_window_index=int(meta.get("fold_window_index", -1)),
            fleet_capture_tokens=int(meta.get("fleet_capture_tokens", 0)),
            fold_window_tokens=int(meta.get("fold_window_tokens", 0)),
            fold_window_origin=int(meta.get("fold_window_origin", 0)),
            anchor_reset=(
                bool(meta.get("anchor_reset", False))
                and semantics == "absolute"
            ),
            reset_generation=(
                int(meta.get("reset_generation", -1))
                if (
                    bool(meta.get("anchor_reset", False))
                    and semantics == "absolute"
                )
                else -1
            ),
            # One stamp per batch build: sender-side encode time, the fleet
            # clock's transport-delay-immune signal.
            source_wall_ms=batch_wall_ms,
        )
        encoded.append(
            EncodedFederatedHeadEvidence(
                artifact=FederatedHeadEvidence(manifest=manifest, payload=payload),
                reconstructed=reconstructed[i],
                next_error_feedback=next_error_feedback[i],
                wire_error_norm=float(wire_error_norms[i]),
            )
        )
    return encoded
