"""Durable authoritative state frames for one federated ReLoRA expert.

The generic asynchronous transport moves opaque artifacts. This module defines
the expert payload inside those artifacts: one adaptive ternary patch or dense
keyframe, quantizer alphas, optional canonical carry factors, and the scale
version needed to install them as one atomic state transition.
"""

from __future__ import annotations

import hashlib
import math
import struct
from dataclasses import dataclass

import torch

from mesh.runtime.ternary_patch_codec import (
    TensorTernaryPatch,
    decode_ternary_patch_tensors,
    deserialize_ternary_patch_tensors,
    encode_ternary_patch_tensors,
    serialize_ternary_patch_tensors,
    row_scale_offsets,
)


# FRS2 (2026-08-23): version 2 admits the -2 refusal sentinel in
# contribution_sequences (-2 = owner explicitly refused this composer's row;
# -1 = not part of this fold; >= 0 = consumed at that sequence). FRS1
# decoders reject any negative value below -1, so shipping -2 inside a v1
# frame made the producer's own peers reject the artifact (Review review 3,
# #6). The magic/version bump turns a mixed-binary fleet into a loud codec
# mismatch at the gate instead of a mid-decode raise. Deploys are
# generation-fenced (whole-fleet binary swaps only), so no rolling
# compatibility shim is provided by design.
_MAGIC = b"FRS2"
_VERSION = 2
_KIND_PATCH = 0
_KIND_KEYFRAME = 1
_KINDS = {"patch": _KIND_PATCH, "keyframe": _KIND_KEYFRAME}
_IDS_TO_KIND = {value: key for key, value in _KINDS.items()}
_HEADER = struct.Struct("<4sBBHQQQQq")
_STATE_HEADER = struct.Struct("<QQq")
_ROW_LAYOUT = struct.Struct("<IIIII")  # version, up rows, down rows, up offset, down offset


def _layout_bytes(rows):
    if rows is None:
        return b""
    offsets = row_scale_offsets(rows)
    return _ROW_LAYOUT.pack(1, *rows, *offsets[:2])
_FLAG_RESTART_AFTER_APPLY = 0x1
# Flag 0x2 (2026-08-29, join pack v2 / B4): HONEST version-0 dense keyframe
# for a never-folded expert. The outer artifact manifest has always permitted
# base=-1,new=0, but this inner encoder rejected new_version <= 0, so a v0
# expert could not be keyframed at all (the review arch-review hard blocker) --
# and "fixing" it by relabeling the state version 1 would desynchronize the
# fleet's version fencing. The semantic version stays 0; only the ternary
# patch CONTAINER (whose version fields for keyframes are already synthetic:
# encode passes base=0 while the frame claims base=-1) carries new_version+1
# to satisfy its own positivity constraint, and this flag records that offset
# explicitly. Pre-flag decoders reject any frame carrying it loudly at the
# header gate ("unsupported ... frame version") rather than mid-decode;
# frames without a v0 keyframe are byte-identical to pre-flag FRS2, so the
# generation-fenced deploy story is unchanged.
_FLAG_BOOTSTRAP_KEYFRAME = 0x2
_KNOWN_FLAGS = _FLAG_RESTART_AFTER_APPLY | _FLAG_BOOTSTRAP_KEYFRAME


class FederatedExpertStateError(ValueError):
    """Raised when a federated expert-state frame is malformed."""


@dataclass(frozen=True)
class EncodedFederatedExpertState:
    payload: bytes
    state_checksum: str
    patch_mode: str
    flip_count: int


@dataclass(frozen=True)
class DecodedFederatedExpertState:
    codes: torch.Tensor
    alphas: torch.Tensor
    carry: torch.Tensor
    scale_version: int
    base_version: int
    new_version: int
    kind: str
    state_checksum: str
    contribution_sequences: torch.Tensor
    # FRS2 flag bit 0x1 (2026-08-23): the owner's fold that produced this
    # artifact crossed a ReLoRA periodic-restart boundary. Every receiver
    # executes the coordinated head restart AFTER installing the new base --
    # the artifact install is the fleet-wide synchronization point the async
    # lane otherwise lacks (the sync driver restarts inside its lockstep
    # fold; async folds are per-key and staggered, so an uncoordinated
    # restart forks the adapters).
    restart_after_apply: bool = False
    scale_rows: tuple[int, int] | None = None


def _canonical_codes(codes: torch.Tensor, *, device: torch.device) -> torch.Tensor:
    result = codes.detach().to(device=device, dtype=torch.int8).contiguous().reshape(-1)
    if result.numel():
        lo = int(result.min().item())
        hi = int(result.max().item())
        if lo < -1 or hi > 1:
            raise FederatedExpertStateError(
                "federated expert codes must contain only -1, 0, or 1"
            )
    return result


def _canonical_alphas(alphas: torch.Tensor, scale_rows=None) -> torch.Tensor:
    result = alphas.detach().to(device="cpu", dtype=torch.float16 if scale_rows else torch.float32).contiguous().reshape(-1)
    if scale_rows is not None and result.numel() != row_scale_offsets(scale_rows)[-1]:
        raise FederatedExpertStateError("row-scale projection lengths mismatch")
    if result.numel() == 0 or not bool(torch.isfinite(result).all()):
        raise FederatedExpertStateError(
            "federated expert alphas must be finite and non-empty"
        )
    if bool((result <= 0).any()):
        raise FederatedExpertStateError("federated expert alphas must be positive")
    return result


def _canonical_carry(carry: torch.Tensor | None) -> torch.Tensor:
    if carry is None:
        return torch.empty(0, dtype=torch.bfloat16)
    result = carry.detach().to(
        device="cpu",
        dtype=torch.bfloat16,
    ).contiguous().reshape(-1)
    if result.numel() and not bool(torch.isfinite(result.float()).all()):
        raise FederatedExpertStateError("federated expert carry must be finite")
    return result


def _canonical_contribution_sequences(
    contribution_sequences: torch.Tensor | None,
) -> torch.Tensor:
    if contribution_sequences is None:
        return torch.empty(0, dtype=torch.int64)
    result = contribution_sequences.detach().to(
        device="cpu",
        dtype=torch.int64,
    ).contiguous().reshape(-1)
    # -1: composer absent from this fold (its last anchor is unchanged).
    # -2: the owner REFUSED this composer's delta row (reference desync) and
    #     it must resync with an absolute. Added 2026-08-23 so the sender can
    #     tell a pending, re-anchorable upload from a refused one -- without
    #     the signal, sender-side re-anchor retention would wedge a refused
    #     composer, and without retention every base advance forced a bf16
    #     absolute (91.6% of evidence bytes). Every consumer guards `>= 0`.
    if result.numel() and bool((result < -2).any()):
        raise FederatedExpertStateError(
            "contribution sequence ids must be non-negative, -1, or -2"
        )
    return result


def _tensor_bytes(tensor: torch.Tensor) -> bytes:
    return tensor.contiguous().view(torch.uint8).numpy().tobytes()


def _tensor_view(tensor: torch.Tensor) -> memoryview:
    return memoryview(tensor.contiguous().view(torch.uint8).numpy())


def federated_expert_state_checksum(
    codes: torch.Tensor,
    alphas: torch.Tensor,
    carry: torch.Tensor | None,
    *,
    scale_version: int,
    scale_rows: tuple[int, int] | None = None,
) -> str:
    """Hash all state that changes the authoritative expert function."""

    if scale_version < 0:
        raise FederatedExpertStateError("scale version must be non-negative")
    canonical_codes = _canonical_codes(codes, device=torch.device("cpu"))
    canonical_alphas = _canonical_alphas(alphas, scale_rows)
    canonical_carry = _canonical_carry(carry)
    digest = hashlib.sha256()
    if scale_rows is not None:
        digest.update(b"FRS3" + _layout_bytes(scale_rows))
    digest.update(
        _STATE_HEADER.pack(
            canonical_codes.numel(),
            canonical_alphas.numel(),
            int(scale_version),
        )
    )
    digest.update(struct.pack("<Q", canonical_carry.numel()))
    digest.update(_tensor_view(canonical_codes))
    digest.update(_tensor_view(canonical_alphas))
    digest.update(_tensor_view(canonical_carry))
    return digest.hexdigest()


@torch.no_grad()
def encode_federated_expert_state(
    old_codes: torch.Tensor,
    new_codes: torch.Tensor,
    alphas: torch.Tensor,
    carry: torch.Tensor | None,
    *,
    kind: str,
    base_version: int,
    new_version: int,
    scale_version: int,
    patch_mode: str = "auto",
    contribution_sequences: torch.Tensor | None = None,
    restart_after_apply: bool = False,
    scale_rows: tuple[int, int] | None = None,
) -> EncodedFederatedExpertState:
    """Encode one immutable expert state transition for background transport."""

    if kind not in _KINDS:
        raise FederatedExpertStateError(f"unsupported expert state kind {kind!r}")
    # A dense keyframe may honestly claim version 0 (a never-folded expert's
    # bootstrap state, flag 0x2); every other transition must advance to a
    # positive version exactly as before.
    bootstrap_keyframe = kind == "keyframe" and new_version == 0
    if new_version <= 0 and not bootstrap_keyframe:
        raise FederatedExpertStateError("new expert state version must be positive")
    if kind == "patch" and (base_version < 0 or new_version <= base_version):
        raise FederatedExpertStateError("patch versions must advance from a valid base")
    if kind == "keyframe" and base_version != -1:
        raise FederatedExpertStateError("keyframes must use base version -1")
    if scale_version < 0:
        raise FederatedExpertStateError("scale version must be non-negative")

    target_device = new_codes.device
    new = _canonical_codes(new_codes, device=target_device)
    if kind == "patch":
        old = _canonical_codes(old_codes, device=target_device)
        if old.shape != new.shape:
            raise FederatedExpertStateError(
                "old and new expert code tensors must have identical shapes"
            )
        patch = encode_ternary_patch_tensors(
            old,
            new,
            base_version=base_version,
            new_version=new_version,
            mode=patch_mode,
        )
    else:
        old = torch.zeros_like(new)
        patch = encode_ternary_patch_tensors(
            old,
            new,
            base_version=0,
            # Container versions are transport-internal for keyframes (the
            # frame claims base -1 either way); the +1 offset keeps a v0
            # bootstrap keyframe inside the container's new > base >= 0
            # constraint without relabeling the semantic version.
            new_version=new_version + 1 if bootstrap_keyframe else new_version,
            mode="base243",
        )

    canonical_alphas = _canonical_alphas(alphas, scale_rows)
    canonical_carry = _canonical_carry(carry)
    canonical_sequences = _canonical_contribution_sequences(
        contribution_sequences
    )
    patch_frame = serialize_ternary_patch_tensors(patch)
    alpha_bytes = _tensor_bytes(canonical_alphas)
    carry_bytes = _tensor_bytes(canonical_carry)
    sequence_bytes = _tensor_bytes(canonical_sequences)
    header = _HEADER.pack(
        b"FRS3" if scale_rows else _MAGIC,
        3 if scale_rows else _VERSION,
        _KINDS[kind],
        (_FLAG_RESTART_AFTER_APPLY if restart_after_apply else 0)
        | (_FLAG_BOOTSTRAP_KEYFRAME if bootstrap_keyframe else 0),
        len(patch_frame),
        canonical_alphas.numel(),
        canonical_carry.numel(),
        canonical_sequences.numel(),
        int(scale_version),
    )
    payload = header + _layout_bytes(scale_rows) + patch_frame + alpha_bytes + carry_bytes + sequence_bytes
    checksum = federated_expert_state_checksum(
        new,
        canonical_alphas,
        canonical_carry,
        scale_version=scale_version,
        scale_rows=scale_rows,
    )
    return EncodedFederatedExpertState(
        payload=payload,
        state_checksum=checksum,
        patch_mode=patch.mode,
        flip_count=patch.flip_count,
    )


def _decode_float_payload(
    payload: bytes,
    *,
    dtype: torch.dtype,
    count: int,
) -> torch.Tensor:
    if count < 0:
        raise FederatedExpertStateError("negative tensor element count")
    element_size = torch.empty((), dtype=dtype).element_size()
    if len(payload) != count * element_size:
        raise FederatedExpertStateError("expert-state tensor byte length mismatch")
    if not payload:
        return torch.empty(0, dtype=dtype)
    storage_dtype = torch.uint16 if dtype == torch.bfloat16 else dtype
    tensor = torch.frombuffer(bytearray(payload), dtype=storage_dtype).clone()
    return tensor.view(dtype) if dtype == torch.bfloat16 else tensor


@torch.no_grad()
def decode_federated_expert_state(
    payload: bytes,
    old_codes: torch.Tensor,
    *,
    expected_kind: str,
    expected_base_version: int,
    expected_new_version: int,
    expected_state_checksum: str,
    expected_alpha_count: int | None = None,
    expected_carry_count: int | None = None,
    expected_contributor_count: int | None = None,
    device: torch.device | str | None = None,
    expected_scale_rows: tuple[int, int] | None = None,
) -> DecodedFederatedExpertState:
    """Decode and verify a complete expert state before GPU preparation."""

    raw = bytes(payload)
    if len(raw) < _HEADER.size:
        raise FederatedExpertStateError("truncated federated expert-state frame")
    (
        magic,
        version,
        kind_id,
        flags,
        patch_bytes,
        alpha_count,
        carry_count,
        contribution_count,
        scale_version,
    ) = _HEADER.unpack_from(raw)
    if (magic, version) not in {(_MAGIC, _VERSION), (b"FRS3", 3)} or (flags & ~_KNOWN_FLAGS) != 0:
        raise FederatedExpertStateError(
            "unsupported federated expert-state frame version"
        )
    restart_after_apply = bool(flags & _FLAG_RESTART_AFTER_APPLY)
    bootstrap_keyframe = bool(flags & _FLAG_BOOTSTRAP_KEYFRAME)
    if kind_id not in _IDS_TO_KIND:
        raise FederatedExpertStateError("unknown federated expert-state kind")
    kind = _IDS_TO_KIND[kind_id]
    if kind != expected_kind or kind not in _KINDS:
        raise FederatedExpertStateError("expert-state artifact kind mismatch")
    if bootstrap_keyframe and (kind != "keyframe" or expected_new_version != 0):
        # The flag is exclusively the v0-bootstrap marker; on any other frame
        # it is either corruption or a version-relabeling attempt.
        raise FederatedExpertStateError(
            "bootstrap flag is only valid on a version-0 keyframe"
        )
    if not bootstrap_keyframe and expected_new_version <= 0:
        # A v0 claim without the explicit flag must never decode: the inner
        # container always carries a positive version, so silently comparing
        # would accept a mislabeled frame exactly once.
        raise FederatedExpertStateError(
            "version-0 expert state requires the bootstrap keyframe flag"
        )
    if expected_alpha_count is not None and alpha_count != expected_alpha_count:
        raise FederatedExpertStateError("expert-state alpha count mismatch")
    if expected_carry_count is not None and carry_count != expected_carry_count:
        raise FederatedExpertStateError("expert-state carry count mismatch")
    if (
        expected_contributor_count is not None
        and contribution_count != expected_contributor_count
    ):
        raise FederatedExpertStateError("expert-state contributor count mismatch")
    scale_rows = None
    layout_size = _ROW_LAYOUT.size if version == 3 else 0
    if layout_size:
        if len(raw) < _HEADER.size + layout_size:
            raise FederatedExpertStateError("truncated row-scale layout")
        fmt, up, down, up_offset, down_offset = _ROW_LAYOUT.unpack_from(raw, _HEADER.size)
        if fmt != 1 or up <= 0 or down <= 0 or (up_offset, down_offset) != (0, up) or up + down != alpha_count:
            raise FederatedExpertStateError("invalid row-scale projection layout")
        scale_rows = (up, down)
    if expected_scale_rows is not None and scale_rows != expected_scale_rows:
        raise FederatedExpertStateError("expert-state scale layout mismatch")
    alpha_bytes = int(alpha_count) * (2 if scale_rows else 4)
    carry_bytes = int(carry_count) * 2
    sequence_bytes = int(contribution_count) * 8
    expected_size = (
        _HEADER.size
        + layout_size
        + int(patch_bytes)
        + alpha_bytes
        + carry_bytes
        + sequence_bytes
    )
    if (
        patch_bytes < 0
        or alpha_count < 1
        or carry_count < 0
        or contribution_count < 0
        or expected_size != len(raw)
    ):
        raise FederatedExpertStateError("federated expert-state frame length mismatch")

    offset = _HEADER.size + layout_size
    patch_frame = raw[offset : offset + patch_bytes]
    offset += patch_bytes
    alphas = _decode_float_payload(
        raw[offset : offset + alpha_bytes],
        dtype=torch.float16 if scale_rows else torch.float32,
        count=int(alpha_count),
    )
    offset += alpha_bytes
    carry = _decode_float_payload(
        raw[offset : offset + carry_bytes],
        dtype=torch.bfloat16,
        count=int(carry_count),
    )
    offset += carry_bytes
    contribution_sequences = (
        torch.frombuffer(
            bytearray(raw[offset:]),
            dtype=torch.int64,
        ).clone()
        if sequence_bytes
        else torch.empty(0, dtype=torch.int64)
    )
    # -2 is the explicit owner-refusal sentinel (see _canonical_contribution_sequences).
    if contribution_sequences.numel() and bool((contribution_sequences < -2).any()):
        raise FederatedExpertStateError("decoded contribution sequence is invalid")
    target = old_codes.device if device is None else torch.device(device)
    patch: TensorTernaryPatch = deserialize_ternary_patch_tensors(
        patch_frame,
        device=target,
    )
    # Bootstrap keyframes carry semantic version + 1 in the patch CONTAINER
    # only (see _FLAG_BOOTSTRAP_KEYFRAME); the frame's semantic version is
    # still the caller's expected_new_version.
    expected_container_version = (
        expected_new_version + 1 if bootstrap_keyframe else expected_new_version
    )
    if patch.new_version != expected_container_version:
        raise FederatedExpertStateError("expert-state target version mismatch")
    if kind == "patch":
        if patch.base_version != expected_base_version:
            raise FederatedExpertStateError("expert-state base version mismatch")
        base = _canonical_codes(old_codes, device=target)
        codes = decode_ternary_patch_tensors(
            base,
            patch,
            expected_base_version=expected_base_version,
        )
        base_version = expected_base_version
    else:
        if expected_base_version != -1:
            raise FederatedExpertStateError("keyframe expected base version must be -1")
        base = torch.zeros(patch.numel, dtype=torch.int8, device=target)
        codes = decode_ternary_patch_tensors(
            base,
            patch,
            expected_base_version=0,
        )
        base_version = -1

    observed_checksum = federated_expert_state_checksum(
        codes,
        alphas,
        carry,
        scale_version=int(scale_version),
        scale_rows=scale_rows,
    )
    if not expected_state_checksum or observed_checksum != expected_state_checksum:
        raise FederatedExpertStateError("expert-state content checksum mismatch")
    if not bool(torch.isfinite(alphas).all()) or bool((alphas <= 0).any()):
        raise FederatedExpertStateError("decoded expert alphas are invalid")
    if carry.numel() and not bool(torch.isfinite(carry.float()).all()):
        raise FederatedExpertStateError("decoded expert carry is invalid")
    return DecodedFederatedExpertState(
        codes=codes,
        alphas=alphas.to(target),
        carry=carry.to(target),
        scale_version=int(scale_version),
        base_version=base_version,
        new_version=int(expected_new_version),
        kind=kind,
        state_checksum=observed_checksum,
        contribution_sequences=contribution_sequences,
        restart_after_apply=restart_after_apply,
        scale_rows=scale_rows,
    )


def estimated_federated_expert_state_bytes(
    *,
    code_numel: int,
    flip_fraction: float,
    alpha_count: int,
    carry_count: int,
    contributor_count: int = 0,
    scale_rows: tuple[int, int] | None = None,
) -> int:
    """Conservative payload estimate for token-bucket admission planning.
    Row-scale (FRS3) frames carry fp16 scales behind a fixed layout."""

    if (
        code_numel < 0
        or alpha_count < 1
        or carry_count < 0
        or contributor_count < 0
    ):
        raise ValueError("expert-state dimensions must be non-negative")
    if not 0.0 <= flip_fraction <= 1.0 or not math.isfinite(flip_fraction):
        raise ValueError("flip fraction must be finite and in [0, 1]")
    flips = int(math.ceil(code_numel * flip_fraction))
    max_gap_bytes = max(1, (max(1, code_numel).bit_length() + 6) // 7)
    sparse = flips * max_gap_bytes + (flips + 7) // 8
    dense = (code_numel + 4) // 5
    patch_payload = min(sparse, dense)
    return (
        _HEADER.size
        + (_ROW_LAYOUT.size if scale_rows else 0)
        + patch_payload
        + alpha_count * (2 if scale_rows else 4)
        + carry_count * 2
        + contributor_count * 8
        + 128
    )
