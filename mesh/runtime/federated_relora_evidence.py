"""Immutable worker-to-owner evidence frames for persistent LTE heads."""

from __future__ import annotations

import hashlib
import json
import os
import struct
import threading
import time
from dataclasses import asdict, dataclass
from typing import Mapping

import torch

from mesh.runtime.async_expert_state import ExpertStateKey
from mesh.runtime.compression.hq4 import hq_compress, hq_decompress


_MAGIC = b"FHE1\0"
# Frames whose manifests carry delta/pre-reduced semantics use a distinct
# magic so a mixed-version fleet fails LOUDLY ("unsupported evidence frame")
# instead of silently folding a delta payload as an absolute head snapshot.
_MAGIC_V2 = b"FHE2\0"
_FRAME_HEADER = struct.Struct("<5sI")
_PAYLOAD_MAGIC = b"FHP1"
_PAYLOAD_HEADER = struct.Struct("<4sBBHQQQ")
_CODECS = frozenset({"bf16", "hq4", "i8"})
_CODEC_IDS = {"bf16": 0, "hq4": 1, "i8": 2}
_ID_CODECS = {value: key for key, value in _CODEC_IDS.items()}
_SEMANTICS = frozenset({"absolute", "delta", "delta_prereduced"})


def _serialize_once_enabled() -> bool:
    """WS-B F3: cache each artifact's wire frame at construction.

    `wire_bytes` is consulted 3-5x per artifact along the publish path
    (enqueue, bucket reserve, queue accounting, batch construction) and each
    access re-ran the full JSON+concat serialization while holding the GIL.
    Frames are immutable -- the payload sha256 is fixed in ``__post_init__``
    -- so one build at construction is byte-identical to every rebuild.

    Default OFF: with the flag unset behavior is byte-identical to the
    uncached path (every ``to_bytes()`` call re-serializes, no cache
    attribute exists, and queue accounting is unchanged).
    """
    return os.environ.get("MESH_EVIDENCE_SERIALIZE_ONCE", "0") == "1"


class FederatedHeadEvidenceError(ValueError):
    """Raised when an LTE evidence artifact is malformed or stale."""


@dataclass(frozen=True)
class FederatedHeadEvidenceManifest:
    run_id: str
    membership_epoch: int
    key: ExpertStateKey
    composer_id: int
    base_version: int
    snapshot_sequence: int
    source_step: int
    assignment_count: int
    total_assignment_count: int
    factor_width: int
    codec: str
    block_size: int
    rotation_seed: int
    payload_bytes: int
    payload_sha256: str
    # Wire semantics of the factor row. "absolute": the historical persistent
    # head snapshot, consumed via owner-side anchor subtraction. "delta": the
    # row is (snapshot - last consumed reference); the owner reconstructs the
    # absolute by adding its stored anchor for this composer, so lossy codecs
    # put their error on the (small) delta instead of the absolute head.
    # "delta_prereduced": a node-level mean of member deltas in matrix space,
    # re-factored to rank r; consumed without anchor subtraction.
    semantics: str = "absolute"
    # The adapter product scaling the sender trained under ("classic" =
    # alpha/rank, "rslora" = alpha/sqrt(rank); FederatedReLoRAConfig.adapter_scaling).
    # The owner folds scale x B A, so a row trained under the other scaling is
    # foreign evidence and is dropped at the inbox (evidence_scaling_mismatch_drops).
    # Omitted from the wire when classic so every existing frame is byte-identical.
    adapter_scaling: str = "classic"
    # For "delta": the snapshot sequence the sender's reference corresponds
    # to. The owner accepts the row only when this equals the sequence it
    # last consumed from that composer -- a mismatch means reference desync
    # (e.g. a restart) and the row is dropped; the sender self-heals by
    # shipping a lossless absolute row next capture.
    anchor_sequence: int = -1
    # anchor_sequence == -2 marks a GENESIS-anchored delta: the reference is
    # the deterministic fresh head (CPU-seeded, bit-identical everywhere)
    # and the OWNER synthesizes the anchor from (seed, composer, layer,
    # expert, anchor_epoch) instead of a stored row -- so genesis never
    # crosses the wire. anchor_epoch carries the epoch that seeded it.
    anchor_epoch: int = -1
    retiring_epoch: int = -1  # identified final capture for a restart drain
    # The sender's factor-wire reference row (base64 of the packed bf16 row)
    # riding an identified final: a replacement owner stages it as the
    # composer's subtraction anchor, so a resumed drain never re-folds work
    # the dead owner already consumed. Empty on every ordinary row.
    retiring_anchor: str = ""
    # Identity of that reference: the sequence the sender's reference was
    # advanced to (-2 = genesis). A resumed owner installs the row only when
    # it equals the recorded ledger entry.
    retiring_anchor_sequence: int = -1
    participants: tuple[int, ...] = ()
    participant_sequences: tuple[int, ...] = ()
    participant_counts: tuple[int, ...] = ()
    # For "delta_prereduced": each participant's reference generation (the
    # sequence its delta was taken against), validated per member at the fold.
    participant_anchor_sequences: tuple[int, ...] = ()
    # Full-state checksum of the BASE this evidence was computed against
    # (federated_expert_state_checksum of the sender's bank row). The owner
    # admits evidence only when this matches its authoritative state:
    # base_version alone cannot see a right-version wrong-content bank (a
    # legacy resume reverts banks without touching versions), and folding
    # adapters trained on a wrong base bakes the error into the master.
    # Empty means the sender predates this field.
    base_checksum: str = ""
    # The sender's head restarted its anchor generation (wrong-base adapter
    # reset after repair): the owner must ZERO its stored per-composer
    # factor anchor before consuming this absolute row -- subtracting the
    # pre-reset anchor from a fresh head UNDOES learning already folded
    # into the base. Only legal on absolute rows (a reset also invalidates
    # the delta-wire reference, forcing absolute).
    anchor_reset: bool = False
    # Head-write generation the reset marker belongs to. The owner zeroes
    # a composer's slot at most ONCE per generation: duplicate markers
    # (lost ACK, sender TTL expiry regeneration) consume as plain
    # absolutes instead of re-zeroing an already-healed slot. Required
    # (>= 0) whenever anchor_reset is set; -1 otherwise.
    reset_generation: int = -1
    # Sender wall-clock at ENCODE, milliseconds. The skew governor's fleet
    # clock gates freshness on THIS stamp, never on local arrival time:
    # arrival-time freshness turned transport/queue backlog into "peer is
    # 65+ steps behind" and phantom-braked healthy fleets (atlas-f live
    # profiling, 2026-08-09). 0 = pre-field sender (legacy arrival
    # semantics).
    source_wall_ms: int = 0
    fold_policy_version: int = 0
    fold_window_index: int = -1
    fleet_capture_tokens: int = 0
    fold_window_tokens: int = 0
    fold_window_origin: int = 0

    def __post_init__(self) -> None:
        if self.fold_window_index >= 0:
            if (self.fold_window_tokens <= 0 or self.fleet_capture_tokens < self.fold_window_origin
                    or (self.fleet_capture_tokens - self.fold_window_origin) // self.fold_window_tokens != self.fold_window_index):
                raise FederatedHeadEvidenceError("invalid fleet fold window stamp")
        for field_name in (
            "participants",
            "participant_sequences",
            "participant_counts",
            "participant_anchor_sequences",
        ):
            object.__setattr__(
                self,
                field_name,
                tuple(int(value) for value in getattr(self, field_name)),
            )
        if self.adapter_scaling not in ("classic", "rslora"):
            raise FederatedHeadEvidenceError(
                f"unsupported evidence adapter scaling {self.adapter_scaling!r}"
            )
        if self.semantics not in _SEMANTICS:
            raise FederatedHeadEvidenceError(
                f"unsupported evidence semantics {self.semantics!r}"
            )
        if self.anchor_sequence < -2:
            raise FederatedHeadEvidenceError("evidence anchor sequence is invalid")
        if self.anchor_sequence == -2 and (
            self.semantics != "delta" or self.anchor_epoch < 0
        ):
            raise FederatedHeadEvidenceError(
                "genesis anchoring requires delta semantics and a seed epoch"
            )
        if self.semantics == "delta" and self.anchor_sequence < 0 and (
            self.anchor_sequence != -2
        ):
            raise FederatedHeadEvidenceError(
                "delta evidence must name the reference sequence it was taken "
                "against"
            )
        if self.semantics == "absolute" and self.anchor_sequence != -1:
            raise FederatedHeadEvidenceError(
                "absolute evidence must not carry delta reference metadata"
            )
        if self.semantics == "delta_prereduced":
            if not self.participants:
                raise FederatedHeadEvidenceError(
                    "pre-reduced evidence must list its participants"
                )
            if len(set(self.participants)) != len(self.participants):
                raise FederatedHeadEvidenceError(
                    "pre-reduced evidence participants must be unique"
                )
            if (
                len(self.participant_sequences) != len(self.participants)
                or len(self.participant_counts) != len(self.participants)
                or len(self.participant_anchor_sequences)
                != len(self.participants)
            ):
                raise FederatedHeadEvidenceError(
                    "pre-reduced participant metadata lengths must match"
                )
            if self.composer_id not in self.participants:
                raise FederatedHeadEvidenceError(
                    "pre-reduced evidence must be slotted on a participant"
                )
            if (
                any(seq < 0 for seq in self.participant_sequences)
                or any(count < 0 for count in self.participant_counts)
                or any(seq < -2 or seq == -1 for seq in self.participant_anchor_sequences)
            ):
                raise FederatedHeadEvidenceError(
                    "pre-reduced participant metadata must be non-negative"
                )
        elif self.participant_sequences or self.participant_anchor_sequences:
            raise FederatedHeadEvidenceError(
                "participant sequences are only valid on pre-reduced evidence"
            )
        elif self.participants or self.participant_counts:
            # BOX ROW (WP11, adapter box sync): a flat absolute/delta row the
            # box's leader ships on behalf of the ranks holding a bit-identical
            # head. `participants` are the box's composer ids (the slot
            # composer among them), `participant_counts` their window token
            # counts; assignment_count / total_assignment_count are the box
            # sums. The owner counts every participant for quorum and owner
            # coverage and weights the row by their multiplicity / counts;
            # only the slot composer's sequence is acked (the others shipped
            # nothing). No participant sequences: nothing to validate per
            # member -- the row IS the leader's row.
            if not self.participants:
                raise FederatedHeadEvidenceError(
                    "box-row participant counts need their participants"
                )
            if len(set(self.participants)) != len(self.participants):
                raise FederatedHeadEvidenceError(
                    "box-row participants must be unique"
                )
            if self.composer_id not in self.participants:
                raise FederatedHeadEvidenceError(
                    "box-row evidence must be slotted on a participant"
                )
            if self.participant_counts and len(self.participant_counts) != len(
                self.participants
            ):
                raise FederatedHeadEvidenceError(
                    "box-row participant metadata lengths must match"
                )
            if any(count < 0 for count in self.participant_counts):
                raise FederatedHeadEvidenceError(
                    "box-row participant counts must be non-negative"
            )
        if not self.run_id:
            raise FederatedHeadEvidenceError("evidence run id must be non-empty")
        if self.membership_epoch < 0 or self.composer_id < 0:
            raise FederatedHeadEvidenceError(
                "evidence membership and composer ids must be non-negative"
            )
        if self.key.layer_index < 0 or self.key.expert_id < 0:
            raise FederatedHeadEvidenceError(
                "evidence expert coordinates must be non-negative"
            )
        if self.base_version < 0 or self.snapshot_sequence < 0:
            raise FederatedHeadEvidenceError(
                "evidence base and snapshot versions must be non-negative"
            )
        if self.source_step < 0:
            raise FederatedHeadEvidenceError("evidence source step must be non-negative")
        if (
            self.assignment_count < 0
            or self.total_assignment_count < self.assignment_count
        ):
            raise FederatedHeadEvidenceError("evidence assignment counts are invalid")
        if self.factor_width < 1 or self.block_size < 1 or self.rotation_seed < 0:
            raise FederatedHeadEvidenceError(
                "evidence factor width and block size must be positive"
            )
        if self.codec not in _CODECS:
            raise FederatedHeadEvidenceError(
                f"unsupported evidence codec {self.codec!r}"
            )
        if self.codec in {"hq4", "i8"} and self.factor_width % self.block_size:
            raise FederatedHeadEvidenceError(
                "block-quantized evidence block size must divide the factor width"
            )
        if self.payload_bytes < 0 or len(self.payload_sha256) != 64:
            raise FederatedHeadEvidenceError("evidence payload metadata is invalid")
        if self.base_checksum and len(self.base_checksum) != 64:
            raise FederatedHeadEvidenceError("evidence base checksum is invalid")
        if self.anchor_reset and self.semantics != "absolute":
            raise FederatedHeadEvidenceError(
                "anchor-reset evidence must ship as an absolute row"
            )
        if self.anchor_reset and self.codec != "bf16":
            # The owner consumes a marker as the head's EXACT
            # fresh-generation state (slot zeroed first); codec error there
            # becomes permanent master error (Review ae65 r9).
            raise FederatedHeadEvidenceError(
                "anchor-reset evidence must be lossless bf16"
            )
        if self.anchor_reset and self.reset_generation < 0:
            raise FederatedHeadEvidenceError(
                "anchor-reset evidence must carry its head generation"
            )
        if self.source_wall_ms < 0:
            raise FederatedHeadEvidenceError(
                "evidence wall-clock stamp must be non-negative"
            )

    @property
    def idempotency_key(self) -> str:
        base = (
            f"{self.run_id}:{self.membership_epoch}:{self.key.wire_key}:"
            f"{self.composer_id}:{self.base_version}:{self.snapshot_sequence}"
        )
        if self.retiring_epoch >= 0:
            # An identified final of a restart drain has its own wire identity,
            # and its anchored re-delivery to a RESUMED writer another one: the
            # relay dedupes per destination mailbox on this key, and the
            # original may already have been delivered and ACKed there. The
            # inbox and the ledger still key exactly-once by (composer,
            # sequence), so a duplicate identity is consumed once.
            base += f":r{self.retiring_epoch}"
            if self.retiring_anchor:
                base += f":a{self.retiring_anchor_sequence}"
        if self.semantics != "delta_prereduced":
            return base
        # A leader may regroup a partial cohort (grace-window ship, then a
        # straggler arrives); the same (composer, version, max-sequence) slot
        # must not dedupe away a row with different membership.
        membership = hashlib.blake2b(
            ",".join(
                f"{p}:{s}"
                for p, s in zip(
                    self.participants, self.participant_sequences, strict=True
                )
            ).encode("ascii"),
            digest_size=6,
        ).hexdigest()
        # Content joins the key: a leader that rebuilds the SAME cohort with
        # different bytes (e.g. an anchor row mutated between builds) must
        # register as a NEW row, not crash the enqueue with "idempotency key
        # was reused for different content" (the 2026-08-07 c32s1ramp v2
        # fleet death). Sequence guards still order the duplicates; true
        # byte-identical retries still dedupe.
        content = self.payload_sha256[:12]
        return f"{base}:{membership}:{content}"

    @property
    def new_version(self) -> int:
        """Compatibility alias for the generic bounded async publisher."""

        return self.snapshot_sequence

    def to_wire_dict(self) -> dict[str, object]:
        result = asdict(self)
        if self.adapter_scaling == "classic":
            result.pop("adapter_scaling", None)
        if self.retiring_epoch < 0:
            result.pop("retiring_epoch", None)
        if not self.retiring_anchor:
            result.pop("retiring_anchor", None)
            result.pop("retiring_anchor_sequence", None)
        result["key"] = asdict(self.key)
        return result

    @classmethod
    def from_wire_dict(
        cls,
        value: Mapping[str, object],
    ) -> FederatedHeadEvidenceManifest:
        key = value.get("key")
        if not isinstance(key, Mapping):
            raise FederatedHeadEvidenceError("evidence manifest is missing its key")
        return cls(
            run_id=str(value["run_id"]),
            membership_epoch=int(value["membership_epoch"]),
            key=ExpertStateKey(
                int(key["layer_index"]),
                int(key["expert_id"]),
            ),
            composer_id=int(value["composer_id"]),
            base_version=int(value["base_version"]),
            snapshot_sequence=int(value["snapshot_sequence"]),
            source_step=int(value["source_step"]),
            assignment_count=int(value["assignment_count"]),
            total_assignment_count=int(value["total_assignment_count"]),
            factor_width=int(value["factor_width"]),
            codec=str(value["codec"]),
            block_size=int(value["block_size"]),
            rotation_seed=int(value["rotation_seed"]),
            payload_bytes=int(value["payload_bytes"]),
            payload_sha256=str(value["payload_sha256"]),
            semantics=str(value.get("semantics", "absolute")),
            adapter_scaling=str(value.get("adapter_scaling", "classic")),
            anchor_sequence=int(value.get("anchor_sequence", -1)),
            anchor_epoch=int(value.get("anchor_epoch", -1)),
            retiring_epoch=int(value.get("retiring_epoch", -1)),
            retiring_anchor=str(value.get("retiring_anchor", "") or ""),
            retiring_anchor_sequence=int(value.get("retiring_anchor_sequence", -1)),
            participants=tuple(
                int(item) for item in value.get("participants", ())
            ),
            participant_sequences=tuple(
                int(item) for item in value.get("participant_sequences", ())
            ),
            participant_counts=tuple(
                int(item) for item in value.get("participant_counts", ())
            ),
            participant_anchor_sequences=tuple(
                int(item)
                for item in value.get("participant_anchor_sequences", ())
            ),
            base_checksum=str(value.get("base_checksum", "")),
            fold_policy_version=int(value.get("fold_policy_version", 0)),
            fold_window_index=int(value.get("fold_window_index", -1)),
            fleet_capture_tokens=int(value.get("fleet_capture_tokens", 0)),
            fold_window_tokens=int(value.get("fold_window_tokens", 0)),
            fold_window_origin=int(value.get("fold_window_origin", 0)),
            anchor_reset=bool(value.get("anchor_reset", False)),
            reset_generation=int(value.get("reset_generation", -1)),
            source_wall_ms=int(value.get("source_wall_ms", 0)),
        )


@dataclass(frozen=True)
class FederatedHeadEvidence:
    manifest: FederatedHeadEvidenceManifest
    payload: bytes

    def __post_init__(self) -> None:
        payload = bytes(self.payload)
        object.__setattr__(self, "payload", payload)
        if len(payload) != self.manifest.payload_bytes:
            raise FederatedHeadEvidenceError(
                "evidence payload length does not match its manifest"
            )
        if hashlib.sha256(payload).hexdigest() != self.manifest.payload_sha256:
            raise FederatedHeadEvidenceError("evidence payload checksum mismatch")
        if _serialize_once_enabled():
            # Built exactly once, at construction, on the frozen instance.
            # No lazy build: a lazily-filled cache would need a lock and
            # could double-build under concurrent first access from the
            # publish workers.
            object.__setattr__(self, "_wire_frame", self._build_frame())

    @property
    def wire_bytes(self) -> int:
        cached = getattr(self, "_wire_frame", None)
        if cached is not None:
            return len(cached)
        return len(self.to_bytes())

    @property
    def resident_bytes(self) -> int:
        """Bytes this artifact holds in RAM while queued.

        With the serialize-once cache the artifact retains BOTH the payload
        and the built frame, so queue byte budgets must account roughly
        double the wire size. Without the cache this equals ``wire_bytes``,
        keeping flag-off accounting byte-identical.
        """
        cached = getattr(self, "_wire_frame", None)
        if cached is not None:
            return len(cached) + len(self.payload)
        return self.wire_bytes

    def to_bytes(self) -> bytes:
        cached = getattr(self, "_wire_frame", None)
        if cached is not None:
            return cached
        return self._build_frame()

    def _build_frame(self) -> bytes:
        header = json.dumps(
            self.manifest.to_wire_dict(),
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        magic = _MAGIC if self.manifest.semantics == "absolute" else _MAGIC_V2
        return _FRAME_HEADER.pack(magic, len(header)) + header + self.payload

    @classmethod
    def from_bytes(cls, frame: bytes) -> FederatedHeadEvidence:
        raw = bytes(frame)
        if len(raw) < _FRAME_HEADER.size:
            raise FederatedHeadEvidenceError("truncated evidence frame")
        magic, header_bytes = _FRAME_HEADER.unpack_from(raw)
        if magic not in (_MAGIC, _MAGIC_V2):
            raise FederatedHeadEvidenceError("unsupported evidence frame")
        offset = _FRAME_HEADER.size + int(header_bytes)
        if offset > len(raw):
            raise FederatedHeadEvidenceError("truncated evidence manifest")
        try:
            decoded = json.loads(raw[_FRAME_HEADER.size : offset])
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise FederatedHeadEvidenceError("invalid evidence manifest JSON") from exc
        if not isinstance(decoded, Mapping):
            raise FederatedHeadEvidenceError("evidence manifest must be an object")
        return cls(
            manifest=FederatedHeadEvidenceManifest.from_wire_dict(decoded),
            payload=raw[offset:],
        )

    @torch.no_grad()
    def decode_factor_row(
        self,
        *,
        device: torch.device | str = "cpu",
    ) -> torch.Tensor:
        target = torch.device(device)
        raw = self.payload
        if len(raw) < _PAYLOAD_HEADER.size:
            raise FederatedHeadEvidenceError("truncated factor payload")
        (
            magic,
            version,
            codec_id,
            flags,
            width,
            packed_bytes,
            norm_count,
        ) = _PAYLOAD_HEADER.unpack_from(raw)
        if (
            magic != _PAYLOAD_MAGIC
            or version != 1
            or flags != 0
            or codec_id not in _ID_CODECS
        ):
            raise FederatedHeadEvidenceError(
                "unsupported factor evidence payload version"
            )
        codec = _ID_CODECS[codec_id]
        if codec != self.manifest.codec or width != self.manifest.factor_width:
            raise FederatedHeadEvidenceError(
                "factor payload disagrees with its manifest"
            )
        norm_bytes = int(norm_count) * 4
        if _PAYLOAD_HEADER.size + packed_bytes + norm_bytes != len(raw):
            raise FederatedHeadEvidenceError("factor payload length mismatch")
        offset = _PAYLOAD_HEADER.size
        packed_raw = raw[offset : offset + packed_bytes]
        norm_raw = raw[offset + packed_bytes :]
        if codec == "bf16":
            if norm_count != 0 or packed_bytes != width * 2:
                raise FederatedHeadEvidenceError("invalid BF16 factor payload")
            bits = torch.frombuffer(
                bytearray(packed_raw),
                dtype=torch.uint16,
            ).clone()
            return bits.view(torch.bfloat16).to(target)

        if codec == "i8":
            expected_blocks = int(width) // self.manifest.block_size
            if norm_count != expected_blocks or packed_bytes != width:
                raise FederatedHeadEvidenceError("invalid I8 factor payload")
            values = (
                torch.frombuffer(bytearray(packed_raw), dtype=torch.uint8)
                .clone()
                .view(torch.int8)
                .reshape(expected_blocks, self.manifest.block_size)
            )
            scales = torch.frombuffer(
                bytearray(norm_raw),
                dtype=torch.float32,
            ).clone()
            return (
                (values.to(target).float() * scales.to(target)[:, None])
                .reshape(-1)
                .to(torch.bfloat16)
            )

        expected_blocks = int(width) // self.manifest.block_size
        expected_packed = int(width) // 2
        if norm_count != expected_blocks or packed_bytes != expected_packed:
            raise FederatedHeadEvidenceError("invalid HQ4 factor payload")
        packed = torch.frombuffer(
            bytearray(packed_raw),
            dtype=torch.uint8,
        ).clone().reshape(expected_blocks, self.manifest.block_size // 2)
        norms = torch.frombuffer(
            bytearray(norm_raw),
            dtype=torch.float32,
        ).clone()
        return hq_decompress(
            {
                "packed_indices": packed.to(target),
                "norms": norms.to(target),
                "bits": 4,
                "rotation_seed": self.manifest.rotation_seed,
                "d_model": self.manifest.block_size,
                "rotation_mode": "fwht",
            },
            target,
        ).reshape(-1).to(torch.bfloat16)


@dataclass(frozen=True)
class EncodedFederatedHeadEvidence:
    artifact: FederatedHeadEvidence
    reconstructed: torch.Tensor
    next_error_feedback: torch.Tensor
    wire_error_norm: float


@torch.no_grad()
def encode_federated_head_evidence(
    factor_row: torch.Tensor,
    *,
    run_id: str,
    membership_epoch: int,
    key: ExpertStateKey,
    composer_id: int,
    base_version: int,
    snapshot_sequence: int,
    source_step: int,
    assignment_count: int,
    total_assignment_count: int,
    codec: str = "hq4",
    block_size: int = 512,
    rotation_seed: int = 0x485134,
    error_feedback: torch.Tensor | None = None,
    semantics: str = "absolute",
    anchor_sequence: int = -1,
    participants: tuple[int, ...] = (),
    participant_sequences: tuple[int, ...] = (),
    participant_counts: tuple[int, ...] = (),
    participant_anchor_sequences: tuple[int, ...] = (),
    base_checksum: str = "",
    anchor_reset: bool = False,
    reset_generation: int = -1,
    anchor_epoch: int = -1,
    source_wall_ms: int | None = None,
    fold_policy_version: int = 0,
    fold_window_index: int = -1,
    fleet_capture_tokens: int = 0,
    fold_window_tokens: int = 0,
    fold_window_origin: int = 0,
    adapter_scaling: str = "classic",
) -> EncodedFederatedHeadEvidence:
    """Compress one immutable head snapshot without mutating EF state."""

    if codec not in _CODECS:
        raise FederatedHeadEvidenceError(f"unsupported evidence codec {codec!r}")
    row = factor_row.detach().reshape(-1)
    if row.numel() < 1 or not bool(torch.isfinite(row.float()).all()):
        raise FederatedHeadEvidenceError("factor evidence must be finite and non-empty")
    if block_size < 1:
        raise FederatedHeadEvidenceError("factor block size must be positive")
    if codec in {"hq4", "i8"} and (
        block_size < 2
        or block_size & (block_size - 1)
        or row.numel() % block_size
    ):
        raise FederatedHeadEvidenceError(
            "block-quantized codecs need a power-of-two block size dividing "
            "the factor width"
        )
    corrected = row.float()
    if error_feedback is not None:
        if error_feedback.numel() != row.numel():
            raise FederatedHeadEvidenceError("factor error-feedback shape mismatch")
        ef = error_feedback.to(
            device=row.device,
            dtype=torch.float32,
        ).reshape(-1)
        # gen fb15f008 audit: EF was folded in AFTER the row finite check
        # and never checked itself — a poisoned residual shipped past the
        # gate AND came back poisoned in next_error_feedback, re-shipping
        # every window until an absolute resync (the sticky relay). A
        # non-finite residual is discardable by construction (it is a
        # best-effort quantization correction, not signal): drop it, say
        # so, ship the clean row with zero EF.
        if not bool(torch.isfinite(ef).all()):
            print(
                "relora_ef_reset_nonfinite="
                f'{{"elements": {int((~torch.isfinite(ef)).sum().item())}, '
                f'"width": {int(ef.numel())}}}',
                flush=True,
            )
            ef = torch.zeros_like(ef)
        corrected = corrected + ef
    if codec == "bf16":
        reconstructed = corrected.to(torch.bfloat16)
        if not bool(torch.isfinite(reconstructed.float()).all()):
            # fp32 values in (bf16_max, fp32_max] round UP to inf: the
            # pre-encode finiteness check passes while the wire payload is
            # poisoned (Review ae65 r11 #1 reachability).
            raise FederatedHeadEvidenceError(
                "factor evidence overflowed to non-finite in bf16"
            )
        packed = reconstructed.contiguous().view(torch.uint8)
        norms = torch.empty(0, dtype=torch.float32, device=row.device)
    elif codec == "i8":
        blocks = corrected.reshape(-1, block_size)
        scales = blocks.abs().amax(dim=1).clamp_min(1e-12) / 127.0
        quantized = (
            torch.round(blocks / scales[:, None]).clamp(-127, 127).to(torch.int8)
        )
        packed = quantized.reshape(-1).contiguous().view(torch.uint8)
        norms = scales.float().contiguous()
        reconstructed = (
            (quantized.float() * scales[:, None]).reshape(-1).to(torch.bfloat16)
        )
    else:
        blocks = corrected.reshape(-1, block_size)
        compressed = hq_compress(
            blocks,
            block_size,
            device=row.device,
            bits=4,
            rotation_seed=int(rotation_seed),
            rotation_mode="triton" if row.is_cuda else "fwht",
            return_on_device=True,
        )
        packed = compressed["packed_indices"].contiguous()
        norms = compressed["norms"].float().contiguous()
        reconstructed = hq_decompress(
            {
                "packed_indices": packed,
                "norms": norms,
                "bits": 4,
                "rotation_seed": int(rotation_seed),
                "d_model": block_size,
                "rotation_mode": "fwht",
            },
            row.device,
        ).reshape(-1).to(torch.bfloat16)
    # Codec-independent post-reconstruction gate (Review ae65 r12 #1):
    # bf16 rounds (bf16_max, fp32_max] to inf, i8 scale math can overflow,
    # hq4 rotation can produce -inf/nan -- a checksum-valid poisoned frame
    # would then be masked owner-side and falsely burden the fold. Refuse
    # at the source, every codec.
    if not bool(torch.isfinite(reconstructed.float()).all()):
        raise FederatedHeadEvidenceError(
            f"factor evidence reconstruction is non-finite under {codec}"
        )
    wire_error = corrected - reconstructed.float()
    packed_bytes = (
        packed.detach().to(device="cpu", dtype=torch.uint8).numpy().tobytes()
    )
    norm_bytes = (
        norms.detach().to(device="cpu", dtype=torch.float32).numpy().tobytes()
    )
    payload = (
        _PAYLOAD_HEADER.pack(
            _PAYLOAD_MAGIC,
            1,
            _CODEC_IDS[codec],
            0,
            row.numel(),
            len(packed_bytes),
            norms.numel(),
        )
        + packed_bytes
        + norm_bytes
    )
    manifest = FederatedHeadEvidenceManifest(
        run_id=run_id,
        membership_epoch=int(membership_epoch),
        key=key,
        composer_id=int(composer_id),
        base_version=int(base_version),
        snapshot_sequence=int(snapshot_sequence),
        source_step=int(source_step),
        assignment_count=int(assignment_count),
        total_assignment_count=int(total_assignment_count),
        factor_width=row.numel(),
        codec=codec,
        block_size=int(block_size),
        rotation_seed=int(rotation_seed),
        payload_bytes=len(payload),
        payload_sha256=hashlib.sha256(payload).hexdigest(),
        semantics=semantics,
        adapter_scaling=adapter_scaling,
        anchor_sequence=int(anchor_sequence),
        participants=tuple(participants),
        participant_sequences=tuple(participant_sequences),
        participant_counts=tuple(participant_counts),
        participant_anchor_sequences=tuple(participant_anchor_sequences),
        base_checksum=str(base_checksum),
        fold_policy_version=int(fold_policy_version),
        fold_window_index=int(fold_window_index),
        fleet_capture_tokens=int(fleet_capture_tokens),
        fold_window_tokens=int(fold_window_tokens),
        fold_window_origin=int(fold_window_origin),
        anchor_reset=bool(anchor_reset),
        reset_generation=int(reset_generation),
        anchor_epoch=int(anchor_epoch),
        # Stamped at encode by default: sender-side, so transport and
        # queue delay age the OBSERVATION instead of faking peer lag.
        source_wall_ms=(
            int(time.time() * 1000)
            if source_wall_ms is None
            else int(source_wall_ms)
        ),
    )
    return EncodedFederatedHeadEvidence(
        artifact=FederatedHeadEvidence(manifest=manifest, payload=payload),
        reconstructed=reconstructed,
        next_error_feedback=wire_error.to(torch.bfloat16),
        wire_error_norm=float(wire_error.norm().item()),
    )


class FederatedHeadEvidenceInbox:
    """Owner-side immutable evidence roster with monotonic per-client heads."""

    def __init__(
        self,
        *,
        run_id: str,
        membership_epoch: int,
        world_size: int,
        adapter_scaling: str = "classic",
        open_fleet: bool = False,
    ) -> None:
        if not run_id or membership_epoch < 0 or world_size < 1:
            raise ValueError("invalid evidence inbox identity")
        if adapter_scaling not in ("classic", "rslora"):
            raise ValueError("invalid evidence inbox adapter scaling")
        self.run_id = str(run_id)
        self.membership_epoch = int(membership_epoch)
        self.world_size = int(world_size)
        self.adapter_scaling = str(adapter_scaling)
        self.open_fleet = bool(open_fleet)
        self._artifacts: dict[
            tuple[ExpertStateKey, int, int],
            FederatedHeadEvidence,
        ] = {}
        self._latest_sequences: dict[tuple[ExpertStateKey, int], int] = {}
        self._known: dict[str, str] = {}
        self._fleet_waiting: dict[str, FederatedHeadEvidence] = {}
        self._lock = threading.RLock()

    def _drop_offered(self, counter: str, detail: str) -> bool:
        """Reject one INBOUND artifact: count it, say it, never raise.

        offer() sits on the shared-relay intake: attempts of the SAME run id
        die and relaunch while the relays retain their mail, so artifacts
        from a dead generation (or a hostile peer) are a NORMAL inbound
        condition. Raising here crash-looped node 1 of c32-atlas-b attempt 3
        on attempt 1/2 leftovers -- a trainer death per stale mailbox item.
        Raises in offer() are reserved for conditions inbound data cannot
        produce.
        """
        count = getattr(self, counter, 0) + 1
        setattr(self, counter, count)
        if count <= 8 or count % 100 == 0:
            print(
                f"{counter}={{'count': {count}, {detail}}}",
                flush=True,
            )
        return False

    def offer(self, artifact: FederatedHeadEvidence, *, _activate: bool = False) -> bool:
        with self._lock:
            manifest = artifact.manifest
            if (
                manifest.run_id != self.run_id
                or manifest.membership_epoch != self.membership_epoch
            ):
                # Stale relay mail from a prior generation of this run (or
                # foreign traffic on a shared relay): reject, don't die.
                return self._drop_offered(
                    "evidence_identity_mismatch_drops",
                    f"'run': '{manifest.run_id}', "
                    f"'epoch': {manifest.membership_epoch}, "
                    f"'expected_run': '{self.run_id}', "
                    f"'expected_epoch': {self.membership_epoch}",
                )
            if manifest.adapter_scaling != self.adapter_scaling:
                # A row trained under the other product scaling (a box on a
                # different sealed contract): the owner would fold scale x BA
                # at the wrong scale. Drop, count, never die.
                return self._drop_offered(
                    "evidence_scaling_mismatch_drops",
                    f"'adapter_scaling': '{manifest.adapter_scaling}', "
                    f"'expected': '{self.adapter_scaling}'",
                )
            if self.open_fleet:
                if int(manifest.composer_id) < 0:
                    return self._drop_offered(
                        "evidence_foreign_roster_drops",
                        f"'composer': {manifest.composer_id}, "
                        f"'open_fleet': True",
                    )
                if any(int(participant) < 0 for participant in manifest.participants):
                    return self._drop_offered(
                        "evidence_foreign_roster_drops",
                        f"'participants': {list(manifest.participants)}, "
                        f"'open_fleet': True",
                    )
            else:
                if not 0 <= manifest.composer_id < self.world_size:
                    # A reshaped or foreign roster's sender id: inbound, drop.
                    return self._drop_offered(
                        "evidence_foreign_roster_drops",
                        f"'composer': {manifest.composer_id}, "
                        f"'world': {self.world_size}",
                    )
                if any(
                    not 0 <= participant < self.world_size
                    for participant in manifest.participants
                ):
                    return self._drop_offered(
                        "evidence_foreign_roster_drops",
                        f"'participants': {list(manifest.participants)}, "
                        f"'world': {self.world_size}",
                    )
            identity = manifest.idempotency_key
            if manifest.fold_window_index >= 0 and not _activate:
                previous = self._fleet_waiting.get(identity)
                if previous is not None:
                    if previous != artifact:
                        raise FederatedHeadEvidenceError("conflicting fleet evidence retry")
                    return False
                if identity in self._known:
                    if self._known[identity] != manifest.payload_sha256:
                        raise FederatedHeadEvidenceError("conflicting fleet evidence retry")
                    return False
                self._fleet_waiting[identity] = artifact
                return True
            previous = self._known.get(identity)
            if previous is not None:
                if previous != manifest.payload_sha256:
                    # Same identity, different bytes: corruption or a
                    # hostile replay -- still inbound-reachable, still a
                    # reject. The row that arrived first stands.
                    return self._drop_offered(
                        "evidence_identity_reuse_drops",
                        f"'key': '{manifest.key.wire_key}', "
                        f"'composer': {manifest.composer_id}",
                    )
                return False
            if manifest.semantics == "delta_prereduced":
                # Node rows are slotted on ONE composer id but carry several
                # members' sequences. Advancing the slot composer's watermark
                # to max(member sequences) poisoned that composer's own flat
                # rows -- including its absolute RESYNC rows -- forever
                # (2026-08-07 audit). Watermark each PARTICIPANT with its own
                # sequence instead, and admit while any participant advances.
                pairs = tuple(
                    zip(
                        manifest.participants,
                        manifest.participant_sequences,
                        strict=True,
                    )
                )
                advancing = [
                    (int(p), int(s))
                    for p, s in pairs
                    if int(s)
                    > self._latest_sequences.get((manifest.key, int(p)), -1)
                ]
                if not advancing:
                    rejects = getattr(self, "stale_sequence_rejects", 0) + 1
                    self.stale_sequence_rejects = rejects
                    if rejects == 1 or rejects % 50 == 0:
                        print(
                            "evidence_stale_sequence_reject"
                            f"={{'count': {rejects}, "
                            f"'key': '{manifest.key}', "
                            f"'composer': {manifest.composer_id}, "
                            "'kind': 'prereduced'}",
                            flush=True,
                        )
                    return False
                self._known[identity] = manifest.payload_sha256
                for participant, sequence in advancing:
                    self._latest_sequences[(manifest.key, participant)] = (
                        sequence
                    )
                self._artifacts[
                    (manifest.key, manifest.base_version, manifest.composer_id)
                ] = artifact
                return True
            latest_key = (manifest.key, manifest.composer_id)
            latest = self._latest_sequences.get(latest_key, -1)
            if manifest.snapshot_sequence <= latest:
                # Out-of-order or superseded delivery. At C=32 concurrency
                # (and WAN reordering through NAT'd nodes) this is a NORMAL
                # transport event, and raising here killed the fleet at the
                # first 4-box checkpoint (2026-08-06). Monotonicity is still
                # enforced -- the artifact is simply not admitted. It must
                # never be SILENT, though: a relaunched sender whose sequences
                # restarted below this registry's watermark looks exactly like
                # reordering, and on 2026-08-07 that blacklisted an entire
                # generation's evidence while surrogate loss kept improving.
                rejects = getattr(self, "stale_sequence_rejects", 0) + 1
                self.stale_sequence_rejects = rejects
                if rejects == 1 or rejects % 50 == 0:
                    print(
                        "evidence_stale_sequence_reject"
                        f"={{'count': {rejects}, "
                        f"'key': '{manifest.key}', "
                        f"'composer': {manifest.composer_id}, "
                        f"'offered_seq': {manifest.snapshot_sequence}, "
                        f"'latest_seq': {latest}}}",
                        flush=True,
                    )
                return False
            self._known[identity] = manifest.payload_sha256
            self._latest_sequences[latest_key] = manifest.snapshot_sequence
            self._artifacts[
                (manifest.key, manifest.base_version, manifest.composer_id)
            ] = artifact
            return True

    def contributor_ids(
        self,
        key: ExpertStateKey,
        *,
        base_version: int,
        max_boundary_tokens: int | None = None,
        fold_policy_version: int | None = None,
    ) -> set[int]:
        """Distinct composers present for this key/version (union of
        pre-reduced participant lists)."""
        with self._lock:
            contributors: set[int] = set()
            bv = int(base_version)
            if self.open_fleet:
                for (ek, ev, composer_id), artifact in self._artifacts.items():
                    if ek != key or ev != bv:
                        continue
                    if not self._in_window(artifact, max_boundary_tokens, fold_policy_version):
                        continue
                    participants = artifact.manifest.participants
                    if participants:
                        contributors.update(int(p) for p in participants)
                    else:
                        contributors.add(int(composer_id))
                return contributors
            for composer_id in range(self.world_size):
                artifact = self._artifacts.get(
                    (key, bv, composer_id)
                )
                if artifact is None:
                    continue
                if not self._in_window(artifact, max_boundary_tokens, fold_policy_version):
                    continue
                participants = artifact.manifest.participants
                if participants:
                    contributors.update(int(p) for p in participants)
                else:
                    contributors.add(int(composer_id))
            return contributors

    def ready(
        self,
        key: ExpertStateKey,
        *,
        base_version: int,
        min_participants: int,
    ) -> bool:
        if self.open_fleet:
            if int(min_participants) < 1:
                raise ValueError("invalid evidence quorum")
        elif not 1 <= min_participants <= self.world_size:
            raise ValueError("invalid evidence quorum")
        # Pre-reduced node rows carry several composers' evidence in one
        # artifact; quorum counts the participant UNION. Summing per-slot
        # counts double-counted a composer present both as a flat row and
        # inside a node row (2026-08-07 audit), letting folds pass quorum
        # with fewer distinct contributors than configured.
        return len(self.contributor_ids(
            key, base_version=base_version
        )) >= min_participants

    def take(
        self,
        key: ExpertStateKey,
        *,
        base_version: int,
        min_participants: int,
    ) -> tuple[FederatedHeadEvidence | None, ...]:
        with self._lock:
            if not self.ready(
                key,
                base_version=base_version,
                min_participants=min_participants,
            ):
                return ()
            bv = int(base_version)
            if self.open_fleet:
                matching = sorted(
                    composer_id
                    for (ek, ev, composer_id) in self._artifacts
                    if ek == key and ev == bv
                )
                return tuple(
                    self._artifacts.pop((key, bv, composer_id))
                    for composer_id in matching
                )
            result = tuple(
                self._artifacts.pop((key, bv, composer_id), None)
                for composer_id in range(self.world_size)
            )
            return result

    def contributor_ids_multi(
        self,
        key: ExpertStateKey,
        *,
        base_versions: tuple[int, ...],
        max_boundary_tokens: int | None = None,
        fold_policy_version: int | None = None,
    ) -> set[int]:
        """Distinct composers present across any of the given versions.

        ASYNC_EXPERT_LANE_V2 §2.1: with lag-tolerant folds, quorum must see
        contributors whose rows sit in a superseded-base bucket the fold can
        still re-anchor -- counting only the current bucket re-creates the
        perpetual-lag starvation this redesign removes.
        """
        contributors: set[int] = set()
        with self._lock:
            for version in base_versions:
                contributors |= self.contributor_ids(
                    key, base_version=int(version), max_boundary_tokens=max_boundary_tokens, fold_policy_version=fold_policy_version
                )
        return contributors

    def activate_window(self, key, boundary, *, fold_policy_version=None):
        """Keep future windows out of the mutable newest-per-composer roster."""
        with self._lock:
            ready = [a for a in self._fleet_waiting.values()
                     if a.manifest.key == key and self._in_window(a, boundary, fold_policy_version)]
            for a in sorted(ready, key=lambda a: a.manifest.snapshot_sequence):
                self._fleet_waiting.pop(a.manifest.idempotency_key)
                self.offer(a, _activate=True)

    def retire_policies_before(self, version):
        with self._lock:
            for mapping in (self._fleet_waiting, self._artifacts):
                for identity, artifact in tuple(mapping.items()):
                    if artifact.manifest.fold_policy_version < version:
                        mapping.pop(identity)

    def retire_key_policies_before(self, key, version, *, on_retire=None):
        """Terminally retire old epochs, returning rows and assignment mass.

        Preserve replay protection for waiting rows too, so retries cannot
        resurrect discarded work or count its token mass a second time.
        """
        rows = assignments = 0
        with self._lock:
            for mapping in (self._fleet_waiting, self._artifacts):
                for identity, artifact in tuple(mapping.items()):
                    m = artifact.manifest
                    if m.key == key and m.fold_policy_version < version:
                        # Record terminal sender resolution before removing
                        # its only inbox copy, under the same admission lock.
                        if on_retire is not None:
                            on_retire(m)
                        mapping.pop(identity)
                        self._known[m.idempotency_key] = m.payload_sha256
                        rows += 1
                        assignments += m.assignment_count
        return rows, assignments

    def ready_window(self, key, current, *, fold_policy_version=None):
        """A newly opened round is current fleet time, never backlog replay.

        A paused owner carries all missed windows into its current round.
        Already-open rounds keep their pinned boundary in the runtime clock.
        Rows keep their identities: activate_window/take_multi consume them
        once, rather than copying them into each skipped window.
        """
        with self._lock:
            boundaries = [m.fold_window_origin + m.fold_window_index * m.fold_window_tokens
                          for a in (*self._fleet_waiting.values(), *self._artifacts.values())
                          if (m := a.manifest).key == key and m.fold_window_index >= 0
                          and (fold_policy_version is None or m.fold_policy_version == fold_policy_version)]
            return current if any(b <= current for b in boundaries) else None

    def assignment_total_multi(
        self,
        key: ExpertStateKey,
        *,
        base_versions: tuple[int, ...],
        max_boundary_tokens: int | None = None,
        fold_policy_version: int | None = None,
    ) -> int:
        with self._lock:
            return sum(a.manifest.assignment_count for (k, v, _), a in self._artifacts.items()
                       if k == key and v in base_versions and self._in_window(a, max_boundary_tokens, fold_policy_version))

    @staticmethod
    def _in_window(artifact, boundary, fold_policy_version=None):
        m = artifact.manifest
        if fold_policy_version is not None and m.fold_policy_version != fold_policy_version:
            return False
        return boundary is None or (m.fold_window_index >= 0 and
            m.fold_window_origin + m.fold_window_index * m.fold_window_tokens <= boundary)

    def take_multi(
        self,
        key: ExpertStateKey,
        *,
        base_versions: tuple[int, ...],
        min_participants: int,
        max_boundary_tokens: int | None = None,
        fold_policy_version: int | None = None,
    ) -> tuple[FederatedHeadEvidence | None, ...]:
        """Destructive take across version buckets, newest per composer.

        ``base_versions`` must be ordered oldest→newest with the CURRENT
        base last. Every bucket listed is drained for every composer (the
        fold is this cohort's terminal consumer -- leaving an older row
        behind would double-offer it after the fold advances the version);
        the returned slot per composer is its newest-version row.
        """
        if not base_versions:
            return ()
        with self._lock:
            have = len(
                self.contributor_ids_multi(key, base_versions=base_versions, max_boundary_tokens=max_boundary_tokens, fold_policy_version=fold_policy_version)
            )
            if have < max(1, int(min_participants)):
                return ()
            if self.open_fleet:
                sparse_slots: dict[int, FederatedHeadEvidence] = {}
                for version in base_versions:
                    bv = int(version)
                    matching = [
                        (ek, ev, cid)
                        for (ek, ev, cid) in self._artifacts
                        if ek == key and ev == bv
                    ]
                    for entry_key in matching:
                        held = self._artifacts.get(entry_key)
                        if held is not None and not self._in_window(held, max_boundary_tokens, fold_policy_version):
                            continue
                        artifact = self._artifacts.pop(entry_key, None)
                        if artifact is not None:
                            sparse_slots[int(entry_key[2])] = artifact
                return tuple(sparse_slots[cid] for cid in sorted(sparse_slots))
            slots: list[FederatedHeadEvidence | None] = [None] * self.world_size
            for version in base_versions:
                for composer_id in range(self.world_size):
                    held = self._artifacts.get((key, int(version), composer_id))
                    if held is not None and not self._in_window(held, max_boundary_tokens, fold_policy_version):
                        continue
                    artifact = self._artifacts.pop(
                        (key, int(version), composer_id), None
                    )
                    if artifact is not None:
                        slots[composer_id] = artifact
            return tuple(slots)

    def purge_key(self, key, *, max_base_version: int) -> int:
        """Drop every stored row for `key` at or below `max_base_version`.

        Coordinated ReLoRA restart (2026-08-23): rows captured against the
        pre-restart head describe adapters that no longer exist. A pre-restart
        ABSOLUTE is the dangerous one -- the restart pops the owner's factor
        anchor, so consuming it would apply the full dead head into the
        post-restart master. Version-bounded so a row racing in against the
        POST-restart base survives.
        """
        removed = 0
        with self._lock:
            for identity, artifact in tuple(self._fleet_waiting.items()):
                if artifact.manifest.key == key and artifact.manifest.base_version <= max_base_version:
                    self._fleet_waiting.pop(identity)
                    self._known[identity] = artifact.manifest.payload_sha256
                    removed += 1
            for entry_key in tuple(self._artifacts):
                entry_state_key, base_version, _composer = entry_key
                if entry_state_key == key and int(base_version) <= int(
                    max_base_version
                ):
                    artifact = self._artifacts.pop(entry_key)
                    self._known.pop(
                        artifact.manifest.idempotency_key, None
                    )
                    removed += 1
            # `_latest_sequences` (the per-composer monotonic replay guard)
            # deliberately SURVIVES: post-restart snapshots carry strictly
            # higher wall-clock sequences, and keeping the guard is what
            # rejects a pre-restart row that limps in late via a relay.
        return removed

    def export_key_evidence(self, key) -> list[bytes]:
        """Serialize all queued inbound evidence for ``key`` (for planned handoff transfer)."""
        out: list[bytes] = []
        with self._lock:
            for artifact in self._fleet_waiting.values():
                if artifact.manifest.key == key:
                    out.append(artifact.to_bytes())
            for entry_key, artifact in self._artifacts.items():
                if entry_key[0] == key:
                    out.append(artifact.to_bytes())
        return out

    def import_key_evidence(self, raw_items) -> int:
        """Restore transferred inbound evidence artifacts into this inbox."""
        imported = 0
        for raw in raw_items or ():
            try:
                art = FederatedHeadEvidence.from_bytes(bytes(raw))
                if self.offer(art):
                    imported += 1
            except Exception:
                continue
        return imported

    def restore(
        self,
        artifacts: tuple[FederatedHeadEvidence | None, ...],
        *,
        current_base_version: int | None = None,
        allowed_versions: tuple[int, ...] | None = None,
    ) -> int:
        """Reinsert rows a destructive take() consumed, bypassing dedup.

        ``allowed_versions`` (2026-08-23, Review review 2 P1 #6): the exact
        ring ``take_multi()`` admitted from. V2 admits in-lag re-anchor rows,
        so restoring against the single current version silently dropped
        every valid lagged row on an abort. When given it supersedes
        ``current_base_version``.

        A below-quorum rejection at the fold (wrong-base exclusions) must
        give the HEALTHY rows back: their identities are already in _known,
        so offer() dedups them to False and one attempt silently vanishes
        the cohort (round-5 #2).

        Race safety (round-6 #1): between take() and restore(), a newer row
        -- including a delta_prereduced row slotted on ANOTHER composer --
        can advance a participant's sequence watermark. Reinserting the old
        row then double-counts that participant in the merge and can regress
        the consumed-sequence ledger. Every row is therefore checked against
        the per-participant high-water: any participant no longer strictly
        newest makes the row STALE -- dropped with a counter, never
        reinserted (the newer copy carries its learning).

        Provenance: only rows THIS inbox admitted may be restored; a foreign
        or content-mutated artifact raises. Capacity: a legal take() yields
        at most one row per composer, so a single restore may never present
        more than world_size rows -- more is a caller bug and raises.

        INVARIANT THE API CANNOT CHECK: never restore after a successful
        fold of this cohort -- the fold consumed these rows into the new
        base version. Pass ``current_base_version`` (the runtime's live
        base version) as the assertion hook: rows from any other version
        are dropped as stale rather than reinserted.
        """
        candidates = [artifact for artifact in artifacts if artifact is not None]
        if not self.open_fleet and len(candidates) > self.world_size:
            raise FederatedHeadEvidenceError(
                f"restore of {len(candidates)} rows exceeds the fleet width "
                f"{self.world_size}; a legal take() can never produce this"
            )
        restored = 0
        stale = 0
        with self._lock:
            for artifact in candidates:
                manifest = artifact.manifest
                identity = manifest.idempotency_key
                known = self._known.get(identity)
                if known != manifest.payload_sha256:
                    raise FederatedHeadEvidenceError(
                        "restore of a row this inbox never admitted "
                        f"({manifest.key.wire_key} composer "
                        f"{manifest.composer_id})"
                    )
                if allowed_versions is not None:
                    if int(manifest.base_version) not in allowed_versions:
                        stale += 1
                        continue
                elif (
                    current_base_version is not None
                    and int(manifest.base_version) != int(current_base_version)
                ):
                    stale += 1
                    continue
                if manifest.semantics == "delta_prereduced":
                    participant_pairs = tuple(
                        zip(
                            manifest.participants,
                            manifest.participant_sequences,
                            strict=True,
                        )
                    )
                else:
                    participant_pairs = (
                        (manifest.composer_id, manifest.snapshot_sequence),
                    )
                if any(
                    int(sequence)
                    < self._latest_sequences.get(
                        (manifest.key, int(participant)), -1
                    )
                    for participant, sequence in participant_pairs
                ):
                    # A newer row for this participant was admitted between
                    # take() and restore(); reinserting the old one would
                    # double-count the participant.
                    stale += 1
                    continue
                slot = (
                    manifest.key,
                    int(manifest.base_version),
                    int(manifest.composer_id),
                )
                if slot in self._artifacts:
                    continue  # a fresher row occupies the slot; keep it
                self._artifacts[slot] = artifact
                restored += 1
        if stale:
            total = getattr(self, "restore_stale_dropped", 0) + stale
            self.restore_stale_dropped = total
            if total == stale or total % 50 == 0:
                print(
                    f"evidence_restore_stale_dropped={{'dropped': {stale}, "
                    f"'total': {total}}}",
                    flush=True,
                )
        return restored

    def held_idempotency_keys(self) -> frozenset[str]:
        """Identity of every evidence row this inbox still holds for a later fold."""
        with self._lock:
            held = {str(a.manifest.idempotency_key) for a in self._artifacts.values()}
            held.update(str(a.manifest.idempotency_key) for a in self._fleet_waiting.values())
            return frozenset(held)

    def pending_for_key(self, key) -> tuple:
        """Every queued row for ``key`` (ready tables and the fleet-window
        waiting room), for the restart drain's identified-capture intake."""
        with self._lock:
            return tuple(
                a for table in (self._artifacts, self._fleet_waiting)
                for a in table.values() if a.manifest.key == key
            )

    def available(self) -> tuple[tuple[ExpertStateKey, int], ...]:
        with self._lock:
            return tuple(
                sorted(
                    {
                        (key, base_version)
                        for key, base_version, _composer_id in self._artifacts
                    } | {(a.manifest.key, a.manifest.base_version) for a in self._fleet_waiting.values()}
                )
            )

    def assignment_total(
        self,
        key: ExpertStateKey,
        *,
        base_version: int,
    ) -> int:
        with self._lock:
            return sum(
                artifact.manifest.assignment_count
                for (item_key, item_base, _composer_id), artifact in self._artifacts.items()
                if item_key == key and item_base == int(base_version)
            )

    @property
    def pending_count(self) -> int:
        with self._lock:
            return len(self._artifacts) + len(self._fleet_waiting)

    def state_dict(self) -> dict[str, object]:
        """Persist replay protection and any admitted partial cohorts."""

        with self._lock:
            return {
                "run_id": self.run_id,
                "membership_epoch": self.membership_epoch,
                "world_size": self.world_size,
                "artifacts": [
                    artifact.to_bytes()
                    for artifact in self._artifacts.values()
                ],
                "fleet_waiting": [a.to_bytes() for a in self._fleet_waiting.values()],
                "latest_sequences": [
                    (
                        key.layer_index,
                        key.expert_id,
                        composer_id,
                        sequence,
                    )
                    for (key, composer_id), sequence in self._latest_sequences.items()
                ],
                "known": list(self._known.items()),
            }

    def load_state_dict(self, state: Mapping[str, object]) -> None:
        if (
            state["run_id"] != self.run_id
            or int(state["world_size"]) != self.world_size
        ):
            from mesh.runtime.fleet_generation import resume_run_id

            expected = resume_run_id()
            if (
                not expected
                or str(state["run_id"]) != expected
                or int(state["world_size"]) != self.world_size
            ):
                raise FederatedHeadEvidenceError(
                    "evidence inbox checkpoint identity mismatch"
                )
            # Stage transition (finding #13): checkpoint from the DECLARED
            # predecessor run. Its admitted artifacts and replay watermarks
            # all carry the old run id -- offers in this run would be
            # rejected against them anyway -- so the inbox restarts empty,
            # exactly like a cross-generation resume.
            print(
                "[stage-transition] evidence inbox checkpoint is from "
                f"declared predecessor run {state['run_id']!r}; this run is "
                f"{self.run_id!r}. Starting with an empty inbox "
                f"({len(state.get('artifacts', ()))} stale artifact(s) "
                "discarded).",
                flush=True,
            )
            with self._lock:
                self._artifacts = {}
                self._latest_sequences = {}
                self._known = {}
                self._fleet_waiting = {}
            return
        if int(state["membership_epoch"]) != self.membership_epoch:
            from mesh.runtime.fleet_generation import epoch_fence_enabled

            if not epoch_fence_enabled():
                raise FederatedHeadEvidenceError(
                    "evidence inbox checkpoint identity mismatch"
                )
            # Generation fencing: a same-run checkpoint from another epoch is
            # the normal resume case (every fleet barrier mints a new
            # generation). Its admitted artifacts and replay watermarks all
            # belong to the dead generation -- offers in THIS epoch carry
            # different idempotency keys and would be rejected against these
            # artifacts' epoch anyway -- so the inbox restarts empty rather
            # than resurrecting a timeline the fleet rolled back past.
            print(
                "[epoch-fence] evidence inbox checkpoint is from membership "
                f"epoch {int(state['membership_epoch'])}; this generation is "
                f"epoch {self.membership_epoch}. Starting with an empty "
                f"inbox ({len(state.get('artifacts', ()))} stale artifact(s) "
                "discarded).",
                flush=True,
            )
            with self._lock:
                self._artifacts = {}
                self._latest_sequences = {}
                self._known = {}
                self._fleet_waiting = {}
            return
        artifacts: dict[
            tuple[ExpertStateKey, int, int],
            FederatedHeadEvidence,
        ] = {}
        for frame in state.get("artifacts", []):
            artifact = FederatedHeadEvidence.from_bytes(frame)
            manifest = artifact.manifest
            if (
                manifest.run_id != self.run_id
                or manifest.membership_epoch != self.membership_epoch
                or (
                    int(manifest.composer_id) < 0
                    if self.open_fleet
                    else not 0 <= manifest.composer_id < self.world_size
                )
            ):
                raise FederatedHeadEvidenceError(
                    "checkpoint contains foreign expert evidence"
                )
            artifact_key = (
                manifest.key,
                manifest.base_version,
                manifest.composer_id,
            )
            if artifact_key in artifacts:
                raise FederatedHeadEvidenceError(
                    "checkpoint duplicates an expert evidence slot"
                )
            artifacts[artifact_key] = artifact

        latest_sequences: dict[tuple[ExpertStateKey, int], int] = {}
        for layer_index, expert_id, composer_id, sequence in state.get(
            "latest_sequences",
            [],
        ):
            composer_id = int(composer_id)
            sequence = int(sequence)
            if (
                (composer_id < 0 if self.open_fleet else not 0 <= composer_id < self.world_size)
                or sequence < 0
            ):
                raise FederatedHeadEvidenceError(
                    "invalid evidence sequence checkpoint"
                )
            latest_sequences[
                (ExpertStateKey(int(layer_index), int(expert_id)), composer_id)
            ] = sequence

        known = {str(key): str(value) for key, value in state.get("known", [])}
        shed_ok = (
            os.environ.get("MESH_RELORA_EVIDENCE_RESUME_SHED", "0") == "1"
        )
        shed_slots: list[tuple[ExpertStateKey, int, int]] = []
        for slot, artifact in artifacts.items():
            manifest = artifact.manifest
            if known.get(manifest.idempotency_key) != manifest.payload_sha256:
                raise FederatedHeadEvidenceError(
                    "evidence checkpoint replay map is incomplete"
                )
            # The sequence map must cover the artifact PER ADMIT SEMANTICS:
            # prereduced rows bump participant sequences (see admit()), so
            # checking the leader/composer entry against snapshot_sequence
            # false-refuses any checkpoint holding a pending prereduced
            # artifact -- which is every owner checkpoint saved during an
            # evidence storm (b017 step-1152 wave, five-owner resume
            # refusal, 2026-09-01).
            if manifest.semantics == "delta_prereduced":
                torn = any(
                    int(sequence)
                    > latest_sequences.get(
                        (manifest.key, int(participant)), -1
                    )
                    for participant, sequence in zip(
                        manifest.participants,
                        manifest.participant_sequences,
                        strict=True,
                    )
                )
            else:
                torn = (
                    latest_sequences.get(
                        (manifest.key, manifest.composer_id),
                        -1,
                    )
                    < manifest.snapshot_sequence
                )
            if torn:
                if shed_ok:
                    # Pending evidence is a rolling queue, not a ledger:
                    # senders re-offer fresh rows every window, so a torn
                    # row sheds safely. Loud, bounded resume-time recovery
                    # -- never silent, never default.
                    print(
                        "evidence_resume_shed="
                        f"{{'key': '{manifest.key}', "
                        f"'composer': {manifest.composer_id}, "
                        f"'seq': {manifest.snapshot_sequence}, "
                        f"'semantics': '{manifest.semantics}'}}",
                        flush=True,
                    )
                    shed_slots.append(slot)
                    continue
                raise FederatedHeadEvidenceError(
                    "evidence checkpoint sequence precedes an admitted artifact"
                )
        for slot in shed_slots:
            del artifacts[slot]

        with self._lock:
            self._artifacts = artifacts
            self._latest_sequences = latest_sequences
            self._known = known
            self._fleet_waiting = {}
            for frame in state.get("fleet_waiting", ()):
                self.offer(FederatedHeadEvidence.from_bytes(frame))
