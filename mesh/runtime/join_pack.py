"""Schema-2 learner join pack: parsing, validation, and manifest logic.

One file, two roots, learner-only (RELIABILITY_CAMPAIGN B4 + round-2 B4+):

  1. TRUNK -- every non-routed model tensor from ONE deterministic,
     finalized rank-0 checkpoint shard, dtypes preserved exactly as the
     model declared them (floating trunk weights are bf16 because the model
     stores them bf16; integer/bool/fp32 buffers are never cast).
  2. BANK -- one complete, committed-cut expert bank snapshot: for EVERY
     routed expert one keyframe frame in the existing
     ``federated_relora_state`` codec (codes + alphas + carry +
     base/scale versions + state checksum), enumerated from declared
     geometry -- never inferred from max ids or key presence.

A pack contains NO optimizer, RNG, owner-master, controller, or data-cursor
state: joiners get fresh optimizer/RNG and a fresh data grant, and owner
promotion NEVER uses a pack (it is the live bank-adoption transaction of
track B5). The pack is PRE-ADMISSION ONLY at a quiescent committed cut:
``validate_currentness`` must run immediately before admission and the
joiner must abort -- not degrade -- when the bound cut is no longer the
fleet's current committed final.

Bank snapshot source (decision, 2026-08-29)
-------------------------------------------
The pack's keyframes are built from the checkpoint's SERIALIZED consumer-
side bank state -- the schema-10 ``offnode_code_banks`` 2-bit packed codes
plus the runtime state's quant alphas, canonical carry factors, and version
vectors -- re-framed through the existing ``encode_federated_expert_state``
keyframe codec. NOT from re-encoding the checkpointed FP32 masters. Why:

* At a committed quiescent cut the consumer rows ARE the owner-served
  bytes: state-lane patches are exact code transitions, equal versions must
  carry equal state checksums (``expert_state_manifest`` enforces this at
  resume), and every schema-10 row carries a binding checksum over
  identity + base_version + full state (codes/alphas/carry/scale_version)
  that this module re-verifies before encoding -- a wrong read of the
  checkpoint CANNOT produce a valid row.
* Re-encoding masters would require reproducing ``_requantize_item`` and
  ``_canonical_carry_row`` outside the live runtime: duplicated numerics
  that can drift silently, and masters exist only per-owning-rank (eight
  22 GB shard reads instead of one). The resume path itself
  (``synchronize_authoritative_codes`` + the fleet digest gate) proves
  requantize(masters) equals the serialized consumer rows at a committed
  cut, so both sources agree -- the serialized rows are the one that is
  cheaply and cryptographically verifiable offline.
* The keyframe frames a live owner serves (``encode_keyframe``) come from
  the SAME encoder over the same codes/alphas/carry/scale at
  new_version == base_version with the all ``-1`` contribution vector, so
  the pack's frame bytes match what a healthy owner would ship -- except
  that the pack never applies MESH_FEDERATED_RELORA_PROMOTE_VERSION_FLOOR
  (versions in a pack are honest, including version 0 for never-folded
  experts via the FRS bootstrap-keyframe flag).
* Consequence: one extract cannot cover the experts its OWN node owns
  (exactly the rows absent from its off-node banks), so the assembler
  unions bank rows from >= 2 owner-node extracts, requires byte-identical
  frames wherever coverage overlaps, and proves the enumerated roster is
  covered exactly.

Every consumer -- extraction, assembly, and the trainer's learner-join boot
-- must use this module; there is deliberately no second parser.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import struct
import uuid
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path

import torch

from mesh.runtime.federated_relora_state import (
    DecodedFederatedExpertState,
    FederatedExpertStateError,
    decode_federated_expert_state,
    encode_federated_expert_state,
    federated_expert_state_checksum,
)
from mesh.runtime.fleet_generation import run_id_matches_generation

EXTRACT_SCHEMA = 2
PACK_SCHEMA = 2

# The one exact routed-key shape. Anything expert-flavored that does not
# match is a schema break, never trunk (the schema-1 ``".experts." in key``
# substring test silently classified unknown expert keys as routed).
ROUTED_KEY_RE = re.compile(
    r"^layers\.(\d+)\.experts\.(\d+)\.(up_proj|gate_proj|down_proj)\.weight$"
)
WIRE_KEY_RE = re.compile(r"^moe(\d+)\.expert(\d+)$")

_PROJECTION_TO_PARAM = {"up": "up_proj", "gate": "gate_proj", "down": "down_proj"}
_PARAM_TO_PROJECTION = {value: key for key, value in _PROJECTION_TO_PARAM.items()}
# Runtime state_dict key per projection (mesh/model/federated_relora.py:
# ``a_dn if projection == "down" else a_{projection}``).
_PROJECTION_TO_ALPHA_KEY = {
    "up": "quant_alpha_up",
    "gate": "quant_alpha_gate",
    "down": "quant_alpha_dn",
}
# Canonical carry factor order (FederatedReLoRALayerRuntime.carry_factor_names).
_CARRY_NAMES_GATE = (
    "carry_a_up",
    "carry_b_up",
    "carry_a_gate",
    "carry_b_gate",
    "carry_a_dn",
    "carry_b_dn",
)
_CARRY_NAMES_NO_GATE = ("carry_a_up", "carry_b_up", "carry_a_dn", "carry_b_dn")


class JoinPackError(ValueError):
    """Raised when a join extract or pack is malformed or inconsistent."""


class JoinPackSchemaError(JoinPackError):
    """Wrong schema, missing field, or a type/shape contract violation."""


class JoinPackIntegrityError(JoinPackError):
    """Checksums, manifests, or cross-extract content disagree."""


class JoinPackCurrentnessError(JoinPackError):
    """The pack's bound cut is no longer current; the joiner must abort."""


def _require(payload: Mapping[str, object], field: str) -> object:
    if field not in payload:
        raise JoinPackSchemaError(f"payload is missing required field {field!r}")
    return payload[field]


@dataclass(frozen=True)
class PackGeometry:
    """Declared routed-expert geometry -- the enumeration authority."""

    moe_layers: tuple[int, ...]  # transformer layer indices, sorted
    n_experts: int  # per layer
    projections: tuple[str, ...]  # ("up", "down") or ("up", "gate", "down")
    matrix_numel: int  # elements per projection matrix
    carry_width: int  # packed canonical carry row width (0 = disabled)
    contributor_count: int  # logical composer roster C
    scale_rows: tuple[int, int] | None = None

    def __post_init__(self) -> None:
        if tuple(sorted(set(self.moe_layers))) != tuple(self.moe_layers):
            raise JoinPackSchemaError("moe_layers must be sorted and unique")
        if not self.moe_layers:
            raise JoinPackSchemaError("geometry declares no MoE layers")
        if self.projections not in (("up", "down"), ("up", "gate", "down")):
            raise JoinPackSchemaError(
                f"unsupported projection set {self.projections!r}"
            )
        if self.n_experts <= 0 or self.matrix_numel <= 0:
            raise JoinPackSchemaError("geometry dimensions must be positive")
        if self.carry_width < 0 or self.contributor_count <= 0:
            raise JoinPackSchemaError("geometry counts must be non-negative")

    @property
    def matrix_count(self) -> int:
        return len(self.projections)

    @property
    def alpha_count(self):
        return sum(self.scale_rows) if self.scale_rows else self.matrix_count

    def wire_keys(self) -> list[str]:
        """The complete enumerated bank roster, in canonical order."""
        return [
            f"moe{ordinal}.expert{expert_id}"
            for ordinal in range(len(self.moe_layers))
            for expert_id in range(self.n_experts)
        ]

    def expert_param_keys(self) -> list[str]:
        """Every routed model key -- the loader's EXACT omission set."""
        return [
            f"layers.{layer}.experts.{expert_id}."
            f"{_PROJECTION_TO_PARAM[projection]}.weight"
            for layer in self.moe_layers
            for expert_id in range(self.n_experts)
            for projection in self.projections
        ]

    def parse_wire_key(self, wire_key: str) -> tuple[int, int]:
        match = WIRE_KEY_RE.fullmatch(wire_key)
        if match is None:
            raise JoinPackSchemaError(f"malformed bank wire key {wire_key!r}")
        ordinal, expert_id = int(match.group(1)), int(match.group(2))
        if not 0 <= ordinal < len(self.moe_layers):
            raise JoinPackSchemaError(
                f"bank key {wire_key!r} names MoE ordinal {ordinal} outside "
                f"the declared {len(self.moe_layers)} layers"
            )
        if not 0 <= expert_id < self.n_experts:
            raise JoinPackSchemaError(
                f"bank key {wire_key!r} names expert {expert_id} outside the "
                f"declared {self.n_experts} experts"
            )
        return ordinal, expert_id

    def to_payload(self) -> dict[str, object]:
        return {
            **({"scale_rows": list(self.scale_rows)} if self.scale_rows else {}),
            "moe_layers": list(self.moe_layers),
            "n_experts": int(self.n_experts),
            "projections": list(self.projections),
            "matrix_numel": int(self.matrix_numel),
            "carry_width": int(self.carry_width),
            "contributor_count": int(self.contributor_count),
        }

    @classmethod
    def from_payload(cls, payload: Mapping[str, object]) -> "PackGeometry":
        try:
            return cls(
                scale_rows=tuple(payload["scale_rows"]) if payload.get("scale_rows") else None,
                moe_layers=tuple(int(v) for v in payload["moe_layers"]),
                n_experts=int(payload["n_experts"]),
                projections=tuple(str(v) for v in payload["projections"]),
                matrix_numel=int(payload["matrix_numel"]),
                carry_width=int(payload["carry_width"]),
                contributor_count=int(payload["contributor_count"]),
            )
        except (KeyError, TypeError, ValueError) as error:
            raise JoinPackSchemaError(f"invalid pack geometry: {error}") from error


@dataclass(frozen=True)
class BankEntry:
    """One expert's committed-cut keyframe frame plus its bound metadata."""

    payload: bytes  # federated_relora_state keyframe frame
    base_version: int
    scale_version: int
    state_checksum: str

    def __post_init__(self) -> None:
        if not isinstance(self.payload, bytes) or not self.payload:
            raise JoinPackSchemaError("bank entry payload must be non-empty bytes")
        if self.base_version < 0 or self.scale_version < 0:
            raise JoinPackSchemaError("bank entry versions must be non-negative")
        if not re.fullmatch(r"[0-9a-f]{64}", self.state_checksum or ""):
            raise JoinPackSchemaError("bank entry state checksum must be sha256 hex")

    def to_payload(self) -> dict[str, object]:
        return {
            "payload": self.payload,
            "base_version": int(self.base_version),
            "scale_version": int(self.scale_version),
            "state_checksum": str(self.state_checksum),
        }

    @classmethod
    def from_payload(cls, payload: Mapping[str, object]) -> "BankEntry":
        try:
            return cls(
                payload=payload["payload"],
                base_version=int(payload["base_version"]),
                scale_version=int(payload["scale_version"]),
                state_checksum=str(payload["state_checksum"]),
            )
        except (KeyError, TypeError, ValueError) as error:
            raise JoinPackSchemaError(f"invalid bank entry: {error}") from error


# The digest an extract records when the relays hold NO active assignment
# record: the fleet is running its launch (identity) mapping. Mirrors
# owner_assignment.GENESIS_PREV_DIGEST / fleet_checkpoint's genesis stamp.
# An EMPTY digest is never legal (Review B4 P0-3): "unknown" must be
# unrepresentable, or currentness silently skips the assignment axis.
GENESIS_ASSIGNMENT_DIGEST = "genesis"

# Pack SOURCE (STATELESS_FLEET track C, 2026-09-02). "wave" is the
# historical wave-shard extract/assemble path; "tracker" is a pack the
# syncer-side master tracker materialized from its own applier state
# (mesh/tracker/pack_export.py) -- consensus csrda references instead of
# one box's live trunk, NO wave commit behind it. A tracker pack binds a
# TRACKER CUT CID (deterministic digest over the lane roots + cursors at
# the cut, ``trk1-<sha256>``) in the commit_cid/final_cid slots and is
# served with its OWN FLEET_LATEST-equivalent record carrying the same
# CIDs and ``"source": "tracker"``. The trainer-side gate is FAIL-CLOSED:
# a tracker pack is refused at load AND at the currentness gate unless
# MESH_JOIN_ACCEPT_TRACKER_PACKS=1, and a tracker pack may never be
# validated against a wave record (or a wave pack against a tracker
# record) -- the two CID namespaces are disjoint by construction.
WAVE_SOURCE = "wave"
TRACKER_SOURCE = "tracker"
PACK_SOURCES = (WAVE_SOURCE, TRACKER_SOURCE)
ACCEPT_TRACKER_PACKS_ENV = "MESH_JOIN_ACCEPT_TRACKER_PACKS"
# Sentinel trunk_node/nodes for tracker packs: there is no contributing
# owner box. PackProvenance's wave invariants (trunk_node in nodes, sorted
# unique) hold for the one-element sentinel roster.
TRACKER_TRUNK_NODE = -1
# Tracker cut CIDs are EXACTLY ``trk1-<sha256 hex>``; commit and final are
# minted under different domains and must differ (Review track-C review).
# Always matched with fullmatch (``$`` alone admits a trailing newline).
TRACKER_CID_RE = re.compile(r"trk1-[0-9a-f]{64}")
TRACKER_CID_PREFIX = "trk1-"
# The cut domain lives HERE (not in mesh/tracker) so the loader can
# recompute a tracker pack's CIDs from its source_meta.cut and refuse a
# pack whose provenance CIDs do not derive from the cut it carries.
TRACKER_CUT_DOMAIN = "mesh-tracker-cut-v3"


def tracker_cut_cids(cut: Mapping[str, object]) -> tuple[str, str]:
    """(commit_cid, final_cid) for a canonical tracker cut payload."""
    canonical = json.dumps(dict(cut), sort_keys=True, separators=(",", ":"))
    commit = hashlib.sha256(
        f"{TRACKER_CUT_DOMAIN}|commit|{canonical}".encode()
    ).hexdigest()
    final = hashlib.sha256(
        f"{TRACKER_CUT_DOMAIN}|final|{canonical}".encode()
    ).hexdigest()
    return TRACKER_CID_PREFIX + commit, TRACKER_CID_PREFIX + final


def _is_tracker_cid(value: str) -> bool:
    return TRACKER_CID_RE.fullmatch(str(value)) is not None


def tracker_packs_accepted() -> bool:
    """The operator opt-in for tracker-sourced packs (default: refused)."""
    return os.environ.get(ACCEPT_TRACKER_PACKS_ENV, "0").strip() == "1"


@dataclass(frozen=True)
class PackProvenance:
    """What the pack is bound to; ``validate_currentness`` re-checks it.

    CSRDA lineage is bound MINIMALLY as (generation, completed_step,
    commit_cid): a committed final at that step is the one point the
    additive lanes are quiescent and equal fleet-wide, so cut identity is
    lineage identity for a pre-admission joiner. Full per-fragment lineage
    roots are the 1000-node catalog machine (FUTURE_SCALE_BACKLOG).
    """

    run_id: str
    generation: str
    completed_step: int
    commit_cid: str
    final_cid: str
    # Active owner assignment at the cut: digest + revision, and the
    # ownership block span the coverage arithmetic ran under. "genesis"/0
    # when the relays hold no record; never empty.
    assignment_digest: str
    assignment_revision: int
    node_span: int  # composers per physical node (ownership block span)
    layout_id: str  # fleet checkpoint layout identity (model/layout bind)
    owner_modulus: int
    owner_roster: int
    trunk_node: int
    nodes: tuple[int, ...]
    trunk_source: str  # rank-0 shard basename
    trunk_source_blake2b: str
    # False when the extractor was told --skip-shard-digest (drills only);
    # loaders refuse such packs without an explicit override.
    verified_shard_digest: bool
    # Pack source: WAVE_SOURCE (default; omitted from the payload so every
    # existing wave pack keeps its content digest byte-for-byte) or
    # TRACKER_SOURCE. ``source_meta`` is the source's own opaque, canonical
    # JSON metadata (tracker: lane roots, cursors, per-class key coverage,
    # fallback flags) -- bound under the content digest through this
    # payload, never interpreted by the validator. Must be empty for wave.
    source: str = WAVE_SOURCE
    source_meta: str = ""
    # The adapter product scaling the cut's experts were trained under (rsLoRA, 2026-09-21):
    # a joiner sealed on the other scaling would train adapters the owners fold at the wrong
    # scale. "classic" is omitted from the payload so every existing pack's content digest holds.
    adapter_scaling: str = "classic"
    # B19 token schedule state, canonical JSON and bound by the pack digest.
    # Empty preserves every legacy pack byte for byte.
    token_lr: str = ""
    gdn2_param_clamp: str = ""
    # EDA stamp is digest-bound; empty preserves historical GDN2 payloads.
    recurrent: str = ""

    def __post_init__(self) -> None:
        from mesh.model.gdn2_limits import assert_recurrent_backend_env
        assert_recurrent_backend_env(json.loads(self.recurrent) if self.recurrent else {})
        if self.recurrent:
            from mesh.model.gdn2_limits import recurrent_payload
            record = json.loads(self.recurrent)
            if recurrent_payload(record) != record:
                raise JoinPackSchemaError("invalid recurrent provenance stamp")
        if self.adapter_scaling not in ADAPTER_SCALINGS:
            raise JoinPackSchemaError(
                f"provenance adapter scaling {self.adapter_scaling!r} is not one of {ADAPTER_SCALINGS}"
            )
        if self.source not in PACK_SOURCES:
            raise JoinPackSchemaError(
                f"provenance source {self.source!r} is not one of {PACK_SOURCES}"
            )
        if self.source == WAVE_SOURCE and self.source_meta:
            raise JoinPackSchemaError(
                "wave-sourced provenance must not carry source_meta"
            )
        if self.source == TRACKER_SOURCE:
            if not self.source_meta:
                raise JoinPackSchemaError(
                    "tracker-sourced provenance requires source_meta (the "
                    "tracker cut description)"
                )
            if not _is_tracker_cid(self.commit_cid) or not _is_tracker_cid(
                self.final_cid
            ):
                raise JoinPackSchemaError(
                    "tracker-sourced provenance must bind tracker cut CIDs "
                    "(trk1-<64 hex>) in commit_cid/final_cid, never wave CIDs"
                )
            if self.commit_cid == self.final_cid:
                raise JoinPackSchemaError(
                    "tracker commit_cid and final_cid must differ (distinct "
                    "cut domains)"
                )
        elif self.commit_cid.startswith(TRACKER_CID_PREFIX) or (
            self.final_cid.startswith(TRACKER_CID_PREFIX)
        ):
            raise JoinPackSchemaError(
                "wave-sourced provenance carries a tracker cut CID; the two "
                "CID namespaces are disjoint"
            )
        if not self.run_id or not self.generation:
            raise JoinPackSchemaError("provenance requires run_id and generation")
        if not run_id_matches_generation(self.run_id, self.generation):
            raise JoinPackSchemaError(
                f"run id {self.run_id!r} does not belong to generation "
                f"{self.generation!r}"
            )
        if self.completed_step <= 0:
            raise JoinPackSchemaError("provenance completed_step must be positive")
        if not self.commit_cid:
            raise JoinPackSchemaError("provenance requires the fleet commit CID")
        if not self.final_cid:
            raise JoinPackSchemaError(
                "provenance requires the fleet final CID (a pack may only be "
                "cut from a fully finalized committed generation)"
            )
        if not self.assignment_digest:
            raise JoinPackSchemaError(
                "provenance requires the active assignment digest "
                f"({GENESIS_ASSIGNMENT_DIGEST!r} when the relays hold no "
                "record); an empty digest would disable assignment fencing"
            )
        if self.assignment_revision < 0:
            raise JoinPackSchemaError(
                "provenance assignment revision must be >= 0"
            )
        if self.node_span <= 0:
            raise JoinPackSchemaError("provenance node_span must be positive")
        if not self.layout_id:
            raise JoinPackSchemaError("provenance requires the layout id")
        if self.owner_modulus <= 0 or self.owner_roster <= 0:
            raise JoinPackSchemaError("provenance roster fields must be positive")
        if self.trunk_node not in self.nodes:
            raise JoinPackSchemaError("trunk node must be a contributing node")
        if tuple(sorted(set(self.nodes))) != tuple(self.nodes):
            raise JoinPackSchemaError("provenance nodes must be sorted and unique")

    def to_payload(self) -> dict[str, object]:
        payload: dict[str, object] = {
            "run_id": self.run_id,
            "generation": self.generation,
            "completed_step": int(self.completed_step),
            "commit_cid": self.commit_cid,
            "final_cid": self.final_cid,
            "assignment_digest": self.assignment_digest,
            "assignment_revision": int(self.assignment_revision),
            "node_span": int(self.node_span),
            "layout_id": self.layout_id,
            "owner_modulus": int(self.owner_modulus),
            "owner_roster": int(self.owner_roster),
            "trunk_node": int(self.trunk_node),
            "nodes": list(self.nodes),
            "trunk_source": self.trunk_source,
            "trunk_source_blake2b": self.trunk_source_blake2b,
            "verified_shard_digest": bool(self.verified_shard_digest),
        }
        if self.source != WAVE_SOURCE:
            # Only non-wave packs carry the source axis: a wave pack's
            # payload (and therefore its content digest) is unchanged.
            payload["source"] = self.source
            payload["source_meta"] = self.source_meta
        if self.recurrent:
            payload["recurrent"] = self.recurrent
        if self.gdn2_param_clamp:
            payload["gdn2_param_clamp"] = self.gdn2_param_clamp
        if self.token_lr:
            payload["token_lr"] = self.token_lr
        if self.adapter_scaling != "classic":
            payload["adapter_scaling"] = self.adapter_scaling
        return payload

    @classmethod
    def from_payload(cls, payload: Mapping[str, object]) -> "PackProvenance":
        try:
            return cls(
                recurrent=str(payload.get("recurrent", "")),
                gdn2_param_clamp=str(payload.get("gdn2_param_clamp", "")),
                token_lr=str(payload.get("token_lr", "")),
                source=str(payload.get("source", WAVE_SOURCE)),
                source_meta=str(payload.get("source_meta", "")),
                run_id=str(payload["run_id"]),
                generation=str(payload["generation"]),
                completed_step=int(payload["completed_step"]),
                commit_cid=str(payload["commit_cid"]),
                final_cid=str(payload["final_cid"]),
                assignment_digest=str(payload["assignment_digest"]),
                assignment_revision=int(payload["assignment_revision"]),
                node_span=int(payload["node_span"]),
                layout_id=str(payload["layout_id"]),
                owner_modulus=int(payload["owner_modulus"]),
                owner_roster=int(payload["owner_roster"]),
                trunk_node=int(payload["trunk_node"]),
                nodes=tuple(int(v) for v in payload["nodes"]),
                trunk_source=str(payload["trunk_source"]),
                trunk_source_blake2b=str(payload["trunk_source_blake2b"]),
                verified_shard_digest=bool(payload["verified_shard_digest"]),
                adapter_scaling=str(payload.get("adapter_scaling", "classic")),
            )
        except (KeyError, TypeError, ValueError) as error:
            raise JoinPackSchemaError(f"invalid provenance: {error}") from error


@dataclass
class JoinExtractV2:
    provenance: PackProvenance
    geometry: PackGeometry
    trunk: dict[str, torch.Tensor]
    trunk_manifest: dict[str, tuple[tuple[int, ...], str]]
    bank: dict[str, BankEntry]  # this node's off-node rows only
    owned_expert_ids: tuple[int, ...]  # the explicit holes (per layer)


@dataclass
class JoinPackV2:
    provenance: PackProvenance
    geometry: PackGeometry
    trunk: dict[str, torch.Tensor]
    trunk_manifest: dict[str, tuple[tuple[int, ...], str]]
    bank: dict[str, BankEntry]  # COMPLETE: one entry per enumerated key
    bank_root: str
    # Tracker packs only (track C): the EXACT fp32 tree-plane references for
    # tree-family trunk keys. The trunk carries ref_fp32.to(model dtype)
    # (what the model loads); a joiner seeds its plane references from
    # THIS field so the reference trajectory continues bit-exact instead
    # of from the narrowed params (a permanent low-bit offset otherwise).
    # Keys are a subset of the trunk, shapes equal, dtype fp32. Bound under
    # the content digest (never a free-floating payload key). Empty for
    # wave packs -- their payload is byte-identical to before.
    tree_refs_fp32: dict[str, torch.Tensor] = field(default_factory=dict)
    # The verified content digest of the payload this object was parsed
    # from ("" when constructed in memory). The currentness gate binds it
    # against the served record's content_digest for tracker packs.
    content_digest: str = ""


# ---------------------------------------------------------------------------
# Trunk schema
# ---------------------------------------------------------------------------


def classify_model_key(key: str) -> tuple[int, int, str] | None:
    """``None`` for a trunk key, ``(layer, expert, projection)`` for routed.

    Raises on any key that mentions experts but is not an exact routed
    projection weight -- the fail-closed replacement for the substring test.
    """
    match = ROUTED_KEY_RE.fullmatch(key)
    if match is not None:
        return (
            int(match.group(1)),
            int(match.group(2)),
            _PARAM_TO_PROJECTION[match.group(3)],
        )
    if ".experts." in key:
        raise JoinPackSchemaError(
            f"model key {key!r} mentions experts but does not match the exact "
            "routed schema layers.<L>.experts.<E>.<up|gate|down>_proj.weight"
        )
    return None


def split_model_state(
    model_state: Mapping[str, torch.Tensor],
) -> tuple[dict[str, torch.Tensor], dict[tuple[int, int, str], torch.Tensor]]:
    """Split a shard's model dict into (trunk, routed) under the exact schema."""
    trunk: dict[str, torch.Tensor] = {}
    routed: dict[tuple[int, int, str], torch.Tensor] = {}
    for key, value in model_state.items():
        if not torch.is_tensor(value):
            raise JoinPackSchemaError(
                f"model entry {key!r} is {type(value).__name__}, not a tensor"
            )
        location = classify_model_key(key)
        if location is None:
            trunk[key] = value
        else:
            routed[location] = value
    return trunk, routed


def trunk_manifest_of(
    trunk: Mapping[str, torch.Tensor],
) -> dict[str, tuple[tuple[int, ...], str]]:
    return {
        key: (tuple(int(dim) for dim in value.shape), str(value.dtype))
        for key, value in trunk.items()
    }


def model_trunk_manifest(
    model_state: Mapping[str, torch.Tensor],
) -> dict[str, tuple[tuple[int, ...], str]]:
    """The manifest a model's own non-routed keys demand of a pack.

    The joiner compares this against ``pack.trunk_manifest`` for EXACT
    equality before ``load_state_dict`` (which would silently cast a
    dtype mismatch).
    """
    manifest: dict[str, tuple[tuple[int, ...], str]] = {}
    for key, value in model_state.items():
        if classify_model_key(key) is None:
            manifest[key] = (
                tuple(int(dim) for dim in value.shape),
                str(value.dtype),
            )
    return manifest


def verify_trunk(
    trunk: Mapping[str, torch.Tensor],
    manifest: Mapping[str, tuple[tuple[int, ...], str]],
    *,
    require_finite: bool = True,
) -> None:
    """Exact two-way key/shape/dtype agreement (and finite floating values)."""
    missing = sorted(set(manifest) - set(trunk))
    extra = sorted(set(trunk) - set(manifest))
    if missing or extra:
        raise JoinPackIntegrityError(
            f"trunk/manifest key mismatch: {len(missing)} missing "
            f"(first: {missing[:3]}), {len(extra)} extra (first: {extra[:3]})"
        )
    for key, value in trunk.items():
        shape, dtype = manifest[key]
        if tuple(int(dim) for dim in value.shape) != tuple(shape):
            raise JoinPackIntegrityError(
                f"trunk key {key!r} shape {tuple(value.shape)} != manifest "
                f"{tuple(shape)}"
            )
        if str(value.dtype) != str(dtype):
            raise JoinPackIntegrityError(
                f"trunk key {key!r} dtype {value.dtype} != manifest {dtype}"
            )
        if require_finite and value.is_floating_point():
            if not bool(torch.isfinite(value.float()).all()):
                raise JoinPackIntegrityError(
                    f"trunk key {key!r} contains non-finite values"
                )


# ---------------------------------------------------------------------------
# Geometry + bank extraction from a schema-10 checkpoint shard
# ---------------------------------------------------------------------------


def _runtime_tensor(
    runtime_payload: Mapping[str, object],
    name: str,
    *,
    runtime_index: int,
) -> torch.Tensor:
    value = runtime_payload.get(name)
    if not torch.is_tensor(value):
        raise JoinPackSchemaError(
            f"runtime {runtime_index} checkpoint state is missing tensor "
            f"{name!r}"
        )
    return value


def build_geometry(
    model_state: Mapping[str, torch.Tensor],
    relora_payload: Mapping[str, object],
) -> PackGeometry:
    """Declared geometry from one shard, cross-checked model vs coordinator."""
    _trunk, routed = split_model_state(model_state)
    if not routed:
        raise JoinPackSchemaError(
            "shard holds no routed expert masters; cannot establish expert "
            "geometry (extracts must come from owner-node rank-0 shards)"
        )
    moe_layers = tuple(sorted({layer for layer, _eid, _proj in routed}))
    runtimes = relora_payload.get("runtimes")
    if not isinstance(runtimes, list) or not runtimes:
        raise JoinPackSchemaError("checkpoint has no federated ReLoRA runtimes")
    if len(runtimes) != len(moe_layers):
        raise JoinPackSchemaError(
            f"model exposes {len(moe_layers)} MoE layers but the checkpoint "
            f"has {len(runtimes)} ReLoRA runtimes"
        )
    first = runtimes[0]
    has_gate = "quant_alpha_gate" in first
    projections = ("up", "gate", "down") if has_gate else ("up", "down")
    n_experts = int(
        _runtime_tensor(first, "base_versions", runtime_index=0).numel()
    )
    carry_names = _carry_names(first)
    carry_width = sum(
        int(_runtime_tensor(first, name, runtime_index=0)[0].numel())
        for name in carry_names
    )
    matrix_numel: int | None = None
    for (layer, expert_id, projection), value in routed.items():
        if expert_id >= n_experts:
            raise JoinPackSchemaError(
                f"model expert layers.{layer}.experts.{expert_id} exceeds the "
                f"checkpoint's declared {n_experts} experts"
            )
        if projection == "gate" and not has_gate:
            raise JoinPackSchemaError(
                "model has gate projections but the checkpoint runtimes do not"
            )
        numel = int(value.numel())
        if matrix_numel is None:
            matrix_numel = numel
        elif numel != matrix_numel:
            raise JoinPackSchemaError(
                f"routed projection sizes disagree: {numel} vs {matrix_numel}"
            )
    assert matrix_numel is not None
    for runtime_index, runtime_payload in enumerate(runtimes):
        if ("quant_alpha_gate" in runtime_payload) != has_gate:
            raise JoinPackSchemaError(
                f"runtime {runtime_index} gate presence disagrees with runtime 0"
            )
        if _carry_names(runtime_payload) != carry_names:
            raise JoinPackSchemaError(
                f"runtime {runtime_index} carry configuration disagrees with "
                "runtime 0"
            )
        for name in ("base_versions", "scale_versions"):
            versions = _runtime_tensor(
                runtime_payload, name, runtime_index=runtime_index
            )
            if int(versions.numel()) != n_experts:
                raise JoinPackSchemaError(
                    f"runtime {runtime_index} {name} has {int(versions.numel())} "
                    f"entries, expected {n_experts}"
                )
            if bool((versions.to(torch.int64) < 0).any()):
                raise JoinPackSchemaError(
                    f"runtime {runtime_index} {name} contains negative versions"
                )
    contributor_count = int(relora_payload.get("owner_roster") or 0)
    if contributor_count <= 0:
        raise JoinPackSchemaError(
            "checkpoint does not declare owner_roster (logical composer count)"
        )
    return PackGeometry(
        moe_layers=moe_layers,
        n_experts=n_experts,
        projections=projections,
        matrix_numel=matrix_numel,
        carry_width=carry_width,
        contributor_count=contributor_count,
        scale_rows=(tuple(int(runtimes[0][name].shape[1]) for name in ("quant_alpha_up", "quant_alpha_dn"))
                    if runtimes[0]["quant_alpha_up"].ndim == 2 else None),
    )


def _carry_names(runtime_payload: Mapping[str, object]) -> tuple[str, ...]:
    if "carry_a_up" not in runtime_payload:
        return ()
    return (
        _CARRY_NAMES_GATE
        if "quant_alpha_gate" in runtime_payload
        else _CARRY_NAMES_NO_GATE
    )


def bank_row_binding(
    runtime_index: int,
    expert_id: int,
    base_version: int,
    state_checksum: str,
) -> str:
    """Mirror of ``FederatedReLoRACoordinator._bank_row_binding`` (v1).

    The serialization contract is versioned by the prefix string; a parity
    test pins this against the coordinator's implementation.
    """
    return hashlib.sha256(
        (
            "mesh-relora-bank-row-v1|"
            f"{int(runtime_index)}|{int(expert_id)}|"
            f"{int(base_version)}|{state_checksum}"
        ).encode()
    ).hexdigest()


def encode_bank_keyframe(
    codes: torch.Tensor,
    alphas: torch.Tensor,
    carry: torch.Tensor,
    *,
    base_version: int,
    scale_version: int,
    contributor_count: int,
    scale_rows: tuple[int, int] | None = None,
) -> BankEntry:
    """Frame one expert's committed-cut state exactly as a live owner would.

    ``new_version == base_version`` (honest, including 0 for never-folded
    experts) and the all ``-1`` contribution vector -- the state-lane
    bootstrap convention.
    """
    encoded = encode_federated_expert_state(
        torch.zeros_like(codes),
        codes,
        alphas,
        carry,
        kind="keyframe",
        base_version=-1,
        new_version=int(base_version),
        scale_version=int(scale_version),
        scale_rows=scale_rows,
        contribution_sequences=torch.full(
            (int(contributor_count),), -1, dtype=torch.int64
        ),
    )
    return BankEntry(
        payload=encoded.payload,
        base_version=int(base_version),
        scale_version=int(scale_version),
        state_checksum=encoded.state_checksum,
    )


def decode_bank_entry(
    wire_key: str,
    entry: BankEntry,
    geometry: PackGeometry,
) -> DecodedFederatedExpertState:
    """Fully decode and verify one pack keyframe against its bound metadata."""
    geometry.parse_wire_key(wire_key)
    expected_numel = geometry.matrix_count * geometry.matrix_numel
    try:
        decoded = decode_federated_expert_state(
            entry.payload,
            torch.zeros(expected_numel, dtype=torch.int8),
            expected_kind="keyframe",
            expected_base_version=-1,
            expected_new_version=entry.base_version,
            expected_state_checksum=entry.state_checksum,
            expected_alpha_count=geometry.alpha_count,
            expected_scale_rows=geometry.scale_rows,
            expected_carry_count=geometry.carry_width,
            expected_contributor_count=geometry.contributor_count,
        )
    except FederatedExpertStateError as error:
        raise JoinPackIntegrityError(
            f"bank entry {wire_key!r} failed keyframe decode: {error}"
        ) from error
    # Review B4 P1-5: the frame's own header fields must equal the entry's
    # bound metadata, and a pack frame must be a pure bootstrap keyframe --
    # no smuggled scale skew, restart side effects, or real contribution
    # sequences riding an otherwise-valid frame.
    if int(decoded.scale_version) != int(entry.scale_version):
        raise JoinPackIntegrityError(
            f"bank entry {wire_key!r} frame scale version "
            f"{int(decoded.scale_version)} != bound {int(entry.scale_version)}"
        )
    if bool(decoded.restart_after_apply):
        raise JoinPackIntegrityError(
            f"bank entry {wire_key!r} carries restart_after_apply; pack "
            "bootstrap keyframes must not trigger head restarts"
        )
    if decoded.contribution_sequences.numel() and not bool(
        (decoded.contribution_sequences.to(torch.int64) == -1).all()
    ):
        raise JoinPackIntegrityError(
            f"bank entry {wire_key!r} carries real contribution sequences; "
            "pack bootstrap keyframes use the all -1 vector"
        )
    return decoded


def extract_bank_entries(
    relora_payload: Mapping[str, object],
    *,
    geometry: PackGeometry,
    node: int,
    ranks_per_node: int,
) -> tuple[dict[str, BankEntry], tuple[int, ...]]:
    """This node's off-node bank rows as verified keyframe entries.

    Reads the schema-10 serialized consumer banks; every row must pass its
    binding checksum (identity + base_version + full-state checksum) before
    it is framed, so a mis-indexed alpha/carry read fails loudly here rather
    than shipping a poisoned bank. Returns the entries plus the explicit
    per-layer owned-expert hole list.
    """
    # Deliberately lazy: pulls in the full model module, which light callers
    # of load/validate never need.
    from mesh.model.federated_relora import _unpack_ternary_codes

    if int(relora_payload.get("schema_version", 0)) != 10:
        raise JoinPackSchemaError(
            "join extracts require a schema-10 federated ReLoRA checkpoint "
            "(off-node code banks present); got schema "
            f"{relora_payload.get('schema_version')!r}"
        )
    banks = relora_payload.get("offnode_code_banks")
    if not isinstance(banks, Mapping) or not banks:
        raise JoinPackSchemaError(
            "schema-10 checkpoint has no off-node code banks"
        )
    modulus = int(relora_payload.get("owner_modulus") or 0)
    if modulus <= 0:
        raise JoinPackSchemaError(
            "checkpoint does not declare owner_modulus"
        )
    if ranks_per_node <= 0:
        raise JoinPackSchemaError("ranks_per_node must be positive")
    expected_offnode = tuple(
        expert_id
        for expert_id in range(geometry.n_experts)
        if (expert_id % modulus) // ranks_per_node != node
    )
    offnode_set = set(expected_offnode)
    owned = tuple(
        expert_id
        for expert_id in range(geometry.n_experts)
        if expert_id not in offnode_set
    )
    if not expected_offnode:
        raise JoinPackSchemaError(
            f"node {node} would own every expert (modulus {modulus}); "
            "that is not an owner-fleet topology"
        )
    runtimes = relora_payload["runtimes"]
    packed_width = (geometry.matrix_numel + 3) // 4
    entries: dict[str, BankEntry] = {}
    for runtime_index in range(len(geometry.moe_layers)):
        runtime_payload = runtimes[runtime_index]
        bank = banks.get(str(runtime_index))
        if not isinstance(bank, Mapping):
            raise JoinPackSchemaError(
                f"off-node code banks missing runtime {runtime_index}"
            )
        expert_ids = tuple(int(v) for v in bank["expert_ids"])
        if expert_ids != expected_offnode:
            raise JoinPackIntegrityError(
                f"runtime {runtime_index} off-node coverage disagrees with "
                f"ownership arithmetic for node {node} (modulus {modulus}, "
                f"span {ranks_per_node}): checkpoint has {len(expert_ids)} "
                f"rows, expected {len(expected_offnode)}"
            )
        codes = bank["codes"]
        if not torch.is_tensor(codes) or codes.dtype != torch.uint8:
            raise JoinPackSchemaError(
                f"runtime {runtime_index} off-node codes are not packed uint8"
            )
        if tuple(codes.shape) != (
            len(expert_ids),
            geometry.matrix_count,
            packed_width,
        ):
            raise JoinPackSchemaError(
                f"runtime {runtime_index} packed codes shape "
                f"{tuple(codes.shape)} != "
                f"{(len(expert_ids), geometry.matrix_count, packed_width)}"
            )
        row_checksums = list(bank["row_checksums"])
        if len(row_checksums) != len(expert_ids):
            raise JoinPackSchemaError(
                f"runtime {runtime_index} has {len(row_checksums)} row "
                f"checksums for {len(expert_ids)} rows"
            )
        alpha_banks = []
        for projection in geometry.projections:
            alpha_bank = _runtime_tensor(
                runtime_payload,
                _PROJECTION_TO_ALPHA_KEY[projection],
                runtime_index=runtime_index,
            )
            if int(alpha_bank.shape[0]) != geometry.n_experts:
                # Alphas are local-id indexed in the live runtime; the pack
                # reads them by expert id, which is only the same thing under
                # full residency. Fail closed rather than guessing a mapping
                # (the binding checksum below would also catch it).
                raise JoinPackSchemaError(
                    f"runtime {runtime_index} "
                    f"{_PROJECTION_TO_ALPHA_KEY[projection]} has "
                    f"{int(alpha_bank.numel())} entries for "
                    f"{geometry.n_experts} experts; pack v2 requires "
                    "full-residency (expert-id == local-id) banks"
                )
            alpha_banks.append(alpha_bank.float())
        carry_factors = [
            _runtime_tensor(runtime_payload, name, runtime_index=runtime_index)
            for name in _carry_names(runtime_payload)
        ]
        for factor in carry_factors:
            if int(factor.shape[0]) != geometry.n_experts:
                raise JoinPackSchemaError(
                    f"runtime {runtime_index} carry factor rows "
                    f"{int(factor.shape[0])} != {geometry.n_experts} experts"
                )
        base_versions = _runtime_tensor(
            runtime_payload, "base_versions", runtime_index=runtime_index
        ).to(torch.int64)
        scale_versions = _runtime_tensor(
            runtime_payload, "scale_versions", runtime_index=runtime_index
        ).to(torch.int64)
        for row, expert_id in enumerate(expert_ids):
            row_codes = _unpack_ternary_codes(
                codes[row], geometry.matrix_numel
            ).reshape(-1)
            scale_rows = tuple(bank.shape[1] for bank in alpha_banks) if alpha_banks[0].ndim == 2 else None
            alphas = torch.cat([bank[expert_id].reshape(-1) for bank in alpha_banks])
            if carry_factors:
                carry = torch.cat(
                    [factor[expert_id].reshape(-1) for factor in carry_factors]
                )
            else:
                carry = torch.empty(0, dtype=torch.bfloat16)
            base_version = int(base_versions[expert_id])
            scale_version = int(scale_versions[expert_id])
            state_checksum = federated_expert_state_checksum(
                row_codes,
                alphas,
                carry,
                scale_version=scale_version,
                scale_rows=scale_rows,
            )
            binding = bank_row_binding(
                runtime_index, expert_id, base_version, state_checksum
            )
            if binding != str(row_checksums[row]):
                raise JoinPackIntegrityError(
                    f"bank row binding mismatch for runtime {runtime_index} "
                    f"expert {expert_id}: the checkpoint's serialized codes "
                    "do not bind to its restored alphas/carry/versions"
                )
            entry = encode_bank_keyframe(
                row_codes,
                alphas,
                carry,
                base_version=base_version,
                scale_version=scale_version,
                scale_rows=scale_rows,
                contributor_count=geometry.contributor_count,
            )
            assert entry.state_checksum == state_checksum
            entries[f"moe{runtime_index}.expert{expert_id}"] = entry
    return entries, owned


# ---------------------------------------------------------------------------
# Bank manifest / roots
# ---------------------------------------------------------------------------


def verify_bank_complete(
    bank: Mapping[str, BankEntry], geometry: PackGeometry
) -> None:
    """The enumerated roster must be covered exactly -- never inferred."""
    expected = geometry.wire_keys()
    missing = [key for key in expected if key not in bank]
    extra = sorted(set(bank) - set(expected))
    if missing:
        raise JoinPackIntegrityError(
            f"bank is missing {len(missing)} of {len(expected)} enumerated "
            f"experts; first missing: {missing[:4]}"
        )
    if extra:
        raise JoinPackIntegrityError(
            f"bank has {len(extra)} entries outside the enumerated roster; "
            f"first: {extra[:4]}"
        )


def bank_root_of(bank: Mapping[str, BankEntry]) -> str:
    """Order-independent root over (key, versions, checksum, frame bytes).

    This is the value all eight joiner ranks must agree on before training
    arms (the pack-scope stand-in for the full catalog-root protocol).
    The payload hash folds the frame's wire flags in (Review B4 P1-5):
    two banks agreeing on versions+state checksum but differing in frame
    flags (e.g. a restart bit) must produce different roots.
    """
    digest = hashlib.sha256()
    for wire_key in sorted(bank):
        entry = bank[wire_key]
        digest.update(
            (
                f"{wire_key}|{entry.base_version}|{entry.scale_version}|"
                f"{entry.state_checksum}|"
                f"{hashlib.sha256(entry.payload).hexdigest()}\n"
            ).encode()
        )
    return digest.hexdigest()


# ---------------------------------------------------------------------------
# Serialization (weights_only-safe)
# ---------------------------------------------------------------------------


def _manifest_to_payload(
    manifest: Mapping[str, tuple[tuple[int, ...], str]],
) -> dict[str, object]:
    return {
        key: [list(shape), str(dtype)] for key, (shape, dtype) in manifest.items()
    }


def _manifest_from_payload(
    payload: Mapping[str, object],
) -> dict[str, tuple[tuple[int, ...], str]]:
    manifest: dict[str, tuple[tuple[int, ...], str]] = {}
    for key, value in payload.items():
        try:
            shape, dtype = value
            manifest[str(key)] = (
                tuple(int(dim) for dim in shape),
                str(dtype),
            )
        except (TypeError, ValueError) as error:
            raise JoinPackSchemaError(
                f"invalid trunk manifest entry {key!r}: {error}"
            ) from error
    return manifest


def extract_to_payload(extract: JoinExtractV2) -> dict[str, object]:
    verify_trunk(extract.trunk, extract.trunk_manifest, require_finite=False)
    return {
        "join_extract": EXTRACT_SCHEMA,
        "provenance": extract.provenance.to_payload(),
        "geometry": extract.geometry.to_payload(),
        "trunk": dict(extract.trunk),
        "trunk_manifest": _manifest_to_payload(extract.trunk_manifest),
        "bank": {
            key: entry.to_payload() for key, entry in extract.bank.items()
        },
        "owned_expert_ids": list(extract.owned_expert_ids),
        "content_digest": content_digest(
            "join_extract",
            extract.provenance,
            extract.geometry,
            extract.trunk_manifest,
            extract.trunk,
            extract.bank,
        ),
    }


def _check_recurrent_transport(payload, provenance):
    if "gdn2_limits" not in payload:
        return  # provenance alone suffices for the digest-bound identity
    from mesh.model.gdn2_limits import recurrent_payload
    transported = recurrent_payload(payload["gdn2_limits"])
    bound = json.loads(provenance.recurrent) if provenance.recurrent else {}
    if transported != bound:
        raise JoinPackIntegrityError("recurrent transport stamp differs from digest-bound provenance")


def parse_extract(payload: Mapping[str, object]) -> JoinExtractV2:
    if payload.get("join_extract") != EXTRACT_SCHEMA:
        raise JoinPackSchemaError(
            f"not a schema-{EXTRACT_SCHEMA} join extract "
            f"(join_extract={payload.get('join_extract')!r})"
        )
    provenance = PackProvenance.from_payload(_require(payload, "provenance"))
    _check_recurrent_transport(payload, provenance)
    geometry = PackGeometry.from_payload(_require(payload, "geometry"))
    trunk = dict(_require(payload, "trunk"))
    manifest = _manifest_from_payload(_require(payload, "trunk_manifest"))
    verify_trunk(trunk, manifest, require_finite=False)
    bank = {
        str(key): BankEntry.from_payload(value)
        for key, value in _require(payload, "bank").items()
    }
    for wire_key in bank:
        geometry.parse_wire_key(wire_key)
    owned = tuple(int(v) for v in _require(payload, "owned_expert_ids"))
    expected_digest = content_digest(
        "join_extract", provenance, geometry, manifest, trunk, bank
    )
    if str(payload.get("content_digest")) != expected_digest:
        raise JoinPackIntegrityError(
            "join extract content digest mismatch (torn or edited file)"
        )
    # Review B4 P2-9: the hole list is DERIVED, never trusted. Ownership
    # arithmetic (the same formula extract_bank_entries enumerates with)
    # decides what this node owns; a self-declared list that disagrees is
    # a mis-built or doctored extract.
    computed_owned = tuple(
        expert_id
        for expert_id in range(geometry.n_experts)
        if (expert_id % provenance.owner_modulus) // provenance.node_span
        == provenance.trunk_node
    )
    if owned != computed_owned:
        raise JoinPackIntegrityError(
            f"extract declares {len(owned)} owned experts but ownership "
            f"arithmetic (modulus {provenance.owner_modulus}, span "
            f"{provenance.node_span}) assigns node {provenance.trunk_node} "
            f"{len(computed_owned)}; declared list is not trustworthy"
        )
    # The extract's coverage must be exactly "everything this node does not
    # own", per layer.
    owned_set = set(owned)
    expected_keys = {
        f"moe{ordinal}.expert{expert_id}"
        for ordinal in range(len(geometry.moe_layers))
        for expert_id in range(geometry.n_experts)
        if expert_id not in owned_set
    }
    if set(bank) != expected_keys:
        raise JoinPackIntegrityError(
            f"extract bank coverage ({len(bank)} rows) does not equal the "
            f"declared off-node set ({len(expected_keys)} rows) for node "
            f"{provenance.trunk_node}"
        )
    return JoinExtractV2(
        provenance=provenance,
        geometry=geometry,
        trunk=trunk,
        trunk_manifest=manifest,
        bank=bank,
        owned_expert_ids=owned,
    )


def verify_tree_refs_fp32(
    tree_refs: Mapping[str, torch.Tensor],
    trunk: Mapping[str, torch.Tensor],
    *,
    source: str,
) -> None:
    """tree_refs_fp32 contract: tracker packs only, keys within the trunk,
    fp32, shape-equal, finite."""
    if not tree_refs:
        return
    if source != TRACKER_SOURCE:
        raise JoinPackSchemaError(
            "tree_refs_fp32 is a tracker-pack field; a wave pack must not "
            "carry it"
        )
    for key, value in tree_refs.items():
        if not torch.is_tensor(value):
            raise JoinPackSchemaError(f"tree_refs_fp32[{key!r}] is not a tensor")
        if key not in trunk:
            raise JoinPackIntegrityError(
                f"tree_refs_fp32 names {key!r}, which is not a trunk key"
            )
        if value.dtype != torch.float32:
            raise JoinPackIntegrityError(
                f"tree_refs_fp32[{key!r}] is {value.dtype}, not float32"
            )
        if tuple(value.shape) != tuple(trunk[key].shape):
            raise JoinPackIntegrityError(
                f"tree_refs_fp32[{key!r}] shape {tuple(value.shape)} != trunk "
                f"{tuple(trunk[key].shape)}"
            )
        if not bool(torch.isfinite(value).all()):
            raise JoinPackIntegrityError(
                f"tree_refs_fp32[{key!r}] contains non-finite values"
            )


def pack_to_payload(pack: JoinPackV2) -> dict[str, object]:
    verify_trunk(pack.trunk, pack.trunk_manifest, require_finite=False)
    verify_bank_complete(pack.bank, pack.geometry)
    if pack.bank_root != bank_root_of(pack.bank):
        raise JoinPackIntegrityError("pack bank root does not match its bank")
    verify_tree_refs_fp32(
        pack.tree_refs_fp32, pack.trunk, source=pack.provenance.source
    )
    payload: dict[str, object] = {
        "join_pack": PACK_SCHEMA,
        "learner_only": True,
        "completed_step": int(pack.provenance.completed_step),
        "provenance": pack.provenance.to_payload(),
        "geometry": pack.geometry.to_payload(),
        "trunk": dict(pack.trunk),
        "trunk_manifest": _manifest_to_payload(pack.trunk_manifest),
        "bank": {key: entry.to_payload() for key, entry in pack.bank.items()},
        "bank_root": pack.bank_root,
        "content_digest": content_digest(
            "join_pack",
            pack.provenance,
            pack.geometry,
            pack.trunk_manifest,
            pack.trunk,
            pack.bank,
            extras=pack.tree_refs_fp32,
        ),
    }
    if pack.tree_refs_fp32:
        # Only tracker packs carry the key at all: a wave payload stays
        # byte-identical to the pre-track-C serialization.
        payload["tree_refs_fp32"] = dict(pack.tree_refs_fp32)
    return payload


def parse_pack(payload: Mapping[str, object]) -> JoinPackV2:
    if payload.get("join_pack") != PACK_SCHEMA:
        raise JoinPackSchemaError(
            f"not a schema-{PACK_SCHEMA} join pack "
            f"(join_pack={payload.get('join_pack')!r})"
        )
    if payload.get("learner_only") is not True:
        raise JoinPackSchemaError(
            "schema-2 join packs are learner-only; refusing a pack without "
            "the learner_only marker"
        )
    provenance = PackProvenance.from_payload(_require(payload, "provenance"))
    _check_recurrent_transport(payload, provenance)
    if int(payload.get("completed_step", -1)) != provenance.completed_step:
        raise JoinPackSchemaError(
            "pack completed_step disagrees with its provenance"
        )
    geometry = PackGeometry.from_payload(_require(payload, "geometry"))
    trunk = dict(_require(payload, "trunk"))
    manifest = _manifest_from_payload(_require(payload, "trunk_manifest"))
    verify_trunk(trunk, manifest, require_finite=False)
    bank = {
        str(key): BankEntry.from_payload(value)
        for key, value in _require(payload, "bank").items()
    }
    # (The replica-skew budget check lives in the ASSEMBLER, where the
    # merge stats exist; a stray copy here referenced an undefined
    # merge_stats and made every schema-2 pack parse raise NameError.)
    verify_bank_complete(bank, geometry)
    bank_root = str(payload.get("bank_root", ""))
    if bank_root != bank_root_of(bank):
        raise JoinPackIntegrityError("pack bank root does not match its bank")
    tree_refs_raw = payload.get("tree_refs_fp32") or {}
    if not isinstance(tree_refs_raw, Mapping):
        raise JoinPackSchemaError("tree_refs_fp32 must be a {name: tensor} map")
    tree_refs = {str(key): value for key, value in tree_refs_raw.items()}
    verify_tree_refs_fp32(tree_refs, trunk, source=provenance.source)
    expected_digest = content_digest(
        "join_pack", provenance, geometry, manifest, trunk, bank,
        extras=tree_refs,
    )
    if str(payload.get("content_digest")) != expected_digest:
        raise JoinPackIntegrityError(
            "join pack content digest mismatch (torn or edited file)"
        )
    if provenance.source == TRACKER_SOURCE:
        verify_tracker_cut(provenance, geometry)
    return JoinPackV2(
        provenance=provenance,
        geometry=geometry,
        trunk=trunk,
        trunk_manifest=manifest,
        bank=bank,
        bank_root=bank_root,
        tree_refs_fp32=tree_refs,
        content_digest=expected_digest,
    )


def verify_tracker_cut(
    provenance: PackProvenance, geometry: PackGeometry
) -> dict[str, object]:
    """A tracker pack's CIDs must DERIVE from the cut it carries.

    source_meta is opaque JSON under the content digest; its ``cut`` is the
    canonical payload the exporter minted commit/final from. Recompute
    both here and refuse any pack whose provenance CIDs, assignment
    digest, layout, geometry, step, run or generation disagree with the
    cut (a pack cannot claim one cut and carry another). Returns the cut.
    """
    try:
        meta = json.loads(provenance.source_meta)
    except ValueError as error:
        raise JoinPackIntegrityError(
            "tracker pack source_meta is not JSON"
        ) from error
    cut = meta.get("cut") if isinstance(meta, dict) else None
    if not isinstance(cut, dict) or not cut:
        raise JoinPackIntegrityError("tracker pack source_meta carries no cut")
    commit, final = tracker_cut_cids(cut)
    if (commit, final) != (provenance.commit_cid, provenance.final_cid):
        raise JoinPackIntegrityError(
            "tracker pack CIDs do not derive from its cut (commit/final "
            f"{provenance.commit_cid[:20]}../{provenance.final_cid[:20]}.. vs "
            f"recomputed {commit[:20]}../{final[:20]}..)"
        )
    bindings = {
        "generation": provenance.generation,
        "run_id": provenance.run_id,
        "completed_step": int(provenance.completed_step),
        "assignment_revision": int(provenance.assignment_revision),
        "assignment_digest": provenance.assignment_digest,
        "layout_id": provenance.layout_id,
        "geometry": geometry.to_payload(),
    }
    for key, want in bindings.items():
        if cut.get(key) != want:
            raise JoinPackIntegrityError(
                f"tracker pack cut.{key} ({cut.get(key)!r}) != provenance "
                f"({want!r})"
            )
    return cut


def _tensor_content_bytes(tensor: torch.Tensor) -> bytes:
    flat = tensor.detach().cpu().contiguous().reshape(-1)
    if flat.numel() == 0:
        return b""
    return flat.view(torch.uint8).numpy().tobytes()


def content_digest(
    kind: str,
    provenance: PackProvenance,
    geometry: PackGeometry,
    trunk_manifest: Mapping[str, tuple[tuple[int, ...], str]],
    trunk: Mapping[str, torch.Tensor],
    bank: Mapping[str, BankEntry],
    *,
    extras: Mapping[str, torch.Tensor] | None = None,
) -> str:
    """Deterministic identity of an artifact's CONTENT (not its file bytes).

    Used for idempotent publication: republishing identical content is a
    success; publishing different content at an existing path is a conflict.
    Excludes wall-clock and serialization details on purpose.

    ``extras`` (tracker packs' ``tree_refs_fp32``) is folded in AFTER the
    bank, only when non-empty -- an empty/absent extras map leaves every
    pre-existing wave digest unchanged (pinned by test).
    """
    digest = hashlib.sha256()

    def _chunk(data: bytes) -> None:
        digest.update(struct.pack("<Q", len(data)))
        digest.update(data)

    header = {
        "kind": kind,
        "schema": PACK_SCHEMA,
        "provenance": provenance.to_payload(),
        "geometry": geometry.to_payload(),
        "trunk_manifest": _manifest_to_payload(trunk_manifest),
    }
    _chunk(json.dumps(header, sort_keys=True).encode())
    for key in sorted(trunk):
        _chunk(key.encode())
        _chunk(_tensor_content_bytes(trunk[key]))
    for wire_key in sorted(bank):
        entry = bank[wire_key]
        _chunk(wire_key.encode())
        _chunk(
            f"{entry.base_version}|{entry.scale_version}|"
            f"{entry.state_checksum}".encode()
        )
        _chunk(entry.payload)
    if extras:
        _chunk(b"tree_refs_fp32")
        for key in sorted(extras):
            _chunk(key.encode())
            _chunk(str(extras[key].dtype).encode())
            _chunk(_tensor_content_bytes(extras[key]))
    return digest.hexdigest()


def save_payload_atomic(payload: Mapping[str, object], path: Path) -> str:
    """torch.save via tmp + fsync + rename + directory fsync; returns sha256."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Per-publisher unique tmp (Review B4 P1-8): two concurrent publishers
    # sharing one ".tmp" name interleave writes and rename a torn file.
    tmp = path.with_name(
        f"{path.name}.tmp.{os.getpid()}.{uuid.uuid4().hex[:8]}"
    )
    torch.save(dict(payload), tmp)
    with open(tmp, "rb") as handle:
        os.fsync(handle.fileno())
    tmp.replace(path)
    directory_fd = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(directory_fd)
    finally:
        os.close(directory_fd)
    sha = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 22), b""):
            sha.update(block)
    return sha.hexdigest()


def load_payload(path: str | Path) -> dict[str, object]:
    """weights_only load -- packs and extracts must never need pickle code."""
    return torch.load(Path(path), map_location="cpu", weights_only=True)


def load_extract(path: str | Path) -> JoinExtractV2:
    return parse_extract(load_payload(path))


def require_source_accepted(
    provenance: PackProvenance, *, accept_tracker: bool | None = None
) -> None:
    """Fail-closed source gate: tracker packs need the explicit opt-in.

    ``accept_tracker=None`` reads MESH_JOIN_ACCEPT_TRACKER_PACKS (the
    trainer's form); tools that KNOW they are handling a tracker pack pass
    ``True`` explicitly. Wave packs always pass.
    """
    if provenance.source != TRACKER_SOURCE:
        return
    accepted = tracker_packs_accepted() if accept_tracker is None else bool(
        accept_tracker
    )
    if not accepted:
        raise JoinPackSchemaError(
            "tracker-sourced join pack refused (fail-closed): the pack was "
            "materialized by the master tracker, not cut from a wave "
            f"commit; set {ACCEPT_TRACKER_PACKS_ENV}=1 to admit tracker "
            "packs on this box (STATELESS_FLEET track C)"
        )


def load_and_validate(
    path: str | Path,
    *,
    verify_payloads: bool = True,
    accept_tracker: bool | None = None,
) -> JoinPackV2:
    """Load a schema-2 pack and prove its manifests -- the ONLY trainer entry.

    ``verify_payloads=True`` (the default, and mandatory at publication)
    additionally decodes every bank keyframe against its bound metadata.
    A joiner may defer that to its install path, which decodes every frame
    anyway, but must then treat any install-time decode failure as fatal.

    ``accept_tracker`` (default: MESH_JOIN_ACCEPT_TRACKER_PACKS) gates
    tracker-sourced packs -- refused unless explicitly accepted.
    """
    pack = parse_pack(load_payload(path))
    require_source_accepted(pack.provenance, accept_tracker=accept_tracker)
    if verify_payloads:
        for wire_key, entry in pack.bank.items():
            decode_bank_entry(wire_key, entry, pack.geometry)
    return pack


# ---------------------------------------------------------------------------
# Currentness (round-2 B4+: pre-admission only, verify then abort)
# ---------------------------------------------------------------------------


def validate_currentness(
    provenance: PackProvenance,
    *,
    live_generation: str,
    latest_commit: Mapping[str, object] | None,
    accept_tracker: bool | None = None,
    pack_content_digest: str | None = None,
    pack_path: str | Path | None = None,
    resume_run_id: str | None = None,
    resume_step: int | None = None,
    adapter_scaling: str | None = None,
) -> None:
    """Abort unless the pack's bound cut is STILL the fleet's current final.

    ``adapter_scaling`` (rsLoRA, 2026-09-21): the joiner's sealed adapter product scaling;
    when given it must equal the scaling the pack's experts were trained under.

    OBJECT BINDING (track C round 2): when the served record names the
    pack object -- ``content_digest``, ``file``, ``sha256``, ``bytes``
    (tracker records always do) -- the caller must hand over the loaded
    pack's ``content_digest`` and its path, and every named field must
    match the bytes on disk. A record/pack pair that merely shares CIDs
    and assignment is not enough.

    Called immediately before admission (after the pack is fully loaded and
    verified, before the joiner installs banks or registers for state).
    ``latest_commit`` is the fleet's current committed record (the
    LATEST.json shape from px/fleet_checkpoint.py). Deliberately strict for
    the 20-node scope: the pack must bind the CURRENT final -- joining
    behind an advanced fleet requires the hydrating/catch-up machine and is
    refused here, matching the joinpack_refresh cadence that republishes a
    pack per committed cut.

    SOURCE AXIS (track C): the served record and the pack must agree on
    their source. A tracker pack is validated ONLY against a tracker-
    published record (``"source": "tracker"``, commit/final = tracker cut
    CIDs) and ONLY when MESH_JOIN_ACCEPT_TRACKER_PACKS=1 (or
    ``accept_tracker=True``); a wave pack is validated only against a wave
    record (no ``source`` field, or ``"wave"``). Every other axis below is
    then checked identically for both sources.

    RUN AXIS + RESUME-ROLL DOCTRINE (51f2 incident, 2026-09-03): a pack
    whose run is not the live generation's is refused as a dead timeline
    -- UNLESS the launch declared a predecessor resume cut and the pack IS
    that cut. At a resume roll the owners restore the predecessor's
    committed wave and the learners re-enter through the pack cut from
    that same wave (the live generation has committed nothing yet, so the
    served record still binds the predecessor's run). ``resume_run_id``
    and ``resume_step`` are the declaration (the caller reads them from
    MESH_FEDERATED_RELORA_RESUME_RUN_ID / _RESUME_STEP; this module never
    reads the environment). Admission of a cross-run pack requires ALL of:
    the pack is wave-sourced (the restored cut IS a wave; tracker packs
    never qualify), both declared, declared run id == pack run id,
    declared step == pack completed_step, AND every served-record axis
    below binding that same run id / completed_step / commit_cid /
    final_cid (plus layout, assignment and object binding, unchanged). A
    same-generation pack is unaffected by a well-formed declaration.
    """
    if adapter_scaling is not None and provenance.adapter_scaling != adapter_scaling:
        raise JoinPackCurrentnessError(
            f"pack experts were trained under adapter scaling {provenance.adapter_scaling!r}; "
            f"this joiner is sealed on {adapter_scaling!r}"
        )
    if not live_generation:
        raise JoinPackCurrentnessError(
            "no live fleet generation is known; refusing pre-admission"
        )
    if provenance.source == TRACKER_SOURCE:
        try:
            require_source_accepted(provenance, accept_tracker=accept_tracker)
        except JoinPackSchemaError as error:
            raise JoinPackCurrentnessError(str(error)) from error
    if latest_commit is not None:
        record_source = str(latest_commit.get("source", "") or WAVE_SOURCE)
        if record_source != provenance.source:
            raise JoinPackCurrentnessError(
                f"pack source {provenance.source!r} does not match the "
                f"served latest record's source {record_source!r}; a "
                "tracker pack admits only against a tracker-published "
                "record and a wave pack only against a wave commit record"
            )
    if not run_id_matches_generation(provenance.run_id, live_generation):
        _require_declared_predecessor_cut(
            provenance,
            live_generation=live_generation,
            resume_run_id=resume_run_id,
            resume_step=resume_step,
        )
    if latest_commit is None:
        raise JoinPackCurrentnessError(
            "no committed fleet checkpoint record is available; cannot prove "
            "the pack's cut is current"
        )
    latest_run = str(latest_commit.get("run_id", ""))
    if latest_run != provenance.run_id:
        raise JoinPackCurrentnessError(
            f"latest fleet commit belongs to run {latest_run!r}, pack to "
            f"{provenance.run_id!r}"
        )
    latest_step = int(latest_commit.get("completed_step", -1))
    if latest_step != provenance.completed_step:
        raise JoinPackCurrentnessError(
            f"pack is cut at step {provenance.completed_step} but the fleet's "
            f"current committed final is step {latest_step}; a stale pack "
            "must be refreshed, not admitted"
        )
    latest_commit_cid = str(latest_commit.get("commit_cid", ""))
    if latest_commit_cid != provenance.commit_cid:
        raise JoinPackCurrentnessError(
            f"pack binds commit CID {provenance.commit_cid!r} but the current "
            f"final at step {latest_step} is {latest_commit_cid!r} (rollback "
            "or divergent lineage)"
        )
    latest_final_cid = str(latest_commit.get("final_cid", ""))
    if latest_final_cid != provenance.final_cid:
        raise JoinPackCurrentnessError(
            f"pack binds final CID {provenance.final_cid!r} but the "
            f"current record carries {latest_final_cid!r}"
        )
    latest_layout = str(latest_commit.get("layout_id", ""))
    if latest_layout and latest_layout != provenance.layout_id:
        raise JoinPackCurrentnessError(
            f"pack binds layout {provenance.layout_id!r} but the current "
            f"record carries {latest_layout!r}"
        )
    # Assignment axis (Review B4 P0-3): NEVER skippable. Provenance
    # construction already refuses an empty digest; a latest record
    # without one is a genesis-era record and must say so explicitly.
    live_assignment = str(
        latest_commit.get("assignment_digest", "") or GENESIS_ASSIGNMENT_DIGEST
    )
    if live_assignment != provenance.assignment_digest:
        raise JoinPackCurrentnessError(
            f"pack binds assignment digest "
            f"{provenance.assignment_digest!r} but the live record "
            f"carries {live_assignment!r}"
        )
    live_revision = int(latest_commit.get("assignment_revision", 0) or 0)
    if live_revision != provenance.assignment_revision:
        raise JoinPackCurrentnessError(
            f"pack binds assignment revision {provenance.assignment_revision} "
            f"but the live record carries {live_revision}"
        )
    _bind_record_object(
        latest_commit,
        provenance=provenance,
        pack_content_digest=pack_content_digest,
        pack_path=pack_path,
    )


def _require_declared_predecessor_cut(
    provenance: PackProvenance,
    *,
    live_generation: str,
    resume_run_id: str | None,
    resume_step: int | None,
) -> None:
    """A cross-run pack passes the run axis ONLY as the declared resume cut.

    Fail-closed on every partial or mismatched declaration: no declaration,
    a run id without a step (or vice versa), a different predecessor, or
    the right predecessor at any step other than the declared one all keep
    the historical "dead timeline" refusal. The served-record checks in
    ``validate_currentness`` still run afterwards and bind the same
    run/step/commit/final, so a predecessor cut the fleet no longer serves
    (the live generation committed its own wave) is refused there.
    """
    dead = (
        f"pack run {provenance.run_id!r} is not part of live generation "
        f"{live_generation!r}; the pack is from a dead timeline"
    )
    # Review joingate review (2026-09-03) P1: the restored predecessor cut
    # is a WAVE by definition (the owners resumed from a committed wave);
    # a tracker-sourced pack has no wave commit behind it and can never be
    # that cut, opt-in or not.
    if provenance.source != WAVE_SOURCE:
        raise JoinPackCurrentnessError(
            dead + f" (a {provenance.source!r}-sourced pack can never be the "
            "restored predecessor wave; the resume-cut exception admits "
            "wave packs only)"
        )
    # Strict declaration: a real positive int (bool is an int subclass and
    # a float would coerce -- neither is a declared step).
    if (
        not resume_run_id
        or not isinstance(resume_step, int)
        or isinstance(resume_step, bool)
        or resume_step <= 0
    ):
        raise JoinPackCurrentnessError(
            dead + " (no predecessor resume cut is declared: admitting a "
            "cross-run pack requires BOTH the declared resume run id and "
            "the declared resume step)"
        )
    if provenance.run_id != resume_run_id:
        raise JoinPackCurrentnessError(
            dead + f" and not the declared predecessor run {resume_run_id!r}"
        )
    if provenance.completed_step != resume_step:
        raise JoinPackCurrentnessError(
            f"pack run {provenance.run_id!r} is the declared predecessor but "
            f"is cut at step {provenance.completed_step}, not the declared "
            f"resume cut {resume_step}; a predecessor pack admits ONLY at "
            "the exact resume cut (the pack is from a dead timeline)"
        )


def _bind_record_object(
    record: Mapping[str, object],
    *,
    provenance: PackProvenance,
    pack_content_digest: str | None,
    pack_path: str | Path | None,
) -> None:
    """The served record's object identity must be THIS pack's."""
    record_digest = str(record.get("content_digest", "") or "")
    record_file = str(record.get("file", "") or "")
    record_sha = str(record.get("sha256", "") or "")
    record_bytes = record.get("bytes")
    names_object = bool(record_digest or record_file or record_sha or record_bytes)
    if provenance.source == TRACKER_SOURCE and not names_object:
        raise JoinPackCurrentnessError(
            "tracker record names no pack object (content_digest/file/"
            "sha256/bytes); a tracker pack admits only against a record "
            "that binds the served object"
        )
    if not names_object:
        return  # a wave LATEST.json never names the pack object
    if record_digest:
        if not pack_content_digest:
            raise JoinPackCurrentnessError(
                "the served record binds a pack content digest but the "
                "caller supplied none; admission cannot bind the object"
            )
        if record_digest != pack_content_digest:
            raise JoinPackCurrentnessError(
                f"served record binds content digest {record_digest[:16]}.. "
                f"but the loaded pack is {pack_content_digest[:16]}.."
            )
    if record_file or record_sha or record_bytes:
        if pack_path is None:
            raise JoinPackCurrentnessError(
                "the served record names the pack file/sha256/bytes but the "
                "caller supplied no pack path; admission cannot bind the object"
            )
        path = Path(pack_path)
        if record_file and path.name != record_file:
            raise JoinPackCurrentnessError(
                f"served record names file {record_file!r} but the loaded pack "
                f"is {path.name!r}"
            )
        try:
            size = path.stat().st_size
        except OSError as error:
            raise JoinPackCurrentnessError(
                f"cannot stat the loaded pack {path}: {error}"
            ) from error
        if record_bytes is not None and int(record_bytes) != int(size):
            raise JoinPackCurrentnessError(
                f"served record says {int(record_bytes)} bytes but the loaded "
                f"pack is {size} bytes"
            )
        if record_sha:
            sha = hashlib.sha256()
            try:
                with open(path, "rb") as handle:
                    for block in iter(lambda: handle.read(1 << 22), b""):
                        sha.update(block)
            except OSError as error:
                # A transient EIO, or the file vanishing between stat and
                # read, is a RETRY for the join ladder (exit 96), never an
                # unhandled death: surface it as a currentness error.
                raise JoinPackCurrentnessError(
                    f"cannot read the loaded pack {path} for the record's "
                    f"sha256 binding: {error}"
                ) from error
            if sha.hexdigest() != record_sha:
                raise JoinPackCurrentnessError(
                    f"served record sha256 {record_sha[:16]}.. != the loaded "
                    f"pack's {sha.hexdigest()[:16]}.."
                )


def tree_refs_coverage(
    pack_refs: Mapping[str, object], live_keys,
) -> tuple[list[str], list[str]]:
    """Both-way coverage between a pack's ``tree_refs_fp32`` and the LIVE
    tree-plane reference keys: (pack_only, live_unseeded).

    Runs for EVERY tracker pack, including one whose ``tree_refs_fp32`` is
    empty (a fallback/base tree policy): empty refs with live tree planes
    means every live plane reference stays at its constructor-captured
    narrowed value -- ``live_unseeded`` names them all, and the trainer
    refuses unless the operator's partial override is set.
    """
    live = [str(k) for k in live_keys]
    pack = set(str(k) for k in pack_refs)
    live_set = set(live)
    return sorted(pack - live_set), sorted(k for k in live if k not in pack)


# ---------------------------------------------------------------------------
# Assembly (union of extracts -> one complete pack)
# ---------------------------------------------------------------------------


ADAPTER_SCALINGS = ("classic", "rslora")


def adapter_scaling_of_shard(relora_payload: Mapping[str, object] | None, env_value: str | None = None) -> str:
    """The adapter product scaling the cut's experts were trained under, from the shard's SAVED federated
    ReLoRA config (rsLoRA, 2026-09-21): never from the exporter's environment, which a separate ssh
    invocation does not carry. A pre-rsLoRA shard (no field) is classic. An environment value, when set,
    must agree; a disagreement is a mislabeled export and is refused."""
    config = (relora_payload or {}).get("config") if isinstance(relora_payload, Mapping) else None
    saved = str((config or {}).get("adapter_scaling", "classic")).strip().lower() if isinstance(config, Mapping) else "classic"
    if saved not in ADAPTER_SCALINGS:
        raise JoinPackSchemaError(f"shard config carries an unknown adapter scaling {saved!r}")
    env = (env_value or "").strip().lower()
    if env and env != saved:
        raise JoinPackSchemaError(
            f"MESH_FEDERATED_RELORA_ADAPTER_SCALING={env!r} disagrees with the shard's saved adapter scaling "
            f"{saved!r}: the pack is labelled from the checkpoint, not the exporter's environment"
        )
    return saved


def provenance_identity(provenance: PackProvenance) -> tuple[object, ...]:
    """The fields every contributing extract must agree on exactly."""
    lr_identity = ()
    if provenance.token_lr:
        lr_state = json.loads(provenance.token_lr)
        # Clocks/crossing steps may differ per box at the same committed cut.
        # Assembly selects one state with the maximum real max_seen.
        # The schedule identity and live multiplier must agree fleet-wide;
        # so must the live WD multiplier. Cumulative WD exposure is per-box
        # telemetry (owners and learners hold different groups, and each box
        # integrates its own clock), so it travels with the selected state and
        # is not an identity field.
        lr_identity = (lr_state["schedule_digest"], float(lr_state["lr_multiplier"]),
                       float(lr_state.get("wd_state", {}).get("multiplier", 1.0)))
    return (
        provenance.recurrent,
        provenance.gdn2_param_clamp,
        provenance.adapter_scaling,
        provenance.run_id,
        provenance.generation,
        provenance.completed_step,
        provenance.commit_cid,
        provenance.final_cid,
        provenance.assignment_digest,
        provenance.assignment_revision,
        provenance.node_span,
        provenance.layout_id,
        provenance.owner_modulus,
        provenance.owner_roster,
        provenance.verified_shard_digest,
    ) + lr_identity


def merge_extract_banks(
    accumulated: dict[str, BankEntry],
    extract: JoinExtractV2,
    stats: dict | None = None,
) -> int:
    """Union one extract's rows in; overlap resolves version-aware.

    Consumer banks are NOT step-synchronized: keyframe application is
    asynchronous (activation delay + WAN delivery), so two owners'
    checkpoints at the SAME committed cut can legally hold ADJACENT
    versions of a foreign expert's row (first seen live: b012 step-768
    cut, moe15.expert111). Resolution:
      - different (base, scale) versions -> keep the NEWER row (each pack
        row is independently version-anchored; the joiner installs with
        allow_version_jump=True, so newest is strictly best) and count it
        in stats["reconciled"];
      - SAME versions but different bytes/checksum -> FATAL. That is the
        real fork detector and it stays lethal.
    Returns the number of overlap rows verified byte-identical.
    """
    verified = 0
    for wire_key, entry in extract.bank.items():
        existing = accumulated.get(wire_key)
        if existing is None:
            accumulated[wire_key] = entry
            continue
        ev = (int(existing.base_version), int(existing.scale_version))
        nv = (int(entry.base_version), int(entry.scale_version))
        if ev != nv:
            if nv > ev:
                accumulated[wire_key] = entry
            if stats is not None:
                stats["reconciled"] = stats.get("reconciled", 0) + 1
                stats.setdefault("reconciled_keys", []).append(wire_key)
            continue
        if (
            existing.payload != entry.payload
            or existing.state_checksum != entry.state_checksum
        ):
            # Same-version byte skew between REPLICA rows is endemic in
            # live saves (in-flight apply/keyframe skew at the presave
            # boundary; observed on independent cuts 448 and 768 of
            # p8b-b017, different rows each time) and is SELF-HEALING for
            # a joiner: the owner's next patch mismatches base_checksum
            # and the repair-keyframe dance re-roots the row. Tolerance
            # is therefore deterministic, LOUD, and bounded: lowest-node
            # row wins (the accumulated entry, since extracts merge in
            # ascending node order); every event is recorded; the caller
            # enforces a skew budget and still fails on fork-scale
            # divergence (see assemble_pack).
            if stats is not None and stats.get("tolerate_replica_skew"):
                stats["skew_tolerated"] = stats.get("skew_tolerated", 0) + 1
                stats.setdefault("skew_keys", []).append(
                    (wire_key, ev, int(extract.provenance.trunk_node))
                )
                continue
            raise JoinPackIntegrityError(
                f"extracts disagree on bank row {wire_key!r} at the SAME "
                f"version {ev} "
                f"(node {extract.provenance.trunk_node} vs earlier extract); "
                "same-version byte divergence is a fork or a corrupt "
                "checkpoint"
            )
        verified += 1
    return verified


def assemble_pack(
    extracts: list[JoinExtractV2],
    *,
    tolerate_replica_skew: bool = False,
) -> tuple[JoinPackV2, int]:
    """Build the complete pack from >= 2 provenance-identical extracts.

    Returns (pack, overlap_rows_verified). The trunk comes deterministically
    from the LOWEST contributing node id.
    """
    if len(extracts) < 2:
        raise JoinPackSchemaError(
            "assembly requires extracts from at least two owner nodes: one "
            "node's extract cannot cover the experts that node itself owns"
        )
    identity = provenance_identity(extracts[0].provenance)
    geometry = extracts[0].geometry
    manifest = extracts[0].trunk_manifest
    nodes = sorted(extract.provenance.trunk_node for extract in extracts)
    if len(set(nodes)) != len(nodes):
        raise JoinPackSchemaError(f"duplicate extract nodes: {nodes}")
    for extract in extracts[1:]:
        if provenance_identity(extract.provenance) != identity:
            raise JoinPackIntegrityError(
                "extracts carry different provenance "
                f"(node {extract.provenance.trunk_node} vs node "
                f"{extracts[0].provenance.trunk_node}); all extracts must "
                "come from the same committed cut"
            )
        if extract.geometry != geometry:
            raise JoinPackIntegrityError(
                f"extract from node {extract.provenance.trunk_node} declares "
                "different expert geometry"
            )
        if extract.trunk_manifest != manifest:
            raise JoinPackIntegrityError(
                f"extract from node {extract.provenance.trunk_node} declares "
                "a different trunk schema"
            )
    trunk_node = nodes[0]
    trunk_extract = next(
        extract
        for extract in extracts
        if extract.provenance.trunk_node == trunk_node
    )
    bank: dict[str, BankEntry] = {}
    overlap = 0
    merge_stats: dict = {}
    if tolerate_replica_skew:
        merge_stats["tolerate_replica_skew"] = True
    for extract in sorted(extracts, key=lambda e: e.provenance.trunk_node):
        overlap += merge_extract_banks(bank, extract, stats=merge_stats)
    if merge_stats.get("reconciled"):
        # Loud, bounded: version skew is legal but never silent.
        _keys = merge_stats.get("reconciled_keys", [])
        print(
            "join_pack_version_reconciled="
            f"{merge_stats['reconciled']} keys={_keys[:8]}"
            + ("..." if len(_keys) > 8 else ""),
            flush=True,
        )
    _skew = merge_stats.get("skew_tolerated", 0)
    if _skew:
        # Bounded: fork-scale divergence still dies. >5% of the bank
        # diverging at same version is not save-boundary skew.
        _budget = max(8, len(bank) // 20)
        _keys = merge_stats.get("skew_keys", [])
        print(
            f"join_pack_replica_skew_tolerated={_skew} budget={_budget} "
            f"keys={_keys[:8]}" + ("..." if len(_keys) > 8 else ""),
            flush=True,
        )
        if _skew > _budget:
            raise JoinPackIntegrityError(
                f"same-version divergence on {_skew} rows exceeds the "
                f"replica-skew budget ({_budget}); refusing — this is "
                "fork-scale, not save-boundary skew"
            )
    verify_bank_complete(bank, geometry)
    provenance = replace(
        trunk_extract.provenance,
        trunk_node=trunk_node,
        nodes=tuple(nodes),
        # One clock for the cut: select the freshest contributing state.
        token_lr=max(extracts, key=lambda e: (
            int(json.loads(e.provenance.token_lr).get("max_seen") or 0)
            if e.provenance.token_lr else -1,
            -e.provenance.trunk_node,
        )).provenance.token_lr,
    )
    pack = JoinPackV2(
        provenance=provenance,
        geometry=geometry,
        trunk=trunk_extract.trunk,
        trunk_manifest=manifest,
        bank=bank,
        bank_root=bank_root_of(bank),
    )
    return pack, overlap


def pack_file_name(provenance: PackProvenance, content_digest_hex: str) -> str:
    """Content-addressed name: generation + step + CONTENT digest.

    Review B4 P1-8: the name must identify the object, not merely the cut
    -- two logically different packs at the same generation/step/commit
    must land at different paths, and a JOIN_LATEST pointer names exactly
    one of them.
    """
    if not re.fullmatch(r"[0-9a-f]{64}", content_digest_hex or ""):
        raise JoinPackSchemaError("pack_file_name requires the content digest")
    return (
        f"join_pack_v2_{provenance.generation}_"
        f"{provenance.completed_step:07d}_{content_digest_hex[:16]}.pt"
    )


# Dynamic inputs are committed B3.6 records, not a legacy file-pack pointer.
from mesh.runtime.join_control_pack import CommittedJoinPlan  # noqa: E402,F401
