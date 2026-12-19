"""Expert-bank snapshot: the fleet-side ground truth for the tracker's
expert lane (Phase C, STATELESS_FLEET.md §§2, 4.5, 5).

ONE file format shared by the extractor (scripts/tracker_banks_from_checkpoint.py),
the genesis loader (mesh/tracker/genesis.py ``MESH_TRACKER_GENESIS_BANKS`` /
``MESH_TRACKER_EXPERT_HALT_BANKS``) and the compare tool
(scripts/tracker_compare_banks.py) -- there is deliberately no second parser.

Where the bank lives in a committed shard (exact payload path)
--------------------------------------------------------------
Per rank shard ``stepckpt_r{rank}_{step:07d}.pt`` (sidecar + .fastblob,
mesh/runtime/fast_shard.py) the fleet save path stores

    payload["federated_relora"]                       # c_sweep:40887-40890
           ["schema_version"] == 10                   # federated_relora.py:10550
           ["owner_modulus"] / ["owner_roster"]       # :10555-10556
           ["offnode_code_banks"][str(runtime_index)] # :10559 <- _export_offnode_code_banks
                 {"expert_ids": [...],                #   :10531-10535
                  "codes": uint8 [rows, matrix_count, packed_width]  (2-bit ternary)
                  "row_checksums": [binding sha256 per row]}
           ["runtimes"][runtime_index]                # :10562 <- FederatedReLoRALayerRuntime.state_dict
                 "base_versions", "scale_versions"    #   federated_relora.py:1807-1808
                 "quant_alpha_up|gate|dn"             #   :1809-1810 / :1837
                 "carry_a_up", "carry_b_up", ...      #   :1856-1861 (canonical carry factors)
                 "a_up" [E, rank, d_in], "b_up" [E, inter, rank]  # :1832 (factor tensors -> matrix_numel)
    payload["federated_relora_async"]["restart_applied_versions"]
                                                      # federated_relora_async.py:3924-3927
                 [(layer_ordinal, expert_id, version), ...]  # the per-key restart watermark

The serialized CONSUMER rows are the authoritative bank content at a
committed cut (mesh/runtime/join_pack.py module docstring: equal versions
carry equal state checksums; every row carries a binding checksum over
identity + base_version + full state that is re-verified before framing).
Owners hold their OWN experts only as fp32 masters (``owned_masters``) whose
requantization may run AHEAD of the last published keyframe
(c_sweep:7114-7124 ``owner_rebuilt``), so an owner box's shard covers every
expert EXCEPT the ones it owns. A LEARNER box (owns nothing: every expert
is off-node, federated_relora.py:10395-10405) covers the full universe from
ONE shard. See ``infer_node`` / ``merge_snapshots``.

Wire keys are ``moe{runtime_ordinal}.expert{id}`` (ExpertStateKey with
``layer_ordinal`` = the MoE runtime ordinal, c_sweep:23201), exactly
``PackGeometry.wire_keys()``.

Snapshot payload (torch.save; ``weights_only=True``-loadable: tensors,
bytes, ints, strs, lists, dicts only)::

    {"schema": 2, "kind": "mesh-tracker-expert-banks",
     "run_id": str, "generation": str, "completed_step": int,
     "geometry": PackGeometry.to_payload(), "moe_layers_synthetic": bool,
     "owner_modulus": int, "owner_roster": int, "node_span": int,
     "assignment_revision": int,
     "sources": [{"node": int, "rank": int, "shard": str, "blake2b": str,
                  "box": str, "box_kind": "node" | "label",  # REQUIRED box identity
                  "node_id": int,              # physical node id from the commit record (-1 = none)
                  "committed": bool,           # a finalized commit record NAMES this shard
                  "commit_cid": str,           # that record's commit cid ("" = uncommitted)
                  "shard_digest_verified": bool,  # blake2b re-proved vs the record
                  "ranks_verified": bool,      # every rank shard of the node agreed
                  "origin": "" | "genesis-step0"}],  # "" = a shard cut; genesis-step0 =
                                             #   the trainer's STEP-0 genesis export
                                             #   (mesh/tracker/genesis_export.py): NO
                                             #   commit record exists yet by definition;
                                             #   completed_step MUST be 0, committed MUST
                                             #   be false, and the genesis loader admits
                                             #   it ONLY under MESH_TRACKER_GENESIS_STEP0=1
     "coverage": None | {"boxes": [box identities], "min_boxes": int,  # merge only
                         "single_source": int, "single_source_keys": [wire keys],
                         "single_source_allowed": bool,             # stamped override
                         "committed": bool,                         # AND over inputs
                         "mixed_provenance_allowed": bool},         # stamped override
     "holders": {wire_key: [box ids that HELD the selected (version, checksum)]},
                                             # REQUIRED for every bank row; a single
                                             # extraction: [its own box]; a merge
                                             # recomputes coverage from these
     "roster": [wire keys], "missing": [wire keys absent from "bank"],
     "bank": {wire_key: {"payload": keyframe bytes, "base_version": int,
                         "scale_version": int, "state_checksum": str,
                         "last_restart_version": int, "writer_term": int,
                         "assignment_revision": int, "source_node": int}}}

Each bank row is the join-pack keyframe frame (``encode_bank_keyframe``:
the SAME encoder a live owner serves, new_version == base_version, all
``-1`` contribution vector) and decodes through the ONE decoder
(``decode_bank_entry`` -> ``decode_federated_expert_state``), which
re-verifies the state checksum -- a wrong read can never produce a valid
row.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field

import torch

from mesh.runtime import join_pack as jp
from mesh.runtime.federated_relora_state import DecodedFederatedExpertState
from mesh.runtime.fleet_generation import run_id_matches_generation

# 2: sources carry a REQUIRED box identity (box + box_kind + node_id) and
#    committed provenance; coverage records carry committed /
#    mixed_provenance_allowed. Schema-1 files (label-space provenance,
#    Review r3) never load.
# 3: every bank row carries its HOLDER SET (the box ids that held the
#    selected (version, checksum)); merges recompute coverage from holder
#    sets, so a merged input can never launder single-holder rows into
#    multi-box coverage (Review r5 #7). Schema-2 files never load.
BANKS_SCHEMA = 3
BANKS_KIND = "mesh-tracker-expert-banks"

# The ONE env that admits uncommitted (committed=false) bank snapshots --
# in the genesis loader (S0 / S1 halt) and in a merge mixing committed
# with uncommitted inputs. Default: refuse, loudly.
ALLOW_UNCOMMITTED_ENV = "MESH_TRACKER_BANKS_ALLOW_UNCOMMITTED"
# The ONE env that admits snapshots whose shard digest was NOT re-proved
# against the commit record (--skip-shard-digest) in the genesis loader.
ALLOW_UNVERIFIED_DIGEST_ENV = "MESH_TRACKER_BANKS_ALLOW_UNVERIFIED_DIGEST"


def uncommitted_allowed() -> bool:
    return os.environ.get(ALLOW_UNCOMMITTED_ENV, "").strip() == "1"


def unverified_digest_allowed() -> bool:
    return os.environ.get(ALLOW_UNVERIFIED_DIGEST_ENV, "").strip() == "1"


# The trainer's STEP-0 genesis export origin (mesh/tracker/genesis_export.py).
# A snapshot whose EVERY source carries it is a step-0 cut with no commit
# record behind it BY DEFINITION (the first wave has not happened); the
# genesis loader admits it only under MESH_TRACKER_GENESIS_STEP0=1 and the
# committed / shard-digest laws are replaced by the export manifest's own
# stamp (sha256 + bytes of the file, generation, run id, step 0).
GENESIS_STEP0_ORIGIN = "genesis-step0"
GENESIS_STEP0_ENV = "MESH_TRACKER_GENESIS_STEP0"
_SOURCE_ORIGINS = ("", GENESIS_STEP0_ORIGIN)


def genesis_step0_allowed() -> bool:
    return os.environ.get(GENESIS_STEP0_ENV, "").strip() == "1"


class BankSnapshotError(ValueError):
    """A bank snapshot (or the shard it is cut from) violates the contract."""


# Source-record flags that MUST parse as booleans (Review r2 #4: generic
# truthiness read the string "false" as True).
_SOURCE_BOOL_FIELDS = ("ranks_verified", "committed", "shard_digest_verified")


def _strict_bool(value: object, *, name: str) -> bool:
    """Booleans only: bool, 0/1, or the strings true/false/1/0 (any case).
    Anything else refuses -- a provenance flag is never guessed."""
    if isinstance(value, bool):
        return value
    if isinstance(value, int) and value in (0, 1):
        return bool(value)
    if isinstance(value, str):
        text = value.strip().lower()
        if text in ("true", "1"):
            return True
        if text in ("false", "0"):
            return False
    raise BankSnapshotError(
        f"{name} must be a boolean, got {value!r} ({type(value).__name__})"
    )


_BOX_KINDS = ("node", "label")


def source_box_identity(source: Mapping[str, object]) -> str:
    """The distinct BOX a source record was cut on, in ONE namespace: the
    ``box`` string -- ``fleet-node{N}`` derived from the physical node id
    of the commit record that names the shard (``box_kind=node``; a
    derivable id always wins, the extractor refuses a disagreeing --box),
    or the operator's ``--box`` label for an uncommitted cut, whose id
    cannot be derived (``box_kind=label``; the shard payload carries no
    node id). A source without a box identity refuses. The two kinds are
    provenance, not separate namespaces: a merge admits labeled cuts next
    to derived ones only under MESH_TRACKER_BANKS_ALLOW_UNCOMMITTED=1, and
    an operator who labels box N's uncommitted cut ``fleet-node{N}`` makes
    it count ONCE with box N's committed cut (Review r3 / Review r3 #7)."""
    kind = str(source.get("box_kind", "") or "")
    box = str(source.get("box", "") or "")
    if kind not in _BOX_KINDS or not box:
        raise BankSnapshotError(
            "source record carries no box identity (box_kind must be one of "
            f"{_BOX_KINDS} with a non-empty box); got box_kind={kind!r} "
            f"box={box!r}"
        )
    return box


@dataclass(frozen=True)
class BankSlotSpec:
    """One expert's committed-cut state plus the applier's slot metadata.

    ``binding`` is the schema-10 row binding (``join_pack.bank_row_binding``
    = sha256 over runtime ordinal | expert id | base_version | state
    checksum, federated_relora.py:10407-10427) that the checkpoint carried
    and ``extract_bank_entries`` verified. It travels with the row so every
    consumer can re-prove the row belongs to ITS wire key -- two valid rows
    swapped between experts can never seed a slot.
    """

    entry: jp.BankEntry
    binding: str
    last_restart_version: int = 0
    writer_term: int = 0
    assignment_revision: int = 0
    source_node: int = -1
    restart_rewarm_steps: int = 0

    def __post_init__(self) -> None:
        for name in ("last_restart_version", "writer_term", "assignment_revision", "restart_rewarm_steps"):
            if int(getattr(self, name)) < 0:
                raise BankSnapshotError(f"bank slot {name} must be non-negative")
        if not re.fullmatch(r"[0-9a-f]{64}", str(self.binding or "")):
            raise BankSnapshotError("bank slot binding must be sha256 hex")

    def verify_binding(self, key: str) -> None:
        """The row must bind to THIS wire key at its version/checksum."""
        match = jp.WIRE_KEY_RE.fullmatch(str(key))
        if match is None:
            raise BankSnapshotError(f"malformed bank wire key {key!r}")
        expected = jp.bank_row_binding(
            int(match.group(1)), int(match.group(2)), self.version, self.checksum
        )
        if expected != self.binding:
            raise BankSnapshotError(
                f"bank row {key!r} binding does not reproduce for this expert "
                "identity (row swapped between wire keys, or metadata from "
                "another snapshot)"
            )

    @property
    def version(self) -> int:
        return int(self.entry.base_version)

    @property
    def scale_version(self) -> int:
        return int(self.entry.scale_version)

    @property
    def checksum(self) -> str:
        return str(self.entry.state_checksum)

    def to_payload(self) -> dict[str, object]:
        out = self.entry.to_payload()
        out.update(
            {
                "binding": str(self.binding),
                "last_restart_version": int(self.last_restart_version),
                "restart_rewarm_steps": int(self.restart_rewarm_steps),
                "writer_term": int(self.writer_term),
                "assignment_revision": int(self.assignment_revision),
                "source_node": int(self.source_node),
            }
        )
        return out

    @classmethod
    def from_payload(cls, payload: Mapping[str, object]) -> "BankSlotSpec":
        try:
            return cls(
                entry=jp.BankEntry.from_payload(payload),
                binding=str(payload["binding"]),
                last_restart_version=int(payload.get("last_restart_version", 0)),
                restart_rewarm_steps=int(payload.get("restart_rewarm_steps", 0)),
                writer_term=int(payload.get("writer_term", 0)),
                assignment_revision=int(payload.get("assignment_revision", 0)),
                source_node=int(payload.get("source_node", -1)),
            )
        except (jp.JoinPackError, KeyError, TypeError, ValueError) as error:
            raise BankSnapshotError(f"invalid bank slot: {error}") from error


@dataclass
class BankSnapshot:
    run_id: str
    generation: str
    completed_step: int
    geometry: jp.PackGeometry
    owner_modulus: int
    owner_roster: int
    node_span: int
    assignment_revision: int = 0
    moe_layers_synthetic: bool = False
    sources: list[dict[str, object]] = field(default_factory=list)
    slots: dict[str, BankSlotSpec] = field(default_factory=dict)
    # Merge coverage record (None for a single extraction): which distinct
    # boxes contributed, the minimum per-key box count, the single-source
    # keys and whether an explicit override admitted them.
    coverage: dict[str, object] | None = None
    # Per row: the box ids that HELD this exact (version, checksum) -- the
    # ground truth every merge recomputes coverage from.
    holders: dict[str, list[str]] = field(default_factory=dict)

    # ------------------------------------------------------------ roster --
    @property
    def roster(self) -> tuple[str, ...]:
        return tuple(self.geometry.wire_keys())

    @property
    def missing(self) -> tuple[str, ...]:
        return tuple(key for key in self.roster if key not in self.slots)

    def is_complete(self) -> bool:
        return not self.missing

    @property
    def ranks_verified(self) -> bool:
        """True iff EVERY source shard was cross-checked against all of its
        node's rank shards (the extractor's default); a --skip-verify-ranks
        extraction stamps False and the genesis loader refuses it unless
        explicitly allowed. Parsed strictly: an absent flag is False, a
        non-boolean refuses."""
        return bool(self.sources) and all(
            _strict_bool(source.get("ranks_verified", False), name="ranks_verified")
            for source in self.sources
        )

    @property
    def committed(self) -> bool:
        """True iff EVERY source shard is named by a finalized fleet commit
        record (the extractor's ``committed`` stamp; an uncommitted /
        --allow-uncommitted cut stamps False)."""
        return bool(self.sources) and all(
            _strict_bool(source.get("committed", False), name="committed")
            for source in self.sources
        )

    @property
    def shard_digest_verified(self) -> bool:
        """True iff EVERY source shard's blake2b (and fastblob pair) was
        re-proved against the commit record that names it (the extractor's
        default; --skip-shard-digest stamps False)."""
        return bool(self.sources) and all(
            _strict_bool(
                source.get("shard_digest_verified", False),
                name="shard_digest_verified",
            )
            for source in self.sources
        )

    def boxes(self) -> tuple[str, ...]:
        """Distinct box identities across the sources (see
        ``source_box_identity``)."""
        return tuple(sorted({source_box_identity(s) for s in self.sources}))

    @property
    def origin(self) -> str:
        """``GENESIS_STEP0_ORIGIN`` iff EVERY source is a trainer step-0
        genesis export; ``""`` (a shard cut) otherwise. A mix never loads
        or merges (``from_payload`` / ``merge_snapshots`` refuse)."""
        if not self.sources:
            return ""
        origins = {str(s.get("origin", "") or "") for s in self.sources}
        if origins == {GENESIS_STEP0_ORIGIN}:
            return GENESIS_STEP0_ORIGIN
        return ""

    def holders_digest(self) -> str:
        """sha256 over the canonical per-row holder sets: the snapshot's
        own stamp (``holders_digest`` in the payload), re-proved at load,
        so an aggregate-preserving per-row edit (two rows' holder sets
        swapped) refuses without the stamp being rewritten too. Not part
        of ``identity()`` (S0/S1 holder sets legitimately differ)."""
        canonical = json.dumps(
            {str(k): sorted(str(b) for b in v) for k, v in self.holders.items()},
            sort_keys=True,
            separators=(",", ":"),
        )
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def check_holders_against_coverage(self) -> None:
        """The coverage record is a function of the holder sets (Review r7):
        a record that disagrees with them was rewritten. Applied at load
        and to every merge input."""
        if self.coverage is None:
            return
        derived_single = sorted(key for key, held in self.holders.items() if len(held) < 2)
        derived_boxes = sorted(set().union(*self.holders.values())) if self.holders else []
        derived_min = min((len(h) for h in self.holders.values()), default=0)
        if (
            self.coverage["single_source_keys"] != derived_single
            or self.coverage["single_source"] != len(derived_single)
            or self.coverage["boxes"] != derived_boxes
            or self.coverage["min_boxes"] != derived_min
        ):
            raise BankSnapshotError(
                "bank snapshot coverage record disagrees with its per-row "
                "holder sets (single-source keys / boxes / min_boxes); the "
                "record was rewritten after the merge"
            )

    def coverage_digest(self) -> str:
        """sha256 over the canonical JSON of the coverage record (``null``
        for a single extraction -- so the PRESENCE of the record is part
        of the digest: deleting it changes the identity too)."""
        canonical = json.dumps(self.coverage, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def provenance_digest(self) -> str:
        """sha256 over the coverage record PLUS the set of physical boxes
        the sources name. Bound into ``identity()`` so a coverage record
        rewritten (or removed) after the fact, or a source re-attributed
        to another box, changes the identity the genesis/halt cross-check
        compares -- S0 and S1 must be cuts of the SAME boxes;
        ``bank_root`` stays bank-bytes only. Deliberately NOT included:
        shard names / digests / steps (S0 and S1 are different cuts); the
        committed / ranks_verified / shard_digest_verified flags (each is
        gated by its own explicit env in the genesis loader; binding them
        here would make those overrides unusable when only one of the two
        cuts carries a flag); and the per-row HOLDER SETS -- a legitimate
        S0/S1 pair differs there whenever one box lags on one key at one
        cut (the merge's ``reconciled`` case), and that must not refuse
        the identity cross-check. Holder-set forgery is defended at load
        instead: ``from_payload`` refuses a coverage record that disagrees
        with the holder sets (Review r7)."""
        # The box identity alone (a labeled uncommitted cut of box N carries
        # node_id -1 while its committed twin carries N; they are ONE box).
        sources = sorted({source_box_identity(source) for source in self.sources})
        # The coverage record MINUS its provenance flags (committed /
        # mixed_provenance_allowed): those are the same env-gated class as
        # the source flags above and must stay out for the same reason.
        # Everything else in the record (boxes, min_boxes, single-source
        # keys and override) is bound; the record's PRESENCE is bound too.
        coverage = (
            None
            if self.coverage is None
            else {
                k: v for k, v in self.coverage.items()
                if k not in ("committed", "mixed_provenance_allowed")
            }
        )
        canonical = json.dumps(
            {"coverage": coverage, "sources": sources},
            sort_keys=True,
            separators=(",", ":"),
        )
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def identity(self) -> dict[str, object]:
        """The cut-independent identity two snapshots of ONE run must share
        (genesis vs halt): run, generation, geometry core, ownership
        arithmetic, and the PROVENANCE regime (same boxes, same flags,
        same coverage overrides) -- an S0 admitted by override compared
        against a fully covered S1 is a provenance inconsistency, refused."""
        return {
            "run_id": self.run_id,
            "generation": self.generation,
            "n_experts": self.geometry.n_experts,
            "projections": tuple(self.geometry.projections),
            "matrix_numel": self.geometry.matrix_numel,
            "carry_width": self.geometry.carry_width,
            "contributor_count": self.geometry.contributor_count,
            "runtimes": len(self.geometry.moe_layers),
            "owner_modulus": self.owner_modulus,
            "owner_roster": self.owner_roster,
            "node_span": self.node_span,
            "roster": self.roster,
            "provenance_digest": self.provenance_digest(),
        }

    def core_identity(self) -> dict[str, object]:
        """``identity()`` WITHOUT the provenance regime: run, generation,
        geometry core, ownership arithmetic, roster. The identity a step-0
        genesis export (ONE designated box, stamped by its manifest) shares
        with a later multi-owner merged cut of the same run -- their
        provenance regimes differ by construction (Review genesis0 r1
        blocker), so the S0/S1 cross-check for a genesis origin compares
        this and says so."""
        core = {
            k: v for k, v in self.identity().items() if k != "provenance_digest"
        }
        # The EXACT physical MoE layer set (Review genesis0 r2 HIGH): wire
        # keys are ordinal-based, so [1,3] and [2,4] share a roster; the
        # genesis export knows the physical layers (from the model keys)
        # and so does a merged owner cut (masters present) -- a synthetic
        # (learner-only) cut cannot vouch for them and is refused by the
        # genesis-origin halt law.
        core["moe_layers"] = tuple(int(layer) for layer in self.geometry.moe_layers)
        core["moe_layers_synthetic"] = bool(self.moe_layers_synthetic)
        return core

    def versions(self) -> dict[str, int]:
        return {key: slot.version for key, slot in self.slots.items()}

    def halt_targets(self) -> dict[str, tuple[int, str]]:
        """Per-key (version, checksum) with every row DECODED and
        binding-verified first -- a halt file must prove its rows exactly
        like a genesis file (a corrupt S1 row must never become a
        ceiling)."""
        out: dict[str, tuple[int, str]] = {}
        for key in sorted(self.slots):
            slot = self.slots[key]
            slot.verify_binding(key)
            decoded = self.decode(key)
            out[key] = (int(slot.version), str(decoded.state_checksum))
        return out

    def bank_entries(self) -> dict[str, jp.BankEntry]:
        return {key: slot.entry for key, slot in self.slots.items()}

    def bank_root(self) -> str:
        """join_pack ``bank_root_of`` over the held rows; an incomplete
        snapshot is flagged so it can never compare equal to a complete one
        (the tracker applier's ``_flag_incomplete`` convention)."""
        root = jp.bank_root_of(self.bank_entries())
        missing = self.missing
        if missing:
            return f"incomplete:{len(missing)}:{root}"
        return root

    # ------------------------------------------------------------ decode --
    def decode(self, key: str) -> DecodedFederatedExpertState:
        """Fully decode + verify one row through the ONE decoder path."""
        slot = self.slots[key]
        try:
            return jp.decode_bank_entry(key, slot.entry, self.geometry)
        except jp.JoinPackError as error:
            raise BankSnapshotError(str(error)) from error

    def genesis_bank(self) -> dict[str, dict[str, object]]:
        """The ``ExpertBankApplier(genesis_bank=...)`` input: every row
        decoded (checksum re-verified) into the applier's slot fields."""
        out: dict[str, dict[str, object]] = {}
        for key in sorted(self.slots):
            slot = self.slots[key]
            slot.verify_binding(key)
            decoded = self.decode(key)
            out[key] = {
                "codes": decoded.codes.detach().cpu().to(torch.int8).reshape(-1),
                "alphas": decoded.alphas.detach().cpu().to(torch.float32).reshape(-1),
                "carry": decoded.carry.detach().cpu().to(torch.bfloat16).reshape(-1),
                "scale_version": int(decoded.scale_version),
                # FRS3 row-scale layout: the applier's checksum law binds it
                # (T2 review r2 B1); absent for FRS2 rows.
                **({"scale_rows": tuple(decoded.scale_rows)} if decoded.scale_rows else {}),
                "version": int(slot.version),
                "checksum": str(decoded.state_checksum),
                "binding": str(slot.binding),
                "last_restart_version": int(slot.last_restart_version),
                "restart_rewarm_steps": int(slot.restart_rewarm_steps),
                "writer_term": int(slot.writer_term),
                "assignment_revision": int(slot.assignment_revision),
            }
        return out

    # ----------------------------------------------------------- payload --
    def to_payload(self) -> dict[str, object]:
        return {
            "schema": BANKS_SCHEMA,
            "kind": BANKS_KIND,
            "run_id": str(self.run_id),
            "generation": str(self.generation),
            "completed_step": int(self.completed_step),
            "geometry": self.geometry.to_payload(),
            "moe_layers_synthetic": bool(self.moe_layers_synthetic),
            "owner_modulus": int(self.owner_modulus),
            "owner_roster": int(self.owner_roster),
            "node_span": int(self.node_span),
            "assignment_revision": int(self.assignment_revision),
            "sources": [dict(source) for source in self.sources],
            "coverage": None if self.coverage is None else dict(self.coverage),
            "holders": {
                key: sorted(str(b) for b in self.holders.get(key, ()))
                for key in sorted(self.slots)
            },
            "holders_digest": self.holders_digest(),
            "roster": list(self.roster),
            "missing": list(self.missing),
            "bank": {
                key: self.slots[key].to_payload() for key in sorted(self.slots)
            },
        }

    @classmethod
    def from_payload(cls, payload: Mapping[str, object]) -> "BankSnapshot":
        if not isinstance(payload, Mapping):
            raise BankSnapshotError("bank snapshot payload must be a dict")
        if int(payload.get("schema", -1)) != BANKS_SCHEMA or str(
            payload.get("kind", "")
        ) != BANKS_KIND:
            raise BankSnapshotError(
                f"not a schema-{BANKS_SCHEMA} {BANKS_KIND} payload "
                f"(schema={payload.get('schema')!r} kind={payload.get('kind')!r})"
            )
        try:
            geometry = jp.PackGeometry.from_payload(payload["geometry"])
            snapshot = cls(
                run_id=str(payload.get("run_id", "")),
                generation=str(payload.get("generation", "")),
                completed_step=int(payload["completed_step"]),
                geometry=geometry,
                owner_modulus=int(payload["owner_modulus"]),
                owner_roster=int(payload["owner_roster"]),
                node_span=int(payload["node_span"]),
                assignment_revision=int(payload.get("assignment_revision", 0)),
                moe_layers_synthetic=bool(payload.get("moe_layers_synthetic", False)),
                sources=[dict(s) for s in list(payload.get("sources") or [])],
            )
            bank = payload["bank"]
        except (jp.JoinPackError, KeyError, TypeError, ValueError) as error:
            raise BankSnapshotError(f"invalid bank snapshot: {error}") from error
        for index, source in enumerate(snapshot.sources):
            for name in _SOURCE_BOOL_FIELDS:
                if name in source:
                    source[name] = _strict_bool(
                        source[name], name=f"sources[{index}].{name}"
                    )
            try:
                source["node_id"] = int(source.get("node_id", -1))
            except (TypeError, ValueError) as error:
                raise BankSnapshotError(
                    f"sources[{index}].node_id must be an int: {error}"
                ) from error
            try:
                source_box_identity(source)
            except BankSnapshotError as error:
                raise BankSnapshotError(f"sources[{index}]: {error}") from error
            origin = str(source.get("origin", "") or "")
            if origin not in _SOURCE_ORIGINS:
                raise BankSnapshotError(
                    f"sources[{index}].origin {origin!r} is not one of "
                    f"{_SOURCE_ORIGINS}"
                )
            source["origin"] = origin
        origins = {str(s.get("origin", "")) for s in snapshot.sources}
        if len(origins) > 1:
            raise BankSnapshotError(
                "bank snapshot mixes source origins "
                f"{sorted(origins)}: a step-0 genesis export and a shard cut "
                "never describe one cut"
            )
        if snapshot.origin == GENESIS_STEP0_ORIGIN:
            # A genesis export is a STEP-0 cut with no commit record: a
            # stamp claiming otherwise is a forgery, refused at load.
            if int(snapshot.completed_step) != 0:
                raise BankSnapshotError(
                    "bank snapshot carries the genesis-step0 origin but "
                    f"completed_step={snapshot.completed_step}; a genesis "
                    "export is a step-0 cut"
                )
            if any(
                _strict_bool(s.get("committed", False), name="committed")
                for s in snapshot.sources
            ):
                raise BankSnapshotError(
                    "bank snapshot carries the genesis-step0 origin AND a "
                    "committed=true source; no commit record exists at step 0"
                )
        coverage = payload.get("coverage")
        if coverage is not None:
            if not isinstance(coverage, Mapping):
                raise BankSnapshotError("bank snapshot 'coverage' must be a dict")
            try:
                snapshot.coverage = {
                    "boxes": [str(b) for b in list(coverage["boxes"])],
                    "min_boxes": int(coverage["min_boxes"]),
                    "single_source": int(coverage["single_source"]),
                    "single_source_keys": [
                        str(k) for k in list(coverage["single_source_keys"])
                    ],
                    "single_source_allowed": _strict_bool(
                        coverage["single_source_allowed"],
                        name="coverage.single_source_allowed",
                    ),
                    "committed": _strict_bool(
                        coverage["committed"], name="coverage.committed"
                    ),
                    "mixed_provenance_allowed": _strict_bool(
                        coverage["mixed_provenance_allowed"],
                        name="coverage.mixed_provenance_allowed",
                    ),
                }
            except (KeyError, TypeError, ValueError) as error:
                raise BankSnapshotError(
                    f"invalid bank snapshot coverage record: {error}"
                ) from error
            if snapshot.coverage["committed"] != snapshot.committed:
                raise BankSnapshotError(
                    "bank snapshot coverage 'committed' disagrees with its "
                    "sources (the record was rewritten after the merge)"
                )
            if snapshot.coverage["single_source"] != len(
                snapshot.coverage["single_source_keys"]
            ):
                raise BankSnapshotError(
                    "bank snapshot coverage single_source count disagrees with "
                    "its key list"
                )
            if snapshot.coverage["single_source"] and not snapshot.coverage[
                "single_source_allowed"
            ]:
                raise BankSnapshotError(
                    "bank snapshot coverage records single-source experts "
                    "without the stamped override; the merge that wrote it "
                    "should have refused"
                )
        if not isinstance(bank, Mapping):
            raise BankSnapshotError("bank snapshot 'bank' must be a dict")
        roster = set(snapshot.roster)
        for key, entry in bank.items():
            key = str(key)
            if key not in roster:
                raise BankSnapshotError(
                    f"bank snapshot row {key!r} is outside the declared "
                    "geometry roster"
                )
            snapshot.slots[key] = BankSlotSpec.from_payload(entry)
        if snapshot.origin == GENESIS_STEP0_ORIGIN:
            # The seed pack is version 0 / scale 0 everywhere (Review genesis0
            # r1): a later bank relabeled as genesis must refuse at LOAD,
            # not only at export time.
            not_seed = sorted(
                key for key, slot in snapshot.slots.items()
                if int(slot.version) != 0 or int(slot.scale_version) != 0
            )
            if not_seed:
                raise BankSnapshotError(
                    "bank snapshot carries the genesis-step0 origin but "
                    f"{len(not_seed)} row(s) are not version 0 / scale 0 "
                    f"(e.g. {not_seed[:3]}); the seed pack is v0 everywhere"
                )
        holders = payload.get("holders")
        if not isinstance(holders, Mapping):
            raise BankSnapshotError("bank snapshot 'holders' must be a dict")
        boxes = set(snapshot.boxes())
        for key in snapshot.slots:
            held_by = [str(b) for b in list(holders.get(key) or [])]
            if not held_by:
                raise BankSnapshotError(
                    f"bank snapshot row {key!r} carries no holder set (which "
                    "boxes held this exact row); refusing an un-attributed row"
                )
            unknown = sorted(set(held_by) - boxes)
            if unknown:
                raise BankSnapshotError(
                    f"bank snapshot row {key!r} names holder(s) {unknown} that "
                    "are not among its sources"
                )
            snapshot.holders[key] = sorted(set(held_by))
        extra = sorted(set(str(k) for k in holders) - set(snapshot.slots))
        if extra:
            raise BankSnapshotError(
                f"bank snapshot 'holders' names rows the bank lacks: {extra[:4]}"
            )
        snapshot.check_holders_against_coverage()
        stamped = str(payload.get("holders_digest", "") or "")
        if stamped != snapshot.holders_digest():
            raise BankSnapshotError(
                "bank snapshot holders_digest does not reproduce over its per-row "
                "holder sets (a holder set was edited after the write)"
            )
        declared_roster = [str(k) for k in list(payload.get("roster") or [])]
        if declared_roster and declared_roster != list(snapshot.roster):
            raise BankSnapshotError(
                "bank snapshot 'roster' disagrees with its geometry's wire keys"
            )
        declared_missing = sorted(str(k) for k in list(payload.get("missing") or []))
        if declared_missing != sorted(snapshot.missing):
            raise BankSnapshotError(
                "bank snapshot 'missing' disagrees with its bank coverage "
                f"(declared {len(declared_missing)}, actual "
                f"{len(snapshot.missing)})"
            )
        if snapshot.geometry.contributor_count != snapshot.owner_roster:
            raise BankSnapshotError(
                "bank snapshot contributor_count != owner_roster; the live "
                "receiver's expected_contributor_count IS the composer roster "
                "(federated_relora_async.py:2707)"
            )
        return snapshot


def load_bank_snapshot(path) -> BankSnapshot:
    """weights_only load -- snapshots never need pickle code."""
    if not os.path.isfile(str(path)):
        raise BankSnapshotError(f"no such bank snapshot: {path}")
    payload = torch.load(str(path), map_location="cpu", weights_only=True)
    return BankSnapshot.from_payload(payload)


def save_bank_snapshot(snapshot: BankSnapshot, path) -> str:
    """Atomic write through join_pack's tmp+fsync+rename; returns sha256.
    The file is re-read with ``weights_only=True`` to prove the contract
    before anyone wires it into a daemon launch."""
    from pathlib import Path

    sha = jp.save_payload_atomic(snapshot.to_payload(), Path(path))
    reloaded = load_bank_snapshot(path)
    if reloaded.bank_root() != snapshot.bank_root():
        raise BankSnapshotError(f"round-trip bank root mismatch writing {path}")
    return sha


# ---------------------------------------------------------------------------
# Shard -> snapshot
# ---------------------------------------------------------------------------


def _runtime_tensor(runtime: Mapping[str, object], name: str, index: int) -> torch.Tensor:
    value = runtime.get(name)
    if not torch.is_tensor(value):
        raise BankSnapshotError(
            f"runtime {index} checkpoint state is missing tensor {name!r}"
        )
    return value


def snapshot_geometry(
    relora_payload: Mapping[str, object],
    model_state: Mapping[str, torch.Tensor] | None = None,
) -> tuple[jp.PackGeometry, bool]:
    """Declared geometry from the schema-10 relora payload alone.

    ``join_pack.build_geometry`` needs routed fp32 masters in the model
    dict (owner shards only); a LEARNER shard has none, so the tracker
    derives the same numbers from the runtime state_dicts themselves:
    ``matrix_numel = d_in * inter`` from the ``a_up``/``b_up`` factor
    shapes (federated_relora.py:612-617), ``n_experts`` from
    ``base_versions``, projections from ``quant_alpha_gate`` presence,
    carry width from the canonical carry factors, and contributor_count
    from ``owner_roster``. When masters ARE present the join-pack
    derivation runs too and both must agree (fail-closed).

    Returns ``(geometry, moe_layers_synthetic)``: without masters the
    transformer layer indices are unknowable, so ``moe_layers`` is the
    runtime ORDINAL range. Wire keys are ordinal-based either way
    (``PackGeometry.wire_keys``), so the tracker is unaffected; the flag
    just records that the snapshot is not a join-pack geometry.
    """
    if int(relora_payload.get("schema_version", 0)) != 10:
        raise BankSnapshotError(
            "bank snapshots require a schema-10 federated ReLoRA checkpoint "
            "(off-node code banks present); got schema "
            f"{relora_payload.get('schema_version')!r}"
        )
    runtimes = relora_payload.get("runtimes")
    if not isinstance(runtimes, list) or not runtimes:
        raise BankSnapshotError("checkpoint has no federated ReLoRA runtimes")
    first = runtimes[0]
    has_gate = "quant_alpha_gate" in first
    projections = ("up", "gate", "down") if has_gate else ("up", "down")
    n_experts = int(_runtime_tensor(first, "base_versions", 0).numel())
    carry_names = jp._carry_names(first)
    carry_width = sum(
        int(_runtime_tensor(first, name, 0)[0].numel()) for name in carry_names
    )
    a_up = _runtime_tensor(first, "a_up", 0)
    b_up = _runtime_tensor(first, "b_up", 0)
    if a_up.dim() != 3 or b_up.dim() != 3:
        raise BankSnapshotError("runtime 0 a_up/b_up factors are not 3-D")
    matrix_numel = int(a_up.shape[-1]) * int(b_up.shape[-2])
    for index, runtime in enumerate(runtimes):
        if ("quant_alpha_gate" in runtime) != has_gate:
            raise BankSnapshotError(
                f"runtime {index} gate presence disagrees with runtime 0"
            )
        if jp._carry_names(runtime) != carry_names:
            raise BankSnapshotError(
                f"runtime {index} carry configuration disagrees with runtime 0"
            )
        ra = _runtime_tensor(runtime, "a_up", index)
        rb = _runtime_tensor(runtime, "b_up", index)
        if int(ra.shape[-1]) * int(rb.shape[-2]) != matrix_numel:
            raise BankSnapshotError(
                f"runtime {index} factor shapes imply a different matrix_numel"
            )
        for name in ("base_versions", "scale_versions"):
            versions = _runtime_tensor(runtime, name, index)
            if int(versions.numel()) != n_experts:
                raise BankSnapshotError(
                    f"runtime {index} {name} has {int(versions.numel())} "
                    f"entries, expected {n_experts}"
                )
            if bool((versions.to(torch.int64) < 0).any()):
                raise BankSnapshotError(
                    f"runtime {index} {name} contains negative versions"
                )
    contributor_count = int(relora_payload.get("owner_roster") or 0)
    if contributor_count <= 0:
        raise BankSnapshotError(
            "checkpoint does not declare owner_roster (logical composer count)"
        )
    derived = jp.PackGeometry(
        moe_layers=tuple(range(len(runtimes))),
        n_experts=n_experts,
        projections=projections,
        matrix_numel=matrix_numel,
        carry_width=carry_width,
        contributor_count=contributor_count,
    )
    if model_state is not None:
        _trunk, routed = jp.split_model_state(model_state)
        if routed:
            try:
                packed = jp.build_geometry(model_state, relora_payload)
            except jp.JoinPackError as error:
                raise BankSnapshotError(
                    f"join-pack geometry derivation failed: {error}"
                ) from error
            if (
                packed.n_experts != derived.n_experts
                or packed.projections != derived.projections
                or packed.matrix_numel != derived.matrix_numel
                or packed.carry_width != derived.carry_width
                or packed.contributor_count != derived.contributor_count
            ):
                raise BankSnapshotError(
                    "runtime-derived geometry disagrees with the join-pack "
                    f"(master-derived) geometry: {derived.to_payload()} vs "
                    f"{packed.to_payload()}"
                )
            return packed, False
    return derived, True


def _check_declared_geometry(
    relora_payload: Mapping[str, object], geometry: jp.PackGeometry
) -> None:
    """A DECLARED geometry (step-0 genesis export) must agree with the
    runtime payload on everything the payload can vouch for: schema 10,
    runtime count, expert count, projection set (gate alpha presence),
    carry width (canonical carry factors) and contributor count
    (owner_roster). Fail-closed: the declaration never overrides the
    payload."""
    if int(relora_payload.get("schema_version", 0)) != 10:
        raise BankSnapshotError(
            "bank snapshots require a schema-10 federated ReLoRA checkpoint "
            "(off-node code banks present); got schema "
            f"{relora_payload.get('schema_version')!r}"
        )
    runtimes = relora_payload.get("runtimes")
    if not isinstance(runtimes, list) or not runtimes:
        raise BankSnapshotError("checkpoint has no federated ReLoRA runtimes")
    if len(runtimes) != len(geometry.moe_layers):
        raise BankSnapshotError(
            f"declared geometry names {len(geometry.moe_layers)} MoE layers, "
            f"the payload carries {len(runtimes)} runtimes"
        )
    for index, runtime in enumerate(runtimes):
        has_gate = "quant_alpha_gate" in runtime
        projections = ("up", "gate", "down") if has_gate else ("up", "down")
        if projections != tuple(geometry.projections):
            raise BankSnapshotError(
                f"runtime {index} projections {projections} != declared "
                f"{tuple(geometry.projections)}"
            )
        n_experts = int(_runtime_tensor(runtime, "base_versions", index).numel())
        if n_experts != int(geometry.n_experts):
            raise BankSnapshotError(
                f"runtime {index} holds {n_experts} experts, declared "
                f"{geometry.n_experts}"
            )
        carry_width = sum(
            int(_runtime_tensor(runtime, name, index)[0].numel())
            for name in jp._carry_names(runtime)
        )
        if carry_width != int(geometry.carry_width):
            raise BankSnapshotError(
                f"runtime {index} carry width {carry_width} != declared "
                f"{geometry.carry_width}"
            )
    contributor_count = int(relora_payload.get("owner_roster") or 0)
    if contributor_count != int(geometry.contributor_count):
        raise BankSnapshotError(
            f"declared contributor_count {geometry.contributor_count} != "
            f"payload owner_roster {contributor_count}"
        )


def infer_node(
    relora_payload: Mapping[str, object],
    geometry: jp.PackGeometry,
    *,
    ranks_per_node: int,
) -> int:
    """The logical owner-node block this shard was cut on, from the
    checkpoint's OWN off-node coverage.

    Ownership arithmetic (join_pack.extract_bank_entries:775-779, the
    launch-static identity map): expert ``e`` belongs to logical composer
    slot ``e % owner_modulus`` (mesh/runtime/owner_modulus.py) and to
    logical owner-node block ``slot // node_span``. The rows a box
    serialized are exactly the experts whose owner is off-node
    (federated_relora.py:10395-10405), so the complement of runtime 0's
    ``expert_ids`` is its owned set: EMPTY for a learner (every expert is
    off-node -> the full universe in one shard), or exactly one block's
    worth for an owner. Anything else is not a valid off-node bank.

    Returns the block index; for a learner the first non-owner block
    (``owner_node_count``), which ``extract_bank_entries`` maps to "owns
    nothing". Post-promotion (B5) the block is still the LOGICAL
    checkpoint slot -- which physical node held it is the assignment
    record's business, not the bank's.
    """
    modulus = int(relora_payload.get("owner_modulus") or 0)
    if modulus <= 0:
        raise BankSnapshotError("checkpoint does not declare owner_modulus")
    span = int(ranks_per_node)
    if span <= 0:
        raise BankSnapshotError("ranks_per_node must be positive")
    banks = relora_payload.get("offnode_code_banks")
    if not isinstance(banks, Mapping) or "0" not in banks:
        raise BankSnapshotError("schema-10 checkpoint has no off-node code banks")
    offnode = {int(v) for v in banks["0"]["expert_ids"]}
    everyone = set(range(geometry.n_experts))
    if not offnode <= everyone:
        raise BankSnapshotError("off-node expert ids exceed the declared roster")
    owned = everyone - offnode
    owner_node_count = (modulus + span - 1) // span
    if not owned:
        return owner_node_count
    blocks = {(e % modulus) // span for e in owned}
    if len(blocks) != 1:
        raise BankSnapshotError(
            f"owned set spans {len(blocks)} owner blocks {sorted(blocks)}; "
            "not a single-node off-node bank (modulus "
            f"{modulus}, span {span})"
        )
    block = blocks.pop()
    expected = {e for e in everyone if (e % modulus) // span == block}
    if expected != owned:
        raise BankSnapshotError(
            f"owned set {sorted(owned)[:8]}... is not block {block}'s full "
            f"ownership {sorted(expected)[:8]}... (modulus {modulus}, span {span})"
        )
    return block


def restart_watermarks(async_payload: Mapping[str, object] | None) -> dict[str, int]:
    """``restart_applied_versions`` -> {wire_key: watermark}
    (federated_relora_async.py:3924-3927; the receiver's durable per-key
    ``last_restart_version`` floor, §2 progress/protocol state)."""
    if not isinstance(async_payload, Mapping):
        return {}
    out: dict[str, int] = {}
    for item in list(async_payload.get("restart_applied_versions") or []):
        try:
            layer, expert, version = item
        except (TypeError, ValueError) as error:
            raise BankSnapshotError(
                f"malformed restart_applied_versions entry {item!r}"
            ) from error
        out[f"moe{int(layer)}.expert{int(expert)}"] = int(version)
    return out


def slot_terms_from_record(
    record: Mapping[str, object] | None, *, owner_modulus: int
) -> tuple[int, dict[int, int]]:
    """(assignment_revision, {logical slot: writer_term}) from a fleet
    commit record's ``assignment_record`` (px/fleet_checkpoint stamps the
    OwnerAssignment JSON); pre-B5c / genesis records yield (0, all-zero)
    -- the identity era every manifest defaults to
    (async_expert_state.py:74-81)."""
    if not isinstance(record, Mapping):
        return 0, {slot: 0 for slot in range(int(owner_modulus))}
    revision = int(record.get("assignment_revision", 0) or 0)
    raw = record.get("assignment_record")
    if not isinstance(raw, Mapping):
        return revision, {slot: 0 for slot in range(int(owner_modulus))}
    from mesh.runtime.owner_assignment import OwnerAssignment

    assignment = OwnerAssignment.from_json_dict(raw)
    if int(assignment.owner_modulus) != int(owner_modulus):
        raise BankSnapshotError(
            f"commit record assignment modulus {assignment.owner_modulus} != "
            f"checkpoint owner_modulus {owner_modulus}"
        )
    return (
        max(revision, int(assignment.revision)),
        {slot: int(assignment.term_of(slot)) for slot in range(int(owner_modulus))},
    )


def snapshot_from_shard(
    payload: Mapping[str, object],
    *,
    node: int | None,
    ranks_per_node: int,
    run_id: str = "",
    generation: str = "",
    commit_record: Mapping[str, object] | None = None,
    source: Mapping[str, object] | None = None,
    geometry: jp.PackGeometry | None = None,
) -> tuple[BankSnapshot, tuple[int, ...]]:
    """Cut one shard payload into a snapshot: (snapshot, owned expert ids).

    Bank rows come from ``join_pack.extract_bank_entries`` (binding checksum
    per row, keyframe framing through the live owner's encoder) over the
    node inferred from coverage (``node=None``) or the operator's block.
    Per-slot writer terms come from the commit record's assignment
    (identity era -> zeros); restart watermarks from the async bridge.

    ``geometry``: an EXPLICIT declared geometry (the trainer's step-0
    genesis export reads it off the live runtimes + model key names, so
    the payload carries no factor tensors to derive it from). Cross-checked
    against the runtime payload's expert count / projection set / carry
    width / contributor count; ``moe_layers_synthetic`` is then False.
    """
    relora = payload.get("federated_relora")
    if not isinstance(relora, Mapping):
        raise BankSnapshotError(
            "shard has no federated_relora payload; bank snapshots require "
            "a schema-10 production checkpoint"
        )
    model_state = payload.get("model")
    if geometry is None:
        geometry, synthetic = snapshot_geometry(
            relora, model_state if isinstance(model_state, Mapping) else None
        )
    else:
        synthetic = False
        _check_declared_geometry(relora, geometry)
    if node is None:
        node = infer_node(relora, geometry, ranks_per_node=ranks_per_node)
    try:
        entries, owned = jp.extract_bank_entries(
            relora, geometry=geometry, node=int(node), ranks_per_node=int(ranks_per_node)
        )
    except jp.JoinPackError as error:
        raise BankSnapshotError(str(error)) from error
    modulus = int(relora.get("owner_modulus") or 0)
    revision, terms = slot_terms_from_record(commit_record, owner_modulus=modulus)
    watermarks = restart_watermarks(payload.get("federated_relora_async"))
    async_payload = payload.get("federated_relora_async")
    rewarm_windows = {
        f"moe{layer}.expert{expert}": (int(boundary), int(length))
        for layer, expert, boundary, length in (
            list((async_payload or {}).get("restart_rewarm_windows", ()))
            + list((async_payload or {}).get("restart_head_rewarm_windows", ()))
        )
        if int(boundary) == int(watermarks.get(f"moe{layer}.expert{expert}", 0))
    }
    # Run identity, fail-closed: the async bridge stamps the run it was
    # checkpointed under (federated_relora_async.py:3839); a commit record
    # or operator-supplied run id must AGREE with it, never overwrite it.
    shard_run = (
        str(async_payload.get("run_id", "") or "")
        if isinstance(async_payload, Mapping) else ""
    )
    record_run = (
        str(commit_record.get("run_id", "") or "")
        if isinstance(commit_record, Mapping) else ""
    )
    for label, candidate in (("commit record", record_run), ("declared", run_id)):
        if candidate and shard_run and candidate != shard_run:
            raise BankSnapshotError(
                f"{label} run id {candidate!r} != the shard's async bridge run "
                f"id {shard_run!r}; refusing to stamp a snapshot with a run it "
                "was not cut under"
            )
    if run_id and record_run and run_id != record_run:
        raise BankSnapshotError(
            f"declared run id {run_id!r} != commit record run id {record_run!r}"
        )
    run_id = run_id or record_run or shard_run
    if not run_id:
        raise BankSnapshotError(
            "no run id: the shard's async bridge payload, the commit record "
            "and the operator all left it empty; a snapshot without a run "
            "identity can never pass the tracker's run fence"
        )
    slots: dict[str, BankSlotSpec] = {}
    for key, entry in entries.items():
        ordinal, expert_id = geometry.parse_wire_key(key)
        slots[key] = BankSlotSpec(
            entry=entry,
            # The SAME binding extract_bank_entries just verified against
            # the checkpoint's row_checksums, recomputed for this key.
            binding=jp.bank_row_binding(
                ordinal, expert_id, entry.base_version, entry.state_checksum
            ),
            last_restart_version=int(watermarks.get(key, 0)),
            restart_rewarm_steps=(rewarm_windows[key][1] if key in rewarm_windows
                                  and rewarm_windows[key][0] == int(watermarks.get(key, 0)) else 0),
            writer_term=int(terms.get(expert_id % modulus, 0)),
            assignment_revision=int(revision),
            source_node=int(node),
        )
    snapshot = BankSnapshot(
        run_id=str(run_id),
        generation=str(generation),
        completed_step=int(payload.get("completed_step", -1)),
        geometry=geometry,
        owner_modulus=modulus,
        owner_roster=int(relora.get("owner_roster") or 0),
        node_span=int(ranks_per_node),
        assignment_revision=int(revision),
        moe_layers_synthetic=synthetic,
        sources=[dict(source or {}, node=int(node))],
        slots=slots,
    )
    # Holder sets: every row of a single extraction was held by its one
    # box (only when the source carries a box identity -- the extractor's
    # path; rank-verification cuts carry none and are never saved).
    if source and source.get("box"):
        box = source_box_identity(snapshot.sources[0])
        snapshot.holders = {key: [box] for key in slots}
    return snapshot, tuple(int(e) for e in owned)


# ---------------------------------------------------------------------------
# Merge (the authoritative set is spread across owners)
# ---------------------------------------------------------------------------


def merge_snapshots(
    snapshots: Iterable[BankSnapshot],
    *,
    tolerate_replica_skew: bool = False,
    allow_single_source: bool = False,
    allow_uncommitted: bool | None = None,
) -> tuple[BankSnapshot, dict[str, object]]:
    """Union owner extractions into one universe, join_pack semantics
    (``merge_extract_banks``): identity (run/step/geometry/modulus/
    roster/span) must agree; an overlap row at DIFFERENT versions keeps
    the NEWER (consumer banks are not step-synchronized -- b012 step-768
    moe15.expert111) and is counted ``reconciled``; SAME version but
    different bytes is a FORK and refuses unless ``tolerate_replica_skew``
    (then lowest-node wins, every event recorded in ``skew_keys``).

    Provenance (Review r2 #4): EVERY input must be stamped with the SAME
    run id and generation -- an unstamped input never contributes to a
    stamped merged snapshot (the merge used to fill an empty run id from
    another input).

    Coverage (Review r2 judgment call): a key is single-source when fewer
    than TWO DISTINCT BOXES (``source_box_identity``, never a count of
    input files) hold its row -- an owner's own block is only ever
    represented by OTHER owners, so two owners leave each other's block
    single-sourced; three owners with distinct blocks overlap every block.
    Insufficient coverage REFUSES unless ``allow_single_source`` admits it
    explicitly, and the coverage record (boxes, min per-key box count, the
    single-source keys, the override) is persisted in the snapshot.
    Merge raw extractions in ONE call: a previously merged input credits
    each row to its ``source_node``'s box only (fail-closed undercount).

    Committed provenance (Review r3 HIGH): the merged snapshot's
    ``committed`` is the AND of its inputs; mixing committed with
    uncommitted inputs refuses unless ``allow_uncommitted`` (default: the
    MESH_TRACKER_BANKS_ALLOW_UNCOMMITTED=1 env, the ONE override) admits
    it, stamped as ``coverage.mixed_provenance_allowed``.

    One box namespace (Review r3 MEDIUM): every source carries a box
    identity (``source_box_identity``); a merge whose inputs mix the
    derived (``node``) and operator (``label``) spaces refuses, a label
    naming two physical nodes refuses, and a physical node under two
    identities refuses.
    """
    if allow_uncommitted is None:
        allow_uncommitted = uncommitted_allowed()
    ordered = sorted(snapshots, key=lambda s: min(
        (int(src.get("node", 1 << 30)) for src in s.sources), default=1 << 30
    ))
    if not ordered:
        raise BankSnapshotError("merge needs at least one snapshot")
    head = ordered[0]
    for snapshot in ordered:
        if not snapshot.run_id:
            raise BankSnapshotError(
                "merge input carries no run id: an unstamped snapshot never "
                "contributes to a merged snapshot (re-extract with a commit "
                "record or --run-id)"
            )
        if not snapshot.generation:
            raise BankSnapshotError(
                "merge input carries no generation stamp; the extractor derives "
                "it from the run id / MESH_FLEET_GENERATION or takes --generation "
                "-- an unstamped input never contributes"
            )
        if snapshot.run_id != head.run_id:
            raise BankSnapshotError(
                f"merge run_id mismatch: {snapshot.run_id!r} vs {head.run_id!r}"
            )
        if snapshot.generation != head.generation:
            raise BankSnapshotError(
                f"merge generation mismatch: {snapshot.generation!r} vs "
                f"{head.generation!r}"
            )
        if not run_id_matches_generation(snapshot.run_id, snapshot.generation):
            raise BankSnapshotError(
                f"merge input generation {snapshot.generation!r} is not the "
                f"generation of its run id {snapshot.run_id!r} (a uniformly "
                "foreign stamp never merges)"
            )
        if not snapshot.sources:
            raise BankSnapshotError(
                "merge input carries no source record; its rows cannot be "
                "attributed to a box"
            )
        missing_holders = sorted(k for k in snapshot.slots if not snapshot.holders.get(k))
        if missing_holders:
            raise BankSnapshotError(
                f"merge input lacks holder sets for {len(missing_holders)} row(s) "
                f"(e.g. {missing_holders[:3]}); coverage is recomputed from "
                "holder sets only -- re-extract with the current tool"
            )
        snapshot.check_holders_against_coverage()
    # Origin is all-or-none: a step-0 genesis export (no commit record by
    # definition) and a shard cut are cuts of DIFFERENT steps -- the step
    # check below would refuse them anyway, but say why.
    origins = {str(s.origin) for s in ordered}
    if len(origins) > 1:
        raise BankSnapshotError(
            f"merge mixes source origins {sorted(origins)}: a step-0 genesis "
            "export never merges with a committed shard cut"
        )
    committed_flags = {bool(s.committed) for s in ordered}
    mixed_provenance = len(committed_flags) > 1
    if mixed_provenance and not allow_uncommitted:
        raise BankSnapshotError(
            "merge mixes committed and uncommitted inputs; an uncommitted cut "
            "never joins a committed universe unless "
            f"{ALLOW_UNCOMMITTED_ENV}=1 admits it explicitly (stamped as "
            "coverage.mixed_provenance_allowed)"
        )
    kinds = sorted({
        str(src.get("box_kind", "")) for s in ordered for src in s.sources
    })
    if len(kinds) > 1 and not allow_uncommitted:
        # A derived (node) identity exists only for committed cuts and an
        # operator label only for uncommitted ones (the extractor: a
        # derivable physical id always wins), so mixing the two spaces IS
        # mixing committed with uncommitted -- the same env admits it, and
        # the operator's label is then trusted to name the physical box.
        raise BankSnapshotError(
            f"merge inputs mix box label spaces {kinds}: a physical box under "
            "a derived node id AND an operator --box label would count twice; "
            f"only {ALLOW_UNCOMMITTED_ENV}=1 admits labeled (uncommitted) cuts "
            "next to derived (committed) ones"
        )
    # One physical SHARD under two box identities (an uncommitted box
    # extracted twice with two --box aliases, Review r5 M3): the shard's
    # own blake2b is the only physical identity such a cut carries.
    shard_boxes: dict[str, set[str]] = {}
    for snapshot in ordered:
        for source in snapshot.sources:
            digest = str(source.get("blake2b", "") or "")
            if digest:
                shard_boxes.setdefault(digest, set()).add(source_box_identity(source))
    for digest, boxes in shard_boxes.items():
        if len(boxes) > 1:
            raise BankSnapshotError(
                f"one shard (blake2b {digest[:16]}) appears under {len(boxes)} box "
                f"identities {sorted(boxes)}; one physical box, one --box label"
            )
    stats: dict[str, object] = {
        "inputs": len(ordered), "verified": 0, "reconciled": 0,
        "reconciled_keys": [], "skew_tolerated": 0, "skew_keys": [],
        # Keys held by fewer than two DISTINCT boxes: their row was never
        # cross-checked against another box.
        "single_source": 0, "single_source_keys": [], "boxes": [],
        "min_boxes": 0,
    }
    # Per key: every (version, checksum, holders) contribution seen -- the
    # HOLDER SETS the inputs carry, never their source lists (a merged
    # input's sources span boxes that did not hold a given row, Review r5
    # #7). Credited AFTER selection, and only for the SELECTED (version,
    # checksum) (Review r3 #7).
    contributions: dict[str, list[tuple[int, str, frozenset[str]]]] = {}
    merged = BankSnapshot(
        run_id=head.run_id,
        generation=head.generation,
        completed_step=head.completed_step,
        geometry=head.geometry,
        owner_modulus=head.owner_modulus,
        owner_roster=head.owner_roster,
        node_span=head.node_span,
        assignment_revision=head.assignment_revision,
        moe_layers_synthetic=any(s.moe_layers_synthetic for s in ordered),
        sources=[],
        slots={},
    )
    for snapshot in ordered:
        if snapshot.completed_step != merged.completed_step:
            raise BankSnapshotError(
                f"merge step mismatch: {snapshot.completed_step} vs "
                f"{merged.completed_step} (snapshots must be cut at ONE commit)"
            )
        core = ("n_experts", "projections", "matrix_numel", "carry_width",
                "contributor_count")
        a = {k: getattr(snapshot.geometry, k) for k in core}
        b = {k: getattr(merged.geometry, k) for k in core}
        if a != b or len(snapshot.geometry.moe_layers) != len(merged.geometry.moe_layers):
            raise BankSnapshotError(f"merge geometry mismatch: {a} vs {b}")
        if merged.moe_layers_synthetic and not snapshot.moe_layers_synthetic:
            merged.geometry = snapshot.geometry  # prefer real layer indices
        if (
            snapshot.owner_modulus != merged.owner_modulus
            or snapshot.owner_roster != merged.owner_roster
            or snapshot.node_span != merged.node_span
        ):
            raise BankSnapshotError("merge ownership identity mismatch")
        if snapshot.assignment_revision != merged.assignment_revision:
            raise BankSnapshotError(
                "merge assignment revision mismatch: "
                f"{snapshot.assignment_revision} vs {merged.assignment_revision}"
            )
        merged.sources.extend(dict(s) for s in snapshot.sources)
        for key, slot in snapshot.slots.items():
            contributions.setdefault(key, []).append((
                int(slot.version),
                str(slot.checksum),
                frozenset(str(b) for b in snapshot.holders.get(key, ())),
            ))
            existing = merged.slots.get(key)
            if existing is None:
                merged.slots[key] = slot
                continue
            ev = (existing.version, existing.scale_version)
            nv = (slot.version, slot.scale_version)
            if ev != nv:
                if nv > ev:
                    merged.slots[key] = slot
                stats["reconciled"] = int(stats["reconciled"]) + 1
                stats["reconciled_keys"].append(key)  # type: ignore[union-attr]
                continue
            if (
                existing.entry.payload != slot.entry.payload
                or existing.checksum != slot.checksum
            ):
                if tolerate_replica_skew:
                    stats["skew_tolerated"] = int(stats["skew_tolerated"]) + 1
                    stats["skew_keys"].append(  # type: ignore[union-attr]
                        [key, list(ev), slot.source_node]
                    )
                    continue
                raise BankSnapshotError(
                    f"snapshots disagree on bank row {key!r} at the SAME "
                    f"version {ev} (node {slot.source_node} vs node "
                    f"{existing.source_node}); same-version byte divergence "
                    "is a fork or a corrupt checkpoint"
                )
            if (
                existing.last_restart_version != slot.last_restart_version
                or existing.restart_rewarm_steps != slot.restart_rewarm_steps
                or existing.writer_term != slot.writer_term
            ):
                raise BankSnapshotError(
                    f"snapshots disagree on slot metadata for {key!r} "
                    "(restart watermark / writer term) at equal state"
                )
            stats["verified"] = int(stats["verified"]) + 1
    coverage: dict[str, set[str]] = {}
    for key, selected in merged.slots.items():
        held = set()
        for version, checksum, boxes in contributions.get(key, []):
            if version == selected.version and checksum == selected.checksum:
                held.update(boxes)
        coverage[key] = held
        merged.holders[key] = sorted(held)
    single = sorted(key for key, boxes in coverage.items() if len(boxes) < 2)
    all_boxes = sorted(set().union(*coverage.values())) if coverage else []
    min_boxes = min((len(boxes) for boxes in coverage.values()), default=0)
    stats["single_source"] = len(single)
    stats["single_source_keys"] = single
    stats["boxes"] = all_boxes
    stats["min_boxes"] = min_boxes
    if single and not allow_single_source:
        raise BankSnapshotError(
            f"{len(single)} expert(s) are held by ONE box only (e.g. "
            f"{single[:4]}; boxes seen: {all_boxes}): their rows were never "
            "cross-checked against another box. Add a third owner with a "
            "distinct block (or a learner) so every block overlaps, label "
            "distinct boxes with --box, or pass --allow-single-source to "
            "stamp the override into the snapshot"
        )
    merged.coverage = {
        "boxes": all_boxes,
        "min_boxes": int(min_boxes),
        "single_source": len(single),
        "single_source_keys": list(single),
        "single_source_allowed": bool(allow_single_source),
        # AND over the inputs' sources (the `committed` property), and
        # whether the override actually admitted a committed/uncommitted mix.
        "committed": bool(merged.committed),
        "mixed_provenance_allowed": bool(mixed_provenance),
    }
    merged.sources.sort(key=lambda s: int(s.get("node", -1)))
    return merged, stats
