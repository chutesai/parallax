"""Materialize a schema-2 join pack from the master tracker's state (track C).

STATELESS_FLEET.md §6: a joiner boots from the tracker's canonical base --
banks + refs at the live apply ABI dtype, ~3 GB, NO momenta -- instead of
from one owner box's wave shards. This module turns the tracker daemon's
self-checkpoint (mesh/tracker/daemon.py schema 2: ``appliers.csrda|expert|
tree`` state_dicts) into EXACTLY the object ``join_pack.load_and_validate``
accepts, reusing the pack writer paths (``PackGeometry``/``PackProvenance``/
``encode_bank_keyframe``/``bank_root_of``/``pack_to_payload``/
``save_payload_atomic``/``pack_file_name``) rather than re-encoding anything.

Field mapping (tracker -> pack)
-------------------------------
  appliers.csrda.references[name]     -> trunk[name]  (consensus csrda refs at
                                         the live ref dtype; class "csrda").
                                         REQUIRED: a checkpoint without a
                                         csrda lane refuses (drill override
                                         --allow-no-csrda, stamped; the
                                         family's keys then come from the
                                         base trunk as class
                                         "csrda-fallback", loud)
  --csrda-keys (STAMPED keys doc)     -> the model's active csrda family
                                         as cut by scripts/
                                         tracker_refs_from_checkpoint.py
                                         --keys-out from a COMMITTED shard:
                                         generation, run_id, step,
                                         commit_cid, layout_id, rank-0
                                         shard digest, key list. Bare
                                         lists/mappings are refused; the
                                         doc's generation/run/step must
                                         equal the export's; the tracker
                                         lane's key set must EQUAL it
  appliers.csrda.cursors[f]           -> cut coherence: must equal
                                         last_elapsed_boundary(step, f) for
                                         every fragment (the trainer's OWN
                                         checkpoint-drain horizon) AND the
                                         newest roots.jsonl line's cursors
  appliers.csrda.{references,momentum,  -> the csrda Level-2 root is
    semantic_hashes,abi,roster_digest}   RECOMPUTED through mesh/tracker/
                                         roots (fragment views rebuilt
                                         from the ref shapes + the
                                         sensitive set; the roster digest
                                         must reproduce first) and must
                                         equal the roots line's
  appliers.csrda.assignment_revision  -> provenance.assignment_revision
                                         (cross-checked vs the live relay /
                                         operator-supplied digest+revision)
  appliers.csrda.momentum             -> NOT SHIPPED (by design: joiners
                                         rebuild momentum; §6 "no momenta on
                                         the wire, EVER")
  appliers.expert.bank[key]           -> bank[key] via encode_bank_keyframe
                                         after the row's per-key BINDING is
                                         re-derived through the expert
                                         applier's own ``_row_binding``
                                         (a row swapped between wire keys
                                         refuses) and its checksum
                                         reproduced; the expert root is
                                         recomputed and must equal the
                                         roots line's
  appliers.expert.contributor_count/  -> cross-checked against the declared
    alpha_count/carry_count/keys         PackGeometry; mismatch refuses
  appliers.tree.references["p|f"]     -> trunk[name] for every name in the
                                         tree LAYOUT (flat fragment order =
                                         sorted names, exactly
                                         px/tree_plane.py _reduce_fragment),
                                         cast fp32 -> the layout's per-key
                                         MODEL dtype (class "tree"), AND the
                                         exact fp32 reference shipped in
                                         pack.tree_refs_fp32[name]
  appliers.tree.layout                -> the layout (Track B persists it in
    / <state-dir>/tree_layout.json       the checkpoint AND as a sidecar;
                                         resolution: --tree-layout override,
                                         then checkpoint, then sidecar;
                                         none -> refuse); its digest is
                                         bound into the cut
  appliers.tree.cursors               -> cut coherence, applied on EVERY
                                         tree policy whenever the lane
                                         exists: must equal
                                         tree_applier.genesis_cursors(step)
                                         per plane (the SAME horizon the
                                         Track B halt freezes at; needs the
                                         per-plane cadence: --tree-snapshot
                                         / --tree-cadence) AND the roots
                                         line's tree cursors; the tree root
                                         is recomputed and must equal the
                                         roots line's
  roots.jsonl (last line)             -> REQUIRED; same run, non-empty root
                                         per present lane, cursors equal to
                                         the checkpoint's (csrda + tree),
                                         expert.missing PRESENT and equal,
                                         every root equal to the
                                         recomputation -- checkpoint and
                                         roots line are ONE cut
  holes.jsonl + checkpoint holes      -> any permanent hole refuses
    + roots holes_total                  (--allow-holes stamps)
  everything else in the model's      -> from --base-trunk (class "base"):
    non-routed key universe              every base key needs the base
                                         MANIFEST (--base-manifest, cut by
                                         scripts/tracker_base_manifest.py
                                         from the COMMITTED wave pack the
                                         served pointer names: the
                                         generation, the immutable-genesis
                                         allowlist, per-key digests, the
                                         pointer-verified source identity);
                                         an immutable key must reproduce
                                         its digest; any other key needs a
                                         base source from the SAME
                                         generation and step
                                         (--allow-base-step-skew stamps).
                                         --allow-unclassified-base (drills)
                                         stamps a manifest-less export

Tree dtype rule (Track B): the live ``_apply_mean`` writes
``params[name].add_(correction.to(params[name].dtype))`` while tree
references stay fp32 (px/tree_plane.py:157-160, 579-590). The trunk therefore
carries ``ref_fp32.to(model_dtype)`` (torch round-to-nearest-even) -- what
the model loads -- and ``tree_refs_fp32`` carries the exact fp32 reference so
the joiner's plane references continue bit-exact (the trainer seeds them
from that field under MESH_JOIN_ACCEPT_TRACKER_PACKS=1 and requires the pack
to cover EVERY live tree-plane key; without the seed a joiner would rebuild
refs from the narrowed params, a permanent offset bounded by half a bf16
ulp per element, ~2^-9 relative).

Tracker cut CID
---------------
``commit_cid = trk1-sha256(domain|commit|canonical cut)`` and
``final_cid = trk1-sha256(domain|final|canonical cut)`` (join_pack.
tracker_cut_cids -- the LOADER recomputes both from source_meta.cut and
refuses a mismatch) where the canonical cut is the sorted-JSON of
{generation, run_id, completed_step, assignment_revision, assignment_digest,
layout_id, geometry, lane roots, csrda cursors, csrda refs digest, csrda
key-set digest, expert bank_root, tree cursors, layout digest, base-bytes
digest, tree_refs_fp32 digest}. It is STATE identity: two exports of the
same settled state and the same base inputs mint the same CIDs; different
boot bytes never share one. The served FLEET_LATEST-equivalent carries the
same pair plus the pack's content digest / file / sha256 / bytes, which the
trainer's currentness gate binds against the loaded object.

Path-check threat model (the drill and the wrapper generator)
-------------------------------------------------------------
The isolation checks in ops/a0/tracker_boot_drill.sh and ops/20260827/
gen_global_wrappers.py (realpath allowlist, symlink refusal, stamped stage
dirs, inode re-check immediately before each mutation -- the drill owns
the re-check) defend against an operator typo and against an unprivileged
concurrent writer swapping a path between check and use. They make NO
claim against a concurrent writer holding root on the syncer: bind mounts
are invisible to realpath and ``-L``, and root can re-point any directory
at any time. The syncers are single-operator hosts; that is the boundary.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import torch

from mesh.runtime import join_pack as jp
from mesh.runtime.coupled_sparse_rda import (
    _csrda_key_order,
    assign_balanced_tensor_views,
)
from mesh.runtime.federated_relora_state import federated_expert_state_checksum
from mesh.runtime.fleet_generation import run_id_matches_generation
from mesh.runtime.join_pack import (  # re-exported for callers/tests
    TRACKER_CID_PREFIX as CID_PREFIX,
    TRACKER_CUT_DOMAIN as CUT_DOMAIN,
    tracker_cut_cids,
)
from mesh.tracker import roots as roots_mod
from mesh.tracker.daemon import (
    CHECKPOINT_NAME,
    CHECKPOINT_SCHEMA,
    HOLES_NAME,
    ROOTS_NAME,
    TREE_LAYOUT_NAME,
)
from mesh.tracker.expert_applier import _EXPERT_SEMANTIC, _row_binding
from mesh.tracker.roots import tensor_state_bytes
from mesh.tracker.tree_applier import _TREE_SEMANTIC

__all__ = ["CID_PREFIX", "CUT_DOMAIN", "tracker_cut_cids"]

META_SCHEMA = 3
TRACKER_LATEST_NAME = "FLEET_LATEST.json"
JOIN_LATEST_NAME = "JOIN_LATEST.json"
BASE_MANIFEST_SCHEMA = 2
CSRDA_KEYS_SCHEMA = "mesh-csrda-keys-v1"
# A csrda keys document / base-trunk source cut by the trainer's STEP-0
# genesis export (mesh/tracker/genesis_export.py) rather than a committed
# shard or the tracker's own state. The csrda family is launch-static
# (post_step_sparseloco_parameters is fixed at construction), so a
# genesis-step0 keys doc binds the family for the whole generation and is
# accepted at ANY export step; its own completed_step is 0.
GENESIS_STEP0_SOURCE = "genesis-step0"

# Per-key trunk source classes (source_meta.coverage).
CLASS_CSRDA = "csrda"
CLASS_CSRDA_FALLBACK = "csrda-fallback"
CLASS_TREE = "tree"
CLASS_TREE_FALLBACK = "tree-fallback"
CLASS_BASE = "base"

_DTYPE_RE = re.compile(r"^torch\.[a-z0-9_]+$")


class TrackerPackError(RuntimeError):
    """The tracker state cannot honestly produce a pack (fail-closed)."""


# ---------------------------------------------------------------------------
# Digests
# ---------------------------------------------------------------------------


def tensor_digest(tensor: torch.Tensor) -> str:
    """blake2b over (dtype, shape, raw bytes at the stored dtype)."""
    digest = hashlib.blake2b(digest_size=32)
    digest.update(str(tensor.dtype).encode())
    digest.update(json.dumps([int(d) for d in tensor.shape]).encode())
    digest.update(tensor_state_bytes(tensor.detach().cpu().contiguous()))
    return digest.hexdigest()


def tensors_digest(tensors: Mapping[str, torch.Tensor]) -> str:
    """Order-independent digest over a {name: tensor} set (empty -> the
    digest of nothing, still a fixed value)."""
    digest = hashlib.blake2b(digest_size=32)
    for name in sorted(tensors):
        raw = str(name).encode()
        digest.update(len(raw).to_bytes(4, "little"))
        digest.update(raw)
        digest.update(bytes.fromhex(tensor_digest(tensors[name])))
    return digest.hexdigest()


def pin_cpu_threads(default: int = 1) -> int:
    """Pin the tracker-host TOOLS (export / verify / manifest / inventory)
    to the tracker's NUMERIC ABI: torch intra-op AND inter-op thread pools
    = 1 (mesh.tracker.roots.pin_numeric_abi -- the only configuration whose
    fp32 reduction order is defined; the daemon pins the same in its main,
    and the roots a tool recomputes must be bit-comparable with the
    daemon's). Two failures this closes at once (2026-09-02, relay_a): an
    unpinned exporter ran at ~1350% CPU / 14 GB RSS on the corpus-streamer
    relay host (the fleet's outer lag tripled while it ran), and an
    unpinned root recompute is not the daemon's ABI. MESH_TRACKER_TORCH_
    THREADS is honored ONLY as 1; any other value is refused loudly."""
    raw = os.environ.get("MESH_TRACKER_TORCH_THREADS", "").strip()
    if raw and raw != "1":
        raise TrackerPackError(
            f"MESH_TRACKER_TORCH_THREADS={raw!r}: the tracker tools run under the "
            "numeric ABI (1 intra-op / 1 inter-op thread); other widths fork the "
            "root ABI and starve the tracker host"
        )
    fingerprint = roots_mod.pin_numeric_abi()
    if int(fingerprint.get("num_threads", 0)) != 1:
        raise TrackerPackError(f"could not pin torch to 1 thread: {fingerprint}")
    return 1


def names_digest(names) -> str:
    digest = hashlib.sha256()
    for name in sorted(str(n) for n in names):
        digest.update(name.encode())
        digest.update(b"\n")
    return digest.hexdigest()


def blake2b_file(path: str | Path, *, chunk_bytes: int = 8 << 20) -> str:
    """px.fleet_checkpoint.digest_file's algorithm (blake2b-256), local so
    the tracker host never needs the px tree on sys.path."""
    digest = hashlib.blake2b(digest_size=32)
    with Path(path).open("rb") as handle:
        while block := handle.read(chunk_bytes):
            digest.update(block)
    return digest.hexdigest()


def sha256_file(path: str | Path) -> str:
    sha = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 22), b""):
            sha.update(block)
    return sha.hexdigest()


# ---------------------------------------------------------------------------
# Tracker state readers
# ---------------------------------------------------------------------------


def load_tracker_checkpoint(state_dir: str | Path) -> tuple[dict, Path]:
    """weights_only load of the daemon self-checkpoint; schema-2 pinned."""
    path = Path(state_dir) / CHECKPOINT_NAME
    if not path.is_file():
        raise TrackerPackError(
            f"{state_dir} holds no {CHECKPOINT_NAME} (not a tracker state dir)"
        )
    state = torch.load(str(path), map_location="cpu", weights_only=True)
    if int(state.get("schema", -1)) != CHECKPOINT_SCHEMA:
        raise TrackerPackError(
            f"unsupported tracker checkpoint schema {state.get('schema')!r} "
            f"(expected {CHECKPOINT_SCHEMA})"
        )
    if not isinstance(state.get("appliers"), dict):
        raise TrackerPackError("tracker checkpoint carries no appliers block")
    return state, path


def load_last_roots_line(state_dir: str | Path) -> dict | None:
    """The newest parseable line of roots.jsonl, or None when absent."""
    path = Path(state_dir) / ROOTS_NAME
    if not path.is_file():
        return None
    last: dict | None = None
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                entry = json.loads(line)
            except ValueError:
                continue  # torn tail line; the previous one stands
            if isinstance(entry, dict) and isinstance(entry.get("roots"), dict):
                last = entry
    return last


def load_hole_ledger(state_dir: str | Path) -> set[tuple[str, str, str]]:
    """The daemon's DURABLE hole ledger (holes.jsonl, flip 5): appended and
    fsynced the moment a hole is seen, so it can be AHEAD of the torch
    checkpoint (which pending-gap refusals block). Torn lines skipped
    exactly like the daemon's own reload."""
    path = Path(state_dir) / HOLES_NAME
    holes: set[tuple[str, str, str]] = set()
    if not path.is_file():
        return holes
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                entry = json.loads(line)
                holes.add((str(entry["lane"]), str(entry["key"]), str(entry["reason"])))
            except (KeyError, TypeError, ValueError):
                continue
    return holes


def csrda_horizon(
    completed_step: int, *, fragments: int, every: int, start_step: int = 0
) -> dict[int, int]:
    """Per-fragment settled boundary at ``completed_step`` -- the trainer's
    checkpoint-drain horizon (px/outer_backbone.py drain), through the ONE
    boundary law (mesh/runtime/backbone/csrda_client.last_elapsed_boundary)."""
    from mesh.runtime.backbone.csrda_client import last_elapsed_boundary

    return {
        fragment_id: last_elapsed_boundary(
            int(completed_step),
            fragment_id=fragment_id,
            n_fragments=int(fragments),
            interval=int(every),
            start_step=int(start_step),
        )
        for fragment_id in range(int(fragments))
    }


def tree_horizon(
    completed_step: int, cadence: Mapping[str, tuple[int, int]]
) -> dict[str, int]:
    """Per-"plane|fragment" settled round at ``completed_step`` through
    Track B's OWN horizon law (tree_applier.genesis_cursors -- what
    MESH_TRACKER_HALT_STEP freezes the tree lane at)."""
    from mesh.tracker.tree_applier import genesis_cursors

    out: dict[str, int] = {}
    for plane, (every, fragments) in cadence.items():
        for fragment, cursor in genesis_cursors(
            int(completed_step), every=int(every), fragments=int(fragments)
        ).items():
            out[f"{plane}|{int(fragment)}"] = int(cursor)
    return out


def load_tree_cadence(path: str | Path) -> dict[str, tuple[int, int]]:
    """{plane: (every, fragments)} from a Track B tree snapshot (.pt,
    ``{"planes": {name: {every, fragments, ...}}}`` -- the daemon's
    MESH_TRACKER_GENESIS_TREE file) or a JSON ``{plane: {every, fragments}}``."""
    path = Path(path)
    if path.suffix == ".json":
        raw = json.loads(path.read_text())
        planes = raw.get("planes", raw) if isinstance(raw, Mapping) else None
    else:
        raw = torch.load(str(path), map_location="cpu", weights_only=True)
        planes = raw.get("planes") if isinstance(raw, Mapping) else None
    return tree_cadence_from_planes(planes, origin=str(path))


def tree_cadence_from_planes(
    planes, *, origin: str
) -> dict[str, tuple[int, int]]:
    """{plane: (every, fragments)} from an already-loaded planes mapping
    (a stamped tree snapshot's ``planes`` -- the genesis path hands the
    verified object over, never a path to re-read)."""
    path = origin
    if not isinstance(planes, Mapping) or not planes:
        raise TrackerPackError(f"{path} holds no tree planes with cadence")
    out: dict[str, tuple[int, int]] = {}
    for name, plane in planes.items():
        try:
            every, fragments = int(plane["every"]), int(plane["fragments"])
        except (KeyError, TypeError, ValueError) as error:
            raise TrackerPackError(
                f"{path}: plane {name!r} lacks every/fragments: {error}"
            ) from error
        if every < 1 or fragments < 1:
            raise TrackerPackError(f"{path}: plane {name!r} cadence is invalid")
        out[str(name)] = (every, fragments)
    return out


@dataclass(frozen=True)
class CsrdaKeysDoc:
    """The model's active csrda family, STAMPED with the committed shard it
    was cut from (scripts/tracker_refs_from_checkpoint.py --keys-out)."""

    generation: str
    run_id: str
    completed_step: int
    commit_cid: str
    layout_id: str
    shard_name: str
    shard_blake2b: str
    shard_rank: int
    lane: str
    keys: frozenset[str]
    origin: str
    # PROVENANCE (Track D r3): "owner_shard" = cut from a committed owner
    # shard (external attestation of the family); "tracker" = cut from the
    # TRACKER's own csrda references at the export step (self-attestation;
    # the adoption ceremony's commit-free cut) -- then ``csrda_root`` is the
    # roots-line csrda root at that step and the exporter binds it to the
    # root it recomputes from the checkpoint, and ``shard`` names the
    # tracker checkpoint file + its blake2b at the cut.
    source: str = "owner_shard"
    csrda_root: str = ""

    @classmethod
    def from_payload(cls, payload: Mapping, *, origin: str) -> "CsrdaKeysDoc":
        if not isinstance(payload, Mapping) or payload.get("schema") != CSRDA_KEYS_SCHEMA:
            raise TrackerPackError(
                f"{origin} is not a stamped csrda keys document "
                f"(schema {CSRDA_KEYS_SCHEMA!r}); bare key lists, tensor "
                "mappings and refs files are refused -- cut the document from "
                "a committed shard with tracker_refs_from_checkpoint.py --keys-out"
            )
        try:
            shard = payload["shard"]
            keys = payload["keys"]
            if not isinstance(keys, list) or not keys:
                raise ValueError("empty key list")
            source = str(payload.get("source", "owner_shard") or "owner_shard")
            if source not in CSRDA_KEYS_SOURCES:
                raise ValueError(f"unknown source {source!r} (want one of {sorted(CSRDA_KEYS_SOURCES)})")
            doc = cls(
                generation=str(payload["generation"]),
                run_id=str(payload["run_id"]),
                completed_step=int(payload["completed_step"]),
                commit_cid=str(payload["commit_cid"]),
                layout_id=str(payload["layout_id"]),
                shard_name=str(shard["name"]),
                shard_blake2b=str(shard["blake2b"]),
                shard_rank=int(shard["rank"]),
                lane=str(payload["lane"]),
                keys=frozenset(str(k) for k in keys),
                origin=origin,
                source=source,
                csrda_root=str(payload.get("csrda_root", "") or ""),
            )
        except (KeyError, TypeError, ValueError) as error:
            raise TrackerPackError(f"invalid csrda keys document {origin}: {error}") from error
        if not doc.generation or not doc.run_id or not doc.commit_cid or not doc.shard_blake2b:
            raise TrackerPackError(f"csrda keys document {origin} lacks identity fields")
        if doc.source == "tracker" and not doc.csrda_root:
            raise TrackerPackError(
                f"tracker-sourced csrda keys document {origin} carries no csrda_root "
                "(the root at the cut is what binds it to the exported state)"
            )
        if doc.source == "tracker" and not doc.layout_id:
            raise TrackerPackError(
                f"tracker-sourced csrda keys document {origin} carries no layout_id: "
                "the family must be bound to the model layout it was cut for"
            )
        if not run_id_matches_generation(doc.run_id, doc.generation):
            raise TrackerPackError(
                f"csrda keys document {origin}: run {doc.run_id!r} is not of "
                f"generation {doc.generation!r}"
            )
        if len(doc.keys) != len(keys):
            raise TrackerPackError(f"csrda keys document {origin} repeats keys")
        if doc.source == GENESIS_STEP0_SOURCE and doc.completed_step != 0:
            raise TrackerPackError(
                f"csrda keys document {origin} claims the genesis-step0 source "
                f"at step {doc.completed_step}; a genesis export is a step-0 cut"
            )
        return doc

    def to_payload(self) -> dict:
        payload = {
            "schema": CSRDA_KEYS_SCHEMA,
            "generation": self.generation,
            "run_id": self.run_id,
            "completed_step": int(self.completed_step),
            "commit_cid": self.commit_cid,
            "layout_id": self.layout_id,
            "shard": {"name": self.shard_name, "blake2b": self.shard_blake2b,
                      "rank": int(self.shard_rank)},
            "lane": self.lane,
            "keys": sorted(self.keys),
            "key_count": len(self.keys),
            "source": self.source,
        }
        if self.csrda_root:
            payload["csrda_root"] = self.csrda_root
        return payload


CSRDA_KEYS_SOURCES = frozenset({"owner_shard", "tracker", GENESIS_STEP0_SOURCE})


def csrda_keys_doc_from_tracker(
    state_dir: str | Path,
    *,
    generation: str,
    completed_step: int,
    layout_id: str = "",
    lane: str = "csrda",
) -> CsrdaKeysDoc:
    """The csrda family cut from the TRACKER's own state (Track D r3: the
    adoption ceremony's cut is a horizon-aligned step no owner ever
    commits, so no owner shard exists for it). Self-attested: ``csrda_root``
    is the roots line's csrda root, which the exporter re-derives from the
    checkpoint tensors and requires to match (one cut), ``shard`` names the
    checkpoint file + its blake2b at the cut, and ``commit_cid`` is the
    root-derived cut id. The keys are exactly the checkpoint's references
    (the exporter requires equality)."""
    state_dir = Path(state_dir)
    state, ckpt_path = load_tracker_checkpoint(state_dir)
    line = load_last_roots_line(state_dir)
    if line is None:
        raise TrackerPackError(f"{state_dir} has no roots line; cannot stamp a tracker keys document")
    root = str(((line.get("roots") or {}).get("csrda")) or "")
    if not root:
        raise TrackerPackError("roots line carries no csrda root; cannot stamp a tracker keys document")
    saved = dict(state.get("appliers") or {}).get("csrda")
    if not isinstance(saved, Mapping) or not isinstance(saved.get("references"), Mapping) or not saved["references"]:
        raise TrackerPackError("tracker checkpoint holds no csrda references")
    run_id = str(state.get("run_id", "") or line.get("run", "") or "")
    if not run_id_matches_generation(run_id, generation):
        raise TrackerPackError(
            f"tracker checkpoint run {run_id!r} is not of generation {generation!r}"
        )
    digest = hashlib.blake2b(digest_size=32)
    with open(ckpt_path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return CsrdaKeysDoc(
        generation=str(generation),
        run_id=run_id,
        completed_step=int(completed_step),
        commit_cid=f"tracker-csrda-root:{root}",
        layout_id=str(layout_id or ""),
        shard_name=ckpt_path.name,
        shard_blake2b=digest.hexdigest(),
        shard_rank=-1,
        lane=str(lane),
        keys=frozenset(str(k) for k in saved["references"]),
        origin=f"tracker:{state_dir.name}@{completed_step}",
        source="tracker",
        csrda_root=root,
    )


def load_csrda_keys_doc(path: str | Path) -> CsrdaKeysDoc:
    path = Path(path)
    if path.suffix in (".pt", ".pth"):
        raise TrackerPackError(
            f"{path}: a refs tensor file is not a stamped csrda keys "
            "document; re-run tracker_refs_from_checkpoint.py with --keys-out"
        )
    try:
        payload = json.loads(path.read_text())
    except ValueError as error:
        raise TrackerPackError(f"{path} is not JSON: {error}") from error
    return CsrdaKeysDoc.from_payload(payload, origin=path.name)


@dataclass(frozen=True)
class CsrdaLane:
    references: dict[str, torch.Tensor]
    cursors: dict[int, int]
    anchors: dict[int, int]
    assignment_revision: int
    generation: str


def read_csrda_lane(state: Mapping) -> CsrdaLane | None:
    saved = dict(state.get("appliers") or {}).get("csrda")
    if saved is None:
        return None
    if not isinstance(saved, Mapping):
        raise TrackerPackError("csrda applier state is not a mapping")
    refs = saved.get("references")
    if not isinstance(refs, Mapping) or not refs:
        raise TrackerPackError("csrda applier state holds no references")
    references: dict[str, torch.Tensor] = {}
    for name, tensor in refs.items():
        if not isinstance(tensor, torch.Tensor):
            raise TrackerPackError(f"csrda reference {name!r} is not a tensor")
        references[str(name)] = tensor.detach().contiguous().clone()
    cursors = {int(k): int(v) for k, v in dict(saved.get("cursors") or {}).items()}
    if not cursors:
        raise TrackerPackError("csrda applier state holds no fragment cursors")
    anchors = {int(k): int(v) for k, v in dict(saved.get("anchors") or {}).items()}
    return CsrdaLane(
        references=references,
        cursors=cursors,
        anchors=anchors,
        assignment_revision=int(saved.get("assignment_revision", 0) or 0),
        generation=str(saved.get("generation", "")),
    )


def recompute_csrda_root(
    state: Mapping, *, sensitive_names: frozenset[str]
) -> str:
    """The csrda Level-2 aggregate root from the CHECKPOINT tensors, through
    the roots module (csrda_fragment_leaf + MerkleRootBook): fragment views
    rebuilt exactly as genesis builds them (assign_balanced_tensor_views
    over the ref shapes with the sorted sensitive set), the roster digest
    must reproduce the checkpoint's before any leaf is hashed."""
    saved = dict(state.get("appliers") or {}).get("csrda")
    if not isinstance(saved, Mapping):
        raise TrackerPackError("no csrda applier state to recompute a root from")
    refs = saved["references"]
    moms = saved.get("momentum") or {}
    cursors = {int(k): int(v) for k, v in dict(saved.get("cursors") or {}).items()}
    semantic = {int(k): int(v) for k, v in dict(saved.get("semantic_hashes") or {}).items()}
    unknown = sorted(sensitive_names - set(refs))
    if unknown:
        raise TrackerPackError(
            f"sensitive names absent from the checkpoint references: {unknown[:4]}"
        )
    shapes = {name: tuple(t.shape) for name, t in refs.items()}
    try:
        views = assign_balanced_tensor_views(
            shapes, len(cursors), split_last_dim_names=tuple(sorted(sensitive_names))
        )
    except ValueError as error:
        raise TrackerPackError(f"cannot rebuild csrda fragment views: {error}") from error
    roster = roots_mod.roster_digest(
        f"{fid}:{view.key}" for fid, fragment in enumerate(views) for view in fragment
    )
    if roster.hex() != str(saved.get("roster_digest", "")):
        raise TrackerPackError(
            "csrda fragment views rebuilt from the checkpoint shapes + the "
            "supplied sensitive set do not reproduce the tracker's roster "
            "digest (wrong --sensitive-names or fragment count); the root "
            "cannot be recomputed"
        )
    abi = roots_mod.abi_digest(dict(saved.get("abi") or {}))
    book = roots_mod.MerkleRootBook(header=roster)
    for fid, fragment in enumerate(views):
        identity = roots_mod.RootIdentity(
            generation=str(saved.get("generation", "")),
            lane=str(saved.get("lane", "csrda")),
            fragment=str(fid),
            cursor=int(cursors[fid]),
            semantic=int(semantic.get(fid, 0)),
            assignment_revision=int(saved.get("assignment_revision", 0) or 0),
            abi=int(abi),
        )
        key_order = _csrda_key_order(fragment)
        leaf = roots_mod.csrda_fragment_leaf(
            identity,
            key_order=key_order,
            references={v.key: v.select(refs[v.name]) for v in fragment},
            momentum={v.key: v.select(moms[v.name]) for v in fragment},
        )
        book.update_leaf(identity.leaf_id(), leaf)
    return book.root()


@dataclass(frozen=True)
class ExpertLane:
    entries: dict[str, jp.BankEntry]
    expected_keys: frozenset[str]
    contributor_count: int
    alpha_count: int
    carry_count: int
    generation: str
    run_id: str
    root: str


def read_expert_lane(
    state: Mapping, *, geometry: jp.PackGeometry, cut_step: int | None = None
) -> ExpertLane | None:
    """The tracker's installed bank as pack keyframes: every row's per-key
    BINDING re-derived through the expert applier's own ``_row_binding``
    (the schema-10 identity + version + checksum hash -- a row swapped
    between wire keys refuses), its checksum reproduced, and the lane
    geometry fenced against the declared PackGeometry. Also recomputes the
    expert Level-2 root through the roots module.

    ``cut_step`` (Track D, Review r2 finding 1): the pack's step. The expert
    halt is only a ceiling on NEW artifacts (it never rewinds an installed
    row), so a step-coherent cut must be proven per row: the checkpoint's
    ``activation_steps`` (Track A) must be present and every installed
    row's activation_step must be <= the cut, or the export refuses --
    a bank carrying a row activated AFTER the trunk's step is a hybrid.
    """
    saved = dict(state.get("appliers") or {}).get("expert")
    if saved is None:
        return None
    if not isinstance(saved, Mapping):
        raise TrackerPackError("expert applier state is not a mapping")
    activation_steps: dict[str, int] | None = None
    if cut_step is not None:
        raw_steps = saved.get("activation_steps")
        if not isinstance(raw_steps, Mapping):
            raise TrackerPackError(
                "expert applier state carries no per-key activation_steps "
                "(pre-Track-A checkpoint schema): a step-coherent expert cut "
                f"at step {int(cut_step)} cannot be proven; re-run the daemon "
                "on the current tree so the checkpoint records them"
            )
        activation_steps = {str(k): int(v) for k, v in raw_steps.items()}
    contributor_count = int(saved.get("contributor_count", -1))
    alpha_count = int(saved.get("alpha_count", -1))
    carry_count = int(saved.get("carry_count", -1))
    problems = []
    if contributor_count != geometry.contributor_count:
        problems.append(
            f"contributor_count {contributor_count} != geometry "
            f"{geometry.contributor_count} (the live receiver decodes with "
            "coordinator.world_size = the logical composer roster; a tracker "
            "constructed with the NODE count frames unreadable keyframes)"
        )
    if alpha_count != geometry.alpha_count:
        problems.append(
            f"alpha_count {alpha_count} != geometry alpha_count "
            f"{geometry.alpha_count}"
        )
    if carry_count != geometry.carry_width:
        problems.append(
            f"carry_count {carry_count} != geometry carry_width "
            f"{geometry.carry_width}"
        )
    expected_keys = frozenset(str(k) for k in (saved.get("expected_keys") or ()))
    roster = frozenset(geometry.wire_keys())
    if expected_keys != roster:
        problems.append(
            f"tracker expert roster ({len(expected_keys)} keys) != the "
            f"geometry's enumerated roster ({len(roster)} keys); e.g. "
            f"tracker-only {sorted(expected_keys - roster)[:3]}, "
            f"geometry-only {sorted(roster - expected_keys)[:3]}"
        )
    if problems:
        raise TrackerPackError(
            "expert lane geometry disagrees with the declared pack "
            "geometry: " + "; ".join(problems)
        )
    entries: dict[str, jp.BankEntry] = {}
    expected_numel = geometry.matrix_count * geometry.matrix_numel
    abi = roots_mod.abi_digest(dict(saved.get("abi") or {}))
    book = roots_mod.MerkleRootBook(header=roots_mod.roster_digest(expected_keys))
    generation = str(saved.get("generation", ""))
    for key, slot in dict(saved.get("bank") or {}).items():
        key = str(key)
        geometry.parse_wire_key(key)
        codes, alphas, carry = slot["codes"], slot["alphas"], slot["carry"]
        if int(codes.numel()) != expected_numel:
            raise TrackerPackError(
                f"expert {key} codes numel {int(codes.numel())} != "
                f"matrix_count*matrix_numel {expected_numel}"
            )
        scale_version = int(slot["scale_version"])
        version = int(slot["version"])
        checksum = str(slot["checksum"])
        if activation_steps is not None:
            if key not in activation_steps:
                raise TrackerPackError(
                    f"expert {key} has no recorded activation_step in the "
                    "checkpoint; a step-coherent cut cannot be proven for it"
                )
            if activation_steps[key] > int(cut_step):
                raise TrackerPackError(
                    f"expert {key} v{version} activated at step "
                    f"{activation_steps[key]}, AFTER the pack's cut step "
                    f"{int(cut_step)}: the bank is not step-coherent with "
                    "the trunk (choose a cut >= the max installed "
                    "activation_step; the boot drill auto-advances to it)"
                )
        binding = slot.get("binding")
        if binding is None:
            raise TrackerPackError(
                f"expert {key} checkpoint row carries no binding (pre-binding "
                "checkpoint schema); a row without its wire-key binding cannot "
                "be proven to belong to this expert"
            )
        # The applier's OWN binding derivation (P7: one implementation).
        if str(binding) != _row_binding(key, version, checksum):
            raise TrackerPackError(
                f"expert {key} checkpoint row binding does not reproduce for "
                "this wire key (row swapped between experts, or metadata from "
                "another snapshot)"
            )
        # The ONE expert content hash: a torn checkpoint refuses here
        # exactly like ExpertBankApplier.load_state_dict.
        actual = federated_expert_state_checksum(
            codes, alphas, carry, scale_version=scale_version,
            scale_rows=tuple(slot["scale_rows"]) if slot.get("scale_rows") else None
        )
        if actual != checksum:
            raise TrackerPackError(
                f"expert {key} checkpoint content does not reproduce its "
                f"recorded checksum ({actual[:12]} != {checksum[:12]})"
            )
        entry = jp.encode_bank_keyframe(
            codes.reshape(-1),
            alphas,
            carry,
            base_version=version,
            scale_version=scale_version,
            contributor_count=geometry.contributor_count,
            scale_rows=tuple(slot["scale_rows"]) if slot.get("scale_rows") else None
        )
        assert entry.state_checksum == actual
        entries[key] = entry
        identity = roots_mod.RootIdentity(
            generation=generation,
            lane=str(saved.get("lane", "expert")),
            fragment=key,
            cursor=version,
            semantic=_EXPERT_SEMANTIC,
            assignment_revision=int(slot.get("assignment_revision", 0)),
            abi=int(abi),
        )
        leaf = roots_mod.expert_leaf(
            identity,
            state_checksum=checksum,
            version=version,
            scale_version=scale_version,
            last_restart_version=int(slot.get("last_restart_version", 0)),
            writer_term=int(slot.get("writer_term", 0)),
        )
        book.update_leaf(identity.leaf_id(), leaf)
    root = book.root()
    missing = len(expected_keys) - len(entries)
    if missing:
        root = f"incomplete:{missing}:{root}"  # ExpertBankApplier._flag_incomplete
    return ExpertLane(
        entries=entries,
        expected_keys=expected_keys,
        contributor_count=contributor_count,
        alpha_count=alpha_count,
        carry_count=carry_count,
        generation=generation,
        run_id=str(saved.get("run_id", "")),
        root=root,
    )


@dataclass(frozen=True)
class TreeLane:
    references: dict[str, torch.Tensor]  # "plane|fragment" -> flat tensor
    cursors: dict[str, int]
    generation: str
    # Track B: the persisted model-key layout (appliers.tree.layout), the
    # parse_tree_layout document, or None for a pre-Track-B checkpoint.
    layout_payload: dict | None = None
    root: str = ""


def read_tree_lane(state: Mapping) -> TreeLane | None:
    saved = dict(state.get("appliers") or {}).get("tree")
    if saved is None:
        return None
    if not isinstance(saved, Mapping):
        raise TrackerPackError("tree applier state is not a mapping")
    refs = saved.get("references")
    if not isinstance(refs, Mapping) or not refs:
        raise TrackerPackError("tree applier state holds no references")
    references = {
        str(k): v.detach().contiguous().clone() for k, v in refs.items()
    }
    cursors = {str(k): int(v) for k, v in dict(saved.get("cursors") or {}).items()}
    layout = saved.get("layout")
    layout_payload = (
        json.loads(json.dumps(layout))
        if isinstance(layout, Mapping) and layout.get("planes")
        else None
    )
    # Recompute the tree Level-2 root through the roots module.
    wire_dtype = str(saved.get("wire_dtype", ""))
    if wire_dtype not in _TREE_SEMANTIC:
        raise TrackerPackError(f"tree checkpoint wire dtype {wire_dtype!r} unknown")
    abi = roots_mod.abi_digest(dict(saved.get("abi") or {}))
    book = roots_mod.MerkleRootBook(header=roots_mod.roster_digest(references))
    for lane_key, tensor in references.items():
        identity = roots_mod.RootIdentity(
            generation=str(saved.get("generation", "")),
            lane=str(saved.get("lane", "tree")),
            fragment=lane_key,
            cursor=int(cursors.get(lane_key, 0)),
            semantic=_TREE_SEMANTIC[wire_dtype],
            assignment_revision=int(saved.get("assignment_revision", 0) or 0),
            abi=int(abi),
        )
        book.update_leaf(identity.leaf_id(), roots_mod.tree_leaf(identity, reference=tensor))
    return TreeLane(
        references=references,
        cursors=cursors,
        generation=str(saved.get("generation", "")),
        layout_payload=layout_payload,
        root=book.root(),
    )


def load_tree_layout_sidecar(state_dir: str | Path) -> dict | None:
    """``<state-dir>/tree_layout.json`` (daemon._write_tree_layout_sidecar),
    or None when absent."""
    path = Path(state_dir) / TREE_LAYOUT_NAME
    if not path.is_file():
        return None
    payload = json.loads(path.read_text())
    if not isinstance(payload, Mapping) or not payload.get("planes"):
        raise TrackerPackError(f"{path} is not a tree layout document")
    return dict(payload)


# ---------------------------------------------------------------------------
# Tree layout: (plane, fragment) flat tensor -> named model tensors
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TreeLayoutEntry:
    name: str
    shape: tuple[int, ...]
    dtype: str  # "torch.bfloat16" etc. -- the MODEL dtype of this key

    @property
    def numel(self) -> int:
        out = 1
        for dim in self.shape:
            out *= int(dim)
        return out


def parse_tree_layout(payload: Mapping) -> dict[str, tuple[TreeLayoutEntry, ...]]:
    """``{"planes": {"<plane>|<fragment>": [{name, shape, dtype}, ...]}}``.

    Entry order MUST be the flat-tensor order, which the live plane fixes
    as ``sorted(names)`` within a fragment (px/tree_plane.py
    _reduce_fragment: ``torch.cat([deltas[n] for n in sorted(deltas)])``);
    an unsorted list is refused rather than silently re-sorted so a
    hand-written layout that disagrees with the wire is caught.
    """
    planes = payload.get("planes")
    if not isinstance(planes, Mapping) or not planes:
        raise TrackerPackError("tree layout must carry a non-empty 'planes' map")
    out: dict[str, tuple[TreeLayoutEntry, ...]] = {}
    for lane_key, entries in planes.items():
        lane_key = str(lane_key)
        if "|" not in lane_key:
            raise TrackerPackError(
                f"tree layout lane {lane_key!r} is not '<plane>|<fragment>'"
            )
        parsed: list[TreeLayoutEntry] = []
        for raw in entries:
            try:
                entry = TreeLayoutEntry(
                    name=str(raw["name"]),
                    shape=tuple(int(d) for d in raw["shape"]),
                    dtype=str(raw["dtype"]),
                )
            except (KeyError, TypeError, ValueError) as error:
                raise TrackerPackError(
                    f"tree layout lane {lane_key!r} entry {raw!r}: {error}"
                ) from error
            if not _DTYPE_RE.match(entry.dtype) or not hasattr(
                torch, entry.dtype[len("torch."):]
            ):
                raise TrackerPackError(
                    f"tree layout {entry.name!r} dtype {entry.dtype!r} is not "
                    "a torch dtype string"
                )
            parsed.append(entry)
        names = [e.name for e in parsed]
        if names != sorted(names) or len(set(names)) != len(names):
            raise TrackerPackError(
                f"tree layout lane {lane_key!r} names must be sorted and "
                "unique (the live plane concatenates sorted(names))"
            )
        out[lane_key] = tuple(parsed)
    return out


def layout_digest(layout: Mapping[str, tuple[TreeLayoutEntry, ...]]) -> str:
    """Canonical digest of a resolved layout (lane -> ordered entries)."""
    canonical = {
        lane: [[e.name, list(e.shape), e.dtype] for e in entries]
        for lane, entries in sorted(layout.items())
    }
    return hashlib.sha256(
        json.dumps(canonical, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def resolve_tree_layout(
    tree: TreeLane | None,
    state_dir: str | Path | None,
    *,
    override: Mapping | None = None,
    force_override: bool = False,
) -> tuple[dict[str, tuple[TreeLayoutEntry, ...]] | None, str]:
    """(layout, origin): ``--tree-layout`` override first, then the
    checkpoint-embedded layout, then the sidecar; (None, "none") when no
    source exists. An override that DIFFERS from a persisted layout is
    refused (the persisted one is the tracker's own truth about the wire
    order and the per-key model dtype) unless ``force_override``."""
    persisted: dict | None = None
    persisted_origin = "none"
    if tree is not None and tree.layout_payload:
        persisted, persisted_origin = tree.layout_payload, "checkpoint"
    elif state_dir is not None:
        sidecar = load_tree_layout_sidecar(state_dir)
        if sidecar is not None:
            persisted, persisted_origin = sidecar, "sidecar"
    if override is not None:
        parsed = parse_tree_layout(override)
        if persisted is not None and parse_tree_layout(persisted) != parsed:
            if not force_override:
                raise TrackerPackError(
                    "--tree-layout override disagrees with the tracker's "
                    f"persisted layout ({persisted_origin}); the persisted "
                    "layout is the tree lane's own record of wire order and "
                    "model dtypes. Drop the override, or --force-tree-layout "
                    "(drills only, stamped)"
                )
            return parsed, f"override!={persisted_origin}"
        return parsed, "override" if persisted is None else f"override=={persisted_origin}"
    if persisted is None:
        return None, "none"
    return parse_tree_layout(persisted), persisted_origin


def tree_trunk_from_lane(
    lane: TreeLane, layout: Mapping[str, tuple[TreeLayoutEntry, ...]]
) -> tuple[dict[str, torch.Tensor], dict[str, str]]:
    """Slice every (plane, fragment) flat reference into named model tensors
    at the layout's model dtype. Returns (tensors, cast notes by name).
    See ``tree_refs_from_lane`` for the exact fp32 companions."""
    tensors: dict[str, torch.Tensor] = {}
    casts: dict[str, str] = {}
    for name, fp32 in tree_refs_from_lane(lane, layout).items():
        entry = _layout_entry(layout, name)
        target = getattr(torch, entry.dtype[len("torch."):])
        if fp32.dtype != target:
            casts[name] = f"{fp32.dtype}->{target}"
            tensors[name] = fp32.to(target).contiguous()
        else:
            tensors[name] = fp32
    return tensors, casts


def _layout_entry(layout: Mapping[str, tuple[TreeLayoutEntry, ...]], name: str):
    for entries in layout.values():
        for entry in entries:
            if entry.name == name:
                return entry
    raise KeyError(name)


def tree_refs_from_lane(
    lane: TreeLane, layout: Mapping[str, tuple[TreeLayoutEntry, ...]]
) -> dict[str, torch.Tensor]:
    """The EXACT fp32 references per model key (what ``tree_refs_fp32``
    ships and what the joiner seeds its plane references from)."""
    missing = sorted(set(layout) - set(lane.references))
    extra = sorted(set(lane.references) - set(layout))
    if missing or extra:
        raise TrackerPackError(
            "tree layout / tracker tree lane roster mismatch: layout-only "
            f"{missing[:4]}, tracker-only {extra[:4]}"
        )
    tensors: dict[str, torch.Tensor] = {}
    for lane_key, entries in layout.items():
        flat = lane.references[lane_key].reshape(-1)
        if flat.dtype != torch.float32:
            raise TrackerPackError(
                f"tree lane {lane_key!r} reference is {flat.dtype}, not the "
                "fp32 live reference dtype; refusing a non-canonical export"
            )
        total = sum(e.numel for e in entries)
        if total != int(flat.numel()):
            raise TrackerPackError(
                f"tree lane {lane_key!r} layout covers {total} elements but "
                f"the tracker reference holds {int(flat.numel())}"
            )
        offset = 0
        for entry in entries:
            if entry.name in tensors:
                raise TrackerPackError(
                    f"tree layout names {entry.name!r} in more than one lane"
                )
            tensors[entry.name] = (
                flat[offset : offset + entry.numel].reshape(entry.shape).contiguous().clone()
            )
            offset += entry.numel
    return tensors


# ---------------------------------------------------------------------------
# Cut identity
# ---------------------------------------------------------------------------


def tracker_cut_payload(
    *,
    generation: str,
    run_id: str,
    completed_step: int,
    assignment_revision: int,
    assignment_digest: str,
    layout_id: str,
    geometry: Mapping,
    roots: Mapping[str, str],
    csrda_cursors: Mapping[int, int] | None,
    csrda_refs_digest: str,
    csrda_keys_digest: str,
    bank_root: str,
    tree_cursors: Mapping[str, int] | None,
    layout_digest_hex: str = "",
    base_digest: str = "",
    tree_refs_digest: str = "",
) -> dict:
    return {
        "domain": CUT_DOMAIN,
        "generation": str(generation),
        "run_id": str(run_id),
        "completed_step": int(completed_step),
        "assignment_revision": int(assignment_revision),
        "assignment_digest": str(assignment_digest),
        "layout_id": str(layout_id),
        "geometry": dict(geometry),
        "roots": {str(k): str(v) for k, v in sorted(dict(roots).items())},
        "csrda_cursors": {
            str(k): int(v) for k, v in sorted(dict(csrda_cursors or {}).items())
        },
        "csrda_refs_digest": str(csrda_refs_digest),
        "csrda_keys_digest": str(csrda_keys_digest),
        "bank_root": str(bank_root),
        "tree_cursors": {
            str(k): int(v) for k, v in sorted(dict(tree_cursors or {}).items())
        },
        "layout_digest": str(layout_digest_hex),
        "base_digest": str(base_digest),
        "tree_refs_digest": str(tree_refs_digest),
    }


# ---------------------------------------------------------------------------
# Geometry / base-trunk sources
# ---------------------------------------------------------------------------


def _shape_adapter_scaling(shape: "PackShape") -> str:
    """The shape's scaling; an environment value, when set, must agree (a mislabeled export is refused)."""
    env = os.environ.get("MESH_FEDERATED_RELORA_ADAPTER_SCALING", "").strip().lower()
    if env and env != shape.adapter_scaling:
        raise TrackerPackError(
            f"MESH_FEDERATED_RELORA_ADAPTER_SCALING={env!r} disagrees with the shape's adapter scaling "
            f"{shape.adapter_scaling!r} ({shape.origin}): the pack is labelled from the shape, not the environment"
        )
    return shape.adapter_scaling


@dataclass(frozen=True)
class PackShape:
    """Everything the tracker cannot know about the model's expert layout
    and the fleet roster -- from a wave pack or an explicit JSON."""

    geometry: jp.PackGeometry
    owner_modulus: int
    owner_roster: int
    node_span: int
    layout_id: str
    origin: str
    # rsLoRA (2026-09-21): the adapter product scaling the generation's experts train under; from the
    # reference wave pack's provenance or the shape JSON ("classic" when absent), never the exporter's env.
    adapter_scaling: str = "classic"

    def __post_init__(self) -> None:
        if self.adapter_scaling not in jp.ADAPTER_SCALINGS:
            raise TrackerPackError(f"shape {self.origin}: unknown adapter scaling {self.adapter_scaling!r}")


def pack_shape_from_payload(payload: Mapping, *, origin: str) -> PackShape:
    """The JSON shape form from an already-loaded (verified) document."""
    try:
        return PackShape(
            geometry=jp.PackGeometry.from_payload(payload["geometry"]),
            owner_modulus=int(payload["owner_modulus"]),
            owner_roster=int(payload["owner_roster"]),
            node_span=int(payload["node_span"]),
            layout_id=str(payload["layout_id"]),
            origin=origin,
            adapter_scaling=str(payload.get("adapter_scaling", "classic")).strip().lower(),
        )
    except (KeyError, TypeError, ValueError) as error:
        raise TrackerPackError(f"invalid geometry JSON {origin}: {error}") from error


def load_pack_shape(path: str | Path) -> tuple[PackShape, jp.JoinPackV2 | None]:
    """A wave join pack (.pt) or a JSON {geometry, owner_modulus,
    owner_roster, node_span, layout_id}. Returns the shape and, for a wave
    pack, the parsed pack (its trunk/bank can serve as base/fallback)."""
    path = Path(path)
    if path.suffix == ".json":
        payload = json.loads(path.read_text())
        return pack_shape_from_payload(payload, origin=f"json:{path.name}"), None
    pack = jp.load_and_validate(path, verify_payloads=False, accept_tracker=True)
    shape = PackShape(
        geometry=pack.geometry,
        owner_modulus=pack.provenance.owner_modulus,
        owner_roster=pack.provenance.owner_roster,
        node_span=pack.provenance.node_span,
        layout_id=pack.provenance.layout_id,
        origin=(
            f"pack:{path.name}@step{pack.provenance.completed_step}"
            f"/{pack.provenance.source}"
        ),
        adapter_scaling=pack.provenance.adapter_scaling,
    )
    return shape, pack


@dataclass(frozen=True)
class TensorSource:
    """A {name: tensor} input with whatever provenance it carries."""

    tensors: dict[str, torch.Tensor]
    origin: str
    generation: str = ""  # "" = unknown (plain tensor file)
    completed_step: int = -1  # -1 = unknown
    source: str = ""
    content_digest: str = ""


def tensor_source_from_pack(pack: jp.JoinPackV2, origin: str) -> TensorSource:
    return TensorSource(
        tensors=dict(pack.trunk),
        origin=origin,
        generation=pack.provenance.generation,
        completed_step=int(pack.provenance.completed_step),
        source=pack.provenance.source,
        content_digest=pack.content_digest,
    )


def load_tensor_dict(path: str | Path) -> TensorSource:
    """{name: tensor} from a plain torch file or a join pack's trunk."""
    path = Path(path)
    payload = torch.load(str(path), map_location="cpu", weights_only=True)
    if isinstance(payload, dict) and payload.get("join_pack") == jp.PACK_SCHEMA:
        pack = jp.parse_pack(payload)
        return tensor_source_from_pack(
            pack,
            f"pack:{path.name}@step{pack.provenance.completed_step}"
            f"/{pack.provenance.source}",
        )
    if not isinstance(payload, dict) or not payload:
        raise TrackerPackError(f"{path} is not a non-empty {{name: tensor}} dict")
    tensors: dict[str, torch.Tensor] = {}
    for name, value in payload.items():
        if not isinstance(value, torch.Tensor):
            raise TrackerPackError(
                f"{path}: entry {name!r} is {type(value).__name__}, not a tensor"
            )
        tensors[str(name)] = value.detach().contiguous().clone()
    return TensorSource(tensors=tensors, origin=f"tensors:{path.name}")


@dataclass(frozen=True)
class BaseManifest:
    """What the model's NON-lane keys are, per generation: the immutable-
    genesis allowlist (keys no lane ever tracks and no step ever changes)
    with their per-key digests, plus the buffer/other keys that are only
    ever legal from a same-generation, same-step base source.

    Built by scripts/tracker_base_manifest.py from the COMMITTED wave pack
    the served pointer (JOIN_LATEST/FLEET_LATEST) names, verified by
    file/sha256/bytes/content_digest -- the ``source`` block records that
    identity. STATELESS_FLEET §3's launch-time registry runs report-only
    this generation, so there is no machine-emitted genesis manifest yet:
    the operator-authored list IS the allowlist; the digests bind the bytes
    of a committed object of this generation, not any operator-chosen file."""

    generation: str
    immutable: frozenset[str]
    buffers: frozenset[str]
    digests: dict[str, str]
    source: dict
    origin: str

    @classmethod
    def from_payload(cls, payload: Mapping, *, origin: str) -> "BaseManifest":
        try:
            if int(payload.get("schema", -1)) != BASE_MANIFEST_SCHEMA:
                raise ValueError(
                    f"schema {payload.get('schema')!r} (expected "
                    f"{BASE_MANIFEST_SCHEMA}; re-cut with tracker_base_manifest.py)"
                )
            source = dict(payload["source"])
            for field_name in ("file", "sha256", "content_digest", "run_id",
                               "completed_step", "commit_cid", "pointer_dir"):
                # Present and non-empty; completed_step 0 is a REAL value
                # (a genesis-step0 source, scripts/tracker_base_manifest.py
                # --genesis-export), never "missing".
                if source.get(field_name) in (None, ""):
                    raise ValueError(f"source.{field_name} missing")
            if str(source.get("origin", "") or "") == GENESIS_STEP0_SOURCE and int(
                source.get("completed_step", -1)
            ) != 0:
                raise ValueError(
                    "source.origin is genesis-step0 but completed_step != 0"
                )
            return cls(
                generation=str(payload["generation"]),
                immutable=frozenset(str(k) for k in payload.get("immutable", ())),
                buffers=frozenset(str(k) for k in payload.get("buffers", ())),
                digests={str(k): str(v) for k, v in dict(payload.get("digests") or {}).items()},
                source=source,
                origin=origin,
            )
        except (KeyError, TypeError, ValueError) as error:
            raise TrackerPackError(f"invalid base manifest {origin}: {error}") from error

    def to_payload(self) -> dict:
        return {
            "schema": BASE_MANIFEST_SCHEMA,
            "generation": self.generation,
            "immutable": sorted(self.immutable),
            "buffers": sorted(self.buffers),
            "digests": dict(sorted(self.digests.items())),
            "source": dict(self.source),
        }


def load_base_manifest(path: str | Path) -> BaseManifest:
    path = Path(path)
    return BaseManifest.from_payload(json.loads(path.read_text()), origin=str(path.name))


# ---------------------------------------------------------------------------
# Assembly
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ExportOptions:
    completed_step: int
    generation: str
    run_id: str
    outer_every: int
    outer_fragments: int | None  # None = trust the checkpoint's cursor count
    assignment_digest: str
    assignment_revision: int
    # The model's active csrda family, STAMPED (see CsrdaKeysDoc) --
    # REQUIRED on every route unless allow_unverified_csrda_keys (stamped).
    csrda_keys: CsrdaKeysDoc | None = None
    # The sensitive (embedding / lm-head) set the tracker's fragment views
    # were built with (MESH_TRACKER_SENSITIVE_NAMES) -- needed to
    # recompute the csrda root.
    sensitive_names: frozenset[str] = frozenset()
    allow_no_csrda: bool = False
    allow_unverified_csrda_keys: bool = False
    # Base-trunk classification/binding.
    base_manifest: BaseManifest | None = None
    allow_unclassified_base: bool = False
    allow_base_step_skew: bool = False
    # A base key the genesis registry classes DISPOSABLE whose step-0 bytes
    # are non-finite (51ef: the MSA sparse-readiness EMA scalars are NaN
    # sentinels while the readiness gate is off) cannot ride a pack (the
    # joiner refuses non-finite trunk values); with this option it ships
    # as zeros, stamped ``base_disposable_zeroed=<n>`` in the relaxations
    # and named in the warnings. Operator-set, loud.
    zero_disposable_nonfinite: bool = False
    # The step-0 genesis export manifest (mesh/tracker/genesis_export.py)
    # when the base is --base-genesis-export: REQUIRED to accept a
    # genesis-sourced keys doc (its provenance is bound to the manifest's
    # stamped refs file, never self-declared), stamped into source_meta.
    genesis_manifest: Mapping | None = None
    genesis_manifest_sha256: str = ""
    # The export's stamped launch state registry entries ({key: {cls,...}},
    # state_registry_step0.json) -- the authority the base manifest's
    # immutable classification is REBOUND to (Review genesis0 r2 HIGH): a
    # key listed immutable must be registry-classed immutable-genesis.
    # None = the export carries no registry (refused unless
    # allow_unclassified_base, stamped).
    genesis_registry: Mapping | None = None
    # Tree handling. Default: the tracker tree lane sliced by its persisted
    # layout (Track B), resolved by resolve_tree_layout -- ``tree_layout``
    # is the RESOLVED layout and ``tree_layout_origin`` says where it came
    # from. ``tree_cadence`` ({plane: (every, fragments)}) is REQUIRED
    # whenever a tree lane exists: the coherence gate needs the horizon.
    tree_layout: Mapping[str, tuple[TreeLayoutEntry, ...]] | None = None
    tree_layout_origin: str = "none"
    tree_cadence: Mapping[str, tuple[int, int]] | None = None
    tree_fallback: Mapping[str, torch.Tensor] | None = None
    tree_fallback_origin: str = ""
    tree_from_base: bool = False
    # Expert rows the tracker has not installed (or no expert lane at all)
    # come from here, LOUDLY.
    expert_fallback: Mapping[str, jp.BankEntry] | None = None
    expert_fallback_origin: str = ""
    # Drill-only relaxations; every one is stamped into source_meta.
    allow_cursor_skew: bool = False
    allow_holes: bool = False
    cast_to_manifest: bool = False


@dataclass
class ExportResult:
    pack: jp.JoinPackV2
    meta: dict
    cut: dict


def _check_roots_line(
    roots_line: Mapping | None,
    *,
    run_id: str,
    lanes_present: Mapping[str, bool],
) -> dict[str, str]:
    """The newest roots line must describe THIS run and carry a non-empty
    root for every lane the checkpoint holds (a missing/empty root means
    the daemon never emitted for that lane -- not a cut)."""
    if roots_line is None:
        raise TrackerPackError(
            "no roots.jsonl line in the state dir; the cut identity needs "
            "the tracker's Level-2 roots (run one --once pass)"
        )
    line_run = str(roots_line.get("run", "") or "")
    if not line_run:
        raise TrackerPackError("roots.jsonl newest line carries no run id")
    if line_run != run_id:
        raise TrackerPackError(
            f"roots.jsonl run {line_run!r} != checkpoint run {run_id!r}"
        )
    roots = {str(k): str(v) for k, v in dict(roots_line.get("roots") or {}).items()}
    for lane, present in lanes_present.items():
        if present and not roots.get(lane):
            raise TrackerPackError(
                f"roots.jsonl newest line carries no {lane!r} root although "
                "the checkpoint holds that lane; checkpoint and roots line "
                "are not one cut"
            )
    return roots


def _check_tree_cut(
    tree: TreeLane,
    *,
    options: ExportOptions,
    roots_line: Mapping,
    roots: Mapping[str, str],
    relaxations: list[str],
) -> None:
    """Tree coherence, applied on EVERY policy whenever the lane exists:
    cursors at Track B's horizon (needs the cadence), equal to the roots
    line's cursors, and the recomputed tree root equal to the roots line."""
    planes = sorted({lane_key.split("|", 1)[0] for lane_key in tree.cursors})
    if options.tree_cadence is None:
        if not options.allow_cursor_skew:
            raise TrackerPackError(
                "no tree cadence supplied (--tree-snapshot / --tree-cadence): "
                "the tree cursors cannot be checked against the step "
                f"horizon for planes {planes[:6]}; --allow-cursor-skew is "
                "drills-only"
            )
        relaxations.append("tree_cursors_unverified")
    else:
        missing_cadence = [p for p in planes if p not in options.tree_cadence]
        if missing_cadence:
            raise TrackerPackError(f"tree cadence lacks planes {missing_cadence[:6]}")
        expected = tree_horizon(
            options.completed_step, {p: options.tree_cadence[p] for p in planes}
        )
        if set(expected) != set(tree.cursors):
            raise TrackerPackError(
                "tree cadence fragments disagree with the tracker's tree "
                f"lanes: cadence-derived {sorted(expected)[:6]} vs tracker "
                f"{sorted(tree.cursors)[:6]}"
            )
        tskew = {
            k: (tree.cursors[k], expected[k])
            for k in sorted(expected) if tree.cursors[k] != expected[k]
        }
        if tskew and not options.allow_cursor_skew:
            sample = ", ".join(
                f"{k}: cursor {c} vs horizon {h}" for k, (c, h) in list(tskew.items())[:6]
            )
            raise TrackerPackError(
                f"tree cut is NOT coherent with step {options.completed_step}: "
                f"{len(tskew)} lane(s) off the horizon [{sample}]; freeze the "
                "daemon at the step (MESH_TRACKER_HALT_STEP); "
                "--allow-cursor-skew is drills-only"
            )
        if tskew:
            relaxations.append(f"tree_cursor_skew_lanes={len(tskew)}")
    line_tree_cursors = {
        str(k): int(v)
        for k, v in dict((roots_line.get("tree") or {}).get("cursors") or {}).items()
    }
    if line_tree_cursors != dict(tree.cursors):
        raise TrackerPackError(
            "roots.jsonl's newest line was emitted at different tree "
            "cursors than the checkpoint holds; run one more --once pass "
            "so checkpoint and roots line coincide"
        )
    if roots.get("tree") != tree.root:
        raise TrackerPackError(
            "the tree root recomputed from the checkpoint references "
            f"({tree.root[:16]}..) != the roots line's ({str(roots.get('tree'))[:16]}..); "
            "checkpoint and roots line are not one cut"
        )


def build_tracker_pack(
    *,
    state: Mapping,
    checkpoint_path: Path,
    roots_line: Mapping | None,
    holes_ledger: set[tuple[str, str, str]] | None,
    shape: PackShape,
    base_trunk: TensorSource | None,
    options: ExportOptions,
) -> ExportResult:
    """Assemble the pack + its source_meta; every refusal is a
    TrackerPackError naming the axis."""
    run_id = str(state.get("run_id", ""))
    if run_id != options.run_id:
        raise TrackerPackError(
            f"tracker checkpoint run_id {run_id!r} != requested {options.run_id!r}"
        )
    if not run_id_matches_generation(run_id, options.generation):
        raise TrackerPackError(
            f"run id {run_id!r} does not belong to generation {options.generation!r}"
        )
    warnings: list[str] = []
    relaxations: list[str] = []

    # ---- holes: checkpoint list + DURABLE ledger + roots count -------------
    holes: set[tuple[str, str, str]] = {
        (str(lane), str(key), str(reason))
        for lane, key, reason in list(state.get("holes") or [])
    }
    holes |= set(holes_ledger or ())
    holes_total = len(holes)
    if roots_line is not None:
        holes_total = max(holes_total, int(roots_line.get("holes_total", 0) or 0))
    if holes_total and not options.allow_holes:
        sample = sorted(holes)[:3]
        raise TrackerPackError(
            f"tracker state carries {holes_total} permanent hole(s) (MISS / "
            f"expired-before-DATA; e.g. {sample}); a pack over a holed history "
            "is refused (--allow-holes stamps and overrides, drills only)"
        )
    if holes_total:
        relaxations.append(f"holes={holes_total}")

    csrda = read_csrda_lane(state)
    tree = read_tree_lane(state)
    geometry = shape.geometry
    expert = read_expert_lane(
        state, geometry=geometry, cut_step=int(options.completed_step)
    )
    roots = _check_roots_line(
        roots_line,
        run_id=run_id,
        lanes_present={"csrda": csrda is not None, "expert": expert is not None,
                       "tree": tree is not None},
    )
    assert roots_line is not None

    # ---- the csrda family (stamped keys doc) -- REQUIRED on every route ----
    keys_doc = options.csrda_keys
    if keys_doc is None:
        if not options.allow_unverified_csrda_keys:
            raise TrackerPackError(
                "no --csrda-keys supplied: the model's active csrda family "
                "must be a STAMPED document cut from a committed shard "
                "(tracker_refs_from_checkpoint.py --keys-out); "
                "--allow-unverified-csrda-keys is drills-only"
            )
        relaxations.append("csrda_keys_unverified")
    else:
        problems = []
        if keys_doc.generation != options.generation:
            problems.append(f"generation {keys_doc.generation!r} != {options.generation!r}")
        if keys_doc.run_id != run_id:
            problems.append(f"run {keys_doc.run_id!r} != {run_id!r}")
        if keys_doc.source == GENESIS_STEP0_SOURCE:
            # The family is launch-static: a step-0 genesis keys doc binds
            # it for the whole generation (its own step is 0 by contract)
            # -- but its provenance is never self-declared: it must be
            # BOUND to the export manifest (Review genesis0 r1 MEDIUM): the
            # doc's shard is the manifest-stamped refs file (blake2b), its
            # commit_cid the genesis cid, its identity the manifest's.
            if keys_doc.completed_step != 0:
                problems.append(
                    f"genesis-step0 keys doc at step {keys_doc.completed_step}"
                )
            manifest_doc = options.genesis_manifest
            if manifest_doc is None:
                raise TrackerPackError(
                    f"csrda keys document {keys_doc.origin} is genesis-sourced "
                    "but no step-0 export manifest was supplied (pass "
                    "--base-genesis-export DIR); genesis provenance is never "
                    "self-declared"
                )
            from mesh.tracker.genesis_export import GENESIS_STEP0_CID, REFS_NAME

            refs_stamp = dict((manifest_doc.get("files") or {}).get(REFS_NAME) or {})
            if keys_doc.shard_name != REFS_NAME or keys_doc.shard_blake2b != str(
                refs_stamp.get("blake2b", "")
            ):
                problems.append("keys doc shard is not the manifest-stamped refs file")
            if keys_doc.commit_cid != GENESIS_STEP0_CID:
                problems.append(f"keys doc commit_cid {keys_doc.commit_cid!r}")
            for field_name in ("generation", "run_id", "layout_id"):
                if str(getattr(keys_doc, field_name)) != str(manifest_doc.get(field_name, "")):
                    problems.append(f"keys doc {field_name} != the export manifest's")
        elif keys_doc.completed_step != int(options.completed_step):
            problems.append(f"step {keys_doc.completed_step} != {options.completed_step}")
        if keys_doc.layout_id and keys_doc.layout_id != shape.layout_id:
            problems.append(f"layout {keys_doc.layout_id!r} != {shape.layout_id!r}")
        if problems:
            raise TrackerPackError(
                f"csrda keys document {keys_doc.origin} was cut from another "
                "cut than this export: " + "; ".join(problems)
            )

    # ---- csrda lane (REQUIRED) --------------------------------------------
    coverage: dict[str, str] = {}
    trunk: dict[str, torch.Tensor] = {}
    casts: dict[str, str] = {}
    csrda_cursors: dict[int, int] | None = None
    assignment_revision = int(options.assignment_revision)
    csrda_keys_digest = "" if keys_doc is None else names_digest(keys_doc.keys)
    csrda_refs_digest = ""
    csrda_fallback_keys: list[str] = []
    if csrda is None:
        if not options.allow_no_csrda:
            raise TrackerPackError(
                "the tracker checkpoint carries NO csrda lane: the consensus "
                "trunk cannot be materialized, and copying csrda-family keys "
                "from a base trunk would ship one box's bytes as consensus. "
                "--allow-no-csrda (drills only) stamps and overrides"
            )
        relaxations.append("no_csrda_lane")
        if keys_doc is not None:
            csrda_fallback_keys = sorted(keys_doc.keys)
        warnings.append(
            "NO CSRDA LANE: every csrda-family key rides the BASE TRUNK as "
            "class csrda-fallback -- the trunk is NOT tracker-consensus"
        )
    else:
        if csrda.generation and csrda.generation != options.generation:
            raise TrackerPackError(
                f"csrda lane generation {csrda.generation!r} != "
                f"{options.generation!r}"
            )
        fragments = options.outer_fragments or len(csrda.cursors)
        if set(csrda.cursors) != set(range(fragments)):
            raise TrackerPackError(
                f"csrda cursors name fragments {sorted(csrda.cursors)[:6]}..., "
                f"expected exactly range({fragments}) (MESH_PX_OUTER_FRAGMENTS)"
            )
        horizon = csrda_horizon(
            options.completed_step, fragments=fragments, every=options.outer_every
        )
        skew = {
            fid: (csrda.cursors[fid], horizon[fid])
            for fid in range(fragments)
            if csrda.cursors[fid] != horizon[fid]
        }
        if skew and not options.allow_cursor_skew:
            sample = ", ".join(
                f"f{fid}: cursor {cur} vs horizon {hor}"
                for fid, (cur, hor) in list(skew.items())[:6]
            )
            raise TrackerPackError(
                f"csrda cut is NOT coherent with step {options.completed_step} "
                f"(every={options.outer_every}, fragments={fragments}): "
                f"{len(skew)} fragment(s) off the drain horizon [{sample}]. "
                "Freeze the daemon at the step (MESH_TRACKER_HALT_STEP) and "
                "let every cursor settle there; --allow-cursor-skew is drills-only"
            )
        if skew:
            relaxations.append(f"cursor_skew_fragments={len(skew)}")
        line_cursors = {
            int(k): int(v)
            for k, v in dict((roots_line.get("csrda") or {}).get("cursors") or {}).items()
        }
        if line_cursors != dict(csrda.cursors):
            raise TrackerPackError(
                "roots.jsonl's newest line was emitted at different csrda "
                "cursors than the checkpoint holds (the daemon kept ingesting "
                "between the two); run one more --once pass so checkpoint and "
                "roots line coincide"
            )
        if csrda.assignment_revision != assignment_revision:
            raise TrackerPackError(
                f"tracker csrda assignment_revision {csrda.assignment_revision} "
                f"!= the assignment revision the pack binds ({assignment_revision}); "
                "the tracker has not ingested the assignment cut (or the "
                "supplied revision is stale)"
            )
        if keys_doc is not None:
            tracker_keys = frozenset(csrda.references)
            if tracker_keys != keys_doc.keys:
                raise TrackerPackError(
                    "tracker csrda key set != the model's csrda family "
                    f"({keys_doc.origin}): tracker-only "
                    f"{sorted(tracker_keys - keys_doc.keys)[:4]}, model-only "
                    f"{sorted(keys_doc.keys - tracker_keys)[:4]} "
                    f"({len(tracker_keys)} vs {len(keys_doc.keys)} keys)"
                )
        # ONE cut: the csrda root recomputed from the checkpoint tensors
        # must be the roots line's root.
        recomputed = recompute_csrda_root(state, sensitive_names=options.sensitive_names)
        if recomputed != roots.get("csrda"):
            raise TrackerPackError(
                "the csrda root recomputed from the checkpoint references/"
                f"momentum ({recomputed[:16]}..) != the roots line's "
                f"({str(roots.get('csrda'))[:16]}..); checkpoint and roots "
                "line are not one cut"
            )
        # A TRACKER-sourced keys document (Track D r3, commit-free cut) is
        # bound by CONTENT: its csrda_root must be the root recomputed
        # from THIS checkpoint -- a document cut from another tracker cut
        # (earlier/later state, another state dir) refuses.
        if keys_doc is not None and keys_doc.source == "tracker":
            if keys_doc.csrda_root != recomputed:
                raise TrackerPackError(
                    f"tracker-sourced csrda keys document {keys_doc.origin} was cut "
                    f"from another tracker cut: its csrda_root {keys_doc.csrda_root[:16]}.. "
                    f"!= the root recomputed from this checkpoint {recomputed[:16]}.."
                )
            # Review r4 #4: the shard field must name THIS checkpoint file and
            # its digest (the document was cut from the very state being
            # exported), and the family is layout-bound (the empty-layout
            # bypass above is refused for tracker documents at load time).
            ckpt_digest = blake2b_file(checkpoint_path)
            if keys_doc.shard_name != checkpoint_path.name or keys_doc.shard_blake2b != ckpt_digest:
                raise TrackerPackError(
                    f"tracker-sourced csrda keys document {keys_doc.origin} names "
                    f"{keys_doc.shard_name}@{keys_doc.shard_blake2b[:16]}.., not the exported "
                    f"checkpoint {checkpoint_path.name}@{ckpt_digest[:16]}.. (cut from another state)"
                )
            if keys_doc.layout_id != shape.layout_id:
                raise TrackerPackError(
                    f"tracker-sourced csrda keys document {keys_doc.origin} layout "
                    f"{keys_doc.layout_id!r} != the model layout {shape.layout_id!r}"
                )
            warnings.append(
                "CSRDA FAMILY SELF-ATTESTED by the tracker (keys document cut "
                "from the tracker's own references at the cut, no owner shard)"
            )
        csrda_cursors = dict(csrda.cursors)
        csrda_refs_digest = tensors_digest(csrda.references)
        for name, tensor in csrda.references.items():
            trunk[name] = tensor
            coverage[name] = CLASS_CSRDA

    # ---- tree lane ---------------------------------------------------------
    tree_source = "none"
    tree_cursors: dict[str, int] | None = None
    tree_refs_fp32: dict[str, torch.Tensor] = {}
    layout_digest_hex = ""
    tree_layout_origin = options.tree_layout_origin
    tree_fallback_tensors: dict[str, torch.Tensor] = {}
    if tree is not None:
        if tree.generation and tree.generation != options.generation:
            raise TrackerPackError(
                f"tree lane generation {tree.generation!r} != {options.generation!r}"
            )
        # Coherence on EVERY policy whenever the lane exists.
        _check_tree_cut(
            tree, options=options, roots_line=roots_line, roots=roots,
            relaxations=relaxations,
        )
        tree_cursors = dict(tree.cursors)
    if options.tree_layout is not None:
        if tree is None:
            raise TrackerPackError(
                "a tree layout was supplied/resolved but the tracker "
                "checkpoint carries no tree applier state; use "
                "--tree-fallback (loud) or --tree-from-base (loud)"
            )
        tree_refs_fp32 = tree_refs_from_lane(tree, options.tree_layout)
        tensors, tree_casts = tree_trunk_from_lane(tree, options.tree_layout)
        for name, tensor in tensors.items():
            if name in trunk:
                raise TrackerPackError(
                    f"tree layout names {name!r}, which the csrda lane already owns"
                )
            trunk[name] = tensor
            coverage[name] = CLASS_TREE
        casts.update(tree_casts)
        tree_source = "tracker-lane"
        layout_digest_hex = layout_digest(options.tree_layout)
        if tree_layout_origin.startswith("override!="):
            relaxations.append("tree_layout_override_mismatch")
            warnings.append(
                "TREE LAYOUT OVERRIDE DIFFERS FROM THE TRACKER'S PERSISTED "
                f"LAYOUT ({tree_layout_origin}): wire order / model dtypes "
                "are the operator's claim, not the tree lane's record"
            )
    elif options.tree_fallback is not None:
        for name, tensor in options.tree_fallback.items():
            if name in trunk:
                raise TrackerPackError(
                    f"tree fallback names {name!r}, which the csrda lane already owns"
                )
            trunk[name] = tensor.detach().contiguous().clone()
            coverage[name] = CLASS_TREE_FALLBACK
            tree_fallback_tensors[name] = trunk[name]
        tree_source = f"fallback-snapshot:{options.tree_fallback_origin}"
        warnings.append(
            f"TREE FAMILIES FROM A FALLBACK SNAPSHOT ({options.tree_fallback_origin}), "
            "not from the tracker tree lane: tree refs are NOT tracker-consensus"
        )
    elif options.tree_from_base:
        tree_source = "base-trunk"
        warnings.append(
            "TREE FAMILIES TAKEN FROM THE BASE TRUNK (--tree-from-base): tree "
            "refs are whatever the base trunk held, NOT tracker-consensus"
        )
    elif tree is not None:
        raise TrackerPackError(
            "the tracker checkpoint carries a tree lane but NO layout could "
            "be resolved (appliers.tree.layout absent, no "
            f"<state-dir>/{TREE_LAYOUT_NAME}, no --tree-layout override): a "
            "pre-Track-B checkpoint cannot map (plane, fragment) references "
            "to model keys. Re-run the daemon on the Track B tree genesis, "
            "pass --tree-layout, or declare --tree-fallback / "
            "--tree-from-base explicitly"
        )
    else:
        raise TrackerPackError(
            "no tree lane in the tracker checkpoint and no tree policy "
            "declared: pass --tree-fallback PATH (loud) or --tree-from-base "
            "(loud). Silent tree coverage from a stale base trunk is refused"
        )

    # ---- base trunk: the model's non-routed key universe -------------------
    base_tensors: dict[str, torch.Tensor] = {}
    base_stats = {"immutable": 0, "buffers": 0, "unlisted": 0}
    base_disposable_zeroed: list[str] = []
    if base_trunk is None:
        manifest_keys = set(trunk)
        base_origin = "none (manifest = lane keys only)"
        if csrda_fallback_keys:
            raise TrackerPackError(
                "--allow-no-csrda needs a base trunk to source the csrda "
                "family from"
            )
        warnings.append(
            "NO BASE TRUNK: the pack manifest is exactly the lane-covered keys; "
            "the joiner's model must have no other non-routed keys (immutable "
            "genesis params / buffers would make the trunk manifest mismatch)"
        )
    else:
        base_origin = base_trunk.origin
        manifest_keys = set(base_trunk.tensors)
        lane_only = sorted(set(trunk) - manifest_keys)
        if lane_only:
            raise TrackerPackError(
                f"{len(lane_only)} lane-covered key(s) are absent from the "
                f"base trunk manifest (first: {lane_only[:4]}); the lane and "
                "the model disagree on parameter names"
            )
        # csrda family without a lane: the STAMPED family's keys, from the
        # base trunk, as their own loud class (never silently "base").
        missing_family = [k for k in csrda_fallback_keys if k not in base_trunk.tensors]
        if missing_family:
            raise TrackerPackError(
                f"csrda family keys absent from the base trunk: {missing_family[:4]}"
            )
        for name in csrda_fallback_keys:
            if name in trunk:
                continue
            trunk[name] = base_trunk.tensors[name].detach().contiguous().clone()
            coverage[name] = CLASS_CSRDA_FALLBACK
        base_keys = sorted(manifest_keys - set(trunk))
        manifest = options.base_manifest
        if base_keys and manifest is None:
            if not options.allow_unclassified_base:
                raise TrackerPackError(
                    f"{len(base_keys)} base-trunk key(s) (first: {base_keys[:4]}) "
                    "have no base manifest: nothing proves they are immutable-"
                    "genesis or current. Pass --base-manifest (built by "
                    "scripts/tracker_base_manifest.py); --allow-unclassified-base "
                    "is drills-only"
                )
            relaxations.append(f"unclassified_base_keys={len(base_keys)}")
            warnings.append(
                f"{len(base_keys)} BASE KEY(S) SHIPPED UNCLASSIFIED from "
                f"{base_origin}: neither proven immutable nor current"
            )
        if manifest is not None and manifest.generation != options.generation:
            raise TrackerPackError(
                f"base manifest is for generation {manifest.generation!r}, "
                f"the pack is {options.generation!r}; a manifest binds ONE "
                "generation's genesis"
            )
        if manifest is not None and str(manifest.source.get("run_id")) != run_id:
            raise TrackerPackError(
                f"base manifest was cut from run {manifest.source.get('run_id')!r}, "
                f"the pack is {run_id!r}"
            )
        if manifest is not None and options.genesis_manifest is not None:
            # REBIND the base manifest to THIS export (Review genesis0 r2
            # HIGH): it must have been cut from the genesis export whose
            # manifest sha256 it stamps, and every key it lists immutable
            # must be registry-classed immutable-genesis in the export's
            # stamped registry -- a changing buffer moved into the
            # immutable list would otherwise ship stale G0 bytes without
            # the skew stamp.
            src = manifest.source
            if str(src.get("origin", "")) != GENESIS_STEP0_SOURCE:
                raise TrackerPackError(
                    f"base manifest {manifest.origin} was not cut from a "
                    "genesis export (source.origin != genesis-step0) but the "
                    "base is --base-genesis-export"
                )
            if str(src.get("genesis_manifest_sha256", "")) != options.genesis_manifest_sha256:
                raise TrackerPackError(
                    f"base manifest {manifest.origin} stamps genesis manifest "
                    f"sha256 {str(src.get('genesis_manifest_sha256', ''))[:16]}.. "
                    f"!= this export's {options.genesis_manifest_sha256[:16]}..; "
                    "re-cut it with --genesis-export against THIS export"
                )
            registry = options.genesis_registry
            if registry is None:
                if not options.allow_unclassified_base:
                    raise TrackerPackError(
                        "the genesis export carries no stamped state registry, "
                        "so the base manifest's immutable classification cannot "
                        "be rebound; --allow-unclassified-base is drills-only"
                    )
                relaxations.append(f"immutable_unregistered={len(manifest.immutable)}")
                warnings.append(
                    f"{len(manifest.immutable)} IMMUTABLE KEY(S) NOT REBOUND to a "
                    "registry: the classification is the operator's word"
                )
            else:
                misclassified = sorted(
                    key for key in manifest.immutable
                    if str(dict(registry.get(key) or {}).get("cls", "")) != "immutable-genesis"
                )
                if misclassified:
                    raise TrackerPackError(
                        f"base manifest lists {len(misclassified)} key(s) as "
                        "immutable that the export's registry does not class "
                        f"immutable-genesis (first: {misclassified[:4]}); a "
                        "training buffer would ship stale step-0 bytes"
                    )
        same_gen = base_trunk.generation == options.generation
        same_step = base_trunk.completed_step == int(options.completed_step)
        for name in base_keys:
            tensor = base_trunk.tensors[name].detach().contiguous().clone()
            if manifest is not None:
                if name in manifest.immutable:
                    base_stats["immutable"] += 1
                    want = manifest.digests.get(name)
                    if want is None:
                        raise TrackerPackError(
                            f"base manifest lists {name!r} as immutable but carries "
                            "no digest for it; an immutable key must be bound"
                        )
                    have = tensor_digest(tensor)
                    if have != want:
                        raise TrackerPackError(
                            f"immutable-genesis key {name!r} from {base_origin} "
                            f"does not reproduce the manifest digest "
                            f"({have[:12]} != {want[:12]}); the base source is "
                            "not this generation's genesis"
                        )
                else:
                    base_stats["buffers" if name in manifest.buffers else "unlisted"] += 1
                    if not base_trunk.generation or not same_gen:
                        raise TrackerPackError(
                            f"non-immutable base key {name!r} needs a base source "
                            f"from generation {options.generation!r}; "
                            f"{base_origin} is "
                            f"{base_trunk.generation or 'of unknown generation'}"
                        )
                    if not same_step:
                        if not options.allow_base_step_skew:
                            raise TrackerPackError(
                                f"non-immutable base key {name!r} needs a base "
                                f"source at step {options.completed_step}; "
                                f"{base_origin} is at step "
                                f"{base_trunk.completed_step}; "
                                "--allow-base-step-skew is drills-only"
                            )
            if (
                options.zero_disposable_nonfinite
                and manifest is not None
                and name not in manifest.immutable
                and tensor.is_floating_point()
                and not bool(torch.isfinite(tensor).all())
            ):
                registry = options.genesis_registry if options.genesis_manifest is not None else None
                cls = str(dict((registry or {}).get(name) or {}).get("cls", ""))
                if cls != "disposable":
                    raise TrackerPackError(
                        f"base key {name!r} holds non-finite step-0 bytes and the genesis "
                        f"registry classes it {cls or 'unclassified'!r}, not disposable: "
                        "--zero-disposable-nonfinite covers ONLY registry-classed disposable keys"
                    )
                tensor = torch.zeros_like(tensor)
                base_disposable_zeroed.append(name)
            trunk[name] = tensor
            coverage[name] = CLASS_BASE
            base_tensors[name] = tensor
        if manifest is not None and base_keys and not same_step and any(
            coverage[n] == CLASS_BASE and n not in manifest.immutable for n in base_keys
        ):
            relaxations.append(
                f"base_step_skew={base_trunk.completed_step}->{options.completed_step}"
            )
        if base_disposable_zeroed:
            base_stats["disposable_zeroed"] = len(base_disposable_zeroed)
            relaxations.append(f"base_disposable_zeroed={len(base_disposable_zeroed)}")
            warnings.append(
                f"{len(base_disposable_zeroed)} DISPOSABLE base key(s) held non-finite "
                "step-0 bytes and ship as ZEROS (--zero-disposable-nonfinite): "
                + ", ".join(base_disposable_zeroed[:8])
                + (" ..." if len(base_disposable_zeroed) > 8 else "")
            )
        # Shape/dtype must agree with what the model declares (the joiner
        # requires EXACT manifest equality, and load_state_dict would cast).
        for name in sorted(set(trunk) & manifest_keys):
            if coverage[name] in (CLASS_BASE, CLASS_CSRDA_FALLBACK):
                continue
            want = base_trunk.tensors[name]
            have = trunk[name]
            if tuple(have.shape) != tuple(want.shape):
                raise TrackerPackError(
                    f"{coverage[name]} key {name!r} shape {tuple(have.shape)} != "
                    f"model manifest {tuple(want.shape)}"
                )
            if have.dtype != want.dtype:
                if not options.cast_to_manifest:
                    raise TrackerPackError(
                        f"{coverage[name]} key {name!r} dtype {have.dtype} != "
                        f"model manifest {want.dtype}; the pack must ship the "
                        "live ABI dtype (a tracker running MESH_TRACKER_REF_UPCAST "
                        "cannot feed joiners bitwise). --cast-to-manifest is "
                        "drills-only and is stamped"
                    )
                casts[name] = f"{have.dtype}->{want.dtype}"
                trunk[name] = have.to(want.dtype).contiguous()
    if casts and any(coverage.get(n) == CLASS_CSRDA for n in casts):
        relaxations.append(
            f"csrda_casts={sum(1 for n in casts if coverage.get(n) == CLASS_CSRDA)}"
        )
    for name in list(trunk):
        if jp.classify_model_key(name) is not None:
            raise TrackerPackError(
                f"trunk source carries routed expert key {name!r}; routed "
                "experts ride the bank, never the trunk"
            )
    manifest_out = jp.trunk_manifest_of(trunk)
    jp.verify_trunk(trunk, manifest_out, require_finite=True)
    jp.verify_tree_refs_fp32(tree_refs_fp32, trunk, source=jp.TRACKER_SOURCE)

    # ---- expert bank -------------------------------------------------------
    bank: dict[str, jp.BankEntry] = {}
    expert_source = "tracker-lane"
    fallback_rows = 0
    if expert is not None:
        if expert.generation and expert.generation != options.generation:
            raise TrackerPackError(
                f"expert lane generation {expert.generation!r} != {options.generation!r}"
            )
        if expert.run_id and expert.run_id != run_id:
            raise TrackerPackError(
                f"expert lane run_id {expert.run_id!r} != {run_id!r}"
            )
        bank.update(expert.entries)
        # ONE cut: expert.missing REQUIRED and equal; expert root recomputed.
        line_expert = roots_line.get("expert")
        if not isinstance(line_expert, Mapping) or line_expert.get("missing") is None:
            raise TrackerPackError(
                "roots.jsonl newest line carries no expert.missing count "
                "although the checkpoint holds an expert lane"
            )
        ckpt_missing = len(expert.expected_keys) - len(expert.entries)
        if int(line_expert["missing"]) != ckpt_missing:
            raise TrackerPackError(
                f"roots.jsonl expert.missing={int(line_expert['missing'])} != the "
                f"checkpoint's {ckpt_missing} uninstalled experts; checkpoint "
                "and roots line are not one cut"
            )
        if roots.get("expert") != expert.root:
            raise TrackerPackError(
                "the expert root recomputed from the checkpoint bank "
                f"({expert.root[:16]}..) != the roots line's "
                f"({str(roots.get('expert'))[:16]}..); checkpoint and roots "
                "line are not one cut"
            )
    missing_rows = [k for k in geometry.wire_keys() if k not in bank]
    if missing_rows:
        if options.expert_fallback is None:
            head = "no expert lane in the tracker checkpoint" if expert is None else (
                f"tracker expert bank is incomplete ({len(missing_rows)} of "
                f"{len(geometry.wire_keys())} rows uninstalled)"
            )
            raise TrackerPackError(
                f"{head}; pass --expert-fallback PATH (a wave pack) to fill the "
                "rows LOUDLY, or wait for the expert lane to complete"
            )
        for key in missing_rows:
            entry = options.expert_fallback.get(key)
            if entry is None:
                raise TrackerPackError(
                    f"expert fallback {options.expert_fallback_origin} lacks row {key}"
                )
            bank[key] = entry
        fallback_rows = len(missing_rows)
        expert_source = (
            f"fallback-pack:{options.expert_fallback_origin}"
            if expert is None
            else f"tracker-lane+fallback:{options.expert_fallback_origin}"
        )
        warnings.append(
            f"{fallback_rows} EXPERT ROW(S) FROM FALLBACK {options.expert_fallback_origin}: "
            "those banks are NOT tracker-consensus (versions may lag; the "
            "owner's next patch re-roots them via the repair keyframe dance)"
        )
    jp.verify_bank_complete(bank, geometry)
    for key, entry in bank.items():
        jp.decode_bank_entry(key, entry, geometry)
    bank_root = jp.bank_root_of(bank)

    # ---- cut identity ------------------------------------------------------
    base_digest = tensors_digest({**base_tensors, **tree_fallback_tensors})
    cut = tracker_cut_payload(
        generation=options.generation,
        run_id=run_id,
        completed_step=options.completed_step,
        assignment_revision=assignment_revision,
        assignment_digest=options.assignment_digest,
        layout_id=shape.layout_id,
        geometry=geometry.to_payload(),
        roots=roots,
        csrda_cursors=csrda_cursors,
        csrda_refs_digest=csrda_refs_digest,
        csrda_keys_digest=csrda_keys_digest,
        bank_root=bank_root,
        tree_cursors=tree_cursors,
        layout_digest_hex=layout_digest_hex,
        base_digest=base_digest,
        tree_refs_digest=tensors_digest(tree_refs_fp32),
    )
    commit_cid, final_cid = tracker_cut_cids(cut)

    class_counts: dict[str, int] = {}
    class_bytes: dict[str, int] = {}
    class_keys: dict[str, list[str]] = {}
    for name, cls in coverage.items():
        class_counts[cls] = class_counts.get(cls, 0) + 1
        tensor = trunk[name]
        class_bytes[cls] = class_bytes.get(cls, 0) + int(
            tensor.numel() * tensor.element_size()
        )
        class_keys.setdefault(cls, []).append(name)
    class_key_digests = {cls: names_digest(keys) for cls, keys in class_keys.items()}
    nonlane = [n for n, c in coverage.items() if c not in (CLASS_CSRDA, CLASS_TREE)]
    meta = {
        "schema": META_SCHEMA,
        "source": jp.TRACKER_SOURCE,
        "cut": cut,
        "roots_ts": roots_line.get("ts"),
        "checkpoint": {
            "name": checkpoint_path.name,
            "blake2b": blake2b_file(checkpoint_path),
            "counters_sample": {
                k: int(v)
                for k, v in sorted(dict(state.get("counters") or {}).items())
                if k in (
                    "csrda.applied", "csrda.idempotent", "expert.applied",
                    "tree.applied", "alarms", "restarts", "checkpoint.saved",
                )
            },
        },
        "holes_total": int(holes_total),
        "csrda": None if csrda is None else {
            "keys": len(csrda.references),
            "keys_verified": keys_doc is not None,
            "keys_doc": None if keys_doc is None else {
                "origin": keys_doc.origin, "commit_cid": keys_doc.commit_cid,
                "shard": keys_doc.shard_name, "shard_blake2b": keys_doc.shard_blake2b,
                "source": keys_doc.source,
            },
            "anchor_max": max(csrda.anchors.values(), default=0),
            "cursor_min": min(csrda.cursors.values()),
            "cursor_max": max(csrda.cursors.values()),
            "outer_every": int(options.outer_every),
            "fragments": len(csrda.cursors),
            "momentum_shipped": False,
            "root_recomputed": True,
        },
        "tree": {
            "source": tree_source,
            "layout_origin": tree_layout_origin if tree_source == "tracker-lane" else "n/a",
            "cast_rule": "ref_fp32.to(model_dtype)" if tree_source == "tracker-lane" else "n/a",
            "refs_fp32_keys": len(tree_refs_fp32),
            "cursors_verified": bool(tree is not None and options.tree_cadence is not None),
            "root_recomputed": tree is not None,
            "cursors": tree_cursors,
        },
        "expert": {
            "source": expert_source,
            "rows": len(bank),
            "fallback_rows": fallback_rows,
            "tracker_installed": 0 if expert is None else len(expert.entries),
            "root_recomputed": expert is not None,
        },
        "coverage": {
            "classes": class_counts,
            "bytes": class_bytes,
            "class_key_digests": class_key_digests,
            "nonlane_keys_digest": names_digest(nonlane),
            "base_trunk": base_origin,
            "base_generation": None if base_trunk is None else base_trunk.generation,
            "base_step": None if base_trunk is None else base_trunk.completed_step,
            "base_manifest": (
                None if options.base_manifest is None else {
                    "origin": options.base_manifest.origin,
                    "source": dict(options.base_manifest.source),
                }
            ),
            "genesis_export": (
                None if options.genesis_manifest is None else {
                    "generation": str(options.genesis_manifest.get("generation", "")),
                    "run_id": str(options.genesis_manifest.get("run_id", "")),
                    "seed": options.genesis_manifest.get("seed"),
                    "manifest_sha256": options.genesis_manifest_sha256,
                    "trunk_digest": str(
                        (options.genesis_manifest.get("trunk") or {}).get("digest", "")
                    ),
                }
            ),
            "base_classes": base_stats,
            "shape_origin": shape.origin,
            "casts": len(casts),
            "cast_sample": dict(sorted(casts.items())[:6]),
        },
        "relaxations": relaxations,
        "warnings": warnings,
    }
    provenance = jp.PackProvenance(
        run_id=run_id,
        generation=options.generation,
        completed_step=int(options.completed_step),
        commit_cid=commit_cid,
        final_cid=final_cid,
        assignment_digest=options.assignment_digest,
        assignment_revision=assignment_revision,
        node_span=shape.node_span,
        layout_id=shape.layout_id,
        owner_modulus=shape.owner_modulus,
        owner_roster=shape.owner_roster,
        trunk_node=jp.TRACKER_TRUNK_NODE,
        nodes=(jp.TRACKER_TRUNK_NODE,),
        trunk_source=checkpoint_path.name,
        trunk_source_blake2b=meta["checkpoint"]["blake2b"],
        verified_shard_digest=True,
        source=jp.TRACKER_SOURCE,
        source_meta=json.dumps(meta, sort_keys=True, separators=(",", ":")),
        adapter_scaling=_shape_adapter_scaling(shape),
    )
    pack = jp.JoinPackV2(
        provenance=provenance,
        geometry=geometry,
        trunk=trunk,
        trunk_manifest=manifest_out,
        bank=bank,
        bank_root=bank_root,
        tree_refs_fp32=tree_refs_fp32,
    )
    return ExportResult(pack=pack, meta=meta, cut=cut)


# ---------------------------------------------------------------------------
# Publication: pack -> FLEET_LATEST-equivalent -> JOIN_LATEST (that order)
# ---------------------------------------------------------------------------


def _atomic_json(path: Path, payload: Mapping) -> None:
    tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    tmp.write_text(json.dumps(dict(payload), sort_keys=True, indent=1))
    with open(tmp, "r+") as handle:
        os.fsync(handle.fileno())
    tmp.replace(path)
    directory_fd = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(directory_fd)
    finally:
        os.close(directory_fd)


def tracker_latest_record(
    pack: jp.JoinPackV2, meta: Mapping, *, file: str, sha256: str, size: int,
    content: str,
) -> dict:
    """The FLEET_LATEST-equivalent the currentness gate reads: every field
    ``validate_currentness`` compares, plus ``source`` so the gate can never
    confuse it with a wave commit record, plus the pack's identity (content
    digest, file, sha256, bytes) which the gate binds to the loaded object."""
    provenance = pack.provenance
    return {
        "schema_version": 1,
        "source": jp.TRACKER_SOURCE,
        "run_id": provenance.run_id,
        "generation": provenance.generation,
        "completed_step": int(provenance.completed_step),
        "commit_cid": provenance.commit_cid,
        "final_cid": provenance.final_cid,
        "layout_id": provenance.layout_id,
        "assignment_digest": provenance.assignment_digest,
        "assignment_revision": int(provenance.assignment_revision),
        "content_digest": content,
        "file": file,
        "sha256": sha256,
        "bytes": int(size),
        "tracker": {
            "cut": dict(meta["cut"]),
            "checkpoint_blake2b": meta["checkpoint"]["blake2b"],
            "roots_ts": meta.get("roots_ts"),
            "tree_source": meta["tree"]["source"],
            "expert_source": meta["expert"]["source"],
            "relaxations": list(meta.get("relaxations", ())),
            "warnings": list(meta.get("warnings", ())),
        },
    }


def publish_pack(
    result: ExportResult, out_dir: str | Path
) -> tuple[Path, dict, dict]:
    """Write pack (content-addressed, idempotent) then the two pointers.

    Returns (pack_path, join_latest, fleet_latest)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pack = result.pack
    payload = jp.pack_to_payload(pack)
    content = str(payload["content_digest"])
    pack_name = jp.pack_file_name(pack.provenance, content)
    pack_path = out_dir / pack_name
    if pack_path.exists():
        existing = jp.load_and_validate(
            pack_path, verify_payloads=False, accept_tracker=True
        )
        if existing.content_digest != content:
            raise TrackerPackError(
                f"{pack_path} exists with DIFFERENT content under a "
                "content-addressed name; refusing to overwrite"
            )
        file_sha = sha256_file(pack_path)
    else:
        file_sha = jp.save_payload_atomic(payload, pack_path)
    size = pack_path.stat().st_size
    fleet_latest = tracker_latest_record(
        pack, result.meta, file=pack_name, sha256=file_sha, size=size, content=content
    )
    join_latest = {
        "schema": jp.PACK_SCHEMA,
        "source": jp.TRACKER_SOURCE,
        "completed_step": int(pack.provenance.completed_step),
        "run_id": pack.provenance.run_id,
        "generation": pack.provenance.generation,
        "commit_cid": pack.provenance.commit_cid,
        "final_cid": pack.provenance.final_cid,
        "assignment_digest": pack.provenance.assignment_digest,
        "assignment_revision": int(pack.provenance.assignment_revision),
        "layout_id": pack.provenance.layout_id,
        "verified_shard_digest": bool(pack.provenance.verified_shard_digest),
        "file": pack_name,
        "sha256": file_sha,
        "bytes": size,
        "content_digest": content,
        "bank_root": pack.bank_root,
        "tracker": fleet_latest["tracker"],
    }
    # Same order as joinpack_refresh.sh: bytes, then the record the gate
    # reads, then the joiner's entry pointer LAST.
    _atomic_json(out_dir / TRACKER_LATEST_NAME, fleet_latest)
    _atomic_json(out_dir / JOIN_LATEST_NAME, join_latest)
    return pack_path, join_latest, fleet_latest
