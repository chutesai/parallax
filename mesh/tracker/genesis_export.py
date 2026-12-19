"""STEP-0 GENESIS EXPORT for the tracker (ops/a0/PHASE_C_RUNBOOK.md §5).

Why this exists
---------------
The tracker was seeded only at S0 = the first committed wave save, so no
join pack could exist before it. But every lane's step-0 state is KNOWN on
every box at launch, before step 1 -- the wire-free genesis: the model is
seeded deterministically from the run seed (c_sweep ``torch.manual_seed``
at construction, every box identical), the outer csrda references are
clones of those params at ``OuterBackboneSync`` construction with zero
fp32 momentum (px/outer_backbone.py:184-195), every tree plane's fp32
references are clones of its params at construction (px/tree_plane.py:
157-160) with round/applied watermarks 0, and the expert bank is the
CPU-pinned seed pack at version 0 on EVERY box -- owners included
(federated_relora.py ``_genesis_cpu_factors`` / ``reset_rows``; c_sweep
"cold_start_code_sync=SKIPPED (seed pack is genesis)"; the "same seed,
same quantiser" identity that ``_export_offnode_code_banks`` documents as
true before step 1, and that the launch PXCODEBANK digest + the
``expert_state_manifest`` all_gather gate PROVE fleet-wide before the
first step). So ONE designated owner's rank 0 can write the whole
universe -- all blocks, not just its off-node rows -- at step 0.

What is written (``export_step0`` -> ``<dir>/``)
------------------------------------------------
  GENESIS_STEP0.json        the STAMP: schema/kind/origin=genesis-step0,
                            generation, run_id, completed_step=0, seed,
                            layout_id, node/box, ranks_verified, membership
                            epoch, assignment genesis/0, per-lane identity
                            (csrda every/fragments/sensitive set/ref dtype
                            census/refs digest; tree planes' cadence +
                            genesis cursors; expert geometry/bank root;
                            trunk digest) and sha256+bytes+blake2b of EVERY
                            file below. Written LAST (tmp+rename): a dir
                            without it is an incomplete export and every
                            loader refuses it.
  refs_step0.pt             {name: tensor} csrda refs at the LIVE dtype --
                            scripts/tracker_refs_from_checkpoint.py's format
  momentum_step0.pt         {name: fp32 zeros} -- the momentum-start law
                            (the applier starts at zero; the file exists so
                            the S0-style tools work unchanged)
  csrda_keys_step0.json     the stamped csrda keys document
                            (pack_export.CsrdaKeysDoc, source=genesis-step0)
  banks_step0.pt            mesh/tracker/bank_snapshot.py schema-3 snapshot,
                            FULL universe, every row version 0 with the
                            synthesized checksum, sources[*].origin =
                            genesis-step0, committed=false (no record exists)
  tree_step0.pt             scripts/tracker_tree_from_checkpoint.py schema-1
                            snapshot at step 0 (origin genesis-step0)
  tree_layout_step0.json    the pack-exporter layout document
  trunk_step0.pt            {name: tensor} EVERY non-routed model key (the
                            wave pack's trunk universe) -- the base bytes a
                            pre-first-wave pack export ships
  shape_step0.json          pack_export.load_pack_shape JSON
  state_registry_step0.json (optional) the launch-time state registry's
                            per-key partition -- an AUTHORING AID for the
                            base manifest's immutable list, report-only

Self-checks (fail-closed; a failing check writes NO manifest): every csrda
reference is bitwise the trunk tensor of the same name (same dtype, shape,
bytes); every tree reference equals the trunk tensor widened to fp32 and
the recorded model dtype is the trunk dtype; momentum is all-zero; csrda
and tree key sets are disjoint; every bank row frames + decodes through
the join-pack keyframe path (``snapshot_from_shard`` verifies bindings).
If the model moved between lane construction and the export (anything
trained before step 1), the export REFUSES rather than stamp a
non-genesis as genesis.

Cost / safety: everything is read from CPU-resident lane state plus ONE
CPU copy of the model state (the checkpoint's own ``_export_model_state_cpu``
path) and the coordinator's bank read (``_expert_state_checksum_rows``, the
same chunked read every checkpoint does); no collectives; the files are
written from a daemon thread; nothing here can raise into training
(``maybe_export_step0_genesis`` prints ``genesis_export=FAILED`` instead).

Consumers: mesh/tracker/genesis.py (``MESH_TRACKER_GENESIS_STEP0=1`` +
``MESH_TRACKER_GENESIS_MANIFEST``), scripts/tracker_base_manifest.py
(``--genesis-export``), scripts/tracker_pack_export.py
(``--base-genesis-export``).
"""

from __future__ import annotations

from mesh.runtime import threads as _mesh_threads

import hashlib
import importlib.util
import io
import json
import os
import sys
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import torch

from mesh.runtime import join_pack as jp
from mesh.runtime.fleet_generation import (
    fleet_generation_id,
    resolve_membership_epoch,
    run_id_matches_generation,
)
from mesh.tracker.bank_snapshot import (
    GENESIS_STEP0_ORIGIN,
    BankSnapshotError,
    save_bank_snapshot,
    snapshot_from_shard,
)
from mesh.tracker.pack_export import (
    CsrdaKeysDoc,
    TensorSource,
    blake2b_file,
    sha256_file,
    tensor_digest,
    tensors_digest,
)
from mesh.tracker.tree_applier import genesis_cursors

EXPORT_SCHEMA = 1
EXPORT_KIND = "mesh-tracker-genesis-step0"
EXPORT_DIR_ENV = "MESH_GENESIS_EXPORT_DIR"
MANIFEST_NAME = "GENESIS_STEP0.json"
REFS_NAME = "refs_step0.pt"
MOMENTUM_NAME = "momentum_step0.pt"
KEYS_NAME = "csrda_keys_step0.json"
BANKS_NAME = "banks_step0.pt"
TREE_NAME = "tree_step0.pt"
TREE_LAYOUT_NAME = "tree_layout_step0.json"
TRUNK_NAME = "trunk_step0.pt"
SHAPE_NAME = "shape_step0.json"
REGISTRY_NAME = "state_registry_step0.json"
# The keys-doc / base-manifest "commit cid" slot for a genesis export: no
# commit record exists at step 0, and the slot must never be empty
# (an empty cid disables identity binding downstream).
GENESIS_STEP0_CID = "genesis-step0"

# What ``ranks_verified`` PROVES (Review genesis0 r1 HIGH): the trainer's
# launch has two bank-equality gates -- the INTRA-NODE all_gather of
# ``expert_state_manifest`` over the local federated_sync_group (c_sweep
# ~23635-23674, sets ``_relora_launch_state_verified``) and the CROSS-NODE
# manifest exchange over the backbone (c_sweep ~32544-32830, prints
# ``cross_node_manifest_verified=``). Both are gated on
# MESH_FEDERATED_RELORA_VERIFY_RESUME_STATE=1. The shipped hook stamps only
# the intra-node flag; the writer records the SCOPE explicitly so a
# consumer never reads "verified" as "cross-box". A manifest without the
# field (the 51ed export) derives ``intra_node`` when ranks_verified is
# true, else ``none``. The genesis loader requires ``cross_box`` or the
# operator's stamped PXCODEBANK proof (mesh/tracker/genesis.py).
RANKS_SCOPE_CROSS_BOX = "cross_box"
RANKS_SCOPE_INTRA_NODE = "intra_node"
RANKS_SCOPE_NONE = "none"
RANKS_SCOPES = (RANKS_SCOPE_CROSS_BOX, RANKS_SCOPE_INTRA_NODE, RANKS_SCOPE_NONE)
# A ``cross_box`` claim is never a free-standing string (Review genesis0 r2
# HIGH): the writer stamps ``ranks_proof`` -- a digest over the export's
# identity (generation, run, seed) + the BANK it stamps (bank_root,
# PXCODEBANK state_digest) + the scope -- and the loader recomputes it
# from the manifest's own fields and requires the stamped bank file's
# sources to carry ranks_verified=true. A legacy manifest (no field) can
# only ever be intra_node / none.
_RANKS_PROOF_DOMAIN = "mesh-genesis-ranks-proof-v1"


def ranks_proof_digest(
    generation: str, run_id: str, seed: int, bank_root: str,
    state_digest: str, scope: str,
) -> str:
    return hashlib.sha256(
        f"{_RANKS_PROOF_DOMAIN}|{generation}|{run_id}|{int(seed)}|{bank_root}|"
        f"{state_digest}|{scope}".encode()
    ).hexdigest()

# The canonical file set per lane: a manifest that stamps fewer refuses.
_LANE_FILES = {
    "csrda": (REFS_NAME, MOMENTUM_NAME, KEYS_NAME),
    "expert": (BANKS_NAME, SHAPE_NAME),
    "tree": (TREE_NAME, TREE_LAYOUT_NAME),
}
_LANE_SELF_CHECKS = {
    "csrda": ("csrda_refs_equal_trunk", "momentum_zero"),
    "tree": ("tree_refs_equal_trunk_fp32",),
    "expert": (),
}

_REPO = Path(__file__).resolve().parents[2]


class GenesisExportError(RuntimeError):
    """The live state is not a step-0 genesis, or the export dir is unusable."""


def _load_script(name: str):
    """Import a sibling ``scripts/<name>.py`` (the deployed tree ships
    mesh/ + scripts/ + px/ side by side -- the same layout assumption
    ``mesh.tracker.tree_applier._px_dir`` makes for px/)."""
    path = _REPO / "scripts" / f"{name}.py"
    if not path.is_file():
        raise GenesisExportError(
            f"{path} is missing; the genesis export needs the tracker "
            "extraction script next to mesh/ (deploy mesh/ + scripts/ + px/)"
        )
    spec = importlib.util.spec_from_file_location(f"_genesis_export_{name}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# ---------------------------------------------------------------------------
# Sources (what the trainer hands over)
# ---------------------------------------------------------------------------


@dataclass
class PlaneSource:
    state: dict  # TreeMeanPlane.state_dict()
    model_dtypes: dict[str, str]  # {param: "torch.X"} read off the LIVE params


@dataclass
class RuntimeRows:
    """One MoE runtime's bank at step 0, in the schema-10 shard layout."""

    codes: torch.Tensor  # uint8 [E, matrix_count, packed_width]
    bindings: list[str]  # schema-10 row bindings, expert-id order
    base_versions: torch.Tensor  # int64 [E] CPU
    scale_versions: torch.Tensor  # int64 [E] CPU
    alphas: dict[str, torch.Tensor]  # {"quant_alpha_up": fp32 [E], ...}
    carry: dict[str, torch.Tensor]  # {"carry_a_up": [E, r, d], ...} CPU
    n_experts: int
    matrix_numel: int
    has_gate: bool


@dataclass
class BankSource:
    runtimes: list[RuntimeRows]
    owner_modulus: int
    owner_roster: int
    node_span: int
    moe_layers: tuple[int, ...]
    membership_epoch: int
    restart_applied_versions: list = field(default_factory=list)


@dataclass
class Step0Sources:
    generation: str
    run_id: str
    layout_id: str
    seed: int
    node_id: int
    ranks_verified: bool
    refs: dict[str, torch.Tensor] | None
    momentum: dict[str, torch.Tensor] | None
    every: int
    fragments: int
    sensitive_names: frozenset[str]
    planes: dict[str, PlaneSource]
    bank: BankSource | None
    trunk: dict[str, torch.Tensor]
    wire_dtype: str = "bf16"
    # rsLoRA (2026-09-21): the generation's sealed adapter product scaling, stamped into the shape
    # (pack_export.load_pack_shape) and the manifest so a genesis-backed tracker pack is labelled
    # without any exporter environment; "classic" for a pre-rsLoRA generation.
    adapter_scaling: str = "classic"
    registry: dict | None = None
    skipped_planes: list[str] = field(default_factory=list)
    extra: dict = field(default_factory=dict)
    # See RANKS_SCOPES: what ``ranks_verified`` proves. Derived from the
    # flag when the caller (the shipped hook) does not say.
    ranks_verified_scope: str = ""


def _cpu_clone(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.detach().to("cpu").contiguous().clone()


def derive_ranks_scope(ranks_verified: bool, scope: str | None) -> str:
    """The scope a manifest stamps: explicit when the caller proved it,
    else ``intra_node`` for a true flag (the shipped hook's gate) and
    ``none`` for a false one. A scope claiming verification over a false
    flag is a contradiction and refuses."""
    if scope is None or not str(scope):
        return RANKS_SCOPE_INTRA_NODE if ranks_verified else RANKS_SCOPE_NONE
    scope = str(scope)
    if scope not in RANKS_SCOPES:
        raise GenesisExportError(
            f"ranks_verified_scope {scope!r} is not one of {RANKS_SCOPES}"
        )
    if scope != RANKS_SCOPE_NONE and not ranks_verified:
        raise GenesisExportError(
            f"ranks_verified_scope {scope!r} with ranks_verified=false"
        )
    if scope == RANKS_SCOPE_NONE and ranks_verified:
        raise GenesisExportError(
            "ranks_verified=true with ranks_verified_scope 'none'"
        )
    return scope


def expert_state_digest(snapshot) -> str:
    """The trainer's PXCODEBANK ``state_digest``, recomputed from a bank
    snapshot: sha256 over ``json.dumps({"<runtime>:<expert>": (base_version,
    scale_version, checksum)}, sort_keys=True)``, first 16 hex -- EXACTLY
    c_sweep ~23586-23589 over ``expert_state_manifest()`` (federated_relora
    .py:10460-10483). Every rank of every box prints its own on the
    ``PXCODEBANK`` line at launch, so equal digests across boxes are a
    cross-box proof that every box holds THIS bank -- the evidence the
    tracker's MESH_TRACKER_GENESIS_RANKS_PROOF attestation binds to."""
    manifest: dict[str, tuple[int, int, str]] = {}
    for key, slot in snapshot.slots.items():
        ordinal, expert = snapshot.geometry.parse_wire_key(key)
        manifest[f"{int(ordinal)}:{int(expert)}"] = (
            int(slot.version), int(slot.scale_version), str(slot.checksum)
        )
    return hashlib.sha256(
        json.dumps(manifest, sort_keys=True).encode()
    ).hexdigest()[:16]


def moe_layers_from_keys(names: Sequence[str]) -> tuple[int, ...]:
    """The transformer layer indices that carry routed experts, from the
    model's key NAMES (``join_pack.classify_model_key``) -- no weights."""
    layers = set()
    for name in names:
        location = jp.classify_model_key(str(name))
        if location is not None:
            layers.add(int(location[0]))
    return tuple(sorted(layers))


def bank_source_from_coordinator(
    coordinator,
    *,
    async_controller,
    moe_layers: Sequence[int],
    node_span: int,
    chunk: int = 32,
) -> BankSource:
    """Read the FULL seed bank (every expert, owned included) off the live
    coordinator through its own checkpoint read path
    (``_expert_state_checksum_rows``: packed codes + full-state checksums)
    and its own row binding, plus the runtime metadata the schema-10
    extractor reads (versions, quant alphas, canonical carry factors)."""
    from mesh.runtime.owner_modulus import owner_modulus as _owner_modulus

    binding_fn = getattr(coordinator, "_bank_row_binding", None)
    if binding_fn is None:
        binding_fn = jp.bank_row_binding
    runtimes: list[RuntimeRows] = []
    for index, runtime in enumerate(coordinator.runtimes):
        n_experts = int(runtime.n_experts)
        ids = list(range(n_experts))
        packed_rows = []
        checksums: list[str] = []
        for start in range(0, n_experts, chunk):
            part = ids[start : start + chunk]
            packed, sums = coordinator._expert_state_checksum_rows(index, part)
            packed_rows.append(packed.detach().to("cpu"))
            checksums.extend(str(s) for s in sums)
        base_versions = runtime.base_versions.detach().to("cpu").to(torch.int64).clone()
        scale_versions = (
            runtime.scale_versions.detach().to("cpu").to(torch.int64).clone()
        )
        bindings = [
            str(binding_fn(index, expert_id, int(base_versions[expert_id]), checksum))
            for expert_id, checksum in zip(ids, checksums, strict=True)
        ]
        alphas = {
            "quant_alpha_up": _cpu_clone(runtime.state.a_up).float(),
            "quant_alpha_dn": _cpu_clone(runtime.state.a_dn).float(),
        }
        has_gate = bool(runtime.has_gate)
        if has_gate:
            alphas["quant_alpha_gate"] = _cpu_clone(runtime.state.a_gate).float()
        carry = {
            name: _cpu_clone(factor)
            for name, factor in zip(
                runtime.carry_factor_names, runtime.carry_factors, strict=True
            )
        }
        runtimes.append(
            RuntimeRows(
                codes=torch.cat(packed_rows, dim=0),
                bindings=bindings,
                base_versions=base_versions,
                scale_versions=scale_versions,
                alphas=alphas,
                carry=carry,
                n_experts=n_experts,
                matrix_numel=int(runtime.inter) * int(runtime.d_in),
                has_gate=has_gate,
            )
        )
    world = int(coordinator.world_size)
    restart = []
    membership_epoch = resolve_membership_epoch()
    if async_controller is not None:
        state = async_controller.state_dict()
        restart = [
            (int(layer), int(expert), int(version))
            for layer, expert, version in list(
                state.get("restart_applied_versions") or []
            )
        ]
        membership_epoch = int(state.get("membership_epoch", membership_epoch))
    return BankSource(
        runtimes=runtimes,
        owner_modulus=int(_owner_modulus(world)),
        owner_roster=world,
        node_span=int(node_span),
        moe_layers=tuple(int(layer) for layer in moe_layers),
        membership_epoch=int(membership_epoch),
        restart_applied_versions=restart,
    )


def collect_step0_sources(
    *,
    model_state_cpu: Callable[[], Mapping[str, torch.Tensor]],
    px_outer_sync,
    planes: Sequence,
    coordinator,
    async_controller,
    sensitive_names,
    start_step: int,
    resumed: bool,
    pack_boot: bool,
    seed: int,
    ranks_verified: bool,
    model=None,
    node_span: int | None = None,
    ranks_verified_scope: str | None = None,
) -> Step0Sources:
    """The trainer-side collector (runs on the training thread, BEFORE
    step 1). Refuses anything that is not a fresh step-0 launch.

    ``ranks_verified_scope``: what the caller's ``ranks_verified`` proves
    (RANKS_SCOPES). The shipped hook passes none -> derived (intra_node /
    none); the next-generation hook passes ``cross_box`` when the
    cross-node manifest exchange verified (see the runbook §5f patch)."""
    scope = derive_ranks_scope(bool(ranks_verified), ranks_verified_scope)
    if int(start_step) != 0:
        raise GenesisExportError(
            f"start_step={start_step}: a genesis export is cut at step 0 only"
        )
    if resumed:
        raise GenesisExportError(
            "resumed from a checkpoint: the lane references already contain "
            "history; not a genesis"
        )
    if pack_boot:
        raise GenesisExportError(
            "booted from a join pack: a joiner's state is the pack's cut, "
            "not the run's genesis"
        )
    generation = fleet_generation_id()
    if not generation:
        raise GenesisExportError(
            "MESH_FLEET_GENERATION is unset; the export stamps the "
            "barrier-agreed generation"
        )
    run_id = os.environ.get("MESH_FEDERATED_RELORA_RUN_ID", "").strip()
    if not run_id:
        raise GenesisExportError("MESH_FEDERATED_RELORA_RUN_ID is unset")
    if not run_id_matches_generation(run_id, generation):
        raise GenesisExportError(
            f"run id {run_id!r} does not belong to generation {generation!r}"
        )
    layout_id = os.environ.get("MESH_FLEET_CHECKPOINT_LAYOUT_ID", "").strip()
    if not layout_id:
        raise GenesisExportError(
            "MESH_FLEET_CHECKPOINT_LAYOUT_ID is unset; the export stamps the "
            "fleet layout id every pack binds"
        )
    node_raw = os.environ.get("MESH_PX_OUTER_NODE_ID", "").strip()
    if not node_raw:
        raise GenesisExportError("MESH_PX_OUTER_NODE_ID is unset")
    node_id = int(node_raw)
    if node_span is None:
        node_span = int(os.environ.get("MESH_FEDERATED_RELORA_NODE_SPAN", "8") or 8)
    adapter_scaling = (os.environ.get("MESH_FEDERATED_RELORA_ADAPTER_SCALING", "classic").strip().lower() or "classic")
    if adapter_scaling not in jp.ADAPTER_SCALINGS:
        raise GenesisExportError(
            f"MESH_FEDERATED_RELORA_ADAPTER_SCALING={adapter_scaling!r} is not one of {jp.ADAPTER_SCALINGS}"
        )
    refs = momentum = None
    every = fragments = 0
    if px_outer_sync is not None:
        if int(getattr(px_outer_sync, "start_step", 0)) != 0:
            raise GenesisExportError(
                "outer backbone start_step != 0; not a genesis"
            )
        refs = {n: _cpu_clone(t) for n, t in px_outer_sync.references.items()}
        momentum = {n: _cpu_clone(t) for n, t in px_outer_sync.momentum.items()}
        every = int(px_outer_sync.every)
        fragments = int(px_outer_sync.fragments)
    plane_sources: dict[str, PlaneSource] = {}
    skipped: list[str] = []
    for plane in planes or ():
        params = getattr(plane, "params", None)
        if not isinstance(getattr(plane, "references", None), Mapping) or not isinstance(
            params, Mapping
        ):
            # RelayAggregatedPlane and friends carry no per-name references.
            skipped.append(f"{getattr(plane, 'name', '?')}:{type(plane).__name__}")
            continue
        state = plane.state_dict()
        plane_sources[str(plane.name)] = PlaneSource(
            state=state,
            model_dtypes={str(n): str(p.dtype) for n, p in params.items()},
        )
    model_state = model_state_cpu()
    trunk_raw, _routed = jp.split_model_state(model_state)
    trunk = {str(n): _cpu_clone(t) for n, t in trunk_raw.items()}
    moe_layers = moe_layers_from_keys(list(model_state.keys()))
    del model_state, trunk_raw, _routed
    bank = None
    if coordinator is not None:
        if len(moe_layers) != len(coordinator.runtimes):
            raise GenesisExportError(
                f"model keys name {len(moe_layers)} routed-expert layers, the "
                f"coordinator runs {len(coordinator.runtimes)} runtimes"
            )
        bank = bank_source_from_coordinator(
            coordinator,
            async_controller=async_controller,
            moe_layers=moe_layers,
            node_span=int(node_span),
        )
    registry = None
    if model is not None and os.environ.get("MESH_GENESIS_EXPORT_REGISTRY", "1") == "1":
        try:
            from mesh.runtime import state_registry

            registry = state_registry.report(model, print_fn=lambda *_a, **_k: None)
        except Exception as exc:  # noqa: BLE001 - report-only aid, never fatal
            registry = {"error": f"{type(exc).__name__}: {exc}"}
    return Step0Sources(
        generation=generation,
        run_id=run_id,
        layout_id=layout_id,
        seed=int(seed),
        node_id=node_id,
        ranks_verified=bool(ranks_verified),
        refs=refs,
        momentum=momentum,
        every=every,
        fragments=fragments,
        sensitive_names=frozenset(str(n) for n in (sensitive_names or ())),
        planes=plane_sources,
        bank=bank,
        trunk=trunk,
        wire_dtype=os.environ.get("MESH_PX_TREE_WIRE_DTYPE", "bf16").strip() or "bf16",
        adapter_scaling=adapter_scaling,
        registry=registry,
        skipped_planes=skipped,
        extra={"torch": torch.__version__, "python": sys.version.split()[0]},
        ranks_verified_scope=scope,
    )


# ---------------------------------------------------------------------------
# Writer
# ---------------------------------------------------------------------------


def _atomic_torch_save(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    torch.save(obj, tmp)
    with open(tmp, "rb") as handle:
        os.fsync(handle.fileno())
    os.replace(tmp, path)


def _atomic_json(payload: Mapping, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    tmp.write_text(json.dumps(payload, sort_keys=True, indent=1) + "\n")
    with open(tmp, "rb") as handle:
        os.fsync(handle.fileno())
    os.replace(tmp, path)


def _file_stamp(path: Path) -> dict:
    return {
        "sha256": sha256_file(path),
        "blake2b": blake2b_file(path),
        "bytes": int(path.stat().st_size),
    }


def _bank_payload(sources: Step0Sources) -> tuple[dict, jp.PackGeometry]:
    bank = sources.bank
    assert bank is not None
    first = bank.runtimes[0]
    projections = ("up", "gate", "down") if first.has_gate else ("up", "down")
    carry_width = sum(int(t[0].numel()) for t in first.carry.values()) if first.n_experts else 0
    geometry = jp.PackGeometry(
        moe_layers=tuple(bank.moe_layers),
        n_experts=int(first.n_experts),
        projections=projections,
        matrix_numel=int(first.matrix_numel),
        carry_width=int(carry_width),
        contributor_count=int(bank.owner_roster),
    )
    runtimes = []
    banks = {}
    for index, rows in enumerate(bank.runtimes):
        if rows.n_experts != geometry.n_experts or rows.matrix_numel != geometry.matrix_numel:
            raise GenesisExportError(
                f"runtime {index} geometry ({rows.n_experts} experts, "
                f"{rows.matrix_numel} numel) differs from runtime 0"
            )
        runtime = {
            "base_versions": rows.base_versions,
            "scale_versions": rows.scale_versions,
            **{name: tensor for name, tensor in rows.alphas.items()},
            **{name: tensor for name, tensor in rows.carry.items()},
        }
        runtimes.append(runtime)
        banks[str(index)] = {
            "expert_ids": list(range(rows.n_experts)),
            "codes": rows.codes,
            "row_checksums": list(rows.bindings),
        }
    payload = {
        "completed_step": 0,
        "federated_relora": {
            "schema_version": 10,
            "owner_modulus": int(bank.owner_modulus),
            "owner_roster": int(bank.owner_roster),
            "offnode_code_banks": banks,
            "runtimes": runtimes,
        },
        "federated_relora_async": {
            "run_id": sources.run_id,
            "membership_epoch": int(bank.membership_epoch),
            "restart_applied_versions": list(bank.restart_applied_versions),
        },
    }
    return payload, geometry


def _self_check(sources: Step0Sources) -> dict:
    """Fail-closed consistency proofs between the lanes and the trunk."""
    checks: dict = {}
    trunk = sources.trunk
    if sources.refs is not None:
        for name, ref in sources.refs.items():
            have = trunk.get(name)
            if have is None:
                raise GenesisExportError(
                    f"csrda reference {name!r} is not a trunk key (the model "
                    "state_dict lacks it)"
                )
            if tensor_digest(have) != tensor_digest(ref):
                raise GenesisExportError(
                    f"csrda reference {name!r} != the model parameter bytes "
                    f"({have.dtype}{tuple(have.shape)} vs {ref.dtype}"
                    f"{tuple(ref.shape)}): the model moved since the outer "
                    "backbone cloned its references; not a genesis"
                )
        checks["csrda_refs_equal_trunk"] = True
        assert sources.momentum is not None
        if set(sources.momentum) != set(sources.refs):
            raise GenesisExportError("momentum coverage != references")
        for name, tensor in sources.momentum.items():
            if tensor.dtype != torch.float32 or bool(tensor.any()):
                raise GenesisExportError(
                    f"outer momentum {name!r} is not all-zero fp32 at step 0 "
                    "(px/outer_backbone.py:192-195 constructs zeros); not a "
                    "genesis"
                )
        checks["momentum_zero"] = True
    tree_names: set[str] = set()
    for plane_name, plane in sources.planes.items():
        refs = plane.state["references"]
        for name, ref in refs.items():
            have = trunk.get(name)
            if have is None:
                raise GenesisExportError(
                    f"tree plane {plane_name!r} reference {name!r} is not a "
                    "trunk key"
                )
            if str(have.dtype) != plane.model_dtypes.get(name):
                raise GenesisExportError(
                    f"tree plane {plane_name!r} key {name!r}: live param dtype "
                    f"{plane.model_dtypes.get(name)} != trunk dtype {have.dtype}"
                )
            if ref.dtype != torch.float32 or not torch.equal(
                have.detach().to(torch.float32), ref
            ):
                raise GenesisExportError(
                    f"tree plane {plane_name!r} reference {name!r} != the model "
                    "parameter widened to fp32: the model moved since the "
                    "plane cloned its references; not a genesis"
                )
            tree_names.add(name)
    if sources.planes:
        checks["tree_refs_equal_trunk_fp32"] = True
    if sources.refs is not None and tree_names & set(sources.refs):
        raise GenesisExportError(
            "csrda and tree lanes both claim "
            f"{sorted(tree_names & set(sources.refs))[:4]}"
        )
    checks["lane_keys_disjoint"] = True
    for name in trunk:
        if jp.classify_model_key(name) is not None:
            raise GenesisExportError(f"trunk carries routed expert key {name!r}")
    checks["trunk_has_no_routed_keys"] = True
    return checks


def export_step0(sources: Step0Sources, export_dir: str | Path) -> dict:
    """Write the export (CPU only; safe on a background thread). Returns the
    manifest dict. Raises GenesisExportError; on any failure no manifest
    is written (partial files may remain and are refused by loaders)."""
    if sources.refs is None and not sources.planes and sources.bank is None:
        raise GenesisExportError(
            "no lane to export (no outer backbone, no tree plane, no expert "
            "coordinator)"
        )
    if not sources.trunk:
        raise GenesisExportError("empty model trunk")
    out = Path(export_dir)
    out.mkdir(parents=True, exist_ok=True)
    if (out / MANIFEST_NAME).exists():
        raise GenesisExportError(
            f"{out / MANIFEST_NAME} already exists; a genesis export is "
            "written once per generation (purge the dir deliberately)"
        )
    checks = _self_check(sources)
    files: dict[str, dict] = {}
    manifest: dict = {
        "schema": EXPORT_SCHEMA,
        "kind": EXPORT_KIND,
        "origin": GENESIS_STEP0_ORIGIN,
        "generation": sources.generation,
        "run_id": sources.run_id,
        "completed_step": 0,
        "seed": int(sources.seed),
        "layout_id": sources.layout_id,
        "node_id": int(sources.node_id),
        "box": f"fleet-node{int(sources.node_id)}",
        "ranks_verified": bool(sources.ranks_verified),
        "ranks_verified_scope": derive_ranks_scope(
            bool(sources.ranks_verified), sources.ranks_verified_scope or None
        ),
        "membership_epoch": int(
            sources.bank.membership_epoch if sources.bank is not None
            else resolve_membership_epoch()
        ),
        "assignment_digest": jp.GENESIS_ASSIGNMENT_DIGEST,
        "assignment_revision": 0,
        "lanes": [],
        "self_checks": checks,
        "skipped_planes": list(sources.skipped_planes),
        "written_at": round(time.time(), 3),
        **{k: v for k, v in sources.extra.items()},
    }

    # ---- csrda -------------------------------------------------------------
    if sources.refs is not None:
        refs_path = out / REFS_NAME
        _atomic_torch_save(dict(sources.refs), refs_path)
        reloaded = torch.load(str(refs_path), weights_only=True)
        if set(reloaded) != set(sources.refs):
            raise GenesisExportError(f"round-trip key mismatch writing {refs_path}")
        del reloaded
        _atomic_torch_save(dict(sources.momentum or {}), out / MOMENTUM_NAME)
        files[REFS_NAME] = _file_stamp(refs_path)
        files[MOMENTUM_NAME] = _file_stamp(out / MOMENTUM_NAME)
        dtypes: dict[str, int] = {}
        for tensor in sources.refs.values():
            dtypes[str(tensor.dtype)] = dtypes.get(str(tensor.dtype), 0) + 1
        keys_doc = CsrdaKeysDoc(
            generation=sources.generation,
            run_id=sources.run_id,
            completed_step=0,
            commit_cid=GENESIS_STEP0_CID,
            layout_id=sources.layout_id,
            shard_name=REFS_NAME,
            shard_blake2b=files[REFS_NAME]["blake2b"],
            shard_rank=0,
            lane="outer",
            keys=frozenset(sources.refs),
            origin=KEYS_NAME,
            source=GENESIS_STEP0_ORIGIN,
        )
        _atomic_json(keys_doc.to_payload(), out / KEYS_NAME)
        files[KEYS_NAME] = _file_stamp(out / KEYS_NAME)
        unknown = sources.sensitive_names - set(sources.refs)
        if unknown:
            raise GenesisExportError(
                f"sensitive names absent from the csrda refs: {sorted(unknown)[:4]}"
            )
        manifest["csrda"] = {
            "every": int(sources.every),
            "fragments": int(sources.fragments),
            "start_step": 0,
            "sensitive_names": sorted(sources.sensitive_names),
            "keys": len(sources.refs),
            "ref_dtypes": dtypes,
            "refs_digest": tensors_digest(sources.refs),
            "momentum_zero": True,
            # Round law at step 0: every fragment's first boundary is 1
            # (csrda_client.last_elapsed_boundary(0) == 0 for all).
            "anchor_boundaries": {str(f): 0 for f in range(int(sources.fragments))},
        }
        manifest["lanes"].append("csrda")

    # ---- tree --------------------------------------------------------------
    if sources.planes:
        tree_tool = _load_script("tracker_tree_from_checkpoint")
        payload = {
            "completed_step": 0,
            "parallax_sync_state": {
                "px_family_planes": {
                    name: plane.state for name, plane in sources.planes.items()
                }
            },
        }
        model_dtypes: dict[str, str] = {}
        for plane in sources.planes.values():
            model_dtypes.update(plane.model_dtypes)
        try:
            snapshot, warnings = tree_tool.extract_payload(
                payload,
                label=f"{GENESIS_STEP0_ORIGIN}:{out}",
                step=0,
                rank=0,
                model_dtypes=model_dtypes,
                origin=tree_tool.ORIGIN_GENESIS_STEP0,
            )
        except tree_tool.TreeExtractError as exc:
            raise GenesisExportError(f"tree snapshot: {exc}") from exc
        if any(warnings.get(name) for name in warnings):
            raise GenesisExportError(
                f"tree planes are not clean at step 0: {warnings}"
            )
        tree_tool._save_atomic(snapshot, out / TREE_NAME)
        tree_tool._write_layout(snapshot, out / TREE_LAYOUT_NAME)
        files[TREE_NAME] = _file_stamp(out / TREE_NAME)
        files[TREE_LAYOUT_NAME] = _file_stamp(out / TREE_LAYOUT_NAME)
        manifest["tree"] = {
            "wire_dtype": sources.wire_dtype,
            "planes": {
                name: {
                    "every": int(plane["every"]),
                    "fragments": int(plane["fragments"]),
                    "tensors": len(plane["references"]),
                    "cursors": {
                        str(f): int(c)
                        for f, c in genesis_cursors(
                            0, every=int(plane["every"]), fragments=int(plane["fragments"])
                        ).items()
                    },
                }
                for name, plane in snapshot["planes"].items()
            },
        }
        manifest["lanes"].append("tree")

    # ---- expert ------------------------------------------------------------
    geometry = None
    if sources.bank is not None:
        payload, geometry = _bank_payload(sources)
        source = {
            "rank": 0,
            "shard": GENESIS_STEP0_ORIGIN,
            "blake2b": "",
            "box": manifest["box"],
            "box_kind": "node",
            "node_id": int(sources.node_id),
            "committed": False,
            "commit_cid": "",
            "shard_digest_verified": False,
            "ranks_verified": bool(sources.ranks_verified),
            "origin": GENESIS_STEP0_ORIGIN,
        }
        try:
            snapshot, owned = snapshot_from_shard(
                payload,
                node=None,
                ranks_per_node=int(sources.bank.node_span),
                run_id=sources.run_id,
                generation=sources.generation,
                commit_record=None,
                source=source,
                geometry=geometry,
            )
        except BankSnapshotError as exc:
            raise GenesisExportError(f"bank snapshot: {exc}") from exc
        if owned or not snapshot.is_complete():
            raise GenesisExportError(
                "the step-0 bank must cover the FULL universe (owned "
                f"{len(owned)}, missing {len(snapshot.missing)})"
            )
        if snapshot.origin != GENESIS_STEP0_ORIGIN:
            raise GenesisExportError("bank snapshot lost its genesis origin")
        versions = set(snapshot.versions().values())
        if versions != {0}:
            raise GenesisExportError(
                f"step-0 bank rows are not all version 0: {sorted(versions)[:6]}"
            )
        try:
            save_bank_snapshot(snapshot, out / BANKS_NAME)
        except BankSnapshotError as exc:
            raise GenesisExportError(f"bank snapshot write: {exc}") from exc
        files[BANKS_NAME] = _file_stamp(out / BANKS_NAME)
        state_digest = expert_state_digest(snapshot)
        manifest["expert"] = {
            "geometry": geometry.to_payload(),
            "owner_modulus": int(sources.bank.owner_modulus),
            "owner_roster": int(sources.bank.owner_roster),
            "node_span": int(sources.bank.node_span),
            "membership_epoch": int(sources.bank.membership_epoch),
            "rows": len(snapshot.slots),
            "adapter_scaling": sources.adapter_scaling,
            "bank_root": snapshot.bank_root(),
            # The trainer's PXCODEBANK state_digest over THIS bank: the
            # cross-box evidence key (every box's launch line must show it).
            "state_digest": state_digest,
        }
        # The writer-computed scope proof (see ranks_proof_digest).
        manifest["ranks_proof"] = {
            "scope": manifest["ranks_verified_scope"],
            "bank_root": snapshot.bank_root(),
            "state_digest": state_digest,
            "digest": ranks_proof_digest(
                sources.generation, sources.run_id, int(sources.seed),
                snapshot.bank_root(), state_digest, manifest["ranks_verified_scope"],
            ),
        }
        manifest["lanes"].append("expert")
        _atomic_json(
            {
                "geometry": geometry.to_payload(),
                "owner_modulus": int(sources.bank.owner_modulus),
                "owner_roster": int(sources.bank.owner_roster),
                "node_span": int(sources.bank.node_span),
                "layout_id": sources.layout_id,
                "adapter_scaling": sources.adapter_scaling,
            },
            out / SHAPE_NAME,
        )
        files[SHAPE_NAME] = _file_stamp(out / SHAPE_NAME)

    # ---- trunk -------------------------------------------------------------
    _atomic_torch_save(dict(sources.trunk), out / TRUNK_NAME)
    files[TRUNK_NAME] = _file_stamp(out / TRUNK_NAME)
    manifest["trunk"] = {
        "keys": len(sources.trunk),
        "digest": tensors_digest(sources.trunk),
        "manifest_digest": hashlib.sha256(
            json.dumps(
                jp._manifest_to_payload(jp.trunk_manifest_of(sources.trunk)),
                sort_keys=True,
            ).encode()
        ).hexdigest(),
        "bytes": int(
            sum(t.numel() * t.element_size() for t in sources.trunk.values())
        ),
    }
    if sources.registry is not None:
        _atomic_json(sources.registry, out / REGISTRY_NAME)
        files[REGISTRY_NAME] = _file_stamp(out / REGISTRY_NAME)
        entries = sources.registry.get("entries") or {}
        manifest["registry_immutable_candidates"] = sorted(
            name for name, info in entries.items()
            if isinstance(info, Mapping)
            and info.get("cls") == "immutable-genesis"
            and name in sources.trunk
        )
    manifest["files"] = files
    _atomic_json(manifest, out / MANIFEST_NAME)
    return manifest


# ---------------------------------------------------------------------------
# Trainer entry (never raises)
# ---------------------------------------------------------------------------


def maybe_export_step0_genesis(
    *,
    export_dir: str,
    model_state_cpu: Callable[[], Mapping[str, torch.Tensor]],
    px_outer_sync,
    planes: Sequence,
    coordinator,
    async_controller,
    sensitive_names,
    start_step: int,
    resumed: bool,
    pack_boot: bool,
    seed: int,
    ranks_verified: bool,
    model=None,
    background: bool = True,
    print_fn: Callable[[str], None] | None = None,
    ranks_verified_scope: str | None = None,
) -> threading.Thread | None:
    """The trainer hook: collect on the calling thread (the CPU copies),
    write from a daemon thread. Prints ``genesis_export=...`` lines and
    NEVER raises into training. Returns the writer thread (joinable by
    tests) or None.

    The writer thread is ``daemon=True`` and is NOT joined by the trainer:
    a process exit mid-write leaves ``.tmp`` files and NO manifest (every
    loader refuses the dir), and the multi-GB torch.save + hashing shares
    CPU/disk with the first steps of the exporting box. Wait for
    ``genesis_export=DONE`` before shipping the dir (runbook §5a)."""
    emit = print_fn or (lambda line: print(line, flush=True))
    try:
        started = time.monotonic()
        sources = collect_step0_sources(
            model_state_cpu=model_state_cpu,
            px_outer_sync=px_outer_sync,
            planes=planes,
            coordinator=coordinator,
            async_controller=async_controller,
            sensitive_names=sensitive_names,
            start_step=start_step,
            resumed=resumed,
            pack_boot=pack_boot,
            seed=seed,
            ranks_verified=ranks_verified,
            model=model,
            ranks_verified_scope=ranks_verified_scope,
        )
        emit(
            "genesis_export=collected "
            + json.dumps(
                {
                    "dir": export_dir,
                    "generation": sources.generation,
                    "run_id": sources.run_id,
                    "csrda_keys": 0 if sources.refs is None else len(sources.refs),
                    "planes": sorted(sources.planes),
                    "skipped_planes": sources.skipped_planes,
                    "bank_runtimes": 0 if sources.bank is None else len(sources.bank.runtimes),
                    "trunk_keys": len(sources.trunk),
                    "collect_s": round(time.monotonic() - started, 1),
                },
                sort_keys=True,
            )
        )
    except Exception as exc:  # noqa: BLE001 - never into training
        emit(
            "genesis_export=FAILED "
            + json.dumps({"dir": export_dir, "phase": "collect",
                          "error": f"{type(exc).__name__}: {exc}"})
        )
        return None

    def _run() -> None:
        t0 = time.monotonic()
        try:
            manifest = export_step0(sources, export_dir)
            emit(
                "genesis_export=DONE "
                + json.dumps(
                    {
                        "dir": export_dir,
                        "lanes": manifest["lanes"],
                        "files": {k: v["bytes"] for k, v in manifest["files"].items()},
                        "trunk_digest": manifest["trunk"]["digest"][:16],
                        "write_s": round(time.monotonic() - t0, 1),
                    },
                    sort_keys=True,
                )
            )
        except Exception as exc:  # noqa: BLE001 - never into training
            emit(
                "genesis_export=FAILED "
                + json.dumps({"dir": export_dir, "phase": "write",
                              "error": f"{type(exc).__name__}: {exc}"})
            )

    if not background:
        _run()
        return None
    thread = _mesh_threads.Thread(target=_run, name="genesis-export", daemon=True)
    thread.start()
    return thread


# ---------------------------------------------------------------------------
# Loaders / verifiers (tracker host side)
# ---------------------------------------------------------------------------


def load_step0_manifest(export_dir: str | Path) -> dict:
    """Parse + validate ``<dir>/GENESIS_STEP0.json`` (identity fields only;
    file bytes are re-proved per file by ``verify_export_file``)."""
    path = Path(export_dir) / MANIFEST_NAME
    if not path.is_file():
        raise GenesisExportError(
            f"{path} is missing: not a (complete) step-0 genesis export"
        )
    try:
        manifest = json.loads(path.read_text())
    except ValueError as exc:
        raise GenesisExportError(f"{path} is not JSON: {exc}") from exc
    if not isinstance(manifest, dict):
        raise GenesisExportError(f"{path} is not a JSON object")
    if int(manifest.get("schema", -1)) != EXPORT_SCHEMA or str(
        manifest.get("kind", "")
    ) != EXPORT_KIND:
        raise GenesisExportError(
            f"{path} is not a schema-{EXPORT_SCHEMA} {EXPORT_KIND} manifest"
        )
    if str(manifest.get("origin", "")) != GENESIS_STEP0_ORIGIN:
        raise GenesisExportError(f"{path} origin != {GENESIS_STEP0_ORIGIN!r}")
    step = manifest.get("completed_step")
    if isinstance(step, bool) or not isinstance(step, int) or step != 0:
        raise GenesisExportError(f"{path} completed_step must be the int 0")
    generation = str(manifest.get("generation", ""))
    run_id = str(manifest.get("run_id", ""))
    if not generation or not run_id or not run_id_matches_generation(run_id, generation):
        raise GenesisExportError(
            f"{path} identity is incomplete or inconsistent "
            f"(generation={generation!r} run_id={run_id!r})"
        )
    if not str(manifest.get("layout_id", "")):
        raise GenesisExportError(f"{path} carries no layout_id")
    # Structural completeness (Review genesis0 r1): a hand-forged / partial
    # manifest must not pass on identity fields alone.
    seed = manifest.get("seed")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise GenesisExportError(f"{path} carries no non-negative int seed")
    if not isinstance(manifest.get("ranks_verified"), bool):
        raise GenesisExportError(f"{path} ranks_verified must be a bool")
    ranks_verified_scope(manifest)  # validates the (flag, scope) pair
    lanes = manifest.get("lanes")
    if not isinstance(lanes, list) or not lanes or any(
        lane not in _LANE_FILES for lane in lanes
    ):
        raise GenesisExportError(
            f"{path} lanes must be a non-empty subset of {sorted(_LANE_FILES)}"
        )
    checks = manifest.get("self_checks")
    if not isinstance(checks, dict):
        raise GenesisExportError(f"{path} carries no self_checks")
    for lane in lanes:
        if not isinstance(manifest.get(lane), dict):
            raise GenesisExportError(f"{path} lane {lane!r} has no identity block")
        for check in _LANE_SELF_CHECKS[lane]:
            if checks.get(check) is not True:
                raise GenesisExportError(
                    f"{path} self-check {check!r} is not true for lane {lane!r}"
                )
    for check in ("lane_keys_disjoint", "trunk_has_no_routed_keys"):
        if checks.get(check) is not True:
            raise GenesisExportError(f"{path} self-check {check!r} is not true")
    trunk = manifest.get("trunk")
    if not isinstance(trunk, dict) or not str(trunk.get("digest", "")):
        raise GenesisExportError(f"{path} carries no trunk digest")
    files = manifest.get("files")
    if not isinstance(files, dict) or not files:
        raise GenesisExportError(f"{path} stamps no files")
    for name, stamp in files.items():
        if not isinstance(stamp, dict) or not stamp.get("sha256") or "bytes" not in stamp:
            raise GenesisExportError(f"{path} file stamp for {name!r} is malformed")
    wanted = {TRUNK_NAME, *(n for lane in lanes for n in _LANE_FILES[lane])}
    missing = sorted(wanted - set(files))
    if missing:
        raise GenesisExportError(
            f"{path} does not stamp the canonical file(s) {missing} for lanes {lanes}"
        )
    if "expert" in lanes:
        expert = manifest["expert"]
        if not str(expert.get("bank_root", "")) or not isinstance(
            expert.get("geometry"), dict
        ):
            raise GenesisExportError(f"{path} expert block lacks bank_root/geometry")
    if "csrda" in lanes:
        csrda = manifest["csrda"]
        if not str(csrda.get("refs_digest", "")) or not isinstance(
            csrda.get("sensitive_names"), list
        ):
            raise GenesisExportError(f"{path} csrda block lacks refs_digest/sensitive_names")
    return manifest


def ranks_verified_scope(manifest: Mapping) -> str:
    """What the manifest's ``ranks_verified`` proves (RANKS_SCOPES). An
    explicit field (next-generation hook) wins and must agree with the
    flag; a legacy manifest (the 51ed/51ef exports) derives ``intra_node``
    for a true flag and ``none`` for a false one -- NEVER ``cross_box``.
    A ``cross_box`` claim must be backed by the writer-computed
    ``ranks_proof`` (recomputed here from the manifest's own identity and
    expert block); a paired top-level edit without it refuses."""
    flag = bool(manifest.get("ranks_verified", False))
    explicit = manifest.get("ranks_verified_scope")
    scope = derive_ranks_scope(flag, None if explicit in (None, "") else str(explicit))
    if scope == RANKS_SCOPE_CROSS_BOX:
        proof = manifest.get("ranks_proof")
        expert = manifest.get("expert") or {}
        if not isinstance(proof, dict):
            raise GenesisExportError(
                "ranks_verified_scope cross_box without a writer-computed "
                "ranks_proof; a free-standing scope string is never a proof "
                "(a legacy manifest can only be intra_node / none)"
            )
        want = ranks_proof_digest(
            str(manifest.get("generation", "")), str(manifest.get("run_id", "")),
            int(manifest.get("seed", -1)), str(expert.get("bank_root", "")),
            str(expert.get("state_digest", "")), scope,
        )
        if (
            str(proof.get("digest", "")) != want
            or str(proof.get("scope", "")) != scope
            or str(proof.get("bank_root", "")) != str(expert.get("bank_root", ""))
            or str(proof.get("state_digest", "")) != str(expert.get("state_digest", ""))
            or not str(expert.get("bank_root", ""))
            or not str(expert.get("state_digest", ""))
        ):
            raise GenesisExportError(
                "ranks_proof does not reproduce over the manifest's identity + "
                "expert block for scope cross_box (edited manifest)"
            )
    return scope


def load_stamped_member(
    manifest: Mapping, path: str | Path, *, expected: str | None = None
) -> bytes:
    """Read ``path`` ONCE into memory, prove the buffer is the file the
    manifest stamps (bytes + sha256 over the buffer), and return the
    buffer -- callers deserialize from IT, never from the path again
    (Review genesis0 r2 TOCTOU). ``expected`` pins WHICH stamped member it
    must be (r1 blocker: momentum posing as refs)."""
    path = Path(path)
    name = path.name
    if expected is not None and name != expected:
        raise GenesisExportError(
            f"{path} is not the export's {expected} (a stamped member of "
            "another kind can never stand in for it)"
        )
    stamp = (manifest.get("files") or {}).get(name)
    if stamp is None:
        raise GenesisExportError(
            f"{name} is not a file stamped by the genesis export manifest "
            f"(stamped: {sorted(manifest.get('files') or {})})"
        )
    if not path.is_file():
        raise GenesisExportError(f"{path} does not exist")
    data = path.read_bytes()
    if int(stamp["bytes"]) != len(data):
        raise GenesisExportError(
            f"{path}: {len(data)} bytes on disk != stamped {stamp['bytes']}"
        )
    sha = hashlib.sha256(data).hexdigest()
    if sha != str(stamp["sha256"]):
        raise GenesisExportError(
            f"{path}: sha256 {sha[:16]}.. != stamped {str(stamp['sha256'])[:16]}.."
        )
    return data


def verify_export_file(
    manifest: Mapping, path: str | Path, *, expected: str | None = None
) -> str:
    """Prove ``path`` is the stamped member (see load_stamped_member);
    returns the basename. Use load_stamped_* when the bytes are consumed."""
    load_stamped_member(manifest, path, expected=expected)
    return Path(path).name


def load_stamped_tensor(
    manifest: Mapping, path: str | Path, *, expected: str | None = None
):
    """The verified buffer deserialized with torch (weights_only)."""
    data = load_stamped_member(manifest, path, expected=expected)
    return torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)


def load_stamped_json(
    manifest: Mapping, path: str | Path, *, expected: str | None = None
):
    data = load_stamped_member(manifest, path, expected=expected)
    return json.loads(data.decode("utf-8"))


def sibling_manifest_stamps(path: str | Path) -> bool:
    """True iff a step-0 export manifest sits beside the REAL file
    ``path`` names (symlinks resolved) and stamps its basename -- i.e. the
    file is a member of a genesis export. The refs/momentum tensor files
    carry no embedded origin (their format is the plain {name: tensor} the
    S0 tools read), so this is how a legacy-genesis (mode-off) use of an
    export member is refused. A byte-for-byte COPY placed elsewhere is
    indistinguishable from a legitimate S0 extraction by construction
    (documented residual; runbook §5e)."""
    real = Path(os.path.realpath(str(path)))
    manifest_path = real.parent / MANIFEST_NAME
    if not manifest_path.is_file():
        return False
    try:
        manifest = json.loads(manifest_path.read_text())
    except (OSError, ValueError):
        return False
    files = manifest.get("files") if isinstance(manifest, dict) else None
    return isinstance(files, dict) and real.name in files


def parse_pxcodebank_proof(proof: str, *, manifest: Mapping, snapshot) -> dict:
    """The operator's cross-box attestation, BOUND (Review genesis0 r2
    HIGH): ``pxcodebank:<state_digest>:<lines>:<generation>:<run_id>``.
    state_digest must equal the digest recomputed over the stamped bank
    (and the manifest's stamped one when present), ``lines`` must equal
    the manifest's composer roster (``expert.owner_roster``: every logical
    composer prints exactly one launch PXCODEBANK line), and generation /
    run_id must be the manifest's -- the operator names WHICH launch's
    logs were grepped. The tracker cannot see the logs; the binding makes
    the attestation specific, never a stale same-seed digest by
    accident."""
    parts = str(proof).split(":")
    if len(parts) != 5 or parts[0] != "pxcodebank" or not all(parts[1:]):
        raise GenesisExportError(
            "MESH_TRACKER_GENESIS_RANKS_PROOF must be "
            "pxcodebank:<state_digest>:<lines>:<generation>:<run_id> "
            "(the state_digest every box's launch PXCODEBANK line carries, "
            "the number of such lines = the composer roster, and the launch "
            "identity whose logs were grepped)"
        )
    _tag, digest, lines_raw, generation, run_id = parts
    recomputed = expert_state_digest(snapshot)
    if digest != recomputed:
        raise GenesisExportError(
            f"attestation state_digest {digest!r} != this bank's PXCODEBANK "
            f"state_digest {recomputed}; the attestation is for another bank"
        )
    stamped = str((manifest.get("expert") or {}).get("state_digest", "") or "")
    if stamped and stamped != recomputed:
        raise GenesisExportError(
            f"manifest state_digest {stamped} != the bank's {recomputed}"
        )
    if generation != str(manifest.get("generation", "")):
        raise GenesisExportError(
            f"attestation generation {generation!r} != the export's "
            f"{manifest.get('generation')!r}"
        )
    if run_id != str(manifest.get("run_id", "")):
        raise GenesisExportError(
            f"attestation run_id {run_id!r} != the export's {manifest.get('run_id')!r}"
        )
    try:
        lines = int(lines_raw)
    except ValueError as exc:
        raise GenesisExportError(
            f"attestation line count {lines_raw!r} is not an int"
        ) from exc
    expert_block = manifest.get("expert") or {}
    roster = int(expert_block.get("owner_roster", 0) or 0)
    if roster < 1:
        raise GenesisExportError("the export manifest carries no expert roster")
    # One PXCODEBANK line per LAUNCHED rank: a box prints node_span lines,
    # and the logical roster may carry spare / parked slots that never
    # launched (51ef: 240 logical composers, 20 boxes x 8 ranks = 160
    # lines). The count must therefore be a positive whole number of
    # boxes' worth of lines that fits inside the roster -- never more
    # lines than composers, never a partial box.
    span = int(expert_block.get("node_span", 0) or 0)
    if lines < 1:
        raise GenesisExportError(
            f"attestation cites {lines} PXCODEBANK line(s): must be positive"
        )
    if lines > roster:
        raise GenesisExportError(
            f"attestation cites {lines} PXCODEBANK line(s): no larger than the "
            f"{roster}-composer roster (one line per launched rank)"
        )
    if span > 0 and lines % span != 0:
        raise GenesisExportError(
            f"attestation cites {lines} PXCODEBANK line(s): must be a multiple "
            f"of node_span {span} (every launched box prints one line per rank)"
        )
    return {
        "state_digest": recomputed, "lines": lines, "roster": roster,
        "node_span": span, "boxes": (lines // span) if span > 0 else None,
        "generation": generation, "run_id": run_id,
    }


def authenticate_sidecars(
    manifest: Mapping,
    export_dir: str | Path,
    *,
    shape: str | None = None,
    csrda_keys: str | None = None,
    tree_snapshot: str | None = None,
    tree_cadence: str | None = None,
    tree_layout: str | None = None,
) -> dict[str, object]:
    """Prove the pack exporter's sidecar inputs against the export manifest
    (Review genesis0 r1 blocker + r2 HIGH: renamed copies and an explicit
    cadence escaped).

    Under a genesis base EVERY consumed sidecar MUST be THE stamped member
    of its kind -- stamped basename + sha256 + bytes over the buffer that is
    then USED (returned deserialized: no second read) -- and MUST agree with
    the manifest's own identity blocks (shape: geometry / modulus / roster /
    span / layout_id; keys doc: source genesis-step0, commit_cid, shard =
    the stamped refs file's blake2b, generation / run / layout, step 0;
    tree snapshot: per-plane cadence; tree layout: the stamped layout doc).
    A renamed copy refuses (no "external" class); an explicit
    ``--tree-cadence`` refuses (the cadence comes from the stamped
    snapshot). Returns {input: verified object}; raises
    GenesisExportError."""
    export_dir = Path(export_dir).resolve()
    out: dict[str, object] = {}
    files = manifest.get("files") or {}
    if tree_cadence:
        raise GenesisExportError(
            "--tree-cadence is not accepted with a genesis base: the plane "
            f"cadence comes from the stamped {TREE_NAME} (--tree-snapshot)"
        )
    if shape:
        doc = load_stamped_json(manifest, shape, expected=SHAPE_NAME)
        expert = manifest.get("expert") or {}
        want = {
            "geometry": expert.get("geometry"),
            "owner_modulus": expert.get("owner_modulus"),
            "owner_roster": expert.get("owner_roster"),
            "node_span": expert.get("node_span"),
            "layout_id": manifest.get("layout_id"),
            # rsLoRA (2026-09-21): the stamped scaling must agree too (a pre-rsLoRA export carries neither)
            "adapter_scaling": expert.get("adapter_scaling", "classic"),
        }
        have = {k: doc.get(k, "classic" if k == "adapter_scaling" else None) for k in want}
        if have != want:
            raise GenesisExportError(
                f"{shape} disagrees with the export manifest's expert "
                f"identity ({have} vs {want})"
            )
        out["shape"] = doc
    if csrda_keys:
        doc = load_stamped_json(manifest, csrda_keys, expected=KEYS_NAME)
        refs_stamp = files.get(REFS_NAME) or {}
        problems = []
        if str(doc.get("source", "")) != GENESIS_STEP0_ORIGIN:
            problems.append("source is not genesis-step0")
        if str(doc.get("commit_cid", "")) != GENESIS_STEP0_CID:
            problems.append(f"commit_cid {doc.get('commit_cid')!r}")
        shard = doc.get("shard") or {}
        if str(shard.get("name", "")) != REFS_NAME or str(
            shard.get("blake2b", "")
        ) != str(refs_stamp.get("blake2b", "")):
            problems.append("shard is not the stamped refs file")
        for field_name in ("generation", "run_id", "layout_id"):
            if str(doc.get(field_name, "")) != str(manifest.get(field_name, "")):
                problems.append(f"{field_name} differs")
        if int(doc.get("completed_step", -1)) != 0:
            problems.append("completed_step != 0")
        if problems:
            raise GenesisExportError(
                f"{csrda_keys} is not bound to the export manifest: "
                + "; ".join(problems)
            )
        out["csrda_keys"] = doc
    if tree_snapshot:
        snapshot = load_stamped_tensor(manifest, tree_snapshot, expected=TREE_NAME)
        planes = (manifest.get("tree") or {}).get("planes") or {}
        have = {
            str(name): (int(plane["every"]), int(plane["fragments"]))
            for name, plane in dict(snapshot.get("planes") or {}).items()
        }
        want = {
            str(name): (int(spec["every"]), int(spec["fragments"]))
            for name, spec in planes.items()
        }
        if have != want:
            raise GenesisExportError(
                f"{tree_snapshot} plane cadence {have} != the export manifest's {want}"
            )
        out["tree_snapshot"] = snapshot
    if tree_layout:
        out["tree_layout"] = load_stamped_json(
            manifest, tree_layout, expected=TREE_LAYOUT_NAME
        )
    return out


def genesis_base_source(export_dir: str | Path) -> tuple[TensorSource, dict]:
    """The pack exporter's base-trunk source from a genesis export: the
    stamped trunk file (sha256 + bytes re-proved, per-tensor digest set
    recomputed against the manifest) as a TensorSource of generation
    ``manifest.generation`` at completed_step 0, source
    ``genesis-step0``. Returns (source, manifest)."""
    manifest = load_step0_manifest(export_dir)
    path = Path(export_dir) / TRUNK_NAME
    payload = load_stamped_tensor(manifest, path, expected=TRUNK_NAME)
    if not isinstance(payload, dict) or not payload:
        raise GenesisExportError(f"{path} is not a non-empty {{name: tensor}} dict")
    tensors = {}
    for name, value in payload.items():
        if not isinstance(value, torch.Tensor):
            raise GenesisExportError(f"{path}: {name!r} is not a tensor")
        tensors[str(name)] = value.detach().contiguous().clone()
    digest = tensors_digest(tensors)
    want = str((manifest.get("trunk") or {}).get("digest", ""))
    if digest != want:
        raise GenesisExportError(
            f"{path}: trunk digest {digest[:16]}.. != manifest {want[:16]}.."
        )
    source = TensorSource(
        tensors=tensors,
        origin=f"{GENESIS_STEP0_ORIGIN}:{path.name}@step0",
        generation=str(manifest["generation"]),
        completed_step=0,
        source=GENESIS_STEP0_ORIGIN,
        content_digest=digest,
    )
    return source, manifest
