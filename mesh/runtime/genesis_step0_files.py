"""Reader of a named step-zero genesis export: its file names, its manifest, its stamped tensors,
and the digest of a tensor set.

The trunk model of the current system is rebuilt from such an export
(``mesh/runtime/native_trunk_model.py``).  The tracker's exporter and pack builder
(``mesh/tracker/genesis_export.py``, ``mesh/tracker/pack_export.py``) write the same files and
import these names from here.
"""
from __future__ import annotations

import hashlib
import io
import json
from collections.abc import Mapping
from pathlib import Path

import torch

from mesh.runtime.fleet_generation import run_id_matches_generation
from mesh.tracker.roots import tensor_state_bytes

GENESIS_STEP0_ORIGIN = "genesis-step0"

EXPORT_SCHEMA = 1
EXPORT_KIND = "mesh-tracker-genesis-step0"
MANIFEST_NAME = "GENESIS_STEP0.json"
REFS_NAME = "refs_step0.pt"
MOMENTUM_NAME = "momentum_step0.pt"
KEYS_NAME = "csrda_keys_step0.json"
BANKS_NAME = "banks_step0.pt"
TREE_NAME = "tree_step0.pt"
TREE_LAYOUT_NAME = "tree_layout_step0.json"
TRUNK_NAME = "trunk_step0.pt"
SHAPE_NAME = "shape_step0.json"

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


class GenesisExportError(RuntimeError):
    """The live state is not a step-0 genesis, or the export dir is unusable."""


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


def load_stamped_tensor(
    manifest: Mapping, path: str | Path, *, expected: str | None = None
):
    """The verified buffer deserialized with torch (weights_only)."""
    data = load_stamped_member(manifest, path, expected=expected)
    return torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)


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
