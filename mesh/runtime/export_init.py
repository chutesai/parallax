"""Continued pretraining from a compact weights-only export: the fleet init bundle.

USER requirement (2026-09-12): take a consolidated model that is being used for
benchmarks (an hourly compact export of the relay_b model-save service,
``mesh.runtime.relay_model_export.export_compact_model``) and restart the
ENTIRE run as continued pretraining from that shared base -- owners AND
learners, cold, on a NEW generation / launch id, with a fresh optimizer and a
fresh warmup. Exact optimizer continuation is explicitly NOT required; exact
WEIGHT continuation is.

Two halves live here so the trainer and the ops tooling read one definition:

``build_bundle`` (ops side, ``ops/fleet/export_init.py``) turns a verified
compact export into a self-contained directory::

    <bundle>/bundle.json              schema, lineage binding, sha256 of every file
    <bundle>/export/                  the compact export VERBATIM (manifest.json,
                                      relay_pack/, packed_experts/, coverage.json,
                                      layouts.json, indexer.bundle, constants,
                                      model_config.json)
    <bundle>/genesis/                 trunk-genesis-v1 for the NEW run id
                                      (ops/a1/genesis_manifest.py): the export's
                                      24 trunk publications as pub_000.bf16 ..
                                      with their digests and merge-class layouts,
                                      plus model_config.json / export_coverage.json
                                      bound the way the trainer's genesis census
                                      binds them -- what the relay homes and the
                                      pack producer boot from
    <bundle>/genesis_reference.json   verify_genesis.py-compatible reference
                                      ({"files": {pub: {size, sha256}}})

``ExportInit`` (trainer side, ``MESH_INIT_FROM_EXPORT=<bundle>``) lands the
export's weights into a freshly constructed model BEFORE anything else reads
them: trunk fragments -> the trunk parameters (through the coverage's name
aliases and split-tensor reassembly), the committed indexer bundle -> the
indexer factors, hashed constants -> their buffers, and every expert frame ->
the routed-expert parameters. Everything downstream then behaves exactly as a
seed-genesis start: the offload install quantizes the expert parameters into
masters (owners) and ternary banks (everyone), the genesis box exports the
trunk genesis, owners publish their boot census keyframes.

Expert weights are landed as a uniformly scaled LATENT ``codes * s`` with
``s ~ alpha / density`` (density = the fraction of nonzero trits of the
matrix), not as the decoded value ``codes * alpha``: the production requantize
is absmean (``alpha' = mean(|W|)``, mesh/model/moe_offload.py
``_ternary_quantize_master``), so the decoded value would requantize to
``alpha * density`` -- a silent ~0.6x rescale of every expert on every rank at
install. The codes are reproduced for any ``s >= alpha`` (``|codes| / density
>= 1`` rounds to +-1); the scale ``s`` is searched over a few fp32 ulps around
``alpha / density`` with the production quantizer itself as the oracle
(``exact_latent_scale``) and the candidate whose fp32 absmean lands closest to
the export's alpha is taken. Alpha is NOT bit-exact in general: the fp32
reduction's rounding granularity is coarser than one ulp of alpha, so the
achievable values can straddle it (0.5 -> 0.49999997 / 0.50000006 on a 128-
element matrix; a 256-element pair8 projection measured two ulps off). The
miss is measured as the integer distance between the two fp32 bit patterns
(``fp32_ulps``), is refused beyond ``LATENT_ALPHA_MAX_ULPS`` (8: ~1e-6
relative, far below bf16 resolution) and the receipt reports ``alpha_exact``
(bitwise), ``alpha_closest`` (within the bound) and ``alpha_max_ulps`` (the
worst landed projection). The first owner fold re-derives every alpha from
its master anyway, so an ulp-level alpha is not an invariant training could
keep. An all-zero projection stays zero: its alpha becomes the quantizer floor
whatever the latent, the export's alpha for it is immaterial, and it is
counted apart (``alpha_zero_density``), never as exact. The latent is kept in fp32 on the expert
parameter (``MESH_INIT_FROM_EXPORT_FP32_LATENT``, sealed 1) because the
offload install reads ``.float()``; a bf16 latent would carry a 2^-9 relative
alpha error and is only for non-offload runs. The latent's MAGNITUDE (how far
each trit sits from flipping) is an assumption: the export holds no fp32
masters.

Fences (all fail closed):
  * the bundle's ``bundle_sha256`` must equal the sealed
    ``MESH_INIT_FROM_EXPORT_SHA256``; run id / generation / run epoch and the
    model config sha256 must equal the trainer's;
  * no join / promote / pack / stage-seam / resume mode may be combined with it
    (``export_init_contract``);
  * every coverage tensor except the explicit inference-policy lane must be
    landed (strict, ``apply_to_model``);
  * after the trunk learner exists, its version-0 digests AND layouts (keys,
    shapes, merge classes) must equal the bundle's genesis
    (``verify_learner_genesis``) -- the relay homes and the pack producer boot
    from the same genesis, so a box whose v0 differs never offers.
"""
from __future__ import annotations

import datetime as _dt
import hashlib
import importlib
import importlib.util
import json
import math
import os
from pathlib import Path
import shutil
from typing import Any, Callable, Mapping

BUNDLE_SCHEMA = "mesh-export-init-bundle:1"
BUNDLE_MANIFEST = "bundle.json"
EXPORT_SUBDIR = "export"
GENESIS_SUBDIR = "genesis"
GENESIS_REFERENCE = "genesis_reference.json"
GENESIS_REFERENCE_SCHEMA = "mesh-genesis-reference:1"
GENESIS_ORIGIN = "compact_export"
GENESIS_ORIGIN_SEED = "seed"

ENV_BUNDLE = "MESH_INIT_FROM_EXPORT"
ENV_BUNDLE_SHA = "MESH_INIT_FROM_EXPORT_SHA256"
ENV_MODEL_CONFIG_SHA = "MESH_INIT_FROM_EXPORT_MODEL_CONFIG_SHA256"
ENV_FP32_LATENT = "MESH_INIT_FROM_EXPORT_FP32_LATENT"
ENV_GENESIS_ORIGIN = "MESH_TRUNK_GENESIS_ORIGIN"
ENV_GENESIS_SHA = "MESH_TRUNK_GENESIS_SHA256"
SEALED_BOX_ENV = (ENV_BUNDLE, ENV_BUNDLE_SHA, ENV_MODEL_CONFIG_SHA, ENV_GENESIS_ORIGIN, ENV_GENESIS_SHA)

# Boot modes that carry their own weights-source semantics; none may combine
# with an export init (each one is a positive-start-step mode; export init is a
# cold start of the whole fleet at step 0).
FORBIDDEN_WITH_EXPORT_INIT: dict[str, str] = {
    "MESH_LEARNER_JOIN": "1",
    "MESH_OWNER_PROMOTE": "1",
    "MESH_JOIN_ANY_STEP": "1",
    "MESH_JOIN_PACK_V2": "1",
    "MESH_STAGE_SEAM": "1",
}


class ExportInitError(RuntimeError):
    """The bundle, its binding or the model it is applied to is not acceptable."""


def box_bundle_dir(generation: str) -> str:
    """Where the ceremony ships the bundle on every GPU box (sealed into
    ``MESH_INIT_FROM_EXPORT``)."""
    return f"/opt/parallax/init_export_{generation}"


def relay_genesis_dir(generation: str) -> str:
    """Where the relay homes / pack producer read the genesis
    (``MESH_TRUNK_GENESIS_DIR``, ops/a1/release_bundle.py)."""
    return f"/opt/parallax/trunk_genesis_{generation}"


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------

def canonical_json(value) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path, chunk: int = 8 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            block = f.read(chunk)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def genesis_digests_sha256(digests: Mapping) -> str:
    """sha256 over ``{fragment: digest}`` (the publication digests only)."""
    return sha256_bytes(canonical_json({str(int(p)): str(d) for p, d in dict(digests).items()}))


def genesis_identity_sha256(manifest: Mapping) -> str:
    """The SEALED identity of a genesis (``MESH_TRUNK_GENESIS_SHA256``): the
    publication digests AND the layouts (keys, offsets, shapes, merge classes)
    AND the protocol settings (fragments, H, block_size, value_bits). The
    publication digest alone does not cover merge classes, so a relay manifest
    with a flipped ``cls`` would pass a digest-only check."""
    layouts = {}
    for p, layout in dict(manifest["layouts"]).items():
        rows = sorted(list(layout["keys"]), key=lambda r: int(r["offset"]))
        layouts[str(int(p))] = {"numel": int(layout["numel"]),
                                "keys": [[str(r["key"]), int(r["offset"]), int(r["numel"]), [int(s) for s in r["shape"]], str(r["cls"])] for r in rows]}
    doc = {"digests": {str(int(p)): str(d) for p, d in dict(manifest["digests"]).items()}, "layouts": layouts,
           "fragments": int(manifest["fragments"]), "H": int(manifest.get("H", 24)),
           "block_size": int(manifest.get("block_size", 4096)), "value_bits": int(manifest.get("value_bits", 4))}
    return sha256_bytes(canonical_json(doc))


def model_config_sha256(config) -> str:
    """Hash the canonical model_config.json bytes emitted by the export writer."""
    from dataclasses import asdict, is_dataclass
    from mesh.model.config import MeshModelConfig, model_config_payload

    doc = (model_config_payload(config) if isinstance(config, MeshModelConfig)
           else asdict(config) if is_dataclass(config) else dict(config))
    return sha256_bytes(canonical_json(doc))


def _genesis_manifest_module():
    """``ops/a1/genesis_manifest.py``: ``ops`` is not an installed package, so
    fall back to loading the file relative to this tree (the trainer's own
    resolver, scripts/experiment_local_parallax_c_sweep.py)."""
    try:
        return importlib.import_module("ops.a1.genesis_manifest")
    except ImportError:
        pass
    path = Path(__file__).resolve().parents[2] / "ops" / "a1" / "genesis_manifest.py"
    if not path.exists():
        raise ExportInitError("ops/a1/genesis_manifest.py is not available next to this tree")
    spec = importlib.util.spec_from_file_location("ops_a1_genesis_manifest", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _write_atomic(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name("." + path.name + ".tmp")
    with open(tmp, "wb") as fh:
        fh.write(data)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def _link_or_copy(source: Path, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        target.unlink()
    try:
        os.link(source, target)
    except OSError:
        shutil.copyfile(source, target)
    with open(target, "rb") as f:
        os.fsync(f.fileno())


def _safe_relative(root: Path, relative: str) -> Path:
    path = root / relative
    if Path(relative).is_absolute() or ".." in Path(relative).parts or path.is_symlink():
        raise ExportInitError("unsafe bundle path: " + relative)
    return path


def bundle_sha256(doc: Mapping) -> str:
    body = {k: v for k, v in dict(doc).items() if k != "bundle_sha256"}
    return sha256_bytes(canonical_json(body))


# --------------------------------------------------------------------------
# layouts: the export's layouts.json -> genesis ManifestLayouts with classes
# --------------------------------------------------------------------------

def layouts_from_export(export_dir: Path, *, reference_genesis: Path | None = None) -> tuple[dict[int, Any], dict]:
    """``{fragment: ManifestLayout}`` for the export's trunk and the source of
    the merge classes. Classes come from the export's ``layouts.json`` when the
    exporter recorded them (``relay_model_export.layout_document``), else from a
    reference trunk-genesis-v1 manifest (the generation the export was taken
    from) whose layouts must match the export's keys/shapes exactly."""
    gm = _genesis_manifest_module()
    export_dir = Path(export_dir)
    rows = json.loads((export_dir / "layouts.json").read_text())
    reference = None
    if reference_genesis is not None:
        ref_path = Path(reference_genesis)
        reference = gm.load_manifest(ref_path if ref_path.is_dir() else ref_path.parent)
    layouts: dict[int, Any] = {}
    sources: dict[str, str] = {}
    for p_str, row in rows.items():
        p = int(p_str)
        if int(row.get("fragment_id", p)) != p:
            raise ExportInitError(f"layouts.json fragment id mismatch for {p}")
        key_order = [str(k) for k in row["key_order"]]
        shapes = [tuple(int(s) for s in shape) for shape in row["shapes"]]
        numel = int(row["numel"])
        numels = [int(math.prod(s)) if s else 1 for s in shapes]
        offsets = row.get("offsets")
        if offsets is None:
            offsets, off = [], 0
            for n in numels:
                offsets.append(off)
                off += n
        offsets = [int(o) for o in offsets]
        if sum(numels) != numel or offsets != [sum(numels[:i]) for i in range(len(numels))]:
            raise ExportInitError(f"layouts.json fragment {p}: keys do not tile the fragment")
        classes = row.get("classes")
        if reference is not None:
            # A supplied reference is ALWAYS cross-checked: keys, shapes, numel and (when the export
            # recorded them) the classes must agree, whichever source the classes are taken from.
            if p >= int(reference["fragments"]):
                raise ExportInitError(f"reference genesis has no fragment {p}")
            ref = gm.layout_of(reference, p)
            if list(ref.key_order) != key_order or list(ref.shapes) != shapes or int(ref.numel) != numel:
                raise ExportInitError(f"reference genesis layout differs from the export's for fragment {p}")
            if classes is not None and [str(c) for c in classes] != [ref.class_of(k) for k in key_order]:
                raise ExportInitError(f"reference genesis merge classes differ from the export's for fragment {p}")
        if classes is not None:
            classes = [str(c) for c in classes]
            if len(classes) != len(key_order):
                raise ExportInitError(f"layouts.json fragment {p}: classes/keys length mismatch")
            sources[str(p)] = "export_layouts"
        elif reference is not None:
            classes = [ref.class_of(k) for k in key_order]
            sources[str(p)] = "reference_genesis"
        else:
            raise ExportInitError(
                "the export's layouts.json carries no merge classes; pass the reference genesis "
                "(the generation the export was taken from: /opt/parallax/trunk_genesis_<gen>) "
                "so every key's rda|avg class is copied from the sealed layout")
        layouts[p] = gm.ManifestLayout({
            "fragment_id": p, "numel": numel,
            "keys": [{"key": k, "offset": o, "numel": n, "shape": list(s), "cls": c}
                     for k, o, n, s, c in zip(key_order, offsets, numels, shapes, classes)],
        })
    if sorted(layouts) != list(range(len(layouts))):
        raise ExportInitError("layouts.json must name fragments 0..P-1")
    meta = {"classes_source": sources}
    if reference is not None:
        meta.update({"reference_run_id": reference["run_id"], "reference_fragments": int(reference["fragments"]),
                     "H": int(reference.get("H", 24)), "block_size": int(reference.get("block_size", 4096)),
                     "value_bits": int(reference.get("value_bits", 4)),
                     "reference_manifest_sha256": sha256_file(Path(reference["_dir"]) / gm.MANIFEST_NAME)})
    return layouts, meta


def _export_source_bytes(export_dir: Path, export_manifest: Mapping):
    """The ``source_bytes(row)`` accessor over a compact export: trunk rows are
    hardlinked pack blobs, expert rows are reconstructed from their pair-packed
    frame; every byte is bound to the relay-pack manifest row."""
    from mesh.runtime.pack_producer import PackError
    from mesh.runtime.relay_model_export import unpack_compact_expert_frame

    packed = dict(export_manifest.get("packed_experts", {}))
    pack_dir = Path(export_dir) / "relay_pack"

    def source_bytes(row):
        if row["path"] in packed:
            raw = unpack_compact_expert_frame(_safe_relative(Path(export_dir), packed[row["path"]]).read_bytes())
        else:
            path = _safe_relative(pack_dir, row["path"])
            raw = path.read_bytes()
        if len(raw) != int(row["nbytes"]) or sha256_bytes(raw) != row["sha256"]:
            raise PackError("pack blob identity mismatch: " + row["path"])
        return raw

    return source_bytes


# --------------------------------------------------------------------------
# bundle build
# --------------------------------------------------------------------------

def build_bundle(export_dir, out_dir, *, run_id: str, generation: str, run_epoch: int = 0,
                 reference_genesis=None, H: int | None = None, block_size: int | None = None,
                 value_bits: int | None = None, data_authority: Mapping | None = None,
                 census: str = "auto", home_map_binding: Mapping | None = None,
                 log: Callable[[str], Any] = print) -> dict:
    """Verify a compact export end to end and emit the fleet init bundle for
    the NEW lineage ``run_id`` / ``generation`` / ``run_epoch``.

    ``home_map_binding``: the sealed trunk home map binding of the NEW lineage
    (``trunk_home_map.home_map_document(run_epoch, env=<the release's sealed
    env>)``), written into the genesis manifest and recorded in bundle.json;
    every box and home validates the manifest against that recorded value.

    ``census``: ``auto`` cross-checks the export's coverage against a fresh
    meta census of the model config when the qualified model backend imports
    here (recorded either way), ``require`` refuses when it cannot, ``skip``
    never tries. ``data_authority`` is recorded verbatim (informational: the
    cursor / served-token base the operator derived; the authority is sealed
    separately through gen_prod_wrappers).
    """
    import torch

    from mesh.runtime.pack_producer import validate_manifest_document
    from mesh.runtime.relay_model_export import verify_compact_export

    gm = _genesis_manifest_module()
    export_dir, out_dir = Path(export_dir).resolve(), Path(out_dir)
    if not run_id or not generation:
        raise ExportInitError("run_id and generation are required")
    if out_dir.exists():
        raise ExportInitError(f"bundle destination exists: {out_dir}")
    if census not in ("auto", "require", "skip"):
        raise ExportInitError("census must be auto|require|skip")
    log(f"export_init: verifying compact export {export_dir}")
    export_manifest = verify_compact_export(export_dir)   # full streaming verification
    coverage = json.loads((export_dir / "coverage.json").read_text())
    pack_manifest = validate_manifest_document(json.loads((export_dir / "relay_pack" / "manifest.json").read_text()),
                                               run_id=export_manifest["run_id"], generation=export_manifest["generation"])
    if pack_manifest["manifest_sha256"] != export_manifest["pack_manifest_sha256"]:
        raise ExportInitError("export relay pack manifest binding mismatch")
    if not export_manifest.get("payload_files", {}).get("model_config.json"):
        raise ExportInitError("the export carries no model_config.json: the bundle needs the exact config bytes")
    config_bytes = (export_dir / "model_config.json").read_bytes()
    if sha256_bytes(config_bytes) != export_manifest["model_config_sha256"]:
        raise ExportInitError("export model config identity mismatch")
    if run_id == export_manifest["run_id"] or generation == export_manifest["generation"]:
        raise ExportInitError("the bundle must name a NEW run id AND a NEW generation (the export's lineage is the discarded "
                              "run; generation-keyed relay/box paths must not be reused)")
    layouts, layout_meta = layouts_from_export(export_dir, reference_genesis=reference_genesis)
    if set(layouts) != {int(p) for p in pack_manifest["trunk"]}:
        raise ExportInitError("layouts.json and the relay pack name different trunk fragments")
    H = int(H if H is not None else layout_meta.get("H", 24))
    block_size = int(block_size if block_size is not None else layout_meta.get("block_size", 4096))
    value_bits = int(value_bits if value_bits is not None else layout_meta.get("value_bits", 4))

    source_bytes = _export_source_bytes(export_dir, export_manifest)
    from mesh.runtime.pack_producer import _decode_absolute, wire_dtype_of

    pubs, digests = {}, {}
    for p in sorted(layouts):
        row = pack_manifest["trunk"][str(p)]
        flat = _decode_absolute(layouts[p], source_bytes(row)).reshape(-1)   # dtype as written (bf16, or fp32 family)
        digest = gm._digest_of(flat, layouts[p])
        if digest != row["digest"]:
            raise ExportInitError(f"fragment {p}: digest of the export bytes {digest[:16]} != pack manifest {row['digest'][:16]}")
        pubs[p], digests[p] = flat, digest
    log(f"export_init: {len(pubs)} trunk fragments digest-verified against the relay pack")

    tmp = out_dir.with_name("." + out_dir.name + ".building")
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    try:
        # 1. the export, verbatim (hardlinks when possible)
        export_out = tmp / EXPORT_SUBDIR
        names = ["manifest.json", *export_manifest["payload_files"].keys()]
        for name in names:
            _link_or_copy(_safe_relative(export_dir, name), _safe_relative(export_out, name))
        # 2. the genesis for the new lineage
        genesis_out = tmp / GENESIS_SUBDIR
        origin = {
            "kind": GENESIS_ORIGIN, "export_manifest_sha256": sha256_file(export_dir / "manifest.json"),
            "source_run_id": export_manifest["run_id"], "source_generation": export_manifest["generation"],
            "pack_manifest_sha256": pack_manifest["manifest_sha256"],
            "trunk_versions": {str(p): int(pack_manifest["trunk"][str(p)]["version"]) for p in sorted(layouts)},
            "classes_source": layout_meta["classes_source"],
        }
        if "reference_manifest_sha256" in layout_meta:
            origin["reference_manifest_sha256"] = layout_meta["reference_manifest_sha256"]
        gm.write_manifest(genesis_out, run_id=run_id, run_epoch=int(run_epoch), layouts=layouts, pubs=pubs,
                          digests=digests, H=H, block_size=block_size, value_bits=value_bits,
                          extra={"origin": origin, "code_version": os.environ.get("MESH_CODE_VERSION", "")},
                          home_map_binding=home_map_binding)
        del pubs
        # 3. the census sidecar the trainer's genesis export writes, bound the same way
        new_coverage = _with_logit_scale_bound(dict(coverage, run_id=run_id, generation=generation), log=log)
        census_note = _census_check(config_bytes, new_coverage, run_id=run_id, generation=generation, mode=census, log=log)
        _write_atomic(genesis_out / "model_config.json", config_bytes)
        _write_atomic(genesis_out / "export_coverage.json", canonical_json(new_coverage))
        manifest_doc = json.loads((genesis_out / gm.MANIFEST_NAME).read_text())
        manifest_doc["model_export_metadata"] = dict(
            schema=1, generation=generation, model_config_sha256=export_manifest["model_config_sha256"],
            files={name: dict(size=(genesis_out / name).stat().st_size, sha256=sha256_file(genesis_out / name))
                   for name in ("model_config.json", "export_coverage.json")})
        _write_atomic(genesis_out / gm.MANIFEST_NAME, json.dumps(manifest_doc, indent=1, sort_keys=True).encode())
        genesis_doc = gm.load_manifest(genesis_out)
        # 4. the verify_genesis.py reference (pub files only, like the ceremony's)
        pub_files = {name: dict(size=(genesis_out / name).stat().st_size, sha256=sha256_file(genesis_out / name))
                     for name in genesis_doc["pub_files"].values()}
        _write_atomic(tmp / GENESIS_REFERENCE, canonical_json(dict(
            schema=GENESIS_REFERENCE_SCHEMA, run_id=run_id, generation=generation, files=pub_files,
            digests={str(p): d for p, d in sorted(digests.items())})))
        # 5. bundle manifest, last
        files = {}
        for path in sorted(p for p in tmp.rglob("*") if p.is_file()):
            files[str(path.relative_to(tmp))] = dict(size=path.stat().st_size, sha256=sha256_file(path))
        expert_versions = [int(r["base_version"]) for r in pack_manifest["experts"].values()]
        doc = {
            "schema": BUNDLE_SCHEMA,
            "created_at": _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "run_id": run_id, "generation": generation, "run_epoch": int(run_epoch),
            "model_config_sha256": export_manifest["model_config_sha256"],
            "source": {
                "export_dir_name": export_dir.name, "export_schema": export_manifest["schema"],
                "export_manifest_sha256": origin["export_manifest_sha256"],
                "run_id": export_manifest["run_id"], "generation": export_manifest["generation"],
                "pack_manifest_sha256": pack_manifest["manifest_sha256"],
                "coverage_sha256": export_manifest["coverage_sha256"],
                "trunk_versions": {"min": min(origin["trunk_versions"].values()), "max": max(origin["trunk_versions"].values())},
                "expert_frames": len(pack_manifest["experts"]),
                "expert_versions": {"min": min(expert_versions) if expert_versions else None,
                                    "max": max(expert_versions) if expert_versions else None},
                "expert_source_step_max": max((int(r.get("source_step", -1)) for r in pack_manifest["experts"].values()), default=-1),
                "indexer": [dict(version=s["version"], term=s["term"]) for s in export_manifest["sources"].values() if s.get("lane") == "indexer"],
            },
            "genesis": {
                "manifest_sha256": sha256_file(genesis_out / gm.MANIFEST_NAME),
                "digests": {str(p): d for p, d in sorted(digests.items())},
                "digests_sha256": genesis_digests_sha256(digests),
                "identity_sha256": genesis_identity_sha256(genesis_doc),
                "fragments": len(digests), "H": H, "block_size": block_size, "value_bits": value_bits,
                "classes_source": layout_meta["classes_source"],
                "reference_manifest_sha256": layout_meta.get("reference_manifest_sha256"),
                "census": census_note,
                "home_map_digest": str((home_map_binding or {}).get("home_map_digest", "") or ""),
                "home_map": dict((home_map_binding or {}).get("home_map", {}) or {}),
            },
            "data_authority": dict(data_authority) if data_authority else None,
            "files": files,
        }
        doc["bundle_sha256"] = bundle_sha256(doc)
        _write_atomic(tmp / BUNDLE_MANIFEST, json.dumps(doc, indent=1, sort_keys=True).encode())
        os.rename(tmp, out_dir)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    log(f"export_init: bundle {out_dir} sha256 {doc['bundle_sha256'][:16]} ({len(files)} files)")
    return doc


def _with_logit_scale_bound(coverage: dict, *, log) -> dict:
    """The NEW lineage's logit-scale bound in the genesis coverage: the source export's
    bound (inference_policy.logit_scale_max) belongs to the discarded run; the new run
    exports under its own sealed MESH_LOGIT_SCALE_MAX -- read from this builder's env,
    exactly as the fresh census (``_census_check``) and the genesis box's census read
    it. Unchanged (same dict) when the two already agree, e.g. neither sets a bound."""
    from mesh.model.norm_gain import LOGIT_SCALE_MAX_POLICY_KEY, LogitScaleControl, is_logit_scale_name

    policy = coverage.get("inference_policy")
    new_max = LogitScaleControl.from_env().max_scale
    if new_max is not None and not any(is_logit_scale_name(n) for n in coverage.get("tensors", {})):
        raise ExportInitError("MESH_LOGIT_SCALE_MAX is set but the export's model has no learnable logit scale")
    if not policy or policy.get(LOGIT_SCALE_MAX_POLICY_KEY) == new_max:
        return coverage
    policy = {k: v for k, v in policy.items() if k != LOGIT_SCALE_MAX_POLICY_KEY}
    if new_max is not None:
        policy[LOGIT_SCALE_MAX_POLICY_KEY] = float(new_max)
    log(f"export_init: genesis coverage logit-scale bound {coverage['inference_policy'].get(LOGIT_SCALE_MAX_POLICY_KEY)} "
        f"(source export) -> {new_max} (this lineage's MESH_LOGIT_SCALE_MAX)")
    return dict(coverage, inference_policy=policy)


def check_logit_scale_binding(bundle_dir, env: Mapping[str, str]) -> float | None:
    """The bundle genesis coverage's logit-scale bound must be the launch's sealed
    MESH_LOGIT_SCALE_MAX (``_with_logit_scale_bound`` took it from the builder's env):
    a bundle built without the sealed env is refused at preflight / boot, not after the
    fleet exports under the wrong policy. Returns the bound (None = none sealed)."""
    from mesh.model.norm_gain import LOGIT_SCALE_MAX_POLICY_KEY, LogitScaleControl

    coverage = json.loads((Path(bundle_dir) / GENESIS_SUBDIR / "export_coverage.json").read_text())
    recorded = (coverage.get("inference_policy") or {}).get(LOGIT_SCALE_MAX_POLICY_KEY)
    sealed = LogitScaleControl.from_env(env).max_scale
    if recorded != sealed:
        raise ExportInitError(f"bundle genesis coverage logit_scale_max={recorded} != sealed MESH_LOGIT_SCALE_MAX={sealed} "
                              "(rebuild the bundle with the launch's sealed env)")
    return sealed


def _census_check(config_bytes: bytes, coverage: Mapping, *, run_id: str, generation: str, mode: str, log) -> dict:
    """Cross-check the export's coverage (rewritten to the new lineage) against
    a fresh meta census of the model config: the genesis box will write exactly
    that census next to its export and the ceremony compares the two."""
    if mode == "skip":
        return {"checked": False, "note": "skipped by request"}
    try:
        from ops.fleet.export_model_census import generate

        attention_mode = (coverage.get("inference_policy") or {}).get("attention_mode", "dense")
        fresh = generate(config_bytes, run_id=run_id, generation=generation, attention_mode=attention_mode)
    except Exception as exc:  # noqa: BLE001 - the backend may be absent off the qualified runtime
        if mode == "require":
            raise ExportInitError(f"model census unavailable here: {type(exc).__name__}: {exc}") from exc
        note = {"checked": False, "note": f"census unavailable here: {type(exc).__name__}: {str(exc)[:160]}"}
        log("export_init: " + note["note"])
        return note
    if canonical_json(fresh) != canonical_json(coverage):
        differing = sorted(k for k in set(fresh) | set(coverage) if fresh.get(k) != coverage.get(k))
        if differing == ["inference_policy"] and _legacy_router_bias_policy_only(fresh, coverage):
            # A delta export (retired zero-fill router bias policy, LAUNCH_CEREMONY
            # row 131) seeding an epsilon genesis: its adaptive biases are zero and
            # the router_avg family averages them from the first round; the fresh
            # census carries the averaged policy the new generation exports.
            note = {"checked": True, "note": "legacy zero-fill router bias policy (delta export) accepted: "
                                             "the new generation averages the bias on the router family"}
            log("export_init: " + note["note"])
            return note
        raise ExportInitError("the export's coverage differs from a fresh census of its model config: " + ",".join(differing))
    return {"checked": True, "note": "fresh meta census equals the export coverage"}


def _legacy_router_bias_policy_only(fresh: Mapping, coverage: Mapping) -> bool:
    """True when the two coverages differ only by the retired zero-fill router
    bias policy of a router_avg export (the adaptive biases listed as derived
    zero state instead of trunk tensors)."""
    from mesh.runtime.relay_model_export import PackError, ROUTER_BIAS_LEGACY_ZERO_FILL, router_bias_policy

    fresh_policy = dict(fresh.get("inference_policy") or {})
    legacy_policy = dict(coverage.get("inference_policy") or {})
    try:
        if router_bias_policy(fresh_policy) != "averaged" or router_bias_policy(legacy_policy) != "zero_filled":
            return False
    except PackError:
        return False
    adaptive = sorted(set(legacy_policy.get("quantile_unused_zero_bias", [])) - set(fresh_policy.get("quantile_unused_zero_bias", [])))
    if not adaptive or any(not name.endswith(".expert_bias") or name not in fresh.get("tensors", {}) for name in adaptive):
        return False
    as_legacy = dict(fresh_policy, router_bias_source=ROUTER_BIAS_LEGACY_ZERO_FILL,
                     quantile_unused_zero_bias=sorted(fresh_policy.get("quantile_unused_zero_bias", []) + adaptive))
    as_legacy.pop("router_bias_policy", None)
    legacy_norm = dict(legacy_policy, quantile_unused_zero_bias=sorted(legacy_policy.get("quantile_unused_zero_bias", [])))
    legacy_norm.pop("router_bias_policy", None)
    return canonical_json(as_legacy) == canonical_json(legacy_norm)


# --------------------------------------------------------------------------
# bundle read / verify
# --------------------------------------------------------------------------

def bundle_home_map_binding(doc: Mapping) -> dict | None:
    """The trunk home map binding bundle.json recorded at build time (None for
    a bundle built before the binding existed: nothing to check)."""
    genesis = doc.get("genesis") or {}
    if "home_map_digest" not in genesis:
        return None
    return {"home_map_digest": str(genesis.get("home_map_digest") or "")}


def load_bundle(bundle_dir) -> dict:
    bundle_dir = Path(bundle_dir)
    path = bundle_dir / BUNDLE_MANIFEST
    try:
        doc = json.loads(path.read_text())
    except (OSError, ValueError) as exc:
        raise ExportInitError(f"cannot read {path}: {exc}") from exc
    if doc.get("schema") != BUNDLE_SCHEMA:
        raise ExportInitError(f"{path}: schema {doc.get('schema')!r} != {BUNDLE_SCHEMA!r}")
    for key in ("run_id", "generation", "run_epoch", "model_config_sha256", "source", "genesis", "files", "bundle_sha256"):
        if key not in doc:
            raise ExportInitError(f"{path}: missing {key!r}")
    if bundle_sha256(doc) != doc["bundle_sha256"]:
        raise ExportInitError(f"{path}: bundle_sha256 does not match its content")
    return doc


def verify_bundle(bundle_dir, *, expected_sha256: str | None = None, deep: bool = False,
                  log: Callable[[str], Any] | None = None) -> dict:
    """Every listed file present with its size and sha256, the export and the
    genesis bound to the manifest, lineage coherent; ``deep`` additionally
    re-runs the streaming export verification and re-derives every genesis
    digest from the export bytes."""
    bundle_dir = Path(bundle_dir).resolve()
    if bundle_dir.is_symlink():
        raise ExportInitError("symlink bundle directory")
    doc = load_bundle(bundle_dir)
    if expected_sha256 and doc["bundle_sha256"] != str(expected_sha256):
        raise ExportInitError(f"bundle sha256 {doc['bundle_sha256'][:16]} != expected {str(expected_sha256)[:16]}")
    for relative, row in doc["files"].items():
        path = _safe_relative(bundle_dir, relative)
        if not path.is_file():
            raise ExportInitError("bundle file missing: " + relative)
        if path.stat().st_size != int(row["size"]) or sha256_file(path) != row["sha256"]:
            raise ExportInitError("bundle file identity mismatch: " + relative)
    required = {f"{EXPORT_SUBDIR}/manifest.json", f"{EXPORT_SUBDIR}/coverage.json", f"{EXPORT_SUBDIR}/layouts.json",
                f"{EXPORT_SUBDIR}/relay_pack/manifest.json", f"{EXPORT_SUBDIR}/model_config.json",
                f"{GENESIS_SUBDIR}/manifest.json", f"{GENESIS_SUBDIR}/model_config.json",
                f"{GENESIS_SUBDIR}/export_coverage.json", GENESIS_REFERENCE}
    missing = sorted(required - set(doc["files"]))
    if missing:
        raise ExportInitError("bundle lacks " + ",".join(missing))
    export_dir = bundle_dir / EXPORT_SUBDIR
    export_manifest = json.loads((export_dir / "manifest.json").read_text())
    if export_manifest.get("schema") != "mesh-relay-compact-export:1":
        raise ExportInitError("bundle export is not a compact export")
    if sha256_file(export_dir / "manifest.json") != doc["source"]["export_manifest_sha256"]:
        raise ExportInitError("bundle export manifest is not the one the bundle was built from")
    if export_manifest["model_config_sha256"] != doc["model_config_sha256"]:
        raise ExportInitError("bundle model config identity differs from the export's")
    for name in list(export_manifest.get("payload_files", {})):
        if f"{EXPORT_SUBDIR}/{name}" not in doc["files"]:
            raise ExportInitError("bundle lacks export payload " + name)
    gm = _genesis_manifest_module()
    try:
        genesis = gm.load_manifest(bundle_dir / GENESIS_SUBDIR, home_map_binding=bundle_home_map_binding(doc))
    except gm.GenesisManifestError as exc:
        raise ExportInitError("bundle genesis manifest refused: " + str(exc)) from exc
    if genesis["run_id"] != doc["run_id"] or int(genesis["run_epoch"]) != int(doc["run_epoch"]):
        raise ExportInitError("bundle genesis lineage differs from bundle.json")
    if (genesis.get("origin") or {}).get("kind") != GENESIS_ORIGIN:
        raise ExportInitError("bundle genesis does not declare the compact_export origin")
    if genesis["origin"].get("export_manifest_sha256") != doc["source"]["export_manifest_sha256"]:
        raise ExportInitError("bundle genesis was derived from another export")
    if gm.manifest_digests(genesis) != {int(p): d for p, d in doc["genesis"]["digests"].items()}:
        raise ExportInitError("bundle genesis digests differ from bundle.json")
    if genesis_digests_sha256(doc["genesis"]["digests"]) != doc["genesis"]["digests_sha256"]:
        raise ExportInitError("bundle genesis digests_sha256 mismatch")
    if genesis_identity_sha256(genesis) != doc["genesis"].get("identity_sha256"):
        raise ExportInitError("bundle genesis identity (digests + layouts + classes + protocol) differs from bundle.json")
    if doc["generation"] == doc["source"]["generation"] or doc["run_id"] == doc["source"]["run_id"]:
        raise ExportInitError("bundle reuses the export's generation or run id")
    metadata = genesis.get("model_export_metadata") or {}
    if metadata.get("generation") != doc["generation"] or metadata.get("model_config_sha256") != doc["model_config_sha256"]:
        raise ExportInitError("bundle genesis census binding differs from bundle.json")
    if (bundle_dir / GENESIS_SUBDIR / "model_config.json").read_bytes() != (export_dir / "model_config.json").read_bytes():
        raise ExportInitError("bundle genesis model config differs from the export's")
    reference = json.loads((bundle_dir / GENESIS_REFERENCE).read_text())
    if reference.get("schema") != GENESIS_REFERENCE_SCHEMA or reference.get("generation") != doc["generation"]:
        raise ExportInitError("bundle genesis reference schema/lineage mismatch")
    for name in genesis["pub_files"].values():
        if reference["files"].get(name) != doc["files"][f"{GENESIS_SUBDIR}/{name}"]:
            raise ExportInitError("bundle genesis reference differs from the genesis pub files: " + name)
    pack = json.loads((export_dir / "relay_pack" / "manifest.json").read_text())
    if {int(p) for p in pack["trunk"]} != set(gm.manifest_digests(genesis)):
        raise ExportInitError("bundle genesis and export name different trunk fragments")
    for p, row in pack["trunk"].items():
        if row["digest"] != genesis["digests"][str(int(p))]:
            raise ExportInitError(f"fragment {p}: genesis digest differs from the export's relay pack digest")
    if deep:
        from mesh.runtime.relay_model_export import verify_compact_export

        verify_compact_export(export_dir)
        source_bytes = _export_source_bytes(export_dir, export_manifest)
        for p in sorted(gm.manifest_digests(genesis)):
            pub = gm.load_pub(genesis, p, verify=True)
            raw = source_bytes(pack["trunk"][str(p)])
            from mesh.runtime.trunk_client import tensor_bytes

            if tensor_bytes(pub) != raw:
                raise ExportInitError(f"fragment {p}: genesis pub bytes differ from the export's trunk blob")
        if log:
            log("export_init: deep verification passed")
    return doc


# --------------------------------------------------------------------------
# relay pack materialization (frames re-emitted sha-for-sha)
# --------------------------------------------------------------------------

def materialize_relay_pack(bundle_dir, out_dir, *, log: Callable[[str], Any] = print) -> dict:
    """Re-emit the export's relay pack (``mesh-join-pack:3``) as a directory
    with every trunk blob and every expert frame present on disk: the
    pair-packed ``.t24p`` frames are reconstructed to the original
    ExpertStateArtifact bytes and bound to their manifest rows. Optional
    tooling (a pack a producer root or an operator can serve); the trainer's
    init reads the export directly."""
    from mesh.runtime.pack_producer import validate_manifest_document

    bundle_dir, out_dir = Path(bundle_dir), Path(out_dir)
    doc = load_bundle(bundle_dir)
    export_dir = bundle_dir / EXPORT_SUBDIR
    export_manifest = json.loads((export_dir / "manifest.json").read_text())
    pack = validate_manifest_document(json.loads((export_dir / "relay_pack" / "manifest.json").read_text()),
                                      run_id=doc["source"]["run_id"], generation=doc["source"]["generation"])
    if out_dir.exists():
        raise ExportInitError(f"pack destination exists: {out_dir}")
    source_bytes = _export_source_bytes(export_dir, export_manifest)
    tmp = out_dir.with_name("." + out_dir.name + ".building")
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    try:
        for row in list(pack["trunk"].values()) + list(pack["experts"].values()):
            _write_atomic(_safe_relative(tmp, row["path"]), source_bytes(row))
        _write_atomic(tmp / "manifest.json", (export_dir / "relay_pack" / "manifest.json").read_bytes())
        os.rename(tmp, out_dir)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    result = {"pack_dir": str(out_dir), "trunk": len(pack["trunk"]), "experts": len(pack["experts"]),
              "manifest_sha256": pack["manifest_sha256"], "bootstrap": bool(pack.get("bootstrap"))}
    log("export_init: relay pack materialized " + json.dumps(result, sort_keys=True))
    return result


# --------------------------------------------------------------------------
# trainer side
# --------------------------------------------------------------------------

def export_init_contract(env: Mapping[str, str], *, start_step: int, init_training_checkpoint) -> list[str]:
    """What is missing/forbidden for ``MESH_INIT_FROM_EXPORT``; empty = ok."""
    problems: list[str] = []
    bundle = str(env.get(ENV_BUNDLE, "") or "").strip()
    if not bundle:
        problems.append(f"{ENV_BUNDLE} (bundle directory)")
    if not str(env.get(ENV_BUNDLE_SHA, "") or "").strip():
        problems.append(f"{ENV_BUNDLE_SHA} (sealed bundle sha256)")
    if int(start_step) != 0:
        problems.append("--start-step 0 (an export init is a cold start; the token clock carries the schedule)")
    if init_training_checkpoint:
        problems.append("no --init-training-checkpoint (weights come from the bundle)")
    for key, bad in FORBIDDEN_WITH_EXPORT_INIT.items():
        if str(env.get(key, "") or "").strip() == bad:
            problems.append(f"{key}!={bad}")
    if int(env.get("MESH_JOIN_LR_RAMP_STEPS", "0") or 0) > 0:
        problems.append("MESH_JOIN_LR_RAMP_STEPS unset (the fresh --warmup is the ramp)")
    if str(env.get(ENV_GENESIS_ORIGIN, GENESIS_ORIGIN) or GENESIS_ORIGIN) != GENESIS_ORIGIN:
        problems.append(f"{ENV_GENESIS_ORIGIN}={GENESIS_ORIGIN}")
    fp32_latent = str(env.get(ENV_FP32_LATENT, "1") or "1").strip() != "0"
    if not fp32_latent and str(env.get("MESH_SUCCESSOR_PROFILE", "") or "").strip():
        problems.append(f"{ENV_FP32_LATENT}=1 (the production profile never lands the lossy bf16 value)")
    if fp32_latent and str(env.get("MESH_EXPERT_OFFLOAD", "0") or "0").strip() != "1":
        # The fp32 latent is consumed by the offload install (masters + banks); a non-offload
        # expert forward would run over fp32 weights. Without offload, land the bf16 value instead.
        problems.append(f"MESH_EXPERT_OFFLOAD=1 (the fp32 expert latent needs the offload install; "
                        f"{ENV_FP32_LATENT}=0 lands bf16 for a non-offload run)")
    return problems


def _policy_lane_names(coverage: Mapping) -> set[str]:
    """Coverage tensors the export DERIVES for inference (indexer active
    factors, readiness flags, quantile zero biases): training keeps its own
    initial values for them."""
    from mesh.runtime.relay_model_export import _FACTOR_NAMES, _READINESS_NAMES

    policy = coverage.get("inference_policy") or {}
    names = set(policy.get("quantile_unused_zero_bias", []))
    for prefix in policy.get("indexer_prefixes", []):
        for factor in _FACTOR_NAMES:
            names.add(prefix + "." + factor + "_active")
        for suffix in ("_indexer_active_step", "_indexer_active_term", "_indexer_active_valid", *_READINESS_NAMES):
            names.add(prefix + "." + suffix)
    return names & set(coverage["tensors"])


def _iter_moe_layers(model):
    """``(ordinal, layer_index, layer)`` for every routed-expert layer in
    construction order (the ordinal is the ``moe{n}`` of the wire keys)."""
    ordinal = 0
    for index, layer in enumerate(model.layers):
        if hasattr(layer, "experts") and hasattr(layer, "n_routed_experts"):
            yield ordinal, index, layer
            ordinal += 1


def _copy_into(target, tensor, name: str) -> None:
    import torch

    if tuple(target.shape) != tuple(tensor.shape):
        raise ExportInitError(f"{name}: shape {tuple(tensor.shape)} != model {tuple(target.shape)}")
    if not torch.isfinite(tensor.float()).all():
        raise ExportInitError(f"{name}: nonfinite values")
    with torch.no_grad():
        target.copy_(tensor.to(device=target.device, dtype=target.dtype))


def load_expert_weights(module, weights: Mapping[str, Any], *, fp32_latent: bool = True) -> int:
    """Land ``{'up_proj.weight': ..}`` on one routed-expert module: every
    parameter of the module must be named, every name must be a parameter;
    with ``fp32_latent`` the parameter DATA becomes the fp32 tensor (the
    offload install reads ``.float()``: an exact latent)."""
    import torch

    params = dict(module.named_parameters())
    if set(params) != set(weights):
        raise ExportInitError(f"expert parameter set {sorted(params)} != export projections {sorted(weights)}")
    for name, tensor in weights.items():
        param = params[name]
        if tuple(param.shape) != tuple(tensor.shape):
            raise ExportInitError(f"expert {name}: shape {tuple(tensor.shape)} != model {tuple(param.shape)}")
        if not torch.isfinite(tensor.float()).all():
            raise ExportInitError(f"expert {name}: nonfinite values")
        with torch.no_grad():
            if fp32_latent:
                param.data = tensor.detach().to(device=param.device, dtype=torch.float32).contiguous()
            else:
                param.copy_(tensor.to(device=param.device, dtype=param.dtype))
    return len(weights)


def _production_quantizer(fmt=None):
    """The absmean ternary quantizer the offload install applies to every
    expert parameter at boot (masters and banks alike), bound to the sealed
    QuantizerFormat of the export host (row scales + 2:4) so the reconstructed
    latent re-quantizes on every box exactly as here (T2 review B2/I4)."""
    import functools

    from mesh.model.moe_offload import _ternary_quantize_master
    from mesh.model.row_scales import QuantizerFormat

    return functools.partial(
        _ternary_quantize_master, fmt=fmt or QuantizerFormat.sealed()
    )


LATENT_SCALE_SEARCH_ULPS = 8
LATENT_ALPHA_MAX_ULPS = 8     # refuse a closest scale whose alpha misses by more than this many fp32 ulps


def fp32_ulps(a: float, b: float) -> int:
    """The integer distance between the fp32 bit patterns of two positive
    values (0 = bitwise equal): the honest measure of an alpha miss."""
    import torch

    bits = torch.tensor([float(a), float(b)], dtype=torch.float32).view(torch.int32).tolist()
    return abs(int(bits[0]) - int(bits[1]))


def exact_latent_scale(codes, alpha: float, *, quantize=None) -> tuple[float, int]:
    """``(s, ulps)``: the fp32 scale whose latent ``codes * s`` the production
    quantizer maps back to the export's codes with the closest achievable
    alpha, searched over +-LATENT_SCALE_SEARCH_ULPS fp32 ulps around
    ``alpha / density``; ``ulps`` = the fp32 bit distance of that alpha from
    the export's (0 = bitwise). Zero density -> (0.0, 0) (the caller counts it
    apart: the quantizer floor is what installs). Raises when no candidate
    reproduces the codes or the closest alpha is beyond LATENT_ALPHA_MAX_ULPS."""
    import torch

    quantize = quantize or _production_quantizer()
    codes = codes.float()
    nonzero = codes != 0
    density = float(nonzero.float().mean().item()) if codes.numel() else 0.0
    if density <= 0.0:
        return 0.0, 0
    if not float(alpha) > 0.0:
        raise ExportInitError("export alpha must be positive for a nonzero projection")
    expected = codes.to(torch.int8)
    base = torch.tensor(float(alpha) / density, dtype=torch.float32)
    up, down = base.clone(), base.clone()
    candidates = [base]
    for _ in range(LATENT_SCALE_SEARCH_ULPS):
        up = torch.nextafter(up, torch.tensor(float("inf"), dtype=torch.float32))
        down = torch.nextafter(down, torch.tensor(float("-inf"), dtype=torch.float32))
        candidates += [up.clone(), down.clone()]
    best, best_ulps = None, None
    for s in candidates:
        scale = float(s.item())
        t, a = quantize(codes * scale)
        if not torch.equal(t, expected):
            continue   # a scale below alpha would zero a trit: never a candidate
        ulps = fp32_ulps(a, alpha)
        if ulps == 0:
            return scale, 0
        if best_ulps is None or ulps < best_ulps:
            best, best_ulps = scale, ulps
    if best is None:
        raise ExportInitError("no latent scale reproduces the export codes")
    if best_ulps > LATENT_ALPHA_MAX_ULPS:
        raise ExportInitError(f"closest latent alpha misses the export's by {best_ulps} fp32 ulps (> {LATENT_ALPHA_MAX_ULPS})")
    return best, int(best_ulps)


def exact_latent_row_scales(codes, alphas, *, quantize):
    """Vectorized per-row `exact_latent_scale` for the row-scale format:
    ``(scales [rows], ulps [rows])`` such that the ROW quantizer maps
    ``codes * scales[:, None]`` back to ``codes`` with the closest achievable
    fp16 scale per row (searched over +-LATENT_SCALE_SEARCH_ULPS fp32 ulps
    around ``alpha_row / density_row``). Zero-density rows get scale 0."""
    import torch

    codes = codes.float()
    rows = int(codes.shape[0])
    expected = codes.to(torch.int8)
    alphas = torch.as_tensor(alphas).float().reshape(-1)
    if alphas.numel() != rows:
        raise ExportInitError("row-scale export carries one scale per output row")
    density = (codes != 0).float().mean(-1)
    active = density > 0
    if bool((active & ~(alphas > 0)).any()):
        raise ExportInitError("export alpha must be positive for a nonzero row")
    base = torch.where(active, alphas / density.clamp_min(1e-30), torch.ones(rows)).float()
    inf = torch.tensor(float("inf"), dtype=torch.float32)
    up, down = base.clone(), base.clone()
    candidates = [base]
    for _ in range(LATENT_SCALE_SEARCH_ULPS):
        up = torch.nextafter(up, inf)
        down = torch.nextafter(down, -inf)
        candidates += [up.clone(), down.clone()]
    none = torch.iinfo(torch.int64).max
    best = torch.zeros(rows, dtype=torch.float32)
    best_ulps = torch.full((rows,), none, dtype=torch.int64)
    alpha_bits = alphas.contiguous().view(torch.int32).to(torch.int64)
    for s in candidates:
        t, a = quantize(codes * s[:, None])
        a = torch.as_tensor(a, dtype=torch.float32).reshape(-1)
        if t.shape != expected.shape or a.numel() != rows:
            raise ExportInitError("row-scale export requires the row quantizer format on this host")
        match = (t == expected).all(-1) & active
        ulps = (a.contiguous().view(torch.int32).to(torch.int64) - alpha_bits).abs()
        better = match & (ulps < best_ulps)
        best = torch.where(better, s, best)
        best_ulps = torch.where(better, ulps, best_ulps)
    if bool((active & (best_ulps == none)).any()):
        raise ExportInitError("no latent scale reproduces the export codes")
    worst = int(best_ulps[active].max()) if bool(active.any()) else 0
    if worst > LATENT_ALPHA_MAX_ULPS:
        raise ExportInitError(f"closest latent alpha misses the export's by {worst} fp32 ulps (> {LATENT_ALPHA_MAX_ULPS})")
    return torch.where(active, best, torch.zeros(rows)), torch.where(active, best_ulps, torch.zeros(rows, dtype=torch.int64))


def expert_latents(decoded, specs, *, stats: dict | None = None) -> dict[str, Any]:
    """``{full name: fp32 latent}`` from a decoded keyframe: ``codes * s`` per
    projection with ``s`` from ``exact_latent_scale`` (module docstring).
    ``stats`` (optional) accumulates ``alpha_exact`` / ``alpha_closest``."""
    import torch

    # Training reconstructs only ternary latents; it cannot yet install and
    # verify canonical carry factors. Never report exact weight continuation
    # after silently dropping them. Keep inference decoding carry-aware.
    if torch.count_nonzero(decoded.carry):
        raise ExportInitError("nonzero canonical carry is not supported by training export init")

    pos, out = 0, {}
    codes_flat = decoded.codes.reshape(-1)
    from mesh.model.row_scales import QuantizerFormat
    fmt = QuantizerFormat.sealed()
    row_format = getattr(decoded, "scale_rows", None) is not None
    if row_format != fmt.row_scales:
        raise ExportInitError(
            "export scale format (row scales: %s) differs from this host's sealed "
            "MESH_TERNARY_ROW_SCALES (%s); the reconstructed latent would install "
            "under a different quantizer" % (row_format, fmt.row_scales)
        )
    quantize = _production_quantizer(fmt)
    for spec in specs:
        n = int(math.prod(spec["shape"]))
        codes = codes_flat[pos:pos + n].reshape(spec["shape"]).float()
        if row_format:
            from mesh.runtime.relay_model_export import projection_alpha
            alpha_rows = projection_alpha(decoded, specs, spec).reshape(-1)
            scales, ulps = exact_latent_row_scales(codes, alpha_rows, quantize=quantize)
            out[spec["name"]] = codes * scales[:, None]
            if stats is not None:
                active = scales > 0
                stats["alpha_zero_density"] = stats.get("alpha_zero_density", 0) + int((~active).sum())
                stats["alpha_exact"] = stats.get("alpha_exact", 0) + int((active & (ulps == 0)).sum())
                stats["alpha_closest"] = stats.get("alpha_closest", 0) + int((active & (ulps > 0)).sum())
                stats["alpha_max_ulps"] = max(int(stats.get("alpha_max_ulps", 0)), int(ulps.max()) if ulps.numel() else 0)
            pos += n
            continue
        alpha = float(decoded.alphas[int(spec["alpha_index"])].item())
        scale, ulps = exact_latent_scale(codes, alpha, quantize=quantize)
        out[spec["name"]] = codes * scale if scale else torch.zeros_like(codes)
        if stats is not None:
            if not scale:
                stats["alpha_zero_density"] = stats.get("alpha_zero_density", 0) + 1
            else:
                key = "alpha_exact" if ulps == 0 else "alpha_closest"
                stats[key] = stats.get(key, 0) + 1
                stats["alpha_max_ulps"] = max(int(stats.get("alpha_max_ulps", 0)), int(ulps))
        pos += n
    if pos != codes_flat.numel():
        raise ExportInitError("expert code geometry mismatch")
    return out


class ExportInit:
    """A verified bundle opened for a trainer process."""

    def __init__(self, bundle_dir, *, verify: bool = True, expected_sha256: str | None = None,
                 log: Callable[[str], Any] | None = None) -> None:
        self.dir = Path(bundle_dir).resolve()
        self.doc = verify_bundle(self.dir, expected_sha256=expected_sha256, log=log) if verify else load_bundle(self.dir)
        if expected_sha256 and not verify and self.doc["bundle_sha256"] != str(expected_sha256):
            raise ExportInitError("bundle sha256 differs from the sealed value")
        self.export_dir = self.dir / EXPORT_SUBDIR
        self.export_manifest = json.loads((self.export_dir / "manifest.json").read_text())
        self.coverage = json.loads((self.export_dir / "coverage.json").read_text())
        self.pack_manifest = json.loads((self.export_dir / "relay_pack" / "manifest.json").read_text())
        self._source_bytes = _export_source_bytes(self.export_dir, self.export_manifest)
        self._gm = _genesis_manifest_module()
        try:
            self.genesis = self._gm.load_manifest(self.dir / GENESIS_SUBDIR, home_map_binding=bundle_home_map_binding(self.doc))
        except self._gm.GenesisManifestError as exc:
            raise ExportInitError("bundle genesis manifest refused: " + str(exc)) from exc
        self.layouts = {p: self._gm.layout_of(self.genesis, p) for p in range(int(self.genesis["fragments"]))}
        self.latent_stats: dict[str, int] = {}   # alpha_exact / alpha_closest / alpha_max_ulps / alpha_zero_density
        self.expected_projections = 0             # projections of every eager + deferred expert (apply_to_model)

    # -- identity ------------------------------------------------------------
    @property
    def run_id(self) -> str:
        return str(self.doc["run_id"])

    @property
    def generation(self) -> str:
        return str(self.doc["generation"])

    @property
    def run_epoch(self) -> int:
        return int(self.doc["run_epoch"])

    @property
    def sha256(self) -> str:
        return str(self.doc["bundle_sha256"])

    def genesis_digests(self) -> dict[int, str]:
        return self._gm.manifest_digests(self.genesis)

    def check_home_map_binding(self, expected: Mapping | None) -> None:
        """The EXPLICIT binding of the caller's sealed env (a box's effective
        env, a home's config) must be what the bundle recorded."""
        from mesh.runtime.trunk_home_map import check_home_map_binding
        try:
            check_home_map_binding(self.doc["genesis"], expected if expected is not None else {})
        except ValueError as exc:
            raise ExportInitError("bundle genesis home map binding: " + str(exc)) from exc

    def check_binding(self, *, run_id: str, generation: str, run_epoch: int, model_config_sha256: str | None) -> None:
        wrong = []
        if str(run_id) != self.run_id:
            wrong.append(f"run_id {run_id!r} != bundle {self.run_id!r}")
        if str(generation) != self.generation:
            wrong.append(f"generation {generation!r} != bundle {self.generation!r}")
        if int(run_epoch) != self.run_epoch:
            wrong.append(f"run_epoch {run_epoch} != bundle {self.run_epoch}")
        if model_config_sha256 is not None and str(model_config_sha256) != self.doc["model_config_sha256"]:
            wrong.append(f"model config sha256 {str(model_config_sha256)[:16]} != bundle {self.doc['model_config_sha256'][:16]}")
        if wrong:
            raise ExportInitError("export init binding refused: " + "; ".join(wrong))

    # -- tensors -------------------------------------------------------------
    def trunk_groups(self):
        from mesh.runtime.relay_model_export import iter_trunk_groups

        return iter_trunk_groups(self.pack_manifest, self.layouts, self.coverage, self._source_bytes)

    def expert_decoded(self, wire_key: str):
        from mesh.runtime.relay_model_export import decode_expert_frame

        row = self.pack_manifest["experts"].get(wire_key)
        if row is None:
            raise ExportInitError(f"the export has no frame for {wire_key}")
        raw = self._source_bytes(row)
        values, artifact, decoded = decode_expert_frame(raw, wire_key, row, self.coverage)
        return values, artifact, decoded

    def expert_weights(self, moe_ordinal: int, expert_id: int, *, latent: bool = True) -> dict[str, Any]:
        """``{module-relative name: tensor}`` for one expert: the fp32 latent
        (default) or the decoded bf16 value."""
        key = f"moe{int(moe_ordinal)}.expert{int(expert_id)}"
        specs = self.coverage["experts"].get(key)
        if not specs:
            raise ExportInitError(f"coverage has no expert {key}")
        values, _artifact, decoded = self.expert_decoded(key)
        source = expert_latents(decoded, specs, stats=self.latent_stats) if latent else values
        prefix = self._expert_prefix(specs, expert_id)
        return {name[len(prefix):]: tensor for name, tensor in source.items()}

    @staticmethod
    def _expert_prefix(specs, expert_id: int) -> str:
        prefixes = {spec["name"].rsplit(f".experts.{int(expert_id)}.", 1)[0] + f".experts.{int(expert_id)}."
                    for spec in specs if f".experts.{int(expert_id)}." in spec["name"]}
        if len(prefixes) != 1:
            raise ExportInitError(f"expert {expert_id}: projection names do not share one module prefix: {sorted(prefixes)}")
        return next(iter(prefixes))

    def deferred_expert_loader(self, *, fp32_latent: bool = True):
        """The hook a lazily built routed-expert layer calls right after
        constructing expert ``i`` (mesh/model/moe.py ``materialize_experts``)."""
        def hook(moe_ordinal: int, expert_id: int, module) -> None:
            load_expert_weights(module, self.expert_weights(moe_ordinal, expert_id), fp32_latent=fp32_latent)
        return hook

    def apply_to_model(self, model, *, fp32_latent: bool = True) -> dict:
        """Land every export tensor on ``model`` (strict coverage); routed
        experts not yet constructed (``lazy_expert_init``) get the deferred
        loader. Returns the receipt."""
        import torch

        from mesh.runtime.indexer_bundle import unpack_bundle

        state = model.state_dict()
        expected = self.coverage["tensors"]
        all_expert_names = {spec["name"] for specs in self.coverage["experts"].values() for spec in specs}
        for name, spec in expected.items():
            target = state.get(name)
            if target is None:
                if name in all_expert_names:
                    continue   # a deferred (lazy) or absent routed expert: checked when it is built
                raise ExportInitError(f"model lacks coverage tensor {name}")
            if list(target.shape) != list(spec["shape"]) or str(target.dtype) != spec["dtype"]:
                # MESH_NORM_GAIN_FP32 (mesh/model/norm_gain.py): a bf16-declared
                # RMSNorm gain landing on an fp32 model parameter is a lossless
                # widening (the relay Pub is bf16 either way); everything else
                # is an ABI difference.
                from mesh.model.norm_gain import is_norm_gain_name

                widening = (
                    list(target.shape) == list(spec["shape"]) and str(target.dtype) == "torch.float32"
                    and spec["dtype"] == "torch.bfloat16" and is_norm_gain_name(name)
                )
                if not widening:
                    raise ExportInitError(f"model ABI differs from the export at {name}: "
                                          f"{list(target.shape)}/{target.dtype} vs {spec['shape']}/{spec['dtype']}")
        policy = _policy_lane_names(self.coverage)
        inference_policy = self.coverage.get("inference_policy") or {}
        if inference_policy.get("router_weight_source") == "trunk_router_avg":
            # epsilon: the averaged bias is a router-family trunk tensor and loads
            # below with the gates; delta's legacy zero-fill exports stay readable
            # (their adaptive biases are listed under quantile_unused_zero_bias).
            from mesh.runtime.relay_model_export import PackError, router_bias_policy
            try:
                bias_policy = router_bias_policy(inference_policy)
            except PackError as exc:
                raise ExportInitError(str(exc)) from exc
            receipt_bias_policy = bias_policy
            for name in inference_policy.get("quantile_unused_zero_bias", []):
                state[name].zero_()
        else:
            receipt_bias_policy = None
        loaded: set[str] = set()
        receipt = {"trunk_tensors": 0, "trunk_fragments": 0, "indexer_tensors": 0, "constants": 0,
                   "expert_eager": 0, "expert_deferred": 0, "expert_absent": 0, "policy_skipped": len(policy),
                   "router_bias_policy": receipt_bias_policy}
        for values, provenance in self.trunk_groups():
            if provenance["lane"] == "trunk":
                receipt["trunk_fragments"] += 1
            for name, tensor in values.items():
                if name in loaded:
                    raise ExportInitError("duplicate trunk tensor " + name)
                _copy_into(state[name], tensor, name)
                loaded.add(name)
                receipt["trunk_tensors"] += 1
        if "indexer.bundle" in self.export_manifest.get("payload_files", {}):
            header, factors = unpack_bundle((self.export_dir / "indexer.bundle").read_bytes())
            for name, tensor in factors.items():
                if name not in expected:
                    raise ExportInitError("indexer bundle names unknown model state " + name)
                _copy_into(state[name], tensor, name)
                loaded.add(name)
                receipt["indexer_tensors"] += 1
            receipt["indexer"] = {"version": int(header["step"]), "term": int(header["term"])}
        if "constants.pt.copy" in self.export_manifest.get("payload_files", {}):
            from mesh.runtime.relay_model_export import _raw_sha

            constants = torch.load(self.export_dir / "constants.pt.copy", weights_only=True, map_location="cpu")
            for name, tensor in constants.items():
                if self.coverage.get("constants", {}).get(name) != _raw_sha(tensor):
                    raise ExportInitError("constant digest mismatch: " + name)
                _copy_into(state[name], tensor, name)
                loaded.add(name)
                receipt["constants"] += 1
        expert_names: set[str] = set()
        moe_layers = list(_iter_moe_layers(model))
        pattern = getattr(getattr(model, "config", None), "hybrid_override_pattern", None)
        if pattern is not None and pattern.count("E") != len(moe_layers):
            raise ExportInitError(f"model has {len(moe_layers)} routed-expert layers, config pattern names {pattern.count('E')}")
        hook = self.deferred_expert_loader(fp32_latent=fp32_latent)
        for ordinal, layer_index, layer in moe_layers:
            pending = set(getattr(layer, "_lazy_pending", ()) or ())
            for expert_id in range(int(layer.n_routed_experts)):
                key = f"moe{ordinal}.expert{expert_id}"
                specs = self.coverage["experts"].get(key)
                if not specs:
                    raise ExportInitError(f"coverage has no expert {key}")
                prefix = self._expert_prefix(specs, expert_id)
                if prefix != f"layers.{layer_index}.experts.{expert_id}.":
                    raise ExportInitError(f"{key}: coverage names {prefix} but the model's ordinal {ordinal} is layer {layer_index}")
                names = {spec["name"] for spec in specs}
                module = layer.experts[expert_id]
                if module is not None:
                    load_expert_weights(module, self.expert_weights(ordinal, expert_id, latent=True), fp32_latent=fp32_latent)
                    receipt["expert_eager"] += 1
                    self.expected_projections += len(specs)
                elif expert_id in pending:
                    receipt["expert_deferred"] += 1
                    self.expected_projections += len(specs)
                else:
                    receipt["expert_absent"] += 1   # a sparse composer shard never holds it
                expert_names |= names
            if pending:
                layer._deferred_expert_init = hook
        missing = set(expected) - loaded - expert_names - policy
        if missing:
            raise ExportInitError("export does not cover model state: " + ",".join(sorted(missing)[:8])
                                  + (f" (+{len(missing) - 8})" if len(missing) > 8 else ""))
        receipt["projections_expected"] = int(self.expected_projections)
        receipt.update(bundle_sha256=self.sha256, run_id=self.run_id, generation=self.generation,
                       source_run_id=self.doc["source"]["run_id"], source_generation=self.doc["source"]["generation"],
                       trunk_versions=self.doc["source"]["trunk_versions"], expert_frames=self.doc["source"]["expert_frames"],
                       fp32_latent=bool(fp32_latent), alpha_exact=int(self.latent_stats.get("alpha_exact", 0)),
                       alpha_closest=int(self.latent_stats.get("alpha_closest", 0)),
                       alpha_max_ulps=int(self.latent_stats.get("alpha_max_ulps", 0)),
                       alpha_zero_density=int(self.latent_stats.get("alpha_zero_density", 0)),
                       genesis_identity_sha256=self.doc["genesis"]["identity_sha256"])
        return receipt


    def final_receipt(self) -> dict:
        """The alpha statistics AFTER every deferred expert materialized (the
        offload install): every expected projection must be accounted for
        (exact + closest + zero-density), else the boot is refused."""
        stats = dict(self.latent_stats)
        accounted = int(stats.get("alpha_exact", 0)) + int(stats.get("alpha_closest", 0)) + int(stats.get("alpha_zero_density", 0))
        receipt = {"projections_expected": int(self.expected_projections), "projections_accounted": accounted,
                   "alpha_exact": int(stats.get("alpha_exact", 0)), "alpha_closest": int(stats.get("alpha_closest", 0)),
                   "alpha_max_ulps": int(stats.get("alpha_max_ulps", 0)), "alpha_zero_density": int(stats.get("alpha_zero_density", 0)),
                   "bundle_sha256": self.sha256}
        if accounted != int(self.expected_projections):
            raise ExportInitError(f"export init landed {accounted} of {self.expected_projections} expert projections "
                                  "(deferred experts never materialized?)")
        return receipt


_ACTIVE: dict[str, ExportInit] = {}


def report_final_receipt(bundle_dir, *, rank: int, log: Callable[[str], Any] = print) -> dict:
    """The trainer's second line, after the offload install materialized every
    deferred expert: the per-rank FINAL alpha statistics (the boot evidence
    the runbook asks for). SystemExit when a landed projection is missing."""
    init = active_init(bundle_dir)
    try:
        receipt = init.final_receipt()
    except ExportInitError as exc:
        raise SystemExit(f"export_init_final_REFUSED={json.dumps({'rank': int(rank), 'error': str(exc)[:300]})}") from exc
    receipt["rank"] = int(rank)
    log("export_init_final=" + json.dumps(receipt, sort_keys=True))
    return receipt


def active_init(bundle_dir) -> ExportInit:
    """The bundle this process already verified (``apply_export_init``), else
    a verified open of it."""
    key = str(Path(bundle_dir).resolve())
    if key not in _ACTIVE:
        _ACTIVE[key] = ExportInit(bundle_dir, verify=True)
    return _ACTIVE[key]


def apply_export_init(model, bundle_dir, *, cfg, env: Mapping[str, str], rank: int, start_step: int,
                      init_training_checkpoint, log: Callable[[str], Any] = print) -> dict:
    """The trainer's entry: contract + binding + landing, right after the model
    is constructed and before any consumer of its weights. Refuses loudly."""
    problems = export_init_contract(env, start_step=start_step, init_training_checkpoint=init_training_checkpoint)
    if problems:
        raise SystemExit(f"{ENV_BUNDLE} with incomplete contract; missing: " + "; ".join(problems))
    expected_sha = str(env.get(ENV_BUNDLE_SHA, "")).strip()
    try:
        init = ExportInit(bundle_dir, verify=True, expected_sha256=expected_sha, log=log if int(rank) == 0 else None)
        run_id = str(env.get("MESH_FEDERATED_RELORA_RUN_ID", "") or env.get("C24_RUN_ID", "") or "")
        generation = str(env.get("MESH_FLEET_GENERATION", "") or env.get("MESH_FLEET_LAUNCH_ID", "") or "")
        run_epoch = int(env.get("MESH_TRUNK_RUN_EPOCH", "0") or 0)
        config_sha = model_config_sha256(cfg)
        sealed_config_sha = str(env.get(ENV_MODEL_CONFIG_SHA, "") or "").strip()
        if sealed_config_sha and sealed_config_sha != config_sha:
            raise ExportInitError(f"sealed {ENV_MODEL_CONFIG_SHA} {sealed_config_sha[:16]} != this trainer's config {config_sha[:16]}")
        init.check_binding(run_id=run_id, generation=generation, run_epoch=run_epoch, model_config_sha256=config_sha)
        from mesh.runtime.trunk_home_map import home_map_binding
        init.check_home_map_binding(home_map_binding(run_epoch, env=env))
        sealed_genesis_sha = str(env.get(ENV_GENESIS_SHA, "") or "").strip()
        if sealed_genesis_sha and sealed_genesis_sha != init.doc["genesis"]["identity_sha256"]:
            raise ExportInitError(f"sealed {ENV_GENESIS_SHA} differs from the bundle genesis identity")
        check_logit_scale_binding(bundle_dir, env)
        fp32_latent = str(env.get(ENV_FP32_LATENT, "1") or "1").strip() != "0"
        receipt = init.apply_to_model(model, fp32_latent=fp32_latent)
    except ExportInitError as exc:
        raise SystemExit(f"export_init_REFUSED={json.dumps({'bundle': str(bundle_dir), 'rank': int(rank), 'error': str(exc)[:400]})}") from exc
    _ACTIVE[str(Path(bundle_dir).resolve())] = init
    receipt["rank"] = int(rank)
    log("export_init=" + json.dumps(receipt, sort_keys=True))   # every rank: the receipt is boot evidence
    return receipt


def learner_layout_matches(learner_layout, manifest_layout) -> list[str]:
    """Differences between the trainer's FragmentLayout and the genesis
    ManifestLayout (keys, shapes, numel, merge classes); empty = identical."""
    problems = []
    if tuple(learner_layout.key_order) != tuple(manifest_layout.key_order):
        problems.append("key order")
    if tuple(tuple(int(x) for x in s) for s in learner_layout.shapes) != tuple(manifest_layout.shapes):
        problems.append("shapes")
    if int(learner_layout.numel) != int(manifest_layout.numel):
        problems.append("numel")
    class_of = getattr(learner_layout, "class_of", None)
    if callable(class_of) and not problems:
        wrong = [k for k in manifest_layout.key_order if str(class_of(k)) != manifest_layout.class_of(k)]
        if wrong:
            problems.append("merge classes of " + ",".join(wrong[:4]))
    return problems


def verify_learner_genesis(wiring, bundle_dir, *, rank: int, log: Callable[[str], Any] = print) -> dict | None:
    """On the learner-holding rank: the trunk learner's version-0 state must BE
    the bundle's genesis (digests, layouts, merge classes). None on ranks
    without a learner. SystemExit on any difference."""
    learner = getattr(wiring, "learner", None) if wiring is not None else None
    if learner is None:
        return None
    init = active_init(bundle_dir)
    digests = init.genesis_digests()
    problems = []
    ids = [int(p) for p in learner.fragment_ids]
    if sorted(ids) != sorted(digests):
        problems.append(f"fragments {sorted(ids)} != genesis {sorted(digests)}")
    for p in ids:
        if p not in digests:
            continue
        if int(learner.version(p)) != 0:
            problems.append(f"fragment {p} at version {learner.version(p)}")
        if str(learner.digest(p)) != digests[p]:
            problems.append(f"fragment {p} digest {str(learner.digest(p))[:16]} != genesis {digests[p][:16]}")
        diff = learner_layout_matches(learner.layout(p), init.layouts[p])
        if diff:
            problems.append(f"fragment {p} layout differs: " + ", ".join(diff))
    receipt = {"fragments": len(ids), "genesis_identity_sha256": init.doc["genesis"]["identity_sha256"], "ok": not problems}
    if problems:
        raise SystemExit("export_init_genesis_fence_REFUSED=" + json.dumps({"problems": problems[:8], **receipt}))
    if int(rank) == 0:
        log("export_init_genesis_fence=" + json.dumps(receipt, sort_keys=True))
    return receipt


# --------------------------------------------------------------------------
# launch preflight (ops/fleet/launch_preflight.py) and home-side checks
# --------------------------------------------------------------------------

def preflight_effective(effective: Mapping[str, str], *, deep: bool = False) -> dict | None:
    """Validate a box's effective launch environment for an export init:
    the bundle is present, its sha256 is the sealed one, the sealed model
    config / genesis identities match it, lineage keys agree, and no other
    weights-source mode is armed. None when the mode is off."""
    bundle = str(effective.get(ENV_BUNDLE, "") or "").strip()
    if not bundle:
        for key in (ENV_BUNDLE_SHA, ENV_MODEL_CONFIG_SHA):
            if str(effective.get(key, "") or "").strip():
                raise RuntimeError(f"{key} is set but {ENV_BUNDLE} is not")
        if str(effective.get(ENV_GENESIS_ORIGIN, "") or "").strip() == GENESIS_ORIGIN:
            raise RuntimeError(f"{ENV_GENESIS_ORIGIN}={GENESIS_ORIGIN} requires {ENV_BUNDLE}")
        return None
    problems = export_init_contract(effective, start_step=0, init_training_checkpoint=None)
    if problems:
        raise RuntimeError("export init contract incomplete: " + "; ".join(problems))
    if not Path(bundle).is_absolute():
        raise RuntimeError(f"{ENV_BUNDLE} must be an absolute directory")
    try:
        doc = verify_bundle(bundle, expected_sha256=effective.get(ENV_BUNDLE_SHA), deep=deep)
    except ExportInitError as exc:
        raise RuntimeError("export init bundle refused: " + str(exc)) from exc
    sealed_config = str(effective.get(ENV_MODEL_CONFIG_SHA, "") or "").strip()
    if sealed_config and sealed_config != doc["model_config_sha256"]:
        raise RuntimeError("sealed export model config sha256 differs from the bundle")
    sealed_genesis = str(effective.get(ENV_GENESIS_SHA, "") or "").strip()
    if sealed_genesis and sealed_genesis != doc["genesis"]["identity_sha256"]:
        raise RuntimeError("sealed trunk genesis identity differs from the bundle genesis")
    generation = str(effective.get("MESH_FLEET_GENERATION", "") or "")
    if generation and generation != doc["generation"]:
        raise RuntimeError("effective generation differs from the export init bundle")
    run_id = str(effective.get("C24_RUN_ID", "") or "")
    if run_id and run_id != doc["run_id"]:
        raise RuntimeError("effective run id differs from the export init bundle")
    if int(effective.get("MESH_TRUNK_RUN_EPOCH", "0") or 0) != int(doc["run_epoch"]):
        raise RuntimeError("effective trunk run epoch differs from the export init bundle")
    try:
        check_logit_scale_binding(bundle, effective)
    except (ExportInitError, ValueError) as exc:
        raise RuntimeError("export init bundle refused: " + str(exc)) from exc
    from mesh.runtime.trunk_home_map import check_home_map_binding, home_map_binding
    try:
        check_home_map_binding(doc["genesis"], home_map_binding(int(doc["run_epoch"]), env=effective))
    except ValueError as exc:
        raise RuntimeError("effective trunk home map binding differs from the export init bundle: " + str(exc)) from exc
    return {"bundle": bundle, "bundle_sha256": doc["bundle_sha256"], "generation": doc["generation"],
            "source_run_id": doc["source"]["run_id"], "genesis_identity_sha256": doc["genesis"]["identity_sha256"]}


def check_genesis_origin(manifest: Mapping, *, expected_origin: str, expected_sha256: str = "") -> dict:
    """Relay-home / pack-producer side: a genesis manifest must declare the
    origin the release was sealed for (``seed`` = the trainer's own export,
    ``compact_export`` = an export init bundle) and, when sealed, hash to the
    sealed digest identity. Raises ValueError."""
    origin = (manifest.get("origin") or {}).get("kind", GENESIS_ORIGIN_SEED)
    expected_origin = str(expected_origin or GENESIS_ORIGIN_SEED)
    if origin != expected_origin:
        raise ValueError(f"genesis origin {origin!r} != sealed {expected_origin!r} "
                         f"({ENV_GENESIS_ORIGIN}: a from-export launch and a seed launch never share a genesis)")
    identity = genesis_identity_sha256(manifest)
    if expected_sha256 and str(expected_sha256) != identity:
        raise ValueError(f"genesis identity {identity[:16]} (digests + layouts + merge classes + protocol) != sealed "
                         f"{str(expected_sha256)[:16]} ({ENV_GENESIS_SHA})")
    return {"origin": origin, "identity_sha256": identity, "digests_sha256": genesis_digests_sha256(manifest["digests"])}
