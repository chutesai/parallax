#!/usr/bin/env python3
"""Trunk GENESIS manifest, roster and bounds files for the syncer homes
(track S7; design `ops/a0/SYNCER_ALGORITHM_20260904.md` v7 sections 2, 7,
11, 15.1; build tracks `ops/a0/SYNCER_BUILD_TRACKS_20260904.md`).

Why a manifest: a home syncer holds the MASTER `Pub_p` of its fragments
(bf16, == the published state), so it needs three things the trainer
alone knows at step 0 -- the version-0 bytes of every fragment, the
fragment layout (which keys, offsets, shapes, merge class) that the
digest, the CSRC packet binding and the publication codec are all taken
over, and the digest itself. The trainer's TrunkLearner (S2) has all three
(`learner.pub(p)`, `learner.layout(p)`, `learner.digest(p)`); this module
writes them to a directory the coordinator ships to the four relay hosts
and the home launcher (`run_syncer_home.py`) reads back.

Directory layout (``MESH_TRUNK_GENESIS_DIR``)::

    manifest.json
    pub_000.bf16 ... pub_023.bf16      raw bf16 bytes of the FLAT fragment
                                       vector (== the checkpoint "pub"
                                       payload / the learner-absolute format)

``manifest.json`` (schema ``trunk-genesis-v1``)::

    {
      "schema": "trunk-genesis-v1",
      "run_id": "p8b-51f620260905b019",        # == MESH_FEDERATED_RELORA_RUN_ID
      "run_epoch": 0,                          # == MESH_TRUNK_RUN_EPOCH
      "fragments": 24, "H": 24,
      "block_size": 4096, "value_bits": 4,
      "digests": {"0": "<digest of Pub_0(0)>", ..., "23": "..."},   # {fragment_id: digest}
      "layouts": {"0": {"fragment_id": 0, "numel": N,
                        "keys": [{"key": "...", "offset": 0, "numel": n,
                                  "shape": [r, c], "cls": "rda"|"avg"}, ...]}, ...},
      "pub_files": {"0": "pub_000.bf16", ...},
      "exported_at": "...Z", "code_version": "..."
    }

The ``digests`` object IS the ``{fragment_id: digest}`` map of the S7
contract; ``layouts`` and ``pub_files`` are what the home needs to hold
the master. A digest is `publication_digest(pub, views)` (S1b) ==
`FragmentLayout.digest(flat)` (S2) == `fragment_digest_of` over the
per-key slices at their shapes -- the same value every box verifies on
every install.

How the trainer writes it (S4 owns the call site; ONE line at the point
where the learner exists and version 0 is final, i.e. right after
`build_trunk_syncer_wiring` on the leader rank of the FIRST box, gated by
``MESH_TRUNK_GENESIS_EXPORT_DIR``)::

    from ops.a1.genesis_manifest import export_from_learner
    if os.environ.get("MESH_TRUNK_GENESIS_EXPORT_DIR") and wiring.role == "leader":
        export_from_learner(wiring.learner, os.environ["MESH_TRUNK_GENESIS_EXPORT_DIR"],
                            run_id=run_id, run_epoch=run_epoch)

Every box must start from IDENTICAL trunk parameters (the harness already
asserts composer digests agree); the exporting box is the first box of the
production wrappers (`gen_prod_wrappers.py --genesis-box`). The
coordinator then pulls the directory from that box and pushes it to the
relay hosts (never box -> relay: boxes hold no relay credentials).

Roster file (``MESH_TRUNK_SYNCER_ROSTER``, JSON)::

    {"roster_epoch": 0,
     "members": {"0": {"name": "box-8", "owner": true, "weight": 1.0,
                       "incarnation": 0, "max_tokens_per_step": 1966080}, ...}}

`incarnation` 0 at genesis: the syncer raises it from the first valid
envelope of each node (admission's rule). `max_tokens_per_step` is the
node's ThroughputClass ceiling (`tokens <= steps * max_tokens_per_step`);
`gen_prod_wrappers.py --emit-roster` derives it from the launch geometry
(grad_accum x 8 ranks x seq_len, with a margin). Every box that will EVER
offer (the late-joining canary boxes included) must be listed: a node
absent from the roster is refused `not_member`; SIGHUP re-reads the file
(`TrunkSyncer.update_roster`).

Bounds file (``MESH_TRUNK_BOUNDS_FILE``, JSON) = `Bounds.to_dict()` with
"inf" for the unbounded fields; absent = the unbounded canary bounds under
``MESH_TRUNK_BOUNDS_ID`` (default "unbounded").

Torch is imported lazily: the reader functions that only touch JSON work
on any Python (the deploy / watch tooling).
"""
from __future__ import annotations

import datetime as _dt
import json
import math
import os
from pathlib import Path
from typing import Any, Mapping, Sequence

SCHEMA = "trunk-genesis-v1"
MANIFEST_NAME = "manifest.json"
CLASSES = ("rda", "avg", "router_avg")


class GenesisManifestError(RuntimeError):
    """A malformed / inconsistent manifest, roster or bounds file."""


# --------------------------------------------------------------------------
# layouts
# --------------------------------------------------------------------------

def pub_filename(fragment_id: int) -> str:
    return f"pub_{int(fragment_id):03d}.bf16"


def layout_to_dict(layout: Any) -> dict:
    """From S2's `FragmentLayout` (duck-typed: fragment_id, key_order,
    offsets, numels, shapes, numel, class_of)."""
    keys = []
    class_of = getattr(layout, "class_of", None)
    for key, off, n, shape in zip(layout.key_order, layout.offsets, layout.numels, layout.shapes):
        cls = class_of(key) if callable(class_of) else "rda"
        if cls not in CLASSES:
            raise GenesisManifestError(f"layout key {key!r} has unknown class {cls!r}")
        keys.append({"key": str(key), "offset": int(off), "numel": int(n),
                     "shape": [int(s) for s in shape], "cls": str(cls)})
    return {"fragment_id": int(layout.fragment_id), "numel": int(layout.numel), "keys": keys}


class ManifestLayout:
    """The duck-typed `FragmentLayout` the syncer side needs: S1b's
    `FragmentClassView.from_layout` and `publication_digest` read
    fragment_id / key_order / offsets / numels / shapes / numel / class_of."""

    def __init__(self, d: Mapping[str, Any]) -> None:
        try:
            self.fragment_id = int(d["fragment_id"])
            self.numel = int(d["numel"])
            rows = list(d["keys"])
        except (KeyError, TypeError, ValueError) as exc:
            raise GenesisManifestError(f"malformed layout: {exc!r}") from exc
        if not rows:
            raise GenesisManifestError(f"fragment {self.fragment_id}: layout has no keys")
        rows = sorted(rows, key=lambda r: int(r["offset"]))
        self.key_order = tuple(str(r["key"]) for r in rows)
        self.offsets = tuple(int(r["offset"]) for r in rows)
        self.numels = tuple(int(r["numel"]) for r in rows)
        self.shapes = tuple(tuple(int(s) for s in r["shape"]) for r in rows)
        self._cls = {str(r["key"]): str(r["cls"]) for r in rows}
        self.sensitive_keys = frozenset(k for k, c in self._cls.items() if c == "avg")
        if len(set(self.key_order)) != len(self.key_order):
            raise GenesisManifestError(f"fragment {self.fragment_id}: duplicate keys")
        off = 0
        for key, o, n, shape in zip(self.key_order, self.offsets, self.numels, self.shapes):
            if o != off or n < 1:
                raise GenesisManifestError(f"fragment {self.fragment_id}: key {key!r} not contiguous at {off}")
            if shape and math.prod(shape) != n:
                raise GenesisManifestError(f"fragment {self.fragment_id}: key {key!r} shape {shape} != numel {n}")
            if self._cls[key] not in CLASSES:
                raise GenesisManifestError(f"fragment {self.fragment_id}: key {key!r} class {self._cls[key]!r}")
            off += n
        if off != self.numel:
            raise GenesisManifestError(f"fragment {self.fragment_id}: keys cover {off} of {self.numel} elements")

    def class_of(self, key: str) -> str:
        return self._cls[str(key)]

    def keys_of_class(self, cls_name: str) -> tuple[str, ...]:
        return tuple(k for k in self.key_order if self._cls[k] == cls_name)

    @property
    def classes(self) -> tuple[str, ...]:
        return tuple(c for c in CLASSES if self.keys_of_class(c))


# --------------------------------------------------------------------------
# writer (trainer side)
# --------------------------------------------------------------------------

def _digest_of(pub, layout: Any) -> str:
    """S1b's `publication_digest` over the layout (== S2's digest); falls
    back to `fragment_digest_of` over the named slices without S1b."""
    try:
        from mesh.runtime.trunk_syncer.merge import class_views
        from mesh.runtime.trunk_syncer.publish import publication_digest

        return publication_digest(pub, class_views(layout))
    except ImportError:  # pragma: no cover - S1b absent
        from mesh.runtime.trunk_client import fragment_digest_of

        flat = pub.detach().reshape(-1)
        named = {k: flat[o:o + n].view(shape) for k, o, n, shape in
                 zip(layout.key_order, layout.offsets, layout.numels, layout.shapes)}
        return fragment_digest_of(named)


def write_manifest(
    out_dir: str | os.PathLike, *, run_id: str, run_epoch: int, layouts: Mapping[int, Any], pubs: Mapping[int, Any],
    digests: Mapping[int, str] | None = None, H: int = 24, block_size: int = 4096, value_bits: int = 4,
    extra: Mapping[str, Any] | None = None,
    home_map_binding: Mapping[str, Any] | None = None,
) -> Path:
    """Write the pub files + manifest.json atomically; verifies every digest
    against the bytes it writes. `pubs[p]` are the flat bf16 vectors."""
    import torch

    from mesh.runtime.trunk_client import tensor_bytes

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if not run_id:
        raise GenesisManifestError("run_id is required")
    ids = sorted(int(p) for p in layouts)
    if ids != sorted(int(p) for p in pubs):
        raise GenesisManifestError("layouts and pubs name different fragments")
    if ids != list(range(len(ids))):
        raise GenesisManifestError(f"fragments must be 0..P-1, got {ids}")
    man_layouts: dict[str, dict] = {}
    man_digests: dict[str, str] = {}
    pub_files: dict[str, str] = {}
    for p in ids:
        layout = layouts[p]
        pub = pubs[p].detach().reshape(-1).to("cpu")
        from mesh.runtime.trunk_syncer.router_avg import wire_dtype_of
        if pub.dtype != wire_dtype_of(layout):
            raise GenesisManifestError(f"fragment {p}: Pub must be {wire_dtype_of(layout)}, got {pub.dtype}")
        ld = layout_to_dict(layout)
        if int(ld["numel"]) != int(pub.numel()):
            raise GenesisManifestError(f"fragment {p}: layout numel {ld['numel']} != pub numel {pub.numel()}")
        digest = _digest_of(pub, ManifestLayout(ld))
        if digests is not None and str(digests.get(p, digests.get(str(p), digest))) != digest:
            raise GenesisManifestError(f"fragment {p}: supplied digest != digest of the bytes written")
        name = pub_filename(p)
        _write_atomic(out / name, tensor_bytes(pub))
        man_layouts[str(p)] = ld
        man_digests[str(p)] = digest
        pub_files[str(p)] = name
    doc = {
        "schema": SCHEMA, "run_id": str(run_id), "run_epoch": int(run_epoch),
        "fragments": len(ids), "H": int(H), "block_size": int(block_size), "value_bits": int(value_bits),
        "digests": man_digests, "layouts": man_layouts, "pub_files": pub_files,
        "exported_at": _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    if home_map_binding:
        # the exporter's sealed map/epoch, passed EXPLICITLY by the caller (never this process's ambient env)
        doc.update({k: v for k, v in dict(home_map_binding).items() if k in ("home_map_digest", "home_map")})
    if extra:
        for k, v in dict(extra).items():
            doc.setdefault(str(k), v)
    _write_atomic(out / MANIFEST_NAME, json.dumps(doc, indent=1, sort_keys=True).encode("utf-8"))
    return out / MANIFEST_NAME


def export_from_learner(learner: Any, out_dir: str | os.PathLike, *, run_id: str, run_epoch: int,
                        env: Mapping[str, str] | None = None) -> Path:
    """The trainer-side one-liner: S2's TrunkLearner -> genesis directory.
    Refuses when any fragment has moved past version 0. ``env`` is the
    exporter's sealed wrapper environment (its MESH_TRUNK_HOME_MAP /
    MESH_TRUNK_RELAYS bind the manifest to the map and the run epoch)."""
    from mesh.runtime.trunk_home_map import home_map_document
    ids = [int(p) for p in learner.fragment_ids]
    for p in ids:
        if int(learner.version(p)) != 0:
            raise GenesisManifestError(f"fragment {p} is at version {learner.version(p)}: genesis export must run at version 0")
    cfg = getattr(learner, "cfg", None)
    return write_manifest(
        out_dir, run_id=run_id, run_epoch=run_epoch,
        layouts={p: learner.layout(p) for p in ids},
        pubs={p: learner.pub(p) for p in ids},
        digests={p: str(learner.digest(p)) for p in ids},
        H=int(getattr(cfg, "H", 24)), block_size=int(getattr(cfg, "block_size", 4096)),
        value_bits=int(getattr(cfg, "value_bits", 4)),
        extra={"code_version": os.environ.get("MESH_CODE_VERSION", ""), "node_id": int(getattr(learner, "node_id", -1)), "recurrent_backend": (env or os.environ).get("MESH_RECURRENT_BACKEND", "gdn2")},
        home_map_binding=home_map_document(run_epoch, env=os.environ if env is None else env),
    )


# --------------------------------------------------------------------------
# reader (syncer side)
# --------------------------------------------------------------------------

def load_manifest(genesis_dir: str | os.PathLike, *, home_map_binding: Mapping[str, Any] | None = None) -> dict:
    """``home_map_binding``: the EXPLICIT expected binding (``trunk_home_map.home_map_binding``
    of the sealed env the caller knows: a home's config, the exporter's wrapper row, an init
    bundle's recorded value). None = no binding check (a bare inspection)."""
    path = Path(genesis_dir) / MANIFEST_NAME
    try:
        with open(path, "r", encoding="utf-8") as fh:
            doc = json.load(fh)
    except (OSError, ValueError) as exc:
        raise GenesisManifestError(f"cannot read {path}: {exc}") from exc
    if doc.get("schema") != SCHEMA:
        raise GenesisManifestError(f"{path}: schema {doc.get('schema')!r} != {SCHEMA!r}")
    for key in ("run_id", "run_epoch", "fragments", "digests", "layouts", "pub_files"):
        if key not in doc:
            raise GenesisManifestError(f"{path}: missing {key!r}")
    n = int(doc["fragments"])
    if doc.get("home_map_digest") is not None and not isinstance(doc.get("home_map_digest"), str):
        raise GenesisManifestError(f"{path}: malformed home_map_digest")
    from mesh.runtime.trunk_home_map import check_home_map_binding
    try:
        check_home_map_binding(doc, home_map_binding)
    except ValueError as exc:
        raise GenesisManifestError(f"{path}: {exc}") from exc
    want = {str(p) for p in range(n)}
    for key in ("digests", "layouts", "pub_files"):
        have = set(doc[key])
        if have != want:
            raise GenesisManifestError(f"{path}: {key} names fragments {sorted(have)} != 0..{n - 1}")
    for p in range(n):
        ManifestLayout(doc["layouts"][str(p)])            # validates
        if not str(doc["digests"][str(p)]):
            raise GenesisManifestError(f"{path}: fragment {p} has an empty digest")
    doc["_dir"] = str(Path(genesis_dir))
    return doc


def manifest_digests(doc: Mapping[str, Any]) -> dict[int, str]:
    return {int(p): str(d) for p, d in dict(doc["digests"]).items()}


def layout_of(doc: Mapping[str, Any], fragment_id: int) -> ManifestLayout:
    return ManifestLayout(doc["layouts"][str(int(fragment_id))])


def class_views_of(doc: Mapping[str, Any], fragment_id: int, *, block_size: int | None = None,
                   value_bits: int | None = None) -> dict:
    """S1a's `views[p]`: {cls: FragmentClassView} for the classes the
    fragment has keys for."""
    from mesh.runtime.trunk_syncer.merge import class_views

    return class_views(
        layout_of(doc, fragment_id),
        block_size=int(doc.get("block_size", 4096) if block_size is None else block_size),
        value_bits=int(doc.get("value_bits", 4) if value_bits is None else value_bits),
    )


def load_pub(doc: Mapping[str, Any], fragment_id: int, *, verify: bool = True):
    """The flat bf16 `Pub_p(0)` from its file; verified against the
    manifest digest (the same digest every box verifies)."""
    import torch

    p = int(fragment_id)
    path = Path(doc["_dir"]) / str(doc["pub_files"][str(p)])
    layout = layout_of(doc, p)
    try:
        raw = path.read_bytes()
    except OSError as exc:
        raise GenesisManifestError(f"fragment {p}: cannot read {path}: {exc}") from exc
    from mesh.runtime.trunk_syncer.router_avg import wire_dtype_of
    dtype = wire_dtype_of(layout)
    if len(raw) != torch.empty((), dtype=dtype).element_size() * layout.numel:
        raise GenesisManifestError(f"fragment {p}: {path} holds {len(raw)} bytes, layout needs {torch.empty((), dtype=dtype).element_size() * layout.numel}")
    pub = torch.frombuffer(bytearray(raw), dtype=dtype).clone()
    if verify:
        digest = _digest_of(pub, layout)
        if digest != str(doc["digests"][str(p)]):
            raise GenesisManifestError(f"fragment {p}: bytes digest {digest} != manifest digest {doc['digests'][str(p)]}")
    return pub


# --------------------------------------------------------------------------
# roster + bounds
# --------------------------------------------------------------------------

def load_roster_doc(path: str | os.PathLike) -> dict:
    try:
        with open(path, "r", encoding="utf-8") as fh:
            doc = json.load(fh)
    except (OSError, ValueError) as exc:
        raise GenesisManifestError(f"cannot read roster {path}: {exc}") from exc
    members = doc.get("members")
    allow_empty = (
        os.environ.get("MESH_TRUNK_DYNAMIC_ROSTER", "0").strip().lower() in ("1", "true", "yes", "on")
        or (
            os.environ.get("MESH_TRUNK_AUTO_LEARNERS", "0").strip().lower() in ("1", "true", "yes", "on")
            and os.environ.get("MESH_TRUNK_QUORUM_OWNERS", "1").strip() == "0"
            and os.environ.get("MESH_TRUNK_ALLOW_OWNERLESS_AUTO_LEARNERS", "1").strip().lower()
            not in ("0", "false", "no", "off")
        )
    )
    if not isinstance(members, Mapping) or (not members and not allow_empty):
        raise GenesisManifestError(f"roster {path}: 'members' must be a non-empty object")
    for node, m in members.items():
        try:
            int(node)
            bool(m["owner"])
            float(m.get("weight", 1.0))
            int(m.get("incarnation", 0))
            if int(m["max_tokens_per_step"]) < 1:
                raise ValueError("max_tokens_per_step < 1")
        except (KeyError, TypeError, ValueError) as exc:
            raise GenesisManifestError(f"roster {path}: member {node!r}: {exc}") from exc
    if not allow_empty and not any(bool(m["owner"]) for m in members.values()):
        raise GenesisManifestError(f"roster {path}: no owner (no round can reach quorum)")
    return doc


def spare_ids_from_doc(doc: Mapping[str, Any]) -> frozenset[int]:
    """Roster members flagged ``spare`` (join slots): members of the roster
    (admitted when they send) but not expected from the start."""
    return frozenset(int(n) for n, m in dict(doc["members"]).items() if bool(dict(m).get("spare", False)))


def roster_from_doc(doc: Mapping[str, Any]) -> tuple[dict, dict, int]:
    """(roster {node: Member}, throughput {node: ThroughputClass}, roster_epoch)."""
    from mesh.runtime.canonical_root import Member
    from mesh.runtime.trunk_syncer.admission import ThroughputClass

    roster: dict[int, Member] = {}
    throughput: dict[int, ThroughputClass] = {}
    for node, m in dict(doc["members"]).items():
        n = int(node)
        roster[n] = Member(incarnation=int(m.get("incarnation", 0)), weight=float(m.get("weight", 1.0)),
                           owner=bool(m["owner"]))
        throughput[n] = ThroughputClass(
            int(m["max_tokens_per_step"]),
            nominal_tokens_per_step=m.get("nominal_tokens_per_step"),
            active_for_mass=bool(m.get("active_for_mass", not m.get("spare", False))),
        )
    return roster, throughput, int(doc.get("roster_epoch", 0))


def load_bounds(path: str | os.PathLike | None, *, default_id: str = "unbounded"):
    from mesh.runtime.canonical_root import Bounds

    if not path:
        return Bounds(bounds_id=str(default_id))
    try:
        with open(path, "r", encoding="utf-8") as fh:
            doc = json.load(fh)
    except (OSError, ValueError) as exc:
        raise GenesisManifestError(f"cannot read bounds {path}: {exc}") from exc
    kw: dict[str, Any] = {}
    for k, v in dict(doc).items():
        if v == "inf":
            v = float("inf")
        elif v == "-inf":
            v = float("-inf")
        kw[str(k)] = v
    if "bounds_id" not in kw:
        raise GenesisManifestError(f"bounds {path}: bounds_id missing")
    try:
        return Bounds(**kw)
    except TypeError as exc:
        raise GenesisManifestError(f"bounds {path}: {exc}") from exc


def _write_atomic(path: Path, data: bytes) -> None:
    tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    with open(tmp, "wb") as fh:
        fh.write(data)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def summarize(doc: Mapping[str, Any]) -> str:
    """One line per fragment for `--help`-style inspection."""
    lines = [f"run_id={doc['run_id']} run_epoch={doc['run_epoch']} fragments={doc['fragments']} H={doc.get('H')}"]
    for p in range(int(doc["fragments"])):
        layout = layout_of(doc, p)
        lines.append(
            f"  f{p:02d} numel={layout.numel} keys={len(layout.key_order)} classes={','.join(layout.classes)} "
            f"digest={str(doc['digests'][str(p)])[:16]}..."
        )
    return "\n".join(lines)


def _main(argv: Sequence[str] | None = None) -> int:
    import argparse

    ap = argparse.ArgumentParser(description="Inspect / validate a trunk genesis directory (manifest + pub files).")
    ap.add_argument("genesis_dir")
    ap.add_argument("--verify-bytes", action="store_true", help="also read every pub file and verify its digest (needs torch)")
    args = ap.parse_args(argv)
    doc = load_manifest(args.genesis_dir)
    print(summarize(doc))
    if args.verify_bytes:
        for p in range(int(doc["fragments"])):
            load_pub(doc, p, verify=True)
        print(f"verified {doc['fragments']} pub files against their digests")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
