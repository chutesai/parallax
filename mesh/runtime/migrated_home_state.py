"""The trunk home's loader of migrated fragment states: the layout, the blob names and the
digest-checked read of what an ownership migration kept for a home.

The migration tool itself (``mesh/runtime/gdn2_migration.py``) writes these files and imports
the names from here.
"""
from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import torch

from mesh.runtime.trunk_client import fragment_digest_of

STAMP_KEY = "gdn2_migration"            # parallax_sync_state[STAMP_KEY] (boxes) / FragmentSyncState.meta[STAMP_KEY] (home)
MIGRATION_EPOCH_KEY = "migration_epoch"  # learner checkpoint payload key / home meta key
CLS_RDA = "rda"
CLS_AVG = "avg"
HOME_PAYLOAD_NAMES = ("pub", "u", "controller", "meta")


class MigrationError(RuntimeError):
    """Integrity violation: the migration fails closed."""


def blob_filename(cid: str) -> str:
    return str(cid).replace(":", "_")


@dataclass(frozen=True)
class TrunkLayout:
    """The genesis-manifest layout of one fragment (duck-types the syncer's
    ``ManifestLayout`` and S2's ``FragmentLayout``: fragment_id, key_order,
    offsets, numels, shapes, numel, class_of, sensitive_keys)."""

    fragment_id: int
    key_order: tuple[str, ...]
    offsets: tuple[int, ...]
    numels: tuple[int, ...]
    shapes: tuple[tuple[int, ...], ...]
    classes: tuple[str, ...]
    numel: int

    @classmethod
    def from_rows(cls, fragment_id: int, rows: Sequence[Mapping[str, Any]], numel: int | None = None) -> "TrunkLayout":
        rows = sorted(rows, key=lambda r: int(r["offset"]))
        keys = tuple(str(r["key"]) for r in rows)
        if len(set(keys)) != len(keys):
            raise MigrationError(f"fragment {fragment_id}: duplicate layout keys")
        if keys != tuple(sorted(keys)):
            raise MigrationError(f"fragment {fragment_id}: layout keys are not in canonical (sorted) order")
        offsets, numels, shapes, classes = [], [], [], []
        off = 0
        for r in rows:
            n = int(r["numel"])
            shape = tuple(int(s) for s in r.get("shape", (n,)))
            if int(r["offset"]) != off or n < 1 or math.prod(shape) != n:
                raise MigrationError(f"fragment {fragment_id}: key {r['key']!r} is not contiguous / shape mismatch")
            c = str(r.get("cls", CLS_RDA))
            if c not in (CLS_RDA, CLS_AVG):
                raise MigrationError(f"fragment {fragment_id}: key {r['key']!r} has unknown class {c!r}")
            offsets.append(off)
            numels.append(n)
            shapes.append(shape)
            classes.append(c)
            off += n
        if numel is not None and int(numel) != off:
            raise MigrationError(f"fragment {fragment_id}: keys cover {off} of {numel} elements")
        return cls(int(fragment_id), keys, tuple(offsets), tuple(numels), tuple(shapes), tuple(classes), off)

    @property
    def sensitive_keys(self) -> frozenset:
        return frozenset(k for k, c in zip(self.key_order, self.classes) if c == CLS_AVG)

    def class_of(self, key: str) -> str:
        return self.classes[self.key_order.index(str(key))]

    def keys_of_class(self, cls_name: str) -> tuple[str, ...]:
        return tuple(k for k, c in zip(self.key_order, self.classes) if c == cls_name)

    def span(self, key: str) -> tuple[int, int]:
        i = self.key_order.index(str(key))
        return int(self.offsets[i]), int(self.numels[i])

    def named(self, flat: torch.Tensor) -> dict[str, torch.Tensor]:
        if int(flat.numel()) != self.numel:
            raise MigrationError(f"fragment {self.fragment_id}: flat vector has {flat.numel()} elements, layout needs {self.numel}")
        return {k: flat[o:o + n].view(s) for k, o, n, s in zip(self.key_order, self.offsets, self.numels, self.shapes)}

    def digest(self, flat: torch.Tensor) -> str:
        return fragment_digest_of(self.named(flat.reshape(-1)))

    def rows(self) -> list[dict]:
        return [{"key": k, "offset": int(o), "numel": int(n), "shape": [int(s) for s in sh], "cls": c}
                for k, o, n, sh, c in zip(self.key_order, self.offsets, self.numels, self.shapes, self.classes)]

    def to_manifest_dict(self) -> dict:
        return {"fragment_id": int(self.fragment_id), "numel": int(self.numel), "keys": self.rows()}


def load_home_fragment(fragment_dir: str | os.PathLike):
    """``checkpoint.json`` (Checkpoint.to_dict) + payloads by NAME
    (``pub.bin`` ...) or by cid; returns (Checkpoint, payloads by name)."""
    from mesh.runtime.trunk_syncer.wire import Checkpoint

    d = Path(fragment_dir)
    with open(d / "checkpoint.json", "r", encoding="utf-8") as fh:
        ckpt = Checkpoint.from_dict(json.load(fh))
    payloads: dict[str, bytes] = {}
    for name in HOME_PAYLOAD_NAMES:
        cid = getattr(ckpt, f"{name}_cid")
        if not cid:
            continue
        for candidate in (d / f"{name}.bin", d / blob_filename(cid), d / cid):
            if candidate.exists():
                payloads[name] = candidate.read_bytes()
                break
        else:
            raise MigrationError(f"{d}: payload {name!r} ({cid}) missing")
    return ckpt, payloads


def load_migrated_home_states(state_dir: str | os.PathLike, fragments: Iterable[int], *, manifest_digests: Mapping[int, str],
                              run_epoch: int, views: Mapping[int, Any] | None = None,
                              layouts: Mapping[int, TrunkLayout] | None = None, block_size: int = 4096,
                              value_bits: int = 4) -> dict:
    """The home launcher's boot input (MESH_TRUNK_MIGRATED_STATE_DIR): every
    home fragment's migrated checkpoint restored and cross-checked against the
    genesis manifest digest, version 0, the run epoch and the migration stamp.
    The digest is the per-key publication digest: pass the syncer's class
    ``views`` (the launcher's) or the ``layouts`` to build them from."""
    from mesh.runtime.trunk_syncer.merge import class_views
    from mesh.runtime.trunk_syncer.syncer import restore_state

    states = {}
    for p in fragments:
        d = Path(state_dir) / f"fragment_{int(p):03d}"
        ckpt, payloads = load_home_fragment(d)
        if int(ckpt.version) != 0:
            raise MigrationError(f"migrated fragment {p}: checkpoint version {ckpt.version} != 0")
        if int(ckpt.run_epoch) != int(run_epoch):
            raise MigrationError(f"migrated fragment {p}: run_epoch {ckpt.run_epoch} != {run_epoch}")
        view = (views or {}).get(int(p))
        if view is None and layouts is not None:
            view = class_views(layouts[int(p)], block_size=block_size, value_bits=value_bits)
        if view is None:
            raise MigrationError(f"migrated fragment {p}: class views or layouts are required for the digest check")
        st = restore_state(ckpt, payloads, views=view)
        if str(st.digest) != str(manifest_digests[int(p)]):
            raise MigrationError(f"migrated fragment {p}: digest {st.digest} != genesis manifest {manifest_digests[int(p)]}")
        if not isinstance((st.meta or {}).get(STAMP_KEY), Mapping) or MIGRATION_EPOCH_KEY not in (st.meta or {}):
            raise MigrationError(f"migrated fragment {p}: checkpoint carries no migration stamp")
        states[int(p)] = st
    return states
