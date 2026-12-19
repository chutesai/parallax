"""Unsigned corpus sealing through mesh.data.tiles.seal_corpus(seed=None).

No key is used. The caller signs the manifest body, then asks the returned
UnsignedCorpus for the member-table body bound to that signed CID.

Reseal is transactional: tiles are sealed into a stage, checked, and committed
only after every CID matches. A failure leaves the live tile directory untouched.
"""
from __future__ import annotations

import hashlib
import os
import shutil
from pathlib import Path

from mesh.data.tiles import seal_corpus
from mesh.wire import ids
from mesh.wire.status import DynError

from .layout import ArtifactError, TILE_DIR

_CHUNK = 1024 * 1024
_STAGE = ".corpus-stage"


def _file_digest(path: Path) -> bytes:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(_CHUNK)
            if not chunk:
                return digest.digest()
            digest.update(chunk)


def unsigned_corpus(members, binding: dict, *, seq_len: int, tile_tokens: int, part_tokens: int, output_dir):
    """Stream raw members into a stage, then commit only a fully checked tile set.

    Identical tile bytes are idempotent. A CID whose live bytes differ is refused
    before any live file is replaced or removed. Peak extra memory is one hash chunk.
    """
    target = Path(output_dir)
    tile_dir = target / TILE_DIR
    stage = target / _STAGE
    if stage.exists():
        raise ArtifactError("tile stage already exists")
    stage.mkdir(parents=True)
    try:
        try:
            unsigned = seal_corpus(
                list(members),
                binding,
                seq_len=seq_len,
                tile_tokens=tile_tokens,
                part_tokens=part_tokens,
                seed=None,
                output_dir=stage,
            )
        except DynError as exc:
            raise ArtifactError(str(exc), status=getattr(exc.status, "name", None)) from exc
        for cid, path in unsigned.tile_paths.items():
            if ids.CID_PREFIX + _file_digest(path) != cid:
                raise ArtifactError("staged tile CID does not match bytes")
        if tile_dir.exists() and not tile_dir.is_dir():
            raise ArtifactError("tile path is not a directory")
        if tile_dir.is_dir():
            collided = []
            for path in unsigned.tile_paths.values():
                live = tile_dir / path.name
                if live.exists() and (not live.is_file() or _file_digest(live) != _file_digest(path)):
                    collided.append(path.name)
            if collided:
                raise ArtifactError("tile CID collision with different bytes: " + ",".join(sorted(collided)))
            # Link, never replace. A live file that appears during commit is
            # compared again and every new link is removed if that compare fails.
            linked = []
            try:
                for path in unsigned.tile_paths.values():
                    dest = tile_dir / path.name
                    if dest.exists():
                        if not dest.is_file() or _file_digest(dest) != _file_digest(path):
                            raise ArtifactError("tile CID collision with different bytes: " + path.name)
                        continue
                    try:
                        os.link(path, dest)
                    except FileExistsError:
                        if not dest.is_file() or _file_digest(dest) != _file_digest(path):
                            raise ArtifactError("tile CID collision with different bytes: " + path.name) from None
                        continue
                    linked.append(dest)
            except Exception:
                for dest in linked:
                    dest.unlink(missing_ok=True)
                raise
        else:
            os.replace(stage / TILE_DIR, tile_dir)
        return unsigned.with_tile_paths({
            cid: tile_dir / path.name for cid, path in unsigned.tile_paths.items()
        })
    finally:
        if stage.exists():
            shutil.rmtree(stage)
