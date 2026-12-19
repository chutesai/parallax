"""Validation contract helper and optional async tile prefetch wrapper.

The unified production canon path lives in ``mesh.data.grants`` (etcd DataAuthority),
``mesh.data.canon_authority_state``, ``mesh.data.canon_server``, ``mesh.data.canon_stream``,
and ``mesh.data.canon_val``. The legacy parallel SQLite grant authority and flat-tile
corpus copier have been removed.
"""
from __future__ import annotations

from collections import OrderedDict
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
import threading
from typing import Any, Callable, Mapping

from mesh.data.canon_val import verify_and_load_val

__all__ = [
    "AsyncTilePrefetchSource",
    "verify_trainer_val_contract",
]


class AsyncTilePrefetchSource:
    """Optional background prefetch wrapper for legacy tile-based ``FleetStream`` runs."""

    def __init__(
        self,
        upstream: Callable[[bytes, int], bytes],
        manifest: Any,
        *,
        prefetch_ahead: int = 2,
        max_workers: int = 2,
    ) -> None:
        self._upstream = upstream
        self._manifest = manifest
        self._prefetch_ahead = max(0, int(prefetch_ahead))
        self._pool = ThreadPoolExecutor(max_workers=max(1, int(max_workers)), thread_name_prefix="tile-prefetch")
        self._lock = threading.Lock()
        self._futures: OrderedDict[bytes, Future[bytes]] = OrderedDict()
        self._cid_to_idx: dict[bytes, int] = {}
        tiles = getattr(manifest, "body", {}).get("tiles") or []
        for idx, t in enumerate(tiles):
            self._cid_to_idx[bytes(t["cid"])] = idx

    def __call__(self, cid: bytes, token_count: int) -> bytes:
        with self._lock:
            fut = self._futures.pop(cid, None)
        data = fut.result() if fut is not None else self._upstream(cid, token_count)
        idx = self._cid_to_idx.get(cid)
        if idx is not None and self._prefetch_ahead > 0:
            tiles = self._manifest.body["tiles"]
            for nxt in range(idx + 1, min(len(tiles), idx + 1 + self._prefetch_ahead)):
                ncid = bytes(tiles[nxt]["cid"])
                ntok = int(tiles[nxt]["token_count"])
                with self._lock:
                    if ncid not in self._futures:
                        self._futures[ncid] = self._pool.submit(self._upstream, ncid, ntok)
                        while len(self._futures) > self._prefetch_ahead * 4:
                            self._futures.popitem(last=False)
        return data

    def close(self) -> None:
        self._pool.shutdown(wait=False, cancel_futures=True)


def verify_trainer_val_contract(
    contract: Mapping[str, Any],
    cache_dir: str | Path,
    *,
    run_object: Mapping[str, Any],
    name: str,
) -> tuple[Path, list[str]]:
    """Fail-closed validation artifact verification against signed ``RunObject['canon_corpus']``."""
    return verify_and_load_val(contract, cache_dir, run_object=run_object, name=name)
