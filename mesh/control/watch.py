"""Partition watch cache (CONTRACTS.md A7-01..A7-03). A routing/performance HINT only.

Snapshot the partition prefix at one revision r (paginated at r), then apply the watch
stream from r+1, one revision at a time. On compaction past the watcher or a broken
stream the cache is marked unready, discarded and rebuilt from a fresh snapshot.
Nothing authorizes an effect from this cache: every effect still runs its transaction
compares (A7-02). Trainers never hold etcd watches; relays fan out (A7-03).
"""

from __future__ import annotations

import logging
import threading
from typing import Callable

from . import schema as S
from .client import Compacted, EtcdControlStore, Row, StoreError, StoreUnavailable

log = logging.getLogger(__name__)


class WatchCache:
    def __init__(self, store: EtcdControlStore, partition: S.Partition, *,
                 on_change: Callable[[int, list[tuple[str, Row | None]]], None] | None = None):
        self.store = store
        self.p = partition
        self.on_change = on_change
        self.rows: dict[str, Row] = {}
        self.revision = 0
        self.ready = threading.Event()
        self.resyncs = 0
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._watch = None
        self._t = threading.Thread(target=self._run, name=f"watch-{partition.label}", daemon=True)

    def start(self) -> "WatchCache":
        self._t.start()
        return self

    def stop(self) -> None:
        self._stop.set()
        w = self._watch
        if w is not None:
            w.close()
        self._t.join(timeout=5)

    def get(self, suffix: str) -> Row | None:
        """Hint lookup; returns None while unready (callers then read linearizably)."""
        if not self.ready.is_set():
            return None
        with self._lock:
            return self.rows.get(self.p.key(suffix))

    def snapshot(self) -> tuple[int, dict[str, Row]]:
        with self._lock:
            return self.revision, dict(self.rows)

    def _resnapshot(self) -> None:
        self.ready.clear()
        rows, rev = self.store.range_prefix(self.p.prefix)
        with self._lock:
            self.rows = {r.key: r for r in rows}
            self.revision = rev
        self.resyncs += 1
        self.ready.set()

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                self._resnapshot()
                self._watch = self.store.watch(self.p.prefix, self.revision + 1)
                for batch in self._watch:
                    if self._stop.is_set():
                        return
                    changes = []
                    with self._lock:
                        for ev in batch.events:
                            if ev.type == "DELETE":
                                self.rows.pop(ev.row.key, None)
                                changes.append((ev.row.key, None))
                            else:
                                self.rows[ev.row.key] = ev.row
                                changes.append((ev.row.key, ev.row))
                        self.revision = batch.revision
                    if self.on_change is not None:
                        self.on_change(batch.revision, changes)
                # stream ended (error or server close): discard and rebuild
                self.ready.clear()
            except Compacted:
                log.info("watch %s compacted past revision %s; re-snapshot", self.p.label, self.revision)
                self.ready.clear()
            except (StoreUnavailable, StoreError) as exc:
                log.warning("watch %s: %s", self.p.label, exc)
                self.ready.clear()
                self._stop.wait(0.5)
            except Exception:  # noqa: BLE001 - a hint cache must never die silently; rebuild instead
                log.exception("watch %s failed; re-snapshot", self.p.label)
                self.ready.clear()
                self._stop.wait(0.5)
