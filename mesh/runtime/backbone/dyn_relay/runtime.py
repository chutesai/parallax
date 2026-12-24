"""Relay control services, durable head closure and pulled views.

The CIDStore directory is the X2 seam: sidecars may put verified CID bytes and
atomically install a signed head-pointer in `latest.cbor`. No network address,
private key or mutable quorum authority is accepted through that seam.
"""

from __future__ import annotations

import contextlib
import copy
from contextvars import ContextVar
import fcntl
import logging
import os
import tempfile
import threading
import time
from collections import OrderedDict, deque
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from contextlib import contextmanager, nullcontext, ExitStack
from dataclasses import dataclass, field
from pathlib import Path
from queue import Empty, Queue

from mesh.control import (
    cache_budget as _cb,
    controls,
    genesis,
    heads,
    quorum,
    replay,
)
from mesh.control import (
    members as M,
)
from mesh.control import (
    projection as P,
)
from mesh.control import (
    schema as S,
)
from mesh.control import (
    txn as T,
)
from mesh.control import head_sections as _head_sections
from mesh.control import store_recovery as _store_recovery
from mesh.control.client import (
    AmbiguousCommit,
    Compacted,
    EtcdControlStore,
    Put,
    StoreError,
    StoreUnavailable,
    TxnResult,
    prefix_end,
)
from mesh.control.lease import Election
from mesh.control.members_service import ControlKeyDirectory, MembersService
from mesh.control.relays import RELAY_INDEX, build_relay_set, genesis_rows
from mesh.control.watch import WatchCache
from mesh.identity import certificates as C
from mesh.identity.join import (
    JoinAdmission,
    JoinVerifier,
    build_join_certificate,
    build_join_reply,
)
from mesh.identity.keys import NodeIdentity
from mesh.identity.signing import (
    KeyEntry,
    MemoryReplyCache,
    NegotiationPolicy,
    RpcAuthenticator,
)
from mesh.runtime.backbone.dyn_handlers.publication import HEAD as EXPERT_HEAD, source_copy_digest
from mesh.discovery.records import XFER_V2
from mesh.wire import cbor, envelope, ids
from mesh.wire.status import DynError
from mesh.wire.status import DynStatus as D

from .trace import Trace, traced
from .drain import GrantDrain, HeartbeatDrain, drain_heartbeat
from .recovery import CommittedProjection, HeartbeatDirectory, StoreRecovery, recovering_heartbeat

log = logging.getLogger(__name__)


class _HandoffSourceAdvanced(Exception):
    """A complete handoff or departure source arrived before T43 allocated its journal."""


def head_blob_gc_enabled(run_object) -> bool:
    """Whether the heads service collects the head blobs it no longer serves: a sealed relay tier policy
    decides; MESH_RELAY_BLOB_GC is read only by a relay without one (design ruling: the variable used to
    switch the sealed collection off)."""
    if isinstance(run_object, dict) and isinstance(run_object.get("relay_tier_policy"), dict):
        return True
    raw = os.environ.get("MESH_RELAY_BLOB_GC")
    return raw is not None and raw.strip().lower() in ("1", "true", "yes", "on")


class MeteredControlStore(EtcdControlStore):
    """Count mutating transaction and KeepAlive requests, including failures."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.budget_lock = threading.Lock()
        self.budget_counts = {"txn": 0, "keepalive": 0}
        # Sealed relay_tier_policy.wide_area.store_home_s (None: as before, the endpoint that answered last
        # stays first for good): the configured order, and since when another endpoint than its first is used.
        self.home_after_s: float | None = None
        self._home_order = list(self.endpoints)
        self._away_since: float | None = None

    def _go_home_if_due(self) -> None:
        """Voters in several regions: the endpoint list is given nearest first. One failed call moved a far
        voter to the front and every later call paid its distance until IT failed. With the sealed time the
        configured order is tried again after that long (a first endpoint that still fails costs one attempt)."""
        if self.home_after_s is None or self._away_since is None:
            return
        if time.monotonic() - self._away_since >= self.home_after_s:
            with self._lock:
                if set(self._home_order) == set(self.endpoints):
                    self.endpoints = list(self._home_order)
                self._away_since = None

    def _accept_cluster(self, endpoint, cluster_id):
        accepted = super()._accept_cluster(endpoint, cluster_id)
        if accepted and cluster_id is not None:
            self._local.answer_endpoint = endpoint
        return accepted

    def _post(self, path, body, **kwargs):
        kind = (
            "txn"
            if path == "/v3/kv/txn" and kwargs.get("mutating")
            else "keepalive"
            if path == "/v3/lease/keepalive"
            else None
        )
        if kind:
            with self.budget_lock:
                self.budget_counts[kind] += 1
        trace = getattr(self, "trace", None)
        scope = trace.stage("etcd", path=path, mutating=kwargs.get("mutating", False)) if trace is not None and trace.fd is not None else nullcontext()
        recovery = getattr(self, "recovery", None)
        if kwargs.get("endpoints") is None:
            self._go_home_if_due()
        try:
            with scope:
                result = super()._post(path, body, **kwargs)
        except StoreUnavailable:
            # A single endpoint's failed identity/probe read says nothing about
            # the other members. Only a complete walk can announce DOWN.
            if recovery is not None and kwargs.get("endpoints") is None:
                recovery.unavailable()
            raise
        if recovery is not None:
            recovery.succeeded()
        endpoint = getattr(self._local, "answer_endpoint", None)
        if endpoint is not None:
            with self._lock:
                # WatchStream opens endpoints[0]. A successful quorum read must
                # move it off a dead voter, preserving A7-01 cluster quarantine.
                if endpoint in self.endpoints:
                    self.endpoints = [endpoint, *(e for e in self.endpoints if e != endpoint)]
                    if self.home_after_s is not None and self._home_order and endpoint != self._home_order[0]:
                        if self._away_since is None:
                            self._away_since = time.monotonic()
        return result

    def budget_sample(self):
        with self.budget_lock:
            return dict(self.budget_counts)


@dataclass(frozen=True)
class _RegistrationCancellation:
    stop: threading.Event
    request: threading.Event | None

    def is_set(self):
        return self.stop.is_set() or (self.request is not None and self.request.is_set())


@dataclass
class HeartbeatWaiter:
    report: dict
    received: int
    ready: threading.Event = field(default_factory=threading.Event)
    outcome: object = None


class _RevokeTransactions:
    """T-05/T-06: compose disjoint effects without changing their guards.

    This store view exists only inside a joined revoke pool. Heartbeats and
    every other service retain the original store. Reads remain unchanged.
    """

    thread_name = "dyn-revoke-txn"

    def __init__(self, store, partition, limit, *, collect_wait=0.002):
        self.store, self.partition, self.limit = store, partition, limit
        self.collect_wait = collect_wait
        self.queue = Queue()
        self.lock = threading.Lock()
        self.error = None
        self.thread = threading.Thread(target=self._run, name=self.thread_name)

    def __getattr__(self, name):
        return getattr(self.store, name)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *args):
        self.queue.put(None)
        self.thread.join()

    def txn(self, compares, success, failure=()):
        if failure:
            return self.store.txn(compares, success, failure)
        tx = T.Txn(self.partition, max_ops=self.limit)
        tx.compares, tx.success = list(compares), list(success)
        tx.check_budget()
        future = Future()
        with self.lock:
            if self.error is not None:
                raise self.error
            self.queue.put((tx, future))
        return future.result()

    def _groups(self, jobs):
        group = []
        parent = T.Txn(self.partition, max_ops=self.limit)
        for tx, future in jobs:
            writes = {op.key for op in tx.success}
            old_writes = {op.key for op in parent.success}
            # [DECISION] Never group write/write or write/guard dependencies.
            # Only byte-identical complete predicates may be deduplicated.
            dependent = bool(
                writes & (old_writes | {cmp.key for cmp in parent.compares})
                or old_writes & {cmp.key for cmp in tx.compares}
            )
            candidate = T.Txn(self.partition, max_ops=self.limit)
            candidate.compares = list(dict.fromkeys([*parent.compares, *tx.compares]))
            candidate.success = [*parent.success, *tx.success]
            try:
                candidate.check_budget()  # A0-11 sealed operation AND byte caps.
                fits = True
            except T.LimitExceeded:
                fits = False
            if group and (dependent or not fits):
                yield parent, group
                parent, group = tx, [(tx, future)]
            else:
                parent, group = candidate, [*group, (tx, future)]
        if group:
            yield parent, group

    def _run(self):
        active = []
        try:
            while True:
                job = self.queue.get()
                if job is None:
                    return
                active = [job]
                until = time.monotonic() + self.collect_wait
                closing = False
                while True:
                    try:
                        job = self.queue.get(timeout=max(0, until - time.monotonic()))
                    except Empty:
                        break
                    if job is None:
                        closing = True
                        break
                    active.append(job)
                for parent, group in self._groups(active):
                    try:
                        result = self.store.txn(parent.compares, parent.success)
                    except Exception as exc:
                        # A0-16: each unchanged effect resolves its own receipt
                        # after ambiguity; definite failures keep their status.
                        for _, future in group:
                            future.set_exception(exc)
                    else:
                        if not result.succeeded and len(group) > 1:
                            # A0-16: diagnose each child with its own guards.
                            # A failed sibling must not cause contention sleeps
                            # on the joined members/heartbeat thread.
                            for tx, future in group:
                                try:
                                    future.set_result(self.store.txn(tx.compares, tx.success))
                                except Exception as exc:
                                    future.set_exception(exc)
                            continue
                        offset = 0
                        for tx, future in group:
                            responses = result.responses[offset:offset + len(tx.success)]
                            future.set_result(TxnResult(result.succeeded, result.revision, responses))
                            offset += len(tx.success)
                        log.debug("dyn revoke txn group=%d ops=%d", len(group), parent.op_count)
                active = []
                if closing:
                    return
        except BaseException as exc:
            with self.lock:
                self.error = exc
                while True:
                    try:
                        job = self.queue.get_nowait()
                    except Empty:
                        break
                    if job is not None:
                        active.append(job)
            for _, future in active:
                if not future.done():
                    future.set_exception(exc)

class _ProjectionTransactions(_RevokeTransactions):
    thread_name = "dyn-project-txn"


class HeartbeatQueue:
    """Caller holds the runtime lock only for queue operations, never etcd I/O."""

    # [DECISION] Partial batches become eligible at age 25ms; full batches
    # of nine are immediately ready. Zero-age partial flushing exceeded the
    # control-write budget at 100 reports/s; 250ms saturated sealed admission.
    max_age_ms = 25

    def __init__(self):
        self.pending = []

    def submit(self, report, received):
        waiter = HeartbeatWaiter(report, received)
        self.pending.append(waiter)
        return waiter

    def fail_pending(self, status):
        """Caller holds the runtime lock while retiring this members term."""
        pending, self.pending = self.pending, []
        for waiter in pending:
            if not waiter.ready.is_set():
                waiter.outcome = T.Outcome(status)
                waiter.ready.set()

    def take(self, now, *, exclude=()):
        if not self.pending:
            return []
        seen, batch, remaining = set(exclude), [], []
        for waiter in self.pending:
            pid = waiter.report["participant_id"]
            if len(batch) < 9 and pid not in seen:
                seen.add(pid)
                batch.append(waiter)
            else:
                remaining.append(waiter)
        if len(batch) < 9 and now - self.pending[0].received < self.max_age_ms:
            return []
        self.pending = remaining
        return batch


_HEAD_GC_FAST_LOGGED = False
_CIDSTORE_HOT_CACHE_LOGGED = False
_V5_DESC_CACHE_FIRST_LOGGED = False
_CIDSTORE_LEGACY_FADVISE_MIN_BYTES = 384 << 10
_CIDSTORE_DEFAULT_FADVISE_MIN_BYTES = 8 << 20
_V5_DESC_CACHE_MAX_ENTRIES = 512


def head_gc_fast_enabled() -> bool:
    """Kill switch for fast O(1) retained-head GC (default ON)."""
    global _HEAD_GC_FAST_LOGGED
    raw = os.environ.get("MESH_HEAD_GC_FAST", "1").strip().lower()
    enabled = raw not in ("0", "false", "no", "off")
    if not _HEAD_GC_FAST_LOGGED:
        _HEAD_GC_FAST_LOGGED = True
        log.info("HEAD_GC_FAST enabled=%d env=%r", int(enabled), raw)
    return enabled


def cidstore_fadvise_min_bytes() -> int:
    """Minimum blob size before CIDStore drops pages via POSIX_FADV_DONTNEED.

    Hot control-plane snapshots (384-716 KiB) are read dozens of times per second
    across relay threads; evicting them at 384 KiB drove 47 MB/s of redundant NVMe
    reads across all three relays. Default ON raises the floor to 8 MiB; set
    MESH_CIDSTORE_KEEP_HOT_CACHE=0 to restore the legacy 384 KiB threshold.
    """
    global _CIDSTORE_HOT_CACHE_LOGGED
    raw = os.environ.get("MESH_CIDSTORE_KEEP_HOT_CACHE", "1").strip().lower()
    keep_hot = raw not in ("0", "false", "no", "off")
    override = os.environ.get("MESH_CIDSTORE_FADVISE_MIN_BYTES", "").strip()
    if not keep_hot:
        thresh = _CIDSTORE_LEGACY_FADVISE_MIN_BYTES
    elif override:
        try:
            thresh = max(0, int(override))
        except ValueError:
            thresh = _CIDSTORE_DEFAULT_FADVISE_MIN_BYTES
    else:
        thresh = _CIDSTORE_DEFAULT_FADVISE_MIN_BYTES
    if not _CIDSTORE_HOT_CACHE_LOGGED:
        _CIDSTORE_HOT_CACHE_LOGGED = True
        log.info(
            "CIDSTORE_HOT_CACHE keep_hot=%d fadvise_min_bytes=%d env=%r",
            int(keep_hot),
            thresh,
            raw,
        )
    return thresh


_V5_PUBLISH_PINS: ContextVar[set[bytes] | None] = ContextVar("v5_publish_pins", default=None)


def v5_desc_cache_first_enabled() -> bool:
    """Kill switch for cache-first v5 head descriptor lookup (default ON)."""
    global _V5_DESC_CACHE_FIRST_LOGGED
    raw = os.environ.get("MESH_V5_DESC_CACHE_FIRST", "1").strip().lower()
    enabled = raw not in ("0", "false", "no", "off")
    if not _V5_DESC_CACHE_FIRST_LOGGED:
        _V5_DESC_CACHE_FIRST_LOGGED = True
        log.info(
            "V5_DESC_CACHE_FIRST enabled=%d max_entries=%d env=%r",
            int(enabled),
            _V5_DESC_CACHE_MAX_ENTRIES,
            raw,
        )
    return enabled


def _sync_directory(path):
    directory = os.open(path, os.O_RDONLY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)


def _replace_synced_file(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".r0-")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
            fadv_min = cidstore_fadvise_min_bytes()
            if fadv_min > 0 and len(data) >= fadv_min and hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED"):
                try:
                    os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
                except OSError:
                    pass
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def atomic_write(path, data):
    _replace_synced_file(path, data)
    _sync_directory(Path(path).parent)


class _IncomingHead:
    """Unaccepted original transport inventory for native cold contact only.

    Its pointer is never installed in CIDStore or offered as live authority.
    The native child must obtain and authenticate the full B4.5 closure.
    """
    publishable = False

    def __init__(self, sink, doc):
        from mesh.control.head_delivery import omitted
        self.sink, self.doc = sink, doc
        self.missing_page_sizes = omitted(doc)

    def pointer(self):
        return self.doc['pointer']

    def required_get(self, cid):
        return self.sink.required_get(cid)


class CIDStore:
    """X2 local API: put(cid, bytes), get(cid), publish(head, pointer), pointer()."""

    def __init__(self, directory, *, immutable_dir=None):
        self.on_put = None
        self.on_put_batch = None
        self._pointer_lock = threading.RLock()
        # [DECISION] Evict only values known from a published controls closure.
        # On restart, retain corrupt files until publication verifies their source.
        self._control_value_cids = set()
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True, mode=0o700)
        self._immutable_dir = None if immutable_dir is None else Path(immutable_dir)
        self._immutable_cache_mtime_ns = None
        self._immutable_cache_names = frozenset()
        self._verified_immutable = set()
        self._verified_local = set()
        # CIDs whose durable write AND readback bridge both completed here.
        self._bridged = set()
        # Sealed relay tier policy only (set by the relay runtime; 0 keeps every read a full
        # read and hash): bytes of verified local blobs kept in memory. An entry is used only
        # while the file's modification time, size and inode are what they were when its
        # bytes were read and hashed; a changed file is read and hashed again.
        self.verified_read_cache_bytes = 0
        self._verified_reads = OrderedDict()
        self._verified_reads_used = 0
        self._verified_reads_lock = threading.Lock()

    def _write_blob(self, cid, data, *, sync_parent):
        if not ids.is_cid(cid) or ids.cid(data) != cid:
            raise ValueError("blob CID mismatch")
        if self._immutable_dir is not None:
            if cid in self._verified_immutable:
                return
            try:
                if (self._immutable_dir / cid.hex()).read_bytes() == data:
                    self._verified_immutable.add(cid)
                    return
            except FileNotFoundError:
                pass
        path = self.directory / cid.hex()
        if cid in self._verified_local:
            try:
                if path.stat().st_size == len(data):
                    return
            except FileNotFoundError:
                self._verified_local.discard(cid)
        try:
            if path.read_bytes() == data:
                self._verified_local.add(cid)
                return
        except FileNotFoundError:
            pass
        if sync_parent:
            atomic_write(path, data)
        else:
            _replace_synced_file(path, data)
        self._verified_local.add(cid)

    def put(self, cid, data):
        self._write_blob(cid, data, sync_parent=True)
        bridged = True
        if self.on_put is not None:
            bridged = self.on_put(cid, data) is not False
        if bridged:
            self._bridged.add(cid)

    def put_delivery(self, rows):
        """Durably stage one immutable quorum delivery before publishing its head."""
        rows = tuple(rows)
        if heads.head_publish_fast_path_enabled():
            rows = tuple((cid, data) for cid, data in rows if not self._staged(cid, data))
            if not rows:
                return
        def stage(batch):
            with ids.digesting_scope():
                for cid, data in batch:
                    self._write_blob(cid, data, sync_parent=False)

        if len(rows) > 1:
            workers = min(8, len(rows))
            with ThreadPoolExecutor(workers, thread_name_prefix="delivery-fsync") as writer:
                futs = [writer.submit(stage, rows[i::workers]) for i in range(workers)]
                for fut in futs:
                    fut.result()
        else:
            stage(rows)
        # Also commit names left by a failed barrier on the preceding
        # attempt. Authoritative adoption and the readback bridge both follow.
        _sync_directory(self.directory)
        if self.on_put_batch is not None:
            if self.on_put_batch(rows) is not False:
                self._bridged.update(cid for cid, _ in rows)
        elif self.on_put is not None:
            for cid, data in rows:
                if self.on_put(cid, data) is not False:
                    self._bridged.add(cid)
        else:
            self._bridged.update(cid for cid, _ in rows)

    def immutable_names_snapshot(self):
        """Return frozenset of immutable blob hex names using an mtime-guarded cache."""
        if self._immutable_dir is None:
            return frozenset()
        try:
            mtime_ns = os.stat(self._immutable_dir).st_mtime_ns
        except OSError:
            self._immutable_cache_mtime_ns = None
            self._immutable_cache_names = frozenset()
            return frozenset()
        if mtime_ns != self._immutable_cache_mtime_ns:
            try:
                names = frozenset(
                    entry.name
                    for entry in os.scandir(self._immutable_dir)
                    if entry.is_file()
                )
            except OSError:
                return frozenset()
            self._immutable_cache_names = names
            self._immutable_cache_mtime_ns = mtime_ns
        return self._immutable_cache_names

    def is_immutable(self, cid):
        if self._immutable_dir is None or not ids.is_cid(cid):
            return False
        if head_gc_fast_enabled():
            if cid in self._verified_immutable:
                return True
            return cid.hex() in self.immutable_names_snapshot()
        return (self._immutable_dir / cid.hex()).is_file()

    def verified_read_cache_used_bytes(self):
        return self._verified_reads_used

    def _verified_read(self, cid):
        """(signature of the local file now, cached bytes or None). Signature None: no cache."""
        try:
            st = os.stat(self.directory / cid.hex())
        except OSError:
            return None, None
        signature = (st.st_mtime_ns, st.st_size, st.st_ino)
        with self._verified_reads_lock:
            hit = self._verified_reads.get(cid)
            if hit is not None:
                if hit[0] == signature:
                    self._verified_reads.move_to_end(cid)
                    return signature, hit[1]
                self._verified_reads_used -= len(hit[1])
                del self._verified_reads[cid]
        return signature, None

    def _remember_verified_read(self, cid, signature, data, limit):
        if len(data) > limit // 4:
            return
        with self._verified_reads_lock:
            old = self._verified_reads.pop(cid, None)
            if old is not None:
                self._verified_reads_used -= len(old[1])
            self._verified_reads[cid] = (signature, data)
            self._verified_reads_used += len(data)
            while self._verified_reads_used > limit and self._verified_reads:
                _, (_, dropped) = self._verified_reads.popitem(last=False)
                self._verified_reads_used -= len(dropped)

    def get(self, cid):
        if not ids.is_cid(cid):
            raise DynError(D.RECORD_REJECTED, "invalid blob CID")
        data = None
        read_limit = self.verified_read_cache_bytes
        signature = None
        if read_limit > 0:
            signature, cached = self._verified_read(cid)
            if cached is not None:
                return cached
        local = False
        try:
            p = self.directory / cid.hex()
            with open(p, "rb") as fh:
                data = fh.read()
                local = True
                fadv_min = cidstore_fadvise_min_bytes()
                if fadv_min > 0 and hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED") and len(data) >= fadv_min:
                    try:
                        os.posix_fadvise(fh.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
                    except OSError:
                        pass
        except FileNotFoundError:
            if self._immutable_dir is not None:
                try:
                    p = self._immutable_dir / cid.hex()
                    with open(p, "rb") as fh:
                        data = fh.read()
                        fadv_min = cidstore_fadvise_min_bytes()
                        if fadv_min > 0 and hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED") and len(data) >= fadv_min:
                            try:
                                os.posix_fadvise(fh.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
                            except OSError:
                                pass
                except FileNotFoundError:
                    return None
            else:
                return None
        if ids.cid(data) != cid:
            if cid in self._control_value_cids:
                (self.directory / cid.hex()).unlink(missing_ok=True)
                log.error("ALARM: corrupted local closure blob removed: %s", cid.hex())
            else:
                log.error("ALARM: corrupted local closure blob retained: %s", cid.hex())
            raise DynError(D.REFUSED_DIGEST, "corrupted closure blob")
        if local and signature is not None:
            self._remember_verified_read(cid, signature, data, read_limit)
        return data

    def required_get(self, cid):
        """B3.12: local storage corruption is retryable, with its alarm preserved."""
        try:
            return self.get(cid)
        except DynError as exc:
            if exc.status == D.REFUSED_DIGEST:
                raise DynError(
                    D.RETRY_UNAVAILABLE, "local closure CID mismatch"
                ) from None
            raise

    def _staged(self, cid, data):
        # Already durably written AND bridged (put/put_delivery completed,
        # including on_put) by this process. A write whose barrier or bridge
        # failed is not staged and takes the full path again.
        if cid not in self._bridged or cid not in self._verified_local:
            return False
        try:
            return (self.directory / cid.hex()).stat().st_size == len(data)
        except FileNotFoundError:
            self._verified_local.discard(cid)
            self._bridged.discard(cid)
            return False

    def publish(self, head, pointer):
        # Callers stage both immutable blobs BEFORE taking the relay head lock.
        # Only the pointer flip (one small fsynced rename) remains here; an
        # unstaged blob still takes the full original path.
        for blob in (head, pointer):
            cid = ids.cid(blob)
            if not self._staged(cid, blob):
                self.put(cid, blob)
        with self._pointer_lock, open(self.directory / ".pointer.lock", "a+b") as lock:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
            previous = self.pointer()
            new = envelope.open_envelope(pointer)["_body"]
            if new["head_cid"] != ids.cid(head):
                raise DynError(D.REFUSED_DIGEST)
            if previous:
                old = envelope.open_envelope(previous)["_body"]
                if new["seq"] < old["seq"]:
                    raise DynError(D.HEAD_BELOW_FLOOR)
                if new["seq"] == old["seq"]:
                    if new["head_cid"] != old["head_cid"]:
                        raise DynError(D.REFUSED_DIGEST)
                    return
            atomic_write(self.directory / "latest.cbor", pointer)

    def pointer(self):
        if self.verified_read_cache_bytes > 0:
            # Sealed relay tier policy: the pointer file is read again only when its modification
            # time, size or inode changed (it is replaced by rename on every publish).
            path = self.directory / "latest.cbor"
            try:
                st = os.stat(path)
            except FileNotFoundError:
                self._pointer_read = None
                return None
            signature = (st.st_mtime_ns, st.st_size, st.st_ino)
            hit = getattr(self, "_pointer_read", None)
            if hit is not None and hit[0] == signature:
                return hit[1]
            try:
                data = path.read_bytes()
            except FileNotFoundError:
                self._pointer_read = None
                return None
            self._pointer_read = (signature, data)
            return data
        try:
            return (self.directory / "latest.cbor").read_bytes()
        except FileNotFoundError:
            return None


def trainer_view(head, head_env, sink, pid, inc, seed, *, now_ms=None, budget=None, light_head_pterm=None, learner_tier_allowed=False):
    """B3.3.2: select only rows in the cited closure, never newer quorum rows.

    C-RC2-13 controls and values come from the same immutable head closure.
    """

    def blob(cid):
        if budget is not None:
            budget.check()
        try:
            data = sink.get(cid)
        except DynError as exc:
            if exc.status == D.REFUSED_DIGEST:
                raise DynError(
                    D.RETRY_UNAVAILABLE, "head closure CID mismatch"
                ) from None
            raise
        if data is None:
            raise DynError(D.RETRY_UNAVAILABLE, "head closure incomplete")
        if ids.cid(data) != cid:
            raise DynError(D.RETRY_UNAVAILABLE, "head closure CID mismatch")
        return data

    def snapshot(field):
        data = blob(head[field])
        elems = cbor.decode(data)
        S.snapshot_bytes(elems)
        return elems

    source = next(
        (
            e["row"]
            for e in snapshot("participant_term_snapshot_cid")
            if (e["domain"], e["partition"], e["k"]) == ("members", "0", "pterm/" + pid)
        ),
        None,
    )
    if source is None and light_head_pterm is not None:
        source = bytes(light_head_pterm)
    if source is None:
        if not learner_tier_allowed:
            raise DynError(D.RETRY_UNAVAILABLE, "participant not yet in published head")
        from mesh.control import learner_tier as _LT
        term = _LT.tier_learner_participant_term(head, pid, inc)
    else:
        term = M.PARTICIPANT_TERM.decode(source)
        if term["participant_id"] != pid:
            raise DynError(D.REFUSED_BINDING, "participant_term subject mismatch")
        if term["status"] != "live":
            raise DynError(D.REFUSED_AUTH, "participant not live")
        if term["incarnation"] < inc:
            raise DynError(D.RETRY_UNAVAILABLE, "head predates this incarnation")
        if term["incarnation"] > inc:
            raise DynError(D.INCARNATION_STALE)
    policy_bytes = blob(head["policy_cid"])
    policy = S.POLICY_COPIES.decode(policy_bytes)
    orders_bytes = blob(policy["orders_cid"])
    orders = cbor.decode(orders_bytes)
    cbor.check_iarray(orders, ("participant_id",))
    control_array = cbor.decode(blob(policy["controls_cid"]))
    cbor.check_iarray(control_array, ("name",))
    control_rows = [cbor.encode(row) for row in control_array]
    values = {row["values_cid"]: blob(row["values_cid"]) for row in control_array}
    view_controls, control_values = controls.trainer_view_controls(
        policy_bytes, control_rows, values
    )
    rs = S.RELAY_SET.decode(envelope.open_envelope(blob(head["relay_set_cid"]))["body"])
    if ids.peer_id(envelope.pubkey_of_seed(seed)) not in {
        r["peer_id"] for r in rs["entries"]
    }:
        raise DynError(D.NOT_IN_RELAY_SET)
    owns = [] if source is None else [
        cbor.decode(e["row"])
        for e in snapshot("own_snapshot_cid")
        if e["domain"] == "ownership"
        and (
            cbor.decode(e["row"]).get("holder_pid"),
            cbor.decode(e["row"]).get("holder_inc"),
        )
        == (pid, inc)
    ]
    xfers = [] if source is None else [
        cbor.decode(e["row"])
        for e in snapshot("xfer_snapshot_cid")
        if e["domain"] == "ownership"
        and any(
            (
                cbor.decode(e["row"]).get(role + "_pid"),
                cbor.decode(e["row"]).get(role + "_inc"),
            )
            == (pid, inc)
            for role in ("from", "to")
        )
        and cbor.decode(e["row"]).get("status") == "OPEN"
    ]
    body = dict(
        v=1,
        **S.binding_of(head),
        head_cid=ids.cid(head_env),
        head_seq=head["seq"],
        lineage_generation=head["lineage_generation"],
        time_unix_ms=now_ms or time.time_ns() // 1_000_000,
        participant_id=pid,
        participant_term=term,
        policy=policy,
        run_status=policy["run_status"],
        own_rows=owns,
        xfer_rows=xfers,
        orders=[r for r in orders if r["participant_id"] in (pid, "*")],
        controls=view_controls,
        control_values=control_values,
        **{k: head[k] for k in ("relay_set_cid", "run_object_cid", "crl_cid")},
    )
    fence = next(
        (
            e["row"]
            for e in snapshot("fence_snapshot_cid")
            if (e["domain"], e["partition"], e["k"])
            == ("members", "0", f"fence/{pid}/{inc}")
        ),
        None,
    )
    if fence is not None:
        body["fence"] = M.FENCE_RECORD.decode(fence)
    if budget is not None:
        budget.check()
    result = envelope.sign("trainer-view", body, seed)
    if budget is not None:
        budget.check()
    return result


def policy_view_cache_enabled(run_object=None) -> bool:
    """Kill switch MESH_SCALE_CACHE_POLICY_VIEW (default ON under open_admission)."""
    raw = os.environ.get("MESH_SCALE_CACHE_POLICY_VIEW")
    if raw is not None:
        return raw.strip().lower() not in ("0", "false", "no", "off")
    if run_object is not None:
        from mesh.control import open_admission as OA
        return OA.is_open_admission(run_object)
    return False


def policy_clock_cache_s(run_object=None) -> float:
    """Kill switch MESH_SCALE_CLOCK_CACHE_MS (default 250ms under open_admission, 0=off)."""
    raw = os.environ.get("MESH_SCALE_CLOCK_CACHE_MS")
    if raw is not None:
        try:
            ms = float(raw.strip())
            return max(0.0, ms / 1000.0)
        except ValueError:
            return 0.0
    if run_object is not None:
        from mesh.control import open_admission as OA
        if OA.is_open_admission(run_object):
            return 0.25
    return 0.0


class PolicyView:
    """One committed WatchCache row per dispatcher evaluation; hint only."""

    def __init__(self, cache, binding, *, projection=None, clock=None, implemented_versions=(1,), run_object=None):
        self.cache, self.binding = cache, binding
        self.projection = projection
        self.clock = clock or (lambda: 0)
        self.versions = frozenset(implemented_versions)
        self.run_object = run_object
        self.local = threading.local()
        self._snap_lock = threading.Lock()
        self._ro_digest = (
            ids.sha256(S.RUN_OBJECTS.encode(run_object))
            if run_object is not None
            else None
        )
        self._cached_raw: bytes | None = None
        self._cached_decoded: tuple[dict, frozenset[int]] | None = None
        self._clock_val: int | None = None
        self._clock_expires: float = 0.0

    def _read_clock(self):
        ttl = policy_clock_cache_s(self.run_object)
        if ttl <= 0.0:
            return self.clock()
        now = time.monotonic()
        with self._snap_lock:
            if self._clock_val is not None and now < self._clock_expires:
                return self._clock_val
        val = self.clock()
        with self._snap_lock:
            self._clock_val = val
            self._clock_expires = time.monotonic() + ttl
        return val

    def _snapshot(self, raw):
        use_cache = policy_view_cache_enabled(self.run_object)
        if use_cache:
            cached = None
            with self._snap_lock:
                if self._cached_raw == raw and self._cached_decoded is not None:
                    cached = self._cached_decoded
            if cached is not None:
                policy, served = cached
                return PolicySnapshot(policy, self.binding, implemented_versions=served,
                                      committed_token_clock=self._read_clock())
        policy = S.POLICY_COPIES.decode(raw)
        if self.run_object is not None:
            expected_digest = (
                self._ro_digest
                if (use_cache and self._ro_digest is not None)
                else ids.sha256(S.RUN_OBJECTS.encode(self.run_object))
            )
            if (policy["v"] != self.run_object["v"] or
                    policy["run_object_digest"] != expected_digest):
                raise DynError(D.REFUSED_BINDING, "admission policy/run differs")
        served = frozenset(range(policy["protocol_version_min"], policy["protocol_version_max"] + 1))
        if not served <= self.versions:
            raise DynError(D.RETRY_UNAVAILABLE, "served protocol interval unavailable")
        if use_cache:
            with self._snap_lock:
                self._cached_raw = bytes(raw)
                self._cached_decoded = (policy, served)
        return PolicySnapshot(policy, self.binding, implemented_versions=served,
                              committed_token_clock=self._read_clock())

    def snapshot(self, *, heartbeat=False):
        if heartbeat and self.projection is not None:
            # A fresh linearizable row, or the SAME committed row for at most
            # N-30. Watch readiness never discards the heartbeat's policy cut.
            def fetch():
                row, _ = self.cache.store.get(self.cache.p.key("policy"))
                if row is None:
                    raise DynError(D.RETRY_UNAVAILABLE, "committed policy unavailable")
                return self._snapshot(row.value)
            return self.projection.read("policy", fetch)
        row = self.cache.get("policy")
        if row is None:
            row, _ = self.cache.store.get(self.cache.p.key("policy"))
            if row is None:
                raise DynError(D.RETRY_UNAVAILABLE, "committed policy cache unready")
        return self._snapshot(row.value)

    def begin_request(self, *, heartbeat=False):
        self.local.view = None
        view = self.snapshot(heartbeat=heartbeat)
        self.local.view = view
        return view

    def __getattr__(self, key):
        view = getattr(self.local, "view", None)
        return getattr(view if view is not None else self.snapshot(), key)


class PolicySnapshot:
    implemented_versions = frozenset({1})
    committed_token_clock = 0

    def __init__(self, p, binding, *, implemented_versions=(1,), committed_token_clock=0):
        self.implemented_versions = frozenset(implemented_versions)
        if type(committed_token_clock) is not int or committed_token_clock < 0:
            raise DynError(D.RETRY_UNAVAILABLE, "committed clock unavailable")
        self.committed_token_clock = committed_token_clock
        self.protocol_version_min, self.protocol_version_max = (
            p["protocol_version_min"],
            p["protocol_version_max"],
        )
        self.packages = frozenset(e["digest"] for e in p["packages"])
        self.packages_revoked = frozenset(p["packages_revoked"])
        self.valid_from_token = {
            e["digest"]: e["valid_from_token"] for e in p["packages"]
        }
        for k, value in S.binding_of(binding).items():
            setattr(self, k, value)

    def negotiation(self):
        return NegotiationPolicy(
            self.protocol_version_min,
            self.protocol_version_max,
            self.implemented_versions,
            self.valid_from_token,
            self.packages_revoked,
            self.committed_token_clock,
        )


@dataclass(frozen=True)
class ForwardAuth:
    v = 1
    auth: object
    signed_rpc_auth: bytes
    policy_view: object

    def __getattr__(self, key):
        return getattr(self.auth, key)


def reply_cache_max_scopes(run_object=None) -> int:
    """Kill switch MESH_SCALE_REPLY_CACHE_SCOPES for MemoryReplyCache.max_scopes.

    Default is 65536 under open_admission (4096 legacy), preventing the
    4096-scope REFUSED_LIMIT wall when N=1024..2048 learners with churn invoke
    multiple RPC methods. Set MESH_SCALE_REPLY_CACHE_SCOPES=0 to restore 4096.
    """
    raw = os.environ.get("MESH_SCALE_REPLY_CACHE_SCOPES")
    if raw is not None:
        s = raw.strip().lower()
        if s in ("0", "false", "no", "off"):
            return 4096
        try:
            return max(4096, int(s))
        except ValueError:
            pass
    if run_object is not None:
        from mesh.control import open_admission as OA
        if OA.is_open_admission(run_object):
            max_nodes = int((run_object.get("open_admission") or {}).get("max_nodes", 1024))
            return max(65536, max_nodes * 32)
    return 4096


class Authenticator:
    """B authentication with a coherent policy snapshot and original wrapper forwarding."""

    def __init__(self, runtime):
        self.runtime = runtime
        self.trace = getattr(runtime, "trace", None)
        from mesh.control import learner_tier as _LT_kd
        _kd_watch = (
            runtime.caches.get("members")
            if isinstance(runtime.ro, dict) and _LT_kd.is_enabled(runtime.ro)
            else None
        )
        self.directory = ControlKeyDirectory(
            runtime.store,
            runtime.members_partition,
            binding=runtime.binding,
            key_entry_factory=KeyEntry,
            run_object=runtime.ro,
            watch_cache=_kd_watch,
            hwm_path=getattr(runtime, "open_admission_hwm_path", None),
            head_log_head_provider=getattr(runtime, "signed_head_open_admit_log_head", None),
        )
        projection = getattr(runtime, "heartbeat_projection", None)
        self.heartbeat_directory = HeartbeatDirectory(self.directory, projection) if projection is not None else self.directory
        # Item 5 / Item 7 + the main lane open_admission: base 589306942 uses 4,096 scopes;
        # sealed 1k policies size for live fleet. Live identities' replay floors are NEVER
        # idle-evicted; dead identities are probed outside lock.
        ro = getattr(runtime, "ro", None)
        has_1k_policy = isinstance(ro, dict) and (
            isinstance(ro.get("relay_tier_policy"), dict) or isinstance(ro.get("open_admission"), dict)
        )
        base_scopes = reply_cache_max_scopes(ro)
        max_scopes = (
            max(base_scopes, 65536, int(ro.get("max_nodes", 1000)) * 16)
            if has_1k_policy
            else base_scopes
        )
        self.reply_cache = MemoryReplyCache(
            max_replies=4096,
            max_scopes=max_scopes,
            is_scope_live=self._is_scope_live,
        )
        from mesh.identity.signing import FairnessKeyCache
        self._fairness_cache = FairnessKeyCache(
            max_entries=max_scopes,
            max_rev_lag=64,
            ttl_s=30.0,
        )

    def _current_revision_hint(self) -> int | None:
        head = getattr(self.runtime, "_accepted_head", None)
        if isinstance(head, dict) and isinstance(head.get("seq"), int):
            return int(head["seq"])
        return None

    def _is_scope_live(self, scope) -> bool:
        """Return True iff the scope's (participant_id, incarnation) is still live and unfenced."""
        _gen, pid, inc, method = scope
        if inc == 0:
            # Join pre-join scope (inc=0): safe to evict once participant has any live inc>=1 or is absent.
            return False
        directory = self.heartbeat_directory if method == "Heartbeat" else self.directory
        entry = directory.lookup(pid, inc)
        return entry is not None and entry.live and not entry.fenced

    def remember_reply(self, auth, reply):
        self.reply_cache.store(auth.auth.request_key, auth.payload_digest, reply)

    def verify_fairness_identity(
        self,
        signed_rpc_auth: bytes,
        *,
        method: str = "",
        payload_bytes: bytes | None = None,
    ) -> str | None:
        """Verify Ed25519 rpc-auth + method + payload using revision-bounded cache ONLY (ZERO etcd reads; Item 6 / N5)."""
        from mesh.identity.signing import verify_signed_rpc_auth_identity
        return verify_signed_rpc_auth_identity(
            signed_rpc_auth,
            self.heartbeat_directory,
            method=method or None,
            payload_bytes=payload_bytes,
            key_cache=self._fairness_cache,
            current_revision=self._current_revision_hint(),
            allow_store_read=False,
        )

    @traced("authenticate")
    def authenticate(self, signed_rpc_auth, **kw):
        # These original RPC budgets must not expire behind periodic full
        # source projections. Queue priority grants no authority: repeat every
        # signature/policy/source check below, under the unchanged deadline.
        # FairRLock still gives background work the fifth queued turn.
        with self.runtime._head_lock.priority():
            return self._authenticate_request(signed_rpc_auth, **kw)

    def _authenticate_request(self, signed_rpc_auth, **kw):
        heartbeat = kw.get("method") == "Heartbeat"
        if heartbeat:
            self.runtime.store.recovery.require_serving()
        view = self.runtime.policy_view.begin_request(heartbeat=heartbeat)
        # Dedicated authenticator per request prevents a concurrent policy replacement
        # from mixing snapshots. Durable A2 receipts are the cross-relay replay authority.
        auth = RpcAuthenticator(
            self.heartbeat_directory if heartbeat else self.directory,
            binding=self.runtime.binding,
            policy=view.negotiation(),
            reply_cache=self.reply_cache,
            trunk_contribution_key=self._frozen_key,
            relay_partial_key=self._partial_key,
            relay_partial_verify=self._partial_verify,
        )
        verified = auth.authenticate(signed_rpc_auth, **kw)
        if verified.incarnation >= 1 and not verified.relay_partial:
            rev = self._current_revision_hint() or 0
            self._fairness_cache.put(
                verified.participant_id,
                verified.incarnation,
                verified.signer_pubkey,
                revision=rev,
            )
        return ForwardAuth(verified, signed_rpc_auth, view)

    def _frozen_key(self, pid, inc, preimage):
        contexts = getattr(self.runtime, '_owner_trunk_contexts', ())
        authorities = {id(a): a for c in contexts if (a := getattr(c, 'trunk_rounds', None)) is not None}
        keys = [key for a in authorities.values() if (key := a.frozen_contribution_key(pid, inc, preimage)) is not None]
        return keys[0] if len(keys) == 1 else None

    def _partial_key(self, pid, inc, preimage):
        from mesh.identity.signing import CertifiedRelayPartialKey
        def lookup(peer):
            runtime = self.runtime
            metadata = runtime.relays.get(peer)
            if metadata is None:
                raise DynError(D.REFUSED_ROLE, 'relay is outside certified relay closure')
            partition = S.Partition(runtime.binding['run_id'], 'relays')
            reads = T.read(runtime.store, partition, ['lineage', S.rest('relay', peer)])
            if reads.decoded('lineage', S.LINEAGE_BINDING) != runtime.binding:
                raise DynError(D.WRONG_RUN)
            row = reads.decoded(S.rest('relay', peer), S.RELAY_RECORD)
            if (row is None or row['status'] != 'active' or row['peer_id'] != peer
                    or row['role_cert_cid'] != ids.cid(metadata['relay_cert'])):
                raise DynError(D.REFUSED_ROLE, 'relay is not currently active/certified')
            return metadata['node_pubkey'], metadata['relay_cert']
        return CertifiedRelayPartialKey(self.runtime.trust, lookup,
                                       binding=self.runtime.binding)(pid, inc, preimage)

    def _partial_verify(self, preimage, pub):
        from mesh.identity.signing import CertifiedRelayPartialKey
        CertifiedRelayPartialKey(None, None, binding=self.runtime.binding).verify(preimage, pub)


class HeadTrust:
    """HeadAcceptor adapter; TrustStore rechecks current control cert validity."""

    def __init__(self, trust, cluster_genesis):
        self.trust, self.cluster_genesis = trust, cluster_genesis

    def control_service_key(self, lineage_id, kid):
        if lineage_id != self.trust.binding["lineage_id"]:
            return None
        try:
            return self.trust._control(kid, "sign-head")
        except DynError:
            return None

    def genesis(self, genesis_id):
        return (
            self.cluster_genesis
            if genesis_id == self.cluster_genesis["run_genesis_id"]
            else None
        )

    def succession_path(self, before, after):
        return [] if before == after else None

    def relay_operators(self, relay_set):
        result = {}
        for row in relay_set["entries"]:
            role_data = self.fetch(row["role_cert_cid"])
            if role_data is None:
                raise DynError(D.CERT_INVALID, "relay certificate closure missing")
            role = envelope.open_envelope(role_data)["_body"]
            verified = self.trust.verify_role(
                role_data,
                node_pubkey=role["subject_pubkey"],
                handshake_peer_id=row["peer_id"],
                role="relay",
            )
            if verified.body["operator_id"] != row["operator_id"]:
                raise DynError(D.CERT_INVALID)
            result[row["peer_id"]] = row["operator_id"]
        return result


class RelayRuntime:
    _REVOKE_YIELD = object()

    def __init__(self, config, *, head_sources=None, clock=None, service_inputs=None):
        try:
            self._construct(config, head_sources=head_sources, clock=clock, service_inputs=service_inputs)
        except BaseException:
            # Construction starts trace/notice writers, but no elections/caches.
            # Terminalize the notice queue even if a later artifact is invalid.
            listener = getattr(self, "listener", None)
            if listener is not None:
                listener.down()
            for name in ("store", "trace"):
                resource = getattr(self, name, None)
                if resource is not None:
                    resource.close()
            raise

    def _construct(self, config, *, head_sources=None, clock=None, service_inputs=None):
        self.clock = clock or (lambda: time.time_ns() // 1_000_000)
        self.config = config
        config.state_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.open_admission_hwm_path = config.state_dir / "open-admit-hwm.json"
        self._signed_head_oa_cache: tuple[int, bytes | None] = (-1, None)
        self.trace = Trace(config.state_dir)
        from .composition import verified_plan
        self.plan = verified_plan(config, self.clock())
        self.binding, self.ro = self.plan.binding, self.plan.run_object
        from mesh.runtime.backbone.tls import set_sealed_transport_security
        set_sealed_transport_security(self.ro)
        from mesh.control import replay as _replay_sealed
        _replay_sealed.set_sealed_archive_prune_from_run(self.ro, state_dir=config.state_dir)   # sealed services_archive_prune_retain_revs; grants_terminal_prune_retain_revs writes its archive here
        from mesh.control.liveness import RenewalSelection
        self.renewal_selection = RenewalSelection(self.plan)
        from .config import configure_thread_scheduling
        configure_thread_scheduling()
        T.seal_limits(
            self.binding["run_id"],
            max_txn_ops=self.ro["limits"]["max_txn_ops"],
            replay_window_keys=self.ro["replay_window_keys"],
        )
        self.store = MeteredControlStore(
            config.endpoints,
            timeout=self.ro["limits"]["rpc_query_deadline_ms"] / 1000,
            member_api_timeout=self.ro["limits"]["member_api_deadline_ms"] / 1000,
            expected_cluster_id=int(self.plan.cluster_genesis["etcd_cluster_id"], 16),
        )
        self.store.trace = self.trace
        from mesh.control import wide_area as _wide_area_store
        _attempt_ms = _wide_area_store.value(self.ro, "store_attempt_ms")
        if _attempt_ms is not None:
            self.store.attempt_timeout = _attempt_ms / 1000.0
        _home_s = _wide_area_store.value(self.ro, "store_home_s")
        if _home_s is not None:
            self.store.home_after_s = float(_home_s)
        _tier = self.ro.get("relay_tier_policy") if isinstance(self.ro.get("relay_tier_policy"), dict) else {}
        if _tier.get("follow_store_members") is True:
            # Sealed: the control store's own member list, not the list this relay was started
            # with, says where the voters are (a voter may have been replaced at another address).
            self.store.follow_members()
            self._store_follow_stop = threading.Event()
            self.store.start_member_follower(self._store_follow_stop)
        if "rotation" in (self.ro.get("validator_quorum") or {}):
            # Sealed validator rotation: this relay follows the signed validator set in the store.
            from mesh.control import validator_set as _vs
            _vs.follow_if_sealed(self.store, self.ro)
        # C-RC2-51 uses the sealed N-30 cap, not T_stale or a new grace period.
        retry_window = self.ro["limits"]["store_retry_max_ms"] / 1000
        self.store.recovery = self._new_store_recovery(retry_window)
        self.heartbeat_projection = CommittedProjection(retry_window)
        from .head_sources import HeadSources

        # The v2 exporter owns its complete routed source selection. The S1
        # filtering adapter omits v2 read/admission/lease rows and cannot prove
        # their absence. Do not publish that incomplete cover.
        self._snapshot_store = (HeadSources(self.store, self.binding["run_id"])
                                if self.ro["v"] == 1 else self.store)
        self._archive_cache_warmed = threading.Event()
        self._archive_warm_gate_waited_s = 0.0
        self._archive_warm_gate_exhausted = False
        heads.log_head_cache_config()
        head_gc_fast_enabled()
        cidstore_fadvise_min_bytes()
        v5_desc_cache_first_enabled()
        self.node = NodeIdentity.start(config.node_volume)
        imm_dir = config.run_dir / "native-exports"
        self.sink = CIDStore(config.blob_dir, immutable_dir=imm_dir if imm_dir.is_dir() else None)
        if isinstance(self.ro.get("relay_tier_policy"), dict):
            self.sink.verified_read_cache_bytes = self.VERIFIED_READ_CACHE_BYTES
        for data in (cbor.encode([]), cbor.encode({})):
            self.sink.put(ids.cid(data), data)
        self.members_partition = S.Partition(self.binding["run_id"], "members")
        self.services_partition = S.Partition(self.binding["run_id"], "services")
        self.caches = {
            p.domain: WatchCache(self.store, p)
            for p in S.all_partitions(self.binding["run_id"])
        }
        self.cache = self.caches["services"]
        self._head_changed = threading.Event()
        self._service_wakes = {
            ('services', 'heads'): threading.Event(),
            ('services', 'source-proj'): threading.Event(),
            ('ownership', 'source-proj'): threading.Event(),
        }
        self.cache.on_change = self._wake_head_observer
        self._pending_accepted_wakes = {}
        self._terminal_r1_keys = {}
        self._terminal_r1_notified = False
        if 'cpu_ownership' in self.ro and self.ro.get('cpu_lifecycle', {}).get('v') == 2:
            if S.cpu_qualification_steps(self.ro) == 4:
                self._service_wakes['services', 'supervisor'] = threading.Event()
                self._fourth_work_keys = {self.caches['grants'].p.key(S.rest('cpu-progress', s['participant_id'], 1)):
                                          s['participant_id'] for s in self.ro['cpu_execution']['subjects']}
                self._terminal_r1_keys = {self.members_partition.key('sess/'+s['participant_id']): s['participant_id']
                                          for s in self.ro['cpu_execution']['subjects']}
            self._service_wakes.update({(domain, 'policy-proj'): threading.Event()
                                        for domain in S.DOMAINS if domain != 'services'})
            self._service_wakes['members', 'source-proj'] = threading.Event()
            self._service_wakes.update({(domain, 'members-proj'): threading.Event()
                                        for domain in P.AUTHORIZING})
            self.caches['ownership'].on_change = self._wake_ownership_consumers
            self.caches['members'].on_change = self._wake_members_consumers
        self._revocations = {}
        self._projection_tokens = {}
        self._copy_tokens = {}
        self._archive_at = {}
        self.policy_view = PolicyView(self.cache, self.binding, projection=self.heartbeat_projection,
            clock=lambda: self.committed_clock()["served"], implemented_versions=(1, 2), run_object=self.ro)
        self.authenticator = Authenticator(self)
        self.trust = C.TrustStore(
            [(config.run_dir / "root.pub").read_bytes()],
            binding=self.binding,
            max_skew_ms=self.ro["timing"]["max_skew"],
            clock=self.clock,
            join_cert_max_lifetime_ms=S.join_cert_max_lifetime_ms(self.ro),
        )
        self.trust.add_control_service(
            (config.run_dir / "control-service-cert.cbor").read_bytes()
        )
        self.head_trust = HeadTrust(self.trust, self.plan.cluster_genesis)
        self.head_trust.fetch = self.sink.required_get
        self._forward_paths = {}
        self._forward_channels = {}
        from .diagnostics import ByteCounters
        self.traffic = ByteCounters(self.node.peer_id)
        self.traffic.trace = self.trace
        self.diagnostics = None
        from .lifecycle import ListenerState
        self.listener = ListenerState(config.state_dir, self.traffic.process_generation)
        self.head_sources = head_sources
        self._stop = threading.Event()
        self._draining = threading.Event()
        self._lifecycle_lock = threading.RLock()
        self._started = self._stopped = False
        self._shutdown_complete = False
        self.sidecar = None
        self._sidecar_requested = False
        self.sidecar_error = None
        self._lock = threading.RLock()
        from mesh.runtime.backbone.fair_lock import FairRLock
        # Busy elected loops must not repeatedly reacquire ahead of a queued
        # authenticated read. The same reentrant lock still encloses adoption,
        # every original trust check and all closing identity/floor checks.
        self._head_lock = FairRLock()
        self._head_publish_lock = threading.RLock()
        self._head_delivery_lock = threading.RLock()
        self._head_gc_lock = threading.Lock()
        self._heartbeat_queue = HeartbeatQueue()
        self._rpc_drain = HeartbeatDrain()
        self._grant_drain = GrantDrain()
        self._init_heartbeat_renewals()
        self._loss_scan_at = 0
        self._metrics_at = 0
        self.elections, self.leaders, self.workers = {}, {}, []
        self._retiring_leaders = {}
        self.members_service = None
        self.traffic.runtime_snapshot = self.diagnostic_state
        self.accepted = None
        self._publisher = None
        tracked = config.state_dir / "head-blobs.cbor"
        self._head_blobs = (
            set(cbor.decode(tracked.read_bytes())) if tracked.exists() else set()
        )
        self._last_head_time = 0
        self._last_head_preparation_ms = 0
        self._last_head_sources = None
        self._head_dirty_at = 0
        self.initial_relay_set_env = (
            config.run_dir / "initial-relay-set.cbor"
        ).read_bytes()
        initial = S.RELAY_SET.decode(
            envelope.verify(
                "relay-set",
                self.initial_relay_set_env,
                self.plan.control_service_pubkey,
            ).body_bytes
        )
        if any(initial[k] != self.binding[k] for k in S.binding_of(self.binding)):
            raise DynError(D.WRONG_RUN)
        if initial["set_seq"] != 1 or not set(
            self.plan.cluster_genesis["initial_voters"]
        ).issubset(r["peer_id"] for r in initial["entries"]):
            raise DynError(D.CERT_INVALID, "invalid initial RelaySet")
        values = cbor.decode((config.run_dir / "relays.cbor").read_bytes())
        cbor.check_iarray(values, ("peer_id",))
        self.relays = {v["peer_id"]: v for v in values}
        if set(self.relays) != {r["peer_id"] for r in initial["entries"]}:
            raise DynError(
                D.CERT_INVALID, "initial relay artifacts differ from RelaySet"
            )
        self.genesis_relays = dict(self.relays)
        self.is_runtime_joining_relay = False
        _tier = self.ro.get("relay_tier_policy")
        _own = self.relays.get(self.node.peer_id)
        _rejoin = next((p for p in (config.node_volume / "runtime-relay.cbor", config.state_dir / "runtime-relay.cbor")
                        if p.is_file()), None)
        if (isinstance(_tier, dict) and _tier.get("genesis_relays_ordinary") is True and _own is not None
                and "control_member_cert" not in _own and _rejoin is not None):
            # Sealed: a relay sealed at genesis (not a control store voter) that was started with a
            # runtime relay document for its own key joins as a relay admitted at run time does: with
            # the certificate, peer record and addresses of that document, not with the ones of the
            # static genesis file (its genesis record is retired; it is being admitted again,
            # possibly at another address).
            rt_row = cbor.decode(_rejoin.read_bytes())
            if (not isinstance(rt_row, dict) or bytes(rt_row.get("peer_id", b"")) != self.node.peer_id
                    or bytes(rt_row.get("node_pubkey", b"")) != self.node.node_pubkey):
                raise DynError(D.CERT_INVALID, "runtime-relay.cbor identity mismatch")
            self.relays[self.node.peer_id] = rt_row
            self.is_runtime_joining_relay = True
            values = [rt_row if v["peer_id"] == self.node.peer_id else v for v in values]
        if self.node.peer_id not in self.relays:
            rt_relay_path = next(
                (
                    p
                    for p in (
                        config.node_volume / "runtime-relay.cbor",
                        config.state_dir / "runtime-relay.cbor",
                    )
                    if p.is_file()
                ),
                None,
            )
            if isinstance(self.ro.get("relay_tier_policy"), dict) and rt_relay_path is not None:
                rt_row = cbor.decode(rt_relay_path.read_bytes())
                if (
                    not isinstance(rt_row, dict)
                    or bytes(rt_row.get("peer_id", b"")) != self.node.peer_id
                    or bytes(rt_row.get("node_pubkey", b"")) != self.node.node_pubkey
                ):
                    raise DynError(D.CERT_INVALID, "runtime-relay.cbor identity mismatch")
                self.relays[self.node.peer_id] = rt_row
                self.is_runtime_joining_relay = True
                values = [*values, rt_row]
            else:
                raise DynError(
                    D.REFUSED_ROLE, "S1 relay is outside initial RelaySet (C-RC2-12)"
                )
        if self._control_member_cert_renewal_sealed():
            cm_local = self.config.node_volume / "control-member-certs.cbor"
            if cm_local.is_file():
                try:
                    cm_doc = cbor.decode(cm_local.read_bytes())
                    for k in ("relay_cert", "control_member_cert", "head_signer_cert", "operator_cert", "peer_record"):
                        raw = cm_doc.get(k)
                        if isinstance(raw, (bytes, bytearray)) and raw:
                            self.sink.put(ids.cid(bytes(raw)), bytes(raw))
                except Exception:
                    pass
        for v in values:
            self.trust.add_operator(v["operator_cert"])
            self._bootstrap_role(v["peer_id"], "relay")
            for data in [
                v["peer_record"],
                v["relay_cert"],
                v["operator_cert"],
                *v.get("head_signer_certs", []),
            ]:
                self.sink.put(ids.cid(data), data)
        self.sink.put(ids.cid(self.initial_relay_set_env), self.initial_relay_set_env)
        from .config import admission_class_limits, admission_slots, effective_join_slots, scale_relay_slots_enabled
        from mesh.runtime.backbone.admission_control import classed_admission_enabled
        # C-RC2-28: RelaySet capacity is for data/grants, never RPC admission.
        self.rpc_capacity_bound = admission_slots(self.ro)
        self.classed_admission_active = classed_admission_enabled(self.ro)
        self.rpc_class_limits = admission_class_limits(self.ro, base_slots=self.rpc_capacity_bound)
        if self.classed_admission_active:
            join_slots = effective_join_slots(self.ro, base_slots=self.rpc_capacity_bound)
        elif scale_relay_slots_enabled(self.ro):
            env_js = os.environ.get("MESH_DYN_JOIN_SLOTS", "").strip()
            default_js = max(8, self.rpc_capacity_bound // 2)
            req_js = int(env_js) if env_js.isdigit() else default_js
            join_slots = max(8, min(req_js, self.rpc_capacity_bound))
        else:
            join_slots = effective_join_slots(self.ro, base_slots=self.rpc_capacity_bound)
        self._join_slots = threading.BoundedSemaphore(join_slots)
        with self.trace.stage("configuration", admission_slots=self.rpc_capacity_bound,
                              join_workers=join_slots,
                              class_limits=self.rpc_class_limits):
            pass
        self.traffic.admission_slots = self.rpc_capacity_bound
        self._load_voters()
        self.control_seed = None
        if config.control_key is not None:
            if self._head_signer_replacement_sealed():
                self._refresh_head_signer_orders()
            # [DECISION] Initial-voter role chain is verified provisionally before
            # the first head. Full CRL/role revalidation follows before later signing.
            self._bootstrap_role(self.node.peer_id, "head-signer")
            self.control_seed = config.control_seed(self.plan.control_service_pubkey)
        self.quorum = quorum.QuorumWorkflow(
            self.store,
            self.binding["run_id"],
            self.binding,
            cluster_id=self.plan.cluster_genesis["cluster_id"],
            identities=self.identities,
            verify_operator=self._membership_intent,
            role_cert_live=self._role_live,
            live_window=self.ro["replay_window_keys"],
            member_api_deadline_ms=self.ro["limits"]["member_api_deadline_ms"],
            supported_policy_versions=(self.ro["v"],),
        )
        # sealed relay_tier_policy.store_recovery: the voter list is built with the one sealed standby set aside
        self.quorum.store_recovery = self.ro if _store_recovery.policy(self.ro) is not None else None
        from .head_sources import RelayHeadAcceptor, CurrentHead
        from .projection import EligibleRelayReader
        from mesh.control.relay_sessions import CertifiedRelayRoles
        self.acceptor = RelayHeadAcceptor(self.head_trust,
            run_genesis_id=self.binding["run_genesis_id"],
            floor_path=self.config.state_dir / "accepted-head.json",
            t_stale_ms=self.ro["timing"]["T_stale"], max_skew_ms=self.ro["timing"]["max_skew"],
            supported_run_versions=(self.ro["v"],), root_pubkey=(config.run_dir / "root.pub").read_bytes())
        # Adoption, current() and every CommittedReadCut share this exact RLock.
        self.acceptor.current_lock = self._head_lock
        self.current_sources = CurrentHead(self.current_head, self.sink.required_get, self.trust,
            initial_relay_set_env=self.initial_relay_set_env, acceptor=self.acceptor)
        from mesh.control import relay_memo as _relay_memo
        _relay_memo.activate(self.ro, self.current_sources)     # sealed relay_tier_policy.pure_memo; absent: nothing
        from mesh.control import relay_capacity as _relay_capacity
        self._relay_capacity_applied = _relay_capacity.activate(self.ro)     # sealed relay_tier_policy.relay_capacity; absent: nothing
        self.certified_roles = CertifiedRelayRoles(self.current_sources)
        self.eligible_relays = EligibleRelayReader(self.store, self.current_sources, self.certified_roles,
            peer_record=self._current_peer_record)
        self.learner_admission_store = None
        self.learner_vouch_publisher = None
        self.learner_verifier = None
        self._learner_vouch_dirty = threading.Event()
        self._learner_vouch_cond = threading.Condition()
        self._learner_vouch_batch_window_s = 0.08
        self._learner_vouch_loop_running = False
        self._lt_relays_cache_lock = threading.Lock()
        self._lt_relays_cache: tuple[bytes | None, float, dict[bytes, bytes]] = (None, 0.0, {})
        from mesh.control import learner_tier as _LT
        if _LT.is_enabled(self.ro):
            self.learner_admission_store = _LT.LearnerAdmissionStore(
                self.store, self.ro, partition=self.members_partition
            )
            self.learner_vouch_publisher = _LT.RelayVouchPublisher(
                self.store,
                self.ro,
                relay_seed=self.node.seed,
                admission_store=self.learner_admission_store,
                clock=self.clock,
            )
            # sealed attestation / learner_protection: where this relay reads signed releases from
            self.learner_vouch_publisher.attestation_release_dir = getattr(config, "attestation_release_dir", None)
            _vouch_ms = int(self.learner_vouch_publisher.policy["vouch_period_ms"])
            self._learner_vouch_batch_window_s = min(0.15, max(0.02, _vouch_ms / 1000.0 / 20.0))
            self.learner_verifier = _LT.LearnerAuthVerifier(
                self.store,
                self.ro,
                active_relays=self._active_learner_tier_relays,
                admission_store=self.learner_admission_store,
                clock=self.clock,
            )
        from .composition import ServiceComposition
        self.composition = ServiceComposition(self, service_inputs)
        self.sink.on_put = self.composition.stage_blob_on_put
        self.sink.on_put_batch = self.composition.stage_blobs_on_put
        from .composition import policy_objects
        self.policy_objects, self.member_table_env = policy_objects(self)
        from .admission_mount import AdmissionMount
        self.admission_mount = AdmissionMount(self)
        from mesh.runtime.cpu_drain_order import CpuDrainOperator
        self.cpu_drain_operator = CpuDrainOperator(self)

    def _active_learner_tier_relays(self) -> dict[bytes, bytes]:
        """Follow the live accepted relay set via EligibleRelayReader (N8).

        Falls back to the initial bootstrap relay map ONLY before the first head is accepted.
        Once an accepted head exists, added relays are picked up and removed/fenced relays are dropped.
        Uses a short 2.0s cache keyed by head_cid so per-RPC verification does not hammer etcd/sidecar.
        """
        current_sources = getattr(self, "current_sources", None)
        eligible_reader = getattr(self, "eligible_relays", None)
        if (current_sources is not None and eligible_reader is not None
                and isinstance(getattr(self, "ro", None), dict)
                and isinstance(self.ro.get("relay_tier_policy"), dict)):
            # Sealed relay tier policy: this runs for every learner vouch a relay verifies. The map
            # is a 10 s cache keyed by head; ask the cache first, by the head this relay has adopted,
            # before building a detached copy of the whole accepted head (peek) only to learn its id.
            live_cid = getattr(getattr(getattr(current_sources, "acceptor", None), "adopted", None), "head_cid", None)
            fast_lock = getattr(self, "_lt_relays_cache_lock", None)
            if live_cid is not None and fast_lock is not None:
                with fast_lock:
                    c_hcid, c_ts, c_map = self._lt_relays_cache
                    if c_hcid == live_cid and c_map and (time.monotonic() - c_ts) < 10.0:
                        return dict(c_map)
        if current_sources is not None and eligible_reader is not None:
            try:
                accepted = current_sources.peek()
            except Exception:
                accepted = None
            if accepted is not None and isinstance(getattr(accepted, "relay_set", None), dict):
                hcid = getattr(accepted, "head_cid", None)
                now_m = time.monotonic()
                cache_lock = getattr(self, "_lt_relays_cache_lock", None)
                if cache_lock is not None:
                    with cache_lock:
                        c_hcid, c_ts, c_map = self._lt_relays_cache
                        if c_hcid == hcid and c_map and (now_m - c_ts) < 10.0:
                            return dict(c_map)
                out: dict[bytes, bytes] = {}
                store = getattr(self, "store", None)
                if store is not None and isinstance(getattr(self, "ro", None), dict):
                    from mesh.control.relay_sessions import RELAY_AUTH
                    relays_part = S.Partition(str(self.ro["run_id"]), "relays")
                    active_peers = [
                        bytes(rec["peer_id"])
                        for rec in accepted.relay_set.get("entries", ())
                        if rec.get("status") == "active"
                    ]
                    if active_peers:
                        query_keys: list[str] = []
                        for peer in active_peers:
                            query_keys.append(relays_part.key(f"fence/relay/{peer.hex()}"))
                            query_keys.append(relays_part.key(S.rest("relay-auth", peer)))
                        try:
                            rows, _ = store.get_many(query_keys)
                        except Exception:
                            rows = {}
                        for peer in active_peers:
                            if rows.get(relays_part.key(f"fence/relay/{peer.hex()}")) is not None:
                                continue
                            auth_row = rows.get(relays_part.key(S.rest("relay-auth", peer)))
                            pub_bytes: bytes | None = None
                            if auth_row is not None:
                                if int(getattr(auth_row, "lease", 0) or 0) <= 0:
                                    continue
                                try:
                                    auth_doc = RELAY_AUTH.decode(auth_row.value)
                                    pub = auth_doc.get("pubkey")
                                    if isinstance(pub, (bytes, bytearray)) and len(pub) == 32 and ids.peer_id(bytes(pub)) == peer:
                                        pub_bytes = bytes(pub)
                                except Exception:
                                    continue
                            else:
                                # Active unfenced relay in signed accepted.relay_set (e.g. non-voter relay
                                # before relay-auth bootstrap): extract verified Ed25519 pubkey from peer_id;
                                # live lease enforcement still runs on members/0/relay-vouch/<peer>.
                                try:
                                    pub = ids.pubkey_from_peer_id(peer)
                                    if isinstance(pub, (bytes, bytearray)) and len(pub) == 32 and ids.peer_id(bytes(pub)) == peer:
                                        pub_bytes = bytes(pub)
                                except Exception:
                                    continue
                            if pub_bytes is not None:
                                out[peer] = pub_bytes
                else:
                    for rec in accepted.relay_set.get("entries", ()):
                        if rec.get("status") != "active":
                            continue
                        peer = bytes(rec["peer_id"])
                        try:
                            elig = eligible_reader.read(peer)
                            pub = getattr(elig, "pubkey", None)
                            if isinstance(pub, (bytes, bytearray)) and len(pub) == 32:
                                out[peer] = bytes(pub)
                        except Exception:
                            continue
                if cache_lock is not None and out:
                    with cache_lock:
                        self._lt_relays_cache = (hcid, now_m, dict(out))
                return out
        # Genesis bootstrap window before the first accepted head exists.
        out = {}
        for peer, info in (getattr(self, "relays", None) or {}).items():
            pub = info.get("node_pubkey")
            if isinstance(pub, (bytes, bytearray)) and len(pub) == 32:
                out[bytes(peer)] = bytes(pub)
        return out

    def _learner_vouch_loop(self) -> None:
        pub = self.learner_vouch_publisher
        if pub is None:
            return
        period_s = max(0.5, int(pub.policy["vouch_period_ms"]) / 1000.0)
        batch_window_s = float(getattr(self, "_learner_vouch_batch_window_s", 0.08))
        dirty = self._learner_vouch_dirty
        cond = self._learner_vouch_cond
        self._learner_vouch_loop_running = True
        try:
            while not self._stop.is_set():
                # Wait up to period_s for a periodic tick OR an early dirty signal from new sessions (N10).
                deadline = time.monotonic() + period_s
                woken_dirty = False
                while not self._stop.is_set():
                    rem = deadline - time.monotonic()
                    if rem <= 0:
                        break
                    if dirty.wait(timeout=min(0.1, rem)):
                        woken_dirty = True
                        break
                if self._stop.is_set():
                    break
                if woken_dirty and batch_window_s > 0:
                    # Coalesce concurrent new sessions / failovers into ONE batched vouch commit (N10).
                    self._stop.wait(batch_window_s)
                    if self._stop.is_set():
                        break
                dirty.clear()
                try:
                    pub.commit_vouch()
                except Exception:
                    log.exception("learner_tier vouch commit tick failed; retrying next period")
                with cond:
                    cond.notify_all()
        finally:
            self._learner_vouch_loop_running = False
            with cond:
                cond.notify_all()

    def handle_learner_tier_heartbeat(self, ctx, body: dict):
        from mesh.runtime.backbone.dyn_service import HandlerResult
        pub = self.learner_vouch_publisher
        if pub is None:
            raise DynError(D.REFUSED_POLICY, "learner_tier vouch publisher not enabled on this relay")
        hb_raw = body.get("heartbeat")
        if not isinstance(hb_raw, bytes) or not hb_raw:
            raise DynError(D.RECORD_REJECTED, "missing learner_tier heartbeat bytes")
        admit_raw = body.get("admission_record")
        if admit_raw is not None and not isinstance(admit_raw, bytes):
            raise DynError(D.RECORD_REJECTED, "invalid admission_record bytes")
        composer_count = max(1, min(64, int(body.get("composer_count", 1) or 1)))
        from mesh.control import attestation_service as _att
        _att.relay_offer(pub, ctx.participant_id, body)   # sealed attestation only: a renewal with the heartbeat
        # Validate subject against RPC caller BEFORE claiming the session pointer (N13).
        leaf = pub.handle_heartbeat(
            hb_raw,
            admission_record=admit_raw,
            expected_participant_id=ctx.participant_id,
            expected_incarnation=int(ctx.incarnation),
            composer_count=composer_count,
        )
        lease_ms = int(pub.policy["session_lease_ms"])
        now_ms = int(pub.clock())
        # Require the committed vouch proof to match this exact (session_nonce, session_epoch)
        # AND retain at least 3s (or lease_ms // 4) of remaining validity; otherwise trigger
        # a coalesced vouch commit instead of returning an expiring/superseded proof.
        # Keep the margin small (<= 3s) so steady-state heartbeats reuse the periodic vouch
        # instead of thrashing commit_vouch() and invalidating relay vouch caches.
        min_valid_ms = min(int(leaf["session_expires_ms"]), now_ms + min(3_000, max(1_000, lease_ms // 4)))
        proof_kwargs = dict(
            expected_session_nonce=bytes(leaf["session_nonce"]),
            expected_session_epoch=int(leaf["session_epoch"]),
            min_session_expires_ms=min_valid_ms,
        )
        proof = pub.proof_for(ctx.participant_id, int(ctx.incarnation), **proof_kwargs)
        if proof is None:
            if getattr(self, "_learner_vouch_loop_running", False):
                # Signal the background vouch loop to commit one batched vouch covering all pending joins/renewals (N10).
                self._learner_vouch_dirty.set()
                wait_limit = min(5.0, max(1.0, int(pub.policy["vouch_period_ms"]) / 1000.0))
                wait_deadline = time.monotonic() + wait_limit
                with self._learner_vouch_cond:
                    while not self._stop.is_set():
                        proof = pub.proof_for(ctx.participant_id, int(ctx.incarnation), **proof_kwargs)
                        if proof is not None:
                            break
                        rem = wait_deadline - time.monotonic()
                        if rem <= 0:
                            break
                        self._learner_vouch_cond.wait(timeout=min(0.1, rem))
            else:
                pub.commit_vouch()
                proof = pub.proof_for(ctx.participant_id, int(ctx.incarnation), **proof_kwargs)
        if proof is None:
            raise DynError(D.RETRY_UNAVAILABLE, "learner_tier proof unavailable after vouch commit")
        cbase, ccount = pub.composer_for(ctx.participant_id)
        committed_exp_ms = pub.proof_expires_ms_for(ctx.participant_id, int(ctx.incarnation))
        reported_exp_ms = min(int(leaf["session_expires_ms"]), committed_exp_ms) if committed_exp_ms > 0 else int(leaf["session_expires_ms"])
        reply = {
            "v": 1,
            "proof": proof,
            "relay_peer_id": pub.relay_peer_id,
            "vouch_seq": int(pub.vouch_seq),
            "session_expires_ms": reported_exp_ms,
            "composer_base": int(cbase),
            "composer_count": int(ccount),
        }
        reply.update(_att.relay_reply(pub, ctx.participant_id))
        if "rotation" in (self.ro.get("validator_quorum") or {}):
            # Sealed validator rotation: the signed links from the sealed validator set to the newest one.
            # The learner verifies each from the sealed set; this relay is only the carrier.
            from mesh.control import validator_set as _vs
            reply["validator_set_links"] = _vs.chain_for(self.ro).links()
        return HandlerResult(D.OK, cbor.encode(reply))

    def _peer_record_key(self, peer):
        return f"/peer-records/{self.binding['run_id']}/{peer.hex()}"

    def _peer_record_expiring(self, raw, now_ms=None):
        try:
            body = envelope.open_envelope(raw, max_size=16 * 1024)["_body"]
            expiry = body.get("expiry_unix_ms")
            if type(expiry) is not int:
                return True
            if now_ms is None:
                now_ms = self.trust.clock()
            return now_ms + 300_000 >= expiry
        except Exception:
            return True

    def _accept_synced_peer_record(self, peer, raw, target):
        info = self.relays.get(peer)
        if not info or not isinstance(raw, bytes):
            return False
        pubkey = info.get("node_pubkey")
        if pubkey is None:
            return False
        try:
            doc = envelope.verify("peer-record", raw, pubkey, max_size=16 * 1024)
            body = doc.body
            if (body.get("peer_id") != peer or body.get("node_pubkey") != pubkey
                    or self.binding["run_id"] not in body.get("run_ids", ())):
                return False
            new_seq = body.get("seq")
            if type(new_seq) is not int or new_seq < 1:
                return False
            cur = target.get(peer)
            if cur is not None:
                cur_seq = envelope.open_envelope(cur, max_size=16 * 1024)["_body"].get("seq", 0)
                if new_seq <= cur_seq:
                    return False
        except Exception:
            return False
        target[peer] = raw
        return True

    def _sync_peer_records(self, peer_records, now_ms, *, renewed=False):
        """Mirror our renewed signed peer record and pull other relays' renewals.

        Stores only self-signed peer-record envelopes outside every partition
        prefix; every consumer still validates signature, sequence, expiry and
        certified role chains via TrustStore.validate_peer.
        """
        updated = False
        store = getattr(self, "store", None)
        if store is None or self._stop.is_set():
            return False
        own_peer = self.node.peer_id
        own_raw = peer_records.get(own_peer)
        if isinstance(own_raw, bytes):
            last_pub = getattr(self, "_published_own_peer_raw", None)
            if renewed or last_pub != own_raw:
                try:
                    store.txn((), [Put(self._peer_record_key(own_peer), own_raw)])
                    self._published_own_peer_raw = own_raw
                except Exception:
                    pass
        now_mono = time.monotonic()
        last_pull = getattr(self, "_peer_sync_mono", 0.0)
        any_expiring = any(
            self._peer_record_expiring(raw, now_ms)
            for p, raw in peer_records.items() if p != own_peer
        )
        min_interval = 2.0 if any_expiring else 15.0
        if now_mono - last_pull < min_interval:
            return False
        self._peer_sync_mono = now_mono
        prefix = f"/peer-records/{self.binding['run_id']}/"
        try:
            rows, _ = store.range_prefix(prefix)
        except Exception:
            return False
        for row in rows:
            hex_peer = row.key[len(prefix):]
            try:
                peer = bytes.fromhex(hex_peer)
            except ValueError:
                continue
            if peer == own_peer:
                continue
            if self._accept_synced_peer_record(peer, row.value, peer_records):
                updated = True
        return updated

    def _current_peer_record(self, peer):
        """Return the latest live peer record (including sidecar renewals) for ``peer``."""
        sidecar = getattr(self, "sidecar", None)
        peer_records = None
        raw = None
        if sidecar is not None:
            spec = getattr(sidecar, "spec", None)
            peer_records = getattr(spec, "peer_records", None)
            if isinstance(peer_records, dict):
                raw = peer_records.get(peer)
        if raw is None:
            raw = self.relays.get(peer, {}).get("peer_record")
        node = getattr(self, "node", None)
        store = getattr(self, "store", None)
        if (node is not None and store is not None
                and (peer != node.peer_id or sidecar is None)
                and raw is not None and self._peer_record_expiring(raw)):
            now_mono = time.monotonic()
            throttles = getattr(self, "_peer_refresh_mono", None)
            if throttles is None:
                throttles = self._peer_refresh_mono = {}
            if now_mono - throttles.get(peer, 0.0) >= 2.0:
                throttles[peer] = now_mono
                try:
                    row, _ = store.get(self._peer_record_key(peer))
                except Exception:
                    row = None
                if row is not None:
                    target = peer_records if isinstance(peer_records, dict) else {}
                    if peer not in target and raw is not None:
                        target[peer] = raw
                    if self._accept_synced_peer_record(peer, row.value, target):
                        raw = target[peer]
                        if not isinstance(peer_records, dict) and peer in self.relays:
                            self.relays[peer]["peer_record"] = raw
        return raw

    def service_election(self, domain, service, *, partition="0", allow_non_voter=False):
        """Sole constructor for a production service election (v1 singleton or sealed grant shard).

        Non-voters expose reads/forwarding by default; sealed multi-shard grants
        (``allow_non_voter=True``) allow any active relay in ``self.relays`` to contend
        under the real projected ``_v2_candidate_guard``.
        """
        part = str(partition)
        if self.node.peer_id not in self.voters:
            is_ordered_hs = (
                self._head_signer_replacement_sealed()
                and self.control_seed is not None
                and (
                    self.node.peer_id in getattr(getattr(self, "_hs_overlay", None), "authorized_head_signers", ())
                    or (self._refresh_head_signer_orders() is not None
                        and self.node.peer_id in getattr(getattr(self, "_hs_overlay", None), "authorized_head_signers", ()))
                )
            )
            if not is_ordered_hs and not (allow_non_voter and domain == "grants" and self.node.peer_id in self.relays):
                return None
        key = (domain, service) if part == "0" else (domain, service, part)
        if key in self.elections:
            raise ValueError(f"duplicate production election owner: {domain}/{part}/{service}")
        candidate = {}
        if self.ro["v"] == 2:
            # T-55 compares projected eligibility once it exists. An initial
            # voter may omit it only in the empty genesis window, and that
            # absence is part of the election compare. A present row, fence,
            # session, durable bootstrap closure, or accepted head never falls
            # back to the genesis table. Compare the local closure in T-55 too.
            candidate = dict(candidate_reads=(*self.eligible_relays.keys(self.node.peer_id),
                self._v2_bootstrap_suffixes()["closed"]),
                candidate_guard=lambda tx,reads:self._v2_candidate_guard(tx,reads,
                    policy_transition=service in ('heads','policy-proj'),
                    allow_blackout_reentry=(domain == 'services' and service == 'heads')))
        election = Election(self.store, S.Partition(self.binding["run_id"], domain, part), service,
            peer_id=self.node.peer_id,
            certificate_digest=ids.sha256(self.relays[self.node.peer_id]["relay_cert"]),
            binding=self.binding, bootstrap_genesis=self.plan.cluster_genesis,
            live_window=self.ro["replay_window_keys"], ttl_s=15,
            supported_policy_versions=(self.ro["v"],), **candidate)
        from mesh.control.services.startup import contender_delay
        contenders = tuple(sorted(self.relays.keys())) if allow_non_voter else self.voters
        delay_domain = domain if (part == "0" and not allow_non_voter) else f"{domain}/{part}"
        election.startup_delay_s=contender_delay(self.binding['run_id'],delay_domain,service,
            contenders,self.node.peer_id)
        self.elections[key] = election
        return election

    def run_binding(self):
        """Read-only copy for later authenticated transport mounts."""
        return copy.deepcopy(self.binding)

    def run_object(self):
        return copy.deepcopy(self.ro)

    def committed_clock(self):
        return self.composition.clock_sample()

    def service_inventory(self):
        """Local graph snapshot; availability is not audit acceptance."""
        return dict(self.composition.readiness())

    def _load_voters(self):
        # [DECISION] Deployment mapping is not authority: each claimed peer/key/role
        # is certificate-verified and the actual etcd member-list must map bijectively.
        values = cbor.decode((self.config.run_dir / "voters.cbor").read_bytes())
        cbor.check_iarray(values, ("peer_id",))
        self.voters = {}
        self.identities = {}
        if self._control_member_cert_renewal_sealed():
            cm_local = self.config.node_volume / "control-member-certs.cbor"
            if cm_local.is_file():
                try:
                    cm_doc = cbor.decode(cm_local.read_bytes())
                    for k in ("relay_cert", "control_member_cert", "head_signer_cert", "operator_cert", "peer_record"):
                        raw = cm_doc.get(k)
                        if isinstance(raw, (bytes, bytearray)) and raw:
                            self.sink.put(ids.cid(bytes(raw)), bytes(raw))
                except Exception:
                    pass
        for v in values:
            op = self.trust.add_operator(v["operator_cert"])
            if v["peer_id"] != ids.peer_id(v["node_pubkey"]):
                raise DynError(D.CERT_INVALID)
            self.voters[v["peer_id"]] = v
            self._voter_operator_pubkeys = {**getattr(self, "_voter_operator_pubkeys", {}),
                                            v["peer_id"]: bytes(op.body["subject_pubkey"])}
            for data in [
                v["relay_cert"],
                v["control_member_cert"],
                *v.get("head_signer_certs", []),
            ]:
                self.sink.put(ids.cid(data), data)
            self.sink.put(ids.cid(v["operator_cert"]), v["operator_cert"])
            self._bootstrap_role(v["peer_id"], "relay")
            self._bootstrap_role(v["peer_id"], "control-member")
            self.identities[v["peer_id"]] = quorum.MemberIdentity(
                v["peer_id"],
                op.body["operator_id"],
                ids.cid(v["control_member_cert"]),
                tuple(v["peer_urls"]),
                tuple(v["etcd_endpoints"]),
                tuple(v["client_urls"]),
            )
        if set(self.identities) != set(self.plan.cluster_genesis["initial_voters"]):
            raise DynError(D.CERT_INVALID, "voter mapping differs from ClusterGenesis")

    def _bootstrap_role(self, peer, role):
        v = self.voters[peer] if role == "control-member" else self.relays[peer]
        data = (
            v[role.replace("-", "_") + "_cert"]
            if role != "head-signer"
            else next(iter(v.get("head_signer_certs", [])), None)
        )
        if data is None:
            raise DynError(
                D.ROLE_DENIED, "head-signer role required to load control key"
            )
        op = self.trust.verify_operator(v["operator_cert"])
        cert = envelope.verify("role-cert", data, op.body["subject_pubkey"])
        C._validate_body("role-cert", cert.body)
        self.trust._live(cert.body)
        b = cert.body
        if (
            "issue-role" not in op.body["caps"]
            or b["role"] != role
            or b["subject_pubkey"] != v["node_pubkey"]
            or b["subject_peer_id"] != peer
            or b["operator_id"] != op.body["operator_id"]
            or b["run_id"] not in ("*", self.binding["run_id"])
        ):
            raise DynError(D.CERT_INVALID)
        return cert

    def _role_live(self, cid, peer):
        if self.ro["v"] == 2:
            self.certified_roles.register(peer, "control-member", cid, handshake_peer_id=peer)
            return self.certified_roles.role_cert_live(cid, peer)
        try:
            v = self.voters[peer]
            if cid != ids.cid(v["control_member_cert"]):
                return False
            self.trust.verify_role(
                v["control_member_cert"],
                node_pubkey=v["node_pubkey"],
                handshake_peer_id=peer,
                role="control-member",
            )
            return True
        except (KeyError, DynError):
            return False

    def _membership_intent(self, data):
        ver = envelope.verify(
            "membership-change",
            data,
            lambda kid: self.trust.issuer(kid, "change-membership"),
        )
        return ver.body

    def start(self):
        with self._lifecycle_lock:
            if self._stopped:
                raise RuntimeError("stopped relay runtime cannot be restarted")
            if self._started:
                return
            self._start()
            self._started = True

    def _await_cache_ready(self):
        """Wait for the first complete read of the control store at start.

        Ten seconds, as before. Under a sealed relay tier policy a relay that starts while
        the control store is slow (many relays starting at once, a loaded host) keeps
        waiting, up to three minutes, instead of failing its start and exiting.
        """
        if self.cache.ready.wait(10):
            return True
        if not isinstance(getattr(self, "ro", None), dict) or not isinstance(self.ro.get("relay_tier_policy"), dict):
            return False
        waited = 10
        while waited < 180 and not self._stop.is_set():
            log.warning("RELAY_START_CACHE_WAIT waited_s=%d (control store slow at start; still waiting)", waited)
            if self.cache.ready.wait(10):
                return True
            waited += 10
        return False

    def _start(self):
        log.info("R0 starting control runtime")
        try:
            self.composition.prepare()
            self.listener.starting()
            # An old descriptor must never advertise the restarted process.
            (self.config.state_dir / "diagnostics.json").unlink(missing_ok=True)
            from .diagnostics import Diagnostics
            self.diagnostics = Diagnostics(self.traffic, self.config.state_dir,
                                           int(os.environ.get("MESH_DYN_DIAGNOSTIC_PORT", "0")))
            try:
                relay_rows = genesis_rows(
                    self.plan,
                    list(self.genesis_relays.values()),
                    self.trust,
                    initial_relay_set_env=self.initial_relay_set_env,
                )
            except DynError as exc:
                if exc.status != D.EXPIRED:
                    raise
                p = S.Partition(self.binding["run_id"], "relays")
                q = T.q_key("genesis", self.ro["run_genesis_id"], "relays", "0", 0)
                try:
                    receipt, _ = T.get_receipt(self.store, p, q)
                except StoreUnavailable as unavailable:
                    raise DynError(D.RETRY_UNAVAILABLE, str(unavailable)) from None
                if receipt is None:
                    # No committed genesis yet. An expired first record is acceptable only when every relay
                    # whose first record expired has issued a live newer one on its own host with its own key
                    # (mesh/control/relay_first_record.py); absent that, refused as before.
                    from mesh.control import relay_first_record as _rfr
                    if not _rfr.genesis_stand_ins_live(self.store, self.binding, list(self.genesis_relays.values()), self.trust):
                        raise
                # C-RC2-12/16: only committed genesis may replay expired peer bytes.
                # install_all verifies the unchanged payload hash against its receipt.
                relay_rows = genesis_rows(
                    self.plan,
                    list(self.genesis_relays.values()),
                    self.trust,
                    initial_relay_set_env=self.initial_relay_set_env,
                    allow_expired_peer_records=True,
                )
            outcomes = genesis.install_all(
                self.store,
                self.plan,
                bootstrap_rows={
                    "members/0": M.genesis_rows(self.plan),
                    "relays/0": relay_rows,
                    **self.composition.bootstrap_rows(),
                },
            )
            for out in outcomes.values():
                if not out.ok:
                    raise DynError(out.status)
            self.initial_sessions = None
            self._relay_session_keeper = None
            if self.ro['v'] == 2 and self.is_runtime_joining_relay:
                self._establish_own_relay_session()
            elif self.ro['v'] == 2 and self.node.peer_id in self.relays:
                if self._genesis_bootstrap_open() and self.acceptor.floor is None:
                    from .initial_sessions import InitialRelaySessions
                    self.initial_sessions = InitialRelaySessions(self)
                    self.initial_sessions.prepare()
                else:
                    self._resume_or_reestablish_relay_session()
            elif self.ro['v'] == 2:
                self._resume_or_reestablish_relay_session()
            if self._control_member_cert_renewal_sealed():
                self._refresh_control_member_certs()
            if self._head_signer_replacement_sealed():
                self._refresh_head_signer_orders()
            if (
                format(self.store.cluster_id, "x")
                != self.plan.cluster_genesis["etcd_cluster_id"]
            ):
                raise DynError(
                    D.WRONG_RUN, "control cluster differs from ClusterGenesis"
                )
            for cache in self.caches.values():
                cache.start()
            if not self._await_cache_ready():
                raise DynError(D.RETRY_UNAVAILABLE)
            services = self._service_roles()
            for p, service in services:
                self.service_election(p.domain, service)
            # Composition elections already exist. Complete the core roster
            # before starting any contender, so per-service hash variance
            # cannot place most full source readers on the head publisher.
            from mesh.control.services.startup import spread_contenders
            spread_contenders(self.binding['run_id'],self.elections,self.voters,self.node.peer_id)
            worker = threading.Thread(
                target=self._warm_archive_cache_loop,
                daemon=True,
                name="dyn-archive-cache-warmer",
            )
            self.workers.append(worker)
            worker.start()
            for p, service in services:
                key = (p.domain, service)
                election = self.elections[key]
                worker = threading.Thread(
                    target=self._loop,
                    args=(key, election),
                    daemon=True,
                    name=f"dyn-{p.domain}-{service}",
                )
                self.workers.append(worker)
                worker.start()
            worker = threading.Thread(
                target=self._observe, daemon=True, name="dyn-head-observer"
            )
            self.workers.append(worker)
            worker.start()
            from .recovery import monitor_store
            worker = threading.Thread(target=monitor_store, args=(self,), daemon=True,
                                      name="dyn-store-recovery")
            self.workers.append(worker)
            worker.start()
            if self.learner_vouch_publisher is not None:
                self.learner_vouch_publisher.start()
                self.learner_vouch_publisher.commit_vouch()
                worker = threading.Thread(
                    target=self._learner_vouch_loop,
                    daemon=True,
                    name="dyn-learner-vouch",
                )
                self.workers.append(worker)
                worker.start()
            if self.learner_verifier is not None:
                self.learner_verifier.start_cache()
            self.composition.start()
        except BaseException:
            self.stop()
            raise

    def _service_roles(self):
        # [DECISION] Members candidates also hold the head-signer/control key;
        # Join certificates never substitute a relay node signing key.
        services = (
            [(self.members_partition, "members")] if self.control_seed else []
        )
        services += [
            (S.Partition(self.binding["run_id"], d), service)
            for d in P.AUTHORIZING
            for service in ("members-proj", "source-proj")
        ]
        if self.ro['v'] == 2:
            if 'cpu_ownership' in self.ro or 'native_departure' in self.ro:
                services.append((self.members_partition,'source-proj'))
        if self._member_relay_copies_sealed() or self._relay_cert_renewal_sealed():
            # Sealed relay_tier_policy.member_relay_copies: the relay copies the ceremony installs in the
            # members and relays partitions need a projector of their own where the run has none.
            for extra in ((self.members_partition, 'source-proj'),
                          (S.Partition(self.binding["run_id"], "relays"), 'source-proj')):
                if extra not in services:
                    services.append(extra)
            services += [(S.Partition(self.binding['run_id'],d),'policy-proj')
                for d in S.DOMAINS if d != 'services']
        services += [
            (self.services_partition, "quorum"),
            (self.services_partition, "supervisor"),
            (S.Partition(self.binding["run_id"], "relays"), "registry"),
            # Receipt import uses this original E guard. The serving relay
            # must own the live election, not just a publication listener.
            (S.Partition(self.binding["run_id"], "ownership"), "publication"),
        ]
        if self.composition.manifest is None:
            # Preserve the real S1 empty-ledger settlement proof for a
            # control-only plan. A sealed corpus selects DataService instead;
            # these owners are mutually exclusive, never competing loops.
            services.append((S.Partition(self.binding["run_id"], "grants"), "data"))
        if self.control_seed:
            services.append((self.services_partition, "heads"))
        # [DECISION] Non-voters serve/forward and observe heads; S1 bootstrap
        # elections remain restricted to initial voters by A0-09/T-55.
        if self.node.peer_id not in self.voters:
            services = []
        return services

    def listener_started(self, self_probe_unix_ns):
        """Called by E0 only after a gRPC Ping to the bound listener completes."""
        self.listener.back(self_probe_unix_ns)
        self.diagnostics.start()

    def start_sidecar(self, *, head_source=None):
        """The configured E0 command owns exactly one certified child."""
        from .sidecar import launch_relay, LocalIdentity, PublicListener
        with self._lifecycle_lock:
            if self._stopped or self._stop.is_set():
                raise DynError(D.RETRY_UNAVAILABLE, "relay is stopping")
            if self.sidecar is not None:
                return
            host = os.environ.get("MESH_DYN_PUBLIC_IP")
            bind_host = (os.environ.get("MESH_DYN_BIND_HOST") or "").strip() or None
            port = os.environ.get("MESH_DYN_PXP2P_PORT")
            binary = os.environ.get("MESH_DYN_PXP2P")
            if not host or not port or not binary:
                raise DynError(D.REFUSED_STATE, "explicit public IP, pxp2p port and MESH_DYN_PXP2P required")
            try:
                port = int(port)
            except ValueError:
                raise DynError(D.REFUSED_STATE, "pxp2p port must be an integer") from None
            sealed_retry = (
                isinstance(getattr(self, "ro", None), dict)
                and isinstance(self.ro.get("relay_tier_policy"), dict)
            )
            self.sidecar = launch_relay(run_dir=self.config.run_dir,
                identity=LocalIdentity(self.config.state_dir / "pxp2p", self.config.node_volume / "node.key"),
                listener=PublicListener(host, port, bind_host=bind_host), head_source=self.sink if head_source is None else head_source,
                pxp2p_bin=Path(binary), cancel=self._stop,
                on_peer_sync=self._sync_peer_records,
                propagate_cancel_on_error=not sealed_retry,
                # Sealed relay tier policy: a publisher that finds its head below the
                # floor is behind. It wakes this relay's head observer (which fetches and
                # adopts the committed head) and waits; it never stops the relay.
                behind_floor_retry=sealed_retry,
                on_behind=self._head_changed.set if sealed_retry else None,
                # Sealed relay_tier_policy.sidecar_admission_gate: the sidecar serves in full only the
                # learners whose admission this relay verified (its live learner-tier sessions).
                admitted_source=self._sidecar_admitted_rows)
            if self._control_member_cert_renewal_sealed():
                self.sidecar.peer_record_overlay = self._control_member_peer_overlay
                self._refresh_control_member_certs()

    def _control_member_peer_overlay(self) -> dict[bytes, bytes]:
        if not self._control_member_cert_renewal_sealed():
            return {}
        try:
            self._refresh_control_member_certs()
        except Exception:
            pass
        overlay = getattr(self, "_cm_cert_overlay", None)
        if overlay is None:
            return {}
        return dict(getattr(overlay, "cm_peer_records", {}))

    def _sidecar_admitted_rows(self):
        from mesh.discovery import admitted as _admitted
        pub = getattr(self, "learner_vouch_publisher", None)
        if pub is None:
            return []
        return _admitted.rows_from_session_entries(pub.table.snapshot_entries())

    def request_sidecar_start(self):
        """Use the sole observer task for late certification, one attempt at a time.

        The observer's store calls use the original bounded query timeout and
        shutdown cancellation. Never create a retry thread per failed head.
        """
        with self._lifecycle_lock:
            if not self._stopped and not self._stop.is_set():
                self._sidecar_requested = True

    def _stop_sidecar(self):
        if self.sidecar is None:
            return
        result = self.sidecar.stop()
        if not isinstance(result, dict) or result.get('closed') is not True:
            raise DynError(D.RETRY_UNAVAILABLE, "certified sidecar still stopping")
        self.sidecar = None

    def _new_store_recovery(self, retry_window):
        """The relay's store-loss latch. EVERY run (design ruling 3 with the blackout lane's approval: a
        defect fix, not a policy, so no sealed key selects it): the loss of the control store for the retry
        window is not the end of this process for its learners. Heartbeats are refused while the store is away
        and are served again from the first store reply; whether a heartbeat is then answered is the ordinary
        rule's (a stale committed head still refuses it, HEAD_STALE, until a head is fresh). Before, the latch
        was ended only with ``relay_tier_policy.blackout_reentry`` sealed: without it a relay that had lost the
        store for ``limits.store_retry_max_ms`` refused every heartbeat until it was started again."""
        return StoreRecovery(retry_window, self.announce_down, recoverable=True, back=self._announce_store_back)

    def announce_down(self):
        # Every read below has a default: this is also called on a relay that is being stopped, or that never
        # finished starting, and nothing here may keep the terminal notice from being written then.
        recovery = getattr(getattr(self, "store", None), "recovery", None)
        stopping = any(flag is not None and flag.is_set()
                       for flag in (getattr(self, "_stop", None), getattr(self, "_draining", None)))
        if recovery is not None and getattr(recovery, "recoverable", False) is True and not stopping:
            # This is the store that went away, not this relay stopping: the
            # listener's notice "down" is terminal for the process, so it is not written; heartbeats are
            # refused (require_serving) until the store answers again.
            log.warning("RELAY_STORE_UNREACHABLE for the whole retry window (%.0f s): heartbeats are refused "
                        "until the control store answers again; this relay stays up", recovery.window_s)
            return
        self.listener.down()

    def _announce_store_back(self, was_down_s):
        log.warning("RELAY_STORE_BACK the control store answers again after %.0f s without it: "
                    "heartbeats are served again", was_down_s)

    def resign_and_drain(self, *, timeout_s: float | None = None) -> dict:
        """Graceful SIGTERM handoff: reject new grants cleanly, drain in-flight
        local grants, atomically resign every held leadership (T-56.R), drain
        in-flight forwarded requests, and hold a short post-resign grace while
        the gRPC listener still returns RETRY_NOT_LEADER / RETRY_UNAVAILABLE."""
        started = time.monotonic()
        if timeout_s is None:
            raw_t = os.environ.get("MESH_RELAY_GRACEFUL_DRAIN_S", "").strip()
            try:
                timeout_s = max(0.5, float(raw_t)) if raw_t else 10.0
            except ValueError:
                timeout_s = 10.0
        else:
            timeout_s = max(0.5, float(timeout_s))
        deadline = started + timeout_s
        self._draining.set()
        self._grant_drain.start_draining()

        # 1. Drain in-flight local DataAuthority RPCs BEFORE revoking the data lease.
        local_budget = min(deadline, time.monotonic() + min(3.0, timeout_s * 0.4))
        local_rem = self._grant_drain.wait_local(local_budget)
        if local_rem:
            log.warning("RELAY_GRACEFUL_DRAIN local_grants_remaining=%d", local_rem)

        # 2. Atomically resign every held leadership (composed services + core leaders).
        from mesh.control.services import revoke_lead, finish_election_retirement
        resigned = []

        def _release_one(label, election, lead):
            if election is None or lead is None:
                return False
            op_end = min(deadline, time.monotonic() + 2.0)
            ok = False
            try:
                with self.store.request_cancellation(None), self.store.request_deadline(max(time.monotonic() + 0.2, op_end)):
                    out = election.release(lead)
                    ok = bool(out.ok)
                    if not ok:
                        revoke_lead(election, lead)
                        fin = finish_election_retirement(election, lead)
                        ok = bool(fin.ok)
            except Exception as exc:
                log.warning("RELAY_GRACEFUL_RESIGN service=%s err=%s", label, exc)
                try:
                    lead.keeper.stop(revoke=True)
                except Exception:
                    pass
            resigned.append(label)
            log.info("RELAY_GRACEFUL_RESIGN service=%s ok=%d elapsed_s=%.3f",
                     label, int(ok), time.monotonic() - started)
            return ok

        # Stop composed services from re-acquiring and release their held leaderships.
        comp = getattr(self, "composition", None)
        if comp is not None:
            svc_entries = []
            for attr in (
                "data_service", "planner_service", "placement_service",
                "supervisor_service", "verifier_service", "rollout_service",
                "cpu_owner_service", "native_owner_service", "native_first_verifier",
            ):
                svc = getattr(comp, attr, None)
                if svc is not None:
                    svc_entries.append((attr, svc))
            for k, svc in list((getattr(comp, "data_services", None) or {}).items()):
                if svc is not None and svc is not getattr(comp, "data_service", None):
                    svc_entries.append((f"data_service/{k}", svc))
            for k, svc in list((getattr(comp, "faa_services", None) or {}).items()):
                if svc is not None:
                    svc_entries.append((f"faa/{k}", svc))
            for k, svc in list((getattr(comp, "native_seed_services", None) or {}).items()):
                if svc is not None:
                    svc_entries.append((f"native_seed/{k}", svc))
            for name, svc in svc_entries:
                stop_ev = getattr(svc, "_stop", None)
                if stop_ev is not None:
                    stop_ev.set()
                wake_ev = getattr(svc, "_wake", None)
                if wake_ev is not None:
                    wake_ev.set()
                lead = getattr(svc, "lead", None)
                election = getattr(svc, "election", None)
                svc.authority = None
                svc.state = "FROZEN"
                if lead is not None and election is not None:
                    _release_one(f"{election.p.domain}/{election.service}", election, lead)
                    lock = getattr(svc, "_lock", None)
                    if lock is not None and lock.acquire(timeout=0.5):
                        try:
                            if svc.lead is lead:
                                svc.lead = None
                            svc.authority = None
                            svc.state = "FROZEN"
                        finally:
                            lock.release()
                # Also release DataService's retention election if held.
                rlead = getattr(svc, "_retention_lead", None)
                relection = getattr(svc, "retention_election", None)
                if rlead is not None and relection is not None:
                    _release_one(f"{relection.p.domain}/{relection.service}", relection, rlead)
                    svc._retention_lead = None

        # Release every core per-domain leadership in self.leaders (heads, members, *-proj, etc.).
        # If we hold services/heads and a head publication is already in-flight, wait for
        # _head_publish_lock to clear before releasing services/heads so an already-committed
        # snapshot/current is never stranded without its matching heads/<seq> delivery.
        with self._lock:
            core_leads = list(self.leaders.items())
            for key, _ in core_leads:
                self.leaders.pop(key, None)
                if key == ("members", "members"):
                    self.members_service = None
                    self._heartbeat_queue.fail_pending(D.RETRY_NOT_LEADER)
                    if comp is not None:
                        comp.members_changed()
        heads_entry = None
        for key, lead in core_leads:
            if key == ("services", "heads"):
                heads_entry = (key, lead)
                continue
            election = self.elections.get(key)
            _release_one(f"{key[0]}/{key[1]}", election, lead)
        if heads_entry is not None:
            pub_lock = getattr(self, "_head_publish_lock", None)
            if pub_lock is not None:
                wait_pub = min(5.0, max(0.2, deadline - time.monotonic()))
                if pub_lock.acquire(timeout=wait_pub):
                    pub_lock.release()
                else:
                    log.warning("RELAY_GRACEFUL_DRAIN head_publish_lock_timeout_s=%.2f", wait_pub)
            key, lead = heads_entry
            election = self.elections.get(key)
            _release_one(f"{key[0]}/{key[1]}", election, lead)

        # 3. Drain in-flight forwarded grant & heartbeat RPCs while listener is still open.
        inflight_rem = self._grant_drain.wait_all(deadline)
        self._rpc_drain.wait(deadline=deadline)

        # 4. Short post-resign grace window so any follower that read stale svc/data/0
        #    immediately before step 2 receives clean RETRY_NOT_LEADER instead of UNAVAILABLE.
        raw_grace = os.environ.get("MESH_RELAY_POST_RESIGN_GRACE_S", "").strip()
        try:
            post_grace = max(0.0, float(raw_grace)) if raw_grace else 0.5
        except ValueError:
            post_grace = 0.5
        wait_s = min(post_grace, max(0.0, deadline - time.monotonic()))
        if wait_s > 0:
            time.sleep(wait_s)
        inflight_rem = self._grant_drain.wait_all(deadline)
        elapsed = time.monotonic() - started
        log.info(
            "RELAY_GRACEFUL_DRAIN_DONE resigned=%s inflight_remaining=%d elapsed_s=%.3f",
            ",".join(resigned) if resigned else "none",
            inflight_rem,
            elapsed,
        )
        return dict(resigned=resigned, inflight_remaining=inflight_rem, elapsed_s=elapsed)

    def stop(self):
        # A startup holding _lifecycle_lock must see cancellation immediately.
        self._stop.set()
        self._head_changed.set()
        for wake in self._service_wakes.values():
            wake.set()
        with self._lifecycle_lock:
            if self._shutdown_complete:
                return
            self._stopped = True
            self._shutdown()
            self._shutdown_complete = True

    def _shutdown(self):
        errors = []
        def clean(fn):
            try:
                fn()
            except Exception as exc:
                errors.append(exc)
        # Partial construction/startup cleanup may have no listener yet.
        if getattr(self, "listener", None) is not None:
            clean(self.announce_down)
        self._rpc_drain.wait()
        self._stop.set()
        for worker in self.workers:
            if worker.ident is not None:
                self.store.cancel_requests(worker.ident)
        # Do not wait for a tick's Python lock or join before fencing its
        # mutation authority. A late acquisition checks _stop below.
        from mesh.control.services import revoke_lead
        for key, lead in list(self.leaders.items()):
            clean(lambda key=key, lead=lead: revoke_lead(self.elections[key], lead))
        if self.sidecar is not None:
            clean(self._stop_sidecar)
        initial_sessions = getattr(self, 'initial_sessions', None)
        if initial_sessions is not None and initial_sessions.keeper is not None:
            clean(lambda: initial_sessions.keeper.stop(revoke=True))
        relay_session_keeper = getattr(self, '_relay_session_keeper', None)
        if relay_session_keeper is not None:
            clean(lambda: relay_session_keeper.stop(revoke=True))
        if getattr(self, "_learner_vouch_dirty", None) is not None:
            self._learner_vouch_dirty.set()
        if getattr(self, "learner_verifier", None) is not None:
            clean(self.learner_verifier.stop_cache)
        if getattr(self, "learner_vouch_publisher", None) is not None:
            clean(lambda: self.learner_vouch_publisher.stop(revoke_lease=True))
        clean(self.composition.stop)
        clean(self._join_recovery)
        clean(self._join_heartbeat_renewals)
        if self.diagnostics is not None:
            clean(self.diagnostics.stop)
        from mesh.control.services import join_worker
        deadline = time.monotonic() + self.ro["limits"]["rpc_query_deadline_ms"] / 1000
        for worker in reversed(self.workers):
            clean(lambda worker=worker: join_worker(worker, deadline=deadline))
        if any(worker.is_alive() for worker in self.workers):
            # Preserve store/trace and the original handles for another reap.
            # The stopped runtime cannot start or advertise again.
            raise errors[0] if errors else DynError(D.RETRY_UNAVAILABLE, "runtime workers still stopping")
        for key, (lead, _) in list(self._retiring_leaders.items()):
            clean(lambda key=key, lead=lead: self._retire_lead(key, self.elections[key], lead))
        if self._retiring_leaders:
            raise errors[0] if errors else DynError(D.RETRY_UNAVAILABLE, "leadership still stopping")
        if self.composition.lifecycle._started or self.sidecar is not None:
            raise errors[0] if errors else DynError(D.RETRY_UNAVAILABLE, "service cleanup still pending")
        for key, lead in list(self.leaders.items()):
            try:
                self.elections[key].release(lead)
            except (DynError, StoreError):
                lead.keeper.stop()
        for cache in self.caches.values():
            if cache._t.is_alive():
                clean(cache.stop)
        with self._lock:
            channels = list(self._forward_channels.values())
            self._forward_channels.clear()
        for channel in channels:
            clean(channel.close)
        clean(self.store.close)
        clean(self.trace.close)
        if errors:
            raise errors[0]

    def _heads_leader_gives_up(self, exc) -> bool:
        """Sealed ``legacy_trunk_home.outage.heads_leader_give_up_s`` only (a run without the key: False,
        always, and no state is kept). Called for each refused publication of the elected services/heads
        leader. True once publications have been refused, without one that was not, for the sealed time:
        the caller then releases the lease, and this relay does not campaign for it again for twice that
        time, so that every other relay of a small fleet gets the lease before this one does again."""
        if self._blackout_yields_heads_lead(exc):
            return True
        from mesh.control import trunk_outage as _to
        give_up_s = _to.sealed_int(getattr(self, "ro", None), "heads_leader_give_up_s")
        if give_up_s is None:
            return False
        now = time.monotonic()
        since = getattr(self, "_heads_refused_since", None)
        if since is None:
            self._heads_refused_since = now
            return False
        if now - since < give_up_s:
            return False
        self._heads_refused_since = None
        self._heads_stand_back_until = now + 2.0 * give_up_s
        log.warning(
            "HEADS_LEADER_GIVES_UP refused_for_s=%.1f last=%s %s: the lease is released; this relay "
            "does not campaign for services/heads for %d s",
            now - since, getattr(getattr(exc, "status", None), "name", "STORE"), str(exc)[:160], 2 * give_up_s)
        return True

    def _heads_journal_resume_sealed(self) -> bool:
        """``legacy_trunk_home.outage.heads_journal_resume`` of this relay's run object is sealed ``True``."""
        from mesh.control import trunk_outage as _to
        return _to.sealed_true(getattr(self, "ro", None), "heads_journal_resume")

    def _own_session_keeper(self):
        keeper = getattr(self, "_relay_session_keeper", None)
        if keeper is None:
            keeper = getattr(getattr(self, "initial_sessions", None), "keeper", None)
        return keeper

    def _own_session_gone_or_replaced(self) -> bool:
        """Sealed ``outage.heads_journal_resume`` only (its one caller checks the key). True when the session
        lease that holds THIS relay's ``relay-auth`` and ``relay-sess`` rows is known to be gone or to be
        another one than when it won its heads lease: its keeper has reported the lease lost; or the keeper
        is a new one (the session was taken again under a new lease); or the store says the lease has no
        time left (the keeper renews every third of the lease time and learns of a lease that ran out only
        at its next turn, up to 10 s later). A store that cannot be asked: False (nothing is released)."""
        keeper = self._own_session_keeper()
        if keeper is None:
            return False
        if keeper.lost.is_set():
            return True
        won_under = getattr(self, "_heads_lead_session_lease", None)
        if won_under is not None and keeper.lease_id != won_under:
            return True
        try:
            return self.store.lease_ttl(keeper.lease_id) <= 0
        except (StoreError, StoreUnavailable, AmbiguousCommit):
            return False

    def _own_term_advanced_ahead_of_head(self) -> bool:
        """Sealed ``control_member_cert_renewal`` / ``head_signer_replacement`` only: True when
        THIS relay's live ``relays/0/relay-auth/<own>`` term is strictly ahead of the currently
        accepted head's RelaySet entry for this relay. Only another head signer can publish the
        head citing our new term; releasing ``services/heads`` avoids a self-deadlock."""
        if not (self._control_member_cert_renewal_sealed() or self._head_signer_replacement_sealed()):
            return False
        try:
            a = self.eligible_relays.sources.peek()
            rec = next((r for r in a.relay_set["entries"] if r["peer_id"] == self.node.peer_id), None)
            if rec is None:
                return False
            from mesh.control.relay_sessions import RELAY_AUTH
            rp = S.Partition(self.binding["run_id"], "relays")
            row, _ = self.store.get(rp.key(S.rest("relay-auth", self.node.peer_id)))
            if row is None:
                return False
            auth = RELAY_AUTH.decode(row.value)
            return int(auth["term"]) > int(rec["term"])
        except Exception:
            return False

    #: Sealed blackout_reentry: seconds a relay that yielded the heads lease does not campaign for it.
    BLACKOUT_STAND_BACK_S = 60.0

    def _blackout_yields_heads_lead(self, exc) -> bool:
        """Sealed ``relay_tier_policy.blackout_reentry`` only (a run without it: False, no state kept).

        After a store stall the lease of services/heads is free and any relay may win it. The relay that
        led before may have committed its snapshot import for the next head and not the head: then
        ``snapshot/current`` names vectors only THAT relay holds, every other relay is refused its import
        with ``previous vectors unavailable``, and it cannot fetch them, because its peers refuse every
        read while the committed head is stale. A relay in that place kept the lease and tried again once
        a second: the re-entry waited until the lease happened to pass to the right relay (real-process
        run b2: 274 s, against 2 to 6 s when the previous leader won at once). Here such a leader releases
        the lease at its first such refusal and stands back for ``BLACKOUT_STAND_BACK_S``: after at most
        (relays - 1) turns the relay that holds the bytes is the only one campaigning. Only while the
        committed head is stale: with a fresh head the bytes are fetched from a peer as before."""
        from mesh.control import blackout_quorum as _bq
        if _bq.policy(getattr(self, "ro", None)) is None:
            return False
        text = str(exc)
        if getattr(exc, "status", None) != D.RETRY_UNAVAILABLE or "previous" not in text or "unavailable" not in text:
            return False
        try:
            durable = _bq.read_durable_head(self.store, self.services_partition)
            if durable is None or int(self.clock()) - int(durable["head"]["time_unix_ms"]) <= int(self.ro["timing"]["T_stale"]):
                return False
        except Exception:
            return False
        self._heads_refused_since = None
        self._heads_stand_back_until = time.monotonic() + self.BLACKOUT_STAND_BACK_S
        log.warning(
            "BLACKOUT_REENTRY_LEAD_YIELDED %s while head seq=%s is stale: this relay does not hold the previous "
            "leader's vectors; the lease is released and this relay does not campaign for services/heads for %d s",
            text[:120], durable["seq"], int(self.BLACKOUT_STAND_BACK_S))
        return True

    #: The place mark of the lease revoke of a retiring lead (set in ``_retire_lead``).
    PLACE_RETIRING_LEAD_LEASE_REVOKE = "retiring_lead_lease_revoke"

    def _service_store_trouble(self, key, exc):
        """An elected service's turn ended in the control store client's StoreUnavailable or AmbiguousCommit.
        The loop goes on and tries again either way. Sealed relay_tier_policy.request_line: ONE warning
        line, but only for the two places named by their mark on the exception, set where it is raised:
        the lease revoke of a retiring lead (either class: a revoke is safe to repeat, the retirement is
        tried again), and a READ whose deadline passed before it was sent (StoreUnavailable only: nothing
        reached the store). Everything else in a turn (an ambiguous commit of a head, a grant, a projection
        row; a store that cannot be reached; a subclass of either class) is the error with its traceback,
        as without the key (called from the ``except`` clause that caught ``exc``)."""
        from mesh.control import request_line as _request_line
        from mesh.control.client import PLACE_READ_DEADLINE
        try:
            sealed = _request_line.settings(getattr(self, "ro", None)) is not None
        except Exception:
            sealed = False
        place = getattr(exc, "request_line_place", None)
        named = ((place == self.PLACE_RETIRING_LEAD_LEASE_REVOKE and type(exc) in (StoreUnavailable, AmbiguousCommit))
                 or (place == PLACE_READ_DEADLINE and type(exc) is StoreUnavailable))
        if sealed and named:
            # a run of such failures that lasts over 10 s with no answer of the store in between is an
            # outage: the error with its traceback again (request_line.StoreTrouble)
            trouble = getattr(self, "_store_trouble", None)
            if trouble is None:
                trouble = self._store_trouble = _request_line.StoreTrouble()
            named = not trouble.sustained(getattr(self, "store", None))
        if sealed and named:
            log.warning("dyn service %s/%s refused: control store request not confirmed (%s), tried again: %s: %s",
                        key[0], key[1], place, type(exc).__name__, str(exc)[:160])
        else:
            log.exception("dyn service %s/%s failed", *key)

    def _retire_lead(self, key, election, lead):
        """Retain the exact retiring generation; fence before every bounded reap.

        All cleanup arms run even if revocation, a join or release raises. A
        failed reap prevents this worker acquiring a successor membership term.
        """
        with self._lock:
            retiring = self._retiring_leaders.get(key)
            if retiring is None:
                service = self.members_service if key == ("members", "members") else None
                self._retiring_leaders[key] = (lead, service)
                if service is not None:
                    self.members_service = None
                    self._heartbeat_queue.fail_pending(D.RETRY_NOT_LEADER)
                    self.composition.members_changed()
            else:
                lead, service = retiring
        errors = []
        def clean(fn):
            try:
                return fn()
            except Exception as exc:
                errors.append(exc)
        # Cancellation of the worker's normal RPCs must not cancel its fence.
        with self.store.request_cancellation(None):
            from mesh.control.services import revoke_lead, finish_election_retirement
            def revoke():
                try:
                    revoke_lead(election, lead)
                except (StoreUnavailable, AmbiguousCommit) as exc:
                    # the place, for the one warning line of the sealed request line (_service_store_trouble)
                    exc.request_line_place = self.PLACE_RETIRING_LEAD_LEASE_REVOKE
                    raise
            clean(revoke)
            def release_floor():
                out = finish_election_retirement(election, lead)
                if not out.ok:
                    raise DynError(out.status, out.detail)
            clean(release_floor)
        if key == ("members", "members"):
            clean(self._join_recovery)
            clean(self._join_heartbeat_renewals)
            if service is not None:
                clean(service.stop)
        if errors:
            raise errors[0]
        with self._lock:
            self._retiring_leaders.pop(key, None)
            if self.leaders.get(key) is lead:
                self.leaders.pop(key, None)

    def _warm_archive_cache_loop(self):
        """Warm the process-local head archive cache in the background on every relay."""
        if not heads.archive_prewarm_enabled():
            self._archive_cache_warmed.set()
            return
        interval_s = heads.archive_prewarm_interval_s()
        failures = 0
        with self.store.request_cancellation(self._stop):
            while not self._stop.is_set():
                try:
                    t0 = time.monotonic()
                    stats = heads.warm_archive_cache(self.store, self.binding["run_id"])
                    failures = 0
                    if not self._archive_cache_warmed.is_set():
                        log.info(
                            "HEAD_ARCHIVE_CACHE_WARMED rev=%d scanned=%d kept=%d elapsed_s=%.3f",
                            stats["revision"],
                            stats["scanned"],
                            stats["kept"],
                            time.monotonic() - t0,
                        )
                        self._archive_cache_warmed.set()
                except Exception as exc:
                    # Catch StoreUnavailable (sibling of StoreError raised on timeouts/deadlines),
                    # DynError, StoreError, and any unexpected error so a transient failure never
                    # kills the warmer thread permanently.
                    failures += 1
                    backoff_s = min(interval_s, 0.25 * (2 ** min(failures - 1, 6)))
                    if not self._stop.is_set():
                        if isinstance(exc, (StoreUnavailable, DynError, StoreError)):
                            log.warning(
                                "head archive cache warm tick failed (attempt=%d, retry_in=%.2fs): %s",
                                failures,
                                backoff_s,
                                exc,
                            )
                        else:
                            log.warning(
                                "head archive cache warm tick failed with unexpected error "
                                "(attempt=%d, retry_in=%.2fs): %s",
                                failures,
                                backoff_s,
                                exc,
                                exc_info=True,
                            )
                    self._stop.wait(backoff_s)
                    continue
                self._stop.wait(interval_s)

    def _archive_warm_gate_budget_s(self) -> float:
        """Maximum cumulative wait for initial cache warm before campaigning cold.

        Capped at one third of RunObject.timing.T_stale (60s in production -> 20s)
        so a failover with a cold or stuck warmer never runs past T_stale.
        """
        ro = getattr(self, "ro", None)
        t_stale_ms = None
        if isinstance(ro, dict):
            timing = ro.get("timing")
            if isinstance(timing, dict) and timing.get("T_stale") is not None:
                t_stale_ms = float(timing["T_stale"])
        if t_stale_ms is None or t_stale_ms <= 0:
            t_stale_ms = 60_000.0
        max_budget_s = (t_stale_ms / 1000.0) / 3.0
        return min(heads.archive_prewarm_timeout_s(), max_budget_s)

    def _wait_for_archive_cache_warm(self) -> bool:
        """Wait up to T_stale/3 in total across attempts for initial warm, then campaign cold."""
        if not heads.archive_prewarm_enabled():
            return True
        warmed = getattr(self, "_archive_cache_warmed", None)
        if warmed is None or warmed.is_set():
            return True
        if getattr(self, "_archive_warm_gate_exhausted", False):
            return True
        budget_s = self._archive_warm_gate_budget_s()
        waited_s = float(getattr(self, "_archive_warm_gate_waited_s", 0.0))
        remaining_budget = budget_s - waited_s
        if remaining_budget <= 0:
            self._archive_warm_gate_exhausted = True
            return True
        t_start = time.monotonic()
        deadline = t_start + remaining_budget
        while not warmed.is_set():
            if self._stop.is_set():
                self._archive_warm_gate_waited_s = waited_s + max(0.0, time.monotonic() - t_start)
                return False
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                self._archive_warm_gate_waited_s = waited_s + max(0.0, time.monotonic() - t_start)
                self._archive_warm_gate_exhausted = True
                log.warning(
                    "head archive cache initial warm timed out after %.2fs (budget=%.2fs); campaigning cold",
                    self._archive_warm_gate_waited_s,
                    budget_s,
                )
                return True
            warmed.wait(min(0.1, remaining))
        self._archive_warm_gate_waited_s = waited_s + max(0.0, time.monotonic() - t_start)
        return True

    def _loop(self, key, election):
        with self.store.request_cancellation(self._stop):
            self._loop_until_stopped(key, election)

    def _loop_until_stopped(self, key, election):
        lead = None
        projection = None
        nonce = os.urandom(16).hex()
        acquisition_pending = False
        def stop_projection():
            nonlocal projection
            if projection is not None and projection.renewals is not None:
                projection.renewals.stop()
            projection = None
        try:
            from mesh.control.services.startup import await_contender
            if not await_contender(election,self._stop):return
            wake = None
            if self.ro.get('cpu_lifecycle', {}).get('v') == 2:
                wake = self._service_wakes.get(key)
            while not self._stop.is_set():
                if wake is not None:
                    wake.clear()
                members_idle = False
                projection_idle = False
                try:
                    self._budget_sample()
                    initial = getattr(self, 'initial_sessions', None)
                    if initial is not None and lead is not None and self.sink.pointer() is None:
                        initial.step(key, lead)
                        self._stop.wait(.05)
                        continue
                    if key in self._retiring_leaders:
                        stop_projection()
                        self._retire_lead(key, election, lead)
                        lead = None
                    if (key != ('services', 'supervisor') and lead is None
                            and not acquisition_pending):
                        # An occupied election is a read-only deferral. Do it
                        # before entering the shared current-head/trust cut:
                        # idle contenders otherwise queue a full eligibility
                        # validation ahead of every real heartbeat and view.
                        # The original authorization and second election read
                        # below STILL run before any acquisition or effect.
                        current = getattr(election, 'current', None)
                        if current is not None and current()[0] is not None:
                            self._stop.wait(0.5)
                            continue
                    if key[1] == 'policy-proj' and lead is not None and not lead.lost:
                        # T-47 alone can install the authenticated current
                        # source over a lagging destination. Its own original
                        # E guard/live role/session/fence/source CAS authorize
                        # this copy; no ordinary effect uses the predecessor.
                        from .policy_projection import project
                        out = project(self,election.p,lead.guard)
                        if not out.ok:raise DynError(out.status,out.detail)
                        # This named copy has its own complete source/role
                        # proof and E/CAS. It grants no ordinary work while
                        # the head and exact live copies are converging.
                        (wake if wake is not None else self._stop).wait(.5)
                        continue
                    authority_pointer = self.sink.pointer()
                    try:
                        if key == ('services','supervisor'):
                            # This worker opens no persistent election here.
                            # Its tick checks the original role immediately
                            # before EACH expiry/acquisition/effect. Pure idle
                            # inspection must not duplicate that full cut.
                            pass
                        elif key == ('members','members'):
                            self._members_authority()
                        elif self.ro['v'] == 2 and self.sink.pointer() is not None and key[1] in ('heads','policy-proj'):
                            self._policy_transition_authority(allow_blackout_reentry=(key == ('services', 'heads')))
                        else:
                            try:
                                self._assert_relay()
                            except DynError:
                                if not (self.ro['v'] == 2
                                        and key == ('services', 'heads')
                                        and self.sink.pointer() is None
                                        and getattr(self, 'initial_sessions', None) is None
                                        and self._blackout_reentry_compares() is not None):
                                    raise
                        if key[1] in ("members", "heads") and key != ('members','members'):
                            self._assert_signer()
                    except T.Refuse as exc:
                        if (key == ('services', 'heads') and lead is not None
                                and exc.status in (D.REFUSED_AUTH, D.REFUSED_RECEIPT)
                                and (
                                    (self._heads_journal_resume_sealed() and self._own_session_gone_or_replaced())
                                    or self._own_term_advanced_ahead_of_head()
                                )):
                            # Sealed outage.heads_journal_resume only (without the key this clause re-raises
                            # and nothing else happens, as before). The heads leader's OWN authority proof is
                            # refused before any effect: its session rows are gone (REFUSED_AUTH) or were
                            # replaced under a new lease that the committed head does not cite
                            # (REFUSED_RECEIPT): a restarted relay resumed a session lease that ran out before
                            # its first renewal. Only a head makes it good again and only the holder of this
                            # lease publishes one: kept, the lease holds every relay's publication back until
                            # the committed head is past the staleness bound (33 s measured). It is released
                            # now; this relay campaigns again, through this same proof, once a head of another
                            # relay cites its new session. Only when THIS relay's session is the cause
                            # (_own_session_gone_or_replaced): the same two statuses from a witness relay's
                            # rows, a probe receipt or a policy edge keep the lease as before.
                            log.warning("HEADS_LEAD_RELEASED_OWN_AUTHORITY_REFUSED status=%s %s: the lease of "
                                        "services/heads is released at once", getattr(exc.status, "name", exc.status),
                                        str(exc)[:120])
                            stop_projection()
                            try:
                                self._retire_lead(key, election, lead)
                            finally:
                                lead = None
                                with self._lock:
                                    self.leaders.pop(key, None)
                        raise
                    except DynError as exc:
                        if (lead is not None and not lead.lost and exc.status == D.REFUSED_POLICY
                                and self._policy_transition_pending()):
                            # Keep the SAME original E generation while its
                            # authenticated policy copies/head converge. No
                            # ordinary effect runs. Retiring members here
                            # destroys the real R1 aggregator/relay lease even
                            # though its role and election are still live.
                            self._stop.wait(.5)
                            continue
                        if (lead is not None and not lead.lost and exc.status in (
                                D.REFUSED_POLICY,D.RETRY_UNAVAILABLE,D.HEAD_BELOW_FLOOR,
                                D.HEAD_STALE,D.REFUSED_PREDECESSOR)
                                and authority_pointer != self.sink.pointer()):
                            # The original failed cut can be superseded while
                            # the pending-policy proof is read. A now-coherent
                            # successor makes that proof return false; it does
                            # not make the old refusal current. Schedule a new
                            # iteration with ALL original role/source checks.
                            # No effect or new lease is authorized by this hint.
                            self._stop.wait(.5)
                            continue
                        if lead is not None:
                            log.warning('dyn retiring %s/%s after authority refusal: %s %s',
                                *key,exc.status.name,str(exc))
                            stop_projection()
                            self._retire_lead(key, election, lead)
                            lead = None
                            with self._lock:
                                self.leaders.pop(key, None)
                                if key == ("members", "members"):
                                    self.members_service = None
                                    self._heartbeat_queue.fail_pending(
                                        D.RETRY_NOT_LEADER
                                    )
                        raise
                    if key == ("services", "supervisor"):
                        self._supervisor_tick(election)
                        (wake or self._stop).wait(1)
                        continue
                    if lead is None or lead.lost:
                        if lead:
                            log.warning('dyn retiring %s/%s after original election lease loss',*key)
                            stop_projection()
                            self._retire_lead(key, election, lead)
                            with self._lock:
                                self.leaders.pop(key, None)
                                if key == ("members", "members"):
                                    self.members_service = None
                                    self._heartbeat_queue.fail_pending(
                                        D.RETRY_NOT_LEADER
                                    )
                        # [DECISION] A quorum read can defer an occupied campaign.
                        # No speculative lease is needed while a leader exists;
                        # T-55 still repeats every authority/absence compare.
                        current = getattr(election, "current", None)
                        if not acquisition_pending and current is not None and current()[0] is not None:
                            self._stop.wait(0.5)
                            continue
                        if key == ("members", "members"):
                            from .failover import campaign_turn
                            if not campaign_turn(self):
                                self._stop.wait(.025)
                                continue
                        if key == ("services", "heads"):
                            if time.monotonic() < getattr(self, "_heads_stand_back_until", 0.0):
                                # sealed outage.heads_leader_give_up_s only: this relay could not publish
                                # as the leader; another relay gets the lease first
                                self._stop.wait(0.5)
                                continue
                            if not self._wait_for_archive_cache_warm():
                                continue
                            # Symmetric anti-affinity with DataService: when running a dynamic fleet,
                            # defer acquiring ("services", "heads") briefly if this relay already leads
                            # any grants shard so another relay takes heads and avoids GIL contention.
                            if bool(self.ro.get("open_admission") or self.ro.get("learner_tier")):
                                comp_ds = getattr(self, "composition", None)
                                ds_list = []
                                if comp_ds is not None:
                                    ds0 = getattr(comp_ds, "data_service", None)
                                    if ds0 is not None:
                                        ds_list.append(ds0)
                                    for _ds in (getattr(comp_ds, "data_services", None) or {}).values():
                                        if _ds is not None and _ds is not ds0:
                                            ds_list.append(_ds)
                                holds_grant_lead = any(
                                    getattr(_ds, "lead", None) is not None and not _ds.lead.lost
                                    for _ds in ds_list
                                )
                                if holds_grant_lead:
                                    now_h = time.monotonic()
                                    if getattr(self, "_heads_grant_defer_since", None) is None:
                                        self._heads_grant_defer_since = now_h
                                    if now_h - self._heads_grant_defer_since < 3.0:
                                        self._stop.wait(0.25)
                                        continue
                                else:
                                    self._heads_grant_defer_since = None
                        if self._stop.is_set() or (getattr(self, "_draining", None) is not None and self._draining.is_set()):
                            break
                        election.expire()
                        acquisition_pending = True
                        out, lead = election.acquire(nonce=nonce)
                        acquisition_pending = out.status in (D.UNKNOWN_COMMIT, D.RETRY_UNAVAILABLE)
                        if not acquisition_pending:
                            nonce = os.urandom(16).hex()
                        if lead is None:
                            if out.status not in (D.REFUSED_STATE,):
                                log.warning(
                                    "dyn election %s/%s refused: %s %s",
                                    *key,
                                    out.status,
                                    out.detail,
                                )
                            self._stop.wait(0.5)
                            continue
                        if self._stop.is_set() or (getattr(self, "_draining", None) is not None and self._draining.is_set()):
                            with self.store.request_cancellation(None):
                                try:
                                    election.release(lead)
                                except Exception:
                                    lead.keeper.stop(revoke=True)
                            break
                        with self._lock:
                            self.leaders[key] = lead
                        if key == ("services", "heads"):
                            self._heads_refused_since = None     # a new lease: refusals are counted from here
                            if self._heads_journal_resume_sealed():
                                # the session this lease was won under (read by _own_session_gone_or_replaced)
                                self._heads_lead_session_lease = getattr(self._own_session_keeper(), "lease_id", None)
                        if initial is not None and self.sink.pointer() is None:
                            # The original acquired generation finishes the
                            # cold source operation before ordinary effects.
                            initial.step(key, lead)
                            continue
                        if key == ("members", "members"):
                            self.members_service = self._new_members_service(lead.guard)
                            self.composition.members_changed()
                            self._loss_scan_cursor = None
                            self.members_service.recover_pending()
                        if key[1] == "members-proj":
                            from .projection import RelayProjection

                            projection = RelayProjection(
                                self.store,
                                election.p,
                                binding=self.binding,
                                leader=lead.guard,
                                max_skew=self.ro["timing"]["max_skew"],
                                clock=self.clock,
                                replay_window=self.ro["replay_window_keys"],
                                authenticated_plan=self.plan,
                            )
                            projection._runtime_renewals = True
                    if key == ("members", "members"):
                        if self.members_service is None:
                            self.members_service = self._new_members_service(lead.guard)
                            self.composition.members_changed()
                            self.members_service.recover_pending()
                        members_idle = self._tick_members()
                    elif key[1] == "members-proj":
                        if projection is None:
                            from .projection import RelayProjection
                            projection = RelayProjection(self.store, election.p,
                                binding=self.binding, leader=lead.guard,
                                max_skew=self.ro['timing']['max_skew'], clock=self.clock,
                                replay_window=self.ro['replay_window_keys'], authenticated_plan=self.plan)
                            projection._runtime_renewals = True
                        self._project(projection)
                        projection_idle = projection._idle_tick
                    elif key == ("grants", "data"):
                        self._grants_tick(election.p, lead.guard)
                    elif key[1] == "source-proj":
                        self._poll_source_project(election.p, lead.guard)
                    elif key[1] == 'policy-proj':
                        from .policy_projection import project
                        out = project(self,election.p,lead.guard)
                        if not out.ok:raise DynError(out.status,out.detail)
                    elif key == ("services", "quorum"):
                        self._refresh_control_member_certs()
                        out = self.quorum.init_membership(lead.guard)
                        if not out.ok:
                            raise DynError(out.status)
                        self._rebind_voter_members(lead.guard)
                        self._sync_quorum_cert_renewals(lead.guard)
                    elif key == ("services", "heads"):
                        self._refresh_control_member_certs()
                        self._refresh_head_signer_orders()
                        self._publish(lead)
                    elif key == ("relays", "registry"):
                        self._refresh_control_member_certs()
                        self._refresh_head_signer_orders()
                        self._registry_leader_guard = lead.guard
                        self._poll_runtime_relay_membership(election.p, lead.guard)
                    self._archive_scopes(election.p, key[1], lead.guard)
                except (DynError, StoreError) as exc:
                    if key == ("services", "heads") and getattr(exc, "status", None) == D.SIZE_LIMIT:
                        # [DECISION] An oversized immutable export cannot become
                        # publishable by retrying it every 500ms. Bound retries
                        # at 5s, inside the ordinary 10s publication cadence.
                        self._head_refusal_due = time.monotonic() + 5
                    log.warning(
                        "dyn service %s/%s refused: %s %s",
                        *key,
                        getattr(exc, "status", D.RETRY_UNAVAILABLE),
                        str(exc),
                    )
                    if key == ("services", "heads") and lead is not None:
                        # Which check refused the leader's publication (a refusal names a status and a few
                        # words; the hold of unpublished engineering notes question 2 could not be told apart without
                        # the place).
                        import traceback as _tb
                        log.warning("dyn service services/heads refused at %s",
                                    [(f.filename.rsplit("/", 1)[-1], f.name, f.lineno)
                                     for f in _tb.extract_tb(exc.__traceback__)][-8:])
                    if key == ("services", "heads") and lead is not None and not lead.lost:
                        if self._heads_leader_gives_up(exc):
                            # A leader that cannot publish must not keep the lease (sealed
                            # outage.heads_leader_give_up_s; without the key nothing below runs).
                            try:
                                self._retire_lead(key, election, lead)
                            except Exception:
                                log.exception("dyn service %s/%s: giving up the lease failed", *key)
                            lead = None
                            with self._lock:
                                self.leaders.pop(key, None)
                except (StoreUnavailable, AmbiguousCommit) as exc:
                    self._service_store_trouble(key, exc)
                except Exception:
                    log.exception("dyn service %s/%s failed", *key)
                # [DECISION] Ready capped settlement continues after 25ms.
                # Idle/refused data retains its 500ms poll. Actual members
                # work returns to heartbeat priority before more revoke work.
                # A complete empty R1 heartbeat/loss/admission tick can yield
                # without flooding the same full trust cut every 25ms. Fresh
                # authenticated ingress still forces its original drain; the
                # next periodic tick repeats every live role/lease check.
                delay=(
                    0.025
                    if key[1] == "members"
                    or (key == ("grants", "data") and getattr(self, "_grants_ready", False))
                    else 0.5
                    if key[1] in ("heads", "data")
                    else 1
                )
                if key == ('members','members') and members_idle:delay=.5
                # The full role/source checks and the original projection
                # already ran. An unchanged watch/cohort/renewal cut did no
                # work; yield before repeating it and competing with live
                # numerical/FAA callers. Pending/due/unready/refused ticks
                # keep their original cadence, and EVERY next tick repeats
                # the same authority proof before any effect or archive.
                if projection_idle:delay=2
                # The supervisor acquires and releases its election within
                # each tick, including when T45 refuses the previous E1.
                if wake is not None and (key == ('services', 'supervisor') or (lead is not None and not lead.lost)):
                    wake.wait(delay)
                else:
                    self._stop.wait(delay)
        finally:
            stop_projection()
            if lead is not None:
                try:
                    self._retire_lead(key, election, lead)
                except Exception:
                    # Preserve the exact generation in _retiring_leaders. The
                    # main shutdown caller retries after cancelled workers exit.
                    log.warning("dyn %s/%s retirement requires another reap", *key, exc_info=True)
            with self._lock:
                self.leaders.pop(key, None)
                if key == ("members", "members"):
                    self.members_service = None
                    self._heartbeat_queue.fail_pending(D.RETRY_NOT_LEADER)
                    self.composition.members_changed()

    def _tick_members(self):
        service = self.members_service
        if self.renewal_selection.mode == "r1":
            service.tick()
            from mesh.control import open_admission as OA
            admission_changed = (
                False
                if OA.direct_open_join_enabled(self.ro)
                else service.members.admission_queue.reconcile()
            )
            if 'native_member_history' in self.ro:
                from mesh.control.native_owner_seal import poll
                poll(self, service.members)
            # R1 detects lost sessions inside tick(). The elected worker must
            # still import every original destination ACK and settle revokes.
            self._start_recovery(service, scan_losses=False)
            return service._idle_tick and admission_changed is False
        self._heartbeat_tick(wait=False)
        self._start_recovery(service)
        return False

    def _new_members_service(self, guard):
        if self.renewal_selection.mode == "s1":
            from .admission import RelayMembers, default_join_prep_slots
            members = RelayMembers(self.store, self.members_partition, binding=self.binding,
                leader=guard, timing=self.ro["timing"], replay_window=self.ro["replay_window_keys"],
                clock=self.clock, trace=getattr(self, "trace", None),
                join_prep_slots=default_join_prep_slots(self.ro))
            members.open_admission_hwm_path = self.open_admission_hwm_path
            members.head_log_head_provider = self.signed_head_open_admit_log_head
            return MembersService(members, verify_heartbeat=self.verify_heartbeat)
        from mesh.control.members_service import R1Members
        from mesh.control.services.admission_queue import DurableAdmissionQueue, CurrentAdmissionReader
        from mesh.identity.admission_policy import AdmissionSettings
        row, _ = self.store.get(self.members_partition.key("policy"))
        policy = self.renewal_selection.policy(row)
        record = self.sink.required_get(policy["rate_limits"])
        if record is None:
            raise DynError(D.RETRY_UNAVAILABLE, "authenticated admission policy bytes unavailable")
        settings = AdmissionSettings.from_policy(self.ro, policy, cbor.decode(record))
        members = R1Members(self.store, self.members_partition, binding=self.binding, leader=guard,
            timing=self.ro["timing"], replay_window=self.ro["replay_window_keys"], clock=self.clock,
            plan=self.plan, admission_settings=settings, admission_plan=self.plan)
        members.open_admission_hwm_path = self.open_admission_hwm_path
        members.head_log_head_provider = self.signed_head_open_admit_log_head
        from ops.fleet.artifacts.native_qualification import load_qualification_dir
        members.native_qualification = load_qualification_dir(self.config.run_dir, self.ro)
        queue = DurableAdmissionQueue(members, settings)
        members.admission_queue = queue
        queue.recover()
        bootstrap = (dict(bootstrap_policy=self.composition.owner_policy, fetch_blob=self.sink.required_get)
            if 'bootstrap_contributors_cid' in self.ro else {})
        if 'native_member_history' in self.ro:
            from mesh.control.native_member_history import NativeMemberHistory
            bootstrap['proven_source'] = NativeMemberHistory(self, members)
        members.admission_reader = CurrentAdmissionReader(members, **bootstrap)
        # All aggregators share the exact current membership election. A remote
        # batch still needs original-envelope AND authenticated-channel ingress.
        service = MembersService.r1(members, plan=self.plan, verify_heartbeat=self.verify_heartbeat,
            relay_peer_ids=tuple(self.relays), head_acceptor=self.acceptor, fetch=self.sink.required_get,
            partitions=tuple(S.Partition(self.binding["run_id"], e["domain"], e["partition"])
                             for e in self.plan.route_spec),
            relay_eligibility_reader=self.eligible_relays, admission_reader=members.admission_reader)
        self.admission_mount.bind_members(service)
        return service

    def log_relay_cache_sizes(self) -> str:
        """Emit a single parseable ``RELAY_CACHE_SIZES ...`` line for observability."""
        line = _cb.format_relay_cache_sizes(runtime=self)
        log.info("%s", line)
        return line

    def _budget_sample(self):
        now = time.monotonic()
        do_trim = False
        do_cache_log = False
        cache_log_interval = _cb.relay_cache_log_interval_s()
        with self._lock:
            if now - self._metrics_at < 1:
                return
            self._metrics_at = now
            last_trim = getattr(self, "_heap_trim_at", 0.0)
            if now - last_trim >= 60.0:
                self._heap_trim_at = now
                do_trim = True
            last_cache_log = getattr(self, "_cache_sizes_log_at", 0.0)
            if last_cache_log == 0.0 or (now - last_cache_log) >= cache_log_interval:
                self._cache_sizes_log_at = now
                do_cache_log = True
        counts = self.store.budget_sample()
        budget_log_interval = float(os.environ.get("MESH_RELAY_BUDGET_LOG_INTERVAL_S", "10.0") or "10.0")
        last_budget_log = getattr(self, "_budget_log_at", 0.0)
        if last_budget_log == 0.0 or budget_log_interval <= 0.0 or (now - last_budget_log) >= budget_log_interval:
            self._budget_log_at = now
            log.info(
                "control budget time_ms=%d txn=%d keepalive=%d",
                self.clock(),
                counts["txn"],
                counts["keepalive"],
            )
        if do_cache_log:
            try:
                self.log_relay_cache_sizes()
            except Exception as exc:
                log.warning("RELAY_CACHE_SIZES logging failed: %s", exc)
        if do_trim:
            # Release stale per-head state-page index entries and untrimmed glibc arenas
            # accumulated during bulk opening/state-page transfers on UMA hosts.
            page_index_cache = getattr(self, "_state_page_index_cache", None)
            page_index_lock = getattr(self, "_state_page_index_lock", None)
            if isinstance(page_index_cache, dict) and len(page_index_cache) > 2:
                try:
                    if page_index_lock is not None:
                        with page_index_lock:
                            page_index_cache.clear()
                    else:
                        page_index_cache.clear()
                except Exception:
                    pass
            try:
                from mesh.runtime.host_memory_reclaim import trim_process_heap
                trim_process_heap()
            except Exception:
                pass

    def diagnostic_state(self):
        # [DECISION] Observation must never wait behind runtime work or issue
        # control reads. A missing lock snapshot remains explicitly unavailable.
        if not self._lock.acquire(blocking=False):
            return {"available": False}
        try:
            pending = self._heartbeat_queue.pending
            return dict(
                available=True, stopping=self._stop.is_set(),
                heartbeat_pending=len(pending),
                heartbeat_oldest_ms=max(0, self.clock() - pending[0].received) if pending else 0,
                heartbeat_commits=len(self._heartbeat_commits),
                heartbeat_renewing=len(self._renewal_pids),
                last_heartbeat_accepted_ms=getattr(self, "_last_heartbeat_accepted_ms", None),
                composition=self.composition.diagnostic_state(),
                leaders={"/".join(key): dict(
                    term=lead.record["term"],
                    election_generation=lead.record["election_generation"],
                    lease_id=lead.record["lease_id"], lost=lead.lost,
                ) for key, lead in self.leaders.items()},
            )
        finally:
            self._lock.release()

    def _init_heartbeat_renewals(self):
        # [DECISION] One lazy coordinator per term drains at most four disjoint
        # renewal jobs concurrently; A2 retains nine-subject claims and its
        # shared transport/KeepAlive bound.
        # Reserve taken pids before commit; release accepted pids only when
        # their renewal attempt finishes, including a logged failure.
        self._heartbeat_commit_pool = None
        self._heartbeat_commits = set()
        self._renewal_pending = deque()
        self._renewal_pids = set()
        self._renewal_wake = threading.Event()
        self._renewal_thread = None
        self._renewal_exit = False

    def _enqueue_heartbeat_renewals(self, service, accepted):
        with self._lock:
            if self._renewal_exit or self._stop.is_set() or self.members_service is not service:
                self._renewal_pids.difference_update(accepted)
                return
            self._renewal_pending.append((service, accepted))
            if self._renewal_thread is None:
                self._renewal_thread = threading.Thread(
                    target=self._heartbeat_renewals, name="dyn-hb-renewal", daemon=True
                )
                try:
                    self._renewal_thread.start()
                except BaseException:
                    self._renewal_thread = None
                    self._renewal_pending.pop()
                    self._renewal_pids.difference_update(accepted)
                    raise
            self._renewal_wake.set()

    def _heartbeat_renewals(self):
        active = set()
        unstarted = set()
        try:
            with ThreadPoolExecutor(
                max_workers=4, thread_name_prefix="dyn-renewal"
            ) as pool:
                while True:
                    with self._lock:
                        while self._renewal_pending and len(active) < 4:
                            service, accepted = self._renewal_pending.popleft()
                            unstarted.update(accepted)
                            active.add(
                                pool.submit(
                                    self._renew_heartbeat_job, service, accepted
                                )
                            )
                            unstarted.difference_update(accepted)
                        if not active and not self._renewal_pending:
                            if self._renewal_exit:
                                return
                            self._renewal_wake.clear()
                    if active:
                        done, active = wait(
                            active, timeout=0.025, return_when=FIRST_COMPLETED
                        )
                        for job in done:
                            job.result()
                    else:
                        self._renewal_wake.wait()
        except Exception:
            log.exception("heartbeat renewal coordinator failed")
        finally:
            # The executor has joined started jobs, whose finally released pids.
            # [DECISION] Release unstarted reservations too; durable T-09 OK
            # survives, but failed scheduling cannot manufacture renewal authority.
            with self._lock:
                self._renewal_pids.difference_update(unstarted)
                self._renewal_thread = None
                if self._renewal_pending and not self._renewal_exit and not self._stop.is_set():
                    self._renewal_thread = threading.Thread(
                        target=self._heartbeat_renewals,
                        name="dyn-hb-renewal",
                        daemon=True,
                    )
                    try:
                        self._renewal_thread.start()
                    except Exception:
                        self._renewal_thread = None
                        for _, accepted in self._renewal_pending:
                            self._renewal_pids.difference_update(accepted)
                        self._renewal_pending.clear()
                        log.exception("heartbeat replacement coordinator failed")

    @traced("heartbeat.renew")
    def _renew_heartbeat_job(self, service, accepted):
        started = time.monotonic()
        try:
            claimed = service.members.claim_renewals(accepted)
            service.members.keepalive_claimed(claimed)
        except Exception:
            # A3/B3.5.4: preserve receipt-backed OK; a failed renewal never
            # synthesizes lease authority or KeepAlive credentials.
            log.exception("heartbeat renewal failed")
        finally:
            log.info(
                "heartbeat renewal size=%d elapsed_ms=%.1f",
                len(accepted),
                (time.monotonic() - started) * 1000,
            )
            with self._lock:
                self._renewal_pids.difference_update(accepted)

    def _join_heartbeat_commits(self):
        # A3-02: no runtime lock spans a worker join. Finish every started
        # T-09 before renewal shutdown, service replacement or election release.
        with self._lock:
            pool = self._heartbeat_commit_pool
            self._heartbeat_commit_pool = None
            jobs = list(self._heartbeat_commits)
        if pool is not None:
            pool.shutdown(wait=False)
            with self._lock:
                self._heartbeat_commit_pool = pool
            for thread in pool._threads:
                if thread.ident is not None:
                    self.store.cancel_requests(thread.ident)
            _, pending = wait(jobs, timeout=self.ro["limits"]["rpc_query_deadline_ms"] / 1000)
            if pending:
                raise DynError(D.RETRY_UNAVAILABLE, "heartbeat commits still stopping")
            with self._lock:
                self._heartbeat_commit_pool = None
        for job in jobs:
            exc = job.exception()
            if exc is not None:
                log.error("dyn heartbeat commit failed during drain", exc_info=(type(exc), exc, exc.__traceback__))
        with self._lock:
            self._heartbeat_commits.difference_update(jobs)

    def _join_heartbeat_renewals(self):
        errors = []
        try:
            self._join_heartbeat_commits()
        except Exception as exc:
            errors.append(exc)
        # Only leadership exits join this thread, after all commit workers have
        # joined and before releasing the election/starting a successor term.
        with self._lock:
            self._renewal_exit = True
            self._renewal_wake.set()
            worker = self._renewal_thread
        deadline = time.monotonic() + self.ro["limits"]["rpc_query_deadline_ms"] / 1000
        while worker is not None:
            from mesh.control.services import join_worker
            try:
                join_worker(worker, deadline=deadline)
            except Exception as exc:
                errors.append(exc)
                break
            with self._lock:
                worker = self._renewal_thread
        if errors:
            raise errors[0]
        with self._lock:
            self._renewal_thread = None
            self._renewal_exit = False
            self._renewal_wake.clear()
            for _, accepted in self._renewal_pending:
                self._renewal_pids.difference_update(accepted)
            self._renewal_pending.clear()

    @traced("heartbeat.commit")
    def _commit_heartbeat_batch(self, service, batch):
        accepted = []
        try:
            outcomes = service.members.heartbeat_batch(
                [w.report for w in batch],
                relay=self.node.peer_id,
                receipt_time={w.report["participant_id"]: w.received for w in batch},
            )
            if any(out.ok for out in outcomes.values()):
                self._last_heartbeat_accepted_ms = self.clock()
            counts = service.counters
            log.info(
                "heartbeat batch size=%d txn=%d claim=%d keepalive=%d",
                len(batch),
                counts["txn_heartbeat"],
                counts["txn_claim"],
                counts["keepalive_session"],
            )
            # Receipt-backed T-09 outcomes release this batch immediately.
            # Renewal claims still run only on the members leader after commit.
            for waiter in batch:
                waiter.outcome = outcomes[waiter.report["participant_id"]]
                waiter.ready.set()
            accepted = [pid for pid, out in outcomes.items() if out.status == D.OK]
            if accepted:
                self._enqueue_heartbeat_renewals(service, accepted)
        except (DynError, StoreError) as exc:
            for waiter in batch:
                if not waiter.ready.is_set():
                    waiter.outcome = T.Outcome(
                        getattr(exc, "status", D.RETRY_UNAVAILABLE)
                    )
                    waiter.ready.set()
            raise
        except BaseException:
            # A3: taken waiters must always finish, including unexpected
            # commit failures. Preserve any already published durable result.
            for waiter in batch:
                if not waiter.ready.is_set():
                    waiter.outcome = T.Outcome(D.RETRY_UNAVAILABLE)
                    waiter.ready.set()
            raise
        finally:
            with self._lock:
                self._renewal_pids.difference_update(
                    w.report["participant_id"]
                    for w in batch
                    if w.report["participant_id"] not in accepted
                )

    @traced("heartbeat.tick")
    def _heartbeat_tick(self, *, wait=True):
        if not wait:
            return self._schedule_heartbeat_commits()
        with self._lock:
            service = self.members_service
            batches, seen = [], set(self._renewal_pids)
            if service is not None:
                # [DECISION] At most four independent <=9-subject transactions
                # execute concurrently. Never overlap one participant across them.
                # Join all workers before this loop can retire its members term.
                for _ in range(4):
                    batch = self._heartbeat_queue.take(self.clock(), exclude=seen)
                    if not batch:
                        break
                    batches.append(batch)
                    seen.update(w.report["participant_id"] for w in batch)
                    self._renewal_pids.update(w.report["participant_id"] for w in batch)
        if service is None:
            return
        if len(batches) == 1:
            self._commit_heartbeat_batch(service, batches[0])
        elif batches:
            try:
                with ThreadPoolExecutor(
                    max_workers=4, thread_name_prefix="dyn-hb"
                ) as pool:
                    futures = [
                        pool.submit(self._commit_heartbeat_batch, service, batch)
                        for batch in batches
                    ]
                    for future in futures:
                        future.result()
            except BaseException:
                # Includes executor startup/submission failures: no taken report
                # may be left waiting. The executor has joined all started work.
                for batch in batches:
                    for waiter in batch:
                        if not waiter.ready.is_set():
                            with self._lock:
                                self._renewal_pids.discard(
                                    waiter.report["participant_id"]
                                )
                            waiter.outcome = T.Outcome(D.RETRY_UNAVAILABLE)
                            waiter.ready.set()
                raise
    def _schedule_heartbeat_commits(self):
        # [DECISION] Refill the existing four disjoint T-09 workers at each
        # unchanged 25ms poll. A slow sibling cannot park the next ready batch.
        with self._lock:
            done = {job for job in self._heartbeat_commits if job.done()}
            self._heartbeat_commits.difference_update(done)
        for job in done:
            job.result()  # Worker failures use the ordinary service error path.
        with self._lock:
            service = self.members_service
            if service is None:
                return
            seen = set(self._renewal_pids)
            for _ in range(4 - len(self._heartbeat_commits)):
                batch = self._heartbeat_queue.take(self.clock(), exclude=seen)
                if not batch:
                    break
                pids = {w.report["participant_id"] for w in batch}
                seen.update(pids)
                self._renewal_pids.update(pids)
                try:
                    if self._heartbeat_commit_pool is None:
                        self._heartbeat_commit_pool = ThreadPoolExecutor(max_workers=4, thread_name_prefix="dyn-hb")
                    self._heartbeat_commits.add(self._heartbeat_commit_pool.submit(
                        self._commit_heartbeat_batch, service, batch
                    ))
                except BaseException:
                    self._renewal_pids.difference_update(pids)
                    for waiter in batch:
                        waiter.outcome = T.Outcome(D.RETRY_UNAVAILABLE)
                        waiter.ready.set()
                    raise

    @traced("heartbeat.loss_scan")
    def _loss_scan_tick(self, service, *, empty):
        # [DECISION] At most nine sequential session reads per idle turn.
        # A full 100-subject page parks heartbeat commits behind its I/O.
        # Retain A2's revision-pinned cursor, loss checks and fencing effects.
        if not empty:
            return
        cursor = getattr(self, "_loss_scan_cursor", None)
        now = self.clock()
        if cursor is None and now - self._loss_scan_at < self.ro["timing"]["T_hb"]:
            return
        try:
            _, cursor = service.detect_session_loss_page(
                cursor, limit=min(9, self.ro["limits"]["max_txn_ops"])
            )
        except Exception:
            # Discard a failed/compacted cut explicitly; report the failure and
            # restart a fresh sweep after the normal interval.
            self._loss_scan_cursor = None
            self._loss_scan_at = now
            log.exception("dyn loss scan failed")
            return
        self._loss_scan_cursor = cursor
        if cursor is None:
            self._loss_scan_at = now

    @staticmethod
    def _supervisor_scope(scope):
        return scope in ("policy", "svc.supervisor", "admission.alarms") or scope.startswith(
            ("control.", "order.")
        )

    def _native_first_history(self, block, cid, *, trained=False):
        """Read E's immutable witness from the ownership home on any head publisher."""
        from mesh.runtime.native_first_history import key
        if trained:
            from mesh.runtime.native_trained_history import key
        home = S.Partition(self.ro['run_id'], 'ownership', '0')
        row, _ = self.store.get(home.key(key(block)))
        M.require(row is not None and row.lease == 0 and row.version == 1 and
            row.mod_revision == row.create_revision and ids.cid(row.value) == cid, D.REFUSED_RECEIPT)
        return row.value

    def _native_aggregation(self, partition, record):
        from mesh.runtime.native_aggregation_history import read
        return read(self.store, S.Partition(self.ro['run_id'], 'ownership', partition), record,
                    fetch=self._publication_blob)

    @contextlib.contextmanager
    def _v5_publish_pin_scope(self):
        """Pin v5 descriptors verified during the current publish/prewarm pass
        so later descriptors in the same publish never evict earlier ones.
        """
        pins = _V5_PUBLISH_PINS.get()
        if pins is not None:
            yield pins
            return
        new_pins: set[bytes] = set()
        token = _V5_PUBLISH_PINS.set(new_pins)
        try:
            yield new_pins
        finally:
            _V5_PUBLISH_PINS.reset(token)

    def _verify_v5_head_descriptor(self, descriptor):
        """Verify a large v=5 paged state descriptor against durable disk blobs off-GIL.

        Returns only the bounded index roots ``{index_cid: index_raw}`` so head
        publication avoids copying multi-GiB data pages into ``CIDStore`` (and
        re-staging them back into the same disk) while ``DynBlob.Get`` serves
        data pages directly from ``dyn_publication_blobs`` via ``_publication_blob``
        with per-read CID verification. Falls back to ``None`` for small states
        or sink-only tests where pages are not backed by a publication disk.
        """
        from mesh.runtime import fleet_native_pages as native_pages
        native_pages.descriptor(descriptor, self.ro)
        if descriptor['byte_length'] < native_pages.OFF_GIL_STATE_THRESHOLD_BYTES:
            return None
        disks = self.composition._unique_disks()
        if not disks:
            return None
        cache_key = ids.cid(S.BLOCK_STATE_PAGES_V5.encode(descriptor))
        active_pins = _V5_PUBLISH_PINS.get()
        if active_pins is not None:
            active_pins.add(cache_key)
        now_mono = time.monotonic()
        desc_budget = _cb.cache_budget_bytes("v5_descriptors")
        head_budget = _cb.cache_budget_bytes("v5_head_cache")
        cache_first = v5_desc_cache_first_enabled() and head_budget > 0
        if cache_first:
            index_cids = list(descriptor['page_cids'])
            for disk in disks:
                if not hasattr(disk, 'dyn_resolve_blob_paths'):
                    continue
                dlock = _cb.disk_v5_cache_lock(disk)
                with dlock:
                    head_cache = getattr(disk, '_verified_v5_head_cache', None)
                    fast_entry = head_cache.get(cache_key) if isinstance(head_cache, dict) else None
                if fast_entry is None:
                    continue
                cached_idx_fp, cached_roots, last_full_stat = fast_entry
                if (now_mono - last_full_stat) >= 300.0:
                    continue
                try:
                    idx_paths = disk.dyn_resolve_blob_paths(self.binding, index_cids)
                except DynError as exc:
                    if exc.status != D.REFUSED_PREDECESSOR:
                        raise
                    with dlock:
                        hc = getattr(disk, '_verified_v5_head_cache', None)
                        if isinstance(hc, dict):
                            hc.pop(cache_key, None)
                    continue
                idx_fp = tuple(
                    (cid, idx_paths[cid][0], idx_paths[cid][1], idx_paths[cid][2])
                    for cid in sorted(idx_paths)
                )
                if idx_fp == cached_idx_fp:
                    present = True
                    for _, path, _, nbytes in idx_fp:
                        try:
                            if os.path.getsize(path) != nbytes:
                                present = False
                                break
                        except OSError:
                            present = False
                            break
                    if present:
                        with dlock:
                            hc = getattr(disk, '_verified_v5_head_cache', None)
                            if isinstance(hc, _cb.ByteBoundedOrderedDict):
                                hc.touch(cache_key)
                        return dict(cached_roots)
                with dlock:
                    hc = getattr(disk, '_verified_v5_head_cache', None)
                    if isinstance(hc, dict):
                        hc.pop(cache_key, None)
                    legacy_cache = getattr(disk, '_verified_v5_descriptors', None)
                    if isinstance(legacy_cache, dict):
                        legacy_cache.pop(cache_key, None)
        index_roots = {}
        all_cids = []
        for index_cid in descriptor['page_cids']:
            raw = self._publication_blob(index_cid)
            if raw is None:
                return None
            if type(raw) is not bytes or ids.cid(raw) != index_cid:
                raise DynError(D.REFUSED_DIGEST, 'committed block-state-page index CID differs')
            page = S.BLOCK_STATE_PAGE_V5.decode(raw)
            if page.get('kind') != 'index' or not isinstance(page.get('data_cids'), list):
                raise DynError(D.REFUSED_BINDING, 'committed block-state-page index malformed')
            index_roots[index_cid] = raw
            all_cids.append(index_cid)
            all_cids.extend(page['data_cids'])
        blob_paths = None
        matched_disk = None
        for disk in disks:
            if not hasattr(disk, 'dyn_resolve_blob_paths'):
                continue
            try:
                blob_paths = disk.dyn_resolve_blob_paths(self.binding, all_cids)
                matched_disk = disk
                break
            except DynError as exc:
                if exc.status != D.REFUSED_PREDECESSOR:
                    raise
        if blob_paths is None:
            return None
        dlock = _cb.disk_v5_cache_lock(matched_disk)
        max_entries = _V5_DESC_CACHE_MAX_ENTRIES if cache_first else 32
        pin_count = len(active_pins) if active_pins is not None else 0
        # Ensure active publish descriptors never evict each other into multi-GiB re-hashing
        # when the cache is enabled (desc_budget > 0); compact digests are only ~384 B each.
        eff_desc_budget = (
            min(max(desc_budget, (pin_count + 1) * _cb.V5_DIGEST_ENTRY_BYTES), max(desc_budget, 2 << 20))
            if desc_budget > 0
            else 0
        )
        eff_desc_entries = max(max_entries, pin_count + 1) if desc_budget > 0 else max_entries
        fingerprint = tuple(
            (cid, blob_paths[cid][0], blob_paths[cid][1], blob_paths[cid][2])
            for cid in sorted(blob_paths)
        )
        fp_digest = _cb.v5_fingerprint_digest(fingerprint)
        index_fp = tuple(
            (cid, blob_paths[cid][0], blob_paths[cid][1], blob_paths[cid][2])
            for cid in sorted(descriptor['page_cids'])
            if cid in blob_paths
        )
        with dlock:
            cache = getattr(matched_disk, '_verified_v5_descriptors', None)
            if not isinstance(cache, _cb.ByteBoundedOrderedDict):
                migrated = _cb.ByteBoundedOrderedDict("v5_descriptors")
                if isinstance(cache, dict):
                    for k, v in cache.items():
                        if isinstance(v, tuple) and len(v) == 2 and isinstance(v[1], (int, float)):
                            raw_fp, ts_v = v
                            dig = raw_fp if isinstance(raw_fp, bytes) and len(raw_fp) == 32 else (
                                _cb.v5_fingerprint_digest(raw_fp) if isinstance(raw_fp, tuple) else None
                            )
                            if dig is not None:
                                migrated.put_sized(
                                    k,
                                    (dig, ts_v),
                                    _cb.V5_DIGEST_ENTRY_BYTES,
                                    max_bytes=eff_desc_budget,
                                    max_entries=eff_desc_entries,
                                )
                        elif isinstance(v, tuple):
                            migrated.put_sized(
                                k,
                                (_cb.v5_fingerprint_digest(v), now_mono),
                                _cb.V5_DIGEST_ENTRY_BYTES,
                                max_bytes=eff_desc_budget,
                                max_entries=eff_desc_entries,
                            )
                cache = matched_disk._verified_v5_descriptors = migrated
            if desc_budget <= 0 and len(cache) > 0:
                cache.clear()
            elif desc_budget > 0 and cache.bytes_used > eff_desc_budget:
                cache.trim_to(eff_desc_budget, max_entries=eff_desc_entries, keep_key=cache_key)
            cached_entry = cache.get(cache_key) if desc_budget > 0 else None
        cached_hit = False
        last_full_stat = 0.0
        if isinstance(cached_entry, tuple) and len(cached_entry) == 2 and isinstance(cached_entry[1], (int, float)):
            stored_fp, last_full_stat = cached_entry
            if isinstance(stored_fp, bytes) and len(stored_fp) == 32:
                cached_hit = (stored_fp == fp_digest)
            else:
                cached_hit = (stored_fp == fingerprint)
        if cached_hit:
            # Verify bounded index roots on every head; only re-stat all 6k+ data pages
            # every 300s so cold inode slabs (e.g. after drop_caches) never stall head publication.
            check_rows = (
                fingerprint
                if (now_mono - last_full_stat) >= 300.0
                else index_fp
            )
            present = True
            for _, path, _, nbytes in check_rows:
                try:
                    if os.path.getsize(path) != nbytes:
                        present = False
                        break
                except OSError:
                    present = False
                    break
            if present:
                new_ts = now_mono if check_rows is fingerprint else last_full_stat
                with dlock:
                    cache.touch(cache_key)
                    if check_rows is fingerprint:
                        cache.put_sized(
                            cache_key,
                            (fp_digest, new_ts),
                            _cb.V5_DIGEST_ENTRY_BYTES,
                            max_bytes=eff_desc_budget,
                            max_entries=eff_desc_entries,
                            pin_keys=active_pins,
                        )
                    if cache_first:
                        head_cache = getattr(matched_disk, '_verified_v5_head_cache', None)
                        if not isinstance(head_cache, _cb.ByteBoundedOrderedDict):
                            head_cache = matched_disk._verified_v5_head_cache = _cb.ByteBoundedOrderedDict("v5_head_cache")
                        roots_copy = dict(index_roots)
                        hc_bytes = (
                            _cb.estimate_v5_fingerprint_bytes(index_fp)
                            + sum(128 + len(k) + len(v) for k, v in roots_copy.items())
                            + 128
                        )
                        head_cache.put_sized(
                            cache_key,
                            (index_fp, roots_copy, new_ts),
                            hc_bytes,
                            max_bytes=head_budget,
                            max_entries=_V5_DESC_CACHE_MAX_ENTRIES,
                            pin_keys=active_pins,
                        )
                return index_roots
            with dlock:
                cache.pop(cache_key, None)
        native_pages.verify_staged_off_gil(
            descriptor, self.ro, blob_paths, cancel=self._stop,
        )
        with dlock:
            if desc_budget > 0:
                cache.put_sized(
                    cache_key,
                    (fp_digest, now_mono),
                    _cb.V5_DIGEST_ENTRY_BYTES,
                    max_bytes=eff_desc_budget,
                    max_entries=eff_desc_entries,
                    pin_keys=active_pins,
                )
            if cache_first:
                head_cache = getattr(matched_disk, '_verified_v5_head_cache', None)
                if not isinstance(head_cache, _cb.ByteBoundedOrderedDict):
                    head_cache = matched_disk._verified_v5_head_cache = _cb.ByteBoundedOrderedDict("v5_head_cache")
                roots_copy = dict(index_roots)
                hc_bytes = (
                    _cb.estimate_v5_fingerprint_bytes(index_fp)
                    + sum(128 + len(k) + len(v) for k, v in roots_copy.items())
                    + 128
                )
                head_cache.put_sized(
                    cache_key,
                    (index_fp, roots_copy, now_mono),
                    hc_bytes,
                    max_bytes=head_budget,
                    max_entries=_V5_DESC_CACHE_MAX_ENTRIES,
                    pin_keys=active_pins,
                )
            elif head_budget <= 0:
                head_cache = getattr(matched_disk, '_verified_v5_head_cache', None)
                if isinstance(head_cache, dict) and head_cache:
                    head_cache.clear()
        return index_roots

    def _prewarm_v5_head_descriptors(self):
        """Verify any uncached large v=5 descriptors before acquiring _head_lock.

        Holding _head_lock.priority() across multi-GiB off-GIL verification
        blocks heartbeats and current-cut reads on the head-leader relay.
        Pre-populating the disk's verified-descriptor cache outside _head_lock
        preserves identical full-byte verification while keeping _head_lock
        free for liveness RPCs.
        """
        if 'state_paging' not in self.ro or self._stop.is_set():
            return
        ownership_cache = self.caches.get('ownership')
        if ownership_cache is None:
            return
        try:
            rows = self._hint_rows(ownership_cache.p, 'head/')
        except Exception:
            return
        if not rows:
            return
        sig = tuple(sorted((r.key, r.mod_revision) for r in rows))
        if sig == getattr(self, '_last_prewarm_v5_sig', None):
            return
        import struct
        from mesh.runtime import fleet_state_pages as pages
        from mesh.runtime.backbone.dyn_handlers import publication as E
        all_ok = True
        with self._v5_publish_pin_scope():
            for row in rows:
                if self._stop.is_set():
                    return
                try:
                    head = S.EXPERT_HEAD.decode(row.value)
                    for cid in head.get('frame_cids', ()):
                        frame = self._publication_blob(cid)
                        if frame is None or len(frame) < 4:
                            all_ok = False
                            continue
                        size = struct.unpack('>I', frame[:4])[0]
                        payload = E._payload(frame[4 + size:])
                        descriptor = pages.describe(
                            payload['model'],
                            run_object=self.ro,
                            block=head['block'],
                            term=head['term'],
                            fold_seq=head['fold_seq'],
                        )
                        if descriptor is not None and descriptor.get('v') == 5:
                            self._verify_v5_head_descriptor(descriptor)
                except Exception:
                    # Never suppress real verification errors: _publish_once()
                    # will re-verify under the pinned export cut and raise cleanly.
                    all_ok = False
        if all_ok:
            self._last_prewarm_v5_sig = sig

    def _publication_blob(self, cid):
        """Producer lookup for CIDs already cited by the pinned source export.

        This never serves a client or grants read authority. A missing local
        durable copy prevents publication until the replica copy is available.
        """
        raw = self.sink.required_get(cid)
        if raw is not None:
            return raw
        for context in self.composition._contexts:
            disk = getattr(context, 'store', None)
            if disk is None:
                continue
            try:
                return disk.dyn_read_blob(self.binding, cid)
            except DynError as exc:
                if exc.status != D.REFUSED_PREDECESSOR:
                    raise
        # Content-addressed fallback for runtime relay certificates and updated
        # eligibility dependency vectors committed under relays/0/cert-blob/.
        if isinstance(cid, (bytes, bytearray)):
            cid_b = bytes(cid)
            try:
                relays_p = S.Partition(self.binding["run_id"], "relays")
                row, _ = self.store.get(relays_p.key("cert-blob/" + cid_b.hex()))
                if row is not None and row.value and ids.cid(row.value) == cid_b:
                    raw = bytes(row.value)
                    self.sink.put(cid_b, raw)
                    return raw
            except Exception:
                pass
        return None

    def _cpu_source_blob(self, cid):
        """Supply exact original member bytes to the CPU authority on any relay.

        Projection preparation stores these bytes only on its elected relay.
        A different elected CPU producer can obtain the ORIGINAL members row
        from quorum. The requested immutable CID must match byte for byte;
        this lookup grants no authority. CpuExecution/CpuOwnership still pin
        and validate their current local source, cursor, lease, policy/fences
        and the member digest/identity in the original effect transaction.
        """
        raw = self.sink.required_get(cid)
        if raw is not None:
            return raw
        subjects = list(self.ro.get('cpu_execution',{}).get('subjects',[]))
        init_owners = list((self.ro.get('native_initialization') or {}).get('owners',[]))
        pids = list(dict.fromkeys(
            [s['participant_id'] for s in subjects]
            + [o['participant_id'] for o in init_owners]
        ))
        if not pids:
            return None
        M.require(ids.is_cid(cid),D.REFUSED_BINDING)
        M.require(len(pids) <= S.native_max_nodes(self.ro),D.REFUSED_LIMIT)
        keys = [self.members_partition.key(S.rest('part',pid)) for pid in pids]
        deadline = time.monotonic()+self.ro['limits']['rpc_query_deadline_ms']/1000
        with self.store.request_deadline(deadline):
            rows,_ = self.store.get_many(keys)
        for row in rows.values():
            if row is not None and ids.cid(row.value) == cid:
                M.PARTICIPANT_RECORD.decode(row.value)
                self.sink.put(cid,row.value)
                return row.value
        return None

    def _closure_blob(self, cid):
        try:
            return self.sink.get(cid)
        except DynError as exc:
            if exc.status != D.REFUSED_DIGEST:
                raise
            return None  # CIDStore alarmed; publication can restore verified bytes.

    def _supervisor_tick(self, election):
        # C-RC2-13/16: inspect without E(supervisor); external CLI writers own
        # their own lease. Only repair/retention work opens an acquired window.
        row, _ = self.store.get(self.services_partition.key("policy"))
        if row is None:
            raise DynError(D.RETRY_UNAVAILABLE, "committed policy unavailable")
        policy = S.POLICY_COPIES.decode(row.value)
        controls_cid = controls.controls_cid(self.store, self.binding["run_id"])
        orders_cid = controls.orders_cid(self.store, self.binding["run_id"])
        indexes, _ = self.store.range_prefix(
            self.services_partition.key("replay/index/")
        )
        archive_due = any(
            self._supervisor_scope(index["scope"])
            and index["occupancy"]
            >= self.ro["replay_window_keys"] // replay.ARCHIVE_THRESHOLD
            for index in (S.REPLAY_INDEX.decode(row.value) for row in indexes)
        )
        if (
            policy["controls_cid"] == controls_cid
            and policy["orders_cid"] == orders_cid
            and not archive_due
            and not self.composition.opening_pending(policy)
            and not self.composition.rollout_delivery_pending()
            and not self.admission_mount.pending()
            and not self.cpu_drain_operator.pending(require_accepted=True)
            and getattr(self, "_supervisor_nonce", None) is None
        ):
            leader, _ = self.store.get(self.services_partition.key(election.svc_suffix))
            if leader is None:
                floor, _ = self.store.get(self.services_partition.key(election.floor_suffix))
                # Absence/TERMINAL is only a scheduling hint that expiry has
                # no work. A later iteration observes any new OPEN generation.
                # An actual expiry still checks fresh role and original CAS.
                if floor is not None and S.ELECTION_FLOOR.decode(floor.value)['state']=='OPEN':
                    self._assert_relay()
                    out = election.expire()
                    if out.status not in (D.OK, D.REFUSED_STATE):
                        raise DynError(out.status, out.detail)
            return
        self._assert_relay()
        election.expire()
        nonce = getattr(self, "_supervisor_nonce", None) or os.urandom(16).hex()
        self._supervisor_nonce = nonce
        out, lead = election.acquire(nonce=nonce)
        if out.status not in (D.UNKNOWN_COMMIT, D.RETRY_UNAVAILABLE):
            self._supervisor_nonce = None
        if lead is None:
            if out.status != D.REFUSED_STATE:
                raise DynError(out.status, out.detail)
            return
        try:
            self.cpu_drain_operator.execute(lead.guard)
            orders_cid = controls.orders_cid(self.store, self.binding['run_id'])
            # The existing v1 helper is deliberately strict. Opt into v2 only
            # here, using the same supervisor lease and catalog/CAS writer.
            if policy["controls_cid"] != controls_cid or policy["orders_cid"] != orders_cid:
                refresh = controls.refresh_policy if self.ro["v"] == 2 else controls.refresh_if_stale
                out = refresh(self.store, self.binding["run_id"], lead.guard, self.binding,
                    live_window=self.ro["replay_window_keys"],
                    **({"supported_versions": (2,), "signer": self.control_seed} if self.ro["v"] == 2 else {}))
                if not out.ok:
                    raise DynError(out.status, out.detail)
            self._archive_scopes(election.p, "supervisor", lead.guard)
            self.composition.opening_tick(lead.guard)
            self.composition.deliver_rollout(lead.guard)
            self.admission_mount.flush(lead.guard)
        finally:
            try:
                out = election.release(lead)
            except (DynError, StoreError):
                lead.keeper.stop(revoke=True)
                raise
            if not out.ok:
                lead.keeper.stop(revoke=True)
                raise DynError(out.status, out.detail)

    def _workflow_pages(self, partition, suffix, cursor_name):
        # [DECISION] At most two max_txn_ops-sized reads per workflow tick.
        # Cursors advance over visited history; callers budget outstanding work.
        prefix = partition.key(suffix)
        for _ in range(2):
            cursor = getattr(self, cursor_name, "")
            inclusive = getattr(self, cursor_name + "_inclusive", False)
            setattr(self, cursor_name + "_inclusive", False)
            rows, _, more, _ = self.store.range(
                cursor
                if cursor and inclusive
                else cursor + "\x00"
                if cursor
                else prefix,
                prefix_end(prefix.encode()),
                limit=min(100, self.ro["limits"]["max_txn_ops"]),
            )
            if not rows:
                setattr(self, cursor_name, "")
                if cursor:
                    continue
                break
            yield rows
            setattr(self, cursor_name, rows[-1].key)
            if not more:
                setattr(self, cursor_name, "")
                break

    def _grants_tick(self, partition, guard):
        from .grants import EmptyGrants

        producer = EmptyGrants(self.store, partition, self.binding, guard, self.ro)
        # [DECISION] Eight outstanding fences per tick. Completed settlement is
        # only a scheduling skip; T-31 retains all authoritative compares.
        outstanding = 0
        self._grants_ready = False
        # [DECISION] Retry the oldest unproved refusal next tick, while allowing
        # later fences their share of the eight-attempt budget.
        oldest = None
        try:
            for rows in self._workflow_pages(partition, "fence/", "_grants_cursor"):
                fences = [M.FENCE_RECORD.decode(row.value) for row in rows]
                proofs = T.read(
                    self.store,
                    partition,
                    ["abandon-complete/" + fence["revoke_id"] for fence in fences],
                )
                for row, fence in zip(rows, fences):
                    self._grants_cursor = row.key
                    if proofs.get("abandon-complete/" + fence["revoke_id"]) is not None:
                        continue
                    outstanding += 1
                    out = producer.settle(
                        fence["participant_id"],
                        fence["incarnation"],
                        fence["revoke_id"],
                    )
                    if not out.ok:
                        if (
                            self.store.get(
                                partition.key("abandon-complete/" + fence["revoke_id"])
                            )[0]
                            is None
                            and oldest is None
                        ):
                            oldest = row.key
                        log.warning(
                            "dyn S1 grants settlement refused: %s %s",
                            out.status,
                            out.detail,
                        )
                    if outstanding == 8:
                        # [DECISION] Successful bounded T-31 work resumes after
                        # the normal 25ms loop yield; missing/refused work retains
                        # the 500ms poll. All authority and proof compares remain.
                        self._grants_ready = oldest is None
                        return
        finally:
            if oldest is not None:
                self._grants_cursor = oldest
                self._grants_cursor_inclusive = True

    def _start_recovery(self, service, *, scan_losses=True):
        # [DECISION] T-05/T-06 has one coordinator per members term. Its bounded
        # worker pool keeps every 100ms pending-heartbeat check; the members
        # loop can now drain those heartbeats while a slow batch is joined.
        # Never overlap coordinators or let one survive election release.
        with self._lock:
            if (
                self._stop.is_set()
                or service is None
                or getattr(self, "_recovery_thread", None) is not None
            ):
                return
            self._recovery_stop = threading.Event()

            def recover_loop():
                while not self._stop.is_set() and not self._recovery_stop.is_set():
                    with self._lock:
                        if self.members_service is not service:
                            return
                    if time.monotonic() >= getattr(self, "_supersession_due", 0):
                        try:
                            self._supersession_tick()
                        except Exception:
                            self._supersession_due = time.monotonic() + 0.5
                            log.exception("dyn supersession coordinator failed")
                        if 'cpu_ownership' in self.ro:
                            from mesh.runtime.cpu_departure import release_imported_capacity
                            try:
                                release_imported_capacity(self, service.members)
                            except Exception:
                                log.exception("dyn elected capacity release failed")
                    # [DECISION] Loss-scan I/O shares the already joined
                    # recovery coordinator, never the heartbeat commit thread.
                    # Keep the pending-heartbeat yield before every bounded page.
                    with self._lock:
                        empty = not self._heartbeat_queue.pending
                        current = self.members_service is service
                    if scan_losses and current and not self._stop.is_set() and not self._recovery_stop.is_set():
                        self._loss_scan_tick(service, empty=empty)
                    self._recovery_stop.wait(0.025)

            def recover():
                with self.store.request_cancellation(self._recovery_stop):
                    recover_loop()

            self._recovery_thread = threading.Thread(
                target=recover, name="dyn-members-recovery", daemon=True
            )
            try:
                self._recovery_thread.start()
            except BaseException:
                self._recovery_thread = None
                raise

    def _join_recovery(self):
        with self._lock:
            worker = getattr(self, "_recovery_thread", None)
            if worker is None:
                return
            self._recovery_stop.set()
        if worker.ident is not None:
            self.store.cancel_requests(worker.ident)
        from mesh.control.services import join_worker
        join_worker(worker, deadline=time.monotonic() + self.ro["limits"]["rpc_query_deadline_ms"] / 1000)
        with self._lock:
            if self._recovery_thread is worker:
                self._recovery_thread = None

    @traced("recovery")
    def _supersession_tick(self):
        """T-05/T-06: resume durable revokes; return whether a scan ran."""
        with self._lock:
            service = self.members_service
        if service is None:
            return False
        members = service.members
        # [DECISION] Arm once for an ordinary scan, rather than adding another
        # 500ms after its work. Refusals retain their own full retry backoff.
        self._supersession_due = time.monotonic() + 0.5
        # [DECISION] COMPLETE history always advances inside the two-page cap.
        # Start the 100ms budget at the first actionable revoke, and yield before
        # consuming a later actionable row. Slow history reads cannot starve it.
        started = None
        # [DECISION] Measured revoke transaction p95 is 25-50ms. Thirty-two
        # scheduling slots amortize the serial probe and worker startup;
        # they do not enlarge any transaction. Every additional revoke still
        # yields to pending heartbeats after 100ms, including queued workers.
        work_cap = min(32, self.ro["limits"]["max_txn_ops"])
        outstanding = 0
        refused = False
        # [DECISION] Retain the oldest retry separately from the forward scan.
        # Rewinding the two-page scan to it made later subjects unreachable
        # while that subject's proof was missing. One quorum point read retries
        # it first; the bounded sweep still advances over attempted rows.
        retry_key = getattr(self, "_supersession_retry", None)
        retry_row = self.store.get(retry_key)[0] if retry_key else None
        if (
            retry_row is not None
            and M.SUPERSESSION_RECORD.decode(retry_row.value)["stage"] == "COMPLETE"
        ):
            retry_row = None
        active_retry = retry_row.key if retry_row is not None else None
        oldest = active_retry

        def pages():
            priority = retry_row
            for rows in self._workflow_pages(
                self.members_partition, "revoke/", "_supersession_scan_cursor"
            ):
                forward = [row for row in rows if row.key != active_retry]
                yield ([priority] if priority is not None else []) + forward
                priority = None
            if priority is not None:
                yield [priority]

        try:
            for rows in pages():
                index = 0
                while index < len(rows):
                    row = rows[index]
                    rev = M.SUPERSESSION_RECORD.decode(row.value)
                    if rev["stage"] == "COMPLETE":
                        self._supersession_cursor = row.key
                        if row.key != active_retry:
                            self._supersession_scan_cursor = row.key
                        index += 1
                        continue
                    if outstanding == work_cap:
                        if not refused:
                            # [DECISION] Ready work resumes on the next members
                            # iteration, which commits heartbeats first. Retain
                            # the bounded slot cap and the 100ms priority yield.
                            self._supersession_due = time.monotonic()
                        return True
                    with self._lock:
                        pending = bool(self._heartbeat_queue.pending)
                    if (
                        started is not None
                        and time.monotonic() - started >= 0.1
                        and pending
                    ):
                        if not refused:
                            self._supersession_due = time.monotonic()
                        return True
                    first = started is None
                    if first:
                        started = time.monotonic()
                        self._supersession_due = started + 0.5
                    batch = [(row, rev)]
                    # [DECISION] Pending heartbeats still get the same 100ms
                    # check before every additional worker action. Keep the
                    # bounded disjoint batch: serializing it under backlog
                    # stalls restart recovery without shortening that budget.
                    next_index = index + 1
                    while (
                        next_index < len(rows) and len(batch) < work_cap - outstanding
                    ):
                        candidate = rows[next_index]
                        value = M.SUPERSESSION_RECORD.decode(candidate.value)
                        # COMPLETE gaps do not consume ready slots or split a
                        # disjoint batch into serial one-subject transactions.
                        if value["stage"] == "COMPLETE":
                            next_index += 1
                            continue
                        if any(
                            previous["participant_id"] == value["participant_id"]
                            for _, previous in batch
                        ):
                            break
                        batch.append((candidate, value))
                        next_index += 1
                    if len(batch) == 1:
                        try:
                            results = [self._resume_revoke(members, rev)]
                        except DynError as exc:
                            results = [exc]
                    else:
                        results = self._resume_revoke_batch(
                            members, batch, started, first=first
                        )
                    yielded = False
                    for (row, rev), ready in zip(batch, results):
                        if ready is self._REVOKE_YIELD:
                            yielded = True
                            continue
                        if row.key == active_retry:
                            oldest = None
                        if isinstance(ready, DynError):
                            refused = True
                            self._supersession_due = time.monotonic() + 0.5
                            log.warning(
                                "dyn revoke %s refused: %s %s",
                                rev["revoke_id"],
                                ready.status.name,
                                ready,
                            )
                            if ready.status in (
                                D.RETRY_UNAVAILABLE,
                                D.RETRY_NOT_LEADER,
                                D.UNKNOWN_COMMIT,
                            ):
                                if oldest is None and not yielded:
                                    oldest = row.key
                                if row.key != active_retry and not yielded:
                                    self._supersession_scan_cursor = row.key
                                outstanding += 1
                                continue
                        elif ready is False:
                            if oldest is None and not yielded:
                                oldest = row.key
                            if row.key != active_retry and not yielded:
                                self._supersession_scan_cursor = row.key
                            continue
                        if not refused:
                            # [DECISION] Ready progress can resume on a 250ms
                            # phase; keep the work cap and refusal backoff.
                            self._supersession_due = min(
                                self._supersession_due, started + 0.25
                            )
                        if not yielded:
                            self._supersession_cursor = row.key
                            if row.key != active_retry:
                                self._supersession_scan_cursor = row.key
                        outstanding += 1
                    if yielded:
                        if not refused:
                            self._supersession_due = time.monotonic()
                        return True
                    # Every pending row in this span ran. Advancing over its
                    # terminal history is safe; a worker yield above retains
                    # the previous frontier and re-reads the unstarted rows.
                    scanned = [
                        item
                        for item in rows[index:next_index]
                        if item.key != active_retry
                    ]
                    if scanned:
                        self._supersession_scan_cursor = scanned[-1].key
                        self._supersession_cursor = scanned[-1].key
                    index = next_index
        finally:
            self._supersession_retry = oldest
            if oldest is not None:
                self._supersession_cursor = oldest
                self._supersession_cursor_inclusive = True
        return True

    def _resume_revoke_batch(self, members, batch, started, *, first=False):
        # [DECISION] Measured ready revokes take ~200ms each; quiet scans use
        # eight disjoint-subject workers, at most the
        # tick's remaining bounded work slots. Apply outcomes in key order. Check
        # heartbeat fairness before each worker starts an additional revoke.
        def resume(index, rev):
            # [DECISION] The first actionable row was always guaranteed before
            # a priority yield (including slow history reads). Run that same
            # guaranteed action alongside the guarded workers, rather than
            # serializing a full revoke before launching the quiet batch.
            if not (first and index == 0):
                with self._lock:
                    if self._heartbeat_queue.pending and time.monotonic() - started >= 0.1:
                        return self._REVOKE_YIELD  # Keep the prior cursor on yield.
            return self._resume_revoke(scoped, rev)

        # [DECISION] A shallow members view shares its election, callbacks,
        # counters and locks, but only these revoke workers use the grouped
        # store. Each original effect still builds/checks/resolves its own txn.
        scoped = copy.copy(members)
        scoped._revoke_proof_hints = self._revoke_proof_hints(members, batch)
        with _RevokeTransactions(self.store, self.members_partition,
                                 self.ro["limits"]["max_txn_ops"]) as grouped:
            scoped.store = grouped
            with ThreadPoolExecutor(max_workers=8, thread_name_prefix="dyn-revoke") as pool:
                jobs = [pool.submit(resume, index, rev) for index, (_, rev) in enumerate(batch)]
                results = []
                for job in jobs:
                    try:
                        results.append(job.result())
                    except DynError as exc:
                        results.append(exc)
            members.last_op_count = scoped.last_op_count
            return results

    def _revoke_proof_hints(self, members, batch):
        # [DECISION] One bounded quorum read per key chunk gates missing-proof
        # work for the batch. These hints can only return not-ready. A present
        # hint still takes every original T-05 read, proof verification and CAS.
        # Per-worker absent-proof probes otherwise serialize recovery behind
        # thousands of read transactions while ready subjects wait for a sweep.
        keys = []
        required = {}
        for _, rev in batch:
            rid = rev["revoke_id"]
            destinations = []
            for dest in members.destinations:
                partition = S.Partition(self.binding["run_id"], *dest.split("/"))
                imported = self.members_partition.key(
                    S.rest("revoke-ack", rid, dest.replace("/", "_"))
                )
                source = [partition.key(S.rest("revoke-ack", rid))]
                if partition.domain == "grants":
                    source.append(partition.key("abandon-complete/" + rid))
                destinations.append((imported, source))
                keys.extend([imported, *source])
            required[rid] = destinations
        rows = {}
        cap = self.ro["limits"]["max_txn_ops"]
        for start in range(0, len(keys), cap):
            rows.update(self.store.get_many(keys[start:start + cap])[0])
        return {
            rid: all(
                rows[imported] is not None
                or all(rows[key] is not None for key in source)
                for imported, source in destinations
            )
            for rid, destinations in required.items()
        }

    def _resume_revoke(self, members, rev):
        rid, pid = rev["revoke_id"], rev["participant_id"]
        if not getattr(members, "_revoke_proof_hints", {}).get(rid, True):
            return False
        store = members.store
        # [DECISION] Batch scheduling reads at one committed cut; T-05/T-06
        # still re-read and compare every authoritative row when importing.
        ack_suffixes = {
            dest: S.rest("revoke-ack", rid, dest.replace("/", "_"))
            for dest in members.destinations
        }
        imported_rows = T.read(
            store, self.members_partition, ack_suffixes.values()
        )
        destinations = {
            dest: S.Partition(self.binding["run_id"], *dest.split("/"))
            for dest in members.destinations
            if imported_rows.get(ack_suffixes[dest]) is None
        }
        source_keys = []
        for p in destinations.values():
            source_keys.append(p.key(S.rest("revoke-ack", rid)))
            if p.domain == "grants":
                source_keys.append(p.key("abandon-complete/" + rid))
        source_rows = store.get_many(source_keys)[0] if source_keys else {}
        # [DECISION] Missing evidence gates the whole revoke before any T-05
        # import, so not-ready scans cannot spend unbudgeted write capacity.
        if any(
            source_rows[p.key(S.rest("revoke-ack", rid))] is None
            or (
                p.domain == "grants"
                and source_rows[p.key("abandon-complete/" + rid)] is None
            )
            for p in destinations.values()
        ):
            return False
        for dest in members.destinations:
            imported = imported_rows.get(ack_suffixes[dest])
            if imported is not None:
                continue
            p = destinations[dest]
            domain = p.domain
            row = source_rows[p.key(S.rest("revoke-ack", rid))]
            ack = dict(
                M.PROJECTION_ACK.decode(row.value),
                destination_revision=row.mod_revision,
            )
            proof = None
            if domain == "grants":
                proof = source_rows[p.key("abandon-complete/" + rid)]
                try:
                    settlement = cbor.decode(proof.value)
                except cbor.CanonicalError as exc:
                    raise DynError(
                        D.REFUSED_RECEIPT, "invalid grants settlement"
                    ) from exc
                if not (
                    isinstance(settlement, dict)
                    and set(settlement)
                    == {
                        "v",
                        "revoke_id",
                        "participant_id",
                        "incarnation",
                        "fence_id",
                        "outstanding",
                        "abandon_receipt_digest",
                        "settled_ranges_cid",
                        "cursor",
                        "term",
                    }
                    and type(settlement.get("v")) is int
                    and settlement["v"] == 1
                    and settlement.get("revoke_id") == rid
                    and settlement.get("fence_id") == rid
                    and settlement.get("participant_id") == pid
                    and type(settlement.get("incarnation")) is int
                    and settlement["incarnation"] == rev["old_inc"]
                    and type(settlement.get("outstanding")) is int
                    and settlement["outstanding"] == 0
                    and type(settlement.get("cursor")) is int
                    and 0 <= settlement["cursor"] < (1 << 64)
                    and type(settlement.get("term")) is int
                    and 0 < settlement["term"] < (1 << 64)
                    and ids.is_cid(settlement.get("settled_ranges_cid"))
                    and isinstance(settlement.get("abandon_receipt_digest"), bytes)
                    and len(settlement["abandon_receipt_digest"]) == 32
                ):
                    raise DynError(D.REFUSED_RECEIPT, "invalid grants settlement")
                ack.update(
                    abandon_complete=True,
                    outstanding=0,
                    abandon_receipt_digest=settlement["abandon_receipt_digest"],
                )

            def verify(value):
                # T-05 authenticates committed destination evidence, never hints.
                keys = [row.key, p.key("lineage")]
                if proof is not None:
                    keys.append(proof.key)
                committed, _ = store.get_many(keys)
                current, lineage = committed[row.key], committed[p.key("lineage")]
                if not (
                    value == ack
                    and current is not None
                    and current.value == row.value
                    and current.mod_revision == row.mod_revision
                    and lineage is not None
                    and S.LINEAGE_BINDING.decode(lineage.value) == self.binding
                ):
                    return False
                if proof is not None:
                    current_proof = committed[proof.key]
                    return (
                        current_proof is not None
                        and current_proof.value == proof.value
                        and current_proof.mod_revision == proof.mod_revision
                    )
                return True

            out = members.import_ack(ack, verify=verify)
            if not out.ok:
                raise DynError(out.status, out.detail)
        current, _ = store.get(self.members_partition.key("revoke/" + rid))
        state = M.SUPERSESSION_RECORD.decode(current.value)
        if state["ack_count"] != state["destination_count"]:
            return False
        kwargs = {}
        if "new_inc" in state:
            row, _ = store.get(self.members_partition.key("join-pending/" + rid))
            if row is None:
                raise DynError(D.REFUSED_RECEIPT)
            admitted = M.PENDING_JOIN.decode(row.value)
            request = cbor.decode(admitted["request"])
            admission = JoinAdmission(
                pid,
                request["node_pubkey"],
                admitted["token_id"],
                admitted["capacity_class"],
                request["launch_generation"],
                M.digest(request["launch_nonce"]),
                request["expected_participant_floor"],
                request["protocol_version"],
                request["package_digest"],
            )
            kwargs = dict(
                reply_signer=self._join_signer(admission, admitted["expires_unix_ms"]),
                head_cid=self.current_head().head_cid,
            )
        out = members.finish(rid, **kwargs)
        if not out.ok:
            raise DynError(out.status, out.detail)
        return True

    def _member_projection_reader(self):
        """The original current R1 source authority, including observer relays."""
        M.require(self.renewal_selection.mode == 'r1',D.REFUSED_POLICY)
        service = self.members_service
        if service is None:
            from mesh.control.members_service import R1ProjectionReader
            service = getattr(self, '_r1_projection_reader', None)
            if service is None:
                service = R1ProjectionReader(self.store, self.members_partition, plan=self.plan,
                    clock=self.clock, read_blob=self.sink.required_get, verify_heartbeat=self.verify_heartbeat,
                    relay_peer_ids=tuple(self.relays), head_acceptor=self.acceptor, fetch=self.sink.required_get,
                    partitions=tuple(S.Partition(self.binding['run_id'], e['domain'], e['partition'])
                                     for e in self.plan.route_spec), relay_eligibility_reader=self.eligible_relays)
                self._r1_projection_reader = service
        return service

    @traced("projection")
    def _project(self, projection):
        if self.renewal_selection.mode == "r1":
            self._member_projection_reader().mount_projection(projection)
        if getattr(projection,'_runtime_renewals',False) and projection.renewals is None:
            # Per-cohort maintenance cannot wait for an entire producer sweep.
            # Attach only after the genuine R1 source reader is mounted, and
            # retire this exact worker with its existing members-proj election.
            P.CohortRenewals(projection).start()
        # [DECISION] At most two fresh attempts on a raced predecessor. Never
        # retain a failed scheduling token or weaken A2's source compares.
        scoped = copy.copy(projection)
        scoped._idle_tick = False
        try:
            # [DECISION] Reuse the guarded disjoint-effect composer for T-58 /
            # T-08. Every original predicate and receipt remains in the parent;
            # write/guard dependencies and the sealed budgets still split it.
            with _ProjectionTransactions(
                projection.store, projection.p, self.ro["limits"]["max_txn_ops"]
            ) as grouped:
                scoped.store = grouped
                for attempt in range(2):
                    try:
                        return self._project_fresh(scoped)
                    except DynError as exc:
                        self._projection_tokens.pop(projection.p.label, None)
                        if exc.status != D.REFUSED_PREDECESSOR or attempt:
                            raise
        finally:
            projection.last_op_count = scoped.last_op_count
            projection._idle_tick = scoped._idle_tick

    @staticmethod
    def _auth_cohort_max_subjects(live_count: int) -> int:
        """Bound auth-cohort size to prevent crash fate-sharing on small fleets.

        Multi-subject cohorts share one 23s etcd lease (shorter than 30s session
        eviction), so one ungracefully exited peer stalls cohort freshness and
        expires healthy siblings' AuthKeys ~18s later. Small fleets (<=32 live
        learners) stay well within the etcd keepalive budget with singleton
        cohorts (1), while larger fleets batch up to 6 and fall back to
        singletons if a batch fails. Override with MESH_AUTH_COHORT_MAX_SUBJECTS.
        """
        raw = os.environ.get("MESH_AUTH_COHORT_MAX_SUBJECTS", "").strip()
        if raw:
            try:
                return max(1, min(6, int(raw)))
            except ValueError:
                pass
        return 1 if live_count <= 32 else 6

    def _project_light_fences(self, projection):
        """Under light_heads, skip live auth-cohort leases but still project fenced
        members (import_member + revoke -> <domain>/fence/<pid>/<inc>) so DataService
        can settle and reclaim crashed learners' corpus grants and members can finish
        revocation ACKs."""
        members_cache = self.caches["members"]
        if members_cache.ready.is_set():
            _, hints = members_cache.snapshot()
            token = tuple(
                sorted(
                    (k, r.mod_revision)
                    for k, r in hints.items()
                    if self.members_partition.suffix_of(k).startswith("fence/")
                )
            )
            if self._projection_tokens.get(projection.p.label) == token:
                projection._idle_tick = True
                return
        else:
            token = None

        fenced_pids: set[str] = set()
        for row in self._hint_rows(self.members_partition, "part/"):
            member = M.PARTICIPANT_RECORD.decode(row.value)
            if member.get("status") != "live":
                fenced_pids.add(member["participant_id"])
        for row in self._hint_rows(self.members_partition, "fence/"):
            fence = M.FENCE_RECORD.decode(row.value)
            fenced_pids.add(fence["participant_id"])

        refused = False
        did_work = False
        reader = getattr(projection, "read_sources", None)
        for pid in sorted(fenced_pids):
            try:
                source = None
                if callable(reader):
                    try:
                        sources = reader([pid])
                        if sources:
                            source = sources[0]
                    except (T.Refuse, DynError):
                        source = None
                if source is None:
                    source = P.read_member_source(
                        projection.store,
                        self.members_partition,
                        pid,
                        binding=self.binding,
                    )
            except (T.Refuse, DynError) as exc:
                log.warning("dyn light fence source refused: %s %s", exc.status.name, str(exc))
                refused = True
                continue
            if source.fence is None:
                continue
            ident = (projection.p.label, pid)
            fence_token_bytes = cbor.encode(source.fence)
            if self._revocations.get(ident) == fence_token_bytes:
                continue
            fk = S.rest("fence", pid, source.fence["incarnation"])
            if self.store.get(projection.p.key(fk))[0] is not None:
                self._revocations[ident] = fence_token_bytes
                continue
            out = projection.import_member(source)
            if not out.ok:
                log.warning("dyn light fence import refused: %s %s", out.status.name, out.detail)
                refused = True
                continue
            out = projection.revoke(pid, source.fence)
            if not out.ok:
                log.warning("dyn light fence revoke refused: %s %s", out.status.name, out.detail)
                refused = True
                continue
            self._revocations[ident] = fence_token_bytes
            did_work = True

        if not refused and token is not None:
            self._projection_tokens[projection.p.label] = token
        projection._idle_tick = (not did_work and not refused)

    def _project_fresh(self, projection):
        from mesh.control import learner_tier as LT
        from mesh.control import open_admission as OA
        # Under light_heads without native Tier-1 founding owners, project only
        # revocations/fences (O(1) per tick). When learner_tier runs with native
        # Tier-1 owners (<= 128 owners in members/0/part/, all learners in Tier-2),
        # keep normal auth/pterm cohort projection so planner/opening open cleanly
        # while heads.py still omits per-member rows from signed heads (Item 2).
        _has_native_owners = bool(
            LT.is_enabled(self.ro)
            and isinstance(self.ro.get("native_initialization"), dict)
            and bool(self.ro["native_initialization"].get("owners"))
        )
        if OA.light_heads_enabled(self.ro) and not _has_native_owners:
            self._project_light_fences(projection)
            return
        # A watch may lag a committed cohort. Its absence cannot select T-07.C.
        cohorts, _ = self.store.range_prefix(projection.p.key("auth-cohort/"))
        marker_rows, _ = self.store.range_prefix(projection.p.key("auth-renew/"))
        members_cache = self.caches["members"]
        if members_cache.ready.is_set():
            _, hints = members_cache.snapshot()
            token = tuple(
                sorted(
                    (k, r.mod_revision)
                    for k, r in hints.items()
                    if self.members_partition.suffix_of(k).startswith(
                        ("part/", "sess/", "fence/")
                    )
                )
            )
            token = (
                token,
                tuple(sorted((row.key, row.mod_revision) for row in cohorts)),
            )
            pending = any(
                M.AUTH_RENEWAL.decode(row.value)["renewal_state"] == "pending"
                for row in marker_rows
            )
            due = any(
                self.clock() - P.COHORT.decode(row.value)["last_freshness_unix_ms"]
                >= 10000
                for row in cohorts
            )
            live_hint_count = sum(
                1
                for k, r in hints.items()
                if self.members_partition.suffix_of(k).startswith("part/")
                and M.PARTICIPANT_RECORD.decode(r.value).get("status") == "live"
            )
            max_cohort_hint = self._auth_cohort_max_subjects(live_hint_count)
            needs_split = any(
                len(P.COHORT.decode(row.value)["subjects"]) > max_cohort_hint
                for row in cohorts
            )
            if (
                self._projection_tokens.get(projection.p.label) == token
                and not pending
                and not due
                and not needs_split
            ):
                projection._idle_tick = True
                return
        else:
            token = None
        decoded_cohorts = [P.COHORT.decode(row.value) for row in cohorts]
        assigned = {pid for cohort in decoded_cohorts for pid in cohort["subjects"]}
        cohort_of = {pid:cohort["lease_id"] for cohort in decoded_cohorts for pid in cohort["subjects"]}
        deferred_fences = set()
        deferred_lock = threading.Lock()

        def read_source(pid, projector=projection, *, defer_fences=False):
            try:
                source = P.read_member_source(projector.store,self.members_partition,pid,
                    binding=self.binding)
                if (self.renewal_selection.mode == 'r1' and source.fence is None
                        and source.session is not None and source.session['heartbeat_seq'] > 0):
                    # Isolating a failed cohort must retain its original
                    # authenticated source adapter. A generic member snapshot
                    # has no R1 delta provenance and its validator refuses it.
                    # Initial Join and fencing retain their original paths;
                    # their existing source validators/CAS still judge them.
                    reader = getattr(projector,'read_sources',None)
                    M.require(reader is not None,D.RETRY_UNAVAILABLE,'original R1 source reader unavailable')
                    sources = reader([pid])
                    M.require(len(sources) == 1 and sources[0].member['participant_id'] == pid,
                        D.REFUSED_BINDING,'individual projection source differs')
                    source = sources[0]
            except (T.Refuse, DynError) as exc:
                log.warning("dyn member source refused: %s %s", exc.status.name, str(exc))
                return pid, None, True
            return process_source(pid, source, projector, defer_fences=defer_fences)

        def read_group(pids, *, defer_fences=False):
            reader = getattr(projection, "read_sources", None)
            if reader is not None:
                try:
                    return [process_source(source.member["participant_id"], source,
                                           defer_fences=defer_fences)
                            for source in reader(pids)]
                except (T.Refuse, DynError) as exc:
                    # A changed or unavailable subject refuses its own source.
                    # Re-read each subject to isolate it; never manufacture a
                    # snapshot or discard the remaining subjects' work.
                    log.warning("dyn cohort source refused: %s %s", exc.status.name, str(exc))
            return [read_source(pid, defer_fences=defer_fences) for pid in pids]

        def process_source(pid, source, projector=projection, *, defer_fences=False):
            if source.fence is not None:
                if defer_fences:
                    with deferred_lock:
                        deferred_fences.add(pid)
                    return pid, None, False
                ident = (projection.p.label, pid)
                fence_token = cbor.encode(source.fence)
                if self._revocations.get(ident) != fence_token:
                    out = projector.import_member(source)
                    if not out.ok:
                        log.warning(
                            "dyn fence import refused: %s %s",
                            out.status.name,
                            out.detail,
                        )
                        return pid, None, True
                    out = projector.revoke(pid, source.fence)
                    if not out.ok:
                        log.warning(
                            "dyn fence revoke refused: %s %s",
                            out.status.name,
                            out.detail,
                        )
                        return pid, None, True
                    self._revocations[ident] = fence_token
                return pid, None, False
            # Preserve the exact original member bytes named by SourceMember /
            # ParticipantTerm's source_digest. A CID preparation grants no
            # authority; each consumer still pins the imported source/floor and
            # live AuthKey in its own CAS before using these bytes.
            raw = M.PARTICIPANT_RECORD.encode(source.member)
            self.sink.put(ids.cid(raw), raw)
            return pid, source, False

        rows = self._hint_rows(self.members_partition, "part/")
        fence_refused = False
        # [DECISION] Eight independent subject workers per elected projection.
        # A two-worker destination serialized 500 T-58/T-08 pairs beyond the
        # boot deadline. Shared-cohort siblings still run in one worker below.
        # Join all of them before the service loop can retire its election.
        # No source verification, proof, transaction compare or cadence changes.
        fenced_rows, live_rows = [], []
        for row in rows:
            member = M.PARTICIPANT_RECORD.decode(row.value)
            (live_rows if member.get("status") == "live" else fenced_rows).append(member["participant_id"])
        with ThreadPoolExecutor(max_workers=8, thread_name_prefix="dyn-project") as pool:
            def source_results(pids, *, defer_fences=False):
                groups = {}
                for pid in pids:
                    group = ("cohort", cohort_of[pid]) if pid in cohort_of else ("participant", pid)
                    groups.setdefault(group, []).append(pid)
                # [DECISION] T-08 shrinks the shared cohort row. Process its
                # subjects in one worker to avoid local sibling CAS conflicts;
                # independent cohorts keep the same eight-worker bound. A2
                # still reads and compares the actual current cohort each time.
                def visit(group):
                    return read_group(group, defer_fences=defer_fences)
                return [item for group in pool.map(visit, groups.values()) for item in group]
            results = source_results(fenced_rows)
            for pid, source, refused in results:
                fence_refused |= refused
                if source is not None:
                    live_rows.append(pid)

            def cohort_sources(pids):
                nonlocal fence_refused
                sources = []
                # [DECISION] Read each bounded cohort immediately before its
                # effect. A full-population pre-read ages later evidence past
                # concurrent heartbeats and causes repeated predecessor refusals.
                # A2 still revalidates every source inside the effect builder.
                results = read_group(pids, defer_fences=True)
                for _, source, refused in results:
                    fence_refused |= refused
                    if source is not None:
                        sources.append(source)
                return sources
            markers = {
                M.AUTH_RENEWAL.decode(row.value)["lease_id"]
                for row in marker_rows
                if M.AUTH_RENEWAL.decode(row.value)["renewal_state"] == "pending"
            }
            refused = fence_refused
            max_cohort = self._auth_cohort_max_subjects(len(live_rows))
            for cohort in decoded_cohorts:
                # Recover already committed, unclaimed markers after leader failover.
                if cohort["lease_id"] in markers:
                    projection.renew_cohort(int(cohort["lease_id"]))
                # On small fleets (or when MESH_AUTH_COHORT_MAX_SUBJECTS shrank),
                # split pre-existing multi-subject cohorts into isolated leases at
                # start/renewal without refusing anyone.
                if (
                    len(cohort["subjects"]) > max_cohort
                    and callable(getattr(projection, "split_cohort_subject", None))
                ):
                    scope = getattr(projection, "source_scope", None)
                    remaining_count = len(cohort["subjects"])
                    split_any = False
                    for pid in list(cohort["subjects"]):
                        if remaining_count <= max_cohort:
                            break
                        with scope() if callable(scope) else nullcontext():
                            sources = cohort_sources([pid])
                            if not sources:
                                continue
                            out = projection.split_cohort_subject(
                                sources[0], from_lease_id=int(cohort["lease_id"])
                            )
                        if out.ok:
                            remaining_count -= 1
                            split_any = True
                            log.info(
                                "dyn cohort %s split subject=%s from_lease=%s",
                                projection.p.label,
                                pid[:12],
                                cohort["lease_id"],
                            )
                        else:
                            refused = True
                            log.warning(
                                "dyn cohort %s split subject=%s from_lease=%s refused: %s %s",
                                projection.p.label,
                                pid[:12],
                                cohort["lease_id"],
                                out.status.name,
                                out.detail,
                            )
                    if split_any:
                        self._projection_tokens.pop(projection.p.label, None)
                        continue
                if self.clock() - cohort["last_freshness_unix_ms"] >= 10000:
                    scope = getattr(projection,'source_scope',None)
                    with scope() if callable(scope) else nullcontext():
                        sources = cohort_sources(cohort["subjects"])
                        if len(sources) != len(cohort["subjects"]):
                            continue
                        out = projection.freshness_batch(sources)
                        if out.ok:
                            projection.renew_cohort(int(cohort["lease_id"]))
            fresh = [pid for pid in live_rows if pid not in assigned]
            # [DECISION] Rotate batch boundaries after refusal so one bad subject
            # cannot permanently hold otherwise fresh subjects in its slice.
            rotations = getattr(self, "_cohort_rotations", {})
            offset = rotations.get(projection.p.label, 0) % max(1, len(fresh))
            fresh = fresh[offset:] + fresh[:offset]
            for start in range(0, len(fresh), max_cohort):
                scope = getattr(projection,'source_scope',None)
                with scope() if callable(scope) else nullcontext():
                    sources = cohort_sources(fresh[start : start + max_cohort])
                    if not sources:
                        continue
                    out = projection.create_cohort(sources)
                if not out.ok:
                    refused = True
                    log.warning(
                        "dyn cohort %s refused: %s %s",
                        projection.p.label,
                        out.status.name,
                        out.detail,
                    )
                    if len(sources) > 1:
                        for single in sources:
                            with scope() if callable(scope) else nullcontext():
                                single_out = projection.create_cohort([single])
                            if not single_out.ok:
                                log.warning(
                                    "dyn cohort %s singleton fallback refused: %s %s",
                                    projection.p.label,
                                    single_out.status.name,
                                    single_out.detail,
                                )
            # A live hint can retire while this turn is reading cohorts. Gather
            # all such fences before dispatching them, so the outer cohort loop
            # cannot accidentally serialize the whole restart wave again.
            for _, _, failed in source_results(sorted(deferred_fences)):
                fence_refused |= failed
            if refused or fence_refused:
                rotations[projection.p.label] = offset + 1
                self._cohort_rotations = rotations
                self._projection_tokens.pop(projection.p.label, None)
            else:
                self._projection_tokens[projection.p.label] = token

    def _poll_source_project(self, partition, guard):
        if partition != self.members_partition or 'cpu_ownership' not in self.ro:
            return self._source_project(partition, guard)
        # The members projector imports I's terminal slots after Activate.
        # OPEN persists throughout donor Seal and receiver installation.
        # Inspect the physical ownership partition before taking the head lock.
        # A positive hint still needs the current accepted I and both T58
        # transactions. The hint and those effects share the same IO budget.
        from mesh.runtime.cpu_trunk_seed import same_cluster
        deadline = time.monotonic() + self.ro['limits']['rpc_query_deadline_ms'] / 1000
        with self.store.request_deadline(deadline):
            same_cluster(self)
            source = S.Partition(self.ro['run_id'], 'ownership')
            row, _ = self.store.get(source.key('xfer/0'))
            if row is not None and S.ownership_schema('xfer', self.ro).decode(row.value)['status'] == 'DONE':
                return self._source_project(partition, guard)

    def _source_project(self, partition, guard):
        if partition.domain in ('members', 'relays') and (
            self._member_relay_copies_sealed()
            or self._relay_cert_renewal_sealed()
            or self._control_member_cert_renewal_sealed()
            or self._head_signer_replacement_sealed()
        ):
            self._refresh_member_relay_copies(guard, partition)
            if partition.domain == 'members' and (
                self._relay_cert_renewal_sealed()
                or self._control_member_cert_renewal_sealed()
                or self._head_signer_replacement_sealed()
            ):
                self._refresh_relay_eligibility_copies(guard, partition)
            if partition.domain == 'relays' or ('cpu_ownership' not in self.ro and 'native_departure' not in self.ro):
                return          # this projector exists only for the relay copies in such a run
        if partition == self.members_partition and 'cpu_ownership' in self.ro:
            from mesh.runtime.cpu_departure import project_terminals
            project_terminals(self,guard)
            return
        if partition == self.members_partition and 'native_departure' in self.ro:
            from mesh.runtime.native_retirement import project_terminals
            if 'native_member_history' in self.ro:
                from mesh.control.services.native_training_source import project
                project(self, partition, guard)
            project_terminals(self, guard)
            return
        member_row, _ = self.store.get(
            partition.key(S.svc_key("members-proj", partition))
        )
        if member_row is None:
            raise DynError(D.RETRY_NOT_LEADER)
        member_guard = T.ElectionGuard(
            S.svc_key("members-proj", partition),
            member_row.mod_revision,
            member_row.value,
            member_row.lease,
        )
        projection = P.Projection(
            self.store,
            partition,
            binding=self.binding,
            leader=member_guard,
            source_leader=guard,
            authenticated_plan=self.plan,
            clock=self.clock,
            replay_window=self.ro["replay_window_keys"],
        )
        if self.ro["v"] == 2 and partition != self.services_partition:
            self._source_policy(projection)
        if 'cpu_ownership' in self.ro and partition.domain in ('ownership', 'services'):
            # Terminal G evidence is already authenticated independently by
            # its original accepted cut and T-58 closing quorum guards. Give
            # that bounded import its turn before unrelated relay-copy IO;
            # a slow physical relay must not starve a completed CPU subject.
            self._project_cpu_work_batches(partition,guard)
        if self.ro.get('native_training',{}).get('v') in (2,3,4) and partition.domain in ('ownership','services'):
            from mesh.control.services.native_training_source import project
            project(self,partition,guard)
        if 'native_member_history' in self.ro and partition.domain == 'ownership':
            from mesh.control.native_owner_projection import poll
            poll(self, projection)
        elif 'native_initialization' in self.ro and partition.domain == 'ownership':
            self._project_native_initial_eligibility(projection)
        cpu_faa = ('cpu_ownership' in self.ro and partition.domain == 'services'
            and self.ro.get('cpu_lifecycle',{}).get('v') == 2)
        early_faa = False
        if cpu_faa and any(self.sink.directory.glob('cpu-faa-packet.*.cbor')):
            # Refresh original member ages/fences BEFORE the finite FAA import.
            # Its two-copy hint must not wait behind unrelated relay-copy IO.
            self.composition.project_member_ages(partition, guard)
            self._project_cpu_faa_work(partition, guard)
            early_faa = True
        if (self.ro.get('cpu_lifecycle',{}).get('v')==2
                and partition.domain in ('ownership','services')
                and self._cpu_screen_work_pending(partition)):
            # The E2 holder or the complete N cohort needs its original T58 source.
            # Prepare it before unrelated physical relay-copy IO, just as
            # completed G/FAA imports above do. This is the same full producer
            # with its member/source/fence/lease/CAS checks and retained WAL;
            # the original end-of-sweep attempt below still runs as well.
            if not early_faa:self.composition.project_member_ages(partition,guard)
            self._project_cpu_screen(partition,guard)
        source_partition = S.Partition(self.binding["run_id"], "relays")
        rows = sorted(self._hint_rows(source_partition, "relay/"), key=lambda row: row.key)
        cursors = getattr(self, "_relay_copy_after", {})
        after = cursors.get(partition.label, "")
        rows = [row for row in rows if row.key > after] + [row for row in rows if row.key <= after]
        handoff = 'cpu_ownership' in self.ro and partition.domain == 'ownership'
        handoff_wake = self._service_wakes['ownership', 'source-proj'] if handoff else None
        scan_handoffs = handoff
        attempted_handoffs, committed_handoffs = set(), set()
        handoff_head = self.accepted
        for hint in rows[:self.ro["limits"]["projection_batch"]]:
            if handoff and handoff_head is not self.accepted:
                handoff_head = self.accepted
                if attempted_handoffs != committed_handoffs:
                    # The signed reservation pair can arrive while copying a
                    # peer. Retry outstanding points on that accepted cut.
                    attempted_handoffs = committed_handoffs.copy()
                    scan_handoffs = True
            if handoff and (scan_handoffs or handoff_wake.is_set()):
                scan_handoffs = False
                handoff_wake.clear()
                # A donor can finish staging before or during this sweep.
                # Give each new point its original T58 turn before the next peer.
                pending = set(self.sink.directory.glob('cpu-handoff.*.cbor')) - attempted_handoffs
                if pending:
                    self.composition.project_member_ages(partition, guard)
                    attempted_handoffs.update(pending)
                    committed_handoffs.update(self._project_cpu_handoffs(partition, guard, pending))
            cursors[partition.label] = hint.key
            ident = (partition.label, hint.key)
            try:
                self._project_relay_copy(partition, projection, hint)
                self.composition.projection_refusals.pop(ident, None)
            except (DynError, T.Refuse) as exc:
                self.composition.projection_refusals[ident] = (exc.status.name, str(exc))
            if 'cpu_ownership' in self.ro and partition.domain in ('ownership','services'):
                # A final G completion can arrive DURING this relay copy.
                # Revisit the finite producer before another unrelated IO
                # operation spends its original budget. The producer still
                # obtains its full original accepted source/R1/lease/CAS
                # guards and retains any pending request and deadline.
                self._project_cpu_work_batches(partition,guard)
            if cpu_faa and any(self.sink.directory.glob('cpu-faa-packet.*.cbor')):
                # A real two-copy hint can arrive during the previous peer's
                # IO. Recheck it before another peer, with member freshness
                # first and the same original projection journal/deadline.
                self.composition.project_member_ages(partition, guard)
                self._project_cpu_faa_work(partition, guard)
                early_faa = True
            if (self.ro.get('cpu_lifecycle',{}).get('v')==2
                    and partition.domain in ('ownership','services')
                    and self._cpu_screen_work_pending(partition)):
                # The final original N admission can arrive DURING a copy.
                # Its complete T58 screen must get a turn before another
                # unrelated peer spends its IO allocation. The producer
                # repeats its full original source/member/fence/lease/CAS
                # checks and retains any existing request and deadline.
                self.composition.project_member_ages(partition,guard)
                self._project_cpu_screen(partition,guard)
        self._relay_copy_after = cursors
        if (
            self._relay_cert_renewal_sealed()
            or self._control_member_cert_renewal_sealed()
            or self._head_signer_replacement_sealed()
        ) and partition.domain in P.AUTHORIZING:
            self._refresh_relay_eligibility_copies(guard, partition)

        if not early_faa:
            self.composition.project_member_ages(partition, guard)

        if 'cpu_ownership' in self.ro and partition.domain in ('ownership', 'services'):
            if handoff:
                # Pick up late arrivals and previously refused inputs against
                # the refreshed source. A proven success already ran this sweep.
                pending = set(self.sink.directory.glob('cpu-handoff.*.cbor')) - committed_handoffs
                if pending:
                    self._project_cpu_handoffs(partition, guard, pending)
            if cpu_faa:
                # Preserve the original end-of-sweep scan as well: a hint
                # can arrive after the last between-peer scheduling check.
                self._project_cpu_faa_work(partition, guard)
            if (partition.domain == 'ownership' or (partition.domain == 'services'
                    and self.ro.get('cpu_lifecycle',{}).get('v') == 2)) and self._cpu_screen_work_pending(partition):
                self._project_cpu_screen(partition,guard)

    def _project_cpu_handoffs(self, partition, guard, paths):
        from mesh.control.services.cpu_handoff_source import CpuHandoffProjection
        from mesh.control.services.cpu_ownership import CpuOwnership

        ownership = CpuOwnership(self.ro, owner_policy=self.composition.owner_policy, read_blob=self._cpu_source_blob)
        committed = set()
        for path in sorted(paths):
            ident = (partition.label, path.name)
            try:
                M.require(path.is_file() and not path.is_symlink() and path.stat().st_size <= S.CONTROL_BYTES,
                          D.REFUSED_LIMIT)
                deadline = time.monotonic() + self.ro['limits']['rpc_submit_deadline_ms'] / 1000
                out = CpuHandoffProjection(self, guard, ownership).project(path.read_bytes(), deadline=deadline)
                if not out.ok:
                    raise DynError(out.status, out.detail)
                self.composition.projection_refusals.pop(ident, None)
                committed.add(path)
            except (DynError, T.Refuse) as exc:
                self.composition.projection_refusals[ident] = (exc.status.name, str(exc))
        return committed

    def _project_cpu_screen(self,partition,guard):
        from mesh.control.services.cpu_screen import CpuScreenProjection
        ident = (partition.label,'cpu-screen-cut')
        try:
            out = CpuScreenProjection(self,partition,guard).project()
            if out is not None and not out.ok:
                raise DynError(out.status,out.detail)
            self.composition.projection_refusals.pop(ident,None)
        except (DynError,T.Refuse) as exc:
            self.composition.projection_refusals[ident] = (exc.status.name,str(exc))

    def _project_cpu_faa_work(self,partition,guard):
        from mesh.runtime.cpu_faa_import import CpuFaaWorkProjection
        packets = CpuFaaWorkProjection(self,partition,guard)
        for subject in self.ro['cpu_execution']['subjects']:
            for name in ('indexer','router'):
                ident = (partition.label,'cpu-faa-work/'+name+'/'+subject['participant_id'])
                try:
                    out = packets.project(subject['participant_id'],name)
                    if out is not None and not out.ok:
                        raise DynError(out.status,out.detail)
                    self.composition.projection_refusals.pop(ident,None)
                    if out is not None:
                        log.info("cpu FAA namespace import %s/%s: %s",name,subject['participant_id'],out.status.name)
                except (DynError,T.Refuse) as exc:
                    self.composition.projection_refusals[ident] = (exc.status.name,str(exc))
                    log.warning("cpu FAA namespace import %s/%s refused %s: %s",
                        name,subject['participant_id'],exc.status.name,str(exc)[:240])

    def _first_cpu_screen_needed(self,partition,work,rows):
        """Prepare the first T58 on the accepted inputs for its next consumer."""
        from mesh.control.services.cpu_screen import KEY
        # A committed first screen needs no extra early refresh. An already
        # journaled operation takes its original recovery path in the caller.
        if any(rows[partition.key(k)] is not None for k in (KEY,'source/'+KEY)):
            return False
        if any(rows[partition.key(k)] is None for k in work):
            return False
        required_packets = set()
        if partition.domain == 'services':
            # During packet import the native floors must remain available to
            # the two producers. Only their complete work cohort can unblock N.
            from mesh.runtime.cpu_faa_work import KERNELS, work_identity
            for key, pid in work.items():
                batch = S.CPU_WORK_BATCH.decode(rows[partition.key(key)].value)
                for name in KERNELS:
                    wid = work_identity(self.ro,name,pid,batch['work_cids'])
                    suffix = 'productive-work/' + wid.hex()
                    if self.cache.get(suffix) is None:
                        return False
                    required_packets.add(suffix)
        # A quorum-only batch does not establish that the source producer
        # can already read both participants' complete work in one head.
        head=self.current_head()
        bundle_raw=self.sink.required_get(head.head['head_bundle_cid'])
        M.require(bundle_raw is not None,D.RETRY_UNAVAILABLE)
        bundle=S.HEAD_BUNDLE.decode(bundle_raw)
        snapshot=self.sink.required_get(bundle['snapshot_cid'])
        M.require(snapshot is not None,D.RETRY_UNAVAILABLE)
        expected = required_packets.union(work)
        accepted={row['k']:row['row'] for row in cbor.decode(snapshot)
            if (row['domain'],row['partition'])==(partition.domain,partition.partition) and row['k'] in expected}
        if not required_packets.issubset(accepted):
            return False
        for key,pid in work.items():
            raw=rows[partition.key(key)].value
            if accepted.get(key)!=raw:return False
            batch=S.CPU_WORK_BATCH.decode(raw)
            M.require(S.binding_of(batch)==S.binding_of(self.binding)
                and (batch['participant_id'],batch['incarnation'],batch['source_generation'])==(pid,1,S.cpu_batch_steps(self.ro,partition.domain)),D.REFUSED_BINDING)
        return True

    def _cpu_screen_work_pending(self,partition):
        """Schedule E2's first ownership screen and N's complete round screens.

        These checks only select work. The original producer verifies the
        full source, sessions, fences, lease and CAS on its current cut.
        """
        if self.ro.get('cpu_lifecycle',{}).get('v') != 2:
            return True
        if (self.sink.directory/('cpu-screen-cut.'+partition.domain+'.cbor')).exists():
            return True
        subjects=self.ro['cpu_execution']['subjects']
        keys=[self.services_partition.key(S.rest('faa-admit',name,subject['participant_id'],1,1))
            for subject in subjects for name in ('indexer','router')]
        founding=self.ro.get('bootstrap_contributors_cid') is not None
        work={}
        extra=[]
        if founding and partition.domain in ('ownership','services'):
            from mesh.control.services.cpu_screen import KEY
            work={S.rest('cpu-work-batch',s['participant_id'],1):s['participant_id'] for s in subjects}
            extra=[partition.key(k) for k in (KEY,'source/'+KEY,*work)]
        rows,_=self.store.get_many([*keys,*extra])
        if founding:
            # This finite ceremony joins both complete subject cohorts before
            # either trained round can finish the lifecycle. A partial N wave
            # cannot consume T2 yet; do not occupy the urgent adoption queue
            # while its siblings still need their original submit windows.
            # Existing pending imports above always retain their exact path.
            # This is scheduling only: T58 and T25 repeat all source/live/CAS
            # checks, and no quorum hint is used as screening authority.
            if not all(rows[key] is not None for key in keys):
                return (bool(work) and not any(rows[key] is not None for key in keys)
                    and self._first_cpu_screen_needed(partition,work,rows))
            from mesh.control.services.cpu_screen import unchanged_decisions
            return not unchanged_decisions(self,partition)
        return any(rows[key] is not None for key in keys)

    def _project_native_initial_eligibility(self, projection):
        """Project verified initial-owner eligibility from members/0 to ownership/0."""
        owners = (self.ro.get('native_initialization') or {}).get('owners', ())
        if not owners:
            return
        cap_digest = self.ro['capability_limits'][len(ids.CID_PREFIX):]
        for entry in owners:
            pid = entry['participant_id']
            inc = entry['incarnation']
            ident = (projection.p.label, 'owner-eligibility/' + pid)
            try:
                m_keys = [S.rest('part', pid), S.rest('pterm', pid), S.rest('owner-evidence', pid)]
                m_reads = T.read(self.store, self.members_partition, m_keys)
                part_row = m_reads.get(m_keys[0])
                pterm_row = m_reads.get(m_keys[1])
                ev_row = m_reads.get(m_keys[2])
                if part_row is None or pterm_row is None or ev_row is None:
                    continue
                part = M.PARTICIPANT_RECORD.decode(part_row.value)
                pterm = M.PARTICIPANT_TERM.decode(pterm_row.value)
                evidence = S.OWNER_CAPABILITY_SOURCE.decode(ev_row.value)
                part_digest = ids.sha256(part_row.value)
                target_inc = (
                    part['incarnation']
                    if (S.trunk_authority_of(self.ro) == S.TRUNK_AUTHORITY_LEGACY_HOME and part['incarnation'] >= inc)
                    else inc
                )
                if (part['participant_id'] != pid or part['incarnation'] != target_inc
                        or part['status'] != 'live' or not part['owner_eligibility']
                        or part['capacity_class'] not in S.PRODUCTION_CLASSES):
                    continue
                if (pterm['participant_id'] != pid or pterm['incarnation'] != target_inc
                        or pterm['participant_term'] != part['term']
                        or pterm['source_digest'] != part_digest):
                    continue
                if (evidence['participant_id'] != pid or evidence['incarnation'] != target_inc
                        or evidence['participant_term'] != part['term']
                        or evidence['member_digest'] != part_digest
                        or evidence['capability_limits_cid'] != self.ro['capability_limits']):
                    continue
                inc = target_inc
                self.sink.put(ids.cid(part_row.value), part_row.value)
                target = S.rest('owner-eligibility', pid)
                src_key = S.rest('src', 'member', pid)
                local = T.read(self.store, projection.p, [src_key, target, 'source/' + target])
                src = local.decoded(src_key, M.SOURCE_MEMBER)
                if (src is None or src['status'] != 'live' or src['incarnation'] != inc
                        or src['participant_term'] != part['term']
                        or src['source_digest'] != part_digest):
                    continue
                old = local.decoded(target, M.OWNER_ELIGIBILITY)
                if (old is not None and old['owner_eligibility'] is True
                        and old['incarnation'] == inc
                        and old['participant_term'] == part['term']
                        and old['source_generation'] == pterm['source_generation']
                        and old['source_digest'] == part_digest
                        and old['capability_policy_digest'] == cap_digest):
                    self.composition.projection_refusals.pop(ident, None)
                    continue
                value = dict(
                    v=1,
                    term=1 if old is None else M.successor(old['term']),
                    participant_id=pid,
                    incarnation=inc,
                    participant_term=part['term'],
                    owner_eligibility=True,
                    capacity_class=part['capacity_class'],
                    capability_policy_digest=cap_digest,
                    source_generation=pterm['source_generation'],
                    source_digest=part_digest,
                )
                src_rev = max(pterm_row.mod_revision, ev_row.mod_revision)
                def _verify(payload, _pid=pid, _inc=inc, _part_raw=part_row.value,
                            _pterm_raw=pterm_row.value, _ev_raw=ev_row.value,
                            _expected=value, _src_rev=src_rev):
                    cur = T.read(self.store, self.members_partition,
                                 [S.rest('part', _pid), S.rest('pterm', _pid), S.rest('owner-evidence', _pid)])
                    pr, tr, er = cur.get(S.rest('part', _pid)), cur.get(S.rest('pterm', _pid)), cur.get(S.rest('owner-evidence', _pid))
                    return (pr is not None and tr is not None and er is not None
                            and pr.value == _part_raw and tr.value == _pterm_raw and er.value == _ev_raw
                            and payload['value'] == _expected
                            and payload['source_revision'] == _src_rev)
                out = projection._import_copy(
                    target,
                    value,
                    schema=M.OWNER_ELIGIBILITY,
                    source_domain='members',
                    source_generation=pterm['source_generation'],
                    source_revision=src_rev,
                    source_digest=part_digest,
                    dependencies=evidence['dependencies'],
                    verify=_verify,
                    authenticated_plan=self.plan,
                )
                if not out.ok:
                    raise DynError(out.status, out.detail)
                self.composition.projection_refusals.pop(ident, None)
            except (DynError, T.Refuse) as exc:
                self.composition.projection_refusals[ident] = (exc.status.name, str(exc))

    def _project_cpu_work_batches(self,partition,guard):
        from mesh.control.services.cpu_work_batch import CpuWorkBatchProjection
        batches = CpuWorkBatchProjection(self,partition,guard)
        for subject in self.ro['cpu_execution']['subjects']:
            ident = (partition.label, 'cpu-work-batch/'+subject['participant_id'])
            started=time.monotonic()
            try:
                out = batches.project(subject['participant_id'])
                if out is not None and not out.ok:
                    raise DynError(out.status,out.detail)
                self.composition.projection_refusals.pop(ident,None)
            except (DynError,T.Refuse) as exc:
                refusal=(exc.status.name,str(exc))
                if self.composition.projection_refusals.get(ident)!=refusal:
                    log.warning('CPU batch import deferred partition=%s participant=%s status=%s elapsed_s=%.3f detail=%s',
                        partition.label,subject['participant_id'],exc.status.name,time.monotonic()-started,str(exc)[:256])
                self.composition.projection_refusals[ident] = refusal
                P._refusal_site(partition,'cpu-work-batch',exc)

    def _source_policy(self, projection):
        """T58 consumes the actual current committed services policy decision.

        Source revalidation authenticates a copy, not a cross-partition CAS.
        Each later effect must still compare its local cursor/dependency floors.
        """
        source = T.read(self.store, self.services_partition, ["lineage", "policy"])
        row = source.get("policy")
        if source.decoded("lineage", S.LINEAGE_BINDING) != self.binding or row is None:
            raise DynError(D.REFUSED_BINDING)
        value = S.POLICY_COPIES.decode(row.value)
        S.validate_policy_binding(value, self.ro, self.plan.run_object_env)
        old, _ = self.store.get(projection.p.key("policy"))
        if old is not None and old.value == row.value:
            return
        accepted = self.current_head()
        if accepted.policy != value or value["source_revision"] <= 0:
            raise DynError(D.REFUSED_RECEIPT, "policy decision lacks current accepted source")
        vector = S.dependency_vector_bytes(cbor.sorted_iarray([
            dict(cid=cid, record=record) for cid, record in
            [(self.plan.run_object_cid, "run-object"), *S.run_policy_dependencies(self.ro)]], ("cid",)))
        deps = ids.cid(vector)
        self.sink.put(self.plan.run_object_cid, self.plan.run_object_env)
        self.sink.put(deps, vector)
        digest = ids.sha256(row.value)
        def verify(payload):
            current = T.read(self.store, self.services_partition, ["lineage", "policy"])
            actual = current.get("policy")
            return (current.decoded("lineage", S.LINEAGE_BINDING) == self.binding
                and actual is not None and actual.value == row.value and actual.mod_revision == row.mod_revision
                and self.current_head().head_cid == accepted.head_cid
                and payload["value"] == value and payload["source_generation"] == value["policy_seq"]
                and payload["source_revision"] == value["source_revision"]
                and payload["source_digest"] == digest and payload["dependencies"] == deps)
        def read(name):
            return (self.config.run_dir / name).read_bytes()
        out = projection.import_policy(value, run_object_env=self.plan.run_object_env,
            route_spec=self.plan.route_spec, root_pubkey=read("root.pub"),
            cluster_genesis_env=read("cluster-genesis.cbor"),
            control_service_cert_env=read("control-service-cert.cbor"), now_ms=self.clock(),
            capability_limits=self.policy_objects[self.ro["capability_limits"]], cluster_map=self.plan.cluster_map,
            cluster_geneses=self.policy_objects.get(self.ro.get("cluster_geneses_cid")),
            source_generation=value["policy_seq"], source_revision=value["source_revision"],
            source_digest=digest, dependencies=deps, verify=verify, read_blob=self.sink.required_get)
        if not out.ok:
            raise DynError(out.status, out.detail)

    def _member_relay_copies_sealed(self):
        # Sealed relay_tier_policy.genesis_relays_ordinary. The copy refresh below alone is not
        # enough: the retired relay's initial session request stays in every head's closure and
        # every verifier must be able to resolve its signer (pxp2p: add_certified_relay_keys, read
        # from the same sealed key). See an unpublished measurement.
        tier = self.ro.get("relay_tier_policy") if isinstance(self.ro, dict) else None
        return isinstance(tier, dict) and tier.get("genesis_relays_ordinary") is True

    def _relay_cert_renewal_sealed(self) -> bool:
        """Sealed ``relay_tier_policy.relay_cert_renewal``: enables registry-issued eligibility
        source renewal at same-key re-admission, cross-domain projection of updated eligibility
        sources, and cryptographic expiry fencing of lapsed non-voter relays."""
        tier = self.ro.get("relay_tier_policy") if isinstance(self.ro, dict) else None
        return isinstance(tier, dict) and tier.get("relay_cert_renewal") is True

    def _control_member_cert_renewal_sealed(self) -> bool:
        """Sealed ``relay_tier_policy.control_member_cert_renewal``: enables in-place renewal of
        control-relay/voter role certificates (relay, control-member, head-signer) committed by
        the registry leader and overlaid onto VoterList/RelaySet/CertifiedRoles."""
        tier = self.ro.get("relay_tier_policy") if isinstance(self.ro, dict) else None
        return isinstance(tier, dict) and tier.get("control_member_cert_renewal") is True

    def _head_signer_replacement_sealed(self) -> bool:
        """Sealed ``relay_tier_policy.head_signer_replacement``: enables ordering a new head signer
        signed by the dedicated operator key together with the validators' quorum (never root)."""
        tier = self.ro.get("relay_tier_policy") if isinstance(self.ro, dict) else None
        return isinstance(tier, dict) and tier.get("head_signer_replacement") is True

    def _refresh_head_signer_orders(self) -> list[bytes]:
        """Verify and overlay committed ``relays/0/head-signer-order/*`` records onto ``self.relays``
        and ``self.sink``."""
        if not self._head_signer_replacement_sealed():
            return []
        if getattr(self, "store", None) is None:
            return []
        from mesh.control.head_signer_order import HeadSignerOverlay

        overlay = getattr(self, "_hs_overlay", None)
        if overlay is None:
            overlay = HeadSignerOverlay(
                self.store,
                self.ro,
                self.binding,
                root_pubkey=(self.config.run_dir / "root.pub").read_bytes(),
                relays=self.relays,
                sink=self.sink,
                clock=self.clock,
            )
            self._hs_overlay = overlay
        return overlay.refresh()

    def _refresh_control_member_certs(self) -> list[bytes]:
        """Apply committed ``relays/0/control-member-cert/<peer>`` records to in-memory voters,
        relays, identities (runtime, quorum, publisher), peer_records, and sink."""
        if not self._control_member_cert_renewal_sealed():
            return []
        if getattr(self, "store", None) is None or not getattr(self, "voters", None):
            return []
        from mesh.control.control_member_renewal import ControlMemberCertOverlay

        overlay = getattr(self, "_cm_cert_overlay", None)
        if overlay is None:
            id_maps = [self.identities]
            if getattr(self, "quorum", None) is not None and hasattr(self.quorum, "identities"):
                id_maps.append(self.quorum.identities)
            if getattr(self, "_publisher", None) is not None and hasattr(self._publisher, "identities"):
                id_maps.append(self._publisher.identities)
            sc_spec = getattr(getattr(self, "sidecar", None), "spec", None)
            sc_peers = getattr(sc_spec, "peer_records", None) if sc_spec is not None else None
            overlay = ControlMemberCertOverlay(
                self.store,
                self.binding,
                root_pubkey=(self.config.run_dir / "root.pub").read_bytes(),
                voters=self.voters,
                relays=self.relays,
                identity_maps=id_maps,
                peer_records=sc_peers if isinstance(sc_peers, dict) else {},
                sink=self.sink,
                clock=self.clock,
                own_peer=self.node.peer_id,
            )
            self._cm_cert_overlay = overlay
        else:
            sc_spec = getattr(getattr(self, "sidecar", None), "spec", None)
            sc_peers = getattr(sc_spec, "peer_records", None) if sc_spec is not None else None
            if isinstance(sc_peers, dict):
                overlay.peer_records = sc_peers
            for extra in (
                getattr(getattr(self, "quorum", None), "identities", None),
                getattr(getattr(self, "_publisher", None), "identities", None),
            ):
                if extra is not None and extra not in overlay.identity_maps:
                    overlay.identity_maps.append(extra)
        applied = overlay.refresh()
        if getattr(self, "sidecar", None) is not None and getattr(self.sidecar, "peer_record_overlay", None) is None:
            self.sidecar.peer_record_overlay = self._control_member_peer_overlay
        return applied

    def _sync_quorum_cert_renewals(self, guard) -> None:
        """On the ``services/quorum`` leader: advance ``cluster/membership["membership_revision"]``
        whenever committed control-member renewals change voter role certificates."""
        if not self._control_member_cert_renewal_sealed():
            return
        self._refresh_control_member_certs()
        overlay = getattr(self, "_cm_cert_overlay", None)
        if overlay is None or getattr(self, "quorum", None) is None:
            return
        snap = overlay.committed_seq_map()
        if not snap:
            return
        out = self.quorum.sync_cert_renewal_revision(guard, snap)
        if out.ok:
            overlay.refresh()

    def _refresh_relay_eligibility_copies(self, guard, partition) -> None:
        """Project updated ``relays/0/relay-eligibility/<peer>`` sources and matching cursors into
        ``partition`` via ``CommittedCopies.evidence`` when ``relay_cert_renewal``,
        ``control_member_cert_renewal``, or ``head_signer_replacement`` is sealed."""
        if not (
            self._relay_cert_renewal_sealed()
            or self._control_member_cert_renewal_sealed()
            or self._head_signer_replacement_sealed()
        ) or partition.domain == "relays":
            return
        try:
            from mesh.control.heads import CommittedCopies

            source_partition = S.Partition(self.binding["run_id"], "relays")
            src_rows, _ = self.store.range_prefix(source_partition.key("relay-eligibility/"))
            for row in sorted(src_rows, key=lambda r_: r_.key):
                suffix = source_partition.suffix_of(row.key)
                ident = (partition.label, "elig:" + suffix)
                if self._copy_tokens.get(ident) == row.mod_revision:
                    continue
                old_row, _ = self.store.get(partition.key(suffix))
                src_elig = S.RELAY_ELIGIBILITY_SOURCE.decode(row.value)
                peer_b = bytes(src_elig["peer_id"])
                if old_row is None:
                    if not self._head_signer_replacement_sealed():
                        self._copy_tokens[ident] = row.mod_revision
                        continue
                    hs_row, _ = self.store.get(source_partition.key("head-signer-member/" + peer_b.hex()))
                    if hs_row is None:
                        self._copy_tokens[ident] = row.mod_revision
                        continue
                else:
                    old_elig = S.RELAY_ELIGIBILITY_SOURCE.decode(old_row.value)
                    if (
                        old_elig["role_cert_cid"] == src_elig["role_cert_cid"]
                        and old_elig["dependencies"] == src_elig["dependencies"]
                        and int(old_elig["source_revision"]) >= int(src_elig["source_revision"])
                    ):
                        self._copy_tokens[ident] = row.mod_revision
                        continue
                # Stage the dependency vector and every referenced blob locally before importing.
                dep_cid = bytes(src_elig["dependencies"])
                dep_raw = self._publication_blob(dep_cid)
                if dep_raw is None:
                    continue
                deps_list = cbor.decode(dep_raw)
                missing_blob = False
                for entry in deps_list:
                    if self._publication_blob(bytes(entry["cid"])) is None:
                        missing_blob = True
                        break
                if missing_blob:
                    continue
                relay_row, _ = self.store.get(source_partition.key("relay/" + peer_b.hex()))
                if relay_row is not None:
                    elig_digest = source_copy_digest(dict(
                        copy_kind="relay",
                        source_domain="relays",
                        source_partition="0",
                        source_lineage=self.binding["lineage_id"],
                        source_generation=int(src_elig["source_generation"]),
                        source_revision=int(src_elig["source_revision"]),
                        payload_cid=ids.cid(relay_row.value),
                    ))
                else:
                    elig_digest = ids.sha256(row.value)
                origin = dict(
                    domain="relays",
                    partition="0",
                    lineage_id=self.binding["lineage_id"],
                    generation=int(src_elig["source_generation"]),
                    revision=int(src_elig["source_revision"]),
                    decision_digest=elig_digest,
                    dependencies=dep_cid,
                )
                canonical_origin = cbor.decode(cbor.encode(origin))

                def verify(payload, key=suffix, raw=row.value, origin=canonical_origin, row=row):
                    current, _ = self.store.get(source_partition.key(key))
                    return (
                        current is not None
                        and current.mod_revision == row.mod_revision
                        and current.value == raw
                        and payload["key"] == key
                        and payload["value"] == raw
                        and payload["source"] == origin
                    )

                copies = CommittedCopies(
                    self.store,
                    partition,
                    self.binding,
                    self.ro,
                    leader=guard,
                    verify_source=verify,
                    read_blob=self._publication_blob,
                    supported_run_versions=(self.ro["v"],),
                )
                out = copies.evidence(suffix, row.value, source=origin)
                if out.ok:
                    # Keep this partition's relay-auth / relay-sess aligned with relays/0 on the same live lease
                    try:
                        from mesh.control.client import Cmp, Put
                        ak_suf = S.rest("relay-auth", peer_b)
                        sk_suf = S.rest("relay-sess", peer_b)
                        src_a, _ = self.store.get(source_partition.key(ak_suf))
                        src_s, _ = self.store.get(source_partition.key(sk_suf))
                        dst_a, _ = self.store.get(partition.key(ak_suf))
                        if (
                            src_a is not None and src_s is not None and src_a.lease > 0 and src_a.lease == src_s.lease
                            and (dst_a is None or dst_a.value != src_a.value or dst_a.lease != src_a.lease)
                        ):
                            cmp_a = (
                                Cmp(partition.key(ak_suf), "CREATE", "EQUAL", 0)
                                if dst_a is None
                                else Cmp(partition.key(ak_suf), "MOD", "EQUAL", dst_a.mod_revision)
                            )
                            self.store.txn(
                                [cmp_a],
                                [
                                    Put(partition.key(ak_suf), src_a.value, src_a.lease),
                                    Put(partition.key(sk_suf), src_s.value, src_s.lease),
                                ],
                                [],
                            )
                    except Exception:
                        pass
                    self._copy_tokens[ident] = row.mod_revision
                    self.composition.projection_refusals.pop(ident, None)
                    log.info(
                        "RELAY_ELIGIBILITY_COPY_REFRESHED partition=%s key=%s source_revision=%d role_cert=%s",
                        partition.label,
                        suffix,
                        int(src_elig["source_revision"]),
                        bytes(src_elig["role_cert_cid"]).hex()[:16],
                    )
                else:
                    self.composition.projection_refusals[ident] = (out.status.name, str(out.detail))
                    log.warning(
                        "RELAY_ELIGIBILITY_COPY_REFUSED partition=%s key=%s status=%s detail=%s",
                        partition.label,
                        suffix,
                        out.status.name,
                        out.detail,
                    )
        except Exception as exc:  # never end the projector's own loop
            log.warning("RELAY_ELIGIBILITY_COPY_REFRESH_FAILED %s: %s", type(exc).__name__, exc)

    def _refresh_member_relay_copies(self, guard, partition=None):
        """Keep the relay copies of the members partition (and of the relays partition itself) equal
        to the committed relay records. Runs only when the run seals
        ``relay_tier_policy.member_relay_copies``.

        The ceremony installs a ``relay-copy/<peer>`` row for every genesis relay in the members
        partition as well as in the four authorizing partitions. The loop in ``_source_project``
        refreshes the four; nothing refreshed this one. The head is refused while ANY exported
        relay copy differs from the committed record ("relay copy differs from exact committed
        source"), so the first change to a genesis relay's record (drain, gone, new endpoints)
        ended head publication for the rest of the run.

        Acts only on a copy that EXISTS here and differs from the committed record: with no
        relay record change it reads and writes nothing more than before. The copy is imported
        through ``heads.CommittedCopies.relay`` (the same checks as every other source copy:
        this partition's source-proj election, lineage, policy, predecessor, exact payload).
        A refusal is recorded and never ends the caller's own work.
        """
        try:
            from mesh.control.heads import CommittedCopies
            dest = self.members_partition if partition is None else partition
            source_partition = S.Partition(self.binding["run_id"], "relays")
            for hint in sorted(self._hint_rows(source_partition, "relay/"), key=lambda row: row.key):
                ident = (dest.label, hint.key)
                if self._copy_tokens.get(ident) == hint.mod_revision:
                    continue
                suffix = source_partition.suffix_of(hint.key)
                row, _ = self.store.get(source_partition.key(suffix))
                if row is None:
                    continue
                relay = S.RELAY_RECORD.decode(row.value)
                peer = relay["peer_id"]
                key = "relay-copy/" + peer.hex()
                old_row, _ = self.store.get(dest.key(key))
                if old_row is None:
                    self._copy_tokens[ident] = row.mod_revision
                    continue                         # no copy here (a relay admitted after genesis)
                old = P.SOURCE_COPY.decode(old_row.value)
                payload_cid = ids.cid(row.value)
                if old["payload_cid"] == payload_cid:
                    self._copy_tokens[ident] = row.mod_revision
                    continue
                self.sink.put(payload_cid, row.value)
                eff_gen = relay["term"]
                eff_rev = row.mod_revision
                dependencies = ids.cid(cbor.encode([]))
                if (
                    relay["status"] == "active"
                    and (
                        self._relay_cert_renewal_sealed()
                        or self._control_member_cert_renewal_sealed()
                        or self._head_signer_replacement_sealed()
                    )
                ):
                    erow, _ = self.store.get(source_partition.key("relay-eligibility/" + peer.hex()))
                    if erow is not None:
                        se = S.RELAY_ELIGIBILITY_SOURCE.decode(erow.value)
                        if int(se["term"]) == int(relay["term"]):
                            eff_gen = int(se["source_generation"])
                            eff_rev = int(se["source_revision"])
                            dependencies = bytes(se["dependencies"])
                            self._publication_blob(dependencies)
                value = dict(
                    v=1, term=old["term"] + 1, copy_kind="relay", source_domain="relays", source_partition="0",
                    source_lineage=self.binding["lineage_id"], source_generation=eff_gen,
                    source_revision=eff_rev, payload_cid=payload_cid,
                    payload_digest=ids.sha256(row.value), dependencies=dependencies,
                )
                value["decision_digest"] = source_copy_digest(value)
                raw = P.SOURCE_COPY.encode(value)
                origin = dict(domain="relays", partition="0", lineage_id=self.binding["lineage_id"],
                              generation=eff_gen, revision=eff_rev,
                              decision_digest=value["decision_digest"], dependencies=dependencies)
                canonical_origin = cbor.decode(cbor.encode(origin))

                def verify(payload, key=key, raw=raw, origin=canonical_origin, row=row, suffix=suffix):
                    current, _ = self.store.get(source_partition.key(suffix))
                    return (current is not None and current.mod_revision == row.mod_revision
                            and current.value == row.value and payload["key"] == key
                            and payload["value"] == raw and payload["source"] == origin)

                copies = CommittedCopies(self.store, dest, self.binding, self.ro, leader=guard,
                                         verify_source=verify, read_blob=self._publication_blob,
                                         supported_run_versions=(self.ro["v"],))
                out = copies.relay(peer, raw, source=origin)
                if out.ok:
                    self._copy_tokens[ident] = row.mod_revision
                    self.composition.projection_refusals.pop(ident, None)
                    log.info("MEMBER_RELAY_COPY_REFRESHED partition=%s peer=%s source_revision=%d status=%s term=%d",
                             dest.label, peer.hex()[:16], row.mod_revision, relay["status"], relay["term"])
                else:
                    self.composition.projection_refusals[ident] = (out.status.name, str(out.detail))
                    log.warning("MEMBER_RELAY_COPY_REFUSED partition=%s peer=%s status=%s detail=%s",
                                dest.label, peer.hex()[:16], out.status.name, out.detail)
        except Exception as exc:       # never end the projector's own loop
            log.warning("MEMBER_RELAY_COPY_REFRESH_FAILED %s: %s", type(exc).__name__, exc)

    def _project_relay_copy(self, partition, projection, hint):
        source_partition = S.Partition(self.binding["run_id"], "relays")
        ident = (partition.label, hint.key)
        if self._copy_tokens.get(ident) == hint.mod_revision:
            return
        suffix = source_partition.suffix_of(hint.key)
        source = T.read(self.store, source_partition, ["lineage", suffix])
        if source.decoded("lineage", S.LINEAGE_BINDING) != self.binding:
            raise DynError(D.REFUSED_BINDING)
        row = source.get(suffix)
        if row is None:
            return
        relay = S.RELAY_RECORD.decode(row.value)
        key = "relay-copy/" + relay["peer_id"].hex()
        old_row, _ = self.store.get(partition.key(key))
        old = P.SOURCE_COPY.decode(old_row.value) if old_row else None
        eff_gen = relay["term"]
        eff_rev = row.mod_revision
        dependencies = ids.cid(cbor.encode([]))
        elig_aligned = False
        if (
            relay["status"] == "active"
            and (
                self._relay_cert_renewal_sealed()
                or self._control_member_cert_renewal_sealed()
                or self._head_signer_replacement_sealed()
            )
        ):
            erow, _ = self.store.get(source_partition.key("relay-eligibility/" + relay["peer_id"].hex()))
            if erow is not None:
                se = S.RELAY_ELIGIBILITY_SOURCE.decode(erow.value)
                if int(se["term"]) == int(relay["term"]):
                    eff_gen = int(se["source_generation"])
                    eff_rev = int(se["source_revision"])
                    dependencies = bytes(se["dependencies"])
                    self._publication_blob(dependencies)
                    elig_aligned = True
        if old and old["source_revision"] >= eff_rev:
            self._copy_tokens[ident] = row.mod_revision
            return
        self.sink.put(ids.cid(row.value), row.value)
        digest = ids.sha256(row.value)
        value = dict(
            v=1,
            term=old["term"] + 1 if old else 1,
            copy_kind="relay",
            source_domain="relays",
            source_partition="0",
            source_lineage=self.binding["lineage_id"],
            source_generation=eff_gen,
            source_revision=eff_rev,
            payload_cid=ids.cid(row.value),
            payload_digest=digest,
            dependencies=dependencies,
        )
        # B1.5.4: share the consumer's canonical SourceCopy preimage.
        value["decision_digest"] = source_copy_digest(value)
        cursor_digest = value["decision_digest"] if elig_aligned else digest

        def verify(payload):
            return (
                payload["value"] == value
                and payload["source_digest"] == cursor_digest
                and payload["source_revision"] == eff_rev
                and payload["dependencies"] == dependencies
            )

        out = projection.import_copy(
            key,
            value,
            schema=P.SOURCE_COPY,
            source_domain="relays",
            source_generation=eff_gen,
            source_revision=eff_rev,
            source_digest=cursor_digest,
            dependencies=dependencies,
            verify=verify,
        )
        if not out.ok:
            raise DynError(out.status)
        self._copy_tokens[ident] = row.mod_revision


    def _hint_rows(self, partition, prefix):
        cache = self.caches[partition.domain]
        if cache.ready.is_set():
            _, rows = cache.snapshot()
            return [r for k, r in rows.items() if k.startswith(partition.key(prefix))]
        return self.store.range_prefix(partition.key(prefix))[0]

    def _head_change_token(self, *, revision=0):
        # Bounded source-prefix key/revision reads, excluding receipts and archives.
        prefixes = {
            (d, prefix)
            for _, (domains, prefix) in heads.SNAPSHOT_SOURCES.items()
            for d in domains
        }
        prefixes.update(
            {
                ("ownership", "head/"),
                ("relays", "relay/"),
                ("services", "order/"),
                ("services", "control/"),
                ("services", "cluster/membership"),
                ("services", "policy"),
            }
        )
        if heads.legacy_grants_cut_enabled(self.ro):
            prefixes.add(("grants", "range/"))
        if self.ro['v']==2 and 'cpu_ownership' in self.ro:
            # These v2 owning rows are exported in the combined snapshot,
            # outside the classic SNAPSHOT_SOURCES vectors above.
            prefixes.update({('grants','cpu-progress/'),
                ('ownership','cpu-work-batch/'),('services','cpu-work-batch/')})
            if self.ro.get('cpu_lifecycle',{}).get('v') == 2:
                from mesh.control.services.cpu_screen import KEY as screen_key
                # Renewal changes T03's pinned cursor without changing an
                # ownership term. Include the original subjects in the token
                # read at the same revision as the other publication sources.
                prefixes.update(('ownership', 'source/member/'+subject['participant_id'])
                                for subject in self.ro['cpu_execution']['subjects'])
                prefixes.update({('services','productive-work/'),('services','cpu-faa-work-cert/'),
                    ('services','faa-admit/'),('ownership',screen_key),('services',screen_key),
                    ('members','capacity-reservation/'),('members','terminal-slot/'),
                    ('members','revoke/'),('members','cpu-departure-proof/')})
        rev = revision or self.store.revision()
        token = []
        by_partition = {}
        for domain, suffix in sorted(prefixes):
            key = S.Partition(self.binding["run_id"], domain).key(suffix)
            by_partition.setdefault(domain, []).append(key)
        from mesh.control import wide_area as _wide_area
        if _wide_area.value(self.ro, "head_reads_together"):
            # Sealed: the prefixes of every partition in one request (the same keys at the same revision;
            # the token is sorted below), with pages of 2,048 keys instead of 128.
            token.extend(self.store.prefix_key_revisions(
                [key for keys in by_partition.values() for key in keys], revision=rev, page=2048,
                max_ops=self.ro["limits"]["max_txn_ops"],
                max_request_bytes=self.ro["limits"]["max_request_bytes"]))
            by_partition = {}
        for keys in by_partition.values():
            token.extend(self.store.prefix_key_revisions(
                keys, revision=rev, page=128, max_ops=self.ro["limits"]["max_txn_ops"],
                max_request_bytes=self.ro["limits"]["max_request_bytes"]))
        if (self.ro['v']==2 and 'cpu_ownership' in self.ro
                and self.ro.get('cpu_lifecycle',{}).get('v')==2):
            # The unchanged-source gate runs BEFORE the terminal-edge hint.
            # T25 changes these owning records without changing a classic
            # snapshot prefix. Include their actual revisions at THIS same
            # MVCC cut so a genuine canonical round cannot look unchanged.
            # FAA0 remains outside this hint, preserving genesis seed pacing.
            keys={self.services_partition.key('faa/'+name):name for name in ('indexer','router')}
            rows,_=self.store.get_many([*keys, *self._terminal_r1_keys],revision=rev)
            if self._terminal_r1_keys and all(self._final_r1(rows[key], pid) for key, pid in self._terminal_r1_keys.items()):
                # Compare the original rank value at this MVCC cut. Later
                # renewals of the same terminal heartbeat do not change it.
                token.extend((key, S.cpu_qualification_steps(self.ro)) for key in self._terminal_r1_keys)
            for key,name in keys.items():
                row=rows[key]
                if row is None:continue
                record=S.FAA_RECORD_V2.decode(row.value)
                M.require(S.binding_of(record)==S.binding_of(self.binding)
                    and record['name']==name,D.REFUSED_BINDING)
                if record['version']==0:continue
                M.require((record['term'],record['version'],record['round'],record['settlement'])
                    ==(2,1,1,'canonical'),D.REFUSED_BINDING)
                token.append((row.key,row.mod_revision))
        return tuple(sorted(token))

    def _head_refresh_interval(self):
        """Schedule a fresh signed source for the finite CPU preparation currently eligible."""
        if (self.ro['v'] != 2 or self.ro.get('execution_profile') not in ('cpu', 'sim')
                or 'cpu_ownership' not in self.ro or self.acceptor.adopted is None):
            return 10000
        accepted = self.acceptor.adopted
        cached = getattr(self, '_cpu_preparation_interval', None)
        if cached is not None and cached[0] == accepted.head_cid:
            return cached[1]
        from mesh.control.services.cpu_screen import KEY
        home = S.ownership_home(self.ro, self.plan.route_spec, 0)
        bundle = S.HEAD_BUNDLE.decode(self.sink.required_get(accepted.head['head_bundle_cid']))
        rows = cbor.decode(self.sink.required_get(bundle['snapshot_cid']))
        subjects = {S.rest('cpu-progress', s['participant_id'], 1): s['participant_id']
                    for s in self.ro['cpu_execution']['subjects']}
        progress = {}
        screen = set()
        head = None
        from mesh.runtime.cpu_faa_work import KERNELS
        admissions = {S.rest('faa-admit', name, pid, 1, 1) for name in KERNELS for pid in subjects.values()}
        admitted = set()
        for row in rows:
            part = row['domain'], row['partition']
            key = row['k']
            if part == ('services', '0') and key in admissions:
                admitted.add(key)
            if part == ('grants', '0') and key in subjects:
                work = S.CPU_WORK_PROGRESS.decode(row['row'])
                M.require(S.binding_of(work) == S.binding_of(self.binding)
                    and (work['participant_id'], work['incarnation']) == (subjects[key], 1), D.REFUSED_BINDING)
                progress[key] = work['capture_seq']
            elif part == ('ownership', home):
                if key == 'head/0':
                    head = EXPERT_HEAD.decode(row['row'])
                elif key in (KEY, 'source/' + KEY):
                    screen.add(key)
        steps = S.cpu_qualification_steps(self.ro)
        submit = self.ro['limits']['rpc_submit_deadline_ms']
        interval = 10000
        if any(seq in (3, steps) for seq in progress.values()):
            interval = submit
        # Both G4s and the original T58 screen have reached this accepted E1.
        # The final physical contribution needs a three-relay export younger
        # than half its submit window. Waiting an entire submit window to
        # START the next T43 leaves several seconds with no fundable source.
        if (steps == 4 and self.ro.get('cpu_lifecycle', {}).get('v') == 2
                and progress.keys() == subjects.keys() and set(progress.values()) == {4}
                and head is not None and (head['block'], head['term'], head['fold_seq']) == (0, 1, 1)
                and len(screen) == 2):
            interval = submit // 2
        # The complete founding admission cohort is accepted and every rank
        # has finished training: both candidate uploads must now be funded
        # from a signed head younger than half a submit window. A trainer
        # that reaches that gate later than this, after the round and its
        # physical proofs, can only await an actual successor. An idle full
        # submit interval then costs it one whole extra publication from its
        # numerical watchdog. Admissions leave the accepted cut with their
        # canonical rounds, which restores the ordinary interval. This is
        # scheduling only; no funding, freshness or send check is changed.
        if (self.ro.get('cpu_lifecycle', {}).get('v') == 2 and admitted == admissions
                and progress.keys() == subjects.keys() and set(progress.values()) == {steps}):
            interval = min(interval, submit // 2)
        self._cpu_preparation_interval = accepted.head_cid, interval
        return interval

    def _cpu_terminal_head_pending(self,*,accepted=None):
        """Priority hint for finite CPU terminal edges, never authority.

        Trainers need accepted G receipts, source imports, N admissions and
        complete canonical FAA rounds, beyond quorum row observations. Do not spend their numerical watchdog in
        successive ordinary source-coalescing intervals. Publication still
        imports/verifies the complete original cut and compares its lease.
        """
        if self.ro['v']!=2 or 'cpu_ownership' not in self.ro:
            return False
        subjects=self.ro['cpu_execution']['subjects']
        M.require(0<len(subjects)<=8,D.REFUSED_LIMIT)
        selected={}
        transfer_key=None
        for subject in subjects:
            pid=subject['participant_id']
            selected['grants','0',S.rest('cpu-progress',pid,1)]=(S.CPU_WORK_PROGRESS,pid)
            for domain in ('ownership','services'):
                selected[domain,'0',S.rest('cpu-work-batch',pid,1)]=(S.CPU_WORK_BATCH,pid)
        if self.ro.get('cpu_lifecycle',{}).get('v') == 2:
            # Each actual batch determines two finite FAA work IDs and two
            # original N admissions. Both need an accepted head for their
            # consumers; unrelated churn must not consume another interval.
            from mesh.runtime.cpu_faa_work import work_identity,KERNELS
            from mesh.control.services.cpu_screen import KEY as screen_key
            home = S.ownership_home(self.ro, self.plan.route_spec, 0)
            selected['ownership', home, 'head/0'] = (EXPERT_HEAD, None)
            transfer_key=('ownership',home,'xfer/0')
            selected[transfer_key]=(XFER_V2,None)
            for domain in ('ownership', 'services'):
                selected[domain,'0',screen_key] = (S.CPU_SCREEN_CUT,None)
                selected[domain,'0','source/'+screen_key] = (M.PROJECTION_CURSOR,None)
            for name in KERNELS:
                selected['services','0','faa/'+name]=(S.FAA_RECORD_V2,name)
            batches={self.services_partition.key(S.rest('cpu-work-batch',subject['participant_id'],1)):
                subject['participant_id'] for subject in subjects}
            rows,_=self.store.get_many(list(batches))
            for absolute,pid in batches.items():
                row=rows[absolute]
                if row is None:continue
                batch=S.CPU_WORK_BATCH.decode(row.value)
                M.require(S.binding_of(batch)==S.binding_of(self.binding)
                    and (batch['participant_id'],batch['incarnation'])==(pid,1),D.REFUSED_BINDING)
                for name in KERNELS:
                    wid=work_identity(self.ro,name,pid,batch['work_cids'])
                    selected['services','0','productive-work/'+wid.hex()]=(S.PRODUCTIVE_WORK_EVIDENCE_V2,pid)
                    selected['services','0',S.rest('faa-admit',name,pid,1,1)]=(S.FAA_ADMISSION_V2,pid)
        # A caller scheduling its first lock turn can inspect the immutable
        # previously adopted bytes. This is only a queue hint; its following
        # authority operation must obtain and verify the actual current cut.
        if accepted is None:accepted=self.current_head()
        cached=getattr(self,'_cpu_terminal_head_rows',None)
        if cached is None or cached[0]!=accepted.head_cid:
            raw=self.sink.required_get(accepted.head['head_bundle_cid'])
            M.require(type(raw) is bytes,D.RETRY_UNAVAILABLE)
            bundle=S.HEAD_BUNDLE.decode(raw)
            raw=self.sink.required_get(bundle['snapshot_cid'])
            M.require(type(raw) is bytes,D.RETRY_UNAVAILABLE)
            rows=cbor.decode(raw)
            S.snapshot_bytes(rows)
            published={(r['domain'],r['partition'],r['k']):r['row'] for r in rows
                if (r['domain'],r['partition'],r['k']) in selected
                or (r['domain']=='ownership' and (r['k'] in ('own/0','xfer/0')
                    or r['k'].startswith(('terminal-slot/','source/member/'))))
                or (r['domain']=='members' and r['k'].startswith(
                    ('sess/', 'fence/', 'capacity-reservation/', 'terminal-slot/', 'source/terminal-slot/',
                     'revoke/', 'cpu-retire-request/', 'cpu-departure-proof/')))}
            self._cpu_terminal_head_rows=(accepted.head_cid,published)
        else:published=cached[1]
        if self._terminal_r1_notified:
            prior = [published.get(('members', '0', 'sess/'+pid)) for pid in self._terminal_r1_keys.values()]
            if (all(raw is not None for raw in prior)
                    and any(M.SESSION_RECORD.decode(raw)['rank_progress'] != [S.cpu_qualification_steps(self.ro)]
                            for raw in prior)
                    and self._final_r1_pair_watched()):
                return True
        if transfer_key is not None:
            base=published.get(('ownership',home,'head/0'))
            if transfer_key in published or base is None or EXPERT_HEAD.decode(base)['fold_seq']!=2:
                del selected[transfer_key]
        keys={S.Partition(self.binding['run_id'],d,p).key(k):(d,p,k) for d,p,k in selected}
        rows,_=self.store.get_many(list(keys))
        # The explicit founding ceremony prepares N from the entire work
        # cohort. A partial work import cannot unblock that consumer. Giving
        # it terminal priority instead moves native floors while its sibling
        # still resolves an ORIGINAL physical import window. Coalesce only
        # this scheduling hint until both kernels of every subject exist.
        # Normal freshness refreshes and policy/fence edges still publish;
        # the eventual publication and every send repeat all original guards.
        cohort_work_ready=True
        pending_batch_domains=set()
        cohort_admission_ready=True
        cohort_round_ready=True
        if (self.ro.get('bootstrap_contributors_cid') is not None
                and self.ro.get('cpu_lifecycle',{}).get('v')==2):
            work_keys=[absolute for absolute,key in keys.items()
                if selected[key][0] is S.PRODUCTIVE_WORK_EVIDENCE_V2]
            cohort_work_ready=(len(work_keys)==2*len(subjects)
                and all(rows[absolute] is not None for absolute in work_keys))
            # Group T58 imports by the numerical boundary their consumer needs.
            # The original profile shares G3 across both domains. In the later
            # profile, services must publish G3 before either rank can earn G4.
            batch_groups={}
            for domain in ('services','ownership'):
                generation=S.cpu_batch_steps(self.ro,domain)
                batch_groups.setdefault(generation,[]).append(domain)
            for domains in batch_groups.values():
                batch_keys=[absolute for absolute,key in keys.items()
                    if key[0] in domains and selected[key][0] is S.CPU_WORK_BATCH]
                if len(batch_keys)!=len(domains)*len(subjects) or any(rows[k] is None for k in batch_keys):
                    pending_batch_domains.update(domains)
            # Canonical rounds consume the entire founding admission set.
            # A partial N effect cannot unblock them; moving native floors
            # immediately instead competes with its siblings' ORIGINAL N
            # windows. This coalesces only the terminal scheduling hint.
            admission_keys=[absolute for absolute,key in keys.items()
                if selected[key][0] is S.FAA_ADMISSION_V2]
            cohort_admission_ready=(len(admission_keys)==2*len(subjects)
                and all(rows[absolute] is not None for absolute in admission_keys))
            # Only BOTH committed founding rounds can unblock exact install.
            # A partial T25 must not move native floors during its sibling's
            # original commit. This is a scheduling hint, never authority.
            round_keys=[absolute for absolute,key in keys.items()
                if selected[key][0] is S.FAA_RECORD_V2]
            cohort_round_ready=(len(round_keys)==2 and all(rows[absolute] is not None
                and S.FAA_RECORD_V2.decode(rows[absolute].value)['version']==1 for absolute in round_keys))
        for absolute,key in keys.items():
            row=rows[absolute]
            if row is None or published.get(key)==row.value:continue
            schema,pid=selected[key]
            if schema is XFER_V2:
                # Both ranks need the first committed T13 in a head before
                # they can seal or install. Use the existing terminal cadence
                # only for the handoff that cites their accepted trained E2.
                base=published['ownership',key[1],'head/0']
                if self._starts_trained_handoff(XFER_V2.decode(row.value), base):
                    return True
                continue
            if schema is EXPERT_HEAD:
                # Both installs wait for the committed E2 successor of their
                # accepted E1. Only schedule the full guarded publication.
                base = published.get(key)
                head = EXPERT_HEAD.decode(row.value)
                if (base is not None and (head['block'], head['term'], head['fold_seq']) == (0, 1, 2)
                        and head['previous_head_digest'] == ids.sha256(base)):
                    previous = EXPERT_HEAD.decode(base)
                    if (previous['block'], previous['term'], previous['fold_seq']) == (0, 1, 1):
                        return True
                continue
            if schema is M.PROJECTION_CURSOR:
                continue  # Its owning screen checks the pair below.
            if schema is S.CPU_SCREEN_CUT:
                # The rank needs the first T58 screen and cursor in one
                # accepted cut. Later R1 refreshes use ordinary coalescing.
                # A services screen cannot unblock N before all admissions.
                if key in published:
                    continue
                if key[0]=='services':
                    admissions = [k for k, (codec, _) in selected.items() if codec is S.FAA_ADMISSION_V2]
                    if (len(admissions) != 2*len(subjects) or not cohort_admission_ready
                            or any(k not in published for k in admissions)):
                        continue
                cursor = rows[S.Partition(self.binding['run_id'], key[0]).key('source/'+key[2])]
                if cursor is None or cursor.mod_revision != row.mod_revision:
                    continue
                screen = schema.decode(row.value)
                proof = M.PROJECTION_CURSOR.decode(cursor.value)
                if (S.binding_of(screen)==S.binding_of(self.binding)
                        and proof['source_generation']==proof['floor_generation']==screen['source_generation']
                        and proof['source_lineage']==screen['lineage_id'] and proof['source_partition']=='0'
                        and all(proof[k]==screen[k] for k in ('source_revision','source_digest','dependencies'))):
                    return True
                continue
            value=schema.decode(row.value)
            M.require(S.binding_of(value)==S.binding_of(self.binding),D.REFUSED_BINDING)
            if schema is S.FAA_RECORD_V2:
                M.require(value['name']==pid and key[2]=='faa/'+pid,D.REFUSED_BINDING)
                if value['version']==0:continue  # Keep GENESIS seed pacing unchanged.
                M.require((value['term'],value['version'],value['round'],value['settlement'])
                    ==(2,1,1,'canonical'),D.REFUSED_BINDING)
                if not cohort_round_ready:continue
            elif schema is S.FAA_ADMISSION_V2:
                M.require((value['contributor_pid'],value['contributor_inc'],value['seq'],value['base_version'])
                    ==(pid,1,1,0) and key[2]==S.rest('faa-admit',value['name'],pid,1,1),D.REFUSED_BINDING)
            else:
                M.require((value['participant_id'],value['incarnation'])==(pid,1),D.REFUSED_BINDING)
            if schema is S.CPU_WORK_BATCH and key[0] in pending_batch_domains:
                continue
            if schema is S.PRODUCTIVE_WORK_EVIDENCE_V2 and not cohort_work_ready:
                continue
            if schema is S.FAA_ADMISSION_V2 and not cohort_admission_ready:
                continue
            if schema is not S.CPU_WORK_PROGRESS or value['capture_seq'] in (3, S.cpu_qualification_steps(self.ro)):
                return True
        if self.ro.get('cpu_lifecycle',{}).get('v')==2:
            if transfer_key in selected and self._cpu_handoff_reservations_pending(published):
                return True
            return self._cpu_handoff_effect_pending(published,home)
        return False

    def _starts_trained_handoff(self, transfer, head):
        donor = self.ro['cpu_ownership']['initial_holder']
        subjects = self.ro['cpu_execution']['subjects']
        return (transfer['kind'] == 'handoff' and transfer['status'] == 'OPEN'
                and transfer['attempt_active'] and transfer['block'] == 0
                and (transfer['from_pid'], transfer['from_inc']) == (donor, 1)
                and transfer['to_inc'] == 1 and transfer['to_pid'] != donor
                and transfer['to_pid'] in {s['participant_id'] for s in subjects}
                and transfer['cut_fold_seq'] == 2 and transfer.get('head_digest') == ids.sha256(head))

    def _cpu_handoff_reservations_pending(self, published, *, quorum=False, check_open=True):
        # T58 needs the donor and target T-11.R rows for the same attempt. Its
        # guarded projection still reads both receipts and counters from the
        # signed successor. A partial pair cannot release the projector.
        donor = self.ro['cpu_ownership']['initial_holder']
        subjects = {s['participant_id'] for s in self.ro['cpu_execution']['subjects']}
        members = self.members_partition
        reservations = {}
        candidates = (self.store.range_prefix(members.key('capacity-reservation/'))[0]
                      if quorum else self._hint_rows(members, 'capacity-reservation/'))
        for row in candidates:
            value = M.CAPACITY_RESERVATION.decode(row.value)
            pid, role, attempt = value['participant_id'], value['slot_kind'], value['workflow_id']
            if (value['state'] != 'RESERVED' or value['block'] != 0 or value['incarnation'] != 1
                    or pid not in subjects or role != ('donor' if pid == donor else 'target')
                    or not ids.is_hex32(attempt) or value['reservation_id'] != role + '-' + attempt):
                continue
            key = S.rest('capacity-reservation', pid, value['reservation_id'])
            if row.key == members.key(key):
                reservations.setdefault(attempt, {})[role] = published.get(('members', '0', key)) != row.value
        pairs = {attempt: roles for attempt, roles in reservations.items() if len(roles) == 2}
        if any(any(changed.values()) for changed in pairs.values()):
            return True
        if not quorum or not pairs or not check_open:
            return False
        # An already-exported pair can acquire its guarded T13 while this
        # snapshot is imported. Check its actual attempt and selected E2.
        home = S.ownership_home(self.ro, self.plan.route_spec, 0)
        row, _ = self.store.get(S.Partition(self.ro['run_id'], 'ownership', home).key('xfer/0'))
        if row is None:
            return False
        transfer = XFER_V2.decode(row.value)
        return (transfer['attempt_id'] in pairs
                and self._starts_trained_handoff(transfer, published['ownership', home, 'head/0']))

    def _handoff_allocation_check(self, rows, revision):
        home = S.ownership_home(self.ro, self.plan.route_spec, 0)
        selected = {}
        trained = False
        for row in rows:
            domain, partition, key = row['domain'], row['partition'], row['k']
            if (domain, partition) == ('ownership', home):
                if key == 'xfer/0':
                    transfer = S.ownership_schema('xfer', self.ro).decode(row['row'])
                    if (transfer['kind'], transfer['cut_fold_seq'], transfer['status'], transfer['attempt_active']) != (
                            'handoff', 2, 'DONE', False):
                        return None

                    def check_departure():
                        if self._departure_changed_during_export(rows, revision):
                            raise _HandoffSourceAdvanced
                    return check_departure
                if key == 'head/0':
                    head = EXPERT_HEAD.decode(row['row'])
                    trained = (head['block'], head['term'], head['fold_seq']) == (0, 1, 2)
            elif (domain, partition) == ('members', '0') and key.startswith('capacity-reservation/'):
                selected[domain, partition, key] = row['row']
        if not trained:
            return None

        def check():
            if self._cpu_handoff_reservations_pending(selected, quorum=True, check_open=False):
                raise _HandoffSourceAdvanced
        return check

    def _fourth_step_changed_during_export(self, rows, revision):
        # The donor waits on the receiver's signed G4. Both reports then
        # feed the ownership screen. An import that still contains G3 can
        # finish after either G4 commits, even before the local grants watch.
        if S.cpu_qualification_steps(self.ro) != 4:
            return False
        grants = S.Partition(self.ro['run_id'], 'grants', '0')
        subjects = {S.rest('cpu-progress', s['participant_id'], 1): s['participant_id']
                    for s in self.ro['cpu_execution']['subjects']}
        pending = {}
        for row in rows:
            if (row['domain'], row['partition']) == ('grants', '0') and row['k'] in subjects:
                previous = S.CPU_WORK_PROGRESS.decode(row['row'])
                if previous['capture_seq'] == 3:
                    pending[grants.key(row['k'])] = subjects[row['k']]
        if not pending:
            return False
        current, _ = self.store.get_many(list(pending))
        for key, pid in pending.items():
            row = current[key]
            if row is not None and row.mod_revision > revision:
                progress = S.CPU_WORK_PROGRESS.decode(row.value)
                if (S.binding_of(progress) == S.binding_of(self.binding)
                        and (progress['participant_id'], progress['incarnation'], progress['capture_seq']) == (pid, 1, 4)):
                    return True
        return False

    def _handoff_changed_during_export(self, rows):
        # Between trained E2 and T13, T58 needs the exact pair in one signed
        # head. A members watch can still be behind both committed T-11.Rs.
        home = S.ownership_home(self.ro, self.plan.route_spec, 0)
        published = {}
        trained = False
        transfer = owner = None
        for row in rows:
            domain, partition, key = row['domain'], row['partition'], row['k']
            if (domain, partition) == ('ownership', home):
                if key == 'xfer/0':
                    transfer = S.ownership_schema('xfer', self.ro).decode(row['row'])
                elif key == 'own/0':
                    owner = row['row']
                elif key == 'head/0':
                    head = EXPERT_HEAD.decode(row['row'])
                    trained = (head['block'], head['term'], head['fold_seq']) == (0, 1, 2)
                    published[domain, partition, key] = row['row']
                elif key.startswith(('terminal-slot/','source/member/')):
                    published[domain, partition, key] = row['row']
            elif (domain, partition) == ('members', '0') and key.startswith(
                    ('fence/', 'capacity-reservation/', 'terminal-slot/', 'source/terminal-slot/')):
                published[domain, partition, key] = row['row']
        if transfer is not None:
            if (transfer['kind'], transfer['cut_fold_seq'], transfer['status'], transfer['attempt_active']) == (
                    'handoff', 2, 'DONE', False):
                # Both T58 imports may commit after the selected DONE snapshot.
                return self._cpu_departure_slots_pending(published, home, transfer['attempt_id'])
            # Seal and Activate can commit while the selected snapshot is being
            # imported. T43 can still reselect before allocating its identity.
            return self._open_handoff_advanced(transfer, owner, home)
        return trained and self._cpu_handoff_reservations_pending(published, quorum=True)

    def _cpu_handoff_effect_pending(self,published,home):
        """Schedule a signed head when the accepted trained handoff advances."""
        original=published.get(('ownership',home,'xfer/0'))
        if original is None:return False
        transfer=S.ownership_schema('xfer',self.ro).decode(original)
        if (transfer['kind'], transfer['cut_fold_seq'], transfer['status'], transfer['attempt_active']) == (
                'handoff', 2, 'DONE', False):
            return (self._cpu_departure_slots_pending(published, home, transfer['attempt_id'])
                    or self._cpu_departure_complete_pending(published, transfer)
                    or self._cpu_departure_proof_pending(published, transfer))
        return self._open_handoff_advanced(transfer, published.get(('ownership', home, 'own/0')), home)

    def _open_handoff_advanced(self, transfer, previous_raw, home):
        from mesh.runtime.owner_assignment import OWN_ROW
        if (transfer['kind'], transfer['cut_fold_seq'], transfer['status'], transfer['attempt_active']) != (
                'handoff', 2, 'OPEN', True):
            return False
        if previous_raw is None:return False
        previous=OWN_ROW.decode(previous_raw)
        if (previous.get('xfer_attempt')!=transfer['attempt_id'] or
                previous['state'] not in ('HANDOFF','SEALED')):return False
        key=S.Partition(self.ro['run_id'],'ownership',home).key('own/0')
        row,_=self.store.get(key)
        if row is None or row.value==previous_raw:return False
        current=OWN_ROW.decode(row.value)
        if (current['block'],current['term'])!=(0,previous['term']+1):return False
        holder=(current['holder_pid'],current['holder_inc'])
        if previous['state']=='HANDOFF':
            return (current['state']=='SEALED' and current.get('xfer_attempt')==transfer['attempt_id']
                and holder==(transfer['from_pid'],transfer['from_inc']) and 'retained_manifest_cid' in current)
        return (current['state']=='ACTIVE' and holder==(transfer['to_pid'],transfer['to_inc'])
            and 'xfer_attempt' not in current and 'manifest_cid' in transfer
            and current.get('retained_manifest_cid')==transfer['manifest_cid'])

    def _cpu_departure_slots_pending(self, published, home, attempt):
        # T11.R is driven by the members election as soon as T58 imports
        # the terminal slots. A slots-only urgent head can invalidate that
        # very release. Ordinary freshness publication remains independent.
        from mesh.runtime.cpu_departure import terminal_release_matches
        source = self.members_partition
        required = []
        for role in ('donor', 'target'):
            rid = role+'-'+attempt
            key = 'terminal-slot/'+rid
            raw = published.get(('ownership', home, key))
            if raw is None:
                return False
            terminal = M.TERMINAL_SLOT.decode(raw)
            reservation = S.rest('capacity-reservation',terminal['participant_id'],rid)
            required.append((key,raw,terminal,reservation))

        def released(raw, terminal):
            return raw is not None and terminal_release_matches(M.CAPACITY_RESERVATION.decode(raw),terminal)

        if all(published.get(('members','0',key)) == raw and ('members','0','source/'+key) in published
               and released(published.get(('members','0',reservation)),terminal)
               for key,raw,terminal,reservation in required):
            participants = [terminal['participant_id'] for _,_,terminal,_ in required]
            return self._retirement_members_advanced(published, home, participants)
        paths = [source.key(suffix) for key,_,_,reservation in required
                 for suffix in (key,'source/'+key,reservation)]
        rows, _ = self.store.get_many(paths)
        for key,raw,terminal,reservation in required:
            slot, cursor, cap = (rows[source.key(suffix)] for suffix in (key,'source/'+key,reservation))
            if (slot is None or cursor is None or slot.value != raw or slot.mod_revision != cursor.mod_revision
                    or cap is None or not released(cap.value,terminal)):
                return False
        return True

    def _retirement_members_advanced(self, published, home, participants):
        # T03 pins both ownership member projections to its signed head. A
        # renewal after the released reservations can supersede that head
        # before the donor's original Ack arrives. Publish the actual new
        # projection while its five-second frame can still use the successor.
        fence = S.rest('fence', participants[0], 1)
        if ('members', '0', fence) in published:
            return False
        ownership = S.Partition(self.ro['run_id'], 'ownership', home)
        pairs = [('src/member/'+pid, 'source/member/'+pid) for pid in participants]
        fence_key = self.members_partition.key(fence)
        paths = [ownership.key(key) for pair in pairs for key in pair]
        current, _ = self.store.get_many([fence_key, *paths])
        if current[fence_key] is not None:
            return False
        for pid, (marker_key, cursor_key) in zip(participants, pairs):
            prior = published.get(('ownership', home, cursor_key))
            marker, cursor = (current[ownership.key(key)] for key in (marker_key, cursor_key))
            if (prior is None or marker is None or cursor is None or prior == cursor.value
                    or marker.mod_revision != cursor.mod_revision):
                continue
            old = M.PROJECTION_CURSOR.decode(prior)
            new = M.PROJECTION_CURSOR.decode(cursor.value)
            source = M.SOURCE_MEMBER.decode(marker.value)
            if ((source['participant_id'], source['incarnation'], source['status']) == (pid, 1, 'live')
                    and new['source_revision'] > old['source_revision']
                    and all(new[key] == source[key] for key in
                            ('source_revision','source_generation','source_digest','heartbeat_seq','fresh_until'))):
                return True
        return False

    def _cpu_departure_complete_pending(self, published, transfer):
        # The target can sign only after a head carries T06. At COMPLETE the
        # ordinary pending-revocation priority no longer applies.
        for row in self._hint_rows(self.members_partition, 'revoke/'):
            record = M.SUPERSESSION_RECORD.decode(row.value)
            if ((record['participant_id'], record['old_inc'], record['stage'])
                    != (transfer['from_pid'], transfer['from_inc'], 'COMPLETE')):
                continue
            key = S.rest('revoke', record['revoke_id'])
            if (row.key == self.members_partition.key(key)
                    and record['ack_count'] == record['destination_count']
                    and published.get(('members', '0', key)) != row.value):
                return True
        return False

    def _departure_changed_during_export(self, rows, revision):
        donor = self.ro['cpu_ownership']['initial_holder']
        revoke_id = None
        terminal_source = False
        for row in rows:
            if (row['domain'], row['partition']) != ('members', '0'):
                continue
            if row['k'].startswith('source/terminal-slot/donor-'):
                terminal_source = True
            if not row['k'].startswith('revoke/'):
                continue
            before = M.SUPERSESSION_RECORD.decode(row['row'])
            if ((before['participant_id'], before['old_inc']) != (donor, 1)
                    or row['k'] != S.rest('revoke', before['revoke_id'])):
                continue
            if before['stage'] == 'COMPLETE':
                # The target may have committed its proof since this COMPLETE cut.
                home = S.ownership_home(self.ro, self.plan.route_spec, 0)
                selected = {(r['domain'], r['partition'], r['k']): r['row'] for r in rows
                            if r['domain'] == 'members' or (r['domain'], r['partition'], r['k'])
                            == ('ownership', home, 'xfer/0')}
                raw = selected.get(('ownership', home, 'xfer/0'))
                if raw is not None:
                    transfer = S.ownership_schema('xfer', self.ro).decode(raw)
                    return ((transfer['kind'], transfer['status'], transfer['attempt_active'], transfer['cut_fold_seq'],
                             transfer['from_pid'], transfer['from_inc']) == ('handoff', 'DONE', False, 2, donor, 1)
                            and self._cpu_departure_proof_pending(selected, transfer))
                return False
            if before['stage'] == 'RETIRING':
                revoke_id = before['revoke_id']
                break

        if revoke_id is None:
            if not terminal_source:
                return False
            # T03 and all four T08s can finish during the same import. The
            # selected snapshot has the donor's terminal slot but no revoke yet.
            fence, _ = self.store.get(self.members_partition.key(S.rest('fence', donor, 1)))
            if fence is None or fence.mod_revision <= revision:
                return False
            record = M.FENCE_RECORD.decode(fence.value)
            if (record['participant_id'], record['incarnation'], record['reason']) != (donor, 1, 'retire'):
                return False
            revoke_id = record['revoke_id']
        # An asynchronous watch may still be delivering an earlier ACK. Read
        # this exact retirement from the quorum before allocating a T43 identity.
        current, _ = self.store.get(self.members_partition.key(S.rest('revoke', revoke_id)))
        if current is None or current.mod_revision <= revision:
            return False
        after = M.SUPERSESSION_RECORD.decode(current.value)
        return ((after['participant_id'], after['old_inc'], after['revoke_id'], after['stage'])
                == (donor, 1, revoke_id, 'COMPLETE') and after['ack_count'] == after['destination_count'])

    def _cpu_departure_proof_pending(self, published, transfer):
        # After T03 the donor can only observe the target's proof via a signed
        # head. Match its exact committed request before scheduling that head.
        from mesh.runtime import cpu_departure as departure
        prefix = S.rest('cpu-retire-request', transfer['from_pid']) + '/'
        for (domain, partition, key), original in published.items():
            if (domain, partition) != ('members', '0') or not key.startswith(prefix):
                continue
            request = departure.RETIRE.decode(envelope.open_envelope(original)['body'])
            if request['attempt_id'] != transfer['attempt_id'] or key != departure.request_key(request):
                continue
            proof_key = departure.proof_key(request)
            if ('members', '0', proof_key) in published:
                continue
            row, _ = self.store.get(self.members_partition.key(proof_key))
            if row is not None:
                proof = departure.PROOF.decode(envelope.open_envelope(row.value)['body'])
                if (proof['request'], proof['observer_pid'], proof['observer_inc']) == (
                        original, transfer['to_pid'], transfer['to_inc']):
                    return True
        return False

    def _establish_own_relay_session(self):
        """Establish and continuously renew this runtime-joining relay's own v2 etcd session lease (T3)."""
        from mesh.control.client import Cmp, Put
        from mesh.control.lease import LeaseKeeper
        from mesh.control.relay_sessions import RELAY_AUTH, RELAY_SESSION

        peer = self.node.peer_id
        suffix = peer.hex()
        rp = S.Partition(self.binding["run_id"], "relays")
        rk = rp.key("relay/" + suffix)
        fk = rp.key("fence/relay/" + suffix)
        ak = rp.key(S.rest("relay-auth", peer))
        sk = rp.key(S.rest("relay-sess", peer))
        ck = rp.key(S.rest("relay-bootstrap-closed", peer))
        rows, _ = self.store.get_many([rk, fk, ak, sk])
        old_rec = S.RELAY_RECORD.decode(rows[rk].value) if rows[rk] is not None else None
        if old_rec is not None and old_rec["status"] == "active":
            self._resume_or_reestablish_relay_session()
            return
        if rows[fk] is not None and (old_rec is None or old_rec["status"] != "gone"):
            return
        next_term = (int(old_rec["term"]) + 1) if old_rec is not None else 1
        lease_id, ttl = self.store.lease_grant(30)
        keeper = LeaseKeeper(self.store, lease_id, ttl).start()
        lease_text = str(lease_id)
        new_auth = RELAY_AUTH.encode(
            {
                "v": 1,
                "peer_id": peer,
                "pubkey": self.node.node_pubkey,
                "role": "relay",
                "term": next_term,
                "lease_id": lease_text,
            }
        )
        new_sess = RELAY_SESSION.encode(
            {
                "v": 1,
                "peer_id": peer,
                "term": next_term,
                "lease_id": lease_text,
            }
        )
        cmps = [Cmp(rk, "CREATE", "EQUAL", 0)] if rows[rk] is None else [Cmp(rk, "MOD", "EQUAL", rows[rk].mod_revision)]
        res = self.store.txn(
            cmps,
            [Put(ak, new_auth, lease_id), Put(sk, new_sess, lease_id), Put(ck, new_auth)],
        )
        if not res.succeeded:
            keeper.stop(revoke=True)
            return
        self._relay_session_keeper = keeper
        log.info("RELAY_JOINING_OWN_SESSION_ESTABLISHED peer=%s term=%d lease_id=%s", suffix[:12], next_term, lease_id)

    def _relay_session_recovery_sealed(self):
        tier = self.ro.get("relay_tier_policy") if isinstance(self.ro, dict) else None
        return isinstance(tier, dict) and tier.get("relay_session_recovery") is True

    # Exit code of a relay process that ends itself under sealed relay_tier_policy.authority_loss_exit_s.
    AUTHORITY_LOST_EXIT_CODE = 3

    def _authority_loss_exit_s(self):
        tier = self.ro.get("relay_tier_policy") if isinstance(getattr(self, "ro", None), dict) else None
        value = tier.get("authority_loss_exit_s") if isinstance(tier, dict) else None
        return int(value) if type(value) is int and value > 0 else 0

    def _note_role_proof(self, exc=None):
        """The result of this relay's OWN role proof (``_assert_relay``): ``None`` proved,
        else the refusal. Only a relay that has proved its role once can lose it; only REFUSED_AUTH is a
        loss (a store that cannot be reached answers RETRY_UNAVAILABLE: there is nobody to refuse)."""
        if exc is None:
            self._role_refused_since = None
            self._role_proved_once = True
        elif (getattr(exc, "status", None) == D.REFUSED_AUTH and getattr(self, "_role_proved_once", False)
                and getattr(self, "_role_refused_since", None) is None):
            self._role_refused_since = time.monotonic()

    def _authority_watch(self, now=None):
        """Sealed ``relay_tier_policy.authority_loss_exit_s``: a relay that is ALIVE WITHOUT AUTHORITY says
        so and, when it has not regained it within the sealed time, ends its process.

        A relay's authority hangs on one 30 s lease that only its own process renews
        (``_recover_relay_session_if_lost``). Cut off from the control store for longer (a hardware run,
        2026-12-17 23:37Z: the control host's tailnet daemon was restarted) it comes back without it:
        every role proof of it is refused (``dyn retiring ... after authority refusal: REFUSED_AUTH``), it
        refuses every learner, and at the default nothing puts the lease back, nothing reports it and
        the process lives on (18 minutes there, until a person restarted the launcher; the launcher's
        supervision restarts a relay that has EXITED, and its stale-head watch saw the third relay's
        heads). With the key: ``RELAY_AUTHORITY_LOST`` when it begins and every 30 s, with the seconds
        and the cause (its session lease is lost, or its role proofs are refused);
        ``RELAY_AUTHORITY_REGAINED`` when both are good again (sealed ``relay_session_recovery`` is
        what takes a new lease); after the sealed seconds ``RELAY_AUTHORITY_LOST_EXIT`` and the process
        ends with ``AUTHORITY_LOST_EXIT_CODE`` (the start path takes a new session, as after any
        restart). The refusals themselves are untouched: a relay without authority serves nothing.
        Returns the seconds without authority (None: it has it, or the key is not sealed)."""
        bound = self._authority_loss_exit_s()
        if not bound:
            return None
        now = time.monotonic() if now is None else now
        keeper = getattr(self, "_relay_session_keeper", None)
        if keeper is None:
            keeper = getattr(getattr(self, "initial_sessions", None), "keeper", None)
        lease_lost = keeper is not None and keeper.lost.is_set()
        refused_since = getattr(self, "_role_refused_since", None)
        if refused_since is not None and not lease_lost and (now - getattr(self, "_role_reprobe_mono", 0.0)) >= 2.0:
            self._role_reprobe_mono = now
            try:
                self._assert_relay()
                refused_since = getattr(self, "_role_refused_since", None)
            except Exception:
                pass
        since = getattr(self, "_authority_lost_since", None)
        peer = self.node.peer_id.hex()[:12]
        if not lease_lost and refused_since is None:
            if since is not None:
                log.warning("RELAY_AUTHORITY_REGAINED peer=%s after_s=%.1f", peer, now - since)
                self._authority_lost_since = None
            self.authority_lost_for_s = None
            return None
        cause = "session_lease_lost" if lease_lost else "role_proof_refused"
        if since is None:
            since = self._authority_lost_since = now if lease_lost or refused_since is None else min(now, refused_since)
            self._authority_lost_logged = now - 30.0
        for_s = now - since
        self.authority_lost_for_s = for_s
        if now - getattr(self, "_authority_lost_logged", 0.0) >= 30.0:
            self._authority_lost_logged = now
            log.warning("RELAY_AUTHORITY_LOST peer=%s for_s=%.1f cause=%s exit_after_s=%d session_recovery_sealed=%s "
                        "(this relay refuses every caller until it has authority again)",
                        peer, for_s, cause, bound, self._relay_session_recovery_sealed())
        if for_s >= bound and not getattr(self, "authority_lost_exit", None):
            log.error("RELAY_AUTHORITY_LOST_EXIT peer=%s for_s=%.1f bound_s=%d cause=%s exit_code=%d: ending this "
                      "relay process so that its supervision starts it again", peer, for_s, bound, cause,
                      self.AUTHORITY_LOST_EXIT_CODE)
            self.authority_lost_exit = self.AUTHORITY_LOST_EXIT_CODE
            self._stop.set()
            try:
                self.announce_down()
            except Exception as exc:   # noqa: BLE001 - the exit goes on
                log.warning("announce_down at the authority exit failed: %s", exc)
        return for_s

    def _recover_relay_session_if_lost(self):
        """Sealed ``relay_tier_policy.relay_session_recovery``: a RUNNING relay whose own session lease
        lapsed takes a new one, exactly as it would after a restart.

        A relay's ``relay-auth`` and ``relay-sess`` rows hang on one 30 s lease that only this
        process renews. A relay that is stopped or cut off from the control store for longer than
        that (measured: every voter relay stopped for 25 s, run stall1) comes back without them, and
        nothing put them back while the process lived: every role proof of that relay then fails
        (``EligibleRelayReader._conjoin_at_head``: REFUSED_AUTH), and when the relays that may publish
        the head are all in that state no head is published again until they are restarted. The
        restart path (``_resume_or_reestablish_relay_session``) already re-creates the rows under a
        new lease, comparing the relay's committed record and the absence of its fence; this calls
        the same function when the lease keeper reports the lease lost. Returns True when a new
        lease is held. Never raises.
        """
        try:
            if self.ro.get("v") != 2:
                return False
            now = time.monotonic()
            if now < getattr(self, "_session_recovery_not_before", 0.0):
                return False
            current = getattr(self, "_relay_session_keeper", None)
            if current is None:
                current = getattr(getattr(self, "initial_sessions", None), "keeper", None)
            if current is None or not current.lost.is_set():
                if self._control_member_cert_renewal_sealed() and self.node.peer_id in getattr(self, "voters", {}):
                    rp = S.Partition(self.binding["run_id"], "relays")
                    suf = self.node.peer_id.hex()
                    pend, _ = self.store.get(rp.key("pending-control-renewal/" + suf))
                    if pend is not None:
                        rk_row, _ = self.store.get(rp.key("relay/" + suf))
                        if rk_row is not None and S.RELAY_RECORD.decode(rk_row.value).get("status") == "gone":
                            if current is not None:
                                try:
                                    current.stop(revoke=True)
                                except Exception:
                                    pass
                                self._relay_session_keeper = None
                            self._establish_own_relay_session()
                            return True
                return False
            self._session_recovery_not_before = now + 2.0
            self._resume_or_reestablish_relay_session()
            fresh = getattr(self, "_relay_session_keeper", None)
            if fresh is None or fresh is current or fresh.lost.is_set():
                self._session_recovery_not_before = now + 30.0     # a removed relay asks twice a minute, not more
                log.warning("RELAY_SESSION_RECOVERY_NOT_DONE peer=%s (record not active, fenced, or the rows moved)",
                            self.node.peer_id.hex()[:12])
                return False
            log.warning("RELAY_SESSION_RECOVERED peer=%s lost_lease=%s new_lease=%s",
                        self.node.peer_id.hex()[:12], current.lease_id, fresh.lease_id)
            return True
        except Exception as exc:       # the observer loop goes on
            log.warning("RELAY_SESSION_RECOVERY_FAILED %s: %s", type(exc).__name__, exc)
            return False

    def _resume_or_reestablish_relay_session(self):
        """Keep a restarted v2 relay's etcd relay-auth/relay-sess lease alive."""
        from mesh.control.client import Cmp, Put
        from mesh.control.lease import LeaseKeeper
        from mesh.control.relay_sessions import RELAY_AUTH, RELAY_SESSION

        peer = self.node.peer_id
        suffix = peer.hex()
        rp = S.Partition(self.binding["run_id"], "relays")
        rk = rp.key("relay/" + suffix)
        fk = rp.key("fence/relay/" + suffix)
        ak = rp.key(S.rest("relay-auth", peer))
        sk = rp.key(S.rest("relay-sess", peer))
        ek = rp.key("relay-eligibility/" + suffix)
        rows, _ = self.store.get_many([rk, fk, ak, sk, ek])
        if rows[fk] is not None or rows[rk] is None:
            return
        rec = S.RELAY_RECORD.decode(rows[rk].value)
        if rec["status"] != "active" or rec["peer_id"] != peer:
            return
        auth_row, sess_row = rows[ak], rows[sk]
        if (
            auth_row is not None
            and sess_row is not None
            and auth_row.lease == sess_row.lease > 0
            and self.store.lease_ttl(auth_row.lease) > 0
        ):
            resumed_ttl = self.store.lease_keepalive_once(auth_row.lease)
            if resumed_ttl > 0:
                self._relay_session_keeper = LeaseKeeper(self.store, auth_row.lease, int(resumed_ttl)).start()
                log.info(
                    "RELAY_SESSION_LEASE_RESUMED peer=%s lease_id=%s ttl=%s",
                    suffix[:12],
                    auth_row.lease,
                    resumed_ttl,
                )
                return
        lease_id, ttl = self.store.lease_grant(30)
        keeper = LeaseKeeper(self.store, lease_id, ttl).start()
        lease_text = str(lease_id)
        new_auth = RELAY_AUTH.encode(
            {
                "v": 1,
                "peer_id": peer,
                "pubkey": self.node.node_pubkey,
                "role": "relay",
                "term": int(rec["term"]),
                "lease_id": lease_text,
            }
        )
        new_sess = RELAY_SESSION.encode(
            {
                "v": 1,
                "peer_id": peer,
                "term": int(rec["term"]),
                "lease_id": lease_text,
            }
        )
        if rows[ek] is None:
            res = self.store.txn(
                [Cmp(fk, "CREATE", "EQUAL", 0), Cmp(rk, "MOD", "EQUAL", rows[rk].mod_revision)],
                [Put(ak, new_auth, lease_id), Put(sk, new_sess, lease_id)],
            )
            if not res.succeeded:
                keeper.stop(revoke=True)
                return
            self._relay_session_keeper = keeper
            log.info("RELAY_SESSION_LEASE_REESTABLISHED_NONVOTER peer=%s lease_id=%s", suffix[:12], lease_id)
            return
        old_elig = S.RELAY_ELIGIBILITY_SOURCE.decode(rows[ek].value)
        # Never overwrite role_cert_cid, operator_cert_cid, term, source_revision, or dependencies
        # from this relay: only the relays/registry leader may issue an eligibility source with a
        # new certificate and matching source-dependency-vector/cursor. Doing so here without a
        # matching dependency vector causes validate_source_dependencies to refuse every head.
        elig_matches_rec = (
            bytes(old_elig["role_cert_cid"]) == bytes(rec["role_cert_cid"])
            and int(old_elig["term"]) == int(rec["term"])
        )
        new_elig = (
            S.RELAY_ELIGIBILITY_SOURCE.encode(dict(old_elig, lease_id=lease_text))
            if elig_matches_rec
            else None
        )
        puts = [Put(ak, new_auth, lease_id), Put(sk, new_sess, lease_id)]
        if new_elig is not None:
            puts.append(Put(ek, new_elig))
        res = self.store.txn(
            [
                Cmp(fk, "CREATE", "EQUAL", 0),
                Cmp(rk, "MOD", "EQUAL", rows[rk].mod_revision),
                Cmp(ek, "MOD", "EQUAL", rows[ek].mod_revision),
            ],
            puts,
        )
        if not res.succeeded:
            keeper.stop(revoke=True)
            return
        for dom in ("members", "services", "ownership", "grants", "placement"):
            dp = S.Partition(self.binding["run_id"], dom)
            dfk = dp.key("fence/relay/" + suffix)
            dek = dp.key("relay-eligibility/" + suffix)
            dom_puts = [
                Put(dp.key(S.rest("relay-auth", peer)), new_auth, lease_id),
                Put(dp.key(S.rest("relay-sess", peer)), new_sess, lease_id),
            ]
            dom_cmps = [Cmp(dfk, "CREATE", "EQUAL", 0)]
            if new_elig is not None:
                dom_elig_row, _ = self.store.get(dek)
                if dom_elig_row is not None:
                    dom_elig = S.RELAY_ELIGIBILITY_SOURCE.decode(dom_elig_row.value)
                    if (
                        dom_elig["role_cert_cid"] == old_elig["role_cert_cid"]
                        and dom_elig["dependencies"] == old_elig["dependencies"]
                        and int(dom_elig["source_revision"]) == int(old_elig["source_revision"])
                        and int(dom_elig["source_generation"]) == int(old_elig["source_generation"])
                    ):
                        dom_cmps.append(Cmp(dek, "MOD", "EQUAL", dom_elig_row.mod_revision))
                        dom_puts.append(Put(dek, new_elig))
            self.store.txn(dom_cmps, dom_puts)
        self._relay_session_keeper = keeper
        log.info("RELAY_SESSION_LEASE_REESTABLISHED peer=%s lease_id=%s", suffix[:12], lease_id)

    def _v2_bootstrap_suffixes(self):
        peer = self.node.peer_id
        return {
            "eligibility": "relay-eligibility/" + peer.hex(),
            "fence": "fence/relay/" + peer.hex(),
            "auth": S.rest("relay-auth", peer),
            "session": S.rest("relay-sess", peer),
            "closed": S.rest("relay-bootstrap-closed", peer),
        }

    def _relay_auth_rows(self):
        """relays/0 current authority and durable bootstrap closure at one revision."""
        suffixes = tuple(self._v2_bootstrap_suffixes().values())
        partition = S.Partition(self.binding["run_id"], "relays")
        try:
            rows, _ = self.store.get_many([partition.key(suffix) for suffix in suffixes])
        except (StoreError, StoreUnavailable, Compacted, ConnectionError, TimeoutError) as exc:
            raise DynError(D.RETRY_UNAVAILABLE, "relay authorization source unavailable") from exc
        return {suffix: rows[partition.key(suffix)] for suffix in suffixes}

    def _genesis_bootstrap_open(self):
        """Empty A0-09 window: no accepted head or established relay authority.

        Auth/session rows may both expire before the first head. Their atomic,
        nonleased bootstrap-closed record survives expiry and process restart.
        """
        if getattr(self, "_relay_eligibility_proven", False):
            return False
        if self.sink.pointer() is not None:
            return False
        return all(row is None for row in self._relay_auth_rows().values())

    def _certificate_bootstrap(self):
        """Provisional role check only for an initial voter in that window."""
        if self.ro["v"] != 2:
            return False
        if self.node.peer_id not in self.plan.cluster_genesis["initial_voters"]:
            return False
        return self._genesis_bootstrap_open()

    def _blackout_reentry_compares(self):
        """Return services/0 CAS compares when a valid root-signed blackout re-entry is active, else None."""
        from mesh.control.blackout_resume import verify_blackout_reentry
        try:
            verified = verify_blackout_reentry(self)
        except (StoreError, StoreUnavailable, Compacted):
            return None
        if verified is None:
            return None
        body, compares = verified
        self._blackout_reentry_from_seq = int(body["durable_head_seq"])
        return compares

    def _v2_candidate_guard(self, tx, reads, *, policy_transition=False, allow_blackout_reentry=False):
        """T-55 conjoin after authority establishment; A0-09 only before it.

        Local closure is read and compared in this election transaction. Even
        an auth/session pair installed and expired after the read fails acquire.
        """
        suffixes = self._v2_bootstrap_suffixes()
        established = (
            any(reads.get(suffix) is not None for suffix in suffixes.values())
            or not self._genesis_bootstrap_open()
        )
        if established:
            try:
                self.eligible_relays.conjoin(tx, reads, self.node.peer_id, now_ms=self.clock(),
                    policy_transition=self if policy_transition else None)
                return
            except (DynError, T.Refuse):
                if not allow_blackout_reentry:
                    raise
                compares = self._blackout_reentry_compares()
                if compares is None:
                    raise
                tx.compares.extend(compares)
                return
        if self.node.peer_id not in self.plan.cluster_genesis["initial_voters"]:
            raise DynError(D.ROLE_DENIED, "bootstrap elections are limited to initial voters")
        for suffix in suffixes.values():
            tx.absent(suffix)

    @traced("relay.verify")
    def _assert_relay(self):
        if self._stop.is_set():
            raise DynError(D.RETRY_NOT_LEADER, "relay is stopping")
        if self.ro["v"] == 2 and not self._certificate_bootstrap():
            try:
                self.eligible_relays.read(self.node.peer_id)
            except T.Refuse as exc:
                self._note_role_proof(exc)      # sealed authority_loss_exit_s reads it (_authority_watch)
                raise DynError(exc.status, exc.detail) from None
            self._relay_eligibility_proven = True
            self._note_role_proof()
            return
        if self.trust.current_crl is None:
            self._bootstrap_role(self.node.peer_id, "relay")
        else:
            self.trust.verify_role(
                self.relays[self.node.peer_id]["relay_cert"],
                node_pubkey=self.node.node_pubkey,
                handshake_peer_id=self.node.peer_id,
                role="relay",
            )

    def _members_authority(self):
        """Obtain R1's original full role proof before bulk-read queue churn.

        Retiring a healthy members generation on a queued observation timeout
        also destroys its aggregator while live sessions still name it. Use
        the same bounded urgent queue as original heartbeat/native reads. No
        authority result is reused, no refusal is ignored, and the original
        proof budget, signer, election and retirement rules remain unchanged.
        """
        with self._head_lock.priority():
            self._assert_relay()
            self._assert_signer()

    def _faa_authority(self):
        """Keep the original FAA election's live role cut ahead of bulk IO.

        Packet preparation precedes admission. Losing the admission election
        on a queued role-read timeout during that preparation needlessly
        retires its original generation. Use the bounded fair urgent queue;
        the same complete role/source/lease/fence proof still runs each time.
        """
        with self._head_lock.priority():
            return self._assert_relay()

    def _policy_transition_authority(self, *, allow_blackout_reentry=False):
        """Full current relay/source guards for named head/policy effects only."""
        # This guard runs BEFORE _publish enters its urgent queue. Leaving
        # it behind background cuts can consume the original training clock
        # before a coherent head reaches either trainer. Priority changes
        # scheduling only and retains the same lock and complete authority.
        if self._stop.is_set():
            raise DynError(D.RETRY_NOT_LEADER,'relay is stopping')
        accepted = self.acceptor.adopted
        source,_ = self.store.get(self.services_partition.key('policy'))
        changed = (accepted is not None and source is not None
            and source.value != S.POLICY_COPIES.encode(accepted.policy))
        # Finite G completions/imports and N admissions also need their
        # accepted head before the next subject can act. Prioritizing only
        # _publish leaves this preceding role proof behind bulk source cuts.
        # Both hints schedule only: the full original guard below still runs,
        # and an idle guard retains its background turn.
        urgent=changed or (accepted is not None and self._cpu_terminal_head_pending(accepted=accepted))
        with self._head_lock.priority() if urgent else nullcontext():
            return self._policy_transition_authority_once(allow_blackout_reentry=allow_blackout_reentry)

    def _policy_transition_authority_once(self, *, allow_blackout_reentry=False):
        if self._stop.is_set():
            raise DynError(D.RETRY_NOT_LEADER,'relay is stopping')
        if self.sink.pointer() is None:
            if allow_blackout_reentry and getattr(self, 'initial_sessions', None) is None:
                compares = self._blackout_reentry_compares()
                if compares is not None:
                    return list(dict.fromkeys(compares))
            M.require(self.acceptor.floor is None,D.HEAD_BELOW_FLOOR)
            return []  # Original cold graph; no current decision exists yet.
        keys = ['lineage','policy',*self.eligible_relays.keys(self.node.peer_id)]
        reads = T.read(self.store,self.services_partition,keys)
        tx = T.Txn(self.services_partition)
        try:
            self.eligible_relays.conjoin(tx,reads,self.node.peer_id,now_ms=self.clock(),policy_transition=self)
        except (DynError, T.Refuse):
            if not allow_blackout_reentry:
                raise
            compares = self._blackout_reentry_compares()
            if compares is None:
                raise
            return list(dict.fromkeys(compares))
        # Same-cluster source and local guards repeat identical predicates.
        # Preserve every distinct predicate within the original operation cap.
        return list(dict.fromkeys(tx.compares))

    def _policy_transition_pending(self):
        """Read-only scheduling deferral, never permission or lease renewal."""
        if self.ro['v'] != 2 or self._stop.is_set():
            return False
        try:
            with self.current_sources.verification_scope(),self.current_sources.cut() as accepted:
                value,_ = self.eligible_relays.policy_transition(self,accepted)
                return value != accepted.policy and value['run_status'] != 'CLOSED'
        except (DynError,T.Refuse,StoreError):
            return False

    @traced("archive")
    def _archive_scopes(self, partition, service, guard):
        if self._stop.is_set():
            return
        ident = (partition.label, service)
        now = time.monotonic() * 1000 if service == "data" else self.clock()
        if service == "data":
            # Poll idle/NOOP grants.empty at most twice a second while ready
            # work continues at 40Hz. Failures never stamp the success timer.
            if getattr(self, "_grants_ready", False) and now - self._archive_at.get(ident, 0) < 500:
                return
            row, _ = self.store.get(partition.key("replay/index/grants.empty"))
            if row is not None:
                occupancy = S.REPLAY_INDEX.decode(row.value)["occupancy"]
                # Amortize productive T-63 work at the slower poll cadence.
                # Each conjunction retains A1's sealed chunk/operation limits.
                chunks = min(8, max(1, (occupancy - self.ro["replay_window_keys"] // 2) // 9 + 1))
                for _ in range(chunks):
                    out = replay.archive(
                        self.store, partition, "grants.empty", guard=guard,
                        binding=self.binding, live_window=self.ro["replay_window_keys"],
                        service=service,
                        supported_policy_versions=(self.ro['v'],),
                    )
                    if not out.ok:
                        raise DynError(out.status, out.detail)
                    if out.result == "NOOP":
                        break
            self._archive_at[ident] = now
            return
        if service != "supervisor" and now - self._archive_at.get(ident, 0) < 10000:
            return
        rows = (
            self.store.range_prefix(partition.key("replay/index/"))[0]
            if service == "supervisor"
            else self._hint_rows(partition, "replay/index/")
        )
        for row in rows:
            scope = S.REPLAY_INDEX.decode(row.value)["scope"]
            owns = (
                scope == "svc." + service
                or service == "members"
                and scope.startswith("member.")
                or service == "members-proj"
                and (scope == "auth-cohorts" or scope.startswith("projection."))
                or service == "source-proj"
                and scope.startswith("copy.")
                or service == 'policy-proj'
                and scope == 'policy'
                or service == "data"
                and scope == "grants.empty"
                or service == "registry"
                and scope.startswith("relay.")
                or service == "quorum"
                and scope == "quorum"
                or service == "supervisor"
                and self._supervisor_scope(scope)
            )
            # Hints schedule work; archive itself re-reads and compares authority.
            # Avoid O(sessions) linearizable no-op archive calls on the heartbeat loop.
            if owns and (
                service != "members"
                or S.REPLAY_INDEX.decode(row.value)["occupancy"]
                >= self.ro["replay_window_keys"] // replay.ARCHIVE_THRESHOLD
            ):
                out = replay.archive(
                    self.store,
                    partition,
                    scope,
                    guard=guard,
                    binding=self.binding,
                    live_window=self.ro["replay_window_keys"],
                    service=service,
                    supported_policy_versions=(self.ro['v'],),
                )
                if not out.ok:
                    raise DynError(out.status, out.detail)
        self._archive_at[ident] = now

    @traced("signer.verify")
    def _assert_signer(self):
        self._refresh_control_member_certs()
        self._refresh_head_signer_orders()
        if not self.control_seed:
            raise DynError(D.ROLE_DENIED, "control key required to sign heads")
        if self.node.peer_id not in getattr(self, "voters", {}):
            hs_overlay = getattr(self, "_hs_overlay", None)
            if not (self._head_signer_replacement_sealed() and hs_overlay is not None and self.node.peer_id in hs_overlay.authorized_head_signers):
                raise DynError(D.ROLE_DENIED, "peer is not a genesis voter or an operator+validator-quorum ordered head signer")
        self.trust._control(ids.kid(self.plan.control_service_pubkey), "sign-head")
        self.trust._control(
            ids.kid(self.plan.control_service_pubkey), "issue-join-cert"
        )
        if self.trust.current_crl is None:
            self._bootstrap_role(self.node.peer_id, "head-signer")
        else:
            v = self.relays[self.node.peer_id]
            self.trust.verify_role(
                v["head_signer_certs"][0],
                node_pubkey=self.node.node_pubkey,
                handshake_peer_id=self.node.peer_id,
                role="head-signer",
            )

    @traced("head.publish")
    def _live_qualified_issuer_dep(self, crl_env):
        """Re-sign the qualified-issuer-source against the current head's CRL."""
        if self.ro['v'] != 2 or self.ro.get('execution_profile') != 'production':
            return ()
        template = getattr(self, '_native_qual_issuer_template', None)
        if template is None:
            from ops.fleet.artifacts.native_qualification import load_qualification_dir
            qual = load_qualification_dir(self.config.run_dir, self.ro)
            if qual is None:
                self._native_qual_issuer_template = False
                return ()
            manifest, qblobs = qual
            issuer_entry = qblobs.get(manifest['issuer_cid'])
            cert_cid = manifest['issuer_cert_cid']
            deps_cid = manifest['issuer_dependencies_cid']
            cert_entry = qblobs.get(cert_cid)
            deps_entry = qblobs.get(deps_cid)
            if issuer_entry is None or cert_entry is None or deps_entry is None:
                self._native_qual_issuer_template = False
                return ()
            issuer_body = S.QUALIFIED_ISSUER_SOURCE.decode(
                envelope.verify('qualified-issuer-source', issuer_entry[1], self.plan.control_service_pubkey).body_bytes
            )
            cert_body = cbor.decode(envelope.open_envelope(cert_entry[1])['body'])
            self.sink.put(cert_cid, cert_entry[1])
            self.sink.put(deps_cid, deps_entry[1])
            self._native_qual_issuer_template = (
                issuer_body,
                cert_body.get('serial'),
                cert_body.get('operator_id'),
                cert_cid,
                deps_cid,
            )
            template = self._native_qual_issuer_template
        if not template:
            return ()
        issuer_body, cert_serial, cert_op_id, cert_cid, deps_cid = template
        crl_doc = S.CRL_DOC.decode(envelope.open_envelope(crl_env)['body'])
        revoked = any(
            r.get('serial') == cert_serial and r.get('operator_id') == cert_op_id
            for r in crl_doc.get('revoked', ())
            if isinstance(r, dict)
        )
        live_body = dict(
            issuer_body,
            crl_cid=ids.cid(crl_env),
            status='revoked' if revoked else 'live',
        )
        S.QUALIFIED_ISSUER_SOURCE.validate(live_body)
        live_raw = envelope.sign('qualified-issuer-source', live_body, self.control_seed)
        live_cid = ids.cid(live_raw)
        self.sink.put(live_cid, live_raw)
        return (
            (live_cid, 'qualified-issuer-source'),
            (deps_cid, 'source-dependency-vector'),
            (cert_cid, 'operator-cert'),
        )

    def validator_relay_policy(self):
        """Build ValidatorRelayPolicy from sealed RunObject ``validator_quorum`` / ``open_admission`` / ``relay_tier_policy`` (Item 4)."""
        from mesh.control.relay_membership import ValidatorRelayPolicy
        ro = getattr(self, "ro", None)
        if isinstance(ro, dict):
            # 1. Unified the main lane sealed top-level validator_quorum.
            vq = ro.get("validator_quorum")
            if isinstance(vq, dict) and isinstance(vq.get("validators"), list) and vq["validators"]:
                vkeys = tuple(bytes(v["pubkey"]) for v in vq["validators"])
                thr = int(vq.get("threshold", len(vkeys)))
                if "rotation" in vq:
                    # sealed validator rotation: keys and threshold follow the signed validator set
                    from mesh.control import validator_set as _vs
                    from mesh.control.relay_membership import RotatingValidatorRelayPolicy
                    pol = RotatingValidatorRelayPolicy(validator_pubkeys=vkeys, threshold=thr)
                    pol.chain = _vs.chain_for(ro)
                    _vs.follow_if_sealed(getattr(self, "store", None), ro)
                    return pol
                return ValidatorRelayPolicy(validator_pubkeys=vkeys, threshold=thr)
            # 2. Sealed open_admission validator set.
            oa = ro.get("open_admission")
            if isinstance(oa, dict) and isinstance(oa.get("validators"), list) and oa["validators"]:
                vkeys = tuple(
                    bytes.fromhex(v["pubkey"]) if isinstance(v["pubkey"], str) else bytes(v["pubkey"])
                    for v in oa["validators"]
                )
                thr = int(oa.get("quorum_threshold", oa.get("threshold", len(vkeys))))
                return ValidatorRelayPolicy(validator_pubkeys=vkeys, threshold=thr)
            # 3. Legacy relay_tier_policy validator_pubkeys.
            pol = ro.get("relay_tier_policy")
            if isinstance(pol, dict) and pol.get("validator_pubkeys"):
                vkeys = tuple(bytes(k) for k in pol["validator_pubkeys"])
                thr = int(pol.get("validator_threshold", 1))
                return ValidatorRelayPolicy(validator_pubkeys=vkeys, threshold=thr)
        raise DynError(D.REFUSED_POLICY, "no sealed validator quorum configured for relay membership")

    def _dynamic_relay_registry(self, leader_guard):
        from mesh.control.relay_membership import DynamicRelayRegistry
        renew_sealed = self._relay_cert_renewal_sealed() or self._control_member_cert_renewal_sealed()
        return DynamicRelayRegistry(
            self.store,
            self.binding["run_id"],
            self.binding,
            leader=leader_guard,
            validator_policy=self.validator_relay_policy(),
            control_seed=self.control_seed,
            clock=self.clock,
            blob_reader=self._publication_blob,
            enable_eligibility_renewal=renew_sealed,
            enable_expiry_fencing=renew_sealed,
        )

    def admit_runtime_relay(
        self,
        admission_record: bytes,
        relay_record: dict,
        *,
        leader_guard,
        probe_evidence: bytes | None = None,
        verified_blobs: dict[bytes, bytes] | None = None,
    ):
        """Verify validator-signed admission record and atomically commit new relay + verified blobs (F12/T3/T4)."""
        dyn_reg = self._dynamic_relay_registry(leader_guard)
        outcome, rs_env = dyn_reg.admit_relay(
            relay_record,
            admission_record=admission_record,
            probe_evidence=probe_evidence,
            verified_blobs=verified_blobs,
        )
        if rs_env is not None and getattr(self, "sink", None) is not None:
            self.sink.put(ids.cid(rs_env), rs_env)
        return outcome, rs_env

    def remove_runtime_relay(
        self,
        leave_record: bytes,
        *,
        peer_id: bytes | None = None,
        leave_id: str | None = None,
        leader_guard,
        reason: str = "leave",
    ):
        """Verify validator-signed leave record and drain/remove relay through ``DynamicRelayRegistry`` (F12)."""
        from mesh.control.relay_membership import verify_relay_admission_record
        if peer_id is None:
            verified = verify_relay_admission_record(
                leave_record,
                policy=self.validator_relay_policy(),
                binding=self.binding,
                now_ms=int(self.clock()),
            )
            peer_id = bytes(verified["peer_id"])
            if leave_id is None:
                leave_id = f"leave-{peer_id.hex()}-{verified['admission_seq']}"
        elif leave_id is None:
            leave_id = f"leave-{bytes(peer_id).hex()}-{int(self.clock())}"
        dyn_reg = self._dynamic_relay_registry(leader_guard)
        outcome, rs_env = dyn_reg.remove_relay(
            peer_id,
            leave_id=leave_id,
            leave_record=leave_record,
            reason=reason,
        )
        if rs_env is not None and getattr(self, "sink", None) is not None:
            self.sink.put(ids.cid(rs_env), rs_env)
        return outcome, rs_env

    def _current_registry_leader_guard(self):
        svc = getattr(self, "_services", None)
        if isinstance(svc, dict) and ("relays", "registry") in svc:
            entry = svc[("relays", "registry")]
            if isinstance(entry, tuple) and len(entry) >= 2 and getattr(entry[1], "guard", None) is not None:
                return entry[1].guard
        return getattr(self, "_registry_leader_guard", None)

    def _audit_ring(self):
        ring = getattr(self, "_relay_membership_audit", None)
        if ring is None:
            from collections import deque as _deque
            ring = _deque(maxlen=256)
            self._relay_membership_audit = ring
        return ring

    def _record_durable_admission_result(self, relays_partition, suffix: str, result: dict) -> None:
        from mesh.control.client import Put
        try:
            key = relays_partition.key("admission-result/" + suffix)
            self.store.txn([], [Put(key, cbor.encode(result))], [])
        except Exception as exc:
            log.debug("failed to persist admission-result/%s: %s", suffix, exc)

    def handle_relay_admission_rpc(self, payload: dict) -> dict:
        """Authenticated gRPC entry point for validator-quorum runtime relay admission (Item 4 / N6 / T2)."""
        from mesh.control.relay_membership import process_authenticated_relay_admission
        ro = getattr(self, "ro", None)
        if not (isinstance(ro, dict) and isinstance(ro.get("relay_tier_policy"), dict)):
            return {
                "ok": False,
                "action": "admit",
                "status": D.REFUSED_POLICY.name,
                "reason": "relay_tier_policy not sealed",
            }
        if not self.control_seed:
            return {
                "ok": False,
                "action": "admit",
                "status": D.RETRY_NOT_LEADER.name,
                "reason": "relay has no control signing key (not a voter)",
            }
        leader_guard = self._current_registry_leader_guard()
        if leader_guard is None:
            return {
                "ok": False,
                "action": "admit",
                "status": D.RETRY_NOT_LEADER.name,
                "reason": "not current relays/registry leader",
            }
        relays_p = S.Partition(self.binding["run_id"], "relays")
        root_pk = self._admission_root_pubkey()
        crl_env = self._current_crl_bytes()
        ctl_pk = bytes(self.plan.control_service_pubkey) if getattr(self, "plan", None) is not None else None
        testing_flag = bool(getattr(getattr(self, "trust", None), "testing", False))

        result = process_authenticated_relay_admission(
            payload,
            policy=self.validator_relay_policy(),
            binding=self.binding,
            now_ms=int(self.clock()),
            sink=getattr(self, "sink", None),
            commit_fn=lambda rec, adm, probe, vblobs: self.admit_runtime_relay(
                adm, rec, leader_guard=leader_guard, probe_evidence=probe, verified_blobs=vblobs
            ),
            root_pubkey=root_pk,
            crl_env=crl_env,
            control_pubkey=ctl_pk,
            testing=testing_flag,
            audit_log=self._audit_ring(),
        )
        if result.get("ok") and result.get("peer_id_hex"):
            self._record_durable_admission_result(relays_p, result["peer_id_hex"], result)
        return result

    def _admission_root_pubkey(self) -> bytes | None:
        trust = getattr(self, "trust", None)
        if trust is not None and getattr(trust, "roots", None):
            return next(iter(trust.roots.values()))
        plan = getattr(self, "plan", None)
        if plan is not None and getattr(plan, "root_pubkey", None):
            return bytes(plan.root_pubkey)
        return None

    def _current_crl_bytes(self) -> bytes | None:
        trust = getattr(self, "trust", None)
        cur = getattr(trust, "current_crl", None) if trust is not None else None
        if cur is not None and getattr(cur, "envelope_bytes", None):
            return bytes(cur.envelope_bytes)
        return None

    def handle_relay_leave_rpc(self, payload: dict) -> dict:
        """Authenticated gRPC entry point for validator-quorum runtime relay leave/revoke (Item 4 / N6 / T2)."""
        from mesh.control.relay_membership import process_authenticated_relay_leave
        ro = getattr(self, "ro", None)
        if not (isinstance(ro, dict) and isinstance(ro.get("relay_tier_policy"), dict)):
            return {
                "ok": False,
                "action": "leave",
                "status": D.REFUSED_POLICY.name,
                "reason": "relay_tier_policy not sealed",
            }
        if not self.control_seed:
            return {
                "ok": False,
                "action": "leave",
                "status": D.RETRY_NOT_LEADER.name,
                "reason": "relay has no control signing key (not a voter)",
            }
        leader_guard = self._current_registry_leader_guard()
        if leader_guard is None:
            return {
                "ok": False,
                "action": "leave",
                "status": D.RETRY_NOT_LEADER.name,
                "reason": "not current relays/registry leader",
            }
        relays_p = S.Partition(self.binding["run_id"], "relays")
        result = process_authenticated_relay_leave(
            payload,
            policy=self.validator_relay_policy(),
            binding=self.binding,
            now_ms=int(self.clock()),
            commit_fn=lambda pid, lid, lrec, reason: self.remove_runtime_relay(
                lrec, peer_id=pid, leave_id=lid, leader_guard=leader_guard, reason=reason
            ),
            audit_log=self._audit_ring(),
        )
        if result.get("ok") and result.get("peer_id_hex"):
            self._record_durable_admission_result(relays_p, "leave-" + result["peer_id_hex"], result)
        return result

    def handle_relay_audit_rpc(self, payload: dict) -> dict:
        """Authenticated gRPC entry point for reading relay-membership audit entries (T2)."""
        from mesh.control.relay_membership import verify_relay_audit_request
        ro = getattr(self, "ro", None)
        if not (isinstance(ro, dict) and isinstance(ro.get("relay_tier_policy"), dict)):
            return {
                "ok": False,
                "action": "audit",
                "status": D.REFUSED_POLICY.name,
                "reason": "relay_tier_policy not sealed",
            }
        try:
            policy = self.validator_relay_policy()
            verify_relay_audit_request(
                payload.get("request") if isinstance(payload, dict) else None,
                policy=policy,
                binding=self.binding,
                now_ms=int(self.clock()),
            )
        except DynError as exc:
            return {
                "ok": False,
                "action": "audit",
                "status": exc.status.name,
                "reason": str(exc),
            }
        return {"ok": True, "entries": list(self._audit_ring())}

    def _poll_runtime_relay_membership(self, relays_partition, leader_guard) -> int:
        """Process bounded queued validator-signed relay join/leave records on the ``relays/registry`` leader (Item 4 / N6).

        Verifies quorum + probe evidence strictly BEFORE staging certificates into ``sink``,
        bounds each poll pass to 64 rows, and records explicit refusal/acceptance results
        at ``relays/0/admission-result/<id>`` rather than silently deleting failed rows.
        """
        from mesh.control.client import Delete
        from mesh.control.relay_membership import (
            process_authenticated_relay_admission,
            process_authenticated_relay_leave,
        )
        pol = self.ro.get("relay_tier_policy") if isinstance(getattr(self, "ro", None), dict) else None
        if not isinstance(pol, dict):
            return 0
        processed = 0
        admit_rows, _ = self.store.range_prefix(relays_partition.key("pending-admission/"))
        root_pk = self._admission_root_pubkey()
        crl_env = self._current_crl_bytes()
        ctl_pk = bytes(self.plan.control_service_pubkey) if getattr(self, "plan", None) is not None else None
        testing_flag = bool(getattr(getattr(self, "trust", None), "testing", False))
        for row in admit_rows[:64]:
            suffix = row.key.rsplit("/", 1)[-1]
            try:
                payload = cbor.decode(row.value)
                result = process_authenticated_relay_admission(
                    payload,
                    policy=self.validator_relay_policy(),
                    binding=self.binding,
                    now_ms=int(self.clock()),
                    sink=getattr(self, "sink", None),
                    commit_fn=lambda rec, adm, probe, vblobs: self.admit_runtime_relay(
                        adm, rec, leader_guard=leader_guard, probe_evidence=probe, verified_blobs=vblobs
                    ),
                    root_pubkey=root_pk,
                    crl_env=crl_env,
                    control_pubkey=ctl_pk,
                    testing=testing_flag,
                    audit_log=self._audit_ring(),
                )
                self._record_durable_admission_result(relays_partition, suffix, result)
                if result.get("ok"):
                    processed += 1
                else:
                    log.warning("runtime relay admission refused for %s: %s (%s)", row.key, result.get("status"), result.get("reason"))
            except Exception as exc:
                self._record_durable_admission_result(
                    relays_partition,
                    suffix,
                    {"ok": False, "action": "admit", "status": D.RECORD_REJECTED.name, "reason": str(exc), "ts_ms": int(self.clock())},
                )
                log.warning("runtime relay admission failed for %s: %s", row.key, exc)
            finally:
                try:
                    self.store.txn([], [Delete(row.key)], [])
                except Exception:
                    pass
        leave_rows, _ = self.store.range_prefix(relays_partition.key("pending-leave/"))
        for row in leave_rows[:64]:
            suffix = "leave-" + row.key.rsplit("/", 1)[-1]
            try:
                payload = cbor.decode(row.value)
                result = process_authenticated_relay_leave(
                    payload,
                    policy=self.validator_relay_policy(),
                    binding=self.binding,
                    now_ms=int(self.clock()),
                    commit_fn=lambda pid, lid, lrec, reason: self.remove_runtime_relay(
                        lrec, peer_id=pid, leave_id=lid, leader_guard=leader_guard, reason=reason
                    ),
                    audit_log=self._audit_ring(),
                )
                self._record_durable_admission_result(relays_partition, suffix, result)
                if result.get("ok"):
                    processed += 1
                else:
                    log.warning("runtime relay leave refused for %s: %s (%s)", row.key, result.get("status"), result.get("reason"))
            except Exception as exc:
                self._record_durable_admission_result(
                    relays_partition,
                    suffix,
                    {"ok": False, "action": "leave", "status": D.RECORD_REJECTED.name, "reason": str(exc), "ts_ms": int(self.clock())},
                )
                log.warning("runtime relay leave failed for %s: %s", row.key, exc)
            finally:
                try:
                    self.store.txn([], [Delete(row.key)], [])
                except Exception:
                    pass
        if self._control_member_cert_renewal_sealed() and self.control_seed:
            processed += self._poll_control_member_renewals(relays_partition, leader_guard)
        if self._head_signer_replacement_sealed() and self.control_seed:
            processed += self._poll_head_signer_orders(relays_partition, leader_guard)
        if self._relay_cert_renewal_sealed() and self.control_seed:
            processed += self._fence_expired_ordinary_relays(relays_partition, leader_guard)
        if self._control_member_cert_renewal_sealed() and self.control_seed:
            processed += self._fence_expired_control_relays(relays_partition, leader_guard)
        return processed

    def _poll_head_signer_orders(self, relays_partition, leader_guard) -> int:
        """Sealed ``relay_tier_policy.head_signer_replacement``: process queued
        ``relays/0/pending-head-signer-order/<seq>`` orders on the ``relays/registry`` leader."""
        from mesh.control.client import Delete, Put
        from mesh.control.head_signer_order import commit_head_signer_order

        processed = 0
        try:
            rows, _ = self.store.range_prefix(relays_partition.key("pending-head-signer-order/"))
        except Exception:
            return 0
        root_pub = (self.config.run_dir / "root.pub").read_bytes()
        crl_env = None
        try:
            ch = self.current_head()
            if ch is not None and isinstance(getattr(ch, "head", None), dict):
                crl_env = self._publication_blob(ch.head["crl_cid"])
        except Exception:
            crl_env = None
        for row in rows[:4]:
            suffix = row.key.rsplit("/", 1)[-1]
            res_key = relays_partition.key("head-signer-order-result/" + suffix)
            try:
                payload = cbor.decode(row.value)
                out, rs_env, emitted = commit_head_signer_order(
                    self.store,
                    self.binding["run_id"],
                    self.binding,
                    leader_guard=leader_guard,
                    payload=payload,
                    run_object=self.ro,
                    root_pubkey=root_pub,
                    control_seed=self.control_seed,
                    now_ms=int(self.clock()),
                    blob_reader=self._publication_blob,
                    crl_env=crl_env,
                    control_pubkey=self.plan.control_service_pubkey,
                    supported_run_versions=(self.ro["v"],),
                    replay_window=self.ro["replay_window_keys"],
                )
                if out.ok:
                    if getattr(self, "sink", None) is not None:
                        for c_cid, c_raw in emitted.items():
                            self.sink.put(c_cid, c_raw)
                        if rs_env is not None:
                            self.sink.put(ids.cid(rs_env), rs_env)
                    self._refresh_head_signer_orders()
                    result = {
                        "ok": True,
                        "action": "head-signer-order",
                        "status": out.status.name,
                        "revision": int(out.revision),
                        "ts_ms": int(self.clock()),
                    }
                    processed += 1
                else:
                    result = {
                        "ok": False,
                        "action": "head-signer-order",
                        "status": out.status.name,
                        "reason": str(out.detail or ""),
                        "ts_ms": int(self.clock()),
                    }
            except DynError as exc:
                result = {
                    "ok": False,
                    "action": "head-signer-order",
                    "status": exc.status.name,
                    "reason": str(exc),
                    "ts_ms": int(self.clock()),
                }
            except Exception as exc:
                result = {
                    "ok": False,
                    "action": "head-signer-order",
                    "status": D.RECORD_REJECTED.name,
                    "reason": str(exc),
                    "ts_ms": int(self.clock()),
                }
            try:
                self.store.txn([], [Put(res_key, cbor.encode(result)), Delete(row.key)], [])
            except Exception:
                pass
        return processed

    def _poll_control_member_renewals(self, relays_partition, leader_guard) -> int:
        """Sealed ``relay_tier_policy.control_member_cert_renewal``: process queued
        ``relays/0/pending-control-renewal/<peer>`` payloads on the ``relays/registry`` leader."""
        from mesh.control.client import Delete, Put
        from mesh.control.control_member_renewal import commit_control_member_renewal

        processed = 0
        try:
            rows, _ = self.store.range_prefix(relays_partition.key("pending-control-renewal/"))
        except Exception:
            return 0
        root_pub = (self.config.run_dir / "root.pub").read_bytes()
        crl_env = None
        try:
            ch = self.current_head()
            if ch is not None and isinstance(getattr(ch, "head", None), dict):
                crl_env = self._publication_blob(ch.head["crl_cid"])
        except Exception:
            crl_env = None
        if crl_env is None:
            try:
                cur_row, _ = self.store.get(self.services_partition.key("heads/current"))
                if cur_row is not None:
                    cur_seq = S.HEADS_CURRENT.decode(cur_row.value)["seq"]
                    h_row, _ = self.store.get(self.services_partition.key(f"heads/{cur_seq}"))
                    if h_row is not None:
                        crl_env = self._publication_blob(S.CONTROL_HEAD.decode(h_row.value)["crl_cid"])
            except Exception:
                crl_env = None
        for row in rows[:8]:
            suffix = row.key.rsplit("/", 1)[-1]
            res_key = relays_partition.key("control-renewal-result/" + suffix)
            try:
                payload = cbor.decode(row.value)
                out, rs_env, emitted = commit_control_member_renewal(
                    self.store,
                    self.binding["run_id"],
                    self.binding,
                    leader_guard=leader_guard,
                    payload=payload,
                    root_pubkey=root_pub,
                    control_seed=self.control_seed,
                    voters=self.voters,
                    now_ms=int(self.clock()),
                    blob_reader=self._publication_blob,
                    crl_env=crl_env,
                    control_pubkey=self.plan.control_service_pubkey,
                    run_object=self.ro,
                    supported_run_versions=(self.ro["v"],),
                    replay_window=self.ro["replay_window_keys"],
                )
                if out.ok:
                    if getattr(self, "sink", None) is not None:
                        for c_cid, c_raw in emitted.items():
                            self.sink.put(c_cid, c_raw)
                        if rs_env is not None:
                            self.sink.put(ids.cid(rs_env), rs_env)
                    self._refresh_control_member_certs()
                    result = {
                        "ok": True,
                        "action": "control-member-renew",
                        "status": out.status.name,
                        "revision": int(out.revision),
                        "ts_ms": int(self.clock()),
                    }
                    processed += 1
                else:
                    result = {
                        "ok": False,
                        "action": "control-member-renew",
                        "status": out.status.name,
                        "reason": str(out.detail or ""),
                        "ts_ms": int(self.clock()),
                    }
            except DynError as exc:
                result = {
                    "ok": False,
                    "action": "control-member-renew",
                    "status": exc.status.name,
                    "reason": str(exc),
                    "ts_ms": int(self.clock()),
                }
            except Exception as exc:
                result = {
                    "ok": False,
                    "action": "control-member-renew",
                    "status": D.RECORD_REJECTED.name,
                    "reason": str(exc),
                    "ts_ms": int(self.clock()),
                }
            try:
                self.store.txn([], [Put(res_key, cbor.encode(result)), Delete(row.key)], [])
            except Exception:
                pass
        return processed

    def _fence_expired_control_relays(self, relays_partition, leader_guard) -> int:
        """Sealed ``relay_tier_policy.control_member_cert_renewal``: fence any active control relay
        whose committed role certificate has reached ``not_after_unix_ms`` (only while at least one
        other active control relay remains unexpired so the fleet never bricks itself)."""
        now_ms = int(self.clock())
        try:
            relay_rows, _ = self.store.range_prefix(relays_partition.key("relay/"))
        except Exception:
            return 0
        voter_peers = set(getattr(self, "voters", None) or ())
        expired_targets: list[tuple[bytes, dict, bytes, int]] = []
        live_voters = 0
        for row in relay_rows:
            try:
                rec = S.RELAY_RECORD.decode(row.value)
            except Exception:
                continue
            peer = bytes(rec["peer_id"])
            if rec.get("status") != "active" or peer not in voter_peers:
                continue
            cert_cid = bytes(rec["role_cert_cid"])
            cert_raw = self._publication_blob(cert_cid)
            if cert_raw is None and peer in getattr(self, "relays", {}):
                cand = self.relays[peer].get("relay_cert")
                if cand is not None and ids.cid(cand) == cert_cid:
                    cert_raw = bytes(cand)
            if cert_raw is None or ids.cid(cert_raw) != cert_cid:
                live_voters += 1
                continue
            try:
                body = envelope.open_envelope(cert_raw)["_body"]
                not_after = int(body["not_after_unix_ms"])
            except Exception:
                live_voters += 1
                continue
            if now_ms >= not_after:
                expired_targets.append((peer, rec, cert_raw, not_after))
            else:
                live_voters += 1
        if live_voters < 1 or not expired_targets:
            return 0
        fenced = 0
        for peer, rec, cert_raw, not_after in expired_targets:
            log.warning(
                "CONTROL_RELAY_ROLE_CERT_EXPIRED peer=%s not_after_unix_ms=%d now_ms=%d status=EXPIRED",
                peer.hex()[:16],
                not_after,
                now_ms,
            )
            try:
                dyn_reg = self._dynamic_relay_registry(leader_guard)
                out, rs_env = dyn_reg.fence_expired_relay(
                    peer,
                    role_cert_bytes=cert_raw,
                    leave_id=f"expired-cm-{peer.hex()[:12]}-{int(rec['term'])}",
                )
                if out.ok:
                    if rs_env is not None and getattr(self, "sink", None) is not None:
                        self.sink.put(ids.cid(rs_env), rs_env)
                    fenced += 1
            except Exception as exc:
                log.warning("CONTROL_RELAY_ROLE_CERT_EXPIRED_FENCE_FAILED peer=%s: %s", peer.hex()[:16], exc)
        return fenced

    def _fence_expired_ordinary_relays(self, relays_partition, leader_guard) -> int:
        """Sealed ``relay_tier_policy.relay_cert_renewal``: fence any active non-voter relay whose
        committed role certificate has reached ``not_after_unix_ms`` so it is refused by name
        (``EXPIRED``) and removed from ``RelaySet`` before poisoning head acceptance."""
        now_ms = int(self.clock())
        fenced = 0
        try:
            relay_rows, _ = self.store.range_prefix(relays_partition.key("relay/"))
        except Exception:
            return 0
        voter_peers = set(getattr(self, "voters", None) or ())
        for row in relay_rows:
            try:
                rec = S.RELAY_RECORD.decode(row.value)
            except Exception:
                continue
            peer = bytes(rec["peer_id"])
            if rec.get("status") != "active" or peer in voter_peers:
                continue
            cert_cid = bytes(rec["role_cert_cid"])
            cert_raw = self._publication_blob(cert_cid)
            if cert_raw is None and peer in getattr(self, "relays", {}):
                cand = self.relays[peer].get("relay_cert")
                if cand is not None and ids.cid(cand) == cert_cid:
                    cert_raw = bytes(cand)
            if cert_raw is None or ids.cid(cert_raw) != cert_cid:
                continue
            try:
                body = envelope.open_envelope(cert_raw)["_body"]
                not_after = int(body["not_after_unix_ms"])
            except Exception:
                continue
            if now_ms < not_after:
                continue
            log.warning(
                "RELAY_ROLE_CERT_EXPIRED peer=%s role_cert_cid=%s not_after_unix_ms=%d now_ms=%d status=EXPIRED",
                peer.hex()[:16],
                cert_cid.hex()[:16],
                not_after,
                now_ms,
            )
            try:
                dyn_reg = self._dynamic_relay_registry(leader_guard)
                out, rs_env = dyn_reg.fence_expired_relay(
                    peer,
                    role_cert_bytes=cert_raw,
                    leave_id=f"expired-{peer.hex()[:12]}-{int(rec['term'])}",
                )
                if out.ok:
                    if rs_env is not None and getattr(self, "sink", None) is not None:
                        self.sink.put(ids.cid(rs_env), rs_env)
                    fenced += 1
                    log.warning(
                        "RELAY_ROLE_CERT_EXPIRED_FENCED peer=%s term=%d status=gone",
                        peer.hex()[:16],
                        int(rec["term"]),
                    )
            except Exception as exc:
                log.warning("RELAY_ROLE_CERT_EXPIRED_FENCE_FAILED peer=%s: %s", peer.hex()[:16], exc)
        return fenced

    def _publish(self, lead):
        # The elected publisher has no enclosing RPC byte scope. Reuse
        # only bounded immutable decoding/hashing for this original head
        # operation; every signature, live source, lease, floor, freshness
        # and CAS check still runs, including retained pending recovery.
        # Do NOT hold _head_lock across snapshot export, disk fsyncs, or
        # etcd commits: _finish_head acquires _head_lock.priority() strictly
        # around _accept_head + sink.publish so heartbeats and current-cut
        # RPCs never starve behind head-preparation I/O.
        watch = getattr(self, "_head_publish_watch", None)
        if watch is None:
            from .publish_watch import PublishWatch
            watch = self._head_publish_watch = PublishWatch()   # measurement only: log lines
        with getattr(self, "_head_publish_lock", nullcontext()), cbor.decoding_scope(), watch:
            self._refresh_voter_urls()
            if self._voter_rebind_pending():
                raise DynError(D.RETRY_UNAVAILABLE, "voter member rebind pending")
            from mesh.control import trunk_outage as _to
            with self._head_publication_store_priority():
                if _to.sealed_true(getattr(self, "ro", None), "heads_finish_publication_on_stop"):
                    # Sealed outage.heads_finish_publication_on_stop only: the stop of this relay cancels the
                    # store requests of its service loops; a publication cut between its import and its head
                    # leaves a snapshot row no head cites. Inside a publication nothing is cancelled: the
                    # check before the import still ends one that has not imported when the stop came.
                    with self.store.request_cancellation(None):
                        return self._publish_once(lead)
                return self._publish_once(lead)

    def _head_publication_block(self):
        """Sealed ``relay_tier_policy.head_publication`` (mesh.control.head_publication), or None."""
        block = getattr(self, "_head_publication_sealed", False)
        if block is False:
            from mesh.control import head_publication as _hp
            block = self._head_publication_sealed = _hp.settings(getattr(self, "ro", None))
        return block

    def _blob_store_locks(self):
        composition = getattr(self, "composition", None)
        disks = composition._unique_disks() if hasattr(composition, "_unique_disks") else ()
        return [lock for lock in (getattr(disk, "_lock", None) for disk in disks) if hasattr(lock, "priority")]

    @contextmanager
    def _head_publication_store_priority(self):
        """Sealed head_publication.store_priority only: this thread's requests for the blob store's lock
        go ahead of the line (at most four turns in a row, the lock's own rule). Absent: nothing."""
        block = self._head_publication_block()
        if block is None:
            yield
            return
        with ExitStack() as stack:
            for lock in self._blob_store_locks():
                stack.enter_context(lock.priority())
            yield


    def _voter_rebind_pending(self):
        from mesh.control import voter_urls as _vu
        if not _vu.gate(getattr(self, "ro", None)):
            return False
        accepted = getattr(self, "accepted", None)
        return _vu.rebind_pending(self.quorum, None if accepted is None else accepted.voter_list)

    def _rebind_voter_members(self, guard):
        """Sealed ``relay_tier_policy.voter_url_records`` only, quorum service leader: after a voter's
        store member was replaced (same voter identities), move the committed membership to a new
        revision so that heads can carry the new member id (mesh.control.voter_urls.commit_rebind)."""
        from mesh.control import voter_urls as _vu
        if not _vu.gate(getattr(self, "ro", None)):
            return
        self._refresh_voter_urls()
        accepted = getattr(self, "accepted", None)
        try:
            out = _vu.commit_rebind(self.quorum, guard, None if accepted is None else accepted.voter_list)
        except (DynError, T.Refuse, StoreError, StoreUnavailable) as exc:
            log.info("VOTER_REBIND_WAITING %s", exc)       # the replacement is not complete yet
            return
        if out is not None:
            log.info("VOTER_REBIND status=%s detail=%s", out.status.name, out.detail)

    def _refresh_voter_urls(self):
        """Sealed ``relay_tier_policy.voter_url_records`` only: take the voters' store member URLs
        from operator-signed records in the control store (mesh.control.voter_urls)."""
        from mesh.control import voter_urls as _vu
        if not _vu.gate(getattr(self, "ro", None)):   # a runtime without a run object seals nothing
            return
        overlay = getattr(self, "_voter_url_overlay", None)
        if overlay is None:
            overlay = self._voter_url_overlay = _vu.VoterUrlOverlay(
                self.store, self.binding, [self.identities, self.quorum.identities],
                getattr(self, "_voter_operator_pubkeys", {}))
        for peer in overlay.refresh():
            log.info("VOTER_URLS_APPLIED voter=%s seq=%d peer_urls=%s", peer.hex()[:16],
                        overlay.applied_seq[peer], list(self.identities[peer].peer_urls))

    def _ensure_previous_snapshot_blobs(self, *, timeout_s: float = 3.0) -> int:
        """Best-effort peer-sidecar fetch for any missing snapshot/current blobs.

        If a previous services/heads leader crashed or resigned between
        import_snapshot() and publish(), snapshot/current in etcd may reference
        content-addressed vector/cut blobs not yet in this relay's local sink.
        Verify every fetched blob against its expected CID before staging.
        """
        sidecar = getattr(self, "sidecar", None)
        client = getattr(sidecar, "client", None) if sidecar is not None else None
        if client is None:
            return 0
        row, _ = self.store.get(self.services_partition.key("snapshot/current"))
        if row is None:
            return 0
        cur = S.SNAPSHOT_INDEX.decode(row.value)
        deadline = time.monotonic() + max(0.2, float(timeout_s))
        fetched = 0
        for field in ("snapshot_cid", "source_vector_cid", "dependency_vector_cid"):
            cid = cur.get(field)
            if not cid or self.sink.required_get(cid) is not None:
                continue
            rem = deadline - time.monotonic()
            if rem <= 0:
                break
            try:
                raw = client.fetch_blob(cid, deadline=deadline)
            except Exception:
                continue
            if raw is not None and ids.cid(raw) == cid:
                self.sink.put(cid, raw)
                fetched += 1
        return fetched

    def _import_snapshot_with_blob_recovery(self, exp, *, guard, inputs):
        """Import snapshot with zero extra control-store reads on the normal path.

        Only when import_snapshot returns RETRY_UNAVAILABLE for missing previous
        vectors/cut (after a predecessor leader crash/resign) do we read
        snapshot/current, recover missing CID-verified blobs from peers, and
        retry import_snapshot once.
        """
        out = self._publisher.import_snapshot(exp, guard=guard, inputs=inputs)
        if (
            not out.ok
            and out.status == D.RETRY_UNAVAILABLE
            and "previous" in str(out.detail or "")
            and "unavailable" in str(out.detail or "")
        ):
            if self._ensure_previous_snapshot_blobs() > 0:
                out = self._publisher.import_snapshot(exp, guard=guard, inputs=inputs)
        return out

    def _publish_once(self, lead, *, refresh_selection=True, refresh_allocation=True, retry_skew=True):
        if (
            (getattr(self, "_draining", None) is not None and self._draining.is_set())
            or (getattr(self, "_stop", None) is not None and self._stop.is_set())
        ):
            return
        if time.monotonic() < getattr(self, "_head_refusal_due", 0):
            return
        self._assert_signer()
        now = self.clock()
        if self._publisher is None:
            self._publisher = heads.HeadService(
                self._snapshot_store,
                self.binding["run_id"],
                self.binding,
                control_seed=self.control_seed,
                sink=self.sink,
                cluster_id=self.plan.cluster_genesis["cluster_id"],
                identities=self.identities,
                state_path=self.config.state_dir / "head-pending.cbor",
                max_skew_ms=self.ro["timing"]["max_skew"],
                cluster_genesis=self.plan.cluster_genesis,
                live_window=self.ro["replay_window_keys"],
                supported_run_versions=(self.ro["v"],),
                root_pubkey=(self.config.run_dir / "root.pub").read_bytes(),
                relay_delivery=True,
                source_authority=(
                    (lambda: self._policy_transition_authority(allow_blackout_reentry=True))
                    if self.ro['v'] == 2 else None
                ),
                head_sections=_head_sections.settings(self.ro),
                store_recovery=(self.ro if _store_recovery.policy(self.ro) is not None else None),
            )
        if ((self._publisher._pending is not None or self._publisher._completed is not None)
                and self._heads_journal_resume_sealed()):
            # Sealed outage.heads_journal_resume only: a journal whose head is below the committed head is
            # removed before anything of it is signed or proposed (HeadService.drop_superseded_journal).
            self._publisher.drop_superseded_journal()
        if (
            self._publisher._pending is not None
            or self._publisher._completed is not None
        ):
            pending = self._publisher._pending
            if pending is not None:
                inputs = pending["inputs"]
            else:
                h = envelope.open_envelope(self._publisher._completed["head_env"])[
                    "_body"
                ]
                documents = [
                    self.sink.get(h[k])
                    for k in (
                        "relay_set_cid",
                        "run_object_cid",
                        "crl_cid",
                        "voter_list_cid",
                    )
                ]
                if any(d is None for d in documents):
                    raise DynError(
                        D.RETRY_UNAVAILABLE, "unacked head closure unavailable"
                    )
                inputs = heads.HeadInputs(*documents, policy_objects=self.policy_objects,
                    member_table_env=self.member_table_env,corpus_sources=self.composition.corpus_sources)
            out, head_env, pointer = self._publisher.publish(
                inputs, guard=lead.guard, now_ms=now
            )
            self._finish_head(out, head_env, pointer, lead.guard, token=None)
            return
        self._maintain_heads(lead.guard)
        # R1 consumes the signed head's ORIGINAL issue time, including time
        # spent preparing and delivering its full closure. An idle 10s wait
        # plus that work can outlive T_hb_max. Reserve the previous complete
        # preparation cost and one original T_hb for delivery. Publishing
        # every T_hb instead can keep native readers permanently behind.
        # This is scheduling only: pending heads above retain their original
        # timestamp/bytes, and every import, signature and commit check runs.
        timing = self.ro['timing']
        # A finite CPU trainer must obtain actual recent signed input before
        # funding each original five-second physical frame. Once real G3 is
        # accepted, a ten-second idle publication interval can starve that
        # preparation despite healthy native readers. Publish genuine full
        # successors on each submit interval; retain the original
        # R1 freshness/preparation reserve and every signed operation budget.
        idle_ms = self._head_refresh_interval()
        refresh_ms = min(idle_ms, max(0,
            timing['T_hb_max'] - timing['T_hb'] - self._last_head_preparation_ms))
        if self._last_head_time and now - self._last_head_time < refresh_ms:
            rev_now = self.store.revision()
            if (self._last_head_sources is not None
                    and rev_now == getattr(self, "_last_head_check_rev", None)):
                return
            relevant = self._head_change_token(revision=rev_now)
            self._last_head_check_rev = rev_now
            if relevant == self._last_head_sources:
                return
            if not self._head_dirty_at:
                self._head_dirty_at = now
            # [DECISION] Coalesce the repeated source changes of a restart
            # wave for at most 5s. Full exports read and verify the complete
            # closure twice; doing that every second competes with T-08/T-31.
            # The freshness refresh above bounds even an unchanged source.
            pending_revokes = any(
                M.SUPERSESSION_RECORD.decode(row.value)["stage"] != "COMPLETE"
                for row in self._hint_rows(self.members_partition, "revoke/")
            )
            source_policy,_ = self.store.get(self.services_partition.key('policy'))
            policy_changed = (source_policy is not None and source_policy.value
                != S.POLICY_COPIES.encode(self.current_head().policy))
            # A committed policy edge cannot wait for ordinary source
            # coalescing: all normal effects await its coherent head, and R1
            # must resume inside its ORIGINAL live relay-lease window. This
            # only schedules publication; import/authority/closure/CAS still
            # reject until every authentic receiving copy has converged.
            if not policy_changed:
                # A replay acknowledges the committed head without observing
                # its source token. Revalidate the full cut on the next turn.
                grants_range_issued = False
                if heads.legacy_grants_cut_enabled(self.ro) and self._last_head_sources is not None:
                    range_pfx = S.Partition(self.binding["run_id"], "grants").key("range/")
                    prev_ranges = {item for item in self._last_head_sources if item[0].startswith(range_pfx)}
                    grants_range_issued = any(
                        item[0].startswith(range_pfx) and item not in prev_ranges
                        for item in relevant
                    )
                urgent = (self._last_head_sources is None or pending_revokes
                          or self._cpu_terminal_head_pending() or grants_range_issued)
                if now - self._last_head_time < (1000 if urgent else 5000):
                    return
        cur, _ = self.store.get(self.services_partition.key("heads/current"))
        seq = S.HEADS_CURRENT.decode(cur.value)["seq"] + 1 if cur else 1
        # Sealed relay_tier_policy.store_recovery: under the operator's store restore statement the next head
        # takes the sequence the statement leaves free, and its revocation list is numbered past every list
        # a head that was given up may have carried (one list per head): receivers take any greater number.
        lost_seqs = 0
        if cur and self._publisher.store_recovery is not None:
            _resume = self._publisher.store_restore_resume_seq(cur)
            if _resume is not None:
                lost_seqs, seq = _resume - seq, _resume
                log.warning("STORE_RESTORE_HEAD_RESUMES seq=%d restored_seq=%d sequences_given_up=%d peer=%s", seq,
                            seq - lost_seqs - 1, lost_seqs, self.node.peer_id.hex()[:12])
        # This relay never signs a head at or below a sequence it has itself adopted: the store it reads
        # is then BEHIND what this relay has seen (put back from an older copy), and a head built on it
        # would carry a sequence that already has another body. Seen with real processes: an old copy
        # without any statement got a second head 38 signed (an unpublished measurement, run n32_sr_attack). Only the
        # operator's statement moves publication, and then to a sequence above this floor.
        # UNCONDITIONAL (design ruling 2): whether or not the run seals relay_tier_policy.store_recovery.
        # A run that does not seal it has no statement: its leader then signs nothing until the store holds
        # the head this relay adopted again.
        _own_floor = getattr(self.acceptor, "floor", None)
        if (_own_floor is not None and _own_floor.lineage_id == self.binding["lineage_id"]
                and seq <= int(_own_floor.seq)):
            raise DynError(D.HEAD_BELOW_FLOOR,
                           f"the control store's newest head ({seq - lost_seqs - 1}) is behind this relay's own floor "
                           f"({int(_own_floor.seq)}): no head at sequence {seq} without the operator's store restore statement")
        crl = None
        prev_retained_deps = []
        prev_head_time = None
        if cur:
            old_row, _ = self.store.get(self.services_partition.key(f"heads/{seq - 1 - lost_seqs}"))
            old = S.CONTROL_HEAD.decode(old_row.value)
            prev_head_time = int(old["time_unix_ms"])
            data = self.sink.required_get(old["crl_cid"])
            if data is None and getattr(self, "_blackout_reentry_from_seq", None) == seq - 1 - lost_seqs:
                from mesh.control.blackout_resume import stage_committed_head_for_reentry
                stage_committed_head_for_reentry(self, seq - 1 - lost_seqs)
                data = self.sink.required_get(old["crl_cid"])
            if data is None:
                raise DynError(D.RETRY_UNAVAILABLE, "previous CRL unavailable")
            crl = S.CRL_DOC.decode(
                envelope.verify(
                    "crl", data, self.plan.control_service_pubkey
                ).body_bytes
            )
            old_bundle_raw = self.sink.required_get(old["head_bundle_cid"])
            if old_bundle_raw is not None:
                old_bundle = S.HEAD_BUNDLE.decode(old_bundle_raw)
                old_dep_raw = self.sink.required_get(old_bundle["dependency_vector_cid"])
                if old_dep_raw is not None:
                    for entry in cbor.decode(old_dep_raw):
                        rec = entry.get("record")
                        cid = entry.get("cid")
                        if rec in ("native-benchmark-result", "hardware", "benchmark") and ids.is_cid(cid):
                            if self.sink.required_get(cid) is not None:
                                prev_retained_deps.append((cid, rec))
        crl_env = C.CRL(
            **S.binding_of(self.binding),
            seq=crl["seq"] + 1 + lost_seqs if crl else 1,
            time_unix_ms=now,
            revoked=tuple(crl["revoked"]) if crl else (),
            revoked_tokens=tuple(crl["revoked_tokens"]) if crl else (),
            root_assertions=tuple(crl["root_assertions"]) if crl else (),
        ).sign(self.control_seed)
        # Pin registry and RelaySet to the same export revision.
        rev = self.store.revision()
        index, _ = self.store.get(
            S.Partition(self.binding["run_id"], "relays").key("relay-set/index"),
            revision=rev,
        )
        set_seq = RELAY_INDEX.decode(index.value)["set_seq"] if index else 1
        rs = build_relay_set(
            self.store,
            self.binding["run_id"],
            self.binding,
            self.control_seed,
            set_seq,
            revision=rev,
        )
        inputs = heads.HeadInputs(
            rs,
            self.plan.run_object_env,
            crl_env,
            self.quorum.voter_list_env(seq=seq, control_seed=self.control_seed),
            policy_objects=self.policy_objects, member_table_env=self.member_table_env,
            corpus_sources=self.composition.corpus_sources,
        )
        _t_pub0 = time.monotonic()
        exp = heads.export_snapshots(
            self._snapshot_store,
            self.binding["run_id"],
            dependencies=inputs.dependencies(),
            revision=rev,
        )
        _t_exp = time.monotonic()
        from .accepted_closure import ownership_dependencies
        with self.trace.stage('head.dependencies'):
            source_rows = cbor.decode(exp.combined)
            if self.ro['v'] == 2:
                # This pinned export cannot become coherent by staging its
                # state pages. Leave the elected T47 workers free to install
                # the remaining copies. Import still verifies the full cover.
                heads.require_coherent_policies(exp.source_entries, source_rows)
            with self._v5_publish_pin_scope():
                dependencies, objects = ownership_dependencies(source_rows,
                    run_object=self.ro, binding=self.binding, read_blob=self._publication_blob,
                    native_history=self._native_first_history, native_aggregation=self._native_aggregation,
                    control_seed=self.control_seed, verify_v5_descriptor=self._verify_v5_head_descriptor)
        _t_deps = time.monotonic()
        with self.trace.stage('head.stage_sources'):
            if objects:
                if hasattr(self.sink, 'put_delivery'):
                    self.sink.put_delivery(objects.items())
                else:
                    for cid, raw in objects.items():
                        self.sink.put(cid, raw)
        _t_stage = time.monotonic()
        # Re-sign the CRL right before import/publish so slow snapshot exports
        # under heavy host load cannot push crl.time_unix_ms past max_skew (B2.2).
        crl_now = max(crl["time_unix_ms"], self.clock()) if crl else self.clock()
        crl_env = C.CRL(
            **S.binding_of(self.binding),
            seq=crl["seq"] + 1 + lost_seqs if crl else 1,
            time_unix_ms=crl_now,
            revoked=tuple(crl["revoked"]) if crl else (),
            revoked_tokens=tuple(crl["revoked_tokens"]) if crl else (),
            root_assertions=tuple(crl["root_assertions"]) if crl else (),
        ).sign(self.control_seed)
        inputs.crl_env = crl_env
        live_issuer_deps = self._live_qualified_issuer_dep(crl_env)
        if live_issuer_deps:
            dependencies = tuple(dependencies) + live_issuer_deps
        if prev_retained_deps:
            have_cids = {cid for cid, _ in dependencies}
            extra = tuple((cid, rec) for cid, rec in prev_retained_deps if cid not in have_cids)
            if extra:
                dependencies = tuple(dependencies) + extra
        inputs.source_dependencies = dependencies
        # The document inventory is derived from this pinned cut and does
        # not change its rows or revisions. The importer independently reads
        # every source again at those revisions before committing the copy.
        exp = exp.with_dependencies(inputs.dependencies())
        policy = S.POLICY_COPIES.decode(exp.policy_bytes)
        order_bytes = self._closure_blob(policy["orders_cid"])
        if order_bytes is None:
            orders, _ = self.store.range_prefix(
                self.services_partition.key("order/"), revision=exp.revision
            )
            order_bytes = cbor.encode(
                cbor.sorted_iarray(
                    [cbor.decode(row.value) for row in orders], ("participant_id",)
                )
            )
            if ids.cid(order_bytes) != policy["orders_cid"]:
                raise DynError(
                    D.RETRY_UNAVAILABLE, "committed orders closure unavailable"
                )
        cbor.check_iarray(cbor.decode(order_bytes), ("participant_id",))
        array_bytes = self._closure_blob(policy["controls_cid"])
        if array_bytes is None:
            control_rows, _ = self.store.range_prefix(
                self.services_partition.key("control/"), revision=exp.revision
            )
            control_array = cbor.sorted_iarray(
                [controls.RUNTIME_CONTROL.decode(row.value) for row in control_rows],
                ("name",),
            )
            array_bytes = cbor.encode(control_array)
            if ids.cid(array_bytes) != policy["controls_cid"]:
                raise DynError(
                    D.RETRY_UNAVAILABLE, "committed controls closure unavailable"
                )
        else:
            control_array = cbor.decode(array_bytes)
            cbor.check_iarray(control_array, ("name",))
        values = {}
        for control in control_array:
            value_cid = control["values_cid"]
            value_bytes = self._closure_blob(value_cid)
            if value_bytes is None:
                # [DECISION] Restore a missing retained value only from its
                # CID-checked quorum blob at the export revision, never newer rows.
                value, _ = self.store.get(
                    self.services_partition.key("control-blob/" + value_cid.hex()),
                    revision=exp.revision,
                )
                if value is None or ids.cid(value.value) != value_cid:
                    raise DynError(
                        D.RETRY_UNAVAILABLE, "committed control value unavailable"
                    )
                value_bytes = value.value
            values[value_cid] = value_bytes
        controls.trainer_view_controls(
            exp.policy_bytes, [cbor.encode(row) for row in control_array], values
        )
        self.sink.put(policy["controls_cid"], array_bytes)
        for value_cid, value_bytes in values.items():
            self.sink._control_value_cids.add(value_cid)
            self.sink.put(value_cid, value_bytes)
        self.sink.put(policy["orders_cid"], order_bytes)
        for document in (
            inputs.relay_set_env,
            inputs.run_object_env,
            inputs.crl_env,
            inputs.voter_list_env,
        ):
            self.sink.put(ids.cid(document), document)
        if (
            (getattr(self, "_draining", None) is not None and self._draining.is_set())
            or (getattr(self, "_stop", None) is not None and self._stop.is_set())
        ):
            return
        with self.trace.stage('head.import'):
            out = self._import_snapshot_with_blob_recovery(exp, guard=lead.guard, inputs=inputs)
        _t_imp = time.monotonic()
        if not out.ok:
            raise DynError(out.status, out.detail)
        if refresh_selection and 'cpu_ownership' in self.ro and self.ro.get('cpu_lifecycle', {}).get('v') == 2:
            folded = self.caches['ownership'].get('head/0')
            if ((folded is not None and folded.mod_revision > exp.revision and self._is_trained_fold(folded))
                    or self._fourth_step_changed_during_export(source_rows, exp.revision)
                    or self._handoff_changed_during_export(source_rows)
                    or self._departure_changed_during_export(source_rows, exp.revision)):
                # No T43 identity has been allocated. Select and verify a
                # whole new quorum cut once. Pending journals above always
                # resume their original bytes and election checks.
                return self._publish_once(lead, refresh_selection=False)
        # A complete reservation pair can arrive after snapshot import, while
        # T43 verifies its closure and stages the private journal. T58 needs
        # both reservations in the same signed E2 cut. Likewise the target
        # needs T06 COMPLETE after DONE. Re-export at most once at allocation.
        before_allocate = None
        if refresh_allocation and 'cpu_ownership' in self.ro and self.ro.get('cpu_lifecycle', {}).get('v') == 2:
            before_allocate = self._handoff_allocation_check(source_rows, exp.revision)
        with self.trace.stage('head.commit'):
            wall_now = self.clock()
            max_skew_ms = int(self.ro["timing"]["max_skew"])
            t_stale_ms = int(self.ro["timing"]["T_stale"])
            publish_now = wall_now
            if (
                wall_now - crl_now > max_skew_ms
                and wall_now - crl_now <= max(max_skew_ms, t_stale_ms // 2)
            ):
                # import_snapshot() ran past max_skew under heavy host load,
                # while the CRL/snapshot cut is still well within T_stale.
                # Stamp the head at the cut's valid B2.2 window rather than
                # discarding the verified import and starving past T_stale.
                publish_now = min(wall_now, crl_now + max(0, max_skew_ms - 500))
                if prev_head_time is not None:
                    publish_now = max(publish_now, prev_head_time)
            try:
                out, head_env, pointer = self._publisher.publish(
                    inputs, guard=lead.guard, now_ms=publish_now, before_allocate=before_allocate
                )
            except _HandoffSourceAdvanced:
                return self._publish_once(lead, refresh_selection=False, refresh_allocation=False)
        if not out.ok:
            if (
                retry_skew
                and out.status == D.REFUSED_STATE
                and 'max_skew' in (out.detail or '')
            ):
                return self._publish_once(
                    lead,
                    refresh_selection=refresh_selection,
                    refresh_allocation=refresh_allocation,
                    retry_skew=False,
                )
            raise DynError(out.status, out.detail)
        self._heads_refused_since = None      # a head was committed (see _heads_leader_gives_up)
        _t_pub_done = time.monotonic()
        token = (
            self._head_change_token(revision=exp.revision)
            if out.status != D.IDEMPOTENT_REPLAY
            else None
        )
        _fin_timings = self._finish_head(out, head_env, pointer, lead.guard, token=token,
            preparation_started_ms=now)
        _t_done = time.monotonic()
        _slow_thresh = float(os.environ.get("MESH_HEAD_PUBLISH_SLOW_S", "2.0") or "2.0")
        _log_all = os.environ.get("MESH_HEAD_PUBLISH_LOG_ALL", "0").strip().lower() not in ("", "0", "false", "no", "off")
        _tot_s = _t_done - _t_pub0
        _pub_s = _t_pub_done - _t_imp
        _acc_s = _fin_timings["accept_s"]
        _mnt_s = _fin_timings["maintain_s"]
        _gc_s = _fin_timings["gc_s"]
        if _tot_s >= _slow_thresh:
            log.warning(
                "HEAD_PUBLISH_SLOW seq=%d total_s=%.2f export_s=%.2f deps_s=%.2f stage_s=%.2f import_s=%.2f commit_finish_s=%.2f publish_s=%.2f accept_s=%.2f maintain_s=%.2f gc_s=%.2f",
                seq,
                _tot_s,
                _t_exp - _t_pub0,
                _t_deps - _t_exp,
                _t_stage - _t_deps,
                _t_imp - _t_stage,
                _t_done - _t_imp,
                _pub_s,
                _acc_s,
                _mnt_s,
                _gc_s,
            )
        elif _log_all:
            log.info(
                "HEAD_PUBLISH_TIMING seq=%d total_s=%.4f export_s=%.4f deps_s=%.4f stage_s=%.4f import_s=%.4f commit_finish_s=%.4f publish_s=%.4f accept_s=%.4f maintain_s=%.4f gc_s=%.4f",
                seq,
                _tot_s,
                _t_exp - _t_pub0,
                _t_deps - _t_exp,
                _t_stage - _t_deps,
                _t_imp - _t_stage,
                _t_done - _t_imp,
                _pub_s,
                _acc_s,
                _mnt_s,
                _gc_s,
            )

    def _finish_head(self, out, head_env, pointer, guard, *, token, preparation_started_ms=None):
        if not out.ok:
            raise DynError(out.status, out.detail)
        _t_fin0 = time.monotonic()
        head = envelope.open_envelope(head_env)["_body"]
        try:
            # Stage the immutable head blob BEFORE taking _head_lock so
            # DynBlob staging never inverts _head_lock -> _dyn_prepare_lock.
            fast_path = heads.head_publish_fast_path_enabled()
            head_cid = ids.cid(head_env)
            if not (fast_path and hasattr(self.sink, "_staged") and self.sink._staged(head_cid, head_env)):
                self.sink.put(head_cid, head_env)
            # The pointer blob confers no authority until latest.cbor names it.
            ptr_cid = ids.cid(pointer)
            if not (fast_path and hasattr(self.sink, "_staged") and self.sink._staged(ptr_cid, pointer)):
                self.sink.put(ptr_cid, pointer)
            # Readers hold this lock through their closing trust/floor check.
            # A leader's local pointer must obey the same serialization as
            # follower delivery; otherwise current() can adopt it mid-cut.
            # priority() only orders waiters; the lock itself must be held so
            # no reader sees the adopted head before latest.cbor names it.
            with self._head_lock.priority(), self._head_lock:
                # R1 reads HeadAcceptor.adopted directly. Publish only after
                # the same complete signature/closure/floor verification used
                # by follower delivery, rather than waiting for an observer
                # to repair the leader's old adopted fence cut.
                self._accept_head(pointer)
                self.sink.publish(head_env, pointer)
                if self.sidecar is not None:
                    self.sidecar.request_publication()
        except DynError as exc:
            if exc.status == D.HEAD_STALE:
                # If a former leader stopped after committing heads/<seq> before
                # acking head-pending.cbor and later takes over leadership after
                # >T_stale while another relay has already published a strictly
                # newer fresh head, _accept_head raises HEAD_STALE before
                # HEAD_BELOW_FLOOR. Ack the superseded pending receipt cleanly
                # (same invariant as HEAD_BELOW_FLOOR below) without adopting it.
                cur_head = None
                try:
                    cur_head = self.current_head()
                except DynError:
                    cur_head = None
                if cur_head is not None and cur_head.head["seq"] > head["seq"]:
                    log.info(
                        "HEAD_PENDING_SUPERSEDED_STALE_ACK pending_seq=%s current_seq=%s peer=%s",
                        head["seq"],
                        cur_head.head["seq"],
                        self.node.peer_id.hex()[:12],
                    )
                else:
                    # Otherwise, under a valid root-signed blackout re-entry
                    # covering <= durable_head_seq, ack the already-committed
                    # pre-blackout pending state (without adopting or publishing it)
                    # so the next tick can publish a fresh head seq+1.
                    reentry_from = getattr(self, "_blackout_reentry_from_seq", None)
                    if reentry_from is None:
                        self._blackout_reentry_compares()
                        reentry_from = getattr(self, "_blackout_reentry_from_seq", None)
                    if reentry_from is not None and head["seq"] <= reentry_from:
                        log.info(
                            "BLACKOUT_REENTRY_ACK_STALE_PENDING seq=%s reentry_from=%s peer=%s",
                            head["seq"],
                            reentry_from,
                            self.node.peer_id.hex()[:12],
                        )
                    else:
                        raise
            elif exc.status != D.HEAD_BELOW_FLOOR:
                raise
            else:
                # A resumed old receipt can be superseded by a later writer. Adopt
                # the newer committed complete head before acknowledging the old one.
                if self.current_head().head["seq"] <= head["seq"]:
                    raise

        self._publisher.ack(head["seq"])
        reentry_from = getattr(self, "_blackout_reentry_from_seq", None)
        if reentry_from is not None and head["seq"] > reentry_from:
            self._blackout_reentry_from_seq = None
            from mesh.control.blackout_resume import consume_blackout_reentry
            consume_blackout_reentry(self, new_seq=head["seq"], from_seq=reentry_from)
            log.info(
                "BLACKOUT_REENTRY_COMPLETED from_seq=%s new_seq=%s peer=%s",
                reentry_from,
                head["seq"],
                self.node.peer_id.hex()[:12],
            )
        self._last_head_time = head["time_unix_ms"]
        self._last_head_preparation_ms = max(0, self.clock() - (
            self._last_head_time if preparation_started_ms is None else preparation_started_ms))
        self._last_head_sources = token
        self._head_dirty_at = 0
        _t_acc = time.monotonic()
        with self.trace.stage('head.maintain'):
            self._maintain_heads(guard)
        _t_mnt = time.monotonic()
        with self.trace.stage('head.gc'):
            _hp_block = self._head_publication_block()
            _born_late_ms = self.clock() - head["time_unix_ms"]
            if _hp_block is not None and _born_late_ms > 1000 * _hp_block["fresh_first_s"]:
                # Sealed head_publication.fresh_first_s only: this head was stamped that long before its
                # publication ended. The next head renews every relay's freshness: no blob sweep first.
                log.warning("HEAD_PUBLISH_LATE seq=%d stamped_before_end_s=%.1f t_stale_s=%.0f: blob sweep left "
                            "to a later head", head["seq"], _born_late_ms / 1000.0,
                            self.ro["timing"]["T_stale"] / 1000.0)
            else:
                # (sealed store_priority: the sweep keeps the publication's place ahead of the line. It holds
                # the store's lock as long either way; waiting in the line first cost the leader up to 11.7 s
                # between two heads: rung 32622f3ef_p01_s101.)
                self._gc_blobs()
        _t_gc = time.monotonic()
        return {
            "accept_s": _t_acc - _t_fin0,
            "maintain_s": _t_mnt - _t_acc,
            "gc_s": _t_gc - _t_mnt,
        }

    def _maintain_heads(self, guard):
        for out in self._publisher.maintain(guard):
            if not out.ok:
                raise DynError(out.status, out.detail)

    def _retained_head_roots(self):
        # The delivery namespace holds the transport copies of many heads.
        # Inventory keys first so its pages never cross etcd during local GC.
        partition = self.services_partition
        inventory, cut = self.store.range_prefix(partition.key("heads/"), keys_only=True)
        row_budget = _cb.cache_budget_bytes("head_root_rows")
        fast = head_gc_fast_enabled() and row_budget > 0
        row_cache = getattr(self, "_head_root_rows_cache", None) if fast else None
        if fast and not isinstance(row_cache, _cb.ByteBoundedOrderedDict):
            row_cache = self._head_root_rows_cache = _cb.ByteBoundedOrderedDict("head_root_rows")
        elif not fast:
            old_rc = getattr(self, "_head_root_rows_cache", None)
            if isinstance(old_rc, dict) and old_rc:
                old_rc.clear()
        wanted = []
        missing_keys = []
        for row in inventory:
            parts = partition.suffix_of(row.key).split("/")
            if parts[-1].isdigit() and (len(parts) == 2 or parts[:-1] == ["heads", "bundle"]):
                cache_key = (row.key, row.mod_revision)
                wanted.append((row.key, cache_key))
                if not fast or cache_key not in row_cache:
                    missing_keys.append(row.key)
        fetched = {}
        batch = T.Txn(partition).max_ops
        for offset in range(0, len(missing_keys), batch):
            group = missing_keys[offset:offset + batch]
            found, revision = self.store.get_many(group, revision=cut)
            for key in group:
                row = found.get(key)
                if revision != cut or row is None or row.key != key:
                    raise DynError(D.RETRY_UNAVAILABLE, "retained head inventory changed at its pinned revision")
                fetched[key] = row
        if fast:
            next_cache = _cb.ByteBoundedOrderedDict("head_root_rows")
            for key, cache_key in wanted:
                row = fetched[key] if key in fetched else row_cache[cache_key]
                next_cache.put_sized(
                    cache_key,
                    row,
                    96 + len(key) + _cb.estimate_row_bytes(row),
                    max_bytes=row_budget,
                )
                yield row
            self._head_root_rows_cache = next_cache
        else:
            for key, _ in wanted:
                yield fetched[key]

    # Sealed relay tier policy only. Longest time unreferenced head blobs stay on disk before a
    # sweep, and the memory for verified local blob reads.
    HEAD_BLOB_SWEEP_INTERVAL_S = 30.0
    VERIFIED_READ_CACHE_BYTES = 64 * 1024 * 1024

    def _gc_blobs(self):
        # The publisher and delivery observer share the same physical files.
        # Finish each sweep before selecting the next inventory revision.
        ro = getattr(self, "ro", None)
        if isinstance(ro, dict) and isinstance(ro.get("relay_tier_policy"), dict):
            # The sweep only frees disk: it walks the closure of every retained head, and after
            # every head it cost the publisher a seventh of its publish time and every follower
            # more than a quarter of its adoption time. Between sweeps a relay keeps at most the
            # blobs of the heads of one interval (a few megabytes).
            last = getattr(self, "_head_gc_last_mono", None)
            now = time.monotonic()
            if last is not None and now - last < self.HEAD_BLOB_SWEEP_INTERVAL_S:
                self._head_gc_skipped = getattr(self, "_head_gc_skipped", 0) + 1
                return
            self._head_gc_last_mono = now
        with self._head_gc_lock:
            self._collect_retained_blobs()

    def _collect_retained_blobs(self):
        # Mark the transitive closure of every retained body at one quorum revision.
        # Keep identity artifacts and local member/projection blobs owned by other loops.
        keep = set()
        links = getattr(self, "_head_links", {})
        fast = head_gc_fast_enabled()
        seen_immutable = set()
        imm_names = (
            self.sink.immutable_names_snapshot()
            if (fast and hasattr(self.sink, "immutable_names_snapshot"))
            else None
        )
        sink_files = None
        if fast:
            try:
                sink_files = {entry.name for entry in os.scandir(self.sink.directory)}
            except OSError:
                sink_files = None

        def _is_immutable_cid(cid):
            if cid in seen_immutable:
                return True
            if imm_names is not None:
                if cid.hex() in imm_names:
                    seen_immutable.add(cid)
                    return True
                return False
            if self.sink.is_immutable(cid):
                seen_immutable.add(cid)
                return True
            return False

        def visit(value, edges=None):
            if isinstance(value, dict):
                for item in value.values():
                    visit(item, edges)
            elif isinstance(value, list):
                for item in value:
                    visit(item, edges)
            elif isinstance(value, bytes):
                if ids.is_cid(value):
                    if edges is not None:
                        edges.add(value)
                        return
                    if value in keep:
                        return
                    if _is_immutable_cid(value):
                        return
                    keep.add(value)
                    if value not in links:
                        if sink_files is not None and value.hex() not in sink_files:
                            return
                        data = self.sink.get(value)
                        if data is None:
                            return
                        children = set()
                        try:
                            visit(cbor.decode(data), children)
                        except (DynError, cbor.CanonicalError):
                            pass  # opaque value blob: its bytes are still retained
                        # [DECISION] Verified CID bytes have immutable edges.
                        # Cache reachability only; every serving/authentication
                        # read still verifies local bytes through CIDStore.get.
                        links[value] = frozenset(children)
                    for child in links[value]:
                        visit(child)
                else:
                    try:
                        visit(cbor.decode(value), edges)
                    except (DynError, cbor.CanonicalError):
                        pass

        meta_budget = _cb.cache_budget_bytes("head_root_meta")
        fast_meta = fast and meta_budget > 0
        root_meta_cache = getattr(self, "_head_root_meta_cache", None) if fast_meta else None
        if fast_meta and not isinstance(root_meta_cache, _cb.ByteBoundedOrderedDict):
            root_meta_cache = self._head_root_meta_cache = _cb.ByteBoundedOrderedDict("head_root_meta")
        elif not fast_meta:
            old_mc = getattr(self, "_head_root_meta_cache", None)
            if isinstance(old_mc, dict) and old_mc:
                old_mc.clear()
        next_root_meta = _cb.ByteBoundedOrderedDict("head_root_meta") if fast_meta else None
        control_seed = getattr(self, "control_seed", None)
        seed_tag = (
            ids.sha256(control_seed)[:8]
            if (fast_meta and control_seed is not None)
            else None
        )
        for row in self._retained_head_roots():
            suffix = self.services_partition.suffix_of(row.key)
            if fast_meta:
                mod_rev = getattr(row, "mod_revision", None)
                meta_key = (
                    (row.key, mod_rev, seed_tag)
                    if mod_rev is not None
                    else (row.key, ids.sha256(row.value), seed_tag)
                )
                cached = root_meta_cache.get(meta_key)
                if cached is None:
                    direct = set()
                    visit(cbor.decode(row.value), direct)
                    if suffix.count("/") == 1 and self.control_seed is not None:
                        env = envelope.sign("control-head", row.value, self.control_seed)
                        root_keep_cid = ids.cid(env)
                    else:
                        root_keep_cid = ids.cid(row.value)
                    cached = (frozenset(direct), root_keep_cid)
                direct_cids, root_keep_cid = cached
                meta_cost = 192 + len(row.key) + 88 * len(direct_cids)
                next_root_meta.put_sized(meta_key, cached, meta_cost, max_bytes=meta_budget)
                for cid in direct_cids:
                    visit(cid)
                keep.add(root_keep_cid)
            else:
                visit(cbor.decode(row.value))
                if suffix.count("/") == 1 and self.control_seed is not None:
                    env = envelope.sign("control-head", row.value, self.control_seed)
                    keep.add(ids.cid(env))
                else:
                    keep.add(ids.cid(row.value))
        if fast_meta:
            self._head_root_meta_cache = next_root_meta
        pointer = self.sink.pointer()
        if self.accepted is not None:
            keep.add(self.accepted.head_cid)
        if pointer:
            keep.add(ids.cid(pointer))
            visit(cbor.decode(pointer))
        for v in self.relays.values():
            for doc in [
                v["relay_cert"],
                v["operator_cert"],
                *([v["control_member_cert"]] if "control_member_cert" in v else []),
                *v.get("head_signer_certs", []),
            ]:
                keep.add(ids.cid(doc))
        # Other leaders can be producing member/copy blobs concurrently; only the
        # heads-owned blobs tracked after prior ack are eligible for deletion.
        previous = getattr(self, "_head_blobs", set())
        evicted = previous - keep
        keep_all = set(keep) | set(getattr(self.sink, "_control_value_cids", ()))
        evict_safe = evicted - keep_all
        gc_enabled = head_blob_gc_enabled(getattr(self, "ro", None))
        if not gc_enabled:
            # Base 589306942 path when blob GC is off: do not take an exclusive lock around sink eviction.
            if hasattr(self, "_relay_offload_hold_active") and self._relay_offload_hold_active():
                self._head_blobs = previous | keep
                self._head_links = {cid: children for cid, children in links.items() if cid in self._head_blobs}
                return
            for cid in evicted:
                if sink_files is not None and cid.hex() not in sink_files:
                    continue
                (self.sink.directory / cid.hex()).unlink(missing_ok=True)
            if evicted:
                self.sink._bridged.difference_update(evicted)
                self.sink._verified_local.difference_update(evicted)
            skipped_hold = False
            if getattr(self, "composition", None) is not None and hasattr(self.composition, "gc_accepted_closure"):
                skipped_hold = bool(
                    self.composition.gc_accepted_closure(
                        evict_cids=evict_safe, keep_cids=keep_all, min_age_s=0.0
                    )
                )
        else:
            # Hold the non-blocking exclusive offload-GC lock continuously across BOTH
            # sink unlinks AND store GC (closes G5c TOCTOU race). If an offloader holds
            # the shared lock, persist previous|keep to head-blobs.cbor (closes G5a) and
            # warn if the hold exceeds one offload cycle (closes G5d).
            with self._acquire_offload_gc_hold_lock() as gc_lock_ok:
                if not gc_lock_ok:
                    now_m = time.monotonic()
                    first_held = getattr(self, "_offload_gc_hold_since", None)
                    if first_held is None:
                        self._offload_gc_hold_since = now_m
                    else:
                        warn_s = float(os.environ.get("MESH_OFFLOAD_HOLD_WARN_S", "1800") or "1800")
                        if now_m - first_held >= warn_s:
                            log.warning(
                                "OFFLOAD_GC_HOLD_LONG elapsed_s=%.1f deferred_cids=%d",
                                now_m - first_held,
                                len(evicted),
                            )
                    self._head_blobs = previous | keep
                    self._head_links = {cid: children for cid, children in links.items() if cid in self._head_blobs}
                    atomic_write(
                        self.config.state_dir / "head-blobs.cbor",
                        cbor.encode(cbor.sorted_set(list(self._head_blobs))),
                    )
                    return
                self._offload_gc_hold_since = None
                for cid in evicted:
                    if sink_files is not None and cid.hex() not in sink_files:
                        continue
                    (self.sink.directory / cid.hex()).unlink(missing_ok=True)
                if evicted:
                    self.sink._bridged.difference_update(evicted)
                    self.sink._verified_local.difference_update(evicted)
                skipped_hold = False
                if getattr(self, "composition", None) is not None and hasattr(self.composition, "gc_accepted_closure"):
                    gc_kwargs = dict(evict_cids=evict_safe, keep_cids=keep_all, min_age_s=0.0)
                    if getattr(self.composition, "_supports_hold_lock_acquired", False):
                        gc_kwargs["hold_lock_acquired"] = True
                    skipped_hold = bool(self.composition.gc_accepted_closure(**gc_kwargs))
        self._head_blobs = (previous | keep) if skipped_hold else keep
        self._head_links = {cid: children for cid, children in links.items() if cid in self._head_blobs}
        atomic_write(
            self.config.state_dir / "head-blobs.cbor",
            cbor.encode(cbor.sorted_set(list(self._head_blobs))),
        )

    @contextmanager
    def _acquire_offload_gc_hold_lock(self):
        """Acquire non-blocking exclusive `.offload_gc_hold.lock` across sink+store GC (G5c, F8).

        Fail-closed: if the lock file cannot be opened or locked, yield False so no
        collection runs without holding the lock. Never catch exceptions raised inside
        the guarded block.
        """
        lock_path = self.sink.directory.parent / ".offload_gc_hold.lock"
        fd = -1
        acquired = False
        try:
            fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR, 0o600)
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            acquired = True
        except OSError:
            if fd >= 0:
                try:
                    os.close(fd)
                except OSError:
                    pass
                fd = -1
            acquired = False
        try:
            yield acquired
        finally:
            if fd >= 0:
                try:
                    fcntl.flock(fd, fcntl.LOCK_UN)
                finally:
                    os.close(fd)

    def _relay_offload_hold_active(self) -> bool:
        """Return True if checkpoint_offload holds a shared GC-hold lock on this relay dir."""
        lock_path = self.sink.directory.parent / ".offload_gc_hold.lock"
        if not lock_path.exists():
            return False
        fd = -1
        try:
            fd = os.open(str(lock_path), os.O_RDWR)
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return True
            fcntl.flock(fd, fcntl.LOCK_UN)
            return False
        except OSError:
            return False
        finally:
            if fd >= 0:
                os.close(fd)

    @staticmethod
    def _is_trained_fold(row):
        try:
            head = EXPERT_HEAD.decode(row.value)
        except DynError:
            return False
        return (head['block'], head['term'], head['fold_seq']) == (0, 1, 2)

    def _final_r1(self, row, pid):
        if row is None:
            return False
        session = M.SESSION_RECORD.decode(row.value)
        return ((session['participant_id'], session['incarnation']) == (pid, 1)
                and session['rank_progress'] == [S.cpu_qualification_steps(self.ro)])

    def _final_r1_pair_watched(self):
        return all(self._final_r1(self.caches['members'].get('sess/'+pid), pid)
                   for pid in self._terminal_r1_keys.values())

    def _wake_grants_consumers(self, revision, changes):
        self.composition.data_service.grants_changed(revision, changes)
        if heads.legacy_grants_cut_enabled(self.ro):
            range_pfx = S.Partition(self.binding["run_id"], "grants").key("range/")
            if any(key.startswith(range_pfx) and row is not None for key, row in changes):
                self._service_wakes['services', 'heads'].set()
        if not self._terminal_r1_keys:
            return
        for key, row in changes:
            pid = self._fourth_work_keys.get(key)
            if pid is None or row is None:
                continue
            progress = S.CPU_WORK_PROGRESS.decode(row.value)
            if (S.binding_of(progress) != S.binding_of(self.binding)
                    or (progress['participant_id'], progress['incarnation'], progress['capture_seq']) != (pid, 1, 4)):
                continue
            self._service_wakes['services', 'heads'].set()
            self._queue_accepted_wake(('ownership', 'source-proj'), 'grants', pid, row.mod_revision)

    def _queue_accepted_wake(self, service, domain, source, revision):
        with self._head_lock:
            self._pending_accepted_wakes[domain, source, service] = revision
            # A local watch may trail the elected publisher.
            self._wake_accepted_consumers(self.accepted)

    def accepted_source_revisions(self, accepted):
        if accepted is None:
            return {}
        bundle = S.HEAD_BUNDLE.decode(self.sink.required_get(accepted.head['head_bundle_cid']))
        vector = cbor.decode(self.sink.required_get(bundle['source_vector_cid']))
        return {row['domain']: row['revision'] for row in vector if row['partition'] == '0'}

    def _wake_accepted_consumers(self, accepted):
        if not self._pending_accepted_wakes or accepted is None:
            return
        revisions = self.accepted_source_revisions(accepted)
        for source_key, revision in tuple(self._pending_accepted_wakes.items()):
            domain, _, service = source_key
            if revision <= revisions[domain]:
                # Each consumer reacquires its own original source and election.
                self._service_wakes[service].set()
                del self._pending_accepted_wakes[source_key]

    def _wake_members_consumers(self, revision, changes):
        if (self._terminal_r1_keys and not self._terminal_r1_notified
                and any(key in self._terminal_r1_keys and self._final_r1(row, self._terminal_r1_keys[key])
                        for key, row in changes)
                and self._final_r1_pair_watched()):
            # The numerical R1s only schedule the elected publisher. It
            # still verifies the entire signed cut and its original lease.
            self._terminal_r1_notified = True
            self._service_wakes['services', 'heads'].set()
        fence = self.members_partition.key('fence/')
        if any(row is not None and key.startswith(fence) for key, row in changes):
            # The watch has already installed the whole revision, including
            # the retired member. Each destination now reads the original
            # member source and checks its own live election before T08.
            for domain in P.AUTHORIZING:
                self._service_wakes[domain, 'members-proj'].set()
        reservation_prefix = self.members_partition.key('capacity-reservation/')
        prefixes = (reservation_prefix, self.members_partition.key('terminal-slot/'),
                    self.members_partition.key('cpu-departure-proof/'))
        revoke = self.members_partition.key('revoke/')
        if any(row is not None and (key.startswith(prefixes) or key.startswith(revoke)
               and M.SUPERSESSION_RECORD.decode(row.value)['stage'] == 'COMPLETE') for key, row in changes):
            self._service_wakes['services', 'heads'].set()

        for key, row in changes:
            if row is None or not key.startswith(reservation_prefix):
                continue
            reservation = M.CAPACITY_RESERVATION.decode(row.value)
            pid = reservation['participant_id']
            # The donor reserves its own slot before the target slot. A
            # watch delivery can arrive on either side of local acceptance.
            reservation_key = S.rest('capacity-reservation', pid, reservation['reservation_id'])
            if (reservation['slot_kind'] == 'target' and reservation['state'] == 'RESERVED'
                    and reservation['block'] == 0 and reservation['incarnation'] == 1
                    and reservation['reservation_id'] == 'target-' + reservation['workflow_id']
                    and any(subject['participant_id'] == pid for subject in self.ro['cpu_execution']['subjects'])
                    and key == self.members_partition.key(reservation_key)):
                self._queue_accepted_wake(('ownership', 'source-proj'), 'members', pid, row.mod_revision)

    def _wake_ownership_consumers(self, revision, changes):
        # The watch schedules a full guarded publication. It grants no head
        # or training authority.
        ownership = self.caches['ownership'].p
        head_key = ownership.key('head/0')
        point_key = ownership.key('safe-point/0')
        transfer_key = ownership.key('xfer/0')
        for changed, row in changes:
            if changed == transfer_key and row is not None:
                # The planner and native RPCs can commit on a different relay.
                # Wake the elected publisher for the paired ownership change.
                # Its tick checks the accepted E2, transfer and original lease.
                self._service_wakes['services', 'heads'].set()
            if changed == head_key and row is not None and self._is_trained_fold(row):
                self._service_wakes['services', 'heads'].set()
                if ('services', 'supervisor') in self._service_wakes and self.cpu_drain_operator.intent is not None:
                    self._queue_accepted_wake(('services', 'supervisor'), 'ownership', 'head/0', row.mod_revision)
            if changed == point_key and row is not None:
                # T58 committed the point on ownership/0. Wake the local
                # planner, including when a different relay projected it.
                # Its tick still obtains the election and all T13 predicates.
                planner = self.composition.cpu_owner_service
                if planner is not None:
                    planner.request_reconcile()

    def _founding_work_cohort_changed(self, changes):
        """Schedule T43 when the last projected work in this batch arrives."""
        prefix = self.services_partition.key('productive-work/')
        changed = {key for key, row in changes if row is not None and key.startswith(prefix)}
        if not changed:
            return False

        from mesh.runtime.cpu_faa_work import KERNELS, work_identity
        expected = set()
        for subject in self.ro['cpu_execution']['subjects']:
            pid = subject['participant_id']
            row = self.cache.get(S.rest('cpu-work-batch', pid, 1))
            if row is None:
                return False
            try:
                batch = S.CPU_WORK_BATCH.decode(row.value)
                for name in KERNELS:
                    wid = work_identity(self.ro, name, pid, batch['work_cids'])
                    expected.add('productive-work/' + wid.hex())
            except DynError:
                return False
        return (any(self.services_partition.key(key) in changed for key in expected)
                and all(self.cache.get(key) is not None for key in expected))

    def _wake_head_observer(self, revision, changes):
        # The watch only schedules a new read. The observer fetches the
        # committed pointer and verifies the entire closure at its own cut.
        current = self.services_partition.key("heads/current")
        if any(key == current for key, _ in changes):
            self._head_changed.set()
        policy = self.services_partition.key("policy")
        if any(key == policy and row is not None for key, row in changes):
            # A committed T45 can invalidate ordinary role reads until all
            # original elected T47 writers copy it. Wake their existing
            # workers. Every writer still reads quorum and proves its CAS.
            for (_, service), wake in self._service_wakes.items():
                if service == 'policy-proj':
                    wake.set()

        # A complete founding round can unblock both physical installers.
        # Use the watch only to interrupt the elected publisher's idle wait.
        # Its next tick still reads quorum and verifies the complete source,
        # original election, signer, coalescing gate and publication CAS.
        if not self.ro.get('bootstrap_contributors_cid'):
            return
        if self._founding_work_cohort_changed(changes):
            self._service_wakes['services', 'heads'].set()
        names = ('indexer', 'router')
        admission_prefix = self.services_partition.key('faa-admit/')
        if any(row is not None and key.startswith(admission_prefix) for key, row in changes):
            # Only the last founding N can unblock canonicalization. The watch
            # schedules the publisher; its next tick reads and validates the
            # original quorum rows, election and accepted head independently.
            complete = all(self.cache.get(S.rest('faa-admit', name, subject['participant_id'], 1, 1))
                is not None for subject in self.ro['cpu_execution']['subjects'] for name in names)
            if complete:
                self._service_wakes['services', 'heads'].set()
        round_keys = {self.services_partition.key('faa/'+name) for name in names}
        if not any(row is not None and key in round_keys for key, row in changes):
            return
        for name in names:
            row = self.cache.get('faa/'+name)
            if row is None:
                return
            try:
                value = S.FAA_RECORD_V2.decode(row.value)
            except DynError:
                return
            if (value['name'], value['term'], value['version'], value['round'], value['settlement']) != (
                    name, 2, 1, 1, 'canonical'):
                return
        self._service_wakes['services', 'heads'].set()

    def _observe(self):
        with self.store.request_cancellation(self._stop):
            self._observe_until_stopped()

    def _observe_until_stopped(self):
        while not self._stop.is_set():
            self._head_changed.clear()
            try:
                if self.sidecar is not None and self.sidecar.failure is not None:
                    self.sidecar_error = self.sidecar.failure
                    log.error('certified sidecar publication failed: %s', self.sidecar_error)
                    self._stop.set()
                    self.announce_down()
                    return
                if self._relay_session_recovery_sealed():
                    self._recover_relay_session_if_lost()
                if self._authority_watch() is not None and self._stop.is_set():
                    return      # sealed authority_loss_exit_s: the process ends (run_backbone reads authority_lost_exit)
                self._budget_sample()
                self._receive_head()
                self.current_head()
                if (self._sidecar_requested and self.sidecar is None and self.sidecar_error is None
                        and time.monotonic() >= getattr(self, "_sidecar_retry_not_before", 0.0)):
                    try:
                        self.start_sidecar()
                        self._sidecar_retry_attempts = 0
                        self._sidecar_retry_first_mono = None
                        self.sidecar_alarm = None
                    except DynError as exc:
                        sealed_retry = (
                            isinstance(getattr(self, "ro", None), dict)
                            and isinstance(self.ro.get("relay_tier_policy"), dict)
                        )
                        retryable = (
                            D.RETRY_UNAVAILABLE,
                            D.HEAD_STALE,
                            D.HEAD_BELOW_FLOOR,
                            D.RECORD_REJECTED,
                        )
                        if not sealed_retry and exc.status not in retryable:
                            self.sidecar_error = exc
                            log.error("certified sidecar startup refused: %s", exc.status.name)
                            self._stop.set()
                            self.announce_down()
                            return
                        if sealed_retry:
                            if exc.status not in retryable:
                                self.sidecar_error = exc
                                log.error("certified sidecar startup refused: %s", exc.status.name)
                                self._stop.set()
                                self.announce_down()
                                return
                            now_m = time.monotonic()
                            if getattr(self, "_sidecar_retry_first_mono", None) is None:
                                self._sidecar_retry_first_mono = now_m
                            attempts = int(getattr(self, "_sidecar_retry_attempts", 0)) + 1
                            self._sidecar_retry_attempts = attempts
                            max_attempts = int(getattr(self, "_sidecar_retry_max_attempts", 60))
                            max_s = float(getattr(self, "_sidecar_retry_max_s", 30.0))
                            elapsed_s = now_m - float(self._sidecar_retry_first_mono)
                            log.warning(
                                "SIDECAR_START_RETRY attempt=%d/%d elapsed_s=%.2f/%.1f status=%s detail=%s",
                                attempts,
                                max_attempts,
                                elapsed_s,
                                max_s,
                                exc.status.name,
                                exc,
                            )
                            behind = exc.status in (D.HEAD_BELOW_FLOOR, D.HEAD_STALE, D.RETRY_UNAVAILABLE)
                            if behind and (attempts >= max_attempts or elapsed_s >= max_s):
                                # A relay whose head is behind its floor or stale has to catch
                                # up, however long that takes: the observer keeps fetching the
                                # committed head above. It never serves below the floor (the
                                # child is not started) and it never stops itself for this.
                                # The same holds for a start that is only unavailable for now:
                                # with many relays one attempt can take the whole budget.
                                self._sidecar_retry_not_before = time.monotonic() + float(
                                    getattr(self, "_sidecar_retry_after_alarm_s", 5.0))
                                if self.sidecar_alarm is None or attempts % 60 == 0:
                                    log.error(
                                        "SIDECAR_START_BEHIND_ALARM attempts=%d elapsed_s=%.2f status=%s detail=%s "
                                        "(start still refused as retryable: behind the persisted floor, stale, or "
                                        "unavailable; not serving through the sidecar; still trying)",
                                        attempts, elapsed_s, exc.status.name, exc)
                                self.sidecar_alarm = {
                                    "alarm": "SIDECAR_START_BEHIND",
                                    "attempts": attempts,
                                    "elapsed_s": round(elapsed_s, 3),
                                    "status": exc.status.name,
                                    "detail": str(exc),
                                }
                            elif attempts >= max_attempts or elapsed_s >= max_s:
                                self.sidecar_alarm = {
                                    "alarm": "SIDECAR_START_ALARM_EXHAUSTED",
                                    "attempts": attempts,
                                    "elapsed_s": round(elapsed_s, 3),
                                    "status": exc.status.name,
                                    "detail": str(exc),
                                }
                                self.sidecar_error = exc
                                log.error(
                                    "SIDECAR_START_ALARM_EXHAUSTED attempts=%d elapsed_s=%.2f status=%s detail=%s (possible rollback or floor divergence; stopping relay)",
                                    attempts,
                                    elapsed_s,
                                    exc.status.name,
                                    exc,
                                )
                                self._stop.set()
                                self.announce_down()
                                return
                if self.ro['v'] == 2:
                    self.admission_mount.prepare()
            except (DynError, StoreError):
                pass  # No adopted head means Join/PullView return RETRY_UNAVAILABLE.
            except Exception:
                log.exception("dyn head observer failed")
            if not self._stop.is_set():
                self._head_changed.wait(0.5)

    @traced("head.verify")
    def current_head(self):
        with self._head_lock:
            return self._accept_head(self.sink.pointer())

    def signed_head_open_admit_log_head(self) -> bytes | None:
        """Return the ``open-admit-log-head`` bytes anchored in this relay's latest verified ControlHead."""
        from mesh.control import open_admission as OA
        acc = getattr(self, "accepted", None)
        if acc is None:
            return None
        seq = int(acc.head.get("seq", -1))
        cached_seq, cached_raw = getattr(self, "_signed_head_oa_cache", (-1, None))
        if seq == cached_seq:
            return cached_raw
        # Unreadable is not absent: errors propagate (RETRY_UNAVAILABLE / REFUSED_DIGEST) so that
        # no caller goes on without the anchor of a head it has adopted.
        found = OA.log_head_anchor_from_head_bundle(self.sink.get(acc.head["head_bundle_cid"]), self.sink.get)
        self._signed_head_oa_cache = (seq, found)
        return found

    def _receive_head(self):
        """Stage immutable delivery without blocking reads of the live floor.

        Disk/native/store IO confers no authority. The original persistent
        acceptor and pointer/floor checks still serialize final adoption.
        """
        # Deliver the genuine successor to the same bounded urgent queue as
        # publication and R1 ingress. Full background cuts must not age that
        # signed input past T_hb_max before final adoption. Staging still owns
        # no head lock; all original acceptor/trust/pointer checks below run,
        # and a queued background operation still receives the fifth turn.
        with self._head_lock.priority(),self._head_delivery_lock,cbor.decoding_scope():
            return self._receive_head_staged()

    def _receive_head_staged(self):
        from mesh.control import head_delivery
        cur, revision = self.store.get(self.services_partition.key("heads/current"))
        if cur is None:
            return
        seq = S.HEADS_CURRENT.decode(cur.value)["seq"]
        with self._head_lock:
            pointer = self.sink.pointer()
            if pointer is not None:
                body = S.HEAD_POINTER.decode(envelope.verify(
                    "head-pointer", pointer, self.plan.control_service_pubkey).body_bytes)
                if body["seq"] >= seq:
                    return
            previous = self.accepted
        # Sealed relay_tier_policy.head_sections: a delivery based on a head whose closure this relay holds
        # is rebuilt from the relay's own blobs; any other one is expanded from the last full delivery.
        sectioned = _head_sections.settings(self.ro) is not None
        if sectioned:
            have = previous.head["seq"] if previous is not None else None
            if previous is not None:
                # The intermediate deliveries (the CRL chain below needs each one's CRL) are staged first,
                # each from what it carries itself: an earlier full delivery may already be pruned.
                for prior in range(previous.head["seq"] + 1, seq):
                    row, _ = self.store.get(self.services_partition.key(f"heads/{prior}"), revision=revision)
                    if row is None:
                        continue
                    history, kind = head_delivery.read_own(self.store, self.services_partition, prior, revision,
                        local=self.sink.required_get)
                    self.sink.put_delivery(history["blobs"])
                    if kind == 'full' or (kind == 'sectioned' and have == prior - 1):
                        have = prior          # this relay now holds the whole closure of head ``prior``
            doc = head_delivery.read(self.store, self.services_partition, seq, revision,
                local=self.sink.required_get, have_seq=have)
        else:
            doc = head_delivery.read(self.store, self.services_partition, seq, revision)
        head = S.CONTROL_HEAD.decode(envelope.verify(
            "control-head", doc["head"], self.plan.control_service_pubkey).body_bytes)
        if head["seq"] != seq or ids.cid(S.CONTROL_HEAD.encode(head)) != S.HEADS_CURRENT.decode(cur.value)["body_cid"]:
            raise DynError(D.REFUSED_DIGEST, "delivery differs from committed current head")
        pointed = S.HEAD_POINTER.decode(envelope.verify(
            "head-pointer", doc["pointer"], self.plan.control_service_pubkey).body_bytes)
        if (S.binding_of(head) != S.binding_of(self.binding)
                or S.binding_of(pointed) != S.binding_of(head)
                or pointed["head_cid"] != ids.cid(doc["head"])
                or any(pointed[k] != head[k] for k in ("seq", "lineage_generation", "time_unix_ms"))):
            raise DynError(D.REFUSED_BINDING, "delivery pointer differs from signed head")
        if previous is not None and not sectioned:
            # The ordinary CRL successor check consumes every retained
            # intermediate CRL. Receiving a newer full closure cannot
            # silently skip that chain; pruned history is handled by the
            # existing explicit HeadsFloor branch in _accept_head.
            for prior in range(previous.head["seq"] + 1, seq):
                row, _ = self.store.get(self.services_partition.key(f"heads/{prior}"), revision=revision)
                if row is None:
                    continue
                history = head_delivery.read(self.store, self.services_partition, prior, revision)
                self.sink.put_delivery(history["blobs"])
        self.sink.put_delivery([*doc["blobs"], (ids.cid(doc["head"]), doc["head"]),
                                (ids.cid(doc["pointer"]), doc["pointer"])])
        missing = []
        for cid, size in head_delivery.omitted(doc).items():
            raw = self.sink.required_get(cid)
            if raw is None:
                missing.append((cid, size))
            elif len(raw) != size:
                raise DynError(D.REFUSED_DIGEST, 'local delivery page length differs')
        if missing:
            if self.sidecar is None:
                self.start_sidecar(head_source=_IncomingHead(self.sink, doc))
            # This API serves only the native adopted world. Its original
            # B4.5 fetch, signatures, diversity and persistent floor remain
            # prerequisites; the metadata pointer grants no read authority.
            self.sidecar.client.fetch_control_head()
            deadline = time.monotonic() + self.ro['limits']['rpc_query_deadline_ms']/1000
            self._copy_delivery_pages(missing, deadline)
        def _adopt():
            with self._head_lock:
                self._accept_head(doc["pointer"])
                self.sink.publish(doc["head"], doc["pointer"])
                if self.sidecar is not None:
                    self.sidecar.spec.head_source = self.sink
                    self.sidecar.request_publication()
        try:
            _adopt()
        except DynError as exc:
            if not sectioned or exc.status not in (D.RETRY_UNAVAILABLE, D.RECORD_REJECTED):
                raise
            # A blob of the accepted predecessor's closure is not in the local store any more (the acceptor
            # refuses a closure blob it cannot read with RECORD_REJECTED, the pointer path with
            # RETRY_UNAVAILABLE): stage
            # everything delivered since the last full delivery (outside the head lock), then judge the
            # head once more with the unchanged acceptor.
            full = head_delivery.read(self.store, self.services_partition, seq, revision)
            self.sink.put_delivery(full["blobs"])
            _adopt()
        self._gc_blobs()

    def _copy_delivery_pages(self, missing, deadline):
        def check_budget():
            if self._stop.is_set() or time.monotonic() >= deadline:
                raise DynError(D.RETRY_UNAVAILABLE, 'original page copy budget ended')

        def fetch(cid, size):
            check_budget()
            raw = self.sidecar.client.fetch_blob(cid, deadline=deadline)
            if len(raw) != size or ids.cid(raw) != cid:
                raise DynError(D.REFUSED_DIGEST, 'native delivery page differs')
            check_budget()
            return raw

        # One spare native reader overlaps the first durable disk copy. Keep
        # original delivery order and join each pair before fetching another.
        with ThreadPoolExecutor(max_workers=1, thread_name_prefix='relay-delivery-page') as reader:
            for offset in range(0, len(missing), 2):
                cid, size = missing[offset]
                pair = missing[offset + 1:offset + 2]
                following = reader.submit(fetch, *pair[0]) if pair else None
                self.sink.put(cid, fetch(cid, size))
                if following is not None:
                    raw = following.result()
                    check_budget()
                    self.sink.put(pair[0][0], raw)
        check_budget()

    def _accept_head(self, pointer_env):
        with self._head_lock,cbor.decoding_scope():
            if pointer_env is None:
                raise DynError(D.RETRY_UNAVAILABLE, "no published head")
            if (
                self.accepted is not None
                and pointer_env == getattr(self, "_accepted_pointer_env", None)
            ):
                data = self.sink.required_get(self.accepted.head_cid)
                if data is not None and data == self.accepted.head_env:
                    now = self.clock()
                    if now - self.accepted.head["time_unix_ms"] > self.ro["timing"]["T_stale"]:
                        raise DynError(D.HEAD_STALE)
                    if (self.acceptor.adopted is not self.accepted
                            or self.accepted.head_cid in self.acceptor.disqualified
                            or self.acceptor.floor is None
                            or self.acceptor.floor.head_cid != self.accepted.head_cid):
                        raise DynError(D.HEAD_BELOW_FLOOR, "cached head is no longer the adopted floor")
                    return self.accepted
            pointer = S.HEAD_POINTER.decode(
                envelope.verify(
                    "head-pointer", pointer_env, self.plan.control_service_pubkey
                ).body_bytes
            )
            if any(pointer[k] != self.binding[k] for k in S.binding_of(self.binding)):
                raise DynError(D.WRONG_RUN)
            data = self.sink.required_get(pointer["head_cid"])
            if data is None:
                raise DynError(D.RETRY_UNAVAILABLE)
            head = S.CONTROL_HEAD.decode(
                envelope.verify(
                    "control-head", data, self.plan.control_service_pubkey
                ).body_bytes
            )
            if (
                pointer["seq"] != head["seq"]
                or pointer["time_unix_ms"] != head["time_unix_ms"]
            ):
                raise DynError(D.RECORD_REJECTED)
            now = self.clock()
            if now - head["time_unix_ms"] > self.ro["timing"]["T_stale"]:
                raise DynError(D.HEAD_STALE)
            if (
                self.accepted is not None
                and self.accepted.head_cid == pointer["head_cid"]
            ):
                # [DECISION] An identical CID retains its verified commitment.
                # Still verify local bytes, signatures and sealed age on every call.
                if (self.acceptor.adopted is not self.accepted
                        or self.accepted.head_cid in self.acceptor.disqualified
                        or self.acceptor.floor is None
                        or self.acceptor.floor.head_cid != self.accepted.head_cid):
                    raise DynError(D.HEAD_BELOW_FLOOR, "cached head is no longer the adopted floor")
                self._accepted_pointer_env = pointer_env
                return self.accepted
            committed, _ = self.store.get(
                self.services_partition.key(f"heads/{head['seq']}")
            )
            if committed is None or committed.value != cbor.encode(head):
                raise DynError(D.RECORD_REJECTED, "head is not committed")
            # CRL/relay chain verification is required for operator-diversity checks.
            # A temporary trust instance permits checking a skipped full snapshot;
            # it is installed only after HeadAcceptor verifies the complete closure.
            candidate = C.TrustStore(
                list(self.trust.roots.values()),
                binding=self.binding,
                max_skew_ms=self.ro["timing"]["max_skew"],
                clock=self.trust.clock,
                join_cert_max_lifetime_ms=S.join_cert_max_lifetime_ms(self.ro),
            )
            for cert in self.trust.controls.values():
                candidate.add_control_service(cert)
            for cert in self.trust.operators.values():
                candidate.add_operator(cert)
            crl = self.sink.required_get(head["crl_cid"])
            if crl is None:
                raise DynError(D.RETRY_UNAVAILABLE)
            old_trust = self.head_trust.trust
            if old_trust.current_crl is not None and self.accepted is not None:
                candidate.install_crl(
                    old_trust.current_crl.envelope_bytes,
                    head_time_unix_ms=self.accepted.head["time_unix_ms"],
                )
                for seq in range(self.accepted.head["seq"] + 1, head["seq"]):
                    row, _ = self.store.get(self.services_partition.key(f"heads/{seq}"))
                    if row is None:
                        if _store_recovery.declared_lost(self.store, self.services_partition, self.ro, seq):
                            # sealed relay_tier_policy.store_recovery: a sequence the operator's store restore
                            # statement gave up carries no head and no list; the new head's own list is
                            # installed below under the ordinary successor rule
                            continue
                        floor_row, _ = self.store.get(
                            self.services_partition.key("heads/floor")
                        )
                        if (
                            floor_row is not None
                            and seq < S.HEADS_FLOOR.decode(floor_row.value)["seq"]
                        ):
                            # C-RC2-17: pruned history permits a full CRL snapshot,
                            # just as on restart. Install only the new head's CRL.
                            candidate.current_crl = None
                            break
                        raise DynError(
                            D.RETRY_UNAVAILABLE, "intermediate head unavailable"
                        )
                    intermediate = S.CONTROL_HEAD.decode(row.value)
                    historical_crl = self.sink.required_get(intermediate["crl_cid"])
                    if historical_crl is None:
                        raise DynError(
                            D.RETRY_UNAVAILABLE, "intermediate CRL unavailable"
                        )
                    candidate.install_crl(
                        historical_crl, head_time_unix_ms=intermediate["time_unix_ms"]
                    )
            candidate.install_crl(crl, head_time_unix_ms=head["time_unix_ms"])
            self.head_trust.trust = candidate
            try:
                served_by = (
                    self.head_sources(pointer["head_cid"])
                    if self.head_sources
                    else {self.node.peer_id}
                )
                accepted = self.acceptor.offer(
                    data,
                    fetch=self.sink.required_get,
                    served_by=served_by,
                    receipt_ms=now,
                )
            except BaseException:
                self.head_trust.trust = old_trust
                raise
            self.trust = candidate
            self.current_sources.trust = candidate
            previous = self.accepted
            self.accepted = accepted
            self._accepted_pointer_env = pointer_env
            self._wake_accepted_consumers(accepted)
            wake = self._service_wakes.get(('members', 'source-proj'))
            if wake is not None and previous is not None and (
                    previous.head['xfer_snapshot_cid'] != accepted.head['xfer_snapshot_cid']):
                # Only a locally accepted transfer can authorize the terminal
                # imports. The projector checks DONE, both receipts, its own
                # election and the pinned current source on its original tick.
                wake.set()
            return accepted

    def committed_blob(self, cid, *, deadline, cancel=None):
        """Read accepted closure bytes; staging a CID never makes it committed.

        Only schema-validated head/bundle roots and their declared dependency
        vector authorize this fetch. Do not infer authority from arbitrary CID
        strings inside model payloads, local files or an uncommitted pointer.
        """
        from mesh.runtime.committed_reads import ReadBudget
        budget = ReadBudget(deadline, self._stop if cancel is None else cancel)
        budget.check()
        if not ids.is_cid(cid):
            raise DynError(D.RECORD_REJECTED)
        def read(key):
            budget.check()
            if self._stop.is_set():
                raise DynError(D.RETRY_UNAVAILABLE)
            raw = self.sink.required_get(key)
            if raw is None:
                raise DynError(D.RETRY_UNAVAILABLE, "accepted closure bytes unavailable")
            return raw
        accepted = None
        deps = None
        allowed = None
        declared = None
        run_key = None
        ptr_fn = getattr(self.sink, 'pointer', None)
        ptr = ptr_fn() if callable(ptr_fn) else None
        cached = getattr(self, '_committed_blob_head_cache', None)
        cur = self.current_head()
        if (cached is not None and type(cur) is heads.Accepted
                and cur.head_cid == cached['head_cid']
                and callable(getattr(self.current_sources, '_is_current', None))
                and self.trust.current_crl is not None
                and self.trust.current_crl.envelope_bytes == cached['crl_bytes']):
            head_lock = getattr(self, '_head_lock', None)
            acceptor = getattr(self, 'acceptor', None)
            if head_lock is not None and acceptor is not None:
                with head_lock:
                    live = acceptor.adopted
                    floor = acceptor.floor
                    is_current = (
                        type(live) is heads.Accepted and live == cur
                        and floor is not None and floor.head_cid == cur.head_cid
                        and floor.seq == cur.head["seq"]
                        and floor.lineage_id == cur.head["lineage_id"]
                        and floor.generation == cur.head["lineage_generation"]
                        and floor.run_genesis_id == cur.head["run_genesis_id"]
                        and cur.head_cid not in acceptor.disqualified
                    )
            else:
                is_current = self.current_sources._is_current(cur)
            if is_current:
                timing = cur.run_object["timing"]
                now = self.trust.clock()
                if -timing["max_skew"] <= now - cur.head["time_unix_ms"] <= timing["T_stale"] + timing["max_skew"]:
                    accepted = cached['accepted']
                    deps = cached['deps']
                    allowed = cached['allowed']
                    declared = cached['declared']
                    run_key = cached['run_key']
        if accepted is None:
            accepted = self.current_sources.read()
            budget.check()
            ptr = ptr_fn() if callable(ptr_fn) else None
            bundle = S.HEAD_BUNDLE.decode(read(accepted.head['head_bundle_cid']))
            deps = cbor.decode(read(bundle['dependency_vector_cid']))
            S.dependency_vector_bytes(deps)
            allowed = {accepted.head_cid}
            for record in (accepted.head, bundle, accepted.policy):
                allowed.update(value for value in record.values() if ids.is_cid(value))
            allowed.update(entry['cid'] for entry in deps)
            declared = frozenset((e['cid'], e['record']) for e in deps)
            run_key = (
                (accepted.run_object['native_exports_cid'], S.RUN_OBJECTS.encode(accepted.run_object))
                if 'native_exports_cid' in accepted.run_object
                else None
            )
            if callable(getattr(self.current_sources, '_is_current', None)):
                crl_bytes = read(accepted.head['crl_cid'])
                self._committed_blob_head_cache = {
                    'head_cid': accepted.head_cid,
                    'accepted': accepted,
                    'deps': deps,
                    'allowed': allowed,
                    'declared': declared,
                    'run_key': run_key,
                    'crl_bytes': crl_bytes,
                }
        def _check_still_current():
            head_lock = getattr(self, '_head_lock', None)
            if head_lock is not None and callable(ptr_fn) and ptr is not None:
                with head_lock:
                    if ptr_fn() != ptr or not self.current_sources._is_current(accepted):
                        raise DynError(D.HEAD_BELOW_FLOOR)
            else:
                if self.current_head().head_cid != accepted.head_cid:
                    raise DynError(D.HEAD_BELOW_FLOOR)
        if cid not in allowed:
            raw = None
            if 'native_exports_cid' in accepted.run_object:
                from mesh.runtime.fleet_native_registry import read_native_blob
                index_cache = getattr(self, '_native_export_index_cache', None)
                if not isinstance(index_cache, _cb.ByteBoundedOrderedDict):
                    index_cache = self._native_export_index_cache = _cb.ByteBoundedOrderedDict("native_export_index")
                    self._native_export_index_lock = threading.Lock()
                ne_budget = _cb.cache_budget_bytes("native_export_index")
                raw = read_native_blob(
                    accepted.run_object, deps, read, cid,
                    cache=index_cache if ne_budget > 0 else None,
                    cache_lock=self._native_export_index_lock if ne_budget > 0 else None,
                    declared_pairs=declared, cache_key=run_key, verified_fetch=True,
                )
                with self._native_export_index_lock:
                    index_cache.trim_to(ne_budget)
            from mesh.control.native_checkpoint_source import enabled as checkpoint_sources
            if raw is None and checkpoint_sources(accepted.run_object):
                from mesh.runtime.fleet_native_checkpoint_source import committed_member
                # Checkpoint uploads are fsynced on the publication disk.
                # Only a member proved by this head and original G receipts
                # may be served from that disk.
                def checkpoint_read(key):
                    budget.check()
                    value = self._publication_blob(key)
                    if value is None:
                        raise DynError(D.RETRY_UNAVAILABLE, "committed checkpoint fragment unavailable")
                    if ids.cid(value) != key:
                        raise DynError(D.REFUSED_DIGEST)
                    return value
                raw = committed_member(accepted,checkpoint_read,cid,boundary=budget.check)
            if raw is None and accepted.run_object.get('state_paging',{}).get('v') == 4:
                from mesh.runtime.fleet_native_pages import committed_member
                # State data pages are staged on the publication disk and only
                # index roots appear in head.dependency_vector. Serve a page
                # proved by the accepted head closure from sink or publication
                # disk after CID verification.
                def page_read(key):
                    budget.check()
                    if self._stop.is_set():
                        raise DynError(D.RETRY_UNAVAILABLE)
                    value = self._publication_blob(key)
                    if value is None:
                        raise DynError(D.RETRY_UNAVAILABLE, "accepted closure bytes unavailable")
                    if ids.cid(value) != key:
                        raise DynError(D.REFUSED_DIGEST)
                    return value
                page_index_cache = getattr(self, '_state_page_index_cache', None)
                if not isinstance(page_index_cache, _cb.ByteBoundedOrderedDict):
                    page_index_cache = self._state_page_index_cache = _cb.ByteBoundedOrderedDict("state_page_index")
                    self._state_page_index_lock = threading.Lock()
                sp_budget = _cb.cache_budget_bytes("state_page_index")
                raw = committed_member(
                    accepted, deps, page_read, cid,
                    cache=page_index_cache if sp_budget > 0 else None,
                    cache_lock=self._state_page_index_lock if sp_budget > 0 else None,
                    cache_key=accepted.head_cid,
                )
                with self._state_page_index_lock:
                    page_index_cache.trim_to(sp_budget, max_entries=4)
            if raw is not None:
                if len(raw) > S.BULK_BYTES:raise DynError(D.REFUSED_LIMIT)
                budget.check()
                _check_still_current()
                return raw
        if cid not in allowed:
            if 'cpu_execution' not in accepted.run_object:
                raise DynError(D.REFUSED_PREDECESSOR, "blob is staged but outside accepted closure")
            from mesh.data.cpu_corpus import payloads
            declared=payloads(accepted.run_object,deps,read,
                lambda kid:self.trust.control_service_key(accepted.head['lineage_id'],kid))
            if cid not in declared:
                raise DynError(D.REFUSED_PREDECESSOR, "blob is staged but outside accepted closure")
            raw=declared[cid]
        else:raw = read(cid)
        if len(raw) > S.BULK_BYTES:
            raise DynError(D.REFUSED_LIMIT, "accepted closure requires approved paging")
        budget.check()
        _check_still_current()
        return raw

    def verify_relay_read(self, peer_id, *, head_cid, deadline, cancel=None):
        from mesh.runtime.committed_reads import ReadBudget
        budget = ReadBudget(deadline, cancel)
        budget.check()
        try:
            evidence = self.eligible_relays.verify_read(peer_id, head_cid=head_cid, deadline=deadline, cancel=cancel)
        except (DynError,T.Refuse) as exc:
            if exc.status != D.REFUSED_POLICY or self.ro['v'] != 2:
                raise
            # No data/evidence is returned from a mixed live/accepted cut.
            # Only a fully authenticated ORIGINAL pending policy decision can
            # distinguish temporary unavailability from a terminal refusal.
            with budget.locked(self._head_lock), self.store.request_deadline(deadline), self.current_sources.cut(expected=head_cid) as accepted:
                value,_ = self.eligible_relays.policy_transition(self,accepted,peer=peer_id)
                budget.check()
                if value != accepted.policy and value['run_status'] != 'CLOSED':
                    raise DynError(D.RETRY_UNAVAILABLE,'original policy decision awaits coherent head') from None
            raise
        with budget.locked(self._head_lock):
            if evidence.head_cid != head_cid or self.current_head().head_cid != head_cid:
                raise DynError(D.HEAD_BELOW_FLOOR, "relay evidence belongs to another cut")
        return evidence

    def verify_heartbeat(self, data):
        opened = envelope.open_envelope(data)
        body = M.HEARTBEAT.validate(opened["_body"])
        if any(body[k] != self.binding[k] for k in S.binding_of(self.binding)):
            raise DynError(D.WRONG_RUN)
        entry = self.authenticator.heartbeat_directory.lookup(
            body["participant_id"], body["incarnation"]
        )
        if entry is None or not entry.live or entry.fenced:
            raise DynError(D.INCARNATION_STALE)
        return M.HEARTBEAT.decode(
            envelope.verify("heartbeat", data, entry.node_pubkey).body_bytes
        )

    def _join_signer(self, admission, expires_unix_ms):
        def sign(allocation):
            self._assert_signer()
            kwargs = dict(
                **S.binding_of(self.binding),
                incarnation=allocation.incarnation,
                serial=allocation.composer_base + 1,
                issued_unix_ms=self.clock(),
                token_expiry_unix_ms=expires_unix_ms,
                seed=self.control_seed,
                max_lifetime_ms=S.join_cert_max_lifetime_ms(self.ro),
            )
            cert = build_join_certificate(admission, **kwargs)
            reply = build_join_reply(
                admission,
                **kwargs,
                composer_base=allocation.composer_base,
                composer_count=allocation.composer_count,
                term=allocation.term,
                head_cid=allocation.head_cid,
            )
            return reply, cert

        return sign

    @traced("Join")
    def join(self, ctx, body):
        from ..dyn_service import HandlerResult

        if not self._join_slots.acquire(blocking=False):
            return HandlerResult(D.RELAY_BUSY, retry_after_ms=100)
        try:
            return self._join_request(ctx, body)
        finally:
            self._join_slots.release()

    def _registered_view_liveness(self, service, aggregator, pid, inc, *, budget=None):
        """Read the original live registration without waiting for a batch.

        A cached lease ID is no authority. Pin the actual registration, subject
        rows, session lease and absent fence through a closing linearizable
        read. This supplies no grant, renewal, delta or progress observation.
        """
        from mesh.control.liveness import RELAY_LEASE
        lease, registration = aggregator.lease_id, aggregator._registration
        if not lease or registration is None:
            return False
        p = self.members_partition
        pk, sk, fk, rk = [p.key(k) for k in (S.rest('part',pid), S.rest('sess',pid),
            S.rest('fence',pid,inc), S.rest('liveness-relay',self.node.peer_id))]
        rows,_ = self.store.get_many((pk,sk,fk,rk))
        member = None if rows[pk] is None else M.PARTICIPANT_RECORD.decode(rows[pk].value)
        session = None if rows[sk] is None else M.SESSION_RECORD.decode(rows[sk].value)
        M.require(member is not None and session is not None
            and member['participant_id'] == session['participant_id'] == pid
            and member['status'] == 'live' and member['incarnation'] == session['incarnation'] == inc
            and self.clock() < session['fresh_until'] and rows[fk] is None,D.REFUSED_AUTH)
        M.require(rows[sk].lease == int(session['lease_id']) > 0,D.REFUSED_AUTH)
        if session['liveness_owner'] != self.node.peer_id:
            return False
        row = rows[rk]
        if row is None:
            return False
        value = RELAY_LEASE.decode(row.value)
        M.require(row == registration and row.lease == lease
            and value['peer_id'] == self.node.peer_id and value['lease_id'] == str(lease),D.REFUSED_TERM)
        if self.store.lease_ttl(lease) <= 0 or self.store.lease_ttl(rows[sk].lease) <= 0:
            return False
        closing,_ = self.store.get_many((pk,sk,fk,rk))
        M.require(closing == rows,D.RETRY_UNAVAILABLE,'original view liveness source changed')
        with (self._lock if budget is None else budget.locked(self._lock)):
            M.require(self.members_service is service and not self._stop.is_set()
                and not aggregator._stopped and aggregator.lease_id == lease
                and aggregator._registration == registration,D.RETRY_NOT_LEADER)
        return True

    def _register_view_liveness(self, service, pid, inc, *, deadline, cancel=None):
        """Fresh original relay registration on authenticated rank-view demand.

        Registration has its own elected relay/eligibility/fence/lease CAS. It
        gives no session or relay KeepAlive: only actual signed R1 deltas do.
        Stored-lease recovery still requires the original fresh heartbeat.
        """
        from mesh.runtime.committed_reads import ReadBudget
        start = time.monotonic()
        budget = ReadBudget(start+max(0,deadline-start)*.8, _RegistrationCancellation(self._stop, cancel))
        try:
            with budget.locked(self._lock):
                M.require(service is not None and self.members_service is service
                    and not self._stop.is_set(),D.RETRY_NOT_LEADER)
            aggregator = service.aggregators.get(self.node.peer_id)
            M.require(aggregator is not None,D.RETRY_UNAVAILABLE)
            with self.store.request_deadline(budget.deadline), ExitStack() as scope:
                budget.check()
                if self._registered_view_liveness(service,aggregator,pid,inc,budget=budget):
                    budget.check()
                    return T.Outcome(D.OK)
                scope.enter_context(budget.locked(aggregator._tick_lock))
                session = service.members.session(pid)
                member = service.members.participant(pid)
                M.require(session is not None and member is not None
                    and member['status'] == 'live' and member['incarnation'] == session['incarnation'] == inc
                    and self.clock() < session['fresh_until'],D.REFUSED_AUTH)
                if aggregator.lease_id:
                    aggregator.forget_expired_registration(deadline=budget.deadline)
                if not aggregator.lease_id:
                    stored,_ = self.store.get(self.members_partition.key(S.rest('liveness-relay',self.node.peer_id)))
                    M.require(stored is None,D.RETRY_UNAVAILABLE,'stored R1 lease needs signed heartbeat recovery')
                    scope.enter_context(aggregator.snapshot_reader.scope())
                    scope.enter_context(self.eligible_relays.peer_record_scope())
                    scope.enter_context(self.eligible_relays.sources.verification_scope())
                    budget.check()
                    out = service.start_relay(self.node.peer_id,deadline=budget.deadline)
                    if not out.ok:
                        return out
                    if session['liveness_owner'] == self.node.peer_id:
                        return out
                if session['liveness_owner'] != self.node.peer_id:
                    scope.enter_context(aggregator.snapshot_reader.scope())
                    scope.enter_context(self.eligible_relays.peer_record_scope())
                    scope.enter_context(self.eligible_relays.sources.verification_scope())
                    budget.check()
                    out = service.adopt_liveness_owner(pid, inc, self.node.peer_id)
                    if not out.ok:
                        if out.status == D.REFUSED_TERM:
                            return T.Outcome(D.RETRY_UNAVAILABLE, detail=out.detail)
                        return out
                M.require(self._registered_view_liveness(service,aggregator,pid,inc,budget=budget),
                    D.RETRY_UNAVAILABLE,'original R1 registration needs fresh signed heartbeat recovery')
                budget.check()
                return T.Outcome(D.OK)
        except (DynError,T.Refuse) as exc:
            return T.Outcome(exc.status,detail=str(exc))
        except (StoreError,StoreUnavailable) as exc:
            return T.Outcome(D.RETRY_UNAVAILABLE,detail=str(exc))

    def _join_request(self, ctx, body):
        from mesh.control import open_admission as OA
        if self.renewal_selection.mode == "r1" and not OA.direct_open_join_enabled(self.ro):
            from ..dyn_handlers.identity import AdmissionJoin
            return AdmissionJoin(self)(ctx, body)
        from .forward import forward_members

        with self._lock:
            local = self.members_service is not None
        if not local:
            return forward_members(self, ctx, "Join", body)
        with self._lock:
            service = self.members_service
        if service is None:
            raise DynError(D.RETRY_NOT_LEADER)
        if time.monotonic() >= ctx.deadline:
            raise DynError(D.REFUSED_DEADLINE)
        accepted = self.current_head()
        self._assert_signer()
        parts = cbor.decode(body)
        raw_join_token = parts.get("join_token", b"")
        oa_enabled = OA.is_enabled(self.ro)
        if oa_enabled and OA.is_open_admit_token(raw_join_token):
            from types import SimpleNamespace as _NS
            req_preview = envelope.open_envelope(parts["join_request"])["_body"]
            node_pub_preview = req_preview.get("node_pubkey")
            if not (isinstance(node_pub_preview, bytes) and len(node_pub_preview) == 32):
                raise DynError(D.REFUSED_BINDING, "invalid node_pubkey in JoinRequest")
            caller_pub = getattr(ctx.auth.auth, "signer_pubkey", None) or getattr(ctx.auth.auth, "node_pubkey", None)
            if caller_pub != node_pub_preview:
                raise DynError(D.REFUSED_BINDING, "JoinRequest node_pubkey does not match RPC caller key")
            # Verify JoinRequest Ed25519 signature BEFORE control-store reads (L6).
            envelope.verify("join-request", parts["join_request"], node_pub_preview)
            pid_preview = ids.participant_id(node_pub_preview)
            cur_part = service.members.participant(pid_preview)
            req_gen = req_preview.get("launch_generation", 1)
            if cur_part is None:
                expected_inc = 1
            elif type(req_gen) is int and req_gen <= int(cur_part["launch_generation"]):
                expected_inc = int(cur_part["incarnation"])
            else:
                expected_inc = int(cur_part["incarnation"]) + 1
            oa_reader = OA.OpenAdmissionStoreReader(
                self.store,
                self.ro,
                partition=self.members_partition,
                hwm_path=self.open_admission_hwm_path,
                head_log_head_provider=self.signed_head_open_admit_log_head,
            )
            require_att = bool(self.ro["open_admission"].get("require_attestation", False))
            oa_record, _oa_raw = oa_reader.verify_participant(
                pid_preview,
                expected_inc,
                node_pubkey=node_pub_preview,
                now_ms=self.clock(),
                check_attestation=require_att,
            )
            oa_token_id = OA.open_admission_token_id(
                oa_record["record_id"],
                pid_preview,
                launch_generation=int(req_gen) if type(req_gen) is int and req_gen >= 1 else 1,
                run_id=self.ro["run_id"],
            )

            class _DirectOpenAdmitCreds:
                binding = dict(self.binding)

                def verify_token(self, signed_join_token, *, node_pubkey, capacity_classes):
                    if node_pubkey != oa_record["node_pubkey"]:
                        raise DynError(D.REFUSED_BINDING, "open admission pubkey mismatch")
                    if oa_record["capacity_class"] not in capacity_classes:
                        raise DynError(D.REFUSED_CAPACITY, "open admission capacity_class not allowed")
                    return _NS(
                        body=dict(
                            token_id=oa_token_id,
                            capacity_class=oa_record["capacity_class"],
                        )
                    )

            admission = JoinVerifier(
                _DirectOpenAdmitCreds(),
                binding=self.binding,
                capacity_classes=set(self.ro["allowed_capacity_classes"]),
            ).verify(parts["join_request"], raw_join_token, rpc_auth=ctx.auth.auth)
            request = envelope.open_envelope(parts["join_request"])["_body"]
            signer = self.trust.verify_control_service(
                self.trust.controls[ids.kid(self.plan.control_service_pubkey)]
            )
            issuer = ids.kid(signer.body["subject_pubkey"])
            expiry = min(
                int(oa_record["expires_at_ms"]),
                signer.body["not_after_unix_ms"],
                self.clock() + S.join_cert_max_lifetime_ms(self.ro),
            )
            adapted = M.Admission(
                request,
                admission.token_id,
                issuer,
                admission.capacity_class,
                expiry,
            )
        else:
            admission = JoinVerifier(
                self.trust,
                binding=self.binding,
                capacity_classes=set(self.ro["allowed_capacity_classes"]),
            ).verify(parts["join_request"], raw_join_token, rpc_auth=ctx.auth.auth)
            request = envelope.open_envelope(parts["join_request"])["_body"]
            token = self.trust.verify_token(
                raw_join_token,
                node_pubkey=admission.node_pubkey,
                capacity_classes=set(self.ro["allowed_capacity_classes"]),
            )
            adapted = M.Admission(
                request,
                admission.token_id,
                token.signer_key_id,
                admission.capacity_class,
                token.body["expiry_unix_ms"],
            )

        if time.monotonic() >= ctx.deadline:
            raise DynError(D.REFUSED_DEADLINE)
        # A2's composer/next and receipt compares serialize allocation at commit.
        # No runtime lock spans reads, signing, lease grants or transaction retries.
        out = service.members.join(
            adapted,
            reply_signer=self._join_signer(admission, adapted.expires_unix_ms),
            head_cid=accepted.head_cid,
            deadline=ctx.deadline,
        )
        from ..dyn_service import HandlerResult

        reply = (
            service.members.join_artifacts(
                admission.participant_id, admission.launch_generation
            )[0]
            if out.ok
            else b""
        )
        if out.ok:
            with self._lock:
                if self.members_service is not service:
                    raise DynError(D.RETRY_NOT_LEADER)
                self.authenticator.remember_reply(ctx.auth, reply)
        return HandlerResult(out.status, reply)

    @traced("Heartbeat")
    @drain_heartbeat
    @recovering_heartbeat
    def heartbeat(self, ctx, body):
        if self.renewal_selection.mode == "r1":
            return self._r1_heartbeat(ctx, body)
        from .forward import forward_members

        with self._lock:
            service = self.members_service
        if service is None:
            return forward_members(self, ctx, "Heartbeat", body)
        h = self.verify_heartbeat(body)
        if (h["participant_id"], h["incarnation"]) != (
            ctx.participant_id,
            ctx.incarnation,
        ):
            raise DynError(D.WRONG_INCARNATION)
        if h["sequence"] != ctx.sequence:
            raise DynError(D.PAYLOAD_FORK)
        with self._lock:
            if time.monotonic() >= ctx.deadline:
                raise DynError(D.REFUSED_DEADLINE)
            if self.members_service is not service:
                raise DynError(D.RETRY_NOT_LEADER)
            waiter = self._heartbeat_queue.submit(h, self.clock())
        while True:
            # Observe a completed result before interpreting term loss or stop.
            # Queue retirement and members_service changes share this lock.
            with self._lock:
                if waiter.ready.is_set():
                    out = waiter.outcome
                else:
                    if self._stop.is_set() or self.members_service is not service:
                        raise DynError(D.RETRY_NOT_LEADER)
                    out = None
            if out is not None:
                if not out.ok:
                    raise DynError(out.status, out.detail)
                from ..dyn_service import HandlerResult

                self.authenticator.remember_reply(ctx.auth, b"")
                return HandlerResult(out.status)
            remaining = ctx.deadline - time.monotonic()
            if remaining <= 0:
                raise DynError(D.RETRY_UNAVAILABLE, "heartbeat commit wait expired")
            waiter.ready.wait(min(remaining, 0.1))

    def _r1_heartbeat(self, ctx, body):
        from mesh.control.liveness import hb_coalesce_window_s
        scope = getattr(getattr(self,'current_sources',None),'verification_scope',None)
        # Under open_admission coalesced micro-batching, do not hold _head_lock.priority()
        # across the coalescing/wait window so HeadPublish is never starved by N concurrent heartbeats.
        lock_ctx = nullcontext() if hb_coalesce_window_s(self.ro) > 0.0 else self._head_lock.priority()
        with lock_ctx, (scope() if callable(scope) else nullcontext()):
            deferred,recovered = False,False
            while True:
                if deferred and (time.monotonic() >= ctx.deadline or self._stop.is_set()
                        or (getattr(ctx,'cancel',None) is not None and ctx.cancel.is_set())):
                    raise DynError(D.RETRY_UNAVAILABLE,'original R1 policy-transition wait ended')
                pointer = self.sink.pointer()
                with self._lock:
                    service=self.members_service
                    aggregator=None if service is None else service.aggregators.get(self.node.peer_id)
                lease=0 if aggregator is None else aggregator.lease_id
                try:
                    return self._r1_heartbeat_once(ctx,body)
                except DynError as exc:
                    if (exc.status==D.REFUSED_AUTH and not recovered
                            and self._r1_expired_during_attempt(ctx,service,aggregator,lease)):
                        # The old guard still refused. Supply a genuinely new
                        # registration (or an already recovered exact one) by
                        # re-running fresh ingress and ALL original sources,
                        # under this SAME signed report/auth/sequence/deadline.
                        # An earlier TTL hint cannot rule out actual expiry
                        # during these full checks. Only the conclusive quorum
                        # facts below may permit this one input recovery.
                        logging.getLogger(__name__).warning(
                            'r1.expired-registration retry remaining_s=%.3f',ctx.deadline-time.monotonic())
                        if aggregator is not None:
                            aggregator._reg_confirmed_until = 0.0
                        recovered=True
                        continue
                    if exc.status not in (D.REFUSED_POLICY,D.RETRY_UNAVAILABLE,
                            D.HEAD_BELOW_FLOOR,D.HEAD_STALE,D.REFUSED_PREDECESSOR):
                        raise
                    # A real signed T-46/T-47 edge may temporarily differ
                    # from the adopted cut. Wait without any effect, under
                    # this SAME report/auth/deadline, until every original R1
                    # check can run against the complete authenticated head.
                    # Pointer movement is only a retry hint for the race in
                    # which that edge finishes during the scheduling proof.
                    try:
                        with self.store.request_deadline(ctx.deadline):
                            pending = self._policy_transition_pending()
                    except StoreUnavailable as unavailable:
                        # The quorum lookup is read-only. It supplies no
                        # transition proof and permits no heartbeat effect.
                        raise DynError(D.RETRY_UNAVAILABLE,
                            'original R1 policy-transition source unavailable') from unavailable
                    if not pending and self.sink.pointer() == pointer:
                        raise
                    deferred = True
                    remaining = ctx.deadline-time.monotonic()
                    if remaining <= 0 or self._stop.wait(min(.1,remaining)):
                        raise DynError(D.RETRY_UNAVAILABLE,'original R1 policy-transition wait ended') from None

    def _r1_expired_during_attempt(self,ctx,service,aggregator,lease):
        """Conclusive old expiry permits one input recovery, never AUTH credit."""
        if (not lease or time.monotonic()>=ctx.deadline or self._stop.is_set()
                or (getattr(ctx,'cancel',None) is not None and ctx.cancel.is_set())):return False
        with self._lock:
            if self.members_service is not service or aggregator is None or aggregator._stopped:return False
        p=self.members_partition
        rk=p.key(S.rest('liveness-relay',self.node.peer_id))
        pk,sk,fk=[p.key(k) for k in (S.rest('part',ctx.participant_id),S.rest('sess',ctx.participant_id),
            S.rest('fence',ctx.participant_id,ctx.incarnation))]
        try:
            with self.store.request_deadline(ctx.deadline):
                if self.store.lease_ttl(lease)>=0:return False
                rows,_=self.store.get_many((rk,pk,sk,fk))
                if rows[pk] is None or rows[sk] is None or rows[fk] is not None:return False
                member,session=M.PARTICIPANT_RECORD.decode(rows[pk].value),M.SESSION_RECORD.decode(rows[sk].value)
                if ((member['status'],member['incarnation'],session['incarnation'],session['liveness_owner'])!=
                        ('live',ctx.incarnation,ctx.incarnation,self.node.peer_id)
                        or session['heartbeat_seq']>=ctx.sequence or self.clock()>=session['fresh_until']
                        or rows[sk].lease!=int(session['lease_id']) or self.store.lease_ttl(rows[sk].lease)<=0):return False
                current=rows[rk]
                if current is None:
                    if aggregator.lease_id!=lease:return False
                elif (current.lease==lease or current!=aggregator._registration
                        or current.lease!=aggregator.lease_id or self.store.lease_ttl(current.lease)<=0):return False
                return time.monotonic()<ctx.deadline and not self._stop.is_set()
        except (DynError,T.Refuse,StoreError,StoreUnavailable):return False

    def _r1_heartbeat_once(self, ctx, body):
        try:
            with ExitStack() as scope:
                with self._lock:
                    service = self.members_service
                    aggregator = None if service is None else service.aggregators.get(self.node.peer_id)
                if aggregator is not None:
                    from mesh.control.liveness import AcceptedFenceReader
                    if type(getattr(aggregator,'snapshot_reader',None)) is AcceptedFenceReader:
                        scope.enter_context(aggregator.snapshot_reader.scope())
                    from .projection import EligibleRelayReader
                    if type(getattr(self,'eligible_relays',None)) is EligibleRelayReader:
                        scope.enter_context(self.eligible_relays.peer_record_scope())
                        scope.enter_context(self.eligible_relays.sources.verification_scope())
                return self._r1_checked_heartbeat(ctx, body,
                    expected_service=service if aggregator is not None else None)
        except T.Refuse as exc:
            raise DynError(exc.status, exc.detail) from None

    def _r1_checked_heartbeat(self, ctx, body, *, expected_service=None):
        from .forward import forward_members
        with self._lock:
            service = self.members_service
        if expected_service is not None and service is not expected_service:
            raise DynError(D.RETRY_NOT_LEADER,'original R1 members source retired')
        if service is None:
            return forward_members(self, ctx, "Heartbeat", body)
        aggregator = service.aggregators.get(self.node.peer_id)
        if aggregator is None:
            raise DynError(D.RETRY_UNAVAILABLE, "local authenticated R1 aggregator unavailable")
        # Screen the original signed heartbeat and RpcAuth identity BEFORE a
        # fresh lease grant/recovery can mutate the relay's source registration.
        h = aggregator._validate_ingress(aggregator.verify_heartbeat(body), ctx.deadline)
        M.require((h["participant_id"], h["incarnation"]) == (ctx.participant_id, ctx.incarnation),
            D.WRONG_INCARNATION)
        M.require(h["sequence"] == ctx.sequence, D.PAYLOAD_FORK)
        sess = aggregator.members.session(ctx.participant_id)
        M.require(sess is not None and sess["incarnation"] == ctx.incarnation, D.WRONG_INCARNATION)
        M.require(ctx.sequence > sess["heartbeat_seq"], D.REFUSED_REPLAY)
        # R1-LEASE explicitly permits expiry + re-registration. A still-live
        # registration uses exact-lease recovery; a definitely expired one
        # cannot become renewable merely because this process cached its ID.
        # Fresh signature/sequence/deadline were checked above. The NEW start
        # below repeats all original authority checks and grants no session.
        aggregator.forget_expired_registration(deadline=ctx.deadline)
        # Two real participant RPCs may arrive together. Serialize the check
        # with the original registration/recovery CAS, not just start() itself.
        if not aggregator.lease_id:
            with aggregator._tick_lock:
                if not aggregator.lease_id:
                    stored, _ = self.store.get(self.members_partition.key(S.rest("liveness-relay", self.node.peer_id)))
                    out = service.start_relay(self.node.peer_id,
                        recovery_heartbeat=body if stored is not None else None, deadline=ctx.deadline)
                    if not out.ok:
                        raise DynError(out.status, out.detail)
        if sess["liveness_owner"] != self.node.peer_id:
            out = service.adopt_liveness_owner(ctx.participant_id, ctx.incarnation, self.node.peer_id)
            if not out.ok:
                if out.status == D.REFUSED_TERM:
                    sess = aggregator.members.session(ctx.participant_id)
                    if sess is None or sess["liveness_owner"] != self.node.peer_id:
                        raise DynError(D.RETRY_UNAVAILABLE, out.detail)
                else:
                    raise DynError(out.status, out.detail)
        from mesh.control import open_admission as OA
        if not OA.light_heads_enabled(self.ro):
            self.composition.members_changed()
        if time.monotonic() >= ctx.deadline:
            raise DynError(D.REFUSED_DEADLINE)
        ticket = aggregator.submit_authenticated(body, participant_id=ctx.participant_id,
            incarnation=ctx.incarnation, sequence=ctx.sequence, deadline=ctx.deadline)
        flusher = getattr(aggregator, "_flusher", None)
        if flusher is not None:
            with aggregator._queue_lock:
                qlen = len(aggregator._pending)
            flusher.notify(qlen)
        else:
            aggregator.tick(force=True)
        # Use the instance captured under this members term. A replacement can
        # neither consume its ticket nor silently extend the original deadline.
        if not ticket.ready.wait(max(0, ctx.deadline-time.monotonic())):
            raise DynError(D.RETRY_UNAVAILABLE, "R1 drain deadline")
        if ticket.outcome is None:
            raise DynError(D.RETRY_UNAVAILABLE)
        if not ticket.outcome.ok:
            raise DynError(ticket.outcome.status, ticket.outcome.detail)
        from ..dyn_service import HandlerResult
        self.authenticator.remember_reply(ctx.auth, b"")
        return HandlerResult(ticket.outcome.status)

    @traced("PullView")
    def pull_view(self, ctx, body):
        # [DECISION] PullView request is the closed map {v: 1, participant_id}.
        request = cbor.decode(body)
        if type(request) is not dict:
            raise DynError(D.RECORD_REJECTED, "PullView request must be a map")
        if type(request.get("v")) is int and request["v"] != 1:
            raise DynError(D.UNSUPPORTED_VERSION)
        envelope.require_fields(request, {"v": int, "participant_id": str})
        if request["participant_id"] != ctx.participant_id:
            raise DynError(D.WRONG_INCARNATION)
        # Authentication has finished, but delivery of its original signed
        # view still needs the current head. Ordinary background source cuts
        # must not consume this same RPC's remaining budget before that read.
        # Keep all original checks and the existing four-urgent/fifth-background
        # fairness bound; this schedules the query and supplies no authority.
        with self._head_lock.priority():
            original=self.acceptor.adopted  # Identity only; never permission from a failed cut.
            try:
                result=self._pull_view_at_priority(ctx,body)
                if result.status==D.REFUSED_POLICY:
                    # Forwarded failures need the SAME authenticated deferral
                    # checks as a local registration refusal; no view is used.
                    raise DynError(D.REFUSED_POLICY,'forwarded PullView policy refused')
                return result
            except DynError as exc:
                if exc.status != D.REFUSED_POLICY or self.ro['v'] != 2:raise
                # Registration cannot run on a mixed live/accepted policy.
                # The original signed decision and full relay guards may
                # prove a pending transition, never authorize an old view.
                # Return no bytes, lease, heartbeat or permission. The next
                # bounded query must repeat every check on its new head.
                try:
                    with self.store.request_deadline(ctx.deadline):
                        pending=self._policy_transition_pending()
                        advanced=False
                        if not pending and original is not None:
                            # Adoption may finish AFTER the failed old-policy
                            # read but BEFORE pending-transition recognition.
                            # A fully verified successor then makes pending
                            # false; it cannot make the old refusal a policy
                            # verdict on this new head. Return NO old input.
                            with self.current_sources.cut() as current:
                                advanced=current.head_cid!=original.head_cid
                except (StoreError,StoreUnavailable):
                    raise DynError(D.RETRY_UNAVAILABLE,'original PullView policy source unavailable') from None
                if pending or advanced:
                    raise DynError(D.RETRY_UNAVAILABLE,'original PullView awaits coherent policy head') from None
                raise

    def _pull_view_at_priority(self,ctx,body):
        from mesh.control import learner_tier as _LT
        from mesh.runtime.committed_reads import ReadBudget
        cancel = getattr(ctx, 'cancel', None)
        budget = ReadBudget(ctx.deadline, cancel)
        is_tier_learner = False
        if _LT.is_enabled(self.ro):
            mp = S.Partition(self.ro["run_id"], "members")
            part_key = mp.key(S.rest("part", ctx.participant_id))
            mcache = getattr(self, "caches", {}).get("members") if isinstance(getattr(self, "caches", None), dict) else None
            if mcache is not None and mcache.ready.is_set():
                _, mrows = mcache.snapshot()
                part_row = mrows.get(part_key)
            else:
                part_row, _ = self.store.get(part_key)
            if part_row is None:
                verifier = getattr(self, "learner_verifier", None)
                cache = getattr(verifier, "_cache", None) if getattr(verifier, "_cache_started", False) else None
                if cache is not None:
                    cache.ensure_fresh()
                    if cache.is_revoked(ctx.participant_id, int(ctx.incarnation)):
                        raise DynError(D.REVOKED, "tier learner revoked")
                    if cache.is_fenced(ctx.participant_id, int(ctx.incarnation)):
                        raise DynError(D.REFUSED_AUTH, "tier learner incarnation fenced")
                    ptr = cache.get_session_pointer(ctx.participant_id)
                    if ptr is None or int(ptr["incarnation"]) != int(ctx.incarnation):
                        cache.sync_delta()
                        if cache.is_revoked(ctx.participant_id, int(ctx.incarnation)):
                            raise DynError(D.REVOKED, "tier learner revoked")
                        if cache.is_fenced(ctx.participant_id, int(ctx.incarnation)):
                            raise DynError(D.REFUSED_AUTH, "tier learner incarnation fenced")
                        ptr = cache.get_session_pointer(ctx.participant_id)
                else:
                    adm = getattr(self, "learner_admission_store", None) or _LT.LearnerAdmissionStore(self.store, self.ro)
                    adm.check_not_revoked_or_fenced(ctx.participant_id, int(ctx.incarnation))
                    ptr = adm.read_session_pointer(ctx.participant_id)
                if ptr is None or int(ptr["incarnation"]) != int(ctx.incarnation):
                    raise DynError(D.REFUSED_AUTH, "tier learner has no live session for PullView")
                is_tier_learner = True
        if not is_tier_learner and self.renewal_selection.mode == 'r1':
            with budget.locked(self._lock):
                service = self.members_service
            if service is None:
                from .forward import forward_members
                remote = forward_members(self,ctx,'PullView',body)
                if remote.status != D.OK:
                    return remote
                # The forwarder verified the actual members relay's complete
                # signed response. The client selected THIS relay and must
                # receive THIS relay's independently produced current view.
            else:
                out = self._register_view_liveness(service,ctx.participant_id,ctx.incarnation,deadline=ctx.deadline,cancel=cancel)
                if not out.ok:
                    raise DynError(out.status,out.detail)
        with budget.locked(self._head_lock), self.store.request_deadline(ctx.deadline):
            accepted = self.current_head()
        light_head_pterm = None
        from mesh.control import open_admission as _OA
        if _OA.light_heads_enabled(self.ro) and not is_tier_learner:
            with self.store.request_deadline(ctx.deadline):
                pterm_row, _ = self.store.get(self.members_partition.key("pterm/" + ctx.participant_id))
            if pterm_row is None:
                raise DynError(D.RETRY_UNAVAILABLE, "participant term not yet present in members store")
            light_head_pterm = bytes(pterm_row.value)
        result = trainer_view(
            accepted.head,
            accepted.head_env,
            self.sink,
            ctx.participant_id,
            ctx.incarnation,
            self.node.seed,
            budget=budget,
            light_head_pterm=light_head_pterm,
            learner_tier_allowed=is_tier_learner,
        )
        from ..dyn_service import HandlerResult

        return HandlerResult(D.OK, result)

    def live_ownership_epoch(self):
        """Read and verify the latest ownership epoch from etcd when dynamic ownership epochs are sealed."""
        from mesh.control.ownership_epoch import dynamic_ownership_epochs_enabled, read_verified_epoch_chain

        if not dynamic_ownership_epochs_enabled(self.ro):
            return None
        chain, _rev = read_verified_epoch_chain(self.store, self.ro)
        return chain[-1] if chain else None

    def live_owner_blocks_for(self, pid: str, inc: int) -> tuple[int, ...] | None:
        """Return live active blocks owned by ``(pid, inc)`` from the verified ownership epoch."""
        ep = self.live_ownership_epoch()
        if ep is None:
            return None
        return ep.blocks_written_by(str(pid), int(inc))
