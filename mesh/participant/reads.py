"""Participant read adapters; transport and head authority stay participant-owned.

All successful RPC bodies are verified against the original request and live cut.
"""
from __future__ import annotations

from contextlib import nullcontext
import copy
import contextlib
import os
from pathlib import Path
import threading
import time
from dataclasses import dataclass

from mesh.control import schema as S
from mesh.runtime.committed_reads import CidCache, CommittedReadCut, ReadBudget, read_binding, require
from mesh.wire import cbor, envelope, ids
from mesh.wire.status import DynStatus as D


@dataclass(frozen=True)
class PendingRead:
    auth: bytes
    raw: bytes
    sequence: int
    budget: ReadBudget


class PooledReadTransport:
    """Opaque schema-approved bodies over the existing participant relay pool.

    The W3 client method is read(auth, raw, *, timeout_s, cancel). A PendingRead
    is retained across transport failures; send never re-signs or extends it.
    Unsigned RpcReply.body is transport output and grants no read authority.
    """

    def __init__(self, pool, signer, *, attempt_s, reads=None):
        require(type(attempt_s) in (int, float) and 0 < attempt_s < float("inf"))
        self.pool, self.signer, self.attempt_s = pool, signer, attempt_s
        self.reads = reads
        self._pending, self._pending_lock = {}, threading.Lock()
        self._selection_lock, self._relay_set_bytes = threading.Lock(), None

    def _select(self, relay_set):
        raw = S.RELAY_SET.encode(relay_set)
        with self._selection_lock:
            if raw != self._relay_set_bytes:
                self.pool.set_relay_set(relay_set)
                self._relay_set_bytes = raw

    def _cut(self, budget):
        require(self.reads is not None, D.RETRY_UNAVAILABLE, "current participant read authority required")
        return CommittedReadCut(self.reads.keeper, binding=self.reads.binding,
            participant_id=self.reads.participant_id, incarnation=self.reads.incarnation,
            budget=budget, cache=self.reads.cache)

    def prepare(self, raw, *, deadline, cancel=None):
        budget = ReadBudget(deadline, cancel)
        budget.check()
        require(type(raw) is bytes and len(raw) <= 64 << 10, D.REFUSED_LIMIT)
        request = S.READ_REQUESTS.decode(raw)
        cut = self._cut(budget)
        require(cut.request(request["kind"], request["selector"], version=request["v"]) == request, D.REFUSED_BINDING)
        relay_set = cut.relay_set()
        self._select(relay_set)
        auth = self.signer.sign("Get", raw)
        body = envelope.open_envelope(auth)["_body"]
        require(body["payload_digest"] == ids.sha256(raw) and body["method"] == "Get"
                and all(body[k] == request[k] for k in (*self.reads.binding, "participant_id", "incarnation")),
                D.REFUSED_BINDING, "signer differs from read request")
        sequence = body["sequence"]
        with self._pending_lock:
            prior = self._pending.get(sequence)
            if prior is not None:
                require(prior.auth == auth and prior.raw == raw and prior.budget.deadline == deadline
                        and prior.budget.cancel is cancel, D.REFUSED_BINDING, "original read budget changed")
                return prior
            pending = PendingRead(auth, raw, sequence, budget)
            self._pending[sequence] = pending
            return pending

    def send(self, pending):
        pending.budget.check()
        with self._pending_lock:
            require(self._pending.get(pending.sequence) is pending, D.REFUSED_BINDING,
                    "read must retain its original signature/body/deadline/cancel identity")
        request = S.READ_REQUESTS.decode(pending.raw)
        body = envelope.open_envelope(pending.auth)["_body"]
        require(body["payload_digest"] == ids.sha256(pending.raw) and body["sequence"] == pending.sequence
                and body["method"] == "Get" and all(body[k] == request[k] for k in
                    ("run_genesis_id", "run_id", "lineage_id", "participant_id", "incarnation")), D.REFUSED_BINDING)
        cut = self._cut(pending.budget)
        require(cut.head_cid == request["head_cid"], D.HEAD_BELOW_FLOOR)
        self._select(cut.relay_set())
        def invoke(client, timeout, cancel):
            pending.budget.check()
            require(cancel is pending.budget.cancel, D.REFUSED_BINDING, "cancellation identity changed")
            cut._check_current()
            read = getattr(client, "read", None)
            require(callable(read), D.RETRY_UNAVAILABLE, "READ-CLIENT mount pending")
            remaining = min(timeout, pending.budget.deadline - time.monotonic())
            require(remaining > 0, D.REFUSED_DEADLINE)
            return read(pending.auth, pending.raw,
                timeout_s=remaining, cancel=cancel)
        peer, reply = self.pool.call(invoke,
            budget_s=pending.budget.deadline - time.monotonic(), attempt_s=self.attempt_s,
            cancel=pending.budget.cancel)
        pending.budget.check()
        require(peer in {r["peer_id"] for r in cut.relay_set()["entries"]}, D.NOT_IN_RELAY_SET)
        if reply.ok:
            cut.verify_result(S.READ_RESULTS.decode(reply.body), request=request)
        cut._check_current()
        self.signer.forget_reply("Get", pending.sequence)
        with self._pending_lock:
            self._pending.pop(pending.sequence, None)
        return peer, reply


def _parse_local_blob_dirs(local_blob_dirs) -> tuple[Path, ...]:
    if local_blob_dirs is None:
        env_val = os.environ.get("PARALLAX_BLOB_CACHE_DIR", "").strip()
        if not env_val:
            return ()
        raw_dirs = [p.strip() for p in env_val.split(os.pathsep) if p.strip()]
    else:
        raw_dirs = list(local_blob_dirs)
    out = []
    for item in raw_dirs:
        p = Path(item)
        if p.is_dir():
            out.append(p)
    return tuple(out)


def _read_local_blob_file(path: Path, limit: int) -> bytes | None:
    """Read a content-addressed local blob file; advise DONTNEED on Linux to avoid UMA page-cache bloat."""
    try:
        fd = os.open(path, os.O_RDONLY)
    except OSError:
        return None
    try:
        st = os.fstat(fd)
        if st.st_size > limit:
            return None
        chunks = []
        remaining = st.st_size
        while remaining > 0:
            buf = os.read(fd, min(remaining, 1 << 20))
            if not buf:
                break
            chunks.append(buf)
            remaining -= len(buf)
        raw = b"".join(chunks) if len(chunks) != 1 else chunks[0]
        if st.st_size >= (64 << 10) and hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED"):
            try:
                os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
            except OSError:
                pass
        return raw
    except OSError:
        return None
    finally:
        os.close(fd)


def _verify_blob_bytes(cid: bytes, raw: bytes | None, limit: int) -> bytes | None:
    """Shared content-addressed CID and size check used identically for local cache and network fetches."""
    if type(raw) is not bytes or len(raw) > limit:
        return None
    if ids.cid(raw) != cid:
        return None
    return raw


class ParticipantReads:
    def __init__(self, keeper, *, binding, participant_id, incarnation, timeout_s,
                 cancel=None, blob_get=None, local_blob_dirs=None, open_admission_reader=None):
        require(type(timeout_s) in (int, float) and 0 < timeout_s < float("inf"))
        self.keeper, self.binding = keeper, read_binding(binding)
        self.participant_id, self.incarnation = participant_id, incarnation
        self.timeout_s, self.cancel, self.blob_get = timeout_s, cancel, blob_get
        self.open_admission_reader = open_admission_reader
        self.local_blob_dirs = _parse_local_blob_dirs(local_blob_dirs)
        self.local_cache_hits = 0
        self.local_cache_bytes = 0
        self.network_fetches = 0
        self.network_bytes = 0
        self.blob_mirror = None
        self.blob_cache_write_dir = None
        self.blob_cache_bound = None
        self.export_read_report = False
        self._sources_printed = 0.0
        self._export_scope = threading.local()
        self.mirror_fetches = 0
        self.mirror_bytes = 0
        self.cache_writes = 0
        self.cache = CidCache(max_bytes=128 << 20)
        self._clock = None
        self._lock = threading.Lock()

    def use_local_sources(self, *, cache_dirs=(), mirror_urls=(), cache_write=False,
                          cache_max_bytes=0, cache_min_free_bytes=0):
        """Learner-local blob sources tried before the relays; every blob is still checked against its CID.

        ``cache_dirs`` are read first, then ``mirror_urls`` (untrusted HTTP servers), then the relays.
        With ``cache_write`` every blob that came from a mirror or a relay is stored in ``cache_dirs[0]``.
        """
        dirs = []
        for index, item in enumerate(cache_dirs):
            path = Path(item)
            if index == 0 and cache_write:
                path.mkdir(parents=True, exist_ok=True)
            if path.is_dir():
                dirs.append(path)
        require(not cache_write or (dirs and dirs[0] == Path(tuple(cache_dirs)[0])), D.REFUSED_STATE,
                "blob cache directory is not writable")
        if dirs:
            self.local_blob_dirs = tuple(dict.fromkeys(self.local_blob_dirs + tuple(dirs)))
        if mirror_urls:
            from mesh.participant.blob_mirror import MirrorClient
            self.blob_mirror = MirrorClient(tuple(mirror_urls))
        self.blob_cache_write_dir = dirs[0] if cache_write else None
        if cache_write and (cache_max_bytes or cache_min_free_bytes):
            # A bound on what the cache keeps (learner-local): least recently used blobs go first,
            # and blobs of an export this learner no longer reads are removed.
            from mesh.participant.blob_mirror import BoundedBlobCache
            self.blob_cache_bound = BoundedBlobCache(dirs[0], max_bytes=cache_max_bytes,
                                                     min_free_bytes=cache_min_free_bytes)

    def note_export_root(self, root_cid) -> None:
        if self.blob_cache_bound is not None:
            self.blob_cache_bound.note_export_root(root_cid)

    def export_source_stats(self) -> dict:
        out = dict(cache_hits=self.local_cache_hits, cache_hit_bytes=self.local_cache_bytes,
                   mirror_fetches=self.mirror_fetches, mirror_bytes=self.mirror_bytes,
                   relay_fetches=self.network_fetches, relay_bytes=self.network_bytes,
                   cache_writes=self.cache_writes, single_flight=bool(getattr(self.cache, 'single_flight', False)),
                   single_flight_waits=int(getattr(self.cache, 'single_flight_waits', 0)))
        if self.blob_cache_bound is not None:
            out['cache'] = self.blob_cache_bound.stats()
        return out

    def _print_sources(self, *, final=False) -> None:
        # One line a minute while the export is read, only for a learner that asked for the report.
        if not self.export_read_report:
            return
        now = time.monotonic()
        if not final and now - self._sources_printed < 60.0:
            return
        self._sources_printed = now
        import json
        print('EXPORT_READ_SOURCES ' + json.dumps(self.export_source_stats(), sort_keys=True), flush=True)

    @contextlib.contextmanager
    def export_read_scope(self):
        """Mark this thread as reading parts of the native export.

        Mirrors and the write-through cache apply only inside this scope, so the control,
        head and trunk blobs a learner reads all day are neither asked of a mirror nor kept.
        """
        previous = getattr(self._export_scope, "on", False)
        self._export_scope.on = True
        try:
            yield
        finally:
            self._export_scope.on = previous
            if not previous and (self.local_cache_hits or self.mirror_fetches or self.network_fetches):
                self._print_sources(final=True)

    def _in_export_scope(self) -> bool:
        return bool(getattr(self._export_scope, "on", False))

    def _store_verified(self, cid: bytes, raw: bytes) -> None:
        if self.blob_cache_write_dir is None or not self._in_export_scope():
            return
        if self.blob_cache_bound is not None:
            if self.blob_cache_bound.store(cid, raw):
                self.cache_writes += 1
            self._print_sources()
            return
        from mesh.participant.blob_mirror import store_blob
        if store_blob(self.blob_cache_write_dir, cid, raw):
            self.cache_writes += 1

    def _read_mirror_verified(self, cid: bytes, limit: int) -> bytes | None:
        if self.blob_mirror is None or not self._in_export_scope():
            return None
        verified = _verify_blob_bytes(cid, self.blob_mirror.get(cid, limit), limit)
        if verified is not None:
            self.mirror_fetches += 1
            self.mirror_bytes += len(verified)
        return verified

    def _read_local_verified(self, cid: bytes, limit: int) -> bytes | None:
        if not self.local_blob_dirs or not ids.is_cid(cid):
            return None
        hex_cid = cid.hex()
        for root in self.local_blob_dirs:
            raw = _read_local_blob_file(root / hex_cid, limit)
            verified = _verify_blob_bytes(cid, raw, limit)
            if verified is not None:
                self.local_cache_hits += 1
                self.local_cache_bytes += len(verified)
                if self.blob_cache_bound is not None and root == self.blob_cache_write_dir:
                    self.blob_cache_bound.used(cid)
                    self._print_sources()
                return verified
        return None

    def _make_blob_fetch(self, holder):
        from mesh.wire.status import DynError
        base_fetch = self.keeper.store.get
        def fetch(cid):
            raw = base_fetch(cid)
            if raw is not None:
                return raw
            cut_obj = holder.get('cut')
            if cut_obj is None:
                return None
            limit = min(getattr(cut_obj, '_limit', 1 << 20), 1 << 20)
            local = self._read_local_verified(cid, limit)
            if local is not None:
                cut_obj._check_current()
                return local
            mirrored = self._read_mirror_verified(cid, limit)
            if mirrored is not None:
                cut_obj._check_current()
                self._store_verified(cid, mirrored)
                return mirrored
            if self.blob_get is None:
                return None
            try:
                peer, fetched = self.blob_get(
                    cid, head_cid=cut_obj.head_cid, deadline=cut_obj.budget.deadline,
                    cancel=cut_obj.budget.cancel, max_bytes=limit,
                )
            except DynError as exc:
                if exc.status in (D.REFUSED_PREDECESSOR, D.RETRY_UNAVAILABLE):
                    return None
                raise
            cut_obj._check_current()
            relay_entries = (cut_obj._relay_candidates()["entries"]
                             if hasattr(cut_obj, "_relay_candidates")
                             else cut_obj.relay_set()["entries"])
            require(peer in {r["peer_id"] for r in relay_entries},
                    D.NOT_IN_RELAY_SET, "blob endpoint is outside accepted relay set")
            verified = _verify_blob_bytes(cid, fetched, limit)
            require(verified is not None, D.REFUSED_DIGEST, "fetched blob CID or size mismatch")
            self.network_fetches += 1
            self.network_bytes += len(verified)
            self._store_verified(cid, verified)
            if self._in_export_scope():
                self._print_sources()
            return verified
        fetch._cache_identity = (
            "participant_reads",
            id(self),
            id(self.keeper.store),
            id(self.blob_get),
            self.local_blob_dirs,
        )
        return fetch

    def _budget(self, *, deadline=None, cancel=None):
        end = time.monotonic() + self.timeout_s
        if deadline is not None:
            end = min(end, deadline)
        stop = self.cancel
        if cancel is not None:
            parent = self.cancel
            class Cancel:
                def is_set(self): return cancel.is_set() or bool(parent and parent.is_set())
            stop = Cancel() if parent is not None and parent is not cancel else cancel
        return ReadBudget(end, stop)

    def cut(self, *, deadline=None, cancel=None):
        # Build one complete immutable closure before allowing another adoption.
        # Every original per-blob authority/floor check remains under this same
        # reentrant lock; later use of the returned cut still checks freshness.
        budget = self._budget(deadline=deadline, cancel=cancel)
        holder = {}
        fetch = self._make_blob_fetch(holder) if callable(self.blob_get) else None
        with budget.locked(getattr(self.keeper,'_lock',nullcontext())):
            cut_obj = CommittedReadCut(self.keeper, binding=self.binding, participant_id=self.participant_id,
                incarnation=self.incarnation, budget=budget, cache=self.cache, fetch=fetch)
        if self.open_admission_reader is not None:
            cut_obj._open_admission_reader = self.open_admission_reader
        holder['cut'] = cut_obj
        return cut_obj

    def rebind_cut(self, cached_cut, *, deadline=None, cancel=None):
        """Reuse a verified cut for the exact same accepted head under a fresh budget."""
        cur = self.keeper.current()
        if cur is None or cur.head_cid != cached_cut.head_cid:
            return self.cut(deadline=deadline, cancel=cancel)
        budget = self._budget(deadline=deadline, cancel=cancel)
        view = copy.copy(cached_cut)
        view.budget = budget
        if callable(self.blob_get):
            view._fetch = self._make_blob_fetch({'cut': view})
        view._participant_fences()
        view._check_current()
        return view

    def lookup_range(self, range_id):
        return self.cut().lookup_range(range_id)

    def clock_source(self):
        with self._lock:
            cut = self.cut()
            sample = cut.clock_source()
            if self._clock is not None:
                old = self._clock
                require(sample["revision"] >= old["revision"] and sample["clock_seq"] >= old["clock_seq"]
                        and sample["served"] >= old["served"], D.RECORD_REJECTED, "committed clock regression")
                require(sample["clock_seq"] != old["clock_seq"] or sample["served"] == old["served"],
                        D.PAYLOAD_FORK, "clock sequence fork")
            cut._check_current()
            self._clock = dict(sample)
            return sample

    def ownership(self, block):
        return self.cut().ownership(block)

    def attempt(self, block):
        return self.cut().attempt(block)

    def head(self, block):
        return self.cut().head(block)

    def head_optional(self, block):
        return self.cut().head_optional(block)

    def owner_evidence(self, pid, inc):
        return self.cut().owner_evidence(pid, inc)

    def current_participant(self, pid):
        return self.cut().current_participant(pid)

    def session(self, pid, inc):
        return self.cut().session(pid, inc)

    def policy(self):
        return self.cut().policy()

    def issued_range(self, grant_id):
        return self.cut().issued_range(grant_id)

    def terminal_work(self, grant_id, parts):
        return self.cut().terminal_work(grant_id, parts)

    def serving(self, kind, object_id, caller_epoch):
        return self.cut().serving(kind, object_id, caller_epoch)

    def relay_set(self):
        return self.cut().relay_set()

    def source(self, cid, token_count, *, deadline=None, cancel=None, check_learner=None):
        """Exact LE-u32 tile bytes, authorized by the current signed corpus.

        blob_get(cid, *, head_cid, deadline, cancel, max_bytes=1048576) -> (relay_peer_id, bytes)
        Production callbacks enforce max_bytes before extending the tile buffer.
        must use participant-owned DynBlob.Get with the original deadline and
        cancellation. Membership and content are checked again after delivery.
        """
        require(ids.is_cid(cid) and type(token_count) is int and token_count > 0, D.REFUSED_BINDING)
        cut = self.cut() if deadline is None and cancel is None else self.cut(deadline=deadline,cancel=cancel)
        manifest = cut.corpus_manifest()
        require(any(t["cid"] == cid and t["token_count"] == token_count for t in manifest.body["tiles"]),
                D.REFUSED_BINDING, "tile not in accepted corpus")
        require(callable(self.blob_get), D.RETRY_UNAVAILABLE, "authenticated DynBlob.Get source required")
        def fetch(wanted):
            kwargs = dict(head_cid=cut.head_cid, deadline=cut.budget.deadline, cancel=cut.budget.cancel)
            if cut._run.get('execution_profile') == 'production':
                kwargs['max_bytes'] = 4 * token_count
            peer, raw = self.blob_get(wanted, **kwargs)
            cut._check_current()
            cut.current_relay(peer)
            return raw
        if cut._run.get('execution_profile') == 'production':
            # Content identity is immutable; the participant's live G grant
            # is not. Every production read must re-enter relay authorization.
            cut.budget.check()
            raw = fetch(cid)
            cut.budget.check()
            require(raw is not None, D.RETRY_UNAVAILABLE, "tile bytes unavailable")
            require(type(raw) is bytes and ids.cid(raw) == cid, D.REFUSED_DIGEST, "tile CID mismatch")
            require(len(raw) <= 4 * token_count, D.REFUSED_LIMIT, "tile exceeds bound")
        else:
            raw = self.cache.get(cid, fetch, cut.budget, limit=4 * token_count)
        require(len(raw) == 4 * token_count, D.REFUSED_BINDING, "tile must contain exact LE-u32 token bytes")
        if check_learner is not None:
            check_learner()
        cut._check_current()
        return raw
