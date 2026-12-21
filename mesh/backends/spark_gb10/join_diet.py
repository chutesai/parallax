"""Fetch less when a learner restores a checkpoint it has to download (a join).

Nothing here changes what a checkpoint is, what the trusted export contains, or what the
restore compares: the restore still hands every loader the exact chunk bytes the authenticated
manifest names, and still hashes the whole resident state against that manifest afterwards.
The only thing that changes is WHERE some of those bytes come from.

Two learner-local options (mesh/participant/local_options.py), both off by default:

``join_derive_coordinator_banks``
    The checkpoint stores every expert bank twice: as the bank object (``bank_N``: all rows of
    one layer, 2-bit codes 0 -> 0, +1 -> 1, -1 -> 2, or int8 on a CPU build) and inside the
    coordinator (``offnode_code_banks[N].codes``: the rows this learner does not own, 2-bit
    codes -1 -> 0, 0 -> 1, +1 -> 2, up and down side by side per row).  The second is a fixed
    re-coding of the first.  With the option the coordinator's chunks are not fetched: the bank
    object's chunks are fetched (each checked against its sha256 as always), re-coded on the
    host, cut into chunks, and used only if every derived chunk has exactly the digest the
    manifest lists.  If a single digest differs the real chunks are fetched and the restore
    behaves as without the option.  The bank object's chunks are kept (on disk when a spill
    directory is set, otherwise in host memory) until the bank object itself loads, so they
    are fetched once.

``join_spill_dir``
    A directory for chunks that the manifest references more than once (the coordinator holds
    a copy of every runtime's and the expert optimizer's state).  A chunk with references left
    is written there after its first fetch and read back (sha256 checked) instead of being
    fetched again.  The files are removed when the restore ends.

Both apply only to a checkpoint without a local directory (a fetched one).

An export made with a sealed ``model.join_transport`` goes further (export_transport.py): the
tensors its transport declares derived are not in the export at all, so this module computes
them for every joiner, with or without the options, and a derivation that does not reproduce
the manifest's digests refuses the restore.  With ``reuse_verified_expert_banks`` the bank
object's chunks are not kept after the derivation, because the bank object then finds its bytes
resident and does not ask for them.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Lock, RLock

from mesh.runtime.fleet_formats import tensors as F
from mesh.runtime.fleet_formats.torch_checkpoint import REF
from mesh.wire.status import DynError, DynStatus as D

OPTION_DERIVE = 'join_derive_coordinator_banks'
OPTION_SPILL_DIR = 'join_spill_dir'
_SMALL_CHUNK, _SMALL_TOTAL = 64 << 10, 32 << 20
HEARTBEAT_INTERVAL_S = 30.0


def options():
    """(derive banks, spill directory or '') from the installed learner-local options."""
    from mesh.participant import local_options
    return local_options.get(OPTION_DERIVE) is True, str(local_options.get(OPTION_SPILL_DIR) or '')


def _is_ref(value) -> bool:
    return type(value) is dict and set(value) == {REF}


def _digests(value):
    if _is_ref(value):
        yield from value[REF][2]
    elif type(value) is dict:
        for item in value.values():
            yield from _digests(item)
    elif type(value) in (tuple, list, set):
        for item in value:
            yield from _digests(item)


def _recode_table():
    """Byte table: four 2-bit bank codes (0, +1, -1 as 0, 1, 2) to four row codes (-1, 0, +1 as 0, 1, 2).

    The reserved field value 3 is kept as 3, so a damaged byte can never be re-coded into a valid
    one; its chunk then fails the digest comparison and the real chunk is fetched.
    """
    import numpy as np
    field = (1, 2, 0, 3)
    table = np.empty(256, dtype=np.uint8)
    for byte in range(256):
        table[byte] = sum(field[(byte >> shift) & 3] << shift for shift in (0, 2, 4, 6))
    return table


def recode_bank_bytes(packed):
    """2-bit bank bytes (numpy uint8, any shape) to the coordinator's 2-bit row bytes. Exact."""
    return _recode_table()[packed]


def pack_rows_int8(codes):
    """int8 codes in {-1, 0, 1}, shape (rows, width), to the coordinator's 2-bit row bytes.

    Same layout as the coordinator's own packer: four codes per byte along the row, lowest bits
    first, a row whose width is not a multiple of four padded with code 0.
    """
    import numpy as np
    rows, width = codes.shape
    pad = (-width) % 4
    if pad:
        codes = np.concatenate([codes, np.zeros((rows, pad), dtype=np.int8)], axis=1)
    fields = (codes + 1).astype(np.uint8).reshape(rows, -1, 4)
    return (fields[..., 0] | (fields[..., 1] << 2) | (fields[..., 2] << 4) | (fields[..., 3] << 6)).astype(np.uint8)


def derive_codes(bank, expert_ids, codes_ref):
    """The coordinator's ``codes`` tensor for ``expert_ids`` from a decoded bank object, or None.

    ``bank`` is the decoded tree of a bank object (``encoding``, ``up``, ``down``, scales);
    ``codes_ref`` is the manifest's reference for the tensor wanted (dtype, shape, digests).
    None means "this layout is not one the derivation covers"; the caller then fetches.
    """
    import numpy as np
    import torch
    dtype, shape, _chunks = codes_ref[REF]
    ids = [int(e) for e in expert_ids]
    if dtype != 'uint8' or len(shape) != 3 or shape[0] != len(ids) or shape[1] != 2 or not ids:
        return None
    width = int(shape[2])
    encoding = bank.get('encoding')
    sides = []
    for name in ('up', 'down'):
        value = bank.get(name)
        if not isinstance(value, torch.Tensor):
            return None
        array = value.detach().cpu().contiguous().numpy()
        if encoding == 'main-ternary2':
            if array.dtype != np.uint8 or width <= 0 or array.size % width:
                return None
            rows = array.reshape(-1, width)
            if max(ids) >= rows.shape[0] or min(ids) < 0:
                return None
            sides.append(recode_bank_bytes(rows[ids]))
        elif encoding == 'int8':
            if array.dtype != np.int8 or array.ndim < 2:
                return None
            rows = array.reshape(array.shape[0], -1)
            if max(ids) >= rows.shape[0] or min(ids) < 0 or (rows.shape[1] + 3) // 4 != width:
                return None
            selected = rows[ids]
            if selected.size and (selected.min() < -1 or selected.max() > 1):
                return None
            sides.append(pack_rows_int8(selected))
        else:
            return None
    return torch.from_numpy(np.ascontiguousarray(np.stack(sides, axis=1)))


class _Spill:
    """Chunks kept between two uses inside one restore: files in a private directory, or host memory."""

    def __init__(self, directory: str):
        self.directory = None
        self.memory = {}
        self.lock = Lock()
        self.bytes_now = self.bytes_peak = self.failed = 0
        if directory:
            self.directory = Path(directory) / f'restore-spill-{os.getpid()}-{time.monotonic_ns()}'
            try:
                self.directory.mkdir(parents=True, exist_ok=False)
            except OSError as exc:
                # A volume that cannot be written only costs the saving.
                print(f'CHECKPOINT_JOIN_DIET_SPILL_UNAVAILABLE error={type(exc).__name__}: {exc}', flush=True)
                self.directory, self.failed = None, 1

    @property
    def on_disk(self) -> bool:
        return self.directory is not None

    def put(self, digest: str, raw: bytes) -> bool:
        """Keep ``raw``. False when it could not be kept (a disk that is full or failing)."""
        with self.lock:
            if self.directory is None:
                if digest in self.memory:
                    return True
                self.memory[digest] = raw
            else:
                path = self.directory / digest
                if path.exists():
                    return True
                tmp = path.with_name(digest + '.tmp')
                try:
                    tmp.write_bytes(raw)
                    os.replace(tmp, path)
                except OSError as exc:
                    # A full or failing disk only costs the saving: the chunk is fetched again when needed.
                    self.failed += 1
                    if self.failed == 1:
                        print(f'CHECKPOINT_JOIN_DIET_SPILL_UNAVAILABLE error={type(exc).__name__}: {exc}', flush=True)
                    try:
                        tmp.unlink()
                    except OSError:
                        pass
                    return False
            self.bytes_now += len(raw)
            self.bytes_peak = max(self.bytes_peak, self.bytes_now)
            return True

    def take(self, digest: str, *, last: bool):
        """The kept bytes of ``digest`` (checked again when they come from disk), or None."""
        with self.lock:
            if self.directory is None:
                raw = self.memory.pop(digest, None) if last else self.memory.get(digest)
                if raw is not None and last:
                    self.bytes_now -= len(raw)
                return raw
            path = self.directory / digest
        try:
            raw = path.read_bytes()
        except OSError:
            return None
        ok = hashlib.sha256(raw).hexdigest() == digest
        if last or not ok:
            try:
                path.unlink()
                with self.lock:
                    self.bytes_now -= len(raw)
            except OSError:
                pass
        return raw if ok else None

    def close(self) -> None:
        self.memory.clear()
        if self.directory is not None:
            shutil.rmtree(self.directory, ignore_errors=True)


def _covers_whole_bank(state, entry) -> bool:
    """True when a bank-rows entry derives every row of its bank object (rows 0..n-1, n from the scales)."""
    from . import export_transport as X
    subtree = X.at(state, entry['target'][:-1])
    bank = state.get(entry['sources'][0][0])
    scales = bank.get('up_scales') if type(bank) is dict else None
    if type(subtree) is not dict or not X.is_ref(scales) or not scales[REF][1]:
        return False
    rows = int(scales[REF][1][0])
    return [int(e) for e in subtree.get('expert_ids', ())] == list(range(rows))


class _Plan:
    """One tensor that is computed instead of fetched."""
    __slots__ = ('entry', 'forced', 'done', 'ok', 'failure', 'failed_at')

    def __init__(self, entry, forced):
        self.entry, self.forced, self.done, self.ok = entry, forced, False, False
        # A declared derivation that raised: the error and when the attempt ended.  Readers that were
        # already waiting for that attempt get the same error; one that arrives later tries again.
        self.failure, self.failed_at = None, 0.0


class DietSource:
    """Stands between the restore's reader and the checkpoint bundle; see the module text.

    ``get(digest)`` returns exactly the bytes whose sha256 is ``digest``, as the bundle would.
    With an export transport (mesh/backends/spark_gb10/export_transport.py) the tensors it
    declares derived are computed here and never fetched: their chunks are not in the export,
    so a derivation that does not reproduce the manifest's digests refuses the restore.
    """

    def __init__(self, bundle, state, *, derive: bool, spill_dir: str, tree, decode, transport=None,
                 keep_bank_chunks: bool = True, heartbeat=None):
        from . import export_transport as X
        self._x = X
        self.inner = bundle
        self.directory = getattr(bundle, 'directory', None)
        self.read_small_chunks = getattr(bundle, 'read_small_chunks', None)
        self._state, self._transport = state, transport
        self._tree, self._decode = tree, decode
        self._lock, self._derive_lock = Lock(), RLock()
        self._spill = _Spill(spill_dir)
        self._on_disk = self._spill.on_disk
        self._transport_stats_at_start = dict(transport.stats) if transport is not None else {}
        self._remaining = {}
        for digest in _digests(state):
            self._remaining[digest] = self._remaining.get(digest, 0) + 1
        # target digest -> plans whose derived tensor contains it.
        self._by_digest, self._bank_digests = {}, set()
        self._derived = {}
        # The loaders read some small tensors (scales, counters) more often than the manifest
        # references them; such chunks stay in memory for the restore (at most 32 MiB in all).
        self._small, self._small_bytes = {}, 0
        self._flights = {}
        # The restore's reader runs the learner's authorization check at most every 30 s while it reads
        # chunks.  A derivation fetches many chunks inside one of the reader's reads, so the same check
        # runs here between those fetches, at the same interval.
        self._heartbeat = heartbeat if callable(heartbeat) else None
        self._last_heartbeat = time.monotonic()
        entries = [(entry, True) for entry in (transport.derived if transport is not None else ())]
        if derive:
            declared = [entry for entry, _forced in entries]
            entries += [(X._plain_entry(entry), False) for entry in X.candidates(state, (X.FEATURE_BANK_COPY,))
                        if X._plain_entry(entry) not in declared]
        self._omitted = transport.omitted if transport is not None else frozenset()
        seen_targets = set()
        for entry, forced in entries:
            target = X.at(state, entry['target'])
            key = X._ref_key(target)
            if key in seen_targets:
                continue
            seen_targets.add(key)
            plan = _Plan(entry, forced)
            plan_sources = set()
            for digest in target[REF][2]:
                self._by_digest.setdefault(digest, []).append(plan)
            # When the learner chose to reuse verified banks AND the derived rows are every row of the
            # bank, the bank object is expected to find its bytes resident and not to read its chunks:
            # its own references are then not counted as reads, so a bank chunk is kept after the
            # derivation only if some other tensor still reads it.  (If the bank object does read them
            # after all, they are fetched again.)  Otherwise they are kept for the bank object.
            bank_object_skips = (entry['rule'] == X.RULE_BANK_ROWS and not keep_bank_chunks
                                 and _covers_whole_bank(state, entry))
            for source in entry['sources']:
                digests = X.at(state, source)[REF][2]
                if bank_object_skips:
                    for digest in digests:
                        self._remaining[digest] -= 1
                # The derivation reads each distinct chunk of a source once more than the manifest
                # references it (a chunk that repeats inside the sources is fetched once for all of them).
                for digest in dict.fromkeys(digests):
                    if digest in plan_sources:
                        continue
                    plan_sources.add(digest)
                    self._remaining[digest] = self._remaining.get(digest, 0) + 1
                    if entry['rule'] == X.RULE_BANK_ROWS:
                        self._bank_digests.add(digest)
        self.stats = dict(fetched_bytes=0, fetched_chunks=0, derived_bytes=0, derived_chunks=0,
                          kept_bytes=0, kept_chunks=0, banks_derived=0, banks_fetched_instead=0,
                          tensors_derived=0)

    # -- plain chunks ---------------------------------------------------------------------
    def _obtain(self, digest):
        # One fetch at a time per chunk: two readers that want the same chunk at the same moment (a
        # tensor whose chunks repeat, two source tensors with equal bytes) must not both fetch it.
        with self._lock:
            flight = self._flights.setdefault(digest, Lock())
        with flight:
            return self._obtain_one(digest)

    def _obtain_one(self, digest):
        with self._lock:
            left = self._remaining.get(digest, 1) - 1
            self._remaining[digest] = left
            raw = self._small.get(digest)
        if raw is None:
            raw = self._spill.take(digest, last=left <= 0)
        if raw is not None:
            with self._lock:
                self.stats['kept_bytes'] += len(raw)
                self.stats['kept_chunks'] += 1
            return raw
        try:
            raw = self.inner.get(digest)
        except BaseException:
            with self._lock:                               # a read that failed was not a read
                self._remaining[digest] = left + 1
            raise
        self._maybe_heartbeat()
        with self._lock:
            self.stats['fetched_bytes'] += len(raw)
            self.stats['fetched_chunks'] += 1
            if len(raw) <= _SMALL_CHUNK and self._small_bytes + len(raw) <= _SMALL_TOTAL:
                self._small[digest] = raw
                self._small_bytes += len(raw)
                return raw
        if left > 0 and (self._on_disk or digest in self._bank_digests):
            self._spill.put(digest, raw)
        return raw

    def _maybe_heartbeat(self) -> None:
        if self._heartbeat is None:
            return
        now = time.monotonic()
        with self._lock:
            if now - self._last_heartbeat < HEARTBEAT_INTERVAL_S:
                return
            self._last_heartbeat = now
        self._heartbeat()

    # -- derived chunks -------------------------------------------------------------------
    def _derive(self, plan, asked=None) -> None:
        X, entry, state = self._x, plan.entry, self._state
        target = X.at(state, entry['target'])
        is_bank = entry['rule'] == X.RULE_BANK_ROWS
        label = '.'.join(str(p) for p in entry['target'])
        ok = False
        try:
            with ThreadPoolExecutor(max_workers=4, thread_name_prefix='join-diet') as pool:
                wanted = list(dict.fromkeys(d for source in entry['sources'] for d in X.at(state, source)[REF][2]))
                counted = []

                def fetch(digest):
                    raw = self._obtain(digest)
                    counted.append(digest)
                    return raw

                fetched = dict(zip(wanted, pool.map(fetch, wanted)))
                obtain = self._obtain

                class _Local:
                    @staticmethod
                    def get(digest, _fetched=fetched):
                        raw = _fetched.get(digest)
                        return raw if raw is not None else obtain(digest)

                tensors = [self._decode(X.at(state, source), _Local) for source in entry['sources']]
                del fetched
                value = X.compute(entry, state, tensors)
                del tensors
                if value is not None and tuple(value.shape) == tuple(target[REF][1]):
                    chunks = []
                    actual = self._tree(value, lambda digest, raw: chunks.append((digest, raw)), None, pool=pool)
                    del value
                    if X._ref_key(actual) == X._ref_key(target):
                        for digest, raw in chunks:
                            # Kept only for a reader: the one asking now, or a reference not yet read.
                            if digest == asked or self._remaining.get(digest, 0) > 0:
                                self._derived[digest] = bytes(raw)
                        self.stats['banks_derived' if is_bank else 'tensors_derived'] += 1
                        ok = True
        except Exception as exc:  # an unforced plan only loses its saving: the real chunks are fetched
            print(f'CHECKPOINT_JOIN_DIET_UNAVAILABLE key={label} error={type(exc).__name__}: {exc}', flush=True)
            if plan.forced:
                # The export does not hold these chunks: there is nothing to fall back to.  The reads
                # this attempt counted are given back, the plan is left open, and the error is kept:
                # readers that were waiting for this attempt get it, a later reader tries again.
                with self._lock:
                    for digest in counted:
                        self._remaining[digest] = self._remaining.get(digest, 0) + 1
                if not isinstance(exc, DynError):
                    try:
                        F.require(False, f'derived checkpoint tensor could not be computed: '
                                         f'{type(exc).__name__}: {exc}', D.REFUSED_DIGEST)
                    except DynError as wrapped:
                        exc = wrapped
                plan.failure, plan.failed_at = exc, time.monotonic()
                raise exc
        plan.done, plan.ok = True, ok
        if not ok and not plan.forced:
            self.stats['banks_fetched_instead'] += 1
            key = entry['target'][2] if is_bank else label
            print(f'CHECKPOINT_JOIN_DIET_FETCHED_INSTEAD key={key}', flush=True)

    def _take_derived(self, digest):
        """A derived chunk kept in memory or in the spill directory, or None. Counts one reference."""
        with self._lock:
            left = self._remaining.get(digest, 1) - 1
            self._remaining[digest] = left
        raw = self._derived.get(digest)
        if raw is None:
            raw = self._spill.take(digest, last=left <= 0)
            if raw is None:
                with self._lock:
                    self._remaining[digest] = left + 1
            return raw
        if left <= 0:
            del self._derived[digest]
            self._spill.take(digest, last=True)           # a copy an earlier derivation may have spilled
        elif self._on_disk and self._spill.put(digest, raw):
            del self._derived[digest]
        return raw

    def get(self, digest):
        F.require(type(digest) is str and len(digest) == 64, 'invalid chunk identity')
        plans = self._by_digest.get(digest)
        if plans:
            arrived = time.monotonic()
            with self._derive_lock:
                raw = self._take_derived(digest)
                if raw is None:
                    for plan in plans:
                        # A declared derivation may run again (its kept chunk was lost); an optional one runs once.
                        if not plan.done or (plan.forced and plan.ok):
                            if plan.failure is not None and arrived <= plan.failed_at:
                                raise plan.failure    # this reader waited for the attempt that failed
                            plan.failure = None
                            self._derive(plan, digest)
                            raw = self._take_derived(digest)
                            if raw is not None:
                                break
                if raw is not None:
                    with self._lock:
                        self.stats['derived_bytes'] += len(raw)
                        self.stats['derived_chunks'] += 1
                    return raw
            F.require(digest not in self._omitted,
                      'derived checkpoint tensor differs from the manifest', D.REFUSED_DIGEST)
        return self._obtain(digest)

    def close(self) -> None:
        self._derived.clear()
        self._small.clear()
        self.stats['kept_peak_bytes'] = self._spill.bytes_peak
        self.stats['spill_writes_failed'] = self._spill.failed
        self._spill.close()
        if self._transport is not None:
            self.stats.update(export_transport='+'.join(self._transport.features), **{
                key: value - self._transport_stats_at_start.get(key, 0)
                for key, value in self._transport.stats.items()})
            # Bytes of payloads read from the export: an encoded chunk counts as stored, not as decoded.
            self.stats['payload_bytes_fetched'] = (self.stats['fetched_bytes'] - self.stats['decoded_bytes']
                                                   + self.stats['encoded_bytes_fetched'])
        print('CHECKPOINT_JOIN_DIET ' + json.dumps(self.stats, sort_keys=True), flush=True)


def source_for(bundle, state, *, tree, decode, heartbeat=None):
    """The bundle itself (base behaviour), or a DietSource when an option or the export asks for one."""
    derive, spill_dir = options()
    transport = getattr(bundle, 'transport', None)
    if getattr(bundle, 'directory', None) is not None or (transport is None and not (derive or spill_dir)):
        return bundle
    from mesh.participant import local_options
    if transport is not None and not spill_dir and local_options.volume():
        # Sealed model.join_transport: a joiner that set no option still fetches no payload twice; the
        # chunks with more than one reader wait in the learner's own volume and are removed afterwards.
        spill_dir = os.path.join(local_options.volume(), 'restore_spill')
        try:
            os.makedirs(spill_dir, exist_ok=True)
            # A restore that was killed left its chunks here; one learner process owns a volume.
            for stale in os.listdir(spill_dir):
                if stale.startswith('restore-spill-'):
                    shutil.rmtree(os.path.join(spill_dir, stale), ignore_errors=True)
        except OSError:
            spill_dir = ''
    return DietSource(bundle, state, derive=derive, spill_dir=spill_dir, tree=tree, decode=decode,
                      transport=transport, heartbeat=heartbeat,
                      keep_bank_chunks=not (transport is not None
                                           and local_options.get('reuse_verified_expert_banks') is True))
