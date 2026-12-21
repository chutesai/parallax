"""Chunked local checkpoint composition using existing canonical tensor bytes.

Content-addressed chunks bound transient host copies; the small root manifest
is authenticated independently by CheckpointAuthority. This is a local storage
format, not a fleet wire record. No pickle, quantization or seed reconstruction.
"""
from dataclasses import asdict
import hashlib
import math
import os
from pathlib import Path
from collections import OrderedDict, deque
from concurrent.futures import ThreadPoolExecutor
from threading import Lock
import warnings

from mesh.runtime.fleet_formats import tensors as F
from mesh.runtime.fleet_formats.spark_checkpoint import CheckpointBundle, validate_chunk_inventory
from mesh.runtime.fleet_formats.torch_checkpoint import CHUNK, REF
from mesh.wire import cbor as _cbor
from mesh.wire import ids
from mesh.wire.status import DynStatus as D
from .tensors import capture_tensor, materialize_tree, snapshot_tree


def _fast_restore_enabled() -> bool:
    raw = os.environ.get('MESH_CKPT_FAST_RESTORE', '0').strip().lower()
    return raw not in ('0', 'false', 'no', 'off', '')


def _nonblocking_write_enabled() -> bool:
    raw = os.environ.get('MESH_CKPT_NONBLOCKING_WRITE', '0').strip().lower()
    return raw not in ('0', 'false', 'no', 'off', '')


def _reuse_verified_banks_enabled() -> bool:
    """Learner-local option (never an environment variable); see mesh/participant/local_options.py."""
    from mesh.participant import local_options
    return local_options.get('reuse_verified_expert_banks') is True


def _link_unchanged_banks_enabled() -> bool:
    """Learner-local option (never an environment variable); see mesh/participant/local_options.py."""
    from mesh.participant import local_options
    return local_options.get('ckpt_link_unchanged_banks') is True


def _reuse_audit_every() -> int:
    """Every N-th capture with ``ckpt_link_unchanged_banks`` derives every bank and compares."""
    from mesh.participant import local_options
    return int(local_options.get('ckpt_reuse_audit_every')) or 8


def _deferred_hash_budget_bytes() -> int:
    """Learner-local ``ckpt_deferred_hash_mib`` (0: off, the base behaviour): bytes of copied state that
    may wait in memory to be packed and hashed after the capturing thread has gone on."""
    from mesh.participant import local_options
    return int(local_options.get('ckpt_deferred_hash_mib') or 0) << 20


def _packed_chunk_size(dtype_name, n_elems) -> int:
    """Exact length of the canonical packed chunk of ``n_elems`` elements (what ``_pack_chunk_hash`` writes)."""
    nbytes = int(n_elems) * F.ITEMSIZE[dtype_name]
    return (len(_cbor._head(4, 4)) + len(_cbor.encode('tensor')) + len(_cbor.encode(dtype_name))
            + len(_cbor.encode([int(n_elems)])) + len(_cbor._head(2, nbytes)) + nbytes)


def _ref_chunk_sizes(value):
    """(digest, exact file size) of every chunk a manifest subtree references, in order."""
    if type(value) is dict and set(value) == {REF}:
        dtype, shape, digests = value[REF]
        total, per_chunk = math.prod(shape), max(1, CHUNK // F.ITEMSIZE[dtype])
        F.require(len(digests) == (total + per_chunk - 1) // per_chunk, 'reference chunk count differs')
        for index, digest in enumerate(digests):
            yield digest, _packed_chunk_size(dtype, min(per_chunk, total - index * per_chunk))
    elif type(value) is dict:
        for item in value.values():
            yield from _ref_chunk_sizes(item)
    elif type(value) in (tuple, list, set):
        for item in value:
            yield from _ref_chunk_sizes(item)


def _link_reference_chunks(subtree, directories, linker) -> bool:
    """Have the writer place every chunk of ``subtree`` from the files of an earlier local checkpoint.

    Nothing is queued unless every chunk has a file of its exact size; False means "derive the bank".
    The files are trusted as the hard-link option trusts them (name and size, written by this
    learner); the bytes themselves are not passed through memory or hashed again here.
    """
    try:
        chunks = list(dict(_ref_chunk_sizes(subtree)).items())
        sources = linker.plan_links(chunks, directories)
    except Exception as exc:
        print(f'CHECKPOINT_BANK_REUSE_UNAVAILABLE link error={type(exc).__name__}: {exc}', flush=True)
        return False
    if sources is None:
        return False
    linker.enqueue_links(chunks, sources)
    return True


def _resident_tree_equals(obj, expected_tree) -> bool:
    """True when the object's resident state already hashes to ``expected_tree`` (chunk for chunk)."""
    import torch
    def _put(_digest, _raw):
        return None
    _put._s45_hash_only = True
    try:
        state = getattr(obj, 'checkpoint_state', obj.state_dict)()
        # Cheap refusal first: one chunk of the first tensor decides almost every "not resident" case.
        if type(state) is dict and type(expected_tree) is dict:
            for key, value in state.items():
                ref = expected_tree.get(key)
                if isinstance(value, torch.Tensor) and type(ref) is dict and set(ref) == {REF} and value.numel():
                    flat = value.detach().contiguous().reshape(-1)
                    part = flat[:max(1, CHUNK // value.element_size())].to(device='cpu', copy=True)
                    digest, _size = _hash_chunk_only(part, str(value.dtype).removeprefix('torch.'))
                    if not ref[REF][2] or digest != ref[REF][2][0]:
                        return False
                    break
        with ThreadPoolExecutor(max_workers=4, thread_name_prefix='ckpt-resident') as pool:
            actual = _tree(state, _put, {}, pool=pool)
        return F.pack(actual) == F.pack(expected_tree)
    except Exception as exc:  # an object that cannot be hashed yet is simply loaded
        print(f'CHECKPOINT_BANK_REUSE_UNAVAILABLE resident_hash error={type(exc).__name__}: {exc}', flush=True)
        return False


def proven_bank_keys(coordinator_object, expected_state, resident_bank_trees) -> tuple:
    """Runtime keys whose off-node bank need not be derived again for the restore read-back.

    The coordinator stores each expert bank a second time, as rows of packed codes with a binding
    per row.  Deriving that encoding from the resident bank (unpack to int8 on the device, copy to
    the host, repack, 8 rows at a time on one thread) is where a restore read-back spent 271-348 s.
    It is skipped for a runtime when
    - the resident bank, hashed just now (``resident_bank_trees``), equals the manifest's tree of
      the bank object, so the resident bytes are the manifest's, and
    - the manifest's rows are the rows this learner holds off-node (same row ids).
    What then still stands between a wrong bank row and the first training step is unchanged:
    every row binding was checked when the coordinator loaded, and the expert verification that
    follows every restore recomputes each resident row's checksum against its expectation (the
    caller drops any cached row checksum so that it cannot be short-circuited).
    """
    expected = expected_state.get('coordinator')
    banks = expected.get('offnode_code_banks') if type(expected) is dict else None
    offnode_ids = getattr(coordinator_object, 'offnode_ids', None)
    if type(banks) is not dict or not callable(offnode_ids):
        return ()
    proven = []
    for key, subtree in banks.items():
        name = 'bank_' + str(key)
        actual = resident_bank_trees.get(name)
        try:
            same_rows = [int(e) for e in subtree['expert_ids']] == [int(e) for e in offnode_ids(int(key))]
        except Exception as exc:
            print(f'CHECKPOINT_BANK_REUSE_UNAVAILABLE key={key} error={type(exc).__name__}: {exc}', flush=True)
            same_rows = False
        if actual is not None and name in expected_state and same_rows and F.pack(actual) == F.pack(expected_state[name]):
            proven.append(key)
    return tuple(proven)


def graft_proven_banks(actual_tree, expected_coordinator, proven):
    """Put the authenticated subtree of each proven bank where the skipped derivation would have gone."""
    expected_banks = expected_coordinator['offnode_code_banks']
    derived = actual_tree.get('offnode_code_banks') or {}
    F.require(type(derived) is dict and not (set(derived) & set(proven)), 'proven bank was derived twice')
    merged = {key: (expected_banks[key] if key in proven else derived[key])
              for key in expected_banks if key in proven or key in derived}
    merged.update({key: value for key, value in derived.items() if key not in merged})
    return dict(actual_tree, offnode_code_banks=merged)


def _ref_digests(value):
    if type(value) is dict and set(value) == {REF}:
        yield from value[REF][2]
    elif type(value) is dict:
        for item in value.values():
            yield from _ref_digests(item)
    elif type(value) in (tuple, list, set):
        for item in value:
            yield from _ref_digests(item)


class BankReference:
    """What the last authenticated checkpoint of this process recorded for each expert bank.

    ``offnode[key]`` is the coordinator's subtree for runtime ``key`` (row ids, packed codes as chunk
    references, row bindings); ``banks[key]`` is the bank object's own tree (the resident bank and
    its scales as chunk references); ``fingerprints[key]`` is ``bank_fingerprint`` at that moment;
    ``directories`` are local directories that may hold the referenced chunk files, newest first.
    """
    __slots__ = ('offnode', 'banks', 'fingerprints', 'directories')

    def __init__(self, offnode, banks, fingerprints, directories):
        self.offnode, self.banks, self.fingerprints = offnode, banks, fingerprints
        self.directories = [Path(d) for d in directories if d is not None][:3]


def establish_bank_reference(bindings, state, directory, previous=None):
    """Record ``state`` (an authenticated manifest's state tree) as the reference for later captures."""
    coord = bindings.state_objects.get('coordinator')
    fingerprint = getattr(coord, 'bank_fingerprint', None)
    banks = state.get('coordinator', {}).get('offnode_code_banks') if type(state.get('coordinator')) is dict else None
    if not callable(fingerprint) or type(banks) is not dict:
        return None
    fingerprints = {}
    for key in banks:
        try:
            fingerprints[key] = fingerprint(int(key))
        except Exception as exc:  # an unexpected bank layout only costs the reuse
            print(f'CHECKPOINT_BANK_REUSE_UNAVAILABLE key={key} error={type(exc).__name__}: {exc}', flush=True)
            fingerprints[key] = None
    directories = ([directory] if directory is not None else []) + (previous.directories if previous else [])
    reference = BankReference(
        offnode=dict(banks),
        banks={key: state.get('bank_' + str(key)) for key in banks},
        fingerprints=fingerprints, directories=directories)
    coord._bank_reference = reference
    return reference


def _reemit_reference_chunks(subtree, directories, put, pool):
    """Read each referenced chunk from a local checkpoint, check its sha256, and hand it to ``put``.

    Returns False (and the caller derives the bank instead) if a chunk is absent or does not match.
    """
    digests = tuple(dict.fromkeys(_ref_digests(subtree)))

    def load(digest):
        for directory in directories:
            try:
                with open(directory / digest, 'rb') as fh:
                    raw = fh.read()
                    if len(raw) >= 65536 and hasattr(os, 'posix_fadvise') and hasattr(os, 'POSIX_FADV_DONTNEED'):
                        try:
                            os.posix_fadvise(fh.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
                        except OSError:
                            pass
            except OSError:
                continue
            if hashlib.sha256(raw).hexdigest() == digest:
                return raw
        return None

    for start in range(0, len(digests), 8):
        group = digests[start:start + 8]
        loaded = list(pool.map(load, group)) if pool is not None else [load(d) for d in group]
        if any(raw is None for raw in loaded):
            return False
        for digest, raw in zip(group, loaded):
            put(digest, raw)
    return True


def _staging_budget_bytes(default_mib: int = 2048) -> int:
    raw = os.environ.get('MESH_CKPT_STAGING_BUDGET_MIB', '').strip()
    if raw:
        try:
            mib = max(16, min(8192, int(raw)))
            return mib << 20
        except ValueError:
            pass
    return default_mib << 20


def _estimate_live_tree_bytes(value) -> int:
    import torch
    from .streaming import Deferred
    if isinstance(value, Deferred):
        return 0
    if isinstance(value, torch.Tensor):
        return int(value.numel() * value.element_size())
    if isinstance(value, dict):
        return sum(_estimate_live_tree_bytes(v) for v in value.values())
    if type(value) in (list, tuple, set):
        return sum(_estimate_live_tree_bytes(v) for v in value)
    return 0


def _snapshot_tree_cpu(value, seen=None):
    """Consistent copy-only CPU snapshot of live state_dict tensors (no hashing/CBOR/IO)."""
    import torch
    from .streaming import Deferred
    if seen is None:
        seen = {}
    if isinstance(value, Deferred):
        return _snapshot_tree_cpu(value.read(), seen)
    if isinstance(value, torch.Tensor):
        key = (value.device, value.data_ptr(), tuple(value.shape), tuple(value.stride()), value.dtype, int(value._version))
        if key in seen:
            return seen[key][1]
        copied = value.detach().to(device='cpu', copy=True).contiguous()
        # Keep source tensor alive until snapshot finishes so freed temporary
        # buffers from Deferred.read() can never collide on data_ptr reuse.
        seen[key] = (value, copied)
        return copied
    if isinstance(value, dict):
        return {k: _snapshot_tree_cpu(v, seen) for k, v in value.items()}
    if type(value) in (list, tuple):
        return type(value)(_snapshot_tree_cpu(v, seen) for v in value)
    if type(value) is set:
        return {_snapshot_tree_cpu(v, seen) for v in value}
    return value


class BoundedCheckpointSnapshot:
    """Consistent update-boundary CPU snapshot ready for background hashing & disk write."""
    __slots__ = ('context', 'state_trees', 'rng', 'steps', 'tokens', 'elapsed_ns', 'total_bytes')

    def __init__(self, *, context, state_trees, rng, steps, tokens, elapsed_ns, total_bytes):
        self.context = context
        self.state_trees = state_trees
        self.rng = rng
        self.steps = int(steps)
        self.tokens = int(tokens)
        self.elapsed_ns = int(elapsed_ns)
        self.total_bytes = int(total_bytes)


def capture_bounded_snapshot(bindings, *, context, steps=0, tokens=0, elapsed_ns=0, max_bytes=None):
    """Capture a copy-only CPU snapshot at an update boundary if it fits within ``max_bytes``.

    Returns ``None`` when total live state exceeds the bounded staging budget
    (e.g. p20 58 GiB > 2 GiB budget), so callers seamlessly fall back to tiered
    bounded streaming without ever allocating a full second copy.
    """
    import json
    import torch
    from .recipes import require_binding

    require_binding(bindings, context)
    budget = _staging_budget_bytes() if max_bytes is None else max(0, int(max_bytes))
    nonblocking = _nonblocking_write_enabled()
    if not nonblocking or budget <= 0:
        return None
    # Fast byte check on model + top-level tensors before copying anything.
    raw_trees = {}
    est = 0
    for name, obj in bindings.state_objects.items():
        if name == 'coordinator':
            # Large coordinator off-node banks stream via tiered path when > budget.
            coord = getattr(obj, 'coordinator', obj)
            runtimes = getattr(coord, 'runtimes', None)
            if runtimes:
                # Estimate off-node + master bytes without materializing them.
                est_coord = 0
                for rt in runtimes:
                    st = getattr(rt, 'state', None)
                    if st is not None:
                        for m in getattr(st, 'masters_up', {}).values():
                            est_coord += int(m.numel() * m.element_size())
                        for m in getattr(st, 'masters_dn', {}).values():
                            est_coord += int(m.numel() * m.element_size())
                        est_coord += int(getattr(rt, 'n_experts', 0)) * int(getattr(rt, 'inter', 0)) * int(getattr(rt, 'd_in', 0)) // 2
                est += est_coord
                if est > budget:
                    return None
        tree = getattr(obj, 'checkpoint_state', obj.state_dict)()
        est += _estimate_live_tree_bytes(tree)
        if est > budget:
            return None
        raw_trees[name] = tree

    seen = {}
    state_trees = {name: _snapshot_tree_cpu(tree, seen) for name, tree in raw_trees.items()}
    total_bytes = sum(int(copied.numel() * copied.element_size()) for _src, copied in seen.values())
    del seen
    if total_bytes > budget:
        return None
    rng = dict(cpu=snapshot_tree(torch.get_rng_state()))
    if bindings.device.startswith('cuda'):
        rng['cuda'] = snapshot_tree(torch.cuda.get_rng_state(bindings.device))
    print(
        'CHECKPOINT_WRITE_CONFIG '
        + json.dumps(
            dict(
                nonblocking_write=True,
                mode='bounded_snapshot',
                staging_budget_mib=budget >> 20,
                snapshot_bytes=total_bytes,
            ),
            sort_keys=True,
        ),
        flush=True,
    )
    return BoundedCheckpointSnapshot(
        context=context,
        state_trees=state_trees,
        rng=rng,
        steps=steps,
        tokens=tokens,
        elapsed_ns=elapsed_ns,
        total_bytes=total_bytes,
    )


def serialize_bounded_snapshot(
    snapshot: BoundedCheckpointSnapshot,
    *,
    directory,
    put_chunk=None,
    write_manifest=True,
):
    """Hash, CBOR-pack, and emit chunks for a BoundedCheckpointSnapshot (runs off training thread)."""
    import json
    import time
    from mesh.runtime.fleet_formats.spark_checkpoint import context_as_dict

    directory = Path(directory)
    if put_chunk is None:
        directory.mkdir(parents=True, exist_ok=True)
        def put(digest, raw):
            path = directory / digest
            if not path.exists():
                with open(path, 'wb') as fh:
                    fh.write(raw)
                    fh.flush()
    else:
        put = put_chunk

    state, cache = {}, {}
    _env_workers = os.environ.get('MESH_CKPT_HASH_WORKERS')
    if _env_workers is not None and _env_workers.strip():
        save_workers = max(1, int(_env_workers.strip()))
    else:
        save_workers = min(6, max(2, os.cpu_count() or 2))

    if save_workers <= 1:
        for name, tree in snapshot.state_trees.items():
            started = time.monotonic()
            state[name] = _tree(tree, put, cache, pool=None)
            print(json.dumps(dict(event='checkpoint_object_saved', name=name, seconds=time.monotonic() - started)), flush=True)
    else:
        with ThreadPoolExecutor(max_workers=save_workers, thread_name_prefix='ckpt-hash') as save_pool:
            for name, tree in snapshot.state_trees.items():
                started = time.monotonic()
                state[name] = _tree(tree, put, cache, pool=save_pool)
                print(json.dumps(dict(event='checkpoint_object_saved', name=name, seconds=time.monotonic() - started)), flush=True)

    manifest = F.pack(dict(
        format='spark-local-chunks-v1',
        context=context_as_dict(snapshot.context),
        state=state,
        rng=snapshot.rng,
        steps=snapshot.steps,
        tokens=snapshot.tokens,
        elapsed_ns=snapshot.elapsed_ns,
    ))
    if write_manifest:
        (directory / 'manifest.cbor').write_bytes(manifest)
    return CheckpointBundle(directory, manifest)


def _restore_workers(default_cap: int = 12) -> int:
    raw = os.environ.get('MESH_CKPT_RESTORE_WORKERS', '').strip()
    if raw:
        try:
            return max(1, int(raw))
        except ValueError:
            pass
    return min(default_cap, max(4, os.cpu_count() or 4))


class _HashOnlySize:
    """Zero-copy byte length carrier for streaming readback progress accounting."""
    __slots__ = ('_size',)

    def __init__(self, size: int) -> None:
        self._size = int(size)

    def __len__(self) -> int:
        return self._size


def _default_restore_capacity(default=64*1024*1024):
    """Size the private per-restore cache safely below MemFree to avoid swap pressure."""
    try:
        for line in Path('/proc/meminfo').read_text().splitlines():
            if line.startswith('MemFree:'):
                mem_free = int(line.split()[1]) * 1024
                # Leave >= 40 GiB completely free RAM on UMA hosts so kswapd stays idle
                # even when co-hosted with relays, etcd, trunk homes, and block servers.
                budget = mem_free - (40 << 30)
                if budget > default:
                    return min(budget, 4 << 30)
                break
    except OSError:
        pass
    return default


class RestoreReader:
    """Bounded immutable source snapshots, private to one restore attempt.

    A hit returns already authenticated bytes, never a decoded mutable tensor.
    Uncached reads still hash the file, including reads after preflight. Disk
    changes can therefore neither inject unchecked bytes nor mutate a hit.
    """
    def __init__(self, bundle, capacity=None, *, refcounts=None, heartbeat=None, heartbeat_interval_s=30.0,
                 bytes_total=0, progress_interval_s=30.0):
        self.bundle = bundle
        self.capacity = _default_restore_capacity() if capacity is None else capacity
        self.cache, self.bytes, self.lock = OrderedDict(), 0, Lock()
        self._refcounts = dict(refcounts) if refcounts is not None else None
        self._loading = False
        self._heartbeat = heartbeat if callable(heartbeat) else None
        self._heartbeat_interval_s = float(heartbeat_interval_s)
        self._bytes_total = int(bytes_total)
        self._bytes_done = 0
        self._phase = 'preflight'
        self._progress_interval_s = float(progress_interval_s)
        import time
        now = time.monotonic()
        self._started_s = now
        self._last_heartbeat = now
        self._last_progress = now
        self._prefetch_pool = None
        self._prefetch_workers = _restore_workers()

    @property
    def prefetch_pool(self):
        with self.lock:
            if self._prefetch_pool is None:
                self._prefetch_pool = ThreadPoolExecutor(
                    max_workers=self._prefetch_workers,
                    thread_name_prefix='ckpt-prefetch',
                )
            return self._prefetch_pool

    def close(self) -> None:
        with self.lock:
            pool = self._prefetch_pool
            self._prefetch_pool = None
        if pool is not None:
            pool.shutdown(wait=True)

    def set_phase(self, phase: str) -> None:
        with self.lock:
            self._phase = str(phase)

    def _maybe_progress(self, added_bytes: int = 0) -> None:
        import json, time
        now = time.monotonic()
        emit = None
        with self.lock:
            if added_bytes > 0:
                self._bytes_done += int(added_bytes)
            if self._progress_interval_s > 0 and (now - self._last_progress) >= self._progress_interval_s:
                self._last_progress = now
                elapsed = max(1e-6, now - self._started_s)
                done = self._bytes_done
                total = self._bytes_total
                rate_mib_s = (done / float(1 << 20)) / elapsed
                pct = round(100.0 * done / total, 2) if total > 0 else 0.0
                emit = dict(
                    event='checkpoint_restore_progress',
                    phase=self._phase,
                    bytes_done=done,
                    bytes_total=total,
                    pct=pct,
                    rate_mib_s=round(rate_mib_s, 2),
                    elapsed_s=round(elapsed, 1),
                )
        if emit is not None:
            print(json.dumps(emit, sort_keys=True), flush=True)

    def _maybe_heartbeat(self):
        if self._heartbeat is None:
            return
        import time
        now = time.monotonic()
        with self.lock:
            if now - self._last_heartbeat < self._heartbeat_interval_s:
                return
            self._last_heartbeat = now
        self._heartbeat()

    def begin_load(self):
        import time
        with self.lock:
            self._loading = True
            self._bytes_done = 0
            now = time.monotonic()
            self._started_s = now
            self._last_progress = now

    def prime(self, digests):
        """Stage a bounded subset before ordinary per-reference preflight."""
        values = self.bundle.read_small_chunks(digests)
        F.require(type(values) is dict and values.keys() <= set(digests),
                  'checkpoint batch includes an undeclared chunk', D.REFUSED_BINDING)
        for digest, raw in values.items():
            F.require(type(raw) is bytes and hashlib.sha256(raw).hexdigest() == digest,
                      'checkpoint chunk digest differs', D.REFUSED_DIGEST)
            self._retain(digest, raw)

    def get(self, digest):
        self._maybe_heartbeat()
        hit = None
        with self.lock:
            if digest in self.cache:
                raw = self.cache[digest]
                if self._loading and self._refcounts is not None:
                    rem = self._refcounts.get(digest, 1) - 1
                    self._refcounts[digest] = rem
                    if rem <= 0:
                        self.cache.pop(digest, None)
                        self.bytes -= len(raw)
                        hit = raw
                if hit is None:
                    self.cache.move_to_end(digest)
                    hit = raw
        if hit is not None:
            self._maybe_progress(len(hit))
            return hit
        raw = self.bundle.get(digest)
        self._maybe_progress(len(raw))
        with self.lock:
            if self._loading and self._refcounts is not None:
                rem = self._refcounts.get(digest, 1) - 1
                self._refcounts[digest] = rem
                if rem <= 0:
                    return raw
        self._retain(digest, raw)
        return raw

    def _evict_one(self):
        if self._refcounts is not None:
            for k in self.cache:
                if self._refcounts.get(k, 1) <= 1:
                    old = self.cache.pop(k)
                    self.bytes -= len(old)
                    return
        _, previous = self.cache.popitem(last=False)
        self.bytes -= len(previous)

    def _retain(self, digest, raw):
        with self.lock:
            if digest not in self.cache and len(raw) <= self.capacity:
                while self.cache and self.bytes+len(raw) > self.capacity:
                    self._evict_one()
                self.cache[digest] = raw
                self.bytes += len(raw)


def _pack_chunk_hash(cpu_part, dtype_name):
    spec = F.TensorSpec('chunk', dtype_name, tuple(cpu_part.shape), ('element',))
    raw = F.pack(capture_tensor(cpu_part, source_spec=spec, expected_spec=spec))
    return hashlib.sha256(raw).hexdigest(), raw


def _hash_chunk_only(cpu_part, dtype_name):
    """Stream canonical TensorBytes CBOR prefix + raw tensor memoryview into SHA-256 without copying."""
    import sys
    import torch
    F.require(sys.byteorder == 'little', 'Spark exact transfer requires LE host')
    F.require(dtype_name in F.ITEMSIZE, 'unsupported exact tensor dtype')
    flat = cpu_part.detach().cpu().contiguous().reshape(-1)
    n_elems = int(flat.numel())
    nbytes = n_elems * F.ITEMSIZE[dtype_name]
    view = flat.view(torch.uint16) if flat.dtype == torch.bfloat16 else flat.view(torch.uint8)
    prefix = (
        _cbor._head(4, 4)
        + _cbor.encode('tensor')
        + _cbor.encode(dtype_name)
        + _cbor.encode([n_elems])
        + _cbor._head(2, nbytes)
    )
    h = hashlib.sha256(prefix)
    if nbytes:
        h.update(memoryview(view.numpy()).cast('B'))
    return h.hexdigest(), len(prefix) + nbytes


class _ChunkPipeline:
    """Bounded-RAM FIFO pipeline for parallel chunk packing & SHA-256 hashing.

    Calls ``put(digest, raw)`` on the caller thread in exact deterministic
    traversal order while worker threads execute ``_pack_chunk_hash`` concurrently.
    Peak in-flight tensor bytes are capped at ``max_bytes`` (default 128 MiB).
    """

    def __init__(self, pool, put, *, max_items: int = 8, max_bytes: int = 128 << 20):
        from collections import deque
        self._pool = pool
        self._put = put
        self._hash_only = bool(getattr(put, '_s45_hash_only', False))
        self._max_items = max(1, int(max_items))
        self._max_bytes = max(1, int(max_bytes))
        self._pending = deque()
        self._in_flight_bytes = 0
        self._nodes = []

    def submit(self, cpu_part, dtype_name, slot_list, idx, nbytes):
        while self._pending and (
            len(self._pending) >= self._max_items
            or (self._in_flight_bytes + nbytes > self._max_bytes)
        ):
            self._drain_one()
        fn = _hash_chunk_only if self._hash_only else _pack_chunk_hash
        fut = self._pool.submit(fn, cpu_part, dtype_name)
        self._pending.append((fut, slot_list, idx, nbytes))
        self._in_flight_bytes += nbytes

    def register_node(self, node, dtype_name, shape, slot_list):
        self._nodes.append((node, dtype_name, shape, slot_list))

    def _drain_one(self):
        fut, slot_list, idx, nbytes = self._pending.popleft()
        self._in_flight_bytes = max(0, self._in_flight_bytes - nbytes)
        digest, payload = fut.result()
        self._put(digest, _HashOnlySize(payload) if self._hash_only else payload)
        slot_list[idx] = digest

    def finish(self):
        try:
            while self._pending:
                self._drain_one()
        except BaseException:
            while self._pending:
                fut, _, _, _ = self._pending.popleft()
                fut.cancel()
            raise
        for node, dtype_name, shape, slot_list in self._nodes:
            node[REF] = (dtype_name, shape, tuple(slot_list))


class _DeferredPipeline:
    """The chunk pipeline of a capture whose packing and hashing go on after the capturing thread.

    The capturing (training) thread only COPIES each chunk out of the live tensor and hands it to the
    pool; it waits only while more than ``max_bytes`` of copies are in flight. A thread of this object
    takes the results in traversal order, hands each packed chunk to ``put`` (the writer's bounded queue)
    and fills the digest slots; ``close()`` waits for it and completes the tree nodes. An error of any
    chunk is raised by ``close()``.
    """

    copies_cpu_parts = True

    def __init__(self, pool, put, *, max_bytes: int):
        import threading
        self._pool = pool
        self._put = put
        self._max_bytes = max(1, int(max_bytes))
        self._cond = threading.Condition()
        self._pending = deque()
        self._in_flight_bytes = 0
        self._nodes = []
        self._done = False
        self._error = None
        self.peak_in_flight_bytes = 0
        self.waited_s = 0.0
        self.chunks = 0
        self._thread = threading.Thread(target=self._drain, name='ckpt-deferred-hash', daemon=True)
        self._thread.start()

    def submit(self, cpu_part, dtype_name, slot_list, idx, nbytes):
        import time as _time
        with self._cond:
            started = None
            while self._error is None and self._in_flight_bytes > 0 and self._in_flight_bytes + nbytes > self._max_bytes:
                if started is None:
                    started = _time.monotonic()
                self._cond.wait(timeout=0.5)
            if started is not None:
                self.waited_s += _time.monotonic() - started
            if self._error is not None:
                raise self._error
            fut = self._pool.submit(_pack_chunk_hash, cpu_part, dtype_name)
            self._pending.append((fut, slot_list, idx, nbytes))
            self._in_flight_bytes += nbytes
            self.peak_in_flight_bytes = max(self.peak_in_flight_bytes, self._in_flight_bytes)
            self.chunks += 1
            self._cond.notify_all()

    def register_node(self, node, dtype_name, shape, slot_list):
        self._nodes.append((node, dtype_name, shape, slot_list))

    def _drain(self):
        while True:
            with self._cond:
                while not self._pending and not self._done:
                    self._cond.wait(timeout=0.5)
                if not self._pending:
                    return
                fut, slot_list, idx, nbytes = self._pending.popleft()
            try:
                digest, payload = fut.result()
                self._put(digest, payload)
                slot_list[idx] = digest
            except BaseException as exc:  # noqa: BLE001 - raised by close() on the completing thread
                with self._cond:
                    self._error = self._error or exc
                    while self._pending:
                        self._pending.popleft()[0].cancel()
                    self._in_flight_bytes = 0
                    self._cond.notify_all()
                return
            finally:
                del fut
            with self._cond:
                self._in_flight_bytes = max(0, self._in_flight_bytes - nbytes)
                self._cond.notify_all()

    def close(self):
        with self._cond:
            self._done = True
            self._cond.notify_all()
        self._thread.join()
        if self._error is not None:
            raise self._error
        for node, dtype_name, shape, slot_list in self._nodes:
            node[REF] = (dtype_name, shape, tuple(slot_list))


class PendingBundle:
    """A capture whose chunks are still being packed and hashed (learner-local ``ckpt_deferred_hash_mib``).

    ``resolve()`` waits for them, builds the manifest and returns the CheckpointBundle (once; an error of
    the background work is raised there). ``manifest`` and ``digest`` resolve first, so a caller that knows
    nothing of this object is held as before."""

    def __init__(self, directory, complete):
        self.directory = Path(directory)
        self._complete = complete
        self._lock = Lock()
        self._bundle = None
        self._error = None

    def resolve(self):
        with self._lock:
            if self._error is not None:
                raise self._error
            if self._bundle is None:
                try:
                    self._bundle = self._complete()
                except BaseException as exc:  # noqa: BLE001
                    self._error = exc
                    raise
                finally:
                    self._complete = None
            return self._bundle

    @property
    def manifest(self):
        return self.resolve().manifest

    @property
    def digest(self):
        return self.resolve().digest


def _tree(value, put, cache=None, *, pool=None, _pipeline=None):
    import torch
    from .streaming import Deferred
    own_pipeline = False
    if pool is not None and _pipeline is None:
        _pipeline = _ChunkPipeline(pool, put)
        own_pipeline = True
    try:
        out = _tree_walk(value, put, cache, _pipeline)
        if own_pipeline:
            _pipeline.finish()
        return out
    except BaseException:
        if own_pipeline:
            while _pipeline._pending:
                fut, _, _, _ = _pipeline._pending.popleft()
                fut.cancel()
        raise


def _tree_walk(value, put, cache, pipeline):
    import torch
    from .streaming import Deferred
    if isinstance(value, Deferred):
        return _tree_walk(value.read(), put, cache, pipeline)
    if isinstance(value, torch.Tensor):
        key = None
        if cache is not None and value.is_cuda:
            key = (value.device, value.data_ptr(), tuple(value.shape), tuple(value.stride()), value.dtype, value._version)
            if key in cache: return cache[key][1]
        flat = value.detach().contiguous().reshape(-1)
        per_chunk = max(1, CHUNK//value.element_size())
        dtype_name = str(value.dtype).removeprefix('torch.')
        shape = tuple(value.shape)
        if pipeline is not None and flat.numel() > 0:
            n_chunks = (flat.numel() + per_chunk - 1) // per_chunk
            slot_list = [None] * n_chunks
            node = {REF: None}
            pipeline.register_node(node, dtype_name, shape, slot_list)
            for idx, start in enumerate(range(0, flat.numel(), per_chunk)):
                part = flat[start:start+per_chunk]
                if part.is_cuda:
                    cpu_part = part.to(device='cpu', copy=True)
                elif getattr(pipeline, 'copies_cpu_parts', False):
                    cpu_part = part.clone()     # hashed after the capturing thread has gone on: its own copy
                else:
                    cpu_part = part
                nbytes = int(part.numel() * value.element_size())
                pipeline.submit(cpu_part, dtype_name, slot_list, idx, nbytes)
            if key is not None:
                cache[key] = (value, node)
            return node
        chunks = []
        for start in range(0, flat.numel(), per_chunk):
            part = flat[start:start+per_chunk]
            spec = F.TensorSpec('chunk', dtype_name, tuple(part.shape), ('element',))
            raw = F.pack(capture_tensor(part, source_spec=spec, expected_spec=spec))
            digest = hashlib.sha256(raw).hexdigest()
            put(digest, raw)
            chunks.append(digest)
        result = {REF: (dtype_name, shape, tuple(chunks))}
        if key is not None:
            cache[key] = (value, result)  # keep storage alive against pointer reuse
        return result
    if isinstance(value, dict):
        F.require(REF not in value, 'reserved checkpoint marker collision')
        return {k: _tree_walk(v, put, cache, pipeline) for k, v in value.items()}
    if type(value) in (list, tuple): return type(value)(_tree_walk(v, put, cache, pipeline) for v in value)
    if type(value) is set: return {_tree_walk(v, put, cache, pipeline) for v in value}
    return value


def _copy_chunk_into(dst_flat, offset, part, dtype):
    import torch
    F.require(type(part) is F.TensorBytes and part.dtype == dtype and len(part.shape) == 1
              and offset + part.shape[0] <= dst_flat.numel(), 'checkpoint chunk layout differs')
    if part.shape[0]:
        if _fast_restore_enabled():
            with warnings.catch_warnings():
                warnings.simplefilter('ignore', UserWarning)
                view = torch.frombuffer(memoryview(part.data), dtype=dst_flat.dtype)
        else:
            view = torch.frombuffer(bytearray(part.data), dtype=dst_flat.dtype)
        dst_flat[offset:offset + part.shape[0]].copy_(view)
    return offset + part.shape[0]


def _decode_ref(value, bundle, *, prefetched=None):
    import torch
    dtype, shape, hashes = value[REF]
    result = torch.empty(shape, dtype=getattr(torch, dtype))
    flat = result.reshape(-1)
    offset = 0
    if prefetched is not None:
        for digest in hashes:
            fut = prefetched.pop(digest, None)
            raw = fut.result() if fut is not None else bundle.get(digest)
            offset = _copy_chunk_into(flat, offset, F.unpack(raw), dtype)
    elif isinstance(bundle, RestoreReader) and len(hashes) > 1:
        if _fast_restore_enabled():
            prefetch = bundle.prefetch_pool
            window = min(max(4, bundle._prefetch_workers * 2), 16, len(hashes))
            in_flight = deque()
            next_idx = 0
            try:
                while next_idx < window:
                    in_flight.append(prefetch.submit(bundle.get, hashes[next_idx]))
                    next_idx += 1
                while in_flight:
                    raw = in_flight.popleft().result()
                    if next_idx < len(hashes):
                        in_flight.append(prefetch.submit(bundle.get, hashes[next_idx]))
                        next_idx += 1
                    offset = _copy_chunk_into(flat, offset, F.unpack(raw), dtype)
            except BaseException:
                while in_flight:
                    in_flight.popleft().cancel()
                raise
        else:
            with ThreadPoolExecutor(max_workers=2) as prefetch:
                next_fut = prefetch.submit(bundle.get, hashes[0])
                for idx in range(len(hashes)):
                    raw = next_fut.result()
                    if idx + 1 < len(hashes):
                        next_fut = prefetch.submit(bundle.get, hashes[idx + 1])
                    offset = _copy_chunk_into(flat, offset, F.unpack(raw), dtype)
    else:
        for digest in hashes:
            offset = _copy_chunk_into(flat, offset, F.unpack(bundle.get(digest)), dtype)
    F.require(offset == math.prod(shape), 'checkpoint tensor length differs')
    return result


def _decode(value, bundle):
    if type(value) is dict and set(value) == {REF}:
        return _decode_ref(value, bundle)
    if type(value) is dict:
        if isinstance(bundle, RestoreReader) and _fast_restore_enabled() and len(value) > 1:
            items = list(value.items())
            ref_indices = [
                i for i, (_k, v) in enumerate(items)
                if type(v) is dict and set(v) == {REF} and len(v[REF][2]) == 1
            ]
            if len(ref_indices) > 1:
                prefetch = bundle.prefetch_pool
                window = min(max(4, bundle._prefetch_workers * 2), 16)
                in_flight = deque()
                next_pos = 0
                out = {}
                try:
                    def _fill():
                        nonlocal next_pos
                        while len(in_flight) < window and next_pos < len(ref_indices):
                            idx = ref_indices[next_pos]
                            d = items[idx][1][REF][2][0]
                            in_flight.append((idx, d, prefetch.submit(bundle.get, d)))
                            next_pos += 1
                    _fill()
                    ref_set = set(ref_indices)
                    for i, (k, v) in enumerate(items):
                        if i in ref_set:
                            idx, d, fut = in_flight.popleft()
                            _fill()
                            out[k] = _decode_ref(v, bundle, prefetched={d: fut})
                        else:
                            out[k] = _decode(v, bundle)
                    return out
                except BaseException:
                    while in_flight:
                        in_flight.popleft()[2].cancel()
                    raise
        return {k: _decode(v, bundle) for k, v in value.items()}
    if type(value) in (list, tuple): return type(value)(_decode(v, bundle) for v in value)
    if type(value) is set: return {_decode(v, bundle) for v in value}
    return value


def _validate_local_chunk_presence(value, directory):
    """Fast O(N) local disk existence check for all unique chunk digests before load starts."""
    needed = set()
    def _collect(v):
        if type(v) is dict and set(v) == {REF}:
            needed.update(v[REF][2])
        elif type(v) is dict:
            for item in v.values():
                _collect(item)
        elif type(v) in (tuple, list, set):
            for item in v:
                _collect(item)
    _collect(value)
    if not needed:
        return
    try:
        present = {entry.name for entry in os.scandir(directory) if entry.is_file()}
    except OSError as exc:
        F.require(False, f'checkpoint directory unreadable: {exc}', D.REFUSED_DIGEST)
    missing = needed - present
    F.require(not missing, f'checkpoint chunks missing on local disk ({len(missing)})', D.REFUSED_DIGEST)


def _validate_structure(value):
    if type(value) is dict and set(value) == {REF}:
        dtype, shape, chunks = value[REF]
        F.require(type(dtype) is str and dtype in F.ITEMSIZE and type(shape) is tuple
                  and all(type(n) is int and n >= 0 for n in shape)
                  and type(chunks) is tuple
                  and all(type(d) is str and len(d) == 64 and all(c in '0123456789abcdef' for c in d) for d in chunks),
                  'checkpoint tensor shape differs')
    elif type(value) is dict:
        for item in value.values(): _validate_structure(item)
    elif type(value) in (tuple, list, set):
        for item in value: _validate_structure(item)


def _validate(value, bundle, metadata=None):
    if metadata is None:
        # Deduplicate SOURCE chunks, while still validating every reference's
        # dtype and length below. Payload memory is bounded by the reader and
        # at most four active decoders, not by the size of the checkpoint.
        def hashes(v):
            if type(v) is dict and set(v) == {REF}:
                yield from v[REF][2]
            elif type(v) is dict:
                for item in v.values(): yield from hashes(item)
            elif type(v) in (tuple, list, set):
                for item in v: yield from hashes(item)
        def inspect(digest):
            part = F.unpack(bundle.get(digest))
            F.require(type(part) is F.TensorBytes and len(part.shape) == 1, 'checkpoint chunk schema differs')
            return digest, (part.dtype, part.shape[0])
        val_workers = min(8, max(2, os.cpu_count() or 2)) if _fast_restore_enabled() else 4
        with ThreadPoolExecutor(max_workers=val_workers, thread_name_prefix='ckpt-val') as pool:
            digests = tuple(dict.fromkeys(hashes(value)))
            if getattr(getattr(bundle, 'bundle', None), 'read_small_chunks', None) is None:
                metadata = dict(pool.map(inspect, digests))
            else:
                metadata = {}
                for start in range(0, len(digests), 32):
                    group = digests[start:start+32]
                    bundle.prime(group)
                    metadata.update(pool.map(inspect, group))
    validate_chunk_inventory(value, metadata)


def save(bindings, *, context, directory, steps=0, tokens=0, elapsed_ns=0, put_chunk=None, write_manifest=True, prev_directory=None,
         chunk_linker=None):
    import torch
    from .recipes import require_binding
    require_binding(bindings, context)
    directory = Path(directory)
    if put_chunk is None:
        directory.mkdir(parents=True, exist_ok=False)
        prev_chunks = {}
        inc_hardlink = os.environ.get('MESH_CKPT_INCREMENTAL_HARDLINK', '0').strip().lower() not in ('0', 'false', 'no', 'off', '')
        if inc_hardlink and prev_directory is not None and Path(prev_directory).is_dir():
            try:
                with os.scandir(prev_directory) as it:
                    for entry in it:
                        if len(entry.name) == 64 and entry.is_file(follow_symlinks=False):
                            prev_chunks[entry.name] = Path(entry.path)
            except OSError:
                prev_chunks = {}
        def put(digest, raw):
            import os as _os
            path = directory / digest
            if not path.exists():
                prev_p = prev_chunks.get(digest)
                if prev_p is not None:
                    try:
                        if prev_p.stat().st_size == len(raw):
                            _os.link(prev_p, path)
                            return
                    except OSError:
                        pass
                with open(path, 'wb') as fh:
                    fh.write(raw)
                    fh.flush()
                    if len(raw) >= 65536 and hasattr(_os, 'posix_fadvise') and hasattr(_os, 'POSIX_FADV_DONTNEED'):
                        try:
                            _os.posix_fadvise(fh.fileno(), 0, 0, _os.POSIX_FADV_DONTNEED)
                        except OSError:
                            pass
    else:
        put = put_chunk
    import json, os as _os, time
    state, cache = {}, {}
    _env_workers = _os.environ.get('MESH_CKPT_HASH_WORKERS')
    if _env_workers is not None and _env_workers.strip():
        save_workers = max(1, int(_env_workers.strip()))
    else:
        save_workers = min(6, max(2, _os.cpu_count() or 2))
    print(
        'CHECKPOINT_WRITE_CONFIG '
        + json.dumps(
            dict(
                nonblocking_write=_nonblocking_write_enabled(),
                mode='tiered_streamed',
                hash_workers=save_workers,
                staging_budget_mib=_staging_budget_bytes() >> 20,
            ),
            sort_keys=True,
        ),
        flush=True,
    )
    link_banks = _link_unchanged_banks_enabled()
    reuse_banks = _reuse_verified_banks_enabled() or link_banks
    _coord_obj = bindings.state_objects.get('coordinator')
    reference = getattr(_coord_obj, '_bank_reference', None) if reuse_banks else None
    # Learner-local ckpt_link_unchanged_banks: every N-th capture that could reuse a bank derives
    # all of them instead and compares (see _audit_reused below).  A difference ends the reuse for
    # this process: the identity the reuse rests on was wrong once.
    audit = False
    if link_banks and getattr(_coord_obj, '_bank_reuse_refused', None) is not None:
        reference = None
    elif link_banks and reference is not None:
        _since = int(getattr(_coord_obj, '_bank_reuse_captures', 0)) + 1
        audit = _since >= _reuse_audit_every()
        _coord_obj._bank_reuse_captures = 0 if audit else _since

    def _save_all(pool):
        """One pass over the state objects in their fixed order.

        With the learner-local reuse option and a reference from the last authenticated checkpoint,
        the bank objects are hashed first.  A runtime whose bank tree and fingerprint both equal the
        reference has, by construction, the same off-node rows and bindings as the reference, so the
        coordinator's second encoding of it is taken from the reference (its chunks are read back
        from the local checkpoint and checked) instead of being unpacked, copied and repacked again.
        """
        early, reused, audited = {}, [], []
        coord = bindings.state_objects.get('coordinator')
        if reference is not None and callable(getattr(coord, 'bank_fingerprint', None)):
            for key, subtree in reference.offnode.items():
                name = 'bank_' + str(key)
                obj = bindings.state_objects.get(name)
                if obj is None or reference.banks.get(key) is None or reference.fingerprints.get(key) is None:
                    continue
                started = time.monotonic()
                early[name] = (_tree(getattr(obj, 'checkpoint_state', obj.state_dict)(), put, cache, pool=pool),
                               started, time.monotonic())
                try:
                    unchanged = (F.pack(early[name][0]) == F.pack(reference.banks[key])
                                 and coord.bank_fingerprint(int(key)) == reference.fingerprints[key])
                except Exception as exc:
                    print(f'CHECKPOINT_BANK_REUSE_UNAVAILABLE key={key} error={type(exc).__name__}: {exc}', flush=True)
                    unchanged = False
                if unchanged and audit:
                    audited.append(key)
                elif unchanged and link_banks and chunk_linker is not None:
                    if _link_reference_chunks(subtree, reference.directories, chunk_linker):
                        reused.append(key)
                elif unchanged and _reemit_reference_chunks(subtree, reference.directories, put, pool):
                    reused.append(key)
        for name, obj in bindings.state_objects.items():
            started = time.monotonic()
            if name in early:
                state[name], started, ended = early[name]
            elif name == 'coordinator' and reused:
                tree = _tree(obj.checkpoint_state(skip_banks=reused), put, cache, pool=pool,
                             _pipeline=deferred_pipeline[0] if deferred_pipeline else None)
                derived = tree.get('offnode_code_banks') or {}
                order = list(reference.offnode) + [k for k in derived if k not in reference.offnode]
                state[name] = dict(tree, offnode_code_banks={
                    k: (reference.offnode[k] if k in reused else derived[k]) for k in order if k in reused or k in derived})
                ended = time.monotonic()
            else:
                state[name] = _tree(getattr(obj, 'checkpoint_state', obj.state_dict)(), put, cache, pool=pool,
                                    _pipeline=deferred_pipeline[0] if deferred_pipeline else None)
                ended = time.monotonic()
            print(json.dumps(dict(event='checkpoint_object_saved', name=name, seconds=ended-started,
                                  **(dict(deferred_hash=True) if deferred_pipeline and name not in early else {}))), flush=True)
        return reused, audited

    def _after_all(reused, audited):
        if audited:
            _audit_reused(audited)
        if reuse_banks:
            total = len(reference.offnode) if reference is not None else None
            print('CHECKPOINT_CAPTURE_BANKS ' + json.dumps(dict(
                reused_from_reference=len(reused),
                derived_again=(total - len(reused)) if total is not None else None,
                **(dict(linked_not_read=bool(chunk_linker is not None), audit=bool(audit),
                        audited_equal=len(audited) - len(audit_differs)) if link_banks else {})),
                sort_keys=True), flush=True)

    audit_differs = []

    def _audit_reused(keys):
        """Full derivation against the reference, for the banks a capture would have reused.

        ``state['coordinator']`` was derived from the resident state just now.  Each bank in ``keys``
        passed the reuse test (same resident hash tree, same fingerprint), so its derived subtree
        must be the reference's, chunk for chunk.  If it is not, the checkpoint being written is the
        derived (right) one, the difference is reported as a checkpoint alert, and this process
        never reuses a bank again.
        """
        derived = state['coordinator'].get('offnode_code_banks') or {}
        for key in keys:
            if key not in derived or F.pack(derived[key]) != F.pack(reference.offnode[key]):
                audit_differs.append(key)
        if audit_differs:
            _coord_obj._bank_reuse_refused = 'reuse_audit_differs'
            print('LEGACY_TRUNK_CHECKPOINT_ALERT ' + json.dumps(dict(
                reason='checkpoint_reuse_audit_differs', step=int(steps), banks=sorted(str(k) for k in audit_differs),
                effect='this checkpoint is fully derived; bank reuse is off for the rest of this process; '
                       'checkpoints since the last audit may not restore'), sort_keys=True), flush=True)

    deferred_pipeline = []
    deferred_budget = _deferred_hash_budget_bytes() if (put_chunk is not None and not write_manifest) else 0
    if deferred_budget > 0:
        # Learner-local ckpt_deferred_hash_mib: the capturing thread copies; packing, hashing, the manifest
        # and the bank reference follow on other threads (PendingBundle). The banks that are hashed to decide
        # their reuse are hashed here as before (the decision needs their digests).
        save_pool = ThreadPoolExecutor(max_workers=max(1, save_workers), thread_name_prefix='ckpt-hash')
        try:
            deferred_pipeline.append(_DeferredPipeline(save_pool, put, max_bytes=deferred_budget))
            copy_started = time.monotonic()
            done = _save_all(save_pool)
            rng = dict(cpu=snapshot_tree(torch.get_rng_state()))
            if bindings.device.startswith('cuda'): rng['cuda'] = snapshot_tree(torch.cuda.get_rng_state(bindings.device))
            copied_s = time.monotonic() - copy_started
        except BaseException:
            try:
                if deferred_pipeline:
                    deferred_pipeline[0].close()
            except BaseException:  # noqa: BLE001 - the first error is the one raised
                pass
            save_pool.shutdown(wait=False)
            raise

        def _complete():
            from mesh.runtime.fleet_formats.spark_checkpoint import context_as_dict
            pipeline = deferred_pipeline[0]
            try:
                hash_started = time.monotonic()
                pipeline.close()
                _after_all(*done)
                if reuse_banks:
                    establish_bank_reference(bindings, state, directory, previous=reference)
                cache.clear()
                manifest = F.pack(dict(format='spark-local-chunks-v1', context=context_as_dict(context), state=state,
                                       rng=rng, steps=steps, tokens=tokens, elapsed_ns=elapsed_ns))
                print('CHECKPOINT_DEFERRED_HASH ' + json.dumps(dict(
                    step=int(steps), capture_thread_s=round(copied_s, 3), waited_for_budget_s=round(pipeline.waited_s, 3),
                    background_s=round(time.monotonic() - hash_started, 3), chunks=int(pipeline.chunks),
                    peak_in_flight_bytes=int(pipeline.peak_in_flight_bytes), budget_bytes=int(deferred_budget)),
                    sort_keys=True), flush=True)
                return CheckpointBundle(directory, manifest)
            finally:
                save_pool.shutdown(wait=False)
        return PendingBundle(directory, _complete)
    if save_workers <= 1:
        _after_all(*_save_all(None))
    else:
        with ThreadPoolExecutor(max_workers=save_workers, thread_name_prefix='ckpt-hash') as save_pool:
            _after_all(*_save_all(save_pool))
    if reuse_banks:
        establish_bank_reference(bindings, state, directory, previous=reference)
    del cache
    rng = dict(cpu=snapshot_tree(torch.get_rng_state()))
    if bindings.device.startswith('cuda'): rng['cuda'] = snapshot_tree(torch.cuda.get_rng_state(bindings.device))
    from mesh.runtime.fleet_formats.spark_checkpoint import context_as_dict
    manifest = F.pack(dict(format='spark-local-chunks-v1', context=context_as_dict(context), state=state,
                           rng=rng, steps=steps, tokens=tokens, elapsed_ns=elapsed_ns))
    if write_manifest:
        (directory/'manifest.cbor').write_bytes(manifest)
    return CheckpointBundle(directory, manifest)


def preflight_rng(rng, device):
    import torch
    expected = {'cpu', 'cuda'} if device.startswith('cuda') else {'cpu'}
    F.require(type(rng) is dict and set(rng) == expected, 'checkpoint RNG inventory differs')
    for name, value in rng.items():
        F.require(type(value) is F.TensorBytes and value.dtype == 'uint8' and len(value.shape) == 1,
                  'checkpoint RNG layout differs')
        generator = torch.Generator(device=device if name == 'cuda' else 'cpu')
        generator.set_state(materialize_tree(value))
        F.require(snapshot_tree(generator.get_state()) == value, 'independent RNG preflight differs')


def _estimate_state_bytes(value) -> int:
    """Compute exact expected tensor byte count from manifest REF entries without fetching chunks."""
    if type(value) is dict and set(value) == {REF}:
        dtype, shape, _chunks = value[REF]
        itemsize = F.ITEMSIZE.get(dtype, 0)
        return math.prod(shape) * itemsize if itemsize else 0
    if type(value) is dict:
        return sum(_estimate_state_bytes(v) for v in value.values())
    if type(value) in (tuple, list, set):
        return sum(_estimate_state_bytes(v) for v in value)
    return 0


def restore(backend, bundle, authority, *, progress_interval_s=30.0):
    import torch
    import json, time
    started = time.monotonic()
    restore_started = started
    def phase(name):
        nonlocal started
        now = time.monotonic()
        print(json.dumps(dict(event='checkpoint_restore_phase', phase=name, seconds=now-started)), flush=True)
        started = now
    F.require(bundle.digest == authority.digest, 'checkpoint root differs from authority', D.REFUSED_DIGEST)
    row = F.unpack(bundle.manifest)
    F.require(set(row) == {'format', 'context', 'state', 'rng', 'steps', 'tokens', 'elapsed_ns'}
              and row['format'] == 'spark-local-chunks-v1', 'checkpoint root inventory differs')
    from .recipes import context_record
    F.require(context_record(row['context']) == asdict(backend.context), 'checkpoint lineage/recipe differs', D.WRONG_RUN)
    F.require(set(row['state']) == set(backend.bindings.state_objects), 'checkpoint object inventory differs')
    F.require(all(type(row[k]) is int and row[k] >= 0 for k in ('steps', 'tokens', 'elapsed_ns')), 'checkpoint counters differ')
    expected_rng = {'cpu', 'cuda'} if backend.bindings.device.startswith('cuda') else {'cpu'}
    F.require(set(row['rng']) == expected_rng, 'checkpoint RNG inventory differs')
    preflight_rng(row['rng'], backend.bindings.device)
    refcounts = {}
    def _count_refs(v):
        if type(v) is dict and set(v) == {REF}:
            for h in v[REF][2]:
                refcounts[h] = refcounts.get(h, 0) + 1
        elif type(v) is dict:
            for item in v.values(): _count_refs(item)
        elif type(v) in (tuple, list, set):
            for item in v: _count_refs(item)
    _count_refs(row['state'])
    bytes_total = _estimate_state_bytes(row['state'])
    fast_restore = _fast_restore_enabled()
    # Learner-local join options (off by default: the source is then the bundle itself).
    from . import join_diet as _join_diet
    source = _join_diet.source_for(bundle, row['state'], tree=_tree, decode=_decode,
                                   heartbeat=getattr(backend, 'permission', None))
    reader = RestoreReader(
        source,
        refcounts=refcounts,
        heartbeat=getattr(backend, 'permission', None),
        bytes_total=bytes_total,
        progress_interval_s=progress_interval_s,
    )
    print(
        'CHECKPOINT_RESTORE_CONFIG '
        + json.dumps(
            dict(
                fast_restore=fast_restore,
                local_disk=(bundle.directory is not None),
                prefetch_workers=reader._prefetch_workers,
                bytes_total=bytes_total,
            ),
            sort_keys=True,
        ),
        flush=True,
    )
    print(json.dumps(dict(
        event='checkpoint_restore_progress',
        phase='preflight',
        bytes_done=0,
        bytes_total=bytes_total,
        pct=0.0,
        rate_mib_s=0.0,
        elapsed_s=0.0,
    ), sort_keys=True), flush=True)
    # Single-pass verified local restore (MESH_CKPT_FAST_RESTORE=1, default ON):
    # verify manifest structure and chunk file presence in O(N) before loading,
    # then verify every chunk's SHA-256 + dtype + shape on the single read pass
    # during _decode, followed by resident readback verification. When the kill
    # switch is OFF, local bundles run the legacy two-pass _validate preflight.
    try:
        if bundle.directory is None:
            _validate_structure(row['state'])
        elif fast_restore:
            _validate_structure(row['state'])
            _validate_local_chunk_presence(row['state'], bundle.directory)
        else:
            _validate(row['state'], reader)
        phase('preflight')
        F.require(set(row['state']['model']) == set(backend.specs), 'checkpoint model inventory differs')
        for name, spec in backend.specs.items():
            value = row['state']['model'][name]
            F.require(set(value) == {REF} and value[REF][:2] == (spec.dtype, spec.shape), 'checkpoint model spec differs')
        backend._model_state_layout_only()
        backend._restore_started = True
        reader.begin_load()
        load_skipped = []
        for name in backend.bindings.restore_order:
            reader.set_phase('load:' + name)
            obj = backend.bindings.state_objects[name]
            if (_reuse_verified_banks_enabled() and name.startswith('bank_')
                    and _resident_tree_equals(obj, row['state'][name])):
                # The coordinator's load already put exactly these bytes in place: their hash tree is
                # the manifest's, so there is nothing to fetch or read for this object.
                load_skipped.append(name)
                phase('load:'+name)
                continue
            if hasattr(obj, 'load_checkpoint_state'):
                obj.load_checkpoint_state(row['state'][name], reader)
            else:
                obj.load_state_dict(_decode(row['state'][name], reader))
            phase('load:'+name)
        load_bytes_done = reader._bytes_done
        if _reuse_verified_banks_enabled():
            print('CHECKPOINT_LOAD_BANKS ' + json.dumps(dict(
                already_resident_not_fetched=len(load_skipped),
                loaded=sum(1 for n in backend.bindings.restore_order if n.startswith('bank_')) - len(load_skipped)),
                sort_keys=True), flush=True)
    finally:
        reader.close()
        if source is not bundle:
            source.close()
    del reader
    # Hash chunks again from final resident state, including aliases changed by
    # later loaders. Comparison does not write checkpoint data during readback.
    cache = {}
    readback_bytes_done = 0
    readback_started = time.monotonic()
    readback_last_progress = readback_started
    readback_workers = _restore_workers() if fast_restore else min(8, max(2, os.cpu_count() or 2))
    reuse_banks = _reuse_verified_banks_enabled()
    with ThreadPoolExecutor(max_workers=readback_workers) as readback_pool:
        early_bank_trees = {}
        if reuse_banks and hasattr(backend.bindings.state_objects.get('coordinator'), 'offnode_ids'):
            # Hash the resident banks first: they decide which coordinator banks need deriving.
            def _early_put(_digest, raw):
                nonlocal readback_bytes_done
                readback_bytes_done += len(raw)
            if fast_restore:
                _early_put._s45_hash_only = True
            for name, obj in backend.bindings.state_objects.items():
                if name.startswith('bank_'):
                    early_bank_trees[name] = _tree(getattr(obj, 'checkpoint_state', obj.state_dict)(),
                                                   _early_put, cache, pool=readback_pool)
            phase('readback:banks_first')
        for name, obj in backend.bindings.state_objects.items():
            def _count_put(_digest, raw):
                nonlocal readback_bytes_done, readback_last_progress
                readback_bytes_done += len(raw)
                now = time.monotonic()
                if progress_interval_s > 0 and (now - readback_last_progress) >= progress_interval_s:
                    readback_last_progress = now
                    readback_elapsed = max(1e-6, now - readback_started)
                    total_elapsed = max(1e-6, now - restore_started)
                    rate = (readback_bytes_done / float(1 << 20)) / readback_elapsed
                    pct = round(100.0 * readback_bytes_done / bytes_total, 2) if bytes_total > 0 else 0.0
                    print(json.dumps(dict(
                        event='checkpoint_restore_progress',
                        phase='readback:' + name,
                        bytes_done=readback_bytes_done,
                        bytes_total=bytes_total,
                        pct=pct,
                        rate_mib_s=round(rate, 2),
                        elapsed_s=round(total_elapsed, 1),
                    ), sort_keys=True), flush=True)
            if fast_restore:
                _count_put._s45_hash_only = True
            expected_tree = row['state'][name]
            proven = ()
            if name == 'coordinator' and reuse_banks:
                proven = proven_bank_keys(obj, row['state'], early_bank_trees)
            if name in early_bank_trees:
                actual_tree = early_bank_trees[name]
            elif proven:
                actual_tree = graft_proven_banks(
                    _tree(obj.checkpoint_state(skip_banks=proven), _count_put, cache, pool=readback_pool),
                    expected_tree, proven)
            else:
                actual_tree = _tree(getattr(obj, 'checkpoint_state', obj.state_dict)(), _count_put, cache, pool=readback_pool)
            if name == 'coordinator' and reuse_banks:
                _banks = expected_tree.get('offnode_code_banks') if type(expected_tree) is dict else None
                print('CHECKPOINT_READBACK_BANKS ' + json.dumps(dict(
                    resident_bank_equals_manifest=len(proven),
                    derived_again=(len(_banks) - len(proven)) if type(_banks) is dict else None),
                    sort_keys=True), flush=True)
                if proven:
                    # The expert verification after this restore must recompute every row.
                    _coord = getattr(obj, 'coordinator', None)
                    if getattr(_coord, '_verified_row_checksum_cache', None):
                        _coord._verified_row_checksum_cache = {}
            if (
                name == 'coordinator'
                and isinstance(actual_tree, dict)
                and isinstance(expected_tree, dict)
            ):
                coord_obj = getattr(obj, 'coordinator', obj)
                coord_rts = getattr(coord_obj, 'runtimes', ())
                live_non_owner = bool(coord_rts) and all(not rt.state.masters_up for rt in coord_rts)
                ckpt_non_owner = all(not m for m in (expected_tree.get('owned_masters') or ()))
                if live_non_owner and ckpt_non_owner:
                    actual_tree = dict(actual_tree)
                    for meta_k in ('owner_roster', 'owner_modulus'):
                        if meta_k in expected_tree and meta_k in actual_tree:
                            actual_tree[meta_k] = expected_tree[meta_k]
            F.require(
                F.pack(actual_tree) == F.pack(expected_tree),
                'final checkpoint readback differs: '+name, D.REFUSED_DIGEST,
            )
            phase('readback:'+name)
    del cache
    elapsed_total = max(1e-6, time.monotonic() - restore_started)
    print(json.dumps(dict(
        event='checkpoint_restore_progress',
        phase='complete',
        bytes_done=load_bytes_done,
        bytes_total=bytes_total,
        pct=100.0 if bytes_total > 0 else 0.0,
        rate_mib_s=round((load_bytes_done / float(1 << 20)) / elapsed_total, 2),
        elapsed_s=round(elapsed_total, 1),
    ), sort_keys=True), flush=True)
    torch.set_rng_state(materialize_tree(row['rng']['cpu']))
    F.require(snapshot_tree(torch.get_rng_state()) == row['rng']['cpu'], 'CPU RNG readback differs')
    if 'cuda' in row['rng']:
        torch.cuda.set_rng_state(materialize_tree(row['rng']['cuda']), backend.bindings.device)
        F.require(snapshot_tree(torch.cuda.get_rng_state(backend.bindings.device)) == row['rng']['cuda'], 'CUDA RNG readback differs')
    backend._steps, backend._tokens, backend._elapsed_ns = row['steps'], row['tokens'], row['elapsed_ns']
    if _reuse_verified_banks_enabled() or _link_unchanged_banks_enabled():
        # The whole resident state has just been compared with this manifest.
        establish_bank_reference(backend.bindings, row['state'], bundle.directory)


class TorchOptimizerCheckpoint:
    """Keep Torch's loader and casting policy, decode one parameter's state.

    Passing a fully decoded state_dict to Torch needlessly stages every CPU
    moment before its loader can copy any of them to the resident parameters.
    The loader iterates state.items(); each value must be a real dict so its
    recursive device/dtype policy sees the same input as the eager path.
    """
    def __init__(self, optimizer): self.optimizer = optimizer
    def state_dict(self): return self.optimizer.state_dict()
    def load_state_dict(self, row): return self.optimizer.load_state_dict(row)

    def load_checkpoint_state(self, row, bundle):
        from collections.abc import Mapping
        from mesh.optim.muon import HybridMuonAdamW

        def parameter_map(source, field):
            states = source[field]
            F.require(type(states) is dict, 'optimizer parameter state inventory differs')
            class ParameterStates(Mapping):
                def __len__(self): return len(states)
                def __iter__(self): return iter(states)
                def __getitem__(self, key): return _decode(states[key], bundle)
            metadata = {k: _decode(v, bundle) for k, v in source.items() if k != field}
            return dict(metadata, **{field: ParameterStates()})

        if type(self.optimizer) is HybridMuonAdamW:
            # Main partitions the optimizer into a named Muon map and a
            # separate AdamW state dict. The outer container has no 'state'.
            F.require(row.get('mesh_optimizer_format') == 'hybrid_muon_adamw_v1'
                      and type(row.get('muon')) is dict and 'adamw' in row,
                      'hybrid trunk optimizer checkpoint differs')
            prepared = {k:_decode(v, bundle) for k,v in row.items() if k not in ('adamw','muon')}
            prepared['muon'] = parameter_map(row['muon'], 'states')
            # Preserve the selected backend's original casting/loader. Only
            # Torch's documented parameter-map form uses the lazy view.
            import torch
            prepared['adamw'] = (parameter_map(row['adamw'], 'state')
                if type(self.optimizer.adamw) is torch.optim.AdamW and row['adamw'] is not None
                else _decode(row['adamw'], bundle))
        else:
            prepared = parameter_map(row, 'state')
        self.optimizer.load_state_dict(prepared)


class LogicalBankCheckpoint:
    """Checkpoint every resident base, including inactive/non-owned experts."""
    def __init__(self, state): self.state = state

    def state_dict(self):
        s = self.state
        if s._packed_source_up is not None:
            return dict(encoding='main-ternary2', up=s._packed_source_up, down=s._packed_source_dn,
                        up_scales=s.a_up, down_scales=s.a_dn)
        if s._ternary2_cache_is_source and s._ternary2_cache is not None and s.t_gate is None:
            kmajor_up, kmajor_dn = s._ternary2_cache
            return dict(
                encoding='main-ternary2',
                up=kmajor_up.transpose(1, 2).contiguous().reshape(-1),
                down=kmajor_dn.transpose(1, 2).contiguous().reshape(-1),
                up_scales=s.a_up,
                down_scales=s.a_dn,
            )
        F.require(not s.has_compact_fp4_source, 'unsupported logical bank checkpoint encoding')
        return dict(encoding='int8', up=s.t_up, down=s.t_dn, up_scales=s.a_up, down_scales=s.a_dn)

    def load_state_dict(self, row):
        import torch
        s = self.state
        if s._packed_source_up is None and s._ternary2_cache_is_source and s._ternary2_cache is not None and s.t_gate is None:
            kmajor_up, kmajor_dn = s._ternary2_cache
            F.require(
                set(row) == {'encoding', 'up', 'down', 'up_scales', 'down_scales'}
                and row['encoding'] == 'main-ternary2',
                'logical bank encoding differs',
            )
            e_count, f_dim, z_dim = len(s.expert_ids), int(s.inter), int(s.d_in)
            F.require(
                row['up'].dtype == kmajor_up.dtype
                and row['up'].shape == (kmajor_up.numel(),)
                and row['down'].dtype == kmajor_dn.dtype
                and row['down'].shape == (kmajor_dn.numel(),)
                and row['up_scales'].dtype == s.a_up.dtype
                and row['up_scales'].shape == s.a_up.shape
                and row['down_scales'].dtype == s.a_dn.dtype
                and row['down_scales'].shape == s.a_dn.shape,
                'logical bank layout differs',
            )
            with torch.no_grad():
                inc_up = row['up'].to(kmajor_up.device).view(e_count, f_dim, z_dim // 4).transpose(1, 2)
                inc_dn = row['down'].to(kmajor_dn.device).view(e_count, z_dim, f_dim // 4).transpose(1, 2)
                inc_au = row['up_scales'].to(s.a_up.device)
                inc_ad = row['down_scales'].to(s.a_dn.device)
                if not (_fast_restore_enabled() and torch.equal(kmajor_up, inc_up)):
                    kmajor_up.copy_(inc_up)
                if not (_fast_restore_enabled() and torch.equal(kmajor_dn, inc_dn)):
                    kmajor_dn.copy_(inc_dn)
                if not (_fast_restore_enabled() and torch.equal(s.a_up, inc_au)):
                    s.a_up.copy_(inc_au)
                if not (_fast_restore_enabled() and torch.equal(s.a_dn, inc_ad)):
                    s.a_dn.copy_(inc_ad)
            return
        current = self.state_dict()
        F.require(set(row) == set(current) and row['encoding'] == current['encoding'], 'logical bank encoding differs')
        with torch.no_grad():
            for name in ('up', 'down', 'up_scales', 'down_scales'):
                F.require(row[name].dtype == current[name].dtype and row[name].shape == current[name].shape,
                          'logical bank layout differs')
                inc = row[name].to(current[name].device)
                if not (_fast_restore_enabled() and torch.equal(current[name], inc)):
                    current[name].copy_(inc)


def lazy_decode(value, bundle, *, tensor_device=None, path=()):
    """Materialize only the tensor/subobject currently consumed by main.

    Metadata stays ordinary Python data, preserving configuration comparisons.
    Containers holding tensors expose the usual Mapping/Sequence interface.
    No decoded tensor is cached by these views.
    """
    from collections.abc import Mapping, Sequence
    def has_tensor(v):
        if isinstance(v, dict): return set(v) == {REF} or any(has_tensor(x) for x in v.values())
        if isinstance(v, (list, tuple)): return any(has_tensor(x) for x in v)
        return False
    class Map(Mapping):
        def __init__(self, source): self.source = source
        def __len__(self): return len(self.source)
        def __iter__(self): return iter(self.source)
        def __getitem__(self, key):
            return lazy_decode(self.source[key], bundle, tensor_device=tensor_device, path=path+(key,))
    class Seq(Sequence):
        def __init__(self, source): self.source = source
        def __len__(self): return len(self.source)
        def __getitem__(self, key):
            if isinstance(key, slice):
                return [lazy_decode(self.source[i], bundle, tensor_device=tensor_device, path=path+(i,))
                        for i in range(*key.indices(len(self.source))) ]
            return lazy_decode(self.source[key], bundle, tensor_device=tensor_device, path=path+(key,))
    if type(value) is dict and set(value) == {REF}:
        result = _decode(value, bundle)
        return result.to(tensor_device(path)) if tensor_device is not None else result
    if not has_tensor(value): return value
    if isinstance(value, dict): return Map(value)
    if isinstance(value, (list, tuple)): return Seq(value)
    return value
