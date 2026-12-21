"""A learner's model read fetches every 512 KiB part of the native export ONCE.

Found on the hardware (task an internal lane, run a hardware run): the Mac learner received 137.8 GB over the network for
a native export of 98 GiB. The supervisor's reader prefetches the parts after the one asked for
(``SupervisorNativeArtifacts._prefetch_parts``) and the rank asks for a payload's slices from a pool of
``source_read_parallelism`` threads: a part whose prefetch was still on the wire was asked of the network a
second time by the read itself, because the cache only knows parts that have landed.

The test drives the product's own pieces: ``source_slice`` (the reader), ``_prefetch_parts``, the
``CidCache`` of a participant's reads (128 MiB) and, where it exists, ``_await_prefetch``, exactly as
``_request_once`` passes them; only the network is a stand-in that counts and takes time.
"""
import contextlib
import inspect
import threading
import time
import types
from concurrent.futures import ThreadPoolExecutor

from mesh.runtime import fleet_native_artifacts as A
from mesh.runtime.committed_reads import CidCache, ReadBudget
from mesh.wire import cbor, ids

PARALLELISM = 12
PARTS = 256
LATENCY_S = 0.02


def _export(n_parts):
    blobs, parts = {}, []
    for i in range(n_parts):
        raw = i.to_bytes(8, 'little') * (A.SLICE_BYTES // 8)
        cid = ids.cid(raw)
        blobs[cid] = raw
        parts.append(cid)
    size = n_parts * A.SLICE_BYTES
    payload_cid = ids.cid(b'payload of the test')
    index_raw = cbor.encode(dict(v=1, cid=payload_cid, size=size, parts=parts))
    index_cid = ids.cid(index_raw)
    blobs[index_cid] = index_raw
    source = dict(v=3, payload_index=dict(v=1, cid=ids.cid(b'not this one'), size=1, parts=[]),
                  payloads={payload_cid: (size, index_cid)})
    return blobs, parts, source, payload_cid, size


def _read_payload(monkeypatch, parallelism):
    monkeypatch.setattr(A, 'source_read_parallelism', lambda: parallelism)
    blobs, parts, source, payload_cid, size = _export(PARTS)
    counts, lock = {}, threading.Lock()

    def fetch(cid):
        with lock:
            counts[cid] = counts.get(cid, 0) + 1
        time.sleep(LATENCY_S)
        return blobs[cid]

    cache = CidCache(max_bytes=128 << 20)
    budget = ReadBudget(deadline=time.monotonic() + 600)
    cut = types.SimpleNamespace(_fetch=fetch, cache=cache, _limit=1 << 20, budget=budget)
    cut.blob = lambda cid: cache.get(cid, fetch, budget, limit=1 << 20)
    service = types.SimpleNamespace(fleet=types.SimpleNamespace(), _export_scope=contextlib.nullcontext)
    extra = dict(prefetch=lambda c, cids: A.SupervisorNativeArtifacts._prefetch_parts(service, c, cids))
    if hasattr(A.SupervisorNativeArtifacts, '_await_prefetch'):
        extra['await_prefetch'] = lambda c, cid: A.SupervisorNativeArtifacts._await_prefetch(service, c, cid)
    root = ids.cid(b'root of the test')

    def read_slice(i):
        return A.source_slice(cut, source, dict(source=root, cid=payload_cid, offset=i * A.SLICE_BYTES), **extra)['raw']

    with ThreadPoolExecutor(max_workers=parallelism) as pool:      # RankNativeArtifacts._read: slices in order
        got = list(pool.map(read_slice, range(PARTS)))
    time.sleep(4 * LATENCY_S)                                       # the last prefetches land
    assert got == [blobs[cid] for cid in parts]                     # the same bytes in the same order
    return [counts.get(cid, 0) for cid in parts]


def test_every_part_is_fetched_once_at_the_parallelism_the_mac_join_used(monkeypatch):
    per_part = _read_payload(monkeypatch, PARALLELISM)
    assert min(per_part) >= 1
    again = sum(1 for n in per_part if n > 1)
    assert sum(per_part) <= 1.05 * PARTS, (
        f'{sum(per_part)} fetches for {PARTS} parts ({sum(per_part) / PARTS:.2f} per part; {again} parts fetched '
        f'more than once): a part being prefetched is fetched again by the read')


def test_every_part_is_fetched_once_at_the_default_parallelism(monkeypatch):
    per_part = _read_payload(monkeypatch, 3)
    assert sum(per_part) <= 1.05 * PARTS, f'{sum(per_part) / PARTS:.2f} fetches per part'


def test_the_supervisor_reader_passes_the_wait_to_the_slice_reader():
    assert 'await_prefetch=self._await_prefetch' in inspect.getsource(A.SupervisorNativeArtifacts._request_once)


def test_a_part_whose_prefetch_never_lands_is_still_read(monkeypatch):
    """The wait is bounded by the read's own budget: a stuck prefetch delays the read, it does not stop it."""
    if not hasattr(A.SupervisorNativeArtifacts, '_await_prefetch'):
        raise AssertionError('no bounded wait for a part in flight (the fix is absent)')
    lock = threading.Lock()
    cid = ids.cid(b'stuck')
    service = types.SimpleNamespace(fleet=types.SimpleNamespace(_prefetch_lock=lock, _prefetch_inflight={cid}))
    cut = types.SimpleNamespace(budget=ReadBudget(deadline=time.monotonic() + 0.3))
    t0 = time.monotonic()
    A.SupervisorNativeArtifacts._await_prefetch(service, cut, cid)
    assert 0.25 <= time.monotonic() - t0 < 2.0
    cancel = threading.Event()
    cancel.set()
    cut = types.SimpleNamespace(budget=ReadBudget(deadline=time.monotonic() + 60, cancel=cancel))
    t0 = time.monotonic()
    A.SupervisorNativeArtifacts._await_prefetch(service, cut, cid)
    assert time.monotonic() - t0 < 1.0
    service.fleet._prefetch_inflight.clear()
    cut = types.SimpleNamespace(budget=ReadBudget(deadline=time.monotonic() + 60))
    t0 = time.monotonic()
    A.SupervisorNativeArtifacts._await_prefetch(service, cut, cid)
    assert time.monotonic() - t0 < 0.5
    # a service that never prefetched has nothing to wait for
    A.SupervisorNativeArtifacts._await_prefetch(types.SimpleNamespace(fleet=types.SimpleNamespace()), cut, cid)
