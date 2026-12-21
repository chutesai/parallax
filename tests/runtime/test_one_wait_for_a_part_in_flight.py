"""A model part that is still on the wire is waited for by ONE rule, not by two.

Two lanes fixed the same double fetch of a join (the reader's read-ahead and its read asked for the same
part while it was on the wire):

- the hardware lane, for every learner: ``SupervisorNativeArtifacts._await_prefetch`` (the slice reader
  waits, at most 30 s inside the read's own budget, while the part is listed as being prefetched);
- the Mac lane, as a learner's own option (``export_read_single_flight``, on for a Mac join): the cache
  itself makes the second reader of a content id wait for the first (``CidCache.single_flight``).

Merged as they were, a learner with the option had both: the slice reader polled the read-ahead's list and
only then asked the cache, which would have made it wait anyway. Now the slice reader's wait stands back
when the cut's cache is in single-flight: the cache's rule, which covers any two readers of one content id,
is the one that acts. Without the option nothing changed: the slice reader waits as the hardware lane made it.
Both lanes' own test files are untouched and pass.
"""
from __future__ import annotations

import contextlib
import threading
import time
import types
from concurrent.futures import ThreadPoolExecutor

from mesh.runtime import fleet_native_artifacts as A
from mesh.runtime.committed_reads import CidCache, ReadBudget
from mesh.wire import ids
from tests.runtime.test_export_part_single_fetch import LATENCY_S, PARTS, _export


def _stuck(single_flight: bool):
    lock, cid = threading.Lock(), ids.cid(b'a part that stays listed as in flight')
    service = types.SimpleNamespace(fleet=types.SimpleNamespace(_prefetch_lock=lock, _prefetch_inflight={cid}))
    cache = CidCache(max_bytes=1 << 20)
    cache.single_flight = single_flight
    cut = types.SimpleNamespace(budget=ReadBudget(deadline=time.monotonic() + 0.6), cache=cache)
    started = time.monotonic()
    A.SupervisorNativeArtifacts._await_prefetch(service, cut, cid)
    return time.monotonic() - started


def test_with_single_flight_the_slice_reader_does_not_wait_itself():
    assert _stuck(single_flight=True) < 0.1


def test_without_single_flight_the_slice_reader_waits_as_before():
    assert 0.5 <= _stuck(single_flight=False) < 2.0


def _read(single_flight: bool, parallelism: int = 12):
    blobs, parts, source, payload_cid, _size = _export(PARTS)
    counts, lock = {}, threading.Lock()

    def fetch(cid):
        with lock:
            counts[cid] = counts.get(cid, 0) + 1
        time.sleep(LATENCY_S)
        return blobs[cid]

    cache = CidCache(max_bytes=128 << 20)
    cache.single_flight = single_flight
    budget = ReadBudget(deadline=time.monotonic() + 600)
    cut = types.SimpleNamespace(_fetch=fetch, cache=cache, _limit=1 << 20, budget=budget)
    cut.blob = lambda cid: cache.get(cid, fetch, budget, limit=1 << 20)
    service = types.SimpleNamespace(fleet=types.SimpleNamespace(), _export_scope=contextlib.nullcontext)
    root = ids.cid(b'root of the test')
    waited = []
    plain_wait = A.SupervisorNativeArtifacts._await_prefetch

    def await_prefetch(c, cid):
        started = time.monotonic()
        plain_wait(service, c, cid)
        waited.append(time.monotonic() - started)

    def read_slice(i):
        return A.source_slice(cut, source, dict(source=root, cid=payload_cid, offset=i * A.SLICE_BYTES),
                              prefetch=lambda c, cids: A.SupervisorNativeArtifacts._prefetch_parts(service, c, cids),
                              await_prefetch=await_prefetch)['raw']

    original = A.source_read_parallelism
    A.source_read_parallelism = lambda: parallelism
    try:
        with ThreadPoolExecutor(max_workers=parallelism) as pool:
            got = list(pool.map(read_slice, range(PARTS)))
        time.sleep(4 * LATENCY_S)
    finally:
        A.source_read_parallelism = original
    assert got == [blobs[cid] for cid in parts]
    return [counts.get(cid, 0) for cid in parts], cache.single_flight_waits, max(waited)


def test_every_part_is_fetched_once_under_either_rule_and_only_one_rule_waits():
    fetched, cache_waits, slice_wait = _read(single_flight=True)
    assert fetched == [1] * PARTS
    assert cache_waits > 0 and slice_wait < LATENCY_S / 2, (cache_waits, slice_wait)
    fetched, cache_waits, slice_wait = _read(single_flight=False)
    assert fetched == [1] * PARTS
    assert cache_waits == 0 and slice_wait >= LATENCY_S / 2, (cache_waits, slice_wait)
