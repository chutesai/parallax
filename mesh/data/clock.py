"""A5-02/A5-15: readers of the sole committed grants/0 allocation clock."""
from __future__ import annotations

import json
import os
from pathlib import Path
import tempfile

from mesh.control import schema as S
from mesh.wire import cbor
from mesh.wire.status import DynError, DynStatus as D
from .tiles import require


def fleet_clock_suffixes(shard_count: int) -> tuple[str, ...]:
    """Key suffixes inside ``grants/0`` of every shard's committed counters row, shard 0 first."""
    from .grants import grant_shard_counters_key
    k = int(shard_count)
    require(1 <= k <= 16, D.REFUSED_STATE, f'invalid grant shard count {k}')
    return tuple(grant_shard_counters_key(s) for s in range(k))


def fleet_shard_count(run_object) -> int:
    """Sealed grant shard count of a run object (1 when the run object is not supplied)."""
    if run_object is None:
        return 1
    from mesh.control import canon_corpus_policy as CCP
    return CCP.grant_shard_count(run_object)


def fleet_token_clock(counter_rows, *, revision: int, mismatch_message: str = 'ACCOUNTING_MISMATCH') -> dict:
    """THE fleet token clock: the single place where committed grant counters become schedule time.

    ``counter_rows`` holds one committed counters row per grant shard (encoded bytes or decoded
    records), all read at ONE control-store revision: one multi-key read, one watch-cache
    snapshot, or one signed head cut. Every shard lives in ``grants/0``, so that single read is a
    consistent cut and the sum is exact with no key shared (and contended) between shards. Each
    shard's ``served`` and ``clock_seq`` only grow, so the sums are monotone in the revision and
    equal ``clock_seq`` totals imply equal ``served`` totals.

    With one shard the result is exactly the single counters row's clock, as before sharding.
    """
    from .grants import COUNTERS
    served = 0
    clock_seq = 0
    count = 0
    for row in counter_rows:
        require(row is not None, D.REFUSED_PREDECESSOR, 'allocation clock absent')
        c = COUNTERS.decode(row) if isinstance(row, (bytes, bytearray)) else row
        require(c['served'] == c['completed'] + c['abandoned'] + c['outstanding'],
                D.RECORD_REJECTED, mismatch_message)
        served += int(c['served'])
        clock_seq += int(c['clock_seq'])
        count += 1
    require(count >= 1, D.REFUSED_PREDECESSOR, 'allocation clock absent')
    return dict(v=1, clock_seq=clock_seq, aggregate_seq=clock_seq, served=served, shard=0,
                revision=int(revision))


def read_fleet_token_clock(store, partition, *, shard_count: int, revision: int | None = None) -> dict:
    """Read the fleet token clock from the control store: ONE multi-key read at one pinned revision."""
    require(partition.domain == 'grants' and partition.partition == '0')
    keys = [partition.key(s) for s in fleet_clock_suffixes(shard_count)]
    rows, rev = store.get_many(keys) if revision is None else store.get_many(keys, revision=int(revision))
    present = [rows.get(k) for k in keys]
    require(all(r is not None for r in present), D.REFUSED_PREDECESSOR, 'allocation clock absent')
    return fleet_token_clock((r.value for r in present), revision=rev)


class ClockReader:
    def __init__(self, source):
        self.source = source
        self.current = None

    def offer(self, sample):
        require(isinstance(sample, dict) and type(sample.get('clock_seq')) is int
                and sample['clock_seq'] >= 0 and type(sample.get('served')) is int
                and sample['served'] >= 0)
        if self.current is not None:
            if sample['clock_seq'] < self.current['clock_seq']:
                return dict(self.current)
            if sample['clock_seq'] == self.current['clock_seq']:
                require(sample['served'] == self.current['served'], D.PAYLOAD_FORK)
            else:
                require(sample['served'] >= self.current['served'], D.RECORD_REJECTED, 'clock regression')
        self.current = dict(sample)
        return dict(self.current)

    def sample(self):
        return self.offer(self.source())

    @classmethod
    def from_store(cls, store, partition, binding, *, watch_cache=None, ro=None, shard_count=None):
        require(partition.domain == 'grants' and partition.partition == '0')
        k = int(shard_count) if shard_count is not None else fleet_shard_count(ro)
        lineage_key = partition.key('lineage')
        counter_keys = tuple(partition.key(s) for s in fleet_clock_suffixes(k))
        expected_lineage = S.LINEAGE_BINDING.encode(binding)

        def source():
            line = None
            shard_rows = None
            rev = 0
            if watch_cache is not None and watch_cache.ready.is_set():
                # One snapshot under the cache lock: the cache applies whole revisions in order,
                # so these rows are the committed state at one revision.
                with watch_cache._lock:
                    rev = int(watch_cache.revision)
                    line = watch_cache.rows.get(lineage_key)
                    cached_rows = [watch_cache.rows.get(ck) for ck in counter_keys]
                    if line is not None and all(r is not None for r in cached_rows):
                        shard_rows = cached_rows
            if line is None or shard_rows is None:
                rows, rev = store.get_many([lineage_key, *counter_keys])
                line = rows[lineage_key]
                shard_rows = [rows[ck] for ck in counter_keys]
            require(line is not None and line.value == expected_lineage, D.WRONG_RUN)
            require(all(r is not None for r in shard_rows), D.REFUSED_PREDECESSOR, 'allocation clock absent')
            return fleet_token_clock((r.value for r in shard_rows), revision=rev)
        return cls(source)


class ThresholdReader:
    """Each rank persists the last applied index; rank 0 broadcasts pending().

    The apply callback must be idempotent across a process crash between the
    callback and fsync, as with every external side effect plus local checkpoint.
    """
    def __init__(self, thresholds, *, state_path=None):
        require(all(type(t) is int and t >= 0 for t in thresholds)
                and list(thresholds) == sorted(set(thresholds)))
        self.thresholds = list(thresholds)
        self.state_path = None if state_path is None else Path(state_path)
        self.applied = 0
        self.reader = ClockReader(None)
        if self.state_path is not None and self.state_path.exists():
            state = json.loads(self.state_path.read_text())
            require(state['thresholds'] == self.thresholds and 0 <= state['applied'] <= len(thresholds))
            self.applied = state['applied']
            if state['clock'] is not None:
                self.reader.offer(state['clock'])

    def pending(self, sample):
        current = self.reader.offer(sample)
        return [t for t in self.thresholds[self.applied:] if t <= current['served']]

    def apply(self, sample, callback, *, broadcast_pending=None):
        pending = self.pending(sample)
        if broadcast_pending is not None:
            require(all(self.reader.current[k] == sample[k] for k in ('clock_seq', 'served')),
                    D.REFUSED_PREDECESSOR, 'rank clock sample disagreement')
            eligible = [t for t in self.thresholds if t <= sample['served']]
            require(any(broadcast_pending == eligible[i:] for i in range(len(eligible)+1)),
                    D.REFUSED_PREDECESSOR, 'rank threshold configuration disagreement')
            # Each rank recovers from its own durable index. The rank-0 suffix
            # may include thresholds this rank already persisted, or omit ones
            # this rank must replay with the required idempotent callback.
        for threshold in pending:
            callback(threshold)
            self.applied += 1
            self._persist()
        self._persist()
        return pending

    def _persist(self):
        if self.state_path is None:
            return
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile('w', dir=self.state_path.parent, delete=False) as f:
            json.dump(dict(thresholds=self.thresholds, applied=self.applied, clock=self.reader.current), f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(f.name, self.state_path)
        fd = os.open(self.state_path.parent, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


class DrainRequired(DynError):
    def __init__(self, threshold):
        self.threshold = threshold
        super().__init__(D.REFUSED_PACKAGE, f'phase/mix switch at {threshold} requires drain')


class StepBoundaryClock:
    """L2 rank collective seam; all thresholds apply before step() returns."""
    def __init__(self, source, thresholds, *, rank, broadcast, state_path,
                 unsupported_thresholds=()):
        require(rank != 0 or callable(source), D.REFUSED_PREDECESSOR,
                'S2 gate: rank 0 requires an authenticated committed relay clock source')
        self.source, self.rank, self.broadcast = source, rank, broadcast
        self.thresholds = ThresholdReader(thresholds, state_path=state_path)
        self.unsupported = set(unsupported_thresholds)
        self.drain_requested = False

    def step(self, apply):
        payload = None
        if self.rank == 0:
            sample = self.source()
            pending = self.thresholds.pending(sample)
            payload = dict(sample=dict(self.thresholds.reader.current), pending=pending)
        agreed = self.broadcast(payload)
        require(isinstance(agreed, dict) and set(agreed) == {'sample', 'pending'}, D.REFUSED_BINDING)
        def apply_one(threshold):
            if threshold in self.unsupported:
                self.drain_requested = True
                raise DrainRequired(threshold)
            apply(threshold)
        self.thresholds.apply(agreed['sample'], apply_one, broadcast_pending=agreed['pending'])
        return dict(self.thresholds.reader.current)
