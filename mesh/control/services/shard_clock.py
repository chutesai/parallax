"""Durable monotone sum of committed observations; T1-CLOCK-01 / T-32.N.

Source reads are cluster-local. Only the aggregate's local CAS is atomic. An
outage holds the last complete committed sample; it never subtracts a shard.
Remote counters can advance between their compare and the home CAS: the sum
may be stale-low and is not a simultaneous fleet snapshot or throughput bound.
G owns quota transfer and grant issuance, which this service does not change.
"""
from __future__ import annotations

import threading
import time
import os
import re

from mesh.control import schema as S, txn as T
from mesh.control.client import AmbiguousCommit, Cmp, StoreUnavailable, StoreError
from mesh.data.grants import COUNTERS
from mesh.wire import cbor, ids
from mesh.wire.status import DynError, DynStatus as D

AGGREGATE_KEY = 'shard-clock/aggregate'
PENDING_KEY = 'shard-clock/pending'
SCOPE = 't1-shard-clock'
COUNTS = ('served', 'completed', 'abandoned', 'outstanding')
SOURCE = S.Schema('t1-shard-clock-source', (
    S.F('v', S.UINT), S.F('domain', S.TSTR, choices=('grants',)), S.F('partition', S.TSTR),
    S.F('cluster_id', S.UINT), S.F('lineage_id', S.HEX32), S.F('revision', S.UINT),
    S.F('clock_seq', S.UINT), *(S.F(k, S.UINT) for k in COUNTS)))


def _source(entry):
    if 'v' in entry:
        raise DynError(D.RECORD_REJECTED, 'clock source has no nested v')
    SOURCE.validate(dict(entry, v=1))


# Draft v1 `term` counts aggregate commits; it is not a run/election term.
# It advances with clock_seq, exposed as aggregate_seq by the reader API.
AGGREGATE = S.Schema('t1-shard-clock-aggregate', (
    S.F('v', S.UINT), S.F('term', S.UINT), S.F('clock_seq', S.UINT),
    *(S.F(k, S.UINT) for k in COUNTS), S.F('sources', S.ARRAY,
        elem=S.Field('source', S.MAP, check=_source), iarray=('domain', 'partition'))))

PENDING = S.Schema('t1-shard-clock-pending', (
    S.F('v', S.UINT), S.F('binding', S.MAP, schema=S.LINEAGE_BINDING),
    S.F('sources', S.ARRAY, elem=S.Field('source', S.MAP, check=_source), iarray=('domain', 'partition')),
    S.F('totals', S.MAP, check=lambda r: S._flat_record(r, tuple(S.F(k, S.UINT) for k in COUNTS))),
    S.F('q', S.TSTR), S.F('payload_hash', S.DIGEST), S.POS_UINT('deadline_unix_ms')),
    validator=lambda r: _pending_record(r))


def _pending_record(value):
    nonce = value['q'].rsplit('.', 1)[-1]
    if (value['payload_hash'] != T.payload_hash(dict(sources=value['sources'], **value['totals']))
            or re.fullmatch('[0-9a-f]{16}', nonce) is None
            or value['q'] != T.q_key('t1-clock', ids.sha256(cbor.encode(value['sources'])).hex(), nonce)):
        raise DynError(D.REFUSED_DIGEST, 'clock pending payload differs')


def _accounting(row):
    if row['served'] != sum(row[k] for k in ('completed', 'abandoned', 'outstanding')):
        raise DynError(D.RECORD_REJECTED, 'ACCOUNTING_MISMATCH')


class ShardClockAggregator:
    def __init__(self, router, binding, guard, *, run_object, supported_run_versions=(1,)):
        self.router = router
        self.ro = S.RUN_OBJECTS.decode(S.RUN_OBJECTS.encode(run_object))
        if self.ro['v'] not in supported_run_versions:
            raise DynError(D.REFUSED_POLICY, 'unsupported summed-clock RunObject version')
        self.binding = S.LINEAGE_BINDING.decode(S.LINEAGE_BINDING.encode(binding))
        if S.binding_of(self.ro) != S.binding_of(binding) or S.binding_of(router.ro) != S.binding_of(binding):
            raise DynError(D.WRONG_RUN, 'clock binding')
        self.p = S.Partition(binding['run_id'], 'grants')
        self.store = router.for_partition(self.p)
        self.partitions = tuple(p for p in router.partitions if p.domain == 'grants')
        self.guard = guard
        T.require_service(guard, self.p, 'data')
        self._lock = threading.Lock()
        self._pending = None
        self._pending_row = None

    def _clear_pending(self):
        self._pending = self._pending_row = None

    def _restore_pending(self, row):
        """A restarted collector queries/terminalizes; it never renews a budget.

        The unleased home row is reserved before dispatch and consumed in the
        same CAS as the aggregate or terminal receipt. Pins are not replayed
        after restart: only the original receipt identity may be resolved.
        """
        value = PENDING.decode(row.value)
        if (not isinstance(value, dict) or set(value) != {
                'v', 'binding', 'sources', 'totals', 'q', 'payload_hash', 'deadline_unix_ms'}
                or value['v'] != 1 or value['binding'] != self.binding
                or type(value['deadline_unix_ms']) is not int or value['deadline_unix_ms'] <= 0):
            raise DynError(D.REFUSED_BINDING, 'clock pending identity differs')
        sources, totals = value['sources'], value['totals']
        # Reuse the aggregate's exact cover/accounting and qualified identity.
        self._decode(AGGREGATE.encode(dict(v=1, term=1, clock_seq=1, sources=sources, **totals)))
        if (value['payload_hash'] != T.payload_hash(dict(sources=sources, **totals))
                or not isinstance(value['q'], str)
                or not value['q'].startswith(T.q_key('t1-clock', ids.sha256(cbor.encode(sources)).hex()) + '.')):
            raise DynError(D.REFUSED_DIGEST, 'clock pending payload differs')
        self._pending_row = row
        self._pending = (sources, {}, totals, value['q'], value['payload_hash'], 0)

    def _reserve_pending(self, sources, totals, q, phash, deadline):
        value = cbor.encode(dict(v=1, binding=self.binding, sources=sources, totals=totals,
            q=q, payload_hash=phash, deadline_unix_ms=int(time.time()*1000 +
                max(0, deadline-time.monotonic())*1000)))
        if len(value) > self.ro['limits']['max_value_bytes']:
            raise DynError(D.REFUSED_LIMIT, 'clock pending identity exceeds sealed value cap')
        with self.store.request_deadline(deadline):
            reads = T.read(self.store, self.p, ['lineage', 'policy', 'route', PENDING_KEY])
            row = reads.get(PENDING_KEY)
            if row is None:
                tx = T.Txn(self.p, max_ops=self.ro['limits']['max_txn_ops'])
                tx.lineage(self.binding).leader(self.guard, service='data').policy(
                    reads.get('policy'), supported_versions=(self.ro['v'],))
                T.apply_enablement(tx, reads)
                tx.absent(PENDING_KEY).put(PENDING_KEY, value)
                T.submit_raw(self.store, tx)
                row, _ = self.store.get(self.p.key(PENDING_KEY))
            if row is None:
                raise DynError(D.RETRY_UNAVAILABLE, 'clock identity reservation not observed')
            if row.value != value:
                self._restore_pending(row)
                return False
            self._pending_row = row
            return True

    def _decode(self, raw):
        old = AGGREGATE.decode(raw)
        expected = {(p.domain, p.partition) for p in self.partitions}
        if {(s['domain'], s['partition']) for s in old['sources']} != expected:
            raise DynError(D.REFUSED_PREDECESSOR, 'aggregate lacks exact configured shard cover')
        for s in old['sources']:
            p = S.Partition(self.p.run_id, s['domain'], s['partition'])
            if s['cluster_id'] != self.router.cluster_for(p) or s['lineage_id'] != self.binding['lineage_id']:
                raise DynError(D.WRONG_RUN, 'aggregate source cluster/lineage changed')
            _accounting(s)
        _accounting(old)
        if any(old[k] != sum(s[k] for s in old['sources']) for k in COUNTS):
            raise DynError(D.RECORD_REJECTED, 'aggregate differs from complete vector sum')
        return old

    @staticmethod
    def _sample(record):
        return dict(v=1, clock_seq=record['clock_seq'], aggregate_seq=record['clock_seq'],
                    served=record['served'], source_vector_digest=ids.sha256(cbor.encode(record['sources'])))

    def committed_sample(self):
        row, _ = self.store.get(self.p.key(AGGREGATE_KEY))
        return None if row is None else self._sample(self._decode(row.value))

    def _read_source(self, p):
        store = self.router.for_partition(p)
        rows, _ = store.get_many([p.key('lineage'), p.key('counters')])
        line, row = rows[p.key('lineage')], rows[p.key('counters')]
        if line is None or line.value != S.LINEAGE_BINDING.encode(self.binding):
            raise DynError(D.WRONG_RUN, f'clock shard {p.label} has different lineage')
        if row is None:
            raise DynError(D.REFUSED_PREDECESSOR, f'missing counter {p.label}; never reset')
        counters = COUNTERS.decode(row.value)
        _accounting(counters)
        # Pin the counter's actual commit revision, not the header revision:
        # publishing this aggregate must not create a new counter observation.
        source = dict(domain=p.domain, partition=p.partition, cluster_id=store.cluster_id,
                    lineage_id=self.binding['lineage_id'], revision=row.mod_revision,
                    clock_seq=counters['clock_seq'], **{k: counters[k] for k in COUNTS})
        return source, (line, row)

    def _compare_source(self, p, pins, deadline):
        compares = [c for row in pins for c in (
            Cmp(row.key, 'MOD', 'EQUAL', row.mod_revision),
            Cmp(row.key, 'VALUE', 'EQUAL', row.value),
            Cmp(row.key, 'LEASE', 'EQUAL', row.lease))]
        store = self.router.for_partition(p)
        with store.request_deadline(deadline):
            if not store.txn(compares, ()).succeeded:
                raise T.Refuse(D.RETRY_UNAVAILABLE, f'clock source {p.label} changed during collection')

    @staticmethod
    def _monotone(previous, sources):
        if previous is None:
            return
        old = {(s['domain'], s['partition']): s for s in previous['sources']}
        for source in sources:
            before = old[source['domain'], source['partition']]
            if (source['cluster_id'], source['lineage_id']) != (before['cluster_id'], before['lineage_id']):
                raise DynError(D.WRONG_RUN, 'source identity changed without succession')
            if any(source[k] < before[k] for k in ('revision', 'clock_seq', 'served', 'completed', 'abandoned')):
                raise DynError(D.SEQ_REGRESSION, 'returning shard counter regressed')
            if source['clock_seq'] == before['clock_seq'] and any(source[k] != before[k] for k in COUNTS):
                raise DynError(D.PAYLOAD_FORK, 'one source sequence names different counters')

    def sample(self):
        with self._lock:
            try:
                return self._collect()
            except (StoreUnavailable, StoreError) as exc:
                raise DynError(D.UNKNOWN_COMMIT if self._pending is not None else D.RETRY_UNAVAILABLE,
                               str(exc)) from None

    def _collect(self):
        if self._pending is not None:
            return self._publish(*self._pending)
        row, _ = self.store.get(self.p.key(PENDING_KEY))
        if row is not None:
            self._restore_pending(row)
            return self._publish(*self._pending)
        old_row, _ = self.store.get(self.p.key(AGGREGATE_KEY))
        old = None if old_row is None else self._decode(old_row.value)
        sources, pins, unavailable = [], {}, False
        for p in self.partitions:
            try:
                source, rows = self._read_source(p)
                sources.append(source)
                pins[p] = rows
            except (StoreUnavailable, StoreError):
                unavailable = True
        self._monotone(old, sources)
        if unavailable:
            # [DECISION] Hold a complete committed vector. Before initialization
            # there is no valid zero/partial aggregate to return.
            if old is None:
                raise DynError(D.RETRY_UNAVAILABLE, 'no complete initial shard vector')
            return self._sample(old)
        sources = cbor.sorted_iarray(sources, ('domain', 'partition'))
        if old is not None and sources == old['sources']:
            return self._sample(old)
        totals = {k: sum(s[k] for s in sources) for k in COUNTS}
        if any(v >= 1 << 64 for v in totals.values()):
            raise DynError(D.REFUSED_LIMIT, 'clock sum overflows uint64')
        vector_digest = ids.sha256(cbor.encode(sources))
        # An expired identity is terminalized before another is collected.
        # The nonce permits a fresh attempt at the same observations afterward.
        q = T.q_key('t1-clock', vector_digest.hex(), os.urandom(8).hex())
        phash = T.payload_hash(dict(sources=sources, **totals))
        deadline = time.monotonic() + self.ro['limits']['rpc_submit_deadline_ms']/1000
        # Before this reservation no aggregate can be dispatched. A lost
        # reservation reply is recovered from this exact durable home slot.
        if not self._reserve_pending(sources, totals, q, phash, deadline):
            return self._publish(*self._pending)
        return self._publish(sources, pins, totals, q, phash, deadline)

    def _publish(self, sources, pins, totals, q, phash, deadline):
        lim = self.ro['limits']
        pending = self._pending is not None
        if time.monotonic() >= deadline:
            row, rev = T.get_receipt(self.store, self.p, q)
            if row is None:
                return self._expire_identity(q, phash)
            out = T._receipt_outcome(row, phash, rev)
            if not out.ok:
                raise DynError(out.status, out.detail)
            self._clear_pending()
            if out.result == 'REFUSED_DEADLINE':
                raise DynError(D.REFUSED_DEADLINE, 'expired clock identity terminalized without an aggregate effect')
            return self.committed_sample()

        def build(reads):
            row = reads.get(AGGREGATE_KEY)
            before = None if row is None else self._decode(row.value)
            self._monotone(before, sources)
            value = AGGREGATE.encode(dict(v=1, term=1 if before is None else before['term']+1,
                clock_seq=1 if before is None else before['clock_seq']+1, sources=sources, **totals))
            tx = T.Txn(self.p, max_ops=lim['max_txn_ops'])
            tx.lineage(self.binding).leader(self.guard, service='data').policy(
                reads.get('policy'), supported_versions=(self.ro['v'],))
            # There is no cross-cluster transaction. Remote rows are fenced by
            # read-only compares for this observation; the home counter is in
            # the aggregate CAS itself. A vector is a sum of committed samples,
            # never a claim of a fleet-wide etcd revision.
            for p, rows in pins.items():
                if p == self.p:
                    for source_row in rows:
                        tx.row(p.suffix_of(source_row.key), source_row)
                else:
                    self._compare_source(p, rows, deadline)
            tx.row(AGGREGATE_KEY, row).put(AGGREGATE_KEY, value)
            tx.row(PENDING_KEY, self._pending_row).delete(PENDING_KEY)
            tx.charge_replay(SCOPE, reads.get('replay/index/'+SCOPE),
                live_window=lim['replay_window_keys'], source_lineage=self.binding['lineage_id'])
            tx.receipt(q, phash, 'OK', self.binding)
            return tx

        with self.store.request_deadline(deadline):
            outcome = T.commit(self.store, self.p, q=q, phash=phash,
                read_suffixes=[AGGREGATE_KEY, 'policy', 'lineage', 'replay/index/'+SCOPE],
                build=build, attempts=lim['target_retries'], query_attempts=lim['target_retries'],
                retry_min_ms=lim['cas_retry_min_ms'], retry_max_ms=lim['cas_retry_max_ms'],
                classify=lambda r: D.REFUSED_PREDECESSOR)
        if not outcome.ok:
            if pending or outcome.status == D.UNKNOWN_COMMIT:
                self._pending = (sources, pins, totals, q, phash, deadline)
                raise DynError(D.UNKNOWN_COMMIT, outcome.detail)
            raise DynError(outcome.status, outcome.detail)
        self._clear_pending()
        if outcome.result == 'REFUSED_DEADLINE':
            raise DynError(D.REFUSED_DEADLINE, 'clock identity already terminalized without an aggregate effect')
        return self.committed_sample()

    def _expire_identity(self, q, phash):
        """Resolve absence with a home CAS, never by clearing an unknown write.

        The cancellation receipt and the original effect race on Z(op/q).
        Exactly one wins. A fresh recovery query budget cannot dispatch the
        expired aggregate; it can only seal that identity with a refusal.
        """
        lim = self.ro['limits']
        deadline = time.monotonic() + lim['rpc_query_deadline_ms']/1000
        try:
            with self.store.request_deadline(deadline):
                reads = T.read(self.store, self.p, ['lineage', 'policy', 'route', PENDING_KEY, 'op/'+q,
                                                    'replay/index/'+SCOPE])
                row = reads.get('op/'+q) or T.archived_receipt(self.store, self.p, q, reads.revision)
                if row is None:
                    tx = T.Txn(self.p, max_ops=lim['max_txn_ops'])
                    tx.lineage(self.binding).leader(self.guard, service='data').policy(
                        reads.get('policy'), supported_versions=(self.ro['v'],))
                    T.apply_enablement(tx, reads)
                    pending = reads.get(PENDING_KEY)
                    if self._pending_row is None or pending != self._pending_row:
                        raise DynError(D.UNKNOWN_COMMIT, 'clock reservation changed; query same receipt')
                    tx.row(PENDING_KEY, pending).delete(PENDING_KEY)
                    tx.charge_replay(SCOPE, reads.get('replay/index/'+SCOPE),
                        live_window=lim['replay_window_keys'], source_lineage=self.binding['lineage_id'])
                    tx.receipt(q, phash, 'REFUSED_DEADLINE', self.binding)
                    T.submit_raw(self.store, tx)
                    row, rev = T.get_receipt(self.store, self.p, q)
                else:
                    rev = reads.revision
                if row is None:
                    raise DynError(D.UNKNOWN_COMMIT, 'clock terminalization raced; query same identity')
                outcome = T._receipt_outcome(row, phash, row.mod_revision)
                if not outcome.ok:
                    raise DynError(outcome.status, outcome.detail)
                self._clear_pending()
                if outcome.result == 'REFUSED_DEADLINE':
                    raise DynError(D.REFUSED_DEADLINE, 'expired clock identity fenced by its terminal receipt')
                return self.committed_sample()
        except (AmbiguousCommit, StoreUnavailable, StoreError, T.Refuse) as exc:
            raise DynError(D.UNKNOWN_COMMIT, 'clock identity remains unresolved: '+str(exc)) from None


def shard_clock_aggregate(aggregator: ShardClockAggregator) -> dict:
    """G reader injection: ClockReader(lambda: shard_clock_aggregate(collector))."""
    return aggregator.sample()


def committed_shard_clock(aggregator: ShardClockAggregator) -> dict:
    """Services reader: reads the committed sum without collecting or owning G."""
    sample = aggregator.committed_sample()
    if sample is None:
        raise DynError(D.RETRY_UNAVAILABLE, 'no committed complete shard clock')
    return sample
