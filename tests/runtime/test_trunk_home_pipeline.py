"""Bounded home I/O, preserving per-fragment intake and durable commit semantics."""
import threading
from concurrent.futures import ThreadPoolExecutor

import pytest

from mesh.runtime.backbone.trunk_transport import RelaySyncerTransport
from tests.runtime.test_trunk_syncer_s3 import solo, _Lossy, _offer, _record, _contributor
from tests.runtime.test_trunk_syncer_s1a import build, send, CoarseTransport


def test_atomic_publish_lost_reply_is_durable_on_real_relay(solo):
    lossy = _Lossy(solo.stub('a'), ['TrunkPublishVersion'], alternate=True)
    transport = solo.syncer('a', holder_id=1, stub=lossy, max_attempts=3)
    assert transport.atomic_publish
    transport.lease([0])
    learner = solo.learner('a', node_id=0)
    env, _ = _offer(learner, 0, 0)
    record, blob = _record(0, 1, prev_digest='genesis', contributors=[_contributor(env)])
    assert transport.publish(record, blob)['accepted']
    assert lossy.dropped['TrunkPublishVersion'] == 1
    assert transport.version_state(0, 1)['outcome'] == 'committed'
    assert learner.poll_records(0, 0) == [(record, blob)]
    solo.restart('a')
    fresh = solo.syncer('a', holder_id=1)
    assert fresh.version_state(0, 1)['outcome'] == 'committed'
    assert solo.learner('a', node_id=0).poll_records(0, 0) == [(record, blob)]


def test_core_prefers_explicit_atomic_capability_and_reconciles_lost_ack():
    class Atomic(CoarseTransport):
        atomic_publish = True
        def put_blob(self, *a, **kw): raise AssertionError('extra blob RPC')
        def put_record(self, *a, **kw): raise AssertionError('extra record RPC')
        def commit_record(self, *a, **kw): raise AssertionError('extra head RPC')
    transport = Atomic()
    syncer, _, _, _ = build(transport=transport)
    syncer.start()
    transport.fail_commit = 'lost_ack'
    for node in (1, 2, 3): send(syncer, transport, node)
    record = syncer.tick()[0]
    assert syncer.head(0) == (1, record.digest)
    assert syncer.metrics['trunk_commit_reconciled'] == 1


def test_parallel_pages_keep_individual_budgets_and_order_without_starvation():
    transport = object.__new__(RelaySyncerTransport)
    transport.envelope_pull_workers = 3
    barrier = threading.Barrier(3, timeout=3)
    active = 0
    peak = 0
    seen = []
    lock = threading.Lock()
    def pull(fragments, cursor):
        nonlocal active, peak
        with lock:
            active += 1
            peak = max(peak, active)
            seen.append((fragments, cursor))
        barrier.wait()
        with lock: active -= 1
        return [(cursor + 1, fragments[0], {})]
    transport.pull_envelopes = pull
    cursors = {p: 100 * p for p in range(6)}
    pages = list(transport.pull_envelope_pages(cursors))
    assert peak == 3
    assert [p for p, _ in pages] == list(cursors)
    assert sorted(seen) == [([p], cursors[p]) for p in cursors]
    assert all(items[0][0] == cursors[p] + 1 for p, items in pages)


def test_failed_page_never_leaves_background_reads_or_consumes_later_cursor():
    transport = object.__new__(RelaySyncerTransport)
    transport.envelope_pull_workers = 3
    finished = []
    def pull(fragments, cursor):
        p = fragments[0]
        finished.append(p)
        if p == 1: raise RuntimeError('read failed')
        return [(cursor + 1, p, {})]
    transport.pull_envelopes = pull
    pages = transport.pull_envelope_pages({0: 7, 1: 8, 2: 9})
    assert next(pages) == (0, [(8, 0, {})])
    with pytest.raises(RuntimeError, match='read failed'): next(pages)
    assert sorted(finished) == [0, 1, 2]


def test_parallel_transport_pages_feed_same_single_thread_intake_and_records():
    reference, reference_transport, _, _ = build(fragments=(0, 1, 2))
    parallel, parallel_transport, _, _ = build(fragments=(0, 1, 2))
    # Capability returns read-only pages; core retains its prior fragment order
    # and all admission/state mutation on this thread.
    def pages(cursors):
        for p, cursor in cursors.items():
            yield p, parallel_transport.pull_envelopes([p], cursor)
    parallel_transport.pull_envelope_pages = pages
    reference.start()
    parallel.start()
    for syncer, transport in ((reference, reference_transport), (parallel, parallel_transport)):
        for p in (0, 1, 2):
            for node in (1, 2, 3): send(syncer, transport, node, p=p)
    before_thread = threading.get_ident()
    original = parallel.intake
    applied_threads = []
    def intake(*args, **kwargs):
        applied_threads.append(threading.get_ident())
        return original(*args, **kwargs)
    parallel.intake = intake
    ref_records = reference.tick()
    records = parallel.tick()
    assert [(r.fragment_id, r.hash) for r in records] == [(r.fragment_id, r.hash) for r in ref_records]
    assert applied_threads == [before_thread] * 9
    assert parallel._frag_seq == reference._frag_seq


def test_home_concurrency_is_sealed_and_validated(tmp_path):
    from mesh.runtime.trunk_syncer.successor import pins, validate, PROFILE
    from ops.a1.run_syncer_home import HomeConfig, HomeError
    env = dict(pins('home'), MESH_TRUNK_RUN_ID='test', MESH_TRUNK_RELAYS='localhost:9500',
               MESH_TRUNK_SELF_RELAY='localhost:9500', MESH_TRUNK_GENESIS_DIR=str(tmp_path),
               MESH_TRUNK_SYNCER_ROSTER=str(tmp_path/'roster.json'))
    assert env['MESH_TRUNK_HOME_PULL_WORKERS'] == '3'
    validate('home', dict(env, MESH_SUCCESSOR_PROFILE=PROFILE))
    with pytest.raises(ValueError, match='HOME_PULL_WORKERS'):
        validate('home', dict(env, MESH_SUCCESSOR_PROFILE=PROFILE, MESH_TRUNK_HOME_PULL_WORKERS='1'))
    config = HomeConfig(env)
    assert config.envelope_pull_workers == 3
    assert config.to_dict()['envelope_pull_workers'] == 3
    for invalid in ('0', '9'):
        with pytest.raises(HomeError, match='HOME_PULL_WORKERS'):
            HomeConfig(dict(env, MESH_TRUNK_HOME_PULL_WORKERS=invalid))
