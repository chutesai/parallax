"""Public polling must not queue behind the writer or weaken mutation fences."""
import sqlite3
import threading
from concurrent.futures import ThreadPoolExecutor

import pytest
from mesh.runtime.backbone.store import BackboneStore
from mesh.runtime.backbone import backbone_pb2 as pb
from tests.runtime.test_trunk_syncer_s3 import solo, RUN, _record, _offer, _contributor


@pytest.fixture
def store(tmp_path, monkeypatch):
    monkeypatch.setenv('MESH_BACKBONE_STORE_RO_CONNS', '3')
    value = BackboneStore(str(tmp_path / 'state.db'))
    value.trunk_lease_put('r', holder_id=1, term=2, token='private-token',
        granted_at=1, expires_at=100, protocol_revision=2, successor_config_sha256='profile')
    with value._lock:
        value._db.execute('INSERT INTO trunk_heads VALUES (?,?,?,?,?,?,?,?)',
                          ('r', 0, 1, 'digest', 2, 0, 0, 3))
        value._db.commit()
    yield value
    value.close()


def seed_head(store):
    return store.trunk_public_head('r', 0)


def test_public_snapshot_parity_and_lease_before_genesis(store):
    head, lease = seed_head(store)
    assert head == store.trunk_head('r', 0)
    assert lease == {'term': 2, 'protocol_revision': 2, 'successor_config_sha256': 'profile'}
    assert store.trunk_public_head('r', 1) == (None, lease)
    assert store.trunk_public_head('absent', 0) == (None, None)
    assert store.trunk_public_versions_since('r', 0, 0) == []


def test_writer_transaction_is_invisible_and_does_not_block_public_reads(store):
    entered, release = threading.Event(), threading.Event()
    def writer():
        with store._lock:
            store._db.execute('UPDATE trunk_heads SET version=9,term=9 WHERE run_id=?', ('r',))
            store._db.execute('UPDATE trunk_leases SET term=9 WHERE run_id=?', ('r',))
            entered.set()
            assert release.wait(3)
            store._db.commit()
    thread = threading.Thread(target=writer); thread.start(); assert entered.wait(2)
    try:
        with ThreadPoolExecutor(1) as pool:
            head, lease = pool.submit(seed_head, store).result(timeout=1)
        assert head['version'] == 1 and head['term'] == lease['term'] == 2
        assert store.trunk_public_versions_since('r', 0, 0) == []
    finally:
        release.set(); thread.join(3)
    head, lease = seed_head(store)
    assert head['version'] == head['term'] == lease['term'] == 9


def test_pool_is_bounded_and_connections_are_not_shared_concurrently(store):
    with ThreadPoolExecutor(24) as pool:
        rows = list(pool.map(lambda _: seed_head(store), range(240)))
    assert all(row == rows[0] for row in rows)
    assert 1 <= store._ro_created <= 3
    assert store._ro_pool.qsize() == store._ro_created
    conns = [store._ro_pool.get_nowait() for _ in range(store._ro_pool.qsize())]
    try:
        assert all(not conn.in_transaction for conn in conns)
        for conn in conns:
            with pytest.raises(sqlite3.OperationalError):
                conn.execute('DELETE FROM trunk_heads')
    finally:
        for conn in conns: store._ro_pool.put(conn)


@pytest.mark.parametrize('failure', ['busy', 'open'])
def test_ro_pool_unavailable_preserves_locked_api(store, monkeypatch, failure):
    expected = seed_head(store)
    def acquire():
        if failure == 'open': raise sqlite3.OperationalError('schema startup unavailable')
        return None
    monkeypatch.setattr(store, '_ro_acquire', acquire)
    assert seed_head(store) == expected
    assert store.trunk_public_versions_since('r', 0, 0) == []


def test_real_public_rpc_reads_committed_only_while_writer_locked(solo):
    transport = solo.syncer('a', holder_id=1); transport.lease([0])
    env, _ = _offer(solo.learner('a', node_id=0), 0, 0)
    record, blob = _record(0, 1, prev_digest='genesis', contributors=[_contributor(env)])
    assert transport.publish(record, blob)['accepted']
    servicer = solo.servicers['a']; store = servicer.store
    home = servicer.trunk_home()
    expected = home.head(RUN, 0)
    # Stage a durable but unpublished next row: public fetch must omit it.
    row = store.trunk_version_row(RUN, 0, 1)
    store.trunk_version_stage(RUN, 0, 2, term=row['term'], kind=row['kind'],
        digest='next', prev_digest=row['digest'], blob_cid='', blob_bytes=0,
        record_json=row['record_json'], record_hash='different', now=10)
    entered, release = threading.Event(), threading.Event()
    def hold():
        with store._lock:
            entered.set(); release.wait(4)
    thread = threading.Thread(target=hold); thread.start(); assert entered.wait(2)
    try:
        with ThreadPoolExecutor(2) as pool:
            result = pool.submit(home.head, RUN, 0).result(timeout=1)
            rows, head = pool.submit(home.records_since, RUN, 0, 0).result(timeout=1)
        rpc_head = solo.stub('a').TrunkHead(pb.TrunkHeadRequest(run_id=RUN, fragment_id=0), timeout=1)
        rpc_rows = list(solo.stub('a').TrunkFetchVersion(pb.TrunkVersionRequest(
            run_id=RUN, fragment_id=0, since_version=0, include_blobs=False), timeout=1))
        assert rpc_head.version == 1 and rpc_rows
        committed = home.version_state(RUN, 0, 1)
        assert committed['outcome'] == 'committed'
        assert committed['record_hash'] == row['record_hash']
        staged = home._pub_ack(RUN, 0, 2, True, 'staged')
        assert staged['outcome'] == 'uncommitted' and staged['head_version'] == 1
        duplicate = home._pub_ack(RUN, 0, 1, True, 'duplicate')
        assert duplicate['outcome'] == 'committed' and duplicate['accepted']
        assert result == expected == head
        assert [r['version'] for r in rows] == [1]
        # Fencing still uses the writer lock rather than an advisory snapshot.
        with ThreadPoolExecutor(1) as pool:
            fence = pool.submit(home.current_term, RUN, 0)
            assert not fence.done()
            release.set(); assert fence.result(timeout=2) == expected['term']
    finally:
        release.set(); thread.join(3)


def test_bad_pooled_connection_is_discarded_then_replaced(store):
    expected = seed_head(store)
    connection = store._ro_pool.get_nowait()
    connection.close()
    store._ro_pool.put(connection)
    assert store.trunk_public_head('r', 0) == expected
    assert store._ro_created == 0
    assert store.trunk_public_versions_since('r', 0, 0) == []
    assert store._ro_created == 1


def test_response_term_race_reads_one_committed_snapshot(store):
    done = threading.Event()
    def change_terms():
        for term in range(3, 53):
            with store._lock:
                store._db.execute('UPDATE trunk_heads SET term=? WHERE run_id=?', (term, 'r'))
                store._db.execute('UPDATE trunk_leases SET term=? WHERE run_id=?', (term, 'r'))
                store._db.commit()
        done.set()
    thread = threading.Thread(target=change_terms); thread.start()
    samples = []
    while not done.is_set() or len(samples) < 100:
        state = store.trunk_public_version_state('r', 0, 1)
        samples.append(state)
        assert state['head_term'] == state['lease_term']
        assert state['outcome'] == 'absent'
    thread.join(3)
    assert store.trunk_public_version_state('r', 0, 1)['lease_term'] == 52


def test_store_shutdown_closes_idle_and_later_returned_readers(tmp_path):
    store = BackboneStore(str(tmp_path / 'close.db'))
    checked_out = store._ro_acquire()
    idle = store._ro_acquire()
    store._ro_release(idle)
    store.close()
    assert store._ro_pool.empty() and store._ro_created == 1
    with pytest.raises(sqlite3.ProgrammingError):
        idle.execute('SELECT 1')
    assert checked_out.execute('SELECT 1').fetchone() == (1,)
    store._ro_release(checked_out)
    assert store._ro_created == 0 and store._ro_acquire() is None
    with pytest.raises(sqlite3.ProgrammingError):
        checked_out.execute('SELECT 1')
