"""Real mailbox long-polls must not amplify or serialize durable ACK work."""
import concurrent.futures
import json
import os
import subprocess
import sys
import threading
import time

import pytest

from mesh.runtime.backbone import backbone_pb2 as pb
from mesh.runtime.backbone.client import BackboneConnection
from mesh.runtime.backbone.server import BackboneConfig, serve
from mesh.runtime.backbone.store import BackboneStore


@pytest.fixture
def relay(tmp_path):
    import socket
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        port = sock.getsockname()[1]
    endpoint = f'127.0.0.1:{port}'
    server, service = serve(BackboneConfig(
        region='solo', self_endpoint=endpoint, port=port,
        region_endpoints={'solo': endpoint}, workers=8,
        store_path=str(tmp_path / 'state.db'), cleanup_interval_s=3600,
    ))
    connections = [BackboneConnection(endpoint=endpoint, run_id='run',
        composer_id=i, node_id=i, region='solo', world_size=2, weight=1.0) for i in range(2)]
    try:
        yield service, connections
    finally:
        for conn in connections:
            conn.close()
        service.shutdown()
        server.stop(0).wait()


def deliver(conn, name, body=b'body'):
    return conn.stub.Deliver(iter([pb.Frame(header=pb.Header(
        run_id='run', composer_id=0, dest_composer=1, kind='state',
        idempotency_key=name, total_bytes=len(body), dtype='opaque'), payload=body)]), timeout=5)


def test_long_poll_ack_is_once_and_durable(relay, monkeypatch):
    service, (sender, receiver) = relay
    item = deliver(sender, 'first')
    original = service.store.ack_mail
    calls = []
    def ack(**kw):
        calls.append(kw)
        return original(**kw)
    monkeypatch.setattr(service.store, 'ack_mail', ack)
    assert list(receiver.stub.Poll(pb.PollRequest(run_id='run', composer_id=1,
        cursor=item.sequence, ack_through=item.sequence, wait_ms=800), timeout=5)) == []
    assert len(calls) == 1
    assert not service.store.load_mail('run')
    second = deliver(sender, 'second')
    got = list(receiver.stub.Poll(pb.PollRequest(run_id='run', composer_id=1,
        cursor=item.sequence, ack_through=item.sequence, wait_ms=0), timeout=5))
    assert [(v.sequence, v.payload) for v in got] == [(second.sequence, b'body')]


def test_slow_durable_ack_does_not_hold_mailbox_arrival(relay, monkeypatch):
    service, (sender, receiver) = relay
    first = deliver(sender, 'first')
    entered, release = threading.Event(), threading.Event()
    original = service.store.ack_mail
    def slow_ack(**kw):
        entered.set()
        assert release.wait(5)
        return original(**kw)
    monkeypatch.setattr(service.store, 'ack_mail', slow_ack)
    with concurrent.futures.ThreadPoolExecutor(2) as pool:
        waiting = pool.submit(lambda: list(receiver.stub.Poll(pb.PollRequest(
            run_id='run', composer_id=1, cursor=first.sequence,
            ack_through=first.sequence, wait_ms=1000), timeout=8)))
        try:
            assert entered.wait(3)
            # The disk ACK is deliberately blocked, but the same mailbox can
            # accept new work. This fails on the old arrival-lock placement.
            second = pool.submit(deliver, sender, 'second').result(timeout=2)
            assert second.accepted
        finally:
            release.set()
        got = waiting.result(timeout=5)
        assert [(v.sequence, v.payload) for v in got] == [(second.sequence, b'body')]
    assert len(service.store.load_mail('run')[1]) == 1


def test_repeated_ack_does_not_open_write_transaction(tmp_path):
    store = BackboneStore(str(tmp_path / 'index.db'))
    try:
        statements = []
        store._db.set_trace_callback(statements.append)
        for _ in range(8):
            assert store.ack_mail(run_id='r', composer_id=3, through=99) == 0
        assert not any(s.startswith(('BEGIN', 'DELETE', 'COMMIT')) for s in statements)
        store._db.set_trace_callback(None)
        store.put_mail(run_id='r', composer_id=3, sequence=1, idem_key='x',
            kind='state', header=b'h', payload=b'p', stored_at=time.time())
        assert store.ack_mail(run_id='r', composer_id=3, through=99) == 1
        assert not store.load_mail('r')
    finally:
        store.close()


def test_gc_reference_queries_use_indexes_after_existing_db_reopen(tmp_path):
    path = str(tmp_path / 'index.db')
    store = BackboneStore(path)
    for table in ('bundles', 'promotion_escrow', 'rap_consensus'):
        store._db.execute(f'DROP INDEX {table}_cid')
    store._db.commit()
    store.close()
    store = BackboneStore(path)
    try:
        for table in ('bundles', 'promotion_escrow', 'rap_consensus'):
            plan = store._db.execute(f'EXPLAIN QUERY PLAN SELECT 1 FROM {table} WHERE cid=? LIMIT 1', ('b2:x',)).fetchall()
            assert any('USING COVERING INDEX' in row[-1] for row in plan), plan
    finally:
        store.close()


def test_backbone_native_cap_precedes_torch_import():
    code = '''import os,json
import mesh.runtime.backbone.run_backbone
import torch
print(json.dumps({'threads':torch.get_num_threads(),'env':{k:os.environ[k] for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS')}}))'''
    env = dict(os.environ, OMP_NUM_THREADS='16', MKL_NUM_THREADS='16', OPENBLAS_NUM_THREADS='16', MESH_BACKBONE_NATIVE_THREADS='1')
    proc = subprocess.run([sys.executable, '-c', code], env=env, capture_output=True, text=True, timeout=40, check=True)
    result = json.loads(proc.stdout.strip().splitlines()[-1])
    assert result['threads'] == 1
    assert set(result['env'].values()) == {'1'}


def test_duplicate_mail_payload_is_collected_once_per_ack(tmp_path, monkeypatch):
    store = BackboneStore(str(tmp_path / 'duplicates.db'))
    try:
        for seq in range(1, 9):
            store.put_mail(run_id='r', composer_id=0, sequence=seq,
                idem_key=str(seq), kind='state', header=b'h', payload=b'identical', stored_at=time.time())
        cid = store._mail_db.execute('SELECT cid FROM mailbox LIMIT 1').fetchone()[0]
        visits = []
        original = store._defer_collect
        def collect(cids):
            visits.extend(cids)
            return original(cids)
        monkeypatch.setattr(store, '_defer_collect', collect)
        assert store.ack_mail(run_id='r', composer_id=0, through=8) == 8
        store.drain_blob_collection()
        assert visits == [cid]
        assert not store.blobs.has(cid)
    finally:
        store.close()


def test_failed_put_mail_rolls_back_ram_item_so_retry_stores_fresh_row(relay, monkeypatch):
    """relaybatch review #1: a Deliver whose durable write fails must not
    leave the RAM item + dedup key behind, or the client's retry is answered
    duplicate=True for a row that never committed."""
    import grpc
    service, (sender, receiver) = relay
    store = service.store
    original = store.put_mail
    state = {'fail': True}
    def put_mail(**kw):
        if state['fail']:
            state['fail'] = False
            raise TimeoutError('mailbox row not committed within 30s (simulated)')
        return original(**kw)
    monkeypatch.setattr(store, 'put_mail', put_mail)
    with pytest.raises(grpc.RpcError):
        deliver(sender, 'once')
    box = service._runs['run'].mailbox(1)
    with box.arrival:
        assert not box.items and 'once' not in box.seen_keys and box.nbytes == 0
    assert service._metrics.get('mailbox_store_failures') == 1
    assert not store.load_mail('run')
    ack = deliver(sender, 'once')
    assert ack.accepted and not ack.duplicate
    with box.arrival:
        assert list(box.items) == [ack.sequence] and box.seen_keys['once'] == ack.sequence
        assert box.nbytes == len(b'body')
    rows = store.load_mail('run')[1]
    assert [r['sequence'] for r in rows] == [ack.sequence]
    again = deliver(sender, 'once')
    assert again.duplicate and again.sequence == ack.sequence
