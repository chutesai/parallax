"""SQLite must choose FULL before the actual WAL transaction, not afterwards."""
import pytest
from mesh.runtime.backbone.store import BackboneStore


def test_trunk_stage_and_commit_fsync_policy_precedes_writes(tmp_path):
    store=BackboneStore(str(tmp_path/'store.db'))
    sql=[]
    store._db.set_trace_callback(sql.append)
    assert store.trunk_version_stage('run',0,1,term=1,kind='UPDATE',digest='next',prev_digest='base',
        blob_cid='',blob_bytes=0,record_json='{}',record_hash='record',now=1.)=='staged'
    assert store.trunk_version_commit('run',0,1,digest='next',term=1,now=2.,record_hash='record')=='committed'
    full=[i for i,s in enumerate(sql) if s=='PRAGMA synchronous=FULL']
    commits=[i for i,s in enumerate(sql) if s=='COMMIT']
    writes=[i for i,s in enumerate(sql) if s.startswith(('INSERT','UPDATE'))]
    assert len(full)==len(commits)==2
    assert full[0]<writes[0]<commits[0]<full[1]<writes[1]<commits[1]
    assert store._db.execute('PRAGMA synchronous').fetchone()[0]==1
    store.close()
    reopened=BackboneStore(str(tmp_path/'store.db'))
    assert reopened.trunk_version_row('run',0,1)['committed']
    reopened.close()


def test_failed_durable_transaction_rolls_back_and_restores_prior_policy(tmp_path):
    store=BackboneStore(str(tmp_path/'store.db'))
    for prior in (1,2):
        store._db.execute(f'PRAGMA synchronous={prior}')
        with pytest.raises(RuntimeError,match='injected'):
            with store._lock,store._durable_transaction():
                assert store._db.execute('PRAGMA synchronous').fetchone()[0]==2
                store._db.execute('INSERT INTO promotion_heads VALUES (?,?,?,?,?)',('run','bad',1,'{}',0))
                raise RuntimeError('injected')
        assert store.load_promotion_heads('run')==[]
        assert not store._db.in_transaction
        assert store._db.execute('PRAGMA synchronous').fetchone()[0]==prior
    store.close()


def test_checkpoint_head_uses_same_full_before_write_contract(tmp_path):
    store=BackboneStore(str(tmp_path/'store.db'))
    sql=[]
    store._db.set_trace_callback(sql.append)
    store.put_promotion_heads('run',[('fleet_checkpoint:wave','{"writer_term":1}')],0)
    full=sql.index('PRAGMA synchronous=FULL')
    insert=next(i for i,s in enumerate(sql) if s.startswith('INSERT INTO promotion_heads'))
    assert full<insert<sql.index('COMMIT')
    store.close()


@pytest.mark.parametrize('digest, expected', [('next', True), ('missing', False)])
def test_idempotent_activation_leaves_writer_clean_for_durable_trunk_stage(tmp_path, digest, expected):
    store = BackboneStore(str(tmp_path / 'store.db'))
    try:
        assert store.propose_assignment('run', 'next', 'base', 1, '{}', 1.)[0]
        assert store.activate_assignment('run', 'next')
        assert not store._db.in_transaction
        assert store.activate_assignment('run', digest) is expected
        assert not store._db.in_transaction
        assert store.trunk_version_stage(
            'run', 0, 1, term=1, kind='UPDATE', digest='next', prev_digest='base',
            blob_cid='', blob_bytes=0, record_json='{}', record_hash='record', now=2.,
        ) == 'staged'
        assert not store._db.in_transaction
    finally:
        store.close()


def test_activation_exception_rolls_back_first_update(tmp_path):
    store = BackboneStore(str(tmp_path / 'store.db'))
    try:
        assert store.propose_assignment('run', 'next', 'base', 1, '{}', 1.)[0]
        # Fail the second UPDATE after the pending row has become active.
        store._db.execute("""
            CREATE TRIGGER fail_activation BEFORE UPDATE ON owner_assignments
            WHEN NEW.status = 'superseded'
            BEGIN SELECT RAISE(ABORT, 'injected'); END
        """)
        with store._db:
            store._db.execute(
                'INSERT INTO owner_assignments VALUES (?,?,?,?,?,?,?)',
                ('run', 'old', '', 0, 'active', '{}', 0.),
            )
        import sqlite3
        with pytest.raises(sqlite3.IntegrityError, match='injected'):
            store.activate_assignment('run', 'next')
        assert not store._db.in_transaction
        assert store._db.execute(
            "SELECT status FROM owner_assignments WHERE digest='next'"
        ).fetchone() == ('pending',)
    finally:
        store.close()


def test_empty_cleanup_leaves_writer_clean(tmp_path):
    store = BackboneStore(str(tmp_path / 'store.db'))
    try:
        store.cleanup()
        assert not store._db.in_transaction
    finally:
        store.close()
