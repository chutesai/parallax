"""Directory mutation and decode parity, including uncooperative writers."""
import os
import time
from pathlib import Path

from mesh.runtime.backbone.shm_index import ShmDirIndex
from tests.runtime.test_state_shm_handoff import _artifact, _mesh_stub


def names(index):
    return {p.name for p in index.paths()}


def test_external_add_remove_rename_matches_glob(tmp_path):
    index = ShmDirIndex(tmp_path)
    for i in range(40):
        p = tmp_path / f'{i}.bin'
        p.write_bytes(b'x')
        assert names(index) == {p.name for p in tmp_path.glob('*.bin')}
        q = p.with_name(f'.renamed-{i}.bin')
        p.rename(q)
        assert not index.lookup(p.name)
        assert index.lookup(q.name)
        assert names(index) == {p.name for p in tmp_path.glob('*.bin')}
        q.unlink()
        assert not index.lookup(q.name)
        assert names(index) == set()


def test_mutation_during_scan_invalidates_snapshot(tmp_path, monkeypatch):
    index = ShmDirIndex(tmp_path)
    (tmp_path / 'old.bin').touch()
    scan = os.scandir
    class RacingScan:
        def __enter__(self):
            with scan(tmp_path) as entries:
                snapshot = list(entries)
            (tmp_path / 'old.bin').unlink()
            (tmp_path / 'new.bin').touch()
            return iter(snapshot)
        def __exit__(self, *args):
            pass
    with monkeypatch.context() as patch:
        patch.setattr(os, 'scandir', lambda _: RacingScan())
        assert names(index) == set()  # deleted snapshot entry is never returned
    assert names(index) == {'new.bin'}


def test_unchanged_directory_does_not_scan(tmp_path, monkeypatch):
    (tmp_path / 'x.bin').touch()
    now = tmp_path.stat().st_mtime_ns + 100_000_000
    monkeypatch.setattr(time, 'time_ns', lambda: now)
    index = ShmDirIndex(tmp_path)
    assert names(index) == {'x.bin'}
    monkeypatch.setattr(os, 'scandir', lambda _: (_ for _ in ()).throw(AssertionError('scan')))
    assert names(index) == {'x.bin'}
    assert index.lookup('x.bin')


def test_same_tick_external_write_is_seen_on_next_scan(tmp_path, monkeypatch):
    (tmp_path / 'first.bin').write_bytes(b'x')
    stamp = tmp_path.stat()
    stat = Path.stat
    monkeypatch.setattr(Path, 'stat', lambda path, *a, **kw:
                        stamp if path == tmp_path else stat(path, *a, **kw))
    monkeypatch.setattr(time, 'time_ns', lambda: stamp.st_mtime_ns + 1_000_000)
    index = ShmDirIndex(tmp_path)
    assert names(index) == {'first.bin'}
    # An external writer does not call note(), and both directory timestamps
    # remain unchanged within the simulated filesystem tick.
    (tmp_path / 'second.bin').write_bytes(b'x')
    assert names(index) == {'first.bin', 'second.bin'}


def test_decode_external_writes_after_initial_scan(tmp_path):
    mesh = _mesh_stub(tmp_path, leader=False)
    mesh._shm_scan()
    for key in ('first', 'second'):
        art = _artifact(key)
        p = tmp_path / f'{art.manifest.idempotency_key}.bin'
        temp = tmp_path / 'temp'
        temp.write_bytes(art.to_bytes())
        temp.replace(p)
        mesh._shm_scan()
        p.unlink()
        mesh._shm_scan()
    assert mesh._controller.received == ['first', 'second']


def test_replaced_and_rewritten_files_have_current_mtime(tmp_path):
    index = ShmDirIndex(tmp_path)
    path = tmp_path / 'x.bin'
    path.touch()
    old = index.entries()[0][1]
    os.utime(path, ns=(old + 1000000, old + 1000000))
    assert index.entries() == [(path, old + 1000000)]
    (tmp_path / 'temp').touch()
    (tmp_path / 'temp').replace(path)
    assert index.entries() == [(path, path.stat().st_mtime_ns)]
    path.unlink()
    assert index.entries() == []


def test_mail_gaps_and_numeric_order_remain_glob_compatible(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from mesh.runtime.backbone import client as client_mod
    from mesh.runtime.backbone.client import BackboneExpertMesh, _mail_encode
    # Exact (stamp-validated) snapshots: the bounded-staleness knobs are
    # exercised in test_shm_hot_path_cost.py.
    monkeypatch.setattr(client_mod, "_SHM_STAGED_MAX_AGE_S", 0.0)
    from mesh.runtime.backbone import backbone_pb2 as pb
    mesh = object.__new__(BackboneExpertMesh)
    mesh._mail_shm_dir = tmp_path
    mesh._mail_shm_seen = set()
    mesh._cursor = 0
    mesh.conn = SimpleNamespace(composer_id=7, record=lambda *a: None)
    for seq in (10, 0, 2):
        (tmp_path / f'mail-7-{seq}.bin').write_bytes(_mail_encode(pb.Header(), b'x', seq))
    assert [row[0] for row in mesh._scan_poll_mail()] == [0, 2, 10]
    assert mesh._sibling_staged_through(7, 0) == 0
    (tmp_path / 'mail-7-1.bin').write_bytes(_mail_encode(pb.Header(), b'x', 1))
    assert [row[0] for row in mesh._scan_poll_mail()] == [1]
    assert mesh._sibling_staged_through(7, 0) == 2
