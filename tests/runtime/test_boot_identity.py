import concurrent.futures
import inspect
import os
from pathlib import Path
import pytest
from mesh.runtime.boot_identity import boot_id


@pytest.fixture
def paths(tmp_path):
    shm=tmp_path/'shm';shm.mkdir()
    ns=tmp_path/'ns';ns.symlink_to('pid:[123]')
    proc=tmp_path/'stat';proc.write_text('1 (init with spaces) '+ ' '.join(['S']+['0']*18+['456']+['0']*5))
    mounts=tmp_path/'mountinfo';mounts.write_text(f'1 0 0:1 / {shm} rw - tmpfs tmpfs rw\n')
    return dict(sys_uuid=str(tmp_path/'uuid'),proc_self_ns_pid=str(ns),proc1stat=str(proc),shm_dir=str(shm),mountinfo=str(mounts))


def test_kernel_uuid_without_fallback(paths):
    value='12345678-1234-1234-1234-123456789abc';Path(paths['sys_uuid']).write_text(value)
    assert boot_id(**paths)==value
    assert not list(Path(paths['shm_dir']).iterdir())


def test_nonce_survives_uuid_repair(paths):
    first=boot_id(**paths)
    assert first.startswith('mesh-tmpfs:') and len(first.split(':')[1])==64
    Path(paths['sys_uuid']).write_text('12345678-1234-1234-1234-123456789abc')
    assert boot_id(**paths)==first


def test_namespace_init_restart_and_tmpfs_reboot_change_identity(paths):
    old=boot_id(**paths);ns=Path(paths['proc_self_ns_pid']);ns.unlink();ns.symlink_to('pid:[456]')
    fresh=boot_id(**paths);assert fresh!=old
    stat=Path(paths['proc1stat']);stat.write_text(stat.read_text().replace('456','789'))
    newer=boot_id(**paths);assert newer not in (old,fresh)
    for path in Path(paths['shm_dir']).iterdir():path.unlink()
    assert boot_id(**paths) not in (old,fresh,newer)


def test_concurrent_initializers_share_one_complete_nonce(paths):
    with concurrent.futures.ThreadPoolExecutor(16) as pool:
        values=list(pool.map(lambda _:boot_id(**paths),range(64)))
    assert len(set(values))==1


def test_concurrent_creation_uses_exclusive_create_then_checked_lookup(paths,monkeypatch):
    actual=os.open
    def open_checked(path,flags,*args,**kwargs):
        if str(path).endswith('.nonce.lock') and flags & os.O_CREAT:
            assert flags & os.O_EXCL, 'lock creation must be an atomic exclusive election'
        return actual(path,flags,*args,**kwargs)
    monkeypatch.setattr(os,'open',open_checked)
    with concurrent.futures.ThreadPoolExecutor(16) as pool:
        values=list(pool.map(lambda _:boot_id(**paths),range(64)))
    assert len(set(values))==1


def test_repeated_concurrent_initialization_never_exposes_partial_nonce(paths):
    # The prior shared O_CREAT call failed intermittently on APFS within this
    # workload. Fresh names exercise creation rather than only cached opens.
    root=Path(paths['shm_dir']).resolve()
    with concurrent.futures.ThreadPoolExecutor(16) as pool:
        for iteration in range(100):
            shm=root/str(iteration);shm.mkdir()
            mount=shm/'mountinfo'
            mount.write_text(f'1 0 0:1 / {shm} rw - tmpfs tmpfs rw\n')
            options=dict(paths,shm_dir=str(shm),mountinfo=str(mount))
            values=list(pool.map(lambda _:boot_id(**options),range(64)))
            assert len(set(values))==1


@pytest.mark.parametrize('tamper',['filesystem','corrupt','symlink','permissions'])
def test_fallback_refuses_untrusted_state(paths,tamper):
    if tamper=='filesystem':
        path=Path(paths['mountinfo']);path.write_text(path.read_text().replace(' - tmpfs ',' - ext4 '))
    else:
        boot_id(**paths);nonce=next(Path(paths['shm_dir']).glob('*.nonce'))
        if tamper=='corrupt':nonce.write_text('broken')
        elif tamper=='permissions':nonce.chmod(0o644)
        else:
            nonce.unlink();nonce.symlink_to(Path(paths['sys_uuid']))
    with pytest.raises((RuntimeError,OSError)):boot_id(**paths)


def test_embedded_source_has_no_module_dependencies(paths):
    namespace={};exec(inspect.getsource(boot_id),namespace)
    assert namespace['boot_id'](**paths)==boot_id(**paths)


def test_empty_existing_nonce_is_not_silently_regenerated(paths):
    boot_id(**paths);nonce=next(Path(paths['shm_dir']).glob('*.nonce'));nonce.write_bytes(b'')
    with pytest.raises(RuntimeError,match='corrupt'):boot_id(**paths)


def test_world_readable_lock_is_refused(paths):
    boot_id(**paths);lock=next(Path(paths['shm_dir']).glob('*.lock'));lock.chmod(0o644)
    with pytest.raises(RuntimeError,match='unsafe'):boot_id(**paths)
