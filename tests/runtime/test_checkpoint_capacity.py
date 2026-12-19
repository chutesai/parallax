import errno
import json
from pathlib import Path
from types import SimpleNamespace
import pytest
from mesh.runtime.checkpoint_capacity import (capacity_plan,classify_storage_error,
    discard_aborted_attempt,assert_new_attempt,record_verified_cut,prune_verified_older,
    verify_manifest,safe_append_jsonl)


def cut(root,step,attempt='attempt',ranks=8):
    root.mkdir(parents=True,exist_ok=True)
    (root/f'.wave_attempt_{step:07d}').write_text(attempt)
    for rank in range(ranks):
        p=root/f'stepckpt_r{rank}_{step:07d}.pt';p.write_bytes(b'side')
        Path(str(p)+'.fastblob').write_bytes(b'x'*100)
        p.with_suffix('.done').write_text(attempt)


def test_capacity_requires_whole_next_wave_plus_reserve_and_inodes(tmp_path,monkeypatch):
    import mesh.runtime.checkpoint_capacity as c
    cut(tmp_path,1536)
    monkeypatch.setattr(c.os,'statvfs',lambda _:SimpleNamespace(f_bavail=1800,f_frsize=1,f_favail=100,f_files=1000))
    p=capacity_plan(tmp_path,reserve_bytes=1000,growth_factor=1)
    assert not p['can_save'] and p['required_bytes']==8*(4+100+7)+1000
    assert p['complete_steps']==[1536]
    p=capacity_plan(tmp_path,reserve_bytes=10,growth_factor=1,quota_remaining_bytes=800)
    assert not p['can_save'] and p['available_bytes']==800
    monkeypatch.setattr(c.os,'statvfs',lambda _:SimpleNamespace(f_bavail=10_000,f_frsize=1,f_favail=2,f_files=1000))
    assert capacity_plan(tmp_path,reserve_bytes=1)['reason']=='insufficient_inodes'


def test_unknown_first_wave_denies_without_explicit_estimate(tmp_path):
    assert capacity_plan(tmp_path)['reason']=='wave_size_unknown'
    assert capacity_plan(tmp_path,initial_wave_bytes=1,reserve_bytes=0)['estimated_wave_bytes']==2


def test_aborted_cleanup_preserves_last_complete_and_unknown_files(tmp_path):
    cut(tmp_path,1536)
    marker=tmp_path/'.wave_attempt_0003072';marker.write_text('aborted')
    pending=tmp_path/'stepckpt_r0_0003072.pt.fastblob.pending';pending.write_bytes(b'pending')
    unrelated=tmp_path/'user.tmp';unrelated.write_text('keep')
    with pytest.raises(ValueError):discard_aborted_attempt(tmp_path,3072,'aborted')
    with pytest.raises(ValueError):discard_aborted_attempt(tmp_path,3072,'wrong',writers_quiesced=True)
    result=discard_aborted_attempt(tmp_path,3072,'aborted',writers_quiesced=True)
    assert pending.name in result['removed'] and unrelated.exists()
    assert (tmp_path/'stepckpt_r7_0001536.pt').exists()
    with pytest.raises(ValueError,match='complete'):discard_aborted_attempt(tmp_path,1536,'attempt',writers_quiesced=True)


def test_abort_cleanup_rejects_symlink_before_deleting_anything(tmp_path):
    (tmp_path/'.wave_attempt_0003072').write_text('a')
    p=tmp_path/'stepckpt_r0_0003072.pt.pending';p.write_text('owned')
    target=tmp_path/'other';target.write_text('notours')
    (tmp_path/'stepckpt_r1_0003072.pt.pending').symlink_to(target)
    with pytest.raises(ValueError):discard_aborted_attempt(tmp_path,3072,'a',writers_quiesced=True)
    assert p.exists() and target.read_text()=='notours'


def test_existing_attempt_never_overwritten(tmp_path):
    assert assert_new_attempt(tmp_path,1536)
    (tmp_path/'stepckpt_r0_0001536.pt.tmp').write_text('partial')
    with pytest.raises(FileExistsError):assert_new_attempt(tmp_path,1536)


def test_prune_only_after_new_whole_cut_verified(tmp_path):
    cut(tmp_path,1536,'old');cut(tmp_path,3072,'new')
    validate=lambda p,r,s:True
    record_verified_cut(tmp_path,1536,validate)
    with pytest.raises(FileNotFoundError):prune_verified_older(tmp_path,3072)
    record_verified_cut(tmp_path,3072,validate)
    (tmp_path/'stepckpt_r7_0003072.pt.fastblob').write_bytes(b'corrupt')
    with pytest.raises(ValueError):prune_verified_older(tmp_path,3072)
    assert (tmp_path/'stepckpt_r0_0001536.pt').exists()
    (tmp_path/'stepckpt_r7_0003072.pt.fastblob').write_bytes(b'x'*100)
    result=prune_verified_older(tmp_path,3072)
    assert result['removed'] and not (tmp_path/'stepckpt_r0_0001536.pt').exists()
    assert all((tmp_path/f'stepckpt_r{r}_0003072.pt').exists() for r in range(8))


def test_incomplete_rank_or_failed_validator_cannot_authorize_prune(tmp_path):
    cut(tmp_path,1536)
    with pytest.raises(ValueError):record_verified_cut(tmp_path,1536,lambda *a:False)
    (tmp_path/'stepckpt_r7_0001536.done').write_text('other_attempt')
    with pytest.raises(ValueError):record_verified_cut(tmp_path,1536,lambda *a:True)


def test_chained_torch_capacity_error_distinguished_from_unknown_writer_error():
    root=OSError(errno.EDQUOT,'disk quota exceeded')
    error=RuntimeError('unexpected pos');error.__context__=root
    assert classify_storage_error(error)=='capacity'
    assert classify_storage_error(RuntimeError('PytorchStreamWriter failed writing file data/123'))=='write_failure'
    assert classify_storage_error(ValueError('bad model shape')) is None


def test_metrics_enospc_is_nonfatal_but_programming_error_is_not(tmp_path,monkeypatch):
    def full(*a,**k):raise OSError(errno.ENOSPC,'disk full')
    monkeypatch.setattr(Path,'open',full)
    assert not safe_append_jsonl(tmp_path/'metrics.jsonl',{'step':1})
    with pytest.raises(TypeError):safe_append_jsonl(tmp_path/'metrics.jsonl',{'bad':object()})


def test_verified_offload_keeps_source_and_refuses_same_device_eviction(tmp_path):
    from mesh.runtime.checkpoint_capacity import offload_verified_cut,evict_verified_offloaded_cut
    source=tmp_path/'source';target=tmp_path/'offload';cut(source,1536)
    manifest=record_verified_cut(source,1536,lambda *args:True)
    result=offload_verified_cut(source,target,1536)
    assert result['verified'] and verify_manifest(target,manifest)
    assert (source/'stepckpt_r7_0001536.pt').exists()
    with pytest.raises(ValueError,match='independent storage'):
        evict_verified_offloaded_cut(source,target,1536,writers_quiesced=True)
    assert (source/'stepckpt_r7_0001536.pt').exists()
