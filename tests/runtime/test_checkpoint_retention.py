import json
import struct
from pathlib import Path
from types import SimpleNamespace
import pytest
import torch
from mesh.runtime.checkpoint_retention import reclaim_before_save,validate_rank
from mesh.runtime.checkpoint_capacity import structural_cut
from tests.runtime.test_checkpoint_capacity import cut


def test_retention_preserves_committed_newer_and_sibling_runs(tmp_path):
    root=tmp_path/'active';other=tmp_path/'rollback';cut(other,1)
    for step in (1,2,3):cut(root,step)
    out=reclaim_before_save(root,committed_step=2,writers_quiesced=True,validator=lambda *args:True)
    assert len(out['removed'])==25
    assert structural_cut(root,1) is None
    assert structural_cut(root,2) and structural_cut(root,3) and structural_cut(other,1)


def test_missing_commit_or_invalid_retained_cut_never_deletes(tmp_path):
    cut(tmp_path,1);cut(tmp_path,2)
    assert not reclaim_before_save(tmp_path,committed_step=None,writers_quiesced=True)['removed']
    assert not reclaim_before_save(tmp_path,committed_step=3,writers_quiesced=True)['removed']
    with pytest.raises(ValueError):reclaim_before_save(tmp_path,committed_step=2,writers_quiesced=True,validator=lambda *a:False)
    assert structural_cut(tmp_path,1) and structural_cut(tmp_path,2)


def real_pair(root,step=2):
    path=root/f'stepckpt_r0_{step:07d}.pt';nonce='a'*32
    index={'x':{'dtype':'float32','shape':[1],'offset':0,'nbytes':4}}
    encoded=json.dumps(index).encode()
    Path(str(path)+'.fastblob').write_bytes(b'MESHFASTSHARD1\n'+struct.pack('<Q',len(encoded))+encoded+struct.pack('<f',1.)+nonce.encode())
    torch.save(dict(completed_step=step,model={'x':('__FAST_TENSOR__','x')},optimizer={'step':1},rng_state={'x':1},federated_relora={'owned_masters':[{'x':('__FAST_TENSOR__','x')}],'optimizer':{'step':1}},__fast_pair_nonce__=nonce),path)
    return path


def test_actual_pair_validator_rejects_truncation_and_missing_tensor(tmp_path):
    path=real_pair(tmp_path)
    assert validate_rank(path,0,2)
    blob=Path(str(path)+'.fastblob');blob.write_bytes(blob.read_bytes()[:-1])
    with pytest.raises(ValueError,match='truncated'):validate_rank(path,0,2)
    path=real_pair(tmp_path)
    data=torch.load(path,weights_only=False);data['model']['x']=('__FAST_TENSOR__','missing');torch.save(data,path)
    with pytest.raises(ValueError,match='unresolved'):validate_rank(path,0,2)


def test_capacity_reclaims_only_when_needed_and_rechecks_actual_space(tmp_path,monkeypatch):
    import mesh.runtime.checkpoint_capacity as capacity
    import mesh.runtime.checkpoint_retention as retention
    from mesh.runtime.checkpoint_save_guard import check_capacity
    for step in (1,2):cut(tmp_path,step)
    monkeypatch.setattr(retention,'validate_rank',lambda *a:True)
    monkeypatch.setattr(capacity.os,'statvfs',lambda p:SimpleNamespace(f_bavail=0 if structural_cut(tmp_path,1) else 100000,f_frsize=1,f_favail=1000,f_files=1000))
    out=check_capacity(tmp_path,reserve_bytes=0,reclaim_same_run=True,committed_step=2,writers_quiesced=True)
    assert out['can_save'] and out['reclamation']['removed']
    assert structural_cut(tmp_path,2)


def test_pair_validator_accepts_v2_zero_ranges_aliases_and_rejects_bad_alias(tmp_path):
    path=tmp_path/'stepckpt_r0_0000002.pt';nonce='b'*32
    index={'x':{'dtype':'float32','shape':[1],'offset':0,'nbytes':0,'raw_nbytes':4,'encoding':'zero_blocks_v1','nonzero_ranges':[]},
           'y':{'dtype':'float32','shape':[1],'offset':0,'nbytes':0,'raw_nbytes':4,'encoding':'alias_v1','alias':'x'}}
    def write():
        encoded=json.dumps(index).encode();Path(str(path)+'.fastblob').write_bytes(b'MESHFASTSHARD2\n'+struct.pack('<Q',len(encoded))+encoded+nonce.encode())
    torch.save(dict(completed_step=2,model={'x':('__FAST_TENSOR__','x'),'y':('__FAST_TENSOR__','y')},optimizer={'step':1},rng_state={'x':1},federated_relora={'owned_masters':[{'x':('__FAST_TENSOR__','x')}],'optimizer':{'step':1}},__fast_pair_nonce__=nonce),path)
    write();assert validate_rank(path,0,2)
    index['y']['alias']='future';write()
    with pytest.raises(ValueError,match='alias'):validate_rank(path,0,2)
