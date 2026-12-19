from types import SimpleNamespace
from ops.fleet.owner_failover import OwnerSupervisor,KIND_CHECKPOINT


def supervisor(rows):
    obj=object.__new__(OwnerSupervisor)
    obj.plan={'run_id':'run','generation':'generation'}
    obj.cfg=SimpleNamespace(probe_workers=2,finality_sources=(KIND_CHECKPOINT,))
    obj.probe=lambda node:rows[node]
    obj.alarm=lambda *args,**kwargs:None
    return obj


def test_finality_selects_wave_not_local_step_and_uses_affected_owners_capture():
    wave=dict(run_id='run',generation='generation',wave_id=6000,final_cid='verified-cut',
              phase='RELEASE',owner_steps={'0':5000,'1':3000})
    rows={0:dict(reachable=True,latest_step=5000,checkpoint_wave=wave,commit_slots=[0,1]),
          1:dict(reachable=True,latest_step=3000,checkpoint_wave=wave,commit_slots=[0,1])}
    obj=supervisor(rows)
    assert obj._checkpoint_finality([0,1])==(3000,[0,1],[0,1])
    final=obj._finality_step([0,1],slot=1,base=SimpleNamespace(node_of=lambda slot:slot,activation_step=0),rows=[],now=0.)
    assert final['step']==3000 and final['checkpoint_wave']['wave_id']==6000


def test_conflicting_final_certificates_never_fall_back_to_local_steps():
    common=dict(run_id='run',generation='generation',wave_id=6000,phase='RELEASE',owner_steps={'0':5000,'1':3000})
    rows={n:dict(reachable=True,latest_step=5000+n,checkpoint_wave=dict(common,final_cid=str(n))) for n in (0,1)}
    assert supervisor(rows)._checkpoint_finality([0,1])==(0,None,[])
