import hashlib
from tests.runtime.final_auth_fixture import terminal_auth
from types import SimpleNamespace
from mesh.runtime.model_export_final import ack_key,receipt_key,encoded,sign_record
from ops.fleet.owner_failover import OwnerSupervisor


def supervisor(tmp_path,heads):
    obj=object.__new__(OwnerSupervisor)
    obj.plan={'run_id':'run','generation':'generation'};obj.output=tmp_path;obj.legacy=False
    obj._heads_for=lambda keys:{key:heads[key] for key in keys if key in heads}
    obj._status=lambda value:value;obj.alarm=lambda *args,**kwargs:None
    obj.cfg=SimpleNamespace(hold_max_s=3600,stall_after_s=600,stall_steps=24)
    return obj


def test_verified_final_ack_stops_supervision_and_survives_restart(tmp_path):
    assignment={'assignment_digest':'assignment','assignment_revision':0}
    heads={};hashes={}
    for n in (0,1):
        row=dict(writer_term=1,schema='model_export_final_receipt_v1',run_id='run',generation='generation',
                 node_id=n,owner_drained=True,completed_step=5000-n*2000,**assignment)
        key=receipt_key('run','generation',n,assignment_digest='assignment')
        row=sign_record(key,row)
        heads[key]=row
        hashes[str(n)]=hashlib.sha256(encoded(row).encode()).hexdigest()
    ack=dict(writer_term=1,schema='model_export_final_ack_v1',run_id='run',generation='generation',
             verified=True,degraded=False,artifact='/archive/final',sha256='verified-sha',receipt_sha256=hashes,**assignment)
    key=ack_key('run','generation','assignment');ack=sign_record(key,ack)
    heads[key]=ack
    obj=supervisor(tmp_path,heads)
    result=obj._completed_export({'required':[0,1]},assignment,None,100.)
    assert result['phase']=='complete'
    # No live owner processes/relay are needed after the verified terminal
    # outcome. Restarted coordinator must never enter adoption or lease code.
    restarted=supervisor(tmp_path,{})
    assert restarted.tick()['verified_final_export']==ack


def test_missing_owner_receipt_cannot_end_run(tmp_path):
    assignment={'assignment_digest':'assignment','assignment_revision':0}
    ack=dict(writer_term=1,schema='model_export_final_ack_v1',run_id='run',generation='generation',
             verified=True,degraded=False,artifact='/archive/final',sha256='sha',receipt_sha256={},**assignment)
    key=ack_key('run','generation','assignment')
    obj=supervisor(tmp_path,{key:sign_record(key,ack)})
    assert obj._completed_export({'required':[0,1]},assignment,None,100.) is None
    assert not (tmp_path/'run_complete.json').exists()


def test_only_present_terminal_owner_exempt_from_long_hold_stall(tmp_path):
    obj=supervisor(tmp_path,{})
    record=dict(changed_at=0.,hold={'kind':'terminal_export','age_s':8000},hold_first_seen_at=0.,
                terminal_export_present=True,fleet_median=5000,fleet_median_at_change=1000)
    assert obj._stall_verdict(0,0,8000.,record) is None
    record['terminal_export_present']=False
    assert obj._stall_verdict(0,0,8000.,record)['fleet_advanced']==4000
