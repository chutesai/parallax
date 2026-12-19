"""Real relay startup rendezvous: staggered owners cannot commit a subset."""
import concurrent.futures
import time
import torch
import pytest
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).parent))
from test_backbone_dual_deadline import DualDeadlineFleet
from mesh.runtime.backbone.client import BackboneRDACollective, BackboneError


def test_sixteen_staggered_owners_share_one_complete_manifest_round(monkeypatch):
    monkeypatch.setenv('MESH_BACKBONE_LIVE_COMMIT_GRACE_S','0')
    monkeypatch.setenv('MESH_BACKBONE_LIVE_COMMIT_EXTEND_S','0')
    fleet=DualDeadlineFleet(['a','b'],world_size=128,accept_s=0.15,commit_s=0.15)
    for service in fleet.servicers.values():service.config.manifest_deadline_s=8.0
    namespace='-manifest-fresh-g0-owners16'
    def gather(collective):
        own=torch.tensor([collective._rank],dtype=torch.int64)
        outputs=[torch.zeros_like(own) for _ in range(16)]
        collective.all_gather(outputs,own,round_tag='len')
        packet=torch.tensor([collective._rank,7,9],dtype=torch.uint8)
        packets=[torch.zeros_like(packet) for _ in range(16)]
        collective.all_gather(packets,packet,round_tag='payload')
        assert [p.tolist() for p in packets]==[[n,7,9] for n in range(16)]
        return [int(x) for x in outputs]
    try:
        conn=fleet.connect(0,'a',node_id=0,node_count=16)
        first=BackboneRDACollective(conn,world_size=16,rank=0,deadline_s=12,round_namespace=namespace)
        with concurrent.futures.ThreadPoolExecutor(max_workers=16) as pool:
            early=pool.submit(gather,first)
            time.sleep(0.7) # > four ordinary round deadlines, only n0 exists
            key=first.round_key_for_tag('len')
            active=[fleet.round_state(r,key) for r in ('a','b')]
            assert any(r is not None for r in active)
            assert all(r is None or r.committed is None for r in active)
            assert not early.done()
            pending=[]
            for n in range(1,16):
                c=fleet.connect(n*8,'a' if n%2==0 else 'b',node_id=n,node_count=16)
                coll=BackboneRDACollective(c,world_size=16,rank=n,deadline_s=12,round_namespace=namespace)
                pending.append(pool.submit(gather,coll))
            assert early.result(timeout=15)==list(range(16))
            assert all(f.result(timeout=15)==list(range(16)) for f in pending)
        # Lost-reply retry must recover this same committed phase, not rotate rN.
        assert gather(first)==list(range(16))
        wrong=torch.tensor([999],dtype=torch.int64)
        with pytest.raises(BackboneError,match='manifest retry differs'):
            first.all_gather([torch.zeros_like(wrong) for _ in range(16)],wrong,round_tag='len')
        for service in fleet.servicers.values():
            assert service._lane_deadlines_s('ordinary-live-gather','gather')==(0.15,0.15)
    finally:fleet.close()


def test_missing_owner_expires_without_partial_result(monkeypatch):
    monkeypatch.setenv('MESH_BACKBONE_LIVE_COMMIT_GRACE_S','999')
    fleet=DualDeadlineFleet(['a'],world_size=16,accept_s=0.1,commit_s=0.1)
    fleet.servicers['a'].config.manifest_deadline_s=0.4
    try:
        c=fleet.connect(0,'a',node_id=0,node_count=2)
        coll=BackboneRDACollective(c,world_size=2,rank=0,deadline_s=1,round_namespace='-manifest-expire-g0-owners2')
        with pytest.raises((BackboneError,TimeoutError)):
            coll.all_gather([torch.zeros(1),torch.zeros(1)],torch.ones(1),round_tag='len')
        rnd=fleet.round_state('a',coll.round_key_for_tag('len'))
        assert rnd.committed is None
        assert rnd.fenced
        assert rnd.deadline-rnd.created_at<0.6 # manifest never receives live grace
    finally:fleet.close()


def test_manifest_cannot_underdeclare_the_owner_cohort():
    fleet=DualDeadlineFleet(['a'],world_size=16,accept_s=0.1,commit_s=0.1)
    try:
        c=fleet.connect(0,'a',node_id=0,node_count=2)
        coll=BackboneRDACollective(c,world_size=1,rank=0,deadline_s=1,
                                  round_namespace='-manifest-wrong-g0-owners1')
        with pytest.raises(BackboneError,match='owner cohort differs'):
            coll.all_gather([torch.zeros(1)],torch.ones(1),round_tag='len')
    finally:fleet.close()
