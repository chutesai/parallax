import copy
import hashlib
import json
import pytest
import torch
from mesh.runtime.indexer_faa import (
    FAAConfig,initialize_state,make_packet,apply_round,encode_packet,decode_packet,
    encode_state,decode_state,published_weights,validate_state,
)
from mesh.optim.muon import BatchedMuon,MuonParameterSpec,MuonParameterPlan,MuonUnitSpec


def initial(config=None):
    torch.manual_seed(73)
    return initialize_state({'q':torch.randn(3,7),'k':torch.randn(7,2)},run_id='r',generation='g',config=config)


def packet(state,node,mean,count=1,identifier=None):
    counts={n:count for n in state['weights']} if not isinstance(count,dict) else count
    grads={n:torch.full_like(t,float(mean))*counts[n] for n,t in state['weights'].items()}
    return make_packet(state,node_id=node,packet_id=identifier or str(node),gradient_sums=grads,query_counts=counts)


def project_optimizer(state):
    parameters={n:torch.nn.Parameter(t.clone()) for n,t in state['weights'].items()}
    specs=tuple(MuonParameterSpec(n,p,(MuonUnitSpec(0,p.shape[0],'full',n),),'indexer') for n,p in parameters.items())
    config=FAAConfig(**state['config'])
    engine=BatchedMuon(MuonParameterPlan(specs,'all',1,()),
        outer_param_groups=[dict(params=list(parameters.values()),lr=config.lr,weight_decay=config.weight_decay)],
        parameter_group_indices={id(p):0 for p in parameters.values()},lr_multiplier=1.,routed_expert_lr_multiplier=1.,
        momentum=config.momentum,nesterov=config.nesterov,ns_steps=config.ns_steps,variant='scaled_muon',
        normuon_beta2=.95,normuon_eps=1e-8,momentum_dtype='fp32',state_block_size=256,
        max_batch_elements=1000000,telemetry_every=0)
    return parameters,engine


@pytest.mark.parametrize('nesterov',[False,True])
def test_one_update_matches_actual_project_muon_unequal_query_cohort(nesterov):
    state=initial(FAAConfig(lr=.002,momentum=.9,nesterov=nesterov,weight_decay=.1))
    params,reference=project_optimizer(state)
    for step in range(3):
        p1=packet(state,0,.1+step,{'q':2,'k':4})
        p2=packet(state,1,-.2-step,{'q':6,'k':2})
        for name,p in params.items():
            p.grad=(p1['gradient_sums'][name]+p2['gradient_sums'][name])/(p1['query_counts'][name]+p2['query_counts'][name])
        reference.step()
        state,receipt=apply_round(state,[p2,p1],round_id='step'+str(step))
        for name,p in params.items():
            torch.testing.assert_close(state['weights'][name],p,rtol=2e-6,atol=2e-7)
            torch.testing.assert_close(state['momentum'][name],reference.state[p]['muon_momentum'],rtol=2e-6,atol=2e-7)
        assert receipt['optimizer_step']==step+1 and receipt['query_counts']=={'q':8,'k':6}


def test_packet_order_duplicate_retry_and_serialized_restore_are_identical():
    state=initial();before=encode_state(state)
    a,b=packet(state,0,1,2),packet(state,1,-1,5)
    out,receipt=apply_round(state,[b,a,a],round_id='one')
    other,_=apply_round(state,[a,b],round_id='one')
    assert encode_state(other)==encode_state(out)
    assert encode_state(state)==before
    replay,again=apply_round(decode_state(encode_state(out)),[a,b],round_id='one')
    assert encode_state(replay)==encode_state(out) and receipt==again
    next_packet=packet(out,2,2,3)
    expected,_=apply_round(out,[next_packet],round_id='two')
    restored,_=apply_round(decode_state(encode_state(out)),[decode_packet(encode_packet(next_packet))],round_id='two')
    assert encode_state(expected)==encode_state(restored)
    with pytest.raises(ValueError,match='conflicting FAA round'):
        apply_round(out,[a],round_id='one')
    with pytest.raises(ValueError):apply_round(out,[a,b],round_id='two')


def test_bf16_anchor_is_exact_while_fp32_master_and_momentum_survive_roundtrip():
    state=initial();state['weights']['q'][0,0]=1.00001
    from mesh.runtime.indexer_faa import published_weights_sha256
    state['base_weights_sha256']=published_weights_sha256(state)
    restored=decode_state(encode_state(state))
    assert restored['weights']['q'][0,0].item()==state['weights']['q'][0,0].item()
    assert published_weights(state)['q'][0,0].item()==1.
    p=packet(state,0,1)
    p['base_weights_sha256']='a'*64
    with pytest.raises(ValueError,match='anchor|base_weights'):apply_round(state,[p],round_id='a')


@pytest.mark.parametrize('mutation',[
    lambda p:p.update(generation='foreign'), lambda p:p.update(base_version=99),
    lambda p:p['query_counts'].update(q=-1),lambda p:p['query_counts'].update(q=float('nan')),
    lambda p:p['query_counts'].update(q=.5),lambda p:p['gradient_sums']['q'].fill_(float('inf')),
    lambda p:p['gradient_sums'].update(q=torch.ones(1,1)),lambda p:p['gradient_sums'].pop('q'),
    lambda p:p['query_counts'].update(q=0),lambda p:p.update(schema='wrong'),
])
def test_invalid_packet_cannot_mutate_canonical_state(mutation):
    state=initial();before=encode_state(state);p=packet(state,0,1)
    mutation(p)
    with pytest.raises(ValueError):apply_round(state,[p],round_id='one')
    assert before==encode_state(state)


def test_conflicting_duplicate_and_multiple_packets_per_node_refused():
    state=initial();a=packet(state,0,1);b=packet(state,1,2,identifier='0')
    with pytest.raises(ValueError,match='conflicting duplicate'):apply_round(state,[a,b],round_id='one')
    with pytest.raises(ValueError,match='one packet per node'):
        apply_round(state,[a,packet(state,0,1,identifier='other')],round_id='one')


def test_zero_query_layer_preserves_weights_and_momentum_other_layer_progresses():
    state=initial();state['momentum']['q'].fill_(3)
    p=packet(state,0,1,{'q':0,'k':10})
    out,receipt=apply_round(state,[p],round_id='one')
    assert torch.equal(out['weights']['q'],state['weights']['q'])
    assert torch.equal(out['momentum']['q'],state['momentum']['q'])
    assert not torch.equal(out['weights']['k'],state['weights']['k'])
    with pytest.raises(ValueError,match='no auxiliary queries'):
        apply_round(state,[packet(state,0,0,0)],round_id='one')


def test_exactly_cancelled_gradient_is_not_lost_or_fabricated():
    state=initial(FAAConfig(weight_decay=0))
    a,b=packet(state,0,1,4),packet(state,1,-1,4)
    out,receipt=apply_round(state,[a,b],round_id='one')
    assert receipt['gradient_norm']==receipt['update_norm']==0
    assert receipt['optimizer_step']==1 and receipt['query_counts']['q']==8
    assert all(torch.equal(state['weights'][n],out['weights'][n]) for n in state['weights'])


def test_wire_corruption_duplicate_keys_and_nonfinite_durable_state_refused():
    state=initial();wire=encode_state(state)
    bad=wire[:-1]+bytes([wire[-1]^1])
    with pytest.raises(ValueError,match='checksum'):decode_state(bad)
    with pytest.raises(ValueError,match='duplicate'):
        decode_state(b'{"schema":"indexer_faa_state_v1","schema":"indexer_faa_state_v1"}\n')
    with pytest.raises(ValueError):decode_packet(wire)
    state['momentum']['q'][0,0]=float('nan')
    with pytest.raises(ValueError,match='finite'):encode_state(state)


def test_canonical_state_packs_existing_absolute_bundle_without_model_allocation():
    from mesh.runtime.indexer_faa import state_to_bundle
    from mesh.runtime.indexer_bundle import parse_header,FACTOR_NAMES
    weights={'layer.'+name+'.weight':torch.randn(3,4) for name in FACTOR_NAMES}
    state=initialize_state(weights,run_id='r',generation='g',version=4)
    bundle=state_to_bundle(state,term=2,source_step=500)
    header,offset=parse_header(bundle)
    assert header['term']==2 and header['step']==4 and header['source_step']==500
    assert header['dtype']=='torch.bfloat16'
    assert len(bundle)-offset==4*3*4*2


def test_corrupt_durable_receipt_cannot_forge_idempotent_round():
    state=initial();out,_=apply_round(state,[packet(state,0,1)],round_id='one')
    out['last_receipt']['version']=99
    with pytest.raises(ValueError,match='receipt state version'):encode_state(out)


def test_finite_fp32_master_cannot_publish_infinite_bf16_anchor():
    state = initial()
    state['weights']['q'][0, 0] = torch.finfo(torch.float32).max
    assert torch.isfinite(state['weights']['q']).all()
    with pytest.raises(ValueError, match='BF16 publication range'):
        encode_state(state)
    with pytest.raises(ValueError, match='BF16 publication range'):
        initialize_state({'q': state['weights']['q']}, run_id='r', generation='g')
