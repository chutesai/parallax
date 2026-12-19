"""Canonical, query-weighted indexer Muon FAA; one update per accepted cohort.

Numerics run on the lease holder, never in a relay RPC thread. Durable state uses
FP32 masters/momentum; the common gradient anchor is their published BF16 image.
The relay stores opaque checksummed bytes and fences the CAS separately.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import math
from collections import defaultdict

import torch
from mesh.optim.muon import newton_schulz_orthogonalize

STATE_SCHEMA = 'indexer_faa_state_v1'
PACKET_SCHEMA = 'indexer_faa_gradient_v1'
MAX_BYTES = 256 << 20
MAX_HEADER_BYTES = 1 << 20


@dataclass(frozen=True)
class FAAConfig:
    lr: float = 0.00045
    momentum: float = 0.95
    nesterov: bool = True
    ns_steps: int = 5
    weight_decay: float = 0.0
    quantization_guard: float = 4.0

    def validate(self):
        if not all(math.isfinite(float(x)) for x in (self.lr,self.momentum,self.weight_decay,self.quantization_guard)):
            raise ValueError('nonfinite Muon configuration')
        if self.lr <= 0 or not 0 <= self.momentum < 1 or self.weight_decay < 0 or self.lr*self.weight_decay >= 1:
            raise ValueError('invalid Muon configuration')
        if self.quantization_guard < 1:
            raise ValueError('invalid quantization guard')
        if type(self.nesterov) is not bool or type(self.ns_steps) is not int or not 1 <= self.ns_steps <= 20:
            raise ValueError('invalid Muon iteration configuration')
        return self


def _json(value):
    return json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()


def _id(value,label):
    if not isinstance(value,str) or not value or len(value)>256:
        raise ValueError('invalid '+label)
    return value


def _digest(value,label):
    if not isinstance(value,str) or len(value)!=64 or any(c not in "0123456789abcdef" for c in value):
        raise ValueError("invalid "+label)
    return value


def _integer(value,label):
    if type(value) is not int or value < 0 or value > (1<<53):
        raise ValueError('invalid '+label)
    return value


def _tensors(values,label, *, shapes=None):
    if not isinstance(values,dict) or not values or len(values)>256:
        raise ValueError('invalid '+label+' tensor map')
    if shapes is not None and set(values)!=set(shapes):
        raise ValueError(label+' factor coverage mismatch')
    total=0
    for name,t in values.items():
        _id(name,'factor name')
        if not isinstance(t,torch.Tensor) or t.ndim!=2 or min(t.shape)<1:
            raise ValueError(label+' requires nonempty matrix factors')
        if t.dtype!=torch.float32 or not bool(torch.isfinite(t).all()):
            raise ValueError(label+' requires finite FP32 tensors')
        if shapes is not None and tuple(t.shape)!=tuple(shapes[name]):
            raise ValueError(label+' factor shape mismatch')
        total+=t.numel()*4
    if total>MAX_BYTES//2:raise ValueError(label+' tensor budget exceeded')


def layout_hash(weights):
    return hashlib.sha256(_json([[n,list(weights[n].shape)] for n in sorted(weights)])).hexdigest()


def published_weights(state):
    """Exact BF16 gradient anchor; caller copies into stable graph buffers."""
    result = {n:t.detach().to(device='cpu',dtype=torch.bfloat16).contiguous() for n,t in state['weights'].items()}
    if any(not bool(torch.isfinite(t).all()) for t in result.values()):
        raise ValueError('canonical weights overflow the finite BF16 publication range')
    return result


def published_weights_sha256(state):
    h=hashlib.sha256(layout_hash(state['weights']).encode())
    for n,t in sorted(published_weights(state).items()):
        h.update(t.view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def initialize_state(weights, *, run_id, generation, version=0, config=None):
    _id(run_id,'run_id');_id(generation,'generation');_integer(version,'version')
    config=(config or FAAConfig()).validate()
    if not isinstance(weights,dict) or any(not isinstance(t,torch.Tensor) or not t.is_floating_point() for t in weights.values()):raise ValueError('weights must be floating tensor mapping')
    owned={n:t.detach().to(device='cpu',dtype=torch.float32).contiguous().clone() for n,t in weights.items()}
    _tensors(owned,'weights')
    state=dict(schema=STATE_SCHEMA,run_id=run_id,generation=generation,version=version,
               optimizer_step=0,config=asdict(config),layout_hash=layout_hash(owned),
               weights=owned,momentum={n:torch.zeros_like(t) for n,t in owned.items()},last_receipt=None)
    state['base_weights_sha256']=published_weights_sha256(state)
    return state


def validate_state(state):
    if state.get('schema')!=STATE_SCHEMA:raise ValueError('invalid FAA state schema')
    _id(state.get('run_id'),'run_id');_id(state.get('generation'),'generation')
    _integer(state.get('version'),'version');_integer(state.get('optimizer_step'),'optimizer step')
    FAAConfig(**state['config']).validate()
    _tensors(state['weights'],'weights')
    _tensors(state['momentum'],'momentum',shapes={n:t.shape for n,t in state['weights'].items()})
    if state.get('layout_hash')!=layout_hash(state['weights']):raise ValueError('state layout mismatch')
    if state.get('base_weights_sha256')!=published_weights_sha256(state):raise ValueError('state BF16 anchor mismatch')
    receipt=state.get('last_receipt')
    if receipt is not None:
        if not isinstance(receipt,dict):raise ValueError('invalid durable round receipt')
        _id(receipt.get('round_id'),'receipt round_id');_digest(receipt.get('cohort_sha256'),'receipt cohort hash')
        if receipt.get('version')!=state['version'] or receipt.get('optimizer_step')!=state['optimizer_step'] or receipt.get('base_version')!=state['version']-1:
            raise ValueError('durable receipt state version mismatch')
        for key in ('gradient_norm','update_norm'):
            if not isinstance(receipt.get(key),(int,float)) or not math.isfinite(receipt[key]) or receipt[key]<0:raise ValueError('invalid receipt norm')
    return state


def make_packet(state, *, node_id, packet_id, gradient_sums, query_counts):
    packet=dict(schema=PACKET_SCHEMA,run_id=state['run_id'],generation=state['generation'],
        base_version=state['version'],layout_hash=state['layout_hash'],base_weights_sha256=state['base_weights_sha256'],
        node_id=node_id,packet_id=packet_id,query_counts=dict(query_counts),
        gradient_sums={n:t.detach().to(device='cpu',dtype=torch.float32).contiguous().clone() for n,t in gradient_sums.items()})
    validate_packet(packet,state)
    return packet


def validate_packet(packet,state=None):
    if packet.get('schema')!=PACKET_SCHEMA:raise ValueError('invalid FAA gradient schema')
    for key in ('run_id','generation','packet_id','layout_hash','base_weights_sha256'):_id(packet.get(key),key)
    _digest(packet.get('layout_hash'),'layout hash');_digest(packet.get('base_weights_sha256'),'BF16 anchor hash')
    _integer(packet.get('base_version'),'base_version');_integer(packet.get('node_id'),'node_id')
    shapes=None if state is None else {n:t.shape for n,t in state['weights'].items()}
    _tensors(packet['gradient_sums'],'gradient',shapes=shapes)
    if packet['layout_hash']!=layout_hash(packet['gradient_sums']):raise ValueError('gradient layout hash mismatch')
    counts=packet.get('query_counts')
    if not isinstance(counts,dict) or set(counts)!=set(packet['gradient_sums']):raise ValueError('query count coverage mismatch')
    for n,c in counts.items():
        if isinstance(c,bool) or not isinstance(c,(int,float)) or not math.isfinite(c) or c<0 or c>1<<53 or int(c)!=c:
            raise ValueError('invalid query count')
        if c==0 and bool(torch.count_nonzero(packet['gradient_sums'][n])):
            raise ValueError('nonzero gradient with zero query count')
    bounds = packet.get('quantization_error_bounds')
    if bounds is not None:
        if not isinstance(bounds, dict) or set(bounds) != set(counts):
            raise ValueError('quantization error coverage mismatch')
        if any(isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x) or x < 0 for x in bounds.values()):
            raise ValueError('invalid quantization error bound')
    if state is not None:
        for key in ('run_id','generation','layout_hash','base_weights_sha256'):
            if packet[key]!=state[key]:raise ValueError('gradient '+key+' mismatch')
        if packet['base_version']!=state['version']:raise ValueError('stale or future gradient base')
    return packet


def _encode(value,kind):
    maps=('weights','momentum') if kind==STATE_SCHEMA else ('gradient_sums',)
    header={k:v for k,v in value.items() if k not in maps}
    body=[];entries=[]
    for group in maps:
        for name,t in sorted(value[group].items()):
            raw=t.detach().to(device='cpu',dtype=torch.float32).contiguous().numpy().tobytes()
            entries.append([group,name,list(t.shape),len(raw)])
            body.append(raw)
    raw=b''.join(body)
    header['wire_entries']=entries;header['wire_sha256']=hashlib.sha256(raw).hexdigest()
    encoded_header=_json(header)
    if len(encoded_header)>MAX_HEADER_BYTES or len(raw)>MAX_BYTES:raise ValueError('FAA wire size limit')
    return encoded_header+b'\n'+raw


def _decode(payload,kind):
    if not isinstance(payload,bytes) or len(payload)>MAX_BYTES+MAX_HEADER_BYTES:raise ValueError('invalid FAA wire payload')
    end=payload.find(b'\n')
    if end<0 or end>MAX_HEADER_BYTES:raise ValueError('invalid FAA wire header')
    def unique(pairs):
        out={}
        for k,v in pairs:
            if k in out:raise ValueError('duplicate FAA JSON key')
            out[k]=v
        return out
    header=json.loads(payload[:end],object_pairs_hook=unique)
    if header.get('schema')!=kind:raise ValueError('wrong FAA wire schema')
    raw=payload[end+1:]
    if hashlib.sha256(raw).hexdigest()!=header.pop('wire_sha256'):raise ValueError('FAA wire checksum mismatch')
    groups=('weights','momentum') if kind==STATE_SCHEMA else ('gradient_sums',)
    if any(g in header for g in groups):raise ValueError('wire tensor group collision')
    entries=header.pop('wire_entries')
    if not isinstance(entries,list) or len(entries)>512:raise ValueError('invalid FAA tensor table')
    for group in groups:header[group]={}
    offset=0
    for group,name,shape,size in entries:
        if group not in groups or name in header[group]:raise ValueError('invalid or duplicate FAA tensor entry')
        if not isinstance(shape,list) or len(shape)!=2 or any(type(x)is not int or x<1 for x in shape):raise ValueError('invalid FAA shape')
        if type(size)is not int or size!=math.prod(shape)*4 or offset+size>len(raw):raise ValueError('invalid FAA extent')
        header[group][name]=torch.frombuffer(bytearray(raw[offset:offset+size]),dtype=torch.float32).reshape(shape).clone()
        offset+=size
    if offset!=len(raw):raise ValueError('FAA trailing tensor bytes')
    return validate_state(header) if kind==STATE_SCHEMA else validate_packet(header)


def encode_packet(packet):
    validate_packet(packet)
    return _encode(packet,PACKET_SCHEMA)


def decode_packet(payload):return _decode(payload,PACKET_SCHEMA)


def encode_state(state):
    validate_state(state)
    return _encode(state,STATE_SCHEMA)


def decode_state(payload):return _decode(payload,STATE_SCHEMA)


def _cohort(packets):
    unique={};nodes={}
    for packet in packets:
        validate_packet(packet)
        digest=hashlib.sha256(encode_packet(packet)).hexdigest();key=packet['packet_id']
        if key in unique:
            if unique[key][0]!=digest:raise ValueError('conflicting duplicate gradient packet')
            continue
        if packet['node_id'] in nodes:raise ValueError('more than one packet per node in cohort')
        nodes[packet['node_id']]=key;unique[key]=(digest,packet)
    if not unique:raise ValueError('empty FAA cohort')
    ordered=[unique[k] for k in sorted(unique)]
    digest=hashlib.sha256(_json([[p['node_id'],p['packet_id'],d] for d,p in ordered])).hexdigest()
    return [p for _,p in ordered],digest


@torch.no_grad()
def apply_round(state,packets, *, round_id,device='cpu'):
    """Return a new committed candidate; caller must CAS before publication.

    Replaying the same last round/cohort is idempotent; a conflicting replay is
    refused. An older committed round cannot be applied to a newer base.
    """
    validate_state(state);_id(round_id,'round_id')
    packets,cohort_sha=_cohort(packets)
    previous=state.get('last_receipt')
    if previous and previous['round_id']==round_id:
        if previous['cohort_sha256']!=cohort_sha:raise ValueError('conflicting FAA round retry')
        return state,dict(previous)
    for packet in packets:validate_packet(packet,state)
    config=FAAConfig(**state['config']).validate()
    means={};counts={};suppressed=[];error_bounds={};raw_norms={}
    for name,weight in state['weights'].items():
        count=sum(int(p['query_counts'][name]) for p in packets)
        if count>1<<53:raise ValueError('cohort query count exceeds exact range')
        counts[name]=count
        # Stable ordering + FP64 accumulation limits cancellation roundoff
        # compared with summing the FP32 wire packets directly.
        total=torch.zeros_like(weight,device=device,dtype=torch.float64)
        for packet in packets:total.add_(packet['gradient_sums'][name].to(device=device,dtype=torch.float64))
        means[name]=(total/count).float() if count else total.float()
        if not bool(torch.isfinite(means[name]).all()):raise ValueError('nonfinite averaged gradient')
        error = sum(p.get('quantization_error_bounds', {}).get(name, 0.) for p in packets)
        error_bounds[name] = error/count if count else 0.
        raw_norms[name] = float(means[name].double().norm())
        if error_bounds[name] > 0 and raw_norms[name] <= config.quantization_guard*error_bounds[name]:
            # Do not polar-normalize a nearly cancelled, compression-dominated
            # fresh gradient into a full-size Muon update. Existing momentum
            # still decays/advances normally; this does not reset its history.
            means[name].zero_()
            suppressed.append(name)
    if not any(counts.values()):raise ValueError('cohort contains no auxiliary queries')
    weights={n:t.clone() for n,t in state['weights'].items()};momenta={n:t.clone() for n,t in state['momentum'].items()}
    buckets=defaultdict(list)
    for n,t in weights.items():
        if counts[n]:buckets[tuple(t.shape)].append(n)
    update_sq=0.;gradient_sq=0.
    for (rows,cols),names in sorted(buckets.items()):
        names.sort()
        gradients=torch.stack([means[n] for n in names])
        momentum=torch.stack([momenta[n].to(device) for n in names])
        momentum.mul_(config.momentum).add_(gradients)
        direction=gradients.add(momentum,alpha=config.momentum) if config.nesterov else momentum
        # Same project Muon polar iteration and Moonlight scaling; canonical
        # FP32 math/state on both CPU and GPU, no int8 round-trip or W replay.
        update=newton_schulz_orthogonalize(direction,steps=config.ns_steps,compute_dtype=torch.float32)
        scale=.2*math.sqrt(max(rows,cols))
        for j,n in enumerate(names):
            old=weights[n].to(device);new=old*(1-config.lr*config.weight_decay)-update[j]*(config.lr*scale)
            if not bool(torch.isfinite(new).all()) or not bool(torch.isfinite(momentum[j]).all()):raise ValueError('nonfinite Muon result')
            update_sq+=float((new-old).double().square().sum().item())
            gradient_sq+=float(gradients[j].double().square().sum().item())
            weights[n]=new.cpu().contiguous();momenta[n]=momentum[j].cpu().contiguous().clone()
    receipt=dict(round_id=round_id,cohort_sha256=cohort_sha,base_version=state['version'],
        version=state['version']+1,optimizer_step=state['optimizer_step']+1,
        accepted_nodes=sorted(p['node_id'] for p in packets),packet_ids=sorted(p['packet_id'] for p in packets),
        query_counts=counts,gradient_norm=math.sqrt(gradient_sq),update_norm=math.sqrt(update_sq),
        quantization_suppressed_factors=suppressed,quantization_error_bounds=error_bounds,
        raw_gradient_norms=raw_norms)
    result={**state,'version':receipt['version'],'optimizer_step':receipt['optimizer_step'],
            'weights':weights,'momentum':momenta,'last_receipt':receipt}
    result['base_weights_sha256']=published_weights_sha256(result)
    validate_state(result)
    return result,receipt


def state_to_bundle(state, *, term, source_step=None):
    """Reuse the existing absolute ACTIVE bundle wire without a model instance.

    Core factor names must be full model keys (the names from indexer_bundle's
    packer). The bundle sequence is the canonical FAA version; source_step is
    optional diagnostic trainer time and never the ordering/freshness clock.
    """
    from mesh.runtime.indexer_bundle import SCHEMA, FACTOR_NAMES
    validate_state(state);_integer(term,'lease term')
    if source_step is not None:_integer(source_step,'source step')
    factors=published_weights(state);groups=defaultdict(set)
    for name in factors:
        if not name.endswith('.weight'):raise ValueError('bundle factor lacks weight suffix')
        root,sep,factor=name[:-7].rpartition('.')
        if factor not in FACTOR_NAMES:
            # A root-level module has no prefix before its factor.
            if not sep and name[:-7] in FACTOR_NAMES:factor=name[:-7];root=''
            else:raise ValueError('unknown indexer bundle factor')
        groups[root].add(factor)
    if any(names!=set(FACTOR_NAMES) for names in groups.values()):raise ValueError('incomplete indexer bundle layer')
    # Existing pack_bundle orders factors by FACTOR_NAMES, not alphabetically.
    # install_bundle validates names, but preserving this order eases parity.
    entries=[];chunks=[]
    for prefix in sorted(groups):
        for factor in FACTOR_NAMES:
            name=(prefix+'.' if prefix else '')+factor+'.weight';t=factors[name]
            entries.append([name,list(t.shape),t.numel()]);chunks.append(t.view(torch.uint8).numpy().tobytes())
    body=b''.join(chunks)
    header=dict(schema=SCHEMA,dtype='torch.bfloat16',step=state['version'],term=term,
                entries=entries,checksum=hashlib.blake2b(body,digest_size=16).hexdigest())
    if source_step is not None:header['source_step']=source_step
    return _json(header)+b'\n'+body
