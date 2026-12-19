"""Isolated common initialization checkpoint, CPU/chunked; no fleet transport.

FP32 masters are preserved exactly. Ternary bases use lossless affine2bit words.
Trusted expectations are mandatory for import; hashes alone do not authenticate
an untrusted producer. Optimizer states and evidence/ACK state are not included.
"""
from dataclasses import dataclass
import hashlib
import json
import io
import os
from pathlib import Path
import re
import numpy as np

SCHEMA='sparknet-common-initialization-v1'
AUTHORITY=('run_id','membership_epoch','checkpoint_sequence','trunk_version','base_version','scale_version','head_epoch','anchor_sequence')


def canonical(value):return json.dumps(value,sort_keys=True,separators=(',',':')).encode()
def digest(value):return hashlib.sha256(canonical(value)).hexdigest()
def valid_name(name):
    if not isinstance(name,str) or not re.fullmatch(r'[A-Za-z0-9_./*-]+',name) or '..' in name or name.startswith('/'):raise ValueError('Invalid canonical tensor name')

def role(name):
    if name.startswith('trunk/'):return 'trunk'
    if '/base/' in name:return 'base'
    if '/adapter/' in name:return 'adapter'
    if name.endswith('/router_beta'):return 'router'
    raise ValueError('Unknown canonical tensor role: '+name)

def _header(spec):return dict(name=spec.name,shape=list(spec.shape),dtype=spec.dtype,encoding=spec.encoding)
def _authority(value):
    if set(value)!=set(AUTHORITY):raise ValueError('Exact authority fields required')
    if not isinstance(value['run_id'],str) or not value['run_id']:raise ValueError('Nonempty run_id required')
    for key in AUTHORITY[1:]:
        if type(value[key]) is not int or value[key]<(-1 if key=='anchor_sequence' else 0):raise ValueError('Invalid version '+key)

def _pack(a):
    if a.dtype!=np.int8 or a.ndim<2 or a.shape[-1]%16 or not np.isin(a,[-1,0,1]).all():raise ValueError('Aligned logical ternary int8 required')
    if np.any(np.any(a.reshape(-1,4,2)!=0,axis=-1).sum(axis=-1)>2):raise ValueError('paired4:8 violation')
    q=(a.astype(np.int16)+1).astype(np.uint32).reshape(*a.shape[:-1],a.shape[-1]//16,16)
    return np.bitwise_or.reduce(q<<(2*np.arange(16,dtype=np.uint32)),axis=-1)

def _unpack(a,shape):
    if a.dtype!=np.dtype('<u4') or a.shape!=tuple(shape[:-1])+(shape[-1]//16,):raise ValueError('Packed ternary shape/dtype mismatch')
    q=((a[...,None]>>(2*np.arange(16,dtype=np.uint32)))&3).astype(np.int8)
    if np.any(q==3):raise ValueError('Reserved ternary code encountered')
    out=(q-1).reshape(shape);_pack(out) # Validate sparsity too.
    return out

@dataclass
class TensorSource:
    name:str
    shape:tuple
    dtype:str
    read_rows:object
    encoding:str='npy'

    @classmethod
    def array(cls,name,array,encoding='npy'):
        a=np.asarray(array);dtype='int8' if a.dtype==np.int8 else 'float32' if a.dtype==np.float32 else None
        if dtype is None:raise ValueError('Only exact int8 bases or FP32 masters supported')
        return cls(name,a.shape,dtype,lambda first,last:a.reshape((1,)) if a.ndim==0 else a[first:last],encoding)


def write_checkpoint(directory,config,authority,sources,*,chunk_bytes=64*2**20):
    """Stream row readers into a NEW directory; return trusted expectations.

    Namespace: trunk/<model_name>; moe/<ordinal>/base/{up,down,scales};
    moe/<ordinal>/adapter/{a_up,b_up,a_dn,b_dn}; moe/<ordinal>/router_beta.
    Version fields describe a synchronized common initializer, not a live ACK.
    """
    _authority(authority)
    root=Path(directory);root.mkdir(parents=True,exist_ok=False);(root/'chunks').mkdir()
    records=[];seen=set()
    for spec in sources:
        valid_name(spec.name);role(spec.name)
        if spec.name in seen:raise ValueError('Duplicate canonical tensor name')
        seen.add(spec.name)
        shape=tuple(int(x) for x in spec.shape)
        if any(x<=0 for x in shape):raise ValueError('Positive tensor dimensions required')
        if spec.dtype not in ('float32','int8') or spec.encoding not in ('npy','ternary2'):raise ValueError('Unsupported dtype/encoding')
        if (spec.dtype=='int8')!=(spec.encoding=='ternary2'):raise ValueError('Only lossless packed ternary int8 bases supported')
        record=_header(spec);logical=hashlib.sha256(canonical(record));record['chunks']=[]
        count=shape[0] if shape else 1;row_elements=int(np.prod(shape[1:])) if shape else 1
        per=max(1,chunk_bytes//max(1,row_elements*np.dtype(spec.dtype).itemsize))
        for first in range(0,count,per):
            last=min(count,first+per);a=np.asarray(spec.read_rows(first,last))
            expected=(last-first,*shape[1:]) if shape else (1,)
            if a.shape!=expected or a.dtype!=np.dtype(spec.dtype):raise ValueError('Row reader violated exact tensor shape/dtype')
            if spec.dtype=='float32' and not np.isfinite(a).all():raise ValueError('Nonfinite master/state tensor')
            a=np.ascontiguousarray(a,dtype='<f4' if spec.dtype=='float32' else np.int8)
            logical.update(a.tobytes());stored=_pack(a) if spec.encoding=='ternary2' else a
            filename=f'chunks/{len(records):06d}-{first:09d}.npy';file=root/filename
            np.save(file,stored,allow_pickle=False)
            record['chunks'].append(dict(file=filename,first=first,last=last,sha256=hashlib.sha256(file.read_bytes()).hexdigest(),bytes=file.stat().st_size))
        record['logical_sha256']=logical.hexdigest();records.append(record)
    records.sort(key=lambda r:r['name'])
    contract=[{k:r[k] for k in ('name','shape','dtype','encoding')} for r in records]
    manifest=dict(schema=SCHEMA,config=config,authority=authority,optimizer_policy='fresh_local_states',evidence_policy='initializer_only_no_ack_or_publication',
                  namespace_sha256=digest(dict(config=config,tensors=contract)),tensors=records)
    for category in ('trunk','base','adapter','router'):
        manifest[category+'_sha256']=digest([(r['name'],r['logical_sha256']) for r in records if role(r['name'])==category])
    raw=canonical(manifest);(root/'manifest.json').write_bytes(raw)
    expected=dict(schema=SCHEMA,manifest_sha256=hashlib.sha256(raw).hexdigest(),authority=authority,namespace_sha256=manifest['namespace_sha256'],
                  **{k:manifest[k] for k in ('trunk_sha256','base_sha256','adapter_sha256','router_sha256')})
    (root/'expectations.json').write_bytes(canonical(expected));return expected


class CommonCheckpoint:
    def __init__(self,directory,expected):
        self.root=Path(directory).resolve();raw=(self.root/'manifest.json').read_bytes();m=json.loads(raw)
        if isinstance(expected,(str,Path)):expected=json.loads(Path(expected).read_text())
        required={'schema','manifest_sha256','authority','namespace_sha256','trunk_sha256','base_sha256','adapter_sha256','router_sha256'}
        if set(expected)!=required:raise ValueError('Complete trusted expectations required')
        if hashlib.sha256(raw).hexdigest()!=expected['manifest_sha256']:raise ValueError('Manifest content differs from pinned checkpoint')
        if m.get('schema')!=SCHEMA or expected['schema']!=SCHEMA:raise ValueError('Unsupported checkpoint schema')
        _authority(m['authority'])
        if m['authority']!=expected['authority']:raise ValueError('Authority/version mismatch')
        if m.get('optimizer_policy')!='fresh_local_states' or m.get('evidence_policy')!='initializer_only_no_ack_or_publication':raise ValueError('Unsupported continuation semantics')
        self.records={}
        for record in m['tensors']:
            name=record['name'];valid_name(name);role(name)
            if name in self.records:raise ValueError('Duplicate namespace')
            self.records[name]=record
        contract=[{k:r[k] for k in ('name','shape','dtype','encoding')} for r in sorted(self.records.values(),key=lambda r:r['name'])]
        if digest(dict(config=m['config'],tensors=contract))!=expected['namespace_sha256'] or m['namespace_sha256']!=expected['namespace_sha256']:raise ValueError('Tensor namespace/config mismatch')
        for category in ('trunk','base','adapter','router'):
            actual=digest([(r['name'],r['logical_sha256']) for r in sorted(self.records.values(),key=lambda r:r['name']) if role(r['name'])==category])
            if actual!=m[category+'_sha256'] or actual!=expected[category+'_sha256']:raise ValueError(category+' logical content descriptor mismatch')
        self.manifest=m
    def chunks(self,name,*,packed=False):
        r=self.records[name];header={k:r[k] for k in ('name','shape','dtype','encoding')};h=hashlib.sha256(canonical(header));position=0
        shape=tuple(r['shape']);count=shape[0] if shape else 1
        for chunk in r['chunks']:
            file=(self.root/chunk['file']).resolve()
            if self.root not in file.parents:raise ValueError('Chunk path escapes checkpoint')
            raw=file.read_bytes()
            if len(raw)!=chunk['bytes'] or hashlib.sha256(raw).hexdigest()!=chunk['sha256']:raise ValueError('Chunk corruption: '+name)
            if chunk['first']!=position or not position<chunk['last']<=count:raise ValueError('Invalid chunk row partition')
            a=np.load(io.BytesIO(raw),allow_pickle=False);expected=(chunk['last']-position,*shape[1:]) if shape else (1,)
            logical=_unpack(a,expected) if r['encoding']=='ternary2' else a
            if logical.shape!=expected or logical.dtype!=np.dtype(r['dtype']) or not np.isfinite(logical).all():raise ValueError('Logical tensor shape/dtype/content mismatch')
            h.update(np.ascontiguousarray(logical).tobytes());position=chunk['last']
            yield a if packed and r['encoding']=='ternary2' else logical
        if position!=count or h.hexdigest()!=r['logical_sha256']:raise ValueError('Logical tensor digest mismatch: '+name)
    def array(self,name):
        return np.concatenate(list(self.chunks(name)),axis=0).reshape(self.records[name]['shape'])
    def verify_all(self):
        for name in self.records:
            for _ in self.chunks(name):pass
        return dict(status='PASS',namespace_sha256=self.manifest['namespace_sha256'],verified_tensors=len(self.records),authority=self.manifest['authority'])


def apple_sources(model):
    """Read-only row callbacks from a paused Apple model; no full-bank copy."""
    for name,value in sorted(model.params.items()):
        if '.experts.' in name:continue
        yield TensorSource('trunk/'+name,value.shape,'float32',lambda first,last,v=value:np.asarray(v[first:last]))
    for ordinal,stack in enumerate(i for i,k in enumerate(model.pattern) if k=='E'):
        expert=model.experts[stack]
        for which,projection in [('up',expert.up),('down',expert.dn)]:
            shape=projection.shape
            def read(first,last,p=projection):
                words=np.asarray(p.words[first:last]);return _unpack(words,(last-first,*p.shape[1:]))
            yield TensorSource(f'moe/{ordinal}/base/{which}',shape,'int8',read,'ternary2')
        scales=np.tile(np.array([expert.up.alpha,expert.dn.alpha],np.float32),(model.c['n_routed_experts'],1))
        yield TensorSource.array(f'moe/{ordinal}/base/scales',scales)
        for local,canonical_name in [('up_A','a_up'),('up_B','b_up'),('dn_A','a_dn'),('dn_B','b_dn')]:
            value=model.params[f'layers.{stack}.experts.{local}']
            yield TensorSource(f'moe/{ordinal}/adapter/{canonical_name}',value.shape,'float32',lambda first,last,v=value:np.asarray(v[first:last]))
        value=model.beta[stack]
        yield TensorSource(f'moe/{ordinal}/router_beta',value.shape,'float32',lambda first,last,v=value:np.asarray(v[first:last]))

def export_apple(model,directory,authority,*,chunk_bytes=64*2**20):
    config=dict(model.c);config['hybrid_override_pattern']=model.pattern
    first=next(iter(model.experts));rank=int(model.params[f'layers.{first}.experts.up_A'].shape[1])
    config.update(adapter_rank=rank,lora_alpha=float(rank))
    return write_checkpoint(directory,config,authority,apple_sources(model),chunk_bytes=chunk_bytes)
