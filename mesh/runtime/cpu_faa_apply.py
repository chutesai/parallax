"""CPU N numerical boundary: the original kernels consume T2's terminal set.

Original packets stay immutable in CanonicalAsyncSet. The transient kernel
buffers below carry the already screened gradients and integer weights; they
are never signed, admitted, stored as original work, or used for proof credit.
"""
import math

import torch

from mesh.runtime import cpu_faa_work as W,cpu_lifecycle as L
from mesh.runtime.async_canonical_faa import CanonicalAsyncSet
from mesh.runtime.join_control_pack import require
from mesh.wire import cbor,ids
from mesh.wire.status import DynStatus as D


def vector(name,raw,*,hidden=8):
    require(name in W.KERNELS,D.REFUSED_BINDING)
    packet=W.KERNELS[name].decode_packet(raw)
    group=packet['gradient_sums' if name == 'indexer' else 'G_lm']
    require(set(group) == {'embedding-prefix'} and tuple(group['embedding-prefix'].shape) == (2,hidden),D.REFUSED_BINDING)
    return tuple(group['embedding-prefix'].reshape(-1).double().tolist())


def apply(name,base,screened,*,run,round_id):
    """One original Muon/Adam round, including all full optimizer counters."""
    from mesh.control import schema as S
    L.work_policy(run)
    hidden = S.cpu_model_width(run['model']['shape_cid'])
    require(name in W.KERNELS and type(screened) is CanonicalAsyncSet,D.REFUSED_BINDING)
    require(type(base) is bytes and type(round_id) is str and bool(round_id),D.REFUSED_BINDING)
    kernel=W.KERNELS[name]
    state=kernel.decode_state(base)
    require((state['run_id'],state['generation'],state['version'],state['optimizer_step']) ==
        (run['run_id'],run['lineage_id'],0,0),D.REFUSED_PREDECESSOR)
    entries=cbor.decode(screened.accepted_entries)
    require(len(entries) == len(screened.packets) == len(screened.payloads) == len(screened.screened_vectors)
        == len(screened.weights) and bool(entries),D.REFUSED_BINDING)
    require(all(type(w) is int and 0 <= w <= 21 for w in screened.weights) and any(screened.weights),D.REFUSED_STATE,
        'a productive CPU FAA round requires original positive terminal admission weight')
    buffers=[]
    identities=set()
    for entry,admission_raw,payload,clipped,weight in zip(entries,screened.packets,screened.payloads,
            screened.screened_vectors,screened.weights,strict=True):
        admission=S.FAA_ADMISSION_V2.decode(admission_raw)
        packet=kernel.decode_packet(payload)
        kernel.validate_packet(packet,state)
        pid=admission['contributor_pid']
        node_id=sorted(s['participant_id'] for s in run['cpu_execution']['subjects']).index(pid)
        require(entry == dict(participant_id=pid,incarnation=admission['contributor_inc'],seq=admission['seq'],
                packet_digest=ids.sha256(payload))
            and admission['packet_cid'] == ids.cid(payload) and admission['packet_digest'] == ids.sha256(payload)
            and (packet['node_id'],packet['base_version'],admission['actual_tokens']) == (node_id,0,21)
            and (pid,admission['contributor_inc']) not in identities,D.REFUSED_BINDING)
        identities.add((pid,admission['contributor_inc']))
        require(type(clipped) is tuple and len(clipped) == 2*hidden and all(type(v) in (int,float)
            and math.isfinite(v) for v in clipped),D.REFUSED_DIGEST)
        # These are derivative arithmetic buffers, not alternate wire packets.
        # T2 already applied its one terminal floor. No backend reflooring or
        # unreviewed numerical path can restore a zero contributor's mass.
        # A terminal zero has one canonical arithmetic buffer. Multiplying
        # arbitrary signed floats by zero preserves IEEE negative-zero bits,
        # which would otherwise change the original kernel's cohort receipt.
        gradient=(torch.zeros((2,hidden),dtype=torch.float32) if weight == 0 else
            torch.tensor(clipped,dtype=torch.float64).reshape(2,hidden).mul(weight/21).float())
        current=dict(packet)
        current['gradient_sums' if name == 'indexer' else 'G_lm']={'embedding-prefix':gradient}
        current['query_counts' if name == 'indexer' else 'T']={'embedding-prefix':weight}
        if name == 'router':
            for group in ('F','Q'):
                current[group]={key:t.double().mul(weight/21).float() for key,t in packet[group].items()}
            current['C']={}
            for key,counts in packet['C'].items():
                numerator=counts*weight
                # The original router codec requires exact int64 route
                # counts. The sealed first CPU cohort has weights 0 or 21;
                # a fractional count is refused without a second floor.
                require(bool((numerator.remainder(21) == 0).all()),D.REFUSED_POLICY)
                current['C'][key]=torch.div(numerator,21,rounding_mode='trunc')
        elif 'quantization_error_bounds' in packet:
            current['quantization_error_bounds']={key:value*weight/21 for key,value in packet['quantization_error_bounds'].items()}
        buffers.append(current)
    result,receipt=kernel.apply_round(state,buffers,round_id=round_id)
    require((result['version'],result['optimizer_step']) == (1,1)
        and not receipt.get('held',False) and receipt.get('stepped',True),D.REFUSED_STATE)
    raw=kernel.encode_state(result)
    from mesh.runtime.fleet_proofs import FaaSnapshot
    measured=FaaSnapshot(name,raw)
    require(measured.version == 1 and measured.run_id == run['run_id']
        and measured.lineage_id == run['lineage_id'],D.REFUSED_DIGEST)
    return raw
