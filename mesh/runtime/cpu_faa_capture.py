"""Actual masked CPU auxiliary backward capture; this grants no FAA credit.

The signed CPU recipe selects a two-class auxiliary objective over the exact
installed BF16 prefix anchors and detached hidden inputs from the main model's
actual forward pass. Targets are the original token targets modulo two. Main
AdamW/loss/RNG are unchanged. G and N still independently authorize every effect.
"""
from dataclasses import dataclass

import torch

from mesh.control import schema as S
from mesh.runtime import cpu_lifecycle as L,indexer_faa,router_faa
from mesh.runtime.join_control_pack import require
from mesh.wire import cbor
from mesh.wire.status import DynStatus as D

NAME='embedding-prefix'
KERNELS={'indexer':indexer_faa,'router':router_faa}


@dataclass(frozen=True)
class CapturedStep:
    raw: bytes


class CpuFaaCapture:
    def __init__(self,backend,states):
        from mesh.participant.backends.cpu import CpuEmbedding
        require(type(backend) is CpuEmbedding and backend.steps == 0,D.REFUSED_STATE)
        L.work_policy(backend.run)
        require(type(states) is dict and set(states) == set(KERNELS),D.REFUSED_BINDING)
        self.backend,self.run=backend,backend.run
        self.seeds={}
        for name,kernel in KERNELS.items():
            raw=kernel.encode_state(states[name])
            # Full original codec/config/optimizer state and actual anchor,
            # independently selected by the signed recipe, never a header.
            require(raw == L.faa_seed(self.run,name,lambda cid:backend.recipe_raw),D.REFUSED_DIGEST)
            self.seeds[name]=raw
        self.rows=[]
        self.pending=None
        from mesh.runtime.cpu_faa_model import CpuFaaModel
        self.model=CpuFaaModel(backend,states)

    def prepare(self,hidden,targets,batch):
        require(self.pending is None and len(self.rows) == self.backend.steps < self.backend.recipe['steps'],D.REFUSED_STATE)
        require(hidden.dtype == torch.float32 and tuple(hidden.shape) == (8,self.backend.shape['hidden'])
            and hidden.device.type == 'cpu' and tuple(targets.shape) == (8,)
            and batch.input_tokens == 8 and batch.actual_tokens == sum(batch.mask) == 7,D.REFUSED_BINDING)
        mask=torch.tensor(list(batch.mask),dtype=torch.bool)
        require(len(batch.mask) == 8 and set(batch.mask) <= {0,1},D.REFUSED_BINDING)
        x=hidden.detach()[mask]
        y=targets.detach()[mask].remainder(2)
        packets={}
        seq=len(self.rows)+1
        for name,kernel in KERNELS.items():
            require(self.model.readback(name) == self.seeds[name],D.REFUSED_DIGEST,
                'CPU auxiliary work no longer has its original installed base')
            state=self.model.states[name]
            anchor=self.model.modules[name].weight
            logits=x@anchor.T
            if name == 'router':logits=logits+self.model.modules[name].expert_bias
            loss=torch.nn.functional.cross_entropy(logits,y,reduction='sum')
            gradient,=torch.autograd.grad(loss,anchor)
            require(bool(torch.isfinite(loss)) and bool(torch.isfinite(gradient).all()),D.REFUSED_STATE)
            args=dict(node_id=0,packet_id=f'cpu-aux-step-{seq}')
            if name == 'indexer':
                packet=kernel.make_packet(state,**args,gradient_sums={NAME:gradient},query_counts={NAME:7})
            else:
                p=logits.detach().softmax(-1)
                chosen=p.argmax(-1)
                entropy=-(p*p.clamp_min(torch.finfo(p.dtype).tiny).log()).sum(-1)
                packet=kernel.make_packet(state,**args,T={NAME:7},G_lm={NAME:gradient},
                    F={NAME:p.sum(0)},C={NAME:torch.bincount(chosen,minlength=2)},
                    Q={NAME:torch.stack((entropy.sum(),p.max(-1).values.sum()))},
                    source_step=seq,source_tokens=7,lr_scale=1.)
            # Preserve each original transport codec: indexer FP32 and
            # router BF16. Replay compares the exact encoded/decoded bytes.
            packets[name]=kernel.encode_packet(packet)
        raw=cbor.encode(dict(v=2 if seq == 4 else 1,step=seq,inputs=batch.inputs,targets=batch.targets,mask=batch.mask,
            before_digest=self.backend.work_digest(),packets=packets))
        self.pending=CapturedStep(raw)
        return self.pending

    def commit(self,captured):
        require(captured is self.pending and type(captured) is CapturedStep,D.REFUSED_BINDING)
        value=cbor.decode(captured.raw)
        require(value['step'] == self.backend.steps == len(self.rows)+1,D.REFUSED_STATE)
        value['after_digest']=self.backend.work_digest()
        self.rows.append(cbor.encode(value))
        self.pending=None

    def snapshot(self):
        require(self.pending is None and len(self.rows) == self.backend.steps == 3
            and self.backend.actual_tokens == 21,D.REFUSED_STATE)
        require(cbor.decode(self.rows[-1])['after_digest'] == self.backend.work_digest(),D.REFUSED_DIGEST)
        raw=cbor.encode(dict(v=1,**S.binding_of(self.run),recipe=self.run['cpu_lifecycle']['faa_work_recipe'],
            seeds=self.seeds,steps=self.rows))
        require(len(raw) <= S.CONTROL_BYTES,D.REFUSED_LIMIT)
        return raw

    def packet(self,name,*,node_id,packet_id):
        self.snapshot()
        return self._packet(name,node_id=node_id,packet_id=packet_id)

    def _packet(self,name,*,node_id,packet_id):
        """Private arithmetic; caller must validate the complete capture.

        from_batch checks its physical backend AFTER this computation, before
        returning any packet/work or retaining private replay buffers. Public
        packet() keeps its original independent complete capture check.
        """
        require(name in KERNELS,D.REFUSED_BINDING)
        require(self.model.readback(name) == self.seeds[name],D.REFUSED_PREDECESSOR,
            'retain the original packet after its canonical version installs')
        kernel=KERNELS[name]
        state=kernel.decode_state(self.seeds[name])
        packets=[kernel.decode_packet(cbor.decode(raw)['packets'][name]) for raw in self.rows]
        def total(group):
            values=[packet[group][NAME] for packet in packets]
            value=values[0].clone()
            for row in values[1:]:value.add_(row)
            return {NAME:value}
        args=dict(node_id=node_id,packet_id=packet_id)
        if name == 'indexer':
            value=kernel.make_packet(state,**args,gradient_sums=total('gradient_sums'),query_counts={NAME:21})
            return kernel.encode_packet(value)
        value=kernel.make_packet(state,**args,T={NAME:21},G_lm=total('G_lm'),F=total('F'),
            C=total('C'),Q=total('Q'),source_step=3,source_tokens=21,lr_scale=1.)
        return kernel.encode_packet(value)


def replay(run,*,recipe_raw,states,batches):
    """Pure independent numerical replay; callers authenticate all sources."""
    from mesh.participant.backends.cpu import CpuEmbedding
    require(type(batches) is tuple and len(batches) == 3,D.REFUSED_BINDING)
    backend=CpuEmbedding(run,recipe_raw=recipe_raw)
    backend.faa_capture=CpuFaaCapture(backend,states)
    for batch in batches:backend.step(batch)
    return backend.faa_capture
