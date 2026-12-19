"""Physical CPU auxiliary parameters and complete original FAA state.

No authorization lives here. Callers must independently obtain the exact
canonical version and full state before entering this model-safe install.
"""
import torch

from mesh.control import schema as S
from mesh.runtime import indexer_faa,router_faa
from mesh.runtime.join_control_pack import require
from mesh.wire import ids
from mesh.wire.status import DynStatus as D


NAME='embedding-prefix'
KERNELS={'indexer':indexer_faa,'router':router_faa}


class Auxiliary(torch.nn.Module):
    def __init__(self,name,state):
        super().__init__()
        kernel=KERNELS[name]
        weights=kernel.published_weights(state)
        require(set(weights) == {NAME},D.REFUSED_BINDING)
        self.weight=torch.nn.Parameter(weights[NAME].float().detach().clone())
        bias=state['expert_bias'][NAME] if name == 'router' else None
        self.register_buffer('expert_bias',None if bias is None else bias.detach().float().clone())

    def check(self,name,state):
        expected=KERNELS[name].published_weights(state)[NAME].float()
        require(self.weight.dtype == torch.float32 and self.weight.device.type == 'cpu'
            and self.weight.requires_grad and tuple(self.weight.shape) == tuple(expected.shape)
            and torch.equal(self.weight.detach().view(torch.int32),expected.view(torch.int32)),D.REFUSED_DIGEST,
            'active CPU auxiliary parameter differs from complete FAA state')
        bias=state['expert_bias'][NAME].float() if name == 'router' else None
        require(self.expert_bias is None if bias is None else
            self.expert_bias is not None and self.expert_bias.dtype == torch.float32
            and self.expert_bias.device.type == 'cpu' and tuple(self.expert_bias.shape) == tuple(bias.shape)
            and torch.equal(self.expert_bias.view(torch.int32),bias.view(torch.int32)),D.REFUSED_DIGEST,
            'active CPU router bias differs from complete FAA state')


class CpuFaaModel:
    def __init__(self,backend,states):
        from mesh.participant.backends.cpu import CpuEmbedding
        from mesh.runtime import cpu_lifecycle as L
        require(type(backend) is CpuEmbedding and backend.steps == 0,D.REFUSED_STATE)
        L.work_policy(backend.run)
        require(type(states) is dict and set(states) == set(KERNELS),D.REFUSED_BINDING)
        self.backend=backend
        self.states={name:kernel.decode_state(kernel.encode_state(states[name])) for name,kernel in KERNELS.items()}
        self.modules=torch.nn.ModuleDict({name:Auxiliary(name,self.states[name]) for name in KERNELS})
        self._digests={name:ids.sha256(kernel.encode_state(self.states[name])) for name,kernel in KERNELS.items()}
        # These separate modules are the actual auxiliary backward parameters;
        # they never enter the main embedding's original AdamW parameter group.
        backend.faa_modules=self.modules
        backend.faa_states=self.states

    def readback(self,name):
        require(name in KERNELS,D.REFUSED_BINDING)
        with self.backend._lock:
            self.modules[name].check(name,self.states[name])
            raw=KERNELS[name].encode_state(self.states[name])
            require(ids.sha256(raw) == self._digests[name],D.REFUSED_DIGEST,
                'complete physical FAA optimizer/counter bytes changed after install')
            return raw

    def install_received(self,name,raw,*,expected_digest,expected_version,before_commit=None):
        require(name in KERNELS and type(raw) is bytes and len(raw) <= S.BULK_BYTES,D.REFUSED_BINDING)
        require(before_commit is None or callable(before_commit),D.REFUSED_BINDING)
        require(ids.sha256(raw) == expected_digest,D.REFUSED_DIGEST)
        require(type(expected_version) is int and expected_version == 1,D.REFUSED_PREDECESSOR)
        kernel=KERNELS[name]
        candidate=kernel.decode_state(raw)
        require(kernel.encode_state(candidate) == raw,D.REFUSED_DIGEST)
        module=Auxiliary(name,candidate)
        module.check(name,candidate)
        with self.backend._lock:
            current=self.states[name]
            # The finite recipe installs one genuine productive FAA version
            # only after its three actual local optimizer/backward boundaries.
            require(self.backend.steps == S.cpu_qualification_steps(self.backend.run)
                and self.backend.actual_tokens == 7*self.backend.steps,D.REFUSED_STATE)
            require((candidate['run_id'],candidate['generation'],candidate['version'],candidate['optimizer_step']) ==
                (self.backend.run['run_id'],self.backend.run['lineage_id'],1,1)
                and candidate['layout_hash'] == current['layout_hash']
                and candidate['config'] == current['config'],D.REFUSED_BINDING)
            previous=self.readback(name)
            if current['version'] == 1:
                require(previous == raw,D.PAYLOAD_FORK,'same FAA version changed full numerical bytes')
                return previous
            require(current['version'] == current['optimizer_step'] == 0,D.REFUSED_PREDECESSOR)
            # Full reconstruction and the independent current readback can
            # end the physical caller while this mutex remains held. Close
            # its SAME allocation immediately before changing resident state.
            if before_commit is not None: before_commit()
            # Preflight creates both complete original state and actual Torch
            # parameters before this atomic model-lock switch. A rejected or
            # incomplete state cannot partially overwrite the running module.
            self.modules[name]=module
            self.states[name]=candidate
            self._digests[name]=expected_digest
            return self.readback(name)
