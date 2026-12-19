"""Single-Spark full-stack feasibility, isolated from production.

Uses a frozen copy of the previously run Spark MeshModel and session10 kernels.
Full resident, independently initialized expert bank; learner adapters + trunk
are optimized. This is not an owner-fold or WAN/failover qualification.
"""
import argparse
import dataclasses
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import types

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'frozen_mesh'))
sys.path.insert(0, str(ROOT / 'kernels'))
import torch
from torch import nn
from torch.nn import functional as F
import bootstrap
import train_path as tp
from activation import forward_expert
from mesh.model.config import MeshModelConfig
from mesh.model.hybrid import MeshModel, RMSNorm
from mesh.model.router import SigmoidRouter
from fine3_eda import Fine3EDAMixin


def is_fine3(candidate):
    return candidate == 'fine3' or candidate.startswith('fine3_')


def log(event, **values):
    print(json.dumps(dict(event=event, time=time.time(), **values)), flush=True)


def memory():
    m={k:int(v.split()[0])*1024 for k,v in (line.split(':',1) for line in Path('/proc/meminfo').read_text().splitlines()) if k in ('MemAvailable','MemTotal','SwapFree','SwapTotal')}
    free,total=torch.cuda.mem_get_info()
    m.update(allocated=torch.cuda.memory_allocated(), reserved=torch.cuda.memory_reserved(), peak=torch.cuda.max_memory_allocated(),cuda_free=free,cuda_total=total)
    return m


def guard(reserve_gib):
    m=memory()
    if m['MemAvailable'] < reserve_gib*2**30:
        raise RuntimeError('host memory reserve reached: '+json.dumps(m))
    # On this UMA runtime cudaMemGetInfo reports MemFree, excluding reclaimable
    # filesystem cache. Keep it as telemetry, not a false 11GB capacity limit.
    if m['allocated'] > ARGS.max_live_gib*2**30:
        raise RuntimeError('live-tensor cap reached: '+json.dumps(m))
    if m['SwapTotal']-m['SwapFree'] > INITIAL_SWAP + 64*2**20:
        raise RuntimeError('swap growth exceeds feasibility budget')
    return m


class SparkMoE(nn.Module):
    def __init__(self,c,layer_id):
        super().__init__()
        self.layer_id=layer_id
        self.step_id=0
        self.norm=RMSNorm(c.d_model)
        self.latent_down=nn.Linear(c.d_model,c.moe_latent_dim,bias=False)
        self.latent_up=nn.Linear(c.moe_latent_dim,c.d_model,bias=False)
        self.router=SigmoidRouter(c.moe_latent_dim,c.n_routed_experts,c.num_experts_per_tok,load_balancing='quantile')
        self.experts=nn.ModuleList()
        self.c=c
        self.seen=set()
        if c.n_shared_experts:
            from mesh.model.expert import ExpertMLP
            if c.shared_latent_dim is not None or c.shared_expert_use_routed_latent:
                raise ValueError('Spark shared experts currently require d_model coordinates')
            self.shared_experts=nn.ModuleList([
                ExpertMLP(c.d_model,c.effective_shared_intermediate_size)
                for _ in range(c.n_shared_experts)])
            if c.shared_expert_zero_init_output:
                for expert in self.shared_experts:
                    nn.init.zeros_(expert.down_proj.weight)
        # Initialized one expert at a time. No dense 80B construction transient.
        for eid in range(c.n_routed_experts):
            guard(ARGS.reserve_gib)
            key=layer_id*c.n_routed_experts+eid
            gen=torch.Generator(device='cuda').manual_seed(900+key)
            up=tp.fast.random_sparse_ternary(c.moe_intermediate_size,c.moe_latent_dim,generator=gen,device='cuda',pattern='pair48')
            dn=tp.fast.random_sparse_ternary(c.moe_latent_dim,c.moe_intermediate_size,generator=gen,device='cuda',pattern='pair48')
            base=tp.CompactSparseFp4Expert(up,1/64,dn,1/32)
            del up,dn
            expert=tp.Expert(base,ARGS.rank,key,tp.fast)
            expert.forward=types.MethodType(forward_expert,expert)
            self.experts.append(expert)
        self.packed = None
        if ARGS.mode == 'packed':
            from layer import PackedExpertLayer
            from fp4_backend import PackedFP4Backend
            bases=[e.base for e in self.experts]
            backend=PackedFP4Backend(bases, layer_id*c.n_routed_experts, original_module=tp.fast)
            compact_base=ARGS.compact_dgrad or layer_id < ARGS.compact_dgrad_layers
            if ARGS.native_backward:
                from dense_batched import install_native_backend
                install_native_backend(backend)
            if compact_base:
                sys.path.insert(0,str(ROOT.parent/'compact_dgrad'))
                from compact import install_compact_dgrad_backend
                install_compact_dgrad_backend(backend)
            self.packed=PackedExpertLayer.from_experts(self.experts,backend)
            if ARGS.fused_experts:
                sys.path.insert(0,str(ROOT.parent/'packed_v2'))
                from fused import install_fused_block
                install_fused_block(self.packed)
            if ARGS.joined_routing:
                sys.path.insert(0,str(ROOT.parent/'memory_ops'))
                from joined_routing import install_joined_routing
                install_joined_routing(self.packed)
            if ARGS.bucket_group:
                sys.path.insert(0,str(ROOT.parent/'packed_v3'))
                if compact_base:
                    sys.path[:0]=[str(ROOT.parent),str(ROOT.parent/'packed_v4'),str(ROOT.parent/'checkpoint_compact')]
                    if ARGS.adapter_grad_arena:
                        from adapter_grad_arena.install import install_pointer_bucketed as install_compact_buckets
                    else:
                        from compact_bucket.backend import install_pointer_bucketed as install_compact_buckets
                    policy=ARGS.compact_retention if layer_id >= c.n_moe_layers-ARGS.uncheckpoint_last_moe else 0
                    bucket_options={}
                    if (is_fine3(ARGS.candidate) and not ARGS.adapter_grad_arena
                            and not ARGS.fused_up_adapter and not policy):
                        # Cast the narrow FP32 adapter banks (up_A/dn_B) to
                        # BF16 once per layer forward instead of once per
                        # (group1) expert bucket, same BF16 values, and
                        # SplitBackward assembles BF16 slice gradients before
                        # the exact FP32 widening into the masters. The wide
                        # banks (up_B/dn_A) skip the cast entirely: the block
                        # reads the FP32 masters with in-kernel conversion
                        # and returns widened slice gradients (iteration 69).
                        bucket_options['coalesce_factor_casts']=True
                    if ARGS.consumer_dgrad:
                        from consumer_backend import ConsumerCompactBucketBackend
                        bucket_options['backend_factory']=ConsumerCompactBucketBackend
                    if ARGS.fused_up_adapter:
                        import compact_block
                        from fused_up_block import make_fused_up_block
                        block=make_fused_up_block(compact_block.CompactBlock)
                        if ARGS.fused_down_adapter:
                            from fused_down_block import make_fused_up_down_block
                            block=make_fused_up_down_block(compact_block.CompactBlock)
                            self.packed.fused_down_backward_name=compact_block.CompactBlock.__name__
                        if ARGS.compact_forward_adapter:
                            from compact_adapter_block import make_compact_adapter_block
                            block=make_compact_adapter_block(compact_block.CompactBlock)
                            if block.backward is not compact_block.CompactBlock.backward:
                                raise RuntimeError('Combined forward must preserve selected backward')
                            self.packed.compact_forward_backward_name=compact_block.CompactBlock.__name__
                        bucket_options['block_cls']=block
                        self.packed.fused_up_backward_name=compact_block.CompactBlock.__name__
                    install_compact_buckets(self.packed,group_size=ARGS.bucket_group,retention_policy=policy,**bucket_options)
                    if ARGS.adapter_grad_arena:
                        self.packed.adapter_grad_arena_backward_name=compact_block.CompactBlock.__name__
                elif ARGS.pointer_buckets:
                    sys.path.insert(0,str(ROOT.parent/'packed_v4'))
                    from pointer_routing import install_pointer_bucketed
                    install_pointer_bucketed(self.packed,ARGS.bucket_group)
                else:
                    from bucketed import install_bucketed
                    install_bucketed(self.packed,ARGS.bucket_group)
            if ARGS.compact_retention and layer_id >= c.n_moe_layers-ARGS.uncheckpoint_last_moe and not (compact_base and ARGS.bucket_group):
                sys.path.insert(0,str(ROOT.parent/'checkpoint_compact'))
                from compact_block import install as install_compact_retention
                install_compact_retention(self.packed,policy=ARGS.compact_retention,group_size=ARGS.bucket_group)
            if ARGS.compact_forward_adapter:
                # Conversion is a one-time setup action before any forward/graph.
                # Keep unchanged installer's strict module/class identity checks.
                torch.cuda.synchronize()
                from forward.compact_payload.install import convert_layer
                convert_layer(self.packed)
                if ARGS.shared_compact_scales:
                    from forward.compact_payload_adapter.shared_scales.shared_scales import initialize_bucket_scales
                    self.packed.shared_compact_scale_metadata=initialize_bucket_scales(self.packed)
            del self.experts
        log('layer_constructed', layer=layer_id, experts=c.n_routed_experts, memory=memory())

    def forward(self,x,record_load=False):
        normalized=self.norm(x)
        h=self.latent_down(normalized).reshape(-1,self.c.moe_latent_dim).bfloat16()
        chosen,weights,_=self.router(h)
        if self.packed is not None:
            out=self.packed(h,chosen,weights,self.step_id)
            self.last_counts=self.packed.last_counts
            self.seen.update(e for e,n in enumerate(self.last_counts) if n)
            return self._join_output(x,normalized,out)
        order=chosen.reshape(-1).argsort(stable=True)
        counts=torch.zeros(len(self.experts),dtype=torch.int64,device=h.device)
        counts.scatter_add_(0,chosen.reshape(-1),torch.ones_like(chosen.reshape(-1)))
        counts=counts.cpu().tolist()
        self.last_counts=counts
        rows=order//self.c.num_experts_per_tok
        slots=order%self.c.num_experts_per_tok
        out=torch.zeros_like(h,dtype=torch.float32)
        offset=0
        for eid,(e,n) in enumerate(zip(self.experts,counts)):
            if n:
                row=rows.narrow(0,offset,n);slot=slots.narrow(0,offset,n)
                value=e(h[row],self.step_id).float()*weights[row,slot,None]
                out.index_add_(0,row,value)
                self.seen.add(eid)
            offset+=n
        return self._join_output(x,normalized,out)

    def _join_output(self,x,normalized,out):
        y=self.latent_up(out.bfloat16().reshape(*x.shape[:-1],self.c.moe_latent_dim))
        if self.c.n_shared_experts:
            shared=sum(expert(normalized) for expert in self.shared_experts)/self.c.n_shared_experts
            y=y+shared*self.c.shared_expert_output_scale
        return y if getattr(self,'_spark_return_delta',False) else x+y


class SparkHybrid(Fine3EDAMixin,MeshModel):
    def __init__(self,config,*args,**kwargs):
        super().__init__(config,*args,**kwargs)
        if config.tie_word_embeddings:
            from fine3_runtime import initialize_tied_head
            initialize_tied_head(self)
        if config.recurrent_backend == 'eda':
            from fine3_eda import install
            log('eda_runtime', **install(self))
        # Delta mode (see hybrid._forward_block_attn_res): layers return their
        # branch output and the paper BAR loop accumulates it directly,
        # skipping each layer's residual add and the loop's y-h sub. Safe only
        # on the paper path with no atlas addons and loop depth 1 everywhere;
        # the flag is persistent so checkpoint recompute sees the same mode.
        if (config.use_block_attn_res and not config.use_mhc
                and not self._atlas_memory_map
                and not config.resolved_adaptive_loop_layers()
                and not config.resolved_adaptive_loop_blocks()):
            from mesh.model.attention import AttentionLayer,MSAAttentionLayer
            from mesh.model.eda import EDALayer
            for layer in self.layers:
                if isinstance(layer,(SparkMoE,AttentionLayer,MSAAttentionLayer,EDALayer)):
                    layer._spark_return_delta=True

    def _forward_layer_once(self,layer,x,**kwargs):
        if isinstance(layer,SparkMoE) and layer.layer_id >= self.config.n_moe_layers-ARGS.uncheckpoint_last_moe:
            return self._forward_layer_once_inner(layer,x,**kwargs)
        return super()._forward_layer_once(layer,x,**kwargs)

    @staticmethod
    def _make_moe(config,owned_experts=None,moe_idx=0,lazy_expert_init=False):
        return SparkMoE(config,moe_idx)


def main():
    global ARGS, INITIAL_SWAP
    candidates=json.loads((ROOT/'candidates.json').read_text())
    ap=argparse.ArgumentParser()
    ap.add_argument('--candidate',choices=sorted(candidates),required=True)
    ap.add_argument('--max-live-gib',type=float,default=104)
    ap.add_argument('--experts',type=int,default=175)
    ap.add_argument('--topk',type=int,default=8)
    ap.add_argument('--seq',type=int,default=256)
    ap.add_argument('--steps',type=int,default=3)
    ap.add_argument('--rank',type=int,default=None)
    ap.add_argument('--reserve-gib',type=float,default=8)
    ap.add_argument('--construct-only',action='store_true')
    ap.add_argument('--with-index-loss',action='store_true')
    ap.add_argument('--checkpoint-trunk',action=argparse.BooleanOptionalAction,default=False)
    ap.add_argument('--checkpoint-loss',action=argparse.BooleanOptionalAction,default=False)
    ap.add_argument('--output',default='result.json')
    ap.add_argument('--mode',choices=['baseline','device','packed'],default='baseline')
    ap.add_argument('--warmup',type=int,default=2)
    ap.add_argument('--swa-flex',action='store_true')
    ap.add_argument('--loss-chunk',type=int,default=64)
    ap.add_argument('--native-backward',action='store_true')
    ap.add_argument('--fused-experts',action='store_true')
    ap.add_argument('--bucket-group',type=int,default=0)
    ap.add_argument('--pointer-buckets',action='store_true')
    ap.add_argument('--fused-clip',action='store_true')
    ap.add_argument('--single-sync-optimizer',action='store_true')
    ap.add_argument('--fused-msa-selector',action='store_true')
    ap.add_argument('--cached-gdn-projection',action='store_true')
    ap.add_argument('--fused-wgrad',action='store_true')
    ap.add_argument('--fused-recompute-wgrad',action='store_true')
    ap.add_argument('--fused-bar-join',action='store_true')
    ap.add_argument('--joined-routing',action='store_true')
    ap.add_argument('--compact-dgrad',action='store_true')
    ap.add_argument('--compact-dgrad-layers',type=int,default=0)
    ap.add_argument('--consumer-dgrad',action='store_true')
    ap.add_argument('--fused-up-adapter',action='store_true')
    ap.add_argument('--fused-down-adapter',action='store_true')
    ap.add_argument('--compact-forward-adapter',action='store_true')
    ap.add_argument('--shared-compact-scales',action='store_true')
    ap.add_argument('--adapter-grad-arena',action='store_true')
    ap.add_argument('--optimizer-v3',action='store_true')
    ap.add_argument('--retain-mixer-ids',default='')
    ap.add_argument('--batch-size',type=int,choices=[1,2],default=1)
    ap.add_argument('--accum',type=int,default=1,
                    help='Micro-batches per optimizer step; average their losses')
    ap.add_argument('--cached-head',action='store_true')
    ap.add_argument('--fused-head-accum',action='store_true')
    ap.add_argument('--fused-ce',action='store_true')
    ap.add_argument('--fused-expand',action='store_true')
    ap.add_argument('--adapter-version',choices=['v1','v2'],default='v1')
    ap.add_argument('--uncheckpoint-last-moe',type=int,default=0)
    ap.add_argument('--compact-retention',type=int,choices=[0,1,2,3],default=0)
    ap.add_argument('--forward-version',choices=['v1','v2'],default='v1')
    ap.add_argument('--profile-step',type=int,default=-1)
    ARGS=ap.parse_args()
    if ARGS.accum < 1:
        ap.error('--accum must be positive')
    if ARGS.accum > 1 and ARGS.adapter_grad_arena:
        ap.error('adapter gradient arenas require --accum 1')
    candidate=candidates[ARGS.candidate]
    fields={f.name for f in dataclasses.fields(MeshModelConfig)}
    c=MeshModelConfig(**{k:v for k,v in candidate['config'].items() if k in fields})
    c=dataclasses.replace(c,max_seq_len=max(4096,ARGS.seq))
    n_moe=c.n_moe_layers
    n_recurrent=c.n_gdn2_layers
    if ARGS.rank is None:
        ARGS.rank=candidate.get('adapter_rank',16)
    if ARGS.rank < 1:
        ap.error('--rank must be positive')
    if is_fine3(ARGS.candidate):
        # Spark-0 bring-up: per-layer activation checkpointing is part of
        # fine3's fit contract (hybrid reads this in MeshModel.__init__,
        # and the trunk-checkpoint/retention defaults below key off it).
        # The qualified launch scripts export it; default it here so the
        # candidate does not silently lose checkpointing (44 retained
        # layers' activations) if a bench wrapper omits the export.
        os.environ.setdefault('MESH_ACT_CHECKPOINT', '1')
        if ARGS.rank != candidate['adapter_rank']:
            ap.error('fine3 requires rank32 adapters')
        if not ARGS.with_index_loss:
            ap.error('fine3 requires --with-index-loss')
        # Capacity policy: preserve every FP4 byte, expand only for native dgrad.
        # Sequence/step settings stay fixed for the larger routed bank.
        if ARGS.mode == 'packed' and ARGS.native_backward and not ARGS.compact_dgrad_layers:
            ARGS.compact_dgrad=True
        # [accum294] Rule-38(a) step geometry for fine3_f7168_k10:
        # 2 micro-batches x 4096 tokens per optimizer step (loss
        # averaged over both, same optimizer semantics); the
        # per-step fixed costs (optimizer/clip ~0.27 s, head and
        # scale caches, router update) are paid once per 8192
        # tokens instead of once per 4096. MESH_ACCUM294=0
        # restores the accepted accum-1 geometry.
        # [accum297] Repriced in iter308 stack: 4 micro-batches x 4096
        # (16,384 tokens/step, loss averaged, same optimizer semantics);
        # MESH_ACCUM297=0 restores accum-2.
        # [accum309] 8 micro-batches x 4096 (32,768 tokens/step, loss
        # averaged, same optimizer semantics); MESH_ACCUM309=0 restores
        # the accepted accum-4 geometry.
        # [accum344] 16 micro-batches x 4096 (65,536 tokens/step, loss
        # averaged, same optimizer semantics); MESH_ACCUM344=0 restores
        # the accepted accum-8 geometry.
        if (ARGS.candidate == 'fine3_f7168_k10' and ARGS.accum == 1
                and os.environ.get('MESH_ACCUM294', '1') == '1'):
            ARGS.accum = (16 if os.environ.get('MESH_ACCUM344', '1') == '1'
                          else 8 if os.environ.get('MESH_ACCUM309', '1') == '1'
                          else 4 if os.environ.get('MESH_ACCUM297', '1') == '1' else 2)
        # Random-init routing can send almost every token to the same experts.
        # Bound padding per expert instead of allocating E * max(counts) rows.
        # Use the rank-generic FusedBlock; adapter expansion is rank16-only.
        if ARGS.mode == 'packed' and ARGS.native_backward and not ARGS.bucket_group:
            ARGS.bucket_group=1
            ARGS.pointer_buckets=True
        # Bucket backward: decode each bucket's resident lossless 2bit
        # transpose inside the native FP4 dgrad mainloop (qualified
        # consumer backend, hash-pinned binary) instead of materializing
        # a transient expanded FP4 transpose per bucket per backward.
        # Same seed/dims/alphas as CompactBucketBackend.backward; this
        # is also the prerequisite backend for the fused-adapter chain.
        if (ARGS.mode == 'packed' and ARGS.native_backward and
                ARGS.fused_experts and ARGS.compact_dgrad and
                ARGS.pointer_buckets and ARGS.bucket_group == 1):
            ARGS.consumer_dgrad=True
            os.environ.setdefault('SPARKNET_S12_CONSUMER_DGRAD_PREBUILT',
                str(ROOT.parent/'compact_dgrad'/'onchip_consumer'/'cache'/
                    'sparknet_s12_consumer_dgrad'/'sparknet_s12_consumer_dgrad.so'))
        # Per-expert optimizer views retain independent states and inactive
        # skips. Queue their unchanged native updates, then wait once per step.
        if ARGS.mode == 'packed':
            ARGS.single_sync_optimizer=True
            # Apply clipping inside the update instead of scaling gradients
            # in a separate pass over all FP32 masters' gradients.
            ARGS.fused_clip=True
            # Reduce CE in FP32 directly from the BF16 head logits, avoiding
            # full FP32 logits and log-softmax buffers for every loss chunk.
            ARGS.fused_ce=True
            # Cast the FP32 tied head weight to BF16 once per step instead of
            # once per loss chunk (autocast cache_enabled=False re-casts on
            # every chunk forward and checkpoint replay). The plain cached
            # head returns each chunk's BF16-rounded wgrad widened to FP32
            # through autograd, so it composes with the tied embedding
            # gradient; the fused-accum variant owns .grad and forbids tying.
            if ARGS.fused_head_accum:
                ap.error('fine3 tied head requires the plain cached head, not --fused-head-accum')
            ARGS.cached_head=True
            # Bit-exact specialized AdamW8bit uint8 block update
            # (optimizer_v3, qualified against installed bitsandbytes
            # 0.50.1); FP32-state tensors keep the native fallback inside
            # its wrapper, and clipping/single-sync installed above are
            # its prerequisites. The prebuilt binary ships in this tree
            # and is hash-pinned by the wrapper; setdefault lets a bench
            # wrapper that already exports the path win.
            ARGS.optimizer_v3=True
            os.environ.setdefault('SPARKNET_S12_OPTIMIZER_PREBUILT',
                str(ROOT.parent/'optimizer_v3'/'cache'/
                    'sparknet_s12_optimizer_v3'/'sparknet_s12_optimizer_v3.so'))
            # Layer checkpoints already bound activation storage. An additional
            # whole-trunk checkpoint replays those layers a second time.
            # Keep the outer fallback when layer checkpointing is unavailable.
            if os.environ.get('MESH_ACT_CHECKPOINT', '0') == '1':
                ARGS.checkpoint_trunk=False
                # Retain all MoE layers' existing autograd tensors to avoid
                # replaying their expert forward. FusedBlock no longer saves
                # h (the down-adapter wgrad rebuilds relu2(pre) inside its
                # kernel), the wide BF16 adapter-bank casts (it saves the
                # FP32 master views and converts in-kernel), nor the
                # dispatched bucket inputs (the da wgrad gathers their rows
                # from the dispatch source in-kernel; iteration 23 measured
                # peak 100.8 GiB at 22 retained layers with that freeing).
                # Group1 bounds total padded rows; keep this memory policy at
                # the measured 4K/B1.
                if (ARGS.native_backward and ARGS.fused_experts and
                        ARGS.bucket_group == 1 and ARGS.seq == 4096 and
                        ARGS.batch_size == 1 and not ARGS.uncheckpoint_last_moe):
                    ARGS.uncheckpoint_last_moe=n_moe
                # Retain the loss chunks instead of replaying the head+CE
                # forward in the backward (0.078 s recompute in PROFILE.md).
                # With the fused CE and cached BF16 head forced above, the
                # retained tensors are the four chunks' BF16 logits
                # (4096 x 201216 x 2 B = 1.54 GiB total, freed chunk-by-chunk
                # as the head backward runs first) plus per-row CE stats;
                # iteration 24 measured 100.77 GiB peak against the 104 GiB
                # cap at this exact geometry. Without fused_ce the retained
                # FP32 logits/softmax would be ~4x larger, so keep the
                # checkpoint there and at every unmeasured geometry.
                if (ARGS.fused_ce and ARGS.cached_head and
                        ARGS.seq == 4096 and ARGS.batch_size == 1):
                    ARGS.checkpoint_loss=False
                # Iter247: retain the last 6 EDA (pattern 'R') mixers instead
                # of checkpoint-replaying them. Replay re-runs the merged
                # projections, conv/L2 chain and the native244 recurrence
                # forward (~6-9 ms/layer); retention keeps ~0.35-0.42 GB of
                # saved tensors per layer (~2.1-2.5 GB total) against the
                # ~4.7 GiB headroom under the 104 GiB cap at the iter244
                # peak (106.53 GB). Same ops, no replay: gradient semantics
                # unchanged. The retention gate below keys off
                # MESH_GDN2_DISABLE_RECOMPUTE, which only gdn2.py reads;
                # fine3 has no GDN2 layers, so forcing it here is inert
                # outside that gate. MESH_EDA_RETAIN247=0 kills the default.
                if (not ARGS.retain_mixer_ids and ARGS.seq == 4096 and
                        ARGS.batch_size == 1 and
                        os.environ.get('MESH_EDA_RETAIN247', '1') == '1'):
                    _r_ids=[i for i,ch in enumerate(c.hybrid_override_pattern)
                            if ch == 'R']
                    # Iter288: on fine3_f7168_k10 the step peaks at
                    # ~78 GiB (iter287 re-baseline), ~30 GiB under the
                    # cap, vs ~107-111 GB on fine3 where widening EDA
                    # retention past the last 6 measured net-negative
                    # and was attributed to allocator tax under memory
                    # pressure (iters 248/280; iter284's +50/+70 ms
                    # retained-SWA tax at 110 GB peak). Retain ALL 12
                    # EDA mixers: deletes the 6 remaining EDA checkpoint
                    # replays (merged projections + conv/L2 + native244
                    # recurrence + FLA bundle reconstruction in the
                    # backward) at ~0.35-0.42 GB/layer saved tensors
                    # (~2.1-2.5 GB total; mixer saved tensors are
                    # unchanged by the f/k shape change). Early SWA
                    # mixers stay checkpointed (one change, attribution).
                    # Semantics identical: same first-forward graph, no
                    # replay. MESH_EDA_RETAIN_ALL288=0 restores the
                    # iter287 baseline ids exactly.
                    if os.environ.get('MESH_EDA_RETAIN_ALL288', '1') == '1':
                        _keep=list(_r_ids)
                        print(f'[edaret288] retaining all EDA mixers; r_ids={_r_ids}', flush=True)
                    else:
                        _keep=list(_r_ids[-6:])
                    # Iter283: also retain the 4 MSA ('*') mixers. Their
                    # checkpoint replay redoes the sparse index scoring +
                    # top-16 block selection and the block-attention
                    # forward; SWA mixers stay checkpointed (cheap
                    # sliding-window replay; all-10 attention retention
                    # measured -0.74% at iter129 on the pre-native tree).
                    # Saved tensors ~0.13 GiB/layer (iter129 budget).
                    # MESH_MSA_RETAIN283=0 restores the accepted ids.
                    if os.environ.get('MESH_MSA_RETAIN283', '1') == '1':
                        _keep+= [i for i,ch in enumerate(
                            c.hybrid_override_pattern) if ch == '*']
                        print(f'[msaret283] retaining MSA mixers; ids={sorted(_keep)}', flush=True)
                    # Iter287: also retain the last 3 SWA ('W') mixers only
                    # (ids 26, 36, 42). Iter284 retained all 6 SWA and paid
                    # +50 ms fwd / +70 ms bwd of allocator tax, which scales
                    # with retained bytes x hold duration; the early SWAs
                    # (0, 8, 16) pin their ~132 MB each across almost the
                    # whole forward. The last three are freed first in the
                    # backward and held across at most ~8 subsequent blocks,
                    # so their replay deletion (merged qkv + RoPE + flex
                    # sliding-window forward + o_proj, ~4 ms/layer component
                    # price, iter284) is tested at the minimum-tax end of
                    # the axis. Semantics identical (same first-forward
                    # graph, no RNG in the SWA path).
                    # MESH_SWA_RETAIN287=0 restores the accepted iter283 ids.
                    if os.environ.get('MESH_SWA_RETAIN287', '1') == '1':
                        _w_ids=[i for i,ch in enumerate(
                            c.hybrid_override_pattern) if ch == 'W']
                        # [swaret300] Iter289 measured all-6 SWA retention
                        # +0.55% at A1 (1302.74 vs 1295.57, peak +0.24 GiB)
                        # on this shape: also retain the early SWAs, so no
                        # mixer checkpoint replay remains. At A2 the replay
                        # is paid twice per optimizer step and the retained
                        # graph is freed between micro-batches, so peak
                        # grows only by the ~0.4 GiB early-SWA saved set.
                        # MESH_SWA_RETAIN_ALL300=0 restores last-3 exactly.
                        if os.environ.get('MESH_SWA_RETAIN_ALL300', '1') == '1':
                            _keep+= _w_ids
                            print(f'[swaret300] retaining all-6 SWA mixers; ids={sorted(_keep)}', flush=True)
                        else:
                            _keep+= _w_ids[-3:]
                            print(f'[swaret287] retaining last-3 SWA mixers; ids={sorted(_keep)}', flush=True)
                    ARGS.retain_mixer_ids=','.join(map(str, sorted(_keep)))
                    os.environ['MESH_GDN2_DISABLE_RECOMPUTE']='1'
    ARGS.experts=c.n_routed_experts;ARGS.topk=c.num_experts_per_tok
    if ARGS.loss_chunk < 1: ap.error('--loss-chunk must be positive')
    if ARGS.seq < 1: ap.error('--seq must be positive')
    if ARGS.batch_size==2 and (ARGS.seq!=4096 or not (ARGS.candidate == 'w2048_compact' or is_fine3(ARGS.candidate))):
        ap.error('--batch-size 2 is qualified only for the compact model with --seq 4096')
    sys.path.insert(0,str(ROOT.parent))
    from batching.contract import BatchGeometry
    geometry=BatchGeometry(ARGS.batch_size,ARGS.seq,ARGS.accum)
    if ARGS.optimizer_v3 and not (ARGS.fused_clip and ARGS.single_sync_optimizer):
        ap.error('--optimizer-v3 requires qualified fused clipping and single-sync optimizer')
    if ARGS.retain_mixer_ids:
        try:
            retain_ids=[int(x) for x in ARGS.retain_mixer_ids.split(',')]
        except ValueError:
            ap.error('--retain-mixer-ids must be comma-separated integer model.layers indices')
        if (len(set(retain_ids))!=len(retain_ids) or
                any(i<0 or i>=c.n_layers or c.hybrid_override_pattern[i] not in 'RW*' for i in retain_ids)):
            ap.error('--retain-mixer-ids requires distinct mixer indices in the candidate pattern')
        if (not (ARGS.candidate == 'w2048_compact' or is_fine3(ARGS.candidate)) or ARGS.checkpoint_trunk or
                ARGS.uncheckpoint_last_moe!=n_moe or ARGS.fused_bar_join):
            ap.error('--retain-mixer-ids requires compact experts, all MoEs retained, no outer checkpoint or BAR replacement')
    if not 0 <= ARGS.compact_dgrad_layers <= n_moe:
        ap.error(f'--compact-dgrad-layers must be between0 and{n_moe}')
    if ARGS.compact_dgrad and ARGS.compact_dgrad_layers:
        ap.error('Choose all-layer --compact-dgrad or partial --compact-dgrad-layers')
    if ARGS.consumer_dgrad and not ((ARGS.compact_dgrad or ARGS.compact_dgrad_layers) and ARGS.native_backward and (
            ARGS.bucket_group == 8 or (is_fine3(ARGS.candidate) and ARGS.bucket_group == 1))):
        ap.error('--consumer-dgrad requires compact backward banks and qualified native group8 (or fine3 group1) buckets')
    if ARGS.fused_up_adapter and not (ARGS.consumer_dgrad and
            (ARGS.compact_dgrad or ARGS.compact_dgrad_layers == n_moe) and
            ARGS.uncheckpoint_last_moe == n_moe and ARGS.compact_retention == 3 and
            ARGS.fused_recompute_wgrad and ARGS.forward_version == 'v2' and ARGS.rank == 16):
        ap.error('--fused-up-adapter requires qualified all32 consumer banks, retained policy3, rank16, V2 forward and reconstruction wgrad')
    if ARGS.fused_down_adapter and not ARGS.fused_up_adapter:
        ap.error('--fused-down-adapter requires the qualified fused-up configuration')
    if ARGS.compact_forward_adapter and not ARGS.fused_down_adapter:
        ap.error('--compact-forward-adapter requires the qualified all32 consumer/up/down/RecomputeWgrad configuration')
    if ARGS.shared_compact_scales and not ARGS.compact_forward_adapter:
        ap.error('--shared-compact-scales requires qualified compact forward bucket projections')
    if ARGS.adapter_grad_arena and not (ARGS.fused_down_adapter and not ARGS.checkpoint_trunk):
        ap.error('--adapter-grad-arena requires selected both-fused all32 consumer/retention3/RecomputeWgrad and --no-checkpoint-trunk')
    if ARGS.fused_head_accum and not ARGS.cached_head:
        ap.error('--fused-head-accum requires --cached-head')
    if not 0 <= ARGS.uncheckpoint_last_moe <= n_moe:
        ap.error(f'--uncheckpoint-last-moe must be between0 and{n_moe}')
    if ARGS.compact_retention and not (ARGS.uncheckpoint_last_moe and ARGS.pointer_buckets and ARGS.fused_expand and ARGS.adapter_version == 'v2'):
        ap.error('--compact-retention requires retained MoE layers, pointer buckets and adapter V2')
    if ARGS.fused_wgrad and not (ARGS.pointer_buckets and ARGS.fused_expand and ARGS.adapter_version == 'v2'):
        ap.error('--fused-wgrad requires pointer buckets and adapter V2')
    if ARGS.fused_recompute_wgrad and not (ARGS.fused_wgrad and ARGS.compact_retention == 3):
        ap.error('--fused-recompute-wgrad requires fused wgrad and qualified compact retention policy3')
    if ARGS.fused_bar_join and os.environ.get('MESH_BAR_SPLIT_OUTPUTS') != '1':
        ap.error('--fused-bar-join requires the qualified MESH_BAR_SPLIT_OUTPUTS=1 path')
    if ARGS.mode != 'packed' and (ARGS.native_backward or ARGS.fused_experts or ARGS.forward_version != 'v1'):
        ap.error('Expert kernel options require --mode packed')
    if ARGS.bucket_group and (ARGS.mode != 'packed' or not ARGS.native_backward or not ARGS.fused_experts or ARGS.bucket_group < 1):
        ap.error('Capacity buckets require packed mode, native backward, fused experts and a positive group size')
    if ARGS.pointer_buckets and not ARGS.bucket_group:
        ap.error('--pointer-buckets requires --bucket-group')
    if ARGS.joined_routing or ARGS.compact_dgrad or ARGS.compact_dgrad_layers:
        if ARGS.mode != 'packed' or not ARGS.native_backward or not ARGS.fused_experts:
            ap.error('Joined routing/compact dgrad require packed native fused experts')
        if ARGS.bucket_group and ARGS.joined_routing:
            ap.error('Joined routing requires unbucketed experts')
        if ARGS.bucket_group and (ARGS.compact_dgrad or ARGS.compact_dgrad_layers) and not (ARGS.pointer_buckets and (
                (ARGS.fused_expand and ARGS.adapter_version == 'v2') or
                (is_fine3(ARGS.candidate) and not ARGS.fused_expand))):
            ap.error('Compact bucket dgrad requires pointer buckets and adapter V2 or fine3 rank-generic fused experts')
    if ARGS.fused_expand and (ARGS.mode != 'packed' or not ARGS.fused_experts or ARGS.joined_routing):
        ap.error('Fused adapter expansion requires packed fused experts without joined routing')
    if ARGS.fused_expand and ARGS.rank != 16:
        ap.error('Fused adapter expansion is qualified for rank16 only')
    if ARGS.adapter_version != 'v1' and not ARGS.fused_expand:
        ap.error('--adapter-version requires --fused-expand')
    os.environ['MESH_SWA_FLEX']='1' if ARGS.swa_flex else '0'
    import bitsandbytes as bnb
    torch.manual_seed(20260914)
    torch.cuda.set_device(0)
    torch.cuda.set_per_process_memory_fraction(
        min(1.,ARGS.max_live_gib*2**30/torch.cuda.get_device_properties(0).total_memory))
    m=memory();INITIAL_SWAP=m['SwapTotal']-m['SwapFree']
    log('start',args=vars(ARGS),torch=torch.__version__,cuda=torch.version.cuda,bnb=bnb.__version__,memory=m)
    bootstrap.load()
    sys.path[:0]=[str(ROOT.parent/'backward'),str(ROOT.parent/'forward'),str(ROOT.parent/'packed')]
    if ARGS.fused_clip:
        sys.path.insert(0,str(ROOT.parent/'optimizer'))
        import fused_clip
    if ARGS.single_sync_optimizer:
        sys.path.insert(0,str(ROOT.parent/'optimizer_v2'))
        import single_sync
    if ARGS.optimizer_v3:
        sys.path.insert(0,str(ROOT.parent/'optimizer_v3'))
        import optimizer_native
        optimizer_native.load_extension()
    if ARGS.fused_expand:
        sys.path[:0]=[str(ROOT.parent/'adapter_fusion'),str(ROOT.parent/'packed_v2')]
        if ARGS.adapter_version == 'v2':
            sys.path.insert(0,str(ROOT.parent/'adapter_fusion'/'v2'))
            from block_v2 import install
        else:
            from block import install
        install()
    if ARGS.fused_wgrad:
        sys.path[:0]=[str(ROOT.parent/p) for p in ('adapter_wgrad','packed_v4','packed_v3','checkpoint_compact')]
        from wgrad_install import install_wgrad_classes
        install_wgrad_classes(include_compact=bool(ARGS.compact_retention))
    if ARGS.fused_recompute_wgrad:
        sys.path.insert(0,str(ROOT.parent/'recompute_wgrad'))
        import compact_block
        from compact_wgrad import CompactWgradBlock
        from recompute_block import RecomputeWgradBlock
        if compact_block.CompactBlock is not CompactWgradBlock:
            raise RuntimeError('Install qualified compact wgrad before reconstruction fusion')
        # Compact bucket closures capture this class at construction; install
        # before creating either compact or native backward bucket views.
        compact_block.CompactBlock=RecomputeWgradBlock
    if ARGS.forward_version == 'v2':
        sys.path.insert(0,str(ROOT.parent/'forward'/'v2'))
        import packed_forward
    if ARGS.mode in ('device','packed'):
        import device_backward
        device_backward.load_extension()
        if ARGS.mode == 'device': device_backward.patch_frozen_linear(tp)
    if ARGS.mode == 'packed':
        import sparse_batched
        sparse_batched.load_extension()
        if ARGS.native_backward:
            import dense_batched
            dense_batched.load_extension()
    if ARGS.consumer_dgrad:
        sys.path[:0]=[str(ROOT.parent),str(ROOT.parent/'compact_dgrad'),str(ROOT.parent/'compact_dgrad'/'onchip_consumer')]
        import consumer_backend
        # Make the qualified binary visible to the common receipt hash collector.
        consumer_backend._EXT=consumer_backend.load_extension()
    if ARGS.fused_up_adapter:
        sys.path.insert(0,str(ROOT.parent/'forward'/'fused_adapter_epilogue'))
        import fused_up_block
        fused_up_block.extension()
    if ARGS.fused_down_adapter:
        sys.path.insert(0,str(ROOT.parent/'forward'/'fused_down_adapter_epilogue'))
        import fused_down_block
        fused_down_block.extension()
    if ARGS.compact_forward_adapter:
        key='compact_dgrad.onchip_consumer.consumer_backend'
        if key in sys.modules and sys.modules[key] is not consumer_backend:
            raise RuntimeError('Conflicting consumer module identity before compact forward conversion')
        sys.modules[key]=consumer_backend
        sys.path.insert(0,str(ROOT.parent/'forward'/'compact_payload_adapter'))
        import compact_adapter_block
        compact_adapter_block.extension()
        from forward.compact_payload import projection as compact_forward_projection
        compact_forward_projection.load_extension()
    if ARGS.shared_compact_scales:
        from forward.compact_payload_adapter.shared_scales import shared_scales
    if ARGS.adapter_grad_arena:
        sys.path.insert(0,str(ROOT.parent/'adapter_grad_arena'))
        import arena, destinations, arena_block
        import adapter_grad_arena.install
    # Construct every mixer and MoE in the selected candidate's full pattern.
    log('config',config=dataclasses.asdict(c),pattern_counts={s:c.hybrid_override_pattern.count(s) for s in 'REW*'})
    t=time.perf_counter()
    with torch.device('cuda'):
        model=SparkHybrid(c)
    if ARGS.fused_ce:
        sys.path.insert(0,str(ROOT.parent/'trunk_opt'))
        from fused_ce import cross_entropy_sum
    cached_head=None
    if ARGS.cached_head:
        sys.path.insert(0,str(ROOT.parent/'head_cache'))
        from cached_head import CachedBF16Head
        cached_head=CachedBF16Head(model.lm_head.weight)
        if ARGS.fused_head_accum:
            sys.path.insert(0,str(ROOT.parent/'optimizer_v2'/'head_accum'))
            from head import FusedAccumBF16Head
            cached_head=FusedAccumBF16Head(model.lm_head.weight)
    if ARGS.fused_msa_selector:
        sys.path.insert(0,str(ROOT.parent/'msa_selector'))
        from selector import install as install_msa_selector
        from mesh.model.attention import MSAAttentionLayer
        for layer in model.layers:
            if isinstance(layer,MSAAttentionLayer): install_msa_selector(layer)
    gdn_caches=[]
    if ARGS.fused_bar_join:
        import importlib.util
        bar_path=ROOT.parent/'memory_ops'/'bar_join'
        sys.path.insert(0,str(bar_path))
        spec=importlib.util.spec_from_file_location('sparknet_bar_join_install',bar_path/'install.py')
        bar_module=importlib.util.module_from_spec(spec)
        sys.modules[spec.name]=bar_module
        spec.loader.exec_module(bar_module)
        bar_module.install_bar_join(model)
    if ARGS.cached_gdn_projection:
        sys.path.insert(0,str(ROOT.parent/'trunk_cache'))
        import cast_cat
        from cached_projection import install_gdn_projection_cache
        if os.environ.get('GDN2_FUSED_PROJ','1') != '1':
            raise ValueError('Cached GDN projection requires GDN2_FUSED_PROJ=1')
        gdn_caches=[install_gdn_projection_cache(layer._fast_impl) for layer in model.layers
                    if type(layer).__name__ == 'GatedDeltaNet2Layer']
        if len(gdn_caches) != n_recurrent: raise ValueError(f'Expected{n_recurrent} native GDN layers')
    model.train()
    if ARGS.retain_mixer_ids:
        if os.environ.get('MESH_GDN2_DISABLE_RECOMPUTE')!='1':
            raise ValueError('Mixer retention requires qualified native GDN saved activations')
        sys.path.insert(0,str(ROOT.parent))
        from mixer_retention.policy import install as install_mixer_retention
        model._mixer_retention_metadata=install_mixer_retention(
            model,[int(x) for x in ARGS.retain_mixer_ids.split(',')])
    if ARGS.profile_step >= 0:
        for i,layer in enumerate(model.layers):
            label=f'layer_{i}_{type(layer).__name__}'
            def pre_hook(module, inputs, label=label):
                torch.cuda.nvtx.range_push(label)
            def post_hook(module, inputs, output):
                torch.cuda.nvtx.range_pop()
            layer.register_forward_pre_hook(pre_hook)
            # Checkpoint replay can raise its internal early-stop exception.
            layer.register_forward_hook(post_hook,always_call=True)
    moes=[m for m in model.layers if isinstance(m,SparkMoE)]
    recurrent=[m for m in model.layers if hasattr(m,'_fast_impl')]
    assert len(model.layers)==c.n_layers and len(moes)==n_moe and len(recurrent)==n_recurrent
    assert all(m._fast_impl is not None for m in recurrent),'reference GDN2 is forbidden'
    assert all(len(getattr(m,'shared_experts',()))==c.n_shared_experts for m in moes)
    assert model.lm_head.weight.dtype==torch.float32,'head master must remain FP32'
    if c.tie_word_embeddings:
        assert model.lm_head.weight is model.embed.weight,'candidate requires tied embeddings'
    base_count=n_moe*ARGS.experts*2*c.moe_latent_dim*c.moe_intermediate_size
    adapter_count=sum(p.numel() for m in moes for p in (m.packed.parameters() if m.packed is not None else m.experts.parameters()))
    registered=sum(p.numel() for p in model.parameters())
    trainable=sum(p.numel() for p in model.parameters() if p.requires_grad)
    base_bytes=tp.base_bytes([b for m in moes for b in (m.packed.backend.bases if m.packed is not None else [e.base for e in m.experts])])
    if ARGS.compact_dgrad or ARGS.compact_dgrad_layers:
        from compact import resident_base_bytes
        base_bytes=resident_base_bytes([m.packed.backend for m in moes])
    if ARGS.compact_forward_adapter and base_bytes != 34352148480:
        raise RuntimeError(f'Combined compact expert base census mismatch: {base_bytes}')
    counts=dict(routed_base_parameters=base_count,adapter_parameters=adapter_count,
        registered_parameters=registered,trainable_parameters=trainable,model_parameters_excluding_adapters=base_count+registered-adapter_count,
        model_plus_adapters=base_count+registered,retained_base_bytes=base_bytes,
        active_routed_parameters=n_moe*ARGS.topk*2*c.moe_latent_dim*c.moe_intermediate_size,
        active_parameters=n_moe*ARGS.topk*2*c.moe_latent_dim*c.moe_intermediate_size+registered-adapter_count)
    log('constructed',seconds=time.perf_counter()-t,counts=counts,memory=memory())
    assert counts['model_parameters_excluding_adapters']==candidate['census']['total_parameters'],(counts,candidate['census'])
    result=dict(args=vars(ARGS),config=dataclasses.asdict(c),counts=counts,steps=[],scope='single-device learner: full hybrid stack, all resident frozen sparse bases, trainable trunk/router/r16 adapters; no owner fold or network')
    result['implementation_hashes']={}
    result['batch_geometry']=dict(batch_size=geometry.batch_size,
        sequence_length=geometry.sequence_length,total_tokens=geometry.total_tokens,
        independent_sequences=True)
    if ARGS.retain_mixer_ids:
        result['mixer_retention']=model._mixer_retention_metadata
    if ARGS.mode == 'packed':
        compact_ids=[m.layer_id for m in moes if hasattr(m.packed.backend,'compact_transpose_banks')]
        native_ids=[m.layer_id for m in moes if hasattr(m.packed.backend,'native_transpose_banks')]
        expected_ids=list(range(n_moe if ARGS.compact_dgrad else ARGS.compact_dgrad_layers))
        if compact_ids != expected_ids:
            raise RuntimeError('Actual compact bank selection differs from requested layers')
        if ARGS.native_backward and sorted(compact_ids+native_ids) != list(range(n_moe)):
            raise RuntimeError('Each layer must own exactly one backward bank representation')
        result['expert_base_layout']=dict(compact_layers=compact_ids,native_layers=native_ids,
            compact_saving_bytes=len(compact_ids)*613416960)
        fused_up_layers={m.layer_id:m.packed.fused_up_backward_name for m in moes
                         if hasattr(m.packed,'fused_up_backward_name')}
        if ARGS.fused_up_adapter and fused_up_layers != dict.fromkeys(range(n_moe),'RecomputeWgradBlock'):
            raise RuntimeError('Every fused-up layer must retain the selected reconstruction backward')
        result['fused_up_layers']=fused_up_layers
        fused_down_layers={m.layer_id:m.packed.fused_down_backward_name for m in moes
                           if hasattr(m.packed,'fused_down_backward_name')}
        if ARGS.fused_down_adapter and fused_down_layers != dict.fromkeys(range(n_moe),'RecomputeWgradBlock'):
            raise RuntimeError('Every fused-down layer must retain the selected reconstruction backward')
        result['fused_down_layers']=fused_down_layers
        compact_forward_layers={m.layer_id:m.packed.compact_forward_backward_name for m in moes
                                if hasattr(m.packed,'compact_forward_backward_name')}
        if ARGS.compact_forward_adapter:
            if compact_forward_layers != dict.fromkeys(range(n_moe),'RecomputeWgradBlock'):
                raise RuntimeError('All32 combined layers must preserve reconstruction backward')
            metadata=[m.packed.backend.compact_forward_metadata for m in moes]
            if sum(v['saved_bytes'] for v in metadata) != 9814671360:
                raise RuntimeError('Compact forward saved-byte census mismatch')
            if any(v['global_decode_scratch_bytes'] != 0 for v in metadata):
                raise RuntimeError('Combined path must not globally expand compact forward payload')
            result['expert_base_layout']['compact_forward_saving_bytes']=9814671360
            result['expert_base_layout']['compact_forward_layers']=list(compact_forward_layers)
        result['compact_forward_layers']=compact_forward_layers
        arena_layers={m.layer_id:m.packed.adapter_grad_arena_backward_name for m in moes
                      if hasattr(m.packed,'adapter_grad_arena_backward_name')}
        if ARGS.adapter_grad_arena and arena_layers != dict.fromkeys(range(n_moe),'RecomputeWgradBlock'):
            raise RuntimeError('All32 arena layers must retain selected reconstruction gradients')
        result['adapter_grad_arena_layers']=arena_layers
        if ARGS.shared_compact_scales:
            from forward.compact_payload.install import buckets_from_forward
            records={m.layer_id:m.packed.shared_compact_scale_metadata for m in moes}
            scales={}
            for m in moes:
                if any(p.unit_scales is not None for p in m.packed.backend.projections.values()):
                    raise RuntimeError('Unused parent unit scales must remain unallocated')
                for b in buckets_from_forward(m.packed.forward):
                    for p in b.projections.values():
                        t=p.unit_scales
                        scales[t.untyped_storage().data_ptr()]=t.untyped_storage().nbytes()
            if (len(records)!=n_moe or len(scales)!=4 or sum(scales.values())!=3538944 or
                    any(v['projections']!=66 or v['unique_scales']!=4 for v in records.values())):
                raise RuntimeError('Shared unit-scale ownership census mismatch')
            result['shared_compact_scales']=dict(layers=records,unique_allocations=4,
                cuda_bytes=sum(scales.values()),private_layout_bytes=2453667840,
                saved_scale_bytes=2450128896,parent_scale_planes_allocated=0)
    for name in ('__main__','bootstrap','train_path','activation','device_backward',
                 'dense_batched','sparse_batched','packed_forward','layer','fp4_backend','fused_up_block','fused_down_block','compact_adapter_block','forward.compact_payload.projection','forward.compact_payload.install','forward.compact_payload_adapter.shared_scales.shared_scales','arena','destinations','arena_block','adapter_grad_arena.install','optimizer_native','mixer_retention.policy','batching.contract',
                 'fused','bucketed','pointer_routing','fused_clip','single_sync','selector','cached_projection','cast_cat','wgrad','wgrad_block','compact_wgrad','wgrad_install','recompute_wgrad','recompute_block','sparknet_bar_join_install','join','consumer_backend','compact','compact_block','compact_bucket.backend','joined_routing','cached_head','head','fused_ce','block','block_v2','fused_expand','fused_expand_v2','routing_kernels','mesh.model.hybrid','mesh.model.attention',
                 'mesh.model.gdn2','mesh.model.router'):
        module=sys.modules.get(name)
        path=getattr(module,'__file__',None)
        if path and Path(path).is_file():
            result['implementation_hashes'][name]=dict(path=path,sha256=hashlib.sha256(Path(path).read_bytes()).hexdigest())
        extension=getattr(module,'_EXT',None) or getattr(module,'_EXTENSION',None)
        binary=getattr(extension,'__file__',None)
        if binary and Path(binary).is_file():
            result['implementation_hashes'][name+'.binary']=dict(path=binary,sha256=hashlib.sha256(Path(binary).read_bytes()).hexdigest())
    result['execution_environment']={k:os.environ.get(k) for k in (
        'MESH_ACT_CHECKPOINT','MESH_GDN2_DISABLE_RECOMPUTE','MESH_SWA_FLEX',
        'MESH_BAR_SPLIT_OUTPUTS','MESH_MSA_KV_PRECISION','TORCH_EXTENSIONS_DIR','CUDA_HOME')}
    result['hardware']=str(torch.cuda.get_device_properties(0))
    if ARGS.construct_only:
        Path(ARGS.output).write_text(json.dumps(result,indent=2));return
    expert_optimizer=None
    optimizer_parameters=model.parameters()
    if is_fine3(ARGS.candidate) and ARGS.mode == 'packed':
        from fine3_runtime import PerExpertOptimizerViews
        expert_optimizer=PerExpertOptimizerViews([m.packed for m in moes])
        optimizer_parameters=expert_optimizer.parameters(model)
    opt=bnb.optim.AdamW8bit(optimizer_parameters,lr=3.75e-5,betas=(.9,.95),eps=1e-8,weight_decay=.01,min_8bit_size=4096)
    gen=torch.Generator(device='cuda').manual_seed(51)
    if ARGS.fused_clip:
        import fused_clip
        fused_clip.install(opt)
    if ARGS.single_sync_optimizer:
        sys.path.insert(0,str(ROOT.parent/'optimizer_v2'))
        from single_sync import install as install_single_sync
        install_single_sync(opt)
    if ARGS.optimizer_v3:
        from optimizer_native import install as install_optimizer_v3
        install_optimizer_v3(opt)
        result['optimizer_v3']=dict(installed=True,
            uint8_parameter_tensors=sum(p.numel()>=4096 for g in opt.param_groups for p in g['params'] if p.requires_grad),
            uint8_parameter_elements=sum(p.numel() for g in opt.param_groups for p in g['params'] if p.requires_grad and p.numel()>=4096),
            fp32_state_fallback=True)
    if expert_optimizer is not None:
        expert_optimizer.install(opt)
    if os.environ.get('MESH_BETA330','1')=='1': # beta330: direct grad accumulation (beta329 trunk linears + tied-embedding direct index_add); MESH_BETA330=0 restores stock accumulation everywhere (eda _MergedHProj reads the same env). Tied weight excluded from the linear path: cached_head owns its wgrad; its embedding grad uses the direct index_add path.
        sys.path.insert(0,str(ROOT.parent/'beta_wgrad')) # beta330
        import beta_wgrad # beta330
        result['beta_wgrad330']=beta_wgrad.install(exclude=(model.embed.weight,),embed=(model.embed.weight,)) # beta330
        import mesh.model.eda as _eda330 # beta330
        result['merged_beta330']=_eda330._MERGED_BETA330_STATS # beta330
    try: # beta331: wide adapter-bank direct grad accumulation counters (compact_bucket.backend; MESH_BETA331=0 restores stock split/cat accumulation)
        from compact_bucket.backend import BETA331_STATS as _b331_stats # beta331
        result['beta331']=_b331_stats # beta331
        from compact_bucket.backend import BETA337_STATS as _b337_stats # beta337
        result['beta337']=_b337_stats # beta337: producer-direct wide-bank .grad writes (MESH_BETA337=0 in fused.py restores beta331 passes)
        result['beta338']=_b337_stats # beta338: same dict; da/dd keys count narrow-bank producer-direct writes (MESH_BETA338=0 restores beta337-only wiring)
    except Exception: # beta331
        pass # beta331
    probe_params=[model.embed.weight,moes[0].router.gate.weight,
                  moes[0].packed.up_A if moes[0].packed is not None else moes[0].experts[0].up_A]
    result['protocol']='Common baseline/candidate timer: zero_grad, forward, loss, backward, clipping, optimizer and router maintenance; diagnostic checks/probe copies outside timer. Random-data feasibility, not quality.'
    from energy import NvmlEnergy
    energy=NvmlEnergy()
    result['energy_scope']='NVML GPU sensor, not wall power'
    result['mode']=ARGS.mode
    result['instrumentation_changed_from_historical']=True
    _kp290_on=os.environ.get('MESH_KP290','1')=='1' and ARGS.warmup>=1 # KP290_ONLY
    def _kp290_start(): # KP290_ONLY
        from torch.profiler import ProfilerActivity, profile # KP290_ONLY
        p=profile(activities=[ProfilerActivity.CUDA]) # KP290_ONLY
        p.__enter__() # KP290_ONLY
        return p # KP290_ONLY
    def _kp290_stop(p,tag): # KP290_ONLY
        torch.cuda.synchronize() # KP290_ONLY
        p.__exit__(None,None,None) # KP290_ONLY
        rows=[] # KP290_ONLY
        for evt in p.key_averages(): # KP290_ONLY
            t=getattr(evt,'self_device_time_total',0) or getattr(evt,'self_cuda_time_total',0) # KP290_ONLY
            if t: rows.append([str(evt.key),int(evt.count),float(t)/1e6]) # KP290_ONLY
        rows.sort(key=lambda r:-r[2]) # KP290_ONLY
        rows=rows[:200] # KP290_ONLY
        for r in rows: print(tag,r,flush=True) # KP290_ONLY
        print(tag+'TOTAL',[sum(r[1] for r in rows),sum(r[2] for r in rows)],flush=True) # KP290_ONLY
        return rows # KP290_ONLY
    for step in range(ARGS.steps):
        if step == ARGS.profile_step:
            torch.cuda.synchronize()
            torch.cuda.cudart().cudaProfilerStart()
        guard(ARGS.reserve_gib)
        for m in moes:m.step_id=step
        for layer in model.layers:
            if hasattr(layer,'set_training_step'):layer.set_training_step(step)
        micro_batches=[(
            torch.randint(c.vocab_size,(geometry.batch_size,geometry.sequence_length),device='cuda',generator=gen),
            torch.randint(c.vocab_size,(geometry.batch_size,geometry.sequence_length),device='cuda',generator=gen))
            for _ in range(geometry.micro_batches)]
        before=[p.detach().reshape(-1)[:256].clone() for p in probe_params]
        torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();energy_before=energy.sample();start=time.perf_counter()
        if step == ARGS.profile_step: # SPARKNET_OP_CENSUS_ONLY
            from profile_analysis.op_census import OperationCensus # SPARKNET_OP_CENSUS_ONLY
            op_census = OperationCensus() # SPARKNET_OP_CENSUS_ONLY
            op_census.phase = 'setup' # SPARKNET_OP_CENSUS_ONLY
            op_census.__enter__() # SPARKNET_OP_CENSUS_ONLY
        opt.zero_grad(set_to_none=True)
        if cached_head is not None: cached_head.begin_step()
        for cache in gdn_caches: cache.begin_step()
        total_loss=0
        step_counts={m.layer_id:[0]*m.c.n_routed_experts for m in moes}
        fwd=0.0
        reclaim_s=0.0
        reserved_peak_sampled=torch.cuda.memory_reserved()
        forward_start=start
        for micro_index,(ids,targets) in enumerate(micro_batches):
            if micro_index: forward_start=time.perf_counter()
            if ARGS.adapter_grad_arena:
                previous_arenas={m.layer_id:set(m.packed.grad_arenas) for m in moes}
            if step == ARGS.profile_step: op_census.phase = 'forward' # SPARKNET_OP_CENSUS_ONLY
            _kp290_pf=None # KP290_ONLY
            if _kp290_on and step==ARGS.warmup-1 and micro_index==0: # KP290_ONLY
                try: _kp290_pf=_kp290_start() # KP290_ONLY
                except Exception as _e: result['kernel_profile290_error']=repr(_e) # KP290_ONLY
            with torch.autocast('cuda',dtype=torch.bfloat16,cache_enabled=False):
                from torch.utils.checkpoint import checkpoint
                def forward_with_aux(tokens):
                    h=model.forward_hidden(tokens)
                    aux=tuple(layer.last_aux_loss for layer in model.layers if getattr(layer,'last_aux_loss',None) is not None)
                    if is_fine3(ARGS.candidate) and len(aux) != c.n_global_attention_layers:
                        raise RuntimeError(f'fine3 requires all {c.n_global_attention_layers} MSA index losses, got {len(aux)}')
                    return (h,)+aux
                outputs=(checkpoint(forward_with_aux,ids,use_reentrant=False,preserve_rng_state=True)
                         if ARGS.checkpoint_trunk else forward_with_aux(ids))
                hidden,targets_flat=geometry.flatten(outputs[0],targets)
                auxiliary=list(outputs[1:])
                # Chunking limits the 128k-vocabulary logits' temporary size.
                def loss_chunk(h,t):
                    logits=cached_head(h) if cached_head is not None else model.lm_head(h)
                    return cross_entropy_sum(logits,t) if ARGS.fused_ce else F.cross_entropy(logits.float(),t,reduction='sum')
                # Cached head + fused CE saves full logits per chunk anyway, so
                # token chunking buys no retention there; run one tile of up to
                # 4096 tokens (iteration 86, re-applied in 87).
                head_chunk=ARGS.loss_chunk
                if cached_head is not None and ARGS.fused_ce and not ARGS.checkpoint_loss:
                    head_chunk=max(ARGS.loss_chunk,min(geometry.microbatch_tokens,4096))
                loss=sum(checkpoint(loss_chunk,hidden[j:j+head_chunk],targets_flat[j:j+head_chunk],use_reentrant=False)
                         if ARGS.checkpoint_loss else loss_chunk(hidden[j:j+head_chunk],targets_flat[j:j+head_chunk])
                         for j in range(0,geometry.microbatch_tokens,head_chunk))/geometry.microbatch_tokens
                if ARGS.with_index_loss and auxiliary:
                    loss=loss+sum(auxiliary)
            torch.cuda.synchronize();fwd+=time.perf_counter()-forward_start
            if _kp290_pf is not None: # KP290_ONLY
                try: result['kernel_profile290_fwd']=_kp290_stop(_kp290_pf,'KP290F') # KP290_ONLY
                except Exception as _e: result['kernel_profile290_error']=repr(_e) # KP290_ONLY
                _kp290_pf=None # KP290_ONLY
            reserved_peak_sampled=max(reserved_peak_sampled,torch.cuda.memory_reserved())
            if not bool(torch.isfinite(loss)):raise RuntimeError('nonfinite loss')
            if is_fine3(ARGS.candidate) and not 0.1 <= float(loss.detach()) <= 15.0:
                raise RuntimeError('implausible fine3 loss: check tied-head initialization and scaling')
            total_loss=total_loss+loss.detach()/geometry.micro_batches
            if geometry.micro_batches > 1:
                loss=loss/geometry.micro_batches
            if step == ARGS.profile_step: op_census.phase = 'backward' # SPARKNET_OP_CENSUS_ONLY
            _kp290_pb=None # KP290_ONLY
            if _kp290_on and step==ARGS.warmup-1 and micro_index==0: # KP290_ONLY
                try: _kp290_pb=_kp290_start() # KP290_ONLY
                except Exception as _e: result['kernel_profile290_error']=repr(_e) # KP290_ONLY
            if ARGS.adapter_grad_arena:
                fresh_arenas_by_layer={m.layer_id:[v for v in m.packed.grad_arenas
                    if v not in previous_arenas[m.layer_id]] for m in moes}
                fresh_arenas=[v for values in fresh_arenas_by_layer.values() for v in values]
                with arena.backward_scope(*fresh_arenas):
                    loss.backward()
            else:
                loss.backward()
            if _kp290_pb is not None: # KP290_ONLY
                try: result['kernel_profile290_bwd']=_kp290_stop(_kp290_pb,'KP290B') # KP290_ONLY
                except Exception as _e: result['kernel_profile290_error']=repr(_e) # KP290_ONLY
                _kp290_pb=None # KP290_ONLY
            # Include every expert used in any micro-batch in the single update.
            # Read after backward so checkpoint replay cannot double-count.
            for m in moes:
                step_counts[m.layer_id]=[a+b for a,b in zip(step_counts[m.layer_id],m.last_counts)]
            auxiliary=[value.detach() for value in auxiliary]
            del loss,outputs,hidden,targets_flat
            reserved_peak_sampled=max(reserved_peak_sampled,torch.cuda.memory_reserved())
            if geometry.micro_batches > 1:
                # [accum294] Keep the allocator's cached blocks across
                # micro-batches: micro-batch 1 already sized the reserved
                # pool, and empty_cache would force the identical graph
                # blocks to be re-carved for micro-batch 2 (the host
                # reserve guard still runs). Reclaim window stays timed.
                # MESH_ACCUM294_RECLAIM=1 restores the empty_cache.
                reclaim_start=time.perf_counter()
                if os.environ.get('MESH_ACCUM294_RECLAIM', '0') == '1':
                    torch.cuda.empty_cache()
                guard(ARGS.reserve_gib)
                reclaim_s+=time.perf_counter()-reclaim_start
        loss=total_loss
        for m in moes:
            m.last_counts=tuple(step_counts[m.layer_id])
            if m.packed is not None: m.packed.last_counts=m.last_counts
        if cached_head is not None: cached_head.end_step()
        for cache in gdn_caches: cache.end_step()
        if step == ARGS.profile_step: op_census.phase = 'optimizer' # SPARKNET_OP_CENSUS_ONLY
        torch.cuda.synchronize();bwd=time.perf_counter()-start-fwd
        optimizer_start=time.perf_counter()
        params=[p for p in model.parameters() if p.grad is not None]
        if ARGS.fused_clip:
            norm=fused_clip.step_with_global_clip(opt,params)
        else:
            norm=torch.nn.utils.clip_grad_norm_(params,1.0,error_if_nonfinite=True,foreach=True)
            opt.step()
        torch.cuda.synchronize()
        optimizer_s=time.perf_counter()-optimizer_start
        if step == ARGS.profile_step: op_census.phase = 'router_update' # SPARKNET_OP_CENSUS_ONLY
        with torch.no_grad():
            for m in moes:
                router=m.router
                if router.qb_beta_count.item()>0:
                    router.apply_quantile_balance_target(router.qb_beta_accum/router.qb_beta_count)
                    router.qb_beta_accum.zero_();router.qb_beta_count.zero_()
        torch.cuda.synchronize()
        if step == ARGS.profile_step: # SPARKNET_OP_CENSUS_ONLY
            op_census.__exit__(None, None, None) # SPARKNET_OP_CENSUS_ONLY
            op_census.write(str(ARGS.output)+'.operations.json') # SPARKNET_OP_CENSUS_ONLY
        duration=time.perf_counter()-start
        reserved_peak_sampled=max(reserved_peak_sampled,torch.cuda.memory_reserved())
        energy_after=energy.sample()
        # Diagnostics cannot dominate or inflate the candidate timing improvement.
        arena_diagnostics=None
        if ARGS.adapter_grad_arena:
            arena_diagnostics=dict(layers=len(fresh_arenas_by_layer),arenas=len(fresh_arenas),
                per_layer={k:len(v) for k,v in fresh_arenas_by_layer.items()},
                fast_returns=sum(v.fast_returns for v in fresh_arenas),
                fallback_returns=sum(v.fallback_returns for v in fresh_arenas),
                all_released=all(v.buffer is None and v.task is None and
                    v.scope_token is None and not v.claimed for v in fresh_arenas))
            if (arena_diagnostics['per_layer'] != dict.fromkeys(range(n_moe),4) or
                    arena_diagnostics['fast_returns'] != 4*n_moe or
                    arena_diagnostics['fallback_returns'] != 0 or
                    not arena_diagnostics['all_released'] or
                    any(v.fast_returns != 1 for v in fresh_arenas)):
                raise RuntimeError(f'Adapter arena ownership failure: {arena_diagnostics}')
            del fresh_arenas, fresh_arenas_by_layer, previous_arenas
        adapter_layers_with_grad=sum(any(p.grad is not None and bool(torch.any(p.grad!=0)) for p in (m.packed.parameters() if m.packed is not None else m.experts.parameters())) for m in moes)
        recurrent_layers_with_grad=sum(any(p.grad is not None and bool(torch.any(p.grad!=0)) for p in m.parameters()) for m in recurrent)
        assert adapter_layers_with_grad==n_moe and recurrent_layers_with_grad==n_recurrent,(adapter_layers_with_grad,recurrent_layers_with_grad)
        if c.n_shared_experts:
            assert all(p.grad is not None and bool(torch.any(p.grad!=0))
                       for m in moes for p in m.shared_experts.parameters()),'shared expert gradient missing'
        updates=[bool(torch.any(p.detach().reshape(-1)[:256]!=b)) for p,b in zip(probe_params,before)]
        del before
        row=dict(batch_size=geometry.batch_size,accum=geometry.micro_batches,sequence_length=geometry.sequence_length,total_tokens=geometry.total_tokens,adapter_grad_arena=arena_diagnostics,step=step+1,loss=float(loss),seconds=duration,tokens_s=geometry.total_tokens/duration,
            fwd_s=fwd,bwd_s=bwd,optimizer_s=optimizer_s,reclaim_s=reclaim_s,reserved_peak_sampled=reserved_peak_sampled,gpu_energy_j=(energy_after.energy_mj-energy_before.energy_mj)/1000,probe_updates=updates,optimizer_state_params=sum(p.numel() for p in opt.state),
            adapter_layers_with_grad=adapter_layers_with_grad,recurrent_layers_with_grad=recurrent_layers_with_grad,
            index_auxiliaries=len(auxiliary),index_loss_included=ARGS.with_index_loss,
            global_attention_backends=[getattr(m,'last_msa_backend',None) for m in model.layers if hasattr(m,'last_msa_backend')],
            expert_coverage=[len(m.seen) for m in moes],expert_counts=[m.last_counts for m in moes],warmup=step<ARGS.warmup or step==ARGS.profile_step,memory=memory())
        assert updates[0] and updates[1],row
        result['steps'].append(row)
        Path(ARGS.output).write_text(json.dumps(result,indent=2))
        log('step_complete',**row)
        if step == ARGS.profile_step:
            torch.cuda.cudart().cudaProfilerStop()
    import statistics
    measured=[x for x in result['steps'] if not x['warmup']]
    result['median_step_s']=statistics.median(x['seconds'] for x in measured) if measured else None
    result['median_tokens_s']=geometry.total_tokens/result['median_step_s'] if measured else None
    result['complete']=True
    Path(ARGS.output).write_text(json.dumps(result,indent=2))
    log('PASS',steps=len(result['steps']),median_tokens_s=result['median_tokens_s'],counts=counts)


if __name__=='__main__':
    try:main()
    except Exception:
        import traceback
        traceback.print_exc()
        log('FAILED')
        raise
