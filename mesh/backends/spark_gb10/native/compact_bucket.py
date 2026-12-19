"""Lossless compact dgrad banks with per-bucket transient FP4 expansion."""
import os as _os331
import types
import torch
from torch.autograd.function import once_differentiable as _once_diff331
from .compact import expand_transpose
from .dense_batched import dense_dgrad_native_batched

# [beta331] Direct grad accumulation for the wide adapter banks (up_B/dn_A,
# 969M FP32 elems = 78% of adapter grad traffic), completing iter330's
# technique on its largest remaining producer. Stock path per micro-batch:
# the fused block returns per-bucket FP32 slice grads, SplitBackward cats
# them into a fresh bank-shaped tensor (write 3.88 GB), and at mb>=1
# AccumulateGrad re-reads that tensor to add it into .grad. Here a custom
# split node foreach-adds the slice grads straight into the matching
# .grad slices and returns None for the bank: the cat tensor and its
# re-read (7.75 GB/mb x 7 mbs) disappear. First contribution allocates
# .grad and foreach-copies the slices in (zeroing any slice whose bucket
# got no grad, exactly SplitBackward's fill). Per-element FP32 sums and
# micro-batch order are identical to stock. Narrow banks (up_A/dn_B,
# BF16 cast carriers) keep the stock path. MESH_BETA331=0 restores stock.
BETA331_STATS = {'split_fwd': 0, 'assigned': 0, 'direct': 0, 'fallback': 0}
_BETA331_ON = _os331.environ.get('MESH_BETA331', '1') == '1'

# [beta337] Producer-direct wide-bank grad accumulation. beta331 deleted the
# SplitBackward cat, but its split node still pays a full pass per
# micro-batch: mb>=1 _foreach_add_ measured 50.6 ms/mb (iter335 mb1 profile,
# 44 calls = 2 wide banks x 22 layers) plus the slice-temp write/read, and
# mb0 _foreach_copy_ 34.5 ms/step. Here the wgrad producers in fused.py
# write/accumulate straight into the matching .grad slice: the dc kernel
# load-add-stores its BF16-rounded tile (assign = plain store), the db
# join either atomic-accumulates into a zeroed .grad slice then rounds in
# place (assign, bit-identical to copy) or feeds a fused round-and-add
# pass (accumulate, bit-identical to _db_out + foreach_add). The block
# returns the destination view itself as the slice grad; the split node
# below recognises storage identity and skips those slices, handling any
# stock-produced slices exactly as beta331. A bank whose .grad was created
# by a producer during the current micro-batch is marked fresh (its other
# slices are still unwritten, so stock slices must COPY, not add); the
# split node clears the mark at the end of its assign pass. Producers are
# gated on MESH_BETA337 in fused.py; with no direct-written slices this
# node is behaviorally beta331 verbatim.
# [beta338] 'da'/'dd' count the narrow-bank producer-direct writes; the
# registry, fresh-mark and skip protocol below is shared verbatim (the
# narrow banks join _split331 as FP32 carriers under the fc303 wiring).
BETA337_STATS = {'dc': 0, 'db': 0, 'skip': 0, 'anomaly': 0, 'da': 0, 'dd': 0}
_BETA338_ON = _os331.environ.get('MESH_BETA338', '1') == '1'
_BANKS337 = {}
_FRESH337 = set()


def beta337_info(slice_tensor):
    """Map a wide-bank split slice back to (bank, elem_offset, shape)."""
    if slice_tensor.dtype == torch.bfloat16:
        from . import bf16_producer
        return bf16_producer.info(slice_tensor) if bf16_producer.ENABLED else None
    try:
        bank = _BANKS337.get(slice_tensor.untyped_storage().data_ptr())
        if bank is None:
            return None
        if (bank.untyped_storage().data_ptr()
                != slice_tensor.untyped_storage().data_ptr()):
            BETA337_STATS['anomaly'] += 1
            return None
        off = slice_tensor.storage_offset()
        if off + slice_tensor.numel() > bank.numel():
            return None
        return bank, off, tuple(slice_tensor.shape)
    except Exception:
        return None


def beta337_acquire(info):
    """Return (flat .grad destination view, 'assign'|'accum') or (None, None).

    Allocates .grad on first use in a step and marks the bank fresh so the
    split node treats this micro-batch as an assign pass for the remaining
    slices. Called from FusedBlock.backward (autograd grad mode is off).
    """
    if info is None:
        return None, None
    if len(info) == 4:
        from . import bf16_producer
        return bf16_producer.acquire(info)
    bank, off, shape = info
    grad = bank.grad
    if grad is None:
        grad = torch.empty_like(bank)
        bank.grad = grad
        _FRESH337.add(bank.untyped_storage().data_ptr())
        mode = 'assign'
    else:
        if (grad.dtype != torch.float32 or grad.shape != bank.shape
                or not grad.is_contiguous()):
            return None, None
        mode = ('assign' if bank.untyped_storage().data_ptr() in _FRESH337
                else 'accum')
    n = 1
    for s in shape:
        n *= s
    return grad.view(-1)[off:off + n], mode


def _assemble331(bank, shapes, grad_slices):
    parts = [torch.zeros(shapes[i], dtype=torch.float32, device=bank.device)
             if g is None else g.float()
             for i, g in enumerate(grad_slices)]
    return torch.cat(parts, dim=0) if len(parts) > 1 else parts[0]


class _DirectWideSplit331(torch.autograd.Function):
    @staticmethod
    def forward(ctx, bank, group_size):
        ctx.bank_ref = bank
        ctx.group_size = group_size
        ctx.set_materialize_grads(False)
        BETA331_STATS['split_fwd'] += 1
        return tuple(bank.split(group_size, dim=0))

    @staticmethod
    @_once_diff331
    def backward(ctx, *grad_slices):
        bank = ctx.bank_ref
        if not ctx.needs_input_grad[0]:
            return None, None
        shapes = [s.shape for s in bank.split(ctx.group_size, dim=0)]
        grad = bank.grad
        ok = (len(shapes) == len(grad_slices)
              and (grad is None or (grad.dtype == torch.float32
                                    and grad.shape == bank.shape
                                    and grad.is_contiguous()))
              and all(g is None or (g.dtype == torch.float32 and g.is_cuda
                                    and g.shape == shapes[i])
                      for i, g in enumerate(grad_slices)))
        if not ok:
            BETA331_STATS['fallback'] += 1
            # A [beta337] producer may already have allocated .grad and
            # written slices into it; assembling and returning a tensor
            # would double-count them via AccumulateGrad. Only fall back
            # when no producer touched .grad this micro-batch.
            if grad is None:
                return _assemble331(bank, shapes, grad_slices), None
            BETA337_STATS['anomaly'] += 1
        with torch.no_grad():
            bkey = bank.untyped_storage().data_ptr()
            assign = grad is None or bkey in _FRESH337
            if grad is None:
                grad = torch.empty_like(bank)
                bank.grad = grad
            dests_all = grad.split(ctx.group_size, dim=0)
            gptr = grad.untyped_storage().data_ptr()
            # [beta337] Slices whose storage IS .grad were accumulated by
            # the fused producers already; skip them. A storage match at
            # the wrong offset would mean misrouted destinations: count
            # it, but still skip (the values were written for some slice
            # of this bank; adding the same storage again can only hurt).
            ds, gs = [], []
            for i, g in enumerate(grad_slices):
                if g is None:
                    if assign:
                        dests_all[i].zero_()
                    continue
                if g.untyped_storage().data_ptr() == gptr:
                    BETA337_STATS['skip'] += 1
                    if g.data_ptr() != dests_all[i].data_ptr():
                        BETA337_STATS['anomaly'] += 1
                    continue
                ds.append(dests_all[i])
                gs.append(g)
            if gs:
                if assign:
                    torch._foreach_copy_(ds, gs)
                else:
                    try:
                        torch._foreach_add_(ds, gs)
                    except Exception:
                        for d, g in zip(ds, gs):
                            d.add_(g)
            BETA331_STATS['assigned' if assign else 'direct'] += 1
            _FRESH337.discard(bkey)
        return None, None


def _split331(bank, group_size):
    if bank.dtype == torch.bfloat16:
        from . import bf16_producer
        direct = bf16_producer.split(bank, group_size)
        if direct is not None:
            return direct
    if (_BETA331_ON and torch.is_grad_enabled()
            and isinstance(bank, torch.nn.Parameter) and bank.is_leaf
            and bank.requires_grad and bank.dtype == torch.float32
            and bank.is_cuda and bank.is_contiguous()
            and not getattr(bank, '_backward_hooks', None)
            and not getattr(bank, '_post_accumulate_grad_hooks', None)):
        _BANKS337[bank.untyped_storage().data_ptr()] = bank  # [beta337]
        return list(_DirectWideSplit331.apply(bank, group_size))
    return torch.split(bank, group_size, dim=0)


class CompactBucketBackend:
    def __init__(self, parent, first, end):
        if not hasattr(parent, 'compact_transpose_banks'):
            raise ValueError('Convert the parent before creating compact buckets')
        if hasattr(parent, 'native_transpose_banks'):
            raise ValueError('Unexpected resident native transpose banks')
        self.first_expert_id = parent.first_expert_id + first
        self.dims, self.alphas = parent.dims, parent.alphas
        self.projections, self.compact_weights = {}, {}
        for which in ('up', 'dn'):
            p = parent.projections[which]
            self.projections[which] = type(p)(p.A[first:end], p.E[first:end],
                                              p.output_dim, p.input_dim, p.alpha)
            self.compact_weights[which] = parent.compact_transpose_banks[which][first:end]
        self.max_decode_scratch_bytes = max(t.numel()*2 for t in self.compact_weights.values())

    def forward(self, x, counts, which):
        return self.projections[which](x)

    def backward(self, dy, counts, which, step):
        fp4 = expand_transpose(self.compact_weights[which])
        seed = (0x13579BDF + step*1000003 + self.first_expert_id*1009
                + (which == 'dn')*17) & 0xffffffff
        result = dense_dgrad_native_batched(dy, fp4, self.dims[which][1],
                                            self.alphas[which], seed)
        # All operations run on PyTorch's current stream. The allocator tracks
        # the outstanding kernel's use; no tensor/cache retains decoded bytes.
        del fp4
        return result


def install_pointer_bucketed(layer, group_size=8, retention_policy=0,
                             backend_factory=CompactBucketBackend, block_cls=None,
                             coalesce_factor_casts=False):
    """Inject a factory before creating bucket views; existing kernels unchanged.

    Policy0 uses the qualified pointer module's current fused block (V2 must be
    installed before importing that module). Policies1..3 reuse CompactBlock.
    Convert the parent BEFORE this call; native bucket references must be gone.
    """
    from .bucketed import plan_buckets
    from . import pointer_routing
    if not 1 <= group_size <= layer.expert_count:
        raise ValueError('Invalid group size')
    if retention_policy not in (0,1,2,3):
        raise ValueError('Invalid retention policy')
    if block_cls is not None:
        block = block_cls
    elif retention_policy:
        from .compact_block import CompactBlock
        block = CompactBlock
    else:
        block = pointer_routing.FusedBlock
    if coalesce_factor_casts and (retention_policy or block is not pointer_routing.FusedBlock):
        raise ValueError('Coalesced factor casts require the ordinary policy0 fused block')
    buckets = [backend_factory(layer.backend, i, min(i+group_size,layer.expert_count))
               for i in range(0,layer.expert_count,group_size)]
    previous = layer.forward
    # [factorcache303] Step-scoped BF16 casts of the adapter banks, v2.
    # Iter301 measured +0.68% by feeding all four banks to the block as
    # cached BF16 casts, but paid ~26 ms/micro-batch back in cast-backward
    # widening copies for the two wide banks (direct_copy 0.032->0.058 s,
    # KP290 iter300->301). Here the wide factors stay FP32 master slices
    # (the grad-carrying block inputs, exactly as iter69/iter300), and the
    # cached BF16 wide slices travel as the block's "masters" value
    # sources: forward expand and backward join/wgrad load BF16 from them,
    # while db/dc return FP32 (BF16-rounded in-kernel) straight to the
    # FP32 inputs -- no widening copy anywhere. The narrow banks keep the
    # iter301 cached casts. Weights are static within an optimizer step,
    # so one cast per bank serves both accumulation micro-batches; the
    # FP32 master's version counter (bumped by the in-place optimizer
    # update) is the invalidation key. Values are bit-identical to the
    # legacy path: every consumer converted FP32->BF16 with the same
    # rounding the cached cast applies once. MESH_FACTOR_CACHE303=0 (or
    # no-grad, or a missing version counter) restores the legacy path.
    import os as _os303
    _fc303_on = (coalesce_factor_casts
                 and _os303.environ.get('MESH_FACTOR_CACHE303','1')=='1')
    _fc303_cache = {}
    _fc303_announced = [False]
    def _fc303_cast(master, detach):
        # Wide-bank casts are pure load sources (masters): detached, so no
        # cast-backward widening copy ever materializes. Narrow-bank casts
        # are the grad-carrying block inputs: keep them differentiable,
        # exactly as iter301. A bank is only ever cast one of the two ways.
        if not torch.is_grad_enabled() or not master.requires_grad:
            return None
        ver = getattr(master,'_version',None)
        if ver is None:
            return None
        key = (master.data_ptr(),ver,master.shape)
        hit = _fc303_cache.get(id(master))
        if hit is not None and hit[0]==key:
            return hit[1]
        cast = master.detach().bfloat16() if detach else master.bfloat16()
        _fc303_cache[id(master)] = (key,cast)
        if not _fc303_announced[0]:
            _fc303_announced[0] = True
            print('[factorcache303] step-scoped BF16 adapter-bank cache engaged (wide banks as load sources)',flush=True)
        return cast

    def forward(self, x, chosen, weights, step=0, plan=None):
        if plan is not None:
            raise ValueError('External plan unsupported')
        if not x.is_cuda or x.dtype != torch.bfloat16 or weights.dtype != torch.float32:
            raise ValueError('CUDA BF16 inputs and FP32 routing weights required')
        chosen, weights = chosen.contiguous(), weights.contiguous()
        plan = plan_buckets(chosen,self.expert_count,group_size)
        if self.training and self.require_all_active and min(plan.counts)==0:
            raise ValueError('Inactive expert optimizer semantics')
        plan.group_size, plan.chosen = group_size, chosen
        plan.offsets = torch.tensor([start for _,_,_,start,_ in plan.groups],device=x.device,dtype=torch.int64)
        self.last_counts,self.last_bucket_rows = plan.counts,plan.rows.numel()
        xgroups = pointer_routing.PointerDispatch.apply(x,plan)
        if isinstance(xgroups,torch.Tensor):xgroups=(xgroups,)
        # Each expert contributes to a disjoint slice. Cast the narrow banks
        # (up_A/dn_B) once per forward before splitting, then assemble BF16
        # gradients before the FP32 cast. The wide banks (up_B/dn_A, 85% of
        # adapter parameters) are NOT cast: their FP32 master slices are the
        # block inputs, the block's kernels convert them to the identical
        # BF16 values in-kernel, and slice gradients return already widened
        # (BF16-rounded in the producing kernel), so SplitBackward assembles
        # the FP32 master gradient directly -- per-element identical to the
        # cast-then-widen chain. Separate forward calls still accumulate
        # separately in FP32 masters.
        # [factorcache303] Narrow factors from the step-scoped cached
        # casts; wide factors stay FP32 master slices (grad carriers);
        # the wide "masters" handed to the block are the cached BF16
        # slices (load sources for expand/join/wgrad). Any missing cast
        # falls back to the legacy iter69 wiring below, verbatim.
        _fc303_casts = None
        # [beta338] Narrow banks become FP32 grad carriers too (direct
        # split), so their cached casts are detached load sources like
        # the wide ones; masters grow to (up_A, dn_B, up_B, dn_A) so the
        # block receives 6 masters incl. source/rows. Policy-0 only: the
        # retention CompactBlock keeps the beta337 wiring verbatim.
        _b338 = _BETA338_ON and not retention_policy
        if _fc303_on:
            _fc303_casts = [_fc303_cast(getattr(self,n),
                                         _b338 or n in ('up_B','dn_A'))
                            for n in ('up_A','up_B','dn_A','dn_B')]
            if any(c is None for c in _fc303_casts):
                _fc303_casts = None
        if _fc303_casts is not None and _b338:
            factors = [_split331(getattr(self,n),group_size)
                       for n in ('up_A','up_B','dn_A','dn_B')]
            masters = [torch.split(_fc303_casts[0],group_size,dim=0),
                       torch.split(_fc303_casts[3],group_size,dim=0),
                       torch.split(_fc303_casts[1],group_size,dim=0),
                       torch.split(_fc303_casts[2],group_size,dim=0)]
        elif _fc303_casts is not None:
            factors = [torch.split(_fc303_casts[0],group_size,dim=0),
                       _split331(getattr(self,'up_B'),group_size),
                       _split331(getattr(self,'dn_A'),group_size),
                       torch.split(_fc303_casts[3],group_size,dim=0)]
            masters = [torch.split(_fc303_casts[1],group_size,dim=0),
                       torch.split(_fc303_casts[2],group_size,dim=0)]
        else:
            factors = [_split331(getattr(self,n),group_size) if n in ('up_B','dn_A')
                       else torch.split(getattr(self,n).bfloat16() if coalesce_factor_casts and n in ('up_A','dn_B')
                                   else getattr(self,n),group_size,dim=0)
                       for n in ('up_A','up_B','dn_A','dn_B')]
            # With coalesced casts, also hand the block the FP32 master slices of
            # the two wide factors: it saves those persistent-parameter views for
            # backward instead of holding the BF16 cast banks per retained layer.
            # The dispatch source + this bucket's rows go along as two further
            # masters: the block then saves those instead of the dispatched
            # bucket input and gathers its rows inside the da wgrad kernel.
            masters = ([torch.split(getattr(self,n),group_size,dim=0)
                        for n in ('up_B','dn_A')] if coalesce_factor_casts else [])
        outputs = []
        for g,(first,end,cap,start,stop) in enumerate(plan.groups):
            if not any(plan.counts[first:end]):
                # No real assignment reads this all-padding bucket. Clone its
                # zero dispatch view (identity values/grad, as before) so the
                # view saved by combine cannot keep the whole dispatched
                # storage alive in layers with an empty expert, which would
                # silently nullify the block's not-saving-x freeing above.
                # SplitBackward fills the unused adapter slices with zeros.
                # The per-expert optimizer bridge still skips inactive states.
                outputs.append(xgroups[g].clone())
                continue
            args = (xgroups[g],*[p[g] for p in factors],buckets[g],plan.counts[first:end],step)
            if retention_policy:
                args += (x,plan.rows[start:stop],retention_policy)
            elif masters:
                args += tuple(p[g] for p in masters) + (x,plan.rows[start:stop])
            outputs.append(block.apply(*args))
        return pointer_routing.PointerCombine.apply(weights,plan,*outputs)

    layer.forward = types.MethodType(forward,layer)
    layer.compact_bucket_metadata = dict(group_size=group_size,buckets=len(buckets),
        retention_policy=retention_policy,
        max_decode_scratch_bytes=max(b.max_decode_scratch_bytes for b in buckets),
        full_bank_materialization=False)
    return previous
