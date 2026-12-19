"""First-order head gradients evaluated outside an enclosing autodiff transform.

Each fixed-recipe chunk VJP returns before evaluation, so MLX's RetainGraph scope has
ended. Do not wrap this driver in value_and_grad/custom_function/checkpoint.
The public result is (loss, hidden_gradient, FP32_head_gradient).
"""
import mlx.core as mx
from hybrid import linear


@mx.compile
def _accumulate(accumulator, partial_bf16):
    # Preserve the BF16 matrix-product round point and FP32 addition, while
    # fusing widening into the pointwise addition rather than writing a second
    # full-size FP32 partial tensor.
    return accumulator + partial_bf16.astype(mx.float32)


def chunk_ce(hidden, labels, head):
    labels = mx.stop_gradient(labels)
    logits = linear(hidden, head).astype(mx.float32)
    return mx.sum(mx.logsumexp(logits, axis=-1) -
                  mx.take_along_axis(logits, labels[:, None], axis=-1).reshape(-1))


def value_and_grad(hidden, labels, head, chunk_size=64):
    if chunk_size not in (64,256,512,1024,4096):
        raise ValueError("Qualified recipe candidates:64/256/512/1024/4096 only")
    if hidden.ndim != 2 or labels.shape != (hidden.shape[0],) or not hidden.shape[0]:
        raise ValueError('Expected nonempty [tokens,width] and [tokens] labels')
    if head.ndim != 2 or head.shape[1] != hidden.shape[1] or head.dtype != mx.float32:
        raise ValueError('Expected canonical FP32 [vocab,width] head')
    tokens = hidden.shape[0]
    starts = list(range(0, tokens, chunk_size))
    losses, inputs = {}, {}
    total_dw = None
    # Native loss is sum(chunks)/T. Reverse autodiff visits the last chunk first
    # and accumulates FP32 head-gradient edges in descending chunk order.
    cotangent = mx.array(1., mx.float32) / tokens
    # The master is immutable for this call. Cache its execution view once;
    # gradient widening below preserves each chunk's original AsType VJP.
    execution_head = head.astype(mx.bfloat16)
    mx.eval(cotangent,execution_head)
    for j in reversed(starts):
        x, y = hidden[j:j+chunk_size], labels[j:j+chunk_size]
        outputs, gradients = mx.vjp(lambda a,b: chunk_ce(a,y,b), [x,execution_head], [cotangent])
        value = outputs[0] if isinstance(outputs, (list,tuple)) else outputs
        dx, dw = gradients
        mx.eval(value,dx,dw)
        total_dw = dw.astype(mx.float32) if total_dw is None else _accumulate(total_dw,dw)
        mx.eval(total_dw)
        losses[j], inputs[j] = value, dx
        del outputs, gradients, dw, dx, x, y
    loss = sum(losses[j] for j in starts) / tokens
    dx = mx.concatenate([inputs[j] for j in starts],axis=0)
    if len(starts)>1:
        # Slice VJPs in the native tape add disjoint padded tensors, including
        # positive zeros. Preserve the resulting signed-zero convention.
        dx = dx + mx.zeros_like(dx)
    mx.eval(loss,dx,total_dw)
    return loss,dx,total_dw


def _main():
    import argparse,gc,hashlib,json,os,statistics,time,traceback
    from pathlib import Path
    import psutil
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',required=True)
    parser.add_argument('--gpu',action='store_true')
    parser.add_argument('--external-guard',action='store_true')
    parser.add_argument('--actual',action='store_true')
    parser.add_argument('--benchmark',action='store_true')
    args=parser.parse_args();out=Path(args.output)
    if out.exists():raise FileExistsError(out)
    if not args.gpu or not args.external_guard or os.environ.get('MLX_ENABLE_TF32')!='0':
        raise RuntimeError('Opt-in GPU + external footprint guard + disabled TF32 required')
    from job_lock import try_gpu_lock
    lock=try_gpu_lock()
    if lock is None:raise RuntimeError('Another Apple job owns GPU')
    here=Path(__file__).resolve().parent
    paths=[Path(__file__),here/'staged_head.py',here/'hybrid.py']
    pins={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    swap=psutil.swap_memory().used
    def resources():
        if psutil.virtual_memory().available<8*2**30 or psutil.swap_memory().used>swap+64*2**20:
            raise RuntimeError('Host reserve/swap guard failed')
    resources();mx.set_memory_limit(18*2**30);mx.set_cache_limit(256*2**20)
    result=dict(status='FAIL',source_hashes=pins,rows=[],timings=[],
                recipe='Each chunk is its own BF16 gradient-rounding recipe; not64-equivalence')
    def native(x,y,w,size):
        return sum(mx.checkpoint(chunk_ce)(x[j:j+size],y[j:j+size],w)
                   for j in range(0,x.shape[0],size))/x.shape[0]
    def compare(reference,candidate):
        fields={}
        for name,l,r in zip(('loss','dx','dw'),reference,candidate):
            if l.shape!=r.shape or l.dtype!=r.dtype:raise AssertionError((name,l.shape,r.shape,l.dtype,r.dtype))
            bits=mx.uint16 if l.dtype==mx.bfloat16 else mx.uint32
            neq=int(mx.sum(l.view(bits)!=r.view(bits)))
            fields[name]=dict(exact=neq==0,unequal=neq,finite=bool(mx.all(mx.isfinite(l))) and bool(mx.all(mx.isfinite(r))),
                              max_abs=float(mx.max(mx.abs(l.astype(mx.float32)-r.astype(mx.float32)))))
        return fields
    def fixture(t,d,v,seed,dtype):
        # Device initialization avoids a multi-gigabyte NumPy random temporary.
        mx.random.seed(seed)
        x=(mx.random.normal((t,d))*.2).astype(dtype)
        w=(mx.random.normal((v,d))*.1).astype(mx.float32)
        y=mx.random.randint(0,v,(t,),dtype=mx.int32)
        mx.eval(x,w,y);return x,y,w
    def gate(x,y,w,size,oracle='native_same_chunk'):
        resources();mx.reset_peak_memory()
        if oracle=='native_same_chunk':
            value,grad=mx.value_and_grad(lambda a,b:native(a,y,b,size),argnums=(0,1))(x,w)
            mx.eval(value,grad);reference=(value,*grad)
            del value,grad
        else:
            from staged_head import value_and_grad as original
            reference=original(x,y,w)
        candidate=value_and_grad(x,y,w,size)
        fields=compare(reference,candidate)
        row=dict(tokens=x.shape[0],width=x.shape[1],vocab=w.shape[0],dtype=str(x.dtype),chunk=size,
                 oracle=oracle,fields=fields,peak_mlx_bytes=mx.get_peak_memory())
        row['exact']=all(f['exact'] and f['finite'] for f in fields.values())
        result['rows'].append(row);print(json.dumps(row),flush=True)
        del reference,candidate;gc.collect();mx.clear_cache();resources()
        return row['exact']
    try:
        for t in (16,129,257):
            for dtype in (mx.float32,mx.bfloat16):
                x,y,w=fixture(t,32,257,391+t,dtype)
                for size in (64,256,512,1024,4096):
                    gate(x,y,w,size)
                del x,y,w;gc.collect();mx.clear_cache()
        if args.actual:
            x,y,w=fixture(4096,2048,128384,31991,mx.float32)
            gate(x,y,w,64,'qualified_cached64')
            for size in (1024,4096):gate(x,y,w,size)
            if args.benchmark and all(row['exact'] for row in result['rows']):
                for size in (64,1024,4096):
                    samples=[];mx.reset_peak_memory()
                    for trial in range(6):
                        resources();start=time.perf_counter()
                        values=value_and_grad(x,y,w,size);mx.synchronize()
                        samples.append(time.perf_counter()-start)
                        del values;gc.collect()
                    row=dict(chunk=size,samples_seconds=samples,median_seconds=statistics.median(samples[3:]),
                             warmups=3,measured=3,peak_mlx_bytes=mx.get_peak_memory(),
                             scope='complete cached head forward+backward; fresh BF16 view per call')
                    result['timings'].append(row);print(json.dumps(row),flush=True);mx.clear_cache()
            del x,y,w;gc.collect();mx.clear_cache()
        result['status']='PASS' if all(row['exact'] for row in result['rows']) else 'FAIL_NUMERICAL'
    except BaseException:
        result['error']=traceback.format_exc();raise
    finally:
        result['sources_unchanged']=pins=={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
        result['swap_start_bytes']=swap;result['swap_end_bytes']=psutil.swap_memory().used
        if not result['sources_unchanged']:result['status']='FAIL_SOURCE_DRIFT'
        out.write_text(json.dumps(result,indent=2)+'\n')
    if result['status']!='PASS':raise SystemExit(1)


if __name__=='__main__':_main()
