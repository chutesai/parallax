"""First-order head gradients evaluated outside an enclosing autodiff transform.

Each native64-row VJP returns before evaluation, so MLX's RetainGraph scope has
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


def value_and_grad(hidden, labels, head):
    if hidden.ndim != 2 or labels.shape != (hidden.shape[0],) or not hidden.shape[0]:
        raise ValueError('Expected nonempty [tokens,width] and [tokens] labels')
    if head.ndim != 2 or head.shape[1] != hidden.shape[1] or head.dtype != mx.float32:
        raise ValueError('Expected canonical FP32 [vocab,width] head')
    tokens = hidden.shape[0]
    starts = list(range(0, tokens, 64))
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
        x, y = hidden[j:j+64], labels[j:j+64]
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
