"""Observe the original document objective and masked routes without changing optimizer gradients."""
from contextlib import contextmanager
import torch

from mesh.runtime.fleet_native_faa_samples import INDEX
from mesh.runtime.fleet_formats.tensors import require


@contextmanager
def objective_vjp(parameters):
    # The fused linear normally writes .grad directly. During this private
    # VJP it must return its computed weight gradient to autograd instead.
    for p in parameters:
        require(not getattr(p, '_native_objective_vjp', False), 'nested indexer measurement')
    try:
        for p in parameters:
            p._native_objective_vjp = True
        yield
    finally:
        for p in parameters:
            del p._native_objective_vjp


def document(observer, layer, layer_index, loss, length, mask):
    if not bool(mask.any()):
        return
    require(layer.index_loss_weight > 0 and layer._index_aux_due, 'indexer objective absent')
    limit = layer.index_loss_tokens
    queries = layer.n_kv_heads * (min(limit, length) if limit > 0 else length)
    parameters = tuple(getattr(layer, name).weight for name in INDEX)
    observer.boundary()
    with objective_vjp(parameters):
        gradients = torch.autograd.grad(loss, parameters, retain_graph=True)
    for part, grad in zip(INDEX, gradients, strict=True):
        observer.index(f'layers.{layer_index}.{part}.weight', grad.detach().float(), queries)


def route(observer, name, router, inputs, logits, indices, weights, mask, accumulation):
    require(router.router_type == 'linear' and not router.normalize_input and
            logits.ndim == 2 and mask.numel() == logits.shape[0], 'unexpected native router projection')
    with torch.no_grad():
        valid = mask.reshape(-1)
        selected = weights.float()
        normalized = selected / selected.sum(-1, keepdim=True).clamp_min(1e-8)
        entropy = -(normalized * normalized.clamp_min(1e-8).log()).sum(-1)
        scores = logits.float().sigmoid()
        hard = torch.zeros_like(scores, dtype=torch.int64).scatter_(1, indices.long(), 1)
        observer.route(name, int(valid.sum()), (scores * valid[:,None]).sum(0), (hard * valid[:,None]).sum(0),
                       torch.stack(((entropy * valid).sum(), (scores.amax(-1) * valid).sum())))
    # The original masked loss may propagate through context positions. Its
    # logit cotangent already contains those dependencies and its exact scale.
    x = inputs.detach().to(logits.dtype)
    scale = observer.batch.actual_tokens * accumulation
    def gradient(dy):
        with torch.no_grad(), torch.autocast(device_type=dy.device.type, enabled=False):
            observer.add('G_lm', name, (dy.T @ x).float() * scale)
    logits.register_hook(gradient)


def capture(value, spec):
    from mesh.runtime.fleet_formats.torch_tensors import capture_tensor
    return capture_tensor(value.contiguous(), source_spec=spec, expected_spec=spec)
