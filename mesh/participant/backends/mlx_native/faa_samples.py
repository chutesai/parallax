"""FAA sums on each original, independently masked MLX document."""
from mesh.runtime.fleet_native_faa_samples import INDEX
from mesh.runtime.fleet_formats.tensors import require


def route(observer, mx, layer, logits, indices, weights):
    name = f'layers.{layer}.router.gate.weight'
    scores = mx.sigmoid(logits.astype(mx.float32))
    weights = weights.astype(mx.float32)
    normalized = weights / mx.maximum(weights.sum(axis=1, keepdims=True), 1e-8)
    entropy = -(normalized * mx.log(mx.maximum(normalized, 1e-8))).sum(axis=1)
    # Same exact-ID reduction as the resident assignment counters, on just
    # these productive positions. No unmasked load quantity enters FAA.
    ids = indices.reshape(-1)
    counts = (ids[:, None] == mx.arange(logits.shape[-1])[None, :]).sum(axis=0)
    observer.route(name, logits.shape[0], scores.sum(axis=0), counts.astype(mx.int64),
                   mx.stack((entropy.sum(), scores.max(axis=1).sum())))


def document(observer, config, gradients, length, productive, step):
    require(0 < productive <= length and config['msa_index_loss_weight'] > 0
            and step % config['msa_index_loss_every'] == 0, 'document selector objective missing')
    probes = config['msa_index_loss_tokens']
    count = config['n_kv_heads'] * (min(length, probes) if probes > 0 else length)
    for layer, kind in enumerate(config['hybrid_override_pattern']):
        if kind == '*':
            for part in INDEX:
                name = f'layers.{layer}.{part}.weight'
                observer.index(name, gradients[name], count)
        elif kind == 'E':
            name = f'layers.{layer}.router.gate.weight'
            observer.add('G_lm', name, gradients[name] * productive)
    observer.boundary()
