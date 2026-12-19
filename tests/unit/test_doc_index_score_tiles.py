"""Document score equivalence and bounded one-shot/tiled score workspace."""
from types import SimpleNamespace

import pytest
import torch

from mesh.model import attention, doc_context
from mesh.model.attention import MSAAttentionLayer
from mesh.model.index_score_tiles import DEFAULT_TILE, score_tiles


def layer_for(heads=3, groups=2, dim=16, block=4):
    # Only scoring metadata is needed; avoid allocating unrelated model weights.
    layer = SimpleNamespace(n_kv_heads=heads, n_groups=groups,
                            head_dim=dim, block_size=block)
    layer._doc_block_scores = MSAAttentionLayer._doc_block_scores.__get__(layer)
    layer._main_block_scores_for_positions = MSAAttentionLayer._main_block_scores_for_positions.__get__(layer)
    layer._index_block_scores_for_positions = MSAAttentionLayer._index_block_scores_for_positions.__get__(layer)
    return layer


def configure_scorer(layer, main, tile, monkeypatch):
    monkeypatch.setattr(attention, '_INDEX_SCORE_TILES_FN', score_tiles if tile else None)
    monkeypatch.setattr(attention, '_INDEX_SCORE_TILE', tile)
    return (layer._main_block_scores_for_positions if main
            else layer._index_block_scores_for_positions)


def old_doc_scores(layer, q, k, positions, starts, *, main):
    """Reference copy of the original per-query key-vector gather."""
    batch, length = q.shape[:2]
    blocks = (length + layer.block_size - 1) // layer.block_size
    lower = starts.index_select(1, positions).long()
    offsets = torch.arange(blocks * layer.block_size, device=q.device)
    key_pos = lower[..., None] + offsets
    keys = k[torch.arange(batch, device=q.device)[:, None, None],
             key_pos.clamp(max=length - 1)]
    selected = q.index_select(1, positions)
    if main:
        selected = selected.view(batch, -1, layer.n_kv_heads,
                                 layer.n_groups, layer.head_dim).mean(dim=3)
    dots = torch.einsum('bqhd,bqkhd->bhqk', selected, keys) * (layer.head_dim ** -0.5)
    valid = (key_pos <= positions[None, :, None]) & (key_pos < length)
    dots = dots.masked_fill(~valid[:, None], torch.finfo(dots.dtype).min)
    return dots.reshape(batch, dots.shape[1], positions.numel(), blocks,
                        layer.block_size).amax(-1)


LAYOUTS = [
    [0, 16],                 # single doc, divisible length
    [0, 17],                 # padding, start at zero
    [0, 1, 7, 12, 17],       # one-token doc and EOS mid block
    list(range(18)),         # many one-token docs
    [0, 3, 5, 14, 17],       # doc spanning block boundary, mid chunk
]


def starts_for(bounds, device='cpu'):
    starts = torch.empty((2, bounds[-1]), dtype=torch.int32, device=device)
    # Different row layouts also catch accidental batch broadcasting.
    for row, cuts in enumerate((bounds, [0, bounds[-1]])):
        for a, b in zip(cuts, cuts[1:]):
            starts[row, a:b] = a
    return starts


@pytest.mark.parametrize('main', [True, False])
@pytest.mark.parametrize('dtype', [torch.float32, torch.bfloat16])
@pytest.mark.parametrize('bounds', LAYOUTS)
@pytest.mark.parametrize('tile', [0, 3, DEFAULT_TILE])
def test_doc_index_score_values_and_qk_gradients(main, dtype, bounds, tile, monkeypatch):
    torch.manual_seed(87)
    layer = layer_for()
    scorer = configure_scorer(layer, main, tile, monkeypatch)
    length = bounds[-1]
    q = torch.randn(2, length, layer.n_kv_heads * (layer.n_groups if main else 1),
                    layer.head_dim, dtype=dtype, requires_grad=True)
    k = torch.randn(2, length, layer.n_kv_heads if main else 1,
                    layer.head_dim, dtype=dtype, requires_grad=True)
    qr, kr = (t.detach().clone().requires_grad_() for t in (q, k))
    positions = torch.arange(length)  # Includes every document's first/last token.
    starts = starts_for(bounds)
    # Match tile accumulation order so tolerances test the changed math itself.
    expected = torch.cat([old_doc_scores(layer, qr, kr, pos, starts, main=main)
                          for pos in positions.split(tile or length)], dim=2)
    with doc_context.active(starts):
        actual = scorer(q, k, positions)
    assert doc_context.current() is None
    weights = torch.randn_like(actual)
    # Avoid summing finfo.min sentinels; still exercise arbitrary score gradients.
    valid = expected > torch.finfo(dtype).min / 2
    actual.masked_fill(~valid, 0).mul(weights).sum().backward()
    expected.masked_fill(~valid, 0).mul(weights).sum().backward()
    tol = dict(rtol=1e-5, atol=1e-5) if dtype == torch.float32 else dict(rtol=0.03, atol=0.03)
    torch.testing.assert_close(actual, expected, **tol)
    torch.testing.assert_close(q.grad, qr.grad, **tol)
    torch.testing.assert_close(k.grad, kr.grad, **tol)


@pytest.mark.parametrize('main', [True, False])
@pytest.mark.parametrize('tile', [0, 3, DEFAULT_TILE])
def test_doc_scorer_routing_and_shared_gather_indices(main, tile, monkeypatch):
    layer = layer_for()
    scorer = configure_scorer(layer, main, tile, monkeypatch)
    length = 17
    q = torch.randn(2, length, layer.n_kv_heads * (layer.n_groups if main else 1),
                    layer.head_dim, requires_grad=True)
    k = torch.randn(2, length, layer.n_kv_heads if main else 1,
                    layer.head_dim, requires_grad=True)
    positions = torch.arange(length)
    calls, indices = [], []
    original = layer._doc_block_scores
    original_gather = torch.Tensor.gather

    def record_doc(queries, keys, pos, starts, *, main):
        calls.append(pos.numel())
        return original(queries, keys, pos, starts, main=main)

    def record_gather(tensor, dim, index, *args, **kwargs):
        indices.append(index)
        return original_gather(tensor, dim, index, *args, **kwargs)

    def forbidden_checkpoint(*args, **kwargs):
        raise AssertionError('untiled scorer must not checkpoint')

    monkeypatch.setattr(layer, '_doc_block_scores', record_doc)
    monkeypatch.setattr(torch.Tensor, 'gather', record_gather)
    if not tile:
        monkeypatch.setattr('mesh.model.index_score_tiles.checkpoint', forbidden_checkpoint)
    with doc_context.active(starts_for(LAYOUTS[-1])):
        scores = scorer(q, k, positions)
    expected_sizes = [pos.numel() for pos in positions.split(tile or length)]
    assert calls == expected_sizes
    assert len(indices) == len(expected_sizes)
    for index, size in zip(indices, expected_sizes):
        assert index.shape == (2, layer.n_kv_heads, size, 20)
        assert index.dtype == torch.int64
        assert index.stride(1) == 0
        assert index.untyped_storage().nbytes() == 2 * size * 20 * index.element_size()
    # Also exercise checkpoint recomputation after document context has exited.
    scores.sum().backward()


@pytest.mark.parametrize('main', [True, False])
@pytest.mark.parametrize('tile', [0, 3])
def test_doc_scorer_compiled_values_and_gradients(main, tile, monkeypatch):
    torch.manual_seed(93)
    layer = layer_for()
    scorer = configure_scorer(layer, main, tile, monkeypatch)
    length = 17
    q = torch.randn(2, length, layer.n_kv_heads * (layer.n_groups if main else 1),
                    layer.head_dim, requires_grad=True)
    k = torch.randn(2, length, layer.n_kv_heads if main else 1,
                    layer.head_dim, requires_grad=True)
    qr, kr = (tensor.detach().clone().requires_grad_() for tensor in (q, k))
    positions = torch.arange(length)
    starts = starts_for(LAYOUTS[-1])
    # AOTAutograd traces the custom backward and checkpoint recompute on CPU;
    # CUDA/Inductor kernel performance still requires the production GPU run.
    compiled = torch.compile(scorer, backend='aot_eager', fullgraph=True)
    with doc_context.active(starts):
        actual = compiled(q, k, positions)
    expected = torch.cat([old_doc_scores(layer, qr, kr, pos, starts, main=main)
                          for pos in positions.split(tile or length)], dim=2)
    weights = torch.randn_like(actual)
    valid = expected > torch.finfo(expected.dtype).min / 2
    actual.masked_fill(~valid, 0).mul(weights).sum().backward()
    expected.masked_fill(~valid, 0).mul(weights).sum().backward()
    for result, reference in ((actual, expected), (q.grad, qr.grad), (k.grad, kr.grad)):
        torch.testing.assert_close(result, reference, rtol=1e-5, atol=1e-5)


def cpu_peak_bytes(body):
    # Raw allocator events count allocations AND frees, including checkpoint
    # recompute/backward temporaries; summing operator memory misses live peaks.
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU],
                                profile_memory=True, acc_events=True) as profile:
        body()
    live = peak = 0
    for event in sorted(profile.profiler.kineto_results.events(), key=lambda e: e.start_ns()):
        if event.name() == '[memory]':
            live += event.nbytes()
            peak = max(peak, live)
    assert live >= 0
    return peak


@pytest.mark.parametrize('main', [True, False])
@pytest.mark.parametrize('device', ['cpu', 'cuda'])
@pytest.mark.parametrize('tile', [0, DEFAULT_TILE])
def test_doc_index_score_peak_memory(main, device, tile, monkeypatch):
    if device == 'cuda' and not torch.cuda.is_available():
        pytest.skip('CUDA allocator unavailable')
    torch.manual_seed(71)
    # Kappa MSA: 16 Q heads, 4 KV/index Q heads, shared index K, D=128.
    layer = layer_for(heads=4, groups=4, dim=128, block=128)
    scorer = configure_scorer(layer, main, tile, monkeypatch)
    length = 4096
    q = torch.randn(1, length, 16 if main else 4, 128, device=device,
                    dtype=torch.bfloat16, requires_grad=True)
    k = torch.randn(1, length, 4 if main else 1, 128, device=device,
                    dtype=torch.bfloat16, requires_grad=True)
    positions = torch.linspace(0, length - 1, 256, device=device).long()
    starts = torch.zeros((1, length), dtype=torch.int32, device=device)
    starts[:, 173:] = 173
    starts[:, 2049:] = 2049

    def run(doc):
        with doc_context.active(starts if doc else None):
            scores = scorer(q, k, positions)
        scores.sum().backward()  # Deliberately outside document context.

    # Warm checkpoint/import/allocator setup outside the measurement.
    for doc in (False, True):
        run(doc)
        q.grad = k.grad = None
    peaks = []
    for doc in (False, True):
        if device == 'cpu':
            peak = cpu_peak_bytes(lambda: run(doc))
        else:
            torch.cuda.synchronize()
            baseline = torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
            run(doc)
            torch.cuda.synchronize()
            peak = torch.cuda.max_memory_allocated() - baseline
        peaks.append(peak)
        q.grad = k.grad = None
    off, new_doc = peaks
    print(f'{device} main={main} tile={tile}: OFF={off} doc={new_doc} bytes; ratio={new_doc/off:.4f}')
    # 10% allows scalar int64 indices/masks and allocator granularity, while
    # rejecting the old head_dim-times-larger per-query gathered-key workspace.
    assert new_doc <= off * 1.10
