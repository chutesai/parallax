"""Static document BlockMask classification, staging, and Flex equivalence."""
import pytest
import torch
import torch.nn.functional as F

from mesh.model import attention as attn, doc_context


def layout(kind, length=641):
    positions = torch.arange(length)
    if kind == 'single':
        bounds = [0]
    elif kind == 'one_token':
        bounds = [0, 1, 385]
    elif kind == 'edge':
        bounds = [0, 128, 512]
    elif kind == 'middle':
        bounds = [0, 173, 389]
    elif kind == 'long':
        bounds = [0, 513]
    elif kind == 'each':
        bounds = list(range(length))
    else:
        generator = torch.Generator().manual_seed(1729)
        bounds = [0] + torch.randperm(length - 1, generator=generator)[:45].add(1).sort().values.tolist()
    starts = torch.tensor(bounds, dtype=torch.int32)
    return starts[torch.searchsorted(starts, positions, right=True) - 1][None]


def block_flags(mask, prefix='', traversal='kv'):
    counts = getattr(mask, prefix + traversal + '_num_blocks')
    indices = getattr(mask, prefix + traversal + '_indices')
    flags = torch.zeros_like(indices, dtype=torch.bool)
    # Inactive slots can repeat valid indices; scatter_add keeps them from
    # overwriting active entries when decoding the packed representation.
    flags_int = flags.to(torch.int32)
    slots = torch.arange(indices.shape[-1], device=indices.device)
    flags_int.scatter_add_(-1, indices.long(), (slots < counts[..., None]).to(torch.int32))
    return flags_int.bool()


def assert_safe(mask, starts, window):
    reference = attn._doc_sdpa_mask(starts, window)
    partial, full = block_flags(mask), block_flags(mask, 'full_')
    assert not (partial & full).any()
    assert torch.equal(partial.transpose(-2, -1), block_flags(mask, traversal='q'))
    assert torch.equal(full.transpose(-2, -1), block_flags(mask, 'full_', 'q'))
    qsize, ksize = mask.BLOCK_SIZE
    expanded_full = full.repeat_interleave(qsize, -2).repeat_interleave(ksize, -1)[..., :starts.shape[1], :starts.shape[1]]
    expanded_union = (partial | full).repeat_interleave(qsize, -2).repeat_interleave(ksize, -1)[..., :starts.shape[1], :starts.shape[1]]
    assert not (expanded_full & ~reference).any()
    assert not (reference & ~expanded_union).any()  # SKIP safety + coverage
    # Exact classification: every included block contains a visible element.
    padded = F.pad(reference, (0, full.shape[-1]*ksize-starts.shape[1], 0, full.shape[-2]*qsize-starts.shape[1]))
    tiles = padded.reshape(*reference.shape[:2], full.shape[-2], qsize, full.shape[-1], ksize)
    assert torch.equal(partial | full, tiles.any(-1).any(-2))
    assert torch.equal(full, tiles.all(-1).all(-2))


@pytest.mark.parametrize('kind', ['single', 'one_token', 'edge', 'middle', 'long', 'each', 'random'])
@pytest.mark.parametrize('window', [1, 63, 128, 193, 384, 641])
def test_classification_safety(kind, window):
    starts = torch.cat((layout(kind), layout('random')))
    mask = attn.flex_doc_window_mask(device=starts.device, seq_len=641, window=window, doc_start=starts)
    assert_safe(mask, starts, window)


def test_restage_all_windows_and_dense_same_storage():
    first, second = layout('single'), layout('each')
    buf = doc_context.stage(first)
    masks = [attn.flex_doc_window_mask(device=buf.device, seq_len=641, window=w, doc_start=buf) for w in (193, 641)]
    attn.prime_doc_window_mask(device=buf.device, seq_len=641, window=193, doc_start=buf)
    live = attn._FLEX_DOC_LIVE_MASKS[('cpu', 0, 641, id(buf))][0]
    masks.append(live)
    pointers = [[getattr(m, f).data_ptr() for f in attn._FLEX_MASK_FIELDS] for m in masks]
    for starts in (first, second, layout('middle'), first):
        assert doc_context.stage(starts) is buf
        for m, w, addresses in zip(masks, (193, 641, 193), pointers):
            assert_safe(m, starts, w)
            assert addresses == [getattr(m, f).data_ptr() for f in attn._FLEX_MASK_FIELDS]


def test_unstaged_active_refresh():
    starts = layout('single')
    with doc_context.active(starts):
        mask = attn.flex_doc_window_mask(device=starts.device, seq_len=641, window=641, doc_start=starts)
    starts.copy_(layout('each'))
    with doc_context.active(starts):
        assert_safe(mask, starts, 641)


def test_compiled_reader_sees_restage():
    buf = doc_context.stage(layout('single'))
    mask = attn.flex_doc_window_mask(device=buf.device, seq_len=641, window=641, doc_start=buf)
    # fullgraph Dynamo verifies these are runtime tensor inputs, not a
    # snapshot of the Python cache. Flex output coverage is tested below.
    def read():
        cached = attn.flex_doc_window_mask(device=buf.device, seq_len=641, window=641, doc_start=buf)
        return cached.full_kv_num_blocks.sum() + cached.kv_num_blocks.sum()
    reader = torch.compile(read, backend='eager', fullgraph=True)
    first = reader().clone()
    doc_context.stage(layout('each'))
    second = reader()
    assert second == mask.kv_num_blocks.sum() + mask.full_kv_num_blocks.sum()
    assert first > second


def test_compiled_update_and_legacy_prime_refresh():
    starts = layout('single')
    mask = attn.flex_doc_window_mask(device=starts.device, seq_len=641, window=641, doc_start=starts)
    update = torch.compile(attn._update_doc_blocks, backend='eager', fullgraph=True)
    starts.copy_(layout('each'))
    update(mask, starts, 641)
    assert_safe(mask, starts, 641)
    starts.copy_(layout('middle'))
    attn.prime_doc_window_mask(device=starts.device, seq_len=641, window=193, doc_start=starts)
    assert_safe(mask, starts, 641)
    starts.copy_(layout('edge'))
    attn.prime_doc_window_mask(device=starts.device, seq_len=641, window=641, doc_start=starts)
    assert_safe(mask, starts, 641)


def run_equivalence(device, window, backward):
    starts = layout('middle', 641).to(device)
    classified = attn.flex_doc_window_mask(device=starts.device, seq_len=641, window=window, doc_start=starts)
    source = attn.create_block_mask(lambda b,h,q,k: (k <= q) & (k > q-window), B=None, H=None,
                                   Q_LEN=641, KV_LEN=641, device=device, BLOCK_SIZE=128)
    partial = attn._all_partial_window(source, classified.mask_mod)
    torch.manual_seed(17)
    tensors = [torch.randn(1, 2, 641, 32, device=device) for _ in range(3)]
    upstream = torch.randn_like(tensors[0])
    results, grads = [], []
    flex = attn._compiled_flex_attention() if device == 'cuda' else attn.flex_attention
    for mask in (classified, partial, None):
        inputs = [x.clone().requires_grad_(backward) for x in tensors]
        result = (F.scaled_dot_product_attention(*inputs, attn_mask=attn._doc_sdpa_mask(starts, window))
                  if mask is None else flex(*inputs, block_mask=mask))
        results.append(result.detach())
        if backward:
            grads.append(torch.autograd.grad(result, inputs, upstream))
    for result in results[:-1]:
        torch.testing.assert_close(result, results[-1], rtol=2e-4, atol=2e-5)
    for grad in grads[:-1]:
        for actual, reference in zip(grad, grads[-1]):
            torch.testing.assert_close(actual, reference, rtol=5e-4, atol=5e-5)


@pytest.mark.parametrize('window', [193, 641])
def test_flex_cpu_output_equivalence(window):
    run_equivalence('cpu', window, False)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='Flex backward requires CUDA')
@pytest.mark.parametrize('window', [193, 641])
def test_flex_cuda_output_and_gradient_equivalence(window):
    run_equivalence('cuda', window, True)


@pytest.mark.parametrize('window', [193, 641])
def test_restage_flex_cpu_outputs(window):
    buf = doc_context.stage(layout('single'))
    mask = attn.flex_doc_window_mask(device=buf.device, seq_len=641, window=window, doc_start=buf)
    generator = torch.Generator().manual_seed(19)
    inputs = [torch.randn(1, 2, 641, 16, generator=generator) for _ in range(3)]
    for starts in (layout('single'), layout('each'), layout('middle')):
        assert doc_context.stage(starts) is buf
        actual = attn.flex_attention(*inputs, block_mask=mask)
        expected = F.scaled_dot_product_attention(*inputs, attn_mask=attn._doc_sdpa_mask(starts, window))
        torch.testing.assert_close(actual, expected, rtol=2e-4, atol=2e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA compile/replay qualification')
@pytest.mark.parametrize('capture', [False, True])
@pytest.mark.parametrize('window', [193, 641])
def test_cuda_restage_compiled_and_captured(window, capture):
    buf = doc_context.stage(layout('single'), device='cuda')
    mask = attn.flex_doc_window_mask(device=buf.device, seq_len=641, window=window, doc_start=buf)
    inputs = [torch.randn(1, 2, 641, 32, device='cuda', requires_grad=True) for _ in range(3)]
    upstream = torch.randn_like(inputs[0])
    # The accessor itself is traced here; both it and Flex must keep reading
    # the registered static tensors after stage changes their contents.
    def forward(q, k, v):
        live = attn.flex_doc_window_mask(device=buf.device, seq_len=641, window=window, doc_start=buf)
        return attn.flex_attention(q, k, v, block_mask=live)
    compiled = torch.compile(forward, fullgraph=True, dynamic=False)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            out = compiled(*inputs)
            out.backward(upstream)
            for x in inputs:
                x.grad.zero_()
        if capture:
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                out = compiled(*inputs)
                out.backward(upstream)
    torch.cuda.current_stream().wait_stream(stream)
    pointers = [getattr(mask, f).data_ptr() for f in attn._FLEX_MASK_FIELDS]
    for starts in (layout('each'), layout('middle'), layout('single')):
        doc_context.stage(starts, device='cuda')
        for x in inputs:
            x.grad.zero_()
        if capture:
            graph.replay()
        else:
            out = compiled(*inputs)
            out.backward(upstream)
        torch.cuda.synchronize()
        reference_inputs = [x.detach().clone().requires_grad_() for x in inputs]
        reference = F.scaled_dot_product_attention(*reference_inputs, attn_mask=attn._doc_sdpa_mask(buf, window))
        gradients = torch.autograd.grad(reference, reference_inputs, upstream)
        torch.testing.assert_close(out, reference, rtol=2e-4, atol=2e-5)
        for x, grad in zip(inputs, gradients):
            torch.testing.assert_close(x.grad, grad, rtol=5e-4, atol=5e-5)
        assert pointers == [getattr(mask, f).data_ptr() for f in attn._FLEX_MASK_FIELDS]
