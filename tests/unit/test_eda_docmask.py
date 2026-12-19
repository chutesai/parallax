"""E3's fixed-shape conv/reset contract, independent of E1's layer."""
import pytest
import torch
from mesh.model import doc_context
from mesh.model.eda_docmask import build_resets, causal_conv_reset, causal_conv_taps, current_doc_start


@pytest.mark.parametrize('kernel', [1, 4, 8])
def test_packed_matches_alone_outputs_and_input_gradients(kernel):
    x = torch.arange(2 * 9 * 3, dtype=torch.float64).reshape(2, 9, 3).requires_grad_()
    w = torch.arange(3 * kernel, dtype=torch.float64).reshape(3, kernel).requires_grad_()
    docs = torch.tensor([[0, 0, 2, 2, 2, 5, 5, 5, 5], [0, 1, 1, 1, 4, 4, 6, 6, 6]])
    packed = causal_conv_reset(x, w, docs)
    gx, gw = torch.autograd.grad(packed.square().sum(), (x, w))
    alone = []
    for b, boundaries in enumerate(([0, 2, 5, 9], [0, 1, 4, 6, 9])):
        alone.append(torch.cat([causal_conv_reset(x[b:b+1, a:z], w,
                         torch.zeros((1, z-a), dtype=torch.long))
                         for a, z in zip(boundaries, boundaries[1:])], dim=1))
    isolated = torch.cat(alone)
    ax, aw = torch.autograd.grad(isolated.square().sum(), (x, w))
    assert torch.equal(packed, isolated)
    assert torch.equal(gx, ax)
    assert torch.equal(gw, aw)
    assert torch.equal(build_resets(docs, 9), docs == torch.arange(9))


def test_tap_orientation_and_context():
    x = torch.tensor([[[1.], [2.], [3.], [4.]]])
    docs = torch.tensor([[0, 0, 2, 2]])
    assert causal_conv_taps(x, docs, 3).squeeze().tolist() == [[0,0,1], [0,1,2], [0,0,3], [0,3,4]]
    w = torch.tensor([[[2., 3., 5.]]])
    assert causal_conv_reset(x, w, docs, torch.tensor([1.])).flatten().tolist() == [6,14,16,30]
    with doc_context.active(docs):
        assert current_doc_start() is docs
    assert current_doc_start() is None


def test_fixed_shape_compile_reuses_changed_boundaries():
    compiled = torch.compile(causal_conv_reset, backend='eager', fullgraph=True)
    x = torch.arange(12.).reshape(1, 6, 2)
    w = torch.ones(2, 4)
    docs = torch.zeros(1, 6, dtype=torch.int32)
    assert torch.equal(compiled(x, w, docs), causal_conv_reset(x, w, docs))
    docs[:, 3:] = 3
    assert torch.equal(compiled(x, w, docs), causal_conv_reset(x, w, docs))


def test_bad_shapes():
    with pytest.raises(ValueError):
        build_resets(torch.zeros(1, 4), 3)
    with pytest.raises(ValueError):
        causal_conv_reset(torch.zeros(1, 4, 2), torch.ones(3, 4), torch.zeros(1, 4))
