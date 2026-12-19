"""CPU regressions for backward-hidden eligibility, wiring, and large indices."""
import ast
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]


def source_function(path, name):
    tree = ast.parse((ROOT / path).read_text())
    return next(n for n in ast.walk(tree)
                if isinstance(n, ast.FunctionDef) and n.name == name)


def test_large_pointer_indices():
    """Evaluate the kernel's actual index expressions without huge allocations."""
    reduce = source_function('mesh/model/fused_bwd_hidden.py', '_reduce_coords')
    producer = source_function('mesh/model/fused_bwd_hidden.py', '_hidden_kernel')
    rows = 4_194_305
    fake_tl = SimpleNamespace(
        int64=torch.int64, program_id=lambda _: torch.tensor(rows // 64, dtype=torch.int32),
        arange=lambda start, end: torch.arange(start, end, dtype=torch.int32),
        full=lambda shape, value, dtype: torch.full(shape, value, dtype=dtype))
    env = dict(tl=fake_tl, BM=64, ROWS=rows, BR=32, R=32, cb=7, P=0)
    def assignment(function, name):
        node = next(n for n in ast.walk(function) if isinstance(n, ast.Assign)
                    and any(isinstance(t, ast.Name) and t.id == name for t in n.targets))
        return eval(compile(ast.Expression(node.value), '<kernel-index>', 'eval'), env)
    env['rows'] = assignment(reduce, 'rows')
    env['rr'] = torch.arange(64, dtype=torch.int32)
    pointers = assignment(reduce, 'pp')
    assert env['rows'].dtype == torch.int64
    assert pointers.dtype == torch.int64
    expected = (7 * rows + (rows // 64) * 64) * 64
    assert pointers[0, 0].item() == expected > 2**31 - 1
    assert (env['rows'] * 3072)[0].item() == (rows // 64) * 64 * 3072
    env.update(offset=torch.tensor(699_050, dtype=torch.int64),
               local=torch.arange(64, dtype=torch.int32))
    produced = assignment(producer, 'rows')
    assert produced.dtype == torch.int64
    assert (produced * 3072)[1].item() == 699_051 * 3072 > 2**31 - 1


def clear_knobs(monkeypatch):
    for key in tuple(os.environ):
        if key.startswith('MESH_FUSED_BWD_HIDDEN_'):
            monkeypatch.delenv(key)


def test_measured_defaults_and_narrow_width(monkeypatch):
    from mesh.model.fused_bwd_hidden import _hidden_config
    clear_knobs(monkeypatch)
    assert _hidden_config(3072, 64) == (64, 128, 8, 8, 2)
    assert _hidden_config(128, 64) == (64, 128, 1, 8, 2)


@pytest.mark.parametrize('stages', [2, 3])
def test_oversized_shared_memory_rejected(monkeypatch, stages):
    from mesh.model.fused_bwd_hidden import _hidden_config
    clear_knobs(monkeypatch)
    monkeypatch.setenv('MESH_FUSED_BWD_HIDDEN_BM', '128')
    monkeypatch.setenv('MESH_FUSED_BWD_HIDDEN_BKC', '256')
    monkeypatch.setenv('MESH_FUSED_BWD_HIDDEN_STAGES', str(stages))
    with pytest.raises(ValueError, match='shared memory; sm_120 limit is 101,376'):
        _hidden_config(3072, 128)


def prepare_case(monkeypatch):
    import mesh.model.fused_bwd_hidden as fb
    import mesh.model.fused_coordquant as cq
    import mesh.model.federated_relora as fr
    import mesh.model.moe_offload as mo
    import mesh.model.triton_ternary_native as tn
    import mesh.model.cutlass_grouped_expert as cg
    clear_knobs(monkeypatch)
    monkeypatch.setattr(fb, 'HAS_TRITON', True)
    monkeypatch.setattr(fb, '_FALLBACK_REASONS', set())
    monkeypatch.setattr(fb, '_CALLS', 0)
    monkeypatch.setattr(mo, '_use_cutlass_grouped_experts', lambda *a: True)
    monkeypatch.setattr(mo, '_sparse_fp4_wanted', lambda: False)
    monkeypatch.setattr(mo, '_unpack_tile_map', lambda _: (None, None, None, 1, (1, 2, 3, 4)))
    monkeypatch.setattr(fr, '_cutlass_lora_epilogue', lambda: True)
    monkeypatch.setattr(cq, 'fused_coord_quant_enabled', lambda: True)
    monkeypatch.setattr(cq, '_fused_tile_config', lambda: (64, 4, 2))
    monkeypatch.setattr(tn, 'grouped_tile_config', lambda: (64, 32, 32))
    monkeypatch.setattr(cg, '_safe_group_row_capacity', lambda *a: 128)
    monkeypatch.setenv('MESH_CUTLASS_AUTO_GROW_ROWS', '0')
    dummy = SimpleNamespace(shape=(1, 3072), dtype=torch.bfloat16,
                            device=torch.device('cpu'), is_cuda=True)
    factor = torch.empty(2, 3072, 16, dtype=torch.bfloat16)
    state = SimpleNamespace(federated_relora=None, all_lids=[0, 1],
                            a_up=torch.zeros(2, 3072))
    kernel = Mock(return_value=tuple(range(6)))
    monkeypatch.setattr(fb, 'fused_bwd_hidden', kernel)
    args = (state, dummy, dummy, dummy, dummy, dummy, factor, factor, None)
    kwargs = dict(column_scales=None, up_relu2_grad_gate=dummy,
                  has_gate=False, fuse_derivative=True, backward_inplace=False,
                  hidden_is_relu2_source=True, max_rows_per_group=128)
    return fb, kernel, args, kwargs


@pytest.mark.parametrize('kind', ['none', 'different_bank', 'shape', 'dtype', 'device', 'gate', 'memory'])
def test_prepare_uses_projection_scales_or_falls_back(monkeypatch, kind):
    fb, kernel, args, kwargs = prepare_case(monkeypatch)
    scales = None
    if kind == 'different_bank':
        scales = torch.ones(2, 3072)
    elif kind == 'shape':
        scales = torch.ones(2, 3071)
    elif kind == 'dtype':
        scales = torch.ones(2, 3072, dtype=torch.bfloat16)
    elif kind == 'device':
        scales = torch.ones(2, 3072, device='meta')
    elif kind == 'gate':
        kwargs['up_relu2_grad_gate'] = SimpleNamespace(**vars(args[2]))
    elif kind == 'memory':
        monkeypatch.setenv('MESH_FUSED_BWD_HIDDEN_BM', '128')
        monkeypatch.setenv('MESH_FUSED_BWD_HIDDEN_BKC', '256')
    kwargs['column_scales'] = scales
    result = fb.prepare_fused_bwd_hidden(*args, **kwargs)
    if kind in ('none', 'different_bank'):
        assert result == tuple(range(6))
        assert kernel.call_args.args[6] is scales
        assert scales is not args[0].a_up
    else:
        assert result is None
        kernel.assert_not_called()


@pytest.mark.parametrize('accepted', [False, True])
def test_projection_reports_precomputed_acceptance(monkeypatch, accepted):
    fb, _, args, _ = prepare_case(monkeypatch)
    import mesh.model.federated_relora as fr
    import mesh.model.fused_coordquant as cq
    import mesh.model.triton_ternary_native as tn
    state = args[0]
    x = torch.empty(1, 3072, dtype=torch.bfloat16)
    fa = torch.empty(2, 16, 128, dtype=torch.bfloat16)
    fb = args[6]
    scales = torch.ones(2, 3072)
    precomputed = tuple(range(4))
    result = (x, x)
    fused = Mock(return_value=result if accepted else None)
    monkeypatch.setattr(cq, 'relora_fused_projection', fused)
    monkeypatch.setattr(tn, 'grouped_bf16_pair_coordinates', lambda *a, **kw: x)
    monkeypatch.setattr(fr, '_base_grouped_linear', lambda *a, **kw: x)
    consumed = [True]
    output = fr._relora_grouped_projection(state, x, None, None, None,
        fa, fb, fa, fb, 1., projection='up', transposed=True,
        max_rows_per_group=128, row_column_scales=scales,
        precomputed=precomputed, precomputed_consumed=consumed)
    assert output[0] is x
    assert consumed == [accepted]
    assert fused.call_args.kwargs['column_scales'] is scales
    assert fused.call_args.kwargs['precomputed'] is precomputed


@pytest.mark.parametrize('fused,flag', [(True, True), (True, False), (False, True), (False, False)])
def test_wgrad_uses_current_relu2_flag(fused, flag):
    """Execute the production wgrad branch with controlled operands and calls."""
    tree = ast.parse((ROOT / 'mesh/model/federated_relora.py').read_text())
    branch = next(n for n in ast.walk(tree) if isinstance(n, ast.If)
                  and ast.unparse(n.test) == 'fused_hidden is not None and hidden_is_relu2_source')
    old = Mock(return_value=torch.tensor(3.))
    gradient = torch.tensor(7.)
    env = dict(fused_hidden=(None,) * 5 + (gradient,) if fused else None,
               hidden_is_relu2_source=flag, ctx=SimpleNamespace(scale=2.),
               grouped_wgrad=old, v_dn=1, h=2, offsets=3, counts=4)
    exec(compile(ast.Module(body=[branch], type_ignores=[]), '<wgrad-branch>', 'exec'), env)
    if fused and flag:
        old.assert_not_called()
        assert env['grad_a_dn'].item() == 14
    else:
        old.assert_called_once_with(1, 2, 3, 4, right_relu2=flag)
        assert env['grad_a_dn'].item() == 6


@pytest.mark.parametrize('failure', ['preflight', 'launch', 'invalid_knob'])
def test_resource_failure_uses_default_path_and_logs_once(monkeypatch, capsys, failure):
    fb, kernel, args, kwargs = prepare_case(monkeypatch)
    if failure == 'preflight':
        monkeypatch.setenv('MESH_FUSED_BWD_HIDDEN_BM', '128')
        monkeypatch.setenv('MESH_FUSED_BWD_HIDDEN_BKC', '256')
    elif failure == 'launch':
        # The staged-tile lower bound fits, but the compiled kernel does not.
        monkeypatch.setenv('MESH_FUSED_BWD_HIDDEN_BM', '64')
        monkeypatch.setenv('MESH_FUSED_BWD_HIDDEN_BKC', '256')
        kernel.side_effect = ValueError(
            'fused backward launch exceeds GPU resources: shared memory, '
            'Required: 102400, Hardware limit: 101376')
    else:
        monkeypatch.setenv('MESH_FUSED_BWD_HIDDEN_BKC', '512')
    calls = fb._CALLS
    for _ in range(2):
        assert fb.prepare_fused_bwd_hidden(*args, **kwargs) is None
    assert fb._CALLS == calls
    if failure == 'launch':
        assert kernel.call_count == 2
    else:
        kernel.assert_not_called()
    log = capsys.readouterr().out
    assert log.count('[fused-bwd-hidden] fallback:') == 1
    assert 'using default backward path' in log

    # A rejected env selection must not disable the normal fused configuration.
    clear_knobs(monkeypatch)
    kernel.side_effect = None
    assert fb.prepare_fused_bwd_hidden(*args, **kwargs) == tuple(range(6))
    assert fb._CALLS == calls + 1


@pytest.mark.parametrize('accepted', [False, True])
def test_rejected_operands_discard_both_fused_wgrads(accepted):
    tree = ast.parse((ROOT / 'mesh/model/federated_relora.py').read_text())
    discard = next(n for n in ast.walk(tree) if isinstance(n, ast.If)
                   and ast.unparse(n.test) == 'not precomputed_consumed[0]')
    up = next(n for n in ast.walk(tree) if isinstance(n, ast.If)
              and any(isinstance(child, ast.Assign)
                      and any(isinstance(t, ast.Name) and t.id == 'grad_b_up' for t in child.targets)
                      for child in n.body))
    down = next(n for n in ast.walk(tree) if isinstance(n, ast.If)
                and ast.unparse(n.test) == 'fused_hidden is not None and hidden_is_relu2_source')
    old = Mock(side_effect=lambda *a, **kw: torch.tensor(3.))
    env = dict(precomputed_consumed=[accepted],
               fused_hidden=(None,) * 4 + (torch.tensor(7.), torch.tensor(11.)),
               hidden_is_relu2_source=True, ctx=SimpleNamespace(scale=2.),
               grouped_wgrad=old, up_covector=1, u_up=2, v_dn=3, h=4,
               offsets=5, counts=6, up_relu2_grad_gate=7)
    exec(compile(ast.Module(body=[discard, up, down], type_ignores=[]),
                 '<backward-fallback>', 'exec'), env)
    if accepted:
        old.assert_not_called()
        assert env['grad_b_up'].item() == 14
        assert env['grad_a_dn'].item() == 22
    else:
        assert env['fused_hidden'] is None
        assert old.call_count == 2
        assert old.call_args_list[0].kwargs == {'left_relu2_grad_gate': 7}
        assert old.call_args_list[1].kwargs == {'right_relu2': True}
        assert env['grad_b_up'].item() == env['grad_a_dn'].item() == 6
