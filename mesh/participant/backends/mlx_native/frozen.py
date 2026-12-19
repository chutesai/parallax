"""Device-free frozen namespace, derived from main constructors, never weights.

The supplied B constructor predates EDA. Only its R body is replaced; the
selected expert/BAR/head/attention implementation and flags stay pinned.
"""
import json
from pathlib import Path

from mesh.runtime.fleet_formats.tensors import TensorSpec, require
from mesh.runtime.fleet_native_shape import _OPTIMIZED_SHAPE_OVERRIDES as OPTIMIZED_SHAPE_OVERRIDES

SHAPE = 'fine3_f7168_k10'
PATTERN = 'WEREREREWE*EREREWERERE*EREWERERE*EREWE*EREWE'
FACTORS = ('up_A', 'up_B', 'dn_A', 'dn_B')
OPTIMIZED_SHAPES = tuple(OPTIMIZED_SHAPE_OVERRIDES)

_FAMILY_MUTABLE_KEYS = frozenset({
    'shape_id',
    'benchmark_variant',
    'hybrid_override_pattern',
    'n_routed_experts',
    'num_experts_per_tok',
    'moe_intermediate_size',
    'n_shared_experts',
    'shared_expert_intermediate_size',
    'doc_tokens',
    'doc_lengths',
})


def config(shape_id=SHAPE):
    require(type(shape_id) is str and shape_id in OPTIMIZED_SHAPE_OVERRIDES,
            f'unsupported MLX shape: {shape_id!r}')
    c = json.loads(Path(__file__).with_name('frozen_config.json').read_text())['config']
    c.update(OPTIMIZED_SHAPE_OVERRIDES[shape_id])
    c.update(shape_id=shape_id, adapter_rank=32, lora_alpha=32, doc_tokens=None)
    return c


def config_for(shape_id=SHAPE):
    """Device-free config dictionary for frozen or any approved optimized shape."""
    return config(shape_id)


def is_valid_family_config(c):
    """Return True if ``c`` is a valid member of the fine-3 shape family."""
    if not isinstance(c, dict):
        return False
    base = config(SHAPE)
    for k, v in base.items():
        if k in _FAMILY_MUTABLE_KEYS:
            continue
        if c.get(k) != v:
            return False
    pat = c.get('hybrid_override_pattern')
    if not isinstance(pat, str) or not pat or any(ch not in 'RW*E' for ch in pat):
        return False
    n_pairs = pat.count('E')
    if not (12 <= n_pairs <= 22 and len(pat) == 2 * n_pairs):
        return False
    n_e = c.get('n_routed_experts')
    topk = c.get('num_experts_per_tok')
    f_dim = c.get('moe_intermediate_size')
    n_sh = c.get('n_shared_experts')
    sf = c.get('shared_expert_intermediate_size')
    if not (type(n_e) is int and 64 <= n_e <= 128):
        return False
    if not (type(topk) is int and 4 <= topk <= 10 and topk < n_e):
        return False
    if not (type(f_dim) is int and 7168 <= f_dim <= 14080 and f_dim % 64 == 0):
        return False
    if n_sh == 0:
        if sf not in (None, 0):
            return False
    elif n_sh == 1:
        if not (type(sf) is int and sf > 0 and sf % 64 == 0):
            return False
    else:
        return False
    return True


def validate(c, *, allow_optimized_shapes=False):
    if not allow_optimized_shapes:
        expected = config(SHAPE)
        require(all(c.get(k) == v for k, v in expected.items()), 'frozen model geometry/semantics differ')
        return
    shape_id = c.get('shape_id')
    if isinstance(shape_id, str) and shape_id in OPTIMIZED_SHAPE_OVERRIDES:
        expected = config(shape_id)
        require(all(c.get(k) == v for k, v in expected.items()),
                f'optimized model geometry/semantics differ for {shape_id}')
        return
    require(is_valid_family_config(c), 'model geometry outside approved fine-3 shape family')


def parameter_specs(c=None):
    """Canonical native names, axes and FP32 masters; tied head occurs once.

    R names/shapes follow EDALayer._fast_impl, not the old GDN2 bridge.
    Shared names map to MoELayer.shared_experts.{0}.up/down_proj.weight.
    No accelerator or torch import and no tensor allocation.
    """
    c = config() if c is None else c
    d, v, z, e = (c[k] for k in ('d_model', 'vocab_size', 'moe_latent_dim', 'n_routed_experts'))
    out = {}

    def add(n, s, axes=None):
        if axes is None:
            axes = ('output', 'input') if len(s) == 2 else ('channel',)
        out[n] = TensorSpec(n, 'float32', s, axes)

    add('embed.weight', (v, d), ('vocabulary', 'channel'))
    add('final_norm.weight', (d,))
    add('block_attn_res_head.norm.weight', (d,))
    add('block_attn_res_head.proj.weight', (1, d))
    for i, kind in enumerate(c['hybrid_override_pattern']):
        p = f'layers.{i}.'
        add(f'block_attn_res.{i}.norm.weight', (d,))
        add(f'block_attn_res.{i}.proj.weight', (1, d))
        add(p + 'norm.weight', (d,))
        if kind == 'R':
            h, hd = c['gdn2_n_heads'], c['gdn2_head_dim']
            width, er, dr = h * hd, h * 16, h * 16
            q = p + '_fast_impl.'
            for n in ('q', 'k', 'v'):
                add(q + n + '_proj.weight', (width, d))
                add(q + n + '_conv1d.weight', (width, 1, 4), ('channel', 'group', 'tap'))
            for n, r in (('e', er), ('f', dr), ('g', hd)):
                add(q + n + '_proj.0.weight', (r, d))
                add(q + n + '_proj.1.weight', (width, r))
            add(q + 'g_proj.1.bias', (width,))
            for n in ('b', 'c'):
                add(q + n + '_proj.weight', (h, d))
                add(q + n + '_proj.bias', (h,))
            add(q + 'A_log', (h,))
            add(q + 'dt_bias', (width,))
            add(q + 'o_norm.weight', (hd,))
            add(q + 'o_proj.weight', (d, width))
        elif kind == 'E':
            add(p + 'latent_down.weight', (z, d))
            add(p + 'latent_up.weight', (d, z))
            add(p + 'router.gate.weight', (e, z))
            sf = c.get('shared_expert_intermediate_size')
            if c.get('n_shared_experts', 1) > 0 and sf is not None:
                add(p + 'shared_up.weight', (sf, d))
                add(p + 'shared_down.weight', (d, sf))
            r, f = c['adapter_rank'], c['moe_intermediate_size']
            for n, s, axes in (
                ('up_A', (e, r, z), ('expert', 'rank', 'input')),
                ('up_B', (e, f, r), ('expert', 'output', 'rank')),
                ('dn_A', (e, r, f), ('expert', 'rank', 'input')),
                ('dn_B', (e, z, r), ('expert', 'output', 'rank')),
            ):
                add(p + 'experts.' + n, s, axes)
        else:
            nh, kv = c['n_q_heads'], c['n_kv_heads']
            hd = c['msa_head_dim'] if kind == '*' else c['head_dim']
            add(p + 'q_proj.weight', (nh * hd, d))
            add(p + 'o_proj.weight', (d, nh * hd))
            if kind == 'W':
                for n in ('k', 'v'):
                    add(p + n + '_proj.weight', (kv * hd, d))
            else:
                latent, ir = c['msa_kv_latent_dim'], c.get('msa_index_rank') or max(8, d // 4)
                add(p + 'kv_down_proj.weight', (latent, d))
                add(p + 'kv_latent_norm.weight', (latent,))
                for n in ('k', 'v'):
                    add(p + n + '_up_proj.weight', (kv * hd, latent))
                for n, s in {'index_q_down.weight': (ir, d), 'index_q_up.weight': (kv * hd, ir),
                             'index_k_down.weight': (ir, d), 'index_k_up.weight': (hd, ir)}.items():
                    add(p + n, s)
    return out


def source_name(name):
    """Explicit aliases for the main model; no shape-based inference."""
    if '.shared_up.' in name:
        return name.replace('.shared_up.', '.shared_experts.0.up_proj.')
    if '.shared_down.' in name:
        return name.replace('.shared_down.', '.shared_experts.0.down_proj.')
    return name


def optimizer_partition(specs, *, scope, head_group_size, routed_expert_output_adamw=False, config_dict=None):
    """Main build_muon_parameter_plan partitions; adapter factors are separate.

    Returns per-name (algorithm family, contiguous row units). Runtime rates,
    decay, moment precision and schedule MUST come from the accepted recipe.
    """
    require(scope in ('hidden', 'targeted'), 'unknown Muon scope')
    require(type(head_group_size) is int and head_group_size > 0, 'invalid head group')
    require(routed_expert_output_adamw is False, 'routed experts are adapter-only; unsupported output optimizer override')
    c, result = (config() if config_dict is None else config_dict), {}
    for n, s in specs.items():
        if '.experts.' in n:
            result[n] = ('adapter', ())
            continue
        excluded = (len(s.shape) != 2 or min(s.shape) < 2 or n == 'embed.weight' or
                    '.router.' in n or '.index_' in n)
        parts = n.split('.')
        layer = int(parts[1]) if n.startswith('layers.') else None
        kind = c['hybrid_override_pattern'][layer] if layer is not None else None
        attention = kind in ('W', '*') and parts[-2] in ('q_proj', 'k_proj', 'v_proj', 'k_up_proj', 'v_up_proj', 'o_proj')
        if excluded or (scope == 'targeted' and not attention):
            result[n] = ('adamw', ())
        elif attention and parts[-2] != 'o_proj':
            heads = c['n_q_heads'] if parts[-2].startswith('q') else c['n_kv_heads']
            require(heads % head_group_size == 0, 'head group does not divide heads')
            rows = s.shape[0] // heads * head_group_size
            result[n] = ('muon', tuple((i, i + rows) for i in range(0, s.shape[0], rows)))
        else:
            result[n] = ('muon', ((0, s.shape[0]),))
    return result
