"""Device-free native shape dependency, pinned to the installed frozen/approved assets."""
import json
from pathlib import Path

from mesh.control import schema as S
from mesh.runtime.fleet_formats.tensors import pack,unpack
from mesh.runtime.join_control_pack import require
from mesh.wire import cbor,ids
from mesh.wire.status import DynStatus as D

_OPTIMIZED_SHAPE_OVERRIDES = {
    'fine3_f7168_k10': {},
    'fine3_p20_e80_k4_f7168': {
        'n_routed_experts': 80,
        'num_experts_per_tok': 4,
        'hybrid_override_pattern': 'WEREREREWE*EREREREWE*EREREREWE*ERERE*EWE',
    },
    'fine3_p16_e80_k4_f7680': {
        'n_routed_experts': 80,
        'num_experts_per_tok': 4,
        'moe_intermediate_size': 7680,
        'hybrid_override_pattern': 'WERERERE*EREREREWE*EREREREWE*EWE',
    },
    'fine3_p14_e96_k4_f7168': {
        'num_experts_per_tok': 4,
        'hybrid_override_pattern': 'WEREREREWE*EREREWERERE*EREWE',
    },
    'fine3_p12_e64_k6_f14080': {
        'benchmark_variant': 'fine3-shapes5b-v1',
        'n_routed_experts': 64,
        'num_experts_per_tok': 6,
        'moe_intermediate_size': 14080,
        'hybrid_override_pattern': 'WERERERE*EREREWERERE*EWE',
    },
    'fine3_p12_e80_k8_f11008_nosh': {
        'benchmark_variant': 'fine3-shapes5b-v1',
        'n_routed_experts': 80,
        'num_experts_per_tok': 8,
        'moe_intermediate_size': 11008,
        'n_shared_experts': 0,
        'shared_expert_intermediate_size': None,
        'hybrid_override_pattern': 'WERERERE*EREREWERERE*EWE',
    },
    'fine3_p20_e96_k10_f7168': {
        'benchmark_variant': 'fine3-shapeq-v1',
        'n_routed_experts': 96,
        'num_experts_per_tok': 10,
        'moe_intermediate_size': 7168,
        'hybrid_override_pattern': 'WEREREREWE*EREREREWE*EREREREWE*ERERE*EWE',
    },
    'fine3_p16_e112_k10_f7168': {
        'benchmark_variant': 'fine3-shapeq-v1',
        'n_routed_experts': 112,
        'num_experts_per_tok': 10,
        'moe_intermediate_size': 7168,
        'hybrid_override_pattern': 'WERERERE*EREWERE*EREWERE*ERE*EWE',
    },
    'fine3_p2_e8_k2_f1024': {
        'benchmark_variant': 'fine3-small-dev-v1',
        'n_routed_experts': 8,
        'num_experts_per_tok': 2,
        'moe_intermediate_size': 1024,
        'shared_expert_intermediate_size': 1024,
        'hybrid_override_pattern': 'W*ERE',
    },
    'fine3_p2_e8_k2_d128_cpu': {
        'benchmark_variant': 'fine3-cpu-dev-v1',
        'd_model': 64,
        'vocab_size': 512,
        'n_q_heads': 2,
        'n_kv_heads': 1,
        'head_dim': 32,
        'headdim': 32,
        'gdn2_n_heads': 2,
        'gdn2_head_dim': 32,
        'msa_head_dim': 128,
        'msa_kv_latent_dim': 32,
        'msa_block_size': 128,
        'msa_sparse_topk': 4,
        'msa_index_loss_tokens': 16,
        'msa_index_query_chunk': 16,
        'msa_index_warmup_steps': 1000000,
        'moe_latent_dim': 64,
        'moe_intermediate_size': 64,
        'shared_expert_intermediate_size': 64,
        'n_routed_experts': 8,
        'num_experts_per_tok': 2,
        'sliding_window_size': 256,
        'max_seq_len': 4096,
        'hybrid_override_pattern': 'W*EWE',
    },
}


def descriptor(shape_id='fine3_f7168_k10', *, optimized_recipe=False):
    mesh = Path(__file__).resolve().parents[1]
    spark = mesh / 'backends/spark_gb10'
    asset = (spark / 'fine3.json' if spark.is_dir()
             else mesh / 'participant/backends/mlx_native/frozen_config.json')
    config = dict(json.loads(asset.read_text())['config'])
    if optimized_recipe:
        require(type(shape_id) is str and shape_id in _OPTIMIZED_SHAPE_OVERRIDES, D.REFUSED_POLICY)
        config.update(_OPTIMIZED_SHAPE_OVERRIDES[shape_id])
    else:
        require(shape_id == 'fine3_f7168_k10', D.REFUSED_POLICY)
    return dict(v=1,kind='native-fleet-model-v1',shape_id=shape_id,
        tokenizer_id='o200k-d1',sequence_length=4096,adapter_rank=32,config=config)


def validate(record,value,run):
    require(run['v'] == 2 and run['execution_profile'] == 'production' and
        run.get('state_paging',{}).get('v') == 4,D.REFUSED_POLICY)
    raw = cbor.encode(value)
    parsed = unpack(raw)
    if record == 'model-shape':
        opt_flag = S.optimized_recipe_enabled(run)
        expected = descriptor(run['model']['shape_id'], optimized_recipe=opt_flag)
        require(raw == pack(expected) and ids.cid(raw) == run['model']['shape_cid'],D.REFUSED_BINDING,
                'native shape differs from the installed approved full graph')
        require(all(parsed[k] == run['model'][k] for k in
            ('shape_id','tokenizer_id','sequence_length','adapter_rank')),D.REFUSED_BINDING)
    else:
        from mesh.runtime.fleet_native_recipe import validate as recipe_container
        recipe_container(parsed)
        require(ids.cid(pack(parsed)) == run['model']['recipe_cid'],D.REFUSED_BINDING)
