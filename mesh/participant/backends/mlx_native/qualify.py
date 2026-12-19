"""Real per-subject M5 Max Metal MLX hardware and benchmark measurement producer.

Runs the real production MLX model graph (AppleHybrid + MainOptimizer + Metal
NAX kernels) on the local Metal GPU, reads real macOS host unified memory
(`sysctl hw.memsize`, `vm_stat`) and MLX allocator active/peak bytes, verifies
the live synchronized system clock, and emits canonical HardwareReport and
BenchmarkReceipt CBOR bytes through BenchmarkProducer.

Unsigned local measurements only; independent offline issuer signing happens
separately during ceremony finalization.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

from mesh.node_supervisor.benchmark import EvidenceBinding
from mesh.node_supervisor.self_check import system_clock_status
from mesh.participant.backends.mlx_limits import available_bytes
from mesh.participant.backends.mlx_native import frozen
from mesh.participant.backends.mlx_native.native import (
    configure_resident_device,
    preflight_environment,
)
from mesh.participant.backends.spark_native.qualify import (
    build_disjoint_residency,
    parse_incarnations,
    produce_multi_incarnation_measurements,
    produce_native_measurement,
)
from mesh.runtime.capability import Residency, TARGET_ARCHITECTURES
from mesh.wire import ids


def _real_clock_status():
    """Query live system_clock_status(), retrying transient macOS sntp UDP timeouts."""
    last = None
    for attempt in range(4):
        st = system_clock_status()
        last = st
        if st.synchronized and st.error is None:
            return st
        if attempt < 3:
            time.sleep(0.3 * (attempt + 1))
    return last


def read_macos_memory_bytes() -> tuple[int, int]:
    """Return ``(physical_total_bytes, available_bytes)`` from macOS sysctl + vm_stat."""
    total = int(
        subprocess.check_output(['/usr/sbin/sysctl', '-n', 'hw.memsize'], text=True, timeout=5).strip()
    )
    avail = min(total, int(available_bytes()))
    return total, avail


def build_mlx_optimizer_recipe(
    cfg: dict,
    *,
    lr: float = 1e-4,
    weight_decay: float = 0.01,
    adamw_betas: tuple[float, float] = (0.9, 0.999),
    adamw_eps: float = 1e-8,
    adapter_betas: tuple[float, float] = (0.9, 0.95),
    muon_momentum: float = 0.95,
    muon_nesterov: bool = True,
    muon_ns_steps: int = 5,
    muon_block_size: int = 2048,
    recipe_version: str = 'main-mlx-v1',
) -> dict:
    """Build a canonical MainOptimizer recipe for any approved MLX shape."""
    specs = frozen.parameter_specs(cfg)
    partition = frozen.optimizer_partition(
        specs,
        scope='hidden',
        head_group_size=1,
        routed_expert_output_adamw=False,
        config_dict=cfg,
    )
    groups: dict[str, dict] = {}
    for name, (family, units) in partition.items():
        if family == 'muon':
            groups[name] = dict(
                algorithm='scaled_muon',
                lr=float(lr),
                weight_decay=float(weight_decay),
                beta1=float(adamw_betas[0]),
                beta2=float(adamw_betas[1]),
                eps=float(adamw_eps),
                momentum=float(muon_momentum),
                nesterov=bool(muon_nesterov),
                ns_steps=int(muon_ns_steps),
                units=units,
                moment_dtype='int8',
                block_size=int(muon_block_size),
            )
        elif family == 'adapter':
            groups[name] = dict(
                algorithm='adapter_adamw',
                lr=float(lr),
                weight_decay=0.0,
                beta1=float(adapter_betas[0]),
                beta2=float(adapter_betas[1]),
                eps=float(adamw_eps),
                momentum=0.0,
                nesterov=False,
                ns_steps=1,
                units=(),
                moment_dtype='fp32',
                block_size=int(muon_block_size),
            )
        else:
            wd = float(weight_decay) if len(specs[name].shape) >= 2 else 0.0
            groups[name] = dict(
                algorithm='adamw',
                lr=float(lr),
                weight_decay=wd,
                beta1=float(adamw_betas[0]),
                beta2=float(adamw_betas[1]),
                eps=float(adamw_eps),
                momentum=0.0,
                nesterov=False,
                ns_steps=1,
                units=(),
                moment_dtype='fp32',
                block_size=int(muon_block_size),
            )
    recipe = dict(
        version=recipe_version,
        groups=groups,
        clip_norm=1.0,
        router_ema=0.95,
        schedule='explicit-per-step',
        sync=b'legacy-home-v1',
    )
    if recipe_version == 'main-mlx-v2':
        from mesh.participant.backends.mlx_native.projections import FORMAT
        recipe['projection'] = FORMAT
    return recipe


def _make_paired_ternary_np(n_exp: int, rows: int, cols: int, rng) -> 'np.ndarray':
    import numpy as np

    g = cols // 8
    pat = np.array(
        [
            [1, 1, 1, 1, 0, 0, 0, 0],
            [1, 1, 0, 0, 1, 1, 0, 0],
            [1, 1, 0, 0, 0, 0, 1, 1],
            [0, 0, 1, 1, 1, 1, 0, 0],
            [0, 0, 1, 1, 0, 0, 1, 1],
            [0, 0, 0, 0, 1, 1, 1, 1],
        ],
        dtype=np.int8,
    )
    choice = rng.integers(0, 6, size=(n_exp, rows, g))
    mask = pat[choice]
    signs = rng.integers(0, 2, size=(n_exp, rows, g, 8), dtype=np.int8) * 2 - 1
    return (mask * signs).reshape(n_exp, rows, cols).astype(np.int8)


def measure_mlx_node(
    *,
    run_genesis_id: str,
    run_id: str,
    lineage_id: str,
    shape_id: str,
    shape_cid: bytes,
    package_digest: bytes,
    node_pubkey: bytes,
    incarnation: int = 1,
    incarnations: list[int] | None = None,
    microbatch_rows: int = 1,
    accumulation: int = 1,
    owner_blocks: int = 1,
    total_blocks: int = 128,
    warmup_steps: int = 2,
    measure_steps: int = 6,
    optimized_recipe: bool = True,
    ordered_reductions: bool = False,
    max_skew_ms: int = 5000,
    seed: int = 42,
) -> tuple[bytes, bytes, dict] | dict[int, tuple[bytes, bytes, dict]]:
    """Execute real MLX Metal GPU training steps and produce HardwareReport + BenchmarkReceipt."""
    os.environ['MLX_ENABLE_TF32'] = '0'
    preflight_environment(configure_buffer_defaults=True)

    import numpy as np
    import mlx.core as mx
    from mesh.backends.sr_seed import sr_run_seed_from_genesis, sr_seed_context
    from mesh.participant.backends.mlx_native import (
        eda,
        eda_fast,
        head_fast_metal,
        head_i8_metal,
        nax_i8_dense,
        nax_i8_grouped,
        session as mlx_sess,
    )
    from mesh.participant.backends.mlx_native.optimizer import MainOptimizer
    from mesh.participant.backends.mlx_native.research_loader import LOCK, load_research

    if mx.default_device().type != mx.DeviceType.gpu:
        raise RuntimeError(f'MLX Metal GPU required for m5max-128 qualification, got {mx.default_device()}')

    configure_resident_device(mx, cache_cap_gib=8 if optimized_recipe else None)
    mx.clear_cache()
    mx.reset_peak_memory()

    physical_memory_bytes, avail_bytes = read_macos_memory_bytes()
    os_baseline_bytes = max(4 << 30, physical_memory_bytes - avail_bytes)

    backend, architecture = TARGET_ARCHITECTURES['m5max-128']
    binding = EvidenceBinding(
        run_genesis_id=run_genesis_id,
        run_id=run_id,
        lineage_id=lineage_id,
        shape_cid=shape_cid,
        package_cid=ids.CID_PREFIX + package_digest,
        participant_id=ids.participant_id(node_pubkey),
        incarnation=int(incarnation),
        node_pubkey=node_pubkey,
        capacity_class='m5max-128',
        backend=backend,
        architecture=architecture,
        execution_profile='production',
    )

    cfg = frozen.config(shape_id)
    frozen.validate(cfg, allow_optimized_shapes=optimized_recipe)
    specs = frozen.parameter_specs(cfg)
    pattern = str(cfg['hybrid_override_pattern'])
    n_experts = int(cfg['n_routed_experts'])
    moe_inter = int(cfg['moe_intermediate_size'])
    moe_latent = int(cfg['moe_latent_dim'])
    seq_len = int(cfg.get('max_seq_len', 4096))
    vocab_size = int(cfg['vocab_size'])
    microbatch_tokens = int(microbatch_rows) * seq_len

    moe_layers = [i for i, k in enumerate(pattern) if k == 'E']
    n_moe = len(moe_layers)
    owned_slot_count = sum(
        1
        for l_ord in range(n_moe)
        for e in range(n_experts)
        if ((l_ord * n_experts + e) % max(1, int(total_blocks))) < max(0, int(owner_blocks))
    )
    # FP32 owner masters (up + down) + optimizer state overhead per owned expert slot.
    owner_bytes = max(
        64 << 20 if owner_blocks > 0 else 0,
        owned_slot_count * 2 * moe_inter * moe_latent * 4 * 2,
    )

    before_model = int(mx.get_active_memory())
    rng = np.random.default_rng(seed)
    hybrid = load_research('hybrid')
    ternary = load_research('ternary')
    driver = load_research('staged_backward')

    model = hybrid.AppleHybrid.__new__(hybrid.AppleHybrid)
    model.c, model.pattern = dict(cfg), pattern
    model.params = {}
    for name, spec in specs.items():
        if '.experts.' in name and name.endswith(('_B',)):
            arr = np.zeros(spec.shape, dtype=np.float32)
        elif name.endswith('.norm.weight') or name in ('final_norm.weight', 'block_attn_res_head.norm.weight'):
            arr = np.ones(spec.shape, dtype=np.float32)
        else:
            arr = (rng.standard_normal(spec.shape) * 0.02).astype(np.float32)
        model.params[name] = mx.array(arr, dtype=mx.float32)

    model.experts = {}
    model.beta = {}
    for layer_idx in moe_layers:
        up_codes = _make_paired_ternary_np(n_experts, moe_inter, moe_latent, rng)
        dn_codes = _make_paired_ternary_np(n_experts, moe_latent, moe_inter, rng)
        up_w = mx.array(ternary.pack2(up_codes), dtype=mx.uint32)
        dn_w = mx.array(ternary.pack2(dn_codes), dtype=mx.uint32)
        p_up = mlx_sess.projection(up_w, 1.0 / 64.0, retain_transpose=not optimized_recipe)
        p_dn = mlx_sess.projection(dn_w, 1.0 / 32.0, retain_transpose=False)
        model.experts[layer_idx] = ternary.AppleExpertLayer(p_up, p_dn, {}, metal_routing=True)
        model.beta[layer_idx] = mx.zeros((n_experts,), dtype=mx.float32)
        mx.eval(up_w, dn_w, model.beta[layer_idx])
        del up_codes, dn_codes

    mlx_sess._configure(model, optimized_recipe=optimized_recipe)
    mx.eval(model.params)
    after_model = int(mx.get_active_memory())
    replica_bytes = max(1 << 20, after_model - before_model)

    recipe = build_mlx_optimizer_recipe(cfg)
    optimizer = MainOptimizer(
        recipe,
        specs,
        xp=mx,
        fused_adamw=bool(optimized_recipe),
        compiled_muon=bool(optimized_recipe),
        fused_clip=bool(optimized_recipe),
        batched_muon=bool(optimized_recipe),
        muon_ns_dtype='fp16' if optimized_recipe else 'fp32',
    )
    opt_state = optimizer.fresh(model.params)
    mx.eval(opt_state)
    after_opt = int(mx.get_active_memory())
    learner_bytes = max(1 << 20, after_opt - after_model)

    rates = {name: 1e-4 for name in specs}
    sr_seed = sr_run_seed_from_genesis(run_genesis_id)
    hi_tok = min(50000, vocab_size)

    def _run_one_update(step_idx: int) -> int:
        nonlocal opt_state
        with LOCK:
            orig_gdn = hybrid.gdn
            orig_linear = hybrid.linear
            sel_mod = load_research('saved_expert_layer')
            gdn_saved_mod = load_research('gdn_saved_layer')
            head_modules = [load_research('staged_head'), load_research('head_configurable')]
            orig_sel = sel_mod.capture
            orig_gdn_cap = gdn_saved_mod.capture
            orig_heads = [m.value_and_grad for m in head_modules]
            if optimized_recipe:
                hybrid.gdn = eda_fast.body_fast
                hybrid.linear = nax_i8_dense.linear_nax_i8
                nax_i8_dense.reset_dense_sr_counter()
                gdn_saved_mod.capture = eda_fast.capture_saved_eda
                sel_mod.capture = nax_i8_grouped.capture_nax_i8_grouped

                def _opt_head(hidden, targets, head, **kwargs):
                    t_valid = int(hidden.shape[0])
                    v_dim, d_dim = int(head.shape[0]), int(head.shape[1])
                    if t_valid % 128 == 0 and v_dim % 128 == 0 and d_dim % 128 == 0:
                        return head_i8_metal.value_and_grad(
                            hidden, targets, head,
                            chunk_size=int(kwargs.get('chunk_size', 4096)),
                            allow_fallback=False,
                        )
                    return head_fast_metal.value_and_grad(
                        hidden, targets, head,
                        chunk_size=min(2048, int(kwargs.get('chunk_size', 2048))),
                    )

                for m in head_modules:
                    m.value_and_grad = _opt_head
            else:
                hybrid.gdn = eda.body

            try:
                summed: dict = {}
                counts_by_layer: dict[int, mx.array] = {}
                total_toks = 0
                for micro_i in range(int(accumulation)):
                    for row_i in range(int(microbatch_rows)):
                        tok_rng = np.random.default_rng(seed + step_idx * 1009 + micro_i * 31 + row_i)
                        toks = tok_rng.integers(1, hi_tok, size=(seq_len + 1,), dtype=np.int32)
                        x = mx.array(toks[:-1], dtype=mx.int32)
                        y = mx.array(toks[1:], dtype=mx.int32)
                        model.c['doc_lengths'] = [seq_len]
                        with sr_seed_context(run_seed=sr_seed, update=step_idx, microbatch=micro_i * int(microbatch_rows) + row_i):
                            (val, obs), grad = driver.staged_value_and_grad(model, model.params, x, y, step_idx)
                        mx.eval(val, grad)
                        total_toks += seq_len
                        w = 1.0 / float(int(accumulation) * int(microbatch_rows))
                        for k, g in grad.items():
                            summed[k] = (summed[k] + g * w) if k in summed else (g * w)
                        for layer_idx, ob in obs:
                            cnt = ob[n_experts:].astype(mx.int32)
                            counts_by_layer[layer_idx] = (
                                counts_by_layer[layer_idx] + cnt
                                if layer_idx in counts_by_layer
                                else cnt
                            )
                        mx.eval(summed)
                active = {
                    n: counts_by_layer.get(int(n.split('.')[1]), mx.zeros((n_experts,), mx.int32)) > 0
                    for n in specs
                    if '.experts.' in n
                }
                model.params, opt_state = optimizer.update(
                    model.params,
                    summed,
                    opt_state,
                    rates=rates,
                    active=active,
                    evaluate=lambda p, s: mx.eval(p, s),
                )
                mx.eval(model.params, opt_state)
                if optimized_recipe:
                    nax_i8_dense.clear_dense_i8_cache()
                return total_toks
            finally:
                hybrid.gdn = orig_gdn
                hybrid.linear = orig_linear
                sel_mod.capture = orig_sel
                gdn_saved_mod.capture = orig_gdn_cap
                for m, orig in zip(head_modules, orig_heads, strict=True):
                    m.value_and_grad = orig
                model.c.pop('doc_lengths', None)

    step_counter = 0
    for _ in range(int(warmup_steps)):
        _run_one_update(step_counter)
        step_counter += 1
    mx.clear_cache()
    steady_after_opt = int(mx.get_active_memory())
    learner_bytes = max(learner_bytes, max(1 << 20, steady_after_opt - after_model))
    mx.reset_peak_memory()

    def _run_measured() -> tuple[int, Residency]:
        nonlocal step_counter
        measured_tokens = 0
        for _ in range(int(measure_steps)):
            measured_tokens += _run_one_update(step_counter)
            step_counter += 1
        peak_mlx = int(mx.get_peak_memory())
        workspace_bytes = max(1 << 20, peak_mlx - steady_after_opt)
        staging_bytes = 2 << 30
        reserve_bytes = 2 << 30
        used_non_os = (
            replica_bytes
            + learner_bytes
            + owner_bytes
            + workspace_bytes
            + staging_bytes
            + reserve_bytes
        )
        os_bytes = min(os_baseline_bytes, max(1 << 30, physical_memory_bytes - used_non_os))
        residency = build_disjoint_residency(
            physical_memory_bytes=physical_memory_bytes,
            replica_bytes=replica_bytes,
            learner_bytes=learner_bytes,
            owner_bytes=owner_bytes,
            os_bytes=os_bytes,
            workspace_bytes=workspace_bytes,
            staging_bytes=staging_bytes,
            reserve_bytes=reserve_bytes,
        )
        return measured_tokens, residency

    if incarnations is None:
        return produce_native_measurement(
            binding=binding,
            run_steps=_run_measured,
            microbatch_tokens=microbatch_tokens,
            accumulation=int(accumulation),
            owner_blocks=int(owner_blocks),
            native_clock=_real_clock_status,
            max_skew_ms=int(max_skew_ms),
        )
    return produce_multi_incarnation_measurements(
        binding=binding,
        incarnations=[int(x) for x in incarnations],
        run_steps=_run_measured,
        microbatch_tokens=microbatch_tokens,
        accumulation=int(accumulation),
        owner_blocks=int(owner_blocks),
        native_clock=_real_clock_status,
        max_skew_ms=int(max_skew_ms),
    )


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-genesis-id', required=True)
    parser.add_argument('--run-id', required=True)
    parser.add_argument('--lineage-id', required=True)
    parser.add_argument('--shape', default='fine3_p2_e8_k2_d128_cpu')
    parser.add_argument('--shape-cid', required=True, help='hex CID of model-shape.cbor')
    parser.add_argument('--package-digest', required=True, help='64-char hex SHA-256 package digest')
    parser.add_argument('--node-pubkey-file', required=True, help='path to 32-byte raw node public key')
    parser.add_argument('--incarnation', type=int, default=1)
    parser.add_argument('--incarnations', default='', help='optional incarnation spec (e.g. 1..200 or 1,2,3)')
    parser.add_argument('--microbatch-rows', type=int, default=1)
    parser.add_argument('--accumulation', type=int, default=1)
    parser.add_argument('--owner-blocks', type=int, default=1)
    parser.add_argument('--total-blocks', type=int, default=128)
    parser.add_argument('--warmup-steps', type=int, default=2)
    parser.add_argument('--measure-steps', type=int, default=6)
    parser.add_argument('--optimized-recipe', action='store_true', default=True)
    parser.add_argument('--no-optimized-recipe', dest='optimized_recipe', action='store_false')
    parser.add_argument('--ordered-reductions', action='store_true', default=False)
    parser.add_argument('--max-skew-ms', type=int, default=5000)
    parser.add_argument('--out-dir', required=True)
    args = parser.parse_args(argv)

    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    node_pubkey = Path(args.node_pubkey_file).read_bytes()
    if len(node_pubkey) != 32:
        raise SystemExit(f'node pubkey must be 32 bytes, got {len(node_pubkey)}')

    inc_list = parse_incarnations(args.incarnations) if args.incarnations else []
    if len(inc_list) > 1:
        multi = measure_mlx_node(
            run_genesis_id=args.run_genesis_id,
            run_id=args.run_id,
            lineage_id=args.lineage_id,
            shape_id=args.shape,
            shape_cid=bytes.fromhex(args.shape_cid),
            package_digest=bytes.fromhex(args.package_digest.removeprefix('sha256:')),
            node_pubkey=node_pubkey,
            incarnation=inc_list[0],
            incarnations=inc_list,
            microbatch_rows=args.microbatch_rows,
            accumulation=args.accumulation,
            owner_blocks=args.owner_blocks,
            total_blocks=args.total_blocks,
            warmup_steps=args.warmup_steps,
            measure_steps=args.measure_steps,
            optimized_recipe=args.optimized_recipe,
            ordered_reductions=args.ordered_reductions,
            max_skew_ms=args.max_skew_ms,
        )
        summaries = []
        for inc_i, (hw_bytes, bench_bytes, summary) in sorted(multi.items()):
            sub = out_dir / f'inc_{inc_i}'
            sub.mkdir(parents=True, exist_ok=True)
            (sub / 'hardware.cbor').write_bytes(hw_bytes)
            (sub / 'benchmark.cbor').write_bytes(bench_bytes)
            summary['hardware_sha256'] = hashlib.sha256(hw_bytes).hexdigest()
            summary['benchmark_sha256'] = hashlib.sha256(bench_bytes).hexdigest()
            (sub / 'measurement.json').write_text(json.dumps(summary, indent=2, sort_keys=True) + '\n', encoding='utf-8')
            if inc_i == inc_list[0]:
                (out_dir / 'hardware.cbor').write_bytes(hw_bytes)
                (out_dir / 'benchmark.cbor').write_bytes(bench_bytes)
                (out_dir / 'measurement.json').write_text(json.dumps(summary, indent=2, sort_keys=True) + '\n', encoding='utf-8')
            summaries.append(summary)
        print(json.dumps(summaries[0], indent=2, sort_keys=True), flush=True)
        return 0

    hw_bytes, bench_bytes, summary = measure_mlx_node(
        run_genesis_id=args.run_genesis_id,
        run_id=args.run_id,
        lineage_id=args.lineage_id,
        shape_id=args.shape,
        shape_cid=bytes.fromhex(args.shape_cid),
        package_digest=bytes.fromhex(args.package_digest.removeprefix('sha256:')),
        node_pubkey=node_pubkey,
        incarnation=inc_list[0] if inc_list else args.incarnation,
        microbatch_rows=args.microbatch_rows,
        accumulation=args.accumulation,
        owner_blocks=args.owner_blocks,
        total_blocks=args.total_blocks,
        warmup_steps=args.warmup_steps,
        measure_steps=args.measure_steps,
        optimized_recipe=args.optimized_recipe,
        ordered_reductions=args.ordered_reductions,
        max_skew_ms=args.max_skew_ms,
    )
    (out_dir / 'hardware.cbor').write_bytes(hw_bytes)
    (out_dir / 'benchmark.cbor').write_bytes(bench_bytes)
    summary['hardware_sha256'] = hashlib.sha256(hw_bytes).hexdigest()
    summary['benchmark_sha256'] = hashlib.sha256(bench_bytes).hexdigest()
    (out_dir / 'measurement.json').write_text(json.dumps(summary, indent=2, sort_keys=True) + '\n', encoding='utf-8')
    print(json.dumps(summary, indent=2, sort_keys=True), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
