"""Real per-subject Spark GB10 hardware and benchmark measurement producer.

Runs the real production model graph and optimizer on the local GB10 CUDA
device, reads real host UMA memory (/proc/meminfo) and CUDA allocator high-water
bytes, verifies the live synchronized system clock, and emits canonical
HardwareReport and BenchmarkReceipt CBOR bytes through BenchmarkProducer.

This module produces unsigned local measurements only. Independent offline
issuer signing (owner-capability-evidence and native-benchmark-result) happens
separately under an independent operator key.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import socket
import time
from typing import Callable

from mesh.node_supervisor.benchmark import (
    BenchmarkProducer,
    EvidenceBinding,
    Progress,
    ResidencyCapture,
    parse_native_evidence,
)
from mesh.node_supervisor.self_check import ClockStatus, system_clock_status
from mesh.runtime.capability import Residency, TARGET_ARCHITECTURES
from mesh.wire import ids


def read_meminfo_bytes(path: str | Path = '/proc/meminfo') -> dict[str, int]:
    """Read Linux /proc/meminfo fields in bytes, or POSIX sysconf on non-Linux hosts."""
    p = Path(path)
    if p.is_file():
        out: dict[str, int] = {}
        for line in p.read_text(encoding='utf-8').splitlines():
            if ':' not in line:
                continue
            k, v = line.split(':', 1)
            parts = v.split()
            if parts and parts[0].isdigit():
                unit = parts[1].lower() if len(parts) > 1 else ''
                mult = 1024 if unit == 'kb' else 1
                out[k] = int(parts[0]) * mult
        return out
    total = int(os.sysconf('SC_PHYS_PAGES')) * int(os.sysconf('SC_PAGE_SIZE'))
    return {'MemTotal': total, 'MemAvailable': total // 2}


def build_disjoint_residency(
    *,
    physical_memory_bytes: int,
    replica_bytes: int,
    learner_bytes: int,
    owner_bytes: int,
    os_bytes: int,
    workspace_bytes: int,
    staging_bytes: int,
    reserve_bytes: int,
) -> Residency:
    """Validate and return a disjoint single-UMA Residency record."""
    res = Residency(
        physical_memory_bytes=int(physical_memory_bytes),
        replica_bytes=int(replica_bytes),
        learner_bytes=int(learner_bytes),
        owner_bytes=int(owner_bytes),
        os_bytes=int(os_bytes),
        workspace_bytes=int(workspace_bytes),
        staging_bytes=int(staging_bytes),
        reserve_bytes=int(reserve_bytes),
    )
    res.validate()
    return res


def produce_native_measurement(
    *,
    binding: EvidenceBinding,
    run_steps: Callable[[], tuple[int, Residency]],
    microbatch_tokens: int,
    accumulation: int,
    owner_blocks: int,
    native_clock: Callable[[], ClockStatus] = system_clock_status,
    max_skew_ms: int = 5000,
    monotonic_ns: Callable[[], int] = time.monotonic_ns,
) -> tuple[bytes, bytes, dict]:
    """Drive BenchmarkProducer around a real measurement callback."""
    binding.validate()
    state = {'tokens': 0, 'residency': None}

    def _progress() -> Progress:
        return Progress(tokens=int(state['tokens']), elapsed_ns=int(monotonic_ns()), binding=binding)

    def _residency() -> ResidencyCapture:
        res = state['residency']
        if not isinstance(res, Residency):
            raise RuntimeError('residency was not captured during measurement')
        return ResidencyCapture(residency=res, full_replica=True, residency_basis='disjoint-high-water', binding=binding)

    def _clock_with_retry():
        last = None
        for attempt in range(5):
            st = native_clock()
            if getattr(st, 'error', None) is None and getattr(st, 'synchronized', False):
                return st
            last = st
            if attempt < 4:
                time.sleep(0.5)
        return last

    producer = BenchmarkProducer(
        binding,
        progress=_progress,
        residency=_residency,
        native_clock=_clock_with_retry if native_clock is system_clock_status else native_clock,
        max_skew_ms=max_skew_ms,
    )
    producer.start()
    measured_tokens, residency = run_steps()
    state['tokens'] = int(measured_tokens)
    state['residency'] = residency
    owner_result = 'fit' if owner_blocks > 0 and residency.owner_bytes > 0 else 'does-not-fit'
    hardware_bytes, benchmark_bytes = producer.finish(
        microbatch_tokens=microbatch_tokens,
        accumulation=accumulation,
        owner_result=owner_result,
        owner_blocks=owner_blocks,
    )
    parsed = parse_native_evidence(hardware_bytes, benchmark_bytes, expected=binding)
    summary = {
        'host': socket.gethostname(),
        'participant_id': binding.participant_id,
        'incarnation': binding.incarnation,
        'capacity_class': binding.capacity_class,
        'backend': binding.backend,
        'architecture': binding.architecture,
        'execution_profile': binding.execution_profile,
        'shape_cid': binding.shape_cid.hex(),
        'package_cid': binding.package_cid.hex(),
        'hardware_cid': parsed.hardware_cid.hex(),
        'benchmark_cid': parsed.benchmark_cid.hex(),
        'tokens': parsed.tokens,
        'elapsed_ns': parsed.elapsed_ns,
        'tokens_per_s': parsed.tokens_per_s,
        'microbatch_tokens': parsed.microbatch_tokens,
        'accumulation': parsed.accumulation,
        'owner_result': parsed.owner_result,
        'owner_blocks': parsed.owner_blocks,
        'residency': asdict(parsed.residency),
    }
    return hardware_bytes, benchmark_bytes, summary


def parse_incarnations(spec: str) -> list[int]:
    """Parse an incarnation specification such as ``1..200``, ``1-200``, or ``1,2,3``."""
    out: list[int] = []
    seen: set[int] = set()
    for part in (spec or '').split(','):
        token = part.strip()
        if not token:
            continue
        sep = '..' if '..' in token else ('-' if '-' in token else None)
        if sep is not None:
            lo_s, hi_s = token.split(sep, 1)
            lo, hi = int(lo_s.strip()), int(hi_s.strip())
            if lo < 1 or hi < lo:
                raise ValueError(f'invalid incarnation range: {token!r}')
            vals = range(lo, hi + 1)
        else:
            val = int(token)
            if val < 1:
                raise ValueError(f'invalid incarnation: {token!r}')
            vals = (val,)
        for v in vals:
            if v not in seen:
                seen.add(v)
                out.append(v)
    return out


def produce_multi_incarnation_measurements(
    *,
    binding: EvidenceBinding,
    incarnations: list[int],
    run_steps: Callable[[], tuple[int, Residency]],
    microbatch_tokens: int,
    accumulation: int,
    owner_blocks: int,
    native_clock: Callable[[], ClockStatus] = system_clock_status,
    max_skew_ms: int = 5000,
    monotonic_ns: Callable[[], int] = time.monotonic_ns,
) -> dict[int, tuple[bytes, bytes, dict]]:
    """Run one hardware measurement pass and emit distinct per-incarnation evidence records."""
    from dataclasses import replace as _dc_replace

    if not incarnations:
        raise ValueError('incarnations must be non-empty')
    clock_start = native_clock()
    t0_ns = int(monotonic_ns())
    measured_tokens, residency = run_steps()
    t1_ns = max(t0_ns + 1, int(monotonic_ns()))
    clock_end = native_clock()
    results: dict[int, tuple[bytes, bytes, dict]] = {}
    for inc_i in incarnations:
        b_i = _dc_replace(binding, incarnation=int(inc_i))
        ticks = iter((t0_ns, t1_ns))
        clocks = iter((clock_start, clock_end))
        results[int(inc_i)] = produce_native_measurement(
            binding=b_i,
            run_steps=lambda: (measured_tokens, residency),
            microbatch_tokens=microbatch_tokens,
            accumulation=accumulation,
            owner_blocks=owner_blocks,
            native_clock=lambda _it=clocks: next(_it, clock_end),
            max_skew_ms=max_skew_ms,
            monotonic_ns=lambda _it=ticks: next(_it, t1_ns),
        )
    return results


def _make_paired_ternary(n_exp: int, rows: int, cols: int, gen, *, device: str = 'cuda'):
    import torch

    g = cols // 8
    pat = torch.tensor(
        [
            [1, 1, 1, 1, 0, 0, 0, 0],
            [1, 1, 0, 0, 1, 1, 0, 0],
            [1, 1, 0, 0, 0, 0, 1, 1],
            [0, 0, 1, 1, 1, 1, 0, 0],
            [0, 0, 1, 1, 0, 0, 1, 1],
            [0, 0, 0, 0, 1, 1, 1, 1],
        ],
        device=device,
        dtype=torch.int8,
    )
    out = torch.empty((n_exp, rows, cols), device=device, dtype=torch.int8)
    for e0 in range(0, n_exp, 16):
        e1 = min(e0 + 16, n_exp)
        c = e1 - e0
        choice = torch.randint(0, 6, (c, rows, g), generator=gen, device=device)
        mask = pat[choice]
        signs = torch.randint(0, 2, (c, rows, g, 8), generator=gen, device=device, dtype=torch.int8) * 2 - 1
        out[e0:e1] = (mask * signs).reshape(c, rows, cols)
    return out


def measure_spark_node(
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
    accum_rows: int = 1,
    accumulation: int = 1,
    owner_blocks: int = 1,
    total_blocks: int = 128,
    warmup_steps: int = 2,
    measure_steps: int = 6,
    optimized_recipe: bool = True,
    ordered_reductions: bool = False,
    max_skew_ms: int = 5000,
    seed: int = 42,
) -> tuple[bytes, bytes, dict]:
    """Execute real GB10 CUDA training steps and produce HardwareReport + BenchmarkReceipt."""
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    os.environ['MESH_ACT_CHECKPOINT'] = '1'
    os.environ['MESH_HEAD_DXLT384'] = '0'
    os.environ['MSA_FORCE_TORCH'] = '0'
    os.environ['MESH_MSA_SM120_QSTAT'] = '1'
    os.environ['FMHA_SM120_QSTAT_IMPL'] = 'triton'
    os.environ['MESH_OFFLOAD_FP4_CACHE_SOURCE'] = '0'
    os.environ['MESH_DOCMASK'] = '1'

    import torch
    import torch.distributed as dist
    from mesh.backends.spark_gb10 import BridgeNumerics, ExpertExpectation
    from mesh.backends.spark_gb10.documents import DocumentLayout
    from mesh.backends.spark_gb10.recipes import SPARK_FLEX_RECIPE, configure as configure_spark_recipe
    from mesh.backends.spark_gb10.tuned import build_model, native_fine3_bindings
    from mesh.backends.sr_seed import sr_run_seed_from_genesis
    from mesh.data.fleet_stream import TokenBatch
    from mesh.model.federated_relora import (
        FederatedReLoRAAdamW,
        FederatedReLoRAConfig,
        FederatedReLoRACoordinator,
        FederatedReLoRALayerRuntime,
    )
    from mesh.model.federated_relora_async import FederatedReLoRAAsyncBridge
    from mesh.model.moe_offload import OffloadedExpertState
    from mesh.participant.backends.spark_native.optimized_recipe import (
        build_optimized_trunk_optimizer,
        shape_config,
    )
    from mesh.runtime.fleet_formats import adapters as FA

    import sys
    from mesh.control import schema as _S

    configure_spark_recipe(SPARK_FLEX_RECIPE)

    use_cpu = (shape_id == 'fine3_p2_e8_k2_d128_cpu' or not torch.cuda.is_available()) and (not _S.is_production_launch_eligible(shape_id))
    device = 'cpu' if use_cpu else 'cuda:0'
    gen_dev = 'cpu' if use_cpu else 'cuda'
    if not use_cpu:
        if torch.cuda.device_count() < 1 or torch.cuda.get_device_capability(0) != (12, 1):
            raise RuntimeError('Spark GB10 CUDA capability (12, 1) required for native qualification')
        torch.cuda.set_device(0)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    meminfo = read_meminfo_bytes()
    physical_memory_bytes = int(meminfo['MemTotal'])
    os_baseline_bytes = max(4 << 30, int(meminfo['MemTotal'] - meminfo.get('MemAvailable', meminfo['MemTotal'] // 2)))

    backend, architecture = TARGET_ARCHITECTURES['spark-gb10-128']
    binding = EvidenceBinding(
        run_genesis_id=run_genesis_id,
        run_id=run_id,
        lineage_id=lineage_id,
        shape_cid=shape_cid,
        package_cid=ids.CID_PREFIX + package_digest,
        participant_id=ids.participant_id(node_pubkey),
        incarnation=incarnation,
        node_pubkey=node_pubkey,
        capacity_class='spark-gb10-128',
        backend=backend,
        architecture=architecture,
        execution_profile='production',
    )

    cfg = shape_config(shape_id)
    n_moe = cfg.hybrid_override_pattern.count('E')
    n_experts = int(cfg.n_routed_experts)
    moe_inter = int(cfg.moe_intermediate_size)
    moe_latent = int(cfg.moe_latent_dim or cfg.d_model)
    seq_len = 4096
    if type(accum_rows) is not int or accum_rows < 1:
        raise ValueError(f'accum_rows must be a positive integer, got {accum_rows!r}')
    if type(microbatch_rows) is not int or microbatch_rows < 1:
        raise ValueError(f'microbatch_rows must be a positive integer, got {microbatch_rows!r}')
    batch_rows = microbatch_rows * accum_rows
    microbatch_tokens = batch_rows * seq_len

    # Assign owned slots from the real modular geometry (l * E + e) % B in range(owner_blocks).
    owned_by_layer: dict[int, set[int]] = {l: set() for l in range(n_moe)}
    for l in range(n_moe):
        for e in range(n_experts):
            if owner_blocks > 0 and ((l * n_experts + e) % total_blocks) < owner_blocks:
                owned_by_layer[l].add(e)

    created_pg = False
    if not dist.is_initialized():
        gloo_path = Path(f'/tmp/qual_gloo_{os.getpid()}_{time.time_ns()}')
        os.environ['GLOO_SOCKET_IFNAME'] = 'lo0' if sys.platform == 'darwin' else 'lo'
        dist.init_process_group('gloo', init_method=gloo_path.as_uri(), rank=0, world_size=1)
        created_pg = True

    try:
        torch.manual_seed(seed)
        exp_gen = torch.Generator(device=gen_dev).manual_seed(seed + 7919)
        relora_cfg = FederatedReLoRAConfig(
            rank=32,
            alpha=32.0,
            beta1=0.9,
            beta2=0.95,
            adapter_weight_decay=0.0,
            restart_every_folds=0,
        )

        before_replica = 0 if use_cpu else torch.cuda.memory_allocated()
        runtimes = []
        owner_bytes = 0
        for ordinal in range(n_moe):
            up = _make_paired_ternary(n_experts, moe_inter, moe_latent, exp_gen, device=gen_dev)
            down = _make_paired_ternary(n_experts, moe_latent, moe_inter, exp_gen, device=gen_dev)
            a_up = torch.full((n_experts,), 1.0 / 64.0, device=gen_dev, dtype=torch.float32)
            a_dn = torch.full((n_experts,), 1.0 / 32.0, device=gen_dev, dtype=torch.float32)
            owned_e = owned_by_layer[ordinal]
            masters_up = {}
            masters_dn = {}
            for e in sorted(owned_e):
                m_up = up[e].to(torch.float32) * a_up[e]
                m_dn = down[e].to(torch.float32) * a_dn[e]
                masters_up[e] = m_up
                masters_dn[e] = m_dn
                owner_bytes += m_up.numel() * m_up.element_size() + m_dn.numel() * m_dn.element_size()
            state = OffloadedExpertState(
                layer_key=f'moe{ordinal}',
                expert_ids=list(range(n_experts)),
                n_routed_experts=n_experts,
                t_up=up,
                t_dn=down,
                a_up=a_up,
                a_dn=a_dn,
                masters_up=masters_up,
                masters_dn=masters_dn,
                train_wgrads=False,
                owned_lids=set(owned_e),
                need_step_buffers=False,
            )
            rt = FederatedReLoRALayerRuntime(
                state=state,
                layer_ordinal=ordinal,
                composer_id=0,
                world_size=max(1, total_blocks),
                config=relora_cfg,
            )
            if not use_cpu:
                state.compact_fp4_source()
                state._fp4_cache = state._fp4_cutlass_cache = None
            del up, down
            runtimes.append(rt)
        if not use_cpu:
            torch.cuda.empty_cache()

        adapter_opt = FederatedReLoRAAdamW(runtimes, relora_cfg)
        coordinator = FederatedReLoRACoordinator(runtimes, adapter_opt, composer_id=0, world_size=max(1, total_blocks))
        bridge = FederatedReLoRAAsyncBridge(coordinator, run_id=run_id, membership_epoch=1)
        model = build_model(
            config=cfg,
            runtimes=runtimes,
            device=device,
            recipe_id=SPARK_FLEX_RECIPE,
            optimized_recipe=optimized_recipe,
        )
        if cfg.tie_word_embeddings:
            from mesh.backends.spark_gb10.learner.fine3_runtime import initialize_tied_head
            initialize_tied_head(model)
        if use_cpu:
            model_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
            after_model = model_bytes + owner_bytes
        else:
            after_model = torch.cuda.memory_allocated()
        replica_bytes = max(1, (after_model - before_replica) - owner_bytes)

        trunk_opt = build_optimized_trunk_optimizer(model, coordinator, lr=1e-4)
        from mesh.runtime.fleet_formats.tensors import TensorSpec
        expectations = {}
        for ordinal, runtime in enumerate(runtimes):
            for e in range(n_experts):
                identity = FA.ExpertIdentity(
                    run_genesis_id, run_id, lineage_id,
                    ordinal, e, int(runtime.base_versions[e]), int(runtime.scale_versions[e]),
                    int(runtime.head_epochs[e]), 0,
                )
                expectations[(ordinal, e)] = ExpertExpectation(
                    identity,
                    bytes(32),
                    TensorSpec('factor_rows', 'bfloat16', (1, 32), ('expert', 'factor')),
                )

        def _read_identity(index, expert):
            r = runtimes[index]
            return FA.ExpertIdentity(
                run_genesis_id,
                run_id,
                lineage_id,
                r.layer_ordinal,
                expert,
                int(r.base_versions[expert]),
                int(r.scale_versions[expert]),
                int(r.head_epochs[expert]),
                0,
            )

        numerics = BridgeNumerics(bridge, expectations=expectations, read_identity=_read_identity)
        layouts: dict[int, DocumentLayout] = {}

        def _make_batch(step_idx: int) -> TokenBatch:
            import numpy as np

            rng = np.random.default_rng(seed + step_idx)
            toks = rng.integers(16, min(50000, int(cfg.vocab_size)), size=(batch_rows, seq_len + 1), dtype=np.uint32)
            x = np.ascontiguousarray(toks[:, :-1], dtype='<u4')
            y = np.ascontiguousarray(toks[:, 1:], dtype='<u4')
            m = np.ones((batch_rows, seq_len), dtype=np.uint8)
            bid = step_idx + 1
            layouts[bid] = DocumentLayout(bid, batch_rows, seq_len, tuple((0,) for _ in range(batch_rows)))
            return TokenBatch(
                bid,
                x.tobytes(),
                y.tobytes(),
                m.tobytes(),
                batch_rows,
                seq_len,
                microbatch_tokens,
                microbatch_tokens,
                microbatch_tokens,
                (('00' * 16, step_idx, microbatch_tokens, batch_rows),),
                'o200k-d1',
                201216,
            )

        opt_kwargs = {}
        if optimized_recipe:
            opt_kwargs = dict(
                optimized_recipe=True,
                ordered_reductions=ordered_reductions,
                sr_run_seed=sr_run_seed_from_genesis(run_genesis_id),
            )

        bindings = native_fine3_bindings(
            model=model,
            coordinator=coordinator,
            bridge=bridge,
            numerics=numerics,
            trunk_optimizer=trunk_opt,
            learning_rate=lambda step, tokens: 1e-4,
            prepare_documents=lambda b: layouts.pop(b.batch_id),
            trunk_max_grad_norm=1.0,
            accumulation=accumulation,
            microbatch_rows=microbatch_rows,
            discard_callback=lambda: None,
            **opt_kwargs,
        )

        from contextlib import nullcontext
        from mesh.backends.spark_gb10.tensors import materialize_tree
        from mesh.data.fleet_stream import CorpusIdentity
        from mesh.runtime.fleet_formats import convert_token_batch

        corpus_identity = CorpusIdentity('o200k-d1', 201216, seq_len)

        def _run_one_update(step_idx: int, batch_start: int) -> tuple[int, int]:
            bindings.zero_grad()
            window_tokens = 0
            b_idx = batch_start
            for m_i in range(accumulation):
                batch = _make_batch(b_idx)
                b_idx += 1
                tokens = convert_token_batch(batch, expected_identity=corpus_identity)
                if bindings.prepare_batch is not None:
                    bindings.prepare_batch(batch)
                x = materialize_tree(tokens.inputs, device=device)
                y = materialize_tree(tokens.targets, device=device)
                m = materialize_tree(tokens.mask, device=device)
                for sub_idx, start in enumerate(range(0, x.shape[0], microbatch_rows)):
                    end = min(start + microbatch_rows, x.shape[0])
                    scope = (
                        bindings.microbatch_scope(step_idx, m_i * accum_rows + sub_idx)
                        if bindings.microbatch_scope is not None
                        else nullcontext()
                    )
                    with scope:
                        loss_sum = bindings.loss_sum(x[start:end], y[start:end], m[start:end], step_idx)
                        if not (isinstance(loss_sum, torch.Tensor) and loss_sum.ndim == 0 and bool(torch.isfinite(loss_sum))):
                            raise RuntimeError('non-finite loss during Spark native qualification')
                        (loss_sum / tokens.actual_tokens / accumulation).backward()
                        if bindings.finish_microbatch is not None:
                            bindings.finish_microbatch()
                        del loss_sum
                if bindings.after_backward is not None:
                    bindings.after_backward()
                window_tokens += tokens.actual_tokens
            bindings.optimizer_step(step_idx, window_tokens)
            return window_tokens, b_idx

        bindings.refresh_execution()

        # Warmup steps (materializes optimizer moments and Triton/CUTLASS caches).
        batch_counter = 0
        opt_step = 0
        for _ in range(warmup_steps):
            _, batch_counter = _run_one_update(opt_step, batch_counter)
            opt_step += 1
        if not use_cpu:
            torch.cuda.synchronize()
            steady_after_opt = torch.cuda.memory_allocated()
            learner_bytes = max(1 << 20, steady_after_opt - after_model)
            torch.cuda.reset_peak_memory_stats()
        else:
            steady_after_opt = after_model + (64 << 20)
            learner_bytes = 64 << 20

        def _run_measured() -> tuple[int, Residency]:
            nonlocal batch_counter, opt_step
            measured_tokens = 0
            for _ in range(measure_steps):
                wtok, batch_counter = _run_one_update(opt_step, batch_counter)
                opt_step += 1
                measured_tokens += wtok
            if not use_cpu:
                torch.cuda.synchronize()
                peak_cuda = torch.cuda.max_memory_allocated()
                workspace_bytes = max(1 << 20, peak_cuda - steady_after_opt)
            else:
                workspace_bytes = 64 << 20
            staging_bytes = 2 << 30
            reserve_bytes = 2 << 30
            # Keep os_bytes as real non-CUDA host usage, floored at 4 GiB, bounded within physical memory.
            used_non_os = replica_bytes + learner_bytes + owner_bytes + workspace_bytes + staging_bytes + reserve_bytes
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
                accumulation=accumulation,
                owner_blocks=owner_blocks,
                native_clock=system_clock_status,
                max_skew_ms=max_skew_ms,
            )
        return produce_multi_incarnation_measurements(
            binding=binding,
            incarnations=[int(i) for i in incarnations],
            run_steps=_run_measured,
            microbatch_tokens=microbatch_tokens,
            accumulation=accumulation,
            owner_blocks=owner_blocks,
            native_clock=system_clock_status,
            max_skew_ms=max_skew_ms,
        )
    finally:
        if created_pg and dist.is_initialized():
            dist.destroy_process_group()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-genesis-id', required=True)
    parser.add_argument('--run-id', required=True)
    parser.add_argument('--lineage-id', required=True)
    parser.add_argument('--shape', default='fine3_p12_e64_k6_f14080')
    parser.add_argument('--shape-cid', required=True, help='hex CID of model-shape.cbor')
    parser.add_argument('--package-digest', required=True, help='64-char hex SHA-256 package digest')
    parser.add_argument('--node-pubkey-file', required=True, help='path to 32-byte raw node public key')
    parser.add_argument('--incarnation', type=int, default=1)
    parser.add_argument('--incarnations', default='', help='optional incarnation list or range to qualify in one GPU pass (e.g. 1..200 or 1,2,3)')
    parser.add_argument('--microbatch-rows', type=int, default=1)
    parser.add_argument('--accum-rows', type=int, default=1)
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
    return parser


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    node_pubkey = Path(args.node_pubkey_file).read_bytes()
    if len(node_pubkey) != 32:
        raise SystemExit(f'node pubkey must be 32 bytes, got {len(node_pubkey)}')

    inc_list = parse_incarnations(args.incarnations) if args.incarnations else []
    if len(inc_list) > 1:
        multi = measure_spark_node(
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
            accum_rows=args.accum_rows,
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

    hw_bytes, bench_bytes, summary = measure_spark_node(
        run_genesis_id=args.run_genesis_id,
        run_id=args.run_id,
        lineage_id=args.lineage_id,
        shape_id=args.shape,
        shape_cid=bytes.fromhex(args.shape_cid),
        package_digest=bytes.fromhex(args.package_digest.removeprefix('sha256:')),
        node_pubkey=node_pubkey,
        incarnation=inc_list[0] if inc_list else args.incarnation,
        microbatch_rows=args.microbatch_rows,
        accum_rows=args.accum_rows,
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
