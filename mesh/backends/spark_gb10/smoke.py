"""Allocated-slot full-shape accelerator smoke; synthetic grant-shaped input.

This is an explicit local fixture, never a production participant launcher.
No relays, corpus endpoints, network, owner eligibility or hardware qualification.
"""
import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import time


def plan():
    return dict(shape='fine3_f7168_k10', device='cuda:0', steps=3, rows=16, sequence=4096, microbatch_rows=1, accumulation=16,
        documents=[1024]*4, profile='local-fixture-on-real-device',
        memory_cap_gib=104, host_reserve_gib=8, scratch_cap_gib=80,
        expected_minutes=30, hard_timeout_minutes=40, qualification='UNSEALED')


def fixture_trunk_optimizer(parameters):
    import torch
    # Keep production Torch AdamW dispatch, as well as its FP32 moments.
    return torch.optim.AdamW(parameters, lr=.001)


def timed_stage(name, function):
    def measured(*args, **kwargs):
        started = time.monotonic()
        result = function(*args, **kwargs)
        print(json.dumps(dict(event='fixture_stage', phase=name, seconds=time.monotonic()-started)), flush=True)
        return result
    return measured


@contextmanager
def checkpoint_phase(name):
    """Bound CPU packing work in this single-process fixture, then restore it.

    The launcher's one-thread training setting made full-bank checkpoint
    packing dominate the granted slot. Keep training at that setting while
    allowing eight CPU threads for the unchanged exact checkpoint operations.
    """
    import torch
    previous = torch.get_num_threads()
    threads = min(8, os.cpu_count() or 1)
    started = time.monotonic()
    completed = False
    torch.set_num_threads(threads)
    print(json.dumps(dict(event='checkpoint_start', phase=name, cpu_threads=threads)), flush=True)
    try:
        yield
        completed = True
    finally:
        torch.set_num_threads(previous)
        print(json.dumps(dict(event='checkpoint_end', phase=name, completed=completed,
            seconds=time.monotonic()-started, restored_cpu_threads=previous)), flush=True)


def run(scratch, *, memory_profile=False, updates=3, warmup=0, time_budget=False,
        training_only=False, deadline_seconds=2400, condition='smoke', sustained_updates=0, recipe_id=None,
        memory_cap_gib=104, host_reserve_gib=8, deterministic_on=None):
    import shutil
    import struct
    import torch
    from dataclasses import replace
    from mesh.backends.spark_gb10 import BackendContext, CheckpointAuthority, SparkBackend
    from mesh.backends.spark_gb10 import BridgeNumerics, ExpertExpectation
    from mesh.backends.spark_gb10.backend import capture_initial_checkpoint
    from mesh.backends.spark_gb10.checkpoint import save
    from mesh.backends.spark_gb10.documents import DocumentLayout
    from mesh.backends.spark_gb10.tensors import materialize_tree
    from mesh.backends.spark_gb10.tuned import (build_model, frozen_config, model_specs, native_fine3_bindings)
    from mesh.data.fleet_stream import CorpusIdentity, TokenBatch
    from mesh.model.federated_relora import (FederatedReLoRAConfig, FederatedReLoRALayerRuntime,
        FederatedReLoRAAdamW, FederatedReLoRACoordinator)
    from mesh.model.federated_relora_async import FederatedReLoRAAsyncBridge
    from mesh.model.moe_offload import OffloadedExpertState
    from mesh.runtime.fleet_formats import adapters as F
    from mesh.runtime.fleet_formats.tensors import TensorSpec, pack
    from mesh.wire import ids
    from types import SimpleNamespace
    from .performance_workload import lengths_for_batch
    del capture_initial_checkpoint  # full replica always uses chunked storage

    if os.environ.get('SPARK_SLOT_GRANTED') != '1': raise RuntimeError('coordinator-granted slot required')
    if not (0 < memory_cap_gib <= 104 and host_reserve_gib >= 8):
        raise ValueError('smoke limits may only be tightened')
    if scratch.exists(): raise RuntimeError('smoke scratch must be a new private directory')
    scratch.mkdir(parents=True)
    (scratch/'spark-fixture-owned').write_text('full-shape smoke scratch\n')
    os.environ['MESH_ACT_CHECKPOINT'] = '1'
    os.environ['MESH_HEAD_DXLT384'] = '0'  # no runtime heuristic race in class-exact smoke
    os.environ['MSA_FORCE_TORCH'] = '0'
    os.environ['MESH_MSA_SM120_QSTAT'] = '1'
    os.environ['FMHA_SM120_QSTAT_IMPL'] = 'triton'
    os.environ['MESH_OFFLOAD_FP4_CACHE_SOURCE'] = '0'
    from .recipes import SPARK_DEFAULT_RECIPE, configure
    recipe_id = SPARK_DEFAULT_RECIPE if recipe_id is None else recipe_id
    configure(recipe_id, deterministic_on=deterministic_on)
    torch.cuda.set_device(0)
    if torch.cuda.device_count() != 1 or torch.cuda.get_device_capability(0) != (12, 1):
        raise RuntimeError('one visible GB10 SM121 device required')
    torch.cuda.set_per_process_memory_fraction(memory_cap_gib*2**30/torch.cuda.get_device_properties(0).total_memory)
    torch.cuda.reset_peak_memory_stats()
    import torch.distributed as dist
    os.environ['GLOO_SOCKET_IFNAME'] = 'lo'
    dist.init_process_group('gloo', init_method=(scratch/'gloo').as_uri(), rank=0, world_size=1)
    started = time.monotonic()
    import signal
    active_phase = ['construction']
    def terminated(signum, _frame):
        from .memory import emit
        emit('terminated:'+active_phase[0], synchronize=False, signal=signum)
        raise SystemExit(128+signum)
    signal.signal(signal.SIGTERM, terminated)
    def memory():
        values = {k:int(v.split()[0])*1024 for k,v in (l.split(':',1) for l in Path('/proc/meminfo').read_text().splitlines())
                  if k in ('MemAvailable', 'SwapTotal', 'SwapFree')}
        return values
    initial_swap = memory()['SwapTotal']-memory()['SwapFree']
    from .tools.guard_smoke import swap_growth_limit_mib
    swap_limit_mib = swap_growth_limit_mib()
    def permission():
        m = memory()
        if (m['MemAvailable'] < host_reserve_gib*2**30 or torch.cuda.memory_allocated() > memory_cap_gib*2**30
                or m['SwapTotal']-m['SwapFree'] > initial_swap+swap_limit_mib*2**20
                or time.monotonic()-started > deadline_seconds):
            raise RuntimeError('smoke memory/swap/deadline guard: '+json.dumps(dict(
                **m, allocated_bytes=torch.cuda.memory_allocated(), initial_swap=initial_swap,
                elapsed_seconds=time.monotonic()-started)))
    torch.manual_seed(1047)  # explicitly fixture-owned; never shared genesis
    config = FederatedReLoRAConfig(rank=32, alpha=32.)
    runtimes = []
    for ordinal in range(22):
        permission()
        up = torch.zeros((96, 7168, 2048), device='cuda', dtype=torch.int8)
        down = torch.zeros((96, 2048, 7168), device='cuda', dtype=torch.int8)
        up[:, :, 0::8] = 1; up[:, :, 1::8] = -1
        down[:, :, 2::8] = -1; down[:, :, 3::8] = 1
        state = OffloadedExpertState(layer_key='moe'+str(ordinal), expert_ids=list(range(96)),
            n_routed_experts=96, t_up=up, t_dn=down,
            a_up=torch.full((96,), .125, device='cuda'), a_dn=torch.full((96,), .25, device='cuda'),
            masters_up={}, masters_dn={}, train_wgrads=False, owned_lids=set(), need_step_buffers=False)
        rt = FederatedReLoRALayerRuntime(state=state, layer_ordinal=ordinal, composer_id=100, world_size=108, config=config)
        # Existing main lossless compact source; discard main execution caches
        # because this smoke executes the packaged tuned native kernels.
        state.compact_fp4_source()
        state._fp4_cache = state._fp4_cutlass_cache = None
        del up, down
        runtimes.append(rt)
        print(json.dumps(dict(event='runtime_built', ordinal=ordinal,
            elapsed_seconds=time.monotonic()-started, allocated_bytes=torch.cuda.memory_allocated())), flush=True)
    optimizer = FederatedReLoRAAdamW(runtimes, config)
    coordinator = FederatedReLoRACoordinator(runtimes, optimizer, composer_id=100, world_size=108)
    bridge = FederatedReLoRAAsyncBridge(coordinator, run_id='22'*16, membership_epoch=0)
    model = build_model(config=frozen_config(), runtimes=runtimes, device='cuda:0', recipe_id=recipe_id)
    from .learner.fine3_runtime import initialize_tied_head
    initialize_tied_head(model)
    adapter_ids = {id(p) for r in runtimes for p in r.parameters}
    trunk = fixture_trunk_optimizer([p for p in model.parameters() if id(p) not in adapter_ids])
    context = BackendContext('11'*16, '22'*16, '33'*16,
        ids.sha256(pack(dict(fixture=True, relora=vars(config), trunk='torch.AdamW', learning_rate=.001,
                             trunk_clip=1., shape='fine3_f7168_k10'))), execution_profile='cuda', execution_recipe_id=recipe_id)
    expectations = {}
    for index, runtime in enumerate(runtimes):
        for expert in range(96):
            permission()
            state = bridge.read_authoritative_state(runtime_index=index, expert_id=expert, force_checksum=True)
            identity = F.ExpertIdentity(context.run_genesis_id, context.run_id, context.lineage_id,
                index, expert, state.base_version, state.scale_version, int(runtime.head_epochs[expert]), 0)
            factors = runtime.pack_factor_rows([expert])
            expectations[index, expert] = ExpertExpectation(identity, state.checksum,
                TensorSpec('factor_rows', str(factors.dtype).removeprefix('torch.'), tuple(factors.shape), ('expert', 'factor')))
    def read_identity(i, e):
        runtime = coordinator.runtimes[i]
        return F.ExpertIdentity(context.run_genesis_id, context.run_id, context.lineage_id,
            runtime.layer_ordinal, e, int(runtime.base_versions[e]), int(runtime.scale_versions[e]),
            int(runtime.head_epochs[e]), 0)
    numerics = BridgeNumerics(bridge, expectations=expectations, read_identity=read_identity)
    def discard_bindings():
        nonlocal model, coordinator, bridge, numerics, trunk
        model = coordinator = bridge = numerics = trunk = None
        runtimes.clear()
    bindings = native_fine3_bindings(model=model, coordinator=coordinator, bridge=bridge,
        numerics=numerics, trunk_optimizer=trunk, learning_rate=lambda *_: .001, trunk_max_grad_norm=1.,
        prepare_documents=lambda batch: DocumentLayout.from_lengths(batch, lengths_for_batch(batch.batch_id, condition)),
        discard_callback=discard_bindings)
    numerics.verify_initialization = timed_stage('verify_initialization', numerics.verify_initialization)
    bindings = replace(bindings, refresh_execution=timed_stage('refresh_native', bindings.refresh_execution))
    bindings = replace(bindings, refresh_synced=timed_stage('refresh_synced', bindings.refresh_synced))
    budget = None
    if time_budget:
        from .timing import UpdateBudget
        budget = UpdateBudget()
        bindings = budget.bindings(bindings)
        trunk.step = budget.wrap('optimizer_trunk', trunk.step)
        coordinator.optimizer.step = budget.wrap('optimizer_adapter', coordinator.optimizer.step)
    specs = model_specs(model)
    torch.cuda.synchronize()
    print(json.dumps(dict(event='model_built', seconds=time.monotonic()-started,
        trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
        peak_bytes=torch.cuda.max_memory_allocated())), flush=True)
    if memory_profile:
        from .memory import ActivationCensus, census, emit
        from .tuned import refresh_native
        emit('constructed', components=census(model, coordinator, trunk))
        refresh_native(model)
        emit('native_ready', components=census(model, coordinator, trunk))
        x = torch.arange(65536, device='cuda').remainder(32).reshape(16, 4096)
        y = x.roll(-1, 1)
        from contextlib import nullcontext
        from .performance_workload import balanced_routing
        routing = balanced_routing(model) if condition == 'e' else nullcontext()
        with routing:
            for update in range(updates):
                mask = torch.ones_like(x, dtype=torch.bool)
                for row, lengths in enumerate(lengths_for_batch(update+1, condition)):
                    offset = 0
                    for length in lengths:
                        offset += length
                        mask[row, offset-1] = False
                actual_tokens = int(mask.sum())
                batch = SimpleNamespace(batch_id=update+1, rows=16, seq_len=4096,
                                        mask=bytes(mask.cpu().reshape(-1).tolist()))
                bindings.zero_grad()
                bindings.prepare_batch(batch)
                emit('profile_update_start:'+str(update+1), components=census(model, coordinator, trunk))
                for micro in range(16):
                    active_phase[0] = f'profile_update:{update+1}:micro:{micro+1}:forward'
                    activation = ActivationCensus(model) if update == 1 and micro == 0 else None
                    hooks = (torch.autograd.graph.saved_tensors_hooks(activation.pack, activation.unpack)
                             if activation else nullcontext())
                    emit(active_phase[0])
                    try:
                        with hooks:
                            loss = bindings.loss_sum(x[micro:micro+1], y[micro:micro+1], mask[micro:micro+1], update)
                            emit(active_phase[0]+':done', retained=activation.summary() if activation else {})
                            if not bool(torch.isfinite(loss)): raise RuntimeError('nonfinite diagnostic loss')
                            permission()
                            active_phase[0] = f'profile_update:{update+1}:micro:{micro+1}:backward'
                            (loss/actual_tokens).backward()
                            bindings.finish_microbatch()
                            del loss
                    finally:
                        if activation: activation.close()
                    emit(active_phase[0]+':done')
                    permission()
                active_phase[0] = 'profile_optimizer:'+str(update+1)
                bindings.optimizer_step(update, actual_tokens)
                emit(active_phase[0]+':done', components=census(model, coordinator, trunk))
        print(json.dumps(dict(event='PROFILE_COMPLETE', updates=updates, condition=condition,
                              input_tokens_per_update=65536, last_productive_tokens=actual_tokens)), flush=True)
        dist.destroy_process_group()
        return
    from .memory import census, emit
    emit('constructed', components=census(model, coordinator, trunk))
    # The fixture's digest is explicit test authority, never production genesis.
    active_phase[0] = 'initial_save'
    with checkpoint_phase('initial_save'):
        initial = save(bindings, context=context, directory=scratch/'initial')
    class GrantShapedStream:
        def __init__(self):
            self._progress = {}; self.client = SimpleNamespace(state=dict(pending=[])); self.sequence = 0
        def pull(self):
            self.sequence += 1
            x = [i%32 for i in range(4096)]*16
            y = x[1:]+[0]
            mask = bytearray([1]*len(x))
            for row, lengths in enumerate(lengths_for_batch(self.sequence, condition)):
                offset = row*4096
                for length in lengths:
                    offset += length
                    mask[offset-1] = 0; y[offset-1] = 0
            return TokenBatch(self.sequence, struct.pack('<65536I', *x), struct.pack('<65536I', *y),
                bytes(mask), 16, 4096, 65536, sum(mask), 65536,
                (('44'*16, self.sequence-1, 65536, 16),), 'o200k-d1', 201216)
        def note_trained(self, batch): pass
        def stop(self, fence_id, *, reason): return dict(reason=reason)
        def retry_completions(self): return []
    stream = GrantShapedStream()
    active_phase[0] = 'initial_restore'
    with checkpoint_phase('initial_restore'):
        backend = SparkBackend.from_checkpoint(bindings, initial, authority=CheckpointAuthority(initial.digest, context, specs),
            stream=stream, identity=CorpusIdentity.production(), permission=permission)
    shutil.rmtree(scratch/'initial')
    import gc, ctypes
    gc.collect()
    ctypes.CDLL(None).malloc_trim(0)
    torch.cuda.empty_cache()
    emit('restored_native_ready', components=census(model, coordinator, trunk))
    torch.cuda.synchronize()
    from contextlib import nullcontext
    from .performance_workload import balanced_routing
    def train(count, discard, *, score):
        import statistics
        before = backend.progress()
        step_seconds, productive = [], []
        boundaries = [time.monotonic()]
        routing = balanced_routing(model) if condition == 'e' else nullcontext()
        with routing:
            for step in range(count+discard):
                step_started = time.monotonic()
                permission()
                if not score:
                    emit('before_step:'+str(step+1), components=census(model, coordinator, trunk))
                active_phase[0] = 'step:'+str(step+1)
                result = backend.step()
                expected_tokens = 65536-sum(len(row) for row in lengths_for_batch(backend.stream.sequence, condition))
                if not result.optimizer_applied or result.actual_tokens != expected_tokens: raise RuntimeError('productive step differs')
                torch.cuda.synchronize()
                step_seconds.append(time.monotonic()-step_started)
                productive.append(result.actual_tokens)
                if not score:
                    emit('after_step:'+str(step+1), components=census(model, coordinator, trunk))
                print(json.dumps(dict(event='step', condition=condition, step=step+1, seconds=step_seconds[-1],
                    warmup=step < discard, tokens=result.actual_tokens, peak_bytes=torch.cuda.max_memory_allocated(),
                    budget=budget.result(step_seconds[-1]) if budget and budget.enabled else None)), flush=True)
                boundaries.append(time.monotonic())
        if score:
            measured, measured_tokens = step_seconds[discard:], productive[discard:]
            print(json.dumps(dict(event='THROUGHPUT_PASS', measured_updates=len(measured), warmup=discard,
                condition=condition, productive_tokens_per_update=measured_tokens,
                median_tokens_per_second=statistics.median(t/s for t, s in zip(measured_tokens, measured)),
                last10_tokens_per_second=sum(measured_tokens[-10:])/(boundaries[-1]-boundaries[-min(10, count)-1]),
                aggregate_tokens_per_second=sum(measured_tokens)/(boundaries[-1]-boundaries[discard]),
                step_seconds=step_seconds, peak_memory_bytes=torch.cuda.max_memory_allocated())), flush=True)
        return before, backend.progress(), step_seconds
    before, after, step_seconds = train(updates, warmup, score=training_only)
    if training_only:
        dist.destroy_process_group()
        return
    active_phase[0] = 'capture_install'
    capture_started = time.monotonic()
    expert = int(torch.argmax(runtimes[0].step_assignment_counts))
    bindings.zero_grad()
    expected = expectations[0, expert]
    capture = backend.capture(runtime_index=0, expert_id=expert, source_step=3, expected=expected)
    # Exact local contribution tensor reinstall (canonical original axes).
    rt = runtimes[0]
    parts = rt.unpack_factor_rows(materialize_tree(capture.factors, device='cuda:0'))
    with torch.no_grad():
        for parameter, part in zip(rt.parameters, parts, strict=True):
            parameter[expert].copy_(part[0])
    if not torch.equal(rt.pack_factor_rows([expert]), materialize_tree(capture.factors, device='cuda:0')):
        raise RuntimeError('contribution factor reinstall readback differs')
    # Exercise the real receiver-prepared canonical base install as well.
    from mesh.runtime.async_expert_state import PreparedExpertState
    previous = bridge.read_authoritative_state(runtime_index=0, expert_id=expert, force_checksum=True)
    artifact = bridge.create_artifact(previous, new_codes=previous.codes, new_alphas=previous.alphas,
        new_carry=previous.carry, new_version=previous.base_version+1, new_scale_version=previous.scale_version,
        contribution_sequences=torch.full((108,), -1, dtype=torch.int64), source_step=3, activation_step=3,
        update_id='local-fixture-roundtrip')
    prepared = PreparedExpertState(artifact, bridge.prepare_artifact(artifact))
    accepted = replace(expected, identity=replace(expected.identity, base_version=previous.base_version+1),
                       checksum=artifact.manifest.new_checksum)
    expectations[0, expert] = accepted
    try: backend.install_synced(prepared, runtime_index=0, expert_id=expert, expected=accepted)
    finally: prepared.release()
    print(json.dumps(dict(event='capture_install_PASS', runtime_index=0, expert_id=expert,
        factor_readback_exact=True, canonical_base_install=True, seconds=time.monotonic()-capture_started)), flush=True)
    checkpoint_started = time.monotonic()
    active_phase[0] = 'trained_save'
    with checkpoint_phase('trained_save'):
        bundle = backend.checkpoint_to(scratch/'trained')
    with torch.no_grad(): model.embed.weight[0, 0].add_(1.)
    active_phase[0] = 'trained_restore'
    with checkpoint_phase('trained_restore'):
        resumed = SparkBackend.from_checkpoint(bindings, bundle, authority=CheckpointAuthority(bundle.digest, context, specs),
            stream=GrantShapedStream(), identity=CorpusIdentity.production(), permission=permission)
    if resumed.progress().tokens != (updates+warmup)*16*4092: raise RuntimeError('restored productive progress differs')
    print(json.dumps(dict(event='checkpoint_restore_PASS', seconds=time.monotonic()-checkpoint_started,
        checkpoint_root=bundle.digest.hex(), productive_tokens=resumed.progress().tokens)), flush=True)
    print(json.dumps(dict(event='PASS', profile='local-fixture-on-real-device', steps=updates+warmup,
        productive_tokens=after.tokens-before.tokens,
        step_seconds=step_seconds,
        tokens_per_second=(after.tokens-before.tokens)*1e9/(after.elapsed_ns-before.elapsed_ns),
        peak_memory_bytes=torch.cuda.max_memory_allocated(), checkpoint_root=bundle.digest.hex(),
        contribution_sha256=ids.sha256(capture.payload).hex(), qualification='UNSEALED')), flush=True)
    if sustained_updates:
        # Continue the independently restored trained state. Both mixed-layout
        # warmups are discarded, and event instrumentation is disabled before
        # scoring. This also exercises updates after the trained exact cut.
        condition, backend = 'e', resumed
        if budget is not None:
            budget.enabled = False
            budget.events, budget.host = [], {}
        shutil.rmtree(scratch/'trained')
        gc.collect()
        ctypes.CDLL(None).malloc_trim(0)
        torch.cuda.empty_cache()
        train(sustained_updates, 2, score=True)
        if budget is not None:
            budget.enabled = True
            train(2, 0, score=False)
            print(json.dumps(dict(event='DIAGNOSTIC_COMPLETE', condition='e', updates=2)), flush=True)
    dist.destroy_process_group()


def main():
    from .recipes import add_determinism_arguments
    parser = argparse.ArgumentParser()
    parser.add_argument('--plan', action='store_true')
    parser.add_argument('--memory-profile', action='store_true')
    parser.add_argument('--updates', type=int, default=3)
    parser.add_argument('--warmup', type=int, default=0)
    parser.add_argument('--time-budget', action='store_true')
    parser.add_argument('--training-only', action='store_true')
    parser.add_argument('--deadline-seconds', type=int, default=2400)
    parser.add_argument('--condition', choices=('smoke', 'e'), default='smoke')
    parser.add_argument('--sustained-updates', type=int, default=0)
    parser.add_argument('--scratch', type=Path)
    parser.add_argument('--recipe-id')
    add_determinism_arguments(parser)
    args = parser.parse_args()
    if args.plan: print(json.dumps(plan(), sort_keys=True)); return
    if args.scratch is None: parser.error('--scratch required')
    if args.updates < 1 or args.warmup < 0 or args.deadline_seconds < 1:
        parser.error('positive updates/deadline and nonnegative warmup required')
    if args.condition == 'e' and not args.training_only:
        parser.error('condition e is an opt-in training-only workload; full lifecycle uses the smoke fixture')
    if args.sustained_updates < 0 or (args.sustained_updates and args.training_only):
        parser.error('--sustained-updates continues a complete lifecycle smoke')
    run(args.scratch.resolve(), memory_profile=args.memory_profile, updates=args.updates,
        warmup=args.warmup, time_budget=args.time_budget, training_only=args.training_only,
        deadline_seconds=args.deadline_seconds, condition=args.condition, sustained_updates=args.sustained_updates,
        recipe_id=args.recipe_id, deterministic_on=args.sp9_deterministic_on)

if __name__ == '__main__': main()
