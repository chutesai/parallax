"""SW05 installed full-shape train/restore qualification; explicit GPU work."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import struct
import sys
import time

from mesh.runtime.fleet_formats.tensors import pack, require
from . import frozen
from .checkpoint import root
from .package import package_manifest
from .admission import for_class


def plan(capacity_class='m5max-128'):
    return dict(command='python -m mesh.participant.backends.mlx_native.full_smoke', shape=frozen.SHAPE,
                sequence=4096, full_context_tokens=4096, steps=3, policy=for_class(capacity_class).as_dict(),
                packed_bank_bytes=22*96*2*7168*2048//4, checkpoint_chunk_mib=4,
                scratch_cap_gib=5, data='synthetic-grant-shaped-no-production-authority',
                initialization='explicit-synthetic-smoke-only',
                checkpoint='ordered-stream-to-staged-device-receiver-no-full-disk-copy',
                package_source_sha256=hashlib.sha256(pack(package_manifest())).hexdigest(),
                qualification='UNMEASURED')


def _smoke_recipe(specs):
    # Explicit exercise of main algorithms, not an assertion that this is a
    # sealed production recipe. Production rates/layout must come from main's
    # authoritative recipe export requested as MP2-RECIPE-EXPORT.
    partition = frozen.optimizer_partition(specs, scope='hidden', head_group_size=1)
    groups = {}
    for n, (family, units) in partition.items():
        groups[n] = dict(algorithm={'muon': 'scaled_muon', 'adapter': 'adapter_adamw', 'adamw': 'adamw'}[family],
            lr=3.75e-5, weight_decay=0. if family == 'adapter' else .01,
            beta1=.9, beta2=.95 if family == 'adapter' else .999, eps=1e-8,
            momentum=.95, nesterov=True, ns_steps=5, units=units,
            moment_dtype='int8' if family == 'muon' else 'fp32', block_size=2048)
    return dict(version='main-mlx-v1', groups=groups, clip_norm=1., router_ema=.9,
                schedule='explicit-per-step', sync=b'explicit-smoke-no-fleet-sync')


def grant_batch(step):
    """Device-free exact grant-shaped batch used by the native command."""
    from mesh.data.fleet_stream import TokenBatch
    from .batches import DocumentBatch
    require(type(step) is int and 0 <= step < 3, 'smoke has exactly three batches')
    inputs = [(j+step*4096) % 201216 for j in range(4096)]
    mask = bytearray([1]*4096)
    for end in (512, 1537, 4095):
        mask[end] = 0
    b = TokenBatch(step+1, struct.pack('<4096I', *inputs),
        struct.pack('<4096I', *((j+1)%201216 for j in inputs)), bytes(mask), 1, 4096, 4096,
        sum(mask), 4096, (('aa'*16, step, 4096, 1),), 'o200k-d1', 201216)
    # Exercise the full 4096-token context as well as packed document boundaries.
    return DocumentBatch(b, ((4096,),) if step == 0 else ((513, 1025, 2558),))


def build_smoke(*, boundary):
    """Explicit synthetic full geometry. Never used for production initialization."""
    import mlx.core as mx
    from .optimizer import MainOptimizer
    from .research_loader import load_research
    from .session import ResidentSession, projection
    from mesh.runtime.fleet_formats.adapters import COMPONENTS
    model = load_research('hybrid').AppleHybrid.__new__(load_research('hybrid').AppleHybrid)
    model.c, model.pattern = frozen.config(), frozen.PATTERN
    model.params, model.beta, model.experts = {}, {}, {}
    mx.random.seed(51)
    specs = frozen.parameter_specs()
    for n, spec in specs.items():
        boundary('build:' + n)
        if 'norm.weight' in n:
            a = mx.ones(spec.shape, mx.float32)
        elif n.endswith('dt_bias'):
            a = mx.full(spec.shape, -3., mx.float32)
        elif n.endswith('A_log'):
            a = mx.zeros(spec.shape, mx.float32)
        elif n.endswith('.bias'):
            a = mx.zeros(spec.shape, mx.float32)
        else:
            a = mx.random.normal(spec.shape, dtype=mx.float32) * (.001 if n.endswith('_B') else .02)
        model.params[n] = a
        mx.eval(a)
    # pair8 groups [1,-1,0,0,1,1,0,0], affine codes = logical+1.
    word = sum((v+1) << (2*j) for j, v in enumerate([1,-1,0,0,1,1,0,0]*2))
    ternary = load_research('ternary')
    before_banks = mx.get_active_memory()
    for i, kind in enumerate(frozen.PATTERN):
        if kind != 'E':
            continue
        boundary('bank:' + str(i))
        model.experts[i] = ternary.AppleExpertLayer(
            projection(mx.contiguous(mx.full((96, 7168, 128), word, mx.uint32)), 1/32, retain_transpose=True),
            projection(mx.contiguous(mx.full((96, 2048, 448), word, mx.uint32)), 1/64, retain_transpose=False), {}, metal_routing=True)
        model.beta[i] = mx.zeros((96,), mx.float32)
    mx.eval(model.beta)
    # A broadcast scalar has the right logical shape but cannot qualify full
    # physical residency. Both packed banks and the selected up transposes must
    # consume their complete device storage before training starts.
    bank_bytes = 22*96*2*7168*2048//4
    transpose_bytes = bank_bytes//2
    resident_arrays = [array for layer in model.experts.values()
                       for array in (layer.up.words, layer.dn.words, layer.up.transpose_words)]
    mx.eval(resident_arrays)
    require(len(model.experts) == 22 and sum(a.nbytes for a in resident_arrays) == bank_bytes+transpose_bytes,
            'full packed-bank/transpose inventory differs')
    resident_delta = mx.get_active_memory()-before_banks
    require(resident_delta >= bank_bytes+transpose_bytes, 'full physical packed-bank residency missing')
    print(json.dumps(dict(event='resident-banks', packed_bytes=bank_bytes, transpose_bytes=transpose_bytes,
                         active_memory_delta_bytes=resident_delta)), flush=True)
    recipe = _smoke_recipe(specs)
    optimizer = MainOptimizer(recipe, specs, xp=mx)
    boundary('build:optimizer')
    state = optimizer.fresh(model.params)
    mx.eval(state)
    boundary('build:optimizer-ready')
    # Pin real base-content checksums/versions even in this synthetic smoke.
    import torch
    from mesh.runtime.federated_relora_state import federated_expert_state_checksum
    from mesh.runtime.fleet_formats.tensors import TensorBytes
    from mesh.runtime.fleet_formats.adapters import ExpertIdentity
    codes = bytes([1, 255, 0, 0, 1, 1, 0, 0]) * (2*7168*2048//8)
    scales = TensorBytes('float32', (2,), struct.pack('<2f', 1/32, 1/64))
    carry = TensorBytes('float32', (0,), b'')
    checksum = federated_expert_state_checksum(torch.frombuffer(bytearray(codes), dtype=torch.int8),
        torch.frombuffer(bytearray(scales.data), dtype=torch.float32), torch.empty(0), scale_version=0)
    del codes
    metadata = {(i, e): (ExpertIdentity('11'*16, '22'*16, '33'*16, i, e, 0, 0, 0, 0).__dict__, checksum, scales, carry)
                for i in model.experts for e in range(96)}
    warm = {n: {} for n in COMPONENTS}
    warm.update(outer_momentum={}, fold_cadence={'steps': 0}, restart_book={'rng_context': b'explicit-smoke-seed-51'},
                evidence_watermarks={'sealed': 0, 'productive': 0}, consumed_sequences={},
                publication_lineage={'kind': 'synthetic-smoke-only'})
    from .rng import capture as capture_rng
    warm['restart_book']['rng'] = capture_rng(mx.random.state)
    # Construct the exact local reference layout expected by ResidentSession.
    warm['fp32_masters'] = {n: 'param/'+n for n in specs}
    warm['adapter_weights'] = {n: 'param/'+n for n in specs if '.experts.' in n}
    warm['optimizer_moments'] = {n: {k: tuple(f'optim/{n}/{k}/{i}' for i in range(len(v)))
                                         if type(v) is tuple else f'optim/{n}/{k}'
                                       for k, v in s.items() if k != 'step'} for n, s in state.items()}
    warm['optimizer_steps'] = {n: 'optim/'+n+'/step' for n in state}
    warm['adapter_optimizer'] = {n: warm['optimizer_moments'][n] for n in specs if '.experts.' in n}
    warm['router_balancing'] = {i: 'router/'+str(i) for i in model.beta}
    return ResidentSession(model=model, authority=b'explicit-full-shape-smoke-not-production', recipe=recipe,
                           optimizer_state=state, expert_metadata=metadata, warm=warm)


def installed_origins(prefix, receipt):
    """Validate the actual CPU-safe import search before importing device code."""
    require(Path(sys.prefix).resolve() == prefix and os.environ.get('PYTHONNOUSERSITE') == '1',
            'installed isolated Python prefix required')
    require(not any(key.startswith('DYLD_') for key in os.environ) and 'MLX_METAL_PATH' not in os.environ,
            'external native-library/Metal search override refused')
    require(all((Path(path) if path else Path.cwd()).resolve().is_relative_to(prefix) for path in sys.path),
            'external Python import path refused; use -P')
    import importlib.util
    origins = {}
    names = ('mlx.core', 'numpy', 'torch', *(filename.split('.')[0] for filename in receipt['outputs']))
    for name in names:
        spec = importlib.util.find_spec(name)
        require(spec is not None and spec.origin is not None, 'installed dependency origin missing: '+name)
        origin = Path(spec.origin).resolve()
        require(origin.is_relative_to(prefix), 'external dependency origin refused: '+name)
        if name.startswith('_'):
            require(origin.parent == prefix/'src' and origin.name in receipt['outputs'],
                    'native module origin differs: '+name)
        origins[name] = origin
    return origins


def execute(*, prefix, expected_package, capacity_class='m5max-128'):
    require(os.environ.get('MLX_FULL_SMOKE_SLOT') == 'coordinator-granted', 'exact coordinator slot required')
    require(os.getloadavg()[0] < 12, 'load wait required')
    policy = for_class(capacity_class)
    prefix = Path(prefix).resolve()
    # Verify actual installed bytes before any device import. This intentionally
    # cannot qualify execution directly from a checkout or build prefix.
    from ops.build.participant_macos import verify_prefix
    require(Path(__file__).resolve().is_relative_to(prefix / 'src'), 'installed smoke required')
    require(sys.version_info[:3] == (3, 14, 0) and
            Path(sys.executable).resolve() == prefix / 'bin/python3', 'installed CPython 3.14.0 required')
    require(Path(os.__file__).resolve().is_relative_to(prefix / 'lib'), 'installed standard library required')
    require(hashlib.sha256((prefix / 'package-manifest.cbor').read_bytes()).hexdigest() == expected_package,
            'installed package pin differs')
    installed = verify_prefix(prefix)
    require(installed['class_id'] == capacity_class and installed['image_class'] == 'prod',
            'installed production class differs')
    receipt = json.loads((prefix / 'native-build.json').read_text())
    require(receipt['qualification'] == 'cpu-native' and set(receipt.get('runtime_assets', {})) == {'mlx.metallib'},
            'bundled native Metal receipt required')
    origins = installed_origins(prefix, receipt)
    from .resources import SmokeResources
    with SmokeResources(policy) as resources:
        result = _execute_native(prefix, expected_package, receipt, origins, resources)
        resources.sample_now()
        resources.guard('complete')
        result.update(min_available_bytes=resources.minimum_available, swap_growth_bytes=resources.swap_growth,
                      allocation_budget_bytes=resources.budget, device_peak_used_bytes=resources.peak_used)
    resources.guard('closed')
    print(json.dumps(result), flush=True)


def _execute_native(prefix, expected_package, receipt, origins, resources):
    from .native import preflight_environment
    preflight_environment()
    import mlx.core as mx
    import resource
    import subprocess
    import importlib
    for name, origin in origins.items():
        module = importlib.import_module(name)
        require(Path(module.__file__).resolve() == origin, 'loaded dependency origin differs: '+name)
    resources.attach_device(mx)
    policy, guard = resources.policy, resources.guard
    from mesh.data.fleet_stream import CorpusIdentity
    from . import codec
    from mesh.runtime.async_expert_state import ExpertStateKey
    # psutil is deliberately unnecessary. sysctl/vm_stat query host accounting,
    # never another process or a production endpoint.
    total = int(subprocess.check_output(['sysctl', '-n', 'hw.memsize'], text=True))
    require(total >= 128_000_000_000, 'M5 Max 128GB host required')
    require('Apple M5 Max' in mx.device_info().get('device_name', ''), 'requested M5 Max host required')
    print(json.dumps(dict(event='admission', policy=policy.as_dict(), available_bytes=resources.admission_available,
                         initial_swap_bytes=resources.initial_swap, allocation_budget_bytes=resources.budget,
                         package_sha256=expected_package)), flush=True)
    # Force the historical failing eval_gpu entry with the build prefix absent.
    # No alternate implementation or component result substitutes for the full
    # three updates below.
    import _nax_direct_nn
    asset = Path(_nax_direct_nn.metallib_path()).resolve()
    require(asset == prefix / 'src/mlx.metallib', 'native Metal asset did not relocate')
    require(hashlib.sha256(asset.read_bytes()).hexdigest() == receipt['runtime_assets']['mlx.metallib']['sha256'],
            'native Metal asset differs from build receipt')
    # Match the production 64-row bucket and DirectNN's explicit contiguous
    # operand contract, including uniform planes that otherwise can broadcast.
    x = mx.contiguous(mx.ones((1, 64, 64), mx.bfloat16))
    words = mx.contiguous(mx.full((1, 64, 4), 0xAAAAAAAA, mx.uint32))
    scales = mx.contiguous(mx.ones((1, 64, 1), mx.bfloat16))
    biases = mx.contiguous(mx.zeros_like(scales))
    mx.eval(x, words, scales, biases)
    result = _nax_direct_nn.apply(x, words, scales, biases, stream=mx.default_stream(mx.gpu))
    mx.eval(result)
    require(bool(mx.all(result == 128)), 'relocated DirectNN real eval differs')
    del result, x, words, scales, biases
    print(json.dumps(dict(event='relocated-metallib-eval', asset_sha256=hashlib.sha256(asset.read_bytes()).hexdigest(),
                         passed=True)), flush=True)
    session = build_smoke(boundary=guard)
    rates = {n: g['lr'] for n, g in session.recipe['groups'].items()}
    rows = []
    for step in range(3):
        document = grant_batch(step)
        b = document.tokens
        stamp = time.monotonic()
        from .native import from_device
        sentinel_spec = session.specs['final_norm.weight']
        before = from_device(session.model.params['final_norm.weight'], sentinel_spec)
        result = session.step(document, identity=CorpusIdentity.production(), rates=rates, boundary=guard)
        mx.synchronize()
        require(result['optimizer_committed'] is True and result['steps'] == step+1 and
                result['actual_tokens'] == b.actual_tokens and math.isfinite(result['loss']),
                'full-shape actual optimizer update missing')
        require(from_device(session.model.params['final_norm.weight'], sentinel_spec) != before,
                'optimizer update did not change parameter bytes')
        require(int(session.optimizer_state['final_norm.weight']['step'].item()) == step+1,
                'native optimizer counter did not advance')
        result['seconds'] = time.monotonic()-stamp
        result['tok_s'] = b.actual_tokens/result['seconds']
        rows.append(result)
        print(json.dumps(dict(event='train-step', **result)), flush=True)
    layer = min(session.model.experts)
    captured = session.capture_expert(layer, 0)
    factors = captured.factors
    encoded = codec.encode(factors, codec='bf16', metadata=dict(run_id='smoke', membership_epoch=0,
        key=ExpertStateKey(layer, 0), composer_id=0, base_version=0, snapshot_sequence=1, source_step=3,
        assignment_count=1, total_assignment_count=1, source_wall_ms=0))
    decoded = codec.decode(encoded.artifact)
    # Install the sent decoder's BF16 factors widened exactly to FP32. Main
    # FHE explicitly transmits BF16 even when local masters are FP32.
    import torch
    decoded = {n: type(t)('float32', t.shape, torch.frombuffer(bytearray(t.data), dtype=torch.bfloat16).float().numpy().tobytes())
               for n, t in decoded.items()}
    session.install_factors(layer, 0, decoded)
    require(session.capture_factors(layer, 0) == decoded, 'capture/contribution/install differs')
    def records():
        for record in session.checkpoint_records():
            guard('checkpoint')
            yield record
    digest = root(records())
    before_counters = dict(session.counters)
    norm_spec = session.specs['final_norm.weight']
    saved_norm = from_device(session.model.params['final_norm.weight'], norm_spec)
    saved_moment = from_device(session.optimizer_state['final_norm.weight']['m'], norm_spec)
    # Start the bounded source stream before damaging the receiver. Its header
    # and array references pin the original accepted bytes without a disk/full
    # host copy. A no-op restore cannot pass this test.
    source = records()
    header = next(source)
    try:
        session.model.params['final_norm.weight'] = session.model.params['final_norm.weight'] + 1
        session.optimizer_state['final_norm.weight']['m'] = session.optimizer_state['final_norm.weight']['m'] + 1
        session.counters['productive_tokens'] += 1
        mx.eval(session.model.params['final_norm.weight'], session.optimizer_state['final_norm.weight']['m'])
        require(from_device(session.model.params['final_norm.weight'], norm_spec) != saved_norm and
                from_device(session.optimizer_state['final_norm.weight']['m'], norm_spec) != saved_moment,
                'restore receiver perturbation was not evaluated')
        from itertools import chain
        require(session.restore_records(chain((header,), source), expected_root=digest) == digest,
                'checkpoint restore differs')
    finally:
        source.close()
    require(from_device(session.model.params['final_norm.weight'], norm_spec) == saved_norm and
            from_device(session.optimizer_state['final_norm.weight']['m'], norm_spec) == saved_moment,
            'full restore did not repair receiver parameter/optimizer bytes')
    require(root(records()) == digest, 'complete restored checkpoint readback differs')
    require(session.counters == before_counters and session.counters['steps'] == 3 and
            session.counters['productive_tokens'] == 12279, 'restored productive counters differ')
    elapsed = sum(r['seconds'] for r in rows)
    return dict(event='full-shape-smoke', shape=frozen.SHAPE, steps=3,
        actual_tokens=session.counters['productive_tokens'], tok_s=session.counters['productive_tokens']/elapsed,
        mlx_peak_bytes=mx.get_peak_memory(), rss_peak_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        checkpoint_sha256=digest.hex(), qualification='FULL_SHAPE_SMOKE', authority='synthetic-smoke-only',
        restored_modified_receiver=True,
        policy=policy.as_dict(), admission_available_bytes=resources.admission_available,
        package_sha256=expected_package, native_source_sha256=receipt['source'],
        recipe_sha256=hashlib.sha256(pack(session.recipe)).hexdigest(),
        owner_eligible=False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--plan-only', action='store_true')
    parser.add_argument('--prefix', type=Path)
    parser.add_argument('--expected-package-sha256')
    parser.add_argument('--capacity-class', default='m5max-128')
    args = parser.parse_args()
    if args.execute:
        require(not args.plan_only, 'choose one smoke mode')
        require(args.prefix is not None and args.expected_package_sha256 is not None, 'installed package pin required')
        execute(prefix=args.prefix, expected_package=args.expected_package_sha256, capacity_class=args.capacity_class)
    else:
        print(json.dumps(plan(args.capacity_class)))


if __name__ == '__main__':
    main()
