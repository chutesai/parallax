"""Bounded selected-B Metal component smoke, only after an exact slot grant.

This never allocates the frozen full model or measures its fit/quality/scale.
Production ResidentSession/participant execution remains a separate mount and
hardware acceptance obligation. Ordinary CPU calls only inspect plan().
"""
import argparse
import hashlib
import json
import os
import time

from mesh.runtime.fleet_formats.tensors import TensorBytes, TensorSpec, pack, require
from .package import package_manifest


def plan():
    return dict(status='INCOMPLETE', scope='selected-B component smoke',
        command='bash tests/dyn/fin_mlx/run_smoke.sh',
        package_source_sha256=hashlib.sha256(pack(package_manifest())).hexdigest(),
        max_seconds=120, termination_grace_seconds=5, max_metal_bytes=1 << 30,
        max_scratch_bytes=64 << 20, max_swap_growth_bytes=0, reserve_host_bytes=12 << 30,
        shape=dict(tokens=8, heads=1, head_dim=32, vocab=64),
        operations=['selected-B Metal delta scan forward/backward', 'selected-B head forward/backward',
                    'main warm AdamW step', 'actual progress', 'raw BF16/FP32 capture/install/readback',
                    'complete warm checkpoint', 'cancel before native commit'],
        excluded=['full-model allocation', 'full-shape fit', 'quality', 'scale', 'owner qualification'],
        native_host_acceptance='PENDING backendmount/M1/export plus native ResidentSession execution',
        qualification='UNMEASURED')


def execute(expected_package):
    require(os.environ.get('MLX_COMPONENT_SMOKE_SLOT') == 'coordinator-granted', 'exact slot grant required')
    require(expected_package == plan()['package_source_sha256'], 'granted source/package hash differs')
    require(os.getloadavg()[0] < 12, 'load wait required')
    from .native import preflight_environment, from_device, to_device
    preflight_environment()
    import mlx.core as mx
    import resource
    import subprocess
    import re
    from .research_loader import load_research
    from .optimizer import MainOptimizer
    from .checkpoint import compose, receive, root
    from mesh.runtime.fleet_formats.adapters import COMPONENTS, layout_of
    require('Apple M5 Max' in mx.device_info().get('device_name', ''), 'granted M5 Max host required')
    require(int(subprocess.check_output(['sysctl', '-n', 'hw.memsize'], text=True)) >= 128_000_000_000,
            '128GB host required')
    def available():
        output = subprocess.check_output(['vm_stat'], text=True)
        page = int(re.search(r'page size of (\d+) bytes', output).group(1))
        return sum(int(re.search(r'^' + re.escape(n) + r':\s+(\d+)', output, re.M).group(1)) * page
                   for n in ('Pages free', 'Pages inactive', 'Pages speculative'))
    def swap():
        output = subprocess.check_output(['sysctl', '-n', 'vm.swapusage'], text=True)
        match = re.search(r'used\s*=\s*([\d.]+)([MG])', output)
        require(match is not None, 'swap accounting unavailable')
        return float(match.group(1)) * (2**20 if match.group(2) == 'M' else 2**30)
    initial_swap, started = swap(), time.monotonic()
    mx.set_memory_limit(1 << 30)
    mx.set_cache_limit(64 << 20)
    def guard():
        require(time.monotonic() - started < 110, 'smoke internal deadline')
        require(mx.get_active_memory() < 1 << 30 and available() >= 12 << 30, 'smoke memory/reserve limit')
        require(swap() <= initial_swap, 'smoke swap growth')
    guard()
    # Explicit arithmetic fixtures, no RNG, corpus files or research initializer.
    hidden = mx.arange(256, dtype=mx.float32).reshape(8, 32) / 1024
    head = mx.arange(2048, dtype=mx.float32).reshape(64, 32) / 4096
    labels = mx.arange(8, dtype=mx.int32)
    scan = load_research('gdn2.metal_scan').gdn2_scan_log_metal
    q = hidden.reshape(8, 1, 32)
    def loss_scan(value):
        return mx.sum(scan(value, q, q, mx.full(q.shape, -.2),
                           mx.full(q.shape, .1), mx.full(q.shape, .2), chunk_size=8))
    scan_loss, scan_grad = mx.value_and_grad(loss_scan)(q)
    loss, dx, grad = load_research('staged_head').value_and_grad(hidden, labels, head)
    mx.eval(scan_loss, scan_grad, loss, dx, grad)
    require(bool(mx.all(mx.isfinite(scan_grad))) and bool(mx.all(mx.isfinite(grad))), 'nonfinite native gradients')
    guard()
    specs = {'head': TensorSpec('head', 'float32', (64, 32), ('vocabulary', 'channel'))}
    group = dict(algorithm='adamw', lr=.001, weight_decay=.01, beta1=.9, beta2=.95, eps=1e-8,
                 momentum=.95, nesterov=True, ns_steps=5, units=(), moment_dtype='fp32', block_size=2048)
    recipe = dict(version='main-mlx-v1', groups={'head': group}, clip_norm=1., router_ema=.9,
                  schedule='explicit-per-step', sync=b'component-smoke-no-fleet-authority')
    optimizer = MainOptimizer(recipe, specs, xp=mx)
    # Explicit nonzero warm moments/counter; no optimizer restart in capture/install.
    state = {'head': dict(m=mx.full(head.shape, .001), v=mx.full(head.shape, .01), step=mx.array(7, mx.int32))}
    optimizer.validate_state({'head': head}, state)
    params, warm_optim = optimizer.update({'head': head}, {'head': grad}, state, active={}, rates={'head': .001})
    mx.eval(params, warm_optim)
    guard()
    captured = from_device(params['head'], specs['head'])
    bf16_spec = TensorSpec('sentinel', 'bfloat16', (4,), ('element',))
    sentinel = TensorBytes('bfloat16', (4,), bytes.fromhex('0080807f817fc17f'))
    require(from_device(to_device(sentinel), bf16_spec) == sentinel, 'BF16 raw bits changed')
    require(from_device(to_device(captured), specs['head']) == captured, 'FP32 raw readback changed')
    warm = {n: {} for n in COMPONENTS}
    warm.update(optimizer_moments={'m': from_device(warm_optim['head']['m'], specs['head']),
                                  'v': from_device(warm_optim['head']['v'], specs['head'])},
        optimizer_steps={'head': 8}, restart_book={'rng': b'no-randomness-arithmetic-fixture'},
        evidence_watermarks=b'empty-smoke-intake', consumed_sequences=b'empty-smoke-intake',
        router_balancing={'sentinel': sentinel}, publication_lineage=b'component-smoke')
    counters = dict(steps=1, productive_tokens=8, input_tokens=8)
    records = tuple(compose(authority=b'smoke-only', recipe=recipe, counters=counters,
                            tensors=iter({'head': captured}.items()), warm=warm))
    restored, restored_warm, restored_counts = receive(records, expected_root=root(records),
        authority=b'smoke-only', recipe=recipe, specs=specs, warm_layout=layout_of(warm))
    require(restored == {'head': captured} and restored_warm == warm and restored_counts == counters,
            'complete warm checkpoint differs')
    # Real optimizer candidate cancelled at its evaluation boundary: live bytes stay put.
    class Cancelled(Exception):
        pass
    def cancel(phase):
        raise Cancelled()
    try:
        optimizer.update(params, {'head': grad}, warm_optim, active={}, rates={'head': .001}, boundary=cancel)
    except Cancelled:
        pass
    else:
        raise RuntimeError('cancel did not interrupt optimizer')
    require(from_device(params['head'], specs['head']) == captured, 'cancel mutated live master')
    mx.synchronize()
    guard()
    print(json.dumps(dict(status='COMPONENT_ONLY', qualification='UNMEASURED',
        actual_tokens=8, steps=1, elapsed_ns=int((time.monotonic()-started)*1e9),
        scan_loss=float(scan_loss.item()), loss=float(loss.item()), checkpoint_sha256=root(records).hex(),
        metal_peak_bytes=mx.get_peak_memory(), rss_peak_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)))


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('--plan-only', action='store_true')
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--expected-package-sha256')
    args = parser.parse_args(argv)
    if args.execute:
        require(not args.plan_only and args.expected_package_sha256 is not None, 'exact package hash required')
        execute(args.expected_package_sha256)
        return 0
    print(json.dumps(plan(), sort_keys=True))
    return 2


if __name__ == '__main__':
    raise SystemExit(main())
